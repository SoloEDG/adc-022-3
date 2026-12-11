"""Real multi-process plan generation with spawned workers.

Each worker is an independent process that recomputes its own deterministic
shard of every step from the public plan manifest -- there is no shared RNG
stream and no coordinator-drawn randomness.  The shard rule is purely a
partition of record keys (``record % workers``), so changing the worker count
changes only how the identical per-step set is divided.
"""
import multiprocessing as mp

from .engine import PoissonPlan, as_schedule
from . import reference as ref


# Top-level so the spawn context can pickle it by import path.
def _worker_entry(job):
    kind, args = job
    if kind == "shard":
        (n, seed, sched_repr, step, workers, worker) = args
        plan = PoissonPlan(n, seed, _schedule_from_repr(sched_repr), backend="auto")
        ids = plan.shard_records(step, workers, worker)
        # words are returned too, so identities can be rebuilt without any
        # extra randomness on the coordinator side
        words = tuple(plan.word(step, r) for r in ids)
        return step, worker, ids, words
    if kind == "ping":
        return ("pong", args)
    raise ValueError("unknown job kind %r" % kind)


def _schedule_repr(schedule):
    m = schedule.manifest()
    if m["kind"] == "constant":
        return ("constant", m["q"])
    if m["kind"] == "sequence":
        return ("sequence", tuple(m["qs"]))
    raise TypeError(
        "multi-process runs require a constant or sequence schedule "
        "(function schedules are not serialisable across processes)")


def _schedule_from_repr(repr_):
    kind, payload = repr_
    if kind == "constant":
        return payload
    if kind == "sequence":
        return list(payload)
    raise ValueError("bad schedule repr")


def run_step_sharded(plan: PoissonPlan, step: int, workers: int,
                     ctx=None, pool=None) -> tuple:
    """Return (records, words) for one step as produced by ``workers`` procs.

    A pre-built ``pool`` may be supplied so a long run pays the spawn cost once;
    otherwise a single-step pool is created and closed here.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    sched_repr = _schedule_repr(plan.schedule)
    if workers == 1:
        ids = tuple(plan.shard_records(step, 1, 0))
        words = tuple(plan.word(step, r) for r in ids)
        return ids, words

    context = ctx or mp.get_context("spawn")
    jobs = [
        ("shard", (plan.n, plan.seed_input, sched_repr, int(step),
                   int(workers), w))
        for w in range(workers)
    ]
    if pool is None:
        with context.Pool(processes=workers) as owned:
            return _collect(plan, step, workers, owned.map(_worker_entry, jobs))
    return _collect(plan, step, workers, pool.map(_worker_entry, jobs))


def _collect(plan, step, workers, results):
    by_worker = {w: None for w in range(workers)}
    for got_step, w, ids, words in results:
        if got_step != step or not 0 <= w < workers:
            raise RuntimeError("malformed worker reply")
        by_worker[w] = (ids, words)
    if any(v is None for v in by_worker.values()):
        raise RuntimeError("missing worker reply")

    merged_ids, merged_words = [], []
    for w in range(workers):
        ids, words = by_worker[w]
        # every reply must obey its shard contract
        if any(r % workers != w for r in ids):
            raise RuntimeError("worker %d returned foreign records" % w)
        merged_ids.extend(ids)
        merged_words.extend(words)
    order = sorted(range(len(merged_ids)), key=lambda i: merged_ids[i])
    return (tuple(merged_ids[i] for i in order),
            tuple(merged_words[i] for i in order))


def run_plan_sharded(plan: PoissonPlan, steps: int, workers: int,
                     ctx=None) -> list:
    """All steps from ``workers`` independent processes.

    The worker group is spawned once and reused for every step.  Returns one
    ``(step, records, words)`` tuple per step, records ascending.
    """
    sched_repr = _schedule_repr(plan.schedule)
    if workers == 1:
        return [(step, *run_step_sharded(plan, step, 1)) for step in range(steps)]

    context = ctx or mp.get_context("spawn")
    out = []
    with context.Pool(processes=workers) as pool:
        for step in range(steps):
            jobs = [
                ("shard", (plan.n, plan.seed_input, sched_repr, int(step),
                           int(workers), w))
                for w in range(workers)
            ]
            ids, words = _collect(plan, step, workers,
                                  pool.map(_worker_entry, jobs))
            out.append((step, ids, words))
    return out
