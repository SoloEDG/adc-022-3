"""End-to-end acceptance probe for the per-record sampling plan.

Runs every requirement from SPEC.md section 8 against the 1000-step /
2048-record workload and prints a PASS/FAIL table. Exits non-zero on failure.
"""
import json
import os
import sys
import tempfile

from iid_sampling import (
    PoissonPlan, CheckpointRunner, audit_plan, run_plan_sharded,
    build_native,
)
from iid_sampling.benchmarks.bench_plan import run as bench_run

N = 2048
STEPS = 1000
SEED = 20261211
SCHEDULE = [0.0, 0.05, 0.125, 0.3, 0.5, 0.75, 0.9, 1.0]
RATE_TOL = 0.005
TIME_BUDGET_MS = 200.0
MEM_BUDGET_MIB = 32.0


def main():
    results = []

    def record(name, ok, detail=""):
        results.append((name, ok, detail))
        print("[%s] %s %s" % ("PASS" if ok else "FAIL", name, detail))

    native_ok = os.path.exists(
        os.path.join(os.path.dirname(__file__), "_native", "libiidplan.so")
    ) or build_native()
    record("native C core available", native_ok)

    plan = PoissonPlan(N, SEED, SCHEDULE, backend="auto")
    record("backend selected: %s" % plan.backend.backend_name, True)

    # 1. independent audit over every decision + identities
    report = audit_plan(plan, STEPS, rate_tolerance=RATE_TOL)
    record(
        "independent reference matches all %d sets/words/tokens"
        % (STEPS * N),
        report.ok and not report.mismatches,
        "mismatches=%d token_failures=%d unique=%d"
        % (len(report.mismatches), report.token_failures,
           report.unique_tokens),
    )

    # 2. long-run inclusion rate
    record(
        "long-run rate gap <= %.3f" % RATE_TOL,
        report.rate_gap <= RATE_TOL,
        "declared=%.5f observed=%.5f gap=%.5f"
        % (report.declared_mean_q, report.observed_rate, report.rate_gap),
    )

    # 3. performance and memory
    bench = bench_run(repeats=5)
    record(
        "median full-generation time <= %.0f ms" % TIME_BUDGET_MS,
        bench["time_ok"],
        "median=%.2f ms timings=%s"
        % (bench["tier_a_median_ms"], bench["tier_a_record_keys_ms"]),
    )
    record(
        "peak RSS <= %.0f MiB (clean process)" % MEM_BUDGET_MIB,
        bench["memory_ok"],
        "rss=%.2f MiB base=%.2f delta=%.2f MiB py_alloc=%.2f MiB"
        % (bench["clean_process_rss_peak_mib"],
           bench["clean_process_rss_base_mib"],
           bench["generation_rss_delta_mib"],
           bench["python_alloc_peak_mib"]),
    )

    # 4. multi-process identity of sets across 1/2/3/4 workers
    canonical = [plan.step_records(s) for s in range(STEPS)]
    mp_ok = True
    mp_detail = []
    for workers in (1, 2, 3, 4):
        sharded = run_plan_sharded(plan, STEPS, workers)
        same = all(ids == canonical[step] for step, ids, _ in sharded)
        mp_ok &= same
        mp_detail.append("w%d=%s" % (workers, "ok" if same else "DIFF"))
    record("1/2/3/4-process step sets identical", mp_ok, " ".join(mp_detail))

    # 5. replay determinism
    replay = PoissonPlan(N, SEED, SCHEDULE)
    replay_ok = all(replay.step_records(s) == canonical[s]
                    for s in range(STEPS))
    record("same seed replays identical sets", replay_ok)

    # 6. resume: no reuse, no skip, digest matches one-shot run
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cp.json")
        r1 = CheckpointRunner(plan, STEPS, path)
        r1.run_until(333)
        r2 = CheckpointRunner(PoissonPlan(N, SEED, SCHEDULE), STEPS, path)
        r2.load()
        r2.run_until(700)
        r3 = CheckpointRunner(PoissonPlan(N, SEED, SCHEDULE), STEPS, path)
        r3.load()
        r3.run_all()
        one_shot = CheckpointRunner(PoissonPlan(N, SEED, SCHEDULE), STEPS,
                                    os.path.join(tmp, "ref.json"))
        one_shot.run_all(save_every=0)
        resume_ok = (
            r3.committed == STEPS
            and r3.token_digest == one_shot.token_digest
            and r3.token_count == one_shot.token_count
        )
        record(
            "resume continues without reuse/skip", resume_ok,
            "tokens=%d digest=%s" % (r3.token_count, r3.token_digest[:16]),
        )

    # 7. variable q and boundaries
    edge_ok = (
        PoissonPlan(N, SEED, 0.0).step_count(5) == 0
        and PoissonPlan(N, SEED, 1.0).step_count(5) == N
        and all(0 <= len(plan.step_records(s)) <= N for s in range(STEPS))
    )
    record("variable q incl. q=0/q=1 boundaries", edge_ok)

    print("\nbenchmark json: " + json.dumps(bench, sort_keys=True))
    failed = [name for name, ok, _ in results if not ok]
    print("\n%d/%d checks passed" % (len(results) - len(failed), len(results)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
