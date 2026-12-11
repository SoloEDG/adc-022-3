"""Sampling engine: stateless per-record Bernoulli plans with two backends.

* The default backend is a tiny C99 shared object (``_native/native.c``) loaded
  through ``ctypes``: no third-party packages, sub-millisecond per step, and the
  only heap allocation is one caller-provided index buffer.
* A pure-Python backend built on :mod:`iid_sampling.reference` is used when the
  library cannot be compiled.  Both implement SPEC.md and are required by the
  tests to agree on every address.

The engine holds **no RNG stream and no cursor**: every answer is a pure
function of ``(seed, step, record, q)``, which is what makes replay, resume and
worker-count changes produce identical sets.
"""
import ctypes
import os
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Tuple

from . import reference as ref
from .identity import Participation, make_participation

_NATIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_native")
_LIB_PATH = os.path.join(_NATIVE_DIR, "libiidplan.so")
_SRC_PATH = os.path.join(_NATIVE_DIR, "native.c")


# ----------------------------------------------------------------------
# inclusion-rate schedules (q may vary from step to step)
# ----------------------------------------------------------------------
class Schedule:
    """Declared inclusion rate q for each logical step."""

    def q_at(self, step: int) -> float:
        raise NotImplementedError

    def manifest(self) -> dict:
        raise NotImplementedError


class ConstantSchedule(Schedule):
    def __init__(self, q: float):
        q = float(q)
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must be in [0, 1]")
        self.q = q

    def q_at(self, step):
        return self.q

    def manifest(self):
        return {"kind": "constant", "q": self.q}


class SequenceSchedule(Schedule):
    def __init__(self, qs: Sequence[float]):
        self.qs = tuple(float(x) for x in qs)
        if any(not 0.0 <= x <= 1.0 for x in self.qs):
            raise ValueError("every q must be in [0, 1]")
        if not self.qs:
            raise ValueError("schedule must not be empty")

    def q_at(self, step):
        if step < 0:
            raise ValueError("step must be non-negative")
        return self.qs[step % len(self.qs)]

    def manifest(self):
        return {"kind": "sequence", "qs": list(self.qs)}


class FunctionSchedule(Schedule):
    def __init__(self, fn: Callable[[int], float], description: str):
        for probe in (0, 1, 17, 999):
            value = float(fn(probe))
            if not 0.0 <= value <= 1.0:
                raise ValueError("schedule returned q outside [0, 1]")
        self.fn = fn
        self.description = description

    def q_at(self, step):
        value = float(self.fn(int(step)))
        if not 0.0 <= value <= 1.0:
            raise ValueError("schedule returned q outside [0, 1]")
        return value

    def manifest(self):
        return {"kind": "function", "description": self.description}


def as_schedule(obj) -> Schedule:
    if isinstance(obj, Schedule):
        return obj
    if isinstance(obj, (int, float)):
        return ConstantSchedule(float(obj))
    if callable(obj):
        return FunctionSchedule(obj, getattr(obj, "__name__", "callable"))
    return SequenceSchedule(obj)


# ----------------------------------------------------------------------
# immutable per-step result
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class PlanStep:
    step: int
    q: float                              # declared inclusion rate
    threshold: int                        # floor(q * 2^64), see SPEC section 5
    records: Tuple[int, ...]              # included record keys, ascending
    samples: Tuple[Participation, ...]    # stable identities, aligned with records

    def __len__(self):
        return len(self.records)

    def shard(self, workers: int, worker: int) -> Tuple[Participation, ...]:
        """Deterministic data partition; never changes the underlying set."""
        if workers < 1 or not 0 <= worker < workers:
            raise ValueError("workers must be >= 1 and worker in [0, workers)")
        return tuple(s for s in self.samples if s.record % workers == worker)


# ----------------------------------------------------------------------
# native backend
# ----------------------------------------------------------------------
class _NativeBackend:
    def __init__(self):
        lib = ctypes.CDLL(_LIB_PATH)
        self._lib = lib
        lib.iid_hash.restype = ctypes.c_uint64
        lib.iid_hash.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        lib.iid_step_members.restype = ctypes.c_size_t
        lib.iid_step_members.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_double,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.iid_step_shard.restype = ctypes.c_size_t
        lib.iid_step_shard.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ]
        lib.iid_step_count.restype = ctypes.c_size_t
        lib.iid_step_count.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_double,
        ]
        lib.iid_plan_counts.restype = None
        lib.iid_plan_counts.argtypes = [
            ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.iid_plan_fill.restype = ctypes.c_size_t
        lib.iid_plan_fill.argtypes = [
            ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.backend_name = "c99-ctypes"

    def word(self, root, step, record):
        return int(self._lib.iid_hash(root, step, record))

    def members(self, root, step, n, q, buf):
        k = self._lib.iid_step_members(root, step, n, float(q), buf)
        return int(k)

    def shard(self, root, step, n, q, workers, worker, buf):
        k = self._lib.iid_step_shard(root, step, n, float(q), workers, worker, buf)
        return int(k)

    def count(self, root, step, n, q):
        return int(self._lib.iid_step_count(root, step, n, float(q)))

    def bulk_counts(self, root, n, steps, qarr, counts):
        self._lib.iid_plan_counts(root, n, steps, qarr, counts)

    def bulk_fill(self, root, n, steps, qarr, offsets, flat):
        return int(self._lib.iid_plan_fill(root, n, steps, qarr, offsets, flat))


class _PythonBackend:
    backend_name = "pure-python"

    def word(self, root, step, record):
        return ref.address_word(root, step, record)

    def members(self, root, step, n, q, buf):
        ids = ref.step_members(root, step, n, q)
        for i, r in enumerate(ids):
            buf[i] = r
        return len(ids)

    def shard(self, root, step, n, q, workers, worker, buf):
        ids = [r for r in ref.step_members(root, step, n, q) if r % workers == worker]
        for i, r in enumerate(ids):
            buf[i] = r
        return len(ids)

    def count(self, root, step, n, q):
        return ref.step_count(root, step, n, q)

    def bulk_counts(self, root, n, steps, qarr, counts):
        for s in range(steps):
            counts[s] = len(ref.step_members(root, s, n, qarr[s]))

    def bulk_fill(self, root, n, steps, qarr, offsets, flat):
        pos = 0
        offsets[0] = 0
        for s in range(steps):
            for r in ref.step_members(root, s, n, qarr[s]):
                flat[pos] = r
                pos += 1
            offsets[s + 1] = pos
        return pos


def build_native(verbose: bool = False) -> bool:
    """Compile the C core next to its source; return True on success."""
    # Try several driver names; some sandboxes expose gcc but no cc wrapper.
    candidates = (
        ["gcc", "-O2", "-std=c99", "-Wall", "-Wextra", "-fPIC", "-shared"],
        ["cc", "-O2", "-std=c99", "-Wall", "-Wextra", "-fPIC", "-shared"],
        ["clang", "-O2", "-std=c99", "-Wall", "-Wextra", "-fPIC", "-shared"],
    )
    for base in candidates:
        cmd = base + [_SRC_PATH, "-o", _LIB_PATH]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError:
            continue
        if verbose and proc.stderr:
            print(proc.stderr)
        if proc.returncode == 0 and os.path.exists(_LIB_PATH):
            return True
    return False


def _load_backend():
    if os.path.exists(_LIB_PATH):
        try:
            return _NativeBackend()
        except OSError:
            pass
    if build_native() and os.path.exists(_LIB_PATH):
        try:
            return _NativeBackend()
        except OSError:
            pass
    return _PythonBackend()


# ----------------------------------------------------------------------
# the plan itself
# ----------------------------------------------------------------------
class PoissonPlan:
    """Per-record independent Bernoulli sampling plan.

    Parameters
    ----------
    n:
        total number of records, each identified by a stable integer key in
        ``range(n)``.
    seed:
        non-negative int or bytes; normalised per SPEC section 2.
    schedule:
        constant q, a sequence of q values (cyclic), or a callable q(step).
    backend:
        ``"auto"`` (C if available, else Python), ``"c"`` or ``"python"``.
    """

    SPEC_VERSION = "iid1"

    def __init__(self, n: int, seed, schedule, backend: str = "auto"):
        n = int(n)
        if n <= 0:
            raise ValueError("n must be positive")
        self.n = n
        self.seed_input = seed
        self.root = ref.normalize_seed(seed)
        self.schedule = as_schedule(schedule)
        if backend == "auto":
            self.backend = _load_backend()
        elif backend == "c":
            if not os.path.exists(_LIB_PATH):
                if not build_native():
                    raise RuntimeError("native backend unavailable; build failed")
            self.backend = _NativeBackend()
        elif backend == "python":
            self.backend = _PythonBackend()
        else:
            raise ValueError("unknown backend %r" % backend)
        # one reusable index buffer: the only per-plan working storage
        self._buf = (ctypes.c_int32 * n)()

    # -- primitive decisions -------------------------------------------
    def word(self, step: int, record: int) -> int:
        """Random word u at an address; identical across backends/processes."""
        if not 0 <= record < self.n or step < 0:
            raise ValueError("address out of range")
        return self.backend.word(self.root, int(step), int(record))

    def included(self, step: int, record: int) -> bool:
        q = self.schedule.q_at(step)
        if q <= 0.0:
            return False
        if q >= 1.0:
            return True
        return self.word(step, record) < ref.threshold(q)

    def step_count(self, step: int) -> int:
        return self.backend.count(self.root, int(step), self.n,
                                  self.schedule.q_at(step))

    # -- full step materialisation -------------------------------------
    def step(self, step: int) -> PlanStep:
        if step < 0:
            raise ValueError("step must be non-negative")
        q = self.schedule.q_at(step)
        k = self.backend.members(self.root, int(step), self.n, q, self._buf)
        records = tuple(int(self._buf[i]) for i in range(k))
        samples = tuple(
            make_participation(step, r, slot, self.backend.word(self.root, step, r))
            for slot, r in enumerate(records)
        )
        return PlanStep(step=int(step), q=q, threshold=ref.threshold(q),
                        records=records, samples=samples)

    def step_records(self, step: int) -> Tuple[int, ...]:
        """Fast path: record keys only, no identity/token allocation."""
        q = self.schedule.q_at(step)
        k = self.backend.members(self.root, int(step), self.n, q, self._buf)
        return tuple(int(self._buf[i]) for i in range(k))

    def shard_records(self, step: int, workers: int, worker: int) -> Tuple[int, ...]:
        """Records owned by one data-parallel worker for one step."""
        q = self.schedule.q_at(step)
        k = self.backend.shard(self.root, int(step), self.n, q,
                               int(workers), int(worker), self._buf)
        return tuple(int(self._buf[i]) for i in range(k))

    def shard(self, step: int, workers: int, worker: int) -> Tuple[Participation, ...]:
        ids = self.shard_records(step, workers, worker)
        return tuple(
            make_participation(step, r, slot, self.backend.word(self.root, step, r))
            for slot, r in enumerate(ids)
        )

    # -- bulk generation (the performance-critical path) ---------------
    def bulk(self, steps: int) -> "BulkPlan":
        """Generate every step in two native passes into compact int32 arrays.

        The returned object keeps the whole plan in two flat ctypes buffers
        (one index + one offset table), not millions of Python objects; per-step
        views are cheap slices taken on demand.
        """
        return BulkPlan(self, int(steps))

    # -- manifest / fingerprint ----------------------------------------
    def manifest(self, steps: int) -> dict:
        return {
            "spec": self.SPEC_VERSION,
            "n": self.n,
            "seed": self._seed_repr(),
            "root_hex": "%016x" % self.root,
            "steps": int(steps),
            "schedule": self.schedule.manifest(),
        }

    def _seed_repr(self):
        if isinstance(self.seed_input, (bytes, bytearray)):
            return {"type": "bytes", "hex": bytes(self.seed_input).hex()}
        return {"type": "int", "decimal": str(int(self.seed_input))}

    def fingerprint(self, steps: int) -> str:
        """Stable canonical digest of the plan definition (not the draws)."""
        import json
        blob = json.dumps(self.manifest(steps), sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
        import hashlib
        return hashlib.sha256(blob).hexdigest()


class BulkPlan:
    """The full plan materialised in compact native buffers.

    Storage is one ``int32`` flat array (exactly one entry per included record)
    plus a ``size_t`` offset table of length ``steps + 1`` -- for the
    1000 x 2048 workload well under 4 MiB regardless of inclusion rate.  The
    membership decisions are produced by the same SPEC.md predicates as the
    scalar path; :meth:`step_records` and :meth:`step` are just views.
    """

    def __init__(self, plan: PoissonPlan, steps: int):
        if steps <= 0:
            raise ValueError("steps must be positive")
        self.plan = plan
        self.steps = steps
        n = plan.n
        qs = [plan.schedule.q_at(s) for s in range(steps)]
        self._qarr = (ctypes.c_double * steps)(*qs)
        counts = (ctypes.c_int32 * steps)()
        plan.backend.bulk_counts(plan.root, n, steps, self._qarr, counts)
        self.counts = tuple(int(counts[s]) for s in range(steps))
        total = sum(self.counts)
        self._flat = (ctypes.c_int32 * max(1, total))()
        self._offsets = (ctypes.c_size_t * (steps + 1))()
        written = plan.backend.bulk_fill(
            plan.root, n, steps, self._qarr, self._offsets, self._flat)
        if written != total:
            raise RuntimeError("bulk fill inconsistency: %d != %d"
                               % (written, total))
        self.total = total

    def _span(self, step):
        if not 0 <= step < self.steps:
            raise ValueError("step out of range")
        return int(self._offsets[step]), int(self._offsets[step + 1])

    def step_count(self, step: int) -> int:
        a, b = self._span(step)
        return b - a

    def step_records(self, step: int) -> Tuple[int, ...]:
        a, b = self._span(step)
        return tuple(int(self._flat[i]) for i in range(a, b))

    def step(self, step: int) -> PlanStep:
        a, b = self._span(step)
        q = self.plan.schedule.q_at(step)
        records = tuple(int(self._flat[i]) for i in range(a, b))
        samples = tuple(
            make_participation(step, r, slot,
                               self.plan.backend.word(self.plan.root, step, r))
            for slot, r in enumerate(records)
        )
        return PlanStep(step=int(step), q=q, threshold=ref.threshold(q),
                        records=records, samples=samples)

    def all_records_stream(self):
        """Yield every included (step, record) pair without building tuples."""
        for s in range(self.steps):
            a, b = self._span(s)
            for i in range(a, b):
                yield s, int(self._flat[i])

    def buffer_bytes(self) -> int:
        return (ctypes.sizeof(self._flat)
                + ctypes.sizeof(self._offsets)
                + ctypes.sizeof(self._qarr))
