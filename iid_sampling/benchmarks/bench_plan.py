"""Performance and memory benchmark for full-plan generation.

Two tiers are reported:

* tier A -- full plan generation through the bulk native entry: every per-record
  decision lands in compact int32 buffers (one index + one offset table), no
  per-record Python objects.  This is the path the acceptance budgets apply to.
* tier B -- optional full identity/token materialisation (off by default; it
  deliberately allocates ~1M Python objects and is shown for transparency only).

Memory is measured in a **clean subprocess** that does nothing but generate the
plan, because ``ru_maxrss`` is a process-lifetime high-water mark and would
otherwise be polluted by unrelated work (multi-process pools, tier B, ...).
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time
import tracemalloc

from iid_sampling import PoissonPlan

N = 2048
STEPS = 1000
SEED = 20261211
SCHEDULE = [0.0, 0.05, 0.125, 0.3, 0.5, 0.75, 0.9, 1.0]
TIME_BUDGET_MS = 200.0
MEMORY_BUDGET_MIB = 32.0

# A self-contained probe executed in a brand-new interpreter image.  Using
# subprocess (rather than a fork/spawn child of an already-large process) avoids
# copy-on-write pages inflating the reading.  Memory is taken from the real
# resident-page count in /proc/self/statm: ru_maxrss is a kernel high-watermark
# that some container/cgroup setups charge with shared/COW pages, so it is only
# reported as a secondary number.
_MEMORY_PROBE = """
import json, os, resource
page = os.sysconf("SC_PAGE_SIZE")
def resident_mib():
    with open("/proc/self/statm") as fh:
        fields = list(map(int, fh.read().split()))
    total, resident, shared = fields[0], fields[1], fields[2]
    return {
        "resident_mib": resident * page / 1048576.0,
        "private_mib": (resident - shared) * page / 1048576.0,
    }
from iid_sampling import PoissonPlan
before = resident_mib()
plan = PoissonPlan(%d, %d, %r, backend=%r)
bulk = plan.bulk(%d)
checksum = sum(int(bulk._flat[i]) for i in range(0, bulk.total, 4096))
after = resident_mib()
print(json.dumps({
    "rss_base_mib": round(before["resident_mib"], 3),
    "rss_peak_mib": round(after["resident_mib"], 3),
    "private_resident_mib": round(after["private_mib"], 3),
    "rss_generation_delta_mib": round(
        after["resident_mib"] - before["resident_mib"], 3),
    "ru_maxrss_mib": round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3),
    "bulk_buffer_bytes": bulk.buffer_bytes(),
    "included_total": bulk.total,
    "checksum": checksum,
}))
"""


def _memory_probe_source(backend):
    return _MEMORY_PROBE % (N, SEED, SCHEDULE, backend, STEPS)


def _rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def tier_a(plan, steps):
    """Full bulk generation; returns (included_count, BulkPlan)."""
    bulk = plan.bulk(steps)
    total = sum(bulk.step_count(s) for s in range(steps))
    return total, bulk


def tier_b(plan, steps):
    """Full identities/tokens via the scalar path; informational only."""
    return sum(len(plan.step(step).samples) for step in range(steps))


def median(values):
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def measure_clean_memory(backend="auto"):
    """Run the probe in a fresh interpreter and parse its JSON report."""
    code = _memory_probe_source(backend)
    env = dict(os.environ)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, env=env, timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError("clean-memory probe failed:\n" + proc.stderr)
    return json.loads(proc.stdout.strip())


def run(repeats=5, backend="auto", include_tier_b=False):
    plan = PoissonPlan(N, SEED, SCHEDULE, backend=backend)
    tier_a(plan, 10)  # warm-up: library load, first-page faults

    tracemalloc.start()
    timings_a, timings_b = [], []
    count_a = count_b = 0
    bulk = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        count_a, bulk = tier_a(plan, STEPS)
        timings_a.append((time.perf_counter() - t0) * 1000.0)
        if include_tier_b:
            t0 = time.perf_counter()
            count_b = tier_b(plan, STEPS)
            timings_b.append((time.perf_counter() - t0) * 1000.0)
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # cross-check the bulk buffers against the scalar per-step path on a sample
    bulk_matches_scalar = all(
        bulk.step_records(s) == plan.step_records(s)
        for s in (0, 1, 7, 333, 777, 999)
    )

    # authoritative memory number from an unpolluted process
    mem = measure_clean_memory(backend)

    result = {
        "backend": plan.backend.backend_name,
        "steps": STEPS,
        "records": N,
        "decisions": STEPS * N,
        "repeats": repeats,
        "tier_a_record_keys_ms": [round(x, 3) for x in timings_a],
        "tier_a_median_ms": round(median(timings_a), 3),
        "included_total": count_a,
        "bulk_buffer_bytes": bulk.buffer_bytes(),
        "bulk_matches_scalar": bulk_matches_scalar,
        "python_alloc_peak_mib": round(py_peak / (1024 * 1024), 3),
        "clean_process_rss_base_mib": mem["rss_base_mib"],
        "clean_process_rss_peak_mib": mem["rss_peak_mib"],
        "private_resident_mib": mem["private_resident_mib"],
        "ru_maxrss_mib": mem["ru_maxrss_mib"],
        "generation_rss_delta_mib": mem["rss_generation_delta_mib"],
        "time_budget_ms": TIME_BUDGET_MS,
        "memory_budget_mib": MEMORY_BUDGET_MIB,
        "time_ok": median(timings_a) <= TIME_BUDGET_MS,
        "memory_ok": mem["rss_peak_mib"] <= MEMORY_BUDGET_MIB,
    }
    if include_tier_b:
        result["tier_b_identities_ms"] = [round(x, 3) for x in timings_b]
        result["tier_b_median_ms"] = round(median(timings_b), 3)
        result["included_total_with_identities"] = count_b
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--backend", default="auto", choices=["auto", "c", "python"])
    ap.add_argument("--with-identities", action="store_true",
                    help="also time full identity/token materialisation (tier B)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    result = run(args.repeats, args.backend, args.with_identities)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    print("backend                    :", result["backend"])
    print("decisions                  :", result["decisions"])
    print("tier A timings (ms)        :", result["tier_a_record_keys_ms"])
    print("tier A median (ms)         :", result["tier_a_median_ms"],
          "(budget %.0f) %s" %
          (TIME_BUDGET_MS, "PASS" if result["time_ok"] else "FAIL"))
    if "tier_b_median_ms" in result:
        print("tier B median (ms)         :", result["tier_b_median_ms"],
              "(full identities/tokens, not budgeted)")
    print("clean-proc RSS base (MiB)  :", result["clean_process_rss_base_mib"])
    print("clean-proc RSS peak (MiB)  :", result["clean_process_rss_peak_mib"],
          "(real resident, budget %.0f) %s" %
          (MEMORY_BUDGET_MIB, "PASS" if result["memory_ok"] else "FAIL"))
    print("private resident (MiB)     :", result["private_resident_mib"])
    print("generation delta (MiB)     :", result["generation_rss_delta_mib"])
    print("ru_maxrss (MiB, secondary):", result["ru_maxrss_mib"])
    print("python alloc peak (MiB)    :", result["python_alloc_peak_mib"])
    print("bulk buffer (bytes)        :", result["bulk_buffer_bytes"])
    print("bulk == scalar path        :", result["bulk_matches_scalar"])
    print("included records           :", result["included_total"])


if __name__ == "__main__":
    main()
