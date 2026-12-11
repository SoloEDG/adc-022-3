/*
 * native.c -- C core of the per-record independent (Poisson) sampling plan.
 *
 * Self-contained C99, no headers beyond the standard library.  The word-level
 * semantics are defined in ../SPEC.md and are mirrored line-for-line by the
 * pure-Python reference in ../reference.py; tests compare the two on every
 * (step, record) address over the full acceptance workload.
 *
 * Build:
 *   cc -O2 -std=c99 -Wall -Wextra -fPIC -shared native.c -o libiidplan.so
 */
#include <stddef.h>
#include <stdint.h>

#define GOLDEN   UINT64_C(0x9E3779B97F4A7C15)
#define MIX1     UINT64_C(0xBF58476D1CE4E5B9)
#define MIX2     UINT64_C(0x94D049BB133111EB)
#define DOM_SEED UINT64_C(0xD1B54A32D192ED03)
#define TWO64    18446744073709551616.0  /* 2^64 as exact double */

/* SplitMix64 (Vigna, public domain). All arithmetic wraps mod 2^64. */
static uint64_t splitmix64(uint64_t x) {
    uint64_t z = x + GOLDEN;
    z = (z ^ (z >> 30)) * MIX1;
    z = (z ^ (z >> 27)) * MIX2;
    return z ^ (z >> 31);
}

/* Address random word u(seed, step, record); SPEC.md section 4. */
uint64_t iid_hash(uint64_t root, uint64_t step, uint64_t record) {
    uint64_t h0 = splitmix64(root ^ DOM_SEED);
    uint64_t h1 = splitmix64(h0 ^ step);
    return splitmix64(h1 ^ record);
}

/*
 * Threshold t = floor(q * 2^64), with explicit edges so that q==1.0 never
 * relies on double->uint64 conversion overflow (which is undefined in C).
 */
static uint64_t threshold(double q) {
    if (q <= 0.0) return UINT64_C(0);
    if (q >= 1.0) return UINT64_C(0xFFFFFFFFFFFFFFFF);
    return (uint64_t)(q * TWO64);
}

/*
 * Collect participating records of one step into out[] (caller sized, at most
 * n). Returns the number written. When threshold == 2^64-1 the predicate
 * u < 2^64 is true for every u, matching the q>=1 branch of the spec.
 */
size_t iid_step_members(uint64_t root, uint64_t step, size_t n, double q,
                        int32_t *out) {
    uint64_t t = threshold(q);
    size_t k = 0;
    if (q >= 1.0) {
        for (size_t r = 0; r < n; r++) out[k++] = (int32_t)r;
        return k;
    }
    if (q <= 0.0 || t == 0) return 0;
    for (size_t r = 0; r < n; r++) {
        uint64_t u = iid_hash(root, step, (uint64_t)r);
        if (u < t) out[k++] = (int32_t)r;
    }
    return k;
}

/*
 * Deterministic data-parallel shard: only records r with (r % workers) == worker
 * are considered. The partition rule never touches the hash input, so the union
 * of all shards is exactly the single-process set, independent of worker count.
 */
size_t iid_step_shard(uint64_t root, uint64_t step, size_t n, double q,
                      int workers, int worker, int32_t *out) {
    uint64_t t = threshold(q);
    size_t k = 0;
    if (q >= 1.0) {
        for (size_t r = (size_t)worker; r < n; r += (size_t)workers)
            out[k++] = (int32_t)r;
        return k;
    }
    if (q <= 0.0 || t == 0) return 0;
    for (size_t r = (size_t)worker; r < n; r += (size_t)workers) {
        uint64_t u = iid_hash(root, step, (uint64_t)r);
        if (u < t) out[k++] = (int32_t)r;
    }
    return k;
}

/* Number of participating records without materialising the indices. */
size_t iid_step_count(uint64_t root, uint64_t step, size_t n, double q) {
    uint64_t t = threshold(q);
    if (q >= 1.0) return n;
    if (q <= 0.0 || t == 0) return 0;
    size_t k = 0;
    for (size_t r = 0; r < n; r++)
        if (iid_hash(root, step, (uint64_t)r) < t) k++;
    return k;
}

/*
 * Bulk pass 1: participation count of every step. No index storage, so the
 * caller can size a compact flat buffer to exactly the number of included
 * records instead of reserving steps*n slots.
 */
void iid_plan_counts(uint64_t root, size_t n, size_t steps, const double *qs,
                     int32_t *counts) {
    for (size_t s = 0; s < steps; s++)
        counts[s] = (int32_t)iid_step_count(root, s, n, qs[s]);
}

/*
 * Bulk pass 2: fill a compact flat index buffer and a steps+1 offset table.
 * Step s occupies flat[offsets[s] .. offsets[s+1]); the buffer must hold at
 * least offsets[steps] int32 entries. Returns the total number written.
 */
size_t iid_plan_fill(uint64_t root, size_t n, size_t steps, const double *qs,
                     size_t *offsets, int32_t *flat) {
    size_t pos = 0;
    offsets[0] = 0;
    for (size_t s = 0; s < steps; s++) {
        double q = qs[s];
        uint64_t t = threshold(q);
        if (q >= 1.0) {
            for (size_t r = 0; r < n; r++) flat[pos++] = (int32_t)r;
        } else if (!(q <= 0.0 || t == 0)) {
            for (size_t r = 0; r < n; r++) {
                if (iid_hash(root, s, (uint64_t)r) < t)
                    flat[pos++] = (int32_t)r;
            }
        }
        offsets[s + 1] = pos;
    }
    return pos;
}
