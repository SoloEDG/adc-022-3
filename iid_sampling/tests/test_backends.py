"""The C core and the pure-Python oracle must agree on every address."""
import unittest

from iid_sampling import PoissonPlan, ConstantSchedule, SequenceSchedule
from iid_sampling import reference as ref

N = 2048
STEPS = 1000
SEED = 20261211
# variable rates across steps, including the 0 and 1 boundary steps
SCHEDULE = [0.0, 0.05, 0.125, 0.3, 0.5, 0.75, 0.9, 1.0]


def make_plans():
    return (PoissonPlan(N, SEED, SCHEDULE, backend="c"),
            PoissonPlan(N, SEED, SCHEDULE, backend="python"))


class TestBackendEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c_plan, cls.py_plan = make_plans()
        cls.assertEqual = cls.assertEqual  # silence lints in class body usage

    def test_backends_selected(self):
        self.assertEqual(self.c_plan.backend.backend_name, "c99-ctypes")
        self.assertEqual(self.py_plan.backend.backend_name, "pure-python")

    def test_all_random_words_identical(self):
        bad = []
        for step in range(STEPS):
            for record in range(N):
                if self.c_plan.word(step, record) != self.py_plan.word(step, record):
                    bad.append((step, record))
                    if len(bad) > 5:
                        break
        self.assertEqual(bad, [])

    def test_all_step_sets_identical(self):
        for step in range(STEPS):
            self.assertEqual(self.c_plan.step_records(step),
                             self.py_plan.step_records(step),
                             "step %d differs" % step)

    def test_sets_match_reference_formula(self):
        # third expression of the same spec, checked directly per record
        for step in (0, 1, 2, 333, 777, 999):
            q = self.c_plan.schedule.q_at(step)
            expect = ref.step_members(self.c_plan.root, step, N, q)
            self.assertEqual(list(self.c_plan.step_records(step)), expect)

    def test_thresholds_and_edges(self):
        zero = PoissonPlan(N, SEED, ConstantSchedule(0.0))
        one = PoissonPlan(N, SEED, ConstantSchedule(1.0))
        for step in range(5):
            self.assertEqual(zero.step_records(step), ())
            self.assertEqual(len(one.step_records(step)), N)
            self.assertEqual(zero.step(step).threshold, 0)
            self.assertEqual(one.step(step).threshold, 2**64)

    def test_independence_no_record_order_dependence(self):
        # deciding a single address must not depend on surrounding records
        plan = PoissonPlan(N, SEED, 0.4)
        alone = plan.included(4, 1000)
        full = 1000 in plan.step_records(4)
        self.assertEqual(alone, full)

    def test_shard_union_equals_full_set(self):
        plan = self.c_plan
        for step in (0, 2, 500, 999):
            full = plan.step_records(step)
            for workers in (1, 2, 3, 4, 7):
                union = []
                for w in range(workers):
                    part = plan.shard_records(step, workers, w)
                    self.assertTrue(all(r % workers == w for r in part))
                    union.extend(part)
                self.assertEqual(sorted(union), list(full))

    def test_replay_is_bit_identical(self):
        a = PoissonPlan(N, SEED, SequenceSchedule(SCHEDULE))
        b = PoissonPlan(N, SEED, SequenceSchedule(SCHEDULE))
        for step in range(10):
            self.assertEqual(a.step(step).records, b.step(step).records)
            self.assertEqual(tuple(s.token for s in a.step(step).samples),
                             tuple(s.token for s in b.step(step).samples))

    def test_different_seed_diverges(self):
        a = PoissonPlan(N, 1, 0.5)
        b = PoissonPlan(N, 2, 0.5)
        diff = sum(a.step_records(s) != b.step_records(s) for s in range(50))
        self.assertGreater(diff, 40)


class TestBulkPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c_bulk = PoissonPlan(N, SEED, SCHEDULE, backend="c").bulk(STEPS)
        cls.py_bulk = PoissonPlan(N, SEED, SCHEDULE, backend="python").bulk(STEPS)
        cls.scalar = PoissonPlan(N, SEED, SCHEDULE, backend="c")

    def test_backends_agree_on_counts_and_sets(self):
        self.assertEqual(self.c_bulk.counts, self.py_bulk.counts)
        self.assertEqual(self.c_bulk.total, self.py_bulk.total)
        for step in range(0, STEPS, 13):
            self.assertEqual(self.c_bulk.step_records(step),
                             self.py_bulk.step_records(step))

    def test_offsets_are_consistent(self):
        offsets = [int(self.c_bulk._offsets[i]) for i in range(STEPS + 1)]
        self.assertEqual(offsets[0], 0)
        self.assertEqual(offsets[-1], self.c_bulk.total)
        self.assertTrue(all(b >= a for a, b in zip(offsets, offsets[1:])))
        for s in range(0, STEPS, 29):
            self.assertEqual(self.c_bulk.step_count(s),
                             offsets[s + 1] - offsets[s])

    def test_bulk_equals_scalar_every_step(self):
        for step in range(0, STEPS, 11):
            self.assertEqual(self.c_bulk.step_records(step),
                             self.scalar.step_records(step))

    def test_bulk_matches_reference_and_step_view(self):
        for step in (0, 1, 500, 999):
            q = self.scalar.schedule.q_at(step)
            expect = ref.step_members(self.scalar.root, step, N, q)
            self.assertEqual(list(self.c_bulk.step_records(step)), expect)
            ps = self.c_bulk.step(step)
            self.assertEqual(ps.records, tuple(expect))
            self.assertEqual(len(ps.samples), len(expect))

    def test_stream_is_complete_and_ordered(self):
        pairs = list(self.c_bulk.all_records_stream())
        self.assertEqual(len(pairs), self.c_bulk.total)
        # per-step records ascending, steps in order
        seen_steps = {}
        for s, r in pairs:
            seen_steps.setdefault(s, []).append(r)
        for s, rs in seen_steps.items():
            self.assertEqual(rs, sorted(rs))

    def test_buffer_is_compact_int32(self):
        # one int32 per included record plus the offset and q tables
        expect = 4 * self.c_bulk.total + 8 * (STEPS + 1) + 8 * STEPS
        self.assertEqual(self.c_bulk.buffer_bytes(), expect)
        self.assertLess(self.c_bulk.buffer_bytes(), 4 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
