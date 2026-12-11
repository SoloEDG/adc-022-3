"""Real spawn-based multi-process equivalence across worker counts."""
import unittest

from iid_sampling import PoissonPlan, run_plan_sharded, run_step_sharded

N = 2048
STEPS = 1000
SEED = 20261211
SCHEDULE = [0.0, 0.05, 0.125, 0.3, 0.5, 0.75, 0.9, 1.0]
WORKER_COUNTS = (1, 2, 3, 4)


class TestMultiProcess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = PoissonPlan(N, SEED, SCHEDULE, backend="c")
        # canonical single-process answer, produced by the same pure function
        cls.canonical = [cls.plan.step_records(s) for s in range(STEPS)]
        cls.runs = {}
        for w in WORKER_COUNTS:
            cls.runs[w] = run_plan_sharded(cls.plan, STEPS, w)

    def test_every_worker_count_reproduces_every_step(self):
        for w in WORKER_COUNTS:
            self.assertEqual(len(self.runs[w]), STEPS)
            for step, ids, words in self.runs[w]:
                self.assertEqual(ids, self.canonical[step],
                                 "workers=%d step=%d" % (w, step))

    def test_words_are_identical_across_processes(self):
        for step in range(0, STEPS, 37):
            expect_words = tuple(self.plan.word(step, r)
                                 for r in self.canonical[step])
            for w in WORKER_COUNTS:
                _, ids, words = self.runs[w][step]
                self.assertEqual(words, expect_words)
                self.assertEqual(ids, self.canonical[step])

    def test_shards_are_disjoint_and_complete(self):
        # direct shard contract at a few steps for every supported count
        for step in (0, 3, 500, 999):
            for w in WORKER_COUNTS:
                pieces = [self.plan.shard_records(step, w, k)
                          for k in range(w)]
                # disjoint
                joined = [r for piece in pieces for r in piece]
                self.assertEqual(len(joined), len(set(joined)))
                self.assertEqual(sorted(joined), list(self.canonical[step]))

    def test_one_step_helper_matches(self):
        ids, words = run_step_sharded(self.plan, 17, 3)
        self.assertEqual(ids, self.canonical[17])
        self.assertEqual(words, tuple(self.plan.word(17, r) for r in ids))

    def test_worker_count_change_mid_run_is_safe(self):
        # emulate changing process topology after a restart boundary
        first = run_plan_sharded(self.plan, 500, 2)
        second = run_plan_sharded(self.plan, 1000, 4)
        for step in range(500):
            self.assertEqual(first[step][1], second[step][1])
        for step in range(500, 1000):
            self.assertEqual(second[step][1], self.canonical[step])


if __name__ == "__main__":
    unittest.main()
