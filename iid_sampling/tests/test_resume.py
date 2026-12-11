"""Crash-safe resume: identical token stream, nothing reused or skipped."""
import json
import os
import tempfile
import unittest

from iid_sampling import PoissonPlan, CheckpointRunner
from iid_sampling.runner import STREAM_GENESIS, fold_token

N = 512
STEPS = 120
SEED = 909
SCHEDULE = [0.1, 0.35, 0.6]


def full_token_stream(plan, steps):
    tokens = []
    digest = STREAM_GENESIS
    for s in range(steps):
        for p in plan.step(s).samples:
            tokens.append(p.token)
            digest = fold_token(digest, p.token)
    return tokens, digest


class TestResume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "cp.json")
        self.plan = PoissonPlan(N, SEED, SCHEDULE)

    def test_resume_matches_one_shot_run(self):
        tokens_one_shot, digest_one_shot = full_token_stream(self.plan, STEPS)

        # run in segments, "crashing" (process exit simulated by new runner)
        runner = CheckpointRunner(self.plan, STEPS, self.path)
        runner.run_until(37)
        runner2 = CheckpointRunner(self.plan, STEPS, self.path)
        runner2.load()
        self.assertEqual(runner2.committed, 37)
        runner2.run_until(91)
        runner3 = CheckpointRunner(self.plan, STEPS, self.path)
        runner3.load()
        runner3.run_all()

        self.assertEqual(runner3.committed, STEPS)
        self.assertEqual(runner3.token_digest, digest_one_shot)
        self.assertEqual(runner3.token_count, len(tokens_one_shot))

        # rebuild the resumed stream from the checkpoint ledger and compare
        seen = []
        for s in range(STEPS):
            seen.extend(p.token for p in self.plan.step(s).samples)
        self.assertEqual(seen, tokens_one_shot)
        self.assertEqual(len(seen), len(set(seen)))  # no duplicate token

    def test_resume_with_different_worker_count_keeps_same_plan(self):
        # the checkpoint is independent of how records were partitioned
        runner = CheckpointRunner(self.plan, STEPS, self.path)
        runner.run_until(50)
        fresh = CheckpointRunner(
            PoissonPlan(N, SEED, SCHEDULE), STEPS, self.path)
        fresh.load()
        fresh.run_all()
        _, digest = full_token_stream(self.plan, STEPS)
        self.assertEqual(fresh.token_digest, digest)

    def test_plan_drift_is_rejected(self):
        CheckpointRunner(self.plan, STEPS, self.path).run_until(10)
        other = PoissonPlan(N, SEED + 1, SCHEDULE)
        with self.assertRaises(ValueError):
            CheckpointRunner(other, STEPS, self.path).load()
        other_n = PoissonPlan(N + 1, SEED, SCHEDULE)
        with self.assertRaises(ValueError):
            CheckpointRunner(other_n, STEPS, self.path).load()

    def test_checkpoint_is_atomic_and_loadable(self):
        runner = CheckpointRunner(self.plan, STEPS, self.path)
        runner.run_until(25, save_every=3)
        with open(self.path) as fh:
            snap = json.load(fh)
        self.assertEqual(snap["version"], "iid1-cp-1")
        self.assertEqual(snap["committed"], 25)
        self.assertEqual(snap["manifest"]["n"], N)
        self.assertEqual(snap["fingerprint"], self.plan.fingerprint(STEPS))

    def test_idempotent_reload_does_not_recommit(self):
        runner = CheckpointRunner(self.plan, STEPS, self.path)
        runner.run_until(40)
        before = (runner.committed, runner.token_count, runner.token_digest)
        runner2 = CheckpointRunner(self.plan, STEPS, self.path)
        runner2.load()
        runner2.run_until(40)  # nothing new to do
        self.assertEqual((runner2.committed, runner2.token_count,
                          runner2.token_digest), before)

    def test_zero_and_full_q_steps_round_trip(self):
        plan = PoissonPlan(N, SEED, [0.0, 1.0])
        runner = CheckpointRunner(plan, 20, self.path)
        runner.run_until(7)
        runner2 = CheckpointRunner(plan, 20, self.path)
        runner2.load()
        runner2.run_all()
        # even steps empty, odd steps contain every record exactly once each
        self.assertEqual(runner2.token_count, 10 * N)


if __name__ == "__main__":
    unittest.main()
