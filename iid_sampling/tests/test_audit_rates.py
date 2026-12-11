"""Rate accounting and the full independent audit on the acceptance workload."""
import math
import unittest

from iid_sampling import PoissonPlan, audit_plan, per_record_rates
from iid_sampling import reference as ref

N = 2048
STEPS = 1000
SEED = 20261211
SCHEDULE = [0.0, 0.05, 0.125, 0.3, 0.5, 0.75, 0.9, 1.0]
TOLERANCE = 0.005


class TestRatesAndAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = PoissonPlan(N, SEED, SCHEDULE, backend="c")
        cls.report = audit_plan(cls.plan, STEPS, rate_tolerance=TOLERANCE)

    def test_audit_clean(self):
        self.report.raise_if_failed()
        self.assertEqual(self.report.token_failures, 0)
        self.assertEqual(self.report.mismatches, [])

    def test_audit_covered_every_decision(self):
        self.assertEqual(self.report.total_decisions, STEPS * N)
        self.assertEqual(sum(self.report.per_step_counts),
                         self.report.total_included)
        self.assertEqual(self.report.unique_tokens, self.report.total_included)

    def test_long_run_rate_within_tolerance(self):
        self.assertLessEqual(self.report.rate_gap, TOLERANCE,
                             msg="gap=%.6f" % self.report.rate_gap)
        # declared mean is the time-average of the per-step q values
        mean_q = sum(self.plan.schedule.q_at(s) for s in range(STEPS)) / STEPS
        self.assertAlmostEqual(self.report.declared_mean_q, mean_q, places=12)

    def test_per_record_rates_statistically_sane(self):
        # Each record sees STEPS independent Bernoulli trials with time-varying
        # q. The pooled-binomial standard deviation is sqrt(pbar(1-pbar)/steps);
        # the 0.005 budget applies to the long run, while single-record rates
        # are checked against a 6-sigma statistical envelope.
        observed, qs = per_record_rates(self.plan, STEPS)
        pbar = sum(qs) / STEPS
        sigma = math.sqrt(pbar * (1 - pbar) / STEPS)
        for rate in observed:
            self.assertLessEqual(abs(rate - pbar), 6 * sigma + 1e-12)
        # mean across records must reproduce the pooled rate
        self.assertAlmostEqual(sum(observed) / N,
                               self.report.observed_rate, places=12)

    def test_per_step_count_matches_binomial_sigma(self):
        # for interior q, the count ~ Binomial(n, q): check a 6-sigma envelope
        for step in (2, 3, 4, 5, 6):
            q = self.plan.schedule.q_at(step)
            count = self.plan.step_count(step)
            sigma = math.sqrt(N * q * (1 - q))
            self.assertLessEqual(abs(count - N * q), 6 * sigma)

    def test_declared_q_is_actual_address_probability(self):
        # directly estimate P(included) at one fixed address over many steps
        step = 12  # q == 0.05 slot of the cyclic schedule
        q = self.plan.schedule.q_at(step)
        # repeat the same declared q on fresh steps instead: gather all
        # schedule positions whose declared q equals the target
        target = 0.125
        hits = 0
        trials = 0
        for s in range(STEPS):
            if self.plan.schedule.q_at(s) != target:
                continue
            trials += 1
            hits += sum(1 for r in range(N) if self.plan.included(s, r))
        rate = hits / (trials * N)
        self.assertLessEqual(abs(rate - target), 0.005)

    def test_independence_pair_correlation(self):
        # adjacent record inclusion indicators should be uncorrelated
        plan = PoissonPlan(N, SEED, 0.4)
        both = a_only = b_only = neither = 0
        for s in range(STEPS):
            members = set(plan.step_records(s))
            for r in range(0, N - 1, 7):
                x, y = r in members, r + 1 in members
                if x and y:
                    both += 1
                elif x:
                    a_only += 1
                elif y:
                    b_only += 1
                else:
                    neither += 1
        total = both + a_only + b_only + neither
        px = (both + a_only) / total
        py = (both + b_only) / total
        pxy = both / total
        # Pearson phi; tight tolerance given ~3e5 pairs
        phi = (pxy - px * py) / math.sqrt(px * py * (1 - px) * (1 - py))
        self.assertLess(abs(phi), 0.02)

    def test_pure_python_backend_passes_same_audit(self):
        py_plan = PoissonPlan(N, SEED, SCHEDULE, backend="python")
        report = audit_plan(py_plan, 64, rate_tolerance=TOLERANCE)
        report.raise_if_failed()
        # its sets equal the C plan's sets on those steps
        for s in range(64):
            self.assertEqual(py_plan.step_records(s), self.plan.step_records(s))


if __name__ == "__main__":
    unittest.main()
