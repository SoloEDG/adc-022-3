"""Independent audit: cross-check the engine against the pure-Python oracle.

Every decision of every step is recomputed independently (no engine code in the
hot comparison path), including the exact threshold, every random word, every
membership decision and every rendered token.  Rates are measured both per
record and pooled over the whole run.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import reference as ref
from .engine import PoissonPlan
from .identity import make_participation, verify_token


@dataclass
class AuditReport:
    steps: int
    n: int
    ok: bool
    mismatches: List[str] = field(default_factory=list)
    declared_mean_q: float = 0.0
    observed_rate: float = 0.0
    rate_gap: float = 0.0
    per_record_max_gap: float = 0.0
    per_record_min_gap: float = 0.0
    total_decisions: int = 0
    total_included: int = 0
    per_step_counts: List[int] = field(default_factory=list)
    token_failures: int = 0
    unique_tokens: int = 0
    backend: str = ""

    def raise_if_failed(self):
        if not self.ok:
            head = "audit failed with %d mismatch(es); first: %s" % (
                len(self.mismatches), self.mismatches[:3])
            raise AssertionError(head)


def audit_plan(plan: PoissonPlan, steps: int,
               rate_tolerance: float = 0.005) -> AuditReport:
    """Full independent verification of ``steps`` x ``plan.n`` decisions."""
    if steps < 1:
        raise ValueError("steps must be positive")
    root = plan.root
    n = plan.n
    report = AuditReport(steps=steps, n=n, ok=True, backend=plan.backend.backend_name)

    declared_sum = 0.0
    included_total = 0
    decisions_total = 0
    # per-record inclusion tallies, streamed (one integer each, not a token set)
    per_record_hits = [0] * n
    token_set = set()

    for step in range(steps):
        q = plan.schedule.q_at(step)
        t_ref = ref.threshold(q)
        declared_sum += q

        # 1) engine output under audit
        ps = plan.step(step)
        engine_ids = list(ps.records)
        ref_ids = ref.step_members(root, step, n, q)
        report.per_step_counts.append(len(engine_ids))

        if ps.threshold != t_ref:
            report.ok = False
            report.mismatches.append("step %d threshold %d != ref %d"
                                     % (step, ps.threshold, t_ref))
        if engine_ids != ref_ids:
            report.ok = False
            report.mismatches.append("step %d membership mismatch" % step)

        # 2) word-for-word address check, independent of the membership list
        for r in range(n):
            u_ref = ref.address_word(root, step, r)
            u_eng = plan.word(step, r)
            if u_ref != u_eng:
                report.ok = False
                report.mismatches.append(
                    "word mismatch step=%d record=%d engine=%d ref=%d"
                    % (step, r, u_eng, u_ref))
                if len(report.mismatches) > 20:
                    report.raise_if_failed()
            expect_in = u_ref < t_ref if 0.0 < q < 1.0 else (q >= 1.0)
            if expect_in:
                per_record_hits[r] += 1
                included_total += 1
            decisions_total += 1

        # 3) identities/tokens: recompute and verify each one
        for slot, r in enumerate(engine_ids):
            sample = ps.samples[slot]
            u_ref = ref.address_word(root, step, r)
            expect = make_participation(step, r, slot, u_ref)
            if sample.token != expect.token or sample.word != u_ref or sample.slot != slot:
                report.token_failures += 1
                report.ok = False
                report.mismatches.append(
                    "identity mismatch step=%d record=%d" % (step, r))
            check = verify_token(sample.token, root)
            if not check["valid"]:
                report.token_failures += 1
                report.ok = False
                report.mismatches.append(
                    "token failed independent verify step=%d record=%d" % (step, r))
            token_set.add(sample.token)

    report.total_decisions = decisions_total
    report.total_included = included_total
    report.unique_tokens = len(token_set)
    report.declared_mean_q = declared_sum / steps
    report.observed_rate = included_total / decisions_total
    report.rate_gap = abs(report.observed_rate - report.declared_mean_q)

    # per-record rates (each record had exactly `steps` independent trials)
    mean_declared_q = sum(plan.schedule.q_at(s) for s in range(steps)) / steps
    per_record = [abs(h / steps - mean_declared_q) for h in per_record_hits]
    report.per_record_max_gap = max(per_record)
    report.per_record_min_gap = min(per_record)

    # token uniqueness across the whole run (structural + observed)
    if report.unique_tokens != included_total:
        report.ok = False
        report.mismatches.append(
            "duplicate tokens: %d unique vs %d included"
            % (report.unique_tokens, included_total))

    # pooled long-run rate must meet the privacy-budget tolerance
    if report.rate_gap > rate_tolerance:
        report.ok = False
        report.mismatches.append(
            "long-run rate gap %.6f exceeds tolerance %.3f"
            % (report.rate_gap, rate_tolerance))

    return report


def per_record_rates(plan: PoissonPlan, steps: int) -> Tuple[List[float], List[float]]:
    """Return (observed per-record rates, declared per-step q list)."""
    hits = [0] * plan.n
    qs = [plan.schedule.q_at(s) for s in range(steps)]
    for step, q in enumerate(qs):
        if q <= 0.0:
            continue
        if q >= 1.0:
            for r in range(plan.n):
                hits[r] += 1
            continue
        t = ref.threshold(q)
        for r in range(plan.n):
            if ref.address_word(plan.root, step, r) < t:
                hits[r] += 1
    return [h / steps for h in hits], qs
