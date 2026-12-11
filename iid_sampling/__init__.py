"""iid_sampling: per-record independent, replayable, auditable sampling plans.

The plan replaces shuffle-and-cut fixed batches with an independent Bernoulli
decision per record and per step (Poisson sampling).  Every decision is a pure
function of ``(seed, step, record, q)`` -- see SPEC.md -- so the same seed
reproduces the exact same sets, resume never reuses or skips a record, and the
number of data-processing processes only partitions the identical sets.

Public surface:

* :class:`PoissonPlan`, :class:`PlanStep`, :class:`Participation`
* schedules: :class:`ConstantSchedule`, :class:`SequenceSchedule`,
  :class:`FunctionSchedule`
* :class:`CheckpointRunner` for crash-safe execution
* :func:`audit_plan` for the independent cross-check
* :func:`run_plan_sharded` for real multi-process generation
"""
from .engine import (
    PoissonPlan,
    PlanStep,
    ConstantSchedule,
    SequenceSchedule,
    FunctionSchedule,
    Schedule,
    build_native,
)
from .identity import Participation, make_participation, verify_token
from .runner import CheckpointRunner
from .audit import audit_plan, AuditReport, per_record_rates
from .multiproc import run_plan_sharded, run_step_sharded

__all__ = [
    "PoissonPlan",
    "PlanStep",
    "Participation",
    "Schedule",
    "ConstantSchedule",
    "SequenceSchedule",
    "FunctionSchedule",
    "CheckpointRunner",
    "audit_plan",
    "AuditReport",
    "per_record_rates",
    "run_plan_sharded",
    "run_step_sharded",
    "make_participation",
    "verify_token",
    "build_native",
]

__version__ = "1.0.0"
