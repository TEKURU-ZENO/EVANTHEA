"""Phase 13.3 Hard, Soft, and Uncertain Biological Constraint Contracts extending mutation.constraints."""

from __future__ import annotations

from typing import List, Literal, Optional, Set
from pydantic import BaseModel, Field

from evanthea.constants import STANDARD_AMINO_ACIDS
from evanthea.data.schemas import Mutation
from evanthea.mutation.constraints import compute_charge_delta
from evanthea.optimization.objectives.evaluator import KYTE_DOOLITTLE

ConstraintSeverity = Literal["hard", "soft", "uncertain"]


class ConstraintEvaluationItem(BaseModel):
    """Single constraint outcome with explicit severity and continuous violation magnitude."""

    constraint_name: str
    severity: ConstraintSeverity
    passed: bool
    violation_magnitude: float = 0.0
    reason: Optional[str] = None


class FeasibilityAssessment(BaseModel):
    """Complete multi-level feasibility summary attached to an Individual."""

    is_hard_feasible: bool = True
    is_soft_feasible: bool = True
    is_uncertain_flagged: bool = False
    hard_violation_score: float = 0.0
    soft_penalty_score: float = 0.0
    items: List[ConstraintEvaluationItem] = Field(default_factory=list)
    violations: List[str] = Field(default_factory=list)


class SequenceValidityRule:
    """Hard check for canonical amino acids and length consistency."""

    name = "sequence_validity"
    severity: ConstraintSeverity = "hard"

    def check(self, wt_seq: str, cand_seq: str, muts: List[Mutation]) -> ConstraintEvaluationItem:
        valid_set = set(STANDARD_AMINO_ACIDS)
        if len(cand_seq) != len(wt_seq):
            return ConstraintEvaluationItem(
                constraint_name=self.name,
                severity=self.severity,
                passed=False,
                violation_magnitude=abs(len(cand_seq) - len(wt_seq)) + 1.0,
                reason=f"Sequence length {len(cand_seq)} != reference {len(wt_seq)}",
            )
        bad = [aa for aa in cand_seq if aa not in valid_set]
        if bad:
            return ConstraintEvaluationItem(
                constraint_name=self.name,
                severity=self.severity,
                passed=False,
                violation_magnitude=float(len(bad)),
                reason=f"Non-canonical residue(s): {bad[:5]}",
            )
        return ConstraintEvaluationItem(constraint_name=self.name, severity=self.severity, passed=True)


class DisallowedSequencePatternRule:
    """Hard check rejecting homopolymer runs (e.g. >= 5 identical consecutive residues) or disallowed residues."""

    name = "sequence_patterns"
    severity: ConstraintSeverity = "hard"

    def __init__(self, max_homopolymer_run: int = 5, disallowed_mut_residues: Optional[Set[str]] = None) -> None:
        self.max_homopolymer_run = max_homopolymer_run
        self.disallowed_mut_residues = {r.upper() for r in (disallowed_mut_residues or set())}

    def check(self, wt_seq: str, cand_seq: str, muts: List[Mutation]) -> ConstraintEvaluationItem:
        for m in muts:
            if m.mut_residue in self.disallowed_mut_residues:
                return ConstraintEvaluationItem(
                    constraint_name=self.name,
                    severity=self.severity,
                    passed=False,
                    violation_magnitude=1.0,
                    reason=f"Disallowed mutation residue {m.to_string()}",
                )
        mut_positions = {m.position_1based - 1 for m in muts}
        if not mut_positions and cand_seq != wt_seq:
            mut_positions = {i for i, (a, b) in enumerate(zip(wt_seq, cand_seq)) if a != b}
            if len(cand_seq) > len(wt_seq):
                mut_positions.update(range(len(wt_seq), len(cand_seq)))

        run = 1
        run_touches_mut = 0 in mut_positions
        worst_novel = 1
        for i in range(1, len(cand_seq)):
            if cand_seq[i] == cand_seq[i - 1]:
                run += 1
                run_touches_mut = run_touches_mut or (i in mut_positions)
            else:
                if run_touches_mut and run > worst_novel:
                    worst_novel = run
                run = 1
                run_touches_mut = i in mut_positions
        if run_touches_mut and run > worst_novel:
            worst_novel = run
        if worst_novel >= self.max_homopolymer_run:
            return ConstraintEvaluationItem(
                constraint_name=self.name,
                severity=self.severity,
                passed=False,
                violation_magnitude=float(worst_novel - self.max_homopolymer_run + 1),
                reason=f"Homopolymer run length {worst_novel} >= {self.max_homopolymer_run}",
            )
        return ConstraintEvaluationItem(constraint_name=self.name, severity=self.severity, passed=True)


class AggregationAndChargeSoftRule:
    """Soft biophysical check discouraging hydrophobic aggregation patches & large net charge shifts."""

    name = "biophysical_aggregation_charge"
    severity: ConstraintSeverity = "soft"

    def __init__(self, max_hydrophobic_patch_delta: float = 0.70, max_abs_charge_delta: float = 3.0) -> None:
        self.max_hydrophobic_patch_delta = max_hydrophobic_patch_delta
        self.max_abs_charge_delta = max_abs_charge_delta

    def check(self, wt_seq: str, cand_seq: str, muts: List[Mutation]) -> ConstraintEvaluationItem:
        w = min(5, len(cand_seq))
        kd = [KYTE_DOOLITTLE.get(aa, 0.0) for aa in cand_seq]
        wt_kd = [KYTE_DOOLITTLE.get(aa, 0.0) for aa in wt_seq]
        patch_delta = max(
            0.0,
            max(sum(kd[i : i + w]) / w for i in range(0, max(1, len(kd) - w + 1)))
            - max(sum(wt_kd[i : i + w]) / w for i in range(0, max(1, len(wt_kd) - w + 1))),
        )
        chg_delta = abs(compute_charge_delta(muts))
        viol = max(0.0, patch_delta - self.max_hydrophobic_patch_delta) + 0.35 * max(
            0.0, chg_delta - self.max_abs_charge_delta
        )
        if viol > 0.0:
            return ConstraintEvaluationItem(
                constraint_name=self.name,
                severity=self.severity,
                passed=False,
                violation_magnitude=float(viol),
                reason=f"Soft biophysical excess (patch_delta={patch_delta:.2f}, |dQ|={chg_delta:.1f})",
            )
        return ConstraintEvaluationItem(constraint_name=self.name, severity=self.severity, passed=True)
