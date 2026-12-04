"""Phase 13.3 Biological Constraint Engine composing ConstraintPipeline with hard/soft/uncertain semantics."""

from __future__ import annotations

from typing import List, Optional, Sequence, Set

from evanthea.data.schemas import Mutation
from evanthea.evolution.individual import Individual
from evanthea.mutation.constraints import ConstraintPipeline, ProtectedPositionsConstraint, MaxMutationCountConstraint
from evanthea.optimization.constraints.feasibility import (
    AggregationAndChargeSoftRule,
    ConstraintEvaluationItem,
    DisallowedSequencePatternRule,
    FeasibilityAssessment,
    SequenceValidityRule,
)


class BiologicalConstraintEngine:
    """Evaluates hard, soft, and epistemic-uncertainty constraints without duplicating ConstraintPipeline."""

    def __init__(
        self,
        wildtype_sequence: str,
        max_mutations: int = 4,
        protected_positions: Optional[Set[int]] = None,
        disallowed_residues: Optional[Set[str]] = None,
        max_hydrophobic_patch_delta: float = 0.70,
        max_abs_charge_delta: float = 3.0,
        max_epistemic_z: float = 2.5,
        uncertainty_scale: float = 1.0,
        existing_pipeline: Optional[ConstraintPipeline] = None,
    ) -> None:
        self.wildtype_sequence = wildtype_sequence
        self.max_epistemic_z = max_epistemic_z
        self.uncertainty_scale = max(uncertainty_scale, 1e-4)

        if existing_pipeline is not None:
            self.hard_pipeline = existing_pipeline
        else:
            hard_rules = [MaxMutationCountConstraint(max_mutations=max_mutations)]
            if protected_positions:
                hard_rules.append(ProtectedPositionsConstraint(protected_positions=protected_positions))
            self.hard_pipeline = ConstraintPipeline(constraints=hard_rules)

        self.validity_rule = SequenceValidityRule()
        self.pattern_rule = DisallowedSequencePatternRule(disallowed_mut_residues=disallowed_residues)
        self.soft_rule = AggregationAndChargeSoftRule(
            max_hydrophobic_patch_delta=max_hydrophobic_patch_delta,
            max_abs_charge_delta=max_abs_charge_delta,
        )

    def assess(
        self,
        individual: Individual,
        epistemic_uncertainty: Optional[float] = None,
    ) -> FeasibilityAssessment:
        """Evaluates all hard, soft, and uncertain constraints and synchronizes Individual.is_feasible."""
        wt_seq = self.wildtype_sequence
        cand_seq = individual.sequence
        muts = list(individual.mutations)
        items: List[ConstraintEvaluationItem] = []

        # 1. Existing hard ConstraintPipeline
        pipe_ok, pipe_reasons = self.hard_pipeline.evaluate(wt_seq, muts, cand_seq)
        if not pipe_ok:
            for r in pipe_reasons:
                items.append(
                    ConstraintEvaluationItem(
                        constraint_name="constraint_pipeline",
                        severity="hard",
                        passed=False,
                        violation_magnitude=1.0,
                        reason=r,
                    )
                )
        else:
            items.append(ConstraintEvaluationItem(constraint_name="constraint_pipeline", severity="hard", passed=True))

        # 2. Sequence validity + pattern hard rules
        items.append(self.validity_rule.check(wt_seq, cand_seq, muts))
        items.append(self.pattern_rule.check(wt_seq, cand_seq, muts))

        # 3. Soft biophysical patch & charge balance rule
        items.append(self.soft_rule.check(wt_seq, cand_seq, muts))

        # 4. Uncertain constraint (flags abnormally high epistemic uncertainty without falsely claiming invalid biology)
        unc_val = epistemic_uncertainty
        if unc_val is None:
            unc_val = individual.fitness_values.get("predicted_function_uncertainty")
        if unc_val is not None:
            z_unc = float(unc_val) / self.uncertainty_scale
            passed_u = z_unc <= self.max_epistemic_z
            items.append(
                ConstraintEvaluationItem(
                    constraint_name="epistemic_uncertainty_gate",
                    severity="uncertain",
                    passed=passed_u,
                    violation_magnitude=max(0.0, z_unc - self.max_epistemic_z),
                    reason=None if passed_u else f"High epistemic uncertainty z={z_unc:.2f} > {self.max_epistemic_z}",
                )
            )

        hard_viol = sum(it.violation_magnitude for it in items if it.severity == "hard" and not it.passed)
        soft_viol = sum(it.violation_magnitude for it in items if it.severity == "soft" and not it.passed)
        unc_flag = any(it.severity == "uncertain" and not it.passed for it in items)
        all_reasons = [f"[{it.severity.upper()}] {it.reason}" for it in items if not it.passed and it.reason]

        assessment = FeasibilityAssessment(
            is_hard_feasible=(hard_viol <= 1e-12),
            is_soft_feasible=(soft_viol <= 1e-12),
            is_uncertain_flagged=unc_flag,
            hard_violation_score=float(hard_viol),
            soft_penalty_score=float(soft_viol),
            items=items,
            violations=all_reasons,
        )

        # Sync directly onto Individual cleanly
        individual.is_feasible = assessment.is_hard_feasible
        individual.feasibility_violations = list(all_reasons)
        individual.metadata["feasibility"] = {
            "is_hard_feasible": assessment.is_hard_feasible,
            "is_soft_feasible": assessment.is_soft_feasible,
            "is_uncertain_flagged": assessment.is_uncertain_flagged,
            "hard_violation_score": assessment.hard_violation_score,
            "soft_penalty_score": assessment.soft_penalty_score,
        }
        return assessment

    def assess_population(self, individuals: Sequence[Individual]) -> List[FeasibilityAssessment]:
        return [self.assess(ind) for ind in individuals]
