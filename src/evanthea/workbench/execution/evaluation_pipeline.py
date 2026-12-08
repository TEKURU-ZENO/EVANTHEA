"""Phase 17.4 & 17.5 Fault-Tolerant Unified Evaluation & Decision Pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from evanthea.data.schemas import Mutation
from evanthea.evolution.individual import Individual
from evanthea.structure.integration.structural_objectives import (
    StructuralObjectiveAdapter,
    StructuralObjectiveBundle,
)
from evanthea.structure.schemas import StructuralEvidenceClass
from evanthea.uncertainty.aggregation import MultiSourceUncertaintyAggregator
from evanthea.uncertainty.schemas import MultiSourceUncertaintyReport
from evanthea.workbench.monitoring.experiment_monitor import ExperimentMonitor
from evanthea.workbench.resources.compute_manager import ComputeResourceManager


class FaultSafeStructuralAdapter(StructuralObjectiveAdapter):
    """Wraps StructuralObjectiveAdapter so structural errors degrade cleanly to UNAVAILABLE/None (never zero-filled)."""

    def __init__(
        self,
        delegate: StructuralObjectiveAdapter,
        monitor: Optional[ExperimentMonitor] = None,
    ) -> None:
        self._delegate = delegate
        self.profile = delegate.profile
        self.mode = delegate.mode
        self._wt_amber_lookup = getattr(delegate, "_wt_amber_lookup", {})
        self._monitor = monitor
        self.error_count: int = 0

    def evaluate_mutations(self, mutations: Sequence[Mutation], variant_id: str = "VAR") -> StructuralObjectiveBundle:
        try:
            return self._delegate.evaluate_mutations(mutations, variant_id=variant_id)
        except Exception as exc:
            self.error_count += 1
            msg = f"structural_evaluator_exception ({variant_id}): {exc}"
            if self._monitor is not None:
                self._monitor.notify_failure("structural_evaluation", msg)
            return StructuralObjectiveBundle(
                structural_plausibility=None,
                local_packing_compatibility=None,
                interaction_preservation=None,
                ensemble_robustness=None,
                structural_uncertainty=1.0,
                evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                missing_reason=msg,
            )


@dataclass
class CandidatePipelineAssessment:
    """Unified multi-source assessment of a candidate preserving provenance and missingness."""

    sequence_hash: str
    is_duplicate_cached: bool
    structural_bundle: Optional[StructuralObjectiveBundle]
    uncertainty_report: Optional[MultiSourceUncertaintyReport]


class EvaluationPipeline:
    """Coordinates deduplication, structural evidence, uncertainty estimation, and UCAL batch selection."""

    def __init__(
        self,
        compute_manager: ComputeResourceManager,
        structural_adapter: Optional[StructuralObjectiveAdapter] = None,
        uncertainty_aggregator: Optional[MultiSourceUncertaintyAggregator] = None,
        monitor: Optional[ExperimentMonitor] = None,
    ) -> None:
        self.compute_manager = compute_manager
        self.monitor = monitor
        self.structural_adapter: Optional[StructuralObjectiveAdapter] = (
            FaultSafeStructuralAdapter(structural_adapter, monitor=monitor)
            if structural_adapter is not None and not isinstance(structural_adapter, FaultSafeStructuralAdapter)
            else structural_adapter
        )
        self.uncertainty_aggregator = uncertainty_aggregator

    def submit_and_deduplicate(
        self,
        candidates: Sequence[Individual],
        generation: int = 0,
    ) -> Tuple[List[Individual], List[Individual]]:
        """Partitions submitted candidates into (novel_candidates, duplicate_cached_candidates) with explicit ledger events."""
        novel: List[Individual] = []
        duplicates: List[Individual] = []
        seen_in_batch: set[str] = set()
        for ind in candidates:
            sh = ind.sequence_hash
            if sh in seen_in_batch:
                self.compute_manager.duplicate_submissions_prevented += 1
                c_before = self.compute_manager.scheduler.tracker.compute_units_total
                self.compute_manager.scheduler.mark_evaluated(
                    sh,
                    candidate_id=ind.id,
                    generation=generation,
                    emit_hook=False,
                )
                c_delta = self.compute_manager.scheduler.tracker.compute_units_total - c_before
                self.compute_manager.record_ledger_event(
                    candidate_id=ind.id,
                    cache_key=sh,
                    status="DUPLICATE_EVALUATION_REQUEST",
                    generation=generation,
                    compute_units_delta=c_delta,
                )
                duplicates.append(ind)
            elif not self.compute_manager.record_submission_check(sh, candidate_id=ind.id, generation=generation):
                duplicates.append(ind)
            else:
                seen_in_batch.add(sh)
                novel.append(ind)
        return novel, duplicates

    def assess_candidate_evidence(self, ind: Individual) -> CandidatePipelineAssessment:
        sh = ind.sequence_hash
        is_dup = self.compute_manager.is_already_evaluated(sh)
        st_bundle = (
            self.structural_adapter.evaluate_mutations(ind.mutations, variant_id=ind.id)
            if self.structural_adapter is not None
            else None
        )
        u_rep = (
            self.uncertainty_aggregator.assess(ind.mutations, sequence=ind.sequence, variant_id=ind.id)
            if self.uncertainty_aggregator is not None
            else None
        )
        return CandidatePipelineAssessment(
            sequence_hash=sh,
            is_duplicate_cached=is_dup,
            structural_bundle=st_bundle,
            uncertainty_report=u_rep,
        )

    def summarize_generation_evidence(self, individuals: Sequence[Individual]) -> Dict[str, float]:
        if not individuals:
            return {
                "mean_epistemic_uncertainty": 0.0,
                "ood_candidate_fraction": 0.0,
                "structural_coverage_fraction": 0.0,
            }
        epi_vals: List[float] = []
        ood_flags: List[float] = []
        st_avail: List[float] = []
        for ind in individuals:
            st_meta = ind.metadata.get("structural") or {}
            st_ok = st_meta.get("structural_plausibility") is not None
            st_avail.append(1.0 if st_ok else 0.0)
            if self.uncertainty_aggregator is not None:
                rep = self.uncertainty_aggregator.assess(ind.mutations, sequence=ind.sequence, variant_id=ind.id)
                epi_vals.append(float(rep.overall_epistemic_score))
                ood_flags.append(1.0 if rep.out_of_distribution else 0.0)
            else:
                epi_vals.append(float(ind.fitness_values.get("predicted_function_uncertainty", 0.0)))
                ood_flags.append(0.0)
        return {
            "mean_epistemic_uncertainty": float(sum(epi_vals) / len(epi_vals)),
            "ood_candidate_fraction": float(sum(ood_flags) / len(ood_flags)),
            "structural_coverage_fraction": float(sum(st_avail) / len(st_avail)),
        }
