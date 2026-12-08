"""Phase 17.9 Candidate Dossier Engine Preserving End-to-End Provenance & Computational-vs-Measured Split."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from evanthea.active_learning.acquisition_engine import AcquisitionDecisionRecord
from evanthea.evolution.individual import Individual
from evanthea.uncertainty.aggregation import MultiSourceUncertaintyAggregator
from evanthea.verification import ExactMatchExperimentalEvaluator, canonical_mutation_key
from evanthea.workbench.schemas.execution_state import CandidateDossierRecord


class CandidateDossierEngine:
    """Constructs auditable candidate dossiers strictly distinguishing predictions from experimental truth."""

    def __init__(
        self,
        experiment_id: str,
        spec_sha256: str,
        target_id: str,
        target_role: str,
        evaluation_track: str,
        uncertainty_aggregator: Optional[MultiSourceUncertaintyAggregator] = None,
    ) -> None:
        self.experiment_id = experiment_id
        self.spec_sha256 = spec_sha256
        self.target_id = target_id
        self.target_role = target_role
        self.evaluation_track = evaluation_track
        self.uncertainty_aggregator = uncertainty_aggregator

    def build_dossiers(
        self,
        candidates: Sequence[Individual],
        acquisition_decisions: Optional[Sequence[AcquisitionDecisionRecord]] = None,
        exact_evaluator: Optional[ExactMatchExperimentalEvaluator] = None,
        posthoc_verify: bool = False,
        top_k: int = 25,
    ) -> List[CandidateDossierRecord]:
        dec_by_hash: Dict[str, AcquisitionDecisionRecord] = {
            d.sequence_hash: d for d in (acquisition_decisions or [])
        }
        sorted_cands = sorted(
            candidates,
            key=lambda ind: (
                1 if ind.is_feasible else 0,
                float(ind.fitness_values.get("predicted_function", -1e9)),
                ind.sequence_hash,
            ),
            reverse=True,
        )[: max(1, top_k)]

        dossiers: List[CandidateDossierRecord] = []
        for rank_idx, ind in enumerate(sorted_cands, start=1):
            sh = ind.sequence_hash
            mut_key = canonical_mutation_key(ind.mutations)
            st_meta = ind.metadata.get("structural") or {}
            feas_meta = ind.metadata.get("feasibility") or {}
            st_ev_class = str(st_meta.get("evidence_class", "UNAVAILABLE"))

            st_metrics: Dict[str, Optional[float]] = {
                "structural_plausibility": st_meta.get("structural_plausibility"),
                "local_packing_compatibility": st_meta.get("local_packing_compatibility"),
                "interaction_preservation": st_meta.get("interaction_preservation"),
                "ensemble_robustness": st_meta.get("ensemble_robustness"),
                "structural_uncertainty": st_meta.get("structural_uncertainty"),
            }

            if self.uncertainty_aggregator is not None:
                u_rep = self.uncertainty_aggregator.assess(ind.mutations, sequence=ind.sequence, variant_id=ind.id)
                u_vec: Dict[str, Optional[float]] = {k: v for k, v in u_rep.uncertainty_vector.items()}
                interval = {
                    "lower": u_rep.prediction_interval.lower,
                    "upper": u_rep.prediction_interval.upper,
                    "nominal_coverage": u_rep.prediction_interval.nominal_coverage,
                    "method": u_rep.prediction_interval.method,
                }
                is_ood = bool(u_rep.out_of_distribution)
            else:
                raw_u = float(ind.fitness_values.get("predicted_function_uncertainty", 0.0))
                pm = float(ind.fitness_values.get("predicted_function", 0.0))
                u_vec = {
                    "aleatoric": None,
                    "epistemic": raw_u,
                    "model_disagreement": None,
                    "structural_uncertainty": st_metrics.get("structural_uncertainty"),
                    "distributional_ood": None,
                    "data_missingness": 1.0 if st_ev_class == "UNAVAILABLE" else 0.0,
                    "calibration_uncertainty": None,
                }
                interval = {
                    "lower": pm - 1.645 * raw_u,
                    "upper": pm + 1.645 * raw_u,
                    "nominal_coverage": 0.90,
                    "method": "uncalibrated_surrogate_std",
                }
                is_ood = False

            obj_ev: Dict[str, str] = {}
            for k in ind.fitness_values:
                if "structural" in k or "interaction" in k or "ensemble" in k:
                    obj_ev[k] = f"STRUCTURAL_INFERENCE:{st_ev_class}"
                elif "uncertainty" in k:
                    obj_ev[k] = "UNCERTAINTY_ESTIMATE"
                elif "novelty" in k or "stability_solubility" in k:
                    obj_ev[k] = "DERIVED_SCORE"
                else:
                    obj_ev[k] = "MODEL_PREDICTION"

            ver_status: str = "UNMEASURED"
            exp_score: Optional[float] = None
            limitations: List[str] = [
                "All search-time scores are computational estimates, not wet-lab confirmations."
            ]
            if st_ev_class == "UNAVAILABLE":
                limitations.append("3D structural coordinates unavailable or unmapped for this variant.")
            if is_ood:
                limitations.append("Candidate flagged outside training applicability domain (OOD).")

            if posthoc_verify and exact_evaluator is not None:
                hit = exact_evaluator.lookup(sh, mut_key)
                if hit is not None:
                    ver_status = "EXACT_MATCH_POSTHOC_VERIFIED"
                    exp_score = float(hit[0])
                else:
                    limitations.append("No exact experimental match exists in held-out assay dataset (UNMEASURED).")

            dec = dec_by_hash.get(sh)
            dossiers.append(
                CandidateDossierRecord(
                    experiment_id=self.experiment_id,
                    spec_sha256=self.spec_sha256,
                    target_id=self.target_id,
                    target_role=self.target_role,
                    evaluation_track=self.evaluation_track,
                    rank=rank_idx,
                    variant_id=ind.id,
                    sequence_hash=sh,
                    canonical_mutations=mut_key,
                    num_mutations=len(ind.mutations),
                    sequence=ind.sequence,
                    generation_discovered=ind.generation,
                    parent_ids=list(ind.parent_ids),
                    origin_operator=str(ind.variant.metadata.get("origin", "workbench")),
                    is_hard_feasible=bool(ind.is_feasible),
                    is_soft_feasible=bool(feas_meta.get("is_soft_feasible", True)),
                    feasibility_violations=list(ind.feasibility_violations),
                    computational_objectives={k: float(v) for k, v in ind.fitness_values.items()},
                    objective_evidence_classes=obj_ev,
                    structural_evidence_class=st_ev_class,
                    structural_metrics=st_metrics,
                    uncertainty_vector=u_vec,
                    calibrated_interval_90=interval,
                    out_of_distribution=is_ood,
                    acquisition_decision_id=dec.decision_id if dec is not None else None,
                    acquisition_rationale=dec.rationale if dec is not None else None,
                    experimental_verification_status=ver_status,  # type: ignore[arg-type]
                    posthoc_experimental_score=exp_score,
                    limitations=limitations,
                )
            )
        return dossiers
