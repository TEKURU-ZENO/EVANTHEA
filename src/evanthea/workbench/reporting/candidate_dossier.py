"""Phase 17.9 Close-Out Hardened Candidate Dossier Engine: Pareto Portfolio, 6 Rankings & Honest Interval Semantics."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from evanthea.active_learning.acquisition_engine import AcquisitionDecisionRecord
from evanthea.evolution.individual import Individual
from evanthea.uncertainty.aggregation import MultiSourceUncertaintyAggregator
from evanthea.verification import ExactMatchExperimentalEvaluator, canonical_mutation_key
from evanthea.workbench.schemas.execution_state import (
    CalibrationStatusType,
    CandidateDossierRecord,
    CandidateObjectiveRankings,
    DossierPredictionInterval,
    PortfolioSelectionRole,
)


def _dominates(vec_a: Sequence[float], vec_b: Sequence[float]) -> bool:
    ge_all = True
    gt_any = False
    for a, b in zip(vec_a, vec_b):
        if a < b - 1e-12:
            ge_all = False
            break
        if a > b + 1e-12:
            gt_any = True
    return ge_all and gt_any


def _extract_pareto_vector(ind: Individual) -> List[float]:
    if ind.objectives_vector:
        return [0.0 if (x is None or math.isnan(float(x))) else float(x) for x in ind.objectives_vector]
    fv = ind.fitness_values
    vec = [
        float(fv.get("predicted_function", 0.0)),
        float(fv.get("esm2_plausibility", 0.0)),
        float(fv.get("stability_solubility", 0.0)),
        float(fv.get("sequence_novelty", 0.0)),
    ]
    st_meta = ind.metadata.get("structural") or {}
    sp = st_meta.get("structural_plausibility")
    if sp is not None and not math.isnan(float(sp)):
        vec.append(float(sp))
    return vec


def _compute_pareto_front_tiers(cands: Sequence[Individual]) -> Dict[str, int]:
    """Assigns 1-based non-dominated Pareto front tiers (feasible tiers precede infeasible tiers)."""
    tiers: Dict[str, int] = {}
    feasible = [c for c in cands if c.is_feasible]
    infeasible = [c for c in cands if not c.is_feasible]

    vecs = {c.sequence_hash: _extract_pareto_vector(c) for c in feasible}
    remaining = list(feasible)
    current_tier = 1
    while remaining:
        front: List[Individual] = []
        for cand in remaining:
            vc = vecs[cand.sequence_hash]
            dominated = any(
                other.sequence_hash != cand.sequence_hash and _dominates(vecs[other.sequence_hash], vc)
                for other in remaining
            )
            if not dominated:
                front.append(cand)
        if not front:
            front = list(remaining)
        front_hashes = {f.sequence_hash for f in front}
        for fh in front_hashes:
            tiers[fh] = current_tier
        remaining = [r for r in remaining if r.sequence_hash not in front_hashes]
        current_tier += 1

    for inf_c in infeasible:
        tiers[inf_c.sequence_hash] = current_tier
    return tiers


class CandidateDossierEngine:
    """Constructs Pareto-aware candidate dossiers with honest calibration status and 12-dim provenance."""

    def __init__(
        self,
        experiment_id: str,
        spec_sha256: str,
        target_id: str,
        target_role: str,
        evaluation_track: str,
        uncertainty_aggregator: Optional[MultiSourceUncertaintyAggregator] = None,
        dataset_sha256: str = "",
        split_protocol: str = "mutation_order",
        split_manifest_sha256: str = "",
        surrogate_model_id: str = "TabularBootstrapSurrogate_v1",
        structural_source_id: Optional[str] = None,
        structural_source_sha256: Optional[str] = None,
        default_acquisition_strategy: Optional[str] = None,
        default_eval_cost_units: float = 1.0,
    ) -> None:
        self.experiment_id = experiment_id
        self.spec_sha256 = spec_sha256
        self.target_id = target_id
        self.target_role = target_role
        self.evaluation_track = evaluation_track
        self.uncertainty_aggregator = uncertainty_aggregator
        self.dataset_sha256 = dataset_sha256
        self.split_protocol = split_protocol
        self.split_manifest_sha256 = split_manifest_sha256
        self.surrogate_model_id = surrogate_model_id
        self.structural_source_id = structural_source_id
        self.structural_source_sha256 = structural_source_sha256
        self.default_acquisition_strategy = default_acquisition_strategy
        self.default_eval_cost_units = max(0.01, float(default_eval_cost_units))

    def _build_interval_and_uncertainty(
        self,
        ind: Individual,
        st_ev_class: str,
        st_metrics: Dict[str, Optional[float]],
    ) -> Tuple[Dict[str, Optional[float]], DossierPredictionInterval, bool, float]:
        if self.uncertainty_aggregator is not None:
            u_rep = self.uncertainty_aggregator.assess(ind.mutations, sequence=ind.sequence, variant_id=ind.id)
            u_vec: Dict[str, Optional[float]] = {k: v for k, v in u_rep.uncertainty_vector.items()}
            for req_k in (
                "aleatoric",
                "epistemic",
                "model_disagreement",
                "structural_uncertainty",
                "distributional_ood",
                "data_missingness",
                "calibration_uncertainty",
            ):
                u_vec.setdefault(req_k, None)

            cal = self.uncertainty_aggregator.calibrator
            if cal is None or cal.method == "uncalibrated":
                cal_status: CalibrationStatusType = "UNCALIBRATED"
                cal_method = "uncalibrated"
                cal_ds = None
                prov = "committee_predictive_dispersion_uncalibrated"
            else:
                n_cal = int(getattr(cal, "calibration_sample_count", 0))
                min_cal = int(getattr(cal, "min_calibration_samples", 10))
                if 0 < n_cal < min_cal:
                    cal_status = "INSUFFICIENT_DATA"
                    cal_method = str(cal.method)
                    cal_ds = getattr(cal, "calibration_dataset_id", None)
                    prov = f"insufficient_calibration_samples(n={n_cal}<{min_cal})"
                elif not cal.is_fitted:
                    cal_status = "UNCALIBRATED"
                    cal_method = str(cal.method)
                    cal_ds = getattr(cal, "calibration_dataset_id", None)
                    prov = "unfitted_calibrator_gaussian_fallback"
                else:
                    cal_status = "CALIBRATED"
                    cal_method = str(cal.method)
                    cal_ds = getattr(cal, "calibration_dataset_id", None) or (
                        self.target_id if self.target_role == "development" else "dev_transfer_calibration_fold"
                    )
                    prov = f"fitted_{cal.method}_nominal_{u_rep.prediction_interval.nominal_coverage:.2f}"

            interval = DossierPredictionInterval(
                lower_bound=float(u_rep.prediction_interval.lower),
                upper_bound=float(u_rep.prediction_interval.upper),
                confidence_level=float(u_rep.prediction_interval.nominal_coverage),
                calibration_status=cal_status,
                calibration_method=cal_method,
                calibration_dataset=cal_ds,
                model_version="phase16_committee_v1",
                provenance=prov,
            )
            return u_vec, interval, bool(u_rep.out_of_distribution), float(u_rep.calibrated_std)

        has_raw_u = "predicted_function_uncertainty" in ind.fitness_values
        raw_u = float(ind.fitness_values.get("predicted_function_uncertainty", 0.0))
        pm = float(ind.fitness_values.get("predicted_function", 0.0))
        u_vec = {
            "aleatoric": None,
            "epistemic": None if (not has_raw_u or math.isnan(raw_u)) else raw_u,
            "model_disagreement": None,
            "structural_uncertainty": st_metrics.get("structural_uncertainty"),
            "distributional_ood": None,
            "data_missingness": 1.0 if st_ev_class == "UNAVAILABLE" else 0.0,
            "calibration_uncertainty": None,
        }
        if not has_raw_u or math.isnan(raw_u):
            interval = DossierPredictionInterval(
                lower_bound=None,
                upper_bound=None,
                confidence_level=0.90,
                calibration_status="UNAVAILABLE",
                calibration_method="none",
                calibration_dataset=None,
                model_version=self.surrogate_model_id,
                provenance="uncertainty_subsystem_disabled_no_dispersion",
            )
            return u_vec, interval, False, 0.0

        interval = DossierPredictionInterval(
            lower_bound=float(pm - 1.645 * raw_u),
            upper_bound=float(pm + 1.645 * raw_u),
            confidence_level=0.90,
            calibration_status="UNCALIBRATED",
            calibration_method="uncalibrated_surrogate_std",
            calibration_dataset=None,
            model_version=self.surrogate_model_id,
            provenance="surrogate_bootstrap_dispersion_uncalibrated",
        )
        return u_vec, interval, False, raw_u

    def build_dossiers(
        self,
        candidates: Sequence[Individual],
        acquisition_decisions: Optional[Sequence[AcquisitionDecisionRecord]] = None,
        exact_evaluator: Optional[ExactMatchExperimentalEvaluator] = None,
        posthoc_verify: bool = False,
        top_k: int = 25,
    ) -> List[CandidateDossierRecord]:
        if not candidates:
            return []

        # Deduplicate by sequence_hash deterministically
        unique_by_hash: Dict[str, Individual] = {}
        for c in candidates:
            if c.sequence_hash not in unique_by_hash:
                unique_by_hash[c.sequence_hash] = c
        pool = list(unique_by_hash.values())

        dec_by_hash: Dict[str, AcquisitionDecisionRecord] = {
            d.sequence_hash: d for d in (acquisition_decisions or [])
        }

        # Pre-assess uncertainty/intervals once per candidate
        assessed: Dict[str, Tuple[Dict[str, Optional[float]], DossierPredictionInterval, bool, float]] = {}
        st_plaus_map: Dict[str, Optional[float]] = {}
        for ind in pool:
            st_meta = ind.metadata.get("structural") or {}
            st_ev_class = str(st_meta.get("evidence_class", "UNAVAILABLE"))
            st_metrics: Dict[str, Optional[float]] = {
                "structural_plausibility": st_meta.get("structural_plausibility"),
                "local_packing_compatibility": st_meta.get("local_packing_compatibility"),
                "interaction_preservation": st_meta.get("interaction_preservation"),
                "ensemble_robustness": st_meta.get("ensemble_robustness"),
                "structural_uncertainty": st_meta.get("structural_uncertainty"),
            }
            sp_val = st_metrics["structural_plausibility"]
            st_plaus_map[ind.sequence_hash] = (
                None if (sp_val is None or math.isnan(float(sp_val))) else float(sp_val)
            )
            assessed[ind.sequence_hash] = self._build_interval_and_uncertainty(ind, st_ev_class, st_metrics)

        # Compute 6 independent objective rankings across the pool
        pareto_tiers = _compute_pareto_front_tiers(pool)

        fn_order = sorted(
            pool,
            key=lambda x: (1 if x.is_feasible else 0, float(x.fitness_values.get("predicted_function", -1e9)), x.sequence_hash),
            reverse=True,
        )
        fn_rank = {c.sequence_hash: idx for idx, c in enumerate(fn_order, start=1)}

        struct_pool = [c for c in pool if st_plaus_map[c.sequence_hash] is not None]
        struct_order = sorted(
            struct_pool,
            key=lambda x: (1 if x.is_feasible else 0, float(st_plaus_map[x.sequence_hash] or -1e9), x.sequence_hash),
            reverse=True,
        )
        struct_rank: Dict[str, Optional[int]] = {c.sequence_hash: None for c in pool}
        for idx, c in enumerate(struct_order, start=1):
            struct_rank[c.sequence_hash] = idx

        plaus_order = sorted(
            pool,
            key=lambda x: (1 if x.is_feasible else 0, float(x.fitness_values.get("esm2_plausibility", -1e9)), x.sequence_hash),
            reverse=True,
        )
        plaus_rank = {c.sequence_hash: idx for idx, c in enumerate(plaus_order, start=1)}

        unc_adj_order = sorted(
            pool,
            key=lambda x: (
                1 if x.is_feasible else 0,
                float(x.fitness_values.get("predicted_function", -1e9)) - 0.5 * assessed[x.sequence_hash][3],
                x.sequence_hash,
            ),
            reverse=True,
        )
        unc_adj_rank = {c.sequence_hash: idx for idx, c in enumerate(unc_adj_order, start=1)}

        feas_order = sorted(
            pool,
            key=lambda x: (
                1 if x.is_feasible else 0,
                1 if bool((x.metadata.get("feasibility") or {}).get("is_soft_feasible", True)) else 0,
                -len(x.feasibility_violations),
                float(x.fitness_values.get("stability_solubility", -1e9)),
                x.sequence_hash,
            ),
            reverse=True,
        )
        feas_rank = {c.sequence_hash: idx for idx, c in enumerate(feas_order, start=1)}

        # Pareto-aware portfolio construction (anchors + crowding diversity + dominated supplements)
        limit = max(1, int(top_k))
        selected: List[Tuple[Individual, PortfolioSelectionRole]] = []
        chosen_hashes: set[str] = set()

        front1 = [c for c in pool if pareto_tiers[c.sequence_hash] == 1 and c.is_feasible]
        if front1:
            f_anchor = max(
                front1,
                key=lambda x: (float(x.fitness_values.get("predicted_function", -1e9)), x.sequence_hash),
            )
            selected.append((f_anchor, "pareto_anchor_function"))
            chosen_hashes.add(f_anchor.sequence_hash)

            st_front1 = [c for c in front1 if c.sequence_hash not in chosen_hashes and st_plaus_map[c.sequence_hash] is not None]
            if st_front1 and len(selected) < limit:
                s_anchor = max(
                    st_front1,
                    key=lambda x: (float(st_plaus_map[x.sequence_hash] or -1e9), x.sequence_hash),
                )
                selected.append((s_anchor, "pareto_anchor_structure"))
                chosen_hashes.add(s_anchor.sequence_hash)

            pl_front1 = [c for c in front1 if c.sequence_hash not in chosen_hashes]
            if pl_front1 and len(selected) < limit:
                p_anchor = max(
                    pl_front1,
                    key=lambda x: (float(x.fitness_values.get("esm2_plausibility", -1e9)), x.sequence_hash),
                )
                selected.append((p_anchor, "pareto_anchor_plausibility"))
                chosen_hashes.add(p_anchor.sequence_hash)

            nv_front1 = [c for c in front1 if c.sequence_hash not in chosen_hashes]
            if nv_front1 and len(selected) < limit:
                n_anchor = max(
                    nv_front1,
                    key=lambda x: (float(x.fitness_values.get("sequence_novelty", -1e9)), x.sequence_hash),
                )
                selected.append((n_anchor, "pareto_anchor_novelty"))
                chosen_hashes.add(n_anchor.sequence_hash)

            rem_front1 = sorted(
                [c for c in front1 if c.sequence_hash not in chosen_hashes],
                key=lambda x: (
                    1e9 if (x.crowding_distance is not None and not math.isfinite(float(x.crowding_distance))) else float(x.crowding_distance or 0.0),
                    float(x.fitness_values.get("predicted_function", -1e9)),
                    x.sequence_hash,
                ),
                reverse=True,
            )
            for rf in rem_front1:
                if len(selected) >= limit:
                    break
                selected.append((rf, "pareto_crowding_representative"))
                chosen_hashes.add(rf.sequence_hash)

        if len(selected) < limit:
            rest = sorted(
                [c for c in pool if c.sequence_hash not in chosen_hashes],
                key=lambda x: (
                    -pareto_tiers[x.sequence_hash],
                    1 if x.is_feasible else 0,
                    float(x.fitness_values.get("predicted_function", -1e9)),
                    x.sequence_hash,
                ),
                reverse=True,
            )
            for rc in rest:
                if len(selected) >= limit:
                    break
                selected.append((rc, "dominated_supplement"))
                chosen_hashes.add(rc.sequence_hash)

        dossiers: List[CandidateDossierRecord] = []
        for port_idx, (ind, role) in enumerate(selected, start=1):
            sh = ind.sequence_hash
            mut_key = canonical_mutation_key(ind.mutations) or "WT"
            st_meta = ind.metadata.get("structural") or {}
            feas_meta = ind.metadata.get("feasibility") or {}
            st_ev_class = str(st_meta.get("evidence_class", "UNAVAILABLE"))

            st_metrics = {
                "structural_plausibility": st_meta.get("structural_plausibility"),
                "local_packing_compatibility": st_meta.get("local_packing_compatibility"),
                "interaction_preservation": st_meta.get("interaction_preservation"),
                "ensemble_robustness": st_meta.get("ensemble_robustness"),
                "structural_uncertainty": st_meta.get("structural_uncertainty"),
            }
            u_vec, interval, is_ood, _ = assessed[sh]

            comp_objs: Dict[str, float] = {}
            obj_ev: Dict[str, str] = {}
            for k, v in ind.fitness_values.items():
                if v is None or math.isnan(float(v)):
                    continue
                comp_objs[k] = float(v)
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
            if interval.calibration_status != "CALIBRATED":
                limitations.append(
                    f"Prediction interval is {interval.calibration_status} ({interval.calibration_method}); do not interpret as frequentist calibrated coverage."
                )
            if st_ev_class == "UNAVAILABLE":
                limitations.append("3D structural coordinates unavailable or unmapped for this variant.")
            if is_ood:
                limitations.append("Candidate flagged outside training applicability domain (OOD).")

            if posthoc_verify and exact_evaluator is not None:
                hit = exact_evaluator.lookup(sh, mut_key if mut_key != "WT" else "")
                if hit is not None:
                    ver_status = "EXACT_MATCH_POSTHOC_VERIFIED"
                    exp_score = float(hit[0])
                else:
                    limitations.append("No exact experimental match exists in held-out assay dataset (UNMEASURED).")

            dec = dec_by_hash.get(sh)
            rankings = CandidateObjectiveRankings(
                pareto_front_rank=pareto_tiers[sh],
                predicted_function_rank=fn_rank[sh],
                structural_plausibility_rank=struct_rank[sh],
                sequence_plausibility_rank=plaus_rank[sh],
                uncertainty_adjusted_priority_rank=unc_adj_rank[sh],
                feasibility_rank=feas_rank[sh],
            )
            st_src_id = self.structural_source_id if st_ev_class != "UNAVAILABLE" else None
            st_src_sha = self.structural_source_sha256 if st_ev_class != "UNAVAILABLE" else None

            dossiers.append(
                CandidateDossierRecord(
                    experiment_id=self.experiment_id,
                    spec_sha256=self.spec_sha256,
                    target_id=self.target_id,
                    target_role=self.target_role,
                    evaluation_track=self.evaluation_track,
                    dataset_sha256=self.dataset_sha256,
                    split_protocol=self.split_protocol,
                    split_manifest_sha256=self.split_manifest_sha256,
                    surrogate_model_id=self.surrogate_model_id,
                    portfolio_index=port_idx,
                    portfolio_role=role,
                    rankings=rankings,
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
                    computational_objectives=comp_objs,
                    objective_evidence_classes=obj_ev,
                    structural_source_id=st_src_id,
                    structural_source_sha256=st_src_sha,
                    structural_evidence_class=st_ev_class,
                    structural_metrics=st_metrics,
                    uncertainty_vector=u_vec,
                    prediction_interval=interval,
                    out_of_distribution=is_ood,
                    acquisition_strategy=(
                        str(dec.strategy_name)
                        if dec is not None
                        else (self.default_acquisition_strategy if self.uncertainty_aggregator is not None else None)
                    ),
                    acquisition_decision_id=(
                        dec.decision_id
                        if dec is not None
                        else (f"gen{ind.generation}_{ind.id}" if self.uncertainty_aggregator is not None else None)
                    ),
                    acquisition_rationale=(
                        dec.rationale
                        if dec is not None
                        else (
                            f"initial_or_evolutionary_eval(gen={ind.generation})"
                            if self.uncertainty_aggregator is not None
                            else None
                        )
                    ),
                    evaluation_cost_units=float(dec.estimated_cost_units) if dec is not None else self.default_eval_cost_units,
                    experimental_verification_status=ver_status,  # type: ignore[arg-type]
                    posthoc_experimental_score=exp_score,
                    limitations=limitations,
                )
            )
        return dossiers
