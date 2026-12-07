"""Phase 16.4 Multi-Source Uncertainty Aggregation Without Confusing Evidence Semantics."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.protein.sequence import compute_sequence_hash
from evanthea.uncertainty.calibration import UncertaintyCalibrationEngine
from evanthea.uncertainty.schemas import (
    MultiSourceUncertaintyReport,
    PredictiveUncertaintyEstimate,
    SourceAvailabilityStatus,
    StructuralUncertaintyReport,
    UncertaintyType,
)
from evanthea.uncertainty.sequence import BasePredictiveUncertaintyEstimator
from evanthea.uncertainty.structural import StructuralUncertaintyEngine


class MultiSourceUncertaintyAggregator:
    """Combines predictive, committee, OOD, structural, and calibration uncertainty into a typed 7D report."""

    def __init__(
        self,
        predictive_estimator: BasePredictiveUncertaintyEstimator,
        structural_engine: Optional[StructuralUncertaintyEngine] = None,
        calibrator: Optional[UncertaintyCalibrationEngine] = None,
        target_score_std: float = 1.0,
        structural_weight: float = 0.25,
        randomize_uncertainty: bool = False,
        seed: int = 42,
    ) -> None:
        self.predictive_estimator = predictive_estimator
        self.structural_engine = structural_engine
        self.calibrator = calibrator
        self.target_score_std = max(float(target_score_std), 1e-4)
        self.structural_weight = float(structural_weight)
        self.randomize_uncertainty = randomize_uncertainty
        self.rng = np.random.default_rng(seed + 1604)
        self._report_cache: Dict[tuple, MultiSourceUncertaintyReport] = {}

    def assess(
        self,
        mutations: Sequence[Mutation],
        sequence: str,
        variant_id: str = "VAR",
    ) -> MultiSourceUncertaintyReport:
        ckey = tuple(sorted((m.position_1based, m.mut_residue) for m in mutations))
        if not self.randomize_uncertainty and ckey in self._report_cache:
            return self._report_cache[ckey]
        p_est: PredictiveUncertaintyEstimate = self.predictive_estimator.estimate(mutations, sequence=sequence)
        s_rep: Optional[StructuralUncertaintyReport] = (
            self.structural_engine.assess(mutations) if self.structural_engine is not None else None
        )

        source_status: Dict[str, SourceAvailabilityStatus] = {
            "sequence_surrogate": "available",
            "structural_engine": s_rep.source_availability if s_rep is not None else "unavailable",
            "calibrator": "available" if (self.calibrator is not None and self.calibrator.is_fitted) else "unavailable",
        }

        cal_std, pred_iv = (
            self.calibrator.calibrate(p_est.mean, p_est.total_std)
            if self.calibrator is not None
            else (p_est.total_std, p_est.interval)
        )
        assert pred_iv is not None

        # Normalize predictive epistemic std relative to target scale for cross-source vector
        epi_norm = float(np.clip(p_est.epistemic_std / self.target_score_std, 0.0, 2.5))
        dis_norm = float(np.clip(p_est.disagreement_std / self.target_score_std, 0.0, 2.5))
        ale_norm = float(np.clip(p_est.aleatoric_std / self.target_score_std, 0.0, 1.5))

        struct_u: Optional[float] = s_rep.overall_structural_uncertainty if s_rep is not None else None
        miss_rate = float(p_est.missingness_rate)
        if s_rep is not None and s_rep.source_availability == "unavailable":
            miss_rate = float(min(1.0, miss_rate + 0.35))
        elif s_rep is not None and s_rep.source_availability == "partial":
            miss_rate = float(min(1.0, miss_rate + 0.15 * s_rep.coverage_uncertainty))

        cal_u = float(abs(cal_std - p_est.total_std) / self.target_score_std) if source_status["calibrator"] == "available" else 0.50

        u_vec: Dict[UncertaintyType, Optional[float]] = {
            "aleatoric": ale_norm,
            "epistemic": epi_norm,
            "model_disagreement": dis_norm,
            "structural_uncertainty": struct_u,
            "distributional_ood": p_est.ood_score,
            "data_missingness": miss_rate,
            "calibration_uncertainty": cal_u,
        }

        # Explicitly justified weighted normalized composite ONLY for secondary acquisition ranking
        if self.randomize_uncertainty:
            overall_epi = float(np.clip(self.rng.uniform(0.05, 1.2), 0.0, 2.0))
        else:
            st_contrib = (self.structural_weight * float(struct_u)) if struct_u is not None else 0.0
            overall_epi = float(
                0.45 * epi_norm + 0.25 * dis_norm + 0.20 * p_est.ood_score + st_contrib
            )

        avail_count = sum(1 for v in source_status.values() if v != "unavailable")
        ev_cov = float(avail_count / max(len(source_status), 1))
        notes: List[str] = []
        if not p_est.in_applicability_domain:
            notes.append("Out of sequence applicability domain.")
        if s_rep is not None and s_rep.limitations:
            notes.extend(s_rep.limitations[:2])

        rep_out = MultiSourceUncertaintyReport(
            variant_id=variant_id,
            sequence_hash=compute_sequence_hash(sequence),
            source_status=source_status,
            uncertainty_vector=u_vec,
            calibrated_mean=float(p_est.mean),
            calibrated_std=float(cal_std),
            prediction_interval=pred_iv,
            overall_epistemic_score=overall_epi,
            out_of_distribution=not p_est.in_applicability_domain,
            evidence_coverage=ev_cov,
            notes=notes,
        )
        if not self.randomize_uncertainty:
            self._report_cache[ckey] = rep_out
        return rep_out
