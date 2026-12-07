"""Phase 16.1 MC-Dropout Uncertainty Adapter for PLMClosedLoopSurrogate."""

from __future__ import annotations

import math
from typing import Optional, Sequence

from evanthea.data.schemas import Mutation
from evanthea.predictors.closed_loop_plm import PLMClosedLoopSurrogate
from evanthea.uncertainty.schemas import PredictionInterval, PredictiveUncertaintyEstimate
from evanthea.uncertainty.sequence.disagreement import ApplicabilityDomainAssessor
from evanthea.uncertainty.sequence.uncertainty_base import BasePredictiveUncertaintyEstimator


class MCDropoutUncertaintyAdapter(BasePredictiveUncertaintyEstimator):
    """Wraps PLMClosedLoopSurrogate MC-Dropout + OOD fallback dispersion cleanly."""

    name = "plm_mc_dropout"

    def __init__(self, plm_surrogate: PLMClosedLoopSurrogate) -> None:
        self.surrogate = plm_surrogate
        obs_pos = set(plm_surrogate.wt_logprob_table.keys()) if getattr(plm_surrogate, "wt_logprob_table", None) else set()
        self.domain = ApplicabilityDomainAssessor(obs_pos, [], max_train_order=1)

    def estimate(
        self,
        mutations: Sequence[Mutation],
        sequence: Optional[str] = None,
    ) -> PredictiveUncertaintyEstimate:
        mean_v, std_v = self.surrogate.predict_with_uncertainty(mutations, sequence=sequence)
        ood_s, in_dom = self.domain.assess(mutations)
        ale = float(0.05 * max(self.surrogate.score_std, 1e-4))
        total = float(math.sqrt(std_v**2 + ale**2))
        return PredictiveUncertaintyEstimate(
            mean=float(mean_v),
            epistemic_std=float(std_v),
            aleatoric_std=ale,
            total_std=total,
            disagreement_std=float(std_v),
            ood_score=ood_s,
            in_applicability_domain=in_dom,
            missingness_rate=0.0,
            member_predictions=[float(mean_v)],
            interval=PredictionInterval(
                lower=float(mean_v - 1.645 * total),
                upper=float(mean_v + 1.645 * total),
                nominal_coverage=0.90,
                method="mc_dropout_normal",
            ),
            evidence_status="PLM_DERIVED",
            method_name=self.name,
        )
