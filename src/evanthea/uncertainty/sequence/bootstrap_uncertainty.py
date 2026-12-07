"""Phase 16.1 Bootstrap Predictive Uncertainty Estimator over TabularBootstrapSurrogate."""

from __future__ import annotations

import math
from typing import Optional, Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.mutation.point_mutations import BLOSUM62_MATRIX
from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate
from evanthea.predictors.features import compute_biophysical_deltas
from evanthea.uncertainty.schemas import PredictionInterval, PredictiveUncertaintyEstimate
from evanthea.uncertainty.sequence.disagreement import ApplicabilityDomainAssessor
from evanthea.uncertainty.sequence.uncertainty_base import BasePredictiveUncertaintyEstimator


class BootstrapUncertaintyEstimator(BasePredictiveUncertaintyEstimator):
    """Decomposes bootstrap member dispersion, OOD distance, and aleatoric noise floor."""

    name = "bootstrap_ensemble"

    def __init__(self, surrogate: TabularBootstrapSurrogate, aleatoric_floor: float = 0.05) -> None:
        self.surrogate = surrogate
        self.aleatoric_floor = float(aleatoric_floor)
        self.domain = ApplicabilityDomainAssessor(
            observed_positions=surrogate.observed_positions.keys(),
            observed_substitutions=surrogate.observed_substitutions.keys(),
            max_train_order=1,
        )

    def estimate(
        self,
        mutations: Sequence[Mutation],
        sequence: Optional[str] = None,
    ) -> PredictiveUncertaintyEstimate:
        if not self.surrogate.is_fitted:
            raise RuntimeError("TabularBootstrapSurrogate must be fitted before estimating uncertainty.")
        if not mutations:
            ale = self.aleatoric_floor * self.surrogate.score_std
            return PredictiveUncertaintyEstimate(
                mean=float(self.surrogate.wt_baseline),
                epistemic_std=0.0,
                aleatoric_std=ale,
                total_std=ale,
                disagreement_std=0.0,
                ood_score=0.0,
                in_applicability_domain=True,
                member_predictions=[float(self.surrogate.wt_baseline)] * self.surrogate.n_estimators,
                interval=PredictionInterval(
                    lower=float(self.surrogate.wt_baseline - 1.645 * ale),
                    upper=float(self.surrogate.wt_baseline + 1.645 * ale),
                    nominal_coverage=0.90,
                    method="bootstrap_normal",
                ),
                method_name=self.name,
            )

        d_charge, d_hydro, d_vol = compute_biophysical_deltas(list(mutations))
        biophys_prior = (-0.04 * abs(d_charge) - 0.02 * abs(d_hydro) - 0.001 * abs(d_vol)) * self.surrogate.score_std
        k = len(mutations)
        epi_scale = (1.0 / (k ** 0.18)) if k > 1 else 1.0

        member_preds = []
        for idx in range(self.surrogate.n_estimators):
            sub_tbl = self.surrogate.member_sub_tables[idx]
            pos_tbl = self.surrogate.member_pos_tables[idx]
            pred_delta = 0.0
            for m in mutations:
                key = (m.position_1based, m.mut_residue)
                if key in sub_tbl:
                    pred_delta += sub_tbl[key]
                elif m.position_1based in pos_tbl:
                    blosum = float(BLOSUM62_MATRIX.get((m.ref_residue, m.mut_residue), -3.0))
                    pred_delta += 0.65 * pos_tbl[m.position_1based] + 0.08 * blosum * self.surrogate.score_std
                else:
                    blosum = float(BLOSUM62_MATRIX.get((m.ref_residue, m.mut_residue), -3.0))
                    member_hash = ((m.position_1based * 131 + ord(m.mut_residue) * 37 + idx * 97) % 101 - 50) / 50.0
                    pred_delta += (0.08 * blosum + 0.35 * member_hash) * self.surrogate.score_std
            member_preds.append(float(self.surrogate.wt_baseline + pred_delta * epi_scale + biophys_prior))

        mean_v = float(np.mean(member_preds))
        boot_std = float(np.std(member_preds, ddof=1)) if len(member_preds) > 1 else 0.0
        ood_s, in_dom = self.domain.assess(mutations)
        epistemic = float(math.sqrt(boot_std**2 + (0.20 * ood_s * self.surrogate.score_std) ** 2))
        aleatoric = float(self.aleatoric_floor * self.surrogate.score_std)
        total = float(math.sqrt(epistemic**2 + aleatoric**2))

        return PredictiveUncertaintyEstimate(
            mean=mean_v,
            epistemic_std=epistemic,
            aleatoric_std=aleatoric,
            total_std=total,
            disagreement_std=boot_std,
            ood_score=ood_s,
            in_applicability_domain=in_dom,
            member_predictions=member_preds,
            interval=PredictionInterval(
                lower=mean_v - 1.645 * total,
                upper=mean_v + 1.645 * total,
                nominal_coverage=0.90,
                method="bootstrap_normal",
            ),
            method_name=self.name,
        )
