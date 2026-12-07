"""Phase 16.1 Heterogeneous Multi-Model Predictive Committee Uncertainty Estimator."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import BayesianRidge, Ridge

from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.mutation.point_mutations import BLOSUM62_MATRIX
from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate
from evanthea.predictors.features import KYTE_DOOLITTLE_HYDROPATHY, PHYSIOLOGICAL_CHARGE, RESIDUE_VDW_VOLUME
from evanthea.uncertainty.schemas import PredictionInterval, PredictiveUncertaintyEstimate
from evanthea.uncertainty.sequence.disagreement import ApplicabilityDomainAssessor, compute_committee_disagreement
from evanthea.uncertainty.sequence.uncertainty_base import BasePredictiveUncertaintyEstimator


class MultiModelCommitteeUncertainty(BasePredictiveUncertaintyEstimator):
    """Combines TabularBootstrap, BayesianRidge, Ridge, RandomForest & HistGBDT for true architectural disagreement."""

    name = "multi_model_committee"

    def __init__(
        self,
        wildtype_sequence: str,
        wt_logprob_table: Optional[Dict[int, Dict[str, float]]] = None,
        seed: int = 42,
    ) -> None:
        self.wt_sequence = wildtype_sequence
        self.wt_logprob_table = wt_logprob_table or {}
        self.seed = int(seed)
        self.tabular = TabularBootstrapSurrogate(wildtype_sequence, n_estimators=7, seed=seed)
        self.bayes_ridge = BayesianRidge(fit_intercept=True)
        self.ridge = Ridge(alpha=3.0)
        self.rf = RandomForestRegressor(n_estimators=12, max_depth=6, random_state=seed, n_jobs=1)
        self.hgb = HistGradientBoostingRegressor(max_iter=30, max_depth=4, random_state=seed)
        self.pos_freq: Dict[int, float] = {}
        self.pos_mean_delta: Dict[int, float] = {}
        self.domain: Optional[ApplicabilityDomainAssessor] = None
        self.aleatoric_std: float = 0.05
        self.is_fitted: bool = False
        self._feat_mean: Optional[np.ndarray] = None
        self._feat_std: Optional[np.ndarray] = None
        self._est_cache: Dict[Tuple[Tuple[int, str], ...], PredictiveUncertaintyEstimate] = {}

    def _featurize(self, mutations: Sequence[Mutation], ref_y_std: float) -> np.ndarray:
        if not mutations:
            return np.zeros(11, dtype=np.float64)
        k = float(len(mutations))
        dvs, dhs, dqs, blos, lps, pmeans, pcnts = [], [], [], [], [], [], []
        seen_pos = 0
        seen_sub = 0
        for m in mutations:
            dvs.append((RESIDUE_VDW_VOLUME.get(m.mut_residue, 130.0) - RESIDUE_VDW_VOLUME.get(m.ref_residue, 130.0)) / 100.0)
            dhs.append((KYTE_DOOLITTLE_HYDROPATHY.get(m.mut_residue, 0.0) - KYTE_DOOLITTLE_HYDROPATHY.get(m.ref_residue, 0.0)) / 4.5)
            dqs.append(PHYSIOLOGICAL_CHARGE.get(m.mut_residue, 0.0) - PHYSIOLOGICAL_CHARGE.get(m.ref_residue, 0.0))
            blos.append(float(BLOSUM62_MATRIX.get((m.ref_residue, m.mut_residue), -4.0)) / 4.0)
            pd = self.wt_logprob_table.get(m.position_1based, {})
            lp = float(pd.get(m.mut_residue, 0.0) - pd.get(m.ref_residue, 0.0)) if pd else 0.0
            lps.append(lp)
            pmeans.append(self.pos_mean_delta.get(m.position_1based, 0.0) / max(ref_y_std, 1e-4))
            pcnts.append(min(1.0, self.pos_freq.get(m.position_1based, 0.0) / 10.0))
            if m.position_1based in self.pos_freq:
                seen_pos += 1
            if (m.position_1based, m.mut_residue) in self.tabular.observed_substitutions:
                seen_sub += 1
        return np.asarray([
            k,
            float(np.mean(dvs)),
            float(np.mean(np.abs(dvs))),
            float(np.mean(dhs)),
            float(np.sum(np.abs(dqs))),
            float(np.mean(blos)),
            float(np.min(blos)),
            float(np.sum(lps)),
            float(np.mean(pmeans)),
            float(seen_pos / k),
            float(seen_sub / k),
        ], dtype=np.float64)

    def fit_variants(self, train_variants: Sequence[VariantRecord]) -> "MultiModelCommitteeUncertainty":
        valid = [v for v in train_variants if v.raw_score is not None and not math.isnan(float(v.raw_score))]
        if len(valid) < 8:
            raise ValueError("MultiModelCommitteeUncertainty requires at least 8 scored training variants.")

        self.tabular.fit_variants(valid)
        self.pos_freq.clear()
        pos_vals: Dict[int, List[float]] = {}
        for v in valid:
            d = float(v.raw_score) - self.tabular.wt_baseline
            for m in v.mutations:
                self.pos_freq[m.position_1based] = self.pos_freq.get(m.position_1based, 0.0) + 1.0
                pos_vals.setdefault(m.position_1based, []).append(d / max(len(v.mutations), 1))
        self.pos_mean_delta = {p: float(np.mean(vs)) for p, vs in pos_vals.items()}

        X_raw = np.vstack([self._featurize(v.mutations, self.tabular.score_std) for v in valid])
        y = np.asarray([float(v.raw_score) for v in valid], dtype=np.float64)

        self._feat_mean = np.mean(X_raw, axis=0)
        self._feat_std = np.where(np.std(X_raw, axis=0) < 1e-8, 1.0, np.std(X_raw, axis=0))
        X = (X_raw - self._feat_mean) / self._feat_std

        self.bayes_ridge.fit(X, y)
        self.ridge.fit(X, y)
        self.rf.fit(X, y)
        self.hgb.fit(X, y)

        # Empirical residual floor from BayesianRidge noise scale
        self.aleatoric_std = float(
            max(0.03 * self.tabular.score_std, math.sqrt(1.0 / max(float(self.bayes_ridge.alpha_), 1e-6)))
        )
        max_ord = max((len(v.mutations) for v in valid), default=1)
        self.domain = ApplicabilityDomainAssessor(
            observed_positions=self.tabular.observed_positions.keys(),
            observed_substitutions=self.tabular.observed_substitutions.keys(),
            max_train_order=max_ord,
        )
        self.is_fitted = True
        self._est_cache.clear()
        return self

    def precompute_batch(self, items: Sequence[Tuple[Sequence[Mutation], Optional[str]]]) -> None:
        """Vectorized batch precomputation populating exact _est_cache for large candidate pools in <1s."""
        if not items or not self.is_fitted or self._feat_mean is None or self._feat_std is None or self.domain is None:
            return
        missing_idx = []
        missing_keys = []
        for idx, (muts, _) in enumerate(items):
            ck = tuple(sorted((m.position_1based, m.mut_residue) for m in muts))
            if ck not in self._est_cache:
                missing_idx.append(idx)
                missing_keys.append(ck)
        if not missing_idx:
            return

        X_raw = np.vstack([self._featurize(items[i][0], self.tabular.score_std) for i in missing_idx])
        X = (X_raw - self._feat_mean) / self._feat_std
        X32 = X.astype(np.float32)

        br_m, br_s = self.bayes_ridge.predict(X, return_std=True)
        ri_m = self.ridge.predict(X)
        hgb_m = self.hgb.predict(X)
        tree_mat = np.column_stack([est.tree_.predict(X32)[:, 0] for est in self.rf.estimators_])
        rf_m = np.mean(tree_mat, axis=1)
        rf_s = np.std(tree_mat, axis=1, ddof=1) if tree_mat.shape[1] > 1 else np.zeros(len(missing_idx))
        miss_rate = 0.25 if not self.wt_logprob_table else 0.0

        for row_i, (orig_i, ck) in enumerate(zip(missing_idx, missing_keys)):
            if ck in self._est_cache:
                continue
            muts, seq = items[orig_i]
            tab_mean, tab_std = self.tabular.predict_with_uncertainty(muts, sequence=seq)
            preds = [float(tab_mean), float(br_m[row_i]), float(ri_m[row_i]), float(rf_m[row_i]), float(hgb_m[row_i])]
            c_mean, c_dis_std, _ = compute_committee_disagreement(preds)
            ood_s, in_dom = self.domain.assess(muts)
            epistemic = float(math.sqrt(c_dis_std**2 + (0.35 * float(br_s[row_i])) ** 2 + (0.35 * float(rf_s[row_i])) ** 2 + (0.35 * tab_std) ** 2))
            total = float(math.sqrt(epistemic**2 + self.aleatoric_std**2))
            self._est_cache[ck] = PredictiveUncertaintyEstimate(
                mean=float(c_mean),
                epistemic_std=epistemic,
                aleatoric_std=float(self.aleatoric_std),
                total_std=total,
                disagreement_std=float(c_dis_std),
                ood_score=ood_s,
                in_applicability_domain=in_dom,
                missingness_rate=miss_rate,
                member_predictions=preds,
                interval=PredictionInterval(
                    lower=float(c_mean - 1.645 * total),
                    upper=float(c_mean + 1.645 * total),
                    nominal_coverage=0.90,
                    method="committee_normal",
                ),
                method_name=self.name,
            )

    def estimate(
        self,
        mutations: Sequence[Mutation],
        sequence: Optional[str] = None,
    ) -> PredictiveUncertaintyEstimate:
        if not self.is_fitted or self._feat_mean is None or self._feat_std is None or self.domain is None:
            raise RuntimeError("MultiModelCommitteeUncertainty must be fitted before calling estimate().")

        ckey = tuple(sorted((m.position_1based, m.mut_residue) for m in mutations))
        if ckey in self._est_cache:
            return self._est_cache[ckey]

        tab_mean, tab_std = self.tabular.predict_with_uncertainty(mutations, sequence=sequence)
        x_raw = self._featurize(mutations, self.tabular.score_std)
        x = ((x_raw - self._feat_mean) / self._feat_std).reshape(1, -1)

        br_m, br_s = self.bayes_ridge.predict(x, return_std=True)
        x32 = x.astype(np.float32)
        tree_preds = [float(est.tree_.predict(x32)[0, 0]) for est in self.rf.estimators_]
        rf_m = float(np.mean(tree_preds))
        rf_std = float(np.std(tree_preds, ddof=1)) if len(tree_preds) > 1 else 0.0
        preds = [
            float(tab_mean),
            float(br_m[0]),
            float(self.ridge.predict(x)[0]),
            rf_m,
            float(self.hgb.predict(x)[0]),
        ]

        c_mean, c_dis_std, _ = compute_committee_disagreement(preds)
        ood_s, in_dom = self.domain.assess(mutations)
        epistemic = float(math.sqrt(c_dis_std**2 + (0.35 * float(br_s[0])) ** 2 + (0.35 * rf_std) ** 2 + (0.35 * tab_std) ** 2))
        total = float(math.sqrt(epistemic**2 + self.aleatoric_std**2))
        miss_rate = 0.25 if not self.wt_logprob_table else 0.0

        est = PredictiveUncertaintyEstimate(
            mean=float(c_mean),
            epistemic_std=epistemic,
            aleatoric_std=float(self.aleatoric_std),
            total_std=total,
            disagreement_std=float(c_dis_std),
            ood_score=ood_s,
            in_applicability_domain=in_dom,
            missingness_rate=miss_rate,
            member_predictions=preds,
            interval=PredictionInterval(
                lower=float(c_mean - 1.645 * total),
                upper=float(c_mean + 1.645 * total),
                nominal_coverage=0.90,
                method="committee_normal",
            ),
            method_name=self.name,
        )
        self._est_cache[ckey] = est
        return est
