"""Phase 16.1 Out-of-Fold Residual-Based Error Magnitude Estimator."""

from __future__ import annotations

from typing import Dict, Optional, Sequence
import numpy as np
from sklearn.linear_model import Ridge

from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.uncertainty.sequence.ensemble_uncertainty import MultiModelCommitteeUncertainty


class ResidualErrorUncertaintyModel:
    """Predicts expected |y - y_hat| strictly from out-of-fold development residuals (zero leakage)."""

    def __init__(self, wildtype_sequence: str, n_folds: int = 4, seed: int = 42) -> None:
        self.wt_sequence = wildtype_sequence
        self.n_folds = max(2, int(n_folds))
        self.seed = int(seed)
        self.regressor = Ridge(alpha=5.0)
        self._base_floor: float = 0.1
        self.is_fitted: bool = False

    def fit_out_of_fold(
        self,
        train_variants: Sequence[VariantRecord],
        wt_logprob_table: Optional[Dict[int, Dict[str, float]]] = None,
    ) -> "ResidualErrorUncertaintyModel":
        valid = [v for v in train_variants if v.raw_score is not None]
        if len(valid) < 20:
            self._base_floor = float(np.std([float(v.raw_score) for v in valid])) * 0.25 if valid else 0.1
            self.is_fitted = True
            return self

        rng = np.random.default_rng(self.seed)
        idx = np.arange(len(valid))
        rng.shuffle(idx)
        folds = np.array_split(idx, min(self.n_folds, len(valid) // 8 or 2))

        X_res, y_abs_err = [], []
        for fi in range(len(folds)):
            val_idx = set(int(i) for i in folds[fi])
            tr = [valid[i] for i in range(len(valid)) if i not in val_idx]
            va = [valid[i] for i in val_idx]
            if len(tr) < 10 or not va:
                continue
            comm = MultiModelCommitteeUncertainty(self.wt_sequence, wt_logprob_table=wt_logprob_table, seed=self.seed + fi)
            comm.fit_variants(tr)
            for v in va:
                est = comm.estimate(v.mutations, sequence=v.mutated_sequence)
                X_res.append([
                    est.epistemic_std,
                    est.disagreement_std,
                    est.ood_score,
                    float(len(v.mutations)),
                    float(abs(est.mean - comm.tabular.wt_baseline) / max(comm.tabular.score_std, 1e-4)),
                ])
                y_abs_err.append(abs(float(v.raw_score) - est.mean))

        if len(y_abs_err) >= 10:
            X_np = np.asarray(X_res, dtype=np.float64)
            y_np = np.asarray(y_abs_err, dtype=np.float64)
            self.regressor.fit(X_np, y_np)
            self._base_floor = float(max(1e-3, np.percentile(y_np, 20.0)))
        else:
            self._base_floor = 0.1
        self.is_fitted = True
        return self

    def predict_expected_error(self, epistemic_std: float, disagreement_std: float, ood_score: float, k_muts: int, z_dev: float) -> float:
        if not self.is_fitted:
            return float(max(epistemic_std, 1e-3))
        if not hasattr(self.regressor, "coef_"):
            return float(max(self._base_floor, epistemic_std))
        x = np.asarray([[epistemic_std, disagreement_std, ood_score, float(k_muts), float(z_dev)]], dtype=np.float64)
        pred = float(self.regressor.predict(x)[0])
        return float(max(self._base_floor, pred))
