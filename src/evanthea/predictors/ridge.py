"""Ridge regression fitness predictor with validation-based regularization parameter selection."""

from typing import Any, Dict, List, Optional
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, RidgeCV

from evanthea.predictors.base import FitnessPredictor


class RidgeFitnessPredictor(FitnessPredictor):
    """Linear fitness predictor with L2 regularization, train-only standardization, and validation tuning."""

    def __init__(
        self,
        alphas: Optional[List[float]] = None,
        random_state: int = 42,
        standardize: bool = True,
    ):
        super().__init__(name="RidgeFitnessPredictor")
        self.alphas = alphas or list(np.logspace(-4, 4, 17))
        self.random_state = random_state
        self.standardize = standardize
        self.model: Optional[Ridge] = None
        self.best_alpha_: Optional[float] = None
        self.val_score_: Optional[float] = None
        self.coef_norm_: Optional[float] = None
        self.feature_mean_: Optional[np.ndarray] = None
        self.feature_scale_: Optional[np.ndarray] = None

    def _fit_transform_features(self, X_train: np.ndarray) -> np.ndarray:
        """Fits optional train-only standardization in float64 to preserve L2 conditioning."""
        X_64 = np.asarray(X_train, dtype=np.float64)
        if not self.standardize:
            self.feature_mean_ = None
            self.feature_scale_ = None
            return X_64
        mean = np.mean(X_64, axis=0)
        std = np.std(X_64, axis=0, ddof=0)
        std[std < 1e-12] = 1.0
        self.feature_mean_ = mean
        self.feature_scale_ = std
        return (X_64 - mean) / std

    def _transform_features(self, X: np.ndarray) -> np.ndarray:
        X_64 = np.asarray(X, dtype=np.float64)
        if self.standardize and self.feature_mean_ is not None and self.feature_scale_ is not None:
            return (X_64 - self.feature_mean_) / self.feature_scale_
        return X_64

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "RidgeFitnessPredictor":
        """Fits Ridge model in float64 with train-only scaling and selects optimal alpha."""
        X_tr = self._fit_transform_features(X_train)
        y_tr = np.asarray(y_train, dtype=np.float64)

        if X_val is not None and y_val is not None and len(y_val) >= 2:
            # Explicit validation-set grid search using Spearman correlation
            X_v = self._transform_features(X_val)
            y_v = np.asarray(y_val, dtype=np.float64)

            best_alpha = self.alphas[0]
            best_score = -float("inf")

            for alpha in self.alphas:
                candidate = Ridge(alpha=alpha, random_state=self.random_state)
                candidate.fit(X_tr, y_tr)
                preds = candidate.predict(X_v)
                if np.ptp(preds) == 0.0 or np.ptp(y_v) == 0.0:
                    score = -1.0
                else:
                    corr, _ = spearmanr(preds, y_v)
                    score = float(corr) if not np.isnan(corr) else -1.0

                if score > best_score:
                    best_score = score
                    best_alpha = alpha

            self.best_alpha_ = float(best_alpha)
            self.val_score_ = float(best_score)
            self.model = Ridge(alpha=self.best_alpha_, random_state=self.random_state)
            self.model.fit(X_tr, y_tr)

        elif len(X_tr) >= 2:
            # Fallback to internal LOOCV/GCV on training split when validation set is absent or <2 samples
            rcv = RidgeCV(alphas=self.alphas)
            rcv.fit(X_tr, y_tr)
            self.best_alpha_ = float(rcv.alpha_)
            self.val_score_ = None
            self.model = Ridge(alpha=self.best_alpha_, random_state=self.random_state)
            self.model.fit(X_tr, y_tr)

        else:
            self.best_alpha_ = float(self.alphas[len(self.alphas) // 2])
            self.val_score_ = None
            self.model = Ridge(alpha=self.best_alpha_, random_state=self.random_state)
            self.model.fit(X_tr, y_tr)

        self.coef_norm_ = float(np.linalg.norm(self.model.coef_))
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("RidgeFitnessPredictor must be fitted before predict().")
        X_arr = self._transform_features(X)
        return self.model.predict(X_arr).astype(np.float32)

    def get_params(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "best_alpha": self.best_alpha_,
            "val_score": self.val_score_,
            "coef_norm": self.coef_norm_,
            "standardize": self.standardize,
            "intercept": float(self.model.intercept_) if self.model else None,
            "is_fitted": self.is_fitted,
        }
