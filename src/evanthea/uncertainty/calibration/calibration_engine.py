"""Phase 16.3 Calibration & Reliability Engine (Conformal, Isotonic, Temperature, Quantile + Regression Metrics)."""

from __future__ import annotations

import math
from typing import Dict, Literal, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr, pearsonr
from sklearn.isotonic import IsotonicRegression

from evanthea.uncertainty.schemas import PredictionInterval

CalibrationMethod = Literal[
    "uncalibrated",
    "split_conformal",
    "isotonic_variance_scaling",
    "temperature_scaling",
    "quantile_residual",
]


def compute_calibration_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    std_pred: Sequence[float],
    intervals: Optional[Sequence[PredictionInterval]] = None,
    n_bins: int = 8,
) -> Dict[str, float]:
    """Computes full regression calibration & selective-risk profile (never ECE-only)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    sp = np.maximum(np.asarray(std_pred, dtype=np.float64), 1e-6)
    abs_err = np.abs(yt - yp)

    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    nll = float(np.mean(0.5 * np.log(2.0 * math.pi * (sp**2)) + 0.5 * ((yt - yp) / sp) ** 2))

    rho_ue = float(spearmanr(sp, abs_err).statistic) if (len(sp) > 2 and np.std(sp) > 1e-9) else 0.0
    pear_ue = float(pearsonr(sp, abs_err).statistic) if (len(sp) > 2 and np.std(sp) > 1e-9) else 0.0
    if math.isnan(rho_ue):
        rho_ue = 0.0
    if math.isnan(pear_ue):
        pear_ue = 0.0

    if intervals is not None and len(intervals) == len(yt):
        lows = np.asarray([iv.lower for iv in intervals], dtype=np.float64)
        ups = np.asarray([iv.upper for iv in intervals], dtype=np.float64)
    else:
        lows = yp - 1.645 * sp
        ups = yp + 1.645 * sp
    picp = float(np.mean((yt >= lows) & (yt <= ups)))
    mpiw = float(np.mean(np.maximum(0.0, ups - lows)))

    # Regression ECE: weighted bin difference between predicted std and empirical RMSE in bin
    order = np.argsort(sp)
    bins = np.array_split(order, min(n_bins, max(1, len(order) // 8)))
    ece_reg = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        w = len(b) / len(sp)
        b_rmse = float(np.sqrt(np.mean((yt[b] - yp[b]) ** 2)))
        b_rms_std = float(np.sqrt(np.mean(sp[b] ** 2)))
        ece_reg += w * abs(b_rmse - b_rms_std)

    # Selective risk @ 50% (RMSE among lowest-uncertainty 50% vs overall)
    half_k = max(1, len(sp) // 2)
    low_u_idx = order[:half_k]
    sel_risk_50 = float(np.sqrt(np.mean((yt[low_u_idx] - yp[low_u_idx]) ** 2)))

    # Brier score for exceedance probability P(|err| > median_std) under Gaussian calibrated residual
    tau_thresh = float(np.median(abs_err))
    p_exceed = np.asarray([math.erfc(tau_thresh / (math.sqrt(2.0) * s)) for s in sp], dtype=np.float64)
    y_exceed = (abs_err > tau_thresh).astype(np.float64)
    brier = float(np.mean((p_exceed - y_exceed) ** 2))

    # Calibration slope (empirical |err| ~ slope * std + intercept)
    slope = float(np.cov(sp, abs_err)[0, 1] / (np.var(sp) + 1e-12)) if np.var(sp) > 1e-12 else 0.0

    return {
        "rmse": rmse,
        "nll": nll,
        "spearman_unc_err": rho_ue,
        "pearson_unc_err": pear_ue,
        "picp_90": picp,
        "mpiw_90": mpiw,
        "ece_regression": float(ece_reg),
        "selective_risk_50": sel_risk_50,
        "brier_exceedance": brier,
        "calibration_slope": slope,
    }


class UncertaintyCalibrationEngine:
    """Fits uncertainty calibrators STRICTLY on development calibration folds (zero confirmatory leakage)."""

    def __init__(
        self,
        method: CalibrationMethod = "split_conformal",
        nominal_coverage: float = 0.90,
        calibration_dataset_id: Optional[str] = None,
        min_calibration_samples: int = 10,
    ) -> None:
        self.method: CalibrationMethod = method
        self.nominal_coverage = float(nominal_coverage)
        self.calibration_dataset_id: Optional[str] = calibration_dataset_id
        self.min_calibration_samples: int = int(min_calibration_samples)
        self.calibration_sample_count: int = 0
        self.is_fitted: bool = False
        self._conformal_q: float = 1.645
        self._temp_tau: float = 1.0
        self._iso: Optional[IsotonicRegression] = None
        self._q_low: float = -1.645
        self._q_high: float = 1.645
        self._dev_std_floor: float = 0.05

    def fit(
        self,
        y_cal: Sequence[float],
        y_pred_cal: Sequence[float],
        std_cal: Sequence[float],
        split_role: str = "development",
        calibration_dataset_id: Optional[str] = None,
    ) -> "UncertaintyCalibrationEngine":
        if split_role == "confirmatory_frozen":
            raise ValueError("Leakage guard: Calibrators MUST NEVER be fitted on confirmatory_frozen targets.")
        if calibration_dataset_id is not None:
            self.calibration_dataset_id = calibration_dataset_id
        yc = np.asarray(y_cal, dtype=np.float64)
        yp = np.asarray(y_pred_cal, dtype=np.float64)
        sc = np.maximum(np.asarray(std_cal, dtype=np.float64), 1e-5)
        self.calibration_sample_count = int(len(yc))
        if len(yc) < self.min_calibration_samples:
            self.is_fitted = False
            return self

        res = yc - yp
        abs_res = np.abs(res)
        norm_res = abs_res / sc
        self._dev_std_floor = float(max(1e-4, np.percentile(abs_res, 10.0)))

        # Temperature scaling minimizing Gaussian NLL
        opt = minimize_scalar(
            lambda t: float(np.mean(0.5 * np.log((t * sc) ** 2) + 0.5 * (res / (t * sc)) ** 2)),
            bounds=(0.15, 8.0),
            method="bounded",
        )
        self._temp_tau = float(opt.x) if opt.success else 1.0

        # Split conformal finite-sample normalized quantile
        n = len(norm_res)
        q_level = min(1.0, math.ceil((n + 1) * self.nominal_coverage) / n)
        self._conformal_q = float(np.quantile(norm_res, q_level, method="higher" if hasattr(np, "quantile") else "linear"))

        # Isotonic variance calibration mapping raw std -> expected RMSE-scaled |error|
        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=self._dev_std_floor)
        self._iso.fit(sc, abs_res * math.sqrt(math.pi / 2.0))

        # Asymmetric normalized residual quantiles
        alpha = 1.0 - self.nominal_coverage
        signed_norm = res / sc
        self._q_low = float(np.quantile(signed_norm, alpha / 2.0))
        self._q_high = float(np.quantile(signed_norm, 1.0 - alpha / 2.0))
        self.is_fitted = True
        return self

    def calibrate(
        self,
        mean_pred: float,
        raw_std: float,
    ) -> Tuple[float, PredictionInterval]:
        sc = max(float(raw_std), 1e-5)
        if not self.is_fitted or self.method == "uncalibrated":
            z = 1.645
            return sc, PredictionInterval(
                lower=float(mean_pred - z * sc),
                upper=float(mean_pred + z * sc),
                nominal_coverage=self.nominal_coverage,
                method="uncalibrated",
            )

        if self.method == "temperature_scaling":
            cal_s = max(self._dev_std_floor, sc * self._temp_tau)
            half = 1.645 * cal_s
            return cal_s, PredictionInterval(
                lower=float(mean_pred - half),
                upper=float(mean_pred + half),
                nominal_coverage=self.nominal_coverage,
                method="temperature_scaling",
            )

        if self.method == "isotonic_variance_scaling" and self._iso is not None:
            cal_s = float(max(self._dev_std_floor, float(self._iso.predict([sc])[0])))
            half = 1.645 * cal_s
            return cal_s, PredictionInterval(
                lower=float(mean_pred - half),
                upper=float(mean_pred + half),
                nominal_coverage=self.nominal_coverage,
                method="isotonic_variance_scaling",
            )

        if self.method == "quantile_residual":
            low = float(mean_pred + self._q_low * sc)
            high = float(mean_pred + self._q_high * sc)
            cal_s = float(max(self._dev_std_floor, (high - low) / (2.0 * 1.645)))
            return cal_s, PredictionInterval(
                lower=low,
                upper=high,
                nominal_coverage=self.nominal_coverage,
                method="quantile_residual",
            )

        # Default: split_conformal
        half = self._conformal_q * sc
        cal_s = float(max(self._dev_std_floor, half / 1.645))
        return cal_s, PredictionInterval(
            lower=float(mean_pred - half),
            upper=float(mean_pred + half),
            nominal_coverage=self.nominal_coverage,
            method="split_conformal",
        )
