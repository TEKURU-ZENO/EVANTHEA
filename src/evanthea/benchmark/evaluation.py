"""Phase 11.4 Standardized Regression, Ranking, Uncertainty, and Coverage Metrics."""

from __future__ import annotations

import math
from typing import Any, Dict, Literal, Optional, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score

from evanthea.benchmark.external_runner import compute_ndcg_at_k
from evanthea.benchmark.schemas import BenchmarkMetricRecord, SplitProtocolName
from evanthea.evaluation.metrics import (
    compute_mae,
    compute_pearson,
    compute_r2,
    compute_rmse,
    compute_spearman,
    compute_top_k_enrichment,
)


def compute_top_hit_rate_and_precision(
    y_true_oriented: np.ndarray,
    y_pred_oriented: np.ndarray,
    percentile: float = 0.05,
    k_prec: int = 20,
) -> Tuple[Optional[float], Optional[float]]:
    """Computes fraction of predicted top-q% hitting true top-q%, and Precision@k_prec."""
    n = len(y_true_oriented)
    if n < 5:
        return None, None
    q_thresh = float(np.quantile(y_true_oriented, 1.0 - percentile))
    k_q = max(1, math.ceil(percentile * n))
    pred_top_q = np.argsort(-y_pred_oriented, kind="stable")[:k_q]
    hit_rate = float(np.mean(y_true_oriented[pred_top_q] >= q_thresh))

    k_eff = min(k_prec, n)
    pred_top_k = set(np.argsort(-y_pred_oriented, kind="stable")[:k_eff].tolist())
    true_top_k = set(np.argsort(-y_true_oriented, kind="stable")[:k_eff].tolist())
    prec_k = float(len(pred_top_k & true_top_k) / k_eff)
    return hit_rate, prec_k


def compute_uncertainty_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: Optional[np.ndarray],
    val_std: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Computes ECE, 95% PI coverage & width, uncertainty-error rho, and optional OOD AUROC."""
    if y_std is None or len(y_std) < 5:
        return {
            "calibration_ece": None,
            "pi_coverage_95": None,
            "pi_width_95": None,
            "uncertainty_error_spearman": None,
            "ood_auroc": None,
        }

    abs_err = np.abs(y_true - y_pred)
    safe_std = np.maximum(y_std, 1e-4)
    z_abs = abs_err / safe_std

    cov_68 = float(np.mean(z_abs <= 1.0))
    cov_95 = float(np.mean(z_abs <= 1.96))
    ece = float((abs(cov_68 - 0.6827) + abs(cov_95 - 0.95)) / 2.0)
    pi_width_95 = float(np.mean(2.0 * 1.96 * safe_std))
    unc_rho = compute_spearman(safe_std, abs_err)

    ood_auroc: Optional[float] = None
    if val_std is not None and len(val_std) >= 5 and len(safe_std) >= 5:
        labels = np.concatenate([np.zeros(len(val_std)), np.ones(len(safe_std))])
        scores = np.concatenate([np.asarray(val_std, dtype=np.float64), safe_std])
        if np.ptp(scores) > 0:
            ood_auroc = float(roc_auc_score(labels, scores))

    return {
        "calibration_ece": ece,
        "pi_coverage_95": cov_95,
        "pi_width_95": pi_width_95,
        "uncertainty_error_spearman": unc_rho,
        "ood_auroc": ood_auroc,
    }


def compute_benchmark_metrics(
    dataset_id: str,
    assay_property: str,
    protocol: SplitProtocolName,
    seed: int,
    model_name: str,
    model_category: str,
    direction: Literal["higher_is_better", "lower_is_better"],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_train: int,
    n_val: int,
    runtime_sec: float,
    y_std: Optional[np.ndarray] = None,
    val_std: Optional[np.ndarray] = None,
    peak_memory_mb: Optional[float] = None,
    forward_passes: Optional[int] = None,
    unique_sequences_evaluated: int = 0,
    target_transform_mode: str = "identity",
    target_transform_params: Optional[Dict[str, Any]] = None,
) -> BenchmarkMetricRecord:
    """Computes complete coverage-aware metrics respecting biological optimization direction."""
    y_t_all = np.asarray(y_true, dtype=np.float64)
    y_p_all = np.asarray(y_pred, dtype=np.float64)
    valid_mask = np.isfinite(y_t_all) & np.isfinite(y_p_all)
    n_total = len(y_t_all)
    n_valid = int(np.sum(valid_mask))
    coverage = float(n_valid / n_total) if n_total > 0 else 0.0

    if n_valid < 2:
        return BenchmarkMetricRecord(
            dataset_id=dataset_id,
            assay_property=assay_property,
            protocol=protocol,
            seed=seed,
            model_name=model_name,
            model_category=model_category,
            status="FAILED",
            unsupported_reason=f"Too few finite predictions ({n_valid}/{n_total}).",
            n_train=n_train,
            n_val=n_val,
            n_test_total=n_total,
            n_valid_predictions=n_valid,
            coverage=coverage,
            runtime_sec=float(runtime_sec),
            peak_memory_mb=peak_memory_mb,
            forward_passes=forward_passes,
            unique_sequences_evaluated=unique_sequences_evaluated,
            target_transform_mode=target_transform_mode,
            target_transform_params=target_transform_params or {},
        )

    yt = y_t_all[valid_mask]
    yp = y_p_all[valid_mask]
    ys = np.asarray(y_std, dtype=np.float64)[valid_mask] if y_std is not None else None

    # Orient ranking metrics so "top" always means biologically more favorable (e.g. negative ddG)
    sign = -1.0 if direction == "lower_is_better" else 1.0
    yt_ord = sign * yt
    yp_ord = sign * yp

    top5_hit, prec20 = compute_top_hit_rate_and_precision(yt_ord, yp_ord, percentile=0.05, k_prec=20)
    top10_hit, _ = compute_top_hit_rate_and_precision(yt_ord, yp_ord, percentile=0.10, k_prec=20)
    unc_dict = compute_uncertainty_metrics(yt, yp, ys, val_std=val_std)

    return BenchmarkMetricRecord(
        dataset_id=dataset_id,
        assay_property=assay_property,
        protocol=protocol,
        seed=seed,
        model_name=model_name,
        model_category=model_category,
        status="COMPLETED",
        n_train=n_train,
        n_val=n_val,
        n_test_total=n_total,
        n_valid_predictions=n_valid,
        coverage=coverage,
        mae=compute_mae(yt, yp),
        rmse=compute_rmse(yt, yp),
        pearson_r=compute_pearson(yt, yp),
        spearman_rho=compute_spearman(yt, yp),
        r2=compute_r2(yt, yp),
        ndcg_at_50=compute_ndcg_at_k(yt_ord, yp_ord, k=50),
        ndcg_at_100=compute_ndcg_at_k(yt_ord, yp_ord, k=100),
        top5pct_enrichment=compute_top_k_enrichment(yt_ord, yp_ord, percentile=0.05),
        top10pct_enrichment=compute_top_k_enrichment(yt_ord, yp_ord, percentile=0.10),
        top5pct_hit_rate=top5_hit,
        top10pct_hit_rate=top10_hit,
        precision_at_20=prec20,
        calibration_ece=unc_dict["calibration_ece"],
        pi_coverage_95=unc_dict["pi_coverage_95"],
        pi_width_95=unc_dict["pi_width_95"],
        uncertainty_error_spearman=unc_dict["uncertainty_error_spearman"],
        ood_auroc=unc_dict["ood_auroc"],
        runtime_sec=float(runtime_sec),
        peak_memory_mb=peak_memory_mb,
        forward_passes=forward_passes,
        unique_sequences_evaluated=unique_sequences_evaluated,
        target_transform_mode=target_transform_mode,
        target_transform_params=target_transform_params or {},
    )
