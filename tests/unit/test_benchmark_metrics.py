"""Unit tests for Phase 11.4 evaluation metrics, ddG orientation, coverage, and model capabilities."""

import numpy as np
import pytest

from evanthea.benchmark.adapters import ProteinGymAdapter
from evanthea.benchmark.evaluation import compute_benchmark_metrics
from evanthea.benchmark.model_registry import get_default_model_registry
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.runner import run_predictor_benchmark_matrix


def test_metrics_respect_ddg_lower_is_better_orientation_and_partial_coverage():
    # For ddG (lower_is_better), negative values are top stabilizing candidates
    y_true = np.array([-3.0, -2.5, -2.0, -0.5, 0.2, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)
    y_pred = np.array([-2.9, -2.4, -1.9, -0.4, 0.1, 1.1, 1.6, 2.1, np.nan, np.nan], dtype=np.float64)
    y_std = np.full(10, 0.2, dtype=np.float64)
    val_std = np.full(8, 0.1, dtype=np.float64)

    rec = compute_benchmark_metrics(
        dataset_id="FP_DDG",
        assay_property="thermodynamic_stability_ddg",
        protocol="random",
        seed=42,
        model_name="TestModel",
        model_category="surrogate",
        direction="lower_is_better",
        y_true=y_true,
        y_pred=y_pred,
        n_train=20,
        n_val=8,
        runtime_sec=0.1,
        y_std=y_std,
        val_std=val_std,
    )
    assert rec.status == "COMPLETED"
    assert rec.n_test_total == 10
    assert rec.n_valid_predictions == 8
    assert rec.coverage == pytest.approx(0.8, abs=1e-6)
    assert rec.spearman_rho == pytest.approx(1.0, abs=1e-6)
    assert rec.ndcg_at_50 is not None and rec.ndcg_at_50 > 0.99
    assert rec.pi_coverage_95 == pytest.approx(1.0, abs=1e-6)
    assert rec.ood_auroc == pytest.approx(1.0, abs=1e-6)


def test_model_capability_gating_emits_explicit_unsupported_records():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    tem1 = ProteinGymAdapter().load(reg.get("BLAT_ECOLX_Firnberg_2014"))
    models = get_default_model_registry(include_heavy_plm=False)

    # TEM-1 supports position_held_out (where AdditiveSingleMutant is UNSUPPORTED),
    # and does NOT support mutation_order (where ALL models emit UNSUPPORTED).
    recs = run_predictor_benchmark_matrix(
        datasets=[tem1],
        protocols=["position_held_out", "mutation_order"],
        models=models,
        seeds=(42,),
        max_test_eval=200,
    )
    add_pos = next(r for r in recs if r.protocol == "position_held_out" and r.model_name == "AdditiveSingleMutant")
    assert add_pos.status == "UNSUPPORTED"
    assert "position_held_out" in (add_pos.unsupported_reason or "")

    ridge_pos = next(r for r in recs if r.protocol == "position_held_out" and r.model_name == "Ridge")
    assert ridge_pos.status == "COMPLETED"
    assert ridge_pos.coverage == pytest.approx(1.0)

    order_recs = [r for r in recs if r.protocol == "mutation_order"]
    assert len(order_recs) == len(models)
    assert all(r.status == "UNSUPPORTED" for r in order_recs)
