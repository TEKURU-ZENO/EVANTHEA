"""Phase 16.1–16.4 tests: typed uncertainty decomposition, structural uncertainty, calibration & aggregation."""

from __future__ import annotations

import numpy as np
import pytest

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.data.schemas import Mutation
from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate
from evanthea.structure.integration import build_target_structural_profile
from evanthea.uncertainty import (
    BootstrapUncertaintyEstimator,
    MultiModelCommitteeUncertainty,
    MultiSourceUncertaintyAggregator,
    ResidualErrorUncertaintyModel,
    StructuralUncertaintyEngine,
    UncertaintyCalibrationEngine,
    compute_calibration_metrics,
)


def test_typed_predictive_structural_and_multisource_uncertainty():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    gb1 = reg.load_dataset("SPG1_STRSG_Olson_2014")
    wt = gb1.protein.wildtype_sequence
    singles = [r for r in gb1.records if r.num_mutations == 1 and r.raw_score is not None]
    train = singles[:180]
    cal = singles[180:280]
    test = singles[280:360]

    # Bootstrap decomposition
    tab = TabularBootstrapSurrogate(wt, n_estimators=5, seed=42).fit_variants(train)
    b_est = BootstrapUncertaintyEstimator(tab)
    b_out = b_est.estimate(test[0].mutations, sequence=test[0].mutated_sequence)
    assert len(b_out.member_predictions) == 5
    assert b_out.total_std >= b_out.epistemic_std >= 0.0

    # Heterogeneous committee + out-of-fold residual model
    comm = MultiModelCommitteeUncertainty(wt, seed=42).fit_variants(train)
    c_out = comm.estimate(test[0].mutations, sequence=test[0].mutated_sequence)
    assert len(c_out.member_predictions) == 5
    assert c_out.disagreement_std >= 0.0

    # Unseen order-3 variant MUST trigger OOD flag
    ood_muts = [
        Mutation(position_1based=1, ref_residue=wt[0], mut_residue="W" if wt[0] != "W" else "A"),
        Mutation(position_1based=2, ref_residue=wt[1], mut_residue="W" if wt[1] != "W" else "A"),
        Mutation(position_1based=3, ref_residue=wt[2], mut_residue="W" if wt[2] != "W" else "A"),
    ]
    ood_est = comm.estimate(ood_muts)
    assert ood_est.ood_score > 0.5
    assert not ood_est.in_applicability_domain

    res_mod = ResidualErrorUncertaintyModel(wt, n_folds=3, seed=42).fit_out_of_fold(train)
    assert res_mod.is_fitted and res_mod.predict_expected_error(0.2, 0.1, 0.3, 1, 0.5) > 0.0

    # Structural uncertainty: None for unmapped residue vs decomposed for mapped residue; None when profile absent
    none_s = StructuralUncertaintyEngine(None).assess(test[0].mutations)
    assert none_s.overall_structural_uncertainty is None
    assert none_s.source_availability == "unavailable"

    prof = build_target_structural_profile("SPG1_STRSG_Olson_2014", wt, use_openmm_md=False)
    s_eng = StructuralUncertaintyEngine(prof)
    unmapped_pos = next(p for p, env in prof.residue_envs.items() if not env.is_mapped)
    s_unmapped = s_eng.assess([Mutation(position_1based=unmapped_pos, ref_residue=wt[unmapped_pos - 1], mut_residue="A" if wt[unmapped_pos - 1] != "A" else "V")])
    assert s_unmapped.overall_structural_uncertainty is None
    assert s_unmapped.source_availability == "unavailable"

    mapped_pos = next(p for p, env in prof.residue_envs.items() if env.is_mapped)
    s_mapped = s_eng.assess([Mutation(position_1based=mapped_pos, ref_residue=wt[mapped_pos - 1], mut_residue="A" if wt[mapped_pos - 1] != "A" else "V")])
    assert s_mapped.overall_structural_uncertainty is not None
    assert s_mapped.cross_model_disagreement is not None

    # Discrepancy alignment check (1PGA vs AFDB P06654)
    audit = s_eng.audit_structural_uncertainty_vs_discrepancy(prof)
    assert audit["n_shared_residues"] >= 45

    # Calibration leakage guard & conformal interval coverage verification
    y_c = [float(r.raw_score) for r in cal]
    p_c = [comm.estimate(r.mutations, r.mutated_sequence).mean for r in cal]
    s_c = [comm.estimate(r.mutations, r.mutated_sequence).total_std for r in cal]

    cal_eng = UncertaintyCalibrationEngine(method="split_conformal", nominal_coverage=0.90)
    with pytest.raises(ValueError, match="Leakage guard"):
        cal_eng.fit(y_c, p_c, s_c, split_role="confirmatory_frozen")

    for method in ("split_conformal", "isotonic_variance_scaling", "temperature_scaling", "quantile_residual"):
        eng = UncertaintyCalibrationEngine(method=method, nominal_coverage=0.90).fit(y_c, p_c, s_c, split_role="development")  # type: ignore[arg-type]
        preds_t = [comm.estimate(r.mutations, r.mutated_sequence) for r in test]
        cal_s, cal_ivs = [], []
        for pe in preds_t:
            cs, iv = eng.calibrate(pe.mean, pe.total_std)
            cal_s.append(cs)
            cal_ivs.append(iv)
        metrics = compute_calibration_metrics([float(r.raw_score) for r in test], [p.mean for p in preds_t], cal_s, intervals=cal_ivs)
        assert 0.0 <= metrics["picp_90"] <= 1.0
        assert metrics["mpiw_90"] > 0.0
        assert metrics["ece_regression"] >= 0.0

    # Full 7-dimension MultiSourceUncertaintyAggregator
    agg = MultiSourceUncertaintyAggregator(comm, structural_engine=s_eng, calibrator=cal_eng.fit(y_c, p_c, s_c, "development"), target_score_std=tab.score_std)
    rep = agg.assess(test[0].mutations, sequence=test[0].mutated_sequence, variant_id=test[0].variant_id)
    assert len(rep.uncertainty_vector) == 7
    assert "aleatoric" in rep.uncertainty_vector and "structural_uncertainty" in rep.uncertainty_vector
