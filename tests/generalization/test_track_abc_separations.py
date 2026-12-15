"""Phase 18 Generalization Tests: Track C Zero-Label Surrogate & ddG Optimization Orientation."""

from __future__ import annotations

from evanthea.benchmark.registry import DatasetRegistry
from evanthea.data.schemas import Mutation
from evanthea.protein.sequence import apply_mutations
from evanthea.validation import ZeroLabelPriorCommittee, ZeroLabelPriorSurrogate
from evanthea.validation.generalization_engine import _orient_dataset_for_maximization


def test_track_c_zero_label_surrogate_and_ddg_orientation() -> None:
    reg = DatasetRegistry.load()
    barnase = reg.load_dataset("FireProtDB_ddG_v2__P00648")
    oriented = _orient_dataset_for_maximization(barnase)
    assert oriented.records[0].raw_score == -float(barnase.records[0].raw_score)  # type: ignore[arg-type]

    wt = oriented.protein.wildtype_sequence
    zs = ZeroLabelPriorSurrogate(wt_sequence=wt)
    comm = ZeroLabelPriorCommittee(zs)
    m = Mutation(position_1based=10, ref_residue=wt[9], mut_residue="A" if wt[9] != "A" else "V")
    seq_mut = apply_mutations(wt, [m])
    est = comm.estimate([m], sequence=seq_mut)
    assert est.method_name == "ZeroLabelPriorCommittee_TrackC"
    assert est.epistemic_std > 0.0 and est.total_std >= est.epistemic_std


def test_spearman_ci95_and_track_c_non_comparability() -> None:
    import csv
    from pathlib import Path
    from evanthea.validation.generalization_engine import _spearman_ci95

    lo, hi = _spearman_ci95(0.2863, 28)
    assert lo < 0.0 < hi  # Small sample crosses zero cleanly
    with open(Path("reports/phase18/18_3_generalization/cross_target_generalization.csv"), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    tc_rows = [r for r in rows if r["regime"] == "TRACK_C_STRICT_ZERO_LABEL_HOLDOUT"]
    assert tc_rows and all(r["hv_comparability_scope"] == "NON_COMMENSURABLE_PRIOR_SCALE" for r in tc_rows)
    assert all(r["delta_hv4_trackB_minus_regime"] == "" for r in tc_rows)
