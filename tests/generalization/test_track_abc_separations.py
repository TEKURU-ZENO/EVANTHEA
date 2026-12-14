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
