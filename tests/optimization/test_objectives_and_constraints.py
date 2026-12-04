"""Unit tests for Phase 13 objectives, provenance guards, compatibility registry, and constraints."""

import pytest

from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.evolution.individual import Individual
from evanthea.optimization.constraints import BiologicalConstraintEngine
from evanthea.optimization.objectives import (
    DirectionAwareNormalizer,
    ObjectiveCompatibilityRegistry,
    ObjectiveProvenance,
    ObjectiveSpec,
)


def test_objective_provenance_and_compatibility_registry():
    with pytest.raises(ValueError, match="Held-out"):
        ObjectiveProvenance(
            objective_name="predicted_function",
            evidence_status="MEASURED",
            source_name="dms",
            target_id="GFP",
            data_split_role="held_out_test",
        )
    with pytest.raises(ValueError, match="(?i)surrogate"):
        ObjectiveProvenance(
            objective_name="predicted_function",
            evidence_status="MEASURED",
            source_name="surrogate_prediction",
            target_id="GFP",
        )

    reg = ObjectiveCompatibilityRegistry.default_registry()
    ddg_chk = reg.check("GFP_AEQVI_Sarkisyan_2016", "blind_library_screening", "experimental_ddg")
    assert ddg_chk is not None
    assert not ddg_chk.is_available and ddg_chk.evidence_status == "UNMEASURED"


def test_direction_aware_normalization_and_hard_soft_constraints():
    specs = [
        ObjectiveSpec(name="fn", direction="maximize"),
        ObjectiveSpec(name="ddg", direction="minimize"),
    ]
    norm = DirectionAwareNormalizer(specs)
    norm.update_bounds_from_training("fn", [0.0, 10.0])
    norm.update_bounds_from_training("ddg", [-5.0, 5.0])

    v_miss, is_m = norm.normalize("fn", float("nan"))
    assert v_miss is None and is_m

    v_min_good, _ = norm.normalize("ddg", -5.0)
    v_min_bad, _ = norm.normalize("ddg", 5.0)
    assert v_min_good > v_min_bad

    wt = "ACDEFGHIKLM"
    ce = BiologicalConstraintEngine(wt, max_mutations=2, protected_positions={1})
    bad_hard = Individual(
        variant=VariantRecord(
            variant_id="bad",
            protein_id="T",
            mutations=[Mutation(position_1based=1, ref_residue="A", mut_residue="V")],
            mutated_sequence="VCDEFGHIKLM",
        )
    )
    res_bad = ce.assess(bad_hard)
    assert not res_bad.is_hard_feasible and not bad_hard.is_feasible

    good = Individual(
        variant=VariantRecord(
            variant_id="ok",
            protein_id="T",
            mutations=[Mutation(position_1based=2, ref_residue="C", mut_residue="A")],
            mutated_sequence="AADEFGHIKLM",
        )
    )
    res_ok = ce.assess(good, epistemic_uncertainty=0.2)
    assert res_ok.is_hard_feasible and good.is_feasible

    # Natural WT homopolymer runs must remain hard-feasible unless extended/created by mutations
    wt_poly = "AAAAACDEFGHIKLM"
    ce_poly = BiologicalConstraintEngine(wt_poly, max_mutations=2)
    ok_poly = Individual(
        variant=VariantRecord(
            variant_id="ok_poly",
            protein_id="T",
            mutations=[Mutation(position_1based=8, ref_residue="E", mut_residue="V")],
            mutated_sequence="AAAAACDVFGHIKLM",
        )
    )
    assert ce_poly.assess(ok_poly).is_hard_feasible
    bad_poly = Individual(
        variant=VariantRecord(
            variant_id="bad_poly",
            protein_id="T",
            mutations=[Mutation(position_1based=6, ref_residue="C", mut_residue="A")],
            mutated_sequence="AAAAAADEFGHIKLM",
        )
    )
    assert not ce_poly.assess(bad_poly).is_hard_feasible
