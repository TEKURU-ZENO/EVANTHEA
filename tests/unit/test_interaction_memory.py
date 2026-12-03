"""Unit tests for Phase 12.3 Epistatic Interaction Memory."""

from evanthea.data.schemas import Mutation
from evanthea.memory.semantic import ContextualMutationMemory, InteractionEpistasisMemory


def test_interaction_memory_detects_sign_epistasis_and_guards_insufficient_evidence():
    mut_mem = ContextualMutationMemory()
    epi_mem = InteractionEpistasisMemory(
        max_order=3,
        epistasis_threshold=0.25,
        min_supporting_singles_fraction=1.0,
    )
    m1 = Mutation(position_1based=10, ref_residue="A", mut_residue="V")
    m2 = Mutation(position_1based=25, ref_residue="G", mut_residue="D")
    m3 = Mutation(position_1based=40, ref_residue="S", mut_residue="T")

    # Both single mutants individually deleterious
    mut_mem.record_observation(
        "GB1", m1, -0.5, -0.6, [], "h1", "MEASURED", "train_experimental", data_split_role="train"
    )
    mut_mem.record_observation(
        "GB1", m2, -0.5, -0.6, [], "h2", "MEASURED", "train_experimental", data_split_role="train"
    )

    # Combined double m1+m2 is strongly positive -> reciprocal sign epistasis
    rec_pair = epi_mem.record_combination(
        target_id="GB1",
        mutations=[m1, m2],
        observed_combined_effect=1.4,
        mutation_memory=mut_mem,
        background_hash="h12",
        evidence_status="MEASURED",
        source_name="train_experimental",
        data_split_role="train",
    )
    assert rec_pair is not None
    assert rec_pair.epistasis_class == "reciprocal_sign_epistasis"
    assert rec_pair.epistasis_residual > 2.0

    # Triple involving unsupported m3 must NOT infer confident higher-order epistasis
    rec_triple = epi_mem.record_combination(
        target_id="GB1",
        mutations=[m1, m2, m3],
        observed_combined_effect=1.8,
        mutation_memory=mut_mem,
        background_hash="h123",
        evidence_status="PREDICTED",
        source_name="surrogate_prediction",
    )
    assert rec_triple is not None
    assert rec_triple.epistasis_class == "insufficient_evidence"
    assert rec_triple.confidence <= 0.25
