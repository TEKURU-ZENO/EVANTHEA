"""Unit tests for Phase 12.2 Contextual Mutation Memory."""

from evanthea.data.schemas import Mutation
from evanthea.memory.semantic import ContextualMutationMemory


def test_contextual_mutation_memory_preserves_sequence_background_and_target_isolation():
    mem = ContextualMutationMemory()
    m42 = Mutation(position_1based=42, ref_residue="A", mut_residue="V")
    bg_a = [Mutation(position_1based=10, ref_residue="L", mut_residue="I")]
    bg_b = [Mutation(position_1based=99, ref_residue="G", mut_residue="D")]

    # Positive effect in background A, deleterious effect in background B
    mem.record_observation(
        target_id="GFP",
        mutation=m42,
        raw_delta=1.2,
        normalized_effect=1.5,
        background_mutations=bg_a,
        background_hash="hash_bg_a",
        evidence_status="MEASURED",
        source_name="train_experimental",
        data_split_role="train",
    )
    mem.record_observation(
        target_id="GFP",
        mutation=m42,
        raw_delta=-1.0,
        normalized_effect=-1.2,
        background_mutations=bg_b,
        background_hash="hash_bg_b",
        evidence_status="MEASURED",
        source_name="train_experimental",
        data_split_role="train",
    )

    eff_a, conf_a, _ = mem.query_context("GFP", m42, parent_background=bg_a)
    eff_b, conf_b, _ = mem.query_context("GFP", m42, parent_background=bg_b)
    eff_other, conf_other, _ = mem.query_context("GB1", m42, parent_background=bg_a)

    assert conf_a > 0.0 and conf_b > 0.0
    assert eff_a > eff_b
    assert eff_a > 0.0 and eff_b < 0.0
    assert conf_other == 0.0 and eff_other == 0.0
