"""Unit tests for Semantic Memory schemas, provenance guards, and M0-M9 ablation presets."""

import pytest

from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.semantic import (
    ABLATION_PRESETS,
    MemoryEvidenceProvenance,
    SemanticMemoryConfig,
    SemanticMemoryOrchestrator,
)


def test_provenance_blocks_heldout_and_surrogate_measured_mislabeling():
    with pytest.raises(ValueError, match="Held-out test measurements"):
        MemoryEvidenceProvenance(
            evidence_id="ev1",
            evidence_status="MEASURED",
            source_name="dms_assay",
            target_id="GFP",
            sequence_background_hash="abc",
            data_split_role="held_out_test",
        )

    with pytest.raises(ValueError, match="cannot be tagged as MEASURED"):
        MemoryEvidenceProvenance(
            evidence_id="ev2",
            evidence_status="MEASURED",
            source_name="surrogate_prediction",
            target_id="GFP",
            sequence_background_hash="abc",
            data_split_role="search_time",
        )


def test_m0_through_m9_ablation_presets_and_seed_guard():
    assert len(ABLATION_PRESETS) == 10
    m0 = SemanticMemoryConfig.from_ablation_group("M0_no_memory", target_id="GFP")
    m1 = SemanticMemoryConfig.from_ablation_group("M1_exact_cache_only", target_id="GFP")
    m2 = SemanticMemoryConfig.from_ablation_group("M2_full_semantic_memory", target_id="GFP")
    m9 = SemanticMemoryConfig.from_ablation_group("M9_static_semantic_memory", target_id="GFP")

    assert not m0.enable_exact_cache and not m0.online_updates
    assert m1.enable_exact_cache and not m1.enable_mutation_memory
    assert m2.enable_mutation_memory and m2.enable_interaction_memory and m2.online_updates
    assert not m9.online_updates

    mem = EvolutionaryMemory()
    sem = SemanticMemoryOrchestrator(m2, sequence_memory=mem)
    v = VariantRecord(
        variant_id="v1",
        protein_id="GFP",
        mutations=[Mutation(position_1based=1, ref_residue="M", mut_residue="A")],
        mutated_sequence="ACDE",
        raw_score=2.0,
        is_wildtype=False,
        num_mutations=1,
    )
    with pytest.raises(ValueError, match="held-out"):
        sem.seed_from_training_variants([v], wt_baseline=1.0, scale_std=0.5, data_split_role="held_out_test")
