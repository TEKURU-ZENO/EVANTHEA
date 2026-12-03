"""Unit tests for Phase 12.6 Explainable Semantic Retrieval and M3/M4 controls."""

from evanthea.data.schemas import Mutation
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.semantic import SemanticMemoryConfig, SemanticMemoryOrchestrator


def test_semantic_retrieval_traceability_and_control_modes():
    base_mem = EvolutionaryMemory()
    m1 = Mutation(position_1based=12, ref_residue="A", mut_residue="V")
    m2 = Mutation(position_1based=15, ref_residue="L", mut_residue="I")

    cfg = SemanticMemoryConfig.from_ablation_group("M2_full_semantic_memory", target_id="GFP")
    sem = SemanticMemoryOrchestrator(cfg, sequence_memory=base_mem)
    sem.mutation_memory.record_observation("GFP", m1, 1.0, 1.2, [], "h1", "MEASURED", "train_experimental", data_split_role="train")
    sem.mutation_memory.record_observation("GFP", m2, -0.8, -1.0, [], "h2", "MEASURED", "train_experimental", data_split_role="train")

    res = sem.retrieval.retrieve_candidate_guidance([m1])
    assert len(res.contributing_evidence_ids) >= 1
    assert res.provenance_counts.get("MEASURED", 0) >= 1
    assert res.aggregate_signal > 0.0
    assert res.control_mode_active == "none"

    # M3 & M4 negative controls annotate items and avoid informative retrieval guarantee
    m3_cfg = SemanticMemoryConfig.from_ablation_group("M3_randomized_retrieval", target_id="GFP")
    sem_m3 = SemanticMemoryOrchestrator(m3_cfg, sequence_memory=EvolutionaryMemory())
    sem_m3.mutation_memory.record_observation("GFP", m1, 1.0, 1.2, [], "h1", "MEASURED", "train_experimental", data_split_role="train")
    res_m3 = sem_m3.retrieval.retrieve_candidate_guidance([m1])
    assert res_m3.control_mode_active == "random_retrieval"
    assert res_m3.items[0].summary.startswith("[RANDOMIZED_CONTROL]")

    m4_cfg = SemanticMemoryConfig.from_ablation_group("M4_shuffled_evidence", target_id="GFP")
    sem_m4 = SemanticMemoryOrchestrator(m4_cfg, sequence_memory=EvolutionaryMemory())
    sem_m4.mutation_memory.record_observation("GFP", m1, 1.0, 1.2, [], "h1", "MEASURED", "train_experimental", data_split_role="train")
    sem_m4.mutation_memory.record_observation("GFP", m2, -1.0, -1.2, [], "h2", "MEASURED", "train_experimental", data_split_role="train")
    res_m4 = sem_m4.retrieval.retrieve_candidate_guidance([m1, m2])
    assert res_m4.control_mode_active == "shuffled_evidence"
    assert any("SHUFFLED_BIOLOGY_CONTROL" in it.summary for it in res_m4.items)
