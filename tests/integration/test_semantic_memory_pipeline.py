"""Integration test connecting EvolutionaryMemory + SemanticMemoryOrchestrator inside EvolutionOrchestrator."""

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.semantic import SemanticMemoryConfig, SemanticMemoryOrchestrator
from evanthea.orchestrator import EvolutionOrchestrator, OrchestratorConfig
from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate


def test_semantic_memory_orchestrator_end_to_end_reuses_sequence_memory():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    train_s, val_s, test_multis, _ = yap1.get_split("mutation_order", seed=42, max_test_multis=300)

    surr = TabularBootstrapSurrogate(yap1.protein.wildtype_sequence, n_estimators=5, seed=42).fit_variants(
        train_s, val_variants=val_s
    )
    allowed_pos = sorted({m.position_1based for v in train_s for m in v.mutations})
    cand_lib = [(v.mutated_sequence, list(v.mutations)) for v in test_multis]

    base_mem = EvolutionaryMemory()
    sem_cfg = SemanticMemoryConfig.from_ablation_group(
        "M2_full_semantic_memory",
        target_id=yap1.dataset_id,
        assay_property=yap1.entry.score_semantics.property_name,
        seed=42,
    )
    sem = SemanticMemoryOrchestrator(config=sem_cfg, sequence_memory=base_mem)
    sem.seed_from_training_variants(train_s, surr.wt_baseline, surr.score_std, data_split_role="train")

    orch = EvolutionOrchestrator(
        protein=yap1.protein,
        surrogate=surr,
        config=OrchestratorConfig(
            protein_id=yap1.dataset_id,
            algorithm="adaptive_closed_loop",
            population_size=10,
            max_generations=4,
            max_evaluations=40,
            max_mutations_per_variant=2,
            top_k_structural_validation=5,
            strict_structural_hardening=False,
            enable_memory=True,
            seed=42,
        ),
        memory=base_mem,
        candidate_library=cand_lib,
        allowed_positions_1based=allowed_pos,
        semantic_memory=sem,
    )
    report = orch.run()
    assert report.total_unique_evaluations <= 40
    assert report.semantic_telemetry is not None
    assert report.semantic_telemetry["mutation_records"] > 0
    assert report.semantic_telemetry["landscape_regions"] > 0
    assert report.semantic_telemetry["population_snapshots"] >= 1
    assert base_mem.store.count_variants() == report.total_unique_evaluations
