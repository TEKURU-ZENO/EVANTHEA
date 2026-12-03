"""Integration test running Phase 12 controlled M0/M1/M2/M4 ablation pipeline & paired contrasts."""

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.memory.evaluation import (
    compute_paired_ablation_contrasts,
    run_controlled_memory_ablation,
    summarize_ablation_groups,
)


def test_phase12_controlled_ablation_and_statistical_comparison(tmp_path):
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    gfp = reg.load_dataset("GFP_AEQVI_Sarkisyan_2016")

    metrics = run_controlled_memory_ablation(
        dataset=gfp,
        target_role="development",
        groups=("M0_no_memory", "M1_exact_cache_only", "M2_full_semantic_memory", "M4_shuffled_evidence"),
        seeds=(42, 59, 76),
        experiment_types=("blind_library_screening",),
        budget_evaluations=30,
        population_size=8,
        max_generations=3,
        max_library_size=400,
        use_plm_surrogate=False,
        run_archives_dir=tmp_path / "run_archives",
    )
    assert len(metrics) == 12
    summaries = summarize_ablation_groups(metrics)
    assert len(summaries) == 4
    contrasts = compute_paired_ablation_contrasts(metrics, reference_group="M2_full_semantic_memory")
    assert len(contrasts) == 3
    assert all("paired_p_holm" in c and "cohens_dz" in c for c in contrasts)
