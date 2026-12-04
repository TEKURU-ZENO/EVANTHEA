"""Integration test running Phase 13 blind_library & unconstrained_de_novo pipelines."""

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.optimization.orchestration import (
    run_phase13_benchmark_suite,
    summarize_and_compare_phase13,
)


def test_phase13_end_to_end_multi_objective_suite():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    singles = [v for v in yap1.records if v.num_mutations <= 1]
    wt_mock_lp = {m.position_1based: {a: 0.0 for a in "ACDEFGHIKLMNPQRSTVWY"} for v in singles for m in v.mutations}

    conditions = [
        ("evanthea_moei_sem", dict(algorithm_mode="evanthea_moei_sem", enable_exact_cache=True, enable_sem=True, adaptive_selection=True, preserve_diversity=True)),
        ("nsga2", dict(algorithm_mode="nsga2", enable_exact_cache=True, enable_sem=False, adaptive_selection=False, preserve_diversity=True)),
        ("nsga3", dict(algorithm_mode="nsga3", enable_exact_cache=True, enable_sem=False, adaptive_selection=False, preserve_diversity=True)),
        ("weighted_sum", dict(algorithm_mode="weighted_sum", enable_exact_cache=True, enable_sem=False, adaptive_selection=False, preserve_diversity=False)),
    ]
    recs = run_phase13_benchmark_suite(
        dataset=yap1,
        target_role="confirmatory_frozen",
        conditions=conditions,
        experiment_family="algorithm_benchmark",
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        seeds=(42, 59, 76),
        budget_evaluations=30,
        population_size=8,
        max_generations=3,
        max_library_size=300,
        wt_logprob_table=wt_mock_lp,
    )
    assert len(recs) == 24
    assert all(r.hypervolume >= 0.0 for r in recs)
    summary, contrasts = summarize_and_compare_phase13(recs, reference_condition="evanthea_moei_sem")
    assert len(summary) == 8
    assert len(contrasts) == 6
