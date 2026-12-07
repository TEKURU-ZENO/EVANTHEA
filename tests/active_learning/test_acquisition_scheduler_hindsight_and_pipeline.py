"""Phase 16.5–16.8 tests: acquisitions, diversity batch selection, scheduler, hindsight guard & UCAL benchmarks."""

from __future__ import annotations

import pytest

from evanthea.active_learning import (
    ACQUISITION_STRATEGIES,
    ActiveLearningAcquisitionEngine,
    ActiveLearningMemoryBridge,
    AdaptiveEvaluationScheduler,
    BatchDiversitySelector,
)
from evanthea.active_learning.benchmarks import (
    build_dev_fitted_calibrators,
    run_closed_loop_ucal_matrix,
    run_sequential_pool_active_learning,
)
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.rl.policies.heuristics import StaticPolicyBaseline
from evanthea.rl.rlae_runner import prepare_target_bundle
from evanthea.structure.integration import build_target_structural_profile
from evanthea.uncertainty import (
    MultiModelCommitteeUncertainty,
    MultiSourceUncertaintyAggregator,
    StructuralUncertaintyEngine,
)


def test_acquisition_strategies_diversity_scheduler_and_hindsight_guard():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    wt = yap1.protein.wildtype_sequence
    singles = [r for r in yap1.records if r.num_mutations == 1 and r.raw_score is not None]
    train = singles[:100]
    pool = singles[100:140]

    comm = MultiModelCommitteeUncertainty(wt, seed=42).fit_variants(train)
    agg = MultiSourceUncertaintyAggregator(comm, structural_engine=None, target_score_std=comm.tabular.score_std)

    cands = [(r.mutated_sequence, r.mutations, r.variant_id) for r in pool]
    sched = AdaptiveEvaluationScheduler(max_unique_candidates=12)
    al_mem = ActiveLearningMemoryBridge(mode="enabled", seed=42)

    # All 11 registered acquisition strategies execute cleanly
    for strat in ACQUISITION_STRATEGIES:
        eng = ActiveLearningAcquisitionEngine(agg, strategy=strat, diversity_weight=0.25, seed=42)
        chosen = eng.select_batch(
            candidates=cands,
            evaluated_hashes=set(),
            batch_size=4,
            round_index=0,
            best_incumbent=float(max(float(x.raw_score) for x in train)),
            seen_sequences=[x.mutated_sequence for x in train[:10]],
            scheduler=sched,
        )
        assert len(chosen) == 4
        assert len(set(chosen)) == 4
        # Hindsight leakage check: AcquisitionDecisionRecord is frozen & unaltered after post-eval outcome
        dec_before = eng.decisions[0].model_copy(deep=True)
        with pytest.raises(Exception):
            eng.decisions[0].predicted_mean = 999.0  # type: ignore[misc]
        chosen_seq = cands[chosen[0]][0]
        chosen_muts = cands[chosen[0]][1]
        out = eng.record_post_evaluation(chosen_seq, realized_score=-0.5)
        assert out is not None and out.decision_id == dec_before.decision_id
        assert eng.decisions[0] == dec_before

        rep = agg.assess(chosen_muts, chosen_seq)
        al_mem.record_decision_time_report(rep)
        al_mem.observe_post_evaluation(chosen_muts, chosen_seq, -0.5)

    # Scheduler budget limit enforcement
    for ci in range(15):
        sched.mark_evaluated(f"hash_{ci}")
    assert sched.stopper.should_stop(sched.tracker)
    assert sched.tracker.unique_candidates_evaluated == 15
    assert sched.allowed_batch_size(5) == 0


def test_sequential_pool_and_closed_loop_ucal_pipeline():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    gb1 = reg.load_dataset("SPG1_STRSG_Olson_2014")
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    lp_yap1 = {m.position_1based: {a: 0.0 for a in "ACDEFGHIKLMNPQRSTVWY"} for v in yap1.records if v.num_mutations <= 1 for m in v.mutations}

    cals = build_dev_fitted_calibrators([(gb1, None)], seed=42)
    conformal_cal = cals["split_conformal"]
    assert conformal_cal.is_fitted

    prof_yap1 = build_target_structural_profile("YAP1_HUMAN_Araya_2012", yap1.protein.wildtype_sequence, use_openmm_md=False)
    pool_rows = run_sequential_pool_active_learning(
        tasks=[("YAP1_FROZEN", "confirmatory_frozen", yap1, prof_yap1, lp_yap1)],
        calibrator=conformal_cal,
        seeds=(42,),
        n_init=20,
        n_rounds=2,
        batch_size=15,
        pool_limit=120,
    )
    assert len(pool_rows) == len(ACQUISITION_STRATEGIES)

    bundle = prepare_target_bundle(yap1, "confirmatory_frozen", max_library_size=250, wt_logprob_table=lp_yap1)
    cl_rows = run_closed_loop_ucal_matrix(
        bundles=[bundle],
        profiles={bundle.dataset.dataset_id: prof_yap1},
        calibrator=conformal_cal,
        rlae_policy_builder=lambda: StaticPolicyBaseline("static_moei"),
        seeds=[42],
        tracks=("blind_library_screening",),
        budget_evaluations=40,
        population_size=10,
        max_generations=4,
    )
    assert len(cl_rows) == 14
    conds = {r["condition_name"] for r in cl_rows}
    assert "C3_ucal_full_system" in conds
    assert "A9_randomized_uncertainty" in conds
