"""End-to-end integration test for Phase 14 development training -> frozen YAP1 transfer & leakage guard."""

import pytest

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.rl.evolution_env import MARKOV_OBS_DIM, POMDP_OBS_DIM
from evanthea.rl.hierarchical import HierarchicalRLController
from evanthea.rl.policies import HeuristicAdaptivePolicy, PPOStrategyPolicy, StaticPolicyBaseline
from evanthea.rl.rlae_runner import (
    evaluate_rlae_conditions_on_bundles,
    prepare_target_bundle,
    summarize_and_contrast_phase14,
    train_rlae_policy,
)


def test_phase14_dev_train_and_frozen_transfer_pipeline():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    gb1 = reg.load_dataset("SPG1_STRSG_Olson_2014")
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")

    lp_gb1 = {m.position_1based: {a: 0.0 for a in "ACDEFGHIKLMNPQRSTVWY"} for v in gb1.records if v.num_mutations <= 1 for m in v.mutations}
    lp_yap1 = {m.position_1based: {a: 0.0 for a in "ACDEFGHIKLMNPQRSTVWY"} for v in yap1.records if v.num_mutations <= 1 for m in v.mutations}

    dev_bundle = prepare_target_bundle(gb1, "development", max_library_size=250, wt_logprob_table=lp_gb1)
    frozen_bundle = prepare_target_bundle(yap1, "confirmatory_frozen", max_library_size=250, wt_logprob_table=lp_yap1)

    h_pol = HierarchicalRLController(markov_dim=MARKOV_OBS_DIM, pomdp_dim=POMDP_OBS_DIM, hidden_dim=32, seed=42)
    # Leakage guard check: attempting to train on confirmatory_frozen must raise ValueError
    with pytest.raises(ValueError, match="Leakage guard"):
        train_rlae_policy(h_pol, [frozen_bundle], n_episodes=1)

    train_rlae_policy(
        h_pol,
        [dev_bundle],
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        n_episodes=4,
        budget_evaluations=30,
        population_size=8,
        max_generations=3,
        update_every=2,
        seed=42,
    )
    ppo_pol = PPOStrategyPolicy(obs_dim=MARKOV_OBS_DIM, use_gru=True, hidden_dim=32, seed=42)
    train_rlae_policy(ppo_pol, [dev_bundle], n_episodes=4, budget_evaluations=30, population_size=8, max_generations=3, update_every=2, seed=42)

    conds = [
        ("hierarchical_sem_rl", lambda: h_pol, "enabled", True, None),
        ("ppo_pomdp_gru", lambda: ppo_pol, "enabled", True, None),
        ("heuristic_adaptive", lambda: HeuristicAdaptivePolicy(seed=42), "enabled", True, None),
        ("static_moei", lambda: StaticPolicyBaseline("static_moei"), "enabled", True, None),
    ]
    recs = evaluate_rlae_conditions_on_bundles(
        condition_builders=conds,
        bundles=[dev_bundle, frozen_bundle],
        experiment_family="algorithm_benchmark",
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        seeds=(42, 59),
        budget_evaluations=30,
        population_size=8,
        max_generations=3,
    )
    assert len(recs) == 4 * 2 * 2 * 2
    assert all(r.unique_evaluations <= 30 for r in recs)
    assert all(r.transfer_status == "confirmatory_zero_shot_frozen" for r in recs if r.dataset_id == "YAP1_HUMAN_Araya_2012" and r.condition_name in {"hierarchical_sem_rl", "ppo_pomdp_gru"})

    sums, cons = summarize_and_contrast_phase14(recs, reference_condition="hierarchical_sem_rl")
    assert len(sums) == 4 * 2 * 2
    assert len(cons) == 3 * 2 * 2
