"""Unit tests for Phase 14.4–14.6 RL strategy policies, SEM modes, and hierarchical controller."""

import numpy as np

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.rl.evolution_env import MARKOV_OBS_DIM, POMDP_OBS_DIM
from evanthea.rl.hierarchical import HierarchicalRLController
from evanthea.rl.policies import (
    A2CStrategyPolicy,
    ContextualBanditPolicy,
    DQNStrategyPolicy,
    HeuristicAdaptivePolicy,
    PPOStrategyPolicy,
    SACStrategyPolicy,
    StaticPolicyBaseline,
)
from evanthea.rl.rlae_runner import make_env_from_bundle, prepare_target_bundle, train_rlae_policy


def test_all_rlae_policies_train_and_select_cleanly():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    gb1 = reg.load_dataset("SPG1_STRSG_Olson_2014")
    singles = [v for v in gb1.records if v.num_mutations <= 1]
    wt_mock_lp = {m.position_1based: {a: 0.0 for a in "ACDEFGHIKLMNPQRSTVWY"} for v in singles for m in v.mutations}
    bundle = prepare_target_bundle(gb1, "development", max_library_size=250, wt_logprob_table=wt_mock_lp)

    policies = [
        PPOStrategyPolicy(obs_dim=MARKOV_OBS_DIM, use_gru=False, use_pomdp_stack=False, hidden_dim=32, seed=42),
        PPOStrategyPolicy(obs_dim=MARKOV_OBS_DIM, use_gru=True, use_pomdp_stack=False, hidden_dim=32, seed=42),
        A2CStrategyPolicy(obs_dim=POMDP_OBS_DIM, hidden_dim=32, seed=42),
        DQNStrategyPolicy(obs_dim=POMDP_OBS_DIM, hidden_dim=32, batch_size=4, seed=42),
        SACStrategyPolicy(obs_dim=POMDP_OBS_DIM, act_dim=5, hidden_dim=32, batch_size=4, seed=42),
        ContextualBanditPolicy(context_dim=MARKOV_OBS_DIM, action_dim=12, seed=42),
        HierarchicalRLController(markov_dim=MARKOV_OBS_DIM, pomdp_dim=POMDP_OBS_DIM, hidden_dim=32, seed=42),
    ]

    for pol in policies:
        stats = train_rlae_policy(
            policy=pol,
            dev_bundles=[bundle],
            tracks=("blind_library_screening",),
            n_episodes=3,
            budget_evaluations=30,
            population_size=8,
            max_generations=3,
            update_every=2,
            seed=42,
        )
        assert np.isfinite(stats["late_return"])

    env_disabled = make_env_from_bundle(bundle, track="blind_library_screening", memory_mode="disabled", budget_evaluations=24, population_size=8, max_generations=3)
    p_obs, info = env_disabled.reset(seed=42)
    assert np.allclose(info["markov_obs"][-3:], 0.0)  # semantic memory features masked to zero

    env_shuffled = make_env_from_bundle(bundle, track="blind_library_screening", memory_mode="shuffled", budget_evaluations=24, population_size=8, max_generations=3)
    p_sh, info_sh = env_shuffled.reset(seed=42)
    assert p_sh.shape == (POMDP_OBS_DIM,) and info_sh["markov_obs"].shape == (MARKOV_OBS_DIM,)

    heur = HeuristicAdaptivePolicy(seed=42)
    stat = StaticPolicyBaseline("static_moei")
    a_h, _ = heur.select_action(p_obs, info["markov_obs"], deterministic=True)
    a_s, _ = stat.select_action(p_obs, info["markov_obs"], deterministic=True)
    assert isinstance(a_h, int) and 0 <= a_h < 12
    assert isinstance(a_s, int) and a_s == 3
