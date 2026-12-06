"""Unit tests for Phase 14.1–14.3 POMDP environment, state representation, actions, and rewards."""

import numpy as np
import pytest

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.rl.actions import (
    CANONICAL_STRATEGY_ACTIONS,
    ConstraintSafeActionExecutor,
    EvolutionaryAction,
)
from evanthea.rl.evolution_env import (
    MARKOV_OBS_DIM,
    POMDP_OBS_DIM,
    EvolutionaryStrategyEnv,
)
from evanthea.rl.reward_engine import EvolutionaryRewardEngine, RLAERewardConfig
from evanthea.rl.rlae_runner import make_env_from_bundle, prepare_target_bundle


def test_action_space_sanitization_and_continuous_mapping():
    assert len(CANONICAL_STRATEGY_ACTIONS) == 12
    c_act = EvolutionaryAction.from_continuous_vector([-0.8, 0.9, 0.6, 0.5, 0.8], sem_available=True)
    assert c_act.macro_strategy == "exploit"
    assert c_act.max_step_mutations == 2

    c_no_sem = EvolutionaryAction.from_continuous_vector([0.7, 0.1, 0.2, 0.9, 0.1], sem_available=False)
    assert c_no_sem.sem_trust == 0.0 and c_no_sem.hotspot_bias == 0.0

    executor = ConstraintSafeActionExecutor(max_allowed_mutations=3, sem_available=False)
    safe = executor.sanitize(CANONICAL_STRATEGY_ACTIONS[4], track="blind_library_screening", remaining_budget=5)
    assert safe.sem_trust == 0.0
    assert safe.crossover_mode == "off"
    assert safe.crossover_prob == 0.0


def test_reward_modes_and_anti_hacking_differentiation():
    shaped = EvolutionaryRewardEngine(RLAERewardConfig(mode="shaped_normalized"))
    hack = EvolutionaryRewardEngine(RLAERewardConfig(mode="hv_only_hackable"))
    sparse = EvolutionaryRewardEngine(RLAERewardConfig(mode="sparse_terminal"))

    # Collapsed diversity + high constraint violation but positive HV delta
    r_sh = shaped.compute_step_reward(1.0, 1.5, 0.04, 0.005, 1.0, 0.4, 20, 0.6, 0.3, 4, is_terminal=False)
    r_hk = hack.compute_step_reward(1.0, 1.5, 0.04, 0.005, 1.0, 0.4, 20, 0.6, 0.3, 4, is_terminal=False)
    r_sp = sparse.compute_step_reward(1.0, 1.5, 0.04, 0.005, 1.0, 0.4, 20, 0.6, 0.3, 4, is_terminal=False)

    assert r_hk.total_reward > 0.0
    assert r_sh.total_reward < r_hk.total_reward  # penalizes diversity drop, feasibility drop & violation
    assert r_sp.total_reward == 0.0


def test_evolutionary_env_determinism_and_budget_bounds():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    singles = [v for v in yap1.records if v.num_mutations <= 1]
    wt_mock_lp = {m.position_1based: {a: 0.0 for a in "ACDEFGHIKLMNPQRSTVWY"} for v in singles for m in v.mutations}

    bundle = prepare_target_bundle(yap1, "confirmatory_frozen", max_library_size=300, wt_logprob_table=wt_mock_lp)
    env1 = make_env_from_bundle(bundle, track="blind_library_screening", budget_evaluations=40, population_size=10, max_generations=4, seed=42)
    env2 = make_env_from_bundle(bundle, track="blind_library_screening", budget_evaluations=40, population_size=10, max_generations=4, seed=42)

    o1, i1 = env1.reset(seed=42)
    o2, i2 = env2.reset(seed=42)
    assert o1.shape == (POMDP_OBS_DIM,)
    assert i1["markov_obs"].shape == (MARKOV_OBS_DIM,)
    assert np.allclose(o1, o2)

    for a in (3, 0, 6):
        no1, r1, t1, tr1, _ = env1.step(a)
        no2, r2, t2, tr2, _ = env2.step(a)
        assert np.allclose(no1, no2)
        assert r1 == pytest.approx(r2)
        assert t1 == t2 and tr1 == tr2

    assert env1.budget_used <= 40
