"""Phase 14.8 Controlled RL Ablations (Memory, POMDP History, Hierarchy & Reward Hacking)."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys
from typing import Callable, List, Optional, Tuple
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.rl.evolution_env import MARKOV_OBS_DIM, POMDP_OBS_DIM
from evanthea.rl.hierarchical import HierarchicalRLController
from evanthea.rl.memory_rl import MemoryRLMode
from evanthea.rl.policies import (
    BaseStrategyPolicy,
    HeuristicAdaptivePolicy,
    PPOStrategyPolicy,
    StaticPolicyBaseline,
)
from evanthea.rl.reward_engine import RLAERewardConfig
from evanthea.rl.rlae_runner import (
    evaluate_rlae_conditions_on_bundles,
    prepare_target_bundle,
    train_rlae_policy,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase14.ablations")


def main() -> None:
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    out_dir = Path("reports/phase14/ablations")
    out_dir.mkdir(parents=True, exist_ok=True)

    target_specs = [
        ("development", reg.load_dataset("GFP_AEQVI_Sarkisyan_2016")),
        ("development", reg.load_dataset("SPG1_STRSG_Olson_2014")),
        ("confirmatory_frozen", reg.load_dataset("YAP1_HUMAN_Araya_2012")),
    ]
    bundles = [prepare_target_bundle(ds, role, max_library_size=25000) for role, ds in target_specs]  # type: ignore[arg-type]
    dev_bundles = [b for b in bundles if b.target_role == "development"]

    ab_specs: List[Tuple[str, BaseStrategyPolicy, MemoryRLMode, bool, Optional[RLAERewardConfig]]] = [
        ("hierarchical_sem_rl", HierarchicalRLController(MARKOV_OBS_DIM, POMDP_OBS_DIM, hidden_dim=64, seed=42, name="hierarchical_sem_rl"), "enabled", True, RLAERewardConfig(mode="shaped_normalized")),
        ("memory_free_rl", HierarchicalRLController(MARKOV_OBS_DIM, POMDP_OBS_DIM, hidden_dim=64, seed=42, name="memory_free_rl"), "disabled", False, RLAERewardConfig(mode="shaped_normalized")),
        ("randomized_memory_rl", HierarchicalRLController(MARKOV_OBS_DIM, POMDP_OBS_DIM, hidden_dim=64, seed=42, name="randomized_memory_rl"), "randomized", True, RLAERewardConfig(mode="shaped_normalized")),
        ("shuffled_memory_rl", HierarchicalRLController(MARKOV_OBS_DIM, POMDP_OBS_DIM, hidden_dim=64, seed=42, name="shuffled_memory_rl"), "shuffled", True, RLAERewardConfig(mode="shaped_normalized")),
        ("flat_ppo_no_hierarchy", PPOStrategyPolicy(MARKOV_OBS_DIM, use_gru=True, hidden_dim=64, seed=42, name="flat_ppo_no_hierarchy"), "enabled", True, RLAERewardConfig(mode="shaped_normalized")),
        ("markov_no_pomdp_history", PPOStrategyPolicy(MARKOV_OBS_DIM, use_gru=False, use_pomdp_stack=False, hidden_dim=64, seed=42, name="markov_no_pomdp_history"), "enabled", True, RLAERewardConfig(mode="shaped_normalized")),
        ("sparse_reward_rl", HierarchicalRLController(MARKOV_OBS_DIM, POMDP_OBS_DIM, hidden_dim=64, seed=42, name="sparse_reward_rl"), "enabled", True, RLAERewardConfig(mode="sparse_terminal")),
        ("raw_unnormalized_reward_rl", HierarchicalRLController(MARKOV_OBS_DIM, POMDP_OBS_DIM, hidden_dim=64, seed=42, name="raw_unnormalized_reward_rl"), "enabled", True, RLAERewardConfig(mode="raw_unnormalized")),
        ("hv_only_reward_hacking_check", HierarchicalRLController(MARKOV_OBS_DIM, POMDP_OBS_DIM, hidden_dim=64, seed=42, name="hv_only_reward_hacking_check"), "enabled", True, RLAERewardConfig(mode="hv_only_hackable")),
    ]

    ckpt_dir = Path("reports/phase14/checkpoints")
    for cname, pol, mem_m, ex_cache, r_cfg in ab_specs:
        if cname == "hierarchical_sem_rl" and (ckpt_dir / "hierarchical_sem_rl.pt").is_file():
            st = torch.load(ckpt_dir / "hierarchical_sem_rl.pt", map_location="cpu", weights_only=True)
            pol.manager.load_state_dict(st["manager"])  # type: ignore[attr-defined]
            pol.worker.load_state_dict(st["worker"])    # type: ignore[attr-defined]
            logger.info("Loaded trained checkpoint for ablation reference 'hierarchical_sem_rl'.")
            continue
        if cname == "flat_ppo_no_hierarchy" and (ckpt_dir / "ppo_pomdp_gru.pt").is_file():
            pol.net.load_state_dict(torch.load(ckpt_dir / "ppo_pomdp_gru.pt", map_location="cpu", weights_only=True))  # type: ignore[attr-defined]
            logger.info("Loaded trained checkpoint for ablation 'flat_ppo_no_hierarchy'.")
            continue
        if cname == "markov_no_pomdp_history" and (ckpt_dir / "ppo_markov.pt").is_file():
            pol.net.load_state_dict(torch.load(ckpt_dir / "ppo_markov.pt", map_location="cpu", weights_only=True))  # type: ignore[attr-defined]
            logger.info("Loaded trained checkpoint for ablation 'markov_no_pomdp_history'.")
            continue
        train_rlae_policy(
            policy=pol,
            dev_bundles=dev_bundles,
            tracks=("blind_library_screening", "unconstrained_de_novo"),
            memory_mode=mem_m,
            enable_exact_cache=ex_cache,
            reward_config=r_cfg,
            n_episodes=32,
            budget_evaluations=180,
            population_size=20,
            max_generations=9,
            update_every=4,
            seed=42,
        )

    cond_builders: List[Tuple[str, Callable[[], BaseStrategyPolicy], MemoryRLMode, bool, Optional[RLAERewardConfig]]] = [
        (cname, (lambda p=pol: p), mem_m, ex_cache, r_cfg) for cname, pol, mem_m, ex_cache, r_cfg in ab_specs
    ]
    cond_builders.append(("heuristic_adaptive", lambda: HeuristicAdaptivePolicy(seed=42), "enabled", True, None))
    cond_builders.append(("static_moei", lambda: StaticPolicyBaseline("static_moei"), "enabled", True, None))

    seeds = tuple(42 + 17 * i for i in range(20))
    recs = evaluate_rlae_conditions_on_bundles(
        condition_builders=cond_builders,
        bundles=bundles,
        experiment_family="ablation",
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        seeds=seeds,
        budget_evaluations=180,
        population_size=20,
        max_generations=9,
    )

    csv_p = out_dir / "ablation_seed_metrics.csv"
    rows = [r.model_dump() for r in recs]
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Saved {len(rows)} Phase 14 RL ablation records -> {csv_p}")


if __name__ == "__main__":
    main()
