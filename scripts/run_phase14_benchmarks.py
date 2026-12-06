"""Phase 14.7 RLAE Training (GFP + GB1 Dev Only) & Matched-Budget Cross-Target Benchmarks."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.runner import _save_split_manifest
from evanthea.rl.evolution_env import MARKOV_OBS_DIM, POMDP_OBS_DIM
from evanthea.rl.hierarchical import HierarchicalRLController
from evanthea.rl.memory_rl import MemoryRLMode
from evanthea.rl.policies import (
    A2CStrategyPolicy,
    BaseStrategyPolicy,
    ContextualBanditPolicy,
    DQNStrategyPolicy,
    HeuristicAdaptivePolicy,
    PPOStrategyPolicy,
    SACStrategyPolicy,
    StaticPolicyBaseline,
)
from evanthea.rl.reward_engine import RLAERewardConfig
from evanthea.rl.rlae_runner import (
    evaluate_rlae_conditions_on_bundles,
    prepare_target_bundle,
    train_rlae_policy,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase14.benchmarks")


def main() -> None:
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    out_dir = Path("reports/phase14")
    mf_dir = out_dir / "manifests"
    search_dir = out_dir / "search"
    mf_dir.mkdir(parents=True, exist_ok=True)
    search_dir.mkdir(parents=True, exist_ok=True)

    target_specs = [
        ("development", reg.load_dataset("GFP_AEQVI_Sarkisyan_2016")),
        ("development", reg.load_dataset("SPG1_STRSG_Olson_2014")),
        ("confirmatory_frozen", reg.load_dataset("YAP1_HUMAN_Araya_2012")),
    ]

    bundles = []
    for role, ds in target_specs:
        logger.info(f"[Phase 14] Preparing target bundle & WT ESM-2 marginals for {ds.dataset_id} [{role}]...")
        _, _, _, split_mf = ds.get_split("mutation_order", seed=42, max_test_multis=25000)
        _save_split_manifest(split_mf, mf_dir)
        bundles.append(prepare_target_bundle(ds, role, max_library_size=25000))  # type: ignore[arg-type]

    dev_bundles = [b for b in bundles if b.target_role == "development"]

    # Initialize trainable RL policies (strictly trained ONLY on development GFP + GB1!)
    ppo_markov = PPOStrategyPolicy(obs_dim=MARKOV_OBS_DIM, use_gru=False, use_pomdp_stack=False, hidden_dim=64, seed=42, name="ppo_markov")
    ppo_pomdp = PPOStrategyPolicy(obs_dim=MARKOV_OBS_DIM, use_gru=True, use_pomdp_stack=False, hidden_dim=64, seed=42, name="ppo_pomdp_gru")
    a2c_pol = A2CStrategyPolicy(obs_dim=POMDP_OBS_DIM, hidden_dim=64, seed=42)
    dqn_pol = DQNStrategyPolicy(obs_dim=POMDP_OBS_DIM, hidden_dim=64, batch_size=32, seed=42)
    sac_pol = SACStrategyPolicy(obs_dim=POMDP_OBS_DIM, act_dim=5, hidden_dim=64, batch_size=32, seed=42)
    bandit_pol = ContextualBanditPolicy(context_dim=MARKOV_OBS_DIM, action_dim=12, seed=42)
    hier_pol = HierarchicalRLController(markov_dim=MARKOV_OBS_DIM, pomdp_dim=POMDP_OBS_DIM, hidden_dim=64, seed=42, name="hierarchical_sem_rl")

    train_logs: List[Dict[str, Any]] = []
    for pol in (ppo_markov, ppo_pomdp, a2c_pol, dqn_pol, sac_pol, bandit_pol, hier_pol):
        stats = train_rlae_policy(
            policy=pol,
            dev_bundles=dev_bundles,
            tracks=("blind_library_screening", "unconstrained_de_novo"),
            memory_mode="enabled",
            enable_exact_cache=True,
            n_episodes=32,
            budget_evaluations=180,
            population_size=20,
            max_generations=9,
            update_every=4,
            seed=42,
        )
        train_logs.append({"policy": pol.name, **stats})

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"manager": hier_pol.manager.state_dict(), "worker": hier_pol.worker.state_dict()}, ckpt_dir / "hierarchical_sem_rl.pt")
    torch.save(ppo_pomdp.net.state_dict(), ckpt_dir / "ppo_pomdp_gru.pt")
    torch.save(ppo_markov.net.state_dict(), ckpt_dir / "ppo_markov.pt")

    train_csv = search_dir / "training_summary.csv"
    with open(train_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(train_logs[0].keys()))
        w.writeheader()
        w.writerows(train_logs)

    condition_builders: List[Tuple[str, Callable[[], BaseStrategyPolicy], MemoryRLMode, bool, Optional[RLAERewardConfig]]] = [
        ("hierarchical_sem_rl", lambda: hier_pol, "enabled", True, None),
        ("ppo_pomdp_gru", lambda: ppo_pomdp, "enabled", True, None),
        ("ppo_markov", lambda: ppo_markov, "enabled", True, None),
        ("a2c", lambda: a2c_pol, "enabled", True, None),
        ("dqn", lambda: dqn_pol, "enabled", True, None),
        ("sac_continuous", lambda: sac_pol, "enabled", True, None),
        ("linucb_bandit", lambda: bandit_pol, "enabled", True, None),
        ("heuristic_adaptive", lambda: HeuristicAdaptivePolicy(seed=42), "enabled", True, None),
        ("phase13_moei", lambda: StaticPolicyBaseline("static_moei"), "enabled", True, None),
        ("static_nsga2", lambda: StaticPolicyBaseline("static_nsga2"), "disabled", True, None),
        ("static_nsga3", lambda: StaticPolicyBaseline("static_nsga3"), "disabled", True, None),
        ("static_spea2", lambda: StaticPolicyBaseline("static_spea2"), "disabled", True, None),
        ("static_moead", lambda: StaticPolicyBaseline("static_moead"), "disabled", True, None),
    ]

    seeds = tuple(42 + 17 * i for i in range(20))
    all_records = evaluate_rlae_conditions_on_bundles(
        condition_builders=condition_builders,
        bundles=bundles,
        experiment_family="algorithm_benchmark",
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        seeds=seeds,
        budget_evaluations=180,
        population_size=20,
        max_generations=9,
    )

    csv_p = search_dir / "benchmark_seed_metrics.csv"
    rows = [r.model_dump() for r in all_records]
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Saved {len(rows)} Phase 14 RLAE benchmark records -> {csv_p}")


if __name__ == "__main__":
    main()
