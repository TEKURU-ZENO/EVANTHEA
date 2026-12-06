"""Phase 14.7 & 14.8 RLAE Training, Zero-Shot Transfer Evaluation, Ablation & Statistical Engine."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from pydantic import BaseModel
from scipy.stats import ttest_rel, wilcoxon

if TYPE_CHECKING:
    from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.evolution.individual import Individual
from evanthea.evolution.pareto import compute_spacing_metric
from evanthea.optimization.orchestration import precompute_wt_esm2_logprobs
from evanthea.optimization.pareto.indicators import (
    compute_epsilon_indicator,
    compute_generational_distance,
    compute_igd_plus,
)
from evanthea.optimization.pareto.sorting import constrained_non_dominated_sort
from evanthea.predictors.closed_loop_plm import LandscapeSurrogate, TabularBootstrapSurrogate
from evanthea.protein.sequence import compute_sequence_hash
from evanthea.rl.evolution_env.env import EvolutionaryStrategyEnv, SearchTrack
from evanthea.rl.memory_rl import MemoryRLMode
from evanthea.rl.policies.base import BaseStrategyPolicy
from evanthea.rl.reward_engine import RLAERewardConfig
from evanthea.verification import ExactMatchExperimentalEvaluator, apply_holm_bonferroni

logger = logging.getLogger(__name__)


class RLAESeedMetricRecord(BaseModel):
    """Per-seed evaluation record preserving track, memory provenance, RL return, and fallback telemetry."""

    dataset_id: str
    target_role: Literal["development", "confirmatory_frozen"]
    track: SearchTrack
    experiment_family: Literal["algorithm_benchmark", "ablation"]
    condition_name: str
    transfer_status: Literal["development_in_distribution", "confirmatory_zero_shot_frozen", "static_or_heuristic"]
    reward_mode: str = "shaped_normalized"
    memory_mode: str = "enabled"
    seed: int
    budget_evaluations: int
    unique_evaluations: int
    cache_hits: int
    hypervolume: float
    hypervolume_per_unique_eval: float
    spacing: float = 0.0
    igd_plus: Optional[float] = None
    epsilon_indicator: Optional[float] = None
    generational_distance: Optional[float] = None
    archive_size: int = 0
    archive_stability: float = 0.0
    feasible_candidate_rate: float = 1.0
    soft_feasible_rate: float = 1.0
    hamming_diversity: float = 0.0
    position_entropy: float = 0.0
    cluster_count: float = 0.0
    measured_coverage: float = 0.0
    measured_function_mean: Optional[float] = None
    measured_function_top1: Optional[float] = None
    predicted_function_mean: float = 0.0
    plausibility_mean: float = 0.0
    stability_solubility_mean: float = 0.0
    novelty_mean: float = 0.0
    rl_return: float = 0.0
    policy_entropy: float = 0.0
    action_diversity: float = 0.0
    fallback_count: int = 0
    runtime_sec: float = 0.0
    tradeoff_records_learned: int = 0


@dataclass
class PreparedTargetBundle:
    """Reusable pre-split, pre-fitted development/frozen bundle ensuring zero leakage across targets."""

    dataset: BenchmarkDataset
    target_role: Literal["development", "confirmatory_frozen"]
    train_singles: List[VariantRecord]
    allowed_pos: List[int]
    surrogate: LandscapeSurrogate
    exact_eval: ExactMatchExperimentalEvaluator
    cand_lib: List[Tuple[str, List[Mutation]]]
    cand_lib_index: Tuple[List[str], Dict[int, List[int]], Dict[Tuple[int, str], List[int]]]
    wt_logprob_table: Optional[Dict[int, Dict[str, float]]]


def prepare_target_bundle(
    dataset: BenchmarkDataset,
    target_role: Literal["development", "confirmatory_frozen"],
    max_library_size: int = 25000,
    wt_logprob_table: Optional[Dict[int, Dict[str, float]]] = None,
) -> PreparedTargetBundle:
    """Prepares strict mutation_order split, TabularBootstrapSurrogate, and WT ESM-2 marginals."""
    train_s, val_s, test_multis, _ = dataset.get_split("mutation_order", seed=42, max_test_multis=max_library_size)
    singles_all = [v for v in dataset.records if v.num_mutations <= 1 and v.raw_score is not None]
    allowed_pos = sorted({m.position_1based for v in singles_all for m in v.mutations})
    surr = TabularBootstrapSurrogate(dataset.protein.wildtype_sequence, n_estimators=7, seed=42).fit_variants(
        train_s, val_variants=val_s
    )
    if dataset.multi_tuples:
        exact_eval = ExactMatchExperimentalEvaluator(dataset_id=dataset.dataset_id, fast_tuples=dataset.multi_tuples)
    else:
        exact_eval = ExactMatchExperimentalEvaluator(dataset_id=dataset.dataset_id, experimental_records=test_multis)

    cand_lib: List[Tuple[str, List[Mutation]]] = [(v.mutated_sequence, list(v.mutations)) for v in test_multis]
    lib_hashes: List[str] = []
    lib_by_pos: Dict[int, List[int]] = {}
    lib_by_pos_aa: Dict[Tuple[int, str], List[int]] = {}
    for li, (lseq, lmuts) in enumerate(cand_lib):
        lib_hashes.append(compute_sequence_hash(lseq))
        for m in lmuts:
            lib_by_pos.setdefault(m.position_1based, []).append(li)
            lib_by_pos_aa.setdefault((m.position_1based, m.mut_residue), []).append(li)

    if wt_logprob_table is None:
        wt_logprob_table = precompute_wt_esm2_logprobs(dataset.protein.wildtype_sequence, allowed_pos)

    return PreparedTargetBundle(
        dataset=dataset,
        target_role=target_role,
        train_singles=train_s,
        allowed_pos=allowed_pos,
        surrogate=surr,
        exact_eval=exact_eval,
        cand_lib=cand_lib,
        cand_lib_index=(lib_hashes, lib_by_pos, lib_by_pos_aa),
        wt_logprob_table=wt_logprob_table,
    )


def make_env_from_bundle(
    bundle: PreparedTargetBundle,
    track: SearchTrack,
    memory_mode: MemoryRLMode = "enabled",
    enable_exact_cache: bool = True,
    reward_config: Optional[RLAERewardConfig] = None,
    budget_evaluations: int = 180,
    population_size: int = 20,
    max_generations: int = 9,
    seed: int = 42,
) -> EvolutionaryStrategyEnv:
    return EvolutionaryStrategyEnv(
        dataset=bundle.dataset,
        surrogate=bundle.surrogate,
        train_singles=bundle.train_singles,
        allowed_positions=bundle.allowed_pos,
        wt_logprob_table=bundle.wt_logprob_table,
        exact_eval=bundle.exact_eval,
        candidate_library=bundle.cand_lib if track == "blind_library_screening" else None,
        candidate_library_index=bundle.cand_lib_index if track == "blind_library_screening" else None,
        track=track,
        target_role=bundle.target_role,
        budget_evaluations=budget_evaluations,
        population_size=population_size,
        max_generations=max_generations,
        memory_mode=memory_mode,
        enable_exact_cache=enable_exact_cache,
        reward_config=reward_config,
        seed=seed,
    )


def train_rlae_policy(
    policy: BaseStrategyPolicy,
    dev_bundles: Sequence[PreparedTargetBundle],
    tracks: Sequence[SearchTrack] = ("blind_library_screening", "unconstrained_de_novo"),
    memory_mode: MemoryRLMode = "enabled",
    enable_exact_cache: bool = True,
    reward_config: Optional[RLAERewardConfig] = None,
    n_episodes: int = 40,
    budget_evaluations: int = 180,
    population_size: int = 20,
    max_generations: int = 9,
    update_every: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    """Trains a strategy policy strictly on development targets (never touching confirmatory YAP1)."""
    for b in dev_bundles:
        if b.target_role != "development":
            raise ValueError(f"Leakage guard triggered: cannot train RL policy on '{b.dataset.dataset_id}' ({b.target_role}).")

    if not policy.is_trainable:
        return {"mean_train_return": 0.0, "n_episodes": 0}

    rng = np.random.default_rng(seed)
    returns: List[float] = []
    envs: List[EvolutionaryStrategyEnv] = []
    for b in dev_bundles:
        for trk in tracks:
            envs.append(
                make_env_from_bundle(
                    b,
                    track=trk,
                    memory_mode=memory_mode,
                    enable_exact_cache=enable_exact_cache,
                    reward_config=reward_config,
                    budget_evaluations=budget_evaluations,
                    population_size=population_size,
                    max_generations=max_generations,
                    seed=seed,
                )
            )

    t0 = time.perf_counter()
    for ep in range(n_episodes):
        env = envs[ep % len(envs)]
        ep_seed = int(seed + 1000 + ep * 13 + rng.integers(0, 7))
        p_obs, info = env.reset(seed=ep_seed)
        m_obs = info["markov_obs"]
        policy.reset_episode()
        done = False
        ep_ret = 0.0

        while not done:
            act, meta = policy.select_action(p_obs, m_obs, info=info, deterministic=False)
            next_p, rew, term, trunc, next_info = env.step(act)
            next_m = next_info["markov_obs"]
            done = term or trunc
            policy.observe_transition(p_obs, m_obs, act, rew, next_p, next_m, done, meta=meta)
            p_obs, m_obs, info = next_p, next_m, next_info
            ep_ret += rew

        returns.append(ep_ret)
        if (ep + 1) % max(1, update_every) == 0 or ep == n_episodes - 1:
            policy.update()

    elapsed = time.perf_counter() - t0
    logger.info(
        f"Trained RL policy '{policy.name}' over {n_episodes} dev episodes in {elapsed:.1f}s "
        f"(early return={np.mean(returns[:8]):.2f} -> late return={np.mean(returns[-8:]):.2f})"
    )
    return {
        "n_episodes": float(n_episodes),
        "early_return": float(np.mean(returns[: min(8, len(returns))])),
        "late_return": float(np.mean(returns[-min(8, len(returns)) :])),
        "train_time_sec": float(elapsed),
    }


def evaluate_policy_episode(
    policy: BaseStrategyPolicy,
    env: EvolutionaryStrategyEnv,
    condition_name: str,
    experiment_family: Literal["algorithm_benchmark", "ablation"],
    seed: int,
    deterministic: bool = True,
) -> Tuple[RLAESeedMetricRecord, List[Individual]]:
    """Executes one deterministic evaluation episode and packages complete Phase 14 telemetry."""
    p_obs, info = env.reset(seed=seed)
    m_obs = info["markov_obs"]
    policy.reset_episode()
    done = False
    ep_ret = 0.0
    entropies: List[float] = []
    fallbacks = 0

    while not done:
        act, meta = policy.select_action(p_obs, m_obs, info=info, deterministic=deterministic)
        entropies.append(float(meta.get("entropy", 0.0)))
        if meta.get("fallback", False):
            fallbacks += 1
        next_p, rew, term, trunc, next_info = env.step(act)
        next_m = next_info["markov_obs"]
        done = term or trunc
        p_obs, m_obs, info = next_p, next_m, next_info
        ep_ret += rew

    mo_rec, front = env.finalize_episode_record(condition_name=condition_name, experiment_family=experiment_family)
    acts_taken = env.action_history
    uniq_acts = len(set(acts_taken))
    act_div = float(uniq_acts / max(len(acts_taken), 1))

    if not policy.is_trainable:
        t_status: Literal["development_in_distribution", "confirmatory_zero_shot_frozen", "static_or_heuristic"] = "static_or_heuristic"
    elif env.target_role == "confirmatory_frozen":
        t_status = "confirmatory_zero_shot_frozen"
    else:
        t_status = "development_in_distribution"

    rec = RLAESeedMetricRecord(
        **mo_rec.model_dump(),
        transfer_status=t_status,
        reward_mode=env.reward_engine.config.mode,
        memory_mode=env.memory_mode,
        rl_return=float(ep_ret),
        policy_entropy=float(np.mean(entropies)) if entropies else 0.0,
        action_diversity=act_div,
        fallback_count=fallbacks,
    )
    return rec, front


def evaluate_rlae_conditions_on_bundles(
    condition_builders: Sequence[Tuple[str, Callable[[], BaseStrategyPolicy], MemoryRLMode, bool, Optional[RLAERewardConfig]]],
    bundles: Sequence[PreparedTargetBundle],
    experiment_family: Literal["algorithm_benchmark", "ablation"],
    tracks: Sequence[SearchTrack] = ("blind_library_screening", "unconstrained_de_novo"),
    seeds: Sequence[int] = tuple(42 + 17 * i for i in range(20)),
    budget_evaluations: int = 180,
    population_size: int = 20,
    max_generations: int = 9,
) -> List[RLAESeedMetricRecord]:
    """Runs all policy conditions cleanly across targets, tracks & paired seeds with pooled reference fronts."""
    all_records: List[RLAESeedMetricRecord] = []

    for bundle in bundles:
        for trk in tracks:
            per_run: List[Tuple[RLAESeedMetricRecord, List[Individual]]] = []
            for cond_name, pol_fn, mem_mode, exact_cache, rew_cfg in condition_builders:
                policy = pol_fn()
                t_c = time.perf_counter()
                env = make_env_from_bundle(
                    bundle,
                    track=trk,
                    memory_mode=mem_mode,
                    enable_exact_cache=exact_cache,
                    reward_config=rew_cfg,
                    budget_evaluations=budget_evaluations,
                    population_size=population_size,
                    max_generations=max_generations,
                    seed=42,
                )
                for s in seeds:
                    rec, front = evaluate_policy_episode(
                        policy=policy,
                        env=env,
                        condition_name=cond_name,
                        experiment_family=experiment_family,
                        seed=s,
                        deterministic=True,
                    )
                    per_run.append((rec, front))
                logger.info(
                    f"  [{bundle.dataset.dataset_id} | {trk}] evaluated {cond_name} ({len(seeds)} seeds) in {time.perf_counter() - t_c:.1f}s"
                )

            # Pooled non-dominated reference front across matched-dimension feasible runs (vectorized O(N*N/256))
            pool_uniq = list({ind.sequence_hash: ind for _, fr in per_run for ind in fr if ind.is_feasible and ind.objectives_vector is not None}.values())
            ref_front: List[Individual] = []
            if pool_uniq:
                pts = np.asarray(
                    [[0.0 if (v != v) else float(v) for v in (ind.objectives_vector or [])] for ind in pool_uniq],
                    dtype=np.float64,
                )
                n_p = len(pool_uniq)
                is_nd = np.ones(n_p, dtype=bool)
                for start in range(0, n_p, 256):
                    end = min(n_p, start + 256)
                    blk = pts[start:end]
                    dom = np.all(pts[:, None, :] >= blk[None, :, :], axis=2) & np.any(pts[:, None, :] > blk[None, :, :], axis=2)
                    is_nd[start:end] = ~np.any(dom, axis=0)
                ref_front = [pool_uniq[i] for i in range(n_p) if is_nd[i]][:100]

            for rec, front in per_run:
                feas_f = [ind for ind in front if ind.is_feasible and ind.objectives_vector is not None]
                all_records.append(
                    rec.model_copy(
                        update={
                            "spacing": float(compute_spacing_metric(feas_f)) if len(feas_f) > 1 else 0.0,
                            "igd_plus": compute_igd_plus(feas_f, ref_front) if ref_front else None,
                            "epsilon_indicator": compute_epsilon_indicator(feas_f, ref_front) if ref_front else None,
                            "generational_distance": compute_generational_distance(feas_f, ref_front) if ref_front else None,
                        }
                    )
                )
    return all_records


def summarize_and_contrast_phase14(
    records: Sequence[RLAESeedMetricRecord],
    reference_condition: str = "hierarchical_sem_rl",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Produces per-(target, track, condition) summary metrics (with seed CV stability) & Holm contrasts."""
    groups: Dict[Tuple[str, str, str], List[RLAESeedMetricRecord]] = {}
    for r in records:
        groups.setdefault((r.dataset_id, r.track, r.condition_name), []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for (did, trk, cond), grp in sorted(groups.items()):
        n = len(grp)
        hvs = np.asarray([g.hypervolume for g in grp], dtype=np.float64)
        hv_mean = float(np.mean(hvs))
        hv_std = float(np.std(hvs, ddof=1)) if n > 1 else 0.0
        hv_ci95 = float(1.96 * hv_std / math.sqrt(n)) if n > 1 else 0.0
        hv_cv = float(hv_std / max(abs(hv_mean), 1e-6))

        igds = [g.igd_plus for g in grp if g.igd_plus is not None]
        epss = [g.epsilon_indicator for g in grp if g.epsilon_indicator is not None]
        m_funcs = [g.measured_function_mean for g in grp if g.measured_function_mean is not None]

        summary_rows.append({
            "dataset_id": did,
            "target_role": grp[0].target_role,
            "track": trk,
            "experiment_family": grp[0].experiment_family,
            "condition_name": cond,
            "transfer_status": grp[0].transfer_status,
            "n_seeds": n,
            "hypervolume_mean": hv_mean,
            "hypervolume_ci95": hv_ci95,
            "hypervolume_cv": hv_cv,
            "hv_per_eval_mean": float(np.mean([g.hypervolume_per_unique_eval for g in grp])),
            "igd_plus_mean": float(np.mean(igds)) if igds else None,
            "epsilon_mean": float(np.mean(epss)) if epss else None,
            "feasible_rate": float(np.mean([g.feasible_candidate_rate for g in grp])),
            "hamming_diversity_mean": float(np.mean([g.hamming_diversity for g in grp])),
            "cluster_count_mean": float(np.mean([g.cluster_count for g in grp])),
            "measured_coverage": float(np.mean([g.measured_coverage for g in grp])),
            "measured_function_mean": float(np.mean(m_funcs)) if m_funcs else None,
            "plausibility_mean": float(np.mean([g.plausibility_mean for g in grp])),
            "rl_return_mean": float(np.mean([g.rl_return for g in grp])),
            "policy_entropy_mean": float(np.mean([g.policy_entropy for g in grp])),
            "action_diversity_mean": float(np.mean([g.action_diversity for g in grp])),
            "fallback_mean": float(np.mean([g.fallback_count for g in grp])),
        })

    contrast_rows: List[Dict[str, Any]] = []
    by_tt: Dict[Tuple[str, str], Dict[str, Dict[int, float]]] = {}
    for r in records:
        by_tt.setdefault((r.dataset_id, r.track), {}).setdefault(r.condition_name, {})[r.seed] = r.hypervolume

    for (did, trk), cond_map in sorted(by_tt.items()):
        ref_seeds = cond_map.get(reference_condition)
        if not ref_seeds:
            continue
        raw_ps: List[float] = []
        pending: List[Dict[str, Any]] = []
        for cmp_name, cmp_seeds in sorted(cond_map.items()):
            if cmp_name == reference_condition:
                continue
            shared = sorted(set(ref_seeds) & set(cmp_seeds))
            if len(shared) < 2:
                continue
            a = np.asarray([ref_seeds[s] for s in shared], dtype=np.float64)
            b = np.asarray([cmp_seeds[s] for s in shared], dtype=np.float64)
            diff = a - b
            std_d = float(np.std(diff, ddof=1))
            dz = float(np.mean(diff) / std_d) if std_d > 1e-12 else 0.0
            if np.allclose(diff, 0.0):
                p_t, p_w = 1.0, 1.0
            else:
                _, p_t = ttest_rel(a, b)
                p_t = 1.0 if math.isnan(float(p_t)) else float(p_t)
                try:
                    _, p_w = wilcoxon(a, b)
                    p_w = float(p_w)
                except Exception:
                    p_w = p_t
            raw_ps.append(p_t)
            pending.append({
                "dataset_id": did,
                "track": trk,
                "reference_condition": reference_condition,
                "comparator_condition": cmp_name,
                "n_paired": len(shared),
                "delta_hv_ref_minus_cmp": float(np.mean(diff)),
                "cohens_dz": dz,
                "paired_p_raw": p_t,
                "wilcoxon_p": p_w,
            })
        if raw_ps:
            holm = apply_holm_bonferroni(raw_ps)
            for row, hp in zip(pending, holm):
                row["paired_p_holm"] = float(hp)
                contrast_rows.append(row)

    return summary_rows, contrast_rows
