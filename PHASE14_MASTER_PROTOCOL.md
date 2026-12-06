# Phase 14 Master Protocol: Reinforcement Learning & Adaptive Evolution (RLAE)

**Milestone**: Phase 14 (`14.0–14.9`)  
**Prerequisite Baseline**: Phase 13 MOEI (`fa8482e`, 226 passing tests)  
**Status**: Active Pre-Registered Protocol (`14.0` Frozen Before Policy Training & Benchmarks)

---

## 1. Repository Reconciliation (Policy Layer Inside Existing Engine)

Phase 14 does NOT construct an isolated RL sandbox or duplicate Phase 11–13 engines. It installs a strategy-learning policy layer directly inside EVANTHEA's `rl/`, `memory/`, and `optimization/` architecture:

| Existing Module / Asset | Reused Capability | Phase 14 Extension |
|---|---|---|
| `src/evanthea/rl/` (`models.py`, `ppo.py`, `environment.py`) | Existing Phase 6 residue-level `ProteinDesignEnv`, `ActorCriticNetwork`, `PPOOptimizer` (preserved intact) | Add `evolution_env/` generation-level POMDP, `actions.py`, `reward_engine.py`, `policies/` (`PPOStrategyPolicy` Markov/GRU, `A2CStrategyPolicy`, `DQNStrategyPolicy`, `SACStrategyPolicy`, `ContextualBanditPolicy`, `HeuristicAdaptivePolicy`), `memory_rl.py`, `hierarchical.py`, `rlae_runner.py` |
| `src/evanthea/optimization/` (`objectives/`, `constraints/`, `pareto/`, `diversity/`) | `TypedMultiObjectiveEvaluator`, `BiologicalConstraintEngine`, `ParetoArchiveManager`, `DiversityPreservationEngine`, `AdaptiveSelectionController`, `NSGA3`, `SPEA2`, `MOEA/D`, HV/IGD+ indicators | Wrapped directly as environment transition backend (`EvolutionaryStrategyEnv`) so all RL & static baselines execute identical biological evaluators, constraints, and budgets |
| `src/evanthea/memory/` (`manager.py`, `semantic/`, `policies/multi_objective_policy.py`) | `EvolutionaryMemory`, `SemanticMemoryOrchestrator`, `MultiObjectiveTradeoffPolicy` | Supplies scale-invariant, zero-leakage context features & hotspot/trade-off signals (`memory_rl.py`) without accessing held-out experimental labels |

---

## 2. Central Research Question & Hypotheses

**Research Question**:  
> *Can EVANTHEA learn which evolutionary actions to take, when to take them, and under what biological and landscape conditions, outperforming or matching fixed and heuristic evolutionary policies across unseen protein targets?*

- **H1 (Markov vs. POMDP History)**: Because sequence landscapes are partially observable under tight evaluation budgets, a recurrent / observation-window POMDP representation improves strategy adaptation over a single-step Markov summary.
- **H2 (Learned Meta-Control vs. Phase 13 Heuristics & Static Baselines)**: Under matched `N_eval = 180` unique evaluations, strategy-level RL (`PPO-POMDP`, `SAC`, `Hierarchical SEM-RL`) competes cleanly against static evolutionary baselines (`NSGA-II`, `NSGA-III`, `SPEA2`, `MOEA/D`, Phase 13 `MOEI-SEM`) and heuristic adaptive control while preserving all neutral/negative cases where static or greedy heuristics win.
- **H3 (Reward Design & Anti-Hacking)**: Normalized multi-term rewards ($w_1 \Delta HV_t + w_2 \Delta D_t + w_3 \Delta F_t + w_4 \Delta E_t - w_5 C_t$) prevent diversity collapse and constraint violations observed under `hv_only_hackable` rewards or unnormalized raw scales.
- **H4 (Zero-Shot Cross-Target Generalization to Frozen YAP1)**: Policies trained exclusively on development targets (`GFP_AEQVI_Sarkisyan_2016` and `SPG1_STRSG_Olson_2014`, `order <= 1` surrogates only) generalize zero-shot without fine-tuning or held-out leakage to confirmatory `YAP1_HUMAN_Araya_2012`.

---

## 3. MDP / POMDP Problem Formulation (`14.0` Frozen Specification)

1. **Decision Granularity**: Each RL step governs **1 evolutionary generation** (`batch_size = 20` proposed/evaluated candidates per step, `max_generations = 9` after Gen-0 WT/seed population = matched `N_eval = 180` unique evaluations).
2. **State $S_t$ & Observation $O_t$ (`obs_dim = 28` Markov; `W = 3` stacked -> `84` POMDP vector + GRU sequence state)**:
   - Evaluation budget progress & remaining horizon (`3` dims): `eval_frac_used`, `eval_frac_remaining`, `cache_hit_rate`.
   - Pareto frontier state & dynamics (`6` dims): `hv_norm`, `delta_hv`, `best_hv_norm`, `stagnation_norm`, `archive_fill_ratio`, `archive_stability`.
   - Objective distribution (`7` dims): `mean_fn`, `max_fn`, `std_fn`, `delta_mean_fn`, `mean_plausibility`, `mean_stability`, `mean_novelty`.
   - Diversity & convergence velocity (`5` dims): `hamming_div`, `delta_hamming_div`, `position_entropy`, `cluster_ratio`, `diversity_pressure`.
   - Feasibility & uncertainty telemetry (`4` dims): `hard_feasible_rate`, `soft_feasible_rate`, `uncertain_flag_rate`, `mean_uncertainty_z`.
   - Zero-leakage semantic memory context (`3` dims): `hotspot_concentration`, `tradeoff_density`, `sem_confidence` (strictly masked to `0` when memory is disabled).
3. **Typed Evolutionary Action Space**:
   - **Discrete (`12` canonical constraint-safe bundles)** spanning 4 macro-strategies (`explore`, `exploit`, `diversify`, `recover`), selection regimes (`pareto_crowded`, `feasible_fitness`, `diversity_exploratory`, `uniform_random`), mutation intensities (`conservative=1`, `balanced=2`, `aggressive=3`), crossover modes (`off`, `single_point`, `pareto_elites`), SEM trust weights (`0.0, 0.5, 1.0`), and Pareto survivor rules (`pareto_crowded`, `nsga3_niching`, `spea2_strength`, `diversity_guarded`).
   - **Continuous (`Box[-1, 1]^5`)** for `SAC`: `[explore_exploit, mut_intensity, crossover_prob, sem_trust, diversity_weight]` mapped deterministically to typed `EvolutionaryAction`.
   - **Safety Gate**: `ConstraintSafeActionExecutor` enforces `BiologicalConstraintEngine` hard validity, mutation count caps, and unique-evaluation budgets; RL actions NEVER bypass biological constraints or emit raw unvalidated sequences.
4. **Reward Engine ($R_t = w_1 \Delta HV_t + w_2 \Delta D_t + w_3 \Delta F_t + w_4 \Delta E_t - w_5 C_t$)**:
   - $\Delta HV_t$: normalized hypervolume gain; $\Delta D_t$: population Hamming/cluster diversity delta; $\Delta F_t$: feasibility rate delta; $\Delta E_t$: unique evaluation efficiency gain (`HV_gain / unique_evals`); $C_t$: soft/hard/uncertain constraint excess + stagnation repeat penalty.
   - Tested variants: `shaped_normalized` (primary), `raw_unnormalized`, `sparse_terminal`, and `hv_only_hackable` (reward-hacking probe).
5. **Leakage & Fairness Guardrails**:
   - Development training touches ONLY `GFP_AEQVI_Sarkisyan_2016` and `SPG1_STRSG_Olson_2014` (`mutation_order` `WT + singles` training folds).
   - `YAP1_HUMAN_Araya_2012` remains strictly **confirmatory zero-shot transfer** (zero gradient updates, zero threshold tuning, zero held-out access).
   - `ExactMatchExperimentalEvaluator` executes post-hoc only on frozen episode archives; unmeasured variants keep `UNMEASURED` status.
   - `blind_library_screening` and `unconstrained_de_novo` are reported in strictly separated tables.

---

## 4. Phase 14 Definition of Done (`18/18` Verified)

- [x] RL protocol and MDP/POMDP formulation frozen
- [x] Deterministic evolutionary environment implemented
- [x] State representation verified
- [x] Typed evolutionary action space implemented
- [x] Reward architecture tested against reward hacking
- [x] Static policy baselines reproduced
- [x] PPO baseline implemented
- [x] Alternative RL approaches benchmarked
- [x] Semantic memory connected with provenance controls
- [x] Hierarchical controller implemented
- [x] Constraint-safe action execution verified
- [x] Matched unique-evaluation budgets enforced
- [x] Cross-target transfer tested
- [x] Memory and reward ablations completed
- [x] Policy stability and seed sensitivity reported
- [x] Negative and neutral findings preserved
- [x] Clean-checkout reproduction completed
- [x] Full test suite passes and final report is committed
