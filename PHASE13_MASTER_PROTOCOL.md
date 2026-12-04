# Phase 13 Master Protocol: Multi-Objective Evolutionary Intelligence (MOEI)

**Milestone**: Phase 13 (`13.0–13.9`)  
**Prerequisite Baseline**: Phase 11.9 & Phase 12 (`d293d27`, 221 passing tests)  
**Status**: Active Pre-Registered Protocol (`13.0` Frozen Before Benchmarks)

---

## 1. Repository Reconciliation (Zero Duplicate Engine Principle)

Phase 13 extends existing EVANTHEA subsystems cleanly rather than building disconnected replacements:

| Existing Module / Asset | Reused Capability | Phase 13 Extension |
|---|---|---|
| `src/evanthea/evolution/individual.py` & `population.py` | `Individual`, `Population`, `.dominates()`, `.is_feasible` | Preserve verbatim; extend with typed `ObjectiveVectorResult` & feasibility audit |
| `src/evanthea/evolution/objectives.py` | `Objective`, `ObjectiveDirection`, `MultiObjectiveEvaluator` | Wrap in `TypedMultiObjectiveEvaluator` adding provenance, missingness & normalization |
| `src/evanthea/evolution/pareto.py` | `fast_non_dominated_sort`, `calculate_crowding_distance`, `compute_hypervolume`, `compute_spacing_metric` | Reuse directly; add constrained dominance, NSGA-III reference niching, IGD+, $\epsilon$-indicator & GD |
| `src/evanthea/evolution/algorithms/` | `EvolutionaryAlgorithm`, `NSGA2Optimizer`, `SingleObjectiveGA`, `GreedyHillClimber` | Extend with `FeasibilityNSGA2`, `NSGA3Optimizer`, `SPEA2Optimizer`, `MOEADOptimizer`, `WeightedSumBaseline` |
| `src/evanthea/mutation/constraints.py` | `BaseConstraint`, `ProtectedPositionsConstraint`, `MaxMutationCountConstraint`, `ConstraintPipeline` | Extend with `hard` / `soft` / `uncertain` severity levels & sequence-pattern/aggregation rules |
| `src/evanthea/memory/semantic/` & `manager.py` | `EvolutionaryMemory` cache + `SemanticMemoryOrchestrator` | Add `MultiObjectiveTradeoffPolicy` (context-dependent objective trade-offs tagged `MEASURED` vs `PREDICTED`) |

---

## 2. Central Research Question & Pre-Registered Hypotheses

**Research Question**:  
> *Can EVANTHEA evolve protein variants across competing biological objectives while preserving functional feasibility, sequence diversity, and generalization under strictly constrained unique-evaluation budgets?*

- **H1 (Pareto Quality Under Matched Budgets)**: Genuine Pareto optimizers (`NSGA-II`, `NSGA-III`, `SPEA2`, `MOEA/D`, and `EVANTHEA-MOEI-SEM`) achieve higher hypervolume and Pareto diversity than single-objective baselines (`GA`, `Greedy`) and fixed `WeightedSum` scalarization across competing objectives (`function`, `plausibility`, `stability_hydrophobic_balance`, `novelty/parsimony`).
- **H2 (Adaptive Selection & Semantic Trade-Off Memory)**: Integrating `SemanticMemoryOrchestrator` + `MultiObjectiveTradeoffPolicy` + adaptive diversity/selection pressure improves hypervolume per unique evaluation over memory-free NSGA-II and randomized retrieval controls.
- **H3 (Constraint Hardness Without Implausible Archives)**: Enforcing hard sequence validity/protected-site rules plus soft biophysical feasibility prevents high-scoring degenerate variants from dominating the Pareto archive.
- **H4 (Frozen YAP1 Confirmatory Generalization)**: Freezing all Phase 13 configurations after `GFP` and `GB1` development and evaluating on `YAP1_HUMAN_Araya_2012` without leakage or tuning tests out-of-target generalization honestly.

---

## 3. Four Frozen Scientific Decisions

1. **No Conflation of Predicted vs. Measured Objectives**: Surrogate predictions (`predicted_function`, `aggregation_avoidance`, `esm2_log_odds`) always carry explicit `PREDICTED` or `INFERRED` provenance and uncertainty; experimental labels from held-out multi-mutants NEVER enter memory construction or optimization objectives.
2. **Genuine Pareto Optimization vs. Scalarized Baselines**: Fixed `WeightedSum` and single-objective `GA`/`Greedy` are evaluated strictly as comparators alongside true Pareto methods (`NSGA-II`, `NSGA-III`, `SPEA2`, `MOEA/D`, `EVANTHEA-MOEI-SEM`).
3. **Target-Specific Objective Availability**: Unavailable biological measurements (e.g., direct experimental `ddG` / `dTm` on ProteinGym DMS libraries) are declared `UNAVAILABLE`/`UNMEASURED` inside `ObjectiveCompatibilityRegistry`—never fabricated or silently imputed.
4. **Feasible, Valid Pareto Archives**: Sequences failing hard biological constraints never dominate feasible variants inside `ParetoArchiveManager`.

---

## 4. Two Strictly Separated Evaluation Tracks

| Track | Pool | Primary Endpoint | What Is Reported |
|---|---|---|---|
| **Blind-Library Screening** | Held-out measured variant library (`mutation_order` test pool) | Hypervolume ($HV$) & measured functional quality at `N_eval = 180` | `100%` measured primary function + genuine ESM-2 WT masked-marginal plausibility + biophysical aggregation stability + IGD+, $\epsilon$-indicator, spacing |
| **Unconstrained De Novo** | Open sequence space from WT/seed variants (`max_mutations = 3`) | Predicted multi-objective $HV$, feasibility rate, diversity, plausibility & novelty | Explicitly reports measured coverage ($\%$) and labels all unmeasured variants `UNMEASURED` |

---

## 5. Phase 13 Definition of Done (`18/18` Verified)

- [x] Objective ontology and evidence provenance frozen
- [x] Multi-objective fitness engine implemented
- [x] Pareto dominance and sorting independently verified
- [x] NSGA-II and NSGA-III implemented and tested
- [x] SPEA2 and MOEA/D baselines integrated
- [x] Hard and soft biological constraints implemented
- [x] Population diversity and novelty preservation verified
- [x] Semantic memory integrated without duplicate infrastructure
- [x] Matched-budget benchmark matrix completed
- [x] Blind-library and de novo tracks reported separately
- [x] Independent memory and diversity ablations completed
- [x] Cross-target evaluation completed with leakage controls
- [x] Hypervolume and other indicators validated
- [x] Statistical analysis and effect sizes reported
- [x] All negative and neutral findings retained
- [x] Clean-checkout reproduction completed
- [x] Full test suite passes
- [x] Phase 13 final report and architecture documentation committed
