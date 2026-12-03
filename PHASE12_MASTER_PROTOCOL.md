# Phase 12 Master Protocol: SEM — Semantic Evolutionary Memory

**Milestone**: Phase 12 (`12.0–12.9`)  
**Prerequisite Baseline**: Phase 11 (`d17a9ea`) + Phase 11.9 artifact hygiene & correlated-task audit  
**Status**: Active Protocol (`Phase 12.0` Frozen Pre-Registration)

---

## 1. Existing Memory Capability Inventory (No Duplication Principle)

Audit of existing components in `src/evanthea/memory/` and `src/evanthea/evolution/`:

| Existing Module / Class | Already Implemented Capability | Phase 12 Integration Strategy |
|---|---|---|
| `PersistentMemoryStore` (`memory/storage.py`) | SQLite WAL store for `variants`, `evaluations`, `lineage_edges`, and `structural_evaluations` | Reuse verbatim as Sequence Memory & DAG persistence backing store; do **not** create a second SQLite DB or variant cache |
| `ExactNumpyVectorIndex` / `FaissVectorIndex` (`memory/vector_index.py`) | Exact Cosine / L2 and optional FAISS similarity indexing | Reuse via `EvolutionaryMemory.vector_index` for sequence-neighborhood clustering when embeddings are attached |
| `EvolutionaryMemory` (`memory/manager.py`) | `lookup_exact`, `register_candidate`, `query_similar`, `get_novelty_score`, `get_global_pareto_archive`, `RedundancyStats` | Wrap inside `SemanticMemoryOrchestrator` as Sequence Memory + redundancy ledger (`M1` baseline) |
| `EvaluationBypasser` / `ArchiveElitismInjector` (`memory/strategies.py`) | Exact-cache evaluation bypassing & global Pareto archive injection | Preserve unchanged for `MemoryAwareNSGA2` / `MemoryAwareGA` |
| `LineageTracker` (`evolution/lineage.py`) | In-memory ancestry DAG (`LineageNode`, `get_trajectory`, `export_graph`) | Extend inside `LineageTrajectoryMemory` with transition deltas, operator outcomes, feasibility failures & stagnation tracking |
| `AdaptiveMemoryProposalOperator` (`orchestrator.py`) | Flat UCB position/substitution statistics during single-run search | Upgrade / augment cleanly via `SemanticMemoryOrchestrator` + `policies/` while preserving M0/M1 backward compatibility |

---

## 2. Core Research Question & Pre-Registered Hypotheses

**Research Question**:  
> *Can a semantic, context-aware evolutionary memory (`SEM`) improve protein variant search quality, exploration efficiency, and diversity beyond exact-sequence caching (`M1`) and memory-free search (`M0`) under strictly matched unique-evaluation budgets?*

- **H1 (Semantic Value Beyond Caching)**: Full semantic memory (`M2`) outperforms both memory-free search (`M0`) and exact-cache-only deduplication (`M1`) in measured archive fitness and top-5% hit rate at fixed `N_eval = 180`.
- **H2 (Biological Context Necessity)**: Relevant retrieval (`M2`) outperforms randomized retrieval (`M3`) and shuffled evidence (`M4`), proving gains arise from structured biological evidence rather than arbitrary perturbation.
- **H3 (Subsystem Contributions)**: Removing Mutation (`M5`), Interaction/Epistasis (`M6`), Lineage (`M7`), Population/Landscape (`M8`), or online memory updates (`M9` static) isolates which subsystems drive search gains—with negative or neutral ablation outcomes preserved verbatim.
- **H4 (Frozen Transfer to YAP1)**: Freezing all SEM weights/hyperparameters after GFP + GB1 development and evaluating on `YAP1_HUMAN_Araya_2012` without using held-out labels tests out-of-target transfer honestly.

---

## 3. Experimental Groups (`M0`–`M9` Controlled Ablation Matrix)

| Group | Configuration Name | Exact Cache | Mutation | Interaction | Lineage | Pop / Landscape | Online Updates | Negative Control | What It Measures |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **M0** | `no_memory` | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | `none` | Pure memory-free baseline (redundant re-evaluations consume budget) |
| **M1** | `exact_cache_only` | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ | `none` | Pure computational deduplication / caching effect |
| **M2** | `full_semantic_memory` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `none` | Full SEM closed-loop effect (primary treatment arm) |
| **M3** | `randomized_retrieval` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `random_retrieval` | Controls for arbitrary non-informative memory guidance |
| **M4** | `shuffled_evidence` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `shuffled_evidence` | Permutes biological labels/backgrounds to test true biological context |
| **M5** | `no_mutation_memory` | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ | `none` | Marginal contribution of contextual substitution evidence |
| **M6** | `no_interaction_memory` | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | `none` | Marginal contribution of epistatic interaction evidence |
| **M7** | `no_lineage_memory` | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | `none` | Marginal contribution of evolutionary trajectory memory |
| **M8** | `no_population_landscape` | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | `none` | Marginal contribution of diversity & landscape exploration memory |
| **M9** | `static_semantic_memory` | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | `none` | Value of online memory updates vs. pre-search train-only memory |

---

## 4. Scientific Fairness & Leakage Rules

1. **Development vs. Confirmatory Split**:
   - **Development targets**: `GFP_AEQVI_Sarkisyan_2016` and `SPG1_STRSG_Olson_2014` (GB1) — reported separately.
   - **Confirmatory frozen target**: `YAP1_HUMAN_Araya_2012` (`FROZEN_BENCHMARK_REFERENCE`). SEM hyperparameters (`configs/memory/semantic.yaml`) are frozen before evaluating YAP1. Held-out multi-mutant YAP1 labels are **never** ingested into semantic memory or online updates.
2. **Evidence Provenance Strictness**:
   - Every memory entry records `evidence_status` $\in \{\text{MEASURED}, \text{PREDICTED}, \text{INFERRED}, \text{UNMEASURED}\}$.
   - Only training single-mutant / WT observations receive `MEASURED` during pre-seeding; search-time surrogate evaluations enter memory strictly tagged `PREDICTED` with model uncertainty; never treat `PREDICTED` or `INFERRED` as experimental truth.
3. **Matched Unique-Evaluation Budgets & Paired Seeds**:
   - `N_eval = 180` unique candidate evaluations (`population_size = 20`, `max_generations = 9`), `20` paired seeds (`seed_k = 42 + 17*k`, `k = 0..19`).
   - Same initial WT + surrogate weights + proposal constraints across M0–M9 per `(target, seed)`.
   - `blind_library_screening` and `unconstrained_de_novo` remain strictly separated with explicit measured coverage reporting.
4. **Separate Timing & Accounting**:
   - Track `retrieval_time_sec`, `model_eval_time_sec`, `total_runtime_sec`, `total_proposals`, `unique_evaluations`, and `cache_hits`.

---

## 5. Phase 12 Definition of Done (All 18 Gates Required)

- [x] Semantic memory extends `src/evanthea/memory/` without duplicating SQLite storage, vector indexing, exact caching, or lineage DAGs.
- [x] All six subsystems (`Sequence`, `Mutation`, `Interaction`, `Lineage`, `Population`, `Landscape`) have explicit schemas & responsibilities.
- [x] Evidence provenance strictly distinguishes `MEASURED`, `PREDICTED`, `INFERRED`, and `UNMEASURED`.
- [x] Contextual mutation memory is sequence-background and target-aware (not a global lookup table).
- [x] Interaction memory distinguishes additive expectations from sign/magnitude epistasis and rejects under-evidenced higher-order inference.
- [x] Lineage memory records ancestry transitions, operators, feasibility, and outcomes.
- [x] Population & landscape memory capture diversity, entropy, stagnation, and exploration history.
- [x] Retrieval is explainable, reproducible, and provenance-aware (traceable to contributing evidence IDs).
- [x] Zero held-out experimental labels enter memory construction or online updates.
- [x] Exact-cache-only (`M1`) and no-memory (`M0`) baselines are retained.
- [x] Randomized (`M3`) and shuffled-evidence (`M4`) controls are implemented.
- [x] Each semantic subsystem has an independent ablation (`M5`–`M9`).
- [x] Search comparisons use matched unique-evaluation budgets (`N_eval = 180`, 20 paired seeds).
- [x] GFP and GB1 development results are reported separately.
- [x] Frozen YAP1 confirmatory evaluation runs without tuning against held-out outcomes.
- [x] Blind-library and unconstrained de novo results remain strictly separated.
- [x] Negative results, weak uncertainty, and retrieval failures are preserved verbatim.
- [x] Full `pytest tests/` suite passes cleanly (`221 passed`) and reproduction scripts work on clean checkout.
