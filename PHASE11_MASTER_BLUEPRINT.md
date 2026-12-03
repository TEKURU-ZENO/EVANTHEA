# Phase 11 Master Blueprint: Unified Multi-Protein Dataset Registry & Standardized Benchmark Engine

> **Baseline Commit**: `ac53fad` (`197` passing tests: `191` unit + `6` integration, `0` warnings)  
> **Status**: Pre-implementation specification (`Phase 12` Semantic Evolutionary Memory remains blocked until Phase 11 passes its Definition of Done)  
> **Scope**: Purely computational benchmark engineering, dataset qualification, standardized splits, multi-target model/search evaluation, and cross-target statistical synthesis. Physical wet-lab synthesis/execution is **not** a dependency.

---

## 1. Strategic Motivation & Grounded Context

Recent verification milestones exposed target- and task-dependent behavior that prevents drawing universal conclusions from any single dataset:
1. **Phase 9.2 (`GFP`, `GB1`, 20 paired seeds)**: `adaptive_closed_loop` led `GFP` blind-library screening (`3.7030` mean, `32.5%` top-5% hit) but trailed `greedy`, `ga`, and `nsga2` on `GB1` (`1.3377` vs. `1.5044–1.5253`). Meanwhile, `TabularBootstrapSurrogate` outperformed `PLMClosedLoopSurrogate` on both targets (`9.2C`).
2. **Phase 10 (`YAP1_HUMAN_Araya_2012`, untouched WW domain)**: On the matched `N = 1,500` blind double-mutant slice, `PLMClosedLoopSurrogate` outperformed all baselines ($\rho = 0.6676$), whereas across all `9,713` blind doubles `AdditiveSingleMutant` ($\rho = 0.6515$) and `TabularBootstrapSurrogate` ($\rho = 0.6476$) remained competitive. Furthermore, epistemic uncertainty–error Spearman correlation on `YAP1` was weak ($\rho_{\text{unc}} \approx 0.14\text{--}0.17$), proving that uncertainty estimates cannot yet be assumed reliable across targets.

Phase 11 therefore builds **one provenance-preserving, contract-driven benchmark engine** so every predictor and search strategy can be compared fairly across heterogeneous protein datasets without collapsing biological endpoints or leaking labels.

### Non-Negotiable Scientific Invariants
1. **No Global Cross-Assay Normalization**: GFP fluorescence, GB1 IgG binding, YAP1 WW-domain peptide binding, TEM-1 $\beta$-lactamase antibiotic resistance, and FireProtDB thermodynamic stability ($\Delta\Delta G$ vs. $\Delta T_m$) are distinct physical quantities. Raw scores stay immutable; derived normalizations carry explicit transformation parameters and provenance.
2. **FireProtDB $\Delta\Delta G$ and $\Delta T_m$ Separation**: Thermodynamic free-energy change ($\Delta\Delta G$ in `kcal/mol`, `ddg_negative_stabilizing`) and melting-temperature shift ($\Delta T_m$ in `°C`, `dtm_positive_stabilizing`) are separate benchmark endpoints. Computationally inferred or uncurated entries (`is_curated`, `derived_type`) must be tagged separately from direct experimental measurements.
3. **Honest `YAP1` Provenance**: `YAP1_HUMAN_Araya_2012` was evaluated in Phase 10 (`ac53fad`). In Phase 11, it transitions to **`FROZEN_BENCHMARK_REFERENCE`** and **must never** be presented again as an untouched external target after Phase 10 inspection.
4. **Separate Search Endpoints**: `blind_library_screening` (selecting from an unlabeled held-out candidate pool with 100% post-hoc coverage) and `unconstrained_de_novo` (open-ended generation audited by exact match, with explicit `UNMEASURED` reporting) must never be merged into one leaderboard.
5. **Coverage & Unsupported Status Reporting**: Every model comparison must report evaluation coverage (`n_valid / n_total`) and explicit `UNSUPPORTED` statuses for incompatible split/dataset protocols—never silently dropping failed predictions or incompatible targets.

---

## 2. Target Registry & Dataset Inventory (`11.0`)

### 2.1 Configuration File Layout
```text
configs/datasets/
├── registry.yaml
├── proteingym/
│   ├── gfp.yaml
│   ├── gb1.yaml
│   ├── yap1.yaml
│   └── tem1.yaml
└── fireprotdb/
    └── curated.yaml
```
*(Existing `configs/data/proteingym.yaml` and `configs/data/fireprotdb.yaml` remain intact for backward compatibility with Phase 2 scripts until migrated or deprecated.)*

### 2.2 Qualified Benchmark Families
| Target / Family | Dataset ID | UniProt | Assay / Property | Units & Direction | Benchmark Role | Validated Source Status |
|---|---|---|---|---|---|---|
| **GFP** | `GFP_AEQVI_Sarkisyan_2016` | `P42212` | Fluorescence intensity | Log-fluorescence (`higher_is_better`) | Combinatorial DMS (`order 1..15`) | `51,714` scanned; `687` WT mismatches excluded → `51,027` valid |
| **GB1** | `SPG1_STRSG_Olson_2014` | `P06654` (Q228) | IgG-Fc binding enrichment | Log-enrichment (`higher_is_better`) | Dense combinatorial DMS (`order 1..2`) | `536,962` valid (`0` mismatches) |
| **YAP1** | `YAP1_HUMAN_Araya_2012` | `P46937` | WW-domain peptide binding | Enrichment ratio (`higher_is_better`) | **Frozen Phase 10 Reference** (`order 1..2`) | `10,075` valid (`0` mismatches) |
| **TEM-1** | `BLAT_ECOLX_Firnberg_2014` | `P62593` | Ampicillin resistance fitness | Relative fitness (`higher_is_better`) | Independent single-mutant DMS (`order 1`) | `4,783` rows |
| **FireProtDB ($\Delta\Delta G$)** | `FireProtDB_ddG_v2` | Multi-protein | Folding free energy change | `kcal/mol` (`ddg_negative_stabilizing`) | Stability benchmark family 1 | `39,177` raw `ddG` rows in `53,445`-row export |
| **FireProtDB ($\Delta T_m$)** | `FireProtDB_dTm_v2` | Multi-protein | Thermal melting shift | `°C` (`dtm_positive_stabilizing`) | Stability benchmark family 2 | `14,289` raw `dTm` rows in `53,445`-row export |

---

## 3. Data Contracts & Pydantic Schemas (`src/evanthea/benchmark/schemas.py`)

All contracts use Pydantic V2 with canonical SHA-256 serialization (`compute_canonical_sha256` from `evanthea.prospective`).

### 3.1 Registry & Metadata Contracts
- **`ScoreSemantics`**:
  - `score_column: str`
  - `property_name: str` (e.g., `"fluorescence"`, `"binding_enrichment"`, `"thermodynamic_stability_ddg"`, `"thermal_stability_dtm"`)
  - `units: str` (`"log_fluorescence"`, `"log_enrichment"`, `"kcal/mol"`, `"celsius"`, `"relative_fitness"`)
  - `direction: Literal["higher_is_better", "lower_is_better"]`
  - `sign_convention: Optional[str]` (e.g., `"ddg_negative_stabilizing"`)
  - `optimization_transform: Literal["identity", "negate"]` *(applied strictly inside optimization objectives; raw experimental values remain untouched)*
- **`DatasetRegistryEntry`**:
  - `dataset_id: str`, `version: str`, `source_family: Literal["proteingym", "fireprotdb"]`
  - `benchmark_role: Literal["established_dms", "combinatorial_dms", "frozen_phase10_reference", "independent_dms", "stability_ddg", "stability_dtm"]`
  - `uniprot_accession: Optional[str]`, `organism: Optional[str]`, `leakage_group: str`
  - `reference_fasta_path: Optional[str]`, `reference_sequence_sha256: Optional[str]`
  - `raw_data_path: str`, `processed_data_path: Optional[str]`, `raw_data_sha256: Optional[str]`
  - `publication: str`, `dataset_url: str`, `license: str`
  - `assay_name: str`, `experimental_conditions: Dict[str, Any]`
  - `column_mapping: Dict[str, str]`, `mutation_notation: str`, `coordinate_mapping: str`
  - `score_semantics: ScoreSemantics`
  - `replicate_policy: Literal["mean_by_canonical_mutation", "median_by_canonical_mutation", "keep_raw_with_group_id"]`
  - `validation_policy: Dict[str, Any]` (e.g., `exclude_wt_mismatches`, `require_curated_only`, `conflict_std_threshold`)
  - `supported_split_protocols: List[SplitProtocolName]`
  - `exclusions: List[str]`
  - `prior_phase_exposure: List[str]` (e.g., `["Phase 10"]` for `YAP1`)

### 3.2 Split Manifest Contract (`BenchmarkSplitManifest`)
```python
class BenchmarkSplitManifest(BaseModel):
    dataset_id: str
    protocol: SplitProtocolName  # "random", "mutation_order", "position_held_out", "replicate_grouped", "family_held_out", "external_frozen_reference"
    research_question: str
    train_order: List[int]
    validation_order: List[int]
    test_order: List[int]
    seed: int
    dataset_sha256: str
    train_ids_sha256: str
    validation_ids_sha256: str
    test_ids_sha256: str
    train_variant_ids: List[str]
    validation_variant_ids: List[str]
    test_variant_ids: List[str]
    leakage_verification: Dict[str, int]  # train_val_hash_overlap=0, train_test_hash_overlap=0, val_test_hash_overlap=0, ...
    created_at: str
    protocol_version: str = "1.0"
```

### 3.3 Model Capability & Evaluation Records
- **`ModelCapabilityDeclaration`**:
  - `model_name: str`, `category: Literal["non_learning", "statistical", "linear", "ensemble", "gradient_boosting", "plm_zero_shot", "surrogate", "hybrid_plm_surrogate"]`
  - `supported_protocols: List[SplitProtocolName]`
  - `requires_single_mutants_in_train: bool`
  - `requires_embeddings_or_plm: bool`
  - `provides_uncertainty: bool`
- **`BenchmarkMetricRecord`**:
  - Identity: `dataset_id`, `assay_property`, `protocol`, `seed`, `model_name`, `model_category`, `status: Literal["COMPLETED", "UNSUPPORTED", "FAILED"]`, `unsupported_reason: Optional[str]`
  - Counts & Coverage: `n_train`, `n_val`, `n_test_total`, `n_valid_predictions`, `coverage`
  - Regression: `mae`, `rmse`, `pearson_r`, `spearman_rho`, `r2`
  - Ranking: `ndcg_at_50`, `ndcg_at_100`, `top5pct_enrichment`, `top10pct_enrichment`, `top5pct_hit_rate`, `top10pct_hit_rate`, `precision_at_20`
  - Uncertainty: `calibration_ece`, `pi_coverage_95`, `pi_width_95`, `uncertainty_error_spearman`, `ood_auroc` *(when `order >= 2` or held-out positions exist vs. in-distribution val)*
  - Computational: `runtime_sec`, `peak_memory_mb`, `forward_passes`, `unique_sequences_evaluated`
  - Derived Scaling Provenance: `target_transform_mode`, `target_transform_params` (fit strictly on train!)

### 3.4 Search Benchmark Record (`SearchBenchmarkRecord`)
- Strictly tagged by `experiment_type: Literal["blind_library_screening", "unconstrained_de_novo"]`:
  - `dataset_id`, `surrogate_name`, `algorithm`, `enable_memory`, `n_seeds`, `budget_evaluations`
  - `measured_coverage` *(always `1.0` for blind library; explicitly reported `[0, 1]` for de novo)*
  - `measured_top1_mean`, `measured_top1_ci95`, `measured_archive_mean`, `measured_archive_ci95`
  - `top5pct_hit_rate`, `beats_best_single_rate`, `hypervolume_mean`, `unique_candidates_per_budget`
  - `paired_p_raw`, `paired_p_holm`, `wilcoxon_p`, `paired_cohens_dz`, `comparison_scope`

---

## 4. FireProtDB Qualification Specification (`11.1`)

Direct inspection of `data/raw/fireprotdb/fireprotdb_results.csv` (`53,445` rows, `35` columns, `228` unique `uniprot_id` accessions) revealed two schema facts that govern qualification:
1. Existing `FireProtDBIngestor.ingest_csv` in `src/evanthea/data/ingestion.py` currently only parses `ddG`, drops `dTm` (`14,289` rows), skips `is_curated`, and reads `"temperature"` whereas the actual CSV column is **`"tm"`** (`25,632` non-null).
2. In the current export, **`is_curated`** is populated on all `53,445` rows (`34,447 True` vs. `18,998 False`), while `type` and `derived_type` are `100%` null (`0` non-null); `39,177` rows carry `ddG` (`20,179` curated / `18,998` uncurated), `14,289` carry `dTm` (all `14,289` curated), `55` rows carry both, and `34` rows carry neither.

Phase 11.1 introduces a dedicated qualification pipeline (`src/evanthea/benchmark/adapters/fireprotdb.py` + `scripts/run_phase11_qualification.py`):
1. **Source Integrity Audit**: Scan all `53,445` rows, record CSV SHA-256, non-null `ddG` (`39,177`) vs. `dTm` (`14,289`), `is_curated` counts (`34,447` vs. `18,998`), and `type`/`derived_type`/`datasets`/`hsw_job_id` provenance (`experimental` curated vs. uncurated/bulk).
2. **UniProt & Reference Sequence Validation**: Group by `uniprot_id`, validate `sequence` consistency across rows for each accession, and reject or log accessions with conflicting/missing sequences.
3. **Mutation Coordinate Reconciliation**: Reconstruct canonical `WT_pos_MUT` from `wild_type`, `position`, `mutation` (or multi-mutant strings), verifying `sequence[position - 1] == wild_type` and flagging mismatches/OOB coordinates to `excluded_records.csv`.
4. **Separate $\Delta\Delta G$ and $\Delta T_m$ Qualification**:
   - **$\Delta\Delta G$ endpoint**: `ddg_negative_stabilizing` (`kcal/mol`, raw value stored verbatim; optimization sign flag documented separately).
   - **$\Delta T_m$ endpoint**: `dtm_positive_stabilizing` (`°C`, positive values indicate thermal stabilization).
   - **Condition & Method Metadata**: Preserve `method`, `method_details`, `technique`, `pH`, `tm`, `pdb_id`, `chain`, `publication_doi`, `is_curated`, `type`, `derived_type`.
5. **Duplicate Aggregation & Conflict Detection**:
   - Aggregate replicates sharing `(uniprot_id, canonical_mutation_key, endpoint)` while retaining raw replicate counts/values in metadata.
   - Flag **conflicting measurements** where replicate signs disagree across stabilizing/destabilizing boundaries (`max > +0.5` and `min < -0.5 kcal/mol` for $\Delta\Delta G$, or `std > 1.5 kcal/mol` / `> 5.0 °C` for $\Delta T_m$) in qualification diagnostics and optional strict curation policy.
6. **Minimum Target Thresholds**: Qualify per-protein targets with sufficient validated unique variants (e.g., $\ge 100$ unique curated variants for supervised benchmarking) into `qualified_targets.csv`.

**Deliverables under `reports/phase11/fireprotdb/`**:
- `source_audit.json`
- `sequence_mapping_audit.json`
- `ddg_qualification.json`
- `dtm_qualification.json`
- `qualified_targets.csv`
- `excluded_records.csv`

---

## 5. Module Responsibilities & Architecture

```text
src/evanthea/benchmark/
├── __init__.py
├── schemas.py          # All Phase 11 Pydantic contracts
├── registry.py         # Loads & validates configs/datasets/**/*.yaml; verifies SHA-256 & exposes get_dataset()
├── dataset.py          # Canonical BenchmarkDataset class (.validate(), .get_split(), .get_metadata(), .get_manifest())
├── protocols.py        # Standardized split protocol generator + SHA-256 BenchmarkSplitManifest emitter
├── model_registry.py   # Unified model wrappers + ModelCapabilityDeclaration + UNSUPPORTED gating
├── evaluation.py       # Regression, ranking, calibration, PI coverage/width, OOD AUROC, compute metrics
├── runner.py           # Executes compatible (dataset, protocol, model, seed) matrix with train-only scaling
├── aggregation.py      # Cross-target aggregation, leave-one-target-out sensitivity, heterogeneity stats
├── reporting.py        # Generates dataset_registry.csv, benchmark_matrix.csv, cross-target & final MD reports
├── external.py         # Existing Phase 10.0 qualification & 8-check leakage auditor (preserved)
├── external_runner.py  # Existing Phase 10.1 YAP1 runner (preserved)
└── adapters/
    ├── __init__.py
    ├── base.py         # BaseDatasetAdapter ABC
    ├── proteingym.py   # Adapter wrapping ProteinGymIngestor + audit_and_index_dms_exhaustive
    └── fireprotdb.py   # Adapter wrapping FireProtDBIngestor + separate ddG/dTm qualification & conflict checks
```

### Reuse Policy (No Duplication)
- `ProteinGymAdapter` wraps `evanthea.data.ingestion.ProteinGymIngestor` and `evanthea.verification.audit_and_index_dms_exhaustive`.
- `FireProtDBAdapter` extends/reuses `evanthea.data.ingestion.FireProtDBIngestor` and `evanthea.data.validation.validate_variant_against_reference`.
- `protocols.py` delegates partitioning to `evanthea.data.splits` (`create_random_split`, `create_position_held_out_split`, `create_mutation_order_split`) and `evanthea.verification` (`_group_replicates_by_variant`), adding `family_held_out` (by `leakage_group`) and `external_frozen_reference` (`YAP1` Phase 10 frozen split) plus SHA-256 manifest hashing.
- `evaluation.py` reuses `evanthea.evaluation.metrics` (`compute_spearman`, `compute_pearson`, `compute_mae`, `compute_rmse`, `compute_r2`, `compute_top_k_enrichment`) and `evanthea.benchmark.external_runner` (`compute_ndcg_at_k`).

---

## 6. Standardized Split Matrix, Model Suite & Search Protocols (`11.3`–`11.6`)

### 6.1 Protocol-Specific Leakage Acceptance Criteria
Each split protocol tests a distinct scientific generalization boundary and therefore enforces **protocol-specific** (never contradictory universal) leakage invariants inside `BenchmarkSplitManifest`:

| Protocol | Prohibited Overlap (Must Equal `0`) | Expected / Permitted Overlap | Scientific Question Tested |
|---|---|---|---|
| `random` | Exact variant ID & exact sequence hash across train/val/test | Shared positions, mutation orders, and protein family | In-distribution interpolation |
| `replicate_grouped` | Replicate group, canonical mutation key, & exact sequence hash across splits | Shared positions and protein family | Replicate-leakage-free interpolation |
| `mutation_order` | Exact sequence hash & order overlap (`train_order <= 1`, `test_order >= 2`) | Shared residue positions between single and multi-mutants | Combinatorial epistatic extrapolation |
| `position_held_out` | Exact sequence hash & residue-position overlap between train and val/test | Shared protein family | Positional / spatial extrapolation |
| `family_held_out` | Exact sequence hash & `leakage_group` / `uniprot_id` / family overlap across splits | None within the same target family | Cross-protein / cross-family generalization |
| `external_frozen_reference` | Exact sequence hash & prior tuning exposure before freeze (`YAP1` Phase 10 frozen split) | Declared Phase 10 provenance | Frozen historical external benchmark |

### 6.2 Valid Protocol Compatibility by Dataset
| Dataset | `random` | `replicate_grouped` | `position_held_out` | `mutation_order` | `family_held_out` | `external_frozen_reference` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** (`order 1..15`) | Yes | Yes | Yes | Yes (`k<=1 -> k>=2`) | Yes | No |
| **GB1** (`order 1..2`) | Yes | Yes | Yes | Yes (`k<=1 -> k>=2`) | Yes | No |
| **YAP1** (`order 1..2`) | Yes | Yes | Yes | Yes (`k<=1 -> k>=2`) | Yes | **Yes (Frozen Phase 10 Reference)** |
| **TEM-1** (`order 1`) | Yes | Yes | Yes | **UNSUPPORTED** (`k_max=1`) | Yes | No |
| **FireProtDB $\Delta\Delta G$** | Yes | Yes | Yes | Conditional (per-protein $k\ge 2$ count) | Yes (by `uniprot_id`/`interpro_families`) | No |
| **FireProtDB $\Delta T_m$** | Yes | Yes | Yes | Conditional (per-protein $k\ge 2$ count) | Yes (by `uniprot_id`/`interpro_families`) | No |

### 6.3 Initial Model Suite (`model_registry.py`)
1. `RandomBaseline` (`non_learning`)
2. `AdditiveSingleMutant` (`statistical` — declares `requires_single_mutants_in_train=True`; emits `UNSUPPORTED` when training fold lacks single-mutant coverage at test positions/orders)
3. `Ridge` (`linear` — `MUTATION_FEATURES` and optional `EMB_DIFF`, `standardize=True`)
4. `RandomForest` (`ensemble` — `n_estimators=50, max_depth=6`)
5. `HistGradientBoosting` (`gradient_boosting`)
6. `ESM2ZeroShot` (`plm_zero_shot` — true masked-marginal / masked-conditional LLR)
7. `TabularBootstrapSurrogate` (`surrogate` — `n_estimators=7`, uncertainty enabled)
8. `PLMClosedLoopSurrogate` (`hybrid_plm_surrogate` — E2E ESM-2 150M LoRA + conditional LLR + bootstrap, uncertainty enabled)

### 6.4 Multi-Target Search & Cross-Target Analysis (`11.5`–`11.6`)
- **Search Suite**: `random`, `greedy`, `ga`, `nsga2` (`enable_memory=False`), `memory_nsga2` (`enable_memory=True`), `ppo`, `adaptive_closed_loop` (`enable_memory=False`), and `adaptive_closed_loop` (`enable_memory=True`), under matched `N_eval = 180` across paired seeds (`10`–`20` seeds per target).
- **Eligible Combinatorial Search Targets**: `GFP`, `GB1`, `YAP1` (`blind_library_screening` and `unconstrained_de_novo` strictly separated). `TEM-1` (single-mutant only) is evaluated in predictor benchmarks (`11.4`) and explicitly marked `UNSUPPORTED` for multi-mutant combinatorial search (`k >= 2`), preventing artificial metric conflation.
- **Cross-Target Analysis (`11.6`)**:
  - Never pools raw scores across targets.
  - Computes per-target paired differences ($\Delta\rho$, $\Delta\text{NDCG}@100$, $\Delta\text{archive\_mean}$), within-target standardized effect sizes (Cohen's $d_z$) with 95% CIs, Holm-Bonferroni FWER corrections, between-target heterogeneity ($I^2$ / range / target-by-algorithm rank concordance), and **leave-one-target-out sensitivity**.
  - Explicitly tests the Phase 10 vs. Phase 9.2 hypothesis: *Does `PLMClosedLoopSurrogate`'s advantage on `YAP1` generalize to `GFP`, `GB1`, and `TEM-1`, or under what sample-size / sequence-length regime does `TabularBootstrapSurrogate` remain stronger?*

---

## 7. Artifact-Retention Policy

As of `ac53fad`, `reports/` totals **43.2 MB** across **190 files** (`reports/phase9_2/` = `26.18 MB`, `reports/phase10/` = `11.49 MB`), driven by per-seed JSON run archives. Starting in Phase 11:
1. **Committed to Git (Compact, Reproducible Source of Truth)**:
   - `configs/datasets/**/*.yaml`
   - `reports/phase11/qualification/` (audit JSONs, `qualified_targets.csv`, `excluded_records.csv`)
   - `reports/phase11/manifests/` (compact `BenchmarkSplitManifest` JSONs and `SHA256` checksums)
   - `reports/phase11/benchmarks/` (`dataset_registry.csv`, `benchmark_matrix.csv`, `search_benchmark_matrix.csv`)
   - `reports/phase11/cross_target/` and `reports/phase11/phase11_final_report.md`
2. **Excluded from Git (`.gitignore`d)**:
   - `reports/phase11/run_archives/` (bulk per-seed frozen/evaluated candidate dumps) — deterministically regenerable from the committed split manifests, frozen configs, and seed schedules.
   - Raw/processed data and cached embeddings remain excluded via existing `.gitignore` (`data/raw/`, `data/processed/`, `*.pt`, `*.h5`).

---

## 8. Commit Sequence, Tests & Acceptance Gates

| Commit | Scope | Primary Deliverables | Required Tests & Acceptance Gate |
|---|---|---|---|
| **11.0** | Dataset registry schema & YAML contracts | `src/evanthea/benchmark/schemas.py`, `registry.py`, `configs/datasets/**/*.yaml` | `test_dataset_schemas.py`, `test_dataset_registry.py`: all 5 benchmark families load, validate SHA-256/metadata, reject invalid sign/direction declarations. |
| **11.1** | Dataset adapters & canonical interface | `src/evanthea/benchmark/dataset.py`, `adapters/{base,proteingym,fireprotdb}.py` | `test_dataset_adapters.py`: preserves raw scores, prevents `ddG`/`dTm` mixing, reconciles FireProtDB `wild_type+position+mutation`, flags conflicts. |
| **11.2** | FireProtDB & multi-target qualification | `scripts/run_phase11_qualification.py`, `reports/phase11/fireprotdb/*`, `reports/phase11/qualification/*` | `test_phase11_registry_pipeline.py`: 100% of included records pass reference sequence validation; `ddG` and `dTm` reports emitted separately. |
| **11.3** | Standardized split engine | `src/evanthea/benchmark/protocols.py` | `test_split_protocols.py`: protocol-specific leakage checks pass (`sequence_hash`, `replicate`, `mutation_order`, `position`, or `family` per protocol); `TEM-1` `mutation_order` returns explicit `UNSUPPORTED`; `YAP1` tagged `FROZEN_BENCHMARK_REFERENCE`. |
| **11.4** | Model registry & capability gating | `src/evanthea/benchmark/model_registry.py` | Unit tests verifying every model declares supported protocols & uncertainty capability, and incompatible pairs emit `UNSUPPORTED` (never dropped silently). |
| **11.5** | Standardized predictor benchmark runner | `src/evanthea/benchmark/{evaluation,runner}.py`, `scripts/run_phase11_benchmarks.py` | `test_benchmark_metrics.py`, `test_phase11_benchmark_pipeline.py`: coverage + PI coverage/width + ECE + OOD AUROC + NDCG + runtime computed cleanly across targets with train-only scaling. |
| **11.6** | Multi-target search benchmark | `scripts/run_phase11_search.py`, search integration in `runner.py` | Matched `N_eval=180` across `GFP`, `GB1`, `YAP1`; `blind_library_screening` and `unconstrained_de_novo` exported to strictly separate tables; `.gitignore` ignores `reports/phase11/run_archives/`. |
| **11.7** | Cross-target statistical analysis | `src/evanthea/benchmark/{aggregation,reporting}.py`, `scripts/analyze_phase11_results.py` | Heterogeneity, leave-one-target-out sensitivity, Holm-corrected within-target paired stats, explicit PLM vs. Tabular transfer test (`YAP1` vs. `GFP`/`GB1`/`TEM-1`). |
| **11.8** | Final verification & clean reproduction | `reports/phase11/phase11_final_report.md`, `README.md` update | Full `pytest tests/` passes with 0 warnings; clean-checkout CLI commands reproduce all Phase 11 tables from frozen manifests. |

---

## 9. Definition of Done (All 14 Gates Required)

- [x] All five benchmark families (`GFP`, `GB1`, `YAP1`, `TEM-1`, `FireProtDB`) have explicit, schema-validated registry metadata.
- [x] `FireProtDB` produces separate $\Delta\Delta G$ and $\Delta T_m$ qualification reports (`source_audit.json`, `sequence_mapping_audit.json`, `ddg_qualification.json`, `dtm_qualification.json`, `qualified_targets.csv`, `excluded_records.csv`).
- [x] Raw scores and biological measurement semantics remain immutable across adapters and runners.
- [x] All adapters pass reference-residue, coordinate, and canonical sequence validation.
- [x] Replicates and duplicate variants are grouped prior to splitting; conflicting stability records are flagged.
- [x] Every split emits a reproducible, SHA-256-verified `BenchmarkSplitManifest`; `YAP1` is locked as `FROZEN_BENCHMARK_REFERENCE` (not misrepresented as untouched).
- [x] Every model declares supported protocols and emits explicit `UNSUPPORTED` records where incompatible.
- [x] Every model metric table reports prediction coverage (`n_valid / n_total`), regression, ranking, uncertainty calibration/PI coverage, and compute cost.
- [x] All search algorithms execute under matched `N_eval` budgets and paired seed schedules.
- [x] `blind_library_screening` and `unconstrained_de_novo` remain strictly separate endpoints and tables.
- [x] Cross-target synthesis quantifies heterogeneity and tests PLM vs. tabular transfer without pooling raw scores across assays.
- [x] Negative results (including weak uncertainty calibration or model/target failures) and unsupported configurations are preserved verbatim.
- [x] All existing and newly added Phase 11 unit/integration tests (`211 passed`) pass without warning suppression.
- [x] Artifact-retention policy keeps heavy per-seed run archives out of Git while enabling full reproduction from committed manifests and scripts.
