# Phase 15 Master Protocol: Structural Intelligence (SI)

**Milestone**: Phase 15 (`15.0–15.9`)  
**Prerequisite Baseline**: Phase 14 RLAE (`2807f6a`, 231 passing tests)  
**Verified Compute Tier**: **Tier 3 (GPU-Accelerated Physics & Ensembles)** — `16` CPU cores, `247.65 GB` free disk, `NVIDIA GeForce RTX 5050 Laptop GPU` (`8.55 GB` VRAM, CUDA + OpenCL), `OpenMM 8.6.1`, `PDBFixer 1.12.0`, `Gemmi 0.7.5`, `BioPython`, `NetworkX`, `SciPy`, `PyTorch`.  
**Status**: Complete (`18/18` Gates Verified — `237` passing tests)

---

## 1. Structural Evidence Hierarchy & Provenance Rules (`15.0.1`)

Every structure record, residue feature, mutation score, interaction edge, and ensemble metric MUST carry an explicit `StructuralEvidenceClass` and full upstream provenance:

| Evidence Class | Description | Permitted Interpretation |
|---|---|---|
| `EXPERIMENTAL_STRUCTURE` | Experimentally solved X-ray crystal or solution NMR structure (e.g., RCSB `1EMA`, `1PGA`, `1BTL`, `1JMQ`, `2LZM`, `1EY0`, `1BNI`) | Experimental structural observation subject to crystal construct, resolution, and binding-state bounds |
| `PREDICTED_STRUCTURE` | Neural structure prediction (e.g., cached AlphaFoldDB v6 `P42212`, `P06654`, `P46937`, `P62593`, `P00644`, `P00648` with per-residue pLDDT) | Model-derived structural hypothesis; pLDDT is confidence, NOT experimental stability or accuracy |
| `TEMPLATE_DERIVED` | Mutant structural hypothesis constructed via `PDBFixer` side-chain reconstruction and/or `OpenMM` `AMBER14/OBC2` relaxation on a WT scaffold | Physics-relaxed / template-conditioned structural hypothesis, never a validated experimental mutant structure |
| `COMPUTED_FEATURE` | Deterministic geometry, SASA, interaction graph, or MD trajectory statistic computed from a structure | Inherits the provenance ceiling of its parent structure; deterministic calculation never upgrades hypothesis to experiment |
| `INFERRED_FEATURE` | Indirect or lower-confidence inference from partial coverage, missing atoms, or cross-model variance | Explicitly flagged with limitations and reduced reliability weight |
| `UNAVAILABLE` | No qualified structure passes QC for the queried target or region | Explicit missingness propagation; NEVER silently replaced with `0.0` as a favorable score |

---

## 2. Structural Sources & Tier-3 Strategy (Frozen Before Benchmarks)

| Target / Family | UniProt | Experimental PDB(s) (`data/raw/pdb/`) | AlphaFoldDB v6 (`data/raw/alphafold/`) | Tier-3 Physics & Ensembles |
|---|---|---|---|---|
| **GFP** (`GFP_AEQVI_Sarkisyan_2016`, dev) | `P42212` | `1EMA.pdb` (X-ray 1.90 Å) | `P42212.pdb` | OpenMM AMBER14/OBC2 WT MD ensemble + all-heavy-atom mutant relaxation |
| **GB1** (`SPG1_STRSG_Olson_2014`, dev) | `P06654` | `1PGA.pdb` (B1 domain X-ray 2.07 Å) | `P06654.pdb` (full 448 aa) | OpenMM AMBER14/OBC2 WT MD ensemble + mutant side-chain minimization |
| **YAP1 WW1** (`YAP1_HUMAN_Araya_2012`, frozen) | `P46937` | `1JMQ.pdb` (20-model solution NMR ensemble) | `P46937.pdb` (full 504 aa) | Multi-model NMR ensemble (`1JMQ`) + OpenMM AMBER14/OBC2 WT MD + cross-model comparison |
| **TEM-1** (`BLAT_ECOLX_Firnberg_2014`) | `P62593` | `1BTL.pdb` (X-ray 1.80 Å) | `P62593.pdb` | OpenMM AMBER14/OBC2 WT MD ensemble + mutant minimization |
| **FireProtDB SNase** (`ddG` / `dTm`) | `P00644` | `1EY0.pdb` (X-ray 1.60 Å) | `P00644.pdb` | WT-context + OpenMM mutant AMBER14 $\Delta E$ & local packing impact |
| **FireProtDB T4 Lysozyme** (`ddG` / `dTm`) | `P00720` | `2LZM.pdb` (X-ray 1.70 Å) | *Absent in AFDB (`None`)* | Tests explicit `AFDB=UNAVAILABLE` fallback to `EXPERIMENTAL_STRUCTURE` (`2LZM`) + OpenMM relaxation |
| **FireProtDB Barnase** (`ddG`) | `P00648` | `1BNI.pdb` (X-ray 2.10 Å) | `P00648.pdb` | WT-context + OpenMM mutant AMBER14 $\Delta E$ & interaction network |

*(Note: Local `facebook/esmfold_v1` weights stalled on HuggingFace download and remote `api.esmatlas.com` returned HTTP 403; therefore predicted structures use AlphaFoldDB v6 + OpenMM 8.6.1 OpenCL `AMBER14/OBC2` Tier-3 physics modeling + RCSB experimental X-ray/NMR ensembles, all verified offline-reproducible.)*

---

## 3. Five Pre-Registered Research Hypotheses (`15.0.2`)

- **H1 (Structure-Aware Variant Prioritization)**: Structural descriptors (`WT-context`, `InteractionGraph`, and `OpenMM AMBER14` relaxed features) add predictive/ranking signal on stability (`FireProtDB ddG/dTm`) and DMS benchmarks relative to biophysical-only or naive geometric baselines, while preserving honest regimes where PLM sequence models dominate.
- **H2 (Local Interaction Intelligence Beyond Residue/Global Features)**: Chemically typed residue interaction network perturbations (H-bonds, salt bridges, hydrophobic/aromatic contacts, betweenness centrality shifts) add orthogonal information beyond single-residue SASA/torsion features.
- **H3 (Conformational & Ensemble Evidence vs. Static Snapshots)**: Multi-model NMR (`1JMQ`) and OpenMM 300 K MD conformational ensembles reduce false positives/overconfidence on conformationally flexible sites compared with single rigid crystal coordinates.
- **H4 (Structure-Conditioned Evolutionary Optimization)**: Integrating structural objectives (`structural_plausibility`, `local_packing_compatibility`, `interaction_preservation`, `ensemble_robustness`) into Phase 13 MOEI + Phase 12 SEM + Phase 14 RLAE improves structural/multi-objective trade-offs across `GFP`/`GB1` dev and frozen `YAP1` under matched `N_eval = 180` budgets (`B0–B8`, 20 paired seeds), explicitly auditing functional trade-offs (`structural proxy optimization` risk).
- **H5 (Structural Uncertainty & Provenance Safety)**: Propagating structural QC coverage, ensemble variability, and cross-model (`Experimental` vs `AFDB`) disagreement prevents overconfident scoring in unmodeled/disordered regions (`P06654` outside B1 domain; `P46937` outside WW1 domain).

---

## 4. Strict Evaluation Controls & Separation Rules (`15.0.3–15.0.4`)

1. **Zero Held-Out Assay Leakage**: Structural QC, OpenMM relaxation, interaction graphs, ensembles, and structural memory NEVER inspect held-out DMS or FireProtDB assay labels.
2. **Evidence Separation**: WT-context scores (`COMPUTED_FEATURE` over fixed WT coordinates), OpenMM AMBER14 relaxed mutant models (`TEMPLATE_DERIVED`), and AlphaFoldDB models (`PREDICTED_STRUCTURE`) carry distinct labels and never masquerade as `EXPERIMENTAL_STRUCTURE`.
3. **Separated Tracks**: `blind_library_screening` (`100%` exact-match assay verification) and `unconstrained_de_novo` (explicit `measured_coverage`, `UNMEASURED` retained) are benchmarked independently at `N_eval = 180` across `20` paired seeds (`42..365`).
4. **Statistical Rigor**: Paired `t`-test + Wilcoxon + Cohen's $d_z$ + Holm-Bonferroni correction across shared paired seeds, preserving all neutral, negative, and structural-proxy-tradeoff results verbatim.

---

## 5. Phase 15 Definition of Done (`18/18` Verified)

- [x] Research protocol and structural hypotheses frozen (`PHASE15_MASTER_PROTOCOL.md`)
- [x] Structural evidence hierarchy and provenance implemented
- [x] Versioned structural registry implemented (`StructureRegistry`)
- [x] Sequence-to-structure mapping validated (`StructureSequenceMapper`)
- [x] Structural quality-control engine implemented (`StructuralQCEngine`)
- [x] Residue-level environment representation validated (`ResidueEnvironmentEngine`)
- [x] Structural interaction graph implemented (`StructuralInteractionGraph` + `InteractionPerturbationEngine`)
- [x] Mutation-aware structural evaluation implemented (`MutationStructuralImpactEngine`)
- [x] WT-context and mutant-model evidence clearly separated (including Tier-3 `OpenMM AMBER14` relaxation)
- [x] Ensemble and conformational analysis implemented (`StructuralEnsembleEngine`: NMR + OpenMM MD + cross-model)
- [x] Structural uncertainty and confidence handling validated
- [x] Structural objectives integrated with MOEI (`TypedMultiObjectiveEvaluator` / `B0–B8`)
- [x] Structural evidence integrated with SEM (`StructuralMemoryBridge`)
- [x] Structural telemetry integrated with RLAE (`EvolutionaryStrategyEnv` structural context)
- [x] Matched-budget structural benchmark completed (`B0–B8`, 20 seeds + FireProtDB/DMS ranking)
- [x] Ablations, cross-target evaluation and negative findings reported
- [x] Clean-checkout reproduction completed
- [x] Full test suite passes and final report committed
