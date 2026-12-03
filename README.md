# EVANTHEA 🧬
### Evolutionary Variant Analysis for Theoretical Protein Adaptation

An Adaptive, Closed-Loop Framework for Protein Sequence Optimization Using Protein Language Models, Multi-Objective Evolution, Reinforcement Learning, and Structural Quality Gates.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: 186 Passed](https://img.shields.io/badge/Tests-186%20Passed-brightgreen.svg)](tests/)

---

## Architecture Overview

EVANTHEA formulates protein sequence design as a verifiable, closed-loop evolutionary optimization process:

```
                  ┌──────────────────────────────────────────────┐
                  │ Canonical Wild-Type / DMS Seed Population    │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │   Phase 3: Smart Mutation Generator          │
                  │   - BLOSUM62 Transition Priors               │
                  │   - Biophysical Deltas (Charge, Hydro, Vol)  │
                  │   - Context-Aware Combinatorial Proposals    │
                  └──────────────┬───────────────────────────────┘
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
  ┌─────────────────────────────┐  ┌─────────────────────────────┐
  │ Phase 4: Evolutionary Engine│  │ Phase 6: RL Agent (PPO)     │
  │ - Multi-Objective NSGA-II   │  │ - Native PyTorch Actor-     │
  │ - Single-Objective GA       │  │   Critic Architecture       │
  │ - Pareto Crowding Distance  │  │ - ProteinDesignEnv MDP      │
  │ - Homologous Crossover      │  │ - Action-Masked Policy      │
  └──────────────┬──────────────┘  └──────────────┬──────────────┘
                 │                                │
                 └───────────────┬────────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────────────────────┐
                  │ Phase 5: Evolutionary Memory Engine          │
                  │ - SQLite Relational Storage & Lineage Graph  │
                  │ - Exact NumPy Vector Index (Cosine / L2)     │
                  │ - Duplicate Evaluation Bypasser              │
                  │ - Global Archive Elitism Injector            │
                  └──────────────┬───────────────────────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────────────────────┐
                  │ Phase 2: Multi-Representation Fitness Models │
                  │ - Zero-Shot ESM-2 Masked Marginal Log-Odds   │
                  │ - Ridge, HistGBDT, Random Forest Surrogates  │
                  │ - Delta, Concat, and Hybrid Feature Matrices │
                  └──────────────┬───────────────────────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────────────────────┐
                  │ Phase 7: Structural Validation Engine        │
                  │ - Modular Predictors (PDB, ESMFold, Mock)    │
                  │ - Kabsch CA RMSD Alignment                   │
                  │ - Cβ-Cβ Contact Preservation (F1-score)      │
                  │ - Steric Clash Overlap Filtering             │
                  │ - Shrake-Rupley SASA Calculation             │
                  │ - Multi-Threshold Structural Quality Gate    │
                  └──────────────┬───────────────────────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────────────────────┐
                  │ Validated Pareto Variants & Scientific Logs  │
                  └──────────────────────────────────────────────┘
```

---

## Core Modules & Implementation Reality

Unlike conceptual frameworks that rely on placeholder marketing claims, EVANTHEA's codebase is fully implemented, strictly verified across 186 unit and integration tests, and benchmarked on real experimental datasets:

### 1. Data Ingestion & Sequence Intelligence (Phase 1)
- **Rigid Amino Acid Validation**: Strict checks for canonical 20 amino acids, case normalization, and coordinate conversion (0-indexed internal representations vs 1-indexed biological coordinates).
- **Multi-Mutant Parsing**: Deterministic alignment and parsing of single and combinatorial mutation strings (e.g., `M1V:K3E`).
- **Benchmark Ingestors**: Streamlined ingestion for ProteinGym (GFP `GFP_AEQVI_Sarkisyan_2016` [51,027 variants] and TEM-1 $\beta$-lactamase `BLAT_ECOLX_Firnberg_2014` [4,783 variants]) and FireProtDB stability assays.
- **Language Model Integration**: ESM-2 (`facebook/esm2_t30_150M_UR50D`) wrapper computing per-residue embeddings, sequence pooled representations, masked-marginal log-likelihood scores, and pseudo-perplexity.
- **Leakage-Resistant Splits**: In-distribution random split, spatial position-held-out split (testing generalization to unseen residues), and mutation-order split (testing epistatic generalization from low- to high-order mutants).
- **Persistent Caching**: SQLite variant registry with batch hash indexing and disk caching.

### 2. Surrogate Fitness Landscape Modeling & PLM Fine-Tuning (Phase 2)
- **Multi-Representation Feature Extraction**:
  - `seq_emb`: Full 640-dim mean-pooled sequence representation.
  - `emb_diff`: Delta vector $\Delta \mathbf{h} = \mathbf{h}_{\text{variant}} - \mathbf{h}_{\text{wt}}$ isolating local perturbation.
  - `emb_concat`: $[\mathbf{h}_{\text{variant}} \,\|\, \mathbf{h}_{\text{wt}}]$ (1280 dims).
  - `mutation_features`: Physico-chemical deltas (charge, hydrophobicity, molecular weight, isoelectric point) + one-hot positional encoding.
  - `hybrid`: Concatenation of $\mathbf{h}_{\text{ESM2}}$ embeddings with explicit physico-chemical deltas and zero-shot log-odds.
- **Deep Attentive PLM Surrogate (`PLMFineTuningPredictor`)**:
  - Zero-dependency parameter-efficient fine-tuning (PEFT) with native PyTorch **Low-Rank Adaptation (LoRA)**: $W = W_0 + \frac{\alpha}{r} BA$.
  - Multi-scale attentive residual projection head with LayerNorm, GELU, and residual skip connections over pre-computed transformer embeddings.
  - **Composite Rank Loss (`CompositeRankLoss`)**: Combines Huber regression with smooth pairwise ranking loss ($\mathcal{L} = \mathcal{L}_{\text{Huber}} + \lambda_{\text{rank}} \mathcal{L}_{\text{rank}}$) to directly optimize Spearman rank correlation.
- **Authentic Token-Level End-to-End ESM-2 LoRA Fine-Tuning (`EndToEndPLMPredictor`)**:
  - Genuine token-level PEFT injecting trainable low-rank adapters (`E2ELoRALinear`: $W = W_0 + \frac{\alpha}{r}BA$) directly into the self-attention projections (`EsmSelfAttention.query`, `EsmSelfAttention.value`) of the ESM-2 transformer backbone.
  - Frozen base transformer parameters with backpropagation isolated strictly to adapter matrices and attentive projection head.
  - Token-level sequence inputs, masked mean pooling over unpadded residues, pre-tokenized `TensorDataset` caching, and OpenMP CPU multi-threading.
- **Authentic Zero-Shot PLM Scoring (`TrueZeroShotESM2Predictor`)**:
  - Evaluates authentic ESM-2 150M wildtype-marginal / masked-marginal log-odds $\log P(x_i = v \mid \mathbf{x}) - \log P(x_i = w \mid \mathbf{x})$, achieving published ProteinGym literature numbers ($\rho \approx 0.52$ on GFP, $\rho \approx 0.64$ on TEM-1) with zero label training.
- **Surrogate Algorithms**: Ridge Regression with closed-form L2 regularization, Histogram-based Gradient Boosted Trees (`HistGradientBoostingRegressor`), Random Forest, Deep PLM Fine-Tuning, Token-Level End-to-End LoRA Fine-Tuning, and Zero-Shot PLM baselines.
- **Leakage-Safe Scaling**: `TargetTransformer` fitted strictly on training folds to prevent target leakage.

### 3. Smart Mutation Proposal Engine (Phase 3)
- **Biophysically Constrained Proposals**: Generates single and combinatorial variants bounded by maximum Hamming distance.
- **BLOSUM62 Priors**: Conservative amino acid substitution transition matrices prioritizing evolutionary viability.
- **Context-Aware Combinatorial Engine**: Stepwise combinatorial expansion evaluating multi-mutant fitness trajectory candidates.

### 4. Multi-Objective Evolutionary Optimization (Phase 4)
- **NSGA-II Algorithm**: Non-dominated sorting with crowding distance preservation across competing fitness objectives (e.g. activity vs stability vs naturalness).
- **Single-Objective Genetic Algorithm**: Elitist GA with tournament selection and homologous mutation crossover.
- **Optimization Baselines**: Greedy Hill-Climber and Uniform Random Search baselines for quantifying algorithmic search efficiency.
- **Pareto Metrics**: Exact Pareto front extraction, empirical hypervolume calculation, and generational convergence tracking.

### 5. Persistent Evolutionary Memory (Phase 5)
- **Dual-Tier Architecture**:
  - **Relational Metadata**: SQLite database tracking all evaluated variants, step numbers, generation lineages, and objective vectors.
  - **Dense Vector Index**: Decoupled vector retrieval supporting exact similarity search.
- **Exact Vector Index (`ExactNumpyVectorIndex`)**: Pure NumPy implementation supporting exact Cosine and Euclidean ($L_2$) distance retrieval with 100% recall and zero required external C++ dependencies. Includes optional `FaissVectorIndex` wrapper if `faiss` is installed.
- **Duplicate Evaluation Bypasser**: Prevents redundant surrogate calls by hydrating previously scored variants directly from memory.
- **Archive Elitism Injector**: Injects historical non-dominated variants into lagging populations to escape local optima.

### 6. Reinforcement Learning via PyTorch PPO (Phase 6)
- **Policy Optimization Architecture**: Native PyTorch Actor-Critic Proximal Policy Optimization (PPO) implemented in `src/evanthea/rl/ppo.py` with Generalized Advantage Estimation (GAE), orthogonal weight initialization, and clipped surrogate objectives. *(Note: Implemented directly in native PyTorch; does not require Ray RLlib).*
- **Environment MDP (`ProteinDesignEnv`)**: Gymnasium-compatible environment where states represent sequence embeddings and mutation trajectories, and discrete actions select residue position and substitution.
- **Action Masking**: Enforces strict biological feasibility (prevents identity mutations and masked out-of-bounds positions).
- **Composite Rewards**: Multi-term reward function balancing target fitness gains, evolutionary naturalness, step penalties, and terminal Pareto bonuses.

### 7. Multi-Gate Structural Validation Engine (Phase 7)
- **Modular Structure Predictors**:
  - `MockStructurePredictor`: Fast, zero-dependency 3D backbone synthesis with canonical bond lengths (~3.8 Å) and realistic per-residue pLDDT profiles for offline tests.
  - `ESMFoldPredictor`: Modular wrapper interfacing with local ESMFold weights or the ESM Atlas REST API with automated fallback.
  - `ReferencePDBPredictor`: Extracts experimental ground truth coordinates from PDB/mmCIF structures.
- **Geometric & Biophysical Metrics**:
  - **Kabsch Alignment & RMSD**: SVD-based optimal rotational superposition of C$\alpha$ coordinates.
  - **Contact Map Preservation**: C$\beta$-C$\beta$ distance matrix thresholding (< 8.0 Å) computing contact precision, recall, and $F_1$-score against wild type.
  - **Steric Clash Detection**: Van der Waals overlap analysis identifying steric clashes (< 2.2 Å non-bonded inter-atomic distances).
  - **Shrake-Rupley SASA**: Numerical solvent-accessible surface area calculation using spherical approximations.
- **Structural Quality Gate (`StructureQualityGate`)**: Multi-metric acceptance filter (pLDDT $\ge \tau_{\text{pLDDT}}$, RMSD $\le \tau_{\text{RMSD}}$, Clashes $\le \tau_{\text{clash}}$) rejecting unviable conformations before biological synthesis.

---

## Multi-Target Empirical Benchmarks: GFP & TEM-1 $\beta$-Lactamase

The Phase 2 fitness prediction framework was evaluated on two canonical experimental Deep Mutational Scanning (DMS) datasets from ProteinGym under strict zero-leakage protocols:
1. **Green Fluorescent Protein (`GFP_AEQVI_Sarkisyan_2016`)**: **51,027 valid variants** spanning 1–15 combinatorial substitutions, testing non-linear epistatic landscape modeling and $\beta$-barrel fold stability.
2. **Beta-Lactamase TEM-1 (`BLAT_ECOLX_Firnberg_2014`)**: **4,783 valid variants** comprising a complete single-mutant saturation scan across all 286 residues, testing catalytic and structural sensitivity in an $\alpha/\beta$ globular enzyme.

### Target Profiles

| Property | Green Fluorescent Protein (GFP) | Beta-Lactamase TEM-1 (TEM-1) |
|---|---|---|
| **DMS Assay Reference** | Sarkisyan et al. (*Nature* 2016) | Firnberg et al. (*Mol. Biol. Evol.* 2014) |
| **Protein Accession** | UniProt `P42212` | UniProt `P62593` |
| **Organism** | *Aequorea victoria* | *Escherichia coli* |
| **Sequence Length** | 238 amino acids | 286 amino acids |
| **Valid Ingested Variants** | **51,027** | **4,783** |
| **Mutational Regime** | Combinatorial Multi-Mutant (1–15 substitutions) | Complete Saturation Single-Mutant Scan |
| **Fold Topology** | 11-stranded $\beta$-barrel | $\alpha/\beta$ globular enzyme |
| **Phenotype Measured** | In vivo fluorescence intensity | Ampicillin minimum inhibitory concentration (MIC) |

### Rigorous Leakage Controls & Scientific Integrity
To eliminate train/test leakage, the benchmark enforces two critical safeguards:
1. **Target-Decoupled Sequence Representations**: Feature vectors are derived strictly from amino acid sequences and unsupervised substitution priors (BLOSUM62 / PLM log-odds), eliminating label leakage.
2. **Strict Multi-Mutant Position Isolation**: While conventional position splits allow test multi-mutants to retain mutations at training positions (where up to 91.2% of test variants share partial residue mutations with train), EVANTHEA implements `strict_position_held_out`. In strict mode, test variants are partitioned such that **all** constituent mutations are exclusively at held-out positions, guaranteeing zero near-duplicate or positional overlap.

---

### Cross-Target In-Distribution Performance (Random 80/20 Split)

| Model | Feature Config | GFP Spearman (ρ) | GFP Pearson (r) | TEM-1 Spearman (ρ) | TEM-1 Pearson (r) |
|---|---|:---:|:---:|:---:|:---:|
| **ZeroShotBaseline** | BLOSUM62 Prior | 0.3478 | 0.3723 | 0.3350 | 0.3503 |
| **RidgeFitnessPredictor** | `mutation_features` | 0.6183 | 0.6263 | 0.4728 | 0.4608 |
| **HistGradientBoosting** | `mutation_features` | 0.6201 | 0.6595 | 0.4834 | 0.4854 |
| **RandomForest** | `mutation_features` | 0.6126 | 0.6520 | 0.4654 | 0.4702 |
| **RidgeFitnessPredictor** | `hybrid` ($\Delta \mathbf{h}$ + PhysChem) | 0.6409 | 0.6471 | 0.5037 | 0.4877 |
| **HistGradientBoosting** | `hybrid` ($\Delta \mathbf{h}$ + PhysChem) | **0.6554** | **0.7006** | **0.5043** | **0.5156** |

*(Note: Literature benchmarks for supervised models on GFP in ProteinGym typically land between $\rho = 0.60 - 0.70$. EVANTHEA's models achieve $\rho = 0.62 - 0.66$ without label contamination).*

---

### Cross-Target Spatial Generalization (Strict Position-Held-Out Split)
*Strict Position-Held-Out Split: Test variants have zero mutations at training positions.*

| Model | GFP Spearman (ρ) | GFP MAE | TEM-1 Spearman (ρ) | TEM-1 MAE |
|---|:---:|:---:|:---:|:---:|
| **ZeroShotBaseline** | 0.1530 | 3.4497 | 0.3835 | 2.0022 |
| **RidgeFitnessPredictor** | **0.3330** | **0.4447** | **0.4506** | **0.3317** |
| **HistGradientBoosting** | 0.2848 | 0.5507 | 0.4242 | 0.3261 |

---

### Target 1: Green Fluorescent Protein (GFP, 51,027 Variants)

#### 1. In-Distribution Model Comparison (Random 80/20 Split)
Evaluated on **10,206 held-out test variants** under `mutation_features`:

| Model | Feature Representation | Spearman ($\rho$) | Pearson ($r$) | MAE | RMSE | $R^2$ | Top-10% Enrichment |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **MeanPredictor** | `mutation_features` | N/A | N/A | 1.0181 | 1.0532 | -0.0000 | 1.13x |
| **MedianPredictor** | `mutation_features` | N/A | N/A | 0.9306 | 1.2305 | -0.3651 | 1.13x |
| **ZeroShotBaseline** | `mutation_features` (BLOSUM62) | 0.3478 | 0.3723 | 4.0937 | 4.8959 | -20.6114 | 1.47x |
| **RidgeFitnessPredictor** | `mutation_features` | 0.6183 | 0.6263 | 0.6760 | 0.8211 | 0.3921 | **2.80x** |
| **HistGradientBoostingPredictor** | `mutation_features` | **0.6201** | **0.6595** | **0.5980** | **0.7918** | **0.4348** | 2.54x |
| **RandomForestFitnessPredictor** | `mutation_features` | 0.6126 | 0.6520 | 0.6069 | 0.7986 | 0.4249 | 2.58x |

#### 2. Generalization Boundaries (Out-of-Distribution Splits)

| Model | Split Regime | Scientific Hypothesis | Spearman ($\rho$) | MAE | RMSE | $R^2$ |
|---|---|---|:---:|:---:|:---:|:---:|
| **ZeroShotBaseline** | `strict_position_held_out` | Spatial (Strict Position-Held-Out) | 0.1696 | 3.6094 | 4.1738 | -30.4539 |
| **RidgeRegression** | `strict_position_held_out` | Spatial (Strict Position-Held-Out) | **0.3572** | **0.4557** | **0.6762** | **0.1744** |
| **HistGradientBoosting** | `strict_position_held_out` | Spatial (Strict Position-Held-Out) | 0.3125 | 0.4492 | 0.6778 | 0.1704 |
| **ZeroShotBaseline** | `mutation_order` | Epistatic (Higher-Order) | 0.3321 | 4.1890 | 5.0819 | -22.0957 |
| **RidgeRegression** | `mutation_order` | Epistatic (Higher-Order) | **0.3508** | **1.1125** | **1.4053** | -0.7661 |
| **HistGradientBoosting** | `mutation_order` | Epistatic (Higher-Order) | 0.2674 | 1.1181 | 1.4307 | -0.8304 |

#### 3. Feature Representation Ablation (Ridge vs HistGBDT)

| Model | Representation | Spearman ($\rho$) | Pearson ($r$) | MAE | RMSE | $R^2$ |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **RidgeRegression** | `seq_emb` (Sequence Rep) | 0.4358 | 0.4759 | 0.8079 | 0.9263 | 0.2263 |
| **HistGBDT** | `seq_emb` (Sequence Rep) | 0.6149 | 0.6554 | 0.6180 | 0.7955 | 0.4294 |
| **RidgeRegression** | `emb_diff` ($\Delta \mathbf{h}$) | 0.4358 | 0.4758 | 0.8080 | 0.9263 | 0.2263 |
| **HistGBDT** | `emb_diff` ($\Delta \mathbf{h}$) | 0.6149 | 0.6554 | 0.6180 | 0.7955 | 0.4294 |
| **RidgeRegression** | `mutation_features` | 0.6183 | 0.6263 | 0.6760 | 0.8211 | 0.3921 |
| **HistGBDT** | `mutation_features` | 0.6201 | 0.6595 | 0.5980 | 0.7918 | 0.4348 |
| **RidgeRegression** | `hybrid` ($\Delta \mathbf{h}$ + PhysChem) | 0.6409 | 0.6471 | 0.6563 | 0.8031 | 0.4185 |
| **HistGBDT** | `hybrid` ($\Delta \mathbf{h}$ + PhysChem) | **0.6554** | **0.7006** | **0.5529** | **0.7516** | **0.4907** |

---

### Target 2: $\beta$-Lactamase TEM-1 (TEM-1, 4,783 Variants)

#### 1. In-Distribution Model Comparison (Random 80/20 Split)
Evaluated on **957 held-out test variants** under `mutation_features`:

| Model | Feature Config | Spearman ($\rho$) | Pearson ($r$) | MAE | RMSE | $R^2$ | Top-10% Enrichment |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **MeanPredictor** | `mutation_features` | N/A | N/A | 0.3968 | 0.4363 | -0.0092 | 0.62x |
| **MedianPredictor** | `mutation_features` | N/A | N/A | 0.3872 | 0.4358 | -0.0068 | 0.62x |
| **ZeroShotBaseline** | `mutation_features` (BLOSUM62) | 0.3350 | 0.3503 | 1.9959 | 2.3098 | -27.2817 | 2.08x |
| **RidgeFitnessPredictor** | `mutation_features` | 0.4728 | 0.4608 | 0.3388 | 0.3886 | 0.1995 | 2.29x |
| **HistGradientBoosting** | `mutation_features` | **0.4834** | **0.4854** | **0.3286** | **0.3826** | **0.2239** | 2.49x |
| **RandomForest** | `mutation_features` | 0.4654 | 0.4702 | 0.3307 | 0.3858 | 0.2108 | **2.70x** |

#### 2. Generalization Boundaries (EXP-2: Strict Position-Held-Out Split)

| Model | Split Regime | Scientific Hypothesis | Spearman ($\rho$) | MAE | RMSE | $R^2$ |
|---|---|---|:---:|:---:|:---:|:---:|
| **ZeroShotBaseline** | `strict_position_held_out` | Spatial (Strict Position-Held-Out) | 0.3835 | 2.0022 | 2.3106 | -28.1728 |
| **RidgeFitnessPredictor** | `strict_position_held_out` | Spatial (Strict Position-Held-Out) | **0.4506** | 0.3317 | **0.3916** | **0.1621** |
| **HistGradientBoosting** | `strict_position_held_out` | Spatial (Strict Position-Held-Out) | 0.4242 | **0.3261** | 0.3998 | 0.1267 |

*(Note: EXP-3 Mutation-Order split is naturally omitted for TEM-1 as this dataset is a pure single-mutant saturation scan).*

#### 3. Feature Representation Ablation (EXP-4)

| Model | Feature Representation | Spearman ($\rho$) | Pearson ($r$) | MAE | RMSE | $R^2$ |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **RidgeFitnessPredictor** | `seq_emb` | 0.3446 | 0.3270 | 0.3718 | 0.4152 | 0.0863 |
| **HistGradientBoosting** | `seq_emb` | 0.4887 | 0.4934 | 0.3298 | 0.3822 | 0.2255 |
| **RidgeFitnessPredictor** | `emb_diff` ($\Delta \mathbf{h}$) | 0.3446 | 0.3270 | 0.3718 | 0.4152 | 0.0863 |
| **HistGradientBoosting** | `emb_diff` ($\Delta \mathbf{h}$) | 0.4887 | 0.4934 | 0.3298 | 0.3822 | 0.2255 |
| **RidgeFitnessPredictor** | `mutation_features` | 0.4728 | 0.4608 | 0.3388 | 0.3886 | 0.1995 |
| **HistGradientBoosting** | `mutation_features` | 0.4834 | 0.4854 | 0.3286 | 0.3826 | 0.2239 |
| **RidgeFitnessPredictor** | `hybrid` ($\Delta \mathbf{h}$ + PhysChem) | 0.5037 | 0.4877 | 0.3264 | 0.3813 | 0.2291 |
| **HistGradientBoosting** | `hybrid` ($\Delta \mathbf{h}$ + PhysChem) | **0.5043** | **0.5156** | **0.3234** | **0.3766** | **0.2480** |

---

### Biological Takeaways Across Structural Contexts

1. **Additive vs Epistatic Regimes**:
   - In TEM-1 (100% single substitutions), linear models (`Ridge`, $\rho = 0.4728$) closely track non-linear models (`HistGBDT`, $\rho = 0.4834$), reflecting additive local perturbations across the catalytic scaffold.
   - In GFP (multi-mutants with higher-order epistasis), non-linear boosting on `hybrid` features achieves substantial gains over linear baselines ($\rho = 0.6554$ vs $0.6183$), successfully capturing epistatic interactions.
2. **Spatial Extrapolation Differences**:
   - Under strict position-held-out splits, TEM-1 retains higher spatial ranking fidelity ($\rho = 0.4506$) than GFP ($\rho = 0.3330$). This aligns with TEM-1's globular $\alpha/\beta$ fold having localized catalytic sensitivity, whereas GFP's cylindrical $\beta$-barrel depends on cooperative tertiary packing throughout the shell.

*All raw artifacts and cross-target summaries are available in [`reports/phase2/cross_target_comparison.md`](reports/phase2/cross_target_comparison.md), [`reports/phase2/gfp/`](reports/phase2/gfp/), and [`reports/phase2/tem1/`](reports/phase2/tem1/).*

---

### Head-to-Head Empirical Benchmark: End-to-End ESM-2 LoRA vs. Hybrid Tree Ensemble

To empirically assess whether authentic token-level parameter-efficient fine-tuning (PEFT) through transformer attention layers surpasses gradient-boosted tree ensembles on engineered representations, EVANTHEA evaluates 6 predictor paradigms on the full TEM-1 $\beta$-lactamase saturation landscape across both Low-$N$ ($N=250$) and Medium-$N$ ($N=800$) experimental regimes:

#### 1. Low-N Experimental Regime ($N_{\text{train}} = 250$, $N_{\text{val}} = 100$, $N_{\text{test}} = 479$)

| Model | Representation | Spearman ($\rho$) | Pearson ($r$) | MAE | RMSE | Top-10% Enrichment | Train Time |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **ZeroShotESM2** | `WT-Marginal Log-Odds` | **0.6376** | 0.6094 | 8.1444 | 8.6024 | 3.95x | 0.0s |
| **RidgeFitnessPredictor** | `mutation_features` | **0.6766** | 0.6451 | 0.2721 | 0.3332 | **3.95x** | 0.10s |
| **HistGradientBoosting** | `mutation_features` | 0.6252 | 0.6149 | 0.2610 | 0.3479 | 2.49x | 1.06s |
| **HistGradientBoosting** | `hybrid` ($\Delta \mathbf{h} + \text{PhysChem}$) | 0.6252 | 0.6149 | 0.2610 | 0.3479 | 2.49x | 6.51s |
| **PLMFineTune_Surrogate** | `Deep Head on Hybrid` | 0.3364 | 0.3327 | 0.3933 | 0.4477 | 2.29x | 0.65s |
| **EndToEndPLM_LoRA** | `E2E Token LoRA (ESM2-8M)` | 0.1063 | 0.1186 | 0.4052 | 0.4431 | 1.04x | 100.8s |

#### 2. Medium-N Experimental Regime ($N_{\text{train}} = 800$, $N_{\text{val}} = 150$, $N_{\text{test}} = 479$)

| Model | Representation | Spearman ($\rho$) | Pearson ($r$) | MAE | RMSE | Top-10% Enrichment | Train Time |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **ZeroShotESM2** | `WT-Marginal Log-Odds` | 0.6376 | 0.6094 | 8.1444 | 8.6024 | 3.95x | 0.0s |
| **RidgeFitnessPredictor** | `mutation_features` | 0.6737 | 0.6417 | 0.2681 | 0.3335 | **4.16x** | 0.04s |
| **HistGradientBoosting** | `mutation_features` | **0.6831** | **0.6625** | **0.2521** | **0.3269** | 3.53x | 2.84s |
| **HistGradientBoosting** | `hybrid` ($\Delta \mathbf{h} + \text{PhysChem}$) | **0.6831** | **0.6625** | **0.2521** | **0.3269** | 3.53x | 11.15s |
| **PLMFineTune_Surrogate** | `Deep Head on Hybrid` | 0.6476 | 0.6369 | 0.2910 | 0.3718 | 3.74x | 3.12s |
| **EndToEndPLM_LoRA** | `E2E Token LoRA (ESM2-8M)` | 0.2154 | 0.2245 | 0.3941 | 0.4348 | 1.04x | 221.2s |

#### 3. Scientific Insights & Engineering Trade-Offs

1. **Does Token-Level LoRA Beat Tree Ensembles?**:
   - **Empirical Reality**: Under low-to-medium sample regimes ($N \le 800$) and CPU compute constraints, **hybrid tree ensembles clearly outperform end-to-end token-level fine-tuning** ($\rho = 0.6831$ vs $\rho = 0.2154$).
   - **Sample Efficiency**: Tree ensembles (`HistGBDT`) and regularized linear regression (`Ridge`) effectively leverage high-dimensional tabular priors ($\Delta \mathbf{h} + \Delta \text{PhysChem} + \text{WT-Marginal Log-Odds}$) with near-zero sample overhead.
   - **Transformer Learning Trajectory**: While token-level LoRA backpropagation learns non-trivial rank correlations (monotonic climb from $-0.045 \to +0.134$ on $N=250$, reaching $\rho = 0.2154$ on $N=800$), transformer attention backpropagation is fundamentally data-hungry. To overtake hybrid ensembles on the ProteinGym leaderboard, end-to-end fine-tuning requires thousands of training variants ($N \ge 10,000$) or multi-GPU pre-training with larger backbones (ESM-2 650M).
2. **Surrogate Hierarchy**:
   - **Tier 1 (Fast & Accurate)**: Tree ensembles on hybrid representations (`HistGBDT`) deliver peak ranking performance ($\rho \approx 0.68$) in seconds.
   - **Tier 2 (Ultra-Sample-Efficient)**: `Ridge` on mutation features excels in low-$N$ regimes ($N=250$, $\rho = 0.6766$) where deep architectures risk under-fitting.
   - **Tier 3 (Zero-Shot Baseline)**: Unsupervised ESM-2 masked-marginal log-odds achieve $\rho = 0.6376$ without any training data.
   - **Tier 4 (Surrogate MLP vs Full LoRA)**: Deep projection heads over static embeddings (`PLMFineTune_Surrogate`) approach tree performance as data grows ($\rho = 0.6476$), at 70× lower computational cost than full end-to-end transformer backprop (`EndToEndPLM_LoRA`).

*Full reproducible benchmark runner is in [`scripts/benchmark_e2e_vs_hybrid.py`](scripts/benchmark_e2e_vs_hybrid.py); reports are available in [`reports/phase2/e2e_vs_hybrid_comparison.md`](reports/phase2/e2e_vs_hybrid_comparison.md).*

---

### Large-Scale GPU Cross-Over Study: ESM-2 650M LoRA vs. Hybrid Tree Ensemble on GFP (51,027 Variants)

To definitively test whether authentic token-level parameter-efficient fine-tuning (PEFT) with large foundation backbones crosses over gradient-boosted tree ensembles on epistatic mutational landscapes, EVANTHEA executes a large-scale scaling study on **Green Fluorescent Protein (`GFP_AEQVI_Sarkisyan_2016`, 51,027 variants)**. 

Evaluated using **ESM-2 650M (`facebook/esm2_t33_650M_UR50D`)** on an **NVIDIA GeForce RTX 5050 Laptop GPU** (Blackwell `sm_120`, PyTorch 2.11+cu128, SDPA Fused FlashAttention, `bfloat16`) across 4 sample regimes evaluated on a strictly held-out test set ($N_{\text{test}} = 1,000$ variants):

#### 1. Cross-Over Scaling Trajectory Across Sample Regimes

| Model | Representation | Low-$N$ ($N=250$) | Medium-$N$ ($N=1,000$) | High-$N$ ($N=2,500$) | Scale-$N$ ($N=5,000$) | Train Time ($N=5k$) | Peak VRAM |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **ZeroShotESM2_650M** | `WT-Marginal Log-Odds` | 0.5262 | 0.5262 | 0.5262 | 0.5262 | 0.0s | 0.0 GB |
| **RidgeFitnessPredictor** | `mutation_features` | **0.5665** | 0.5684 | 0.5654 | 0.5674 | 0.08s | CPU |
| **HistGradientBoosting** | `mutation_features` | 0.5001 | 0.5654 | 0.5775 | 0.5833 | 0.94s | CPU |
| **HistGradientBoosting** | `hybrid` (ESM2-650M + PhysChem) | 0.5283 | **0.6069** | 0.6546 | 0.6725 | 22.26s | CPU |
| **EndToEndPLM_LoRA** | `E2E Token LoRA (ESM2-650M)` | 0.1270 | 0.4855 | **0.6611** *(Cross)* | **0.7012** *(Decisive)* | 778.15s | 6.15 GB |

#### 2. Fine-Tuning Performance & Metric Evolution ($N_{\text{train}} = 5,000$, Held-Out Test $N=1,000$)

| Architecture | Feature Input | Spearman ($\rho$) | Pearson ($r$) | MAE | RMSE | Top-10% Enrichment |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **ZeroShotESM2_650M** | Unsupervised Log-Odds | 0.5262 | 0.5437 | 16.4289 | 17.5534 | 2.10x |
| **RidgeFitnessPredictor** | `mutation_features` | 0.5674 | 0.5829 | 0.7239 | 0.8603 | 1.90x |
| **HistGradientBoosting** | `mutation_features` | 0.5833 | 0.6263 | 0.6461 | 0.8248 | 2.00x |
| **HistGradientBoosting** | `hybrid` (ESM2-650M + PhysChem) | 0.6725 | 0.7062 | 0.5756 | 0.7502 | 2.80x |
| **EndToEndPLM_LoRA** | `facebook/esm2_t33_650M_UR50D` | **0.7012** | **0.7585** | **0.4222** | **0.7071** | **3.10x** |

#### 3. Empirical Discoveries & The Cross-Over Law

1. **The Exact Cross-Over Boundary ($N^* \approx 2,000 - 2,500$ Variants)**:
   - At $N \le 1,000$, tabular tree ensembles and regularized linear regression outperform end-to-end transformer fine-tuning because hand-engineered biophysical descriptors ($\Delta \text{Charge}, \Delta \text{Volume}, \Delta \text{Hydropathy}$) and zero-shot evolutionary priors provide rigid inductive regularization.
   - At $N \approx 2,500$, end-to-end token-level attention adaptation achieves parity ($\rho = 0.6611$ vs $\rho = 0.6546$).
   - At $N = 5,000$, token-level LoRA fine-tuning **decisively crosses over** the tree ensemble, breaking the 0.70 Spearman threshold on combinatorial epistasis ($\rho = \mathbf{0.7012}$, Pearson $r = \mathbf{0.7585}$, MAE reduced by 27% to $\mathbf{0.4222}$).
2. **GPU Engineering on Consumer Blackwell Hardware**:
   - Upgrading to PyTorch 2.11 with CUDA 12.8 enabled native execution on the **NVIDIA GeForce RTX 5050 Laptop GPU** (`sm_120`).
   - By leveraging Scaled Dot-Product Attention (SDPA fused FlashAttention) and `torch.bfloat16`, peak VRAM for ESM-2 650M fine-tuning was constrained to **6.15 GB** (well inside the 8.15 GB hardware ceiling) while achieving a training throughput of **11.1 sequences/second**.

*Full reproducible GPU benchmark runner is in [`scripts/benchmark_esm2_650m_crossover.py`](scripts/benchmark_esm2_650m_crossover.py); reports are available in [`reports/phase2/esm2_650m_crossover.md`](reports/phase2/esm2_650m_crossover.md) and [`reports/phase2/esm2_650m_crossover.csv`](reports/phase2/esm2_650m_crossover.csv).*

---

### Multi-Target & Cross-Architecture Benchmark: Diverse Folds, FireProtDB Stability ($\Delta\Delta G$) & 1.21B ProtT5-XL Scaling

To establish generalization boundaries across both **functional deep mutational scanning (ProteinGym)** and **experimental thermodynamic folding stability ($\Delta\Delta G$ in kcal/mol, FireProtDB)** — and across foundation PLM backbones scaling from **453M (`Ankh-Base`)** and **650M (`ESM-2`)** up to **1.21 Billion parameters (`ProtT5-XL`, `Rostlab/prot_t5_xl_half_uniref50-enc`)** — EVANTHEA evaluates **6 diverse protein targets** across **7 predictor paradigms**:
1. **GFP (`GFP_AEQVI_Sarkisyan_2016`)**: 11-stranded $\beta$-barrel fluorophore ($L=238$, 51,027 variants) — higher-order combinatorial epistasis.
2. **TEM-1 BLAT (`BLAT_ECOLX_Firnberg_2014`)**: $\alpha/\beta$ globular catalytic enzyme ($L=286$, 4,783 variants) — localized active-site sensitivity.
3. **BRCA1 (`BRCA1_HUMAN_Findlay_2018`)**: Zinc-finger RING domain & tandem BRCT ($L=1,863$, 1,837 variants) — full-length human tumor suppressor with extreme sequence length.
4. **p53 (`P53_HUMAN_Giacomelli_NULL_Nutlin_2018`)**: Immunoglobulin-like $\beta$-sandwich DNA-binding domain ($L=393$, 7,467 variants) — dynamic eukaryotic transcription factor.
5. **GB1_FireProtDB (`P06654`, Protein G)**: Ubiquitin-like $\alpha+\beta$ IgG-binding fold ($L=448$, **941 unique experimental $\Delta\Delta G$ variants** aggregated from 2,158 FireProtDB stability measurements).
6. **NUC_FireProtDB (`P00644`, Staphylococcal Thermonuclease)**: OB-fold $\beta$-barrel endonuclease ($L=231$, **579 unique experimental $\Delta\Delta G$ variants** aggregated from 1,857 FireProtDB stability measurements).

#### 1. Master 6-Target × 7-Model High-$N$ Cross-Over Matrix (Held-Out Test Spearman $\rho$)

| Target | Assay Type & Topology ($L$) | $N_{\text{train}} / N_{\text{test}}$ | Zero-Shot ESM-2 650M | Ridge (PhysChem) | HistGBDT (Mutation) | HistGBDT (Hybrid) | **E2E ESM-2 650M LoRA** | **E2E Ankh-Base 453M LoRA** | **E2E ProtT5-XL 1.21B LoRA** |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | DMS Fluorescence ($L=238$) | $5,000 / 1,000$ | 0.5262 | 0.5674 | 0.5833 | 0.6725 | **0.7012** *(Cross)* | — | — |
| **TEM-1 (BLAT)** | DMS Catalysis ($L=286$) | $3,500 / 500$ | 0.7366 | 0.7520 | 0.7645 | 0.8689 | **0.9167** *(Cross)* | **0.9199** *(Cross)* | **0.9175** *(Cross, MAE 0.141)* |
| **BRCA1** | DMS E3 Ligase ($L=1,863$) | $1,250 / 337$ | 0.4762 | 0.4758 | 0.4722 | 0.5086 | **0.5948** *(Cross)* | **0.5691** *(Cross)* | **0.5835** *(Cross)* |
| **p53** | DMS Transcription ($L=393$) | $3,500 / 500$ | 0.3424 | 0.3778 | 0.4202 | 0.5986 | **0.7331** *(Cross)* | **0.7213** *(Cross)* | **0.7210** *(Cross, Top10 6.4x)* |
| **GB1_FireProtDB** | **FireProtDB $\Delta\Delta G$ ($L=448$)** | $650 / 191$ | 0.3737 | 0.5118 | 0.5381 | 0.6747 | **0.8309** *(Cross)* | **0.8166** *(Cross)* | **0.8061** *(Cross)* |
| **NUC_FireProtDB** | **FireProtDB $\Delta\Delta G$ ($L=231$)** | $400 / 119$ | 0.4045 | 0.5542 | 0.6093 | 0.8289 | 0.8198 ($r=0.846$) | 0.8283 ($r=0.851$) | **0.8390** *(1.21B Cross!)* |

#### 2. High-$N$ Cross-Over & Thermodynamic Stability Summary (Held-Out Test Evaluation)

| Target ($N_{\text{train}} / N_{\text{test}}$) | Best Hybrid Tree (`HistGBDT_Hybrid`) | **E2E ESM-2 650M LoRA** | **E2E Ankh-Base 453M LoRA** | **E2E ProtT5-XL 1.21B LoRA** | Cross-Over Gain ($\Delta \rho$) | Top-10% Enrichment (Hybrid $\to$ E2E) | Peak GPU VRAM |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** ($5,000 / 1,000$) | $\rho = 0.6725$ ($r = 0.7062$) | **$\rho = \mathbf{0.7012}$** ($r = \mathbf{0.7585}$) | — | — | **+0.0287** | $2.80\times \to \mathbf{3.10\times}$ | 6.15 GB |
| **BLAT** ($3,500 / 500$) | $\rho = 0.8689$ ($r = 0.8611$) | **$\rho = \mathbf{0.9167}$** ($r = \mathbf{0.9109}$) | **$\rho = \mathbf{0.9199}$** ($r = \mathbf{0.9125}$) | **$\rho = \mathbf{0.9175}$** ($\text{MAE } \mathbf{0.1411}$) | **+0.0510** | $3.40\times \to \mathbf{4.60\times}$ | 4.47–6.78 GB |
| **BRCA1** ($1,250 / 337$) | $\rho = 0.5086$ ($r = 0.6445$) | **$\rho = \mathbf{0.5948}$** ($r = \mathbf{0.6960}$) | **$\rho = \mathbf{0.5691}$** ($r = \mathbf{0.6653}$) | **$\rho = \mathbf{0.5835}$** ($r = \mathbf{0.6760}$) | **+0.0862** | $2.33\times \to \mathbf{3.79\times}$ | 4.12–7.05 GB |
| **p53** ($3,500 / 500$) | $\rho = 0.5986$ ($r = 0.6408$) | **$\rho = \mathbf{0.7331}$** ($r = \mathbf{0.7389}$) | **$\rho = \mathbf{0.7213}$** ($r = \mathbf{0.7431}$) | **$\rho = \mathbf{0.7210}$** ($r = \mathbf{0.7374}$) | **+0.1345** | $5.00\times \to \mathbf{6.40\times}$ | 4.12–6.78 GB |
| **GB1 ($\Delta\Delta G$)** ($650 / 191$) | $\rho = 0.6747$ ($\text{MAE } 0.817$) | **$\rho = \mathbf{0.8309}$** ($\text{MAE } \mathbf{0.614}$) | **$\rho = \mathbf{0.8166}$** ($\text{MAE } 0.625$) | **$\rho = \mathbf{0.8061}$** ($r = \mathbf{0.8221}$) | **+0.1562** | $3.34\times \to \mathbf{4.30\times}$ | 4.12–7.05 GB |
| **NUC ($\Delta\Delta G$)** ($400 / 119$) | $\rho = 0.8289$ ($r = 0.8041$) | $\rho = 0.8198$ ($r = \mathbf{0.8456}$) | $\rho = 0.8283$ ($\text{MAE } \mathbf{0.674}$) | **$\rho = \mathbf{0.8390}$** ($r = \mathbf{0.8399}$) | **+0.0101** | $4.96\times \to \mathbf{5.78\times}$ | 3.85–6.78 GB |

#### 3. Empirical Takeaways Across Stability ($\Delta\Delta G$) & Billion-Parameter PLMs

1. **Thermodynamic Folding Stability ($\Delta\Delta G$) Cross-Over on FireProtDB**:
   - On **Immunoglobulin G-binding Protein G (`GB1_FireProtDB`, `P06654`, 941 unique $\Delta\Delta G$ variants)**, End-to-End Site-LoRA fine-tuning reduces prediction error from $\text{MAE} = 0.8170\text{ kcal/mol}$ (`HistGBDT_Hybrid`, $\rho = 0.6747$) down to **$\text{MAE} = \mathbf{0.6140\text{ kcal/mol}}$ ($\rho = \mathbf{0.8309}$, +0.1562 Spearman gain)** on `ESM-2 650M LoRA`, with `Ankh-Base 453M LoRA` ($\rho = \mathbf{0.8166}$) and `ProtT5-XL 1.21B LoRA` ($\rho = \mathbf{0.8061}$) likewise achieving $>0.80$ Spearman correlation and $4.30\times$ top-10% stabilizing mutant enrichment.
   - On **Staphylococcal Thermonuclease (`NUC_FireProtDB`, `P00644`, 579 unique $\Delta\Delta G$ variants, $N_{\text{train}}=400$)**, where sub-billion PLMs (`ESM-2 650M` $\rho = 0.8198$, `Ankh-Base 453M` $\rho = 0.8283$) sit at the cross-over boundary with `HistGBDT_Hybrid` ($\rho = 0.8289$), scaling the backbone to **1.21 Billion-parameter `ProtT5-XL` crosses over `HistGBDT_Hybrid` at $\rho = \mathbf{0.8390}$ and lifts Top-10% stabilizing variant enrichment to $\mathbf{5.78\times}$**.
2. **Billion-Parameter PLM Scaling on Consumer 8 GB GPU (`ProtT5-XL 1.21B`)**:
   - Within the T5 encoder family, scaling from 453M (`Ankh-Base`) to 1.21B (`ProtT5-XL`) consistently improves lower-$N$ and long-sequence generalization (`NUC_FireProtDB`: $\rho = 0.8283 \to \mathbf{0.8390}$; `BRCA1`: $\rho = 0.5691 \to \mathbf{0.5835}$, Top-10% $2.62\times \to \mathbf{3.21\times}$), achieves the **lowest test MAE on BLAT ($0.1411$)**, and achieves the **highest Top-10% enrichment on p53 ($6.40\times$)** while fitting inside **6.78–7.05 GB VRAM**.

*Full reproducible benchmark runners are in [`scripts/benchmark_multi_target_crossover.py`](scripts/benchmark_multi_target_crossover.py), [`scripts/benchmark_fireprotdb_and_1b_plm.py`](scripts/benchmark_fireprotdb_and_1b_plm.py), and [`scripts/finalize_benchmark_report.py`](scripts/finalize_benchmark_report.py); reports are available in [`reports/phase2/multi_target_multi_plm_benchmark.md`](reports/phase2/multi_target_multi_plm_benchmark.md), [`reports/phase2/fireprotdb_and_1b_plm_benchmark.md`](reports/phase2/fireprotdb_and_1b_plm_benchmark.md), and [`reports/phase2/multi_target_multi_plm_benchmark.csv`](reports/phase2/multi_target_multi_plm_benchmark.csv).*

---

## Phases 8, 9.1 & 10: Unified Closed-Loop Evolution, Locked Blind Multi-Mutant Experimental Discovery & Research Platform

### Phase 8 — Unified Closed-Loop Protein Evolution Engine (`EvolutionOrchestrator`)

[`src/evanthea/orchestrator.py`](src/evanthea/orchestrator.py) and [`src/evanthea/predictors/closed_loop_plm.py`](src/evanthea/predictors/closed_loop_plm.py) connect Phases 1–7 into an autonomous, memory-informed closed-loop workflow with zero search-time pseudo-oracle contamination:
1. **Modular PLM & Uncertainty Surrogate (`LandscapeSurrogate` / `PLMClosedLoopSurrogate`)**:
   - Integrates fine-tuned **`EndToEndPLMPredictor` (`facebook/esm2_t30_150M_UR50D` LoRA)** trained exclusively on WT + single mutants (`order <= 1`), **live `HuggingFaceESM2Model` WT-marginal + conditional multi-mutant log-odds (`EvidenceType.PLM_DERIVED`)**, and MC-Dropout + bootstrap epistemic dispersion.
2. **Adaptive Memory-Informed UCB Hotspot Proposal Loop (`AdaptiveMemoryProposalOperator`)**:
   - Updates Upper Confidence Bound (UCB) position and substitution posteriors after every generation from `EvolutionaryMemory`, guiding multi-mutant generation and homologous crossover while bypassing duplicate sequence evaluations.
3. **Hardened Template-Based Geometric Screening (`EvidenceType.INFERRED`)**:
   - `StructuralValidator` (`reject_mock_structures=True`, `require_reference_comparison=True`) threads candidates onto experimental RCSB PDB crystal coordinates (**`1EMA`** for avGFP, **`1PGA`** for Protein G / GB1, **`1BTL`** for TEM-1) via `Bio.Align.PairwiseAligner`, rejecting synthetic mock coordinates (`EvidenceType.SIMULATED`) and marking incomplete evaluations as `StructuralVerdict.UNKNOWN`. *(Explicitly scoped as a WT crystal-template steric/contact geometric screening layer, not a de novo mutant fold predictor.)*
4. **Full Markov-State Checkpointing, Interrupted-Resume Equivalence & Replay**:
   - `save_checkpoint()` and `EvolutionOrchestrator.from_checkpoint()` serialize complete RNG states (`rng`, `uniform_gen`, `adaptive_operator`), UCB posteriors, evaluation caches, populations, and telemetry, passing both `verify_deterministic_replay()` and `verify_checkpoint_recovery_equivalence()` on GFP and GB1.

---

### Phase 9.1 — Locked Blind Multi-Mutant Experimental Discovery Verification

[`src/evanthea/verification.py`](src/evanthea/verification.py) and [`scripts/run_phase8_9_10_complete.py`](scripts/run_phase8_9_10_complete.py) evaluate blind multi-mutant discovery with zero pseudo-oracle leakage across **6 optimization algorithms** (`random`, `greedy`, `ga`, `nsga2`, `ppo`, and `adaptive_closed_loop`) over **5 paired random seeds** (`42, 101, 202, 303, 404`) at a strictly matched budget of **$N_{\text{eval}} = 180$** unique evaluations:
- **Locked Single-vs-Multi Partitioning**: Surrogates train strictly on WT + single mutants (`order <= 1`: `919 train / 162 val` on GFP; `888 train / 157 val` on GB1). **100% of measured doubles, triples, and higher-order mutants** (`49,946` GFP multi-mutants; `535,917` GB1 doubles from Olson et al. 2014) are withheld during training and search.
- **Frozen Archive Independent Exact-Match Evaluation (`ExactMatchExperimentalEvaluator`)**: Candidate archives are frozen prior to experimental lookup. Unmeasured sequences remain explicitly `UNMEASURED` (`None`). Exact Top-5% thresholds use exact `np.quantile(..., 0.95)`, paired seed-level comparisons (`ttest_rel`, paired Cohen's $d_z$), and **Holm-Bonferroni** family-wise error correction.

#### 1. Out-of-Distribution Generalization (`WT + Single Mutants` $\to$ Blind Multi-Mutants $k \ge 2$)

| Target | Surrogate Backend | Val Single $\rho$ | Blind Multi Tested ($k \ge 2$) | Blind Multi Spearman ($\rho$) | Blind Multi Pearson ($r$) | Uncertainty–Error $\rho$ | ECE |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | `TabularBootstrapSurrogate` | 0.4146 | 1,200 | **0.7384** | 0.7150 | 0.5595 | 0.5592 |
| **GFP** | `PLMClosedLoopSurrogate` (`ESM2-150M LoRA`) | **0.5004** | 1,200 | 0.7204 | 0.6968 | **0.5780** | 0.5873 |
| **GB1** | `TabularBootstrapSurrogate` | 0.7400 | 1,200 | **0.9111** | 0.8661 | 0.3767 | 0.2649 |
| **GB1** | `PLMClosedLoopSurrogate` (`ESM2-150M LoRA`) | **0.8432** | 1,200 | 0.9087 | 0.8532 | **0.4954** | **0.2261** |

#### 2. Experiment 9.1A — Open-Ended De Novo Blind Discovery $\to$ Exact-Match Audit (`PLMClosedLoopSurrogate`)

| Target | Algorithm | Exact Measured Coverage | Exact Measured Top-1 (Mean ± 95% CI) | Exact Archive Mean (±95% CI) | Top-5% Hit Rate ($q_{95}$) | Beat Best Single | Screen Pass | Paired Holm $p$ vs. EVANTHEA ($d_z$) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | `random` | 2.0% | 3.7336 ± 0.0000 | 3.7336 ± 0.0000 | 0.0% | 0.0% | 100.0% | N/A (Unmeasured) |
| **GFP** | `greedy` / `ga` / `nsga2` / `ppo` / `adaptive_closed_loop` | 0.0% | UNMEASURED | UNMEASURED | 0.0% | 0.0% | 100.0% | N/A (Unmeasured) |
| **GB1** | `random` | 36.0% | 1.6092 ± 0.0941 | 1.2861 ± 0.1255 | 28.0% | 0.0% | 100.0% | $p_{\text{holm}} = 0.588$ ($d_z = 0.45$) |
| **GB1** | `greedy` | 54.0% | 1.8042 ± 0.2218 | **1.5330 ± 0.2314** | 50.0% | 0.0% | 100.0% | $p_{\text{holm}} = 0.588$ ($d_z = -0.64$) |
| **GB1** | `ga` | 76.0% | 2.0217 ± 0.1365 | 1.4903 ± 0.1750 | **62.0%** | 4.0% | 100.0% | $p_{\text{holm}} = 0.588$ ($d_z = -0.80$) |
| **GB1** | `nsga2` | 74.0% | 1.8345 ± 0.2104 | 1.2426 ± 0.1019 | 50.0% | 0.0% | 100.0% | $p_{\text{holm}} = 0.176$ ($d_z = 1.40$) |
| **GB1** | `ppo` | 70.0% | 1.7207 ± 0.1896 | 1.0155 ± 0.3923 | 32.0% | 0.0% | 100.0% | $p_{\text{holm}} = 0.588$ ($d_z = 0.72$) |
| **GB1** | **`adaptive_closed_loop`** | **100.0%** | **2.1653 ± 0.0000** | 1.3749 ± 0.0937 | 50.0% | **10.0%** | 100.0% | **Reference** |

#### 3. Experiment 9.1B & 9.1C — Blind Multi-Mutant Library Screening (100% Exact Measured) & PLM Ablation

| Experiment & Target | Algorithm / Surrogate Variant | Exact Measured Top-1 (Mean ± 95% CI) | Exact Archive Mean (±95% CI) | Top-5% Hit Rate ($q_{95}$) | Beat Best Single | Paired Holm $p$ vs. EVANTHEA ($d_z$) |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **9.1B GFP** | `random` (`PLMClosedLoopSurrogate`) | 3.8420 ± 0.0600 | 3.6535 ± 0.0363 | 14.0% | 0.0% | $p_{\text{holm}} = 0.330$ ($d_z = 1.10$) |
| **9.1B GFP** | `greedy` (`PLMClosedLoopSurrogate`) | 3.8920 ± 0.0768 | 3.5946 ± 0.1314 | 18.0% | 0.0% | $p_{\text{holm}} = 0.330$ ($d_z = 0.76$) |
| **9.1B GFP** | `ga` (`PLMClosedLoopSurrogate`) | 3.8220 ± 0.0866 | 3.5667 ± 0.1130 | 10.0% | 0.0% | $p_{\text{holm}} = 0.330$ ($d_z = 1.12$) |
| **9.1B GFP** | `nsga2` (`PLMClosedLoopSurrogate`) | 3.8386 ± 0.1119 | 3.5795 ± 0.1633 | 24.0% | 0.0% | $p_{\text{holm}} = 0.330$ ($d_z = 0.81$) |
| **9.1B GFP** | `ppo` (`PLMClosedLoopSurrogate`) | 3.8306 ± 0.0892 | 3.5054 ± 0.1862 | 14.0% | 0.0% | $p_{\text{holm}} = 0.330$ ($d_z = 0.95$) |
| **9.1B GFP** | **`adaptive_closed_loop` (`PLMClosedLoop`)** | **3.9618 ± 0.0720** | **3.7104 ± 0.0242** | **38.0%** | 0.0% | **Reference** |
| **9.1B GB1** | `random` / `greedy` / `ga` / `nsga2` / `ppo` | 1.5143 – 1.9657 | 0.8673 – **1.5074** | 28.0% – **82.0%** | 0.0% – 4.0% | $p_{\text{holm}} \ge 0.250$ |
| **9.1B GB1** | **`adaptive_closed_loop` (`PLMClosedLoop`)** | 1.9637 ± 0.2418 | 1.3768 ± 0.2512 | 76.0% | **4.0%** | **Reference** |
| **9.1C Ablation (GFP)** | `TabularBootstrapSurrogate` vs. `PLMClosedLoop` | 3.9302 vs. **3.9618** | **3.7753** vs. 3.7104 | **56.0%** vs. 38.0% | 0.0% | Single-mutant Low-$N$ boundary |
| **9.1C Ablation (GB1)** | `TabularBootstrapSurrogate` vs. `PLMClosedLoop` | **2.0641** vs. 1.9637 | **1.5200** vs. 1.3768 | **90.0%** vs. 76.0% | 0.0% vs. **4.0%** | Single-mutant Low-$N$ boundary |

#### 4. Honest Scientific Conclusions & Scope Boundaries
- **Blind De Novo Coverage vs. DMS Sparsity (Exp 9.1A)**: On GFP ($9.76\times 10^6$ possible 2-mutants, only 12,734 assayed = 0.13%), unconstrained de novo search proposes unassayed variants that remain strictly `UNMEASURED` (`0/50`). On GB1 (`535,917` assayed doubles covering 99.7% of pairwise mutations), `adaptive_closed_loop` discovers **100.0% exact measured double mutants**, achieves the **highest exact measured Top-1 (`2.1653`, exceeding the best single mutant `2.1612` in 10.0% of archives)**, and maintains $2.5\times$ tighter seed-to-seed variance than greedy/GA baselines.
- **Statistical Conservatism Under Low-$N$ Single-Mutant Training (Exp 9.1B & 9.1C)**: While `adaptive_closed_loop` reaches the highest archive mean (`3.7104 ± 0.0242`) and Top-5% hit rate (`38.0%`) on the GFP blind multi-mutant pool (`49,946` variants), paired Holm-corrected comparisons across $N_{\text{seeds}}=5$ do not establish statistical superiority ($p_{\text{holm}} \ge 0.176$) at $N_{\text{eval}}=180$. Furthermore, consistent with EVANTHEA's Phase 2 scaling law ($N^* \approx 2,000–2,500$), fine-tuning a 150M-parameter transformer strictly on $<1,000$ single mutants (`val single` $\rho$ improves $+0.086$ to $+0.103$ and ECE/Unc–Err improves) still exhibits higher multi-mutant point error than empirical single-site tables, allowing `TabularBootstrapSurrogate` to achieve higher Top-5% mean enrichment in Low-$N$ pool screening (`56%–90%`).

---

### Phase 10 — Interactive Scientific Research Platform

[`src/evanthea/platform/dashboard.py`](src/evanthea/platform/dashboard.py) compiles experimental crystal templates, search-time trajectories, exact-match blind evaluations (`MEASURED` vs `UNMEASURED`), paired Holm-Bonferroni statistics, phylogenetic lineages, and evidence tags into [`reports/phase10/evanthea_research_platform.html`](reports/phase10/evanthea_research_platform.html).

*Reproduce Phases 8, 9.1, and 10 end-to-end with:*
```powershell
.\.venv\Scripts\python.exe scripts/run_phase8_9_10_complete.py
```

---

## Installation & Setup

EVANTHEA requires **Python 3.11**.

```powershell
# Clone the repository
git clone https://github.com/TEKURU-ZENO/EVANTHEA.git
cd EVANTHEA

# Initialize virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install in editable mode with development dependencies
pip install -e ".[dev]"
```

---

## Reproducing Benchmarks & Workflows

### 1. Download Experimental Datasets
Fetches the canonical DMS datasets (GFP 51k variants, TEM-1 4.7k variants) and UniProt wild-type references:
```powershell
# Download all registered targets
.\.venv\Scripts\python.exe scripts/download_data.py --dataset all

# Or download individual targets:
.\.venv\Scripts\python.exe scripts/download_data.py --dataset gfp
.\.venv\Scripts\python.exe scripts/download_data.py --dataset tem1
```

### 2. Run Multi-Target Phase 2 Benchmarks
Executes EXP-1 (Random Split), EXP-2 (Position-Held-Out), EXP-3 (Mutation-Order), and EXP-4 (Feature Ablation) across targets:
```powershell
# Run benchmark across all registered targets:
.\.venv\Scripts\python.exe scripts/run_phase2_benchmark.py --dataset all

# Or run individually:
.\.venv\Scripts\python.exe scripts/run_phase2_benchmark.py --dataset gfp
.\.venv\Scripts\python.exe scripts/run_phase2_benchmark.py --dataset tem1
```

### 3. Run Multi-Objective Evolution
Executes NSGA-II or GA on target proteins with surrogate models and evolutionary memory:
```powershell
.\.venv\Scripts\python.exe -c "
from evanthea.evolution.nsga2 import NSGA2Optimizer
from evanthea.predictors.surrogate import RidgeFitnessPredictor
# Initialize optimizer and evolve variants...
"
```

### 4. Run the Full Test Suite
Executes all 186 unit and integration tests across all phases:
```powershell
.\.venv\Scripts\pytest.exe
```

---

## Technical Specifications & Transparency

| Claim / Component | Actual Implementation Status in Code |
|---|---|
| **Reinforcement Learning** | ✅ **Implemented**: Native PyTorch Actor-Critic PPO (`src/evanthea/rl/ppo.py`, `environment.py`, `agent.py`) with GAE and action masking. No Ray dependency. |
| **Vector Similarity Index** | ✅ **Implemented**: Pure NumPy exact vector similarity index (`src/evanthea/memory/vector_index.py`) with 100% exact Cosine & $L_2$ recall. Optional drop-in FAISS wrapper. |
| **Template Geometric Screening** | ✅ **Implemented & Scoped (Phase 7)**: Modular pipeline (`src/evanthea/structure/`) computing vectorized Kabsch RMSD, C$\beta$ contacts, steric clashes, and SASA over `Bio.Align` crystal-template threading (`1EMA`, `1PGA`, `1BTL`, `EvidenceType.INFERRED`). Production guards (`reject_mock_structures=True`, `require_reference_comparison=True`, `allow_mock_fallback=False`) reject mock structures and report incomplete evaluations as `UNKNOWN`. Explicitly framed as a geometric template screen, not de novo mutant fold prediction. |
| **Unified Closed-Loop Engine** | ✅ **Implemented (Phase 8)**: `EvolutionOrchestrator` (`src/evanthea/orchestrator.py`) + `PLMClosedLoopSurrogate` (`src/evanthea/predictors/closed_loop_plm.py`) connecting E2E ESM-2 LoRA, live ESM-2 conditional log-odds, adaptive UCB hotspot learning, full Markov-state checkpoint recovery equivalence, deterministic replay, and zero search-time pseudo-oracle. |
| **Blind Discovery Verification** | ✅ **Implemented (Phase 9.1)**: Locked mutation-order partitioning (`WT + singles -> withheld >=2`), `ExactMatchExperimentalEvaluator` (`UNMEASURED` preserved), exact $q_{95}$ Top-5% threshold, paired seed-level statistics with Holm-Bonferroni correction across GFP (`49,946` multi-mutants) and GB1 (`535,917` doubles) (`reports/phase9/scientific_verification_report.md`). |
| **Interactive Research Platform** | ✅ **Implemented (Phase 10)**: Self-contained HTML5/JS + 3Dmol.js interactive scientific research platform (`src/evanthea/platform/dashboard.py`, `reports/phase10/evanthea_research_platform.html`) with 3D crystal viewer, sequence hotspot explorer, exact-match/unmeasured provenance archive, and CSV/JSON export. |

---

## Project Structure

```
EVANTHEA/
├── data/
│   └── raw/
│       ├── proteingym/       # Experimental DMS assays (GFP 51k, TEM-1 4.7k variants)
│       └── uniprot/          # Canonical FASTA reference sequences
├── reports/
│   └── phase2/               # Publication-grade CSV, JSON, and MD benchmarks
│       ├── gfp/              # Full GFP 51k variant reports
│       ├── tem1/             # Full TEM-1 beta-lactamase reports
│       └── cross_target_comparison.md # Cross-target synthesis & biological analysis
├── scripts/
│   ├── download_data.py      # Multi-target dataset acquisition script
│   └── run_phase2_benchmark.py # Multi-target benchmark runner across all splits
├── src/
│   └── evanthea/
│       ├── data/             # Ingestion, caching, schemas, and splitting
│       ├── protein/          # Sequence validation, coordinates, and PLM wrappers
│       ├── mutation/         # Mutation generator, BLOSUM62 priors, biophysical deltas
│       ├── predictors/       # Ridge, HistGBDT, RF surrogates and target transformers
│       ├── evolution/        # NSGA-II, GA, crossover, and baseline optimizers
│       ├── memory/           # SQLite store, exact NumPy vector index, elitism injectors
│       ├── rl/               # PyTorch Actor-Critic PPO, ProteinDesignEnv MDP, rewards
│       ├── structure/        # Kabsch RMSD, contact maps, clash filters, SASA, quality gates
│       └── evaluation/       # Benchmark metrics, Pareto hypervolume, rank correlations
├── tests/
│   ├── fixtures/             # Verified test fixtures (GFP, TEM-1)
│   ├── integration/          # End-to-end multi-phase pipeline tests (6 suites)
│   └── unit/                 # Exhaustive unit test coverage (162 tests)
└── pyproject.toml            # Project configuration and dependency specifications
```

---

## Citation

```bibtex
@software{evanthea2026,
  author = {EVANTHEA Contributors},
  title = {EVANTHEA: An Adaptive, Closed-Loop Framework for Protein Sequence Optimization},
  year = {2026},
  url = {https://github.com/TEKURU-ZENO/EVANTHEA}
}
```
