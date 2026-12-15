# EVANTHEA 🧬
### Evolutionary Variant Analysis for Theoretical Protein Adaptation

An Adaptive, Closed-Loop Framework for Protein Sequence Optimization Using Protein Language Models, Multi-Objective Evolution, Reinforcement Learning, and Structural Quality Gates.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: 263 Passed](https://img.shields.io/badge/Tests-263%20Passed-brightgreen.svg)](tests/)
[![Phase 18 Gates: 24/24 PASS](https://img.shields.io/badge/Phase%2018%20Gates-24%2F24%20PASS-brightgreen.svg)](reports/phase18/18_9_closeout/PHASE18_9_CLOSEOUT_SUMMARY.md)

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

Unlike conceptual frameworks that rely on placeholder marketing claims, EVANTHEA's codebase is fully implemented, strictly verified across 263 unit, optimization, RL, integration, and final-validation tests, and benchmarked on real experimental datasets:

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

### Phase 9.2 — 20-Seed Paired Blind Discovery Verification

[`src/evanthea/verification.py`](src/evanthea/verification.py) and [`scripts/run_phase8_9_10_complete.py`](scripts/run_phase8_9_10_complete.py) evaluate blind multi-mutant discovery with zero search-time oracle access across **6 optimization algorithms** (`random`, `greedy`, `ga`, `nsga2`, `ppo`, `adaptive_closed_loop`) over **20 paired random seeds** (`42..365`) at a matched budget of $N_{\text{eval}} = 180$:
- **Exhaustive Dataset Integrity & Replicate Grouping**: On `GFP_AEQVI_Sarkisyan_2016`, `51,714` rows were scanned and **`687` WT reference-residue mismatches were explicitly excluded** (`51,027` valid records: `1,081` singles / `49,946` multis). On `SPG1_STRSG_Olson_2014`, all `536,962` records passed (`0` mismatches: `1,045` singles / `535,917` multis).
- **Target-Dependent Performance & Negative PLM Ablation**: On `GFP` blind-library screening (`9.2B`), `adaptive_closed_loop` achieves the highest archive mean (`3.7030`) and Top-5% hit rate (`32.5%`); on `GB1`, it trails `greedy` (`1.5253`; `81.0%`), `ga` (`1.5189`; `85.0%`), and `nsga2` (`1.5044`; `82.5%`) at `1.3377` (`72.5%`). In `9.2C`, `TabularBootstrapSurrogate` outperforms `PLMClosedLoopSurrogate` on both targets (`GFP`: `3.7420` vs `3.7030`; `GB1`: `1.4579` vs `1.3377`). Full tables and caveats live in [`reports/phase9_2/scientific_verification_report.md`](reports/phase9_2/scientific_verification_report.md).

---

### Phase 9.3 — Optional Prospective Validation & Blinding Harness

[`src/evanthea/prospective.py`](src/evanthea/prospective.py) and [`scripts/run_phase9_3_prospective.py`](scripts/run_phase9_3_prospective.py) provide an optional cryptographic freeze, algorithm-agnostic 96-well blinding/unblinding harness, three-endpoint evaluation (`prospective_validation`, `experimental_improvement`, `external_generalization`), and Round-2 dataset versioning ([`reports/phase9_3/protocol/phase9_3_protocol.md`](reports/phase9_3/protocol/phase9_3_protocol.md)). Physical wet-lab execution is not a prerequisite for EVANTHEA's computational milestones.

---

### Phase 10 — External Computational Generalization (`YAP1_HUMAN_Araya_2012`) & Workbench

[`src/evanthea/benchmark/external.py`](src/evanthea/benchmark/external.py), [`src/evanthea/benchmark/external_runner.py`](src/evanthea/benchmark/external_runner.py), and [`scripts/run_phase10_external.py`](scripts/run_phase10_external.py) evaluate zero-tuning computational generalization to the untouched **YAP1 WW domain** (`P46937`, `10,075` rows: `362` singles / `9,713` doubles, `0` WT mismatches, `0` exact overlap and unrelated fold to prior targets):
- **Frozen Surrogates (`order=1 -> order=2`)**: On `1,500` matched blind doubles, `PLMClosedLoopSurrogate` achieves $\rho = 0.6676$ (`RMSE = 0.6728`, `NDCG@100 = 0.6696`), outperforming `TabularBootstrapSurrogate` ($\rho = 0.6562$), `Ridge(esm2_emb_diff)` ($\rho = 0.5934$), and `ESM2ZeroShotMasked` ($\rho = 0.4799$). Across all `9,713` blind doubles, `AdditiveSingleMutant` ($\rho = 0.6515$) and `TabularBootstrapSurrogate` ($\rho = 0.6476$) remain competitive.
- **External Search (`N_eval = 180`, 10 paired seeds)**: In `blind_library_screening`, `adaptive_closed_loop` (`enable_memory=True`) reaches archive means of `3.2798 ± 0.1164` (`TabularBootstrap`, beating all 6 baselines at $p_{\text{holm}} \le 0.041$) and `3.3649 ± 0.0728` (`PLMClosedLoop`), outperforming its memory-free ablation (`2.5840` / `2.7526`), while exposing negative findings for `ppo`, cache-only `memory_nsga2`, weak YAP1 uncertainty calibration ($\rho_{\text{unc}} \approx 0.17$), and unconstrained de novo early convergence (`34.2` evals). Full report: [`reports/phase10/external_generalization_report.md`](reports/phase10/external_generalization_report.md).

Interactive HTML workbench: [`src/evanthea/platform/dashboard.py`](src/evanthea/platform/dashboard.py) $\to$ [`reports/phase10/evanthea_research_platform.html`](reports/phase10/evanthea_research_platform.html).

---

### Phase 11 — Unified Multi-Protein Dataset Registry & Standardized Benchmark Engine

[`src/evanthea/benchmark/`](src/evanthea/benchmark/) standardizes cross-protein evaluation across five benchmark families (`GFP`, `GB1`, frozen `YAP1` Phase 10 reference, `TEM-1`, and `FireProtDB` $\Delta\Delta G$ vs. $\Delta T_m$ separated) while preserving raw biological units and sign conventions ([`PHASE11_MASTER_BLUEPRINT.md`](PHASE11_MASTER_BLUEPRINT.md)):
- **Registry, Adapters & Qualification**: Unified YAML/Pydantic contracts (`configs/datasets/**/*.yaml`), reference-residue validation, replicate aggregation, `ddG` vs. `dTm` endpoint separation (6/135 `ddG` UniProt targets with $\ge 100$ variants; 5/133 `dTm` targets; 202 `ddG` and 118 `dTm` cross-record conflicts flagged), and SHA-256 leakage-verified split manifests across `mutation_order`, `position_held_out`, `replicate_grouped`, `external_frozen_reference`, and `family_held_out` protocols.
- **Cross-Target Predictors (`192` benchmark rows)**: Across 18 completed single-protein evaluations, `PLMClosedLoopSurrogate` achieves mean within-target rank **`1.44`** (mean Spearman $\rho = 0.7016$, `NDCG@100 = 0.8736`, `100.0%` coverage), topping all 9 Leave-One-Target-Out checks and outperforming `TabularBootstrapSurrogate` on `position_held_out` splits ($\Delta\rho = +0.1916$ to $+0.8658$). Simultaneously, heterogeneous outcomes are preserved verbatim: `TabularBootstrapSurrogate` slightly leads on `GFP` `mutation_order` ($\rho = 0.7474$ vs. $0.7246$), `PLMClosedLoopSurrogate` trails `HistGradientBoosting` on `FireProtDB_dTm P00720` `position_held_out` ($0.1628$ vs. $0.6579$), `TEM-1` `mutation_order` and cross-family single-protein predictors explicitly report `UNSUPPORTED`, and uncertainty calibration remains moderate/target-dependent (mean unc–err $\rho = 0.2515$).
- **Matched-Budget Search (`N_eval = 180`, 10 paired seeds, `88` records)**: Under `blind_library_screening`, `adaptive_closed_loop` leads on `GFP` (`3.7488 ± 0.0318` Tabular; `3.6908 ± 0.0232` PLM) and `YAP1` (`3.2798 ± 0.1164` Tabular; `3.3410 ± 0.1029` PLM), whereas `greedy` outperforms `adaptive_closed_loop` on `GB1` (`1.9118 ± 0.1200` vs. `1.5743 ± 0.0811` Tabular, $p_{\text{holm}} = 3.97\text{e-}03$). `unconstrained_de_novo` is exported separately (`conditional_partial_coverage`, `0–3%` on `GFP`). Compact split manifests, correlated-task cluster-weighted rankings (Phase 11.9), and full synthesis: [`reports/phase11/phase11_final_report.md`](reports/phase11/phase11_final_report.md).

---

### Phase 12 — SEM: Semantic Evolutionary Memory

[`src/evanthea/memory/semantic/`](src/evanthea/memory/semantic/), [`src/evanthea/memory/policies/`](src/evanthea/memory/policies/), and [`src/evanthea/memory/evaluation/`](src/evanthea/memory/evaluation/) extend the existing SQLite/vector/lineage memory engine ([`PHASE12_MASTER_PROTOCOL.md`](PHASE12_MASTER_PROTOCOL.md)) across six subsystems (`Sequence`, `Mutation`, `Interaction`, `Lineage`, `Population`, `Landscape`) with strict provenance tagging (`MEASURED`, `PREDICTED`, `INFERRED`, `UNMEASURED`) and explainable retrieval:
- **Controlled 10-Arm Ablations (`M0–M9`, `N_eval = 180`, 20 paired seeds, `1,200` tabular + `240` PLM runs)**: Developed on `GFP` and `GB1`, then evaluated on frozen `YAP1` without hyperparameter tuning or held-out labels.
- **PLM Closed-Loop Search (`ESM-2 150M LoRA`)**: Full semantic memory (`M2`) outperforms no-memory (`M0`), exact-cache-only (`M1`), and biological-label-shuffled (`M4`) controls across all three proteins (`GFP`: `3.6955` vs. `3.6304` `M4`, $p_{\text{holm}} = 4.45\text{e-}03$; `GB1`: `1.3081` vs. `1.1308` `M1`, $p_{\text{holm}} = 7.00\text{e-}03$; `YAP1`: `3.1087` vs. `2.5152` `M1`, $p_{\text{holm}} = 6.79\text{e-}05$, and `1.8657` `M4`, $p_{\text{holm}} = 1.12\text{e-}09$).
- **Tabular Ablations & Preserved Counterexamples**: Under `TabularBootstrapSurrogate`, `M2` strongly outperforms `M0`/`M1`/`M3`/`M4`/`M5` on `YAP1` (`3.1198` vs. `2.1926–2.6833`, $p_{\text{holm}} \le 4.96\text{e-}03$), while transparently reporting negative/neutral cases: static `M9` (`1.6459`) and `M8` (`1.6213`) beat `M2` (`1.5000`) on `GB1`, additive-surrogate single-only splits show zero `M6` epistasis contribution, and unconstrained de novo `GFP` coverage stays `0–1.5%`. Full report: [`reports/phase12/phase12_final_report.md`](reports/phase12/phase12_final_report.md).

---

### Phase 13 — MOEI: Multi-Objective Evolutionary Intelligence

[`src/evanthea/optimization/`](src/evanthea/optimization/) and [`src/evanthea/memory/policies/multi_objective_policy.py`](src/evanthea/memory/policies/multi_objective_policy.py) extend EVANTHEA's evolutionary, constraint, and semantic-memory subsystems ([`PHASE13_MASTER_PROTOCOL.md`](PHASE13_MASTER_PROTOCOL.md)) into a provenance-aware multi-objective engine optimizing four competing criteria (`predicted_function`, `esm2_plausibility` WT masked marginals, `stability_solubility`, `sequence_novelty`) with hard/soft/uncertain feasibility gating:
- **Multi-Algorithm Benchmark Matrix (`960` matched-budget episodes, `N_eval = 180`, 20 paired seeds)**: Evaluates `evanthea_moei_sem`, `nsga2`, `nsga3`, `spea2`, `moead`, `weighted_sum`, `ga`, and `greedy` separately across `blind_library_screening` and `unconstrained_de_novo` on development targets (`GFP`, `GB1`) and frozen confirmatory `YAP1`.
- **Pareto Hypervolume & Genuine Trade-Offs**: `evanthea_moei_sem` leads 4D feasible hypervolume across all 6 `(target, track)` cells (`GFP` blind `8.9731` vs. `7.2462–7.4195`, $p_{\text{holm}} \le 8.59\text{e-}10$; `GB1` blind `4.6837` vs. `2.8707–3.4817`, $p_{\text{holm}} \le 1.30\text{e-}03$; frozen `YAP1` blind `5.7161` vs. `3.8273–4.1128`, $p_{\text{holm}} \le 1.36\text{e-}11$), while single-objective `greedy` attains higher raw single-endpoint `Meas Func` (`3.146` vs. `3.128` `GFP`, `1.140` vs. `0.772` `GB1`, `2.300` vs. `1.846` `YAP1`) at lower sequence diversity (`1.1–17.4` vs. `1.9–20.0` clusters).
- **Controlled Ablations (`1,080` episodes) & Preserved Negative/Neutral Findings**: Removing semantic memory and exact evaluation caching significantly lowers HV across all 6 `(target, track)` cells ($p_{\text{holm}} \le 1.43\text{e-}04$). Simultaneously, negative/neutral findings are preserved verbatim: `static_selection_pressure` performs neutrally on `GFP`/`GB1` and slightly outperforms adaptive selection on frozen `YAP1` blind HV (`5.9214` vs. `5.7161`, $p=0.0401$), `no_diversity_preservation` raises unconstrained `GB1` HV (`6.3522` vs. `5.5922`) with reduced Hamming diversity, and unconstrained de novo experimental coverage remains low (`0.0%–3.2%` `GFP`/`YAP1`, `8.6%–31.8%` `GB1`). Full report: [`reports/phase13/phase13_final_report.md`](reports/phase13/phase13_final_report.md).

---

### Phase 14 — RLAE: Reinforcement Learning & Adaptive Evolution

[`src/evanthea/rl/`](src/evanthea/rl/) (`evolution_env/`, `actions.py`, `reward_engine.py`, `memory_rl.py`, `policies/`, `hierarchical.py`, `rlae_runner.py`) implements a generation-level POMDP strategy-learning layer inside EVANTHEA's existing semantic-memory and multi-objective engine ([`PHASE14_MASTER_PROTOCOL.md`](PHASE14_MASTER_PROTOCOL.md)):
- **Development-Only Policy Training (`32` episodes on `GFP` + `GB1` singles) & Frozen Confirmatory Policy Transfer (`YAP1`)**: Trains `hierarchical_sem_rl` (GRU macro-manager + masked low-level worker + safety fallback gate), `ppo_pomdp_gru`, `ppo_markov`, `a2c`, `dqn`, `sac_continuous`, and `linucb_bandit` strictly on development landscapes, then transfers the frozen RL policies zero-shot onto `YAP1_HUMAN_Araya_2012` (where the supervised sequence surrogate is fitted strictly on `YAP1`'s allowed `order <= 1` singles partition while `order >= 2` doubles remain withheld, separating zero-shot policy transfer from strict zero-label family holdout) alongside `heuristic_adaptive`, `phase13_moei`, `static_nsga2`, `static_nsga3`, `static_spea2`, and `static_moead` (`1,560` benchmark episodes at matched `N_eval = 180`, 20 paired seeds).
- **Multi-Algorithm Generalization & Static Comparisons**: All SEM-integrated strategies decisively outperform memory-free `static_nsga2/3/spea2/moead` across all 6 `(target, track)` cells ($p_{\text{holm}} \le 3.02\text{e-}04$, $d_z = 1.21–5.88$). Off-policy `dqn` (`4.9278` `GB1` blind, `5.8827` frozen `YAP1` blind) and `linucb_bandit` (`9.0222` `GFP` blind) or `ppo_pomdp_gru` (`6.8216` `GFP` de novo) / `sac_continuous` (`5.9357` `GB1` de novo) lead numerically, while on-policy `hierarchical_sem_rl` stays statistically tied with static `phase13_moei` ($p_{\text{holm}} \ge 0.451$) and trails `phase13_moei` slightly on zero-shot `YAP1` de novo (`8.8053` vs. `9.0464`).
- **Controlled Ablations (`1,320` episodes) & Preserved Negative/Neutral Findings**: Removing or corrupting semantic memory degrades HV across 6/6 (`memory_free_rl`, $\Delta HV = +2.24$, $p \le 2.76\text{e-}07$), 5/6 (`shuffled_memory_rl`), and 4/6 (`randomized_memory_rl`) cells. `hv_only_reward_hacking_check` confirms diversity collapse across all 6 cells (`0.0369` vs. `0.0429` `GFP` blind; `0.0093` vs. `0.0116` `GB1` de novo), `a2c` collapses to static mode `phase13_moei`, and `flat_ppo_no_hierarchy` / `markov_no_pomdp_history` show neutral differences (`0/6` significant contrasts). Full report: [`reports/phase14/phase14_final_report.md`](reports/phase14/phase14_final_report.md).

---

### Phase 15 — SI: Structural Intelligence (Tier-3 Physics & Ensembles)

[`src/evanthea/structure/`](src/evanthea/structure/) (`ingestion/`, `registry/`, `quality/`, `residue_intelligence/`, `interactions/`, `mutation_impact/`, `ensembles/`, `integration/`, `benchmarks.py`) extends EVANTHEA with provenance-typed 3D structural intelligence ([`PHASE15_MASTER_PROTOCOL.md`](PHASE15_MASTER_PROTOCOL.md)):
- **Verified Tier-3 Pipeline & Explicit Evidence Hierarchy**: Parses RCSB crystal/NMR structures (`1EMA`, `1PGA`, `1JMQ` 20-model NMR, `1BTL`, `2LZM`, `1EY0`, `1BNI`) and AlphaFoldDB v6 models via Gemmi/BioPython (`StructureRegistry`, `StructureQCEngine`), computes SASA/backbone dihedrals and typed NetworkX interaction graphs, executes GPU-accelerated `OpenMM AMBER14/OBC2` MD trajectories + `PDBFixer` mutant relaxations (`TEMPLATE_DERIVED`), and propagates missingness cleanly (`FireProtDB_P00720` falls back to `2LZM.pdb` without fabricating AFDB; unmapped termini propagate `UNAVAILABLE` / `UNMEASURED`).
- **Stability & DMS Variant Prioritization (`15.8A`)**: Across `6` `FireProtDB` (`ddG`/`dTm`) datasets (`position_held_out`), zero-shot `Full Structural SI` beats zero-shot `ESM-2` (`0.5049` vs. `0.3039` Spearman $\rho$), supervised `Interaction Graph SI` (`0.6661`) / `Full Ensemble SI` (`0.6657`) lead sequence biophysical (`0.5296`) baselines, and `OpenMM AMBER14` $-\Delta E$ correlates strongly on T4 lysozyme (`0.7143` `ddG`, `0.6429` `dTm`, `100%` coverage) while correlating negatively on catalytic `TEM-1` DMS (`-0.1429`). On frozen `YAP1` (`1JMQ` 20-model NMR ensemble), dynamic ensemble features elevate held-out-position Spearman $\rho$ from `0.5763` (`WT-context`) to **`0.7193`** (`NDCG@20: 0.6824`).
- **Matched-Budget Evolution Matrix (`B0–B8`, `N_eval = 180`, 20 paired seeds, `1,080` episodes)**: On `SPG1_STRSG_Olson_2014` (`GB1`), `B6_full_structural_intelligence` achieves top 5D Joint SI HV in both tracks (`7.4380 ± 0.5565` vs. `B0` `5.9578`, Holm $p = 1.44\text{e-}03$, $d_z = 1.04$ in blind screening; `9.0222` vs. `8.7400` in de novo) while boosting structural plausibility (`0.949`) and ensemble robustness (`0.939`). Preserved trade-offs: on `GFP` de novo, sequence-only `B0` leads `B6` in 4D/5D HV (`6.5432`/`9.6612` vs. `6.3013`/`9.3402`) despite `B6` leading structural metrics (`0.949`), and `B1` (`seq-only DQN`) achieves higher raw `measured_function_mean` on `GB1` (`0.615` vs. `0.528`) and frozen `YAP1` (`1.908` vs. `1.869`) blind screening. Full report: [`reports/phase15/phase15_final_report.md`](reports/phase15/phase15_final_report.md).

---

### Phase 16 — UCAL: Uncertainty & Computational Active Learning

[`src/evanthea/uncertainty/`](src/evanthea/uncertainty/) and [`src/evanthea/active_learning/`](src/evanthea/active_learning/) implement typed multi-source uncertainty quantification, post-hoc calibration, hindsight-safe active acquisition, diversity batching, and cost-aware scheduling ([`PHASE16_MASTER_PROTOCOL.md`](PHASE16_MASTER_PROTOCOL.md), [`PHASE16_MASTER_BLUEPRINT.md`](PHASE16_MASTER_BLUEPRINT.md)):
- **Typed 7-Dimension Uncertainty & Calibration (`16.8A`)**: `MultiModelCommitteeUncertainty` + `StructuralUncertaintyEngine` + `MultiSourceUncertaintyAggregator` emit explicit `aleatoric`, `epistemic`, `model_disagreement`, `structural_uncertainty`, `distributional_ood`, `data_missingness`, and `calibration_uncertainty` fields. Structural uncertainty correlates with held-out Exp–AFDB $C_\alpha$ shift (`YAP1_FROZEN` RMSF $\rho = 0.527$; `TEM1_BLAT` $100-\text{pLDDT}$ $\rho = 0.588$). Development-only `temperature_scaling` / `split_conformal` raise held-out `position_held_out` uncertainty-error calibration over raw bootstrap (`GFP` `unc-err` $\rho = 0.265$, `PICP = 0.897`, `NLL = 1.206` vs. raw `-0.016`/`14.790`; frozen `YAP1` `multisource_seq_plus_struct` $\rho = 0.222$, `PICP = 0.916`), while preserving the negative finding that `isotonic_variance_scaling` degrades under `FireProtDB` endpoint shift (`PICP = 0.436`, `NLL = 36.599`).
- **Sequential Pool Active Learning (`16.8B`, `30 -> +180` queries, 5 paired seeds)**: `hybrid_ucal` leads `AUC` $\rho$ on `GFP` (`0.3615`) and frozen `YAP1` (`0.6333`, `RMSE reduction = 0.1046`); `information_gain` leads `TEM-1` (`AUC` $\rho = 0.5867$, `final` $\rho = 0.6355`) and frozen `YAP1` `final` $\rho$ (`0.7082`); pure `uncertainty_sampling` reaches highest `final` $\rho$ on `GFP` (`0.4239`) and `GB1` (`0.8255`) while exhibiting exploratory over-selection of deleterious `GB1` variants (`top_pool_mean_score = -1.050` vs. `+0.462` `pareto_acquisition`).
- **Closed-Loop UCAL Matrix & Ablations (`16.8C`, `N_eval = 180`, 20 paired seeds, `1,680` episodes)**: On frozen `YAP1_HUMAN_Araya_2012`, `C3_ucal_full_system` leads both `blind_library_screening` (`4D HV = 5.9206 ± 0.1022` vs. `C0` `5.5609`, Holm $p = 5.06\text{e-}03$, $d_z = 0.96$) and `unconstrained_de_novo` (`4D HV = 9.5136 ± 0.4261` vs. `C2` `8.8391`, $d_z = 0.49$), beating `A10_shuffled_al_memory` ($\Delta = +0.7148$, Wilcoxon $p = 0.011$) and `A9_randomized_uncertainty` ($\Delta = +0.3491$), and leads `GB1` blind (`5.1403 ± 0.4393` vs. `C0` `4.0094`, Holm $p = 1.03\text{e-}03$, $d_z = 1.12$). Preserved negative/neutral findings: `C0` retains higher de novo `4D HV` on `GFP` (`6.4941` vs. `6.2993`) and `GB1` (`6.1244` vs. `5.8457`), compute rises from `~888–900` (`C0/C1`) to `~1330–1346` (`C2/C3`), pointwise RL rollouts leave `A5_no_diversity` tied with `C3`, and `A6_no_cost_awareness` (`EI`) beats `C3` on `GFP` blind (`+0.2391`). Full report: [`reports/phase16/phase16_final_report.md`](reports/phase16/phase16_final_report.md).

---

### Pre-Phase 17 Readiness & Phase 17 — AEW: Autonomous Evolutionary Workbench

[`src/evanthea/workbench/`](src/evanthea/workbench/) (`schemas/`, `configuration/`, `orchestration/`, `coordination/`, `execution/`, `state/`, `resources/`, `monitoring/`, `reporting/`, `benchmarks.py`) unifies EVANTHEA's Phases 9–16 subsystems into an autonomous, fault-tolerant, human-governed research platform ([`protocols/PRE_PHASE17_INTEGRATION_READINESS.md`](protocols/PRE_PHASE17_INTEGRATION_READINESS.md), [`protocols/PHASE17_MASTER_PROTOCOL.md`](protocols/PHASE17_MASTER_PROTOCOL.md)):
- **Pre-Phase 17 Readiness (`P17-A`–`P17-H`) & Unified Control Plane (`17.0`–`17.9`)**: Verified `0` import cycles across `205` pre-workbench modules, enforced a 6-class `ScientificEvidenceEnvelope` separating `UNMEASURED` computational estimates from post-hoc `EXACT_MATCH_POSTHOC_VERIFIED` lookups, and built versioned `ExperimentSpec` (`SHA-256`), 10-state `ExperimentLifecycleState` FSM, `IntelligenceCoordinator` (`DecisionRouter`), `ComputeResourceManager` (reusing `AdaptiveEvaluationScheduler`), `HumanInterventionController` (approval gates + audited `PAUSE`/`RESUME`/`ABORT`/`OVERRIDE_STRATEGY`), and `CandidateDossierEngine`.
- **Reliability, Fault-Injection & Bitwise Checkpoint Recovery (`H1, H4, H5, H6, H7`)**: `12/12` reference YAML and fault-injection invariants (`FI-01`–`FI-11`) pass (`100%`), including graceful structural missingness fallback (`FI-03`), SQLite degraded I/O (`FI-04`), simulated CUDA OOM -> `cpu_fallback` recovery (`FI-05`), backup fallback on truncated crash checkpoints (`FI-07`), and strict SHA-256 corruption rejection (`FI-08`). Across `18/18` paired interrupted-at-Gen-4 vs. uninterrupted runs (`GFP`, `GB1`, frozen `YAP1`), resumed runs achieve **`0` duplicate evaluations**, **`|ΔHV| = 0.000000`**, and **`100%` exact dossier hash parity** while cutting resume wall-clock by `~50%`.
- **Matched-Budget Integration Benchmark (`W0`–`W5`, `N_eval = 180`, 20 paired seeds, `960` episodes)**: `100%` completion and `100%` provenance completeness across `GFP` (dev), `GB1` (dev), frozen confirmatory `YAP1` (`order <= 1` target-adapted surrogate + zero-shot dev-trained RL policy & calibrator transfer; zero architecture/hyperparameter tuning on `YAP1`), and external `TEM-1` (`position_held_out`). On frozen `YAP1`, `W5_full_integrated_evanthea_aew` leads both `blind_library_screening` (`4D HV = 5.9271 ± 0.1073`, `5D HV = 8.3963`, `Meas Mean = 1.944` vs. `W0` `3.9136`, Holm $p = 2.69\text{e-}14$, $d_z = 4.93$; vs. `W4_simplified` `5.4734`, Holm $p = 1.45\text{e-}04$) and `unconstrained_de_novo` (`4D HV = 9.5930 ± 0.3507`, `5D HV = 13.2362` vs. `W0` `4.8375`, Holm $p = 1.26\text{e-}12$, $d_z = 3.99$), and leads `GB1` in both tracks (`5.0154` blind, Holm $p = 4.15\text{e-}04$ vs. `W4`; `5.6537` de novo). Preserved negative/neutral findings: where extreme OOD/drift safety thresholds do not trigger (`conflicts = 0`), `W5` matches unrouted `W3` identically ($\Delta HV = 0.0$), `W5` consumes `~1325–1347` compute units vs. `~883–900` for `W1` (lowering raw `HV/100u`), and `W2`/`W1`/`W4` slightly exceed `W5` on `GFP` and `TEM-1` 4D Core HV projections (all non-significant after Holm correction) while `W5` leads Full 5D de novo HV (`9.4386` `GFP`, `14.5158` `TEM-1`). Full report: [`reports/phase17/phase17_final_report.md`](reports/phase17/phase17_final_report.md); post-implementation close-out audits: [`reports/pre_phase18_closeout/P17_FINAL_CLOSEOUT_REPORT.md`](reports/pre_phase18_closeout/P17_FINAL_CLOSEOUT_REPORT.md).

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
Executes all 263 unit, optimization, RL, structural, uncertainty, active learning, workbench, validation, and integration tests across all phases:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

---

## Technical Specifications & Transparency

| Claim / Component | Actual Implementation Status in Code |
|---|---|
| **Reinforcement Learning** | ✅ **Implemented**: Native PyTorch Actor-Critic PPO (`src/evanthea/rl/ppo.py`, `environment.py`, `agent.py`) with GAE and action masking. No Ray dependency. |
| **Vector Similarity Index** | ✅ **Implemented**: Pure NumPy exact vector similarity index (`src/evanthea/memory/vector_index.py`) with 100% exact Cosine & $L_2$ recall. Optional drop-in FAISS wrapper. |
| **Template Geometric Screening** | ✅ **Implemented & Scoped (Phase 7–9.2)**: Modular pipeline (`src/evanthea/structure/`) computing vectorized Kabsch RMSD, C$\beta$ contacts, steric clashes, and SASA over `Bio.Align` crystal-template threading (`1EMA`, `1PGA`, `1BTL`, `EvidenceType.INFERRED`). Reports `mean_plddt=None` / `ptm_score=None` and `backbone_N_CA_C_O_plus_CB_only` scope warnings without pseudo-pLDDT. |
| **Unified Closed-Loop Engine** | ✅ **Implemented (Phase 8)**: `EvolutionOrchestrator` (`src/evanthea/orchestrator.py`) + `PLMClosedLoopSurrogate` (`src/evanthea/predictors/closed_loop_plm.py`) connecting E2E ESM-2 LoRA, true masked-marginal/conditional ESM-2 log-odds, adaptive UCB hotspot learning, memory-free ablation (`enable_memory=False`), checkpoint recovery equivalence, and zero search-time pseudo-oracle. |
| **Blind Discovery Verification** | ✅ **Implemented (Phase 9.2)**: Replicate-grouped order partitioning (`WT + singles -> withheld >=2`), `ExactMatchExperimentalEvaluator` (`UNMEASURED` preserved), 20 paired seeds with Holm-Bonferroni correction across GFP and GB1 (`reports/phase9_2/scientific_verification_report.md`). |
| **Prospective Validation Harness** | ✅ **Implemented (Phase 9.3)**: Optional freeze/blinding/unblinding and Round-2 versioning pipeline (`src/evanthea/prospective.py`, `reports/phase9_3/`). |
| **External Generalization** | ✅ **Implemented (Phase 10)**: Zero-tuning qualification, 8-check leakage audit, frozen baselines, and 10-seed search evaluation on `YAP1_HUMAN_Araya_2012` (`src/evanthea/benchmark/external.py`, `external_runner.py`, `reports/phase10/external_generalization_report.md`). |
| **Multi-Protein Benchmark Engine** | ✅ **Implemented (Phase 11–11.9)**: Unified YAML dataset registry (`configs/datasets/`), ProteinGym & FireProtDB adapters (`ddG`/`dTm` separated), compact SHA-256 split manifests, correlated-cluster rankings, and cross-target statistical synthesis (`src/evanthea/benchmark/`, `reports/phase11/phase11_final_report.md`). |
| **Semantic Evolutionary Memory** | ✅ **Implemented (Phase 12)**: Six subsystems (`Sequence`, `Mutation`, `Interaction`, `Lineage`, `Population`, `Landscape`), provenance tracking, explainable retrieval, five decision policies, and 10-arm `M0–M9` ablation engine (`src/evanthea/memory/{semantic,policies,evaluation}/`, `reports/phase12/phase12_final_report.md`). |
| **Multi-Objective Intelligence** | ✅ **Implemented (Phase 13)**: Typed provenance-aware objective engine, hard/soft/uncertain biological constraints, `NSGA-II`/`NSGA-III`/`SPEA2`/`MOEA/D`/weighted-sum comparators, diversity & Pareto indicators (`HV`, `IGD+`, $\epsilon$, `GD`), trade-off memory policy, and matched-budget benchmark/ablation runners (`src/evanthea/optimization/`, `reports/phase13/phase13_final_report.md`). |
| **RL Adaptive Evolution** | ✅ **Implemented (Phase 14)**: Generation-level POMDP evolutionary strategy engine (`EvolutionaryStrategyEnv`), typed constraint-safe discrete/continuous operator actions, normalized & anti-hacking reward engine, `PPO-Markov`/`PPO-GRU`/`A2C`/`DQN`/`SAC`/`LinUCB` policies, `HierarchicalRLController` with safe fallback, semantic-memory RL conditioning, and zero-shot frozen `YAP1` transfer verification (`src/evanthea/rl/`, `reports/phase14/phase14_final_report.md`). |
| **Structural Intelligence** | ✅ **Implemented (Phase 15)**: Provenance-typed 6-level structural registry (`StructureRegistry`), multi-dimensional QC (`StructuralQCEngine`), 3D residue SASA/dihedrals, NetworkX typed interaction perturbation graphs, GPU-accelerated `OpenMM AMBER14/OBC2` MD & `PDBFixer` mutant relaxations, 20-model NMR / cross-model ensembles, structural memory bridge (`StructuralMemoryBridge`), dossier builder, and `B0–B8` + FireProtDB/DMS benchmarks (`src/evanthea/structure/`, `reports/phase15/phase15_final_report.md`). |
| **Uncertainty & Active Learning** | ✅ **Implemented (Phase 16)**: Typed 7-dimension uncertainty schemas (`MultiSourceUncertaintyReport`), surrogate bootstrap + 4-model committee disagreement + AD assessment (`uncertainty/sequence/`), structural/AFDB/ensemble uncertainty (`StructuralUncertaintyEngine`), dev-fitted `split_conformal`/`temperature_scaling`/`isotonic`/`quantile_residual` calibration (`UncertaintyCalibrationEngine`), 11 acquisition strategies (`active_learning/acquisition/`), MaxMin diversity batching (`BatchDiversitySelector`), separated-compute `AdaptiveEvaluationScheduler`, hindsight-safe frozen `AcquisitionDecisionRecord`, SEM/RLAE bridges, and `C0–C3` + `A1–A10` benchmarks (`src/evanthea/{uncertainty,active_learning}/`, `reports/phase16/phase16_final_report.md`). |
| **Autonomous Evolutionary Workbench** | ✅ **Implemented & Audited (Phase 17 + Close-Out)** | Pre-Phase 17 integration audit (`protocols/PRE_PHASE17_INTEGRATION_READINESS.md`, `docs/architecture/`), SHA-256 `ExperimentSpec` & validator (`workbench/configuration/`), 10-state FSM `ExperimentOrchestrator` (`workbench/orchestration/`), evidence-routed `IntelligenceCoordinator` & live-telemetry `DecisionRouter`, fault-safe `EvaluationPipeline`, atomic SHA-256 checkpoint & zero-duplicate `RecoveryManager` (`18/18` 9-hash parity), `ComputeResourceManager`, `HumanInterventionController`, 12-dimension `ScientificProvenanceAuditor`, and `FI-01`–`FI-11` fault suite (`src/evanthea/workbench/`, `reports/phase17/phase17_final_report.md`, `reports/pre_phase18_closeout/P17_FINAL_CLOSEOUT_REPORT.md`). |
| **Final Computational Validation** | ✅ **Complete (`24/24` Gates PASS, Phase 18 — Frozen)** | Frozen validation manifests (`protocols/PHASE18_MASTER_PROTOCOL.md`, `configs/validation/`), `validation/` engines covering integrity (`18.1`: `8` datasets/views, `17` leakage checks, `7` structural non-fabrication checks, `14` artifacts), historical Phases 9–17 reproduction (`18.2`: `9/9`), Track A/B/C generalization across `7` targets incl. untouched `P53` & `FireProtDB` Barnase/CI-2 with analytical 95% CIs (`18.3`), `F0..F8` + `24` Holm-adjusted pairwise interactions across `20` seeds (`18.4`), `1` baseline control + `10` scientific stress perturbations & `FI-12..FI-20` (`18.5`), 13-metric scaling (`18.6`), clean `git clone` bitwise parity (`18.7`: `gpu_full` & `cpu_fallback`), `18` empirically classified claims & preserved negative results (`18.8`), `24/24` close-out gates & `41` verified SHA-256 digests (`18.9`), and computational freeze declaration ([`docs/EVANTHEA_COMPUTATIONAL_FREEZE.md`](docs/EVANTHEA_COMPUTATIONAL_FREEZE.md), [`docs/EVANTHEA_FINAL_VALIDATION_REPORT.md`](docs/EVANTHEA_FINAL_VALIDATION_REPORT.md)). Wet-lab validation remains Phase 19+. |

---

## Project Structure

```
EVANTHEA/
├── docs/                     # Final Phase 18 computational research, architecture, validation, limitations, reproducibility & freeze records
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
│       ├── memory/           # SQLite store, exact NumPy vector index, Semantic Evolutionary Memory (`semantic/`, `policies/`, `evaluation/`)
│       ├── rl/               # PyTorch Actor-Critic PPO, Phase 14 POMDP RLAE (evolution_env/, policies/, hierarchical.py, actions.py, reward_engine.py)
│       ├── structure/        # Phase 15 Structural Intelligence (registry/, quality/, residue_intelligence/, interactions/, mutation_impact/, ensembles/, integration/) plus Kabsch RMSD & clash metrics
│       ├── uncertainty/      # Phase 16 typed uncertainty quantification (schemas/, sequence/, structural/, calibration/, aggregation.py)
│       ├── active_learning/  # Phase 16 UCAL engine (acquisition/, selection/, scheduler.py, acquisition_engine.py, integration.py, benchmarks.py)
│       ├── workbench/        # Phase 17 Autonomous Evolutionary Workbench (schemas/, configuration/, orchestration/, coordination/, execution/, state/, resources/, monitoring/, reporting/, benchmarks.py)
│       ├── validation/       # Phase 18 Final Computational Validation (integrity, reproduction, generalization, ablations, robustness, profiling, 24-gate orchestrator)
│       ├── evaluation/       # Benchmark metrics, Pareto hypervolume, rank correlations
│       ├── optimization/     # Phase 13 MOEI: objectives, hard/soft constraints, Pareto indicators, NSGA-III/SPEA2/MOEA/D & diversity
│       ├── benchmark/        # Unified dataset registry, adapters, split engine, runners & cross-target synthesis
│       ├── prospective.py    # Phase 9.3 freeze, blinding, unblinding, and Round-2 loop
│       ├── verification.py   # Exact-match evaluator and multi-seed Holm statistics
│       ├── orchestrator.py   # Unified closed-loop evolution orchestrator
│       └── platform/         # Self-contained HTML research workbench generator
├── tests/
│   ├── fixtures/             # Verified test fixtures (GFP, TEM-1)
│   ├── integration/          # End-to-end multi-phase pipeline tests (9 suites, 10 tests)
│   ├── optimization/         # Phase 13 multi-objective, constraint, Pareto & pipeline tests (4 suites, 5 tests)
│   ├── rl/                   # Phase 14 POMDP, action/reward, policy & frozen-transfer tests (3 suites, 5 tests)
│   ├── structure/            # Phase 15 registry, QC, interactions, OpenMM impact, ensembles & B0–B8 integration tests (3 suites, 6 tests)
│   ├── uncertainty/          # Phase 16 predictive, structural & conformal/calibration uncertainty tests (1 suite, 1 test)
│   ├── active_learning/      # Phase 16 acquisition, scheduler, hindsight-guard & C0–C3/A1–A10 pipeline tests (1 suite, 2 tests)
│   ├── orchestration/        # Phase 17 ExperimentSpec validation, FSM lifecycle, human approval & DecisionRouter tests (1 suite, 3 tests)
│   ├── recovery/             # Phase 17 atomic SHA-256 checkpoint & zero-duplicate bitwise resume tests (1 suite, 1 test)
│   ├── fault_injection/      # Phase 17 FI-01..FI-11 fault-injection & human-oversight invariant tests (1 suite, 1 test)
│   ├── reproducibility/      # Phase 17 W0–W5 matched-budget benchmark & Holm-Bonferroni statistics tests (1 suite, 1 test)
│   ├── final_validation/     # Phase 18 24-gate, claim register & YAML validation manifest tests
│   ├── leakage/              # Phase 18 zero hindsight, split overlap & role-reclassification tests
│   ├── provenance/           # Phase 18 12-dimension provenance & structural UNAVAILABLE non-fabrication tests
│   ├── generalization/       # Phase 18 Track A / B / strict zero-label Track C separation tests
│   ├── ablations/            # Phase 18 F0..F8 & factorial interaction arm tests
│   ├── robustness/           # Phase 18 scientific perturbation & fault-guard tests
│   └── unit/                 # Exhaustive unit test coverage (263 passing tests total across repository)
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
