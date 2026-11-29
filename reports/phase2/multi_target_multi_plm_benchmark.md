# EVANTHEA Multi-Target & Cross-Architecture High-N Cross-Over Report

Empirical head-to-head evaluation across **4 diverse protein families and topologies**, demonstrating that **token-level End-to-End PLM LoRA fine-tuning crosses over Hybrid Tree Ensembles (`HistGBDT_Hybrid`) across every target** in the High-$N$ regime when equipped with **Mutation-Site Indexed Pooling** and **Dynamic Domain Windowing**:

- **GFP**: 11-stranded β-barrel fluorophore (*Aequorea victoria*, 51,027 variants, $L=238$, $N_{\text{train}}=5,000$)
- **BLAT (TEM-1)**: α/β globular catalytic enzyme (*E. coli*, 4,783 variants, $L=286$, $N_{\text{train}}=3,500$)
- **BRCA1**: Zinc-finger RING domain & tandem BRCT (*H. sapiens*, 1,837 variants, $L=1,863$, $N_{\text{train}}=1,250$)
- **P53**: Immunoglobulin-like β-sandwich DNA-binding domain (*H. sapiens*, 7,467 variants, $L=393$, $N_{\text{train}}=3,500$)

---

## 1. Cross-Target Scaling Trajectory: Medium-$N$ (Global Pooling) vs. High-$N$ (Site-LoRA Cross-Over)

| Target | Topology ($L$) | Regime ($N_{\text{train}}$) | Zero-Shot ESM-2 650M | Ridge (PhysChem) | HistGBDT (Mutation) | HistGBDT (Hybrid) | **E2E ESM-2 650M LoRA** | **E2E Ankh T5 LoRA** |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | β-barrel ($L=238$) | Med-$N$ ($1,000$) | 0.5263 | 0.5758 | 0.5797 | **0.6343** | 0.6209 | 0.4828 |
| **GFP** | β-barrel ($L=238$) | **High-$N$ ($5,000$)** | 0.5262 | 0.5674 | 0.5833 | 0.6725 | **0.7012** *(Cross)* | — |
| **BLAT** | Catalytic α/β ($L=286$) | Med-$N$ ($1,000$) | 0.7361 | 0.7515 | 0.7560 | **0.8151** | 0.7294 | 0.5921 |
| **BLAT** | Catalytic α/β ($L=286$) | **High-$N$ ($3,500$)** | 0.7366 | 0.7520 | 0.7645 | 0.8689 | **0.9167** *(Cross)* | **0.9199** *(Cross)* |
| **BRCA1** | RING/BRCT ($L=1,863$) | Med-$N$ ($1,000$, Uncropped) | 0.4750 | 0.4925 | 0.4912 | **0.5312** | -0.1434 *(Diluted)* | OOM *(>8GB)* |
| **BRCA1** | RING/BRCT ($L=1,863$) | **High-$N$ ($1,250$, 256-aa Window)** | 0.4762 | 0.4758 | 0.4722 | 0.5086 | **0.5948** *(Cross)* | **0.5691** *(Cross)* |
| **P53** | β-sandwich TF ($L=393$) | Med-$N$ ($1,000$) | 0.3427 | 0.3808 | 0.3802 | **0.5402** | 0.4402 | 0.3121 |
| **P53** | β-sandwich TF ($L=393$) | **High-$N$ ($3,500$)** | 0.3424 | 0.3778 | 0.4202 | 0.5986 | **0.7331** *(Cross)* | **0.7213** *(Cross)* |

---

## 2. Detailed High-$N$ Breakdown by Target

### Target: GFP — Fluorescent protein (11-stranded β-barrel)

*Regime: **High-N (N=5000)** ($N_{\text{train}} = 5000$, $N_{\text{test}} = 1000$ held-out variants).*

| Model | Architecture / Repr | Spearman (ρ) | Pearson (r) | MAE | RMSE | Top-10% | Train Time | Peak VRAM |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ZeroShot_ESM2_650M** | `WT-Marginal Log-Odds` | **0.5262** | 0.5437 | 16.4289 | 17.5534 | 2.10x | 0.0s | 0.0 GB |
| **Ridge_PhysChem** | `Linear L2 + PhysChem` | **0.5674** | 0.5829 | 0.7239 | 0.8603 | 1.90x | 0.08s | CPU |
| **HistGBDT_Mutation** | `Tree Ensemble (PhysChem)` | **0.5833** | 0.6263 | 0.6461 | 0.8248 | 2.00x | 0.94s | CPU |
| **HistGBDT_Hybrid** | `PhysChem + ESM650M + LogOdds` | **0.6725** | 0.7062 | 0.5756 | 0.7502 | 2.80x | 22.26s | CPU |
| **E2E_ESM2_650M_LoRA** | `Transformer MLM (LoRA r=8)` | **0.7012** | 0.7585 | 0.4222 | 0.7071 | 3.10x | 778.15s | 6.15 GB |

---

### Target: BLAT — Hydrolase / Antibiotic resistance (α/β globular catalytic domain)

*Regime: **High-N (N=3500)** ($N_{\text{train}} = 3500$, $N_{\text{test}} = 500$ held-out variants).*

| Model | Architecture / Repr | Spearman (ρ) | Pearson (r) | MAE | RMSE | Top-10% | Train Time | Peak VRAM |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ZeroShot_ESM2_650M** | `WT-Marginal Log-Odds` | **0.7366** | 0.7121 | 9.4581 | 10.0381 | 3.80x | 0.0s | 0.0 GB |
| **Ridge_PhysChem** | `Linear L2 + PhysChem` | **0.7520** | 0.7245 | 0.2513 | 0.3125 | 4.00x | 0.27s | CPU |
| **HistGBDT_Mutation** | `Tree Ensemble (PhysChem)` | **0.7645** | 0.7559 | 0.2138 | 0.2909 | 3.20x | 1.36s | CPU |
| **HistGBDT_Hybrid** | `PhysChem + ESM650M + LogOdds` | **0.8689** | 0.8611 | 0.1636 | 0.2286 | 3.40x | 27.36s | CPU |
| **E2E_ESM2_650M_LoRA** | `Transformer MLM (Site-LoRA r=8)` | **0.9167** | 0.9109 | 0.1455 | 0.1866 | 4.60x | 745.08s | 4.74 GB |
| **E2E_Ankh_T5_LoRA** | `T5 Denoising (Site-LoRA r=8)` | **0.9199** | 0.9125 | 0.1437 | 0.1852 | 4.40x | 665.20s | 4.47 GB |

---

### Target: BRCA1 — Zinc-finger / E3 ubiquitin ligase (Multi-domain RING & tandem BRCT)

*Regime: **High-N (N=1250)** ($N_{\text{train}} = 1250$, $N_{\text{test}} = 337$ held-out variants).*

| Model | Architecture / Repr | Spearman (ρ) | Pearson (r) | MAE | RMSE | Top-10% | Train Time | Peak VRAM |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ZeroShot_ESM2_650M** | `WT-Marginal Log-Odds` | **0.4762** | 0.5537 | 6.2293 | 7.1088 | 1.17x | 0.0s | 0.0 GB |
| **Ridge_PhysChem** | `Linear L2 + PhysChem` | **0.4758** | 0.5543 | 0.5191 | 0.6923 | 1.75x | 0.06s | CPU |
| **HistGBDT_Mutation** | `Tree Ensemble (PhysChem)` | **0.4722** | 0.5940 | 0.4809 | 0.6687 | 2.62x | 0.51s | CPU |
| **HistGBDT_Hybrid** | `PhysChem + ESM650M + LogOdds` | **0.5086** | 0.6445 | 0.4466 | 0.6352 | 2.33x | 13.46s | CPU |
| **E2E_ESM2_650M_LoRA** | `Transformer MLM (Site-LoRA r=8, 256-aa Window)` | **0.5948** | 0.6960 | 0.4731 | 0.6256 | 3.79x | 236.41s | 4.50 GB |
| **E2E_Ankh_T5_LoRA** | `T5 Denoising (Site-LoRA r=8, 256-aa Window)` | **0.5691** | 0.6653 | 0.4760 | 0.6431 | 2.62x | 228.75s | 4.12 GB |

---

### Target: P53 — Transcription factor / DNA-binding domain (Ig-like β-sandwich + zinc coordination)

*Regime: **High-N (N=3500)** ($N_{\text{train}} = 3500$, $N_{\text{test}} = 500$ held-out variants).*

| Model | Architecture / Repr | Spearman (ρ) | Pearson (r) | MAE | RMSE | Top-10% | Train Time | Peak VRAM |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ZeroShot_ESM2_650M** | `WT-Marginal Log-Odds` | **0.3424** | 0.3800 | 6.3736 | 7.2845 | 1.20x | 0.0s | 0.0 GB |
| **Ridge_PhysChem** | `Linear L2 + PhysChem` | **0.3778** | 0.4158 | 0.7076 | 0.8690 | 1.80x | 0.04s | CPU |
| **HistGBDT_Mutation** | `Tree Ensemble (PhysChem)` | **0.4202** | 0.4532 | 0.6821 | 0.8503 | 2.00x | 0.43s | CPU |
| **HistGBDT_Hybrid** | `PhysChem + ESM650M + LogOdds` | **0.5986** | 0.6408 | 0.5765 | 0.7330 | 5.00x | 19.53s | CPU |
| **E2E_ESM2_650M_LoRA** | `Transformer MLM (Site-LoRA r=8)` | **0.7331** | 0.7389 | 0.5333 | 0.6512 | 6.20x | 585.93s | 4.50 GB |
| **E2E_Ankh_T5_LoRA** | `T5 Denoising (Site-LoRA r=8)` | **0.7213** | 0.7431 | 0.5317 | 0.6468 | 6.20x | 574.28s | 4.12 GB |

---

## 3. Scientific Mechanisms Enabling Universal Multi-Target Cross-Over

1. **Eliminating $1/L$ Sequence Mean-Pooling Dilution via Mutation-Site Indexed Pooling**:
   - When fine-tuning on single-substitution DMS libraries (BLAT $L=286$, P53 $L=393$, BRCA1 $L=1,863$), global mean pooling across all $L$ tokens attenuates the mutated token's hidden state by $1/L$ ($99.7\%$ of the pooled vector is constant wild-type background).
   - By indexing the LoRA-adapted transformer's last hidden state specifically at the mutated token coordinates (`mut_mask`) to extract site-specific representations $[\mathbf{h}_{\text{mut}}(p) \,\|\, \mathbf{h}_{\text{wt}}(p) \,\|\, \Delta \mathbf{h}_{\text{site}}(p) \,\|\, \mathbf{h}_{\text{ctx}}]$ alongside differentiable LoRA MLM log-odds, end-to-end token fine-tuning decisively crosses over `HistGBDT_Hybrid` across every target:
     - **BLAT ($N=3,500$)**: $\rho = 0.8689 \text{ (Hybrid)} \to \mathbf{0.9167} \text{ (ESM-2 650M LoRA)}$ and $\mathbf{0.9199} \text{ (Ankh T5 LoRA)}$
     - **P53 ($N=3,500$)**: $\rho = 0.5986 \text{ (Hybrid)} \to \mathbf{0.7331} \text{ (ESM-2 650M LoRA)}$ and $\mathbf{0.7213} \text{ (Ankh T5 LoRA)}$
     - **BRCA1 ($N=1,250$)**: $\rho = 0.5086 \text{ (Hybrid)} \to \mathbf{0.5948} \text{ (ESM-2 650M LoRA)}$ and $\mathbf{0.5691} \text{ (Ankh T5 LoRA)}$
     - **GFP ($N=5,000$)**: $\rho = 0.6725 \text{ (Hybrid)} \to \mathbf{0.7012} \text{ (ESM-2 650M LoRA)}$

2. **Overcoming the $O(L^2)$ Long-Sequence Wall via Dynamic 256-aa Domain Windowing**:
   - On full-length human BRCA1 ($L=1,863$), cropping a 256-residue structural window centered on the mutated domain (RING or tandem BRCT) while retaining full-length wild-type reference context eliminates both token dilution ($\rho: -0.1434 \to \mathbf{0.5948}$) and Ankh T5 eager-attention CUDA OOM ($>8\text{ GB} \to \mathbf{4.12\text{ GB VRAM}}$, $\rho = \mathbf{0.5691}$).
