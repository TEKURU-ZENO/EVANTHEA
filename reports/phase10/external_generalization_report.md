# Phase 10 External Computational Generalization Report: `YAP1_HUMAN_Araya_2012`

> [!IMPORTANT]
> This is **computational external validation** on an untouched ProteinGym multi-mutant target (`YAP1_HUMAN_Araya_2012`),
> executed strictly with frozen Phase 2 / Phase 9.2 configurations (zero YAP1-specific hyperparameter tuning).
> No wet-lab synthesis or structural folding claims are made.

## 1. Frozen Baseline Evaluation on Blind Multi-Mutants (`order=2`)

### 1A. Matched Blind Sample (`N = 1500` doubles) — Full Suite Comparison

| Model | Features | Spearman ρ | Pearson r | RMSE | MAE | Top-5% Enrich | Top-10% Enrich | NDCG@50 | NDCG@100 | Unc-Err ρ | ECE | Time (s) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **TabularBootstrapSurrogate** | `sub_pos_blosum` | **0.6562** | 0.5741 | 0.6744 | 0.4335 | 6.13x | 5.13x | 0.5708 | 0.6485 | 0.1516 | 0.3517 | 0.26 |
| **PLMClosedLoopSurrogate** | `esm2_lora_cond_llr_boot` | **0.6676** | 0.5771 | 0.6728 | 0.4274 | 7.20x | 5.27x | 0.6489 | 0.6696 | 0.1726 | 0.2560 | 87.71 |
| **ESM2ZeroShotMasked** | `esm2_masked_llr` | **0.4799** | 0.3347 | 6.5800 | 5.5670 | 2.13x | 2.93x | 0.3236 | 0.3810 | N/A | N/A | 88.85 |
| **Ridge** | `esm2_emb_diff` | **0.5934** | 0.5391 | 0.7310 | 0.4941 | 7.47x | 4.80x | 0.5972 | 0.6426 | N/A | N/A | 54.12 |
| **RandomForest** | `esm2_emb_diff` | **0.4906** | 0.4647 | 0.7305 | 0.5020 | 6.67x | 4.13x | 0.5810 | 0.6130 | N/A | N/A | 53.91 |
| **HistGradientBoosting** | `esm2_emb_diff` | **0.5213** | 0.4887 | 0.7197 | 0.4852 | 6.93x | 4.73x | 0.6058 | 0.6252 | N/A | N/A | 60.44 |

### 1B. Exhaustive Split Breakdown (`order=1` Val Singles vs. All `9,713` Blind Doubles)

| Model | Features | Split (Order) | N | Spearman ρ | Pearson r | RMSE | MAE | Top-10% Enrich | NDCG@100 |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `RandomBaseline` | `none` | `val_single` (`k=1`) | 54 | **-0.1949** | -0.2468 | 0.7470 | 0.5488 | 0.00x | 0.7077 |
| `RandomBaseline` | `none` | `blind_multi_all` (`k=2`) | 9,713 | **0.0034** | -0.0054 | 0.9427 | 0.6222 | 0.85x | 0.1352 |
| `AdditiveSingleMutant` | `single_deltas` | `val_single` (`k=1`) | 54 | **N/A** | N/A | 0.5531 | 0.4023 | 0.00x | 0.7093 |
| `AdditiveSingleMutant` | `single_deltas` | `blind_multi_all` (`k=2`) | 9,713 | **0.6515** | 0.6226 | 0.7024 | 0.5164 | 5.41x | 0.5969 |
| `Ridge` | `mutation_features` | `val_single` (`k=1`) | 54 | **0.1406** | 0.1959 | 0.5462 | 0.4112 | 1.50x | 0.8154 |
| `Ridge` | `mutation_features` | `blind_multi_all` (`k=2`) | 9,713 | **0.1787** | 0.2026 | 0.8050 | 0.5797 | 2.41x | 0.2500 |
| `RandomForest` | `mutation_features` | `val_single` (`k=1`) | 54 | **0.1807** | 0.3560 | 0.5246 | 0.4026 | 1.50x | 0.8211 |
| `RandomForest` | `mutation_features` | `blind_multi_all` (`k=2`) | 9,713 | **0.2031** | 0.2203 | 0.8293 | 0.6088 | 2.18x | 0.2378 |
| `HistGradientBoosting` | `mutation_features` | `val_single` (`k=1`) | 54 | **0.2259** | 0.2862 | 0.5540 | 0.4191 | 1.50x | 0.8665 |
| `HistGradientBoosting` | `mutation_features` | `blind_multi_all` (`k=2`) | 9,713 | **0.1870** | 0.2027 | 0.8518 | 0.6284 | 2.00x | 0.2795 |
| `TabularBootstrapSurrogate` | `sub_pos_blosum` | `val_single` (`k=1`) | 54 | **0.5913** | 0.4696 | 0.5145 | 0.3196 | 4.50x | 0.8452 |
| `TabularBootstrapSurrogate` | `sub_pos_blosum` | `blind_multi_all` (`k=2`) | 9,713 | **0.6476** | 0.5771 | 0.6697 | 0.4401 | 4.71x | 0.5322 |
| `PLMClosedLoopSurrogate` | `esm2_lora_cond_llr_boot` | `val_single` (`k=1`) | 54 | **0.6764** | 0.5916 | 0.4613 | 0.2929 | 4.50x | 0.8645 |
| `ESM2ZeroShotMasked` | `esm2_masked_llr` | `val_single` (`k=1`) | 54 | **0.3744** | 0.3257 | 4.8656 | 4.1406 | 1.50x | 0.7828 |
| `Ridge` | `esm2_emb_diff` | `val_single` (`k=1`) | 54 | **0.5956** | 0.5899 | 0.4691 | 0.3059 | 4.50x | 0.9159 |
| `RandomForest` | `esm2_emb_diff` | `val_single` (`k=1`) | 54 | **0.4187** | 0.5345 | 0.4698 | 0.3297 | 4.50x | 0.9095 |
| `HistGradientBoosting` | `esm2_emb_diff` | `val_single` (`k=1`) | 54 | **0.5251** | 0.5684 | 0.4573 | 0.3231 | 4.50x | 0.9201 |

## 2. External Search Evaluation (`N_eval = 180`, 10 Paired Seeds, Memory-Free vs. Memory-Aware)

| Mode | Surrogate | Algorithm | Memory | Coverage | Measured Top-1 (±CI95) | Measured Archive Mean (±CI95) | Top-5% Hit | Beat Single | Mem Saved | Holm $p$ ($d_z$) |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `unconstrained_de_novo` | `TabularBootstrap` | `greedy` | `True` | 2.0% | 2.0031 ± 0.2913 | 2.0031 ± 0.2913 | 0.0% | 0.0% | 16.5 | N/A |
| `unconstrained_de_novo` | `TabularBootstrap` | `ga` | `True` | 2.0% | 2.1722 ± 0.4732 | 2.1722 ± 0.4732 | 10.0% | 0.0% | 14.7 | N/A |
| `unconstrained_de_novo` | `TabularBootstrap` | `nsga2_memory_free` | `False` | 7.0% | 2.1804 ± 0.7722 | 1.9126 ± 0.4194 | 5.0% | 5.0% | 0.0 | N/A |
| `unconstrained_de_novo` | `TabularBootstrap` | `memory_nsga2` | `True` | 8.0% | 2.1804 ± 0.7722 | 1.8583 ± 0.3389 | 3.3% | 3.3% | 13.1 | N/A |
| `unconstrained_de_novo` | `TabularBootstrap` | `ppo` | `True` | 13.0% | 2.2963 ± 0.6839 | 2.0657 ± 0.6105 | 25.0% | 5.0% | 231.4 | $p=1.12e-03$ ($d_z=6.22$) |
| `unconstrained_de_novo` | `TabularBootstrap` | `adaptive_closed_loop_memory_free` | `False` | 72.0% | 1.8229 ± 0.1011 | 1.4079 ± 0.1416 | 0.0% | 0.0% | 0.0 | $p=2.14e-05$ ($d_z=12.21$) |
| `unconstrained_de_novo` | `TabularBootstrap` | `adaptive_closed_loop` | `True` | 5.0% | 4.4545 ± 0.0000 | 4.4545 ± 0.0000 | 50.0% | 50.0% | 131.8 | **Reference** |
| `blind_library_screening` | `TabularBootstrap` | `greedy` | `True` | 100.0% | 4.6115 ± 0.6280 | 3.0175 ± 0.2171 | 68.0% | 36.0% | 9.6 | $p=4.14e-02$ ($d_z=0.75$) |
| `blind_library_screening` | `TabularBootstrap` | `ga` | `True` | 100.0% | 5.3831 ± 0.9378 | 2.8724 ± 0.1649 | 59.0% | 33.0% | 3.1 | $p=3.60e-03$ ($d_z=1.55$) |
| `blind_library_screening` | `TabularBootstrap` | `nsga2_memory_free` | `False` | 100.0% | 4.4276 ± 0.7810 | 2.7517 ± 0.1935 | 60.0% | 24.0% | 0.0 | $p=3.60e-03$ ($d_z=1.59$) |
| `blind_library_screening` | `TabularBootstrap` | `memory_nsga2` | `True` | 100.0% | 5.3822 ± 1.2495 | 2.8078 ± 0.2368 | 55.0% | 27.0% | 1.9 | $p=6.99e-03$ ($d_z=1.24$) |
| `blind_library_screening` | `TabularBootstrap` | `ppo` | `True` | 100.0% | 4.6577 ± 1.0854 | 2.3526 ± 0.3113 | 38.0% | 14.0% | 243.1 | $p=1.43e-03$ ($d_z=1.86$) |
| `blind_library_screening` | `TabularBootstrap` | `adaptive_closed_loop_memory_free` | `False` | 100.0% | 4.9674 ± 1.6079 | 2.5840 ± 0.2560 | 46.0% | 16.0% | 0.0 | $p=3.61e-03$ ($d_z=1.47$) |
| `blind_library_screening` | `TabularBootstrap` | `adaptive_closed_loop` | `True` | 100.0% | 5.5432 ± 0.2436 | 3.2798 ± 0.1164 | 75.0% | 49.0% | 12.7 | **Reference** |
| `blind_library_screening` | `PLMClosedLoop` | `greedy` | `True` | 100.0% | 6.1586 ± 1.0416 | 3.1931 ± 0.2249 | 66.0% | 36.0% | 8.2 | $p=3.84e-01$ ($d_z=0.45$) |
| `blind_library_screening` | `PLMClosedLoop` | `ga` | `True` | 100.0% | 5.6737 ± 1.5261 | 3.1331 ± 0.4063 | 69.0% | 31.0% | 3.1 | $p=3.84e-01$ ($d_z=0.34$) |
| `blind_library_screening` | `PLMClosedLoop` | `nsga2_memory_free` | `False` | 100.0% | 5.6817 ± 1.4998 | 2.8879 ± 0.2252 | 60.0% | 23.0% | 0.0 | $p=3.04e-03$ ($d_z=1.57$) |
| `blind_library_screening` | `PLMClosedLoop` | `memory_nsga2` | `True` | 100.0% | 4.3833 ± 0.8873 | 2.4011 ± 0.2850 | 40.0% | 13.0% | 1.9 | $p=6.96e-04$ ($d_z=2.00$) |
| `blind_library_screening` | `PLMClosedLoop` | `ppo` | `True` | 100.0% | 5.1048 ± 0.6188 | 2.3346 ± 0.2453 | 34.0% | 16.0% | 244.2 | $p=6.40e-05$ ($d_z=2.77$) |
| `blind_library_screening` | `PLMClosedLoop` | `adaptive_closed_loop_memory_free` | `False` | 100.0% | 5.8216 ± 1.7696 | 2.7526 ± 0.3180 | 49.0% | 21.0% | 0.0 | $p=2.10e-02$ ($d_z=1.10$) |
| `blind_library_screening` | `PLMClosedLoop` | `adaptive_closed_loop` | `True` | 100.0% | 5.2750 ± 0.0000 | 3.3649 ± 0.0728 | 71.0% | 53.0% | 13.3 | **Reference** |

## 3. Key Findings, Negative Results & Limitations (Phase 10.6)
- **Zero-Tuning Surrogate Transfer**: On `YAP1_HUMAN_Araya_2012` (WW domain, completely unrelated fold to prior GFP/GB1/TEM-1/BRCA1/p53 targets), `PLMClosedLoopSurrogate` transfers with **0.6764** `val_single` Spearman $\rho$ and **0.6676** blind double-mutant Spearman $\rho$ (N=1,500), outperforming `TabularBootstrapSurrogate` (`0.6562`), `Ridge(esm2_emb_diff)` (`0.5934`), and `ESM2ZeroShotMasked` (`0.4799`). Across all `9,713` blind doubles, `AdditiveSingleMutant` (`0.6515`) and `TabularBootstrapSurrogate` (`0.6476`) remain highly competitive.
- **Blind Library Search & Memory Impact**: In `blind_library_screening`, `adaptive_closed_loop` (`enable_memory=True`) achieves the highest archive mean under both `TabularBootstrap` (`3.2798 ± 0.1164`, beating all 6 baselines at $p_{\text{holm}} \le 0.041$) and `PLMClosedLoop` (`3.3649 ± 0.0728`), outperforming `adaptive_closed_loop_memory_free` (`2.5840` Tabular, `2.7526` PLM) by **+0.61–0.70** archive mean.
- **Negative Finding 1 — Unconstrained De Novo Sparsity & Early Convergence**: In `unconstrained_de_novo`, exact-match coverage is sparse (`2%`–`13%`, except `adaptive_closed_loop_memory_free` at `72%` with low fitness `1.4079`), and memory-enabled `adaptive_closed_loop` triggered early hypervolume patience convergence (`34.2` mean unique evals out of `180`).
- **Negative Finding 2 — PPO & Cache-Only NSGA-II**: `ppo` (`2.3526` Tabular, `2.3346` PLM) underperforms evolutionary baselines despite `~243` cache hits, and `memory_nsga2` (cache-only) shows no consistent advantage over `nsga2_memory_free` (`2.8078` vs `2.7517` Tabular; `2.4011` vs `2.8879` PLM), motivating semantic evolutionary memory research (Phase 12).
- **Negative Finding 3 — Weak Uncertainty Calibration on YAP1**: Epistemic uncertainty–error Spearman $\rho$ is modest (`0.14`–`0.17`) on YAP1 blind doubles (`ECE = 0.26–0.35`), motivating dedicated uncertainty intelligence work (Phase 16).
