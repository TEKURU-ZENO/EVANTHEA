# Phase 14 Final Report: Reinforcement Learning & Adaptive Evolution (RLAE)

> [!IMPORTANT]
> **Experimental Fairness, Zero-Leakage & Transfer Protocol**:
> - All trainable RL policies (`hierarchical_sem_rl`, `ppo_pomdp_gru`, `ppo_markov`, `a2c`, `dqn`, `sac_continuous`, `linucb_bandit`) were trained **strictly on development targets (`GFP` and `GB1`, `order <= 1` surrogates only)**.
> - `YAP1_HUMAN_Araya_2012` is evaluated strictly **zero-shot frozen confirmatory** (`confirmatory_zero_shot_frozen`) without fine-tuning, hyperparameter tuning, or held-out label leakage.
> - `blind_library_screening` and `unconstrained_de_novo` are separated across matched budgets (`N_eval = 180` unique evaluations, `20` paired seeds `42..365`).
> - All negative, neutral, and static-baseline-competitive findings are retained verbatim.

## 1. Development-Only Policy Training Curves (GFP + GB1, 32 Episodes)

| Policy | Early Return (Ep 1–8) | Late Return (Ep 25–32) | Train Time (s) |
|---|---:|---:|---:|
| `ppo_markov` | 2.587 | 2.329 | 58.5 |
| `ppo_pomdp_gru` | 2.635 | 3.112 | 31.7 |
| `a2c` | 2.769 | 2.789 | 58.8 |
| `dqn` | 3.159 | 2.767 | 59.4 |
| `sac_continuous` | 3.253 | 2.456 | 59.9 |
| `linucb_bandit` | 3.106 | 3.082 | 33.7 |
| `hierarchical_sem_rl` | 2.779 | 2.350 | 52.1 |

## 2. RLAE Benchmark Matrix — Blind Library Screening

| Target | Transfer Status | Policy | HV (±CI95) | Seed CV | IGD+ | Feasible % | Div | Meas Cov | Meas Func | RL Return | Act Div | Fallbacks | vs Hierarchical SEM-RL Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `a2c` | 8.8178 ± 0.1805 | 0.047 | 0.119 | 83.0% | 0.0424 | 97.2% | 2.989 | 2.13 | 0.12 | 0.00 | $\Delta=+0.0392$, $p=1.00e+00$ ($d_z=0.08$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `dqn` | 9.0213 ± 0.1931 | 0.049 | 0.096 | 85.4% | 0.0378 | 97.3% | 3.192 | 2.18 | 0.28 | 0.00 | $\Delta=-0.1643$, $p=1.00e+00$ ($d_z=-0.25$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `heuristic_adaptive` | 8.7804 ± 0.1387 | 0.036 | 0.108 | 82.6% | 0.0371 | 97.3% | 3.037 | 1.82 | 0.36 | 0.00 | $\Delta=+0.0766$, $p=1.00e+00$ ($d_z=0.19$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `hierarchical_sem_rl` | 8.8570 ± 0.1761 | 0.045 | 0.110 | 85.7% | 0.0429 | 97.2% | 3.039 | 2.33 | 0.25 | 0.00 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `linucb_bandit` | 9.0222 ± 0.1415 | 0.036 | 0.103 | 84.4% | 0.0412 | 97.4% | 3.018 | 2.41 | 0.34 | 0.00 | $\Delta=-0.1652$, $p=1.00e+00$ ($d_z=-0.36$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `phase13_moei` | 8.8178 ± 0.1805 | 0.047 | 0.119 | 83.0% | 0.0424 | 97.2% | 2.989 | 2.13 | 0.12 | 0.00 | $\Delta=+0.0392$, $p=1.00e+00$ ($d_z=0.08$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `ppo_markov` | 8.9236 ± 0.2015 | 0.052 | 0.105 | 84.1% | 0.0428 | 97.0% | 3.001 | 2.28 | 0.13 | 0.00 | $\Delta=-0.0666$, $p=1.00e+00$ ($d_z=-0.14$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `ppo_pomdp_gru` | 8.7561 ± 0.1799 | 0.047 | 0.113 | 84.1% | 0.0417 | 97.2% | 3.109 | 1.92 | 0.37 | 0.00 | $\Delta=+0.1009$, $p=1.00e+00$ ($d_z=0.18$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `sac_continuous` | 8.9427 ± 0.2318 | 0.059 | 0.109 | 85.4% | 0.0366 | 97.5% | 3.052 | 2.10 | 0.12 | 0.00 | $\Delta=-0.0857$, $p=1.00e+00$ ($d_z=-0.15$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `static_moead` | 7.2841 ± 0.1192 | 0.037 | 0.235 | 82.2% | 0.0367 | 96.7% | 2.983 | 1.93 | 0.12 | 0.00 | $\Delta=+1.5729$, $p=6.78e-12$ ($d_z=3.79$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `static_nsga2` | 7.0382 ± 0.1355 | 0.044 | 0.274 | 90.4% | 0.0401 | 97.2% | 2.879 | 2.22 | 0.12 | 0.00 | $\Delta=+1.8188$, $p=6.52e-12$ ($d_z=3.82$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `static_nsga3` | 7.3801 ± 0.1358 | 0.042 | 0.228 | 83.1% | 0.0350 | 96.4% | 2.992 | 2.06 | 0.12 | 0.00 | $\Delta=+1.4768$, $p=1.32e-10$ ($d_z=3.17$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `static_spea2` | 7.3563 ± 0.1448 | 0.045 | 0.233 | 82.8% | 0.0331 | 96.5% | 2.958 | 1.90 | 0.12 | 0.00 | $\Delta=+1.5007$, $p=5.98e-11$ ($d_z=3.34$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `a2c` | 4.0144 ± 0.1790 | 0.102 | 0.122 | 100.0% | 0.0080 | 96.3% | 0.405 | 1.59 | 0.12 | 0.00 | $\Delta=+0.4266$, $p=4.51e-01$ ($d_z=0.44$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `dqn` | 4.9278 ± 0.3238 | 0.150 | 0.075 | 100.0% | 0.0080 | 95.8% | 0.676 | 2.47 | 0.29 | 0.00 | $\Delta=-0.4869$, $p=4.51e-01$ ($d_z=-0.42$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `heuristic_adaptive` | 4.3314 ± 0.2893 | 0.152 | 0.108 | 100.0% | 0.0080 | 96.6% | 0.569 | 1.97 | 0.16 | 0.00 | $\Delta=+0.1096$, $p=9.14e-01$ ($d_z=0.10$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `hierarchical_sem_rl` | 4.4410 ± 0.3021 | 0.155 | 0.105 | 100.0% | 0.0080 | 96.3% | 0.557 | 2.00 | 0.31 | 0.00 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `linucb_bandit` | 4.6264 ± 0.3277 | 0.162 | 0.094 | 100.0% | 0.0080 | 96.8% | 0.595 | 2.33 | 0.30 | 0.00 | $\Delta=-0.1854$, $p=9.14e-01$ ($d_z=-0.17$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `phase13_moei` | 4.0144 ± 0.1790 | 0.102 | 0.122 | 100.0% | 0.0080 | 96.3% | 0.405 | 1.59 | 0.12 | 0.00 | $\Delta=+0.4266$, $p=4.51e-01$ ($d_z=0.44$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `ppo_markov` | 3.9745 ± 0.1547 | 0.089 | 0.127 | 100.0% | 0.0080 | 96.3% | 0.573 | 1.51 | 0.34 | 0.00 | $\Delta=+0.4665$, $p=9.50e-02$ ($d_z=0.62$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `ppo_pomdp_gru` | 4.1735 ± 0.1796 | 0.098 | 0.114 | 100.0% | 0.0080 | 96.3% | 0.464 | 1.81 | 0.24 | 0.00 | $\Delta=+0.2675$, $p=7.35e-01$ ($d_z=0.27$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `sac_continuous` | 4.0513 ± 0.2297 | 0.129 | 0.122 | 100.0% | 0.0080 | 96.2% | 0.417 | 1.63 | 0.12 | 0.00 | $\Delta=+0.3896$, $p=4.51e-01$ ($d_z=0.37$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `static_moead` | 3.2021 ± 0.3275 | 0.233 | 0.323 | 100.0% | 0.0065 | 92.2% | 0.637 | 2.08 | 0.11 | 0.00 | $\Delta=+1.2389$, $p=8.36e-05$ ($d_z=1.35$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `static_nsga2` | 2.6091 ± 0.2452 | 0.214 | 0.367 | 100.0% | 0.0082 | 90.2% | 0.029 | 1.26 | 0.12 | 0.00 | $\Delta=+1.8319$, $p=1.75e-07$ ($d_z=2.10$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `static_nsga3` | 2.9228 ± 0.2694 | 0.210 | 0.336 | 100.0% | 0.0077 | 92.3% | 0.391 | 1.74 | 0.11 | 0.00 | $\Delta=+1.5182$, $p=8.02e-06$ ($d_z=1.62$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `static_spea2` | 3.0551 ± 0.3389 | 0.253 | 0.334 | 100.0% | 0.0078 | 91.2% | 0.390 | 1.89 | 0.12 | 0.00 | $\Delta=+1.3859$, $p=3.02e-04$ ($d_z=1.21$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `a2c` | 5.5728 ± 0.1373 | 0.056 | 0.059 | 100.0% | 0.0071 | 98.5% | 1.730 | 2.74 | 0.12 | 0.00 | $\Delta=+0.1020$, $p=1.00e+00$ ($d_z=0.24$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `dqn` | 5.8827 ± 0.1427 | 0.055 | 0.048 | 100.0% | 0.0070 | 97.9% | 1.930 | 2.98 | 0.25 | 0.00 | $\Delta=-0.2078$, $p=2.39e-01$ ($d_z=-0.53$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `heuristic_adaptive` | 5.5304 ± 0.1238 | 0.051 | 0.062 | 100.0% | 0.0070 | 97.9% | 1.728 | 2.69 | 0.12 | 0.00 | $\Delta=+0.1444$, $p=7.62e-01$ ($d_z=0.38$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `hierarchical_sem_rl` | 5.6748 ± 0.1309 | 0.053 | 0.055 | 100.0% | 0.0070 | 98.4% | 1.712 | 2.81 | 0.24 | 0.00 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `linucb_bandit` | 5.6881 ± 0.1239 | 0.050 | 0.056 | 100.0% | 0.0070 | 98.4% | 1.747 | 2.88 | 0.42 | 0.00 | $\Delta=-0.0133$, $p=1.00e+00$ ($d_z=-0.04$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `phase13_moei` | 5.5728 ± 0.1373 | 0.056 | 0.059 | 100.0% | 0.0071 | 98.5% | 1.730 | 2.74 | 0.12 | 0.00 | $\Delta=+0.1020$, $p=1.00e+00$ ($d_z=0.24$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `ppo_markov` | 5.6943 ± 0.1308 | 0.052 | 0.056 | 100.0% | 0.0070 | 98.2% | 1.719 | 2.81 | 0.25 | 0.00 | $\Delta=-0.0195$, $p=1.00e+00$ ($d_z=-0.06$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `ppo_pomdp_gru` | 5.6016 ± 0.1326 | 0.054 | 0.057 | 100.0% | 0.0071 | 98.5% | 1.743 | 2.82 | 0.24 | 0.00 | $\Delta=+0.0732$, $p=1.00e+00$ ($d_z=0.19$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `sac_continuous` | 5.5374 ± 0.1439 | 0.059 | 0.060 | 100.0% | 0.0071 | 98.5% | 1.716 | 2.71 | 0.12 | 0.00 | $\Delta=+0.1374$, $p=8.00e-01$ ($d_z=0.35$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `static_moead` | 3.9360 ± 0.1255 | 0.073 | 0.212 | 100.0% | 0.0055 | 97.5% | 1.948 | 2.26 | 0.11 | 0.00 | $\Delta=+1.7388$, $p=6.90e-14$ ($d_z=4.86$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `static_nsga2` | 3.5148 ± 0.1157 | 0.075 | 0.238 | 100.0% | 0.0071 | 95.0% | 1.610 | 1.70 | 0.12 | 0.00 | $\Delta=+2.1600$, $p=7.68e-15$ ($d_z=5.51$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `static_nsga3` | 3.8451 ± 0.1051 | 0.062 | 0.213 | 100.0% | 0.0064 | 98.0% | 1.899 | 2.14 | 0.12 | 0.00 | $\Delta=+1.8297$, $p=2.47e-15$ ($d_z=5.88$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `static_spea2` | 3.8135 ± 0.1171 | 0.070 | 0.216 | 100.0% | 0.0064 | 97.7% | 1.885 | 2.11 | 0.12 | 0.00 | $\Delta=+1.8613$, $p=1.12e-13$ ($d_z=4.71$) |

## 3. RLAE Benchmark Matrix — Unconstrained De Novo Discovery (Separated Track)

| Target | Transfer Status | Policy | HV (±CI95) | Seed CV | IGD+ | Feasible % | Div | Meas Cov | Meas Func | RL Return | Act Div | Fallbacks | vs Hierarchical SEM-RL Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `a2c` | 6.5546 ± 0.1359 | 0.047 | 0.130 | 98.0% | 0.0236 | 0.0% | N/A | 4.23 | 0.11 | 0.00 | $\Delta=-0.0042$, $p=1.00e+00$ ($d_z=-0.01$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `dqn` | 6.3149 ± 0.1152 | 0.042 | 0.144 | 98.6% | 0.0237 | 0.0% | N/A | 4.17 | 0.25 | 0.00 | $\Delta=+0.2355$, $p=9.22e-02$ ($d_z=0.61$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `heuristic_adaptive` | 6.5058 ± 0.1556 | 0.055 | 0.135 | 98.9% | 0.0228 | 0.0% | N/A | 4.17 | 0.46 | 0.00 | $\Delta=+0.0446$, $p=1.00e+00$ ($d_z=0.10$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `hierarchical_sem_rl` | 6.5504 ± 0.1236 | 0.043 | 0.122 | 96.5% | 0.0246 | 0.0% | N/A | 4.29 | 0.30 | 0.00 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `linucb_bandit` | 6.7177 ± 0.1310 | 0.044 | 0.111 | 98.1% | 0.0244 | 0.0% | N/A | 4.03 | 0.45 | 0.00 | $\Delta=-0.1673$, $p=6.27e-01$ ($d_z=-0.38$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `phase13_moei` | 6.5546 ± 0.1359 | 0.047 | 0.130 | 98.0% | 0.0236 | 0.0% | N/A | 4.23 | 0.11 | 0.00 | $\Delta=-0.0042$, $p=1.00e+00$ ($d_z=-0.01$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `ppo_markov` | 6.5527 ± 0.1429 | 0.050 | 0.129 | 99.0% | 0.0237 | 0.0% | N/A | 4.40 | 0.16 | 0.00 | $\Delta=-0.0023$, $p=1.00e+00$ ($d_z=-0.01$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `ppo_pomdp_gru` | 6.8216 ± 0.1982 | 0.066 | 0.114 | 96.8% | 0.0253 | 0.0% | N/A | 4.69 | 0.33 | 0.00 | $\Delta=-0.2712$, $p=6.25e-02$ ($d_z=-0.66$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development_in_distribution` | `sac_continuous` | 6.6784 ± 0.1791 | 0.061 | 0.118 | 98.4% | 0.0245 | 0.0% | N/A | 4.49 | 0.11 | 0.00 | $\Delta=-0.1280$, $p=1.00e+00$ ($d_z=-0.23$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `static_moead` | 5.4294 ± 0.1095 | 0.046 | 0.272 | 98.6% | 0.0198 | 0.2% | 3.248 | 4.80 | 0.12 | 0.00 | $\Delta=+1.1210$, $p=5.95e-10$ ($d_z=2.96$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `static_nsga2` | 5.3915 ± 0.1587 | 0.067 | 0.320 | 99.2% | 0.0228 | 0.0% | N/A | 5.01 | 0.12 | 0.00 | $\Delta=+1.1589$, $p=1.42e-08$ ($d_z=2.42$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `static_nsga3` | 5.4542 ± 0.1485 | 0.062 | 0.303 | 98.9% | 0.0208 | 0.0% | N/A | 4.92 | 0.12 | 0.00 | $\Delta=+1.0962$, $p=1.42e-08$ ($d_z=2.42$) |
| `GFP_AEQVI_Sarkisyan_2016` | `static_or_heuristic` | `static_spea2` | 5.2679 ± 0.1658 | 0.072 | 0.347 | 99.4% | 0.0199 | 0.6% | 3.728 | 4.75 | 0.12 | 0.00 | $\Delta=+1.2825$, $p=5.99e-10$ ($d_z=2.94$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `a2c` | 5.8411 ± 0.5002 | 0.195 | 0.156 | 99.8% | 0.0108 | 11.1% | 1.206 | 3.03 | 0.11 | 0.00 | $\Delta=-0.3718$, $p=1.00e+00$ ($d_z=-0.31$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `dqn` | 5.3200 ± 0.3880 | 0.166 | 0.187 | 99.9% | 0.0098 | 8.9% | 1.187 | 2.42 | 0.28 | 0.00 | $\Delta=+0.1493$, $p=1.00e+00$ ($d_z=0.13$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `heuristic_adaptive` | 5.9019 ± 0.5346 | 0.207 | 0.160 | 99.9% | 0.0101 | 9.8% | 1.155 | 3.15 | 0.14 | 0.00 | $\Delta=-0.4326$, $p=4.26e-01$ ($d_z=-0.45$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `hierarchical_sem_rl` | 5.4693 ± 0.3815 | 0.159 | 0.155 | 99.8% | 0.0114 | 10.4% | 1.298 | 2.74 | 0.22 | 0.00 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `linucb_bandit` | 5.8788 ± 0.5825 | 0.226 | 0.154 | 100.0% | 0.0097 | 7.0% | 1.295 | 3.15 | 0.37 | 0.00 | $\Delta=-0.4095$, $p=1.00e+00$ ($d_z=-0.30$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `phase13_moei` | 5.8411 ± 0.5002 | 0.195 | 0.156 | 99.8% | 0.0108 | 11.1% | 1.206 | 3.03 | 0.11 | 0.00 | $\Delta=-0.3718$, $p=1.00e+00$ ($d_z=-0.31$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `ppo_markov` | 5.7298 ± 0.4894 | 0.195 | 0.164 | 99.9% | 0.0106 | 8.6% | 1.157 | 2.97 | 0.31 | 0.00 | $\Delta=-0.2605$, $p=1.00e+00$ ($d_z=-0.27$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `ppo_pomdp_gru` | 5.3352 ± 0.4712 | 0.202 | 0.170 | 99.8% | 0.0116 | 11.1% | 1.307 | 2.46 | 0.25 | 0.00 | $\Delta=+0.1341$, $p=1.00e+00$ ($d_z=0.12$) |
| `SPG1_STRSG_Olson_2014` | `development_in_distribution` | `sac_continuous` | 5.9357 ± 0.4587 | 0.176 | 0.158 | 99.9% | 0.0112 | 10.7% | 1.280 | 3.29 | 0.11 | 0.00 | $\Delta=-0.4664$, $p=4.26e-01$ ($d_z=-0.46$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `static_moead` | 3.5064 ± 0.4051 | 0.264 | 0.447 | 100.0% | 0.0084 | 20.1% | 0.504 | 2.47 | 0.12 | 0.00 | $\Delta=+1.9629$, $p=7.69e-06$ ($d_z=1.62$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `static_nsga2` | 3.6392 ± 0.4502 | 0.282 | 0.448 | 100.0% | 0.0093 | 25.4% | 0.360 | 2.67 | 0.12 | 0.00 | $\Delta=+1.8301$, $p=2.90e-04$ ($d_z=1.21$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `static_nsga3` | 3.6693 ± 0.2860 | 0.178 | 0.413 | 100.0% | 0.0086 | 23.3% | 0.482 | 2.75 | 0.12 | 0.00 | $\Delta=+1.8000$, $p=1.34e-05$ ($d_z=1.55$) |
| `SPG1_STRSG_Olson_2014` | `static_or_heuristic` | `static_spea2` | 3.5282 ± 0.3392 | 0.219 | 0.449 | 100.0% | 0.0081 | 27.9% | 0.270 | 2.52 | 0.12 | 0.00 | $\Delta=+1.9412$, $p=5.36e-06$ ($d_z=1.67$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `a2c` | 9.0464 ± 0.4336 | 0.109 | 0.191 | 99.9% | 0.0090 | 1.2% | 2.005 | 6.65 | 0.11 | 0.00 | $\Delta=-0.2411$, $p=1.00e+00$ ($d_z=-0.18$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `dqn` | 8.9556 ± 0.3888 | 0.099 | 0.196 | 100.0% | 0.0083 | 2.4% | 1.736 | 6.45 | 0.23 | 0.00 | $\Delta=-0.1503$, $p=1.00e+00$ ($d_z=-0.11$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `heuristic_adaptive` | 8.9104 ± 0.5039 | 0.129 | 0.205 | 99.9% | 0.0087 | 1.7% | 1.044 | 6.59 | 0.11 | 0.00 | $\Delta=-0.1051$, $p=1.00e+00$ ($d_z=-0.09$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `hierarchical_sem_rl` | 8.8053 ± 0.5918 | 0.153 | 0.216 | 99.9% | 0.0094 | 0.5% | 1.749 | 6.25 | 0.22 | 0.00 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `linucb_bandit` | 8.5162 ± 0.3094 | 0.083 | 0.239 | 99.9% | 0.0095 | 0.2% | 0.832 | 5.73 | 0.32 | 0.00 | $\Delta=+0.2891$, $p=1.00e+00$ ($d_z=0.25$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `phase13_moei` | 9.0464 ± 0.4336 | 0.109 | 0.191 | 99.9% | 0.0090 | 1.2% | 2.005 | 6.65 | 0.11 | 0.00 | $\Delta=-0.2411$, $p=1.00e+00$ ($d_z=-0.18$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `ppo_markov` | 8.5261 ± 0.5682 | 0.152 | 0.235 | 100.0% | 0.0091 | 1.6% | 2.029 | 5.94 | 0.24 | 0.00 | $\Delta=+0.2792$, $p=1.00e+00$ ($d_z=0.29$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `ppo_pomdp_gru` | 8.5006 ± 0.5046 | 0.135 | 0.224 | 99.9% | 0.0095 | 2.4% | 1.865 | 5.96 | 0.22 | 0.00 | $\Delta=+0.3047$, $p=1.00e+00$ ($d_z=0.23$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_zero_shot_frozen` | `sac_continuous` | 8.6848 ± 0.4301 | 0.113 | 0.237 | 100.0% | 0.0095 | 1.3% | 2.188 | 6.12 | 0.11 | 0.00 | $\Delta=+0.1205$, $p=1.00e+00$ ($d_z=0.06$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `static_moead` | 4.3882 ± 0.4833 | 0.251 | 0.642 | 100.0% | 0.0078 | 1.6% | 0.806 | 4.30 | 0.12 | 0.00 | $\Delta=+4.4171$, $p=4.90e-10$ ($d_z=2.97$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `static_nsga2` | 4.3737 ± 0.4695 | 0.245 | 0.674 | 100.0% | 0.0088 | 2.6% | 1.422 | 4.33 | 0.12 | 0.00 | $\Delta=+4.4316$, $p=3.45e-08$ ($d_z=2.28$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `static_nsga3` | 4.2917 ± 0.4023 | 0.214 | 0.656 | 100.0% | 0.0081 | 3.2% | 1.111 | 4.15 | 0.11 | 0.00 | $\Delta=+4.5136$, $p=9.05e-10$ ($d_z=2.85$) |
| `YAP1_HUMAN_Araya_2012` | `static_or_heuristic` | `static_spea2` | 4.1724 ± 0.3301 | 0.181 | 0.674 | 99.9% | 0.0077 | 2.2% | 2.359 | 3.94 | 0.12 | 0.00 | $\Delta=+4.6329$, $p=1.12e-10$ ($d_z=3.25$) |

## 4. Controlled Ablations (Memory, POMDP History, Hierarchy & Reward) — Blind Screening

| Target | Role | Ablation Condition | HV (±CI95) | Seed CV | IGD+ | Feasible % | Div | Meas Cov | RL Return | vs Hierarchical SEM-RL Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `flat_ppo_no_hierarchy` | 8.7561 ± 0.1799 | 0.047 | 0.137 | 84.1% | 0.0417 | 97.2% | 1.92 | $\Delta=+0.1009$, $p=1.00e+00$ ($d_z=0.18$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `heuristic_adaptive` | 8.7804 ± 0.1387 | 0.036 | 0.131 | 82.6% | 0.0371 | 97.3% | 1.82 | $\Delta=+0.0766$, $p=1.00e+00$ ($d_z=0.19$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `hierarchical_sem_rl` | 8.8570 ± 0.1761 | 0.045 | 0.134 | 85.7% | 0.0429 | 97.2% | 2.33 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `hv_only_reward_hacking_check` | 8.7508 ± 0.1886 | 0.049 | 0.139 | 84.2% | 0.0369 | 97.8% | 1.55 | $\Delta=+0.1062$, $p=1.00e+00$ ($d_z=0.21$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `markov_no_pomdp_history` | 8.9236 ± 0.2015 | 0.052 | 0.125 | 84.1% | 0.0428 | 97.0% | 2.28 | $\Delta=-0.0666$, $p=1.00e+00$ ($d_z=-0.14$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `memory_free_rl` | 7.3768 ± 0.1794 | 0.056 | 0.245 | 83.5% | 0.0346 | 96.5% | 1.90 | $\Delta=+1.4802$, $p=1.52e-08$ ($d_z=2.41$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `randomized_memory_rl` | 8.7739 ± 0.2096 | 0.054 | 0.146 | 82.3% | 0.0387 | 97.6% | 1.95 | $\Delta=+0.0830$, $p=1.00e+00$ ($d_z=0.13$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `raw_unnormalized_reward_rl` | 8.9125 ± 0.1974 | 0.051 | 0.130 | 84.4% | 0.0433 | 97.4% | 3.11 | $\Delta=-0.0555$, $p=1.00e+00$ ($d_z=-0.09$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `shuffled_memory_rl` | 8.7346 ± 0.1891 | 0.049 | 0.154 | 81.7% | 0.0370 | 97.6% | 1.77 | $\Delta=+0.1223$, $p=1.00e+00$ ($d_z=0.22$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `sparse_reward_rl` | 8.9209 ± 0.1886 | 0.048 | 0.132 | 83.9% | 0.0426 | 98.0% | 1.79 | $\Delta=-0.0640$, $p=1.00e+00$ ($d_z=-0.11$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `static_moei` | 8.8178 ± 0.1805 | 0.047 | 0.143 | 83.0% | 0.0424 | 97.2% | 2.13 | $\Delta=+0.0392$, $p=1.00e+00$ ($d_z=0.08$) |
| `SPG1_STRSG_Olson_2014` | `development` | `flat_ppo_no_hierarchy` | 4.1735 ± 0.1796 | 0.098 | 0.167 | 100.0% | 0.0080 | 96.3% | 1.81 | $\Delta=+0.2675$, $p=1.00e+00$ ($d_z=0.27$) |
| `SPG1_STRSG_Olson_2014` | `development` | `heuristic_adaptive` | 4.3314 ± 0.2893 | 0.152 | 0.159 | 100.0% | 0.0080 | 96.6% | 1.97 | $\Delta=+0.1096$, $p=1.00e+00$ ($d_z=0.10$) |
| `SPG1_STRSG_Olson_2014` | `development` | `hierarchical_sem_rl` | 4.4410 ± 0.3021 | 0.155 | 0.153 | 100.0% | 0.0080 | 96.3% | 2.00 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development` | `hv_only_reward_hacking_check` | 4.1698 ± 0.1586 | 0.087 | 0.173 | 100.0% | 0.0076 | 96.1% | 1.18 | $\Delta=+0.2711$, $p=7.99e-01$ ($d_z=0.35$) |
| `SPG1_STRSG_Olson_2014` | `development` | `markov_no_pomdp_history` | 3.9745 ± 0.1547 | 0.089 | 0.191 | 100.0% | 0.0080 | 96.3% | 1.51 | $\Delta=+0.4665$, $p=9.50e-02$ ($d_z=0.62$) |
| `SPG1_STRSG_Olson_2014` | `development` | `memory_free_rl` | 2.7904 ± 0.2686 | 0.220 | 0.409 | 100.0% | 0.0076 | 90.9% | 1.55 | $\Delta=+1.6506$, $p=1.45e-07$ ($d_z=2.10$) |
| `SPG1_STRSG_Olson_2014` | `development` | `randomized_memory_rl` | 4.2737 ± 0.3919 | 0.209 | 0.181 | 100.0% | 0.0079 | 96.5% | 1.84 | $\Delta=+0.1672$, $p=1.00e+00$ ($d_z=0.18$) |
| `SPG1_STRSG_Olson_2014` | `development` | `raw_unnormalized_reward_rl` | 4.2311 ± 0.2425 | 0.131 | 0.161 | 100.0% | 0.0082 | 96.6% | 2.86 | $\Delta=+0.2098$, $p=1.00e+00$ ($d_z=0.25$) |
| `SPG1_STRSG_Olson_2014` | `development` | `shuffled_memory_rl` | 3.6834 ± 0.2729 | 0.169 | 0.232 | 100.0% | 0.0080 | 95.4% | 1.07 | $\Delta=+0.7576$, $p=2.66e-02$ ($d_z=0.76$) |
| `SPG1_STRSG_Olson_2014` | `development` | `sparse_reward_rl` | 4.2325 ± 0.2396 | 0.129 | 0.165 | 100.0% | 0.0080 | 96.4% | 0.85 | $\Delta=+0.2084$, $p=1.00e+00$ ($d_z=0.25$) |
| `SPG1_STRSG_Olson_2014` | `development` | `static_moei` | 4.0144 ± 0.1790 | 0.102 | 0.183 | 100.0% | 0.0080 | 96.3% | 1.59 | $\Delta=+0.4266$, $p=4.51e-01$ ($d_z=0.44$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `flat_ppo_no_hierarchy` | 5.6016 ± 0.1326 | 0.054 | 0.095 | 100.0% | 0.0071 | 98.5% | 2.82 | $\Delta=+0.0732$, $p=1.00e+00$ ($d_z=0.19$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `heuristic_adaptive` | 5.5304 ± 0.1238 | 0.051 | 0.101 | 100.0% | 0.0070 | 97.9% | 2.69 | $\Delta=+0.1444$, $p=7.62e-01$ ($d_z=0.38$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `hierarchical_sem_rl` | 5.6748 ± 0.1309 | 0.053 | 0.092 | 100.0% | 0.0070 | 98.4% | 2.81 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `hv_only_reward_hacking_check` | 5.5519 ± 0.1056 | 0.043 | 0.100 | 100.0% | 0.0067 | 98.3% | 1.90 | $\Delta=+0.1229$, $p=9.57e-01$ ($d_z=0.33$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `markov_no_pomdp_history` | 5.6943 ± 0.1308 | 0.052 | 0.093 | 100.0% | 0.0070 | 98.2% | 2.81 | $\Delta=-0.0195$, $p=1.00e+00$ ($d_z=-0.06$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `memory_free_rl` | 3.9206 ± 0.1241 | 0.072 | 0.237 | 100.0% | 0.0062 | 95.6% | 2.25 | $\Delta=+1.7542$, $p=9.72e-13$ ($d_z=4.21$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `randomized_memory_rl` | 5.2962 ± 0.1501 | 0.065 | 0.126 | 100.0% | 0.0069 | 98.1% | 2.51 | $\Delta=+0.3787$, $p=1.68e-03$ ($d_z=1.02$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `raw_unnormalized_reward_rl` | 5.6028 ± 0.0895 | 0.036 | 0.097 | 100.0% | 0.0071 | 98.6% | 4.40 | $\Delta=+0.0720$, $p=1.00e+00$ ($d_z=0.20$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `shuffled_memory_rl` | 4.8958 ± 0.1587 | 0.074 | 0.164 | 100.0% | 0.0070 | 97.5% | 1.91 | $\Delta=+0.7790$, $p=3.13e-05$ ($d_z=1.44$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `sparse_reward_rl` | 5.5766 ± 0.1254 | 0.051 | 0.098 | 100.0% | 0.0070 | 98.1% | 1.12 | $\Delta=+0.0982$, $p=1.00e+00$ ($d_z=0.24$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `static_moei` | 5.5728 ± 0.1373 | 0.056 | 0.098 | 100.0% | 0.0071 | 98.5% | 2.74 | $\Delta=+0.1020$, $p=1.00e+00$ ($d_z=0.24$) |

## 5. Controlled Ablations (Memory, POMDP History, Hierarchy & Reward) — Unconstrained De Novo

| Target | Role | Ablation Condition | HV (±CI95) | Seed CV | IGD+ | Feasible % | Div | Meas Cov | RL Return | vs Hierarchical SEM-RL Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `flat_ppo_no_hierarchy` | 6.7060 ± 0.1195 | 0.041 | 0.136 | 96.8% | 0.0259 | 0.3% | 4.72 | $\Delta=-0.0489$, $p=1.00e+00$ ($d_z=-0.11$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `heuristic_adaptive` | 6.4825 ± 0.1122 | 0.040 | 0.163 | 98.8% | 0.0223 | 0.1% | 4.28 | $\Delta=+0.1745$, $p=6.11e-01$ ($d_z=0.38$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `hierarchical_sem_rl` | 6.6570 ± 0.1966 | 0.067 | 0.134 | 96.7% | 0.0250 | 0.0% | 4.58 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `hv_only_reward_hacking_check` | 6.7150 ± 0.1897 | 0.064 | 0.136 | 98.0% | 0.0198 | 0.0% | 2.85 | $\Delta=-0.0580$, $p=1.00e+00$ ($d_z=-0.11$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `markov_no_pomdp_history` | 6.4583 ± 0.1097 | 0.039 | 0.166 | 98.9% | 0.0242 | 0.0% | 4.42 | $\Delta=+0.1987$, $p=4.11e-01$ ($d_z=0.45$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `memory_free_rl` | 4.4749 ± 0.0823 | 0.042 | 0.472 | 100.0% | 0.0179 | 0.5% | 3.67 | $\Delta=+2.1821$, $p=1.02e-12$ ($d_z=4.19$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `randomized_memory_rl` | 6.2944 ± 0.1453 | 0.053 | 0.191 | 97.2% | 0.0234 | 0.1% | 4.14 | $\Delta=+0.3626$, $p=1.85e-02$ ($d_z=0.79$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `raw_unnormalized_reward_rl` | 6.6734 ± 0.1932 | 0.066 | 0.150 | 97.7% | 0.0247 | 0.0% | 6.20 | $\Delta=-0.0164$, $p=1.00e+00$ ($d_z=-0.03$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `shuffled_memory_rl` | 6.2500 ± 0.1608 | 0.059 | 0.196 | 98.7% | 0.0222 | 0.0% | 4.18 | $\Delta=+0.4070$, $p=1.67e-02$ ($d_z=0.81$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `sparse_reward_rl` | 6.6750 ± 0.1872 | 0.064 | 0.142 | 97.5% | 0.0254 | 0.0% | 1.34 | $\Delta=-0.0180$, $p=1.00e+00$ ($d_z=-0.04$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `static_moei` | 6.5644 ± 0.1294 | 0.045 | 0.154 | 98.1% | 0.0234 | 0.1% | 4.42 | $\Delta=+0.0926$, $p=1.00e+00$ ($d_z=0.18$) |
| `SPG1_STRSG_Olson_2014` | `development` | `flat_ppo_no_hierarchy` | 5.4784 ± 0.4179 | 0.174 | 0.159 | 99.7% | 0.0117 | 8.9% | 2.62 | $\Delta=-0.1222$, $p=5.70e-01$ ($d_z=-0.13$) |
| `SPG1_STRSG_Olson_2014` | `development` | `heuristic_adaptive` | 6.2364 ± 0.5406 | 0.198 | 0.148 | 99.9% | 0.0100 | 12.3% | 3.41 | $\Delta=-0.8802$, $p=1.97e-02$ ($d_z=-0.75$) |
| `SPG1_STRSG_Olson_2014` | `development` | `hierarchical_sem_rl` | 5.3562 ± 0.3053 | 0.130 | 0.162 | 99.7% | 0.0116 | 9.2% | 2.51 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development` | `hv_only_reward_hacking_check` | 6.3986 ± 0.5065 | 0.181 | 0.132 | 99.8% | 0.0093 | 11.1% | 2.45 | $\Delta=-1.0424$, $p=1.52e-03$ ($d_z=-1.02$) |
| `SPG1_STRSG_Olson_2014` | `development` | `markov_no_pomdp_history` | 5.6842 ± 0.4450 | 0.179 | 0.161 | 99.9% | 0.0104 | 9.4% | 2.82 | $\Delta=-0.3280$, $p=2.28e-01$ ($d_z=-0.45$) |
| `SPG1_STRSG_Olson_2014` | `development` | `memory_free_rl` | 3.4657 ± 0.3676 | 0.242 | 0.445 | 100.0% | 0.0082 | 25.0% | 2.55 | $\Delta=+1.8905$, $p=2.76e-07$ ($d_z=2.01$) |
| `SPG1_STRSG_Olson_2014` | `development` | `randomized_memory_rl` | 4.1456 ± 0.2940 | 0.162 | 0.276 | 99.8% | 0.0111 | 16.4% | 1.68 | $\Delta=+1.2106$, $p=6.89e-05$ ($d_z=1.35$) |
| `SPG1_STRSG_Olson_2014` | `development` | `raw_unnormalized_reward_rl` | 5.7038 ± 0.4704 | 0.188 | 0.159 | 99.9% | 0.0114 | 9.9% | 3.87 | $\Delta=-0.3476$, $p=3.21e-01$ ($d_z=-0.33$) |
| `SPG1_STRSG_Olson_2014` | `development` | `shuffled_memory_rl` | 4.0644 ± 0.3445 | 0.193 | 0.291 | 99.9% | 0.0089 | 16.9% | 1.38 | $\Delta=+1.2918$, $p=4.71e-05$ ($d_z=1.40$) |
| `SPG1_STRSG_Olson_2014` | `development` | `sparse_reward_rl` | 5.6940 ± 0.3222 | 0.129 | 0.152 | 99.9% | 0.0117 | 10.1% | 1.14 | $\Delta=-0.3378$, $p=2.28e-01$ ($d_z=-0.43$) |
| `SPG1_STRSG_Olson_2014` | `development` | `static_moei` | 5.7675 ± 0.3732 | 0.148 | 0.157 | 99.9% | 0.0110 | 8.9% | 3.04 | $\Delta=-0.4113$, $p=2.17e-01$ ($d_z=-0.48$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `flat_ppo_no_hierarchy` | 8.7798 ± 0.5927 | 0.154 | 0.196 | 99.9% | 0.0093 | 1.9% | 6.05 | $\Delta=+0.2723$, $p=1.00e+00$ ($d_z=0.19$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `heuristic_adaptive` | 9.0912 ± 0.4572 | 0.115 | 0.188 | 99.9% | 0.0089 | 2.5% | 6.53 | $\Delta=-0.0391$, $p=1.00e+00$ ($d_z=-0.02$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `hierarchical_sem_rl` | 9.0521 ± 0.4014 | 0.101 | 0.192 | 99.9% | 0.0094 | 1.5% | 6.81 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `hv_only_reward_hacking_check` | 9.5807 ± 0.5825 | 0.139 | 0.170 | 99.9% | 0.0076 | 0.9% | 5.53 | $\Delta=-0.5286$, $p=4.16e-01$ ($d_z=-0.43$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `markov_no_pomdp_history` | 8.9423 ± 0.3777 | 0.096 | 0.188 | 100.0% | 0.0094 | 1.2% | 6.63 | $\Delta=+0.1098$, $p=1.00e+00$ ($d_z=0.11$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `memory_free_rl` | 4.5901 ± 0.3109 | 0.155 | 0.575 | 100.0% | 0.0077 | 2.9% | 4.47 | $\Delta=+4.4621$, $p=6.18e-11$ ($d_z=3.31$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `randomized_memory_rl` | 5.1437 ± 0.3611 | 0.160 | 0.499 | 99.9% | 0.0100 | 2.9% | 3.59 | $\Delta=+3.9084$, $p=1.53e-11$ ($d_z=3.61$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `raw_unnormalized_reward_rl` | 8.2946 ± 0.4111 | 0.113 | 0.225 | 99.9% | 0.0099 | 2.5% | 9.57 | $\Delta=+0.7576$, $p=1.89e-01$ ($d_z=0.54$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `shuffled_memory_rl` | 5.7564 ± 0.4639 | 0.184 | 0.431 | 99.9% | 0.0078 | 1.2% | 4.07 | $\Delta=+3.2957$, $p=3.59e-09$ ($d_z=2.60$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `sparse_reward_rl` | 9.3479 ± 0.5053 | 0.123 | 0.172 | 99.9% | 0.0093 | 2.1% | 1.88 | $\Delta=-0.2958$, $p=1.00e+00$ ($d_z=-0.21$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `static_moei` | 9.3347 ± 0.3109 | 0.076 | 0.168 | 99.9% | 0.0089 | 1.0% | 6.73 | $\Delta=-0.2826$, $p=1.00e+00$ ($d_z=-0.27$) |

## 6. Cross-Target Generalization, Ablation Insights & Negative/Neutral Findings

- **Blind Library Screening**: `GFP_AEQVI_Sarkisyan_2016`: top=`linucb_bandit` (9.0222), `hierarchical_sem_rl`=8.8570 vs static `phase13_moei`=8.8178 (Holm $p=1.00e+00$, $d_z=0.08$); `SPG1_STRSG_Olson_2014`: top=`dqn` (4.9278), `hierarchical_sem_rl`=4.4410 vs static `phase13_moei`=4.0144 (Holm $p=4.51e-01$, $d_z=0.44$); `YAP1_HUMAN_Araya_2012`: top=`dqn` (5.8827), `hierarchical_sem_rl`=5.6748 vs static `phase13_moei`=5.5728 (Holm $p=1.00e+00$, $d_z=0.24$).
- **Unconstrained De Novo**: `GFP_AEQVI_Sarkisyan_2016`: top=`ppo_pomdp_gru` (6.8216), `hierarchical_sem_rl`=6.5504 vs static `phase13_moei`=6.5546 (Holm $p=1.00e+00$, $d_z=-0.01$); `SPG1_STRSG_Olson_2014`: top=`sac_continuous` (5.9357), `hierarchical_sem_rl`=5.4693 vs static `phase13_moei`=5.8411 (Holm $p=1.00e+00$, $d_z=-0.31$); `YAP1_HUMAN_Araya_2012`: top=`a2c` (9.0464), `hierarchical_sem_rl`=8.8053 vs static `phase13_moei`=9.0464 (Holm $p=1.00e+00$, $d_z=-0.18$).
- **Ablation & Reward-Design Contrasts**: `memory_free_rl`: ref minus comparator mean $\Delta HV = +2.2366$ across 6 `(target, track)` cells (6 sig. ref wins, 0 sig. comparator wins); `randomized_memory_rl`: ref minus comparator mean $\Delta HV = +1.0184$ across 6 `(target, track)` cells (4 sig. ref wins, 0 sig. comparator wins); `shuffled_memory_rl`: ref minus comparator mean $\Delta HV = +1.1089$ across 6 `(target, track)` cells (5 sig. ref wins, 0 sig. comparator wins); `flat_ppo_no_hierarchy`: ref minus comparator mean $\Delta HV = +0.0905$ across 6 `(target, track)` cells (0 sig. ref wins, 0 sig. comparator wins); `markov_no_pomdp_history`: ref minus comparator mean $\Delta HV = +0.0601$ across 6 `(target, track)` cells (0 sig. ref wins, 0 sig. comparator wins); `sparse_reward_rl`: ref minus comparator mean $\Delta HV = -0.0682$ across 6 `(target, track)` cells (0 sig. ref wins, 0 sig. comparator wins); `raw_unnormalized_reward_rl`: ref minus comparator mean $\Delta HV = +0.1033$ across 6 `(target, track)` cells (0 sig. ref wins, 0 sig. comparator wins); `hv_only_reward_hacking_check`: ref minus comparator mean $\Delta HV = -0.1881$ across 6 `(target, track)` cells (0 sig. ref wins, 1 sig. comparator wins); `heuristic_adaptive`: ref minus comparator mean $\Delta HV = -0.0690$ across 6 `(target, track)` cells (0 sig. ref wins, 1 sig. comparator wins); `static_moei`: ref minus comparator mean $\Delta HV = -0.0056$ across 6 `(target, track)` cells (0 sig. ref wins, 0 sig. comparator wins).
- **Reward-Hacking Diversity Audit (`hv_only_reward_hacking_check` vs `hierarchical_sem_rl`)**: Removing diversity and feasibility terms lowers population Hamming diversity across all 6 cells (`GFP_AEQVI_Sarkisyan_2016` (blind_library_screening): 0.0369 vs 0.0429; `GFP_AEQVI_Sarkisyan_2016` (unconstrained_de_novo): 0.0198 vs 0.0250; `SPG1_STRSG_Olson_2014` (blind_library_screening): 0.0076 vs 0.0080; `SPG1_STRSG_Olson_2014` (unconstrained_de_novo): 0.0093 vs 0.0116; `YAP1_HUMAN_Araya_2012` (blind_library_screening): 0.0067 vs 0.0070; `YAP1_HUMAN_Araya_2012` (unconstrained_de_novo): 0.0076 vs 0.0094).
- **Negative / Neutral RL Findings Preserved**: Off-policy value/bandit methods (`dqn`, `linucb_bandit`, `sac_continuous`) achieved top hypervolume in 4/6 cells, whereas hierarchical/recurrent on-policy RL (`hierarchical_sem_rl`, `ppo_pomdp_gru`) stayed statistically tied with static `phase13_moei` ($p_{\text{holm}} \ge 0.451$), `a2c` collapsed to static mode `phase13_moei` (`Act Div = 0.11–0.12`), and safety fallback triggers remained `0.00` (entropy stayed below uniform emergency cutoff).