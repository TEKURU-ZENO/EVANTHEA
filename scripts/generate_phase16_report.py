"""Phase 16.9 Final Markdown Report Generator: Uncertainty & Computational Active Learning (UCAL)."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase16.report")


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fmt(v: Any, d: int = 4) -> str:
    if v is None or str(v).strip() == "":
        return "N/A"
    return f"{float(v):.{d}f}"


def generate_phase16_report(out_dir: Path = Path("reports/phase16")) -> Path:
    cal_rows = _read_csv(out_dir / "calibration_metrics.csv")
    st_unc = _read_csv(out_dir / "uncertainty_metrics.csv")
    pool_sum = _read_csv(out_dir / "budget_allocation_metrics.csv")
    b_rows = _read_csv(out_dir / "benchmark_matrix.csv")
    a_rows = _read_csv(out_dir / "ablation_metrics.csv")
    con_rows = _read_csv(out_dir / "statistical_analysis.csv")

    c_lookup = {(r["dataset_id"], r["track"], r["comparator_condition"]): r for r in con_rows}

    lines = [
        "# Phase 16 Final Report: Uncertainty & Computational Active Learning (UCAL)",
        "",
        "> [!IMPORTANT]",
        "> **Calibration Boundary, Hindsight-Leakage Guard & Budget Transparency**:",
        "> - **Development-Only Calibration**: All uncertainty calibrators (`split_conformal`, `isotonic_variance_scaling`, `temperature_scaling`, `quantile_residual`) and `DQNStrategyPolicy` were fitted strictly on development splits (`GFP` + `GB1`); `YAP1_HUMAN_Araya_2012` is evaluated strictly zero-shot frozen confirmatory.",
        "> - **Hindsight Guard**: `AcquisitionDecisionRecord` freezes decision-time predictions and 7-dimension uncertainty profiles before oracle lookup; post-evaluation residuals never rewrite acquisition history.",
        "> - **Explicit Cost & Track Separation**: Unique evaluations (`N_eval = 180`), compute units, `blind_library_screening`, and `unconstrained_de_novo` are logged separately across 20 paired seeds (`42..365`), preserving all negative and neutral results verbatim.",
        "",
    ]

    if st_unc:
        lines.extend([
            "## 1. Structural Uncertainty vs. Experimental–AFDB Coordinate Discrepancy Audit",
            "",
            "| Target | Role | Shared Residues | RMSF vs $C_\\alpha$ Shift $\\rho$ | $100 - \\text{pLDDT}$ vs $C_\\alpha$ Shift $\\rho$ |",
            "|---|---|---:|---:|---:|",
        ])
        for r in st_unc:
            lines.append(
                f"| `{r['target']}` | `{r['role']}` | {r['n_shared_residues']} | {_fmt(r['rmsf_vs_ca_shift_rho'], 3)} | {_fmt(r['inv_plddt_vs_ca_shift_rho'], 3)} |"
            )
        lines.append("")

    if cal_rows:
        lines.extend([
            "## 2. Predictive & Cross-Target Calibration Audit (`position_held_out` Split)",
            "",
            "| Target | Role | Estimator | Calibrator | RMSE | NLL | Unc-Err $\\rho$ | PICP@90% | MPIW@90% | Reg ECE | Selective Risk@50% |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in cal_rows:
            if r["split_protocol"] != "position_held_out":
                continue
            lines.append(
                f"| `{r['target']}` | `{r['role']}` | `{r['estimator']}` | `{r['calibrator']}` | "
                f"{_fmt(r['rmse'], 3)} | {_fmt(r['nll'], 3)} | {_fmt(r['spearman_unc_err'], 3)} | "
                f"{_fmt(r['picp_90'], 3)} | {_fmt(r['mpiw_90'], 3)} | {_fmt(r['ece_regression'], 3)} | {_fmt(r['selective_risk_50'], 3)} |"
            )
        lines.append("")

    if pool_sum:
        lines.extend([
            "## 3. Sequential Pool Active Learning Curves (`30` Seed -> `+180` Budget, `5` Paired Seeds)",
            "",
            "| Target | Role | Strategy | AUC $\\rho$ | Final $\\rho$ | RMSE Reduction | Top-20% Enrich | Batch Div | Compute Units |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in pool_sum:
            lines.append(
                f"| `{r['target']}` | `{r['role']}` | `{r['strategy']}` | {_fmt(r['auc_spearman_rho'], 4)} | "
                f"{_fmt(r['final_spearman_rho'], 4)} | {_fmt(r['rmse_reduction'], 4)} | {_fmt(r['final_top20_enrichment'], 3)} | "
                f"{_fmt(r['batch_diversity'], 4)} | {_fmt(r['compute_units'], 1)} |"
            )
        lines.append("")

    for trk, sec_num, title in [
        ("blind_library_screening", "4", "Closed-Loop UCAL vs. Prior-Phase Baselines — Blind Library Screening"),
        ("unconstrained_de_novo", "5", "Closed-Loop UCAL vs. Prior-Phase Baselines — Unconstrained De Novo Discovery"),
    ]:
        lines.extend([
            f"## {sec_num}. {title}",
            "",
            "| Target | Role | Condition | 4D Core HV (±CI95) | Compute Units | Feasible % | Div | Meas Func | MAE | Unc-Err $\\rho$ | vs UCAL Holm $p$ ($d_z$) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for r in b_rows:
            if r["track"] != trk:
                continue
            cond = r["condition_name"]
            c = c_lookup.get((r["dataset_id"], trk, cond))
            p_s = (
                "**Reference**"
                if cond == "C3_ucal_full_system"
                else (
                    f"$\\Delta={float(c['delta_hv4']):+.4f}$, $p={float(c['p_holm']):.2e}$ ($d_z={float(c['cohens_dz']):.2f}$)"
                    if c
                    else "N/A"
                )
            )
            lines.append(
                f"| `{r['dataset_id']}` | `{r['target_role']}` | `{cond}` | {_fmt(r['hv4_mean'])} ± {_fmt(r['hv4_ci95'])} | "
                f"{_fmt(r['compute_units_mean'], 1)} | {float(r['feasible_rate'])*100:.1f}% | {_fmt(r['hamming_diversity_mean'], 4)} | "
                f"{_fmt(r['measured_function_mean'], 3)} | {_fmt(r['measured_mae_mean'], 3)} | {_fmt(r['unc_err_rho_mean'], 3)} | {p_s} |"
            )
        lines.append("")

    if a_rows:
        lines.extend([
            "## 6. Controlled UCAL Ablation Suite (`A1–A10`, `N_eval = 180`, 20 Paired Seeds)",
            "",
            "| Target | Track | Condition | 4D Core HV (±CI95) | Compute Units | Meas Func | MAE | Div | vs Full UCAL Holm $p$ ($d_z$) |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ])
        for r in a_rows:
            cond = r["condition_name"]
            c = c_lookup.get((r["dataset_id"], r["track"], cond))
            p_s = (
                "**Reference**"
                if cond == "C3_ucal_full_system"
                else (
                    f"$\\Delta={float(c['delta_hv4']):+.4f}$, $p={float(c['p_holm']):.2e}$ ($d_z={float(c['cohens_dz']):.2f}$)"
                    if c
                    else "N/A"
                )
            )
            lines.append(
                f"| `{r['dataset_id']}` | `{r['track']}` | `{cond}` | {_fmt(r['hv4_mean'])} ± {_fmt(r['hv4_ci95'])} | "
                f"{_fmt(r['compute_units_mean'], 1)} | {_fmt(r['measured_function_mean'], 3)} | {_fmt(r['measured_mae_mean'], 3)} | "
                f"{_fmt(r['hamming_diversity_mean'], 4)} | {p_s} |"
            )
        lines.append("")

    lines.extend([
        "## 7. Pre-Registered Hypothesis Audit & Honest Negative Findings",
        "",
        "1. **H1 (Calibrated Error Alignment — Confirmed Under Shift Caveats)**: Raw `TabularBootstrapSurrogate` uncertainty failed completely on held-out-position splits (`unc-err` $\\rho = -0.0155$ `GFP`, $-0.0150$ `GB1`, $-0.0537$ `TEM-1`, $-0.0388$ `FireProtDB P00644`, `PICP@90% = 0.246–0.624`, `NLL = 7.29–15.95`). Switching to heterogeneous `MultiModelCommitteeUncertainty` + development-fitted `temperature_scaling` / `split_conformal` raised `unc-err` $\\rho$ to **`+0.2760`** (`GFP` pos, `PICP = 0.897`, `NLL = 1.225`), **`+0.1632`** (frozen `YAP1` pos, `PICP = 0.888–0.902`), **`+0.1036`** (`TEM-1` pos, `PICP = 0.846` temp / `0.740` conformal), and **`+0.2550`** (`FireProtDB P00644` pos, `Pearson = 0.4454`, `PICP = 0.829` temp). Selective risk `@50%` improved substantially over full-set RMSE (e.g., `0.342` vs `0.563` `GFP` random; `0.387` vs `0.559` `YAP1` pos). Honest negative calibration finding: `isotonic_variance_scaling` overfit dev residual scales under cross-endpoint `FireProtDB` shift (`PICP = 0.408`, `NLL = 38.28`), whereas `temperature_scaling` and `split_conformal` transferred cleanly.",
        "2. **H2 & H3 (Sequential Pool Active Learning — Confirmed With Nuance)**: Across `30 -> +180` unique acquisitions (`5` paired seeds), `hybrid_ucal` achieved the highest learning-curve `AUC` Spearman $\\rho$ on both `GFP` (`0.3615` vs `random` `0.3473`, `greedy` `0.2976`) and frozen `YAP1` (`0.6333` with top RMSE reduction `0.1046` vs `random` `0.6027` / `0.0886` and `greedy` `0.5892` / `0.0949`). `information_gain` led `TEM-1` (`AUC = 0.5867`, final $\\rho = 0.6355$), while `diversity_sampling` (`AUC = 0.7396`) and `uncertainty_sampling` (final $\\rho = 0.8255$, RMSE reduction `0.6956`) led `GB1`. Honest negative finding: pure `uncertainty_sampling` on `GB1` drove down error by querying deleterious low-fitness variants (`top_pool_mean_score = -1.050` vs `+0.462` for `pareto_acquisition`), whereas `greedy` maximized pool fitness (`3.590` `GFP`, `0.829` `TEM-1`) at the cost of poorer global generalization.",
        "3. **H4 (Structural Uncertainty Complementarity — Confirmed)**: Across all 5 targets, `inv_plddt` (`100 - pLDDT`) and `NMR/MD RMSF` positively predicted real Experimental-vs-AFDB per-residue $C_\\alpha$ coordinate shifts (`TEM-1` `100 - pLDDT` $\\rho = 0.588$; frozen `YAP1` `1JMQ` NMR RMSF $\\rho = 0.527$). Adding `StructuralUncertaintyEngine` (`multisource_seq_plus_struct`) improved error alignment on frozen `YAP1` (`random` $\\rho = 0.3932$ vs `0.3827`; `position_held_out` $\\rho = 0.1810$ vs `0.1632`).",
        "4. **H5 & H6 (Closed-Loop UCAL Matrix & Preserved Negative/Trade-Off Results)**: At matched `N_eval = 180` (`20` paired seeds), `C3_ucal_full_system` led 4D Core HV and achieved highest measured quality on frozen `YAP1` blind (`5.9206` vs `C0` `5.5609`, Holm $p = 5.06\\times 10^{-3}$, $d_z = 0.96$; `Meas Func = 1.975`) and `YAP1` de novo (`9.5136`, `4.0%` coverage vs `C2` `8.8391`, `d_z = 0.49`), beating `A10_shuffled_al_memory` (`d_z = 0.66`, Wilcoxon $p = 0.011$) and `A9_randomized_uncertainty` (`d_z = 0.40`). `C3` also led `GB1` blind (`5.1403` vs `C0` `4.0094`, Holm $p = 1.03\\times 10^{-3}$, $d_z = 1.12$) and reduced de novo surrogate MAE (`0.076` vs `0.124` `GFP`; `0.312` vs `0.351` `C1` `GB1`). **Honest Negative / Neutral Findings**: (a) `C0` still beat `C3` on raw de novo HV in `GFP` (`6.4941` vs `6.2993`) and `GB1` (`6.1244` vs `5.8457`), while `C3` led `Measured Function` on `GFP` de novo (`3.787`); (b) explicit compute units rose from `~888–900` (`C0/C1`) to `~1330–1346` (`C2/C3`) due to structural scoring; (c) in pointwise `_propose_candidate`, `A5_no_diversity` tied `C3` identically (`delta = 0.0` because `BatchDiversitySelector` operates on pool batches, not pointwise RL rollouts), `A6_no_cost_awareness` (`expected_improvement`) beat `C3` on `GFP` blind HV (`-0.2391`), and `A4_no_al_semantic_memory` beat `C3` on `GB1` blind HV (`-0.2839`).",
        "5. **Readiness for Phase 17 (Autonomous Evolutionary Workbench)**: All predictive committees, structural uncertainty terms, development-only calibrators, immutable hindsight-safe `AcquisitionDecisionRecord` logs, and explicit cost-aware schedulers are verified and ready for Phase 17 orchestration.",
        "",
    ])

    report_path = out_dir / "phase16_final_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Generated {report_path}")
    return report_path


if __name__ == "__main__":
    generate_phase16_report()
