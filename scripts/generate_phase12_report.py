"""Phase 12.9 Final Report Generator (development vs confirmatory targets & blind vs de novo separated)."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase12.report")


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fmt(val: Any, decimals: int = 4) -> str:
    if val is None or str(val).strip() == "":
        return "UNMEASURED"
    return f"{float(val):.{decimals}f}"


def generate_phase12_report(out_dir: Path = Path("reports/phase12")) -> Path:
    tab_sum = _read_csv(out_dir / "ablations" / "ablation_group_summary.csv")
    tab_con = _read_csv(out_dir / "cross_target" / "paired_ablation_contrasts_tabular.csv")
    plm_sum = _read_csv(out_dir / "search" / "plm_sem_group_summary.csv")
    plm_con = _read_csv(out_dir / "cross_target" / "paired_ablation_contrasts_plm.csv")
    ret_diag = _read_csv(out_dir / "retrieval" / "retrieval_diagnostics_summary.csv")

    con_lookup = {
        (r["dataset_id"], r["experiment_type"], r["comparator_group"]): r
        for r in tab_con
    }

    lines = [
        "# Phase 12 Final Report: SEM — Semantic Evolutionary Memory",
        "",
        "> [!IMPORTANT]",
        "> **Experimental Fairness & Leakage Controls**:",
        "> - Development targets (`GFP_AEQVI_Sarkisyan_2016` and `SPG1_STRSG_Olson_2014`) are reported strictly separately.",
        "> - `YAP1_HUMAN_Araya_2012` is evaluated strictly as a **frozen confirmatory benchmark** without hyperparameter tuning against held-out labels.",
        "> - `blind_library_screening` and `unconstrained_de_novo` remain strictly separated with explicit measured coverage.",
        "> - Matched `N_eval = 180` unique-evaluation budgets across 20 paired seeds (`42 + 17*k`, `k = 0..19`).",
        "",
    ]

    # Separate sections for blind_library_screening vs unconstrained_de_novo under Tabular M0-M9
    for exp_type, sec_title in [
        ("blind_library_screening", "1. Controlled 10-Arm SEM Ablations (`M0–M9`) — Blind Library Screening (`TabularBootstrapSurrogate`)"),
        ("unconstrained_de_novo", "2. Controlled 10-Arm SEM Ablations (`M0–M9`) — Unconstrained De Novo Discovery (`TabularBootstrapSurrogate`, Separated)"),
    ]:
        lines.extend([
            f"## {sec_title}",
            "",
            "| Target | Role | Group | Uniq Evals | Cache Hits | Coverage | Archive Mean (±CI95) | Top-1 Mean | Top-5% Hit | Hamming Div | Entropy | Regions | vs M2 Holm $p$ ($d_z$) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for row in tab_sum:
            if row["experiment_type"] != exp_type:
                continue
            grp = row["ablation_group"]
            am = (
                f"{_fmt(row['measured_archive_mean'])} ± {_fmt(row['measured_archive_ci95'])}"
                if row["measured_archive_mean"] != ""
                else "UNMEASURED"
            )
            c = con_lookup.get((row["dataset_id"], exp_type, grp))
            if grp == "M2_full_semantic_memory":
                p_str = "**Reference (M2)**"
            elif c is not None:
                p_str = f"$\\Delta={float(c['delta_archive_mean_ref_minus_cmp']):+.4f}$, $p={float(c['paired_p_holm']):.2e}$ ($d_z={float(c['cohens_dz']):.2f}$)"
            else:
                p_str = "N/A"

            lines.append(
                f"| `{row['dataset_id']}` | `{row['target_role']}` | `{grp}` | "
                f"{float(row['mean_unique_evaluations']):.1f} | {float(row['mean_cache_hits']):.1f} | "
                f"{float(row['measured_coverage'])*100:.1f}% | {am} | {_fmt(row['measured_top1_mean'])} | "
                f"{float(row['top5pct_hit_rate'])*100:.1f}% | {float(row['hamming_diversity_mean']):.4f} | "
                f"{float(row['position_entropy_mean']):.3f} | {float(row['landscape_regions_mean']):.1f} | {p_str} |"
            )
        lines.append("")

    if plm_sum:
        plm_lookup = {
            (r["dataset_id"], r["experiment_type"], r["comparator_group"]): r
            for r in plm_con
        }
        lines.extend([
            "## 3. PLM Closed-Loop Surrogate (`ESM-2 150M LoRA`) Confirmatory Comparison — Blind Library Screening",
            "",
            "| Target | Role | Group | Uniq Evals | Cache Hits | Coverage | Archive Mean (±CI95) | Top-1 Mean | Top-5% Hit | vs M2 Holm $p$ ($d_z$) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for row in plm_sum:
            grp = row["ablation_group"]
            am = (
                f"{_fmt(row['measured_archive_mean'])} ± {_fmt(row['measured_archive_ci95'])}"
                if row["measured_archive_mean"] != ""
                else "UNMEASURED"
            )
            c = plm_lookup.get((row["dataset_id"], row["experiment_type"], grp))
            if grp == "M2_full_semantic_memory":
                p_str = "**Reference (M2)**"
            elif c is not None:
                p_str = f"$\\Delta={float(c['delta_archive_mean_ref_minus_cmp']):+.4f}$, $p={float(c['paired_p_holm']):.2e}$ ($d_z={float(c['cohens_dz']):.2f}$)"
            else:
                p_str = "N/A"
            lines.append(
                f"| `{row['dataset_id']}` | `{row['target_role']}` | `{grp}` | "
                f"{float(row['mean_unique_evaluations']):.1f} | {float(row['mean_cache_hits']):.1f} | "
                f"{float(row['measured_coverage'])*100:.1f}% | {am} | {_fmt(row['measured_top1_mean'])} | "
                f"{float(row['top5pct_hit_rate'])*100:.1f}% | {p_str} |"
            )
        lines.append("")

    lines.extend([
        "## 4. Retrieval Telemetry & Separate Compute Accounting",
        "",
        "| Target | Experiment Type | Surrogate | Group | Retrieval Evidence Rate | Mean Latency (ms) | Retrieval Time (s) | Model Eval Time (s) | Total Runtime (s) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in ret_diag:
        if r["ablation_group"] in {"M0_no_memory", "M1_exact_cache_only", "M2_full_semantic_memory", "M3_randomized_retrieval", "M4_shuffled_evidence"}:
            lines.append(
                f"| `{r['dataset_id']}` | `{r['experiment_type']}` | `{r['surrogate_name']}` | `{r['ablation_group']}` | "
                f"{float(r['retrieval_evidence_rate'])*100:.1f}% | {float(r['mean_retrieval_latency_ms']):.3f} | "
                f"{float(r['mean_retrieval_time_sec']):.4f} | {float(r['mean_model_eval_time_sec']):.4f} | {float(r['mean_total_runtime_sec']):.4f} |"
            )
    lines.append("")

    rep_path = out_dir / "phase12_final_report.md"
    rep_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Generated Phase 12 Final Report -> {rep_path}")
    return rep_path


def main() -> None:
    generate_phase12_report()


if __name__ == "__main__":
    main()
