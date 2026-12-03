"""Phase 11.7 Markdown & CSV Reporting for Standardized Multi-Target Benchmarks."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from evanthea.benchmark.aggregation import (
    audit_correlated_benchmark_tasks,
    compute_cross_target_model_rankings,
    summarize_search_heterogeneity,
)
from evanthea.benchmark.schemas import BenchmarkMetricRecord, SearchBenchmarkRecord


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def generate_phase11_reports(
    metric_records: Sequence[BenchmarkMetricRecord],
    search_records: Sequence[SearchBenchmarkRecord],
    out_dir: Path = Path("reports/phase11"),
) -> Path:
    """Writes CSV benchmark matrices, cross-target analyses, and phase11_final_report.md."""
    bench_dir = out_dir / "benchmarks"
    cross_dir = out_dir / "cross_target"
    manifest_dir = out_dir / "manifests"
    bench_dir.mkdir(parents=True, exist_ok=True)
    cross_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(bench_dir / "benchmark_matrix.csv", [r.model_dump() for r in metric_records])
    if search_records:
        _write_csv(bench_dir / "search_benchmark_matrix.csv", [r.model_dump() for r in search_records])

    summary_rows, plm_vs_tab_rows, loto_rows = compute_cross_target_model_rankings(
        metric_records, manifest_dir=manifest_dir
    )
    _, task_audit_rows = audit_correlated_benchmark_tasks(metric_records, manifest_dir=manifest_dir)
    search_het_rows = summarize_search_heterogeneity(search_records)

    _write_csv(cross_dir / "cross_target_model_summary.csv", summary_rows)
    _write_csv(cross_dir / "plm_vs_tabular_transfer.csv", plm_vs_tab_rows)
    _write_csv(cross_dir / "leave_one_target_out.csv", loto_rows)
    _write_csv(cross_dir / "search_heterogeneity_summary.csv", search_het_rows)
    _write_csv(cross_dir / "correlated_task_audit.csv", task_audit_rows)

    def _f(v: Optional[float], d: int = 4) -> str:
        return f"{v:.{d}f}" if v is not None else "N/A"

    lines = [
        "# Phase 11 Final Report: Unified Multi-Protein Benchmark & Cross-Target Synthesis",
        "",
        "> [!IMPORTANT]",
        "> Every dataset preserves its biological units and sign convention (`ddG` in `kcal/mol` `lower_is_better`; `dTm` in `°C` `higher_is_better`; ProteinGym DMS scores unpooled).",
        "> `YAP1_HUMAN_Araya_2012` is evaluated as a **Frozen Phase 10 Benchmark Reference**, not an untouched external target.",
        "> `YAP1` `external_frozen_reference` (`seed=42`, `val=0.15`, `max_test_eval=1500`) resolves to the exact same train/val/test split SHA-256 as `YAP1` `mutation_order` (`seed=42`); correlated tasks and duplicate splits are explicitly collapsed in `unique_split_tasks` and `cluster_weighted_*` columns below.",
        "> `blind_library_screening` and `unconstrained_de_novo` remain strictly separated.",
        "",
        "## 1. Cross-Target Model Summary (Raw & Cluster/Split-Deduplicated Ranks)",
        "",
        "| Model | Raw Tasks | Unique Splits | Protein Clusters | Unsupported | Raw Mean Rank | Cluster-Weighted Rank | Raw Mean ρ | Cluster-Weighted ρ | Heterogeneity (SD ρ) | Mean NDCG@100 | Mean Coverage | Mean Unc-Err ρ |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| **{r['model_name']}** | {r['tasks_completed']} | {r['unique_split_tasks']} | {r['effective_target_clusters']} | {r['tasks_unsupported']} | "
            f"{_f(r['mean_within_target_rank'], 2)} | **{_f(r['cluster_weighted_rank'], 2)}** | "
            f"{_f(r['mean_spearman_rho'])} | **{_f(r['cluster_weighted_spearman'])}** | "
            f"{_f(r['std_spearman_heterogeneity'])} | {_f(r['mean_ndcg_at_100'])} | "
            f"{r['mean_coverage']*100:.1f}% | {_f(r['mean_uncertainty_error_rho'])} |"
        )

    lines.extend([
        "",
        "## 1B. Correlated Benchmark Task & Split-Overlap Audit",
        "",
        "Multiple split protocols over the same protein (or single-protein FireProtDB subsets alongside `SPG1_STRSG_Olson_2014`) are **not** independent targets. Specifically, `YAP1_HUMAN_Araya_2012` `external_frozen_reference` and `mutation_order` share identical `train/val/test` SHA-256 hashes under `seed=42`, so deduplicated unique splits count them once and protein clusters group views by biological family:",
        "",
        "| Dataset | Protocol | Biological Cluster | Split Uniqueness |",
        "|---|---|---|---|",
    ])
    for t in task_audit_rows:
        lines.append(f"| `{t['dataset_id']}` | `{t['protocol']}` | `{t['target_cluster']}` | `{t['split_uniqueness']}` |")

    lines.extend([
        "",
        "## 2. Generalization Test: `PLMClosedLoopSurrogate` vs. `TabularBootstrapSurrogate`",
        "",
        "| Dataset | Protocol | Tabular ρ | PLM ρ | Δρ (PLM - Tab) | Tabular NDCG@100 | PLM NDCG@100 | Winner |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for r in plm_vs_tab_rows:
        lines.append(
            f"| `{r['dataset_id']}` | `{r['protocol']}` | {r['tabular_spearman']:.4f} | {r['plm_spearman']:.4f} | "
            f"**{r['delta_spearman_plm_minus_tab']:+.4f}** | {r['tabular_ndcg100']:.4f} | {r['plm_ndcg100']:.4f} | `{r['winner']}` |"
        )

    lines.extend([
        "",
        "## 3. Per-Target & Per-Assay Predictor Benchmark Matrix",
        "",
        "| Dataset | Assay Property | Protocol | Model | Status | Coverage | Spearman ρ | RMSE | NDCG@100 | Unc-Err ρ | PI95 Cov |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in metric_records:
        if r.status != "COMPLETED":
            lines.append(
                f"| `{r.dataset_id}` | `{r.assay_property}` | `{r.protocol}` | `{r.model_name}` | `{r.status}` | "
                f"{r.coverage*100:.1f}% | N/A | N/A | N/A | N/A | N/A |"
            )
        else:
            lines.append(
                f"| `{r.dataset_id}` | `{r.assay_property}` | `{r.protocol}` | `{r.model_name}` | `COMPLETED` | "
                f"{r.coverage*100:.1f}% | **{_f(r.spearman_rho)}** | {_f(r.rmse)} | {_f(r.ndcg_at_100)} | "
                f"{_f(r.uncertainty_error_spearman)} | {_f(r.pi_coverage_95)} |"
            )

    lines.extend([
        "",
        "## 4. Leave-One-Target-Out Sensitivity",
        "",
        "| Dropped Dataset | Top-1 Model | Top-1 Mean Rank | Top-5 Model Ordering |",
        "|---|---|---:|---|",
    ])
    for r in loto_rows:
        lines.append(
            f"| `{r['dropped_dataset']}` | `{r['top1_model_without_dataset']}` | {r['top1_mean_rank']:.2f} | `{r['ranking_order']}` |"
        )

    lines.extend([
        "",
        "## 5A. Multi-Target Search Benchmark — Blind Library Screening (Separated)",
        "",
        "| Dataset | Surrogate | Algorithm | Memory | Status | Coverage | Measured Archive Mean (±CI95) | Top-5% Hit | Beat Single | Holm $p$ ($d_z$) |",
        "|---|---|---|:---:|---|---:|---:|---:|---:|---|",
    ])
    for s in search_records:
        if s.experiment_type != "blind_library_screening":
            continue
        if s.status != "COMPLETED":
            lines.append(
                f"| `{s.dataset_id}` | `{s.surrogate_name}` | `{s.algorithm}` | `{s.enable_memory}` | `{s.status}` | N/A | N/A | N/A | N/A | `{s.unsupported_reason}` |"
            )
        else:
            am = f"{s.measured_archive_mean:.4f} ± {s.measured_archive_ci95:.4f}" if s.measured_archive_mean is not None else "UNMEASURED"
            p_s = "**Reference**" if s.algorithm == "adaptive_closed_loop" else (f"$p={s.paired_p_holm:.2e}$ ($d_z={s.paired_cohens_dz:.2f}$)" if s.paired_p_holm is not None else "N/A")
            lines.append(
                f"| `{s.dataset_id}` | `{s.surrogate_name}` | `{s.algorithm}` | `{s.enable_memory}` | `COMPLETED` | "
                f"{s.measured_coverage*100:.1f}% | {am} | {(s.top5pct_hit_rate or 0)*100:.1f}% | {(s.beats_best_single_rate or 0)*100:.1f}% | {p_s} |"
            )

    lines.extend([
        "",
        "## 5B. Multi-Target Search Benchmark — Unconstrained De Novo Discovery (Separated)",
        "",
        "| Dataset | Surrogate | Algorithm | Memory | Status | Coverage | Measured Archive Mean (±CI95) | Top-5% Hit | Beat Single | Scope |",
        "|---|---|---|:---:|---|---:|---:|---:|---:|---|",
    ])
    for s in search_records:
        if s.experiment_type != "unconstrained_de_novo":
            continue
        if s.status != "COMPLETED":
            lines.append(
                f"| `{s.dataset_id}` | `{s.surrogate_name}` | `{s.algorithm}` | `{s.enable_memory}` | `{s.status}` | N/A | N/A | N/A | N/A | `{s.unsupported_reason}` |"
            )
        else:
            am = f"{s.measured_archive_mean:.4f} ± {s.measured_archive_ci95:.4f}" if s.measured_archive_mean is not None else "UNMEASURED"
            lines.append(
                f"| `{s.dataset_id}` | `{s.surrogate_name}` | `{s.algorithm}` | `{s.enable_memory}` | `COMPLETED` | "
                f"{s.measured_coverage*100:.1f}% | {am} | {(s.top5pct_hit_rate or 0)*100:.1f}% | {(s.beats_best_single_rate or 0)*100:.1f}% | `{s.comparison_scope}` |"
            )

    lines.extend([
        "",
        "## 6. Frozen Artifact Hygiene & Deterministic Regeneration",
        "",
        "- **Compact Split Manifests (`reports/phase11/manifests/`)**: Git tracks compact split manifests containing `dataset_sha256`, `train_ids_sha256`, `validation_ids_sha256`, `test_ids_sha256`, split sizes, protocol versions, and leakage checks. Full per-variant ID lists are stored under ignored `reports/phase11/split_assignments/`.",
        "- **FireProtDB Exclusions (`reports/phase11/fireprotdb/excluded_records.csv`)**: Git tracks the aggregated summary by `(endpoint, reason, uniprot_id)`. Full row-level exclusions are written to ignored `excluded_records_full.csv` with its SHA-256 recorded in `source_audit.json`.",
        "- **Search Run Archives (`reports/phase11/run_archives/`)**: Ignored by Git and deterministically regenerable via:",
        "  - `python scripts/run_phase11_qualification.py`",
        "  - `python scripts/run_phase11_benchmarks.py`",
        "  - `python scripts/run_phase11_search.py`",
        "  - `python scripts/analyze_phase11_results.py`",
    ])

    report_path = out_dir / "phase11_final_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
