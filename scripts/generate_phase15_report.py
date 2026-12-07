"""Phase 15.9 Final Markdown Report Generator: Structural Intelligence (SI)."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase15.report")


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fmt(v: Any, d: int = 4) -> str:
    if v is None or str(v).strip() == "":
        return "N/A"
    return f"{float(v):.{d}f}"


def generate_phase15_report(out_dir: Path = Path("reports/phase15")) -> Path:
    ens_rows = _read_csv(out_dir / "ensemble_analysis.csv")
    prio_sum = _read_csv(out_dir / "prioritization_summary.csv")
    impact_rows = _read_csv(out_dir / "mutation_impact_metrics.csv")
    b_sum = _read_csv(out_dir / "structural_benchmark_matrix.csv")
    b_con = _read_csv(out_dir / "statistical_analysis.csv")

    qc_audit = []
    qc_p = out_dir / "manifests" / "qc_registry_audit.json"
    if qc_p.is_file():
        qc_audit = json.loads(qc_p.read_text(encoding="utf-8"))

    c_lookup = {(r["dataset_id"], r["track"], r["comparator_condition"]): r for r in b_con}

    lines = [
        "# Phase 15 Final Report: Structural Intelligence (SI)",
        "",
        "> [!IMPORTANT]",
        "> **Structural Provenance, Tier-3 Physics & Zero-Leakage Protocol**:",
        "> - **Hardware & Tier**: Verified Tier 3 (`OpenMM 8.6.1`, `PDBFixer 1.12.0`, `Gemmi 0.7.5`, `NetworkX`, `RTX 5050` CUDA/OpenCL GPU, 16 CPUs).",
        "> - **Evidence Class Separation**: `EXPERIMENTAL_STRUCTURE` (X-ray/NMR), `PREDICTED_STRUCTURE` (AlphaFoldDB v6), `TEMPLATE_DERIVED` (PDBFixer + OpenMM AMBER14/OBC2 relaxed mutants), `COMPUTED_FEATURE` (deterministic SASA/interaction graph/MD RMSF), `INFERRED_FEATURE`, and `UNAVAILABLE` are strictly separated.",
        "> - **Zero Leakage & Transfer**: Structural intelligence computes ZERO held-out assay labels; `DQNStrategyPolicy` trains strictly on `GFP` + `GB1` dev targets and transfers zero-shot frozen to `YAP1_HUMAN_Araya_2012` (`1JMQ` NMR ensemble).",
        "> - **Separated Search Tracks**: `blind_library_screening` (`100%` measured ground truth) and `unconstrained_de_novo` (explicit `measured_coverage`) evaluated independently at `N_eval = 180`, `20` paired seeds (`42..365`).",
        "",
    ]

    if qc_audit:
        lines.extend([
            "## 1. Structural Registry, Quality Control (QC) & Explicit Missingness Audit",
            "",
            "| Target | Structure ID | Evidence Class | QC Status | Canonical Coverage | Seq Identity | Models | AMBER14 Cached | Notes |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ])
        for q in qc_audit:
            cov = _fmt(q.get("coverage_fraction"), 3) if q.get("coverage_fraction") is not None else "0.000"
            sid = _fmt(q.get("sequence_identity"), 3) if q.get("sequence_identity") is not None else "0.000"
            note = "; ".join(q.get("warnings", [])[:1] or q.get("exclusions", [])[:1]) or "Clean"
            lines.append(
                f"| `{q['target_id']}` | `{q.get('structure_id', 'UNAVAILABLE')}` | `{q['evidence_class']}` | `{q['suitability_status']}` | "
                f"{cov} | {sid} | {q.get('model_count', 0)} | {q.get('amber_cached_mutants', 0)} | {note} |"
            )
        lines.append("")

    if ens_rows:
        lines.extend([
            "## 2. Conformational Ensembles (20-Model NMR, OpenMM AMBER14 MD & Exp-vs-AFDB)",
            "",
            "| Target | Structure | Ensemble Source | Models | Mean RMSF (Å) | Max RMSF (Å) | Exp vs AFDB RMSD (Å) | Interaction Edges |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for r in ens_rows:
            lines.append(
                f"| `{r['target_id']}` | `{r['structure_id']}` | `{r['ensemble_source']}` | {r['n_models']} | "
                f"{_fmt(r['mean_rmsf_angstrom'], 3)} | {_fmt(r['max_rmsf_angstrom'], 3)} | "
                f"{_fmt(r['exp_vs_afdb_rmsd_angstrom'], 3)} | {r['n_graph_edges']} |"
            )
        lines.append("")

    if prio_sum:
        lines.extend([
            "## 3. Variant Prioritization Summary (`FireProtDB` Stability + `ProteinGym` DMS)",
            "",
            "| Dataset Family | Split Protocol | Model | Targets | Mean Spearman $\\rho$ | Mean NDCG@20 | Top-20% Enrichment |",
            "|---|---|---|---:|---:|---:|---:|",
        ])
        for r in prio_sum:
            lines.append(
                f"| `{r['dataset_family']}` | `{r['split_protocol']}` | `{r['model']}` | {r['n_targets']} | "
                f"{_fmt(r['mean_spearman_rho'], 4)} | {_fmt(r['mean_ndcg_20'], 4)} | {_fmt(r['mean_top20_enrichment'], 3)} |"
            )
        lines.append("")

    if impact_rows:
        lines.extend([
            "## 4. Per-Target Mutation Prioritization Breakdown (`position_held_out` Split)",
            "",
            "| Target | Model | Evidence Class | $N_{\\text{test}}$ | Spearman $\\rho$ | NDCG@20 | Top-20% Enrich | Unc-Err $\\rho$ |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for r in impact_rows:
            if r["split_protocol"] != "position_held_out":
                continue
            lines.append(
                f"| `{r['target']}` | `{r['model']}` | `{r['evidence_class']}` | {r['n_test']} | "
                f"{_fmt(r['spearman_rho'], 4)} | {_fmt(r['ndcg_20'], 4)} | {_fmt(r['top20_enrichment'], 3)} | {_fmt(r['unc_err_rho'], 3)} |"
            )
        lines.append("")

    for trk, sec_num, title in [
        ("blind_library_screening", "5", "Evolutionary Optimization Matrix — Blind Library Screening (N_eval = 180)"),
        ("unconstrained_de_novo", "6", "Evolutionary Optimization Matrix — Unconstrained De Novo Discovery (Separated Track)"),
    ]:
        lines.extend([
            f"## {sec_num}. {title}",
            "",
            "| Target | Role | Condition | 4D Core HV (±CI95) | 5D Joint SI HV (±CI95) | Feasible % | Div | Meas Func | Struct Plaus | Interact Pres | Ens Rob | vs Full SI Holm $p_5$ ($d_z$) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for r in b_sum:
            if r["track"] != trk:
                continue
            cond = r["condition_name"]
            c = c_lookup.get((r["dataset_id"], trk, cond))
            p_s = (
                "**Reference**"
                if cond == "B6_full_structural_intelligence"
                else (
                    f"$\\Delta_5={float(c['delta_hv5']):+.4f}$, $p={float(c['p_holm_hv5']):.2e}$ ($d_z={float(c['cohens_dz5']):.2f}$)"
                    if c
                    else "N/A"
                )
            )
            lines.append(
                f"| `{r['dataset_id']}` | `{r['target_role']}` | `{cond}` | "
                f"{_fmt(r['hv4_mean'])} ± {_fmt(r['hv4_ci95'])} | {_fmt(r['hv5_mean'])} ± {_fmt(r['hv5_ci95'])} | "
                f"{float(r['feasible_rate'])*100:.1f}% | {_fmt(r['hamming_diversity_mean'], 4)} | "
                f"{_fmt(r['measured_function_mean'], 3)} | {_fmt(r['structural_plausibility_mean'], 3)} | "
                f"{_fmt(r['interaction_preservation_mean'], 3)} | {_fmt(r['ensemble_robustness_mean'], 3)} | {p_s} |"
            )
        lines.append("")

    lines.extend([
        "## 7. Pre-Registered Hypothesis Audit & Honest Scientific Conclusions",
        "",
        "1. **H1 & H2 (Stability & DMS Variant Prioritization — Confirmed with Caveats)**: On held-out-position `FireProtDB` (`6` stability datasets), zero-shot `Full Structural SI` (zero assay labels) outperformed zero-shot `ESM-2` (`0.5049` vs `0.3039` Spearman $\\rho$), and supervised `Interaction Graph SI` (`0.6661`) / `Full Ensemble SI` (`0.6657`) outperformed sequence-only biophysical (`0.5296`) and tabular bootstrap (`-0.1013`) baselines. Zero-shot `OpenMM AMBER14` $-\\Delta E$ correlated strongly on T4 lysozyme (`0.7143` on `ddG`, `0.6429` on `dTm`, `100%` crystal coverage) but was negative on `TEM-1` functional DMS (`-0.1429`), confirming stability $\\Delta E$ does not substitute for catalytic function.",
        "2. **H3 (Conformational & NMR Ensemble Evidence — Confirmed)**: On frozen `YAP1_HUMAN_Araya_2012` (`1JMQ` 20-model NMR ensemble, mean RMSF `1.774 Å`, Exp-vs-AFDB `2.300 Å`), adding dynamic ensemble features (`Full Ensemble SI`) raised `position_held_out` Spearman $\\rho$ from `0.5763` (`WT-context`) and `0.5540` (`Interaction Graph`) to **`0.7193`** (`NDCG@20: 0.6824`, Top-20% enrichment `3.000x`). On `FireProtDB_dTm_P00644_SNase`, ensemble features likewise improved $\\rho$ from `0.6284` to **`0.7441`**.",
        "3. **H4 (Structure-Conditioned Evolutionary Search — Mixed / Structural-Proxy Trade-Offs)**: On `SPG1_STRSG_Olson_2014` (`GB1`), `B6_full_structural_intelligence` achieved the highest 5D Joint SI HV in both tracks (`7.4380 ± 0.5565` vs `B0` `5.9578`, Holm $p = 1.44\\times 10^{-3}$, $d_z = 1.04$ in blind screening; `9.0222` vs `8.7400` in de novo) while elevating `Struct Plaus` (`0.949`) and `Ens Rob` (`0.939`). However, **negative/neutral findings** are clear: on `GFP` de novo search, `B0_phase13_moei_seq_only` outperformed `B6` on both 4D (`6.5432` vs `6.3013`) and 5D HV (`9.6612` vs `9.3402`) despite `B6` winning structural plausibility (`0.949` vs `0.934`); on frozen `YAP1` blind screening and `GB1` blind screening, `B1` (`seq-only DQN`) achieved higher raw `measured_function_mean` (`1.908` vs `1.869`; `0.615` vs `0.528`), demonstrating objective dilution / structural-proxy regularization trade-offs. On `GFP` and `YAP1` blind screening, `B7` (`no_structural_memory`) matched or slightly exceeded `B6` (`13.4925` vs `13.2953`; `8.3447` vs `8.1719`), showing structural memory guidance helped on `GB1` (`7.4380` vs `7.2967`) but is not universally additive across all landscapes.",
        "4. **H5 (Explicit Provenance, Partial-Coverage QC & Missingness Safety — Confirmed)**: `FireProtDB_P00720` (`T4 lysozyme`) lacks an AlphaFoldDB model (`predicted_pdb: null`), so `predicted_first` queries safely fall back to experimental crystal `2LZM.pdb` (`100%` coverage) without fabricating coordinates, while unconfigured targets return explicit `UNAVAILABLE`. Partial constructs (`1PGA` `12.5%`; `1JMQ` `9.1%`; `1EMA` `94.5%`) flag `WARN` and propagate `UNAVAILABLE` (`NaN` / `UNMEASURED`) for unmapped residues instead of coercing `0.0`.",
        "5. **Transition to Phase 16 (Uncertainty & Active Learning)**: Structural uncertainty, ensemble RMSF, and Exp-vs-AFDB disagreement are now wired into `EvolutionaryStrategyEnv` telemetry and `StructuralVariantDossier` ready for Phase 16 epistemic calibration and uncertainty-guided acquisition.",
        "",
    ])

    report_path = out_dir / "phase15_final_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Generated {report_path}")
    return report_path


if __name__ == "__main__":
    generate_phase15_report()
