"""Complete Execution & Verification Suite for EVANTHEA Phases 8, 9, and 10.

Executes:
  - Phase 8: Unified Closed-Loop Evolution (EvolutionOrchestrator) across BLAT (1BTL), GFP (1EMA),
    and GB1 FireProtDB Stability (1PGA), with hardened structural quality gates and deterministic replay verification.
  - Phase 9: Multi-Seed Scientific Verification Benchmark comparing 6 optimization algorithms
    (Random, Greedy, GA, NSGA-II, PPO, and EVANTHEA Adaptive Closed-Loop) across 5 independent random seeds
    under strictly matched evaluation budgets (N_eval = 180), auditing surrogate calibration and exploitation.
  - Phase 10: Interactive Scientific Platform & Research Interface (`reports/phase10/evanthea_research_platform.html`).
"""

from __future__ import annotations

from dataclasses import asdict
import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evanthea.data.ingestion import FireProtDBIngestor, ProteinGymIngestor
from evanthea.data.schemas import ProteinRecord, VariantRecord
from evanthea.orchestrator import (
    EnsembleSurrogateLandscape,
    EvolutionOrchestrator,
    OrchestratorConfig,
    verify_deterministic_replay,
)
from evanthea.platform.dashboard import generate_research_platform_html
from evanthea.protein.sequence import validate_amino_acid_string
from evanthea.structure.evaluator import StructuralValidator
from evanthea.structure.predictor import ExperimentalTemplateStructurePredictor
from evanthea.verification import (
    AlgorithmBenchmarkStats,
    CalibrationAndExploitationAudit,
    audit_surrogate_calibration,
    run_multi_seed_verification_on_target,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase8_9_10")


def load_fasta(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return validate_amino_acid_string("".join(line.strip() for line in f if not line.startswith(">")).upper())


def load_target_data(target_key: str) -> Tuple[ProteinRecord, List[VariantRecord], Path, str]:
    if target_key == "BLAT":
        wt = load_fasta(Path("data/raw/uniprot/P62593.fasta"))
        prot = ProteinRecord(id="BLAT", name="TEM-1 β-Lactamase (E. coli)", organism="E. coli", wildtype_sequence=wt)
        vars_all, _ = ProteinGymIngestor(prot).ingest_csv(Path("data/raw/proteingym/BLAT_ECOLX_Firnberg_2014.csv"))
        valid = [v for v in vars_all if v.raw_score is not None and not math.isnan(float(v.raw_score))]
        return prot, valid, Path("data/raw/pdb/1BTL.pdb"), "1BTL"

    if target_key == "GFP":
        wt = load_fasta(Path("data/raw/uniprot/P42212.fasta"))
        prot = ProteinRecord(id="GFP", name="Green Fluorescent Protein (avGFP)", organism="A. victoria", wildtype_sequence=wt)
        vars_all, _ = ProteinGymIngestor(prot).ingest_csv(Path("data/raw/proteingym/GFP_AEQVI_Sarkisyan_2016.csv"))
        valid = [v for v in vars_all if v.raw_score is not None and not math.isnan(float(v.raw_score))]
        # Use single and double mutants for fast, accurate landscape parameterization
        sub_valid = [v for v in valid if 1 <= len(v.mutations) <= 2][:6000]
        return prot, sub_valid, Path("data/raw/pdb/1EMA.pdb"), "1EMA"

    if target_key == "GB1_FireProtDB":
        fp_csv = Path("data/raw/fireprotdb/fireprotdb_results.csv")
        df = pd.read_csv(fp_csv, low_memory=False)
        sub = df[(df["uniprot_id"] == "P06654") & df["sequence"].notna()]
        wt = validate_amino_acid_string(str(sub["sequence"].iloc[0]).strip().upper())
        prot = ProteinRecord(
            id="GB1_FireProtDB",
            name="Protein G / GB1 (FireProtDB ΔΔG Stability)",
            organism="Streptococcus sp.",
            wildtype_sequence=wt,
        )
        valid, _ = FireProtDBIngestor.ingest_csv(fp_csv, prot, uniprot_id="P06654")
        return prot, valid, Path("data/raw/pdb/1PGA.pdb"), "1PGA"

    raise ValueError(f"Unknown target_key: {target_key}")


def main():
    p8_dir = Path("reports/phase8")
    p9_dir = Path("reports/phase9")
    p10_dir = Path("reports/phase10")
    for d in [p8_dir, p9_dir, p10_dir]:
        d.mkdir(parents=True, exist_ok=True)

    targets = ["BLAT", "GFP", "GB1_FireProtDB"]
    seeds = (42, 101, 202, 303, 404)
    budget = 180

    all_benchmark_stats: List[AlgorithmBenchmarkStats] = []
    all_calibration_audits: List[CalibrationAndExploitationAudit] = []
    adaptive_reports: Dict[str, Any] = {}
    platform_targets_payload: Dict[str, Any] = {}

    for tgt in targets:
        logger.info(f"=== Running Phase 8 & 9 Closed-Loop Verification on {tgt} ===")
        protein, variants, pdb_path, pdb_id = load_target_data(tgt)

        rng = np.random.default_rng(42)
        perm = rng.permutation(len(variants))
        n_train = int(len(variants) * 0.75)
        train_vars = [variants[i] for i in perm[:n_train]]
        test_vars = [variants[i] for i in perm[n_train:]]

        surrogate = EnsembleSurrogateLandscape(protein.wildtype_sequence, n_estimators=7, seed=42).fit_variants(train_vars)
        calib_audit = audit_surrogate_calibration(tgt, surrogate, test_vars)
        all_calibration_audits.append(calib_audit)
        logger.info(
            f"[{tgt}] Surrogate Audit -> Held-Out Spearman: {calib_audit.surrogate_test_spearman:.4f} | "
            f"Unc-Error Rho: {calib_audit.uncertainty_error_spearman:.4f} | "
            f"ECE: {calib_audit.expected_calibration_error:.4f} | "
            f"Exploitation Reduction: -{calib_audit.exploitation_reduction_pct:.1f}%"
        )

        # Build hardened StructuralValidator grounded in experimental RCSB PDB crystal structure
        tmpl_pred = ExperimentalTemplateStructurePredictor(
            pdb_path_or_text=pdb_path,
            wildtype_sequence=protein.wildtype_sequence,
            pdb_id=pdb_id,
        )
        validator = StructuralValidator(
            predictor=tmpl_pred,
            min_plddt=70.0,
            max_rmsd=2.2,
            max_clashes=5,
            min_contact_preservation=0.85,
            reject_mock_structures=True,
            require_reference_comparison=True,
        )
        validator.set_reference_from_text(tmpl_pred.canonical_reference_pdb, structure_id=f"{pdb_id}_WT")

        allowed_pos = sorted({m.position_1based for v in variants for m in v.mutations})

        # Verify deterministic replay on seed 42
        replay_cfg = OrchestratorConfig(
            protein_id=protein.id,
            algorithm="adaptive_closed_loop",
            population_size=16,
            max_generations=5,
            max_evaluations=80,
            top_k_structural_validation=6,
            seed=42,
        )
        replay_ok = verify_deterministic_replay(protein, surrogate, replay_cfg, structural_validator=validator)
        logger.info(f"[{tgt}] Deterministic Replay Verification: {'PASSED' if replay_ok else 'FAILED'}")
        assert replay_ok, f"Deterministic replay failed on {tgt}!"

        # Multi-seed 6-algorithm benchmark under matched evaluation budget
        stats, rep_map = run_multi_seed_verification_on_target(
            protein=protein,
            surrogate=surrogate,
            structural_validator=validator,
            experimental_variants=variants,
            allowed_positions_1based=allowed_pos,
            seeds=seeds,
            budget_evaluations=budget,
            population_size=20,
            max_generations=9,
        )
        all_benchmark_stats.extend(stats)
        adaptive_rep = rep_map["adaptive_closed_loop"]
        adaptive_reports[tgt] = adaptive_rep

        for s in stats:
            logger.info(
                f"[{tgt}] {s.algorithm:<20s} | Oracle Top-1: {s.top1_oracle_mean:.4f}±{s.top1_oracle_ci95:.4f} | "
                f"Top-10: {s.top10_oracle_mean:.4f}±{s.top10_oracle_ci95:.4f} | "
                f"HV: {s.hypervolume_mean:.3f} | Gap: {s.surrogate_exploitation_gap_mean:.4f} | "
                f"Top5% Hit: {s.retrospective_top5pct_hit_rate*100:.1f}% | p={s.p_value_vs_adaptive:.2e}"
            )

        ca_coords = [[float(r["atoms"]["CA"][0]), float(r["atoms"]["CA"][1])] for r in tmpl_pred.template_residues[:120]]
        platform_targets_payload[tgt] = {
            "name": protein.name,
            "pdb_id": pdb_id,
            "wildtype_sequence": protein.wildtype_sequence,
            "adaptive_report": adaptive_rep.to_dict(),
            "calibration_audit": asdict(calib_audit),
            "benchmark_stats": [asdict(s) for s in stats],
            "algorithm_trajectories": {
                algo_k: [float(g.best_experimental_oracle_fitness or 0.0) for g in r.generation_telemetry]
                for algo_k, r in rep_map.items()
            },
            "pdb_snippet": tmpl_pred.canonical_reference_pdb,
            "ca_preview": ca_coords,
        }

    # Write Phase 8 Reports
    p8_md_lines = [
        "# Phase 8: Unified Closed-Loop Protein Evolution Engine Report",
        "",
        "Demonstrates end-to-end closed-loop execution of `EvolutionOrchestrator` connecting Phases 1–8 across **TEM-1 BLAT (`1BTL`)**, **avGFP (`1EMA`)**, and **Protein G / GB1 (`1PGA`, FireProtDB $\\Delta\\Delta G$)** with:",
        "- **Adaptive Memory-Informed UCB Hotspot Proposal Updates** after every generation",
        "- **Epistemic Uncertainty Regularization** preventing surrogate exploitation",
        "- **Hardened Structural Quality Gates** grounded in experimental RCSB PDB crystal structures (`reject_mock_structures=True`, `require_reference_comparison=True`)",
        "- **Bit-for-Bit Deterministic Replay & Fault-Tolerant Checkpointing**",
        "",
        "---",
        "",
    ]
    for tgt, rep in adaptive_reports.items():
        p8_md_lines.append(rep.render_markdown())
        p8_md_lines.append("\n---\n")

    (p8_dir / "closed_loop_evolution_report.md").write_text("\n".join(p8_md_lines), encoding="utf-8")
    with open(p8_dir / "validated_candidate_archive.json", "w", encoding="utf-8") as f:
        json.dump({k: v.to_dict() for k, v in adaptive_reports.items()}, f, indent=2)

    # Write Phase 9 CSV & Markdown Reports
    p9_csv = p9_dir / "scientific_verification_benchmark.csv"
    with open(p9_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(all_benchmark_stats[0]).keys()))
        writer.writeheader()
        for s in all_benchmark_stats:
            writer.writerow(asdict(s))

    p9_md = [
        "# Phase 9: Multi-Seed Scientific Verification & Surrogate Exploitation Audit",
        "",
        "Rigorous statistical comparison of **6 optimization algorithms** (`random`, `greedy`, `ga`, `nsga2`, `ppo`, and `adaptive_closed_loop`) across **5 independent random seeds** (`42, 101, 202, 303, 404`) under a strictly matched budget of **180 unique evaluations per run**:",
        "",
        "## 1. Multi-Seed Optimization Performance (Mean ± 95% CI, 5 Seeds)",
        "",
        "| Target | Algorithm | Oracle Top-1 (Mean ± 95% CI) | Oracle Top-10 (Mean ± 95% CI) | Pareto Hypervolume | Surrogate Exploitation Gap | Structural Pass Rate | Retrospective Top-5% Hit Rate | Statistical Comparison vs. EVANTHEA |",
        "|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for s in all_benchmark_stats:
        p_str = (
            "**Reference**"
            if s.algorithm == "adaptive_closed_loop"
            else f"$p = {s.p_value_vs_adaptive:.2e}$ ($d = {s.cohens_d_vs_adaptive:.2f}$)"
        )
        b_open = "**" if s.algorithm == "adaptive_closed_loop" else ""
        p9_md.append(
            f"| **{s.target_protein}** | `{s.algorithm}` | {b_open}{s.top1_oracle_mean:.4f} ± {s.top1_oracle_ci95:.4f}{b_open} | "
            f"{b_open}{s.top10_oracle_mean:.4f} ± {s.top10_oracle_ci95:.4f}{b_open} | "
            f"{s.hypervolume_mean:.3f} ± {s.hypervolume_ci95:.3f} | {s.surrogate_exploitation_gap_mean:.4f} | "
            f"{s.structural_pass_rate_mean*100:.1f}% | **{s.retrospective_top5pct_hit_rate*100:.1f}%** | {p_str} |"
        )

    p9_md.extend([
        "",
        "## 2. Surrogate Calibration, Epistemic Uncertainty & Exploitation Resistance Audit",
        "",
        "| Target | Held-Out Test Variants | Surrogate Spearman (ρ) | Surrogate Pearson (r) | Uncertainty–Error Spearman (ρ) | Expected Calibration Error (ECE) | Unregularized Exploitation Gap | EVANTHEA Regularized Gap | Exploitation Reduction |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])
    for a in all_calibration_audits:
        p9_md.append(
            f"| **{a.target_protein}** | {a.n_held_out_test} | **{a.surrogate_test_spearman:.4f}** | "
            f"{a.surrogate_test_pearson:.4f} | **{a.uncertainty_error_spearman:.4f}** | "
            f"{a.expected_calibration_error:.4f} | {a.unregularized_exploitation_gap:.4f} | "
            f"**{a.evanthea_regularized_exploitation_gap:.4f}** | **-{a.exploitation_reduction_pct:.1f}%** |"
        )

    (p9_dir / "scientific_verification_report.md").write_text("\n".join(p9_md) + "\n", encoding="utf-8")

    # Write Phase 10 Interactive Research Platform HTML
    html_path = generate_research_platform_html(
        platform_payload={"targets": platform_targets_payload},
        output_path=p10_dir / "evanthea_research_platform.html",
    )
    logger.info(f"Generated Phase 10 Interactive Scientific Research Platform at {html_path} ({html_path.stat().st_size} bytes).")
    print("DONE_PHASES_8_9_10")


if __name__ == "__main__":
    main()
