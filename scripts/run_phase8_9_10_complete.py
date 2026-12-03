"""Phase 9.1 Locked Blind Multi-Mutant Experimental Discovery & Phase 8/10 Integration Suite.

Implements the strict, zero-leakage experimental discovery verification protocol:
  1. Strict Mutation-Order Partitioning:
     - GFP (`GFP_AEQVI_Sarkisyan_2016`): learns ONLY from WT + single mutants (`1,081` order<=1);
       withholds ALL `49,946` measured multi-mutants (`order>=2`).
     - GB1 (`SPG1_STRSG_Olson_2014`): learns ONLY from WT + single mutants (`1,045` order==1);
       withholds ALL `535,917` measured double mutants (`order==2`).
  2. Genuine PLM Closed-Loop Integration & Ablation (`PLMClosedLoopSurrogate`):
     - Fits `EndToEndPLMPredictor` (ESM-2 150M LoRA) strictly on single-mutant splits on GPU.
     - Computes live ESM-2 conditional multi-mutant + WT-marginal log-odds (`EvidenceType.PLM_DERIVED`).
     - Audits out-of-distribution generalization from single mutants to blind multi-mutants vs.
       `TabularBootstrapSurrogate`.
  3. Three Verification Experiments under Paired Seeds `(42, 101, 202, 303, 404)` & Matched Budget (`N_eval=180`):
     - Experiment 9.1A: Unconstrained De Novo Discovery -> Frozen Archive -> Exact-Match Evaluation
       (unmeasured variants strictly preserved as `UNMEASURED`).
     - Experiment 9.1B: Blind Unlabeled Multi-Mutant Pool Screening -> Frozen Archive -> Exact-Match
       Evaluation (100% real measured experimental labels post-freeze).
     - Experiment 9.1C: Ablation comparing Substitution-Only vs. Genuine PLM-Informed Closed-Loop Evolution.
  4. Hardened Template Geometric Screening (`1EMA`, `1PGA`, `EvidenceType.INFERRED`), Complete Markov-State
     Checkpoint Recovery Equivalence, Deterministic Replay, and Phase 10 Interactive Platform Export.
"""

from __future__ import annotations

from dataclasses import asdict
import csv
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evanthea.data.ingestion import ProteinGymIngestor
from evanthea.data.schemas import Mutation, ProteinRecord, VariantRecord
from evanthea.orchestrator import (
    EvolutionExperimentReport,
    EvolutionOrchestrator,
    OrchestratorConfig,
    verify_checkpoint_recovery_equivalence,
    verify_deterministic_replay,
)
from evanthea.platform.dashboard import generate_research_platform_html
from evanthea.predictors.closed_loop_plm import (
    LandscapeSurrogate,
    PLMClosedLoopSurrogate,
    TabularBootstrapSurrogate,
)
from evanthea.protein.sequence import apply_mutations, parse_mutation_string, validate_amino_acid_string
from evanthea.structure.evaluator import StructuralValidator
from evanthea.structure.predictor import ExperimentalTemplateStructurePredictor
from evanthea.verification import (
    AlgorithmBenchmarkStats,
    CalibrationAndExploitationAudit,
    ExactMatchExperimentalEvaluator,
    audit_surrogate_calibration,
    canonical_mutation_key,
    create_locked_blind_order_partition,
    run_multi_seed_verification_on_target,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase9_1")


def load_fasta(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return validate_amino_acid_string("".join(line.strip() for line in f if not line.startswith(">")).upper())


def load_gfp_locked_blind_data(val_fraction: float = 0.15, seed: int = 42) -> Dict[str, Any]:
    """Loads full 51,027-variant GFP dataset under locked Phase 9.1 single-vs-multi partition."""
    wt = load_fasta(Path("data/raw/uniprot/P42212.fasta"))
    protein = ProteinRecord(
        id="GFP",
        name="Green Fluorescent Protein (avGFP)",
        organism="A. victoria",
        wildtype_sequence=wt,
        length=len(wt),
    )
    vars_all, _ = ProteinGymIngestor(protein).ingest_csv(Path("data/raw/proteingym/GFP_AEQVI_Sarkisyan_2016.csv"))
    part = create_locked_blind_order_partition("GFP_AEQVI_Sarkisyan_2016", vars_all, val_fraction=val_fraction, seed=seed)
    evaluator = ExactMatchExperimentalEvaluator("GFP_AEQVI_Sarkisyan_2016", part.withheld_multi_variants)
    return {
        "protein": protein,
        "train_single": part.train_single_variants,
        "val_single": part.val_single_variants,
        "multi_eval_sample": part.withheld_multi_variants,
        "unlabeled_library": [(v.mutated_sequence, v.mutations) for v in part.withheld_multi_variants],
        "exact_evaluator": evaluator,
        "q95_threshold": part.withheld_multi_q95_threshold,
        "best_single_score": part.best_single_experimental_score,
        "pdb_path": Path("data/raw/pdb/1EMA.pdb"),
        "pdb_id": "1EMA",
        "allowed_positions": sorted({m.position_1based for v in part.train_single_variants + part.val_single_variants for m in v.mutations}),
    }


def load_gb1_locked_blind_data(val_fraction: float = 0.15, seed: int = 42, library_sample_size: int = 25000) -> Dict[str, Any]:
    """Loads full 536,962-variant GB1 Olson 2014 dataset under locked Phase 9.1 single-vs-double partition."""
    fp_csv = Path("data/raw/fireprotdb/fireprotdb_results.csv")
    fp_df = pd.read_csv(fp_csv, usecols=["uniprot_id", "sequence"], low_memory=False)
    wt_chars = list(str(fp_df[(fp_df["uniprot_id"] == "P06654") & fp_df["sequence"].notna()]["sequence"].iloc[0]).strip().upper())
    wt_chars[227] = "Q"  # Canonical WT at position 228 in Olson et al. (2014) SPG1_STRSG DMS
    wt = validate_amino_acid_string("".join(wt_chars))

    protein = ProteinRecord(
        id="GB1",
        name="Protein G B1 Domain (Olson et al. 2014 DMS)",
        organism="Streptococcus sp.",
        wildtype_sequence=wt,
        length=len(wt),
    )

    df = pd.read_csv(Path("data/raw/proteingym/SPG1_STRSG_Olson_2014.csv"), usecols=["mutant", "DMS_score"])
    df = df[df["DMS_score"].notna()].copy()
    is_single = ~df["mutant"].str.contains(":", regex=False)

    single_rows = df[is_single]
    multi_rows = df[~is_single]

    singles: List[VariantRecord] = []
    for idx, row in single_rows.iterrows():
        mut_str = str(row["mutant"]).strip()
        muts = parse_mutation_string(mut_str)
        seq = apply_mutations(wt, muts)
        singles.append(
            VariantRecord(
                variant_id=f"GB1_{mut_str}",
                protein_id=protein.id,
                mutations=muts,
                mutated_sequence=seq,
                raw_score=float(row["DMS_score"]),
            )
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(singles))
    n_val = max(1, int(round(len(singles) * val_fraction)))
    val_single = [singles[i] for i in perm[:n_val]]
    train_single = [singles[i] for i in perm[n_val:]]

    # Build fast exact-match index over ALL 535,917 held-out double mutants
    fast_tuples: List[Tuple[str, Optional[str], int, float]] = []
    multi_mut_strs = multi_rows["mutant"].tolist()
    multi_scores = multi_rows["DMS_score"].astype(float).tolist()
    for m_str, sc in zip(multi_mut_strs, multi_scores):
        parts = m_str.split(":")
        parts_sorted = sorted(parts, key=lambda p: (int(p[1:-1]), p[-1]))
        fast_tuples.append((":".join(parts_sorted), None, len(parts), sc))

    exact_evaluator = ExactMatchExperimentalEvaluator("SPG1_STRSG_Olson_2014", fast_tuples=fast_tuples)

    # Sample representative VariantRecord sample for fast surrogate calibration audit + unlabeled pool for 9.1B
    n_lib = min(library_sample_size, len(multi_mut_strs))
    sample_idx = rng.choice(len(multi_mut_strs), size=n_lib, replace=False)
    multi_eval_sample: List[VariantRecord] = []
    unlabeled_library: List[Tuple[str, List[Mutation]]] = []
    for pos_in_list, idx_raw in enumerate(sample_idx):
        m_str = multi_mut_strs[int(idx_raw)]
        sc = multi_scores[int(idx_raw)]
        muts = parse_mutation_string(m_str)
        seq = apply_mutations(wt, muts)
        unlabeled_library.append((seq, muts))
        if pos_in_list < 1500:
            multi_eval_sample.append(
                VariantRecord(
                    variant_id=f"GB1_{m_str}",
                    protein_id=protein.id,
                    mutations=muts,
                    mutated_sequence=seq,
                    raw_score=float(sc),
                )
            )

    best_single_score = float(np.max([v.raw_score for v in singles if v.raw_score is not None]))
    q95_threshold = float(np.quantile(np.asarray(multi_scores, dtype=np.float64), 0.95))

    return {
        "protein": protein,
        "train_single": train_single,
        "val_single": val_single,
        "multi_eval_sample": multi_eval_sample,
        "unlabeled_library": unlabeled_library,
        "exact_evaluator": exact_evaluator,
        "q95_threshold": q95_threshold,
        "best_single_score": best_single_score,
        "pdb_path": Path("data/raw/pdb/1PGA.pdb"),
        "pdb_id": "1PGA",
        "allowed_positions": list(range(228, 283)),
    }


def _stats_row_dict(exp_label: str, s: AlgorithmBenchmarkStats) -> Dict[str, Any]:
    d = asdict(s)
    d["experiment"] = exp_label
    return d


def main() -> None:
    p8_dir = Path("reports/phase8")
    p9_dir = Path("reports/phase9")
    p10_dir = Path("reports/phase10")
    ckpt_verify_dir = Path("reports/phase8/checkpoints_verify")
    for d in [p8_dir, p9_dir, p10_dir, ckpt_verify_dir]:
        d.mkdir(parents=True, exist_ok=True)

    seeds = (42, 101, 202, 303, 404)
    budget = 180

    target_loaders = [
        ("GFP", load_gfp_locked_blind_data),
        ("GB1", load_gb1_locked_blind_data),
    ]

    all_benchmark_rows: List[Dict[str, Any]] = []
    all_calibration_audits: List[CalibrationAndExploitationAudit] = []
    ablation_rows: List[Dict[str, Any]] = []
    adaptive_reports: Dict[str, EvolutionExperimentReport] = {}
    platform_targets_payload: Dict[str, Any] = {}

    for tgt, loader_fn in target_loaders:
        logger.info(f"================ Phase 9.1 Locked Blind Discovery on {tgt} ================")
        data = loader_fn()
        protein: ProteinRecord = data["protein"]
        train_single: List[VariantRecord] = data["train_single"]
        val_single: List[VariantRecord] = data["val_single"]
        multi_eval_sample: List[VariantRecord] = data["multi_eval_sample"]
        unlabeled_library: List[Tuple[str, List[Mutation]]] = data["unlabeled_library"]
        exact_evaluator: ExactMatchExperimentalEvaluator = data["exact_evaluator"]
        q95_threshold: float = data["q95_threshold"]
        best_single_score: float = data["best_single_score"]
        allowed_pos: List[int] = data["allowed_positions"]

        logger.info(
            f"[{tgt}] Partition: train_single={len(train_single)}, val_single={len(val_single)}, "
            f"withheld_multi_exact_index={exact_evaluator.total_measured_records}, "
            f"best_single={best_single_score:.4f}, multi_q95={q95_threshold:.4f}"
        )

        # 1. Fit lightweight Substitution Surrogate strictly on WT + single mutants
        tab_surrogate = TabularBootstrapSurrogate(protein.wildtype_sequence, n_estimators=7, seed=42).fit_variants(
            train_single, val_variants=val_single
        )
        tab_audit = audit_surrogate_calibration(tgt, tab_surrogate, val_single, multi_eval_sample)
        all_calibration_audits.append(tab_audit)

        # 2. Fit genuine End-to-End ESM-2 LoRA + Live Conditional LLR Surrogate strictly on single mutants
        plm_surrogate = PLMClosedLoopSurrogate(
            wildtype_sequence=protein.wildtype_sequence,
            checkpoint="facebook/esm2_t30_150M_UR50D",
            plm_weight=0.55,
            e2e_max_epochs=10,
            e2e_lora_r=8,
            e2e_lora_layers=4,
            e2e_batch_size=32,
            e2e_max_seq_len=256,
            mc_dropout_passes=4,
            seed=42,
        ).fit_variants(train_single, val_variants=val_single)
        plm_audit = audit_surrogate_calibration(tgt, plm_surrogate, val_single, multi_eval_sample)
        all_calibration_audits.append(plm_audit)

        logger.info(
            f"[{tgt}] Out-of-Distribution Audit (Train Single -> Blind Multi >=2) | "
            f"Tabular Blind ρ={tab_audit.blind_multi_spearman:.4f} | "
            f"PLM_ClosedLoop Blind ρ={plm_audit.blind_multi_spearman:.4f} (r={plm_audit.blind_multi_pearson:.4f})"
        )

        # 3. Hardened Template Geometric Screen (EvidenceType.INFERRED, non-fold)
        tmpl_pred = ExperimentalTemplateStructurePredictor(
            pdb_path_or_text=data["pdb_path"],
            wildtype_sequence=protein.wildtype_sequence,
            pdb_id=data["pdb_id"],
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
        validator.set_reference_from_text(tmpl_pred.canonical_reference_pdb, structure_id=f"{data['pdb_id']}_WT")

        # 4. Verify Deterministic Replay AND Interrupted Checkpoint Recovery Equivalence
        verify_cfg = OrchestratorConfig(
            protein_id=protein.id,
            algorithm="adaptive_closed_loop",
            population_size=16,
            max_generations=5,
            max_evaluations=80,
            max_mutations_per_variant=2,
            top_k_structural_validation=6,
            seed=42,
        )
        replay_ok = verify_deterministic_replay(protein, tab_surrogate, verify_cfg, structural_validator=validator)
        ckpt_ok = verify_checkpoint_recovery_equivalence(
            protein,
            tab_surrogate,
            verify_cfg,
            interrupt_generation=2,
            checkpoint_dir=ckpt_verify_dir / tgt,
            structural_validator=validator,
        )
        logger.info(f"[{tgt}] Deterministic Replay={replay_ok} | Interrupted Checkpoint Recovery Equivalence={ckpt_ok}")
        assert replay_ok and ckpt_ok, f"Reproducibility verification failed on {tgt}!"

        # 5. Experiment 9.1A: Open-Ended De Novo Discovery -> Freeze -> Exact Match Evaluation (PLM Surrogate)
        logger.info(f"[{tgt}] Running Exp 9.1A (Unconstrained De Novo Blind Discovery, 6 algos x 5 seeds)...")
        stats_denovo, reps_denovo = run_multi_seed_verification_on_target(
            protein=protein,
            surrogate=plm_surrogate,
            structural_validator=validator,
            exact_evaluator=exact_evaluator,
            withheld_multi_q95_threshold=q95_threshold,
            best_single_score=best_single_score,
            allowed_positions_1based=allowed_pos,
            seeds=seeds,
            budget_evaluations=budget,
            population_size=20,
            max_generations=9,
            max_mutations_per_variant=2,
            candidate_library=None,
        )
        for s in stats_denovo:
            all_benchmark_rows.append(_stats_row_dict("9.1A_DeNovo_ExactMatch", s))

        # 6. Experiment 9.1B: Blind Unlabeled Multi-Mutant Library Active Discovery -> Exact Match Evaluation (PLM Surrogate)
        logger.info(f"[{tgt}] Running Exp 9.1B (Blind Held-Out Multi-Mutant Library Screening, 6 algos x 5 seeds)...")
        stats_lib, reps_lib = run_multi_seed_verification_on_target(
            protein=protein,
            surrogate=plm_surrogate,
            structural_validator=validator,
            exact_evaluator=exact_evaluator,
            withheld_multi_q95_threshold=q95_threshold,
            best_single_score=best_single_score,
            allowed_positions_1based=allowed_pos,
            seeds=seeds,
            budget_evaluations=budget,
            population_size=20,
            max_generations=9,
            max_mutations_per_variant=2,
            candidate_library=unlabeled_library,
        )
        for s in stats_lib:
            all_benchmark_rows.append(_stats_row_dict("9.1B_BlindLibrary_ExactMatch", s))

        # 7. Experiment 9.1C: Closed-Loop Ablation (TabularBootstrapSurrogate vs PLMClosedLoopSurrogate)
        logger.info(f"[{tgt}] Running Exp 9.1C (PLM vs Substitution-Only Closed-Loop Ablation)...")
        stats_tab_lib, _ = run_multi_seed_verification_on_target(
            protein=protein,
            surrogate=tab_surrogate,
            structural_validator=validator,
            exact_evaluator=exact_evaluator,
            withheld_multi_q95_threshold=q95_threshold,
            best_single_score=best_single_score,
            allowed_positions_1based=allowed_pos,
            seeds=seeds,
            budget_evaluations=budget,
            population_size=20,
            max_generations=9,
            max_mutations_per_variant=2,
            candidate_library=unlabeled_library,
            algorithms=("adaptive_closed_loop",),
        )
        ablation_rows.append(_stats_row_dict("9.1C_Ablation_SubstitutionOnly", stats_tab_lib[0]))
        plm_adapt_stat = next(s for s in stats_lib if s.algorithm == "adaptive_closed_loop")
        ablation_rows.append(_stats_row_dict("9.1C_Ablation_PLM_ClosedLoop", plm_adapt_stat))

        # Store representative reports cleanly (GB1 de novo uses 100% real exact matches; GFP library uses 100% real exact matches; also expose both!)
        primary_stats = stats_denovo if tgt == "GB1" else stats_lib
        primary_reps = reps_denovo if tgt == "GB1" else reps_lib
        adaptive_reports[f"{tgt}_DeNovo"] = reps_denovo["adaptive_closed_loop"]
        adaptive_reports[f"{tgt}_BlindLibrary"] = reps_lib["adaptive_closed_loop"]

        ca_coords = [[float(r["atoms"]["CA"][0]), float(r["atoms"]["CA"][1])] for r in tmpl_pred.template_residues[:120]]
        platform_targets_payload[tgt] = {
            "name": protein.name,
            "pdb_id": data["pdb_id"],
            "wildtype_sequence": protein.wildtype_sequence,
            "adaptive_report": primary_reps["adaptive_closed_loop"].to_dict(),
            "calibration_audit": asdict(plm_audit),
            "benchmark_stats": [asdict(s) for s in primary_stats],
            "algorithm_trajectories": {
                algo_k: [float(g.best_uncertainty_adjusted_fitness) for g in r.generation_telemetry]
                for algo_k, r in primary_reps.items()
            },
            "pdb_snippet": tmpl_pred.canonical_reference_pdb,
            "ca_preview": ca_coords,
        }

    # Save Phase 8 Markdown & JSON Reports
    p8_md = [
        "# Phase 8: Unified Closed-Loop Evolution Engine Reports (Zero Pseudo-Oracle)",
        "",
        "Generated strictly using real single-mutant training (`order <= 1`) and `PLMClosedLoopSurrogate` (`EndToEndPLMPredictor` LoRA + Live `ESM-2` Conditional LLR).",
        "All archives are frozen prior to post-hoc independent exact-match evaluation against real withheld multi-mutant DMS assays (`UNMEASURED` candidates explicitly preserved).",
        "",
    ]
    for key, rep in adaptive_reports.items():
        p8_md.append(f"<!-- Section: {key} -->")
        p8_md.append(rep.render_markdown())
        p8_md.append("\n---\n")
    (p8_dir / "closed_loop_evolution_report.md").write_text("\n".join(p8_md), encoding="utf-8")
    with open(p8_dir / "validated_candidate_archive.json", "w", encoding="utf-8") as f:
        json.dump({k: v.to_dict() for k, v in adaptive_reports.items()}, f, indent=2)

    # Save Phase 9.1 CSV & Comprehensive Markdown Report
    p9_csv = p9_dir / "scientific_verification_benchmark.csv"
    combined_csv_rows = all_benchmark_rows + ablation_rows
    with open(p9_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(combined_csv_rows[0].keys()))
        writer.writeheader()
        for row in combined_csv_rows:
            writer.writerow(row)

    def _fmt_opt(val: Optional[float], ci: Optional[float] = None) -> str:
        if val is None:
            return "UNMEASURED"
        if ci is not None:
            return f"{val:.4f} ± {ci:.4f}"
        return f"{val:.4f}"

    p9_md = [
        "# Phase 9.1: Locked Blind Multi-Mutant Experimental Discovery Verification",
        "",
        "## Experimental Protocol & Scientific Safeguards",
        "- **Zero Search-Time Pseudo-Oracle**: `evaluate_true_oracle` removed permanently; optimizers observe only surrogate predictions, epistemic uncertainty, and live ESM-2 evolutionary log-odds.",
        "- **Locked Mutation-Order Partitioning**: Trained strictly on WT + single mutants (`order <= 1`); **100% of measured doubles, triples, and higher-order mutants** (`49,946` GFP multi-mutants; `535,917` GB1 double mutants) withheld during training and search.",
        "- **Frozen Archive Exact-Match Evaluation**: Candidate archives are frozen before lookup via `ExactMatchExperimentalEvaluator`; unmeasured sequences stay explicitly `" + "`UNMEASURED`" + "`.",
        "- **Paired Statistical Rigor**: Exact Top-5% threshold (`np.quantile(..., 0.95)`), paired two-sided t-test (`ttest_rel`), Wilcoxon signed-rank, paired Cohen's $d_z$, and **Holm-Bonferroni** family-wise error correction across paired seeds (`42, 101, 202, 303, 404`).",
        "- **Honest Geometric Structural Screen**: Crystal templates (`1EMA`, `1PGA`) aligned via `Bio.Align.PairwiseAligner` and explicitly typed `EvidenceType.INFERRED` (steric screen, not de novo mutant fold prediction).",
        "",
        "## 1. Out-of-Distribution Generalization: Trained on Single Mutants -> Evaluated on Blind Multi-Mutants",
        "",
        "| Target | Surrogate Backend | Val Single ρ | Blind Multi Tested ($k\\ge 2$) | Blind Multi Spearman (ρ) | Blind Multi Pearson (r) | Uncertainty–Error ρ | ECE |",
        "|---|---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for a in all_calibration_audits:
        p9_md.append(
            f"| **{a.target_protein}** | `{a.surrogate_name}` | {a.val_single_spearman:.4f} | {a.n_blind_multi_test} | "
            f"**{a.blind_multi_spearman:.4f}** | {a.blind_multi_pearson:.4f} | {a.uncertainty_error_spearman:.4f} | {a.expected_calibration_error:.4f} |"
        )

    for exp_title, exp_tag in [
        ("2. Experiment 9.1A — Open-Ended De Novo Blind Discovery -> Exact-Match Audit", "9.1A_DeNovo_ExactMatch"),
        ("3. Experiment 9.1B — Blind Unlabeled Multi-Mutant Library Active Discovery -> Exact-Match Audit", "9.1B_BlindLibrary_ExactMatch"),
    ]:
        p9_md.extend([
            "",
            f"## {exp_title}",
            "",
            "| Target | Algorithm | Exact Measured Coverage | Exact Measured Top-1 (Mean ± CI95) | Exact Archive Mean (±CI95) | Top-5% Hit Rate (q95) | Beat Best Single | Screen Pass | Paired Holm $p$ vs EVANTHEA ($d_z$) |",
            "|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])
        for row in [r for r in all_benchmark_rows if r["experiment"] == exp_tag]:
            if row["algorithm"] == "adaptive_closed_loop":
                p_str = "**Reference**"
            elif row["p_value_holm_corrected"] is None:
                p_str = "N/A (Unmeasured)"
            else:
                p_str = f"$p_{{holm}}={row['p_value_holm_corrected']:.2e}$ ($d_z={row['paired_cohens_dz']:.2f}$)"
            b = "**" if row["algorithm"] == "adaptive_closed_loop" else ""
            p9_md.append(
                f"| **{row['target_protein']}** | `{row['algorithm']}` | {row['exact_measured_archive_fraction']*100:.1f}% | "
                f"{b}{_fmt_opt(row['measured_top1_mean'], row['measured_top1_ci95'])}{b} | "
                f"{b}{_fmt_opt(row['measured_archive_mean'], row['measured_archive_ci95'])}{b} | "
                f"**{row['top5pct_measured_hit_rate']*100:.1f}%** | {row['beats_best_single_rate']*100:.1f}% | "
                f"{row['screen_pass_rate_mean']*100:.1f}% | {p_str} |"
            )

    p9_md.extend([
        "",
        "## 4. Experiment 9.1C — Closed-Loop Ablation: Substitution-Only vs. Genuine PLM Integration",
        "",
        "| Target | Surrogate Variant | Exact Measured Top-1 | Exact Archive Mean | Top-5% Hit Rate (q95) | Beat Best Single |",
        "|---|---|:---:|:---:|:---:|:---:|",
    ])
    for row in ablation_rows:
        p9_md.append(
            f"| **{row['target_protein']}** | `{row['surrogate_name']}` | "
            f"{_fmt_opt(row['measured_top1_mean'], row['measured_top1_ci95'])} | "
            f"{_fmt_opt(row['measured_archive_mean'], row['measured_archive_ci95'])} | "
            f"**{row['top5pct_measured_hit_rate']*100:.1f}%** | {row['beats_best_single_rate']*100:.1f}% |"
        )

    (p9_dir / "scientific_verification_report.md").write_text("\n".join(p9_md) + "\n", encoding="utf-8")

    # Save Phase 10 Interactive Platform HTML
    html_path = generate_research_platform_html(
        platform_payload={"targets": platform_targets_payload},
        output_path=p10_dir / "evanthea_research_platform.html",
    )
    logger.info(f"Generated Phase 10 Platform at {html_path} ({html_path.stat().st_size} bytes).")
    print("DONE_PHASE_9_1_BLIND_DISCOVERY")


if __name__ == "__main__":
    main()
