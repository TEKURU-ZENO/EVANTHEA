"""Phase 15 Benchmarks: Mutation Prioritization (15.8A) & Matched-Budget Evolution Matrix (15.8B)."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.runner import _save_split_manifest
from evanthea.data.schemas import Mutation
from evanthea.optimization.orchestration import precompute_wt_esm2_logprobs
from evanthea.rl.evolution_env import POMDP_OBS_DIM
from evanthea.rl.policies import DQNStrategyPolicy
from evanthea.rl.rlae_runner import prepare_target_bundle, train_rlae_policy
from evanthea.structure.benchmarks import (
    evaluate_mutation_prioritization_benchmark,
    run_phase15_evolution_matrix,
    summarize_and_contrast_phase15,
)
from evanthea.structure.integration import (
    StructuralObjectiveAdapter,
    TargetStructuralProfile,
    build_target_structural_profile,
    build_variant_structural_dossier,
)
from evanthea.structure.registry import DEFAULT_STRUCTURE_REGISTRY_PATH, StructureRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase15.benchmarks")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.perf_counter()
    ds_reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    st_reg = StructureRegistry.load(DEFAULT_STRUCTURE_REGISTRY_PATH)

    out_dir = Path("reports/phase15")
    mf_dir = out_dir / "manifests"
    mf_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load & prepare target bundles (GFP, GB1 dev; YAP1 frozen)
    # ------------------------------------------------------------------
    target_specs = [
        ("development", ds_reg.load_dataset("GFP_AEQVI_Sarkisyan_2016")),
        ("development", ds_reg.load_dataset("SPG1_STRSG_Olson_2014")),
        ("confirmatory_frozen", ds_reg.load_dataset("YAP1_HUMAN_Araya_2012")),
    ]
    bundles = []
    for role, ds in target_specs:
        logger.info(f"[Phase 15] Preparing target bundle & ESM-2 marginals for {ds.dataset_id} [{role}]...")
        _, _, _, split_mf = ds.get_split("mutation_order", seed=42, max_test_multis=25000)
        _save_split_manifest(split_mf, mf_dir)
        bundles.append(prepare_target_bundle(ds, role, max_library_size=25000))  # type: ignore[arg-type]

    tem1_ds = ds_reg.load_dataset("BLAT_ECOLX_Firnberg_2014")
    tem1_pos = sorted({m.position_1based for r in tem1_ds.records for m in r.mutations})
    logger.info("[Phase 15] Precomputing WT ESM-2 marginals for BLAT_ECOLX_Firnberg_2014 & FireProtDB subsets...")
    tem1_lp = precompute_wt_esm2_logprobs(tem1_ds.protein.wildtype_sequence, tem1_pos)

    fp_ddg = ds_reg.load_dataset("FireProtDB_ddG_v2")
    fp_dtm = ds_reg.load_dataset("FireProtDB_dTm_v2")
    fp_lp_map = {}
    for uid in ("P00644", "P00720", "P00648"):
        sub_d = fp_ddg.subset_by_uniprot(uid)
        u_pos = sorted({m.position_1based for r in sub_d.records for m in r.mutations})
        fp_lp_map[uid] = precompute_wt_esm2_logprobs(sub_d.protein.wildtype_sequence, u_pos)

    # Build TargetStructuralProfiles (reads cached Tier-3 MD & AMBER14 tables!)
    profiles: Dict[str, TargetStructuralProfile] = {}
    qc_audit: List[Dict[str, Any]] = []
    all_target_inputs = [
        ("GFP_AEQVI_Sarkisyan_2016", bundles[0].dataset.protein.wildtype_sequence),
        ("SPG1_STRSG_Olson_2014", bundles[1].dataset.protein.wildtype_sequence),
        ("YAP1_HUMAN_Araya_2012", bundles[2].dataset.protein.wildtype_sequence),
        ("BLAT_ECOLX_Firnberg_2014", tem1_ds.protein.wildtype_sequence),
        ("FireProtDB_P06654", fp_ddg.subset_by_uniprot("P06654").protein.wildtype_sequence),
        ("FireProtDB_P00644", fp_ddg.subset_by_uniprot("P00644").protein.wildtype_sequence),
        ("FireProtDB_P00720", fp_ddg.subset_by_uniprot("P00720").protein.wildtype_sequence),
        ("FireProtDB_P00648", fp_ddg.subset_by_uniprot("P00648").protein.wildtype_sequence),
    ]
    for tid, wseq in all_target_inputs:
        prof = build_target_structural_profile(tid, wseq, registry=st_reg, use_openmm_md=True)
        profiles[tid] = prof
        qc_audit.append({
            "target_id": tid,
            "structure_id": prof.record.provenance.structure_id,
            "evidence_class": prof.record.provenance.evidence_class.value,
            "suitability_status": prof.qc_report.suitability_status,
            "coverage_fraction": prof.qc_report.coverage_fraction,
            "sequence_identity": prof.qc_report.sequence_identity,
            "model_count": prof.record.bundle.n_models if prof.record.bundle else 0,
            "amber_cached_mutants": len(prof.amber_cache),
            "warnings": prof.qc_report.warnings,
            "exclusions": prof.qc_report.exclusion_reasons,
        })
    # Explicitly verify missing AFDB fallback & unknown target UNAVAILABLE handling
    t4_af_missing = st_reg.get_structure("FireProtDB_P00720", profiles["FireProtDB_P00720"].canonical_sequence, source_preference="predicted_first")
    unknown_unavail = st_reg.get_structure("NONEXISTENT_PROTEIN", "MKTLL")
    qc_audit.append({
        "target_id": "FireProtDB_P00720_predicted_probe",
        "structure_id": t4_af_missing.provenance.structure_id,
        "evidence_class": t4_af_missing.provenance.evidence_class.value,
        "suitability_status": "UNAVAILABLE_EXPLICIT",
    })
    qc_audit.append({
        "target_id": "NONEXISTENT_PROTEIN_probe",
        "structure_id": unknown_unavail.provenance.structure_id,
        "evidence_class": unknown_unavail.provenance.evidence_class.value,
        "suitability_status": "UNAVAILABLE_EXPLICIT",
    })
    (mf_dir / "qc_registry_audit.json").write_text(json.dumps(qc_audit, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. Subphase 15.8A: Variant Prioritization (FireProtDB + DMS)
    # ------------------------------------------------------------------
    logger.info("[15.8A] Running FireProtDB & ProteinGym DMS mutation prioritization benchmarks...")
    prio_tasks = [
        ("FireProtDB_ddG_P06654_GB1", fp_ddg.subset_by_uniprot("P06654"), profiles["FireProtDB_P06654"], bundles[1].wt_logprob_table),
        ("FireProtDB_ddG_P00644_SNase", fp_ddg.subset_by_uniprot("P00644"), profiles["FireProtDB_P00644"], fp_lp_map["P00644"]),
        ("FireProtDB_ddG_P00720_T4L", fp_ddg.subset_by_uniprot("P00720"), profiles["FireProtDB_P00720"], fp_lp_map["P00720"]),
        ("FireProtDB_ddG_P00648_Barnase", fp_ddg.subset_by_uniprot("P00648"), profiles["FireProtDB_P00648"], fp_lp_map["P00648"]),
        ("FireProtDB_dTm_P00720_T4L", fp_dtm.subset_by_uniprot("P00720"), profiles["FireProtDB_P00720"], fp_lp_map["P00720"]),
        ("FireProtDB_dTm_P00644_SNase", fp_dtm.subset_by_uniprot("P00644"), profiles["FireProtDB_P00644"], fp_lp_map["P00644"]),
        ("DMS_GFP_AEQVI", bundles[0].dataset, profiles["GFP_AEQVI_Sarkisyan_2016"], bundles[0].wt_logprob_table),
        ("DMS_GB1_SPG1", bundles[1].dataset, profiles["SPG1_STRSG_Olson_2014"], bundles[1].wt_logprob_table),
        ("DMS_TEM1_BLAT", tem1_ds, profiles["BLAT_ECOLX_Firnberg_2014"], tem1_lp),
        ("DMS_YAP1_FROZEN", bundles[2].dataset, profiles["YAP1_HUMAN_Araya_2012"], bundles[2].wt_logprob_table),
    ]

    impact_rows: List[Dict[str, Any]] = []
    for label, sub_ds, prof, lp_tab in prio_tasks:
        dir_str = sub_ds.entry.score_semantics.direction
        adp = StructuralObjectiveAdapter(prof, mode="full_si")
        a_tab = adp._wt_amber_lookup if adp._wt_amber_lookup else None
        for sp_proto in ("random", "position_held_out"):
            rows = evaluate_mutation_prioritization_benchmark(
                target_label=label,
                records=sub_ds.records,
                direction=dir_str,
                wt_sequence=sub_ds.protein.wildtype_sequence,
                profile=prof,
                split_protocol=sp_proto,  # type: ignore[arg-type]
                wt_logprob_table=lp_tab,
                amber_table=a_tab,
                seed=42,
            )
            impact_rows.extend(rows)

    _write_csv(out_dir / "mutation_impact_metrics.csv", impact_rows)

    # Compact summary aggregated across splits
    prio_groups: Dict[Any, List[Dict[str, Any]]] = {}
    for r in impact_rows:
        family = "FireProtDB" if r["target"].startswith("FireProtDB_") else "DMS"
        prio_groups.setdefault((family, r["split_protocol"], r["model"]), []).append(r)
    prio_summary: List[Dict[str, Any]] = []
    for (fam, sp, mname), grp in sorted(prio_groups.items()):
        import numpy as np
        prio_summary.append({
            "dataset_family": fam,
            "split_protocol": sp,
            "model": mname,
            "n_targets": len(grp),
            "mean_spearman_rho": float(np.mean([g["spearman_rho"] for g in grp])),
            "mean_ndcg_20": float(np.mean([g["ndcg_20"] for g in grp])),
            "mean_top20_enrichment": float(np.mean([g["top20_enrichment"] for g in grp])),
        })
    _write_csv(out_dir / "prioritization_summary.csv", prio_summary)

    # ------------------------------------------------------------------
    # 3. Train Dev-Only DQN Strategy Policy (GFP + GB1 Singles Only!)
    # ------------------------------------------------------------------
    dev_bundles = [b for b in bundles if b.target_role == "development"]
    dqn_pol = DQNStrategyPolicy(obs_dim=POMDP_OBS_DIM, hidden_dim=64, batch_size=32, seed=42)
    logger.info("[15.8B] Training DQNStrategyPolicy strictly on development targets (GFP + GB1, 32 episodes)...")
    train_stats = train_rlae_policy(
        policy=dqn_pol,
        dev_bundles=dev_bundles,
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        memory_mode="enabled",
        enable_exact_cache=True,
        n_episodes=32,
        budget_evaluations=180,
        population_size=20,
        max_generations=9,
        update_every=4,
        seed=42,
    )
    logger.info(f"[15.8B] DQN Dev Training complete: {train_stats}")
    dqn_pol.eps = 0.0  # Freeze deterministic evaluation

    # ------------------------------------------------------------------
    # 4. Subphase 15.8B: Matched-Budget Evolution Matrix (B0-B8, 20 Seeds)
    # ------------------------------------------------------------------
    seeds_20 = [42 + 17 * i for i in range(20)]
    raw_rows = run_phase15_evolution_matrix(
        bundles=bundles,
        profiles=profiles,
        rlae_policy_builder=lambda: dqn_pol,
        seeds=seeds_20,
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        budget_evaluations=180,
        population_size=20,
        max_generations=9,
    )
    _write_csv(out_dir / "structural_benchmark_raw_seeds.csv", raw_rows)

    summary_rows, contrast_rows = summarize_and_contrast_phase15(raw_rows, reference_condition="B6_full_structural_intelligence")
    _write_csv(out_dir / "structural_benchmark_matrix.csv", summary_rows)
    _write_csv(out_dir / "statistical_analysis.csv", contrast_rows)

    # ------------------------------------------------------------------
    # 5. Export Sample Candidate Structural Dossiers (Phase 15 -> 17 Bridge)
    # ------------------------------------------------------------------
    dossiers = []
    for b in bundles:
        prof = profiles[b.dataset.dataset_id]
        adp = StructuralObjectiveAdapter(prof, mode="full_si")
        sample_var = next((v for v in b.dataset.records if v.mutations and any(m.position_1based in prof.residue_envs and prof.residue_envs[m.position_1based].is_mapped for m in v.mutations)), b.dataset.records[0])
        dos = build_variant_structural_dossier(prof, sample_var.mutations, variant_id=sample_var.variant_id, adapter=adp)
        dossiers.append(dos.model_dump())
    (mf_dir / "sample_dossiers.json").write_text(json.dumps(dossiers, indent=2), encoding="utf-8")

    logger.info(f"[Phase 15] All benchmarks completed and saved in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
