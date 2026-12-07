"""Phase 15 Tier-3 Physics Precomputation: OpenMM AMBER14/OBC2 MD Ensembles & Mutant Relaxations."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.structure.benchmarks import precompute_amber_single_table
from evanthea.structure.integration import build_target_structural_profile
from evanthea.structure.registry import DEFAULT_STRUCTURE_REGISTRY_PATH, StructureRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase15.tier3")


def main() -> None:
    t0 = time.perf_counter()
    ds_reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    st_reg = StructureRegistry.load(DEFAULT_STRUCTURE_REGISTRY_PATH)
    out_dir = Path("reports/phase15")
    out_dir.mkdir(parents=True, exist_ok=True)

    fp_ddg = ds_reg.load_dataset("FireProtDB_ddG_v2")

    specs = [
        ("GFP_AEQVI_Sarkisyan_2016", ds_reg.load_dataset("GFP_AEQVI_Sarkisyan_2016"), 8),
        ("SPG1_STRSG_Olson_2014", ds_reg.load_dataset("SPG1_STRSG_Olson_2014"), 12),
        ("YAP1_HUMAN_Araya_2012", ds_reg.load_dataset("YAP1_HUMAN_Araya_2012"), 12),
        ("BLAT_ECOLX_Firnberg_2014", ds_reg.load_dataset("BLAT_ECOLX_Firnberg_2014"), 6),
        ("FireProtDB_P00644", fp_ddg.subset_by_uniprot("P00644"), 8),
        ("FireProtDB_P00720", fp_ddg.subset_by_uniprot("P00720"), 8),
        ("FireProtDB_P00648", fp_ddg.subset_by_uniprot("P00648"), 10),
    ]

    ens_rows: List[Dict[str, Any]] = []
    for st_id, ds, n_muts in specs:
        t_t = time.perf_counter()
        logger.info(f"[Tier-3] Building structural profile & MD ensemble for {st_id} ({len(ds.protein.wildtype_sequence)} aa)...")
        prof = build_target_structural_profile(
            target_id=st_id,
            canonical_sequence=ds.protein.wildtype_sequence,
            registry=st_reg,
            use_openmm_md=True,
        )
        ens = prof.ensemble_summary
        rmsf_vals = list(ens.per_residue_rmsf.values()) or [0.0]
        mean_rmsf = float(sum(rmsf_vals) / len(rmsf_vals))
        max_rmsf = float(max(rmsf_vals))
        ens_rows.append({
            "target_id": st_id,
            "structure_id": prof.record.provenance.structure_id,
            "evidence_class": prof.record.provenance.evidence_class.value,
            "qc_status": prof.qc_report.suitability_status,
            "coverage_fraction": prof.qc_report.coverage_fraction,
            "seq_identity": prof.qc_report.sequence_identity,
            "ensemble_source": ens.ensemble_source,
            "n_models": ens.n_models,
            "mean_rmsf_angstrom": mean_rmsf,
            "max_rmsf_angstrom": max_rmsf,
            "mean_pairwise_ca_rmsd": ens.mean_pairwise_ca_rmsd,
            "exp_vs_afdb_rmsd_angstrom": ens.cross_model_rmsd_exp_vs_afdb,
            "n_graph_edges": prof.interaction_graph.summary().get("total_edges", 0),
        })

        # Run real OpenMM AMBER14/OBC2 single-mutant minimizations (zero label leakage)
        amber_tab = precompute_amber_single_table(prof, ds.records, max_mutants=n_muts)
        logger.info(
            f"[Tier-3] {st_id}: QC={prof.qc_report.suitability_status} ({prof.qc_report.coverage_fraction:.1%}), "
            f"ens={ens.ensemble_source}({ens.n_models}), exp_vs_afdb={ens.cross_model_rmsd_exp_vs_afdb}, "
            f"amber_muts={len(amber_tab)} in {time.perf_counter() - t_t:.1f}s"
        )

    ens_csv = out_dir / "ensemble_analysis.csv"
    with open(ens_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ens_rows[0].keys()))
        w.writeheader()
        w.writerows(ens_rows)
    logger.info(f"[Tier-3] Saved {ens_csv} and all structure caches in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
