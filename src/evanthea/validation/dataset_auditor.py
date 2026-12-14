"""Phase 18.1A Independent Dataset Cryptographic, Sequence & Score-Semantics Auditor."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.validation.validation_registry import file_sha256


class DatasetIntegrityAuditor:
    """Audits all registered raw CSVs, FASTAs, subset views, mutation orders, and sign conventions."""

    def __init__(self, repo_root: Path = Path("."), registry_path: Path = DEFAULT_REGISTRY_PATH) -> None:
        self.repo_root = Path(repo_root)
        self.registry = DatasetRegistry.load(self.repo_root / registry_path)

    def audit_all(self) -> List[Dict[str, Any]]:
        file_checks = {
            r["dataset_id"]: r
            for r in self.registry.verify_files_and_checksums(repo_root=self.repo_root, verify_csv_columns=True)
        }
        target_ids = [
            "GFP_AEQVI_Sarkisyan_2016",
            "SPG1_STRSG_Olson_2014",
            "YAP1_HUMAN_Araya_2012",
            "BLAT_ECOLX_Firnberg_2014",
            "P53_HUMAN_Giacomelli_NULL_Nutlin_2018",
            "FireProtDB_ddG_v2__P00648",
            "FireProtDB_ddG_v2__P01053",
            "FireProtDB_dTm_v2",
        ]
        rows: List[Dict[str, Any]] = []
        for tid in target_ids:
            base_id = tid.split("__")[0]
            entry = self.registry.get(base_id)
            ds = self.registry.load_dataset(tid, repo_root=self.repo_root)
            val = ds.validate()
            raw_sha = file_sha256(self.repo_root / entry.raw_data_path)
            chk = file_checks[base_id]
            orders = val["order_distribution"]
            rows.append(
                {
                    "dataset_id": tid,
                    "base_registry_id": base_id,
                    "source_family": entry.source_family,
                    "benchmark_role": entry.benchmark_role,
                    "status": entry.status,
                    "uniprot_accession": ds.protein.uniprot_accession or entry.uniprot_accession or "multi",
                    "wt_length": ds.protein.length,
                    "total_records": val["total_records_incl_indexed_multis"],
                    "scored_materialized_records": val["scored_materialized_records"],
                    "single_mutants_count": int(orders.get(1, 0)),
                    "multi_mutants_count": int(sum(cnt for k, cnt in orders.items() if int(k) >= 2)),
                    "property_name": entry.score_semantics.property_name,
                    "units": entry.score_semantics.units,
                    "direction": entry.score_semantics.direction,
                    "optimization_transform": entry.score_semantics.optimization_transform,
                    "raw_csv_sha256_prefix": raw_sha[:16],
                    "csv_sha256_verified": bool(chk["raw_csv_sha256_verified"]),
                    "fasta_sha256_verified": bool(chk["fasta_sha256_verified"]),
                    "csv_columns_verified": bool(chk["csv_columns_verified"]),
                    "prior_exposure": "|".join(entry.prior_phase_exposure) if entry.prior_phase_exposure else "UNTOUCHED_PHASE18",
                    "integrity_passed": bool(
                        chk["raw_csv_sha256_verified"]
                        and chk["fasta_sha256_verified"]
                        and chk["csv_columns_verified"]
                        and val["total_records_incl_indexed_multis"] > 0
                    ),
                }
            )
        return rows
