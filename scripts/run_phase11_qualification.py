"""Phase 11.2 FireProtDB & Multi-Target Dataset Qualification Runner.

Produces:
  - reports/phase11/fireprotdb/source_audit.json
  - reports/phase11/fireprotdb/sequence_mapping_audit.json
  - reports/phase11/fireprotdb/ddg_qualification.json
  - reports/phase11/fireprotdb/dtm_qualification.json
  - reports/phase11/fireprotdb/qualified_targets.csv
  - reports/phase11/fireprotdb/excluded_records.csv
  - reports/phase11/qualification/dataset_registry.csv
  - reports/phase11/qualification/proteingym_qualification.json
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.adapters.fireprotdb import FireProtDBAdapter
from evanthea.benchmark.adapters.proteingym import ProteinGymAdapter
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase11.qualify")


def run_qualification(
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    out_dir: Path = Path("reports/phase11"),
    repo_root: Path = Path("."),
) -> Dict[str, Any]:
    reg = DatasetRegistry.load(registry_path)
    checksum_reports = reg.verify_files_and_checksums(repo_root=repo_root, verify_csv_columns=True)

    qual_dir = out_dir / "qualification"
    fp_dir = out_dir / "fireprotdb"
    qual_dir.mkdir(parents=True, exist_ok=True)
    fp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export dataset_registry.csv
    reg_rows = reg.summary_rows()
    with open(qual_dir / "dataset_registry.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
        writer.writeheader()
        writer.writerows(reg_rows)

    # 2. Qualify all ProteinGym targets
    pg_adapter = ProteinGymAdapter()
    pg_reports: List[Dict[str, Any]] = []
    for entry in reg.list_entries(source_family="proteingym"):
        logger.info(f"[Qualification] Auditing ProteinGym dataset: {entry.dataset_id}...")
        ds = pg_adapter.load(entry, repo_root=repo_root, materialize_multi_sequences=False)
        pg_reports.append(ds.get_manifest())
    (qual_dir / "proteingym_qualification.json").write_text(
        json.dumps({"checksum_reports": checksum_reports, "proteingym": pg_reports}, indent=2),
        encoding="utf-8",
    )

    # 3. Qualify FireProtDB ddG and dTm separately
    fp_adapter = FireProtDBAdapter()
    ddg_entry = reg.get("FireProtDB_ddG_v2")
    dtm_entry = reg.get("FireProtDB_dTm_v2")

    logger.info("[Qualification] Auditing FireProtDB ddG endpoint...")
    _, ddg_rep, source_audit, seq_audit, ddg_targets, ddg_excl = fp_adapter.load_with_qualification(
        ddg_entry, repo_root=repo_root
    )
    logger.info("[Qualification] Auditing FireProtDB dTm endpoint...")
    _, dtm_rep, _, _, dtm_targets, dtm_excl = fp_adapter.load_with_qualification(
        dtm_entry, repo_root=repo_root
    )

    (fp_dir / "source_audit.json").write_text(json.dumps(source_audit, indent=2), encoding="utf-8")
    (fp_dir / "sequence_mapping_audit.json").write_text(json.dumps(seq_audit, indent=2), encoding="utf-8")
    (fp_dir / "ddg_qualification.json").write_text(ddg_rep.model_dump_json(indent=2), encoding="utf-8")
    (fp_dir / "dtm_qualification.json").write_text(dtm_rep.model_dump_json(indent=2), encoding="utf-8")

    all_targets = ddg_targets + dtm_targets
    if all_targets:
        with open(fp_dir / "qualified_targets.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_targets[0].keys()))
            writer.writeheader()
            writer.writerows(all_targets)

    all_excl = ddg_excl + dtm_excl
    excl_fields = ["row_index", "endpoint", "uniprot_id", "mutation", "reason"]
    full_excl_path = fp_dir / "excluded_records_full.csv"
    with open(full_excl_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=excl_fields)
        writer.writeheader()
        writer.writerows(all_excl)

    # Compact Git-tracked summary of exclusions grouped by (endpoint, reason, uniprot_id)
    summary_groups: Dict[tuple[str, str, str], Dict[str, Any]] = {}
    for row in all_excl:
        k = (str(row.get("endpoint", "")), str(row.get("reason", "")), str(row.get("uniprot_id") or "MISSING"))
        if k not in summary_groups:
            summary_groups[k] = {
                "endpoint": k[0],
                "reason": k[1],
                "uniprot_id": k[2],
                "excluded_count": 0,
                "first_row_index": row.get("row_index"),
                "example_mutation": row.get("mutation"),
            }
        summary_groups[k]["excluded_count"] += 1

    with open(fp_dir / "excluded_records.csv", "w", newline="", encoding="utf-8") as f:
        s_fields = ["endpoint", "reason", "uniprot_id", "excluded_count", "first_row_index", "example_mutation"]
        writer = csv.DictWriter(f, fieldnames=s_fields)
        writer.writeheader()
        for k in sorted(summary_groups.keys()):
            writer.writerow(summary_groups[k])

    import hashlib

    source_audit["excluded_records_full_rows"] = len(all_excl)
    source_audit["excluded_records_summary_rows"] = len(summary_groups)
    source_audit["excluded_records_full_sha256"] = hashlib.sha256(full_excl_path.read_bytes()).hexdigest()
    (fp_dir / "source_audit.json").write_text(json.dumps(source_audit, indent=2), encoding="utf-8")

    logger.info(
        f"Qualification complete: ddG qualified={ddg_rep.qualified_proteins_count}/{ddg_rep.unique_proteins_total} "
        f"(valid={ddg_rep.valid_mapped_rows}, conflicts={ddg_rep.conflicting_variant_groups}); "
        f"dTm qualified={dtm_rep.qualified_proteins_count}/{dtm_rep.unique_proteins_total} "
        f"(valid={dtm_rep.valid_mapped_rows}, conflicts={dtm_rep.conflicting_variant_groups})."
    )
    return {
        "proteingym_count": len(pg_reports),
        "ddg_report": ddg_rep.model_dump(),
        "dtm_report": dtm_rep.model_dump(),
    }


def main() -> None:
    run_qualification()


if __name__ == "__main__":
    main()
