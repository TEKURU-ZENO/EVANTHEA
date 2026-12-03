"""Phase 9.3 Prospective Experimental Validation Setup & Unblinding CLI.

Modes:
  freeze (default):
    - Loads Phase 9.2 prospective shortlist (`reports/phase9_2/prospective_wetlab_shortlist.csv`)
      and full GFP/GB1 datasets to verify prospective candidates are strictly UNMEASURED.
    - Freezes candidate + experimental control manifest (`WT`, positive, negative, and
      single-mutant constituent controls) with canonical SHA-256 checksums.
    - Generates algorithm-agnostic randomized 96-well operator plate sheets
      (`reports/phase9_3/blinded_assay_sheets/operator_plate_layout.csv`) and a separate
      cryptographically bound blinding key (`reports/phase9_3/sealed_keys/blinding_key.json`).
    - Locks an untouched external protein target (`YAP1_HUMAN_Araya_2012`) for Endpoint 3
      external generalization (`reports/phase9_3/external_replication/external_target_lock.json`).

  unblind:
    - Ingests operator-completed blinded assay CSV (`--assay-csv`), verifies SHA-256
      manifest & key integrity, preserves raw replicates, performs controlled unblinding,
      and evaluates Endpoint 1 (Prospective Validation) and Endpoint 2 (Experimental Improvement).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from evanthea.prospective import (
    FrozenProspectiveManifest,
    Phase93ProtocolSpec,
    SealedBlindingKey,
    compute_canonical_sha256,
    create_untouched_external_target_lock,
    evaluate_phase93_endpoints,
    export_blinded_operator_csv,
    freeze_prospective_manifest,
    generate_blinded_plate_package,
    ingest_and_unblind_assay_results,
)
from scripts.run_phase8_9_10_complete import load_target_exhaustive_and_partition

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase9_3")


def _build_real_controls(
    target_key: str,
    single_records: List[Any],
    shortlist_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Selects WT, positive, negative, and constituent single-mutant controls strictly from order<=1."""
    sorted_singles = sorted(single_records, key=lambda v: float(v.raw_score), reverse=True)
    single_by_mut = {v.mutation_string: v for v in single_records}

    controls: List[Dict[str, Any]] = [
        {
            "protein_id": target_key,
            "role": "wildtype_control",
            "mutation_string": "WT",
            "prior_known_fitness": None,
            "selection_rationale": "Canonical wild-type reference baseline for Endpoint 2 delta-vs-WT.",
        }
    ]

    # Top-2 positive controls and bottom-2 negative controls from single-mutant assay distribution
    for v in sorted_singles[:2]:
        controls.append(
            {
                "protein_id": target_key,
                "role": "positive_control",
                "mutation_string": v.mutation_string,
                "prior_known_fitness": float(v.raw_score),
                "selection_rationale": f"High-fitness single-mutant positive assay control (DMS={v.raw_score:.4f}).",
            }
        )
    for v in sorted_singles[-2:]:
        controls.append(
            {
                "protein_id": target_key,
                "role": "negative_control",
                "mutation_string": v.mutation_string,
                "prior_known_fitness": float(v.raw_score),
                "selection_rationale": f"Low-fitness/loss-of-function single-mutant negative assay control (DMS={v.raw_score:.4f}).",
            }
        )

    # Constituent single-mutant controls appearing in the target's prospective shortlist
    constituent_muts = sorted(
        {
            part
            for r in shortlist_rows
            if r["protein_id"] == target_key
            for part in str(r["mutation_string"]).split(":")
        }
    )
    for mut in constituent_muts:
        if mut in single_by_mut:
            v = single_by_mut[mut]
            controls.append(
                {
                    "protein_id": target_key,
                    "role": "single_mutant_constituent_control",
                    "mutation_string": v.mutation_string,
                    "prior_known_fitness": float(v.raw_score),
                    "selection_rationale": (
                        f"Constituent single mutant present in prospective shortlist (DMS={v.raw_score:.4f}) "
                        "to test epistasis / improvement over best single constituent."
                    ),
                }
            )
    return controls


def _write_protocol_markdown(
    out_path: Path,
    protocol: Phase93ProtocolSpec,
    manifest: FrozenProspectiveManifest,
    external_lock: Any,
    n_wells: int,
) -> None:
    lines = [
        "# Phase 9.3 Prospective Experimental Validation & External Replication Protocol",
        "",
        f"- **Protocol Version**: `{protocol.protocol_version}`",
        f"- **Protocol SHA-256**: `{protocol.protocol_sha256}`",
        f"- **Frozen Manifest SHA-256**: `{manifest.manifest_sha256}`",
        f"- **Blinding Seed**: `{protocol.blinding_seed}` | **Total Randomized Assay Wells**: `{n_wells}` "
        f"(`{protocol.replicates_per_variant}` replicates/variant, `{protocol.wt_replicates}` WT replicates/target)",
        "",
        "## Separate Scientific Claims & Primary Endpoints",
        f"1. **Endpoint 1 — Prospective Validation**: {protocol.endpoints['endpoint_1_prospective_validation']}",
        f"2. **Endpoint 2 — Experimental Improvement**: {protocol.endpoints['endpoint_2_experimental_improvement']}",
        f"3. **Endpoint 3 — External Generalization**: {protocol.endpoints['endpoint_3_external_generalization']}",
        "",
        "## Blinding Guarantees (Algorithm-Agnostic Operator Sheets)",
    ]
    for g in protocol.blinding_guarantees:
        lines.append(f"- {g}")

    lines.extend([
        "",
        "## Frozen Entry Counts by Target & Role",
        "",
        "| Target | Prospective Candidates (`UNMEASURED`) | WT Controls | Positive Controls | Negative Controls | Constituent Single Controls |",
        "|---|:---:|:---:|:---:|:---:|:---:|",
    ])
    for tgt, counts in sorted(manifest.target_counts.items()):
        lines.append(
            f"| **{tgt}** | {counts.get('prospective_candidate', 0)} | {counts.get('wildtype_control', 0)} | "
            f"{counts.get('positive_control', 0)} | {counts.get('negative_control', 0)} | "
            f"{counts.get('single_mutant_constituent_control', 0)} |"
        )

    lines.extend([
        "",
        "## Untouched External Replication Target Lock",
        f"- **Target**: `{external_lock.target_name}` (`{external_lock.dataset_id}`, UniProt `{external_lock.uniprot_accession}`)",
        f"- **Status**: `{external_lock.status}`",
        f"- **Lock SHA-256**: `{external_lock.lock_sha256}`",
        f"- **Verified Excluded from Prior Tuning**: `{', '.join(external_lock.prior_touched_datasets_checked)}`",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_freeze(out_dir: Path, shortlist_csv: Path) -> None:
    protocol_dir = out_dir / "protocol"
    manifest_dir = out_dir / "frozen_manifests"
    blinded_dir = out_dir / "blinded_assay_sheets"
    key_dir = out_dir / "sealed_keys"
    ext_dir = out_dir / "external_replication"
    for d in [protocol_dir, manifest_dir, blinded_dir, key_dir, ext_dir]:
        d.mkdir(parents=True, exist_ok=True)

    with open(shortlist_csv, "r", encoding="utf-8") as f:
        shortlist_rows = list(csv.DictReader(f))

    protocol = Phase93ProtocolSpec().with_computed_hash()
    wt_seqs: Dict[str, str] = {}
    dataset_ids: Dict[str, str] = {}
    full_evals: Dict[str, Any] = {}
    controls: List[Dict[str, Any]] = []

    for tgt in ["GFP", "GB1"]:
        logger.info(f"[{tgt}] Loading exhaustive dataset & single-mutant controls for Phase 9.3 freeze...")
        data = load_target_exhaustive_and_partition(tgt, val_fraction=0.15, split_seed=42)
        wt_seqs[tgt] = data["protein"].wildtype_sequence
        dataset_ids[tgt] = data["dataset_id"]
        full_evals[tgt] = data["full_assay_evaluator"]
        all_singles = data["train_single"] + data["val_single"]
        controls.extend(_build_real_controls(tgt, all_singles, shortlist_rows))

    manifest = freeze_prospective_manifest(
        protocol=protocol,
        wildtype_sequences=wt_seqs,
        source_dataset_ids=dataset_ids,
        shortlist_rows=shortlist_rows,
        control_specs=controls,
        full_evaluators=full_evals,
    )
    operator_sheet, blinding_key = generate_blinded_plate_package(manifest, protocol)
    external_lock = create_untouched_external_target_lock()

    (protocol_dir / "phase9_3_protocol.json").write_text(protocol.model_dump_json(indent=2), encoding="utf-8")
    (manifest_dir / "frozen_prospective_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (manifest_dir / "MANIFEST_SHA256.txt").write_text(
        f"protocol_sha256  {protocol.protocol_sha256}\n"
        f"manifest_sha256  {manifest.manifest_sha256}\n"
        f"operator_sheet_sha256  {operator_sheet.operator_sheet_sha256}\n"
        f"blinding_key_sha256  {blinding_key.key_sha256}\n"
        f"external_lock_sha256  {external_lock.lock_sha256}\n",
        encoding="utf-8",
    )

    export_blinded_operator_csv(operator_sheet, blinded_dir / "operator_plate_layout.csv", include_blank_assay_cols=True)
    (blinded_dir / "blinded_operator_sheet.json").write_text(
        operator_sheet.model_dump_json(indent=2), encoding="utf-8"
    )
    (key_dir / "blinding_key.json").write_text(blinding_key.model_dump_json(indent=2), encoding="utf-8")
    (ext_dir / "external_target_lock.json").write_text(external_lock.model_dump_json(indent=2), encoding="utf-8")
    _write_protocol_markdown(
        protocol_dir / "phase9_3_protocol.md",
        protocol=protocol,
        manifest=manifest,
        external_lock=external_lock,
        n_wells=operator_sheet.total_wells,
    )
    logger.info(
        f"Phase 9.3 freeze complete: {len(manifest.entries)} entries, {operator_sheet.total_wells} blinded wells, "
        f"manifest_sha256={manifest.manifest_sha256[:16]}..."
    )


def run_unblind(out_dir: Path, assay_csv: Path) -> None:
    manifest = FrozenProspectiveManifest.model_validate_json(
        (out_dir / "frozen_manifests" / "frozen_prospective_manifest.json").read_text(encoding="utf-8")
    )
    blinding_key = SealedBlindingKey.model_validate_json(
        (out_dir / "sealed_keys" / "blinding_key.json").read_text(encoding="utf-8")
    )
    protocol = Phase93ProtocolSpec.model_validate_json(
        (out_dir / "protocol" / "phase9_3_protocol.json").read_text(encoding="utf-8")
    )

    unblinded = ingest_and_unblind_assay_results(assay_csv, manifest=manifest, blinding_key=blinding_key)
    eval_report = evaluate_phase93_endpoints(unblinded, alpha=protocol.alpha_significance)

    eval_dir = out_dir / "unblinded_evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "unblinded_assay_dataset.json").write_text(unblinded.model_dump_json(indent=2), encoding="utf-8")
    (eval_dir / "phase9_3_evaluation_report.json").write_text(
        eval_report.model_dump_json(indent=2), encoding="utf-8"
    )
    logger.info(
        f"Unblinding & evaluation complete: valid_wells={unblinded.total_valid_qc_wells}/{unblinded.total_expected_wells}, "
        f"unblinded_sha256={unblinded.unblinded_sha256[:16]}..."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="EVANTHEA Phase 9.3 Prospective Validation CLI")
    parser.add_argument("--mode", choices=["freeze", "unblind"], default="freeze")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/phase9_3"))
    parser.add_argument("--shortlist-csv", type=Path, default=Path("reports/phase9_2/prospective_wetlab_shortlist.csv"))
    parser.add_argument("--assay-csv", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "freeze":
        run_freeze(args.out_dir, args.shortlist_csv)
    elif args.mode == "unblind":
        if args.assay_csv is None:
            raise ValueError("--assay-csv is required in unblind mode.")
        run_unblind(args.out_dir, args.assay_csv)


if __name__ == "__main__":
    main()
