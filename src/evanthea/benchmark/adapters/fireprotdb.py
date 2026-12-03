"""FireProtDB stability adapter with strict ddG vs. dTm separation and full qualification auditing."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from evanthea.benchmark.adapters.base import BaseDatasetAdapter
from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.benchmark.schemas import DatasetRegistryEntry, FireProtQualificationReport
from evanthea.data.schemas import ProteinRecord, VariantRecord
from evanthea.data.validation import validate_variant_against_reference
from evanthea.protein.sequence import apply_mutations, compute_sequence_hash, parse_mutation_string, validate_amino_acid_string
from evanthea.verification import canonical_mutation_key


class FireProtDBAdapter(BaseDatasetAdapter):
    """Adapter for FireProtDB thermodynamic stability (ddG) and thermal shift (dTm) benchmarks."""

    @staticmethod
    def audit_source_and_sequences(
        csv_path: Path,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, str], List[Dict[str, Any]]]:
        """Runs exhaustive source & per-UniProt sequence-mapping audit across all FireProtDB rows."""
        csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        df = pd.read_csv(csv_path, low_memory=False)

        ddg_mask = df["ddG"].notna()
        dtm_mask = df["dTm"].notna()
        cur_mask = df["is_curated"].fillna(False).astype(bool)

        source_audit = {
            "source_csv": str(csv_path.as_posix()),
            "source_csv_sha256": csv_sha,
            "total_rows": int(len(df)),
            "unique_uniprot_ids": int(df["uniprot_id"].dropna().nunique()),
            "ddg_non_null_rows": int(ddg_mask.sum()),
            "ddg_curated_rows": int((ddg_mask & cur_mask).sum()),
            "ddg_uncurated_rows": int((ddg_mask & ~cur_mask).sum()),
            "dtm_non_null_rows": int(dtm_mask.sum()),
            "dtm_curated_rows": int((dtm_mask & cur_mask).sum()),
            "dtm_uncurated_rows": int((dtm_mask & ~cur_mask).sum()),
            "both_ddg_and_dtm_rows": int((ddg_mask & dtm_mask).sum()),
            "neither_ddg_nor_dtm_rows": int((~ddg_mask & ~dtm_mask).sum()),
            "is_curated_true_rows": int(cur_mask.sum()),
            "is_curated_false_rows": int((~cur_mask).sum()),
            "type_non_null_rows": int(df["type"].notna().sum()) if "type" in df.columns else 0,
            "derived_type_non_null_rows": int(df["derived_type"].notna().sum()) if "derived_type" in df.columns else 0,
            "tm_baseline_non_null_rows": int(df["tm"].notna().sum()) if "tm" in df.columns else 0,
            "ph_non_null_rows": int(df["pH"].notna().sum()) if "pH" in df.columns else 0,
        }

        # Reconcile canonical sequence per uniprot_id
        seq_by_uid: Dict[str, str] = {}
        conflicting_uids: List[Dict[str, Any]] = []
        missing_seq_uids: List[str] = []
        invalid_seq_uids: List[Dict[str, Any]] = []

        for uid_raw, grp in df.groupby("uniprot_id", dropna=False):
            if pd.isna(uid_raw) or not str(uid_raw).strip():
                continue
            uid = str(uid_raw).strip()
            unique_seqs = [str(s).strip().upper() for s in grp["sequence"].dropna().unique().tolist() if str(s).strip()]
            if not unique_seqs:
                missing_seq_uids.append(uid)
                continue
            if len(unique_seqs) > 1:
                # Choose most frequent sequence while flagging conflict explicitly
                counts = grp["sequence"].dropna().astype(str).str.strip().str.upper().value_counts()
                chosen = str(counts.index[0])
                conflicting_uids.append(
                    {
                        "uniprot_id": uid,
                        "distinct_sequences_count": len(unique_seqs),
                        "lengths": [len(s) for s in unique_seqs],
                    }
                )
            else:
                chosen = unique_seqs[0]

            try:
                cleaned = validate_amino_acid_string(chosen)
                seq_by_uid[uid] = cleaned
            except Exception as exc:
                invalid_seq_uids.append({"uniprot_id": uid, "error": str(exc)})

        seq_audit = {
            "total_unique_uniprot_ids": int(df["uniprot_id"].dropna().nunique()),
            "validated_reference_proteins": len(seq_by_uid),
            "missing_sequence_uniprot_ids": sorted(missing_seq_uids),
            "conflicting_sequence_uniprot_ids": conflicting_uids,
            "invalid_sequence_uniprot_ids": invalid_seq_uids,
        }
        return source_audit, seq_audit, seq_by_uid, df.to_dict(orient="records")

    @staticmethod
    def _reconcile_mutation_string(row: Dict[str, Any]) -> Optional[str]:
        mut_raw = str(row.get("mutation", "") or "").strip()
        wt_col = str(row.get("wild_type", "") or "").strip()
        pos_col = row.get("position")
        if len(mut_raw) == 1 and wt_col and pos_col is not None and not pd.isna(pos_col):
            try:
                pos_int = int(float(str(pos_col).strip()))
                return f"{wt_col.upper()}{pos_int}{mut_raw.upper()}"
            except ValueError:
                return None
        return mut_raw.upper() if mut_raw else None

    def load_with_qualification(
        self,
        entry: DatasetRegistryEntry,
        repo_root: Path = Path("."),
        target_uniprot_id: Optional[str] = None,
        min_variants_qualified: int = 100,
    ) -> Tuple[
        BenchmarkDataset,
        FireProtQualificationReport,
        Dict[str, Any],
        Dict[str, Any],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
    ]:
        """Loads a specific FireProtDB stability endpoint (ddG OR dTm) with full audit artifacts."""
        if entry.source_family != "fireprotdb":
            raise ValueError(f"FireProtDBAdapter received non-FireProtDB entry '{entry.dataset_id}'.")

        endpoint = entry.score_semantics.score_column
        if endpoint not in {"ddG", "dTm"}:
            raise ValueError(f"FireProtDB endpoint must be 'ddG' or 'dTm', got '{endpoint}'.")

        csv_p = repo_root / entry.raw_data_path
        source_audit, seq_audit, seq_by_uid, all_rows = self.audit_source_and_sequences(csv_p)

        require_curated = bool(entry.validation_policy.get("require_curated_only", True))
        spread_thresh = float(entry.validation_policy.get("conflict_spread_threshold", 1.5 if endpoint == "ddG" else 5.0))
        flag_sign_conflicts = bool(entry.validation_policy.get("flag_sign_conflicts", True))

        excluded_rows: List[Dict[str, Any]] = []
        grouped_obs: Dict[Tuple[str, str], List[Tuple[float, Dict[str, Any]]]] = {}
        proteins_by_uid: Dict[str, ProteinRecord] = {}

        total_with_endpoint = 0
        curated_cnt = 0
        uncurated_cnt = 0
        valid_mapped_rows = 0

        for idx, row in enumerate(all_rows):
            val_raw = row.get(endpoint)
            if val_raw is None or pd.isna(val_raw) or str(val_raw).strip() == "":
                continue
            try:
                score_val = float(val_raw)
                if not math.isfinite(score_val):
                    continue
            except (TypeError, ValueError):
                continue

            total_with_endpoint += 1
            is_curated = bool(row.get("is_curated", False))
            if is_curated:
                curated_cnt += 1
            else:
                uncurated_cnt += 1

            uid_raw = row.get("uniprot_id")
            if uid_raw is None or pd.isna(uid_raw) or not str(uid_raw).strip():
                excluded_rows.append({"row_index": idx, "endpoint": endpoint, "uniprot_id": "", "mutation": str(row.get("mutation", "")), "reason": "missing_uniprot_id"})
                continue
            uid = str(uid_raw).strip()
            if target_uniprot_id is not None and uid != target_uniprot_id:
                continue

            if require_curated and not is_curated:
                excluded_rows.append({"row_index": idx, "endpoint": endpoint, "uniprot_id": uid, "mutation": str(row.get("mutation", "")), "reason": "uncurated_excluded_under_strict_policy"})
                continue

            if uid not in seq_by_uid:
                excluded_rows.append({"row_index": idx, "endpoint": endpoint, "uniprot_id": uid, "mutation": str(row.get("mutation", "")), "reason": "missing_or_invalid_reference_sequence"})
                continue

            wt_seq = seq_by_uid[uid]
            if uid not in proteins_by_uid:
                pname = str(row.get("protein_name") or uid).strip()
                proteins_by_uid[uid] = ProteinRecord(
                    id=uid,
                    name=pname,
                    uniprot_accession=uid,
                    wildtype_sequence=wt_seq,
                    length=len(wt_seq),
                    description=f"FireProtDB {endpoint} target ({uid})",
                    metadata={"leakage_group": uid},
                )

            mut_str = self._reconcile_mutation_string(row)
            if not mut_str:
                excluded_rows.append({"row_index": idx, "endpoint": endpoint, "uniprot_id": uid, "mutation": "", "reason": "unparseable_mutation"})
                continue

            try:
                muts = parse_mutation_string(mut_str)
                mutated_seq = apply_mutations(wt_seq, muts)
                c_key = canonical_mutation_key(muts)
            except Exception as exc:
                excluded_rows.append({"row_index": idx, "endpoint": endpoint, "uniprot_id": uid, "mutation": mut_str, "reason": f"coordinate_or_residue_mismatch: {exc}"})
                continue

            var_chk, issue = validate_variant_against_reference(
                row_idx=idx,
                variant_id=f"{uid}_{c_key}",
                mutated_seq_raw=mutated_seq,
                mutation_str_raw=c_key,
                reference_protein=proteins_by_uid[uid],
            )
            if issue is not None or var_chk is None:
                excluded_rows.append({"row_index": idx, "endpoint": endpoint, "uniprot_id": uid, "mutation": mut_str, "reason": f"validation_issue: {issue.error_type if issue else 'unknown'}"})
                continue

            valid_mapped_rows += 1
            grouped_obs.setdefault((uid, c_key), []).append((score_val, row))

        # Replicate aggregation + conflict detection (raw values preserved verbatim; NO sign negation!)
        records: List[VariantRecord] = []
        conflicting_groups = 0
        per_uid_counts: Dict[str, Dict[str, int]] = {}

        for (uid, c_key), obs_list in sorted(grouped_obs.items()):
            vals = [x[0] for x in obs_list]
            agg_val = float(np.mean(vals)) if entry.replicate_policy == "mean_by_canonical_mutation" else float(np.median(vals))
            spread = float(np.max(vals) - np.min(vals)) if len(vals) > 1 else 0.0
            sign_conflict = bool(flag_sign_conflicts and len(vals) > 1 and min(vals) < -0.5 and max(vals) > 0.5)
            is_conflict = bool(spread > spread_thresh or sign_conflict)
            if is_conflict:
                conflicting_groups += 1

            base_row = obs_list[0][1]
            muts = parse_mutation_string(c_key)
            wt_seq = seq_by_uid[uid]
            mut_seq = apply_mutations(wt_seq, muts)

            tstat = per_uid_counts.setdefault(uid, {"unique_variants": 0, "raw_measurements": 0, "conflicts": 0})
            tstat["unique_variants"] += 1
            tstat["raw_measurements"] += len(vals)
            if is_conflict:
                tstat["conflicts"] += 1

            records.append(
                VariantRecord(
                    variant_id=f"{entry.dataset_id}_{uid}_{c_key}",
                    protein_id=uid,
                    mutations=muts,
                    mutated_sequence=mut_seq,
                    raw_score=agg_val,
                    score_metric_name=endpoint,
                    is_wildtype=(len(muts) == 0),
                    num_mutations=len(muts),
                    metadata={
                        "dataset_id": entry.dataset_id,
                        "endpoint": endpoint,
                        "units": entry.score_semantics.units,
                        "direction": entry.score_semantics.direction,
                        "sign_convention": entry.score_semantics.sign_convention,
                        "optimization_transform": entry.score_semantics.optimization_transform,
                        "uniprot_id": uid,
                        "leakage_group": uid,
                        "is_curated": bool(base_row.get("is_curated", False)),
                        "type": None if pd.isna(base_row.get("type")) else str(base_row.get("type")),
                        "derived_type": None if pd.isna(base_row.get("derived_type")) else str(base_row.get("derived_type")),
                        "method": None if pd.isna(base_row.get("method")) else str(base_row.get("method")),
                        "technique": None if pd.isna(base_row.get("technique")) else str(base_row.get("technique")),
                        "pH": None if pd.isna(base_row.get("pH")) else float(base_row["pH"]),
                        "tm_baseline_C": None if pd.isna(base_row.get("tm")) else float(base_row["tm"]),
                        "publication_doi": None if pd.isna(base_row.get("publication_doi")) else str(base_row.get("publication_doi")),
                        "replicate_count": len(vals),
                        "replicate_values": vals,
                        "replicate_spread": spread,
                        "has_measurement_conflict": is_conflict,
                    },
                )
            )

        qualified_targets: List[Dict[str, Any]] = []
        for uid, stats in sorted(per_uid_counts.items(), key=lambda kv: kv[1]["unique_variants"], reverse=True):
            is_q = stats["unique_variants"] >= min_variants_qualified
            qualified_targets.append(
                {
                    "endpoint": endpoint,
                    "dataset_id": entry.dataset_id,
                    "uniprot_id": uid,
                    "protein_name": proteins_by_uid[uid].name,
                    "sequence_length": proteins_by_uid[uid].length,
                    "sequence_sha256": compute_sequence_hash(proteins_by_uid[uid].wildtype_sequence),
                    "unique_variants": stats["unique_variants"],
                    "raw_measurements": stats["raw_measurements"],
                    "conflicting_variants": stats["conflicts"],
                    "qualified_for_supervised_benchmark": is_q,
                }
            )

        qual_report = FireProtQualificationReport(
            endpoint=endpoint,  # type: ignore[arg-type]
            source_csv_sha256=source_audit["source_csv_sha256"],
            total_rows_with_endpoint=total_with_endpoint,
            curated_rows=curated_cnt,
            uncurated_rows=uncurated_cnt,
            valid_mapped_rows=valid_mapped_rows,
            excluded_rows=len(excluded_rows),
            unique_proteins_total=len(per_uid_counts),
            qualified_proteins_count=sum(1 for t in qualified_targets if t["qualified_for_supervised_benchmark"]),
            conflicting_variant_groups=conflicting_groups,
            sign_convention=entry.score_semantics.sign_convention or "none",
            units=entry.score_semantics.units,
        )

        # Primary protein defaults to top qualified protein (or multi-protein map preserved on BenchmarkDataset)
        primary_uid = target_uniprot_id or (qualified_targets[0]["uniprot_id"] if qualified_targets else next(iter(proteins_by_uid)))
        primary_protein = proteins_by_uid[primary_uid]

        assay_meta = {
            "assay_name": entry.assay_name,
            "score_semantics": entry.score_semantics.model_dump(),
            "qualification_report": qual_report.model_dump(),
            "unique_proteins_count": len(proteins_by_uid),
            "qualified_targets_count": qual_report.qualified_proteins_count,
        }

        dataset = BenchmarkDataset(
            dataset_id=entry.dataset_id,
            entry=entry,
            protein=primary_protein,
            records=records,
            assay_metadata=assay_meta,
            proteins_by_uniprot=proteins_by_uid,
        )
        return dataset, qual_report, source_audit, seq_audit, qualified_targets, excluded_rows

    def load(
        self,
        entry: DatasetRegistryEntry,
        repo_root: Path = Path("."),
        target_uniprot_id: Optional[str] = None,
    ) -> BenchmarkDataset:
        dataset, _, _, _, _, _ = self.load_with_qualification(
            entry=entry,
            repo_root=repo_root,
            target_uniprot_id=target_uniprot_id,
        )
        return dataset
