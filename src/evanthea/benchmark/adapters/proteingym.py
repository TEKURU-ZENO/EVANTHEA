"""ProteinGym DMS adapter reusing exhaustive reference checks and replicate grouping."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from evanthea.benchmark.adapters.base import BaseDatasetAdapter
from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.benchmark.schemas import DatasetRegistryEntry
from evanthea.data.schemas import ProteinRecord, VariantRecord
from evanthea.protein.sequence import apply_mutations, compute_sequence_hash, parse_mutation_string, validate_amino_acid_string
from evanthea.verification import audit_and_index_dms_exhaustive


class ProteinGymAdapter(BaseDatasetAdapter):
    """Adapter for ProteinGym substitution DMS datasets (GFP, GB1, YAP1, TEM-1)."""

    @staticmethod
    def _resolve_wildtype_sequence(entry: DatasetRegistryEntry, repo_root: Path) -> str:
        if entry.reference_fasta_path:
            fasta_p = repo_root / entry.reference_fasta_path
            lines = fasta_p.read_text(encoding="utf-8").splitlines()
            wt = validate_amino_acid_string("".join(l.strip() for l in lines if not l.startswith(">")).upper())
        elif entry.uniprot_accession == "P06654":
            # Canonical GB1 sequence from FireProtDB P06654 with registry-declared WT override (pos 228 -> Q)
            fp_p = repo_root / "data/raw/fireprotdb/fireprotdb_results.csv"
            fp_df = pd.read_csv(fp_p, usecols=["uniprot_id", "sequence"], low_memory=False)
            sub = fp_df[(fp_df["uniprot_id"] == "P06654") & fp_df["sequence"].notna()]
            if sub.empty:
                raise ValueError("Unable to resolve P06654 reference sequence from FireProtDB export.")
            chars = list(str(sub["sequence"].iloc[0]).strip().upper())
            overrides = entry.validation_policy.get("canonical_wt_overrides", {})
            for pos_str, aa in overrides.items():
                chars[int(pos_str) - 1] = str(aa).upper()
            wt = validate_amino_acid_string("".join(chars))
        else:
            raise ValueError(f"Cannot resolve reference WT sequence for '{entry.dataset_id}'.")

        actual_sha = compute_sequence_hash(wt)
        if entry.reference_sequence_sha256 and actual_sha != entry.reference_sequence_sha256:
            raise ValueError(
                f"WT sequence SHA-256 mismatch for '{entry.dataset_id}': "
                f"expected={entry.reference_sequence_sha256}, actual={actual_sha}"
            )
        return wt

    def load(
        self,
        entry: DatasetRegistryEntry,
        repo_root: Path = Path("."),
        materialize_multi_sequences: bool = False,
    ) -> BenchmarkDataset:
        """Loads a ProteinGym CSV, audits every row against canonical WT, and preserves raw scores."""
        if entry.source_family != "proteingym":
            raise ValueError(f"ProteinGymAdapter received non-ProteinGym entry '{entry.dataset_id}'.")

        wt_seq = self._resolve_wildtype_sequence(entry, repo_root)
        raw_csv = repo_root / entry.raw_data_path
        mut_col = entry.column_mapping.get("mutant", "mutant")
        score_col = entry.score_semantics.score_column

        df = pd.read_csv(raw_csv, usecols=[mut_col, score_col])
        single_records, multi_tuples, ex_audit = audit_and_index_dms_exhaustive(
            dataset_id=entry.dataset_id,
            mutant_strings=df[mut_col].tolist(),
            scores=df[score_col].tolist(),
            wildtype_sequence=wt_seq,
        )

        protein = ProteinRecord(
            id=entry.dataset_id,
            name=entry.protein_name,
            organism=entry.organism,
            uniprot_accession=entry.uniprot_accession,
            wildtype_sequence=wt_seq,
            length=len(wt_seq),
            description=entry.assay_name,
            metadata={"leakage_group": entry.leakage_group},
        )

        # Tag single records cleanly with score_metric_name & provenance
        all_records: List[VariantRecord] = []
        for v in single_records:
            all_records.append(
                v.model_copy(
                    update={
                        "score_metric_name": score_col,
                        "metadata": {
                            **v.metadata,
                            "dataset_id": entry.dataset_id,
                            "property_name": entry.score_semantics.property_name,
                            "units": entry.score_semantics.units,
                            "direction": entry.score_semantics.direction,
                            "leakage_group": entry.leakage_group,
                        },
                    }
                )
            )

        # Materialize multi-mutant VariantRecords when requested or when dataset size is moderate (<= 60k)
        # Note: GB1 has 535,917 doubles; multi_tuples are preserved on BenchmarkDataset for memory-lean indexing
        multi_records: List[VariantRecord] = []
        if materialize_multi_sequences or len(multi_tuples) <= 60000:
            for c_key, seq_hash, _, sc in multi_tuples:
                muts = parse_mutation_string(c_key)
                seq = apply_mutations(wt_seq, muts)
                multi_records.append(
                    VariantRecord(
                        variant_id=f"{entry.dataset_id}_{c_key}",
                        protein_id=entry.dataset_id,
                        mutations=muts,
                        mutated_sequence=seq,
                        raw_score=float(sc),
                        score_metric_name=score_col,
                        is_wildtype=False,
                        num_mutations=len(muts),
                        metadata={
                            "dataset_id": entry.dataset_id,
                            "sequence_hash": seq_hash,
                            "property_name": entry.score_semantics.property_name,
                            "units": entry.score_semantics.units,
                            "direction": entry.score_semantics.direction,
                            "leakage_group": entry.leakage_group,
                        },
                    )
                )
            all_records.extend(multi_records)

        order_dist: Dict[int, int] = {1: len(single_records)}
        for c_key, _, _, _ in multi_tuples:
            k = len(c_key.split(":"))
            order_dist[k] = order_dist.get(k, 0) + 1

        assay_meta: Dict[str, Any] = {
            "assay_name": entry.assay_name,
            "score_semantics": entry.score_semantics.model_dump(),
            "exhaustive_audit": {
                "total_rows_scanned": ex_audit.total_rows_scanned,
                "valid_rows": ex_audit.valid_rows,
                "reference_residue_mismatches": ex_audit.reference_residue_mismatches,
                "out_of_bounds_errors": ex_audit.out_of_bounds_errors,
                "invalid_residue_errors": ex_audit.invalid_residue_errors,
                "unique_single_variants": ex_audit.unique_single_variants,
                "unique_multi_variants": ex_audit.unique_multi_variants,
                "duplicate_single_records_collapsed": ex_audit.duplicate_single_records_collapsed,
                "duplicate_multi_records_collapsed": ex_audit.duplicate_multi_records_collapsed,
            },
            "order_distribution": order_dist,
            "multi_tuples_count": len(multi_tuples),
            "materialized_all_multis": len(multi_records) == len(multi_tuples),
        }

        return BenchmarkDataset(
            dataset_id=entry.dataset_id,
            entry=entry,
            protein=protein,
            records=all_records,
            assay_metadata=assay_meta,
            multi_tuples=multi_tuples,
        )
