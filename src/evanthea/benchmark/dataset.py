"""Canonical BenchmarkDataset container hiding format differences while preserving assay semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evanthea.benchmark.schemas import BenchmarkSplitManifest, DatasetRegistryEntry, SplitProtocolName
from evanthea.data.schemas import ProteinRecord, VariantRecord
from evanthea.prospective import compute_canonical_sha256


@dataclass
class BenchmarkDataset:
    """Standardized Phase 11 benchmark dataset container."""

    dataset_id: str
    entry: DatasetRegistryEntry
    protein: ProteinRecord
    records: List[VariantRecord]
    assay_metadata: Dict[str, Any] = field(default_factory=dict)
    multi_tuples: Optional[List[Tuple[str, Optional[str], Tuple[int, ...], float]]] = None
    proteins_by_uniprot: Dict[str, ProteinRecord] = field(default_factory=dict)

    def validate(self) -> Dict[str, Any]:
        """Validates canonical record integrity, sequence lengths, and score presence."""
        if not self.records and not self.multi_tuples:
            raise ValueError(f"BenchmarkDataset '{self.dataset_id}' contains zero variant records.")

        n_scored = sum(1 for v in self.records if v.raw_score is not None)
        orders: Dict[int, int] = {}
        for v in self.records:
            orders[v.num_mutations] = orders.get(v.num_mutations, 0) + 1
        if self.multi_tuples and not self.assay_metadata.get("materialized_all_multis", False):
            for c_key, _, _, _ in self.multi_tuples:
                k = len(c_key.split(":"))
                orders[k] = orders.get(k, 0) + 1

        return {
            "dataset_id": self.dataset_id,
            "source_family": self.entry.source_family,
            "benchmark_role": self.entry.benchmark_role,
            "status": self.entry.status,
            "materialized_records": len(self.records),
            "scored_materialized_records": n_scored,
            "total_records_incl_indexed_multis": len(self.records)
            + (len(self.multi_tuples) if (self.multi_tuples and not self.assay_metadata.get("materialized_all_multis", False)) else 0),
            "order_distribution": dict(sorted(orders.items())),
            "score_semantics": self.entry.score_semantics.model_dump(),
        }

    def subset_by_uniprot(self, uniprot_id: str) -> "BenchmarkDataset":
        """Returns a single-protein view for multi-protein FireProtDB datasets."""
        if uniprot_id not in self.proteins_by_uniprot:
            raise KeyError(f"UniProt '{uniprot_id}' not present in '{self.dataset_id}'.")
        sub_recs = [v for v in self.records if v.protein_id == uniprot_id]
        return BenchmarkDataset(
            dataset_id=f"{self.dataset_id}__{uniprot_id}",
            entry=self.entry,
            protein=self.proteins_by_uniprot[uniprot_id],
            records=sub_recs,
            assay_metadata={**self.assay_metadata, "subset_uniprot_id": uniprot_id},
            proteins_by_uniprot={uniprot_id: self.proteins_by_uniprot[uniprot_id]},
        )

    def get_split(
        self,
        protocol: SplitProtocolName,
        seed: int = 42,
        **kwargs: Any,
    ) -> Tuple[List[VariantRecord], List[VariantRecord], List[VariantRecord], BenchmarkSplitManifest]:
        """Generates a protocol-validated, leakage-checked split manifest for this dataset."""
        from evanthea.benchmark.protocols import generate_standardized_split

        return generate_standardized_split(self, protocol=protocol, seed=seed, **kwargs)

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "entry": self.entry.model_dump(),
            "assay_metadata": self.assay_metadata,
        }

    def get_manifest(self) -> Dict[str, Any]:
        summary = self.validate()
        payload = {
            "dataset_id": self.dataset_id,
            "version": self.entry.version,
            "raw_data_sha256": self.entry.raw_data_sha256,
            "reference_sequence_sha256": self.entry.reference_sequence_sha256,
            "validation_summary": summary,
        }
        payload["manifest_sha256"] = compute_canonical_sha256(payload)
        return payload
