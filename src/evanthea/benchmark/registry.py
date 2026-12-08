"""Phase 11.0 Unified Dataset Registry loader and contract/checksum verifier."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from evanthea.benchmark.schemas import DatasetRegistryEntry, DatasetRegistryManifest
from evanthea.protein.sequence import compute_sequence_hash, validate_amino_acid_string


DEFAULT_REGISTRY_PATH = Path("configs/datasets/registry.yaml")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class DatasetRegistry:
    """Central source of truth for EVANTHEA's qualified multi-protein benchmark datasets."""

    def __init__(
        self,
        manifest: DatasetRegistryManifest,
        entries: Dict[str, DatasetRegistryEntry],
        registry_dir: Path,
    ):
        self.manifest = manifest
        self._entries = dict(entries)
        self.registry_dir = registry_dir

    @classmethod
    def load(cls, registry_path: Path = DEFAULT_REGISTRY_PATH) -> "DatasetRegistry":
        """Loads and Pydantic-validates the root registry.yaml and all dataset YAML files."""
        reg_path = Path(registry_path)
        if not reg_path.is_file():
            raise FileNotFoundError(f"Dataset registry manifest not found: {reg_path}")

        raw_manifest = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
        manifest = DatasetRegistryManifest(**raw_manifest)

        reg_dir = reg_path.parent
        entries: Dict[str, DatasetRegistryEntry] = {}

        for rel_file in manifest.dataset_files:
            cfg_path = reg_dir / rel_file
            if not cfg_path.is_file():
                raise FileNotFoundError(f"Referenced dataset config not found: {cfg_path}")
            raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw_cfg, dict) and "datasets" in raw_cfg:
                raw_items = raw_cfg["datasets"]
            elif isinstance(raw_cfg, dict):
                raw_items = [raw_cfg]
            else:
                raise ValueError(f"Invalid dataset YAML structure in {cfg_path}")

            for item in raw_items:
                entry = DatasetRegistryEntry(**item)
                if entry.dataset_id in entries:
                    raise ValueError(f"Duplicate dataset_id '{entry.dataset_id}' in dataset registry.")
                entries[entry.dataset_id] = entry

        return cls(manifest=manifest, entries=entries, registry_dir=reg_dir)

    def get(self, dataset_id: str) -> DatasetRegistryEntry:
        """Returns the DatasetRegistryEntry for dataset_id (supporting '<BASE>__<UNIPROT>' views) or raises KeyError."""
        if dataset_id in self._entries:
            return self._entries[dataset_id]
        if "__" in dataset_id:
            base_id, _ = dataset_id.split("__", 1)
            if base_id in self._entries:
                return self._entries[base_id]
        raise KeyError(f"Dataset '{dataset_id}' not found in registry. Available: {sorted(self._entries.keys())}")

    def list_ids(self) -> List[str]:
        return list(self._entries.keys())

    def list_entries(
        self,
        source_family: Optional[str] = None,
        benchmark_role: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[DatasetRegistryEntry]:
        """Filters registered dataset entries by family, role, or status."""
        results = list(self._entries.values())
        if source_family is not None:
            results = [e for e in results if e.source_family == source_family]
        if benchmark_role is not None:
            results = [e for e in results if e.benchmark_role == benchmark_role]
        if status is not None:
            results = [e for e in results if e.status == status]
        return results

    def verify_files_and_checksums(
        self,
        repo_root: Path = Path("."),
        verify_csv_columns: bool = True,
    ) -> List[Dict[str, Any]]:
        """Verifies raw CSV files, SHA-256 checksums, FASTA hashes, and mapped CSV column headers."""
        reports: List[Dict[str, Any]] = []
        for entry in self._entries.values():
            raw_p = repo_root / entry.raw_data_path
            if not raw_p.is_file():
                raise FileNotFoundError(f"Missing raw data file for '{entry.dataset_id}': {raw_p}")

            actual_csv_sha = _file_sha256(raw_p)
            if entry.raw_data_sha256 and actual_csv_sha != entry.raw_data_sha256:
                raise ValueError(
                    f"CSV SHA-256 mismatch for '{entry.dataset_id}': "
                    f"expected={entry.raw_data_sha256}, actual={actual_csv_sha}"
                )

            actual_fasta_seq_sha: Optional[str] = None
            if entry.reference_fasta_path:
                fasta_p = repo_root / entry.reference_fasta_path
                if not fasta_p.is_file():
                    raise FileNotFoundError(f"Missing FASTA file for '{entry.dataset_id}': {fasta_p}")
                lines = fasta_p.read_text(encoding="utf-8").splitlines()
                wt_seq = validate_amino_acid_string("".join(l.strip() for l in lines if not l.startswith(">")).upper())
                actual_fasta_seq_sha = compute_sequence_hash(wt_seq)
                if entry.reference_sequence_sha256 and actual_fasta_seq_sha != entry.reference_sequence_sha256:
                    raise ValueError(
                        f"Reference sequence SHA-256 mismatch for '{entry.dataset_id}': "
                        f"expected={entry.reference_sequence_sha256}, actual={actual_fasta_seq_sha}"
                    )

            missing_cols: List[str] = []
            if verify_csv_columns and entry.column_mapping:
                with open(raw_p, "r", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    header = set(next(reader, []))
                missing_cols = [col for col in entry.column_mapping.values() if col not in header]
                if missing_cols:
                    raise ValueError(
                        f"CSV header for '{entry.dataset_id}' ({raw_p}) is missing mapped columns: {missing_cols}"
                    )

            reports.append(
                {
                    "dataset_id": entry.dataset_id,
                    "source_family": entry.source_family,
                    "benchmark_role": entry.benchmark_role,
                    "status": entry.status,
                    "raw_csv_sha256_verified": actual_csv_sha == entry.raw_data_sha256 if entry.raw_data_sha256 else True,
                    "fasta_sha256_verified": (
                        actual_fasta_seq_sha == entry.reference_sequence_sha256
                        if (entry.reference_fasta_path and entry.reference_sequence_sha256)
                        else True
                    ),
                    "csv_columns_verified": len(missing_cols) == 0,
                }
            )
        return reports

    def summary_rows(self) -> List[Dict[str, Any]]:
        """Returns compact registry rows suitable for dataset_registry.csv reporting."""
        rows: List[Dict[str, Any]] = []
        for e in self._entries.values():
            rows.append(
                {
                    "dataset_id": e.dataset_id,
                    "version": e.version,
                    "source_family": e.source_family,
                    "benchmark_role": e.benchmark_role,
                    "status": e.status,
                    "protein_name": e.protein_name,
                    "uniprot_accession": e.uniprot_accession or "multi",
                    "leakage_group": e.leakage_group,
                    "score_column": e.score_semantics.score_column,
                    "property_name": e.score_semantics.property_name,
                    "units": e.score_semantics.units,
                    "direction": e.score_semantics.direction,
                    "sign_convention": e.score_semantics.sign_convention or "none",
                    "supported_protocols": ",".join(e.supported_split_protocols),
                    "prior_phase_exposure": ",".join(e.prior_phase_exposure),
                    "raw_data_sha256": e.raw_data_sha256 or "",
                }
            )
        return rows

    def load_dataset(
        self,
        dataset_id: str,
        repo_root: Path = Path("."),
        **adapter_kwargs: Any,
    ):
        """Loads a registered dataset (or '<FireProtDB_*>__<UNIPROT>' single-protein view) via its canonical adapter."""
        from evanthea.benchmark.adapters import FireProtDBAdapter, ProteinGymAdapter

        if dataset_id not in self._entries and "__" in dataset_id:
            base_id, uid = dataset_id.split("__", 1)
            entry = self.get(base_id)
            if entry.source_family == "fireprotdb":
                ds = FireProtDBAdapter().load(entry, repo_root=repo_root, target_uniprot_id=uid)
                return ds.subset_by_uniprot(uid)

        entry = self.get(dataset_id)
        if entry.source_family == "proteingym":
            return ProteinGymAdapter().load(entry, repo_root=repo_root, **adapter_kwargs)
        if entry.source_family == "fireprotdb":
            return FireProtDBAdapter().load(entry, repo_root=repo_root, **adapter_kwargs)
        raise ValueError(f"Unsupported source_family '{entry.source_family}' for '{dataset_id}'.")
