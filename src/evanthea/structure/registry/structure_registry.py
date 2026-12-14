"""Phase 15.1 Versioned Structural Registry & Provenance Store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import yaml

from evanthea.structure.ingestion.parsers import ParsedStructureBundle, parse_structure_file
from evanthea.structure.ingestion.sequence_mapping import StructureSequenceMapper
from evanthea.structure.schemas import (
    StructuralEvidenceClass,
    StructureProvenance,
    StructureSequenceMapping,
)

DEFAULT_STRUCTURE_REGISTRY_PATH = Path("configs/structure/registry.yaml")


@dataclass
class RegisteredStructureRecord:
    """Loaded, mapped, and provenance-tagged structural record from registry."""

    target_id: str
    uniprot: str
    role: str
    provenance: StructureProvenance
    bundle: Optional[ParsedStructureBundle]
    mapping: Optional[StructureSequenceMapping]


class StructureRegistry:
    """Single source of truth for experimental and predicted WT structures with full SHA-256 provenance."""

    def __init__(self, entries: Dict[str, dict]) -> None:
        self._entries = dict(entries)
        self._uniprot_map: Dict[str, str] = {}
        for k, spec in self._entries.items():
            uid = spec.get("uniprot")
            if uid and uid not in self._uniprot_map:
                self._uniprot_map[str(uid)] = k
        self._bundle_cache: Dict[str, ParsedStructureBundle] = {}
        self.mapper = StructureSequenceMapper()

    @classmethod
    def load(cls, path: Path = DEFAULT_STRUCTURE_REGISTRY_PATH) -> "StructureRegistry":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(entries=raw.get("targets", {}))

    def _resolve_key(self, target_id: str) -> Optional[str]:
        if target_id in self._entries:
            return target_id
        if target_id in self._uniprot_map:
            return self._uniprot_map[target_id]
        if "__" in target_id:
            suffix = target_id.split("__")[-1]
            if suffix in self._entries:
                return suffix
            if suffix in self._uniprot_map:
                return self._uniprot_map[suffix]
        if target_id.startswith("FireProtDB_"):
            uid = target_id.split("FireProtDB_", 1)[1]
            if uid in self._entries:
                return uid
            if uid in self._uniprot_map:
                return self._uniprot_map[uid]
        return None

    def has_target(self, target_id: str) -> bool:
        return self._resolve_key(target_id) is not None

    def _load_cached(self, file_path: Path, structure_id: str) -> ParsedStructureBundle:
        key = str(file_path.resolve())
        if key not in self._bundle_cache:
            self._bundle_cache[key] = parse_structure_file(file_path, structure_id=structure_id)
        return self._bundle_cache[key]

    def get_structure(
        self,
        target_id: str,
        canonical_sequence: str,
        source_preference: str = "experimental_first",
    ) -> RegisteredStructureRecord:
        """Resolves experimental vs predicted structures explicitly without silent fabrication."""
        rkey = self._resolve_key(target_id)
        spec = self._entries.get(rkey) if rkey is not None else None
        if spec is None:
            prov = StructureProvenance(
                structure_id=f"{target_id}_UNAVAILABLE",
                evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                source_type="unavailable",
                limitations=[f"Target '{target_id}' is absent from structural registry."],
            )
            return RegisteredStructureRecord(target_id=target_id, uniprot="UNKNOWN", role="unknown", provenance=prov, bundle=None, mapping=None)

        exp_p = Path(spec["experimental_pdb"]) if spec.get("experimental_pdb") else None
        pred_p = Path(spec["predicted_pdb"]) if spec.get("predicted_pdb") else None

        chosen_p: Optional[Path] = None
        ev_class = StructuralEvidenceClass.UNAVAILABLE
        src_type = "unavailable"
        lims = []

        order = [("experimental", exp_p), ("predicted", pred_p)] if source_preference == "experimental_first" else [("predicted", pred_p), ("experimental", exp_p)]
        for kind, cand_p in order:
            if cand_p is not None and cand_p.is_file():
                chosen_p = cand_p
                if kind == "experimental":
                    ev_class = StructuralEvidenceClass.EXPERIMENTAL_STRUCTURE
                    src_type = "rcsb_pdb_nmr_ensemble" if cand_p.stem.upper() == "1JMQ" else "rcsb_pdb_xray"
                else:
                    ev_class = StructuralEvidenceClass.PREDICTED_STRUCTURE
                    src_type = "alphafolddb_v6"
                    lims.append("Predicted AlphaFoldDB structure (pLDDT confidence != experimental stability).")
                break

        if chosen_p is None:
            prov = StructureProvenance(
                structure_id=f"{target_id}_UNAVAILABLE",
                evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                source_type="unavailable",
                accession=spec.get("uniprot"),
                limitations=["No local experimental or predicted structure file exists on disk."],
            )
            return RegisteredStructureRecord(
                target_id=target_id,
                uniprot=str(spec.get("uniprot", "")),
                role=str(spec.get("role", "")),
                provenance=prov,
                bundle=None,
                mapping=None,
            )

        sid = f"{target_id}_{chosen_p.stem}"
        bundle = self._load_cached(chosen_p, structure_id=sid)
        if bundle.n_models > 1 and src_type == "rcsb_pdb_xray":
            src_type = "rcsb_pdb_nmr_ensemble"
        mapping = self.mapper.map_sequence(bundle, canonical_sequence)
        if mapping.coverage_fraction < 0.99:
            lims.append(f"Partial structural coverage ({mapping.coverage_fraction:.1%}); unmapped canonical regions remain UNAVAILABLE.")

        prov = StructureProvenance(
            structure_id=sid,
            evidence_class=ev_class,
            source_type=src_type,  # type: ignore[arg-type]
            accession=chosen_p.stem if ev_class == StructuralEvidenceClass.EXPERIMENTAL_STRUCTURE else spec.get("uniprot"),
            chain_id=mapping.chain_id,
            model_index=0,
            file_path=str(chosen_p),
            file_sha256=bundle.file_sha256,
            resolution_angstrom=bundle.resolution_angstrom,
            experimental_method=bundle.experimental_method,
            preprocessing_steps=["gemmi_parse", "biopython_parse", "global_sequence_alignment"],
            limitations=lims,
        )
        return RegisteredStructureRecord(
            target_id=target_id,
            uniprot=str(spec.get("uniprot", "")),
            role=str(spec.get("role", "")),
            provenance=prov,
            bundle=bundle,
            mapping=mapping,
        )
