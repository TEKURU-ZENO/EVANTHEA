"""Structural validation coordinator applying biophysical quality gates, evidence provenance checks, and persistent caching."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from evanthea.memory.storage import PersistentMemoryStore
from evanthea.protein.sequence import compute_sequence_hash, validate_amino_acid_string
from evanthea.structure.metrics import (
    compute_contact_map,
    compute_contact_preservation,
    compute_rmsd,
    compute_sasa,
    detect_steric_clashes,
)
from evanthea.structure.predictor import MockStructurePredictor, ReferencePDBLoader, StructurePredictor
from evanthea.structure.relaxation import StructureRelaxer
from evanthea.structure.schema import (
    ClashRecord,
    EvidenceType,
    StructuralAssessment,
    StructuralVerdict,
    StructurePredictionResult,
)


class StructuralValidator:
    """Coordinates 3D template-based geometric screening / structure prediction and hardened quality gates.

    Scientific Hardening Features:
      - `reject_mock_structures=True`: Prevents synthetic mock structures from being accepted as real evidence.
      - `require_reference_comparison=True`: Marks incomplete evaluations lacking reference RMSD/contacts as `UNKNOWN`
        (and `is_structurally_viable=False`) rather than silently passing.
      - Note: When backed by `ExperimentalTemplateStructurePredictor`, results have `EvidenceType.INFERRED`
        and serve as a crystal-template steric/contact geometric screening layer rather than an independent
        de novo mutant fold prediction or experimentally solved mutant structure.
    """

    def __init__(
        self,
        predictor: Optional[StructurePredictor] = None,
        min_plddt: float = 70.0,
        max_rmsd: float = 2.5,
        max_clashes: int = 5,
        min_contact_preservation: float = 0.85,
        max_hydrophobic_sasa_delta: float = 600.0,
        sasa_points: int = 48,
        relaxer: Optional[StructureRelaxer] = None,
        memory_store: Optional[PersistentMemoryStore] = None,
        reject_mock_structures: bool = False,
        require_reference_comparison: bool = False,
    ) -> None:
        self.predictor = predictor or MockStructurePredictor()
        self.min_plddt = min_plddt
        self.max_rmsd = max_rmsd
        self.max_clashes = max_clashes
        self.min_contact_preservation = min_contact_preservation
        self.max_hydrophobic_sasa_delta = max_hydrophobic_sasa_delta
        self.sasa_points = sasa_points
        self.relaxer = relaxer or StructureRelaxer()
        self.memory_store = memory_store
        self.reject_mock_structures = reject_mock_structures
        self.require_reference_comparison = require_reference_comparison
        self.reference_loader = ReferencePDBLoader()

        # Reference structure data
        self.ref_ca_coords: Optional[np.ndarray] = None
        self.ref_contacts: Optional[np.ndarray] = None
        self.ref_sequence: Optional[str] = None
        self.ref_hydrophobic_sasa: Optional[float] = None
        self.ref_clash_count: int = 0
        self.ref_pdb_text: Optional[str] = None
        self._in_memory_cache: Dict[str, Tuple[StructuralAssessment, str]] = {}

    def set_reference_from_text(self, pdb_text: str, structure_id: str = "REF") -> None:
        """Sets wild-type reference structure from PDB text."""
        self._in_memory_cache.clear()
        struct = self.reference_loader.load_from_text(pdb_text, structure_id=structure_id)
        coords, seq = self.reference_loader.extract_ca_coordinates(struct)
        contacts = compute_contact_map(struct)
        _, hydro_sasa = compute_sasa(struct, n_points=self.sasa_points)
        ref_clashes = detect_steric_clashes(struct)

        self.ref_ca_coords = coords
        self.ref_contacts = contacts
        self.ref_sequence = seq
        self.ref_hydrophobic_sasa = hydro_sasa
        self.ref_clash_count = len(ref_clashes)
        self.ref_pdb_text = pdb_text

    def set_reference_from_file(self, pdb_path: Union[Path, str], structure_id: str = "REF") -> None:
        """Sets wild-type reference structure from PDB file on disk."""
        with open(pdb_path, "r", encoding="utf-8") as f:
            self.set_reference_from_text(f.read(), structure_id=structure_id)

    def validate_candidate(
        self,
        sequence: str,
        variant_id: str = "VAR",
    ) -> Tuple[StructuralAssessment, str]:
        """Performs full 3D prediction, biophysical metric evaluation, and hardened quality gate auditing."""
        cleaned = validate_amino_acid_string(sequence)
        seq_hash = compute_sequence_hash(cleaned)

        # 0. Check fast in-memory cache
        if seq_hash in self._in_memory_cache:
            cached_assess, cached_pdb = self._in_memory_cache[seq_hash]
            meta_copy = dict(cached_assess.metadata)
            meta_copy["cached"] = True
            return cached_assess.model_copy(update={"variant_id": variant_id, "metadata": meta_copy}), cached_pdb

        # 1. Check persistent memory store cache
        if self.memory_store is not None:
            cached = self.memory_store.get_structural_evaluation(seq_hash)
            if cached is not None:
                assess_dict, pdb_text = cached
                clashes = [ClashRecord(**c) for c in assess_dict.get("clashes", [])]
                assess_dict["clashes"] = clashes
                assess_dict["sequence"] = cleaned
                assessment = StructuralAssessment(**assess_dict)
                assessment.metadata["cached"] = True
                return assessment, pdb_text

        # 2. Predict 3D structure
        pred_res = self.predictor.predict_structure(cleaned, variant_id=variant_id)
        raw_pdb = pred_res.pdb_text
        is_mock_pred = (
            pred_res.is_mock
            or pred_res.evidence_type == EvidenceType.SIMULATED
            or "EVANTHEA SYNTHETIC PREDICTED STRUCTURE" in raw_pdb
            or pred_res.metadata.get("predictor") == "MockStructurePredictor"
        )
        evidence_type = EvidenceType.SIMULATED if is_mock_pred else pred_res.evidence_type

        # 3. Optional relaxation / clash relief
        relaxed_pdb, was_relaxed = self.relaxer.relax_pdb_text(raw_pdb)
        final_pdb = relaxed_pdb

        # 4. Parse structure and compute biophysical metrics
        struct = self.reference_loader.load_from_text(final_pdb, structure_id=variant_id)
        mut_coords, _ = self.reference_loader.extract_ca_coordinates(struct)

        plddt_per_res = pred_res.plddt_scores
        mean_plddt = pred_res.mean_plddt
        disordered_count = sum(1 for p in plddt_per_res if p < 50.0)

        clashes = detect_steric_clashes(struct)
        clash_count = max(0, len(clashes) - self.ref_clash_count)

        mut_contacts = compute_contact_map(struct)
        contact_preservation = None
        if self.ref_contacts is not None and self.ref_contacts.shape == mut_contacts.shape:
            contact_preservation = compute_contact_preservation(self.ref_contacts, mut_contacts)

        rmsd = None
        if self.ref_ca_coords is not None and len(self.ref_ca_coords) == len(mut_coords):
            rmsd = compute_rmsd(self.ref_ca_coords, mut_coords)

        total_sasa, hydro_sasa = compute_sasa(struct, n_points=self.sasa_points)

        # 5. Quality gate & scientific hardening evaluation
        violations: List[str] = []
        verdict = StructuralVerdict.PASS

        if self.reject_mock_structures and is_mock_pred:
            violations.append(
                "Synthetic mock structure rejected: simulated structures cannot be accepted as real structural evidence"
            )

        if self.require_reference_comparison and (rmsd is None or contact_preservation is None):
            violations.append(
                "Incomplete structural evaluation: reference RMSD or contact preservation is unavailable -> status UNKNOWN"
            )
            verdict = StructuralVerdict.UNKNOWN

        if mean_plddt is not None and mean_plddt < self.min_plddt:
            violations.append(f"Mean pLDDT ({mean_plddt:.1f}) below threshold ({self.min_plddt:.1f})")

        if rmsd is not None and rmsd > self.max_rmsd:
            violations.append(f"C-alpha RMSD ({rmsd:.2f} A) exceeds maximum threshold ({self.max_rmsd:.2f} A)")

        if clash_count > self.max_clashes:
            violations.append(f"Severe steric clashes count ({clash_count}) exceeds threshold ({self.max_clashes})")

        if contact_preservation is not None and contact_preservation < self.min_contact_preservation:
            violations.append(
                f"Contact preservation ({contact_preservation:.2f}) below threshold ({self.min_contact_preservation:.2f})"
            )

        if self.ref_hydrophobic_sasa is not None:
            delta_hydro = hydro_sasa - self.ref_hydrophobic_sasa
            if delta_hydro > self.max_hydrophobic_sasa_delta:
                violations.append(
                    f"Excess exposed hydrophobic SASA (+{delta_hydro:.1f} A^2) exceeds aggregation risk limit ({self.max_hydrophobic_sasa_delta:.1f} A^2)"
                )

        if len(violations) > 0 and verdict != StructuralVerdict.UNKNOWN:
            verdict = StructuralVerdict.FAIL

        is_viable = (verdict == StructuralVerdict.PASS) and (len(violations) == 0)

        assessment = StructuralAssessment(
            sequence_hash=seq_hash,
            variant_id=variant_id,
            sequence=cleaned,
            mean_plddt=mean_plddt,
            plddt_per_residue=plddt_per_res,
            disordered_residues_count=disordered_count,
            coordinate_atom_scope=pred_res.coordinate_atom_scope,
            limitations=list(pred_res.limitations),
            rmsd_to_reference=rmsd,
            clash_count=clash_count,
            clashes=clashes,
            contact_preservation_ratio=contact_preservation,
            sasa_total=total_sasa,
            sasa_hydrophobic=hydro_sasa,
            is_structurally_viable=is_viable,
            verdict=verdict,
            evidence_type=evidence_type,
            violations=violations,
            metadata={
                "was_relaxed": was_relaxed,
                "predictor": pred_res.metadata.get("predictor", "unknown"),
                "evidence_type": evidence_type.value,
                "verdict": verdict.value,
                "coordinate_atom_scope": pred_res.coordinate_atom_scope,
            },
        )

        # 6. Save to in-memory and persistent memory store cache
        self._in_memory_cache[seq_hash] = (assessment, final_pdb)
        if self.memory_store is not None:
            assess_payload = assessment.model_dump()
            self.memory_store.save_structural_evaluation(assess_payload, final_pdb)

        return assessment, final_pdb

    def batch_validate(
        self,
        variants: List[Tuple[str, str]],
    ) -> List[Tuple[StructuralAssessment, str]]:
        """Validates a batch of (sequence, variant_id) tuples."""
        results = []
        for seq, var_id in variants:
            res = self.validate_candidate(seq, variant_id=var_id)
            results.append(res)
        return results
