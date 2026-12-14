"""Phase 18.1C Structural Coordinate, Provenance, QC & Non-Fabrication Auditor."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.structure.integration import StructuralObjectiveAdapter, build_target_structural_profile
from evanthea.structure.schemas import StructuralEvidenceClass
from evanthea.validation.validation_registry import file_sha256


class StructureIntegrityAuditor:
    """Audits local PDB/AlphaFold coordinate files and verifies honest UNAVAILABLE propagation on unmapped targets."""

    def __init__(self, repo_root: Path = Path("."), registry_path: Path = DEFAULT_REGISTRY_PATH) -> None:
        self.repo_root = Path(repo_root)
        self.registry = DatasetRegistry.load(self.repo_root / registry_path)

    def audit_all(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        targets = [
            ("GFP_AEQVI_Sarkisyan_2016", True),
            ("SPG1_STRSG_Olson_2014", True),
            ("YAP1_HUMAN_Araya_2012", True),
            ("BLAT_ECOLX_Firnberg_2014", True),
            ("P53_HUMAN_Giacomelli_NULL_Nutlin_2018", False),
            ("FireProtDB_ddG_v2__P00648", True),
            ("FireProtDB_ddG_v2__P01053", False),
        ]
        for tid, expect_usable in targets:
            ds = self.registry.load_dataset(tid, repo_root=self.repo_root)
            prof = build_target_structural_profile(
                tid,
                ds.protein.wildtype_sequence,
                use_openmm_md=False,
            )
            adapter = StructuralObjectiveAdapter(prof, mode="full_si")
            sample_muts = ds.records[0].mutations if ds.records else []
            bundle = adapter.evaluate_mutations(sample_muts, variant_id="audit_probe")

            fpath = prof.record.provenance.file_path
            disk_sha_ok = True
            if fpath and (self.repo_root / fpath).is_file():
                actual_sha = file_sha256(self.repo_root / fpath)
                if prof.record.provenance.file_sha256:
                    disk_sha_ok = actual_sha == prof.record.provenance.file_sha256

            if expect_usable:
                non_fabrication_ok = (
                    prof.is_usable
                    and prof.record.provenance.evidence_class != StructuralEvidenceClass.UNAVAILABLE
                    and disk_sha_ok
                )
            else:
                # Targets without 3D files MUST report UNAVAILABLE and None plausibility (never fabricated 0.0!)
                non_fabrication_ok = (
                    prof.record.provenance.evidence_class == StructuralEvidenceClass.UNAVAILABLE
                    and bundle.evidence_class == StructuralEvidenceClass.UNAVAILABLE
                    and bundle.structural_plausibility is None
                    and bundle.local_packing_compatibility is None
                    and bundle.interaction_preservation is None
                )

            rows.append(
                {
                    "target_id": tid,
                    "structure_id": prof.record.provenance.structure_id,
                    "source_type": prof.record.provenance.source_type,
                    "evidence_class": prof.record.provenance.evidence_class.value,
                    "qc_suitability": prof.qc_report.suitability_status,
                    "mapped_residue_count": len(prof.residue_envs),
                    "wt_sequence_length": ds.protein.length,
                    "expected_structure_available": expect_usable,
                    "observed_usable": prof.is_usable,
                    "file_sha256_verified": disk_sha_ok,
                    "non_fabrication_verified": non_fabrication_ok,
                    "integrity_passed": non_fabrication_ok,
                }
            )
        return rows
