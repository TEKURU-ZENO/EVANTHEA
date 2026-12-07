"""Phase 15.2 Multi-Dimensional Structural Quality Control (QC) Engine."""

from __future__ import annotations

from typing import List, Optional
import numpy as np

from evanthea.structure.registry.structure_registry import RegisteredStructureRecord
from evanthea.structure.schemas import QCSuitabilityStatus, StructuralEvidenceClass, StructuralQCReport


class StructuralQCEngine:
    """Evaluates 10 independent structural QC dimensions without opaque single-score collapse."""

    def __init__(
        self,
        min_seq_identity: float = 0.85,
        min_coverage_warn: float = 0.25,
        min_coverage_reject: float = 0.05,
        max_resolution_angstrom: float = 3.5,
        max_ca_ca_break: float = 4.5,
    ) -> None:
        self.min_seq_identity = min_seq_identity
        self.min_coverage_warn = min_coverage_warn
        self.min_coverage_reject = min_coverage_reject
        self.max_resolution_angstrom = max_resolution_angstrom
        self.max_ca_ca_break = max_ca_ca_break

    def assess(self, record: RegisteredStructureRecord) -> StructuralQCReport:
        prov = record.provenance
        if record.bundle is None or record.mapping is None or prov.evidence_class == StructuralEvidenceClass.UNAVAILABLE:
            return StructuralQCReport(
                structure_id=prov.structure_id,
                evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                suitability_status="REJECT",
                sequence_identity=0.0,
                coverage_fraction=0.0,
                coordinate_integrity_rate=0.0,
                exclusion_reasons=["No usable structural file resolved in registry."],
            )

        bundle = record.bundle
        mapping = record.mapping
        cid = mapping.chain_id
        chain_res = bundle.residues_by_chain.get(cid, [])

        # Coordinate integrity & backbone breaks from BioPython model 0
        bio_chain = bundle.bio_structure[0][cid]
        ca_pts: List[np.ndarray] = []
        valid_bb = 0
        missing_bb = 0
        for rinfo in chain_res:
            if rinfo.has_full_backbone:
                valid_bb += 1
            else:
                missing_bb += 1

        for res in bio_chain:
            if res.id[0] == " " and res.has_id("CA"):
                ca_pts.append(np.asarray(res["CA"].get_coord(), dtype=np.float64))

        breaks = 0
        geom_anom = 0
        for i in range(1, len(ca_pts)):
            d = float(np.linalg.norm(ca_pts[i] - ca_pts[i - 1]))
            if d > self.max_ca_ca_break:
                breaks += 1
            if d < 2.2 or d > 4.3:
                geom_anom += 1

        coord_integrity = float(valid_bb / max(len(chain_res), 1)) if chain_res else 0.0
        mapped_bfs = [e.bfactor_or_plddt for e in mapping.entries if e.is_mapped and e.bfactor_or_plddt is not None]
        if prov.evidence_class == StructuralEvidenceClass.PREDICTED_STRUCTURE:
            mean_conf = float(np.mean(mapped_bfs)) if mapped_bfs else None
            conf_kind = "plddt"
        else:
            mean_conf = None  # Never conflate X-ray B-factors with neural pLDDT
            conf_kind = "bfactor_only" if mapped_bfs else "none"

        warnings: List[str] = []
        exclusions: List[str] = []

        if mapping.coverage_fraction < self.min_coverage_reject:
            exclusions.append(f"Coverage {mapping.coverage_fraction:.1%} < {self.min_coverage_reject:.0%} minimum.")
        elif mapping.coverage_fraction < self.min_coverage_warn:
            warnings.append(f"Construct covers localized domain only ({mapping.coverage_fraction:.1%} of canonical length).")
        elif mapping.coverage_fraction < 0.95:
            warnings.append(f"Partial canonical coverage ({mapping.coverage_fraction:.1%}); unmapped termini excluded.")

        if mapping.sequence_identity < self.min_seq_identity:
            exclusions.append(f"Aligned identity {mapping.sequence_identity:.1%} < {self.min_seq_identity:.0%} threshold.")

        if bundle.resolution_angstrom is not None and bundle.resolution_angstrom > self.max_resolution_angstrom:
            warnings.append(f"Low resolution {bundle.resolution_angstrom:.2f} A > {self.max_resolution_angstrom:.1f} A.")

        if breaks > 0:
            warnings.append(f"Detected {breaks} backbone chain discontinuity/break(s).")
        if bundle.ligand_names:
            warnings.append(f"Contains bound hetero-ligands/cofactors: {bundle.ligand_names[:6]}.")
        if prov.evidence_class == StructuralEvidenceClass.PREDICTED_STRUCTURE and mean_conf is not None and mean_conf < 70.0:
            warnings.append(f"Mean predicted pLDDT={mean_conf:.1f} < 70 indicates disordered/flexible regions.")

        status: QCSuitabilityStatus = "REJECT" if exclusions else ("WARN" if warnings else "ACCEPT")

        return StructuralQCReport(
            structure_id=prov.structure_id,
            evidence_class=prov.evidence_class,
            suitability_status=status,
            sequence_identity=mapping.sequence_identity,
            coverage_fraction=mapping.coverage_fraction,
            resolution_angstrom=bundle.resolution_angstrom,
            coordinate_integrity_rate=coord_integrity,
            chain_break_count=breaks,
            severe_geometry_anomalies=geom_anom,
            missing_backbone_residues=missing_bb,
            mean_confidence=mean_conf,
            confidence_kind=conf_kind,  # type: ignore[arg-type]
            has_ligands_or_cofactors=bool(bundle.ligand_names),
            ligand_names=bundle.ligand_names,
            assembly_note=f"chain_{cid}_models_{bundle.n_models}",
            warnings=warnings,
            exclusion_reasons=exclusions,
        )
