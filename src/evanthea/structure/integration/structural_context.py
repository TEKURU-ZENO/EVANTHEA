"""Phase 15.7 Unified Target Structural Context Builder & Tier-3 Cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.structure.ensembles import StructuralEnsembleEngine
from evanthea.structure.interactions import InteractionPerturbationEngine, StructuralInteractionGraph
from evanthea.structure.mutation_impact import MutationStructuralImpactEngine, OpenMMTier3MutantRelaxer
from evanthea.structure.quality import StructuralQCEngine
from evanthea.structure.registry import RegisteredStructureRecord, StructureRegistry
from evanthea.structure.residue_intelligence import ResidueEnvironmentEngine
from evanthea.structure.schemas import (
    EnsembleSummary,
    MutationImpactReport,
    ResidueEnvironment,
    StructuralEvidenceClass,
    StructuralQCReport,
)


@dataclass
class TargetStructuralProfile:
    """Complete precomputed structural intelligence profile for one target protein."""

    target_id: str
    canonical_sequence: str
    record: RegisteredStructureRecord
    predicted_record: Optional[RegisteredStructureRecord]
    qc_report: StructuralQCReport
    residue_envs: Dict[int, ResidueEnvironment]
    interaction_graph: StructuralInteractionGraph
    perturbation_engine: InteractionPerturbationEngine
    impact_engine: MutationStructuralImpactEngine
    ensemble_summary: EnsembleSummary
    amber_cache: Dict[str, Dict[str, float]]

    @property
    def is_usable(self) -> bool:
        return (
            self.qc_report.suitability_status != "REJECT"
            and self.record.provenance.evidence_class != StructuralEvidenceClass.UNAVAILABLE
        )


def build_target_structural_profile(
    target_id: str,
    canonical_sequence: str,
    registry: Optional[StructureRegistry] = None,
    use_openmm_md: bool = True,
    amber_cache: Optional[Dict[str, Dict[str, float]]] = None,
    source_preference: str = "experimental_first",
) -> TargetStructuralProfile:
    """Constructs QC, residue environments, interaction network, impact engine & ensemble summary ONCE per target."""
    reg = registry or StructureRegistry.load()
    rec = reg.get_structure(target_id, canonical_sequence, source_preference=source_preference)
    pred_rec = reg.get_structure(target_id, canonical_sequence, source_preference="predicted_first")
    if pred_rec.provenance.evidence_class != StructuralEvidenceClass.PREDICTED_STRUCTURE:
        pred_rec = None

    qc = StructuralQCEngine().assess(rec)
    envs = ResidueEnvironmentEngine().compute(rec, canonical_sequence)
    igraph = StructuralInteractionGraph.build(rec, envs)
    pert = InteractionPerturbationEngine(igraph, envs)

    relaxer = None
    if rec.bundle is not None and rec.mapping is not None and rec.provenance.file_path:
        from pathlib import Path
        relaxer = OpenMMTier3MutantRelaxer(
            pdb_path=Path(rec.provenance.file_path),
            chain_id=rec.mapping.chain_id,
            canonical_to_struct_resnum=rec.mapping.canonical_to_struct_resnum,
            canonical_seq=canonical_sequence,
        )
    imp = MutationStructuralImpactEngine(rec, envs, pert, relaxer=relaxer)
    ens = StructuralEnsembleEngine().analyze(
        rec,
        predicted_record=pred_rec,
        use_openmm_md_if_single_model=use_openmm_md,
    )
    if amber_cache is not None:
        a_cache = amber_cache
    elif relaxer is not None:
        stem = relaxer.pdb_path.stem
        a_cache = {
            k.split(":")[-1]: v
            for k, v in relaxer._cache.items()
            if f"|{stem}:" in k and "amber_delta_e_kj_mol" in v
        }
    else:
        a_cache = {}
    return TargetStructuralProfile(
        target_id=target_id,
        canonical_sequence=canonical_sequence,
        record=rec,
        predicted_record=pred_rec,
        qc_report=qc,
        residue_envs=envs,
        interaction_graph=igraph,
        perturbation_engine=pert,
        impact_engine=imp,
        ensemble_summary=ens,
        amber_cache=a_cache,
    )
