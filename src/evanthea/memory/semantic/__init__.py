"""Semantic Evolutionary Memory (Phase 12): typed schemas, provenance, six subsystems & retrieval."""

from evanthea.memory.semantic.interaction_memory import InteractionEpistasisMemory, classify_epistasis
from evanthea.memory.semantic.landscape_memory import LandscapeMemory
from evanthea.memory.semantic.lineage_memory import LineageTrajectoryMemory
from evanthea.memory.semantic.memory_orchestrator import SemanticMemoryOrchestrator
from evanthea.memory.semantic.mutation_memory import ContextualMutationMemory
from evanthea.memory.semantic.ontology import (
    ABLATION_PRESETS,
    DEFAULT_PROVENANCE_WEIGHTS,
    EpistasisClass,
    MemoryControlMode,
    MemoryEvidenceStatus,
    MemorySubsystem,
)
from evanthea.memory.semantic.population_memory import (
    PopulationMemory,
    compute_mean_hamming_diversity,
    compute_mutated_position_entropy,
)
from evanthea.memory.semantic.provenance import MemoryEvidenceProvenance, make_evidence_id
from evanthea.memory.semantic.retrieval import SemanticRetrievalEngine
from evanthea.memory.semantic.schemas import (
    InteractionEvidence,
    LandscapeRegion,
    LineageEvidence,
    MemoryRetrievalItem,
    MemoryRetrievalResult,
    MutationEvidence,
    PopulationSnapshot,
    SemanticMemoryConfig,
    SemanticMemoryRecord,
)

__all__ = [
    "ABLATION_PRESETS",
    "ContextualMutationMemory",
    "DEFAULT_PROVENANCE_WEIGHTS",
    "EpistasisClass",
    "InteractionEpistasisMemory",
    "InteractionEvidence",
    "LandscapeMemory",
    "LandscapeRegion",
    "LineageEvidence",
    "LineageTrajectoryMemory",
    "MemoryControlMode",
    "MemoryEvidenceProvenance",
    "MemoryEvidenceStatus",
    "MemoryRetrievalItem",
    "MemoryRetrievalResult",
    "MemorySubsystem",
    "MutationEvidence",
    "PopulationMemory",
    "PopulationSnapshot",
    "SemanticMemoryConfig",
    "SemanticMemoryOrchestrator",
    "SemanticMemoryRecord",
    "SemanticRetrievalEngine",
    "classify_epistasis",
    "compute_mean_hamming_diversity",
    "compute_mutated_position_entropy",
    "make_evidence_id",
]
