"""Evolutionary Memory module for EVANTHEA.

Provides persistent caching of evaluated protein variants in SQLite,
dense vector similarity indexing for novelty/diversity analysis,
and memory-aware evolutionary search algorithms that eliminate redundant forward passes.
"""

from evanthea.memory.schema import (
    MemoryRecord,
    RedundancyStats,
    SimilaritySearchResult,
)
from evanthea.memory.vector_index import (
    ExactNumpyVectorIndex,
    FaissVectorIndex,
    VectorIndex,
)
from evanthea.memory.storage import PersistentMemoryStore
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.strategies import (
    ArchiveElitismInjector,
    EvaluationBypasser,
)
from evanthea.memory.algorithms import (
    MemoryAwareGA,
    MemoryAwareNSGA2,
)
from evanthea.memory.semantic import (
    ABLATION_PRESETS,
    ContextualMutationMemory,
    InteractionEpistasisMemory,
    LandscapeMemory,
    LineageTrajectoryMemory,
    PopulationMemory,
    SemanticMemoryConfig,
    SemanticMemoryOrchestrator,
    SemanticRetrievalEngine,
)

__all__ = [
    "ABLATION_PRESETS",
    "ArchiveElitismInjector",
    "ContextualMutationMemory",
    "EvaluationBypasser",
    "EvolutionaryMemory",
    "ExactNumpyVectorIndex",
    "FaissVectorIndex",
    "InteractionEpistasisMemory",
    "LandscapeMemory",
    "LineageTrajectoryMemory",
    "MemoryAwareGA",
    "MemoryAwareNSGA2",
    "MemoryRecord",
    "PersistentMemoryStore",
    "PopulationMemory",
    "RedundancyStats",
    "SemanticMemoryConfig",
    "SemanticMemoryOrchestrator",
    "SemanticRetrievalEngine",
    "SimilaritySearchResult",
    "VectorIndex",
]
