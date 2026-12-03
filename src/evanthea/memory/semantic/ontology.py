"""Semantic evolutionary memory ontology, provenance hierarchy, and M0-M9 ablation presets."""

from __future__ import annotations

from typing import Any, Dict, Final, Literal

MemorySubsystem = Literal[
    "sequence",
    "mutation",
    "interaction",
    "lineage",
    "population",
    "landscape",
]

MemoryEvidenceStatus = Literal[
    "MEASURED",
    "PREDICTED",
    "INFERRED",
    "UNMEASURED",
]

EpistasisClass = Literal[
    "near_additive",
    "magnitude_positive",
    "magnitude_negative",
    "sign_epistasis",
    "reciprocal_sign_epistasis",
    "insufficient_evidence",
]

MemoryControlMode = Literal[
    "none",
    "random_retrieval",
    "shuffled_evidence",
]

DEFAULT_PROVENANCE_WEIGHTS: Final[Dict[MemoryEvidenceStatus, float]] = {
    "MEASURED": 1.00,
    "PREDICTED": 0.65,
    "INFERRED": 0.35,
    "UNMEASURED": 0.00,
}

ABLATION_PRESETS: Final[Dict[str, Dict[str, Any]]] = {
    "M0_no_memory": {
        "mode_label": "M0_no_memory",
        "enable_exact_cache": False,
        "enable_mutation_memory": False,
        "enable_interaction_memory": False,
        "enable_lineage_memory": False,
        "enable_population_memory": False,
        "enable_landscape_memory": False,
        "online_updates": False,
        "control_mode": "none",
    },
    "M1_exact_cache_only": {
        "mode_label": "M1_exact_cache_only",
        "enable_exact_cache": True,
        "enable_mutation_memory": False,
        "enable_interaction_memory": False,
        "enable_lineage_memory": False,
        "enable_population_memory": False,
        "enable_landscape_memory": False,
        "online_updates": True,
        "control_mode": "none",
    },
    "M2_full_semantic_memory": {
        "mode_label": "M2_full_semantic_memory",
        "enable_exact_cache": True,
        "enable_mutation_memory": True,
        "enable_interaction_memory": True,
        "enable_lineage_memory": True,
        "enable_population_memory": True,
        "enable_landscape_memory": True,
        "online_updates": True,
        "control_mode": "none",
    },
    "M3_randomized_retrieval": {
        "mode_label": "M3_randomized_retrieval",
        "enable_exact_cache": True,
        "enable_mutation_memory": True,
        "enable_interaction_memory": True,
        "enable_lineage_memory": True,
        "enable_population_memory": True,
        "enable_landscape_memory": True,
        "online_updates": True,
        "control_mode": "random_retrieval",
    },
    "M4_shuffled_evidence": {
        "mode_label": "M4_shuffled_evidence",
        "enable_exact_cache": True,
        "enable_mutation_memory": True,
        "enable_interaction_memory": True,
        "enable_lineage_memory": True,
        "enable_population_memory": True,
        "enable_landscape_memory": True,
        "online_updates": True,
        "control_mode": "shuffled_evidence",
    },
    "M5_no_mutation_memory": {
        "mode_label": "M5_no_mutation_memory",
        "enable_exact_cache": True,
        "enable_mutation_memory": False,
        "enable_interaction_memory": True,
        "enable_lineage_memory": True,
        "enable_population_memory": True,
        "enable_landscape_memory": True,
        "online_updates": True,
        "control_mode": "none",
    },
    "M6_no_interaction_memory": {
        "mode_label": "M6_no_interaction_memory",
        "enable_exact_cache": True,
        "enable_mutation_memory": True,
        "enable_interaction_memory": False,
        "enable_lineage_memory": True,
        "enable_population_memory": True,
        "enable_landscape_memory": True,
        "online_updates": True,
        "control_mode": "none",
    },
    "M7_no_lineage_memory": {
        "mode_label": "M7_no_lineage_memory",
        "enable_exact_cache": True,
        "enable_mutation_memory": True,
        "enable_interaction_memory": True,
        "enable_lineage_memory": False,
        "enable_population_memory": True,
        "enable_landscape_memory": True,
        "online_updates": True,
        "control_mode": "none",
    },
    "M8_no_population_landscape": {
        "mode_label": "M8_no_population_landscape",
        "enable_exact_cache": True,
        "enable_mutation_memory": True,
        "enable_interaction_memory": True,
        "enable_lineage_memory": True,
        "enable_population_memory": False,
        "enable_landscape_memory": False,
        "online_updates": True,
        "control_mode": "none",
    },
    "M9_static_semantic_memory": {
        "mode_label": "M9_static_semantic_memory",
        "enable_exact_cache": True,
        "enable_mutation_memory": True,
        "enable_interaction_memory": True,
        "enable_lineage_memory": True,
        "enable_population_memory": True,
        "enable_landscape_memory": True,
        "online_updates": False,
        "control_mode": "none",
    },
}
