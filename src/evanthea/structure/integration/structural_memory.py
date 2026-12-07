"""Phase 15.7 Structural Memory Bridge Extending SemanticMemoryOrchestrator (Zero Assay Leakage)."""

from __future__ import annotations

from typing import Dict, Literal, Optional, Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.structure.integration.structural_context import TargetStructuralProfile
from evanthea.structure.integration.structural_objectives import StructuralObjectiveBundle
from evanthea.structure.schemas import StructuralEvidenceClass

StructuralMemoryMode = Literal["enabled", "disabled", "randomized"]


class StructuralMemoryBridge:
    """Stores residue environments, interaction disruptions, and structural compatibility patterns cleanly."""

    def __init__(
        self,
        profile: Optional[TargetStructuralProfile],
        mode: StructuralMemoryMode = "enabled",
        seed: int = 42,
    ) -> None:
        self.profile = profile
        self.mode: StructuralMemoryMode = mode
        self.rng = np.random.default_rng(seed + 7711)
        # Keyed by mutation string ("A42V") -> learned structural compatibility EMA & provenance
        self._mut_struct_scores: Dict[str, float] = {}
        self._mut_struct_provenance: Dict[str, StructuralEvidenceClass] = {}
        self._pos_disruption_counts: Dict[int, int] = {}

    def observe(self, mutations: Sequence[Mutation], bundle: StructuralObjectiveBundle) -> None:
        if self.mode == "disabled" or bundle.structural_plausibility is None:
            return
        score = float(bundle.structural_plausibility)
        if bundle.interaction_preservation is not None:
            score = 0.60 * score + 0.40 * float(bundle.interaction_preservation)
        for m in mutations:
            mk = m.to_string()
            prev = self._mut_struct_scores.get(mk)
            self._mut_struct_scores[mk] = score if prev is None else 0.70 * prev + 0.30 * score
            self._mut_struct_provenance[mk] = bundle.evidence_class
            if score < 0.55:
                self._pos_disruption_counts[m.position_1based] = self._pos_disruption_counts.get(m.position_1based, 0) + 1

    def score_candidate_prior(self, mutations: Sequence[Mutation]) -> float:
        """Returns zero-leakage structural memory guidance bonus in [-0.5, 0.5] (0.0 when disabled)."""
        if self.mode == "disabled" or not mutations:
            return 0.0
        if self.mode == "randomized":
            return float(self.rng.normal(0.0, 0.25))

        vals = []
        for m in mutations:
            mk = m.to_string()
            if mk in self._mut_struct_scores:
                vals.append(self._mut_struct_scores[mk] - 0.5)
            elif self.profile is not None and m.position_1based in self.profile.residue_envs:
                env = self.profile.residue_envs[m.position_1based]
                if env.is_mapped and env.relative_sasa is not None:
                    # Prefer surface-accessible tolerant positions when core strain is unknown
                    dis_pen = 0.05 * self._pos_disruption_counts.get(m.position_1based, 0)
                    vals.append(0.35 * (env.relative_sasa - 0.25) - dis_pen)
        return float(np.clip(np.mean(vals), -0.5, 0.5)) if vals else 0.0

    def extract_rl_telemetry(self) -> Dict[str, float]:
        """Exposes summary structural memory telemetry to Phase 14 RLAE controllers."""
        if self.profile is None or not self.profile.is_usable or self.mode == "disabled":
            return {"struct_coverage": 0.0, "struct_mem_density": 0.0, "struct_disruption_rate": 0.0}
        n_mem = len(self._mut_struct_scores)
        dis_rate = float(sum(1 for v in self._mut_struct_scores.values() if v < 0.55) / max(n_mem, 1)) if n_mem else 0.0
        return {
            "struct_coverage": float(self.profile.qc_report.coverage_fraction),
            "struct_mem_density": float(min(1.0, n_mem / 100.0)),
            "struct_disruption_rate": dis_rate,
        }
