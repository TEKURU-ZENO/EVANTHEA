"""Phase 15.7 Typed Structural Objective Interface for MOEI & RLAE (Explicit Missingness & Provenance)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.structure.integration.structural_context import TargetStructuralProfile
from evanthea.structure.schemas import StructuralEvidenceClass

StructuralMode = Literal[
    "none",
    "wt_context",
    "mutation_aware",
    "interaction_network",
    "ensemble_aware",
    "full_si",
]


@dataclass
class StructuralObjectiveBundle:
    """Evaluated structural scores & uncertainties; missing evidence remains None (never silently zeroed)."""

    structural_plausibility: Optional[float]
    local_packing_compatibility: Optional[float]
    interaction_preservation: Optional[float]
    ensemble_robustness: Optional[float]
    structural_uncertainty: float
    evidence_class: StructuralEvidenceClass
    missing_reason: Optional[str] = None


class StructuralObjectiveAdapter:
    """Computes typed structural objectives & RLAE telemetry from a TargetStructuralProfile."""

    def __init__(self, profile: Optional[TargetStructuralProfile], mode: StructuralMode = "full_si") -> None:
        self.profile = profile
        self.mode: StructuralMode = mode
        # Per-position single-env & ensemble persistence fast tables
        self._wt_amber_lookup: Dict[str, Dict[str, float]] = {}
        if profile is not None and profile.amber_cache:
            from pathlib import Path
            stem = Path(profile.record.provenance.file_path).stem if profile.record.provenance.file_path else ""
            for k, v in profile.amber_cache.items():
                if "amber_delta_e_kj_mol" not in v:
                    continue
                if "|" in k:
                    if stem and f"|{stem}:" in k:
                        self._wt_amber_lookup[k.split(":")[-1]] = v
                else:
                    self._wt_amber_lookup[k] = v

    def evaluate_mutations(self, mutations: Sequence[Mutation], variant_id: str = "VAR") -> StructuralObjectiveBundle:
        if self.mode == "none" or self.profile is None or not self.profile.is_usable:
            return StructuralObjectiveBundle(
                structural_plausibility=None,
                local_packing_compatibility=None,
                interaction_preservation=None,
                ensemble_robustness=None,
                structural_uncertainty=1.0,
                evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                missing_reason="Structural mode disabled or no qualified target structure.",
            )

        prof = self.profile
        if self.mode == "wt_context":
            # Pure WT burial/SS compatibility without interaction graph, AMBER, or ensemble terms
            if not mutations:
                return StructuralObjectiveBundle(1.0, 1.0, None, None, 0.15, StructuralEvidenceClass.COMPUTED_FEATURE)
            mapped = [prof.residue_envs[m.position_1based] for m in mutations if m.position_1based in prof.residue_envs and prof.residue_envs[m.position_1based].is_mapped]
            if not mapped:
                return StructuralObjectiveBundle(None, None, None, None, 1.0, StructuralEvidenceClass.UNAVAILABLE, "All mutated positions unmapped.")
            rsa_mean = float(np.mean([e.relative_sasa if e.relative_sasa is not None else 0.3 for e in mapped]))
            wt_score = float(np.clip(0.55 + 0.45 * rsa_mean, 0.0, 1.0))
            return StructuralObjectiveBundle(
                structural_plausibility=wt_score,
                local_packing_compatibility=wt_score,
                interaction_preservation=None,
                ensemble_robustness=None,
                structural_uncertainty=float(1.0 - len(mapped) / len(mutations) + 0.20),
                evidence_class=StructuralEvidenceClass.COMPUTED_FEATURE,
            )

        use_amber = self._wt_amber_lookup if self.mode == "full_si" else None
        imp = prof.impact_engine.evaluate(mutations, variant_id=variant_id, amber_cache_lookup=use_amber)
        if imp.evidence_class == StructuralEvidenceClass.UNAVAILABLE:
            return StructuralObjectiveBundle(
                structural_plausibility=None,
                local_packing_compatibility=None,
                interaction_preservation=None,
                ensemble_robustness=None,
                structural_uncertainty=1.0,
                evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                missing_reason="; ".join(imp.limitations),
            )

        inter_pres: Optional[float] = None
        if self.mode in {"interaction_network", "ensemble_aware", "full_si"}:
            p_rep = prof.perturbation_engine.evaluate_mutations(mutations)
            inter_pres = float(p_rep.network_preservation_score)

        ens_rob: Optional[float] = None
        if self.mode in {"ensemble_aware", "full_si"}:
            if not mutations:
                ens_rob = float(prof.ensemble_summary.contact_persistence_mean)
            else:
                pers_vals = [
                    prof.ensemble_summary.per_residue_contact_persistence[m.position_1based]
                    for m in mutations
                    if m.position_1based in prof.ensemble_summary.per_residue_contact_persistence
                ]
                rmsf_vals = [
                    prof.ensemble_summary.per_residue_rmsf[m.position_1based]
                    for m in mutations
                    if m.position_1based in prof.ensemble_summary.per_residue_rmsf
                ]
                if pers_vals:
                    mean_p = float(np.mean(pers_vals))
                    mean_r = float(np.mean(rmsf_vals)) if rmsf_vals else 0.5
                    # Rigid conserved core sites have higher structural sensitivity penalty under large strain
                    ens_rob = float(np.clip(mean_p * np.exp(-0.35 * imp.buried_volume_strain) * (1.0 / (1.0 + 0.20 * mean_r)), 0.0, 1.0))

        # Blend ensemble & interaction into overall structural plausibility cleanly when enabled
        components = [imp.structural_plausibility]
        if inter_pres is not None:
            components.append(inter_pres)
        if ens_rob is not None:
            components.append(ens_rob)
        composite_plaus = float(np.mean(components))

        return StructuralObjectiveBundle(
            structural_plausibility=composite_plaus,
            local_packing_compatibility=imp.packing_compatibility_score,
            interaction_preservation=inter_pres,
            ensemble_robustness=ens_rob,
            structural_uncertainty=imp.structural_uncertainty,
            evidence_class=imp.evidence_class,
        )
