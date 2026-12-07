"""Phase 15.8 Candidate Structural Dossier Builder (Phase 15 -> 17 Bridge)."""

from __future__ import annotations

from typing import Optional, Sequence

from evanthea.data.schemas import Mutation
from evanthea.structure.integration.structural_context import TargetStructuralProfile
from evanthea.structure.integration.structural_objectives import StructuralObjectiveAdapter
from evanthea.structure.schemas import StructuralVariantDossier


def build_variant_structural_dossier(
    profile: TargetStructuralProfile,
    mutations: Sequence[Mutation],
    variant_id: str = "CANDIDATE",
    adapter: Optional[StructuralObjectiveAdapter] = None,
) -> StructuralVariantDossier:
    """Produces a complete provenance-annotated Phase 15 structural dossier for a candidate variant."""
    adp = adapter or StructuralObjectiveAdapter(profile, mode="full_si")
    imp = profile.impact_engine.evaluate(mutations, variant_id=variant_id, amber_cache_lookup=adp._wt_amber_lookup)
    pert = profile.perturbation_engine.evaluate_mutations(mutations)
    obj_b = adp.evaluate_mutations(mutations, variant_id=variant_id)
    ens_rob = obj_b.ensemble_robustness if obj_b.ensemble_robustness is not None else 0.0

    lims = list(dict.fromkeys(list(profile.record.provenance.limitations) + list(profile.qc_report.warnings) + list(imp.limitations)))
    return StructuralVariantDossier(
        variant_id=variant_id,
        target_id=profile.target_id,
        mutations=[m.to_string() for m in mutations],
        provenance=profile.record.provenance,
        qc_report=profile.qc_report,
        mutation_impact=imp,
        interaction_perturbation=pert,
        ensemble_robustness=float(ens_rob),
        structural_objectives={
            "structural_plausibility": obj_b.structural_plausibility,
            "local_packing_compatibility": obj_b.local_packing_compatibility,
            "interaction_preservation": obj_b.interaction_preservation,
            "ensemble_robustness": obj_b.ensemble_robustness,
        },
        structural_uncertainty=float(obj_b.structural_uncertainty),
        limitations=lims,
    )
