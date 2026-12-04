"""Phase 13.0 Objective Compatibility Registry preventing silent fabrication of unavailable assays."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from evanthea.optimization.objectives.schemas import ObjectiveAvailability


class ObjectiveCompatibilityRegistry:
    """Declares which biological endpoints are genuinely available or unavailable per protein/track."""

    def __init__(self) -> None:
        self._entries: Dict[tuple[str, str, str], ObjectiveAvailability] = {}

    def register(self, item: ObjectiveAvailability) -> None:
        self._entries[(item.target_id, item.track, item.objective_name)] = item

    def check(
        self,
        target_id: str,
        track: Literal["blind_library_screening", "unconstrained_de_novo"],
        objective_name: str,
    ) -> Optional[ObjectiveAvailability]:
        return self._entries.get((target_id, track, objective_name))

    def list_for_target(
        self,
        target_id: str,
        track: Optional[Literal["blind_library_screening", "unconstrained_de_novo"]] = None,
    ) -> List[ObjectiveAvailability]:
        return [
            v
            for (t, tr, _), v in sorted(self._entries.items())
            if t == target_id and (track is None or tr == track)
        ]

    @classmethod
    def default_registry(cls) -> "ObjectiveCompatibilityRegistry":
        """Builds EVANTHEA's default cross-protein compatibility declarations (no silent imputation)."""
        reg = cls()
        dms_targets = [
            "GFP_AEQVI_Sarkisyan_2016",
            "SPG1_STRSG_Olson_2014",
            "YAP1_HUMAN_Araya_2012",
            "BLAT_ECOLX_Firnberg_2014",
        ]
        for tid in dms_targets:
            for tr in ("blind_library_screening", "unconstrained_de_novo"):
                track: Literal["blind_library_screening", "unconstrained_de_novo"] = tr  # type: ignore[assignment]
                reg.register(
                    ObjectiveAvailability(
                        target_id=tid,
                        track=track,
                        objective_name="predicted_function",
                        is_available=True,
                        evidence_status="PREDICTED",
                        reason="Surrogate fitted strictly on WT + single-mutant training split.",
                    )
                )
                reg.register(
                    ObjectiveAvailability(
                        target_id=tid,
                        track=track,
                        objective_name="esm2_plausibility",
                        is_available=True,
                        evidence_status="INFERRED",
                        reason="ESM-2 WT masked-marginal log-odds prior (or sequence context score).",
                    )
                )
                reg.register(
                    ObjectiveAvailability(
                        target_id=tid,
                        track=track,
                        objective_name="stability_solubility",
                        is_available=True,
                        evidence_status="INFERRED",
                        reason="Sequence biophysical Kyte-Doolittle + net-charge solubility/aggregation avoidance score.",
                    )
                )
                reg.register(
                    ObjectiveAvailability(
                        target_id=tid,
                        track=track,
                        objective_name="sequence_novelty",
                        is_available=True,
                        evidence_status="INFERRED",
                        reason="Distance to previously explored sequence neighborhood / archive.",
                    )
                )
                # Explicit declaration: DMS targets lack per-variant measured experimental ddG/dTm
                reg.register(
                    ObjectiveAvailability(
                        target_id=tid,
                        track=track,
                        objective_name="experimental_ddg",
                        is_available=False,
                        evidence_status="UNMEASURED",
                        reason="ProteinGym DMS datasets do not contain experimental ddG folding stability labels.",
                    )
                )
        return reg
