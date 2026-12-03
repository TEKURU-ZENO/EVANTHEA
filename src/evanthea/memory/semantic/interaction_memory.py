"""Phase 12.3: Epistatic Interaction Memory distinguishing additive expectations from real epistasis."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.memory.semantic.mutation_memory import ContextualMutationMemory
from evanthea.memory.semantic.ontology import EpistasisClass, MemoryEvidenceStatus
from evanthea.memory.semantic.provenance import MemoryEvidenceProvenance, make_evidence_id
from evanthea.memory.semantic.schemas import InteractionEvidence


def _canonical_combo_key(mutations: Sequence[Mutation]) -> Tuple[str, List[str]]:
    ordered = sorted(mutations, key=lambda m: (m.position_1based, m.mut_residue))
    strs = [m.to_string() for m in ordered]
    return ":".join(strs), strs


def classify_epistasis(
    component_effects: Sequence[float],
    expected_additive: float,
    observed_combined: float,
    threshold: float = 0.25,
) -> EpistasisClass:
    """Classifies interaction residual into sign/reciprocal-sign/magnitude/near-additive epistasis."""
    if not component_effects:
        return "insufficient_evidence"

    residual = observed_combined - expected_additive
    all_neg = all(e < -0.05 for e in component_effects)
    any_neg = any(e < -0.05 for e in component_effects)
    any_pos = any(e > 0.05 for e in component_effects)

    if all_neg and observed_combined > 0.05 and residual > threshold:
        return "reciprocal_sign_epistasis"
    if (any_neg and expected_additive < 0.0 and observed_combined > 0.05 and residual > threshold) or (
        any_pos and expected_additive > 0.0 and observed_combined < -0.05 and residual < -threshold
    ):
        return "sign_epistasis"
    if residual >= threshold:
        return "magnitude_positive"
    if residual <= -threshold:
        return "magnitude_negative"
    return "near_additive"


class InteractionEpistasisMemory:
    """Learns pairwise and higher-order epistatic residuals with explicit minimum-evidence guards."""

    def __init__(
        self,
        max_order: int = 3,
        epistasis_threshold: float = 0.25,
        min_supporting_singles_fraction: float = 1.0,
        min_observations_for_inference: int = 1,
    ) -> None:
        self.max_order = max_order
        self.epistasis_threshold = epistasis_threshold
        self.min_supporting_singles_fraction = min_supporting_singles_fraction
        self.min_observations_for_inference = min_observations_for_inference
        self._records: Dict[Tuple[str, str], InteractionEvidence] = {}
        self._by_target: Dict[str, List[InteractionEvidence]] = {}

    def __len__(self) -> int:
        return len(self._records)

    def all_records(self, target_id: Optional[str] = None) -> List[InteractionEvidence]:
        if target_id is None:
            return list(self._records.values())
        return list(self._by_target.get(target_id, []))

    def record_combination(
        self,
        target_id: str,
        mutations: Sequence[Mutation],
        observed_combined_effect: float,
        mutation_memory: ContextualMutationMemory,
        background_hash: str,
        evidence_status: MemoryEvidenceStatus,
        source_name: str,
        assay_property: str = "fitness",
        data_split_role: str = "search_time",
        uncertainty: float = 0.0,
        generation: int = 0,
    ) -> Optional[InteractionEvidence]:
        """Records a multi-mutant outcome and computes additive expectation vs. epistasis residual."""
        order = len(mutations)
        if order < 2 or order > self.max_order:
            return None

        combo_key, comp_strs = _canonical_combo_key(mutations)

        # Estimate additive expectation strictly from available single-mutant contextual observations
        comp_effects: List[float] = []
        found = 0
        for m in mutations:
            eff, conf, _ = mutation_memory.query_context(target_id, m, parent_background=(), top_k=4)
            if conf > 0.0:
                found += 1
                comp_effects.append(eff)

        req_fraction = found / float(order)
        has_support = req_fraction >= self.min_supporting_singles_fraction
        expected_add = float(sum(comp_effects)) if comp_effects else 0.0
        residual = float(observed_combined_effect - expected_add) if has_support else 0.0

        ep_class: EpistasisClass = (
            classify_epistasis(
                component_effects=comp_effects,
                expected_additive=expected_add,
                observed_combined=float(observed_combined_effect),
                threshold=self.epistasis_threshold,
            )
            if has_support
            else "insufficient_evidence"
        )

        # Guard: Do not claim high confidence for under-supported or single higher-order observations
        conf = float(req_fraction * (0.85 if order == 2 else 0.65) / (1.0 + 0.30 * uncertainty))
        if not has_support:
            conf = min(conf, 0.25)

        ev_id = make_evidence_id("epi", target_id, combo_key, evidence_status)
        prov = MemoryEvidenceProvenance(
            evidence_id=ev_id,
            evidence_status=evidence_status,
            source_name=source_name,
            target_id=target_id,
            assay_property=assay_property,
            sequence_background_hash=background_hash,
            data_split_role=data_split_role,
            measurement_uncertainty=float(uncertainty),
            generation=generation,
        )

        k = (target_id, combo_key)
        if k in self._records:
            prev = self._records[k]
            n_new = prev.evidence_count + 1
            merged_obs = (prev.observed_combined_effect * prev.evidence_count + float(observed_combined_effect)) / n_new
            merged_res = (merged_obs - expected_add) if has_support else prev.epistasis_residual
            merged_class = (
                classify_epistasis(comp_effects, expected_add, merged_obs, self.epistasis_threshold)
                if has_support
                else prev.epistasis_class
            )
            merged_conf = min(1.0, max(prev.confidence, conf) + 0.05)
            upd = prev.model_copy(
                update={
                    "observed_combined_effect": float(merged_obs),
                    "expected_additive_effect": float(expected_add) if has_support else prev.expected_additive_effect,
                    "epistasis_residual": float(merged_res),
                    "epistasis_class": merged_class,
                    "supporting_singles_found": max(prev.supporting_singles_found, found),
                    "confidence": float(merged_conf),
                    "evidence_count": n_new,
                    "provenance": prev.provenance if prev.provenance.provenance_weight > prov.provenance_weight else prov,
                }
            )
            self._records[k] = upd
            self._sync_target_list(target_id, upd)
            return upd

        rec = InteractionEvidence(
            combination_key=combo_key,
            order=order,
            component_mutations=comp_strs,
            background_hash=background_hash,
            expected_additive_effect=expected_add,
            observed_combined_effect=float(observed_combined_effect),
            epistasis_residual=residual,
            epistasis_class=ep_class,
            supporting_singles_found=found,
            confidence=conf,
            evidence_count=1,
            provenance=prov,
        )
        self._records[k] = rec
        self._by_target.setdefault(target_id, []).append(rec)
        return rec

    def _sync_target_list(self, target_id: str, updated: InteractionEvidence) -> None:
        lst = self._by_target.get(target_id, [])
        for i, item in enumerate(lst):
            if item.combination_key == updated.combination_key:
                lst[i] = updated
                return

    def query_combination(
        self,
        target_id: str,
        mutations: Sequence[Mutation],
    ) -> Tuple[float, float, List[InteractionEvidence]]:
        """Queries exact or sub-pair epistatic evidence for a proposed mutation combination.

        Returns:
            (expected_epistatic_residual, confidence, matching_records)
        """
        if len(mutations) < 2:
            return 0.0, 0.0, []

        combo_key, comp_strs = _canonical_combo_key(mutations)
        exact = self._records.get((target_id, combo_key))
        matches: List[InteractionEvidence] = []
        weights: List[float] = []
        vals: List[float] = []

        if exact is not None and exact.epistasis_class != "insufficient_evidence":
            if exact.evidence_count >= self.min_observations_for_inference:
                w = float(exact.confidence * exact.provenance.provenance_weight)
                matches.append(exact)
                weights.append(w)
                vals.append(exact.epistasis_residual)

        # Also check pairwise subsets for order > 2 (additive epistasis decomposition over supported pairs)
        comp_set = set(comp_strs)
        if not matches and len(mutations) >= 2:
            for rec in self._by_target.get(target_id, []):
                if rec.epistasis_class == "insufficient_evidence":
                    continue
                if rec.evidence_count < self.min_observations_for_inference:
                    continue
                rec_set = set(rec.component_mutations)
                if rec_set.issubset(comp_set):
                    w = float(0.80 * rec.confidence * rec.provenance.provenance_weight)
                    matches.append(rec)
                    weights.append(w)
                    vals.append(rec.epistasis_residual)

        if not matches:
            return 0.0, 0.0, []

        denom = sum(weights)
        if denom <= 1e-12:
            return 0.0, 0.0, matches
        est_residual = sum(w * v for w, v in zip(weights, vals)) / denom
        conf = min(1.0, max(weights))
        return float(est_residual), float(conf), matches
