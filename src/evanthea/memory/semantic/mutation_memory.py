"""Phase 12.2: Contextual Mutation Memory (background-, target-, and provenance-aware)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.memory.semantic.ontology import MemoryEvidenceStatus
from evanthea.memory.semantic.provenance import MemoryEvidenceProvenance, make_evidence_id
from evanthea.memory.semantic.schemas import MutationEvidence
from evanthea.predictors.features import compute_biophysical_deltas


def _jaccard_sets(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = len(sa | sb)
    return float(len(sa & sb) / union) if union else 0.0


class ContextualMutationMemory:
    """Stores and retrieves context-dependent mutation effects without flattening into a global lookup."""

    def __init__(self, uncertainty_discount_alpha: float = 0.30) -> None:
        self.uncertainty_discount_alpha = uncertainty_discount_alpha
        # Keyed by (target_id, background_hash, mutation_key) -> MutationEvidence
        self._records: Dict[Tuple[str, str, str], MutationEvidence] = {}
        # Secondary index by (target_id, position_1based, mut_residue) for fast context matching
        self._by_target_sub: Dict[Tuple[str, int, str], List[MutationEvidence]] = {}
        # Secondary index by (target_id, position_1based)
        self._by_target_pos: Dict[Tuple[str, int], List[MutationEvidence]] = {}

    def __len__(self) -> int:
        return len(self._records)

    def all_records(self, target_id: Optional[str] = None) -> List[MutationEvidence]:
        if target_id is None:
            return list(self._records.values())
        return [r for r in self._records.values() if r.provenance.target_id == target_id]

    def record_observation(
        self,
        target_id: str,
        mutation: Mutation,
        raw_delta: float,
        normalized_effect: float,
        background_mutations: Sequence[Mutation],
        background_hash: str,
        evidence_status: MemoryEvidenceStatus,
        source_name: str,
        assay_property: str = "fitness",
        data_split_role: str = "search_time",
        uncertainty: float = 0.0,
        generation: int = 0,
    ) -> MutationEvidence:
        """Records or updates a context-conditioned substitution observation."""
        m_key = mutation.to_string()
        bg_strs = sorted(m.to_string() for m in background_mutations if m.position_1based != mutation.position_1based)
        # Canonical background context key combining target, ordered background mutations, and substitution
        bg_sig = background_hash
        k = (target_id, bg_sig, m_key)

        d_chg, d_hyd, d_vol = compute_biophysical_deltas([mutation])
        biophys = {"delta_charge": float(d_chg), "delta_hydrophobicity": float(d_hyd), "delta_volume": float(d_vol)}
        ev_id = make_evidence_id("mut", target_id, bg_sig, m_key, evidence_status)

        prov = MemoryEvidenceProvenance(
            evidence_id=ev_id,
            evidence_status=evidence_status,
            source_name=source_name,
            target_id=target_id,
            assay_property=assay_property,
            sequence_background_hash=bg_sig,
            data_split_role=data_split_role,
            measurement_uncertainty=float(uncertainty),
            generation=generation,
        )

        if k in self._records:
            existing = self._records[k]
            n_prev = existing.evidence_count
            n_new = n_prev + 1
            # Preserve MEASURED status if previously measured and incoming is weaker
            merged_prov = existing.provenance if (
                existing.provenance.provenance_weight > prov.provenance_weight
            ) else prov
            updated = existing.model_copy(
                update={
                    "raw_delta": (existing.raw_delta * n_prev + float(raw_delta)) / n_new,
                    "normalized_effect": (existing.normalized_effect * n_prev + float(normalized_effect)) / n_new,
                    "uncertainty": (existing.uncertainty * n_prev + float(uncertainty)) / n_new,
                    "evidence_count": n_new,
                    "provenance": merged_prov,
                }
            )
            self._records[k] = updated
            self._rebuild_bucket_entry(updated)
            return updated

        rec = MutationEvidence(
            mutation_key=m_key,
            position_1based=mutation.position_1based,
            ref_residue=mutation.ref_residue,
            mut_residue=mutation.mut_residue,
            background_hash=bg_sig,
            background_mutations=bg_strs,
            raw_delta=float(raw_delta),
            normalized_effect=float(normalized_effect),
            uncertainty=float(max(uncertainty, 0.0)),
            biophysical_deltas=biophys,
            evidence_count=1,
            provenance=prov,
        )
        self._records[k] = rec
        self._by_target_sub.setdefault((target_id, rec.position_1based, rec.mut_residue), []).append(rec)
        self._by_target_pos.setdefault((target_id, rec.position_1based), []).append(rec)
        return rec

    def _rebuild_bucket_entry(self, updated: MutationEvidence) -> None:
        sub_k = (updated.provenance.target_id, updated.position_1based, updated.mut_residue)
        pos_k = (updated.provenance.target_id, updated.position_1based)
        for lst in (self._by_target_sub.get(sub_k, []), self._by_target_pos.get(pos_k, [])):
            for i, item in enumerate(lst):
                if item.background_hash == updated.background_hash and item.mutation_key == updated.mutation_key:
                    lst[i] = updated
                    break

    def query_context(
        self,
        target_id: str,
        mutation: Mutation,
        parent_background: Sequence[Mutation] = (),
        top_k: int = 8,
    ) -> Tuple[float, float, List[Tuple[MutationEvidence, float]]]:
        """Retrieves background-similarity-weighted substitution evidence.

        Returns:
            (weighted_effect, confidence_0_to_1, [(MutationEvidence, combined_weight), ...])
        """
        parent_bg_strs = [m.to_string() for m in parent_background if m.position_1based != mutation.position_1based]
        exact_sub = self._by_target_sub.get((target_id, mutation.position_1based, mutation.mut_residue), [])
        pos_cands = self._by_target_pos.get((target_id, mutation.position_1based), [])

        scored: List[Tuple[MutationEvidence, float]] = []
        seen_ids: set[str] = set()

        for rec in exact_sub:
            bg_sim = _jaccard_sets(parent_bg_strs, rec.background_mutations)
            # WT/exact background similarity retains baseline relevance (0.40) for transferring single priors
            context_w = 0.40 + 0.60 * bg_sim
            prov_w = rec.provenance.provenance_weight
            unc_w = 1.0 / (1.0 + self.uncertainty_discount_alpha * rec.uncertainty)
            cnt_w = min(1.0, 0.65 + 0.15 * rec.evidence_count)
            w = float(context_w * prov_w * unc_w * cnt_w)
            if w > 0.0:
                scored.append((rec, w))
                seen_ids.add(rec.provenance.evidence_id)

        # Fallback: same position, different amino acid scaled by residue property match
        if not scored and pos_cands:
            for rec in pos_cands:
                if rec.provenance.evidence_id in seen_ids:
                    continue
                bg_sim = _jaccard_sets(parent_bg_strs, rec.background_mutations)
                context_w = 0.20 + 0.30 * bg_sim
                w = float(0.45 * context_w * rec.provenance.provenance_weight)
                if w > 0.0:
                    scored.append((rec, w))

        if not scored:
            return 0.0, 0.0, []

        scored.sort(key=lambda pair: pair[1], reverse=True)
        top = scored[:top_k]
        denom = sum(w for _, w in top)
        if denom <= 1e-12:
            return 0.0, 0.0, top

        mean_eff = sum(w * rec.normalized_effect for rec, w in top) / denom
        max_w = top[0][1]
        conf = min(1.0, max_w * (1.0 - math.exp(-0.6 * len(top))))
        return float(mean_eff), float(conf), top

    def get_top_hotspot_positions(self, target_id: str, top_k: int = 10) -> List[int]:
        """Returns 1-based positions ranked by empirical peak & mean normalized substitution effects."""
        scored: List[Tuple[float, int, int]] = []
        for (t_id, pos), recs in self._by_target_pos.items():
            if t_id != target_id or not recs:
                continue
            effs = [r.normalized_effect for r in recs]
            peak = 0.85 * max(effs) + 0.15 * (sum(effs) / len(effs))
            scored.append((peak, len(recs), pos))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [pos for _, _, pos in scored[:top_k]]

    def shuffle_biological_labels(self, target_id: str, rng: np.random.Generator) -> None:
        """Permutes raw_delta & normalized_effect across stored target records (M4 biological-context control)."""
        keys = [k for k in self._records.keys() if k[0] == target_id]
        if len(keys) < 2:
            return
        vals = [(self._records[k].raw_delta, self._records[k].normalized_effect) for k in keys]
        perm = rng.permutation(len(keys))
        for k, idx in zip(keys, perm):
            rd, ne = vals[int(idx)]
            upd = self._records[k].model_copy(update={"raw_delta": rd, "normalized_effect": ne})
            self._records[k] = upd
            self._rebuild_bucket_entry(upd)
