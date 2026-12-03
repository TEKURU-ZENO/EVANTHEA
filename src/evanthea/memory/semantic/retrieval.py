"""Phase 12.6: Unified explainable semantic retrieval across all active memory subsystems."""

from __future__ import annotations

import time
from typing import Dict, List, Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.semantic.evidence_ranker import rank_evidence_items
from evanthea.memory.semantic.interaction_memory import InteractionEpistasisMemory
from evanthea.memory.semantic.landscape_memory import LandscapeMemory
from evanthea.memory.semantic.lineage_memory import LineageTrajectoryMemory
from evanthea.memory.semantic.mutation_memory import ContextualMutationMemory
from evanthea.memory.semantic.ontology import MemorySubsystem
from evanthea.memory.semantic.population_memory import PopulationMemory
from evanthea.memory.semantic.schemas import (
    MemoryRetrievalItem,
    MemoryRetrievalResult,
    SemanticMemoryConfig,
)


class SemanticRetrievalEngine:
    """Queries enabled subsystems and emits explainable, provenance-tracked retrieval packets."""

    def __init__(
        self,
        config: SemanticMemoryConfig,
        sequence_memory: EvolutionaryMemory,
        mutation_memory: ContextualMutationMemory,
        interaction_memory: InteractionEpistasisMemory,
        lineage_memory: LineageTrajectoryMemory,
        population_memory: PopulationMemory,
        landscape_memory: LandscapeMemory,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self.sequence_memory = sequence_memory
        self.mutation_memory = mutation_memory
        self.interaction_memory = interaction_memory
        self.lineage_memory = lineage_memory
        self.population_memory = population_memory
        self.landscape_memory = landscape_memory
        self.rng = rng if rng is not None else np.random.default_rng(config.seed)

        # Retrieval telemetry counters
        self.total_queries: int = 0
        self.queries_with_evidence: int = 0
        self.total_latency_ms: float = 0.0
        self.recent_results: List[MemoryRetrievalResult] = []

    def retrieve_candidate_guidance(
        self,
        mutations: Sequence[Mutation],
        parent_background: Sequence[Mutation] = (),
        sequence: str | None = None,
    ) -> MemoryRetrievalResult:
        """Retrieves cross-subsystem semantic evidence explaining candidate value and exploration status."""
        t0 = time.perf_counter()
        items: List[MemoryRetrievalItem] = []
        queried: List[MemorySubsystem] = []
        target_id = self.config.target_id

        # 1. Exact sequence memory check (no duplication; delegates to EvolutionaryMemory)
        if self.config.enable_exact_cache and sequence:
            queried.append("sequence")
            if self.sequence_memory.has_sequence(sequence):
                rec = self.sequence_memory.store.get_record(sequence)
                if rec is not None and rec.fitness_values:
                    items.append(
                        MemoryRetrievalItem(
                            evidence_id=rec.sequence_hash[:16],
                            subsystem="sequence",
                            summary=f"Exact cached sequence ({rec.mutation_string})",
                            score=float(next(iter(rec.fitness_values.values()))),
                            relevance=1.0,
                            provenance_status="PREDICTED",
                            payload={"variant_id": rec.variant_id, "fitness_values": dict(rec.fitness_values)},
                        )
                    )

        # 2. Contextual Mutation Memory
        if self.config.enable_mutation_memory and mutations:
            queried.append("mutation")
            for m in mutations:
                bg = [x for x in mutations if x.position_1based != m.position_1based] or list(parent_background)
                eff, conf, matched = self.mutation_memory.query_context(
                    target_id=target_id,
                    mutation=m,
                    parent_background=bg,
                    top_k=4,
                )
                for rec, rel in matched[:2]:
                    items.append(
                        MemoryRetrievalItem(
                            evidence_id=rec.provenance.evidence_id,
                            subsystem="mutation",
                            summary=(
                                f"{rec.mutation_key} (bg_n={len(rec.background_mutations)}, "
                                f"eff={rec.normalized_effect:+.3f}, status={rec.provenance.evidence_status})"
                            ),
                            score=float(eff if matched else rec.normalized_effect),
                            relevance=float(rel),
                            provenance_status=rec.provenance.evidence_status,
                            payload={
                                "mutation": rec.mutation_key,
                                "position": rec.position_1based,
                                "confidence": conf,
                                "evidence_count": rec.evidence_count,
                            },
                        )
                    )

        # 3. Interaction & Epistasis Memory
        if self.config.enable_interaction_memory and len(mutations) >= 2:
            queried.append("interaction")
            res, conf, recs = self.interaction_memory.query_combination(target_id=target_id, mutations=mutations)
            for rec in recs[:3]:
                items.append(
                    MemoryRetrievalItem(
                        evidence_id=rec.provenance.evidence_id,
                        subsystem="interaction",
                        summary=(
                            f"Epistasis({rec.combination_key})={rec.epistasis_class} "
                            f"residual={rec.epistasis_residual:+.3f}"
                        ),
                        score=float(res),
                        relevance=float(conf * rec.provenance.provenance_weight),
                        provenance_status=rec.provenance.evidence_status,
                        payload={
                            "combination_key": rec.combination_key,
                            "epistasis_class": rec.epistasis_class,
                            "expected_additive": rec.expected_additive_effect,
                            "observed_combined": rec.observed_combined_effect,
                        },
                    )
                )

        # 4. Lineage Trajectory Memory
        if self.config.enable_lineage_memory and mutations:
            queried.append("lineage")
            lin_sig, lin_conf, l_recs = self.lineage_memory.query_similar_trajectories(
                target_id=target_id,
                mutations=mutations,
                top_k=3,
            )
            for ev in l_recs:
                items.append(
                    MemoryRetrievalItem(
                        evidence_id=ev.provenance.evidence_id,
                        subsystem="lineage",
                        summary=f"Trajectory({ev.operator_applied}): {'+'.join(ev.added_mutations)} delta={ev.normalized_delta:+.3f}",
                        score=float(lin_sig),
                        relevance=float(lin_conf),
                        provenance_status=ev.provenance.evidence_status,
                        payload={
                            "operator": ev.operator_applied,
                            "outcome_label": ev.outcome_label,
                            "generation": ev.generation,
                        },
                    )
                )

        # 5. Population & Landscape Memory
        if self.config.enable_landscape_memory and mutations:
            queried.append("landscape")
            nov_score, regions = self.landscape_memory.query_novelty_priority(target_id=target_id, mutations=mutations)
            for reg in regions[:2]:
                items.append(
                    MemoryRetrievalItem(
                        evidence_id=reg.provenance.evidence_id,
                        subsystem="landscape",
                        summary=f"Region({reg.region_id}): visits={reg.sample_count}, novelty={nov_score:+.3f}",
                        score=float(nov_score),
                        relevance=0.45,
                        provenance_status=reg.provenance.evidence_status,
                        payload={"region_id": reg.region_id, "sample_count": reg.sample_count},
                    )
                )

        ranked = rank_evidence_items(
            items,
            top_k=self.config.top_k_retrieval,
            control_mode=self.config.control_mode,
            rng=self.rng,
        )

        # Shuffled/Random controls apply equally across shuffled candidates
        if self.config.control_mode == "random_retrieval" and not ranked:
            # Synthesize bounded neutral noise signal strictly under M3 control
            agg = float(self.rng.normal(0.0, 0.25))
            conf_out = 0.15
        elif ranked:
            rel_arr = np.array([it.relevance for it in ranked], dtype=np.float64)
            sc_arr = np.array([it.score for it in ranked], dtype=np.float64)
            denom = float(np.sum(rel_arr))
            agg = float(np.dot(rel_arr, sc_arr) / denom) if denom > 1e-12 else 0.0
            conf_out = float(min(1.0, float(np.mean(rel_arr))))
        else:
            agg = 0.0
            conf_out = 0.0

        prov_counts: Dict[str, int] = {}
        for it in ranked:
            prov_counts[it.provenance_status] = prov_counts.get(it.provenance_status, 0) + 1

        latency_ms = float((time.perf_counter() - t0) * 1000.0)
        self.total_queries += 1
        if ranked:
            self.queries_with_evidence += 1
        self.total_latency_ms += latency_ms

        mut_desc = ":".join(m.to_string() for m in mutations) if mutations else "WT"
        rationale = (
            f"Retrieved {len(ranked)} evidence records across {queried} "
            f"(control={self.config.control_mode}, signal={agg:+.3f})."
        )
        res_obj = MemoryRetrievalResult(
            query_description=mut_desc,
            target_id=target_id,
            subsystems_queried=queried,
            items=ranked,
            contributing_evidence_ids=[it.evidence_id for it in ranked],
            provenance_counts=prov_counts,
            aggregate_signal=agg,
            confidence=conf_out,
            latency_ms=latency_ms,
            rationale=rationale,
            control_mode_active=self.config.control_mode,
        )
        if len(self.recent_results) < 50:
            self.recent_results.append(res_obj)
        return res_obj
