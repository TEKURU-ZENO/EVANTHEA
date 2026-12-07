"""Phase 13.1 Typed Multi-Objective Evaluator extending existing MultiObjectiveEvaluator + EvolutionaryMemory."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.evolution.individual import Individual
from evanthea.evolution.objectives import Objective, ObjectiveDirection
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.semantic.landscape_memory import LandscapeMemory
from evanthea.mutation.constraints import compute_charge_delta
from evanthea.optimization.objectives.normalization import DirectionAwareNormalizer
from evanthea.optimization.objectives.registry import ObjectiveCompatibilityRegistry
from evanthea.optimization.objectives.schemas import (
    EvaluatedObjectiveValue,
    ObjectiveProvenance,
    ObjectiveSpec,
    ObjectiveVectorResult,
)
from evanthea.predictors.closed_loop_plm import LandscapeSurrogate
from evanthea.protein.sequence import compute_hamming_distance

# Kyte-Doolittle hydrophobicity scale for solubility / aggregation patching checks
KYTE_DOOLITTLE: Dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


def compute_stability_solubility_score(sequence: str, wt_sequence: str, mutations: Sequence[Mutation]) -> float:
    """Biophysical solubility / aggregation-avoidance & charge balance score (higher is more benign)."""
    if not sequence:
        return -5.0
    # Peak 5-mer mean hydrophobicity normalized to [-1, 1] scale; lower peak hydrophobicity = safer
    w = min(5, len(sequence))
    kd = [KYTE_DOOLITTLE.get(aa, 0.0) for aa in sequence]
    win_sums = [sum(kd[i : i + w]) / w for i in range(0, max(1, len(kd) - w + 1))]
    wt_kd = [KYTE_DOOLITTLE.get(aa, 0.0) for aa in wt_sequence]
    wt_wins = [sum(wt_kd[i : i + w]) / w for i in range(0, max(1, len(wt_kd) - w + 1))]
    max_patch_delta = max(0.0, max(win_sums) - max(wt_wins))
    mean_kd_delta = abs((sum(kd) / len(kd)) - (sum(wt_kd) / max(len(wt_kd), 1)))
    chg_delta = abs(compute_charge_delta(list(mutations)))
    score = -(0.55 * max_patch_delta + 1.2 * mean_kd_delta + 0.18 * chg_delta)
    return float(score)


class TypedMultiObjectiveEvaluator:
    """Computes typed, provenance-stamped objective vectors while reusing EvolutionaryMemory exact caching."""

    def __init__(
        self,
        specs: Sequence[ObjectiveSpec],
        evaluators: Dict[str, Callable[[Individual], Tuple[float, Optional[float]]]],
        target_id: str,
        memory: Optional[EvolutionaryMemory] = None,
        normalizer: Optional[DirectionAwareNormalizer] = None,
        compatibility_registry: Optional[ObjectiveCompatibilityRegistry] = None,
    ) -> None:
        self.specs = list(specs)
        self.evaluators = dict(evaluators)
        self.target_id = target_id
        self.memory = memory
        self.normalizer = normalizer or DirectionAwareNormalizer(self.specs)
        self.compatibility_registry = compatibility_registry or ObjectiveCompatibilityRegistry.default_registry()
        self.cache_hits: int = 0
        self.unique_evaluations: int = 0
        self._local_cache: Dict[str, ObjectiveVectorResult] = {}

        for sp in self.specs:
            if sp.name not in self.evaluators:
                raise ValueError(f"Missing evaluator callable for objective '{sp.name}'.")

    def as_evolution_objectives(self) -> List[Objective]:
        return [
            Objective(name=s.name, direction=s.direction, weight=s.weight, description=s.description)
            for s in self.specs
        ]

    def evaluate_individual(self, ind: Individual, track: str = "blind_library_screening") -> ObjectiveVectorResult:
        """Evaluates all declared objectives for an Individual with provenance and exact caching."""
        sh = ind.sequence_hash
        if sh in self._local_cache:
            self.cache_hits += 1
            cached = self._local_cache[sh]
            self._apply_to_individual(ind, cached)
            return cached

        if self.memory is not None:
            rec = self.memory.lookup_exact(sh)
            if rec is not None and rec.objectives_vector and len(rec.objectives_vector) == len(self.specs):
                # Rehydrate cleanly preserving PREDICTED status
                self.cache_hits += 1
                vals: Dict[str, EvaluatedObjectiveValue] = {}
                for i, sp in enumerate(self.specs):
                    raw_v = rec.fitness_values.get(sp.name)
                    norm_v = rec.objectives_vector[i]
                    vals[sp.name] = EvaluatedObjectiveValue(
                        name=sp.name,
                        raw_value=raw_v,
                        normalized_value=norm_v,
                        is_missing=(raw_v is None or math.isnan(float(raw_v))),
                        provenance=ObjectiveProvenance(
                            objective_name=sp.name,
                            evidence_status=sp.evidence_status,
                            source_name=f"{sp.source_name}_cached",
                            target_id=self.target_id,
                            units=sp.units,
                        ),
                    )
                res = ObjectiveVectorResult(
                    variant_id=ind.id,
                    sequence_hash=sh,
                    values=vals,
                    ordered_names=[s.name for s in self.specs],
                    normalized_vector=list(rec.objectives_vector),
                    missing_objectives=[k for k, v in vals.items() if v.is_missing],
                    provenance_summary={sp.evidence_status: 1 for sp in self.specs},
                )
                self._apply_to_individual(ind, res)
                self._local_cache[sh] = res
                return res

        self.unique_evaluations += 1
        vals = {}
        norm_vec: List[float] = []
        missing: List[str] = []
        prov_counts: Dict[str, int] = {}

        for sp in self.specs:
            raw_v, unc = self.evaluators[sp.name](ind)
            norm_v, is_miss = self.normalizer.normalize(sp.name, raw_v)
            status = "UNMEASURED" if is_miss else sp.evidence_status
            prov_counts[status] = prov_counts.get(status, 0) + 1
            if is_miss:
                missing.append(sp.name)
            vals[sp.name] = EvaluatedObjectiveValue(
                name=sp.name,
                raw_value=None if is_miss else float(raw_v),
                normalized_value=norm_v,
                is_missing=is_miss,
                uncertainty=unc,
                provenance=ObjectiveProvenance(
                    objective_name=sp.name,
                    evidence_status=status,
                    source_name=sp.source_name,
                    target_id=self.target_id,
                    units=sp.units,
                    uncertainty=unc,
                    data_split_role="search_time",
                ),
            )
            # Store NaN explicitly in normalized vector when missing so dominance handles it honestly
            norm_vec.append(float("nan") if norm_v is None else float(norm_v))

        res = ObjectiveVectorResult(
            variant_id=ind.id,
            sequence_hash=sh,
            values=vals,
            ordered_names=[s.name for s in self.specs],
            normalized_vector=norm_vec,
            missing_objectives=missing,
            provenance_summary=prov_counts,
        )
        self._local_cache[sh] = res
        self._apply_to_individual(ind, res)
        if self.memory is not None:
            self.memory.register_candidate(ind)
        return res

    @staticmethod
    def _apply_to_individual(ind: Individual, res: ObjectiveVectorResult) -> None:
        raw_map: Dict[str, float] = {}
        for k, v in res.values.items():
            raw_map[k] = float("nan") if v.raw_value is None else float(v.raw_value)
            if v.uncertainty is not None:
                raw_map[f"{k}_uncertainty"] = float(v.uncertainty)
        ind.fitness_values = raw_map
        ind.objectives_vector = list(res.normalized_vector)
        ind.is_evaluated = True
        ind.metadata["objective_provenance"] = {k: v.provenance.evidence_status for k, v in res.values.items()}
        ind.metadata["missing_objectives"] = list(res.missing_objectives)

    def evaluate_population(self, individuals: Sequence[Individual]) -> List[ObjectiveVectorResult]:
        return [self.evaluate_individual(ind) for ind in individuals]

    @classmethod
    def for_protein_surrogate(
        cls,
        target_id: str,
        wt_sequence: str,
        surrogate: LandscapeSurrogate,
        train_scores: Sequence[float],
        wt_logprob_table: Optional[Dict[int, Dict[str, float]]] = None,
        landscape_memory: Optional[LandscapeMemory] = None,
        memory: Optional[EvolutionaryMemory] = None,
        include_novelty: bool = True,
        structural_adapter: Optional[Any] = None,
    ) -> "TypedMultiObjectiveEvaluator":
        """Builds EVANTHEA's competing 3- or 4-objective evaluator strictly on train/prior signals."""
        specs: List[ObjectiveSpec] = [
            ObjectiveSpec(
                name="predicted_function",
                direction=ObjectiveDirection.MAXIMIZE,
                weight=0.45,
                units="assay_score",
                evidence_status="PREDICTED",
                source_name="closed_loop_surrogate",
                description="Surrogate predicted assay function (never held-out label).",
            ),
            ObjectiveSpec(
                name="esm2_plausibility",
                direction=ObjectiveDirection.MAXIMIZE,
                weight=0.25,
                units="log_odds",
                evidence_status="INFERRED",
                source_name="esm2_wt_marginal_prior",
                ref_low=-6.0,
                ref_high=1.5,
                description="Evolutionary sequence plausibility via ESM-2 WT masked-marginal or BLOSUM prior.",
            ),
            ObjectiveSpec(
                name="stability_solubility",
                direction=ObjectiveDirection.MAXIMIZE,
                weight=0.20,
                units="biophys_index",
                evidence_status="INFERRED",
                source_name="kyte_doolittle_charge_balance",
                ref_low=-2.5,
                ref_high=0.2,
                description="Aggregation-avoidance & electrostatic charge preservation.",
            ),
        ]
        if include_novelty:
            specs.append(
                ObjectiveSpec(
                    name="sequence_novelty",
                    direction=ObjectiveDirection.MAXIMIZE,
                    weight=0.10,
                    units="distance",
                    evidence_status="INFERRED",
                    source_name="sequence_landscape_novelty",
                    ref_low=0.0,
                    ref_high=4.0,
                    description="Mutational novelty / underexplored landscape bonus.",
                )
            )

        norm = DirectionAwareNormalizer(specs)
        norm.update_bounds_from_training("predicted_function", train_scores)

        def _eval_func(ind: Individual) -> Tuple[float, Optional[float]]:
            m, s = surrogate.predict_with_uncertainty(ind.mutations, sequence=ind.sequence)
            return float(m), float(s)

        def _eval_plaus(ind: Individual) -> Tuple[float, Optional[float]]:
            if wt_logprob_table and ind.mutations:
                tot = 0.0
                for m in ind.mutations:
                    pos_d = wt_logprob_table.get(m.position_1based)
                    if pos_d and m.mut_residue in pos_d and m.ref_residue in pos_d:
                        tot += float(pos_d[m.mut_residue] - pos_d[m.ref_residue])
                    else:
                        tot += float(surrogate.compute_plm_naturalness([m]))
                return float(tot), None
            return float(surrogate.compute_plm_naturalness(ind.mutations, sequence=ind.sequence)), None

        def _eval_stab(ind: Individual) -> Tuple[float, Optional[float]]:
            return compute_stability_solubility_score(ind.sequence, wt_sequence, ind.mutations), None

        def _eval_nov(ind: Individual) -> Tuple[float, Optional[float]]:
            dist = float(compute_hamming_distance(ind.sequence, wt_sequence))
            if landscape_memory is not None:
                l_nov, _ = landscape_memory.query_novelty_priority(target_id, ind.mutations)
                return float(dist + 2.0 * max(0.0, l_nov)), None
            return dist, None

        evaluators: Dict[str, Callable[[Individual], Tuple[float, Optional[float]]]] = {
            "predicted_function": _eval_func,
            "esm2_plausibility": _eval_plaus,
            "stability_solubility": _eval_stab,
        }
        if include_novelty:
            evaluators["sequence_novelty"] = _eval_nov

        if structural_adapter is not None and getattr(structural_adapter, "mode", "none") != "none":
            specs.append(
                ObjectiveSpec(
                    name="structural_plausibility",
                    direction=ObjectiveDirection.MAXIMIZE,
                    weight=0.18,
                    units="structural_index",
                    evidence_status="INFERRED",
                    source_name=f"phase15_si_{structural_adapter.mode}",
                    ref_low=0.0,
                    ref_high=1.0,
                    description="Phase 15 structural plausibility (WT-context, interaction graph, ensemble, or OpenMM AMBER14).",
                )
            )

            def _eval_struct(ind: Individual) -> Tuple[float, Optional[float]]:
                sb = structural_adapter.evaluate_mutations(ind.mutations, variant_id=ind.id)
                ind.metadata["structural"] = {
                    "structural_plausibility": sb.structural_plausibility,
                    "local_packing_compatibility": sb.local_packing_compatibility,
                    "interaction_preservation": sb.interaction_preservation,
                    "ensemble_robustness": sb.ensemble_robustness,
                    "structural_uncertainty": sb.structural_uncertainty,
                    "evidence_class": sb.evidence_class.value,
                }
                val = float("nan") if sb.structural_plausibility is None else float(sb.structural_plausibility)
                return val, float(sb.structural_uncertainty)

            evaluators["structural_plausibility"] = _eval_struct
            norm = DirectionAwareNormalizer(specs)
            norm.update_bounds_from_training("predicted_function", train_scores)

        return cls(
            specs=specs,
            evaluators=evaluators,
            target_id=target_id,
            memory=memory,
            normalizer=norm,
        )
