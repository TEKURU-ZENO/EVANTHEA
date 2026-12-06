"""Phase 14.1 POMDP Observation & Scale-Invariant State Representation Engine."""

from __future__ import annotations

from collections import deque
from typing import Deque, Sequence
import numpy as np
from pydantic import BaseModel

from evanthea.evolution.individual import Individual

MARKOV_OBS_DIM = 28
DEFAULT_HISTORY_WINDOW = 3
POMDP_OBS_DIM = MARKOV_OBS_DIM * DEFAULT_HISTORY_WINDOW


class EvolutionaryObservation(BaseModel):
    """Structured telemetry snapshot of population, Pareto frontier, diversity, and memory evidence."""

    eval_frac_used: float
    eval_frac_remaining: float
    cache_hit_rate: float
    hv_norm: float
    delta_hv: float
    best_hv_norm: float
    stagnation_norm: float
    archive_fill_ratio: float
    archive_stability: float
    mean_fn: float
    max_fn: float
    std_fn: float
    delta_mean_fn: float
    mean_plausibility: float
    mean_stability: float
    mean_novelty: float
    hamming_div: float
    delta_hamming_div: float
    position_entropy: float
    cluster_ratio: float
    diversity_pressure: float
    hard_feasible_rate: float
    soft_feasible_rate: float
    uncertain_flag_rate: float
    mean_uncertainty_z: float
    hotspot_concentration: float
    tradeoff_density: float
    sem_confidence: float

    def to_vector(self) -> np.ndarray:
        return np.asarray(
            [
                self.eval_frac_used,
                self.eval_frac_remaining,
                self.cache_hit_rate,
                self.hv_norm,
                self.delta_hv,
                self.best_hv_norm,
                self.stagnation_norm,
                self.archive_fill_ratio,
                self.archive_stability,
                self.mean_fn,
                self.max_fn,
                self.std_fn,
                self.delta_mean_fn,
                self.mean_plausibility,
                self.mean_stability,
                self.mean_novelty,
                self.hamming_div,
                self.delta_hamming_div,
                self.position_entropy,
                self.cluster_ratio,
                self.diversity_pressure,
                self.hard_feasible_rate,
                self.soft_feasible_rate,
                self.uncertain_flag_rate,
                self.mean_uncertainty_z,
                self.hotspot_concentration,
                self.tradeoff_density,
                self.sem_confidence,
            ],
            dtype=np.float32,
        )


class StateRepresentationEngine:
    """Builds deterministic, scale-invariant Markov (28D) and POMDP windowed (W*28D) observations."""

    def __init__(self, history_window: int = DEFAULT_HISTORY_WINDOW) -> None:
        self.history_window = max(1, history_window)
        self._buffer: Deque[np.ndarray] = deque(maxlen=self.history_window)
        self._prev_hv: float = 0.0
        self._prev_mean_fn: float = 0.0
        self._prev_div: float = 0.0
        self._fn_scale: float = 1.0

    def reset(self, fn_scale: float = 1.0) -> None:
        self._buffer.clear()
        self._prev_hv = 0.0
        self._prev_mean_fn = 0.0
        self._prev_div = 0.0
        self._fn_scale = max(float(fn_scale), 1e-3)

    def build_observation(
        self,
        population: Sequence[Individual],
        archive_size: int,
        archive_capacity: int,
        archive_stability: float,
        curr_hv: float,
        best_hv: float,
        stagnation_gens: int,
        max_generations: int,
        budget_used: int,
        budget_total: int,
        cache_hits: int,
        hamming_div: float,
        position_entropy: float,
        cluster_count: float,
        diversity_pressure: float,
        uncertainty_scale: float,
        sem_features: tuple[float, float, float],
    ) -> tuple[EvolutionaryObservation, np.ndarray, np.ndarray]:
        """Returns (EvolutionaryObservation, markov_28d, pomdp_stacked_84d)."""
        fns = [float(ind.fitness_values.get("predicted_function", 0.0)) for ind in population] or [0.0]
        plaus = [float(ind.fitness_values.get("esm2_plausibility", 0.0)) for ind in population] or [0.0]
        stab = [float(ind.fitness_values.get("stability_solubility", 0.0)) for ind in population] or [0.0]
        nov = [float(ind.fitness_values.get("sequence_novelty", 0.0)) for ind in population] or [0.0]
        uncs = [float(ind.fitness_values.get("predicted_function_uncertainty", 0.0)) / max(uncertainty_scale, 1e-4) for ind in population] or [0.0]

        mean_fn_raw = float(np.mean(fns))
        max_fn_raw = float(np.max(fns))
        std_fn_raw = float(np.std(fns))
        delta_hv = float(np.tanh((curr_hv - self._prev_hv) / 1.5))
        delta_mean_fn = float(np.tanh((mean_fn_raw - self._prev_mean_fn) / self._fn_scale))
        delta_div = float(np.tanh((hamming_div - self._prev_div) / 0.015))

        hard_feas = float(np.mean([1.0 if ind.is_feasible else 0.0 for ind in population])) if population else 0.0
        soft_feas = (
            float(np.mean([1.0 if ind.metadata.get("feasibility", {}).get("is_soft_feasible", True) else 0.0 for ind in population]))
            if population
            else 0.0
        )
        unc_flag = (
            float(np.mean([1.0 if ind.metadata.get("feasibility", {}).get("is_uncertain_flagged", False) else 0.0 for ind in population]))
            if population
            else 0.0
        )

        used_frac = float(np.clip(budget_used / max(budget_total, 1), 0.0, 1.0))
        obs = EvolutionaryObservation(
            eval_frac_used=used_frac,
            eval_frac_remaining=1.0 - used_frac,
            cache_hit_rate=float(np.clip(cache_hits / max(budget_used + cache_hits, 1), 0.0, 1.0)),
            hv_norm=float(np.tanh(curr_hv / 6.0)),
            delta_hv=delta_hv,
            best_hv_norm=float(np.tanh(best_hv / 6.0)),
            stagnation_norm=float(np.clip(stagnation_gens / max(max_generations, 1), 0.0, 1.0)),
            archive_fill_ratio=float(np.clip(archive_size / max(archive_capacity, 1), 0.0, 1.0)),
            archive_stability=float(np.clip(archive_stability, 0.0, 1.0)),
            mean_fn=float(np.tanh(mean_fn_raw / (2.0 * self._fn_scale))),
            max_fn=float(np.tanh(max_fn_raw / (2.0 * self._fn_scale))),
            std_fn=float(np.tanh(std_fn_raw / self._fn_scale)),
            delta_mean_fn=delta_mean_fn,
            mean_plausibility=float(np.tanh(float(np.mean(plaus)) / 5.0)),
            mean_stability=float(np.tanh(float(np.mean(stab)) * 2.0)),
            mean_novelty=float(np.clip(float(np.mean(nov)), 0.0, 1.0)),
            hamming_div=float(np.tanh(hamming_div * 25.0)),
            delta_hamming_div=delta_div,
            position_entropy=float(np.tanh(position_entropy / 3.0)),
            cluster_ratio=float(np.clip(cluster_count / max(len(population), 1), 0.0, 1.0)),
            diversity_pressure=float(np.clip(diversity_pressure, 0.0, 1.0)),
            hard_feasible_rate=hard_feas,
            soft_feasible_rate=soft_feas,
            uncertain_flag_rate=unc_flag,
            mean_uncertainty_z=float(np.tanh(float(np.mean(uncs)) / 3.0)),
            hotspot_concentration=float(np.clip(sem_features[0], 0.0, 1.0)),
            tradeoff_density=float(np.clip(sem_features[1], 0.0, 1.0)),
            sem_confidence=float(np.clip(sem_features[2], 0.0, 1.0)),
        )
        vec = obs.to_vector()

        # Maintain previous step scalars cleanly
        self._prev_hv = curr_hv
        self._prev_mean_fn = mean_fn_raw
        self._prev_div = hamming_div

        if not self._buffer:
            for _ in range(self.history_window):
                self._buffer.append(vec)
        else:
            self._buffer.append(vec)

        stacked = np.concatenate(list(self._buffer), axis=0).astype(np.float32)
        return obs, vec, stacked
