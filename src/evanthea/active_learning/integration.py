"""Phase 16.7 Active Learning Memory Bridge (Zero Hindsight Leakage) & RLAE/MOEI/SI Integration."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.protein.sequence import compute_sequence_hash
from evanthea.uncertainty.aggregation import MultiSourceUncertaintyAggregator
from evanthea.uncertainty.calibration import CalibrationMethod, UncertaintyCalibrationEngine
from evanthea.uncertainty.schemas import MultiSourceUncertaintyReport

ALMemoryMode = Literal["enabled", "disabled", "shuffled"]


class ActiveLearningMemoryBridge:
    """Tracks decision-time uncertainty, post-evaluation calibration drift & info-gain per position."""

    def __init__(self, mode: ALMemoryMode = "enabled", seed: int = 42) -> None:
        self.mode: ALMemoryMode = mode
        self.rng = np.random.default_rng(seed + 1607)
        self._decision_epistemic: Dict[str, float] = {}
        self._decision_pred: Dict[str, float] = {}
        self._decision_cal_std: Dict[str, float] = {}
        self._decision_ood: Dict[str, bool] = {}
        self._pos_info_gain: Dict[int, List[float]] = {}
        self._std_residuals: List[float] = []
        self._last_info_gain: float = 0.0

    def record_decision_time_report(self, report: MultiSourceUncertaintyReport) -> None:
        if self.mode == "disabled":
            return
        sh = report.sequence_hash
        self._decision_epistemic[sh] = float(report.overall_epistemic_score)
        self._decision_pred[sh] = float(report.calibrated_mean)
        self._decision_cal_std[sh] = float(report.calibrated_std)
        self._decision_ood[sh] = bool(report.out_of_distribution)

    def observe_post_evaluation(
        self,
        mutations: Sequence[Mutation],
        sequence: str,
        evaluated_fitness: float,
        sequence_hash: Optional[str] = None,
    ) -> None:
        """Updates post-evaluation calibration drift & positional info gain strictly after prediction."""
        if self.mode == "disabled":
            return
        sh = sequence_hash or compute_sequence_hash(sequence)
        pred_m = self._decision_pred.get(sh)
        cal_s = self._decision_cal_std.get(sh)
        epi_before = self._decision_epistemic.get(sh, 0.25)
        if pred_m is None or cal_s is None:
            return

        abs_err = abs(float(evaluated_fitness) - pred_m)
        z_res = float(abs_err / max(cal_s, 1e-4))
        if self.mode == "shuffled":
            z_res = float(self.rng.uniform(0.1, 2.5))
            epi_before = float(self.rng.uniform(0.05, 1.0))

        self._std_residuals.append(z_res)
        # Positional information gain proxy: prior epistemic uncertainty resolved by evaluation
        gain = float(min(1.5, epi_before / (1.0 + 0.1 * z_res)))
        self._last_info_gain = gain
        for m in mutations:
            self._pos_info_gain.setdefault(m.position_1based, []).append(gain)

    def score_informative_bonus(self, mutations: Sequence[Mutation], report: MultiSourceUncertaintyReport) -> float:
        """Returns memory-informed active-learning bonus in [-0.4, 0.6]."""
        if self.mode == "disabled" or not mutations:
            return 0.0
        if self.mode == "shuffled":
            return float(self.rng.normal(0.0, 0.25))
        pos_gains = [float(np.mean(self._pos_info_gain[m.position_1based])) for m in mutations if m.position_1based in self._pos_info_gain]
        drift = self.calibration_drift()
        hist_gain = float(np.mean(pos_gains)) if pos_gains else float(report.overall_epistemic_score * 0.6)
        bonus = 0.50 * hist_gain + 0.35 * float(report.overall_epistemic_score) - 0.15 * max(0.0, drift - 1.2)
        return float(np.clip(bonus, -0.4, 0.6))

    def calibration_drift(self) -> float:
        if not self._std_residuals:
            return 1.0
        recent = self._std_residuals[-40:]
        return float(np.mean(recent))

    def extract_rl_telemetry(self, remaining_budget_frac: float) -> Dict[str, float]:
        if self.mode == "disabled" or not self._decision_epistemic:
            return {
                "al_mean_epistemic": 0.0,
                "al_ood_rate": 0.0,
                "al_cal_drift": 1.0,
                "al_last_info_gain": 0.0,
                "al_budget_rem_frac": float(remaining_budget_frac),
            }
        epi_vals = list(self._decision_epistemic.values())[-40:]
        ood_vals = list(self._decision_ood.values())[-40:]
        return {
            "al_mean_epistemic": float(np.mean(epi_vals)),
            "al_ood_rate": float(np.mean([1.0 if x else 0.0 for x in ood_vals])),
            "al_cal_drift": self.calibration_drift(),
            "al_last_info_gain": float(self._last_info_gain),
            "al_budget_rem_frac": float(remaining_budget_frac),
        }
