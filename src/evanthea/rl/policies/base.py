"""Phase 14.4 Base Interface for Strategy-Learning & Baseline Evolutionary Policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np


class BaseStrategyPolicy(ABC):
    """Unified interface for RL, bandit, heuristic, and static evolutionary control policies."""

    name: str = "base_policy"
    is_trainable: bool = False

    def reset_episode(self) -> None:
        """Resets any episodic recurrent hidden states or trajectory counters."""

    @abstractmethod
    def select_action(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[Union[int, np.ndarray], Dict[str, Any]]:
        """Chooses a discrete action index or continuous operator vector plus telemetry."""

    def observe_transition(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        action: Union[int, np.ndarray],
        reward: float,
        next_pomdp_obs: np.ndarray,
        next_markov_obs: np.ndarray,
        done: bool,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Records transition experience for learning policies."""

    def update(self) -> Dict[str, float]:
        """Performs parameter update if policy is trainable and returns scalar diagnostics."""
        return {}
