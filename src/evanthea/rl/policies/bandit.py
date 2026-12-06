"""Phase 14.4 LinUCB Contextual Bandit for Evolutionary Operator Selection."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from evanthea.rl.policies.base import BaseStrategyPolicy


class ContextualBanditPolicy(BaseStrategyPolicy):
    """Disjoint LinUCB contextual bandit mapping compact landscape features to evolutionary operators."""

    def __init__(
        self,
        context_dim: int = 28,
        action_dim: int = 12,
        alpha_ucb: float = 1.25,
        ridge_lambda: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.name = "linucb_bandit"
        self.is_trainable = True
        self.d = context_dim + 1  # +1 bias term
        self.action_dim = action_dim
        self.alpha_ucb = alpha_ucb
        self.rng = np.random.default_rng(seed)
        self.A: List[np.ndarray] = [ridge_lambda * np.eye(self.d, dtype=np.float64) for _ in range(action_dim)]
        self.b: List[np.ndarray] = [np.zeros(self.d, dtype=np.float64) for _ in range(action_dim)]
        self._buffer: List[Tuple[np.ndarray, int, float]] = []

    def _feat(self, markov_obs: np.ndarray) -> np.ndarray:
        return np.append(markov_obs.astype(np.float64), 1.0)

    def select_action(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        x = self._feat(markov_obs)
        scores = np.zeros(self.action_dim, dtype=np.float64)
        for a in range(self.action_dim):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            mean = float(theta @ x)
            ucb = 0.0 if deterministic else self.alpha_ucb * float(np.sqrt(max(1e-9, x @ A_inv @ x)))
            scores[a] = mean + ucb
        best = int(np.argmax(scores))
        probs = np.exp(scores - np.max(scores))
        probs /= np.sum(probs)
        ent = float(-np.sum(probs * np.log(probs + 1e-9)))
        return best, {"entropy": ent, "fallback": False}

    def observe_transition(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        action: Any,
        reward: float,
        next_pomdp_obs: np.ndarray,
        next_markov_obs: np.ndarray,
        done: bool,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._buffer.append((self._feat(markov_obs), int(action), float(reward)))

    def update(self) -> Dict[str, float]:
        if not self._buffer:
            return {"updates": 0.0}
        n = len(self._buffer)
        for x, a, r in self._buffer:
            self.A[a] += np.outer(x, x)
            self.b[a] += r * x
        self._buffer.clear()
        return {"updates": float(n)}
