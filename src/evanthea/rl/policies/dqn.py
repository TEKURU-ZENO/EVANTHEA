"""Phase 14.4 Double-DQN Discrete Strategy Policy."""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from evanthea.rl.policies.base import BaseStrategyPolicy


class _QNet(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNStrategyPolicy(BaseStrategyPolicy):
    """Off-policy Double-DQN with replay buffer and soft target updates for discrete evolutionary actions."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 12,
        hidden_dim: int = 64,
        lr: float = 5e-4,
        gamma: float = 0.98,
        buffer_capacity: int = 4000,
        batch_size: int = 32,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.name = "dqn"
        self.is_trainable = True
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

        self.q_net = _QNet(obs_dim, action_dim, hidden_dim)
        self.target_net = _QNet(obs_dim, action_dim, hidden_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.opt = optim.Adam(self.q_net.parameters(), lr=lr)
        self.replay: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=buffer_capacity)
        self._steps = 0

    def select_action(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        eps = 0.0 if deterministic else max(0.05, 0.45 * (0.995 ** self._steps))
        self.q_net.eval()
        with torch.no_grad():
            q_vals = self.q_net(torch.as_tensor(pomdp_obs, dtype=torch.float32).unsqueeze(0)).squeeze(0)
            probs = torch.softmax(q_vals, dim=-1)
            ent = float(-(probs * torch.log(probs + 1e-9)).sum().item())
        if (not deterministic) and self.rng.random() < eps:
            act = int(self.rng.integers(0, self.action_dim))
        else:
            act = int(torch.argmax(q_vals).item())
        self._steps += 1
        return act, {"entropy": ent, "epsilon": eps, "fallback": False}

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
        self.replay.append((
            pomdp_obs.astype(np.float32),
            int(action),
            float(reward),
            next_pomdp_obs.astype(np.float32),
            bool(done),
        ))

    def update(self) -> Dict[str, float]:
        if len(self.replay) < self.batch_size:
            return {"q_loss": 0.0}
        total_loss = 0.0
        n_iters = 4
        self.q_net.train()
        for _ in range(n_iters):
            idx = self.rng.choice(len(self.replay), size=self.batch_size, replace=False)
            batch = [self.replay[int(i)] for i in idx]
            s = torch.as_tensor(np.asarray([b[0] for b in batch]), dtype=torch.float32)
            a = torch.as_tensor(np.asarray([b[1] for b in batch]), dtype=torch.int64)
            r = torch.as_tensor(np.asarray([b[2] for b in batch]), dtype=torch.float32)
            ns = torch.as_tensor(np.asarray([b[3] for b in batch]), dtype=torch.float32)
            d = torch.as_tensor(np.asarray([1.0 if b[4] else 0.0 for b in batch]), dtype=torch.float32)

            q_pred = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                best_next = torch.argmax(self.q_net(ns), dim=1, keepdim=True)
                q_next = self.target_net(ns).gather(1, best_next).squeeze(1)
                target = r + self.gamma * (1.0 - d) * q_next
            loss = nn.functional.smooth_l1_loss(q_pred, target)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
            self.opt.step()
            total_loss += float(loss.item())

            for p, tp in zip(self.q_net.parameters(), self.target_net.parameters()):
                tp.data.mul_(0.95).add_(0.05 * p.data)
        return {"q_loss": total_loss / n_iters}
