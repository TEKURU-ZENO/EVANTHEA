"""Phase 14.4 Advantage Actor-Critic (A2C) Evolutionary Strategy Policy."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from evanthea.rl.policies.base import BaseStrategyPolicy
from evanthea.rl.policies.ppo_strategy import _MLPStrategyNet


class A2CStrategyPolicy(BaseStrategyPolicy):
    """On-policy Advantage Actor-Critic baseline operating over stacked POMDP observations."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 12,
        hidden_dim: int = 64,
        lr: float = 7e-4,
        gamma: float = 0.98,
        entropy_coef: float = 0.02,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.name = "a2c"
        self.is_trainable = True
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.net = _MLPStrategyNet(obs_dim, action_dim, hidden_dim)
        self.opt = optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)

        self._ep_obs: List[np.ndarray] = []
        self._ep_acts: List[int] = []
        self._ep_rews: List[float] = []
        self._batch: List[Tuple[np.ndarray, int, float]] = []

    def reset_episode(self) -> None:
        self._ep_obs = []
        self._ep_acts = []
        self._ep_rews = []

    def select_action(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        self.net.eval()
        with torch.no_grad():
            x = torch.as_tensor(pomdp_obs, dtype=torch.float32).unsqueeze(0)
            logits, val = self.net(x)
            dist = Categorical(logits=logits)
            act = int(torch.argmax(logits, dim=-1).item()) if deterministic else int(dist.sample().item())
            return act, {"value": float(val.item()), "entropy": float(dist.entropy().item()), "fallback": False}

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
        self._ep_obs.append(pomdp_obs.astype(np.float32))
        self._ep_acts.append(int(action))
        self._ep_rews.append(float(reward))
        if done and self._ep_rews:
            R = 0.0
            rets = np.zeros(len(self._ep_rews), dtype=np.float32)
            for i in reversed(range(len(self._ep_rews))):
                R = self._ep_rews[i] + self.gamma * R
                rets[i] = R
            for o, a, r_ret in zip(self._ep_obs, self._ep_acts, rets):
                self._batch.append((o, a, float(r_ret)))

    def update(self) -> Dict[str, float]:
        if not self._batch:
            return {"policy_loss": 0.0, "value_loss": 0.0}
        obs_t = torch.as_tensor(np.asarray([b[0] for b in self._batch]), dtype=torch.float32)
        act_t = torch.as_tensor(np.asarray([b[1] for b in self._batch]), dtype=torch.int64)
        ret_t = torch.as_tensor(np.asarray([b[2] for b in self._batch]), dtype=torch.float32)

        self.net.train()
        logits, vals = self.net(obs_t)
        dist = Categorical(logits=logits)
        lps = dist.log_prob(act_t)
        adv = ret_t - vals.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        p_loss = -(lps * adv).mean()
        v_loss = 0.5 * nn.functional.mse_loss(vals, ret_t)
        loss = p_loss + 0.5 * v_loss - self.entropy_coef * dist.entropy().mean()

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
        self.opt.step()
        self._batch.clear()
        return {"policy_loss": float(p_loss.item()), "value_loss": float(v_loss.item())}
