"""Phase 14.4 Continuous Soft Actor-Critic (SAC) for Operator-Intensity Control."""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from evanthea.rl.policies.base import BaseStrategyPolicy


class _SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 5, hidden_dim: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.mu = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Linear(hidden_dim, act_dim)

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -4.0, 1.0)
        std = torch.exp(log_std)
        if deterministic:
            u = mu
            a = torch.tanh(u)
            lp = torch.zeros(obs.shape[0], dtype=torch.float32)
            return a, lp
        dist = Normal(mu, std)
        u = dist.rsample()
        a = torch.tanh(u)
        lp = dist.log_prob(u) - torch.log(torch.clamp(1.0 - a.pow(2), min=1e-6))
        return a, lp.sum(dim=-1)


class _TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 5, hidden_dim: int = 64) -> None:
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.q2 = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class SACStrategyPolicy(BaseStrategyPolicy):
    """Continuous Soft Actor-Critic optimizing 5D evolutionary control parameters."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int = 5,
        hidden_dim: int = 64,
        lr: float = 5e-4,
        gamma: float = 0.98,
        tau: float = 0.05,
        alpha: float = 0.15,
        buffer_capacity: int = 4000,
        batch_size: int = 32,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.name = "sac_continuous"
        self.is_trainable = True
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

        self.actor = _SquashedGaussianActor(obs_dim, act_dim, hidden_dim)
        self.critic = _TwinCritic(obs_dim, act_dim, hidden_dim)
        self.critic_target = _TwinCritic(obs_dim, act_dim, hidden_dim)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr)
        self.replay: Deque[Tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]] = deque(maxlen=buffer_capacity)

    def select_action(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.actor.eval()
        with torch.no_grad():
            x = torch.as_tensor(pomdp_obs, dtype=torch.float32).unsqueeze(0)
            a, lp = self.actor.sample(x, deterministic=deterministic)
            vec = a.squeeze(0).cpu().numpy().astype(np.float32)
            return vec, {"entropy": float(-lp.item()), "fallback": False}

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
        a_vec = np.asarray(action, dtype=np.float32)
        if a_vec.ndim == 0:
            a_vec = np.zeros(self.act_dim, dtype=np.float32)
        self.replay.append((
            pomdp_obs.astype(np.float32),
            a_vec,
            float(reward),
            next_pomdp_obs.astype(np.float32),
            bool(done),
        ))

    def update(self) -> Dict[str, float]:
        if len(self.replay) < self.batch_size:
            return {"actor_loss": 0.0, "critic_loss": 0.0}
        self.actor.train()
        self.critic.train()
        tot_a, tot_c = 0.0, 0.0
        n_iters = 4
        for _ in range(n_iters):
            idx = self.rng.choice(len(self.replay), size=self.batch_size, replace=False)
            batch = [self.replay[int(i)] for i in idx]
            s = torch.as_tensor(np.asarray([b[0] for b in batch]), dtype=torch.float32)
            a = torch.as_tensor(np.asarray([b[1] for b in batch]), dtype=torch.float32)
            r = torch.as_tensor(np.asarray([b[2] for b in batch]), dtype=torch.float32)
            ns = torch.as_tensor(np.asarray([b[3] for b in batch]), dtype=torch.float32)
            d = torch.as_tensor(np.asarray([1.0 if b[4] else 0.0 for b in batch]), dtype=torch.float32)

            with torch.no_grad():
                na, nlp = self.actor.sample(ns, deterministic=False)
                tq1, tq2 = self.critic_target(ns, na)
                q_targ = r + self.gamma * (1.0 - d) * (torch.min(tq1, tq2) - self.alpha * nlp)
            q1, q2 = self.critic(s, a)
            c_loss = nn.functional.mse_loss(q1, q_targ) + nn.functional.mse_loss(q2, q_targ)
            self.critic_opt.zero_grad()
            c_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.critic_opt.step()

            pa, plp = self.actor.sample(s, deterministic=False)
            pq1, pq2 = self.critic(s, pa)
            a_loss = (self.alpha * plp - torch.min(pq1, pq2)).mean()
            self.actor_opt.zero_grad()
            a_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_opt.step()

            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
            tot_a += float(a_loss.item())
            tot_c += float(c_loss.item())
        return {"actor_loss": tot_a / n_iters, "critic_loss": tot_c / n_iters}
