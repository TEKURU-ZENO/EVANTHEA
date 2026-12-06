"""Phase 14.4 PPO Strategy Policies (Markov MLP & POMDP Recurrent GRU)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from evanthea.rl.policies.base import BaseStrategyPolicy


class _GRUStrategyNet(nn.Module):
    """Recurrent GRU Actor-Critic encoding partially observable evolutionary histories."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc_in = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh())
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward_step(
        self,
        obs: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.fc_in(obs).unsqueeze(1)
        out, next_hx = self.gru(z, hx)
        h = out.squeeze(1)
        return self.actor(h), self.critic(h).squeeze(-1), next_hx

    def forward_seq(self, obs_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # obs_seq shape: (B, T, obs_dim)
        z = self.fc_in(obs_seq)
        out, _ = self.gru(z)
        return self.actor(out), self.critic(out).squeeze(-1)


class _MLPStrategyNet(nn.Module):
    """Feed-forward Actor-Critic over either Markov (28D) or stacked POMDP (84D) vectors."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        return self.actor(h), self.critic(h).squeeze(-1)


class PPOStrategyPolicy(BaseStrategyPolicy):
    """Clipped PPO over evolutionary strategy actions supporting Markov MLP, Stacked POMDP, and GRU POMDP."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 12,
        hidden_dim: int = 64,
        use_gru: bool = True,
        use_pomdp_stack: bool = True,
        lr: float = 5e-4,
        gamma: float = 0.98,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.02,
        n_epochs: int = 4,
        seed: int = 42,
        name: Optional[str] = None,
    ) -> None:
        torch.manual_seed(seed)
        self.name = name or ("ppo_pomdp_gru" if use_gru else ("ppo_pomdp_stack" if use_pomdp_stack else "ppo_markov"))
        self.is_trainable = True
        self.use_gru = use_gru
        self.use_pomdp_stack = use_pomdp_stack
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.n_epochs = n_epochs
        self.rng = np.random.default_rng(seed)

        self.net: nn.Module = _GRUStrategyNet(obs_dim, action_dim, hidden_dim) if use_gru else _MLPStrategyNet(obs_dim, action_dim, hidden_dim)
        self.opt = optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self._hx: Optional[torch.Tensor] = None

        # Episode rollout buffer (stores trajectories sequentially for clean GAE + GRU replay)
        self._ep_obs: List[np.ndarray] = []
        self._ep_acts: List[int] = []
        self._ep_rews: List[float] = []
        self._ep_vals: List[float] = []
        self._ep_lps: List[float] = []
        self._episodes: List[Dict[str, Any]] = []

    def reset_episode(self) -> None:
        self._hx = None
        self._ep_obs = []
        self._ep_acts = []
        self._ep_rews = []
        self._ep_vals = []
        self._ep_lps = []

    def _pick_vec(self, pomdp_obs: np.ndarray, markov_obs: np.ndarray) -> np.ndarray:
        if self.use_gru:
            return markov_obs
        return pomdp_obs if self.use_pomdp_stack else markov_obs

    def select_action(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        vec = self._pick_vec(pomdp_obs, markov_obs)
        x = torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)
        self.net.eval()
        with torch.no_grad():
            if self.use_gru:
                logits, val, next_hx = self.net.forward_step(x, self._hx)  # type: ignore[operator]
                self._hx = next_hx
            else:
                logits, val = self.net(x)
            dist = Categorical(logits=logits)
            if deterministic:
                act = int(torch.argmax(logits, dim=-1).item())
                lp = float(dist.log_prob(torch.tensor(act)).item())
            else:
                a_t = dist.sample()
                act = int(a_t.item())
                lp = float(dist.log_prob(a_t).item())
            ent = float(dist.entropy().item())
            v_f = float(val.item())
        return act, {"log_prob": lp, "value": v_f, "entropy": ent, "fallback": False}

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
        vec = self._pick_vec(pomdp_obs, markov_obs)
        m = meta or {}
        self._ep_obs.append(vec.astype(np.float32))
        self._ep_acts.append(int(action))
        self._ep_rews.append(float(reward))
        self._ep_vals.append(float(m.get("value", 0.0)))
        self._ep_lps.append(float(m.get("log_prob", 0.0)))

        if done and self._ep_obs:
            n = len(self._ep_rews)
            advs = np.zeros(n, dtype=np.float32)
            gae = 0.0
            for t in reversed(range(n)):
                next_v = 0.0 if t == n - 1 else self._ep_vals[t + 1]
                non_term = 0.0 if t == n - 1 else 1.0
                delta = self._ep_rews[t] + self.gamma * next_v * non_term - self._ep_vals[t]
                gae = delta + self.gamma * self.gae_lambda * non_term * gae
                advs[t] = gae
            rets = advs + np.asarray(self._ep_vals, dtype=np.float32)
            self._episodes.append({
                "obs": np.asarray(self._ep_obs, dtype=np.float32),
                "acts": np.asarray(self._ep_acts, dtype=np.int64),
                "lps": np.asarray(self._ep_lps, dtype=np.float32),
                "advs": advs,
                "rets": rets,
            })

    def update(self) -> Dict[str, float]:
        if not self._episodes:
            return {"policy_loss": 0.0, "value_loss": 0.0}

        all_adv = np.concatenate([ep["advs"] for ep in self._episodes])
        adv_mean = float(np.mean(all_adv))
        adv_std = float(np.std(all_adv)) + 1e-8

        self.net.train()
        tot_pl = 0.0
        tot_vl = 0.0
        n_steps = 0

        for _ in range(self.n_epochs):
            if self.use_gru:
                for ep in self._episodes:
                    obs_t = torch.as_tensor(ep["obs"], dtype=torch.float32).unsqueeze(0)
                    acts_t = torch.as_tensor(ep["acts"], dtype=torch.int64)
                    old_lps_t = torch.as_tensor(ep["lps"], dtype=torch.float32)
                    adv_t = torch.as_tensor((ep["advs"] - adv_mean) / adv_std, dtype=torch.float32)
                    ret_t = torch.as_tensor(ep["rets"], dtype=torch.float32)

                    logits, vals = self.net.forward_seq(obs_t)  # type: ignore[operator]
                    dist = Categorical(logits=logits.squeeze(0))
                    new_lps = dist.log_prob(acts_t)
                    ent = dist.entropy().mean()
                    ratio = torch.exp(new_lps - old_lps_t)
                    s1 = ratio * adv_t
                    s2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
                    p_loss = -torch.min(s1, s2).mean()
                    v_loss = 0.5 * nn.functional.mse_loss(vals.squeeze(0), ret_t)
                    loss = p_loss + 0.5 * v_loss - self.entropy_coef * ent

                    self.opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                    self.opt.step()
                    tot_pl += float(p_loss.item())
                    tot_vl += float(v_loss.item())
                    n_steps += 1
            else:
                obs_t = torch.as_tensor(np.concatenate([ep["obs"] for ep in self._episodes]), dtype=torch.float32)
                acts_t = torch.as_tensor(np.concatenate([ep["acts"] for ep in self._episodes]), dtype=torch.int64)
                old_lps_t = torch.as_tensor(np.concatenate([ep["lps"] for ep in self._episodes]), dtype=torch.float32)
                adv_t = torch.as_tensor((all_adv - adv_mean) / adv_std, dtype=torch.float32)
                ret_t = torch.as_tensor(np.concatenate([ep["rets"] for ep in self._episodes]), dtype=torch.float32)

                logits, vals = self.net(obs_t)
                dist = Categorical(logits=logits)
                new_lps = dist.log_prob(acts_t)
                ent = dist.entropy().mean()
                ratio = torch.exp(new_lps - old_lps_t)
                s1 = ratio * adv_t
                s2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
                p_loss = -torch.min(s1, s2).mean()
                v_loss = 0.5 * nn.functional.mse_loss(vals, ret_t)
                loss = p_loss + 0.5 * v_loss - self.entropy_coef * ent

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                tot_pl += float(p_loss.item())
                tot_vl += float(v_loss.item())
                n_steps += 1

        self._episodes.clear()
        return {"policy_loss": tot_pl / max(n_steps, 1), "value_loss": tot_vl / max(n_steps, 1)}
