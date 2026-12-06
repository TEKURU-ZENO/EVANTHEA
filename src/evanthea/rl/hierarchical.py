"""Phase 14.6 Hierarchical Adaptive Evolutionary RL Controller (Macro-Option + Low-Level + Safe Fallback)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from evanthea.rl.actions import MACRO_TO_ACTION_IDS, EvolutionaryMacroStrategy
from evanthea.rl.policies.base import BaseStrategyPolicy

MACRO_ORDER: Tuple[EvolutionaryMacroStrategy, ...] = ("exploit", "explore", "diversify", "recover")


class _ManagerNet(nn.Module):
    def __init__(self, obs_dim: int, n_macros: int = 4, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.actor = nn.Linear(hidden_dim, n_macros)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward_step(self, x: torch.Tensor, hx: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.fc(x).unsqueeze(1)
        out, nhx = self.gru(z, hx)
        h = out.squeeze(1)
        return self.actor(h), self.critic(h).squeeze(-1), nhx

    def forward_seq(self, seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.fc(seq)
        out, _ = self.gru(z)
        return self.actor(out), self.critic(out).squeeze(-1)


class _WorkerNet(nn.Module):
    def __init__(self, obs_dim: int, n_macros: int = 4, n_actions: int = 12, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + n_macros, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.actor = nn.Linear(hidden_dim, n_actions)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor, macro_onehot: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([obs, macro_onehot], dim=-1))
        logits = self.actor(h)
        logits = torch.where(mask, logits, torch.tensor(-1e9, dtype=logits.dtype, device=logits.device))
        return logits, self.critic(h).squeeze(-1)


class HierarchicalRLController(BaseStrategyPolicy):
    """Two-level hierarchical controller:
      1. High-level POMDP GRU Manager selects macro strategy (`exploit`, `explore`, `diversify`, `recover`)
         every `macro_interval` generations.
      2. Low-level Worker selects concrete constraint-safe operator bundle masked to that macro option.
      3. Conservative Safety Fallback Gate triggers Phase 13 adaptive heuristic (`action_id=3` / `10`)
         when policy uncertainty/entropy spikes near uniform or stagnation becomes severe.
    """

    def __init__(
        self,
        markov_dim: int = 28,
        pomdp_dim: int = 84,
        n_actions: int = 12,
        macro_interval: int = 2,
        hidden_dim: int = 64,
        lr: float = 5e-4,
        gamma: float = 0.98,
        fallback_entropy_ratio: float = 0.96,
        seed: int = 42,
        name: str = "hierarchical_sem_rl",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.is_trainable = True
        self.markov_dim = markov_dim
        self.pomdp_dim = pomdp_dim
        self.n_actions = n_actions
        self.macro_interval = max(1, macro_interval)
        self.gamma = gamma
        self.fallback_entropy_ratio = fallback_entropy_ratio
        self.max_macro_entropy = float(np.log(len(MACRO_ORDER)))

        self.manager = _ManagerNet(markov_dim, len(MACRO_ORDER), hidden_dim)
        self.worker = _WorkerNet(pomdp_dim, len(MACRO_ORDER), n_actions, hidden_dim)
        self.mgr_opt = optim.Adam(self.manager.parameters(), lr=lr, eps=1e-5)
        self.wrk_opt = optim.Adam(self.worker.parameters(), lr=lr, eps=1e-5)

        self._mgr_hx: Optional[torch.Tensor] = None
        self._step_idx: int = 0
        self._active_macro: int = 1  # start explore
        self._active_mgr_lp: float = 0.0
        self._active_mgr_val: float = 0.0
        self.total_fallbacks: int = 0
        self.total_steps: int = 0

        self._ep_mgr_obs: List[np.ndarray] = []
        self._ep_mgr_acts: List[int] = []
        self._ep_mgr_lps: List[float] = []
        self._ep_mgr_vals: List[float] = []
        self._ep_mgr_rews: List[float] = []

        self._ep_wrk_obs: List[np.ndarray] = []
        self._ep_wrk_macros: List[int] = []
        self._ep_wrk_acts: List[int] = []
        self._ep_wrk_lps: List[float] = []
        self._ep_wrk_vals: List[float] = []
        self._ep_wrk_rews: List[float] = []
        self._episodes: List[Dict[str, Any]] = []

    def reset_episode(self) -> None:
        self._mgr_hx = None
        self._step_idx = 0
        self._active_macro = 1
        self._ep_mgr_obs, self._ep_mgr_acts, self._ep_mgr_lps, self._ep_mgr_vals, self._ep_mgr_rews = [], [], [], [], []
        self._ep_wrk_obs, self._ep_wrk_macros, self._ep_wrk_acts, self._ep_wrk_lps, self._ep_wrk_vals, self._ep_wrk_rews = [], [], [], [], [], []

    def _macro_mask(self, macro_idx: int) -> torch.Tensor:
        macro_name = MACRO_ORDER[macro_idx]
        allowed = set(MACRO_TO_ACTION_IDS[macro_name])
        return torch.as_tensor([i in allowed for i in range(self.n_actions)], dtype=torch.bool)

    def select_action(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        self.manager.eval()
        self.worker.eval()
        self.total_steps += 1
        fallback = False

        with torch.no_grad():
            if self._step_idx % self.macro_interval == 0:
                m_in = torch.as_tensor(markov_obs, dtype=torch.float32).unsqueeze(0)
                m_logits, m_val, nhx = self.manager.forward_step(m_in, self._mgr_hx)
                self._mgr_hx = nhx
                m_dist = Categorical(logits=m_logits)
                if deterministic:
                    m_act = int(torch.argmax(m_logits, dim=-1).item())
                else:
                    m_act = int(m_dist.sample().item())
                m_ent = float(m_dist.entropy().item())
                # Conservative fallback if manager is highly uncertain & population is failing feasibility
                feas = float(markov_obs[21])
                stag = float(markov_obs[6])
                if (m_ent / max(self.max_macro_entropy, 1e-6)) > self.fallback_entropy_ratio and (feas < 0.50 or stag >= 0.45):
                    fallback = True
                    self.total_fallbacks += 1
                    m_act = 3 if stag >= 0.45 else 0  # conservative recover or Pareto exploit
                self._active_macro = m_act
                self._active_mgr_lp = float(m_dist.log_prob(torch.tensor(m_act)).item())
                self._active_mgr_val = float(m_val.item())

            macro_oh = torch.zeros((1, len(MACRO_ORDER)), dtype=torch.float32)
            macro_oh[0, self._active_macro] = 1.0
            mask = self._macro_mask(self._active_macro).unsqueeze(0)
            w_in = torch.as_tensor(pomdp_obs, dtype=torch.float32).unsqueeze(0)
            w_logits, w_val = self.worker(w_in, macro_oh, mask)
            w_dist = Categorical(logits=w_logits)
            w_act = int(torch.argmax(w_logits, dim=-1).item()) if deterministic else int(w_dist.sample().item())
            w_lp = float(w_dist.log_prob(torch.tensor(w_act)).item())
            w_ent = float(w_dist.entropy().item())

        self._step_idx += 1
        return w_act, {
            "macro_idx": self._active_macro,
            "macro_name": MACRO_ORDER[self._active_macro],
            "mgr_lp": self._active_mgr_lp,
            "mgr_val": self._active_mgr_val,
            "wrk_lp": w_lp,
            "wrk_val": float(w_val.item()),
            "entropy": w_ent,
            "fallback": fallback,
        }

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
        m = meta or {}
        self._ep_mgr_obs.append(markov_obs.astype(np.float32))
        self._ep_mgr_acts.append(int(m.get("macro_idx", self._active_macro)))
        self._ep_mgr_lps.append(float(m.get("mgr_lp", 0.0)))
        self._ep_mgr_vals.append(float(m.get("mgr_val", 0.0)))
        self._ep_mgr_rews.append(float(reward))

        self._ep_wrk_obs.append(pomdp_obs.astype(np.float32))
        self._ep_wrk_macros.append(int(m.get("macro_idx", self._active_macro)))
        self._ep_wrk_acts.append(int(action))
        self._ep_wrk_lps.append(float(m.get("wrk_lp", 0.0)))
        self._ep_wrk_vals.append(float(m.get("wrk_val", 0.0)))
        self._ep_wrk_rews.append(float(reward))

        if done and self._ep_wrk_obs:
            n = len(self._ep_wrk_rews)
            rets = np.zeros(n, dtype=np.float32)
            R = 0.0
            for t in reversed(range(n)):
                R = self._ep_wrk_rews[t] + self.gamma * R
                rets[t] = R
            self._episodes.append({
                "m_obs": np.asarray(self._ep_mgr_obs, dtype=np.float32),
                "m_acts": np.asarray(self._ep_mgr_acts, dtype=np.int64),
                "m_lps": np.asarray(self._ep_mgr_lps, dtype=np.float32),
                "m_vals": np.asarray(self._ep_mgr_vals, dtype=np.float32),
                "w_obs": np.asarray(self._ep_wrk_obs, dtype=np.float32),
                "w_macros": np.asarray(self._ep_wrk_macros, dtype=np.int64),
                "w_acts": np.asarray(self._ep_wrk_acts, dtype=np.int64),
                "w_lps": np.asarray(self._ep_wrk_lps, dtype=np.float32),
                "w_vals": np.asarray(self._ep_wrk_vals, dtype=np.float32),
                "rets": rets,
            })

    def update(self) -> Dict[str, float]:
        if not self._episodes:
            return {"mgr_loss": 0.0, "wrk_loss": 0.0}
        self.manager.train()
        self.worker.train()
        tot_m, tot_w = 0.0, 0.0

        all_rets = np.concatenate([ep["rets"] for ep in self._episodes])
        all_mvals = np.concatenate([ep["m_vals"] for ep in self._episodes])
        all_wvals = np.concatenate([ep["w_vals"] for ep in self._episodes])
        m_adv_all = all_rets - all_mvals
        w_adv_all = all_rets - all_wvals
        m_std = float(np.std(m_adv_all)) + 1e-8
        w_std = float(np.std(w_adv_all)) + 1e-8

        for _ in range(3):
            for ep in self._episodes:
                # 1. Update Manager (POMDP GRU)
                m_in = torch.as_tensor(ep["m_obs"], dtype=torch.float32).unsqueeze(0)
                m_a = torch.as_tensor(ep["m_acts"], dtype=torch.int64)
                m_olp = torch.as_tensor(ep["m_lps"], dtype=torch.float32)
                ret_t = torch.as_tensor(ep["rets"], dtype=torch.float32)
                m_adv = torch.as_tensor((ep["rets"] - ep["m_vals"] - np.mean(m_adv_all)) / m_std, dtype=torch.float32)

                mlogits, mvals = self.manager.forward_seq(m_in)
                mdist = Categorical(logits=mlogits.squeeze(0))
                mlp = mdist.log_prob(m_a)
                ratio = torch.exp(mlp - m_olp)
                mp = -torch.min(ratio * m_adv, torch.clamp(ratio, 0.8, 1.2) * m_adv).mean()
                mv = 0.5 * nn.functional.mse_loss(mvals.squeeze(0), ret_t)
                mloss = mp + 0.5 * mv - 0.02 * mdist.entropy().mean()
                self.mgr_opt.zero_grad()
                mloss.backward()
                nn.utils.clip_grad_norm_(self.manager.parameters(), 0.5)
                self.mgr_opt.step()
                tot_m += float(mloss.item())

                # 2. Update Option-Conditioned Worker
                w_in = torch.as_tensor(ep["w_obs"], dtype=torch.float32)
                w_m = torch.as_tensor(ep["w_macros"], dtype=torch.int64)
                w_oh = nn.functional.one_hot(w_m, num_classes=len(MACRO_ORDER)).to(dtype=torch.float32)
                masks = torch.stack([self._macro_mask(int(mi)) for mi in ep["w_macros"]], dim=0)
                w_a = torch.as_tensor(ep["w_acts"], dtype=torch.int64)
                w_olp = torch.as_tensor(ep["w_lps"], dtype=torch.float32)
                w_adv = torch.as_tensor((ep["rets"] - ep["w_vals"] - np.mean(w_adv_all)) / w_std, dtype=torch.float32)

                wlogits, wvals = self.worker(w_in, w_oh, masks)
                wdist = Categorical(logits=wlogits)
                wlp = wdist.log_prob(w_a)
                wratio = torch.exp(wlp - w_olp)
                wp = -torch.min(wratio * w_adv, torch.clamp(wratio, 0.8, 1.2) * w_adv).mean()
                wv = 0.5 * nn.functional.mse_loss(wvals, ret_t)
                wloss = wp + 0.5 * wv - 0.02 * wdist.entropy().mean()
                self.wrk_opt.zero_grad()
                wloss.backward()
                nn.utils.clip_grad_norm_(self.worker.parameters(), 0.5)
                self.wrk_opt.step()
                tot_w += float(wloss.item())

        n_updates = max(1, 3 * len(self._episodes))
        self._episodes.clear()
        return {"mgr_loss": tot_m / n_updates, "wrk_loss": tot_w / n_updates}
