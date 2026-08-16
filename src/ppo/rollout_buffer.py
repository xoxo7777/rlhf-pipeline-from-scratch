"""
RolloutBuffer: stores experience tuples from PPO rollout generation.

Each entry holds:
  - query_ids   : LongTensor [seq_len]        — prompt token ids
  - response_ids: LongTensor [seq_len]        — generated response token ids
  - reward      : float                       — scalar reward from reward model
  - log_prob    : Tensor [response_len]       — per-token log-probs from actor
  - value       : Tensor [response_len+1]     — value estimates from critic (includes next-state value)
  - advantage   : Tensor [response_len]       — GAE-computed advantages (filled after compute_advantages)
  - return_     : Tensor [response_len]       — GAE returns = advantage + value

compute_advantages() implements Generalized Advantage Estimation (GAE):
    delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
    A_t     = sum_{l>=0} (gamma * lambda)^l * delta_{t+l}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch


@dataclass
class RolloutEntry:
    """Single trajectory entry in the rollout buffer."""

    query_ids: torch.Tensor       # (query_len,)
    response_ids: torch.Tensor    # (response_len,)
    reward: float                 # scalar reward for the whole response
    log_prob: torch.Tensor        # (response_len,) per-token log probabilities
    value: torch.Tensor           # (response_len,) value estimates V(s_t)
    advantage: Optional[torch.Tensor] = field(default=None)   # filled by compute_advantages
    return_: Optional[torch.Tensor] = field(default=None)     # filled by compute_advantages


class RolloutBuffer:
    """
    Stores rollout experience and computes GAE advantages.

    Parameters
    ----------
    gamma : float
        Discount factor for future rewards (default 0.99).
    lam : float
        GAE lambda for bias-variance trade-off (default 0.95).
    """

    def __init__(self, gamma: float = 0.99, lam: float = 0.95) -> None:
        self.gamma = gamma
        self.lam = lam
        self.entries: List[RolloutEntry] = []

    def add(
        self,
        query_ids: torch.Tensor,
        response_ids: torch.Tensor,
        reward: float,
        log_prob: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """
        Add a completed rollout entry to the buffer.

        Parameters
        ----------
        query_ids : LongTensor (query_len,)
        response_ids : LongTensor (response_len,)
        reward : float — scalar reward for the whole response
        log_prob : Tensor (response_len,) — per-token log probs from actor
        value : Tensor (response_len,) — value function estimates V(s_t)
        """
        self.entries.append(
            RolloutEntry(
                query_ids=query_ids.detach().cpu(),
                response_ids=response_ids.detach().cpu(),
                reward=float(reward),
                log_prob=log_prob.detach().cpu(),
                value=value.detach().cpu(),
            )
        )

    def compute_advantages(self) -> None:
        """
        Compute GAE advantages and returns for all entries in the buffer.

        The reward model provides a single scalar reward for the whole
        response. We treat it as the reward at the final timestep and
        zeros at all earlier timesteps (common practice in RLHF).

        Updates each entry's .advantage and .return_ fields in-place.
        """
        for entry in self.entries:
            T = entry.log_prob.shape[0]  # response length
            rewards = [0.0] * T
            if T > 0:
                rewards[-1] = entry.reward  # assign reward to last token step

            values = entry.value.tolist()   # length T

            advantages, returns = compute_gae(rewards, values, self.gamma, self.lam)

            entry.advantage = torch.tensor(advantages, dtype=torch.float32)
            entry.return_ = torch.tensor(returns, dtype=torch.float32)

    def clear(self) -> None:
        """Empty the buffer (call after each PPO update)."""
        self.entries.clear()

    def __len__(self) -> int:
        return len(self.entries)

    def is_ready(self) -> bool:
        """True if advantages have been computed."""
        return len(self.entries) > 0 and self.entries[0].advantage is not None


def compute_gae(
    rewards: List[float],
    values: List[float],
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[List[float], List[float]]:
    """
    Generalised Advantage Estimation.

    Parameters
    ----------
    rewards : list of length T — per-step rewards
    values  : list of length T — value estimates V(s_t)
    gamma   : discount factor
    lam     : GAE lambda

    Returns
    -------
    advantages : list of length T
    returns    : list of length T  (advantage + value, used as target for critic)
    """
    T = len(rewards)
    advantages: List[float] = [0.0] * T
    gae = 0.0

    for t in reversed(range(T)):
        next_value = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae

    returns = [adv + val for adv, val in zip(advantages, values)]
    return advantages, returns
