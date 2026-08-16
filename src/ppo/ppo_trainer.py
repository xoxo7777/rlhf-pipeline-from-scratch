"""
PPOTrainer: implements the full PPO fine-tuning loop for RLHF.

Components:
  - actor     : SFT model (GPT-2), updated by PPO
  - critic    : actor backbone + a value head (Linear(d_model, 1))
  - reward_model : frozen RewardModel that scores generated responses
  - reference_policy : frozen SFT copy for KL penalty

Training loop per outer step:
  1. generate_rollouts(): sample responses from actor; score with reward_model;
     compute per-token log-probs and value estimates; fill RolloutBuffer
  2. compute_advantages(): GAE over the buffer
  3. ppo_update(): run `ppo_epochs` inner epochs of PPO updates:
       - clipped surrogate policy loss
       - value function loss (MSE)
       - entropy bonus
       - KL penalty from reference policy
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from src.config import PPOConfig
from src.ppo.reference_policy import ReferencePolicy
from src.ppo.rollout_buffer import RolloutBuffer
from src.reward_model.model import RewardModel


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def ppo_policy_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    """
    PPO clipped surrogate policy loss.

    Parameters
    ----------
    log_probs     : Tensor (N,)  — current per-token log probs
    old_log_probs : Tensor (N,)  — old log probs from rollout
    advantages    : Tensor (N,)  — GAE advantages
    clip_eps      : float        — PPO clip epsilon (default 0.2)

    Returns
    -------
    Scalar loss tensor (negative, because we *maximise* the objective).
    """
    ratio = torch.exp(log_probs - old_log_probs)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
    return policy_loss


def kl_penalty(
    log_probs_actor: torch.Tensor,
    log_probs_ref: torch.Tensor,
    beta: float = 0.02,
) -> torch.Tensor:
    """
    KL divergence penalty: beta * E[log_ref - log_actor] (estimated from samples).

    A positive KL encourages the actor to stay close to the reference policy.

    Parameters
    ----------
    log_probs_actor : Tensor (N,)
    log_probs_ref   : Tensor (N,)
    beta : float

    Returns
    -------
    Scalar penalty tensor.
    """
    kl = (log_probs_ref - log_probs_actor).mean()
    return beta * kl


def entropy_bonus(log_probs: torch.Tensor) -> torch.Tensor:
    """
    Entropy estimate from per-token log probabilities (negative entropy = -H).
    We SUBTRACT this from the loss to *encourage* entropy.

    Returns a positive value that gets subtracted from the total loss.
    """
    return -log_probs.mean()


# ---------------------------------------------------------------------------
# Value head
# ---------------------------------------------------------------------------

class ValueHead(nn.Module):
    """Thin value head on top of a causal LM backbone."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, 1)
        nn.init.normal_(self.linear.weight, std=0.01)
        nn.init.zeros_(self.linear.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """hidden_states: (batch, seq_len, d_model) -> (batch, seq_len, 1)"""
        return self.linear(hidden_states)


# ---------------------------------------------------------------------------
# PPOTrainer
# ---------------------------------------------------------------------------

class PPOTrainer:
    """
    PPO trainer for RLHF fine-tuning.

    Parameters
    ----------
    config : PPOConfig
    """

    def __init__(self, config: PPOConfig) -> None:
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        # ------------------------------------------------------------------
        # Tokenizer
        # ------------------------------------------------------------------
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            config.sft_checkpoint
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # for generation

        # ------------------------------------------------------------------
        # Actor (GPT-2 causal LM)
        # ------------------------------------------------------------------
        self.actor = AutoModelForCausalLM.from_pretrained(config.sft_checkpoint)
        self.actor.config.pad_token_id = self.tokenizer.pad_token_id
        self.actor.to(self.device)

        # ------------------------------------------------------------------
        # Critic (actor backbone + value head; shares actor weights)
        # We keep a *separate* value head on top of the actor's transformer.
        # ------------------------------------------------------------------
        d_model: int = self.actor.config.n_embd
        self.value_head = ValueHead(d_model).to(self.device)

        # ------------------------------------------------------------------
        # Reward model (frozen)
        # ------------------------------------------------------------------
        self.reward_model = RewardModel.load_pretrained(config.reward_checkpoint)
        self.reward_model.to(self.device)
        self.reward_model.eval()
        for p in self.reward_model.parameters():
            p.requires_grad = False

        # ------------------------------------------------------------------
        # Reference policy (frozen SFT copy)
        # ------------------------------------------------------------------
        self.reference_policy = ReferencePolicy(config.sft_checkpoint)
        self.reference_policy.to(self.device)
        self.reference_policy.eval()

        # ------------------------------------------------------------------
        # Optimiser (actor + value head)
        # ------------------------------------------------------------------
        trainable_params = list(self.actor.parameters()) + list(self.value_head.parameters())
        self.optimizer = AdamW(
            trainable_params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # ------------------------------------------------------------------
        # Rollout buffer
        # ------------------------------------------------------------------
        self.buffer = RolloutBuffer(gamma=config.gamma, lam=config.lam)

        # ------------------------------------------------------------------
        # Prompt pool
        # ------------------------------------------------------------------
        self.prompts = self._load_prompts(config.prompts_path)

        # Training state
        self.global_step: int = 0

    # ------------------------------------------------------------------
    # Prompt loading
    # ------------------------------------------------------------------

    def _load_prompts(self, path: str) -> List[str]:
        p = Path(path)
        if not p.exists():
            # Fall back to minimal hard-coded prompts
            return [
                "Explain the concept of gravity.",
                "What is the capital of Japan?",
                "Write a short poem about the ocean.",
                "How does photosynthesis work?",
                "What is 12 multiplied by 15?",
            ]
        with p.open("r", encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip()]

    # ------------------------------------------------------------------
    # Rollout generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_rollouts(self, batch_prompts: List[str]) -> None:
        """
        Generate responses for a batch of prompts, score them, and store
        the experience in the rollout buffer.

        Parameters
        ----------
        batch_prompts : list of str
        """
        cfg = self.config
        self.actor.eval()

        for prompt in batch_prompts:
            # Tokenise the prompt
            enc = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_length - cfg.max_new_tokens,
            )
            query_ids = enc["input_ids"].to(self.device)  # (1, query_len)
            query_mask = enc["attention_mask"].to(self.device)
            query_len = query_ids.shape[1]

            # Generate response with the actor
            gen_out = self.actor.generate(
                input_ids=query_ids,
                attention_mask=query_mask,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=True,
                temperature=1.0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            # gen_out: (1, query_len + response_len)
            response_ids = gen_out[:, query_len:]  # (1, response_len)
            response_len = response_ids.shape[1]

            if response_len == 0:
                continue  # skip degenerate empty responses

            # Build full sequence for log-prob computation
            full_ids = gen_out  # (1, total_len)
            full_mask = torch.ones_like(full_ids)

            # Compute per-token log-probs from the actor
            actor_log_probs = self._compute_actor_log_probs(
                full_ids, full_mask, query_len
            )  # (response_len,)

            # Compute value estimates from the critic (for response tokens)
            values = self._compute_values(full_ids, full_mask, query_len)  # (response_len,)

            # Score the full sequence with the frozen reward model
            reward_score = self.reward_model(full_ids, full_mask).item()

            self.buffer.add(
                query_ids=query_ids.squeeze(0),
                response_ids=response_ids.squeeze(0),
                reward=reward_score,
                log_prob=actor_log_probs,
                value=values,
            )

        self.actor.train()

    def _compute_actor_log_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_start: int,
    ) -> torch.Tensor:
        """Compute per-token log-probs for response tokens from the actor."""
        outputs = self.actor(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (1, seq_len, vocab)
        shifted_logits = logits[:, :-1, :]          # (1, seq_len-1, vocab)
        shifted_ids = input_ids[:, 1:]               # (1, seq_len-1)
        log_probs_all = F.log_softmax(shifted_logits, dim=-1)
        token_log_probs = log_probs_all.gather(
            dim=2, index=shifted_ids.unsqueeze(-1)
        ).squeeze(-1)  # (1, seq_len-1)
        start = max(0, response_start - 1)
        return token_log_probs[0, start:].detach()  # (response_len,)

    def _compute_values(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_start: int,
    ) -> torch.Tensor:
        """Compute per-token value estimates for response tokens."""
        with torch.no_grad():
            outputs = self.actor(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden = outputs.hidden_states[-1]  # (1, seq_len, d_model)
            values = self.value_head(hidden).squeeze(-1)  # (1, seq_len)
        # Slice out response positions
        return values[0, response_start:].detach()  # (response_len,)

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------

    def ppo_update(self) -> dict:
        """
        Run `ppo_epochs` inner epochs of PPO updates over the current buffer.

        Returns a dict of mean losses for logging.
        """
        cfg = self.config

        # Flatten all entries in the buffer
        all_query_ids = [e.query_ids for e in self.buffer.entries]
        all_response_ids = [e.response_ids for e in self.buffer.entries]
        all_old_log_probs = [e.log_prob for e in self.buffer.entries]
        all_advantages = [e.advantage for e in self.buffer.entries]
        all_returns = [e.return_ for e in self.buffer.entries]

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        n_updates = 0

        for _ in range(cfg.ppo_epochs):
            # Shuffle entries for each inner epoch
            indices = torch.randperm(len(self.buffer.entries)).tolist()

            for start in range(0, len(indices), cfg.mini_batch_size):
                batch_idx = indices[start: start + cfg.mini_batch_size]

                for i in batch_idx:
                    entry = self.buffer.entries[i]

                    query_ids = entry.query_ids.to(self.device)
                    response_ids = entry.response_ids.to(self.device)
                    old_log_probs = entry.log_prob.to(self.device)
                    advantages = entry.advantage.to(self.device)
                    returns = entry.return_.to(self.device)

                    # Normalise advantages (per-sample)
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                    query_len = query_ids.shape[0]
                    full_ids = torch.cat([query_ids, response_ids], dim=0).unsqueeze(0)  # (1, total)
                    full_mask = torch.ones_like(full_ids)

                    # Current log-probs from actor
                    cur_log_probs = self._compute_actor_log_probs_train(
                        full_ids, full_mask, query_len
                    )  # (response_len,)
                    response_len = min(cur_log_probs.shape[0], old_log_probs.shape[0])
                    cur_log_probs = cur_log_probs[:response_len]
                    old_lp = old_log_probs[:response_len]
                    adv = advantages[:response_len]
                    ret = returns[:response_len]

                    # Policy loss
                    p_loss = ppo_policy_loss(cur_log_probs, old_lp, adv, cfg.clip_eps)

                    # Value loss
                    cur_values = self._compute_values_train(full_ids, full_mask, query_len)
                    cur_values = cur_values[:response_len]
                    v_loss = F.mse_loss(cur_values, ret)

                    # Entropy bonus
                    ent = entropy_bonus(cur_log_probs)

                    # KL penalty vs reference
                    ref_log_probs = self.reference_policy.compute_log_probs(
                        full_ids, full_mask, query_len
                    )[0, :response_len]
                    kl = kl_penalty(cur_log_probs, ref_log_probs, cfg.kl_beta)

                    # Total loss
                    loss = (
                        p_loss
                        + cfg.value_loss_coef * v_loss
                        - cfg.entropy_coef * ent
                        + kl
                    )

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(self.actor.parameters()) + list(self.value_head.parameters()),
                        cfg.max_grad_norm,
                    )
                    self.optimizer.step()

                    total_policy_loss += p_loss.item()
                    total_value_loss += v_loss.item()
                    total_entropy += ent.item()
                    total_kl += kl.item()
                    n_updates += 1

        n_updates = max(1, n_updates)
        return {
            "policy_loss": total_policy_loss / n_updates,
            "value_loss": total_value_loss / n_updates,
            "entropy": total_entropy / n_updates,
            "kl": total_kl / n_updates,
        }

    def _compute_actor_log_probs_train(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_start: int,
    ) -> torch.Tensor:
        """Differentiable log-prob computation for PPO update."""
        outputs = self.actor(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        shifted_logits = logits[:, :-1, :]
        shifted_ids = input_ids[:, 1:]
        log_probs_all = F.log_softmax(shifted_logits, dim=-1)
        token_log_probs = log_probs_all.gather(
            dim=2, index=shifted_ids.unsqueeze(-1)
        ).squeeze(-1)
        start = max(0, response_start - 1)
        return token_log_probs[0, start:]

    def _compute_values_train(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_start: int,
    ) -> torch.Tensor:
        """Differentiable value estimate computation for PPO update."""
        outputs = self.actor(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = outputs.hidden_states[-1]
        values = self.value_head(hidden).squeeze(-1)
        return values[0, response_start:]

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full PPO training loop."""
        cfg = self.config
        import random

        rng = random.Random(42)
        print(
            f"[PPO] Starting training — "
            f"{len(self.prompts)} prompts, {cfg.total_steps} rollout steps, "
            f"device={self.device}"
        )

        for step in tqdm(range(cfg.total_steps), desc="PPO steps"):
            # Sample a batch of prompts
            batch_prompts = rng.sample(
                self.prompts, min(cfg.batch_size, len(self.prompts))
            )

            # Generate rollouts and score them
            self.generate_rollouts(batch_prompts)

            # Compute GAE advantages
            self.buffer.compute_advantages()

            # PPO inner update
            stats = self.ppo_update()

            self.buffer.clear()
            self.global_step += 1

            if self.global_step % cfg.logging_steps == 0:
                mean_reward = sum(e.reward for e in []) or 0.0
                print(
                    f"[PPO] step={self.global_step} "
                    f"policy_loss={stats['policy_loss']:.4f} "
                    f"value_loss={stats['value_loss']:.4f} "
                    f"kl={stats['kl']:.4f} "
                    f"entropy={stats['entropy']:.4f}"
                )

            if self.global_step % cfg.save_steps == 0:
                self._save(os.path.join(cfg.output_dir, f"step_{self.global_step}"))

        self._save(cfg.output_dir)
        print(f"[PPO] Training complete. Checkpoint saved to {cfg.output_dir}")

    def _save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        self.actor.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        torch.save(self.value_head.state_dict(), os.path.join(directory, "value_head.pt"))
