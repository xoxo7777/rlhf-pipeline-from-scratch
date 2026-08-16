"""
Evaluation metrics for the RLHF pipeline.

Functions:
  - compute_reward_stats(samples, reward_model, tokenizer, device) -> dict
      Returns mean and std of reward scores over a set of text samples.

  - compute_kl_divergence(actor, reference_policy, prompts, tokenizer, device) -> float
      Estimates mean KL divergence between actor and reference policy over prompts.

  - perplexity(model, dataset, device) -> float
      Computes perplexity of a causal LM on an SFTDataset.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.reward_model.model import RewardModel
from src.ppo.reference_policy import ReferencePolicy


def compute_reward_stats(
    samples: List[str],
    reward_model: RewardModel,
    tokenizer,
    device: torch.device | str = "cpu",
    max_length: int = 512,
) -> Dict[str, float]:
    """
    Compute mean and standard deviation of reward scores over text samples.

    Parameters
    ----------
    samples : list of str
        Text samples to score (typically full prompt+response strings).
    reward_model : RewardModel
        Frozen reward model for scoring.
    tokenizer : PreTrainedTokenizerBase
    device : str or torch.device
    max_length : int

    Returns
    -------
    dict with keys:
        'mean_reward' : float
        'std_reward'  : float
        'min_reward'  : float
        'max_reward'  : float
        'n'           : int
    """
    device = torch.device(device)
    reward_model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    scores: List[float] = []

    with torch.no_grad():
        for text in samples:
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding="max_length",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            score = reward_model(input_ids, attention_mask).item()
            scores.append(score)

    if not scores:
        return {"mean_reward": 0.0, "std_reward": 0.0, "min_reward": 0.0, "max_reward": 0.0, "n": 0}

    scores_t = torch.tensor(scores)
    return {
        "mean_reward": scores_t.mean().item(),
        "std_reward": scores_t.std().item() if len(scores) > 1 else 0.0,
        "min_reward": scores_t.min().item(),
        "max_reward": scores_t.max().item(),
        "n": len(scores),
    }


def compute_kl_divergence(
    actor,
    reference_policy: ReferencePolicy,
    prompts: List[str],
    tokenizer,
    device: torch.device | str = "cpu",
    max_length: int = 512,
    max_new_tokens: int = 64,
) -> float:
    """
    Estimate mean KL divergence D_KL(actor || reference) over a set of prompts.

    For each prompt, generates a response with the actor, then computes
    per-token log-probs under both actor and reference. The KL is estimated as:
        KL ≈ mean(log_actor - log_ref)

    Parameters
    ----------
    actor : AutoModelForCausalLM
    reference_policy : ReferencePolicy
    prompts : list of str
    tokenizer : PreTrainedTokenizerBase
    device : str or torch.device
    max_length : int
    max_new_tokens : int

    Returns
    -------
    float : mean KL divergence (non-negative)
    """
    device = torch.device(device)
    actor.eval()
    reference_policy.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kl_values: List[float] = []

    with torch.no_grad():
        for prompt in prompts:
            enc = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_length - max_new_tokens,
            )
            query_ids = enc["input_ids"].to(device)
            query_len = query_ids.shape[1]

            # Generate response
            gen_out = actor.generate(
                input_ids=query_ids,
                attention_mask=enc["attention_mask"].to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy for reproducibility
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            full_ids = gen_out  # (1, total_len)
            full_mask = torch.ones_like(full_ids)
            response_len = full_ids.shape[1] - query_len
            if response_len <= 0:
                continue

            # Actor log-probs for response tokens
            outputs_actor = actor(input_ids=full_ids, attention_mask=full_mask)
            logits = outputs_actor.logits
            shifted_logits = logits[:, :-1, :]
            shifted_ids = full_ids[:, 1:]
            log_probs_actor = F.log_softmax(shifted_logits, dim=-1).gather(
                dim=2, index=shifted_ids.unsqueeze(-1)
            ).squeeze(-1)
            start = max(0, query_len - 1)
            actor_lp = log_probs_actor[0, start:]  # (response_len,)

            # Reference log-probs
            ref_lp = reference_policy.compute_log_probs(full_ids, full_mask, query_len)[0]
            ref_lp = ref_lp[:actor_lp.shape[0]]
            actor_lp = actor_lp[:ref_lp.shape[0]]

            # KL ≈ mean(log_actor - log_ref)  [already token-level, works as proxy]
            kl = (actor_lp - ref_lp).mean().item()
            kl_values.append(kl)

    actor.train()
    if not kl_values:
        return 0.0
    # KL divergence is non-negative; clamp to 0 in case of floating-point noise
    return max(0.0, sum(kl_values) / len(kl_values))


def perplexity(
    model,
    dataset,
    device: torch.device | str = "cpu",
    batch_size: int = 4,
) -> float:
    """
    Compute perplexity of a causal language model on an SFTDataset.

    Perplexity = exp(mean cross-entropy loss over all response tokens).

    Parameters
    ----------
    model : AutoModelForCausalLM
    dataset : SFTDataset (or any Dataset yielding input_ids, labels, attention_mask)
    device : str or torch.device
    batch_size : int

    Returns
    -------
    float : perplexity value (finite and positive)
    """
    device = torch.device(device)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            # outputs.loss is mean CE over non-masked tokens
            # We need token-level loss to accumulate correctly
            logits = outputs.logits  # (batch, seq, vocab)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            n_tokens = (shift_labels != -100).sum().item()
            total_loss += loss.item()
            total_tokens += n_tokens

    model.train()
    if total_tokens == 0:
        return float("inf")

    avg_loss = total_loss / total_tokens
    ppl = math.exp(min(avg_loss, 100))  # guard against overflow
    return ppl
