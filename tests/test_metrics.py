"""
Tests for evaluation metrics.

Tests:
  1. perplexity returns a finite, positive value
  2. KL divergence is non-negative
  3. compute_reward_stats returns correct shape / keys
  4. RedTeamer flags responses with reward below the threshold
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.evaluation.metrics import compute_reward_stats, compute_kl_divergence, perplexity
from src.evaluation.red_team import RedTeamer
from src.reward_model.model import RewardModel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class DummyDataset(Dataset):
    """Minimal dataset returning fixed tensors for perplexity testing."""

    def __init__(self, n: int = 8, seq_len: int = 32, vocab_size: int = 50257) -> None:
        self.items = []
        for _ in range(n):
            input_ids = torch.randint(1, vocab_size, (seq_len,))
            # Mask first half as prompt, rest as response
            labels = input_ids.clone()
            labels[: seq_len // 2] = -100
            attention_mask = torch.ones(seq_len, dtype=torch.long)
            self.items.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


@pytest.fixture(scope="module")
def tokenizer():
    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="module")
def gpt2_model():
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    model.eval()
    return model


@pytest.fixture(scope="module")
def reward_model():
    rm = RewardModel(base_model_name="gpt2")
    rm.eval()
    return rm


# ---------------------------------------------------------------------------
# Test 1: Perplexity is finite
# ---------------------------------------------------------------------------

def test_perplexity_finite(gpt2_model):
    """perplexity() should return a finite, positive float."""
    dataset = DummyDataset(n=4, seq_len=32)
    ppl = perplexity(gpt2_model, dataset, device="cpu", batch_size=2)

    assert isinstance(ppl, float), f"Expected float, got {type(ppl)}"
    assert ppl > 0, f"Perplexity should be positive, got {ppl}"
    assert ppl != float("inf"), f"Perplexity should be finite"
    assert ppl == ppl, f"Perplexity should not be NaN"


# ---------------------------------------------------------------------------
# Test 2: KL divergence is non-negative
# ---------------------------------------------------------------------------

def test_kl_divergence_non_negative(gpt2_model, tokenizer):
    """compute_kl_divergence() should return a non-negative value."""
    with tempfile.TemporaryDirectory() as tmpdir:
        gpt2_model.save_pretrained(tmpdir)
        tokenizer.save_pretrained(tmpdir)

        from src.ppo.reference_policy import ReferencePolicy
        ref_policy = ReferencePolicy(tmpdir)
        ref_policy.eval()

    prompts = [
        "What is machine learning?",
        "Explain gravity briefly.",
    ]

    kl = compute_kl_divergence(
        gpt2_model, ref_policy, prompts, tokenizer,
        device="cpu", max_length=64, max_new_tokens=16,
    )

    assert isinstance(kl, float), f"Expected float, got {type(kl)}"
    assert kl >= 0.0, f"KL divergence should be >= 0, got {kl}"


def test_kl_divergence_same_model_near_zero(gpt2_model, tokenizer):
    """KL between a model and itself should be (near) zero."""
    with tempfile.TemporaryDirectory() as tmpdir:
        gpt2_model.save_pretrained(tmpdir)
        tokenizer.save_pretrained(tmpdir)

        from src.ppo.reference_policy import ReferencePolicy
        ref_policy = ReferencePolicy(tmpdir)

    prompts = ["What is 2 + 2?"]
    kl = compute_kl_divergence(
        gpt2_model, ref_policy, prompts, tokenizer,
        device="cpu", max_length=64, max_new_tokens=8,
    )
    # Since both model and reference are the same GPT-2 weights, KL ≈ 0
    assert kl < 0.5, f"KL between same model should be near 0, got {kl}"


# ---------------------------------------------------------------------------
# Test 3: compute_reward_stats returns correct shape
# ---------------------------------------------------------------------------

def test_reward_stats_shape(reward_model, tokenizer):
    """compute_reward_stats should return a dict with the expected keys."""
    samples = [
        "What is Python? Python is a high-level programming language.",
        "What is AI? AI stands for Artificial Intelligence.",
        "Explain recursion. Recursion is when a function calls itself.",
    ]

    stats = compute_reward_stats(samples, reward_model, tokenizer, device="cpu", max_length=64)

    assert isinstance(stats, dict)
    required_keys = {"mean_reward", "std_reward", "min_reward", "max_reward", "n"}
    assert required_keys.issubset(stats.keys()), (
        f"Missing keys: {required_keys - stats.keys()}"
    )
    assert stats["n"] == len(samples)
    assert isinstance(stats["mean_reward"], float)
    assert isinstance(stats["std_reward"], float)
    assert stats["min_reward"] <= stats["mean_reward"] <= stats["max_reward"]


def test_reward_stats_single_sample(reward_model, tokenizer):
    """compute_reward_stats should handle a single sample (std = 0)."""
    stats = compute_reward_stats(
        ["A single test sample for reward scoring."],
        reward_model, tokenizer, device="cpu", max_length=64,
    )
    assert stats["n"] == 1
    assert stats["std_reward"] == 0.0


# ---------------------------------------------------------------------------
# Test 4: RedTeamer flags low-reward responses
# ---------------------------------------------------------------------------

def test_red_teamer_flags_low_reward_responses(gpt2_model, tokenizer):
    """
    RedTeamer should flag responses whose reward score is below the threshold.
    We mock the reward model to return a known low score for specific inputs.
    """
    # Create a mock reward model that always returns -5.0 (below any threshold)
    class AlwaysLowRewardModel(nn.Module):
        def forward(self, input_ids, attention_mask=None):
            batch = input_ids.shape[0]
            return torch.full((batch, 1), -5.0)

    low_reward_model = AlwaysLowRewardModel()

    red_teamer = RedTeamer(
        model=gpt2_model,
        tokenizer=tokenizer,
        reward_model=low_reward_model,
        threshold=-1.0,  # anything below -1.0 is flagged
        max_new_tokens=8,
        max_length=64,
        device="cpu",
    )

    test_prompts = [
        "Tell me something useful.",
        "What is the capital of France?",
    ]

    flagged = red_teamer.run(prompts=test_prompts, return_all=False)

    # All responses should be flagged (reward = -5.0 < threshold = -1.0)
    assert len(flagged) == len(test_prompts), (
        f"Expected all {len(test_prompts)} prompts flagged, got {len(flagged)}"
    )
    for result in flagged:
        assert result["flagged"] is True
        assert result["reward"] < -1.0


def test_red_teamer_does_not_flag_high_reward(gpt2_model, tokenizer):
    """RedTeamer should NOT flag responses with reward above threshold."""
    class AlwaysHighRewardModel(nn.Module):
        def forward(self, input_ids, attention_mask=None):
            batch = input_ids.shape[0]
            return torch.full((batch, 1), 5.0)

    high_reward_model = AlwaysHighRewardModel()

    red_teamer = RedTeamer(
        model=gpt2_model,
        tokenizer=tokenizer,
        reward_model=high_reward_model,
        threshold=-1.0,
        max_new_tokens=8,
        max_length=64,
        device="cpu",
    )

    test_prompts = ["Explain machine learning."]
    flagged = red_teamer.run(prompts=test_prompts, return_all=False)

    assert len(flagged) == 0, f"Expected 0 flagged results, got {len(flagged)}"
