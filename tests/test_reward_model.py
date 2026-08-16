"""
Tests for the RewardModel.

Tests:
  1. reward scalar shape — output is (batch, 1)
  2. chosen reward > rejected reward after a few gradient steps (on synthetic data)
  3. loss decreases over multiple steps
  4. margin (r_chosen - r_rejected) is positive after training
  5. save_pretrained / load_pretrained checkpoint round-trip
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoTokenizer

from src.reward_model.model import RewardModel
from src.reward_model.trainer import preference_loss


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tokenizer():
    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="module")
def reward_model():
    """Untrained RewardModel on CPU."""
    return RewardModel(base_model_name="gpt2")


@pytest.fixture(scope="module")
def trained_reward_model(tokenizer):
    """
    RewardModel trained for a handful of gradient steps on synthetic
    preference pairs so that r_chosen > r_rejected is reliably learned.
    """
    model = RewardModel(base_model_name="gpt2")
    optimizer = AdamW(model.parameters(), lr=1e-4)

    chosen_texts = [
        "What is Python? Python is a high-level, interpreted programming language known for its readability.",
        "Explain gravity. Gravity is a fundamental force that attracts objects with mass towards each other.",
        "What is a list? A list is an ordered, mutable collection of items in Python.",
    ]
    rejected_texts = [
        "What is Python? I'm not sure, maybe some kind of animal.",
        "Explain gravity. Gravity is something that exists maybe.",
        "What is a list? Lists are things used in shopping.",
    ]

    def encode(texts):
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=64,
        )
        return enc["input_ids"], enc["attention_mask"]

    model.train()
    for _ in range(20):  # enough steps to learn the signal
        c_ids, c_mask = encode(chosen_texts)
        r_ids, r_mask = encode(rejected_texts)
        r_chosen = model(c_ids, c_mask)
        r_rejected = model(r_ids, r_mask)
        loss = preference_loss(r_chosen, r_rejected)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Test 1: output shape
# ---------------------------------------------------------------------------

def test_reward_scalar_shape(reward_model, tokenizer):
    """RewardModel.forward should return a tensor of shape (batch, 1)."""
    texts = ["Hello world", "Another sample text"]
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=32)
    with torch.no_grad():
        out = reward_model(enc["input_ids"], enc["attention_mask"])
    assert out.shape == (2, 1), f"Expected shape (2, 1), got {out.shape}"


# ---------------------------------------------------------------------------
# Test 2: chosen reward > rejected reward after training
# ---------------------------------------------------------------------------

def test_chosen_higher_than_rejected(trained_reward_model, tokenizer):
    """After training, chosen responses should consistently score higher than rejected."""
    chosen = ["Explain recursion. Recursion is when a function calls itself to solve a problem."]
    rejected = ["Explain recursion. Recursion is complicated and I don't know."]

    enc_c = tokenizer(chosen, return_tensors="pt", padding="max_length", truncation=True, max_length=64)
    enc_r = tokenizer(rejected, return_tensors="pt", padding="max_length", truncation=True, max_length=64)

    with torch.no_grad():
        r_c = trained_reward_model(enc_c["input_ids"], enc_c["attention_mask"])
        r_r = trained_reward_model(enc_r["input_ids"], enc_r["attention_mask"])

    assert r_c.item() > r_r.item(), (
        f"Chosen reward ({r_c.item():.4f}) should be > rejected reward ({r_r.item():.4f})"
    )


# ---------------------------------------------------------------------------
# Test 3: loss decreases over training steps
# ---------------------------------------------------------------------------

def test_loss_decreases_over_steps(tokenizer):
    """Preference loss should decrease over multiple gradient steps."""
    model = RewardModel(base_model_name="gpt2")
    optimizer = AdamW(model.parameters(), lr=1e-3)

    chosen_texts = ["Good helpful answer to the question."]
    rejected_texts = ["Bad useless non-answer."]

    def encode(texts):
        enc = tokenizer(texts, return_tensors="pt", padding="max_length", truncation=True, max_length=32)
        return enc["input_ids"], enc["attention_mask"]

    model.train()
    losses = []
    for _ in range(15):
        c_ids, c_mask = encode(chosen_texts)
        r_ids, r_mask = encode(rejected_texts)
        r_c = model(c_ids, c_mask)
        r_r = model(r_ids, r_mask)
        loss = preference_loss(r_c, r_r)
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Loss at the end should be less than at the start
    assert losses[-1] < losses[0], (
        f"Expected loss to decrease: initial={losses[0]:.4f}, final={losses[-1]:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 4: margin is positive after training
# ---------------------------------------------------------------------------

def test_margin_positive_after_training(trained_reward_model, tokenizer):
    """The margin r_chosen - r_rejected should be positive on training-similar pairs."""
    chosen_texts = [
        "What is a neural network? A neural network is a series of algorithms that attempt to recognise patterns.",
        "Explain sorting. Sorting arranges elements in a defined order, such as ascending or descending.",
    ]
    rejected_texts = [
        "What is a neural network? I have no idea what that is.",
        "Explain sorting. Sorting is when you organise stuff somewhere.",
    ]

    enc_c = tokenizer(chosen_texts, return_tensors="pt", padding="max_length", truncation=True, max_length=64)
    enc_r = tokenizer(rejected_texts, return_tensors="pt", padding="max_length", truncation=True, max_length=64)

    with torch.no_grad():
        r_c = trained_reward_model(enc_c["input_ids"], enc_c["attention_mask"])
        r_r = trained_reward_model(enc_r["input_ids"], enc_r["attention_mask"])

    margin = (r_c - r_r).mean().item()
    assert margin > 0, f"Expected positive margin after training, got {margin:.4f}"


# ---------------------------------------------------------------------------
# Test 5: save and load from checkpoint
# ---------------------------------------------------------------------------

def test_load_from_checkpoint(reward_model, tokenizer):
    """save_pretrained / load_pretrained should produce identical outputs."""
    enc = tokenizer(
        ["Test sentence for checkpoint."],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=32,
    )

    with torch.no_grad():
        original_score = reward_model(enc["input_ids"], enc["attention_mask"])

    with tempfile.TemporaryDirectory() as tmpdir:
        reward_model.save_pretrained(tmpdir)
        loaded_model = RewardModel.load_pretrained(tmpdir)
        loaded_model.eval()

        with torch.no_grad():
            loaded_score = loaded_model(enc["input_ids"], enc["attention_mask"])

    assert torch.allclose(original_score, loaded_score, atol=1e-5), (
        f"Loaded model output {loaded_score.item():.6f} != original {original_score.item():.6f}"
    )
