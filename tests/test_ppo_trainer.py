"""
Tests for the PPOTrainer and related components.

Tests:
  1. RolloutBuffer stores entries correctly
  2. GAE advantages computed correctly (known values)
  3. PPO policy loss is clipped (ratio stays bounded)
  4. KL penalty is applied (non-zero when actor != reference)
  5. Entropy bonus is non-zero
  6. Reference policy parameters are frozen (no gradients)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ppo.rollout_buffer import RolloutBuffer, compute_gae
from src.ppo.ppo_trainer import ppo_policy_loss, kl_penalty, entropy_bonus
from src.ppo.reference_policy import ReferencePolicy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_entry(response_len: int = 5, reward: float = 1.0):
    """Build a fake rollout entry (tensors on CPU)."""
    return dict(
        query_ids=torch.randint(0, 100, (10,)),
        response_ids=torch.randint(0, 100, (response_len,)),
        reward=reward,
        log_prob=torch.randn(response_len),
        value=torch.zeros(response_len),
    )


# ---------------------------------------------------------------------------
# Test 1: RolloutBuffer stores entries correctly
# ---------------------------------------------------------------------------

def test_rollout_buffer_stores_correctly():
    """RolloutBuffer should store exactly the entries added to it."""
    buf = RolloutBuffer(gamma=0.99, lam=0.95)
    assert len(buf) == 0

    for i in range(4):
        e = _make_fake_entry(response_len=6, reward=float(i))
        buf.add(**e)

    assert len(buf) == 4
    # Rewards should match what we inserted
    rewards = [entry.reward for entry in buf.entries]
    assert rewards == [0.0, 1.0, 2.0, 3.0]


# ---------------------------------------------------------------------------
# Test 2: GAE advantages computed correctly
# ---------------------------------------------------------------------------

def test_gae_advantages_computed():
    """
    compute_gae should produce correct advantages and returns for a simple case.

    With a single-step trajectory (T=1):
      rewards = [r], values = [v]
      delta = r + gamma * 0 - v = r - v
      gae = delta
      advantage = r - v
      return = advantage + v = r
    """
    rewards = [2.0]
    values = [0.5]
    gamma = 0.99
    lam = 0.95

    advantages, returns = compute_gae(rewards, values, gamma, lam)

    expected_adv = 2.0 - 0.5  # delta = r - v (no next value)
    expected_ret = expected_adv + 0.5  # return = adv + value

    assert abs(advantages[0] - expected_adv) < 1e-6, f"Expected adv {expected_adv}, got {advantages[0]}"
    assert abs(returns[0] - expected_ret) < 1e-6, f"Expected ret {expected_ret}, got {returns[0]}"


def test_gae_multi_step():
    """GAE with multiple steps: verify backward recursion is correct."""
    rewards = [0.0, 0.0, 1.0]  # reward only at last step
    values = [0.1, 0.1, 0.1]
    gamma = 1.0
    lam = 1.0  # lam=1 => Monte Carlo returns

    advantages, returns = compute_gae(rewards, values, gamma, lam)

    # With gamma=1, lam=1 and reward only at t=2:
    # delta_2 = 1.0 + 0 - 0.1 = 0.9; gae_2 = 0.9
    # delta_1 = 0.0 + 1*0.1 - 0.1 = 0.0; gae_1 = 0 + 1*1*0.9 = 0.9
    # delta_0 = 0.0 + 1*0.1 - 0.1 = 0.0; gae_0 = 0 + 1*1*0.9 = 0.9
    assert abs(advantages[2] - 0.9) < 1e-5
    assert abs(advantages[1] - 0.9) < 1e-5
    assert abs(advantages[0] - 0.9) < 1e-5


def test_gae_stored_in_buffer():
    """After compute_advantages(), all buffer entries should have advantage and return_ set."""
    buf = RolloutBuffer(gamma=0.99, lam=0.95)
    for _ in range(3):
        buf.add(**_make_fake_entry(response_len=4, reward=1.0))
    buf.compute_advantages()

    assert buf.is_ready()
    for entry in buf.entries:
        assert entry.advantage is not None
        assert entry.return_ is not None
        assert entry.advantage.shape == entry.log_prob.shape
        assert entry.return_.shape == entry.log_prob.shape


# ---------------------------------------------------------------------------
# Test 3: PPO loss is clipped (ratio bounded)
# ---------------------------------------------------------------------------

def test_ppo_loss_clipped():
    """
    When ratio >> 1 + eps, the clipped surrogate should cap the contribution.
    Specifically the gradient should be zero when ratio > 1 + eps and advantage > 0.
    """
    clip_eps = 0.2
    # ratio = 2.0, well outside [0.8, 1.2], advantage = 1.0 (positive)
    # unclipped = 2.0 * 1.0 = 2.0, clipped = 1.2 * 1.0 = 1.2
    # min(2.0, 1.2) = 1.2 => loss = -1.2
    log_probs = torch.tensor([0.693], requires_grad=True)      # log(2.0)
    old_log_probs = torch.tensor([0.0])                         # log(1.0) => ratio = exp(0.693-0) = 2.0
    advantages = torch.tensor([1.0])

    loss = ppo_policy_loss(log_probs, old_log_probs, advantages, clip_eps=clip_eps)
    expected_loss = -(1.0 + clip_eps)  # clipped = 1.2 * 1.0 = 1.2, loss = -1.2
    assert abs(loss.item() - expected_loss) < 1e-4, (
        f"Expected clipped loss {expected_loss:.4f}, got {loss.item():.4f}"
    )


def test_ppo_loss_unclipped_small_ratio():
    """When ratio is within [1-eps, 1+eps], unclipped loss is used."""
    clip_eps = 0.2
    # ratio ≈ 1.0 (no change)
    log_probs = torch.tensor([0.0])
    old_log_probs = torch.tensor([0.0])
    advantages = torch.tensor([2.0])

    loss = ppo_policy_loss(log_probs, old_log_probs, advantages, clip_eps=clip_eps)
    expected_loss = -1.0 * 2.0  # ratio=1, so -min(1*2, 1.0*2) = -2.0
    assert abs(loss.item() - expected_loss) < 1e-5


# ---------------------------------------------------------------------------
# Test 4: KL penalty applied (non-zero when policies differ)
# ---------------------------------------------------------------------------

def test_kl_penalty_nonzero_when_policies_differ():
    """KL penalty should be non-zero when actor and reference log-probs differ."""
    log_probs_actor = torch.tensor([-1.0, -2.0, -1.5])
    log_probs_ref = torch.tensor([-0.5, -0.5, -0.5])
    beta = 0.02

    penalty = kl_penalty(log_probs_actor, log_probs_ref, beta=beta)

    expected = beta * (log_probs_ref - log_probs_actor).mean()
    assert abs(penalty.item() - expected.item()) < 1e-6


def test_kl_penalty_zero_when_same():
    """KL penalty should be (near) zero when actor == reference."""
    log_probs = torch.tensor([-1.0, -2.0, -1.5])
    penalty = kl_penalty(log_probs, log_probs, beta=0.02)
    assert abs(penalty.item()) < 1e-6


# ---------------------------------------------------------------------------
# Test 5: Entropy bonus is non-zero
# ---------------------------------------------------------------------------

def test_entropy_bonus_nonzero():
    """entropy_bonus should return a non-zero value for non-degenerate log-probs."""
    log_probs = torch.tensor([-1.0, -2.0, -0.5, -3.0])
    bonus = entropy_bonus(log_probs)
    # entropy_bonus = -mean(log_probs) = -(-1 -2 -0.5 -3)/4 = 6.5/4 = 1.625
    expected = -log_probs.mean()
    assert abs(bonus.item() - expected.item()) < 1e-6
    assert bonus.item() > 0.0, "Entropy bonus should be positive for typical log-probs"


# ---------------------------------------------------------------------------
# Test 6: Reference policy parameters are frozen (no gradient)
# ---------------------------------------------------------------------------

def test_reference_policy_frozen():
    """All parameters of ReferencePolicy should have requires_grad=False."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save a tiny GPT-2 checkpoint
        model = AutoModelForCausalLM.from_pretrained("gpt2")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.save_pretrained(tmpdir)
        tokenizer.save_pretrained(tmpdir)

        ref_policy = ReferencePolicy(tmpdir)

    for name, param in ref_policy.named_parameters():
        assert not param.requires_grad, (
            f"Parameter '{name}' should be frozen (requires_grad=False)"
        )


def test_reference_policy_log_probs_shape():
    """ReferencePolicy.compute_log_probs should return a tensor of shape (batch, response_len)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model = AutoModelForCausalLM.from_pretrained("gpt2")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.save_pretrained(tmpdir)
        tokenizer.save_pretrained(tmpdir)

        ref_policy = ReferencePolicy(tmpdir)

    # Create a short input
    text = "Hello world, this is a test."
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    query_len = 3

    log_probs = ref_policy.compute_log_probs(input_ids, attention_mask, response_start_idx=query_len)
    # Should be (1, response_len)
    assert log_probs.dim() == 2
    assert log_probs.shape[0] == 1
    assert log_probs.shape[1] > 0
