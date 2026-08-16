"""
RewardModel: GPT-2 backbone with a scalar reward head.

Architecture:
  - backbone: GPT-2 (loaded from a base model name or SFT checkpoint)
  - reward_head: nn.Linear(d_model, 1)
  - forward(input_ids, attention_mask) -> scalar reward scores of shape (batch, 1)

The reward score is computed from the hidden state of the last *real*
(non-padding) token in each sequence, following standard practice for
sequence-level reward models.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig, PreTrainedModel


class RewardModel(nn.Module):
    """
    Reward model built on top of GPT-2.

    Parameters
    ----------
    base_model_name : str
        HuggingFace model identifier (default: "gpt2").
    """

    def __init__(self, base_model_name: str = "gpt2") -> None:
        super().__init__()
        self.backbone: PreTrainedModel = AutoModel.from_pretrained(base_model_name)
        d_model: int = self.backbone.config.hidden_size  # 768 for GPT-2 base
        self.reward_head = nn.Linear(d_model, 1, bias=True)
        # Initialise the head with small weights for training stability
        nn.init.normal_(self.reward_head.weight, std=0.01)
        nn.init.zeros_(self.reward_head.bias)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute scalar reward scores.

        Parameters
        ----------
        input_ids : torch.LongTensor of shape (batch, seq_len)
        attention_mask : torch.LongTensor of shape (batch, seq_len), optional.
            1 for real tokens, 0 for padding. If None, assumes all tokens real.

        Returns
        -------
        torch.Tensor of shape (batch, 1)
            Scalar reward score for each sequence.
        """
        batch_size, seq_len = input_ids.shape

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, d_model)

        # Index of the last real (non-padding) token for each sequence
        last_token_idx = attention_mask.sum(dim=1) - 1  # (batch,)
        last_token_idx = last_token_idx.clamp(min=0)     # safety guard

        # Gather the hidden state at the last real token position
        idx = last_token_idx.unsqueeze(-1).unsqueeze(-1)  # (batch, 1, 1)
        idx = idx.expand(-1, 1, hidden_states.size(-1))   # (batch, 1, d_model)
        last_hidden = hidden_states.gather(dim=1, index=idx).squeeze(1)  # (batch, d_model)

        reward = self.reward_head(last_hidden)  # (batch, 1)
        return reward

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def save_pretrained(self, directory: str | Path) -> None:
        """Save backbone + reward head to directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(str(directory))
        torch.save(self.reward_head.state_dict(), str(directory / "reward_head.pt"))

    @classmethod
    def load_pretrained(cls, directory: str | Path) -> "RewardModel":
        """Load a previously saved RewardModel from a directory."""
        directory = Path(directory)
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.backbone = AutoModel.from_pretrained(str(directory))
        d_model = model.backbone.config.hidden_size
        model.reward_head = nn.Linear(d_model, 1, bias=True)
        head_path = directory / "reward_head.pt"
        if head_path.exists():
            state_dict = torch.load(str(head_path), map_location="cpu")
            model.reward_head.load_state_dict(state_dict)
        return model

    @classmethod
    def load_from_sft_checkpoint(cls, sft_checkpoint: str | Path) -> "RewardModel":
        """
        Initialise the reward model backbone from an SFT checkpoint.
        The reward head starts with random (small) weights.
        """
        sft_checkpoint = str(sft_checkpoint)
        model = cls(base_model_name=sft_checkpoint)
        return model
