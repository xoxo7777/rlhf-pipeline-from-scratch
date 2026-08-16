"""
ReferencePolicy: a frozen copy of the SFT model used to compute KL divergence
during PPO training.

The reference policy is never updated. It provides per-token log-probabilities
under the original SFT distribution so that the PPO actor is penalised for
drifting too far from it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


class ReferencePolicy(nn.Module):
    """
    Frozen copy of the SFT language model used as the KL reference.

    Parameters
    ----------
    checkpoint_path : str
        Path to the SFT model checkpoint directory (saved with save_pretrained).
    """

    def __init__(self, checkpoint_path: str) -> None:
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(checkpoint_path)
        # Freeze all parameters — the reference policy never trains
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    @torch.no_grad()
    def compute_log_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        response_start_idx: int = 0,
    ) -> torch.Tensor:
        """
        Compute per-token log-probabilities for the response portion.

        Parameters
        ----------
        input_ids : LongTensor (batch, seq_len)
            Full sequence (query + response concatenated).
        attention_mask : LongTensor (batch, seq_len), optional
        response_start_idx : int
            Index in the sequence where the response begins. Log-probs are
            returned only for response tokens.

        Returns
        -------
        Tensor (batch, response_len)
            Log-probabilities for each response token.
        """
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (batch, seq_len, vocab_size)

        # Shift logits and input_ids for next-token prediction
        # logits[:, t, :] predicts the token at position t+1
        shifted_logits = logits[:, :-1, :]              # (batch, seq_len-1, vocab_size)
        shifted_ids = input_ids[:, 1:]                   # (batch, seq_len-1)

        log_probs_all = F.log_softmax(shifted_logits, dim=-1)  # (batch, seq_len-1, vocab)
        # Gather the log-prob for the actual next token
        token_log_probs = log_probs_all.gather(
            dim=2, index=shifted_ids.unsqueeze(-1)
        ).squeeze(-1)  # (batch, seq_len-1)

        # Slice out the response tokens
        # shifted_ids[t] = input_ids[t+1], so response token at position p
        # has its log-prob at shifted index p-1.
        start = max(0, response_start_idx - 1)
        response_log_probs = token_log_probs[:, start:]  # (batch, response_len)
        return response_log_probs

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        response_start_idx: int = 0,
    ) -> torch.Tensor:
        return self.compute_log_probs(input_ids, attention_mask, response_start_idx)
