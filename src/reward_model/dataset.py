"""
PreferenceDataset: loads (prompt, chosen, rejected) triples for reward model training.

Each item returned by __getitem__ contains:
    chosen_ids       : LongTensor [max_length]
    chosen_mask      : LongTensor [max_length]
    rejected_ids     : LongTensor [max_length]
    rejected_mask    : LongTensor [max_length]

Both chosen and rejected are formatted with the same delimiter tokens
as the SFT dataset so that the reward model sees familiar token sequences.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

# Reuse the same delimiter tokens
PROMPT_TOKEN = "<|prompt|>"
RESPONSE_TOKEN = "<|response|>"


class PreferenceDataset(Dataset):
    """
    Dataset for preference / comparison learning.

    Parameters
    ----------
    data_path : str | Path
        Path to a .jsonl file where each line has
        {"prompt": ..., "chosen": ..., "rejected": ...}.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer with pad_token set.
    max_length : int
        Maximum token length (default 512).
    """

    def __init__(
        self,
        data_path: str | Path,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.samples: List[Dict] = self._load(Path(data_path))
        self.encoded: List[Dict[str, torch.Tensor]] = [
            self._encode(s) for s in self.samples
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load(self, path: Path) -> List[Dict]:
        if not path.exists():
            raise FileNotFoundError(f"Preference data file not found: {path}")
        samples = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        return samples

    def _tokenize_pair(self, prompt: str, response: str) -> Dict[str, torch.Tensor]:
        """Tokenise a (prompt, response) pair and return ids + attention mask."""
        text = (
            f"{PROMPT_TOKEN}{prompt}{RESPONSE_TOKEN}{response}{self.tokenizer.eos_token}"
        )
        ids = self.tokenizer.encode(text, add_special_tokens=False)[: self.max_length]
        pad_len = self.max_length - len(ids)
        attention_mask = [1] * len(ids) + [0] * pad_len
        input_ids = ids + [self.tokenizer.pad_token_id] * pad_len
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

    def _encode(self, sample: Dict) -> Dict[str, torch.Tensor]:
        prompt: str = sample["prompt"]
        chosen_enc = self._tokenize_pair(prompt, sample["chosen"])
        rejected_enc = self._tokenize_pair(prompt, sample["rejected"])
        return {
            "chosen_ids": chosen_enc["input_ids"],
            "chosen_mask": chosen_enc["attention_mask"],
            "rejected_ids": rejected_enc["input_ids"],
            "rejected_mask": rejected_enc["attention_mask"],
        }

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.encoded[idx]
