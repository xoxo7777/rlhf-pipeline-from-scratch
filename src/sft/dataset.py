"""
SFTDataset: loads instruction-following (prompt, response) pairs.

Format applied to each sample:
    <|prompt|>{prompt}<|response|>{response}<|endoftext|>

Labels are constructed so that prompt tokens are masked with -100,
meaning the cross-entropy loss is computed only on response tokens.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


# Special tokens used to delimit prompt and response sections.
PROMPT_TOKEN = "<|prompt|>"
RESPONSE_TOKEN = "<|response|>"


class SFTDataset(Dataset):
    """
    PyTorch Dataset for supervised fine-tuning of a language model.

    Each item is a dict with:
        input_ids  : LongTensor  [seq_len]
        labels     : LongTensor  [seq_len]  (prompt positions masked with -100)
        attention_mask : LongTensor [seq_len]

    Parameters
    ----------
    data_path : str | Path
        Path to a .jsonl file where each line has {"prompt": ..., "response": ...}.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer (must have pad_token set).
    max_length : int
        Maximum token length. Sequences are truncated then padded to this length.
    """

    def __init__(
        self,
        data_path: str | Path,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.samples: List[Dict] = self._load(Path(data_path))
        self.encoded: List[Dict[str, torch.Tensor]] = [
            self._encode(s) for s in self.samples
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self, path: Path) -> List[Dict]:
        if not path.exists():
            raise FileNotFoundError(f"SFT data file not found: {path}")
        samples = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        return samples

    def _encode(self, sample: Dict) -> Dict[str, torch.Tensor]:
        prompt: str = sample["prompt"]
        response: str = sample["response"]

        # Build the full text with special delimiter tokens
        prompt_text = f"{PROMPT_TOKEN}{prompt}{RESPONSE_TOKEN}"
        full_text = f"{prompt_text}{response}{self.tokenizer.eos_token}"

        # Tokenise the prompt prefix alone to find where the response starts
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = self.tokenizer.encode(full_text, add_special_tokens=False)

        # Truncate to max_length
        full_ids = full_ids[: self.max_length]
        prompt_len = min(len(prompt_ids), len(full_ids))

        # Pad to max_length
        pad_len = self.max_length - len(full_ids)
        attention_mask = [1] * len(full_ids) + [0] * pad_len
        input_ids = full_ids + [self.tokenizer.pad_token_id] * pad_len

        # Build labels: mask prompt tokens with -100
        labels = list(input_ids)
        for i in range(prompt_len):
            labels[i] = -100
        # Also mask padding positions
        for i in range(len(full_ids), self.max_length):
            labels[i] = -100

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.encoded[idx]
