"""
RewardTrainer: trains the RewardModel using the Bradley-Terry pairwise preference loss.

Loss:
    L = -mean(log(sigmoid(r_chosen - r_rejected)))

Metrics logged each step:
  - loss          : Bradley-Terry preference loss
  - margin        : mean(r_chosen - r_rejected)  — should increase over training
  - accuracy      : fraction of pairs where r_chosen > r_rejected
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.config import RewardConfig
from src.reward_model.dataset import PreferenceDataset
from src.reward_model.model import RewardModel


def preference_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """
    Bradley-Terry loss for pairwise preference learning.

    Parameters
    ----------
    r_chosen : Tensor of shape (batch, 1)
    r_rejected : Tensor of shape (batch, 1)

    Returns
    -------
    Scalar loss tensor.
    """
    return -F.logsigmoid(r_chosen - r_rejected).mean()


class RewardTrainer:
    """
    Trains a RewardModel on preference pairs.

    Parameters
    ----------
    config : RewardConfig
        Training configuration.
    """

    def __init__(self, config: RewardConfig) -> None:
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        # ------------------------------------------------------------------
        # Tokenizer — load from SFT checkpoint if available
        # ------------------------------------------------------------------
        sft_ckpt = config.sft_checkpoint
        tok_source = sft_ckpt if os.path.isdir(sft_ckpt) else config.base_model_name
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(tok_source)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ------------------------------------------------------------------
        # Model
        # ------------------------------------------------------------------
        if os.path.isdir(sft_ckpt):
            self.model = RewardModel.load_from_sft_checkpoint(sft_ckpt)
        else:
            self.model = RewardModel(base_model_name=config.base_model_name)
        self.model.to(self.device)

        # ------------------------------------------------------------------
        # Dataset
        # ------------------------------------------------------------------
        full_dataset = PreferenceDataset(
            data_path=config.data_path,
            tokenizer=self.tokenizer,
            max_length=config.max_length,
        )
        val_size = max(1, int(len(full_dataset) * config.val_split))
        train_size = len(full_dataset) - val_size
        self.train_dataset, self.val_dataset = random_split(
            full_dataset, [train_size, val_size]
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
        )

        # ------------------------------------------------------------------
        # Optimiser + scheduler
        # ------------------------------------------------------------------
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        total_steps = (
            math.ceil(len(self.train_loader) / config.gradient_accumulation_steps)
            * config.num_epochs
        )
        self.scheduler = self._linear_warmup_cosine(
            self.optimizer,
            warmup_steps=config.warmup_steps,
            total_steps=total_steps,
        )

        self.global_step: int = 0
        self.best_val_loss: float = float("inf")

    # ------------------------------------------------------------------
    # Schedule helper
    # ------------------------------------------------------------------

    @staticmethod
    def _linear_warmup_cosine(
        optimizer: AdamW, warmup_steps: int, total_steps: int
    ) -> LambdaLR:
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return LambdaLR(optimizer, lr_lambda)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full reward model training loop."""
        cfg = self.config
        print(
            f"[Reward] Starting training — "
            f"{len(self.train_dataset)} train, {len(self.val_dataset)} val, "
            f"device={self.device}"
        )

        for epoch in range(cfg.num_epochs):
            self.model.train()
            running_loss = 0.0
            running_margin = 0.0
            running_acc = 0.0
            n_steps = 0
            self.optimizer.zero_grad()

            pbar = tqdm(
                enumerate(self.train_loader),
                total=len(self.train_loader),
                desc=f"Reward Epoch {epoch + 1}/{cfg.num_epochs}",
            )

            for step, batch in pbar:
                chosen_ids = batch["chosen_ids"].to(self.device)
                chosen_mask = batch["chosen_mask"].to(self.device)
                rejected_ids = batch["rejected_ids"].to(self.device)
                rejected_mask = batch["rejected_mask"].to(self.device)

                r_chosen = self.model(chosen_ids, chosen_mask)      # (batch, 1)
                r_rejected = self.model(rejected_ids, rejected_mask) # (batch, 1)

                loss = preference_loss(r_chosen, r_rejected)
                (loss / cfg.gradient_accumulation_steps).backward()

                with torch.no_grad():
                    margin = (r_chosen - r_rejected).mean().item()
                    acc = (r_chosen > r_rejected).float().mean().item()

                running_loss += loss.item()
                running_margin += margin
                running_acc += acc
                n_steps += 1

                if (step + 1) % cfg.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), cfg.max_grad_norm
                    )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                if self.global_step % cfg.logging_steps == 0 and n_steps > 0:
                    pbar.set_postfix(
                        loss=f"{running_loss / n_steps:.4f}",
                        margin=f"{running_margin / n_steps:.4f}",
                        acc=f"{running_acc / n_steps:.3f}",
                    )

            val_loss, val_margin = self._evaluate()
            print(
                f"[Reward] Epoch {epoch + 1} — "
                f"val_loss={val_loss:.4f}, val_margin={val_margin:.4f}"
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.model.save_pretrained(os.path.join(cfg.output_dir, "best"))

        self.model.save_pretrained(cfg.output_dir)
        self.tokenizer.save_pretrained(cfg.output_dir)
        print(f"[Reward] Training complete. Checkpoint saved to {cfg.output_dir}")

    def _evaluate(self) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        total_margin = 0.0
        n = 0
        with torch.no_grad():
            for batch in self.val_loader:
                chosen_ids = batch["chosen_ids"].to(self.device)
                chosen_mask = batch["chosen_mask"].to(self.device)
                rejected_ids = batch["rejected_ids"].to(self.device)
                rejected_mask = batch["rejected_mask"].to(self.device)

                r_chosen = self.model(chosen_ids, chosen_mask)
                r_rejected = self.model(rejected_ids, rejected_mask)

                total_loss += preference_loss(r_chosen, r_rejected).item()
                total_margin += (r_chosen - r_rejected).mean().item()
                n += 1
        self.model.train()
        if n == 0:
            return 0.0, 0.0
        return total_loss / n, total_margin / n
