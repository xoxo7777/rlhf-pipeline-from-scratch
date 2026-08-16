"""
SFTTrainer: fine-tunes GPT-2 on instruction-following data.

Features:
  - AdamW optimiser with cosine learning rate schedule + linear warm-up
  - Gradient checkpointing to reduce GPU memory
  - Gradient clipping
  - Train / validation split
  - Saves the model with save_pretrained() at the end of training
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from src.config import SFTConfig
from src.sft.dataset import SFTDataset


class SFTTrainer:
    """
    Supervised fine-tuning trainer for GPT-2.

    Parameters
    ----------
    config : SFTConfig
        Training configuration.
    """

    def __init__(self, config: SFTConfig) -> None:
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        # ------------------------------------------------------------------
        # Tokenizer
        # ------------------------------------------------------------------
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            config.base_model_name
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ------------------------------------------------------------------
        # Model
        # ------------------------------------------------------------------
        self.model: nn.Module = AutoModelForCausalLM.from_pretrained(
            config.base_model_name
        )
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

        # Enable gradient checkpointing to save memory
        if config.gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()

        self.model.to(self.device)

        # ------------------------------------------------------------------
        # Dataset
        # ------------------------------------------------------------------
        full_dataset = SFTDataset(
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
        self.scheduler = self._cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=total_steps,
        )

        # Running state
        self.global_step: int = 0
        self.best_val_loss: float = float("inf")

    # ------------------------------------------------------------------
    # Schedule helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_schedule_with_warmup(
        optimizer: AdamW,
        num_warmup_steps: int,
        num_training_steps: int,
        min_lr_ratio: float = 0.1,
    ) -> LambdaLR:
        def lr_lambda(current_step: int) -> float:
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            progress = float(current_step - num_warmup_steps) / float(
                max(1, num_training_steps - num_warmup_steps)
            )
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return max(min_lr_ratio, cosine_decay)

        return LambdaLR(optimizer, lr_lambda)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full SFT training loop."""
        cfg = self.config
        print(
            f"[SFT] Starting training — "
            f"{len(self.train_dataset)} train samples, "
            f"{len(self.val_dataset)} val samples, "
            f"device={self.device}"
        )

        for epoch in range(cfg.num_epochs):
            self.model.train()
            running_loss = 0.0
            self.optimizer.zero_grad()

            pbar = tqdm(
                enumerate(self.train_loader),
                total=len(self.train_loader),
                desc=f"Epoch {epoch + 1}/{cfg.num_epochs}",
            )

            for step_in_epoch, batch in pbar:
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss / cfg.gradient_accumulation_steps
                loss.backward()

                running_loss += loss.item() * cfg.gradient_accumulation_steps

                # Gradient accumulation step
                if (step_in_epoch + 1) % cfg.gradient_accumulation_steps == 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), cfg.max_grad_norm
                    )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                    if self.global_step % cfg.logging_steps == 0:
                        avg_loss = running_loss / cfg.logging_steps
                        lr = self.scheduler.get_last_lr()[0]
                        pbar.set_postfix(
                            loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}", step=self.global_step
                        )
                        running_loss = 0.0

            # Validation at end of each epoch
            val_loss = self._evaluate()
            print(f"[SFT] Epoch {epoch + 1} val_loss={val_loss:.4f}")

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save(os.path.join(cfg.output_dir, "best"))

        # Always save the final checkpoint
        self._save(cfg.output_dir)
        print(f"[SFT] Training complete. Checkpoint saved to {cfg.output_dir}")

    def _evaluate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                total_loss += outputs.loss.item()
                n_batches += 1
        self.model.train()
        return total_loss / max(1, n_batches)

    def _save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
