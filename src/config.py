"""
Configuration dataclasses for the RLHF pipeline.
Supports loading from YAML files via load_from_yaml().
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


# ---------------------------------------------------------------------------
# SFT Configuration
# ---------------------------------------------------------------------------

@dataclass
class SFTConfig:
    """Configuration for Supervised Fine-Tuning stage."""

    # Model
    base_model_name: str = "gpt2"
    max_length: int = 512

    # Training
    num_epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True

    # Data
    data_path: str = "data/sft_data.jsonl"
    val_split: float = 0.05

    # Output
    output_dir: str = "checkpoints/sft"
    save_steps: int = 500
    logging_steps: int = 50

    # Device
    device: str = "cuda"

    def __post_init__(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)


# ---------------------------------------------------------------------------
# Reward Model Configuration
# ---------------------------------------------------------------------------

@dataclass
class RewardConfig:
    """Configuration for Reward Model training stage."""

    # Model
    base_model_name: str = "gpt2"
    sft_checkpoint: str = "checkpoints/sft"
    max_length: int = 512

    # Training
    num_epochs: int = 2
    batch_size: int = 8
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_steps: int = 50
    gradient_accumulation_steps: int = 2
    max_grad_norm: float = 1.0

    # Data
    data_path: str = "data/preference_data.jsonl"
    val_split: float = 0.1

    # Output
    output_dir: str = "checkpoints/reward"
    save_steps: int = 100
    logging_steps: int = 20

    # Device
    device: str = "cuda"

    def __post_init__(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)


# ---------------------------------------------------------------------------
# PPO Configuration
# ---------------------------------------------------------------------------

@dataclass
class PPOConfig:
    """Configuration for the PPO fine-tuning stage."""

    # Models
    sft_checkpoint: str = "checkpoints/sft"
    reward_checkpoint: str = "checkpoints/reward"
    max_length: int = 512
    max_new_tokens: int = 128

    # PPO hyperparameters
    ppo_epochs: int = 4          # inner epochs per rollout batch
    total_steps: int = 200       # number of rollout batches
    batch_size: int = 8
    mini_batch_size: int = 4
    clip_eps: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    kl_beta: float = 0.02

    # Optimisation
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # GAE
    gamma: float = 0.99
    lam: float = 0.95

    # Data
    prompts_path: str = "data/sample_prompts.txt"

    # Output
    output_dir: str = "checkpoints/ppo"
    save_steps: int = 50
    logging_steps: int = 10

    # Device
    device: str = "cuda"

    def __post_init__(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)


# ---------------------------------------------------------------------------
# Evaluation Configuration
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    """Configuration for the evaluation stage."""

    sft_checkpoint: str = "checkpoints/sft"
    reward_checkpoint: str = "checkpoints/reward"
    ppo_checkpoint: str = "checkpoints/ppo"
    prompts_path: str = "data/sample_prompts.txt"
    red_team_threshold: float = -1.0
    max_new_tokens: int = 128
    max_length: int = 512
    device: str = "cuda"
    batch_size: int = 4


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------

def load_from_yaml(path: str | Path) -> dict:
    """
    Load a YAML config file and return a dict that can be used to
    instantiate any of the config dataclasses.

    Usage example::

        raw = load_from_yaml("configs/sft.yaml")
        cfg = SFTConfig(**raw.get("sft", {}))
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw: dict = yaml.safe_load(fh) or {}

    return raw


def build_configs_from_yaml(path: str | Path) -> tuple[SFTConfig, RewardConfig, PPOConfig, EvalConfig]:
    """
    Convenience function: load YAML and build all four config objects.
    The YAML should have top-level keys 'sft', 'reward', 'ppo', 'eval'.
    Missing keys fall back to dataclass defaults.
    """
    raw = load_from_yaml(path)
    sft_cfg = SFTConfig(**raw.get("sft", {}))
    reward_cfg = RewardConfig(**raw.get("reward", {}))
    ppo_cfg = PPOConfig(**raw.get("ppo", {}))
    eval_cfg = EvalConfig(**raw.get("eval", {}))
    return sft_cfg, reward_cfg, ppo_cfg, eval_cfg
