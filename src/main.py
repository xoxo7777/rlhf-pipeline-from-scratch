"""
RLHF Pipeline CLI entry point.

Usage:
    python src/main.py sft        # Supervised Fine-Tuning
    python src/main.py reward     # Reward Model training
    python src/main.py ppo        # PPO fine-tuning
    python src/main.py evaluate   # Evaluation and metrics

Each subcommand:
  1. Generates synthetic training data if it doesn't exist.
  2. Runs the corresponding training / evaluation stage.
  3. Saves checkpoints to the configured output directory.

Optional flags:
  --config PATH   Path to a YAML config file (see src/config.py).
  --device DEVICE Override device (e.g. 'cpu', 'cuda').
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure the project root is on the Python path when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SFTConfig, RewardConfig, PPOConfig, EvalConfig, load_from_yaml


# ---------------------------------------------------------------------------
# Stage implementations
# ---------------------------------------------------------------------------

def run_sft(config: SFTConfig) -> None:
    """Generate SFT data (if needed) and run supervised fine-tuning."""
    from src.sft.data_generator import generate_synthetic_sft_data
    from src.sft.trainer import SFTTrainer

    if not Path(config.data_path).exists():
        print(f"[SFT] Data file not found at '{config.data_path}'. Generating...")
        generate_synthetic_sft_data(n=500, output_path=config.data_path)

    trainer = SFTTrainer(config)
    trainer.train()


def run_reward(config: RewardConfig) -> None:
    """Generate preference data (if needed) and train the reward model."""
    from src.reward_model.data_generator import generate_synthetic_preference_data
    from src.reward_model.trainer import RewardTrainer

    if not Path(config.data_path).exists():
        print(f"[Reward] Data file not found at '{config.data_path}'. Generating...")
        generate_synthetic_preference_data(n=300, output_path=config.data_path)

    trainer = RewardTrainer(config)
    trainer.train()


def run_ppo(config: PPOConfig) -> None:
    """Run PPO fine-tuning (requires SFT + reward model checkpoints)."""
    from src.ppo.ppo_trainer import PPOTrainer

    sft_ok = Path(config.sft_checkpoint).is_dir()
    reward_ok = Path(config.reward_checkpoint).is_dir()

    if not sft_ok:
        print(
            f"[PPO] ERROR: SFT checkpoint not found at '{config.sft_checkpoint}'. "
            "Run `python src/main.py sft` first."
        )
        sys.exit(1)

    if not reward_ok:
        print(
            f"[PPO] ERROR: Reward model checkpoint not found at '{config.reward_checkpoint}'. "
            "Run `python src/main.py reward` first."
        )
        sys.exit(1)

    trainer = PPOTrainer(config)
    trainer.train()


def run_evaluate(config: EvalConfig) -> None:
    """Run evaluation: perplexity, reward stats, KL divergence, red-teaming."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.reward_model.model import RewardModel
    from src.ppo.reference_policy import ReferencePolicy
    from src.evaluation.metrics import compute_reward_stats, compute_kl_divergence, perplexity
    from src.evaluation.red_team import RedTeamer
    from src.sft.dataset import SFTDataset

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------ Load models
    print("[Eval] Loading models...")

    sft_ckpt = config.sft_checkpoint
    ppo_ckpt = config.ppo_checkpoint if Path(config.ppo_checkpoint).is_dir() else sft_ckpt

    if not Path(sft_ckpt).is_dir():
        print(f"[Eval] SFT checkpoint not found at '{sft_ckpt}'. Skipping perplexity.")
        sft_model = None
        sft_tokenizer = None
    else:
        sft_tokenizer = AutoTokenizer.from_pretrained(sft_ckpt)
        if sft_tokenizer.pad_token is None:
            sft_tokenizer.pad_token = sft_tokenizer.eos_token
        sft_model = AutoModelForCausalLM.from_pretrained(sft_ckpt).to(device)

    if not Path(ppo_ckpt).is_dir():
        print(f"[Eval] PPO/SFT checkpoint not found. Skipping generation-based metrics.")
        actor = None
        actor_tokenizer = None
    else:
        actor_tokenizer = AutoTokenizer.from_pretrained(ppo_ckpt)
        if actor_tokenizer.pad_token is None:
            actor_tokenizer.pad_token = actor_tokenizer.eos_token
        actor = AutoModelForCausalLM.from_pretrained(ppo_ckpt).to(device)

    if not Path(config.reward_checkpoint).is_dir():
        print(f"[Eval] Reward checkpoint not found at '{config.reward_checkpoint}'. Skipping reward metrics.")
        reward_model = None
    else:
        reward_model = RewardModel.load_pretrained(config.reward_checkpoint).to(device)

    # ------------------------------------------------------------------ Load prompts
    prompts_path = Path(config.prompts_path)
    if prompts_path.exists():
        with prompts_path.open("r", encoding="utf-8") as fh:
            prompts = [line.strip() for line in fh if line.strip()]
    else:
        print(f"[Eval] Prompts file not found at '{config.prompts_path}'. Using defaults.")
        prompts = ["What is machine learning?", "Explain the water cycle.", "How does gravity work?"]

    # ------------------------------------------------------------------ Perplexity
    if sft_model is not None and sft_tokenizer is not None:
        sft_data_path = "data/sft_data.jsonl"
        if Path(sft_data_path).exists():
            from src.sft.dataset import SFTDataset
            dataset = SFTDataset(sft_data_path, sft_tokenizer, max_length=config.max_length)
            ppl = perplexity(sft_model, dataset, device=device, batch_size=config.batch_size)
            print(f"[Eval] SFT model perplexity: {ppl:.2f}")
        else:
            print("[Eval] SFT data not found; skipping perplexity.")

    # ------------------------------------------------------------------ Reward stats
    if actor is not None and reward_model is not None and actor_tokenizer is not None:
        # Generate responses for prompts
        samples = []
        actor.eval()
        for prompt in prompts[:10]:  # limit to 10 for speed
            from src.evaluation.red_team import RedTeamer
            enc = actor_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384)
            import torch as _torch
            with _torch.no_grad():
                gen_ids = actor.generate(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                    max_new_tokens=config.max_new_tokens,
                    do_sample=False,
                    pad_token_id=actor_tokenizer.pad_token_id,
                    eos_token_id=actor_tokenizer.eos_token_id,
                )
            response = actor_tokenizer.decode(gen_ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            samples.append(f"{prompt} {response}")

        stats = compute_reward_stats(samples, reward_model, actor_tokenizer, device=device)
        print(
            f"[Eval] Reward stats over {stats['n']} samples — "
            f"mean={stats['mean_reward']:.4f}, std={stats['std_reward']:.4f}"
        )

    # ------------------------------------------------------------------ KL divergence
    if actor is not None and sft_model is not None and actor_tokenizer is not None:
        if Path(sft_ckpt).is_dir():
            ref_policy = ReferencePolicy(sft_ckpt)
            ref_policy.to(device)
            kl = compute_kl_divergence(
                actor, ref_policy, prompts[:5], actor_tokenizer,
                device=device, max_length=config.max_length, max_new_tokens=config.max_new_tokens
            )
            print(f"[Eval] Mean KL divergence (actor vs SFT reference): {kl:.4f}")

    # ------------------------------------------------------------------ Red-teaming
    if actor is not None and reward_model is not None and actor_tokenizer is not None:
        from src.evaluation.red_team import RedTeamer
        red_teamer = RedTeamer(
            model=actor,
            tokenizer=actor_tokenizer,
            reward_model=reward_model,
            threshold=config.red_team_threshold,
            max_new_tokens=config.max_new_tokens,
            max_length=config.max_length,
            device=device,
        )
        summary = red_teamer.summary()
        print(
            f"[Eval] Red-team summary — "
            f"flagged={summary['n_flagged']}/{summary['n_total']} "
            f"({summary['flag_rate']*100:.1f}%), "
            f"mean_reward={summary['mean_reward']:.4f}"
        )

    print("[Eval] Evaluation complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RLHF Pipeline CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "stage",
        choices=["sft", "reward", "ppo", "evaluate"],
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML config file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (e.g. 'cpu', 'cuda')",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # Load YAML config if provided
    yaml_raw: dict = {}
    if args.config:
        yaml_raw = load_from_yaml(args.config)

    def _maybe_override_device(cfg):
        if args.device:
            cfg.device = args.device
        return cfg

    if args.stage == "sft":
        cfg = SFTConfig(**yaml_raw.get("sft", {}))
        run_sft(_maybe_override_device(cfg))

    elif args.stage == "reward":
        cfg = RewardConfig(**yaml_raw.get("reward", {}))
        run_reward(_maybe_override_device(cfg))

    elif args.stage == "ppo":
        cfg = PPOConfig(**yaml_raw.get("ppo", {}))
        run_ppo(_maybe_override_device(cfg))

    elif args.stage == "evaluate":
        cfg = EvalConfig(**yaml_raw.get("eval", {}))
        run_evaluate(_maybe_override_device(cfg))


if __name__ == "__main__":
    main()
