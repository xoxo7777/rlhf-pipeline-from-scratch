"""
FastAPI application for the RLHF pipeline.

Endpoints:
  POST /generate
      Body: {"prompt": str, "stage": "sft" | "rlhf", "max_new_tokens": int}
      Response: {"response": str, "reward_score": float, "stage": str}

  GET /training/status
      Response: {"status": str, "checkpoints": dict}

  GET /metrics
      Response: {"reward_stats": dict, "model_info": dict}

Models are loaded lazily on first request to avoid slow startup.
Checkpoint paths are configured via environment variables:
  SFT_CHECKPOINT    (default: checkpoints/sft)
  REWARD_CHECKPOINT (default: checkpoints/reward)
  PPO_CHECKPOINT    (default: checkpoints/ppo)
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Literal, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from src.reward_model.model import RewardModel

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Input prompt text")
    stage: Literal["sft", "rlhf"] = Field(
        default="rlhf", description="Which model stage to use for generation"
    )
    max_new_tokens: int = Field(default=128, ge=1, le=512)


class GenerateResponse(BaseModel):
    response: str
    reward_score: float
    stage: str


class TrainingStatus(BaseModel):
    status: str
    checkpoints: Dict[str, bool]


class MetricsResponse(BaseModel):
    reward_stats: Dict[str, float]
    model_info: Dict[str, str]


# ---------------------------------------------------------------------------
# Application state (loaded lazily)
# ---------------------------------------------------------------------------

class AppState:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.sft_checkpoint = os.environ.get("SFT_CHECKPOINT", "checkpoints/sft")
        self.reward_checkpoint = os.environ.get("REWARD_CHECKPOINT", "checkpoints/reward")
        self.ppo_checkpoint = os.environ.get("PPO_CHECKPOINT", "checkpoints/ppo")

        # Lazy-loaded models
        self._sft_model: Optional[AutoModelForCausalLM] = None
        self._rlhf_model: Optional[AutoModelForCausalLM] = None
        self._tokenizer_sft: Optional[PreTrainedTokenizerBase] = None
        self._tokenizer_rlhf: Optional[PreTrainedTokenizerBase] = None
        self._reward_model: Optional[RewardModel] = None

        # Track which checkpoints exist
        self._checkpoints_loaded: bool = False

    def _resolve_checkpoint(self, path: str) -> Optional[str]:
        """Return path if it exists as a directory, else None."""
        return path if Path(path).is_dir() else None

    def get_sft_model(self):
        if self._sft_model is None:
            ckpt = self._resolve_checkpoint(self.sft_checkpoint)
            if ckpt is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"SFT checkpoint not found at '{self.sft_checkpoint}'. Run `python src/main.py sft` first.",
                )
            self._sft_model = AutoModelForCausalLM.from_pretrained(ckpt).to(self.device)
            self._sft_model.eval()
            self._tokenizer_sft = AutoTokenizer.from_pretrained(ckpt)
            if self._tokenizer_sft.pad_token is None:
                self._tokenizer_sft.pad_token = self._tokenizer_sft.eos_token
        return self._sft_model, self._tokenizer_sft

    def get_rlhf_model(self):
        if self._rlhf_model is None:
            # Prefer PPO checkpoint; fall back to SFT
            ckpt = self._resolve_checkpoint(self.ppo_checkpoint)
            if ckpt is None:
                ckpt = self._resolve_checkpoint(self.sft_checkpoint)
            if ckpt is None:
                raise HTTPException(
                    status_code=503,
                    detail="No RLHF or SFT checkpoint found. Train the pipeline first.",
                )
            self._rlhf_model = AutoModelForCausalLM.from_pretrained(ckpt).to(self.device)
            self._rlhf_model.eval()
            self._tokenizer_rlhf = AutoTokenizer.from_pretrained(ckpt)
            if self._tokenizer_rlhf.pad_token is None:
                self._tokenizer_rlhf.pad_token = self._tokenizer_rlhf.eos_token
        return self._rlhf_model, self._tokenizer_rlhf

    def get_reward_model(self) -> RewardModel:
        if self._reward_model is None:
            ckpt = self._resolve_checkpoint(self.reward_checkpoint)
            if ckpt is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"Reward model checkpoint not found at '{self.reward_checkpoint}'. Run `python src/main.py reward` first.",
                )
            self._reward_model = RewardModel.load_pretrained(ckpt).to(self.device)
            self._reward_model.eval()
        return self._reward_model

    def checkpoint_status(self) -> Dict[str, bool]:
        return {
            "sft": Path(self.sft_checkpoint).is_dir(),
            "reward": Path(self.reward_checkpoint).is_dir(),
            "ppo": Path(self.ppo_checkpoint).is_dir(),
        }


# ---------------------------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------------------------

_state: AppState = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: warm up by checking paths (not loading models)
    print("[API] RLHF Pipeline API starting up...")
    print(f"[API] Device: {_state.device}")
    print(f"[API] SFT checkpoint: {_state.sft_checkpoint}")
    print(f"[API] Reward checkpoint: {_state.reward_checkpoint}")
    print(f"[API] PPO checkpoint: {_state.ppo_checkpoint}")
    yield
    # Shutdown cleanup
    print("[API] Shutting down.")


app = FastAPI(
    title="RLHF Pipeline API",
    description="Inference and monitoring API for the RLHF pipeline (SFT → Reward → PPO).",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Helper: generate text
# ---------------------------------------------------------------------------

def _generate_text(model, tokenizer, prompt: str, max_new_tokens: int, device: torch.device) -> str:
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512 - max_new_tokens,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    response_ids = gen_ids[0, input_ids.shape[1]:]
    return tokenizer.decode(response_ids, skip_special_tokens=True)


def _score_text(reward_model: RewardModel, tokenizer, prompt: str, response: str, device: torch.device) -> float:
    text = f"{prompt} {response}"
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding="max_length",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    with torch.no_grad():
        score = reward_model(input_ids, attention_mask).item()
    return score


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest) -> GenerateResponse:
    """
    Generate a response for the given prompt using the specified stage model.

    - stage='sft'  : uses the SFT fine-tuned model
    - stage='rlhf' : uses the PPO fine-tuned model (falls back to SFT if not available)
    """
    if request.stage == "sft":
        model, tokenizer = _state.get_sft_model()
    else:
        model, tokenizer = _state.get_rlhf_model()

    response_text = _generate_text(
        model, tokenizer, request.prompt, request.max_new_tokens, _state.device
    )

    # Score with reward model (best-effort; return 0.0 if not loaded)
    reward_score = 0.0
    try:
        reward_model = _state.get_reward_model()
        reward_score = _score_text(
            reward_model, tokenizer, request.prompt, response_text, _state.device
        )
    except HTTPException:
        pass  # reward model not trained yet

    return GenerateResponse(
        response=response_text,
        reward_score=reward_score,
        stage=request.stage,
    )


@app.get("/training/status", response_model=TrainingStatus)
async def training_status() -> TrainingStatus:
    """Return which pipeline stages have been trained (i.e. checkpoints exist)."""
    ckpt_status = _state.checkpoint_status()
    if all(ckpt_status.values()):
        status = "complete"
    elif any(ckpt_status.values()):
        trained = [k for k, v in ckpt_status.items() if v]
        status = f"partial ({', '.join(trained)} trained)"
    else:
        status = "not_started"

    return TrainingStatus(status=status, checkpoints=ckpt_status)


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics() -> MetricsResponse:
    """
    Return aggregate metrics over a small set of sample prompts.
    Requires the reward model checkpoint to exist.
    """
    sample_prompts_path = Path("data/sample_prompts.txt")
    if not sample_prompts_path.exists():
        raise HTTPException(status_code=404, detail="data/sample_prompts.txt not found.")

    with sample_prompts_path.open("r", encoding="utf-8") as fh:
        prompts = [line.strip() for line in fh if line.strip()][:5]  # limit to 5

    # Load RLHF model and reward model
    model, tokenizer = _state.get_rlhf_model()
    reward_model = _state.get_reward_model()

    scores = []
    for prompt in prompts:
        response = _generate_text(model, tokenizer, prompt, 64, _state.device)
        score = _score_text(reward_model, tokenizer, prompt, response, _state.device)
        scores.append(score)

    if scores:
        mean_reward = sum(scores) / len(scores)
        std_reward = (sum((s - mean_reward) ** 2 for s in scores) / len(scores)) ** 0.5
    else:
        mean_reward = std_reward = 0.0

    return MetricsResponse(
        reward_stats={
            "mean": mean_reward,
            "std": std_reward,
            "n_samples": float(len(scores)),
        },
        model_info={
            "sft_checkpoint": _state.sft_checkpoint,
            "ppo_checkpoint": _state.ppo_checkpoint,
            "reward_checkpoint": _state.reward_checkpoint,
            "device": str(_state.device),
        },
    )


@app.get("/health")
async def health() -> dict:
    """Simple health check endpoint."""
    return {"status": "ok", "checkpoints": _state.checkpoint_status()}
