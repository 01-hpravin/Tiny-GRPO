"""
config.py — GRPO Training Configuration
========================================
All hyperparameters and paths are defined here as a single dataclass so they
can be imported from every other module without circular dependencies.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GRPOConfig:
    # ── Model ──────────────────────────────────────────────────────────────────
    model_name: str = "allenai/OLMo-1B-0724-hf"
    """HuggingFace model identifier for OLMo-1B (July-2024 variant)."""

    # ── Dataset ────────────────────────────────────────────────────────────────
    dataset_name: str = "openai/gsm8k"
    dataset_config: str = "main"
    max_prompt_length: int = 256
    """Maximum number of tokens for the question prompt."""
    max_completion_length: int = 512
    """Maximum number of new tokens to generate per completion."""

    # ── GRPO core hyperparameters ───────────────────────────────────────────────
    group_size: int = 4
    """G — number of completions sampled per prompt."""

    kl_coeff: float = 0.04
    """β — KL divergence penalty coefficient (policy vs reference)."""

    clip_epsilon: float = 0.2
    """ε — PPO-style clipping range for the probability ratio."""

    normalize_advantages: bool = True
    """If True, advantages are normalised by group std (A_i = (r_i - μ) / σ)."""

    # ── Optimisation ───────────────────────────────────────────────────────────
    learning_rate: float = 1e-6
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    num_train_steps: int = 500
    """Total gradient-update steps (one step = one batch × G completions)."""

    batch_size: int = 4
    """Number of prompts per gradient-update step."""

    gradient_accumulation_steps: int = 1
    warmup_steps: int = 50

    # ── Generation ─────────────────────────────────────────────────────────────
    temperature: float = 0.8
    top_p: float = 0.95
    do_sample: bool = True

    # ── Evaluation ─────────────────────────────────────────────────────────────
    eval_steps: int = 100
    """Run evaluation on the GSM8K test split every N training steps."""
    eval_batch_size: int = 8
    num_eval_samples: int = 200
    """Number of GSM8K test examples to evaluate on (use -1 for all ~1319)."""

    # ── Logging & checkpointing ────────────────────────────────────────────────
    log_steps: int = 10
    save_steps: int = 200
    output_dir: str = "./outputs"
    run_name: str = "grpo_olmo1b_gsm8k"

    # ── Hardware ───────────────────────────────────────────────────────────────
    device: str = "auto"
    """'auto' selects CUDA if available, else CPU."""

    dtype: str = "bfloat16"
    """Weight dtype: 'float32', 'float16', or 'bfloat16'."""

    seed: int = 42

    # ── Prompt format ──────────────────────────────────────────────────────────
    system_prompt: str = (
        "You are a helpful math assistant. "
        "Solve the problem step by step and end your answer with '#### <number>'."
    )

    def __post_init__(self) -> None:
        import os
        os.makedirs(self.output_dir, exist_ok=True)
