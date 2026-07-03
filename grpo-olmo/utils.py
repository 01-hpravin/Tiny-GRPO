"""
utils.py — Shared Utilities
=============================
Miscellaneous helpers used across the project:
  - Reproducibility seeding
  - Logging configuration
  - GPU memory reporting
  - Simple sanity-check runner
"""

from __future__ import annotations

import logging
import os
import random
import sys
from typing import Optional

import torch


# ─── Logging ─────────────────────────────────────────────────────────────────


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """
    Configure root logger with a consistent format.

    Parameters
    ----------
    level    : logging level string ('DEBUG', 'INFO', 'WARNING', etc.)
    log_file : optional path to write logs to in addition to stdout
    """
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
    )
    # Suppress overly verbose third-party loggers
    for noisy in ("transformers", "datasets", "tokenizers", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ─── Reproducibility ─────────────────────────────────────────────────────────


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── GPU utilities ────────────────────────────────────────────────────────────


def gpu_memory_summary(device: Optional[torch.device] = None) -> str:
    """Return a human-readable GPU memory usage string (or 'CPU only')."""
    if not torch.cuda.is_available():
        return "CPU only"
    dev = device if device is not None else torch.device("cuda")
    allocated = torch.cuda.memory_allocated(dev) / 1024 ** 3
    reserved  = torch.cuda.memory_reserved(dev)  / 1024 ** 3
    total     = torch.cuda.get_device_properties(dev).total_memory / 1024 ** 3
    return (
        f"GPU mem: {allocated:.2f}GiB allocated / "
        f"{reserved:.2f}GiB reserved / "
        f"{total:.2f}GiB total"
    )


def count_parameters(model: torch.nn.Module) -> str:
    """Return a formatted string with trainable and total parameter counts."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return (
        f"Params: {trainable / 1e6:.1f}M trainable / {total / 1e6:.1f}M total"
    )


# ─── Sanity checks ────────────────────────────────────────────────────────────


def run_sanity_check(
    model,
    tokenizer,
    config,
    device: torch.device,
) -> None:
    """
    Quick smoke-test: generate one completion for a dummy math prompt.

    Prints the generated text so the user can visually verify that the
    model/tokenizer are loaded correctly before launching the full training run.
    """
    logger = logging.getLogger(__name__)
    prompt = (
        f"<|system|>\n{config.system_prompt}\n"
        "<|user|>\nWhat is 12 + 7?\n<|assistant|>\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    model.eval()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_text = tokenizer.decode(
        out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    model.train()

    logger.info("── Sanity-check completion ──")
    logger.info("Prompt : 'What is 12 + 7?'")
    logger.info("Response: %s", generated_text)
    logger.info("────────────────────────────")
