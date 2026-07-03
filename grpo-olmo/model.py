"""
model.py — Model & Tokenizer Loading Utilities
===============================================
Loads OLMo-1B from HuggingFace, pins a frozen reference copy for KL
divergence, and exposes helpers for computing per-token log-probabilities.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional
import logging

from config import GRPOConfig

logger = logging.getLogger(__name__)


def get_dtype(dtype_str: str) -> torch.dtype:
    """Convert a string dtype name to a torch.dtype."""
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unknown dtype '{dtype_str}'. Choose from {list(mapping)}")
    return mapping[dtype_str]


def get_device(device_str: str) -> torch.device:
    """Resolve 'auto' to the best available device."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def load_model_and_tokenizer(config: GRPOConfig):
    """
    Load the policy model and its tokeniser from HuggingFace.

    Returns
    -------
    model      : AutoModelForCausalLM (trainable)
    tokenizer  : AutoTokenizer
    device     : torch.device
    """
    device = get_device(config.device)
    dtype = get_dtype(config.dtype)

    logger.info("Loading tokenizer from '%s' …", config.model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=True,
    )
    # OLMo does not always have a dedicated pad token; reuse EOS.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info("Loading policy model from '%s' (dtype=%s) …", config.model_name, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model = model.to(device)
    model.train()

    logger.info(
        "Policy model loaded. Parameters: %s M",
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}",
    )
    return model, tokenizer, device


def load_reference_model(config: GRPOConfig, device: torch.device):
    """
    Load a *frozen* copy of the model that acts as the reference policy π_ref
    for the KL-divergence penalty term.

    The reference model shares the same weights as the freshly-loaded
    checkpoint but is never updated.
    """
    dtype = get_dtype(config.dtype)

    logger.info("Loading frozen reference model …")
    ref_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    ref_model = ref_model.to(device)
    ref_model.eval()
    # Freeze all parameters — the reference model is never trained.
    for param in ref_model.parameters():
        param.requires_grad_(False)

    logger.info("Reference model loaded and frozen.")
    return ref_model


# ─── Log-probability helpers ──────────────────────────────────────────────────


def compute_logprobs(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,         # (B, L)
    attention_mask: torch.Tensor,    # (B, L)
    completion_mask: torch.Tensor,   # (B, L) — 1 where completion tokens are
) -> torch.Tensor:
    """
    Compute the sum of per-token log-probabilities over the *completion* tokens
    for each sequence in the batch.

    The model receives the full (prompt + completion) sequence but we only
    aggregate log-probs at completion positions.

    Parameters
    ----------
    model          : causal LM (policy or reference)
    input_ids      : (B, L) — prompt + completion token ids
    attention_mask : (B, L) — 1 for real tokens, 0 for padding
    completion_mask: (B, L) — 1 for completion tokens, 0 otherwise

    Returns
    -------
    log_probs : (B,) — sum of per-token log-probs for each completion
    """
    with torch.no_grad() if not model.training else torch.enable_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
    logits = outputs.logits  # (B, L, V)

    # Shift: predict token t from context [0..t-1]
    shift_logits = logits[:, :-1, :]           # (B, L-1, V)
    shift_labels = input_ids[:, 1:]            # (B, L-1)
    shift_comp   = completion_mask[:, 1:]      # (B, L-1)

    # Per-token log-probabilities
    log_probs_all = F.log_softmax(shift_logits, dim=-1)           # (B, L-1, V)
    token_logprobs = log_probs_all.gather(
        dim=2,
        index=shift_labels.unsqueeze(-1),
    ).squeeze(-1)                                                   # (B, L-1)

    # Mask out prompt positions and aggregate over completion tokens
    masked_logprobs = token_logprobs * shift_comp.float()
    return masked_logprobs.sum(dim=-1)                              # (B,)


def compute_per_token_logprobs(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Return per-token log-probabilities for the whole sequence (shifted).

    Returns
    -------
    token_logprobs : (B, L-1)
    """
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits                                # (B, L, V)
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    log_probs_all = F.log_softmax(shift_logits, dim=-1)
    token_logprobs = log_probs_all.gather(
        dim=2, index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)
    return token_logprobs                                  # (B, L-1)
