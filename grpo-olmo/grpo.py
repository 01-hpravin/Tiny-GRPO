"""
grpo.py — Core GRPO Algorithm
==============================
Implements the Group Relative Policy Optimization objective from scratch
in pure PyTorch.

Reference:
  DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.
  Sheng et al., 2024.  https://arxiv.org/abs/2402.03300

Algorithm overview
------------------
For each step:
  1. Sample G completions per prompt from the *old* (current) policy.
  2. Score each completion with the reward function → r_i.
  3. Compute group-relative advantages:
         A_i = (r_i - mean(r)) / (std(r) + eps)   [if normalize_advantages]
  4. Compute the GRPO loss for each (prompt, completion) pair:
         ratio_i   = exp(log π_θ(o_i | q)  −  log π_θ_old(o_i | q))
         clipped_i = clip(ratio_i, 1−ε, 1+ε)
         pg_loss_i = −min(ratio_i · A_i, clipped_i · A_i)
  5. Add KL divergence penalty:
         kl_i = KL(π_θ(· | q, o_i) ‖ π_ref(· | q, o_i))
              ≈ exp(log π_ref − log π_θ) − (log π_ref − log π_θ) − 1   (unbiased)
         total_loss_i = pg_loss_i + β · kl_i
  6. Average over all tokens, completions, and prompts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase

from config import GRPOConfig

logger = logging.getLogger(__name__)

_EPS = 1e-8   # small constant to avoid division by zero


# ─── Advantage computation ────────────────────────────────────────────────────


def compute_advantages(
    rewards: torch.Tensor,   # (B, G)
    normalize: bool = True,
    eps: float = _EPS,
) -> torch.Tensor:
    """
    Compute group-relative advantages.

    For each prompt (row), the advantages are computed as:
        A_i = (r_i - mean_group) / (std_group + eps)   if normalize
        A_i =  r_i - mean_group                        otherwise

    Parameters
    ----------
    rewards   : (B, G) float tensor of rewards for B prompts × G completions
    normalize : whether to divide by the within-group standard deviation
    eps       : numerical stability constant

    Returns
    -------
    advantages : (B, G) float tensor
    """
    mean = rewards.mean(dim=1, keepdim=True)  # (B, 1)
    advantages = rewards - mean
    if normalize:
        std = rewards.std(dim=1, keepdim=True)  # (B, 1)
        advantages = advantages / (std + eps)
    return advantages  # (B, G)


# ─── KL divergence ────────────────────────────────────────────────────────────


def compute_kl_divergence(
    policy_log_probs: torch.Tensor,   # (N, L-1) per-token logprobs under π_θ
    ref_log_probs: torch.Tensor,      # (N, L-1) per-token logprobs under π_ref
    completion_mask: torch.Tensor,    # (N, L-1) 1 at completion positions
) -> torch.Tensor:
    """
    Compute per-sequence KL divergence KL(π_θ ‖ π_ref) using the
    unbiased approximation:

        KL ≈ exp(log π_ref − log π_θ) − (log π_ref − log π_θ) − 1

    This is numerically stable and avoids computing the full vocabulary
    distributions.

    Parameters
    ----------
    policy_log_probs : (N, L-1) — token log-probs under the policy (trainable)
    ref_log_probs    : (N, L-1) — token log-probs under the frozen reference
    completion_mask  : (N, L-1) — 1 for completion tokens only

    Returns
    -------
    kl : (N,) — mean KL across completion tokens for each sequence
    """
    log_ratio = ref_log_probs - policy_log_probs          # log(π_ref / π_θ)
    kl_per_token = torch.exp(log_ratio) - log_ratio - 1  # unbiased KL approx

    # Mask out prompt positions; average over completion tokens
    mask = completion_mask.float()
    token_count = mask.sum(dim=1).clamp(min=1.0)
    kl = (kl_per_token * mask).sum(dim=1) / token_count
    return kl  # (N,)


# ─── GRPO loss ────────────────────────────────────────────────────────────────


@dataclass
class GRPOLossOutput:
    """Named container for all loss components (useful for logging)."""
    total_loss: torch.Tensor
    policy_loss: torch.Tensor
    kl_loss: torch.Tensor
    mean_reward: float
    mean_advantage: float
    mean_kl: float
    clip_fraction: float


def grpo_loss(
    policy_model: AutoModelForCausalLM,
    ref_model: AutoModelForCausalLM,
    input_ids: torch.Tensor,        # (N, L)   — N = B*G flattened
    attention_mask: torch.Tensor,   # (N, L)
    completion_mask: torch.Tensor,  # (N, L)   — 1 at completion tokens
    old_log_probs: torch.Tensor,    # (N,)     — sequence log-probs under π_old
    advantages: torch.Tensor,       # (N,)     — group-relative advantages
    config: GRPOConfig,
) -> GRPOLossOutput:
    """
    Compute the GRPO loss for a flattened batch of N = B×G sequences.

    Steps
    -----
    1. Forward pass through policy → per-token log-probs.
    2. Forward pass through reference (no grad) → per-token log-probs.
    3. Compute sequence-level log-prob ratio (current vs old policy).
    4. PPO-style clipped policy-gradient loss.
    5. KL divergence penalty.
    6. Total loss = policy_loss + β · kl_loss.
    """
    # ── 1. Policy log-probs (differentiable) ─────────────────────────────────
    policy_outputs = policy_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    policy_logits = policy_outputs.logits  # (N, L, V)

    # Shift for next-token prediction
    shift_logits = policy_logits[:, :-1, :]      # (N, L-1, V)
    shift_labels = input_ids[:, 1:]               # (N, L-1)
    shift_mask   = completion_mask[:, 1:].float() # (N, L-1)

    policy_token_logprobs = F.log_softmax(shift_logits, dim=-1).gather(
        dim=2, index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)  # (N, L-1)

    # Sequence-level log-prob = sum of per-token log-probs over completion
    token_count = shift_mask.sum(dim=1).clamp(min=1.0)  # (N,)
    policy_seq_logprobs = (policy_token_logprobs * shift_mask).sum(dim=1)  # (N,)

    # ── 2. Reference log-probs (no grad) ─────────────────────────────────────
    with torch.no_grad():
        ref_outputs = ref_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
    ref_logits = ref_outputs.logits[:, :-1, :]            # (N, L-1, V)
    ref_token_logprobs = F.log_softmax(ref_logits, dim=-1).gather(
        dim=2, index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)  # (N, L-1)

    # ── 3. Probability ratio ──────────────────────────────────────────────────
    log_ratio = policy_seq_logprobs - old_log_probs  # log(π_θ / π_old)
    ratio = torch.exp(log_ratio)                     # π_θ / π_old

    # ── 4. Clipped policy-gradient loss ──────────────────────────────────────
    clipped_ratio = torch.clamp(
        ratio,
        1.0 - config.clip_epsilon,
        1.0 + config.clip_epsilon,
    )
    # Negative because we minimise the loss
    pg_loss_per_sample = -torch.min(
        ratio * advantages,
        clipped_ratio * advantages,
    )  # (N,)

    # Clip fraction (diagnostic)
    clip_fraction = (
        (ratio < 1.0 - config.clip_epsilon) | (ratio > 1.0 + config.clip_epsilon)
    ).float().mean().item()

    # ── 5. KL divergence penalty ──────────────────────────────────────────────
    kl = compute_kl_divergence(
        policy_log_probs=policy_token_logprobs,
        ref_log_probs=ref_token_logprobs,
        completion_mask=shift_mask,
    )  # (N,)

    # ── 6. Total loss ─────────────────────────────────────────────────────────
    policy_loss = pg_loss_per_sample.mean()
    kl_loss = kl.mean()
    total_loss = policy_loss + config.kl_coeff * kl_loss

    return GRPOLossOutput(
        total_loss=total_loss,
        policy_loss=policy_loss,
        kl_loss=kl_loss,
        mean_reward=float("nan"),        # filled in by the trainer
        mean_advantage=advantages.mean().item(),
        mean_kl=kl_loss.item(),
        clip_fraction=clip_fraction,
    )
