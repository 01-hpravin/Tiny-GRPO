"""
generate.py — Completion Generation Utilities
==============================================
Handles the sampling of G completions per prompt that feeds into GRPO's
group-relative advantage computation.

For each prompt we generate `config.group_size` independent completions via
temperature-scaled sampling.  We also record the sequence-level log-probability
under the *current* (old) policy, which becomes `π_θ_old` in the GRPO ratio.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase

from config import GRPOConfig

logger = logging.getLogger(__name__)


def generate_group_completions(
    model: AutoModelForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    prompt_input_ids: torch.Tensor,      # (B, Lp)
    prompt_attention_mask: torch.Tensor, # (B, Lp)
    config: GRPOConfig,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Generate G completions for each of the B prompts in the batch.

    The model is run in *inference mode* to collect the old-policy samples.
    Log-probabilities are computed after generation so they are consistent with
    the sequence we will later feed back through the trainable forward pass.

    Returns
    -------
    A dictionary with keys:

    input_ids       : (B*G, Lp + Lc)  — full sequences (prompt + completion)
    attention_mask  : (B*G, Lp + Lc)
    completion_mask : (B*G, Lp + Lc)  — 1 only at completion token positions
    old_log_probs   : (B*G,)          — sequence log-probs under π_old
    completions_text: list[str]        — B*G decoded completion strings
    prompt_lengths  : list[int]        — B prompt lengths (for reconstruction)
    group_ids       : (B*G,)          — which prompt index [0, B) each row belongs to
    """
    B = prompt_input_ids.shape[0]
    G = config.group_size

    # ── Repeat each prompt G times → (B*G, Lp) ────────────────────────────────
    # interleave: [p0, p0, ..., p1, p1, ..., p_{B-1}, ...]
    rep_input_ids = prompt_input_ids.repeat_interleave(G, dim=0)         # (B*G, Lp)
    rep_attn_mask = prompt_attention_mask.repeat_interleave(G, dim=0)    # (B*G, Lp)
    prompt_lengths = prompt_attention_mask.sum(dim=1).tolist()           # [int]*B

    # ── Generate ───────────────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        generated = model.generate(
            input_ids=rep_input_ids,
            attention_mask=rep_attn_mask,
            max_new_tokens=config.max_completion_length,
            do_sample=config.do_sample,
            temperature=config.temperature,
            top_p=config.top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    # generated : (B*G, Lp + Lc)  — the new tokens are appended after the prompt

    Lp = rep_input_ids.shape[1]

    # ── Build completion mask ─────────────────────────────────────────────────
    # 1 at new token positions, 0 at prompt and padding positions.
    L_full = generated.shape[1]
    completion_mask = torch.zeros(B * G, L_full, dtype=torch.long, device=device)
    for i in range(B * G):
        # Find where the generated sequence ends (first pad after prompt)
        gen_seq = generated[i]
        # Completion tokens start right after the prompt
        comp_start = Lp
        # Find first pad token in the completion
        comp_tokens = gen_seq[comp_start:]
        # Mark up to (but not including) the first pad as completion
        non_pad = (comp_tokens != tokenizer.pad_token_id).long()
        end = non_pad.sum().item()
        completion_mask[i, comp_start: comp_start + int(end)] = 1

    # ── Attention mask for the full sequence ───────────────────────────────────
    # Prompt mask + completion mask (treat pad tokens as 0)
    full_attn_mask = (generated != tokenizer.pad_token_id).long()

    # ── Per-token log-probs under the current (old) policy ────────────────────
    with torch.no_grad():
        outputs = model(
            input_ids=generated,
            attention_mask=full_attn_mask,
        )
    logits = outputs.logits                       # (B*G, L, V)
    shift_logits = logits[:, :-1, :]             # (B*G, L-1, V)
    shift_labels = generated[:, 1:]              # (B*G, L-1)
    shift_comp   = completion_mask[:, 1:].float() # (B*G, L-1)

    token_logprobs = F.log_softmax(shift_logits, dim=-1).gather(
        dim=2, index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)                                # (B*G, L-1)

    # Sequence log-prob = sum over completion tokens
    old_log_probs = (token_logprobs * shift_comp).sum(dim=1)  # (B*G,)

    # ── Decode completion texts ────────────────────────────────────────────────
    completions_text: List[str] = []
    for i in range(B * G):
        comp_tokens = generated[i, Lp:]
        # Remove padding
        non_pad_mask = (comp_tokens != tokenizer.pad_token_id)
        comp_tokens = comp_tokens[non_pad_mask]
        text = tokenizer.decode(comp_tokens, skip_special_tokens=True)
        completions_text.append(text)

    # ── Group IDs ─────────────────────────────────────────────────────────────
    group_ids = torch.arange(B, device=device).repeat_interleave(G)  # (B*G,)

    model.train()

    return {
        "input_ids": generated,               # (B*G, L)
        "attention_mask": full_attn_mask,     # (B*G, L)
        "completion_mask": completion_mask,   # (B*G, L)
        "old_log_probs": old_log_probs,       # (B*G,)
        "completions_text": completions_text, # list[str]
        "prompt_lengths": prompt_lengths,     # list[int]
        "group_ids": group_ids,               # (B*G,)
    }
