"""
evaluate.py — GSM8K Evaluation
================================
Greedy-decodes one completion per prompt and measures exact-match accuracy
against the gold GSM8K answers.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase

from config import GRPOConfig
from dataset import build_eval_dataloader, extract_gsm8k_answer, answers_match

logger = logging.getLogger(__name__)


def evaluate(
    model: AutoModelForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    config: GRPOConfig,
    device: torch.device,
    step: int = 0,
) -> Dict[str, float]:
    """
    Run greedy-decoding evaluation on the GSM8K test split.

    Returns
    -------
    metrics : dict with keys
        'accuracy'         — fraction of examples answered correctly
        'format_rate'      — fraction of examples with correct '####' format
        'total_examples'   — number of examples evaluated
    """
    eval_loader = build_eval_dataloader(config, tokenizer)

    model.eval()
    correct = 0
    formatted = 0
    total = 0
    wrong_examples: List[Dict] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(eval_loader):
            input_ids      = batch["input_ids"].to(device)       # (B, Lp)
            attention_mask = batch["attention_mask"].to(device)  # (B, Lp)
            gold_answers   = batch["gold_answers"]               # list[str]

            # Greedy decoding (temperature=1, do_sample=False)
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=config.max_completion_length,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )  # (B, Lp + Lc)

            Lp = input_ids.shape[1]

            for i, gold in enumerate(gold_answers):
                comp_tokens = generated[i, Lp:]
                non_pad = comp_tokens != tokenizer.pad_token_id
                comp_tokens = comp_tokens[non_pad]
                completion = tokenizer.decode(comp_tokens, skip_special_tokens=True)

                pred = extract_gsm8k_answer(completion)
                is_correct = answers_match(pred, gold)
                has_format = pred is not None

                if is_correct:
                    correct += 1
                if has_format:
                    formatted += 1
                total += 1

                if not is_correct and len(wrong_examples) < 3:
                    wrong_examples.append(
                        {
                            "gold": gold,
                            "pred": pred,
                            "completion_snippet": completion[:200],
                        }
                    )

    accuracy = correct / max(total, 1)
    format_rate = formatted / max(total, 1)

    logger.info(
        "[Step %d] Eval on %d examples | Accuracy: %.3f | Format rate: %.3f",
        step,
        total,
        accuracy,
        format_rate,
    )

    if wrong_examples:
        logger.debug("Sample wrong predictions:")
        for ex in wrong_examples:
            logger.debug("  gold=%s | pred=%s | snippet: %s", ex["gold"], ex["pred"], ex["completion_snippet"])

    model.train()

    return {
        "accuracy": accuracy,
        "format_rate": format_rate,
        "total_examples": total,
    }
