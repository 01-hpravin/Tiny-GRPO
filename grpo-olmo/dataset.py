"""
dataset.py — GSM8K Dataset Loading & Preprocessing
====================================================
Loads the GSM8K dataset from HuggingFace, formats prompts, and provides
DataLoaders for both training and evaluation splits.

GSM8K answer format:
  Each "answer" field contains a chain-of-thought ending with  '#### <number>'.
  The numeric answer is extracted from after '####'.
"""

from __future__ import annotations

import re
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

from config import GRPOConfig

logger = logging.getLogger(__name__)

# ─── Answer extraction ────────────────────────────────────────────────────────

_ANSWER_PATTERN = re.compile(r"####\s*([\d,]+(?:\.\d+)?)")


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """
    Extract the numeric answer that follows '####' in a GSM8K-formatted string.

    Strips commas (e.g. '1,000' → '1000') for robust comparison.

    Returns the extracted string or None if the pattern is not found.
    """
    match = _ANSWER_PATTERN.search(text)
    if match:
        return match.group(1).replace(",", "").strip()
    return None


def normalize_number(s: str) -> Optional[float]:
    """Try to parse *s* as a float; return None on failure."""
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def answers_match(pred: Optional[str], gold: str) -> bool:
    """
    Return True if predicted answer equals the gold answer.

    Comparison is done numerically when possible, otherwise as strings.
    """
    if pred is None:
        return False
    gold_clean = gold.replace(",", "").strip()
    pred_clean = pred.replace(",", "").strip()

    # Try numeric comparison
    pred_num = normalize_number(pred_clean)
    gold_num = normalize_number(gold_clean)
    if pred_num is not None and gold_num is not None:
        return abs(pred_num - gold_num) < 1e-6
    return pred_clean == gold_clean


# ─── Prompt formatting ────────────────────────────────────────────────────────


def format_prompt(question: str, system_prompt: str) -> str:
    """
    Wrap a GSM8K question in a minimal instruction-following template.

    The model is expected to produce a chain-of-thought solution ending with
    '#### <number>'.
    """
    return (
        f"<|system|>\n{system_prompt}\n"
        f"<|user|>\n{question}\n"
        f"<|assistant|>\n"
    )


# ─── Dataset classes ──────────────────────────────────────────────────────────


class GSM8KDataset(Dataset):
    """Wraps the HuggingFace GSM8K split into a PyTorch Dataset."""

    def __init__(
        self,
        split: str,
        config: GRPOConfig,
        tokenizer: PreTrainedTokenizerBase,
        max_samples: Optional[int] = None,
    ) -> None:
        raw = load_dataset(
            config.dataset_name,
            config.dataset_config,
            split=split,
        )
        if max_samples is not None and max_samples > 0:
            raw = raw.select(range(min(max_samples, len(raw))))

        self.config = config
        self.tokenizer = tokenizer
        self.data: List[Dict[str, Any]] = []

        for example in raw:
            question = example["question"]
            answer_text = example["answer"]
            gold_answer = extract_gsm8k_answer(answer_text)
            if gold_answer is None:
                logger.warning("Could not parse gold answer from: %s", answer_text[:80])
                continue
            prompt = format_prompt(question, config.system_prompt)
            self.data.append(
                {
                    "prompt": prompt,
                    "gold_answer": gold_answer,
                    "question": question,
                    "full_answer": answer_text,
                }
            )

        logger.info("Loaded %d examples from GSM8K '%s' split.", len(self.data), split)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.data[idx]


# ─── Collation ────────────────────────────────────────────────────────────────


class GSM8KCollator:
    """
    Tokenises and left-pads a batch of prompts so the model can generate
    completions with consistent alignment.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_prompt_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompts = [item["prompt"] for item in batch]
        gold_answers = [item["gold_answer"] for item in batch]
        questions = [item["question"] for item in batch]

        # Tokenize with left-padding so generation starts from the same position
        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        tokenized = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_prompt_length,
        )
        self.tokenizer.padding_side = original_padding_side

        return {
            "input_ids": tokenized["input_ids"],             # (B, Lp)
            "attention_mask": tokenized["attention_mask"],   # (B, Lp)
            "gold_answers": gold_answers,
            "prompts": prompts,
            "questions": questions,
        }


# ─── DataLoader factories ─────────────────────────────────────────────────────


def build_train_dataloader(
    config: GRPOConfig,
    tokenizer: PreTrainedTokenizerBase,
) -> DataLoader:
    dataset = GSM8KDataset("train", config, tokenizer)
    collator = GSM8KCollator(tokenizer, config.max_prompt_length)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator,
        drop_last=True,
    )


def build_eval_dataloader(
    config: GRPOConfig,
    tokenizer: PreTrainedTokenizerBase,
) -> DataLoader:
    dataset = GSM8KDataset("test", config, tokenizer, max_samples=config.num_eval_samples)
    collator = GSM8KCollator(tokenizer, config.max_prompt_length)
    return DataLoader(
        dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
    )
