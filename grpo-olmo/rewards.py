"""
rewards.py — Reward Functions for GSM8K
=========================================
Reward functions are the only signal GRPO uses instead of a learned critic.
We use two composable rule-based rewards:

1. **Correctness reward** – +1.0 if the model's extracted answer matches the
   gold answer, 0.0 otherwise.

2. **Format reward**     – +0.2 if the completion contains a properly formatted
   '#### <number>' marker (partial credit for following the output protocol).

The final scalar reward for each completion is the sum of both terms,
yielding a range of [0.0, 1.2].
"""

from __future__ import annotations

import re
from typing import List, Optional

from dataset import extract_gsm8k_answer, answers_match

# ─── Individual reward components ─────────────────────────────────────────────

_FORMAT_PATTERN = re.compile(r"####\s*[\d,]+(?:\.\d+)?")


def correctness_reward(completion: str, gold_answer: str) -> float:
    """
    Return 1.0 if the extracted answer in *completion* matches *gold_answer*,
    else 0.0.
    """
    pred = extract_gsm8k_answer(completion)
    return 1.0 if answers_match(pred, gold_answer) else 0.0


def format_reward(completion: str) -> float:
    """
    Return 0.2 if the completion contains a '#### <number>' marker,
    else 0.0.

    This partial credit encourages the model to adopt the expected answer
    format even when its numeric answer is wrong.
    """
    return 0.2 if _FORMAT_PATTERN.search(completion) else 0.0


# ─── Composite reward ─────────────────────────────────────────────────────────


def compute_reward(completion: str, gold_answer: str) -> float:
    """
    Composite reward for a single completion on a GSM8K problem.

    Score breakdown:
      +1.0  — correct numeric answer (after '####')
      +0.2  — correctly formatted answer marker (regardless of correctness)
      ─────
      range : [0.0, 1.2]
    """
    return correctness_reward(completion, gold_answer) + format_reward(completion)


def compute_rewards_for_group(
    completions: List[str],
    gold_answer: str,
) -> List[float]:
    """
    Compute rewards for an entire group of G completions generated for the
    same prompt.

    Parameters
    ----------
    completions : list of G decoded completion strings
    gold_answer : the correct numeric answer (as a string) from GSM8K

    Returns
    -------
    rewards : list of G floats
    """
    return [compute_reward(c, gold_answer) for c in completions]


def compute_batch_rewards(
    completions_per_prompt: List[List[str]],
    gold_answers: List[str],
) -> List[List[float]]:
    """
    Batch-compute rewards.

    Parameters
    ----------
    completions_per_prompt : list of B elements, each a list of G completions
    gold_answers           : list of B gold answer strings

    Returns
    -------
    rewards : list of B lists, each with G float rewards
    """
    return [
        compute_rewards_for_group(completions, gold)
        for completions, gold in zip(completions_per_prompt, gold_answers)
    ]
