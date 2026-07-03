"""
trainer.py — GRPO Training Loop
=================================
Orchestrates the full GRPO training procedure:

  for each step:
    1. Sample a batch of prompts from GSM8K train split.
    2. Generate G completions per prompt (generate.py).
    3. Score each completion with the reward functions (rewards.py).
    4. Compute group-relative advantages (grpo.py).
    5. Compute GRPO loss with KL penalty (grpo.py).
    6. Backpropagate and update the policy.
    7. Log metrics; optionally evaluate and checkpoint.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from itertools import cycle
from typing import Dict, List, Optional

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase

from config import GRPOConfig
from dataset import build_train_dataloader
from evaluate import evaluate
from generate import generate_group_completions
from grpo import GRPOLossOutput, compute_advantages, grpo_loss
from rewards import compute_batch_rewards

logger = logging.getLogger(__name__)


# ─── Learning-rate schedule ───────────────────────────────────────────────────


def get_linear_warmup_cosine_schedule(
    optimizer: AdamW,
    warmup_steps: int,
    total_steps: int,
) -> LambdaLR:
    """Linear warmup → cosine decay schedule."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


# ─── Metrics logging ──────────────────────────────────────────────────────────


class MetricsLogger:
    """Writes training metrics to a JSONL file and the Python logger."""

    def __init__(self, log_path: str) -> None:
        self.log_path = log_path
        self._file = open(log_path, "a", encoding="utf-8")

    def log(self, step: int, metrics: Dict) -> None:
        metrics["step"] = step
        self._file.write(json.dumps(metrics) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


# ─── Trainer ──────────────────────────────────────────────────────────────────


class GRPOTrainer:
    """
    Manages the full GRPO training loop for OLMo-1B on GSM8K.

    Parameters
    ----------
    policy_model  : the trainable language model
    ref_model     : frozen reference model (same initial weights)
    tokenizer     : shared tokenizer
    config        : GRPOConfig with all hyperparameters
    device        : torch.device
    """

    def __init__(
        self,
        policy_model: AutoModelForCausalLM,
        ref_model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizerBase,
        config: GRPOConfig,
        device: torch.device,
    ) -> None:
        self.policy = policy_model
        self.ref    = ref_model
        self.tok    = tokenizer
        self.cfg    = config
        self.device = device

        # ── Optimiser + scheduler ─────────────────────────────────────────────
        self.optimiser = AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = get_linear_warmup_cosine_schedule(
            self.optimiser,
            warmup_steps=config.warmup_steps,
            total_steps=config.num_train_steps,
        )

        # ── Data ──────────────────────────────────────────────────────────────
        self.train_loader = build_train_dataloader(config, tokenizer)
        self.train_iter   = cycle(self.train_loader)  # infinite iterator

        # ── Logging ───────────────────────────────────────────────────────────
        log_path = os.path.join(config.output_dir, f"{config.run_name}_metrics.jsonl")
        self.metrics_logger = MetricsLogger(log_path)
        logger.info("Metrics will be written to: %s", log_path)

        self.global_step = 0
        self.best_accuracy = 0.0

    # ─── Core step ────────────────────────────────────────────────────────────

    def _grpo_step(self, batch: Dict) -> Dict[str, float]:
        """Execute one GRPO gradient-update step and return loggable metrics."""
        t0 = time.perf_counter()

        prompt_ids  = batch["input_ids"].to(self.device)       # (B, Lp)
        prompt_mask = batch["attention_mask"].to(self.device)  # (B, Lp)
        gold_answers: List[str] = batch["gold_answers"]

        B = prompt_ids.shape[0]
        G = self.cfg.group_size

        # ── 1. Generate G completions per prompt ──────────────────────────────
        gen = generate_group_completions(
            model=self.policy,
            tokenizer=self.tok,
            prompt_input_ids=prompt_ids,
            prompt_attention_mask=prompt_mask,
            config=self.cfg,
            device=self.device,
        )

        completions_text: List[str] = gen["completions_text"]          # B*G
        old_log_probs: torch.Tensor = gen["old_log_probs"].to(self.device)  # (B*G,)
        input_ids       = gen["input_ids"].to(self.device)             # (B*G, L)
        attention_mask  = gen["attention_mask"].to(self.device)        # (B*G, L)
        completion_mask = gen["completion_mask"].to(self.device)       # (B*G, L)

        # ── 2. Compute rewards ────────────────────────────────────────────────
        # Reshape completions into (B, G) for group-wise scoring
        completions_per_prompt: List[List[str]] = [
            completions_text[i * G: (i + 1) * G] for i in range(B)
        ]
        rewards_nested = compute_batch_rewards(completions_per_prompt, gold_answers)
        rewards_tensor = torch.tensor(
            rewards_nested, dtype=torch.float32, device=self.device
        )  # (B, G)

        # ── 3. Compute group-relative advantages ──────────────────────────────
        advantages_2d = compute_advantages(
            rewards_tensor, normalize=self.cfg.normalize_advantages
        )  # (B, G)
        advantages_flat = advantages_2d.reshape(B * G)  # (B*G,)

        # ── 4. GRPO loss ──────────────────────────────────────────────────────
        loss_out: GRPOLossOutput = grpo_loss(
            policy_model=self.policy,
            ref_model=self.ref,
            input_ids=input_ids,
            attention_mask=attention_mask,
            completion_mask=completion_mask,
            old_log_probs=old_log_probs,
            advantages=advantages_flat,
            config=self.cfg,
        )

        # ── 5. Backprop & optimise ────────────────────────────────────────────
        scaled_loss = loss_out.total_loss / self.cfg.gradient_accumulation_steps
        scaled_loss.backward()

        if (self.global_step + 1) % self.cfg.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(), self.cfg.gradient_clip
            )
            self.optimiser.step()
            self.scheduler.step()
            self.optimiser.zero_grad()

        elapsed = time.perf_counter() - t0
        mean_reward = rewards_tensor.mean().item()
        # Patch mean_reward into the loss output
        loss_out.mean_reward = mean_reward

        return {
            "loss":            loss_out.total_loss.item(),
            "policy_loss":     loss_out.policy_loss.item(),
            "kl_loss":         loss_out.kl_loss.item(),
            "mean_reward":     mean_reward,
            "mean_advantage":  loss_out.mean_advantage,
            "mean_kl":         loss_out.mean_kl,
            "clip_fraction":   loss_out.clip_fraction,
            "lr":              self.scheduler.get_last_lr()[0],
            "step_time_s":     elapsed,
        }

    # ─── Checkpointing ────────────────────────────────────────────────────────

    def _save_checkpoint(self, tag: str) -> None:
        save_dir = os.path.join(self.cfg.output_dir, f"checkpoint_{tag}")
        os.makedirs(save_dir, exist_ok=True)
        self.policy.save_pretrained(save_dir)
        self.tok.save_pretrained(save_dir)
        logger.info("Checkpoint saved to: %s", save_dir)

    # ─── Main train loop ──────────────────────────────────────────────────────

    def train(self) -> None:
        """Run the full GRPO training loop."""
        logger.info(
            "Starting GRPO training: %d steps | batch=%d | G=%d | lr=%.2e",
            self.cfg.num_train_steps,
            self.cfg.batch_size,
            self.cfg.group_size,
            self.cfg.learning_rate,
        )
        self.policy.train()
        self.optimiser.zero_grad()

        for step in range(1, self.cfg.num_train_steps + 1):
            self.global_step = step
            batch = next(self.train_iter)

            metrics = self._grpo_step(batch)

            # ── Logging ───────────────────────────────────────────────────────
            if step % self.cfg.log_steps == 0:
                logger.info(
                    "[Step %d/%d] loss=%.4f | pg_loss=%.4f | kl=%.4f | "
                    "reward=%.3f | clip_frac=%.3f | lr=%.2e | %.1fs",
                    step,
                    self.cfg.num_train_steps,
                    metrics["loss"],
                    metrics["policy_loss"],
                    metrics["kl_loss"],
                    metrics["mean_reward"],
                    metrics["clip_fraction"],
                    metrics["lr"],
                    metrics["step_time_s"],
                )
                self.metrics_logger.log(step, metrics)

            # ── Evaluation ────────────────────────────────────────────────────
            if step % self.cfg.eval_steps == 0:
                eval_metrics = evaluate(
                    model=self.policy,
                    tokenizer=self.tok,
                    config=self.cfg,
                    device=self.device,
                    step=step,
                )
                self.metrics_logger.log(
                    step, {"eval_" + k: v for k, v in eval_metrics.items()}
                )
                if eval_metrics["accuracy"] > self.best_accuracy:
                    self.best_accuracy = eval_metrics["accuracy"]
                    self._save_checkpoint("best")
                    logger.info(
                        "New best accuracy: %.4f → saved checkpoint.",
                        self.best_accuracy,
                    )

            # ── Periodic checkpoint ───────────────────────────────────────────
            if step % self.cfg.save_steps == 0:
                self._save_checkpoint(f"step{step}")

        # Final evaluation & checkpoint
        logger.info("Training complete. Running final evaluation …")
        final_eval = evaluate(
            model=self.policy,
            tokenizer=self.tok,
            config=self.cfg,
            device=self.device,
            step=self.cfg.num_train_steps,
        )
        self.metrics_logger.log(
            self.cfg.num_train_steps,
            {"final_eval_" + k: v for k, v in final_eval.items()},
        )
        self._save_checkpoint("final")
        self.metrics_logger.close()

        logger.info("Final GSM8K accuracy: %.4f", final_eval["accuracy"])
        logger.info("Best GSM8K accuracy:  %.4f", self.best_accuracy)
