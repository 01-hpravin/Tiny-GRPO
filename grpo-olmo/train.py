"""
train.py — Main Entry Point
============================
Wires together all modules and launches the GRPO training run.

Usage
-----
  # Default settings (OLMo-1B, GSM8K, 500 steps)
  python train.py

  # Override hyperparameters via CLI flags
  python train.py --num_train_steps 1000 --group_size 8 --kl_coeff 0.01

  # Evaluate only (skip training)
  python train.py --eval_only
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import torch

# ── Ensure local imports work regardless of cwd ────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from config import GRPOConfig
from evaluate import evaluate
from model import load_model_and_tokenizer, load_reference_model
from trainer import GRPOTrainer
from utils import count_parameters, gpu_memory_summary, run_sanity_check, set_seed, setup_logging

logger = logging.getLogger(__name__)


# ─── CLI argument parser ──────────────────────────────────────────────────────


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GRPO fine-tuning of OLMo-1B on GSM8K",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model / Data
    parser.add_argument("--model_name", type=str, default=GRPOConfig.model_name)
    parser.add_argument("--dataset_name", type=str, default=GRPOConfig.dataset_name)
    parser.add_argument("--max_prompt_length", type=int, default=GRPOConfig.max_prompt_length)
    parser.add_argument("--max_completion_length", type=int, default=GRPOConfig.max_completion_length)

    # GRPO hyperparameters
    parser.add_argument("--group_size", type=int, default=GRPOConfig.group_size)
    parser.add_argument("--kl_coeff", type=float, default=GRPOConfig.kl_coeff)
    parser.add_argument("--clip_epsilon", type=float, default=GRPOConfig.clip_epsilon)
    parser.add_argument("--no_normalize_advantages", action="store_true")

    # Optimisation
    parser.add_argument("--learning_rate", type=float, default=GRPOConfig.learning_rate)
    parser.add_argument("--batch_size", type=int, default=GRPOConfig.batch_size)
    parser.add_argument("--num_train_steps", type=int, default=GRPOConfig.num_train_steps)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=GRPOConfig.gradient_accumulation_steps)
    parser.add_argument("--warmup_steps", type=int, default=GRPOConfig.warmup_steps)

    # Generation
    parser.add_argument("--temperature", type=float, default=GRPOConfig.temperature)
    parser.add_argument("--top_p", type=float, default=GRPOConfig.top_p)

    # Evaluation
    parser.add_argument("--eval_steps", type=int, default=GRPOConfig.eval_steps)
    parser.add_argument("--num_eval_samples", type=int, default=GRPOConfig.num_eval_samples)

    # Logging & checkpoint
    parser.add_argument("--log_steps", type=int, default=GRPOConfig.log_steps)
    parser.add_argument("--save_steps", type=int, default=GRPOConfig.save_steps)
    parser.add_argument("--output_dir", type=str, default=GRPOConfig.output_dir)
    parser.add_argument("--run_name", type=str, default=GRPOConfig.run_name)

    # Hardware
    parser.add_argument("--device", type=str, default=GRPOConfig.device)
    parser.add_argument("--dtype", type=str, default=GRPOConfig.dtype,
                        choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--seed", type=int, default=GRPOConfig.seed)

    # Modes
    parser.add_argument("--eval_only", action="store_true",
                        help="Skip training; only run evaluation on the base model.")
    parser.add_argument("--sanity_check", action="store_true",
                        help="Run a quick generation sanity check, then exit.")
    parser.add_argument("--log_level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser


def args_to_config(args: argparse.Namespace) -> GRPOConfig:
    """Map parsed CLI arguments to a GRPOConfig dataclass."""
    return GRPOConfig(
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        group_size=args.group_size,
        kl_coeff=args.kl_coeff,
        clip_epsilon=args.clip_epsilon,
        normalize_advantages=not args.no_normalize_advantages,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_train_steps=args.num_train_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        temperature=args.temperature,
        top_p=args.top_p,
        eval_steps=args.eval_steps,
        num_eval_samples=args.num_eval_samples,
        log_steps=args.log_steps,
        save_steps=args.save_steps,
        output_dir=args.output_dir,
        run_name=args.run_name,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
    )


# ─── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = build_arg_parser()
    args   = parser.parse_args()

    # ── Setup ─────────────────────────────────────────────────────────────────
    config = args_to_config(args)
    log_file = os.path.join(config.output_dir, f"{config.run_name}.log")
    setup_logging(level=args.log_level, log_file=log_file)

    logger.info("=" * 60)
    logger.info("GRPO Training — OLMo-1B on GSM8K")
    logger.info("=" * 60)
    logger.info("Output dir : %s", config.output_dir)
    logger.info("Run name   : %s", config.run_name)
    logger.info("Model      : %s", config.model_name)
    logger.info("Seed       : %d", config.seed)

    set_seed(config.seed)

    # ── Load models ───────────────────────────────────────────────────────────
    policy_model, tokenizer, device = load_model_and_tokenizer(config)
    ref_model = load_reference_model(config, device)

    logger.info("%s", count_parameters(policy_model))
    logger.info("%s", gpu_memory_summary(device))

    # ── Sanity check mode ─────────────────────────────────────────────────────
    if args.sanity_check:
        run_sanity_check(policy_model, tokenizer, config, device)
        logger.info("Sanity check complete. Exiting.")
        return

    # ── Eval-only mode ────────────────────────────────────────────────────────
    if args.eval_only:
        logger.info("Eval-only mode: evaluating base model on GSM8K test set.")
        metrics = evaluate(
            model=policy_model,
            tokenizer=tokenizer,
            config=config,
            device=device,
            step=0,
        )
        logger.info("Base model accuracy : %.4f", metrics["accuracy"])
        logger.info("Base model fmt rate : %.4f", metrics["format_rate"])
        return

    # ── Full training ─────────────────────────────────────────────────────────
    trainer = GRPOTrainer(
        policy_model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        config=config,
        device=device,
    )
    trainer.train()


if __name__ == "__main__":
    main()
