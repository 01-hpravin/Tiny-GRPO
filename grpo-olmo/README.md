# GRPO from Scratch — OLMo-1B on GSM8K

A clean, fully self-contained implementation of **Group Relative Policy
Optimization (GRPO)** applied to mathematical reasoning with **OLMo-1B** and
the **GSM8K** benchmark.

---

## Project Layout

```
grpo-olmo/
├── config.py        # GRPOConfig — all hyperparameters in one place
├── model.py         # Load OLMo-1B (policy + frozen reference)
├── dataset.py       # GSM8K loading, prompt formatting, DataLoaders
├── rewards.py       # Rule-based reward functions (correctness + format)
├── grpo.py          # Core GRPO loss (advantages, KL, PPO clip)
├── generate.py      # Sample G completions per prompt (old-policy)
├── trainer.py       # Full training loop + evaluation scheduling
├── evaluate.py      # Greedy-decode evaluation on GSM8K test split
├── utils.py         # Logging, seeding, GPU reporting, sanity check
├── train.py         # CLI entry point
└── requirements.txt
```

---

## Algorithm Overview

GRPO replaces PPO's learned critic (value network) with a **group-level
baseline**:

1. For every prompt $q$, sample $G$ completions $\{o_1, \ldots, o_G\}$.
2. Score each completion: $r_i = \text{reward}(o_i, q)$.
3. Compute **group-relative advantages**:

$$A_i = \frac{r_i - \bar{r}}{\sigma_r + \varepsilon}$$

4. Compute the **GRPO loss**:

$$\mathcal{L} = -\mathbb{E}\left[\frac{1}{G}\sum_{i=1}^G \min\!\left(\rho_i A_i,\ \text{clip}(\rho_i, 1\pm\varepsilon) A_i\right) - \beta\,\mathrm{KL}(\pi_\theta \| \pi_\text{ref})\right]$$

where $\rho_i = \pi_\theta(o_i|q)/\pi_{\theta_\text{old}}(o_i|q)$.

### Reward Design

| Component | Score | Condition |
|-----------|-------|-----------|
| Correctness | **+1.0** | Extracted answer matches gold (numeric) |
| Format | **+0.2** | Completion contains `#### <number>` |
| **Total** | **0.0 – 1.2** | |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Sanity check (model loads & generates)

```bash
python train.py --sanity_check
```

### 3. Evaluate the base OLMo-1B (no training)

```bash
python train.py --eval_only --num_eval_samples 200
```

### 4. Full GRPO training run

```bash
python train.py \
  --num_train_steps 500 \
  --batch_size 4 \
  --group_size 4 \
  --kl_coeff 0.04 \
  --learning_rate 1e-6 \
  --eval_steps 100 \
  --output_dir ./outputs
```

### 5. Key CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--model_name` | `allenai/OLMo-1B-0724-hf` | HuggingFace model ID |
| `--group_size` | `4` | Completions per prompt (G) |
| `--kl_coeff` | `0.04` | KL penalty coefficient (β) |
| `--clip_epsilon` | `0.2` | PPO clip range (ε) |
| `--batch_size` | `4` | Prompts per step |
| `--num_train_steps` | `500` | Total gradient steps |
| `--learning_rate` | `1e-6` | AdamW learning rate |
| `--temperature` | `0.8` | Sampling temperature |
| `--eval_steps` | `100` | Evaluate every N steps |
| `--dtype` | `bfloat16` | Model dtype |
| `--eval_only` | — | Skip training |
| `--sanity_check` | — | Quick generation test |

---

## Hardware Requirements

| Setup | Minimum VRAM | Notes |
|-------|-------------|-------|
| GRPO training (G=4, batch=4) | ~16 GiB | Two model copies in memory |
| Eval only | ~4 GiB | Single model, greedy decode |
| CPU (slow) | — | `--dtype float32 --device cpu` |

> **Tip**: Reduce `--batch_size` and `--group_size` to fit smaller GPUs.
> Use `--gradient_accumulation_steps 4` to simulate larger effective batches.

---

## Outputs

Training writes to `./outputs/` (configurable via `--output_dir`):

```
outputs/
├── grpo_olmo1b_gsm8k.log            # Full training log
├── grpo_olmo1b_gsm8k_metrics.jsonl  # Step-level metrics (JSON Lines)
├── checkpoint_best/                 # Best accuracy checkpoint
├── checkpoint_step200/              # Periodic checkpoint
└── checkpoint_final/                # End-of-training checkpoint
```

---

## References

- **GRPO**: DeepSeekMath — Sheng et al., 2024. [arxiv:2402.03300](https://arxiv.org/abs/2402.03300)
- **OLMo**: Groeneveld et al., 2024. [arxiv:2402.00838](https://arxiv.org/abs/2402.00838)
- **GSM8K**: Cobbe et al., 2021. [arxiv:2110.14168](https://arxiv.org/abs/2110.14168)
