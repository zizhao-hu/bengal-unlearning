# SHRED on Hubble: code to rerun the paper's Hubble results

This folder holds the code we used to run SHRED on the Hubble benchmark
(Hubble-YAGO and Hubble-Gutenberg). It is an add-on to
[OpenUnlearning](https://github.com/locuslab/open-unlearning), not a separate framework.

## Setup

```bash
git clone https://github.com/zizhao-hu/bengal-unlearning.git
bash bengal-unlearning/code/setup.sh            # creates ./open-unlearning
cd open-unlearning
pip install -r requirements.txt "lm-eval==0.4.11"
pip install flash-attn --no-build-isolation      # or a prebuilt wheel for torch 2.4
```

`setup.sh` clones OpenUnlearning at commit `a456aa2`, the commit our runs used. Then it:

- applies `patches/open-unlearning-a456aa2.patch`, which registers the trainer and
  evaluator and passes retain-set indices through the data collator;
- copies in `overlay/`, which holds the SHRED trainer, the Hubble configs, the evaluator,
  the data and the run scripts.

Everything runs from the `open-unlearning/` root. The model is the 8B Hubble model
`allegrolab/hubble-8b-500b_toks-perturbed-hf`, loaded from the Hugging Face Hub in bf16
with flash-attention-2. One 80 GB GPU is enough.

OpenUnlearning pins `datasets==3.0.1`, which cannot read a Hugging Face datasets cache
written by `datasets` 4 (the RWKU script below needs `datasets>=4`). If both share one
cache, MMLU fails with `TypeError: must be called with a dataclass type or instance`.
Give this environment its own cache, for example `export HF_DATASETS_CACHE=$PWD/.hf_datasets`.

## What is in `overlay/`

| Path | What it is |
|---|---|
| `src/trainer/unlearn/shred_ff.py` | The SHRED trainer (`ShredFF`) exactly as it ran for the Hubble results. |
| `src/evals/hubble.py` | `HubbleEvaluator`. It scores verbatim memorisation with ROUGE-L. |
| `configs/experiment/unlearn/hubble/default.yaml` | Training setup: constant LR, `paged_adamw_32bit`, bf16. |
| `configs/eval/hubble*.yaml`, `configs/experiment/eval/hubble*/` | ROUGE eval on forget, retain and unseen continuations, plus MMLU through lm-eval. |
| `configs/trainer/ShredFF.yaml` | Trainer defaults: P = 50 %, `top_k=64`, `alpha=0` (no retain set). |
| `data/hubble/{yago,gutenberg}/` | Forget, retain and verbatim-memorisation files at duplication level 256, built from the `allegrolab` Hubble datasets. The configs point at these files by default. |
| `scripts/hubble/` | `run_hubble.sh` (train + eval), `sweep_gutenberg.sh` (one checkpoint per epoch) and `mmlu.sh`. |

### What the trainer does

For each forget sequence, `ShredFF` scores every token by the probability the original
model gives it, skips the first 4 positions, and takes the lowest P % (`demote_pct`) as
the positions to demote. At each position the target is the original model's top-64
distribution, renormalised; at a demoted position the gold token's logit inside that
top-64 is set to -inf first. The loss is the KL from this target to the model's own
top-64 distribution, averaged over every position of the sequence. When the gold token
is not in the top-64 there is nothing to remove, and the position keeps the original
distribution. On the Hubble forget sets this happens at 2.9 % of the demoted positions
on YAGO and 11.7 % on Gutenberg.

`alpha` adds a retain term: the same top-k KL to the original model (no demotion) on
retain text. It is not an NLL term. `alpha=0` is the retain-set-free SHRED of the paper.

All runs use P = 50 % and `top_k=64`, with batch size 1 and gradient accumulation 8.
Training text is packed into 1024-token chunks: 4 chunks for YAGO and 19 for Gutenberg.
With 4 chunks, a YAGO epoch is one optimizer step. With 19, a Gutenberg epoch is 3 steps.

## Reproducing the paper's Hubble numbers

We reran every command below from a fresh `setup.sh` checkout (December 2026, one A100
80 GB per run). MMLU is lm-eval's `mmlu`, 0-shot (see the note below).

| Run | Forget VerbMem ROUGE: rerun (paper) | MMLU: rerun (paper) |
|---|---|---|
| Unmodified model, YAGO | 1.000 (1.000) | 0.502 (0.501) |
| Unmodified model, Gutenberg | 0.196 (0.197) | 0.502 (0.501) |
| SHRED, Hubble-YAGO | 0.113 (0.113) | 0.511 (0.512) |
| SHRED, Hubble-Gutenberg, checkpoint-15 | 0.173 (0.1755) | 0.505 (0.505) |

**Hubble-YAGO**, retain-set-free:

```bash
CATEGORY=yago LR=3e-5 EPOCHS=2 ALPHA=0.0 bash scripts/hubble/run_hubble.sh
```

With `ALPHA=1.0` (adding the retain term) the rerun gives 0.115 and MMLU 0.512.

**Hubble-Gutenberg**, retain-set-free:

```bash
LR=1e-5 ALPHA=0.0 bash scripts/hubble/sweep_gutenberg.sh
MODEL=saves/unlearn/hubble_gut_shred_lr1e-5_a0.0_p50_ep30/checkpoint-15 \
  TAG=gut_ckpt15 bash scripts/hubble/mmlu.sh
```

The reported result is `checkpoint-15`, the end of epoch 5. We chose it after the sweep
from the per-checkpoint ROUGE scores. The LR is constant, so a shorter run gives the same
`checkpoint-15`, but it has to reach step 15. The Trainer sets its step budget from 2
steps per epoch (19 chunks // 8) while it takes 3, so it needs `EPOCHS` of at least 8
(`EPOCHS=5` stops at step 10).

## RWKU evaluation

[`rwku/`](rwku/) holds the standalone script we used to score models on RWKU. Its
README covers the prompt format, which probes are scored, how answers are scored and
the unlearning setup.

## Notes

- MMLU is 0-shot. `configs/experiment/eval/hubble_mmlu/default.yaml` lists
  `simple_evaluate_args`, but the lm-eval evaluator in OpenUnlearning `a456aa2` does not
  pass them on, so lm-eval runs `mmlu` with its own defaults: 0-shot, no chat template.
  The paper's appendix says 5-shot; the numbers in its tables are these 0-shot scores.
- Small run-to-run differences are expected from GPU nondeterminism.
