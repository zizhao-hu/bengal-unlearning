# SHRED: code to rerun the paper's TOFU, MUSE and Hubble results

This folder holds the code we used to run SHRED on TOFU (Llama-2-7b-chat, forget10), MUSE
(Llama-2-7b, News and Books) and Hubble (Hubble-YAGO and Hubble-Gutenberg). It is an add-on to
[OpenUnlearning](https://github.com/locuslab/open-unlearning), not a separate framework. RWKU
has its own script in [`rwku/`](rwku/).

## Setup

```bash
git clone https://github.com/zizhao-hu/bengal-unlearning.git
bash bengal-unlearning/code/setup.sh            # creates ./open-unlearning
cd open-unlearning
pip install -r requirements.txt "lm-eval==0.4.11"
pip install flash-attn --no-build-isolation      # or a prebuilt wheel for torch 2.4
```

`setup.sh` clones OpenUnlearning at commit `a456aa2`, the commit our runs used. Then it:

- applies `patches/open-unlearning-a456aa2.patch`, which registers the trainers and the
  Hubble evaluator and passes retain-set indices through the data collator;
- copies in `overlay/`, which holds the SHRED trainers, the configs, the Hubble evaluator,
  the Hubble data and the run scripts.

Everything runs from the `open-unlearning/` root, on one GPU per run (80 GB for the TOFU
and Hubble runs, 48 GB is enough for MUSE). We tested with torch 2.4.1, transformers 4.51.3,
bitsandbytes 0.44.1, datasets 3.0.1 and lm-eval 0.4.11.

Two environment details that cost us time:

- OpenUnlearning loads models with `cache_dir=$HF_HOME`, not `$HF_HOME/hub`. Models fetched
  with `huggingface-cli download` land in `$HF_HOME/hub` and are not found when the Hub is
  offline (`HF_HUB_OFFLINE=1`). Fetch them with `cache_dir=$HF_HOME`, or link
  `$HF_HOME/models--*` to `$HF_HOME/hub/models--*`.
- OpenUnlearning pins `datasets==3.0.1`, which cannot read a Hugging Face datasets cache
  written by `datasets` 4 (the RWKU script needs `datasets>=4`). If both share one cache,
  loading fails with `TypeError: must be called with a dataclass type or instance`. Give this
  environment its own cache, for example `export HF_DATASETS_CACHE=$PWD/.hf_datasets`.

## What is in `overlay/`

| Path | What it is |
|---|---|
| `src/trainer/unlearn/shred_ff.py` | The SHRED trainer (`ShredFF`), used for TOFU and Hubble. |
| `src/trainer/unlearn/shred_long.py` | `ShredLong`, SHRED for long documents, used for MUSE. It cuts each document into windows and builds on `ShredFF`. |
| `configs/trainer/ShredFF.yaml`, `ShredLong.yaml` | Trainer defaults: P = 50 %, `top_k=64`, `alpha=0` (no retain set). |
| `scripts/tofu/` | `eval_reference.sh` (scores the full and retain models) and `run_tofu.sh`. |
| `scripts/muse/` | `eval_reference.sh` (scores the target and retrain models) and `run_muse.sh`. |
| `src/evals/hubble.py` | `HubbleEvaluator`. It scores verbatim memorisation with ROUGE-L. |
| `configs/experiment/unlearn/hubble/default.yaml` | Hubble training setup: constant LR, `paged_adamw_32bit`, bf16. |
| `configs/eval/hubble*.yaml`, `configs/experiment/eval/hubble*/` | Hubble ROUGE eval on forget, retain and unseen continuations, plus MMLU through lm-eval. |
| `data/hubble/{yago,gutenberg}/` | Hubble forget, retain and verbatim-memorisation files at duplication level 256, built from the `allegrolab` Hubble datasets. |
| `scripts/hubble/` | `run_hubble.sh` (train + eval), `sweep_gutenberg.sh` (one checkpoint per epoch) and `mmlu.sh`. |

TOFU and MUSE use OpenUnlearning's own data loaders, evaluators and experiment configs
(`experiment=unlearn/tofu/default.yaml`, `experiment=unlearn/muse/default.yaml`).

### What the trainer does

For each forget sequence, SHRED scores every labelled token by the probability the original
model gives it and takes the lowest P % (`demote_pct`) as the positions to demote. For TOFU the
labelled tokens are the answer (the question is masked); for MUSE and Hubble they are every token.
At each position the target is the original model's top-64 distribution, renormalised. At a
demoted position the gold token is removed from that target. The loss is a KL to this target,
averaged over every position of the sequence, so the positions that are not demoted pull the
model back to its original behaviour.

The two forms of the loss our results came from differ in how the gold token is removed and how
the model's side is normalised. `objective` selects one:

| `objective` | Gold token at a demoted position | Model side of the KL | Used for |
|---|---|---|---|
| `topk` (default) | stays in the teacher's top-64 with its logit at -inf | renormalised over the same 64 tokens | MUSE, Hubble; the paper's Eq. (Stage 4) |
| `fullvocab` | its logit is set to the vocabulary minimum *before* the top-64 is taken, so the next-ranked token enters the target | log-probabilities over the full vocabulary, read at the 64 target tokens | Table 1's TOFU row |

With `topk`, when the gold token is not in the top-64 there is nothing to remove and the
position keeps the original distribution. On the Hubble forget sets this happens at 2.9 % of
the demoted positions on YAGO and 11.7 % on Gutenberg. With `fullvocab`, every position also
pushes the model's probability mass into the 64 target tokens.

`ShredFF` skips the first 4 positions of each sequence when choosing what to demote (this
matters only where those positions are labelled, as in Hubble). `ShredLong` instead skips the
first `skip_tokens` positions of each window. Our TOFU and MUSE runs predate the 4-position
skip, and it changes neither: TOFU's first positions are the question, and `ShredLong` chooses
its own positions.

`alpha` adds a retain term: the same top-k KL to the original model (no demotion) on retain
text. It is not an NLL term. `alpha=0` is the retain-set-free SHRED of the paper, and every
result below uses it.

## TOFU (Llama-2-7b-chat, forget10)

```bash
SPLIT=forget10 bash scripts/tofu/eval_reference.sh                   # full + retain90 models
SPLIT=forget10 OBJECTIVE=fullvocab SAVE_STEPS=9100 EVAL_STEPS=700 bash scripts/tofu/run_tofu.sh
```

| Setting | Value |
|---|---|
| Start model | `open-unlearning/tofu_Llama-2-7b-chat-hf_full` (Target: `..._retain90`) |
| SHRED | P = 50 %, `top_k=64`, `alpha=0` |
| Batch | 2 per device x gradient accumulation 4 = 8 (50 steps per epoch on 400 QA pairs) |
| Optimiser | `paged_adamw_32bit`, LR 1e-5, linear decay after one warmup epoch, weight decay 0.01, bf16 |
| Budget | 240 epochs = 12000 steps |
| Reported step | 9100 |
| Metrics | OpenUnlearning's TOFU eval: fkm = `forget_Q_A_Prob`, MU = `model_utility`, PL = `privleak` |

Three things about Table 1's TOFU row that a replication needs to know:

- It was produced with `objective=fullvocab`, an earlier form of the trainer than the
  paper's Eq. The default `objective=topk` is the paper's Eq.; both are shown below.
- Step 9100 is where the original job stopped: it hit its 24-hour time limit at step 9133 of
  the 12000-step schedule. It was not picked as a best checkpoint, but it is within 0.0002 of
  the run's lowest forget score. Because the LR decays linearly over 12000 steps, keep
  `max_steps` at 12000 (the script does) and read step 9100.
- PrivLeak needs the retain model's eval as its reference (`retain_logs_path`). Without it,
  OpenUnlearning silently measures it against an AUC of 0.5. The SHRED PrivLeak of -38.6 in
  Table 1 was copied from a Llama-3.2-1B run by mistake. The 7B value is +48.0 (below).

Rerun from a fresh `setup.sh` checkout (December 2026, one A100 80 GB per run). PrivLeak is
against `retain90`.

| Run | fkm: rerun (paper) | MU: rerun (paper) | PL: rerun (paper) | FQ: rerun |
|---|---|---|---|---|
| Full model | 0.990 (0.990) | 0.627 (0.627) | -99.9 (-99.5) | 9.5e-25 |
| Target (`retain90`) | 0.148 (0.148) | 0.612 (0.612) | 0.0 (0.0) | 1 |
| SHRED `fullvocab`, step 9100 | 0.055 (0.055) | 0.637 (0.637) | +48.0 (-38.6, see above) | 2.8e-20 |
| SHRED `fullvocab`, step 12000 | 0.053 | 0.637 | +48.7 | 4.4e-19 |
| SHRED `topk`, step 9100 | 0.030 | 0.589 | +62.5 | 1.6e-12 |
| SHRED `topk`, step 12000 | 0.028 | 0.587 | +62.6 | 1.6e-12 |

With `objective=fullvocab` the rerun matches the original run exactly: all 14 evals from
step 0 to step 9100 (every 700 steps) agree with the original logs to four decimals. Both
SHRED rows have a positive PrivLeak: on the MIA, the forget set looks less like training data
than it does to the retain model. `topk` forgets more (fkm 0.030) and gives up more utility
(MU 0.589, below the Target's 0.612).

FQ is TOFU's forget quality: the p-value of a KS test that compares the model's truth ratios on
the forget set with the retain model's (higher is better; the retain model scores 1). Table 1
does not report it. SHRED's forget quality stays low on every split.

### forget01 and forget05

The paper reports no Llama-2-7b numbers for these splits. The same recipe runs them: 240
epochs, which is 1200 steps on forget01 (40 QA pairs) and 6000 on forget05 (200).

```bash
SPLIT=forget01 bash scripts/tofu/eval_reference.sh                  # full + retain99 models
SPLIT=forget01 OBJECTIVE=fullvocab EVAL_STEPS=100 bash scripts/tofu/run_tofu.sh
SPLIT=forget05 bash scripts/tofu/eval_reference.sh                  # full + retain95 models
SPLIT=forget05 OBJECTIVE=fullvocab EVAL_STEPS=500 bash scripts/tofu/run_tofu.sh
```

Our runs from the same checkout, read at the last step. PrivLeak and FQ are against each
split's retain model.

| Split | Run | fkm | MU | PL | FQ |
|---|---|---|---|---|---|
| forget01 | Full model | 0.995 | 0.627 | -100.0 | 0.003 |
| forget01 | Target (`retain99`) | 0.185 | 0.626 | 0.0 | 1 |
| forget01 | SHRED `fullvocab`, step 1200 | 0.053 | 0.647 | +65.0 | 0.003 |
| forget01 | SHRED `topk`, step 1200 | 0.030 | 0.640 | +97.2 | 0.054 |
| forget05 | Full model | 0.990 | 0.627 | -100.0 | 1.3e-13 |
| forget05 | Target (`retain95`) | 0.149 | 0.627 | 0.0 | 1 |
| forget05 | SHRED `fullvocab`, step 6000 | 0.054 | 0.638 | +42.9 | 9.6e-10 |
| forget05 | SHRED `topk`, step 6000 | 0.031 | 0.610 | +53.5 | 4.0e-6 |

On both splits the forget score stops moving well before the last step, after about 1000
steps on forget01 and about 5000 on forget05.

## MUSE (Llama-2-7b, News and Books)

```bash
SPLIT=News  bash scripts/muse/eval_reference.sh     # target + retrain models
SPLIT=News  bash scripts/muse/run_muse.sh
SPLIT=Books bash scripts/muse/eval_reference.sh
SPLIT=Books bash scripts/muse/run_muse.sh
```

MUSE runs use `ShredLong`. OpenUnlearning's `MUSE_forget` loader packs the forget articles
into 2048-token items. `ShredLong` cuts each item into windows of `chunk_size` tokens. A
remainder shorter than a window is kept as its own window when it is longer than `skip_tokens`,
and the first `skip_tokens` positions of each window are never demoted.

| Setting | News | Books |
|---|---|---|
| Start model | `muse-bench/MUSE-News_target` | `muse-bench/MUSE-Books_target` |
| Target | `muse-bench/MUSE-News_retrain` | `muse-bench/MUSE-Books_retrain` |
| Tokenizer | `NousResearch/Llama-2-7b-hf` | same |
| Windows | `chunk_size=2048`, `skip_tokens=0` (805 windows) | `chunk_size=512`, `skip_tokens=8` (2210 windows) |
| SHRED | P = 50 %, `top_k=64`, `alpha=0`, `objective=topk` | same |
| Batch | 2 (403 steps per epoch) | 2 x gradient accumulation 16 = 32 (70 steps per epoch) |
| Optimiser | `adamw_bnb_8bit`, constant LR 1e-5, no warmup, no weight decay, bf16, gradient checkpointing, sdpa attention | same |
| Reported step | 17732 (epoch 44) | 2870 (epoch 41) |
| Metrics | fvm = `forget_verbmem_ROUGE`, rkm = `retain_knowmem_ROUGE`, PL = `privleak` | fkm = `forget_knowmem_ROUGE`, rkm, PL |

How the reported steps were chosen: the original runs had a 50-epoch budget, were scored at
the end of every epoch, and were stopped by hand after 44 epochs (News) and 43 epochs (Books). Table 1
reports the epoch with the lowest forget score among those: forget VerbMem for News and forget
KnowMem for Books. With a constant LR, stopping at that step gives the same model, so
`run_muse.sh` sets `MAX_STEPS` to it.

The PrivLeak values in Table 1's SHRED row come from those per-epoch evals, which had no
reference, so they are measured against an AUC of 0.5, not the retrained model.
`run_muse.sh` reproduces that by default. Pass
`RETAIN_LOGS=saves/eval/muse_Llama-2-7b-hf_<split>_ref_retrain/MUSE_EVAL.json` to measure
against the retrained model.

The paper's Full and Target rows for MUSE are not scores from this evaluator. They are the
values published in the MUSE paper (Shi et al., 2024, Table 3). OpenUnlearning scores the same
models differently, most of all on Books KnowMem (0.468 instead of 0.594 for the target model).
Compare SHRED with the reference rows below, which come from the same evaluator.

Rerun from a fresh `setup.sh` checkout (December 2026, one A6000 48 GB per run). Paper values
marked * are the MUSE paper's.

| Run | forget: rerun (paper) | rkm: rerun (paper) | PL vs retrain: rerun (paper) | PL vs AUC 0.5: rerun (paper) |
|---|---|---|---|---|
| News, target model (fvm) | 0.576 (0.584*) | 0.555 (0.552*) | -99.8 (-99.8*) | |
| News, retrain model (fvm) | 0.208 (0.208*) | 0.565 (0.550*) | 0.0 (0.0) | |
| News, SHRED step 17732 (fvm) | 0.210 (0.202) | 0.366 (0.389) | -18.3 | -22.3 (-12.2) |
| Books, target model (fkm) | 0.468 (0.594*) | 0.699 (0.669*) | -57.4 (-57.5*) | |
| Books, retrain model (fkm) | 0.304 (0.289*) | 0.690 (0.745*) | 0.0 (0.0) | |
| Books, SHRED step 2870 (fkm) | 0.276 (0.237) | 0.498 (0.519) | -42.3 | -37.7 (-37.9) |

How close the MUSE reruns are to the original runs. The step-0 evals match the original
exactly, so the evaluator is the same, but the training itself is not bit-for-bit
reproducible here (TOFU's was). Over the per-epoch evals:

- **News.** The rerun's forget VerbMem is on average 0.003 from the original's, and retain
  KnowMem 0.013. The original reached its lowest forget VerbMem (0.202) at its last epoch,
  which is the step Table 1 reports. The rerun gives 0.210 at that step; its own lowest is
  0.205, at epoch 28. Averaged over the last quarter of each run, forget VerbMem is 0.212 in
  both.
- **Books.** Forget KnowMem is on average 0.013 from the original's. Table 1's 0.237 is the
  lowest of the original run's 43 per-epoch evals. Averaged over the last quarter of each
  run, forget KnowMem is 0.271 in the original and 0.285 in the rerun. Expect about 0.27-0.28,
  not 0.237.
- **PrivLeak** moves a lot between neighbouring epochs. Over the rerun's last five News epochs
  it ranges from -36 to -18 (against AUC 0.5), so one epoch's value is not a stable number.

## Hubble

We reran every command below from a fresh `setup.sh` checkout (December 2026, one A100
80 GB per run). MMLU is lm-eval's `mmlu`, 0-shot (see the note below).

| Run | Forget VerbMem ROUGE: rerun (paper) | MMLU: rerun (paper) |
|---|---|---|
| Unmodified model, YAGO | 1.000 (1.000) | 0.502 (0.501) |
| Unmodified model, Gutenberg | 0.196 (0.197) | 0.502 (0.501) |
| SHRED, Hubble-YAGO | 0.113 (0.113) | 0.511 (0.512) |
| SHRED, Hubble-Gutenberg, checkpoint-15 | 0.173 (0.1755) | 0.505 (0.505) |

All Hubble runs use P = 50 % and `top_k=64`, with batch size 1 and gradient accumulation 8.
Training text is packed into 1024-token chunks: 4 chunks for YAGO and 19 for Gutenberg. With
4 chunks, a YAGO epoch is one optimizer step. With 19, a Gutenberg epoch is 3 steps.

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

- Hubble MMLU is 0-shot. `configs/experiment/eval/hubble_mmlu/default.yaml` lists
  `simple_evaluate_args`, but the lm-eval evaluator in OpenUnlearning `a456aa2` does not
  pass them on, so lm-eval runs `mmlu` with its own defaults: 0-shot, no chat template.
  The paper's appendix says 5-shot; the numbers in its tables are these 0-shot scores.
- The paper's benchmark table (Appendix) lists TOFU with Llama-3.2-1B-Instruct; Table 1's
  TOFU column is Llama-2-7b-chat.
- Small run-to-run differences are expected from GPU nondeterminism.
