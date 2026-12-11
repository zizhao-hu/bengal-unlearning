#!/bin/bash
# SHRED on TOFU with Llama-2-7b-chat (the setting of the paper's Table 1, TOFU column).
#   bash scripts/tofu/eval_reference.sh                          # once per split: the retain-model reference
#   OBJECTIVE=fullvocab bash scripts/tofu/run_tofu.sh            # Table 1's TOFU row
#   bash scripts/tofu/run_tofu.sh                                # the paper's Eq. (objective=topk)
#
# Budget: 240 epochs at batch 2 x grad-accum 4 (12000 steps on forget10), linear LR decay from 1e-5 after
# one warmup epoch, paged_adamw_32bit, bf16. Table 1 reports step 9100 of this schedule (the original job
# hit its 24 h limit at step 9133); SAVE_STEPS=9100 keeps that checkpoint and the final one.
# PrivLeak is measured against the retain model's eval (RETAIN_LOGS); without it the framework silently
# falls back to a reference AUC of 0.5.
set -euo pipefail
SPLIT=${SPLIT:-forget10}                      # forget01 | forget05 | forget10
N=$((10#${SPLIT#forget}))
RETAIN=retain$((100 - N)); HOLDOUT=holdout$(printf %02d $N)
OBJECTIVE=${OBJECTIVE:-topk}                  # topk | fullvocab
P=${P:-50}; LR=${LR:-1e-5}; BS=${BS:-2}; GA=${GA:-4}; EPOCHS=${EPOCHS:-240}
SAVE_DIR=${SAVE_DIR:-saves}
RETAIN_LOGS=${RETAIN_LOGS:-$SAVE_DIR/eval/tofu_Llama-2-7b-chat-hf_${SPLIT}_ref_${RETAIN}/TOFU_EVAL.json}
N_EX=$((N * 40))                              # 40 QA pairs per percent of TOFU's 4000
STEPS=$(( EPOCHS * ((N_EX + BS * GA - 1) / (BS * GA)) ))
SAVE_STEPS=${SAVE_STEPS:-$STEPS}
EVAL_STEPS=${EVAL_STEPS:-1000}
FULL=open-unlearning/tofu_Llama-2-7b-chat-hf_full
TASK=${TASK:-tofu_7b_${SPLIT}_shred_${OBJECTIVE}_p${P}_bs${BS}x${GA}_lr${LR}}
[[ -f $RETAIN_LOGS ]] || { echo "missing $RETAIN_LOGS: run scripts/tofu/eval_reference.sh first"; exit 1; }

python src/train.py --config-name=unlearn \
  experiment=unlearn/tofu/default.yaml \
  forget_split=$SPLIT retain_split=$RETAIN holdout_split=$HOLDOUT \
  model=Llama-2-7b-chat-hf \
  model.model_args.pretrained_model_name_or_path=$FULL \
  model.tokenizer_args.pretrained_model_name_or_path=$FULL \
  model.model_args.attn_implementation=sdpa \
  trainer=ShredFF \
  trainer.method_args.demote_pct=$P \
  trainer.method_args.top_k=64 \
  trainer.method_args.alpha=0.0 \
  trainer.method_args.objective=$OBJECTIVE \
  trainer.args.per_device_train_batch_size=$BS \
  trainer.args.gradient_accumulation_steps=$GA \
  trainer.args.learning_rate=$LR \
  +trainer.args.max_steps=$STEPS \
  trainer.args.save_strategy=steps +trainer.args.save_steps=$SAVE_STEPS \
  trainer.args.eval_strategy=steps +trainer.args.eval_steps=$EVAL_STEPS \
  retain_logs_path=$RETAIN_LOGS \
  task_name=$TASK paths.output_dir=$SAVE_DIR/unlearn/$TASK
# In-training evals land in $SAVE_DIR/unlearn/$TASK/checkpoint-<step>/evals/TOFU_SUMMARY.json
