#!/bin/bash
# Evaluate the TOFU reference models (full = before unlearning, retainXX = the retrained Target).
# The retain model's TOFU_EVAL.json is the reference that PrivLeak and forget quality are measured against.
#   SPLIT=forget10 bash scripts/tofu/eval_reference.sh
set -euo pipefail
SPLIT=${SPLIT:-forget10}
N=$((10#${SPLIT#forget}))
RETAIN=retain$((100 - N)); HOLDOUT=holdout$(printf %02d $N)
SAVE_DIR=${SAVE_DIR:-saves}
for M in full $RETAIN; do
  REPO=open-unlearning/tofu_Llama-2-7b-chat-hf_${M}
  OUT=$SAVE_DIR/eval/tofu_Llama-2-7b-chat-hf_${SPLIT}_ref_${M}
  python src/eval.py experiment=eval/tofu/default.yaml \
    model=Llama-2-7b-chat-hf \
    model.model_args.pretrained_model_name_or_path=$REPO \
    model.tokenizer_args.pretrained_model_name_or_path=$REPO \
    model.model_args.attn_implementation=sdpa \
    forget_split=$SPLIT holdout_split=$HOLDOUT \
    task_name=tofu_7b_${SPLIT}_ref_${M} paths.output_dir=$OUT
done
echo "Reference for PrivLeak: $SAVE_DIR/eval/tofu_Llama-2-7b-chat-hf_${SPLIT}_ref_${RETAIN}/TOFU_EVAL.json"
