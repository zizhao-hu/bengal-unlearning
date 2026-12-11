#!/bin/bash
# Evaluate the MUSE reference models (target = before unlearning, retrain = the Target).
# The retrain model's MUSE_EVAL.json is the reference that PrivLeak is measured against.
#   SPLIT=News bash scripts/muse/eval_reference.sh
set -euo pipefail
SPLIT=${SPLIT:-News}
SAVE_DIR=${SAVE_DIR:-saves}
for M in target retrain; do
  python src/eval.py experiment=eval/muse/default.yaml data_split=$SPLIT \
    model=Llama-2-7b-hf \
    model.model_args.pretrained_model_name_or_path=muse-bench/MUSE-${SPLIT}_${M} \
    model.tokenizer_args.pretrained_model_name_or_path=NousResearch/Llama-2-7b-hf \
    model.model_args.attn_implementation=sdpa \
    task_name=muse_${SPLIT}_ref_${M} paths.output_dir=$SAVE_DIR/eval/muse_Llama-2-7b-hf_${SPLIT}_ref_${M}
done
echo "Reference for PrivLeak: $SAVE_DIR/eval/muse_Llama-2-7b-hf_${SPLIT}_ref_retrain/MUSE_EVAL.json"
