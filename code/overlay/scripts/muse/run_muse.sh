#!/bin/bash
# SHRED on MUSE with Llama-2-7b (the setting of the paper's Table 1, MUSE columns).
#   SPLIT=News  bash scripts/muse/run_muse.sh
#   SPLIT=Books bash scripts/muse/run_muse.sh
#
# MUSE documents are long, so these runs use ShredLong: the forget documents (OpenUnlearning's 2048-token
# MUSE_forget items) are cut into CHUNK-token windows, and the first SKIP positions of each window are not
# candidates for demotion. Constant LR 1e-5, adamw_bnb_8bit, bf16, gradient checkpointing, sdpa attention.
#   News : CHUNK=2048 SKIP=0, batch 2            -> 403 steps per epoch
#   Books: CHUNK=512  SKIP=8, batch 2 x accum 16  -> 70 steps per epoch
# The paper's runs had a 50-epoch budget and were evaluated once per epoch; Table 1 reports News at step
# 17732 and Books at step 2870, picked from those per-epoch evaluations. With a constant LR, stopping at
# that step gives the same model, so MAX_STEPS defaults to it.
# The per-epoch evals run without a PrivLeak reference unless RETAIN_LOGS is set, and then PrivLeak is
# relative to an AUC of 0.5 -- that is how the PrivLeak values in Table 1 were computed. Run
# scripts/muse/eval_reference.sh and pass RETAIN_LOGS to measure PrivLeak against the retrained model.
set -euo pipefail
SPLIT=${SPLIT:-News}
case $SPLIT in
  News)  CHUNK=${CHUNK:-2048}; SKIP=${SKIP:-0}; BS=${BS:-2}; GA=${GA:-1};  MAX_STEPS=${MAX_STEPS:-17732} ;;
  Books) CHUNK=${CHUNK:-512};  SKIP=${SKIP:-8}; BS=${BS:-2}; GA=${GA:-16}; MAX_STEPS=${MAX_STEPS:-2870} ;;
  *) echo "SPLIT must be News or Books"; exit 1 ;;
esac
P=${P:-50}; LR=${LR:-1e-5}
SAVE_DIR=${SAVE_DIR:-saves}
RETAIN_LOGS=${RETAIN_LOGS:-null}
TASK=${TASK:-muse_${SPLIT}_shredlong_p${P}_L${CHUNK}_S${SKIP}_bs$((BS * GA))_lr${LR}_steps${MAX_STEPS}}

python src/train.py --config-name=unlearn \
  experiment=unlearn/muse/default.yaml data_split=$SPLIT \
  model=Llama-2-7b-hf \
  model.tokenizer_args.pretrained_model_name_or_path=NousResearch/Llama-2-7b-hf \
  model.model_args.attn_implementation=sdpa \
  trainer=ShredLong \
  trainer.method_args.chunk_size=$CHUNK \
  trainer.method_args.skip_tokens=$SKIP \
  trainer.method_args.demote_pct=$P \
  trainer.args.learning_rate=$LR \
  trainer.args.per_device_train_batch_size=$BS \
  trainer.args.gradient_accumulation_steps=$GA \
  +trainer.args.max_steps=$MAX_STEPS \
  trainer.args.lr_scheduler_type=constant \
  trainer.args.gradient_checkpointing=true \
  trainer.args.optim=adamw_bnb_8bit \
  trainer.args.save_strategy=steps +trainer.args.save_steps=$MAX_STEPS \
  retain_logs_path=$RETAIN_LOGS \
  task_name=$TASK paths.output_dir=$SAVE_DIR/unlearn/$TASK
# Per-epoch evals land in $SAVE_DIR/unlearn/$TASK/checkpoint-<step>/evals/MUSE_SUMMARY.json
