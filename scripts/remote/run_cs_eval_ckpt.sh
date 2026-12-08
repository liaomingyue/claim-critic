#!/bin/bash
# 生成器中途检查点的留出评测（不占训练机）：
#   1. 一张卡挂 9B 基座 + 检查点 g + 起点 z（gen-ops-zero-9b = 基座），在当前留出提示（stage1_holdout，I13 适用条件修过之后的版本）上各采 4 个，代码类型门
#      → $G/sample_grpo_${TAG}_holdout.jsonl、$G/sample_zero9b_holdout.jsonl（基座重采：旧的 sample_zero9_holdout 早于留出提示重建）
#   2. run_cs_rescore.sh 用阶段一奖励 + critic 给基座 / cs1 / 本检查点重打分 → $G/rescore_${TAG}.json。结束写 CSEVAL_DONE。
#   CK=<检查点 policy 目录> TAG=<名字> bash scripts/remote/run_cs_eval_ckpt.sh
cd ${CODE:-/root/autodl-fs/code/critic_model}
A0=/root/autodl-tmp; A=$A0; FS=/root/autodl-fs; S=scripts/remote; G=outputs/rt/cs/gen; D=outputs/rt/cs/sample_r0; LOG=$A/cs_eval_ckpt.log
TASKS=/autodl-fs/data/env/tau2/data/tau2/domains/retail/tasks.json
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CSEVAL FAILED: setup_tau2"; exit 1; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "CSEVAL FAILED: 9b"; exit 1; }; B9=$A/models/Qwen3.5-9B
CK=${CK:?}; TAG=${TAG:?}; EPS="$D/base9_train.jsonl $D/sftB_train.jsonl"
A=$A/s0 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 16384 --base $B9 --log $A/vllm-cs-ev.log g=$CK z=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || { log "CSEVAL FAILED: serve"; exit 1; }
for m in g z; do
  out=$G/sample_grpo_${TAG}_holdout.jsonl; [ $m = z ] && out=$G/sample_zero9b_holdout.jsonl
  [ -s $out ] && continue
  $PY -u -m cs_agent.gen_check sample --model $m --tokenizer $B9 --prompts $G/stage1_holdout.jsonl --eps $EPS --tasks $TASKS --n 4 --out $out >> $LOG 2>&1 || log "sample $m FAILED"
  log "EVAL $m $(grep -a GEN_SAMPLE $LOG | tail -1 | cut -c1-600)"
done
pkill -f '[v]llm serve'; sleep 5; pkill -9 -f '[V]LLM::EngineCore'; sleep 10
SAMPLES="$G/sample_zero9b_holdout.jsonl $G/sample_grpo_cs1_holdout.jsonl $G/sample_grpo_${TAG}_holdout.jsonl" OUT=$G/rescore_${TAG}.json bash $S/run_cs_rescore.sh >> $LOG 2>&1
log "CSEVAL_DONE $TAG"
