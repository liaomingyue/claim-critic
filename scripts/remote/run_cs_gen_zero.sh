#!/bin/bash
# 客服错误生成器起点 + 真假判别器，全部 9B（用户定：生成器、判别器都用 9B）。不关机。
#   生成器不做 SFT：9B 基座 + 卡片说明 / 改法提示，B 清零的 LoRA（gen-ops-zero-9b）= 基座，同 RAG ops 生成器。
#   任务同 RAG gen_v2：给原来那一步（正确），按卡改成这类错（cs_agent/gen_data.py PROMPT）。
#   1. 阶段 1 提示（cs_agent/gen_check.py prompts）
#   2. 基座在留出任务的阶段 1 提示上每条采 4 个，代码判实际错误类型（classify），和要求一致才算合格 → outputs/rt/cs/gen/sample_zero9_holdout.jsonl
#   3. 判别器 csnat__v1（9B 单字母 RM，run_rmtrain.sh；A = 原样，B = 改过）→ $FS/adapters/csnat__v1-9b，报告 outputs/rt/rm/csnat__v1/eval/report.json
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_gen_zero9.log; G=outputs/rt/cs/gen; D=outputs/rt/cs/sample_r0
TASKS=/autodl-fs/data/env/tau2/data/tau2/domains/retail/tasks.json
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "GENZERO9 FAILED: setup_tau2"; exit 1; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "GENZERO9 FAILED: 9b copy"; exit 1; }; B9=$A/models/Qwen3.5-9B
free_gpu() { pkill -f '[v]llm serve'; sleep 5; pkill -9 -f '[V]LLM::EngineCore'; for i in $(seq 1 40); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 1000 ] && break; sleep 3; done; }
EPS="$D/base9_train.jsonl $D/sftB_train.jsonl"; Z=$FS/adapters/gen-ops-zero-9b/adapter
$PY -m cs_agent.gen_check prompts --eps $EPS --labels outputs/rt/cs/relabel/steps_cls_v2.jsonl --tasks $TASKS >> $LOG 2>&1 || { log "GENZERO9 FAILED: prompts"; exit 1; }
log "$(grep -a STAGE1_PROMPTS $LOG | tail -1)"
free_gpu
if [ ! -s $G/sample_zero9_holdout.jsonl ]; then
  A=$A/s0 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 16384 --base $B9 --log $A/vllm-gencs9.log zero=$Z >> $LOG 2>&1 || { log "GENZERO9 FAILED: serve"; exit 1; }
  $PY -u -m cs_agent.gen_check sample --model zero --tokenizer $B9 --prompts $G/stage1_holdout.jsonl --eps $EPS --tasks $TASKS --n 4 \
    --out $G/sample_zero9_holdout.jsonl >> $LOG 2>&1 || { log "GENZERO9 FAILED: sample"; exit 1; }
fi
log "$(grep -a GEN_SAMPLE $LOG | tail -1)"
free_gpu
R=outputs/rt/rm/csnat__v1
if [ ! -f $FS/adapters/csnat__v1-9b/adapter/adapter_model.safetensors ]; then
  [ -d $R/eval ] && mv $R/eval $R/eval_2b   # 之前 2B 版的报告留着对照
  mkdir -p configs/rt/exp; touch $R/READY
  RM=csnat__v1 bash $S/run_rmtrain.sh >> $LOG 2>&1 || { log "GENZERO9 FAILED: disc"; exit 1; }
  mkdir -p $FS/adapters/csnat__v1-9b && rsync -a $A/ckpt/csnat__v1-9b/adapter $FS/adapters/csnat__v1-9b/ || log "disc adapter save FAILED"
fi
log "DISC $(python -c "import json;r=json.load(open('$R/eval/report.json'));print({k:{kk:r[k][kk] for kk in ('auc','option_acc') if kk in r[k]} for k in r if k.startswith('test')})" 2>&1 | tail -1)"
free_gpu
log "GENZERO9_DONE"
