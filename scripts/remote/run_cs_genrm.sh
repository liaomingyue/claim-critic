#!/bin/bash
# 客服错误生成器的三个 9B 打分模型（cs_agent/gen_rm.py，Claude 标注训的）：cssev__v1 真错、csnat2__v1 自然、csopm__v1 类型一致。
#   同 RAG 的 sev4 / nat4 / opm：单字母选项 RM，run_rmtrain.sh（超参同 9B v2，从基座训，vLLM 打分、拟合全局温度、出报告）。
#   数据本地 python -m cs_agent.gen_rm build 建好后上传。三个依次训，adapter → $FS/adapters/<名字>-9b。结束写 CSGENRM_DONE。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_genrm.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CSGENRM FAILED: setup_tau2"; exit 1; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "CSGENRM FAILED: 9b copy"; exit 1; }
free_gpu() { pkill -f '[v]llm serve'; sleep 5; pkill -9 -f '[V]LLM::EngineCore'; for i in $(seq 1 40); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 1000 ] && break; sleep 3; done; }
mkdir -p configs/rt/exp
for RM in ${RMS:-cssev__v1 csnat2__v1 csopm__v1}; do
  R=outputs/rt/rm/$RM
  [ -s $R/train.jsonl ] || { log "CSGENRM FAILED: no data $R"; exit 1; }
  if [ ! -f $FS/adapters/$RM-9b/adapter/adapter_model.safetensors ]; then
    free_gpu; touch $R/READY
    RM=$RM bash $S/run_rmtrain.sh >> $LOG 2>&1 || { log "CSGENRM FAILED: $RM"; exit 1; }
    mkdir -p $FS/adapters/$RM-9b && rsync -a $A/ckpt/$RM-9b/adapter $FS/adapters/$RM-9b/ || log "$RM adapter save FAILED"
  fi
  log "RM $RM $(python -c "import json;r=json.load(open('$R/eval/report.json'));print({k:{kk:r[k][kk] for kk in ('auc','option_acc','T') if kk in r[k]} for k in r})" 2>&1 | tail -1)"
done
free_gpu
log "CSGENRM_DONE"
