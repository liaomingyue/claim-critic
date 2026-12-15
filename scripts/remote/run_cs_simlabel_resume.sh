#!/bin/bash
# 新机器续跑用户模拟器标注：准备 tau2 环境 + 9B、起 vLLM，然后跑 run_cs_simlabel_final.sh（标注结果在共享盘，断点续跑）。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_simlabel_final.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CS_SIMLABEL_FINAL FAILED: setup_tau2"; log "CS_SIMLABEL_FINAL_DONE"; exit 1; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "CS_SIMLABEL_FINAL FAILED: 9b"; log "CS_SIMLABEL_FINAL_DONE"; exit 1; }; B9=$A/models/Qwen3.5-9B
if ! curl -s -m 5 http://127.0.0.1:8000/v1/models | grep -q '"base"'; then
  A=$A/s0 MAX_LORAS=1 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-simlabel.log \
    unused=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || { log "CS_SIMLABEL_FINAL FAILED: vllm"; log "CS_SIMLABEL_FINAL_DONE"; exit 1; }
fi
log "RESUME vllm up"
CONC=${CONC:-64} bash $S/run_cs_simlabel_final.sh
