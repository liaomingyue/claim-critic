#!/bin/bash
# 客服 Agent：失败轨迹归因（客服 / 用户模拟器 / 任务没写清），9B 逐条判（scripts/analysis/cs_sim_attr.py）。可续跑；跑完由 bootstrap 关机。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; O=outputs/rt/cs/sim_attr; LOG=$A/cs_simattr.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CS_SIMATTR FAILED: setup_tau2"; exit 1; }
source $S/models9b.sh; start_9b_bg
$PY -u scripts/analysis/cs_sim_attr.py build --out $O >> $LOG 2>&1 || { log "CS_SIMATTR FAILED: build"; exit 1; }
ensure_9b || { log "CS_SIMATTR FAILED: 9b copy"; exit 1; }; B9=$A/models/Qwen3.5-9B
if ! curl -s -m 5 http://127.0.0.1:8001/v1/models > /dev/null; then
  A=$A/s1 MAX_LORAS=1 bash $S/serve_loras.sh --gpu 0 --port 8001 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-simattr.log \
    unused=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || { log "CS_SIMATTR FAILED: vllm"; exit 1; }
fi
$PY -u scripts/analysis/cs_sim_attr.py label9b --out $O --tok $B9 --concurrency ${CONC:-12} >> $LOG 2>&1 || log "label9b FAILED"
$PY -u scripts/analysis/cs_sim_attr.py report --out $O >> $LOG 2>&1
cp $LOG $O/ 2>/dev/null
log "CS_SIMATTR_DONE"
