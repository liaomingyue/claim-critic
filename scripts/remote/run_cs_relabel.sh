#!/bin/bash
# 客服 Agent：按新步骤规范用 9B 重标（scripts/analysis/cs_relabel.py），多机分片：SHARDS / SHARD 环境变量。可续跑。
# 先等 outputs/rt/cs/relabel/GO 出现（试标对比通过后本地写入），再开始全量。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; O=outputs/rt/cs/relabel; LOG=$A/cs_relabel.log
SHARDS=${SHARDS:-1}; SHARD=${SHARD:-0}
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CS_RELABEL FAILED: setup_tau2"; exit 1; }
source $S/models9b.sh; ensure_9b || { log "CS_RELABEL FAILED: 9b copy"; exit 1; }; B9=$A/models/Qwen3.5-9B
if ! curl -s -m 5 http://127.0.0.1:8001/v1/models > /dev/null; then
  A=$A/s1 MAX_LORAS=1 bash $S/serve_loras.sh --gpu 0 --port 8001 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-relabel.log \
    unused=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || { log "CS_RELABEL FAILED: vllm"; exit 1; }
fi
log "vllm ready; waiting for $O/GO"
while [ ! -f $O/GO ]; do sleep 30; done
$PY -u scripts/analysis/cs_relabel.py label9b --out $O/label9b_s$SHARD.jsonl --tok $B9 --shards $SHARDS --shard $SHARD --concurrency ${CONC:-16} >> $LOG 2>&1 || log "relabel FAILED"
log "CS_RELABEL_DONE shard $SHARD/$SHARDS"
