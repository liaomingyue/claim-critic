#!/bin/bash
# 训练集逐句标注的一个分片（SHARD=i/n），单卡 5090；单元已由 run_cs_simlabel.sh 拆好（outputs/rt/cs/sim_label/train/units.jsonl）。
#   失败对话先标；结果 label9b.s<i>.jsonl。结束写 CS_SIMLABEL_SHARD_DONE。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; O=outputs/rt/cs/sim_label/train; LOG=$A/cs_simlabel_shard.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CS_SIMLABEL_SHARD FAILED: setup_tau2"; exit 1; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "CS_SIMLABEL_SHARD FAILED: 9b"; exit 1; }; B9=$A/models/Qwen3.5-9B
if ! curl -s -m 5 http://127.0.0.1:8000/v1/models | grep -q '"base"'; then
  A=$A/s0 MAX_LORAS=1 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-simlabel.log \
    unused=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || { log "CS_SIMLABEL_SHARD FAILED: vllm"; exit 1; }
fi
$PY -u scripts/analysis/cs_sim_label.py label9b --out $O --tok $B9 --concurrency ${CONC:-24} --shard ${SHARD:?} --fail_first >> $LOG 2>&1 || log "label9b shard FAILED"
log "CS_SIMLABEL_SHARD_DONE $SHARD $(wc -l < $O/label9b.s${SHARD%%/*}.jsonl)"
