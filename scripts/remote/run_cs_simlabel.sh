#!/bin/bash
# 用户模拟器逐句标注（剧本有没有依据），9B 开思考逐轮标。单卡 5090。
#   train：sample_r0 里 base9 / sftB 在训练集上的全部对话（成功 + 失败）；test：测试集归因用的 base9 / v5b 全部对话（留出）。
#   结果 outputs/rt/cs/sim_label/{test,train}/{bundle,units,label9b}.jsonl + report.json。先标 test。结束写 CS_SIMLABEL_DONE。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; O=outputs/rt/cs/sim_label; LOG=$A/cs_simlabel.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CS_SIMLABEL FAILED: setup_tau2"; exit 1; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "CS_SIMLABEL FAILED: 9b"; exit 1; }; B9=$A/models/Qwen3.5-9B
mkdir -p $O/test $O/train
[ -s $O/test/units.jsonl ] || { $PY -u scripts/analysis/cs_sim_attr.py build --all --dir outputs/rt/cs/sim_attr_test/in --pols base9 v5b --split test --out $O/test >> $LOG 2>&1 \
  && $PY -u scripts/analysis/cs_sim_label.py units --bundles $O/test/bundle.jsonl --out $O/test >> $LOG 2>&1; } || { log "CS_SIMLABEL FAILED: test units"; exit 1; }
[ -s $O/train/units.jsonl ] || { $PY -u scripts/analysis/cs_sim_attr.py build --all --dir outputs/rt/cs/sample_r0 --pols base9 sftB --split train --out $O/train >> $LOG 2>&1 \
  && $PY -u scripts/analysis/cs_sim_label.py units --bundles $O/train/bundle.jsonl --out $O/train >> $LOG 2>&1; } || { log "CS_SIMLABEL FAILED: train units"; exit 1; }
log "UNITS test $(wc -l < $O/test/units.jsonl) train $(wc -l < $O/train/units.jsonl)"
if ! curl -s -m 5 http://127.0.0.1:8000/v1/models | grep -q '"base"'; then
  A=$A/s0 MAX_LORAS=1 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-simlabel.log \
    unused=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || { log "CS_SIMLABEL FAILED: vllm"; exit 1; }
fi
for sp in ${SPLITS:-test train}; do
  $PY -u scripts/analysis/cs_sim_label.py label9b --out $O/$sp --tok $B9 --concurrency ${CONC:-24} ${LIMIT:+--limit $LIMIT} ${FIRST:+--first $FIRST} >> $LOG 2>&1 || log "label9b $sp FAILED"
  attr=outputs/rt/cs/sim_attr_test_v2/label9b.jsonl; [ $sp = train ] && attr=outputs/rt/cs/sim_attr/label9b.jsonl
  $PY scripts/analysis/cs_sim_label.py report --out $O/$sp --attr $attr >> $LOG 2>&1
  log "LABELED $sp $(wc -l < $O/$sp/label9b.jsonl)"
done
log "CS_SIMLABEL_DONE"
