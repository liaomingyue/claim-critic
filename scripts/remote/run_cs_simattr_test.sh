#!/bin/bash
# 测试集失败轨迹归因（客服 / 用户模拟器 / 任务），9B 逐条判，同 run_cs_simattr.sh 的提示词和思考预算。
#   POLS="base9=base_q9b v5b=cs_grpo_v5b_final_q9b"：名字=outputs/rt/cs 下的评测目录（读 test.jsonl）。
#   结果 outputs/rt/cs/sim_attr_test/{bundle,label9b}.jsonl。本机 8000 端口已有 9B 服务就直接用（model=base）。结束写 CS_SIMATTR_TEST_DONE。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; O=outputs/rt/cs/sim_attr_test; IN=$O/in; LOG=$A/cs_simattr_test.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CS_SIMATTR_TEST FAILED: setup_tau2"; exit 1; }
source $S/models9b.sh; ensure_9b || { log "CS_SIMATTR_TEST FAILED: 9b"; exit 1; }; B9=$A/models/Qwen3.5-9B
mkdir -p $IN; names=""
for kv in ${POLS:-base9=base_q9b v5b=cs_grpo_v5b_final_q9b}; do n=${kv%%=*}; cp outputs/rt/cs/${kv#*=}/test.jsonl $IN/${n}_test.jsonl; names="$names $n"; done
$PY -u scripts/analysis/cs_sim_attr.py build --dir $IN --pols $names --split test --out $O >> $LOG 2>&1 || { log "CS_SIMATTR_TEST FAILED: build"; exit 1; }
if ! curl -s -m 5 http://127.0.0.1:8000/v1/models | grep -q '"base"'; then
  A=$A/s0 MAX_LORAS=1 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-simattr.log \
    unused=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || { log "CS_SIMATTR_TEST FAILED: vllm"; exit 1; }
fi
$PY -u scripts/analysis/cs_sim_attr.py label9b --out $O --tok $B9 --url http://127.0.0.1:8000/v1 --concurrency ${CONC:-12} >> $LOG 2>&1 || log "label9b FAILED"
log "CS_SIMATTR_TEST_DONE $(wc -l < $O/label9b.jsonl) labeled"
