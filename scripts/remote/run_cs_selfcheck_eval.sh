#!/bin/bash
# self_check 工具第一步：不训练，给策略加 self_check 工具直接评测（单卡 5090，一个 vLLM：9B 基座 = 用户模拟器 + 理由生成，
#   策略 LoRA 和选项版步骤 critic 挂在同一个服务上）。τ² retail 测试集 40 任务 × K 次，设置同 run_cs_poleval.sh。
#   POL=cs_grpo_v5b-9b（v5b 第 60 步），CRITIC=cs-critic-step-v5lm（温度 1.0，outputs/rt/rm/csstep5_lm）。
#   AUTO=1：每次写操作先自动检查、不执行，策略再提一次才执行（测 critic 信号本身的价值）。
#   结果 outputs/rt/cs/selfcheck[auto]_<POL>_q9b/test.jsonl + test_rules.json。结束写 CS_SELFCHECK_DONE。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; K=${K:-4}; LOG=$A/cs_selfcheck.log
POL=${POL:-cs_grpo_v5b-9b}; CRITIC=${CRITIC:-$FS/ckpt_bak/cs-critic-step-v5lm}; CT=${CT:-1.0}
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CS_SELFCHECK FAILED: setup_tau2"; log "CS_SELFCHECK_DONE"; exit 1; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "CS_SELFCHECK FAILED: 9b"; log "CS_SELFCHECK_DONE"; exit 1; }; B9=$A/models/Qwen3.5-9B
[ -f $FS/adapters/$POL/adapter_model.safetensors ] || { log "CS_SELFCHECK FAILED: no policy $POL"; log "CS_SELFCHECK_DONE"; exit 1; }
[ -f $CRITIC/adapter_model.safetensors ] || { log "CS_SELFCHECK FAILED: no critic $CRITIC"; log "CS_SELFCHECK_DONE"; exit 1; }
if ! curl -s -m 5 http://127.0.0.1:8000/v1/models | grep -q '"base"'; then
  VLLM_ARGS="--logprobs-mode processed_logprobs" A=$A/s0 MAX_LORAS=2 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 \
    --log $A/vllm-selfcheck.log policy=$FS/adapters/$POL critic=$CRITIC >> $LOG 2>&1 || { log "CS_SELFCHECK FAILED: serve"; log "CS_SELFCHECK_DONE"; exit 1; }
fi
EO=outputs/rt/cs/selfcheck${AUTO:+auto}${TAG}_${POL}_q9b; mkdir -p $EO
$PY -m pytest tests/test_self_check_rollout.py -q -x >> $LOG 2>&1 || { log "CS_SELFCHECK FAILED: tests"; log "CS_SELFCHECK_DONE"; exit 1; }
log "START $POL critic=$CRITIC T=$CT k=$K auto=${AUTO:-0}"
$PY -u -m cs_agent.evaluate --policy_url http://127.0.0.1:8000/v1 --policy policy --tok $B9 --user_url http://127.0.0.1:8000/v1 --split test --k $K \
  --self_check ${AUTO:+--auto_write --auto_threshold ${THR:-0.5}} --critic_temp $CT --concurrency ${ECONC:-16} ${LIMIT:+--limit $LIMIT} --out $EO/test.jsonl >> $LOG 2>&1 || log "eval FAILED"
$PY -c "import json; from cs_agent.rules import summarize; eps=[json.loads(l) for l in open('$EO/test.jsonl')]; s=summarize(eps); open('$EO/test_rules.json','w').write(json.dumps(s, indent=1)); print('RULES', json.dumps(s))" >> $LOG 2>&1
log "EVAL $(grep -a EVAL_DONE $LOG | tail -1 | cut -c1-600)"
log "CS_SELFCHECK_DONE"
