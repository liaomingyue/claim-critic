#!/bin/bash
# 客服策略检查点的独立评测（单卡 5090，不占训练机和推理机）：训练还在跑时就评中间版本。
#   一张卡一个 vLLM：9B 基座 = 用户模拟器（model=base），要评的 LoRA 挂在同一个服务上当策略；设置同 run_cs_grpo.sh 的训完评测
#   （τ² retail 测试集 40 任务 × K 次，策略温度 0.6，用户模拟器温度 0）。
#   TAGS="v80 v90"：依次评 $FS/adapters/<RUN>-<tag>-9b；还没拷到共享盘的检查点最多等 WAIT 分钟（训练机那边由本地拷过来）。
#   结果 outputs/rt/cs/<RUN>_<tag>_q9b/test.jsonl + test_rules.json；已有 test.jsonl 的跳过。结束写 CS_POLEVAL_DONE。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; RUN=${RUN:-cs_grpo_v5c}; K=${K:-4}; LOG=$A/cs_poleval.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CS_POLEVAL FAILED: setup_tau2"; exit 1; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "CS_POLEVAL FAILED: 9b"; exit 1; }; B9=$A/models/Qwen3.5-9B
ad() { echo $FS/adapters/$RUN-$1-9b; }
started=0
for tag in ${TAGS:?}; do
  NAME=${RUN}_$tag; EO=outputs/rt/cs/${NAME}_q9b
  [ -s $EO/test.jsonl ] && { log "skip $NAME (done)"; continue; }
  for i in $(seq 1 ${WAIT:-180}); do [ -f $(ad $tag)/adapter_model.safetensors ] && [ -f $(ad $tag)/COPIED ] && break; sleep 60; done
  [ -f $(ad $tag)/COPIED ] || { log "CS_POLEVAL FAILED: no adapter $(ad $tag)"; continue; }
  if [ $started = 0 ]; then
    A=$A/s0 MAX_LORAS=2 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-poleval.log $NAME=$(ad $tag) >> $LOG 2>&1 \
      || { log "CS_POLEVAL FAILED: serve"; exit 1; }
    started=1
  else
    $PY -c "from train.gen_grpo import Server; Server('http://127.0.0.1:8000/v1').load_lora('$NAME', '$(ad $tag)')" >> $LOG 2>&1 || { log "push $NAME FAILED"; continue; }
  fi
  mkdir -p $EO
  $PY -u -m cs_agent.evaluate --policy_url http://127.0.0.1:8000/v1 --policy $NAME --tok $B9 --user_url http://127.0.0.1:8000/v1 --split test --k $K \
    --concurrency ${ECONC:-16} --out $EO/test.jsonl >> $LOG 2>&1 || log "eval $NAME FAILED"
  $PY -c "import json; from cs_agent.rules import summarize; eps=[json.loads(l) for l in open('$EO/test.jsonl')]; s=summarize(eps); open('$EO/test_rules.json','w').write(json.dumps(s, indent=1)); print('RULES', json.dumps(s))" >> $LOG 2>&1
  log "EVAL $NAME $(grep -a EVAL_DONE $LOG | tail -1 | cut -c1-400)"
done
log "CS_POLEVAL_DONE"
