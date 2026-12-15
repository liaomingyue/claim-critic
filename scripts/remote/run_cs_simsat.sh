#!/bin/bash
# 用户模拟器奖励的标注补齐（9B 开思考，单卡 5090）：
#   1. 满意度：忠实度已标过的轮（label9b.jsonl 里的），逐轮标客服问了什么、剧本里已知 / 未知 / 没写、客户回答 / 说不知道 / 没回应 → labelsat.jsonl
#   2. 完成度检查点：每个剧本拆成诉求 / 条件指令 / 结束条件 → checkpoints.jsonl
#   2b. 完成度标签：每段对话逐个检查点判做到没有 → labelcomp.jsonl / labelcomp_parsed.jsonl（训完成度分类器用）
#   3. 重出忠实度 report（分母修正：只算有标注的对话）
#   训练集只标一部分（满意度：说了不知道的轮全标 + 其余抽 700；完成度：300 段对话，2/3 失败），测试集全标。先 test 后 train。结束写 CS_SIMSAT_DONE 并关机（失败也关机）。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; O=outputs/rt/cs/sim_label; LOG=$A/cs_simsat.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fin() { log "CS_SIMSAT_DONE"; sync; [ -n "$NO_SHUTDOWN" ] || shutdown -h now; exit 0; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "CS_SIMSAT FAILED: setup_tau2"; fin; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "CS_SIMSAT FAILED: 9b"; fin; }; B9=$A/models/Qwen3.5-9B
if ! curl -s -m 5 http://127.0.0.1:8000/v1/models | grep -q '"base"'; then
  A=$A/s0 MAX_LORAS=1 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-simsat.log \
    unused=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || { log "CS_SIMSAT FAILED: vllm"; fin; }
fi
for sp in ${SPLITS:-test train}; do
  # 训练集只标够分类器用的量（目标 1000 多条样本：少数类全要，多数类抽）；测试集全标，评测无偏
  SATP=""; COMPN=""; [ $sp = train ] && { SATP="--sat_pool ${SAT_POOL:-700}"; COMPN="--comp_convs ${COMP_CONVS:-300}"; }
  $PY -u scripts/analysis/cs_sim_label.py labelsat --out $O/$sp --tok $B9 --only_labeled $SATP --concurrency ${CONC:-32} ${LIMIT:+--limit $LIMIT} >> $LOG 2>&1 || log "labelsat $sp FAILED"
  log "$(grep -a '^SAT_REPORT' $LOG | tail -1) [$sp]"
  $PY -u scripts/analysis/cs_sim_label.py checkpoints --out $O/$sp --tok $B9 --concurrency ${CONC:-32} >> $LOG 2>&1 || log "checkpoints $sp FAILED"
  log "CHECKPOINTS $sp $(wc -l < $O/$sp/checkpoints.jsonl)"
  $PY -u scripts/analysis/cs_sim_label.py labelcomp --out $O/$sp --tok $B9 $COMPN --concurrency ${CONC:-32} ${LIMIT:+--limit $LIMIT} >> $LOG 2>&1 || log "labelcomp $sp FAILED"
  log "$(grep -a '^COMP_REPORT' $LOG | tail -1) [$sp]"
  attr=outputs/rt/cs/sim_attr_test_v2/label9b.jsonl; [ $sp = train ] && attr=outputs/rt/cs/sim_attr/label9b.jsonl
  $PY scripts/analysis/cs_sim_label.py report --out $O/$sp --attr $attr >> $LOG 2>&1 && log "REPORT $sp $(tr -d '\n ' < $O/$sp/report.json | grep -o '"vs_attribution".*')"
done
fin
