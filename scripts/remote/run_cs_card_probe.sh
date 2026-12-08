#!/bin/bash
# 客服 Agent：按错误卡片测过程 critic v2 的表现，找最差的几类。不训练、不关机。
#   自然：v2 给 steps_cls_v2 的留出任务（test + claude）打分 → $O/scores_nat.jsonl（9B 重标时每条失败轨迹的第一错误已归卡，meta.card）
#   合成探针：已实现算子的卡在留出任务的 rollout（probe）和 APIGen-MT 公开对话（probe_apigen，每卡最多 200 对）上合成，配不改动的孪生
#             → $O/syn/，v2 打分 → $O/scores_syn.jsonl
#   分析在本地：python scripts/analysis/cs_card_v2.py
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_card_probe.log
R=outputs/rt/cs/relabel; O=$R/card; D=outputs/rt/cs/sample_r0; AD=$FS/adapters/cs-critic-step-v2-9b
TASKS=/autodl-fs/data/env/tau2/data/tau2/domains/retail/tasks.json
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source $S/setup_tau2.sh || { log "PROBE FAILED: setup_tau2"; exit 1; }
source $S/models9b.sh; ensure_9b || { log "PROBE FAILED: 9b copy"; exit 1; }; B9=$A/models/Qwen3.5-9B
pkill -f '[v]llm serve'; sleep 5
mkdir -p $O/syn
EPS="$D/base9_train.jsonl $D/sftB_train.jsonl"
if [ ! -f $O/scores_nat.jsonl ]; then
  $PY -u -m cs_agent.critic eval --task step --base $B9 --ckpt $AD --data $R/steps_cls_v2.jsonl --eps $EPS --splits test claude \
    --out $O/scores_nat.jsonl >> $LOG 2>&1 || { log "PROBE FAILED: eval nat"; exit 1; }
  log "EVAL nat $(grep -a CRITIC_EVAL $LOG | tail -1 | cut -c1-600)"
fi
if [ ! -f $O/syn/syn_eps.jsonl ]; then
  $PY -u -m cs_agent.error_cards synth --eps $EPS outputs/rt/cs/sft_data/sft_A.jsonl --prompt_from $D/base9_train.jsonl \
    --tasks $TASKS --labels $R/steps_cls_v2.jsonl --tok $B9 --split probe --out_dir $O/syn >> $LOG 2>&1 || { log "PROBE FAILED: synth"; exit 1; }
  log "synth done"
fi
# 只留留出任务的 rollout（和 step_cls 同一个哈希）；APIGen 每卡随机最多 200 对。成对保留（同一个 pair 的 syn / orig 一起进出）
$PY - <<'EOF' >> $LOG 2>&1
import collections, hashlib, json, random
O = "outputs/rt/cs/relabel/card"
h = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
rows = [json.loads(l) for l in open(f"{O}/syn/syn_steps.jsonl", encoding="utf-8") if l.strip()]
pairs = collections.defaultdict(list)
for r in rows:
    pairs[(r["meta"]["card"], r["meta"]["src_policy"], r["meta"]["pair"])].append(r)
keep, ap = [], collections.defaultdict(list)
for (card, pol, _), rs in sorted(pairs.items()):
    if pol == "apigen":
        ap[card].append(rs)
    elif h("task:" + str(rs[0]["task_id"])) < 0.15:
        keep += rs
for card, groups in sorted(ap.items()):
    random.Random(0).shuffle(groups)
    for rs in groups[:200]:
        for r in rs:
            r["split"] = "probe_apigen"
        keep += rs
with open(f"{O}/syn/probe_steps.jsonl", "w", encoding="utf-8") as f:
    for r in keep:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("PROBE_SET", json.dumps(collections.Counter((r["split"], r["meta"]["card"], r["meta"]["variant"]) for r in keep).most_common()))
EOF
if [ ! -f $O/scores_syn.jsonl ]; then
  $PY -u -m cs_agent.critic eval --task step --base $B9 --ckpt $AD --data $O/syn/probe_steps.jsonl --eps $O/syn/syn_eps.jsonl --splits probe probe_apigen \
    --out $O/scores_syn.jsonl >> $LOG 2>&1 || { log "PROBE FAILED: eval syn"; exit 1; }
  log "EVAL syn $(grep -a CRITIC_EVAL $LOG | tail -1 | cut -c1-600)"
fi
cp $LOG $O/ 2>/dev/null
log "PROBE_DONE"
