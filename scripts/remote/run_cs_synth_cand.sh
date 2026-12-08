#!/bin/bash
# 客服 Agent：从已合成的样本（run_cs_card_probe.sh 的 $O/syn）里取训练用的候选，过程 critic v2 打分，后面只留它判错的（盲区样本）。不训练、不关机。
#   候选：卡片 $CARDS；源轨迹是训练集任务的 rollout（steps_cls_v2 里 split=train 的轨迹）和 APIGen-MT 对话（去掉探针用过的）；
#         每卡最多 $CAP 对，rollout 优先。只给改过的样本（syn）打分，孪生原样留着，选中了一起进训练集。
#   → $O/cand/cand_steps.jsonl（split=cand），$O/cand/scores_cand.jsonl
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_synth_cand.log
R=outputs/rt/cs/relabel; O=$R/card; AD=$FS/adapters/cs-critic-step-v2-9b
export CARDS=${CARDS:-"I7 R7 I4 I2"} CAP=${CAP:-600}
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source $S/setup_tau2.sh || { log "CAND FAILED: setup_tau2"; exit 1; }
source $S/models9b.sh; ensure_9b || { log "CAND FAILED: 9b copy"; exit 1; }; B9=$A/models/Qwen3.5-9B
mkdir -p $O/cand
$PY - <<'EOF' >> $LOG 2>&1
import collections, json, os, random
R = "outputs/rt/cs/relabel"; O = f"{R}/card"
cards = os.environ["CARDS"].split(); cap = int(os.environ["CAP"])
train = {(r["policy"], r["episode_id"]) for r in map(json.loads, open(f"{R}/steps_cls_v2.jsonl")) if r["split"] == "train"}
probe = {r["meta"]["pair"] for r in map(json.loads, open(f"{O}/syn/probe_steps.jsonl"))}
pairs = collections.defaultdict(list)
for l in open(f"{O}/syn/syn_steps.jsonl", encoding="utf-8"):
    r = json.loads(l); m = r["meta"]
    if m["card"] in cards and m["pair"] not in probe:
        pairs[(m["card"], m["src_policy"], m["pair"])].append(r)
by = collections.defaultdict(lambda: ([], []))
for (card, pol, _), rs in sorted(pairs.items()):
    if pol == "apigen":
        by[card][1].append(rs)
    elif (pol, rs[0]["meta"]["src_episode"]) in train:
        by[card][0].append(rs)
st = collections.Counter()
with open(f"{O}/cand/cand_steps.jsonl", "w", encoding="utf-8") as f:
    for card in cards:
        roll, ap = by[card]
        rng = random.Random(0); rng.shuffle(roll); rng.shuffle(ap)
        for src, groups in (("rollout", roll), ("apigen", ap)):
            for rs in groups[: max(0, cap - st[(card, "rollout")]) if src == "apigen" else cap]:
                st[(card, src)] += 1
                for r in rs:
                    r["split"] = "cand" if r["meta"]["variant"] == "syn" else "cand_twin"
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("CAND_SET", json.dumps({f"{c}/{s}": v for (c, s), v in sorted(st.items())}))
EOF
if [ ! -f $O/cand/scores_cand.jsonl ]; then
  $PY -u -m cs_agent.critic eval --task step --base $B9 --ckpt $AD --data $O/cand/cand_steps.jsonl --eps $O/syn/syn_eps.jsonl --splits cand \
    --out $O/cand/scores_cand.jsonl >> $LOG 2>&1 || { log "CAND FAILED: eval"; exit 1; }
fi
log "EVAL cand $(grep -a CRITIC_EVAL $LOG | tail -1 | cut -c1-400)"
log "CAND_DONE"
