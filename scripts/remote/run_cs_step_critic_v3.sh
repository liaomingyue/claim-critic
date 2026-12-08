#!/bin/bash
# 客服 Agent：过程 critic v3 = v2 的数据（9B 新规范重标）按新合并方式（HANDOFF 单独成类，LOOP / TRY 不算损失）
#   + v2 判错的合成盲区样本（I7 / I4 / I2 连同孪生，R7 纠正连同反例；每卡最多 $CAP 对）。超参和 v2 完全一样。不关机。
#   等 run_cs_v3prep.sh 跑完（V3PREP_DONE）再开始。
#   评测（v2 和 v3 都评，同一批文件）：eval50（Claude 标注，--handoff 口径）、合成探针（留出任务 + APIGen）、自然留出集
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_step_critic_v3.log
R=outputs/rt/cs/relabel; O=$R/card; E=$R/eval50; D=outputs/rt/cs/sample_r0
V2=$FS/adapters/cs-critic-step-v2-9b; AD=$FS/adapters/cs-critic-step-v3-9b; CAP=${CAP:-200}
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CAP
while ! grep -qa "V3PREP_DONE\|V3PREP FAILED" $A/cs_v3prep.log 2>/dev/null; do sleep 60; done
grep -qa "V3PREP FAILED" $A/cs_v3prep.log && { log "STEP_V3 FAILED: prep failed"; exit 1; }
source $S/setup_tau2.sh || { log "STEP_V3 FAILED: setup_tau2"; exit 1; }
source $S/models9b.sh; ensure_9b || { log "STEP_V3 FAILED: 9b copy"; exit 1; }; B9=$A/models/Qwen3.5-9B
pkill -f '[v]llm serve'; sleep 15
# 合成样本：每卡最多 CAP 对（成对进出），eps 只留选中的（I 卡来自 syn/，R7 来自 syn_r7/，id 不重叠）
$PY - <<'EOF' >> $LOG 2>&1
import collections, json, os, random
O = "outputs/rt/cs/relabel/card"; cap = int(os.environ["CAP"])
grp = collections.defaultdict(list)
for p in ("blind_steps", "r7_steps"):
    for r in map(json.loads, open(f"{O}/cand/{p}.jsonl")):
        m = r["meta"]
        grp[(m["card"], m["src_policy"], m["src_episode"])].append(r)   # I 卡：syn + 孪生；R7：纠正 + 反例
by = collections.defaultdict(list)
for k in sorted(grp):
    by[k[0]].append(k)
keep, st = [], collections.Counter()
for card, ks in sorted(by.items()):
    random.Random(0).shuffle(ks)
    for k in ks[:cap]:
        for r in grp[k]:
            st[card + ("x" if r["meta"]["info"].get("counter") else "") + "/" + r["meta"]["variant"]] += 1
            keep.append(r)
ids = {r["episode_id"] for r in keep}
with open(f"{O}/cand/train_extra.jsonl", "w") as f:
    for r in keep:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
n = 0
with open(f"{O}/cand/syn_eps_v3.jsonl", "w") as f:
    for src in (f"{O}/syn/syn_eps.jsonl", f"{O}/syn_r7/syn_eps.jsonl"):
        for l in open(src):
            e = json.loads(l)
            if e["episode_id"] in ids and (e["episode_id"].startswith("R7-") == ("syn_r7" in src)):
                f.write(l); n += 1
print("V3_EXTRA", json.dumps(dict(sorted(st.items()))), "eps", n, "of", len(ids))
EOF
$PY -m cs_agent.step_cls --handoff --steps $R/steps_v2.jsonl --extra $O/cand/train_extra.jsonl --out $R/steps_cls_v3.jsonl >> $LOG 2>&1 || { log "STEP_V3 FAILED: step_cls"; exit 1; }
EPS="$D/base9_train.jsonl $D/sftB_train.jsonl"
if [ ! -f $AD/head.pt ]; then
  $PY -u -m cs_agent.critic train --task step --base $B9 --data $R/steps_cls_v3.jsonl --eps $EPS $O/cand/syn_eps_v3.jsonl --out $A/ckpt/cs-critic-step-v3 \
    --epochs 2 --max_len 16384 >> $LOG 2>&1 || { log "STEP_V3 FAILED: train"; exit 1; }
  mkdir -p $AD && rsync -a $A/ckpt/cs-critic-step-v3/ $AD/ || { log "STEP_V3 FAILED: save"; exit 1; }
fi
log "trained: $(grep -a '^CRITIC \|CRITIC_DONE' $LOG | tail -2 | cut -c1-500 | tr '\n' ' ')"
ev() {   # $1 adapter，$2 名字，$3 数据，$4 eps，$5.. splits
  local ad=$1 nm=$2 dt=$3 ep=$4; shift 4
  [ -f $nm ] && return 0
  $PY -u -m cs_agent.critic eval --task step --base $B9 --ckpt $ad --data $dt --eps $ep --splits "$@" --out $nm >> $LOG 2>&1 || { log "eval $nm FAILED"; return 1; }
  log "EVAL $nm $(grep -a CRITIC_EVAL $LOG | tail -1 | cut -c1-1200)"
}
mkdir -p $O/v3; cp -n $O/scores_syn.jsonl $O/v3/probe_v2.jsonl   # v2 的探针分数之前已经有了
for m in v2 v3; do
  AM=$V2; [ $m = v3 ] && AM=$AD
  ev $AM $O/v3/eval50_$m.jsonl $E/steps_cls_eval50_v3.jsonl "$EPS" test
  ev $AM $O/v3/probe_$m.jsonl $O/syn/probe_steps.jsonl $O/syn/syn_eps.jsonl probe probe_apigen
done
ev $AD $O/v3/nat_v3.jsonl $R/steps_cls_v3.jsonl "$EPS" test claude
cp $LOG $O/v3/ 2>/dev/null
log "STEP_V3_DONE"
