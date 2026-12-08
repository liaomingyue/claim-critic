#!/bin/bash
# 客服 Agent：critic v3 的训练样本准备。不训练、不关机。
#   1. R7 重新合成（带反例：同一句更正插在本来没错的地方，标 ERR）→ $O/syn_r7；训练集任务的 rollout，每卡最多 600 对（纠正 + 反例）
#   2. I7 / I4 / I2：取 v2 判错的候选（run_cs_synth_cand.sh 的打分），连同孪生 → $O/cand/blind_steps.jsonl
#   3. 9B 盲核每组 50 条（scripts/analysis/cs_synth_verify.py）→ $O/cand/verify9b.jsonl
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_v3prep.log
R=outputs/rt/cs/relabel; O=$R/card; D=outputs/rt/cs/sample_r0
TASKS=/autodl-fs/data/env/tau2/data/tau2/domains/retail/tasks.json
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "V3PREP FAILED: setup_tau2"; exit 1; }
source $S/models9b.sh; ensure_9b || { log "V3PREP FAILED: 9b copy"; exit 1; }; B9=$A/models/Qwen3.5-9B
EPS="$D/base9_train.jsonl $D/sftB_train.jsonl"; export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH   # serve_loras.sh 要用 python 和 vllm（镜像环境；远程 nohup 启动时 PATH 里没有）
if [ ! -f $O/syn_r7/syn_eps.jsonl ]; then
  $PY -u -m cs_agent.error_cards synth --eps $EPS --tasks $TASKS --labels $R/steps_cls_v2.jsonl --tok $B9 --cards R7 --split cand \
    --out_dir $O/syn_r7 >> $LOG 2>&1 || { log "V3PREP FAILED: synth R7"; exit 1; }
fi
$PY - <<'EOF' >> $LOG 2>&1
import collections, json, random
R = "outputs/rt/cs/relabel"; O = f"{R}/card"
train = {(r["policy"], r["episode_id"]) for r in map(json.loads, open(f"{R}/steps_cls_v2.jsonl")) if r["split"] == "train"}
# R7：按源轨迹成组（纠正 + 反例），只要训练集任务的 rollout
grp = collections.defaultdict(list)
for r in map(json.loads, open(f"{O}/syn_r7/syn_steps.jsonl")):
    m = r["meta"]
    if (m["src_policy"], m["src_episode"]) in train:
        grp[(m["src_policy"], m["src_episode"])].append(r)
ks = sorted(k for k, v in grp.items() if len(v) == 2)
random.Random(0).shuffle(ks)
st = collections.Counter()
with open(f"{O}/cand/r7_steps.jsonl", "w") as f:
    for k in ks[:600]:
        for r in grp[k]:
            st["R7x" if r["meta"]["info"].get("counter") else "R7"] += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
# I7 / I4 / I2：v2 判错的（目标步预测 ≠ ERR），连同孪生
meta = {r["episode_id"]: r for r in map(json.loads, open(f"{O}/cand/cand_steps.jsonl"))}
blind = set()
for r in map(json.loads, open(f"{O}/cand/scores_cand.jsonl")):
    m = meta.get(r["episode_id"])
    if m and m["meta"]["card"] in ("I7", "I4", "I2") and r["step"] == len(m["steps"]) and max(r["probs"], key=r["probs"].get) != "ERR":
        blind.add(m["meta"]["pair"])
with open(f"{O}/cand/blind_steps.jsonl", "w") as f:
    for r in meta.values():
        if r["meta"]["pair"] in blind:
            st[r["meta"]["card"] + "/" + r["meta"]["variant"]] += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("V3_SET", json.dumps(dict(sorted(st.items()))))
EOF
if ! curl -s -m 5 http://127.0.0.1:8001/v1/models > /dev/null; then
  A=$A/s1 MAX_LORAS=1 bash $S/serve_loras.sh --gpu 0 --port 8001 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-verify.log \
    unused=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || { log "V3PREP FAILED: vllm"; exit 1; }
fi
$PY -u scripts/analysis/cs_synth_verify.py --msgs $O/syn/syn_msgs.jsonl $O/syn_r7/syn_msgs.jsonl --steps $O/cand/blind_steps.jsonl $O/cand/r7_steps.jsonl \
  --out $O/cand/verify9b.jsonl --n 50 >> $LOG 2>&1 || { log "V3PREP FAILED: verify"; exit 1; }
pkill -f '[v]llm serve'
log "V3PREP_DONE $(grep -a '^VERIFY' $LOG | tail -1)"
