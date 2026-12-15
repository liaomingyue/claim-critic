#!/bin/bash
# 步骤 critic v6：v5lm 的训练数据 + 写操作标签（和 τ² 标准答案比对，剔除模拟器编造的值）。一台卡做完，结束自己关机。
#   1. 数据：scripts/analysis/cs_write_labels.py → cs_write_steps.py（steps_cls_v6 + 测试集写操作评测 wtest）
#   2. 训练：同 v5lm（--head lm，2 轮，max_len 16384，--group_prefix 1）
#   3. 验收：自然留出集（v5lm / v6，test + claude）、测试集写操作（v5lm / v6，split wtest）；打印写操作 AUC（P(ERR)+P(AFTER_ERR)）
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_v6.log
R=outputs/rt/cs/relabel; D=outputs/rt/cs/sample_r0; O=$R/card/gen_cs6; W=outputs/rt/cs/write_labels; V=$O/eval6
CK=$A/ckpt/cs-critic-step-v6; OUT=$FS/ckpt_bak/cs-critic-step-v6
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fail() { log "V6 FAILED: $*"; sync; shutdown -h now; exit 1; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export CRITIC_MEMLOG=20 CRITIC_MEMFRAC=0.96 CRITIC_OFFLOAD=1 PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset VLLM_API_KEY
source $S/setup_tau2.sh || fail setup
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || fail 9b; B9=$A/models/Qwen3.5-9B; export CS_TOK=$B9
EPS="$D/base9_train.jsonl $D/sftB_train.jsonl"
WEPS="$W/v5b_test.jsonl $W/base_test.jsonl $W/sftB_test.jsonl"   # 测试集任务，三个策略（不带 self_check 工具的轨迹）
mkdir -p $V
ev() {   # ckpt data eps(引号里) splits(引号里) out
  [ -s $5 ] && return 0
  $PY -u -m cs_agent.critic eval --task step --head lm --base $B9 --ckpt $1 --data $2 --eps $3 --splits $4 --out $5 >> $LOG 2>&1
}
log "start v6; transformers $($PY -c 'import transformers;print(transformers.__version__)')"

# ---- 1. 数据
if [ ! -s $R/steps_cls_v6.jsonl ] || [ ! -s $W/wtest_steps.jsonl ]; then
  $PY scripts/analysis/cs_write_labels.py --eps $EPS --split train --out $W/train.jsonl >> $LOG 2>&1 || fail labels
  $PY scripts/analysis/cs_write_steps.py --labels $W/train.jsonl --base $R/steps_cls_v5.jsonl --out $R/steps_cls_v6.jsonl \
    --test_eps $WEPS --test_out $W/wtest_steps.jsonl >> $LOG 2>&1 || fail write_steps
fi
log "$(grep -a '^WRITE_LABELS' $LOG | tail -1)"; log "$(grep -a '^V6_DATA' $LOG | tail -1)"; log "$(grep -a '^WTEST_DATA' $LOG | tail -1)"
TRAIN="--task step --head lm --base $B9 --data $R/steps_cls_v6.jsonl --eps $EPS $O/syn_eps.jsonl $O/neu_eps.jsonl --epochs 2 --max_len 16384"

# ---- 2. 训练
if [ ! -f $OUT/critic_manifest.json ]; then
  RES=; [ -f $CK/epoch1/adapter_model.safetensors ] && RES="--resume_epoch 1"
  log "train v6 $RES"
  $PY -u -m cs_agent.critic train $TRAIN --group_prefix 1 --save_every 50 --resume_mid 1 --out $CK $RES >> $LOG 2>&1 || fail train
  mkdir -p $OUT && rsync -a $CK/ $OUT/ || fail save
fi
log "V6_DONE $(grep -a '^GROUPED\|^CRITIC step train' $LOG | tail -2 | tr '\n' ' ')"

# ---- 3. 验收
[ -s $V/nat_v5lm.jsonl ] || { [ -s $O/eval5/nat_v5lm.jsonl ] && cp $O/eval5/nat_v5lm.jsonl $V/; }
for m in v5lm v6; do
  ev $FS/ckpt_bak/cs-critic-step-$m $R/steps_cls_v2.jsonl "$EPS" "test claude" $V/nat_$m.jsonl || fail "eval nat $m"
  ev $FS/ckpt_bak/cs-critic-step-$m $W/wtest_steps.jsonl "$WEPS" wtest $V/wtest_$m.jsonl || fail "eval wtest $m"
done
$PY scripts/analysis/cs_critic_compare.py --scores $V/nat_v5lm.jsonl $V/nat_v6.jsonl --names v5lm v6 --B 1000 --out $V/cmp_nat_v5lm_v6.json > /dev/null 2>&1 || log "compare nat failed"
$PY - <<'EOF' >> $LOG 2>&1
import json, random
V = "outputs/rt/cs/relabel/card/gen_cs6/eval6"
def auc(pos, neg):
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / max(1, len(pos) * len(neg))
def perr(r):
    return r["probs"]["ERR"] + r["probs"].get("AFTER_ERR", 0)
R = {m: [json.loads(l) for l in open(f"{V}/wtest_{m}.jsonl")] for m in ("v5lm", "v6")}
for m, rs in R.items():
    print("WTEST_AUC", m, "n", len(rs), "err", sum(r["gold"] == "ERR" for r in rs),
          round(auc([perr(r) for r in rs if r["gold"] == "ERR"], [perr(r) for r in rs if r["gold"] != "ERR"]), 4))
key = lambda r: (r["policy"], r["episode_id"], r["step"])
a = {key(r): r for r in R["v5lm"]}; b = {key(r): r for r in R["v6"]}
ks = sorted(set(a) & set(b)); eps = sorted({k[:2] for k in ks}); by = {}
for k in ks:
    by.setdefault(k[:2], []).append(k)
rng = random.Random(0); d = []
for _ in range(1000):
    s = [k for e in (rng.choice(eps) for _ in eps) for k in by[e]]
    pa = [perr(a[k]) for k in s if a[k]["gold"] == "ERR"]; na = [perr(a[k]) for k in s if a[k]["gold"] != "ERR"]
    pb = [perr(b[k]) for k in s if b[k]["gold"] == "ERR"]; nb = [perr(b[k]) for k in s if b[k]["gold"] != "ERR"]
    if pa and na:
        d.append(auc(pb, nb) - auc(pa, na))
d.sort()
print("WTEST_DIFF v6-v5lm", round(sum(d) / len(d), 4), "ci95", round(d[int(0.025 * len(d))], 4), round(d[int(0.975 * len(d))], 4))
for m in ("v5lm", "v6"):
    rs = [json.loads(l) for l in open(f"{V}/nat_{m}.jsonl")]
    ok = sorted((r["probs"]["ERR"] for r in rs if r["gold"] == "OK"), reverse=True)
    err = [r["probs"]["ERR"] for r in rs if r["gold"] == "ERR"]
    out = {f"rec@fpr{f}": round(sum(p > ok[int(f * len(ok))] for p in err) / len(err), 3) for f in (0.02, 0.05, 0.1)}
    out["err_auc"] = round(auc(err, [r["probs"]["ERR"] for r in rs if r["gold"] != "ERR"]), 4)
    print("NAT", m, json.dumps(out))
EOF
grep -a '^WTEST_AUC\|^WTEST_DIFF\|^NAT ' $LOG | tail -6 | while read l; do log "$l"; done
log "ALL_DONE"
sync; sleep 5; shutdown -h now
