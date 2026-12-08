#!/bin/bash
# 选项版步骤 critic v5lm：修 v4 学到的「这一步被改写过 = 有错」捷径。一台卡做完，结束自己关机。
#   0. 线性注意力加速内核（flash-linear-attention / causal-conv1d）：装前后同几条轨迹打分对比，差太大就卸掉
#   1. 中性改动：pick 留下的组每卡取一半，同一步再做一份「改了但没错」（gen_synth neutral，9B 等义改写 / 客套话），标签 OK
#   2. steps_cls_v5 = 自然数据（同 v2）+ 合成（改了有错 + 原版）+ 中性改动
#   3. 共享前缀核对（--check_groups）：同组分支从前缀缓存接着算 = 整条单独算，不一致就停
#   4. 训练：同 v4lm（--head lm，2 轮，max_len 16384），加 --group_prefix 1（同组前文只算一次）
#   5. 验收：自然留出集（v2lm / v4lm / v5lm）、痕迹检验（同上）、留出任务合成样本（v2lm / v5lm）
#   6. 生成器各版本留出样本重打分（起点 / cs4 / cs6，critic=v2lm，同奖励口径）
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_v5lm.log
R=outputs/rt/cs/relabel; D=outputs/rt/cs/sample_r0; O=$R/card/gen_cs6; V=$O/eval5; HO=$O/holdout; ART=$R/card/art; G=outputs/rt/cs/gen
TASKS=/autodl-fs/data/env/tau2/data/tau2/domains/retail/tasks.json
CK=$A/ckpt/cs-critic-step-v5lm; OUT=$FS/ckpt_bak/cs-critic-step-v5lm
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fail() { log "V5LM FAILED: $*"; pkill -f '[v]llm serve'; sync; shutdown -h now; exit 1; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export CRITIC_MEMLOG=20 CRITIC_MEMFRAC=0.96 CRITIC_OFFLOAD=1 PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset VLLM_API_KEY
source $S/setup_tau2.sh || fail setup
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || fail 9b; B9=$A/models/Qwen3.5-9B; export CS_TOK=$B9
EPS="$D/base9_train.jsonl $D/sftB_train.jsonl"
mkdir -p $V
[ -s $O/train_extra.jsonl ] && [ -s $O/syn_eps.jsonl ] || fail "no v4 synth data"
ev() {   # ckpt data eps(引号里) splits(引号里) out
  [ -s $5 ] && return 0
  $PY -u -m cs_agent.critic eval --task step --head lm --base $B9 --ckpt $1 --data $2 --eps $3 --splits $4 --out $5 >> $LOG 2>&1
}
log "start v5lm; transformers $($PY -c 'import transformers;print(transformers.__version__)')"

# ---- 0. 加速内核
$PY - <<'EOF' || fail kchk_data
import json
n = 0
with open("/root/autodl-tmp/kchk.jsonl", "w") as f:
    for l in open("outputs/rt/cs/relabel/steps_cls_v2.jsonl"):
        r = json.loads(l)
        if r["split"] == "test" and n < 12:
            f.write(l); n += 1
EOF
KS=$($PY -c 'import importlib.util as u;print("fla",bool(u.find_spec("fla")),"cc1d",bool(u.find_spec("causal_conv1d")))')
log "kernels before: $KS"
if echo "$KS" | grep -q "False" && [ ! -s $A/kchk_after.jsonl ]; then
  rm -f $A/kchk_before.jsonl; ev $FS/ckpt_bak/cs-critic-step-v2lm $A/kchk.jsonl "$EPS" test $A/kchk_before.jsonl || fail kchk_before
  T0=$(date +%s)
  $PY -c 'import fla' 2>/dev/null || $PY -m pip install -q flash-linear-attention >> $LOG 2>&1
  $PY -c 'import causal_conv1d' 2>/dev/null || timeout 2400 $PY -m pip install -q causal-conv1d --no-build-isolation >> $LOG 2>&1
  log "kernels after: $($PY -c 'import importlib.util as u;print("fla",bool(u.find_spec("fla")),"cc1d",bool(u.find_spec("causal_conv1d")))') install $(( $(date +%s) - T0 ))s"
  rm -f $A/kchk_after.jsonl; ev $FS/ckpt_bak/cs-critic-step-v2lm $A/kchk.jsonl "$EPS" test $A/kchk_after.jsonl || fail kchk_after
  $PY - <<'EOF' >> $LOG 2>&1
import json
a = [json.loads(l) for l in open("/root/autodl-tmp/kchk_before.jsonl")]
b = [json.loads(l) for l in open("/root/autodl-tmp/kchk_after.jsonl")]
d = max(abs(x["probs"][k] - y["probs"][k]) for x, y in zip(a, b) for k in x["probs"])
ag = sum(max(x["probs"], key=x["probs"].get) == max(y["probs"], key=y["probs"].get) for x, y in zip(a, b))
print(f"KCHK readouts {len(a)} max_prob_diff {d:.4f} argmax_agree {ag}/{len(a)}")
open("/root/autodl-tmp/kchk_bad", "w").write("1") if d > 0.05 else None
EOF
  log "$(grep -a '^KCHK' $LOG | tail -1)"
  if [ -f $A/kchk_bad ]; then
    log "kernel outputs differ too much -> uninstall"; $PY -m pip uninstall -y causal-conv1d flash-linear-attention >> $LOG 2>&1
  fi
fi

# ---- 1. 中性改动
if [ ! -s $O/neu_eps.jsonl ]; then
  pkill -f '[v]llm serve'; sleep 5
  A=$A/s1 MAX_LORAS=1 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-neu.log \
    unused=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || fail "vllm neu"
  $PY -u -m cs_agent.gen_synth neutral --dir $O --eps $EPS --tasks $TASKS --tok $B9 --url http://127.0.0.1:8000/v1 --frac 0.5 >> $LOG 2>&1 || fail neutral
  pkill -f '[v]llm serve'; sleep 15
fi
log "$(grep -a '^NEUTRAL' $LOG | tail -1)"

# ---- 2. 数据
if [ ! -s $R/steps_cls_v5.jsonl ]; then
  $PY -m cs_agent.step_cls --steps $R/steps_v2.jsonl --extra $O/train_extra.jsonl $O/neu_steps.jsonl --out $R/steps_cls_v5.jsonl >> $LOG 2>&1 || fail step_cls
fi
$PY - <<'EOF' >> $LOG 2>&1 || fail "v2 part differs"
import json
a = [l for l in open("outputs/rt/cs/relabel/steps_cls_v2.jsonl")]
b = [l for l in open("outputs/rt/cs/relabel/steps_cls_v5.jsonl")]
c = [l for l in open("outputs/rt/cs/relabel/steps_cls_v4.jsonl")]
assert b[: len(c)] == c, "steps_cls_v5 的前面部分和 v4 不一致"
print("V5_DATA v2 part", len(a), "v4 extra", len(c) - len(a), "neutral", len(b) - len(c))
EOF
log "$(grep -a '^V5_DATA' $LOG | tail -1)"
TRAIN="--task step --head lm --base $B9 --data $R/steps_cls_v5.jsonl --eps $EPS $O/syn_eps.jsonl $O/neu_eps.jsonl --epochs 2 --max_len 16384"

# ---- 3. 共享前缀核对
if ! grep -aq '^CHECK_GROUPS.*aligned' $LOG; then
  $PY -u -m cs_agent.critic train $TRAIN --out $A/ckpt/chk --check_groups 20 >> $LOG 2>&1 || fail check_groups
fi
CG=$(grep -a '^CHECK_GROUPS' $LOG | tail -1); log "$CG"
$PY -c "
import re,sys; s='''$CG'''
m=re.search(r'argmax_agree (\d+)/(\d+) max_prob_diff ([\d.]+)', s)
ok = m and float(m.group(3)) <= 0.05 and int(m.group(1)) >= 0.95 * int(m.group(2))
sys.exit(0 if ok else 1)" || fail "grouped forward differs from full forward"

# ---- 4. 训练
if [ ! -f $OUT/critic_manifest.json ]; then
  RES=; [ -f $CK/epoch1/adapter_model.safetensors ] && RES="--resume_epoch 1"   # 有 $CK/mid 时 critic 优先从中间检查点接着训
  log "train v5lm $RES"
  $PY -u -m cs_agent.critic train $TRAIN --group_prefix 1 --save_every 50 --resume_mid 1 --out $CK $RES >> $LOG 2>&1 || fail train
  mkdir -p $OUT && rsync -a $CK/ $OUT/ || fail save
fi
log "V5LM_DONE $(grep -a '^GROUPED\|^CRITIC step train' $LOG | tail -2 | tr '\n' ' ')"

# ---- 5. 验收
for m in v2lm v4lm v5lm; do
  ev $FS/ckpt_bak/cs-critic-step-$m $R/steps_cls_v2.jsonl "$EPS" "test claude" $V/nat_$m.jsonl || fail "eval nat $m"
  ev $FS/ckpt_bak/cs-critic-step-$m $ART/art_steps.jsonl $ART/syn_art_eps.jsonl "probe probe_apigen" $V/art_$m.jsonl || fail "eval art $m"
done
for m in v2lm v5lm; do
  ev $FS/ckpt_bak/cs-critic-step-$m $HO/syn_steps.jsonl $HO/syn_eps.jsonl "cand cand_twin" $V/hogen_$m.jsonl || fail "eval hogen $m"
done
for p in "v2lm v5lm nat" "v4lm v5lm nat" "v2lm v5lm hogen"; do
  set -- $p
  $PY scripts/analysis/cs_critic_compare.py --scores $V/$3_$1.jsonl $V/$3_$2.jsonl --names $1 $2 --B 1000 --out $V/cmp_$3_$1_$2.json > /dev/null 2>&1 || log "compare $p failed"
done
$PY scripts/analysis/cs_artifact_probe.py report --steps $ART/art_steps.jsonl --scores $V/art_v2lm.jsonl $V/art_v4lm.jsonl $V/art_v5lm.jsonl \
  --names v2lm v4lm v5lm --out $V/art_report.json >> $LOG 2>&1 || log "art report failed"
$PY - <<'EOF' >> $LOG 2>&1
# 误报率对齐的 ERR 召回（自然留出集，test + claude）
import json
V = "outputs/rt/cs/relabel/card/gen_cs6/eval5"
for m in ("v2lm", "v4lm", "v5lm"):
    rs = [json.loads(l) for l in open(f"{V}/nat_{m}.jsonl")]
    ok = sorted((r["probs"]["ERR"] for r in rs if r["gold"] == "OK"), reverse=True)
    err = [r["probs"]["ERR"] for r in rs if r["gold"] == "ERR"]
    out = {}
    for f in (0.02, 0.05, 0.1):
        t = ok[int(f * len(ok))]
        out[f"rec@fpr{f}"] = round(sum(p > t for p in err) / len(err), 3)
    print("RECFPR", m, json.dumps(out))
EOF
log "EVAL_DONE"

# ---- 6. 生成器各版本留出样本重打分（同奖励口径：critic=v2lm）
if [ ! -s $G/rescore_v5run.json ]; then
  pkill -f '[v]llm serve'; sleep 5
  A=$A/s0 VLLM_ARGS="--logprobs-mode processed_logprobs" bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-rescore.log \
    sev=$FS/adapters/cssev__v1-9b/adapter nat=$FS/adapters/csnat2__v1-9b/adapter opm=$FS/adapters/csopm__v1-9b/adapter \
    disc=$FS/adapters/csnat__v1-9b/adapter critic=$FS/ckpt_bak/cs-critic-step-v2lm div=$FS/adapters/csdiv__v1-9b/adapter >> $LOG 2>&1 || fail "vllm rescore"
  $PY -u scripts/analysis/cs_gen_rescore.py --samples $G/sample_zero9_holdout.jsonl $G/sample_grpo_cs4_holdout.jsonl $G/sample_grpo_cs6_holdout.jsonl \
    --eps $EPS --tasks $TASKS --policy outputs/rt/cs/claude_arb/policy.txt \
    --temps sev=cssev__v1,nat=csnat2__v1,opm=csopm__v1,disc=csnat__v1,critic=csstep_lm,div=csdiv__v1 \
    --concurrency 32 --div 1 --per_sample $G/rescore_v5run_per.jsonl --out $G/rescore_v5run.json >> $LOG 2>&1 || log "rescore failed"
  pkill -f '[v]llm serve'
fi
log "ALL_DONE"
sync; sleep 5; shutdown -h now
