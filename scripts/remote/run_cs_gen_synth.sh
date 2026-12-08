#!/bin/bash
# 客服 Agent：错误生成器（GRPO 后，默认 cs6 第 150 步）合成过程 critic 训练样本，重训步骤 critic（v4 = v2 的数据 + 合成样本，超参和 v2 完全一样），和 v2 配对评测。
#   1. 训练任务的提示（grpo_prompts_s2，卡 I14 / I13 / I4 / I7）每条采 $N 个；留出任务的提示（stage1_holdout_v2）用 GRPO 收尾时采的那份
#   2. 门控（cs_agent.gen_synth gate）：代码判的错误类型对 + sev / nat / opm（是这类错）三项 ≥ 0.5；过门的用多样性分类模型（csdiv__v1）标写法；
#      每条提示合格的够 2 个就停（同一提示的样本成批发，吃前缀缓存）
#   3. 转成前缀样本 + 孪生（build，每条提示最多 3 种不同写法）；v2 打分，留漏判的（pick：每卡最多 $CAP 条、一条提示最多一条，按写法配平）
#   4. step_cls（不加 --handoff，同 v2）→ steps_cls_v4；核对 v2 部分和 steps_cls_v2 逐行一致；训练（--epochs 2 --max_len 16384，同 v2）
#   5. 评测 v2 / v4：自然留出集（test + claude）、eval50（Claude 标注）、痕迹检验、留出任务上的生成器合成样本
#   结束写 GSYN_DONE，然后自己关机。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_gen_synth.log
R=outputs/rt/cs/relabel; G=outputs/rt/cs/gen; D=outputs/rt/cs/sample_r0; E=$R/eval50; ART=$R/card/art
GE=${GE:-cs6}; GS=${GS:-150}; N=${N:-8}; CAP=${CAP:-300}
O=$R/card/gen_$GE; HO=$O/holdout; V=$O/eval
V2=$FS/adapters/cs-critic-step-v2-9b; AD=$FS/adapters/cs-critic-step-v4-9b
TASKS=/autodl-fs/data/env/tau2/data/tau2/domains/retail/tasks.json
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fail() { log "GSYN FAILED: $*"; cp $LOG $O/ 2>/dev/null; sync; shutdown -h now 2>/dev/null || /usr/bin/shutdown 2>/dev/null; exit 1; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset VLLM_API_KEY
source $S/setup_tau2.sh || fail setup_tau2
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || fail 9b; B9=$A/models/Qwen3.5-9B; export CS_TOK=$B9
EPS="$D/base9_train.jsonl $D/sftB_train.jsonl"; POL=outputs/rt/cs/claude_arb/policy.txt
P=$FS/adapters/gen-cs-grpo-$GE/step$GS; [ -d $P/policy ] && P=$P/policy
[ -f $P/adapter_model.safetensors ] || fail "no generator $P"
mkdir -p $O $HO $V
TEMPS=sev=cssev__v1,nat=csnat2__v1,opm=csopm__v1,disc=csnat__v1,div=csdiv__v1
log "start: generator $P n $N cap $CAP"
if [ ! -s $O/gated.jsonl ] || [ ! -s $HO/gated.jsonl ]; then
  pkill -f '[v]llm serve'; sleep 10
  A=$A/s0 VLLM_ARGS="--logprobs-mode processed_logprobs" bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-gsyn.log \
    g=$P sev=$FS/adapters/cssev__v1-9b/adapter nat=$FS/adapters/csnat2__v1-9b/adapter opm=$FS/adapters/csopm__v1-9b/adapter \
    disc=$FS/adapters/csnat__v1-9b/adapter div=$FS/adapters/csdiv__v1-9b/adapter >> $LOG 2>&1 || fail serve
  if [ ! -s $O/sample.jsonl ]; then
    $PY -u -m cs_agent.gen_check sample --model g --tokenizer $B9 --prompts $G/grpo_prompts_s2.jsonl --eps $EPS --tasks $TASKS --n $N \
      --out $O/sample.jsonl >> $LOG 2>&1 || fail sample
    log "SAMPLE train $(grep -a GEN_SAMPLE $LOG | tail -1 | cut -c1-700)"
  fi
  # 门控：每条提示合格的够 2 个就停；gated_part.jsonl = 之前逐个打分版跑了一部分的结果，直接沿用
  [ -s $O/gated.jsonl ] || { $PY -u -m cs_agent.gen_synth gate --samples $O/sample.jsonl --eps $EPS --tasks $TASKS --policy $POL --temps $TEMPS \
      --resume $(ls $O/gated_part.jsonl 2>/dev/null) --out $O/gated.jsonl >> $LOG 2>&1 || fail gate; log "$(grep -a '^GATE' $LOG | tail -1)"; }
  [ -s $HO/gated.jsonl ] || { $PY -u -m cs_agent.gen_synth gate --samples $G/sample_grpo_${GE}_holdout.jsonl --eps $EPS --tasks $TASKS --policy $POL --temps $TEMPS \
      --out $HO/gated.jsonl >> $LOG 2>&1 || fail "gate holdout"; log "holdout $(grep -a '^GATE' $LOG | tail -1)"; }
  pkill -f '[v]llm serve'; sleep 10; pkill -9 -f '[V]LLM::EngineCore'; sleep 10
fi
for d in $O $HO; do
  [ -s $d/syn_eps.jsonl ] || { $PY -u -m cs_agent.gen_synth build --gated $d/gated.jsonl --eps $EPS --tasks $TASKS --tok $B9 --out_dir $d >> $LOG 2>&1 || fail "build $d"; }
done
log "$(grep -a '^BUILD' $LOG | tail -2 | tr '\n' ' ')"
ev() {   # $1 adapter，$2 输出，$3 数据，$4 eps，$5.. splits
  local ad=$1 nm=$2 dt=$3 ep=$4; shift 4
  [ -s $nm ] && return 0
  $PY -u -m cs_agent.critic eval --task step --base $B9 --ckpt $ad --data $dt --eps $ep --splits "$@" --out $nm >> $LOG 2>&1 || { log "eval $nm FAILED"; return 1; }
  log "EVAL $nm $(grep -a CRITIC_EVAL $LOG | tail -1 | cut -c1-1200)"
}
ev $V2 $O/scores_cand_v2.jsonl $O/syn_steps.jsonl $O/syn_eps.jsonl cand || fail "eval cand"
$PY -u -m cs_agent.gen_synth pick --dir $O --scores $O/scores_cand_v2.jsonl --cap $CAP >> $LOG 2>&1 || fail pick
log "$(grep -a '^PICK' $LOG | tail -1)"
$PY -m cs_agent.step_cls --steps $R/steps_v2.jsonl --extra $O/train_extra.jsonl --out $R/steps_cls_v4.jsonl >> $LOG 2>&1 || fail step_cls
$PY - <<'EOF' >> $LOG 2>&1 || fail "v2 part differs"
import json
a = [l for l in open("outputs/rt/cs/relabel/steps_cls_v2.jsonl")]
b = [l for l in open("outputs/rt/cs/relabel/steps_cls_v4.jsonl")]
assert b[: len(a)] == a, "steps_cls_v4 的自然数据部分和 steps_cls_v2 不一致"
print("V4_DATA same v2 part", len(a), "extra", len(b) - len(a))
EOF
log "$(grep -a '^V4_DATA' $LOG | tail -1)"
if [ ! -f $AD/head.pt ]; then
  $PY -u -m cs_agent.critic train --task step --base $B9 --data $R/steps_cls_v4.jsonl --eps $EPS $O/syn_eps.jsonl --out $A/ckpt/cs-critic-step-v4 \
    --epochs 2 --max_len 16384 >> $LOG 2>&1 || fail train
  mkdir -p $AD && rsync -a $A/ckpt/cs-critic-step-v4/ $AD/ || fail save
fi
log "trained: $(grep -a '^CRITIC \|CRITIC_DONE' $LOG | tail -2 | cut -c1-500 | tr '\n' ' ')"
for m in v2 v4; do
  AM=$V2; [ $m = v4 ] && AM=$AD
  ev $AM $V/nat_$m.jsonl $R/steps_cls_v2.jsonl "$EPS" test claude
  ev $AM $V/eval50_$m.jsonl $E/steps_cls_eval50.jsonl "$EPS" test
  ev $AM $V/art_$m.jsonl $ART/art_steps.jsonl $ART/syn_art_eps.jsonl probe probe_apigen
  ev $AM $V/hogen_$m.jsonl $HO/syn_steps.jsonl $HO/syn_eps.jsonl cand cand_twin
done
$PY scripts/analysis/cs_artifact_probe.py report --steps $ART/art_steps.jsonl --scores $V/art_v2.jsonl $V/art_v4.jsonl --names v2 v4 --out $V/art_report.json >> $LOG 2>&1
cp $LOG $O/
log "GSYN_DONE"
sync; sleep 5; shutdown -h now 2>/dev/null || /usr/bin/shutdown 2>/dev/null
