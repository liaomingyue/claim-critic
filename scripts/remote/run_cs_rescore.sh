#!/bin/bash
# 新奖励（gen_reward_cs --cs_stage 1）重打分：起点（基座 zero9）和 cs1 在留出提示上的样本。
#   一张卡挂 9B 基座 + sev / nat / opm（cs_agent/gen_rm.py 三个 RM）+ disc（csnat__v1）+ critic（选项版 v2lm，共享前缀）。
#   critic 温度先用 1（v2lm 的评测没拟合温度）。结果 → outputs/rt/cs/gen/rescore_s1.json，结束写 RESCORE_DONE。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_rescore.log; G=outputs/rt/cs/gen; D=outputs/rt/cs/sample_r0
TASKS=/autodl-fs/data/env/tau2/data/tau2/domains/retail/tasks.json
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "RESCORE FAILED: setup_tau2"; exit 1; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "RESCORE FAILED: 9b"; exit 1; }; B9=$A/models/Qwen3.5-9B
mkdir -p outputs/rt/rm/csstep_lm/eval; [ -f outputs/rt/rm/csstep_lm/eval/report.json ] || echo '{"temperature": 1.0, "note": "v2lm critic, not fitted"}' > outputs/rt/rm/csstep_lm/eval/report.json
# critic 读字母要 logit_bias 生效后的 logprob：必须开 processed_logprobs（踩过：没开时 critic 全返回 None，重打分里 critic 一列全是 0）
A=$A/s0 VLLM_ARGS="--logprobs-mode processed_logprobs" bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-rescore.log \
  sev=$FS/adapters/cssev__v1-9b/adapter nat=$FS/adapters/csnat2__v1-9b/adapter opm=$FS/adapters/csopm__v1-9b/adapter \
  disc=$FS/adapters/csnat__v1-9b/adapter critic=$FS/ckpt_bak/cs-critic-step-v2lm >> $LOG 2>&1 || { log "RESCORE FAILED: serve"; exit 1; }
export CS_TOK=$B9
SAMPLES=${SAMPLES:-"$G/sample_zero9_holdout.jsonl $G/sample_grpo_cs1_holdout.jsonl"}
$PY -u scripts/analysis/cs_gen_rescore.py --samples $SAMPLES --eps $D/base9_train.jsonl $D/sftB_train.jsonl \
  --tasks $TASKS --policy outputs/rt/cs/claude_arb/policy.txt --temps sev=cssev__v1,nat=csnat2__v1,opm=csopm__v1,disc=csnat__v1,critic=csstep_lm \
  --out ${OUT:-$G/rescore_s1.json} >> $LOG 2>&1 || log "RESCORE FAILED: score"
pkill -f '[v]llm serve'
log "RESCORE_DONE"
