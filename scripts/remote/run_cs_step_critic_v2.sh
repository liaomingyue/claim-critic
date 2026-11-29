#!/bin/bash
# 客服 Agent：用 9B 按新步骤规范重标的数据（scripts/analysis/cs_relabel.py build → cs_agent.step_cls → steps_cls_v2.jsonl）重训步骤 critic，
# 超参和旧版（cs-critic-step-9b，steps_cls_v1）完全一样；新旧两版都在 Claude 标注的留出任务评测集（eval50）上评。不关机。
#   adapter + head → $FS/adapters/cs-critic-step-v2-9b；分数 → outputs/rt/cs/relabel/eval50/scores_{old,v2}.jsonl
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_step_critic_v2.log
R=outputs/rt/cs/relabel; E=$R/eval50; D=outputs/rt/cs/sample_r0; AD=$FS/adapters/cs-critic-step-v2-9b; OLD=$FS/adapters/cs-critic-step-9b
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source $S/setup_tau2.sh || { log "STEP_V2 FAILED: setup_tau2"; exit 1; }
source $S/models9b.sh; ensure_9b || { log "STEP_V2 FAILED: 9b copy"; exit 1; }; B9=$A/models/Qwen3.5-9B
pkill -f '[v]llm serve'; sleep 15
EPS="$D/base9_train.jsonl $D/sftB_train.jsonl"
ev() {   # $1 = adapter，$2 = 名字
  [ -f $E/scores_$2.jsonl ] && return 0
  $PY -u -m cs_agent.critic eval --task step --base $B9 --ckpt $1 --data $E/steps_cls_eval50.jsonl --eps $EPS --splits test \
    --out $E/scores_$2.jsonl >> $LOG 2>&1 || { log "eval $2 FAILED"; return 1; }
  log "EVAL $2 $(grep -a CRITIC_EVAL $LOG | tail -1 | cut -c1-900)"
}
ev $OLD old
if [ ! -f $AD/head.pt ]; then
  $PY -u -m cs_agent.critic train --task step --base $B9 --data $R/steps_cls_v2.jsonl --eps $EPS --out $A/ckpt/cs-critic-step-v2 \
    --epochs 2 --max_len 16384 >> $LOG 2>&1 || { log "STEP_V2 FAILED: train"; exit 1; }
  mkdir -p $AD && rsync -a $A/ckpt/cs-critic-step-v2/ $AD/ || { log "STEP_V2 FAILED: save"; exit 1; }
fi
log "trained: $(grep -a '^CRITIC \|CRITIC_DONE' $LOG | tail -2 | cut -c1-400 | tr '\n' ' ')"
ev $AD v2
cp $LOG $E/ 2>/dev/null
log "STEP_V2_DONE"
