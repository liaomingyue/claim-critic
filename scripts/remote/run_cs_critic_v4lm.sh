#!/bin/bash
# 选项版步骤 critic v4lm（--head lm，可挂 vLLM，给错误生成器 GRPO 的奖励用）：数据 = steps_cls_v4（v2 自然数据 + cs6 生成器合成的漏判样本 + 孪生），
# 其他设置和 v2lm 完全一样。存到 $FS/ckpt_bak/cs-critic-step-v4lm，结束写 V4LM_DONE，然后自己关机。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_v4lm.log
R=outputs/rt/cs/relabel; D=outputs/rt/cs/sample_r0; O=$R/card/gen_cs6; OUT=$FS/ckpt_bak/cs-critic-step-v4lm
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fail() { log "V4LM FAILED: $*"; sync; shutdown -h now; exit 1; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 OPENAI_API_KEY=x TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source $S/setup_tau2.sh || fail setup
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || fail 9b; B9=$A/models/Qwen3.5-9B
[ -s $R/steps_cls_v4.jsonl ] && [ -s $O/syn_eps.jsonl ] || fail "no v4 data"
CK=$A/ckpt/cs-critic-step-v4lm; RES=
[ ! -f $CK/epoch1/adapter_model.safetensors ] && [ -f $FS/ckpt_bak/v4lm_partial/epoch1/adapter_model.safetensors ] && { mkdir -p $CK && rsync -a $FS/ckpt_bak/v4lm_partial/epoch1 $CK/; }
[ -f $CK/epoch1/adapter_model.safetensors ] && RES="--resume_epoch 1"   # 中断过：从第 1 轮末接着训
log "start v4lm $RES"
$PY -u -m cs_agent.critic train --task step --head lm --base $B9 --data $R/steps_cls_v4.jsonl --eps $D/base9_train.jsonl $D/sftB_train.jsonl $O/syn_eps.jsonl \
  --out $CK --epochs 2 --max_len 16384 $RES >> $LOG 2>&1 || fail train
mkdir -p $OUT && rsync -a $CK/ $OUT/ || fail save
log "V4LM_DONE"
# 主机被提前关掉、没跑完的评测：v4 在留出任务合成样本上的打分 + 痕迹检验汇总
V=$O/eval; HO=$O/holdout
[ -s $V/hogen_v4.jsonl ] || $PY -u -m cs_agent.critic eval --task step --base $B9 --ckpt $FS/adapters/cs-critic-step-v4-9b --data $HO/syn_steps.jsonl --eps $HO/syn_eps.jsonl \
  --splits cand cand_twin --out $V/hogen_v4.jsonl >> $LOG 2>&1 && log "EVAL hogen_v4 $(grep -a CRITIC_EVAL $LOG | tail -1 | cut -c1-600)"
ART=$R/card/art
$PY scripts/analysis/cs_artifact_probe.py report --steps $ART/art_steps.jsonl --scores $V/art_v2.jsonl $V/art_v4.jsonl --names v2 v4 --out $V/art_report.json >> $LOG 2>&1
log "EXTRA_EVAL_DONE"
sync; sleep 5; shutdown -h now
