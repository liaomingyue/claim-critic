#!/bin/bash
# 用户模拟器的两个奖励模型，一台 5090 从头到尾（结束关机）：
#   1. 标注补齐（run_cs_simsat.sh，不关机）：满意度 labelsat、完成度检查点 checkpoints + labelcomp
#   2. 停 vLLM，训过程分类器（proc：正常 / 不忠实 / 不满意，少数类全要、正常抽到共 1300 条）
#   3. 训完成度分类器（comp：每个检查点 做到 / 没做到，没做到全要、做到抽到共 1100 条）
#   每个模型 2 轮，每轮末在测试集（全标、不抽样）上报 AUC / 组内 AUC。LoRA 存到共享盘 ckpt_bak。结束写 CS_SIMRM_DONE。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; O=outputs/rt/cs/sim_label; LOG=$A/cs_simrm.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fin() { log "CS_SIMRM_DONE"; sync; [ -n "$NO_SHUTDOWN" ] || shutdown -h now; exit 0; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
log "start simrm"
if [ ! -s $O/train/labelcomp_parsed.jsonl ] || [ ! -s $O/test/labelcomp_parsed.jsonl ]; then
  NO_SHUTDOWN=1 bash $S/run_cs_simsat.sh >> $LOG 2>&1
  grep -a "SAT_REPORT\|COMP_REPORT\|CHECKPOINTS\|FAILED" $A/cs_simsat.log | while read l; do log "label: $l"; done
fi
[ -s $O/train/labelcomp_parsed.jsonl ] && [ -s $O/train/labelsat.jsonl ] || { log "CS_SIMRM FAILED: labels missing"; fin; }
pkill -f "vllm serve" ; for i in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1000 ] && break; sleep 3; done
export PYTHONHASHSEED=0 PYTHONPATH=. PYTHONIOENCODING=utf-8 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source $S/setup_tau2.sh > /dev/null 2>&1; export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "CS_SIMRM FAILED: 9b"; fin; }; B9=$A/models/Qwen3.5-9B
for t in proc comp; do
  CK=$A/ckpt/cs-simrm-$t; OUT=$FS/ckpt_bak/cs-simrm-$t
  if [ ! -f $OUT/simrm_manifest.json ]; then
    $PY -u -m cs_agent.sim_rm train --task $t --base $B9 --train_dir $O/train --test_dir $O/test --out $CK >> $LOG 2>&1 || { log "train $t FAILED"; continue; }
    mkdir -p $OUT && rsync -a $CK/ $OUT/ || log "save $t FAILED"
  fi
  log "$(grep -a "^SIMRM $t" $LOG | tail -1)"
  grep -a '^EPOCH' $LOG | tail -2 | while read l; do log "$t $l"; done
  $PY -u -m cs_agent.sim_rm eval --task $t --base $B9 --ckpt $OUT --test_dir $O/test --out $O/test/scores_$t.jsonl >> $LOG 2>&1 || log "eval $t FAILED"
  log "$(grep -a "^SIMRM_EVAL $t" $LOG | tail -1)"
done
fin
