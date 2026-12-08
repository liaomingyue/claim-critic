#!/bin/bash
# 客服 Agent：痕迹检验（scripts/analysis/cs_artifact_probe.py）。本来就对的客服文字步，插一句无害模板话 / 9B 同义改写，
#   看 critic v2 / v3 会不会判成出错。不训练、不关机。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; LOG=$A/cs_artifact_probe.log
R=outputs/rt/cs/relabel; O=$R/card/art; D=outputs/rt/cs/sample_r0
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset VLLM_API_KEY
source $S/setup_tau2.sh || { log "ART FAILED: setup_tau2"; exit 1; }
source $S/models9b.sh; ensure_9b || { log "ART FAILED: 9b copy"; exit 1; }; B9=$A/models/Qwen3.5-9B
EPS="$D/base9_train.jsonl $D/sftB_train.jsonl"; export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
mkdir -p $O
if [ ! -f $O/syn_art_eps.jsonl ]; then
  pkill -f '[v]llm serve'; sleep 10
  A=$A/s1 MAX_LORAS=1 bash $S/serve_loras.sh --gpu 0 --port 8001 --mem 0.9 --max-len 32768 --base $B9 --log $A/vllm-art.log \
    unused=$FS/adapters/gen-ops-zero-9b/adapter >> $LOG 2>&1 || { log "ART FAILED: vllm"; exit 1; }
  $PY -u scripts/analysis/cs_artifact_probe.py build --eps $EPS --apigen outputs/rt/cs/sft_data/sft_A.jsonl --prompt_from $D/base9_train.jsonl \
    --labels $R/steps_cls_v2.jsonl --tok $B9 --out_dir $O >> $LOG 2>&1 || { log "ART FAILED: build"; exit 1; }
  pkill -f '[v]llm serve'; sleep 15
fi
for m in v2 v3; do
  [ -s $O/scores_$m.jsonl ] && continue
  $PY -u -m cs_agent.critic eval --task step --base $B9 --ckpt $FS/adapters/cs-critic-step-$m-9b --data $O/art_steps.jsonl --eps $O/syn_art_eps.jsonl \
    --splits probe probe_apigen --out $O/scores_$m.jsonl >> $LOG 2>&1 || { log "ART FAILED: eval $m"; exit 1; }
done
$PY scripts/analysis/cs_artifact_probe.py report --steps $O/art_steps.jsonl --scores $O/scores_v2.jsonl $O/scores_v3.jsonl --names v2 v3 \
  --out $O/report.json >> $LOG 2>&1
log "ART_DONE"
