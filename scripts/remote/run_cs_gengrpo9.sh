#!/bin/bash
# 客服错误生成器 GRPO 阶段 1（全部 9B）。两台单卡：本脚本是训练机的 JOB（run_train_node.sh 设好 RM_URL / LORA_SYNC_URL / VLLM_API_KEY），
#   推理机（d0944，run_infer_node.sh，配对 runs/pair/csg9）挂 9B 基座 + 判别器 disc（csnat__v1）+ 策略起点 policy_v0（B 清零的 LoRA = 基座）。
#   策略起点 = 9B 基座 + 卡片说明 / 改法提示（cs_agent/gen_data.py PROMPT，给原来那一步，改成要求的错），不做 SFT。
#   提示 = 训练任务成功轨迹里 gold 写操作的位置 × 阶段 1 的卡（I14 I13 I4 I7；none 不进 GRPO）。
#   奖励（train/gen_reward_cs.py，--cs_stage 0 = cs1 旧奖励）：代码判实际类型 = 要求的卡才给分，奖励 = 0.1 + 0.9 × 判别器 P(原样)；否则 0。
#   阶段 1 新奖励（同 RAG）：E=cs2 CS_STAGE=1 TEMPS=sev=cssev__v1,nat=csnat2__v1,opm=csopm__v1,disc=csnat__v1,critic=csstep_lm，
#     推理机 loras 另挂 sev / nat / opm / critic（选项版 v2lm）。
#   设置同 RAG 9B ops 生成器阶段一：lr 2e-5、100 步、每步 16 个提示 × 16 条。
#   放宽版改法（PROMPT_V=2，cs_agent/gen_data.HOW_V2）：训练 / 留出提示里的改法换成 v2 → grpo_prompts_s2.jsonl / stage1_holdout_v2.jsonl。
#   cs4（E=cs4 CS_STAGE=2 PROMPT_V=2）：阶段二 + 明显错系数 + 多样性项（div = csdiv__v1）+ 判别器护栏，EXTRA 见 docs。
#   训完在本机卡上评测：留出任务的阶段 1 提示，每条 4 个，代码类型门 → outputs/rt/cs/gen/sample_grpo_$E_holdout.jsonl
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; FS=/root/autodl-fs; S=scripts/remote; G=outputs/rt/cs/gen; D=outputs/rt/cs/sample_r0
E=${E:-cs1}; LR=${LR:-2e-5}; STEPS=${STEPS:-100}; N=${N:-16}; PPS=${PPS:-16}; LOG=$A/cs_gengrpo_$E.log
TASKS=/autodl-fs/data/env/tau2/data/tau2/domains/retail/tasks.json
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
KEY=${VLLM_API_KEY:-}; REMOTE=${RM_URL:?needs RM_URL (run via run_train_node.sh)}
export PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false PYTHONPATH=. PYTHONIOENCODING=utf-8
source $S/setup_tau2.sh || { log "CSGRPO FAILED: setup_tau2"; exit 1; }
export PATH=$(dirname $PY):/root/miniconda3/bin:$PATH
source $S/models9b.sh; ensure_9b || { log "CSGRPO FAILED: 9b model"; exit 1; }; B9=$A/models/Qwen3.5-9B
free_gpu() { pkill -f '[v]llm serve'; for i in $(seq 1 40); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 1000 ] && break; sleep 3; done; }
Z=$FS/adapters/gen-ops-zero-9b/adapter; INIT=${INIT:-$Z}
PF=$G/grpo_prompts_s1.jsonl; HO=$G/stage1_holdout.jsonl
[ -s $PF ] || $PY - <<'EOF' >> $LOG 2>&1 || { log "CSGRPO FAILED: prompts"; exit 1; }
import json, random, collections
rows = [json.loads(l) for l in open("outputs/rt/cs/gen/stage1_train.jsonl") if json.loads(l)["card"] != "none"]
random.Random("cs_gengrpo|s1").shuffle(rows)
with open("outputs/rt/cs/gen/grpo_prompts_s1.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("CS_GRPO_PROMPTS", len(rows), dict(collections.Counter(r["card"] for r in rows)))
EOF
if [ "${PROMPT_V:-1}" = 2 ]; then
  [ -s $G/grpo_prompts_s2.jsonl ] || $PY -m cs_agent.gen_check relax --prompts $PF --out $G/grpo_prompts_s2.jsonl >> $LOG 2>&1 || { log "CSGRPO FAILED: relax"; exit 1; }
  [ -s $G/stage1_holdout_v2.jsonl ] || $PY -m cs_agent.gen_check relax --prompts $HO --out $G/stage1_holdout_v2.jsonl >> $LOG 2>&1 || { log "CSGRPO FAILED: relax"; exit 1; }
  PF=$G/grpo_prompts_s2.jsonl; HO=$G/stage1_holdout_v2.jsonl
fi
if [ "${PROMPT_V:-1}" = 3 ]; then   # 指定类别版（gen_div.COND，奖励要 --cs_cond_w）
  [ -s $G/grpo_prompts_s3.jsonl ] || $PY -m cs_agent.gen_check cond --prompts $PF --out $G/grpo_prompts_s3.jsonl >> $LOG 2>&1 || { log "CSGRPO FAILED: cond"; exit 1; }
  [ -s $G/stage1_holdout_v3.jsonl ] || $PY -m cs_agent.gen_check cond --prompts $HO --out $G/stage1_holdout_v3.jsonl >> $LOG 2>&1 || { log "CSGRPO FAILED: cond"; exit 1; }
  PF=$G/grpo_prompts_s3.jsonl; HO=$G/stage1_holdout_v3.jsonl
fi
export CS_EPS="$D/base9_train.jsonl $D/sftB_train.jsonl" CS_TASKS=$TASKS CS_POLICY=outputs/rt/cs/claude_arb/policy.txt CS_TOK=$B9
RD=outputs/rt/cs/gen_grpo/$E
if [ ! -d $RD/ckpt/step$STEPS ]; then
  export VLLM_API_KEY=$KEY OPENAI_API_KEY=$KEY
  log "train $E: lr $LR steps $STEPS n $N prompts/step $PPS init $INIT remote $REMOTE"
  CUDA_VISIBLE_DEVICES=0 $PY -u -m train.gen_grpo --vllm_url $REMOTE --base $B9 --init $INIT --prompts $PF --reward cs --cs_stage ${CS_STAGE:-0} --temps ${TEMPS:-disc=csnat__v1} \
    --share 1 --share_mb ${SHARE_MB:-4} --ref_on_vllm 0 --trip 0 --eval_k 0 --max_tokens 768 --pipeline 1 --rm_concurrency 128 \
    --steps $STEPS --lr $LR --n $N --prompts_per_step $PPS --save_every 50 --state_every 50 --version_prefix ${E}_ --out $RD ${EXTRA:-} >> $A/gengrpo_$E.log 2>&1 && log "$E done" || { log "$E FAILED"; tail -5 $A/gengrpo_$E.log | cut -c1-400; exit 1; }
  tail -3 $A/gengrpo_$E.log | cut -c1-400 | sed "s/^/[$E] /" | tee -a $LOG
  cp $A/gengrpo_$E.log $RD/ 2>/dev/null
  for d in $RD/ckpt/step*; do [ -d $d ] && mkdir -p $FS/adapters/gen-cs-grpo-$E/$(basename $d) && rsync -a $d/ $FS/adapters/gen-cs-grpo-$E/$(basename $d)/; done
fi
unset VLLM_API_KEY; export OPENAI_API_KEY=x
P=$FS/adapters/gen-cs-grpo-$E/step$STEPS; [ -d $P/policy ] && P=$P/policy
[ -f $P/adapter_model.safetensors ] || { log "CSGRPO FAILED: no checkpoint $P"; exit 1; }
free_gpu
A=$A/s0 bash $S/serve_loras.sh --gpu 0 --port 8000 --mem 0.9 --max-len 16384 --base $B9 --log $A/vllm-cs-ev.log g=$P >> $LOG 2>&1 || { log "CSGRPO FAILED: eval serve"; exit 1; }
$PY -u -m cs_agent.gen_check sample --model g --tokenizer $B9 --prompts $HO --eps $CS_EPS --tasks $TASKS --n 4 \
  --out $G/sample_grpo_${E}_holdout.jsonl >> $LOG 2>&1 || log "eval sample FAILED"
log "EVAL $(grep -a GEN_SAMPLE $LOG | tail -1)"
free_gpu
log "CSGRPO_DONE $E"
