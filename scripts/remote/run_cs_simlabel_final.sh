#!/bin/bash
# 用户模拟器逐句标注（定稿配置：思考上限 1024、对话内按轮顺序走前缀缓存）：测试集补完（label9b_fast.jsonl，续跑），
#   训练集成功 / 失败对话各一半（失败对话先标，label9b.jsonl）。两份 report。结束写 CS_SIMLABEL_FINAL_DONE（本地看到后关机）。
cd ${CODE:-/root/autodl-fs/code/critic_model}
A=/root/autodl-tmp; S=scripts/remote; O=outputs/rt/cs/sim_label; LOG=$A/cs_simlabel_final.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
( while kill -0 $$ 2>/dev/null; do touch $A/KEEPALIVE; sleep 60; done ) &
export PYTHONHASHSEED=0 PYTHONPATH=. PYTHONIOENCODING=utf-8 TOKENIZERS_PARALLELISM=false
PY=/root/autodl-fs/env/venv-tau2/bin/python; B9=$A/models/Qwen3.5-9B
curl -s -m 5 http://127.0.0.1:8000/v1/models | grep -q '"base"' || { log "CS_SIMLABEL_FINAL FAILED: no vllm"; log "CS_SIMLABEL_FINAL_DONE"; exit 1; }
$PY -u scripts/analysis/cs_sim_label.py label9b --out $O/test --tok $B9 --concurrency ${CONC:-24} --first $O/test/sim_convs.txt --outname label9b_fast.jsonl >> $LOG 2>&1 || log "label9b test FAILED"
cp $O/test/label9b_fast.jsonl $O/test/label9b_final.jsonl
log "LABELED test $(wc -l < $O/test/label9b_fast.jsonl)"
$PY -u scripts/analysis/cs_sim_label.py label9b --out $O/train --tok $B9 --concurrency ${CONC:-24} --balance ${TRAIN_SEL:---interleave --max_turns 4500} >> $LOG 2>&1 || log "label9b train FAILED"
log "LABELED train $(wc -l < $O/train/label9b.jsonl)"
mv $O/test/label9b.jsonl $O/test/label9b_slow3072.jsonl 2>/dev/null; cp $O/test/label9b_fast.jsonl $O/test/label9b.jsonl
$PY scripts/analysis/cs_sim_label.py report --out $O/test --attr outputs/rt/cs/sim_attr_test_v2/label9b.jsonl >> $LOG 2>&1
$PY scripts/analysis/cs_sim_label.py report --out $O/train --attr outputs/rt/cs/sim_attr/label9b.jsonl >> $LOG 2>&1
log "CS_SIMLABEL_FINAL_DONE"
