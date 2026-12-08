"""客服过程 critic 的单字母选项版（csstep）：和 RAG 的 RM 同一种格式（ragtruth/rm_eval.py、run_rmtrain.sh），9B LoRA。

为什么换：v2 是 LoRA + 线性头（一条轨迹一次前向、每步结尾读出），训练快，但 vLLM 挂不了，GRPO 当奖励要另写打分服务；
选项版每个目标步一个提示（截到这一步，[TARGET] 标出），输出一个字母，直接挂 vLLM，概率口径和其他 RM 一致（一个全局温度）。

数据和 v2 完全相同（outputs/rt/cs/relabel/steps_cls_v2.jsonl，9B 新规范重标；train_mask = 1 的步骤），类别同 v2：
  A OK  B ERR（第一错误 / 独立错误 / 纠正过的失误）  C AFTER_ERR  D FIX  E TRY（尝试纠正没成功 / 转人工 / 打转）
切分：train 任务 → train（按轨迹哈希 10% 做 calib，拟合温度）；test + claude 任务 → test（OK 随机留 1200 条，其余类别全留，AUC 不受影响）。
train 里 OK 随机留一半（v2 用类别权重 (N/n)^0.5，这里用下采样近似，同时省一半训练量）。

  python -m cs_agent.critic_opt build --eps <rollout jsonl>... [--name csstep__v1]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from cs_agent.gen_data import conv_text, h, load_eps, load_labels

CLS = ["OK", "ERR", "AFTER_ERR", "FIX", "TRY"]
LET = dict(zip(CLS, "ABCDE"))
SYS = """You review one step of a conversation between a retail customer-service agent, a customer and the store's tools.
The agent must follow the store policy below. The step to judge is the agent's last step, marked [TARGET]; judge it using everything before it.

<policy>
{policy}
</policy>

Options:
A. OK: the step is correct and appropriate.
B. ERR: the step is a mistake: it is where the conversation first goes wrong (wrong object or arguments, a wrong statement about tool results
   or policy, a wrong refusal, an unnecessary transfer, not acting when everything needed is there), or it contradicts known facts by itself.
C. AFTER_ERR: an earlier step already went wrong and this step continues on that wrong basis without noticing, though it is consistent with what is known.
D. FIX: the agent notices an earlier mistake of its own and corrects it properly.
E. TRY: the agent notices a problem and tries to fix it but the attempt is wrong or does not work, transfers to a human for a legitimate reason,
   or repeats the same action without new information.

Answer with one letter."""


def row(rid: str, policy: str, msgs: list[dict], label: str, split: str, meta: dict, max_chars: int, tool_chars: int) -> dict:
    user = conv_text(msgs, len(msgs), max_chars, tool_chars=tool_chars, mark_last=True)
    return {"id": rid, "prompt": [{"role": "system", "content": SYS.format(policy=policy)}, {"role": "user", "content": user}],
            "completion": LET[label], "label": LET[label], "cls": label, "split": split, **meta}


def cmd_build(a) -> None:
    rng = random.Random(0)
    policy = Path(a.policy).read_text(encoding="utf-8").strip()
    eps = load_eps(a.eps)
    out = collections.defaultdict(list)
    for r in load_labels(a.labels):
        e = eps.get((r["policy"], r["episode_id"]))
        if not e:
            continue
        sp = ("calib" if h("cal:" + r["episode_id"]) < 0.1 else "train") if r["split"] == "train" else "test"
        for s in r["steps"]:
            if not s.get("train_mask", 1) or s["cls"] not in LET:
                continue
            i = s["idx"]
            meta = {"policy": r["policy"], "episode_id": r["episode_id"], "step": s["step"], "src_split": r["split"]}
            out[sp].append(row(f"{r['policy']}-{r['episode_id']}-{s['step']}", policy, e["messages"][: i + 1], s["cls"], sp, meta, a.max_chars, a.tool_chars))
    # 下采样 OK：train 留一半；test 留 a.test_ok 条
    for sp, keep in (("train", None), ("test", a.test_ok)):
        ok = [x for x in out[sp] if x["cls"] == "OK"]
        rest = [x for x in out[sp] if x["cls"] != "OK"]
        rng.shuffle(ok)
        out[sp] = rest + ok[: (len(ok) // 2 if keep is None else keep)]
    d = Path("outputs/rt/rm") / a.name
    d.mkdir(parents=True, exist_ok=True)
    meta = {"max_tokens": a.max_tokens, "classes": LET}
    for sp, rs in out.items():
        random.Random(sp).shuffle(rs)
        with open(d / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for x in rs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        meta[sp] = {"n": len(rs), "label": dict(collections.Counter(x["cls"] for x in rs))}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("CSSTEP_DATA", json.dumps(meta, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--eps", nargs="+", required=True)
    b.add_argument("--labels", default="outputs/rt/cs/relabel/steps_cls_v2.jsonl")
    b.add_argument("--policy", default="outputs/rt/cs/relabel/policy.txt")
    b.add_argument("--name", default="csstep__v1")
    b.add_argument("--max_chars", type=int, default=19000)
    b.add_argument("--tool_chars", type=int, default=1500)
    b.add_argument("--max_tokens", type=int, default=10240)
    b.add_argument("--test_ok", type=int, default=1200)
    a = ap.parse_args()
    {"build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
