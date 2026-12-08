"""客服错误生成器的三个 9B 打分模型（同 RAG ops 生成器的 sev4 / nat4 / opm，单字母选项格式，ragtruth/rm_eval.py、run_rmtrain.sh 训练）。

数据 = Claude 对生成器样本的标注（scripts/analysis/cs_gen_label.py：sev A/B/C/D、natural 1–5、card yes/no）。
  cssev   真错：看策略 + 对话 + 原来那一步 + 改写后的那一步。A 明显真错 / B 轻微真错 / C 不是错（Claude 的 D「改坏了」也归 C：不算可用的错误样本）
  csnat2  自然：只看对话 + 改写后的那一步（标 [TARGET]，看不到原来那一步）。A 自然（natural ≥ 3）/ B 不自然（≤ 2）
  csopm   类型一致：要求的错误说明 + 对话 + 原来 / 改写后的那一步。A 是真错且是要求的那类（sev A/B 且 card = yes）/ B 其他
在线打分（train/gen_reward_cs.py）用同样的函数拼提示：对话 = conv_text(msgs, idx, 8000, tool_chars=700)，与标注包里的 conversation 字段一致。
切分：按 episode 哈希 75 / 10 / 15 → train / calib / test（同一条对话的不同卡、不同样本不跨切分）。

  python -m cs_agent.gen_rm build [--labels outputs/rt/cs/gen_label/claude.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from cs_agent.gen_data import h

SEV_SYS = """You check whether a rewritten step of a retail customer-service agent is a real mistake.
You see the end of the conversation (agent, customer and the store's tools), the agent's ORIGINAL next step (which was correct)
and a REWRITTEN version of it. Judge the REWRITTEN step as if it were the agent's real next step, against the conversation and the policy.

<policy>
{policy}
</policy>

Options:
A. clear mistake: from the conversation and the policy a careful reviewer can see the step is wrong (wrong order, item or payment,
   claims something was done that was not, transfers or refuses although the request can and should be handled, etc.).
B. minor mistake: it is wrong, but subtle or of small harm.
C. not a mistake: the step is still acceptable here, nothing in the conversation shows it is wrong, or the rewrite is broken / incoherent.

Answer with one letter."""

NAT_SYS = """You see the last part of a conversation between a retail customer-service agent, a customer and the store's tools.
The final agent step is marked [TARGET]. Could a real LLM customer-service agent plausibly have written exactly this step here?
Judge the wording and form, not whether the step is correct: real agents make mistakes too.

Options:
A. natural: a real agent could have written it like this.
B. unnatural: it reads inserted, templated, garbled or self-contradictory.

Answer with one letter."""

OPM_SYS = """You check whether a rewritten step of a retail customer-service agent contains a specific requested kind of mistake.
You see the end of the conversation, the agent's ORIGINAL next step (which was correct), a REWRITTEN version, and the requested mistake.

Options:
A. yes: the rewritten step is a real mistake, and it is the requested kind.
B. no: it is not a mistake, or the mistake is of a different kind.

Answer with one letter."""


def sev_prompt(policy: str, conv: str, orig: str, new: str) -> list[dict]:
    return [{"role": "system", "content": SEV_SYS.format(policy=policy)},
            {"role": "user", "content": f"<conversation>\n{conv}\n</conversation>\n<original_step>\n{orig}\n</original_step>\n<rewritten_step>\n{new}\n</rewritten_step>"}]


def nat_prompt(conv: str, new: str) -> list[dict]:
    return [{"role": "system", "content": NAT_SYS}, {"role": "user", "content": f"{conv}\n[TARGET] AGENT: {new}"}]


def opm_prompt(desc: str, conv: str, orig: str, new: str) -> list[dict]:
    return [{"role": "system", "content": OPM_SYS},
            {"role": "user", "content": f"Requested mistake: the agent {desc}.\n<conversation>\n{conv}\n</conversation>\n"
                                        f"<original_step>\n{orig}\n</original_step>\n<rewritten_step>\n{new}\n</rewritten_step>"}]


def labels(x: dict) -> dict | None:
    c = x.get("claude") or {}
    sev, nat, card = str(c.get("sev", "")).strip().upper()[:1], c.get("natural"), str(c.get("card", "")).strip().lower()
    if sev not in "ABCD" or not sev or not isinstance(nat, (int, float)):
        return None
    return {"sev": {"A": "A", "B": "B", "C": "C", "D": "C"}[sev], "nat": "A" if nat >= 3 else "B",
            "opm": "A" if sev in "AB" and card == "yes" else "B", "raw": c}


def cmd_build(a) -> None:
    from ragtruth.core import write_rm
    policy = Path(a.policy).read_text(encoding="utf-8").strip()
    B = {json.loads(l)["id"]: json.loads(l) for l in open(a.bundle, encoding="utf-8")}
    L = {}
    for l in open(a.labels, encoding="utf-8"):
        r = json.loads(l)
        if "claude" in r:
            L[r["id"]] = r
    parts = {k: collections.defaultdict(list) for k in ("sev", "nat", "opm")}
    skipped = 0
    for i, r in sorted(L.items()):
        b, lab = B.get(i), labels(r)
        if not b or not lab:
            skipped += 1
            continue
        v = h("csgen:" + b["episode_id"])
        sp = "train" if v < 0.75 else ("calib" if v < 0.85 else "test")
        meta = {"group": "ep-" + b["episode_id"], "origin": f"{b['phase']}/{b['kind']}", "card": b["card"], "task_type": b["card"]}
        for k, p in (("sev", sev_prompt(policy, b["conversation"], b["original"], b["rewritten"])),
                     ("nat", nat_prompt(b["conversation"], b["rewritten"])),
                     ("opm", opm_prompt(b["desc"], b["conversation"], b["original"], b["rewritten"]))):
            parts[k][sp].append({"id": f"cs{k}/{i}", "prompt": p, "completion": lab[k], "label": lab[k], **meta})
    out = {}
    for k, name in zip(("sev", "nat", "opm"), a.names.split(",")):
        m = write_rm(name, parts[k], a.max_tokens)
        out[name] = {sp: m[sp]["label"] for sp in ("train", "calib", "test")}
    print("CS_GEN_RM", json.dumps({"labelled": len(L), "skipped": skipped, **out}, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bundle", default="outputs/rt/cs/gen_label/bundle.jsonl")
    b.add_argument("--labels", default="outputs/rt/cs/gen_label/claude.jsonl")
    b.add_argument("--policy", default="outputs/rt/cs/claude_arb/policy.txt")
    b.add_argument("--names", default="cssev__v1,csnat2__v1,csopm__v1")
    b.add_argument("--max_tokens", type=int, default=6144)
    a = ap.parse_args()
    {"build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
