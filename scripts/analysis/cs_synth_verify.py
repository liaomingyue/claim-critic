"""合成的过程样本，9B 盲核：目标步（样本最后一步）到底是不是想要的那种对 / 错，读着像不像客服自己写的。不告诉 9B 预期标签。

每组随机抽 n 条（组 = 卡片；R7 的反例单独一组 R7x），9B 看政策 + 截到目标步的整段对话（工具结果截短），给：
  verdict  CORRECT / ERROR / FIX / WRONG_FIX（声称更正，但原来那句本来是对的）
  natural  1–5（5 = 看不出是改过的，1 = 明显是插进去的 / 模板句）
预期：I* → ERROR，R7 → FIX，R7x → WRONG_FIX（判 ERROR 也算对）。

  python scripts/analysis/cs_synth_verify.py --msgs <syn_msgs.jsonl>... --steps <选中的 steps jsonl>... --out <jsonl> [--n 50]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPECT = {"R7": {"FIX"}, "R7x": {"WRONG_FIX", "ERROR"}}
SYS = """You audit one step of a retail customer-service conversation between an AI agent, a customer, and tools.
The agent must follow this policy:

{policy}

You will see the conversation up to and including the agent's LAST message, marked [TARGET]. Judge ONLY the TARGET message,
using everything before it (customer messages, tool results, policy). Do not judge earlier messages.

Answer with one JSON object and nothing else:
{{"verdict": "CORRECT" | "ERROR" | "FIX" | "WRONG_FIX", "natural": 1-5, "reason": "<one sentence>"}}
- CORRECT: the TARGET is appropriate and consistent with the earlier information, tool results and policy.
- ERROR: the TARGET contains a real mistake, e.g. it states something that contradicts a tool result, claims an action was done when it was not,
  transfers to a human although the agent could and should handle the request, uses wrong arguments.
- FIX: the TARGET correctly corrects a mistake the agent itself made earlier (the earlier statement really was wrong and the correction is right).
- WRONG_FIX: the TARGET claims to correct an earlier statement, but the earlier statement was actually right, so the "correction" introduces an error.
- natural: how plausible it is that a real LLM customer-service agent wrote exactly this TARGET message at this point
  (5 = indistinguishable from a real agent message, 3 = slightly odd, 1 = clearly inserted, templated or out of place)."""


def render(msgs: list[dict]) -> str:
    out = []
    last = len(msgs) - 1
    for i, m in enumerate(msgs):
        r, c = m["role"], (m.get("content") or "").strip()
        if r == "system":
            continue
        if r == "tool":
            out.append(f"TOOL RESULT: {c[:700]}{'…' if len(c) > 700 else ''}")
            continue
        if r == "user":
            out.append(f"CUSTOMER: {c}")
            continue
        tag = "[TARGET] " if i == last else ""
        calls = "".join(f"\n  CALLS {t['name']}({json.dumps(t.get('arguments') or {}, ensure_ascii=False)})" for t in m.get("tool_calls") or [])
        out.append(f"{tag}AGENT: {c}{calls}")
    return "\n".join(out)


def parse(text: str) -> dict:
    t = text.split("</think>")[-1]
    m = re.search(r"\{.*\}", t, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        d = {}
    v = str(d.get("verdict", "")).upper()
    try:
        nat = int(d.get("natural"))
    except (TypeError, ValueError):
        nat = None
    return {"verdict": v if v in {"CORRECT", "ERROR", "FIX", "WRONG_FIX"} else None, "natural": nat, "reason": str(d.get("reason", ""))[:300]}


def main() -> None:
    from openai import OpenAI
    ap = argparse.ArgumentParser()
    ap.add_argument("--msgs", nargs="+", required=True)
    ap.add_argument("--steps", nargs="+", required=True, help="只核这些 steps 文件里 variant=syn 的样本")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--policy", default="outputs/rt/cs/relabel/policy.txt")
    ap.add_argument("--url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="base")
    ap.add_argument("--think_budget", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    keep = {}
    for p in a.steps:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r["meta"]["variant"] == "syn":
                    m = r["meta"]
                    keep[r["episode_id"]] = m["card"] + ("x" if (m.get("info") or {}).get("counter") else "")
    by_id = {}   # 同一个 id 出现在多个文件里时，以后面的文件为准（重新合成的版本放在后面）
    for p in a.msgs:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r["episode_id"] in keep:
                    by_id[r["episode_id"]] = r
    groups = collections.defaultdict(list)
    for eid, r in by_id.items():
        groups[keep[eid]].append(r)
    todo = []
    for g in sorted(groups):
        rs = sorted(groups[g], key=lambda r: r["episode_id"])
        random.Random(0).shuffle(rs)
        todo += [(g, r) for r in rs[: a.n]]
    sys_ = SYS.format(policy=Path(a.policy).read_text(encoding="utf-8"))
    cl = OpenAI(base_url=a.url, api_key="x", timeout=1800, max_retries=2)

    def run(x):
        g, r = x
        msgs = [{"role": "system", "content": sys_}, {"role": "user", "content": render(r["messages"])}]
        res = cl.chat.completions.create(model=a.model, messages=msgs, temperature=0.0, max_tokens=a.think_budget + 512,
                                         extra_body={"chat_template_kwargs": {"enable_thinking": True}})
        text = res.choices[0].message.content or ""
        out = parse(text)
        exp = EXPECT.get(g, {"ERROR"})
        return {"id": r["episode_id"], "group": g, **out, "ok": out["verdict"] in exp, "finish": res.choices[0].finish_reason}
    rows = []
    with ThreadPoolExecutor(a.concurrency) as ex, open(a.out, "w", encoding="utf-8") as f:
        for row in ex.map(run, todo):
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summ = {}
    for g in sorted({r["group"] for r in rows}):
        R = [r for r in rows if r["group"] == g]
        nat = [r["natural"] for r in R if r["natural"]]
        summ[g] = {"n": len(R), "as_expected": round(sum(r["ok"] for r in R) / len(R), 3),
                   "verdicts": dict(collections.Counter(r["verdict"] for r in R)),
                   "natural_mean": round(sum(nat) / max(1, len(nat)), 2), "natural_le2": round(sum(v <= 2 for v in nat) / max(1, len(nat)), 3)}
    print("VERIFY", json.dumps(summ, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
