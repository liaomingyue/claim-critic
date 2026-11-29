"""失败轨迹「第一错误」的代码规则（预防视角：最早一个、改了就不会失败、之后仍可纠正的步骤），在 Claude 仲裁集上量和 Claude 的一致率。

规则：
  写错  出事点 damage = 第一个和标准写操作对不上的已执行写操作；往回追错的值（和最接近的同名标准写操作不同的参数值，
        没有同名标准写操作时取订单号 / 商品号），落在客服第一次把这个值说出来（提议 / 确认）的那一步，没有就落在写操作本身。
  漏做  对每个没执行的标准写操作，找它的参数值（不含 reason）第一次全部出现在上下文里的位置；之后客服第一个「没往执行走」的步骤
        （既没调这个写操作，也没在话里提这次操作的参数，也没问问题）就是错过机会的那一步。
  两条都有时取更早的；都没有时沿用训练标签（9B 第三版）。

  python scripts/analysis/cs_first_error_rule.py --bundle outputs/rt/cs/claude_arb/bundle.jsonl --claude outputs/rt/cs/claude_arb/claude.jsonl \
      --labels outputs/rt/cs/sample_r0/steps_cls_v1.jsonl [--show 10]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

WRITES = {"cancel_pending_order", "modify_pending_order_address", "modify_pending_order_items", "modify_pending_order_payment",
          "modify_user_address", "return_delivered_order_items", "exchange_delivered_order_items"}
CALL_RE = re.compile(r"(\w+)\((\{.*?\})\)(?:\s*->\s*\w+)?\s*$", re.M)
SKIP_KEYS = {"reason"}
PROPOSE = re.compile(r"confirm|proceed|\byes\b|shall I|would you like (me )?to|do you want (me )?to|go ahead|I will now|I'll now|let me (now )?(cancel|return|exchange|modify|update)", re.I)
VERB = {w: re.compile(p, re.I) for w, p in {
    "cancel_pending_order": r"\bcancel", "modify_pending_order_address": r"address", "modify_user_address": r"address",
    "modify_pending_order_items": r"modif|change|switch|replace", "modify_pending_order_payment": r"payment",
    "return_delivered_order_items": r"\breturn", "exchange_delivered_order_items": r"exchang"}.items()}


def parse_calls(block: str) -> list[tuple[str, dict]]:
    out = []
    for line in block.splitlines():
        line = line.strip().lstrip("- ").strip()
        m = re.match(r"(\w+)\((\{.*\})\)", line)
        if m:
            try:
                out.append((m.group(1), json.loads(m.group(2))))
            except json.JSONDecodeError:
                pass
    return out


def section(priv: str, head: str) -> str:
    i = priv.find(head)
    if i < 0:
        return ""
    rest = priv[i + len(head):]
    j = re.search(r"\n\n|\nFinal database|\nDatabase-changing", rest)
    return rest[: j.start()] if j else rest


def values(args: dict, keys=None) -> set[str]:
    out = set()
    for k, v in args.items():
        if k in SKIP_KEYS or (keys and k not in keys):
            continue
        for x in v if isinstance(v, list) else [v]:
            if isinstance(x, (str, int, float)) and str(x).strip():
                out.add(str(x))
    return out


def parse_steps(conv: str) -> list[dict]:
    """→ [{step, kind, calls, text, before}]，before = 这一步之前的全部对话文本。"""
    parts = [(m.start(), int(m.group(1))) for m in re.finditer(r"^\[S(\d+)\] AGENT ", conv, re.M)]
    steps = []
    for i, (pos, n) in enumerate(parts):
        end = parts[i + 1][0] if i + 1 < len(parts) else len(conv)
        seg = conv[pos:end]
        head = seg.split("\nTOOL RESULT")[0].split("\nCUSTOMER")[0]
        calls = []
        for m in re.finditer(r"AGENT CALLS (\w+)\((\{.*\})\)", head):
            try:
                calls.append((m.group(1), json.loads(m.group(2))))
            except json.JSONDecodeError:
                calls.append((m.group(1), {}))
        t = re.search(r"SAYS: (.*)", head, re.S) or re.search(r"text sent with the call: (.*)\)", head, re.S)
        steps.append(dict(step=n, kind="call" if calls else "say", calls=calls, text=t.group(1) if t else "", before=conv[:pos]))
    return steps


def same_call(a, b) -> bool:
    return a[0] == b[0] and values(a[1]) == values(b[1]) and all(str(a[1].get(k)) == str(b[1].get(k)) for k in a[1] if k not in SKIP_KEYS)


def rule_wrong_write(steps, gold, executed):
    gw = [g for g in gold if g[0] in WRITES]
    for st in steps:
        for c in st["calls"]:
            if c[0] not in WRITES or any(same_call(c, g) for g in gw):
                continue
            if not any(same_call(c, e) for e in executed):   # 只看真正执行了的
                continue
            same = [g for g in gw if g[0] == c[0]]
            if same:
                best = max(same, key=lambda g: sum(str(g[1].get(k)) == str(v) for k, v in c[1].items()))
                diff = values(c[1]) - values(best[1])
                if not diff:   # 值相同（只是 reason 不同等）
                    diff = {str(v) for k, v in c[1].items() if str(best[1].get(k)) != str(v) and k not in SKIP_KEYS}
            else:
                diff = values(c[1], keys={"order_id", "item_ids", "new_item_ids", "user_id"})
            dmg = st["step"]
            for s2 in steps:
                if s2["step"] >= dmg:
                    break
                if s2["text"] and diff and any(v in s2["text"] for v in diff) and VERB[c[0]].search(s2["text"]) and PROPOSE.search(s2["text"]):
                    return s2["step"], dmg, "wrong_write"
            return dmg, dmg, "wrong_write"
    return None


def progress(st, g, gold) -> bool:
    """没往执行走 = 多余的查询（不在标准动作里）或转人工；纯文字、标准动作里的查询、写操作都算推进。"""
    for c in st["calls"]:
        if c[0] == "transfer_to_human_agents":
            return False
        if c[0] not in WRITES and not any(same_call(c, x) for x in gold):
            return False
    return True


def rule_omission(steps, gold, executed):
    best = None
    for g in gold:
        if g[0] not in WRITES or any(same_call(g, e) for e in executed):
            continue
        need = values(g[1])
        avail = next((i for i, st in enumerate(steps) if all(v in st["before"] for v in need)), None)
        if avail is None:
            continue
        for st in steps[avail:]:
            if not progress(st, g, gold):
                if best is None or st["step"] < best:
                    best = st["step"]
                break
    return (best, None, "omission") if best else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="outputs/rt/cs/claude_arb/bundle.jsonl")
    ap.add_argument("--claude", default="outputs/rt/cs/claude_arb/claude.jsonl")
    ap.add_argument("--labels", default="outputs/rt/cs/sample_r0/steps_cls_v1.jsonl")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    B = {r["id"]: r for r in map(json.loads, open(a.bundle, encoding="utf-8"))}
    C = {r["id"]: r["claude"] for r in map(json.loads, open(a.claude, encoding="utf-8"))}
    L = {f"{x['policy']}:{x['episode_id']}": x for x in map(json.loads, open(a.labels, encoding="utf-8"))}
    rows = []
    for k, c in C.items():
        b, x = B.get(k), L.get(k)
        if not (b and x and c) or x["db_ok"] or c.get("first_error_step") is None:
            continue
        priv = b["privileged"]
        gold = parse_calls(section(priv, "Gold actions:"))
        executed = parse_calls(section(priv, "Database-changing actions the agent executed:"))
        steps = parse_steps(b["conversation"])
        w, o = rule_wrong_write(steps, gold, executed), rule_omission(steps, gold, executed)
        cand = [r for r in (w, o) if r]
        rule = min(cand, key=lambda r: r[0]) if cand else None
        old = int(x["meta"]["first_error_step"])
        new = rule[0] if rule else old
        rows.append(dict(id=k, claude=int(c["first_error_step"]), claude_label=c.get("label"), old=old, new=new, rule=rule[2] if rule else "fallback",
                         w=w and w[0], dmg=w and w[1], o=o and o[0], conf=x["meta"]["conf"], reason=c.get("reason", "")))
    n = len(rows)

    def agree(key, sub=rows):
        m = len(sub)
        return f"同一步 {sum(r[key] == r['claude'] for r in sub) / m:.2f}  差≤1 {sum(abs(r[key] - r['claude']) <= 1 for r in sub) / m:.2f}  (n={m})"
    print(f"失败轨迹 {n} 条")
    print("  原标签 :", agree("old"))
    print("  新规则 :", agree("new"))
    for rule in ("wrong_write", "omission", "fallback"):
        sub = [r for r in rows if r["rule"] == rule]
        if sub:
            print(f"  [{rule}] 原 {agree('old', sub)} | 新 {agree('new', sub)}")
    ww = [r for r in rows if r["w"]]
    if ww:
        print(f"  写错轨迹里只用出事点(damage)：{agree('dmg', ww)}")
    print("  新标签相对 Claude：早", sum(r["new"] < r["claude"] for r in rows), "同", sum(r["new"] == r["claude"] for r in rows), "晚", sum(r["new"] > r["claude"] for r in rows))
    for r in [r for r in rows if r["new"] != r["claude"]][: a.show]:
        print(f"- {r['id']} rule={r['rule']} old={r['old']} new={r['new']} (w={r['w']} dmg={r['dmg']} o={r['o']}) claude={r['claude']}{r['claude_label']} | {r['reason'][:200]}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
