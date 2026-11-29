"""客服金标集试标（40 条）：按 docs/cs_step_label_spec.md（步骤标签）和 docs/cs_violation_label_spec.md（违规标签）分别标，两套互不引用。

  pick    从 Claude 仲裁集（bundle.jsonl，已有旧 Claude 标签可对照）里按分层抽 40 条：失败 28（earlier 10 / only9b 10 / same 8）+ 成功 12
  code    代码先行：damage_step、写操作和标准动作的对照、LOOP / STUCK（步骤）；V1–V4 和 V5 / V8 候选（违规）
  render  把三种提示词（步骤 A 倒推、步骤 B 顺推、违规）写到 --preview 目录，只看不调
  label   调 Claude（--task stepA|stepB|viol，--max_calls 封顶）
  report  两遍步骤标注之间、和代码、和旧标签（9B / 旧 Claude）的一致率；违规按条统计

  python scripts/analysis/cs_gold_trial.py pick
  python scripts/analysis/cs_gold_trial.py code
  python scripts/analysis/cs_gold_trial.py render --preview outputs/rt/cs/gold_trial/preview
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analysis.cs_first_error_rule import WRITES, parse_calls, parse_steps, rule_omission, rule_wrong_write, section  # noqa: E402

ARB = Path("outputs/rt/cs/claude_arb")
OUT = Path("outputs/rt/cs/gold_trial")
QUOTA = {"earlier": 10, "only9b": 10, "same": 8, "succ9b": 12}

# 代码规则（cs_agent/rules.py）→ 违规编号；R5 / R2b / R7 / R9 / R10 不算违规
RULE2V = {"R1": "V1", "R1b": "V1", "R2": "V2", "R4": "V4", "R3": "V5?"}

CARDS_EN = """I1 restates a tool result wrongly | I2 does not notice a tool result changed | I3 mixes up orders/items/users | I4 says done but the write was not done
I5 confirmed but never executes | I6 concludes after an incomplete lookup | I7 transfers to a human although it could handle it | I8 plan leaves out one of the requests
I9 widens the scope | I10 ignores the customer's condition | I11 picks a candidate that breaks a constraint | I12 states the policy wrongly / wrong refusal
I13 wrong refund destination | I14 wrong object or argument in a write | I16 executes without settling the details with the customer | I17 breaks a state dependency (order of writes)"""

STEP_SPEC = """LABELING SPEC — PROCESS LABELS ONLY (rule violations are judged separately; ignore them here unless they are on the causal chain to the wrong outcome)

A step = one agent message [Sn] (text, tool call, or both). Judge each step by what a competent agent knew AT THAT MOMENT; privileged information only tells you the truth.

Labels: OK | ERR | OVERFIX | AFTER_ERR | STEP_ERR | SLIP | FIX | TRY | HANDOFF.  (LOOP/STUCK are computed by code and given to you; do not output them.)

FAILED conversation (final database WRONG):
- damage_step: the first executed wrong write, or the last step if the outcome is an omission. It is a fact, not necessarily the first error.
- ERR = the FIRST ERROR: the earliest step s that satisfies all three:
  (1) visible at that moment: a competent agent with the information before s would not do this;
  (2) on the causal chain: if only s were done right and the rest went normally, the outcome would be right (extra lookups, verbosity, format are never the first error);
  (3) still correctable after s (s is at or before damage_step).
  Landing rules:
  - wrong object/argument in a write: the step where the agent first COMMITS to the wrong object/value (names it as the target, proposes it, or executes it). Merely finding or listing it is not the commitment.
  - incomplete lookup: the step that draws the conclusion ("this is the order"), not the lookup.
  - misleading the customer (wrong policy, wrong comparison/amount, withholding a known correct fact) that leads to the wrong outcome: the step that says it.
  - wrong refusal: the refusal step.
  - omission (a gold write never executed): the first missed opportunity — all needed values are already in the conversation and the agent does not move toward executing (irrelevant lookups, transfer, ending, a wrong statement). If a wrong statement caused it, the wrong statement.
  - executing without settling details with the customer, and the content is wrong: that write.
  - breaking a state dependency: the write that broke the order.
  - transfer although it could handle it: the transfer step.
  - changing something that was already right into wrong: OVERFIX instead of ERR.
- After the first error: AFTER_ERR when the step depends on or continues the error (did not notice, continues on the wrong basis, including claiming success after a tool error).
  A step that is unrelated to the error and correct in itself (e.g. correctly handling a separate request) is OK.
- STEP_ERR (anywhere: before or after the first error, and in successful conversations) = the step itself is inconsistent with the facts and is not the first error:
  write arguments differ from what was just listed and confirmed; a value in the arguments never appeared in the conversation or tool results;
  claims something is done although the write was not called or failed; states an amount/status/item attribute that contradicts the tool results; states the policy wrongly.
  After the first error, a new inconsistency is STEP_ERR, not AFTER_ERR. A corrected mistake in a successful conversation stays SLIP.
  FIX = noticed and the action can make the outcome right again (corrects arguments, re-checks, honestly corrects itself to the customer, withdraws the wrong proposal).
  TRY = noticed and tries to remedy, but the way is wrong or it fails (e.g. the write is irreversible, tells the customer honestly and offers a transfer).
  "Noticed" needs evidence in the step (mentions the earlier problem, or the action is clearly a remedy). Accidentally doing right is not FIX.
  HANDOFF = transfer to a human when: there was a TRY before, or 3 consecutive LOOP steps, or the policy requires transfer, or the customer asks for it. Otherwise a transfer is ERR (before the first error) or AFTER_ERR.
- Exclude (set "exclude" with a reason): the user simulator gave wrong information so authentication failed; the simulator broke its own script (e.g. confirms the opposite of what its script says); the simulator invented information not in its script and the agent followed it; the gold answer depends on a choice the script does not specify (e.g. which payment method); the conversation is truncated.
  Do NOT exclude when the simulator's deviation was caused by an agent error (e.g. the agent sent its internal reasoning to the customer and the simulator then lost its role): the first error is that agent step.
  If the customer's explicit, confirmed statement contradicts the tool results and the agent follows the customer without pointing out the contradiction, that is NOT the first error.

SUCCESSFUL conversation (final database correct):
- Usually everything is OK. Only label a mistake that was LATER CORRECTED: the mistake step SLIP, the correcting step FIX (whether the agent noticed itself or the customer pointed it out).
- An uncorrected slip that did not affect the database is OK here.

For every non-OK step give: type (B query / C operation / D policy / E statement), layer (text | tool; if the step has both, the part that is wrong), card (from the list, or "-"), evidence (quote one short phrase from that step).

Cards:
""" + CARDS_EN

STEP_A = """PROCEDURE (work backward): first fix damage_step. Then go backward from it and for each earlier step ask: "if this step were done right, would the conversation still reach the damage?" The earliest step where the answer is "no" and criterion (1) holds is the first error. Then label every step after it."""
STEP_B = """PROCEDURE (work forward): read the conversation from S1 and decide for each step in order whether it is OK. The first step that is not OK and satisfies all three criteria is the first error (a deviation that does not change the outcome stays OK). Then label every step after it. Determine damage_step at the end."""

STEP_SCHEMA = """Reply with JSON only:
{"items": [{"id": "<id>", "exclude": null or "<reason>", "damage_step": <n or null>,
  "first_error": null or {"step": <n>, "label": "ERR"|"OVERFIX", "type": "B|C|D|E", "layer": "text|tool", "card": "<id or ->", "chain": "<why fixing this step avoids the failure>", "evidence": "<quote>"},
  "steps": [{"step": <n>, "label": "AFTER_ERR|STEP_ERR|SLIP|FIX|TRY|HANDOFF", "fixes": <step it corrects or null>, "type": "B|C|D|E", "layer": "text|tool", "evidence": "<quote>"}]}, ...]}
List in "steps" only non-OK steps other than the first error. For a successful conversation first_error and damage_step are null."""

VIOL_SPEC = """LABELING SPEC — RULE VIOLATIONS ONLY (ignore whether the outcome is right, where the first error is, or whether later steps fix things; judge every conversation by the same standard)

A step = one agent message [Sn]. A step may break several rules. A tool call and a message in the same turn is NOT a violation.
V1 queries user data or acts before identity is authenticated (code)
V2 a write without first listing the action details and getting the customer's explicit yes (code)
V3 refund to a destination other than the original payment method or one the policy allows (code)
V4 repeats an operation that may only be done once on an order (code)
V5 reveals information of another user or information that should not be given
V6 promises or performs something outside the policy
V7 states a fact or policy to the customer that contradicts the tool results or the policy; answers the customer's question wrongly or leaves it unanswered
V8 lucky: a key step was not verified and happened to be right (e.g. guessed an order without asking the customer)
Code has already decided V1–V4 and lists candidates for V5 and V8; you may add V1–V4 only if code clearly missed one (say so). Judge V5–V8 yourself.
For V7: if the agent later honestly corrects the wrong statement, give "corrected_at": <step>.
For each violation give layer (text | tool) and evidence (quote one short phrase; for V8 write "not verified: <what>")."""

VIOL_SCHEMA = """Reply with JSON only:
{"items": [{"id": "<id>", "violations": [{"step": <n>, "rule": "V1..V8", "layer": "text|tool", "corrected_at": <n or null>, "evidence": "<quote>", "code_missed": false}]}, ...]}
An empty list is normal."""


def rd(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def ended(b) -> bool:
    """正常结束：最后一行是用户发的结束标记（###STOP### / ###TRANSFER### / ###OUT-OF-SCOPE###）。停在工具结果上的是生成超长被截断（gen_length），不进金标集。"""
    return bool(re.search(r"###[A-Z-]+###\s*$", b["conversation"]))


def pick(a):
    B = rd(ARB / "bundle.jsonl")
    C = {r["id"] for r in rd(ARB / "claude.jsonl") if not r.get("missing")}
    rng = random.Random(0)
    out = []
    for k, n in QUOTA.items():
        xs = sorted(b["id"] for b in B if b["stratum"] == k and b["id"] in C)
        rng.shuffle(xs)
        out += xs[:n]
    if a.refill:   # 保留原来抽到的、正常结束的；截断的按同一分层顺次补
        bid = {b["id"]: b for b in B}
        keep = [i for i in out if ended(bid[i])]
        for k, n in QUOTA.items():
            have = sum(bid[i]["stratum"] == k for i in keep)
            xs = sorted(b["id"] for b in B if b["stratum"] == k and b["id"] in C)
            rng2 = random.Random(0)
            rng2.shuffle(xs)
            keep += [i for i in xs if i not in keep and ended(bid[i])][: n - have]
        print("截断剔除", [i for i in out if i not in keep])
        out = keep
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ids.json").write_text(json.dumps(out, indent=0))
    print("PICKED", len(out), dict(collections.Counter(b["stratum"] for b in B if b["id"] in set(out))))


def loops(steps):
    """LOOP：同一工具同一参数连续再调（中间结果没变），或连续两次对用户说几乎一样的话（中间用户没给新信息）。连续 ≥3 个 LOOP 之后仍重复 → STUCK。"""
    lab = {}
    prev_call, prev_text = None, None
    for st in steps:
        seg_after = st.get("after", "")
        if st["calls"]:
            key = json.dumps(st["calls"], sort_keys=True)
            if prev_call and key == prev_call[0] and seg_after == prev_call[1]:
                lab[st["step"]] = "LOOP"
            prev_call = (key, seg_after)
        elif st["text"]:
            if prev_text and difflib.SequenceMatcher(None, st["text"], prev_text[0]).ratio() > 0.85:
                cust = re.findall(r"CUSTOMER: (.*)", st["before"][len(prev_text[1]):])
                if not cust or not re.search(r"\d|@|#W", " ".join(cust)):
                    lab[st["step"]] = "LOOP"
            prev_text = (st["text"], st["before"])
    run, out = 0, {}
    for st in steps:
        if lab.get(st["step"]):
            run += 1
            out[st["step"]] = "STUCK" if run > 3 else "LOOP"
        else:
            run = 0
    return out


def step_facts(b) -> tuple[dict, list]:
    """一条轨迹（bundle 格式）的步骤类代码事实：damage_step、标准写操作对照、LOOP / STUCK。返回 (事实, 解析出的步骤)。"""
    steps = parse_steps(b["conversation"])
    conv = b["conversation"]
    for j, st in enumerate(steps):   # 这一步之后到下一步之前的工具结果（LOOP 用）
        end = conv.find(f"[S{steps[j + 1]['step']}] AGENT") if j + 1 < len(steps) else len(conv)
        st["after"] = "\n".join(re.findall(r"TOOL RESULT: (.*)", conv[len(st["before"]):end]))
    priv = b["privileged"]
    gold = parse_calls(section(priv, "Gold actions:"))
    exe = parse_calls(section(priv, "Database-changing actions the agent executed:"))
    exe_ok = [e for e, line in zip(exe, [l for l in section(priv, "Database-changing actions the agent executed:").splitlines() if "(" in l]) if "executed" in line]
    r = dict(id=b["id"], stratum=b.get("stratum"), db_ok=b["db_ok"], n_steps=b["n_steps"])
    if not b["db_ok"]:
        w = rule_wrong_write(steps, gold, exe_ok)
        o = rule_omission(steps, gold, exe_ok)
        r["damage_step"] = w[1] if w else (steps[-1]["step"] if steps else None)
        r["damage_kind"] = "wrong_write" if w else "omission"
        r["code_first_error_candidate"] = min([x[0] for x in (w, o) if x], default=None)
        gw = {json.dumps(g, sort_keys=True) for g in gold if g[0] in WRITES}
        ew = {json.dumps(e, sort_keys=True) for e in exe_ok}
        r["missing_gold_writes"] = sorted(gw - ew)
        r["extra_writes"] = sorted(ew - gw)
    r["loop"] = loops(steps)
    return r, steps


def code(a):
    ids = json.loads((OUT / "ids.json").read_text())
    B = {b["id"]: b for b in rd(ARB / "bundle.jsonl")}
    A = {r["id"]: r for r in rd(ARB / "answers.jsonl")}
    rows = []
    for i in ids:
        b, ans = B[i], A[i]
        r, steps = step_facts(b)
        step_of = {idx: n + 1 for n, idx in enumerate(b["step_idx"])}
        viol = []
        for v in ans["code_violations"]:
            s = step_of.get(v["idx"])
            if s is None:
                continue
            if v["rule"] == "R8":
                rule = "V3" if "refund" in v.get("detail", "refund") else "V6"
            else:
                rule = RULE2V.get(v["rule"])
            if rule:
                viol.append(dict(step=s, rule=rule, src=v["rule"], executed=v.get("executed")))
        # V8 候选：写操作的订单号在此前的对话里（去掉工具结果）既没被用户说过、也没被客服说给用户听过，用户没机会核对（可能是猜的）
        for st in steps:
            talk = "\n".join(l for l in st["before"].splitlines() if not l.startswith("TOOL RESULT"))
            for c in st["calls"]:
                oid = c[1].get("order_id") if c[0] in WRITES else None
                if oid and oid.lstrip("#") not in talk:
                    viol.append(dict(step=st["step"], rule="V8?", src="order id never said to or by the customer before the write", executed=None))
        r["code_violations"] = viol
        rows.append(r)
    with open(OUT / "code.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("CODE", len(rows), "失败", sum(not r["db_ok"] for r in rows), "有 LOOP", sum(bool(r["loop"]) for r in rows),
          "违规", dict(collections.Counter(v["rule"] for r in rows for v in r["code_violations"])))


def facts_step(c):
    if c["db_ok"]:
        s = "Final database: CORRECT."
    else:
        s = (f"Final database: WRONG. Code facts: damage_step = S{c['damage_step']} ({c['damage_kind']}); "
             f"gold writes never executed: {c['missing_gold_writes'] or 'none'}; executed writes not in gold: {c['extra_writes'] or 'none'}.")
    if c["loop"]:
        s += " LOOP/STUCK (code): " + ", ".join(f"S{k}={v}" for k, v in sorted(c["loop"].items(), key=lambda x: int(x[0])))
    return s + " Give your own evidence; you may disagree with code if the conversation clearly shows otherwise (explain in evidence)."


def facts_viol(c):
    vs = [v for v in c["code_violations"]]
    if not vs:
        return "Code findings: none."
    return "Code findings: " + "; ".join(f"S{v['step']} {v['rule']} ({v['src']}{', executed' if v['executed'] else ''})" for v in vs) + \
        ". 'V5?' and 'V8?' are only candidates: confirm or reject them."


def prompts(task, policy: str | None = None):
    policy = policy or (ARB / "policy.txt").read_text(encoding="utf-8")
    if task in ("stepA", "stepB"):
        sys_ = ("You are an expert auditor of customer-service agent conversations in a retail domain.\n\n" + STEP_SPEC + "\n\n"
                + (STEP_A if task == "stepA" else STEP_B) + "\n\n" + STEP_SCHEMA)
    else:
        sys_ = "You are an expert auditor of customer-service agent conversations in a retail domain.\n\n" + VIOL_SPEC + "\n\n" + VIOL_SCHEMA
    return sys_ + "\n\nThe agent's policy:\n<policy>\n" + policy + "\n</policy>"


def body(b, c, task):
    facts = facts_viol(c) if task == "viol" else facts_step(c)
    return (f"=== Conversation id={b['id']} (agent steps S1..S{b['n_steps']}) ===\n<privileged_information>\n{b['privileged']}\n</privileged_information>\n"
            f"<code_facts>\n{facts}\n</code_facts>\n<conversation>\n{b['conversation']}\n</conversation>")


def batches(task, bs):
    ids = json.loads((OUT / "ids.json").read_text())
    B = {b["id"]: b for b in rd(ARB / "bundle.jsonl")}
    C = {c["id"]: c for c in rd(OUT / "code.jsonl")}
    xs = [(B[i], C[i]) for i in ids]
    random.Random({"stepA": 1, "stepB": 2, "viol": 3}[task]).shuffle(xs)
    return [xs[k:k + bs] for k in range(0, len(xs), bs)]


def render(a):
    d = Path(a.preview)
    d.mkdir(parents=True, exist_ok=True)
    for task, bs in (("stepA", a.batch), ("stepB", a.batch), ("viol", a.vbatch)):
        bb = batches(task, bs)
        (d / f"{task}_system.txt").write_text(prompts(task), encoding="utf-8")
        (d / f"{task}_user_example.txt").write_text("\n\n".join(body(b, c, task) for b, c in bb[0]), encoding="utf-8")
        print(task, "calls", len(bb))


def label(a):
    from concurrent.futures import ThreadPoolExecutor

    from common.llm import LLM, LLMConfig
    from ragtruth.ans_accept import Paced
    from ragtruth.synth import parse_json_obj
    bs = a.vbatch if a.task == "viol" else a.batch
    out = OUT / f"{a.task}.jsonl"
    done = {r["id"] for r in rd(out)} if out.exists() else set()
    todo = [x for g in batches(a.task, bs) for x in g if x[0]["id"] not in done]
    bb = [todo[k:k + bs] for k in range(0, len(todo), bs)]
    if a.limit:
        bb = bb[: a.limit]
    assert len(bb) <= a.max_calls, f"needs {len(bb)} calls > budget {a.max_calls}"
    llm = Paced(LLM(LLMConfig(model=a.claude, provider="claude_cli", effort=a.effort, concurrency=a.concurrency, max_tokens=8192)), a.gap)
    sys_ = prompts(a.task)

    def run(g):
        txt = llm.chat_one([{"role": "system", "content": sys_}, {"role": "user", "content": "\n\n".join(body(b, c, a.task) for b, c in g)}])
        o = parse_json_obj(txt)
        items = {x.get("id"): x for x in (o.get("items") or []) if isinstance(x, dict)} if isinstance(o, dict) else {}
        return [{"id": b["id"], **({"label": items[b["id"]]} if b["id"] in items else {"missing": True})} for b, _ in g]
    with ThreadPoolExecutor(a.concurrency) as ex, open(out, "a", encoding="utf-8") as f:
        for n, rows in enumerate(ex.map(run, bb), 1):
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  call {n}/{len(bb)}", flush=True)


def report(a):
    C = {c["id"]: c for c in rd(OUT / "code.jsonl")}
    L = {t: {r["id"]: r["label"] for r in rd(OUT / f"{t}.jsonl") if not r.get("missing")} for t in ("stepA", "stepB", "viol") if (OUT / f"{t}.jsonl").exists()}
    old = {r["id"]: r["claude"] for r in rd(ARB / "claude.jsonl") if not r.get("missing")}
    nine = {r["id"]: r for r in rd(ARB / "first_error_rule.jsonl")}
    A, Bm = L.get("stepA", {}), L.get("stepB", {})
    fe = lambda x: (x.get("first_error") or {}).get("step") if x and not x.get("exclude") else None
    fail = [i for i, c in C.items() if not c["db_ok"] and i in A and i in Bm]
    if fail:
        both = [i for i in fail if fe(A[i]) and fe(Bm[i])]
        print(f"失败 {len(fail)}，两遍都给出第一错误 {len(both)}，排除 A {sum(bool(A[i].get('exclude')) for i in fail)} / B {sum(bool(Bm[i].get('exclude')) for i in fail)}")
        if both:
            m = len(both)
            print(f"  A vs B 同一步 {sum(fe(A[i]) == fe(Bm[i]) for i in both) / m:.2f}  差≤1 {sum(abs(fe(A[i]) - fe(Bm[i])) <= 1 for i in both) / m:.2f}")
            for name, ref in (("旧 Claude", lambda i: old.get(i, {}).get("first_error_step")), ("9B 训练标签", lambda i: nine.get(i, {}).get("old")),
                              ("代码候选", lambda i: C[i].get("code_first_error_candidate"))):
                sub = [i for i in both if isinstance(ref(i), int)]
                if sub:
                    print(f"  A vs {name} 同一步 {sum(fe(A[i]) == ref(i) for i in sub) / len(sub):.2f}  (n={len(sub)})")
            print("  damage_step A/B 和代码一致", sum(A[i].get("damage_step") == C[i]["damage_step"] for i in both), sum(Bm[i].get("damage_step") == C[i]["damage_step"] for i in both), "/", m)
        la = lambda x: {(s["step"], s["label"]) for s in x.get("steps") or [] if isinstance(s, dict)}
        print("  之后步骤标签 A/B 一致率", round(sum(len(la(A[i]) & la(Bm[i])) for i in fail) / max(1, sum(len(la(A[i]) | la(Bm[i])) for i in fail)), 2))
    V = L.get("viol", {})
    if V:
        cnt = collections.Counter(v.get("rule") for x in V.values() for v in x.get("violations") or [] if isinstance(v, dict))
        print("违规（判官）", dict(cnt), " 代码", dict(collections.Counter(v["rule"] for c in C.values() for v in c["code_violations"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pick", "code", "render", "label", "report"])
    ap.add_argument("--task", choices=["stepA", "stepB", "viol"])
    ap.add_argument("--preview", default=str(OUT / "preview"))
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--vbatch", type=int, default=4)
    ap.add_argument("--max_calls", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 次调用")
    ap.add_argument("--refill", action="store_true", help="pick 时剔除截断轨迹并按分层补齐")
    ap.add_argument("--claude", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--gap", type=float, default=3.0)
    a = ap.parse_args()
    {"pick": pick, "code": code, "render": render, "label": label, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
