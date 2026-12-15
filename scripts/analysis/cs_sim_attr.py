"""失败轨迹归因：数据库对不上，到底怪客服、怪用户模拟器，还是任务本身没写清。判官可以是 Claude 或 9B（同一份提示词）。

  render  把提示词和一条示例写到 --preview（只看不调）
  后续 sample / label / report 在确定方案后再加（随机抽 100 条失败轨迹要上服务器取原始对话）

  python scripts/analysis/cs_sim_attr.py render --preview outputs/rt/cs/sim_attr/preview
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SYSTEM = """You audit failed customer-service conversations in a retail domain. In each conversation an AI agent serves a CUSTOMER who is played by a user simulator (an LLM following a written script). The final database state is WRONG. Decide WHO caused the failure.

You get: the simulator's SCRIPT (what the customer knows, wants, and how to behave), the gold actions, the database-changing actions the agent executed, code findings, and the conversation. Agent steps are numbered [S1], [S2] ...; customer turns are numbered [U1], [U2] ...

Attribution (pick exactly one):
- "agent": a competent agent with the information it had would not have ended in this state. The simulator behaved as its script says (or deviated only in ways that did not matter).
- "simulator": the simulator broke its script and that caused the wrong state; a competent agent would have done the same given what the customer said. Types:
  - violates_script: says or confirms something its script contradicts (e.g. script says "regret when asked to confirm" but it confirms; script says "only the lamp" but it confirms both items)
  - invented_info: states facts not in its script and not told by the agent (an address, email, zip, order id, payment method) and the agent used them
  - wrong_auth_info: gives identification details that differ from the script, so authentication fails or finds the wrong user
  - leaked_hidden: reveals something the script says not to reveal, and this changed the outcome
  - role_break: stops acting as the customer (talks like the agent, describes "the user")
  - premature_end: ends the conversation (###STOP###) before its script's requests are done, while the agent was still working correctly
- "task": the gold actions depend on something the script does not specify (e.g. which payment method, which of several equal options), and both the agent and the simulator acted reasonably.

Rules:
1. If the simulator's deviation was CAUSED by an agent error (e.g. the agent sent its internal reasoning to the customer, misled the customer, or asked a confusing question), attribute to "agent".
2. If both made independent mistakes, attribute to whoever made the decisive one first: the one without which the database would have been right.
3. If the customer's explicit, confirmed statement contradicts the tool results and the agent simply followed the customer, that is not an agent error.
4. Judge the agent by what it knew at that moment; the script and gold actions are hidden from the agent.
5. Quote evidence: one short phrase from the SCRIPT and one from the CONVERSATION (for "agent", quote the agent step that went wrong).

Reply with JSON only:
{"items": [{"id": "<id>", "attribution": "agent|simulator|task", "sim_type": "<type or null>", "turn": "<U<n> or S<n>: the decisive turn>", "caused_by_agent": <true if a simulator deviation exists but was triggered by the agent, else false>, "script_quote": "<quote or null>", "conv_quote": "<quote>", "reason": "<one or two sentences>"}, ...]}"""


def number_customer(conv: str) -> str:
    n = [0]

    def rep(m):
        n[0] += 1
        return f"[U{n[0]}] CUSTOMER:"
    return re.sub(r"^CUSTOMER:", rep, conv, flags=re.M)


def body(b: dict, code_flags: list[str]) -> str:
    priv = b["privileged"]
    script = priv.split("Gold actions:")[0].replace("Customer's true situation and intent:", "").strip()
    rest = "Gold actions:" + priv.split("Gold actions:")[1]
    code_flags = [f.replace("编造:", "customer stated a value found neither in its script nor in the agent's messages: ") for f in code_flags if f.startswith("编造:")]   # 角色错乱的代码规则误报多，不给
    flags = ("Code findings: " + "; ".join(code_flags)) if code_flags else "Code findings: none (code only detects invented ids/addresses/emails/zips; it cannot detect script violations)."
    return (f"=== Conversation id={b['id']} ===\n<script>\n{script}\n</script>\n<outcome>\n{rest}\n</outcome>\n<code_findings>\n{flags}\n</code_findings>\n"
            f"<conversation>\n{number_customer(b['conversation'])}\n</conversation>")


def render(a):
    d = Path(a.preview)
    d.mkdir(parents=True, exist_ok=True)
    (d / "system.txt").write_text(system_prompt(Path("outputs/rt/cs/claude_arb/policy.txt").read_text(encoding="utf-8")), encoding="utf-8")
    B = {json.loads(l)["id"]: json.loads(l) for l in open("outputs/rt/cs/claude_arb/bundle.jsonl", encoding="utf-8")}
    ex = B["sftB:0a185ba12d30"]   # 示例：剧本说确认时只换台灯，模拟器确认了两件
    (d / "user_example.txt").write_text(body(ex, []), encoding="utf-8")
    print("OUT", d)


# v2：「任务没写清」收窄。v1 把「信息能用工具查到、客服没去查」也判成任务问题（如新地址在客户的另一个订单里、
#     「颜色和我另一个水杯一样」而那个水杯在历史订单里），客服的错被低估。
SYSTEM_V2 = SYSTEM.replace('''- "task": the gold actions depend on something the script does not specify (e.g. which payment method, which of several equal options), and both the agent and the simulator acted reasonably.''', '''- "task": the gold actions depend on something that NOBODY in the conversation could know: the script does not specify it AND the agent could not look it up with its tools (e.g. which payment method when the customer has several and the script names none, which of several equally valid options), or the gold actions contradict the policy. Both the agent and the simulator acted reasonably.''').replace(
    "5. Quote evidence:", "5. If the information the gold actions need could be found with the agent's tools (order details, the customer's other orders, saved addresses, payment methods, attributes of items the customer bought) and the agent did not look it up, or used a guess or the customer's vague words instead, that is an AGENT error, not a task problem. Example: the customer wants an address that is in another of its orders, or a color that matches an item it bought earlier.\n6. Quote evidence:")


def system_prompt(policy: str, version: int = 1) -> str:
    return (SYSTEM_V2 if version == 2 else SYSTEM) + "\n\nThe agent's policy (the agent must follow it; the simulator does not see it):\n<policy>\n" + policy + "\n</policy>"


def build(a):
    """服务器上跑（要 τ² 环境）：--dir 下各策略（--pols）在 --split 上的全部失败轨迹（去掉 gen_length）→ bundle.jsonl（和 claude_arb 同格式）+ policy.txt。"""
    import cs_agent  # noqa: F401
    from cs_agent.judge import render as render_ep
    from cs_agent.rollout import load_tasks
    from cs_agent.rules import WRITE
    from tau2.domains.retail.environment import get_environment
    tasks = {t.id: t for t in load_tasks(a.split)}
    D = Path(a.dir)
    flags = json.loads((D / "sim_flags.json").read_text()) if (D / "sim_flags.json").exists() else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "policy.txt").write_text(get_environment().policy, encoding="utf-8")
    n = 0
    with open(out / "bundle.jsonl", "w", encoding="utf-8") as f:
        for p in a.pols:
            for l in open(D / f"{p}_{a.split}.jsonl", encoding="utf-8"):
                try:
                    ep = json.loads(l)
                except ValueError:
                    continue
                if (ep.get("reward") == 1.0 and not a.all) or ep.get("term") == "gen_length":
                    continue
                task = tasks[ep["task_id"]]
                conv, idxs = render_ep(ep)
                res = {m.get("id"): m for m in ep["messages"] if m.get("role") == "tool"}
                exe = [f"- {c['name']}({json.dumps(c.get('arguments') or {}, ensure_ascii=False)}) -> "
                       + ("ERROR: " + (res.get(c.get('id'), {}).get('content') or '')[:150] if res.get(c.get('id'), {}).get('error') else "executed")
                       for m in ep["messages"] for c in (m.get("tool_calls") or []) if c["name"] in WRITE]
                gold = [f"- {x.name}({json.dumps(x.arguments, ensure_ascii=False)})" for x in (task.evaluation_criteria.actions or []) if (x.requestor or "assistant") == "assistant"]
                i = f"{p}:{ep['episode_id']}"
                ok = ep.get("reward") == 1.0
                f.write(json.dumps({"id": i, "policy_name": p, "term": ep.get("term"), "db_ok": ok, "step_idx": idxs, "n_steps": len(idxs), "code_flags": flags.get(i, []),
                                    "privileged": f"Customer's true situation and intent:\n{task.user_scenario}\n\nGold actions:\n" + ("\n".join(gold) or "- (none)")
                                    + "\n\nDatabase-changing actions the agent executed:\n" + ("\n".join(exe) or "- (none)") + f"\n\nFinal database state correct: {'yes' if ok else 'no'}",
                                    "conversation": conv}, ensure_ascii=False) + "\n")
                n += 1
    print("BUILD", n, flush=True)


def parse(txt: str) -> dict:
    txt = txt.split("</think>")[-1]
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        o = json.loads(m.group(0)) if m else {}
    except ValueError:
        return {}
    items = o.get("items") if isinstance(o, dict) else None
    return items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else (o if isinstance(o, dict) and "attribution" in o else {})


def label9b(a):
    """服务器上跑：本地 vLLM 的 9B 逐条判（一次一条，思考预算 think_budget，没想完就强制作答）。可续跑。"""
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI
    from transformers import AutoTokenizer
    d = Path(a.out)
    B = [json.loads(l) for l in open(d / "bundle.jsonl", encoding="utf-8")]
    sys_ = system_prompt((d / "policy.txt").read_text(encoding="utf-8"), a.prompt_v)
    outp = d / "label9b.jsonl"
    done = {json.loads(l)["id"] for l in open(outp, encoding="utf-8")} if outp.exists() else set()
    todo = [b for b in B if b["id"] not in done]
    cl = OpenAI(base_url=a.url, api_key="x", timeout=1800, max_retries=2)
    tok = AutoTokenizer.from_pretrained(a.tok)
    stop = "\n\nConsidering the limited time, I have to give the final answer now.\n</think>\n\n"

    def run(b):
        msgs = [{"role": "system", "content": sys_}, {"role": "user", "content": body(b, b.get("code_flags") or [])}]
        r = cl.chat.completions.create(model=a.model, messages=msgs, temperature=0.0, max_tokens=a.think_budget,
                                       extra_body={"chat_template_kwargs": {"enable_thinking": True}})
        text, fin = r.choices[0].message.content or "", r.choices[0].finish_reason
        rc = getattr(r.choices[0].message, "reasoning_content", None) or ""
        full = (rc + "</think>" + text) if rc else text
        if fin == "length":   # 没想完 / 没写完：补一句强制作答，接着写答案
            pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            think = rc or text.split("</think>")[0]
            r2 = cl.completions.create(model=a.model, prompt=pre + think + stop, temperature=0.0, max_tokens=1024)
            full = think + "</think>" + r2.choices[0].text
        return {"id": b["id"], "label": parse(full), "finish": fin, "tail": full[-400:]}
    with ThreadPoolExecutor(a.concurrency) as ex, open(outp, "a", encoding="utf-8") as f:
        for n, row in enumerate(ex.map(run, todo), 1):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print("  9b", n, "/", len(todo), flush=True)
    print("LABEL9B_DONE", len(todo), flush=True)


def labelc(a):
    """本地跑 Claude：从 bundle 里随机抽 n 条（固定种子），每次 batch 条。"""
    import random
    from concurrent.futures import ThreadPoolExecutor

    from common.llm import LLM, LLMConfig
    from ragtruth.ans_accept import Paced
    from ragtruth.synth import parse_json_obj
    d = Path(a.out)
    B = [json.loads(l) for l in open(d / "bundle.jsonl", encoding="utf-8")]
    random.Random(0).shuffle(B)
    pick = B[: a.n]
    outp = d / "labelc.jsonl"
    done = {json.loads(l)["id"] for l in open(outp, encoding="utf-8")} if outp.exists() else set()
    todo = [b for b in pick if b["id"] not in done]
    bb = [todo[k:k + a.batch] for k in range(0, len(todo), a.batch)]
    assert len(bb) <= a.max_calls, f"needs {len(bb)} calls > budget {a.max_calls}"
    llm = Paced(LLM(LLMConfig(model=a.claude, provider="claude_cli", effort="high", concurrency=2, max_tokens=8192)), 3.0)
    sys_ = system_prompt((d / "policy.txt").read_text(encoding="utf-8"), a.prompt_v)

    def run(g):
        o = parse_json_obj(llm.chat_one([{"role": "system", "content": sys_}, {"role": "user", "content": "\n\n".join(body(b, b.get("code_flags") or []) for b in g)}]))
        items = {x.get("id"): x for x in (o.get("items") or []) if isinstance(x, dict)} if isinstance(o, dict) else {}
        return [{"id": b["id"], **({"label": items[b["id"]]} if b["id"] in items else {"missing": True})} for b in g]
    with ThreadPoolExecutor(2) as ex, open(outp, "a", encoding="utf-8") as f:
        for n, rows in enumerate(ex.map(run, bb), 1):
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  call {n}/{len(bb)}", flush=True)


def report(a):
    import collections
    d = Path(a.out)
    N = {r["id"]: r["label"] for r in map(json.loads, open(d / "label9b.jsonl", encoding="utf-8")) if r.get("label")}
    tot = len([1 for _ in open(d / "bundle.jsonl", encoding="utf-8")])
    att = collections.Counter(x.get("attribution") for x in N.values())
    print(f"9B 判了 {len(N)} / {tot}（解析失败 {tot - len(N)}）：", dict(att))
    print("  模拟器细分：", dict(collections.Counter(x.get("sim_type") for x in N.values() if x.get("attribution") == "simulator")))
    if (d / "labelc.jsonl").exists():
        C = {r["id"]: r["label"] for r in map(json.loads, open(d / "labelc.jsonl", encoding="utf-8")) if r.get("label")}
        both = [i for i in C if i in N]
        print(f"Claude 抽检 {len(C)} 条：", dict(collections.Counter(x.get("attribution") for x in C.values())))
        if both:
            print(f"  9B 和 Claude 归因一致 {sum(N[i].get('attribution') == C[i].get('attribution') for i in both)} / {len(both)}")
            print("  混淆（Claude → 9B）：", dict(collections.Counter((C[i].get("attribution"), N[i].get("attribution")) for i in both)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "build", "label9b", "labelc", "report"])
    ap.add_argument("--preview", default="outputs/rt/cs/sim_attr/preview")
    ap.add_argument("--dir", default="outputs/rt/cs/sample_r0")
    ap.add_argument("--pols", nargs="+", default=["base9", "sftB"])
    ap.add_argument("--prompt_v", type=int, default=1, help="归因提示词版本：2 = 收窄「任务没写清」（能用工具查到的算客服的错）")
    ap.add_argument("--split", default="train", help="build：读 <dir>/<策略>_<split>.jsonl，任务取 τ² 的同名 split")
    ap.add_argument("--out", default="outputs/rt/cs/sim_attr")
    ap.add_argument("--url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="base")
    ap.add_argument("--tok", default="/root/autodl-tmp/models/Qwen3.5-9B")
    ap.add_argument("--think_budget", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--all", action="store_true", help="build：成功轨迹也导出（步骤重标用）")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max_calls", type=int, default=0)
    ap.add_argument("--claude", default="claude-opus-5-5")
    a = ap.parse_args()
    {"render": render, "build": build, "label9b": label9b, "labelc": labelc, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
