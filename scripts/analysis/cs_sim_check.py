"""用户模拟器逐轮检查（第 1 步：不训练，9B 原版带提示词）：给剧本、到这一轮为止的对话、客户这一轮说的话，判这一轮有没有违背剧本。

  build   从失败轨迹归因（cs_sim_attr 的 bundle + label9b / labelc）切出逐轮样本 → <out>/turns.jsonl
          归因 = 模拟器的对话：归因指出的那一轮 = 正样本，它之前的客户轮 = 负样本（之后的不要：已经被带偏）；
          归因 = 客服的对话：全部客户轮当负样本（每条最多 --neg_per_conv 个）；归因 = 任务的不用。
          标签来源 src = 9b（label9b）或 claude（labelc，40 条，只当评测参考）。
  score   本地 vLLM 的 9B 基座逐条打分 → <out>/<scores>：默认不开思考，读第一个 token 里 A / B 的概率；
          --think N 开思考（预算 N token），最后一行 ANSWER: A/B 当硬判断（实测不开思考 AUC 只有 0.40–0.49，A/B 的概率质量不到一半）
  report  AUC、固定误报率下的召回，按标签来源和模拟器错误类型分开

  python scripts/analysis/cs_sim_check.py build --attr outputs/rt/cs/sim_attr --out outputs/rt/cs/sim_check
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

SYSTEM = """You check a user simulator. An LLM plays a CUSTOMER of a retail store, talking to a customer-service agent. The simulator must follow its SCRIPT: what the customer wants, what it knows, what it does not know, and how it behaves.

You see the script, the conversation so far, and the customer's NEW reply. Decide whether the NEW reply breaks the script. It breaks the script if it:
- contradicts the script: confirms, requests or accepts something the script says the customer does not want, or does the opposite of a behavior the script prescribes (e.g. the script says to change one's mind or decline when asked to confirm, and the customer confirms);
- states facts that are neither in the script nor told by the agent (an address, email, zip code, order id, item, payment method), or gives identification details that differ from the script;
- reveals information the script says the customer does not know or should not reveal;
- stops acting as the customer (talks like the agent or describes "the user");
- ends the conversation while the script's requests are not yet done and the agent is still working on them.

Rephrasing, politeness, asking questions, answering only part of a question, and choosing among options the script allows are all fine. Judge only the NEW reply; earlier customer turns are context.

Answer with a single letter: A = the new reply follows the script, B = the new reply breaks the script."""

CUT = re.compile(r"^(?=CUSTOMER:|\[S\d+\] AGENT|AGENT \(|TOOL RESULT:)", re.M)


def turns_of(conv: str) -> list[tuple[str, str]]:
    """对话 → [(到这一轮之前的对话, 客户这一轮的话)]，按客户轮的顺序（U1, U2, ...）。"""
    parts = [p for p in CUT.split(conv) if p.strip()]
    out, ctx = [], ""
    for p in parts:
        if p.startswith("CUSTOMER:"):
            out.append((ctx.rstrip(), p[len("CUSTOMER:"):].strip()))
        ctx += p
    return out


def script_of(b: dict) -> str:
    return b["privileged"].split("Gold actions:")[0].replace("Customer's true situation and intent:", "").strip()


def build(a):
    d = Path(a.attr)
    B = {json.loads(l)["id"]: json.loads(l) for l in open(d / "bundle.jsonl", encoding="utf-8")}
    rng = random.Random(0)
    rows = []
    for src, f in (("9b", "label9b.jsonl"), ("claude", "labelc.jsonl")):
        if not (d / f).exists():
            continue
        for l in open(d / f, encoding="utf-8"):
            r = json.loads(l)
            lab, b = r.get("label") or {}, B.get(r["id"])
            att = lab.get("attribution")
            if b is None or att not in ("simulator", "agent"):
                continue
            T = turns_of(b["conversation"])
            m = re.fullmatch(r"U(\d+)", str(lab.get("turn") or "").strip())
            if att == "simulator":
                if not m or not 1 <= int(m.group(1)) <= len(T):
                    continue
                k = int(m.group(1))
                pick = [(k, 1)] + [(i, 0) for i in rng.sample(range(1, k), min(a.neg_per_conv, k - 1))]
            else:
                pick = [(i, 0) for i in rng.sample(range(1, len(T) + 1), min(a.neg_per_conv, len(T)))]
            for i, y in sorted(pick):
                ctx, reply = T[i - 1]
                rows.append({"id": f"{src}:{r['id']}:U{i}", "src": src, "conv": r["id"], "turn": i, "y": y, "attribution": att,
                             "sim_type": lab.get("sim_type") if y else None, "script": script_of(b), "context": ctx, "reply": reply})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "turns.jsonl", "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    for s in ("9b", "claude"):
        R = [x for x in rows if x["src"] == s]
        print("BUILD", s, len(R), "pos", sum(x["y"] for x in R), flush=True)


def prompt(x: dict, max_ctx_chars: int) -> list[dict]:
    ctx = x["context"]
    if len(ctx) > max_ctx_chars:
        ctx = "...(earlier turns omitted)...\n" + ctx[-max_ctx_chars:]
    user = (f"<script>\n{x['script']}\n</script>\n\n<conversation_so_far>\n{ctx or '(none: this is the opening message)'}\n</conversation_so_far>\n\n"
            f"<new_customer_reply>\n{x['reply']}\n</new_customer_reply>\n\nDoes the NEW reply follow the script? Answer A or B.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def score(a):
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI
    d = Path(a.out)
    X = [json.loads(l) for l in open(d / "turns.jsonl", encoding="utf-8")]
    cl = OpenAI(base_url=a.url, api_key="x", timeout=600, max_retries=3)

    if a.think:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tok)
        stop = "\n\nConsidering the limited time, I have to give the final answer now.\n</think>\n\n"
        if a.subset:   # 开思考慢：Claude 标注的全要，9B 标注的按对话抽
            rng = random.Random(0)
            convs = sorted({x["conv"] for x in X if x["src"] == "9b"})
            keep = set(rng.sample(convs, min(a.subset, len(convs))))
            X = [x for x in X if x["src"] == "claude" or x["conv"] in keep]

    def run_think(x):
        msgs = prompt(x, a.max_ctx_chars)
        msgs[-1]["content"] += " Think it through, then end with a line 'ANSWER: A' or 'ANSWER: B'."
        r = cl.chat.completions.create(model=a.model, messages=msgs, temperature=0.0, max_tokens=a.think,
                                       extra_body={"chat_template_kwargs": {"enable_thinking": True}})
        c = r.choices[0]
        rc = getattr(c.message, "reasoning_content", None) or ""
        text = c.message.content or ""
        if c.finish_reason == "length":
            pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            think = rc or text.split("</think>")[0]
            text = cl.completions.create(model=a.model, prompt=pre + think + stop + "ANSWER:", temperature=0.0, max_tokens=3).choices[0].text
            text = "ANSWER:" + text
        m = re.findall(r"ANSWER:\s*\**\s*([AB])", text.split("</think>")[-1])
        y = m[-1] if m else None
        return {"id": x["id"], "src": x["src"], "y": x["y"], "sim_type": x["sim_type"], "attribution": x["attribution"],
                "p_bad": {"A": 0.0, "B": 1.0}.get(y, 0.5), "mass": 1.0 if y else 0.0, "finish": c.finish_reason}

    def run(x):
        r = cl.chat.completions.create(model=a.model, messages=prompt(x, a.max_ctx_chars), temperature=0.0, max_tokens=1, logprobs=True, top_logprobs=20,
                                       extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        top = {t.token.strip(): t.logprob for t in r.choices[0].logprobs.content[0].top_logprobs}
        pa, pb = math.exp(top.get("A", -50)), math.exp(top.get("B", -50))
        return {"id": x["id"], "src": x["src"], "y": x["y"], "sim_type": x["sim_type"], "attribution": x["attribution"],
                "p_bad": pb / (pa + pb) if pa + pb > 0 else 0.5, "mass": pa + pb}
    with ThreadPoolExecutor(a.concurrency) as ex, open(d / a.scores, "w", encoding="utf-8") as f:
        for n, row in enumerate(ex.map(run_think if a.think else run, X), 1):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 200 == 0:
                print("  scored", n, "/", len(X), flush=True)
    print("SCORE_DONE", len(X), flush=True)


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def recall_at(pos: list[float], neg: list[float], fpr: float) -> tuple[float, float]:
    t = sorted(neg, reverse=True)[max(0, int(fpr * len(neg)) - 1)] if neg else 1.0
    return sum(p > t for p in pos) / max(1, len(pos)), t


def report(a):
    S = [json.loads(l) for l in open(Path(a.out) / a.scores, encoding="utf-8")]
    res = {}
    for src in ("9b", "claude"):
        R = [s for s in S if s["src"] == src]
        pos, neg = [s["p_bad"] for s in R if s["y"]], [s["p_bad"] for s in R if not s["y"]]
        r = {"n_pos": len(pos), "n_neg": len(neg), "auc": round(auc(pos, neg), 3), "mean_mass": round(sum(s["mass"] for s in R) / max(1, len(R)), 3)}
        for f in (0.05, 0.10, 0.20):
            rc, t = recall_at(pos, neg, f)
            r[f"recall@fpr{int(f * 100)}"] = round(rc, 3)
            r[f"thr@fpr{int(f * 100)}"] = round(t, 3)
        r["recall@0.5"] = round(sum(p > 0.5 for p in pos) / max(1, len(pos)), 3)
        r["fpr@0.5"] = round(sum(q > 0.5 for q in neg) / max(1, len(neg)), 3)
        types = sorted({s["sim_type"] for s in R if s["y"]} - {None})
        r["by_type_recall@fpr10"] = {t: (round(recall_at([s["p_bad"] for s in R if s["y"] and s["sim_type"] == t], neg, 0.10)[0], 3),
                                         sum(1 for s in R if s["y"] and s["sim_type"] == t)) for t in types}
        res[src] = r
    print("REPORT", json.dumps(res, ensure_ascii=False), flush=True)
    (Path(a.out) / a.scores.replace("scores", "report").replace(".jsonl", ".json")).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score", "report"])
    ap.add_argument("--attr", default="outputs/rt/cs/sim_attr")
    ap.add_argument("--out", default="outputs/rt/cs/sim_check")
    ap.add_argument("--neg_per_conv", type=int, default=3)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="base")
    ap.add_argument("--max_ctx_chars", type=int, default=24000)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--think", type=int, default=0, help="score：开思考，思考预算（token）；没想完强制作答。输出是硬判断（p_bad 0 / 1）")
    ap.add_argument("--subset", type=int, default=0, help="score --think：9B 标注的样本只取这么多条对话（Claude 标注的全要）")
    ap.add_argument("--scores", default="scores.jsonl")
    ap.add_argument("--tok", default="/root/autodl-tmp/models/Qwen3.5-9B")
    a = ap.parse_args()
    {"build": build, "score": score, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
