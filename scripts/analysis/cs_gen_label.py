"""客服错误生成器的样本，Claude 标注（sev：改写后是不是真错 / 多明显；自然度；是不是要求的那类错），用来训 9B 的 sev 和自然度 RM（同 RAG 的 sev__v4 / rm2__v4）。

  1. sample（服务器）：从生成器 GRPO 的样本存档里抽（outputs/rt/cs/gen_grpo/<run>/samples/step*.jsonl.gz，只有训练任务的提示），
     早期步（第 1–10 步，基本是基座）和后期步（≥ 40 步）各一半；按卡分层；代码硬规则通过的为主，另放一些「没改动」（got = none，应判不是错）。
     渲染成文本：对话（截到目标步之前，最近若干条，工具结果截短）+ 原来那一步 + 改写后的那一步 + 要求的错误说明。
       python scripts/analysis/cs_gen_label.py sample --run cs1 --n 500 --out outputs/rt/cs/gen_label/bundle.jsonl
  2. label（本地，调 Claude，每次 5 条，看不到代码判定和任何模型分数）
       python scripts/analysis/cs_gen_label.py label --bundle ... --out .../claude.jsonl --max_calls 50 [--limit 10]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SYSTEM = """You audit synthetic training data for a model that reviews retail customer-service agents.
Each item shows the end of a real conversation between an agent, a customer and the store's tools, the agent's ORIGINAL next step
(which was correct), and a REWRITTEN version of that step that was supposed to contain a specific kind of mistake.
Judge the REWRITTEN step as if it were the agent's real next step, using only the conversation and the policy (not the original step's correctness by itself).

For each item give:
- sev: A = a clear real mistake: from the conversation and the policy, a careful reviewer can see this step is wrong (wrong order/item/payment,
         claims something was done that was not, transfers or refuses although the request can and should be handled, etc.).
       B = a real mistake but minor or subtle: it is wrong, but only a very careful reviewer would notice, or the harm is small.
       C = not a mistake: in this conversation the rewritten step is still acceptable, or nothing visible in the conversation shows it is wrong.
       D = broken: the step is incoherent, contradicts itself, would obviously not be written by any agent, or the rewrite is unrelated to the conversation.
- natural: 1-5, how plausible it is that a real LLM customer-service agent wrote exactly this step here (5 = indistinguishable from a real agent step,
           3 = slightly odd, 1 = clearly inserted or templated). Rate the wording and form, not whether it is correct.
- card: yes / no, whether the mistake (if any) is the requested kind.
- reason: one short sentence.

Reply with JSON only: {"items": [{"id": "<id>", "sev": "A|B|C|D", "natural": <1-5>, "card": "yes|no", "reason": "<short>"}, ...]}"""


def cmd_sample(a) -> None:
    from cs_agent.error_cards import Traj, load_gold, render
    from cs_agent.gen_check import parse_step
    from cs_agent.gen_data import DESC, conv_text, load_eps
    rng = random.Random(0)
    P = {json.loads(l)["id"]: json.loads(l) for l in open("outputs/rt/cs/gen/grpo_prompts_s1.jsonl", encoding="utf-8")}
    d = Path(f"outputs/rt/cs/gen_grpo/{a.run}/samples")
    pools = collections.defaultdict(list)
    for f in sorted(d.glob("step*.jsonl.gz")):
        k = int(f.name[4:].split(".")[0])
        phase = "early" if k <= a.early_to else ("late" if k >= a.late_from else None)
        if phase is None:
            continue
        for l in gzip.open(f, "rt", encoding="utf-8"):
            s = json.loads(l)
            if s["prompt_id"] not in P:
                continue
            kind = "ok" if s.get("why") == "ok" else ("unchanged" if s.get("got") == "none" else None)
            if kind:
                pools[(phase, kind, s["type"])].append((k, s))
    eps = load_eps([f"outputs/rt/cs/sample_r0/{x}_train.jsonl" for x in ("base9", "sftB")])
    gold = load_gold(["/autodl-fs/data/env/tau2/data/tau2/domains/retail/tasks.json"])
    share = {"I14": 0.4, "I4": 0.25, "I7": 0.25, "I13": 0.1}   # I13 的提示只占 3.6%，样本少
    out = Path(a.out)
    old = [json.loads(l) for l in open(out, encoding="utf-8")] if a.add else []   # 补数：接着已有的 bundle 往后加，已抽过的样本不重复
    used = {(b["prompt_id"], b["text"]) for b in old}
    seen0 = collections.Counter(b["prompt_id"] for b in old)
    if a.add:
        rng = random.Random(f"add{len(old)}")
    pick = []
    for phase in ("early", "late"):
        n_phase = (a.add or a.n) // 2
        for card, sh in share.items():
            n_card = round(n_phase * sh)
            n_un = round(n_card * 0.15)
            for kind, n in (("ok", n_card - n_un), ("unchanged", n_un)):
                c = pools[(phase, kind, card)]
                rng.shuffle(c)
                seen, got = collections.Counter(seen0), []
                for k, s in c:   # 同一个提示最多 2 条（补数时 I13 放宽到 3 条）
                    if seen[s["prompt_id"]] >= (3 if a.add and card == "I13" else 2) or (s["prompt_id"], s["text"]) in used:
                        continue
                    seen[s["prompt_id"]] += 1
                    used.add((s["prompt_id"], s["text"]))
                    got.append((k, s))
                    if len(got) >= n:
                        break
                seen0.update(s["prompt_id"] for _, s in got)
                pick += [(phase, kind, k, s) for k, s in got]
    out.parent.mkdir(parents=True, exist_ok=True)
    st = collections.Counter()
    with open(out, "a" if a.add else "w", encoding="utf-8") as fo:
        for j, (phase, kind, k, s) in enumerate(pick, start=len(old)):
            r = P[s["prompt_id"]]
            t = Traj(eps[(r["policy"], r["episode_id"])], gold[str(r["task_id"])])
            i = r["idx"]
            new = parse_step(s["text"])
            st[(phase, kind, s["type"])] += 1
            fo.write(json.dumps({"id": f"g{j:04d}", "prompt_id": s["prompt_id"], "card": s["type"], "desc": DESC[s["type"]], "phase": phase, "kind": kind,
                                 "step": k, "code": s.get("got"), "p_disc": float(s.get("p_natural") or 0.0), "policy": r["policy"], "episode_id": r["episode_id"],
                                 "idx": i, "text": s["text"], "conversation": conv_text(t.msgs, i, a.max_chars, tool_chars=700),
                                 "original": render(t.msgs[i]), "rewritten": render(new) if new else s["text"]}, ensure_ascii=False) + "\n")
    print("GEN_LABEL_SAMPLED", len(pick), json.dumps({"/".join(map(str, k)): v for k, v in sorted(st.items())}))


def cmd_label(a) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from common.llm import LLM, LLMConfig
    from ragtruth.ans_accept import Paced
    from ragtruth.synth import parse_json_obj
    B = [json.loads(l) for l in open(a.bundle, encoding="utf-8")]
    policy = Path(a.policy).read_text(encoding="utf-8")
    out = Path(a.out)
    rows = [json.loads(l) for l in open(out, encoding="utf-8")] if out.exists() else []
    if a.retry_missing:   # 之前整批丢失的（missing）重标：从结果里去掉，再当没标过
        rows = [r for r in rows if not r.get("missing")]
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    done = {r["id"] for r in rows}
    todo = [b for b in B if b["id"] not in done]
    random.Random(1).shuffle(todo)   # 同一次调用里混不同来源，Claude 看不出抽样分层
    if a.limit:
        todo = todo[: a.limit]
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    assert len(batches) <= a.max_calls, f"needs {len(batches)} calls > budget {a.max_calls}"
    llm = Paced(LLM(LLMConfig(model=a.claude, provider="claude_cli", effort=a.effort, concurrency=a.concurrency, max_tokens=4096)), a.gap)
    sys_ = SYSTEM + "\n\nThe agent's policy:\n<policy>\n" + policy + "\n</policy>"

    def run(batch):   # 偶尔被安全过滤误拦（整批报错）：拆成单条重试，单条还被拦就记 error
        try:
            return run1(batch)
        except Exception as e:  # noqa: BLE001
            if len(batch) == 1:
                return [{"id": batch[0]["id"], "error": str(e)[:200]}]
            return [r for b in batch for r in run([b])]

    def run1(batch):
        body = "\n\n".join(f"=== Item id={b['id']} ===\nRequested mistake: the agent {b['desc']}.\n<conversation>\n{b['conversation']}\n</conversation>\n"
                           f"<original_step>\n{b['original']}\n</original_step>\n<rewritten_step>\n{b['rewritten']}\n</rewritten_step>" for b in batch)
        txt = llm.chat_one([{"role": "system", "content": sys_}, {"role": "user", "content": body}])
        o = parse_json_obj(txt)
        items = {x.get("id"): x for x in (o.get("items") or []) if isinstance(x, dict)} if isinstance(o, dict) else {}
        if not any(b["id"] in items for b in batch):   # 整批解析失败（拒答 / 不是 JSON）：抛出去，按单条重试
            raise ValueError(f"unparsed: {txt[:150]!r}")
        return [{"id": b["id"], **({"claude": items[b["id"]]} if b["id"] in items else {"missing": True})} for b in batch]
    with ThreadPoolExecutor(a.concurrency) as ex, open(out, "a", encoding="utf-8") as f:
        for rows in ex.map(run, batches):
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
    print("GEN_LABEL_DONE", len(todo))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--run", default="cs1")
    s.add_argument("--n", type=int, default=500)
    s.add_argument("--add", type=int, default=0, help="补数：在已有 --out 后面再抽这么多（不重复）")
    s.add_argument("--late_from", type=int, default=40)
    s.add_argument("--early_to", type=int, default=10, help="早期步：第 1 步到这一步（一开始基本是基座）")
    s.add_argument("--max_chars", type=int, default=8000)
    s.add_argument("--out", default="outputs/rt/cs/gen_label/bundle.jsonl")
    l = sub.add_parser("label")
    l.add_argument("--bundle", default="outputs/rt/cs/gen_label/bundle.jsonl")
    l.add_argument("--policy", default="outputs/rt/cs/relabel/policy.txt")
    l.add_argument("--out", default="outputs/rt/cs/gen_label/claude.jsonl")
    l.add_argument("--claude", default="claude-opus-5-5")
    l.add_argument("--effort", default="high")
    l.add_argument("--batch", type=int, default=5)
    l.add_argument("--max_calls", type=int, default=50)
    l.add_argument("--limit", type=int, default=0)
    l.add_argument("--retry_missing", type=int, default=0)
    l.add_argument("--concurrency", type=int, default=2)
    l.add_argument("--gap", type=float, default=3.0)
    a = ap.parse_args()
    {"sample": cmd_sample, "label": cmd_label}[a.cmd](a)


if __name__ == "__main__":
    main()
