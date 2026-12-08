"""错误生成器（GRPO 后的 9B 策略）合成的过程 critic 训练样本：采样 → 门控 → 转成步骤样本（前缀 + 不改的孪生）→ 取 critic 漏判的。

  gate:  用阶段一奖励的三个 9B 打分模型（sev / nat / opm，vLLM 上挂好）给 gen_check sample 的输出打分；
         合格 = 代码判的实际类型就是要求的卡，且 P(真错) / P(自然) / P(是这类错) 都 ≥ 0.5（同 GRPO 的 gate）。
  build: 每条提示（= 一条源轨迹的一个写操作位置 × 一张卡）在合格样本里按 id 哈希挑一个，原轨迹截到这一步、这一步换成生成的，
         标签 {这一步: ERR}，之前的步骤都是 OK（提示只取前缀干净的位置）；孪生 = 原轨迹截到同一步（原来那一步是对的，OK）。
         格式同 error_cards synth（steps / eps / msgs），split = cand / cand_twin。
  pick:  critic 在改过的样本上的打分里，目标步预测 ≠ ERR 的（漏判）连同孪生，每卡最多 cap 对 → 训练用的 extra（step_cls --extra）。
  neutral: 给 pick 留下的一部分组（每卡按哈希取 frac）在同一步再做一份「改了但没错」的版本（标签 OK），让「这一步被改写过」不再等于「有错」：
         原步走和生成样本同一条编码路径（按格式重写，不用原始生成文本），文字 ≥ 40 字符的让 9B 等义改写（数字 / id / 价格逐个核对不变，
         工具调用原样保留），否则在开头插一句无害的客套话。改写提示和客套话都和痕迹检验（cs_artifact_probe）用的那套不同。

  python -m cs_agent.gen_synth gate  --samples <sample.jsonl> --eps ... --tasks ... --policy <policy.txt> --temps sev=..,nat=..,opm=..,disc=.. --out <gated.jsonl>
  python -m cs_agent.gen_synth build --gated <gated.jsonl> --eps ... --tasks ... --tok <9B> --out_dir <dir>
  python -m cs_agent.gen_synth pick  --dir <dir> --scores <critic 打分> --cap 300
  python -m cs_agent.gen_synth neutral --dir <dir> --eps ... --tasks ... --tok <9B> --url http://127.0.0.1:8000/v1 [--frac 0.5]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def cmd_gate(a) -> None:
    import os
    from concurrent.futures import ThreadPoolExecutor
    from openai import OpenAI
    from train.gen_reward_cs import CSRewarder
    temps = {}
    for kv in a.temps.split(","):
        k, rm = kv.split("=")
        temps[k] = json.load(open(f"outputs/rt/rm/{rm}/eval/report.json", encoding="utf-8")).get("temperature", 1.0)
    cl = OpenAI(base_url=a.base_url, api_key=os.environ.get("VLLM_API_KEY") or "x")
    rw = CSRewarder(cl, temps, a.eps, a.tasks, stage=1, policy=a.policy)
    rows = [json.loads(l) for f in a.samples for l in open(f, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r["card"] != "none"]
    done = {}
    for f in a.resume or []:   # 之前（旧的逐个打分版）已经门控过的提示直接沿用
        for l in open(f, encoding="utf-8"):
            try:
                x = json.loads(l)
            except json.JSONDecodeError:
                continue
            done[x["id"]] = x
    from cs_agent.error_cards import render
    from cs_agent.gen_check import classify, parse_step
    from cs_agent.gen_data import DESC, conv_text
    from cs_agent.gen_div import DIMS
    from cs_agent.gen_rm import nat_prompt, opm_prompt, sev_prompt

    def judge(card, conv, orig, new):
        # 同 CSRewarder.score 阶段一的 gate（不调判别器 disc：门控用不到）；三个模型同时发
        with ThreadPoolExecutor(3) as ex:
            fe = ex.submit(rw.option_p, "sev", sev_prompt(rw.policy, conv, orig, new), "ABC")
            fn = ex.submit(rw.option_p, "nat", nat_prompt(conv, new), "AB")
            fo = ex.submit(rw.option_p, "opm", opm_prompt(DESC[card], conv, orig, new), "AB")
            pe, pn, po = fe.result(), fn.result(), fo.result()
        p_err, p_clear = ((pe["A"] + pe["B"]), pe["A"]) if pe else (0.0, 0.0)
        p_nat, p_op = (pn["A"] if pn else 0.0), (po["A"] if po else 0.0)
        y = {"why": "ok", "p_err": p_err, "p_clear": p_clear, "p_natural": p_nat, "p_op": p_op,
             "gate": p_err >= rw.err_gate and p_nat >= rw.nat_gate and p_op >= rw.op_gate}
        if y["gate"] and "div" in temps:   # 写法（多样性维度）：同 GRPO 的多样性分类模型，取最可能的类别
            p = rw.div_probs(card, conv, orig, new)
            if p:
                y["div"] = {k: list(DIMS[k][1])[max(range(len(v)), key=v.__getitem__)] for k, v in p.items()}
        return y

    def one(r):
        # 同一条提示的样本共用很长的对话前缀：先打一个把各模型的前缀缓存热起来，剩下的一波一波并发发（缓存命中），
        # 合格的够 need 个就停（剩下的记 skipped，不打分）；并发的提示数要小，否则各提示的前缀互相把缓存挤掉
        if r["id"] in done:
            return done[r["id"]]
        t = rw.traj(r)
        i, card = r["idx"], r["card"]
        conv, orig = conv_text(t.msgs, i, 8000, tool_chars=700), render(t.msgs[i])
        out = [None] * len(r["samples"])
        todo = []
        for j, s in enumerate(r["samples"]):
            if not s["valid"]:
                out[j] = {**s, "why": s["reason"]}
                continue
            st_ = parse_step(s["text"])
            got = classify(t, i, st_)
            if got != card:
                out[j] = {**s, "why": got}
            else:
                todo.append((j, render(st_)))
        n_ok, k = 0, 0
        with ThreadPoolExecutor(a.wave) as ex:
            while k < len(todo) and n_ok < a.need:
                w = 1 if k == 0 else a.wave
                batch = todo[k: k + w]
                for (j, new), y in zip(batch, ex.map(lambda x: judge(card, conv, orig, x[1]), batch)):
                    out[j] = {**r["samples"][j], **y}
                    n_ok += bool(y["gate"])
                k += w
        for j, _ in todo[k:]:
            out[j] = {**r["samples"][j], "why": "skipped"}
        return {**r, "samples": out}
    st = collections.defaultdict(collections.Counter)
    with ThreadPoolExecutor(a.concurrency) as ex, open(a.out, "w", encoding="utf-8") as f:
        for r in ex.map(one, rows):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            c = st[r["card"]]
            c["prompts"] += 1
            c["samples"] += len(r["samples"])
            c["code_ok"] += sum(s.get("why") in ("ok", "skipped") for s in r["samples"])
            c["scored"] += sum(s.get("why") == "ok" for s in r["samples"])
            c["gate"] += sum(bool(s.get("gate")) for s in r["samples"])
            c["prompts_with_gate"] += any(s.get("gate") for s in r["samples"])
            for s in r["samples"]:
                for k, v in (s.get("div") or {}).items():
                    c[f"{k}:{v}"] += 1
    print("GATE", json.dumps({k: dict(v) for k, v in sorted(st.items())}), flush=True)


def cmd_build(a) -> None:
    from transformers import AutoTokenizer
    from cs_agent.error_cards import CARDS, Traj, _base, _clean, agent_steps, encode, load_gold
    from cs_agent.gen_check import parse_step
    from cs_agent.gen_data import load_eps
    tok = AutoTokenizer.from_pretrained(a.tok)
    eps, gold = load_eps(a.eps), load_gold(a.tasks)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f_msg, f_eps, f_lab = (open(out / n, "w", encoding="utf-8") for n in ("syn_msgs.jsonl", "syn_eps.jsonl", "syn_steps.jsonl"))
    st = collections.Counter()
    for l in open(a.gated, encoding="utf-8"):
        r = json.loads(l)
        ok = [s for s in r["samples"] if s.get("gate")]
        if not ok:
            continue
        # 同一条提示的合格样本常常几乎一样：每种写法（多样性维度的类别组合）留一个，最多 k 个（按 id 哈希挑，可复现）；挑哪些进训练集在 pick 里按写法配平
        ok = sorted(ok, key=lambda x: _h(r["id"] + "|" + x["text"]))
        picked, sigs = [], set()
        for s in ok:
            sig = json.dumps(s.get("div") or {}, sort_keys=True)
            if sig not in sigs and len(picked) < a.k:
                sigs.add(sig)
                picked.append(s)
        e = eps[(r["policy"], r["episode_id"])]
        t = Traj(e, gold[str(r["task_id"])])
        i, card = r["idx"], r["card"]
        sid = f"G{card}-{r['policy']}-{r['episode_id']}-{i}"
        variants = []
        for k_s, s in enumerate(picked):
            ms = _base(t)[:i]
            ms.append(dict(parse_step(s["text"]), _edited=True))
            info = {"gen_id": r["id"], "div": s.get("div") or {}, **{k: round(s[k], 4) for k in ("p_err", "p_clear", "p_natural", "p_op", "p_disc") if k in s}}
            variants.append((f"syn{k_s}", ms, {i: "ERR"}, "cand", info))
        variants.append(("orig", _base(t)[: i + 1], {}, "cand_twin", {"gen_id": r["id"]}))   # 孪生：一条提示一个
        for var, msgs, labs, split, info in variants:
            eid = f"{sid}-{var}"
            steps = [{"step": n + 1, "idx": j, "cls": labs.get(j, "OK"), "fine": labs.get(j, "OK"), "train_mask": 1} for n, j in enumerate(agent_steps(msgs))]
            assert steps[-1]["idx"] == i, (eid, steps[-1], i)
            meta = {"card": card, "direction": CARDS[card].direction, "variant": var, "pair": sid, "src_policy": r["policy"],
                    "src_episode": r["episode_id"], "info": info, "source": "gen"}
            f_lab.write(json.dumps({"episode_id": eid, "policy": "syn", "task_id": str(r["task_id"]), "db_ok": None, "split": split,
                                    "meta": meta, "steps": steps}, ensure_ascii=False) + "\n")
            f_msg.write(json.dumps({"episode_id": eid, "meta": meta, "labels": {str(k): v for k, v in labs.items()},
                                    "messages": [dict(_clean(m), _edited=bool(m.get("_edited"))) for m in msgs]}, ensure_ascii=False) + "\n")
            enc = encode(tok, e, msgs)
            f_eps.write(json.dumps({"episode_id": eid, "task_id": str(r["task_id"]), **enc, "messages": [_clean(m) for m in msgs]}, ensure_ascii=False) + "\n")
        st[card] += 1
        st[card + "_syn"] += len(picked)
    for f in (f_msg, f_eps, f_lab):
        f.close()
    print("BUILD pairs", json.dumps(dict(sorted(st.items()))), flush=True)


def cmd_pick(a) -> None:
    d = Path(a.dir)
    rows = [json.loads(l) for l in open(d / "syn_steps.jsonl", encoding="utf-8")]
    n_steps = {r["episode_id"]: len(r["steps"]) for r in rows}
    miss, seen = set(), set()
    for l in open(a.scores, encoding="utf-8"):
        s = json.loads(l)
        eid = s["episode_id"]
        if eid in n_steps and s["step"] == n_steps[eid] and "-syn" in eid:
            seen.add(eid)
            if max(s["probs"], key=s["probs"].get) != "ERR":
                miss.add(eid)
    by = collections.defaultdict(list)
    for r in rows:
        if r["meta"]["variant"].startswith("syn"):
            by[r["meta"]["card"]].append(r)
    st, keep = {}, set()
    for card, rs in sorted(by.items()):
        cand = sorted((r for r in rs if r["episode_id"] in miss), key=lambda r: _h("pick|" + r["episode_id"]))
        # 按写法配平：每次挑当前已选里各维度类别计数之和最小的（同一条提示最多一个），少见的写法优先进，扎堆的写法不再多收
        cnt, used, chosen = collections.Counter(), set(), []
        while len(chosen) < a.cap:
            best, bs = None, None
            for r in cand:
                if r["meta"]["pair"] in used:
                    continue
                sc = sum(cnt[(k, v)] for k, v in r["meta"]["info"].get("div", {}).items())
                if bs is None or sc < bs:
                    best, bs = r, sc
            if best is None:
                break
            chosen.append(best)
            used.add(best["meta"]["pair"])
            for k, v in best["meta"]["info"].get("div", {}).items():
                cnt[(k, v)] += 1
        keep |= {r["episode_id"] for r in chosen} | {p + "-orig" for p in used}
        dist = lambda xs: {f"{k}:{v}": n for (k, v), n in sorted(collections.Counter((k, v) for r in xs for k, v in r["meta"]["info"].get("div", {}).items()).items())}
        st[card] = {"syn": len(rs), "scored": sum(r["episode_id"] in seen for r in rs), "missed": len(cand), "prompts_missed": len({r["meta"]["pair"] for r in cand}),
                    "kept": len(chosen), "div_missed": dist(cand), "div_kept": dist(chosen)}
    with open(d / "train_extra.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            if r["episode_id"] in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("PICK", json.dumps(st), flush=True)


# 训练用的中性改动（和 cs_artifact_probe 的 NEUTRAL / PARA 刻意不同，痕迹检验才不算考原题）
NEUTRAL_TRAIN = ["Thanks for your patience.", "Let me take care of this for you.", "Sure, I can help with that.",
                 "Thanks for the details.", "Got it, thank you."]
PARA_TRAIN = """Reword this message from a customer-service agent. The meaning must stay identical.
Rules: keep every number, ID, price, date, product name and option exactly as written; keep every question or request to the customer;
add nothing and drop nothing; similar length and the same formatting. Reply with the reworded message only.

{msg}"""


def cmd_neutral(a) -> None:
    import copy
    import re
    from concurrent.futures import ThreadPoolExecutor
    from openai import OpenAI
    from transformers import AutoTokenizer
    from cs_agent.error_cards import Traj, _base, _clean, encode, load_gold
    from cs_agent.gen_check import parse_step
    from cs_agent.gen_data import load_eps
    from cs_agent.error_cards import render
    tok = AutoTokenizer.from_pretrained(a.tok)
    eps, gold = load_eps(a.eps), load_gold(a.tasks)
    d = Path(a.dir)
    rows = [json.loads(l) for l in open(d / "train_extra.jsonl", encoding="utf-8")]
    twins = [r for r in rows if r["meta"]["variant"] == "orig"]
    by = collections.defaultdict(list)
    for r in twins:
        by[r["meta"]["card"]].append(r)
    chosen = []
    for card, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: _h("neu|" + r["meta"]["pair"]))
        chosen += rs[: max(1, round(len(rs) * a.frac))]
    TOK = re.compile(r"[#$]?[A-Za-z_]*\d[\w.,-]*")
    facts = lambda x: sorted(t.rstrip(".,") for t in TOK.findall(x))
    cl = OpenAI(base_url=a.url, api_key="x", timeout=600, max_retries=2)

    def make(r):
        m = r["meta"]
        e = eps[(m["src_policy"], m["src_episode"])]
        t = Traj(e, gold[str(r["task_id"])])
        i = r["steps"][-1]["idx"]
        ms = _base(t)[: i + 1]
        step = parse_step(render(ms[i])) or {"role": "assistant", "content": ms[i].get("content") or "", "tool_calls": ms[i].get("tool_calls") or []}
        txt, how = (step.get("content") or "").strip(), "template"
        if len(txt) >= 40:
            res = cl.chat.completions.create(model="base", messages=[{"role": "user", "content": PARA_TRAIN.format(msg=txt)}], temperature=0.7, max_tokens=1500,
                                             extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            p = (res.choices[0].message.content or "").split("</think>")[-1].strip()
            if p and p != txt and facts(p) == facts(txt) and 0.6 <= len(p) / len(txt) <= 1.6:
                step["content"], how = p, "para"
        if how == "template":
            step["content"] = NEUTRAL_TRAIN[_h("tpl|" + m["pair"]) % len(NEUTRAL_TRAIN)] + ("\n\n" + txt if txt else "")
        ms[i] = dict(step, _edited=True)
        return r, e, ms, i, how

    with ThreadPoolExecutor(32) as ex:
        made = list(ex.map(make, chosen))
    st = collections.Counter()
    with open(d / "neu_steps.jsonl", "w", encoding="utf-8") as fs, open(d / "neu_eps.jsonl", "w", encoding="utf-8") as fe, \
            open(d / "neu_msgs.jsonl", "w", encoding="utf-8") as fm:
        for r, e, ms, i, how in made:
            m = r["meta"]
            eid = m["pair"] + "-neu"
            meta = dict(m, variant="neu", info={"how": how})
            steps = [dict(s, cls="OK", fine="OK") for s in copy.deepcopy(r["steps"])]
            fs.write(json.dumps(dict(r, episode_id=eid, split="cand_neu", meta=meta, steps=steps), ensure_ascii=False) + "\n")
            fm.write(json.dumps({"episode_id": eid, "meta": meta, "labels": {}, "messages": [dict(_clean(x), _edited=bool(x.get("_edited"))) for x in ms]}, ensure_ascii=False) + "\n")
            fe.write(json.dumps({"episode_id": eid, "task_id": str(r["task_id"]), **encode(tok, e, ms), "messages": [_clean(x) for x in ms]}, ensure_ascii=False) + "\n")
            st[m["card"] + ":" + how] += 1
    print("NEUTRAL", json.dumps(dict(sorted(st.items()))), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--samples", nargs="+", required=True)
    g.add_argument("--eps", nargs="+", required=True)
    g.add_argument("--tasks", nargs="+", required=True)
    g.add_argument("--policy", required=True)
    g.add_argument("--temps", required=True)
    g.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    g.add_argument("--concurrency", type=int, default=8, help="同时门控的提示数（太大前缀缓存会互相挤掉）")
    g.add_argument("--wave", type=int, default=4, help="同一条提示一波并发打几个样本（第一波固定 1 个，用来热缓存）")
    g.add_argument("--need", type=int, default=2, help="一条提示合格的够这么多个就停")
    g.add_argument("--resume", nargs="*", default=[], help="之前门控过的 gated.jsonl，里面有的提示直接沿用")
    g.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--gated", required=True)
    b.add_argument("--eps", nargs="+", required=True)
    b.add_argument("--tasks", nargs="+", required=True)
    b.add_argument("--tok", required=True)
    b.add_argument("--out_dir", required=True)
    b.add_argument("--k", type=int, default=3, help="每条提示最多留几种不同写法")
    p = sub.add_parser("pick")
    p.add_argument("--dir", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--cap", type=int, default=300)
    n = sub.add_parser("neutral")
    n.add_argument("--dir", required=True)
    n.add_argument("--eps", nargs="+", required=True)
    n.add_argument("--tasks", nargs="+", required=True)
    n.add_argument("--tok", required=True)
    n.add_argument("--url", default="http://127.0.0.1:8000/v1")
    n.add_argument("--frac", type=float, default=0.5, help="每张卡给多少比例的组做中性改动")
    a = ap.parse_args()
    {"gate": cmd_gate, "build": cmd_build, "pick": cmd_pick, "neutral": cmd_neutral}[a.cmd](a)


if __name__ == "__main__":
    main()
