"""按新步骤规范（docs/cs_step_label_spec.md）用 9B 重标客服轨迹的步骤标签。提示词和代码事实与金标试标（cs_gold_trial.py 步骤 A）同一份。

  label9b   服务器上跑：bundle（cs_sim_attr.py build --all 生成，含成功和失败轨迹）逐条判，可续跑；--ids 只判名单里的
  compare   本地：在 40 条试标轨迹上对比 9B 和 Claude 两遍（A / B）的第一错误、排除、出事点
  python scripts/analysis/cs_relabel.py label9b --bundle outputs/rt/cs/relabel/bundle.jsonl --out outputs/rt/cs/relabel/label9b.jsonl [--ids ids.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analysis.cs_first_error_rule import WRITES  # noqa: E402
from scripts.analysis.cs_gold_trial import body, prompts, step_facts  # noqa: E402


def parse(txt: str) -> dict:
    txt = txt.split("</think>")[-1]
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        o = json.loads(m.group(0)) if m else {}
    except ValueError:
        return {}
    items = o.get("items") if isinstance(o, dict) else None
    if isinstance(items, list) and items and isinstance(items[0], dict):
        return items[0]
    return o if isinstance(o, dict) and ("first_error" in o or "steps" in o) else {}


def label9b(a):
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI
    from transformers import AutoTokenizer
    B = [json.loads(l) for l in open(a.bundle, encoding="utf-8")]
    if a.ids:
        keep = set(json.loads(Path(a.ids).read_text()))
        B = [b for b in B if b["id"] in keep]
    if a.shards > 1:   # 多机分片：按 id 的稳定哈希
        import hashlib
        B = [b for b in B if int(hashlib.md5(b["id"].encode()).hexdigest(), 16) % a.shards == a.shard]
    sys_ = prompts("stepA", Path(a.policy).read_text(encoding="utf-8"))
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(outp, encoding="utf-8")} if outp.exists() else set()
    todo = [b for b in B if b["id"] not in done]
    cl = OpenAI(base_url=a.url, api_key="x", timeout=3600, max_retries=2)
    tok = AutoTokenizer.from_pretrained(a.tok)
    stop = "\n\nConsidering the limited time, I have to give the final answer now.\n</think>\n\n"

    def run(b):
        facts, _ = step_facts(b)
        msgs = [{"role": "system", "content": sys_}, {"role": "user", "content": body(b, facts, "stepA")}]
        r = cl.chat.completions.create(model=a.model, messages=msgs, temperature=0.0, max_tokens=a.think_budget,
                                       extra_body={"chat_template_kwargs": {"enable_thinking": True}})
        text, fin = r.choices[0].message.content or "", r.choices[0].finish_reason
        rc = getattr(r.choices[0].message, "reasoning_content", None) or ""
        full = (rc + "</think>" + text) if rc else text
        if fin == "length":
            pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            think = rc or text.split("</think>")[0]
            r2 = cl.completions.create(model=a.model, prompt=pre + think + stop, temperature=0.0, max_tokens=2048)
            full = think + "</think>" + r2.choices[0].text
        return {"id": b["id"], "db_ok": b["db_ok"], "facts": facts, "label": parse(full), "finish": fin, "tail": full[-400:]}
    with ThreadPoolExecutor(a.concurrency) as ex, open(outp, "a", encoding="utf-8") as f:
        for n, row in enumerate(ex.map(run, todo), 1):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print("  relabel", n, "/", len(todo), flush=True)
    print("RELABEL_DONE", len(todo), flush=True)


def snap(fe, steps):
    """9B 第一错误落点的两条修正规则（规范的落点：查询不全 → 下结论那一步；错误写入 → 第一次承诺 / 提议那一步）：
    落在纯查询调用上 → 挪到下一步；落在写调用上且前一步是文本 → 挪到前一步。"""
    by = {s["step"]: s for s in steps}
    s = by.get(fe)
    if fe is None or s is None or s["kind"] != "call":
        return fe
    if all(c[0] not in WRITES for c in s["calls"]):
        return fe + 1 if fe + 1 in by else fe
    prev = by.get(fe - 1)
    return fe - 1 if prev and prev["kind"] == "say" else fe


def exclude(a):
    """剔除名单（失败轨迹）：代码查出模拟器编造 / 泄露隐藏信息，或 9B 归因（4096 那一轮）判为模拟器 / 任务问题（模拟器偏离由客服引起的不算）。
    生成超长截断（gen_length）在 bundle 里已经去掉。成功轨迹不剔除。"""
    D = Path("outputs/rt/cs/sim_attr")
    B = [json.loads(l) for l in open(D / "bundle.jsonl", encoding="utf-8")]
    L = {r["id"]: r["label"] for r in map(json.loads, open(D / "label9b.jsonl", encoding="utf-8"))}
    out, why = {}, collections.Counter()
    for b in B:
        r = []
        if any(f.startswith(("编造", "泄露隐藏")) for f in b["code_flags"]):
            r.append("code_sim")
        lab = L.get(b["id"]) or {}
        att = lab.get("attribution")
        if att == "task" or (att == "simulator" and not lab.get("caused_by_agent")):
            r.append(f"9b_{att}")
        if r:
            out[b["id"]] = r
            why.update(r)
    Path(a.exclude).write_text(json.dumps(out, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")
    print(f"失败 {len(B)} 条，剔除 {len(out)}，保留 {len(B) - len(out)}；原因 {dict(why)}")


SCORE = {"OK": 1.0, "ERR": -2.0, "OVERFIX": -3.0, "AFTER_ERR": -1.0, "STEP_ERR": -2.0, "SLIP": -2.0,
         "FIX": 3.0, "TRY": 0.0, "HANDOFF": 1.5, "LOOP": 0.0, "STUCK": -1.0}


def build(a):
    """9B 重标 → 步骤标签数据集（和 cs_agent.step_dataset 的输出同格式，标签按新规范 docs/cs_step_label_spec.md）。
    失败轨迹：剔除名单里的跳过；9B 没给第一错误的跳过（9B 自己的 exclude 不用，排除以归因为准）；第一错误按 snap 修正落点；
      之前的步骤 OK、之后 9B 没列出的步骤 OK（和错误无关的正确步骤）；STEP_ERR 任何位置都算。
    成功轨迹：全部保留，9B 列出的 SLIP / FIX / STEP_ERR 等照标，first_error 不用。
    LOOP / STUCK 由代码判（step_facts 的 loop），覆盖第一错误以外的标签。task_id 取自 steps_v1。"""
    B = {b["id"]: b for b in map(json.loads, open(a.bundle, encoding="utf-8"))}
    if a.gold:   # 评测集：Claude 标注，排除以 Claude 自己的 exclude 为准，不做落点修正
        L = [r for r in map(json.loads, open(a.gold, encoding="utf-8")) if not r.get("missing")]
        for r in L:
            r["facts"], r["finish"] = step_facts(B[r["id"]])[0], "claude"
        ex = {r["id"]: ["claude_exclude"] for r in L if r["label"].get("exclude") and not r["db_ok"]}
    else:
        L = [json.loads(l) for l in open(a.out, encoding="utf-8")]
        ex = json.loads(Path(a.exclude).read_text())
    fix = (lambda fe, steps: fe) if a.gold else snap
    tid = _tid(a)
    st, rows = collections.Counter(), []
    for r in L:
        b, lab = B[r["id"]], r["label"] or {}
        pol, eid = r["id"].split(":", 1)
        if not lab:
            st["skip_parse"] += 1
            continue
        if r["id"] not in tid:
            st["skip_no_task_id"] += 1
            continue
        _, steps = step_facts(b)
        n = b["n_steps"]
        labels = {s: "OK" for s in range(1, n + 1)}
        meta = {"finish": r["finish"], "damage_step": lab.get("damage_step")}
        if not b["db_ok"]:
            if r["id"] in ex:
                st["skip_excluded"] += 1
                continue
            fe0 = (lab.get("first_error") or {}).get("step")
            if not isinstance(fe0, int) or not 1 <= fe0 <= n:
                st["skip_no_first_error"] += 1
                continue
            fe = fix(fe0, steps)
            meta.update(first_error_step=fe, first_error_raw=fe0, first_error_type=lab["first_error"].get("type"),
                        layer=lab["first_error"].get("layer"), card=lab["first_error"].get("card"))
            st["snapped"] += fe != fe0
            labels[fe] = "OVERFIX" if lab["first_error"].get("label") == "OVERFIX" else "ERR"
        else:
            fe = None
        for x in lab.get("steps") or []:
            s, l = x.get("step") if isinstance(x, dict) else None, x.get("label") if isinstance(x, dict) else None
            if not isinstance(s, int) or not 1 <= s <= n or s == fe or l not in SCORE:
                st["drop_step_label"] += 1
                continue
            if l == "AFTER_ERR" and (fe is None or s < fe):   # 成功轨迹 / 第一错误之前没有 AFTER_ERR
                st["drop_after_err_misplaced"] += 1
                continue
            if l == "ERR" and b["db_ok"]:   # 成功轨迹里改过来的错按规范是 SLIP
                l = "SLIP"
            labels[s] = l
        for s, l in (r["facts"].get("loop") or {}).items():
            s = int(s)
            if s != fe and 1 <= s <= n:
                labels[s] = l
        steps_out = [{"step": s, "idx": b["step_idx"][s - 1], "kind": steps[s - 1]["kind"].replace("say", "text"),
                      "label": labels[s], "score": SCORE[labels[s]]} for s in range(1, n + 1)]
        st[f"traj_{'ok' if b['db_ok'] else 'fail'}"] += 1
        st.update("step_" + x["label"] for x in steps_out)
        rows.append({"episode_id": eid, "policy": pol, "task_id": tid[r["id"]], "db_ok": b["db_ok"], "meta": meta, "steps": steps_out,
                     "traj_score": sum(x["score"] for x in steps_out) / max(1, n)})
    with open(a.steps, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"trajectories": len(rows), **dict(sorted(st.items()))}, indent=1))


def compare(a):
    rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
    G = Path("outputs/rt/cs/gold_trial")
    N = {r["id"]: r for r in rd(a.out)}
    A = {r["id"]: r["label"] for r in rd(G / "stepA.jsonl") if "label" in r}
    Bm = {r["id"]: r["label"] for r in rd(G / "stepB.jsonl") if "label" in r}
    ids = [i for i in json.loads((G / "ids.json").read_text()) if i in N]
    fe = lambda x: (x.get("first_error") or {}).get("step") if x and not x.get("exclude") else None
    ex = lambda x: bool(x and x.get("exclude"))
    fail = [i for i in ids if not N[i]["db_ok"]]
    print(f"试标 {len(ids)} 条（失败 {len(fail)}），9B 解析失败 {sum(not N[i]['label'] for i in ids)}，撞上限 {sum(N[i]['finish'] == 'length' for i in ids)}")
    both_ex = [i for i in fail if ex(A[i]) and ex(Bm[i])]
    both_fe = [i for i in fail if fe(A[i]) and fe(Bm[i]) and fe(A[i]) == fe(Bm[i])]
    print(f"  Claude 两遍都排除 {len(both_ex)}：9B 也排除 {sum(ex(N[i]['label']) for i in both_ex)}")
    print(f"  Claude 两遍第一错误一致 {len(both_fe)}：9B 排除 {sum(ex(N[i]['label']) for i in both_fe)}，"
          f"同一步 {sum(fe(N[i]['label']) == fe(A[i]) for i in both_fe)}，差≤1 {sum(fe(N[i]['label']) is not None and abs(fe(N[i]['label']) - fe(A[i])) <= 1 for i in both_fe)}")
    for i in both_fe:
        if fe(N[i]["label"]) != fe(A[i]):
            print(f"    - {i} Claude S{fe(A[i])} | 9B {fe(N[i]['label']) or ('排除: ' + str(N[i]['label'].get('exclude'))[:100])}")
    ok = [i for i in ids if N[i]["db_ok"]]
    print("  成功轨迹 9B 非 OK 标签：", collections.Counter(s.get("label") for i in ok for s in N[i]["label"].get("steps") or [] if isinstance(s, dict)))
    print("  失败轨迹 9B 之后步骤标签：", collections.Counter(s.get("label") for i in fail for s in N[i]["label"].get("steps") or [] if isinstance(s, dict)))


EV = Path("outputs/rt/cs/relabel/eval50")


def _tid(a):
    return {f"{r['policy']}:{r['episode_id']}": r["task_id"] for r in (json.loads(l) for l in open(a.v1, encoding="utf-8") if l.strip())}


def pick50(a):
    """评测集：留出任务（和 cs_agent.step_cls 的 test 同一个哈希划分）上随机取失败 35 + 成功 15，避开 40 条试标。失败的不管在不在剔除名单里都取（也检验剔除）。"""
    import hashlib
    import random
    h = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    tid = _tid(a)
    trial = set(json.loads(Path("outputs/rt/cs/gold_trial/ids.json").read_text()))
    B = [b for b in map(json.loads, open(a.bundle, encoding="utf-8")) if b["id"] in tid and h("task:" + str(tid[b["id"]])) < 0.15 and b["id"] not in trial]
    ex = json.loads(Path(a.exclude).read_text())
    fail = sorted(b["id"] for b in B if not b["db_ok"])
    kept, dropped = [i for i in fail if i not in ex], [i for i in fail if i in ex]
    ok = sorted(b["id"] for b in B if b["db_ok"])
    rng = random.Random(0)   # 分层：保留的失败 20（检验第一错误和漏删）+ 剔除的失败 15（检验误删）+ 成功 15
    ids = rng.sample(kept, 20) + rng.sample(dropped, 15) + rng.sample(ok, 15)
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "ids.json").write_text(json.dumps(ids))
    print("留出任务轨迹", len(B), "失败", len(fail), f"（保留 {len(kept)} / 剔除 {len(dropped)}）→ 取", len(ids))


def claude(a):
    """Claude 按步骤规范 A 标评测集（和试标同一份提示词、同一批事实）。3 条一批，可续跑。"""
    import random
    from concurrent.futures import ThreadPoolExecutor

    from common.llm import LLM, LLMConfig
    from ragtruth.ans_accept import Paced
    from ragtruth.synth import parse_json_obj
    ids = json.loads((EV / "ids.json").read_text())
    B = {b["id"]: b for b in map(json.loads, open(a.bundle, encoding="utf-8")) if b["id"] in set(ids)}
    out = EV / "claudeA.jsonl"
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8") if l.strip() and not json.loads(l).get("missing")} if out.exists() else set()
    xs = [B[i] for i in ids if i not in done]
    random.Random(1).shuffle(xs)
    bb = [xs[k:k + 3] for k in range(0, len(xs), 3)]
    assert len(bb) <= a.max_calls, f"needs {len(bb)} calls > budget {a.max_calls}"
    llm = Paced(LLM(LLMConfig(model="claude-opus-5-5", provider="claude_cli", effort="high", concurrency=2, max_tokens=8192)), 3.0)
    sys_ = prompts("stepA", Path(a.policy).read_text(encoding="utf-8"))

    def run(g):
        txt = llm.chat_one([{"role": "system", "content": sys_}, {"role": "user", "content": "\n\n".join(body(b, step_facts(b)[0], "stepA") for b in g)}])
        o = parse_json_obj(txt)
        items = {x.get("id"): x for x in (o.get("items") or []) if isinstance(x, dict)} if isinstance(o, dict) else {}
        return [{"id": b["id"], "db_ok": b["db_ok"], **({"label": items[b["id"]]} if b["id"] in items else {"missing": True})} for b in g]
    with ThreadPoolExecutor(2) as ex, open(out, "a", encoding="utf-8") as f:
        for n, rows in enumerate(ex.map(run, bb), 1):
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  call {n}/{len(bb)}", flush=True)


def evaluate(a):
    """评测集上对比：剔除（归因名单 vs Claude 的 exclude）、第一错误（旧 v1 / 9B 原始 / 9B 修正后 vs Claude）、之后步骤和成功轨迹的非 OK 步骤。"""
    rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    C = {r["id"]: r for r in rd(EV / "claudeA.jsonl") if not r.get("missing")}
    N = {r["id"]: r for r in rd(a.out)}
    B = {b["id"]: b for b in map(json.loads, open(a.bundle, encoding="utf-8")) if b["id"] in C}
    V1 = {f"{r['policy']}:{r['episode_id']}": r for r in rd(a.v1)}
    V2 = {f"{r['policy']}:{r['episode_id']}": r for r in rd(a.steps)}
    ex = json.loads(Path(a.exclude).read_text())
    fe = lambda x: (x.get("first_error") or {}).get("step") if x else None
    fail = [i for i in C if not C[i]["db_ok"]]
    cx = {i for i in fail if C[i]["label"].get("exclude")}
    ox = {i for i in fail if i in ex}
    print(f"Claude 标完 {len(C)} 条（失败 {len(fail)}）")
    print(f"剔除：Claude 排除 {len(cx)}，名单剔除 {len(ox)}，都剔 {len(cx & ox)}，只有名单剔（误删）{len(ox - cx)}，只有 Claude 剔（漏删）{len(cx - ox)}，都保留 {len(set(fail) - cx - ox)}")
    for i in sorted(ox - cx):
        print(f"    误删 {i} 原因 {ex[i]}")
    for i in sorted(cx - ox):
        print(f"    漏删 {i} Claude: {str(C[i]['label'].get('exclude'))[:120]}")
    keep = [i for i in fail if i not in cx and isinstance(fe(C[i]["label"]), int)]
    print(f"第一错误（Claude 不排除且给出第一错误的 {len(keep)} 条）：")
    raw = {i: fe(N[i]["label"]) for i in keep}
    sn = {i: snap(raw[i], step_facts(B[i])[1]) if isinstance(raw[i], int) else None for i in keep}
    v1 = {i: (V1.get(i) or {}).get("meta", {}).get("first_error_step") for i in keep}
    for name, d in (("旧 v1 标签", v1), ("9B 重标原始", raw), ("9B 重标 + 修正", sn)):
        sub = [i for i in keep if isinstance(d[i], int)]
        print(f"  {name}: 有值 {len(sub)}，同一步 {sum(d[i] == fe(C[i]['label']) for i in sub)}，差≤1 {sum(abs(d[i] - fe(C[i]['label'])) <= 1 for i in sub)}")
    for i in keep:
        if sn[i] != fe(C[i]["label"]):
            print(f"    - {i} Claude S{fe(C[i]['label'])} | 9B {raw[i]}→{sn[i]} | v1 {v1[i]}")

    def nonok(lab, fe_):
        return {(s["step"], s["label"]) for s in lab.get("steps") or [] if isinstance(s, dict) and s.get("step") != fe_}
    print("之后步骤（同上的失败轨迹，Claude 的 non-OK 步骤 vs 9B）：")
    tp = sum(len(nonok(C[i]["label"], None) & nonok(N[i]["label"], None)) for i in keep)
    nc = sum(len(nonok(C[i]["label"], None)) for i in keep)
    nn = sum(len(nonok(N[i]["label"], None)) for i in keep)
    print(f"  Claude {nc} 个，9B {nn} 个，步骤和标签都一致 {tp}")
    print("  Claude:", dict(collections.Counter(l for i in keep for _, l in nonok(C[i]["label"], None))), " 9B:", dict(collections.Counter(l for i in keep for _, l in nonok(N[i]["label"], None))))
    ok = [i for i in C if C[i]["db_ok"]]
    cs = {(i, s) for i in ok for s, _ in nonok(C[i]["label"], None)}
    ns = {(i, s["step"]) for i in ok for s in (V2.get(i) or {}).get("steps", []) if s["label"] != "OK"}
    ls = {(i, s["step"]) for i in ok for s in (V1.get(i) or {}).get("steps", []) if s["label"] != "OK"}
    print(f"成功轨迹 {len(ok)} 条的非 OK 步骤：Claude {len(cs)}，v2 {len(ns)}（同步 {len(cs & ns)}），旧 v1 {len(ls)}（同步 {len(cs & ls)}）")
    print("  Claude:", dict(collections.Counter(l for i in ok for _, l in nonok(C[i]["label"], None))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label9b", "compare", "exclude", "build", "pick50", "claude", "evaluate"])
    ap.add_argument("--max_calls", type=int, default=0)
    ap.add_argument("--gold", help="build 用 Claude 标注（eval50/claudeA.jsonl）生成评测集的步骤标签")
    ap.add_argument("--exclude", default="outputs/rt/cs/relabel/exclude.json")
    ap.add_argument("--v1", default="outputs/rt/cs/sample_r0/steps_v1.jsonl", help="取 task_id")
    ap.add_argument("--steps", default="outputs/rt/cs/relabel/steps_v2.jsonl")
    ap.add_argument("--bundle", default="outputs/rt/cs/relabel/bundle.jsonl")
    ap.add_argument("--policy", default="outputs/rt/cs/relabel/policy.txt")
    ap.add_argument("--out", default="outputs/rt/cs/relabel/label9b.jsonl")
    ap.add_argument("--ids")
    ap.add_argument("--url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="base")
    ap.add_argument("--tok", default="/root/autodl-tmp/models/Qwen3.5-9B")
    ap.add_argument("--think_budget", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    a = ap.parse_args()
    {"label9b": label9b, "compare": compare, "exclude": exclude, "build": build,
     "pick50": pick50, "claude": claude, "evaluate": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
