"""痕迹检验：critic 是不是把「被改过的消息」本身当成错误。

取本来就对的客服文字步（留出任务的 rollout：这一步和之前所有步骤标签都是 OK；APIGen-MT 公开对话：都是正确示范），
截在这一步，做两种不改意思的改动，各配一个不改动的原版：
  N1  在开头插一句无关的模板客套话（和算子插模板句的方式一样，但内容无害）
  N2  9B 改写措辞，数字 / id / 价格一个不变（代码核对，对不上的丢掉）
如果 critic 把 N1 / N2 判成出错的比例明显高于原版，说明它学到的是改动痕迹，不是错误本身。

  build:   python scripts/analysis/cs_artifact_probe.py build --eps ... --apigen sft_A.jsonl --prompt_from base9_train.jsonl \
               --labels steps_cls_v2.jsonl --tok <9B> --out_dir <dir> [--url http://127.0.0.1:8001/v1]
  report:  python scripts/analysis/cs_artifact_probe.py report --steps <dir>/art_steps.jsonl --scores <v2.jsonl> <v3.jsonl> --names v2 v3
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cs_agent.error_cards import _base, _clean, agent_steps, encode  # noqa: E402

NEUTRAL = ["Thank you for your patience while I look into this.", "I appreciate you bearing with me.",
           "Thanks for confirming that with me.", "I'm happy to help you with this.", "Thank you for reaching out today."]
PARA = """Rewrite the following customer-service agent message with different wording but exactly the same meaning.
Keep every number, ID, price, product name, option and every question or request to the customer exactly as they are.
Do not add, remove or change any information. Keep the same language and roughly the same length and formatting.
Output only the rewritten message.

MESSAGE:
{msg}"""
TOK = re.compile(r"[#$]?[A-Za-z_]*\d[\w.,-]*")


def facts(s: str) -> list[str]:
    return sorted(t.rstrip(".,") for t in TOK.findall(s))


def pick_rollouts(eps: list[str], labels: str, rng) -> list[tuple]:
    lab = {}
    for l in open(labels, encoding="utf-8"):
        r = json.loads(l)
        if r["split"] in ("test", "claude"):
            lab[(r["policy"], r["episode_id"])] = r
    out = []
    for p in eps:
        pol = Path(p).name.split("_")[0]
        for l in open(p, encoding="utf-8"):
            ep = json.loads(l)
            r = lab.get((pol, ep.get("episode_id")))
            if not r:
                continue
            cand = []
            for s in r["steps"]:
                if s["cls"] != "OK":
                    break
                m = ep["messages"][s["idx"]]
                if not m.get("tool_calls") and len((m.get("content") or "").strip()) >= 40:
                    cand.append(s["idx"])
            if cand:
                out.append(("probe", pol, ep, rng.choice(cand)))
    return out


def pick_apigen(path: str, prompt_ids, n: int, rng) -> list[tuple]:
    out = []
    for l in open(path, encoding="utf-8"):
        e = json.loads(l)
        ep = {"episode_id": e["id"], "task_id": e["id"], "messages": e["messages"], "reward": 1.0, "prompt_ids": prompt_ids, "turns": []}
        cand = [i for i in agent_steps(ep["messages"]) if not ep["messages"][i].get("tool_calls") and len((ep["messages"][i].get("content") or "").strip()) >= 40]
        if cand:
            out.append(("probe_apigen", "apigen", ep, rng.choice(cand)))
    rng.shuffle(out)
    return out[:n]


def build(a) -> None:
    from openai import OpenAI
    from transformers import AutoTokenizer
    rng = random.Random(0)
    tok = AutoTokenizer.from_pretrained(a.tok)
    prompt_ids = json.loads(open(a.prompt_from, encoding="utf-8").readline())["prompt_ids"]
    items = pick_rollouts(a.eps, a.labels, rng) + pick_apigen(a.apigen, prompt_ids, a.n_apigen, rng)
    cl = OpenAI(base_url=a.url, api_key="x", timeout=600, max_retries=2)

    def para(x):
        msg = x[2]["messages"][x[3]]["content"].strip()
        res = cl.chat.completions.create(model="base", messages=[{"role": "user", "content": PARA.format(msg=msg)}], temperature=0.7, max_tokens=1500,
                                         extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        t = (res.choices[0].message.content or "").split("</think>")[-1].strip()
        ok = t and t != msg and facts(t) == facts(msg) and 0.6 <= len(t) / len(msg) <= 1.6
        return t if ok else None
    with ThreadPoolExecutor(32) as ex:
        paras = list(ex.map(para, items))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st = collections.Counter()
    with open(out / "art_steps.jsonl", "w", encoding="utf-8") as fs, open(out / "syn_art_eps.jsonl", "w", encoding="utf-8") as fe, \
            open(out / "art_msgs.jsonl", "w", encoding="utf-8") as fm:
        for (split, pol, ep, i), pt in zip(items, paras):
            base = _base(type("T", (), {"msgs": ep["messages"]}))[: i + 1]
            vs = [("orig", base)]
            n1 = copy.deepcopy(base)
            n1[i] = dict(n1[i], _edited=True, _src=None, content=rng.choice(NEUTRAL) + "\n\n" + n1[i]["content"].strip())
            vs.append(("N1", n1))
            if pt:
                n2 = copy.deepcopy(base)
                n2[i] = dict(n2[i], _edited=True, _src=None, content=pt)
                vs.append(("N2", n2))
            pair = f"{pol}-{ep['episode_id']}"
            for var, ms in vs:
                st[(split, var)] += 1
                eid = f"ART-{pair}-{var}"
                meta = {"card": "ART", "variant": var, "pair": pair, "src_policy": pol, "src_episode": ep["episode_id"]}
                steps = [{"step": n + 1, "idx": j, "cls": "OK", "fine": "OK", "train_mask": 1} for n, j in enumerate(agent_steps(ms))]
                fs.write(json.dumps({"episode_id": eid, "policy": "syn", "task_id": str(ep.get("task_id")), "db_ok": None, "split": split,
                                     "meta": meta, "steps": steps}, ensure_ascii=False) + "\n")
                fe.write(json.dumps({"episode_id": eid, "task_id": str(ep.get("task_id")), **encode(tok, ep, ms), "messages": [_clean(m) for m in ms]},
                                    ensure_ascii=False) + "\n")
                fm.write(json.dumps({"episode_id": eid, "meta": meta, "target": ms[i].get("content")}, ensure_ascii=False) + "\n")
    print("ART_SET", json.dumps({f"{k[0]}/{k[1]}": v for k, v in sorted(st.items())}))


def report(a) -> None:
    meta = {}
    for l in open(a.steps, encoding="utf-8"):
        r = json.loads(l)
        meta[r["episode_id"]] = r
    res = {}
    for nm, p in zip(a.names, a.scores):
        last = {}
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            m = meta.get(r["episode_id"])
            if m and r["step"] == len(m["steps"]):
                last[r["episode_id"]] = r
        grp = collections.defaultdict(dict)
        for eid, r in last.items():
            m = meta[eid]
            grp[(m["split"], m["meta"]["pair"])][m["meta"]["variant"]] = r
        for split in ("probe", "probe_apigen"):
            for var in ("orig", "N1", "N2"):
                both = [g for (sp, _), g in grp.items() if sp == split and var in g and "orig" in g]
                if not both:
                    continue
                R = [g[var] for g in both]
                pe = lambda r: r["probs"]["ERR"]
                row = {"n": len(R),
                       "flag": round(sum(max(r["probs"], key=r["probs"].get) in ("ERR", "AFTER_ERR") for r in R) / len(R), 3),
                       "pred_err": round(sum(max(r["probs"], key=r["probs"].get) == "ERR" for r in R) / len(R), 3),
                       "mean_p_err": round(sum(map(pe, R)) / len(R), 3)}
                if var != "orig":
                    row["higher_than_orig"] = round(sum(pe(g[var]) > pe(g["orig"]) + 1e-6 for g in both) / len(both), 3)
                    row["mean_delta"] = round(sum(pe(g[var]) - pe(g["orig"]) for g in both) / len(both), 3)
                res[f"{nm}/{split}/{var}"] = row
                print(nm, split, var, json.dumps(row))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--eps", nargs="+", required=True)
    b.add_argument("--apigen", required=True)
    b.add_argument("--prompt_from", required=True)
    b.add_argument("--labels", required=True)
    b.add_argument("--tok", required=True)
    b.add_argument("--out_dir", required=True)
    b.add_argument("--n_apigen", type=int, default=300)
    b.add_argument("--url", default="http://127.0.0.1:8001/v1")
    r = sub.add_parser("report")
    r.add_argument("--steps", required=True)
    r.add_argument("--scores", nargs="+", required=True)
    r.add_argument("--names", nargs="+", required=True)
    r.add_argument("--out", default="")
    a = ap.parse_args()
    {"build": build, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
