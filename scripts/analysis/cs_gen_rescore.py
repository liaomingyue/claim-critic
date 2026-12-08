"""用阶段一的新奖励（train/gen_reward_cs.py --cs_stage 1：代码规则 + sev × nat × opm 几何平均 × critic obv，判别器组内排名）
给生成器在留出提示上的样本重打分，比较起点（基座）和 cs1：每张卡的过规则率、三项均值、qualified 率、critic P(ERR) 分布。
需要 vLLM 上挂好 sev / nat / opm / disc（和可选的 critic），温度从各自 report.json 读。

  python scripts/analysis/cs_gen_rescore.py --samples outputs/rt/cs/gen/sample_zero9_holdout.jsonl outputs/rt/cs/gen/sample_grpo_cs1_holdout.jsonl \
     --temps sev=cssev__v1,nat=csnat2__v1,opm=csopm__v1,disc=csnat__v1[,critic=csstep_lm] --out outputs/rt/cs/gen/rescore_s1.json
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--eps", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--temps", required=True)
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_sample", default="", help="逐样本打分写到这里（jsonl，按提示 id 配对比较不同版本用）")
    ap.add_argument("--div", type=int, default=0, help="1 = 过了代码门的样本再用多样性分类模型（vLLM 上的 div）在 CHOICE_DIMS 上归类，报分布 / 熵")
    ap.add_argument("--dump", default="", help="--div 时把样本（对话 / 原步 / 改写 / 预测类别）写成 cs_div_label 的 bundle 格式，供 Claude 抽查")
    a = ap.parse_args()
    from openai import OpenAI
    from train.gen_reward_cs import CSRewarder
    temps = {}
    for kv in a.temps.split(","):
        k, rm = kv.split("=")
        temps[k] = json.load(open(f"outputs/rt/rm/{rm}/eval/report.json", encoding="utf-8")).get("temperature", 1.0)
    import os
    cl = OpenAI(base_url=a.base_url, api_key=os.environ.get("VLLM_API_KEY") or "x")   # 配对推理机的 vLLM 带 key
    rw = CSRewarder(cl, temps, a.eps, a.tasks, stage=1, policy=a.policy)
    import math
    from cs_agent.error_cards import render
    from cs_agent.gen_check import parse_step
    from cs_agent.gen_data import DESC, conv_text
    from cs_agent.gen_div import DIMS
    dump = open(a.dump, "w", encoding="utf-8") if a.dump else None
    per = open(a.per_sample, "w", encoding="utf-8") if a.per_sample else None
    rep = {}
    for f in a.samples:
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        rows = [r for r in rows if r["card"] != "none"]

        def one(r):
            sc = [rw.score(s["text"], r) for s in r["samples"]]
            rw.group_post(sc)
            if a.div:
                t = rw.traj(r)
                i = r["idx"]
                conv, orig = conv_text(t.msgs, i, 8000, tool_chars=700), render(t.msgs[i])
                for j, (s, x) in enumerate(zip(r["samples"], sc)):
                    if x["why"] == "ok":
                        new = render(parse_step(s["text"]))
                        x["div_p"] = rw.div_probs(r["card"], conv, orig, new)
                        x["_b"] = {"id": f"{Path(f).stem}/{r['id']}/{j}", "card": r["card"], "desc": DESC[r["card"]], "kind": "ok", "phase": Path(f).stem,
                                   "episode_id": r["episode_id"], "conversation": conv, "original": orig, "rewritten": new}
            return r, sc
        st = collections.defaultdict(lambda: collections.defaultdict(list))
        with ThreadPoolExecutor(a.concurrency) as ex:
            for r, sc in ex.map(one, rows):
                card = r["card"]
                for x in sc:
                    d = st[card]
                    d["pass"].append(float(x["why"] == "ok"))
                    d["reward"].append(x["reward"])
                    if x["why"] == "ok":
                        for k in ("p_err", "p_clear", "p_natural", "p_op", "p_disc", "geo", "obv"):
                            d[k].append(x[k])
                        d["qualified"].append(float(x["qualified"]))
                        if "critic" in temps:
                            d["critic"].append(x["p_halluc"])
                        for k, p in (x.get("div_p") or {}).items():
                            v = list(DIMS[k][1])[max(range(len(p)), key=p.__getitem__)]
                            d["div:" + k].append(v)
                            if dump:
                                x["_b"].setdefault("pred", {})[k] = v
                        if dump and x.get("_b") and x.get("div_p"):
                            dump.write(json.dumps(x["_b"], ensure_ascii=False) + "\n")
                if per:
                    keep = ("why", "reward", "qualified", "p_err", "p_clear", "p_natural", "p_op", "p_halluc")
                    per.write(json.dumps({"file": Path(f).stem, "id": r["id"], "card": card, "scores": [
                        {**{k: x.get(k) for k in keep}, "div": {k: list(DIMS[k][1])[max(range(len(p)), key=p.__getitem__)] for k, p in (x.get("div_p") or {}).items()}}
                        for x in sc]}, ensure_ascii=False) + "\n")
        out = {}
        for card, d in sorted(st.items()):
            out[card] = {k: round(statistics.mean(v), 3) for k, v in d.items() if v and not k.startswith("div:")}
            for k, v in d.items():
                if k.startswith("div:") and v:
                    c = collections.Counter(v)
                    out[card][k] = {"H": round(-sum(n / len(v) * math.log(n / len(v)) for n in c.values()), 3),
                                    **{x: round(n / len(v), 3) for x, n in c.most_common()}}
            if d.get("critic"):
                c = d["critic"]
                out[card]["critic_bins"] = {"<0.1": round(sum(p < 0.1 for p in c) / len(c), 3), "0.1-0.5": round(sum(0.1 <= p < 0.5 for p in c) / len(c), 3),
                                            "0.5-0.9": round(sum(0.5 <= p < 0.9 for p in c) / len(c), 3), ">=0.9": round(sum(p >= 0.9 for p in c) / len(c), 3)}
        rep[Path(f).name] = out
        print("RESCORE", Path(f).name, json.dumps(out, ensure_ascii=False), flush=True)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
