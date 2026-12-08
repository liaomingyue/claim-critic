"""两版过程 critic 在同一批步骤上的打分（cs_agent.critic eval 的输出）配对比较，按轨迹重抽样（bootstrap）给差值的 95% 区间和单侧 p。

指标（gold = 合并后的类别）：
  err_recall   ERR 步上预测（argmax）= ERR 的比例
  err_auc      P(ERR)：ERR 步 vs OK 步
  ok_false     OK 步上预测 = ERR 的比例（误报）
  bad_auc      P(ERR) + P(AFTER_ERR)：ERR / AFTER_ERR 步 vs OK 步
另按 fine（细类）报 ERR 召回。

  python scripts/analysis/cs_critic_compare.py --scores v2.jsonl v4.jsonl --names v2 v4 [--splits test claude] [--B 2000] [--out x.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import random


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i, s = 0.0, 0, 0.0
    while i < len(allv):   # 平均秩处理并列
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2
        s += r * sum(1 for k in range(i, j) if allv[k][1])
        i = j
    return (s - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(steps: list[dict]) -> dict:
    pe = lambda s: s["probs"].get("ERR", 0.0)
    pred = lambda s: max(s["probs"], key=s["probs"].get)
    err = [s for s in steps if s["gold"] == "ERR"]
    ok = [s for s in steps if s["gold"] == "OK"]
    bad = [s for s in steps if s["gold"] in ("ERR", "AFTER_ERR")]
    return {"err_recall": sum(pred(s) == "ERR" for s in err) / max(1, len(err)),
            "err_auc": auc([pe(s) for s in err], [pe(s) for s in ok]),
            "ok_false": sum(pred(s) == "ERR" for s in ok) / max(1, len(ok)),
            "bad_auc": auc([pe(s) + s["probs"].get("AFTER_ERR", 0.0) for s in bad], [pe(s) + s["probs"].get("AFTER_ERR", 0.0) for s in ok])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs=2, required=True)
    ap.add_argument("--names", nargs=2, default=["a", "b"])
    ap.add_argument("--splits", nargs="*", default=[])
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    per = []
    for p in a.scores:
        d = {}
        for l in open(p, encoding="utf-8"):
            s = json.loads(l)
            if a.splits and s.get("split") not in a.splits:
                continue
            d[(s["policy"], s["episode_id"], s["step"])] = s
        per.append(d)
    keys = sorted(set(per[0]) & set(per[1]))
    assert all(per[0][k]["gold"] == per[1][k]["gold"] for k in keys), "两份打分的 gold 不一致"
    by_ep = collections.defaultdict(list)
    for k in keys:
        by_ep[k[:2]].append(k)
    eps = sorted(by_ep)
    pt = [metrics([d[k] for k in keys]) for d in per]
    rng = random.Random(0)
    diffs = collections.defaultdict(list)
    for _ in range(a.B):
        ks = [k for e in (rng.choice(eps) for _ in eps) for k in by_ep[e]]
        m0, m1 = metrics([per[0][k] for k in ks]), metrics([per[1][k] for k in ks])
        for m in m0:
            diffs[m].append(m1[m] - m0[m])
    rep = {"n_episodes": len(eps), "n_steps": len(keys), "gold": dict(collections.Counter(per[0][k]["gold"] for k in keys)), "metrics": {}}
    for m in pt[0]:
        v = sorted(x for x in diffs[m] if x == x)
        lo, hi = v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]
        better = (lambda x: x < 0) if m == "ok_false" else (lambda x: x > 0)
        p = sum(not better(x) for x in v) / len(v)   # 单侧：改进方向之外的比例
        rep["metrics"][m] = {a.names[0]: round(pt[0][m], 4), a.names[1]: round(pt[1][m], 4), "diff": round(pt[1][m] - pt[0][m], 4),
                             "ci95": [round(lo, 4), round(hi, 4)], "p_one_sided": round(p, 4)}
    fine = collections.defaultdict(lambda: [0, 0, 0])
    for k in keys:
        if per[0][k]["gold"] == "ERR":
            f = per[0][k]["fine"]
            fine[f][0] += 1
            for j in (0, 1):
                fine[f][1 + j] += max(per[j][k]["probs"], key=per[j][k]["probs"].get) == "ERR"
    rep["err_recall_by_fine"] = {f: {"n": n, a.names[0]: round(x / n, 3), a.names[1]: round(y / n, 3)} for f, (n, x, y) in sorted(fine.items())}
    s = json.dumps(rep, ensure_ascii=False, indent=1)
    print(s)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(s)


if __name__ == "__main__":
    main()
