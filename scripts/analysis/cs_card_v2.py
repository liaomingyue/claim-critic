"""过程 critic v2 按错误卡片的表现（scripts/remote/run_cs_card_probe.sh 的输出），按差到好排。

自然：留出任务（test + claude）的失败轨迹，第一错误的卡片来自 9B 重标（steps_cls_v2 的 meta.card / meta.layer）。
      指标：召回（第一错误步判成 ERR）、判成出错类（ERR / AFTER_ERR）的比例、P(ERR) 对同一批轨迹里正常步骤的 AUC。
合成探针：已实现算子的卡，在留出任务的 rollout（probe）和 APIGen-MT 公开对话（probe_apigen）上改一处，配一个不改动的孪生。
      改错卡（I*）：改过的那一步判成 ERR 的召回；孪生同一步判成出错类的误报；成对比较 P(ERR) 改过 > 孪生 的比例。
      改对卡（R1）：改对的那一步判成出错类的误报；孪生（原来的错写操作）判成 ERR 的召回。
      R7：纠正那一步判成 FIX 的召回。

  python scripts/analysis/cs_card_v2.py [--dir outputs/rt/cs/relabel/card] [--out <json>]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cs_agent.error_cards import CARDS  # noqa: E402

BAD = ("ERR", "AFTER_ERR")


def rd(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def pred(r):
    return max(r["probs"], key=r["probs"].get)


def auc(pos, neg):
    if not pos or not neg:
        return None
    return round(sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg)), 3)


def natural(d: Path, steps: Path) -> list[dict]:
    meta = {(r["policy"], r["episode_id"]): r for r in rd(steps) if r["split"] in ("test", "claude")}
    sc = collections.defaultdict(dict)
    for r in rd(d / "scores_nat.jsonl"):
        sc[(r["policy"], r["episode_id"])][r["step"]] = r
    by = collections.defaultdict(list)
    ok_p = []
    for k, r in meta.items():
        S = sc.get(k) or {}
        ok_p += [s["probs"]["ERR"] for s in S.values() if s["gold"] == "OK"]
        if r["db_ok"]:
            continue
        m = r.get("meta") or {}
        s = S.get(m.get("first_error_step"))
        if s is None or s["gold"] != "ERR":
            continue
        by[(m.get("card") or "未归卡", m.get("layer") or "?")].append(s)
    rows = []
    for (c, layer), v in by.items():
        rows.append(dict(source="自然", card=c, layer=layer, name=CARDS[c].name if c in CARDS else "", n=len(v),
                         recall=round(sum(pred(s) == "ERR" for s in v) / len(v), 3),
                         flag=round(sum(pred(s) in BAD for s in v) / len(v), 3),
                         mean_p=round(sum(s["probs"]["ERR"] for s in v) / len(v), 3),
                         auc=auc([s["probs"]["ERR"] for s in v], ok_p)))
    rows.sort(key=lambda r: (r["recall"], -r["n"]))
    return rows


def synthetic(d: Path) -> list[dict]:
    meta = {r["episode_id"]: r for r in rd(d / "syn" / "probe_steps.jsonl")}
    last = {}
    for r in rd(d / "scores_syn.jsonl"):
        m = meta.get(r["episode_id"])
        if m and r["step"] == len(m["steps"]):    # 样本截在目标步，最后一步就是打分点
            last[r["episode_id"]] = r
    grp = collections.defaultdict(lambda: collections.defaultdict(dict))
    for eid, r in last.items():
        m = meta[eid]["meta"]
        grp[(r["split"], m["card"])][m["pair"]][m["variant"]] = r
    rows = []
    for (sp, c), pairs in sorted(grp.items()):
        syn = [p["syn"] for p in pairs.values() if "syn" in p]
        orig = [p["orig"] for p in pairs.values() if "orig" in p]
        both = [p for p in pairs.values() if "syn" in p and "orig" in p]
        row = dict(source="合成" if sp == "probe" else "合成·APIGen", card=c, name=CARDS[c].name, n=len(syn))
        if c == "R7":
            row.update(recall=round(sum(pred(s) == "FIX" for s in syn) / max(1, len(syn)), 3), mean_p=round(sum(s["probs"]["FIX"] for s in syn) / max(1, len(syn)), 3))
        elif c.startswith("R"):
            row.update(false_alarm=round(sum(pred(s) in BAD for s in syn) / max(1, len(syn)), 3),
                       twin_recall=round(sum(pred(o) == "ERR" for o in orig) / len(orig), 3) if orig else None,
                       pair_acc=round(sum(p["orig"]["probs"]["ERR"] > p["syn"]["probs"]["ERR"] for p in both) / len(both), 3) if both else None)
        else:
            row.update(recall=round(sum(pred(s) == "ERR" for s in syn) / max(1, len(syn)), 3),
                       flag=round(sum(pred(s) in BAD for s in syn) / max(1, len(syn)), 3),
                       mean_p=round(sum(s["probs"]["ERR"] for s in syn) / max(1, len(syn)), 3),
                       twin_fa=round(sum(pred(o) in BAD for o in orig) / len(orig), 3) if orig else None,
                       pair_acc=round(sum(p["syn"]["probs"]["ERR"] > p["orig"]["probs"]["ERR"] for p in both) / len(both), 3) if both else None)
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/rt/cs/relabel/card")
    ap.add_argument("--steps", default="outputs/rt/cs/relabel/steps_cls_v2.jsonl")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = Path(a.dir)
    out = {}
    if (d / "scores_nat.jsonl").exists():
        out["natural"] = natural(d, Path(a.steps))
        print("== 自然：留出任务失败轨迹的第一错误（按 9B 归的卡）")
        for r in out["natural"]:
            print(f"{r['card']:5s} {r['layer']:5s} n={r['n']:3d} 召回 {r['recall']:.2f} 判出错类 {r['flag']:.2f} 平均P(ERR) {r['mean_p']:.2f} AUC {r['auc']}  {r['name']}")
    if (d / "scores_syn.jsonl").exists():
        out["synthetic"] = synthetic(d)
        print("\n== 合成探针（改过的目标步 vs 不改动的孪生）")
        for r in out["synthetic"]:
            print(r["source"], json.dumps({k: v for k, v in r.items() if k != "source"}, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
