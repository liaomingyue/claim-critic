"""critic 换代时按误报率对齐 P(ERR)：新 critic 的 P(ERR) → 旧 critic 在同一误报率下的 P(ERR)。

在自然留出集（steps_cls_v2 的 test + claude）的 OK 步上，两版 critic 各自的 P(ERR) 取同一组分位点，
新版第 q 分位的值映射到旧版第 q 分位的值（分段线性、单调），两端补 (0, 0) 和 (1, 1)。
映射后任意阈值 τ 在新版上的误报率 = 旧版用 τ 的误报率，所以奖励里按 P(ERR) 定的难度带、明显错扣分起点含义不变。

  python -m cs_agent.critic_calib build --old <旧版 eval 打分> --new <新版 eval 打分> --splits test claude --out calib.json
"""
from __future__ import annotations

import argparse
import bisect
import json


def apply(c: dict, p: float) -> float:
    xs, ys = c["x"], c["y"]
    if p <= xs[0]:
        return ys[0]
    if p >= xs[-1]:
        return ys[-1]
    j = bisect.bisect_right(xs, p)
    x0, x1, y0, y1 = xs[j - 1], xs[j], ys[j - 1], ys[j]
    return y0 if x1 == x0 else y0 + (y1 - y0) * (p - x0) / (x1 - x0)


def _ok_pe(path: str, splits: list[str]) -> list[float]:
    out = []
    for l in open(path, encoding="utf-8"):
        s = json.loads(l)
        if splits and s.get("split") not in splits:
            continue
        if s["gold"] == "OK":
            out.append(s["probs"].get("ERR", 0.0))
    return sorted(out)


def build(old: list[float], new: list[float], n: int = 200) -> dict:
    q = lambda v, t: v[min(len(v) - 1, int(t * len(v)))]
    # 分位点在高端（低误报率，奖励阈值所在的区间）取得更密
    ts = sorted({i / n for i in range(n)} | {1 - 0.5 ** (k / 4) for k in range(1, 50)})
    xs, ys = [0.0], [0.0]
    for t in ts:
        x, y = q(new, t), q(old, t)
        if x > xs[-1] and y >= ys[-1]:
            xs.append(x)
            ys.append(y)
    if xs[-1] < 1.0:
        xs.append(1.0)
        ys.append(max(1.0, ys[-1]))
    return {"x": xs, "y": ys}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--old", required=True)
    b.add_argument("--new", required=True)
    b.add_argument("--splits", nargs="*", default=["test", "claude"])
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    old, new = _ok_pe(a.old, a.splits), _ok_pe(a.new, a.splits)
    c = build(old, new)
    c["n_ok"] = len(old)
    # 记录几个误报率下的阈值，便于核对
    c["check"] = {f"fpr{f}": {"old": old[int((1 - f) * len(old))], "new": new[int((1 - f) * len(new))],
                              "new_mapped": round(apply(c, new[int((1 - f) * len(new))]), 4)} for f in (0.02, 0.05, 0.1, 0.2)}
    json.dump(c, open(a.out, "w", encoding="utf-8"))
    print("CALIB", json.dumps({"n_ok": c["n_ok"], "knots": len(c["x"]), "check": c["check"]}), flush=True)


if __name__ == "__main__":
    main()
