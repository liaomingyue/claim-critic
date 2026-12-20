"""分层抽样的 Claude 盲标结果：按层权重加权回总体。
① RAG 验收：两组回答（配对）含任意错 / 含明显错 / 错句比例，差值的 90% 区间（层内按配对重抽）；
② critic 评测：几个 critic 在这些句子上的加权 AUC、召回（P ≥ 0.5）、正确句误报率，及和第一个 critic 的差（同样层内重抽）。
  python -m scripts.analysis.strat_eval --dir outputs/rt/core/claude_check_cof9 --arm s200=<目录>:<前缀> --arm s100=<目录>:<前缀> --critic rm1__core_9b ..."""
import argparse, collections, json, random
from pathlib import Path
from common.schema import read_jsonl


def wauc(pos, neg):   # [(p, w)]
    if not pos or not neg: return float("nan")
    neg = sorted(neg); xs = [p for p, _ in neg]; import bisect
    cw = [0.0]
    for _, w in neg: cw.append(cw[-1] + w)
    tot = cw[-1]; s = 0.0
    for p, w in pos:
        lo = bisect.bisect_left(xs, p); hi = bisect.bisect_right(xs, p)
        s += w * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))
    return s / (tot * sum(w for _, w in pos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--critic", nargs="+", default=[]); ap.add_argument("--n_boot", type=int, default=1000); ap.add_argument("--crit_on", nargs="*", default=None, help="critic 评测只用这些组的回答（训练奖励里用过某个 critic 的策略，剩下的错天然偏向它的盲区）")
    a = ap.parse_args(); D = Path(a.dir)
    info = json.load(open(D / "strat_info.json")); W = {k: v["weight"] for k, v in info["strata"].items()}; ST = info["stratum"]
    names = [s.split("=", 1)[0] for s in a.arm]
    ans, crit = {}, {}
    for spec in a.arm:
        n, rest = spec.split("=", 1); d, pre = rest.rsplit(":", 1)
        for s in "abc":
            f = Path(d) / f"{pre}_{s}.jsonl"
            if not f.exists(): continue
            for r in read_jsonl(f): ans[(n, s + r["id"].split("-", 1)[1])] = r
            for c in a.critic:
                for x in json.load(open(Path(d) / f"{pre}_{s}_critic_{c}.json")): crit[(n, c, x["id"])] = x["p"]
    sent = collections.defaultdict(list)   # (组, 配对键) -> [句子标签]
    for n in names:
        for x in read_jsonl(D / f"final_{n}.jsonl"):
            k = x["resp_id"].split("-", 1)[1]
            sent[(n, k)].append(x)
    keys = sorted(k for k in ST if all((n, k) in sent for n in names))
    print("pairs", len(keys), {s: sum(ST[k] == s for k in keys) for s in W})
    def ans_m(n, k):
        xs = sent[(n, k)]; e = [x["is_error"] for x in xs]
        return {"any_err": float(any(e)), "any_clear": float(any(x["is_error"] and x["severity"] == "clear" for x in xs)), "err_rate": sum(e) / len(e)}
    M = {(n, k): ans_m(n, k) for n in names for k in keys}
    by_st = collections.defaultdict(list)
    for k in keys: by_st[ST[k]].append(k)
    def rag(ks):
        out = {}
        for n in names:
            out[n] = {m: sum(W[ST[k]] * M[(n, k)][m] for k in ks) / sum(W[ST[k]] for k in ks) for m in ("any_err", "any_clear", "err_rate")}
        return out
    def crit_stats(ks):
        rows = []
        for n in (a.crit_on or names):
            for k in ks:
                a0 = ans[(n, k)]
                for x in sent[(n, k)]:
                    sid = f"{a0['id']}-S{x['idx']}"
                    if all((n, c, sid) in crit for c in a.critic):
                        rows.append((x, W[ST[k]], {c: crit[(n, c, sid)] for c in a.critic}))
        out = {}
        groups = {"all": lambda x: x["is_error"], "clear": lambda x: x["is_error"] and x["severity"] == "clear", "subtle": lambda x: x["is_error"] and x["severity"] != "clear",
                  "scope": lambda x: x["is_error"] and x["mechanism"] == "certainty_or_scope_shift"}
        neg = [(r[1], r[2]) for r in rows if not r[0]["is_error"]]
        for g, f in groups.items():
            pos = [(r[1], r[2]) for r in rows if f(r[0])]
            out[g] = {"n": len(pos), **{c: {"auc": wauc([(p[c], w) for w, p in pos], [(p[c], w) for w, p in neg]),
                                             "rec": sum(w for w, p in pos if p[c] >= .5) / max(1e-9, sum(w for w, p in pos))} for c in a.critic}}
        out["fp"] = {c: sum(w for w, p in neg if p[c] >= .5) / sum(w for w, p in neg) for c in a.critic}
        out["mech"] = dict(collections.Counter(r[0]["mechanism"] for r in rows if r[0]["is_error"]).most_common())
        return out
    pt_r, pt_c = rag(keys), crit_stats(keys) if a.critic else None
    rng = random.Random(0); bs_r = collections.defaultdict(list); bs_c = collections.defaultdict(list)
    for _ in range(a.n_boot):
        ks = [k for s, v in by_st.items() for k in rng.choices(v, k=len(v))]
        r = rag(ks)
        for m in ("any_err", "any_clear", "err_rate"): bs_r[m].append(r[names[1]][m] - r[names[0]][m])
        if a.critic:
            c = crit_stats(ks); base = a.critic[0]
            for g in ("all", "clear", "subtle", "scope"):
                for cc in a.critic[1:]: bs_c[(g, cc)].append(c[g][cc]["auc"] - c[g][base]["auc"])
            for cc in a.critic[1:]: bs_c[("fp", cc)].append(c["fp"][cc] - c["fp"][base])
    ci = lambda v: (sorted(x for x in v if x == x)[int(.05 * len(v))], sorted(x for x in v if x == x)[int(.95 * len(v)) - 1])
    print("== RAG（加权）")
    for m in ("any_err", "any_clear", "err_rate"):
        d = pt_r[names[1]][m] - pt_r[names[0]][m]; lo, hi = ci(bs_r[m])
        print("%-9s %s %.4f  %s %.4f  diff %+.4f [%+.4f, %+.4f]" % (m, names[0], pt_r[names[0]][m], names[1], pt_r[names[1]][m], d, lo, hi))
    if a.critic:
        print("== critic（加权；差值相对 %s）" % a.critic[0])
        for g in ("all", "clear", "subtle", "scope"):
            line = "%-7s n=%3d " % (g, pt_c[g]["n"]) + " | ".join("%s AUC %.3f rec %.2f" % (c, pt_c[g][c]["auc"], pt_c[g][c]["rec"]) for c in a.critic)
            for cc in a.critic[1:]:
                lo, hi = ci(bs_c[(g, cc)]); line += " | d(%s) %+.3f [%+.3f,%+.3f]" % (cc[-14:], pt_c[g][cc]["auc"] - pt_c[g][a.critic[0]]["auc"], lo, hi)
            print(line)
        print("fp     " + " | ".join("%s %.3f" % (c, pt_c["fp"][c]) for c in a.critic) + "".join(" | d(%s) [%+.3f,%+.3f]" % (cc[-14:], *ci(bs_c[("fp", cc)])) for cc in a.critic[1:]))
        print("mech", pt_c["mech"])


if __name__ == "__main__":
    main()
