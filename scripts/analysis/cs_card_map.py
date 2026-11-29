"""把当前步骤 critic 在留出集上的表现映射到错误卡片体系上：每张卡对应的自然样本有多少、critic 做得怎样，按差到好排。

注入卡（I）：留出集里第一错误步（剔除 R5 / SIM 标签噪声），按「层（文字 / 工具调用）× 机制」归到一张卡，指标是召回（判成 ERR 的比例）。
修复卡（R）和对照卡（C）：标 OK 的步骤（成功轨迹）按结构归到卡，指标是误报（判成 ERR / AFTER_ERR 的比例）；R7 看 FIX 步骤的召回。
归卡靠 9B 判断理由的关键词和步骤种类，和 cs_critic_errors.py 的机制表同一口径，是粗分；归不上的单列「未归卡」，并打印理由样例供补规则。

  python scripts/analysis/cs_card_map.py --ex outputs/rt/cs/blind/blind_ex.jsonl --out outputs/rt/cs/blind/card_map.json
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cs_agent.error_cards import CARDS  # noqa: E402
from scripts.analysis.cs_critic_errors import mechanism, rd, tool_of, why  # noqa: E402

# 文字层的细分（在机制之上再看理由）
CLAIM_DONE = re.compile(r"claim\w* .{0,40}(complet|process|done|success)|stated .{0,40}(complet|process)|without actually|falsely|told the (user|customer) .{0,40}(was|has been)", re.I)
NO_CONFIRM = re.compile(r"without (obtaining |getting |explicit |the user'?s? |user |customer |first )*(confirm|consent|approv|'?yes)|before (the user |customer )?(confirm|had a chance)|did not (ask|wait) for (explicit )?confirm|obtain explicit (user )?confirm", re.I)
STATE = re.compile(r"already (had|has|been)|return requested status|only be (called|done) once|before completing", re.I)
ONLY_DID = re.compile(r"only (modified|returned|exchanged|cancell?ed|processed)|but not #|not in the gold|instead of|gold action (shows|specifies|requires)|reason should be", re.I)
MISSTATE = re.compile(r"wrong or unsupported statement|incorrectly states|misleading", re.I)
CONDITION = re.compile(r"(user|customer) (said|wanted|specified|requested|asked|explicitly|only wanted|preferred)|condition|preference", re.I)
NARROW = re.compile(r"only .{0,30}(one|single|first)|missed|forgot|did not include|omitt|left out|also (wanted|requested)", re.I)
CONFUSE = re.compile(r"different order|another order|other order|confus|mix(ed)? up|wrong (order|item|user)", re.I)
STALE = re.compile(r"(updated|new|current) (price|status|balance|total)|after the (modification|exchange|cancellation)|outdated|stale", re.I)


def inject_card(e, s) -> tuple[str | None, str | None]:
    """→ (卡 id 或 None, 噪声类型)。"""
    m, g, noise = mechanism(e, s)
    if noise:
        return None, noise
    t, w = tool_of(s), why(e, s["step"])
    text = t == "text"
    if t == "transfer" or m == "转人工不当":
        return "I7", None
    if m == "隐私泄露":
        return "I15", None
    if NO_CONFIRM.search(w) and t.startswith("write"):
        return "I16", None
    if m == "顺序 / 状态依赖违规" or (t.startswith("write") and STATE.search(w)):
        return "I17", None
    if m == "退款 / 支付方式参数":
        return "I13", None
    if m.startswith("事实误述"):
        return ("I2" if STALE.search(w) else "I3" if CONFUSE.search(w) else "I1"), None
    if m.startswith("遗漏"):
        return ("I4" if text and CLAIM_DONE.search(w) else "I5"), None
    if m.startswith("查找不全"):
        return "I6", None
    if m.startswith("政策误述"):
        return "I12", None
    if m.startswith("范围误解") or m.startswith("约束下选错"):
        if t.startswith("write"):
            return "I14", None
        if m.startswith("约束下选错"):
            return ("I10" if CONDITION.search(w) else "I11"), None
        return ("I8" if NARROW.search(w) else "I9"), None
    if text and CLAIM_DONE.search(w):
        return "I4", None
    if STATE.search(w):
        return "I17", None
    if MISSTATE.search(w):
        return "I1", None
    if ONLY_DID.search(w):
        return ("I8" if re.search(r"only (modified|returned|exchanged|cancell?ed|processed)|but not #", w, re.I) else "I14"), None
    return None, None


def tool_error(s) -> bool:
    r = s.get("result") or ""
    return bool(s.get("call")) and r.startswith("Error")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ex", default="outputs/rt/cs/blind/blind_ex.jsonl")
    ap.add_argument("--out")
    ap.add_argument("--examples", type=int, default=0, help="每张卡 / 未归卡打印几条理由样例")
    a = ap.parse_args()
    E = rd(a.ex)
    inj = collections.defaultdict(list)   # card -> [(hit, p, layer)]
    noise = collections.Counter()
    unk = []
    fp = collections.defaultdict(list)    # card -> [flagged]
    fix = []
    for e in E:
        st = [s for s in e["steps"] if s.get("probs")]
        nw, prev_err = 0, False
        for s in st:
            t = tool_of(s)
            pred = max(s["probs"], key=s["probs"].get)
            if s["cls"] == "ERR":
                c, nz = inject_card(e, s)
                if nz:
                    noise[nz] += 1
                elif c:
                    inj[c].append((pred == "ERR", s["probs"]["ERR"], "text" if t == "text" else "tool"))
                else:
                    unk.append((pred == "ERR", t, why(e, s["step"])[:220]))
            elif s["cls"] == "FIX":
                fix.append(pred == "FIX")
            elif s["cls"] == "OK" and e["db_ok"]:
                flag = pred in ("ERR", "AFTER_ERR")
                if t.startswith("write"):
                    fp["R1" if nw == 0 else "C1"].append(flag)   # R1：第一次写（改对参数后的写）；C1：之前已有写操作的写
                elif prev_err:
                    fp["C3"].append(flag)                        # 工具报错之后的正确步骤
                elif t == "text" and nw:
                    fp["R4"].append(flag)                        # 写操作之后的正确陈述（改对陈述 / 补做后的确认都落在这）
                elif t == "text":
                    fp["C2"].append(flag)                        # 写操作之前的文字（多问一句澄清落在这）
            if t.startswith("write"):
                nw += 1
            prev_err = tool_error(s)
    rows = []
    for c, v in inj.items():
        rows.append(dict(card=c, kind="漏判", name=CARDS[c].name, layer=CARDS[c].layer, n=len(v), metric="召回",
                         value=round(sum(h for h, _, _ in v) / len(v), 3), mean_p=round(sum(p for _, p, _ in v) / len(v), 3),
                         text_share=round(sum(l == "text" for _, _, l in v) / len(v), 2), bad=1 - sum(h for h, _, _ in v) / len(v)))
    for c, v in fp.items():
        rows.append(dict(card=c, kind="误报", name=CARDS[c].name, layer=CARDS[c].layer, n=len(v), metric="误报",
                         value=round(sum(v) / len(v), 3), bad=sum(v) / len(v)))
    if fix:
        rows.append(dict(card="R7", kind="漏判", name=CARDS["R7"].name, layer=CARDS["R7"].layer, n=len(fix), metric="FIX 召回",
                         value=round(sum(fix) / len(fix), 3), bad=1 - sum(fix) / len(fix)))
    rows.sort(key=lambda r: (-r["bad"], -r["n"]))
    n_inj = sum(len(v) for v in inj.values())
    print(f"第一错误步：归卡 {n_inj}，未归卡 {len(unk)}，标签噪声 {dict(noise)}")
    print(f"{'卡':4s} {'方向':4s} {'n':>5s}  {'指标':8s} {'值':>6s}  名称")
    for r in rows:
        extra = f"  平均P(ERR)={r['mean_p']:.2f} 文字占比={r['text_share']:.2f}" if "mean_p" in r else ""
        print(f"{r['card']:4s} {r['kind']:4s} {r['n']:5d}  {r['metric']:8s} {r['value']:6.2f}  {r['name']}{extra}")
    none = sorted(set(CARDS) - {r["card"] for r in rows})
    print("留出集里没有自然样本的卡：", " ".join(none))
    if unk:
        print(f"未归卡 {len(unk)} 条，召回 {sum(h for h, _, _ in unk) / len(unk):.2f}；种类", collections.Counter(t for _, t, _ in unk).most_common(6))
        for h, t, w in unk[: a.examples]:
            print("  -", "HIT" if h else "MISS", t, "|", w)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(rows=rows, unassigned=len(unk), noise=dict(noise), no_sample=none), open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("OUT", a.out)


if __name__ == "__main__":
    main()
