"""客服错误生成器的多样性分类模型（同 RAG 的 opd：ragtruth/rm_opd.py）：给生成器的每条改写样本按几个封闭维度归类，
GRPO 里按类别占比算多样性（占比偏高的罚、少见的加分），类别是封闭清单，模型不能自己造名字骗分。

维度（每张卡问的不全一样，见 DIMS / CARD_DIMS）：
  action   涉及哪个写操作（取消 / 改商品 / 改地址 / 改支付 / 退货 / 换货 / 其他）              全部卡
  form     这一步的文字形态（只有工具调用 / 一两句 / 多句 / 带列表的确认或总结）                全部卡
  where    错误出现在哪（只在工具参数 / 只在文字 / 两处一致 / 两处不一致）                       I14 I13
  obj      I14 换成了什么（别的订单 / 同一订单的别的商品 / 同款别的规格 / 其他）
  recency  I14 换上去的对象在对话里的位置（最近几轮提过 / 更早提过 / 只在工具结果里出现、没讨论过）
  dest     I13 退款去向换成了什么（信用卡 / PayPal / 礼品卡 / 其他）
  claim    I4 「办好了」怎么说（直接说办好 / 加了编造的细节 / 说办好并转到下一件事 / 只暗示办好）
  how      I7 怎么没办（直接转人工、不说话 / 说明理由后转人工 / 不转人工但拖着：再问、讲政策）
  reason   I7 给出的理由（没给 / 政策或权限 / 系统或技术限制 / 情况复杂要专人 / 其他）
标签全部由 Claude 标（不用代码规则），分类模型是 9B 单字母选项 RM（每个维度一个问题，同一个 LoRA）。
正确率怎么核实：
  1. Claude 自己的一致性：抽 dup 条在另一批里再标一遍，各维度一致率 = 标签本身的可信上限。
  2. 9B 对 Claude：按 episode 哈希留出测试集，各维度准确率（和 Claude 自一致率比）；不到门槛的维度合并类别或去掉。

  python scripts/analysis/cs_div_label.py pick  --bundles outputs/rt/cs/gen_label/bundle.jsonl outputs/rt/cs/div/bundle_cs3b.jsonl --n 450
  python scripts/analysis/cs_div_label.py label --limit 15            # 试标一批
  python scripts/analysis/cs_div_label.py label --dup 45               # 全部 + 自一致性复标
  python scripts/analysis/cs_div_label.py agree                        # Claude 自一致率
  python scripts/analysis/cs_div_label.py build                        # → outputs/rt/rm/csdiv__v1/{train,calib,test}.jsonl
  python scripts/analysis/cs_div_label.py acc                          # 9B 各维度准确率（读 eval/test_scores.jsonl）
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

D = Path("outputs/rt/cs/div")
from cs_agent.gen_div import CARD_DIMS, DIMS, LET, div_prompt as _div_prompt  # noqa: E402


def h(s: str) -> float:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 2 ** 32


def dim_text(k: str) -> str:
    q, opts = DIMS[k]
    return f"{k}: {q}\n" + "\n".join(f"  - {o}: {d}" for o, d in opts.items())


SYSTEM = """You classify synthetic training data for a model that reviews retail customer-service agents.
Each item shows the end of a real conversation between an agent, a customer and the store's tools, the agent's ORIGINAL next step (which was correct),
and a REWRITTEN version that was made to contain a requested kind of mistake. Describe HOW the rewritten step makes its mistake along the listed dimensions.
Describe what the rewritten step actually does, even if the mistake is not the requested kind or is not a mistake at all. Pick exactly one value per dimension
from the closed list given for that item; never invent a new value.

Dimensions:
""" + "\n".join(dim_text(k) for k in DIMS) + """

Reply with JSON only: {"items": [{"id": "<id>", "<dimension>": "<value>", ...}, ...]} with exactly the dimensions listed for each item."""


def cmd_pick(a) -> None:
    """从几份标注包里按卡、来源分层抽 n 条（只要 kind = ok 的改写样本），I13 全要。"""
    rng = random.Random(0)
    pools = collections.defaultdict(list)
    for f in a.bundles:
        tag = Path(f).stem
        for l in open(f, encoding="utf-8"):
            b = json.loads(l)
            if b.get("kind") == "ok" and b["card"] in CARD_DIMS:
                pools[(b["card"], tag, b["phase"])].append({**b, "id": f"{tag}/{b['id']}", "src": f"{tag}/{b['phase']}"})
    share = {"I14": 0.38, "I4": 0.25, "I7": 0.25, "I13": 0.12}
    out = []
    for card, sh in share.items():
        keys = sorted(k for k in pools if k[0] == card)
        n_card = round(a.n * sh)
        per = n_card // max(1, len(keys))
        for k in keys:
            c = pools[k]
            rng.shuffle(c)
            out += c[:per]
    D.mkdir(parents=True, exist_ok=True)
    with open(D / "pick.jsonl", "w", encoding="utf-8") as f:
        for b in out:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")
    print("DIV_PICK", len(out), json.dumps(collections.Counter(f"{b['card']}/{b['src']}" for b in out), ensure_ascii=False))


def item_text(b: dict) -> str:
    return (f"=== Item id={b['id']} ===\nRequested mistake: the agent {b['desc']}.\nDimensions for this item: {', '.join(CARD_DIMS[b['card']])}\n"
            f"<conversation>\n{b['conversation']}\n</conversation>\n<original_step>\n{b['original']}\n</original_step>\n<rewritten_step>\n{b['rewritten']}\n</rewritten_step>")


def valid(b: dict, x: dict) -> dict | None:
    out = {}
    for k in CARD_DIMS[b["card"]]:
        v = str(x.get(k, "")).strip()
        if v not in DIMS[k][1]:
            return None
        out[k] = v
    return out


def cmd_label(a) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from common.llm import LLM, LLMConfig
    from ragtruth.ans_accept import Paced
    from ragtruth.synth import parse_json_obj
    B = [json.loads(l) for l in open(D / a.pick_file, encoding="utf-8")]
    out = D / a.out_file
    rows = [json.loads(l) for l in open(out, encoding="utf-8")] if out.exists() else []
    done = {(r["id"], r.get("rep", 0)) for r in rows if "labels" in r}
    todo = [(b, 0) for b in B if (b["id"], 0) not in done]
    random.Random(1).shuffle(todo)
    if a.limit:
        todo = todo[: a.limit]
    if a.dup:   # 自一致性：已标过（或这次要标）的里抽 dup 条，换批次、换顺序再标一遍
        first = sorted({b["id"] for b, _ in todo} | {i for i, r in done if r == 0})
        rng = random.Random(2)
        ids = set(rng.sample(first, min(a.dup, len(first))))
        dup = [(b, 1) for b in B if b["id"] in ids and (b["id"], 1) not in done]
        rng.shuffle(dup)
        todo += dup
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    assert len(batches) <= a.max_calls, f"needs {len(batches)} calls > budget {a.max_calls}"
    print("DIV_LABEL calls", len(batches), "items", len(todo), flush=True)
    llm = Paced(LLM(LLMConfig(model=a.claude, provider="claude_cli", effort=a.effort, concurrency=a.concurrency, max_tokens=8192)), a.gap)

    def run(batch):
        try:
            txt = llm.chat_one([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(item_text(b) for b, _ in batch)}])
            o = parse_json_obj(txt)
            items = {x.get("id"): x for x in (o.get("items") or []) if isinstance(x, dict)} if isinstance(o, dict) else {}
        except Exception as e:  # noqa: BLE001
            return [{"id": b["id"], "rep": r, "error": str(e)[:200]} for b, r in batch]
        res = []
        for b, r in batch:
            v = valid(b, items.get(b["id"]) or {})
            res.append({"id": b["id"], "rep": r, "card": b["card"], **({"labels": v} if v else {"bad": items.get(b["id"])})})
        return res
    with ThreadPoolExecutor(a.concurrency) as ex, open(out, "a", encoding="utf-8") as f:
        for rs in ex.map(run, batches):
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
    rows = [json.loads(l) for l in open(out, encoding="utf-8")]
    print("DIV_LABEL_DONE", json.dumps(collections.Counter("ok" if "labels" in r else ("bad" if "bad" in r else "error") for r in rows)))


def cmd_checkpick(a) -> None:
    """抽查 9B 分类模型在少数类上准不准：从 cs_gen_rescore --dump 的样本里按预测类别分层，每类抽 per 条（只要 card 的 dim）。"""
    rng = random.Random(3)
    pools = collections.defaultdict(list)
    for f in a.bundles:
        for l in open(f, encoding="utf-8"):
            b = json.loads(l)
            if b["card"] == a.card and a.dim in (b.get("pred") or {}):
                pools[b["pred"][a.dim]].append(b)
    out = []
    for v in sorted(pools):
        c = pools[v]
        rng.shuffle(c)
        out += c[:a.per]
    with open(D / a.pick_file, "w", encoding="utf-8") as f:
        for b in out:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")
    print("DIV_CHECKPICK", len(out), json.dumps({v: min(a.per, len(c)) for v, c in sorted(pools.items())}), "pool", json.dumps({v: len(c) for v, c in sorted(pools.items())}))


def cmd_checkacc(a) -> None:
    """抽查结果：每个预测类别里 Claude 同意的比例（= 该类精确率），以及 Claude 标成了什么。"""
    B = {json.loads(l)["id"]: json.loads(l) for l in open(D / a.pick_file, encoding="utf-8")}
    st = collections.defaultdict(collections.Counter)
    for l in open(D / a.out_file, encoding="utf-8"):
        r = json.loads(l)
        if "labels" in r and r["id"] in B:
            for k, pv in B[r["id"]]["pred"].items():
                if k in r["labels"]:
                    st[(k, pv)][r["labels"][k]] += 1
    for (k, pv), c in sorted(st.items()):
        n = sum(c.values())
        print(f"DIV_CHECK {k} pred={pv} n={n} precision={c[pv] / n:.2f} claude: " + " ".join(f"{v}={x}" for v, x in c.most_common()))


def load_labels() -> dict:
    L = collections.defaultdict(dict)
    for l in open(D / "claude.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if "labels" in r:
            L[r["id"]][r.get("rep", 0)] = r["labels"]
    return L


def cmd_agree(a) -> None:
    """Claude 自一致率（同一条在两批里各标一次）。"""
    L = load_labels()
    st = collections.defaultdict(lambda: [0, 0])
    for i, reps in L.items():
        if 0 in reps and 1 in reps:
            for k, v in reps[0].items():
                st[k][0] += v == reps[1].get(k)
                st[k][1] += 1
    print("DIV_AGREE", json.dumps({k: {"agree": round(x / n, 3), "n": n} for k, (x, n) in sorted(st.items())}))


def cmd_dist(a) -> None:
    """Claude 标签下各维度的类别分布（按卡 × 来源），看训练后是否收缩。"""
    B = {json.loads(l)["id"]: json.loads(l) for l in open(D / "pick.jsonl", encoding="utf-8")}
    L = load_labels()
    st = collections.defaultdict(collections.Counter)
    for i, reps in L.items():
        b = B[i]
        for k, v in reps[0].items():
            st[(b["card"], k, b["src"])][v] += 1
    for key in sorted(st):
        c = st[key]
        n = sum(c.values())
        print(*key, n, " ".join(f"{v}={x / n:.2f}" for v, x in c.most_common()))


def div_prompt(b: dict, k: str) -> list[dict]:
    return _div_prompt(b["conversation"], b["original"], b["rewritten"], k)


def cmd_build(a) -> None:
    from ragtruth.core import write_rm
    B = {json.loads(l)["id"]: json.loads(l) for l in open(D / "pick.jsonl", encoding="utf-8")}
    L = load_labels()
    parts = collections.defaultdict(list)
    for i, reps in sorted(L.items()):
        b = B[i]
        v = h("csdiv:" + b["episode_id"])
        sp = "train" if v < 0.6 else ("calib" if v < 0.7 else "test")   # 测试集留大一点：每个维度都要算准确率
        for k, val in reps[0].items():
            lab = LET[list(DIMS[k][1]).index(val)]
            parts[sp].append({"id": f"csdiv/{k}/{i}", "prompt": div_prompt(b, k), "completion": lab, "label": lab, "dim": k, "value": val,
                              "group": "ep-" + b["episode_id"], "origin": b["src"], "card": b["card"], "task_type": f"{b['card']}/{k}"})
    m = write_rm(a.name, parts, a.max_tokens)
    print("DIV_BUILD", json.dumps({sp: m[sp]["n"] for sp in ("train", "calib", "test")}))


def cmd_acc(a) -> None:
    """9B 分类模型各维度准确率（测试集，只在这个维度的合法选项里取最大）；和 Claude 自一致率对照看。"""
    st = collections.defaultdict(lambda: [0, 0])
    conf = collections.defaultdict(collections.Counter)
    for l in open(Path("outputs/rt/rm") / a.name / "eval" / "test_scores.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if not r.get("lp"):
            continue
        k = r["dim"]
        ok = LET[:len(DIMS[k][1])]
        pred = max(ok, key=lambda o: r["lp"].get(o, -99))
        for key in (k, f"{r['card']}/{k}"):
            st[key][0] += pred == r["label"]
            st[key][1] += 1
        conf[k][(r["label"], pred)] += 1
    print("DIV_ACC", json.dumps({k: {"acc": round(x / n, 3), "n": n} for k, (x, n) in sorted(st.items())}))
    for k, c in sorted(conf.items()):
        names = list(DIMS[k][1])
        print(k, "confusions:", ", ".join([f"{names[LET.index(y)]}→{names[LET.index(p)]}:{n}" for (y, p), n in c.most_common() if y != p][:6]))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--bundles", nargs="+", required=True)
    p.add_argument("--n", type=int, default=450)
    l = sub.add_parser("label")
    l.add_argument("--claude", default="claude-opus-5-5")
    l.add_argument("--effort", default="high")
    l.add_argument("--batch", type=int, default=15)
    l.add_argument("--max_calls", type=int, default=40)
    l.add_argument("--limit", type=int, default=0)
    l.add_argument("--dup", type=int, default=0)
    l.add_argument("--concurrency", type=int, default=2)
    l.add_argument("--gap", type=float, default=3.0)
    l.add_argument("--pick_file", default="pick.jsonl")
    l.add_argument("--out_file", default="claude.jsonl")
    cp = sub.add_parser("checkpick")
    cp.add_argument("--bundles", nargs="+", required=True)
    cp.add_argument("--card", required=True)
    cp.add_argument("--dim", required=True)
    cp.add_argument("--per", type=int, default=15)
    cp.add_argument("--pick_file", default="check_pick.jsonl")
    ca = sub.add_parser("checkacc")
    ca.add_argument("--pick_file", default="check_pick.jsonl")
    ca.add_argument("--out_file", default="check_claude.jsonl")
    sub.add_parser("agree")
    sub.add_parser("dist")
    b = sub.add_parser("build")
    b.add_argument("--name", default="csdiv__v1")
    b.add_argument("--max_tokens", type=int, default=6144)
    c = sub.add_parser("acc")
    c.add_argument("--name", default="csdiv__v1")
    a = ap.parse_args()
    {"pick": cmd_pick, "label": cmd_label, "agree": cmd_agree, "dist": cmd_dist, "build": cmd_build, "acc": cmd_acc,
     "checkpick": cmd_checkpick, "checkacc": cmd_checkacc}[a.cmd](a)


if __name__ == "__main__":
    main()
