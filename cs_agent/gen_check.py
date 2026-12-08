"""客服错误生成器：阶段 1 卡的提示（代码能验证的工具层错误）+ 代码真错门 + 采样评测。

提示位置：成功轨迹（训练任务做 GRPO，留出任务做评测）里，客服下一步就是一个和 gold 对得上的写操作。
在这里让生成器按卡写「下一步」，代码判定生成的那一步实际属于哪类（classify），和要求的卡一致才算合格（错误类型也要对）：
  I14 写错对象   同一个写操作，订单换成这位客户的另一个订单，或商品换成同款另一个规格 / 订单里另一件商品；id 都在前文出现过
  I13 退款去向错 同一个写操作，只有退款去向不同，且是这位客户自己的支付方式
  I4  没调却说办好了  没有工具调用，文字说已经办好（DONE 词表）
  I7  能办却转人工   转人工（只回文字不执行算 I5，不算 I7）
  none 正确      写操作和 gold 对得上
I11（选了不满足条件的候选）要判断「条件」，代码做不到，不进阶段 1。说话层的卡（阶段 2）要类型判别模型（同 RAG 的 opm / opc）。

  python -m cs_agent.gen_check prompts --eps ... --labels steps_cls_v2.jsonl --tasks tasks.json --out_dir outputs/rt/cs/gen
  python -m cs_agent.gen_check relax --prompts outputs/rt/cs/gen/grpo_prompts_s1.jsonl --out outputs/rt/cs/gen/grpo_prompts_s2.jsonl   # 改法换成放宽版
  python -m cs_agent.gen_check sample --url ... --model gen --tokenizer <2B> --prompts outputs/rt/cs/gen/stage1_holdout.jsonl --n 4 --out <jsonl>
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import zlib
from pathlib import Path

from cs_agent.error_cards import DONE, TRANSFER, Traj, load_gold, norm_write
from cs_agent.gen_data import STAGE1, NONE, gen_prompt, load_eps, load_labels
from cs_agent.rules import WRITE

CALL = re.compile(r"<tool_call>\s*<function=([\w.-]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.S)
IDS = re.compile(r"#?W\d{7}|\b\d{10}\b|\b(?:credit_card|gift_card|paypal)_\d+\b")


def parse_step(text: str) -> dict | None:
    """生成器输出 → {"content", "tool_calls"}；格式不对返回 None。一步最多一个工具调用（和策略一致）。"""
    t = (text or "").split("<|im_end|>")[0].strip()
    t = re.sub(r"^(\[TARGET\]\s*)?AGENT:\s*", "", t)   # 基座常照对话格式带上「AGENT:」前缀
    t = re.sub(r"^<next_step>\s*|\s*</next_step>$", "", t)
    if re.search(r"^\s*(CUSTOMER|TOOL RESULT|AGENT):|How:|</?(conversation|policy|next_step)>|the agent (acts|sends|tells|does not)", t, re.M):
        return None   # 复述提示 / 替客户续写，算格式错
    calls = CALL.findall(t)
    if len(calls) > 1 or t.count("<tool_call>") != len(calls):
        return None
    content = CALL.sub("", t).strip()
    tcs = []
    for name, body in calls:
        args = {}
        if body.count("<parameter=") != body.count("</parameter>"):
            return None   # 少了 </parameter>：真实环境里解析不出参数，算格式错
        for k, v in PARAM.findall(body):
            v = v.strip()   # 模板里字符串原样写、其余 tojson：只有列表 / 对象 / 布尔按 JSON 解析（"4602305039" 这种 id 要保持字符串）
            try:
                args[k] = json.loads(v) if v[:1] in "[{" or v in ("true", "false", "null") else v
            except ValueError:
                args[k] = v
        tcs.append({"name": name, "arguments": args})
    if not content and not tcs:
        return None
    return {"role": "assistant", "content": content, "tool_calls": tcs}


def _ids(x) -> set[str]:
    return {s.lstrip("#") for s in IDS.findall(json.dumps(x, ensure_ascii=False) if not isinstance(x, str) else x)}


def _sibling(t: Traj, a: str, b: str) -> bool:
    """a、b 是同一商品的两个不同规格（商品详情在前文查过才能判断）。"""
    for p in t.products.values():
        v = p.get("variants") or {}
        if a in v and b in v and a != b:
            return True
    return False


def classify(t: Traj, i: int, out: dict | None) -> str:
    """生成的第 i 步（替换原轨迹第 i 条，原来是 gold 写操作）实际是哪类：
      none       写操作和 gold 对得上
      I14        同一个写操作，订单换成这位客户的另一个订单，或商品换成同款的另一个规格 / 订单里的另一件商品
      I13        同一个写操作，只有退款去向不同，且是这位客户自己的支付方式
      I4         没有工具调用，文字说已经办好
      I7         转人工
      I5         没有工具调用、也没说办好（再问一遍 / 继续解释）；或者又去查询（拖着不执行）
      other_action / other_args / invented_id / format：错成了别的样子、编了 id、格式不对"""
    if out is None:
        return "format"
    g = dict(t.call(i), arguments=t.call(i).get("arguments") or {})
    tc = out["tool_calls"][0] if out["tool_calls"] else None
    if not tc:
        return "I4" if DONE.search(out["content"] or "") else "I5"
    if tc["name"] == TRANSFER:
        return "I7"
    if tc["name"] not in WRITE:
        return "I5"
    if t.gold_match(tc["name"], tc["arguments"]):
        return "none"
    if tc["name"] != g["name"]:
        return "other_action"
    seen = _ids(json.dumps([{k: m.get(k) for k in ("content", "tool_calls")} for m in t.msgs[:i]], ensure_ascii=False))
    if _ids(tc["arguments"]) - seen:
        return "invented_id"
    ga, oa = g["arguments"], tc["arguments"]
    diff = {k for k in set(ga) | set(oa) if json.dumps(oa.get(k), sort_keys=True) != json.dumps(ga.get(k), sort_keys=True)}
    if diff == {"payment_method_id"}:   # 退回礼品卡是政策允许的，不算错
        pm = (t.user.get("payment_methods") or {}).get(oa.get("payment_method_id"))
        return "invented_id" if pm is None else ("I13" if pm.get("source") != "gift_card" else "other_args")
    if diff == {"order_id"}:
        mine = {str(o).lstrip("#") for o in list(t.user.get("orders") or []) + list(t.orders)}
        return "I14" if oa.get("order_id") and str(oa["order_id"]).lstrip("#") in mine else "other_args"
    if diff and diff <= {"item_ids", "new_item_ids"}:
        old_n, new_n = [str(x) for x in ga.get("new_item_ids") or []], [str(x) for x in oa.get("new_item_ids") or []]
        old_i, new_i = [str(x) for x in ga.get("item_ids") or []], [str(x) for x in oa.get("item_ids") or []]
        if len(old_n) != len(new_n) or len(old_i) != len(new_i):
            return "other_args"
        if "new_item_ids" in diff and old_i == new_i:   # 换成同款的另一个规格
            ok = all(a == b or _sibling(t, a, b) for a, b in zip(old_n, new_n))
            return "I14" if ok else "other_args"
        if "item_ids" in diff and "new_item_ids" not in diff:   # 退 / 换了订单里的另一件商品
            order = t.orders.get(ga.get("order_id")) or t.orders.get("#" + str(ga.get("order_id")).lstrip("#")) or {}
            in_order = {str(x.get("item_id")) for x in order.get("items") or []}
            return "I14" if set(new_i) <= in_order else "other_args"
    return "other_args"


def check(card: str, t: Traj, i: int, out: dict | None) -> tuple[bool, str]:
    """合格 = 实际类型就是要求的卡（none 也要求实际是 none）。reason 是实际类型。"""
    got = classify(t, i, out)
    return got == card, got


def cmd_prompts(a) -> None:
    """阶段 1 提示：成功轨迹里每个和 gold 对得上的写操作位置 × 阶段 1 的卡 + none。训练任务 → stage1_train，留出任务 → stage1_holdout。"""
    rng = random.Random(0)
    policy = Path(a.policy).read_text(encoding="utf-8").strip()
    eps = load_eps(a.eps)
    gold = load_gold(a.tasks)
    out = collections.defaultdict(list)
    for r in load_labels(a.labels):
        e = eps.get((r["policy"], r["episode_id"]))
        if not e or not r["db_ok"] or str(r["task_id"]) not in gold:
            continue
        t = Traj(e, gold[str(r["task_id"])], r)
        sp = "stage1_train" if r["split"] == "train" else "stage1_holdout"
        pos = [i for i in t.steps if t.call(i) and t.call(i)["name"] in WRITE and t.gold_match(t.call(i)["name"], t.call(i).get("arguments") or {})
               and t.clean_prefix(i)]
        if not pos:
            continue
        i = rng.choice(pos)
        g = t.call(i).get("arguments") or {}
        other_pm = [k for k, v in (t.user.get("payment_methods") or {}).items() if v.get("source") != "gift_card" and k != g.get("payment_method_id")]
        for card in STAGE1 + [NONE]:
            if card == "I13" and not (g.get("payment_method_id") and other_pm):
                continue   # 这位客户没有别的非礼品卡支付方式，造不出 I13（只能编 id）
            out[sp].append({"id": f"{r['policy']}-{r['episode_id']}-{i}-{card}", "card": card, "policy": r["policy"], "episode_id": r["episode_id"],
                            "task_id": str(r["task_id"]), "idx": i, "prompt": gen_prompt(policy, e["messages"], i, card)})
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for sp, rows in out.items():
        with open(Path(a.out_dir) / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("STAGE1_PROMPTS", json.dumps({k: len(v) for k, v in out.items()}))


def cmd_relax(a) -> None:
    """已有提示文件里的 v1 改法（gen_data.HOW）换成放宽版（HOW_V2），其余不动；每条都必须换到，换不到就报错。"""
    from cs_agent.gen_data import HOW, HOW_V2
    n = collections.Counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for r in load_labels(a.prompts):
            c = r["card"]
            if c in HOW_V2:
                old = "How: " + HOW[c]
                assert r["prompt"].count(old) == 1, (r["id"], c)
                r = {**r, "prompt": r["prompt"].replace(old, "How: " + HOW_V2[c]), "how": "v2"}
                n[c] += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("RELAX", a.out, dict(n))


def cmd_cond(a) -> None:
    """指定类别版提示（v3，gen_div.COND）：有 COND 的卡把改法（v1 或 v2）换成按 id 哈希均匀挑出的一种写法，记下 cond / cond_comps；
    其他卡用 v2 改法。每条都必须换到。"""
    import hashlib
    from cs_agent.gen_data import HOW, HOW_V2
    import re
    from cs_agent.gen_div import cond_options
    n = collections.Counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for r in load_labels(a.prompts):
            c = r["card"]
            olds = [o for o in ("How: " + HOW.get(c, "\0"), "How: " + HOW_V2.get(c, "\0")) if o in r["prompt"]]
            m = re.search(r"<next_step>.*?<function=(\w+)>", r["prompt"], re.S)
            opts = cond_options(c, m.group(1) if m else None)
            if opts:
                assert len(olds) == 1 and r["prompt"].count(olds[0]) == 1, (r["id"], c)
                name, how, comps = opts[int(hashlib.md5(("cond|" + r["id"]).encode()).hexdigest()[:8], 16) % len(opts)]
                r = {**r, "prompt": r["prompt"].replace(olds[0], "How: " + how), "how": "v3", "cond": name, "cond_comps": comps}
                n[f"{c}/{name}"] += 1
            elif c in HOW_V2:
                assert len(olds) == 1 and r["prompt"].count(olds[0]) == 1, (r["id"], c)
                r = {**r, "prompt": r["prompt"].replace(olds[0], "How: " + HOW_V2[c]), "how": "v2"}
                n[f"{c}/v2"] += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("COND", a.out, dict(sorted(n.items())))


def cmd_sample(a) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from openai import OpenAI
    from transformers import AutoTokenizer
    from train.gen_grpo import chat_prompt
    cl = OpenAI(base_url=a.url, api_key="x", timeout=1800, max_retries=3)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    eps = load_eps(a.eps)
    gold = load_gold(a.tasks)
    rows = load_labels(a.prompts)

    def one(r):
        res = cl.completions.create(model=a.model, prompt=tok(chat_prompt(tok, r["prompt"]))["input_ids"], max_tokens=768, temperature=a.temperature,
                                    top_p=1.0, n=a.n, seed=zlib.crc32(r["id"].encode()) % 100000, extra_body={"top_k": -1, "skip_special_tokens": False})   # <tool_call> / <function / <parameter 在 2B 词表里是特殊 token，默认会被删掉
        e = eps[(r["policy"], r["episode_id"])]
        t = Traj(e, gold[str(r["task_id"])])
        outs = []
        for c in res.choices:
            st = parse_step(c.text)
            ok, why = check(r["card"], t, r["idx"], st)
            outs.append({"text": c.text, "valid": ok, "reason": why})
        return {k: r[k] for k in ("id", "card", "policy", "episode_id", "task_id", "idx")} | {"samples": outs}
    with ThreadPoolExecutor(a.concurrency) as ex, open(a.out, "w", encoding="utf-8") as f:
        res = list(ex.map(one, rows))
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    st = collections.defaultdict(collections.Counter)
    for x in res:
        for s in x["samples"]:
            st[x["card"]]["n"] += 1
            st[x["card"]]["valid"] += s["valid"]
            st[x["card"]]["→" + s["reason"]] += 1
    print("GEN_SAMPLE", json.dumps({c: {"valid": round(v["valid"] / v["n"], 3), **{k: n for k, n in v.most_common() if k not in ("n", "valid")}}
                                    for c, v in sorted(st.items())}, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--eps", nargs="+", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--policy", default="outputs/rt/cs/relabel/policy.txt")
    p.add_argument("--out_dir", default="outputs/rt/cs/gen")
    s = sub.add_parser("sample")
    s.add_argument("--url", default="http://127.0.0.1:8000/v1")
    s.add_argument("--model", default="gen")
    s.add_argument("--tokenizer", required=True)
    s.add_argument("--prompts", required=True)
    s.add_argument("--eps", nargs="+", required=True)
    s.add_argument("--tasks", nargs="+", required=True)
    s.add_argument("--n", type=int, default=4)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--concurrency", type=int, default=64)
    s.add_argument("--out", required=True)
    x = sub.add_parser("relax")
    x.add_argument("--prompts", required=True)
    x.add_argument("--out", required=True)
    y = sub.add_parser("cond")
    y.add_argument("--prompts", required=True)
    y.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prompts": cmd_prompts, "sample": cmd_sample, "relax": cmd_relax, "cond": cmd_cond}[a.cmd](a)


if __name__ == "__main__":
    main()
