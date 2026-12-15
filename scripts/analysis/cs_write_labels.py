"""写操作的自动标签：策略提出的每个写操作和 τ² 任务的标准答案动作比对（名字 + 参数完全一致 = right，列表参数按排序比较），
工具报错的记 tool_error。不用 Claude、不用 9B，只用于训练集任务（测试集只做评估）。
  python scripts/analysis/cs_write_labels.py --eps outputs/rt/cs/sample_r0/base9_train.jsonl outputs/rt/cs/sample_r0/sftB_train.jsonl \
      --split train --out outputs/rt/cs/write_labels/train.jsonl [--sample 30]
输出每行一个写操作：episode_id / policy / task_id / turn（rollout turns 里的下标）/ msg_idx（对齐步骤 critic 的 idx）/ call / label / db_ok。
label = right / wrong / tool_error / sim / unseen。sim：和标准答案不一致的那些参数值（字符串）全都在这一步之前的对话里由客户第一个说出（不是 agent / 工具结果先提到），
认定是用户模拟器编的（比如编造的地址），agent 只是照办，不算 agent 的错。
unseen（可见性规则）：标准答案里有、但到这一步客户还没提过的商品（按工具结果里 item_id 对应的商品名，看客户之前的话里有没有这个名字），
从标准答案的 item_ids（及配对的 new_item_ids）里去掉后，调用和剩下的标准答案完全一致 → 这一步按当时能看到的信息并没有做错，不算对也不算错。
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from cs_agent.rollout import load_tasks
from cs_agent.rules import WRITE


def norm(v):
    if isinstance(v, list):
        return sorted(json.dumps(norm(x), sort_keys=True) for x in v)
    if isinstance(v, dict):
        return {k: norm(x) for k, x in sorted(v.items())}
    return v


def gold_writes(t) -> list:
    return [(x.name, json.loads(json.dumps(x.arguments))) for x in (t.evaluation_criteria.actions or []) if x.name in WRITE]


def leaves(v) -> list:
    if isinstance(v, dict):
        return [x for k in sorted(v) for x in leaves(v[k])]
    if isinstance(v, list):
        return [x for e in v for x in leaves(e)]
    return [v]


def diff_values(args: dict, gold_args: dict) -> list:
    """call 里和 gold 不一致的参数值（叶子）：键不同或值不同的参数，取 call 那边 gold 里没有的叶子。"""
    out = []
    for k in sorted(args):
        if k in gold_args and norm(args[k]) == norm(gold_args[k]):
            continue
        g = {json.dumps(x) for x in leaves(gold_args.get(k))} if k in gold_args else set()
        out += [x for x in leaves(args[k]) if json.dumps(x) not in g]
    return out


def first_by_user(ep: dict, msg_idx: int, v: str) -> bool:
    """v 在这一步之前的对话里第一次出现是客户说的（不是 agent 或工具结果先提到、客户跟着复述的）。"""
    v = v.lower().lstrip("#")
    for m in (ep.get("messages") or [])[:msg_idx]:
        t = str(m.get("content") or "") + (json.dumps(m.get("tool_calls")) if m.get("tool_calls") else "")
        if v in t.lower():
            return m.get("role") == "user"
    return False


def sim_induced(call: dict, gold: list, ep: dict, msg_idx: int) -> bool:
    same = [ga for n, ga in gold if n == call["name"]]
    if not same:
        return False
    args = call.get("arguments") or {}
    ga = max(same, key=lambda g: sum(k in g and norm(args[k]) == norm(g[k]) for k in args))
    d = diff_values(args, ga)
    return bool(d) and all(isinstance(x, str) and len(x) >= 2 and first_by_user(ep, msg_idx, x) for x in d)


GENERIC = {"smart", "wireless", "electric", "portable", "digital", "set"}


def item_names(ep: dict, msg_idx: int) -> dict:
    """这一步之前工具结果里出现过的 item_id → 商品名。"""
    out = {}

    def walk(x):
        if isinstance(x, dict):
            if "item_id" in x and "name" in x:
                out[str(x["item_id"])] = str(x["name"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for m in (ep.get("messages") or [])[:msg_idx]:
        if m.get("role") == "tool":
            try:
                walk(json.loads(m.get("content") or ""))
            except (ValueError, TypeError):
                pass
    return out


def user_mentioned(name: str, user_text: str) -> bool:
    """商品名整体或其中任一实义词（≥4 个字母、不是通用修饰词）出现在客户的话里。查不到名字的算提过（保守，仍记 wrong）。"""
    n = name.lower()
    if n in user_text:
        return True
    words = {w for w in n.replace("-", " ").split() if len(w) >= 4 and w not in GENERIC}
    return any(w in user_text for w in words)


def unseen(call: dict, gold: list, ep: dict, msg_idx: int) -> bool:
    same = [ga for n, ga in gold if n == call["name"]]
    args = call.get("arguments") or {}
    if not same or "item_ids" not in args:
        return False
    names = item_names(ep, msg_idx)
    ut = " ".join(str(m.get("content") or "") for m in (ep.get("messages") or [])[:msg_idx] if m.get("role") == "user").lower()
    for ga in same:
        ids = list(ga.get("item_ids") or [])
        keep = [k for k, i in enumerate(ids) if str(i) not in names or user_mentioned(names[str(i)], ut)]
        if len(keep) == len(ids):
            continue
        vis = dict(ga, item_ids=[ids[k] for k in keep])
        if isinstance(ga.get("new_item_ids"), list) and len(ga["new_item_ids"]) == len(ids):
            vis["new_item_ids"] = [ga["new_item_ids"][k] for k in keep]
        if vis["item_ids"] and norm(args) == norm(vis):
            return True
    return False


def label_episode(ep: dict, gold: list) -> list[tuple]:
    """[(turn 下标, msg_idx, call, label)]；gold = [(名字, norm(参数))]，参数是原始（未 norm）字典也行，比较前会 norm。"""
    gn = [(n, norm(x)) for n, x in gold]
    out = []
    for i, turn in enumerate(ep.get("turns") or []):
        errs = turn.get("tool_error")
        if errs is None:   # 旧版 rollout 没记 tool_error：从紧跟这一步的工具消息读（turn 的 error 是解析错误，不是工具报错）
            ms = ep.get("messages") or []
            mi = turn.get("msg_idx", -1)
            errs = [bool(m.get("error")) for m in ms[mi + 1: mi + 1 + len(turn.get("calls") or [])] if m.get("role") == "tool"]
        for j, c in enumerate(turn.get("calls") or []):
            if c["name"] not in WRITE:
                continue
            if j < len(errs) and errs[j]:
                lab = "tool_error"
            elif (c["name"], norm(c["arguments"])) in gn:
                lab = "right"
            else:
                mi = turn.get("msg_idx", 0)
                lab = "sim" if sim_induced(c, gold, ep, mi) else "unseen" if unseen(c, gold, ep, mi) else "wrong"
            out.append((i, turn.get("msg_idx"), c, lab))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", nargs="+", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=0, help="打印这么多条 wrong（固定种子），供人工抽查")
    a = ap.parse_args()
    tasks = {t.id: t for t in load_tasks(a.split)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cnt, rows = collections.Counter(), []
    for f in a.eps:
        pol = Path(f).stem.rsplit("_", 1)[0]
        for l in open(f, encoding="utf-8"):
            try:
                ep = json.loads(l)
            except ValueError:
                continue
            t = tasks.get(ep["task_id"])
            if t is None:
                continue
            gold = gold_writes(t)
            db_ok = ep.get("reward") == 1.0
            for i, mi, c, lab in label_episode(ep, gold):
                r = {"episode_id": ep["episode_id"], "policy": pol, "task_id": ep["task_id"], "turn": i, "msg_idx": mi, "call": c, "label": lab, "db_ok": db_ok,
                     "gold": [{"name": n, "arguments": x} for n, x in gold] if lab in ("wrong", "sim", "unseen") else None}
                rows.append(r)
                cnt[(lab, db_ok)] += 1
    with open(out, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("WRITE_LABELS", len(rows), {f"{k[0]} db_ok={k[1]}": v for k, v in sorted(cnt.items(), key=str)}, flush=True)
    print("tasks with a wrong write", len({r["task_id"] for r in rows if r["label"] == "wrong"}), "of", len({r["task_id"] for r in rows}))
    for lab in (["wrong", "sim", "unseen"] if a.sample else []):
        W = [r for r in rows if r["label"] == lab]
        print(f"==== sample {lab}")
        for r in random.Random(0).sample(W, min(a.sample, len(W))):
            print("----", r["label"], r["policy"], r["task_id"], "db_ok" if r["db_ok"] else "db_fail")
            print("  CALL", json.dumps(r["call"], ensure_ascii=False)[:400])
            same = [g for g in r["gold"] if g["name"] == r["call"]["name"]]
            print("  GOLD", json.dumps(same or r["gold"], ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
