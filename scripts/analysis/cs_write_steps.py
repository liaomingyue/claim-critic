"""写操作标签并进步骤 critic 的训练数据（v6），另出一份测试集写操作评测数据。规则比对，不用 Claude、不用 9B。

train：读 cs_write_labels 的输出（训练集任务，已剔除模拟器导致的 sim），在 --base（steps_cls_v5）上改：
  已有标签的轨迹（只改 split=train 的；test / claude 留出集原样，保证和旧 critic 可比）：
    wrong 写操作所在的步，原标签 OK → 前面没有非 OK 步记 ERR，否则 AFTER_ERR；fine = WRITE_WRONG；算损失
    right 写操作所在的步，原标签 OK → 算损失（成对的难负例）；其余原标签不动，冲突只计数
  没有标签的轨迹（任务哈希不在 test 里）：只取写操作步，right 记 OK，第一个 wrong 记 ERR，之后的步不要（不知道是不是纠错）
  sim / tool_error 的步一律不算损失
wtest：--test_eps（τ² 测试集任务的策略轨迹）里每个写操作步：有 wrong → ERR，全 right → OK，其余（sim / tool_error）不算。
  split = wtest，policy 取文件名第一个下划线前的部分（和 cs_agent.critic load_data 一致）

  python scripts/analysis/cs_write_steps.py --labels outputs/rt/cs/write_labels/train.jsonl --base outputs/rt/cs/relabel/steps_cls_v5.jsonl \
      --out outputs/rt/cs/relabel/steps_cls_v6.jsonl --test_eps outputs/rt/cs/write_labels/v5b_test.jsonl outputs/rt/cs/write_labels/base_test.jsonl outputs/rt/cs/write_labels/sftB_test.jsonl --test_out outputs/rt/cs/write_labels/wtest_steps.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from cs_agent.step_cls import _h


def turn_label(labs: list[str]) -> str:
    if "wrong" in labs:
        return "wrong"
    if labs and all(x == "right" for x in labs):
        return "right"
    return "skip"


def build_train(a, cnt) -> list[dict]:
    by_ep = collections.defaultdict(lambda: collections.defaultdict(list))
    task = {}
    for l in open(a.labels, encoding="utf-8"):
        r = json.loads(l)
        by_ep[(r["policy"], r["episode_id"])][r["msg_idx"]].append(r["label"])
        task[(r["policy"], r["episode_id"])] = r["task_id"], r["db_ok"]
    rows, seen = [], set()
    for l in open(a.base, encoding="utf-8"):
        r = json.loads(l)
        k = (r["policy"], r["episode_id"])
        if r["policy"] != "syn":
            seen.add(k)
        if r["split"] == "train" and k in by_ep:
            w = {i: turn_label(v) for i, v in by_ep[k].items()}
            bad = False
            for s in r["steps"]:
                lab = w.get(s["idx"])
                if lab == "wrong" and s["cls"] == "OK":
                    s.update(cls="AFTER_ERR" if bad else "ERR", fine="WRITE_WRONG", train_mask=1)
                    cnt["base wrong->" + s["cls"]] += 1
                elif lab == "right" and s["cls"] == "OK":
                    cnt["base right ok mask" + ("" if s["train_mask"] else " (new)")] += 1
                    s["train_mask"] = 1
                elif lab in ("wrong", "right"):
                    cnt[f"base {lab} kept {s['cls']}"] += 1
                bad = bad or s["cls"] != "OK"
        rows.append(r)
    for k in sorted(by_ep):
        if k in seen:
            continue
        tid, db_ok = task[k]
        if _h("task:" + str(tid)) < a.test_frac:
            cnt["new skipped (test task)"] += 1
            continue
        steps = []
        for n, i in enumerate(sorted(by_ep[k]), 1):
            lab = turn_label(by_ep[k][i])
            if lab == "skip":
                continue
            c = "ERR" if lab == "wrong" else "OK"
            steps.append({"step": n, "idx": i, "kind": "call", "label": c, "fine": "WRITE_WRONG" if c == "ERR" else "WRITE_OK", "cls": c, "train_mask": 1})
            cnt["new " + c] += 1
            if c == "ERR":
                break
        if steps:
            rows.append({"episode_id": k[1], "policy": k[0], "task_id": tid, "db_ok": db_ok, "meta": {"src": "write_labels"}, "steps": steps, "split": "train"})
            cnt["new episodes"] += 1
    return rows


def build_test(a, cnt) -> list[dict]:
    from cs_agent.rollout import load_tasks
    from scripts.analysis.cs_write_labels import gold_writes, label_episode
    tasks = {t.id: t for t in load_tasks("test")}
    rows = []
    for f in a.test_eps:
        pol = Path(f).name.split("_")[0]
        for l in open(f, encoding="utf-8"):
            ep = json.loads(l)
            t = tasks.get(ep["task_id"])
            if t is None:
                continue
            per = collections.defaultdict(list)
            for _, mi, _, lab in label_episode(ep, gold_writes(t)):
                per[mi].append(lab)
                cnt["wtest call " + lab] += 1
            steps = []
            for n, i in enumerate(sorted(per), 1):
                lab = turn_label(per[i])
                c = {"wrong": "ERR", "right": "OK"}.get(lab, "OK")
                steps.append({"step": n, "idx": i, "kind": "call", "label": c, "fine": "WRITE_" + lab.upper(), "cls": c, "train_mask": int(lab != "skip")})
                cnt["wtest step " + lab] += 1
            if steps:
                rows.append({"episode_id": ep["episode_id"], "policy": pol, "task_id": ep["task_id"], "db_ok": ep.get("reward") == 1.0, "meta": {}, "steps": steps, "split": "wtest"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test_eps", nargs="*", default=[])
    ap.add_argument("--test_out", default="")
    ap.add_argument("--test_frac", type=float, default=0.15, help="和 cs_agent.step_cls 一致")
    a = ap.parse_args()
    cnt = collections.Counter()
    rows = build_train(a, cnt)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tr = collections.Counter(s["cls"] for r in rows if r["split"] == "train" for s in r["steps"] if s["train_mask"])
    print("V6_DATA", json.dumps({"train_steps": dict(tr), **dict(sorted(cnt.items()))}, ensure_ascii=False), flush=True)
    if a.test_eps:
        tc = collections.Counter()
        tr = build_test(a, tc)
        with open(a.test_out, "w", encoding="utf-8") as f:
            for r in tr:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("WTEST_DATA", len(tr), json.dumps(dict(sorted(tc.items()))), flush=True)


if __name__ == "__main__":
    main()
