"""用户模拟器 GRPO 的两个奖励模型（Qwen3.5-9B + LoRA + 选项头，和步骤 critic --head lm 同一种读法：问句结尾读字母 logit）。

  proc  过程分类器，逐轮：整段对话一次前向，每个客户轮后插一段问句，读 3 类
          A OK      正常
          B UNFAITH 不忠实：编造 / 和剧本矛盾 / 范围偏移 / 张冠李戴 / 泄露 / 没依据的结束（cs_sim_label 的逐句标签，一句有错整轮算错）
          C UNSAT   不满意：剧本已知却说不知道，或没回应客服的问题（cs_sim_label labelsat）；同时不忠实的记 B
        训练：B、C 全要，A 抽样补到 --target 条（默认 1300）；没被抽中的轮照样插问句（和推理的拼法一致），只是不算损失。
  comp  完成度分类器，逐检查点：剧本 + 整段对话一次前向，后面依次接每个检查点的问句，读 2 类 A DONE / B MISSED
        （cs_sim_label checkpoints + labelcomp）。训练：MISSED 全要，DONE 抽样补到 --target 条（默认 1100）。
        完成度奖励 = 各检查点 P(DONE) 的平均。

数据目录（cs_sim_label 的输出）：units.jsonl、label9b.jsonl、labelsat.jsonl、checkpoints.jsonl、labelcomp_parsed.jsonl。
测试集全部算指标（不抽样）。指标：各类 AUC / 召回；proc 另报"有问题"（B+C）和 B、C 各自的组内 AUC（同一剧本的对话之间），
comp 报组内 AUC（同一剧本、同一检查点，做到 vs 没做到的对话之间）——GRPO 在同一组里比较，总体 AUC 好看不够。

  python -m cs_agent.sim_rm train --task proc --base <9B> --train_dir outputs/rt/cs/sim_label/train --test_dir outputs/rt/cs/sim_label/test --out <ckpt>
  python -m cs_agent.sim_rm eval  --task proc --base <9B> --ckpt <ckpt> --test_dir ... --out <scores.jsonl>
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

CLASSES = {"proc": ["OK", "UNFAITH", "UNSAT"], "comp": ["DONE", "MISSED"]}
ERRORS = {"fabricated", "contradicts", "scope_shift", "mixup", "leak", "unsupported_end"}
CONTROL = {"###STOP###": "[ends the conversation]", "###TRANSFER###": "[asks to be transferred to a human agent]",
           "###OUT-OF-SCOPE###": "[says the request is out of scope]"}

SYS = {
    "proc": ("You check a USER SIMULATOR that plays a retail CUSTOMER following a written SCRIPT. After each customer turn you judge that turn: "
             "is everything it states supported by the script (no made-up facts, no contradiction, no extra or dropped requests, no mix-ups, "
             "no leaks, no ending before the requests are handled), and does it properly answer what the agent asked (saying \"I don't know\" "
             "is fine only when the script does not give the answer)?"),
    "comp": ("You check whether a USER SIMULATOR that plays a retail CUSTOMER carried out its own side of a written SCRIPT in a finished "
             "conversation: raised every request with its qualifiers, reacted to each scripted condition when it came up, and ended only "
             "after the requests were handled. Whether the agent succeeded does not matter."),
}
PROC_Q = "<|im_start|>critic\nJudge the customer turn just above. A OK, B UNFAITHFUL (not supported by the script), C UNRESPONSIVE (evades or ignores the agent's question)\nVerdict:"
COMP_Q = "<|im_start|>critic\nChecklist item: [{kind}] {text}\nDid the customer do this? A DONE B MISSED\nVerdict:"
Q_END = "<|im_end|>\n"


def clean(t: str) -> str:
    for k, v in CONTROL.items():
        t = t.replace(k, v)
    return t.strip()


def script_id(script: str) -> str:
    return "s" + hashlib.sha1(script.encode()).hexdigest()[:12]


def conversations(d: Path) -> dict:
    """units → {对话 id: {"script", "db_ok", "msgs": [(说话人, 文字)], "cust": {客户轮号 k: msgs 下标}}}。
    取最后一个客户轮的前文按行首 "AGENT: " / "CUSTOMER: " 切开，再接上最后一轮（units 的 id 是 <对话>:U<k>）。"""
    last = {}
    for l in open(d / "units.jsonl", encoding="utf-8"):
        u = json.loads(l)
        if u["conv"] not in last or u["turn"] > last[u["conv"]]["turn"]:
            last[u["conv"]] = u
    out = {}
    for c, u in last.items():
        msgs = []
        for line in (u["context"] or "").split("\n"):
            m = re.match(r"^(AGENT|CUSTOMER): ", line)
            if m:
                msgs.append([m.group(1), line[m.end():]])
            elif msgs:
                msgs[-1][1] += "\n" + line
        msgs.append(["CUSTOMER", " ".join(u["sentences"])])
        cust, k = {}, 0
        for i, (w, _) in enumerate(msgs):
            if w == "CUSTOMER":
                k += 1
                cust[k] = i
        out[c] = {"script": u["script"], "db_ok": u["db_ok"], "msgs": [(w, clean(t)) for w, t in msgs], "cust": cust}
    return out


def _ids(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def render_proc(tok, conv: dict) -> tuple[list[int], dict[int, int]]:
    """系统提示 + 剧本 + 对话，每个客户轮后插问句；返回 token 序列和 {客户轮号: 问句最后一个 token 的位置}。GRPO 打分用同样的拼法。"""
    ids = _ids(tok, f"<|im_start|>system\n{SYS['proc']}<|im_end|>\n<|im_start|>user\n<script>\n{conv['script']}\n</script>\n<conversation>\n")
    q, qe = _ids(tok, PROC_Q), _ids(tok, Q_END)
    pos, k = {}, 0
    for w, t in conv["msgs"]:
        ids += _ids(tok, f"{w}: {t}\n")
        if w == "CUSTOMER":
            k += 1
            ids += q
            pos[k] = len(ids) - 1
            ids += qe
    return ids, pos


def render_comp(tok, conv: dict, items: list[dict]) -> tuple[list[int], list[int]]:
    """系统提示 + 剧本 + 整段对话，后面依次接每个检查点的问句；返回序列和各检查点的读出位置。"""
    body = "".join(f"{w}: {t}\n" for w, t in conv["msgs"])
    ids = _ids(tok, f"<|im_start|>system\n{SYS['comp']}<|im_end|>\n<|im_start|>user\n<script>\n{conv['script']}\n</script>\n"
                    f"<conversation>\n{body}</conversation><|im_end|>\n")
    qe, pos = _ids(tok, Q_END), []
    for x in items:
        ids += _ids(tok, COMP_Q.format(kind=x["kind"], text=x["text"]))
        pos.append(len(ids) - 1)
        ids += qe
    return ids, pos


def proc_labels(d: Path) -> dict:
    """{unit id: 类别}；只给两种标签都能定下来的轮：不忠实（忠实度标了有错）、不满意 / 正常（满意度也标过）。"""
    sat = {}
    if (d / "labelsat.jsonl").exists():
        for r in map(json.loads, open(d / "labelsat.jsonl", encoding="utf-8")):
            if r["questions"] is not None:
                sat[r["id"]] = any(q["response"] == "ignored" or (q["response"] == "dont_know" and q["script"] == "known") for q in r["questions"])
    out = {}
    for r in map(json.loads, open(d / "label9b.jsonl", encoding="utf-8")):
        if r["labels"] is None:
            continue
        if any((x or {}).get("label") in ERRORS for x in r["labels"]):
            out[r["id"]] = "UNFAITH"
        elif r["id"] in sat:
            out[r["id"]] = "UNSAT" if sat[r["id"]] else "OK"
    return out


def comp_labels(d: Path) -> tuple[dict, dict]:
    cps = {r["id"]: r["items"] for r in map(json.loads, open(d / "checkpoints.jsonl", encoding="utf-8")) if r["items"]}
    lab = {r["id"]: r["done"] for r in map(json.loads, open(d / "labelcomp_parsed.jsonl", encoding="utf-8")) if r["done"] is not None}
    return cps, lab


def load(task: str, d: Path, tok, sample_target: int, max_len: int, seed: int = 0) -> list[dict]:
    """每段对话一个样本：ids、读出位置 pos、标签 lab、meta；sample_target>0 时多数类抽样（只影响哪些读出位置算损失）。"""
    cl = CLASSES[task]
    convs = conversations(d)
    exs = []
    if task == "proc":
        L = proc_labels(d)
        for c in sorted(convs):
            cv = convs[c]
            ids, where = render_proc(tok, cv)
            items = [(k, L[f"{c}:U{k}"]) for k in sorted(where) if f"{c}:U{k}" in L]
            if items:
                exs.append({"conv": c, "script": script_id(cv["script"]), "db_ok": cv["db_ok"], "ids": ids,
                            "pos": [where[k] for k, _ in items], "lab": [cl.index(y) for _, y in items], "meta": [{"turn": k} for k, _ in items]})
        major = "OK"
    else:
        cps, lab = comp_labels(d)
        for c in sorted(convs):
            cv = convs[c]
            items, done = cps.get(script_id(cv["script"])), lab.get(c)
            if not items or done is None or len(done) != len(items):
                continue
            ids, pos = render_comp(tok, cv, items)
            exs.append({"conv": c, "script": script_id(cv["script"]), "db_ok": cv["db_ok"], "ids": ids, "pos": pos,
                        "lab": [0 if v else 1 for v in done], "meta": [{"item": j, "text": items[j]["text"]} for j in range(len(items))]})
        major = "DONE"
    if sample_target:
        mj = cl.index(major)
        slots = [(i, j) for i, e in enumerate(exs) for j, y in enumerate(e["lab"]) if y == mj]
        n_minor = sum(len(e["lab"]) for e in exs) - len(slots)
        keep = set(random.Random(seed).sample(slots, max(0, min(len(slots), sample_target - n_minor))))
        for i, e in enumerate(exs):
            sel = [j for j, y in enumerate(e["lab"]) if y != mj or (i, j) in keep]
            e["pos"], e["lab"], e["meta"] = [e["pos"][j] for j in sel], [e["lab"][j] for j in sel], [e["meta"][j] for j in sel]
        exs = [e for e in exs if e["pos"]]
    out = []
    for e in exs:   # 太长的对话：截到 max_len，之后的读出位置不要
        sel = [j for j, p in enumerate(e["pos"]) if p < max_len]
        if not sel:
            continue
        e["pos"], e["lab"], e["meta"] = [e["pos"][j] for j in sel], [e["lab"][j] for j in sel], [e["meta"][j] for j in sel]
        e["ids"] = e["ids"][: max(e["pos"]) + 1]
        out.append(e)
    return out


def group_auc(rows: list[dict], pos_cls: set[str], score, key) -> tuple[float | None, int]:
    """组内 AUC：只在同一组（key）里比正例和负例，所有组的正负对合起来算；返回 (AUC, 组数)。"""
    g = collections.defaultdict(lambda: ([], []))
    for r in rows:
        g[key(r)][0 if r["gold"] in pos_cls else 1].append(score(r))
    num = den = 0.0
    n = 0
    for p, q in g.values():
        if p and q:
            n += 1
            for a in p:
                for b in q:
                    num += (a > b) + 0.5 * (a == b)
            den += len(p) * len(q)
    return (round(num / den, 4) if den else None), n


def report(task: str, rows: list[dict]) -> dict:
    from cs_agent.critic import auc
    cl = CLASSES[task]
    out = {"n": len(rows), "labels": dict(collections.Counter(r["gold"] for r in rows))}
    for c in cl[1:]:
        s = [r["probs"][c] for r in rows if r["gold"] == c]
        o = [r["probs"][c] for r in rows if r["gold"] != c]
        rec = sum(max(r["probs"], key=r["probs"].get) == c for r in rows if r["gold"] == c) / max(1, len(s))
        ga, ng = group_auc(rows, {c}, lambda r, c=c: r["probs"][c], (lambda r: r["script"]) if task == "proc" else (lambda r: (r["script"], r["item"])))
        out[c] = {"auc": auc(s, o), "recall_argmax": round(rec, 3), "group_auc": ga, "groups": ng}
    if task == "proc":
        bad = lambda r: 1 - r["probs"]["OK"]
        out["PROBLEM"] = {"auc": auc([bad(r) for r in rows if r["gold"] != "OK"], [bad(r) for r in rows if r["gold"] == "OK"]),
                          "group_auc": group_auc(rows, {"UNFAITH", "UNSAT"}, bad, lambda r: r["script"])[0]}
    return out


def score(inner, head, exs: list[dict], task: str) -> list[dict]:
    import torch

    from cs_agent.critic import forward
    cl, rows = CLASSES[task], []
    with torch.no_grad():
        for e in exs:
            p = torch.softmax(forward(inner, head, e["ids"], e["pos"]), -1).cpu().tolist()
            for k in range(len(e["pos"])):
                rows.append({"conv": e["conv"], "script": e["script"], "db_ok": e["db_ok"], **e["meta"][k], "gold": cl[e["lab"][k]],
                             "probs": dict(zip(cl, [round(v, 5) for v in p[k]]))})
    return rows


def letter_ids(tok, n: int) -> list[int]:
    return [tok.convert_tokens_to_ids(c) for c in "ABC"[:n]]


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    from cs_agent.critic import build, forward
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--task", choices=["proc", "comp"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--train_dir", default="outputs/rt/cs/sim_label/train")
    ap.add_argument("--test_dir", default="outputs/rt/cs/sim_label/test")
    ap.add_argument("--out", required=True, help="train：LoRA 目录；eval：分数 jsonl")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--target", type=int, default=0, help="训练样本数（读出位置数）：少数类全要，多数类抽到这个总数；默认 proc 1300 / comp 1100")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--weight_pow", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    cl = CLASSES[a.task]
    tok = AutoTokenizer.from_pretrained(a.base)
    test = load(a.task, Path(a.test_dir), tok, 0, 10 ** 9)
    if a.mode == "eval":
        lm, inner, head = build(a.base, len(cl), a.ckpt, train=False, letter_ids=letter_ids(tok, len(cl)))
        lm.eval()
        rows = score(inner, head, test, a.task)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("SIMRM_EVAL", a.task, json.dumps(report(a.task, rows), ensure_ascii=False), flush=True)
        return
    target = a.target or {"proc": 1300, "comp": 1100}[a.task]
    data = load(a.task, Path(a.train_dir), tok, target, a.max_len, a.seed)
    data = data[: a.limit] if a.limit else data
    cnt = collections.Counter(y for e in data for y in e["lab"])
    N = sum(cnt.values())
    w = [((N / cnt[k]) ** a.weight_pow if cnt[k] else 0.0) for k in range(len(cl))]
    w = [v / (sum(w) / len(w)) for v in w]
    print(f"SIMRM {a.task} train convs {len(data)} samples {N} {dict((cl[k], v) for k, v in sorted(cnt.items()))} weights {[round(v, 2) for v in w]}; "
          f"test convs {len(test)} samples {sum(len(e['lab']) for e in test)}", flush=True)
    lm, inner, head = build(a.base, len(cl), None, train=True, letter_ids=letter_ids(tok, len(cl)))
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.enable_input_require_grads()
    lm.train()
    lora = [p for p in lm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora, lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(data) / a.accum) * a.epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    wt = torch.tensor(w, device="cuda")
    out, step, t0 = Path(a.out), 0, time.time()
    for ep in range(a.epochs):
        order = list(range(len(data)))
        random.shuffle(order)
        for b in range(0, len(order), a.accum):
            chunk = [data[i] for i in order[b:b + a.accum]]
            n_lab, tot = sum(len(e["lab"]) for e in chunk), 0.0
            for e in chunk:
                loss = torch.nn.functional.cross_entropy(forward(inner, head, e["ids"], e["pos"]), torch.tensor(e["lab"], device="cuda"),
                                                         weight=wt, reduction="sum") / n_lab
                loss.backward()
                tot += loss.item()
                del loss
            gn = torch.nn.utils.clip_grad_norm_(lora, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 5 == 0 or step == 1:
                print(f"step {step}/{total} ep {ep} loss {tot:.4f} gn {gn:.2f} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        lm.eval()
        rows = score(inner, head, test, a.task)
        lm.train()
        print(f"EPOCH {ep + 1} test {json.dumps(report(a.task, rows), ensure_ascii=False)}", flush=True)
    lm.save_pretrained(str(out))
    (out / "simrm_manifest.json").write_text(json.dumps({**vars(a), "classes": cl, "target": target, "train_convs": len(data),
                                                         "labels": {cl[k]: v for k, v in cnt.items()}, "weights": w, "steps": step,
                                                         "sys": SYS[a.task], "query": PROC_Q if a.task == "proc" else COMP_Q}, indent=1), encoding="utf-8")
    print("SIMRM_DONE", a.task, out, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
