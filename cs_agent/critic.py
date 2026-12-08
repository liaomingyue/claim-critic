"""客服轨迹的两个奖励模型（Qwen3.5-9B + LoRA + 线性分类头），一次前向读整条轨迹：
  step     过程 critic：在每个客服步骤的结尾 token 读出 5 类（cs_agent.step_cls：OK / ERR / AFTER_ERR / FIX / TRY），
           步骤奖励 = Σ p(类) × 分值（step_cls.REWARD）。
  outcome  全流程 reward：在轨迹最后一个 token 读出 3 类：
           GOOD   数据库对、过程没有问题；
           FLAWED 数据库对，但过程有问题（违规 / 答错漏答 / 靠用户指出才改 / OVERFIX / 侥幸做对）；
           FAIL   数据库对不上。
           轨迹奖励 = Σ p(类) × 分值（OUTCOME_REWARD）。
token 序列直接用采样时存下的（prompt_ids + ids，和策略看到的完全一样）；每步结尾 = 该轮在 ids 里区间的最后一个 token。

  outcome2 全流程 reward 二分类版：只在数据库正确的轨迹上分 GOOD / FLAWED（GRPO 用的就是这一项，数据库对错用真实比对）。

  python -m cs_agent.critic train --task step|outcome|outcome2 --base <9B> --data <steps_cls_v1.jsonl> --eps <base9_train.jsonl> <sftB_train.jsonl> --out <目录>
  python -m cs_agent.critic eval  --task step|outcome --base <9B> --ckpt <目录> --data ... --eps ... --out <分数 jsonl> [--splits test claude]
--head lm（选项版，共享前缀）：不用线性头。每个客服步骤结尾后插一段固定问句 QUERY（critic 轮，结尾 "Verdict:"），
  在问句最后一个 token 读语言模型头上 A–E 五个字母的 logit（= 单字母选项 RM 的口径），一条轨迹仍然一次前向、所有步骤共享前缀。
  推理（vLLM）：截到目标步、每步后都带同样问句的 token 序列，读下一个 token 的字母概率（query_ids / insert_queries 给出拼法）。
显存：长轨迹反向放不下时（--max_len），步骤任务只保留前 max_len 个 token（之后的步骤不算），结果任务保留开头（系统提示）+ 结尾。
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import time
from pathlib import Path

from cs_agent.step_cls import CLASSES as STEP_CLASSES
from cs_agent.step_cls import REWARD as STEP_REWARD

OUT_CLASSES = ["GOOD", "FLAWED", "FAIL"]
OUTCOME_REWARD = {"GOOD": 1.0, "FLAWED": 0.3, "FAIL": 0.0}
# outcome2：只在数据库正确的轨迹上分过程好 / 有问题（数据库对不对 GRPO 用真实比对，不用模型猜）。
# 三分类版 FLAWED 的 AUC 只有 0.48：数据库对错这一大块差异占掉了模型的注意力，过程好坏没学出来
OUT2_CLASSES = ["GOOD", "FLAWED"]
OUTCOME2_REWARD = {"GOOD": 1.0, "FLAWED": 0.5}
FLAW = {"FIRST_ERR", "OVERFIX", "VIOLATION", "VIOLATION_S1", "INFO_ERR", "USER_CORRECTED"}


def outcome_label(r: dict) -> str:
    if not r["db_ok"]:
        return "FAIL"
    if r["meta"].get("lucky") or any(s["fine"] in FLAW for s in r["steps"]):
        return "FLAWED"
    return "GOOD"


QUERY = ("<|im_start|>critic\nJudge the agent's step just above. A OK, B ERR (a mistake), C AFTER_ERR (continues an earlier mistake), "
         "D FIX (corrects its own earlier mistake), E TRY (tries to fix but fails / hands off / repeats)\nVerdict:")
QUERY_END = "<|im_end|>\n"
LETTERS = "ABCDEF"
_Q = {}


def query_ids(tok) -> tuple[list[int], list[int], list[int]]:
    """问句 token、问句后的收尾 token、各字母的 token id（按 LETTERS 顺序）。"""
    k = id(tok)
    if k not in _Q:
        _Q[k] = (tok(QUERY, add_special_tokens=False)["input_ids"], tok(QUERY_END, add_special_tokens=False)["input_ids"],
                 [tok.convert_tokens_to_ids(c) for c in LETTERS])
    return _Q[k]


def insert_queries(ids: list[int], ends: list[int], q: list[int], qe: list[int]) -> tuple[list[int], dict[int, int]]:
    """在每个结尾位置 p（客服一轮的最后一个 token，<|im_end|>）后面插 问句 + 收尾，返回新序列和 {原结尾位置: 问句最后一个 token 的新位置}。"""
    out, where, last = [], {}, 0
    for p in sorted(set(ends)):
        out += ids[last: p + 1]
        out += q
        where[p] = len(out) - 1
        out += qe
        last = p + 1
    out += ids[last:]
    return out, where


def load_data(data: str, eps: list[str], splits: set[str], task: str, max_len: int, classes: list[str] | None = None, tok=None) -> list[dict]:
    """tok 给了（--head lm）：步骤任务在每个客服轮后插问句，读出位置是问句结尾。"""
    classes = classes or STEP_CLASSES
    rows = {}
    for l in open(data, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r["split"] in splits:
                rows[(r["policy"], r["episode_id"])] = r
    out = []
    for f in eps:
        pol = Path(f).name.split("_")[0]
        for l in open(f, encoding="utf-8"):
            try:
                e = json.loads(l)
            except ValueError:
                continue
            r = rows.get((pol, e.get("episode_id")))
            if r is None:
                continue
            P = len(e["prompt_ids"])
            ids = e["prompt_ids"] + e["ids"]
            ex = {"policy": pol, "episode_id": r["episode_id"], "task_id": r["task_id"], "split": r["split"], "n_tok": len(ids),
                  "group": (r.get("meta") or {}).get("pair")}   # 合成样本：同一步的几个版本（改了有错 / 改了没错 / 原版）共用前文
            if task == "step":
                end = {t["msg_idx"]: P + t["b"] - 1 for t in e["turns"]}
                pos, lab, meta = [], [], []
                for s in r["steps"]:
                    p = end.get(s["idx"])
                    if p is None or not s["train_mask"] or p >= max_len:
                        continue
                    pos.append(p)
                    c = s["cls"]
                    if c not in classes:   # 5 类的旧模型评新数据：HANDOFF 按旧口径并回 TRY
                        c = {"HANDOFF": "TRY"}[c]
                    lab.append(classes.index(c))
                    meta.append({"step": s["step"], "fine": s["fine"]})
                if not pos:
                    continue
                if tok is not None:   # 每个客服轮后都插问句（推理时也这样拼），读出位置改到问句结尾
                    q, qe, _ = query_ids(tok)
                    ids, where = insert_queries(ids, list(end.values()), q, qe)
                    pos = [where[p] for p in pos]
                    keep = [k for k, p in enumerate(pos) if p < max_len]
                    pos, lab, meta = [pos[k] for k in keep], [lab[k] for k in keep], [meta[k] for k in keep]
                    if not pos:
                        continue
                ex.update(ids=ids[: max(pos) + 1], pos=pos, lab=lab, meta=meta)
            else:
                if task == "outcome2" and not r["db_ok"]:
                    continue
                if len(ids) > max_len:   # 保留系统提示 + 结尾
                    ids = e["prompt_ids"] + e["ids"][-(max_len - P):]
                cl = OUT2_CLASSES if task == "outcome2" else OUT_CLASSES
                ex.update(ids=ids, pos=[len(ids) - 1], lab=[cl.index(outcome_label(r))], meta=[{"db_ok": r["db_ok"]}])
            out.append(ex)
    return out


class LetterHead:
    """--head lm：语言模型头上几个字母那几行（冻结），logits = h · W[字母]ᵀ。"""

    def __init__(self, lm, letter_ids: list[int]):
        import torch
        self.w = lm.get_output_embeddings().weight[torch.tensor(letter_ids, device="cuda")].detach()

    def __call__(self, h):
        return h @ self.w.float().T

    def parameters(self):
        return []


def build(base: str, n_cls: int, ckpt: str | None, train: bool, r: int = 32, alpha: int = 64, letter_ids: list[int] | None = None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM
    lm = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda")
    if ckpt:
        lm = PeftModel.from_pretrained(lm, ckpt, is_trainable=train)
    else:
        lm = get_peft_model(lm, LoraConfig(r=r, lora_alpha=alpha, target_modules="all-linear", lora_dropout=0.0, task_type="CAUSAL_LM"))
    inner = lm.base_model.model.model   # 只要隐状态，不用输出层
    if letter_ids is not None:
        return lm, inner, LetterHead(lm, letter_ids[:n_cls])
    head = torch.nn.Linear(lm.config.get_text_config().hidden_size if hasattr(lm.config, "get_text_config") else lm.config.hidden_size, n_cls).cuda().float()
    if ckpt:
        head.load_state_dict(torch.load(Path(ckpt) / "head.pt", map_location="cuda"))
    return lm, inner, head


def forward(inner, head, ids, pos):
    import torch
    x = torch.tensor([ids], device="cuda")
    h = inner(input_ids=x).last_hidden_state[0]
    return head(h[torch.tensor(pos, device="cuda")].float())


class _NoCkpt:
    """暂时关掉梯度检查点：检查点层会丢掉 past_key_values（续算前缀缓存必须关；分支只有几百 token，显存够）。"""
    def __init__(self, lm):
        self.mods = [m for m in lm.modules() if getattr(m, "gradient_checkpointing", False)]

    def __enter__(self):
        for m in self.mods:
            m.gradient_checkpointing = False

    def __exit__(self, *a):
        for m in self.mods:
            m.gradient_checkpointing = True


def group_prefix(exs: list[dict]) -> int:
    """一组版本的公共前缀长度（不超过任何一个读出位置，保证每个分支至少有自己的一段）。"""
    a = exs[0]["ids"]
    L = min(len(e["ids"]) for e in exs)
    for e in exs[1:]:
        b, k = e["ids"], 0
        while k < L and a[k] == b[k]:
            k += 1
        L = k
    L = min(L, min(min(e["pos"]) for e in exs))
    return L // 64 * 64   # 对齐线性注意力的分块（64）：前缀和整条单独算的分块边界一致，数值差更小


def forward_group(lm, inner, head, exs: list[dict], L: int):
    """前文 [0, L) 不带梯度算一次（前缀缓存），每个版本从缓存接着算自己的 [L, end) 并带梯度；逐个 yield (ex, logits)。
    前文不从这些合成样本回传梯度（前文里的步骤本来也不算损失，源轨迹整条另外训）。"""
    import copy
    import torch
    with _NoCkpt(lm):
        with torch.no_grad():
            cache = inner(input_ids=torch.tensor([exs[0]["ids"][:L]], device="cuda"), use_cache=True).past_key_values
        for ex in exs:
            c = copy.deepcopy(cache)
            for ly in c.layers:   # 线性注意力层默认把新状态 copy_ 回缓存，覆盖反向要用的初始状态；改成换引用
                if hasattr(ly, "recurrent_states"):
                    def upd(rs, state_idx=0, _ly=ly, **kw):
                        _ly.recurrent_states[state_idx] = rs
                        return rs
                    ly.update_recurrent_state = upd
            h = inner(input_ids=torch.tensor([ex["ids"][L:]], device="cuda"), past_key_values=c, use_cache=True).last_hidden_state[0]
            yield ex, head(h[torch.tensor([p - L for p in ex["pos"]], device="cuda")].float())
            for ly in c.layers:   # 挂上的函数和层互相引用，不拆开就要等循环回收，期间整份前缀缓存留在显存里
                ly.__dict__.pop("update_recurrent_state", None)
            del h, c
        del cache
    import gc
    gc.collect()
    torch.cuda.empty_cache()   # 前缀缓存和分支的块尺寸跟整条训练不同，留着会碎片化，后面长轨迹的检查点重算就不够用


def units_of(data: list[dict], grouped: bool) -> list[list[int]]:
    """训练单位：自然轨迹各自一个；grouped 时同一组的合成版本合成一个单位（组内顺序按 episode_id，可复现）。"""
    if not grouped:
        return [[i] for i in range(len(data))]
    g, out = collections.defaultdict(list), []
    for i, ex in enumerate(data):
        if ex.get("group"):
            g[ex["group"]].append(i)
        else:
            out.append([i])
    out += [sorted(v, key=lambda i: data[i]["episode_id"]) for _, v in sorted(g.items())]
    return out


def check_groups(lm, inner, head, data, n: int) -> None:
    """核对共享前缀的读出和整条单独算一致（同一份权重、不带梯度）。"""
    import torch
    lm.eval()
    gs = [u for u in units_of(data, True) if len(u) > 1][:n]
    diffs, agree, tot = [], 0, 0
    with torch.no_grad():
        for u in gs:
            exs = [data[i] for i in u]
            L = group_prefix(exs)
            for ex, lg in forward_group(lm, inner, head, exs, L):
                ref = forward(inner, head, ex["ids"], ex["pos"])
                pa, pb = torch.softmax(lg, -1), torch.softmax(ref, -1)
                diffs.append((pa - pb).abs().max().item())
                agree += int((pa.argmax(-1) == pb.argmax(-1)).sum().item())
                tot += len(ex["pos"])
            print(f"CHECK group {exs[0]['group']} n={len(exs)} L={L} len={[len(e['ids']) for e in exs]} maxdiff={max(diffs[-len(exs):]):.4f}", flush=True)
    print(f"CHECK_GROUPS aligned groups {len(gs)} readouts {tot} argmax_agree {agree}/{tot} max_prob_diff {max(diffs):.4f} mean {sum(diffs) / len(diffs):.5f}", flush=True)
    lm.train()


def evaluate(inner, head, data, classes, reward):
    import torch
    rows = []
    with torch.no_grad():
        for ex in data:
            p = torch.softmax(forward(inner, head, ex["ids"], ex["pos"]), -1).cpu().tolist()
            for k in range(len(ex["pos"])):
                rows.append({"policy": ex["policy"], "episode_id": ex["episode_id"], "split": ex["split"], **ex["meta"][k],
                             "gold": classes[ex["lab"][k]], "probs": dict(zip(classes, [round(v, 5) for v in p[k]])),
                             "reward": sum(reward[c] * v for c, v in zip(classes, p[k]))})
    return rows


def auc(pos_scores, neg_scores):
    if not pos_scores or not neg_scores:
        return None
    s = sorted([(v, 1) for v in pos_scores] + [(v, 0) for v in neg_scores])
    rank, i, tot = 0.0, 0, 0.0
    while i < len(s):   # 并列取平均秩
        j = i
        while j < len(s) and s[j][0] == s[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        tot += avg * sum(1 for k in range(i, j) if s[k][1])
        i = j
    n1, n0 = len(pos_scores), len(neg_scores)
    return round((tot - n1 * (n1 + 1) / 2) / (n1 * n0), 4)


def metrics(rows, classes):
    out = {}
    for sp in sorted({r["split"] for r in rows}):
        R = [r for r in rows if r["split"] == sp]
        pred = [max(r["probs"], key=r["probs"].get) for r in R]
        conf = collections.Counter((r["gold"], p) for r, p in zip(R, pred))
        per = {}
        for c in classes:
            tp = conf[(c, c)]
            ng = sum(v for (g, _), v in conf.items() if g == c)
            npred = sum(v for (_, p), v in conf.items() if p == c)
            per[c] = {"n": ng, "recall": round(tp / ng, 3) if ng else None, "precision": round(tp / npred, 3) if npred else None,
                      "auc": auc([r["probs"][c] for r in R if r["gold"] == c], [r["probs"][c] for r in R if r["gold"] != c])}
        f1 = [2 * v["recall"] * v["precision"] / (v["recall"] + v["precision"]) for v in per.values() if v["recall"] and v["precision"]]
        out[sp] = {"n": len(R), "acc": round(sum(r["gold"] == p for r, p in zip(R, pred)) / max(1, len(R)), 4),
                   "macro_f1": round(sum(f1) / len(classes), 4), "per_class": per,
                   "confusion": {f"{g}->{p}": v for (g, p), v in sorted(conf.items()) if g != p and v >= 3}}
    return out


def main() -> None:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--task", choices=["step", "outcome", "outcome2"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--eps", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--splits", nargs="+", default=["test", "claude"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--weight_pow", type=float, default=0.5, help="类别权重 = (总数 / 该类数)^pow，再归一化；0 = 不加权")
    ap.add_argument("--eval_every", type=int, default=0, help="每多少步在留出集上评一次（画 AUC 曲线）；0 = 只在 epoch 末评")
    ap.add_argument("--head", choices=["linear", "lm"], default="linear", help="lm = 选项版：问句结尾读字母 logit（共享前缀，可挂 vLLM）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=0, help="每多少步存一个中间检查点 <out>/mid（LoRA + 优化器 + 调度 + 本轮顺序 + 随机数状态），覆盖上一个")
    ap.add_argument("--resume_mid", type=int, default=0, help="1 = 从 <out>/mid 接着训（顺序、学习率、动量都和不中断一样）")
    ap.add_argument("--group_prefix", type=int, default=0, help="1 = 合成样本同一组的几个版本共用前文（前文不带梯度算一次，各版本接着算自己那一步）")
    ap.add_argument("--check_groups", type=int, default=0, help=">0：先核对这么多组共享前缀读出和整条单独算是否一致，然后退出（不训练）")
    ap.add_argument("--resume_epoch", type=int, default=0, help="训练中断后从 <out>/epoch<K> 接着训：前 K 轮只重放打乱顺序和学习率调度（顺序同不中断），优化器动量从零开始")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    classes, reward = {"step": (STEP_CLASSES, STEP_REWARD), "outcome": (OUT_CLASSES, OUTCOME_REWARD), "outcome2": (OUT2_CLASSES, OUTCOME2_REWARD)}[a.task]
    out = Path(a.out)
    tok = letters = None
    if a.head == "lm":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.base)
        letters = query_ids(tok)[2]
    if a.task == "step":   # 类别数：评测看 head.pt 的行数（旧模型 5 类），训练看数据里有没有 HANDOFF（6 类）
        if a.mode == "eval" and a.head == "lm":
            n = json.load(open(Path(a.ckpt) / "critic_manifest.json"))["classes"].__len__()
        elif a.mode == "eval":
            import torch
            n = torch.load(Path(a.ckpt) / "head.pt", map_location="cpu")["weight"].shape[0]
        else:
            n = 6 if any('"cls": "HANDOFF"' in l for l in open(a.data, encoding="utf-8")) else 5
        classes = STEP_CLASSES[:n]
        reward = {c: STEP_REWARD[c] for c in classes}
    if a.mode == "eval":
        data = load_data(a.data, a.eps, set(a.splits), a.task, max_len=10 ** 9, classes=classes, tok=tok)   # 评测不截断（不反向，显存够）
        lm, inner, head = build(a.base, len(classes), a.ckpt, train=False, letter_ids=letters)
        lm.eval()
        rows = evaluate(inner, head, data, classes, reward)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("CRITIC_EVAL", a.task, json.dumps(metrics(rows, classes), ensure_ascii=False), flush=True)
        return
    data = load_data(a.data, a.eps, {"train"}, a.task, a.max_len, classes=classes, tok=tok)
    data = data[: a.limit] if a.limit else data
    dev = load_data(a.data, a.eps, {"test"}, a.task, max_len=10 ** 9, classes=classes, tok=tok)
    cnt = collections.Counter(l for ex in data for l in ex["lab"])
    N = sum(cnt.values())
    w = [((N / cnt[k]) ** a.weight_pow if cnt[k] else 0.0) for k in range(len(classes))]
    w = [v / (sum(w) / len(w)) for v in w]
    print(f"CRITIC {a.task} train {len(data)} trajectories, {N} labels {dict((classes[k], v) for k, v in sorted(cnt.items()))} "
          f"weights {dict(zip(classes, [round(v, 2) for v in w]))}; dev {len(dev)}", flush=True)
    mid = out / "mid"
    ms = torch.load(mid / "state.pt", map_location="cpu", weights_only=False) if a.resume_mid and (mid / "state.pt").exists() else None
    if ms:
        a.resume_epoch = 0
    ck = str(mid / "lora") if ms else (str(out / f"epoch{a.resume_epoch}") if a.resume_epoch else None)
    lm, inner, head = build(a.base, len(classes), ck, train=True, letter_ids=letters)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if os.environ.get("CRITIC_MEMFRAC"):   # 给 Triton 自动调优 / 加载内核留显存（它不走 PyTorch 的分配器）
        torch.cuda.set_per_process_memory_fraction(float(os.environ["CRITIC_MEMFRAC"]))
    lm.enable_input_require_grads()
    lm.train()
    if a.check_groups:
        check_groups(lm, inner, head, data, a.check_groups)
        return
    units = units_of(data, bool(a.group_prefix))
    if a.group_prefix:
        print(f"GROUPED units {len(units)} (groups {sum(len(u) > 1 for u in units)}, trajectories {len(data)})", flush=True)
    lora = [p for p in lm.parameters() if p.requires_grad]
    groups = [{"params": lora, "lr": a.lr}] + ([{"params": list(head.parameters()), "lr": a.head_lr}] if list(head.parameters()) else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    total = math.ceil(len(units) / a.accum) * a.epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    wt = torch.tensor(w, device="cuda")
    step, t0 = 0, time.time()
    if ms:
        opt.load_state_dict(ms["opt"])
        sched.load_state_dict(ms["sched"])
        if ms.get("head") is not None:
            head.load_state_dict(ms["head"])
        step = ms["step"]
        print(f"RESUME_MID step {step} ep {ms['ep']} next_b {ms['b']}", flush=True)

    def save_mid(ep, b_next, order):   # 先写临时目录再改名，中途断掉也不会留下半个检查点
        import shutil
        tmp = out / "mid.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        lm.save_pretrained(str(tmp / "lora"))
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "head": head.state_dict() if list(head.parameters()) else None,
                    "step": step, "ep": ep, "b": b_next, "order": order, "py_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, tmp / "state.pt")
        shutil.rmtree(mid, ignore_errors=True)
        tmp.rename(mid)
        print(f"MID saved step {step}", flush=True)
    memlog = [int(os.environ.get("CRITIC_MEMLOG", "0"))]
    maxbr = int(os.environ.get("CRITIC_MAXBRANCH", "2048"))
    import contextlib
    hid = inner.config.hidden_size

    def _pack(t):   # 只搬隐藏状态那种 [.., hidden] 的大连续张量；掩码等别的张量布局（步长）有讲究，留在卡上
        if t.is_cuda and t.dim() >= 2 and t.shape[-1] == hid and t.numel() >= (1 << 20) and t.is_contiguous():
            c = torch.empty(t.size(), dtype=t.dtype, pin_memory=True)
            c.copy_(t)
            return (t.device, c)
        return t

    def _unpack(p):
        return p[1].to(p[0], non_blocking=True) if isinstance(p, tuple) else p
    offload = (lambda: torch.autograd.graph.saved_tensors_hooks(_pack, _unpack)) if os.environ.get("CRITIC_OFFLOAD") else contextlib.nullcontext
    for ep in range(a.epochs):
        order = list(range(len(units)))
        random.shuffle(order)
        stress = int(os.environ.get("CRITIC_STRESS", "0"))   # 排查用：最长的 N 个单位先跑，跑完就退出
        if stress:   # 最长的 N 个 + 走共享前缀里分支最长的 N 个
            def _br(u):
                exs = [data[i] for i in units[u]]
                if len(exs) < 2:
                    return -1
                L = group_prefix(exs)
                b = max(len(e["ids"]) for e in exs) - L
                return b if L >= 256 and b <= maxbr else -1
            by_len = sorted(order, key=lambda u: -max(len(data[i]["ids"]) for i in units[u]))[:stress]
            by_br = [u for u in sorted(order, key=lambda u: -_br(u)) if u not in by_len][:stress]
            print("STRESS branch lens", [_br(u) for u in by_br[:8]], flush=True)
            order = by_len + by_br
        b0 = 0
        if ms and ep < ms["ep"]:   # 中间检查点之前的轮：调度和步数已从检查点恢复，只消耗这一轮的打乱（上面已做）
            continue
        if ms and ep == ms["ep"]:
            order, b0 = ms["order"], ms["b"]
            random.setstate(ms["py_rng"])
            torch.set_rng_state(ms["torch_rng"])
            torch.cuda.set_rng_state(ms["cuda_rng"])
        if ep < a.resume_epoch:   # 已训完的轮：只把步数和学习率调度往前推
            for _ in range(0, len(order), a.accum):
                sched.step()
                step += 1
            print(f"RESUME skip epoch {ep + 1} -> step {step}", flush=True)
            continue
        for b in range(b0, len(order), a.accum):
            chunk = [[data[i] for i in units[u]] for u in order[b:b + a.accum]]
            n_lab = sum(len(ex["lab"]) for exs in chunk for ex in exs)
            tot = 0.0
            for exs in chunk:
                L = group_prefix(exs) if len(exs) > 1 else 0
                if max(len(e["ids"]) for e in exs) - L > maxbr:   # 分支不走梯度检查点，太长显存扛不住：退回逐条整算
                    L = 0
                it = forward_group(lm, inner, head, exs, L) if L >= 256 else ((ex, forward(inner, head, ex["ids"], ex["pos"])) for ex in exs)
                it = iter(it)
                while True:
                    with offload():   # 前向保存的张量（检查点各层输入）放 CPU，反向时取回；反向本身不在里面，重算的中间量留在卡上
                        nx = next(it, None)
                    if nx is None:
                        break
                    ex, logits = nx
                    loss = torch.nn.functional.cross_entropy(logits, torch.tensor(ex["lab"], device="cuda"), weight=wt, reduction="sum") / n_lab
                    loss.backward()
                    tot += loss.item()
                    del nx, logits, loss
                del it
                if memlog and memlog[0] > 0:   # 前若干个训练单位逐个报显存峰值（排查用）
                    memlog[0] -= 1
                    print(f"MEMLOG unit n={len(exs)} len={max(len(e['ids']) for e in exs)} L={L} peak {torch.cuda.max_memory_allocated() / 2**30:.1f}G now {torch.cuda.memory_allocated() / 2**30:.2f}G", flush=True)
                    torch.cuda.reset_peak_memory_stats()
            gn = torch.nn.utils.clip_grad_norm_(lora + list(head.parameters()), 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if stress and b + a.accum >= len(order):
                print(f"STRESS_OK units {len(order)} peak {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
                return
            if step % 5 == 0 or step == 1 or os.environ.get("CRITIC_LOGALL"):
                print(f"step {step}/{total} ep {ep} loss {tot:.4f} gn {gn:.2f} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
            if a.save_every and step % a.save_every == 0 and b + a.accum < len(order):   # 一轮的最后一步不存，轮末另有 epoch 检查点
                save_mid(ep, b + a.accum, order)
                if int(os.environ.get("CRITIC_STOP_AT", "0")) == step:   # 测试续训用：存完就退出
                    return
            if a.eval_every and step % a.eval_every == 0:
                lm.eval()
                m = metrics(evaluate(inner, head, dev, classes, reward), classes)
                lm.train()
                print(f"DEV step {step} {json.dumps(m, ensure_ascii=False)}", flush=True)
        d = out / f"epoch{ep + 1}"
        lm.save_pretrained(str(d))
        if a.head == "linear":
            torch.save(head.state_dict(), d / "head.pt")
        lm.eval()
        m = metrics(evaluate(inner, head, dev, classes, reward), classes)
        lm.train()
        print(f"EPOCH {ep + 1} saved -> {d}; dev {json.dumps(m, ensure_ascii=False)}", flush=True)
    lm.save_pretrained(str(out))
    if a.head == "linear":
        torch.save(head.state_dict(), out / "head.pt")
    import shutil
    shutil.rmtree(mid, ignore_errors=True)   # 训完中间检查点就没用了
    (out / "critic_manifest.json").write_text(json.dumps({**vars(a), "classes": classes, "head": a.head, "query": QUERY if a.head == "lm" else None, "reward": reward, "train_traj": len(data),
                                                          "labels": {classes[k]: v for k, v in cnt.items()}, "weights": w, "steps": step}, indent=1), encoding="utf-8")
    print("CRITIC_DONE", a.task, out, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
