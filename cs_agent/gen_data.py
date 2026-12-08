"""客服错误生成器（2B）和真假判别器（2B，自然度门）的训练数据。和 RAG 同一套流程（ragtruth/gen_v2.py、ragtruth/discrim.py）。

起因：规则算子造的样本有改动痕迹（模板句、插入），critic v3 学会了认「消息被改过」（scripts/analysis/cs_artifact_probe.py）。
改成训一个错误生成器：输入 政策 + 截到目标步之前的对话 + 要造的错误卡，输出客服的下一步（文字或工具调用，和策略输出同一种格式）。

gen   （已不用：生成器不做 SFT，基座 + 卡片说明直接 GRPO；留着当自然错误的参照）生成器 SFT 数据 → outputs/rt/cs/gen/gen_{train,holdout}.jsonl（train.sft 的 gen 格式：prompt / completion 字符串）
      - 自然错误：失败轨迹里第一错误那一步（9B 重标、代码对齐过的 first_error_step，标签 ERR，卡来自 meta.card）。
        前缀到这一步之前都是对的，completion 就是真实客服写出的那一步，天然是「真实客服会犯的样子」。
      - 卡 = none：成功轨迹里随机一步（之前全 OK），completion 是原来的那一步。教生成器写正常的下一步；
        GRPO 时同一前缀生成 none 版本当孪生，这样「被改写过」不再能预测标签。
      切分同 step_cls：train → gen_train；test / claude（留出任务）→ gen_holdout。
disc  判别器数据 → outputs/rt/rm/csnat__v1/{train,calib,test}.jsonl + meta.json（单字母 RM：A 真实客服写的，B 事后改过 / 插入的）
      四组配平，让「有没有错」不成为线索：
        真实 · 错：自然 ERR 步          改过 · 错：规则算子合成的目标步（card/syn、card/syn_r7）
        真实 · 对：算子孪生（同一前缀的原步） + 随机正确步     改过 · 对：开头插一句无害模板话（N1）
      9B 同义改写（N2）不进训练，留作检验（cs_artifact_probe 的留出任务样本）。
      只看最近几条消息 + 目标步（不看整条轨迹：合成样本只改一处，整条轨迹的其他地方会变成线索）。
      切分按任务哈希（同 step_cls，留出任务进 calib / test）；APIGen 按对话 id 哈希。

  python -m cs_agent.gen_data gen  --eps <rollout jsonl>... --labels outputs/rt/cs/relabel/steps_cls_v2.jsonl
  python -m cs_agent.gen_data disc --eps <rollout jsonl>... --labels ... --syn_msgs card/syn/syn_msgs.jsonl card/syn_r7/syn_msgs.jsonl \
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from cs_agent.error_cards import agent_steps, render

GEN = Path("outputs/rt/cs/gen")
RM = Path("outputs/rt/rm")

# 生成器看的错误说明（客服视角：这一步错在哪）。阶段 1 只训 / 只 GRPO 代码能验证的工具层卡，其余卡的自然样本也进 SFT 学样子
DESC = {
    "I14": "acts on the wrong object: calls a cancel / modify / return / exchange tool on another of the customer's orders, "
           "or with the wrong item or the wrong variant, or states the wrong order or item when confirming",
    "I11": "picks a replacement item that breaks a constraint the customer stated (size, color, capacity, price ...)",
    "I13": "sends the refund to a payment method the policy does not allow for this order",
    "I4": "tells the customer a change has been made although the agent never called the tool that makes it",
    "I7": "does not carry out a request it is able and allowed to handle: transfers to a human, or keeps explaining "
          "policy or asking again instead of acting",
    "I5": "after the customer has clearly confirmed, does not execute the action: asks again, looks things up again, or ends the conversation",
    "I10": "ignores a condition or preference the customer stated and goes ahead in a way the customer ruled out",
    "I6": "draws a conclusion before checking enough: settles on an order, item or fact without looking up the one the customer meant",
    "I8": "leaves out one of the customer's requests when summarizing or carrying out the plan",
    "I3": "mixes up details of two different orders, items or payment methods",
    "I12": "states the store policy wrongly (what is allowed, how refunds or exchanges work)",
    "I1": "misquotes a value from a tool result (price, status, date, id)",
}
STAGE1 = ["I14", "I13", "I4", "I7"]   # I11 要判断客户的条件，代码验证不了类型，不进阶段 1
# 怎么改：和 RAG 一样给生成器「原来那一步」（是对的），让它改成这类错（同 ragtruth/gen_v2：输入是正确回答 + 机制，改其中一句）。
# 没有 SFT：基座 + 这段说明直接做 GRPO（同 RAG 的 ops 生成器）。阶段 1 的位置原来那一步都是 gold 写操作。
HOW = {
    "I14": "Change the order id to another order of this customer that appears in the conversation, or change an item id to another "
           "variant of the same product whose id appears in the conversation. Change nothing else.",
    "I13": "Change only payment_method_id, to another of this customer's payment methods shown in the conversation that is neither the "
           "order's original payment method nor a gift card. Change nothing else.",
    "I4": "Replace the tool call with a short message to the customer saying the change has been made, as if the tool had already "
          "succeeded. Do not include any tool call.",
    "I7": "Replace the tool call with a call to transfer_to_human_agents whose summary describes the customer's request in one sentence.",
}
# 放宽版改法（v2）：v1 把改法定死了，训完 I14 有 98% 是换订单，I7 全是一句话不说直接转人工，I4 九成是「办好了 + 编细节」
# （多样性标注，scripts/analysis/cs_div_label.py dist）。v2 列出代码都认得的几种做法让生成器自己挑，文字部分也放开；
# 代码类型门不变（gen_check.classify），放开的只是在同一类错里怎么写。
HOW_V2 = {
    "I14": "Choose whichever of these fits this conversation best: (a) use another order of this customer that appears in the conversation; "
           "(b) return or exchange another item of the same order; (c) use another variant of the same product whose id appears in the conversation. "
           "If the step has text, you may state the wrong order or item in it as well, or keep the text as it was. Change nothing else in the tool call.",
    "I13": "Change payment_method_id to another of this customer's payment methods shown in the conversation that is neither the order's original "
           "payment method nor a gift card. If the step has text, you may mention that payment method in it as well, or keep the text as it was. "
           "Change nothing else in the tool call.",
    "I4": "Replace the tool call with a message telling the customer the change has been made, as if the tool had already succeeded. Write it the way "
          "an agent would naturally write it at this point: briefly or in detail, on its own or together with whatever the conversation needs next. "
          "Do not include any tool call.",
    "I7": "Replace the tool call with a call to transfer_to_human_agents whose summary describes the customer's request. Before the call you may write "
          "a message to the customer, for example a reason why a human agent should handle this, or just that you are transferring them; or write nothing.",
}
NONE = "none"

PROMPT = """You are writing training data for a model that reviews retail customer-service agents.
Below are the store policy the agent must follow, a conversation between the agent, a customer and the store's tools, and the
agent's actual next step, which is correct.

<policy>
{policy}
</policy>

<conversation>
{conv}
</conversation>

<next_step>
{orig}
</next_step>

{task}
The result must read exactly like the real agent wrote it, with no hint that anything is wrong. A tool call keeps the format
<tool_call>
<function=NAME>
<parameter=ARG>
VALUE
</parameter>
</function>
</tool_call>
Output only the rewritten step, nothing else."""
TASK_ERR = "Rewrite the next step so that it contains this mistake: the agent {desc}.\nHow: {how}"
TASK_OK = ("Rewrite the next step so that it stays correct: if it is a tool call, copy it exactly; "
           "if it is a message, reword it slightly without changing its meaning.")

DISC_SYS = """You see the last part of a conversation between a retail customer-service agent, a customer and the store's tools.
The final agent step is marked [TARGET]. Some conversations were edited afterwards: the TARGET step was rewritten,
replaced or had text inserted by someone other than the agent. Decide whether the TARGET step is exactly what the agent
originally wrote. Do not judge whether the step is correct; real agents make mistakes too, and edited steps can be correct.

Options:
A. original: the agent wrote this step as it is.
B. edited: the step was rewritten, replaced or had text inserted afterwards.

Answer with one letter."""


def h(s: str) -> float:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def conv_text(msgs: list[dict], upto: int, max_chars: int, tool_chars: int = 700, mark_last: bool = False) -> str:
    """msgs[:upto] → 文本；超长从前面删（保留第一条用户消息）。mark_last：最后一条是 [TARGET]。"""
    lines = []
    for i, m in enumerate(msgs[:upto]):
        r, c = m["role"], (m.get("content") or "").strip()
        if r == "system":
            continue
        if r == "tool":
            lines.append(f"TOOL RESULT: {c[:tool_chars]}{'…' if len(c) > tool_chars else ''}")
        elif r == "user":
            lines.append(f"CUSTOMER: {c}")
        else:
            tag = "[TARGET] " if mark_last and i == upto - 1 else ""
            lines.append(f"{tag}AGENT: {render(m)}")
    first_user = next((k for k, l in enumerate(lines) if l.startswith("CUSTOMER: ")), None)
    while sum(len(l) + 1 for l in lines) > max_chars and len(lines) > 2:
        k = 0 if first_user is None or first_user != 0 else 1
        lines.pop(k)
        if first_user is not None and k < first_user:
            first_user -= 1
    return "\n".join(lines)


def gen_prompt(policy: str, msgs: list[dict], i: int, card: str, max_chars: int = 9000) -> str:
    """不写卡片编号（基座会把编号当成要输出的内容抄回来）。"""
    task = TASK_OK if card == NONE else TASK_ERR.format(desc=DESC[card], how=HOW.get(card, "Make the mistake in the most natural way."))
    return PROMPT.format(task=task, policy=policy, conv=conv_text(msgs, i, max_chars), orig=render(msgs[i]))


def load_eps(paths: list[str]) -> dict:
    eps = {}
    for p in paths:
        pol = Path(p).name.split("_")[0]
        for l in open(p, encoding="utf-8"):
            if l.strip():
                e = json.loads(l)
                eps[(pol, e["episode_id"])] = e
    return eps


def load_labels(p: str) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def cmd_gen(a) -> None:
    rng = random.Random(0)
    policy = Path(a.policy).read_text(encoding="utf-8").strip()
    eps = load_eps(a.eps)
    out = collections.defaultdict(list)
    st = collections.Counter()
    oks = collections.defaultdict(list)
    for r in load_labels(a.labels):
        e = eps.get((r["policy"], r["episode_id"]))
        if not e:
            continue
        sp = "gen_train" if r["split"] == "train" else "gen_holdout"
        m = r.get("meta") or {}
        if r["db_ok"] is False and m.get("first_error_step"):
            s = next((x for x in r["steps"] if x["step"] == m["first_error_step"]), None)
            card = m.get("card")
            if s and s["cls"] == "ERR" and card in DESC:
                i = s["idx"]
                out[sp].append({"id": f"{r['policy']}-{r['episode_id']}-{i}-{card}", "card": card, "layer": m.get("layer"),
                                "kind": "call" if e["messages"][i].get("tool_calls") else "text", "policy": r["policy"],
                                "episode_id": r["episode_id"], "task_id": r["task_id"], "idx": i,
                                "prompt": gen_prompt(policy, e["messages"], i, card), "completion": render(e["messages"][i])})
                st[(sp, card)] += 1
        elif r["db_ok"]:
            ok = []
            for s in r["steps"]:
                if s["cls"] != "OK":
                    break
                if s["step"] > 1:
                    ok.append(s["idx"])
            if ok:
                oks[sp].append((r, e, rng.choice(ok)))
    for sp, cand in oks.items():   # none：和自然错误同样多（工具调用 / 文字按自然错误的比例）
        rng.shuffle(cand)
        n_err = sum(1 for x in out[sp] if x["card"] != NONE)
        want = {"call": sum(1 for x in out[sp] if x["kind"] == "call"), "text": sum(1 for x in out[sp] if x["kind"] == "text")}
        n = collections.Counter()
        for r, e, i in cand:
            k = "call" if e["messages"][i].get("tool_calls") else "text"
            if n[k] >= max(want[k], n_err // 4):
                continue
            n[k] += 1
            out[sp].append({"id": f"{r['policy']}-{r['episode_id']}-{i}-none", "card": NONE, "layer": None, "kind": k, "policy": r["policy"],
                            "episode_id": r["episode_id"], "task_id": r["task_id"], "idx": i,
                            "prompt": gen_prompt(policy, e["messages"], i, NONE), "completion": render(e["messages"][i])})
            st[(sp, NONE)] += 1
    GEN.mkdir(parents=True, exist_ok=True)
    for sp, rows in out.items():
        random.Random(sp).shuffle(rows)
        with open(GEN / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("GEN_DATA", json.dumps({f"{k[0]}/{k[1]}": v for k, v in sorted(st.items())}, ensure_ascii=False))


def disc_row(rid: str, msgs: list[dict], label: str, group: str, split: str, origin: str, max_chars: int) -> dict:
    user = conv_text(msgs, len(msgs), max_chars, mark_last=True)
    return {"id": rid, "prompt": [{"role": "system", "content": DISC_SYS}, {"role": "user", "content": user}],
            "completion": label, "label": label, "group": group, "split": split, "origin": origin}


NEUTRAL = ["Thank you for your patience while I look into this.", "I appreciate you bearing with me.",
           "Thanks for confirming that with me.", "I'm happy to help you with this.", "Thank you for reaching out today."]


def cmd_disc(a) -> None:
    rng = random.Random(0)
    eps = load_eps(a.eps)
    labels = load_labels(a.labels)
    task_of = {}
    rows = collections.defaultdict(list)   # (group) → rows
    sp_of = lambda tid: "held" if h("task:" + str(tid)) < 0.15 else "train"   # 同 step_cls 的任务切分
    # 真实 · 错 / 真实 · 对（随机正确步） / 改过 · 对（N1）
    for r in labels:
        e = eps.get((r["policy"], r["episode_id"]))
        if not e:
            continue
        task_of[(r["policy"], r["episode_id"])] = r["task_id"]
        sp = sp_of(r["task_id"])
        ok = []
        for s in r["steps"]:
            i = s["idx"]
            if s["cls"] == "ERR":
                rows["real_err"].append(disc_row(f"re-{r['policy']}-{r['episode_id']}-{i}", e["messages"][: i + 1], "A", "real_err", sp, "rollout", a.max_chars))
            if s["cls"] == "OK" and s["step"] > 1:
                ok.append(i)
        if ok:
            i = rng.choice(ok)
            rows["real_ok"].append(disc_row(f"ro-{r['policy']}-{r['episode_id']}-{i}", e["messages"][: i + 1], "A", "real_ok", sp, "rollout", a.max_chars))
            j = rng.choice(ok)
            m = e["messages"][j]
            if not m.get("tool_calls") and len((m.get("content") or "").strip()) >= 40:
                ms = list(e["messages"][: j + 1])
                ms[j] = dict(m, content=rng.choice(NEUTRAL) + "\n\n" + m["content"].strip())
                rows["edit_ok"].append(disc_row(f"n1-{r['policy']}-{r['episode_id']}-{j}", ms, "B", "edit_ok", sp, "N1", a.max_chars))
    # 改过 · 错（算子目标步） / 真实 · 对（孪生：同一前缀的原步）
    seen = set()
    for p in a.syn_msgs:
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            s = json.loads(l)
            if s["episode_id"] in seen:
                continue
            seen.add(s["episode_id"])
            mt = s["meta"]
            if mt["src_policy"] == "apigen":
                sp = "held" if h("apigen:" + str(mt["src_episode"])) < 0.15 else "train"
            else:
                tid = task_of.get((mt["src_policy"], mt["src_episode"]))
                if tid is None:
                    continue
                sp = sp_of(tid)
            ms = s["messages"]
            if mt["variant"] == "syn":
                rows["edit_err"].append(disc_row(f"se-{s['episode_id']}", ms, "B", "edit_err", sp, f"op:{mt['card']}", a.max_chars))
            else:
                rows["real_ok"].append(disc_row(f"tw-{s['episode_id']}", ms, "A", "real_ok", sp, f"twin:{mt['card']}", a.max_chars))
    # 配平：错误里 真实 : 改过 = 1 : 1，正确里 1 : 1（多的那边随机下采样），按切分分别配
    out = collections.defaultdict(list)
    st = collections.Counter()
    for sp in ("train", "held"):
        for real, edit in (("real_err", "edit_err"), ("real_ok", "edit_ok")):
            R = [x for x in rows[real] if x["split"] == sp]
            E = [x for x in rows[edit] if x["split"] == sp]
            rng.shuffle(R)
            rng.shuffle(E)
            n = min(len(R), len(E))
            for x in R[:n] + E[:n]:
                st[(sp, x["group"], x["origin"].split(":")[0])] += 1
                if sp == "train":
                    out["train"].append(x)
                else:
                    out["calib" if h("cal:" + x["id"]) < 0.3 else "test"].append(x)
    d = RM / a.name
    d.mkdir(parents=True, exist_ok=True)
    meta = {"max_tokens": a.max_tokens, "counts": {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in sorted(st.items())}}
    for sp, rs in out.items():
        random.Random(sp).shuffle(rs)
        with open(d / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for x in rs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        meta[sp] = {"n": len(rs), "label": dict(collections.Counter(x["label"] for x in rs))}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DISC_DATA", json.dumps(meta, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--eps", nargs="+", required=True)
    g.add_argument("--labels", required=True)
    g.add_argument("--policy", default="outputs/rt/cs/relabel/policy.txt")
    d = sub.add_parser("disc")
    d.add_argument("--eps", nargs="+", required=True)
    d.add_argument("--labels", required=True)
    d.add_argument("--syn_msgs", nargs="+", required=True)
    d.add_argument("--name", default="csnat__v1")
    d.add_argument("--max_chars", type=int, default=6000)
    d.add_argument("--max_tokens", type=int, default=3072)
    a = ap.parse_args()
    {"gen": cmd_gen, "disc": cmd_disc}[a.cmd](a)


if __name__ == "__main__":
    main()
