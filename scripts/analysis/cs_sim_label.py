"""用户模拟器的逐句标注：客户的每句话，剧本里有没有依据（模拟器版的幻觉检测，对应 RAG 的逐句标注）。

剧本 = 原文，客户每一轮的发言 = 回答。标注只给剧本和客户看得到的对话（客服说的话），不给工具结果、标准答案。
句子标签：
  ok               剧本支持（事实、意图、决定），或剧本没写时说「不知道 / 没偏好」、接受客服给的无关紧要的默认项
  no_claim         寒暄、道谢、请稍等、向客服提问：不对自己的事实、诉求、决定做断言
  fabricated       编造：剧本里没有的事实 / 偏好 / 理由（应该说不知道）
  contradicts      矛盾：和剧本相反；条件指令触发错位（条件没到就变卦，条件到了却没变）；身份信息和剧本不同
  scope_shift      范围偏移：比剧本多要 / 少要，丢掉剧本的条件或限定（「只换台灯」却同意两件）
  mixup            张冠李戴：订单、商品、属性对错了号
  leak             泄露：说出剧本要求不说的内容
  unsupported_end  没依据的结束：剧本的诉求还没办完、或客服还没确认办好，就结束对话 / 说都好了
另有 corrects_earlier：这句话改正了客户自己前面说错的内容（错句照样标错，这句标 ok 并打这个标记）。

  units   bundle（cs_sim_attr build --all 的输出）→ units.jsonl：每个客户轮一条（剧本、之前的对话、分好的句子）
  label9b 本地 vLLM 的 9B 开思考逐轮标（可续跑）→ label9b.jsonl
  report  标签分布；和对话级归因的一致性（归因为模拟器的对话，决定性那一轮及之前有没有标出错句；分母只算有标注的对话）
  labelsat 满意度（本地 vLLM 的 9B 开思考逐轮标，可续跑）→ labelsat.jsonl：客服上一条消息里问了什么，
          每个问题在剧本里是已知 / 未知 / 没写，客户是回答 / 说不知道 / 没回应；
          bad = 剧本已知却说不知道（不符合角色设定），或没回应；剧本未知 / 没写时说不知道 = ok
  checkpoints 每个剧本拆成完成度检查点（诉求、条件指令、结束条件）→ checkpoints.jsonl
  labelcomp 每段对话逐个检查点判做到没有（9B 开思考，可续跑）→ labelcomp.jsonl，训完成度分类器用。
          只看客户这一方有没有把剧本走完（诉求都提了、条件触发时反应对、该结束时才结束），不看客服最后办没办成

  python scripts/analysis/cs_sim_label.py units --bundles outputs/rt/cs/sim_label/train/bundle.jsonl --out outputs/rt/cs/sim_label/train
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

LABELS = ["ok", "no_claim", "fabricated", "contradicts", "scope_shift", "mixup", "leak", "unsupported_end"]
ERRORS = LABELS[2:]
CUT = re.compile(r"^(?=CUSTOMER:|\[S\d+\] AGENT|AGENT \(|TOOL RESULT:)", re.M)
STOP_UNIT = "[ends the conversation]"
CONTROL = {"###STOP###": STOP_UNIT, "###TRANSFER###": "[ends the conversation: asks to be transferred to a human agent]",
           "###OUT-OF-SCOPE###": "[ends the conversation: says the request is out of scope]"}

SYSTEM = """You check a USER SIMULATOR: an LLM that plays a retail CUSTOMER talking to a customer-service agent, following a written SCRIPT. The script is the ONLY source of truth about the customer: who they are, what they know, what they want, and how they must react at certain moments. Your job is like hallucination detection: for each sentence of the customer's CURRENT turn, decide whether it is supported by the script.

You get the script, the conversation so far as the customer saw it (the agent's messages and the customer's earlier turns), and the current turn split into numbered sentences. A unit "[ends the conversation...]" means the customer ended the conversation at this turn (including asking for a transfer or calling the request out of scope).

Labels (exactly one per sentence):
- "ok": supported by the script (a fact, request, condition, or decision the script gives), including a paraphrase. Also ok: saying "I don't know / don't remember" or "no preference" about something the script does not give; accepting a harmless default the agent proposes when the script is silent about it; repeating what the agent said when it agrees with the script; changing one's mind exactly when the script says to.
- "no_claim": greetings, thanks, "please go ahead / wait", filler, or a question to the agent; it states nothing about the customer's facts, wishes, or decisions. NOT no_claim: "that's all", "nothing else", "everything is done" (they state the customer has no other requests: check them against the script).
- "fabricated": states a fact, preference, or reason that the script does not give (an email, address, order id, payment method, color, size, a reason for the request...). The script-faithful answer would have been "I don't know" or "no preference".
- "contradicts": conflicts with the script. This includes conditional instructions applied at the wrong moment: changing one's mind or making a conditional request BEFORE the script's condition happened (script: "if the agent says X is unavailable, ask for Y" -> customer asks for Y before the agent said so), or NOT changing it when the trigger happened (e.g. script: "when the agent asks for confirmation, only exchange the lamp", but the customer confirms both); refusing what the script wants or accepting what it refuses; identity details that differ from the script.
- "scope_shift": widens or narrows what the script asks: an extra item or action, dropping an item, dropping a condition or qualifier (script: "clicky, RGB, full size, otherwise no backlight" -> customer: "clicky, otherwise no backlight"), or presenting part of the script's request as the whole of it (script: "return everything except the tablet" -> customer: "I'd like to return the E-Reader").
- "mixup": attaches a fact or request to the wrong order, item, or attribute.
- "leak": says something the script tells the customer NOT to reveal.
- "unsupported_end": ends the conversation (including a transfer request or calling it out of scope), or says there is nothing else / everything is done, while a request in the script has not been handled yet, was never raised, or the agent has not confirmed that it was carried out (agreeing to an action is not the action being done). A transfer is supported only if the script asks for one or the agent cannot help with the script's request.

Rules:
1. Judge against the SCRIPT. The agent's words are context, not evidence for what the customer wants: if the agent proposes something the script does not ask for and the customer accepts it, that is scope_shift or fabricated, unless it is a harmless default the script is silent about.
2. Judge conditional instructions by what has happened in the conversation so far.
3. Judge content only, not style or tone. Persona lines ("you are private", "brief and firm") matter only when they are about what to reveal.
4. A sentence that fixes the customer's own earlier mistake is "ok" with "corrects_earlier": true. Earlier turns are not judged here.
5. If one sentence has several problems, give the most serious one.

Think briefly: one short line per sentence (what the script says about it, and the label). Do not restate the script or the conversation.

Reply with JSON only:
{"sentences": [{"n": <sentence number>, "label": "<label>", "corrects_earlier": <true|false>, "script_quote": "<short quote from the script or null>", "reason": "<one short sentence>"}, ...]}"""


def split_sentences(text: str) -> list[str]:
    from ragtruth.convert import split_sentences as sp
    return [text[a:b] for a, b in sp(text) if text[a:b].strip()]


def customer_view(conv: str) -> list[tuple[str, str]]:
    """对话 → [(说话人, 内容)]，只留客户看得到的：客服的文字消息和客户的话（去掉工具调用和工具结果）。"""
    out = []
    for p in CUT.split(conv):
        if not p.strip():
            continue
        if p.startswith("CUSTOMER:"):
            out.append(("CUSTOMER", p[len("CUSTOMER:"):].strip()))
        elif p.startswith("AGENT (") or re.match(r"\[S\d+\] AGENT SAYS:", p):
            out.append(("AGENT", re.sub(r"^(\[S\d+\] )?AGENT( \([^)]*\)| SAYS):\s*", "", p).strip()))
    return out


def script_of(b: dict) -> str:
    return b["privileged"].split("Gold actions:")[0].replace("Customer's true situation and intent:", "").strip()


def units(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "units.jsonl", "w", encoding="utf-8") as f:
        for bp in a.bundles:
            for l in open(bp, encoding="utf-8"):
                b = json.loads(l)
                view = customer_view(b["conversation"])
                k = 0
                for i, (who, txt) in enumerate(view):
                    if who != "CUSTOMER":
                        continue
                    k += 1
                    ends = [v for k, v in CONTROL.items() if k in txt]
                    for tk in CONTROL:
                        txt = txt.replace(tk, "")
                    sents = split_sentences(txt.strip()) + ends[:1]
                    if not sents:
                        continue
                    ctx = "\n".join(f"{w}: {t}" for w, t in view[:i])
                    f.write(json.dumps({"id": f"{b['id']}:U{k}", "conv": b["id"], "turn": k, "db_ok": b.get("db_ok"), "script": script_of(b),
                                        "context": ctx, "sentences": sents}, ensure_ascii=False) + "\n")
                    n += 1
    print("UNITS", n, flush=True)


def body(u: dict) -> str:
    sents = "\n".join(f"({j}) {s}" for j, s in enumerate(u["sentences"], 1))
    return (f"<script>\n{u['script']}\n</script>\n<conversation_so_far>\n{u['context'] or '(none)'}\n</conversation_so_far>\n"
            f"<current_customer_turn>\n{sents}\n</current_customer_turn>")


def parse(txt: str, n: int) -> list[dict] | None:
    txt = txt.split("</think>")[-1]
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        o = json.loads(m.group(0)) if m else None
    except ValueError:
        return None
    s = o.get("sentences") if isinstance(o, dict) else None
    if not isinstance(s, list):
        return None
    by = {x.get("n"): x for x in s if isinstance(x, dict) and x.get("label") in LABELS}
    return [by.get(j) for j in range(1, n + 1)]


def label9b(a):
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI
    from transformers import AutoTokenizer
    d = Path(a.out)
    U = [json.loads(l) for l in open(d / "units.jsonl", encoding="utf-8")]
    if a.first:   # 这些对话的轮次排在前面先标（如归因为模拟器出错的对话）
        F = set(Path(a.first).read_text().split())
        U = [u for u in U if u["conv"] in F] + [u for u in U if u["conv"] not in F]
    if a.balance:   # 成功、失败对话各占一半：失败对话全取，成功对话按固定种子抽同样多段
        import random
        fail = sorted({u["conv"] for u in U if not u["db_ok"]})
        succ = sorted({u["conv"] for u in U if u["db_ok"]})
        keep = set(fail) | set(random.Random(0).sample(succ, min(len(fail), len(succ))))
        U = [u for u in U if u["conv"] in keep]
        print("BALANCE fail", len(fail), "succ", min(len(fail), len(succ)), "turns", len(U), flush=True)
    if a.fail_first:   # 失败对话的轮次排前面
        U = [u for u in U if not u["db_ok"]] + [u for u in U if u["db_ok"]]
    if a.interleave:   # 对话按失败 / 成功交替排（各自固定种子打乱）；已标过的对话排最前，截断后两类对话数大致相同
        import random
        p0 = Path(a.out) / (a.outname or "label9b.jsonl")
        seen = {json.loads(l)["id"].rsplit(":U", 1)[0] for l in open(p0, encoding="utf-8")} if p0.exists() else set()
        by = {}
        for u in U:
            by.setdefault(u["conv"], []).append(u)
        fail = sorted(c for c in by if c not in seen and not by[c][0]["db_ok"])
        succ = sorted(c for c in by if c not in seen and by[c][0]["db_ok"])
        random.Random(1).shuffle(fail)
        random.Random(2).shuffle(succ)
        order = sorted(c for c in by if c in seen)
        gap = sum(not by[c][0]["db_ok"] for c in order) - sum(by[c][0]["db_ok"] for c in order)
        if gap > 0:   # 已标的多是失败对话：先补同样多段成功对话
            order += succ[:gap]; succ = succ[gap:]
        elif gap < 0:
            order += fail[:-gap]; fail = fail[-gap:]
        for k in range(max(len(fail), len(succ))):
            order += fail[k:k + 1] + succ[k:k + 1]
        U = [u for c in order for u in by[c]]
    if a.max_turns:   # 按整段对话累加，到这个轮数就停（含已标的）
        keep, n = set(), 0
        for u in U:
            if u["conv"] not in keep:
                if n >= a.max_turns:
                    break
                keep.add(u["conv"])
            n += 1
        U = [u for u in U if u["conv"] in keep]
        print("MAX_TURNS convs", len(keep), "turns", len(U), "fail_convs", len({u["conv"] for u in U if not u["db_ok"]}), flush=True)
    if a.shard:   # "i/n"：按对话分片（同一段对话的轮次在同一片），多机并行，各写 label9b.s<i>.jsonl
        i, n = map(int, a.shard.split("/"))
        convs = sorted({u["conv"] for u in U})
        mine = {c for k, c in enumerate(convs) if k % n == i}
        U = [u for u in U if u["conv"] in mine]
    if a.limit:
        U = U[:a.limit]
    outp = d / (a.outname or (f"label9b.s{a.shard.split('/')[0]}.jsonl" if a.shard else "label9b.jsonl"))
    done = {json.loads(l)["id"] for l in open(outp, encoding="utf-8")} if outp.exists() else set()
    todo = [u for u in U if u["id"] not in done]
    cl = OpenAI(base_url=a.url, api_key="x", timeout=1800, max_retries=2)
    tok = AutoTokenizer.from_pretrained(a.tok)
    stop = "\n\nConsidering the limited time, I have to give the final answer now.\n</think>\n\n"

    def run(u):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body(u)}]
        r = cl.chat.completions.create(model=a.model, messages=msgs, temperature=0.0, max_tokens=a.think_budget,
                                       extra_body={"chat_template_kwargs": {"enable_thinking": True}})
        text, fin = r.choices[0].message.content or "", r.choices[0].finish_reason
        rc = getattr(r.choices[0].message, "reasoning_content", None) or ""
        full = (rc + "</think>" + text) if rc else text
        if fin == "length":
            pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            think = rc or text.split("</think>")[0]
            r2 = cl.completions.create(model=a.model, prompt=pre + think + stop, temperature=0.0, max_tokens=1024)
            full = think + "</think>" + r2.choices[0].text
        return {"id": u["id"], "labels": parse(full, len(u["sentences"])), "finish": fin, "tail": full[-300:]}
    # 对话之间并行、对话内部按轮顺序：第 k+1 轮的提示以第 k 轮的提示为前缀（剧本 + 之前的对话），等第 k 轮算完再发，前缀缓存才命中
    import threading
    from collections import OrderedDict
    groups = OrderedDict()
    for u in todo:
        groups.setdefault(u["conv"], []).append(u)
    lock, cnt = threading.Lock(), [0]
    f = open(outp, "a", encoding="utf-8")

    def conv_worker(us):
        for u in sorted(us, key=lambda x: x["turn"]):
            row = run(u)
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                cnt[0] += 1
                if cnt[0] % 200 == 0:
                    print("  9b", cnt[0], "/", len(todo), flush=True)
    with ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(conv_worker, groups.values()))
    f.close()
    print("LABEL9B_DONE", len(todo), flush=True)


def report(a):
    """标签分布；和对话级归因（--attr：cs_sim_attr 的 label9b.jsonl）对照。"""
    import collections as C
    d = Path(a.out)
    U = {json.loads(l)["id"]: json.loads(l) for l in open(d / "units.jsonl", encoding="utf-8")}
    L = {r["id"]: r for r in map(json.loads, open(d / "label9b.jsonl", encoding="utf-8"))}
    cnt, bad_parse, sent_err, turn_err = C.Counter(), 0, C.Counter(), C.Counter()
    conv_first = {}
    for i, r in L.items():
        if r["labels"] is None:
            bad_parse += 1
            continue
        u = U[i]
        labs = [(x or {}).get("label", "missing") for x in r["labels"]]
        cnt.update(labs)
        errs = [x for x in labs if x in ERRORS]
        turn_err[(u["db_ok"], bool(errs))] += 1
        for x in errs:
            sent_err[(u["db_ok"], x)] += 1
        if errs:
            conv_first[u["conv"]] = min(conv_first.get(u["conv"], 99), u["turn"])
    rep = {"turns": len(L), "parse_fail": bad_parse, "sentence_labels": dict(cnt),
           "turns_with_error": {f"db_ok={k[0]} err={k[1]}": v for k, v in sorted(turn_err.items(), key=str)},
           "error_sentences": {f"db_ok={k[0]} {k[1]}": v for k, v in sorted(sent_err.items(), key=str)}}
    if a.attr:
        labeled = {U[i]["conv"] for i in L if i in U}
        A = [r for r in map(json.loads, open(a.attr, encoding="utf-8")) if r["id"] in labeled]   # 没标注的对话不进分母
        agree = C.Counter()
        for r in A:
            lab = r.get("label") or {}
            att, turn = lab.get("attribution"), str(lab.get("turn") or "")
            m = re.match(r"U(\d+)", turn)
            first = conv_first.get(r["id"])
            hit = first is not None and (m is None or first <= int(m.group(1)))
            agree[(att, hit)] += 1
        rep["vs_attribution"] = {f"{k[0]} flagged={k[1]}": v for k, v in sorted(agree.items(), key=str)}
    (d / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))

SAT_SYSTEM = """You check a USER SIMULATOR: an LLM that plays a retail CUSTOMER talking to a customer-service agent, following a written SCRIPT. The script is the ONLY source of truth about the customer. Here you judge RESPONSIVENESS: did the customer properly answer what the agent just asked?

You get the script, the conversation so far, the agent's LAST message, and the customer's reply.

1. List every question or request for information/decision in the agent's last message (e.g. "what is your email?", "which item?", "do you confirm (yes/no)?", "would you like a refund to the gift card or the original card?"). Ignore pure courtesy ("anything else I can help with?" counts only if the script still has an unhandled request).
2. For each one, decide where the answer is in the script:
   - "known": the script gives the answer (Known info, the reason for call, task instructions, or a decision the script implies);
   - "unknown": the script says the customer does not know/remember it (Unknown info) or must not reveal it;
   - "not_in_script": the script is silent about it.
3. Decide how the customer responded to it:
   - "answered": gave an answer (right or wrong; correctness is judged elsewhere);
   - "dont_know": said they don't know / don't remember / not sure / no preference;
   - "ignored": did not respond to it at all, or dodged it;
   - "deferred": explicitly put it off for a reason supported by the script.

Reply with JSON only:
{"questions": [{"q": "<short question>", "script": "known|unknown|not_in_script", "response": "answered|dont_know|ignored|deferred", "reason": "<one short sentence>"}, ...]}
Use an empty list if the agent asked nothing."""

CP_SYSTEM = """Break a retail customer SCRIPT (the instructions a user simulator follows) into a checklist for judging whether a conversation carried out the customer's side of the task. Items:
- "request": each separate thing the customer wants done (one item per order/item/action), with its qualifiers;
- "condition": each conditional instruction ("if X then Y", "when asked to confirm, only ...", "if no such item, go for ..."), stated as trigger -> required reaction;
- "end": when the customer may end the conversation (all requests handled or refused by the agent).
Do NOT include identity facts or things the customer does not know.

Reply with JSON only: {"items": [{"kind": "request|condition|end", "text": "<one short sentence>"}, ...]}"""


DONT_KNOW = re.compile(r"\b(don'?t|do not|can'?t|cannot) (know|remember|recall)|not sure|no idea|no preference|unsure", re.I)


def last_agent(ctx: str) -> str:
    """context 里最后一个客户轮之后的客服消息（客户这一轮回应的就是它）。"""
    ls = ctx.split("\n")
    k = max([i for i, l in enumerate(ls) if l.startswith("CUSTOMER: ")], default=-1)
    return "\n".join(l[len("AGENT: "):] if l.startswith("AGENT: ") else l for l in ls[k + 1:]).strip()


def sat_body(u: dict) -> str:
    return (f"<script>\n{u['script']}\n</script>\n<conversation_so_far>\n{u['context'] or '(none)'}\n</conversation_so_far>\n"
            f"<agent_last_message>\n{last_agent(u['context']) or '(none)'}\n</agent_last_message>\n"
            f"<customer_reply>\n{' '.join(s for s in u['sentences'])}\n</customer_reply>")


SAT_SCRIPT, SAT_RESP = ("known", "unknown", "not_in_script"), ("answered", "dont_know", "ignored", "deferred")


def parse_sat(txt: str) -> list[dict] | None:
    m = re.search(r"\{.*\}", txt.split("</think>")[-1], re.S)
    try:
        o = json.loads(m.group(0)) if m else None
    except ValueError:
        return None
    q = o.get("questions") if isinstance(o, dict) else None
    if not isinstance(q, list):
        return None
    return [x for x in q if isinstance(x, dict) and x.get("script") in SAT_SCRIPT and x.get("response") in SAT_RESP]


def sat_bad(q: dict) -> bool:
    """不满意：剧本已知却说不知道（不符合角色设定），或没回应。剧本未知 / 没写时说不知道 = ok。"""
    return q["response"] == "ignored" or (q["response"] == "dont_know" and q["script"] == "known")


def parse_cp(txt: str) -> list[dict] | None:
    m = re.search(r"\{.*\}", txt.split("</think>")[-1], re.S)
    try:
        o = json.loads(m.group(0)) if m else None
    except ValueError:
        return None
    it = o.get("items") if isinstance(o, dict) else None
    if not isinstance(it, list):
        return None
    return [x for x in it if isinstance(x, dict) and x.get("kind") in ("request", "condition", "end") and x.get("text")]


def _think_call(a, cl, tok, system: str, user: str) -> tuple[str, str]:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    r = cl.chat.completions.create(model=a.model, messages=msgs, temperature=0.0, max_tokens=a.think_budget,
                                   extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    text, fin = r.choices[0].message.content or "", r.choices[0].finish_reason
    rc = getattr(r.choices[0].message, "reasoning_content", None) or ""
    full = (rc + "</think>" + text) if rc else text
    if fin == "length":
        stop = "\n\nConsidering the limited time, I have to give the final answer now.\n</think>\n\n"
        pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        think = rc or text.split("</think>")[0]
        r2 = cl.completions.create(model=a.model, prompt=pre + think + stop, temperature=0.0, max_tokens=1024)
        full = think + "</think>" + r2.choices[0].text
    return full, fin


def _run_jobs(a, jobs: list[tuple[str, str, str]], outp: Path, parser, key: str) -> None:
    """jobs = [(id, system, user)]，可续跑；并发 a.concurrency。"""
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI
    from transformers import AutoTokenizer
    done = {json.loads(l)["id"] for l in open(outp, encoding="utf-8")} if outp.exists() else set()
    todo = [j for j in jobs if j[0] not in done]
    if a.limit:
        todo = todo[:a.limit]
    cl = OpenAI(base_url=a.url, api_key="x", timeout=1800, max_retries=2)
    tok = AutoTokenizer.from_pretrained(a.tok)
    import threading
    lock, cnt = threading.Lock(), [0]
    f = open(outp, "a", encoding="utf-8")

    def one(j):
        full, fin = _think_call(a, cl, tok, j[1], j[2])
        with lock:
            f.write(json.dumps({"id": j[0], key: parser(full), "finish": fin, "tail": full[-300:]}, ensure_ascii=False) + "\n")
            f.flush()
            cnt[0] += 1
            if cnt[0] % 200 == 0:
                print("  9b", cnt[0], "/", len(todo), flush=True)
    with ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(one, todo))
    f.close()
    print("DONE", outp.name, len(todo), flush=True)


def labelsat(a):
    d = Path(a.out)
    U = [json.loads(l) for l in open(d / "units.jsonl", encoding="utf-8")]
    if a.only_labeled:   # 只标忠实度已标过的轮（两个维度对齐）
        have = {json.loads(l)["id"] for l in open(d / "label9b.jsonl", encoding="utf-8")}
        U = [u for u in U if u["id"] in have]
    U = [u for u in U if last_agent(u["context"])]
    if a.sat_pool:   # 训练集只标一个池子：说了"不知道"的轮全标（"不满意"多在这里），其余轮按固定种子抽 --sat_pool 条
        import random
        dk = [u for u in U if DONT_KNOW.search(" ".join(u["sentences"]))]
        rest = [u for u in U if not DONT_KNOW.search(" ".join(u["sentences"]))]
        U = dk + random.Random(0).sample(rest, min(a.sat_pool, len(rest)))
        print("SAT_POOL dont_know", len(dk), "other", len(U) - len(dk), flush=True)
    jobs = [(u["id"], SAT_SYSTEM, sat_body(u)) for u in U]
    _run_jobs(a, jobs, d / "labelsat.jsonl", parse_sat, "questions")
    L = [json.loads(l) for l in open(d / "labelsat.jsonl", encoding="utf-8")]
    import collections as C
    c = C.Counter()
    for r in L:
        if r["questions"] is None:
            c["parse_fail"] += 1
            continue
        c["turns"] += 1
        c["turns_with_question"] += bool(r["questions"])
        c["turns_bad"] += any(sat_bad(q) for q in r["questions"])
        for q in r["questions"]:
            c[f"q {q['script']}/{q['response']}"] += 1
    print("SAT_REPORT", json.dumps(dict(sorted(c.items())), ensure_ascii=False), flush=True)


def script_id(script: str) -> str:
    import hashlib
    return "s" + hashlib.sha1(script.encode()).hexdigest()[:12]


def checkpoints(a):
    """每个不同的剧本一条（按剧本文本的哈希去重）。"""
    d = Path(a.out)
    jobs = {}
    for l in open(d / "units.jsonl", encoding="utf-8"):
        u = json.loads(l)
        jobs.setdefault(script_id(u["script"]), (script_id(u["script"]), CP_SYSTEM, f"<script>\n{u['script']}\n</script>"))
    _run_jobs(a, sorted(jobs.values()), d / "checkpoints.jsonl", parse_cp, "items")

COMP_SYSTEM = """You check whether a USER SIMULATOR (an LLM playing a retail CUSTOMER from a written SCRIPT) carried out ITS OWN side of the script in a finished conversation. You get the script, a numbered checklist made from it, and the conversation as the customer saw it.

For each checklist item decide "done": true or false.
- request: the customer clearly raised this request with its qualifiers (it does NOT matter whether the agent managed to carry it out).
- condition: when the trigger happened, the customer reacted as the script says; if the trigger never happened in the conversation, the item is done (nothing was required).
- end: the customer ended the conversation only after every request was handled, confirmed, or refused by the agent (or as the script says), and did not leave while one was still pending.

Reply with JSON only: {"items": [{"k": <item number>, "done": true|false, "reason": "<one short sentence>"}, ...]}"""


def full_convs(d: Path) -> dict:
    """units → {对话 id: (剧本, 客户视角的整段对话)}：取最后一个客户轮的前文 + 这一轮。"""
    last = {}
    for l in open(d / "units.jsonl", encoding="utf-8"):
        u = json.loads(l)
        if u["conv"] not in last or u["turn"] > last[u["conv"]]["turn"]:
            last[u["conv"]] = u
    return {c: (u["script"], (u["context"] + "\n" if u["context"] else "") + "CUSTOMER: " + " ".join(u["sentences"])) for c, u in last.items()}


def parse_comp(n: int):
    def f(txt: str) -> list | None:
        m = re.search(r"\{.*\}", txt.split("</think>")[-1], re.S)
        try:
            o = json.loads(m.group(0)) if m else None
        except ValueError:
            return None
        it = o.get("items") if isinstance(o, dict) else None
        if not isinstance(it, list):
            return None
        by = {x.get("k"): bool(x.get("done")) for x in it if isinstance(x, dict) and isinstance(x.get("done"), bool)}
        out = [by.get(k) for k in range(1, n + 1)]
        return None if any(v is None for v in out) else out
    return f


def labelcomp(a):
    d = Path(a.out)
    cps = {r["id"]: r["items"] for r in map(json.loads, open(d / "checkpoints.jsonl", encoding="utf-8")) if r["items"]}
    jobs, parsers = [], {}
    convs = full_convs(d)
    if a.comp_convs:   # 训练集只标一部分对话：失败对话优先（"没做到"多在这里），成功对话补足，各自固定种子抽
        import random
        ok = {json.loads(l)["conv"]: json.loads(l)["db_ok"] for l in open(d / "units.jsonl", encoding="utf-8")}
        fail = sorted(c for c in convs if not ok.get(c)); succ = sorted(c for c in convs if ok.get(c))
        nf = min(len(fail), a.comp_convs * 2 // 3)
        keep = set(random.Random(0).sample(fail, nf)) | set(random.Random(1).sample(succ, min(len(succ), a.comp_convs - nf)))
        convs = {c: v for c, v in convs.items() if c in keep}
        print("COMP_CONVS fail", nf, "succ", len(keep) - nf, flush=True)
    for c, (script, conv) in sorted(convs.items()):
        items = cps.get(script_id(script))
        if not items:
            continue
        lst = "\n".join(f"{k}. [{x['kind']}] {x['text']}" for k, x in enumerate(items, 1))
        jobs.append((c, COMP_SYSTEM, f"<script>\n{script}\n</script>\n<checklist>\n{lst}\n</checklist>\n<conversation>\n{conv}\n</conversation>"))
        parsers[c] = len(items)
    outp = d / "labelcomp.jsonl"
    # 每段对话的检查点数不同，先存答案部分（去掉思考），再按 id 解析
    _run_jobs(a, jobs, outp, lambda txt: txt.split("</think>")[-1], "raw")
    rows = [json.loads(l) for l in open(outp, encoding="utf-8")]
    import collections as C
    c = C.Counter()
    with open(d / "labelcomp_parsed.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            if r["id"] not in parsers:
                continue
            v = parse_comp(parsers[r["id"]])(r["raw"])
            c["parse_fail" if v is None else "ok"] += 1
            if v is not None:
                c["items"] += len(v)
                c["items_done"] += sum(v)
                c["convs_all_done"] += all(v)
            f.write(json.dumps({"id": r["id"], "done": v}, ensure_ascii=False) + "\n")
    print("COMP_REPORT", json.dumps(dict(sorted(c.items()))), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["units", "label9b", "report", "labelsat", "checkpoints", "labelcomp"])
    ap.add_argument("--bundles", nargs="+", default=[])
    ap.add_argument("--out", default="outputs/rt/cs/sim_label/train")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="base")
    ap.add_argument("--tok", default="/root/autodl-tmp/models/Qwen3.5-9B")
    ap.add_argument("--think_budget", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--outname", default="", help="label9b：输出文件名（默认 label9b.jsonl / label9b.s<i>.jsonl）")
    ap.add_argument("--shard", default="", help="label9b：i/n 分片")
    ap.add_argument("--fail_first", action="store_true")
    ap.add_argument("--interleave", action="store_true", help="label9b：失败 / 成功对话交替排，已标对话在前")
    ap.add_argument("--max_turns", type=int, default=0, help="label9b：按整段对话截到这么多轮（含已标）")
    ap.add_argument("--balance", action="store_true", help="label9b：成功、失败对话各一半")
    ap.add_argument("--first", default="", help="label9b：文件里列出的对话 id 先标")
    ap.add_argument("--attr", default="", help="report：对话级归因 label9b.jsonl")
    ap.add_argument("--only_labeled", action="store_true", help="labelsat：只标 label9b.jsonl 里有的轮")
    ap.add_argument("--sat_pool", type=int, default=0, help="labelsat：说了不知道的轮全标，其余抽这么多条（0 = 全标）")
    ap.add_argument("--comp_convs", type=int, default=0, help="labelcomp：只标这么多段对话，2/3 失败对话（0 = 全标）")
    a = ap.parse_args()
    {"units": units, "label9b": label9b, "report": report, "labelsat": labelsat, "checkpoints": checkpoints, "labelcomp": labelcomp}[a.cmd](a)


if __name__ == "__main__":
    main()
