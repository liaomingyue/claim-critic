"""τ²-bench retail 的多轮 rollout：策略（vLLM，按 token 采样）× 用户模拟器（τ² 官方 UserSimulator，后端指向我们的 vLLM）× 环境（τ² 官方工具和数据库）。

一条轨迹：
  1. 固定开场白（τ² 的 "Hi! How can I help you today?"，不算 loss）；
  2. 用户模拟器按任务设定说话；说出 ###STOP### / ###TRANSFER### / ###OUT-OF-SCOPE### 就结束；
  3. 策略一轮一轮地生成：有工具调用就在环境里执行、把结果接回去、策略接着生成；纯文字回复就交给用户模拟器；
  4. 结束后用 τ² 官方的数据库比对算结果奖励（retail 的 reward_basis 是 DB + NL_ASSERTION，训练只用 DB，NL 断言要 LLM 裁判，留给评测）。
非正常结束（策略轮数或上下文超限、模拟器出错）结果奖励记 0，和 τ² 一致。
"""
from __future__ import annotations

import json
import time
import uuid

import cs_agent  # noqa: F401  （3.10 下的 tomllib 兼容）
from cs_agent.qwen_fmt import GEN_PROMPT, Conv, parse_turn
from cs_agent.rules import WRITE

GREETING = "Hi! How can I help you today?"


def agent_system_prompt(env) -> str:
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
    return SYSTEM_PROMPT.format(domain_policy=env.policy, agent_instruction=AGENT_INSTRUCTION)


def load_tasks(split: str = "train") -> list:
    from tau2.domains.retail.environment import get_tasks
    return get_tasks(split)


def db_reward(task, msgs: list) -> float:
    from tau2.domains.retail.environment import get_environment
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator
    return float(EnvironmentEvaluator.calculate_reward(environment_constructor=get_environment, task=task, full_trajectory=msgs).reward)


def communicate_reward(task, msgs: list) -> float | None:
    """必须告知用户的信息是否都说了（子串匹配，不调 LLM）。retail 的 reward_basis 不含这一项，只做记录。"""
    if not (task.evaluation_criteria and task.evaluation_criteria.communicate_info):
        return None
    from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
    from tau2.evaluator.evaluator_communicate import CommunicateEvaluator
    return float(CommunicateEvaluator.calculate_reward(task=task, full_trajectory=msgs, scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING)).reward)


def run_episode(tok, task, sample, user_llm: str, user_args: dict, max_steps: int = 60, max_ctx: int = 32000,
                gen_max_tokens: int = 4096, user_retries: int = 3, max_errors: int = 10, deadline: float = 0.0, checker=None, auto_write: bool = False, auto_threshold: float = 0.5) -> dict:
    """跑一条轨迹。sample(prompt_ids, max_tokens) -> {"ids", "old_lp", "text", "finish"}（一次采一条）。
    checker（cs_agent.self_check.Checker）：给策略加 self_check 工具。self_check 的调用和结果只进策略的 token（策略要学何时调用），
    不进 τ² 的消息（数据库比对重放的是消息里的工具调用）；另维护一份没有 self_check 的影子对话，给 critic 打分用，和它训练时的输入一致。
    auto_write（要配 checker）：策略每次提出写操作，先自动检查这一轮本身；P(出错) < auto_threshold 照常执行，不打断；
    ≥ 阈值才拦下（不执行），把理由当工具结果返回，策略下一轮再提（原样或改过）才执行，下一轮不再拦。用来测 critic 信号本身有没有用（不训练）。"""
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.domains.retail.environment import get_environment
    from tau2.user.user_simulator import UserSimulator

    env = get_environment()
    tools = [t.openai_schema for t in env.get_tools()]
    if checker is not None:
        from cs_agent.self_check import NAME as SC, SCHEMA as SC_SCHEMA
        ptools = tools + [SC_SCHEMA]
        shadow, sh_ends = Conv(tok, agent_system_prompt(env), tools), []
    else:
        SC, ptools, shadow, sh_ends = None, tools, None, []
    conv = Conv(tok, agent_system_prompt(env), ptools)
    user = UserSimulator(llm=user_llm, instructions=str(task.user_scenario), llm_args=dict(user_args))
    ust = user.get_init_state()
    greet = AssistantMessage(role="assistant", content=GREETING)
    conv.add_assistant_text(GREETING)
    if shadow is not None:
        shadow.add_assistant_text(GREETING)
    msgs, last, term, steps, t0 = [greet], greet, None, 0, time.time()
    n_user = n_err = n_sc = 0
    held = False   # 上一轮是不是被自动检查拦下的写操作
    while term is None:
        um = None
        for k in range(user_retries):
            try:
                um, ust = user.generate_next_message(last, ust)
                break
            except Exception as e:  # noqa: BLE001  模拟器服务偶尔超时，重试
                err = repr(e)[:300]
                time.sleep(2 * (k + 1))
        if um is None:
            term = f"user_error: {err}"
            break
        if um.content and "</think>" in um.content:   # 模拟器万一还带着思考块：只留思考之后的发言
            um.content = um.content.split("</think>")[-1].strip()
        msgs.append(um)
        n_user += 1
        if UserSimulator.is_stop(um):
            term = "user_stop"
            break
        conv.add_user(um.content or "")
        if shadow is not None:
            shadow.add_user(um.content or "")
        while True:   # 策略连续调用工具，直到给用户发一条文字
            if steps >= max_steps:
                term = "max_steps"
                break
            if deadline and time.time() > deadline:   # 墙钟超时（GRPO 采样：一条拖太久的对话不能卡住整批），按没办完算
                term = "timeout"
                break
            prompt = conv.gen_prompt()
            if len(prompt) + gen_max_tokens > max_ctx:
                term = "max_ctx"
                break
            g = sample(prompt, gen_max_tokens)
            a, b = conv.add_policy(g["ids"], g["old_lp"], g["finish"])
            p = parse_turn(g["text"], ptools)
            steps += 1
            turn = {"a": a, "b": b, "text": g["text"], "finish": g["finish"], **p, "msg_idx": len(msgs)}
            conv.turns.append(turn)
            if g["finish"] == "length":   # 一轮没写完：内容不完整，不执行，记为非正常结束
                term = "gen_length"
                break
            if auto_write and checker is not None and not held and any(c["name"] in WRITE for c in p["calls"]):
                n_sc += 1
                gids = list(g["ids"]) + ([] if g["ids"] and g["ids"][-1] == shadow.im_end else [shadow.im_end])
                ids2 = shadow.ids + shadow.enc(GEN_PROMPT) + gids
                wc = [ToolCall(id=f"c{steps}_{j}", name=c["name"], arguments=c["arguments"], requestor="assistant") for j, c in enumerate(p["calls"]) if c["name"] != SC]
                tmp = [m.model_dump(mode="json", exclude_none=True) for m in msgs + [AssistantMessage(role="assistant", content=p["content"] or None, tool_calls=wc)]]
                chk = checker(shadow.prefix_ids, ids2, sh_ends + [len(ids2) - 1], tmp, with_reason=False)
                hold = chk["p"] is not None and chk["p"] >= auto_threshold
                turn["self_check"] = {k: chk[k] for k in ("p", "probs", "reason")} | {"auto": True, "held": hold, "held_calls": p["calls"]}
                if hold:   # 只在 critic 报警时拦下：理由这时才生成；措辞中性，不引导去找客户
                    held = True
                    why = checker.reason(tmp, chk["p"])
                    turn["self_check"]["reason"] = why
                    note = json.dumps({"automatic_review": "A reviewer flagged this action before it was executed, so it has not been executed yet.",
                                       "mistake_probability": round(chk["p"], 2), "reason": why,
                                       "next": "Check the reason against the conversation. If the action is correct, submit the same call again; "
                                               "if it is wrong, submit a corrected call."}, ensure_ascii=False)
                    turn["results"] = [note] * len(p["calls"])
                    turn["tool_error"] = [False] * len(p["calls"])
                    conv.add_tool_results(turn["results"])
                    continue
            held = False
            real = [c for c in p["calls"] if c["name"] != SC]
            if shadow is not None and p["calls"] and not real:
                pass   # 只调了 self_check：这一轮不进影子对话
            elif shadow is not None:
                sh_ends.append(shadow.add_policy(g["ids"], g["old_lp"], g["finish"])[1] - 1)
            if p["calls"]:
                chk = None
                if len(real) < len(p["calls"]):   # 检查的是这一轮之前最近完成的那一步
                    n_sc += 1
                    chk = checker(shadow.prefix_ids, shadow.ids, sh_ends[:-1] if real else sh_ends,
                                  [m.model_dump(mode="json", exclude_none=True) for m in msgs])
                    turn["self_check"] = {k: chk[k] for k in ("p", "probs", "reason")} | {"checked_step": len(sh_ends) - (1 if real else 0)}
                tcs = [ToolCall(id=f"c{steps}_{j}", name=c["name"], arguments=c["arguments"], requestor="assistant") for j, c in enumerate(real)]
                res = [env.get_response(tc) for tc in tcs]
                if real:
                    msgs.append(AssistantMessage(role="assistant", content=p["content"] or None, tool_calls=tcs))
                    msgs += res
                    if shadow is not None:
                        shadow.add_tool_results([r.content for r in res])
                it = iter(res)
                contents = [chk["content"] if c["name"] == SC else next(it).content for c in p["calls"]]
                turn["results"] = contents
                turn["tool_error"] = [False if c["name"] == SC else bool(r.error) for c, r in zip(p["calls"], _align(p["calls"], res, SC))]
                conv.add_tool_results(contents)
                n_err += sum(turn["tool_error"])
                if n_err >= max_errors:   # 同 τ² 的 max_errors：工具报错太多次就结束
                    term = "too_many_errors"
                    break
                continue
            # 纯文字（或者工具调用格式坏了：τ² 里同样会当成一条消息发给用户）
            text = p["content"] if not p["error"] else g["text"].split("<|im_end|>")[0].strip()
            last = AssistantMessage(role="assistant", content=text or "...")
            msgs.append(last)
            break
    ok = term == "user_stop"
    rdb = db_reward(task, msgs) if ok else 0.0
    return {"task_id": task.id, "term": term, "reward": rdb, "db": rdb, "communicate": communicate_reward(task, msgs) if ok else None,
            "prompt_ids": conv.prefix_ids, "ids": conv.ids, "lmask": conv.lmask, "old_lp": conv.old_lp, "turns": conv.turns,
            "n_steps": steps, "n_user": n_user, "n_tool_errors": n_err, "n_self_check": n_sc, "n_tokens": conv.n_tokens(), "n_policy_tokens": sum(conv.lmask),
            "secs": round(time.time() - t0, 1), "messages": [m.model_dump(mode="json", exclude_none=True) for m in msgs],
            "episode_id": uuid.uuid4().hex[:12]}


def _align(calls: list[dict], res: list, sc: str | None) -> list:
    """按调用顺序把环境结果对上（self_check 那几个位置填 None）。"""
    it = iter(res)
    return [None if c["name"] == sc else next(it) for c in calls]


def vllm_sampler(server, model: str, temperature: float):
    """train.gen_grpo.Server 包一层：一次采一条，<|im_end|> 处停（Qwen3.5 的生成配置里它就是结束符）。"""
    def f(prompt_ids: list[int], max_tokens: int) -> dict:
        return server.sample(model, prompt_ids, 1, max_tokens, temperature)[0]
    return f


def dump(ep: dict) -> str:
    return json.dumps(ep, ensure_ascii=False)
