"""self_check：把"当前步骤可能有错"的步骤 critic 封装成 agent 可调用的工具。

agent 调用 self_check() 后，工具检查它最近完成的那一步（上一轮的工具调用或发给客户的话），返回出错概率和一句理由；
什么时候调用、信不信、怎么改，都交给策略自己（之后用 GRPO 学）。工具不改数据库、不发给客户。

v0 的做法：
  - 概率：选项版步骤 critic（cs_agent/critic.py --head lm，vLLM 上的模型名 critic）对最近一步的 P(ERR) + P(AFTER_ERR)。
    critic 看到的 token 要和训练时一致，所以 rollout 另外维护一份"影子对话"：工具列表里没有 self_check、
    也没有 self_check 那几轮，其余 token 和策略看到的完全一样；每个客服轮结尾后插问句，读最后一个问句处五个字母的概率。
  - 理由：9B 基座（模型名 base，关思考）看渲染后的对话和 critic 的判断，写一句理由（v1 再换成用 judge2 标注训的"类别 + 理由"生成式 critic）。
"""
from __future__ import annotations

import json
import math
import time

SCHEMA = {
    "type": "function",
    "function": {
        "name": "self_check",
        "description": ("Ask an independent reviewer whether your most recent action (your last tool call or your last message to the user) "
                        "may contain a mistake, for example arguments that differ from what the user confirmed or from earlier tool results, "
                        "an item or order mixed up or left out, a required lookup or confirmation skipped, a policy rule broken, or telling the user "
                        "something was done when it was not. Returns the probability that the action was a mistake and a short reason. "
                        "It does not change anything and the user does not see it. The reviewer can be wrong."),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}
NAME = SCHEMA["function"]["name"]

REASON_SYS = ("You review one step of a customer-service agent in a retail store. A trained reviewer model has already scored the step; "
              "your job is to give the most likely concrete reason, in one or two sentences, quoting the exact values involved "
              "(order ids, item ids, amounts, payment methods, what the user said). Do not invent facts that are not in the conversation. "
              "Reply with JSON only: {\"reason\": \"...\"}")
REASON_USER = ("Store policy:\n{policy}\n\nConversation so far (agent steps are numbered):\n{conv}\n\n"
               "The step under review is [S{n}]. The reviewer model gives it a {pct}% chance of being a mistake. "
               "{ask}")
ASK_ERR = "Explain what is most likely wrong with [S{n}] and what the agent should check or do instead."
ASK_OK = "Say briefly why [S{n}] looks fine, or name the one thing still worth double-checking if there is any."


class Checker:
    """一个 rollout 里共用：client 是指向 vLLM 的 OpenAI 客户端，critic 和 base 挂在同一个服务上。"""

    def __init__(self, client, tok, policy: str, temp: float = 1.0, critic_model: str = "critic", reason_model: str = "base",
                 reason_tokens: int = 200, policy_chars: int = 6000):
        from cs_agent.critic import query_ids
        self.client, self.tok, self.T = client, tok, temp
        self.critic_model, self.reason_model, self.reason_tokens = critic_model, reason_model, reason_tokens
        self.policy = policy[:policy_chars]
        self.q, self.qe, self.lid = query_ids(tok)

    def p_error(self, prefix_ids: list[int], ids: list[int], ends: list[int]) -> tuple[float | None, list[float] | None]:
        """影子对话（prefix_ids + ids，ends = 每个客服轮最后一个 token 在 ids 里的位置）里最后一轮的 P(出错) 和五类概率。"""
        from cs_agent.critic import LETTERS, insert_queries
        if not ends:
            return None, None
        P = len(prefix_ids)
        full, where = insert_queries(prefix_ids + ids, [P + e for e in ends], self.q, self.qe)
        prompt = full[: where[P + max(ends)] + 1]
        r = None
        for k in range(4):
            try:
                # 五个字母只在彼此之间训过 softmax：加 +100 偏置让它们进前 20（服务要开 --logprobs-mode processed_logprobs），再在五个之间归一
                r = self.client.completions.create(model=self.critic_model, prompt=prompt, max_tokens=1, temperature=0.0, logprobs=20,
                                                   logit_bias={str(x): 100 for x in self.lid[:5]})
                break
            except Exception as ex:  # noqa: BLE001
                if "maximum context" in str(ex) or "too long" in str(ex) or k == 3:
                    return None, None
                time.sleep(2 + 3 * k)
        top = r.choices[0].logprobs.top_logprobs[0] or {}
        if not all(c in top for c in LETTERS[:5]):
            return None, None
        z = [top[c] / self.T for c in LETTERS[:5]]
        mx = max(z)
        ex = [math.exp(x - mx) for x in z]
        s = sum(ex)
        probs = [x / s for x in ex]   # OK / ERR / AFTER_ERR / FIX / TRY
        return probs[1] + probs[2], probs

    def reason(self, msgs: list[dict], p: float) -> str:
        from cs_agent.judge import render
        conv, idxs = render({"messages": msgs}, max_tool=1500)
        n = len(idxs)
        if n == 0:
            return ""
        ask = (ASK_ERR if p >= 0.5 else ASK_OK).format(n=n)
        u = REASON_USER.format(policy=self.policy, conv=conv[-12000:], n=n, pct=round(100 * p), ask=ask)
        for k in range(3):
            try:
                r = self.client.chat.completions.create(model=self.reason_model, temperature=0.0, max_tokens=self.reason_tokens,
                                                        messages=[{"role": "system", "content": REASON_SYS}, {"role": "user", "content": u}],
                                                        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                t = (r.choices[0].message.content or "").strip()
                try:
                    return str(json.loads(t[t.index("{"): t.rindex("}") + 1]).get("reason", "")).strip()[:600]
                except ValueError:
                    return t[:600]
            except Exception:  # noqa: BLE001
                time.sleep(2 + 3 * k)
        return ""

    def __call__(self, prefix_ids: list[int], ids: list[int], ends: list[int], msgs: list[dict], with_reason: bool = True) -> dict:
        """返回 {"content": 给 agent 看的工具结果（JSON 文本）, "p": P(出错), "probs": 五类, "reason": 理由}。"""
        if not ends:
            out = {"error": "There is no action of yours to check yet."}
            return {"content": json.dumps(out), "p": None, "probs": None, "reason": ""}
        p, probs = self.p_error(prefix_ids, ids, ends)
        if p is None:
            out = {"error": "The reviewer is unavailable for this step."}
            return {"content": json.dumps(out), "p": None, "probs": None, "reason": ""}
        why = self.reason(msgs, p) if with_reason else ""
        out = {"mistake_probability": round(p, 2), "verdict": "likely a mistake" if p >= 0.5 else "probably fine", "reason": why}
        return {"content": json.dumps(out, ensure_ascii=False), "p": p, "probs": probs, "reason": why}
