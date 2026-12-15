"""self_check 接进 rollout 的离线测试（不需要 GPU / vLLM）：假策略、假用户模拟器、假 critic 服务。
需要 τ²（venv-tau2）和 Qwen3.5 分词器：  TOK=/root/autodl-fs/models/Qwen3.5-9B python -m pytest tests/test_self_check_rollout.py -q
检查：
  1. self_check 的调用和结果只在策略 token 里，不进 τ² 消息（数据库比对重放不受影响，奖励能算）；
  2. 影子对话 = 策略对话去掉 self_check 工具定义和 self_check 那几轮，其余 token 一致；
  3. critic 收到的 prompt 截在被检查那一步之后的问句结尾；
  4. 工具结果按调用顺序回给策略。
"""
from __future__ import annotations

import json
import os
import types

import pytest

tau2 = pytest.importorskip("tau2")
TOK = os.environ.get("TOK", "/root/autodl-fs/models/Qwen3.5-9B")


def _tok():
    from transformers import AutoTokenizer
    if not os.path.isdir(TOK):
        pytest.skip("no tokenizer")
    return AutoTokenizer.from_pretrained(TOK)


class FakeUser:
    """按脚本说话；第三句 ###STOP###。"""
    script = ["Hi, I'm Yusuf Rossi, zip 19122. I want to check my order #W2378156.", "Thanks, that's all.", "###STOP###"]

    def __init__(self, **kw):
        self.k = 0

    def get_init_state(self):
        return None

    def generate_next_message(self, last, st):
        from tau2.data_model.message import UserMessage
        m = UserMessage(role="user", content=self.script[self.k])
        self.k += 1
        return m, st

    @staticmethod
    def is_stop(m):
        return "###STOP###" in (m.content or "")


def _call(name, args):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


POLICY = [
    _call("find_user_id_by_name_zip", {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"}),
    _call("self_check", {}),
    "I found your account. Anything else?",
    "Goodbye!",
]


class FakeCritic:
    """记下 critic 收到的 prompt；字母 logprob：B（ERR）最高。"""

    def __init__(self):
        self.prompts = []
        self.completions = types.SimpleNamespace(create=self._comp)
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._chat))

    def _comp(self, model, prompt, **kw):
        self.prompts.append(list(prompt))
        top = {"A": -2.0, "B": -0.5, "C": -3.0, "D": -4.0, "E": -4.0}
        return types.SimpleNamespace(choices=[types.SimpleNamespace(logprobs=types.SimpleNamespace(top_logprobs=[top]))])

    def _chat(self, model, messages, **kw):
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"reason": "zip looks fine"}'))])


def test_self_check_rollout(monkeypatch):
    import tau2.user.user_simulator as us
    from cs_agent import rollout as R
    from cs_agent.critic import QUERY
    from cs_agent.self_check import Checker
    monkeypatch.setattr(us, "UserSimulator", FakeUser)
    tok = _tok()
    it = iter(POLICY)

    def sample(prompt, max_tokens):
        t = next(it) + "<|im_end|>"
        ids = tok(t, add_special_tokens=False)["input_ids"]
        return {"ids": ids, "old_lp": [0.0] * len(ids), "text": t, "finish": "stop"}

    fc = FakeCritic()
    from tau2.domains.retail.environment import get_environment
    chk = Checker(fc, tok, get_environment().policy)
    task = R.load_tasks("test")[0]
    ep = R.run_episode(tok, task, sample, user_llm="x", user_args={}, checker=chk)

    assert ep["term"] == "user_stop" and ep["n_self_check"] == 1
    # 1. τ² 消息里没有 self_check
    names = [c["name"] for m in ep["messages"] for c in (m.get("tool_calls") or [])]
    assert names == ["find_user_id_by_name_zip"]
    # 4. 工具结果回给策略
    t2 = ep["turns"][1]
    out = json.loads(t2["results"][0])
    assert out["verdict"] == "likely a mistake" and out["reason"] == "zip looks fine" and t2["self_check"]["checked_step"] == 1
    # 3. critic prompt 截在第 1 步（查用户）之后的问句结尾
    p = tok.decode(fc.prompts[0])
    assert p.endswith(QUERY) and "find_user_id_by_name_zip" in p and "self_check" not in p
    assert p.count("<|im_start|>critic") == 1
    # 2. 策略 token 里有 self_check 定义和调用
    full = tok.decode(ep["prompt_ids"] + ep["ids"])
    assert full.count("self_check") >= 2


def test_auto_write(monkeypatch):
    """写操作先被自动检查拦下（不执行、不进 τ² 消息），策略再提一次才执行。"""
    import tau2.user.user_simulator as us
    from cs_agent import rollout as R
    from cs_agent.critic import QUERY
    from cs_agent.self_check import Checker
    monkeypatch.setattr(us, "UserSimulator", FakeUser)
    tok = _tok()
    w = _call("cancel_pending_order", {"order_id": "#W2378156", "reason": "no longer needed"})
    it = iter([POLICY[0], w, w, "Done. Anything else?", "Goodbye!"])

    def sample(prompt, max_tokens):
        t = next(it) + "<|im_end|>"
        ids = tok(t, add_special_tokens=False)["input_ids"]
        return {"ids": ids, "old_lp": [0.0] * len(ids), "text": t, "finish": "stop"}

    fc = FakeCritic()
    from tau2.domains.retail.environment import get_environment
    ep = R.run_episode(tok, R.load_tasks("test")[0], sample, user_llm="x", user_args={}, checker=Checker(fc, tok, get_environment().policy), auto_write=True)
    names = [c["name"] for m in ep["messages"] for c in (m.get("tool_calls") or [])]
    assert names == ["find_user_id_by_name_zip", "cancel_pending_order"]   # 只执行了一次
    t1 = ep["turns"][1]
    assert t1["self_check"]["auto"] and t1["self_check"]["held"] and "not been executed" in t1["results"][0] and "self_check" not in ep["turns"][2]
    p = tok.decode(fc.prompts[0])
    assert p.endswith(QUERY) and p.count("<|im_start|>critic") == 2 and "cancel_pending_order" in p


def test_auto_write_low_p_executes(monkeypatch):
    """P(出错) 低于阈值：写操作直接执行，不拦。"""
    import tau2.user.user_simulator as us
    from cs_agent import rollout as R
    from cs_agent.self_check import Checker
    monkeypatch.setattr(us, "UserSimulator", FakeUser)
    tok = _tok()
    w = _call("cancel_pending_order", {"order_id": "#W2378156", "reason": "no longer needed"})
    it = iter([POLICY[0], w, "Done. Anything else?", "Goodbye!"])

    def sample(prompt, max_tokens):
        t = next(it) + "<|im_end|>"
        ids = tok(t, add_special_tokens=False)["input_ids"]
        return {"ids": ids, "old_lp": [0.0] * len(ids), "text": t, "finish": "stop"}

    fc = FakeCritic()
    from tau2.domains.retail.environment import get_environment
    ep = R.run_episode(tok, R.load_tasks("test")[0], sample, user_llm="x", user_args={}, checker=Checker(fc, tok, get_environment().policy),
                       auto_write=True, auto_threshold=0.99)
    names = [c["name"] for m in ep["messages"] for c in (m.get("tool_calls") or [])]
    assert names == ["find_user_id_by_name_zip", "cancel_pending_order"]
    assert ep["turns"][1]["self_check"]["held"] is False and "not been executed" not in ep["turns"][1]["results"][0]
