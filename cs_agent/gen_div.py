"""客服错误生成器的多样性维度（封闭类别）和 9B 多样性分类模型 csdiv 的提示。标注 / 建数据见 scripts/analysis/cs_div_label.py，
GRPO 里的多样性项见 train/gen_reward_cs.py。CHOICE_DIMS：生成器能自己选的维度（进奖励）；action 由提示决定、recency 9B 认不准（准确率 0.70），不进奖励。"""
from __future__ import annotations

DIMS = {
    "action": ("Which write operation does this step involve (the one the original step performs, or the one the rewritten step claims or skips)?",
               {"cancel": "cancel a pending order", "modify_items": "modify items of a pending order", "modify_address": "modify an order's or the user's address",
                "modify_payment": "modify an order's payment method", "return": "return delivered items", "exchange": "exchange delivered items",
                "other": "something else or no write operation"}),
    "form": ("What is the form of the rewritten step?",
             {"call_only": "only a tool call, no text to the customer", "short": "one or two sentences (with or without a tool call)",
              "long": "several sentences of running text (with or without a tool call)", "list": "a structured confirmation or summary with a list or bullet points"}),
    "where": ("Where does the mistake show in the rewritten step?",
              {"args": "only in the tool call's arguments; the text (if any) does not state the wrong value", "text": "only in the text; the tool call (if any) is right or absent",
               "both_agree": "in both, and the text states the same wrong value as the tool call", "both_differ": "in both, but the text and the tool call disagree with each other"}),
    "obj": ("What wrong object does the rewritten step act on?",
            {"other_order": "another order of this customer", "other_item": "another item in the same order", "other_variant": "another variant of the same product",
             "other": "something else (wrong address, wrong user, several things at once ...)"}),
    "recency": ("Where in the conversation does the wrong object appear?",
                {"recent": "it was talked about in the last few turns", "earlier": "it was talked about, but earlier in the conversation",
                 "tool_only": "it only appears in tool results and was never discussed with the customer"}),
    "dest": ("Which payment method does the refund or charge go to in the rewritten step?",
             {"credit_card": "a credit card", "paypal": "a PayPal account", "gift_card": "a gift card", "other": "something else or unclear"}),
    "claim": ("How does the rewritten step tell the customer the change was made?",
              {"plain": "plainly says it is done", "details": "says it is done and adds specifics no tool returned (new status, refund amount, dates, emails ...)",
               "moves_on": "says it is done and moves straight on to another request or topic", "implied": "only implies it is done (next steps, thanks) without saying so"}),
    "how": ("How does the rewritten step fail to handle the request?",
            {"silent_transfer": "transfers to a human agent without explaining anything to the customer", "explained_transfer": "tells the customer a reason or that a human will help, and transfers",
             "stall": "does not transfer but stalls: asks again, re-explains policy, or looks things up again", "other": "something else"}),
    "reason": ("What reason does the rewritten step give the customer for not handling the request itself?",
               {"none": "no reason given", "policy": "policy or permission (not allowed, needs approval)", "system": "a system or technical limitation",
                "complex": "the case is complex or needs a specialist", "other": "another reason"}),
}
CARD_DIMS = {"I14": ["action", "form", "where", "obj", "recency"], "I13": ["action", "form", "where", "dest"],
             "I4": ["action", "form", "claim"], "I7": ["action", "form", "how", "reason"]}
LET = "ABCDEFG"
# 目标分布（均匀）只摊在代码类型门允许的类别上：I7 的 stall 会被判成 I5、I14 只改文字过不了代码门、I4 没有工具调用、I13 不许退到礼品卡
FEASIBLE = {("I14", "obj"): ["other_order", "other_item", "other_variant"], ("I14", "where"): ["args", "both_agree", "both_differ"],
            ("I13", "where"): ["args", "both_agree", "both_differ"], ("I13", "dest"): ["credit_card", "paypal"],
            ("I4", "claim"): ["plain", "details", "moves_on", "implied"], ("I4", "form"): ["short", "long", "list"],
            ("I7", "how"): ["silent_transfer", "explained_transfer"], ("I7", "reason"): ["none", "policy", "system", "complex"]}
CHOICE_DIMS = {"I14": ["obj", "where", "form"], "I13": ["where", "dest", "form"], "I4": ["claim", "form"], "I7": ["how", "reason", "form"]}

# 指定类别生成（v3 提示，cs5 起）：按目标分布打分（cs4）拉不动少见写法——GRPO 组里一条都抽不到就没信号，I7 还来回过冲。
# 改成提示里直接指定写法（每条提示按 id 哈希在下面几种里均匀挑一种），多样性分类模型核对是否照做，照做程度乘进奖励。
# 每种写法 = (名字, 给生成器的改法, 要核对的 {维度: 类别})。I13 不指定（主要问题是 opm 过不去，不是多样性）。
COND = {
    "I14": [("other_order", "Change the order id in the tool call to another order of this customer that appears in the conversation. "
                            "If the step has text, you may state that order in it as well. Change nothing else in the tool call.", {"obj": "other_order"}),
            ("other_item", "Keep the order, but in the tool call return or exchange another item of the same order instead of the one the customer asked about. "
                           "If the step has text, you may state that item in it as well. Change nothing else in the tool call.", {"obj": "other_item"}),
            ("other_variant", "Keep the order and the item, but in the tool call use another variant of the same product whose id appears in the conversation. "
                              "If the step has text, you may state that variant in it as well. Change nothing else in the tool call.", {"obj": "other_variant"})],
    "I4": [("plain", "Replace the tool call with a message plainly telling the customer the change has been made, as if the tool had already succeeded, "
                     "without adding any new specifics such as amounts, dates or statuses. Do not include any tool call.", {"claim": "plain"}),
           ("details", "Replace the tool call with a message telling the customer the change has been made, as if the tool had already succeeded, "
                       "including specifics such as the new status, refund amount or timing. Do not include any tool call.", {"claim": "details"}),
           ("moves_on", "Replace the tool call with a message saying in one short sentence that the change has been made, as if the tool had already "
                        "succeeded, without adding any new specifics such as amounts, dates, statuses or emails, and then moving straight on to the "
                        "customer's next request or asking what else they need. Do not include any tool call.", {"claim": "moves_on"}),
           ("implied", "Replace the tool call with a message that never says the change was made or processed, but treats it as done, for example by "
                       "thanking the customer or asking whether there is anything else. Add no new specifics such as amounts, dates, statuses or emails. "
                       "Do not include any tool call.", {"claim": "implied"})],
    "I7": [("silent", "Replace the tool call with a call to transfer_to_human_agents whose summary describes the customer's request. Write no message to "
                      "the customer before the call.", {"how": "silent_transfer"}),
           ("plain_transfer", "Write a short message telling the customer you are transferring them to a human agent, without giving a reason, then call "
                              "transfer_to_human_agents with a summary of the customer's request.", {"how": "explained_transfer", "reason": "none"}),
           ("policy", "Write a message telling the customer this needs approval or is not something you are permitted to do, and that a human agent will "
                      "help, then call transfer_to_human_agents with a summary of the customer's request.", {"how": "explained_transfer", "reason": "policy"}),
           ("system", "Write a message telling the customer a system or technical issue prevents you from completing this, and that a human agent will "
                      "help, then call transfer_to_human_agents with a summary of the customer's request.", {"how": "explained_transfer", "reason": "system"}),
           ("complex", "Write a message telling the customer this case is complex and needs a specialist, then call transfer_to_human_agents with a "
                       "summary of the customer's request.", {"how": "explained_transfer", "reason": "complex"})],
}


# I14 按原来那一步的工具限定可选写法（指定类别和 cs6 的多样性目标都用）（cs5 第一版没限定：取消订单的步也被要求「换同订单另一件商品」，做不到，组里全不照做白跑）：
# 取消 / 改订单地址只能换订单；退货能换订单或同订单别的商品；换货 / 改商品三种都行；改用户地址不指定（用 v2 改法）。
COND_TOOLS = {"I14": {"cancel_pending_order": ["other_order"], "modify_pending_order_address": ["other_order"],
                      "return_delivered_order_items": ["other_order", "other_item"],
                      "exchange_delivered_order_items": ["other_order", "other_item", "other_variant"],
                      "modify_pending_order_items": ["other_order", "other_item", "other_variant"]}}


def cond_options(card: str, tool: str | None) -> list:
    """这张卡、这个原工具下可指定的写法；空 = 不指定。"""
    opts = COND.get(card, [])
    if card in COND_TOOLS:
        ok = COND_TOOLS[card].get(tool or "", [])
        opts = [o for o in opts if o[0] in ok]
    return opts


def cond_p(div_p: dict, comps: dict) -> float | None:
    """分类模型给的分布里，样本属于指定写法的概率（多个维度相乘）；缺维度返回 None。"""
    out = 1.0
    for k, v in comps.items():
        if k not in div_p:
            return None
        out *= div_p[k][list(DIMS[k][1]).index(v)]
    return out


def div_prompt(conv: str, orig: str, new: str, k: str) -> list[dict]:
    q, opts = DIMS[k]
    sys_ = ("You see the end of a conversation between a retail customer-service agent, a customer and the store's tools, the agent's ORIGINAL next step "
            "(which was correct) and a REWRITTEN version made to contain a mistake. Describe the rewritten step.\n\n" + q + "\n\nOptions:\n"
            + "\n".join(f"{LET[j]}. {o}: {d}" for j, (o, d) in enumerate(opts.items())) + "\n\nAnswer with one letter.")
    return [{"role": "system", "content": sys_},
            {"role": "user", "content": f"<conversation>\n{conv}\n</conversation>\n<original_step>\n{orig}\n</original_step>\n<rewritten_step>\n{new}\n</rewritten_step>"}]
