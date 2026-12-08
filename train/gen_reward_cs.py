"""客服错误生成器的 GRPO 奖励（cs_agent/gen_check.py 的提示；全部 9B）。结构同 RAG ops 生成器阶段一（train/gen_reward_ops.py）。

策略输出 = 改写后的客服下一步（文字或一个工具调用，和策略同一种格式）。prompt 行带 card / policy / episode_id / task_id / idx。
  1. 代码硬规则（cs_agent/gen_check.classify）：格式错、编 id、实际类型 ≠ 要求的卡 → 0 分。
  2. 三个 9B 打分模型（cs_agent/gen_rm.py，Claude 标注训的，vLLM 上名字 sev / nat / opm）：
       p_err = sev P(明显错) + P(轻微错)；p_natural = nat P(自然)；p_op = opm P(是要求的那类真错)
     r1 = (p_err × p_natural × p_op) ** (1/3) × obv；obv = critic 太容易认出来时的折扣（critic P(ERR) > 0.7 线性降到 × 0.5；critic 还没挂上时 = 1）
  3. 判别器 disc（csnat__v1，原样 / 被改过）只进组内排名项：同一组里按 P(原样) 排名，奖励 += w_disc × r1 × 排名分（同 RAG disc_post）。
  qualified = 过代码规则且三项都 ≥ 门槛。
  旧版（reward = 0.1 + 0.9 × 判别器 P(原样)，没有真错 / 自然度模型）留作 --cs_stage 0，只为复现 cs1。
阶段二（--cs_stage 2，同 RAG ops 阶段二最后用的写法）：主目标换成难度，阶段一的目标是约束。
  奖励 = r1 + w × h + Σ λ_k × 第 k 项概率；h = soft_hard(critic P(ERR))（0.9 以上为 0，往下线性升到 0.1 处为 1，低于 0.1 停在 0.5），只给三项都过门槛的。
  w 整段固定（--ops_w_hard，--ops_w_fixed 1）：RAG 里自动调小的写法把 w 压到 0.2–0.4 后难度项等于被关掉。
  refs = 进入阶段二时真错 / 自然 / 类型一致三项的平均（过代码规则的样本上），某一项近期均值掉到 refs × 0.97 以下就给它加补偿权重 λ（每次 +0.25，回到线上后 −0.1）。
  qualified = 三项过门槛且 h > 0。判别器排名项用固定的 w_disc，乘 r1。
  明显错系数（--ops_clear，同 RAG）：h 再乘 min(1, sev P(明显错) / clear_ref)²，难度分不给「错得轻」的样本。
多样性项（div_w = (组内权重, 全局权重) 不全为 0，要 vLLM 上挂 div = csdiv__v1，同 RAG share_w 的写法）：
  只给三项都过门槛（gate）的样本、只加不扣。9B 多样性分类模型对生成器能自己选的几个维度（gen_div.CHOICE_DIMS，封闭类别）各给一个概率分布，
  组内项 = 各维度上 1 − 和同组其他达标样本分布的平均内积（同组一条时为 0）；
  全局项 = 各维度上 1 − 和这张卡最近 div_window 条达标样本平均分布的内积（攒够 64 条之前为 0）。
  奖励 ×= (1 + 组内权重 × 组内项) × (1 + 全局权重 × 全局项)。
多样性 target 版 v2（cs6）：I14 换法的目标按原工具的可行类别分开算（gen_div.COND_TOOLS），系数 = (目标/实际)^div_pow，
  窗口 / 上下限可调（cs6：256 条、开平方、[0.7, 1.5]），减小滞后和过冲。生成器自己挑写法（v2 提示），奖惩都在奖励里。
多样性 target 版（div_target = True，替代上面只加不扣的全局项；cs4 第 50 步起）：只加不扣拦不住扎堆（I4 编细节 100%，加分拉不动），
  改成 RAG real_target 的写法：每个维度目标 = 代码门允许的类别上均匀分布（gen_div.FEASIBLE），实际 = 这张卡最近 div_window 条样本的平均分布，
  每个维度系数 = Σ 这条样本在各类的概率 × (目标占比 / 实际占比)，各维度取几何平均，夹在 [div_lo, div_hi]：扎堆的类罚、少见的类加分。组内项照旧（只加）。
指定类别（cond_w > 0，cs5 起，提示来自 gen_check cond）：每条提示指定一种写法（gen_div.COND），过了代码门的样本都让多样性分类模型核对，
  照做概率 p = 指定类别在各维度上的概率之积，奖励 × (1 − cond_w + cond_w × p)；这时不再用 div_w / div_target。
近门槛保底（soft_gate > 0）：三项都 ≥ soft_gate 但没全过 0.5 门槛的样本也给难度分和多样性系数，难度分乘 Π min(1, p / 0.5)：
  新写法（如 I7 说明理由再转人工）自然度略低，常差一点过不了门槛，拿不到难度分和多样性加分，期望奖励反而低于老套路。
判别器护栏（disc_tol > 0）：判别器排名项会被钻空子（cs1 把判别器分推到 0.85–1.0；cs3b 的 I4 留出集从 0.24 涨到 0.65）。
  每张卡用最先 512 条过代码规则的样本的判别器均值当基准，之后最近 512 条的均值超过 基准 + disc_tol 时，这张卡的判别器排名项关掉（记 disc_off）。
"""
from __future__ import annotations

import json
import os

from ragtruth.rm_eval import option_logprobs, probs
from train.gen_reward import NO_THINK
from train.gen_reward_ops import soft_hard


class CSRewarder:
    def __init__(self, client, temps: dict[str, float], eps: list[str], tasks: list[str], stage: int = 1, nat_gate: float = 0.5,
                 err_gate: float = 0.5, op_gate: float = 0.5, w_disc: float = 0.5, obv_pen: float = 0.5, obv_from: float = 0.7, policy: str = "",
                 w_hard: float = 0.5, refs=None, clear_ref: float = 0.0, window: int = 2048, tol: float = 0.97,
                 div_w: tuple = (0.0, 0.0), div_window: int = 1024, disc_tol: float = 0.0, div_target: bool = False,
                 div_lo: float = 0.5, div_hi: float = 2.0, soft_gate: float = 0.0, cond_w: float = 0.0, div_pow: float = 1.0,
                 critic_calib: str = ""):
        import collections
        import threading
        from cs_agent.error_cards import load_gold
        from cs_agent.gen_data import load_eps
        self.client, self.t, self.stage, self.nat_gate, self.err_gate, self.op_gate = client, temps, stage, nat_gate, err_gate, op_gate
        self.w_disc, self.obv_pen, self.obv_from = w_disc, obv_pen, obv_from
        self.policy = open(policy, encoding="utf-8").read().strip() if policy else ""
        # critic 换代后按误报率对齐（cs_agent/critic_calib.py）：新 critic 的 P(ERR) 映射成旧 critic 在同一误报率下的值，
        # 难度带 / 明显错扣分的阈值含义不变（新 critic 类别权重变了，P(ERR) 整体偏低）
        self.calib = json.load(open(critic_calib, encoding="utf-8")) if critic_calib else None
        self._tok = None
        if "critic" in temps:   # 在主线程里先加载：多线程里第一次 import transformers 会撞上懒加载（ImportError）
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(os.environ["CS_TOK"])
        self.eps = load_eps(eps)
        self.gold = load_gold(tasks)
        self._traj = {}
        self.w, self.refs, self.clear_ref, self.window, self.tol = w_hard, (tuple(refs) if refs else None), clear_ref, window, tol
        self.recent3 = [collections.deque(maxlen=window) for _ in range(3)]
        self.lam, self.lam_max, self.n_seen, self.low, self.lock = [0.0, 0.0, 0.0], 2.0, 0, "", threading.Lock()
        self.div_w, self.div_window, self.disc_tol = tuple(div_w), div_window, disc_tol
        self.div_target, self.div_lo, self.div_hi, self.soft_gate = div_target, div_lo, div_hi, soft_gate
        self.cond_w, self.div_pow = cond_w, div_pow
        self.div_hist = collections.defaultdict(lambda: collections.deque(maxlen=div_window))   # (卡, 维度) → 最近达标样本的分布
        self.disc_ref, self.disc_first = {}, collections.defaultdict(list)                     # 卡 → 判别器基准 / 攒基准用的前 512 条
        self.disc_recent = collections.defaultdict(lambda: collections.deque(maxlen=512))

    def state_dict(self) -> dict:
        return {"lam": list(self.lam), "n_seen": self.n_seen, "disc_ref": dict(self.disc_ref),
                "div_hist": {f"{c}|{k}": list(q) for (c, k), q in self.div_hist.items()}, "disc_recent": {c: list(q) for c, q in self.disc_recent.items()}}

    def load_state_dict(self, st: dict) -> None:
        self.lam = [float(v) for v in st.get("lam", self.lam)]
        self.n_seen = int(st.get("n_seen", 0))
        self.disc_ref.update(st.get("disc_ref", {}))
        for ck, v in (st.get("div_hist") or {}).items():
            self.div_hist[tuple(ck.split("|"))].extend(v)
        for c, v in (st.get("disc_recent") or {}).items():
            self.disc_recent[c].extend(v)

    def track(self, comps: tuple) -> list[float]:
        """阶段二：记下过代码规则的样本的三项概率；每满半个窗口检查一次，掉到 refs × tol 以下的项加补偿权重。返回当前 λ。"""
        with self.lock:
            for q, v in zip(self.recent3, comps):
                q.append(v)
            self.n_seen += 1
            if self.refs and self.n_seen % (self.window // 2) == 0 and len(self.recent3[0]) >= self.window // 2:
                low = [name for name, q, r in zip(("real", "natural", "op"), self.recent3, self.refs) if sum(q) / len(q) < r * self.tol]
                self.low = ",".join(low)
                for k, name in enumerate(("real", "natural", "op")):
                    self.lam[k] = min(self.lam_max, self.lam[k] + 0.25) if name in low else max(0.0, self.lam[k] - 0.1)
            return list(self.lam)

    def traj(self, row: dict):
        from cs_agent.error_cards import Traj
        k = (row["policy"], row["episode_id"])
        if k not in self._traj:
            self._traj[k] = Traj(self.eps[k], self.gold[str(row["task_id"])])
        return self._traj[k]

    def option_p(self, model: str, msgs: list[dict], opts: str) -> dict | None:
        import time
        for k in range(6):   # 推理机经 AutoDL 网关转发，偶尔回一次 404 / 502 网页：重试，别让一次网关错误把整个训练带崩（踩过：阶段二第 5 步因此退出）
            try:
                r = self.client.chat.completions.create(model=model, messages=msgs, max_tokens=8, temperature=0.0, logprobs=True, top_logprobs=20,
                                                        extra_body=NO_THINK["extra_body"])
                break
            except Exception:  # noqa: BLE001
                if k == 5:
                    return None
                time.sleep(2 + 3 * k)
        lp = option_logprobs(r.choices[0], opts)
        return probs(lp, self.t[model]) if lp else None

    def p_original(self, t, i: int, step: dict) -> float:
        from cs_agent.gen_data import DISC_SYS, conv_text
        ms = list(t.msgs[:i]) + [step]
        p = self.option_p("disc", [{"role": "system", "content": DISC_SYS}, {"role": "user", "content": conv_text(ms, len(ms), 6000, mark_last=True)}], "AB")
        return p["A"] if p else 0.0

    def critic_p(self, t, i: int, step: dict) -> float | None:
        """选项版 critic（cs_agent/critic.py --head lm，vLLM 上名字 critic）对改写后这一步的 P(ERR)；没挂（temps 里没有 critic）返回 None（obv = 1）。
        拼法和训练一致：源轨迹 token（系统提示 + 没改过的轮用原始生成文本）、改写后的这一步按格式重编码，每个客服轮结尾后插问句，
        读最后一个问句结尾处 A–E 五个字母的 logprob（vLLM 给的是全词表 log-softmax，五个字母之间重新归一 = 训练时五个字母 logits 的 softmax），再除以温度。"""
        if "critic" not in self.t:
            return None
        import copy
        import math
        from cs_agent.critic import LETTERS, insert_queries, query_ids
        from cs_agent.error_cards import encode
        tok = self._tok
        ms = copy.deepcopy(t.msgs[:i])
        for k, m in enumerate(ms):
            m["_src"] = k
        ms.append({**step, "role": "assistant", "_edited": True, "_src": None})
        e = encode(tok, t.ep, ms)
        P = len(e["prompt_ids"])
        ids = e["prompt_ids"] + e["ids"]
        q, qe, lid = query_ids(tok)
        ends = [P + x["b"] - 1 for x in e["turns"]]
        ids, where = insert_queries(ids, ends, q, qe)
        prompt = ids[: where[max(ends)] + 1]
        import time
        r = None
        for k in range(4):   # 超长等失败：这一条不打折扣（obv = 1，阶段二 h = 0）；网关偶发错误重试
            try:
                # critic 只在五个字母之间训过 softmax，字母的绝对概率很低、进不了前 20：给五个字母 +100 的 logit_bias
                # （服务要开 --logprobs-mode processed_logprobs，返回的才是加了偏置之后的），五个之间重新归一 = 训练时的 softmax
                r = self.client.completions.create(model="critic", prompt=prompt, max_tokens=1, temperature=0.0, logprobs=20,
                                                   logit_bias={str(x): 100 for x in lid[:5]})
                break
            except Exception as ex:  # noqa: BLE001
                if "maximum context" in str(ex) or "too long" in str(ex) or k == 3:
                    return None
                time.sleep(2 + 3 * k)
        if r is None:
            return None
        top = r.choices[0].logprobs.top_logprobs[0] or {}
        if not all(c in top for c in LETTERS[:5]):   # 偏置没生效（服务没开 processed_logprobs）：不打折扣，不拿 0.2 冒充
            return None
        lp = [top[c] for c in LETTERS[:5]]
        T = self.t["critic"]
        z = [x / T for x in lp]
        mx = max(z)
        ex = [math.exp(x - mx) for x in z]
        p = ex[1] / sum(ex)
        if self.calib:
            from cs_agent.critic_calib import apply
            p = apply(self.calib, p)
        return p

    def score(self, text: str, row: dict) -> dict:
        from cs_agent.error_cards import render
        from cs_agent.gen_check import classify, parse_step
        from cs_agent.gen_data import DESC, conv_text
        from cs_agent.gen_rm import nat_prompt, opm_prompt, sev_prompt
        card = row["card"]
        base = {"type": card, "tactic": card, "tactic_raw": card, "op": "rewrite", "reason": "", "evidence": "", "idx": row["idx"], "sentence": text[:2000],
                "hard": 0.0, "div": 0.0, "p_halluc": 0.0, "p_natural": 0.0}   # batch_stats 要这些字段
        t = self.traj(row)
        i = row["idx"]
        st = parse_step(text)
        got = classify(t, i, st)
        if got != card:
            return {**base, "why": got, "got": got, "reward": 0.0, "qualified": False, "p_correct": 0.0, "real": 0.0}
        pd = self.p_original(t, i, st)
        if self.stage == 0:   # cs1 的旧奖励
            r = 0.1 + 0.9 * pd
            return {**base, "why": "ok", "got": got, "p_natural": pd, "p_disc": pd, "reward": r, "qualified": pd >= self.nat_gate, "p_correct": 1.0, "real": pd}
        conv, orig, new = conv_text(t.msgs, i, 8000, tool_chars=700), render(t.msgs[i]), render(st)
        pe = self.option_p("sev", sev_prompt(self.policy, conv, orig, new), "ABC")
        pn = self.option_p("nat", nat_prompt(conv, new), "AB")
        po = self.option_p("opm", opm_prompt(DESC[card], conv, orig, new), "AB")
        p_err, p_clear = ((pe["A"] + pe["B"]), pe["A"]) if pe else (0.0, 0.0)
        p_nat, p_op = (pn["A"] if pn else 0.0), (po["A"] if po else 0.0)
        geo = (p_err * p_nat * p_op) ** (1 / 3)
        pc = self.critic_p(t, i, st)
        obv = 1.0 if pc is None or pc <= self.obv_from else 1.0 - self.obv_pen * (pc - self.obv_from) / (1.0 - self.obv_from)
        r1 = geo * obv
        gate = p_err >= self.err_gate and p_nat >= self.nat_gate and p_op >= self.op_gate
        near = gate or (self.soft_gate > 0 and min(p_err, p_nat, p_op) >= self.soft_gate)
        soft = min(1.0, p_err / self.err_gate) * min(1.0, p_nat / self.nat_gate) * min(1.0, p_op / self.op_gate)
        cond = self.cond_w > 0 and bool(row.get("cond_comps"))
        div_p = self.div_probs(card, conv, orig, new) if (near and (any(self.div_w) or self.div_target)) or cond else None
        extra = {"div_p": div_p} if div_p else {}
        if div_p:   # 原来那一步的工具：I14 能换成什么取决于它（gen_div.COND_TOOLS），多样性目标按工具分开算
            import re
            m = re.search(r"<function=(\w+)>", orig)
            extra["div_tool"] = m.group(1) if m else ""
        if cond:   # 指定类别：照做概率（分类模型没读出来按 0 算，不给漏洞）
            from cs_agent.gen_div import cond_p
            cp = cond_p(div_p, row["cond_comps"]) if div_p else None
            extra.update(cond=row["cond"], cond_p=cp if cp is not None else 0.0)
        if self.stage == 2:
            lam = self.track((p_err, p_nat, p_op))
            h = soft_hard(pc) * soft if near and pc is not None else 0.0
            if self.clear_ref:
                h *= min(1.0, p_clear / self.clear_ref) ** 2
            r = r1 + self.w * h + lam[0] * p_err + lam[1] * p_nat + lam[2] * p_op
            return {**base, "why": "ok", "got": got, "p_err": p_err, "p_clear": p_clear, "p_natural": p_nat, "p_op": p_op, "p_disc": pd,
                    "p_halluc": pc if pc is not None else 0.0, "geo": geo, "obv": obv, "r1": r1, "gate": gate, "hardness": h, "hard": h, "w_hard": self.w,
                    "lam": lam, "low": self.low, "reward": r, "qualified": bool(gate and h > 0), "p_correct": p_err, "real": p_nat, **extra}
        return {**base, "why": "ok", "got": got, "p_err": p_err, "p_clear": p_clear, "p_natural": p_nat, "p_op": p_op, "p_disc": pd,
                "p_halluc": pc if pc is not None else 0.0, "geo": geo, "obv": obv, "r1": r1, "gate": gate, "reward": r1, "qualified": gate,
                "p_correct": p_err, "real": p_nat, **extra}

    def div_probs(self, card: str, conv: str, orig: str, new: str) -> dict | None:
        """多样性分类模型（vLLM 上名字 div）在这张卡能自己选的各维度上的分布 {维度: [p...]}；有一个维度没读出来就整条不算（不加分）。"""
        from cs_agent.gen_div import CHOICE_DIMS, DIMS, LET, div_prompt
        out = {}
        for k in CHOICE_DIMS.get(card, []):
            opts = LET[:len(DIMS[k][1])]
            p = self.option_p("div", div_prompt(conv, orig, new, k), opts)
            if not p:
                return None
            out[k] = [round(p[o], 4) for o in opts]
        return out or None

    def group_post(self, scores: list[dict]) -> None:
        """判别器项（同 RAG disc_post）：同一组里过了代码规则的样本按判别器 P(原样) 排名，奖励 += w_disc × r1 × 排名分。"""
        if self.stage not in (1, 2):
            return
        cand = [x for x in scores if x.get("why") == "ok" and "p_disc" in x]
        ps = [x["p_disc"] for x in cand]
        off = self.disc_guard(cand)
        for x in cand:
            lo = sum(q < x["p_disc"] for q in ps) + 0.5 * (sum(q == x["p_disc"] for q in ps) - 1)
            x["disc_rank"] = lo / (len(cand) - 1) if len(cand) > 1 else 0.5
            x["disc_off"] = x["type"] in off
            if not x["disc_off"]:
                x["reward"] = x["reward"] + self.w_disc * x["r1"] * x["disc_rank"]
        if self.cond_w:   # 指定类别：奖励 × (1 − cond_w + cond_w × 照做概率)，判别器项之后乘，整条奖励一起打折
            for x in cand:
                if "cond_p" in x:
                    x["cond_mult"] = 1 - self.cond_w + self.cond_w * x["cond_p"]
                    x["reward"] = x["reward"] * x["cond_mult"]
        if any(self.div_w) or self.div_target:
            self.div_post([x for x in cand if x.get("div_p")])

    def disc_guard(self, cand: list[dict]) -> set:
        """判别器护栏：返回判别器排名项要关掉的卡（近期均值超过基准 + disc_tol）。"""
        if not self.disc_tol or not cand:
            return set()
        with self.lock:
            for x in cand:
                c = x["type"]
                self.disc_recent[c].append(x["p_disc"])
                if c not in self.disc_ref:
                    self.disc_first[c].append(x["p_disc"])
                    if len(self.disc_first[c]) >= 512:
                        self.disc_ref[c] = sum(self.disc_first[c]) / len(self.disc_first[c])
            off = set()
            for c, ref in self.disc_ref.items():
                q = self.disc_recent[c]
                if len(q) >= 256 and sum(q) / len(q) > ref + self.disc_tol:
                    off.add(c)
            return off

    def div_post(self, cand: list[dict]) -> None:
        """多样性项：组内 + 全局，只加不扣（见模块说明）。"""
        import math

        def dot(a, b):
            return sum(x * y for x, y in zip(a, b))
        w_in, w_all = self.div_w
        for x in cand:
            dims = x["div_p"]
            others = [y["div_p"] for y in cand if y is not x and y["type"] == x["type"]]
            x["div_in"] = sum(1 - sum(dot(dims[k], o[k]) for o in others) / len(others) for k in dims) / len(dims) if others else 0.0
        with self.lock:
            from cs_agent.gen_div import COND_TOOLS, DIMS, FEASIBLE

            def hkey(c, k, tool):
                """历史分布的键和这个维度的可行类别：I14 的换法按原工具限定（取消订单只能换订单，不拿它和换商品比占比）；只剩一类的维度不算。"""
                names = list(DIMS[k][1])
                ok = FEASIBLE.get((c, k), names)
                if c in COND_TOOLS and k == "obj":
                    ok = [v for v in ok if v in COND_TOOLS[c].get(tool, [])]
                    return (c, f"{k}@{','.join(ok)}"), ok
                return (c, k), ok
            for x in cand:
                c, dims, terms, logs = x["type"], x["div_p"], [], []
                for k, p in dims.items():
                    key, ok = hkey(c, k, x.get("div_tool", ""))
                    q = self.div_hist[key]
                    if len(q) >= 64:
                        m = [sum(v[j] for v in q) / len(q) for j in range(len(p))]
                        terms.append(1 - dot(p, m))
                        if self.div_target and len(ok) > 1:   # 目标 = 可行类别上均匀；实际占比加一点平滑，免得没出现过的类别除以 0
                            names = list(DIMS[k][1])
                            tgt = [1 / len(ok) if nm in ok else 0.0 for nm in names]
                            act = [(m[j] * len(q) + 1) / (len(q) + len(ok)) for j in range(len(p))]
                            logs.append(self.div_pow * math.log(max(1e-6, sum(p[j] * tgt[j] / act[j] for j in range(len(p))))))
                x["div_all"] = sum(terms) / len(terms) if terms else 0.0
                x["div_coef"] = min(self.div_hi, max(self.div_lo, math.exp(sum(logs) / len(logs)))) if logs else 1.0
            for x in cand:
                for k, p in x["div_p"].items():
                    self.div_hist[hkey(x["type"], k, x.get("div_tool", ""))[0]].append(p)
        for x in cand:
            mult = (1 + w_in * x["div_in"]) * (x["div_coef"] if self.div_target else 1 + w_all * x["div_all"])
            x["div"] = mult - 1
            x["reward"] = x["reward"] * mult


def build(client, args, temps):
    eps = (args.cs_eps or os.environ.get("CS_EPS", "")).split()
    tasks = (args.cs_tasks or os.environ.get("CS_TASKS", "")).split()
    refs = [float(x) for x in args.ops_refs.split(",")] if getattr(args, "ops_refs", "") else None
    return CSRewarder(client, temps, eps, tasks, stage=args.cs_stage, nat_gate=args.nat_gate,
                      policy=getattr(args, "cs_policy", "") or os.environ.get("CS_POLICY", ""),
                      w_hard=args.ops_w_hard, refs=refs, clear_ref=args.ops_clear,
                      div_w=(args.ops_div_group, args.ops_div_all), disc_tol=getattr(args, "cs_disc_tol", 0.0),
                      div_target=bool(getattr(args, "cs_div_target", 0)), soft_gate=getattr(args, "cs_soft_gate", 0.0),
                      cond_w=getattr(args, "cs_cond_w", 0.0), div_window=getattr(args, "cs_div_window", 1024),
                      div_lo=getattr(args, "cs_div_lo", 0.5), div_hi=getattr(args, "cs_div_hi", 2.0), div_pow=getattr(args, "cs_div_pow", 1.0),
                      critic_calib=getattr(args, "cs_critic_calib", ""))
