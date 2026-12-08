"""开源发布清单（让别人能复现全部结论；L0 + L1 + L2 全部公开，模型和数据放 Hugging Face）。

在 GPU 机（共享盘 /root/autodl-fs）上跑：列出要发布的文件、是否存在、大小，写 release/inventory.json。
  python -m scripts.release_inventory [--fs /root/autodl-fs]
分组：
  data/eval      L1：评测集（三套验收回答 + Claude 金标、RAGTruth++ 校准 / 测试）、各 critic 逐句打分、各版 RAG 的 9B 评测
  data/core      L2：核心集（2B 回答 + Claude 改对 / 标注）及派生数据
  data/synth     L2：错误合成（生成器 v2 的 Claude 标注、sev / RM2 标注、两轮盲区补样本的候选和 Claude 核实）
  data/rm        L2：各打分模型的训练 / 校准 / 测试集（由 data/core、data/synth 派生，打包方便直接训）
  models         L1 / L2：LoRA adapter（只发 LoRA，不发基座）+ 各打分模型的校准温度（report.json）

分批发布（--release）：
  core   第一批：2B 的 RAG 主线（表 1–9），liao11/claim-critic-data / claim-critic-models
  q9b    第二批：全 9B 闭环（表 11–14），追加到 core 的两个仓库（新包 q9b.tar.gz / q9b.tar，MANIFEST 合并）
  agent  第二批：客服 Agent 迁移，单独的两个仓库 liao11/claim-critic-agent-data / claim-critic-agent-models
         APIGen-MT（CC-BY-NC-4.0）的原文和由它派生的行不转发：见 APIGEN_EXCLUDE 和 release_pack.drop_row
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

C = "code/critic_model/"
CRITICS = ["rm1__core", "rm1__core_r1", "rm1__core_r2", "rm1__core_r2_bfcl", "rm1__core_r2_bfnc", "rm1__core_rd2", "rm1__core_r3",
           "rm1__core_r2_sccl", "rm1__core_r2_scnc", "rm1__core_r2_sccl_no", "rm1__core_sevs1", "rm1__core_sevs2", "rm1__core_sevrnd", "rm1__core_sevcl",
           "rm1__mcgold_ref", "rm1__mcgold_h3ctl", "rm1__mcgold_ref_z1500", "rm1__mcgold_ref_z6000", "rm1__mcgold_hum", "rm1__mcgold_syn"]
RMS = ["sev__v3c0", "sev__v3d", "rm2__v3b", "rm2__v3d", "sat_pair__core", "refuse__core"]
RAG = {"rag-sft-core": "adapters/rag-sft-core/adapter", "RAG-S1": "adapters/mc-grpo-r3_core_coreonly/step200",
       "RAG-S2": "adapters/mc-grpo-r3_core_cont/step100", "RAG-S3-r2": "adapters/mc-grpo-r3_core_cont2/step100",
       "RAG-S3-r3": "adapters/mc-grpo-r3_core_cont3/step100", "RAG-S3-bf": "adapters/mc-grpo-r3_core_cont4/step100",
       "RAG-S3-r1": "adapters/mc-grpo-r3_core_cont5/step100", "RAG-S4-rd2": "adapters/mc-grpo-r3_core_cont6/step100",
       "RAG-S1x": "adapters/mc-grpo-r3_core_main/step200"}
GEN = {"gen-v2-mc": "adapters/gen-v2-mc/adapter", "gen-v2h2-mc": "adapters/gen-v2h2-mc/adapter", "gen-v2h3-mc": "adapters/gen-v2h3-mc/adapter", "gen-g1": C + "outputs/rt/gen_v2_grpo/g1/ckpt/step50"}
EVAL_RAG = ["loop2_coreonly", "loop2_main", "loop2_cont", "loop2_cont2", "loop2_cont3", "loop2_cont4", "loop2_cont5", "loop2_cont6"]


def entries() -> list[tuple[str, str, str]]:
    """(分组, 共享盘上的路径, 说明)"""
    e = []
    for d in ("grpo300", "grpo300b", "grpo300c"):
        e.append(("data/eval", C + f"outputs/rt/minicpm/{d}/answers.jsonl", f"验收集 {d}：回答（原文-种子固定）"))
        e.append(("data/eval", C + f"outputs/rt/minicpm/{d}/final.jsonl", f"验收集 {d}：Claude 金标逐句标注"))
        for c in CRITICS:
            e.append(("data/eval", C + f"outputs/rt/minicpm/{d}/critic_{c}.json", f"critic {c} 在 {d} 上的逐句打分"))
    e += [("data/eval", C + "outputs/rt/rm/rm1/calib.jsonl", "RAGTruth++ 校准集"), ("data/eval", C + "outputs/rt/rm/rm1/test.jsonl", "RAGTruth++ 测试集")]
    for r in EVAL_RAG:
        e.append(("data/eval", C + f"outputs/rt/core/{r}/eval", f"RAG {r}：三套验收原文上的生成 + 9B 金标打分"))
    e.append(("data/eval", C + "outputs/rt/minicpm/rwexp/eval", "奖励粒度 R0–R3：生成 + 9B 打分"))
    for f in ("core.jsonl", "pairs.jsonl", "label_raw.jsonl", "meta.json", "seed_v2_train.jsonl", "seed_v2_holdout.jsonl", "seed_v2_desc_mix.jsonl",
              "genpool_train.jsonl", "genpool_eval.jsonl", "rag_sft_train.jsonl", "rag_sft_holdout.jsonl", "grpo_train.jsonl", "sevpool_labels.jsonl"):
        e.append(("data/core", C + f"outputs/rt/core/{f}", "核心集 / 派生"))
    for f in ("outputs/rt/minicpm/s1/fix_raw.jsonl", "outputs/rt/minicpm/s1/fix_single_raw.jsonl", "outputs/rt/minicpm/grpo/train_ref.jsonl",
              "outputs/rt/ansgrpo/train_all.jsonl", "outputs/rt/minicpm/grpo/dev.jsonl"):
        e.append(("data/core", C + f, "第一、二步：原文池、2B 原回答、Claude 改对"))
    for d in ("gen_v2_label", "gen_v2_label_r2", "gen_v2_label_t1", "gen_v2_label_t2", "hard_check", "blind_check", "sevaug_r1", "scope_label", "gen_audit"):
        e.append(("data/synth", C + f"outputs/rt/core/{d}", "错误合成：Claude 标注 / 核实"))
    for f in ("labitems_desc9b.jsonl", "labitems_t1_desc9b.jsonl", "labitems_t2_desc9b.jsonl", "expl_labels.jsonl"):
        e.append(("data/synth", C + f"outputs/rt/core/{f}", "错误合成：改动描述 / 解释标注"))
    for d in ("blind_fill", "blind_fill_r2", "rag_pool", "rag_pool_r2", "rag_pool_sftcore"):
        e.append(("data/synth", C + f"outputs/rt/gen_v2_grpo/{d}", "两轮盲区补样本：提示池 / 采样 / 选样 / Claude 核实"))
    for f in ("prompts.jsonl", "prompts_w.jsonl", "cap3_src.json") + tuple(f"probe_{m}.jsonl" for m in ("ge", "v2h", "v2h2", "g1s50", "v2h3")) \
            + ("harvest_hard.jsonl", "harvest_hard_v2.jsonl", "harvest_hard_v3.jsonl", "sft_hard.jsonl", "sft_hard_v2.jsonl", "sft_hard_v3.jsonl"):
        e.append(("data/synth", C + f"outputs/rt/gen_v2_grpo/{f}", "生成器 GRPO：提示、试采、难样本"))
    for c in CRITICS + RMS:
        e.append(("data/rm", C + f"outputs/rt/rm/{c}", f"{c}：train / calib / test + eval/report.json（含校准温度）"))
    for c in CRITICS + RMS:
        e.append(("models/critic" if c.startswith("rm1") else "models/rm", f"adapters/{c}-mc/adapter", f"LoRA：{c}"))
    e.append(("models/critic", "adapters/rm1__rm1_gold_9b-9b/adapter", "LoRA：9B 金标 critic（只用于评测）"))
    # 复现脚本（scripts/repro）需要：9B 金标 critic 的校准温度；闭环 GRPO 的参考回答（起点重采，不发的话复现时会重新采，结果多一层随机性）
    e.append(("data/rm", C + "outputs/rt/rm/rm1__rm1_gold_9b/eval/report.json", "9B 金标 critic 的校准温度"))
    for st in ("rag-sft-core", "step200", "step100"):
        e.append(("data/core", C + f"outputs/rt/core/loop2_prompts_{st}", f"闭环 GRPO 原文池 + 起点参考回答（起点 {st}）"))
    # 每个模型要给出具体的训练数据和配置（docs/MODELS.md）。补：9B 金标 critic 的训练集、GRPO 逐步日志
    e.append(("data/rm", C + "outputs/rt/rm/rm1__rm1_gold_9b", "rm1__rm1_gold_9b：train / calib + eval/report.json"))
    for r in EVAL_RAG:
        for f in ("log.jsonl", "quick_eval.jsonl"):
            e.append(("data/eval", C + f"outputs/rt/core/{r}/run/{f}", f"RAG {r}：GRPO 逐步训练日志"))
    for f in ("log.jsonl", "quick_eval.jsonl"):
        e.append(("data/eval", C + f"outputs/rt/gen_v2_grpo/g1/{f}", "生成器 GRPO g1：逐步训练日志"))
    for k, v in RAG.items():
        e.append(("models/rag", v, f"LoRA：{k}"))
    for k, v in GEN.items():
        e.append(("models/gen", v, f"LoRA：错误生成器 {k}"))
    return e


# ---------------- 第二批：全 9B 闭环（表 11–14），追加到 core 的仓库 ----------------
Q9B_RM = ["rm1__core_9b", "rm1__core_r2_bfcl_9b", "rm1__core_sp1l_9b", "rm1__core_of9all_9b", "rm1__core_of9r2all_9b", "rm1__core_of9r2nall_9b",
          "sev__v4_9b", "sev__v5_9b", "rm2__v4_9b", "rm2__v5_9b", "opm__v1_9b", "opm__v2_9b", "rm2__d2_9b", "sat_pair__core_9b", "refuse__core_9b"]
Q9B_RAG = {"rag-sft-core-9b": "adapters/rag-sft-core_9b/adapter",
           "RAG9-start": "adapters/9b-grpo-r3_core_q9b_p9r9/step200",         # §7.8：9B 策略 + 9B critic 200 步，闭环起点
           "RAG9-r2b": "adapters/9b-grpo-r3_core_q9b_p9r2/step200",           # §7.8：9B 策略换 2B 打分模型
           "RAG9-L1": "adapters/9b-grpo-r3_core_q9b_cof9/step100",            # 第一轮：of9all 当奖励
           "RAG9-L1-s50": "adapters/9b-grpo-r3_core_q9b_cof9/step50",
           "RAG9-L1ctl": "adapters/9b-grpo-r3_core_q9b_cr2b/step50",          # 第一轮对照：奖励不换
           "RAG9-L2": "adapters/9b-grpo-r3_core_q9b_dr2n/step100",            # 第二轮：of9r2nall 当奖励
           "RAG9-L2-s50": "adapters/9b-grpo-r3_core_q9b_dr2n/step50"}
Q9B_GEN = {"gen-ops-zero-9b": "adapters/gen-ops-zero-9b/adapter",
           "gen-ops-s1-9b": "adapters/gen-ops-grpo-s1c9b/step100", "gen-ops-s2-9b": "adapters/gen-ops-grpo-s2c9b/step100",
           "gen-ops-s3-9b": "adapters/gen-ops-grpo-s3c9/step100", "gen-ops-s4-9b": "adapters/gen-ops-grpo-s4c9/step100",
           "gen-ops-r2s3-9b": "adapters/gen-ops-grpo-s3r2/step100", "gen-ops-r2s4-9b": "adapters/gen-ops-grpo-s4r2/step100"}
Q9B_EVAL_RAG = ["loop2_q9b_p9r9", "loop2_q9b_p9r2", "loop2_q9b_cof9", "loop2_q9b_cr2b", "loop2_q9b_dr2n"]


def entries_q9b() -> list[tuple[str, str, str]]:
    e = []
    for c in Q9B_RM:
        e.append(("data/q9b", C + f"outputs/rt/rm/{c}", f"{c}：train / calib / test + eval/report.json（含校准温度）"))
        e.append(("models/q9b", f"adapters/{c}-9b/adapter", f"LoRA：{c}"))
    for f in ("rag_sft_train.jsonl", "rag_sft_holdout.jsonl"):
        e.append(("data/q9b", C + f"outputs/rt/core_9b/{f}", "9B RAG 的 SFT 数据"))
    for d in ("of9", "of9r2"):
        e.append(("data/q9b", C + f"outputs/rt/ops_fill/{d}", f"全 9B 闭环补进 critic 的盲区样本（{d}）"))
    for r in Q9B_EVAL_RAG:
        e.append(("data/q9b", C + f"outputs/rt/core/{r}/eval", f"9B RAG {r}：三套验收原文上的生成 + 9B 金标打分"))
        for f in ("log.jsonl", "quick_eval.jsonl"):
            e.append(("data/q9b", C + f"outputs/rt/core/{r}/run/{f}", f"9B RAG {r}：GRPO 逐步训练日志"))
    e.append(("data/q9b", C + "outputs/rt/core/loop2_prompts_rag-sft-core_9b", "9B 闭环 GRPO 原文池 + 起点参考回答"))
    for s in ("s1c9b", "s2c9b", "s3c9", "s4c9", "s3r2", "s4r2"):
        e.append(("data/q9b", C + f"outputs/rt/gen_ops_grpo/{s}", f"9B 错误生成器 GRPO {s}：逐步日志 / 配置"))
        e.append(("data/q9b", C + f"outputs/rt/core/samples_ops_ev_{s}_rm9.jsonl", f"9B 错误生成器 {s}：留出采样 + 9B 把关打分"))
    e.append(("data/q9b", C + "outputs/rt/core/samples_ops_ev_base9_rm9.jsonl", "9B 基座 + 卡片提示词：留出采样 + 9B 把关打分"))
    for k, v in Q9B_RAG.items():
        e.append(("models/q9b", v, f"LoRA：{k}"))
    for k, v in Q9B_GEN.items():
        e.append(("models/q9b", v, f"LoRA：错误生成器 {k}"))
    return e


# ---------------- 第二批：客服 Agent，单独的仓库 ----------------
CS = C + "outputs/rt/cs/"
APIGEN_EXCLUDE = ("outputs/rt/cs/sft_data", "outputs/rt/cs/apigen_tasks", "external_data/agent/apigen-mt-5k")   # 整个目录不转发
AGENT_MODELS = {   # 发布名 → 共享盘路径
    "agent-critic": {"cs-critic-step-v1": "adapters/cs-critic-step-9b", "cs-critic-step-v2": "adapters/cs-critic-step-v2-9b",
                     "cs-critic-step-v2lm": "adapters/cs-critic-step-v2lm-9b", "cs-critic-step-v3": "adapters/cs-critic-step-v3-9b",
                     "cs-critic-step-v4": "adapters/cs-critic-step-v4-9b", "cs-critic-step-v4lm": "ckpt_bak/cs-critic-step-v4lm",
                     "cs-critic-step-v5lm": "ckpt_bak/cs-critic-step-v5lm", "cs-critic-outcome": "adapters/cs-critic-outcome-9b"},
    "agent-rm": {"cssev__v1": "adapters/cssev__v1-9b/adapter", "csnat2__v1": "adapters/csnat2__v1-9b/adapter", "csopm__v1": "adapters/csopm__v1-9b/adapter",
                 "csdiv__v1": "adapters/csdiv__v1-9b/adapter", "csnat__v1": "adapters/csnat__v1-9b/adapter"},
    "agent-gen": {"cs-gen-cs2": "adapters/gen-cs-grpo-cs2/step49", "cs-gen-cs4": "adapters/gen-cs-grpo-cs4/step100", "cs-gen-cs6": "adapters/gen-cs-grpo-cs6/step150"},
    "agent-policy": {"cs-policy-sft": "adapters/cs-sft-B-9b", "cs-policy-grpo1": "adapters/cs_grpo_lr1e5-9b", "cs-policy-grpo1-v30": "adapters/cs_grpo_lr1e5-v30-9b",
                     "cs-policy-v5b": "adapters/cs_grpo_v5b-9b", "cs-policy-v5b-v20": "adapters/cs_grpo_v5b-v20-9b", "cs-policy-v5b-v40": "adapters/cs_grpo_v5b-v40-9b",
                     "cs-policy-v5c": "adapters/cs_grpo_v5c-9b", "cs-policy-v5c-v80": "adapters/cs_grpo_v5c-v80-9b"},
}


def entries_agent() -> list[tuple[str, str, str]]:
    e = []
    ev = ["base_q9b", "sftB_q9b", "cs_grpo_lr1e5_final_q9b", "cs_grpo_lr1e5_v30_q9b", "cs_grpo_v5b_v20_q9b", "cs_grpo_v5b_v40_q9b",
          "cs_grpo_v5b_final_q9b", "cs_grpo_v5c_v80_q9b", "cs_grpo_v5c_final_q9b"]
    for d in ev:
        e.append(("data/agent-eval", CS + d, f"τ² 零售测试集 40 任务 × 4 次：{d} 的完整轨迹和结果"))
    for d, desc in (("grpo_eval", "策略评测汇总（规则违规、配对比较）"), ("blind", "留出任务的自然轨迹 + 步骤标签（critic 评测集）"),
                    ("claude_arb", "Claude 仲裁的留出轨迹（评测参考，不进训练）"), ("relabel/eval50", "Claude 按新规范盲标的 50 条（评测参考）"),
                    ("relabel/card/gen_cs6/eval5", "v2lm / v4lm / v5lm 验收：自然留出、合成留出、痕迹检验、误报率对齐映射、奖励空跑")):
        e.append(("data/agent-eval", CS + d, desc))
    for d, desc in (("sample_r0", "训练任务上的采样轨迹（9B 原版 / SFT 版）和第一版步骤标签"), ("critic_step", "过程 critic v1 的训练 / 评测数据"),
                    ("critic_outcome", "结果模型的训练 / 评测数据"), ("relabel", "按新规范的 9B 重标、各版过程 critic 的步骤标签（steps_cls_v2–v5）")):
        e.append(("data/agent-label", CS + d, desc))
    for d, desc in (("gen", "错误生成器：提示、留出采样、重打分"), ("gen_label", "错误生成器样本的 Claude 标注（三个打分模型的训练来源）"),
                    ("div", "多样性分类器的 Claude 标注和评测"), ("gen_grpo", "错误生成器 GRPO：逐步日志、配置、训练采样")):
        e.append(("data/agent-synth", CS + d, desc))
    for r in ("csstep__v1", "cssev__v1", "csnat2__v1", "csopm__v1", "csdiv__v1", "csnat__v1"):
        e.append(("data/agent-synth", C + f"outputs/rt/rm/{r}", f"{r}：train / calib / test + eval/report.json"))
    for g, ms in AGENT_MODELS.items():
        for k, v in ms.items():
            e.append(("models/" + g, v, f"LoRA：{k}"))
    return e


AGENT_NAMES = {v: k for ms in AGENT_MODELS.values() for k, v in ms.items()}
RELEASES = {
    "core": {"data_repo": "liao11/claim-critic-data", "model_repo": "liao11/claim-critic-models", "entries": entries,
             "data_tar": {"data/eval": "eval", "data/core": "core", "data/synth": "synth", "data/rm": "rm"},
             "model_tar": {"models/critic": "critic", "models/rag": "rag", "models/gen": "gen", "models/rm": "rm"}},
    "q9b": {"data_repo": "liao11/claim-critic-data", "model_repo": "liao11/claim-critic-models", "entries": entries_q9b,
            "data_tar": {"data/q9b": "q9b"}, "model_tar": {"models/q9b": "q9b"}},
    "agent": {"data_repo": "liao11/claim-critic-agent-data", "model_repo": "liao11/claim-critic-agent-models", "entries": entries_agent,
              "data_tar": {"data/agent-eval": "eval", "data/agent-label": "label", "data/agent-synth": "synth"},
              "model_tar": {"models/agent-critic": "critic", "models/agent-rm": "rm", "models/agent-gen": "gen", "models/agent-policy": "policy"},
              "drop_apigen": True},
}


def find(rel: str, roots: list[str]) -> Path | None:
    """按顺序在几个根目录里找（共享盘优先；没同步到共享盘的结果可能还在某台机器的本地盘上）。"""
    for r in roots:
        for q in (rel, rel.removeprefix(C)):   # 根目录可以是共享盘（含 code/critic_model/），也可以直接是仓库目录
            p = Path(r) / q
            if p.exists():
                return p
    return None


def size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs", default="/root/autodl-fs")
    ap.add_argument("--roots", nargs="*", default=[], help="共享盘之外再找的根目录（如 /root/autodl-tmp，C 前缀之前的部分）")
    ap.add_argument("--release", choices=sorted(RELEASES), default="core")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    roots = [a.fs] + a.roots
    out, tot = [], {}
    for g, rel, desc in RELEASES[a.release]["entries"]():
        p = find(rel, roots)
        ok = p is not None
        sz = size(p) if ok else 0
        out.append({"group": g, "path": rel, "desc": desc, "exists": ok, "found_in": str(p) if ok else "", "bytes": sz})
        t = tot.setdefault(g, [0, 0, 0])
        t[0] += 1; t[1] += ok; t[2] += sz
    Path(a.out or f"/root/autodl-tmp/release_inventory_{a.release}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for g, (n, k, sz) in sorted(tot.items()):
        print(f"{g:14s} {k}/{n} 个存在  {sz / 2**20:9.1f} MB")
    print("MISSING:")
    for x in out:
        if not x["exists"]:
            print("  ", x["path"])


if __name__ == "__main__":
    main()
