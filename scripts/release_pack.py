"""开源发布打包：按 release_inventory 的清单，在 GPU 机上把数据和模型打成 tar，并写 MANIFEST.json（逐文件 SHA-256）。

  python -m scripts.release_pack [--release core|q9b|agent] [--fs /root/autodl-fs] [--roots /root/autodl-tmp/critic_model] [--out /root/autodl-tmp/release]
  第二批追加到已有仓库时（q9b）：--merge_manifest <已发布的 MANIFEST.json>，新清单 = 旧清单 + 这次的包

  agent：APIGen-MT（CC-BY-NC-4.0）不转发：APIGEN_EXCLUDE 里的目录整个跳过；其余 .jsonl / .jsonl.gz 逐行去掉含 "apigen" 的行
  （task_id / episode_id / split 带 apigen 前缀的都是从 APIGen-MT 对话改出来的），清单里记下每个文件去掉了多少行。
  非 core 的模型目录跳过中间检查点（epoch1/ epoch2/ 等），只发最终权重。

产出（--out 下）：
  claim-critic-data/{eval,core,synth,rm,ragtruth}.tar.gz   成员路径 = 仓库相对路径（outputs/...、external_data/...），在仓库根目录解压即可
  claim-critic-models/{critic,rag,gen,rm}.tar               成员路径 = adapters/<名字>/...（safetensors 不再压缩）
  MANIFEST.json                                            每个文件：所在 tar、路径、字节数、SHA-256、分组、说明
不打包：
  RAGTruth++（blue-guardrails/ragtruth-plus-plus，数据卡未写许可证）派生的测试集 / 校准集，用 ragtruth/rtpp.py 从原地址自建
  基座模型（MiniCPM5-2B、Qwen3.5-9B），只发 LoRA
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from scripts.release_inventory import AGENT_NAMES, APIGEN_EXCLUDE, C, RELEASES, find

SKIP_NAMES = {"labels_raw.jsonl"}   # Claude 原始返回（已解析进 labels.jsonl）
MODEL_SKIP_DIRS = {"epoch1", "epoch2", "epoch3", "optimizer", "trainer_state"}   # 中间检查点，非 core 的发布不带


def is_rtpp(p: Path) -> bool:
    """RAGTruth++ 派生的集合：第一行没有 origin、有 coarse / claude 字段（rm1/test.jsonl 和各 critic 目录下的 test.jsonl）。"""
    if p.suffix != ".jsonl" or p.name not in ("test.jsonl", "calib.jsonl"):
        return False
    with open(p, encoding="utf-8") as f:
        first = f.readline()
    try:
        x = json.loads(first)
    except ValueError:
        return False
    return "origin" not in x and "coarse" in x


def model_name(rel: str) -> str:
    """共享盘路径 → 发布后的 adapters/<名字>。"""
    if rel in AGENT_NAMES:
        return f"adapters/{AGENT_NAMES[rel]}"
    if rel.startswith("adapters/"):
        parts = rel.split("/")
        name = parts[1].removesuffix("-mc").removesuffix("-9b")
        rest = "/".join(parts[2:])
        if rest.startswith("step"):
            return f"adapters/{name}/{rest.split('/')[0]}"
        return f"adapters/{name}"
    if "gen_v2_grpo/g1/ckpt/step50" in rel:
        return "adapters/gen-g1/step50"
    return "adapters/" + Path(rel).name


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def drop_row(line: bytes) -> bool:
    """APIGen-MT 派生的行：task_id / episode_id / split / 来源字段里带 apigen。"""
    return b"apigen" in line.lower()


def apigen_excluded(arc: str) -> bool:
    return any(arc == x or arc.startswith(x + "/") for x in APIGEN_EXCLUDE)


def filter_rows(src: Path, dst: Path) -> tuple[int, int]:
    """逐行去掉 APIGen 派生的行，写到 dst；返回 (保留, 去掉)。"""
    op = gzip.open if src.name.endswith(".gz") else open
    keep = drop = 0
    with op(src, "rb") as fi, op(dst, "wb") as fo:
        for line in fi:
            if drop_row(line):
                drop += 1
            else:
                fo.write(line)
                keep += 1
    return keep, drop


def merge_manifest(old: dict, new_files: list, new_tars: dict, skipped: list) -> dict:
    """追加发布：旧清单里不是这次重打的包原样保留，这次的包整体替换。"""
    files = [f for f in old.get("files", []) if f["tar"] not in new_tars] + new_files
    tars = {k: v for k, v in old.get("tars", {}).items() if k not in new_tars}
    tars.update(new_tars)
    return {"files": files, "tars": tars, "skipped": old.get("skipped", []) + skipped}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", choices=sorted(RELEASES), default="core")
    ap.add_argument("--fs", default="/root/autodl-fs")
    ap.add_argument("--roots", nargs="*", default=[], help="共享盘之外再找的根目录（可以直接是仓库目录）")
    ap.add_argument("--out", default="/root/autodl-tmp/release")
    ap.add_argument("--merge_manifest", default="", help="已发布的 MANIFEST.json：追加发布时和这次的合并")
    ap.add_argument("--cards", default="", help="scripts.model_cards --cards_dir 的输出：每个模型的 README.md + training.json，替换 PEFT 自带的空模板")
    a = ap.parse_args()
    R = RELEASES[a.release]
    fs, out, roots = Path(a.fs), Path(a.out), [a.fs] + a.roots
    ddir, mdir = R["data_repo"].split("/")[1], R["model_repo"].split("/")[1]
    (out / ddir).mkdir(parents=True, exist_ok=True)
    (out / mdir).mkdir(parents=True, exist_ok=True)
    tmp = out / "_filtered"
    tars, manifest, skipped = {}, [], []
    apigen = R.get("drop_apigen", False)

    def tar_for(group: str) -> tuple[tarfile.TarFile, str]:
        if group in R["data_tar"]:
            name, mode = f"{ddir}/{R['data_tar'][group]}.tar.gz", "w:gz"
        else:
            name, mode = f"{mdir}/{R['model_tar'][group]}.tar", "w"
        if name not in tars:
            tars[name] = tarfile.open(out / name, mode)
        return tars[name], name

    def add(group: str, src: Path, arc: str, desc: str) -> None:
        files = sorted(f for f in src.rglob("*") if f.is_file()) if src.is_dir() else [src]
        t, tname = tar_for(group)
        for f in files:
            member = arc if not src.is_dir() else f"{arc}/{f.relative_to(src).as_posix()}"
            rel_parts = set(f.relative_to(src).parts[:-1]) if src.is_dir() else set()
            if f.name in SKIP_NAMES or is_rtpp(f) or (group.startswith("models/") and a.cards and f.name == "README.md") \
                    or (a.release != "core" and group.startswith("models/") and rel_parts & MODEL_SKIP_DIRS) \
                    or (apigen and apigen_excluded(member)):
                skipped.append(str(f))
                continue
            rec = {"tar": tname, "path": member, "group": group, "desc": desc}
            if apigen and (f.name.endswith(".jsonl") or f.name.endswith(".jsonl.gz")):
                tmp.mkdir(parents=True, exist_ok=True)
                g = tmp / f.name
                keep, drop = filter_rows(f, g)
                if not drop:
                    g.unlink()
                else:
                    rec["dropped_apigen_rows"] = drop
                    if keep == 0:
                        skipped.append(f"APIGEN-ONLY {f}")
                        g.unlink()
                        continue
                    f = g
            t.add(f, arcname=member)
            rec.update({"bytes": f.stat().st_size, "sha256": sha(f)})
            manifest.append(rec)
            if f.parent == tmp:
                f.unlink()

    for group, rel, desc in R["entries"]():
        src = find(rel, roots)
        if src is None:
            skipped.append(f"MISSING {rel}")
            continue
        if group.startswith("data/"):
            add(group, src, rel.removeprefix(C), desc)
        else:
            add(group, src, model_name(rel), desc)
            card = Path(a.cards) / model_name(rel) if a.cards else None
            if card and (card / "README.md").exists():   # 每个模型的训练数据 / 配置说明（docs/MODELS.md 同源）
                for f in ("README.md", "training.json"):
                    add(group, card / f, f"{model_name(rel)}/{f}", "模型说明：训练数据和训练配置")
    # RAGTruth 原件（MIT）：只在第一批
    rt = fs / C / "external_data/ragtruth"
    if a.release == "core" and rt.exists():
        tars["claim-critic-data/ragtruth.tar.gz"] = tarfile.open(out / "claim-critic-data/ragtruth.tar.gz", "w:gz")
        for f in sorted(x for x in rt.rglob("*") if x.is_file()):
            arc = "external_data/ragtruth/" + f.relative_to(rt).as_posix()
            tars["claim-critic-data/ragtruth.tar.gz"].add(f, arcname=arc)
            manifest.append({"tar": "claim-critic-data/ragtruth.tar.gz", "path": arc, "bytes": f.stat().st_size, "sha256": sha(f),
                             "group": "data/ragtruth", "desc": "RAGTruth 原件（github.com/ParticleMedia/RAGTruth，MIT）"})
    for t in tars.values():
        t.close()
    shutil.rmtree(tmp, ignore_errors=True)
    sizes = {k: (out / k).stat().st_size for k in tars}
    man = {"files": manifest, "tars": sizes, "skipped": skipped}
    if a.merge_manifest:
        man = merge_manifest(json.loads(Path(a.merge_manifest).read_text(encoding="utf-8")), manifest, sizes, skipped)
    (out / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in sorted(sizes.items()):
        print(f"{k:48s} {v / 2**20:9.1f} MB")
    print("files", len(manifest), "skipped", len(skipped), "apigen rows dropped", sum(f.get("dropped_apigen_rows", 0) for f in manifest))
    for s in skipped[:40]:
        print("  skip", s)


if __name__ == "__main__":
    main()
