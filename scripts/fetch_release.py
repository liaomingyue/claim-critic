"""下载并解压开源发布的数据和模型，核对 SHA-256。

  pip install huggingface_hub
  python -m scripts.fetch_release --data_repo liao11/claim-critic-data --model_repo liao11/claim-critic-models [--only data|models] [--parts eval core]
  python -m scripts.fetch_release --local /path/to/release        # 已经有本地副本（目录里有 MANIFEST.json 和两个子目录）时直接从本地解压
  python -m scripts.fetch_release --release agent                 # 客服 Agent 部分（另外两个仓库）

要下载哪些包以 MANIFEST.json 的 tars 为准：后来追加的包（如全 9B 闭环的 q9b）不用改脚本。

解压位置：数据解压到仓库根目录（outputs/...、external_data/...），模型解压到仓库根目录的 adapters/。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOS = {"core": ("liao11/claim-critic-data", "liao11/claim-critic-models"),
         "agent": ("liao11/claim-critic-agent-data", "liao11/claim-critic-agent-models")}


def archives(man: dict, ddir: str, mdir: str, only: str | None, parts: list[str] | None) -> list[tuple[str, str]]:
    """清单里的包 → [(所在目录, 文件名)]；按 --only / --parts 过滤。"""
    out = []
    for name in sorted(man["tars"]):
        d, _, fn = name.partition("/")
        kind = "data" if d == ddir else "models" if d == mdir else None
        if kind is None or (only and kind != only):
            continue
        if parts and fn.split(".")[0] not in parts:
            continue
        out.append((d, fn))
    return out


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", choices=sorted(REPOS), default="core")
    ap.add_argument("--data_repo", default="")
    ap.add_argument("--model_repo", default="")
    ap.add_argument("--local", default="", help="本地发布目录（含 MANIFEST.json、claim-critic-data/、claim-critic-models/）")
    ap.add_argument("--only", choices=["data", "models"], default=None)
    ap.add_argument("--parts", nargs="*", default=None, help="只要这些部分，如 eval core critic rag")
    ap.add_argument("--dest", default=str(ROOT))
    a = ap.parse_args()
    a.data_repo = a.data_repo or REPOS[a.release][0]
    a.model_repo = a.model_repo or REPOS[a.release][1]
    ddir, mdir = a.data_repo.split("/")[1], a.model_repo.split("/")[1]
    if a.local:
        base = Path(a.local)
        man = json.loads((base / "MANIFEST.json").read_text(encoding="utf-8"))
        paths = {f"{d}/{fn}": base / d / fn for d, fn in archives(man, ddir, mdir, a.only, a.parts)}
    else:
        from huggingface_hub import hf_hub_download
        man_path = hf_hub_download(a.data_repo, "MANIFEST.json", repo_type="dataset")
        man = json.loads(Path(man_path).read_text(encoding="utf-8"))
        paths = {}
        for d, fn in archives(man, ddir, mdir, a.only, a.parts):
            repo, kind = (a.data_repo, "dataset") if d == ddir else (a.model_repo, "model")
            paths[f"{d}/{fn}"] = Path(hf_hub_download(repo, fn, repo_type=kind))
    dest = Path(a.dest)
    for name, p in paths.items():
        if not p.exists():
            print("missing", name); continue
        print("extract", name)
        with tarfile.open(p) as t:
            try:
                t.extractall(dest, filter="data")
            except TypeError:   # Python < 3.10.12 没有 filter 参数
                t.extractall(dest)
    bad = 0
    for f in man["files"]:
        if f["tar"] not in paths:
            continue
        q = dest / f["path"]
        if not q.exists() or q.stat().st_size != f["bytes"] or sha(q) != f["sha256"]:
            bad += 1
            print("MISMATCH", f["path"])
    print("FETCH_DONE", len(paths), "archives;", "mismatches", bad)


if __name__ == "__main__":
    main()
