"""发布工具：分批发布、APIGen 过滤、清单合并、按清单选包。"""
import gzip
import hashlib
import json
import tarfile

from scripts import release_pack as rp
from scripts.fetch_release import archives
from scripts.release_inventory import AGENT_MODELS, C, RELEASES, entries, find


def test_releases_have_unique_paths_and_known_groups():
    for name, r in RELEASES.items():
        e = r["entries"]()
        groups = set(r["data_tar"]) | set(r["model_tar"])
        assert all(g in groups for g, _, _ in e), name
        paths = [p for _, p, _ in e]
        assert len(paths) == len(set(paths)), name


def test_core_entries_unchanged_count():
    # 第一批已经发布，清单不能变
    assert len(entries()) == 216


def test_agent_release_never_lists_apigen_dirs():
    for _, p, _ in RELEASES["agent"]["entries"]():
        assert not rp.apigen_excluded(p.removeprefix(C)), p
    assert rp.apigen_excluded("outputs/rt/cs/sft_data/sft_B.jsonl")
    assert rp.apigen_excluded("external_data/agent/apigen-mt-5k/README.md")
    assert not rp.apigen_excluded("outputs/rt/cs/sft_data_other/x.jsonl")


def test_model_names():
    assert rp.model_name("ckpt_bak/cs-critic-step-v5lm") == "adapters/cs-critic-step-v5lm"
    assert rp.model_name("adapters/cs-sft-B-9b") == "adapters/cs-policy-sft"
    assert rp.model_name("adapters/sev__v4_9b-9b/adapter") == "adapters/sev__v4_9b"
    assert rp.model_name("adapters/9b-grpo-r3_core_q9b_cof9/step100") == "adapters/9b-grpo-r3_core_q9b_cof9/step100"
    assert rp.model_name("adapters/rm1__core-mc/adapter") == "adapters/rm1__core"   # 第一批的命名不变
    names = [rp.model_name(v) for ms in AGENT_MODELS.values() for v in ms.values()]
    assert len(names) == len(set(names))


def test_filter_rows_plain_and_gz(tmp_path):
    rows = [{"task_id": "12", "x": 1}, {"task_id": "apigen_retail_2109"}, {"split": "probe_apigen"}, {"task_id": "7"}]
    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    src = tmp_path / "a.jsonl"
    src.write_bytes(raw)
    assert rp.filter_rows(src, tmp_path / "b.jsonl") == (2, 2)
    kept = [json.loads(x) for x in (tmp_path / "b.jsonl").read_text().splitlines()]
    assert [r.get("task_id") for r in kept] == ["12", "7"]
    gz = tmp_path / "a.jsonl.gz"
    with gzip.open(gz, "wb") as f:
        f.write(raw)
    assert rp.filter_rows(gz, tmp_path / "b.jsonl.gz") == (2, 2)


def test_merge_manifest_replaces_rewritten_tars_only():
    old = {"files": [{"tar": "d/eval.tar.gz", "path": "a"}, {"tar": "d/q9b.tar.gz", "path": "stale"}],
           "tars": {"d/eval.tar.gz": 10, "d/q9b.tar.gz": 5}, "skipped": ["s0"]}
    new = rp.merge_manifest(old, [{"tar": "d/q9b.tar.gz", "path": "fresh"}], {"d/q9b.tar.gz": 7}, ["s1"])
    assert [f["path"] for f in new["files"]] == ["a", "fresh"]
    assert new["tars"] == {"d/eval.tar.gz": 10, "d/q9b.tar.gz": 7}
    assert new["skipped"] == ["s0", "s1"]


def test_archives_follow_manifest():
    man = {"tars": {"claim-critic-data/eval.tar.gz": 1, "claim-critic-data/q9b.tar.gz": 1, "claim-critic-models/q9b.tar": 1,
                    "claim-critic-models/rag.tar": 1, "other/x.tar": 1}}
    allp = archives(man, "claim-critic-data", "claim-critic-models", None, None)
    assert ("claim-critic-data", "q9b.tar.gz") in allp and ("other", "x.tar") not in allp
    assert archives(man, "claim-critic-data", "claim-critic-models", "models", ["q9b"]) == [("claim-critic-models", "q9b.tar")]


def test_find_accepts_fs_or_repo_root(tmp_path):
    rel = C + "outputs/rt/cs/x.jsonl"
    repo = tmp_path / "repo"
    (repo / "outputs/rt/cs").mkdir(parents=True)
    (repo / "outputs/rt/cs/x.jsonl").write_text("{}\n")
    assert find(rel, [str(tmp_path / "fs"), str(repo)]) == repo / "outputs/rt/cs/x.jsonl"
    assert find(rel, [str(tmp_path / "fs")]) is None


def test_pack_agent_end_to_end(tmp_path, monkeypatch):
    """小型的 agent 发布：APIGen 行被去掉、整目录被跳过、中间检查点不进模型包、清单 SHA 和包里内容一致。"""
    fs = tmp_path / "fs"
    cs = fs / C / "outputs/rt/cs"
    (cs / "blind").mkdir(parents=True)
    (cs / "blind/steps.jsonl").write_text('{"task_id": "3"}\n{"task_id": "apigen_retail_1"}\n')
    (cs / "sft_data").mkdir()
    (cs / "sft_data/sft_B.jsonl").write_text('{"x": 1}\n')
    ad = fs / "ckpt_bak/cs-critic-step-v5lm"
    (ad / "epoch1").mkdir(parents=True)
    (ad / "adapter_model.safetensors").write_bytes(b"w")
    (ad / "epoch1/adapter_model.safetensors").write_bytes(b"old")
    fake = [("data/agent-eval", C + "outputs/rt/cs/blind", "t"), ("data/agent-eval", C + "outputs/rt/cs/sft_data", "t"),
            ("models/agent-critic", "ckpt_bak/cs-critic-step-v5lm", "t")]
    monkeypatch.setitem(RELEASES["agent"], "entries", lambda: fake)
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["x", "--release", "agent", "--fs", str(fs), "--out", str(out)])
    rp.main()
    man = json.loads((out / "MANIFEST.json").read_text())
    paths = {f["path"]: f for f in man["files"]}
    assert set(paths) == {"outputs/rt/cs/blind/steps.jsonl", "adapters/cs-critic-step-v5lm/adapter_model.safetensors"}
    assert paths["outputs/rt/cs/blind/steps.jsonl"]["dropped_apigen_rows"] == 1
    with tarfile.open(out / "claim-critic-agent-data/eval.tar.gz") as t:
        body = t.extractfile("outputs/rt/cs/blind/steps.jsonl").read()
    assert b"apigen" not in body
    assert hashlib.sha256(body).hexdigest() == paths["outputs/rt/cs/blind/steps.jsonl"]["sha256"]
    assert not (out / "_filtered").exists()


def test_registries_cover_packed_models():
    """登记表（生成模型卡）和打包工具给的模型名要一一对上，否则发布包里会有没有说明的模型。"""
    import yaml
    from scripts.model_cards import release_dir
    for release, reg in (("q9b", "configs/release_models.yaml"), ("agent", "configs/release_models_agent.yaml")):
        names = {release_dir(m["name"]) for m in yaml.safe_load(open(reg, encoding="utf-8"))["models"]}
        packed = {rp.model_name(p) for g, p, _ in RELEASES[release]["entries"]() if g.startswith("models/")}
        assert packed <= names, (release, sorted(packed - names))
