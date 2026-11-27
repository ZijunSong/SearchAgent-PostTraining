"""hotpot.py / musique.py 下载与校验测试（monkeypatch 网络层，不真实下载）。

覆盖：续传跳过、失败列明确文件名、断点 Range 续传、schema+sha256 校验、
官方 download_data.sh 路径与镜像回退、版本不混、load_questions 规范化。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from search_agent_latency.data import hotpot as hotpot_mod
from search_agent_latency.data import musique as musique_mod
from search_agent_latency.utils.hashing import sha256_file


def hotpot_row(i: int, split: str) -> dict:
    return {
        "id": f"{split}_{i}",
        "question": f"Question {split} {i}?",
        "answer": "ans",
        "type": "bridge",
        "level": "easy",
        "context": [["Doc A", ["s1.", "s2."]], {"title": "Doc B", "sentences": ["t1."]}],
        "supporting_facts": [["Doc A", 0], {"title": "Doc B", "sent_id": 0}],
    }


HOTPOT_ROWS = {
    "train": [hotpot_row(i, "train") for i in range(3)],
    "validation": [hotpot_row(i, "validation") for i in range(2)],
}


def musique_row(i: int) -> dict:
    return {
        "id": f"2hop__x_{i}",
        "question": f"Question {i}?",
        "answer": "ans",
        "answer_aliases": ["alias"],
        "answerable": True,
        "question_decomposition": [],
        "paragraphs": [
            {"idx": f"p{i}::0", "title": "T0", "paragraph_text": "text0", "is_supporting": True},
            {"idx": f"p{i}::1", "title": "T1", "paragraph_text": "text1", "is_supporting": False},
        ],
    }


MUSIQUE_ROWS = [musique_row(i) for i in range(3)]


def _rows_to_jsonl_text(rows: list[dict]) -> str:
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"


# ---------------------------------------------------------------------------
# HotpotQA
# ---------------------------------------------------------------------------

def test_hotpot_download_skip_resume_and_force(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    def fake_fetch(repo, config, split, cache_dir, revision):
        calls.append(split)
        return list(HOTPOT_ROWS[split])

    monkeypatch.setattr(hotpot_mod, "_fetch_split_rows", fake_fetch)
    manifest = hotpot_mod.download(tmp_path)
    assert sorted(calls) == ["train", "validation"]
    assert manifest["failed_files"] == []
    assert manifest["repo"] == "hotpotqa/hotpot_qa" and manifest["config"] == "distractor"
    for split in ("train", "validation"):
        entry = manifest["files"][split]
        assert Path(entry["path"]).exists()
        assert entry["sha256"] == sha256_file(entry["path"])
        assert entry["rows"] == len(HOTPOT_ROWS[split])

    # 续传：已完成文件跳过，不再抓取
    calls.clear()
    hotpot_mod.download(tmp_path)
    assert calls == []
    assert hotpot_mod.verify(tmp_path) is True

    # force 重新下载
    calls.clear()
    hotpot_mod.download(tmp_path, force=True)
    assert sorted(calls) == ["train", "validation"]


def test_hotpot_download_failure_names_file_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []
    state = {"fail_validation": True}

    def fake_fetch(repo, config, split, cache_dir, revision):
        calls.append(split)
        if split == "validation" and state["fail_validation"]:
            raise RuntimeError("network down")
        return list(HOTPOT_ROWS[split])

    monkeypatch.setattr(hotpot_mod, "_fetch_split_rows", fake_fetch)
    with pytest.raises(hotpot_mod.DownloadError) as excinfo:
        hotpot_mod.download(tmp_path)
    err = excinfo.value
    assert err.failed_files == ["hotpotqa_distractor_validation.jsonl"]  # 失败列明确文件名
    assert (tmp_path / "hotpotqa_distractor_train.jsonl").exists()  # 成功文件保留
    assert not (tmp_path / "hotpotqa_distractor_validation.jsonl").exists()
    assert hotpot_mod.verify(tmp_path) is False  # 不完整不算通过

    # 续传：只重试失败文件
    state["fail_validation"] = False
    calls.clear()
    manifest = hotpot_mod.download(tmp_path)
    assert calls == ["validation"]
    assert manifest["failed_files"] == []
    assert hotpot_mod.verify(tmp_path) is True


def test_hotpot_verify_detects_corruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        hotpot_mod, "_fetch_split_rows", lambda repo, config, split, cache_dir, revision: list(HOTPOT_ROWS[split])
    )
    hotpot_mod.download(tmp_path)
    assert hotpot_mod.verify(tmp_path) is True
    train = tmp_path / "hotpotqa_distractor_train.jsonl"
    train.write_text(train.read_text(encoding="utf-8") + "\n{broken\n", encoding="utf-8")
    assert hotpot_mod.verify(tmp_path) is False


def test_hotpot_load_questions_normalizes(tmp_path: Path):
    path = tmp_path / "hotpotqa_distractor_train.jsonl"
    path.write_text(_rows_to_jsonl_text(HOTPOT_ROWS["train"]), encoding="utf-8")
    qs = hotpot_mod.load_questions(path)
    assert len(qs) == 3
    q = qs[0]
    assert q["query_id"] == "hotpot:train_0"
    assert q["dataset"] == "hotpotqa" and q["split"] == "train"
    assert q["support_level"] == "sentence"
    assert q["supporting_facts"] == [{"title": "Doc A", "sent_id": 0}, {"title": "Doc B", "sent_id": 0}]
    assert q["context"][0] == {"title": "Doc A", "sentences": ["s1.", "s2."]}
    assert q["context"][1] == {"title": "Doc B", "sentences": ["t1."]}  # HF dict 形态也可解析
    assert q["type"] == "bridge" and q["level"] == "easy"

    bad = tmp_path / "hotpotqa_distractor_validation.jsonl"
    bad.write_text(json.dumps({"id": "x", "question": "q"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid hotpot row"):
        hotpot_mod.load_questions(bad)


# ---------------------------------------------------------------------------
# MuSiQue
# ---------------------------------------------------------------------------

def test_musique_official_download_and_skip(tmp_path: Path):
    def fake_fetch_text(url: str) -> str:
        assert "download_data.sh" in url
        return "#!/bin/bash\nwget https://example.com/release/musique_ans_v1.0_dev.jsonl\n"

    def fake_fetch_download(url: str, dest: Path) -> Path:
        assert url.endswith("musique_ans_v1.0_dev.jsonl")
        dest.write_text(_rows_to_jsonl_text(MUSIQUE_ROWS), encoding="utf-8")
        return dest

    manifest = musique_mod.download(tmp_path, fetch_text=fake_fetch_text, fetch_download=fake_fetch_download)
    assert manifest["source"] == "official"
    assert manifest["source_repo"] == "https://github.com/stonybrooknlp/musique"
    entry = manifest["files"]["dev"]
    assert entry["file"] == "musique_ans_v1.0_dev.jsonl"
    assert entry["sha256"] == sha256_file(entry["path"])
    assert entry["rows"] == len(MUSIQUE_ROWS)
    assert musique_mod.verify(tmp_path) is True

    # 已完成：即使官方/镜像都不可达也直接返回（续传跳过）
    def boom(url: str) -> str:
        raise RuntimeError("offline")

    again = musique_mod.download(tmp_path, fetch_text=boom)
    assert again["source"] == "official"


def test_musique_official_archive_extraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import io
    import tarfile

    def fake_fetch_text(url: str) -> str:
        return "bash download_data.sh -> https://example.com/musique_ans_v1.0_dev.tar.gz\n"

    def fake_fetch_download(url: str, dest: Path) -> Path:
        assert url.endswith(".tar.gz")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            payload = _rows_to_jsonl_text(MUSIQUE_ROWS).encode("utf-8")
            info = tarfile.TarInfo(name="musique_ans_v1.0_dev.jsonl")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
        dest.write_bytes(buf.getvalue())
        return dest

    manifest = musique_mod.download(tmp_path, fetch_text=fake_fetch_text, fetch_download=fake_fetch_download)
    assert manifest["source"] == "official"
    assert musique_mod.verify(tmp_path) is True
    assert manifest["files"]["dev"]["rows"] == len(MUSIQUE_ROWS)


def test_musique_mirror_fallback_and_total_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def boom(url: str) -> str:
        raise RuntimeError("official unreachable")

    def fake_mirror(dest: Path, revision: str | None = None) -> dict:
        dest.write_text(_rows_to_jsonl_text(MUSIQUE_ROWS), encoding="utf-8")
        return {"source": "hf_mirror", "source_repo": "dgslibisey/MuSiQue", "source_url": "hf://datasets/dgslibisey/MuSiQue/musique_ans_v1.0_dev.jsonl"}

    monkeypatch.setattr(musique_mod, "_download_mirror", fake_mirror)
    manifest = musique_mod.download(tmp_path, fetch_text=boom)
    assert manifest["source"] == "hf_mirror"  # 记录镜像来源
    assert manifest["source_repo"] == "dgslibisey/MuSiQue"
    assert musique_mod.verify(tmp_path) is True

    # 官方与镜像都失败 -> 失败列明确文件名
    def boom_mirror(dest: Path, revision: str | None = None) -> dict:
        raise RuntimeError("mirror unreachable")

    monkeypatch.setattr(musique_mod, "_download_mirror", boom_mirror)
    with pytest.raises(musique_mod.DownloadError) as excinfo:
        musique_mod.download(tmp_path / "fresh", fetch_text=boom)
    assert excinfo.value.failed_files == ["musique_ans_v1.0_dev.jsonl"]


def test_musique_official_gdown_zip(tmp_path: Path):
    """官方 download_data.sh 实际形态：gdown Google Drive 的 musique_v1.0.zip。"""
    import io
    import zipfile

    def fake_fetch_text(url: str) -> str:
        return (
            "#!/bin/bash\n"
            'ZIP_NAME="musique_v1.0.zip"\n'
            "gdown --id 1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h --output $ZIP_NAME\n"
            "unzip $(basename $ZIP_NAME)\n"
        )

    def fake_fetch_download(url: str, dest: Path) -> Path:
        assert "1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h" in url
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("data/musique_ans_v1.0_dev.jsonl", _rows_to_jsonl_text(MUSIQUE_ROWS))
        dest.write_bytes(buf.getvalue())
        return dest

    manifest = musique_mod.download(tmp_path, fetch_text=fake_fetch_text, fetch_download=fake_fetch_download)
    assert manifest["source"] == "official"
    assert manifest["source_asset"] == "musique_v1.0.zip"
    assert manifest["files"]["dev"]["rows"] == len(MUSIQUE_ROWS)
    assert musique_mod.verify(tmp_path) is True


def test_musique_download_url_range_resume(tmp_path: Path):
    dest = tmp_path / "asset.bin"
    (tmp_path / "asset.bin.part").write_bytes(b"abc")  # 断点文件
    seen_starts: list[int] = []

    def fake_fetch(url: str, start: int):
        seen_starts.append(start)
        return 206, b"def"

    musique_mod._download_url("https://example.com/asset.bin", dest, fetch=fake_fetch)
    assert dest.read_bytes() == b"abcdef"
    assert seen_starts == [3]

    # 服务端不支持 Range（200）：从头覆盖
    dest2 = tmp_path / "asset2.bin"
    (tmp_path / "asset2.bin.part").write_bytes(b"stale")
    musique_mod._download_url("https://example.com/asset2.bin", dest2, fetch=lambda url, start: (200, b"FULL"))
    assert dest2.read_bytes() == b"FULL"


def test_musique_load_questions_paragraph_support(tmp_path: Path):
    path = tmp_path / "musique_ans_v1.0_dev.jsonl"
    path.write_text(_rows_to_jsonl_text(MUSIQUE_ROWS), encoding="utf-8")
    qs = musique_mod.load_questions(path)
    assert len(qs) == 3
    q = qs[0]
    assert q["query_id"] == "musique:2hop__x_0"
    assert q["dataset"] == "musique" and q["split"] == "dev"
    assert q["support_level"] == "paragraph"
    # 段落级 supporting 映射（保留官方 paragraph idx），不伪造句级 gold
    assert q["supporting_facts"] == [{"title": "T0", "paragraph_idx": "p0::0"}]
    assert all("sent_id" not in f for f in q["supporting_facts"])
    assert q["paragraphs"][0]["idx"] == "p0::0"
    assert q["paragraphs"][0]["is_supporting"] is True
    assert q["type"] is None and q["level"] is None
    assert q["answerable"] is True
    assert q["answer_aliases"] == ["alias"]


def test_musique_verify_pins_version_and_rejects_schema_drift(tmp_path: Path):
    def fake_fetch_text(url: str) -> str:
        return "https://example.com/musique_ans_v1.0_dev.jsonl\n"

    def fake_fetch_download(url: str, dest: Path) -> Path:
        dest.write_text(_rows_to_jsonl_text(MUSIQUE_ROWS), encoding="utf-8")
        return dest

    manifest = musique_mod.download(tmp_path, fetch_text=fake_fetch_text, fetch_download=fake_fetch_download)
    assert musique_mod.verify(tmp_path) is True

    import json as _json

    mp = musique_mod.manifest_path(tmp_path)
    data = _json.loads(mp.read_text(encoding="utf-8"))
    data["schema_version"] = "musique_ans_v2.0"  # 混版本必须拒绝
    mp.write_text(_json.dumps(data), encoding="utf-8")
    assert musique_mod.verify(tmp_path) is False


def test_normalize_parquet_struct_rows():
    """HF parquet struct 列式 -> 经典 list 形；已是 list 形的行原样保留。"""
    rows = [
        {"id": "x", "question": "q", "answer": "a", "type": "bridge", "level": "hard",
         "context": {"title": ["A", "B"], "sentences": [["a0", "a1"], ["b0"]]},
         "supporting_facts": {"title": ["A"], "sent_id": [1]}},
        {"id": "y", "question": "q2", "answer": "a2", "type": "comparison", "level": "hard",
         "context": [["C", ["c0"]]],
         "supporting_facts": [["C", 0]]},
    ]
    out = hotpot_mod._normalize_parquet_rows(rows)
    assert out[0]["context"] == [["A", ["a0", "a1"]], ["B", ["b0"]]]
    assert out[0]["supporting_facts"] == [["A", 1]]
    assert out[1]["context"] == [["C", ["c0"]]]
    assert out[1]["supporting_facts"] == [["C", 0]]
    # 归一化后全量 schema 校验通过
    assert hotpot_mod._validate_raw_row(out[0]) == []
    assert hotpot_mod._validate_raw_row(out[1]) == []
