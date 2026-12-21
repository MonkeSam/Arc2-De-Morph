import csv
import hashlib

import numpy as np
import pytest
from PIL import Image

import common.embeddings as emb
from common.utils import inv_name


def fake_embeddings(path):
    if "noface" in path:
        raise ValueError(f"Face could not be detected in {path}")
    rng = np.random.default_rng(int(hashlib.md5(path.encode()).hexdigest()[:8], 16))
    v = rng.normal(size=512)
    return np.array([v / np.linalg.norm(v)])


def test_store_caches_fixed_images_on_disk(tmp_path):
    fixed = tmp_path / "orig"
    fixed.mkdir()
    (tmp_path / "orig_out").mkdir()
    calls = []

    def compute(p):
        calls.append(p)
        return fake_embeddings(p)

    a = fixed / "1-11.jpg"
    other = tmp_path / "orig_out" / "x.png"  # same prefix, not fixed
    a.write_bytes(b"a"), other.write_bytes(b"x")
    a, other = str(a), str(other)

    store = emb.EmbeddingStore(tmp_path / "cache", compute=compute, fixed_dirs=[fixed])
    store.get(a), store.get(a), store.get(other)
    assert calls == [a, other]
    files = list((tmp_path / "cache" / emb.NAMESPACE).glob("*.npy"))
    assert len(files) == 1

    fresh = emb.EmbeddingStore(tmp_path / "cache", compute=compute, fixed_dirs=[fixed])
    np.testing.assert_array_equal(fresh.get(a), store.get(a))
    assert calls == [a, other]  # read back from disk


def test_cache_is_per_method_and_per_image_version(tmp_path):
    img = tmp_path / "1-11.jpg"
    img.write_bytes(b"v1")
    calls = []

    def compute(p):
        calls.append(p)
        return fake_embeddings(p)

    emb.EmbeddingStore(tmp_path, "method-a", compute).get(str(img))
    emb.EmbeddingStore(tmp_path, "method-a", compute).get(str(img))
    assert len(calls) == 1
    # Another analysis method never reads method-a's files
    emb.EmbeddingStore(tmp_path, "method-b", compute).get(str(img))
    assert len(calls) == 2
    # A changed image is computed again
    img.write_bytes(b"version 2")
    emb.EmbeddingStore(tmp_path, "method-a", compute).get(str(img))
    assert len(calls) == 3
    assert {p.name for p in tmp_path.iterdir() if p.is_dir()} == {"method-a", "method-b"}


def test_memory_only_store(tmp_path):
    img = tmp_path / "x.jpg"
    img.write_bytes(b"x")
    store = emb.EmbeddingStore(None, compute=fake_embeddings)
    store.get(str(img)), store.get(str(img))
    assert store.misses == 1 and store.hits == 1
    assert list(tmp_path.iterdir()) == [img]


def test_compare_reports_errors(tmp_path):
    store = emb.EmbeddingStore(None, compute=fake_embeddings)
    res, errors = emb.compare(store, {"ok": ("a", "a"), "ko": ("a", "noface")}, 0.5)
    assert res["ok"]["distance"] == pytest.approx(0.0, abs=1e-9) and res["ok"]["verified"]
    assert "ko" not in res and len(errors) == 1


def test_results_csv_resume(tmp_path):
    f = emb.ResultsCsv(tmp_path / "s.csv", ["morph", "pose", "x"], ("morph", "pose"))
    f.init()
    f.append({"morph": "m", "pose": "11", "x": 1})
    f.init()  # must not truncate
    assert f.done() == {("m", "11")}


def _make_dataset(root):
    morphs, orig, inv = root / "m", root / "o", root / "run" / "invslerp" / "C05" / "encoded-slerp"
    for d in (morphs, orig, inv):
        d.mkdir(parents=True)
    img = Image.new("RGB", (16, 16))
    for s in ("7", "81", "180", "126"):
        for p in ("11", "12", "13"):
            img.save(orig / f"{s}-{p}.jpg")
    for c, a in (("7", "81"), ("180", "126")):
        stem = f"M_{c}-11_{a}-11_C05_x"
        img.save(morphs / f"{stem}.png")
        for p in ("11", "12", "13"):
            for removed in (c, a):
                img.save(inv / inv_name(stem, f"{removed}-{p}"))
    return morphs, orig, inv


def test_distance_end_to_end(tmp_path, monkeypatch):
    from distance import distance

    morphs, orig, inv = _make_dataset(tmp_path)
    # 126-13 "has no face": that (morph, pose) must not be written, and be retried later
    monkeypatch.setattr(
        emb, "compute_embeddings",
        lambda p: fake_embeddings(p.replace("126-13", "noface")),
    )
    stats = tmp_path / "run" / "distance_stats"
    argv = ["--morphs", str(morphs), "--original", str(orig), "--algorithm", "05",
            "--extracted", str(inv), "--output", str(stats)]
    distance.main(argv)

    with open(stats / "stats_encoded-slerp_C05.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = {(r["morph"], r["pose"]) for r in rows}
    assert len(rows) == 5 and ("M_180-11_126-11_C05_x", "13") not in keys
    assert all(r["DC_vs_C_distance"] != "" for r in rows)
    assert len(list((tmp_path / "run" / "comparisons" / "C05" / "encoded-slerp").glob("*.png"))) == 6
    assert list((tmp_path / "run" / "embeddings_cache" / emb.NAMESPACE).glob("*.npy"))

    # Second run: only the failed row is attempted again, nothing is duplicated
    distance.main(argv)
    with open(stats / "stats_encoded-slerp_C05.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 5
