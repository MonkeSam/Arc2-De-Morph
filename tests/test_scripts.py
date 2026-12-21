"""Import and argument smoke tests for every script (no models are loaded)."""
import importlib

import pytest

from conftest import STUBBED


@pytest.mark.parametrize("module", [
    "orchestrator",
    "gate_check",
    "demorph.demorph",
    "demorph.bonafide_demorphing",
    "distance.distance",
    "distance.self_distance",
    "common.compare_server",
])
def test_help(module, capsys):
    mod = importlib.import_module(module)
    entry = getattr(mod, "parse_args", None) or mod.main
    with pytest.raises(SystemExit) as e:
        entry(["--help"])
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out


def test_bonafide_uses_demorph_module():
    import demorph.bonafide_demorphing  # noqa: F401
    from demorph.demorph import generate_image, randomize_seed_fn  # noqa: F401


def test_bonafide_jobs(tmp_path):
    from demorph.bonafide_demorphing import collect_jobs

    for name in ("1-11.jpg", "1-12.jpg", "1-13.jpg", "2-12.jpg", "3-11.jpg", "3-13.jpg"):
        (tmp_path / name).write_bytes(b"")
    jobs = [(a.split("/")[-1], b.split("/")[-1]) for a, b in collect_jobs(str(tmp_path))]
    assert jobs == [("1-11.jpg", "1-12.jpg"), ("1-11.jpg", "1-13.jpg"), ("3-11.jpg", "3-13.jpg")]


def test_demorph_jobs(tmp_path):
    from demorph.demorph import collect_jobs

    morphs, orig = tmp_path / "m", tmp_path / "o"
    morphs.mkdir(), orig.mkdir()
    for n in ("M_7-11_81-11_C05_x.png", "M_7-11_81-11_C24_x.png", "M_9-11_81-11_C05_x.png"):
        (morphs / n).write_bytes(b"")
    for n in ("7-12.jpg", "81-12.jpg", "9-11.jpg"):
        (orig / n).write_bytes(b"")
    jobs = collect_jobs(str(morphs), str(orig), "C05", 2)
    assert [j[0].split("/")[-1] for j in jobs] == ["M_7-11_81-11_C05_x.png"]
    assert jobs[0][1].endswith("7-12.jpg") and jobs[0][2].endswith("81-12.jpg")


def test_orchestrator_steps(tmp_path, monkeypatch):
    import orchestrator

    monkeypatch.chdir(tmp_path)
    args = orchestrator.parse_args([
        "--morphs", "m", "--original", "o", "--algorithm", "05",
        "--output", str(tmp_path / "run"), "--sanity_check", "--threshold", "0.6",
    ])
    assert args.morphs == str(tmp_path / "m")
    steps = orchestrator.build_steps(args)
    scripts = [cmd[1].split("/")[-1] for _, cmd in steps]
    assert scripts == ["demorph.py"] * 3 + [
        "bonafide_demorphing.py", "distance.py", "self_distance.py", "gate_check.py"
    ]
    envs = [env for env, _ in steps]
    assert envs == ["arc2face"] * 4 + ["deepface"] * 3
    for _, cmd in steps[:4]:  # demorph steps share the run's cache
        assert cmd[cmd.index("--cache_dir") + 1] == str(tmp_path / "run" / "embeddings_cache")
    gate = steps[-1][1]
    assert gate[gate.index("--threshold") + 1] == "0.6"


@pytest.mark.skipif("torch" in STUBBED, reason="needs torch (arc2face env)")
def test_inverse_slerp_recovers_other_subject():
    import torch

    from demorph.demorph import inverse_slerp

    g = torch.Generator().manual_seed(0)
    a = torch.randn(1, 512, generator=g)
    b = torch.randn(1, 512, generator=g)
    a, b = a / a.norm(), b / b.norm()
    theta = torch.arccos((a * b).sum())
    m = (a + b) / (2 * torch.cos(theta / 2))  # Arc2Morph slerp at t = 0.5
    torch.testing.assert_close(inverse_slerp(m, a), b, atol=1e-5, rtol=1e-5)
    with pytest.raises(NotImplementedError):
        inverse_slerp(m, a, t=0.3)


def test_demorph_caches_identity_embeddings(tmp_path, monkeypatch):
    import numpy as np

    import demorph.demorph as dm

    monkeypatch.setattr(dm, "_id_stores", {})
    calls = []

    def detect(path, pad):
        calls.append((path, pad))
        return np.full((1, 512), float(pad), dtype=np.float32)

    monkeypatch.setattr(dm, "_detect_id_embedding", detect)
    morph, orig = tmp_path / "M_1-11_2-11_C05_x.png", tmp_path / "1-12.jpg"
    morph.write_bytes(b"m"), orig.write_bytes(b"o")
    cache = tmp_path / "cache"

    for _ in range(3):  # e.g. three generations from the same morph
        dm.id_embedding(morph, dm.MORPH_PAD, cache)
        dm.id_embedding(orig, 0, cache)
    assert len(calls) == 2

    monkeypatch.setattr(dm, "_id_stores", {})  # a new process: read from disk
    assert dm.id_embedding(morph, dm.MORPH_PAD, cache)[0, 0] == dm.MORPH_PAD
    assert len(calls) == 2
    folders = {p.name for p in cache.iterdir()}
    assert folders == {f"antelopev2-det640-pad{dm.MORPH_PAD}-v1", "antelopev2-det640-v1"}

    monkeypatch.setattr(dm, "_id_stores", {})
    dm.id_embedding(orig, 0, None)  # --no_cache
    assert len(calls) == 3


def test_demorph_caches_pose_condition(tmp_path, monkeypatch):
    from PIL import Image

    import demorph.demorph as dm

    monkeypatch.setattr(dm, "_pose_memory", {})
    morph = tmp_path / "M_1-11_2-11_C05_x.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(morph)
    calls = []

    def fake_emoca(img):
        calls.append(1)
        return None, Image.new("RGB", (4, 4), (1, 2, 3))

    monkeypatch.setattr(dm, "run_emoca", fake_emoca)
    cache = tmp_path / "cache"
    dm.pose_condition(morph, cache), dm.pose_condition(morph, cache)
    monkeypatch.setattr(dm, "_pose_memory", {})
    cond = dm.pose_condition(morph, cache)
    assert len(calls) == 1
    assert cond.getpixel((0, 0)) == (1, 2, 3)
    assert (cache / dm.POSE_NAMESPACE).is_dir()
