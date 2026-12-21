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
