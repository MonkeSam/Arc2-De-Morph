import argparse
from pathlib import Path

import pytest

from common import _paths
from common.utils import (
    INV_PATTERN,
    INV_SELF_PATTERN,
    add_common_args,
    inv_name,
    morph_pattern,
    original_name,
    subject_id,
)


def test_morph_pattern_matches_only_its_algorithm():
    m = morph_pattern("C05").match("M_7-11_81-11_C05_encoded-slerp.png")
    assert m and (m["criminal"], m["accomplice"]) == ("7-11", "81-11")
    assert m["stem"] == "M_7-11_81-11_C05_encoded-slerp"
    assert morph_pattern("C24").match("M_7-11_81-11_C05_encoded-slerp.png") is None


def test_inv_name_round_trip():
    name = inv_name("M_7-11_81-11_C05_x", "81-12")
    m = INV_PATTERN.match(name)
    assert (m["stem"], m["subject"], m["pose"]) == ("M_7-11_81-11_C05_x", "81", "12")


def test_inv_self_pattern():
    m = INV_SELF_PATTERN.match(inv_name("1-11", "1-13"))
    assert (m["subj"], m["t_pose"], m["r_subj"], m["r_pose"]) == ("1", "11", "1", "13")


def test_original_name():
    assert subject_id("7-11") == "7"
    assert original_name("7-11", "13") == "7-13.jpg"


def test_resolve_output_dir():
    out = _paths.OUTPUTS_DIR
    assert _paths.resolve_output_dir("run") == str(out / "run")
    assert _paths.resolve_output_dir("outputs/run") == str(out / "run")
    assert _paths.resolve_output_dir("src/outputs/run") == str(out / "run")
    assert _paths.resolve_output_dir("/abs/run") == "/abs/run"


def _common_parser(**kw):
    return add_common_args(argparse.ArgumentParser(), **kw)


def test_algorithm_must_be_two_digits():
    args = _common_parser().parse_args(
        ["--morphs", "m", "--original", "o", "--output", "x", "--algorithm", "05"]
    )
    assert args.algorithm == "05"
    with pytest.raises(SystemExit):
        _common_parser().parse_args(
            ["--morphs", "m", "--original", "o", "--output", "x", "--algorithm", "C05"]
        )


def test_threshold_is_optional():
    argv = ["--morphs", "m", "--original", "o", "--output", "x", "--algorithm", "05"]
    assert not hasattr(_common_parser(with_threshold=False).parse_args(argv), "threshold")


def test_importing_paths_does_not_change_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import importlib

    importlib.reload(_paths)
    assert Path.cwd() == tmp_path
