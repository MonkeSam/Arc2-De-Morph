import numpy as np
import pandas as pd
import pytest

import gate_check
from common.const import BONAFIDE_FIELDS, FIELDS, THRESHOLD


def _morph_rows(n=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for pose in ("11", "12", "13"):
            row = {"morph": f"M_{i}-11_{i + 50}-11_C05_x", "pose": pose,
                   "criminal": f"{i}-{pose}", "accomplice": f"{i + 50}-{pose}"}
            for col in FIELDS[4:]:
                if col.endswith("_distance"):
                    d = float(rng.uniform(0.3, 1.1))
                    row[col] = d
                    row[col.replace("_distance", "_verified")] = d <= THRESHOLD
            rows.append(row)
    return rows


@pytest.fixture
def experiment(tmp_path, write_csv):
    exp = tmp_path / "run"
    (exp / "invslerp").mkdir(parents=True)
    (exp / "invslerp" / "keep.png").write_bytes(b"x")
    write_csv(exp / "distance_stats" / "stats_encoded-slerp_C05.csv", FIELDS, _morph_rows())
    write_csv(exp / "distance_stats" / "stats_encoded-slerp_C24.csv", FIELDS, _morph_rows(seed=1))
    bona = [
        {"pair": f"{s}-11_REMOVED_{s}-{p}", "subject": s, "target_pose": "11", "removed_pose": p,
         "T_vs_R_distance": 0.4, "T_vs_R_verified": True, "D_vs_T_distance": 0.3,
         "D_vs_T_verified": True, "D_vs_R_distance": 0.5, "D_vs_R_verified": True}
        for s in ("1", "2") for p in ("12", "13")
    ]
    write_csv(exp / "distance_stats" / "stats_encoded-slerp_BONAFIDE.csv", BONAFIDE_FIELDS, bona)
    return exp


@pytest.mark.parametrize("output", [".", "..", "parent"])
def test_refuses_to_overwrite_experiment(experiment, output, monkeypatch):
    monkeypatch.chdir(experiment.parent)
    if output == "parent":
        output = str(experiment.parent)
    with pytest.raises(ValueError):
        gate_check.prepare_summary_dir(output, experiment)
    assert (experiment / "invslerp" / "keep.png").exists()


def test_summary_keeps_unrelated_files(experiment):
    summary = experiment / "stats_summary"
    summary.mkdir()
    (summary / "notes.txt").write_text("mine")
    gate_check.run_gate_check(experiment, plot=False)
    assert (summary / "notes.txt").exists()
    md = (summary / "gate_result.md").read_text()
    assert "Demorph_Verification" in md
    assert "Cross-Generation Comparison" in md
    assert "Target identity preservation" in md


def test_plots_are_written(experiment):
    summary = gate_check.run_gate_check(experiment, plot=True, threshold=0.6)
    names = {p.name for p in (summary / "plots").iterdir()}
    assert {"stats_encoded-slerp_C05.png", "cross_generation_comparison.png"} <= names


def test_failed_comparison_is_not_verified():
    df = pd.DataFrame({
        "pose": [11, 11],
        "DA_vs_A_verified": [True, True],
        "DC_vs_C_verified": [True, np.nan],
    })
    assert gate_check._all_verified(df, ["DA_vs_A_verified", "DC_vs_C_verified"]).tolist() == [True, False]
