import common._paths
import argparse
import os
from pathlib import Path

import pandas as pd

from common._paths import resolve_output_dir
from common.const import column

MORPH_GATE_COLS = tuple(
    column(k, "verified") for k in ("M_vs_C", "M_vs_A", "DC_vs_A", "DA_vs_C")
)
MORPH_EFF_COLS = tuple(column(k, "verified") for k in ("DA_vs_A", "DC_vs_C"))

BONAFIDE_GATE_COLS = tuple(column(k, "verified") for k in ("T_vs_R", "D_vs_R"))
BONAFIDE_EFF_COLS = tuple(column(k, "verified") for k in ("D_vs_T",))


def _resolve_path(raw_path: str) -> str:
    """Resolve relative paths against ROOT if existing, otherwise inside src/outputs/."""
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return str(p)
    return resolve_output_dir(raw_path)


def _verified_series(df: pd.DataFrame, key: str) -> pd.Series:
    return df[key].fillna(False).astype(bool)


def analyze_morph(df: pd.DataFrame, out) -> None:
    total = len(df.index)
    if total == 0:
        print("Empty CSV, skipping.\n", file=out)
        return

    print(
        "Gate passed (lower is better)\tthreshold set during distance evaluation\n",
        file=out,
    )
    for key in MORPH_GATE_COLS:
        passed = int(_verified_series(df, key).sum())
        percentile = (100.0 * passed) / total
        print(f"{key}\n{passed} are verified \nSUCCEEDED {percentile:.2f}%\n", file=out)

    print("Checking extracted faces...", file=out)
    for key in MORPH_EFF_COLS:
        passed = int(_verified_series(df, key).sum())
        percentile = (100.0 * passed) / total
        label = " ".join(key.split("_")[:3])
        print(f"{label} efficency = {percentile:.2f}%", file=out)

    both = int(
        pd.concat([_verified_series(df, k) for k in MORPH_EFF_COLS], axis=1)
        .all(axis=1)
        .sum()
    )
    global_pct = (100.0 * both) / total
    print(
        f"\nGlobal efficency is {global_pct:.2f}%\t#Couples of images where both demorphed subjects match their originals\n",
        file=out,
    )


def analyze_bonafide(df: pd.DataFrame, out) -> None:
    total = len(df.index)
    if total == 0:
        print("Empty CSV, skipping.\n", file=out)
        return

    print(
        "Cross-pose checks (baseline vs removed pose)\tthreshold set during distance evaluation\n",
        file=out,
    )
    for key in BONAFIDE_GATE_COLS:
        passed = int(_verified_series(df, key).sum())
        percentile = (100.0 * passed) / total
        print(f"{key}\n{passed} are verified \nSUCCEEDED {percentile:.2f}%\n", file=out)

    print("Checking extracted faces (target identity preservation)...", file=out)
    target_key = BONAFIDE_EFF_COLS[0]
    ok_series = _verified_series(df, target_key)
    passed = int(ok_series.sum())
    percentile = (100.0 * passed) / total
    label = " ".join(target_key.split("_")[:3])
    print(f"{label} efficency = {percentile:.2f}% ({passed}/{total})", file=out)

    if "removed_pose" in df.columns:
        for pose, grp in df.assign(_ok=ok_series).groupby("removed_pose", sort=True):
            p_ok = int(grp["_ok"].sum())
            p_pct = (100.0 * p_ok) / len(grp.index)
            print(
                f"  - removed pose -{pose}: {p_pct:.2f}% ({p_ok}/{len(grp.index)})",
                file=out,
            )

    if "subject" in df.columns:
        agg = (
            df.assign(_ok=ok_series)
            .groupby("subject")["_ok"]
            .agg(n="count", all_ok="all")
        )
        couples = agg[agg["n"] >= 2]
        if len(couples) > 0:
            both_ok = int(couples["all_ok"].sum())
            global_pct = (100.0 * both_ok) / len(couples)
            print(
                f"\nGlobal efficency is {global_pct:.2f}%\t#Subjects where both removed poses preserve target identity ({both_ok}/{len(couples)})\n",
                file=out,
            )
        else:
            print(f"\nGlobal efficency is {percentile:.2f}%\n", file=out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate checker (morph & bonafide)")
    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="CSV files directory (e.g. Arc2DeMorph/distance_stats or sanity_check/distance_stats)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="gate_result.log",
        help="Output directory or .log file path (default: gate_result.log inside parent of --csv)",
    )
    args = parser.parse_args()

    csv_dir = Path(_resolve_path(args.csv))
    if not csv_dir.is_dir():
        raise FileNotFoundError(f"CSV directory not found: {csv_dir}")

    out_arg = Path(args.output)
    if out_arg.suffix.lower() == ".log":
        fout = (
            out_arg
            if (out_arg.is_absolute() or out_arg.parent != Path("."))
            else csv_dir.parent / out_arg
        )
    else:
        out_dir = Path(_resolve_path(args.output))
        out_dir.mkdir(parents=True, exist_ok=True)
        fout = out_dir / "gate_result.log"

    fout.parent.mkdir(parents=True, exist_ok=True)

    with open(fout, "w", encoding="utf-8") as out:
        for name in sorted(os.listdir(csv_dir)):
            if not name.lower().endswith(".csv"):
                continue

            print(f"---------------Analyzing {name}-------------------", file=out)
            stats = pd.read_csv(csv_dir / name)
            cols = set(stats.columns)

            if set(MORPH_GATE_COLS + MORPH_EFF_COLS).issubset(cols):
                analyze_morph(stats, out)
            elif set(BONAFIDE_GATE_COLS + BONAFIDE_EFF_COLS).issubset(cols):
                analyze_bonafide(stats, out)
            else:
                print(f"[SKIPPED] Unrecognized CSV columns in {name}\n", file=out)

    print(f"Gate report written to {fout}")


if __name__ == "__main__":
    main()
