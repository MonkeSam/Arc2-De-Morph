import common._paths
import argparse
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common._paths import resolve_output_dir
from common.const import column, THRESHOLD

MORPH_SANITY_CHECK = [column(k, "verified") for k in ["M_vs_C", "M_vs_A"]]
DEMORPH_SANITY_CHECK = [column(k, "verified") for k in ["DC_vs_A", "DA_vs_C"]]
DEMORPH_VERIFY = [column(k, "verified") for k in ["DA_vs_A", "DC_vs_C"]]

TARGET_KEYS = ["DA_vs_A", "DC_vs_C"]
TARGET_DIST_COLS = {k: column(k, "distance") for k in TARGET_KEYS}

BONAFIDE_GATE_COLS = [column(k, "verified") for k in ["T_vs_R", "D_vs_R"]]
BONAFIDE_EFF_COLS = [column(k, "verified") for k in ["D_vs_T"]]


def _resolve_path(raw_path: str | Path) -> Path:
    """Resolve existing or absolute paths directly, otherwise inside outputs/."""
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return p
    return Path(resolve_output_dir(str(p)))


def resolve_csv_inputs(raw_csv: str | Path) -> tuple[list[Path], Path]:
    """Accept either a directory of CSVs or a single CSV file."""
    target = _resolve_path(raw_csv)
    if target.is_file() and target.suffix.lower() == ".csv":
        base_dir = (
            target.parent.parent
            if target.parent.name == "distance_stats"
            else target.parent
        )
        return [target], base_dir
    if target.is_dir():
        return sorted(target.glob("*.csv")), target.parent
    raise FileNotFoundError(f"CSV file or directory not found: {target}")


def resolve_output_file(raw_output: str | Path | None, default_dir: Path) -> Path:
    """Resolve output path from omitted value, filename, directory, or full file path."""
    if raw_output is None:
        return default_dir / "gate_result.md"

    out_arg = Path(raw_output)
    if not out_arg.is_absolute() and out_arg.parent == Path(".") and out_arg.suffix:
        return default_dir / out_arg.name

    resolved = _resolve_path(out_arg)
    return resolved if resolved.suffix else resolved / "gate_result.md"


def _verified_series(df: pd.DataFrame, key: str) -> pd.Series:
    return df[key].fillna(False).astype(bool)


def _emit_markdown(text: str, out=None, inline: bool = False) -> None:
    if out is not None:
        print(text, file=out)
    if inline:
        from IPython.display import Markdown, display

        display(Markdown(text))


def compute_morph_tables(
    df: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame] | None:
    if df.empty:
        return None

    d = df.assign(Both_are_verified=df[DEMORPH_VERIFY].all(axis=1))
    verify_cols = DEMORPH_VERIFY + ["Both_are_verified"]

    demorph_ver = d.groupby("pose")[verify_cols].mean()
    demorph_ver.loc["12 + 13"] = d.loc[d["pose"].isin([12, 13]), verify_cols].mean()

    tables = {
        "Morph_Sanity (higher is better)": (
            df[MORPH_SANITY_CHECK].mean().to_frame(name="%")
        ),
        "Demorph_Sanity (lower is better)": (
            df.groupby("pose")[DEMORPH_SANITY_CHECK].mean().rename_axis("Removed Pose")
        ),
        "Demorph_Verification (higher is better)": (
            demorph_ver.rename_axis("Removed Pose")
        ),
    }
    global_verify = d[verify_cols].mean().to_frame(name="%")
    return tables, global_verify


def plot_cosine_distances(
    df: pd.DataFrame,
    title_prefix: str = "",
    show_points: bool = True,
) -> None:
    """Plot all samples (jittered) + mean trends for DA_vs_A and DC_vs_C against THRESHOLD."""
    if "pose" not in df.columns or not all(
        c in df.columns for c in TARGET_DIST_COLS.values()
    ):
        return

    poses = sorted(df["pose"].dropna().unique())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True)
    rng = np.random.default_rng(0)

    # --- Pannello A: tutte le immagini + 3 linee medie (una per posa) ---
    palette = ["#1f77b4", "#d62728", "#2ca02c"]
    markers = ["o", "s", "^"]
    offsets = np.linspace(-0.14, 0.14, len(poses)) if len(poses) > 1 else [0.0]
    x_comp = np.arange(len(TARGET_KEYS))

    for idx, pose in enumerate(poses):
        sub = df[df["pose"] == pose]
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        off = offsets[idx]

        means = []
        for k_i, k in enumerate(TARGET_KEYS):
            vals = sub[TARGET_DIST_COLS[k]].dropna().values
            means.append(float(np.mean(vals)))
            if show_points and len(vals) > 0:
                jitter = rng.uniform(-0.032, 0.032, size=len(vals))
                ax1.scatter(
                    np.full(len(vals), x_comp[k_i] + off) + jitter,
                    vals,
                    color=color,
                    alpha=0.14,
                    s=10,
                    edgecolors="none",
                    zorder=1,
                )

        ax1.plot(
            x_comp + off,
            means,
            marker=marker,
            linewidth=2.2,
            markersize=7,
            color=color,
            label=f"Removed Pose {pose}",
            zorder=4,
        )
        ax1.annotate(
            f"{means[0]:.3f}",
            (x_comp[0] - 0.22, means[0]),
            ha="right",
            va="center",
            fontsize=8,
            color=color,
            fontweight="bold",
        )
        ax1.annotate(
            f"{means[1]:.3f}",
            (x_comp[1] + 0.22, means[1]),
            ha="left",
            va="center",
            fontsize=8,
            color=color,
            fontweight="bold",
        )

    ax1.axhline(
        THRESHOLD,
        color="#222222",
        linestyle="--",
        linewidth=1.3,
        label=f"Threshold ({THRESHOLD:.4f})",
        zorder=5,
    )
    ax1.set_xticks(x_comp)
    ax1.set_xticklabels(TARGET_KEYS)
    ax1.set_xlim(-0.55, 1.55)
    ax1.set_xlabel("Comparison")
    ax1.set_ylabel("Cosine Distance (lower is better)")
    ax1.set_title(
        "A) Distribution & Mean by Pose", fontsize=10, fontweight="bold", pad=26
    )
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=min(len(poses) + 1, 4),
        frameon=False,
        fontsize=8,
    )

    # --- Pannello B: tutte le immagini + trend sulle pose (DA_vs_A vs DC_vs_C) ---
    x_pose = np.arange(len(poses))
    styles = [
        ("DA_vs_A", "#1f77b4", "o", "-", -0.07),
        ("DC_vs_C", "#ff7f0e", "s", "--", 0.07),
    ]
    for k, color, marker, ls, off in styles:
        means = []
        for p_i, p in enumerate(poses):
            vals = df.loc[df["pose"] == p, TARGET_DIST_COLS[k]].dropna().values
            means.append(float(np.mean(vals)))
            if show_points and len(vals) > 0:
                jitter = rng.uniform(-0.03, 0.03, size=len(vals))
                ax2.scatter(
                    np.full(len(vals), x_pose[p_i] + off) + jitter,
                    vals,
                    color=color,
                    alpha=0.14,
                    s=10,
                    edgecolors="none",
                    zorder=1,
                )

        ax2.plot(
            x_pose + off,
            means,
            marker=marker,
            linestyle=ls,
            linewidth=2.2,
            markersize=7,
            color=color,
            label=k,
            zorder=4,
        )

    ax2.axhline(
        THRESHOLD,
        color="#222222",
        linestyle="--",
        linewidth=1.3,
        label=f"Threshold ({THRESHOLD:.4f})",
        zorder=5,
    )
    ax2.set_xticks(x_pose)
    ax2.set_xticklabels([f"Pose {p}" for p in poses])
    ax2.set_xlabel("Removed Pose")
    ax2.set_title(
        "B) Distribution & Trend Across Poses", fontsize=10, fontweight="bold", pad=26
    )
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=8,
    )

    if title_prefix:
        fig.suptitle(
            f"Demorph Verification Distance (All Samples) — {title_prefix}",
            fontsize=11.5,
            fontweight="bold",
            y=1.03,
        )
    plt.tight_layout()
    plt.show()


def analyze_morph(
    df: pd.DataFrame,
    header: str = "",
    out=None,
    title_prefix: str = "",
    show_plot: bool = False,
    inline: bool = False,
) -> None:
    res = compute_morph_tables(df)
    if res is None:
        _emit_markdown(f"{header}\n\nEmpty CSV, skipping.\n", out=out, inline=inline)
        return

    tables, global_verify = res
    blocks = [header] if header else []
    for key, tbl in tables.items():
        blocks.append(f"### {key}\n\n{tbl.to_markdown(floatfmt='.2%')}")

    blocks.append(
        f"#### Considering all poses, are verified:\n\n{global_verify.to_markdown(floatfmt='.2%')}"
    )

    _emit_markdown("\n\n".join(blocks) + "\n", out=out, inline=inline)

    if show_plot:
        plot_cosine_distances(df, title_prefix=title_prefix)


def analyze_bonafide(
    df: pd.DataFrame,
    header: str = "",
    out=None,
    inline: bool = False,
) -> None:
    total = len(df.index)
    if total == 0:
        _emit_markdown(f"{header}\n\nEmpty CSV, skipping.\n", out=out, inline=inline)
        return

    lines = [
        "Cross-pose checks (baseline vs removed pose)\tthreshold set during distance evaluation\n"
    ]
    for key in BONAFIDE_GATE_COLS:
        passed = int(_verified_series(df, key).sum())
        percentile = (100.0 * passed) / total
        lines.append(f"{key}\n{passed} are verified \nSUCCEEDED {percentile:.2f}%\n")

    lines.append("Checking extracted faces (target identity preservation)...")
    target_key = BONAFIDE_EFF_COLS[0]
    ok_series = _verified_series(df, target_key)
    passed = int(ok_series.sum())
    percentile = (100.0 * passed) / total
    label = " ".join(target_key.split("_")[:3])
    lines.append(f"{label} efficency = {percentile:.2f}% ({passed}/{total})")

    if "removed_pose" in df.columns:
        for pose, grp in df.assign(_ok=ok_series).groupby("removed_pose", sort=True):
            p_ok = int(grp["_ok"].sum())
            p_pct = (100.0 * p_ok) / len(grp.index)
            lines.append(
                f"  - removed pose -{pose}: {p_pct:.2f}% ({p_ok}/{len(grp.index)})"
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
            lines.append(
                f"\nGlobal efficency is {global_pct:.2f}%\t#Subjects where both removed poses preserve target identity ({both_ok}/{len(couples)})\n"
            )
        else:
            lines.append(f"\nGlobal efficency is {percentile:.2f}%\n")

    body = "\n".join(lines)
    prefix = f"{header}\n\n" if header else ""
    _emit_markdown(f"{prefix}{body}", out=out, inline=inline)


def run_gate_check(
    csv_path: str | Path,
    output: str | Path | None = None,
    plot: bool = False,
    inline: bool = False,
    write_file: bool = True,
) -> Path | None:
    """Run gate checks on any user-provided CSV file or directory."""
    csv_files, default_dir = resolve_csv_inputs(csv_path)
    if not csv_files:
        raise FileNotFoundError(f"No .csv files found in: {csv_path}")

    fout = resolve_output_file(output, default_dir) if write_file else None
    if fout is not None:
        fout.parent.mkdir(parents=True, exist_ok=True)

    ctx = open(fout, "w", encoding="utf-8") if fout is not None else nullcontext(None)
    with ctx as out:
        for idx, csv_file in enumerate(csv_files):
            if idx > 0:
                _emit_markdown("\n---\n", out=out, inline=inline)

            header = f"# Analyzing {csv_file.name}"
            stats = pd.read_csv(csv_file)
            cols = set(stats.columns)

            if set(MORPH_SANITY_CHECK + DEMORPH_VERIFY).issubset(cols):
                analyze_morph(
                    stats,
                    header=header,
                    out=out,
                    title_prefix=f"{csv_file.parent.parent.name}/{csv_file.name}",
                    show_plot=plot,
                    inline=inline,
                )
            elif set(BONAFIDE_GATE_COLS + BONAFIDE_EFF_COLS).issubset(cols):
                analyze_bonafide(stats, header=header, out=out, inline=inline)
            else:
                _emit_markdown(
                    f"{header}\n\n[SKIPPED] Unrecognized CSV columns in {csv_file.name}\n",
                    out=out,
                    inline=inline,
                )

    if fout is not None:
        print(f"Gate report written to {fout}")
    return fout


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate checker (morph & bonafide)")
    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="CSV file or directory (e.g. Arc2DeMorph/distance_stats or single .csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory or .md file path (default: gate_result.md inside parent of --csv)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show interactive charts in memory without saving image files",
    )
    args = parser.parse_args()
    run_gate_check(csv_path=args.csv, output=args.output, plot=args.plot)


if __name__ == "__main__" and "get_ipython" not in globals():
    main()

# %%
if __name__ == "__main__" and "get_ipython" in globals():
    from collections import deque
    import importlib
    import os
    from pathlib import Path
    import gate_check

    importlib.reload(gate_check)

    def _pick_path(root: str = "outputs") -> Path:
        base_dir = gate_check._resolve_path(root)
        skip = {"embeddings_cache", "comparisons", "__pycache__"}
        csv_dirs: list[Path] = []
        queue: deque[Path] = deque([base_dir])

        while queue:
            curr = queue.popleft()
            has_csv = False
            subdirs: list[Path] = []
            try:
                with os.scandir(curr) as it:
                    for entry in it:
                        if entry.name.startswith(".") or entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name not in skip:
                                subdirs.append(Path(entry.path))
                        elif entry.is_file(
                            follow_symlinks=False
                        ) and entry.name.lower().endswith(".csv"):
                            has_csv = True
            except OSError:
                continue
            if has_csv:
                csv_dirs.append(curr)
            queue.extend(sorted(subdirs))

        csv_dirs.sort()
        if not csv_dirs:
            raise FileNotFoundError(f"Nessun file .csv trovato in {base_dir}")

        for idx, d in enumerate(csv_dirs):
            print(f"[{idx}] {d}")

        raw = input("Indice, nome o path (Invio = 0): ").strip()
        if not raw:
            return csv_dirs[0]
        if raw.isdigit():
            return csv_dirs[int(raw)]
        direct = gate_check._resolve_path(raw)
        if direct.exists():
            return direct
        return next(d for d in csv_dirs if raw.lower() in str(d).lower())

    selected = _pick_path("outputs")
    gate_check.run_gate_check(selected, plot=True, inline=True, write_file=False)
