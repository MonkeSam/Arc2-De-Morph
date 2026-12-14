import common._paths
import argparse
from contextlib import nullcontext
from pathlib import Path
import re
import shutil
import matplotlib

if "get_ipython" not in globals():
    matplotlib.use("Agg")

from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common._paths import resolve_output_dir
from common.const import column, THRESHOLD

MORPH_SANITY_CHECK = [column(k, "verified") for k in ["M_vs_C", "M_vs_A"]]
DEMORPH_SANITY_CHECK = [column(k, "verified") for k in ["DC_vs_A", "DA_vs_C"]]
DEMORPH_VERIFY = [column(k, "verified") for k in ["DA_vs_A", "DC_vs_C"]]

TARGET_KEYS = ["DA_vs_A", "DC_vs_C"]
TARGET_DIST_COLS = {k: column(k, "distance") for k in TARGET_KEYS}

BONAFIDE_KEYS = ["T_vs_R", "D_vs_R", "D_vs_T"]
BONAFIDE_GATE_COLS = [column(k, "verified") for k in ["T_vs_R", "D_vs_R"]]
BONAFIDE_EFF_COLS = [column(k, "verified") for k in ["D_vs_T"]]
BONAFIDE_DIST_COLS = {k: column(k, "distance") for k in BONAFIDE_KEYS}

PANEL_PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]


def _resolve_path(raw_path: str | Path) -> Path:
    """Resolve existing or absolute paths directly, otherwise inside outputs/."""
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return p
    return Path(resolve_output_dir(str(p)))


def resolve_csv_inputs(raw_csv: str | Path) -> tuple[list[Path], Path]:
    """Accept a CSV file, a CSV directory, or an experiment directory with distance_stats/."""
    target = _resolve_path(raw_csv)
    if target.is_file() and target.suffix.lower() == ".csv":
        exp_dir = (
            target.parent.parent
            if target.parent.name == "distance_stats"
            else target.parent
        )
        return [target], exp_dir
    if target.is_dir():
        direct_csvs = sorted(target.glob("*.csv"))
        if direct_csvs:
            exp_dir = target.parent if target.name == "distance_stats" else target
            return direct_csvs, exp_dir
        nested_stats = target / "distance_stats"
        if nested_stats.is_dir():
            nested_csvs = sorted(nested_stats.glob("*.csv"))
            if nested_csvs:
                return nested_csvs, target
        return [], target.parent if target.name == "distance_stats" else target
    raise FileNotFoundError(f"CSV file or directory not found: {target}")


def prepare_summary_dir(
    raw_output: str | Path | None, exp_dir: Path
) -> tuple[Path, Path, Path]:
    """Create (or overwrite) stats_summary/ containing gate_result.md and plots/."""
    if raw_output is None:
        summary_dir = exp_dir / "stats_summary"
        md_name = "gate_result.md"
    else:
        out_arg = Path(raw_output)
        if out_arg.suffix.lower() == ".md":
            summary_dir = (
                exp_dir / "stats_summary"
                if (not out_arg.is_absolute() and out_arg.parent == Path("."))
                else _resolve_path(out_arg).parent
            )
            md_name = out_arg.name
        else:
            summary_dir = (
                exp_dir / out_arg.name
                if (not out_arg.is_absolute() and out_arg.parent == Path("."))
                else _resolve_path(out_arg)
            )
            md_name = "gate_result.md"

    if summary_dir.exists():
        shutil.rmtree(summary_dir)

    plots_dir = summary_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    return summary_dir, summary_dir / md_name, plots_dir


def parse_generation_meta(csv_name: str) -> tuple[str, str]:
    """Extract (interp_mode, source_type) from filenames like stats_encoded-slerp_C05.csv."""
    stem = Path(csv_name).stem
    m = re.match(r"^stats_([^_]+)_(.+)$", stem)
    if m:
        return m.group(1), m.group(2)
    return "default", stem


def _verified_series(df: pd.DataFrame, key: str) -> pd.Series:
    return df[key].fillna(False).astype(bool)


def _emit_markdown(text: str, out=None, inline: bool = False) -> None:
    if out is not None:
        print(text, file=out)
    if inline:
        from IPython.display import Markdown, display

        display(Markdown(text))


def _resolve_dist_cols(
    df: pd.DataFrame, keys: list[str], mapping: dict[str, str]
) -> dict[str, str] | None:
    resolved: dict[str, str] = {}
    for k in keys:
        col = mapping[k]
        if col in df.columns:
            resolved[k] = col
        elif f"{k}_distance" in df.columns:
            resolved[k] = f"{k}_distance"
        else:
            return None
    return resolved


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


def _shared_bin_edges(
    arrays: list[np.ndarray], threshold: float, n_bins: int = 24
) -> np.ndarray:
    non_empty = [a for a in arrays if len(a) > 0]
    if not non_empty:
        return np.linspace(0.0, 1.0, n_bins + 1)
    all_vals = np.concatenate(non_empty)
    vmin = min(float(all_vals.min()), threshold - 0.05)
    vmax = max(float(all_vals.max()), threshold + 0.05)
    pad = (vmax - vmin) * 0.04
    return np.linspace(max(0.0, vmin - pad), vmax + pad, n_bins + 1)


def _draw_single_panel_hist(
    ax: Axes,
    vals: np.ndarray,
    label_prefix: str,
    color: str,
    bins: np.ndarray,
    threshold: float,
    show_threshold_label: bool = False,
) -> None:
    """Draw a single separated-bar histogram (normalized in %) with threshold line."""
    if len(vals) > 0:
        weights = np.full(len(vals), 100.0 / len(vals))
        mean_val = float(np.mean(vals))
        pass_pct = float(np.mean(vals <= threshold) * 100.0)
        label = f"{label_prefix} (μ={mean_val:.3f}, {pass_pct:.1f}%)"
        ax.hist(
            vals,
            bins=bins,
            weights=weights,
            histtype="bar",
            rwidth=0.85,
            color=color,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.7,
            label=label,
            zorder=3,
        )

    ax.axvline(
        threshold,
        color="#111111",
        linestyle="--",
        linewidth=1.4,
        label=f"Threshold ({threshold:.4f})" if show_threshold_label else None,
        zorder=5,
    )
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)


def plot_cosine_distances(
    df: pd.DataFrame,
    title_prefix: str = "",
    bins: int = 24,
    save_path: Path | None = None,
    inline: bool = False,
) -> Path | None:
    """Plot separate histogram panels per pose (rows) and comparison (columns)."""
    dist_cols = _resolve_dist_cols(df, TARGET_KEYS, TARGET_DIST_COLS)
    if "pose" not in df.columns or dist_cols is None:
        return None

    poses = sorted(df["pose"].dropna().unique())
    if not poses:
        return None

    n_rows = len(poses)
    fig, axes = plt.subplots(
        n_rows,
        len(TARGET_KEYS),
        figsize=(11.4, max(2.4 * n_rows, 3.6)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    bin_edges = _shared_bin_edges(
        [df[dist_cols[k]].dropna().values for k in TARGET_KEYS],
        THRESHOLD,
        n_bins=bins,
    )

    for r_i, pose in enumerate(poses):
        color = PANEL_PALETTE[r_i % len(PANEL_PALETTE)]
        for c_i, k in enumerate(TARGET_KEYS):
            ax = axes[r_i, c_i]
            vals = df.loc[df["pose"] == pose, dist_cols[k]].dropna().values
            _draw_single_panel_hist(
                ax,
                vals,
                label_prefix=f"Pose {pose}",
                color=color,
                bins=bin_edges,
                threshold=THRESHOLD,
                show_threshold_label=(r_i == 0),
            )
            if r_i == 0:
                ax.set_title(k, fontsize=11, fontweight="bold", pad=12)
            if c_i == 0:
                ax.set_ylabel("Samples (%)", fontsize=9)
            if r_i == n_rows - 1:
                ax.set_xlabel(
                    "Cosine Distance (<= threshold is verified)", fontsize=9.5
                )

    if title_prefix:
        fig.suptitle(
            f"Demorph Verification Distance Distribution — {title_prefix}",
            fontsize=12,
            fontweight="bold",
            y=1.02,
        )
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if inline:
        plt.show()

    plt.close(fig)
    return save_path


def plot_bonafide_distances(
    df: pd.DataFrame,
    title_prefix: str = "",
    bins: int = 24,
    save_path: Path | None = None,
    inline: bool = False,
) -> Path | None:
    """Plot separate histogram panels for bonafide checks and per-pose D_vs_T."""
    dist_cols = _resolve_dist_cols(df, BONAFIDE_KEYS, BONAFIDE_DIST_COLS)
    if dist_cols is None:
        return None

    has_pose = (
        "removed_pose" in df.columns and df["removed_pose"].dropna().nunique() > 0
    )
    poses = sorted(df["removed_pose"].dropna().unique()) if has_pose else []
    n_rows = max(len(BONAFIDE_KEYS), len(poses))
    n_cols = 2 if has_pose else 1

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(11.4 if n_cols == 2 else 6.2, max(2.3 * n_rows, 3.6)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    bin_edges = _shared_bin_edges(
        [df[dist_cols[k]].dropna().values for k in BONAFIDE_KEYS],
        THRESHOLD,
        n_bins=bins,
    )

    palette_checks = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for r_i in range(n_rows):
        ax = axes[r_i, 0]
        if r_i < len(BONAFIDE_KEYS):
            k = BONAFIDE_KEYS[r_i]
            vals = df[dist_cols[k]].dropna().values
            _draw_single_panel_hist(
                ax,
                vals,
                label_prefix=k,
                color=palette_checks[r_i % len(palette_checks)],
                bins=bin_edges,
                threshold=THRESHOLD,
                show_threshold_label=(r_i == 0),
            )
            if r_i == 0:
                ax.set_title(
                    "All Checks Distribution", fontsize=11, fontweight="bold", pad=12
                )
            ax.set_ylabel("Samples (%)", fontsize=9)
            if r_i == len(BONAFIDE_KEYS) - 1:
                ax.tick_params(labelbottom=True)
                ax.set_xlabel(
                    "Cosine Distance (<= threshold is verified)", fontsize=9.5
                )
        else:
            ax.set_visible(False)

    if has_pose:
        palette_poses = ["#2ca02c", "#d62728", "#9467bd", "#1f77b4"]
        for r_i in range(n_rows):
            ax = axes[r_i, 1]
            if r_i < len(poses):
                p = poses[r_i]
                vals = (
                    df.loc[df["removed_pose"] == p, dist_cols["D_vs_T"]].dropna().values
                )
                _draw_single_panel_hist(
                    ax,
                    vals,
                    label_prefix=f"Pose -{p}",
                    color=palette_poses[r_i % len(palette_poses)],
                    bins=bin_edges,
                    threshold=THRESHOLD,
                    show_threshold_label=(r_i == 0),
                )
                if r_i == 0:
                    ax.set_title(
                        "Target Preservation (D_vs_T) by Pose",
                        fontsize=11,
                        fontweight="bold",
                        pad=12,
                    )
                if r_i == len(poses) - 1:
                    ax.tick_params(labelbottom=True)
                    ax.set_xlabel(
                        "Cosine Distance (<= threshold is verified)", fontsize=9.5
                    )
            else:
                ax.set_visible(False)

    if title_prefix:
        fig.suptitle(
            f"Bonafide Verification Distance Distribution — {title_prefix}",
            fontsize=12,
            fontweight="bold",
            y=1.02,
        )
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if inline:
        plt.show()

    plt.close(fig)
    return save_path


def plot_cross_generation_comparison(
    entries: list[dict],
    title_prefix: str = "",
    bins: int = 24,
    save_path: Path | None = None,
    inline: bool = False,
) -> Path | None:
    """Plot separate histogram panels across all (interpolation, source) generation combinations."""
    valid_entries = []
    for e in entries:
        dist_cols = _resolve_dist_cols(e["df"], TARGET_KEYS, TARGET_DIST_COLS)
        if dist_cols is not None and not e["df"].empty:
            valid_entries.append({**e, "dist_cols": dist_cols})

    if len(valid_entries) < 2:
        return None

    valid_entries.sort(key=lambda item: (item["interp"], item["source"]))
    sources = sorted({e["source"] for e in valid_entries})
    source_color = {
        src: PANEL_PALETTE[idx % len(PANEL_PALETTE)] for idx, src in enumerate(sources)
    }

    n_rows = len(valid_entries)
    fig, axes = plt.subplots(
        n_rows,
        len(TARGET_KEYS),
        figsize=(11.4, max(2.25 * n_rows, 3.8)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    all_arrays = [
        e["df"][e["dist_cols"][k]].dropna().values
        for e in valid_entries
        for k in TARGET_KEYS
    ]
    bin_edges = _shared_bin_edges(all_arrays, THRESHOLD, n_bins=bins)

    for r_i, entry in enumerate(valid_entries):
        label_prefix = f"{entry['source']} ({entry['interp']})"
        color = source_color[entry["source"]]
        for c_i, k in enumerate(TARGET_KEYS):
            ax = axes[r_i, c_i]
            vals = entry["df"][entry["dist_cols"][k]].dropna().values
            _draw_single_panel_hist(
                ax,
                vals,
                label_prefix=label_prefix,
                color=color,
                bins=bin_edges,
                threshold=THRESHOLD,
                show_threshold_label=(r_i == 0),
            )
            if r_i == 0:
                ax.set_title(k, fontsize=11, fontweight="bold", pad=12)
            if c_i == 0:
                ax.set_ylabel("Samples (%)", fontsize=9)
            if r_i == n_rows - 1:
                ax.set_xlabel(
                    "Cosine Distance (<= threshold is verified)", fontsize=9.5
                )

    if title_prefix:
        fig.suptitle(
            f"Cross-Generation Distance Comparison — {title_prefix}",
            fontsize=12,
            fontweight="bold",
            y=1.015,
        )
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if inline:
        plt.show()

    plt.close(fig)
    return save_path


def analyze_cross_generation(
    entries: list[dict],
    out=None,
    title_prefix: str = "",
    show_plot: bool = True,
    inline: bool = False,
    plots_dir: Path | None = None,
) -> None:
    """Append a cross-generation summary table and separate-panel histogram comparison when >= 2 morph CSVs exist."""
    non_empty = [e for e in entries if not e["df"].empty]
    if len(non_empty) < 2:
        return

    rows = []
    for e in sorted(non_empty, key=lambda item: (item["interp"], item["source"])):
        df = e["df"]
        d = df.assign(Both_are_verified=df[DEMORPH_VERIFY].all(axis=1))
        d_12_13 = d.loc[d["pose"].isin([12, 13])]
        dist_cols = _resolve_dist_cols(df, TARGET_KEYS, TARGET_DIST_COLS)

        row: dict[str, object] = {
            "Interpolation": e["interp"],
            "Source": e["source"],
            "M_vs_C": f"{df[MORPH_SANITY_CHECK[0]].mean():.2%}",
            "M_vs_A": f"{df[MORPH_SANITY_CHECK[1]].mean():.2%}",
            "DC_vs_A": f"{df[DEMORPH_SANITY_CHECK[0]].mean():.2%}",
            "DA_vs_C": f"{df[DEMORPH_SANITY_CHECK[1]].mean():.2%}",
            "DA_vs_A (all)": f"{d[DEMORPH_VERIFY[0]].mean():.2%}",
            "DC_vs_C (all)": f"{d[DEMORPH_VERIFY[1]].mean():.2%}",
            "Both (all)": f"{d['Both_are_verified'].mean():.2%}",
            "Both (12+13)": (
                f"{d_12_13['Both_are_verified'].mean():.2%}"
                if len(d_12_13) > 0
                else "N/A"
            ),
        }
        if dist_cols is not None:
            row["μ(DA_vs_A)"] = f"{df[dist_cols['DA_vs_A']].mean():.3f}"
            row["μ(DC_vs_C)"] = f"{df[dist_cols['DC_vs_C']].mean():.3f}"
        rows.append(row)

    summary_md = pd.DataFrame(rows).to_markdown(index=False)
    _emit_markdown("\n---\n", out=out, inline=inline)
    _emit_markdown("# Cross-Generation Comparison\n", out=out, inline=inline)
    _emit_markdown(
        f"### Summary across generation types\n\n{summary_md}\n",
        out=out,
        inline=inline,
    )

    if show_plot:
        save_path = (
            (plots_dir / "cross_generation_comparison.png")
            if plots_dir is not None
            else None
        )
        saved = plot_cross_generation_comparison(
            non_empty,
            title_prefix=title_prefix,
            save_path=save_path,
            inline=inline,
        )
        if saved is not None and out is not None:
            print(f"![cross_generation_comparison](plots/{saved.name})\n", file=out)


def analyze_morph(
    df: pd.DataFrame,
    out=None,
    title_prefix: str = "",
    show_plot: bool = True,
    inline: bool = False,
    plots_dir: Path | None = None,
    plot_filename: str = "plot.png",
) -> None:
    res = compute_morph_tables(df)
    if res is None:
        _emit_markdown("Empty CSV, skipping.\n", out=out, inline=inline)
        return

    tables, global_verify = res
    for key, tbl in tables.items():
        _emit_markdown(
            f"### {key}\n\n{tbl.to_markdown(floatfmt='.2%')}\n",
            out=out,
            inline=inline,
        )

    _emit_markdown(
        f"#### Considering all poses, are verified:\n\n{global_verify.to_markdown(floatfmt='.2%')}\n",
        out=out,
        inline=inline,
    )

    if show_plot:
        save_path = (plots_dir / plot_filename) if plots_dir is not None else None
        saved = plot_cosine_distances(
            df,
            title_prefix=title_prefix,
            save_path=save_path,
            inline=inline,
        )
        if saved is not None and out is not None:
            print(f"![{Path(plot_filename).stem}](plots/{saved.name})\n", file=out)


def analyze_bonafide(
    df: pd.DataFrame,
    out=None,
    title_prefix: str = "",
    show_plot: bool = True,
    inline: bool = False,
    plots_dir: Path | None = None,
    plot_filename: str = "plot.png",
) -> None:
    total = len(df.index)
    if total == 0:
        _emit_markdown("Empty CSV, skipping.\n", out=out, inline=inline)
        return

    gate_rows = []
    for key in BONAFIDE_GATE_COLS:
        passed = int(_verified_series(df, key).sum())
        gate_rows.append(
            {
                "Check": key,
                "Verified": f"{passed}/{total}",
                "%": passed / total,
            }
        )
    gate_df = pd.DataFrame(gate_rows).set_index("Check")
    _emit_markdown(
        f"### Cross-pose checks (baseline vs removed pose)\n\n{gate_df.to_markdown(floatfmt='.2%')}\n",
        out=out,
        inline=inline,
    )

    target_key = BONAFIDE_EFF_COLS[0]
    ok_series = _verified_series(df, target_key)
    passed = int(ok_series.sum())

    eff_rows = []
    if "removed_pose" in df.columns:
        for pose, grp in df.assign(_ok=ok_series).groupby("removed_pose", sort=True):
            p_ok = int(grp["_ok"].sum())
            eff_rows.append(
                {
                    "Subset": f"Removed pose -{pose}",
                    "Verified": f"{p_ok}/{len(grp.index)}",
                    "%": p_ok / len(grp.index),
                }
            )

    eff_rows.append(
        {
            "Subset": "All poses",
            "Verified": f"{passed}/{total}",
            "%": passed / total,
        }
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
            eff_rows.append(
                {
                    "Subset": "Global (both poses per subject)",
                    "Verified": f"{both_ok}/{len(couples)}",
                    "%": both_ok / len(couples),
                }
            )

    eff_df = pd.DataFrame(eff_rows).set_index("Subset")
    _emit_markdown(
        f"### Target identity preservation (`{target_key}`)\n\n{eff_df.to_markdown(floatfmt='.2%')}\n",
        out=out,
        inline=inline,
    )

    if show_plot:
        save_path = (plots_dir / plot_filename) if plots_dir is not None else None
        saved = plot_bonafide_distances(
            df,
            title_prefix=title_prefix,
            save_path=save_path,
            inline=inline,
        )
        if saved is not None and out is not None:
            print(f"![{Path(plot_filename).stem}](plots/{saved.name})\n", file=out)


def run_gate_check(
    csv_path: str | Path,
    output: str | Path | None = None,
    plot: bool = True,
    inline: bool = False,
    write_file: bool = True,
) -> Path | None:
    """Run gate checks and write gate_result.md + plots/ inside a single stats_summary/ folder."""
    csv_files, exp_dir = resolve_csv_inputs(csv_path)
    if not csv_files:
        raise FileNotFoundError(f"No .csv files found in: {csv_path}")

    summary_dir: Path | None = None
    md_path: Path | None = None
    plots_dir: Path | None = None

    if write_file:
        summary_dir, md_path, plots_dir = prepare_summary_dir(output, exp_dir)
        if not plot:
            plots_dir.rmdir()
            plots_dir = None

    morph_entries: list[dict] = []
    last_exp_name = exp_dir.name

    ctx = (
        open(md_path, "w", encoding="utf-8")
        if md_path is not None
        else nullcontext(None)
    )
    with ctx as out:
        for idx, csv_file in enumerate(csv_files):
            if idx > 0:
                _emit_markdown("\n---\n", out=out, inline=inline)

            _emit_markdown(f"# Analyzing {csv_file.name}\n", out=out, inline=inline)
            stats = pd.read_csv(csv_file)
            cols = set(stats.columns)
            exp_name = (
                csv_file.parent.parent.name
                if csv_file.parent.name == "distance_stats"
                else csv_file.parent.name
            )
            last_exp_name = exp_name

            if set(MORPH_SANITY_CHECK + DEMORPH_VERIFY).issubset(cols):
                analyze_morph(
                    stats,
                    out=out,
                    title_prefix=f"{exp_name}/{csv_file.name}",
                    show_plot=plot,
                    inline=inline,
                    plots_dir=plots_dir,
                    plot_filename=f"{csv_file.stem}.png",
                )
                interp, source = parse_generation_meta(csv_file.name)
                morph_entries.append(
                    {
                        "name": csv_file.name,
                        "interp": interp,
                        "source": source,
                        "df": stats,
                    }
                )
            elif set(BONAFIDE_GATE_COLS + BONAFIDE_EFF_COLS).issubset(cols):
                analyze_bonafide(
                    stats,
                    out=out,
                    title_prefix=f"{exp_name}/{csv_file.name}",
                    show_plot=plot,
                    inline=inline,
                    plots_dir=plots_dir,
                    plot_filename=f"{csv_file.stem}.png",
                )
            else:
                _emit_markdown(
                    f"[SKIPPED] Unrecognized CSV columns in {csv_file.name}\n",
                    out=out,
                    inline=inline,
                )

        if len(morph_entries) >= 2:
            analyze_cross_generation(
                morph_entries,
                out=out,
                title_prefix=last_exp_name,
                show_plot=plot,
                inline=inline,
                plots_dir=plots_dir,
            )

    if summary_dir is not None and md_path is not None:
        print(f"Summary written to {summary_dir} ({md_path.name})")
    return summary_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate checker (morph & bonafide)")
    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="CSV file or directory (e.g. pose+norm_ArcFace/InsightFace or sanity_check)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Summary directory name or path (default: stats_summary/ inside experiment folder)",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save plots inside plots/ subfolder (default: True; use --no-plot to disable)",
    )
    args = parser.parse_args()
    run_gate_check(csv_path=args.csv, output=args.output, plot=args.plot)


if __name__ == "__main__":
    main()
