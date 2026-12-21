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
import matplotlib.colors as mcolors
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

# (morph baseline, matching demorph, cross demorph, panel title)
MORPH_PAIR_SPECS = [
    ("M_vs_A", "DA_vs_A", "DC_vs_A", "Accomplice: M_vs_A vs DA_vs_A vs DC_vs_A"),
    ("M_vs_C", "DC_vs_C", "DA_vs_C", "Criminal: M_vs_C vs DC_vs_C vs DA_vs_C"),
]
ALL_PAIR_KEYS = ["M_vs_A", "DA_vs_A", "M_vs_C", "DC_vs_C"]
ALL_PAIR_DIST_COLS = {k: column(k, "distance") for k in ALL_PAIR_KEYS}

CROSS_KEYS = ["DC_vs_A", "DA_vs_C"]
CROSS_DIST_COLS = {k: column(k, "distance") for k in CROSS_KEYS}

BONAFIDE_KEYS = ["T_vs_R", "D_vs_R", "D_vs_T"]
BONAFIDE_GATE_COLS = [column(k, "verified") for k in ["T_vs_R", "D_vs_R"]]
BONAFIDE_EFF_COLS = [column(k, "verified") for k in ["D_vs_T"]]
BONAFIDE_DIST_COLS = {k: column(k, "distance") for k in BONAFIDE_KEYS}
BONAFIDE_PAIR_SPECS = [
    ("T_vs_R", "D_vs_T", "Target Preservation: T_vs_R vs D_vs_T"),
    ("T_vs_R", "D_vs_R", "Source Retention: T_vs_R vs D_vs_R"),
]

PANEL_PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

# Fixed colors by comparison role, used in the per-pose morph plots
ROLE_COLORS = {
    "morph": "#a6a6a6",  # M_vs_A / M_vs_C (baseline)
    "demorph": "#1f77b4",  # DA_vs_A / DC_vs_C (matching demorph)
    "cross": "#d62728",  # DC_vs_A / DA_vs_C (cross demorph)
}


def _lighten_color(color: str, amount: float = 0.48) -> str:
    """Return a lighter tint of `color` blended toward white (0 = unchanged, 1 = white)."""
    r, g, b = mcolors.to_rgb(color)
    return mcolors.to_hex(
        (
            r + (1.0 - r) * amount,
            g + (1.0 - g) * amount,
            b + (1.0 - b) * amount,
        )
    )


def _darken_color(color: str, amount: float = 0.45) -> str:
    """Return a darker shade of `color` blended toward black (0 = unchanged, 1 = black)."""
    r, g, b = mcolors.to_rgb(color)
    return mcolors.to_hex((r * (1.0 - amount), g * (1.0 - amount), b * (1.0 - amount)))


def _panel_title(
    m_key: str, d_key: str, x_key: str, has_morph: bool, has_cross: bool
) -> str:
    """Build the column title from the series actually drawn in it."""
    keys = ([m_key] if has_morph else []) + [d_key] + ([x_key] if has_cross else [])
    role = "Accomplice" if d_key.endswith("_vs_A") else "Criminal"
    return f"{role}: {' vs '.join(keys)}"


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

    summary_abs = summary_dir.resolve()
    exp_abs = exp_dir.resolve()
    if summary_abs == exp_abs or summary_abs in exp_abs.parents:
        raise ValueError(
            f"Refusing to write the summary into {summary_dir}: it is the experiment "
            f"folder ({exp_dir}) or one of its parents. Choose a dedicated folder."
        )

    # Remove only what a previous run of this script wrote, never the whole folder
    md_path = summary_dir / md_name
    plots_dir = summary_dir / "plots"
    md_path.unlink(missing_ok=True)
    if plots_dir.is_dir():
        shutil.rmtree(plots_dir)

    plots_dir.mkdir(parents=True, exist_ok=True)
    return summary_dir, md_path, plots_dir


def parse_generation_meta(csv_name: str) -> tuple[str, str]:
    """Extract (interp_mode, source_type) from filenames like stats_encoded-slerp_C05.csv."""
    stem = Path(csv_name).stem
    m = re.match(r"^stats_([^_]+)_(.+)$", stem)
    if m:
        return m.group(1), m.group(2)
    return "default", stem


def _verified_series(df: pd.DataFrame, key: str) -> pd.Series:
    return df[key].fillna(False).astype(bool)


def _all_verified(df: pd.DataFrame, keys: list[str]) -> pd.Series:
    """True only when every key is verified; an empty cell (failed comparison) counts as False."""
    return pd.concat([_verified_series(df, k) for k in keys], axis=1).all(axis=1)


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

    d = df.assign(Both_are_verified=_all_verified(df, DEMORPH_VERIFY))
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
    arrays: list[np.ndarray], threshold: float, n_bins: int = 20
) -> np.ndarray:
    non_empty = [a for a in arrays if len(a) > 0]
    if not non_empty:
        return np.linspace(0.0, 1.0, n_bins + 1)
    all_vals = np.concatenate(non_empty)
    vmin = min(float(all_vals.min()), threshold - 0.05)
    vmax = max(float(all_vals.max()), threshold + 0.05)
    pad = (vmax - vmin) * 0.04
    return np.linspace(max(0.0, vmin - pad), vmax + pad, n_bins + 1)


def _draw_panel_bars(
    ax: Axes,
    series_list: list[tuple[str, np.ndarray, str]],
    bins: np.ndarray,
    threshold: float,
    show_threshold_label: bool = False,
) -> float:
    """Draw one or more side-by-side separated-bar histograms (normalized in %) and return max bin %."""
    valid = [(lbl, vals, col) for lbl, vals, col in series_list if len(vals) > 0]
    max_pct = 0.0
    if valid:
        data_list = [vals for _, vals, _ in valid]
        colors = [col for _, _, col in valid]
        weights = [np.full(len(vals), 100.0 / len(vals)) for vals in data_list]
        labels = [
            f"{lbl} (μ={float(np.mean(vals)):.3f}, {float(np.mean(vals <= threshold) * 100.0):.1f}%)"
            for lbl, vals, _ in valid
        ]
        counts, _, _ = ax.hist(
            data_list,
            bins=bins,
            weights=weights,
            histtype="bar",
            rwidth=0.85,
            color=colors,
            alpha=0.92,
            edgecolor="white",
            linewidth=0.6,
            label=labels,
            zorder=3,
        )
        max_pct = float(np.max(counts)) if np.size(counts) > 0 else 0.0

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
    ax.legend(loc="upper left", frameon=False, fontsize=8.2)
    return max_pct


def plot_cosine_distances(
    df: pd.DataFrame,
    title_prefix: str = "",
    bins: int = 20,
    save_path: Path | None = None,
    inline: bool = False,
    threshold: float = THRESHOLD,
) -> Path | None:
    """Plot per-pose side-by-side histograms comparing M_vs_A vs DA_vs_A vs DC_vs_A
    and M_vs_C vs DC_vs_C vs DA_vs_C (cross demorph series drawn only if present)."""
    paired_cols = _resolve_dist_cols(df, ALL_PAIR_KEYS, ALL_PAIR_DIST_COLS)
    target_only_cols = _resolve_dist_cols(df, TARGET_KEYS, TARGET_DIST_COLS)
    cross_cols = _resolve_dist_cols(df, CROSS_KEYS, CROSS_DIST_COLS)
    if "pose" not in df.columns or (paired_cols is None and target_only_cols is None):
        return None

    poses = sorted(df["pose"].dropna().unique())
    if not poses:
        return None

    has_morph_baseline = paired_cols is not None
    has_cross = cross_cols is not None
    active_cols = dict(paired_cols if paired_cols is not None else target_only_cols)
    if cross_cols is not None:
        active_cols.update(cross_cols)

    n_rows = len(poses)
    fig, axes = plt.subplots(
        n_rows,
        len(MORPH_PAIR_SPECS),
        figsize=(11.8, max((3.0 if has_cross else 2.5) * n_rows, 3.8)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    bin_edges = _shared_bin_edges(
        [df[col].dropna().values for col in active_cols.values()],
        threshold,
        n_bins=bins,
    )

    global_max_pct = 0.0
    for r_i, pose in enumerate(poses):
        pose_df = df.loc[df["pose"] == pose]
        for c_i, (m_key, d_key, x_key, _) in enumerate(MORPH_PAIR_SPECS):
            ax = axes[r_i, c_i]
            series_list: list[tuple[str, np.ndarray, str]] = []
            if has_morph_baseline:
                m_vals = pose_df[active_cols[m_key]].dropna().values
                series_list.append(
                    (f"{m_key} [Pose {pose}]", m_vals, ROLE_COLORS["morph"])
                )
            d_vals = pose_df[active_cols[d_key]].dropna().values
            series_list.append(
                (f"{d_key} [Pose {pose}]", d_vals, ROLE_COLORS["demorph"])
            )
            if has_cross:
                x_vals = pose_df[active_cols[x_key]].dropna().values
                series_list.append(
                    (f"{x_key} [Pose {pose}]", x_vals, ROLE_COLORS["cross"])
                )

            panel_max = _draw_panel_bars(
                ax,
                series_list,
                bins=bin_edges,
                threshold=threshold,
                show_threshold_label=(r_i == 0),
            )
            global_max_pct = max(global_max_pct, panel_max)

            if r_i == 0:
                title = _panel_title(m_key, d_key, x_key, has_morph_baseline, has_cross)
                ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
            if c_i == 0:
                ax.set_ylabel("Samples (%)", fontsize=9)
            if r_i == n_rows - 1:
                ax.set_xlabel(
                    "Cosine Distance (<= threshold is verified)", fontsize=9.5
                )

    if global_max_pct > 0:
        axes[0, 0].set_ylim(0.0, global_max_pct * (1.4 if has_cross else 1.22))

    if title_prefix:
        main_title = (
            "Morph vs Demorph Cosine Distance"
            if has_morph_baseline
            else "Demorph Verification Distance Distribution"
        )
        fig.suptitle(
            f"{main_title} — {title_prefix}",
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
    bins: int = 20,
    save_path: Path | None = None,
    inline: bool = False,
    threshold: float = THRESHOLD,
) -> Path | None:
    """Plot per-pose side-by-side histograms comparing T_vs_R vs D_vs_T and T_vs_R vs D_vs_R."""
    dist_cols = _resolve_dist_cols(df, BONAFIDE_KEYS, BONAFIDE_DIST_COLS)
    if dist_cols is None:
        return None

    has_pose = (
        "removed_pose" in df.columns and df["removed_pose"].dropna().nunique() > 0
    )
    poses: list = sorted(df["removed_pose"].dropna().unique()) if has_pose else [None]
    n_rows = len(poses)

    fig, axes = plt.subplots(
        n_rows,
        len(BONAFIDE_PAIR_SPECS),
        figsize=(11.8, max(2.5 * n_rows, 3.8)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    bin_edges = _shared_bin_edges(
        [df[dist_cols[k]].dropna().values for k in BONAFIDE_KEYS],
        threshold,
        n_bins=bins,
    )

    global_max_pct = 0.0
    for r_i, pose in enumerate(poses):
        sub_df = df.loc[df["removed_pose"] == pose] if pose is not None else df
        pose_tag = f" [Pose -{pose}]" if pose is not None else ""
        pose_color = PANEL_PALETTE[r_i % len(PANEL_PALETTE)]
        base_color = _lighten_color(pose_color)

        for c_i, (base_key, target_key, col_title) in enumerate(BONAFIDE_PAIR_SPECS):
            ax = axes[r_i, c_i]
            base_vals = sub_df[dist_cols[base_key]].dropna().values
            target_vals = sub_df[dist_cols[target_key]].dropna().values
            series_list = [
                (f"{base_key}{pose_tag}", base_vals, base_color),
                (f"{target_key}{pose_tag}", target_vals, pose_color),
            ]
            panel_max = _draw_panel_bars(
                ax,
                series_list,
                bins=bin_edges,
                threshold=threshold,
                show_threshold_label=(r_i == 0),
            )
            global_max_pct = max(global_max_pct, panel_max)

            if r_i == 0:
                ax.set_title(col_title, fontsize=11, fontweight="bold", pad=12)
            if c_i == 0:
                ax.set_ylabel("Samples (%)", fontsize=9)
            if r_i == n_rows - 1:
                ax.set_xlabel(
                    "Cosine Distance (<= threshold is verified)", fontsize=9.5
                )

    if global_max_pct > 0:
        axes[0, 0].set_ylim(0.0, global_max_pct * 1.22)

    if title_prefix:
        fig.suptitle(
            f"Bonafide Cosine Distance Comparison — {title_prefix}",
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
    bins: int = 20,
    save_path: Path | None = None,
    inline: bool = False,
    threshold: float = THRESHOLD,
) -> Path | None:
    """Plot separate side-by-side histogram panels across all (interpolation, source) combinations."""
    valid_entries = []
    for e in entries:
        paired_cols = _resolve_dist_cols(e["df"], ALL_PAIR_KEYS, ALL_PAIR_DIST_COLS)
        target_only_cols = _resolve_dist_cols(e["df"], TARGET_KEYS, TARGET_DIST_COLS)
        cross_cols = _resolve_dist_cols(e["df"], CROSS_KEYS, CROSS_DIST_COLS)
        active_cols = paired_cols if paired_cols is not None else target_only_cols
        if active_cols is not None and not e["df"].empty:
            valid_entries.append(
                {
                    **e,
                    "dist_cols": {**active_cols, **(cross_cols or {})},
                    "has_morph": paired_cols is not None,
                    "has_cross": cross_cols is not None,
                }
            )

    if len(valid_entries) < 2:
        return None

    valid_entries.sort(key=lambda item: (item["interp"], item["source"]))
    sources = sorted({e["source"] for e in valid_entries})
    source_color = {
        src: PANEL_PALETTE[idx % len(PANEL_PALETTE)] for idx, src in enumerate(sources)
    }
    all_have_morph = all(e["has_morph"] for e in valid_entries)
    all_have_cross = all(e["has_cross"] for e in valid_entries)

    n_rows = len(valid_entries)
    fig, axes = plt.subplots(
        n_rows,
        len(MORPH_PAIR_SPECS),
        figsize=(11.8, max((3.0 if all_have_cross else 2.4) * n_rows, 3.8)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    all_arrays = [
        e["df"][col].dropna().values
        for e in valid_entries
        for col in e["dist_cols"].values()
    ]
    bin_edges = _shared_bin_edges(all_arrays, threshold, n_bins=bins)

    global_max_pct = 0.0
    for r_i, entry in enumerate(valid_entries):
        tag = f"{entry['source']} ({entry['interp']})"
        color = source_color[entry["source"]]
        morph_color = _lighten_color(color)
        cross_color = _darken_color(color)
        for c_i, (m_key, d_key, x_key, _) in enumerate(MORPH_PAIR_SPECS):
            ax = axes[r_i, c_i]
            series_list: list[tuple[str, np.ndarray, str]] = []
            if entry["has_morph"]:
                m_vals = entry["df"][entry["dist_cols"][m_key]].dropna().values
                series_list.append((f"{m_key} · {tag}", m_vals, morph_color))
            d_vals = entry["df"][entry["dist_cols"][d_key]].dropna().values
            series_list.append((f"{d_key} · {tag}", d_vals, color))
            if entry["has_cross"]:
                x_vals = entry["df"][entry["dist_cols"][x_key]].dropna().values
                series_list.append((f"{x_key} · {tag}", x_vals, cross_color))

            panel_max = _draw_panel_bars(
                ax,
                series_list,
                bins=bin_edges,
                threshold=threshold,
                show_threshold_label=(r_i == 0),
            )
            global_max_pct = max(global_max_pct, panel_max)

            if r_i == 0:
                ax.set_title(
                    _panel_title(m_key, d_key, x_key, all_have_morph, all_have_cross),
                    fontsize=11,
                    fontweight="bold",
                    pad=12,
                )
            if c_i == 0:
                ax.set_ylabel("Samples (%)", fontsize=9)
            if r_i == n_rows - 1:
                ax.set_xlabel(
                    "Cosine Distance (<= threshold is verified)", fontsize=9.5
                )

    if global_max_pct > 0:
        axes[0, 0].set_ylim(0.0, global_max_pct * (1.4 if all_have_cross else 1.22))

    if title_prefix:
        fig.suptitle(
            f"Cross-Generation Morph vs Demorph Comparison — {title_prefix}",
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
    threshold: float = THRESHOLD,
) -> None:
    """Append a cross-generation summary table and separate-panel histogram comparison when >= 2 morph CSVs exist."""
    non_empty = [e for e in entries if not e["df"].empty]
    if len(non_empty) < 2:
        return

    rows = []
    for e in sorted(non_empty, key=lambda item: (item["interp"], item["source"])):
        df = e["df"]
        d = df.assign(Both_are_verified=_all_verified(df, DEMORPH_VERIFY))
        d_12_13 = d.loc[d["pose"].isin([12, 13])]
        dist_cols = _resolve_dist_cols(
            df, ALL_PAIR_KEYS, ALL_PAIR_DIST_COLS
        ) or _resolve_dist_cols(df, TARGET_KEYS, TARGET_DIST_COLS)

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
            if "M_vs_A" in dist_cols:
                row["μ(M_vs_A)"] = f"{df[dist_cols['M_vs_A']].mean():.3f}"
            row["μ(DA_vs_A)"] = f"{df[dist_cols['DA_vs_A']].mean():.3f}"
            if "M_vs_C" in dist_cols:
                row["μ(M_vs_C)"] = f"{df[dist_cols['M_vs_C']].mean():.3f}"
            row["μ(DC_vs_C)"] = f"{df[dist_cols['DC_vs_C']].mean():.3f}"
        cross_cols = _resolve_dist_cols(df, CROSS_KEYS, CROSS_DIST_COLS)
        if cross_cols is not None:
            row["μ(DC_vs_A)"] = f"{df[cross_cols['DC_vs_A']].mean():.3f}"
            row["μ(DA_vs_C)"] = f"{df[cross_cols['DA_vs_C']].mean():.3f}"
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
            threshold=threshold,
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
    threshold: float = THRESHOLD,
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
            threshold=threshold,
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
    threshold: float = THRESHOLD,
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
            threshold=threshold,
        )
        if saved is not None and out is not None:
            print(f"![{Path(plot_filename).stem}](plots/{saved.name})\n", file=out)


def run_gate_check(
    csv_path: str | Path,
    output: str | Path | None = None,
    plot: bool = True,
    inline: bool = False,
    write_file: bool = True,
    threshold: float = THRESHOLD,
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
                    threshold=threshold,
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
                    threshold=threshold,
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
                threshold=threshold,
            )

    if summary_dir is not None and md_path is not None:
        print(f"Summary written to {summary_dir} ({md_path.name})")
    return summary_dir


def main(argv=None) -> None:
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
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help=f"Threshold drawn in the plots; use the one given to distance.py (default: {THRESHOLD})",
    )
    args = parser.parse_args(argv)
    try:
        run_gate_check(
            csv_path=args.csv, output=args.output, plot=args.plot, threshold=args.threshold
        )
    except ValueError as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
