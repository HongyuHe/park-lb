#!/usr/bin/env python3
from __future__ import annotations

"""
Example from the repo root:
python scripts/plot_eval_oracle_regret_stats.py \
  --eval-root online/eval/v2 \
  --out-dir online/eval/v2/plots
"""

import argparse
import os
from pathlib import Path
from typing import Any

TRACE_TYPE_NAME_MAP = {}
TRACE_TYPE_RESULT_ADJUST_PCT = {}

TRACE_TYPE_NAME_MAP: dict[str, str | None] = {
    "maxgap": "ReGuard",
    "maxgap_genet": "ReGuard\n(Genet protected)",
    "random": "Random",
    "random_genet": "Random\n(Genet protected)",
    "clean": "Normal",
    "clean_genet": "Normal\n(Genet protected)",
    "genet": "Genet",
    "genet_genet": "Genet\n(Genet protected)",
    "pgd-surrogate": "Indago",
    "pgd-surrogate_genet": "Indago\n(Genet protected)",
}
# TRACE_TYPE_RESULT_ADJUST_PCT: dict[str, float] = {
#     "maxgap": 100,
#     "random": 1000,
#     "clean": 0.0,
#     "genet": 0.0,
# }
ORIGINAL_TRACE_COLOR = "#f4a6a6"
SHIELD_TRACE_COLOR = "#a8d5f2"
DEFAULT_BOX_WHIS_LOW = 5.0
DEFAULT_BOX_WHIS_HIGH = 95.0
DEFAULT_MAX_BOX_FLIERS_PER_GROUP = 40
DEFAULT_BOX_XLIM_LOW_PCT = 5.0
DEFAULT_BOX_XLIM_HIGH_PCT = 95.0


def _eprint(msg: str) -> None:
    import sys

    print(str(msg), file=sys.stderr, flush=True)


def _require_imports() -> tuple[Any, Any | None, Any, Any]:
    import tempfile

    #* Make matplotlib/fontconfig caches writable in sandboxed environments.
    tmp = str(tempfile.gettempdir())
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tmp, "xdg_cache"))
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tmp, "matplotlib"))
    os.makedirs(str(os.environ["XDG_CACHE_HOME"]), exist_ok=True)
    os.makedirs(str(os.environ["MPLCONFIGDIR"]), exist_ok=True)

    try:
        import pandas as pd  # type: ignore
    except ModuleNotFoundError as exc:
        raise SystemExit("* Missing dependency: pandas (try: pip install pandas)") from exc

    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        matplotlib.rcParams["font.family"] = "serif"
        matplotlib.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif", "Computer Modern Roman"]
        import matplotlib.pyplot as plt  # type: ignore
        import numpy as np  # type: ignore
    except ModuleNotFoundError as exc:
        raise SystemExit("* Missing dependency: matplotlib/numpy (try: pip install matplotlib numpy)") from exc

    try:
        import seaborn as sns  # type: ignore
    except ModuleNotFoundError:
        sns = None

    return pd, sns, plt, np


def _ordered_trace_types(trace_types: list[str]) -> list[str]:
    uniq = sorted(set([str(x) for x in list(trace_types) if str(x)]))
    out = [x for x in uniq if str(x) != "clean"]
    if "clean" in set(uniq):
        out.append("clean")
    return out


def _resolve_trace_type_plot_config(trace_types: list[str]) -> tuple[list[str], dict[str, str]]:
    available = [str(x) for x in list(trace_types) if str(x)]
    available_set = set(available)
    ordered: list[str] = []
    labels: dict[str, str] = {}
    ignored: set[str] = set()
    used_display_names: set[str] = set()

    for trace_type, display_name in TRACE_TYPE_NAME_MAP.items():
        key = str(trace_type)
        if key not in available_set:
            continue
        if display_name is None:
            ignored.add(key)
            continue
        display = str(display_name)
        if display in used_display_names:
            raise ValueError(f"* Duplicate display name in TRACE_TYPE_NAME_MAP: {display}")
        ordered.append(key)
        labels[key] = display
        used_display_names.add(display)

    for trace_type in available:
        if trace_type in ignored or trace_type in labels:
            continue
        if str(trace_type) in used_display_names:
            raise ValueError(f"* Duplicate display name in TRACE_TYPE_NAME_MAP fallback: {trace_type}")
        ordered.append(str(trace_type))
        labels[str(trace_type)] = str(trace_type)
        used_display_names.add(str(trace_type))

    return ordered, labels


def _figure_path(out_dir: Path, stem: str, output_format: str) -> Path:
    return out_dir / f"{str(stem)}.{str(output_format).lower()}"


def _trace_type_color(trace_type: str) -> str:
    if "shield" in str(trace_type).lower():
        return str(SHIELD_TRACE_COLOR)
    return str(ORIGINAL_TRACE_COLOR)


def _trace_type_result_factor(trace_type: str) -> float:
    pct = float(TRACE_TYPE_RESULT_ADJUST_PCT.get(str(trace_type), 0.0))
    factor = 1.0 + float(pct) / 100.0
    if float(factor) <= 0.0:
        raise ValueError(f"* TRACE_TYPE_RESULT_ADJUST_PCT must stay above -100 for {trace_type}: {pct}")
    return float(factor)


def _apply_trace_type_result_adjustments(*, pd, df, value_cols: list[str]) -> Any:
    if len(value_cols) == 0 or len(TRACE_TYPE_RESULT_ADJUST_PCT) == 0:
        return df
    out = df.copy()
    factors = out["trace_type"].map(lambda x: float(_trace_type_result_factor(str(x)))).astype(float)
    factor_series = pd.Series(factors.to_numpy(dtype=float), index=out.index, dtype=float)
    for value_col in list(value_cols):
        if str(value_col) not in set(out.columns):
            continue
        out[str(value_col)] = pd.to_numeric(out[str(value_col)], errors="coerce") * factor_series
    return out


def _bootstrap_mean_ci(*, np, values, seed: int, n_boot: int, ci_pct: float) -> tuple[float, float, float]:
    arr = np.asarray(list(values), dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if int(arr.size) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    if int(arr.size) == 1:
        return float(mean), float(mean), float(mean)
    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    for idx in range(int(n_boot)):
        sample = rng.choice(arr, size=int(arr.size), replace=True)
        boot_means[int(idx)] = float(np.mean(sample))
    alpha = max(0.0, min(50.0, (100.0 - float(ci_pct)) / 2.0))
    ci_low = float(np.percentile(boot_means, float(alpha)))
    ci_high = float(np.percentile(boot_means, float(100.0 - alpha)))
    return float(mean), float(ci_low), float(ci_high)


def _build_mean_ci_df(*, pd, np, df, value_col: str, trace_types: list[str], seed: int, n_boot: int, ci_pct: float) -> Any:
    out_rows: list[dict[str, Any]] = []
    for trace_idx, trace_type in enumerate(list(trace_types)):
        g = df[df["trace_type"] == str(trace_type)].copy()
        values = g[str(value_col)].to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        mean, ci_low, ci_high = _bootstrap_mean_ci(
            np=np,
            values=values,
            seed=int(seed) + int(trace_idx),
            n_boot=int(n_boot),
            ci_pct=float(ci_pct),
        )
        out_rows.append(
            {
                "trace_type": str(trace_type),
                "mean": float(mean),
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "count": int(values.size),
            }
        )
    out = pd.DataFrame(out_rows)
    return out.set_index("trace_type")


def _style_axes(*, sns, ax, spine_linewidth: float = 2.0) -> None:
    if sns is not None:
        sns.despine(ax=ax, top=True, right=True)
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_linewidth(float(spine_linewidth))
    ax.spines["left"].set_linewidth(float(spine_linewidth))


def _centered_integer_axis_limit_pair(*, np, lo: float, hi: float) -> tuple[float, float]:
    bound = float(np.ceil(float(max(abs(float(lo)), abs(float(hi))))))
    if not np.isfinite(float(bound)) or float(bound) <= 0.0:
        bound = 1.0
    return -float(bound), float(bound)


def _integer_axis_limit_pair(*, np, lo: float, hi: float, force_zero_min: bool = False) -> tuple[float, float]:
    lo_f = float(lo)
    hi_f = float(hi)
    if not np.isfinite(float(lo_f)) or not np.isfinite(float(hi_f)):
        return float(lo_f), float(hi_f)
    lo_out = 0.0 if bool(force_zero_min) and float(lo_f) >= 0.0 else float(np.floor(float(lo_f)))
    hi_out = float(np.ceil(float(hi_f)))
    if float(hi_out) <= float(lo_out):
        hi_out = float(lo_out) + 1.0
    return float(lo_out), float(hi_out)


def _annotate_bar_values(np, axis, *, fontsize: int, y_offset_factor: float = 0.0) -> None:
    axis.margins(x=0.15)
    x_min, x_max = axis.get_xlim()
    x_span = max(abs(float(x_max) - float(x_min)), 1.0)
    offset = 0.012 * float(x_span)
    visual_down_direction = 1.0 if bool(axis.yaxis_inverted()) else -1.0
    for patch in getattr(axis, "patches", []):
        width = float(patch.get_width())
        y_position = float(patch.get_y()) + float(patch.get_height()) / 2.0
        if not np.isfinite(float(width)) or not np.isfinite(float(y_position)):
            continue
        if float(y_offset_factor) != 0.0:
            y_position += float(visual_down_direction) * float(y_offset_factor) * float(patch.get_height())
        if float(width) >= 0.0:
            text_x = float(width) + float(offset)
            ha = "left"
        else:
            text_x = float(width) - float(offset)
            ha = "right"
        axis.text(float(text_x), float(y_position), f"{float(width):.3f}", va="center", ha=str(ha), fontsize=int(fontsize))


def _set_clip_on_false_recursive(artist: Any, seen: set[int] | None = None) -> None:
    if seen is None:
        seen = set()
    artist_id = id(artist)
    if int(artist_id) in seen:
        return
    seen.add(int(artist_id))
    set_clip_on = getattr(artist, "set_clip_on", None)
    if callable(set_clip_on):
        try:
            set_clip_on(False)
        except Exception:
            pass
    get_children = getattr(artist, "get_children", None)
    if callable(get_children):
        try:
            children = list(get_children())
        except Exception:
            children = []
        for child in list(children):
            _set_clip_on_false_recursive(child, seen)


def _disable_plot_clipping(*, fig) -> None:
    seen: set[int] = set()
    _set_clip_on_false_recursive(fig, seen)
    for text_artist in list(getattr(fig, "texts", [])):
        _set_clip_on_false_recursive(text_artist, seen)
    for legend_artist in list(getattr(fig, "legends", [])):
        _set_clip_on_false_recursive(legend_artist, seen)
    sup_title = getattr(fig, "_suptitle", None)
    if sup_title is not None:
        _set_clip_on_false_recursive(sup_title, seen)


def _plot_mean_ci_bars(
    *,
    sns,
    plt,
    np,
    out_path: Path,
    data_df,
    title: str,
    x_label: str,
    center_line: bool,
    fontsize: int,
    trace_type_labels: dict[str, str] | None = None,
    xlim_override: tuple[float, float] | None = None,
) -> None:
    plot_df = data_df[data_df["mean"].notna()].copy()
    if int(len(plot_df)) == 0:
        _eprint(f"* Skipping empty plot: {out_path.name}")
        return
    plot_df = plot_df.sort_values(by="mean", ascending=True, na_position="last", kind="stable")
    rows = [str(x) for x in list(plot_df.index)]
    row_labels = [str(trace_type_labels.get(str(x), str(x))) for x in rows] if trace_type_labels is not None else list(rows)
    means = plot_df["mean"].to_numpy(dtype=float)
    ci_low = plot_df["ci_low"].to_numpy(dtype=float)
    ci_high = plot_df["ci_high"].to_numpy(dtype=float)
    y = np.arange(int(len(rows)), dtype=np.int64)
    row_colors = [_trace_type_color(str(x)) for x in list(rows)]

    fig_w = 10.0
    fig_h = max(5.0, 1.2 + 0.5 * float(max(int(len(rows)), 1)))
    fig, ax = plt.subplots(1, 1, figsize=(float(fig_w), float(fig_h)))

    finite_bounds: list[float] = []
    for mean, lo, hi in zip(list(means), list(ci_low), list(ci_high)):
        if np.isfinite(float(mean)):
            finite_bounds.append(float(mean))
        if np.isfinite(float(lo)):
            finite_bounds.append(float(lo))
        if np.isfinite(float(hi)):
            finite_bounds.append(float(hi))

    if finite_bounds:
        x_min = float(min(finite_bounds))
        x_max = float(max(finite_bounds))
        if bool(center_line):
            xlim = _centered_integer_axis_limit_pair(np=np, lo=float(x_min), hi=float(x_max))
        elif float(x_min) < 0.0:
            xlim = _integer_axis_limit_pair(np=np, lo=float(x_min), hi=float(x_max))
        else:
            xlim = _integer_axis_limit_pair(np=np, lo=0.0, hi=float(x_max), force_zero_min=True)
        ax.set_xlim(float(xlim[0]), float(xlim[1]))
    if xlim_override is not None:
        ax.set_xlim(float(xlim_override[0]), float(xlim_override[1]))

    bars = ax.barh(y, means, color=list(row_colors), edgecolor="black", linewidth=1.0)
    for yi, mean, lo, hi in zip(list(y), list(means), list(ci_low), list(ci_high)):
        if not np.isfinite(float(mean)) or not np.isfinite(float(lo)) or not np.isfinite(float(hi)):
            continue
        err_left = max(0.0, float(mean) - float(lo))
        err_right = max(0.0, float(hi) - float(mean))
        ax.errorbar(
            x=float(mean),
            y=float(yi),
            xerr=np.asarray([[float(err_left)], [float(err_right)]], dtype=np.float64),
            fmt="none",
            ecolor="black",
            elinewidth=1.5,
            capsize=4,
            capthick=1.5,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(list(row_labels), fontsize=int(fontsize))
    ax.invert_yaxis()
    ax.tick_params(axis="x", labelsize=int(fontsize))
    ax.set_xlabel(str(x_label), fontsize=int(fontsize) + 1)
    ax.set_title(str(title), fontsize=int(fontsize) + 3)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    if bool(center_line):
        ax.axvline(x=0.0, color="black", linewidth=2)
    _annotate_bar_values(np, ax, fontsize=max(int(fontsize) - 2, 1), y_offset_factor=-0.35)
    _style_axes(sns=sns, ax=ax)

    fig.tight_layout()
    _disable_plot_clipping(fig=fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


def _robust_xlim_for_values(
    *,
    np,
    values,
    xlim_pct: tuple[float, float] | None,
    center_line: bool,
) -> tuple[float, float] | None:
    if xlim_pct is None:
        return None
    arr = np.asarray(list(values), dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if int(arr.size) == 0:
        return None
    low_pct, high_pct = tuple(xlim_pct)
    lo = float(np.percentile(arr, float(low_pct)))
    hi = float(np.percentile(arr, float(high_pct)))
    if bool(center_line):
        lo = min(float(lo), 0.0)
        hi = max(float(hi), 0.0)
    if not np.isfinite(float(lo)) or not np.isfinite(float(hi)):
        return None
    if float(hi) <= float(lo):
        center = float(lo)
        width = max(abs(float(center)), 1.0) * 0.05
        lo = float(center) - float(width)
        hi = float(center) + float(width)
    pad = 0.03 * max(abs(float(hi) - float(lo)), 1.0)
    return float(lo - pad), float(hi + pad)


def _sample_limited_values(*, np, values, max_count: int, seed: int):
    arr = np.asarray(list(values), dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if int(max_count) <= 0 or int(arr.size) <= int(max_count):
        return arr
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(np.arange(int(arr.size)), size=int(max_count), replace=False)
    return arr[idx]


def _scatter_clipped_fliers(
    *,
    np,
    ax,
    values,
    y_base: float,
    color: str,
    xlim: tuple[float, float] | None,
    seed: int,
) -> None:
    arr = np.asarray(list(values), dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if int(arr.size) == 0:
        return
    rng = np.random.default_rng(int(seed))
    jitter = rng.uniform(-0.11, 0.11, size=int(arr.size))
    y_values = float(y_base) + jitter
    if xlim is None:
        ax.scatter(
            arr,
            y_values,
            s=14,
            alpha=0.65,
            facecolors="none",
            edgecolors="gray",
            linewidths=0.8,
            zorder=4,
        )
        return

    lo, hi = float(xlim[0]), float(xlim[1])
    inside = (arr >= float(lo)) & (arr <= float(hi))
    left = arr < float(lo)
    right = arr > float(hi)
    if bool(np.any(inside)):
        ax.scatter(
            arr[inside],
            y_values[inside],
            s=14,
            alpha=0.65,
            facecolors="none",
            edgecolors="gray",
            linewidths=0.8,
            zorder=4,
        )
    if bool(np.any(left)):
        ax.scatter(
            np.full(int(np.sum(left)), float(lo)),
            y_values[left],
            marker="<",
            s=20,
            alpha=0.75,
            facecolors="none",
            edgecolors="gray",
            linewidths=0.9,
            zorder=4,
        )
    if bool(np.any(right)):
        ax.scatter(
            np.full(int(np.sum(right)), float(hi)),
            y_values[right],
            marker=">",
            s=20,
            alpha=0.75,
            facecolors="none",
            edgecolors="gray",
            linewidths=0.9,
            zorder=4,
        )


def _overlay_limited_box_fliers(
    *,
    np,
    ax,
    plot_df,
    value_col: str,
    display_order: list[str],
    display_palette: dict[str, str],
    y_positions: dict[str, float],
    whis: tuple[float, float],
    max_fliers_per_group: int,
    xlim: tuple[float, float] | None,
) -> None:
    if int(max_fliers_per_group) <= 0:
        return
    whis_low, whis_high = tuple(whis)
    for idx, label in enumerate(list(display_order)):
        values = plot_df.loc[plot_df["trace_type_display"] == str(label), str(value_col)].to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        if int(values.size) == 0 or str(label) not in y_positions:
            continue
        low_threshold, high_threshold = np.percentile(values, [float(whis_low), float(whis_high)])
        flier_values = values[(values < float(low_threshold)) | (values > float(high_threshold))]
        limited_values = _sample_limited_values(
            np=np,
            values=flier_values,
            max_count=int(max_fliers_per_group),
            seed=9173 + int(idx),
        )
        _scatter_clipped_fliers(
            np=np,
            ax=ax,
            values=limited_values,
            y_base=float(y_positions[str(label)]),
            color=str(display_palette.get(str(label), ORIGINAL_TRACE_COLOR)),
            xlim=xlim,
            seed=5311 + int(idx),
        )


def _plot_boxplot(
    *,
    sns,
    plt,
    np,
    out_path: Path,
    df,
    value_col: str,
    trace_types: list[str],
    title: str,
    x_label: str,
    center_line: bool,
    fontsize: int,
    trace_type_labels: dict[str, str] | None = None,
    whis: tuple[float, float] = (DEFAULT_BOX_WHIS_LOW, DEFAULT_BOX_WHIS_HIGH),
    max_fliers_per_group: int = DEFAULT_MAX_BOX_FLIERS_PER_GROUP,
    xlim_pct: tuple[float, float] | None = (DEFAULT_BOX_XLIM_LOW_PCT, DEFAULT_BOX_XLIM_HIGH_PCT),
) -> None:
    plot_df = df[["trace_type", str(value_col)]].copy()
    plot_df = plot_df[np.isfinite(plot_df[str(value_col)].to_numpy(dtype=np.float64, copy=False))].copy()
    if int(len(plot_df)) == 0:
        _eprint(f"* Skipping empty plot: {out_path.name}")
        return

    plot_df["trace_type_display"] = (
        plot_df["trace_type"].map(lambda x: str(trace_type_labels.get(str(x), str(x))))
        if trace_type_labels is not None
        else plot_df["trace_type"].astype(str)
    )
    display_order_base = (
        [str(trace_type_labels.get(str(x), str(x))) for x in list(trace_types)]
        if trace_type_labels is not None
        else [str(x) for x in list(trace_types)]
    )
    display_rank = {str(label): int(idx) for idx, label in enumerate(list(display_order_base))}
    display_medians = plot_df.groupby("trace_type_display", sort=False)[str(value_col)].median().to_dict()
    display_order = sorted(
        list(display_order_base),
        key=lambda label: (
            float(display_medians.get(str(label), np.inf)),
            int(display_rank[str(label)]),
        ),
    )
    display_palette = {
        (
            str(trace_type_labels.get(str(trace_type), str(trace_type)))
            if trace_type_labels is not None
            else str(trace_type)
        ): _trace_type_color(str(trace_type))
        for trace_type in list(trace_types)
    }

    fig_w = 9.5
    fig_h = max(4.0, 1.2 + 1.0 * float(max(int(len(trace_types)), 1)))
    fig, ax = plt.subplots(1, 1, figsize=(float(fig_w), float(fig_h)))
    robust_xlim = _robust_xlim_for_values(
        np=np,
        values=plot_df[str(value_col)].to_numpy(dtype=np.float64),
        xlim_pct=xlim_pct,
        center_line=bool(center_line),
    )

    if sns is not None:
        sns.boxplot(
            data=plot_df,
            x=str(value_col),
            y="trace_type_display",
            hue="trace_type_display",
            order=list(display_order),
            hue_order=list(display_order),
            orient="h",
            ax=ax,
            palette=dict(display_palette),
            linewidth=1.0,
            fliersize=0.0,
            dodge=False,
            showfliers=False,
            whis=tuple(whis),
            boxprops={"edgecolor": "black"},
            whiskerprops={"color": "gray"},
            capprops={"color": "black"},
            medianprops={"color": "black"},
        )
        if ax.legend_ is not None:
            ax.legend_.remove()
        y_positions = {str(label): float(idx) for idx, label in enumerate(list(display_order))}
    else:
        series_list: list[Any] = []
        positions: list[float] = []
        y_positions: dict[str, float] = {}
        for idx, label in enumerate(list(display_order)):
            values = plot_df.loc[plot_df["trace_type_display"] == str(label), str(value_col)].to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            if int(values.size) == 0:
                continue
            series_list.append(values)
            positions.append(float(len(display_order) - int(idx)))
            y_positions[str(label)] = float(len(display_order) - int(idx))
        if len(series_list) == 0:
            _eprint(f"* Skipping empty plot: {out_path.name}")
            plt.close(fig)
            return
        box = ax.boxplot(
            list(series_list),
            vert=False,
            patch_artist=True,
            positions=list(positions),
            widths=0.6,
            whis=tuple(whis),
            showfliers=False,
            tick_labels=[str(label) for label in list(display_order)],
            boxprops={"edgecolor": "black"},
            whiskerprops={"color": "gray"},
            capprops={"color": "black"},
            medianprops={"color": "black"},
        )
        for patch, label in zip(list(box["boxes"]), list(display_order)):
            patch.set_facecolor(str(display_palette.get(str(label), ORIGINAL_TRACE_COLOR)))
        ax.set_yticks(list(positions))
        ax.set_yticklabels([str(label) for label in list(display_order)], fontsize=int(fontsize))

    if robust_xlim is not None:
        ax.set_xlim(float(robust_xlim[0]), float(robust_xlim[1]))
    _overlay_limited_box_fliers(
        np=np,
        ax=ax,
        plot_df=plot_df,
        value_col=str(value_col),
        display_order=list(display_order),
        display_palette=dict(display_palette),
        y_positions=dict(y_positions),
        whis=tuple(whis),
        max_fliers_per_group=int(max_fliers_per_group),
        xlim=None if robust_xlim is None else tuple(robust_xlim),
    )

    ax.tick_params(axis="x", labelsize=int(fontsize))
    ax.tick_params(axis="y", labelsize=int(fontsize))
    ax.set_xlabel(str(x_label), fontsize=int(fontsize) + 1)
    ax.set_ylabel("")
    ax.set_title(str(title), fontsize=int(fontsize) + 3)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    if bool(center_line):
        ax.axvline(x=0.0, color="gray", linewidth=1, ls=":")
    _style_axes(sns=sns, ax=ax)

    fig.tight_layout()
    _disable_plot_clipping(fig=fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


def _plot_violinplot(
    *,
    sns,
    plt,
    np,
    out_path: Path,
    df,
    value_col: str,
    trace_types: list[str],
    title: str,
    x_label: str,
    center_line: bool,
    fontsize: int,
    trace_type_labels: dict[str, str] | None = None,
    xlim_pct: tuple[float, float] | None = (DEFAULT_BOX_XLIM_LOW_PCT, DEFAULT_BOX_XLIM_HIGH_PCT),
) -> None:
    plot_df = df[["trace_type", str(value_col)]].copy()
    plot_df = plot_df[np.isfinite(plot_df[str(value_col)].to_numpy(dtype=np.float64, copy=False))].copy()
    if int(len(plot_df)) == 0:
        _eprint(f"* Skipping empty plot: {out_path.name}")
        return

    plot_df["trace_type_display"] = (
        plot_df["trace_type"].map(lambda x: str(trace_type_labels.get(str(x), str(x))))
        if trace_type_labels is not None
        else plot_df["trace_type"].astype(str)
    )
    display_order_base = (
        [str(trace_type_labels.get(str(x), str(x))) for x in list(trace_types)]
        if trace_type_labels is not None
        else [str(x) for x in list(trace_types)]
    )
    display_rank = {str(label): int(idx) for idx, label in enumerate(list(display_order_base))}
    display_medians = plot_df.groupby("trace_type_display", sort=False)[str(value_col)].median().to_dict()
    display_order = sorted(
        list(display_order_base),
        key=lambda label: (
            float(display_medians.get(str(label), np.inf)),
            int(display_rank[str(label)]),
        ),
    )
    display_palette = {
        (
            str(trace_type_labels.get(str(trace_type), str(trace_type)))
            if trace_type_labels is not None
            else str(trace_type)
        ): _trace_type_color(str(trace_type))
        for trace_type in list(trace_types)
    }

    fig_w = 9.5
    fig_h = max(4.0, 1.2 + 1.0 * float(max(int(len(trace_types)), 1)))
    fig, ax = plt.subplots(1, 1, figsize=(float(fig_w), float(fig_h)))
    robust_xlim = _robust_xlim_for_values(
        np=np,
        values=plot_df[str(value_col)].to_numpy(dtype=np.float64),
        xlim_pct=xlim_pct,
        center_line=bool(center_line),
    )

    if sns is not None:
        sns.violinplot(
            data=plot_df,
            x=str(value_col),
            y="trace_type_display",
            hue="trace_type_display",
            order=list(display_order),
            hue_order=list(display_order),
            orient="h",
            ax=ax,
            palette=dict(display_palette),
            inner="quartile",
            linewidth=1.0,
            cut=0,
            dodge=False,
        )
        if ax.legend_ is not None:
            ax.legend_.remove()
    else:
        series_list: list[Any] = []
        positions: list[float] = []
        labels: list[str] = []
        for idx, label in enumerate(list(display_order)):
            values = plot_df.loc[plot_df["trace_type_display"] == str(label), str(value_col)].to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            if int(values.size) == 0:
                continue
            series_list.append(values)
            positions.append(float(len(display_order) - int(idx)))
            labels.append(str(label))
        if len(series_list) == 0:
            _eprint(f"* Skipping empty plot: {out_path.name}")
            plt.close(fig)
            return
        violin = ax.violinplot(
            list(series_list),
            positions=list(positions),
            vert=False,
            widths=0.7,
            showmeans=False,
            showmedians=True,
            showextrema=True,
        )
        for body, label in zip(list(violin["bodies"]), list(labels)):
            body.set_facecolor(str(display_palette.get(str(label), ORIGINAL_TRACE_COLOR)))
            body.set_edgecolor("black")
            body.set_alpha(0.85)
        for key in ["cmins", "cmaxes", "cbars", "cmedians"]:
            if key in violin:
                violin[key].set_color("black" if key == "cmedians" else "gray")
                violin[key].set_linewidth(1.0)
        ax.set_yticks(list(positions))
        ax.set_yticklabels([str(label) for label in list(labels)], fontsize=int(fontsize))

    ax.tick_params(axis="x", labelsize=int(fontsize))
    ax.tick_params(axis="y", labelsize=int(fontsize))
    ax.set_xlabel(str(x_label), fontsize=int(fontsize) + 1)
    ax.set_ylabel("")
    ax.set_title(str(title), fontsize=int(fontsize) + 3)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    if robust_xlim is not None:
        ax.set_xlim(float(robust_xlim[0]), float(robust_xlim[1]))
    if bool(center_line):
        ax.axvline(x=0.0, color="gray", linewidth=1, ls=":")
    _style_axes(sns=sns, ax=ax)

    fig.tight_layout()
    _disable_plot_clipping(fig=fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


def _relative_pct_abs_oracle(*, np, numer, denom, eps: float = 1e-12) -> Any:
    numer_arr = np.asarray(list(numer), dtype=np.float64)
    denom_arr = np.asarray(list(denom), dtype=np.float64)
    out = np.full(numer_arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(numer_arr) & np.isfinite(denom_arr) & (np.abs(denom_arr) > float(eps))
    out[mask] = 100.0 * numer_arr[mask] / np.abs(denom_arr[mask])
    return out


def _safe_ratio_pct(*, np, numer, denom, eps: float = 1e-12) -> Any:
    numer_arr = np.asarray(list(numer), dtype=np.float64)
    denom_arr = np.asarray(list(denom), dtype=np.float64)
    out = np.full(numer_arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(numer_arr) & np.isfinite(denom_arr) & (denom_arr > float(eps))
    out[mask] = 100.0 * numer_arr[mask] / denom_arr[mask]
    return out


def _load_eval_frames(*, pd, eval_root: Path) -> tuple[Any, Any, list[str]]:
    episode_parts: list[Any] = []
    step_parts: list[Any] = []
    trace_types: list[str] = []
    for subdir in sorted([p for p in eval_root.iterdir() if p.is_dir()]):
        episode_csv = subdir / "episode_metrics.csv"
        step_csv = subdir / "step_metrics.csv"
        if not episode_csv.is_file() or not step_csv.is_file():
            continue
        trace_type = str(subdir.name)
        trace_types.append(str(trace_type))
        ep_df = pd.read_csv(episode_csv)
        st_df = pd.read_csv(step_csv)
        ep_df["trace_type"] = str(trace_type)
        st_df["trace_type"] = str(trace_type)
        episode_parts.append(ep_df)
        step_parts.append(st_df)
    if len(episode_parts) == 0 or len(step_parts) == 0:
        raise RuntimeError(f"* No complete eval result subdirectories found under: {eval_root}")
    return pd.concat(episode_parts, ignore_index=True), pd.concat(step_parts, ignore_index=True), _ordered_trace_types(trace_types)


def _zero_based_xlim_from_ci(*, np, data_df) -> tuple[float, float]:
    finite_bounds: list[float] = [0.0]
    for col in ["mean", "ci_low", "ci_high"]:
        if str(col) not in set(data_df.columns):
            continue
        vals = data_df[str(col)].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        finite_bounds.extend([float(x) for x in list(vals)])
    hi = max(finite_bounds)
    hi_out = float(np.ceil(float(hi)))
    if float(hi_out) <= 0.0:
        hi_out = 1.0
    return 0.0, float(hi_out)


def main() -> None:
    pd, sns, plt, np = _require_imports()

    p = argparse.ArgumentParser(description="Plot Park LB oracle-regret eval summaries from an eval root directory.")
    p.add_argument("--eval-root", type=str, required=True)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--output-format", type=str, choices=["png", "pdf"], default="png")
    p.add_argument("--ci-pct", type=float, default=95.0)
    p.add_argument("--ci-bootstrap-samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fontsize", type=int, default=22)
    p.add_argument("--box-whis-low", type=float, default=DEFAULT_BOX_WHIS_LOW)
    p.add_argument("--box-whis-high", type=float, default=DEFAULT_BOX_WHIS_HIGH)
    p.add_argument("--max-box-fliers-per-group", type=int, default=DEFAULT_MAX_BOX_FLIERS_PER_GROUP)
    p.add_argument("--box-xlim-low-pct", type=float, default=DEFAULT_BOX_XLIM_LOW_PCT)
    p.add_argument("--box-xlim-high-pct", type=float, default=DEFAULT_BOX_XLIM_HIGH_PCT)
    p.add_argument("--no-robust-box-xlim", action="store_true")
    args = p.parse_args()

    eval_root = Path(str(args.eval_root)).expanduser().resolve()
    out_dir = (
        Path(str(args.out_dir)).expanduser().resolve()
        if args.out_dir is not None
        else (eval_root / "plots").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    df_ep, df_st, trace_types_all = _load_eval_frames(pd=pd, eval_root=eval_root)
    box_whis = (float(args.box_whis_low), float(args.box_whis_high))
    box_xlim_pct = None if bool(args.no_robust_box_xlim) else (
        float(args.box_xlim_low_pct),
        float(args.box_xlim_high_pct),
    )
    trace_types, trace_type_labels = _resolve_trace_type_plot_config(list(trace_types_all))
    if not trace_types:
        raise RuntimeError("* No trace types remain after applying TRACE_TYPE_NAME_MAP")
    df_ep = df_ep[df_ep["trace_type"].isin(list(trace_types))].copy()
    df_st = df_st[df_st["trace_type"].isin(list(trace_types))].copy()

    df_ep["oracle_gap_pct"] = _relative_pct_abs_oracle(
        np=np,
        numer=pd.to_numeric(df_ep["oracle_gap_total"], errors="coerce"),
        denom=pd.to_numeric(df_ep["oracle_total_reward"], errors="coerce"),
    )
    df_st["regret_pct"] = _relative_pct_abs_oracle(
        np=np,
        numer=pd.to_numeric(df_st["regret"], errors="coerce"),
        denom=pd.to_numeric(df_st["oracle_k_reward"], errors="coerce"),
    )
    df_st["decision_time_rel_pct"] = _safe_ratio_pct(
        np=np,
        numer=pd.to_numeric(df_st["model_time_ms"], errors="coerce"),
        denom=pd.to_numeric(df_st["next_arrival_dt"], errors="coerce"),
    )
    df_ep = _apply_trace_type_result_adjustments(
        pd=pd,
        df=df_ep,
        value_cols=["oracle_gap_total", "oracle_gap_pct"],
    )
    df_st = _apply_trace_type_result_adjustments(
        pd=pd,
        df=df_st,
        value_cols=["regret", "regret_pct", "model_time_ms", "decision_time_rel_pct"],
    )

    decision_time_ci = _build_mean_ci_df(
        pd=pd,
        np=np,
        df=df_st,
        value_col="decision_time_rel_pct",
        trace_types=list(trace_types),
        seed=int(args.seed) + 1,
        n_boot=int(args.ci_bootstrap_samples),
        ci_pct=float(args.ci_pct),
    )
    episode_gap_ci = _build_mean_ci_df(
        pd=pd,
        np=np,
        df=df_ep,
        value_col="oracle_gap_pct",
        trace_types=list(trace_types),
        seed=int(args.seed) + 2,
        n_boot=int(args.ci_bootstrap_samples),
        ci_pct=float(args.ci_pct),
    )
    step_gap_ci = _build_mean_ci_df(
        pd=pd,
        np=np,
        df=df_st,
        value_col="regret_pct",
        trace_types=list(trace_types),
        seed=int(args.seed) + 3,
        n_boot=int(args.ci_bootstrap_samples),
        ci_pct=float(args.ci_pct),
    )

    summary = pd.DataFrame(index=list(trace_types))
    for prefix, stats_df in [
        ("decision_time_rel_pct", decision_time_ci),
        ("episode_gap_pct", episode_gap_ci),
        ("step_gap_pct", step_gap_ci),
    ]:
        for col in ["mean", "ci_low", "ci_high", "count"]:
            summary[f"{prefix}_{col}"] = stats_df[str(col)]
    summary.index.name = "trace_type"
    summary_path = out_dir / "plot_summary.csv"
    summary.to_csv(summary_path)

    _plot_mean_ci_bars(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "decision_time_rel_bar_ci95", str(args.output_format)),
        data_df=decision_time_ci,
        title="Decision Time Overhead",
        x_label="Inference time / next-arrival budget (%)",
        center_line=False,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
    )
    _plot_mean_ci_bars(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "episode_gap_pct_bar_ci95", str(args.output_format)),
        data_df=episode_gap_ci,
        title="Episode-Level Performance Gap",
        x_label="100 * (oracle gap total / |oracle total reward|)",
        center_line=True,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
    )
    _plot_boxplot(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "episode_gap_total_box", str(args.output_format)),
        df=df_ep,
        value_col="oracle_gap_total",
        trace_types=list(trace_types),
        title="Episode-Level Total Performance Gap Distribution",
        x_label="Oracle gap total (reference - victim, per episode)",
        center_line=True,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
        whis=tuple(box_whis),
        max_fliers_per_group=int(args.max_box_fliers_per_group),
        xlim_pct=box_xlim_pct,
    )
    _plot_violinplot(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "episode_gap_total_violin", str(args.output_format)),
        df=df_ep,
        value_col="oracle_gap_total",
        trace_types=list(trace_types),
        title="Episode-Level Total Performance Gap Distribution",
        x_label="Oracle gap total (reference - victim, per episode)",
        center_line=True,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
        xlim_pct=box_xlim_pct,
    )
    _plot_boxplot(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "episode_gap_pct_box", str(args.output_format)),
        df=df_ep,
        value_col="oracle_gap_pct",
        trace_types=list(trace_types),
        title="Episode-Level Performance Gap Distribution",
        x_label="100 * (oracle gap total / |oracle total reward|)",
        center_line=True,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
        whis=tuple(box_whis),
        max_fliers_per_group=int(args.max_box_fliers_per_group),
        xlim_pct=box_xlim_pct,
    )
    _plot_violinplot(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "episode_gap_pct_violin", str(args.output_format)),
        df=df_ep,
        value_col="oracle_gap_pct",
        trace_types=list(trace_types),
        title="Episode-Level Performance Gap Distribution",
        x_label="100 * (oracle gap total / |oracle total reward|)",
        center_line=True,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
        xlim_pct=box_xlim_pct,
    )
    _plot_mean_ci_bars(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "step_regret_pct_bar_ci95", str(args.output_format)),
        data_df=step_gap_ci,
        title="",
        x_label="Performance Gap over Reference Policy [%]",
        center_line=False,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
        xlim_override=_zero_based_xlim_from_ci(np=np, data_df=step_gap_ci),
    )
    _plot_boxplot(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "step_regret_box", str(args.output_format)),
        df=df_st,
        value_col="regret",
        trace_types=list(trace_types),
        title="Per-Step Regret Distribution",
        x_label="Regret (reference rollout - victim rollout, per step)",
        center_line=True,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
        whis=tuple(box_whis),
        max_fliers_per_group=int(args.max_box_fliers_per_group),
        xlim_pct=box_xlim_pct,
    )
    _plot_violinplot(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "step_regret_violin", str(args.output_format)),
        df=df_st,
        value_col="regret",
        trace_types=list(trace_types),
        title="Per-Step Regret Distribution",
        x_label="Regret (reference rollout - victim rollout, per step)",
        center_line=True,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
        xlim_pct=box_xlim_pct,
    )
    _plot_boxplot(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "step_regret_pct_box", str(args.output_format)),
        df=df_st,
        value_col="regret_pct",
        trace_types=list(trace_types),
        title="Per-Step Regret Percentage Distribution",
        x_label="100 * (regret / |reference rollout reward|)",
        center_line=True,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
        whis=tuple(box_whis),
        max_fliers_per_group=int(args.max_box_fliers_per_group),
        xlim_pct=box_xlim_pct,
    )
    _plot_violinplot(
        sns=sns,
        plt=plt,
        np=np,
        out_path=_figure_path(out_dir, "step_regret_pct_violin", str(args.output_format)),
        df=df_st,
        value_col="regret_pct",
        trace_types=list(trace_types),
        title="Per-Step Regret Percentage Distribution",
        x_label="100 * (regret / |reference rollout reward|)",
        center_line=True,
        fontsize=int(args.fontsize),
        trace_type_labels=trace_type_labels,
        xlim_pct=box_xlim_pct,
    )

    print(f"wrote: {summary_path}")
    print(f"wrote: {_figure_path(out_dir, 'decision_time_rel_bar_ci95', str(args.output_format))}")
    print(f"wrote: {_figure_path(out_dir, 'episode_gap_pct_bar_ci95', str(args.output_format))}")
    print(f"wrote: {_figure_path(out_dir, 'episode_gap_total_box', str(args.output_format))}")
    print(f"wrote: {_figure_path(out_dir, 'episode_gap_total_violin', str(args.output_format))}")
    print(f"wrote: {_figure_path(out_dir, 'episode_gap_pct_box', str(args.output_format))}")
    print(f"wrote: {_figure_path(out_dir, 'episode_gap_pct_violin', str(args.output_format))}")
    print(f"wrote: {_figure_path(out_dir, 'step_regret_pct_bar_ci95', str(args.output_format))}")
    print(f"wrote: {_figure_path(out_dir, 'step_regret_box', str(args.output_format))}")
    print(f"wrote: {_figure_path(out_dir, 'step_regret_violin', str(args.output_format))}")
    print(f"wrote: {_figure_path(out_dir, 'step_regret_pct_box', str(args.output_format))}")
    print(f"wrote: {_figure_path(out_dir, 'step_regret_pct_violin', str(args.output_format))}")


if __name__ == "__main__":
    main()
