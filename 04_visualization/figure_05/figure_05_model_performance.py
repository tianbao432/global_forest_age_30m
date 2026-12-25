#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Four-panel XGBoost figure from regional training exports. No training.

Dependencies: numpy, pandas, matplotlib, pillow.
Examples:
    python plot_xgb_regions_v2.py
    python plot_xgb_regions_v2.py --input-dir /path/to/run/evaluation --top 12

Panels a and b use all paired out-of-fold predictions. Each plot has equal
weight. The color of a point gives the number of plots in its square age bin.
Panels c and d use the same top predictors from the final regional models.
Each model has equal weight. Gain shares include zero for unselected features.
SD is the sample SD across models, not a confidence interval or a fold SD.
A model with no split gain has no defined shares and contributes only to
selection frequency. A missing row is never silently treated as a zero.

Fixed-mode CV selects settings using the regional training pool before CV.
It measures internal performance and is not an independent validation set.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

ROOT = Path("/data/global_carbon_sink/tianbao_age_mapping2020/Ecoregions/XGB")
DEFAULT_INPUT = ROOT / "all_xgb" / "evaluation"
DEFAULT_OUT = ROOT / "redults_plot"
STEM = "01_XGB_CV_and_variable_importance"
METHODS = ("random", "kmeans")
FEATURE_TABLE = "final_model_importance.csv"
INK = "#000000"
GRID = "#E1E7E9"
TEAL = "#00796E"
OCHRE = "#C0703D"
TICK_SIZE = 13.6
LABEL_SIZE = 15.5
NOTE_SIZE = 13.5
METRIC_SIZE = 14.8


def arguments():
    p = argparse.ArgumentParser(description="Plot regional OOF and final model summaries")
    p.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT,
                   help="Training run folder or its evaluation subfolder")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--top", type=int, default=10, help="Top features in both lower panels")
    p.add_argument("--bin-years", type=float, default=None,
                   help="Square density bin side, default from report metadata or 5 years")
    p.add_argument("--dpi", type=int, default=450)
    a = p.parse_args()
    if a.top < 1 or not 80 <= a.dpi <= 900:
        p.error("Use --top >= 1 and --dpi between 80 and 900")
    if a.bin_years is not None and not (np.isfinite(a.bin_years) and a.bin_years > 0):
        p.error("--bin-years must be positive and finite")
    return a


def load_csv(path, required):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing export: {path}. Use --input-dir to point to a complete "
            "training run or evaluation folder, not a mapping-only export."
        )
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    missing = set(required) - set(df.columns)
    if missing or df.empty:
        raise ValueError(f"{path.name}: empty table or missing fields {sorted(missing)}")
    if "REGION_ID" in df:
        df["REGION_ID"] = df["REGION_ID"].astype("string").str.strip()
        if df.REGION_ID.isna().any() or df.REGION_ID.eq("").any():
            raise ValueError(f"Missing region ID in {path.name}")
    return df


def read_predictions(folder, meta):
    """Align the same observations by SOURCE_ROW, never by file order."""
    frames = []
    for method in METHODS:
        path = folder / f"{method}_OOF_predictions.csv"
        df = load_csv(path, ["SOURCE_ROW", "REGION_ID", "observed_AGE", "predicted_AGE"])
        ids = pd.to_numeric(df.SOURCE_ROW, errors="raise")
        if (ids.isna().any() or ids.duplicated().any() or
                (ids <= 0).any() or (ids % 1 != 0).any()):
            raise ValueError(f"{path.name}: SOURCE_ROW must be unique positive integers")
        for key in ("observed_AGE", "predicted_AGE"):
            df[key] = pd.to_numeric(df[key], errors="raise").astype(float)
            if not np.isfinite(df[key]).all():
                raise ValueError(f"{path.name}: invalid {key}")
        if "fold" in df:
            f = pd.to_numeric(df.fold, errors="raise")
            if (f.isna().any() or (f % 1 != 0).any() or (f < 1).any() or
                    (meta.get("folds") and f.max() > int(meta["folds"]))):
                raise ValueError(f"{path.name}: invalid fold number")
        df.index = ids.astype("int64")
        frames.append(df.sort_index())

    a, b = frames
    if not a.index.equals(b.index):
        raise ValueError("The two CV files have different plot IDs")
    if not a.REGION_ID.equals(b.REGION_ID):
        raise ValueError("Region assignment differs for the same plot")
    if not np.allclose(a.observed_AGE, b.observed_AGE, rtol=0, atol=1e-8):
        raise ValueError("Observed ages differ for the same plot")
    if "MODEL_BIOME" in a and "MODEL_BIOME" in b:
        if not np.array_equal(a.MODEL_BIOME.to_numpy(), b.MODEL_BIOME.to_numpy()):
            raise ValueError("Biome assignment differs for the same plot")

    counts = a.REGION_ID.value_counts()
    if meta.get("regions") is not None and len(counts) != int(meta["regions"]):
        raise ValueError("Region count disagrees with report_metadata.json")
    settings = folder / "final_model_settings.csv"
    if settings.is_file():
        model_info = load_csv(settings, ["REGION_ID", "N_ASSIGNED"])
        if model_info.REGION_ID.duplicated().any():
            raise ValueError("Duplicate final model settings")
        if model_info.set_index("REGION_ID").N_ASSIGNED.to_dict() != counts.to_dict():
            raise ValueError("Plot counts disagree with final_model_settings.csv")
    if len(counts) != 155:
        print(f"[NOTE] This run covers {len(counts)} regions. Expected 155 for a full run.")
    return (a.observed_AGE.to_numpy(float),
            [df.predicted_AGE.to_numpy(float) for df in frames], set(counts.index))


def importance_summary(folder, regions):
    """One row per feature and model. Keep actual zeros, reject missing rows."""
    table = load_csv(folder / FEATURE_TABLE,
                     ["REGION_ID", "feature", "selected", "total_gain", "relative_gain_pct"])
    table["feature"] = table.feature.astype("string").str.strip()
    if table.feature.isna().any() or table.feature.eq("").any():
        raise ValueError("Blank predictor name")
    if set(table.REGION_ID) != regions:
        raise ValueError("Importance models and OOF regions differ")
    if table.duplicated(["REGION_ID", "feature"]).any():
        raise ValueError("More than one row for a model and predictor")
    if len(table) != len(regions) * table.feature.nunique():
        raise ValueError("Incomplete importance table. Use all exported rows, including zeros.")

    flags = table.selected.astype("string").str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False})
    if flags.isna().any():
        raise ValueError("Cannot parse the selected column")
    table["selected"] = flags.astype(bool)
    table["total_gain"] = pd.to_numeric(table.total_gain, errors="raise").astype(float)
    if not np.isfinite(table.total_gain).all() or (table.total_gain < 0).any():
        raise ValueError("Invalid total_gain")
    if ((~table.selected) & (table.total_gain > 0)).any():
        raise ValueError("An unselected predictor has positive gain")

    totals = table.groupby("REGION_ID").total_gain.transform("sum")
    ok = totals > 0
    if not ok.any():
        raise ValueError("No final model has positive split gain")
    shares = pd.to_numeric(table.relative_gain_pct, errors="raise").astype(float)
    expected = table.loc[ok, "total_gain"] * 100.0 / totals[ok]
    if not np.allclose(shares[ok], expected, rtol=1e-6, atol=1e-5):
        raise ValueError("relative_gain_pct does not match normalized total_gain")
    table["gain_pct"] = shares.where(ok)
    gain = table.pivot(index="REGION_ID", columns="feature", values="gain_pct")
    selected = table.pivot(index="REGION_ID", columns="feature", values="selected")
    gain = gain.dropna(how="all")
    if gain.isna().any().any():
        raise ValueError("Missing gain within a positive-gain model")
    if len(gain) != len(regions):
        excluded = sorted(regions - set(gain.index))
        print(f"[NOTE] No split gain, excluded from mean and SD only: {excluded}")

    summary = pd.DataFrame({
        "mean_gain_pct": gain.mean(axis=0),
        "sd_gain_pct": gain.std(axis=0, ddof=1),
        "median_gain_pct": gain.median(axis=0),
        "n_gain_models": len(gain),
        "n_selected": selected.sum(axis=0).astype(int),
        "n_models": len(selected),
        "selection_pct": selected.mean(axis=0) * 100.0,
    }).reset_index()
    summary = summary.sort_values(
        ["mean_gain_pct", "selection_pct", "feature"], ascending=[False, False, True]
    ).reset_index(drop=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    return gain, summary


def score(x, y):
    """Use exactly the pooled observation-level definition in the trainer."""
    error = y - x
    sst = np.sum((x - x.mean()) ** 2)
    return dict(N=len(x), R2=1 - np.sum(error ** 2) / sst if sst > 0 else np.nan,
                RMSE=np.sqrt(np.mean(error ** 2)), MAE=np.mean(np.abs(error)),
                Bias=error.mean(),
                r=np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan)


def check_metrics(folder, metrics):
    """Compare the plotted estimates to the trainer's overall scores, if present."""
    path = folder / "cv_metrics.csv"
    if not path.is_file():
        return
    names = ["N", "R2", "RMSE", "MAE", "Bias", "r"]
    table = load_csv(path, ["method", "scope", *names])
    overall = table.loc[table.scope.eq("overall")]
    for method, calculated in zip(METHODS, metrics):
        row = overall.loc[overall.method.eq(method), names]
        if len(row) != 1:
            raise ValueError(f"Missing or duplicate overall row for {method} in {path}")
        values = row.iloc[0].to_numpy(dtype=float)
        if not np.allclose(values, [calculated[k] for k in names],
                           rtol=1e-6, atol=1e-7, equal_nan=True):
            raise ValueError(f"OOF scores disagree with {path} for {method}. Check the run.")
    print("[CHECK] Pooled metrics match cv_metrics.csv")


def density_counts(x, y, width):
    """Count every observation in zero-anchored square bins, as in training."""
    cells = np.floor(np.column_stack((x, y)) / width).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return counts[np.ravel(inverse)]



def fmt(value, digits=1):
    return f"{value:.{digits}f}".replace("-", "\u2212") if np.isfinite(value) else "\u2014"


def style_axes(ax):
    ax.set_axisbelow(True)
    ax.minorticks_off()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#637C89")
        ax.spines[side].set_linewidth(0.85)
    ax.tick_params(which="major", length=3.0, width=0.8, pad=4.0, direction="out",
                   labelsize=TICK_SIZE, colors=INK)


def panel_title(fig, x, y, letter, title):
    fw, fh = fig.get_size_inches() * 72
    fig.text(x/fw, y/fh, letter, fontsize=21, weight="bold", color=INK,
             ha="left", va="baseline")
    fig.text((x+24)/fw, y/fh, title, fontsize=18, weight="normal", color=INK,
             ha="left", va="baseline")


def add_metrics(ax, metrics):
    """Display full-sample OOF scores, rounded only for the figure."""
    text = "\n".join([
        f"R\u00b2 = {fmt(metrics['R2'], 2)}",
        f"RMSE = {fmt(metrics['RMSE'], 2)}",
        f"MAE = {fmt(metrics['MAE'], 2)}",
        f"Bias = {fmt(metrics['Bias'], 2)}",
    ])
    ax.text(0.038, 0.965, text, transform=ax.transAxes, ha="left", va="top",
            fontsize=METRIC_SIZE, fontweight="normal", color=INK,
            linespacing=1.27, zorder=5,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", alpha=0.93,
                      edgecolor="#CCD7DB", linewidth=0.7))


def draw_scatter(ax, x, y, counts, cmap, norm, lim, ticks):
    style_axes(ax)
    ax.set(xticks=ticks, yticks=ticks, xlim=lim, ylim=lim, aspect="equal")
    ax.grid(color=GRID, lw=0.62)
    ax.set_xlabel("Observed forest age (years)", labelpad=6)
    ax.set_ylabel("Predicted forest age (years)", labelpad=6)
    order = np.argsort(counts, kind="stable")
    size = float(np.clip(1500 / np.sqrt(len(x)), 3.6, 19.0))
    ax.scatter(x[order], y[order], c=counts[order], norm=norm, cmap=cmap,
               s=size, marker="o", linewidths=0, rasterized=True, zorder=2)
    ax.plot(lim, lim, color="#39576A", lw=1.15, ls=(0, (5, 4)), zorder=3,
            path_effects=[withStroke(linewidth=2.2, foreground=(1, 1, 1, 0.75))])


def density_key(fig, box, cmap, norm, peak):
    ax = fig.add_axes(box)
    if peak == 1:
        ax.set_facecolor(cmap(0.0))
        ax.set(xticks=[], yticks=[0.5], yticklabels=["1"])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
    else:
        powers = [10**i for i in range(math.floor(math.log10(peak)) + 1)]
        if peak < 10:
            powers = sorted(set([1, peak]))
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=ax,
                          ticks=ticker.FixedLocator(powers),
                          format=ticker.StrMethodFormatter("{x:.0f}"))
        cb.outline.set_visible(False)
        cb.minorticks_off()
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.tick_params(which="minor", length=0, width=0, left=False, right=False)
    ax.tick_params(which="major", length=3, width=0.75, pad=3,
                   labelsize=TICK_SIZE, colors=INK)
    ax.set_ylabel("count", labelpad=6, fontsize=LABEL_SIZE, color=INK)


def lower_axes(ax, names):
    style_axes(ax)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=14.0, color=INK, fontweight="normal")
    ax.set_ylim(len(names)-0.5, -0.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.65)


def draw_figure(x, preds, metrics, gain, summary, meta, width, options):
    part = summary.head(options.top)
    names = part.feature.tolist()
    rows = len(part)
    n_models = int(part.n_models.iloc[0])
    counts = [density_counts(x, y, width) for y in preds]
    peak = max(int(z.max()) for z in counts)
    norm = colors.LogNorm(vmin=1, vmax=max(peak, 2))
    cmap = colors.LinearSegmentedColormap.from_list(
        "plot_density", ["#C9E6E7", "#76C7BD", "#269F9C", "#1C779B",
                         "#2B5082", "#142D56", "#0A1C37"], N=512)

    # Common limits cover the entire observed and predicted range, including
    # negative predictions and forest ages above 300 years if present.
    low = min(0.0, x.min(), *(y.min() for y in preds))
    high = max(1.0, x.max(), *(y.max() for y in preds))
    pad = 0.016 * max(high - low, 1)
    lim = (low - pad, high + pad * 1.65)
    ticks = ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
    ticks = ticks[(ticks >= lim[0]) & (ticks <= lim[1])]

    # All geometry is in points, independent of the export resolution.
    left, side, gutter = 80.0, 347.0, 94.0
    right = left + side + gutter
    base = 55.0
    lower_height = max(4, rows) * (25.5 if rows <= 12 else 22.0)
    lower_top = base + lower_height
    upper_base = lower_top + 114.0
    upper_top = upper_base + side
    fw, fh = right + side + 101.0, upper_top + 38.0
    fig = plt.figure(figsize=(fw/72, fh/72), facecolor="white")

    def box(x0, y0, w, h):
        return [x0/fw, y0/fh, w/fw, h/fh]

    def note(x0, y0, text, align="left"):
        return fig.text(x0/fw, y0/fh, text, fontsize=NOTE_SIZE,
                        ha=align, va="center", color=INK, fontweight="normal")

    folds = int(meta.get("folds") or 0)
    cv_label = f"{folds}-fold CV" if folds else "CV"
    titles = ["Random " + cv_label, "Spatial K-means " + cv_label]
    for i, x0 in enumerate([left, right]):
        panel_title(fig, x0, upper_top + 12, "ab"[i], titles[i])
        ax = fig.add_axes(box(x0, upper_base, side, side))
        draw_scatter(ax, x, preds[i], counts[i], cmap, norm, lim, ticks)
        add_metrics(ax, metrics[i])
    density_key(fig, box(right+side+13, upper_base, 9.0, side),
                cmap, norm, peak)

    # Rows are in exactly the same order in c and d. Only the vertical
    # placement of regional dots is jittered. Horizontal values are exact.
    panel_title(fig, left, lower_top+36, "c", "Variable importance")
    panel_title(fig, right, lower_top+36, "d", "RFECV selection")
    gain_w = side-115.0
    freq_w = side-84.0
    gain_col = left + side - 49
    freq_col = right + side - 31
    ax_g = fig.add_axes(box(left, base, gain_w, lower_height))
    ax_s = fig.add_axes(box(right, base, freq_w, lower_height))
    lower_axes(ax_g, names)
    lower_axes(ax_s, names)

    small_dot = "#8CBCC6"
    for offset, color, size, label in [(4, small_dot, 7, "Region"), (86, TEAL, 10, "Mean")]:
        fig.add_artist(Line2D([(left+offset)/fw], [(lower_top+13)/fh],
                              transform=fig.transFigure, linestyle="none",
                              marker="o", color=color, markersize=size))
        note(left+offset+10, lower_top+13, label)
    note(gain_col, lower_top+13, "Mean \u00b1 SD (%)", align="center")
    note(right, lower_top+13, f"Models: {n_models}")
    note(freq_col, lower_top+13, "Selected", align="center")

    maximum = max(float(gain[names].max().max()), 1.0)
    step_ticks = ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(0, maximum)
    bound = min(100.0, step_ticks[-1])
    ax_g.set_xticks(step_ticks[step_ticks <= bound])
    ax_g.set_xlim(-0.02 * bound, 1.023 * bound)
    ax_g.set_xlabel("Relative gain (%)", labelpad=6)
    rng = np.random.default_rng(42)
    ax_s.set_xticks([0, 25, 50, 75, 100])
    ax_s.set_xlim(0, 100)
    ax_s.set_xlabel("Selection frequency (%)", labelpad=6)

    for i, row in enumerate(part.itertuples(index=False)):
        vals = gain[row.feature].to_numpy(dtype=float)
        jitter = rng.uniform(-0.245, 0.245, len(vals)) if len(vals) > 1 else np.zeros(1)
        ax_g.scatter(vals, i+jitter, s=12.0, c=small_dot, alpha=0.48,
                     linewidths=0, zorder=2)
        ax_g.scatter([row.mean_gain_pct], [i], s=85, c=TEAL,
                     edgecolor="white", linewidths=1.05, zorder=3)
        cy = lower_top - (i+0.5)*lower_height/rows
        note(gain_col, cy, f"{fmt(row.mean_gain_pct)} \u00b1 {fmt(row.sd_gain_pct)}",
             align="center")
        ax_s.barh(i, 100, height=0.53, color="#F1F4F5", zorder=1.6)
        ax_s.barh(i, row.selection_pct, height=0.53, color=OCHRE, zorder=2)
        note(freq_col, cy, f"{int(row.n_selected)}/{n_models}", align="center")
    return fig


def run(args):
    folder = args.input_dir.expanduser()
    if (folder / "evaluation").is_dir():
        folder = folder / "evaluation"
    report = folder / "report_metadata.json"
    meta = json.loads(report.read_text(encoding="utf-8-sig")) if report.is_file() else {}
    width = float(args.bin_years if args.bin_years is not None
                  else meta.get("bin_width_years", 5.0))
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Invalid bin width")
    print(f"[INPUT] {folder}", flush=True)
    x, predictions, regions = read_predictions(folder, meta)
    gain, summary = importance_summary(folder, regions)
    metrics = [score(x, y) for y in predictions]
    check_metrics(folder, metrics)
    mode = meta.get("cv_mode", "unknown")
    print(f"[DATA] {len(x)} paired plots, {len(regions)} regional models, CV mode: {mode}")
    if mode == "fixed":
        print("[NOTE] Fixed hyperparameters and feature selection: internal CV estimates.")
    output = args.out.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    stem = output / STEM
    style = {
        "font.family": "DejaVu Sans", "font.size": NOTE_SIZE, "font.weight": "normal",
        "text.color": INK, "axes.labelsize": LABEL_SIZE, "axes.labelcolor": INK,
        "axes.labelweight": "normal", "axes.titleweight": "normal",
        "xtick.color": INK, "ytick.color": INK, "axes.facecolor": "white",
        "figure.autolayout": False, "figure.constrained_layout.use": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    with plt.rc_context(style):
        fig = draw_figure(x, predictions, metrics, gain, summary, meta, width, args)
        try:
            for ext in (".png", ".pdf", ".tif"):
                path = stem.with_suffix(ext)
                params = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == ".tif" else {}
                fig.savefig(path, facecolor="white", dpi=args.dpi,
                            bbox_inches="tight", pad_inches=0.14, **params)
                print(f"[SAVED] {path}", flush=True)
        finally:
            plt.close(fig)
    df = pd.DataFrame([dict(method=method, cv_mode=mode, folds=meta.get("folds"),
                            n_regions=len(regions), **result)
                       for method, result in zip(METHODS, metrics)])
    df.to_csv(output / "02_OOF_metrics.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output / "03_variable_importance_all.csv", index=False, encoding="utf-8-sig")
    print("[DONE] All predictors are included in 03_variable_importance_all.csv")


if __name__ == "__main__":
    run(arguments())

