#!/usr/bin/env python3
# -*- coding: ascii -*-

from __future__ import annotations

import argparse
import hashlib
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
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

ROOT = Path("/data/global_carbon_sink/tianbao_age_mapping2020/Ecoregions/XGB")
DEFAULT_INPUT = ROOT / "all_xgb" / "evaluation"
DEFAULT_OUT = ROOT / "redults_plot" / "journal_final"
STEM = "01_XGB_CV_and_variable_importance"
METHODS = ("random", "kmeans")
FEATURE_TABLE = "final_model_importance.csv"
EVALUATION_VERSION = "full-training-pool-v1"
INK = "#000000"
GRID = "#E8EBEB"
# Sequential density palette: pale blue-green -> deep teal -> navy.
DENSITY_COLORS = ["#EAF7F2", "#CBECE1", "#9DD8C7", "#63BFAE",
                  "#2D8F8B", "#1D5F73", "#17324D"]
# Coordinated, muted blue/green palette for the lower panels.
BOX_FILL = "#DCE7F2"
BOX_EDGE = "#4E7294"
REGION_DOT = "#6E8DAA"
MEAN_COLOR = "#254963"
MEDIAN_COLOR = "#2E526F"
BAR_COLOR = "#5C9486"
BAR_TRACK = "#EDF2F0"
TICK_SIZE = 8.0
LABEL_SIZE = 8.5
NOTE_SIZE = 8.0
METRIC_SIZE = 7.8


def arguments():
    p = argparse.ArgumentParser(description="Plot regional OOF and final model summaries")
    p.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT,
                   help="Training run folder or its evaluation subfolder")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--top", type=int, default=10, help="Top features in both lower panels")
    p.add_argument("--bin-years", type=float, default=None,
                   help="Square density bin side, default from report metadata or 5 years")
    p.add_argument("--density-style", choices=["bins", "points"], default="bins",
                   help="Plot true binned counts or individual density-colored observations")
    p.add_argument("--age-axis", choices=["zero", "full"], default="zero",
                   help="Start both age axes at zero, or show the full range. Metrics always use all OOF rows.")
    p.add_argument("--gain-scale", choices=["sqrt", "linear"], default="sqrt",
                   help="Explicitly labeled square-root or linear gain axis")
    p.add_argument("--hide-region-points", action="store_true",
                   help="Show only boxplots, outliers and means in panel c")
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--check-only", action="store_true",
                   help="Validate saved results without writing figures or tables")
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
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False,
                     float_precision="round_trip")
    missing = set(required) - set(df.columns)
    if missing or df.empty:
        raise ValueError(f"{path.name}: empty table or missing fields {sorted(missing)}")
    if "REGION_ID" in df:
        df["REGION_ID"] = df["REGION_ID"].astype("string").str.strip()
        if df.REGION_ID.isna().any() or df.REGION_ID.eq("").any():
            raise ValueError(f"Missing region ID in {path.name}")
    return df


def positive_integer(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive integer") from None
    if isinstance(value, bool) or not np.isfinite(number) or number <= 0 or number % 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)


def read_metadata(folder):
    """Read current exports while accepting legacy numeric region counts."""
    report = folder / "report_metadata.json"
    if not report.is_file():
        print("[NOTE] No report_metadata.json; completion status cannot be verified.")
        return {}
    meta = json.loads(report.read_text(encoding="utf-8-sig"))
    if not isinstance(meta, dict):
        raise ValueError(f"Expected a JSON object in {report}")
    if "complete" in meta and meta["complete"] is not True:
        raise ValueError("Training/evaluation is not marked complete. Finish the run first.")
    if meta.get("folds") is not None:
        meta["folds"] = positive_integer(meta["folds"], "folds")
        if meta["folds"] < 2:
            raise ValueError("Cross-validation requires at least two folds")

    version = meta.get("evaluation_version")
    if version is not None and version != EVALUATION_VERSION:
        raise ValueError(f"Unsupported evaluation_version: {version}")
    if version == EVALUATION_VERSION:
        if meta.get("complete") is not True or meta.get("folds") != 10:
            raise ValueError("Current exports must be complete and use 10-fold CV")
        if meta.get("regions") is None:
            raise ValueError("Missing region inventory in report_metadata.json")
        required = [folder.parent / "run_config.json", folder / "final_model_settings.csv",
                    folder / "cv_metrics.csv"]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing current-run exports:\n" + "\n".join(missing))
        config = json.loads(required[0].read_text(encoding="utf-8-sig"))
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        if signature != meta.get("signature"):
            raise ValueError("report_metadata.json and run_config.json belong to different runs")
        # This exporter selects parameters and predictors once before evaluation.
        meta["cv_mode"] = "fixed"
    return meta


def read_predictions(folder, meta):
    """Align unique global OOF rows; regional BIOME pools can overlap."""
    frames = []
    for method in METHODS:
        path = folder / f"{method}_OOF_predictions.csv"
        required = ["SOURCE_ROW", "REGION_ID", "observed_AGE", "predicted_AGE"]
        if meta.get("evaluation_version") == EVALUATION_VERSION:
            required += ["MODEL_BIOME", "fold"]
        df = load_csv(path, required)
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
    reported = meta.get("regions")
    if isinstance(reported, list):
        if not reported or any(not isinstance(r, str) or not r.strip() for r in reported):
            raise ValueError("Invalid region IDs in report_metadata.json")
        names = [r.strip() for r in reported]
        if len(set(names)) != len(names) or set(names) != set(counts.index):
            raise ValueError("Region IDs disagree with report_metadata.json")
    elif reported is not None:
        if len(counts) != positive_integer(reported, "regions"):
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
        ax.spines[side].set_color("#535A5C")
        ax.spines[side].set_linewidth(0.55)
    ax.tick_params(which="major", length=2.5, width=0.55, pad=2.7,
                   direction="out", labelsize=TICK_SIZE, colors=INK)


def panel_title(fig, x, y, letter, title):
    fw, fh = fig.get_size_inches() * 72
    fig.text(x/fw, y/fh, letter, fontsize=11, weight="bold", color=INK,
             ha="left", va="baseline")
    fig.text((x+13)/fw, y/fh, title, fontsize=9.0, color=INK,
             ha="left", va="baseline")


def add_metrics(ax, metrics):
    # All four statistics are computed from the unmodified OOF predictions.
    label = "\n".join([
        f"R\u00b2 = {fmt(metrics['R2'], 2)}",
        f"RMSE = {fmt(metrics['RMSE'], 2)}",
        f"MAE = {fmt(metrics['MAE'], 2)}",
        f"Bias = {fmt(metrics['Bias'], 2)}",
    ])
    ax.text(0.035, 0.965, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=METRIC_SIZE, linespacing=1.18, color=INK, zorder=5,
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white",
                      edgecolor="none", alpha=0.90))


def density_histograms(x, preds, width):
    # Same zero-anchored square bins and same samples as the original plot.
    low = min(0.0, float(x.min()), *(float(y.min()) for y in preds))
    high = max(1.0, float(x.max()), *(float(y.max()) for y in preds))
    start = math.floor(low/width)
    end = math.floor(high/width)+1
    if end-start > 2500:
        raise ValueError("Too many density bins; increase --bin-years or check extreme ages.")
    edges = np.arange(start, end+1, dtype=float)*width
    matrices = []
    for y in preds:
        # Integer bin indices exactly match density_counts, including edge points.
        ix = np.floor(x/width).astype(np.int64)-start
        iy = np.floor(y/width).astype(np.int64)-start
        n = len(edges)-1
        h = np.bincount(ix*n+iy, minlength=n*n).reshape(n,n)
        if h.sum() != len(x):
            raise RuntimeError("Density binning lost observations")
        matrices.append(h)
    return edges, matrices


def draw_scatter(ax, x, y, hist, edges, width, cmap, norm, lim, ticks, density_style):
    style_axes(ax)
    ax.set(xticks=ticks, yticks=ticks, xlim=lim, ylim=lim, aspect="equal")
    # No grid behind the density layer. Matplotlib clips the display at the
    # chosen axis limits; no data are removed or changed in the metrics.
    if density_style == "bins":
        ax.pcolormesh(edges, edges, np.ma.masked_equal(hist.T, 0),
                      cmap=cmap, norm=norm, shading="flat", linewidth=0,
                      antialiased=False, rasterized=True, zorder=2)
    else:
        counts = density_counts(x, y, width)
        order = np.argsort(counts, kind="stable")
        size = float(np.clip(280/np.sqrt(len(x)), 0.7, 5.0))
        ax.scatter(x[order], y[order], c=counts[order], norm=norm, cmap=cmap,
                   s=size, marker="o", linewidths=0, rasterized=True, zorder=2)
    ax.plot(lim, lim, color="#454B50", lw=0.65, ls=(0, (4, 3)), zorder=3,
            path_effects=[withStroke(linewidth=1.4, foreground=(1, 1, 1, 0.82))])


def density_key(fig, box, cmap, norm, peak, width):
    ax = fig.add_axes(box)
    ticks = [10**i for i in range(math.floor(math.log10(max(peak, 1)))+1)]
    if peak <= 1:
        ticks = [1]
    elif peak < 10:
        ticks = [1, peak]
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=ax,
                      ticks=ticker.FixedLocator(ticks),
                      format=ticker.StrMethodFormatter("{x:.0f}"))
    cb.outline.set_visible(False)
    cb.minorticks_off()
    ax.tick_params(which="major", length=2.1, width=0.5, pad=2.0,
                   labelsize=7.1, colors=INK)
    ax.tick_params(which="minor", length=0)
    ax.set_ylabel("Plots per bin", fontsize=7.5, labelpad=3.0, color=INK)


def lower_axes(ax, names, show_names=True):
    style_axes(ax)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names if show_names else [""]*len(names),
                       fontsize=TICK_SIZE, color=INK)
    ax.set_ylim(len(names)-0.5, -0.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4.5)
    ax.grid(axis="x", color=GRID, linewidth=0.45)


def draw_figure(x, preds, metrics, gain, summary, meta, width, options):
    part = summary.head(options.top)
    names = part.feature.tolist()
    rows = len(part)
    n_models = int(part.n_models.iloc[0])
    edges, matrices = density_histograms(x, preds, width)
    # Use one shared normalization for the two visible density panels.
    # Zero-anchored bins never straddle zero, so restricting the normalization
    # to the displayed quadrant is exact and does not change any bin counts.
    if options.age_axis == "zero":
        visible = np.flatnonzero(edges[:-1] >= 0.0)
        peak = max((int(h[np.ix_(visible, visible)].max())
                    for h in matrices), default=0) if len(visible) else 0
        high = max(float(edges[-1]), width)
        lim = (0.0, high * 1.008)
    else:
        peak = max(int(h.max()) for h in matrices)
        pad = 0.008*(edges[-1]-edges[0])
        lim = (edges[0]-pad, edges[-1]+pad)
    norm = colors.LogNorm(vmin=1, vmax=max(peak, 2), clip=True)
    cmap = colors.LinearSegmentedColormap.from_list(
        "journal_density_warm", DENSITY_COLORS, N=256)
    ticks = ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(*lim)
    ticks = ticks[(ticks >= lim[0]) & (ticks <= lim[1])]
    if options.age_axis == "zero" and not np.any(np.isclose(ticks, 0.0)):
        ticks = np.r_[0.0, ticks]

    # 180 mm nominal two-column width; geometry in physical points.
    fw = 510.236
    left, right, side = 42.0, 266.0, 191.0
    base = 41.0
    row_h = 16.0 if rows <= 14 else 14.0
    lower_height = max(rows, 1)*row_h
    lower_top = base+lower_height
    upper_base = lower_top+69.0
    upper_top = upper_base+side
    fh = upper_top+23.0
    fig = plt.figure(figsize=(fw/72, fh/72), facecolor="white")

    def box(x0,y0,w,h):
        return [x0/fw, y0/fh, w/fw, h/fh]

    def note(x0,y0,text,align="left",fontsize=NOTE_SIZE):
        return fig.text(x0/fw,y0/fh,text,fontsize=fontsize,ha=align,va="center",color=INK)

    folds = int(meta.get("folds") or 0)
    cv_label = f"{folds}-fold CV" if folds else "CV"
    titles = ["Random "+cv_label, "Spatial K-means "+cv_label]
    for i,x0 in enumerate([left,right]):
        panel_title(fig,x0,upper_top+8,"ab"[i],titles[i])
        ax = fig.add_axes(box(x0,upper_base,side,side))
        draw_scatter(ax,x,preds[i],matrices[i],edges,width,cmap,norm,lim,ticks,
                     options.density_style)
        add_metrics(ax,metrics[i])
    # Shared axis labels reduce repetition while retaining units.
    fig.text(11.0/fw,(upper_base+side/2)/fh,"Predicted forest age (years)",
             rotation=90,ha="center",va="center",fontsize=LABEL_SIZE,color=INK)
    note((left+right+side)/2,upper_base-23.0,"Observed forest age (years)",
         align="center",fontsize=LABEL_SIZE)
    density_key(fig,box(right+side+10.0,upper_base,6.0,side),cmap,norm,peak,width)

    # Identical row coordinates; keep the predictor labels on BOTH panels.
    panel_title(fig,left,lower_top+23,"c","Variable importance")
    panel_title(fig,right,lower_top+23,"d","RFECV selection")
    gain_w, freq_w = 132.0, 145.0
    gain_col, freq_col = 211.0, 445.0
    ax_g=fig.add_axes(box(left,base,gain_w,lower_height))
    ax_s=fig.add_axes(box(right,base,freq_w,lower_height))
    lower_axes(ax_g,names,True)
    lower_axes(ax_s,names,True)

    # Legend: box = IQR, central line = median, diamond = mean.
    # The whiskers extend to the most extreme observations within 1.5 IQR.
    legend_y=lower_top+8.5
    legend_x=left+1.5
    fig.add_artist(Rectangle((legend_x/fw, (legend_y-2.6)/fh),
                            9.5/fw, 5.2/fh, transform=fig.transFigure,
                            facecolor=BOX_FILL, edgecolor=BOX_EDGE, lw=0.65))
    fig.add_artist(Line2D([(legend_x+4.75)/fw]*2,
                          [(legend_y-2.6)/fh,(legend_y+2.6)/fh],
                          transform=fig.transFigure,color=MEDIAN_COLOR,lw=0.9))
    note(legend_x+13,legend_y,"IQR",fontsize=7.1)
    pos=left+43
    fig.add_artist(Line2D([pos/fw],[legend_y/fh],transform=fig.transFigure,
                         linestyle="none",marker="D",markerfacecolor=MEAN_COLOR,
                         markeredgecolor="white",markeredgewidth=0.45,markersize=4.5))
    note(pos+6.0,legend_y,"Mean",fontsize=7.1)
    pos=left+86
    fig.add_artist(Line2D([pos/fw],[legend_y/fh],transform=fig.transFigure,
                         linestyle="none",marker="o",markerfacecolor=REGION_DOT,
                         markeredgecolor="none",alpha=0.60,markersize=3.4))
    note(pos+5.0,legend_y,"Outliers" if options.hide_region_points else "Region",fontsize=7.1)
    note(gain_col,legend_y,"Mean \u00b1 SD (%)",align="center",fontsize=7.2)
    note(freq_col,legend_y,"Selected",align="center",fontsize=7.2)

    # Square-root scale is optional, explicitly labeled; values stay in percent.
    if options.gain_scale == "sqrt":
        def forward(v):
            v = np.asarray(v)
            return np.sign(v)*np.sqrt(np.abs(v))
        def inverse(v):
            v = np.asarray(v)
            return np.sign(v)*np.square(v)
        ax_g.set_xscale("function", functions=(forward,inverse))
        ax_g.set_xticks([0,5,20,50,100])
        ax_g.set_xlim(0,104.0)
        ax_g.set_xlabel("Relative gain (%)", labelpad=3.0)
    else:
        ax_g.set_xticks([0,25,50,75,100])
        ax_g.set_xlim(0,104.0)
        ax_g.set_xlabel("Relative gain (%)",labelpad=3.0)
    ax_g.xaxis.set_minor_locator(ticker.NullLocator())
    ax_s.set_xticks([0,25,50,75,100])
    ax_s.set_xlim(0,101.5)
    ax_s.set_xlabel("Selection frequency (%)",labelpad=3.0)

    # Draw all regional values before boxes, preserving genuine zeros.
    # No feature weights, predictions, or model selection statistics change.
    rng=np.random.default_rng(42)
    vals_by_feature=[gain[name].to_numpy(dtype=float) for name in names]
    if not options.hide_region_points:
        for i,vals in enumerate(vals_by_feature):
            jitter=rng.uniform(-0.31,0.31,len(vals)) if len(vals)>1 else np.zeros(1)
            ax_g.scatter(vals,i+jitter,s=4.5,c=REGION_DOT,alpha=0.25,
                         linewidths=0,zorder=2,clip_on=False,rasterized=True)

    # Compute quantiles and Tukey whiskers in the ORIGINAL percentage units.
    # The optional square-root transform only changes the display geometry.
    ax_g.boxplot(vals_by_feature,positions=np.arange(rows),vert=False,
                 widths=0.43,whis=1.5,patch_artist=True,manage_ticks=False,
                 showfliers=options.hide_region_points,showmeans=False,
                 boxprops=dict(facecolor=BOX_FILL,edgecolor=BOX_EDGE,linewidth=0.8),
                 whiskerprops=dict(color=BOX_EDGE,linewidth=0.7),
                 capprops=dict(color=BOX_EDGE,linewidth=0.7),
                 medianprops=dict(color=MEDIAN_COLOR,linewidth=1.05),
                 flierprops=dict(marker="o",markersize=2.2,markerfacecolor=REGION_DOT,
                                 markeredgecolor="none",alpha=0.5),zorder=3)

    for i,row in enumerate(part.itertuples(index=False)):
        ax_g.scatter([row.mean_gain_pct],[i],s=22,marker="D",c=MEAN_COLOR,
                     edgecolor="white",linewidths=0.55,zorder=5,clip_on=False)
        cy=lower_top-(i+0.5)*lower_height/rows
        note(gain_col,cy,f"{fmt(row.mean_gain_pct,2)} \u00b1 {fmt(row.sd_gain_pct,2)}",
             align="center",fontsize=7.2)
        # A light 100% reference track and slim, unified green bars.
        ax_s.barh(i,100,height=0.43,color=BAR_TRACK,zorder=1.6)
        ax_s.barh(i,row.selection_pct,height=0.43,color=BAR_COLOR,zorder=2)
        note(freq_col,cy,f"{int(row.n_selected)}/{n_models}",align="center",fontsize=7.4)
    # Keep both y axes and force exact row alignment after boxplot drawing.
    lower_axes(ax_g,names,True)
    lower_axes(ax_s,names,True)
    return fig


def run(args):
    folder = args.input_dir.expanduser()
    if (folder / "evaluation").is_dir():
        folder = folder / "evaluation"
    meta = read_metadata(folder)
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
    if args.check_only:
        print("[CHECK] Input tables and pooled metrics passed. No files were written.")
        return
    below_zero = {method: int(np.count_nonzero((x < 0) | (y < 0)))
                  for method, y in zip(METHODS, predictions)}
    if args.age_axis == "zero":
        for method, count in below_zero.items():
            print(f"[DISPLAY] {method}: {count}/{len(x)} rows below zero "
                  f"({100*count/len(x):.3f}%) outside axes; metrics unchanged.", flush=True)
    output = args.out.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    stem = output / STEM
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": NOTE_SIZE, "font.weight": "normal",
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
                            **params)
                print(f"[SAVED] {path}", flush=True)
        finally:
            plt.close(fig)
    df = pd.DataFrame([dict(method=method, cv_mode=mode, folds=meta.get("folds"),
                            n_regions=len(regions), **result)
                       for method, result in zip(METHODS, metrics)])
    df.to_csv(output / "02_OOF_metrics.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output / "03_variable_importance_all.csv", index=False, encoding="utf-8-sig")
    # Record visual encoding choices independently of the unchanged statistics.
    (output / "04_figure_metadata.json").write_text(json.dumps({
        "density_style": args.density_style,
        "density_palette": DENSITY_COLORS,
        "age_axis": args.age_axis,
        "below_zero_rows": below_zero,
        "hidden_rows": below_zero if args.age_axis == "zero" else {m: 0 for m in METHODS},
        "metrics_use_all_oof_rows": True,
        "density_normalization": "Shared log count scale for visible bins",
        "bin_width_years": width,
        "gain_axis_scale": args.gain_scale,
        "gain_summary": "Equal-weight final regional models, mean and sample SD",
        "gain_boxplot": "Median, Q1-Q3, Tukey whiskers (1.5 IQR); mean shown as diamond; quantiles in original percentage units",
        "all_regional_points": not args.hide_region_points,
        "selection_summary": "Number of final regional models selecting each predictor",
        "cv_mode": mode, "folds": meta.get("folds"),
        "n_plots": len(x), "n_regions": len(regions),
        "figure_width_mm": 180, "dpi": args.dpi
    }, indent=2), encoding="utf-8")
    print("[DONE] All predictors are included in 03_variable_importance_all.csv")


if __name__ == "__main__":
    run(arguments())

