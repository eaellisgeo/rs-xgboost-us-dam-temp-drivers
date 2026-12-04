"""Fig7 (C): six-panel SHAP dependence figure for the dam-temperature TD-default runs.

Each panel is a SHAP dependence scatter (feature value vs SHAP value) with a LOESS
mean line, a +-1 sigma ribbon, and marginal histograms. Panels are ordered by
mean |SHAP| (SHAP-native ordering), consistent with the bar+violin figure.

"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import binned_statistic
from statsmodels.nonparametric.smoothers_lowess import lowess

from fig7_shap_common import feature_order, nice_label, panel_title, read_shap_long


def combine_doy_shap(shap_long, year_days=365.25):
    """Replace sine/cosine DOY rows with one row-aligned grouped attribution.

    Both encoded predictors remain in the fitted model. This transformation is
    only for the dependence figure: their SHAP values are added observation by
    observation and the cyclic feature values are converted back to raw day of
    year for an interpretable x-axis.
    """
    components = {}
    for feature in ("DOY_Sin", "DOY_Cos"):
        components[feature] = (
            shap_long.loc[shap_long["Feature"] == feature, ["Feature_value", "SHAP_value"]]
            .reset_index(drop=True)
        )

    n_sin, n_cos = map(len, components.values())
    if n_sin == 0 or n_sin != n_cos:
        raise ValueError(
            "Cannot combine DOY SHAP values: DOY_Sin and DOY_Cos must both be "
            f"present with equal row counts (found {n_sin} and {n_cos})."
        )

    sin_value = components["DOY_Sin"]["Feature_value"].to_numpy(dtype=float)
    cos_value = components["DOY_Cos"]["Feature_value"].to_numpy(dtype=float)
    if not np.allclose(sin_value**2 + cos_value**2, 1.0, atol=1e-5, equal_nan=False):
        raise ValueError("DOY_Sin and DOY_Cos feature values are not a valid cyclic pair.")

    angle = np.mod(np.arctan2(sin_value, cos_value), 2 * np.pi)
    day_of_year = angle * year_days / (2 * np.pi)
    combined = pd.DataFrame(
        {
            "Feature": "DOY_Combined",
            "Feature_value": day_of_year,
            "SHAP_value": (
                components["DOY_Sin"]["SHAP_value"].to_numpy(dtype=float)
                + components["DOY_Cos"]["SHAP_value"].to_numpy(dtype=float)
            ),
        }
    )
    keep = ~shap_long["Feature"].isin(("DOY_Sin", "DOY_Cos"))
    return pd.concat([shap_long.loc[keep].copy(), combined], ignore_index=True)


def pdp_loess_panel(
    ax,
    x,
    y,
    feat,
    xq_low=2.5,
    xq_high=97.5,
    q_low=2.5,
    q_high=97.5,
    stats_q_low=0,
    stats_q_high=100,
    loess_frac=0.15,
    ribbon_k=1.0,
    log_x=False,
    line_color="darkorange",
    point_color=None,
    hist_color="#44669e",
    point_size=10,
    point_alpha=0.25,
    ribbon_alpha=0.25,
    hist_alpha=0.6,
):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask_finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask_finite], y[mask_finite]
    if len(x) < 5:
        return ""

    # Decide the x-axis scale. log_x requests log spacing for a heavily-skewed feature;
    # if it has negative values (e.g. up/downstream width difference) fall back to symlog
    # (linear near zero, log in both tails). Otherwise plain log (dropping the
    # non-positive rows a log axis cannot show).
    scale = ""  # "" = linear (no tag); set to "log"/"symlog" below
    linthresh = None
    if log_x:
        if (x < 0).any():
            scale = "symlog"
            nz = np.abs(x[x != 0])
            linthresh = float(np.percentile(nz, 25)) if nz.size else 1.0
        else:
            scale = "log"
            keep = x > 0
            x, y = x[keep], y[keep]
            if len(x) < 5:
                return ""

    # x is clipped to a (symmetric, configurable) central window so a long tail on
    # either side does not squeeze the bulk of the data into a corner. y/SHAP keeps the
    # wider q_low/q_high window. For heavily right-skewed features (e.g. drainage area)
    # log_x spreads the bulk out across a log x-axis.
    x_lo, x_hi = np.percentile(x, [xq_low, xq_high])
    y_lo, y_hi = np.percentile(y, [q_low, q_high])
    mask_plot = (x >= x_lo) & (x <= x_hi) & (y >= y_lo) & (y <= y_hi)

    xs_lo, xs_hi = np.percentile(x, [stats_q_low, stats_q_high])
    ys_lo, ys_hi = np.percentile(y, [stats_q_low, stats_q_high])
    mask_stats = (x >= xs_lo) & (x <= xs_hi) & (y >= ys_lo) & (y <= ys_hi)

    x_plot, y_plot = x[mask_plot], y[mask_plot]
    scatter_kwargs = {"s": point_size, "alpha": point_alpha, "linewidth": 0}
    if point_color is not None:
        scatter_kwargs["color"] = point_color
    ax.scatter(x_plot, y_plot, **scatter_kwargs)

    x_stats, y_stats = x[mask_stats], y[mask_stats]
    order = np.argsort(x_stats)
    xs, ys = x_stats[order], y_stats[order]
    # Fit the smoother in log space for a log axis so the bandwidth is uniform across
    # the decades; plot the line back at the original x positions. symlog/linear fit in
    # linear x (dense near zero, where most data sits).
    xfit = np.log10(xs) if scale == "log" else xs
    if len(np.unique(xs)) > 4:
        loess_mean = lowess(ys, xfit, frac=loess_frac, it=2, return_sorted=False)
        resid = ys - loess_mean
        loess_var = lowess(resid**2, xfit, frac=loess_frac, it=2, return_sorted=False)
        loess_sigma = np.sqrt(np.clip(loess_var, 0, None))
        ax.plot(xs, loess_mean, color=line_color, lw=2, zorder=5)
        ax.fill_between(
            xs,
            loess_mean - ribbon_k * loess_sigma,
            loess_mean + ribbon_k * loess_sigma,
            color=line_color,
            alpha=ribbon_alpha,
            zorder=4,
        )
    else:
        mean, edges, _ = binned_statistic(x_stats, y_stats, "mean", 8)
        sd, _, _ = binned_statistic(x_stats, y_stats, "std", 8)
        centres = 0.5 * (edges[:-1] + edges[1:])
        valid = ~np.isnan(mean)
        ax.plot(centres[valid], mean[valid], color=line_color, lw=2, zorder=5)
        ax.fill_between(
            centres[valid],
            mean[valid] - sd[valid],
            mean[valid] + sd[valid],
            color=line_color,
            alpha=ribbon_alpha,
            zorder=4,
        )

    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_ylabel("SHAP value", fontsize=12)
    if scale == "log":
        ax.set_xscale("log")
    elif scale == "symlog":
        ax.set_xscale("symlog", linthresh=linthresh)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))

    dy = (y_hi - y_lo) * 0.02 if y_hi > y_lo else 1
    if scale == "log":
        ax.set_xlim(x_lo / 1.15, x_hi * 1.15)
    elif scale == "symlog":
        ax.set_xlim(x_lo, x_hi)
    else:
        dx = (x_hi - x_lo) * 0.02 if x_hi > x_lo else 1
        ax.set_xlim(x_lo - dx, x_hi + dx)
    ax.set_ylim(y_lo - dy, y_hi + dy)

    div = make_axes_locatable(ax)
    atop = div.append_axes("top", size=0.35, pad=0.03, sharex=ax)
    aright = div.append_axes("right", size=0.35, pad=0.03, sharey=ax)
    if scale == "log":
        x_bins = np.logspace(np.log10(x.min()), np.log10(x.max()), 30)
    elif scale == "symlog":
        x_bins = 40
    else:
        x_bins = 30
    atop.hist(x, x_bins, color=hist_color, alpha=hist_alpha, edgecolor=hist_color)
    aright.hist(
        y,
        30,
        orientation="horizontal",
        color=hist_color,
        alpha=hist_alpha,
        edgecolor=hist_color,
    )
    for sp in (*atop.spines.values(), *aright.spines.values()):
        sp.set_visible(False)
    atop.tick_params(bottom=False, labelbottom=False, left=False, labelleft=False)
    aright.tick_params(bottom=False, labelbottom=False, left=False, labelleft=False)
    return scale


def plot_six_dependence(shap_long, out_path, title, max_features=6, xq_low=2.5, xq_high=97.5, log_features=()):
    features, _ = feature_order(shap_long, max_features)
    log_features = set(log_features)
    fig, axes = plt.subplots(3, 2, figsize=(12, 15), dpi=400)
    labels = list("ABCDEF")
    for ax, feature, lab in zip(axes.flat, features, labels):
        sub = shap_long[shap_long["Feature"] == feature].dropna(subset=["Feature_value", "SHAP_value"])
        scale = pdp_loess_panel(
            ax, sub["Feature_value"], sub["SHAP_value"], feature,
            xq_low=xq_low, xq_high=xq_high, log_x=feature in log_features,
        )
        ax.text(
            0.01,
            0.97,
            panel_title(lab, feature, scale),
            transform=ax.transAxes,
            ha="left",
            va="top",
            multialignment="center",
            fontsize=14,
        )
    for ax in axes.flat[len(features):]:
        ax.axis("off")
    plt.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path.with_suffix(".png"), dpi=400, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_one(
    shap_dir,
    output_dir,
    prefix,
    title,
    max_features,
    xq_low,
    xq_high,
    log_features,
    combine_doy=False,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shap_long = read_shap_long(shap_dir)
    if combine_doy:
        shap_long = combine_doy_shap(shap_long)
    plot_six_dependence(
        shap_long,
        output_dir / f"{prefix}_six_feature_shap_dependence",
        title=f"{title}: SHAP Dependence",
        max_features=max_features,
        xq_low=xq_low,
        xq_high=xq_high,
        log_features=log_features,
    )
    print(f"  {prefix}: {max_features} panels (x clipped to {xq_low}-{xq_high} pct; log: {sorted(log_features) or 'none'}) -> {output_dir}/{prefix}_six_feature_shap_dependence.png")


def parse_args():
    p = argparse.ArgumentParser(description="Six-panel SHAP dependence Fig7 figure.")
    p.add_argument("--warming-dir", default="results/shap_pdp/dam_temp_treeshap_warming")
    p.add_argument("--cooling-dir", default="results/shap_pdp/dam_temp_treeshap_cooling")
    p.add_argument("--pooled-dir", default="results/shap_pdp/dam_temp_treeshap_pooled")
    p.add_argument("--output-dir", default="results/fig7/dam_temp_fig7_treeshap")
    p.add_argument(
        "--directions",
        default="warming,cooling",
        help="Comma-separated subset(s) to render: warming, cooling, pooled.",
    )
    p.add_argument("--max-features", type=int, default=6)
    p.add_argument("--xq-low", type=float, default=2.5, help="Lower percentile for the x-axis clip.")
    p.add_argument("--xq-high", type=float, default=97.5, help="Upper percentile for the x-axis clip.")
    p.add_argument(
        "--log-features",
        default="Drainage area,Annual watershed runoff,Up/Downstream width difference,Dam storage,Aridity,Surface area,Dam height",
        help="Comma-separated feature names to draw with a log x-axis (symlog if the "
        "feature has negative values). Names not in a direction's top-6 are ignored. "
        "Use '' to disable.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    log_features = [f.strip() for f in args.log_features.split(",") if f.strip()]
    spec = {
        "pooled": (args.pooled_dir, "Pooled (warming + cooling)", True),
        "warming": (args.warming_dir, "Warming", False),
        "cooling": (args.cooling_dir, "Cooling", False),
    }
    for d in [s.strip() for s in args.directions.split(",") if s.strip()]:
        shap_dir, title, combine_doy = spec[d]
        make_one(
            shap_dir,
            args.output_dir,
            d,
            title,
            args.max_features,
            args.xq_low,
            args.xq_high,
            log_features,
            combine_doy=combine_doy,
        )
    print(f"Saved dependence figures to: {args.output_dir}")
