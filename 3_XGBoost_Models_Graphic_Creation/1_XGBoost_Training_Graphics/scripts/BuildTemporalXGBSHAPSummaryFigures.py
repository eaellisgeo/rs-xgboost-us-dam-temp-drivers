"""Build manuscript SHAP-summary figures from temporal-holdout XGBoost outputs.

Each direction produces two standalone figures, saved as PNG and PDF:
  1. Mean absolute SHAP values plus SHAP-value distributions (panels A-B).
  2. Dependence relationships for the six leading annual predictors (panels A-F).

The script uses the saved row-level SHAP values from the primary temporal
attribution analysis. It does not refit or alter the XGBoost models.
Use --input, --results-dir, and --output-dir to select local paths.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(ROOT / "scripts"))

from DamTempDiff_XGB_ManuscriptReplacement import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURES,
    load_analysis_data,
)
from Fig7_DamTemp_SHAP_Dependence import pdp_loess_panel  # noqa: E402
from fig7_shap_common import nice_label, panel_title  # noqa: E402


RESULTS_DIR = ROOT / "results/xgb_manuscript_attribution_temporal"
DATA_PATH = ROOT / "data/Temp_Change_Attributes_All.csv"

MIN_MEAN_ABS_SHAP = 0.03
MAX_DEPENDENCE_FEATURES = 6
LOG_FEATURES = {
    "Drainage area",
    "Annual watershed runoff",
    "Up/Downstream width difference",
    "Dam storage",
    "Aridity",
    "Surface area",
    "Dam height",
}
DIRECTION_COLORS = {"Warming": "#974b73", "Cooling": "#2278b5"}
BAR_ALPHA = 0.90
POINT_ALPHA = 0.22
RIBBON_ALPHA = 0.20
HIST_COLOR = "#7e8089"
HIST_ALPHA = 0.85

DISPLAY_OVERRIDES = {
    "Resv": "Reservoir",
    "Max discharge": "Maximum dam discharge",
}

DEPENDENCE_TITLES = {
    "Annual watershed runoff": "Watershed runoff\n(mm) [log]",
    "DOY_Sin": "Day of year (sine)",
    "Daily maximum air temperature": "Daily maximum air\ntemperature (°C)",
    "Up/Downstream width difference": "Up/downstream width\ndifference (m) [symlog]",
    "Wind": "Wind (m s⁻¹)",
    "Annual watershed discharge": "Watershed discharge\n(m³ s⁻¹)",
    "Dam storage": "Dam storage\n(10⁶ m³) [log]",
    "Dam height": "Dam height (m) [log]",
    "Surface area": "Surface area (km²) [log]",
    "Drainage area": "Drainage area (km²) [log]",
    "Max discharge": "Maximum dam discharge\n(m³ s⁻¹)",
    "Discharge": "Discharge (m³ s⁻¹)",
    "DOY_Cos": "Day of year (cosine)",
    "Degree of regulation": "Degree of regulation\n(% ×10)",
}

# Display-only conversions from the original National Inventory of Dams units.
# The XGBoost models and their SHAP values remain on the original fitted feature
# scale; only the x coordinates and labels of the dependence figures are metric.
METRIC_DISPLAY_SCALE = {
    "Dam height": 0.3048,  # ft -> m
    "Dam storage": 0.00123348183754752,  # acre-ft -> 10^6 m^3
    "Surface area": 0.0040468564224,  # acres -> km^2
    "Drainage area": 2.589988110336,  # square miles -> km^2
    "Max discharge": 0.028316846592,  # ft^3/s -> m^3/s
    "Discharge": 0.028316846592,  # ft^3/s -> m^3/s
}


def display_name(feature: str) -> str:
    return DISPLAY_OVERRIDES.get(feature, nice_label(feature))


def metric_display_values(feature: str, values) -> np.ndarray:
    """Convert original predictor values to metric units for figure display."""
    numeric = np.asarray(values, dtype=float)
    return numeric * METRIC_DISPLAY_SCALE.get(feature, 1.0)


def numeric_feature_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Return numeric values used only for SHAP distribution colouring."""
    out = pd.DataFrame(index=frame.index)
    for feature in frame.columns:
        values = frame[feature]
        if feature not in CATEGORICAL_FEATURES:
            out[feature] = pd.to_numeric(values, errors="coerce")
        elif feature == "Resv":
            out[feature] = values.map({"No Reservoir": 0.0, "Reservoir": 1.0})
        else:
            levels = sorted(values.astype(str).unique())
            mapping = {level: float(i) for i, level in enumerate(levels)}
            out[feature] = values.astype(str).map(mapping)
    return out


def current_scope(
    direction: str,
    shap_values: pd.DataFrame,
    analysis_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scope = shap_values[
        shap_values["Direction"].eq(direction)
        & shap_values["Season"].eq("Annual")
    ].copy()
    row_index = scope["Row_index"].astype(int).to_numpy()
    observed = analysis_data.loc[row_index, list(FEATURES)].copy()
    observed.index = scope.index
    if len(scope) != len(observed):
        raise RuntimeError(f"{direction}: SHAP and observed-value rows do not align.")
    return scope, observed


def display_explanation(
    scope: pd.DataFrame,
    observed: pd.DataFrame,
    ranked_features: list[str],
) -> tuple[shap.Explanation, list[str], np.ndarray]:
    mean_abs = scope.loc[:, FEATURES].abs().mean()
    keep = [f for f in ranked_features if mean_abs[f] >= MIN_MEAN_ABS_SHAP]
    drop = [f for f in ranked_features if f not in keep]

    values = scope.loc[:, keep].to_numpy(dtype=float)
    data = numeric_feature_values(observed.loc[:, keep]).to_numpy(dtype=float)
    names = [display_name(f) for f in keep]
    feature_ids = list(keep)

    if drop:
        other_values = scope.loc[:, drop].sum(axis=1).to_numpy(dtype=float)
        values = np.column_stack([values, other_values])
        data = np.column_stack([data, other_values])
        names.append(f"Sum of {len(drop)}\nother predictors")
        feature_ids.append("__OTHER__")

    explanation = shap.Explanation(
        values=values,
        data=data,
        base_values=np.zeros(len(scope), dtype=float),
        feature_names=names,
    )
    return explanation, feature_ids, np.abs(values).mean(axis=0)


def draw_bar_panel(ax, explanation: shap.Explanation, mean_abs: np.ndarray, color: str) -> None:
    n = len(mean_abs)
    y = np.arange(n)
    ax.barh(
        y,
        mean_abs,
        color=color,
        alpha=BAR_ALPHA,
        edgecolor=color,
        linewidth=0.8,
    )
    ax.invert_yaxis()
    ax.invert_xaxis()
    ax.set_yticks([])
    ax.set_xlabel("mean |SHAP value| (°C)")
    ax.grid(axis="y", linestyle=(0, (1, 4)), color="#b8b8b8", linewidth=0.7)
    ax.set_axisbelow(True)
    for y_value, value in zip(y, mean_abs, strict=True):
        ax.text(
            value,
            y_value,
            f"+{value:.2f}",
            ha="right",
            va="center",
            color=color,
            fontsize=7.5,
        )
    ax.spines[["top", "left", "right"]].set_visible(False)


def draw_distribution_panel(ax, explanation: shap.Explanation) -> None:
    plt.sca(ax)
    shap.plots.violin(
        explanation,
        plot_type="layered_violin",
        max_display=len(explanation.feature_names),
        sort=False,
        show=False,
    )
    ax.set_xlabel("SHAP value (impact on model output, °C)")
    ax.tick_params(axis="y", labelsize=7.5, pad=4)


def save_bar_violin_figure(
    direction: str,
    explanation: shap.Explanation,
    mean_abs: np.ndarray,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Render the older, spacious two-panel SHAP bar/violin layout."""
    n_rows = len(explanation.feature_names)
    height = max(8.0, 0.53 * n_rows + 2.0)
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(17, height),
        dpi=300,
        gridspec_kw={"width_ratios": [0.42, 0.58]},
    )
    fig.subplots_adjust(
        left=0.055,
        right=0.955,
        top=0.91,
        bottom=0.09,
        wspace=0.92,
    )

    draw_bar_panel(ax_a, explanation, mean_abs, DIRECTION_COLORS[direction])
    draw_distribution_panel(ax_b, explanation)
    ax_a.tick_params(axis="both", labelsize=10)
    ax_b.tick_params(axis="x", labelsize=10)
    ax_b.tick_params(axis="y", labelsize=10, pad=12)

    # Preserve the older outward-facing bars while reserving room for their values.
    x_max, x_min = ax_a.get_xlim()
    ax_a.set_xlim(x_max * 1.18, x_min)
    ax_a.set_title("(A) Mean Absolute SHAP Value", fontsize=16, loc="left", pad=18)
    ax_b.set_title("(B) SHAP Value Distribution", fontsize=16, loc="left", pad=18)

    stem = output_dir / f"annual_{direction.lower()}_temporal_xgb_shap_bar_violin"
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png, dpi=400, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return png, pdf


def save_dependence_figure(
    direction: str,
    scope: pd.DataFrame,
    observed: pd.DataFrame,
    top_features: list[str],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Render the older standalone 3-by-2 SHAP-dependence layout."""
    fig, axes = plt.subplots(3, 2, figsize=(12, 15), dpi=300)
    fig.subplots_adjust(
        left=0.08,
        right=0.94,
        top=0.975,
        bottom=0.055,
        wspace=0.34,
        hspace=0.30,
    )
    direction_color = DIRECTION_COLORS[direction]

    for panel_label, ax, feature in zip("ABCDEF", axes.flat, top_features, strict=True):
        scale = pdp_loess_panel(
            ax,
            metric_display_values(feature, observed[feature].to_numpy()),
            scope[feature].to_numpy(),
            feature,
            xq_low=2.5,
            xq_high=97.5,
            log_x=feature in LOG_FEATURES,
            line_color=direction_color,
            point_color=direction_color,
            hist_color=HIST_COLOR,
            point_size=7,
            point_alpha=POINT_ALPHA,
            ribbon_alpha=RIBBON_ALPHA,
            hist_alpha=HIST_ALPHA,
        )
        feature_title = DEPENDENCE_TITLES.get(
            feature, panel_title("", feature, scale).replace("() ", "")
        )
        ax.text(
            0.015,
            0.975,
            f"({panel_label}) {feature_title}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=12,
            bbox={"facecolor": "white", "alpha": 0.62, "edgecolor": "none", "pad": 0.8},
        )
        ax.tick_params(labelsize=10)
        ax.set_ylabel("SHAP value (°C)", fontsize=11)

    stem = output_dir / f"annual_{direction.lower()}_temporal_xgb_shap_dependence"
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png, dpi=400, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return png, pdf


def build_one(
    direction: str,
    shap_values: pd.DataFrame,
    importance: pd.DataFrame,
    analysis_data: pd.DataFrame,
    output_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    scope, observed = current_scope(direction, shap_values, analysis_data)
    scope_importance = importance[
        importance["Direction"].eq(direction)
        & importance["Season"].eq("Annual")
    ].sort_values("Rank")
    ranked = scope_importance["Feature"].tolist()
    recomputed = scope.loc[:, FEATURES].abs().mean().reindex(ranked)
    if not np.allclose(
        recomputed.to_numpy(),
        scope_importance["Mean_abs_SHAP_C"].to_numpy(),
        rtol=0,
        atol=1e-12,
    ):
        raise RuntimeError(f"{direction}: row-level and saved SHAP importances differ.")
    explanation, _, mean_abs = display_explanation(scope, observed, ranked)
    top_features = ranked[:MAX_DEPENDENCE_FEATURES]
    output_dir.mkdir(parents=True, exist_ok=True)
    bar_png, bar_pdf = save_bar_violin_figure(
        direction, explanation, mean_abs, output_dir
    )
    dependence_png, dependence_pdf = save_dependence_figure(
        direction, scope, observed, top_features, output_dir
    )
    return bar_png, bar_pdf, dependence_png, dependence_pdf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build PNG/PDF SHAP figures from temporal-holdout CSV results."
    )
    parser.add_argument("--input", type=Path, default=DATA_PATH,
                        help="Original input CSV used for the temporal analysis.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="Temporal results directory containing diagnostics/ and tables/.")
    parser.add_argument("--output-dir", type=Path,
                        help="Figure directory (default: RESULTS_DIR/figures).")
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir is not None else args.results_dir / "figures"
    shap_values = pd.read_csv(
        args.results_dir / "diagnostics/all_temporal_holdout_shap_values.csv.gz"
    )
    importance = pd.read_csv(args.results_dir / "tables/temporal_feature_importance.csv")
    analysis_data = load_analysis_data(args.input)
    for direction in ("Warming", "Cooling"):
        bar_png, bar_pdf, dependence_png, dependence_pdf = build_one(
            direction, shap_values, importance, analysis_data, output_dir
        )
        scope_n = len(
            shap_values[
                shap_values["Direction"].eq(direction)
                & shap_values["Season"].eq("Annual")
            ]
        )
        print(
            f"{direction}: {scope_n:,} temporal holdout rows\n"
            f"  A-B -> {bar_png} and {bar_pdf}\n"
            f"  Dependence -> {dependence_png} and {dependence_pdf}"
        )


if __name__ == "__main__":
    main()
