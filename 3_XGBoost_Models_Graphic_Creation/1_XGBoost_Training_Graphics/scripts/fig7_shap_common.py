"""Fig7 dam-temperature SHAP figures.

The dam pipeline computes SHAP model-agnostically (DamTempDiff_XGB_SHAP_PDP.py) and
saves the result as plain CSVs:

  - all_data_shap_values.csv      wide: one row per explained sample, one column per
                                  feature (+ base_value, top_feature_expected_prediction)
  - all_data_shap_values_long.csv long: (Feature, Feature_value, SHAP_value) tidy rows

`build_explanation()` reconstructs a `shap.Explanation` from those two files so the
native `shap.plots.*` functions (bar, layered violin, beeswarm) can be used — giving
the same look as a TreeSHAP-based figure, with feature-value colouring.
"""

import numpy as np
import pandas as pd

# Short, single-line, meaningful labels for the dam predictors.
LABELS = {
    "Annual watershed runoff": "Watershed runoff",
    "Annual watershed discharge": "Watershed discharge",
    "Up/Downstream width difference": "U/D width diff.",
    "Drainage area": "Drainage area",
    "Daily maximum air temperature": "Max air temp.",
    "DOY_Sin": "DOY sine",
    "DOY_Cos": "DOY cosine",
    "DOY_Combined": "Seasonality (day of year)",
    "Seasonal PET": "Seasonal PET",
    "Seasonal Precipitation": "Seasonal precip.",
    "Seasonal soil water content": "Seasonal soil water",
    "Wind": "Wind",
    "Shortwave radiation": "Shortwave rad.",
    "Dam storage": "Dam storage",
    "Vapor pressure": "Vapor pressure",
    "Dam height": "Dam height",
    "Surface area": "Surface area",
    "Soil water content": "Soil water",
    "Max discharge": "Max discharge",
    "Discharge": "Discharge",
    "Degree of regulation": "Regulation deg.",
    "Inundation extent": "Inundation",
    "High precipitation frequency": "High-precip. freq.",
    "High precipitation duration": "High-precip. dur.",
    "Annual mean PET": "Annual PET",
    "Aridity": "Aridity",
    "Groundwater table depth": "GW table depth",
    "Elevation": "Elevation",
    "Forest extent": "Forest cover",
    "Urban extent": "Urban cover",
    "Month": "Month",
}

BASE_COLS = ("base_value", "top_feature_expected_prediction")


def nice_label(feature):
    return LABELS.get(feature, feature)


# Physical units for the x-axis of the dependence panels, keyed by original feature name. 
# Dimensionless features (DOY sine/cosine, Aridity index, Month) have no entry.
UNITS = {
    "Daily maximum air temperature": "°C",
    "Dam height": "ft",
    "Dam storage": "acre-ft",
    "Surface area": "acres",
    "Drainage area": "sq mi",
    "Up/Downstream width difference": "m",
    "Annual watershed runoff": "mm",
    "Annual watershed discharge": "m³ s⁻¹",
    "Max discharge": "ft³ s⁻¹",
    "Discharge": "ft³ s⁻¹",
    "Wind": "m s⁻¹",
    "Vapor pressure": "Pa",
    "Shortwave radiation": "W m⁻²",
    "Soil water content": "m³ m⁻³",
    "Seasonal soil water content": "%",
    "High precipitation duration": "days",
    "Annual mean PET": "mm day⁻¹",
    "Seasonal PET": "mm",
    "Inundation extent": "%",
    "Groundwater table depth": "cm",
    "Elevation": "m",
    "Forest extent": "%",
    "Urban extent": "%",
    "Degree of regulation": "% ×10",
}


def panel_title(letter, feature, scale=""):
    """Panel title: '(A) Nice label (unit) [log]'. scale is '', 'log', or 'symlog'."""
    title = f"({letter}) {nice_label(feature)}"
    unit = UNITS.get(feature)
    if unit:
        title += f" ({unit})"
    if scale:
        title += f" [{scale}]"
    return title


def read_shap_long(shap_dir):
    """Return the tidy (Feature, Feature_value, SHAP_value) frame for a SHAP run."""
    from pathlib import Path

    shap_dir = Path(shap_dir)
    long_path = shap_dir / "all_data_shap_values_long.csv"
    if long_path.exists():
        return pd.read_csv(long_path)

    values = pd.read_csv(shap_dir / "all_data_shap_values.csv", index_col=0)
    feats = [c for c in values.columns if c not in BASE_COLS]
    rows = []
    for feature in feats:
        for _, value in values[feature].items():
            rows.append({"Feature": feature, "Feature_value": np.nan, "SHAP_value": value})
    return pd.DataFrame(rows)


def feature_order(shap_long, max_display):
    """Features ranked by mean |SHAP value|, highest first (SHAP-native ordering)."""
    order = (
        shap_long.groupby("Feature")["SHAP_value"]
        .apply(lambda s: np.abs(s).mean())
        .sort_values(ascending=False)
        .head(max_display)
    )
    return order.index.tolist(), order


def build_explanation(shap_dir, relabel=True):
    """Reconstruct a `shap.Explanation` from the saved wide + long SHAP CSVs.

    values come from the wide CSV; the per-sample feature *values* (needed to colour
    the violin/beeswarm) come from the long CSV, whose per-feature row order matches
    the wide CSV (both iterate the explained samples in the same order).
    """
    import shap
    from pathlib import Path

    shap_dir = Path(shap_dir)
    wide = pd.read_csv(shap_dir / "all_data_shap_values.csv", index_col=0)
    feats = [c for c in wide.columns if c not in BASE_COLS]
    n = len(wide)

    values = wide[feats].to_numpy(dtype=float)
    base = (
        wide["base_value"].to_numpy(dtype=float)
        if "base_value" in wide.columns
        else np.zeros(n)
    )

    # Recover the feature-value matrix from the long file (for colouring).
    long = read_shap_long(shap_dir)
    data = np.full((n, len(feats)), np.nan)
    for j, f in enumerate(feats):
        col = long.loc[long["Feature"] == f, "Feature_value"].to_numpy()
        if len(col) == n:
            data[:, j] = col

    names = [nice_label(f) for f in feats] if relabel else list(feats)
    return shap.Explanation(
        values=values, data=data, base_values=base, feature_names=names
    )
