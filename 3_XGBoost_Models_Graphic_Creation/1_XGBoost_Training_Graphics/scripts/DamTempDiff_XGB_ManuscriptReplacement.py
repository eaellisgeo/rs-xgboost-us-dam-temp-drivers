"""Evaluate XGBoost predictions and SHAP attribution on held-out dams.

Scientific design
-----------------
* Cohort: statistically significant profiles with complete data (10,386 rows).
* Scopes: warming/cooling, each annual and Winter/Spring/Summer/Fall.
* Evaluation: five outer folds grouped by dam. A single dam-to-fold assignment is
  reused for every scope.
* Model selection: grouped inner cross-validation within each outer-training fold.
* Attribution: TreeSHAP only on the corresponding outer-test observations.
* Categorical predictors: one-hot encoded within each training fold; SHAP values
  are summed back to the original predictor before computing mean absolute SHAP.
* Uncertainty: dam-cluster bootstrap, so repeated profiles from one dam are not
  treated as statistically independent.

Output: CSV tables, main Figures 2 and 3, Supplementary Figure S1

"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(os.getcwd(), ".cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


TARGET = "Temp_Diff"
GROUP = "Assgn_dam"
DATE = "Date"
SIGNIFICANCE = "Sig_05"

SEASONS = ("Annual", "Winter", "Spring", "Summer", "Fall")
DIRECTIONS = ("Warming", "Cooling")

# Preserve the definitions in manuscript Supplemental Table S4.
VARIABLE_CATEGORIES = {
    "Dam purpose": "Dam characteristics",
    "Age of Dam": "Dam characteristics",
    "Dam height": "Dam characteristics",
    "Dam storage": "Dam characteristics",
    "Surface area": "Dam characteristics",
    "Drainage area": "Dam characteristics",
    "Max discharge": "Dam characteristics",
    "Resv": "Dam characteristics",
    "Wind": "Meteorology",
    "Soil water content": "Meteorology",
    "Shortwave radiation": "Meteorology",
    "Daily maximum air temperature": "Meteorology",
    "Vapor pressure": "Meteorology",
    "Annual mean PET": "Climate",
    "Aridity": "Climate",
    "High precipitation frequency": "Climate",
    "High precipitation duration": "Climate",
    "Seasonal Precipitation": "Climate",
    "Seasonal PET": "Climate",
    "Seasonal soil water content": "Climate",
    "Up/Downstream width difference": "Hydrology",
    "Discharge": "Hydrology",
    "Annual watershed discharge": "Hydrology",
    "Annual watershed runoff": "Hydrology",
    "Inundation extent": "Hydrology",
    "Degree of regulation": "Hydrology",
    "Groundwater table depth": "Hydrology",
    "Elevation": "Landscape",
    "Forest extent": "Landscape",
    "Urban extent": "Landscape",
    "Physiographic Region": "Landscape",
    "Month": "Seasonality",
    "DOY_Sin": "Seasonality",
    "DOY_Cos": "Seasonality",
}

FEATURES = tuple(VARIABLE_CATEGORIES)
CATEGORICAL_FEATURES = (
    "Dam purpose",
    "Age of Dam",
    "Resv",
    "Physiographic Region",
    "Month",
)
NUMERIC_FEATURES = tuple(f for f in FEATURES if f not in CATEGORICAL_FEATURES)

CATEGORY_ORDER = (
    "Dam characteristics",
    "Meteorology",
    "Climate",
    "Hydrology",
    "Landscape",
    "Seasonality",
)
DAM_FEATURE_ORDER = (
    "Dam purpose",
    "Age of Dam",
    "Dam height",
    "Dam storage",
    "Surface area",
    "Drainage area",
    "Max discharge",
    "Resv",
)
DAM_FEATURES = DAM_FEATURE_ORDER

DAM_FEATURE_COLORS = {
    "Dam purpose": "#41121c",
    "Age of Dam": "#f9c1d1",
    "Dam height": "#ef4870",
    "Dam storage": "#92577e",
    "Surface area": "#a63a61",
    "Drainage area": "#672248",
    "Max discharge": "#f48eab",
    "Resv": "#d03f61",
}

CATEGORY_COLORS = {
    "Dam characteristics": "#ef476f",
    "Meteorology": "#f78c6b",
    "Climate": "#ffd166",
    "Hydrology": "#4cc9a6",
    "Landscape": "#118ab2",
    "Seasonality": "#073b4c",
}

DISPLAY_LABELS = {
    "Dam purpose": "Dam purpose",
    "Age of Dam": "Age of dam",
    "Dam height": "Dam height",
    "Dam storage": "Dam storage",
    "Surface area": "Surface area",
    "Drainage area": "Drainage area",
    "Max discharge": "Maximum dam discharge",
    "Resv": "Reservoir",
    "DOY_Sin": "Day of year (sine)",
    "DOY_Cos": "Day of year (cosine)",
}


@dataclass(frozen=True)
class Candidate:
    name: str
    params: dict


def candidate_grid(random_state: int, n_threads: int) -> list[Candidate]:
    """Small prespecified regularized grid; no outer-test result enters selection."""
    base = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "random_state": random_state,
        "n_jobs": n_threads,
        "verbosity": 0,
    }
    configs = [
        (
            "regularized_d4",
            dict(
                n_estimators=400,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_weight=10,
                reg_lambda=10.0,
                reg_alpha=1.0,
            ),
        ),
        (
            "shallow_d3",
            dict(
                n_estimators=500,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_weight=10,
                reg_lambda=20.0,
                reg_alpha=1.0,
            ),
        ),
        (
            "conservative_d3",
            dict(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_weight=15,
                reg_lambda=20.0,
                reg_alpha=2.0,
            ),
        ),
        (
            "fast_d4",
            dict(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_weight=5,
                reg_lambda=10.0,
                reg_alpha=1.0,
            ),
        ),
        (
            "very_shallow_d2",
            dict(
                n_estimators=600,
                max_depth=2,
                learning_rate=0.03,
                subsample=0.9,
                colsample_bytree=0.8,
                min_child_weight=10,
                reg_lambda=10.0,
                reg_alpha=0.5,
            ),
        ),
    ]
    return [Candidate(name, {**base, **params}) for name, params in configs]


def season_from_month(month: pd.Series) -> pd.Series:
    return month.map(
        {
            12: "Winter",
            1: "Winter",
            2: "Winter",
            3: "Spring",
            4: "Spring",
            5: "Spring",
            6: "Summer",
            7: "Summer",
            8: "Summer",
            9: "Fall",
            10: "Fall",
            11: "Fall",
        }
    )


def load_analysis_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = set(FEATURES) | {TARGET, GROUP, DATE, SIGNIFICANCE}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    df = df[df[SIGNIFICANCE].eq("Significant")].copy()
    # Preserve the canonical complete-case cohort used by the manuscript.
    df = df.dropna().copy()
    df[DATE] = pd.to_datetime(df[DATE], errors="raise")
    df["Season"] = season_from_month(pd.to_numeric(df["Month"], errors="raise"))
    df["Direction"] = np.where(df[TARGET] > 0, "Warming", "Cooling")
    df = df[df[TARGET].ne(0)].copy()
    df[GROUP] = df[GROUP].astype(str)

    if len(df) != 10_386 or df[GROUP].nunique() != 268:
        raise ValueError(
            "Canonical cohort check failed: expected 10,386 rows / 268 dams, "
            f"found {len(df):,} rows / {df[GROUP].nunique()} dams."
        )
    return df


def build_preprocessor() -> ColumnTransformer:
    try:
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", one_hot),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipe, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipe, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def transformed_to_raw_map(preprocessor: ColumnTransformer) -> list[str]:
    """Map every transformed column to one of the 34 original predictors."""
    mapping = list(NUMERIC_FEATURES)
    cat_pipe = preprocessor.named_transformers_["categorical"]
    encoder = cat_pipe.named_steps["onehot"]
    for feature, levels in zip(CATEGORICAL_FEATURES, encoder.categories_, strict=True):
        mapping.extend([feature] * len(levels))
    n_out = len(preprocessor.get_feature_names_out())
    if len(mapping) != n_out:
        raise RuntimeError(
            f"Transformed-feature map has {len(mapping)} entries for {n_out} columns."
        )
    return mapping


def aggregate_shap_to_raw(
    transformed_shap: np.ndarray, raw_map: list[str]
) -> pd.DataFrame:
    """Sum one-hot SHAP components back to the original conceptual predictor."""
    out = np.zeros((transformed_shap.shape[0], len(FEATURES)), dtype=float)
    feature_pos = {feature: i for i, feature in enumerate(FEATURES)}
    for transformed_pos, raw_feature in enumerate(raw_map):
        out[:, feature_pos[raw_feature]] += transformed_shap[:, transformed_pos]
    return pd.DataFrame(out, columns=FEATURES)


def metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    y_range = float(np.max(y_true) - np.min(y_true))
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": rmse,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "Bias": float(np.mean(y_pred - y_true)),
        "nRMSE_percent": 100.0 * rmse / y_range if y_range else np.nan,
    }


def shared_outer_fold_map(
    df: pd.DataFrame, n_splits: int, random_state: int
) -> dict[str, int]:
    """Assign dams once using the pooled cohort and reuse assignments everywhere."""
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_map: dict[str, int] = {}
    dummy_x = np.zeros((len(df), 1))
    for fold, (_, test_idx) in enumerate(
        splitter.split(dummy_x, df[TARGET], groups=df[GROUP]), start=1
    ):
        test_dams = df.iloc[test_idx][GROUP].unique()
        for dam in test_dams:
            if dam in fold_map:
                raise RuntimeError(f"Dam {dam} assigned to more than one outer fold.")
            fold_map[dam] = fold
    if len(fold_map) != df[GROUP].nunique():
        raise RuntimeError("Not every dam received an outer-fold assignment.")
    return fold_map


def fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    params: dict,
) -> tuple[
    ColumnTransformer,
    XGBRegressor,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    preprocessor = build_preprocessor()
    x_train = preprocessor.fit_transform(train.loc[:, FEATURES])
    x_test = preprocessor.transform(test.loc[:, FEATURES])
    model = XGBRegressor(**params)
    model.fit(x_train, train[TARGET].to_numpy())
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)
    return preprocessor, model, x_train, x_test, train_pred, test_pred


def select_candidate_inner_cv(
    train: pd.DataFrame,
    candidates: list[Candidate],
    n_splits: int,
    random_state: int,
    scope: str,
    outer_fold: int,
) -> tuple[Candidate, pd.DataFrame]:
    n_groups = train[GROUP].nunique()
    splits = min(n_splits, n_groups)
    if splits < 2:
        raise ValueError(f"{scope} outer fold {outer_fold} has fewer than two training dams.")
    splitter = GroupKFold(
        n_splits=splits,
        shuffle=True,
        random_state=random_state + outer_fold,
    )
    rows: list[dict] = []
    dummy_x = np.zeros((len(train), 1))
    for candidate in candidates:
        for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(
            splitter.split(dummy_x, train[TARGET], groups=train[GROUP]), start=1
        ):
            inner_train = train.iloc[inner_train_idx]
            inner_val = train.iloc[inner_val_idx]
            _, _, _, _, _, pred = fit_predict(
                inner_train, inner_val, candidate.params
            )
            metrics = metric_values(inner_val[TARGET].to_numpy(), pred)
            rows.append(
                {
                    "Scope": scope,
                    "Outer_fold": outer_fold,
                    "Candidate": candidate.name,
                    "Inner_fold": inner_fold,
                    "N_validation": len(inner_val),
                    "N_validation_dams": inner_val[GROUP].nunique(),
                    **metrics,
                }
            )
    results = pd.DataFrame(rows)
    summary = (
        results.groupby("Candidate", as_index=False)
        .agg(
            Mean_validation_R2=("R2", "mean"),
            SD_validation_R2=("R2", "std"),
            Mean_validation_RMSE=("RMSE", "mean"),
        )
        .sort_values(
            ["Mean_validation_R2", "SD_validation_R2", "Candidate"],
            ascending=[False, True, True],
        )
    )
    selected_name = str(summary.iloc[0]["Candidate"])
    selected = next(c for c in candidates if c.name == selected_name)
    results = results.merge(summary, on="Candidate", how="left")
    results["Selected"] = results["Candidate"].eq(selected_name)
    return selected, results


def scope_frame(df: pd.DataFrame, direction: str, season: str) -> pd.DataFrame:
    out = df[df["Direction"].eq(direction)]
    if season != "Annual":
        out = out[out["Season"].eq(season)]
    return out.copy()


def run_scope(
    frame: pd.DataFrame,
    direction: str,
    season: str,
    fold_map: dict[str, int],
    candidates: list[Candidate],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scope = f"{direction}_{season}"
    frame["Outer_fold"] = frame[GROUP].map(fold_map).astype(int)
    prediction_parts: list[pd.DataFrame] = []
    shap_parts: list[pd.DataFrame] = []
    fold_rows: list[dict] = []
    tuning_parts: list[pd.DataFrame] = []

    for outer_fold in range(1, args.outer_folds + 1):
        train = frame[frame["Outer_fold"].ne(outer_fold)].copy()
        test = frame[frame["Outer_fold"].eq(outer_fold)].copy()
        if test.empty:
            raise ValueError(f"{scope} has no observations in outer fold {outer_fold}.")

        selected, tuning = select_candidate_inner_cv(
            train,
            candidates,
            args.inner_folds,
            args.random_state,
            scope,
            outer_fold,
        )
        tuning_parts.append(tuning)
        preprocessor, model, _, x_test, train_pred, test_pred = fit_predict(
            train, test, selected.params
        )
        train_metrics = metric_values(train[TARGET].to_numpy(), train_pred)
        test_metrics = metric_values(test[TARGET].to_numpy(), test_pred)
        fold_rows.append(
            {
                "Scope": scope,
                "Direction": direction,
                "Season": season,
                "Outer_fold": outer_fold,
                "Selected_candidate": selected.name,
                "N_train": len(train),
                "N_test": len(test),
                "N_train_dams": train[GROUP].nunique(),
                "N_test_dams": test[GROUP].nunique(),
                **{f"Train_{k}": v for k, v in train_metrics.items()},
                **{f"Test_{k}": v for k, v in test_metrics.items()},
            }
        )

        explainer = shap.TreeExplainer(model)
        explanation = explainer(x_test, check_additivity=False)
        raw_shap = aggregate_shap_to_raw(
            np.asarray(explanation.values), transformed_to_raw_map(preprocessor)
        )
        base_values = np.asarray(explanation.base_values, dtype=float).reshape(-1)
        reconstructed = base_values + raw_shap.loc[:, FEATURES].sum(axis=1).to_numpy()
        max_additivity_error = float(np.max(np.abs(reconstructed - test_pred)))
        if max_additivity_error > 1e-4:
            raise RuntimeError(
                f"{scope} fold {outer_fold}: grouped SHAP additivity error "
                f"{max_additivity_error:.3g} exceeds tolerance."
            )
        raw_shap.index = test.index
        raw_shap.insert(0, "Outer_fold", outer_fold)
        raw_shap.insert(0, GROUP, test[GROUP].to_numpy())
        raw_shap.insert(0, "Row_index", test.index)
        raw_shap.insert(0, "Season", season)
        raw_shap.insert(0, "Direction", direction)
        shap_parts.append(raw_shap)

        pred = pd.DataFrame(
            {
                "Direction": direction,
                "Season": season,
                "Row_index": test.index,
                GROUP: test[GROUP].to_numpy(),
                "Outer_fold": outer_fold,
                "Observed": test[TARGET].to_numpy(),
                "Predicted": test_pred,
            }
        )
        pred["Residual_pred_minus_obs"] = pred["Predicted"] - pred["Observed"]
        pred["Residual_obs_minus_pred"] = -pred["Residual_pred_minus_obs"]
        prediction_parts.append(pred)

    predictions = pd.concat(prediction_parts, ignore_index=True).sort_values("Row_index")
    shap_values = pd.concat(shap_parts, ignore_index=True).sort_values("Row_index")
    fold_metrics = pd.DataFrame(fold_rows)
    tuning_results = pd.concat(tuning_parts, ignore_index=True)
    if len(predictions) != len(frame) or len(shap_values) != len(frame):
        raise RuntimeError(f"{scope}: out-of-fold rows do not cover the scope exactly once.")
    return predictions, shap_values, fold_metrics, tuning_results


def importance_from_shap(
    shap_values: pd.DataFrame, direction: str, season: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mean_abs = shap_values.loc[:, FEATURES].abs().mean()
    total = float(mean_abs.sum())
    feature = pd.DataFrame(
        {
            "Direction": direction,
            "Season": season,
            "Feature": mean_abs.index,
            "Category": [VARIABLE_CATEGORIES[x] for x in mean_abs.index],
            "Mean_abs_SHAP_C": mean_abs.to_numpy(),
            "Relative_importance_percent": 100.0 * mean_abs.to_numpy() / total,
        }
    ).sort_values("Mean_abs_SHAP_C", ascending=False)
    feature["Rank"] = np.arange(1, len(feature) + 1)
    category = (
        feature.groupby(["Direction", "Season", "Category"], as_index=False)[
            ["Mean_abs_SHAP_C", "Relative_importance_percent"]
        ]
        .sum()
        .sort_values("Relative_importance_percent", ascending=False)
    )
    return feature, category


def bootstrap_scope(
    predictions: pd.DataFrame,
    shap_values: pd.DataFrame,
    direction: str,
    season: str,
    n_bootstrap: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    dams = np.array(sorted(predictions[GROUP].unique()))
    pred_groups = {dam: x for dam, x in predictions.groupby(GROUP)}

    abs_shap = shap_values.loc[:, [GROUP, *FEATURES]].copy()
    abs_shap.loc[:, FEATURES] = abs_shap.loc[:, FEATURES].abs()
    dam_abs_sum = abs_shap.groupby(GROUP)[list(FEATURES)].sum().reindex(dams)
    dam_n = abs_shap.groupby(GROUP).size().reindex(dams)
    feature_cat = np.array([VARIABLE_CATEGORIES[f] for f in FEATURES])

    metric_rows: list[dict] = []
    feature_rows: list[dict] = []
    category_rows: list[dict] = []
    for replicate in range(1, n_bootstrap + 1):
        sampled = rng.choice(dams, size=len(dams), replace=True)
        sampled_pred = pd.concat([pred_groups[d] for d in sampled], ignore_index=True)
        metrics = metric_values(
            sampled_pred["Observed"].to_numpy(),
            sampled_pred["Predicted"].to_numpy(),
        )
        metric_rows.append({"Replicate": replicate, **metrics})

        positions = pd.Index(dams).get_indexer(sampled)
        summed = dam_abs_sum.to_numpy()[positions].sum(axis=0)
        n_rows = float(dam_n.to_numpy()[positions].sum())
        mean_abs = summed / n_rows
        relative = 100.0 * mean_abs / mean_abs.sum()
        for feature, value in zip(FEATURES, relative, strict=True):
            feature_rows.append(
                {
                    "Replicate": replicate,
                    "Feature": feature,
                    "Relative_importance_percent": value,
                }
            )
        for category in CATEGORY_ORDER:
            category_rows.append(
                {
                    "Replicate": replicate,
                    "Category": category,
                    "Relative_importance_percent": float(
                        relative[feature_cat == category].sum()
                    ),
                }
            )

    metric_boot = pd.DataFrame(metric_rows)
    feature_boot = pd.DataFrame(feature_rows)
    category_boot = pd.DataFrame(category_rows)
    for table in (metric_boot, feature_boot, category_boot):
        table.insert(0, "Season", season)
        table.insert(0, "Direction", direction)
    return metric_boot, feature_boot, category_boot


def percentile_summary(
    bootstrap: pd.DataFrame, group_cols: list[str], value_cols: list[str]
) -> pd.DataFrame:
    rows: list[dict] = []
    for keys, group in bootstrap.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys, strict=True))
        for col in value_cols:
            values = group[col].to_numpy(dtype=float)
            row[f"{col}_bootstrap_median"] = float(np.nanmedian(values))
            row[f"{col}_CI_low"] = float(np.nanpercentile(values, 2.5))
            row[f"{col}_CI_high"] = float(np.nanpercentile(values, 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


def build_main_table(
    all_predictions: pd.DataFrame,
    metric_ci: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for direction in DIRECTIONS:
        for season in SEASONS:
            pred = all_predictions[
                all_predictions["Direction"].eq(direction)
                & all_predictions["Season"].eq(season)
            ]
            metrics = metric_values(pred["Observed"], pred["Predicted"])
            row = {
                "Direction": direction,
                "Season": season,
                "Profiles": len(pred),
                "Dams": pred[GROUP].nunique(),
                **metrics,
            }
            rows.append(row)
    out = pd.DataFrame(rows)
    return out.merge(metric_ci, on=["Direction", "Season"], how="left")


def importance_lookup(
    table: pd.DataFrame, direction: str, season: str, key: str
) -> pd.Series:
    subset = table[
        table["Direction"].eq(direction) & table["Season"].eq(season)
    ].set_index(key)
    return subset["Relative_importance_percent"]


def plot_driver_figure(
    direction: str,
    feature_importance: pd.DataFrame,
    category_importance: pd.DataFrame,
    feature_ci: pd.DataFrame,
    output_stem: Path,
) -> None:
    """Render the four-panel layout used by the manuscript RF figures."""
    del feature_ci  # Exact clustered intervals remain in Tables S9-S10.
    fig = plt.figure(figsize=(10, 14), constrained_layout=True)
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[0.92, 0.45, 1.0],
        width_ratios=[0.17, 0.83],
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_key = fig.add_subplot(grid[1, :])
    ax_c = fig.add_subplot(grid[2, 0])
    ax_d = fig.add_subplot(grid[2, 1])

    # A/B: predictor-category contributions.
    annual = importance_lookup(category_importance, direction, "Annual", "Category")
    bottom = 0.0
    for category in CATEGORY_ORDER:
        value = float(annual.get(category, 0.0))
        ax_a.bar(
            ["Annual"],
            [value],
            bottom=[bottom],
            color=CATEGORY_COLORS[category],
            edgecolor="white",
            linewidth=0.8,
            label=category,
        )
        bottom += value
    annual_dam_total = float(annual.get("Dam characteristics", 0.0))
    ax_a.text(
        0,
        annual_dam_total / 2.0,
        f"{annual_dam_total:.1f}%",
        ha="center",
        va="center",
        color="white",
        fontsize=8,
        fontweight="bold",
    )
    ax_a.set_ylim(0, 100)
    ax_a.set_ylabel("Relative Importance (%)")

    seasonal_names = list(SEASONS[1:])
    seasonal_x = np.arange(len(seasonal_names), dtype=float)
    seasonal_layers = []
    for category in CATEGORY_ORDER:
        seasonal_layers.append(
            np.array(
            [
                importance_lookup(category_importance, direction, s, "Category").get(
                    category, 0.0
                )
                for s in seasonal_names
            ],
            dtype=float,
            )
        )
    ax_b.stackplot(
        seasonal_x,
        *seasonal_layers,
        colors=[CATEGORY_COLORS[c] for c in CATEGORY_ORDER],
        edgecolor="white",
        linewidth=0.8,
    )
    dam_layer = seasonal_layers[CATEGORY_ORDER.index("Dam characteristics")]
    label_x = seasonal_x.copy()
    label_x[0] += 0.18
    label_x[-1] -= 0.18
    for x_value, dam_total in zip(label_x, dam_layer, strict=True):
        ax_b.text(
            x_value,
            dam_total / 2.0,
            f"{dam_total:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=8,
            fontweight="bold",
        )
    ax_b.set_xticks(seasonal_x, seasonal_names)
    # Leave enough side padding for the numeric labels on Winter and Fall.
    ax_b.set_xlim(-0.32, len(seasonal_names) - 0.68)
    ax_b.set_ylim(0, 100)
    ax_b.set_ylabel("Relative Importance (%)")

    # Manuscript-style key: every predictor is labelled within its category.
    ax_key.set_axis_off()
    ax_key.add_patch(
        plt.Rectangle(
            (0, 0),
            1,
            1,
            transform=ax_key.transAxes,
            facecolor="#eef7fa",
            edgecolor="none",
            zorder=-1,
        )
    )
    annual_ranked = feature_importance[
        feature_importance["Direction"].eq(direction)
        & feature_importance["Season"].eq("Annual")
    ].set_index("Feature")["Rank"]
    band_labels = {
        "Daily maximum air temperature": "Daily max. air temp.",
        "Up/Downstream width difference": "Up/downstream width difference",
        "High precipitation frequency": "High precipitation frequency",
        "High precipitation duration": "High precipitation duration",
        "Annual watershed discharge": "Annual watershed discharge",
        "Annual watershed runoff": "Annual watershed runoff",
        "Seasonal soil water content": "Seasonal soil water content",
    }

    def ranked_label(feature: str) -> tuple[str, str]:
        label = band_labels.get(feature, DISPLAY_LABELS.get(feature, feature))
        rank = int(annual_ranked.get(feature, 999))
        if rank <= 10:
            return f"{label}$^{{{rank}}}$", "bold"
        return label, "normal"

    def draw_feature_column(
        category: str,
        x: float,
        y_top: float = 0.92,
        dy: float = 0.085,
        font_size: float = 7.5,
    ) -> float:
        color = CATEGORY_COLORS[category]
        ax_key.text(
            x,
            y_top,
            category,
            transform=ax_key.transAxes,
            color=color,
            fontsize=8.2,
            fontweight="bold",
            va="top",
        )
        y = y_top - 0.11
        features = [f for f in FEATURES if VARIABLE_CATEGORIES[f] == category]
        for feature in features:
            label, weight = ranked_label(feature)
            ax_key.text(
                x,
                y,
                label,
                transform=ax_key.transAxes,
                color=color,
                fontsize=font_size,
                fontweight=weight,
                va="top",
            )
            y -= dy
        return y

    draw_feature_column("Dam characteristics", 0.012)
    draw_feature_column("Meteorology", 0.205)
    draw_feature_column("Climate", 0.365)
    draw_feature_column("Hydrology", 0.535, font_size=7.1)
    landscape_end = draw_feature_column("Landscape", 0.785, dy=0.082)
    draw_feature_column(
        "Seasonality",
        0.785,
        y_top=min(0.39, landscape_end - 0.005),
        dy=0.082,
    )

    # C/D: dam-characteristic components as percentage of total attribution.
    annual_feature = importance_lookup(
        feature_importance, direction, "Annual", "Feature"
    )
    # Keep the coworker's original dam-characteristic order and exact colors in
    # both annual and seasonal panels. The first item is the bottom stack layer.
    dam_order = list(DAM_FEATURE_ORDER)
    dam_palette = [DAM_FEATURE_COLORS[feature] for feature in dam_order]
    annual_values = np.array([annual_feature.get(f, 0.0) for f in dam_order])
    annual_bottom = 0.0
    for feature, value, color in zip(
        dam_order, annual_values, dam_palette, strict=True
    ):
        ax_c.bar(
            ["Annual"],
            [value],
            bottom=[annual_bottom],
            color=color,
            edgecolor="white",
            linewidth=0.8,
        )
        annual_bottom += float(value)
    ax_c.set_ylabel("Relative Importance (%)")

    bottoms = np.zeros(len(seasonal_names))
    for feature, color in zip(dam_order, dam_palette, strict=True):
        values = np.array(
            [
                importance_lookup(feature_importance, direction, s, "Feature").get(
                    feature, 0.0
                )
                for s in seasonal_names
            ]
        )
        ax_d.bar(
            seasonal_names,
            values,
            bottom=bottoms,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            label=DISPLAY_LABELS.get(feature, feature),
        )
        bottoms += values

    # Use one y-axis range for panels C and D so annual and seasonal totals are
    # visually comparable within each warming/cooling figure.
    shared_dam_max = max(annual_bottom, float(bottoms.max()))
    shared_dam_ylim = max(1.0, shared_dam_max * 1.12)
    ax_c.set_ylim(0, shared_dam_ylim)
    ax_d.set_ylim(0, shared_dam_ylim)
    label_offset = shared_dam_max * 0.025
    ax_c.text(
        0,
        annual_bottom + label_offset,
        f"{annual_bottom:.1f}%",
        ha="center",
        va="bottom",
        color="black",
        fontsize=8.5,
        fontweight="bold",
    )
    for x_value, dam_total in zip(seasonal_names, bottoms, strict=True):
        ax_d.text(
            x_value,
            dam_total + label_offset,
            f"{dam_total:.1f}%",
            ha="center",
            va="bottom",
            color="black",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_d.set_ylabel("Relative Importance (%)")
    legend_handles, legend_labels = ax_d.get_legend_handles_labels()
    # Matplotlib fills multi-column legends down columns. Reorder the handles so
    # the visible rows follow DAM_FEATURE_ORDER from left to right.
    row_major = [0, 2, 4, 6, 1, 3, 5, 7]
    legend_handles = [legend_handles[i] for i in row_major]
    legend_labels = [legend_labels[i] for i in row_major]
    ax_d.legend(
        legend_handles,
        legend_labels,
        ncol=2,
        fontsize=8,
        loc="upper left",
        frameon=False,
    )

    for label, ax, x_pos in zip(
        ("A", "B", "C", "D"),
        (ax_a, ax_b, ax_c, ax_d),
        (-0.36, -0.08, -0.36, -0.08),
        strict=True,
    ):
        ax.text(
            x_pos,
            1.03,
            label,
            transform=ax.transAxes,
            fontsize=18,
            fontweight="bold",
            va="bottom",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18, linewidth=0.7)
        ax.set_axisbelow(True)

    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_residuals(predictions: pd.DataFrame, output_stem: Path) -> None:
    fig, axes = plt.subplots(
        len(SEASONS),
        len(DIRECTIONS),
        figsize=(12, 19),
        sharex=False,
        constrained_layout=True,
    )
    for col, direction in enumerate(("Cooling", "Warming")):
        for row, season in enumerate(SEASONS):
            ax = axes[row, col]
            subset = predictions[
                predictions["Direction"].eq(direction)
                & predictions["Season"].eq(season)
            ]
            residual = subset["Observed"] - subset["Predicted"]
            standardized = (residual - residual.mean()) / residual.std(ddof=1)
            ax.scatter(
                subset["Predicted"],
                standardized,
                s=10,
                alpha=0.45,
                color="#2878b5" if direction == "Cooling" else "#a33d6f",
                edgecolors="none",
            )
            ax.axhline(0, color="0.35", linewidth=0.8)
            ax.axhline(2, color="0.35", linewidth=0.8, linestyle="--")
            ax.axhline(-2, color="0.35", linewidth=0.8, linestyle="--")
            ax.set_title(season, loc="right", fontsize=11)
            ax.set_ylabel("Standardized OOF residual")
            if row == len(SEASONS) - 1:
                ax.set_xlabel("Out-of-fold predicted temperature difference (°C)")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, col].text(
            0.5,
            1.20,
            f"{direction} models",
            transform=axes[0, col].transAxes,
            ha="center",
            va="bottom",
            fontsize=16,
            fontweight="bold",
        )
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def ranked_importance_table(
    feature_importance: pd.DataFrame, direction: str
) -> pd.DataFrame:
    pieces = []
    for season in SEASONS:
        subset = (
            feature_importance[
                feature_importance["Direction"].eq(direction)
                & feature_importance["Season"].eq(season)
            ]
            .sort_values("Rank")
            .reset_index(drop=True)
        )
        pieces.append(
            pd.DataFrame(
                {
                    f"{season}_rank": subset["Rank"].astype(int),
                    f"{season}_feature": subset["Feature"].map(
                        lambda x: DISPLAY_LABELS.get(x, x)
                    ),
                    f"{season}_mean_abs_SHAP_C": subset["Mean_abs_SHAP_C"],
                    f"{season}_relative_percent": subset[
                        "Relative_importance_percent"
                    ],
                }
            )
        )
    return pd.concat(pieces, axis=1)


def run(args: argparse.Namespace) -> None:
    output = Path(args.output_dir)
    tables_dir = output / "tables"
    figures_dir = output / "figures"
    diagnostics_dir = output / "diagnostics"
    for directory in (output, tables_dir, figures_dir, diagnostics_dir):
        directory.mkdir(parents=True, exist_ok=True)

    df = load_analysis_data(args.input)
    candidates = candidate_grid(args.random_state, args.n_threads)
    fold_map = shared_outer_fold_map(df, args.outer_folds, args.random_state)
    pd.DataFrame(
        sorted(fold_map.items()), columns=[GROUP, "Outer_fold"]
    ).to_csv(diagnostics_dir / "outer_dam_fold_assignment.csv", index=False)

    all_predictions = []
    all_shap = []
    all_fold_metrics = []
    all_tuning = []
    all_feature_importance = []
    all_category_importance = []
    all_metric_boot = []
    all_feature_boot = []
    all_category_boot = []

    for direction in DIRECTIONS:
        for season in SEASONS:
            frame = scope_frame(df, direction, season)
            print(
                f"[{direction} / {season}] "
                f"{len(frame):,} profiles, {frame[GROUP].nunique()} dams",
                flush=True,
            )
            predictions, shap_values, fold_metrics, tuning = run_scope(
                frame,
                direction,
                season,
                fold_map,
                candidates,
                args,
            )
            feature_imp, category_imp = importance_from_shap(
                shap_values, direction, season
            )
            metric_boot, feature_boot, category_boot = bootstrap_scope(
                predictions,
                shap_values,
                direction,
                season,
                args.bootstrap_replicates,
                args.random_state
                + DIRECTIONS.index(direction) * 100
                + SEASONS.index(season),
            )
            all_predictions.append(predictions)
            all_shap.append(shap_values)
            all_fold_metrics.append(fold_metrics)
            all_tuning.append(tuning)
            all_feature_importance.append(feature_imp)
            all_category_importance.append(category_imp)
            all_metric_boot.append(metric_boot)
            all_feature_boot.append(feature_boot)
            all_category_boot.append(category_boot)

    predictions = pd.concat(all_predictions, ignore_index=True)
    shap_values = pd.concat(all_shap, ignore_index=True)
    fold_metrics = pd.concat(all_fold_metrics, ignore_index=True)
    tuning_results = pd.concat(all_tuning, ignore_index=True)
    feature_importance = pd.concat(all_feature_importance, ignore_index=True)
    category_importance = pd.concat(all_category_importance, ignore_index=True)
    metric_boot = pd.concat(all_metric_boot, ignore_index=True)
    feature_boot = pd.concat(all_feature_boot, ignore_index=True)
    category_boot = pd.concat(all_category_boot, ignore_index=True)

    metric_ci = percentile_summary(
        metric_boot,
        ["Direction", "Season"],
        ["R2", "RMSE", "MAE", "Bias", "nRMSE_percent"],
    )
    feature_ci = percentile_summary(
        feature_boot,
        ["Direction", "Season", "Feature"],
        ["Relative_importance_percent"],
    )
    category_ci = percentile_summary(
        category_boot,
        ["Direction", "Season", "Category"],
        ["Relative_importance_percent"],
    )

    table_1 = build_main_table(predictions, metric_ci)
    table_1.to_csv(tables_dir / "table_1_xgb_grouped_oof_performance.csv", index=False)

    fold_metrics.to_csv(
        tables_dir / "table_s5_outer_fold_performance.csv", index=False
    )
    tuning_results.to_csv(
        tables_dir / "table_s6_inner_cv_model_selection.csv", index=False
    )
    ranked_importance_table(feature_importance, "Warming").to_csv(
        tables_dir / "table_s7_xgb_shap_rankings_warming.csv", index=False
    )
    ranked_importance_table(feature_importance, "Cooling").to_csv(
        tables_dir / "table_s8_xgb_shap_rankings_cooling.csv", index=False
    )
    category_ci.to_csv(
        tables_dir / "table_s9_category_importance_bootstrap_ci.csv", index=False
    )
    feature_ci.to_csv(
        tables_dir / "table_s10_feature_importance_bootstrap_ci.csv", index=False
    )
    feature_importance.to_csv(
        tables_dir / "xgb_oof_feature_importance.csv", index=False
    )
    category_importance.to_csv(
        tables_dir / "xgb_oof_category_importance.csv", index=False
    )

    predictions.to_csv(
        diagnostics_dir / "all_xgb_oof_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    shap_values.to_csv(
        diagnostics_dir / "all_xgb_oof_shap_values.csv.gz",
        index=False,
        compression="gzip",
    )
    fold_metrics.to_csv(diagnostics_dir / "outer_fold_metrics.csv", index=False)
    tuning_results.to_csv(diagnostics_dir / "inner_cv_results.csv.gz", index=False)

    plot_driver_figure(
        "Warming",
        feature_importance,
        category_importance,
        feature_ci,
        figures_dir / "figure_2_xgb_shap_warming",
    )
    plot_driver_figure(
        "Cooling",
        feature_importance,
        category_importance,
        feature_ci,
        figures_dir / "figure_3_xgb_shap_cooling",
    )
    plot_residuals(
        predictions, figures_dir / "figure_s1_xgb_oof_standardized_residuals"
    )

    print(f"\nSaved manuscript replacement outputs to {output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grouped-by-dam XGBoost evaluation with CSV tables and PNG/PDF figures."
    )
    parser.add_argument("--input", default="data/Temp_Change_Attributes_All.csv")
    parser.add_argument(
        "--output-dir", default="results/xgb_manuscript_replacement"
    )
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-threads", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
