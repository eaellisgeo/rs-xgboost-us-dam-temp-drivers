"""Primary attribution analysis using later observations from the same dams.
Attention!!! It must not be described as generalization to unseen dams.

This complements the grouped-new-dam analysis in
``DamTempDiff_XGB_ManuscriptReplacement.py``, which is designed for unseen dams. 
The temporal analysis is appropriate for the manuscript's attribution estimand: 
explaining variation across the monitored dams.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(os.getcwd(), ".cache"))

import numpy as np
import pandas as pd
import shap

from DamTempDiff_XGB_ManuscriptReplacement import (
    DATE,
    DIRECTIONS,
    FEATURES,
    GROUP,
    SEASONS,
    TARGET,
    aggregate_shap_to_raw,
    bootstrap_scope,
    build_preprocessor,
    candidate_grid,
    importance_from_shap,
    load_analysis_data,
    metric_values,
    percentile_summary,
    plot_driver_figure,
    plot_residuals,
    ranked_importance_table,
    scope_frame,
    transformed_to_raw_map,
)
from xgboost import XGBRegressor


def within_dam_future_split(
    frame: pd.DataFrame, test_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the latest fraction of observations within every eligible dam."""
    train_indices: list[int] = []
    test_indices: list[int] = []
    for _, group in frame.groupby(GROUP, sort=False):
        ordered = group.sort_values([DATE]).index.to_numpy()
        if len(ordered) < 2:
            # A one-observation dam cannot support a within-dam temporal test.
            train_indices.extend(ordered.tolist())
            continue
        n_test = max(1, int(np.ceil(len(ordered) * test_fraction)))
        n_test = min(n_test, len(ordered) - 1)
        train_indices.extend(ordered[:-n_test].tolist())
        test_indices.extend(ordered[-n_test:].tolist())
    if not test_indices:
        raise ValueError("Temporal split produced no evaluation observations.")
    return np.asarray(train_indices), np.asarray(test_indices)


def fit_temporal_scope(
    frame: pd.DataFrame,
    direction: str,
    season: str,
    params: dict,
    test_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train_idx, test_idx = within_dam_future_split(frame, test_fraction)
    train = frame.loc[train_idx].copy()
    test = frame.loc[test_idx].copy()

    preprocessor = build_preprocessor()
    x_train = preprocessor.fit_transform(train.loc[:, FEATURES])
    x_test = preprocessor.transform(test.loc[:, FEATURES])
    model = XGBRegressor(**params)
    model.fit(x_train, train[TARGET].to_numpy())
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    explanation = shap.TreeExplainer(model)(x_test, check_additivity=False)
    raw_shap = aggregate_shap_to_raw(
        np.asarray(explanation.values), transformed_to_raw_map(preprocessor)
    )
    base = np.asarray(explanation.base_values, dtype=float).reshape(-1)
    reconstructed = base + raw_shap.loc[:, FEATURES].sum(axis=1).to_numpy()
    max_error = float(np.max(np.abs(reconstructed - test_pred)))
    if max_error > 1e-4:
        raise RuntimeError(
            f"{direction}/{season}: grouped SHAP additivity error {max_error:.3g}."
        )

    raw_shap.index = test.index
    raw_shap.insert(0, GROUP, test[GROUP].to_numpy())
    raw_shap.insert(0, "Row_index", test.index)
    raw_shap.insert(0, "Season", season)
    raw_shap.insert(0, "Direction", direction)

    predictions = pd.DataFrame(
        {
            "Direction": direction,
            "Season": season,
            "Row_index": test.index,
            GROUP: test[GROUP].to_numpy(),
            DATE: test[DATE].dt.strftime("%Y-%m-%d").to_numpy(),
            "Observed": test[TARGET].to_numpy(),
            "Predicted": test_pred,
        }
    )
    predictions["Residual_pred_minus_obs"] = (
        predictions["Predicted"] - predictions["Observed"]
    )
    predictions["Residual_obs_minus_pred"] = (
        -predictions["Residual_pred_minus_obs"]
    )

    summary = {
        "Direction": direction,
        "Season": season,
        "Total_profiles": len(frame),
        "Total_dams": frame[GROUP].nunique(),
        "Training_profiles": len(train),
        "Training_dams": train[GROUP].nunique(),
        "Evaluation_profiles": len(test),
        "Evaluation_dams": test[GROUP].nunique(),
        **{f"Train_{k}": v for k, v in metric_values(train[TARGET], train_pred).items()},
        **metric_values(test[TARGET], test_pred),
    }
    return predictions, raw_shap, summary


def main_table(
    summaries: pd.DataFrame, metric_ci: pd.DataFrame
) -> pd.DataFrame:
    return summaries.merge(metric_ci, on=["Direction", "Season"], how="left")


def run(args: argparse.Namespace) -> None:
    output = Path(args.output_dir)
    tables = output / "tables"
    figures = output / "figures"
    diagnostics = output / "diagnostics"
    for directory in (output, tables, figures, diagnostics):
        directory.mkdir(parents=True, exist_ok=True)

    df = load_analysis_data(args.input)
    selected = next(
        candidate
        for candidate in candidate_grid(args.random_state, args.n_threads)
        if candidate.name == "regularized_d4"
    )

    predictions_parts = []
    shap_parts = []
    summaries = []
    feature_parts = []
    category_parts = []
    metric_boot_parts = []
    feature_boot_parts = []
    category_boot_parts = []

    for direction in DIRECTIONS:
        for season in SEASONS:
            frame = scope_frame(df, direction, season)
            print(
                f"[{direction}/{season}] {len(frame):,} profiles, "
                f"{frame[GROUP].nunique()} dams",
                flush=True,
            )
            predictions, shap_values, summary = fit_temporal_scope(
                frame,
                direction,
                season,
                selected.params,
                args.test_fraction,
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
            predictions_parts.append(predictions)
            shap_parts.append(shap_values)
            summaries.append(summary)
            feature_parts.append(feature_imp)
            category_parts.append(category_imp)
            metric_boot_parts.append(metric_boot)
            feature_boot_parts.append(feature_boot)
            category_boot_parts.append(category_boot)

    predictions = pd.concat(predictions_parts, ignore_index=True)
    shap_values = pd.concat(shap_parts, ignore_index=True)
    summaries_df = pd.DataFrame(summaries)
    feature_importance = pd.concat(feature_parts, ignore_index=True)
    category_importance = pd.concat(category_parts, ignore_index=True)
    metric_boot = pd.concat(metric_boot_parts, ignore_index=True)
    feature_boot = pd.concat(feature_boot_parts, ignore_index=True)
    category_boot = pd.concat(category_boot_parts, ignore_index=True)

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
    table_1 = main_table(summaries_df, metric_ci)

    table_1.to_csv(tables / "table_1_temporal_attribution_performance.csv", index=False)
    summaries_df.to_csv(
        tables / "table_s5_temporal_train_test_performance.csv", index=False
    )
    ranked_importance_table(feature_importance, "Warming").to_csv(
        tables / "table_s7_temporal_shap_rankings_warming.csv", index=False
    )
    ranked_importance_table(feature_importance, "Cooling").to_csv(
        tables / "table_s8_temporal_shap_rankings_cooling.csv", index=False
    )
    category_ci.to_csv(
        tables / "table_s9_temporal_category_importance_ci.csv", index=False
    )
    feature_ci.to_csv(
        tables / "table_s10_temporal_feature_importance_ci.csv", index=False
    )
    feature_importance.to_csv(tables / "temporal_feature_importance.csv", index=False)
    category_importance.to_csv(
        tables / "temporal_category_importance.csv", index=False
    )
    predictions.to_csv(
        diagnostics / "all_temporal_holdout_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    shap_values.to_csv(
        diagnostics / "all_temporal_holdout_shap_values.csv.gz",
        index=False,
        compression="gzip",
    )

    plot_driver_figure(
        "Warming",
        feature_importance,
        category_importance,
        feature_ci,
        figures / "figure_2_temporal_xgb_shap_warming",
    )
    plot_driver_figure(
        "Cooling",
        feature_importance,
        category_importance,
        feature_ci,
        figures / "figure_3_temporal_xgb_shap_cooling",
    )
    plot_residuals(
        predictions,
        figures / "figure_s1_temporal_xgb_standardized_residuals",
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Within-dam temporal XGBoost attribution analysis."
    )
    parser.add_argument("--input", default="data/Temp_Change_Attributes_All.csv")
    parser.add_argument(
        "--output-dir", default="results/xgb_manuscript_attribution_temporal"
    )
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-threads", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
