# Drivers of dam-induced thermal changes in rivers

Code of the XGBoost analysis and SHAP plotting workflow
It covers the Python XGBoost component, not Landsat data processing.

## Contents

| Script | Purpose |
| --- | --- |
| `scripts/DamTempDiff_XGB_TemporalAttribution.py` | Primary within-dam temporal evaluation, held-out TreeSHAP, annual/seasonal tables, bootstrap intervals, and figures |
| `scripts/BuildTemporalXGBSHAPSummaryFigures.py` | Additional annual bar/violin and dependence figures from the temporal results |
| `scripts/DamTempDiff_XGB_ManuscriptReplacement.py` | Shared preprocessing/statistical functions and a separate nested, grouped-dam evaluation workflow |
| `scripts/Fig7_DamTemp_SHAP_Dependence.py` | Plotting helper imported by the temporal figure builder; its standalone CLI targets older outputs |
| `scripts/fig7_shap_common.py` | Shared figure labels, units, and helpers |

## Environment

The dependency versions in `requirements.txt` were captured from the environment
used for release verification (Python 3.14.3).

Run all commands from the extracted package directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Input

Place the separately provided file at `data/Temp_Change_Attributes_All.csv` (create
the `data` directory first). Preserve the original columns, values, and row order.
The canonical local input used for verification has 15,579 rows and 39 columns.

Required columns are the 34 predictors defined in `VARIABLE_CATEGORIES` in
`DamTempDiff_XGB_ManuscriptReplacement.py`, plus `Date`, `Assgn_dam`, `Temp_Diff`,
and `Sig_05`. `Date` must be parseable as a date, `Month` is 1–12, `Temp_Diff` is
the signed temperature difference in degrees Celsius, and the included
significance label is exactly `Significant`.

The loader retains significant profiles, drops rows with missing values across
**all input columns**, and excludes zero temperature differences. It checks for
the canonical 10,386 profiles from 268 dams. This is a manuscript reproduction
workflow. Keep original NID predictor units in the input; the summary plotting script applies metric
conversions for display only.

## Reproduce the primary analysis

```bash
.venv/bin/python scripts/DamTempDiff_XGB_TemporalAttribution.py --n-threads 2
.venv/bin/python scripts/BuildTemporalXGBSHAPSummaryFigures.py
```

The first command fits separate warming/cooling models for annual and four
seasonal scopes. Within each dam and scope, the latest 20% of observations
(rounded up, at least one) are held out when at least two observations exist.
Single-observation dams contribute only to training. Preprocessing is fitted on
training rows. The fixed regularized XGBoost configuration uses random seed 42;
TreeSHAP is computed on held-out rows, with 1,000 dam-cluster bootstrap replicates
for uncertainty. These results evaluate later observations at monitored dams;
they do not measure transfer to unseen dams or establish causal effects.


## Release verification

The complete primary temporal workflow was run locally for all ten scopes with
1,000 bootstrap replicates and two threads. Verification used the existing environment and separately held
input data.

