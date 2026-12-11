# UFC Fight Outcome Predictor

Predicting UFC fight winners from each fighter's history before the fight, built with Python, pandas, NumPy and Matplotlib.

## Highlights

- **Data pipeline** over 8,737 UFC bouts (March 1994 to June 2026, 74 columns): parsing, date handling, and joining fighter biographical data (date of birth for age).
- **Label leak found and removed.** In all 1,229 decisive fights before 2010, the winner is listed in the red corner. This is a data-collection artifact, and it would hand the model the answer. Modeling therefore uses only the **7,352 decisive fights from 2010 on**.
- **Leakage-free history features** per fighter: win rate, win streak, KO and submission win and loss rates, prior fight count, knockdowns, submission attempts, control time per minute, recent form (last 3 fights), layoff length, and age. Each one is computed only from fights before the one being predicted.
- **Automated leakage checks** (`tests/`) rebuild every feature from scratch using only earlier fights and confirm the processed data matches.
- **Baseline:** always picking the majority class (red corner) is right **58.1%** of the time on 2010+ fights, and 55.2% on the 2024+ test period. Models are measured against the baseline for the same period.
- **Result:** the model chosen on validation (random forest) reaches **59.5%** test accuracy against a 55.2% baseline, and log loss of 0.658 against 0.690.

## Data

[UFC-DataLab](https://github.com/komaksym/UFC-DataLab) by komaksym (MIT License), scraped from [ufcstats.com](http://ufcstats.com). Files used:

- `stats_processed_all_bouts.csv`: one row per bout (`;` separator, dates as dd/mm/yyyy).
- `raw_fighter_details.csv`: fighter profiles, used for date of birth.

Not used: `stats_processed.csv`, because its winner/loser columns give away the label. Also not used: the scorecard files and the merged file.

## Results

Split by date: train before 2022 (5,057 fights), validation 2022–23 (1,010), test 2024+ (1,285). The model was chosen by validation log loss, refit on train + validation, and scored on test once.

| Model (test, 2024+) | Features | Accuracy | Log loss |
|---|---|---|---|
| Baseline (always red) | – | 0.552 | 0.690 |
| **Random forest (chosen on validation)** | all | **0.595** | **0.658** |
| Logistic regression | all | 0.612 | 0.654 |
| XGBoost | all | 0.595 | 0.661 |
| Gradient boosting | all | 0.581 | 0.676 |
| Logistic regression | no profile | 0.591 | 0.659 |
| Random forest | no profile | 0.590 | 0.666 |
| XGBoost | no profile | 0.598 | 0.663 |
| Gradient boosting | no profile | 0.571 | 0.682 |

- Random forest and XGBoost were nearly tied on validation (log loss 0.651 vs 0.654). Random forest was chosen by that rule.
- Every model beats the baseline. The chosen model is about 4 points better on accuracy and clearly better on log loss.
- The standard error of test accuracy is about 1.4 points, so differences between models are mostly noise. Logistic regression scoring highest on test is not a reason to switch, since that would be choosing by test results.
- "Profile" means height, reach, and age. Those profiles were scraped after careers ended, so this feature set is treated with caution.

## What the model learned

From `04_analysis` (2024+ test set):

- **Calibrated probabilities.** The Brier score is 0.233, against 0.249 for the baseline. When the model is 65%+ confident it is right 74% of the time. Below 55% it is a coin flip.
- **Top features (SHAP):** age difference and each fighter's age, then win rate, KO loss rate, control time, layoff length and win streak. Younger fighters and better records push predictions toward a win.
- **Missing age doesn't carry over.** Date of birth is missing for 4–6% of fighters before 2024 but for 24–32% in the test set. In training, a missing age went with the other corner winning more often. In test it didn't. Accuracy is 60.5% on fights with complete age data and 58.1% where age is missing. Both are above their baselines (55.4% and 54.9%).
- **Biggest misses** are mostly fights where one fighter has 0–3 prior UFC fights, plus genuine upsets between veterans.

![Calibration](reports/figures/calibration.png)
![SHAP importance](reports/figures/shap_importance.png)

## Limitations

- Fighters are matched by name only, so two fighters with the same name would have their histories merged.
- Profile data (height, reach, date of birth) is a single snapshot, not the value at fight time, and its coverage is much lower for recent fighters. That hurts the age features exactly where the model is used.
- Corner assignment carries some information on its own (red is usually the more established fighter), so part of the gain over the baseline is easy signal.

## Project layout

```
data/
  raw/stats_processed_all_bouts.csv   # one row per bout (semicolon-separated)
  raw/raw_fighter_details.csv         # fighter bio data (height, reach, stance, DOB)
  processed/fights_features.csv       # model-ready table: 7,352 rows, red_won label
notebooks/
  01_explore.ipynb    # data audit: corner artifact, baseline, leakage risks
  02_features.ipynb   # per-fighter history features, saves processed CSV
  03_modeling.ipynb   # date-based split, baseline, LogReg / RF / gradient boosting / XGBoost
  04_analysis.ipynb   # calibration, SHAP, biggest misses, missing-age check
reports/              # result tables, SHAP importance, biggest misses
  figures/            # calibration and SHAP plots
tests/
  test_leakage.py     # automated no-leakage and data checks
```

## How leakage is prevented

| Risk | Handling |
|---|---|
| Winner always red before 2010 | Drop pre-2010 fights from the modeling set. Their results still feed fighters' history. |
| `_cs` career-stat columns | One snapshot per fighter that includes future fights, so they are never used. |
| Fight-result columns (method, round, KD, ctrl, ...) | Used only as history from **earlier** fights, never for the fight being predicted. |
| Missing height and reach | Missingness tracks era and career length (profiles were scraped later), so values are imputed without missing-value flags. |
| Time | Train and test are split by date, not at random. |

`tests/test_leakage.py` enforces this. It uses a deliberately simple loop that, for each fight, can only see that fighter's earlier fights, and requires every history feature in the processed file to match it. If any feature had been computed with the current or a later fight, the test would fail. An injected leak (win rate that includes the current result) fails on 6,465 rows.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

Run the notebooks in order from `notebooks/`, then:

```bash
pytest -q
```

## Next steps

- Fill in missing dates of birth from another source, or rely on features that don't need profiles.
- Elo ratings, opponent-adjusted stats, and pre-UFC records for debut fighters.
- A random red/blue swap experiment to measure how much the model relies on corner assignment.
