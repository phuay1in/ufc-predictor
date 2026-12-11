# UFC Fight Outcome Predictor

Predicting UFC fight winners from each fighter's history before the fight, built with Python, pandas, NumPy and Matplotlib.

## Highlights

- **Data pipeline** over 8,737 UFC bouts (March 1994 to June 2026, 74 columns): parsing, date handling, and joining fighter biographical data (date of birth for age).
- **Label leak found and removed.** In all 1,229 decisive fights before 2010, the winner is listed in the red corner. This is a data-collection artifact, and it would hand the model the answer. Modeling therefore uses only the **7,352 decisive fights from 2010 on**.
- **Leakage-free history features** per fighter: win rate, win streak, KO and submission win and loss rates, prior fight count, knockdowns, submission attempts, control time per minute, recent form (last 3 fights), layoff length, and age. Each one is computed only from fights before the one being predicted.
- **Automated leakage checks** (`tests/`) rebuild every feature from scratch using only earlier fights and confirm the processed data matches.
- **Baseline:** always picking the majority class (red corner) is right **58.1%** of the time on 2010+ fights. Models are measured against this.

## Project layout

```
data/
  raw/stats_processed_all_bouts.csv   # one row per bout (semicolon-separated)
  raw/raw_fighter_details.csv         # fighter bio data (height, reach, stance, DOB)
  processed/fights_features.csv       # model-ready table: 7,352 rows, red_won label
notebooks/
  01_explore.ipynb    # data audit: corner artifact, baseline, leakage risks
  02_features.ipynb   # per-fighter history features, saves processed CSV
  03_modeling.ipynb   # date-based split and models (in progress)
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

Run the notebooks in order from `notebooks/`, then:

```bash
pytest -q
```

## Next steps

- Date-based train/test split, with the baseline recomputed on the test period (the red win rate drifts over time).
- Logistic regression, random forest, and gradient boosting, compared against the 58.1% baseline.
