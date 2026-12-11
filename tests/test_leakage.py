"""Automated checks on data/processed/fights_features.csv.

The main test rebuilds every per-fighter history feature from the raw bouts
with a deliberately simple loop that can only see fights that happened
*before* the one being described, then checks that the processed file
matches it. If any feature had used the current fight or a later one, the
values would differ.

Run from the project root:  pytest -q
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "stats_processed_all_bouts.csv"
DETAILS = ROOT / "data" / "raw" / "raw_fighter_details.csv"
PROCESSED = ROOT / "data" / "processed" / "fights_features.csv"


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def raw():
    df = pd.read_csv(RAW, sep=";")
    df["event_date"] = pd.to_datetime(df["event_date"], format="%d/%m/%Y")
    # Same ordering as notebooks/02_features: by date, ties keep file order.
    df = df.sort_values("event_date", kind="stable").reset_index(drop=True)
    df["fight_id"] = df.index
    mm_ss = df["time"].str.split(":", expand=True).astype(float)
    df["minutes"] = ((df["round"] - 1) * 300 + mm_ss[0] * 60 + mm_ss[1]) / 60
    return df


@pytest.fixture(scope="module")
def processed():
    return pd.read_csv(PROCESSED, parse_dates=["event_date"])


@pytest.fixture(scope="module")
def dob():
    fd = pd.read_csv(DETAILS)
    fd["key"] = fd["fighter_name"].str.upper().str.strip()
    fd["dob"] = pd.to_datetime(fd["DOB"], format="%b %d, %Y", errors="coerce")
    return fd.drop_duplicates("key").set_index("key")["dob"]


# ------------------------------------------------- independent recomputation

def fighter_history(raw):
    """fighter name -> list of that fighter's fights in chronological order."""
    hist = {}
    for r in raw.itertuples(index=False):
        method = r.method if isinstance(r.method, str) else ""
        ko = "KO" in method  # also matches "TKO"
        sub = "Submission" in method
        for side in ("red", "blue"):
            res = getattr(r, f"{side}_fighter_result")
            hist.setdefault(getattr(r, f"{side}_fighter_name"), []).append({
                "fight_id": r.fight_id,
                "date": r.event_date,
                "won": res == "W",
                "lost": res == "L",
                "ko": ko,
                "sub": sub,
                "minutes": r.minutes,
                "kd": np.nan_to_num(getattr(r, f"{side}_fighter_KD")),
                "sub_att": np.nan_to_num(getattr(r, f"{side}_fighter_sub_att")),
                "ctrl": np.nan_to_num(getattr(r, f"{side}_fighter_ctrl")),
            })
    return hist


def features_from_past(past, date):
    """Features computed ONLY from `past`, the fights before this one."""
    n = len(past)
    f = {"prior_fights": n}
    if n == 0:
        for k in ("win_rate", "ko_win_rate", "sub_win_rate", "ko_loss_rate",
                  "sub_loss_rate", "kd_per_fight", "sub_att_per_fight",
                  "ctrl_per_min", "avg_minutes", "last3_win_rate",
                  "days_since_last"):
            f[k] = np.nan
        f["win_streak"] = 0
        return f

    def mean(fn):
        return sum(fn(p) for p in past) / n

    f["win_rate"] = mean(lambda p: p["won"])
    f["ko_win_rate"] = mean(lambda p: p["won"] and p["ko"])
    f["sub_win_rate"] = mean(lambda p: p["won"] and p["sub"])
    f["ko_loss_rate"] = mean(lambda p: p["lost"] and p["ko"])
    f["sub_loss_rate"] = mean(lambda p: p["lost"] and p["sub"])
    f["kd_per_fight"] = mean(lambda p: p["kd"])
    f["sub_att_per_fight"] = mean(lambda p: p["sub_att"])
    mins = sum(p["minutes"] for p in past)
    f["ctrl_per_min"] = sum(p["ctrl"] for p in past) / mins if mins else np.nan
    f["avg_minutes"] = mins / n

    streak = 0
    for p in reversed(past):
        if not p["won"]:
            break
        streak += 1
    f["win_streak"] = streak

    last3 = past[-3:]
    f["last3_win_rate"] = sum(p["won"] for p in last3) / len(last3)
    f["days_since_last"] = (date - past[-1]["date"]).days
    return f


HISTORY_FEATURES = [
    "prior_fights", "win_rate", "ko_win_rate", "sub_win_rate", "ko_loss_rate",
    "sub_loss_rate", "kd_per_fight", "sub_att_per_fight", "ctrl_per_min",
    "avg_minutes", "win_streak", "last3_win_rate", "days_since_last",
]


@pytest.fixture(scope="module")
def expected(raw, dob):
    """Recomputed features for every 2010+ decisive fight, in processed-file order."""
    hist = fighter_history(raw)
    target = raw[raw["winner"].isin(["red", "blue"]) & (raw["event_date"] >= "2010-01-01")]
    rows = []
    for r in target.itertuples(index=False):
        row = {}
        for side in ("red", "blue"):
            name = getattr(r, f"{side}_fighter_name")
            # Strictly earlier: an earlier date, or the same night but earlier in the card order.
            past = [p for p in hist[name] if p["fight_id"] < r.fight_id]
            assert all(p["date"] <= r.event_date for p in past)
            for k, v in features_from_past(past, r.event_date).items():
                row[f"{side}_{k}"] = v
            born = dob.get(name.upper().strip(), pd.NaT)
            row[f"{side}_age"] = (r.event_date - born).days / 365.25 if pd.notna(born) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- tests

def test_dataset_shape(raw):
    assert raw.shape == (8737, 76)  # 74 raw columns + fight_id + minutes
    assert raw["event_date"].min().year == 1994
    assert raw["event_date"].max().year == 2026


def test_pre2010_corner_artifact(raw):
    """Before 2010 the winner is always listed in red, which would leak the label."""
    dec = raw[raw["winner"].isin(["red", "blue"])]
    pre = dec[dec["event_date"] < "2010-01-01"]
    assert len(pre) == 1229
    assert (pre["winner"] == "red").all()


def test_modeling_set_is_2010_plus_decisive(processed):
    assert len(processed) == 7352
    assert processed["event_date"].min() >= pd.Timestamp("2010-01-01")
    assert set(processed["red_won"].unique()) == {0, 1}


def test_majority_class_baseline(processed):
    baseline = max(processed["red_won"].mean(), 1 - processed["red_won"].mean())
    assert round(baseline, 3) == 0.581


def test_no_outcome_columns_in_features(processed):
    """Columns describing the fight being predicted must not be in the feature file."""
    banned = ["method", "round", "time", "winner", "fight_outcome",
              "red_fighter_result", "blue_fighter_result",
              "red_fighter_KD", "blue_fighter_KD", "red_fighter_ctrl", "blue_fighter_ctrl"]
    assert not set(banned) & set(processed.columns)
    assert not [c for c in processed.columns if c.endswith("_cs")], \
        "_cs career snapshots include future fights"


@pytest.mark.parametrize("feature", HISTORY_FEATURES + ["age"])
def test_features_use_only_earlier_fights(feature, processed, expected):
    """Every history feature matches a recomputation that sees only earlier fights."""
    for side in ("red", "blue"):
        col = f"{side}_{feature}"
        got = processed[col].to_numpy(dtype=float)
        exp = expected[col].to_numpy(dtype=float)
        bad = ~np.isclose(got, exp, rtol=1e-6, atol=1e-6, equal_nan=True)
        assert not bad.any(), (
            f"{col}: {bad.sum()} mismatches, e.g. row {np.argmax(bad)} "
            f"got {got[bad][0]} expected {exp[bad][0]}"
        )


def test_diff_columns_are_red_minus_blue(processed):
    for f in HISTORY_FEATURES + ["age"]:
        diff = processed[f"red_{f}"] - processed[f"blue_{f}"]
        assert np.allclose(processed[f"{f}_diff"], diff, equal_nan=True)


def test_debut_fighters_have_no_history(processed):
    for side in ("red", "blue"):
        debut = processed[f"{side}_prior_fights"] == 0
        assert debut.any()
        assert processed.loc[debut, f"{side}_win_rate"].isna().all()
        assert (processed.loc[debut, f"{side}_win_streak"] == 0).all()
