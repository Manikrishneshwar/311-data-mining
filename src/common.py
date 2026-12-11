"""Shared data, split, feature-set and model definitions for the final analysis.

Every constant here is copied from notebooks/03_tree_models.ipynb so that the
final-report analyses run on exactly the rows, split and tuned settings that the
mid-semester results were produced with.  Nothing in this module re-tunes
anything; the tuned values are recorded as literals and asserted against the
mid-semester numbers in run_01_fit.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
FIG_DIR = ROOT / "figures"
for _d in (RESULTS_DIR, CACHE_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- held identical to parts 2 and 3 -------------------------------------
SLA_MAX = 120
MIN_TYPE_N = 200
SEED = 311
VALID_START_MONTH = 10          # Oct-Dec 2024 was the mid-semester validation quarter

CATS_A = ["request_type", "created_month", "created_dayofweek", "created_hour"]
NUMS_A = ["sla_days"]
CATS_B = CATS_A + ["Agency", "MethodReceived", "Neighborhood", "CouncilDistrict"]
NUMS_B = NUMS_A + ["Latitude", "Longitude", "has_valid_coords"]
FEATURE_SETS = {"A": (CATS_A, NUMS_A), "B": (CATS_B, NUMS_B)}

# Tuned on Jan-Sep 2024, selected on Oct-Dec 2024 (notebook 03, cells 13 and 16).
RF_BEST = {
    "A": {"max_features": "sqrt", "min_samples_leaf": 5},
    "B": {"max_features": 0.5, "min_samples_leaf": 20},
}
XGB_BASE = dict(learning_rate=0.05, n_estimators=3000, tree_method="hist",
                enable_categorical=True, max_cat_to_onehot=1,
                random_state=SEED, n_jobs=-1)
XGB_BEST = {
    "A": {"max_depth": 6, "min_child_weight": 20, "rounds": 222},
    "B": {"max_depth": 6, "min_child_weight": 20, "rounds": 247},
}

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_analysis_frame():
    """The 923,522 rows every model in this project is fit and scored on."""
    df = pd.read_parquet(PROCESSED_DIR / "311_clean_2024_2025.parquet")
    df = df[df["sla_days"].between(0, SLA_MAX)].copy()

    is_2024 = df["source_year"] == 2024
    type_counts = df.loc[is_2024, "SRType"].value_counts()
    common = set(type_counts[type_counts >= MIN_TYPE_N].index)
    df["request_type"] = np.where(df["SRType"].isin(common),
                                  df["SRType"].astype(str), "Other")
    df["month_num"] = df["created_month"].astype(int)
    df["created_date"] = df["CreatedDate"].dt.normalize()

    # One shared categorical encoding across train and test.
    for c in CATS_B:
        df[c] = df[c].astype(str).astype("category")
    df["has_valid_coords"] = df["has_valid_coords"].astype(int)

    assert len(df) == 923_522, len(df)
    assert int(is_2024.sum()) == 489_223
    assert len(common) == 138
    return df.reset_index(drop=True)


def make_splits(df):
    train = df[df["source_year"] == 2024]
    test = df[df["source_year"] == 2025]
    tr_in = train[train["month_num"] < VALID_START_MONTH]
    val = train[train["month_num"] >= VALID_START_MONTH]
    return {"tr_in": tr_in, "val": val, "train": train, "test": test}


def make_X(frame, fs, encoding):
    """encoding='category' for XGBoost native handling, 'codes' for integer codes."""
    cats, nums = FEATURE_SETS[fs]
    X = frame[cats + nums].copy()
    if encoding == "codes":
        for c in cats:
            X[c] = X[c].cat.codes.astype(np.int32)
    return X


def metrics(days_true, log_true, log_pred):
    """Part 2's metric set: MAE/RMSE/R2 in days (via expm1), plus R2 on the log scale."""
    days_true = np.asarray(days_true, dtype=float)
    log_true = np.asarray(log_true, dtype=float)
    days_pred = np.expm1(log_pred)
    e_days = days_true - days_pred
    e_log = log_true - log_pred
    return {
        "MAE": float(np.mean(np.abs(e_days))),
        "RMSE": float(np.sqrt(np.mean(e_days ** 2))),
        "R2": float(1 - (e_days ** 2).sum() / ((days_true - days_true.mean()) ** 2).sum()),
        "R2_log": float(1 - (e_log ** 2).sum() / ((log_true - log_true.mean()) ** 2).sum()),
    }


def abs_err_days(days_true, log_pred):
    """Per-row absolute error in days -- the atom every bootstrap below resamples."""
    return np.abs(np.asarray(days_true, dtype=float) - np.expm1(log_pred))


# --- three-year extension (step 8) ---------------------------------------
# 2023 was downloaded from the Open Baltimore ArcGIS API (src/fetch_2023.py)
# and put through the identical notebook-01 funnel (src/clean_2023.py), so a
# 2023 frame is comparable to the 2024/2025 one row-definition for
# row-definition.  Only the loader below is new; no constant above changes.
YEAR_FILES = {
    2023: "311_clean_2023.parquet",
    2024: "311_clean_2024_2025.parquet",
    2025: "311_clean_2024_2025.parquet",
}


def load_years_frame(years, vocab_years):
    """Analysis frame for an arbitrary set of years.

    ``years``       which source_year values to include.
    ``vocab_years`` which years define the request-type vocabulary.  This must
                    be the *training* years only: letting a later year decide
                    which types are "common" would leak future information
                    into the features, which is exactly what the time-based
                    split is designed to prevent.

    Everything else -- the sla_days filter, the MIN_TYPE_N threshold, the
    "Other" collapse, the shared categorical encoding, has_valid_coords as an
    int -- is identical to load_analysis_frame().
    """
    years = sorted(set(years))
    frames = []
    for path in dict.fromkeys(YEAR_FILES[y] for y in years):
        frames.append(pd.read_parquet(PROCESSED_DIR / path))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["source_year"].isin(years)]
    df = df[df["sla_days"].between(0, SLA_MAX)].copy()

    in_vocab_years = df["source_year"].isin(vocab_years)
    type_counts = df.loc[in_vocab_years, "SRType"].value_counts()
    common = set(type_counts[type_counts >= MIN_TYPE_N].index)
    df["request_type"] = np.where(df["SRType"].isin(common),
                                  df["SRType"].astype(str), "Other")
    df["month_num"] = df["created_month"].astype(int)
    df["created_date"] = df["CreatedDate"].dt.normalize()
    df["year_month"] = df["CreatedDate"].dt.to_period("M").astype(str)

    for c in CATS_B:
        df[c] = df[c].astype(str).astype("category")
    df["has_valid_coords"] = df["has_valid_coords"].astype(int)

    return df.reset_index(drop=True), sorted(common)
