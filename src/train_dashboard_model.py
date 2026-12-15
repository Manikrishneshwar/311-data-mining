"""Fit the dashboard estimator and save it.

Same boosting settings as the reported set A model, plus council district.
Neighborhood and coordinates are left out: on this model a neighborhood
makes the estimate worse than a council district, and a free-typed address
is not a closed list. The target is log(1 + days).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import XGB_BASE, XGB_BEST, load_analysis_frame, make_X, make_splits

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


def with_district(frame):
    X = make_X(frame, "A", "category")
    X.insert(4, "CouncilDistrict", frame["CouncilDistrict"].astype(str).astype("category"))
    return X


def main():
    df = load_analysis_frame()
    splits = make_splits(df)
    train, tr_in, val = splits["train"], splits["tr_in"], splits["val"]
    y_train = train["log_resolution_days"].to_numpy()
    X_train = with_district(train)

    fixed = {"max_depth": XGB_BEST["A"]["max_depth"],
             "min_child_weight": XGB_BEST["A"]["min_child_weight"]}
    probe = xgb.XGBRegressor(**XGB_BASE, early_stopping_rounds=100, **fixed)
    probe.fit(with_district(tr_in), tr_in["log_resolution_days"].to_numpy(),
              eval_set=[(with_district(val), val["log_resolution_days"].to_numpy())],
              verbose=False)
    n_rounds = int(probe.best_iteration) + 1

    model = xgb.XGBRegressor(**{**XGB_BASE, "n_estimators": n_rounds}, **fixed)
    model.fit(X_train, y_train, verbose=False)
    model.save_model(OUT / "xgb_set_a.json")

    categories = {c: [str(v) for v in X_train[c].cat.categories]
                  for c in X_train.columns if str(X_train[c].dtype) == "category"}
    districts = sorted((d for d in categories["CouncilDistrict"] if d.isdigit()), key=int)
    counts = pd.crosstab(train["request_type"].astype(str), train["CouncilDistrict"].astype(str))
    counts = counts.reindex(columns=districts, fill_value=0)
    shares = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    meta = {
        "feature_order": list(X_train.columns),
        "categories": categories,
        "districts": districts,
        "district_share": {
            request: {d: round(float(shares.loc[request, d]), 6) for d in districts}
            for request in shares.index
        },
        "weekdays": WEEKDAYS,
        "months": MONTHS,
        "request_types": sorted(categories["request_type"]),
    }
    (OUT / "dashboard_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    blank = X_train.iloc[:1].copy()
    blank["CouncilDistrict"] = pd.Categorical([pd.NA], categories=categories["CouncilDistrict"])
    named = X_train.iloc[:1].copy()
    named["CouncilDistrict"] = pd.Categorical(["1"], categories=categories["CouncilDistrict"])
    print(f"saved rounds {n_rounds} districts {districts}")
    print("blank", round(float(np.expm1(model.predict(blank)[0])), 2),
          "district 1", round(float(np.expm1(model.predict(named)[0])), 2))


if __name__ == "__main__":
    main()
