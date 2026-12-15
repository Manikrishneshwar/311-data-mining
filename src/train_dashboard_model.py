"""Fit the best reported model and save it for the Streamlit dashboard.

Best 2025 score: gradient boosting on set A (deadline, request type, month,
weekday, hour), 222 rounds. Same rows and settings as src/run_01_fit.py.
The target is log(1 + days). The app converts predictions back to days.
"""
import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import XGB_BASE, XGB_BEST, load_analysis_frame, make_X, make_splits

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


def main():
    df = load_analysis_frame()
    train = make_splits(df)["train"]
    y = train["log_resolution_days"].to_numpy()
    X = make_X(train, "A", "category")

    cfg = dict(XGB_BEST["A"])
    n_rounds = cfg.pop("rounds")
    model = xgb.XGBRegressor(**{**XGB_BASE, "n_estimators": n_rounds}, **cfg)
    model.fit(X, y, verbose=False)

    model.save_model(OUT / "xgb_set_a.json")

    medians = (train.groupby("request_type", observed=True)["resolution_days"]
               .median().round(2))
    categories = {c: [str(v) for v in X[c].cat.categories] for c in X.columns if str(X[c].dtype) == "category"}
    meta = {
        "model_name": "Gradient boosting, set A",
        "test_mae_days": 10.41,
        "n_rounds": n_rounds,
        "feature_order": list(X.columns),
        "categories": categories,
        "weekdays": WEEKDAYS,
        "months": MONTHS,
        "type_median_days": {str(k): float(v) for k, v in medians.items()},
        "n_train": int(len(train)),
    }
    (OUT / "dashboard_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    sample = np.expm1(model.predict(X.iloc[:1]))
    print(f"saved {OUT / 'xgb_set_a.json'}")
    print(f"types {len(meta['type_median_days'])} train {meta['n_train']} sample_days {float(sample[0]):.2f}")


if __name__ == "__main__":
    main()
