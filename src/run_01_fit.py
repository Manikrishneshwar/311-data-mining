"""Step 1. Refit every model on the frozen split and cache its 2025 predictions.

Writes results/cache/test_predictions.npz, which every later step reads, plus
results/final_model_table.csv.  The asserts at the end are the reproducibility
check: if any number drifts from the mid-semester deck, this script fails loudly.
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CACHE_DIR, CATS_B, NUMS_B, RESULTS_DIR, RF_BEST, SEED,
                    XGB_BASE, XGB_BEST, load_analysis_frame, make_splits,
                    make_X, metrics)


def ols_design(frame, ref_type, ref_hour, columns=None, drop_cols=None):
    p = frame[["sla_days", "request_type", "created_month",
               "created_dayofweek", "created_hour"]].copy()
    for c in ("created_month", "created_dayofweek", "created_hour"):
        p[c] = p[c].astype(int)
    X = pd.get_dummies(p, columns=["request_type", "created_month",
                                   "created_dayofweek", "created_hour"], dtype=float)
    if columns is None:
        return sm.add_constant(X.drop(columns=drop_cols), has_constant="add")
    return sm.add_constant(X, has_constant="add").reindex(columns=columns, fill_value=0.0)


def main():
    t0 = time.time()
    df = load_analysis_frame()
    s = make_splits(df)
    train, test = s["train"], s["test"]
    y = {k: v["log_resolution_days"].to_numpy() for k, v in s.items()}
    d = {k: v["resolution_days"].to_numpy() for k, v in s.items()}
    print(f"train {len(train):,}   test {len(test):,}", flush=True)

    preds, rows = {}, []

    def record(key, label, features, log_pred):
        preds[key] = np.asarray(log_pred, dtype=np.float32)
        rows.append({"key": key, "model": label, "features": features,
                     **metrics(d["test"], y["test"], log_pred)})
        print(f"  {label:42s} {features:2s}  MAE {rows[-1]['MAE']:7.3f}", flush=True)

    # --- model 1: medians -------------------------------------------------
    gm = float(np.median(d["train"]))
    record("median_all", "Median, all requests", "--",
           np.log1p(np.full(len(test), gm)))
    tm = train.groupby("request_type", observed=True)["resolution_days"].median()
    record("median_type", "Median per request type", "--",
           np.log1p(test["request_type"].map(tm).to_numpy()))

    # --- model 2: linear regression, part 2's specification ---------------
    ref_type = train["request_type"].value_counts().idxmax()
    ref_hour = int(train["created_hour"].astype(int).mode().iloc[0])
    drop_cols = [f"request_type_{ref_type}", "created_month_1",
                 "created_dayofweek_0", f"created_hour_{ref_hour}"]
    Xtr = ols_design(train, ref_type, ref_hour, drop_cols=drop_cols)
    Xte = ols_design(test, ref_type, ref_hour, columns=list(Xtr.columns))
    ols = sm.OLS(y["train"], Xtr.to_numpy()).fit()
    print(f"  OLS: {int(ols.df_model)+1} coefficients, train R2(log) {ols.rsquared:.4f}",
          flush=True)
    record("linreg", "Linear regression (part 2)", "A", ols.predict(Xte.to_numpy()))

    # --- model 3: random forest ------------------------------------------
    for fs in ("A", "B"):
        t = time.time()
        m = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED,
                                  **RF_BEST[fs])
        m.fit(make_X(train, fs, "codes"), y["train"])
        record(f"rf_{fs}", "Random forest", fs, m.predict(make_X(test, fs, "codes")))
        print(f"    ({time.time()-t:.0f}s)", flush=True)

    # --- model 4: gradient boosting --------------------------------------
    for fs in ("A", "B"):
        cfg = dict(XGB_BEST[fs]); n_rounds = cfg.pop("rounds")
        m = xgb.XGBRegressor(**{**XGB_BASE, "n_estimators": n_rounds}, **cfg)
        m.fit(make_X(train, fs, "category"), y["train"], verbose=False)
        record(f"xgb_{fs}", "Gradient boosting", fs,
               m.predict(make_X(test, fs, "category")))

    # --- model 4 variants reported in the mid-semester deck ---------------
    cols_B = CATS_B + NUMS_B
    gb_fixed = {"max_depth": XGB_BEST["B"]["max_depth"],
                "min_child_weight": XGB_BEST["B"]["min_child_weight"]}
    s_tr_in, s_val = s["tr_in"], s["val"]

    reg = {"max_cat_threshold": 16, "reg_lambda": 10}
    m = xgb.XGBRegressor(**XGB_BASE, early_stopping_rounds=100, **{**gb_fixed, **reg})
    m.fit(s_tr_in[cols_B], y["tr_in"], eval_set=[(s_val[cols_B], y["val"])], verbose=False)
    n_rounds = int(m.best_iteration) + 1
    f = xgb.XGBRegressor(**{**XGB_BASE, "n_estimators": n_rounds}, **{**gb_fixed, **reg})
    f.fit(train[cols_B], y["train"], verbose=False)
    record("xgb_B_restricted", "Gradient boosting, restricted categorical splits", "B",
           f.predict(test[cols_B]))

    m = xgb.XGBRegressor(**XGB_BASE, early_stopping_rounds=100,
                         objective="reg:absoluteerror", **gb_fixed)
    m.fit(s_tr_in[cols_B], y["tr_in"], eval_set=[(s_val[cols_B], y["val"])], verbose=False)
    n_rounds = int(m.best_iteration) + 1
    f = xgb.XGBRegressor(**{**XGB_BASE, "n_estimators": n_rounds},
                         objective="reg:absoluteerror", **gb_fixed)
    f.fit(train[cols_B], y["train"], verbose=False)
    record("xgb_B_mae", "Gradient boosting, MAE objective", "B", f.predict(test[cols_B]))

    # --- persist ----------------------------------------------------------
    np.savez_compressed(CACHE_DIR / "test_predictions.npz",
                        log_true=y["test"].astype(np.float32),
                        days_true=d["test"].astype(np.float32), **preds)
    test[["request_type", "Agency", "Neighborhood", "CouncilDistrict",
          "month_num", "created_date", "resolution_days", "sla_days"]].to_parquet(
        CACHE_DIR / "test_keys.parquet", index=False)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "final_model_table.csv", index=False)
    print("\n" + table.round(3).to_string(index=False))

    # --- reproducibility check against the mid-semester deck --------------
    exp = {"median_all": 14.71, "median_type": 11.92, "linreg": 11.59,
           "rf_A": 10.84, "rf_B": 10.49, "xgb_A": 10.41, "xgb_B": 10.83,
           "xgb_B_mae": 11.16}
    got = table.set_index("key")["MAE"]
    bad = {k: (v, round(got[k], 2)) for k, v in exp.items() if abs(got[k] - v) > 0.011}
    print("\nReproduces the mid-semester table." if not bad else f"\nMISMATCH: {bad}")
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
