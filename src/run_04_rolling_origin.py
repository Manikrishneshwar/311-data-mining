"""Step 4. Can any validation scheme built from 2024 alone rank the 2025 outcome?

The mid-semester deck reported that its validation quarter (Oct-Dec 2024) ranked
model choices backwards against the 2025 test year, four separate times, and
proposed "rolling origin" as the fix.  This script tests that proposal instead of
assuming it.

Design.  Seven configurations whose 2025 test MAE is already known are re-fit
under each candidate validation scheme, which uses 2024 rows only.  Each scheme
produces a ranking of the seven.  The scheme is then scored by how well its
ranking agrees with the true 2025 ranking (Spearman rho, and whether it picks
the true winner).  A scheme that cannot do this is not usable for model
selection, whatever its intuitive appeal.
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CATS_A, CATS_B, NUMS_A, NUMS_B, RESULTS_DIR, RF_BEST, SEED,
                    XGB_BASE, XGB_BEST, load_analysis_frame, make_splits, metrics)

COLS_A, COLS_B = CATS_A + NUMS_A, CATS_B + NUMS_B
GB_FIXED = {"max_depth": 6, "min_child_weight": 20}

CONFIGS = {
    "XGB A":              ("xgb", COLS_A, {}),
    "XGB B":              ("xgb", COLS_B, {}),
    "XGB B, cat16 L10":   ("xgb", COLS_B, {"max_cat_threshold": 16, "reg_lambda": 10}),
    "XGB B, cat8 L50":    ("xgb", COLS_B, {"max_cat_threshold": 8, "reg_lambda": 50,
                                           "min_child_weight": 100}),
    "XGB B, MAE obj":     ("xgb", COLS_B, {"objective": "reg:absoluteerror"}),
    "RF A":               ("rf",  COLS_A, RF_BEST["A"]),
    "RF B":               ("rf",  COLS_B, RF_BEST["B"]),
}

# train months -> validate months, all inside 2024.  gap = months skipped between.
SCHEMES = {
    "mid-semester: Jan-Sep -> Oct-Dec (gap 0)":      [((1, 9),  (10, 12))],
    "3-month gap: Jan-Jun -> Oct-Dec":               [((1, 6),  (10, 12))],
    "6-month gap: Jan-Mar -> Oct-Dec":               [((1, 3),  (10, 12))],
    "rolling origin, 3 folds, no gap":               [((1, 3), (4, 6)), ((1, 6), (7, 9)),
                                                      ((1, 9), (10, 12))],
    "rolling origin, 2 folds, 3-month embargo":      [((1, 3), (7, 9)), ((1, 6), (10, 12))],
}


def codes(frame, cols):
    X = frame[cols].copy()
    for c in cols:
        if str(X[c].dtype) == "category":
            X[c] = X[c].cat.codes.astype(np.int32)
    return X


def fit_score(kind, cols, params, tr, va, dv, yv, n_rounds=None):
    ytr = tr["log_resolution_days"].to_numpy()
    if kind == "xgb":
        p = {**GB_FIXED, **params}
        if n_rounds is None:
            m = xgb.XGBRegressor(**XGB_BASE, early_stopping_rounds=100, **p)
            m.fit(tr[cols], ytr, eval_set=[(va[cols], yv)], verbose=False)
            return metrics(dv, yv, m.predict(va[cols]))["MAE"], int(m.best_iteration) + 1
        m = xgb.XGBRegressor(**{**XGB_BASE, "n_estimators": n_rounds}, **p)
        m.fit(tr[cols], ytr, verbose=False)
        return metrics(dv, yv, m.predict(va[cols]))["MAE"], n_rounds
    m = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED, **params)
    m.fit(codes(tr, cols), ytr)
    return metrics(dv, yv, m.predict(codes(va, cols)))["MAE"], None


def main():
    df = load_analysis_frame()
    s = make_splits(df)
    train, test = s["train"], s["test"]
    d_test = test["resolution_days"].to_numpy()
    y_test = test["log_resolution_days"].to_numpy()

    # --- ground truth: 2025 MAE for each configuration, trained on all of 2024
    print("Ground truth: fit on all of 2024, scored once on 2025", flush=True)
    truth = {}
    for name, (kind, cols, params) in CONFIGS.items():
        t = time.time()
        if kind == "xgb":
            _, n_rounds = fit_score(kind, cols, params, s["tr_in"], s["val"],
                                    s["val"]["resolution_days"].to_numpy(),
                                    s["val"]["log_resolution_days"].to_numpy())
            mae, _ = fit_score(kind, cols, params, train, test, d_test, y_test,
                               n_rounds=n_rounds)
        else:
            mae, _ = fit_score(kind, cols, params, train, test, d_test, y_test)
        truth[name] = mae
        print(f"  {name:22s} test MAE {mae:7.3f}   ({time.time()-t:.0f}s)", flush=True)

    truth_s = pd.Series(truth).sort_values()
    true_winner = truth_s.index[0]
    print(f"\nTrue 2025 winner: {true_winner} ({truth_s.iloc[0]:.3f} days)\n")

    # --- each candidate validation scheme ---------------------------------
    rows, rank_rows = [], []
    for sname, folds in SCHEMES.items():
        print(f"{sname}", flush=True)
        per_cfg = {}
        for name, (kind, cols, params) in CONFIGS.items():
            fold_maes = []
            for (t0, t1), (v0, v1) in folds:
                tr = train[train.month_num.between(t0, t1)]
                va = train[train.month_num.between(v0, v1)]
                mae, _ = fit_score(kind, cols, params, tr, va,
                                   va["resolution_days"].to_numpy(),
                                   va["log_resolution_days"].to_numpy())
                fold_maes.append(mae)
            per_cfg[name] = float(np.mean(fold_maes))
            rows.append({"scheme": sname, "config": name,
                         "valid_MAE": per_cfg[name], "test_MAE_2025": truth[name],
                         "n_folds": len(folds)})
        v = pd.Series(per_cfg)
        rho = stats.spearmanr(v.reindex(truth_s.index), truth_s).statistic
        picked = v.idxmin()
        regret = truth[picked] - truth_s.iloc[0]
        rank_rows.append({"scheme": sname, "spearman_rho_vs_2025": rho,
                          "picked": picked, "picked_test_MAE": truth[picked],
                          "best_possible_test_MAE": float(truth_s.iloc[0]),
                          "regret_days": regret, "picked_the_winner": picked == true_winner})
        print(f"   -> picks {picked!r}  (2025 MAE {truth[picked]:.3f}, "
              f"regret {regret:+.3f} d)   Spearman rho vs 2025 = {rho:+.3f}\n", flush=True)

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "rolling_origin_detail.csv", index=False)
    summary = pd.DataFrame(rank_rows)
    summary.to_csv(RESULTS_DIR / "rolling_origin_summary.csv", index=False)

    print("\n=== Does any 2024-only validation scheme rank 2025 correctly? ===")
    print(summary[["scheme", "spearman_rho_vs_2025", "picked", "picked_test_MAE",
                   "regret_days", "picked_the_winner"]].round(3).to_string(index=False))
    print(f"\nBest achievable 2025 MAE among the seven: {truth_s.iloc[0]:.3f} "
          f"({true_winner})")
    print(f"Schemes that pick it: {int(summary.picked_the_winner.sum())} of {len(summary)}")


if __name__ == "__main__":
    main()
