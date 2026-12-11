"""Step 10. Is Louisville's reversal about the city, or about the missing deadline?

notebooks/06_louisville.ipynb (Mani) repeats the whole Baltimore analysis on
Louisville Metro 311 and finds the headline Baltimore result reversed: every
tree is *worse* than the per-request-type median, by +0.15 to +0.69 days, where
in Baltimore the trees beat it by about 1.5 days.

That notebook also records why the comparison is not clean:

    "Baltimore also used the city deadline and the filing hour. Louisville does
     not publish a deadline, and both of its timestamps are dates at midnight,
     so those two columns are absent rather than filled in."

So Louisville's trees ran without sla_days -- the single most informative
Baltimore feature -- and without created_hour.  Two explanations fit the
reversal equally well:

    (a) the cities differ: Louisville resolution times carry less learnable
        structure beyond the request type, or
    (b) the feature sets differ: without a published deadline, there is nothing
        for a tree to find beyond what the type median already encodes.

This script separates them with the one comparison the two notebooks leave
undone: refit Baltimore on the *Louisville-matched* feature set -- request type,
month and weekday only -- and ask whether Baltimore's tree advantage survives.

    If it survives  -> the reversal is about the city (explanation a), and the
                       external-validation finding stands as stated.
    If it vanishes  -> the reversal is about the deadline feature (b), and the
                       claim has to be restated: it is not that trees fail in
                       Louisville, it is that trees need a deadline column, and
                       Louisville has none.

Intervals are the paired day-block bootstrap of step 2, not the iid normal
interval, because step 2 measured a design effect of ~3.2 on this test set.

Writes results/matched_features.csv.
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (RESULTS_DIR, RF_BEST, SEED, XGB_BASE, abs_err_days,
                    load_analysis_frame, make_splits, metrics)

B = 4000

# Louisville publishes no deadline, and its timestamps are dates at midnight,
# so sla_days and created_hour have no Louisville counterpart.
CATS_MATCHED = ["request_type", "created_month", "created_dayofweek"]
NUMS_MATCHED = []

# Baltimore's own set A, for the side-by-side.
CATS_A_FULL = ["request_type", "created_month", "created_dayofweek", "created_hour"]
NUMS_A_FULL = ["sla_days"]

GB_FIXED = {"max_depth": 6, "min_child_weight": 20}


def design(frame, cats, nums, encoding):
    X = frame[cats + nums].copy()
    if encoding == "codes":
        for c in cats:
            X[c] = X[c].cat.codes.astype(np.int32)
    return X


def day_block_ci(diff_per_row, day_codes, n_days, draws):
    """Paired day-block bootstrap of the mean of diff_per_row (= difference in
    MAE, since both models score the same rows)."""
    S = np.bincount(day_codes, weights=diff_per_row, minlength=n_days)
    N = np.bincount(day_codes, minlength=n_days)
    boot = S[draws].sum(1) / np.maximum(N[draws].sum(1), 1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    t0 = time.time()
    df = load_analysis_frame()
    s = make_splits(df)
    train, test, tr_in, val = s["train"], s["test"], s["tr_in"], s["val"]
    ytr = train["log_resolution_days"].to_numpy()
    yte = test["log_resolution_days"].to_numpy()
    dte = test["resolution_days"].to_numpy()

    day_codes, day_levels = pd.factorize(test["created_date"], sort=True)
    n_days = len(day_levels)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n_days, size=(B, n_days))

    rows = []
    for label, cats, nums in (("Baltimore set A (full)", CATS_A_FULL, NUMS_A_FULL),
                              ("Louisville-matched", CATS_MATCHED, NUMS_MATCHED)):
        print(f"\n=== {label}: {cats + nums} ===", flush=True)

        # reference rule: median of each request type, 2024 only
        tm = train.groupby("request_type", observed=True)["resolution_days"].median()
        p_type = np.log1p(test["request_type"].map(tm).to_numpy())
        ae_type = abs_err_days(dte, p_type)
        mae_type = float(ae_type.mean())
        print(f"  type median              MAE {mae_type:7.3f}", flush=True)
        rows.append({"feature_set": label, "model": "Median of each request type",
                     "MAE": mae_type, "diff_vs_type_median": 0.0,
                     "ci_lo": 0.0, "ci_hi": 0.0, "verdict": "reference"})

        fits = {}
        t = time.time()
        m = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED,
                                  **RF_BEST["A"])
        m.fit(design(train, cats, nums, "codes"), ytr)
        fits["Random forest"] = m.predict(design(test, cats, nums, "codes"))
        print(f"    (forest {time.time()-t:.0f}s)", flush=True)

        es = xgb.XGBRegressor(**XGB_BASE, early_stopping_rounds=100, **GB_FIXED)
        es.fit(design(tr_in, cats, nums, "category"),
               tr_in["log_resolution_days"],
               eval_set=[(design(val, cats, nums, "category"),
                          val["log_resolution_days"])], verbose=False)
        n_rounds = int(es.best_iteration) + 1
        f = xgb.XGBRegressor(**{**XGB_BASE, "n_estimators": n_rounds}, **GB_FIXED)
        f.fit(design(train, cats, nums, "category"), ytr)
        fits["Gradient boosting"] = f.predict(design(test, cats, nums, "category"))
        print(f"    (boosting {n_rounds} rounds)", flush=True)

        for name, log_pred in fits.items():
            mm = metrics(dte, yte, log_pred)
            ae = abs_err_days(dte, log_pred)
            d = ae - ae_type                      # <0 means the tree is better
            lo, hi = day_block_ci(d, day_codes, n_days, draws)
            beats = hi < 0
            loses = lo > 0
            verdict = ("beats the type median" if beats else
                       "loses to the type median" if loses else
                       "interval covers 0")
            rows.append({"feature_set": label, "model": name, "MAE": mm["MAE"],
                         "diff_vs_type_median": float(d.mean()),
                         "ci_lo": lo, "ci_hi": hi, "verdict": verdict})
            print(f"  {name:24s} MAE {mm['MAE']:7.3f}   vs type median "
                  f"{d.mean():+6.3f} [{lo:+.3f}, {hi:+.3f}]  {verdict}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "matched_features.csv", index=False)

    print("\n" + "=" * 74)
    print("Does Baltimore's tree advantage survive on Louisville's feature set?")
    print("=" * 74)
    piv = out[out.model != "Median of each request type"]
    for fs in out.feature_set.unique():
        sub = piv[piv.feature_set == fs]
        print(f"\n{fs}")
        for _, r in sub.iterrows():
            print(f"  {r.model:20s} {r.diff_vs_type_median:+6.3f} days "
                  f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]   {r.verdict}")

    lou = piv[piv.feature_set == "Louisville-matched"]
    if (lou.ci_hi < 0).all():
        print("\n-> The advantage SURVIVES without the deadline.  Louisville's "
              "reversal is\n   about the city, not about the missing column.")
    elif (lou.ci_lo > 0).all():
        print("\n-> The advantage REVERSES without the deadline.  Louisville's "
              "result is\n   explained by the missing deadline column, not by "
              "the city.")
    else:
        print("\n-> Mixed: the advantage is partly, not wholly, carried by the "
              "deadline column.\n   See the per-model intervals above.")
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
