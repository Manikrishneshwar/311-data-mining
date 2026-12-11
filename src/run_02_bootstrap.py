"""Step 2. Uncertainty for every headline number, by paired bootstrap.

Two facts make this cheap and exact.

1.  All models are scored on the *same* 434,299 test rows, so for models A and B
        MAE_A - MAE_B = mean_i ( |e_i^A| - |e_i^B| ) = mean_i d_i
    exactly.  A difference in MAE is therefore a sample mean, and a paired
    comparison, not two independent ones.

2.  Requests filed on the same day share queue, weather and crew; rows are not
    independent.  So the same statistic is resampled two ways:
      * iid  -- resample rows, the textbook bootstrap, which assumes independence;
      * day  -- resample whole calendar days (cluster / block bootstrap), which
                does not.
    The ratio of the two standard errors is the design effect.  It is reported
    because it is itself a source of uncertainty the mid-semester deck ignored
    when it asserted a "0.05-day noise floor".
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE_DIR, RESULTS_DIR, SEED

B = 4000
MODELS = ["median_all", "median_type", "linreg", "rf_A", "rf_B",
          "xgb_A", "xgb_B", "xgb_B_restricted", "xgb_B_mae"]
LABEL = {"median_all": "Median, all requests",
         "median_type": "Median per request type",
         "linreg": "Linear regression", "rf_A": "Random forest (A)",
         "rf_B": "Random forest (B)", "xgb_A": "XGBoost (A)", "xgb_B": "XGBoost (B)",
         "xgb_B_restricted": "XGBoost (B, restricted cat.)",
         "xgb_B_mae": "XGBoost (B, MAE objective)"}


def day_block_boot(values, day_idx, n_days, rng, B=B):
    """Bootstrap the mean of `values` by resampling whole days with replacement.

    Returns B draws of  sum(values in sampled days) / count(rows in sampled days),
    i.e. the ratio estimator, which is what a day-clustered mean is.
    """
    sums = np.bincount(day_idx, weights=values, minlength=n_days)
    cnts = np.bincount(day_idx, minlength=n_days).astype(float)
    draws = rng.integers(0, n_days, size=(B, n_days))
    return sums[draws].sum(1) / cnts[draws].sum(1)


def iid_se(values):
    """SE of the mean under the iid bootstrap (its analytic limit)."""
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def summarise(values, day_idx, n_days, rng):
    point = float(np.mean(values))
    s_iid = iid_se(values)
    draws = day_block_boot(values, day_idx, n_days, rng)
    s_day = float(np.std(draws, ddof=1))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"estimate": point,
            "se_iid": s_iid, "se_day": s_day,
            "design_effect": s_day / s_iid if s_iid > 0 else np.nan,
            "ci_lo": float(lo), "ci_hi": float(hi),
            "ci_lo_iid": point - 1.96 * s_iid, "ci_hi_iid": point + 1.96 * s_iid}


def main():
    z = np.load(CACHE_DIR / "test_predictions.npz")
    keys = pd.read_parquet(CACHE_DIR / "test_keys.parquet")
    days_true = z["days_true"].astype(float)

    day_codes, day_levels = pd.factorize(keys["created_date"], sort=True)
    n_days = len(day_levels)
    rng = np.random.default_rng(SEED)
    print(f"{len(days_true):,} test rows over {n_days} calendar days "
          f"(median {int(np.median(np.bincount(day_codes))):,} rows/day)\n")

    ae = {m: np.abs(days_true - np.expm1(z[m].astype(float))) for m in MODELS}

    # --- each model's own MAE, with a CI -----------------------------------
    rows = []
    for m in MODELS:
        r = summarise(ae[m], day_codes, n_days, rng)
        rows.append({"model": LABEL[m], "key": m, **r})
    mae_tab = pd.DataFrame(rows)
    mae_tab.to_csv(RESULTS_DIR / "boot_model_mae.csv", index=False)
    print("Test MAE with a 95% day-block bootstrap interval")
    print(mae_tab.assign(ci=lambda t: t.apply(
        lambda r: f"[{r.ci_lo:6.2f}, {r.ci_hi:6.2f}]", axis=1))
        [["model", "estimate", "se_iid", "se_day", "design_effect", "ci"]]
        .round(3).to_string(index=False))

    # --- the comparisons the report actually makes -------------------------
    PAIRS = [("median_type", "linreg",  "does the regression beat the lookup table?"),
             ("median_type", "rf_B",    "does the forest beat the lookup table?"),
             ("median_type", "xgb_A",   "does XGBoost beat the lookup table?"),
             ("rf_B", "xgb_A",          "are the two tree models tied?"),
             ("rf_A", "rf_B",           "does set B help the forest?"),
             ("xgb_A", "xgb_B",         "does set B help XGBoost?"),
             ("xgb_B", "xgb_B_restricted", "do restricted categorical splits fix set B?"),
             ("xgb_B", "xgb_B_mae",     "does optimising MAE directly help?")]
    rows = []
    for a, b, q in PAIRS:
        diff = ae[a] - ae[b]                      # positive => b is better than a
        r = summarise(diff, day_codes, n_days, rng)
        sig = not (r["ci_lo"] <= 0 <= r["ci_hi"])
        rows.append({"question": q, "baseline": LABEL[a], "model": LABEL[b],
                     "mae_baseline": float(np.mean(ae[a])), "mae_model": float(np.mean(ae[b])),
                     "improvement_days": r["estimate"], **{k: r[k] for k in
                     ("se_iid", "se_day", "design_effect", "ci_lo", "ci_hi")},
                     "significant_95": sig})
    cmp_tab = pd.DataFrame(rows)
    cmp_tab.to_csv(RESULTS_DIR / "boot_model_differences.csv", index=False)
    print("\n\nPaired differences in test MAE (positive = the model beats the baseline)")
    print(cmp_tab.assign(ci=lambda t: t.apply(
        lambda r: f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", axis=1))
        [["question", "improvement_days", "se_day", "design_effect", "ci", "significant_95"]]
        .round(3).to_string(index=False))

    de = cmp_tab["design_effect"]
    print(f"\nDesign effect across the comparisons: median {de.median():.2f}, "
          f"range {de.min():.2f}-{de.max():.2f}")
    print("A design effect above 1 means the iid bootstrap understates the uncertainty "
          "by that factor.")


if __name__ == "__main__":
    main()
