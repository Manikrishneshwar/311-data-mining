"""Step 9. Is the autumn drift a recurring season, or a 2025 event?

Step 6 found that the 2024-trained models are systematically optimistic over
Sep-Nov 2025 (mean log residual about +0.28, against roughly +0.01 to +0.07 in
the first half of the year) and that prequential recalibration removes a
significant part of that drift while making MAE significantly worse.  With only
one test year there was no way to tell whether that autumn rise is

  (i)  a season that recurs every year, in which case a model could learn it
       from history and the right correction is a seasonal one; or
  (ii) something that happened in late 2025, in which case only a reactive
       correction like the prequential offset can help, and no amount of
       training history would have anticipated it.

The 2023 download settles it, three ways:

  1. Model-free.  Monthly mean log1p(resolution days) for 2023, 2024 and 2025
     side by side.  Does autumn stand out in every year?
  2. Model-based replication.  Fit the same models on 2023, score them on 2024,
     and compute the same monthly mean log residual.  If the Sep-Nov rise shows
     up again, it recurs.
  3. Independent replication of the recalibration test.  Run step 6's
     prequential scheme with 2024 as the test year, paired day-block bootstrap
     and all, and see whether the "reduces drift, worsens MAE" dissociation
     holds on a year step 6 never looked at.

Writes drift_three_year_panel.csv, drift_monthly_2024.csv,
drift_recalibration_2024.csv.
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CACHE_DIR, CATS_B, MONTH_NAMES, NUMS_B, PROCESSED_DIR,
                    RESULTS_DIR, RF_BEST, SEED, XGB_BASE, load_years_frame,
                    make_X, metrics)
from run_01_fit import ols_design
from run_06_drift import boot_stats, prequential_offsets

B = 4000
MODELS = {"linreg": "Linear regression", "rf_B": "Random forest (B)",
          "xgb_A": "XGBoost (A)"}


def thin_months(frame):
    """Months whose row count is under half the year's median month.
    The 2025 export is missing most of April and May; this detects any such
    hole generically instead of hard-coding one year's gaps."""
    n = frame.groupby("month_num").size()
    n = n.reindex(range(1, 13), fill_value=0)
    return {int(m) for m in n.index[n < 0.5 * n.median()]}


def three_year_panel():
    """Model-free monthly target level in each of the three years."""
    rows = []
    for years in ([2023], [2024, 2025]):
        frame, _ = load_years_frame(years, years)
        for year, g in frame.groupby("source_year"):
            thin = thin_months(g)
            for m in range(1, 13):
                sel = g[g.month_num == m]
                if len(sel) == 0:
                    continue
                rows.append({
                    "year": int(year), "month": MONTH_NAMES[m - 1], "month_num": m,
                    "n": len(sel), "thin_month": m in thin,
                    "mean_log1p_days": float(sel["log_resolution_days"].mean()),
                    "median_days": float(sel["resolution_days"].median()),
                    "mean_days": float(sel["resolution_days"].mean())})
    return pd.DataFrame(rows)


def fit_2023_predict_2024():
    """Step 1's model set, trained on 2023 and scored on 2024.

    Round counts for XGBoost are chosen by early stopping on 2023 Jan-Sep ->
    Oct-Dec, the same inner split step 1 used inside 2024.  Nothing here sees
    2024 before it is scored.
    """
    frame, vocab = load_years_frame([2023, 2024], [2023])
    tr = frame[frame.source_year == 2023]
    te = frame[frame.source_year == 2024]
    tr_in = tr[tr.month_num < 10]
    tr_val = tr[tr.month_num >= 10]
    ytr = tr["log_resolution_days"].to_numpy()
    yte = te["log_resolution_days"].to_numpy()
    dte = te["resolution_days"].to_numpy()
    print(f"train 2023 {len(tr):,}  ->  score 2024 {len(te):,}   "
          f"({len(vocab)} request types)", flush=True)

    preds, rows = {}, []

    def record(key, label, log_pred):
        preds[key] = np.asarray(log_pred, dtype=np.float32)
        rows.append({"key": key, "model": label, **metrics(dte, yte, log_pred)})
        print(f"  {label:34s} MAE {rows[-1]['MAE']:7.3f}", flush=True)

    tm = tr.groupby("request_type", observed=True)["resolution_days"].median()
    record("median_type", "Median per request type",
           np.log1p(te["request_type"].map(tm).to_numpy()))

    ref_type = tr["request_type"].value_counts().idxmax()
    ref_hour = int(tr["created_hour"].astype(int).mode().iloc[0])
    drop_cols = [f"request_type_{ref_type}", "created_month_1",
                 "created_dayofweek_0", f"created_hour_{ref_hour}"]
    Xtr = ols_design(tr, ref_type, ref_hour, drop_cols=drop_cols)
    Xte = ols_design(te, ref_type, ref_hour, columns=list(Xtr.columns))
    ols = sm.OLS(ytr, Xtr.to_numpy()).fit()
    record("linreg", "Linear regression", ols.predict(Xte.to_numpy()))

    t = time.time()
    m = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED,
                              **RF_BEST["B"])
    m.fit(make_X(tr, "B", "codes"), ytr)
    record("rf_B", "Random forest (B)", m.predict(make_X(te, "B", "codes")))
    print(f"    ({time.time()-t:.0f}s)", flush=True)

    gb_fixed = {"max_depth": 6, "min_child_weight": 20}
    for fs in ("A", "B"):
        es = xgb.XGBRegressor(**XGB_BASE, early_stopping_rounds=100, **gb_fixed)
        es.fit(make_X(tr_in, fs, "category"), tr_in["log_resolution_days"],
               eval_set=[(make_X(tr_val, fs, "category"),
                          tr_val["log_resolution_days"])], verbose=False)
        n_rounds = int(es.best_iteration) + 1
        f = xgb.XGBRegressor(**{**XGB_BASE, "n_estimators": n_rounds}, **gb_fixed)
        f.fit(make_X(tr, fs, "category"), ytr)
        record(f"xgb_{fs}", f"Gradient boosting ({fs})",
               f.predict(make_X(te, fs, "category")))
        print(f"    ({n_rounds} rounds from the 2023 inner split)", flush=True)

    np.savez_compressed(CACHE_DIR / "pred_2024_from_2023.npz",
                        log_true=yte.astype(np.float32),
                        days_true=dte.astype(np.float32), **preds)
    te[["request_type", "Agency", "Neighborhood", "month_num",
        "created_date", "resolution_days"]].to_parquet(
        CACHE_DIR / "keys_2024.parquet", index=False)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "model_table_2023to2024.csv", index=False)
    return pd.DataFrame(rows)


def drift_on_2024(thin):
    """Step 6's analysis, with 2024 as the test year."""
    z = np.load(CACHE_DIR / "pred_2024_from_2023.npz")
    keys = pd.read_parquet(CACHE_DIR / "keys_2024.parquet")
    days_true = z["days_true"].astype(float)
    log_true = z["log_true"].astype(float)
    month = keys["month_num"].to_numpy()
    day_codes, day_levels = pd.factorize(keys["created_date"], sort=True)
    n_days = len(day_levels)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n_days, size=(B, n_days))

    # boot_stats reads step 6's module-level THIN_MONTHS; 2024 has no thin
    # months, so point it at this year's (empty) set rather than 2025's.
    import run_06_drift
    run_06_drift.THIN_MONTHS = thin

    monthly_rows, summary_rows = [], []
    for key, label in MODELS.items():
        raw = z[key].astype(float)
        resid = log_true - raw
        variants = {"raw": raw}
        for lag, nm in ((1, "recalibrated (1-month lag)"),
                        (2, "recalibrated (2-month lag)")):
            c = prequential_offsets(resid, month, lag=lag)
            variants[nm] = raw + c[month]

        pts, bss = {}, {}
        for vname, lp in variants.items():
            p, bs = boot_stats(days_true, log_true, lp, month, day_codes,
                               n_days, rng, draws)
            pts[vname], bss[vname] = p, bs
            for m in range(1, 13):
                sel = month == m
                if sel.sum() == 0:
                    continue
                monthly_rows.append({
                    "model": label, "variant": vname, "month": MONTH_NAMES[m - 1],
                    "month_num": m, "n": int(sel.sum()), "thin_month": m in thin,
                    "MAE": float(np.abs(days_true[sel] - np.expm1(lp[sel])).mean()),
                    "mean_log_residual": float((log_true[sel] - lp[sel]).mean())})

        for vname in variants:
            if vname == "raw":
                continue
            for stat in ("MAE", "drift_SepNov", "drift_SD"):
                diff = bss["raw"][stat] - bss[vname][stat]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                summary_rows.append({
                    "model": label, "variant": vname, "statistic": stat,
                    "raw": pts["raw"][stat], "recalibrated": pts[vname][stat],
                    "reduction": pts["raw"][stat] - pts[vname][stat],
                    "ci_lo": float(lo), "ci_hi": float(hi),
                    "significant_95": not (lo <= 0 <= hi)})

    monthly = pd.DataFrame(monthly_rows)
    monthly.to_csv(RESULTS_DIR / "drift_monthly_2024.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS_DIR / "drift_recalibration_2024.csv", index=False)
    return monthly, summary


def main():
    t0 = time.time()

    print("=" * 72)
    print("1. Model-free: monthly target level in 2023, 2024 and 2025")
    print("=" * 72)
    panel = three_year_panel()
    panel.to_csv(RESULTS_DIR / "drift_three_year_panel.csv", index=False)
    for value in ("mean_log1p_days", "median_days"):
        piv = panel.pivot(index="month_num", columns="year", values=value)
        piv.index = MONTH_NAMES[:len(piv)]
        print(f"\n{value}:")
        print(piv.round(3).to_string())
    n_piv = panel.pivot(index="month_num", columns="year", values="n")
    n_piv.index = MONTH_NAMES[:len(n_piv)]
    print("\nrows per month:")
    print(n_piv.fillna(0).astype(int).to_string())

    print("\n" + "=" * 72)
    print("2. Fit on 2023, score on 2024")
    print("=" * 72)
    fit_2023_predict_2024()

    keys = pd.read_parquet(CACHE_DIR / "keys_2024.parquet")
    thin = thin_months(keys)
    print(f"\nthin months in 2024: {sorted(thin) or 'none'}")

    print("\n" + "=" * 72)
    print("3. Monthly drift and the recalibration test, 2024 as test year")
    print("=" * 72)
    monthly, summary = drift_on_2024(thin)

    print("\nMonthly mean log residual, raw (positive = model optimistic):")
    piv = monthly.query("variant=='raw'").pivot(
        index="month_num", columns="model", values="mean_log_residual")
    piv.index = MONTH_NAMES[:len(piv)]
    print(piv.round(3).to_string())

    print("\nMonthly MAE, raw:")
    pm = monthly.query("variant=='raw'").pivot(
        index="month_num", columns="model", values="MAE")
    pm.index = MONTH_NAMES[:len(pm)]
    print(pm.round(2).to_string())

    print("\nDoes recalibration reduce drift on 2024 too?")
    show = summary.assign(ci=lambda t: t.apply(
        lambda r: f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", axis=1))
    print(show[["model", "variant", "statistic", "raw", "recalibrated",
                "reduction", "ci", "significant_95"]].round(3).to_string(index=False))

    print("\n" + "=" * 72)
    print("Side by side: Sep-Nov mean log residual, XGBoost (A)")
    print("=" * 72)
    old = pd.read_csv(RESULTS_DIR / "drift_monthly.csv")
    o = old.query("variant=='raw' and model=='XGBoost (A)'").set_index("month_num")
    n = monthly.query("variant=='raw' and model=='XGBoost (A)'").set_index("month_num")
    side = pd.DataFrame({
        "2024 (trained on 2023)": n["mean_log_residual"],
        "2025 (trained on 2024)": o["mean_log_residual"]})
    side.index = [MONTH_NAMES[m - 1] for m in side.index]
    print(side.round(3).to_string())
    for nm, col in side.items():
        sep_nov = col.reindex(["Sep", "Oct", "Nov"]).mean()
        first_half = col.reindex(["Jan", "Feb", "Mar", "Jun"]).mean()
        print(f"\n{nm}: Sep-Nov {sep_nov:+.3f}  vs  Jan/Feb/Mar/Jun "
              f"{first_half:+.3f}   (rise {sep_nov - first_half:+.3f})")

    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
