"""Step 6. Monthly MAE and mean log residual, and whether recalibration helps.

This is the analysis the mid-semester report feedback asked for directly:
monthly MAE and mean log residual for each approach, with paired 95% bootstrap
intervals, so that recalibration can be judged on whether it REDUCES TEMPORAL
DRIFT and not merely on whether it improves one test period's average.

Recalibration is prequential and uses no future information.  For a request filed
in month m of 2025 the correction added to its log prediction is

        c_m = mean log residual over 2025 months strictly before m,

with c_Jan = 0, since in January nothing later has been observed yet.  The
scheme is what a city could actually run.

Caveat recorded with the result: a request's residual is only knowable once it
closes, so taking month m-1's residuals as available at the start of month m is
optimistic for the slowest requests.  A two-month-lag variant is reported beside
it for that reason.

Three statistics are compared, raw against recalibrated:
  MAE            -- average accuracy (the thing that can improve for the wrong reason)
  drift_SepNov   -- mean log residual over Sep-Nov, the drifted quarter
  drift_SD       -- SD of the monthly mean log residual across the year
All three get paired day-block bootstrap intervals.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE_DIR, MONTH_NAMES, RESULTS_DIR, SEED

B = 4000
MODELS = {"linreg": "Linear regression", "rf_B": "Random forest (B)",
          "xgb_A": "XGBoost (A)"}
THIN_MONTHS = {4, 5}          # the 2025 export is missing most of April and May


def prequential_offsets(resid, month, lag=1):
    """c_m from months strictly before m-lag+1; c for the first lag months is 0."""
    c = np.zeros(13)
    for m in range(1, 13):
        past = month <= (m - lag)
        if past.sum() > 0 and m - lag >= 1:
            c[m] = resid[past].mean()
    return c


def boot_stats(days_true, log_true, log_pred, month, day_codes, n_days, rng, draws):
    """Day-block bootstrap draws of MAE, drift_SepNov and drift_SD together."""
    ae = np.abs(days_true - np.expm1(log_pred))
    rs = log_true - log_pred
    sep_nov = np.isin(month, [9, 10, 11])
    ok = ~np.isin(month, list(THIN_MONTHS))

    def mats(v, mask=None):
        w = v if mask is None else v * mask
        n = np.ones_like(v) if mask is None else mask.astype(float)
        return (np.bincount(day_codes, weights=w, minlength=n_days),
                np.bincount(day_codes, weights=n, minlength=n_days))

    out = {}
    for nm, (v, mask) in {"MAE": (ae, None),
                          "drift_SepNov": (rs, sep_nov.astype(float))}.items():
        S, N = mats(v, mask)
        out[nm] = S[draws].sum(1) / np.maximum(N[draws].sum(1), 1)
    # drift_SD: SD across months of the monthly mean residual, thin months excluded
    mm = np.zeros((len(draws), 12)); cc = np.zeros((len(draws), 12))
    for m in range(1, 13):
        mask = (month == m).astype(float)
        S, N = mats(rs, mask)
        mm[:, m - 1] = S[draws].sum(1); cc[:, m - 1] = N[draws].sum(1)
    means = np.divide(mm, cc, out=np.full_like(mm, np.nan), where=cc > 0)
    keep = [m - 1 for m in range(1, 13) if m not in THIN_MONTHS]
    out["drift_SD"] = np.nanstd(means[:, keep], axis=1, ddof=1)
    point = {"MAE": float(ae.mean()),
             "drift_SepNov": float(rs[sep_nov].mean()),
             "drift_SD": float(np.std([rs[month == m].mean()
                                       for m in range(1, 13) if m not in THIN_MONTHS],
                                      ddof=1))}
    return point, out


def main():
    z = np.load(CACHE_DIR / "test_predictions.npz")
    keys = pd.read_parquet(CACHE_DIR / "test_keys.parquet")
    days_true = z["days_true"].astype(float)
    log_true = z["log_true"].astype(float)
    month = keys["month_num"].to_numpy()
    day_codes, day_levels = pd.factorize(keys["created_date"], sort=True)
    n_days = len(day_levels)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n_days, size=(B, n_days))

    monthly_rows, summary_rows = [], []
    for key, label in MODELS.items():
        raw = z[key].astype(float)
        resid = log_true - raw
        variants = {"raw": raw}
        for lag, nm in ((1, "recalibrated (1-month lag)"), (2, "recalibrated (2-month lag)")):
            c = prequential_offsets(resid, month, lag=lag)
            variants[nm] = raw + c[month]

        pts, bss = {}, {}
        for vname, lp in variants.items():
            p, bs = boot_stats(days_true, log_true, lp, month, day_codes, n_days, rng, draws)
            pts[vname], bss[vname] = p, bs
            for m in range(1, 13):
                sel = month == m
                monthly_rows.append({
                    "model": label, "variant": vname, "month": MONTH_NAMES[m - 1],
                    "month_num": m, "n": int(sel.sum()), "thin_month": m in THIN_MONTHS,
                    "MAE": float(np.abs(days_true[sel] - np.expm1(lp[sel])).mean()),
                    "mean_log_residual": float((log_true[sel] - lp[sel]).mean())})

        for vname in variants:
            if vname == "raw":
                continue
            for stat in ("MAE", "drift_SepNov", "drift_SD"):
                diff = bss["raw"][stat] - bss[vname][stat]     # >0 => recalibration reduces it
                lo, hi = np.percentile(diff, [2.5, 97.5])
                summary_rows.append({
                    "model": label, "variant": vname, "statistic": stat,
                    "raw": pts["raw"][stat], "recalibrated": pts[vname][stat],
                    "reduction": pts["raw"][stat] - pts[vname][stat],
                    "ci_lo": float(lo), "ci_hi": float(hi),
                    "significant_95": not (lo <= 0 <= hi)})

    monthly = pd.DataFrame(monthly_rows)
    monthly.to_csv(RESULTS_DIR / "drift_monthly.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS_DIR / "drift_recalibration_test.csv", index=False)

    print("=== Monthly mean log residual, raw predictions "
          "(positive = model is optimistic) ===")
    piv = monthly.query("variant=='raw'").pivot(
        index="month_num", columns="model", values="mean_log_residual")
    piv.index = MONTH_NAMES
    piv["n (XGBoost A)"] = monthly.query("variant=='raw' and model=='XGBoost (A)'"
                                         ).set_index("month_num")["n"].values
    print(piv.round(3).to_string())

    print("\n=== Monthly MAE, raw ===")
    pm = monthly.query("variant=='raw'").pivot(
        index="month_num", columns="model", values="MAE")
    pm.index = MONTH_NAMES
    print(pm.round(2).to_string())

    print("\n\n=== Does recalibration reduce drift, or only the average? ===")
    print("(reduction > 0 and CI excluding 0 = recalibration genuinely reduces that "
          "statistic)")
    show = summary.assign(ci=lambda t: t.apply(
        lambda r: f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", axis=1))
    print(show[["model", "variant", "statistic", "raw", "recalibrated",
                "reduction", "ci", "significant_95"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
