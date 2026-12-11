"""Step 7. What is different about the neighbourhoods the model gets wrong?

Step 3 established that between-neighbourhood differences in error are NOT
explained by request-type mix, and that 55 of 206 neighbourhoods have a
neighbourhood-specific effect that survives a Benjamini-Hochberg correction.
This step asks what those neighbourhoods have in common, using only
characteristics that can be computed from the 311 file itself.

It is the in-data half of the question the proposal feedback raised
("correlation between neighborhood characteristics and resolution time"); the
Census ACS join is the other half and is reported separately.

Everything here is an association measured on 2025 test rows.  None of it is
causal, and several of the candidate characteristics -- how requests are filed,
how complete the geocoding is -- are properties of how a neighbourhood is
RECORDED rather than how it is served.  That ambiguity is the point, and is
carried into the limitations section rather than resolved here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE_DIR, RESULTS_DIR, SEED

B = 4000
SLOW_QUANTILE = 0.75          # a "slow type" is one above this quantile of 2025 median days


def main():
    z = np.load(CACHE_DIR / "test_predictions.npz")
    keys = pd.read_parquet(CACHE_DIR / "test_keys.parquet")
    hood_stats = pd.read_csv(RESULTS_DIR / "subgroup_neighborhood.csv")

    days_true = z["days_true"].astype(float)
    log_true = z["log_true"].astype(float)
    log_pred = z["xgb_A"].astype(float)
    keys = keys.assign(abs_err=np.abs(days_true - np.expm1(log_pred)),
                       log_resid=log_true - log_pred,
                       Neighborhood=keys["Neighborhood"].astype(str),
                       request_type=keys["request_type"].astype(str))

    # method of receipt is not in test_keys; recover it from the analysis frame
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import load_analysis_frame
    full = load_analysis_frame()
    te = full[full.source_year == 2025].reset_index(drop=True)
    keys["MethodReceived"] = te["MethodReceived"].astype(str).to_numpy()
    keys["has_valid_coords"] = te["has_valid_coords"].to_numpy()

    type_med = keys.groupby("request_type")["resolution_days"].median()
    slow_types = set(type_med[type_med >= type_med.quantile(SLOW_QUANTILE)].index)
    keys["is_slow_type"] = keys["request_type"].isin(slow_types)
    phone_like = {"Phone", "Call Center", "Voice In"}
    keys["by_phone"] = keys["MethodReceived"].isin(phone_like)

    g = keys.groupby("Neighborhood")
    chars = pd.DataFrame({
        "volume": g.size(),
        "median_resolution_days": g["resolution_days"].median(),
        "mean_resolution_days": g["resolution_days"].mean(),
        "mean_city_deadline_days": g["sla_days"].mean(),
        "share_slow_types": g["is_slow_type"].mean(),
        "n_distinct_types": g["request_type"].nunique(),
        "share_filed_by_phone": g["by_phone"].mean(),
        "share_missing_coords": 1 - g["has_valid_coords"].mean(),
    }).reset_index().rename(columns={"Neighborhood": "group"})

    tab = hood_stats.merge(chars, on="group", how="inner")
    tab.to_csv(RESULTS_DIR / "neighborhood_characteristics.csv", index=False)
    print(f"{len(tab)} neighbourhoods with >= 500 test rows\n")

    rng = np.random.default_rng(SEED)
    rows = []
    targets = {"delta": "neighbourhood-specific error (days)",
               "delta_shrunk_eb": "same, after shrinkage",
               "mean_log_residual": "optimism (mean log residual)"}
    for tname, tlabel in targets.items():
        for c in chars.columns.drop("group"):
            x, yv = tab[c].to_numpy(float), tab[tname].to_numpy(float)
            rho = stats.spearmanr(x, yv).statistic
            idx = rng.integers(0, len(x), size=(B, len(x)))
            bs = np.array([stats.spearmanr(x[i], yv[i]).statistic for i in idx[:1000]])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            rows.append({"target": tlabel, "characteristic": c, "spearman_rho": rho,
                         "ci_lo": float(lo), "ci_hi": float(hi),
                         "significant_95": not (lo <= 0 <= hi)})
    corr = pd.DataFrame(rows)
    corr.to_csv(RESULTS_DIR / "neighborhood_correlations.csv", index=False)

    for tlabel in targets.values():
        sub = corr[corr.target == tlabel].reindex(
            corr[corr.target == tlabel].spearman_rho.abs().sort_values(
                ascending=False).index)
        print(f"=== Spearman correlation with {tlabel} ===")
        print(sub.assign(ci=lambda t: t.apply(
            lambda r: f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]", axis=1))
            [["characteristic", "spearman_rho", "ci", "significant_95"]]
            .round(3).to_string(index=False))
        print()

    sig = tab[tab.delta_BH_signif]
    worse, better = sig[sig.delta > 0], sig[sig.delta < 0]
    print(f"=== The {len(sig)} neighbourhoods with a significant effect, split by sign ===")
    cols = ["volume", "median_resolution_days", "mean_city_deadline_days",
            "share_slow_types", "share_filed_by_phone", "share_missing_coords"]
    comp = pd.DataFrame({
        f"model WORSE here (n={len(worse)})": worse[cols].median(),
        f"model BETTER here (n={len(better)})": better[cols].median(),
        "all neighbourhoods": tab[cols].median()})
    print(comp.round(3).to_string())
    print("\nNames, model worse than its own request-type mix predicts:")
    print("  " + ", ".join(worse.sort_values("delta", ascending=False).group.head(12)))
    print("Names, model better:")
    print("  " + ", ".join(better.sort_values("delta").group.head(12)))


if __name__ == "__main__":
    main()
