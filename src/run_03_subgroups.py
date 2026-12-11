"""Step 3. Subgroup error, beyond separate averages.

For a grouping g (request type, agency, neighbourhood) the mid-semester deck
reported one number per group: its MAE.  Three things are added here.

1.  COMPOSITION.  A neighbourhood's MAE is partly just the mix of request types
    filed there.  Writing a_i for row i's absolute error and  abar_t  for the
    overall mean absolute error of request type t,

        M_g      = (1/n_g) sum_{i in g} a_i                 observed
        Mtilde_g = (1/n_g) sum_{i in g} abar_{t(i)}         expected from type mix alone
        delta_g  = M_g - Mtilde_g                           neighbourhood-specific part

    Var(M) over groups then splits into the part type mix explains and the part
    it does not.  Only delta is evidence about the place.

2.  UNCERTAINTY.  One day-level block bootstrap is drawn ONCE and every group
    statistic is recomputed on each draw, so the draws carry the joint
    distribution of all groups at once -- which is what the variance
    decomposition and the multiplicity correction both need.

3.  MULTIPLICITY AND SHRINKAGE.  With 280 neighbourhoods, some delta_g are large
    by luck.  z_g = delta_g / se_g gives p-values, controlled at q = 0.05 by
    Benjamini-Hochberg; and an empirical-Bayes estimate shrinks each delta_g
    toward 0 by its own noise,  theta_g = tau^2/(tau^2 + se_g^2) * delta_g,
    with tau^2 estimated by moments.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE_DIR, RESULTS_DIR, SEED

B = 2000
PRIMARY = "xgb_A"           # lowest test MAE; rf_B is re-run as a robustness check
MIN_N = {"request_type": 300, "Agency": 300, "Neighborhood": 500}


def day_group_matrices(day_codes, grp_codes, n_days, n_grp, values):
    """Sum `values` (and counts) into a days x groups matrix."""
    flat = day_codes * n_grp + grp_codes
    S = np.bincount(flat, weights=values, minlength=n_days * n_grp)
    return S.reshape(n_days, n_grp)


def analyse(name, keys, abs_err, log_resid, type_mean_err, day_codes, n_days, rng):
    col = keys[name].astype(str).to_numpy()
    counts = pd.Series(col).value_counts()
    keep = counts[counts >= MIN_N[name]].index
    mask = np.isin(col, keep)
    grp_codes, levels = pd.factorize(col[mask], sort=True)
    n_grp = len(levels)
    dc = day_codes[mask]

    A = day_group_matrices(dc, grp_codes, n_days, n_grp, abs_err[mask])
    N = day_group_matrices(dc, grp_codes, n_days, n_grp, np.ones(mask.sum()))
    T = day_group_matrices(dc, grp_codes, n_days, n_grp, type_mean_err[mask])
    R = day_group_matrices(dc, grp_codes, n_days, n_grp, log_resid[mask])

    n_g = N.sum(0)
    M = A.sum(0) / n_g
    Mt = T.sum(0) / n_g
    delta = M - Mt
    bias = R.sum(0) / n_g          # mean log residual: >0 means the model is optimistic

    # one day-block bootstrap, all groups at once
    draws = rng.integers(0, n_days, size=(B, n_days))
    W = np.zeros((B, n_days))
    np.add.at(W, (np.repeat(np.arange(B), n_days), draws.ravel()), 1.0)
    nb = W @ N
    with np.errstate(invalid="ignore", divide="ignore"):
        Mb = (W @ A) / nb
        Mtb = (W @ T) / nb
        biasb = (W @ R) / nb
    db = Mb - Mtb

    se_M = np.nanstd(Mb, axis=0, ddof=1)
    se_d = np.nanstd(db, axis=0, ddof=1)
    se_b = np.nanstd(biasb, axis=0, ddof=1)

    # multiplicity: H0 delta_g = 0
    z = np.divide(delta, se_d, out=np.zeros_like(delta), where=se_d > 0)
    p = 2 * stats.norm.sf(np.abs(z))
    order = np.argsort(p)
    m = len(p)
    bh_thresh = (np.arange(1, m + 1) / m) * 0.05
    passed = p[order] <= bh_thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    bh_sig = np.zeros(m, bool); bh_sig[order[:k]] = True

    # empirical Bayes shrinkage of delta toward 0
    tau2 = max(0.0, float(np.var(delta, ddof=1) - np.mean(se_d ** 2)))
    shrink = tau2 / (tau2 + se_d ** 2)
    delta_eb = shrink * delta

    # same for bias
    z_b = np.divide(bias, se_b, out=np.zeros_like(bias), where=se_b > 0)
    p_b = 2 * stats.norm.sf(np.abs(z_b))
    ob = np.argsort(p_b); pb = p_b[ob] <= bh_thresh
    kb = np.max(np.nonzero(pb)[0]) + 1 if pb.any() else 0
    bh_bias = np.zeros(m, bool); bh_bias[ob[:kb]] = True

    out = pd.DataFrame({
        "group": levels, "n_test": n_g,
        "MAE": M, "MAE_se": se_M,
        "MAE_ci_lo": np.nanpercentile(Mb, 2.5, axis=0),
        "MAE_ci_hi": np.nanpercentile(Mb, 97.5, axis=0),
        "MAE_expected_from_type_mix": Mt,
        "delta": delta, "delta_se": se_d,
        "delta_ci_lo": np.nanpercentile(db, 2.5, axis=0),
        "delta_ci_hi": np.nanpercentile(db, 97.5, axis=0),
        "delta_shrunk_eb": delta_eb,
        "delta_BH_signif": bh_sig,
        "mean_log_residual": bias, "bias_se": se_b,
        "bias_ci_lo": np.nanpercentile(biasb, 2.5, axis=0),
        "bias_ci_hi": np.nanpercentile(biasb, 97.5, axis=0),
        "bias_BH_signif": bh_bias,
    }).sort_values("MAE", ascending=False)

    # between-group variance decomposition (weighted by group size)
    w = n_g / n_g.sum()
    def wvar(x):
        mu = np.sum(w * x); return float(np.sum(w * (x - mu) ** 2))
    v_obs, v_mix, v_del = wvar(M), wvar(Mt), wvar(delta)
    cov = (v_obs - v_mix - v_del) / 2
    decomp = {"grouping": name, "n_groups": n_grp,
              "rows_covered": int(n_g.sum()), "share_of_test": n_g.sum() / len(keys),
              "var_observed_MAE": v_obs, "var_from_type_mix": v_mix,
              "var_group_specific": v_del, "cov_term": cov,
              "pct_var_from_type_mix": 100 * v_mix / v_obs,
              "pct_var_group_specific": 100 * v_del / v_obs,
              "sd_observed_MAE": np.sqrt(v_obs), "sd_group_specific": np.sqrt(v_del),
              "mean_sampling_var": float(np.mean(se_d ** 2)), "tau2_eb": tau2,
              "n_delta_BH_signif": int(bh_sig.sum()),
              "n_bias_BH_signif_positive": int((bh_bias & (bias > 0)).sum()),
              "n_bias_BH_signif_negative": int((bh_bias & (bias < 0)).sum())}
    return out, decomp


def main():
    z = np.load(CACHE_DIR / "test_predictions.npz")
    keys = pd.read_parquet(CACHE_DIR / "test_keys.parquet")
    days_true = z["days_true"].astype(float)
    log_true = z["log_true"].astype(float)
    day_codes, day_levels = pd.factorize(keys["created_date"], sort=True)
    n_days = len(day_levels)

    all_decomp, robustness = [], []
    for model in (PRIMARY, "rf_B"):
        log_pred = z[model].astype(float)
        abs_err = np.abs(days_true - np.expm1(log_pred))
        log_resid = log_true - log_pred
        tmean = pd.Series(abs_err).groupby(
            keys["request_type"].astype(str).to_numpy(), observed=True).transform("mean").to_numpy()

        rng = np.random.default_rng(SEED)
        for name in ("request_type", "Agency", "Neighborhood"):
            tab, dec = analyse(name, keys, abs_err, log_resid, tmean,
                               day_codes, n_days, rng)
            dec["model"] = model
            all_decomp.append(dec)
            if model == PRIMARY:
                tab.to_csv(RESULTS_DIR / f"subgroup_{name.lower()}.csv", index=False)
            else:
                robustness.append((name, tab))
            print(f"[{model}] {name}: {dec['n_groups']} groups, "
                  f"{dec['pct_var_from_type_mix']:.0f}% of between-group MAE variance "
                  f"from request-type mix, {dec['n_delta_BH_signif']} groups survive BH",
                  flush=True)

    dec = pd.DataFrame(all_decomp)
    dec.to_csv(RESULTS_DIR / "subgroup_variance_decomposition.csv", index=False)

    print("\n\n=== Variance decomposition of between-group MAE ===")
    print(dec[dec.model == PRIMARY][
        ["grouping", "n_groups", "sd_observed_MAE", "sd_group_specific",
         "pct_var_from_type_mix", "pct_var_group_specific", "n_delta_BH_signif"]]
        .round(3).to_string(index=False))

    hood = pd.read_csv(RESULTS_DIR / "subgroup_neighborhood.csv")
    print(f"\n=== Neighbourhoods (n={len(hood)}, >= {MIN_N['Neighborhood']} test rows) ===")
    print(f"Raw MAE spread           {hood.MAE.min():.2f} - {hood.MAE.max():.2f} days")
    print(f"After removing type mix  {hood.delta.min():+.2f} - {hood.delta.max():+.2f} days")
    print(f"After EB shrinkage       {hood.delta_shrunk_eb.min():+.2f} - "
          f"{hood.delta_shrunk_eb.max():+.2f} days")
    print(f"Neighbourhood-specific effect significant after BH: "
          f"{int(hood.delta_BH_signif.sum())} of {len(hood)}")
    print(f"Model optimistic (mean log residual > 0): {int((hood.mean_log_residual>0).sum())} "
          f"of {len(hood)};  significantly so after BH: "
          f"{int(((hood.bias_BH_signif)&(hood.mean_log_residual>0)).sum())}")

    print("\nMost and least accurate neighbourhoods, after removing request-type mix")
    show = ["group", "n_test", "MAE", "MAE_expected_from_type_mix", "delta",
            "delta_ci_lo", "delta_ci_hi", "delta_shrunk_eb", "delta_BH_signif"]
    h = hood.sort_values("delta")
    print(pd.concat([h.head(6), h.tail(6)])[show].round(3).to_string(index=False))

    rt = pd.read_csv(RESULTS_DIR / "subgroup_request_type.csv")
    print(f"\n\n=== Request types (n={len(rt)}) ===")
    print(rt.head(8)[["group", "n_test", "MAE", "MAE_ci_lo", "MAE_ci_hi",
                      "mean_log_residual", "bias_ci_lo", "bias_ci_hi"]]
          .round(3).to_string(index=False))

    # robustness: do the two tied models rank neighbourhoods the same way?
    h2 = [t for n, t in robustness if n == "Neighborhood"][0]
    j = hood.merge(h2[["group", "delta"]], on="group", suffixes=("", "_rfB"))
    r = stats.spearmanr(j.delta, j.delta_rfB)
    print(f"\nRobustness: neighbourhood delta from XGBoost(A) vs Random forest(B), "
          f"Spearman rho = {r.statistic:.3f}")


if __name__ == "__main__":
    main()
