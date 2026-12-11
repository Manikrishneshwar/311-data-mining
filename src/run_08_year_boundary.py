"""Step 8. Does a validation scheme that crosses a year boundary work?

Step 4 found that none of five validation schemes built from 2024 alone could
rank the seven configurations the way the 2025 test year ranked them (best
Spearman rho = +0.036).  The explanation offered there was that a within-2024
scheme estimates generalisation across *months* while the test year measures it
across *years*.  With two years of data that explanation was untestable.
Downloading 2023 (src/fetch_2023.py, src/clean_2023.py) makes it testable.

FOUR ARMS.  The distinction that matters is where each arm's XGBoost round
count comes from, because a round count chosen by early stopping on the very
rows an arm is scored on is a form of peeking.  A *validation scheme* is
entitled to that peek -- looking at the validation set is what a validation set
is for -- but a *ground truth* is not, so the two uses need separate fits.

  truth_2025      train all 2024, rounds from the 2024 inner split
                  (Jan-Sep -> Oct-Dec), scored once on 2025.
                  Reproduces step 1 and step 4.
  truth_2024      train all 2023, rounds from the 2023 inner split
                  (Jan-Sep -> Oct-Dec), scored once on 2024.
                  The same honest protocol, one year earlier.
  valid_cross     train all 2023, early stopping on 2024, scored on 2024.
                  A candidate validation scheme that spans a year boundary,
                  run under step 4's protocol.
  valid_within23  train 2023 Jan-Sep, early stopping on 2023 Oct-Dec, scored on
                  Oct-Dec.  The mid-semester scheme shifted back one year.

FOUR QUESTIONS.

  A1  Purest form of the question.  rho(truth_2024, truth_2025): does one
      year's clean across-year experiment predict the next year's?  If the
      ordering of these seven models is stable from year to year, then any
      validation scheme that reproduces an across-year comparison is useful,
      and if it is not stable, no scheme can be.
  A2  Usable-scheme form, directly comparable to step 4's five rows.
      rho(valid_cross, truth_2025) and the regret of its pick.
  B   Replication.  rho(valid_within23, truth_2024): does within-year
      validation fail to rank the next year one year earlier too?  One failure
      is an anecdote; two is a finding.
  D   Diagnostic for the peek itself.  rho(valid_cross, truth_2024): the two
      arms differ only in where the round count came from, so the gap between
      them measures how much early stopping on the scored rows distorts the
      ranking of that very year.

Model code, config list and metric are copied from run_04_rolling_origin.py so
these numbers sit in the same table as step 4's.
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
                    XGB_BASE, load_years_frame, metrics)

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


def codes(frame, cols):
    X = frame[cols].copy()
    for c in cols:
        if str(X[c].dtype) == "category":
            X[c] = X[c].cat.codes.astype(np.int32)
    return X


def fit_score(kind, cols, params, tr, va, n_rounds=None):
    """n_rounds=None  -> early stop on the scored set (returns the round count).
       n_rounds given  -> fixed round count, nothing about `va` is consulted."""
    ytr = tr["log_resolution_days"].to_numpy()
    dv = va["resolution_days"].to_numpy()
    yv = va["log_resolution_days"].to_numpy()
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


def run_arm(label, tr, va, inner=None):
    """inner=(tr,va) -> XGB round counts come from that split, so the scored
    rows are never consulted.  inner=None -> early stop on the scored rows."""
    out, rounds = {}, {}
    how = "rounds from inner split" if inner is not None else "early stop on scored rows"
    print(f"\n{label}", flush=True)
    print(f"  train {len(tr):,} -> score {len(va):,}   ({how})", flush=True)
    for name, (kind, cols, params) in CONFIGS.items():
        t = time.time()
        if kind == "xgb" and inner is not None:
            _, n_rounds = fit_score(kind, cols, params, *inner)
            mae, _ = fit_score(kind, cols, params, tr, va, n_rounds=n_rounds)
        else:
            mae, n_rounds = fit_score(kind, cols, params, tr, va)
        out[name], rounds[name] = mae, n_rounds
        tag = f"[{n_rounds} rounds]" if n_rounds else ""
        print(f"    {name:20s} MAE {mae:7.3f}  ({time.time()-t:5.0f}s) {tag}", flush=True)
    return pd.Series(out), rounds


def compare(scores, truth, label, note=""):
    truth_s = truth.sort_values()
    rho = stats.spearmanr(scores.reindex(truth_s.index), truth_s).statistic
    picked = scores.idxmin()
    regret = float(truth[picked] - truth_s.iloc[0])
    print(f"\n  {label}")
    if note:
        print(f"    {note}")
    print(f"    Spearman rho      : {rho:+.3f}")
    print(f"    picks             : {picked}   (its true MAE {truth[picked]:.3f}; "
          f"best available {truth_s.iloc[0]:.3f} = {truth_s.index[0]})")
    print(f"    regret            : {regret:+.3f} days")
    print(f"    picked the winner : {picked == truth_s.index[0]}", flush=True)
    return {"comparison": label, "spearman_rho": rho, "picked": picked,
            "picked_true_MAE": float(truth[picked]),
            "best_possible_true_MAE": float(truth_s.iloc[0]),
            "true_winner": truth_s.index[0],
            "regret_days": regret, "picked_the_winner": picked == truth_s.index[0]}


def main():
    t_all = time.time()

    # ---- 2024 / 2025, vocabulary from 2024.  Must reproduce steps 1 and 4.
    f45, voc45 = load_years_frame([2024, 2025], [2024])
    assert len(f45) == 923_522 and len(voc45) == 138, (len(f45), len(voc45))
    tr24 = f45[f45.source_year == 2024]
    te25 = f45[f45.source_year == 2025]
    inner24 = (tr24[tr24.month_num < 10], tr24[tr24.month_num >= 10])
    truth_2025, _ = run_arm("truth_2025   train 2024 -> score 2025", tr24, te25,
                            inner=inner24)

    # ---- 2023 / 2024, vocabulary from 2023 (the training year, no peeking).
    f34, voc34 = load_years_frame([2023, 2024], [2023])
    tr23 = f34[f34.source_year == 2023]
    te24 = f34[f34.source_year == 2024]
    inner23 = (tr23[tr23.month_num < 10], tr23[tr23.month_num >= 10])
    print(f"\n2023 request-type vocabulary: {len(voc34)} types "
          f"({(tr23.request_type == 'Other').mean():.2%} of 2023 rows and "
          f"{(te24.request_type == 'Other').mean():.2%} of 2024 rows collapsed "
          f"to 'Other')")
    truth_2024, _ = run_arm("truth_2024   train 2023 -> score 2024", tr23, te24,
                            inner=inner23)
    valid_cross, _ = run_arm("valid_cross  train 2023 -> score 2024", tr23, te24)

    # ---- the mid-semester scheme, shifted back a year.
    f3, _ = load_years_frame([2023], [2023])
    valid_within23, _ = run_arm(
        "valid_within23   train 2023 Jan-Sep -> score 2023 Oct-Dec",
        f3[f3.month_num < 10], f3[f3.month_num >= 10])

    # ---- questions ------------------------------------------------------
    print("\n" + "=" * 74)
    print("A1. Is the ordering of these seven models stable from year to year?")
    print("=" * 74)
    row_a1 = compare(truth_2024, truth_2025,
                     "truth_2024 -> truth_2025",
                     "both arms clean: round counts from each training year's "
                     "own inner split")

    print("\n" + "=" * 74)
    print("A2. Is across-year validation usable for model selection?")
    print("=" * 74)
    row_a2 = compare(valid_cross, truth_2025,
                     "valid_cross -> truth_2025",
                     "step 4 protocol; its five within-2024 schemes scored "
                     "-0.321, -0.143, -0.107, +0.036, -0.429")

    print("\n" + "=" * 74)
    print("B. Does within-year validation fail one year earlier too?")
    print("=" * 74)
    row_b = compare(valid_within23, truth_2024,
                    "valid_within23 -> truth_2024",
                    "the mid-semester design, replicated on an independent year")

    print("\n" + "=" * 74)
    print("D. How much does early stopping on the scored rows move the ranking?")
    print("=" * 74)
    row_d = compare(valid_cross, truth_2024,
                    "valid_cross -> truth_2024",
                    "same training year, same scored year; only the XGBoost "
                    "round count differs")

    detail = pd.DataFrame({
        "truth_2025": truth_2025,
        "truth_2024": truth_2024,
        "valid_cross_2024": valid_cross,
        "valid_within_2023": valid_within23,
    })
    detail.index.name = "config"
    detail.to_csv(RESULTS_DIR / "year_boundary_detail.csv")

    summary = pd.DataFrame([row_a1, row_a2, row_b, row_d])
    summary.to_csv(RESULTS_DIR / "year_boundary_summary.csv", index=False)

    print("\n" + "=" * 74)
    print("MAE by arm (ranks in brackets; only the ranking is comparable "
          "across columns)")
    print("=" * 74)
    show = detail.round(3).astype(str)
    for c in detail.columns:
        r = detail[c].rank().astype(int)
        show[c] = detail[c].round(3).map("{:.3f}".format) + "  [" + r.astype(str) + "]"
    print(show.to_string())

    print("\n" + summary[["comparison", "spearman_rho", "picked", "regret_days",
                          "picked_the_winner"]].round(3).to_string(index=False))
    print(f"\ntotal {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
