"""Step 5. The controlled test the mid-semester deck left undone.

Mid-semester finding: the seven extra columns of feature set B HELP the random
forest (10.84 -> 10.49) and HURT XGBoost (10.41 -> 10.83).  The proposed
explanation was that the difference is not model class but how each model reads a
categorical -- the forest saw arbitrary integer codes, XGBoost partitioned the
levels natively.  The deck labelled this "a hypothesis, not a result", because
the two things were confounded: every forest used codes and every booster used
native partitioning.

This script un-confounds them with a 2x2 factorial,

        {forest, boosting}  x  {integer codes, native categorical}

all four cells built from the same library (XGBoost), the same rows, the same
split and the same tree size, so the only thing that changes between cells is the
factor named.  The quantity of interest is not the MAE of a cell but the EFFECT
of adding the set-B columns inside that cell,

        effect = MAE(set B) - MAE(set A)        negative = the columns help.

The hypothesis predicts the sign of `effect` tracks the ENCODING column and not
the MODEL CLASS column.  The two previously unobserved cells -- forest with
native categoricals, boosting with codes -- are what decide it.
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CATS_A, CATS_B, NUMS_A, NUMS_B, RESULTS_DIR, SEED,
                    load_analysis_frame, make_splits, metrics)

COLS = {"A": CATS_A + NUMS_A, "B": CATS_B + NUMS_B}
B_BOOT = 4000

# Tree size is held fixed WITHIN each model class, which is what the controlled
# contrast needs: the encoding effect is read along a row, with everything else
# equal.  Depth is not matched ACROSS classes, deliberately -- a forest works by
# averaging deep, overfitting trees, and a depth-8 "forest" is not one.  An
# earlier run with depth 8 everywhere is kept as *_depth8.csv; it understates the
# forest cells badly (set A MAE 11.41 against 10.84 for the tuned forest).
N_TREES = 200
FOREST = dict(n_estimators=N_TREES, max_depth=16, subsample=0.8,
              colsample_bynode=0.5, tree_method="hist", random_state=SEED, n_jobs=-1)
BOOST = dict(n_estimators=300, max_depth=6, learning_rate=0.05,
             subsample=0.8, colsample_bynode=0.5, min_child_weight=20,
             tree_method="hist", random_state=SEED, n_jobs=-1)


def design(frame, fs, encoding):
    X = frame[COLS[fs]].copy()
    if encoding == "codes":
        for c in COLS[fs]:
            if str(X[c].dtype) == "category":
                X[c] = X[c].cat.codes.astype(np.int32)
    return X


def main():
    df = load_analysis_frame()
    s = make_splits(df)
    train, test = s["train"], s["test"]
    ytr = train["log_resolution_days"].to_numpy()
    yte = test["log_resolution_days"].to_numpy()
    dte = test["resolution_days"].to_numpy()
    day_codes, day_levels = pd.factorize(test["created_date"], sort=True)
    n_days = len(day_levels)
    rng = np.random.default_rng(SEED)

    abs_err, rows = {}, []
    for model_class in ("forest", "boosting"):
        for encoding in ("codes", "native"):
            for fs in ("A", "B"):
                t = time.time()
                base = dict(FOREST if model_class == "forest" else BOOST)
                if encoding == "native":
                    base.update(enable_categorical=True, max_cat_to_onehot=1)
                Cls = xgb.XGBRFRegressor if model_class == "forest" else xgb.XGBRegressor
                m = Cls(**base)
                m.fit(design(train, fs, encoding), ytr, verbose=False)
                pred = m.predict(design(test, fs, encoding))
                mk = (model_class, encoding, fs)
                abs_err[mk] = np.abs(dte - np.expm1(pred))
                r = metrics(dte, yte, pred)
                rows.append({"model_class": model_class, "encoding": encoding,
                             "features": fs, **r, "seconds": time.time() - t})
                print(f"  {model_class:8s} {encoding:6s} set {fs}  "
                      f"MAE {r['MAE']:7.3f}   ({time.time()-t:.0f}s)", flush=True)

    cells = pd.DataFrame(rows)
    cells.to_csv(RESULTS_DIR / "encoding_2x2_cells.csv", index=False)

    # --- the effect of the set-B columns inside each cell, with a CI -------
    sums = {}
    eff_rows = []
    for model_class in ("forest", "boosting"):
        for encoding in ("codes", "native"):
            d = abs_err[(model_class, encoding, "B")] - abs_err[(model_class, encoding, "A")]
            S = np.bincount(day_codes, weights=d, minlength=n_days)
            N = np.bincount(day_codes, minlength=n_days).astype(float)
            draws = rng.integers(0, n_days, size=(B_BOOT, n_days))
            bs = S[draws].sum(1) / N[draws].sum(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            sums[(model_class, encoding)] = float(d.mean())
            eff_rows.append({
                "model_class": model_class, "encoding": encoding,
                "MAE_setA": cells.query("model_class==@model_class and encoding==@encoding "
                                        "and features=='A'").MAE.iloc[0],
                "MAE_setB": cells.query("model_class==@model_class and encoding==@encoding "
                                        "and features=='B'").MAE.iloc[0],
                "effect_of_setB_days": float(d.mean()),
                "ci_lo": float(lo), "ci_hi": float(hi),
                "verdict": "columns HELP" if hi < 0 else
                           ("columns HURT" if lo > 0 else "no detectable effect")})
    eff = pd.DataFrame(eff_rows)
    eff.to_csv(RESULTS_DIR / "encoding_2x2_effects.csv", index=False)

    print("\n=== Effect of adding the seven set-B columns (negative = they help) ===")
    print(eff.assign(ci=lambda t: t.apply(
        lambda r: f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", axis=1))
        [["model_class", "encoding", "MAE_setA", "MAE_setB",
          "effect_of_setB_days", "ci", "verdict"]].round(3).to_string(index=False))

    piv = eff.pivot(index="model_class", columns="encoding",
                    values="effect_of_setB_days")
    print("\nEffect of set B, days (negative = helps)")
    print(piv.round(3).to_string())
    main_enc = piv.mean(axis=0)["native"] - piv.mean(axis=0)["codes"]
    main_cls = piv.mean(axis=1)["boosting"] - piv.mean(axis=1)["forest"]
    inter = (piv.loc["boosting", "native"] - piv.loc["boosting", "codes"]) - \
            (piv.loc["forest", "native"] - piv.loc["forest", "codes"])
    print(f"\nMain effect of ENCODING  (native - codes): {main_enc:+.3f} days")
    print(f"Main effect of MODEL CLASS (boost - forest): {main_cls:+.3f} days")
    print(f"Interaction:                                 {inter:+.3f} days")
    print("\nIf the mid-semester hypothesis is right, the encoding main effect is "
          "large and positive\nand dominates the model-class main effect.")


if __name__ == "__main__":
    main()
