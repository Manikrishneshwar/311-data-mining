"""Figures for the final deck, from the result CSVs in results/.

Colour follows the validated reference palette: categorical slots blue /
orange / aqua (all-pairs validated, worst CVD dE 12.6), diverging blue <-> red
with a neutral gray midpoint for polarity (does this change help or hurt).
Orange and aqua sit below 3:1 contrast on a white surface, so every series
carrying them is directly labelled rather than relying on a legend.

Each title says what the figure shows, not what we conclude from it, and any
caveat travels on the figure itself.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG_DIR, MONTH_NAMES, RESULTS_DIR

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e4e4e4", "#9c9c9c"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12.5, "axes.labelsize": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
})


def tidy(ax, xgrid=True, ygrid=False):
    ax.set_axisbelow(True)
    ax.grid(axis="x" if xgrid else "y", visible=xgrid or ygrid)
    if xgrid:
        ax.grid(axis="y", visible=False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.8)


def caveat(fig, text):
    fig.text(0.0, -0.035, text, ha="left", va="top", fontsize=8.2, color=INK2,
             wrap=True)


def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote figures/{name}", flush=True)


# ---------------------------------------------------------------- F1
def f1_paired_differences():
    d = pd.read_csv(RESULTS_DIR / "boot_model_differences.csv")
    label = {
        "does the regression beat the lookup table?": "Regression vs type median",
        "does the forest beat the lookup table?": "Forest (B) vs type median",
        "does XGBoost beat the lookup table?": "Boosting (A) vs type median",
        "are the two tree models tied?": "Boosting (A) vs forest (B)",
        "does set B help the forest?": "Set B added to the forest",
        "does set B help XGBoost?": "Set B added to boosting",
        "do restricted categorical splits fix set B?": "Restricted cat. splits on set B",
        "does optimising MAE directly help?": "MAE objective instead of squared",
    }
    d["name"] = d["question"].map(label).fillna(d["question"])
    d = d.sort_values("improvement_days").reset_index(drop=True)
    y = np.arange(len(d))
    colour = [BLUE if lo > 0 else RED if hi < 0 else MUTED
              for lo, hi in zip(d.ci_lo, d.ci_hi)]

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.axvline(0, color=INK, lw=1.0, zorder=1)
    for i, (lo, hi, c) in enumerate(zip(d.ci_lo, d.ci_hi, colour)):
        ax.plot([lo, hi], [i, i], color=c, lw=2.0, solid_capstyle="round", zorder=2)
    ax.scatter(d.improvement_days, y, s=52, color=colour, zorder=3,
               edgecolor="white", linewidth=1.2)
    for i, r in d.iterrows():
        off = 0.055 if r.improvement_days >= 0 else -0.055
        ax.annotate(f"{r.improvement_days:+.3f}",
                    (r.ci_hi + 0.045 if r.improvement_days >= 0 else r.ci_lo - 0.045, i),
                    ha="left" if r.improvement_days >= 0 else "right",
                    va="center", fontsize=8.8, color=INK2)
    ax.set_yticks(y, d.name)
    ax.set_xlabel("change in test MAE (days) — positive means the change helps")
    ax.set_title("Paired differences in 2025 test MAE, with 95% day-block intervals")
    ax.set_xlim(-0.75, 1.85)
    tidy(ax)
    caveat(fig, "Blue: interval entirely above zero. Red: entirely below. Grey: covers "
                "zero.  Day-block bootstrap, B = 4,000 over 363 calendar days — the iid "
                "bootstrap understates these widths by about 3.2x.")
    save(fig, "23_paired_differences.png")


# ---------------------------------------------------------------- F2
def f2_rank_instability():
    d = pd.read_csv(RESULTS_DIR / "year_boundary_detail.csv").set_index("config")
    r24 = d["truth_2024"].rank().astype(int)
    r25 = d["truth_2025"].rank().astype(int)
    focus = {"XGB B, MAE obj": RED, "XGB A": BLUE}

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for cfg in d.index:
        c = focus.get(cfg, MUTED)
        lw = 2.4 if cfg in focus else 1.3
        z = 3 if cfg in focus else 2
        ax.plot([0, 1], [r24[cfg], r25[cfg]], color=c, lw=lw, zorder=z,
                solid_capstyle="round", alpha=1.0 if cfg in focus else 0.75)
        ax.scatter([0, 1], [r24[cfg], r25[cfg]], s=60 if cfg in focus else 38,
                   color=c, zorder=z + 1, edgecolor="white", linewidth=1.2)
        ax.annotate(f"{cfg}  ({d.truth_2024[cfg]:.3f})", (-0.06, r24[cfg]),
                    ha="right", va="center", fontsize=9.2,
                    color=c if cfg in focus else INK2,
                    fontweight="bold" if cfg in focus else "normal")
        ax.annotate(f"({d.truth_2025[cfg]:.3f})  {cfg}", (1.06, r25[cfg]),
                    ha="left", va="center", fontsize=9.2,
                    color=c if cfg in focus else INK2,
                    fontweight="bold" if cfg in focus else "normal")
    ax.set_xlim(-0.60, 1.60)
    ax.set_ylim(7.6, 0.4)
    ax.set_yticks(range(1, 8))
    ax.set_ylabel("rank (1 = lowest MAE)")
    ax.set_xticks([0, 1], ["tested on 2024\n(trained on 2023)",
                           "tested on 2025\n(trained on 2024)"])
    ax.set_title("Where each configuration ranks, in two different test years")
    ax.grid(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    caveat(fig, "Both columns use the same honest protocol: round counts from the "
                "training year's own inner split, scored once. MAE in brackets; only the "
                "ranking is comparable across columns.  Spearman rho between the two "
                "orderings = -0.179.")
    save(fig, "24_rank_instability.png")


# ---------------------------------------------------------------- F3
def f3_three_year_level():
    d = pd.read_csv(RESULTS_DIR / "drift_three_year_panel.csv")
    colours = {2023: BLUE, 2024: ORANGE, 2025: AQUA}

    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    ax.axvspan(8.5, 11.5, color="#f4f4f4", zorder=0)
    for year, g in d.groupby("year"):
        g = g.sort_values("month_num")
        thin = g.thin_month.to_numpy()
        # A thin month is an export gap, not a measurement: break the line
        # across it rather than drawing a spike the data does not support.
        line = g.mean_log1p_days.mask(g.thin_month)
        ax.plot(g.month_num, line, color=colours[year], lw=2.0,
                zorder=3, solid_capstyle="round")
        ax.scatter(g.month_num[~thin], g.mean_log1p_days[~thin], s=34,
                   color=colours[year], zorder=4, edgecolor="white", linewidth=1.1)
        ax.scatter(g.month_num[thin], g.mean_log1p_days[thin], s=44,
                   facecolor="white", edgecolor=colours[year], linewidth=1.8, zorder=4)
        last = g.iloc[-1]
        ax.annotate(f" {year}", (last.month_num + 0.12, last.mean_log1p_days),
                    color=colours[year], fontsize=10.5, fontweight="bold",
                    va="center")
    ax.annotate("Sep–Nov", (10.0, 1.875), ha="center", fontsize=9.5, color=INK2)
    ax.annotate("hollow = thin month,\nline broken across it\n(Apr/May 2025 export gap)",
                (4.95, 1.845), ha="left", fontsize=8.6, color=INK2, va="top")
    ax.set_ylim(1.41, 1.93)
    ax.set_xticks(range(1, 13), MONTH_NAMES)
    ax.set_xlim(0.5, 13.1)
    ax.set_ylabel("mean log(1 + resolution days)")
    ax.set_title("Monthly resolution level, 2023 / 2024 / 2025 — no model involved")
    tidy(ax, xgrid=False, ygrid=True)
    ax.grid(axis="y", visible=True)
    caveat(fig, "July–August is the slow season in all three years. 2023 and 2024 come "
                "back down through the autumn; 2025 does not, and its Sep, Oct and Nov "
                "are the highest of the three years.")
    save(fig, "25_three_year_level.png")


# ---------------------------------------------------------------- F4
def f4_recalibration_signflip():
    a = pd.read_csv(RESULTS_DIR / "drift_recalibration_test.csv")
    b = pd.read_csv(RESULTS_DIR / "drift_recalibration_2024.csv")
    keep = "recalibrated (1-month lag)"
    rows = []
    for year, frame in ((2025, a), (2024, b)):
        f = frame[(frame.model == "XGBoost (A)") & (frame.variant == keep)]
        for stat, nice in (("MAE", "Average accuracy\n(MAE, days)"),
                           ("drift_SD", "Month-to-month stability\n(SD of monthly residual)")):
            r = f[f.statistic == stat].iloc[0]
            rows.append({"year": year, "stat": nice, "reduction": r.reduction,
                         "lo": r.ci_lo, "hi": r.ci_hi})
    d = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5))
    for ax, (nice, g) in zip(axes, d.groupby("stat", sort=False)):
        g = g.sort_values("year")
        y = np.arange(len(g))
        for i, r in enumerate(g.itertuples()):
            c = BLUE if r.lo > 0 else RED if r.hi < 0 else MUTED
            ax.plot([r.lo, r.hi], [i, i], color=c, lw=2.4,
                    solid_capstyle="round", zorder=2)
            ax.scatter([r.reduction], [i], s=58, color=c, zorder=3,
                       edgecolor="white", linewidth=1.2)
            # put the value on the far side from zero, never across the axis
            if r.reduction < 0:
                ax.annotate(f"{r.reduction:+.3f}", (r.lo, i), va="center",
                            ha="right", fontsize=9, color=INK2,
                            xytext=(-7, 0), textcoords="offset points")
            else:
                ax.annotate(f"{r.reduction:+.3f}", (r.hi, i), va="center",
                            ha="left", fontsize=9, color=INK2,
                            xytext=(7, 0), textcoords="offset points")
        ax.axvline(0, color=INK, lw=1.0, zorder=1)
        ax.set_yticks(y, [f"tested on {int(v)}" for v in g.year]
                      if ax is axes[0] else ["", ""])
        ax.set_ylim(-0.6, len(g) - 0.4)
        ax.set_title(nice, fontsize=10.5, pad=8)
        ax.set_xlabel("improvement from recalibration")
        tidy(ax)
    axes[0].set_xlim(-0.185, 0.035)
    axes[0].set_xticks([-0.15, -0.10, -0.05, 0.0])
    axes[1].set_xlim(-0.040, 0.050)
    axes[1].set_xticks([-0.03, 0.0, 0.03])
    fig.suptitle("What prequential recalibration does to XGBoost (A), in two test years",
                 fontsize=12.5, y=1.13, x=0.02, ha="left", color=INK)
    fig.subplots_adjust(wspace=0.18)
    caveat(fig, "Blue: significant improvement. Red: significant worsening. Paired "
                "day-block bootstrap, B = 4,000.  Recalibration costs accuracy in both "
                "years; its effect on stability changes sign between them.")
    save(fig, "26_recalibration_signflip.png")


# ---------------------------------------------------------------- F5
def f5_deadline_dependency():
    m = pd.read_csv(RESULTS_DIR / "matched_features.csv")
    m = m[m.model != "Median of each request type"]
    lou = pd.read_csv(RESULTS_DIR / "louisville_tree_error_diff.csv")
    lou = lou[((lou.model == "Random forest") & (lou.features == "B")) |
              ((lou.model == "Gradient boosting") & (lou.features == "A"))]

    rows = []
    for _, r in m[m.feature_set == "Baltimore set A (full)"].iterrows():
        rows.append(("Baltimore\nwith deadline", r.model, r.diff_vs_type_median,
                     r.ci_lo, r.ci_hi, True))
    for _, r in m[m.feature_set == "Louisville-matched"].iterrows():
        rows.append(("Baltimore\nwithout deadline", r.model, r.diff_vs_type_median,
                     r.ci_lo, r.ci_hi, True))
    for _, r in lou.iterrows():
        rows.append(("Louisville\n(no deadline published)", r.model,
                     r.diff_vs_type_median, np.nan, np.nan, False))
    d = pd.DataFrame(rows, columns=["block", "model", "diff", "lo", "hi", "has_ci"])

    order, ypos, labels, y = list(dict.fromkeys(d.block)), [], [], 0.0
    coords = {}
    for blk in order:
        for _, r in d[d.block == blk].iterrows():
            coords[(blk, r.model)] = y
            labels.append(r.model)
            y += 1
        ypos.append(y - 1.5)
        y += 0.9

    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    ax.axvline(0, color=INK, lw=1.0, zorder=1)
    for _, r in d.iterrows():
        yy = coords[(r.block, r.model)]
        beats = (r.hi < 0) if r.has_ci else (r["diff"] < 0)
        c = BLUE if beats else RED
        if r.has_ci:
            ax.plot([r.lo, r.hi], [yy, yy], color=c, lw=2.4,
                    solid_capstyle="round", zorder=2)
            ax.scatter([r["diff"]], [yy], s=58, color=c, zorder=3,
                       edgecolor="white", linewidth=1.2)
        else:
            ax.scatter([r["diff"]], [yy], s=58, color=c, zorder=3, marker="D",
                       edgecolor="white", linewidth=1.2)
        anchor = (r.lo if r.has_ci else r["diff"]) if r["diff"] < 0 else \
                 (r.hi if r.has_ci else r["diff"])
        ax.annotate(f"{r['diff']:+.3f}", (anchor, yy), va="center",
                    ha="right" if r["diff"] < 0 else "left", fontsize=9,
                    color=INK2,
                    xytext=(-8 if r["diff"] < 0 else 8, 0),
                    textcoords="offset points")
    ax.set_yticks(list(coords.values()), labels)
    for blk, yy in zip(order, ypos):
        ax.annotate(blk, (-0.33, yy), xycoords=("axes fraction", "data"),
                    ha="left", va="center", fontsize=10, fontweight="bold",
                    color=INK)
    ax.set_ylim(max(coords.values()) + 0.8, -0.8)
    ax.set_xlim(-1.80, 1.10)
    ax.set_xlabel("tree MAE minus request-type-median MAE (days) — "
                  "negative means the tree is better")
    ax.set_title("Does the tree beat a per-request-type lookup table?")
    tidy(ax)
    caveat(fig, "Baltimore intervals are the paired day-block bootstrap. Louisville "
                "(diamonds, no interval drawn) is from notebooks/06_louisville.ipynb, "
                "whose iid intervals are about 3.2x too narrow for this kind of data and "
                "are not plotted here.  'Without deadline' drops sla_days and "
                "created_hour, the two columns Louisville does not publish.")
    save(fig, "27_deadline_dependency.png")


# ---------------------------------------------------------------- F6
def f6_neighbourhood_delta():
    d = pd.read_csv(RESULTS_DIR / "subgroup_neighborhood.csv")
    d = d.sort_values("delta_shrunk_eb").reset_index(drop=True)
    x = np.arange(len(d))
    sig = d.delta_BH_signif.to_numpy()
    worse = sig & (d.delta_shrunk_eb > 0).to_numpy()
    better = sig & (d.delta_shrunk_eb < 0).to_numpy()

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.axhline(0, color=INK, lw=1.0, zorder=2)
    ax.vlines(x[~sig], 0, d.delta_shrunk_eb[~sig], color=MUTED, lw=1.1,
              alpha=0.55, zorder=1)
    ax.vlines(x[better], 0, d.delta_shrunk_eb[better], color=BLUE, lw=1.4, zorder=3)
    ax.vlines(x[worse], 0, d.delta_shrunk_eb[worse], color=RED, lw=1.4, zorder=3)
    hi, lo = d.index[-1], d.index[0]
    ax.annotate(f"{d.group[hi]}  {d.delta_shrunk_eb[hi]:+.1f}",
                (hi, d.delta_shrunk_eb[hi]), ha="right", va="center",
                fontsize=9, color=INK, xytext=(-10, 0), textcoords="offset points")
    ax.annotate(f"{d.group[lo]}  {d.delta_shrunk_eb[lo]:+.1f}",
                (lo, d.delta_shrunk_eb[lo]), ha="left", va="center",
                fontsize=9, color=INK, xytext=(10, 0), textcoords="offset points")
    ax.set_ylim(-8.6, 8.4)
    ax.annotate(f"{int(worse.sum())} significantly worse", (len(d) - 4, 7.7),
                ha="right", fontsize=9.5, color=RED, fontweight="bold")
    ax.annotate(f"{int(better.sum())} significantly better", (4, -7.9),
                ha="left", fontsize=9.5, color=BLUE, fontweight="bold")
    ax.annotate(f"{int((~sig).sum())} not significant", (len(d) / 2, 3.4),
                ha="center", fontsize=9.5, color=INK2)
    ax.set_xlabel(f"{len(d)} neighbourhoods with 500+ test requests, "
                  f"sorted by place-specific error")
    ax.set_ylabel("extra MAE attributable to\nthe place itself (days)")
    ax.set_title("Neighbourhood error after removing request-type mix, "
                 "empirical-Bayes shrunk")
    ax.set_xticks([])
    tidy(ax, xgrid=False, ygrid=True)
    ax.grid(axis="y", visible=True)
    caveat(fig, "Significance is Benjamini-Hochberg at q = 0.05 over all "
                f"{len(d)} neighbourhoods. Raw MAE spans 5.8 to 24.0 days; removing "
                "request-type composition widens the spread rather than explaining it.")
    save(fig, "28_neighbourhood_delta.png")


def main():
    print("writing figures to figures/", flush=True)
    f1_paired_differences()
    f2_rank_instability()
    f3_three_year_level()
    f4_recalibration_signflip()
    f5_deadline_dependency()
    f6_neighbourhood_delta()
    print("done", flush=True)


if __name__ == "__main__":
    main()
