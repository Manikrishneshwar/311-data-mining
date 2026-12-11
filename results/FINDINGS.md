# Final-report findings: analyses run after the mid-semester update

Team Chingu — EN.553.402 / 553.602. Written by Yeo Eun Yoon (random forest, gradient
boosting, error analysis, presentation). Every number below is produced by a script in
`src/`, reads the same 923,522 rows, and is reproducible with `python3 src/run_0N_*.py`.

Section numbers match the nine elements the course requires a final project to communicate,
so that each result can be filed directly into the report.

---

## 0. Reproducibility check (`src/run_01_fit.py`)

All nine models were refit from the frozen split before anything new was computed. Test MAE
reproduces the mid-semester deck to within 0.001 days on every row of the table
(`results/final_model_table.csv`). The script asserts this and fails loudly otherwise, so
every result below is anchored to the numbers already presented.

| Model | Features | MAE (days) | RMSE | R² (days) | R² (log) |
|---|---|---|---|---|---|
| Median, all requests | — | 14.712 | 38.883 | −0.115 | −0.035 |
| Median per request type | — | 11.915 | 35.959 | 0.047 | 0.264 |
| Linear regression | A | 11.590 | 35.872 | 0.051 | 0.315 |
| Random forest | A | 10.843 | 34.419 | 0.126 | 0.332 |
| Random forest | B | 10.489 | 33.722 | 0.161 | 0.360 |
| Gradient boosting (XGBoost) | A | 10.409 | 33.937 | 0.151 | 0.358 |
| Gradient boosting | B | 10.826 | 34.598 | 0.117 | 0.354 |
| Gradient boosting, restricted categorical splits | B | 10.467 | 33.778 | 0.159 | 0.365 |
| Gradient boosting, MAE objective | B | 11.162 | 35.452 | 0.073 | 0.298 |

---

## 1. Uncertainty for every headline number (`src/run_02_bootstrap.py`)
*Report §4.5 (methods) and §5 (results).*

### Method

All models are scored on the same 434,299 test rows, so for models A and B

    MAE_A − MAE_B = mean_i ( |e_i^A| − |e_i^B| )

exactly. A difference in MAE is therefore a **sample mean of a paired per-row difference**,
not a comparison of two independent quantities. Two resampling schemes are applied to it:

* **iid** — resample rows. The textbook bootstrap; assumes rows are independent.
* **day block** — resample whole calendar days with replacement (363 days, median 1,376
  rows per day). Requests filed on the same day share queue, weather and crew, so this does
  not assume independence.

B = 4,000 draws. The ratio of the two standard errors is the **design effect**.

### Result 1 — the iid bootstrap understates uncertainty by about a factor of three

| | median | range |
|---|---|---|
| design effect across the eight comparisons | **3.18** | 2.18 – 5.19 |

Per-model iid SE is 0.049–0.055 days; day-block SE is 0.171–0.202 days.

**On the deck's "0.05-day noise floor" (slide 21).** The deck does not say how that number
was obtained, so what follows is what the data can and cannot support. 0.05 sits inside the
*per-model* iid SE range above, which is the natural thing to compute — but it was applied to
a *paired difference*, and that is a different quantity with a different scale. Pairing is far
more precise, because both models score the same rows: the paired iid SE for forest-vs-boosting
is **0.0096**, five times smaller. Day-level clustering then pushes it back up to **0.0501**,
which lands almost exactly on the deck's figure by a route the deck did not take.

Two things are wrong regardless of its provenance. A standard error is not a decision
threshold — the 95% half-width is ±0.098, about twice 0.05. And a 0.08-day gap was described
as "near" a 0.05-day floor it actually exceeds. The defensible statement is the interval:
+0.079 d, 95% CI [−0.018, +0.178], which covers zero.

### Result 2 — the paired comparisons

Positive = the model beats the baseline. 95% day-block bootstrap intervals.

| Question | Difference (days) | 95% CI | Significant |
|---|---|---|---|
| Does the regression beat the type-median lookup? | +0.325 | [+0.279, +0.375] | yes |
| Does the forest (B) beat the lookup? | +1.427 | [+1.307, +1.524] | yes |
| Does XGBoost (A) beat the lookup? | +1.506 | [+1.432, +1.579] | yes |
| **Are the two tree models tied?** | **+0.079** | **[−0.018, +0.178]** | **no** |
| Does set B help the forest? | +0.355 | [+0.294, +0.412] | yes |
| Does set B help XGBoost? | **−0.417** | [−0.478, −0.360] | yes (it hurts) |
| Do restricted categorical splits fix set B? | +0.359 | [+0.326, +0.391] | yes |
| Does optimising MAE directly help? | −0.336 | [−0.387, −0.290] | yes (it hurts) |

**The "tied" conclusion survives, but for a different reason than the deck gave.** The gap
is 0.079 days with a CI that contains zero. Note that this comparison has the *largest*
design effect in the table (5.19): the two models' errors move together day to day, so
treating rows as independent is most misleading exactly where the deck leaned on it hardest.

**The mirror effect is now a statistical result, not an observation.** The same seven columns
significantly help the forest (+0.355) and significantly hurt XGBoost (−0.417), with
non-overlapping intervals.

---

## 2. Subgroup error, beyond separate averages (`src/run_03_subgroups.py`)
*Report §5 and §6; answers research question 3.*

### Method

For a grouping g, writing `a_i` for row i's absolute error and `ā_t` for the overall mean
absolute error of request type t:

    M_g      = (1/n_g) Σ_{i∈g} a_i            observed MAE
    M̃_g      = (1/n_g) Σ_{i∈g} ā_{t(i)}       expected from request-type mix alone
    δ_g      = M_g − M̃_g                      the neighbourhood-specific part

A single day-level block bootstrap (B = 2,000) is drawn once and *every* group statistic is
recomputed on each draw, so the draws carry the joint distribution across groups — which the
variance decomposition and the multiplicity correction both require. Benjamini–Hochberg at
q = 0.05 controls the false discovery rate over groups; an empirical-Bayes estimate shrinks
each δ_g toward zero by its own noise, θ̂_g = τ̂²/(τ̂² + se_g²) · δ_g, with τ̂² by moments.

Groups are kept at ≥ 300 test rows (request type, agency) or ≥ 500 (neighbourhood).

### Verification

For the grouping *by request type*, M̃_g = ā_g by construction, so δ_g ≡ 0. The code returns
exactly 0.000 variance for that grouping. This is a check that the decomposition is doing
what it claims, not a finding.

### Result 3 — request-type mix does **not** explain where the model is weak

| Grouping | Groups | SD of MAE across groups | SD of group-specific part | % of variance from type mix | % group-specific | Survive BH |
|---|---|---|---|---|---|---|
| Request type | 118 | 13.07 d | 0 (by construction) | — | — | — |
| Agency | 12 | 7.79 d | 0.41 d | 93.6% | 0.3% | 1 of 12 |
| **Neighbourhood** | **206** | **2.34 d** | **2.34 d** | 100.9% | **99.6%** | **55 of 206** |

The neighbourhood row needs reading carefully. The two shares both sit near 100% because the
covariance term is large and negative (−2.76 of a total variance of 5.50). Request-type mix
and the neighbourhood-specific effect are **negatively correlated**: neighbourhoods whose mix
of request types predicts high error tend to have a *lower* place-specific error, and vice
versa. The two partly cancel.

The consequence is the opposite of what one would assume:

| | spread across 206 neighbourhoods |
|---|---|
| raw MAE | 5.82 → 23.96 days |
| after removing request-type mix (δ) | −7.23 → +11.51 days |
| after empirical-Bayes shrinkage | −7.00 → +6.89 days |

**Composition was masking neighbourhood differences, not creating them.** Reporting raw
per-neighbourhood MAE — which is what the mid-semester deck did — understates how unequally
the model performs across the city.

55 of 206 neighbourhoods have a place-specific effect that survives a Benjamini–Hochberg
correction at q = 0.05: 23 where the model is worse than its request mix predicts, 32 better.

### Result 4 — the model is optimistic almost everywhere, and that is not noise

The mid-semester deck reported "73 of 73 neighbourhoods where we are optimistic". That
claim is correct and is reproduced here. Two details have to be stated with it, because
the final deck uses a wider set of neighbourhoods and a different scale:

* **Threshold.** The deck's 73 neighbourhoods are those with ≥ 2,000 test rows. At that
  threshold MAE runs 5.82 – 15.69 days, exactly the deck's "5.8 – 15.7". The analysis here
  uses ≥ 500 rows, giving 206 neighbourhoods and a wider MAE range, 5.82 – 23.96 days. The
  low end is identical; the high end grows because smaller neighbourhoods are included.
* **Scale.** On the *day* scale (mean actual − predicted), 73 of 73 are optimistic, and
  so are all 73 under the random forest. On the *log* scale, which is the scale the models
  are fit on, it is 59 of 73. Both are true; they are different statements. The day scale
  is dominated by the long tail, so near-universal optimism there is close to automatic.

Tested properly, on the 206-neighbourhood set and the log scale:

* 186 of 206 have a positive mean log residual (model predicts shorter than actual);
* **170 of 206 are significantly optimistic after BH**; only 10 are significantly pessimistic.

The upgrade over the deck is therefore not the count. It is that the claim now carries a
test, a scale and a stated threshold.

### Result 5 — the finding does not depend on which of the two tied models is used

Neighbourhood δ computed from XGBoost (A) and from Random forest (B): Spearman ρ = **0.974**.

### Hardest request types (with intervals)

| Request type | n (test) | MAE (days) | 95% CI | Mean log residual | 95% CI |
|---|---|---|---|---|---|
| TRT-Traffic Sign Request | 436 | 122.6 | [112.7, 132.7] | +0.53 | [+0.28, +0.78] |
| TRT-Signal Timing | 392 | 113.1 | [100.9, 125.6] | +0.92 | [+0.79, +1.05] |
| TRT-New Traffic Sign | 460 | 110.6 | [100.2, 122.1] | +1.21 | [+1.06, +1.37] |
| FCCS-Refunds | 1,392 | 74.6 | [67.8, 80.9] | +0.47 | [+0.33, +0.60] |
| TRT-Sign Damaged/Sign Structure | 2,691 | 72.5 | [66.9, 78.4] | +1.10 | [+1.00, +1.19] |
| TRM-Street Repairs | 958 | 69.6 | [65.1, 74.2] | −0.49 | [−0.61, −0.38] |

A single headline MAE of 10.4 days averages over types whose own MAE runs from about
0.01 days to 123 days, and the intervals confirm those are real differences, not small-sample
noise.

---

## 3. What is different about the neighbourhoods we get wrong (`src/run_07_neighborhood_correlates.py`)
*Report §6; the in-data half of the proposal feedback's "correlation between neighborhood
characteristics and resolution time". The Census ACS join is the other half.*

Spearman correlations across the 206 neighbourhoods, bootstrap 95% intervals:

| Characteristic | ρ with place-specific error δ | 95% CI | ρ with optimism | 95% CI |
|---|---|---|---|---|
| mean resolution time in that neighbourhood | **+0.46** | [+0.35, +0.56] | **+0.51** | [+0.39, +0.62] |
| median resolution time | +0.37 | [+0.24, +0.49] | +0.25 | [+0.10, +0.39] |
| mean city deadline granted | +0.29 | [+0.14, +0.42] | −0.37 | [−0.49, −0.24] |
| share filed by phone | +0.20 | [+0.06, +0.34] | +0.19 | [+0.05, +0.33] |
| request volume | −0.07 | [−0.21, +0.07] | −0.15 | n.s. |
| share of slow request types | +0.06 | n.s. | +0.17 | [+0.02, +0.30] |

**Result 6.** The model is least accurate, and most optimistic, in the neighbourhoods where
service is genuinely slowest — after request-type mix has already been removed. Error is not
distributed at random across the city; it concentrates where waits are longest.

The 55 significant neighbourhoods, by sign:

* **Model worse than its request mix predicts** (23): Lakeland, Wilhelm Park, Ridgely's
  Delight, Washington Village/Pigtown, Millhill, Yale Heights, Gwynns Falls, Westport,
  Violetville, Rosemont, Hollins Market …
  Median resolution time 4.14 days.
* **Model better** (32): Upper Fells Point, South Baltimore, Patterson Park, Fells Point,
  Little Italy, Federal Hill, Otterbein, Tuscany-Canterbury, Butchers Hill, Mount Vernon …
  Median resolution time 2.86 days.

This is an association on 2025 test rows and nothing more. Several candidate explanations —
differences in reporting behaviour, in how completely work is recorded, in agency workload —
are properties of how a neighbourhood is *recorded* rather than how it is *served*, and the
311 file cannot separate them. That ambiguity belongs in the limitations section, and the ACS
join is what would let the association be stated in interpretable terms.

---

## 4. Does recalibration reduce drift, or only the average? (`src/run_06_drift.py`)
*Report §5 and §7. This is the analysis the mid-semester report feedback asked for directly.*

### Method

Monthly MAE and monthly mean log residual, for three approaches, with **paired** day-block
bootstrap intervals (B = 4,000). Recalibration is prequential and uses no future information:
a request filed in month m of 2025 gets its log prediction shifted by

    c_m = mean log residual over 2025 months strictly before m,     c_Jan = 0.

A two-month-lag variant is reported beside it, because a request's residual is only knowable
once it closes, so treating month m−1 as fully observed at the start of month m is optimistic
for the slowest requests.

Three statistics are compared, raw against recalibrated: **MAE**; **drift_SepNov**, the mean
log residual over the drifted quarter; and **drift_SD**, the SD of the monthly mean log
residual across the year (April and May excluded — the 2025 export is missing most of them,
3,085 and 11,140 rows against ~45,000 in a normal month).

### Monthly mean log residual, raw (positive = model predicts shorter than actual)

| | Jan | Feb | Mar | Apr* | May* | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Linear regression | .029 | .051 | .068 | .248 | .005 | .031 | .093 | .109 | .298 | .271 | .270 | .208 |
| Random forest (B) | .014 | .042 | .042 | .250 | .001 | −.035 | .070 | .062 | .284 | .300 | .283 | .206 |
| XGBoost (A) | .009 | .043 | .059 | .240 | −.021 | .003 | .065 | .073 | .286 | .280 | .286 | .209 |

\* thin months. All three approaches drift together from September onward — the deck's claim
that this is the city changing rather than a shortcoming of any one fit is supported by the
three curves being nearly identical.

### Result 7 — a clean dissociation

| Model | Statistic | Raw | Recalibrated | Reduction | 95% CI | Significant |
|---|---|---|---|---|---|---|
| XGBoost (A) | MAE | 10.409 | 10.454 | **−0.045** | [−0.056, −0.035] | yes (worse) |
| XGBoost (A) | drift Sep–Nov | 0.284 | 0.214 | **+0.069** | [+0.065, +0.074] | yes (better) |
| XGBoost (A) | drift SD | 0.119 | 0.094 | **+0.025** | [+0.021, +0.028] | yes (better) |
| Random forest (B) | MAE | 10.489 | 10.509 | −0.021 | [−0.030, −0.012] | yes (worse) |
| Random forest (B) | drift Sep–Nov | 0.289 | 0.226 | +0.063 | [+0.058, +0.068] | yes (better) |
| Random forest (B) | drift SD | 0.127 | 0.106 | +0.022 | [+0.018, +0.025] | yes (better) |
| Linear regression | MAE | 11.590 | 11.685 | −0.096 | [−0.111, −0.081] | yes (worse) |
| Linear regression | drift Sep–Nov | 0.281 | 0.190 | +0.090 | [+0.086, +0.095] | yes (better) |
| Linear regression | drift SD | 0.108 | 0.080 | +0.028 | [+0.022, +0.031] | yes (better) |

Every reduction in drift is significant; every change in MAE is significantly in the **wrong**
direction. The two-month-lag variant is weaker but the same sign throughout.

**Recalibration buys calibration and pays for it in accuracy.** The offset is a constant on
the log scale, so it lifts every prediction; that removes the systematic lateness but pushes
predictions above the truth for the many requests that close in a day or two, which is where
most of the day-scale MAE lives. A model can be made less systematically late *and* less
accurate at the same time, and reporting only MAE would hide this entirely — which is exactly
why the feedback asked for both statistics.

---

---

## 5. The controlled test the mid-semester deck left undone (`src/run_05_encoding_test.py`)
*Report §5, §6 and §8. Slide 18 of the mid-semester deck ended on "Hypothesis, not yet
tested. Next check: re-run the forest with native categorical encoding."*

### Method

The mid-semester observation was that the seven extra set-B columns **help** the forest
(10.84 → 10.49) and **hurt** XGBoost (10.41 → 10.83). The proposed explanation was that the
cause is not model class but how each model reads a categorical. That explanation could not
be tested as the experiment stood, because the two things were perfectly confounded: every
forest used integer codes and every booster used native partitioning.

A 2×2 factorial un-confounds them:

        {forest, boosting} × {integer codes, native categorical}

All four cells are built from the same library (XGBoost: `XGBRFRegressor` and
`XGBRegressor`), the same rows, the same split, the same subsampling. The quantity of
interest is not a cell's MAE but the **effect of adding the set-B columns inside that cell**,
MAE(set B) − MAE(set A), negative meaning the columns help. Paired day-block bootstrap
intervals, B = 4,000.

Tree size is held fixed *within* each model class — which is what the contrast needs, since
the encoding effect is read along a row — and deliberately **not** matched across classes.

### Result 8 — the hypothesis is confirmed: encoding, not model class

| | integer codes | native categorical |
|---|---|---|
| **forest** | **−0.286** [−0.338, −0.233] *help* | **+0.180** [+0.126, +0.245] *hurt* |
| **boosting** | −0.006 [−0.029, +0.019] *no effect* | **+0.227** [+0.178, +0.291] *hurt* |

* Main effect of **encoding** (native − codes): **+0.349 days**
* Main effect of **model class** (boosting − forest): +0.163 days
* Interaction: −0.233 days

The sign of the effect tracks the **encoding** column: both native cells are significantly
harmed by the extra columns, neither codes cell is. The encoding main effect is roughly
twice the model-class main effect. The forest, given native categoricals, stops benefiting
from the seven columns and starts being damaged by them — which is the prediction the deck
made and could not check.

**Validity check.** Forest + codes + set A scores 10.838 here against 10.843 for the tuned
scikit-learn random forest in the main table. The substitute forest is a faithful stand-in,
so the cells are comparable to the models reported elsewhere.

### Result 9 — and a methodological warning worth reporting (§8)

The first version of this experiment held tree depth at 8 across all four cells, in the name
of keeping everything equal. That choice **reversed the conclusion**: it put the encoding and
model-class main effects at +0.377 and +0.324, i.e. roughly equal, which reads as "the
hypothesis is only half right". It is kept as `results/encoding_2x2_*_depth8.csv`.

The depth-8 forest cells score 11.41 and 10.93, against 10.84 for the tuned forest. A forest
works by averaging deep, overfitting trees; a depth-8 "forest" is not one, and an
underpowered forest cannot show the benefit it would otherwise get from extra columns.
**Holding a hyperparameter equal across arms is not automatically the controlled choice** —
here it crippled one arm and inverted the finding. The contrast that matters is within a row,
where depth *is* held fixed.

---

## 6. Can any 2024-only validation scheme rank 2025? (`src/run_04_rolling_origin.py`)
*Report §5 and §8. Slide 19 of the mid-semester deck listed "Replace the validation design —
rolling origin" as step 1, the item blocking everything else. This tests that proposal
instead of assuming it.*

### Method

Seven configurations whose 2025 test MAE is already known are re-fit under each candidate
validation scheme. Every scheme uses **2024 rows only**, so none of them touches the test
year. Each scheme produces a ranking of the seven; the scheme is then scored by

* **Spearman ρ** between its ranking and the true 2025 ranking, and
* **regret** — how much worse, in 2025 MAE, the configuration it picks is than the best one.

### Result 10 — none of them works, rolling origin included

True 2025 ordering, best first: XGB A (10.409), XGB B cat16 λ10 (10.467), RF B (10.487),
XGB B cat8 λ50 (10.608), XGB B (10.826), RF A (10.868), XGB B MAE objective (11.162).

| Validation scheme | Spearman ρ vs 2025 | Picks | Regret (days) | Picks the winner |
|---|---|---|---|---|
| mid-semester: Jan–Sep → Oct–Dec (gap 0) | **−0.321** | XGB B, MAE objective | **+0.753** | no |
| 3-month gap: Jan–Jun → Oct–Dec | −0.143 | XGB B, MAE objective | +0.753 | no |
| 6-month gap: Jan–Mar → Oct–Dec | −0.107 | RF B | +0.078 | no |
| rolling origin, 3 folds, no gap | **+0.036** | RF B | +0.078 | no |
| rolling origin, 2 folds, 3-month embargo | −0.429 | RF B | +0.078 | no |

**0 of 5 schemes pick the 2025 winner.** Every rank correlation is either negative or
indistinguishable from zero; the best is +0.036, which carries no information. Rolling
origin — the fix the mid-semester deck proposed as step one — does not fix it.

### Two things the table says, and they are not the same thing

1. **Ranking is impossible from one training year.** No arrangement of 2024 into training
   and validation windows recovers the 2025 ordering. The explanation first offered here —
   that a within-2024 scheme estimates generalisation across *months* while the test year
   measures it across *years*, with the 2025 drift of section 4 separating them — was a
   conjecture that two years of data could not test. Section 7 tests it with a third year
   and **refutes it**: an across-year scheme does no better, and section 8 shows the drift
   is not the mechanism. The actual reason is simpler and worse — the ranking of these
   seven models is not stable from one year to the next.

2. **The practical cost of that failure is small, for the better schemes.** Three of the
   five pick RF B, at a regret of +0.078 days — and section 1 showed that exact difference,
   RF B against XGB A, has a 95% interval of [−0.018, +0.178] and is **not significant**.
   A scheme that cannot rank can still avoid a disaster.

### Result 11 — the disaster is informative

The two schemes that pick badly (regret +0.753) are the two with the shortest gap between
training and validation, and both pick the **MAE-objective** model. That model wins on
validation because the validation metric *is* MAE and it is optimising it directly on a
period adjacent to its training data. Widening the gap removes that pick. **A validation
period adjacent to the training period rewards a model for fitting the adjacency.**

---

## 7. A third year, and the end of the validation story (`src/run_08_year_boundary.py`)
*Report §5, §7 and §8. Section 6 could not distinguish "within-2024 validation is the wrong
design" from "no validation design works here", because both predict the same observed
failure. Separating them needs a year the project had never used.*

### New data

The 2023 raw CSV was never kept in the repo and the 2024/2025 CSVs had been deleted, so 2023
was pulled from the Open Baltimore ArcGIS FeatureServer
(`src/fetch_2023.py`, 1,025,029 records, 513 paged requests, 0 duplicate primary keys, full
1 Jan – 31 Dec coverage) and put through the **identical** notebook-01 funnel
(`src/clean_2023.py`).

| | 2023 | 2024 | 2025 |
|---|---|---|---|
| raw rows | 1,025,029 | 1,081,868 | 931,323 |
| after cleaning | 483,406 | — | — |
| in the `sla_days` ∈ [0,120] window | **480,552** | 489,223 | 434,299 |
| share of raw retained by the funnel | 47.2% | 46.3% (2024+2025 combined) | |

The funnel behaves the same way on a year it was not written for, which is itself a check on
the cleaning rules. Two differences are recorded: the API returns dates as epoch
milliseconds rather than `%m/%d/%Y %I:%M:%S %p` strings (verified against six surviving 2024
rows — offset exactly 0.0 h, so the conversion introduces no shift), and 2023's
`Neighborhood` field contains 804 values absent from 2024/2025, a mix of superseded names
("Butcher's Hill") and address text ("N HOLLIDAY ST"), covering 1.81% of 2023 rows. All 280
of the 2024/2025 neighbourhood values are present in 2023.

### Method — and why four arms, not two

The request-type vocabulary is built from the **training** year only, never the scored year.
The subtler point is where each XGBoost round count comes from. A round count chosen by
early stopping on the very rows an arm is scored on is a peek. A *validation scheme* is
entitled to that peek — looking at the validation set is what it is for — but a *ground
truth* is not, so the two uses need separate fits:

| Arm | Train | Round count from | Scored on |
|---|---|---|---|
| `truth_2025` | all 2024 | 2024 Jan–Sep → Oct–Dec | 2025 (reproduces §0 and §6) |
| `truth_2024` | all 2023 | 2023 Jan–Sep → Oct–Dec | 2024 |
| `valid_cross` | all 2023 | early stop on 2024 | 2024 |
| `valid_within23` | 2023 Jan–Sep | early stop on Oct–Dec | 2023 Oct–Dec |

### Result 12 — the model ordering is not stable from year to year

MAE by arm, rank in brackets. Only the *ranking* is comparable across columns; the levels
are not, because each column scores a different year.

| Configuration | `truth_2025` | `truth_2024` | `valid_cross` | `valid_within23` |
|---|---|---|---|---|
| XGB A | **10.409 [1]** | 9.254 [6] | 9.282 [7] | 9.109 [5] |
| XGB B, cat16 λ10 | 10.467 [2] | 9.186 [3] | 9.217 [5] | 8.801 [3] |
| RF B | 10.487 [3] | 9.127 [2] | 9.127 [2] | 9.113 [6] |
| XGB B, cat8 λ50 | 10.608 [4] | 9.250 [5] | 9.187 [4] | 8.789 [2] |
| XGB B | 10.826 [5] | 9.190 [4] | 9.130 [3] | 9.051 [4] |
| RF A | 10.868 [6] | 9.274 [7] | 9.274 [6] | 9.425 [7] |
| XGB B, MAE objective | 11.162 [7] | **8.980 [1]** | **8.949 [1]** | **8.760 [1]** |

| Question | Comparison | Spearman ρ | Picks | Regret | Picks winner |
|---|---|---|---|---|---|
| **A1** Is the ordering stable across years? | `truth_2024` → `truth_2025` | **−0.179** | XGB B, MAE obj | +0.753 | no |
| **A2** Is across-year validation usable? | `valid_cross` → `truth_2025` | **−0.536** | XGB B, MAE obj | +0.753 | no |
| **B** Does within-year validation fail a year earlier too? | `valid_within23` → `truth_2024` | **+0.536** | XGB B, MAE obj | **+0.000** | **yes** |
| **D** How much does the peek move the ranking? | `valid_cross` → `truth_2024` | +0.857 | XGB B, MAE obj | +0.000 | yes |

Read in order these say something quite different from section 6:

1. **A1 is the finding.** Two clean across-year experiments, run under the same honest
   protocol one year apart, rank the seven models at ρ = −0.179 — no better than chance and
   if anything backwards. The ranking itself does not persist. **This is not a defect of any
   validation design; it is a property of the problem.** No scheme can recover an ordering
   that is not there to recover.
2. **A2 refutes section 6's conjecture.** An across-year scheme — the thing section 6
   implied was missing — scores ρ = −0.536 against 2025, *worse* than the best within-2024
   scheme (+0.036). Crossing a year boundary does not help.
3. **B is the surprise, and it exonerates the mid-semester design.** The scheme the deck
   blamed — train Jan–Sep, validate Oct–Dec, no gap — works perfectly when shifted back a
   year: ρ = +0.536 against the 2024 outcome, and it picks the true 2024 winner with zero
   regret. The design was never the problem. *The 2025 test year is the anomaly.*
4. **D bounds the peek.** `valid_cross` and `truth_2024` differ only in where the round
   count came from; they agree at ρ = +0.857 and pick the same winner. Early stopping on the
   scored rows shifts the ranking but does not manufacture the conclusion — a first version
   of this experiment reused `valid_cross` as ground truth for question B, which is wrong,
   and D shows how much that mistake was worth.

The single configuration driving all of it: **XGBoost with the MAE objective is the best of
the seven on 2024 (8.980) and the worst on 2025 (11.162).** Every honest protocol — the five
within-2024 schemes of section 6, the within-2023 scheme, and the across-year scheme — points
at it. On 2024 that is the right answer. On 2025 it is the worst available answer.

---

## 8. Is the autumn drift a season, or a 2025 event? (`src/run_09_drift_recurrence.py`)
*Report §6 and §7. Section 4 answered the mid-semester report feedback with one test year.
A third year turns that answer into a replication — and tests whether the drift explains
Result 12.*

### Result 13 — the drift does not recur

Monthly mean `log1p(resolution days)`, model-free (no model involved, so no model can be
blamed):

| | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023 | 1.517 | 1.456 | 1.448 | 1.492 | 1.544 | 1.543 | 1.619 | **1.688** | 1.601 | 1.565 | 1.473 | 1.540 |
| 2024 | 1.576 | 1.565 | 1.547 | 1.534 | 1.584 | 1.654 | 1.741 | **1.749** | 1.663 | 1.663 | 1.574 | 1.526 |
| 2025 | 1.477 | 1.586 | 1.569 | *1.887* | *1.557* | 1.571 | 1.710 | 1.705 | **1.797** | **1.745** | **1.726** | 1.631 |

*(2025 April and May are the thin months — 3,085 and 11,140 rows against ~45,000 elsewhere —
and are excluded from every drift statistic.)*

There **is** a real season: July–August is the slow period in all three years. 2023 and 2024
then come back down through the autumn — November is the *fastest* month of 2023 (1.473) and
near the fastest of 2024 (1.574). 2025 does not come down. Its Sep, Oct and Nov are the
highest Sep, Oct and Nov of the three years, and September 2025 exceeds its own August peak.

The model-based version, same models and same statistic as section 4, one year apart:

| Mean log residual, XGBoost (A) | Sep–Nov | Jan/Feb/Mar/Jun | Rise |
|---|---|---|---|
| 2024, trained on 2023 | +0.072 | +0.110 | **−0.037** |
| 2025, trained on 2024 | +0.284 | +0.028 | **+0.255** |

**The autumn drift is a 2025 event, not a recurring season.** In 2024 the autumn residual is
if anything *below* the first half of the year. This matters for the prescription: a seasonal
term learned from history would not have helped, because there was no autumn season to learn.

### Result 14 — recalibration on a year with no drift makes things worse, both ways

Section 4's prequential scheme, re-run with 2024 as the test year and the same paired
day-block bootstrap (B = 4,000). Reduction > 0 means recalibration *improves* that statistic.

| Statistic | 2025 (section 4) | 2024 (replication) |
|---|---|---|
| MAE | −0.045 [−0.056, −0.035] — significantly worse | −0.124 [−0.139, −0.109] — significantly worse |
| `drift_SepNov` | **+0.069** [+0.065, +0.074] — significantly better | +0.085 [+0.084, +0.085] — "better" |
| `drift_SD` | **+0.025** — significantly better | **−0.018** [−0.022, −0.011] — significantly **worse** |

The `drift_SepNov` improvement on 2024 is an artefact and should be reported as one: 2024's
residuals are uniformly positive (+0.015 to +0.127), so subtracting a trailing mean removes a
constant bias and necessarily pulls Sep–Nov toward zero. It is not drift reduction, because
there is no drift. The honest statistic is `drift_SD`, the spread of the monthly residual
across the year — and its **sign flips**: recalibration significantly *reduces* month-to-month
instability on 2025 (+0.025) and significantly *increases* it on 2024 (−0.018), while costing
MAE in both years.

This is a direct, two-year answer to the mid-semester report feedback, which asked whether
recalibration "meaningfully reduces temporal drift rather than merely improving performance on
one test period". It does reduce drift — but only on a year that has drift. On a stable year
it is a treatment applied to a patient who is well, and it damages both accuracy and
stability. Recalibration is therefore not a default; it needs a drift detector in front of it.

### Result 15 — the drift does **not** explain Result 12

The obvious story — 2025's autumn shift is what reverses the model ranking — is wrong, and
checking it was worth the fit. Monthly MAE gap between the MAE-objective model and XGB A, in
each test year (negative = MAE objective wins):

| | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| on 2024 (trained 2023) | +0.06 | −0.00 | −0.04 | −0.17 | −0.49 | **−0.52** | **−0.43** | **−0.60** | −0.29 | −0.30 | −0.06 | −0.23 |
| on 2025 (trained 2024) | +0.25 | +0.24 | +0.38 | *+0.24* | *+0.42* | **+1.14** | **+1.29** | **+1.67** | +0.77 | +0.42 | +0.41 | +0.55 |

The reversal is **wholesale, not seasonal**: the MAE objective wins in 11 of 12 months on
2024 and loses in 12 of 12 on 2025. And it is concentrated in **June–August**, not Sep–Nov —
Sep–Nov holds 28.3% of the non-thin 2025 rows but carries only 20.3% of the total MAE gap,
i.e. less than its share. The drifted quarter is where the two models are *most* alike.

So the honest statement for the report is that 2025 differs from 2023 and 2024 in at least
two separate respects — an autumn level shift that does not recur (Result 13) and a summer
reversal of which objective function generalises (Result 15) — and that these are not the
same phenomenon. What makes the 2025 summer behave differently is not something these data
settle. One candidate that must be named as a limitation rather than an explanation: the 2025
export is missing most of April and May, and a hole of that size, if it is not missing at
random, changes which requests are present in the months that follow.

---

## 9. External validation, and what the tree advantage actually rests on
*Report §5, §6 and §8. `notebooks/06_louisville.ipynb` (Mani) repeats the whole analysis on
Louisville Metro 311; `src/run_10_matched_features.py` is the controlled comparison the two
notebooks leave undone.*

### Mani's result

Louisville Metro publishes a comparable 311 feed (96,313 cleaned 2024 requests, 120,731 in
2025). Run through the same protocol — train 2024, tune on Oct–Dec, score 2025 once — the
headline Baltimore finding **reverses**:

| | Baltimore 2025 MAE | Louisville 2025 MAE |
|---|---|---|
| Median of each request type | 11.915 | 20.251 |
| Linear regression | 11.590 | 20.236 (interval covers 0 vs the type median) |
| Random forest, set B | 10.489 | 20.405 — **+0.154 worse** than the type median |
| Gradient boosting, set A | 10.409 | 20.885 — **+0.634 worse** |

In Baltimore the trees beat the lookup table by ~1.5 days. In Louisville every tree is
*worse* than it. Louisville is also a harder and dirtier problem: ~10% of non-information
requests were still open and dropped, and **6% of closed requests exceeded 365 days** against
well under 1% in Baltimore, so the censoring concern from the proposal feedback bites much
harder there.

### Result 16 — the reversal is the deadline column, not the city

That notebook records the reason the comparison is not clean: *"Baltimore also used the city
deadline and the filing hour. Louisville does not publish a deadline... so those two columns
are absent rather than filled in."* Louisville's trees therefore ran without `sla_days`, the
most informative Baltimore feature. Two explanations fit equally well — the cities differ, or
the feature sets differ — and they have opposite implications.

Refitting **Baltimore** on the Louisville-matched set (request type, month, weekday only),
with paired day-block intervals:

| Feature set | Random forest | Gradient boosting |
|---|---|---|
| Baltimore set A (full) | **−1.072** [−1.137, −0.993] beats | **−1.506** [−1.580, −1.430] beats |
| Louisville-matched | **+0.100** [+0.032, +0.166] **loses** | −0.117 [−0.170, −0.064] barely beats |

**Remove the deadline and the filing hour, and Baltimore becomes Louisville.** 92% of the
boosting advantage disappears (−1.506 → −0.117) and the random forest flips sign and loses to
the lookup table, exactly as in Louisville — Baltimore-matched RF at +0.100 [+0.032, +0.166]
against Louisville RF B at +0.154 [+0.088, +0.219], intervals substantially overlapping.

So the external-validation claim has to be restated. It is **not** "trees fail in Louisville".
It is:

> The entire measured advantage of the tree models over a per-request-type lookup table is
> carried by one administrative column — the deadline the city itself attaches to the request
> — plus the hour of filing. Louisville does not publish a deadline, so there is nothing there
> for a tree to find beyond what the type median already encodes.

A residual city difference remains and should not be denied: Louisville's boosting is +0.634
where Baltimore-matched boosting is −0.117, a gap of ~0.75 days. But it is an order of
magnitude smaller than the deadline effect, and for the random forest it nearly vanishes.

This is a direct, mechanistic answer to the mid-semester presentation feedback, which
suggested that *"nonlinear relationships and interactions among predictors may contain useful
information that a simple linear model does not capture."* They do — but the useful
information is almost all **one feature**, and what the trees extract from it beyond the
linear model, not a rich web of interactions among many predictors.

It also explains Result 12. If every one of the seven configurations is mostly re-expressing
the same thin signal from the same single column, there is little real difference between them
for a validation scheme to detect — which is why their ordering does not survive a change of
year.

### A caveat on Mani's intervals

`notebooks/05_group_error.ipynb` and `06_louisville.ipynb` use the iid normal interval,
`mean ± 1.96·sd/√n`. Section 1 measured a **design effect of about 3.2** on the Baltimore test
set from day-level clustering, so those half-widths are roughly 3.2× too narrow. Widening
Louisville's by that factor: RF A (+0.497), GB A (+0.634) and GB B (+0.691) all survive, but
**RF B (+0.154 [+0.088, +0.219]) becomes [−0.057, +0.365] and no longer excludes zero.** The
design effect was measured on Baltimore, not Louisville, so this needs recomputing on
Louisville rows rather than scaling — but the claim "each paired interval lies entirely above
zero" should not be presented until it is.

---

## Summary of what changed from the mid-semester position

| Mid-semester claim | Status after these analyses |
|---|---|
| The two tree models are tied, 0.08 apart, "near our 0.05-day noise floor" (slide 21) | **Conclusion holds, reasoning replaced.** Difference +0.079 d, 95% CI [−0.018, +0.178]. The deck never said where 0.05 came from; it happens to sit almost exactly on the day-block *standard error* for this comparison (0.0501). But an SE is not a decision threshold — the 95% half-width is ±0.098, twice that. The iid SE is 0.0096, five times smaller; computed that way the floor would have made the two models look clearly different. |
| The same seven columns help the forest and hurt XGBoost | **Confirmed statistically.** +0.355 [+0.294, +0.412] and −0.417 [−0.478, −0.360]. |
| Hypothesis: the cause is encoding, not model class — untested | **Tested and confirmed.** Encoding main effect +0.349 d vs model class +0.163 d; the sign tracks encoding. |
| "73 of 73 neighbourhoods where we are optimistic" | **Correct, on the day scale, at ≥2,000 test rows.** On the log scale and 206 neighbourhoods: 186 of 206, 170 significant after BH. |
| Neighbourhood MAE spread 5.8–15.7 days | **Correct at that threshold.** Removing request-type mix *widens* the spread to −7.2 to +11.5; composition was masking the differences. |
| Validation ranked choices backwards four times; rolling origin is step one to fix it | **The fix fails.** 0 of 5 schemes pick the winner; every ρ ≤ +0.036. |
| The validation *design* is what broke | **Refuted.** The same design works a year earlier (ρ = +0.536, zero regret on 2024). The model ordering itself is unstable across years (ρ = −0.179 between two clean across-year experiments), so no design can rank them. |
| Across-year validation would fix it (section 6's conjecture) | **Refuted.** Train 2023 → validate 2024 scores ρ = −0.536 against 2025, worse than the best within-2024 scheme. |
| Drift is the city changing, no model class fixes it | **Supported**, and recalibration significantly reduces drift while significantly worsening MAE. |
| Implicitly: the Sep–Nov drift is a season | **Refuted.** 2024's autumn residual is *below* its first half (−0.037 vs +0.255 in 2025). The drift is a 2025 event, and it does **not** explain the ranking reversal, which sits in June–August. |
| Recalibration is a reasonable default | **No.** On 2024, a year without drift, it significantly worsens both MAE *and* month-to-month stability. It needs a drift detector in front of it. |
| Trees beat the lookup table by ~1.5 days because they capture nonlinearity and interactions | **Restated.** 92% of that advantage is carried by one column — the city's own deadline — plus the filing hour. Strip those two and the forest *loses* to the lookup table (+0.100 [+0.032, +0.166]). |
| The result does not replicate on a second city (Louisville) | **True but confounded.** Louisville publishes no deadline. Baltimore without a deadline reproduces Louisville's reversal, so it is a feature-availability finding, not a city finding. |
