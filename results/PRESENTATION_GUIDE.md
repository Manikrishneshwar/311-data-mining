# Final presentation — guideline

Team Chingu. Companion to `results/FINDINGS.md`, which holds the numbers and the methods.

---

## 1. What the course asks a final project to communicate

Nine elements. The deck must visibly hit all nine; the report carries the detail. One
sentence in the course brief changes how we should frame the whole talk:

> *"A successful project is not required to produce a positive, definitive, or expected
> result. Careful analysis of an unsuccessful approach can be an important research outcome."*

Our strongest material is a set of things that did **not** work: a validation design that
ranked choices backwards, a feature set that helps one model and hurts another, a
recalibration that fixes drift and costs accuracy. Those are not apologies to be buried at
the end. They are the result.

| # | Required element | Where it lands |
|---|---|---|
| 1 | Research question | slide 2 |
| 2 | Motivation and significance | slide 2, and the equity finding on slide 16 |
| 3 | Data and preparation | slides 4–5 (censoring is part of preparation) |
| 4 | Methods | slides 6–8 |
| 5 | Results and supporting evidence | slides 9, 12–17 — "evidence" now means intervals |
| 6 | Interpretation | slides 13–17 |
| 7 | Limitations and uncertainty | slides 5, 10, 18 |
| 8 | What did not work | slides 10–11, 17 |
| 9 | Conclusions and future work | slides 3, 19 |

---

## 2. The three things an audience should leave with

Lead with these on slide 3 and return to them on slide 19. Everything else is support.

1. **Both tree models beat a per-request-type lookup table by about 1.5 days, and are
   statistically tied with each other** — 0.079 days apart, 95% CI [−0.018, +0.178].
2. **Where the model fails is not random: it fails in the neighbourhoods that already wait
   longest** (ρ = +0.46 between place-specific error and that neighbourhood's own mean
   resolution time), and it is significantly optimistic in 170 of 206 neighbourhoods.
3. **The ranking of our models is not stable from one year to the next, so no validation
   design can pick between them.** Two clean across-year experiments, a year apart, agree at
   ρ = −0.179. The design we blamed at mid-semester works perfectly a year earlier (ρ =
   +0.536, zero regret on 2024) — 2025 is the anomaly, not the method. We bought a third
   year of data to find this out.

---

## 3. Slide-by-slide

22 slides for 20 minutes. Numbers in brackets are the pacing target — see §5.

| # | Slide | Content | Element |
|---|---|---|---|
| 1 | Title | | |
| 2 | The question | Three sub-questions; "a resident is told a deadline, not an estimate" | 1, 2 |
| 3 | **Three findings, up front** | The three above. Do not build to them. | 9 |
| 4 | Data and cleaning | Funnel; label the stages **957,169 / 931,339 / 923,522** so the three numbers in the report and deck agree | 3 |
| 5 | **Censoring** | 20,469 open requests dropped. Right-censored, not missing. KM vs naive median. *(Mani)* | 3, 7 |
| 6 | **Formal definition** | T = C − O; what we estimate; exp(ŷ)−1 from a log least-squares fit is the conditional **median**, not the mean *(Mani)* | 4 |
| 7 | **Metrics** | What each one estimates; why MAE is the coherent headline given that estimand; why day-scale R² is tail-dominated | 4 |
| 8 | Four models, one split | Train 2024, score 2025 once; sets A and B | 4 |
| 9 | **Results with intervals** | Full table + paired differences. **Replace "0.05-day noise floor" with the CI.** | 5 |
| 10 | **How we measure uncertainty** | Paired day-block bootstrap; design effect ≈ 3.2; the iid bootstrap was understating by ~3× | 4, 7 |
| 11 | **Failure 1: validation ranked backwards** | The mid-semester quarter picks the *worst* of seven configurations: regret +0.753 d, ρ = −0.32 | 8 |
| 12 | **The fix we proposed does not work** | 5 schemes, 0 pick the winner, every ρ ≤ +0.036. But 3 land on RF B, regret +0.078 d — which our own CI says is not significant. | 5, 8 |
| 13 | **So we bought a third year** | Downloaded 2023 from the ArcGIS API (1,025,029 rows) and ran the *same* funnel: 480,552 usable rows, 47.2% retained vs 46.3%. One slide — it is a method, not a result. | 3, 8 |
| 14 | **Failure 4: it was never the design** | The 2×2 of arms. Same scheme, one year earlier: ρ = +0.536, **zero regret**. Across-year validation: ρ = −0.536, *worse*. Two clean across-year runs agree at ρ = −0.179. **The ordering is unstable; 2025 is the anomaly.** | 5, 7, 8 |
| 15 | **Controlled test: the 2×2** | forest/boosting × codes/native. Encoding effect +0.349 d vs model class +0.163 d — the hypothesis holds. | 5, 6 |
| 16 | **Failure 3: how we nearly got the 2×2 wrong** | Holding depth equal across arms crippled the forest and inverted the finding | 8 |
| 17 | **Subgroup I: request type** | MAE from 0.01 to 123 days, with intervals. "10.4 days" averages over unequal cases. | 5, 6 |
| 18 | **Subgroup II: neighbourhood** | Composition *masks* the differences: raw 5.8–24.0 → δ −7.2 to +11.5; 55 of 206 survive BH | 5, 6 |
| 19 | **Where we fail, and who lives there** | δ vs mean resolution time, ρ = +0.46; the two name lists; ACS *(Mani)* | 2, 6 |
| 20 | **Failure 2: recalibration, and its replication** | 2025: reduces drift, worsens MAE — a dissociation. 2024: the drift isn't there (autumn rise −0.037 vs +0.255), and recalibration significantly worsens **both** MAE and stability. **Sign flip. It needs a drift detector in front of it.** | 7, 8 |
| 21 | Limitations | Censoring residue, drift, administrative closures, reporting-behaviour confound, multiplicity, **the April–May 2025 hole — now a prime suspect, since the June–August reversal is where the ranking actually flips**, 2023 neighbourhood vocabulary (1.81% of rows), bootstrap assumes day-level exchangeability | 7 |
| 22 | Conclusions and next | Return to the three; a drift detector; what we would do with a fourth year | 9 |

**If the slot is 15 minutes:** cut 16 (fold into 15), merge 11+12, merge 17+18, fold 13 into 14.
18 slides. Do **not** cut 14 — it is the strongest "careful analysis of an unsuccessful
approach" item in the deck, which is exactly what the brief rewards.

---

## 4. Rules for the slides themselves

* **Every comparison on a results slide carries an interval.** The course asks for
  "results and supporting evidence"; a point estimate is a result, an interval is evidence.
* **Never state a difference as meaningful without saying which bootstrap it came from.**
  The iid/day-block gap is a factor of three and it is a finding in its own right.
* **Name what is not ours.** Slide 5, 6 and the ACS half of 17 are Mani's analyses.
* **Three numbers must agree everywhere** — 957,169 (service requests, before requiring a
  close date), 931,339 (cleaned file), 923,522 (modelled, after the 0–120 day deadline
  filter). The current report says the models use 957,169; they use 923,522.
* **Delete the noise-floor sentence.** It is arithmetically wrong (0.08 > 0.05) and it is
  superseded by the CI, which reaches the same conclusion properly.
* Two slides may be one idea each. Slide 3 and slide 19 are allowed to be nearly identical.

---

## 5. Delivery — the one thing we were told to change

Mid-semester feedback: *"you spoke too quickly in early slides, you slowed down to a good
pace after the first 5 minutes or so. The presentation is not a race, take your time
especially when you have a good story."*

* **Slides 1–8 get 8 of the 20 minutes.** That is one minute per slide through the setup —
  roughly half the rate we used mid-semester. Write the time budget on the speaker notes.
* **Rehearse with a timer, twice, out loud.** Mark the clock target on slides 3, 8 and 14.
  If slide 8 arrives before minute 7, slow down rather than add material.
* Slide 3 is the slide to deliver slowest. It is the whole talk in thirty seconds and the
  audience has not warmed up yet.
* Decide in advance who presents which block and rehearse the handover; a handover is where
  pace resets fastest.

---

## 6. Questions to have an answer ready for

| Likely question | Short answer |
|---|---|
| "Why is R² so low (0.16) if MAE improved?" | Day-scale R² is dominated by the long tail; the estimand is a conditional median. R² on the log scale we actually fit is 0.36. |
| "Isn't dropping open requests a problem?" | Yes — that is slide 5. They are right-censored; we quantify the bias rather than ignore it. |
| "Why not just use native categoricals everywhere?" | That is the 2×2 on slide 13; we ran it rather than assuming. |
| "Your two best models differ by 0.08 days — is that real?" | No. CI [−0.018, +0.178] contains zero. We report them as tied. |
| "Could the neighbourhood differences be reporting behaviour?" | Possibly, and we cannot separate it from the 311 file alone. Stated as an association; ACS is the next step. |
| "Why did recalibration make MAE worse?" | A constant log-scale offset lifts every prediction; most day-scale error lives in requests that close in a day or two. |
| "What would you do with another month?" | ACS join, censoring-aware model (AFT), and a validation design that spans a year boundary. |

---
