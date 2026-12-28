# TRAIN_REPORT — real stall-risk model (`C_blend_90`)

Everything in this file is a **measurement on the real Kaggle `data/train.csv`**
(14,993 rows / 5,595 rescuers), not a simulation. The synthetic `--smoke` run is a
different, clearly-labelled thing and none of its numbers appear here.

The shipped recipe is `C_blend_90` of `reports/ablation_upgrade.md`:
**0.90 × regularised LightGBM on the 49-column listing matrix + 0.10 × in-fold
TF-IDF `LogisticRegression` on `Description`**, Platt-calibrated.

Artefacts produced by the run:

| File | What it is |
|---|---|
| `artifacts/model.joblib` | The shipped bundle (620 KB): `PetFinderRiskModel` (46 numeric + 3 native categorical features, LightGBM + TF-IDF text head, `text_weight_ = 0.10`, 343 trees), the Platt `calibrator` (`a = 1.1543`, `b = +0.0967`), the full metrics dict, fold AUCs, error analysis, reliability table, library versions and a policy snapshot. |
| `artifacts/metrics.json` | The same numbers as plain JSON (`trained_at`, `smoke`, `best_variant`, `selected_protocol`, `protocols`, `variants`, `fold_aucs`, `calibration`, `reliability`, `error_analysis`, `examples`, `data`, `brief_reference`). |
| `artifacts/train_log.txt` | Console log of the run. |

Command that produced them (exit code 0):

```bash
python notebooks/train_model.py --data data/train.csv
```

Run metadata: `trained_at = 2026-12-28T12:42:17+00:00`, `smoke = false`,
`rows = 14993`, `rescuers = 5595`, positive rate (`AdoptionSpeed == 4`) `= 28.0%`,
**49 design-matrix columns**, LightGBM `n_estimators = 4000` capped by early stopping
at **343 trees** (`learning_rate = 0.02`, `num_leaves = 15`, `min_child_samples = 40`,
`subsample = 0.8`, `colsample_bytree = 0.8`, `reg_lambda = 1.0`), text head
`max_features = 20000` word 1–2-grams, `min_df = 3`, sublinear tf; `lightgbm 4.7.0`,
`scikit-learn 1.10.0`, `pandas 3.1.2`, `numpy 2.5.5`.

---

## 1. The two protocols (never blended)

| Protocol | Split | What it means |
|---|---|---|
| `cold_start` — **PRIMARY** | `GroupKFold(5)` grouped by `RescuerID` | No rescuer appears in both train and validation, so every scored listing comes from a rescuer the model has never seen and `rescuer_total_posts` is constant (cold-start value `1`) on the validation side. This is what a brand-new rescuer looks like in production, and 50.8% of the animals in this dataset come from accounts with 1–5 listings. |
| `warm_history` — SECONDARY / OPTIMISTIC | `StratifiedKFold(5)` on rows | The same rescuer can appear in train and validation, so `rescuer_total_posts` is informative. It overstates production accuracy and exists only to quantify how much rescuer history would be worth. |

Consequences that are visible in the numbers below:

- The rescuer-history variant (`D_rescuer_history`) is **only trained under
  `warm_history`**. Under `cold_start` the feature is a constant, so training it there
  would be a no-op dressed up as a result.
- The **artifact is always selected on `cold_start`**, and only among the variants that
  implement the DataFrame contract `core/scoring.py` needs (`B_listing_features`,
  `C_blend_90`).
- Anti-leakage: the TF-IDF vocabulary, the text head, the early-stopping probe, the
  LightGBM trees and the rescuer-count table are all fitted **inside each fold**; no
  fold ever sees its own validation rows (or their rescuers, in `cold_start`).

---

## 2. Results — `cold_start` (PRIMARY, the quotable table)

Lift is relative to the 28.0% stall base rate.

| variant | AUC | PR-AUC | Brier | Top 5% (lift) | Top 10% (lift) | Top 20% (lift) | fold AUC min–max |
|---|---|---|---|---|---|---|---|
| `logreg_numeric` (baseline) | 0.7373 | 0.5188 | 0.1724 | 66.9% (2.39x) | 62.1% (2.22x) | 55.7% (1.99x) | 0.7240–0.7576 |
| `text_only` (TF-IDF) | 0.6277 | 0.3713 | 0.1952 | 43.1% (1.54x) | 41.9% (1.50x) | 38.9% (1.39x) | 0.6149–0.6418 |
| `B_listing_features` (LightGBM, 49 cols) | 0.7510 | 0.5436 | 0.1680 | 69.6% (2.49x) | 65.5% (2.34x) | 59.2% (2.11x) | 0.7436–0.7585 |
| **`C_blend_90`** ← shipped | **0.7542** | **0.5470** | **0.1676** | **71.1% (2.54x)** | **65.9% (2.35x)** | **59.1% (2.11x)** | 0.7479–0.7624 |

Per-fold OOF AUCs of the shipped variant: `0.7601, 0.7479, 0.7556, 0.7624, 0.7519`.

Read it honestly:

- The model clears its own baseline (`logreg_numeric`, 0.7373) by **+0.0169 AUC** and by
  a visible margin on the metrics that matter for a fixed voucher budget:
  **Top-10% 65.9% vs 62.1%**, Top-5% 71.1% vs 66.9%.
- The headline claim supported by this run is **"the worst-ranked 10% of listings are
  stalled 65.9% of the time vs. 28.0% for random picks (2.35x)"** — not 67.6%.
- Adding the text head to the listing matrix is worth **+0.0032 AUC / +0.4 pp Top-10%**
  over LightGBM alone (`B_listing_features` 0.7510 → `C_blend_90` 0.7542). Text *alone*
  is weak (0.6277), which is why it enters as a 10% blend and not as a second stage.
- Compared with the previously shipped `lgbm_tabular` of the first run
  (0.7135 AUC / 57.2% Top-10% / Brier 0.1806) the upgrade is **+0.0407 AUC, +8.7 pp
  Top-10% precision and −0.0130 Brier**.

## 3. Results — `warm_history` (SECONDARY / OPTIMISTIC, not quotable)

| variant | AUC | PR-AUC | Brier | Top 5% (lift) | Top 10% (lift) | Top 20% (lift) | fold AUC min–max |
|---|---|---|---|---|---|---|---|
| `logreg_numeric` | 0.7439 | 0.5258 | 0.1708 | 67.2% (2.40x) | 63.4% (2.26x) | 56.1% (2.00x) | 0.7332–0.7616 |
| `text_only` | 0.7247 | 0.5133 | 0.1754 | 70.5% (2.52x) | 60.6% (2.16x) | 53.1% (1.90x) | 0.7134–0.7435 |
| `B_listing_features` | 0.7760 | 0.5800 | 0.1615 | 76.9% (2.75x) | 69.8% (2.50x) | 60.9% (2.18x) | 0.7579–0.7960 |
| `C_blend_90` | 0.7849 | 0.5910 | 0.1601 | 77.6% (2.77x) | 71.0% (2.54x) | 61.1% (2.18x) | 0.7678–0.8045 |
| `D_rescuer_history` | 0.8061 | 0.6076 | 0.1552 | 78.3% (2.80x) | 71.8% (2.56x) | 63.3% (2.26x) | 0.7859–0.8179 |

The gap between the two tables **is** the rescuer leak, measured: the same
`C_blend_90` recipe scores 0.7542 AUC / 65.9% Top-10% under `cold_start` and
0.7849 / 71.0% under `warm_history`; adding `rescuer_total_posts` on top of the
optimistic split pushes it to 0.8061 / 71.8%. Any number taken from this table
describes a world where the rescuer already has a history with the platform.

## 4. Delta vs. the reference figures in `PROJECT_BRIEF.md`

`metrics.json["brief_reference"]` keeps the brief's table verbatim:
`logreg 0.6237 / text_only 0.6284 / lgbm_tabular 0.7525 / lgbm_text 0.7562 /
lgbm_text_rescuer 0.7758` AUC.

| Brief entry | Brief AUC (Top-10%) | Closest run row | Run AUC (Top-10%) |
|---|---|---|---|
| 1. LogReg numeric | 0.6237 (42.4%) | `cold_start/logreg_numeric` | 0.7373 (62.1%) |
| 2. Text only | 0.6284 (41.6%) | `cold_start/text_only` | 0.6277 (41.9%) |
| 3. LGBM tabular+kw | 0.7525 (65.0%) | `cold_start/B_listing_features` | 0.7510 (65.5%) |
| 4. LGBM + TF-IDF | 0.7562 (65.9%) | `cold_start/C_blend_90` | 0.7542 (65.9%) |
| 5. LGBM + rescuer | 0.7758 (67.6%) | `warm_history/D_rescuer_history` | 0.8061 (71.8%) |

- Entries 3 and 4 of the brief are now reproduced **under the primary protocol**:
  the regularised 49-column LightGBM lands at 0.7510 (brief 0.7525) and the
  0.90/0.10 TF-IDF blend at 0.7542 (brief 0.7562), with the same Top-10% precision
  (65.9%). The brief's numbers were produced on a row-level split, so the agreement is
  closer than it has any right to be — treat it as a sanity check, not as a validation.
- Entry 5 still needs `rescuer_total_posts`, which is why it only lines up with
  `warm_history`. It is **not** reproducible under `cold_start` (the feature is a
  constant there) and must never be quoted as the shipped model's result.
- The brief's `logreg_numeric` (0.6237) is a simpler numeric baseline than
  `core/features.py::FEATURE_COLUMNS` (it lacks the engineered columns), so our
  baseline is stronger — that is the honest reading of the 0.7373.
- Remaining differences are ordinary library / hyper-parameter drift
  (LightGBM 4.7.0, early stopping on an inner 3-fold GroupKFold, different TF-IDF
  settings); the ordering of the variants is unchanged.

---

## 5. Probability calibration (Platt)

Method `platt`: `sigmoid(a * logit(p) + b)` fitted by maximum likelihood on the
`cold_start` out-of-fold scores of the shipped variant, with a `1e-6 * a * a` ridge so a
degenerate fold cannot send the slope to infinity. The reported table is **cross-fitted**
(each fold's calibrator is fitted on the other folds' OOF scores); the calibrator
actually exported inside `model.joblib` is refitted on the full OOF vector.

Because Platt is strictly monotone in `p`, it **keeps the ranking** of the blend — the
calibrated column is the one the app quotes, so this matters: the older isotonic
calibrator was a step function and gave back a little AUC for free.

**Brier: 0.16763 (raw) -> 0.16731 (calibrated)**; exported parameters
`a = 1.1543`, `b = +0.0967` (the slope above 1 is what removes the slight
under-confidence of the blend).

| metric | raw blend | after Platt |
|---|---|---|
| AUC | 0.7542 | 0.7541 |
| PR-AUC | 0.5470 | 0.5464 |
| Brier | 0.1676 | **0.1673** |
| Top 5% (lift) | 71.1% (2.54x) | 70.4% (2.51x) |
| Top 10% (lift) | 65.9% (2.35x) | 65.7% (2.35x) |
| Top 20% (lift) | 59.1% (2.11x) | 59.1% (2.11x) |

The tiny Top-k differences are the few rows the monotone map sends into an exact tie
(sigmoid saturates in the tails), not a reordering of distinct scores. Expected
calibration error of the same recipe on the same folds: **0.0180 raw -> 0.0094 after
Platt** (`reports/ablation_upgrade.md` §2).

Reliability (`metrics.json["reliability"]`), `cold_start` OOF:

| bin | raw n | raw mean pred | raw observed | calibrated n | calibrated mean pred | calibrated observed |
|---|---|---|---|---|---|---|
| 0.0–0.1 | 1294 | 0.081 | 0.046 | 2272 | 0.075 | 0.065 |
| 0.1–0.2 | 4860 | 0.148 | 0.138 | 4501 | 0.145 | 0.153 |
| 0.2–0.3 | 3003 | 0.246 | 0.232 | 2543 | 0.247 | 0.252 |
| 0.3–0.4 | 2112 | 0.348 | 0.333 | 1831 | 0.348 | 0.327 |
| 0.4–0.5 | 1719 | 0.448 | 0.462 | 1507 | 0.449 | 0.449 |
| 0.5–0.6 | 1181 | 0.547 | 0.582 | 1154 | 0.546 | 0.555 |
| 0.6–0.7 | 640 | 0.640 | 0.680 | 810 | 0.644 | 0.630 |
| 0.7–0.8 | 170 | 0.735 | 0.824 | 319 | 0.741 | 0.790 |
| 0.8–0.9 | 14 | 0.825 | 0.643 | 54 | 0.826 | 0.722 |
| 0.9–1.0 | — | — | — | 2 | 0.913 | 1.000 |

The raw blend is mildly under-confident in the bulk (0.640 predicted vs 0.680 observed in
0.6–0.7) and its 0.8–0.9 bin has only 14 rows. Platt lifts the high tail out of that
noise without collapsing the mid-range; the top three bins still hold 375 rows, so read
them as noisy. The app quotes the calibrated probability and the raw one side by side
(`risk_probability` / `risk_probability_calibrated`).

---

## 6. Error analysis (`cold_start` OOF of the shipped variant)

`mean_pred` is the average raw probability; `P@10` is Top-10% precision inside the slice.
`n = 0` slices mean the dataset has no such rows (no missing `Age` / `Sterilized` in
`train.csv`), which is why those groups are empty rather than "handled".

**By species** — the ranking gap between dogs and cats is the widest single slice gap,
and it tracks the base rates (29.7% vs 26.0%):

| slice | n | observed stalled | mean_pred | AUC | P@10 |
|---|---|---|---|---|---|
| Dog | 8132 | 29.7% | 0.304 | 0.7589 | 69.6% |
| Cat | 6861 | 26.0% | 0.261 | 0.7464 | 60.1% |

**By region** — the model ranks *better* outside the Klang Valley, where the stall rate
is higher:

| slice | n | observed stalled | mean_pred | AUC | P@10 |
|---|---|---|---|---|---|
| Klang Valley (Selangor/KL) | 12559 | 26.6% | 0.274 | 0.7540 | 63.9% |
| Other / unknown state | 2434 | 35.0% | 0.339 | 0.7413 | 74.1% |

**By age band** — the highest-risk band (12–35 months, 43.2% stalled) is also the one
with the least ranking power (AUC 0.7180), and the 0–2 month band is where precision at
the top is lowest (P@10 44.2%) simply because almost nothing stalls there (16.7%):

| age band | n | observed stalled | mean_pred | AUC | P@10 |
|---|---|---|---|---|---|
| 0–2 months | 5986 | 16.7% | 0.189 | 0.7181 | 44.2% |
| 3–11 months | 5258 | 31.6% | 0.314 | 0.7098 | 63.9% |
| 12–35 months | 2374 | 43.2% | 0.419 | 0.7180 | 72.6% |
| 36–71 months | 1007 | 38.1% | 0.361 | 0.7647 | 80.2% |
| 72+ months | 368 | 34.0% | 0.321 | 0.7182 | 73.0% |
| unknown | 0 | — | — | — | — |

**By sterilisation status** — confirms the EDA confounder from `PROJECT_BRIEF.md`:
sterilised animals stall *more* (41.6% vs 21.4%), because sterilised animals are older,
and the model reproduces that direction rather than learning a spurious causal effect.
Ranking inside the "yes" group is the weakest in AUC (0.6853), while the "not sure"
group is the most precise at the top (P@10 79.1%) — that group is small and volatile.

| sterilised | n | observed stalled | mean_pred | AUC | P@10 |
|---|---|---|---|---|---|
| 1 – Yes | 3101 | 41.6% | 0.403 | 0.6853 | 64.2% |
| 2 – No | 10077 | 21.4% | 0.230 | 0.7362 | 56.5% |
| 3 – Not sure | 1815 | 41.3% | 0.383 | 0.7476 | 79.1% |
| unknown | 0 | — | — | — | — |

**By rescuer history — the proof that `cold_start` really is cold.** Every validation row
lands in the cold-start bucket, because the rescuer is by construction absent from the
fold's training split:

| slice | n | observed stalled | mean_pred | AUC | P@10 |
|---|---|---|---|---|---|
| `known_posts_le_1` (incl. cold start = 1) | 14993 | 28.0% | 0.284 | 0.7542 | 65.9% |
| `known_posts_ge_2` | 0 | — | — | — | — |
| `unseen_in_fold_train` | 14993 | 28.0% | 0.284 | 0.7542 | 65.9% |

(Under `warm_history` the same table splits 5813 / 9180 / 4180 rows and the mean
predictions stop matching the observed rates — 0.317 vs 0.399 in the small-account
bucket — which is the second reason those numbers are not quotable.)

---

## 7. Real per-listing explanations (`pred_contrib=True`)

`metrics.json["examples"]` holds three **real rows** of `data/train.csv` (highest,
middle and lowest calibrated risk), scored through the same `core.scoring.score_animal`
the app uses. Contributions are LightGBM's native SHAP values in **log-odds of the
LightGBM head, before the text blend and the Platt calibration**: over the full 49-feature
vector `sum(contributions) + bias == logit(lightgbm_probability)` (verified on the three
rows below, max abs difference 3.6e-15), and the blend is the plain average
`0.90 × lightgbm_probability + 0.10 × text_probability`. The factor lists printed here are
the **top 5 per direction** — they do not sum to the margin on their own; the margin in
each table is the full model output. Note the column conventions: `value` is the feature's
value for that row, and the sign belongs to the **contribution**, not to the value — a
0-valued indicator can still push risk up in combination with the rest of the row, which
is what SHAP is designed to expose. `Description` in the bundle is truncated to 240
characters for display; the feature values (`desc_len`, `desc_words`) are computed on the
full text.

### 7.1 Highest risk — `23ce26e85` (row 7476)

A 2-month-old dog from a litter of four, unnamed, medical status unknown, 108-character
description.

| field | value |
|---|---|
| Type / Age / Sterilized / Photos / Quantity | Dog (1) / 2 months / 3 = not sure / 4 / 4 |
| Breed1 / Breed2 / State / Fee / Name | 307 / 307 / 41324 / RM 0 / `null` |
| Description | `"Kindly contact us if anyone is interested in adopting these cute little babies. All four of them are female."` (108 chars, 19 words) |
| LightGBM head / text head | 0.8931 / 0.8089 (`text_weight = 0.10`) |
| raw probability | **0.8847** |
| calibrated probability | **0.9204** |
| priority | **P1** |
| LightGBM margin | +2.123 (bias −1.158) |
| ground truth | `AdoptionSpeed = 4` → stalled ✅ |

| factor | value | contribution (log-odds) |
|---|---|---|
| State code (categorical) | 41324 | +0.748 |
| Not sterilised (code 2) | 0 | +0.497 |
| Breed1 code (categorical) | 307 | +0.450 |
| Photos per animal in the litter | 1 | +0.333 |
| Breed2 code (categorical) | 307 | +0.272 |
| Age in months | 2 | −0.226 |
| Adoption fee (RM, capped at 1,000) | 0 | −0.046 |
| Age (log1p months) | 1.0986 | −0.046 |
| Age band (0<3m .. 4=6y+) | 0 | −0.025 |
| Species code (1 dog / 2 cat) | 1 | −0.014 |

The listing is flagged for the right reasons: a state outside the two hotspots, a
mixed-breed code on both parent fields, one shared photo for a litter of four, and a
description that is a single sentence. Both heads agree (0.89 / 0.81), so the blend and
Platt only sharpen the score.

### 7.2 Middle risk — `2aaa0c8b6` (row 5686)

"Snoopy", a 2-month-old mixed-breed dog, one photo, 297-character description (59 words).

| field | value |
|---|---|
| Type / Age / Sterilized / Photos / Quantity | Dog (1) / 2 months / 2 = no / 1 / 1 |
| Breed1 / Breed2 / State / Fee / Name | 307 / 0 / 41330 / RM 0 / `"Snoopy"` |
| Description | 297 chars, 59 words, 1.7% upper-case letters |
| LightGBM head / text head | 0.2400 / 0.1047 (`text_weight = 0.10`) |
| raw probability | 0.2264 |
| calibrated probability | 0.2106 |
| priority | P3 |
| LightGBM margin | −1.153 (bias −1.158) |
| ground truth | `AdoptionSpeed = 2` → not stalled ✅ |

| factor | value | contribution |
|---|---|---|
| Breed1 code (categorical) | 307 | +0.296 |
| Photos per animal in the litter | 1 | +0.279 |
| Share of capital letters in the description | 0.0172 | +0.216 |
| Breed1 code 307 (Mixed Breed in breed_labels.csv) | 1 | +0.092 |
| State code (categorical) | 41330 | +0.080 |
| Age in months | 2 | −0.425 |
| Not sterilised (code 2) | 1 | −0.125 |
| Description length (chars) | 297 | −0.084 |
| Age (log1p months) | 1.0986 | −0.065 |
| Litter size (Quantity) | 1 | −0.054 |

The two heads disagree here (0.24 vs 0.10) and the 10% text weight is what keeps the
blend close to the tabular head: the description is plainly written prose, which the
text head reads as adoptable. The dominant pulls are the single photo and the mixed-breed
code against young age.

### 7.3 Lowest risk — `5d02f91fc` (row 9904)

"Wei Wei", a 1-month-old puppy, six photos, 132-character description.

| field | value |
|---|---|
| Type / Age / Sterilized / Photos / Quantity | Dog (1) / 1 month / 2 = no / 6 / 1 |
| Breed1 / Breed2 / State / Fee / Name | 189 / 44 / 41326 / RM 0 / `"Wei Wei"` |
| Description | 132 chars, 22 words |
| LightGBM head / text head | 0.0243 / 0.0248 (`text_weight = 0.10`) |
| raw probability | **0.0244** |
| calibrated probability | **0.0153** |
| priority | P3 |
| LightGBM margin | −3.692 (bias −1.158) |
| ground truth | `AdoptionSpeed = 2` → not stalled ✅ |

| factor | value | contribution |
|---|---|---|
| Description length (chars) | 130 | +0.028 |
| Gender code | 2 | +0.022 |
| Fur length code | 2 | +0.006 |
| Description word count | 22 | +0.002 |
| Breed1 code (categorical) | 189 | −0.813 |
| Age in months | 1 | −0.580 |
| Photos per animal in the litter | 6 | −0.290 |
| Not sterilised (code 2) | 1 | −0.155 |
| Breed2 code (categorical) | 44 | −0.140 |

Young age, six photos and both breed codes dominate; the model is very confident
(2.4% raw) that this puppy is adopted fast. Unlike the old isotonic calibrator, Platt
does not push it to 0.000 — it lands at 0.0153, which is what a calibrated probability
should look like for a listing that still has a 1-in-65 chance of stalling.

The `listing` dicts stored with the examples carry only the fields the app form submits
(`PetID, Type, Age, Gender, MaturitySize, FurLength, Vaccinated, Dewormed, Sterilized,
Health, Quantity, Fee, State, VideoAmt, PhotoAmt, Name, Description, RescuerID`) with
`Description` truncated to 240 characters — the same reduced payload the notebook's
submission path builds. The breed columns still drive the scores because the model reads
them from the full `data/train.csv` row, not from the stored example dict; each factor
table above is the complete SHAP attribution for that row.

---

## 8. Which variant ships, and why

`train_model.py` ranks candidates on `cold_start` **AUC** (PR-AUC / Top-10% as
tie-breakers) and only over variants that expose the DataFrame contract. The winner is
**`C_blend_90`**: 0.7542 AUC, 0.5470 PR-AUC, 65.9% Top-10%.

The recipe itself was chosen by `scripts/ablation_upgrade.py` →
`reports/ablation_upgrade.md` (+ `.json` + `ablation_upgrade_oof.npz`), a single-split
ablation on the same `GroupKFold(5)` folds (`402a7409d04d`), same 49-column matrix:

| abl. variant | recipe | AUC | PR-AUC | Brier | Top-10% | ECE raw → Platt | fold AUC range |
|---|---|---|---|---|---|---|---|
| `A_baseline` | previous 40-feature LightGBM | 0.7135 | 0.4761 | 0.1806 | 57.17% | 0.0362 → 0.0051 | 0.6930–0.7361 |
| `B_listing_features` | 49 cols, regularised (`leaves 15 / mcs 40 / lr 0.02 / l2 1.0`) | 0.7509 | 0.5433 | 0.1680 | 65.64% | 0.0104 → 0.0085 | 0.7439–0.7583 |
| **`C_blend_90`** | **0.90 × B + 0.10 × TF-IDF LogReg on `Description`** | **0.7541** | **0.5465** | **0.1676** | **65.84%** | **0.0180 → 0.0094** | 0.7481–0.7623 |
| `C_blend_95` | 0.95 × B + 0.05 × text | 0.7526 | 0.5450 | 0.1677 | 65.58% | 0.0125 → 0.0082 | 0.7462–0.7603 |
| `D_with_rescuer_volume` | `C_blend_90` + `rescuer_listings` (whole-catalogue volume) | 0.7647 | 0.5523 | 0.1654 | 65.64% | 0.0175 → 0.0110 | 0.7345–0.8046 |
| `C_text_only` (diagnostic, not a candidate) | description only | 0.6277 | 0.3713 | 0.1952 | 41.89% | 0.0230 → — | n/a |

Decisions:

- **`C_blend_90` over `B`**: the text head buys +0.0032 AUC and +0.2 pp Top-10% for
  almost no complexity (one `TfidfVectorizer` + one `LogisticRegression`, fitted in-fold).
- **90/10 over 95/5**: `C_blend_90` wins on every ranking metric (AUC 0.7541 vs 0.7526,
  Top-10% 65.84% vs 65.58%); its worse raw ECE (0.0180 vs 0.0125) disappears under Platt
  (0.0094 vs 0.0082), and `C_blend_95` loses more AUC to calibration (0.7526 → 0.7525,
  isotonic 0.7499). The difference is inside fold noise, so the round 0.90/0.10 weight and
  the better AUC break the tie.
- **`D_with_rescuer_volume` is rejected** although its global AUC is +0.0106 higher:
  1. `rescuer_listings` counts a rescuer's listings across the **whole catalogue**, so a
     validation row's feature already includes listings posted *after* it, and no such
     number exists for a rescuer who has just registered (the transitivity the brief
     forbids).
  2. Its fold range is 0.7345–0.8046 (vs 0.7481–0.7623) — that spread is the signature of
     a feature carrying fold-specific information rather than signal.
  3. It does not improve the metric the voucher budget is spent on: Top-10% 65.64%,
     identical to `B` and **below** `C_blend_90`'s 65.84%. The gain is cross-stratum
     re-ordering (the 85 accounts with 20+ listings have a 17.8% stall rate vs 43.7% for
     single-listing accounts) and inside the 20+ stratum D is *worse* than B (AUC 0.7513
     vs 0.7889).
- **`D_rescuer_history` (the run's warm-only variant) is not shipped either** — same idea
  under a different name (`rescuer_total_posts`). Under `cold_start` the feature is the
  constant 1 for all 14,993 rows (§6), so it cannot be fitted there at all; it only
  exists under `warm_history` (§3: 0.8061 AUC / 71.8% Top-10%), where the rescuer is
  already known. That row is reported, never quoted.

---

## 9. Deviations, caveats and limits

- **The quotable number is 65.9%, not the brief's 67.6%.** The brief's best entry
  (`lgbm_text_rescuer`, 0.7758 AUC / 67.6%) depends on rescuer volume, i.e. exactly the
  leak rejected in §8. Every user-facing string (app caption, README, batch-simulation
  notice, tests) quotes 65.9% / 2.35x.
- **Top-k precision is computed on the full OOF vector**, not averaged per fold, so a
  listing sitting on the 10% cut can move it by a row; the fold AUC spread of the shipped
  variant is 0.7479–0.7624.
- **`warm_history` is reported, never used for selection.** It exists to size the
  rescuer-history effect: +0.031 AUC for the same `C_blend_90` recipe, +0.052 with the
  feature added.
- **Calibration is fitted on the OOF scores of the shipped variant only.** It is
  cross-fitted for reporting (`StratifiedKFold(5, shuffle=True, random_state=42)` on the
  OOF vector) and refitted on all 14,993 OOF rows for the exported bundle; the app shows
  the calibrated and the raw probability side by side.
- **The text head is a blend, not a stack**: `0.9 * p_lgbm + 0.1 * p_text` in probability
  space. The resulting score is not a per-feature additive function of either head, which
  is why the SHAP values in §7 are labelled "LightGBM head, before the text blend and
  Platt calibration" in both `metrics.json` and the UI.
- **Sigmoid saturation after calibration**: rows with extreme raw scores can map to
  identical calibrated probabilities, which is where the few hundredths of a percentage
  point of Top-k drift in §5 come from.
- **`--smoke` never writes a result**: it defaults to
  `artifacts/smoke_model.joblib` / `artifacts/smoke_metrics.json` (both git-ignored) and
  stamps `smoke = true` into the bundle; the shipped bundle carries `smoke = false`.
- **Nothing in this run is a causal claim.** The sterilisation direction (§6) is a
  confounder with age, and the model reproduces the correlation, not an effect.

---

## 10. Reproduce and verify

```bash
# full real retrain (~4 min; writes artifacts/model.joblib, artifacts/metrics.json)
python notebooks/train_model.py --data data/train.csv

# the ablation that picked the recipe (~6 min; writes reports/ablation_upgrade.md/.json/.npz)
python scripts/ablation_upgrade.py --data data/train.csv

# fast synthetic smoke run (different artifact path, never a result)
python notebooks/train_model.py --smoke

# the boundary the rest of the repo reads
python -c "from core.scoring import load_model; b = load_model(); print(b['best_variant'], b['calibrator'].a_, b['model'].text_weight_)"

# test suite
pytest -q
```

Checks that anchor the numbers above: `tests/test_core.py` asserts the shipped bundle
loads from `artifacts/model.joblib` with `best_variant == "C_blend_90"`,
`smoke == False`, `n_features_in_ == 49`, `text_weight_ == 0.1`, Top-10% precision
≈ 0.659 and lift ≈ 2.354; `tests/test_app.py` asserts the UI caption quotes `65.9%`;
`tests/test_kaggle_notebook.py` executes the public notebook end-to-end and requires its
`core/features.py` and `core/model.py` cells to match the shipped modules exactly;
`tests/test_ablation_upgrade.py` guards `scripts/ablation_upgrade.py` and asserts it
never writes into `artifacts/`.





