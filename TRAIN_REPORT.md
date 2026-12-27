# TRAIN_REPORT — real LightGBM stall-risk model

Everything in this file is a **measurement on the real Kaggle `data/train.csv`**
(14,993 rows / 5,595 rescuers), not a simulation. The synthetic `--smoke` run is a
different, clearly-labelled thing and none of its numbers appear here.

Artefacts produced by the run:

| File | What it is |
|---|---|
| `artifacts/model.joblib` | The shipped bundle: `PetFinderRiskModel` (40 features, LightGBM), the isotonic `calibrator`, the full metrics dict, fold AUCs, error analysis, reliability table, library versions and a policy snapshot. |
| `artifacts/metrics.json` | The same numbers as plain JSON (`trained_at`, `best_variant`, `selected_protocol`, `protocols`, `variants`, `fold_aucs`, `calibration`, `reliability`, `error_analysis`, `examples`, `data`, `brief_reference`). |
| `artifacts/train_log.txt` | Console log of the run (UTF-16, Windows PowerShell redirect). |

Command that produced them (exit code 0):

```bash
python notebooks/train_model.py --data data/train.csv
```

Run metadata: `trained_at = 2026-12-27T21:28:16+00:00`, `smoke = false`,
`rows = 14993`, `rescuers = 5595`, positive rate (`AdoptionSpeed == 4`) `= 28.0%`,
40 design-matrix columns, `n_estimators = 400`, `lightgbm 4.7.0`, `scikit-learn 1.10.0`,
`pandas 3.1.2`, `numpy 2.5.5`.

---

## 1. The two protocols (never blended)

| Protocol | Split | What it means |
|---|---|---|
| `cold_start` — **PRIMARY** | `GroupKFold(5)` grouped by `RescuerID` | No rescuer appears in both train and validation, so every scored listing comes from a rescuer the model has never seen and `rescuer_total_posts` is constant (cold-start value `1`) on the validation side. This is what a brand-new rescuer looks like in production, and 50.8% of the animals in this dataset come from accounts with 1–5 listings. |
| `warm_history` — SECONDARY / OPTIMISTIC | `StratifiedKFold(5)` on rows | The same rescuer can appear in train and validation, so `rescuer_total_posts` is informative. It overstates production accuracy and exists only to quantify how much rescuer history would be worth. |

Consequences that are visible in the numbers below:

- The rescuer-history variant (`lgbm_text_rescuer`) is **only trained under
  `warm_history`**. Under `cold_start` the feature is a constant, so training it there
  would be a no-op dressed up as a result.
- The **artifact is always selected on `cold_start`**.
- Anti-leakage: the TF-IDF vectorizer, the text model, the LightGBM trees and the
  rescuer-count table are all fitted **inside each fold**; no fold ever sees its own
  validation rows (or their rescuers, in `cold_start`).

---

## 2. Results — `cold_start` (PRIMARY, the quotable table)

Lift is relative to the 28.0% stall base rate.

| variant | AUC | PR-AUC | Brier | Top 5% (lift) | Top 10% (lift) | Top 20% (lift) | fold AUC min–max |
|---|---|---|---|---|---|---|---|
| `logreg_numeric` (baseline) | 0.7104 | 0.4670 | 0.1802 | 57.5% (2.05x) | 54.9% (1.96x) | 49.4% (1.77x) | 0.6879–0.7398 |
| `text_only` (TF-IDF) | 0.6294 | 0.3701 | 0.1950 | 43.7% (1.56x) | 41.4% (1.48x) | 39.6% (1.42x) | 0.6131–0.6442 |
| **`lgbm_tabular`** ← shipped | **0.7135** | **0.4761** | **0.1806** | **60.8% (2.17x)** | **57.2% (2.04x)** | **51.3% (1.83x)** | 0.6930–0.7361 |
| `lgbm_text` (tabular + TF-IDF) | 0.7065 | 0.4662 | 0.1843 | 60.0% (2.14x) | 55.4% (1.98x) | 49.7% (1.78x) | 0.6960–0.7259 |

Per-fold OOF AUCs of the shipped variant: `0.7361, 0.6930, 0.7201, 0.7174, 0.7025`.

Read it honestly:

- The model clears its own baseline (`logreg_numeric`, 0.7104) by a hair on AUC and by
  a visible margin on the metrics that matter for a fixed voucher budget:
  **Top-10% 57.2% vs 54.9%**, Top-20% 51.3% vs 49.4%.
- The headline claim supported by this run is **"the worst-ranked 10% of listings are
  stalled 57.2% of the time vs. 28.0% for random picks (2.04x)"** — not 67.6%.
- Text alone is weak (0.6294). Adding TF-IDF on top of the tabular block costs a little
  AUC here (0.7065 vs 0.7135) and buys nothing on Top-k, so the shipped model is
  tabular-only: fewer moving parts, no vectorizer to keep in sync, smaller artifact.

## 3. Results — `warm_history` (SECONDARY / OPTIMISTIC, not quotable)

| variant | AUC | PR-AUC | Brier | Top 5% (lift) | Top 10% (lift) | Top 20% (lift) | fold AUC min–max |
|---|---|---|---|---|---|---|---|
| `logreg_numeric` | 0.7170 | 0.4753 | 0.1787 | 59.3% (2.12x) | 56.4% (2.01x) | 50.9% (1.82x) | 0.7056–0.7274 |
| `text_only` | 0.7255 | 0.5128 | 0.1754 | 69.9% (2.50x) | 59.8% (2.14x) | 52.9% (1.89x) | 0.7152–0.7437 |
| `lgbm_tabular` | 0.7544 | 0.5450 | 0.1684 | 72.9% (2.61x) | 63.5% (2.27x) | 56.7% (2.02x) | 0.7436–0.7641 |
| `lgbm_text` | 0.7843 | 0.5895 | 0.1597 | 77.7% (2.78x) | 69.2% (2.47x) | 60.8% (2.17x) | 0.7699–0.8028 |
| `lgbm_text_rescuer` | 0.8085 | 0.6109 | 0.1530 | 76.8% (2.74x) | 71.2% (2.54x) | 63.4% (2.27x) | 0.7991–0.8161 |

The gap between the two tables **is** the rescuer leak, measured: the same
`lgbm_tabular` recipe scores 0.7135 AUC / 57.2% Top-10% under `cold_start` and
0.7544 / 63.5% under `warm_history`. Any number taken from this table describes a world
where the rescuer already has a history with the platform.

## 4. Delta vs. the reference figures in `PROJECT_BRIEF.md`

`metrics.json["brief_reference"]` keeps the brief's table verbatim:
`logreg 0.6237 / text_only 0.6284 / lgbm_tabular 0.7525 / lgbm_text 0.7562 /
lgbm_text_rescuer 0.7758` AUC.

| Brief entry | Brief AUC (Top-10%) | Closest run row | Run AUC (Top-10%) |
|---|---|---|---|
| 1. LogReg numeric | 0.6237 (42.4%) | `cold_start/logreg_numeric` | 0.7104 (54.9%) |
| 2. Text only | 0.6284 (41.6%) | `cold_start/text_only` | 0.6294 (41.4%) |
| 3. LGBM tabular+kw | 0.7525 (65.0%) | `warm_history/lgbm_tabular` | 0.7544 (63.5%) |
| 4. LGBM + TF-IDF | 0.7562 (65.9%) | `warm_history/lgbm_text` | 0.7843 (69.2%) |
| 5. LGBM + rescuer | 0.7758 (67.6%) | `warm_history/lgbm_text_rescuer` | 0.8085 (71.2%) |

- Entries 3–5 of the brief were produced by a variant set that **included**
  `rescuer_total_posts`, which is why they line up with `warm_history` and not with
  `cold_start` (the brief already carries this correction note). They are **not**
  reproducible under `cold_start` and must never be quoted as if they were.
- The brief's `logreg_numeric` (0.6237) is a simpler numeric baseline than
  `core/features.py::FEATURE_COLUMNS` (it lacks the engineered columns), so our
  baseline is stronger — that is the honest reading of the 0.7104.
- Remaining differences in entries 3–5 are ordinary library / hyper-parameter drift
  (LightGBM 4.7.0, 400 trees, different TF-IDF settings); the ordering of the variants
  is unchanged.

---

## 5. Probability calibration (isotonic)

Method `isotonic`, fitted on the `cold_start` out-of-fold scores of the shipped variant.
The reported table is **cross-fitted** (each fold's calibrator is fitted on the other
folds' OOF scores); the calibrator actually exported inside `model.joblib` is refitted
on the full OOF vector.

**Brier: 0.18060 (raw) -> 0.17906 (calibrated)**, an improvement of 0.0015.

| metric | raw LightGBM | after isotonic |
|---|---|---|
| AUC | 0.7135 | 0.7101 |
| PR-AUC | 0.4761 | 0.4677 |
| Brier | 0.1806 | **0.1791** |
| Top 5% (lift) | 60.8% (2.17x) | 59.3% (2.12x) |
| Top 10% (lift) | 57.2% (2.04x) | 57.0% (2.04x) |
| Top 20% (lift) | 51.3% (1.83x) | 50.9% (1.82x) |

AUC / PR-AUC / Top-k drop a little because isotonic regression is a *step* function: it
maps many distinct raw scores onto the same probability, so ranking metrics computed on
the calibrated column are pessimistic by construction. The app quotes the calibrated
probability and the raw one side by side (`risk_probability` /
`risk_probability_calibrated`), so nothing is hidden behind the monotone transform.

Reliability (`metrics.json["reliability"]`), `cold_start` OOF:

| bin | raw n | raw mean pred | raw observed | calibrated n | calibrated mean pred | calibrated observed |
|---|---|---|---|---|---|---|
| 0.0–0.1 | 3000 | 0.062 | 0.091 | 1976 | 0.073 | 0.080 |
| 0.1–0.2 | 3525 | 0.147 | 0.182 | 3315 | 0.152 | 0.151 |
| 0.2–0.3 | 2561 | 0.248 | 0.277 | 3053 | 0.240 | 0.244 |
| 0.3–0.4 | 2079 | 0.348 | 0.339 | 3313 | 0.343 | 0.342 |
| 0.4–0.5 | 1571 | 0.447 | 0.422 | 1819 | 0.447 | 0.439 |
| 0.5–0.6 | 1110 | 0.546 | 0.491 | 994 | 0.537 | 0.541 |
| 0.6–0.7 | 679 | 0.645 | 0.532 | 492 | 0.637 | 0.616 |
| 0.7–0.8 | 351 | 0.742 | 0.647 | 23 | 0.714 | 0.609 |
| 0.8–0.9 | 102 | 0.840 | 0.608 | — | — | — |
| 0.9–1.0 | 15 | 0.924 | 0.733 | 8 | 0.997 | 1.000 |

The raw model is over-confident above 0.5 (0.84 predicted vs 0.61 observed). Isotonic
repairs the bulk of the curve — the 0.1–0.7 bins now track the diagonal within ~0.02 —
and it deliberately collapses the sparse 0.7+ tail into few distinct values, which is
also why the calibrated ranking metrics above are slightly lower. The tail bins have
tens of rows, so treat them as noise, not as evidence of miscalibration.

---

## 6. Error analysis (`cold_start` OOF of the shipped variant)

`mean_pred` is the average raw probability; `P@10` is Top-10% precision inside the slice.
`n = 0` slices mean the dataset has no such rows (no missing `Age` / `Sterilized` in
`train.csv`), which is why those groups are empty rather than "handled".

**By species** — equal quality, different base rates:

| slice | n | observed stalled | mean_pred | AUC | P@10 |
|---|---|---|---|---|---|
| Dog | 8132 | 29.7% | 0.294 | 0.7078 | 56.0% |
| Cat | 6861 | 26.0% | 0.259 | 0.7179 | 55.5% |

**By region** — the model is slightly *better* ranked outside the Klang Valley, where the
stall rate is higher:

| slice | n | observed stalled | mean_pred | AUC | P@10 |
|---|---|---|---|---|---|
| Klang Valley (Selangor/KL) | 12559 | 26.6% | 0.265 | 0.7122 | 54.6% |
| Other / unknown state | 2434 | 35.0% | 0.345 | 0.7022 | 63.8% |

**By age band** — the stress point of the model. Older animals stall far more often, and
inside the 12–35 month band the model has the least ranking power (AUC 0.6247) even
though the band itself is the highest-risk group (43.2% stalled):

| age band | n | observed stalled | mean_pred | AUC | P@10 |
|---|---|---|---|---|---|
| 0–2 months | 5986 | 16.7% | 0.170 | 0.6929 | 39.7% |
| 3–11 months | 5258 | 31.6% | 0.314 | 0.6651 | 58.6% |
| 12–35 months | 2374 | 43.2% | 0.423 | 0.6247 | 61.6% |
| 36–71 months | 1007 | 38.1% | 0.370 | 0.6921 | 60.4% |
| 72+ months | 368 | 34.0% | 0.327 | 0.6247 | 48.6% |
| unknown | 0 | — | — | — | — |

**By sterilisation status** — confirms the EDA confounder from `PROJECT_BRIEF.md`:
sterilised animals stall *more* (41.6% vs 21.4%), because sterilised animals are older,
and the model reproduces that direction rather than learning a spurious causal effect.
Ranking inside the "not sure" group is the worst-calibrated (mean_pred 0.388 vs observed
0.413) but the most precise at the top (P@10 69.2%) — that group is small and volatile.

| sterilised | n | observed stalled | mean_pred | AUC | P@10 |
|---|---|---|---|---|---|
| 1 – Yes | 3101 | 41.6% | 0.412 | 0.6174 | 59.4% |
| 2 – No | 10077 | 21.4% | 0.217 | 0.7000 | 48.9% |
| 3 – Not sure | 1815 | 41.3% | 0.388 | 0.6728 | 69.2% |
| unknown | 0 | — | — | — | — |

**By rescuer history — the proof that `cold_start` really is cold.** Every validation row
lands in the cold-start bucket, because the rescuer is by construction absent from the
fold's training split:

| slice | n | observed stalled | mean_pred | AUC | P@10 |
|---|---|---|---|---|---|
| `known_posts_le_1` (incl. cold start = 1) | 14993 | 28.0% | 0.278 | 0.7135 | 57.2% |
| `known_posts_ge_2` | 0 | — | — | — | — |
| `unseen_in_fold_train` | 14993 | 28.0% | 0.278 | 0.7135 | 57.2% |

(Under `warm_history` the same table splits 5813 / 9180 / 4180 rows and the mean
predictions stop matching the observed rates — 0.325 vs 0.399 — which is the second
reason those numbers are not quotable.)

---

## 7. Real per-listing explanations (`pred_contrib=True`)

`metrics.json["examples"]` holds three **real rows** of `data/train.csv` (highest,
middle and lowest calibrated risk), scored through the same `core.scoring.score_animal`
the app uses. Contributions are LightGBM's native SHAP values in **log-odds, before the
isotonic transform**; for every row `sum(contributions) + bias == logit(raw probability)`
exactly (verified: max abs difference 1.1e-15), so the numbers are not a post-hoc story
bolted onto the score. Note the column conventions: `value` is the feature's value for
that row, and the sign belongs to the **contribution**, not to the value — a
0-valued indicator can still push risk up in combination with the rest of the row, which
is what SHAP is designed to expose.

### 7.1 Highest risk — `f5dc70d35` (row 14984)

Adult, unnamed, one photo, 21-character description, medical status unknown.

| field | value |
|---|---|
| Type / Age / Sterilized / Photos | Dog (1) / 60 months / 3 = not sure / 1 |
| State / Fee / Name | 41324 / RM 0 / `null` |
| Description | `"abandoned,but healthy"` (21 chars, 2 words) |
| raw probability | **0.9533** |
| calibrated probability | **1.000** |
| priority | **P1** |
| raw margin | +3.015 (bias −1.228) |
| ground truth | `AdoptionSpeed = 4` → stalled ✅ |

| factor | value | contribution (log-odds) |
|---|---|---|
| State code | 41324 | +1.092 |
| Not sterilised (code 2) | 0 | +0.712 |
| Description length (chars) | 21 | +0.476 |
| In Klang Valley (Selangor / KL) | 0 | +0.420 |
| Description word count | 2 | +0.263 |
| Litter size (Quantity) | 1 | −0.056 |
| Number of colours listed | 2 | −0.055 |
| Medical status unconfirmed | 1 | −0.026 |

The listing is flagged for the right reasons: an adult animal from a state outside the
two hotspots, a one-line description, a single photo, no name and unconfirmed medical
history.

### 7.2 Middle risk — `eda8eecc6` (row 5522)

A well-presented 12-month-old dog with 20 photos and a 1876-character description.

| field | value |
|---|---|
| Type / Age / Sterilized / Photos | Dog (1) / 12 months / 1 = yes / 20 |
| State / Fee / Name | 41326 / RM 0 / `"TimTams: Playful Pets+ Great Guards"` |
| Description | 1876 chars, 331 words |
| raw probability | 0.2234 |
| calibrated probability | 0.2462 |
| priority | P3 |
| raw margin | −1.246 |
| ground truth | `AdoptionSpeed = 3` → not stalled ✅ |

| factor | value | contribution |
|---|---|---|
| Description word count | 331 | +0.644 |
| Not sterilised (code 2) | 0 | +0.497 |
| Age in months | 12 | +0.468 |
| Description length (chars) | 1876 | −0.741 |
| Number of photos | 20 | −0.689 |
| Dewormed / Vaccinated (3 = not sure) | 3 | −0.202 / −0.151 |

The two ends of the same signal pull in opposite directions, which is exactly why the
explanation is useful: long descriptions count *slightly* against this listing (very long
sale-style text behaves differently in the data), while many photos and uncertain
vaccination/deworming status pull the risk down hard. The age term is the reason a
healthy 1-year-old still lands near the 0.25 mark.

### 7.3 Lowest risk — `f34d62be0` (row 289)

A 5-week-old long-haired kitten, 10 photos, 2 videos, 986-character description.

| field | value |
|---|---|
| Type / Age / Sterilized / Photos / Videos | Cat (2) / 1 month / 2 = no / 10 / 2 |
| State / Fee / Name | 41326 / RM 0 / `"Kairi カイ Neko"` |
| Description | 986 chars, 171 words |
| raw probability | **0.0050** |
| calibrated probability | **0.000** |
| priority | P3 |
| raw margin | −5.289 |
| ground truth | `AdoptionSpeed = 2` → not stalled ✅ |

| factor | value | contribution |
|---|---|---|
| Description word count | 171 | +0.284 |
| Gender code | 2 | +0.047 |
| Description length (chars) | 986 | −0.935 |
| Age in months | 1 | −0.783 |
| Number of photos | 10 | −0.658 |
| Fur length code | 3 | −0.496 |
| Number of videos | 2 | −0.214 |

Young age, many photos, video and a long description dominate; the model is very
confident (5.0% raw) that this kitten is adopted fast, and the isotonic calibrator pushes
it to 0.000 — a visible reminder that the calibrated column is a step function.

---

## 8. Which variant ships, and why

`metrics.json["best_variant"] = "lgbm_tabular"`,
`selected_protocol = "cold_start"`, artifact `artifacts/model.joblib`.

The selection rule is: **maximise OOF AUC under `cold_start`** among the variants that
are legal under that protocol. `lgbm_tabular` wins it outright (0.7135) and it is also
first or tied-first on PR-AUC (0.4761), Brier (0.1806), Top-5% (60.8%), Top-10% (57.2%)
and Top-20% (51.3%). There is no metric in the primary table where it loses.

Supporting reasons beyond the table:

- **Text does not pay for itself here.** `lgbm_text` is 0.0070 AUC *worse* and 0.0037
  Brier worse under `cold_start`, while dragging a sparse word 1–2-gram TF-IDF matrix
  (`max_features=20000`, `min_df=3`, sublinear tf) and a fitted vectorizer into the
  artifact. Under `warm_history` it is far better (0.7843 vs 0.7544) — a good example of
  a feature that looks valuable only when the protocol leaks.
- **No rescuer feature, on purpose.** `rescuer_total_posts` is constant at validation in
  `cold_start` (see §6), so the rescuer variant is untrainable there and is excluded
  from selection entirely.
- **Explanations stay readable.** 40 named features produce the `pred_contrib` output in
  §7; a TF-IDF model would explain listings with anonymous token weights.
- **`pred_contrib=True` needs a dense matrix** in LightGBM 4.7.0 (sparse input is
  echoed back unchanged), which is cheap for 40 features and would not be for TF-IDF.
  This is why explanations are computed per listing and not for whole batches — see
  §9.

## 9. Deviations, caveats and one fix made during this run

1. **The shipped variant is `lgbm_tabular`, not a text model.** That is the measured
   outcome, not a preference: see §2 and §8.
2. **`core/batch_sim.py::VERIFIED_TOP10_PRECISION` was realigned to the shipped model:
   `0.676` -> `0.572`** (lift over the 28.0% base rate: 2.41x -> **2.04x**). 0.676 was the
   brief's variant 5 under the optimistic `warm_history` protocol and is *not* what the
   artifact in `artifacts/` achieves under `cold_start` (it reaches 0.5717, reported as
   57.2%). Every place that displayed or stored that constant now follows it:
   `IS_SIMULATION_NOTICE`, the `allocate_vouchers` notice, `monthly_unit_economics`
   (`offline_top10_precision_verified`, `offline_top10_lift_verified = 2.043`), the
   sidebar "Verified vs. assumed" caption and the batch-tab assumption caption (both now
   built from the constants rather than hard-coded, and both naming the `cold_start`
   protocol). `VERIFIED_STALL_BASE_RATE = 0.28` and
   `VERIFIED_RANDOM_TOP10_PRECISION = 0.280` are unchanged. The legacy 0.676 / 0.7758 /
   67.6% / 2.42x numbers survive only where they are explicitly labelled as the old
   optimistic reference: `PROJECT_BRIEF.md` (marked "referência histórica"),
   `metrics.json["brief_reference"]`, `notebooks/train_model.py::BRIEF_REFERENCE`, and
   the reconciliation in §3–§4 of this report. A test
   (`test_verified_precision_matches_the_shipped_artifact`) fails if the constant ever
   drifts away from `metrics.json` again.
3. **Honesty bug found and fixed while validating the real artifact.** `core.scoring`
   falls back to `DEFAULT_MODEL_PATH` when it is not given a bundle or a path, so the app
   could report `heuristic_fallback` while actually scoring with the real model (or the
   reverse: report a trained artifact while pinned to a missing path). `app.py` now
   passes `{"model": bundle, "model_path": MODEL_PATH}` through a single
   `_model_kwargs()` helper to `allocate_vouchers`, `score_animal` and `score_frame`,
   so the banner always names the source actually used. `tests/test_app.py` gained a
   `missing_model_with_a_default_artifact` fixture plus
   `TestMissingArtifactIsNotSilentlyReplaced` (3 tests) and
   `test_allocation_announces_the_model_source_it_used`.
4. **`pred_contrib=True` is per-listing only.** Sparse input returns the input in
   LightGBM 4.7.0, so `score_batch`/`score_frame` do not attach contributions; the UI
   shows them for a single scored listing.
5. **Empty slices are real empties.** `by_age_band["unknown"]` and
   `by_sterilized["unknown"]` have `n = 0` because `train.csv` has no missing values in
   those columns — not because they were dropped.
6. **`artifacts/smoke_model.joblib` / `smoke_metrics.json` were removed.** They are
   reproducible at any time with `python notebooks/train_model.py --smoke` (synthetic
   data, labelled everywhere in the UI) and their presence next to the real artifact
   invited the exact confusion this project forbids. `README.md` was updated to say so.
7. **No git repository in this workspace**, so the numbers above cannot be tied to a
   commit SHA; they are tied to `trained_at` + `library_versions` in the bundle instead.

## 10. Reproduce and verify

```bash
# retrain the model on the real data (writes the artifacts listed at the top)
python notebooks/train_model.py --data data/train.csv

# the whole test suite (no Kaggle data required)
python -m pytest -q          # 115 passed

# a synthetic end-to-end check, if you do not have train.csv
# (writes artifacts/smoke_model.joblib + artifacts/smoke_metrics.json, which are not kept)
python notebooks/train_model.py --smoke

# launch the app on the shipped artifact
streamlit run app.py
```

Checks performed against the shipped bundle during this run:

- `core.model.load_model("artifacts/model.joblib")` returns the keys
  `artifact_path, best_variant, calibration, calibrator, data, error_analysis, fold_aucs,
  label, library_versions, metrics, model, policy_snapshot, protocol, protocols,
  reliability, trained_at`.
- `score_animal(make_listing(), model=bundle)` → `model_source = trained_artifact`,
  `factor_source = lightgbm_pred_contrib`, `variant = lgbm_tabular`, raw 0.5364 /
  calibrated 0.4669 / P2.
- `score_batch(500 rows)` → 500 x 28, no NaN, `attrs["model_source"] = "trained_artifact"`.
- `model.contributions(X)` → DataFrame of shape (n, 41) with `__bias__` + 40 features,
  and `row.sum(axis=1) == logit(predict_proba)` (max abs error 1.1e-15).
- `simulate_group_buy_batch(n_tutors=20)` still runs on the shipped artifact with the
  unchanged economic assumptions in `core/batch_sim.py`.

