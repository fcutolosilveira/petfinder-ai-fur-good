# petfinder-ai-fur-good

MIT-licensed open-source starter for the Kaggle competition
**[PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)**.

The entry combines two things that are deliberately kept apart:

| Layer | What it is | Code |
|---|---|---|
| **ML engine (REAL)** | A LightGBM model predicting the probability that a listing stalls for more than 100 days (`AdoptionSpeed == 4`), trained on the 14,993 rows of the public Kaggle `train.csv`. | `core/features.py`, `core/model.py`, `core/scoring.py`, `notebooks/train_model.py` |
| **Business engine (SIMULATED)** | Group-buy sterilisation/vaccination vouchers: tutors pay less for their own pet, part of the margin funds vouchers for micro-rescuers, simulated DuitNow QR checkout + escrow, voucher allocation by model risk, anti-abuse guardrails. None of these money numbers was measured. | `core/batch_sim.py` |
| **Thin UI** | A two-tab Streamlit app that only collects inputs and renders `core/` output. | `app.py` |

No LLM API, no network call, no scraping of PetFinder.my, no payment provider, no
physical goods: inference is local CPU only, so the marginal cost per scored listing
is ~0.

## Run it

```bash
pip install -r requirements.txt

# 1) (optional) train the real model: put the Kaggle train.csv in data/ first
#    data/ is git-ignored, the dataset is not redistributed here
python notebooks/train_model.py --data data/train.csv
#    -> artifacts/model.joblib + artifacts/metrics.json
#       (measured results and protocol notes: TRAIN_REPORT.md)

# 2) launch the app
streamlit run app.py

# 3) run the tests (no Kaggle data needed, ~15 s)
pytest -q
```

Without an artifact at `artifacts/model.joblib` the app still works, but every score
is then produced by a hand-set **heuristic fallback that is labelled on screen as
"NOT a model result"**. Point the app at another artifact with an environment
variable (the smoke bundle generated below is the usual example):

```bash
PETRISK_MODEL_PATH=artifacts/smoke_model.joblib streamlit run app.py
```

To check that the pipeline runs end to end *without* the Kaggle data:

```bash
python notebooks/train_model.py --smoke
```

`--smoke` trains on a tiny SYNTHETIC dataset. It proves the code paths work; its
metrics are meaningless and are labelled as such everywhere (the app shows a red
banner when it loads a smoke artifact). Smoke artifacts are not kept in the repo -
regenerate them with the command above. The measured run on the real
`data/train.csv` is written up in `TRAIN_REPORT.md`.

(On Windows PowerShell set the variable first:
`$env:PETRISK_MODEL_PATH = "artifacts/smoke_model.joblib"`.)

## What is verified, what is assumed, what is simulated

Facts, assumptions and simulations never appear mixed in the UI or in the API.

**VERIFIED** (measured on the Kaggle `train.csv`, see `PROJECT_BRIEF.md`):

- 14,993 rows; `AdoptionSpeed == 4` (stalled >100 days) is **28.0%** of them.
- 83.7% of listings come from Selangor (41326) and Kuala Lumpur (41401).
- 50.8% of animals come from micro-rescuers with 1-5 listings; sterilisation itself
  does not accelerate adoption in this data - medical *uncertainty* and age weigh.
- Offline ranking quality of the **shipped model** (`artifacts/model.joblib`, variant
  `C_blend_90`: 0.90 x regularised LightGBM on the 49-column listing matrix + 0.10 x
  in-fold TF-IDF `LogisticRegression` on `Description`, PRIMARY protocol `cold_start`):
  picking the top 10% by model risk finds stalled animals **65.9%** of the time vs.
  **28.0%** for random picks, a **2.35x** lift (AUC 0.7542, PR-AUC 0.5470, Brier
  0.1676). Full numbers, per-slice error analysis and real per-listing explanations:
  `TRAIN_REPORT.md`.
- The **67.6% / 2.41x** figure (and the 0.7758 AUC) that `PROJECT_BRIEF.md` records for
  variant 5 is an **old optimistic reference** only: that variant uses
  `rescuer_total_posts`, which is informative solely under the `warm_history` protocol.
  It is **not** what the shipped `cold_start` model achieves, and must not be quoted as
  its result.

**VERIFIED (published)** - Malaysian list prices, printed by clinics, a shelter and
payment gateways. Published does **not** mean paid: this app never transacted any of it.
Each default carries its source in the `core/batch_sim.py` comment and in the UI tooltip:

- Private clinics, Selangor/KL: vaccine + sterilisation at **RM 250-600 for a cat** and
  **RM 180-800 for a dog** (`clinic_list_price_myr = 350`, the single point inside the
  published range is our choice).
- SPCA Selangor low-cost rates (`spca.org.my`): vaccination **RM 50**
  (`vaccine_unit_cost_myr`), vaccine + neutering **RM 180** - which is what the
  off-peak discount lands on (`350 * (1 - 0.4857) = RM 180.005`); shelter upkeep
  **~RM 250/month per cat** and **~RM 415/month per dog**, shown as a cost avoided and
  **never** counted as revenue.
- Gateway fee schedules: FPX via Billplz Basic **RM 1.25 flat per transaction**
  (the default mode), DuitNow QR via HitPay **1.2%** (cheaper only below RM 104.17),
  Touch 'n Go eWallet MDR **0.5% from 01/01/2027**, waived up to RM 4,000/month.

**ASSUMED** (every threshold is exposed and named in code, none was measured):

- `core/batch_sim.py::SimulationAssumptions`: tutor buyer rate (5% of MAU), tutor
  price (RM 230 - a RM 120 / 34% saving against the RM 350 list price), off-peak batch
  discount (0.4857), which gateway mode is used, share of margin redirected to
  subsidies (50%), tutors per batch (20), batch close rate (80%), no-show rate (10%),
  FX (4.40), hosting and inference cost (USD 0 - free tiers + local CPU).
- `core/scoring.py::ASSUMED_GUARDRAILS`: minimum account age (30 days), maximum
  active listings (50), vouchers per month (2), accounts per device (3), completed
  handovers (1).
- `core/scoring.py::HEURISTIC_WEIGHTS`: fallback odds multipliers, used only when no
  artifact exists.

**SIMULATED** (no real money, clinic, escrow or user involved):

- The whole group-buy flow: pledge -> simulated FPX / DuitNow QR payment -> escrow ->
  clinic confirmation -> release, with expired vouchers refunded (`ESCROW_STEPS`).
- Revenue, clinic payout, margin, subsidy pool, voucher allocation and the
  "pets served" figure. The app shows a `SIMULATED CHECKOUT / ESCROW` badge and the
  `IS_SIMULATION_NOTICE` text on the batch tab.
- The 65.9% vs 28.0% comparison is an offline prioritisation proxy, **not** a causal
  effect of handing out a voucher.

## Two evaluation protocols (read this before quoting a number)

`notebooks/train_model.py` reports every variant under two labels and never blends
them:

| Protocol | Split | What it means |
|---|---|---|
| `cold_start` (**PRIMARY**) | `GroupKFold(5)` grouped by `RescuerID` | No rescuer is in both train and validation, so `rescuer_total_posts` is constant (cold-start value 1) on the validation side - exactly what the app sees for a brand-new rescuer. |
| `warm_history` (SECONDARY, optimistic) | `StratifiedKFold(5)` on rows | The same rescuer may appear in train and validation. This is the only protocol in which rescuer history can help, and it overstates production accuracy because most animals come from micro-rescuers. |

Any headline number (Top-10% precision, lift, AUC) must name its protocol. The
baselines recorded in `PROJECT_BRIEF.md` predate this split; the brief now carries a
note explaining that those rows are an **old optimistic `warm_history` reference**:
the variants using `rescuer_total_posts` (including the 0.7758 AUC / 67.6% / 2.42x
entry) cannot be reproduced under `cold_start`, and they are **not** the shipped model.
The exported artifact is **selected on the PRIMARY protocol**: `C_blend_90`,
AUC 0.7542, PR-AUC 0.5470, Brier 0.1676, Top-10% precision **65.9%** (2.35x over the
28.0% base rate). `core/batch_sim.py::VERIFIED_TOP10_PRECISION` holds exactly that
number, so the app and the simulation never display the legacy 67.6% as a result.
Measured detail and the reconciliation against the brief: `TRAIN_REPORT.md`.

Anti-leakage: the TF-IDF vectorizer, the text head, the LightGBM trees, the
early-stopping probe and the rescuer-count table are all fitted inside each fold.
Probability calibration is a cross-fitted Platt (logistic) fit on out-of-fold scores,
so Brier scores and the reliability table are honest; they are also reported
before/after calibration.

Per-listing output of `core.scoring.score_animal`: `risk_probability` (raw),
`risk_probability_calibrated`, `priority_key` / `priority_label` (P1/P2/P3, a policy
band, not a learned quantity), `voucher_action`, `top_reasons` and `signals`
(readable facts about the record), `model_source`
(`trained_artifact` | `heuristic_fallback` | `not_scored`), `model_note`, `warnings`
(clipping and cold-start notes). `validate_record` runs first: an invalid record is
never scored and comes back with `ok: False` plus the exact error list.

## The app (`streamlit run app.py`)

A sidebar and two tabs, nothing else.

**Sidebar** - model status (artifact name, variant, training timestamp, `cold_start`
metrics table, or a red banner if the loaded artifact came from `--smoke`), plus the
one-line "verified vs. assumed" reminder.

**Tab 1 - Group-Buy Batch (Demo)**: the SIMULATED money flow with a discreet
`SIMULATED CHECKOUT / ESCROW` badge and the full notice on screen. Sliders for the
`SimulationAssumptions` drive a simulated month (revenue, clinic payout, gross
margin, subsidy pool, net margin, subsidised vouchers funded, payment fees, USD
hosting + inference per 1,000 users). Every control has a tooltip that says what it
controls and whether it is VERIFIED (published price) or ASSUMED, and the
"SimulationAssumptions" table prints that same `basis` column next to each value.
With the calibrated defaults (RM 350 list price, RM 230 tutor price, ~RM 180 clinic
batch cost, FPX RM 1.25 flat) and 1,000 MAU the simulation shows revenue RM 9,430.00,
clinic payout RM 7,380.20, gross margin RM 1,987.30, subsidy pool RM 993.65 and 5
subsidised vouchers - or ~19 SPCA Selangor vaccinations at RM 50 each, shown as the
metric delta. All of it is simulated, and the parts that are ASSUMED are labelled as
such, not a forecast. A caption compares the published gateway fees for the same
month (FPX flat RM 62.50 vs. DuitNow QR 1.2% RM 138.00 vs. Touch 'n Go eWallet 0.5%
RM 57.50, waived under RM 4,000/month) and another states the SPCA Selangor shelter
upkeep (RM 250/month cat, RM 415/month dog) as a cost avoided, **not** revenue. If
the tutor price drops below the batch clinic cost the page shows the `margin_warning`
("this batch loses money"). Below that: the escrow steps, the
voucher allocation demo (a synthetic 8-listing pool ranked by the real scoring code)
and the micro-rescuer anti-abuse check with its ASSUMED thresholds listed.

**Tab 2 - Live Rescue Risk Scorer**: a web form in English labels (mapped back to the
Kaggle integer codes) where the main inputs carry a tooltip naming the VERIFIED Kaggle
column they mirror, an optional raw-JSON text area, and a CSV batch (upload or
paste) that scores only rows passing `validate_record` and shows the rejected rows
with their errors, plus a download of the scored CSV. Invalid JSON, non-mapping JSON,
out-of-range values and unreadable CSVs are reported on screen and never break the
page; age >255 and fee >RM 1,000 are clipped and explained in a warning.

## Repository layout

```
app.py                  thin Streamlit UI (English), two tabs
core/features.py        shared feature engineering + FEATURE_COLUMNS contract
core/model.py           PetFinderRiskModel (regularised LightGBM + in-fold TF-IDF text
                        head), PlattCalibrator (shipped), IsotonicCalibrator
core/scoring.py         load_model, validate_record, score_animal, score_batch,
                        score_frame, priority bands, ASSUMED_GUARDRAILS
core/batch_sim.py       SIMULATION: SimulationAssumptions, escrow steps, monthly
                        unit economics, voucher allocation
notebooks/train_model.py  CV training script (mirror of the public Kaggle Notebook)
notebooks/kaggle_submission.ipynb  self-contained public Kaggle notebook: pastes
                        core/features.py + core/model.py inline, runs both protocols on
                        the same GroupKFold(5) folds (signature 402a7409d04d printed),
                        prints the A/B/C_blend_90/D ablation table, writes the four
                        writeup figures (fig4 carries the PhotoAmt == 0 slice),
                        3 pred_contrib examples and the unit-economics block
artifacts/              model.joblib (git-ignored, re-export with the training
                        script) + metrics.json; the smoke_* files are synthetic-only
                        and git-ignored as well
tests/                  pytest suite (core contracts + headless Streamlit UI tests)
PROJECT_BRIEF.md        verified facts, EDA numbers, baselines (Portuguese)
CHECKLIST.md            competition submission checklist (Portuguese)
```

## Tests

```bash
pytest -q
```

106 tests (`tests/test_core.py`: 87, `tests/test_app.py`: 19), ~15 s, no Kaggle data
and no network required. `tests/conftest.py` builds a
60-row synthetic frame and a tiny fitted bundle, so the suite proves *contracts*
(column order, float32 dtype, clipping, calibration, guardrail verdicts, empty-frame
handling, JSON shape of the metrics file, the app rendering and every error path) and
never claims model quality. One test runs `notebooks/train_model.py --smoke` in a
subprocess end to end. The UI tests use `streamlit.testing.v1.AppTest` and point the
app at a chosen artifact through `PETRISK_MODEL_PATH`.

## Constraints this repository keeps

- No LLM at runtime, no network call, no scraping of the real PetFinder.my site.
- No physical goods, inventory or logistics: the voucher is a digital service.
- No copied GPL code (e.g. sheltermanager/asm3); everything here is original MIT code.
- Verified facts, ASSUMED parameters and SIMULATED flows stay separated in code, in
  the UI and in the docs.

## License

MIT - see [LICENSE](LICENSE).
