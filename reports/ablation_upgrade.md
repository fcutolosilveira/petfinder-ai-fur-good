# Ablation study: can the 0.7135-AUC cold-start model be improved?

- target: `AdoptionSpeed == 4 (>100 days, stalled)`
- rows: 14,993 | rescuers: 5,595 | positive rate: 27.99%
- split: `GroupKFold(5)` grouped by `RescuerID`, fold signature `402a7409d04d` -- the same folds for A/B/C/D (matches `notebooks/train_model.py`: True)
- cold-start checks: 14,993 rows scored, 0 rows sharing a rescuer with fold-train, `rescuer_total_posts` = 1.0
- BreedID 307: data/breed_labels.csv not found: BreedID 307 is *assumed* to be 'Mixed Breed' (Kaggle breed_labels.csv) but could not be verified here, so the column is named `breed1_is_307`
- variant-B feature count: 49
- regularised LightGBM: {'objective': 'binary', 'n_estimators': 4000, 'learning_rate': 0.02, 'num_leaves': 15, 'min_child_samples': 40, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'reg_lambda': 1.0, 'random_state': 42, 'n_jobs': -1, 'verbose': -1}
- early stopping: 100 rounds on AUC, inner 3-fold GroupKFold over the fold-train rescuers (mean best iteration), then refit on the fold-train rows; `--es-on-val` used: False
- blend weights on the LightGBM part: [0.9, 0.95]

## 1. Out-of-fold comparison

| variant | ROC-AUC | PR-AUC | LogLoss | Brier | ECE | Top-10% prec | Top-10% lift | fold AUC range |
|---|---|---|---|---|---|---|---|---|
| A_baseline | 0.7135 | 0.4761 | 0.5405 | 0.1806 | 0.0362 | 0.5717 | 2.04x | 0.6930-0.7361 |
| B_listing_features | 0.7509 | 0.5433 | 0.5092 | 0.1680 | 0.0104 | 0.6564 | 2.35x | 0.7439-0.7583 |
| C_blend_90 | 0.7541 | 0.5465 | 0.5081 | 0.1676 | 0.0180 | 0.6584 | 2.35x | 0.7481-0.7623 |
| C_blend_95 | 0.7526 | 0.5450 | 0.5084 | 0.1677 | 0.0125 | 0.6558 | 2.34x | 0.7462-0.7603 |
| D_with_rescuer_volume | 0.7647 | 0.5523 | 0.5019 | 0.1654 | 0.0175 | 0.6564 | 2.35x | 0.7345-0.8046 |
| C_text_only | 0.6277 | 0.3713 | 0.5754 | 0.1952 | 0.0230 | 0.4189 | 1.50x | n/a |

`C_text_only` is a diagnostic row (the description-only text model on its own), not a candidate.

## 2. Calibration: raw vs Platt vs isotonic

Cross-fitted with `StratifiedKFold(5, shuffle=True, random_state=42)` on the OOF vector -- the same recipe as `notebooks/train_model.py::cross_fitted_calibration`.

| variant | calibration | brier | logloss | ece | auc |
|---|---|---|---|---|---|
| A_baseline | raw | 0.1806 | 0.5405 | 0.0362 | 0.7135 |
| A_baseline | platt | 0.1788 | 0.5346 | 0.0051 | 0.7134 |
| A_baseline | isotonic | 0.1791 | 0.5363 | 0.0042 | 0.7101 |
| B_listing_features | raw | 0.168 | 0.5092 | 0.0104 | 0.7509 |
| B_listing_features | platt | 0.1681 | 0.5093 | 0.0085 | 0.7508 |
| B_listing_features | isotonic | 0.1682 | 0.5103 | 0.0038 | 0.7486 |
| C_blend_90 | raw | 0.1676 | 0.5081 | 0.018 | 0.7541 |
| C_blend_90 | platt | 0.1674 | 0.507 | 0.0094 | 0.754 |
| C_blend_90 | isotonic | 0.1675 | 0.5091 | 0.0049 | 0.7521 |
| C_blend_95 | raw | 0.1677 | 0.5084 | 0.0125 | 0.7526 |
| C_blend_95 | platt | 0.1677 | 0.5081 | 0.0082 | 0.7525 |
| C_blend_95 | isotonic | 0.1679 | 0.5102 | 0.0053 | 0.7499 |
| D_with_rescuer_volume | raw | 0.1654 | 0.5019 | 0.0175 | 0.7647 |
| D_with_rescuer_volume | platt | 0.1652 | 0.5015 | 0.011 | 0.7646 |
| D_with_rescuer_volume | isotonic | 0.1653 | 0.504 | 0.0042 | 0.7626 |

## 3. Subgroup calibration (best variant: D_with_rescuer_volume)

| cut | group | n | positives | predicted_rate | actual_rate | gap | auc |
|---|---|---|---|---|---|---|---|
| (all rows) | (all rows) | 14993 | 4197 | 0.2774 | 0.2799 | -0.0025 | 0.7647 |
| PhotoAmt | PhotoAmt == 0 | 341 | 213 | 0.5311 | 0.6246 | -0.0935 | 0.7177 |
| PhotoAmt | PhotoAmt > 0 | 14652 | 3984 | 0.2715 | 0.2719 | -0.0004 | 0.7602 |
| Age | 0-3m | 7952 | 1468 | 0.1972 | 0.1846 | 0.0126 | 0.7502 |
| Age | 4-12m | 4259 | 1622 | 0.365 | 0.3808 | -0.0158 | 0.7104 |
| Age | 13-24m | 1241 | 531 | 0.4068 | 0.4279 | -0.0211 | 0.6994 |
| Age | 25m+ | 1541 | 576 | 0.345 | 0.3738 | -0.0288 | 0.748 |
| Type | Dog (Type 1) | 8132 | 2414 | 0.2915 | 0.2969 | -0.0054 | 0.7599 |
| Type | Cat (Type 2) | 6861 | 1783 | 0.2608 | 0.2599 | 0.0009 | 0.7698 |

`gap` = predicted - actual (positive = the model over-predicts stalls in that group).

## 4. Variant D: `rescuer_listings` (account volume, no target labels)

Rows where a fold-train-only count would be cold-start: 14,993 / 14,993 (so a fold-train-only count is constant 1 and identical to B by construction).

| rescuer_listings | rows | rescuers | positive_rate | auc_A_baseline | auc_B_listing_features | auc_D_with_rescuer_volume |
|---|---|---|---|---|---|---|
| 1 listing | 3783 | 3783 | 0.4367 | 0.6577 | 0.7105 | 0.7055 |
| 2-19 listings | 6731 | 1727 | 0.2595 | 0.7004 | 0.7386 | 0.7451 |
| 20+ listings | 4479 | 85 | 0.1782 | 0.7487 | 0.7889 | 0.7513 |

Reading the D result:
- 1 listing: B 0.7105 -> D 0.7055 (-0.0050); rows 3,783, stall rate 43.7%
- 2-19 listings: B 0.7386 -> D 0.7451 (+0.0066); rows 6,731, stall rate 26.0%
- 20+ listings: B 0.7889 -> D 0.7513 (-0.0376); rows 4,479, stall rate 17.8%
- Top-10% precision: B 0.6564 vs D 0.6564

Account volume mostly predicts the *base rate* of a rescuer (see the stall rate per stratum), so D's global ROC-AUC gain is largely cross-stratum re-ordering: inside a stratum it does not help and can cost a little, and the operational top-10% list barely moves. A genuinely new rescuer has volume 1 by definition.

## 5. Top 15 features by gain

Booster: D_with_rescuer_volume (mean gain over the folds).

| feature | mean_gain | gain_share |
|---|---|---|
| rescuer_listings | 17,190 | 23.5% |
| age_months | 11,373 | 15.6% |
| cat_breed1 | 9,971 | 13.7% |
| photo_per_pet | 5,837 | 8.0% |
| sterilized_is_no | 4,810 | 6.6% |
| breed1_is_307 | 3,112 | 4.3% |
| age_log1p | 3,103 | 4.3% |
| desc_len | 2,326 | 3.2% |
| desc_upper_ratio | 2,303 | 3.2% |
| cat_state | 2,269 | 3.1% |
| desc_words | 1,464 | 2.0% |
| cat_breed2 | 1,401 | 1.9% |
| fee_myr | 1,122 | 1.5% |
| photo_amt | 1,030 | 1.4% |
| sterilized_code | 911 | 1.2% |

### 5b. Same table without the account-volume feature (`B_listing_features`, the best non-transductive booster)

| feature | mean_gain | gain_share |
|---|---|---|
| age_months | 14,241 | 19.7% |
| cat_breed1 | 11,394 | 15.7% |
| photo_per_pet | 8,898 | 12.3% |
| sterilized_is_no | 4,686 | 6.5% |
| desc_upper_ratio | 4,612 | 6.4% |
| desc_len | 3,065 | 4.2% |
| age_log1p | 2,803 | 3.9% |
| desc_words | 2,484 | 3.4% |
| cat_state | 2,408 | 3.3% |
| cat_breed2 | 2,237 | 3.1% |
| breed1_is_307 | 2,115 | 2.9% |
| fee_myr | 1,626 | 2.2% |
| photo_amt | 1,499 | 2.1% |
| quantity | 1,438 | 2.0% |
| maturity_code | 1,375 | 1.9% |

## 6. Description-TF-IDF terms (variant C, mean coefficient across folds)

| term | mean_coef | direction |
|---|---|---|
| siblings | -1.8713 | adopt |
| must | -1.7131 | adopt |
| kitten | -1.7069 | adopt |
| already | -1.6792 | adopt |
| compulsory | -1.6264 | adopt |
| adoption | -1.6260 | adopt |
| email | -1.6019 | adopt |
| found | -1.5962 | adopt |
| rachel | -1.4776 | adopt |
| at | -1.4688 | adopt |
| dog | +1.6068 | stall (risk) |
| whatsapp | +1.6000 | stall (risk) |
| for her | +1.4824 | stall (risk) |
| other dogs | +1.3212 | stall (risk) |
| loyal | +1.3161 | stall (risk) |
| us if | +1.2903 | stall (risk) |
| female dog | +1.2855 | stall (risk) |
| open for | +1.2854 | stall (risk) |
| contact furry | +1.2729 | stall (risk) |
| very friendly | +1.2640 | stall (risk) |

## 7. Caveats

- `rescuer_total_posts` is the cold-start constant 1 for every scored row under `GroupKFold` by `RescuerID`; that is asserted, not assumed.
- `rescuer_listings` (variant D) uses the account volume over the whole catalogue and no labels; it is transductive and must not be read as a cold-start feature.
- Metrics are single-split OOF numbers; differences below ~0.003 AUC are inside fold-to-fold noise (`fold AUC range` column).
- The calibrators are second-level fits on out-of-fold scores (cross-fitted, row-level, mirroring train_model.py); they never see the fold that scores them, but they are not fitted inside the group folds.
- `artifacts/model.joblib` was not touched by this script.
