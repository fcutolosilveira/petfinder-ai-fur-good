"""Headless tests for the pure-Python core.

Run with:  pytest -q
No Streamlit, no network, no Kaggle data required.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import REPO_ROOT, make_listing
from core import batch_sim
from core.features import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    MIXED_BREED_CODE,
    build_description_corpus,
    build_features,
    build_listing_matrix,
    build_text_corpus,
    clean_text,
    records_to_frame,
    rescuer_counts_from,
    target_from,
)
from core.model import IsotonicCalibrator, PetFinderRiskModel, PlattCalibrator
from core.scoring import (
    ASSUMED_GUARDRAILS,
    FEATURE_LABELS,
    PRIORITY_BANDS,
    _factor_label,
    load_model,
    priority_band,
    record_warnings,
    rescuer_subsidy_eligibility,
    score_animal,
    score_batch,
    score_frame,
    validate_record,
)


# ===========================================================  core.features  ==
class TestFeatures:
    def test_columns_order_and_dtype_are_a_contract(self, tiny_frame):
        feats = build_features(tiny_frame)
        assert tuple(feats.columns) == FEATURE_COLUMNS
        assert feats.shape == (len(tiny_frame), len(FEATURE_COLUMNS))
        assert set(feats.dtypes.unique()) == {np.dtype("float32")}

    def test_no_infinities_even_on_absurd_values(self):
        feats = build_features(
            pd.DataFrame(
                [
                    make_listing(Age=10**6, Fee=10**6, Quantity=10**4, PhotoAmt=999, VideoAmt=99),
                    make_listing(Age=-5, Fee=-5, Quantity=0, PhotoAmt=-1, VideoAmt=-1),
                ]
            )
        )
        assert not np.isinf(feats.to_numpy(dtype="float64")).any()

    def test_fee_3000_is_capped_and_flagged(self):
        row = build_features(pd.DataFrame([make_listing(Fee=3000)])).iloc[0]
        assert row["fee_myr"] == pytest.approx(1000.0)
        assert row["fee_is_capped"] == 1.0
        assert row["fee_is_free"] == 0.0
        assert row["fee_missing"] == 0.0

    def test_missing_fee_is_marked_missing_not_free(self):
        record = make_listing()
        record.pop("Fee")
        row = build_features(pd.DataFrame([record])).iloc[0]
        assert row["fee_missing"] == 1.0
        assert row["fee_is_free"] == 0.0
        assert np.isnan(row["fee_myr"])

    def test_age_zero_newborn_is_valid(self):
        row = build_features(pd.DataFrame([make_listing(Age=0)])).iloc[0]
        assert row["age_months"] == 0.0
        assert row["age_is_zero"] == 1.0
        assert row["age_band"] == 0.0
        assert row["age_log1p"] == 0.0

    def test_negative_age_is_treated_as_unknown(self):
        row = build_features(pd.DataFrame([make_listing(Age=-3)])).iloc[0]
        assert np.isnan(row["age_months"])
        assert row["age_band"] == -1.0
        assert row["age_is_zero"] == 0.0

    def test_age_is_clipped_to_dataset_maximum(self):
        row = build_features(pd.DataFrame([make_listing(Age=9999)])).iloc[0]
        assert row["age_months"] == pytest.approx(255.0)

    def test_age_band_boundaries(self):
        ages = [0, 2, 3, 11, 12, 35, 36, 71, 72, 200]
        expected = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
        feats = build_features(pd.DataFrame([make_listing(Age=a) for a in ages]))
        assert list(feats["age_band"]) == expected

    def test_empty_description_and_name(self):
        row = build_features(pd.DataFrame([make_listing(Description="", Name="")])).iloc[0]
        assert row["desc_is_empty"] == 1.0
        assert row["desc_len"] == 0.0
        assert np.isnan(row["desc_words"])
        assert row["name_is_empty"] == 1.0

    def test_null_description_does_not_raise(self):
        record = make_listing()
        record["Description"] = None
        row = build_features(pd.DataFrame([record])).iloc[0]
        assert row["desc_is_empty"] == 1.0

    def test_type_accepts_integers_and_english_labels(self):
        feats = build_features(
            pd.DataFrame(
                [
                    make_listing(Type=1),
                    make_listing(Type="Cat"),
                    make_listing(Type="dog"),
                    make_listing(Type="Bird"),
                    make_listing(Type=None),
                ]
            )
        )
        assert list(feats["type_code"]) == [1.0, 2.0, 1.0, -1.0, -1.0]
        assert list(feats["is_dog"]) == [1.0, 0.0, 1.0, 0.0, 0.0]
        assert list(feats["is_cat"]) == [0.0, 1.0, 0.0, 0.0, 0.0]

    def test_medical_uncertainty_flags_codes_3_and_unknown(self):
        sure = build_features(pd.DataFrame([make_listing()])).iloc[0]
        unsure = build_features(
            pd.DataFrame([make_listing(Vaccinated=3, Dewormed=3, Sterilized=3, Health=3)])
        ).iloc[0]
        stripped = {
            k: v
            for k, v in make_listing().items()
            if k not in {"Vaccinated", "Dewormed", "Sterilized", "Health"}
        }
        unknown = build_features(pd.DataFrame([stripped])).iloc[0]
        assert sure["medical_uncertain"] == 0.0
        assert unsure["medical_uncertain"] == 1.0
        assert unknown["medical_uncertain"] == 1.0
        assert unknown["vaccinated_code"] == -1.0
        assert unsure["health_serious"] == 1.0
        assert unsure["sterilized_is_no"] == 0.0
        assert unsure["sterilized_unknown"] == 1.0

    def test_klang_valley_only_for_selangor_and_kl(self):
        feats = build_features(
            pd.DataFrame(
                [
                    make_listing(State=41326),
                    make_listing(State=41401),
                    make_listing(State=41336),
                    make_listing(State=None),
                ]
            )
        )
        assert list(feats["is_klang_valley"]) == [1.0, 1.0, 0.0, 0.0]
        assert list(feats["state_missing"]) == [0.0, 0.0, 0.0, 1.0]
        assert list(feats["state_code"]) == [41326.0, 41401.0, 41336.0, -1.0]

    def test_rescuer_cold_start_defaults_to_one(self, tiny_frame):
        counts = rescuer_counts_from(tiny_frame)
        feats = build_features(
            pd.DataFrame([make_listing(RescuerID="R0"), make_listing(RescuerID="UNSEEN")]),
            counts,
        )
        assert feats.iloc[0]["rescuer_total_posts"] == pytest.approx(float(counts["R0"]))
        assert feats.iloc[0]["rescuer_cold_start"] == 0.0  # R0 has 5 synthetic listings
        assert feats.iloc[1]["rescuer_total_posts"] == 1.0
        assert feats.iloc[1]["rescuer_cold_start"] == 1.0

    def test_missing_rescuer_id_is_a_cold_start(self):
        record = make_listing()
        record.pop("RescuerID")
        row = build_features(pd.DataFrame([record])).iloc[0]
        assert row["rescuer_total_posts"] == 1.0
        assert row["rescuer_cold_start"] == 1.0

    def test_empty_frame_returns_empty_matrix_with_all_columns(self):
        feats = build_features(pd.DataFrame())
        assert feats.empty
        assert tuple(feats.columns) == FEATURE_COLUMNS

    def test_build_features_accepts_none(self):
        assert build_features(None).empty

    def test_clean_text_never_returns_nan(self):
        cleaned = clean_text(pd.Series([None, "  a   b  ", 3, np.nan]))
        assert list(cleaned) == ["", "a b", "3", ""]

    def test_text_corpus_joins_name_and_description(self):
        corpus = build_text_corpus(
            pd.DataFrame([make_listing(Name="Milo", Description="  Friendly   pup ")])
        )
        assert corpus.iloc[0] == "Milo Friendly pup"

    def test_text_corpus_joins_name_and_description(self):
        corpus = build_text_corpus(
            pd.DataFrame([make_listing(Name="Milo", Description="  Friendly   pup ")])
        )
        assert corpus.iloc[0] == "Milo Friendly pup"

    def test_description_corpus_is_the_description_alone(self):
        corpus = build_description_corpus(
            pd.DataFrame([make_listing(Name="Milo", Description="  Friendly   pup ")])
        )
        assert list(corpus) == ["Friendly pup"]
        assert list(build_description_corpus(pd.DataFrame([make_listing(Description=None)]))) == [""]

    def test_listing_matrix_is_46_numeric_plus_3_native_categoricals(self, tiny_frame):
        matrix = build_listing_matrix(tiny_frame)
        assert matrix.shape == (len(tiny_frame), 49)
        assert tuple(matrix.columns) == FEATURE_COLUMNS + CATEGORICAL_COLUMNS
        for column in CATEGORICAL_COLUMNS:
            assert isinstance(matrix[column].dtype, pd.CategoricalDtype)
        numeric = matrix.drop(columns=list(CATEGORICAL_COLUMNS))
        assert all(np.issubdtype(dtype, np.floating) for dtype in numeric.dtypes)
        assert len(FEATURE_COLUMNS) == 46 and len(CATEGORICAL_COLUMNS) == 3

    def test_listing_matrix_keeps_the_raw_breed_code_and_flags_307(self, tiny_frame):
        frame = pd.DataFrame(
            [
                make_listing(Breed1=MIXED_BREED_CODE),
                make_listing(Breed1=129),
                make_listing(Breed1=None),
            ]
        )
        matrix = build_listing_matrix(frame)
        assert list(matrix["breed1_is_307"]) == [1.0, 0.0, 0.0]
        # raw Kaggle code, never one-hot; a missing code becomes -1
        assert matrix["cat_breed1"].astype("float64").tolist() == [307.0, 129.0, -1.0]
        assert matrix["cat_breed1"].cat.categories.tolist() == [-1, 129, 307]

    def test_listing_matrix_reuses_the_fit_time_categories(self, tiny_frame):
        train = build_listing_matrix(pd.DataFrame([make_listing(Breed1=129, State=41326)]))
        categories = {c: train[c].cat.categories for c in CATEGORICAL_COLUMNS}
        unseen = build_listing_matrix(
            pd.DataFrame([make_listing(Breed1=9999, State=99999)]), categories=categories
        )
        assert unseen["cat_breed1"].cat.categories.tolist() == [129]
        assert unseen["cat_breed1"].isna().all()
        assert unseen["cat_state"].isna().all()

    def test_listing_matrix_handles_an_empty_frame(self):
        matrix = build_listing_matrix(pd.DataFrame())
        assert matrix.empty
        assert tuple(matrix.columns) == FEATURE_COLUMNS + CATEGORICAL_COLUMNS

    def test_records_to_frame_and_target_from(self):
        frame = records_to_frame([make_listing(), make_listing(AdoptionSpeed=4)])
        assert len(frame) == 2
        assert list(target_from(frame)) == [0, 1]
        with pytest.raises(KeyError):
            target_from(frame.drop(columns=["AdoptionSpeed"]))


# ============================================================  validation  ===
class TestValidation:
    def test_valid_integer_codes_pass(self):
        assert validate_record(make_listing()) == []

    def test_accepts_english_labels_from_the_web_form(self):
        record = {
            "Type": "Cat",
            "Age": 3,
            "Gender": "Female",
            "MaturitySize": "Small",
            "FurLength": "Short",
            "Health": "Healthy",
        }
        assert validate_record(record) == []

    def test_rejects_non_mapping(self):
        errors = validate_record(["not", "a", "dict"])  # type: ignore[arg-type]
        assert len(errors) == 1 and "mapping" in errors[0]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("Type", "Bird"),
            ("Type", None),
            ("Age", -1),
            ("Age", "abc"),
            ("Fee", "abc"),
            ("Fee", -5),
            ("Quantity", 0),
            ("PhotoAmt", -1),
            ("Gender", 9),
            ("Health", 4),
            ("State", "Selangor"),
        ],
    )
    def test_invalid_values_are_rejected(self, field, value):
        errors = validate_record(make_listing(**{field: value}))
        assert errors, f"{field}={value!r} should have been rejected"

    def test_age_zero_is_allowed_but_warned(self):
        record = make_listing(Age=0)
        assert validate_record(record) == []
        assert any("newborn" in w for w in record_warnings(record))

    def test_warnings_for_capped_fee_empty_description_and_missing_rescuer(self):
        record = make_listing(Fee=3000, Description="")
        record.pop("RescuerID")
        warnings = record_warnings(record)
        text = " ".join(warnings)
        assert "fee_is_capped=1" in text
        assert "desc_is_empty=1" in text
        assert "cold-start" in text

    def test_over_max_age_and_missing_state_are_warned(self):
        record = make_listing(Age=400, State=None)
        text = " ".join(record_warnings(record))
        assert "clipped to 255" in text
        assert "outside the Klang Valley" in text


# =============================================================  priority  ====
class TestPriorityBands:
    @pytest.mark.parametrize(
        ("probability", "expected"),
        [(1.0, "P1"), (0.55, "P1"), (0.549, "P2"), (0.35, "P2"), (0.3499, "P3"), (0.0, "P3")],
    )
    def test_thresholds(self, probability, expected):
        assert priority_band(probability)["key"] == expected

    def test_bands_are_ordered_and_documented(self):
        keys = [band["key"] for band in PRIORITY_BANDS]
        assert keys == ["P1", "P2", "P3"]
        mins = [band["min_probability"] for band in PRIORITY_BANDS]
        assert mins == sorted(mins, reverse=True)
        for band in PRIORITY_BANDS:
            assert band["voucher_action"] and band["label"]


# ==============================================================  scoring  ====
class TestScoring:
    def test_missing_artifact_falls_back_to_a_labelled_heuristic(self, tmp_path):
        result = score_animal(make_listing(), model_path=tmp_path / "absent.joblib")
        assert result["ok"] is True
        assert result["model_source"] == "heuristic_fallback"
        assert "NOT a model result" in result["model_note"]
        assert 0.0 <= result["risk_probability"] <= 1.0
        assert result["priority_key"] in {"P1", "P2", "P3"}
        assert isinstance(result["top_reasons"], list)
        # no artifact -> no LightGBM contributions: the labelled heuristic path is kept
        assert result["factor_source"] == "heuristic_fallback"
        assert result["top_factors"] is None
        assert result["model_variant"] is None and result["model_trained_at"] is None

    def test_heuristic_moves_in_the_documented_direction(self, tmp_path):
        missing = tmp_path / "absent.joblib"
        clean = score_animal(make_listing(), model_path=missing)["risk_probability"]
        uncertain = score_animal(
            make_listing(Vaccinated=3, Dewormed=3, Sterilized=3, Health=3, Description="",
                         PhotoAmt=0, Age=48, State=41336),
            model_path=missing,
        )["risk_probability"]
        assert uncertain > clean

    def test_invalid_record_is_rejected_and_never_scored(self, tmp_path):
        result = score_animal(make_listing(Type="Bird"), model_path=tmp_path / "absent.joblib")
        assert result["ok"] is False
        assert result["errors"]
        assert result["model_source"] == "not_scored"
        assert result["risk_probability"] is None
        assert result["priority_key"] is None
        assert result["top_reasons"] == []
        assert result["factor_source"] == "not_scored"
        assert result["top_factors"] is None

    def test_trained_bundle_is_used_when_provided(self, fitted_bundle):
        result = score_animal(make_listing(), model=fitted_bundle)
        assert result["ok"] is True
        assert result["model_source"] == "trained_artifact"
        assert 0.0 <= result["risk_probability"] <= 1.0
        assert 0.0 <= result["risk_probability_calibrated"] <= 1.0
        assert result["priority_key"] == priority_band(result["risk_probability_calibrated"])["key"]
        # a loaded LightGBM bundle explains the listing with real pred_contrib factors
        assert result["factor_source"] == "lightgbm_pred_contrib"
        assert result["model_variant"] == "C_blend_90"

    def test_real_factors_are_exact_lightgbm_contributions(self, fitted_bundle):
        result = score_animal(
            make_listing(PhotoAmt=0, Description="", Age=48), model=fitted_bundle
        )
        assert result["factor_source"] == "lightgbm_pred_contrib"
        factors = result["top_factors"]
        assert factors["method"].startswith("lightgbm_pred_contrib")
        assert factors["scale"].startswith("log-odds")
        entries = factors["positive"] + factors["negative"]
        assert entries, "a scored listing must expose at least one non-zero factor"
        assert len(entries) <= 10
        for entry in entries:
            assert set(entry) == {"feature", "label", "value", "contribution", "direction"}
            assert entry["contribution"] != 0.0
            expected = "increases_risk" if entry["contribution"] > 0 else "decreases_risk"
            assert entry["direction"] == expected
            assert entry["label"] != ""
        # bias + all contributions == the LightGBM margin, and sigmoid(margin) is the
        # LightGBM head of the blend; the shipped score adds 0.10 x the text head
        margin = factors["predicted_margin"]
        frame = pd.DataFrame([make_listing(PhotoAmt=0, Description="", Age=48)])
        parts = fitted_bundle["model"].predict_parts(frame)
        expected_probability = 1.0 / (1.0 + float(np.exp(-margin)))
        assert expected_probability == pytest.approx(float(parts["lightgbm"][0]), abs=1e-6)
        assert result["risk_probability"] == pytest.approx(float(parts["blend"][0]), abs=1e-9)
        weight = float(parts["text_weight"])
        assert result["risk_probability"] == pytest.approx(
            (1.0 - weight) * float(parts["lightgbm"][0]) + weight * float(parts["text"][0]),
            abs=1e-9,
        )
        # the readable reasons are the same factors, on the log-odds scale
        assert result["top_reasons"]
        assert all("log-odds" in reason for reason in result["top_reasons"])
        names = set(fitted_bundle["model"].feature_names())
        assert all(entry["feature"] in names for entry in entries)
        # values are plain numbers (or None), never NaN
        for entry in entries:
            assert entry["value"] is None or np.isfinite(entry["value"])

    def test_every_model_feature_has_a_readable_label(self, fitted_bundle):
        # every tabular feature the design matrix can produce is labelled
        assert set(FEATURE_COLUMNS).issubset(set(FEATURE_LABELS))
        assert all(FEATURE_LABELS[name] for name in FEATURE_COLUMNS)
        # ... and so is every tabular column the fitted model actually uses
        model = fitted_bundle["model"]
        tabular = [name for name in model.feature_names() if not name.startswith("tfidf::")]
        assert set(tabular).issubset(set(FEATURE_LABELS))
        # TF-IDF columns are labelled from their term
        assert _factor_label("tfidf::playful") == "Text: 'playful'"
        assert _factor_label("photo_is_zero") == FEATURE_LABELS["photo_is_zero"]
        assert _factor_label("some_unknown_column") == "some_unknown_column"

    def test_explanation_failure_never_breaks_scoring(self, fitted_bundle):
        class BrokenExplainer:
            """Scores normally but raises on contributions."""

            def __init__(self, inner):
                self.inner = inner

            def predict_proba(self, frame):
                return self.inner.predict_proba(frame)

            def contributions(self, frame):
                raise RuntimeError("contributions unavailable")

        bundle = dict(fitted_bundle)
        bundle["model"] = BrokenExplainer(fitted_bundle["model"])
        result = score_animal(make_listing(), model=bundle)
        assert result["ok"] is True
        assert result["model_source"] == "trained_artifact"
        assert result["factor_source"] == "unavailable"
        assert result["top_factors"] is None
        assert isinstance(result["top_reasons"], list)

    def test_artifact_round_trips_through_disk(self, fitted_bundle):
        bundle = load_model(fitted_bundle["artifact_path"])
        assert bundle is not None and "model" in bundle
        assert bundle["artifact_path"].endswith("model.joblib")

    def test_load_model_returns_none_for_missing_or_corrupt_files(self, tmp_path):
        assert load_model(tmp_path / "absent.joblib") is None
        corrupt = tmp_path / "corrupt.joblib"
        corrupt.write_bytes(b"not a joblib file")
        assert load_model(corrupt) is None

    def test_batch_scoring_adds_columns_and_matches_single_scoring(self, fitted_bundle):
        records = [
            make_listing(),
            make_listing(PhotoAmt=0, Description="", Age=48),
            make_listing(Type=2, State=41336, Fee=0),
        ]
        scored = score_batch(records_to_frame(records), model=fitted_bundle)
        for column in ("risk_probability", "risk_probability_calibrated", "priority_key",
                       "voucher_action"):
            assert column in scored.columns
        assert scored.attrs["model_source"] == "trained_artifact"
        assert set(scored["priority_key"]).issubset({"P1", "P2", "P3"})
        assert len(scored) == len(records)
        single = score_animal(records[0], model=fitted_bundle)
        assert scored.iloc[0]["risk_probability"] == pytest.approx(single["risk_probability"])

    def test_batch_scoring_works_with_the_heuristic_fallback(self, tmp_path):
        scored = score_batch(
            records_to_frame([make_listing(), make_listing(Type="Cat")]),
            model_path=tmp_path / "absent.joblib",
        )
        assert scored.attrs["model_source"] == "heuristic_fallback"
        assert scored["risk_probability"].between(0.0, 1.0).all()

    def test_score_batch_with_no_rows_returns_empty_frame(self, fitted_bundle):
        scored = score_batch(pd.DataFrame(), model=fitted_bundle)
        assert scored.empty

    def test_score_frame_scores_only_the_valid_rows(self, fitted_bundle):
        frame = records_to_frame(
            [
                make_listing(),
                make_listing(Type="Rabbit", Age=-5),
                make_listing(Type="Cat", Age=24),
            ]
        )
        outcome = score_frame(frame, model=fitted_bundle)
        assert outcome["n_rows"] == 3
        assert outcome["n_scored"] == 2
        assert outcome["model_source"] == "trained_artifact"
        assert list(outcome["invalid"]["row"]) == [1]
        assert "Type='Rabbit'" in outcome["invalid"]["errors"].iloc[0]
        assert len(outcome["scored"]) == 2
        assert outcome["scored"]["risk_probability"].between(0.0, 1.0).all()

    def test_score_frame_with_only_invalid_rows_returns_empty_scored(self, fitted_bundle):
        outcome = score_frame(records_to_frame([make_listing(Type="Rabbit")]), model=fitted_bundle)
        assert outcome["n_scored"] == 0
        assert outcome["scored"].empty
        assert len(outcome["invalid"]) == 1

    def test_score_frame_accepts_an_empty_frame(self, fitted_bundle):
        outcome = score_frame(pd.DataFrame(), model=fitted_bundle)
        assert outcome["n_rows"] == 0 and outcome["n_scored"] == 0
        assert outcome["invalid"].empty


# ======================================================  micro-rescuer rule  ==
class TestRescuerEligibility:
    CLEAN = {
        "phone_verified": True,
        "account_age_days": 120,
        "active_listings": 4,
        "subsidised_vouchers_this_month": 0,
        "accounts_on_same_device": 1,
        "completed_handovers": 3,
        "flagged_previous_abuse": False,
    }

    def test_clean_rescuer_is_approved(self):
        outcome = rescuer_subsidy_eligibility(self.CLEAN)
        assert outcome["verdict"] == "approve"
        assert outcome["thresholds_are_assumed"] is True
        assert outcome["assumed_guardrails"] == ASSUMED_GUARDRAILS
        assert all(check["passed"] for check in outcome["checks"])
        assert outcome["risk_flags"] == []

    def test_unverified_phone_is_a_hard_reject(self):
        outcome = rescuer_subsidy_eligibility({**self.CLEAN, "phone_verified": False})
        assert outcome["verdict"] == "reject"
        assert any("not verified" in flag for flag in outcome["risk_flags"])

    def test_abuse_flag_is_a_hard_reject(self):
        outcome = rescuer_subsidy_eligibility({**self.CLEAN, "flagged_previous_abuse": True})
        assert outcome["verdict"] == "reject"

    def test_too_many_vouchers_this_month_is_a_hard_reject(self):
        cap = ASSUMED_GUARDRAILS["max_subsidised_vouchers_per_month"]
        outcome = rescuer_subsidy_eligibility(
            {**self.CLEAN, "subsidised_vouchers_this_month": cap}
        )
        assert outcome["verdict"] == "reject"

    def test_young_account_goes_to_manual_review(self):
        outcome = rescuer_subsidy_eligibility({**self.CLEAN, "account_age_days": 5})
        assert outcome["verdict"] == "manual_review"
        assert any("Account age" in flag for flag in outcome["risk_flags"])

    def test_soft_failures_never_approve(self):
        for field, value in (
            ("account_age_days", ASSUMED_GUARDRAILS["min_account_age_days"] - 1),
            ("accounts_on_same_device", ASSUMED_GUARDRAILS["max_accounts_per_device"] + 1),
            ("completed_handovers", 0),
        ):
            outcome = rescuer_subsidy_eligibility({**self.CLEAN, field: value})
            assert outcome["verdict"] == "manual_review", field

    def test_missing_fields_never_crash_and_never_approve(self):
        outcome = rescuer_subsidy_eligibility({})
        assert outcome["verdict"] in {"reject", "manual_review"}
        assert len(outcome["checks"]) == 7

    def test_non_mapping_is_rejected(self):
        outcome = rescuer_subsidy_eligibility("nope")  # type: ignore[arg-type]
        assert outcome["verdict"] == "reject"
        assert outcome["checks"] == []


# =================================================  batch simulation  =======
class TestBatchSimulation:
    def test_module_is_labelled_as_a_simulation(self):
        assert "SIMULATION" in batch_sim.IS_SIMULATION_NOTICE
        assert "ASSUMED" in batch_sim.IS_SIMULATION_NOTICE
        assert len(batch_sim.ESCROW_STEPS) == 5
        # verified numbers kept apart from the simulated money
        assert batch_sim.VERIFIED_STALL_BASE_RATE == pytest.approx(0.28)
        # Top-10% precision of the SHIPPED cold_start model (see TRAIN_REPORT.md);
        # the legacy 0.676 / 2.41x figure was a warm_history (optimistic) reference.
        assert batch_sim.VERIFIED_TOP10_PRECISION == pytest.approx(0.659)
        assert batch_sim.VERIFIED_RANDOM_TOP10_PRECISION == pytest.approx(0.280)
        assert "65.9%" in batch_sim.IS_SIMULATION_NOTICE
        assert "67.6%" not in batch_sim.IS_SIMULATION_NOTICE

    @pytest.mark.skipif(
        not (REPO_ROOT / "artifacts" / "metrics.json").exists(),
        reason="real training artifacts absent (train with notebooks/train_model.py)",
    )
    def test_verified_precision_matches_the_shipped_artifact(self):
        """VERIFIED_TOP10_PRECISION must equal the shipped model's cold_start Top-10%."""
        metrics = json.loads(
            (REPO_ROOT / "artifacts" / "metrics.json").read_text(encoding="utf-8")
        )
        assert metrics["selected_protocol"] == "cold_start"
        shipped = metrics["variants"]["cold_start"][metrics["best_variant"]]["precision_top10"]
        assert batch_sim.VERIFIED_TOP10_PRECISION == pytest.approx(shipped, abs=1e-3)
        assert metrics["best_variant"] == "C_blend_90"

    def test_batch_is_deterministic_for_a_fixed_seed(self):
        first = batch_sim.simulate_group_buy_batch(20, seed=7)
        second = batch_sim.simulate_group_buy_batch(20, seed=7)
        assert first == second

    def test_money_identities_hold_and_subsidy_is_never_negative(self):
        batch = batch_sim.simulate_group_buy_batch(37, seed=11)
        assert batch["is_simulation"] is True
        assert batch["revenue_myr"] == pytest.approx(
            batch["collected_gross_myr"] - batch["refunds_myr"]
        )
        assert batch["gross_margin_myr"] == pytest.approx(
            batch["revenue_myr"] - batch["clinic_payout_myr"] - batch["payment_fees_myr"]
        )
        assert batch["subsidy_pool_myr"] >= 0.0
        assert batch["subsidy_pool_myr"] == pytest.approx(
            max(batch["gross_margin_myr"], 0.0) * batch["assumptions"]["subsidy_share_of_margin"]
        )
        assert batch["subsidised_vouchers_funded"] >= 0
        assert batch["vouchers_redeemed"] + batch["vouchers_expired"] == 37
        assert batch["escrow_states"]["pledged"] == 37
        assert batch["escrow_states"]["expired_refunded"] == batch["vouchers_expired"]
        assert batch["tutor_saving_vs_list_myr"] == pytest.approx(
            batch["assumptions"]["clinic_list_price_myr"] - batch["assumptions"]["tutor_price_myr"]
        )

    def test_healthy_assumptions_have_no_margin_warning(self):
        batch = batch_sim.simulate_group_buy_batch(20, seed=42)
        assert batch["gross_margin_myr"] > 0
        assert batch["margin_warning"] is None

    def test_tutor_price_below_clinic_cost_flags_the_loss(self):
        loss = batch_sim.SimulationAssumptions(tutor_price_myr=60.0)
        batch = batch_sim.simulate_group_buy_batch(20, assumptions=loss)
        assert batch["gross_margin_myr"] < 0
        assert batch["margin_warning"] is not None
        assert "SIMULATION WARNING" in batch["margin_warning"]
        assert batch["subsidy_pool_myr"] == 0.0
        assert batch["subsidised_vouchers_funded"] == 0

    def test_zero_tutors_is_an_empty_batch_not_a_crash(self):
        batch = batch_sim.simulate_group_buy_batch(0)
        assert batch["revenue_myr"] == 0
        assert batch["gross_margin_myr"] == 0
        assert batch["subsidy_pool_myr"] == 0
        assert batch["subsidised_vouchers_funded"] == 0
        assert batch["margin_warning"] is None

    def test_negative_tutor_count_raises(self):
        with pytest.raises(ValueError):
            batch_sim.simulate_group_buy_batch(-1)

    def test_zero_active_users_raises(self):
        with pytest.raises(ValueError):
            batch_sim.monthly_unit_economics(active_users=0)

    def test_1000_mau_reference_month_is_reproducible(self):
        month = batch_sim.monthly_unit_economics(1000)
        assert month["paying_tutors"] == 50
        assert month["batches_opened"] == 3  # ceil(50 / 20)
        # RM 350 list price * (1 - 0.4857) = RM 180.005, i.e. the published SPCA
        # Selangor low-cost vaccine + neutering price (~RM 180)
        assert month["clinic_unit_cost_rm"] == pytest.approx(180.005)
        assert month["revenue_rm"] == pytest.approx(9430.0)     # 41 redeemed * RM 230
        assert month["clinic_payout_rm"] == pytest.approx(7380.205)
        assert month["payment_fees_rm"] == pytest.approx(62.5)  # 50 * RM 1.25 FPX flat
        assert month["gross_margin_rm"] == pytest.approx(1987.295)
        assert month["subsidy_pool_rm"] == pytest.approx(993.6475)
        assert month["net_margin_rm"] == pytest.approx(993.6475)
        assert month["subsidised_vouchers_funded"] == 5
        assert month["subsidised_vaccines_equivalent"] == 19    # RM 993.65 // RM 50
        assert month["is_loss_making"] is False
        assert month["margin_warning"] is None
        # free-tier hosting + local CPU inference: the ONLY zero in the model
        assert month["infra_cost_rm"] == 0.0
        assert month["inference_usd_per_1000_users"] == 0.0
        assert month == batch_sim.monthly_unit_economics(1000)

    def test_loss_making_month_surfaces_is_loss_making_and_warning(self):
        loss = batch_sim.SimulationAssumptions(tutor_price_myr=60.0)
        month = batch_sim.monthly_unit_economics(1000, assumptions=loss)
        assert month["is_loss_making"] is True
        assert month["margin_warning"] is not None
        assert month["subsidy_pool_rm"] == 0.0

    def test_verified_offline_numbers_are_reported_unchanged(self):
        month = batch_sim.monthly_unit_economics(500)
        assert month["offline_top10_precision_verified"] == pytest.approx(0.659)
        assert month["offline_random_precision_verified"] == pytest.approx(0.28)
        assert month["offline_top10_lift_verified"] == pytest.approx(2.354, abs=1e-3)


class TestPublishedPriceCalibration:
    """Defaults must be the published Malaysian prices, not first-draft guesses."""

    def test_vet_prices_are_the_published_malaysian_ones(self):
        a = batch_sim.SimulationAssumptions()
        assert a.clinic_list_price_myr == pytest.approx(350.0)
        assert a.tutor_price_myr == pytest.approx(230.0)
        # tutor saves RM 120 = 34% on the private-clinic list price
        assert a.clinic_list_price_myr - a.tutor_price_myr == pytest.approx(120.0)
        assert 120.0 / a.clinic_list_price_myr == pytest.approx(0.3429, abs=1e-3)
        # off-peak discount lands the clinic cost at the published ~RM 180
        assert a.clinic_batch_discount == pytest.approx(0.4857)
        assert a.clinic_unit_cost_myr == pytest.approx(180.005)
        assert a.vaccine_unit_cost_myr == pytest.approx(50.0)

    def test_the_unmeasured_inputs_are_still_labelled_assumed_in_the_source(self):
        source = (REPO_ROOT / "core" / "batch_sim.py").read_text(encoding="utf-8")
        for line in source.splitlines():
            if any(
                field in line
                for field in (
                    "tutor_buyer_rate:",
                    "subsidy_share_of_margin:",
                    "batch_size_target:",
                    "batch_close_rate:",
                    "no_show_rate:",
                    "fx_myr_per_usd:",
                )
            ):
                assert "ASSUMED" in line, line

    def test_shelter_upkeep_is_a_cost_reference_never_revenue(self):
        a = batch_sim.SimulationAssumptions()
        assert a.shelter_cat_monthly_myr == pytest.approx(250.0)
        assert a.shelter_dog_monthly_myr == pytest.approx(415.0)
        # changing the shelter reference must not move a single ringgit of the model
        costlier = batch_sim.SimulationAssumptions(
            shelter_cat_monthly_myr=999.0, shelter_dog_monthly_myr=9_999.0
        )
        base = batch_sim.monthly_unit_economics(1000)
        other = batch_sim.monthly_unit_economics(1000, assumptions=costlier)
        for key in ("revenue_rm", "gross_margin_rm", "subsidy_pool_rm", "net_margin_rm"):
            assert other[key] == pytest.approx(base[key])
        assert "NEVER counted as revenue" in (REPO_ROOT / "core" / "batch_sim.py").read_text(
            encoding="utf-8"
        )

    def test_fpx_flat_fee_is_the_default_and_duitnow_qr_is_the_alternative(self):
        batch = batch_sim.simulate_group_buy_batch(50)
        assert batch["payment_fee_mode"] == "fpx_flat"
        # 50 paid vouchers * RM 1.25 flat (Billplz Basic published price)
        assert batch["payment_fees_myr"] == pytest.approx(62.5)
        qr = batch_sim.SimulationAssumptions(payment_fee_mode="duitnow_qr")
        qr_batch = batch_sim.simulate_group_buy_batch(50, assumptions=qr)
        # 1.2% of RM 11,500 gross (HitPay published price)
        assert qr_batch["payment_fees_myr"] == pytest.approx(138.0)
        assert qr_batch["gross_margin_myr"] < batch["gross_margin_myr"]

    def test_unknown_payment_fee_mode_raises(self):
        with pytest.raises(ValueError, match="payment_fee_mode"):
            batch_sim.SimulationAssumptions(payment_fee_mode="cash")

    def test_fee_scenarios_compare_all_published_gateways(self):
        scenarios = batch_sim.payment_fee_scenarios(50)
        assert scenarios["mode_in_use"] == "fpx_flat"
        assert scenarios["fpx_flat_myr"] == pytest.approx(62.5)
        assert scenarios["duitnow_qr_myr"] == pytest.approx(138.0)
        assert scenarios["tng_ewallet_mdr_myr"] == pytest.approx(57.5)  # 0.5% of RM 11,500
        assert scenarios["cheaper_mode"] == "fpx_flat"
        # RM 1.25 / 1.2% = RM 104.17: below that ticket, percentage pricing wins
        assert scenarios["fpx_cheaper_above_rm"] == pytest.approx(104.1667, abs=1e-3)
        small = batch_sim.payment_fee_scenarios(1, batch_sim.SimulationAssumptions(tutor_price_myr=50.0))
        assert small["cheaper_mode"] == "duitnow_qr"  # RM 0.60 < RM 1.25

    def test_payment_fee_notice_names_every_published_rate(self):
        notice = batch_sim.PAYMENT_FEE_NOTICE
        assert "FPX" in notice and "1.25" in notice
        assert "DuitNow QR" in notice and "1.2%" in notice
        assert "104.17" in notice
        assert "Touch 'n Go" in notice and "0.5%" in notice
        assert "2027-01-01" in notice and "4,000" in notice
        assert "no gateway, QR or wallet is integrated" in notice

    def test_vaccine_equivalent_tracks_the_published_vaccination_price(self):
        batch = batch_sim.simulate_group_buy_batch(50)
        assert batch["vaccine_unit_cost_myr"] == pytest.approx(50.0)
        assert batch["subsidised_vaccines_equivalent"] == int(
            batch["subsidy_pool_myr"] // 50.0
        )
        # a full voucher costs ~RM 180 = ~3.6 SPCA vaccinations, so more vaccines fit
        assert batch["subsidised_vaccines_equivalent"] >= batch["subsidised_vouchers_funded"]


class TestVoucherAllocation:
    CANDIDATES = [
        make_listing(Description="Friendly puppy", PhotoAmt=4),
        make_listing(Vaccinated=3, Dewormed=3, Sterilized=3, Health=3, Description="",
                     PhotoAmt=0, Age=60, State=41336),
        make_listing(Age=24, Description="Calm adult cat", PhotoAmt=2, State=41401),
        make_listing(Age=0, Description="Newborn kittens", PhotoAmt=5),
        make_listing(Health=3, Description="Needs urgent care", PhotoAmt=1, Fee=1000),
        make_listing(Description="", PhotoAmt=0, Age=48, State=41336),
    ]

    def test_budget_selects_the_highest_risk_candidates_first(self, tmp_path):
        missing = str(tmp_path / "absent.joblib")
        result = batch_sim.allocate_vouchers(self.CANDIDATES, 3, model_path=missing)
        assert result["is_simulation"] is True
        assert result["n_candidates"] == 6
        assert result["n_allocated"] == 3
        assert result["model_source"] == "heuristic_fallback"
        assert "65.9%" in result["notice"]
        assert "cold_start" in result["notice"]
        assert "67.6%" not in result["notice"]

        allocated = result["allocated"]
        assert list(allocated["voucher_grant"].unique()) == ["simulated subsidy slot"]
        probabilities = allocated["risk_probability_calibrated"].tolist()
        assert probabilities == sorted(probabilities, reverse=True)
        assert sum(result["priority_mix"].values()) == 3

        expected_top = sorted(
            (score_animal(record, model_path=missing)["risk_probability_calibrated"]
             for record in self.CANDIDATES),
            reverse=True,
        )[:3]
        assert probabilities == pytest.approx(expected_top)

    def test_budget_larger_than_the_pool_or_zero(self, tmp_path):
        missing = str(tmp_path / "absent.joblib")
        generous = batch_sim.allocate_vouchers(self.CANDIDATES, 50, model_path=missing)
        assert generous["n_allocated"] == 6
        assert generous["budget_vouchers"] == 50

        none = batch_sim.allocate_vouchers(self.CANDIDATES, 0, model_path=missing)
        assert none["n_allocated"] == 0
        assert none["priority_mix"] == {}

    def test_trained_model_ranks_candidates(self, fitted_bundle):
        result = batch_sim.allocate_vouchers(self.CANDIDATES, 2, model=fitted_bundle)
        assert result["model_source"] == "trained_artifact"
        assert result["n_allocated"] == 2


# ================================================================  model  =====
class TestModel:
    @staticmethod
    def _fit(tiny_frame, **kwargs):
        y = target_from(tiny_frame).to_numpy()
        model = PetFinderRiskModel(
            n_estimators=12,
            num_leaves=5,
            min_child_samples=2,
            n_jobs=1,
            random_state=3,
            **kwargs,
        ).fit(tiny_frame, y)
        return model, y

    def test_predict_proba_contract_and_determinism(self, tiny_frame):
        model, _ = self._fit(tiny_frame)
        first = model.predict_proba(tiny_frame)
        second = model.predict_proba(tiny_frame)
        assert first.shape == (len(tiny_frame), 2)
        assert np.allclose(first.sum(axis=1), 1.0)
        assert first.min() >= 0.0 and first.max() <= 1.0
        assert np.allclose(first, second)
        preds = model.predict(tiny_frame)
        assert set(np.unique(preds)).issubset({0, 1})
        assert np.array_equal(preds, (first[:, 1] >= 0.5).astype(int))

    def test_feature_names_match_the_fitted_matrix(self, tiny_frame):
        model, _ = self._fit(tiny_frame)
        names = model.feature_names()
        assert len(names) == model.n_features_in_
        assert names[: len(FEATURE_COLUMNS)] == list(FEATURE_COLUMNS)
        importances = model.feature_importances()
        assert len(importances) == model.n_features_in_
        assert set(importances.index).issubset(set(names))
        assert (importances >= 0).all()

    def test_rescuer_table_is_built_from_fit_rows_only(self, tiny_frame, fitted_bundle):
        model = fitted_bundle["model"]
        assert float(model.rescuer_counts_.sum()) == float(len(tiny_frame))
        assert set(model.rescuer_counts_.index) == set(tiny_frame["RescuerID"])

    def test_unseen_rescuer_still_scores(self, tiny_frame):
        model, _ = self._fit(tiny_frame)
        unseen = pd.DataFrame([make_listing(RescuerID="BRAND-NEW-RESCUER")])
        proba = model.predict_proba(unseen)
        assert proba.shape == (1, 2)
        assert np.isfinite(proba).all()
        assert 0.0 <= proba[0, 1] <= 1.0

    def test_ablations_drop_the_right_components(self, tiny_frame):
        no_text, _ = self._fit(tiny_frame, use_text=False, use_rescuer_history=False)
        assert no_text.vectorizer_ is None
        assert no_text.text_clf_ is None
        assert no_text.rescuer_counts_ is None
        assert no_text.text_weight_ == 0.0
        # the tabular head is unchanged: 46 numeric + 3 native categorical = 49
        assert no_text.feature_names() == list(FEATURE_COLUMNS) + list(CATEGORICAL_COLUMNS)
        assert no_text.n_features_in_ == 49
        # without a rescuer table every listing is a cold-start micro-rescuer
        feats = build_features(tiny_frame, no_text.rescuer_counts_)
        assert bool((feats["rescuer_total_posts"] == 1.0).all())

    def test_all_empty_descriptions_skip_the_text_block(self, tiny_frame):
        blank = tiny_frame.assign(Description="", Name="")
        model, _ = self._fit(blank)
        assert model.vectorizer_ is None
        assert model.feature_names() == list(FEATURE_COLUMNS) + list(CATEGORICAL_COLUMNS)
        parts = model.predict_parts(blank)
        assert parts["text"] is None
        assert float(parts["text_weight"]) == 0.0
        assert np.allclose(parts["blend"], parts["lightgbm"])
        assert model.predict_proba(blank).shape == (len(blank), 2)

    def test_predict_parts_is_the_weighted_blend(self, tiny_frame):
        model, _ = self._fit(tiny_frame, text_weight=0.10)
        assert float(model.text_weight_) == pytest.approx(0.10)
        parts = model.predict_parts(tiny_frame)
        weight = float(parts["text_weight"])
        expected = (1.0 - weight) * parts["lightgbm"] + weight * parts["text"]
        assert np.allclose(parts["blend"], expected, atol=1e-12)
        assert np.allclose(model.predict_proba(tiny_frame)[:, 1], parts["blend"], atol=1e-12)
        assert model.text_terms().empty is False

    def test_feature_values_align_with_the_fitted_matrix(self, tiny_frame):
        model, _ = self._fit(tiny_frame)
        sample = tiny_frame.head(3)
        values = model.feature_values(sample)
        assert list(values.columns) == model.feature_names()
        assert values.shape == (3, model.n_features_in_)
        # categories are their raw Kaggle codes; desc_words is NaN when empty
        frame = model.listing_frame(sample)
        expected = pd.DataFrame(
            {c: frame[c].astype("float64").to_numpy() for c in frame.columns}
        )
        assert np.allclose(values.to_numpy(), expected.to_numpy(), equal_nan=True)

    def test_contributions_sum_to_the_lightgbm_margin(self, tiny_frame):
        model, _ = self._fit(tiny_frame, text_weight=0.10)
        sample = tiny_frame.head(4)
        contrib = model.contributions(sample)
        assert len(contrib) == 4
        assert list(contrib.columns) == model.feature_names() + ["__bias__"]
        assert np.isfinite(contrib.to_numpy()).all()
        margin = contrib.drop(columns="__bias__").sum(axis=1) + contrib["__bias__"]
        # SHAP values explain the LightGBM head, not the 0.90/0.10 text blend
        head = np.clip(model.predict_parts(sample)["lightgbm"], 1e-9, 1.0 - 1e-9)
        assert np.allclose(margin.to_numpy(), np.log(head / (1.0 - head)), atol=1e-6)


class TestPlattCalibrator:
    """The calibrator the shipped artifact carries (sigmoid(a * logit(p) + b))."""

    def test_is_monotone_and_bounded(self):
        rng = np.random.default_rng(0)
        raw = rng.random(400)
        y = (raw + rng.normal(0, 0.25, 400) > 0.6).astype(int)
        calibrator = PlattCalibrator().fit(raw, y)
        grid = np.linspace(0.001, 0.999, 50)
        calibrated = calibrator.transform(grid)
        assert np.all(np.diff(calibrated) > 0)  # strictly monotone: ranking preserved
        assert calibrated.min() >= 0.0 and calibrated.max() <= 1.0
        assert np.all(np.diff(calibrator.transform(np.sort(raw))) >= 0)

    def test_learns_the_intercept_on_a_constant_score(self):
        calibrator = PlattCalibrator().fit(np.full(200, 0.3), [1] * 60 + [0] * 140)
        calibrated = float(calibrator.transform([0.3])[0])
        assert calibrated == pytest.approx(0.30, abs=0.02)

    def test_out_of_range_inputs_are_clipped(self):
        calibrator = PlattCalibrator().fit([0.1, 0.4, 0.9], [0, 0, 1])
        clipped = calibrator.transform([-3.0, 0.5, 7.0])
        assert clipped.min() >= 0.0 and clipped.max() <= 1.0
        assert np.isfinite(clipped).all()

    def test_ranking_of_the_raw_scores_is_kept(self):
        rng = np.random.default_rng(1)
        raw = rng.random(300)
        y = (raw + rng.normal(0, 0.2, 300) > 0.55).astype(int)
        calibrator = PlattCalibrator().fit(raw, y)
        calibrated = calibrator.transform(raw)
        assert np.array_equal(np.argsort(raw, kind="mergesort"),
                              np.argsort(calibrated, kind="mergesort"))
        assert calibrator.a_ > 0.0


class TestIsotonicCalibrator:
    def test_is_monotone_and_bounded(self):
        rng = np.random.default_rng(0)
        raw = rng.random(400)
        y = (raw + rng.normal(0, 0.25, 400) > 0.6).astype(int)
        calibrator = IsotonicCalibrator().fit(raw, y)
        calibrated = calibrator.transform(np.linspace(0.0, 1.0, 50))
        assert np.all(np.diff(calibrated) >= -1e-12)
        assert calibrated.min() >= 0.0 and calibrated.max() <= 1.0

    def test_out_of_range_inputs_are_clipped(self):
        calibrator = IsotonicCalibrator().fit([0.1, 0.4, 0.9], [0, 0, 1])
        clipped = calibrator.transform([-3.0, 0.5, 7.0])
        assert clipped.min() >= 0.0 and clipped.max() <= 1.0
        assert np.isfinite(clipped).all()


# ==================================================  training script  ========
class TestTrainingScriptSmoke:
    """End-to-end run of ``notebooks/train_model.py --smoke`` on synthetic data."""

    def test_smoke_run_writes_a_loadable_bundle_and_metrics(self, tmp_path: Path):
        out = tmp_path / "smoke_model.joblib"
        metrics_out = tmp_path / "smoke_metrics.json"
        completed = subprocess.run(
            [
                sys.executable,
                str(Path("notebooks") / "train_model.py"),
                "--smoke",
                "--folds",
                "2",
                "--out",
                str(out),
                "--metrics-out",
                str(metrics_out),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=900,
        )
        assert completed.returncode == 0, (completed.stdout + completed.stderr)[-3000:]
        assert "SMOKE MODE" in completed.stdout
        assert out.exists() and metrics_out.exists()

        payload = json.loads(metrics_out.read_text(encoding="utf-8"))
        assert payload["smoke"] is True
        assert payload["data"]["is_synthetic_smoke"] is True
        assert payload["selected_protocol"] == "cold_start"
        assert set(payload["protocols"]) == {"cold_start", "warm_history"}
        assert set(payload["variants"]) == {"cold_start", "warm_history"}
        # cold_start (GroupKFold by RescuerID) cannot use rescuer_total_posts: no
        # rescuer-history variant is trained there; warm_history keeps all five.
        assert set(payload["variants"]["cold_start"]) == {
            "logreg_numeric",
            "text_only",
            "B_listing_features",
            "C_blend_90",
        }
        assert set(payload["variants"]["warm_history"]) == {
            "logreg_numeric",
            "text_only",
            "B_listing_features",
            "C_blend_90",
            "D_rescuer_history",
        }
        for variants in payload["variants"].values():
            for metrics in variants.values():
                assert 0.0 <= metrics["auc"] <= 1.0
                assert 0.0 <= metrics["brier"] <= 1.0
                for key in ("precision_top05", "precision_top10", "precision_top20",
                            "lift_top05", "lift_top10", "lift_top20", "pr_auc"):
                    assert key in metrics
        assert "brief_reference" in payload
        # only the two listing-matrix variants may be exported (never D_rescuer_history)
        assert payload["best_variant"] in {"B_listing_features", "C_blend_90"}

        calibration = payload["calibration"]
        assert calibration["protocol"] == "cold_start"
        assert calibration["method"] == "platt"
        assert set(calibration["params"]) == {"a", "b"}
        assert 0.0 <= calibration["brier_after"] <= 1.0
        assert "precision_top10" in calibration["calibrated_metrics"]
        assert set(payload["reliability"]) == {"uncalibrated", "calibrated"}
        assert set(payload["error_analysis"]) == {"cold_start", "warm_history"}
        for protocol in ("cold_start", "warm_history"):
            groups = payload["error_analysis"][protocol]
            assert {"by_species", "by_region", "by_age_band", "by_sterilized",
                    "by_rescuer_history"}.issubset(set(groups))
            assert groups["by_sterilized"]["1 - Yes"]["n"] > 0
            assert groups["by_age_band"]["0-2 months"]["n"] > 0

        # three real rows with their native LightGBM pred_contrib factors
        examples = payload["examples"]
        assert len(examples) == 3
        for example in examples:
            assert example["model_source"] == "trained_artifact"
            assert example["factor_source"] == "lightgbm_pred_contrib"
            factors = example["top_factors"]
            assert factors["method"].startswith("lightgbm_pred_contrib")
            assert factors["positive"] or factors["negative"]
            assert example["top_reasons"]
            assert example["listing"]["PetID"] == example["pet_id"]
            # the factor margin explains the LightGBM head of the 0.90/0.10 blend
            margin = factors["predicted_margin"]
            assert 1.0 / (1.0 + np.exp(-margin)) == pytest.approx(
                example["lightgbm_probability"], abs=1e-6
            )
            weight = example["text_weight"]
            text_head = example["text_probability"]
            if text_head is None:
                assert weight == 0.0
                assert example["risk_probability"] == pytest.approx(
                    example["lightgbm_probability"], abs=1e-9
                )
            else:
                assert example["risk_probability"] == pytest.approx(
                    (1.0 - weight) * example["lightgbm_probability"] + weight * text_head,
                    abs=1e-9,
                )
        calibrated = [e["risk_probability_calibrated"] for e in examples]
        assert calibrated[0] >= calibrated[1] >= calibrated[2]

        bundle = load_model(out)
        assert bundle is not None
        for key in ("model", "calibrator", "best_variant", "trained_at", "artifact_path"):
            assert bundle.get(key) is not None
        result = score_animal(make_listing(), model=bundle)
        assert result["ok"] is True
        assert result["model_source"] == "trained_artifact"
        assert result["factor_source"] == "lightgbm_pred_contrib"
        assert 0.0 <= result["risk_probability_calibrated"] <= 1.0
