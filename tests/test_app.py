"""Headless UI tests for ``app.py`` driven by ``streamlit.testing.v1.AppTest``.

The app is thin: it renders ``core.batch_sim`` (SIMULATED money) and
``core.scoring`` (the trained model or its labelled heuristic fallback).  These
tests only assert that contract in the rendered output - the numbers themselves
are covered by ``tests/test_core.py``.

``PETRISK_MODEL_PATH`` points the app at a chosen artifact per test so the run is
deterministic (a missing path exercises the heuristic fallback, the
``fitted_bundle`` fixture exercises the trained-artifact branch).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("streamlit.testing.v1")
pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "app.py"


def _start(monkeypatch: pytest.MonkeyPatch, model_path: Path) -> AppTest:
    monkeypatch.setenv("PETRISK_MODEL_PATH", str(model_path))
    at = AppTest.from_file(str(APP_PATH), default_timeout=90)
    at.run()
    return at


def _widget(elements: Any, label: str) -> Any:
    for element in elements:
        if getattr(element, "label", None) == label:
            return element
    raise AssertionError(f"widget with label {label!r} was not rendered")


def _text(elements: Any) -> str:
    """All rendered text of the given element lists, joined."""
    return "\n".join(str(getattr(e, "value", "")) for e in elements)


def _all_text(at: AppTest) -> str:
    return "\n".join(
        [
            _text(at.caption),
            _text(at.markdown),
            _text(at.info),
            _text(at.warning),
            _text(at.error),
            _text(at.success),
            _text(at.subheader),
        ]
    )


@pytest.fixture()
def missing_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AppTest:
    """App pointed at a non-existent artifact -> labelled heuristic fallback."""
    return _start(monkeypatch, tmp_path / "no_such_model.joblib")


@pytest.fixture()
def trained_app(monkeypatch: pytest.MonkeyPatch, fitted_bundle: dict[str, Any]) -> AppTest:
    """App pointed at the fitted synthetic bundle -> trained-artifact branch."""
    return _start(monkeypatch, Path(fitted_bundle["artifact_path"]))


@pytest.fixture()
def missing_model_with_a_default_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fitted_bundle: dict[str, Any]
) -> AppTest:
    """Missing ``PETRISK_MODEL_PATH`` while a usable artifact sits at the default path.

    Regression guard: ``core.scoring`` loads ``DEFAULT_MODEL_PATH`` when it receives
    neither a bundle nor a path, so the app must pin scoring to the path it resolved
    itself - otherwise the screen would announce the HEURISTIC fallback while the
    numbers silently came from the default ``artifacts/model.joblib``.
    """
    import core.scoring as scoring

    monkeypatch.setattr(scoring, "DEFAULT_MODEL_PATH", Path(fitted_bundle["artifact_path"]))
    return _start(monkeypatch, tmp_path / "no_such_model.joblib")


class TestAppShell:
    def test_renders_two_tabs_without_exception(self, missing_model: AppTest):
        assert not missing_model.exception
        assert [tab.label for tab in missing_model.tabs] == [
            "Group-Buy Batch (Demo)",
            "Live Rescue Risk Scorer",
        ]

    def test_missing_artifact_is_announced_as_heuristic_fallback(self, missing_model: AppTest):
        warnings = _text(missing_model.warning)
        assert "HEURISTIC" in warnings
        assert "NOT a model result" in warnings

    def test_sidebar_separates_verified_from_assumed(self, missing_model: AppTest):
        captions = _text(missing_model.caption)
        assert "VERIFIED on the Kaggle train.csv" in captions
        # shipped cold_start model, not the legacy warm_history 67.6% reference
        assert "28.0%" in captions and "57.2%" in captions
        assert "67.6%" not in captions
        assert "cold_start" in captions
        assert "ASSUMED" in captions


class TestBatchTab:
    def test_batch_tab_is_labelled_as_a_simulation(self, missing_model: AppTest):
        text = _all_text(missing_model)
        assert "SIMULATED CHECKOUT / ESCROW" in text
        assert "SIMULATION: no real payment, clinic, escrow or user was involved." in text

    def test_default_month_matches_the_reference_figures(self, missing_model: AppTest):
        metrics = {m.label: m.value for m in missing_model.metric}
        assert metrics["Simulated revenue (RM)"] == "3,690.00"
        assert metrics["Clinic payout (RM)"] == "3,198.00"
        assert metrics["Gross margin (RM)"] == "469.50"
        assert metrics["Subsidy pool (RM)"] == "234.75"
        assert metrics["Subsidised vouchers funded"] == "3"

    def test_tutor_price_below_clinic_cost_warns_on_screen(self, missing_model: AppTest):
        _widget(missing_model.number_input, "Tutor price per voucher (RM)").set_value(60.0).run()
        assert not missing_model.exception
        assert "loses money" in _text(missing_model.error)

    def test_allocation_announces_the_model_source_it_used(self, missing_model: AppTest):
        assert "model source: `heuristic_fallback`" in _text(missing_model.caption)

    def test_guardrails_are_shown_as_assumed_thresholds(self, missing_model: AppTest):
        text = _all_text(missing_model)
        assert "thresholds are ASSUMED" in text
        assert "min_account_age_days" in text
        assert "Verdict: approve" in text

    def test_unverified_rescuer_gets_a_non_approve_verdict(self, missing_model: AppTest):
        _widget(missing_model.number_input, "Active listings").set_value(500).run()
        assert not missing_model.exception
        assert "Verdict: reject" in _text(missing_model.error)


class TestScorerTab:
    def test_form_submission_scores_a_listing(self, missing_model: AppTest):
        missing_model.button[0].click().run()
        assert not missing_model.exception
        metrics = {m.label: m.value for m in missing_model.metric}
        assert "Stall risk (>100 days)" in metrics
        assert metrics["Priority"] in {"P1 - Priority 1", "P2 - Priority 2", "P3 - Standard"}
        # no artifact -> the number must be labelled as the heuristic fallback
        captions = _text(missing_model.caption)
        assert "HEURISTIC fallback" in captions
        assert "NOT a model result" in captions
        assert "**Subsidy action:**" in _text(missing_model.markdown)

    def test_blank_rescuer_is_flagged_as_cold_start(self, missing_model: AppTest):
        missing_model.button[0].click().run()
        assert "cold-start rescuer" in _text(missing_model.warning)

    def test_age_outlier_is_clipped_and_explained(self, missing_model: AppTest):
        # form values only reach the script on submit: set, then click, then run once
        _widget(missing_model.number_input, "Age (months; 0 = newborn)").set_value(400)
        missing_model.button[0].click().run()
        assert not missing_model.exception
        assert "clipped to 255" in _text(missing_model.warning)

    def test_invalid_json_is_reported_without_breaking_the_page(self, missing_model: AppTest):
        missing_model.text_area(key="raw_json").set_value("{not json").run()
        assert not missing_model.exception
        assert "Invalid JSON" in _text(missing_model.error)
        assert "Stall risk (>100 days)" not in {m.label for m in missing_model.metric}

    def test_rejected_record_is_never_scored(self, missing_model: AppTest):
        payload = json.dumps({"Type": "Rabbit", "Age": -5})
        missing_model.text_area(key="raw_json").set_value(payload).run()
        assert not missing_model.exception
        assert "rejected by `validate_record()`" in _text(missing_model.error)
        assert "Stall risk (>100 days)" not in {m.label for m in missing_model.metric}

    def test_raw_json_record_is_scored_when_valid(self, missing_model: AppTest):
        payload = json.dumps({"Type": "Cat", "Age": 60, "Fee": 3000, "PhotoAmt": 0,
                              "Sterilized": 3, "Health": 3, "Description": ""})
        missing_model.text_area(key="raw_json").set_value(payload).run()
        assert not missing_model.exception
        assert "Stall risk (>100 days)" in {m.label for m in missing_model.metric}
        warnings = _text(missing_model.warning)
        assert "fee_myr is clipped to 1,000" in warnings
        assert "Description is empty" in warnings


class TestCsvBatch:
    CSV = (
        "PetID,Type,Age,Fee,Description\n"
        "P1,Dog,6,100,Friendly puppy.\n"
        "P2,Rabbit,-5,0,Bad row.\n"
        "P3,Cat,24,50,\n"
    )

    def test_pasted_csv_scores_only_the_valid_rows(self, missing_model: AppTest):
        missing_model.text_area(key="csv_text").set_value(self.CSV).run()
        assert not missing_model.exception
        assert "1 row(s) failed validation and were not scored." in _text(missing_model.warning)
        captions = _text(missing_model.caption)
        assert "scored 2 of 3 row(s)" in captions
        assert "model source: `heuristic_fallback`" in captions

    def test_pasted_csv_with_no_rows_says_so(self, missing_model: AppTest):
        missing_model.text_area(key="csv_text").set_value("PetID,Type,Age\n").run()
        assert not missing_model.exception
        assert "The CSV has no rows." in _text(missing_model.info)

    def test_pasted_csv_with_no_valid_rows_is_not_scored(self, missing_model: AppTest):
        missing_model.text_area(key="csv_text").set_value("PetID,Type,Age\nP1,Dog,-1\n").run()
        assert not missing_model.exception
        assert "No valid rows to score." in _text(missing_model.info)


class TestTrainedArtifactBranch:
    def test_trained_artifact_replaces_the_heuristic(self, trained_app: AppTest):
        trained_app.button[0].click().run()
        assert not trained_app.exception
        assert "Stall risk (>100 days)" in {m.label for m in trained_app.metric}
        captions = _text(trained_app.caption)
        assert "from the trained LightGBM artifact" in captions
        assert "HEURISTIC fallback" not in captions
        assert "Trained artifact: `model.joblib`" in _text(trained_app.success)

    def test_batch_allocation_uses_the_trained_artifact(self, trained_app: AppTest):
        assert "model source: `trained_artifact`" in _text(trained_app.caption)


class TestMissingArtifactIsNotSilentlyReplaced:
    """A missing ``PETRISK_MODEL_PATH`` must never be answered from the default artifact."""

    def test_sidebar_and_allocation_report_the_heuristic(
        self, missing_model_with_a_default_artifact: AppTest
    ):
        at = missing_model_with_a_default_artifact
        assert "HEURISTIC" in _text(at.warning)
        assert "model source: `heuristic_fallback`" in _text(at.caption)

    def test_single_listing_reports_the_heuristic(
        self, missing_model_with_a_default_artifact: AppTest
    ):
        at = missing_model_with_a_default_artifact
        at.button[0].click().run()
        captions = _text(at.caption)
        assert "HEURISTIC fallback" in captions
        assert "from the trained LightGBM artifact" not in captions

    def test_csv_batch_reports_the_heuristic(
        self, missing_model_with_a_default_artifact: AppTest
    ):
        at = missing_model_with_a_default_artifact
        at.text_area(key="csv_text").set_value("PetID,Type,Age\nP1,Dog,6\n").run()
        assert "model source: `heuristic_fallback`" in _text(at.caption)
