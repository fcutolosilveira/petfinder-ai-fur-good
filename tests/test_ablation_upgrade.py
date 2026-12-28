"""Tests for ``scripts/ablation_upgrade.py``.

The ablation study itself needs the (non-redistributed) Kaggle ``train.csv``, so
these tests only cover the pieces that must be correct for the numbers to mean
anything: the metric helpers, the mixed-breed code check, the listing-level
features, the shared split's cold-start guarantee, the in-fold text model, the
calibrators and the "never write into artifacts/" guard.  Everything runs on the
synthetic ``tiny_frame`` fixture -- it proves the code paths, not model quality.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ablation_upgrade.py"


@pytest.fixture(scope="module")
def ablation():
    spec = importlib.util.spec_from_file_location("ablation_upgrade_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("ablation_upgrade_under_test", module)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def test_expected_calibration_error_matches_hand_computation(ablation):
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.9, 0.8, 0.2])
    # one row per bin: |0-0.1|, |0-0.2|, |1-0.8|, |1-0.9| -> mean 0.15
    assert ablation.expected_calibration_error(y, p) == pytest.approx(0.15)


def test_expected_calibration_error_is_zero_for_a_perfect_forecast(ablation):
    y = np.array([0, 0, 1, 1])
    assert ablation.expected_calibration_error(y, y.astype(float)) == pytest.approx(0.0)


def test_top_k_precision_picks_the_highest_scores(ablation):
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7, 0.4, 0.5, 0.6, 0.05])
    # top 30% = 3 rows -> 0.9, 0.8, 0.7 -> all stalled
    assert ablation.top_k_precision(y, p, fraction=0.3) == pytest.approx(1.0)
    assert ablation.top_k_precision(y, p, fraction=1.0) == pytest.approx(y.mean())


def test_evaluate_returns_every_requested_metric(ablation):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    p = np.clip(0.3 * y + rng.random(200) * 0.4, 0.01, 0.99)
    metrics = ablation.evaluate(y, p)
    assert set(metrics) >= {"auc", "pr_auc", "logloss", "brier", "ece",
                            "precision_top10", "lift_top10", "positive_rate"}
    assert 0.0 <= metrics["auc"] <= 1.0
    assert metrics["brier"] >= 0.0 and metrics["ece"] >= 0.0
    assert metrics["lift_top10"] == pytest.approx(metrics["precision_top10"] / metrics["positive_rate"])


# --------------------------------------------------------------------------- #
# BreedID 307 naming
# --------------------------------------------------------------------------- #
def test_mixed_breed_name_is_used_only_when_the_label_file_confirms_it(ablation, tmp_path):
    verified = tmp_path / "breed_labels.csv"
    pd.DataFrame({"BreedID": [306, 307], "BreedName": ["Domestic Short Hair", "Mixed Breed"],
                  "Type": [2, 1]}).to_csv(verified, index=False)
    column, note = ablation.resolve_mixed_breed_column(verified)
    assert column == "mixed_breed"
    assert "verified" in note

    mismatched = tmp_path / "other_labels.csv"
    pd.DataFrame({"BreedID": [307], "BreedName": ["Tabby"], "Type": [2]}).to_csv(mismatched, index=False)
    column, note = ablation.resolve_mixed_breed_column(mismatched)
    assert column == "breed1_is_307"
    assert "Tabby" in note

    missing = tmp_path / "absent.csv"
    column, note = ablation.resolve_mixed_breed_column(missing)
    assert column == "breed1_is_307"
    assert "not found" in note


# --------------------------------------------------------------------------- #
# listing-level features
# --------------------------------------------------------------------------- #
def test_listing_features_are_row_local_and_exact(ablation, listing):
    frame = pd.DataFrame([
        listing(PhotoAmt=6, Quantity=3, Description="HELLO world!", Name="Milo", Breed1=307),
        listing(PhotoAmt=0, Quantity=1, Description="", Name="", Breed1=129),
    ])
    matrix = ablation.build_listing_matrix(frame, "mixed_breed")

    assert matrix.loc[0, "photo_per_pet"] == pytest.approx(2.0)
    assert matrix.loc[1, "photo_per_pet"] == pytest.approx(0.0)
    assert matrix.loc[0, "desc_upper_ratio"] == pytest.approx(0.5)
    assert matrix.loc[1, "desc_upper_ratio"] == pytest.approx(0.0)
    assert matrix.loc[0, "desc_exclam_count"] == 1.0
    assert matrix.loc[1, "desc_exclam_count"] == 0.0
    assert matrix.loc[0, "has_name"] == 1.0 and matrix.loc[1, "has_name"] == 0.0
    assert matrix.loc[0, "has_desc"] == 1.0 and matrix.loc[1, "has_desc"] == 0.0
    assert matrix.loc[0, "mixed_breed"] == 1.0 and matrix.loc[1, "mixed_breed"] == 0.0
    assert matrix.loc[0, "photo_is_zero"] == 0.0 and matrix.loc[1, "photo_is_zero"] == 1.0
    for column in ablation.CATEGORICAL_COLUMNS:
        assert str(matrix[column].dtype) == "category"
    assert len(matrix) == 2


def test_rescuer_listings_is_mapped_by_rescuer_id(ablation, listing):
    frame = pd.DataFrame([listing(RescuerID="R1"), listing(RescuerID="R2"), listing(RescuerID="R1")])
    counts = pd.Series({"R1": 25.0})  # R2 is absent -> cold-start value 1
    matrix = ablation.build_listing_matrix(frame, "mixed_breed", rescuer_listings=counts)
    assert matrix["rescuer_listings"].tolist() == [25.0, 1.0, 25.0]
    # rescuer_total_posts stays the cold-start constant: no fold-train history here
    assert set(matrix["rescuer_total_posts"].unique()) == {1.0}


# --------------------------------------------------------------------------- #
# shared split / cold-start guarantee
# --------------------------------------------------------------------------- #
def test_shared_folds_keep_every_rescuer_out_of_fold_train(ablation, tiny_frame):
    from core.features import target_from

    y = target_from(tiny_frame).to_numpy()
    folds = ablation.make_folds(tiny_frame, y, 3)
    checks = ablation.assert_cold_start_guarantee(tiny_frame, folds)
    assert checks["rescuer_overlap_rows"] == 0
    assert checks["rescuer_total_posts_value"] == 1.0
    assert ablation.fold_signature(folds) == ablation.fold_signature(
        ablation.make_folds(tiny_frame, y, 3)
    )
    # every validation row is cold-start for a fold-train-only account-volume count
    assert ablation.assert_fold_train_counts_are_useless(tiny_frame, folds) == len(tiny_frame)


def test_shared_folds_cover_every_row_exactly_once(ablation, tiny_frame):
    from core.features import target_from

    y = target_from(tiny_frame).to_numpy()
    folds = ablation.make_folds(tiny_frame, y, 3)
    covered = np.concatenate([va for _, va in folds])
    assert sorted(covered.tolist()) == list(range(len(tiny_frame)))
    for tr, va in folds:
        assert set(tr).isdisjoint(set(va))


# --------------------------------------------------------------------------- #
# in-fold text model, early stopping, calibrators, subgroup tables
# --------------------------------------------------------------------------- #
def test_text_model_vocabulary_is_fitted_on_fold_train_only(ablation):
    train = pd.DataFrame({"Description": ["happy playful puppy"] * 5})
    y_train = np.array([0, 1, 0, 1, 0])
    valid = pd.DataFrame({"Description": ["xylophone zebra"]})
    proba, clf, vectorizer = ablation.fit_text_fold(train, y_train, valid)
    assert proba.shape == (1,)
    assert 0.0 <= float(proba[0]) <= 1.0
    assert "zebra" not in vectorizer.vocabulary_
    assert "xylophone" not in vectorizer.vocabulary_
    assert clf.coef_.shape[1] == len(vectorizer.vocabulary_)


def test_lgbm_fold_picks_trees_inside_the_fold_train_rescuers(ablation):
    rows = []
    for g in range(9):
        for j in range(10):
            rows.append({
                "RescuerID": f"R{g}", "Breed1": 129 + g, "Breed2": 0, "State": 41326,
                "Description": "friendly playful puppy" if j % 3 else "",
                "Name": "Milo" if j % 2 else "", "PhotoAmt": j, "Quantity": 1 + (j % 2),
                "Age": 3 * j, "Fee": 10 * j, "Type": 1 + (g % 2),
            })
    frame = pd.DataFrame(rows)
    y = np.array([j % 2 for _ in range(9) for j in range(10)])
    matrix = ablation.build_listing_matrix(frame, "mixed_breed")

    params = dict(ablation.REGULARISED_LGBM_PARAMS)
    params.update({"n_estimators": 30, "num_leaves": 3, "min_child_samples": 5,
                   "learning_rate": 0.2, "n_jobs": 1})
    train_idx = np.arange(0, 70)
    valid_idx = np.arange(70, len(frame))
    fit = ablation.fit_lgbm_fold(
        matrix.iloc[train_idx], y[train_idx], frame["RescuerID"].to_numpy()[train_idx],
        matrix.iloc[valid_idx], y[valid_idx], params, seed=7,
    )
    assert fit.proba.shape == (len(valid_idx),)
    assert np.all((fit.proba >= 0.0) & (fit.proba <= 1.0))
    assert fit.best_iteration >= 10
    assert list(fit.gains.index) == list(matrix.columns)
    assert fit.seconds >= 0.0


def test_platt_and_isotonic_keep_probabilities_and_the_ranking(ablation):
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, size=400)
    p = np.clip(0.2 + 0.4 * y + rng.normal(0.0, 0.05, size=400), 0.01, 0.99)  # miscalibrated
    from sklearn.metrics import roc_auc_score

    platt = ablation.cross_fitted_calibration(p, y, "platt")
    isotonic = ablation.cross_fitted_calibration(p, y, "isotonic")
    assert np.all((platt > 0.0) & (platt < 1.0))
    assert np.all((isotonic >= 0.0) & (isotonic <= 1.0))
    assert ablation.expected_calibration_error(y, platt) < ablation.expected_calibration_error(y, p)
    assert roc_auc_score(y, platt) >= roc_auc_score(y, p) - 0.01
    with pytest.raises(ValueError):
        ablation.cross_fitted_calibration(p, y, "temperature")


def test_subgroup_calibration_covers_every_requested_cut(ablation, tiny_frame):
    from core.features import target_from

    y = target_from(tiny_frame).to_numpy()
    proba = np.linspace(0.05, 0.95, len(tiny_frame))
    table = ablation.subgroup_calibration(y, proba, ablation.subgroup_frame(tiny_frame))
    cuts = set(table["cut"])
    assert cuts == {"(all rows)", "PhotoAmt", "Age", "Type"}
    assert set(table["group"][table["cut"] == "Age"]) <= set(ablation.AGE_BUCKETS)
    assert table.loc[table["cut"] == "(all rows)", "n"].iloc[0] == len(tiny_frame)
    assert table.loc[table["cut"] != "(all rows)", "n"].sum() == len(tiny_frame) * 3


def test_volume_strata_split_every_row_once(ablation, tiny_frame):
    from core.features import target_from

    y = target_from(tiny_frame).to_numpy()
    oofs = {"A_baseline": np.full(len(y), 0.3), "B_listing_features": np.full(len(y), 0.4),
            "D_with_rescuer_volume": np.full(len(y), 0.5)}
    table = ablation.volume_strata_table(tiny_frame, y, oofs)
    assert table["rows"].sum() == len(tiny_frame)
    assert {"auc_A_baseline", "auc_B_listing_features", "auc_D_with_rescuer_volume"} <= set(table.columns)


def test_main_refuses_to_write_into_artifacts(ablation, capsys):
    assert ablation.main(["--out-dir", str(REPO_ROOT / "artifacts")]) == 2
    assert "Refusing to write into artifacts/" in capsys.readouterr().out
    assert not (REPO_ROOT / "artifacts" / "ablation_upgrade.md").exists()
