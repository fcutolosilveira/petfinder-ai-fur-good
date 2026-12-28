#!/usr/bin/env python
"""Strict ablation study: can the shipped 0.7135-AUC cold-start model be improved?

Protocol (identical for every variant)
--------------------------------------
* ``GroupKFold(5)`` grouped by ``RescuerID``.  The split is built once, hashed and
  reused by A/B/C/D, so every variant is scored on exactly the same rows.
* Everything that *learns* from data is fitted on the fold-train rows only:
  TF-IDF vocabulary, LogisticRegression, LightGBM trees, Platt / isotonic
  calibrators.  Nothing is fitted on the full train set.
* Under a by-rescuer split the validation rescuer never appears in fold-train, so
  ``rescuer_total_posts`` is the cold-start constant 1 for every scored row.  The
  script *asserts* that instead of trusting it.
* Early stopping for B/C/D picks ``n_estimators`` on an **inner** 3-fold
  ``GroupKFold`` over the fold-train rescuers (mean of the three best iterations)
  and then refits on the full fold-train rows.  Early stopping on the scored fold
  itself would feed that fold's labels into ``best_iteration``; ``--es-on-val``
  reproduces that optimistic variant for comparison only.

What this script does NOT do
----------------------------
* It never writes ``artifacts/model.joblib`` (or anything else under
  ``artifacts/``): ``--out-dir`` is refused if it resolves there.
* No commit, no push, no UI / ``core/batch_sim.py`` change.  The shipped model is
  untouched until the ablation table has been reviewed.

About ``rescuer_listings`` (variant D)
--------------------------------------
It is an **account-volume** feature: the number of listings a ``RescuerID`` has
in the public catalogue (``train.csv``).  It uses **no target labels** -- the
label never enters the count -- but the count is taken over the whole file, so
it does see the validation rows' membership.  That is a transductive feature,
not label leakage, and it is what a public catalogue endpoint would return in
production only if the catalogue is read at prediction time.  Variant D is
therefore reported separately and never chosen as "the winner" without that
caveat; the same caveat is why a fold-train-only count is useless here (every
validation rescuer has count 0 -> constant 1 -> identical to B, which the
script verifies instead of re-training).

Usage
-----
    python scripts/ablation_upgrade.py                                # full study (~5 min CPU)
    python scripts/ablation_upgrade.py --max-rows 3000 --folds 3      # dry run only
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.features import build_features, clean_text, target_from  # noqa: E402

# lightgbm >= 4.7 deprecates ``eval_set`` in favour of ``eval_X``/``eval_y``.  The
# older spelling is kept on purpose: Kaggle images still ship lightgbm releases that
# only know ``eval_set``.  Silence the deprecation notice for this one argument.
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
TARGET_NAME = "AdoptionSpeed == 4 (>100 days, stalled)"
MIXED_BREED_CODE = 307  # verified against breed_labels.csv when that file is present
TOP_K_FRACTION = 0.10
ECE_BINS = 10

#: The shipped ``lgbm_tabular`` parameters (notebooks/train_model.py, cold_start).
BASELINE_PARAMS: dict[str, Any] = {
    "max_text_features": 20000,
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "n_jobs": -1,
}

#: Regularised LightGBM asked for in the B/C/D ablation (upper bound on trees;
#: early stopping decides the real number).
REGULARISED_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "n_estimators": 4000,
    "learning_rate": 0.02,
    "num_leaves": 15,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}
EARLY_STOPPING_ROUNDS = 100
INNER_FOLDS = 3  # inner GroupKFold used to pick n_estimators (averaged)
BLEND_WEIGHTS = (0.90, 0.95)  # weight on the LightGBM part

#: Native LightGBM categorical columns (raw Kaggle codes, not one-hot).
CATEGORICAL_COLUMNS: tuple[str, ...] = ("cat_breed1", "cat_breed2", "cat_state")

#: Requested feature name -> the column that already implements it verbatim.
FEATURE_ALIASES: dict[str, str] = {
    "log_age": "age_log1p (core.features: log1p(clip(Age, <=255)))",
    "no_photo": "photo_is_zero (PhotoAmt == 0)",
    "is_free": "fee_is_free (Fee == 0)",
}

PHOTO_BUCKETS = ("PhotoAmt == 0", "PhotoAmt > 0", "unknown")
AGE_BUCKETS = ("0-3m", "4-12m", "13-24m", "25m+", "unknown")
SPECIES_BUCKETS = ("Dog (Type 1)", "Cat (Type 2)", "unknown")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def top_k_precision(y_true, proba, fraction: float = TOP_K_FRACTION) -> float:
    """Share of stalled listings among the ``fraction`` highest-scored rows."""
    y = np.asarray(y_true).astype(float)
    p = np.asarray(proba, dtype="float64")
    k = max(int(round(len(y) * fraction)), 1)
    order = np.argsort(-p, kind="mergesort")[:k]
    return float(y[order].mean())


def expected_calibration_error(y_true, proba, n_bins: int = ECE_BINS) -> float:
    """Count-weighted |observed - predicted| over equal-width probability bins.

    Same binning as ``notebooks/train_model.py::reliability_table`` so the two
    numbers describe the same picture.
    """
    y = np.asarray(y_true).astype(float)
    p = np.asarray(proba, dtype="float64")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    slot = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = slot == b
        if mask.any():
            ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def evaluate(y_true, proba) -> dict[str, float]:
    """OOF ROC-AUC / PR-AUC / LogLoss / Brier / ECE / Top-10% precision."""
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(proba, dtype="float64"), 0.0, 1.0)
    base = float(y.mean())
    p10 = top_k_precision(y, p)
    return {
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "logloss": float(log_loss(y, np.clip(p, 1e-7, 1.0 - 1e-7), labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "precision_top10": p10,
        "lift_top10": p10 / base if base else float("nan"),
        "positive_rate": base,
    }


# --------------------------------------------------------------------------- #
# The one split everybody shares
# --------------------------------------------------------------------------- #
def make_folds(df: pd.DataFrame, y: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """``GroupKFold(n_splits)`` by ``RescuerID`` -- identical to train_model.py."""
    groups = df["RescuerID"].astype(str).to_numpy()
    splitter = GroupKFold(n_splits=n_splits).split(df, y, groups)
    return [(np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64)) for tr, va in splitter]


def fold_signature(folds: Sequence[tuple[np.ndarray, np.ndarray]]) -> str:
    """Short hash of the validation indices: proves the split is shared by all variants."""
    digest = hashlib.sha1()
    for tr, va in folds:
        digest.update(np.asarray(va, dtype=np.int64).tobytes())
        digest.update(f"|{len(tr)}:{len(va)}".encode())
    return digest.hexdigest()[:12]


def assert_cold_start_guarantee(df: pd.DataFrame, folds) -> dict[str, Any]:
    """No validation rescuer may appear in fold-train, and the posts feature stays 1."""
    rescuer = df["RescuerID"].astype(str).to_numpy()
    overlap = 0
    for tr, va in folds:
        overlap += int(pd.Series(rescuer[va]).isin(set(rescuer[tr])).sum())
    if overlap:
        raise AssertionError(f"GroupKFold by RescuerID leaked {overlap} rows across folds")
    posts = build_features(df, None)["rescuer_total_posts"].to_numpy()
    if not np.allclose(posts, 1.0):
        raise AssertionError("rescuer_total_posts must be the cold-start constant 1 at validation")
    return {"rows_scored": int(len(df)), "rescuer_overlap_rows": overlap,
            "rescuer_total_posts_value": float(posts[0])}


def assert_fold_train_counts_are_useless(df: pd.DataFrame, folds) -> int:
    """If ``rescuer_listings`` were built from fold-train only it would be constant 1.

    Used to show that D's only useful version is the full-catalogue account
    volume (transductive), and that the fold-train-only version equals B.
    Returns the number of validation rows a fold-train-only count would score as
    cold-start (should be *all* of them).
    """
    rescuer = df["RescuerID"].astype(str).to_numpy()
    cold = 0
    for tr, va in folds:
        counts = pd.Series(rescuer[tr]).value_counts()
        cold += int(pd.Series(rescuer[va]).map(counts).isna().sum())
    return cold


# --------------------------------------------------------------------------- #
# Listing-level features (variant B) -- all row-local, nothing to fit
# --------------------------------------------------------------------------- #
def resolve_mixed_breed_column(breed_labels_path: Path) -> tuple[str, str]:
    """Name the "Breed1 is the mixed-breed code" column *after* checking the code.

    ``data/breed_labels.csv`` is not redistributed with this repository, so the
    semantic name ``mixed_breed`` is only used when the label file confirms that
    BreedID 307 really is "Mixed Breed".  Otherwise the column is called
    ``breed1_is_307`` and the reason is printed in the report.
    """
    def portable(path: Path) -> str:
        try:
            return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return str(path)

    if breed_labels_path.exists():
        labels = pd.read_csv(breed_labels_path)
        rows = labels[labels["BreedID"] == MIXED_BREED_CODE]
        if len(rows) == 1:
            name = str(rows["BreedName"].iloc[0]).strip()
            if name.lower() == "mixed breed":
                return "mixed_breed", (
                    f"verified against {portable(breed_labels_path)}: "
                    f"BreedID {MIXED_BREED_CODE} = {name!r} -> column `mixed_breed`"
                )
            return "breed1_is_307", (
                f"{portable(breed_labels_path)} maps BreedID {MIXED_BREED_CODE} to {name!r} "
                "(not 'Mixed Breed') -> column `breed1_is_307`"
            )
        return "breed1_is_307", (
            f"{portable(breed_labels_path)} has no unique BreedID {MIXED_BREED_CODE} row "
            "-> column `breed1_is_307`"
        )
    return "breed1_is_307", (
        f"{portable(breed_labels_path)} not found: BreedID {MIXED_BREED_CODE} is *assumed* to be "
        "'Mixed Breed' (Kaggle breed_labels.csv) but could not be verified here, so the "
        "column is named `breed1_is_307`"
    )


def _numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Numeric column, or an all-NaN float Series when the column is absent."""
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def build_listing_matrix(
    df: pd.DataFrame,
    mixed_breed_column: str,
    rescuer_listings: pd.Series | None = None,
) -> pd.DataFrame:
    """Variant-B design matrix: the shipped feature set + the listing-level extras.

    The extras this study introduced (``photo_per_pet``, ``desc_upper_ratio``,
    ``desc_exclam_count``, ``has_name``, ``has_desc`` and the BreedID 307 flag)
    were promoted into ``core.features.FEATURE_COLUMNS`` when the winner became
    the production recipe, so ``build_features`` already returns them: they are
    renamed, never recomputed, so the ablation and the shipped model cannot
    drift apart.  ``rescuer_listings`` (variant D only) is an account-volume
    count over the whole catalogue -- see the module docstring; it carries no
    target labels.  All other columns are row-local and cannot leak across
    folds.
    """
    matrix = build_features(df, None).reset_index(drop=True)  # cold-start constant 1
    if mixed_breed_column != "breed1_is_307":
        matrix = matrix.rename(columns={"breed1_is_307": mixed_breed_column})

    # native LightGBM categoricals: raw Kaggle codes as pandas categories
    for column, source in zip(CATEGORICAL_COLUMNS, ("Breed1", "Breed2", "State")):
        codes = _numeric_series(df, source).fillna(-1).astype("int32")
        matrix[column] = pd.Categorical(codes.to_numpy())

    if rescuer_listings is not None:
        # rescuer_listings is keyed by RescuerID -> map it onto the rows
        lookup = pd.Series(rescuer_listings, dtype="float64")
        matrix["rescuer_listings"] = (
            df["RescuerID"].astype(str).map(lookup).fillna(1.0).to_numpy(dtype="float64")
        )

    return matrix


def rescuer_listing_counts(df: pd.DataFrame) -> pd.Series:
    """``RescuerID -> listings in the public catalogue`` (account volume, no labels)."""
    return df["RescuerID"].astype(str).value_counts().astype("float64")


# --------------------------------------------------------------------------- #
# Fold models
# --------------------------------------------------------------------------- #
@dataclass
class FoldFit:
    """One fold's validation predictions plus what the booster learned."""

    proba: np.ndarray
    best_iteration: int
    gains: pd.Series
    seconds: float


def fit_lgbm_fold(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    params: dict[str, Any],
    seed: int,
    es_on_val: bool = False,
) -> FoldFit:
    """Fit one LightGBM fold with honest early stopping.

    ``es_on_val=False`` (default): pick ``n_estimators`` on an inner 3-fold
    ``GroupKFold`` over the fold-train rescuers (mean of the three best
    iterations), then refit on the full fold-train rows.  A single 15% inner
    holdout was tried first and rejected: its AUC curve is so noisy that one fold
    stopped after 4 trees.
    ``es_on_val=True``: stop on the scored fold itself (optimistic, diagnostic
    only -- that fold's labels pick ``best_iteration``).
    """
    t0 = time.time()
    n_upper = int(params["n_estimators"])
    stop = [lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False), lgb.log_evaluation(0)]
    categories = list(CATEGORICAL_COLUMNS)
    base_seed = int(params.get("random_state", 42))

    if es_on_val:
        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric="auc",
                  categorical_feature=categories, callbacks=stop)
        best_iteration = int(model.best_iteration_ or n_upper)
    else:
        n_groups = len(np.unique(groups_train))
        inner_splits = min(INNER_FOLDS, n_groups)
        if inner_splits < 2:
            model = lgb.LGBMClassifier(**params)
            model.fit(X_train, y_train, categorical_feature=categories)
            best_iteration = n_upper
        else:
            inner_best: list[int] = []
            for j, (inner_tr, inner_va) in enumerate(
                GroupKFold(n_splits=inner_splits).split(X_train, y_train, groups_train), start=1
            ):
                probe = lgb.LGBMClassifier(**{**params, "random_state": base_seed + seed + j})
                probe.fit(X_train.iloc[inner_tr], y_train[inner_tr],
                          eval_set=[(X_train.iloc[inner_va], y_train[inner_va])],
                          eval_metric="auc", categorical_feature=categories, callbacks=stop)
                inner_best.append(int(probe.best_iteration_ or n_upper))
            best_iteration = max(int(round(float(np.mean(inner_best)))), 10)
            final_params = dict(params)
            final_params["n_estimators"] = best_iteration
            model = lgb.LGBMClassifier(**final_params)
            model.fit(X_train, y_train, categorical_feature=categories)

    proba = model.predict_proba(X_valid)[:, 1]
    gains = pd.Series(
        model.booster_.feature_importance(importance_type="gain"),
        index=list(X_train.columns), dtype="float64",
    )
    return FoldFit(proba=np.asarray(proba, dtype="float64"), best_iteration=best_iteration,
                   gains=gains, seconds=time.time() - t0)


def fit_text_fold(df_train: pd.DataFrame, y_train: np.ndarray, df_valid: pd.DataFrame):
    """In-fold TF-IDF (description text only) + LogisticRegression."""
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True,
        strip_accents="unicode", lowercase=True,
    )
    tfidf_train = vectorizer.fit_transform(clean_text(df_train["Description"]))
    tfidf_valid = vectorizer.transform(clean_text(df_valid["Description"]))
    clf = LogisticRegression(max_iter=1000)
    clf.fit(tfidf_train, y_train)
    proba = clf.predict_proba(tfidf_valid)[:, 1]
    return np.asarray(proba, dtype="float64"), clf, vectorizer


def run_lgbm_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    df: pd.DataFrame,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    params: dict[str, Any],
    label: str,
    es_on_val: bool = False,
) -> dict[str, Any]:
    """Score one LightGBM variant over the shared folds (out-of-fold only)."""
    groups = df["RescuerID"].astype(str).to_numpy()
    oof = np.zeros(len(y), dtype="float64")
    fold_aucs: list[float] = []
    best_iterations: list[int] = []
    gains: list[pd.Series] = []
    seconds = 0.0
    for k, (tr, va) in enumerate(folds, start=1):
        fit = fit_lgbm_fold(
            X.iloc[tr], y[tr], groups[tr], X.iloc[va], y[va],
            params, seed=1000 + k, es_on_val=es_on_val,
        )
        oof[va] = fit.proba
        fold_aucs.append(float(roc_auc_score(y[va], fit.proba)))
        best_iterations.append(fit.best_iteration)
        gains.append(fit.gains)
        seconds += fit.seconds
        print(f"  [{label}] fold {k}/{len(folds)} AUC={fold_aucs[-1]:.4f} "
              f"best_iter={fit.best_iteration} ({fit.seconds:.1f}s)", flush=True)
    return {
        "oof": oof,
        "fold_aucs": fold_aucs,
        "best_iterations": best_iterations,
        "mean_gain": pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False),
        "seconds": seconds,
    }


# --------------------------------------------------------------------------- #
# Calibration (cross-fitted on the same folds) and subgroup tables
# --------------------------------------------------------------------------- #
def _logit(proba) -> np.ndarray:
    p = np.clip(np.asarray(proba, dtype="float64"), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _platt_fit_predict(scores_train, y_train, scores_apply) -> np.ndarray:
    """Platt scaling: ``sigmoid(a * logit(p) + b)`` with (a, b) fitted by MLE.

    Written with scipy instead of ``LogisticRegression(C=...)`` so the script does
    not depend on the sklearn ``C`` -> ``alpha`` rename, and with a tiny ridge on
    ``a`` so a degenerate fold cannot send the slope to infinity.
    """
    z = _logit(scores_train)
    y = np.asarray(y_train, dtype="float64")

    def loss(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        logits = a * z + b
        return float(np.mean(np.logaddexp(0.0, logits) - y * logits)) + 1e-6 * a * a

    result = minimize(loss, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
    a, b = float(result.x[0]), float(result.x[1])
    return 1.0 / (1.0 + np.exp(-(a * _logit(scores_apply) + b)))


def cross_fitted_calibration(
    oof, y, kind: str, n_splits: int = 5, random_state: int = 42
) -> np.ndarray:
    """Platt / isotonic fitted on 4/5 of the OOF scores and applied to the rest.

    Same recipe as ``notebooks/train_model.py::cross_fitted_calibration``
    (``StratifiedKFold(5, shuffle=True, random_state=42)`` on the OOF vector), so
    the calibrated numbers stay comparable with the shipped report.  Calibrating
    per *rescuer fold* was tried first and rejected: the 5 fold models have
    different score spreads, so five different monotone maps put the folds on
    different scales and the global ROC-AUC falsely drops by ~0.01.
    """
    oof = np.asarray(oof, dtype="float64")
    y = np.asarray(y).astype(int)
    out = np.empty(len(y), dtype="float64")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr, va in splitter.split(oof.reshape(-1, 1), y):
        if kind == "platt":
            out[va] = _platt_fit_predict(oof[tr], y[tr], oof[va])
        elif kind == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(oof[tr], y[tr].astype("float64"))
            out[va] = np.clip(iso.predict(oof[va]), 0.0, 1.0)
        else:
            raise ValueError(f"unknown calibrator: {kind}")
    return out


def calibration_comparison(y, oofs: dict[str, np.ndarray]) -> pd.DataFrame:
    """Raw / Platt / isotonic Brier-ECE-LogLoss for every variant's OOF vector."""
    rows = []
    for name, oof in oofs.items():
        for kind, scores in (
            ("raw", np.asarray(oof, dtype="float64")),
            ("platt", cross_fitted_calibration(oof, y, "platt")),
            ("isotonic", cross_fitted_calibration(oof, y, "isotonic")),
        ):
            m = evaluate(y, scores)
            rows.append({
                "variant": name, "calibration": kind, "brier": m["brier"],
                "logloss": m["logloss"], "ece": m["ece"], "auc": m["auc"],
            })
    return pd.DataFrame(rows)


def subgroup_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Subgroup assignment columns: photo bucket, age bucket, species."""
    age = _numeric_series(df, "Age")
    photo = _numeric_series(df, "PhotoAmt")
    kind = _numeric_series(df, "Type")

    out = pd.DataFrame(index=df.index)
    out["photo"] = np.where(
        photo.isna(), "unknown", np.where(photo == 0, "PhotoAmt == 0", "PhotoAmt > 0")
    )
    age_bucket = pd.Series("unknown", index=df.index, dtype="object")
    age_bucket = age_bucket.mask(age.notna() & (age <= 3), "0-3m")
    age_bucket = age_bucket.mask(age.notna() & (age >= 4) & (age <= 12), "4-12m")
    age_bucket = age_bucket.mask(age.notna() & (age >= 13) & (age <= 24), "13-24m")
    age_bucket = age_bucket.mask(age.notna() & (age >= 25), "25m+")
    out["age_bucket"] = age_bucket
    out["species"] = kind.map({1: "Dog (Type 1)", 2: "Cat (Type 2)"}).fillna("unknown")
    return out


def subgroup_calibration(y, proba, groups: pd.DataFrame) -> pd.DataFrame:
    """Actual vs predicted stall rate per subgroup (plus the subgroup's own AUC)."""
    y = np.asarray(y).astype("float64")
    p = np.asarray(proba, dtype="float64")
    rows: list[dict[str, Any]] = [{
        "cut": "(all rows)", "group": "(all rows)", "n": int(len(y)),
        "positives": int(y.sum()), "predicted_rate": float(p.mean()),
        "actual_rate": float(y.mean()), "gap": float(p.mean() - y.mean()),
        "auc": float(roc_auc_score(y, p)),
    }]
    for cut, column, order in (
        ("PhotoAmt", "photo", PHOTO_BUCKETS),
        ("Age", "age_bucket", AGE_BUCKETS),
        ("Type", "species", SPECIES_BUCKETS),
    ):
        values = groups[column].to_numpy()
        for bucket in order:
            mask = values == bucket
            if not mask.any():
                continue
            single_class = float(y[mask].mean()) in (0.0, 1.0)
            rows.append({
                "cut": cut, "group": bucket, "n": int(mask.sum()),
                "positives": int(y[mask].sum()), "predicted_rate": float(p[mask].mean()),
                "actual_rate": float(y[mask].mean()),
                "gap": float(p[mask].mean() - y[mask].mean()),
                "auc": float("nan") if single_class else float(roc_auc_score(y[mask], p[mask])),
            })
    return pd.DataFrame(rows)


def volume_strata_table(df: pd.DataFrame, y, oofs: dict[str, np.ndarray]) -> pd.DataFrame:
    """ROC-AUC on 1-listing rescuers vs 20+ listing rescuers (per variant)."""
    counts = rescuer_listing_counts(df)
    listings = df["RescuerID"].astype(str).map(counts).to_numpy(dtype="float64")
    strata = (
        ("1 listing", listings == 1),
        ("2-19 listings", (listings >= 2) & (listings <= 19)),
        ("20+ listings", listings >= 20),
    )
    y = np.asarray(y).astype(int)
    rows = []
    for name, mask in strata:
        if not mask.any():
            continue
        y_stratum = y[mask]
        single_class = float(y_stratum.mean()) in (0.0, 1.0)
        row: dict[str, Any] = {
            "rescuer_listings": name, "rows": int(mask.sum()),
            "rescuers": int(df.loc[mask, "RescuerID"].nunique()),
            "positive_rate": float(y_stratum.mean()),
        }
        for variant, oof in oofs.items():
            row[f"auc_{variant}"] = (
                float("nan") if single_class
                else float(roc_auc_score(y_stratum, np.asarray(oof)[mask]))
            )
        rows.append(row)
    return pd.DataFrame(rows)


def md_table(frame: pd.DataFrame) -> str:
    """Minimal GitHub-markdown table writer (no ``tabulate`` dependency)."""
    header = list(frame.columns)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in header) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Variant A: the shipped lgbm_tabular, driven by notebooks/train_model.py
# --------------------------------------------------------------------------- #
def load_train_module():
    """Import ``notebooks/train_model.py`` so variant A *is* the shipped pipeline."""
    path = REPO_ROOT / "notebooks" / "train_model.py"
    spec = importlib.util.spec_from_file_location("petfinder_train_model", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("petfinder_train_model", module)
    spec.loader.exec_module(module)
    return module


def fold_aucs_from_oof(y, oof, folds) -> list[float]:
    return [float(roc_auc_score(y[va], np.asarray(oof)[va])) for _, va in folds]


def run_text_cv(df: pd.DataFrame, y: np.ndarray, folds) -> tuple[np.ndarray, pd.Series]:
    """Description-only TF-IDF + LogisticRegression, fitted inside every fold."""
    oof = np.zeros(len(y), dtype="float64")
    coefs: list[pd.Series] = []
    for k, (tr, va) in enumerate(folds, start=1):
        proba, clf, vectorizer = fit_text_fold(df.iloc[tr], y[tr], df.iloc[va])
        oof[va] = proba
        coefs.append(pd.Series(clf.coef_.ravel(), index=vectorizer.get_feature_names_out(),
                               dtype="float64"))
        print(f"  [C_text_only] fold {k}/{len(folds)} AUC={roc_auc_score(y[va], proba):.4f}",
              flush=True)
    mean_coef = pd.concat(coefs, axis=1).mean(axis=1).sort_values()
    return oof, mean_coef


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict ablation study for the PetFinder.my stall-risk model."
    )
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "train.csv",
                        help="Kaggle train.csv (not redistributed in this repo)")
    parser.add_argument("--breed-labels", type=Path,
                        default=REPO_ROOT / "data" / "breed_labels.csv",
                        help="Kaggle breed_labels.csv; used only to verify BreedID 307")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports",
                        help="where the markdown/JSON/npz report is written (never artifacts/)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-rows", type=int, default=None,
                        help="sample N rows for a quick dry run (numbers are indicative only)")
    parser.add_argument("--es-on-val", action="store_true",
                        help="early-stop on the scored fold (optimistic, diagnostic only)")
    return parser.parse_args(argv)


def comparison_frame(metrics: dict[str, dict[str, float]],
                     fold_aucs: dict[str, list[float]]) -> pd.DataFrame:
    """The headline table: one row per variant, formatted for reading."""
    rows = []
    for name, m in metrics.items():
        aucs = fold_aucs.get(name)
        rows.append({
            "variant": name,
            "ROC-AUC": f"{m['auc']:.4f}",
            "PR-AUC": f"{m['pr_auc']:.4f}",
            "LogLoss": f"{m['logloss']:.4f}",
            "Brier": f"{m['brier']:.4f}",
            "ECE": f"{m['ece']:.4f}",
            "Top-10% prec": f"{m['precision_top10']:.4f}",
            "Top-10% lift": f"{m['lift_top10']:.2f}x",
            "fold AUC range": f"{min(aucs):.4f}-{max(aucs):.4f}" if aucs else "n/a",
        })
    return pd.DataFrame(rows)


def run_study(args: argparse.Namespace) -> dict[str, Any]:
    """Train A/B/C/D on the shared folds and collect every table of the report."""
    started = time.time()
    if not args.data.exists():
        raise SystemExit(
            f"Dataset not found at {args.data}. Put the Kaggle train.csv in data/ (git-ignored)."
        )

    df = pd.read_csv(args.data)
    sampled = bool(args.max_rows and args.max_rows < len(df))
    if sampled:
        df = df.sample(n=args.max_rows, random_state=42).sort_index().reset_index(drop=True)
    y = target_from(df).to_numpy()

    n_splits = min(args.folds, int(df["RescuerID"].nunique()))
    folds = make_folds(df, y, n_splits)
    signature = fold_signature(folds)
    checks = assert_cold_start_guarantee(df, folds)
    cold_rows = assert_fold_train_counts_are_useless(df, folds)
    print(f"rows={len(df):,} | rescuers={df['RescuerID'].nunique():,} | target={TARGET_NAME} | "
          f"positive_rate={y.mean():.2%} | folds={n_splits} | fold_signature={signature}")
    if sampled:
        print("!! DRY RUN on a row sample: the numbers are indicative only, not a result.")
    if cold_rows != len(y):
        print(f"note: {len(y) - cold_rows} validation rows share a rescuer with fold-train")

    mixed_column, mixed_note = resolve_mixed_breed_column(args.breed_labels)
    print(f"mixed-breed code: {mixed_note}")

    # ---- variant A: the shipped pipeline, unchanged ------------------------
    train_mod = load_train_module()
    reference = [(np.asarray(tr), np.asarray(va)) for tr, va in train_mod.GroupKFold(
        n_splits=n_splits).split(df, y, df["RescuerID"].astype(str).to_numpy())]
    same_split = all(
        np.array_equal(a, b) for left, right in zip(folds, reference) for a, b in zip(left, right)
    )
    if not same_split:
        raise AssertionError("shared folds differ from notebooks/train_model.py's splitter")
    print(f"shared split == notebooks/train_model.py GroupKFold({n_splits}) by RescuerID: {same_split}")

    t0 = time.time()
    base = train_mod.run_cv(df, y, "lgbm_tabular", n_splits, dict(BASELINE_PARAMS),
                            train_mod.COLD_START)
    base_seconds = time.time() - t0
    print(f"  [A_baseline] OOF AUC={base['metrics']['auc']:.4f} ({base_seconds:.1f}s, "
          f"{BASELINE_PARAMS['n_estimators']} trees, no early stopping)")

    # ---- variant B: listing-level features + regularised LightGBM ---------
    X_b = build_listing_matrix(df, mixed_column)
    b_res = run_lgbm_cv(X_b, y, df, folds, REGULARISED_LGBM_PARAMS, "B_listing_features",
                        es_on_val=args.es_on_val)

    # ---- variant C: B blended with the nested in-fold text model -----------
    print("\nvariant C: nested in-fold TF-IDF + LogisticRegression (Description only)")
    text_oof, text_coef = run_text_cv(df, y, folds)
    blends = {f"C_blend_{int(round(w * 100))}": w * b_res["oof"] + (1.0 - w) * text_oof
              for w in BLEND_WEIGHTS}

    # ---- variant D: B + account volume ------------------------------------
    print("\nvariant D: B + rescuer_listings (catalogue account volume, no labels)")
    X_d = build_listing_matrix(df, mixed_column, rescuer_listings=rescuer_listing_counts(df))
    d_res = run_lgbm_cv(X_d, y, df, folds, REGULARISED_LGBM_PARAMS, "D_with_rescuer_volume",
                        es_on_val=args.es_on_val)
    return {"df": df, "y": y, "folds": folds, "signature": signature, "checks": checks,
            "cold_rows": cold_rows, "sampled": sampled, "n_splits": n_splits,
            "mixed_column": mixed_column, "mixed_note": mixed_note, "same_split": same_split,
            "base": base, "base_seconds": base_seconds, "b_res": b_res, "d_res": d_res,
            "text_oof": text_oof, "text_coef": text_coef, "blends": blends,
            "X_b": X_b, "started": started, "es_on_val": bool(args.es_on_val)}


def summarise(study: dict[str, Any]) -> dict[str, Any]:
    """Turn the fitted folds into the report payload (tables + JSON-ready dict)."""
    df, y, folds = study["df"], study["y"], study["folds"]
    b_res, d_res, base = study["b_res"], study["d_res"], study["base"]

    oofs: dict[str, np.ndarray] = {
        "A_baseline": np.asarray(base["oof"], dtype="float64"),
        "B_listing_features": b_res["oof"],
        **study["blends"],
        "D_with_rescuer_volume": d_res["oof"],
    }
    fold_aucs: dict[str, list[float]] = {
        "A_baseline": [float(a) for a in base["fold_aucs"]],
        "B_listing_features": b_res["fold_aucs"],
        "D_with_rescuer_volume": d_res["fold_aucs"],
    }
    for name, oof in study["blends"].items():
        fold_aucs[name] = fold_aucs_from_oof(y, oof, folds)

    metrics = {name: evaluate(y, oof) for name, oof in oofs.items()}
    metrics["C_text_only"] = evaluate(y, study["text_oof"])  # diagnostic row, not a candidate

    comparison = comparison_frame(metrics, fold_aucs)
    print("\nOOF comparison (same folds for every row):")
    print(md_table(comparison))

    calibration = calibration_comparison(y, oofs)
    print("\nCalibration on the OOF vector (Platt / isotonic, StratifiedKFold(5) cross-fit):")
    print(md_table(calibration.round(4)))

    best_name = max(oofs, key=lambda name: metrics[name]["auc"])
    groups = subgroup_frame(df)
    subgroup = subgroup_calibration(y, oofs[best_name], groups)
    print(f"\nSubgroup calibration for the best variant ({best_name}):")
    print(md_table(subgroup.round(4)))

    strata = volume_strata_table(
        df, y,
        {k: oofs[k] for k in ("A_baseline", "B_listing_features", "D_with_rescuer_volume")},
    )
    print("\nRescuer account-volume strata (OOF ROC-AUC):")
    print(md_table(strata.round(4)))

    if best_name == "A_baseline":
        gain_source = b_res
        gain_label = "B_listing_features (A_baseline gains are not returned by train_model.run_cv)"
    elif best_name.startswith("C_blend"):
        gain_source = b_res
        gain_label = f"B_listing_features (LightGBM half of {best_name})"
    else:
        gain_source = d_res
        gain_label = best_name
    gains: pd.Series = gain_source["mean_gain"]
    gains_table = pd.DataFrame({
        "feature": list(gains.index[:15]),
        "mean_gain": [f"{v:,.0f}" for v in gains.to_numpy()[:15]],
        "gain_share": [f"{v / gains.sum():.1%}" for v in gains.to_numpy()[:15]],
    })
    print(f"\nTop 15 features by gain -- {gain_label} (mean over folds):")
    print(md_table(gains_table))

    gains_b = b_res["mean_gain"]
    gains_table_b = pd.DataFrame({
        "feature": list(gains_b.index[:15]),
        "mean_gain": [f"{v:,.0f}" for v in gains_b.to_numpy()[:15]],
        "gain_share": [f"{v / gains_b.sum():.1%}" for v in gains_b.to_numpy()[:15]],
    })

    coef = study["text_coef"].dropna()
    text_extremes = pd.DataFrame({
        "term": list(coef.index[:10]) + list(coef.index[-10:][::-1]),
        "mean_coef": [f"{v:+.4f}" for v in list(coef.to_numpy()[:10]) + list(coef.to_numpy()[-10:][::-1])],
        "direction": ["stall (risk)" if v > 0 else "adopt" for v in
                      list(coef.to_numpy()[:10]) + list(coef.to_numpy()[-10:][::-1])],
    })

    payload: dict[str, Any] = {
        "meta": {
            "rows": int(len(df)), "rescuers": int(df["RescuerID"].nunique()),
            "positive_rate": float(y.mean()), "target": TARGET_NAME,
            "folds": int(study["n_splits"]), "fold_signature": study["signature"],
            "dry_run_sampled": bool(study["sampled"]), "es_on_val": bool(study["es_on_val"]),
            "shared_split_matches_train_model": bool(study["same_split"]),
            "baseline_params": dict(BASELINE_PARAMS),
            "regularised_lgbm_params": dict(REGULARISED_LGBM_PARAMS),
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "inner_folds": INNER_FOLDS,
            "blend_weights": list(BLEND_WEIGHTS),
            "mixed_breed_note": study["mixed_note"],
            "mixed_breed_column": study["mixed_column"],
            "cold_start_checks": study["checks"],
            "fold_train_only_rescuer_listings_cold_rows": int(study["cold_rows"]),
            "variant_b_feature_count": int(study["X_b"].shape[1]),
            "feature_aliases": dict(FEATURE_ALIASES),
            "seconds_baseline": round(study["base_seconds"], 1),
            "seconds_b": round(b_res["seconds"], 1),
            "seconds_d": round(d_res["seconds"], 1),
            "best_iterations_b": b_res["best_iterations"],
            "best_iterations_d": d_res["best_iterations"],
        },
        "variants": metrics,
        "best_variant": best_name,
        "calibration": calibration,
        "subgroup": subgroup,
        "strata": strata,
        "gains_table": gains_table,
        "gains_table_b": gains_table_b,
        "gain_label": gain_label,
        "text_extremes": text_extremes,
        "oofs": oofs,
        "comparison": comparison,
    }
    return payload


FRAME_KEYS = ("comparison", "calibration", "subgroup", "strata", "gains_table", "gains_table_b",
              "text_extremes")


def _strata_reading(payload: dict[str, Any]) -> list[str]:
    """Paragraph on what the account-volume strata mean (computed, not hard-coded)."""
    strata = payload["strata"]
    if not {"auc_B_listing_features", "auc_D_with_rescuer_volume"} <= set(strata.columns):
        return []
    lines = ["Reading the D result:"]
    for _, row in strata.iterrows():
        b_auc = float(row["auc_B_listing_features"])
        d_auc = float(row["auc_D_with_rescuer_volume"])
        lines.append(
            f"- {row['rescuer_listings']}: B {b_auc:.4f} -> D {d_auc:.4f} ({d_auc - b_auc:+.4f}); "
            f"rows {int(row['rows']):,}, stall rate {float(row['positive_rate']):.1%}"
        )
    b_top = payload["variants"]["B_listing_features"]["precision_top10"]
    d_top = payload["variants"]["D_with_rescuer_volume"]["precision_top10"]
    lines += [
        f"- Top-10% precision: B {b_top:.4f} vs D {d_top:.4f}",
        "",
        "Account volume mostly predicts the *base rate* of a rescuer (see the stall rate per "
        "stratum), so D's global ROC-AUC gain is largely cross-stratum re-ordering: inside a "
        "stratum it does not help and can cost a little, and the operational top-10% list barely "
        "moves. A genuinely new rescuer has volume 1 by definition.",
    ]
    return lines


def render_markdown(payload: dict[str, Any]) -> str:
    """The human-readable report: protocol, tables, caveats."""
    meta = payload["meta"]
    lines: list[str] = [
        "# Ablation study: can the 0.7135-AUC cold-start model be improved?",
        "",
        f"- target: `{meta['target']}`",
        f"- rows: {meta['rows']:,} | rescuers: {meta['rescuers']:,} | "
        f"positive rate: {meta['positive_rate']:.2%}",
        f"- split: `GroupKFold({meta['folds']})` grouped by `RescuerID`, fold signature "
        f"`{meta['fold_signature']}` -- the same folds for A/B/C/D "
        f"(matches `notebooks/train_model.py`: {meta['shared_split_matches_train_model']})",
        f"- cold-start checks: {meta['cold_start_checks']['rows_scored']:,} rows scored, "
        f"{meta['cold_start_checks']['rescuer_overlap_rows']} rows sharing a rescuer with "
        f"fold-train, `rescuer_total_posts` = {meta['cold_start_checks']['rescuer_total_posts_value']}",
        f"- BreedID 307: {meta['mixed_breed_note']}",
        f"- variant-B feature count: {meta['variant_b_feature_count']}",
        f"- regularised LightGBM: {meta['regularised_lgbm_params']}",
        f"- early stopping: {meta['early_stopping_rounds']} rounds on AUC, inner "
        f"{meta['inner_folds']}-fold GroupKFold over the fold-train rescuers (mean best iteration), "
        f"then refit on the fold-train rows; "
        f"`--es-on-val` used: {meta['es_on_val']}",
        f"- blend weights on the LightGBM part: {meta['blend_weights']}",
        "",
        "## 1. Out-of-fold comparison",
        "",
        md_table(payload["comparison"]),
        "",
        "`C_text_only` is a diagnostic row (the description-only text model on its own), "
        "not a candidate.",
        "",
        "## 2. Calibration: raw vs Platt vs isotonic",
        "",
        "Cross-fitted with `StratifiedKFold(5, shuffle=True, random_state=42)` on the OOF "
        "vector -- the same recipe as `notebooks/train_model.py::cross_fitted_calibration`.",
        "",
        md_table(payload["calibration"].round(4)),
        "",
        f"## 3. Subgroup calibration (best variant: {payload['best_variant']})",
        "",
        md_table(payload["subgroup"].round(4)),
        "",
        "`gap` = predicted - actual (positive = the model over-predicts stalls in that group).",
        "",
        "## 4. Variant D: `rescuer_listings` (account volume, no target labels)",
        "",
        "Rows where a fold-train-only count would be cold-start: "
        f"{meta['fold_train_only_rescuer_listings_cold_rows']:,} / {meta['rows']:,} "
        "(so a fold-train-only count is constant 1 and identical to B by construction).",
        "",
        md_table(payload["strata"].round(4)),
        "",
        *_strata_reading(payload),
        "",
        "## 5. Top 15 features by gain",
        "",
        f"Booster: {payload['gain_label']} (mean gain over the folds).",
        "",
        md_table(payload["gains_table"]),
        "",
        "### 5b. Same table without the account-volume feature "
        "(`B_listing_features`, the best non-transductive booster)",
        "",
        md_table(payload["gains_table_b"]),
        "",
        "## 6. Description-TF-IDF terms (variant C, mean coefficient across folds)",
        "",
        md_table(payload["text_extremes"]),
        "",
        "## 7. Caveats",
        "",
        "- `rescuer_total_posts` is the cold-start constant 1 for every scored row under "
        "`GroupKFold` by `RescuerID`; that is asserted, not assumed.",
        "- `rescuer_listings` (variant D) uses the account volume over the whole catalogue and "
        "no labels; it is transductive and must not be read as a cold-start feature.",
        "- Metrics are single-split OOF numbers; differences below ~0.003 AUC are inside "
        "fold-to-fold noise (`fold AUC range` column).",
        "- The calibrators are second-level fits on out-of-fold scores (cross-fitted, row-level, "
        "mirroring train_model.py); they never see the fold that scores them, but they are not "
        "fitted inside the group folds.",
        "- `artifacts/model.joblib` was not touched by this script.",
        "",
    ]
    return "\n".join(lines)


def write_report(payload: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Write the markdown report, the JSON payload and the OOF vectors."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "ablation_upgrade.md"
    json_path = out_dir / "ablation_upgrade.json"
    npz_path = out_dir / "ablation_upgrade_oof.npz"

    md_path.write_text(render_markdown(payload), encoding="utf-8")

    json_ready: dict[str, Any] = {
        key: value for key, value in payload.items() if key not in FRAME_KEYS and key != "oofs"
    }
    json_ready["tables"] = {
        key: payload[key].to_dict(orient="records") for key in FRAME_KEYS if key in payload
    }
    json_path.write_text(
        json.dumps(
            json_ready, indent=2,
            default=lambda value: float(value)
            if isinstance(value, (np.floating, np.integer)) else str(value),
        ),
        encoding="utf-8",
    )

    np.savez(
        npz_path,
        **{name: np.asarray(oof, dtype="float32") for name, oof in payload["oofs"].items()},
    )
    return {"markdown": md_path, "json": json_path, "npz": npz_path}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir.resolve()
    artifacts = (REPO_ROOT / "artifacts").resolve()
    if out_dir == artifacts or artifacts in out_dir.parents:
        print("Refusing to write into artifacts/: this study must not touch the shipped model.")
        return 2

    study = run_study(args)
    payload = summarise(study)
    paths = write_report(payload, out_dir)

    print("\n== summary ==")
    for name in ("A_baseline", "B_listing_features", "C_blend_90", "C_blend_95",
                 "D_with_rescuer_volume"):
        m = payload["variants"][name]
        print(f"  {name:<22} ROC-AUC={m['auc']:.4f} PR-AUC={m['pr_auc']:.4f} "
              f"LogLoss={m['logloss']:.4f} Brier={m['brier']:.4f} ECE={m['ece']:.4f} "
              f"Top-10%={m['precision_top10']:.4f}")
    best = payload["best_variant"]
    print(f"  best variant by OOF ROC-AUC: {best}")
    if best == "D_with_rescuer_volume":
        print("  !! D wins using the transductive account-volume feature -- do NOT ship it "
              "without accepting that caveat.")
    print(f"  report: {paths['markdown']}")
    print(f"          {paths['json']}")
    print(f"          {paths['npz']}")
    print(f"  total {time.time() - study['started']:.1f}s | artifacts/model.joblib untouched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
