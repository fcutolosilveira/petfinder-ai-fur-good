"""Training script (mirror of the public Kaggle Notebook) for petfinder-ai-fur-good.

Recipe (the SHIPPED model, variant ``C_blend_90`` of ``reports/ablation_upgrade.md``)
------------------------------------------------------------------------------------
* Target: ``AdoptionSpeed == 4`` (>100 days without adoption, 28.0% of rows).
* 0.90 x a regularised LightGBM on the 49-column listing matrix
  (``core.features.build_listing_matrix``: 46 numeric + 3 native categorical
  columns, raw Kaggle codes -- no one-hot).
* 0.10 x the in-fold text head: TF-IDF (1-2 grams, min_df=3, sublinear) +
  ``LogisticRegression`` fitted on the cleaned ``Description`` alone.
* ``n_estimators`` is chosen by early stopping on an INNER 3-fold ``GroupKFold``
  over the fold-train rescuers; the rows being scored never pick the tree count.
* Cross-fitted Platt calibration (``sigmoid(a * logit(p) + b)``) of the blend.

Protocol
--------
* Two LABELLED protocols, because they answer different questions:
  - ``cold_start`` (PRIMARY): ``GroupKFold(5)`` grouped by ``RescuerID``.  No rescuer
    appears in both train and validation, so every scored listing comes from an
    unseen rescuer -- what a brand-new rescuer looks like in production.  Under this
    protocol ``rescuer_total_posts`` is constant (cold-start value 1) at inference,
    so it CANNOT produce a gain here.
  - ``warm_history`` (SECONDARY, optimistic): ``StratifiedKFold(5)`` on rows, where a
    rescuer may appear in train and validation.  This is the only place where the
    value of rescuer history is measurable, and it overstates production accuracy.
* Anti-leakage: the TF-IDF vectorizer, the text-head coefficients, the LightGBM
  trees, the categorical vocabularies and the ``rescuer_total_posts`` table are all
  fitted INSIDE each fold.
* Reported WITH and WITHOUT ``rescuer_total_posts`` (cold start = 1); the
  rescuer-history variant exists only in the optimistic ``warm_history`` protocol
  because GroupKFold by RescuerID makes that feature constant at validation.
* Probability calibration (Platt, cross-fitted on the out-of-fold scores) plus
  Brier / reliability tables before and after calibration.
* Precision & Lift @ Top 5% / 10% / 20%: the real metric when the voucher budget
  is limited.
* Error analysis by species, Klang Valley vs. other states, age band,
  Sterilized (1 / 2 / 3) and rescuer cold start.
* Three REAL training rows are scored by the exported artifact and their exact
  LightGBM ``pred_contrib=True`` factors are written to the metrics JSON.

Run
---
    python notebooks/train_model.py --data data/train.csv
    python notebooks/train_model.py --smoke        # synthetic sanity check, never a result

``--smoke`` builds a tiny SYNTHETIC dataset to validate that the pipeline runs end
to end.  Numbers produced in smoke mode are meaningless and are labelled as such.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def portable_path(path: Path) -> str:
    """Repo-relative POSIX path when inside the repo, else the path as given.

    The artifacts are published in a public repository, so they must never record
    the absolute path (and therefore the local user name) of the machine that
    trained them.  ``core.scoring.load_model`` re-resolves the path at runtime.
    """
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)

import lightgbm  # noqa: E402
import sklearn  # noqa: E402

from core.features import (  # noqa: E402
    build_description_corpus,
    build_features,
    clean_text,
    rescuer_counts_from,
    target_from,
)
from core.model import IsotonicCalibrator, PetFinderRiskModel, PlattCalibrator  # noqa: E402

TARGET_NAME = "AdoptionSpeed == 4 (>100 days)"

# Variant names follow ``reports/ablation_upgrade.md`` so the numbers here and the
# ablation table can be read side by side.  ``C_blend_90`` is the SHIPPED model.
VARIANTS: tuple[str, ...] = (
    "logreg_numeric",       # A_baseline: the original 27-feature logistic regression
    "text_only",            # C_text_only: TF-IDF + LogReg on Description alone
    "B_listing_features",   # regularised LightGBM on the 49-column listing matrix
    "C_blend_90",           # 0.90 x B_listing_features + 0.10 x text head  <- SHIPPED
    "D_rescuer_history",    # C_blend_90 + rescuer_total_posts (warm_history only)
)

REQUIRED_COLUMNS = ("Type", "Age", "AdoptionSpeed", "RescuerID")


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return df


def make_smoke_dataset(n_rows: int = 180, n_rescuers: int = 30, seed: int = 7) -> pd.DataFrame:
    """Tiny SYNTHETIC dataset used only by ``--smoke`` to validate the pipeline.

    It is generated by a coin flip, not by PetFinder.my, and any metric printed
    on it is meaningless as a result.
    """
    rng = np.random.default_rng(seed)
    vocabulary = [
        "friendly", "playful", "calm", "shy", "litter", "trained", "vaccinated",
        "rescue", "active", "gentle", "healthy", "needs", "home", "sweet", "loving",
    ]
    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        rescuer = f"S{int(rng.integers(0, n_rescuers))}"
        species = int(rng.integers(1, 3))
        age = float(rng.choice([0, 1, 2, 3, 6, 12, 24, 48, 96]))
        vac = int(rng.integers(1, 4))
        dew = int(rng.integers(1, 4))
        ste = int(rng.integers(1, 4))
        health = int(rng.choice([1, 1, 2, 3]))
        state = int(rng.choice([41326, 41401, 41326, 41401, 41336, 41408]))
        photos = int(rng.integers(0, 6))
        has_desc = rng.random() < 0.85
        description = (
            " ".join(rng.choice(vocabulary, size=int(rng.integers(3, 12)))) if has_desc else ""
        )
        uncertain = int(vac == 3 or dew == 3 or ste == 3 or health == 3)
        outside = int(state not in (41326, 41401))
        logit = -1.0 + 1.1 * uncertain + 0.35 * (age >= 36) + 0.5 * (not has_desc) + 0.4 * (photos == 0) + 0.3 * outside
        stalled = bool(rng.random() < 1.0 / (1.0 + np.exp(-logit)))
        rows.append(
            {
                "PetID": f"SMOKE{i:05d}",
                "Name": "" if rng.random() < 0.1 else f"Pet{i}",
                "AdoptionSpeed": 4 if stalled else int(rng.integers(0, 4)),
                "Type": species,
                "Age": age,
                "Breed1": int(rng.integers(1, 30)),
                "Gender": int(rng.integers(1, 4)),
                "Color1": int(rng.integers(1, 6)),
                "Color2": int(rng.integers(0, 4)),
                "Color3": 0,
                "MaturitySize": int(rng.integers(1, 5)),
                "FurLength": int(rng.integers(1, 4)),
                "Vaccinated": vac,
                "Dewormed": dew,
                "Sterilized": ste,
                "Health": health,
                "Quantity": int(rng.integers(1, 5)),
                "Fee": int(rng.choice([0, 0, 0, 50, 100, 300, 3000])),
                "State": state,
                "RescuerID": rescuer,
                "VideoAmt": int(rng.integers(0, 2)),
                "PhotoAmt": photos,
                "Description": description,
            }
        )
    return pd.DataFrame(rows)


def top_k_precision(y_true: np.ndarray, proba: np.ndarray, fraction: float) -> float:
    k = max(int(round(len(y_true) * fraction)), 1)
    order = np.argsort(-np.asarray(proba), kind="mergesort")[:k]
    return float(np.asarray(y_true)[order].mean())


def classification_metrics(y_true, proba) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype="float64")
    base = float(y.mean())
    p05 = top_k_precision(y, p, 0.05)
    p10 = top_k_precision(y, p, 0.10)
    p20 = top_k_precision(y, p, 0.20)
    return {
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "precision_top05": p05,
        "lift_top05": p05 / base if base else float("nan"),
        "precision_top10": p10,
        "lift_top10": p10 / base if base else float("nan"),
        "precision_top20": p20,
        "lift_top20": p20 / base if base else float("nan"),
        "positive_rate": base,
    }


def build_estimator(variant: str, params: dict[str, Any]):
    if variant == "logreg_numeric":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        )
    if variant == "text_only":
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=3,
                        max_features=params.get("max_text_features", 20000),
                        sublinear_tf=True,
                        strip_accents="unicode",
                    ),
                ),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        )
    if variant == "B_listing_features":
        return PetFinderRiskModel(use_text=False, use_rescuer_history=False, **params)
    if variant == "C_blend_90":
        return PetFinderRiskModel(use_text=True, use_rescuer_history=False, **params)
    if variant == "D_rescuer_history":
        return PetFinderRiskModel(use_text=True, use_rescuer_history=True, **params)
    raise ValueError(f"unknown variant: {variant}")


def fit_predict_fold(variant: str, train_df: pd.DataFrame, y_train: np.ndarray,
                     valid_df: pd.DataFrame, params: dict[str, Any]) -> np.ndarray:
    """Fit one variant on the fold-train rows and score the fold-validation rows."""
    est = build_estimator(variant, params)
    if variant == "logreg_numeric":
        est.fit(build_features(train_df, None), y_train)
        return est.predict_proba(build_features(valid_df, None))[:, 1]
    if variant == "text_only":
        # vectorizer fitted on the fold-train descriptions only
        est.fit(build_description_corpus(train_df), y_train)
        return est.predict_proba(build_description_corpus(valid_df))[:, 1]
    # PetFinderRiskModel fits the TF-IDF vocabulary, the text head, the early-stopping
    # probe and the rescuer table inside itself, on the fold-train rows only.
    est.fit(train_df, y_train)
    return est.predict_proba(valid_df)[:, 1]


COLD_START = "cold_start"
WARM_HISTORY = "warm_history"
PROTOCOLS: tuple[str, ...] = (COLD_START, WARM_HISTORY)
PROTOCOL_NOTES: dict[str, str] = {
    COLD_START: (
        "PRIMARY. GroupKFold grouped by RescuerID: no rescuer is shared between train and "
        "validation, so every scored listing comes from an unseen rescuer and rescuer history "
        "is constant (cold-start value 1) at validation. No rescuer_total_posts variant is "
        "trained here. This is what a brand-new rescuer looks like in production."
    ),
    WARM_HISTORY: (
        "SECONDARY / OPTIMISTIC. StratifiedKFold on rows: the same rescuer can appear in train "
        "and validation, so rescuer_total_posts is informative. Useful only to quantify the value "
        "of rescuer history; it overstates production performance because most rescuers are new."
    ),
}
# The PRIMARY protocol never sees rescuer history (constant = 1 under GroupKFold by
# RescuerID), so the rescuer-history variant only exists in the optimistic protocol.
PROTOCOL_VARIANTS: dict[str, tuple[str, ...]] = {
    COLD_START: tuple(v for v in VARIANTS if v != "D_rescuer_history"),
    WARM_HISTORY: VARIANTS,
}
# Only the PetFinderRiskModel variants implement the DataFrame contract core/scoring.py
# needs (listing_frame / contributions), so only they can be exported as the artifact.
EXPORTABLE_VARIANTS: tuple[str, ...] = ("B_listing_features", "C_blend_90")


def run_cv(df: pd.DataFrame, y: np.ndarray, variant: str, n_splits: int,
           params: dict[str, Any], protocol: str = COLD_START) -> dict[str, Any]:
    if protocol == COLD_START:
        splitter = GroupKFold(n_splits=n_splits).split(
            df, y, df["RescuerID"].astype(str).to_numpy()
        )
    elif protocol == WARM_HISTORY:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(df, y)
    else:
        raise ValueError(f"unknown protocol: {protocol}")

    oof = np.zeros(len(df), dtype="float64")
    cold_start = np.zeros(len(df), dtype=bool)
    fold_rescuer_posts = np.zeros(len(df), dtype="int64")
    fold_aucs: list[float] = []
    for tr, va in splitter:
        train_df = df.iloc[tr]
        valid_df = df.iloc[va]
        proba = fit_predict_fold(variant, train_df, y[tr], valid_df, params)
        oof[va] = proba
        # rescuer history as *this fold* could see it, and whether the rescuer was unseen
        counts = rescuer_counts_from(train_df)
        valid_ids = valid_df["RescuerID"].astype(str).to_numpy()
        fold_rescuer_posts[va] = [int(counts.get(rid, 0)) for rid in valid_ids]
        cold_start[va] = fold_rescuer_posts[va] == 0
        fold_aucs.append(float(roc_auc_score(y[va], proba)))
    return {
        "variant": variant,
        "protocol": protocol,
        "oof": oof,
        "cold_start": cold_start,
        "fold_rescuer_posts": fold_rescuer_posts,
        "fold_aucs": fold_aucs,
        "metrics": classification_metrics(y, oof),
    }


def reliability_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted probability vs. observed stall rate per probability bin."""
    y = np.asarray(y_true).astype(float)
    p = np.asarray(proba, dtype="float64")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    slot = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = slot == b
        if mask.any():
            rows.append(
                {
                    "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
                    "n": int(mask.sum()),
                    "mean_predicted": float(p[mask].mean()),
                    "observed_stalled": float(y[mask].mean()),
                }
            )
    return pd.DataFrame(rows)


def error_analysis(df: pd.DataFrame, y: np.ndarray, oof: np.ndarray,
                   fold_rescuer_posts: np.ndarray) -> dict[str, dict[str, Any]]:
    """OOF behaviour by species, by Klang Valley vs. others, and by rescuer history.

    With ``GroupKFold`` grouped by ``RescuerID`` every validation rescuer is unseen
    by construction, so "rescuer seen in fold-train" is always empty.  The useful
    cut is the history a rescuer would have in production: a rescuer with <=1 known
    listing (the 50.8% micro-rescuer share documented in the brief) vs. >=2.
    """
    tab = build_features(df, None)
    species = df["Type"].map(lambda v: {1: "Dog", 2: "Cat"}.get(int(pd.to_numeric(v, errors="coerce") or 0), "Unknown"))
    region = np.where(tab["is_klang_valley"].to_numpy() > 0.5, "Klang Valley", "Other/unknown")
    posts = np.asarray(fold_rescuer_posts, dtype="int64")

    age = pd.to_numeric(df.get("Age"), errors="coerce").where(lambda s: s >= 0)
    age_group = pd.Series("unknown", index=df.index, dtype="object")
    age_group = age_group.mask(age.notna() & (age < 3), "0-2 months")
    age_group = age_group.mask(age.notna() & (age >= 3) & (age < 12), "3-11 months")
    age_group = age_group.mask(age.notna() & (age >= 12) & (age < 36), "12-35 months")
    age_group = age_group.mask(age.notna() & (age >= 36) & (age < 72), "36-71 months")
    age_group = age_group.mask(age.notna() & (age >= 72), "72+ months")
    sterilized_raw = pd.to_numeric(df.get("Sterilized"), errors="coerce")
    sterilized = (
        sterilized_raw.where(sterilized_raw.isin([1, 2, 3]))
        .map({1.0: "1 - Yes", 2.0: "2 - No", 3.0: "3 - Not sure"})
        .fillna("unknown")
    )

    def summarise(mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        yt = y[mask]
        pp = oof[mask]
        out: dict[str, Any] = {
            "n": n,
            "observed_stalled_rate": float(yt.mean()),
            "mean_predicted": float(pp.mean()),
        }
        out["auc"] = float(roc_auc_score(yt, pp)) if 0 < yt.sum() < n else None
        out["precision_top10"] = top_k_precision(yt, pp, 0.10)
        return out

    analysis: dict[str, dict[str, Any]] = {
        "by_species": {},
        "by_region": {},
        "by_age_band": {},
        "by_sterilized": {},
        "by_rescuer_history": {},
    }
    for name, mask in ((k, (species == k).to_numpy()) for k in ("Dog", "Cat")):
        analysis["by_species"][name] = summarise(mask)
    for name in ("Klang Valley", "Other/unknown"):
        analysis["by_region"][name] = summarise(region == name)
    for name in ("0-2 months", "3-11 months", "12-35 months", "36-71 months", "72+ months", "unknown"):
        analysis["by_age_band"][name] = summarise((age_group == name).to_numpy())
    for name in ("1 - Yes", "2 - No", "3 - Not sure", "unknown"):
        analysis["by_sterilized"][name] = summarise((sterilized == name).to_numpy())
    analysis["by_rescuer_history"]["known_posts_le_1"] = summarise(posts <= 1)
    analysis["by_rescuer_history"]["known_posts_ge_2"] = summarise(posts >= 2)
    analysis["by_rescuer_history"]["unseen_in_fold_train"] = summarise(posts == 0)
    return analysis


def cross_fitted_calibration(
    probabilities: np.ndarray,
    y: np.ndarray,
    method: str = "platt",
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Out-of-fold calibration: each fold's calibrator is fitted on the OOF scores of
    the other folds only, so the calibrated OOF vector keeps zero second-level
    leakage.  The calibrator exported in the artifact is refitted on the full OOF
    vector afterwards (documented limitation).

    ``method`` is ``"platt"`` (the shipped choice: a strictly monotone sigmoid on the
    log-odds, which preserves the ranking) or ``"isotonic"`` (kept for comparison).
    """
    if method == "platt":
        factory = PlattCalibrator
    elif method == "isotonic":
        factory = IsotonicCalibrator
    else:
        raise ValueError(f"unknown calibration method: {method}")
    p = np.asarray(probabilities, dtype="float64")
    y_arr = np.asarray(y).astype(int)
    calibrated = np.zeros_like(p)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr, va in splitter.split(p.reshape(-1, 1), y_arr):
        fold_calibrator = factory().fit(p[tr], y_arr[tr])
        calibrated[va] = fold_calibrator.transform(p[va])
    return calibrated


# Numbers already measured for the Kaggle train.csv and recorded in PROJECT_BRIEF.md.
# These are an OLD OPTIMISTIC REFERENCE, not the result of the shipped artifact: the
# shipped model (C_blend_90, PRIMARY cold_start protocol) reaches AUC 0.7541 /
# Top-10% 0.658 -> see TRAIN_REPORT.md, and core/batch_sim.py::VERIFIED_TOP10_PRECISION
# carries 0.658 so the app never quotes 0.676 for it.
# Caveat kept on purpose: the brief attributes variants 3-5 to a GroupKFold split by
# RescuerID, but variant 5 beats variant 4 there, which a strict by-rescuer split cannot
# produce (validation rescuers are always unseen, so rescuer_total_posts is constant at
# inference).  This script therefore reports the PRIMARY cold_start protocol and a
# separate, clearly-labelled warm_history protocol, and never blends the two.
BRIEF_REFERENCE: dict[str, dict[str, float]] = {
    "logreg_numeric": {"auc": 0.6237, "pr_auc": 0.3744, "brier": 0.1947, "precision_top10": 0.424},
    "text_only": {"auc": 0.6284, "pr_auc": 0.3715, "brier": 0.1948, "precision_top10": 0.416},
    "lgbm_tabular": {"auc": 0.7525, "pr_auc": 0.5370, "brier": 0.1683, "precision_top10": 0.650},
    "lgbm_text": {"auc": 0.7562, "pr_auc": 0.5431, "brier": 0.1674, "precision_top10": 0.659},
    "lgbm_text_rescuer": {"auc": 0.7758, "pr_auc": 0.5637, "brier": 0.1625, "precision_top10": 0.676},
}


def build_prediction_examples(
    bundle: dict[str, Any],
    final_model: PetFinderRiskModel,
    calibrator: PlattCalibrator,
    df: pd.DataFrame,
    y: np.ndarray,
    n_examples: int = 3,
) -> list[dict[str, Any]]:
    """Three REAL ``train.csv`` rows scored by the exported artifact, with the
    exact LightGBM ``pred_contrib=True`` factors behind each score.

    Rows are picked deterministically by the exported model's calibrated
    probability (highest / median / lowest), so the examples cover a high-risk,
    a middle and a low-risk listing.  They are in-sample illustrations of the
    explanation layer, never validation metrics.
    """
    from core.scoring import score_animal  # local import: scoring reuses core.features

    raw = np.asarray(final_model.predict_proba(df)[:, 1], dtype="float64")
    calibrated = calibrator.transform(raw)
    order = np.argsort(calibrated, kind="mergesort")
    picks = [int(order[-1]), int(order[len(order) // 2]), int(order[0])][:n_examples]
    listing_fields = (
        "PetID", "Type", "Age", "Gender", "MaturitySize", "FurLength", "Vaccinated",
        "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt",
        "PhotoAmt", "Name", "Description", "RescuerID",
    )
    examples: list[dict[str, Any]] = []
    for position in picks:
        row = df.iloc[position]
        result = score_animal(row.to_dict(), model=bundle)
        parts = final_model.predict_parts(df.iloc[[position]])
        text_head = parts["text"]
        listing: dict[str, Any] = {}
        for field in listing_fields:
            if field not in row.index:
                continue
            value = row[field]
            if field == "Description" and isinstance(value, str) and len(value) > 240:
                value = value[:240] + "..."
            if isinstance(value, (np.integer, np.floating)):
                value = value.item()
            if pd.isna(value):
                value = None
            listing[field] = value
        pet_id = str(row.get("PetID", f"row-{position}"))
        listing.setdefault("PetID", pet_id)
        examples.append(
            {
                "row_index": position,
                "pet_id": pet_id,
                "true_adoption_speed": int(row["AdoptionSpeed"]),
                "true_stalled": bool(y[position]),
                "listing": listing,
                "risk_probability": result["risk_probability"],
                "risk_probability_calibrated": result["risk_probability_calibrated"],
                # the two heads behind risk_probability: 0.90 * lightgbm + 0.10 * text
                "lightgbm_probability": float(parts["lightgbm"][0]),
                "text_probability": None if text_head is None else float(text_head[0]),
                "text_weight": float(parts["text_weight"]),
                "priority_key": result["priority_key"],
                "priority_label": result["priority_label"],
                "model_source": result["model_source"],
                "factor_source": result["factor_source"],
                "top_factors": result["top_factors"],
                "top_reasons": result["top_reasons"],
            }
        )
    return examples


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the PetFinder.my stall-risk model.")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "train.csv",
                        help="Kaggle train.csv (not redistributed in this repo)")
    parser.add_argument("--out", type=Path, default=None,
                        help="artifact path (default artifacts/model.joblib; artifacts/smoke_model.joblib with --smoke)")
    parser.add_argument("--metrics-out", type=Path, default=None,
                        help="metrics JSON path (default artifacts/metrics.json; artifacts/smoke_metrics.json with --smoke)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--smoke", action="store_true",
                        help="run on a tiny SYNTHETIC dataset to validate the pipeline (never a result)")
    return parser.parse_args(argv)


def _print_results(results: dict[str, dict[str, dict[str, Any]]]) -> None:
    for protocol in PROTOCOLS:
        print(f"\nProtocol: {protocol} -- {PROTOCOL_NOTES[protocol]}")
        print(
            "| variant              |   AUC  | PR-AUC | Brier  | Top5% (lift)  | "
            "Top10% (lift) | Top20% (lift) |"
        )
        print(
            "|----------------------|--------|--------|--------|---------------|"
            "---------------|---------------|"
        )
        for name in PROTOCOL_VARIANTS[protocol]:
            m = results[protocol][name]["metrics"]
            print(
                f"| {name:<20} | {m['auc']:.4f} | {m['pr_auc']:.4f} | {m['brier']:.4f} | "
                f"{m['precision_top05']:.1%} ({m['lift_top05']:.2f}x) | "
                f"{m['precision_top10']:.1%} ({m['lift_top10']:.2f}x) | "
                f"{m['precision_top20']:.1%} ({m['lift_top20']:.2f}x) |"
            )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.smoke:
        df = make_smoke_dataset()
        source = "SYNTHETIC smoke data (make_smoke_dataset) -- metrics are meaningless as a result"
        params = {
            "max_text_features": 2000, "n_estimators": 40, "learning_rate": 0.1,
            "num_leaves": 15, "min_child_samples": 5, "text_weight": 0.10,
            "early_stopping_rounds": 20, "inner_folds": 2, "n_jobs": 1,
        }
        n_splits = min(args.folds, 3)
        print("!! SMOKE MODE: SYNTHETIC DATA. The pipeline is validated; the numbers are NOT a result.")
    else:
        if not args.data.exists():
            print(f"Dataset not found at {args.data}. Place the Kaggle train.csv in data/ "
                  "(data/ is git-ignored) or run with --smoke to validate the pipeline only.")
            return 2
        df = load_dataset(args.data)
        source = str(args.data)
        # C_blend_90 of reports/ablation_upgrade.md: regularised LightGBM + 10% text head,
        # trees chosen by early stopping on an inner 3-fold GroupKFold over the rescuers.
        params = {
            "max_text_features": 20000, "n_estimators": 4000, "learning_rate": 0.02,
            "num_leaves": 15, "min_child_samples": 40, "subsample": 0.8,
            "colsample_bytree": 0.8, "reg_lambda": 1.0, "text_weight": 0.10,
            "early_stopping_rounds": 100, "inner_folds": 3, "n_jobs": -1,
        }
        n_splits = args.folds

    if args.out is None:
        args.out = REPO_ROOT / "artifacts" / ("smoke_model.joblib" if args.smoke else "model.joblib")
    if args.metrics_out is None:
        args.metrics_out = REPO_ROOT / "artifacts" / ("smoke_metrics.json" if args.smoke else "metrics.json")

    y = target_from(df).to_numpy()
    print(f"rows={len(df):,} | groups(RescuerID)={df['RescuerID'].nunique():,} | "
          f"positive rate (AdoptionSpeed==4)={y.mean():.1%} | folds={n_splits}")

    results: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in PROTOCOLS}
    for protocol in PROTOCOLS:
        for variant in PROTOCOL_VARIANTS[protocol]:
            res = run_cv(df, y, variant, n_splits, params, protocol)
            results[protocol][variant] = res
            m = res["metrics"]
            print(f"  done {protocol:<12} {variant:<20} OOF AUC={m['auc']:.4f} "
                  f"(fold AUC min={min(res['fold_aucs']):.4f}, max={max(res['fold_aucs']):.4f})")
    _print_results(results)

    # The exportable artifact must implement the DataFrame contract used by core/scoring.py,
    # and it is chosen on the PRIMARY (cold-start) protocol.  That protocol has no
    # rescuer_total_posts variant: under GroupKFold by RescuerID the feature is constant 1.
    cold_start_models = [v for v in PROTOCOL_VARIANTS[COLD_START] if v in EXPORTABLE_VARIANTS]
    best_lgbm = max(cold_start_models, key=lambda v: results[COLD_START][v]["metrics"]["auc"])
    best_oof = results[COLD_START][best_lgbm]["oof"]
    print(f"\nBest exported variant: {best_lgbm} (selected on the {COLD_START} protocol)")

    # Cross-fitted Platt calibration on the OOF scores: each fold's calibrator only sees
    # the other folds, so the calibration table keeps zero second-level leakage.  The
    # calibrator exported in the artifact is refitted on the full OOF vector afterwards.
    calibrated_oof = cross_fitted_calibration(best_oof, y, method="platt", n_splits=n_splits)
    calibrator = PlattCalibrator().fit(best_oof, y)
    brier_before = float(brier_score_loss(y, best_oof))
    brier_after = float(brier_score_loss(y, calibrated_oof))
    reliability_before = reliability_table(y, best_oof)
    reliability_after = reliability_table(y, calibrated_oof)
    calibrated_metrics = classification_metrics(y, calibrated_oof)
    print(f"Calibration (cross-fitted Platt on {COLD_START} OOF): "
          f"Brier {brier_before:.4f} -> {brier_after:.4f}  "
          f"(a={calibrator.a_:.4f}, b={calibrator.b_:+.4f})")
    print(reliability_after.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    analysis_by_protocol = {
        protocol: error_analysis(
            df, y, results[protocol][best_lgbm]["oof"],
            results[protocol][best_lgbm]["fold_rescuer_posts"],
        )
        for protocol in PROTOCOLS
    }
    print("\nError analysis (OOF):")
    for protocol in PROTOCOLS:
        print(f"  [{protocol}]")
        for group, values in analysis_by_protocol[protocol].items():
            print(f"    {group}:")
            for name, sub in values.items():
                auc = sub.get("auc")
                auc_txt = f"{auc:.4f}" if isinstance(auc, float) else "n/a"
                print(f"      {name:<22} n={sub.get('n', 0):<6} "
                      f"observed={sub.get('observed_stalled_rate', float('nan')):.1%} "
                      f"mean_pred={sub.get('mean_predicted', float('nan')):.3f} AUC={auc_txt}")

    final_model = build_estimator(best_lgbm, params).fit(df, y)
    sanity = final_model.predict_proba(df.head(20))[:, 1]
    if not np.all(np.isfinite(sanity)) or sanity.min() < 0 or sanity.max() > 1:
        raise RuntimeError("Final model produced invalid probabilities")

    from core.scoring import ASSUMED_GUARDRAILS, PRIORITY_BANDS  # local import: policy snapshot only

    trained_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    bundle = {
        "model": final_model,
        "calibrator": calibrator,
        "best_variant": best_lgbm,
        "artifact_path": portable_path(args.out),
        "label": TARGET_NAME,
        "protocol": (
            f"n_splits={n_splits}; the TF-IDF vocabulary, the text head, the early-stopping "
            "probe, the LightGBM trees and rescuer_total_posts are all fitted inside each fold "
            "(cold start = 1); reported WITH and WITHOUT rescuer_total_posts under two labelled "
            f"protocols: {COLD_START} (primary, GroupKFold by RescuerID) and {WARM_HISTORY} "
            "(secondary, optimistic). Artifact selected on the primary protocol. Recipe: the "
            "regularised LightGBM in the 49-column listing matrix blended with the in-fold "
            "TF-IDF + LogisticRegression head on Description (see reports/ablation_upgrade.md)."
        ),
        "protocols": dict(PROTOCOL_NOTES),
        "metrics": {
            p: {v: results[p][v]["metrics"] for v in PROTOCOL_VARIANTS[p]} for p in PROTOCOLS
        },
        "fold_aucs": {
            p: {v: results[p][v]["fold_aucs"] for v in PROTOCOL_VARIANTS[p]} for p in PROTOCOLS
        },
        "calibration": {
            "protocol": COLD_START,
            "method": "platt",
            "fit": (
                "cross-fitted on the OOF scores for the reported table (each fold's calibrator "
                "fitted on the other folds); the exported calibrator is refitted on the full OOF "
                "vector of the primary model"
            ),
            "params": {"a": calibrator.a_, "b": calibrator.b_},
            "brier_before": brier_before,
            "brier_after": brier_after,
            "calibrated_metrics": calibrated_metrics,
        },
        "error_analysis": analysis_by_protocol,
        "reliability": {
            "uncalibrated": reliability_before.to_dict("records"),
            "calibrated": reliability_after.to_dict("records"),
        },
        "data": {
            "rows": int(len(df)),
            "rescuers": int(df["RescuerID"].nunique()),
            "positive_rate": float(y.mean()),
            "source": source,
            "is_synthetic_smoke": bool(args.smoke),
        },
        "policy_snapshot": {
            "priority_bands": [dict(b) for b in PRIORITY_BANDS],
            "assumed_guardrails": dict(ASSUMED_GUARDRAILS),
        },
        "library_versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "trained_at": trained_at,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out, compress=3)

    # Real listings + their native LightGBM pred_contrib factors, from the exported artifact.
    examples = build_prediction_examples(bundle, final_model, calibrator, df, y)
    print("\nExample listings (in-sample, real rows) with pred_contrib factors:")
    for example in examples:
        factors = example["top_factors"] or {}
        text_p = example["text_probability"]
        text_txt = "n/a" if text_p is None else f"{text_p:.3f}"
        print(f"  {example['pet_id']} (row {example['row_index']}): "
              f"raw p={example['risk_probability']:.3f} "
              f"(lgbm={example['lightgbm_probability']:.3f} text={text_txt} "
              f"w={example['text_weight']:.2f}) "
              f"calibrated p={example['risk_probability_calibrated']:.3f} "
              f"priority={example['priority_key']} factor_source={example['factor_source']} "
              f"margin={factors.get('predicted_margin', float('nan')):.3f} "
              f"(bias={factors.get('bias', float('nan')):.3f})")
        for factor in factors.get("positive", []) + factors.get("negative", []):
            print(f"      {factor['contribution']:+.3f}  {factor['label']} "
                  f"({factor['feature']}={factor['value']})")

    metrics_payload = {
        "trained_at": trained_at,
        "smoke": bool(args.smoke),
        "best_variant": best_lgbm,
        "selected_protocol": COLD_START,
        "artifact": portable_path(args.out),
        "protocols": bundle["protocols"],
        "variants": bundle["metrics"],
        "fold_aucs": bundle["fold_aucs"],
        "calibration": bundle["calibration"],
        "reliability": bundle["reliability"],
        "error_analysis": analysis_by_protocol,
        "examples": examples,
        "data": bundle["data"],
        "brief_reference": BRIEF_REFERENCE,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics_payload, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved artifact: {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")
    print(f"Saved metrics:  {args.metrics_out}")
    print(f"Variant: {best_lgbm} | trees={getattr(final_model, 'best_iteration_', 'n/a')} "
          f"| text_weight={getattr(final_model, 'text_weight_', 0.0):.2f}")
    if not args.smoke:
        print("Note: PROJECT_BRIEF.md attributes its variants 3-5 to GroupKFold by RescuerID, but its "
              "variant 5 (with rescuer_total_posts) beats variant 4, which a strict by-rescuer split "
              "cannot produce. Compare cold_start against cold_start and warm_history against "
              "warm_history; never mix them. Small differences from the reference are expected "
              "(LightGBM sampling, library versions).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
