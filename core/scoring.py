"""Inference layer: load ``artifacts/model.joblib`` (if present) and score a listing.

What is real here
-----------------
* The probability ``P(AdoptionSpeed == 4)`` (>100 days without adoption) comes
  from the shipped ``C_blend_90`` model trained by ``notebooks/train_model.py``
  on the public Kaggle data (14,993 rows): 0.90 x regularised LightGBM on the
  49-column listing matrix + 0.10 x a TF-IDF ``LogisticRegression`` on
  ``Description``, then a cross-fitted Platt calibration.
* The priority bands are a *tunable policy*, not a learned quantity: they map a
  probability to a subsidy action.
* If no artifact exists yet, ``score_animal`` falls back to a hand-set,
  explicitly labelled heuristic.  It is NOT a trained model and must never be
  quoted as a result.
* The micro-rescuer guardrails are anti-abuse *rules*, every threshold is
  ASSUMED (see ``ASSUMED_GUARDRAILS``) and must be validated with real
  operators before launch.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from core.features import (
    FEATURE_COLUMNS,
    FURLENGTH_LABELS,
    GENDER_LABELS,
    HEALTH_LABELS,
    MATURITY_LABELS,
    build_features,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "artifacts" / "model.joblib"

# --- verified base rate of the target in the Kaggle training data (28.0%) -----
BASE_RATE = 0.28

# --- priority bands: policy thresholds, re-tune on the final OOF curve --------
PRIORITY_BANDS: tuple[dict[str, Any], ...] = (
    {
        "key": "P1",
        "min_probability": 0.55,
        "label": "P1 - Priority 1",
        "voucher_action": "Offer a 100% subsidised sterilisation/vaccination voucher slot.",
    },
    {
        "key": "P2",
        "min_probability": 0.35,
        "label": "P2 - Priority 2",
        "voucher_action": "Offer a partially subsidised voucher slot if the batch has spare slots.",
    },
    {
        "key": "P3",
        "min_probability": 0.0,
        "label": "P3 - Standard",
        "voucher_action": "No subsidy: the listing only gets the standard tutor-paid group-buy slot.",
    },
)

# --- ASSUMED anti-abuse guardrails for micro-rescuer subsidies ----------------
# None of these numbers was measured.  They are conservative starting values to
# be calibrated with partner shelters; the defaults are exposed to the UI.
ASSUMED_GUARDRAILS: dict[str, float] = {
    "min_account_age_days": 30,
    "max_active_listings": 50,
    "max_subsidised_vouchers_per_month": 2,
    "max_accounts_per_device": 3,
    "min_completed_handovers": 1,
}

VALID_TYPE_VALUES = {1: 1, 2: 2, "1": 1, "2": 2, "dog": 1, "cat": 2}
VALID_CODES = {
    "Gender": {1, 2, 3},
    "MaturitySize": {1, 2, 3, 4},
    "FurLength": {1, 2, 3},
    "Vaccinated": {1, 2, 3},
    "Dewormed": {1, 2, 3},
    "Sterilized": {1, 2, 3},
    "Health": {1, 2, 3},
}
# Only Selangor (41326) and Kuala Lumpur (41401) are verified as Klang Valley in
# PROJECT_BRIEF.md (together 83.7% of rows).  Any other state code is simply
# "not Klang Valley" -- no fabricated list of the remaining codes.

# --- readable names for the LightGBM pred_contrib factors ---------------------
# One entry per column of ``core.features.FEATURE_COLUMNS``; TF-IDF terms are
# labelled dynamically as ``Text: '<term>'``.  These are plain labels of the
# model inputs, not business assumptions.
FEATURE_LABELS: dict[str, str] = {
    "type_code": "Species code (1 dog / 2 cat)",
    "is_dog": "Species is dog",
    "is_cat": "Species is cat",
    "age_months": "Age in months",
    "age_log1p": "Age (log1p months)",
    "age_is_zero": "Newborn (age 0)",
    "age_band": "Age band (0<3m .. 4=6y+)",
    "fee_myr": "Adoption fee (RM, capped at 1,000)",
    "fee_log1p": "Adoption fee (log1p RM)",
    "fee_is_free": "Adoption fee is RM 0",
    "fee_is_capped": "Fee above RM 1,000 (capped)",
    "fee_missing": "Fee missing",
    "quantity": "Litter size (Quantity)",
    "quantity_log1p": "Litter size (log1p)",
    "photo_amt": "Number of photos",
    "photo_log1p": "Photos (log1p)",
    "photo_is_zero": "No photo attached",
    "video_amt": "Number of videos",
    "video_is_zero": "No video attached",
    "gender_code": "Gender code",
    "maturity_code": "Maturity size code",
    "furlength_code": "Fur length code",
    "n_colors": "Number of colours listed",
    "vaccinated_code": "Vaccinated (1 yes / 2 no / 3 not sure)",
    "dewormed_code": "Dewormed (1 yes / 2 no / 3 not sure)",
    "sterilized_code": "Sterilized (1 yes / 2 no / 3 not sure)",
    "health_code": "Health (1 healthy / 2 minor / 3 serious)",
    "medical_uncertain": "Medical status unconfirmed (code 3 or missing)",
    "sterilized_is_no": "Not sterilised (code 2)",
    "sterilized_unknown": "Sterilisation unknown (code 3)",
    "health_serious": "Serious injury reported (code 3)",
    "state_code": "State code",
    "is_klang_valley": "In Klang Valley (Selangor / KL)",
    "state_missing": "State missing",
    "rescuer_total_posts": "Rescuer total listings (cold start = 1)",
    "rescuer_cold_start": "Rescuer is cold start (<=1 listing)",
    "desc_len": "Description length (chars)",
    "desc_words": "Description word count",
    "desc_is_empty": "Description is empty",
    "name_is_empty": "Pet name is empty",
    # --- 49-column listing matrix: listing extras + native categoricals ------
    "photo_per_pet": "Photos per animal in the litter",
    "desc_upper_ratio": "Share of capital letters in the description",
    "desc_exclam_count": "Count of '!' in the description",
    "has_name": "Listing has a pet name",
    "has_desc": "Listing has a description",
    "breed1_is_307": "Breed1 code 307 (Mixed Breed in breed_labels.csv)",
    "cat_breed1": "Breed1 code (categorical)",
    "cat_breed2": "Breed2 code (categorical)",
    "cat_state": "State code (categorical)",
}


def _as_number(value: Any) -> float | None:
    """Best-effort numeric coercion. Returns None when the value is unusable."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def validate_record(record: Mapping[str, Any]) -> list[str]:
    """Hard errors that block scoring.

    Accepts the Kaggle integer codes (``Type=1``) and the English labels used by
    the web form (``Type='Dog'``).  Returns an empty list when the record can be
    scored.
    """
    if not isinstance(record, Mapping):
        return ["Record must be a mapping (dict) of listing fields, e.g. {'Type': 'Dog', 'Age': 6}."]

    errors: list[str] = []

    raw_type = record.get("Type")
    if _is_blank(raw_type):
        errors.append("Type is required: 'Dog' (1) or 'Cat' (2).")
    else:
        key = raw_type if isinstance(raw_type, int) and not isinstance(raw_type, bool) else str(raw_type).strip().lower()
        if key not in VALID_TYPE_VALUES:
            errors.append(f"Type={raw_type!r} is not supported. Use 'Dog'/1 or 'Cat'/2.")

    raw_age = record.get("Age")
    age = _as_number(raw_age)
    if _is_blank(raw_age):
        errors.append("Age is required and must be a number of months (0 is allowed for newborns).")
    elif age is None:
        errors.append(f"Age={raw_age!r} is not numeric.")
    elif age < 0:
        errors.append(f"Age={age:g} is negative: age must be between 0 and 255 months.")

    for field, minimum in (("Fee", 0.0), ("Quantity", 1.0), ("PhotoAmt", 0.0), ("VideoAmt", 0.0)):
        raw = record.get(field)
        if _is_blank(raw):
            continue
        value = _as_number(raw)
        if value is None:
            errors.append(f"{field}={raw!r} is not numeric.")
        elif value < minimum:
            errors.append(f"{field}={value:g} is below the minimum of {minimum:g}.")

    raw_state = record.get("State")
    if not _is_blank(raw_state) and _as_number(raw_state) is None:
        errors.append(f"State={raw_state!r} is not numeric: use the Kaggle state code (e.g. 41326 Selangor).")

    label_maps = {
        "Gender": GENDER_LABELS,
        "MaturitySize": MATURITY_LABELS,
        "FurLength": FURLENGTH_LABELS,
        "Health": HEALTH_LABELS,
    }
    for field, valid in VALID_CODES.items():
        raw = record.get(field)
        if _is_blank(raw):
            continue
        code = _as_number(raw)
        if code is None:
            labels = label_maps.get(field, {})
            if str(raw).strip().lower() in labels:
                continue
            errors.append(f"{field}={raw!r} is invalid. Expected one of {sorted(valid)}.")
        elif int(code) not in valid or code != int(code):
            errors.append(f"{field}={raw!r} is invalid. Expected one of {sorted(valid)}.")
    return errors


def record_warnings(record: Mapping[str, Any]) -> list[str]:
    """Non-blocking notes about clipping / cold-start behaviour."""
    warnings: list[str] = []
    if not isinstance(record, Mapping):
        return warnings

    age = _as_number(record.get("Age"))
    if age == 0:
        warnings.append("Age 0 (newborn) is valid in the dataset and is kept as-is (age_is_zero=1).")
    if age is not None and age > 255:
        warnings.append(f"Age {age:g} months exceeds the dataset maximum of 255; clipped to 255.")
    fee = _as_number(record.get("Fee"))
    if fee is not None and fee > 1000:
        warnings.append(
            f"Fee RM {fee:,.0f} exceeds RM 1,000: only 44 of 14,993 listings are above RM 500 "
            "(max RM 3,000), so fee_myr is clipped to 1,000 (fee_is_capped=1)."
        )
    if _is_blank(record.get("Description")):
        warnings.append(
            "Description is empty: the text head (TF-IDF on Description) gets no tokens, so it "
            "returns its intercept only and the blend leans on LightGBM (desc_is_empty=1)."
        )
    if _is_blank(record.get("State")):
        warnings.append("State is missing: the listing is scored as outside the Klang Valley (state_code=-1).")
    if _is_blank(record.get("RescuerID")):
        warnings.append("RescuerID is missing: scored as a cold-start rescuer (rescuer_total_posts=1).")
    return warnings


def load_model(path: str | Path | None = None) -> dict[str, Any] | None:
    """Load ``artifacts/model.joblib`` if it exists, else return ``None``.

    The artifact is a plain ``joblib`` bundle written by
    ``notebooks/train_model.py``: ``{"model": PetFinderRiskModel, "calibrator":
    PlattCalibrator | IsotonicCalibrator | None, "metrics": dict, "trained_at":
    str, ...}``.
    A missing or unreadable artifact is never fatal: scoring falls back to the
    labelled heuristic.
    """
    model_path = Path(path) if path is not None else DEFAULT_MODEL_PATH
    if not model_path.exists():
        return None
    try:
        bundle = joblib.load(model_path)
    except Exception:  # corrupt artifact / version mismatch must not crash the app
        return None
    if not isinstance(bundle, dict) or "model" not in bundle:
        return None
    bundle.setdefault("calibrator", None)
    bundle["artifact_path"] = str(model_path)
    return bundle


def priority_band(probability: float) -> dict[str, Any]:
    """Map a probability to a subsidy-priority band (policy, not learned)."""
    probability = float(probability)
    for band in PRIORITY_BANDS:
        if probability >= band["min_probability"]:
            return dict(band)
    return dict(PRIORITY_BANDS[-1])


# --- FALLBACK ONLY: hand-set odds multipliers, never fitted -------------------
# Used when no model artifact is present so the demo app still returns a
# number.  Magnitudes are illustrative and are NOT a result of the Kaggle
# training data; the directions follow the verified EDA in PROJECT_BRIEF.md
# (medical uncertainty and age signals dominate, sterilisation itself is not an
# adoption accelerator).
HEURISTIC_WEIGHTS: dict[str, float] = {
    "medical_uncertain": 0.45,
    "health_serious": 0.30,
    "desc_is_empty": 0.25,
    "photo_is_zero": 0.20,
    "fee_is_capped": 0.15,
    "outside_klang_valley": 0.20,
    "age_3_to_35_months": 0.20,
    "age_36_plus_months": 0.30,
    "rescuer_cold_start": 0.10,
}


def _heuristic_probability(tabular: pd.DataFrame) -> np.ndarray:
    """Labelled fallback: logistic prior around the 28.0% base rate."""
    logit0 = math.log(BASE_RATE / (1.0 - BASE_RATE))
    indicators = pd.DataFrame(index=tabular.index)
    indicators["medical_uncertain"] = tabular["medical_uncertain"]
    indicators["health_serious"] = tabular["health_serious"]
    indicators["desc_is_empty"] = tabular["desc_is_empty"]
    indicators["photo_is_zero"] = tabular["photo_is_zero"]
    indicators["fee_is_capped"] = tabular["fee_is_capped"]
    indicators["outside_klang_valley"] = (
        (tabular["is_klang_valley"] < 0.5) & (tabular["state_missing"] < 0.5)
    ).astype("float64")
    band = tabular["age_band"]
    indicators["age_3_to_35_months"] = band.isin([1.0, 2.0]).astype("float64")
    indicators["age_36_plus_months"] = (band >= 3.0).astype("float64")
    indicators["rescuer_cold_start"] = tabular["rescuer_cold_start"]
    weights = np.array([HEURISTIC_WEIGHTS[c] for c in indicators.columns], dtype="float64")
    logits = logit0 + indicators.to_numpy(dtype="float64") @ weights
    return 1.0 / (1.0 + np.exp(-logits))


def _explain_row(row: pd.Series) -> list[dict[str, Any]]:
    """Human-readable risk signals for one feature row (facts about the record)."""
    hits: list[dict[str, Any]] = []

    def add(signal: str, reason: str, strength: float) -> None:
        hits.append({"signal": signal, "reason": reason, "strength": strength})

    if row.get("medical_uncertain", 0) >= 0.5:
        add(
            "medical_uncertain",
            "Medical status unconfirmed (vaccination / deworming / sterilisation / health reported "
            "as 'not sure' or missing) - the documented medical-uncertainty signal.",
            HEURISTIC_WEIGHTS["medical_uncertain"],
        )
    if row.get("health_serious", 0) >= 0.5:
        add(
            "health_serious",
            "Health reported as serious injury (code 3): only 34 of 14,993 listings in the dataset.",
            HEURISTIC_WEIGHTS["health_serious"],
        )
    if row.get("desc_is_empty", 0) >= 0.5:
        add(
            "desc_is_empty",
            "No description text: the listing gives adopters nothing to read (13 listings in the "
            "dataset have a null Description).",
            HEURISTIC_WEIGHTS["desc_is_empty"],
        )
    if row.get("photo_is_zero", 0) >= 0.5:
        add("photo_is_zero", "No photo attached.", HEURISTIC_WEIGHTS["photo_is_zero"])
    if row.get("fee_is_capped", 0) >= 0.5:
        add(
            "fee_is_capped",
            "High adoption fee (above RM 1,000, the clipping bound): only 44 of 14,993 listings are "
            "above RM 500, so the fee feature is capped.",
            HEURISTIC_WEIGHTS["fee_is_capped"],
        )
    if row.get("is_klang_valley", 0) < 0.5 and row.get("state_missing", 0) < 0.5:
        add(
            "is_klang_valley",
            "Listing is outside the Klang Valley: 83.7% of the dataset comes from Selangor (41326) "
            "and Kuala Lumpur (41401).",
            HEURISTIC_WEIGHTS["outside_klang_valley"],
        )
    band = float(row.get("age_band", -1))
    if band in (1.0, 2.0):
        add(
            "age_band",
            "Juvenile/adult (3-35 months): age is the documented confounder interacting with "
            "sterilisation status, so the model weighs both together.",
            HEURISTIC_WEIGHTS["age_3_to_35_months"],
        )
    elif band >= 3.0:
        add(
            "age_band",
            "Older animal (36+ months): older listings wait longer once medical status is fixed.",
            HEURISTIC_WEIGHTS["age_36_plus_months"],
        )
    if row.get("rescuer_cold_start", 0) >= 0.5:
        add(
            "rescuer_total_posts",
            "Cold start: rescuer with 1 listing (1-5 listings covers 50.8% of the dataset), so the "
            "model has no posting history for this account.",
            HEURISTIC_WEIGHTS["rescuer_cold_start"],
        )
    if row.get("sterilized_is_no", 0) >= 0.5:
        hits.append(
            {
                "signal": "sterilized_code",
                "reason": "Not sterilised (code 2): in the dataset this cohort is younger (median 2-3 "
                "months) and stalls less; sterilisation itself is not an adoption accelerator.",
                "strength": 0.0,
            }
        )
    return hits


def _model_importance(bundle: dict[str, Any] | None) -> pd.Series:
    """Gain importance of the fitted model, cached on the bundle dict."""
    if not bundle:
        return pd.Series(dtype="float64")
    if "feature_importance" not in bundle:
        model = bundle.get("model")
        try:
            bundle["feature_importance"] = model.feature_importances()
        except Exception:
            bundle["feature_importance"] = pd.Series(dtype="float64")
    return bundle["feature_importance"]


def _factor_label(feature: str) -> str:
    if feature.startswith("tfidf::"):
        return f"Text: '{feature[len('tfidf::'):]}'"
    return FEATURE_LABELS.get(feature, feature)


def _factor_entry(feature: str, contribution: float, value: float | None) -> dict[str, Any]:
    return {
        "feature": feature,
        "label": _factor_label(feature),
        "value": None if value is None else float(value),
        "contribution": float(contribution),
        "direction": "increases_risk" if contribution > 0 else "decreases_risk",
    }


def _real_factors(
    bundle: dict[str, Any] | None,
    frame: pd.DataFrame,
    top_k: int = 5,
) -> dict[str, Any] | None:
    """Top real ``pred_contrib=True`` factors for the first row of ``frame``.

    Returns ``None`` when the loaded model cannot produce contributions (e.g.
    the heuristic fallback), so the caller can keep the labelled fallback path.
    Contributions are exact LightGBM SHAP values on the log-odds (margin) scale
    for the ``AdoptionSpeed == 4`` class, computed by the model itself.
    """
    model = (bundle or {}).get("model")
    if model is None or not hasattr(model, "contributions"):
        return None
    try:
        contributions = model.contributions(frame)
        values = model.feature_values(frame)
    except Exception:  # never let an explanation failure break scoring
        return None
    row_c = contributions.iloc[0]
    row_v = values.iloc[0]
    bias = float(row_c.get("__bias__", 0.0))
    entries: list[dict[str, Any]] = []
    for feature in row_c.index:
        if feature == "__bias__":
            continue
        contribution = float(row_c[feature])
        if contribution == 0.0:
            continue
        raw_value = row_v.get(feature)
        try:
            value = None if raw_value is None else float(raw_value)
        except (TypeError, ValueError):
            value = None
        # desc_words is NaN for an empty description: report it as "no value", never NaN
        if value is not None and not math.isfinite(value):
            value = None
        entries.append(_factor_entry(feature, contribution, value))
    positive = sorted((e for e in entries if e["contribution"] > 0),
                      key=lambda e: e["contribution"], reverse=True)[:top_k]
    negative = sorted((e for e in entries if e["contribution"] < 0),
                      key=lambda e: e["contribution"])[:top_k]
    return {
        "method": "lightgbm_pred_contrib (SHAP values, native LightGBM)",
        "scale": "log-odds of the LightGBM head (before the text blend and Platt calibration)",
        "bias": bias,
        "predicted_margin": float(bias + sum(e["contribution"] for e in entries)),
        "positive": positive,
        "negative": negative,
    }


def _format_factor(entry: dict[str, Any]) -> str:
    value = entry.get("value")
    value_txt = "" if value is None else f" = {value:g}"
    sign = "+" if entry["contribution"] > 0 else ""
    return f"{entry['label']}{value_txt} ({sign}{entry['contribution']:.3f} log-odds)"


def score_animal(
    record: Mapping[str, Any],
    model: dict[str, Any] | None = None,
    model_path: str | Path | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Score one listing dict: probability, subsidy band and readable reasons.

    ``model`` may be a bundle already loaded by :func:`load_model`; otherwise
    ``artifacts/model.joblib`` (or ``model_path``) is loaded.  Invalid records
    are rejected before any model call, never silently coerced.
    """
    errors = validate_record(record)
    warnings = record_warnings(record)
    if errors:
        return {
            "ok": False,
            "errors": errors,
            "warnings": warnings,
            "risk_probability": None,
            "risk_probability_calibrated": None,
            "priority_key": None,
            "priority_label": None,
            "voucher_action": None,
            "top_reasons": [],
            "signals": [],
            "top_factors": None,
            "factor_source": "not_scored",
            "model_source": "not_scored",
            "model_note": "Record rejected by validate_record(); nothing was scored.",
        }

    frame = pd.DataFrame([dict(record)])
    bundle = model if model is not None else load_model(model_path)
    counts = getattr(bundle["model"], "rescuer_counts_", None) if bundle else None
    tabular = build_features(frame, counts)

    factors: dict[str, Any] | None = None
    if bundle is not None:
        raw = float(np.asarray(bundle["model"].predict_proba(frame))[0, 1])
        calibrator = bundle.get("calibrator")
        calibrated = float(calibrator.transform([raw])[0]) if calibrator is not None else raw
        source = "trained_artifact"
        factors = _real_factors(bundle, frame, top_k=top_k)
        factor_source = "lightgbm_pred_contrib" if factors is not None else "unavailable"
        weight = float(getattr(bundle["model"], "text_weight_", 0.0))
        note = (
            "Probability of stalling >100 days (AdoptionSpeed == 4) from the trained blend "
            f"artifact ({bundle.get('artifact_path', DEFAULT_MODEL_PATH)}): "
            f"{1.0 - weight:.2f} x regularised LightGBM on the 49-column listing matrix + "
            f"{weight:.2f} x TF-IDF LogisticRegression on Description, Platt-calibrated; variant "
            f"`{bundle.get('best_variant', 'n/a')}`."
        )
    else:
        raw = float(_heuristic_probability(tabular)[0])
        calibrated = raw
        source = "heuristic_fallback"
        factor_source = "heuristic_fallback"
        note = (
            "No trained artifact found at artifacts/model.joblib. This number comes from the hand-set "
            "HEURISTIC fallback (28.0% base-rate prior + illustrative odds multipliers); it is NOT a "
            "model result. Run notebooks/train_model.py to export the real model."
        )

    band = priority_band(calibrated)
    hits = _explain_row(tabular.iloc[0])
    importance = _model_importance(bundle)

    def _rank(hit: dict[str, Any]) -> tuple[float, float]:
        gain = float(importance.get(hit["signal"], 0.0)) if len(importance) else 0.0
        return gain, float(hit["strength"])

    hits.sort(key=_rank, reverse=True)
    if factors is not None:
        # Real per-listing explanation: LightGBM pred_contrib=True, not heuristic rules.
        top_reasons = [_format_factor(entry) for entry in factors["positive"] + factors["negative"]]
    else:
        top_reasons = [hit["reason"] for hit in hits[:top_k]]
    return {
        "ok": True,
        "errors": [],
        "warnings": warnings,
        "risk_probability": raw,
        "risk_probability_calibrated": calibrated,
        "priority_key": band["key"],
        "priority_label": band["label"],
        "voucher_action": band["voucher_action"],
        "top_reasons": top_reasons,
        "signals": hits[:top_k],
        "top_factors": factors,
        "factor_source": factor_source,
        "model_source": source,
        "model_variant": bundle.get("best_variant") if bundle else None,
        "model_trained_at": bundle.get("trained_at") if bundle else None,
        "model_note": note,
    }


def score_batch(
    frame: pd.DataFrame,
    model: dict[str, Any] | None = None,
    model_path: str | Path | None = None,
) -> pd.DataFrame:
    """Vectorised scoring for many listings (used by the batch demo tab)."""
    frame = pd.DataFrame(frame).reset_index(drop=True)
    bundle = model if model is not None else load_model(model_path)
    if frame.empty:
        # Nothing to score. Never call the model on 0 rows: scikit-learn / LightGBM
        # raise on an empty matrix. Returns an empty frame with the usual contract.
        out = frame.copy()
        out["risk_probability"] = pd.Series(dtype="float64")
        out["risk_probability_calibrated"] = pd.Series(dtype="float64")
        out["priority_key"] = pd.Series(dtype="object")
        out["voucher_action"] = pd.Series(dtype="object")
        out.attrs["model_source"] = "trained_artifact" if bundle is not None else "heuristic_fallback"
        return out
    if bundle is not None:
        raw = np.asarray(bundle["model"].predict_proba(frame))[:, 1]
        calibrator = bundle.get("calibrator")
        calibrated = calibrator.transform(raw) if calibrator is not None else raw
        source = "trained_artifact"
    else:
        raw = _heuristic_probability(build_features(frame))
        calibrated = raw
        source = "heuristic_fallback"

    out = frame.copy()
    out["risk_probability"] = raw
    out["risk_probability_calibrated"] = calibrated
    out["priority_key"] = [priority_band(p)["key"] for p in calibrated]
    out["voucher_action"] = [priority_band(p)["voucher_action"] for p in calibrated]
    out.attrs["model_source"] = source
    return out


def score_frame(
    frame: pd.DataFrame,
    model: dict[str, Any] | None = None,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score a table of listings: validate row by row, score only the valid rows.

    Used by the CSV upload of ``app.py``.  Rows that fail
    :func:`validate_record` are never coerced or scored; they are returned with
    the exact error messages so the caller can show them.
    """
    frame = pd.DataFrame(frame).reset_index(drop=True)
    errors = [validate_record(record) for record in frame.to_dict("records")]
    invalid = pd.DataFrame(
        [
            {"row": position, "errors": "; ".join(messages)}
            for position, messages in enumerate(errors)
            if messages
        ],
        columns=["row", "errors"],
    )
    keep = pd.Series([not message for message in errors], index=frame.index, dtype="bool")
    scored = score_batch(frame[keep], model=model, model_path=model_path)
    return {
        "scored": scored,
        "invalid": invalid,
        "n_rows": int(len(frame)),
        "n_scored": int(len(scored)),
        "model_source": scored.attrs.get("model_source", "unknown"),
    }


def rescuer_subsidy_eligibility(rescuer: Mapping[str, Any]) -> dict[str, Any]:
    """Simple, explainable anti-abuse checks before a micro-rescuer gets a voucher.

    Every threshold comes from ``ASSUMED_GUARDRAILS`` and is ASSUMED, not
    measured.  ``verdict`` is ``approve``, ``manual_review`` or ``reject``.
    """
    if not isinstance(rescuer, Mapping):
        return {"verdict": "reject", "checks": [], "risk_flags": ["Rescuer payload is not a mapping."]}

    g = ASSUMED_GUARDRAILS
    checks: list[dict[str, Any]] = []

    def check(rule: str, passed: bool, severity: str, detail: str) -> None:
        checks.append({"rule": rule, "passed": bool(passed), "severity": severity, "detail": detail})

    flagged = bool(rescuer.get("flagged_previous_abuse", False))
    check(
        "no_previous_abuse_flag",
        not flagged,
        "hard",
        "Account is not flagged for previous abuse." if not flagged else "Account flagged for previous abuse.",
    )

    phone = rescuer.get("phone_verified")
    check(
        "phone_verified",
        bool(phone),
        "hard",
        "Phone number verified." if phone else "Phone number not verified or not provided.",
    )

    age_days = _as_number(rescuer.get("account_age_days"))
    min_age = g["min_account_age_days"]
    check(
        "min_account_age_days",
        age_days is not None and age_days >= min_age,
        "soft",
        f"Account age {age_days if age_days is not None else 'unknown'} days (assumed minimum {min_age:g}).",
    )

    active = _as_number(rescuer.get("active_listings"))
    max_active = g["max_active_listings"]
    check(
        "max_active_listings",
        active is not None and active <= max_active,
        "hard",
        f"Active listings {active if active is not None else 'unknown'} (assumed cap {max_active:g}).",
    )

    vouchers = _as_number(rescuer.get("subsidised_vouchers_this_month")) or 0.0
    max_vouchers = g["max_subsidised_vouchers_per_month"]
    check(
        "max_subsidised_vouchers_per_month",
        vouchers < max_vouchers,
        "hard",
        f"{vouchers:g} subsidised voucher(s) this month (assumed cap {max_vouchers:g}).",
    )

    device_accounts = _as_number(rescuer.get("accounts_on_same_device"))
    max_device = g["max_accounts_per_device"]
    check(
        "max_accounts_per_device",
        device_accounts is not None and device_accounts <= max_device,
        "soft",
        f"{device_accounts if device_accounts is not None else 'unknown'} account(s) on the same device "
        f"(assumed cap {max_device:g}).",
    )

    handovers = _as_number(rescuer.get("completed_handovers"))
    min_handovers = g["min_completed_handovers"]
    check(
        "min_completed_handovers",
        handovers is not None and handovers >= min_handovers,
        "soft",
        f"{handovers if handovers is not None else 'unknown'} completed handover(s) "
        f"(assumed minimum {min_handovers:g}).",
    )

    hard_failures = [c for c in checks if not c["passed"] and c["severity"] == "hard"]
    soft_failures = [c for c in checks if not c["passed"] and c["severity"] == "soft"]
    if hard_failures:
        verdict = "reject"
    elif soft_failures:
        verdict = "manual_review"
    else:
        verdict = "approve"

    return {
        "verdict": verdict,
        "checks": checks,
        "risk_flags": [c["detail"] for c in checks if not c["passed"]],
        "thresholds_are_assumed": True,
        "assumed_guardrails": dict(g),
    }
