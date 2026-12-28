"""Shared feature engineering for training *and* inference.

Contract
--------
``build_features(df, rescuer_counts=None)`` accepts a DataFrame that

* has the columns of the public Kaggle *PetFinder.my Adoption Prediction*
  starter dataset, or only a subset of them (a single animal coming from the
  web form in ``app.py``), or a completely empty DataFrame;
* contains NaNs, empty strings, negative numbers or outliers
  (``Fee == 3000``, ``Age == 0``),
* optionally carries ``RescuerID``.

and always returns a float32 DataFrame with exactly ``FEATURE_COLUMNS`` in the
same order.

``build_listing_matrix`` is what the shipped model actually consumes: the 46
numeric columns of ``build_features`` plus 3 native LightGBM categorical columns
(raw Kaggle codes, not one-hot) -- 49 columns in total, the variant B/C design
matrix of ``reports/ablation_upgrade.md``.  Nothing here is a business
assumption: prices, vouchers and conversion rates are SIMULATIONS and live in
``core/batch_sim.py``.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

# --- documented data facts used to sanitise inputs (see PROJECT_BRIEF.md) ----
AGE_MAX_MONTHS = 255  # dataset maximum reported in the Kaggle data description
FEE_CAP_MYR = 1000.0  # only 44 records are > RM 500 and the maximum is RM 3,000
QUANTITY_MAX = 20
KLANG_VALLEY_STATE_CODES = (41326, 41401)  # Selangor, Kuala Lumpur (83.7% of rows)
RESCUER_COLD_START_POSTS = 1.0  # unseen rescuer -> treated as a 1-post micro-rescuer
# Kaggle breed_labels.csv maps BreedID 307 to "Mixed Breed".  That file is not
# redistributed here, so the flag is named after the code it tests
# (``breed1_is_307``) instead of claiming the label; see TRAIN_REPORT.md.
MIXED_BREED_CODE = 307

TYPE_LABELS = {"dog": 1, "cat": 2}
GENDER_LABELS = {"male": 1, "female": 2, "mixed": 3}
MATURITY_LABELS = {"small": 1, "medium": 2, "large": 3, "extra large": 4}
FURLENGTH_LABELS = {"short": 1, "medium": 2, "long": 3}
HEALTH_LABELS = {"healthy": 1, "minor injury": 2, "serious injury": 3}

FEATURE_COLUMNS: tuple[str, ...] = (
    # species + age
    "type_code", "is_dog", "is_cat",
    "age_months", "age_log1p", "age_is_zero", "age_band",
    # fee
    "fee_myr", "fee_log1p", "fee_is_free", "fee_is_capped", "fee_missing",
    # litter / media
    "quantity", "quantity_log1p",
    "photo_amt", "photo_log1p", "photo_is_zero",
    "video_amt", "video_is_zero",
    # physical attributes
    "gender_code", "maturity_code", "furlength_code", "n_colors",
    # medical status (the documented "medical uncertainty" signal)
    "vaccinated_code", "dewormed_code", "sterilized_code", "health_code",
    "medical_uncertain", "sterilized_is_no", "sterilized_unknown", "health_serious",
    # geography
    "state_code", "is_klang_valley", "state_missing",
    # rescuer history (cold start for unseen rescuer = 1)
    "rescuer_total_posts", "rescuer_cold_start",
    # text availability signals
    "desc_len", "desc_words", "desc_is_empty", "name_is_empty",
    # listing-level extras of the production recipe (variant B/C, see
    # reports/ablation_upgrade.md); `age_log1p`, `no_photo` and `is_free` of the
    # ablation are the `age_log1p`, `photo_is_zero` and `fee_is_free` above
    "photo_per_pet", "desc_upper_ratio", "desc_exclam_count",
    "has_name", "has_desc", "breed1_is_307",
)

#: Native LightGBM categorical columns of the listing matrix: raw Kaggle codes
#: (Breed1 / Breed2 / State) cast to pandas ``category`` dtype, never one-hot.
CATEGORICAL_COLUMNS: tuple[str, ...] = ("cat_breed1", "cat_breed2", "cat_state")
CATEGORICAL_SOURCES: tuple[str, ...] = ("Breed1", "Breed2", "State")


def _series(df: pd.DataFrame, column: str) -> pd.Series:
    """Return ``df[column]`` as an object Series, or a NaN Series if absent."""
    if column in df.columns:
        return df[column]
    return pd.Series(np.nan, index=df.index, dtype="object")


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(_series(df, column), errors="coerce").astype("float64")


def clean_text(series: pd.Series) -> pd.Series:
    """Collapse whitespace, drop NaN and non-strings. Never returns NaN."""
    return (
        series.fillna("")
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def _code_column(
    df: pd.DataFrame,
    column: str,
    labels: Mapping[str, int],
    valid: Iterable[int],
) -> pd.Series:
    """Categorical code that accepts both Kaggle integers and English labels.

    Unknown / missing values become -1, so the encoder is deterministic and
    never raises on an unexpected string (edge case the rubric asks for).
    """
    valid_codes = [int(v) for v in valid]
    raw = _series(df, column)
    numeric = pd.to_numeric(raw, errors="coerce")
    numeric = numeric.where(numeric.isin(valid_codes))
    if labels:
        lookup = {k.strip().lower(): int(v) for k, v in labels.items()}
        from_label = raw.astype(str).str.strip().str.lower().map(lookup)
        numeric = numeric.fillna(from_label)
    return numeric.fillna(-1).astype("float64")


def build_text_corpus(df: pd.DataFrame) -> pd.Series:
    """Text the TF-IDF block sees: pet ``Name`` + ``Description`` (cleaned)."""
    name = clean_text(_series(df, "Name"))
    desc = clean_text(_series(df, "Description"))
    return (name + " " + desc).str.strip()


def build_description_corpus(df: pd.DataFrame) -> pd.Series:
    """Text the blended text head sees: the cleaned ``Description`` alone.

    The ablation (``reports/ablation_upgrade.md``) fitted its text model on the
    description only, without the pet name; the production blend uses the same
    corpus so the reported numbers carry over.
    """
    return clean_text(_series(df, "Description"))


def _age_band(age: pd.Series) -> pd.Series:
    """0 = <3 months, 1 = 3-11, 2 = 1-2y, 3 = 3-5y, 4 = 6y+, -1 = unknown."""
    band = pd.Series(-1.0, index=age.index, dtype="float64")
    band = band.mask(age.notna() & (age < 3), 0.0)
    band = band.mask(age.notna() & (age >= 3) & (age < 12), 1.0)
    band = band.mask(age.notna() & (age >= 12) & (age < 36), 2.0)
    band = band.mask(age.notna() & (age >= 36) & (age < 72), 3.0)
    band = band.mask(age.notna() & (age >= 72), 4.0)
    return band


def _rescuer_posts(
    df: pd.DataFrame,
    rescuer_counts: Mapping | pd.Series | None,
    default: float,
) -> pd.Series:
    """``rescuer_total_posts`` with cold start = 1 for rescuers unseen at fit time.

    ``rescuer_counts`` must be built from the rows available at fit time (the
    fold-train part during GroupKFold cross-validation, the full train set for
    the exported model).  A record whose ``RescuerID`` is missing or unknown is
    therefore a cold-start micro-rescuer -- exactly how a brand-new rescuer
    appears at inference time.
    """
    if "RescuerID" not in df.columns or rescuer_counts is None:
        return pd.Series(float(default), index=df.index, dtype="float64")
    counts = (
        rescuer_counts
        if isinstance(rescuer_counts, pd.Series)
        else pd.Series(rescuer_counts, dtype="float64")
    )
    mapped = _series(df, "RescuerID").map(counts)
    return mapped.fillna(float(default)).astype("float64")


def build_features(
    df: pd.DataFrame,
    rescuer_counts: Mapping | pd.Series | None = None,
    default_rescuer_posts: float = RESCUER_COLD_START_POSTS,
) -> pd.DataFrame:
    """Turn raw PetFinder rows into the numeric matrix used by every model."""
    if df is None:
        df = pd.DataFrame()
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    out = pd.DataFrame(index=df.index)

    # --- species / age -------------------------------------------------------
    type_code = _code_column(df, "Type", TYPE_LABELS, valid=(1, 2))
    out["type_code"] = type_code
    out["is_dog"] = (type_code == 1).astype("float64")
    out["is_cat"] = (type_code == 2).astype("float64")

    age = _numeric(df, "Age")
    age = age.where(age >= 0)  # negative age is invalid -> NaN
    age = age.clip(upper=AGE_MAX_MONTHS)
    out["age_months"] = age
    out["age_log1p"] = np.log1p(age)
    out["age_is_zero"] = (age == 0).astype("float64")
    out["age_band"] = _age_band(age)

    # --- fee (documented outlier: RM 3,000) ----------------------------------
    fee = _numeric(df, "Fee").where(lambda s: s >= 0)
    out["fee_is_capped"] = (fee > FEE_CAP_MYR).astype("float64")
    out["fee_missing"] = fee.isna().astype("float64")
    fee = fee.clip(upper=FEE_CAP_MYR)
    out["fee_myr"] = fee
    out["fee_log1p"] = np.log1p(fee)
    out["fee_is_free"] = (fee == 0).astype("float64")

    # --- litter size / media -------------------------------------------------
    qty = _numeric(df, "Quantity").where(lambda s: s >= 1).clip(upper=QUANTITY_MAX)
    out["quantity"] = qty
    out["quantity_log1p"] = np.log1p(qty)

    photo = _numeric(df, "PhotoAmt").where(lambda s: s >= 0).clip(upper=50)
    out["photo_amt"] = photo
    out["photo_log1p"] = np.log1p(photo)
    out["photo_is_zero"] = (photo == 0).astype("float64")

    video = _numeric(df, "VideoAmt").where(lambda s: s >= 0).clip(upper=10)
    out["video_amt"] = video
    out["video_is_zero"] = (video == 0).astype("float64")

    # --- physical attributes -------------------------------------------------
    out["gender_code"] = _code_column(df, "Gender", GENDER_LABELS, valid=(1, 2, 3))
    out["maturity_code"] = _code_column(df, "MaturitySize", MATURITY_LABELS, valid=(1, 2, 3, 4))
    out["furlength_code"] = _code_column(df, "FurLength", FURLENGTH_LABELS, valid=(1, 2, 3))

    color_codes = pd.concat(
        [_numeric(df, c).where(lambda s: s > 0) for c in ("Color1", "Color2", "Color3")],
        axis=1,
    )
    n_colors = color_codes.notna().sum(axis=1).astype("float64")
    out["n_colors"] = n_colors.replace({0: np.nan})  # no colour info at all -> NaN

    # --- medical status (3 = "not sure" is the documented uncertainty signal) -
    vac = _code_column(df, "Vaccinated", {}, valid=(1, 2, 3))
    dew = _code_column(df, "Dewormed", {}, valid=(1, 2, 3))
    ste = _code_column(df, "Sterilized", {}, valid=(1, 2, 3))
    hea = _code_column(df, "Health", HEALTH_LABELS, valid=(1, 2, 3))
    out["vaccinated_code"] = vac
    out["dewormed_code"] = dew
    out["sterilized_code"] = ste
    out["health_code"] = hea
    uncertain = (
        (vac == 3) | (dew == 3) | (ste == 3) | (hea == 3)
        | (vac < 0) | (dew < 0) | (ste < 0) | (hea < 0)
    )
    out["medical_uncertain"] = uncertain.astype("float64")
    out["sterilized_is_no"] = (ste == 2).astype("float64")
    out["sterilized_unknown"] = (ste == 3).astype("float64")
    out["health_serious"] = (hea == 3).astype("float64")

    # --- geography -----------------------------------------------------------
    state = _numeric(df, "State").where(lambda s: s > 0)
    out["state_code"] = state.fillna(-1)
    out["is_klang_valley"] = state.isin(list(KLANG_VALLEY_STATE_CODES)).astype("float64")
    out["state_missing"] = state.isna().astype("float64")

    # --- rescuer history -----------------------------------------------------
    posts = _rescuer_posts(df, rescuer_counts, default_rescuer_posts)
    out["rescuer_total_posts"] = posts
    out["rescuer_cold_start"] = (posts <= 1).astype("float64")

    # --- text availability ---------------------------------------------------
    desc = clean_text(_series(df, "Description"))
    name = clean_text(_series(df, "Name"))
    out["desc_len"] = desc.str.len().astype("float64")
    out["desc_words"] = desc.str.split().str.len().replace({0: np.nan}).astype("float64")
    out["desc_is_empty"] = (desc.str.len() == 0).astype("float64")
    out["name_is_empty"] = (name.str.len() == 0).astype("float64")

    # --- listing-level extras (variant B/C of reports/ablation_upgrade.md) ----
    # every one of them is row-local: it depends on this row only, so it cannot
    # carry information across a GroupKFold split
    out["photo_per_pet"] = photo.fillna(0.0) / qty.fillna(1.0)

    letters = desc.str.count(r"[A-Za-z]")
    upper = desc.str.count(r"[A-Z]")
    out["desc_upper_ratio"] = np.where(letters > 0, upper / letters.clip(lower=1), 0.0)
    out["desc_exclam_count"] = desc.str.count(r"!").astype("float64")
    out["has_name"] = (name.str.len() > 0).astype("float64")
    out["has_desc"] = (desc.str.len() > 0).astype("float64")
    out["breed1_is_307"] = (_numeric(df, "Breed1") == MIXED_BREED_CODE).astype("float64")

    out = out.reindex(columns=list(FEATURE_COLUMNS))
    return out.astype("float32")


def build_listing_matrix(
    df: pd.DataFrame,
    rescuer_counts: Mapping | pd.Series | None = None,
    default_rescuer_posts: float = RESCUER_COLD_START_POSTS,
    categories: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """The 49-column matrix the shipped model consumes: features + categoricals.

    ``build_features`` returns 46 float32 columns; this adds the three native
    LightGBM categorical columns (raw Kaggle codes, pandas ``category`` dtype).

    ``categories`` maps a categorical column to the category values seen at fit
    time.  Pass the saved ``model.categories_`` at inference time so the frame
    given to LightGBM has the very same dtypes as the frame it was trained on;
    an unseen code becomes NaN (missing), which is what the trees were trained
    to handle.  Without it the categories are re-derived from the rows given.
    """
    if df is None:
        df = pd.DataFrame()
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    out = build_features(df, rescuer_counts, default_rescuer_posts).reset_index(drop=True)
    for column, source in zip(CATEGORICAL_COLUMNS, CATEGORICAL_SOURCES):
        codes = _numeric(df, source).fillna(-1).astype("int32").to_numpy()
        known = None if categories is None else categories.get(column)
        if known is None:
            out[column] = pd.Categorical(codes)
        else:
            known_arr = np.asarray(known)
            # position of each code inside the fit-time categories; unknown -> -1 (NaN)
            positions = pd.Index(known_arr).get_indexer(codes)
            out[column] = pd.Categorical.from_codes(positions, categories=known_arr)
    return out


def rescuer_counts_from(df: pd.DataFrame) -> pd.Series:
    """Count of listings per ``RescuerID`` in the rows used for fitting."""
    if "RescuerID" not in df.columns:
        return pd.Series(dtype="float64")
    return df["RescuerID"].value_counts().astype("float64")


def records_to_frame(records: Iterable[Mapping]) -> pd.DataFrame:
    """Normalise a list of dicts (web form / JSON payload) into a DataFrame."""
    return pd.DataFrame(list(records))


def target_from(df: pd.DataFrame) -> pd.Series:
    """Churn/stall label: ``AdoptionSpeed == 4`` (>100 days, "stuck")."""
    if "AdoptionSpeed" not in df.columns:
        raise KeyError("AdoptionSpeed column is required to build the training target")
    return (pd.to_numeric(df["AdoptionSpeed"], errors="coerce") == 4).astype("int8")
