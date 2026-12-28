"""The trainable stall-risk model: regularised LightGBM + in-fold text head.

One estimator owns *every* learned object: the TF-IDF vocabulary, the text-head
coefficients, the LightGBM trees and the rescuer posting-count table.  That is
what makes it safe to fit inside each GroupKFold fold (no vocabulary or rescuer
statistics leak from the validation rescuers into training) and safe to ship as
a single ``joblib`` artifact for CPU inference.

The shipped recipe (variant ``C_blend_90`` of ``reports/ablation_upgrade.md``):

* a regularised LightGBM on the 49-column listing matrix of
  ``core.features.build_listing_matrix`` -- 46 numeric features (40 base + 6
  listing-level extras) + 3 native categoricals -- with ``n_estimators`` picked by early
  stopping on an inner 3-fold ``GroupKFold`` over the training rescuers;
* when ``use_text`` is on, a TF-IDF + ``LogisticRegression`` head fitted on the
  ``Description`` alone, blended ``0.10`` text / ``0.90`` LightGBM.

No LLM, no network, no GPU: inference for one listing costs well under a
millisecond on a laptop CPU.
"""

from __future__ import annotations

from typing import Optional

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import lightgbm as lgb

from core.features import (
    CATEGORICAL_COLUMNS,
    build_description_corpus,
    build_listing_matrix,
    rescuer_counts_from,
)

# lightgbm >= 4.7 deprecates ``eval_set`` in favour of ``eval_X``/``eval_y``.  The
# older spelling is kept on purpose: Kaggle images still ship lightgbm releases
# that only know ``eval_set``.  Silence the notice for this one argument.
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")


class PetFinderRiskModel(BaseEstimator):
    """Predict ``P(AdoptionSpeed == 4)`` for a listing.

    Parameters
    ----------
    use_text : bool
        Fit a TF-IDF + ``LogisticRegression`` head on ``Description`` inside
        ``fit`` and blend it into the LightGBM probability (``text_weight``).
    use_rescuer_history : bool
        Add ``rescuer_total_posts`` computed from the rows passed to ``fit``.
        Unseen rescuers get the cold-start value 1 (see ``core.features``).
    text_weight : float
        Weight of the text head in the blend; the trees get ``1 - text_weight``.
        ``0.10`` is the shipped ``C_blend_90`` recipe.  Ignored when the text
        head could not be fitted (no description text, empty vocabulary).
    early_stopping_rounds, inner_folds : int
        The number of trees is chosen by early stopping on an inner
        ``GroupKFold`` over the training rescuers (mean of the per-fold best
        iterations), never on the rows that are being scored.
        ``early_stopping_rounds=0`` fits the full ``n_estimators``.
    """

    def __init__(
        self,
        use_text: bool = True,
        use_rescuer_history: bool = True,
        max_text_features: int = 20000,
        n_estimators: int = 4000,
        learning_rate: float = 0.02,
        num_leaves: int = 15,
        min_child_samples: int = 40,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        text_weight: float = 0.10,
        early_stopping_rounds: int = 100,
        inner_folds: int = 3,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.use_text = use_text
        self.use_rescuer_history = use_rescuer_history
        self.max_text_features = max_text_features
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.text_weight = text_weight
        self.early_stopping_rounds = early_stopping_rounds
        self.inner_folds = inner_folds
        self.random_state = random_state
        self.n_jobs = n_jobs

    # ------------------------------------------------------------------ fit --
    def _lgbm_params(self, n_estimators: int) -> dict:
        return {
            "objective": "binary",
            "n_estimators": int(n_estimators),
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "subsample_freq": 1,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbose": -1,
        }

    def _inner_best_iteration(self, matrix: pd.DataFrame, y: np.ndarray, X: pd.DataFrame) -> int:
        """Trees for the final fit: early stopping on an inner GroupKFold only.

        The rows being scored never pick ``n_estimators``.  The inner split
        groups by ``RescuerID`` exactly like the outer protocol, so no rescuer of
        an inner validation block was seen by that probe's training rows.
        """
        n_upper = int(self.n_estimators)
        if self.early_stopping_rounds <= 0 or len(np.unique(y)) < 2:
            return n_upper
        if "RescuerID" in X.columns:
            groups = X["RescuerID"].astype(str).to_numpy()
        else:
            groups = np.arange(len(X))
        inner_splits = min(int(self.inner_folds), len(np.unique(groups)))
        if inner_splits < 2:
            return n_upper
        callbacks = [
            lgb.early_stopping(int(self.early_stopping_rounds), verbose=False),
            lgb.log_evaluation(0),
        ]
        best: list[int] = []
        splitter = GroupKFold(n_splits=inner_splits)
        for j, (inner_tr, inner_va) in enumerate(splitter.split(matrix, y, groups), start=1):
            y_tr, y_va = y[inner_tr], y[inner_va]
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
                continue
            probe = lgb.LGBMClassifier(
                **{**self._lgbm_params(n_upper), "random_state": self.random_state + j}
            )
            probe.fit(
                matrix.iloc[inner_tr],
                y_tr,
                eval_set=[(matrix.iloc[inner_va], y_va)],
                eval_metric="auc",
                categorical_feature=list(CATEGORICAL_COLUMNS),
                callbacks=callbacks,
            )
            best.append(int(probe.best_iteration_ or n_upper))
        if not best:
            return n_upper
        return max(int(round(float(np.mean(best)))), 10)

    def fit(self, X: pd.DataFrame, y) -> "PetFinderRiskModel":
        X = X.reset_index(drop=True)
        y = np.asarray(y).astype(int)

        self.rescuer_counts_ = rescuer_counts_from(X) if self.use_rescuer_history else None
        matrix = build_listing_matrix(X, self.rescuer_counts_)
        self.tabular_columns_ = list(matrix.columns)
        self.categories_ = {
            column: matrix[column].cat.categories.to_numpy() for column in CATEGORICAL_COLUMNS
        }
        self.n_features_in_ = matrix.shape[1]

        self.best_iteration_ = self._inner_best_iteration(matrix, y, X)
        self.model_ = lgb.LGBMClassifier(**self._lgbm_params(self.best_iteration_))
        self.model_.fit(matrix, y, categorical_feature=list(CATEGORICAL_COLUMNS))

        # --- the description head, fitted inside fit() like the trees ----------
        self.vectorizer_: Optional[TfidfVectorizer] = None
        self.text_clf_: Optional[LogisticRegression] = None
        if self.use_text:
            corpus = build_description_corpus(X)
            if corpus.str.len().gt(0).any():
                vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=self.max_text_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                )
                try:
                    tfidf = vectorizer.fit_transform(corpus)
                except ValueError:  # empty vocabulary: no usable token in any row
                    tfidf = None
                if tfidf is not None and tfidf.shape[1] > 0 and len(np.unique(y)) > 1:
                    clf = LogisticRegression(max_iter=1000)
                    clf.fit(tfidf, y)
                    self.vectorizer_, self.text_clf_ = vectorizer, clf
        self.text_weight_ = float(self.text_weight) if self.text_clf_ is not None else 0.0
        return self

    # -------------------------------------------------------------- predict --
    def listing_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """The 49-column design matrix for ``X``, with the fit-time categories."""
        return build_listing_matrix(
            X,
            getattr(self, "rescuer_counts_", None),
            categories=getattr(self, "categories_", None),
        )

    def _text_probability(self, X: pd.DataFrame, n_rows: int) -> Optional[np.ndarray]:
        if self.text_clf_ is None or self.vectorizer_ is None:
            return None
        tfidf = self.vectorizer_.transform(build_description_corpus(X))
        proba = np.asarray(self.text_clf_.predict_proba(tfidf), dtype="float64")
        if proba.ndim == 1 or proba.shape[1] == 1:
            return np.zeros(n_rows, dtype="float64")
        return proba[:, 1]

    def predict_parts(self, X: pd.DataFrame) -> dict[str, object]:
        """Both heads and the blend: ``w * text + (1 - w) * LightGBM``.

        ``text`` is ``None`` when this model has no text head (``use_text=False``
        or every description was empty when it was fitted); ``text_weight`` is
        then ``0.0`` and the blend is the LightGBM probability alone.
        """
        frame = self.listing_frame(X)
        proba = np.asarray(self.model_.predict_proba(frame), dtype="float64")
        if proba.ndim == 1:
            proba = proba.reshape(-1, 1)
        if proba.shape[1] == 1:  # degenerate single-class training set
            lightgbm = np.full(len(frame), float(proba[0, 0]), dtype="float64")
        else:
            lightgbm = proba[:, 1]
        text = self._text_probability(X, len(frame))
        weight = float(getattr(self, "text_weight_", self.text_weight)) if text is not None else 0.0
        blend = lightgbm if text is None else (1.0 - weight) * lightgbm + weight * text
        return {
            "lightgbm": lightgbm,
            "text": text,
            "text_weight": weight,
            "blend": np.asarray(blend, dtype="float64"),
        }

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.predict_parts(X)["blend"], dtype="float64")
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # ----------------------------------------------------------- explanation --
    def feature_names(self) -> list[str]:
        """The 49 LightGBM columns, in the order the booster was trained on."""
        return list(self.tabular_columns_)

    def feature_importances(self) -> pd.Series:
        """LightGBM split-gain importance indexed by feature name."""
        names = self.feature_names()
        gains = np.asarray(self.model_.booster_.feature_importance(importance_type="gain"))
        n = min(len(names), len(gains))
        return pd.Series(gains[:n], index=names[:n], dtype="float64").sort_values(ascending=False)

    def feature_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """Design matrix rows as a DataFrame with :meth:`feature_names` columns.

        The categorical columns are shown as the raw Kaggle code (NaN when the
        code was not seen at fit time); the normal training/inference path never
        calls this.
        """
        frame = self.listing_frame(X)
        out = pd.DataFrame(index=range(len(frame)))
        for column in frame.columns:
            values = frame[column]
            if isinstance(values.dtype, pd.CategoricalDtype):
                out[column] = values.astype("float64").to_numpy()
            else:
                out[column] = values.to_numpy(dtype="float64")
        return out

    def text_terms(self) -> pd.Series:
        """Text-head coefficients (log-odds per TF-IDF unit), strongest first."""
        if self.text_clf_ is None or self.vectorizer_ is None:
            return pd.Series(dtype="float64")
        return pd.Series(
            self.text_clf_.coef_.ravel(),
            index=self.vectorizer_.get_feature_names_out(),
            dtype="float64",
        ).sort_values(ascending=False)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Exact per-feature factors from LightGBM's ``pred_contrib=True``.

        Each feature column holds the SHAP value of that feature for the
        ``AdoptionSpeed == 4`` class on the raw log-odds (margin) scale; the
        extra ``__bias__`` column is the model's base value.  A row sums to the
        *LightGBM* margin, so ``sigmoid(row sum)`` equals the LightGBM part of
        :meth:`predict_parts` before the blend and before any calibration.  No
        extra dependency (no ``shap`` package): LightGBM computes the
        contributions natively.

        With lightgbm 4.x a scipy sparse input to ``Booster.predict`` with
        ``pred_contrib=True`` silently comes back unchanged, so the listing frame
        is passed as a pandas DataFrame (LightGBM densifies it itself and applies
        the categorical codes it was trained on).
        """
        frame = self.listing_frame(X)
        raw = np.asarray(self.model_.booster_.predict(frame, pred_contrib=True))
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        names = self.feature_names()
        n = min(len(names), raw.shape[1] - 1)
        data = raw[:, :n]
        bias = raw[:, -1:] if raw.shape[1] > n else np.zeros((raw.shape[0], 1))
        return pd.DataFrame(
            np.hstack([data, bias]), columns=names[:n] + ["__bias__"], dtype="float64"
        )


def _logit(probabilities, eps: float = 1e-6) -> np.ndarray:
    """``log(p / (1 - p))`` with the tails clipped so the log never explodes."""
    p = np.clip(np.asarray(probabilities, dtype="float64"), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class PlattCalibrator:
    """``sigmoid(a * logit(p) + b)`` fitted by maximum likelihood (Platt scaling).

    Same estimator as the ablation script (``reports/ablation_upgrade.md``):
    scipy ``L-BFGS-B`` on the mean log-loss plus a tiny ``1e-6 * a * a`` ridge so
    a degenerate fold cannot send the slope to infinity.  Unlike isotonic
    regression it is strictly monotone, so the calibrated column keeps the exact
    ranking of the raw blend; that is why it is the calibrator the shipped
    artifact carries.
    """

    def __init__(self, l2: float = 1e-6) -> None:
        self.l2 = l2
        self.a_ = 1.0
        self.b_ = 0.0

    def fit(self, probabilities, y) -> "PlattCalibrator":
        z = _logit(probabilities)
        target = np.asarray(y, dtype="float64")

        def loss(params: np.ndarray) -> float:
            a, b = float(params[0]), float(params[1])
            logits = a * z + b
            return float(np.mean(np.logaddexp(0.0, logits) - target * logits)) + self.l2 * a * a

        result = minimize(loss, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
        self.a_, self.b_ = float(result.x[0]), float(result.x[1])
        return self

    def transform(self, probabilities) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.a_ * _logit(probabilities) + self.b_)))


class IsotonicCalibrator:
    """Monotone probability calibration fitted on out-of-fold predictions.

    Fitted on the GroupKFold out-of-fold probabilities of the full pipeline and
    then applied to the final model.  Documented limitation: the mapping is
    estimated from out-of-fold scores of fold models, not of the final model.
    """

    def __init__(self) -> None:
        self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, probabilities, y) -> "IsotonicCalibrator":
        self.iso_.fit(np.asarray(probabilities, dtype="float64"), np.asarray(y).astype(float))
        return self

    def transform(self, probabilities) -> np.ndarray:
        arr = np.asarray(probabilities, dtype="float64")
        return np.clip(self.iso_.predict(arr), 0.0, 1.0)
