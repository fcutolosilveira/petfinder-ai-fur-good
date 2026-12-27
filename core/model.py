"""The trainable LightGBM risk model (tabular features + in-fold TF-IDF).

One estimator owns *every* learned object: the TF-IDF vocabulary, the LightGBM
trees and the rescuer posting-count table.  That is what makes it safe to fit
inside each GroupKFold fold (no vocabulary or rescuer statistics leak from the
validation rescuers into training) and safe to ship as a single ``joblib``
artifact for CPU inference.

No LLM, no network, no GPU: inference for one listing costs well under a
millisecond on a laptop CPU.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.feature_extraction.text import TfidfVectorizer

import lightgbm as lgb

from core.features import (
    build_features,
    build_text_corpus,
    rescuer_counts_from,
)


class PetFinderRiskModel(BaseEstimator):
    """Predict ``P(AdoptionSpeed == 4)`` for a listing.

    Parameters
    ----------
    use_text : bool
        Add a TF-IDF block fitted on ``Name + Description`` inside ``fit``.
    use_rescuer_history : bool
        Add ``rescuer_total_posts`` computed from the rows passed to ``fit``.
        Unseen rescuers get the cold-start value 1 (see ``core.features``).
    """

    def __init__(
        self,
        use_text: bool = True,
        use_rescuer_history: bool = True,
        max_text_features: int = 20000,
        n_estimators: int = 400,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        subsample: float = 0.9,
        colsample_bytree: float = 0.8,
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
        self.random_state = random_state
        self.n_jobs = n_jobs

    # ------------------------------------------------------------------ fit --
    def fit(self, X: pd.DataFrame, y) -> "PetFinderRiskModel":
        X = X.reset_index(drop=True)
        y = np.asarray(y).astype(int)

        self.rescuer_counts_ = rescuer_counts_from(X) if self.use_rescuer_history else None
        tabular = build_features(X, self.rescuer_counts_)
        self.tabular_columns_ = list(tabular.columns)
        self.vectorizer_: Optional[TfidfVectorizer] = None
        self.text_columns_: list[str] = []

        blocks = [sparse.csr_matrix(tabular.to_numpy(dtype=np.float32))]
        if self.use_text:
            corpus = build_text_corpus(X)
            if corpus.str.len().gt(0).any():
                self.vectorizer_ = TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=self.max_text_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                )
                text_matrix = self.vectorizer_.fit_transform(corpus)
                self.text_columns_ = [
                    f"tfidf::{term}" for term in self.vectorizer_.get_feature_names_out()
                ]
                blocks.append(sparse.csr_matrix(text_matrix, dtype=np.float32))

        matrix = sparse.hstack(blocks, format="csr") if len(blocks) > 1 else blocks[0]

        self.model_ = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=1.0,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=-1,
        )
        self.model_.fit(matrix, y)
        self.n_features_in_ = matrix.shape[1]
        return self

    # -------------------------------------------------------------- predict --
    def _matrix(self, X: pd.DataFrame):
        X = X.reset_index(drop=True)
        tabular = build_features(X, getattr(self, "rescuer_counts_", None))
        blocks = [sparse.csr_matrix(tabular.to_numpy(dtype=np.float32))]
        if self.vectorizer_ is not None:
            corpus = build_text_corpus(X)
            blocks.append(
                sparse.csr_matrix(self.vectorizer_.transform(corpus), dtype=np.float32)
            )
        return sparse.hstack(blocks, format="csr") if len(blocks) > 1 else blocks[0]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        matrix = self._matrix(X)
        proba = np.asarray(self.model_.predict_proba(matrix))
        if proba.ndim == 1:
            proba = proba.reshape(-1, 1)
        if proba.shape[1] == 1:  # degenerate single-class training set
            p = np.full(len(X), float(proba[0, 0]))
            return np.column_stack([1.0 - p, p])
        return proba

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # ----------------------------------------------------------- explanation --
    def feature_names(self) -> list[str]:
        return list(self.tabular_columns_) + list(self.text_columns_)

    def feature_importances(self) -> pd.Series:
        """LightGBM split-gain importance indexed by feature name."""
        names = self.feature_names()
        gains = np.asarray(self.model_.booster_.feature_importance(importance_type="gain"))
        n = min(len(names), len(gains))
        return pd.Series(gains[:n], index=names[:n], dtype="float64").sort_values(ascending=False)

    def feature_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """Design matrix rows as a DataFrame with :meth:`feature_names` columns.

        Intended for one or a handful of rows (the TF-IDF block is densified);
        the normal training/inference path never calls this.
        """
        matrix = self._matrix(X)
        dense = np.asarray(matrix.todense(), dtype="float64")
        return pd.DataFrame(dense, columns=self.feature_names())

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Exact per-feature factors from LightGBM's ``pred_contrib=True``.

        Each feature column holds the SHAP value of that feature for the
        ``AdoptionSpeed == 4`` class on the raw log-odds (margin) scale; the
        extra ``__bias__`` column is the model's base value.  A row sums to the
        booster's raw margin, so ``sigmoid(row sum) == predict_proba(X)[:, 1]``
        before any calibration.  No extra dependency (no ``shap`` package):
        LightGBM computes the contributions natively.

        The design matrix is passed DENSE here: with lightgbm 4.x a scipy sparse
        input to ``Booster.predict(pred_contrib=True)`` silently returns the
        input matrix instead of the contributions.  This is a per-listing call
        (1 row), so densifying the TF-IDF block is cheap.
        """
        matrix = self._matrix(X)
        dense = np.ascontiguousarray(np.asarray(matrix.todense()), dtype="float64")
        raw = np.asarray(self.model_.booster_.predict(dense, pred_contrib=True))
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        names = self.feature_names()
        n = min(len(names), raw.shape[1] - 1)
        data = raw[:, :n]
        bias = raw[:, -1:] if raw.shape[1] > n else np.zeros((raw.shape[0], 1))
        return pd.DataFrame(
            np.hstack([data, bias]), columns=names[:n] + ["__bias__"], dtype="float64"
        )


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
