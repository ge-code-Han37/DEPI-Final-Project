"""Preprocessing pipelines for the two model families.

Both pipelines are fitted inside `Pipeline`, so all imputation, scaling,
encoding and category selection is learned on the training split only.

Why two different categorical treatments:
  * LogisticRegression expands categories into one-hot columns (scaled);
  * HistGradientBoosting splits on category identity natively. It rejects
    sparse input and cannot handle NaN or negative codes in a categorical
    column, so `CategoryCodeEncoder` maps every observed category to an
    integer code >= 1 and reserves 0 for "missing / unseen".
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


class CategoryCodeEncoder(BaseEstimator, TransformerMixin):
    """Integer-code categorical features, NaN-free and HGB-compatible.

    Codes are 1..n (one per category seen during fit); 0 means
    "missing or never seen in training".
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.categories_ = {
            col: pd.Index(pd.unique(X[col].dropna()))
            for col in self.columns_
        }
        self.code_maps_ = {
            col: {cat: i + 1 for i, cat in enumerate(cats)}
            for col, cats in self.categories_.items()
        }
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = np.zeros((len(X), len(self.columns_)), dtype=np.float64)
        for j, col in enumerate(self.columns_):
            if col in X.columns:
                mapping = self.code_maps_[col]
                out[:, j] = X[col].map(mapping).fillna(0).to_numpy(dtype=np.float64)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


def build_pipeline(model_key, num_cols, cat_cols):
    """Return a fitted-on-demand Pipeline for one model family."""
    if model_key == "lr":
        return Pipeline(
            [
                (
                    "prep",
                    ColumnTransformer(
                        [
                            (
                                "num",
                                Pipeline(
                                    [
                                        ("impute", SimpleImputer(strategy="median")),
                                        ("scale", StandardScaler()),
                                    ]
                                ),
                                num_cols,
                            ),
                            (
                                "cat",
                                Pipeline(
                                    [
                                        (
                                            "impute",
                                            SimpleImputer(strategy="most_frequent"),
                                        ),
                                        (
                                            "onehot",
                                            OneHotEncoder(
                                                handle_unknown="ignore",
                                                sparse_output=True,
                                            ),
                                        ),
                                    ]
                                ),
                                cat_cols,
                            ),
                        ],
                        remainder="drop",
                        sparse_threshold=0.3,
                    ),
                ),
                ("model", LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)),
            ]
        )

    if model_key == "hgb":
        # Column order after the transformer is num_cols then cat_cols.
        mask = np.zeros(len(num_cols) + len(cat_cols), dtype=bool)
        mask[len(num_cols):] = True
        return Pipeline(
            [
                (
                    "prep",
                    ColumnTransformer(
                        [
                            (
                                "num",
                                SimpleImputer(strategy="median"),
                                num_cols,
                            ),
                            ("cat", CategoryCodeEncoder(), cat_cols),
                        ],
                        remainder="drop",
                        sparse_threshold=0.0,
                    ),
                ),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=100,
                        learning_rate=0.1,
                        categorical_features=mask,
                        early_stopping=False,
                        random_state=config.RANDOM_STATE,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unknown model key {model_key!r}")


def set_class_weight(pipeline, weighting):
    """Apply the weighting axis without rebuilding the pipeline."""
    model = pipeline.named_steps["model"]
    model.set_params(class_weight=None if weighting == "unweighted" else "balanced")
    return pipeline
