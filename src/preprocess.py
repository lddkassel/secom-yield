"""Preprocessing transformers for the SECOM reproduction (arXiv:2406.04533).

Each transformer follows the sklearn fit / transform API, takes and returns a
pandas DataFrame, and learns everything in fit() from the training data only.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (needed for IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer

import config


class DropMissingConstant(BaseEstimator, TransformerMixin):
    """Drop columns that are mostly missing, then columns with a single value.

    fit(X)
      1. drop columns whose missing share is > missing_threshold
      2. of the rest, drop columns with only one distinct value (NaN ignored)
    transform(X)
      keep the columns that survived fit, in the same order.

    Attributes after fit
      columns_            kept column names
      dropped_missing_    columns dropped for missing share
      dropped_constant_   columns dropped for being constant
    """

    def __init__(self, missing_threshold=config.MISSING_THRESHOLD):
        self.missing_threshold = missing_threshold

    def fit(self, X, y=None):
        X = _check_frame(X, "DropMissingConstant")
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]

        missing_share = X.isna().mean()
        too_missing = missing_share > self.missing_threshold
        self.dropped_missing_ = list(X.columns[too_missing])

        rest = X.loc[:, ~too_missing]
        constant = rest.nunique(dropna=True) <= 1
        self.dropped_constant_ = list(rest.columns[constant])

        self.columns_ = list(rest.columns[~constant])
        return self

    def transform(self, X):
        X = _check_frame(X, "DropMissingConstant")
        missing = [c for c in self.columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"{len(missing)} columns seen in fit are missing, e.g. {missing[:5]}")
        return X.loc[:, self.columns_]

    def get_feature_names_out(self, input_features=None):
        return pd.Index(self.columns_).to_numpy(dtype=object)

    def report(self):
        """One-line summary of what fit() dropped."""
        return (f"DropMissingConstant: {self.n_features_in_} columns in, "
                f"{len(self.dropped_missing_)} dropped for missing > {self.missing_threshold:.0%}, "
                f"{len(self.dropped_constant_)} dropped as constant, "
                f"{len(self.columns_)} kept")


class Imputer(BaseEstimator, TransformerMixin):
    """Fill missing values; fitted on the training data only.

    method
      "knn"            KNNImputer(n_neighbors=n_neighbors)        (default)
      "mean", "median", "most_frequent"
                       SimpleImputer(strategy=method)
      "mice"           IterativeImputer(max_iter=max_iter, n_nearest_features=n_nearest_features,
                                        random_state=random_state)

    transform() returns a DataFrame with the same columns and index as its input.
    Columns that are all NaN in the training data are kept (filled with 0 by the
    underlying imputer) so the column set never changes.
    """

    METHODS = ("knn", "mean", "median", "most_frequent", "mice")

    def __init__(self, method="knn", n_neighbors=config.KNN_K, max_iter=config.MICE_MAX_ITER,
                 n_nearest_features=config.MICE_N_NEAREST, random_state=config.SEED):
        self.method = method
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.n_nearest_features = n_nearest_features
        self.random_state = random_state

    def _make_imputer(self):
        if self.method == "knn":
            return KNNImputer(n_neighbors=self.n_neighbors, keep_empty_features=True)
        if self.method in ("mean", "median", "most_frequent"):
            return SimpleImputer(strategy=self.method, keep_empty_features=True)
        if self.method == "mice":
            return IterativeImputer(max_iter=self.max_iter, n_nearest_features=self.n_nearest_features,
                                    random_state=self.random_state, keep_empty_features=True)
        raise ValueError(f"unknown method {self.method!r}, choose from {self.METHODS}")

    def fit(self, X, y=None):
        X = _check_frame(X, "Imputer")
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        self.imputer_ = self._make_imputer().fit(X.to_numpy())
        return self

    def transform(self, X):
        X = _check_frame(X, "Imputer")
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("columns differ from the ones seen in fit")
        filled = self.imputer_.transform(X.to_numpy())
        return pd.DataFrame(filled, columns=X.columns, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_.astype(object)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop one column of every highly correlated pair.

    fit(X)
      Compute |Pearson r| on the training data, then walk the columns in order:
      a column is kept unless its |r| with an earlier *kept* column is
      > threshold. So each dropped column is explained by a column that stays.
    transform(X)
      keep the columns that survived fit, in the same order.

    Attributes after fit
      columns_       kept column names
      dropped_       dropped column names
      dropped_by_    {dropped column: (kept column it correlates with most, |r|)}
    """

    def __init__(self, threshold=config.CORR_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = _check_frame(X, "CorrelationFilter")
        if X.isna().any().any():
            raise ValueError("CorrelationFilter expects data without NaN; impute first")
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]

        r = np.abs(np.corrcoef(X.to_numpy(), rowvar=False))
        r = np.nan_to_num(r, nan=0.0)          # a constant column correlates with nothing

        kept, dropped_by = [], {}
        for j in range(r.shape[0]):
            if kept:
                r_kept = r[j, kept]            # kept columns are all earlier: upper triangle
                best = int(np.argmax(r_kept))
                if r_kept[best] > self.threshold:
                    dropped_by[X.columns[j]] = (X.columns[kept[best]], float(r_kept[best]))
                    continue
            kept.append(j)

        self.columns_ = list(X.columns[kept])
        self.dropped_ = list(dropped_by)
        self.dropped_by_ = dropped_by
        return self

    def transform(self, X):
        X = _check_frame(X, "CorrelationFilter")
        missing = [c for c in self.columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"{len(missing)} columns seen in fit are missing, e.g. {missing[:5]}")
        return X.loc[:, self.columns_]

    def get_feature_names_out(self, input_features=None):
        return pd.Index(self.columns_).to_numpy(dtype=object)

    def report(self):
        """One-line summary of what fit() dropped."""
        return (f"CorrelationFilter: {self.n_features_in_} columns in, "
                f"{len(self.dropped_)} dropped for |r| > {self.threshold}, {len(self.columns_)} kept")


def _check_frame(X, name):
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"{name} expects a pandas DataFrame")
    return X
