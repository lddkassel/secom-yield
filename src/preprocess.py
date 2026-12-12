"""Preprocessing transformers for the SECOM reproduction (arXiv:2406.04533).

Each transformer follows the sklearn fit / transform API, takes and returns a
pandas DataFrame, and learns everything in fit() from the training data only.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (needed for IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline

import config


class DropMissingConstant(BaseEstimator, TransformerMixin):
    """Drop columns that are mostly missing, then columns with a single value.

    fit(X)
      1. drop columns whose missing share is > missing_threshold (if drop_missing)
      2. of the rest, drop columns with only one distinct value, NaN ignored (if drop_constant)
    transform(X)
      keep the columns that survived fit, in the same order.

    Attributes after fit
      columns_            kept column names
      dropped_missing_    columns dropped for missing share
      dropped_constant_   columns dropped for being constant
    """

    def __init__(self, missing_threshold=config.MISSING_THRESHOLD, drop_missing=True, drop_constant=True):
        self.missing_threshold = missing_threshold
        self.drop_missing = drop_missing
        self.drop_constant = drop_constant

    def fit(self, X, y=None):
        X = _check_frame(X, "DropMissingConstant")
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]

        missing_share = X.isna().mean()
        too_missing = (missing_share > self.missing_threshold) & self.drop_missing
        self.dropped_missing_ = list(X.columns[too_missing])

        rest = X.loc[:, ~too_missing]
        constant = (rest.nunique(dropna=True) <= 1) & self.drop_constant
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
      "knn"            KNNImputer(n_neighbors=n_neighbors)        (default: config.IMPUTE_METHOD)
      "mean", "median", "most_frequent"
                       SimpleImputer(strategy=method)
      "mice"           IterativeImputer(max_iter=max_iter, n_nearest_features=n_nearest_features,
                                        random_state=random_state)

    transform() returns a DataFrame with the same columns and index as its input.
    Columns that are all NaN in the training data are kept (filled with 0 by the
    underlying imputer) so the column set never changes.
    """

    METHODS = ("knn", "mean", "median", "most_frequent", "mice")

    def __init__(self, method=config.IMPUTE_METHOD, n_neighbors=config.KNN_K, max_iter=config.MICE_MAX_ITER,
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
        self.imputer_ = self._make_imputer().fit(X.to_numpy(copy=True))  # pandas 3 may give a read-only view
        return self

    def transform(self, X):
        X = _check_frame(X, "Imputer")
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("columns differ from the ones seen in fit")
        filled = self.imputer_.transform(X.to_numpy(copy=True))
        return pd.DataFrame(filled, columns=X.columns, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_.astype(object)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop one column of every highly correlated pair.

    fit(X)
      Compute |Pearson r| on the training data, then walk the columns in order.
      method="kept": a column is dropped if its |r| with an earlier *kept*
                     column is > threshold, so each dropped column is explained
                     by a column that stays.
      method="any":  a column is dropped if its |r| with *any* earlier column
                     (kept or dropped) is > threshold; the usual upper-triangle
                     rule. It drops at least as many columns as "kept".
    transform(X)
      keep the columns that survived fit, in the same order.

    Attributes after fit
      columns_       kept column names
      dropped_       dropped column names
      dropped_by_    {dropped column: (earlier column it correlates with most, |r|)};
                     with method="kept" that column is always a kept one
    """

    METHODS = ("kept", "any")

    def __init__(self, threshold=config.CORR_THRESHOLD, method=config.CORR_METHOD):
        self.threshold = threshold
        self.method = method

    def fit(self, X, y=None):
        X = _check_frame(X, "CorrelationFilter")
        if self.method not in self.METHODS:
            raise ValueError(f"unknown method {self.method!r}, choose from {self.METHODS}")
        if X.isna().any().any():
            raise ValueError("CorrelationFilter expects data without NaN; impute first")
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]

        r = np.abs(np.corrcoef(X.to_numpy(), rowvar=False))
        r = np.nan_to_num(r, nan=0.0)          # a constant column correlates with nothing

        kept, dropped_by = [], {}
        for j in range(r.shape[0]):
            # only earlier columns are compared: upper triangle
            compare = kept if self.method == "kept" else list(range(j))
            if compare:
                r_prev = r[j, compare]
                best = int(np.argmax(r_prev))
                if r_prev[best] > self.threshold:
                    dropped_by[X.columns[j]] = (X.columns[compare[best]], float(r_prev[best]))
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
                f"{len(self.dropped_)} dropped for |r| > {self.threshold} (method={self.method}), "
                f"{len(self.columns_)} kept")


class PaperScaler(BaseEstimator, TransformerMixin):
    """Scale each column with Eq. 3 of the paper: x_hat = 0.5 + (x - mean) / (max - min).

    mean, max and min come from the data seen in fit, ignoring NaN (nanmean /
    nanmax / nanmin), so the scaler can run before imputation. NaN stays NaN.
    On the fit data the observed values of every column then have mean 0.5 and
    range 1. New data can fall outside that range. A column with max == min (or
    no observed value) uses 1 as the denominator.
    """

    def fit(self, X, y=None):
        X = _check_frame(X, "PaperScaler")
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        self.mean_ = X.mean(skipna=True)
        self.max_ = X.max(skipna=True)
        self.min_ = X.min(skipna=True)
        span = self.max_ - self.min_
        self.scale_ = span.where(span.notna() & (span != 0), 1.0)
        return self

    def transform(self, X):
        X = _check_frame(X, "PaperScaler")
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("columns differ from the ones seen in fit")
        return 0.5 + (X - self.mean_) / self.scale_

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_.astype(object)


class GlobalPreprocessor(BaseEstimator, TransformerMixin):
    """Preprocessing fitted on all wafers BEFORE the train/test split
    (config.PREPROCESS_MODE == "before_split"):

        drop high-missing columns -> Imputer -> drop constant columns -> CorrelationFilter

    Uses no labels, but the test rows take part in every fitted choice (which
    columns to drop, the k-NN neighbours used to impute, the correlation matrix).
    Imputation runs on unscaled values here, so k-NN distances are dominated by
    the columns with the largest values.
    """

    def __init__(self, missing_threshold=config.MISSING_THRESHOLD, impute_method=config.IMPUTE_METHOD,
                 corr_threshold=config.CORR_THRESHOLD, corr_method=config.CORR_METHOD):
        self.missing_threshold = missing_threshold
        self.impute_method = impute_method
        self.corr_threshold = corr_threshold
        self.corr_method = corr_method

    def fit(self, X, y=None):
        X = _check_frame(X, "GlobalPreprocessor")
        self.pipeline_ = Pipeline([
            ("drop_missing", DropMissingConstant(missing_threshold=self.missing_threshold, drop_constant=False)),
            ("impute", Imputer(method=self.impute_method)),
            ("drop_constant", DropMissingConstant(drop_missing=False)),
            ("corr", CorrelationFilter(threshold=self.corr_threshold, method=self.corr_method)),
        ]).fit(X)
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return self.pipeline_.transform(_check_frame(X, "GlobalPreprocessor"))

    def get_feature_names_out(self, input_features=None):
        return self.pipeline_.named_steps["corr"].get_feature_names_out()

    @property
    def steps(self):
        return self.pipeline_.named_steps

    def report(self):
        s = self.steps
        return (f"GlobalPreprocessor (all data): raw {self.n_features_in_} "
                f"-> drop missing {len(s['drop_missing'].columns_)} -> impute({self.impute_method}) "
                f"{s['impute'].n_features_in_} -> drop constant {len(s['drop_constant'].columns_)} "
                f"-> corr({self.corr_method}) {len(s['corr'].columns_)}")


class Preprocessor(BaseEstimator, TransformerMixin):
    """Preprocessing fitted on the training data (each CV fold's training part).

    mode (config.PREPROCESS_MODE)
      "fold", "drop_before_split":
          DropMissingConstant -> PaperScaler -> Imputer -> CorrelationFilter.
          Scaling comes before imputation so the k-NN distances are not
          dominated by columns with large values; the scaler ignores NaN.
          Scaling doesn't change Pearson r, so the correlation filter can come last.
      "before_split":
          PaperScaler only; dropping, imputing and the correlation filter
          were already done on all data by GlobalPreprocessor (see data.load_split).

    Every step is fitted on the data passed to fit() only; transform() applies
    the fitted steps. Takes and returns a DataFrame with column names.
    """

    MODES = ("before_split", "drop_before_split", "fold")

    def __init__(self, missing_threshold=config.MISSING_THRESHOLD, impute_method=config.IMPUTE_METHOD,
                 corr_threshold=config.CORR_THRESHOLD, corr_method=config.CORR_METHOD,
                 mode=config.PREPROCESS_MODE):
        self.missing_threshold = missing_threshold
        self.impute_method = impute_method
        self.corr_threshold = corr_threshold
        self.corr_method = corr_method
        self.mode = mode

    def fit(self, X, y=None):
        X = _check_frame(X, "Preprocessor")
        if self.mode not in self.MODES:
            raise ValueError(f"unknown mode {self.mode!r}, choose from {self.MODES}")
        if self.mode == "before_split":
            if X.isna().any().any():
                raise ValueError("mode 'before_split' expects data already imputed by GlobalPreprocessor")
            steps = [("scale", PaperScaler())]
        else:
            steps = [
                ("drop", DropMissingConstant(missing_threshold=self.missing_threshold)),
                ("scale", PaperScaler()),
                ("impute", Imputer(method=self.impute_method)),
                ("corr", CorrelationFilter(threshold=self.corr_threshold, method=self.corr_method)),
            ]
        self.pipeline_ = Pipeline(steps).fit(X)
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return self.pipeline_.transform(_check_frame(X, "Preprocessor"))

    def get_feature_names_out(self, input_features=None):
        return self.pipeline_[-1].get_feature_names_out()

    @property
    def steps(self):
        return self.pipeline_.named_steps

    def report(self):
        """Features left after each fitted step."""
        s = self.steps
        if self.mode == "before_split":
            return f"Preprocessor (mode before_split): scale {s['scale'].n_features_in_}"
        return (f"Preprocessor (mode {self.mode}): raw {self.n_features_in_} -> drop {len(s['drop'].columns_)} "
                f"-> scale {s['scale'].n_features_in_} -> impute({self.impute_method}) "
                f"{s['impute'].n_features_in_} -> corr({self.corr_method}) {len(s['corr'].columns_)}")


def _check_frame(X, name):
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"{name} expects a pandas DataFrame")
    return X
