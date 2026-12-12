"""Feature selection by voting, for the SECOM reproduction (arXiv:2406.04533).

Several selection methods each vote for the features they pick; a feature is
kept if it gets at least MIN_VOTES votes. Everything is fitted in fit(X, y) on
the data passed in (the training data), and transform() only keeps columns.
"""
import hashlib
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from boruta import BorutaPy
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SequentialFeatureSelector, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from xgboost import XGBClassifier

import config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class VotingSelector(BaseEstimator, TransformerMixin):
    """Run several feature selection methods and keep features with enough votes.

    Methods (one vote each for every feature they select)
      anova     top k_top features by ANOVA F value (f_classif)
      mi        top k_top features by mutual information
      boruta    Boruta with a random forest; confirmed (+ tentative if
                config.BORUTA_INCLUDE_WEAK) features
      rfe_lr    RFE with LogisticRegression, k_top features
      rfe_svc   RFE with LinearSVC, k_top features
      rfe_rf    RFE with RandomForestClassifier, k_top features
      lasso     L1 LogisticRegression, features with a non-zero coefficient
    Only when use_sfs is True (slow):
      sfs_xgb   forward SequentialFeatureSelector with XGBClassifier, K_SFS features
      sfs_svc   forward SequentialFeatureSelector with RBF SVC, K_SFS features

    A method that raises is skipped with a warning and gives no votes.

    Cache: with use_cache, the fitted result is saved with joblib under
    config.CACHE_DIR. The key hashes the training rows (index), the data itself
    (columns, values, y), all config parameters and this selector's parameters,
    so a change to any of them gives a new key. A hit skips all methods.

    Attributes after fit
      selected_     {method: list of selected columns}
      failed_       {method: error message}
      times_        {method: seconds}
      votes_        Series, votes per input column
      vote_table_   DataFrame, input column x method, True where the method picked it
      columns_      kept columns (votes >= min_votes), in input order
      methods_      methods that were run
      cache_        "hit" or "miss" (or "off"), and cache_path_
    """

    METHODS = ("anova", "mi", "boruta", "rfe_lr", "rfe_svc", "rfe_rf", "lasso")
    SFS_METHODS = ("sfs_xgb", "sfs_svc")
    _FITTED = ("feature_names_in_", "n_features_in_", "methods_", "selected_", "failed_",
               "times_", "vote_table_", "votes_", "columns_")

    def __init__(self, k_top=config.K_TOP, min_votes=config.MIN_VOTES, use_sfs=config.USE_SFS,
                 k_sfs=config.K_SFS, random_state=config.SEED, use_cache=config.USE_CACHE,
                 verbose=True):
        self.k_top = k_top
        self.min_votes = min_votes
        self.use_sfs = use_sfs
        self.k_sfs = k_sfs
        self.random_state = random_state
        self.use_cache = use_cache
        self.verbose = verbose

    # ---- selection methods: each returns the list of selected column names ----

    def _top_k(self, scores, columns):
        scores = pd.Series(scores, index=columns).fillna(-np.inf)
        return list(scores.nlargest(min(self.k_top, len(columns))).index)

    def _anova(self, X, y):
        f_values, _ = f_classif(X, y)
        return self._top_k(f_values, X.columns)

    def _mi(self, X, y):
        return self._top_k(mutual_info_classif(X, y, random_state=self.random_state), X.columns)

    def _boruta(self, X, y):
        forest = RandomForestClassifier(max_depth=config.BORUTA_MAX_DEPTH, class_weight="balanced",
                                        n_jobs=-1, random_state=self.random_state)
        boruta = BorutaPy(forest, n_estimators="auto", random_state=self.random_state, verbose=0)
        boruta.fit(X.to_numpy(), y.to_numpy())
        support = boruta.support_ | boruta.support_weak_ if config.BORUTA_INCLUDE_WEAK else boruta.support_
        return list(X.columns[support])

    def _rfe(self, estimator, X, y):
        rfe = RFE(estimator, n_features_to_select=min(self.k_top, X.shape[1]), step=config.RFE_STEP)
        rfe.fit(X, y)
        return list(X.columns[rfe.support_])

    def _rfe_lr(self, X, y):
        return self._rfe(LogisticRegression(max_iter=config.LR_MAX_ITER, class_weight="balanced",
                                            random_state=self.random_state), X, y)

    def _rfe_svc(self, X, y):
        return self._rfe(LinearSVC(class_weight="balanced", max_iter=config.SVC_MAX_ITER,
                                   random_state=self.random_state), X, y)

    def _rfe_rf(self, X, y):
        return self._rfe(RandomForestClassifier(n_estimators=config.RFE_RF_N_ESTIMATORS,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=self.random_state), X, y)

    def _lasso(self, X, y):
        # l1_ratio=1 is the L1 (lasso) penalty; sklearn >= 1.8 deprecates penalty="l1"
        model = LogisticRegression(l1_ratio=1, solver="liblinear", C=config.LASSO_C,
                                   class_weight="balanced", random_state=self.random_state)
        model.fit(X, y)
        return list(X.columns[model.coef_.ravel() != 0])

    def _sfs(self, estimator, X, y):
        sfs = SequentialFeatureSelector(
            estimator, n_features_to_select=min(self.k_sfs, X.shape[1] - 1), direction="forward",
            cv=config.SFS_CV, scoring=config.SFS_SCORING, n_jobs=-1)
        sfs.fit(X, y)
        return list(X.columns[sfs.get_support()])

    def _sfs_xgb(self, X, y):
        # n_jobs=1 per model: SFS already runs the candidate fits in parallel
        model = XGBClassifier(n_estimators=config.SFS_XGB_N_ESTIMATORS, max_depth=config.SFS_XGB_MAX_DEPTH,
                              eval_metric="logloss", random_state=self.random_state, n_jobs=1)
        return self._sfs(model, X, y)

    def _sfs_svc(self, X, y):
        return self._sfs(SVC(kernel="rbf", class_weight="balanced"), X, y)

    # ---- cache ----

    def _cache_key(self, X, y):
        h = hashlib.sha256()
        h.update(pd.util.hash_pandas_object(X.index, index=False).to_numpy().tobytes())
        h.update(json.dumps(list(map(str, X.columns))).encode())
        h.update(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes())
        h.update(pd.util.hash_pandas_object(y, index=False).to_numpy().tobytes())
        cfg = {k: v for k, v in sorted(vars(config).items()) if k.isupper()}
        params = {k: v for k, v in self.get_params().items() if k not in ("verbose", "use_cache")}
        h.update(json.dumps({"config": cfg, "params": params}, sort_keys=True, default=str).encode())
        return h.hexdigest()[:16]

    def _cache_path(self, X, y):
        return PROJECT_ROOT / config.CACHE_DIR / f"voting_selector_{self._cache_key(X, y)}.joblib"

    # ---- sklearn API ----

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("VotingSelector expects a pandas DataFrame")
        if X.isna().any().any():
            raise ValueError("VotingSelector expects data without NaN; impute first (GlobalPreprocessor)")
        y = pd.Series(np.asarray(y), index=X.index)

        self.cache_, self.cache_path_ = "off", None
        if self.use_cache:
            self.cache_path_ = self._cache_path(X, y)
            if self.cache_path_.exists():
                for name, value in joblib.load(self.cache_path_).items():
                    setattr(self, name, value)
                self.cache_ = "hit"
                if self.verbose:
                    print(f"  loaded from cache {self.cache_path_.relative_to(PROJECT_ROOT)}")
                return self
            self.cache_ = "miss"

        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        self.methods_ = self.METHODS + (self.SFS_METHODS if self.use_sfs else ())

        self.selected_, self.failed_, self.times_ = {}, {}, {}
        for name in self.methods_:
            start = time.perf_counter()
            try:
                self.selected_[name] = getattr(self, f"_{name}")(X, y)
            except Exception as e:  # one broken method must not stop the others
                self.failed_[name] = f"{type(e).__name__}: {e}"
                warnings.warn(f"VotingSelector: {name} failed and gives no votes ({self.failed_[name]})")
            self.times_[name] = time.perf_counter() - start
            if self.verbose:
                n = len(self.selected_[name]) if name in self.selected_ else "failed"
                print(f"  {name:<8} {n!s:>6} features  {self.times_[name]:7.1f} s")

        self.vote_table_ = pd.DataFrame(
            {name: X.columns.isin(cols) for name, cols in self.selected_.items()}, index=X.columns)
        self.votes_ = self.vote_table_.sum(axis=1).astype(int).rename("votes")
        self.columns_ = list(X.columns[self.votes_ >= self.min_votes])

        if self.use_cache:
            self.cache_path_.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({name: getattr(self, name) for name in self._FITTED}, self.cache_path_)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("VotingSelector expects a pandas DataFrame")
        missing = [c for c in self.columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"{len(missing)} columns seen in fit are missing, e.g. {missing[:5]}")
        return X.loc[:, self.columns_]

    def get_feature_names_out(self, input_features=None):
        return pd.Index(self.columns_).to_numpy(dtype=object)

    def summary(self):
        """Text summary: features per method, votes per feature, how many are kept."""
        lines = [f"VotingSelector on {self.n_features_in_} features, k_top={self.k_top}, "
                 f"min_votes={self.min_votes}", "", "features selected per method:"]
        for name in self.methods_:
            if name in self.selected_:
                lines.append(f"  {name:<8} {len(self.selected_[name]):>4}   ({self.times_[name]:.1f} s)")
            else:
                lines.append(f"  {name:<8} failed: {self.failed_[name]}")

        lines += ["", "features by number of votes:"]
        counts = self.votes_.value_counts().sort_index(ascending=False)
        for v, n in counts.items():
            mark = "  <- kept" if v >= self.min_votes else ""
            lines.append(f"  {v} votes: {n:>4} features{mark}")

        voted = self.vote_table_[self.votes_ > 0].astype(int)
        voted.insert(0, "votes", self.votes_[self.votes_ > 0])
        voted = voted.sort_values("votes", ascending=False, kind="stable")
        lines += ["", f"votes per feature (features with >= 1 vote, {len(voted)} of {self.n_features_in_}):",
                  voted.to_string()]

        lines += ["", f"kept (>= {self.min_votes} votes): {len(self.columns_)} features",
                  ", ".join(self.columns_)]
        return "\n".join(lines)
