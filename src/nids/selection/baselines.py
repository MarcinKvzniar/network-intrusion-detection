"""Reference and existing feature selection methods."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif

from ..data.preprocess import signed_log
from .base import greedy, quotient, rank


def all_features(X, y, k, *, groups=None, seed=0, categorical=()):
    "Every feature, in column order"
    return np.arange(X.shape[1])


def random(X, y, k, *, groups=None, seed=0, categorical=()):
    "Random ranking"
    return np.random.default_rng(seed).permutation(X.shape[1])[:k]


def f_test(X, y, k, *, groups=None, seed=0, categorical=()):
    "Ranking by the ANOVA F-statistic"
    return rank(f_classif(X, y)[0], k)


def mutual_info(X, y, k, *, groups=None, seed=0, categorical=()):
    "Ranking by mutual information with the label"
    return rank(mutual_info_classif(X, y, random_state=seed), k)


def fcq(X, y, k, *, groups=None, seed=0, categorical=(), transform=False):
    "FCQ (Ding & Peng 2005): F-statistic over the mean absolute Pearson correlation"
    if transform:
        X = signed_log(X, skip=categorical)
    correlation = np.abs(np.corrcoef(X, rowvar=False))

    def dependence(feature, candidates):
        return correlation[feature, candidates]

    return greedy(f_classif(X, y)[0], k, dependence, quotient)


def rf_importance(X, y, k, *, groups=None, seed=0, categorical=()):
    "Ranking by random forest impurity importance"
    forest = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed).fit(X, y)

    return rank(forest.feature_importances_, k)
