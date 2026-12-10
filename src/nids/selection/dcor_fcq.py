import dcor

from ..data.preprocess import signed_log
from .base import greedy, quotient, rank, stratified_subsample

SUBSAMPLE_SIZE = 10_000


def dcor_1d(u, v):
    "Distance correlation of two float vectors, by the O(n log n) algorithm"
    return float(dcor.distance_correlation(u, v, method="mergesort"))


def dcor_fcq(
    X,
    y,
    k,
    *,
    groups=None,
    seed=0,
    categorical=(),
    subsample_size=SUBSAMPLE_SIZE,
    transform=True,
    redundancy=True,
    by_category=True,
):
    "Proposed method: FCQ with distance correlation as relevance and redundancy"
    strata = groups if by_category and groups is not None else y
    rows = stratified_subsample(strata, subsample_size, seed)
    X = X[rows].astype(float)
    if transform:
        X = signed_log(X, skip=categorical)
    y = y[rows].astype(float)

    relevance = [dcor_1d(X[:, j], y) for j in range(X.shape[1])]
    if not redundancy:
        return rank(relevance, k)

    def dependence(feature, candidates):
        return [dcor_1d(X[:, j], X[:, feature]) for j in candidates]

    return greedy(relevance, k, dependence, quotient)
