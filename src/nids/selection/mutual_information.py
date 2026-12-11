import numpy as np
from scipy.special import entr

from .base import EPSILON, greedy, quotient

BINS = 10
MIFS_BETA = 0.5


def discretise(X, bins=BINS):
    "Equal-frequency bin codes of every column; equal values always share a bin"
    codes = np.empty(X.shape, dtype=int)
    for j in range(X.shape[1]):
        edges = np.unique(np.quantile(X[:, j], np.linspace(0, 1, bins + 1)[1:-1]))
        codes[:, j] = np.searchsorted(edges, X[:, j], side="right")

    return codes


def mutual_information(a, b):
    "Mutual information in nats of two arrays of non-negative integer codes"
    size_b = b.max() + 1
    counts = np.bincount(a * size_b + b, minlength=(a.max() + 1) * size_b)
    joint = counts.reshape(-1, size_b) / len(a)

    return entr(joint.sum(axis=1)).sum() + entr(joint.sum(axis=0)).sum() - entr(joint).sum()


def relevance_and_dependence(X, y):
    "MI of every binned feature with the label, and the pairwise MI function for greedy"
    codes = discretise(X)
    y = np.asarray(y).astype(int)
    relevance = np.array([mutual_information(codes[:, j], y) for j in range(X.shape[1])])

    def dependence(feature, candidates):
        return [mutual_information(codes[:, j], codes[:, feature]) for j in candidates]

    return relevance, dependence


def difference(relevance, dependence_sum, count):
    "MID score: relevance minus the mean dependence on the selected features"
    return relevance - dependence_sum / count


def fmifs_score(relevance, dependence_sum, count):
    "FMIFS score: relevance minus the mean dependence divided by the relevance"
    return relevance - dependence_sum / count / (relevance + EPSILON)


def mrmr(X, y, k, *, groups=None, seed=0, categorical=()):
    "mRMR MID (Peng et al. 2005): MI with the label minus the mean MI with the selected features"
    relevance, dependence = relevance_and_dependence(X, y)

    return greedy(relevance, k, dependence, difference)


def mrmr_quotient(X, y, k, *, groups=None, seed=0, categorical=()):
    "mRMR MIQ (Peng et al. 2005): MI with the label over the mean MI with the selected features"
    relevance, dependence = relevance_and_dependence(X, y)

    return greedy(relevance, k, dependence, quotient)


def mifs(X, y, k, *, groups=None, seed=0, categorical=(), beta=MIFS_BETA):
    "MIFS (Battiti 1994): MI with the label minus beta times the summed MI with selected features"
    relevance, dependence = relevance_and_dependence(X, y)

    def score(relevance, dependence_sum, count):
        return relevance - beta * dependence_sum

    return greedy(relevance, k, dependence, score)


def fmifs(X, y, k, *, groups=None, seed=0, categorical=()):
    "FMIFS (Ambusaidi et al. 2016): like mRMR MID, but each MI term is divided by the relevance"
    relevance, dependence = relevance_and_dependence(X, y)

    return greedy(relevance, k, dependence, fmifs_score)
