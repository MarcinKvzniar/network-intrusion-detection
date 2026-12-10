import importlib

import numpy as np
import pytest
from sklearn.feature_selection import f_classif
from sklearn.metrics import mutual_info_score

from nids.data.preprocess import signed_log
from nids.selection import SELECTORS
from nids.selection.base import greedy, quotient, stratified_subsample
from nids.selection.dcor_fcq import dcor_1d, dcor_fcq
from nids.selection.mutual_information import discretise, mutual_information


def dcov(A, B):
    "Distance covariance from two double-centred distance matrices"
    return np.sqrt(max((A * B).mean(), 0))


def dcor_by_definition(u, v):
    "Distance correlation as in the report: distance matrices, double centring, mean product"
    a = np.abs(u[:, None] - u)
    b = np.abs(v[:, None] - v)
    A = a - a.mean(axis=0) - a.mean(axis=1)[:, None] + a.mean()
    B = b - b.mean(axis=0) - b.mean(axis=1)[:, None] + b.mean()

    return dcov(A, B) / np.sqrt(dcov(A, A) * dcov(B, B))


def bimodal_example(n=2000, seed=0):
    "First example of the report: a separating feature with equal class means, and a weak one"
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    side = rng.choice([-1, 1], n)
    bimodal = np.where(y == 1, side * rng.uniform(3, 5, n), rng.uniform(-1, 1, n))
    weak = 0.3 * y + rng.normal(size=n)

    return np.column_stack([weak, bimodal]), y


def test_dcor_matches_the_report_definition():
    "The fast dcor_1d gives the same value as the formula from the report"
    rng = np.random.default_rng(0)
    u = rng.normal(size=300)
    for v in [u**2 + 0.1 * rng.normal(size=300), rng.normal(size=300), 3 * u + 1]:
        assert dcor_1d(u, v) == pytest.approx(dcor_by_definition(u, v), abs=1e-10)


def test_dcor_of_a_constant_is_zero():
    "A constant feature has zero distance correlation with anything"
    assert dcor_1d(np.ones(50), np.arange(50.0)) == 0


def test_dcor_sees_nonlinear_dependence_that_pearson_misses():
    "x and x^2 on a symmetric interval: Pearson is near zero, dCor is not"
    x = np.random.default_rng(0).uniform(-1, 1, 2000)
    assert abs(np.corrcoef(x, x**2)[0, 1]) < 0.05
    assert dcor_1d(x, x**2) > 0.4


def test_bimodal_feature_is_missed_by_f_test_but_found_by_dcor_fcq():
    "F-test and FCQ pick the weak feature first, dCor-FCQ the separating one"
    X, y = bimodal_example()
    assert f_classif(X, y)[0][1] < 1
    assert SELECTORS["f_test"](X, y, 1)[0] == 0
    assert SELECTORS["fcq"](X, y, 1)[0] == 0
    assert dcor_fcq(X, y, 1)[0] == 1


@pytest.mark.parametrize("seed", range(3))
def test_dcor_fcq_penalises_nonlinear_redundancy(seed):
    "After x, FCQ takes the redundant x^2; dCor-FCQ takes the weaker but independent z"
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, 3000)
    y = (x + x**2 + 0.3 * rng.normal(size=3000) > 0.4).astype(int)
    z = 0.3 * y + rng.normal(size=3000)
    X = np.column_stack([x, x**2, z])
    np.testing.assert_array_equal(SELECTORS["fcq"](X, y, 3), [0, 1, 2])
    np.testing.assert_array_equal(dcor_fcq(X, y, 3, transform=False), [0, 2, 1])


def test_dcor_fcq_does_not_transform_categorical_columns(monkeypatch):
    "dCor-FCQ log-transforms numeric columns and passes categorical ones unchanged"
    module = importlib.import_module("nids.selection.dcor_fcq")
    seen = []
    monkeypatch.setattr(module, "dcor_1d", lambda u, v: seen.append(u.copy()) or 0.0)
    X = np.array([[1e6, 0.25], [0.0, 0.75], [3.0, 0.5]])
    dcor_fcq(X, np.array([0, 1, 1]), 1, categorical=[1], subsample_size=None)
    np.testing.assert_allclose(seen[0], signed_log(X)[:, 0])
    np.testing.assert_array_equal(seen[1], X[:, 1])


def test_quotient_greedy_prefers_low_redundancy():
    "A less relevant but independent feature beats a redundant one"
    relevance = [1.0, 0.9, 0.5]
    dependence = np.array([[1, 0.99, 0], [0.99, 1, 0], [0, 0, 1]])
    ranking = greedy(relevance, 3, lambda feature, others: dependence[feature, others], quotient)
    np.testing.assert_array_equal(ranking, [0, 2, 1])


def test_stratified_subsample_keeps_category_proportions():
    "The subsample keeps category proportions, and no size means all rows"
    groups = np.repeat(["Normal", "DoS", "Worms"], [6000, 3000, 1000])
    rows = stratified_subsample(groups, 1000)
    assert len(np.unique(rows)) == 1000
    assert sorted(np.unique(groups[rows], return_counts=True)[1]) == [100, 300, 600]
    np.testing.assert_array_equal(stratified_subsample(groups, None), np.arange(len(groups)))


def test_discretise_gives_equal_frequency_bins_and_keeps_ties_together():
    "Distinct values fill 10 equal bins in order, and a value repeated in most rows gets one bin"
    x = np.arange(1000.0)
    codes = discretise(np.column_stack([x, np.where(x < 900, 0.0, x)]))
    np.testing.assert_array_equal(np.bincount(codes[:, 0]), [100] * 10)
    assert np.all(np.diff(codes[:, 0]) >= 0)
    assert len(np.unique(codes[:900, 1])) == 1


def test_mutual_information_matches_sklearn():
    "Binned MI agrees with sklearn's mutual_info_score"
    rng = np.random.default_rng(0)
    a = rng.integers(0, 10, 5000)
    for b in [a, (a + rng.integers(0, 3, 5000)) % 10, rng.integers(0, 4, 5000)]:
        assert mutual_information(a, b) == pytest.approx(mutual_info_score(a, b))


@pytest.mark.parametrize("name", ["mrmr", "mrmr_quotient", "mifs", "fmifs"])
def test_mutual_information_selectors_skip_a_copy_of_the_best_feature(name):
    "After x, the MI selectors take the weaker but independent z, not a noisy copy of x"
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    y = (x + 0.5 * rng.normal(size=5000) > 0).astype(int)
    z = 0.5 * y + rng.normal(size=5000)
    X = np.column_stack([x, x + 0.01 * rng.normal(size=5000), z])
    assert SELECTORS[name](X, y, 3)[1] == 2


@pytest.mark.parametrize("name", sorted(SELECTORS))
def test_every_selector_returns_a_valid_ranking(name):
    "Every selector returns distinct valid column indices: k of them, or all for all_features"
    X, y = bimodal_example(600)
    rng = np.random.default_rng(1)
    X = np.column_stack([X, rng.normal(size=(600, 4)), rng.uniform(0, 1, 600)])
    groups = np.where(y == 1, rng.choice(["DoS", "Worms"], 600), "Normal")
    ranking = SELECTORS[name](X, y, 5, groups=groups, categorical=[6])
    expected = X.shape[1] if name == "all_features" else 5
    assert len(set(ranking)) == len(ranking) == expected
    assert all(0 <= j < X.shape[1] for j in ranking)
