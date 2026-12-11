import numpy as np
import pandas as pd
import pytest

from nids.data import Dataset
from nids.data.preprocess import signed_log
from nids.evaluation import cv_5x2, detection_metrics, folds
from nids.models import CLASSIFIERS, make_model


def toy_dataset(n=400, seed=0):
    "Random features with an imbalanced binary label and three attack categories"
    rng = np.random.default_rng(seed)
    groups = rng.choice(["Normal", "DoS", "Worms"], n, p=[0.6, 0.3, 0.1])
    X = pd.DataFrame({"a": rng.normal(size=n), "proto": rng.choice(["tcp", "udp"], n)})

    return Dataset(X=X, y=(groups != "Normal").astype(int), groups=groups, categorical=("proto",))


def test_5x2_halves_partition_the_data_and_keep_categories():
    "Each repeat splits the rows into two disjoint halves with the same category counts"
    data = toy_dataset()
    splits = cv_5x2(data.groups)
    assert len(splits) == 10
    for train_rows, test_rows in splits:
        assert len(np.intersect1d(train_rows, test_rows)) == 0
        assert len(train_rows) + len(test_rows) == len(data)
        for group in np.unique(data.groups):
            in_train = (data.groups[train_rows] == group).sum()
            in_test = (data.groups[test_rows] == group).sum()
            assert abs(in_train - in_test) <= 1


def test_folds_without_and_with_a_test_set():
    "Without a test set there are 10 CV folds; with one, a single fold on both whole sets"
    data = toy_dataset()
    assert len(list(folds(data))) == 10
    [(fold, train, test)] = folds(data, toy_dataset(seed=1))
    assert fold == 0 and len(train) == len(test) == 400


def test_detection_metrics():
    "Metrics agree with counts worked out by hand"
    metrics = detection_metrics([0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 0, 1])
    assert metrics["precision"] == pytest.approx(3 / 4)
    assert metrics["recall"] == pytest.approx(3 / 4)
    assert metrics["f1"] == pytest.approx(3 / 4)
    assert metrics["false_positive_rate"] == pytest.approx(1 / 3)
    assert metrics["balanced_accuracy"] == pytest.approx((3 / 4 + 2 / 3) / 2)


def test_detection_metrics_without_positive_predictions():
    "No predicted attacks gives zero precision and F1 instead of an error"
    metrics = detection_metrics([0, 1], [0, 0])
    assert metrics["precision"] == 0 and metrics["f1"] == 0


@pytest.mark.parametrize("name", sorted(CLASSIFIERS))
def test_model_applies_log_to_numeric_columns_only(name):
    "The classifier pipeline log-transforms numeric columns and leaves encoded ones as they are"
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    X = np.column_stack([rng.lognormal(10, 3, 200) * (1 + y), rng.uniform(0, 1, 200)])
    model = make_model(name, categorical=[1]).fit(X, y)
    np.testing.assert_allclose(model[:1].transform(X), signed_log(X, skip=[1]))
    assert model.predict(X).shape == (200,)
