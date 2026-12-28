import json

import numpy as np
import pandas as pd
import pytest

from nids.data import Dataset
from nids.data.preprocess import signed_log
from nids.evaluation import cv_5x2, detection_metrics, experiment, folds
from nids.evaluation.machine import machine_info
from nids.evaluation.sufficient import sufficient_ks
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
    scores = [0.1, 0.2, 0.6, 0.7, 0.8, 0.3, 0.9]
    metrics = detection_metrics([0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 0, 1], scores)
    assert metrics["precision"] == pytest.approx(3 / 4)
    assert metrics["recall"] == pytest.approx(3 / 4)
    assert metrics["f1"] == pytest.approx(3 / 4)
    assert metrics["false_positive_rate"] == pytest.approx(1 / 3)
    assert metrics["balanced_accuracy"] == pytest.approx((3 / 4 + 2 / 3) / 2)
    assert metrics["mcc"] == pytest.approx((3 * 2 - 1 * 1) / 12)
    assert metrics["roc_auc"] == pytest.approx(11 / 12)
    assert metrics["pr_auc"] == pytest.approx((1 + 1 + 1 + 4 / 5) / 4)


def test_detection_metrics_without_positive_predictions():
    "No predicted attacks gives zero precision and F1 instead of an error"
    metrics = detection_metrics([0, 1], [0, 0], [0.1, 0.2])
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


def write_cv(folder, selector, f1):
    "CV results of one selector, two folds around each mean F1 in f1[classifier][k]"
    rows = [
        {"selector": selector, "classifier": classifier, "k": k, "f1": mean + shift}
        for classifier, means in f1.items()
        for k, mean in means.items()
        for shift in (-0.02, 0.02)
    ]
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / f"{selector}.csv", index=False)


def test_sufficient_k_is_the_smallest_within_tolerance_for_each_classifier(tmp_path):
    "k is chosen separately for each classifier, and no k is returned when none is sufficient"
    write_cv(tmp_path, "all_features", {"dt": {42: 0.90}, "lr": {42: 0.90}, "rf": {42: 0.95}})
    write_cv(
        tmp_path,
        "fcq",
        {
            "dt": {1: 0.80, 3: 0.895, 5: 0.92},
            "lr": {1: 0.80, 3: 0.88, 5: 0.891},
            "rf": {1: 0.80, 3: 0.88, 5: 0.93},
        },
    )
    ks = sufficient_ks(tmp_path, "fcq", ["dt", "lr", "rf"], 0.01)
    assert ks == {"dt": [3], "lr": [5], "rf": []}


def test_sufficient_k_needs_cv_results_of_every_classifier(tmp_path):
    "A classifier that the CV run did not cover is an error, not a silently skipped row"
    write_cv(tmp_path, "all_features", {"dt": {42: 0.90}})
    write_cv(tmp_path, "fcq", {"dt": {1: 0.90}})
    with pytest.raises(ValueError, match="lr"):
        sufficient_ks(tmp_path, "fcq", ["dt", "lr"], 0.01)


def test_final_test_uses_every_seed_and_only_the_k_chosen_in_cv(tmp_path, monkeypatch):
    "The holdout run has one row per seed and classifier, each at its own k from CV"
    monkeypatch.setattr(experiment, "load", lambda name, split: toy_dataset(seed=len(split)))
    write_cv(tmp_path / "cv", "all_features", {"dt": {2: 0.9}, "lr": {2: 0.9}})
    write_cv(tmp_path / "cv", "f_test", {"dt": {1: 0.9, 2: 0.9}, "lr": {1: 0.5, 2: 0.9}})
    config = {
        "dataset": "toy",
        "holdout": True,
        "seeds": [0, 1, 2],
        "ks_from": "cv",
        "tolerance": 0.01,
        "classifiers": ["dt", "lr"],
        "selectors": ["all_features", "f_test"],
    }
    results = experiment.run("final", config, results_dir=tmp_path)
    counts = results.groupby(["selector", "classifier", "k"])["seed"].apply(list).to_dict()
    assert counts == {
        ("all_features", "dt", 2): [0, 1, 2],
        ("all_features", "lr", 2): [0, 1, 2],
        ("f_test", "dt", 1): [0, 1, 2],
        ("f_test", "lr", 2): [0, 1, 2],
    }
    assert results[["mcc", "roc_auc", "pr_auc"]].notna().all().all()


def test_machine_info_names_the_cpu_and_memory():
    "machine.json can be written and has a CPU model and a positive memory size"
    info = json.loads(json.dumps(machine_info()))
    assert info["cpu"] and info["ram_gb"] > 0
