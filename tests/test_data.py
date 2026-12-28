import numpy as np
import pandas as pd
import pytest

from nids.data import load_unsw
from nids.data.preprocess import encode, signed_log
from nids.data.report import unsw_report
from nids.data.unsw import FILES, RAW

COLUMNS = ["id", "dur", "proto", "service", "state", "sbytes", "attack_cat", "label"]
ROWS = [
    (1, 0.1, "tcp", "-", "FIN", 100, "Normal", 0),
    (2, 0.1, "tcp", "-", "FIN", 100, "Normal", 0),  # repeat of the row above
    (3, 0.2, "udp", "dns", "INT", 50, "Generic", 1),
    (4, 0.3, "tcp", "http", "FIN", 900, "Exploits", 1),
    (5, 0.3, "tcp", "http", "FIN", 900, "Normal", 0),  # same inputs, other label: kept
]


@pytest.fixture
def raw_dir(tmp_path):
    "Folder with tiny training and testing CSVs that start with a BOM like the real files"
    for name in FILES.values():
        pd.DataFrame(ROWS, columns=COLUMNS).to_csv(
            tmp_path / name, index=False, encoding="utf-8-sig"
        )

    return tmp_path


def test_loader_drops_non_inputs_and_repeated_training_rows(raw_dir):
    "id, attack_cat and label are not inputs, and repeated training rows appear once"
    train = load_unsw("train", raw_dir=raw_dir)
    assert train.features == ["dur", "proto", "service", "state", "sbytes"]
    np.testing.assert_array_equal(train.y, [0, 1, 1, 0])
    np.testing.assert_array_equal(train.groups, ["Normal", "Generic", "Exploits", "Normal"])
    assert train.X.loc[0, "service"] == "-"


def test_loader_keeps_the_testing_set_whole(raw_dir):
    "Repeated rows are kept in the testing set"
    assert len(load_unsw("test", raw_dir=raw_dir)) == len(ROWS)


def test_report_counts_duplicates_conflicts_and_overlap(raw_dir):
    "Counts for the tiny files, where the training and testing files are identical"
    report = unsw_report(raw_dir=raw_dir)
    assert report["train"]["rows"] == 5 and report["train_without_duplicates"]["rows"] == 4
    assert report["train_without_duplicates"]["attack_share"] == 0.5
    assert report["train_rows_with_same_features_and_other_label"] == 2
    assert report["test_duplicate_rows"] == 1
    assert report["test_rows_present_in_train"] == 5
    assert report["constant_features_train"] == []


def test_encode_gives_one_numeric_column_per_attribute(raw_dir):
    "Target encoding keeps the number of columns and handles a category unseen in training"
    data = load_unsw("test", raw_dir=raw_dir)
    train = data.subset(np.tile(np.arange(len(data)), 10))  # enough rows for 5-fold cross-fitting
    test = data.subset([0, 2])
    test.X.loc[0, "proto"] = "never-seen"
    X_train, X_test = encode(train, test)
    assert X_train.shape == (50, 5) and X_test.shape == (2, 5)
    assert np.isfinite(X_train).all() and np.isfinite(X_test).all()
    np.testing.assert_array_equal(X_test[:, 0], [0.1, 0.2])  # numeric columns pass unchanged
    assert 0 < X_test[0, 1] < 1  # an unseen category gets the training attack rate


def test_signed_log_is_monotone_and_odd():
    "signed_log keeps the order of values and satisfies f(-x) = -f(x)"
    x = np.array([[-1e9], [-5.0], [-1.0], [0.0], [1.0], [5.0], [1e9]])
    assert np.all(np.diff(signed_log(x)[:, 0]) > 0)
    np.testing.assert_allclose(signed_log(x), -signed_log(-x))


def test_signed_log_skips_the_given_columns():
    "Columns passed in skip are returned unchanged"
    X = np.array([[1e6, 0.25, -1e3], [0.0, 0.75, 5.0]])
    transformed = signed_log(X, skip=[1])
    np.testing.assert_array_equal(transformed[:, 1], X[:, 1])
    np.testing.assert_allclose(transformed[:, [0, 2]], signed_log(X[:, [0, 2]]))


@pytest.mark.skipif(not (RAW / FILES["train"]).exists(), reason="UNSW-NB15 not downloaded")
def test_real_unsw_has_42_inputs_and_both_classes():
    "Downloaded UNSW-NB15 files have 42 inputs, both classes and no missing values"
    for split in FILES:
        data = load_unsw(split)
        assert len(data.features) == 42
        assert set(data.y) == {0, 1}
        assert data.X.notna().all().all()
