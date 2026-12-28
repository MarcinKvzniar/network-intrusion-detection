from pathlib import Path

import pandas as pd


def sufficient_ks(cv_dir, selector, classifiers, tolerance):
    "For each classifier, [smallest k whose mean CV F1 is within tolerance of all features], or []"
    baseline = mean_f1(cv_dir, "all_features", classifiers)
    means = mean_f1(cv_dir, selector, classifiers)

    chosen = {}
    for classifier in classifiers:
        lowest = baseline[classifier].iloc[0] - tolerance
        ks = means[classifier].index[means[classifier] >= lowest]
        chosen[classifier] = [int(ks.min())] if len(ks) > 0 else []

    return chosen


def mean_f1(cv_dir, selector, classifiers):
    "Mean F1 over the folds for each k, as one Series per classifier"
    path = Path(cv_dir) / f"{selector}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the cross-validation config first")

    results = pd.read_csv(path)
    missing = set(classifiers) - set(results["classifier"])
    if missing:
        raise ValueError(f"{path} has no results for: {', '.join(sorted(missing))}")

    return {
        classifier: results[results["classifier"] == classifier].groupby("k")["f1"].mean()
        for classifier in classifiers
    }
