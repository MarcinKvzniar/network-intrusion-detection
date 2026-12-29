import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import load
from ..data.preprocess import encode
from ..models import make_model
from ..selection import SELECTORS
from ..selection.dcor_fcq import dcor_1d
from .machine import machine_info
from .metrics import detection_metrics, timed
from .splits import folds
from .sufficient import sufficient_ks

RESULTS = Path(__file__).parents[3] / "results"
PREDICT_REPEATS = 5


def run(name, experiment, results_dir=RESULTS):
    "Run an experiment and return its rows; a selector whose CSV already exists is not rerun"
    out = Path(results_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "machine.json").write_text(json.dumps(machine_info(), indent=2))

    train = load(experiment["dataset"], "train")
    test = load(experiment["dataset"], "test") if experiment["holdout"] else None
    dcor_1d(np.arange(10.0), np.arange(10.0))

    tables = []
    for selector in experiment["selectors"]:
        path = out / f"{selector}.csv"
        if not path.exists():
            print(f"{name}: {selector}", flush=True)
            ks = classifier_ks(experiment, selector, results_dir)
            rows = []
            for seed in experiment.get("seeds", [experiment.get("seed", 0)]):
                rows += evaluate(experiment, selector, ks, seed, train, test)
            if not rows:
                print(f"  no k is sufficient for {selector}, skipped", flush=True)
                continue
            pd.DataFrame(rows).to_csv(path, index=False)
        tables.append(pd.read_csv(path))

    return pd.concat(tables, ignore_index=True)


def classifier_ks(experiment, selector, results_dir):
    "Subset sizes to evaluate for each classifier: ks, or the k chosen in the CV run ks_from"
    if selector == "all_features" or "ks_from" not in experiment:
        return {classifier: experiment.get("ks", []) for classifier in experiment["classifiers"]}

    cv_dir = Path(results_dir) / experiment["ks_from"]
    return sufficient_ks(cv_dir, selector, experiment["classifiers"], experiment["tolerance"])


def evaluate(experiment, selector, classifier_ks, seed, train, test):
    "One row per fold, subset size k and classifier for one selector and seed"
    all_ks = sorted({k for ks in classifier_ks.values() for k in ks})
    if selector != "all_features" and not all_ks:
        return []

    rows = []
    for fold, train_part, test_part in folds(train, test, seed):
        X_train, X_test = encode(train_part, test_part, seed)
        names = train_part.features
        categorical = [j for j, name in enumerate(names) if name in train_part.categorical]

        ranking, select_time = timed(
            SELECTORS[selector],
            X_train,
            train_part.y,
            max(all_ks, default=None),
            groups=train_part.groups,
            seed=seed + fold,
            categorical=categorical,
        )
        
        if selector == "all_features":
            ks = [len(ranking)]
            classifier_ks = dict.fromkeys(classifier_ks, ks)
        else:
            ks = [k for k in all_ks if k <= len(ranking)]

        for k in ks:
            selected = list(ranking[:k])
            selected_categorical = [i for i, j in enumerate(selected) if j in categorical]
            for classifier in experiment["classifiers"]:
                if k not in classifier_ks[classifier]:
                    continue
                model = make_model(classifier, seed + fold, selected_categorical)
                _, fit_time = timed(model.fit, X_train[:, selected], train_part.y)
                predictions, predict_time = timed(
                    model.predict, X_test[:, selected], repeats=PREDICT_REPEATS
                )
                scores = model.predict_proba(X_test[:, selected])[:, 1]
                metrics = detection_metrics(test_part.y, predictions, scores)
                print(f"  fold {fold} k={k} {classifier}: f1={metrics['f1']:.4f}", flush=True)
                rows.append(
                    {
                        "dataset": experiment["dataset"],
                        "seed": seed,
                        "fold": fold,
                        "selector": selector,
                        "k": k,
                        "classifier": classifier,
                        "features": ";".join(names[j] for j in selected),
                        "train_size": len(train_part),
                        "test_size": len(test_part),
                        "select_time": select_time,
                        "fit_time": fit_time,
                        "predict_time": predict_time,
                        **metrics,
                    }
                )

    return rows
