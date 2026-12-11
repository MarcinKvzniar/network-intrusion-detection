import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import load
from ..data.preprocess import encode
from ..models import make_model
from ..selection import SELECTORS
from ..selection.dcor_fcq import dcor_1d
from .metrics import detection_metrics, timed
from .splits import folds

RESULTS = Path(__file__).parents[3] / "results"
PREDICT_REPEATS = 5


def run(name, experiment, results_dir=RESULTS):
    "Run an experiment and return its rows; a selector whose CSV already exists is not rerun"
    out = Path(results_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    machine = {"platform": platform.platform(), "cpus": os.cpu_count()}
    (out / "machine.json").write_text(json.dumps(machine, indent=2))

    train = load(experiment["dataset"], "train")
    test = load(experiment["dataset"], "test") if experiment["holdout"] else None
    dcor_1d(np.arange(10.0), np.arange(10.0))

    tables = []
    for selector in experiment["selectors"]:
        path = out / f"{selector}.csv"
        if not path.exists():
            print(f"{name}: {selector}", flush=True)
            rows = evaluate(experiment, selector, train, test)
            pd.DataFrame(rows).to_csv(path, index=False)
        tables.append(pd.read_csv(path))

    return pd.concat(tables, ignore_index=True)


def evaluate(experiment, selector, train, test):
    "One row per fold, subset size k and classifier for one selector"
    seed = experiment["seed"]
    rows = []
    for fold, train_part, test_part in folds(train, test, seed):
        X_train, X_test = encode(train_part, test_part, seed)
        names = train_part.features
        categorical = [j for j, name in enumerate(names) if name in train_part.categorical]

        ranking, select_time = timed(
            SELECTORS[selector],
            X_train,
            train_part.y,
            max(experiment["ks"]),
            groups=train_part.groups,
            seed=seed + fold,
            categorical=categorical,
        )
        
        if selector == "all_features":
            ks = [len(ranking)]
        else:
            ks = [k for k in experiment["ks"] if k <= len(ranking)]

        for k in ks:
            selected = list(ranking[:k])
            selected_categorical = [i for i, j in enumerate(selected) if j in categorical]
            for classifier in experiment["classifiers"]:
                model = make_model(classifier, seed + fold, selected_categorical)
                _, fit_time = timed(model.fit, X_train[:, selected], train_part.y)
                predictions, predict_time = timed(
                    model.predict, X_test[:, selected], repeats=PREDICT_REPEATS
                )
                metrics = detection_metrics(test_part.y, predictions)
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
