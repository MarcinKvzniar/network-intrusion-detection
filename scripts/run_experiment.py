"""Run experiments from YAML configs: uv run python scripts/run_experiment.py configs/smoke.yaml"""

import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import yaml  # noqa: E402

from nids.evaluation.experiment import run  # noqa: E402


def main():
    paths = [Path(argument) for argument in sys.argv[1:]]
    if not paths:
        sys.exit("usage: run_experiment.py CONFIG [CONFIG ...]")

    for path in paths:
        experiment = yaml.safe_load(path.read_text())
        results = run(path.stem, experiment)
        summary = results.groupby(["selector", "k", "classifier"])["f1"].agg(["mean", "std"])
        print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
