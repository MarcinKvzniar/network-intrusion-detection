# Network Intrusion Detection: Feature Selection

University group project studying how feature selection affects the detection performance and computational cost of machine learning-based network intrusion detection. 
Benchmark methods on the [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) dataset.

The specific method is still to be decided.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Download the dataset manually into `data/raw/`. The `data/` folder is not tracked by git, so create it after cloning.

## Project structure

- `src/nids/`: data preprocessing, feature selection, models and evaluation
- `scripts/`: experiment entry points
- `configs/`: experiment configurations
- `notebooks/`: exploration
- `results/`: metrics tables and figures
- `tests/`: tests
