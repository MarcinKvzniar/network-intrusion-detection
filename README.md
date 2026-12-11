# Network Intrusion Detection: Feature Selection

University group project studying how feature selection affects the detection performance and computational cost of machine learning-based network intrusion detection. 
Benchmark methods on UNSW-NB15, CIC-IDS2017 and TON_IoT.

The specific method is still to be decided.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Datasets

Download the datasets manually into `data/raw/`. The `data/` folder is not tracked by git, so create it after cloning.

### UNSW-NB15

Go to the [UNSW-NB15 page](https://research.unsw.edu.au/projects/unsw-nb15-dataset), open the **HERE** link, then **CSV Files** → **Training and Testing Sets**, and download both files:

- `UNSW_NB15_training-set.csv`
- `UNSW_NB15_testing-set.csv`

### CIC-IDS2017

TODO: download path from the [CIC-IDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html).

- TODO: files to download

### TON_IoT

TODO: download path from the [TON_IoT page](https://research.unsw.edu.au/projects/toniot-datasets).

- TODO: files to download

## Project structure

- `src/nids/`: data preprocessing, feature selection, models and evaluation
- `configs/`: experiment configurations
- `scripts/`: experiment entry point
- `results/`: metrics tables and figures
- `tests/`: tests
