from pathlib import Path

import pandas as pd

from .dataset import Dataset

RAW = Path(__file__).parents[3] / "data" / "raw"
FILES = {"train": "UNSW_NB15_training-set.csv", "test": "UNSW_NB15_testing-set.csv"}
CATEGORICAL = ("proto", "service", "state")
NOT_INPUTS = ["id", "attack_cat", "label"]


def read_unsw(split, raw_dir=RAW):
    "Official UNSW-NB15 split as published, with every column and row"
    return pd.read_csv(Path(raw_dir) / FILES[split], encoding="utf-8-sig")


def load_unsw(split, raw_dir=RAW):
    "Official UNSW-NB15 split. Repeated rows are dropped from the training set only."
    df = read_unsw(split, raw_dir)
    inputs = df.columns.drop(NOT_INPUTS)
    
    if split == "train":
        df = df.drop_duplicates(subset=[*inputs, "label"]).reset_index(drop=True)

    return Dataset(
        X=df[inputs],
        y=df["label"].to_numpy(),
        groups=df["attack_cat"].to_numpy(),
        categorical=CATEGORICAL,
    )
