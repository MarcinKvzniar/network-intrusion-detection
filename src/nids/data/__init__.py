"""Dataset loading and preprocessing."""

from .dataset import Dataset
from .unsw import load_unsw

LOADERS = {"unsw": load_unsw}


def load(name, split):
    "Load the 'train' or 'test' split of a dataset by name"
    return LOADERS[name](split)


__all__ = ["LOADERS", "Dataset", "load", "load_unsw"]
