from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Dataset:
    "Network flows in the same form for every source dataset"

    X: pd.DataFrame  # input attributes only
    y: np.ndarray  # 0 = normal, 1 = attack
    groups: np.ndarray  # traffic category, used only for stratification
    categorical: tuple[str, ...]  # names of the categorical attributes

    def __len__(self):
        return len(self.y)

    @property
    def features(self):
        return list(self.X.columns)

    def subset(self, rows):
        return Dataset(
            X=self.X.iloc[rows].reset_index(drop=True),
            y=self.y[rows],
            groups=self.groups[rows],
            categorical=self.categorical,
        )
