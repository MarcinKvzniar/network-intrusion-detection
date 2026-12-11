import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold


def cv_5x2(groups, seed=0):
    "5x2 cross-validation stratified by traffic category: ten (train rows, test rows) pairs"
    cv = RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=seed)

    return list(cv.split(np.zeros(len(groups)), groups))


def folds(train, test=None, seed=0):
    "Yield (fold, train part, test part): 5x2 CV on train, or one fold when test is given"
    if test is not None:
        yield 0, train, test
        return
    
    for fold, (train_rows, test_rows) in enumerate(cv_5x2(train.groups, seed)):
        yield fold, train.subset(train_rows), train.subset(test_rows)
