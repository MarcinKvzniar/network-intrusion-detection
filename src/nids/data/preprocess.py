import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder


def encode(train, test, seed=0):
    "Numeric arrays with each categorical attribute replaced by P(attack | category) from train"
    columns = list(train.categorical)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    encoder = TargetEncoder(target_type="binary", cv=folds)
    
    X_train, X_test = train.X.copy(), test.X.copy()
    X_train[columns] = encoder.fit_transform(train.X[columns], train.y)
    X_test[columns] = encoder.transform(test.X[columns])

    return X_train.to_numpy(float), X_test.to_numpy(float)


def signed_log(X, skip=()):
    "sign(x) * log(1 + |x|) on every column of X except the columns in skip"
    transformed = np.sign(X) * np.log1p(np.abs(X))
    transformed[:, list(skip)] = X[:, list(skip)]

    return transformed
