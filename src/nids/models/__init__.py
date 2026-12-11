"""Classifiers."""

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..data.preprocess import signed_log

CLASSIFIERS = {
    "lr": LogisticRegression(max_iter=1000),
    "dt": DecisionTreeClassifier(),
    "rf": RandomForestClassifier(n_estimators=100, n_jobs=1),
    "knn": KNeighborsClassifier(n_neighbors=5, n_jobs=1),
}


def make_model(name, seed=0, categorical=()):
    "Pipeline of signed_log (except categorical columns), standard scaling and the classifier"
    classifier = clone(CLASSIFIERS[name])
    if "random_state" in classifier.get_params():
        classifier.set_params(random_state=seed)

    return Pipeline(
        [
            ("log", FunctionTransformer(signed_log, kw_args={"skip": list(categorical)})),
            ("scale", StandardScaler()),
            ("classifier", classifier),
        ]
    )


__all__ = ["CLASSIFIERS", "make_model"]
