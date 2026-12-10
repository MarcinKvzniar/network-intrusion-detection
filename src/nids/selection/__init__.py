"""Feature selection methods; each returns the indices of the selected columns, best first."""

from functools import partial

from .baselines import all_features, f_test, fcq, mutual_info, random, rf_importance
from .dcor_fcq import dcor_fcq
from .mutual_information import fmifs, mifs, mrmr, mrmr_quotient

SELECTORS = {
    # references
    "all_features": all_features,
    "random": random,
    # existing methods
    "f_test": f_test,
    "mutual_info": mutual_info,
    "fcq": fcq,
    "rf_importance": rf_importance,
    "mrmr": mrmr,
    "mrmr_quotient": mrmr_quotient,
    "mifs": mifs,
    "fmifs": fmifs,
    # proposed method
    "dcor_fcq": dcor_fcq,
    # ablations of the proposed method
    "dcor_relevance_only": partial(dcor_fcq, redundancy=False),
    "dcor_fcq_no_log": partial(dcor_fcq, transform=False),
    "dcor_fcq_label_strata": partial(dcor_fcq, by_category=False),
    "fcq_log": partial(fcq, transform=True),
    # subsample sizes of the proposed method (dcor_fcq uses 10 000)
    "dcor_fcq_1000": partial(dcor_fcq, subsample_size=1_000),
    "dcor_fcq_2500": partial(dcor_fcq, subsample_size=2_500),
    "dcor_fcq_5000": partial(dcor_fcq, subsample_size=5_000),
    "dcor_fcq_20000": partial(dcor_fcq, subsample_size=20_000),
    "dcor_fcq_all_rows": partial(dcor_fcq, subsample_size=None),
}

__all__ = ["SELECTORS"]
