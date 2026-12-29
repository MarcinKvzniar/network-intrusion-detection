import statistics
import time

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)


def detection_metrics(y_true, y_pred, scores):
    "Binary detection metrics with attack (1) as the positive class; scores are P(attack)"
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    false_positive_rate = fp / (fp + tn) if fp + tn > 0 else 0.0

    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": false_positive_rate,
        "balanced_accuracy": (recall + 1 - false_positive_rate) / 2,
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
    }


def timed(function, *args, repeats=1, **kwargs):
    "Result of function(*args, **kwargs) and its median wall-clock time in seconds"
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        times.append(time.perf_counter() - start)

    return result, statistics.median(times)
