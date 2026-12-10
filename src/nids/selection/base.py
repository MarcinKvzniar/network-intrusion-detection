import numpy as np
from sklearn.model_selection import train_test_split

EPSILON = 1e-6


def rank(scores, k):
    "Indices of the k highest scores, best first; NaN counts as 0"
    return np.argsort(-np.nan_to_num(scores), kind="stable")[:k]


def quotient(relevance, dependence_sum, count):
    "FCQ and MIQ score: relevance over the mean dependence on the selected features"
    return relevance / (dependence_sum / count + EPSILON)


def greedy(relevance, k, dependence, score):
    "Forward selection from the most relevant feature; score(relevance, dependence sum, count)"
    relevance = np.nan_to_num(relevance)
    candidates = list(range(len(relevance)))
    selected = [candidates.pop(int(np.argmax(relevance)))]
    dependence_sum = np.zeros(len(relevance))
    
    while len(selected) < min(k, len(relevance)):
        dependence_sum[candidates] += np.nan_to_num(dependence(selected[-1], candidates))
        scores = score(relevance[candidates], dependence_sum[candidates], len(selected))
        selected.append(candidates.pop(int(np.argmax(scores))))

    return np.array(selected)


def stratified_subsample(strata, size, seed=0):
    "Sorted indices of size rows that keep the proportions of strata; all rows if size is None"
    rows = np.arange(len(strata))
    
    if size is None or size >= len(rows):
        return rows
    sample, _ = train_test_split(rows, train_size=size, stratify=strata, random_state=seed)

    return np.sort(sample)
