from __future__ import annotations


def nearest(distances):
    return distances[:, 0]


def mean_knn(distances, k):
    if k > distances.shape[1]:
        raise ValueError(f"need {k} neighbours, got {distances.shape[1]}")
    return distances[:, :k].mean(1)


def cosine(bank, queries):
    return bank.search(queries, 1, metric="cosine")[0][:, 0]
