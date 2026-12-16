"""Nearest-neighbour novelty scores: how far a representation is from the familiar ones."""
from __future__ import annotations


def nearest(distances):
    """S_NN: distance to the single nearest familiar representation. distances: (n, k), nearest first."""
    return distances[:, 0]


def mean_knn(distances, k):
    """S_KNN: mean distance to the k nearest familiar representations."""
    if k > distances.shape[1]:
        raise ValueError(f"need {k} neighbours, got {distances.shape[1]}")
    return distances[:, :k].mean(1)


def cosine(bank, queries):
    """Cosine distance to the most similar familiar representation."""
    return bank.search(queries, 1, metric="cosine")[0][:, 0]
