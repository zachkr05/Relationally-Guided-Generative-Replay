"""Baselines that do not look at neighbourhoods: global PCA, Mahalanobis, and a symbolic scene-graph check."""
from __future__ import annotations

import numpy as np
import torch

from novelty.episodes import CONTACTS_PER_NODE, FIRST_DISTRACTOR


class GlobalStatistics:
    """Mean and principal directions of the whole bank, shared by the two global baselines."""

    def __init__(self, x):
        x = x.double()
        self.mean = x.mean(0)
        variance, v = torch.linalg.eigh(torch.cov(x.T))
        self.variance, self.v = variance.flip(0).clamp(min=0), v.flip(1)

    def _coordinates(self, queries):
        return (queries.double() - self.mean) @ self.v

    def pca_error(self, queries, explained):
        """Reconstruction error from the principal components that explain this share of the bank's variance."""
        share = self.variance.cumsum(0) / self.variance.sum()
        r = int((share < explained - 1e-9).sum()) + 1
        return self._coordinates(queries)[:, r:].norm(dim=1)

    def mahalanobis(self, queries, shrinkage):
        """Mahalanobis distance with the covariance shrunk towards a multiple of the identity."""
        variance = (1 - shrinkage) * self.variance + shrinkage * self.variance.mean()
        return (self._coordinates(queries) ** 2 / variance).sum(1).sqrt()


def symbolic_facts(episodes):
    """(steps, facts) counts of the scene graph's symbols: what each object is, which relations hold, what touches what.

    Distractors are interchangeable, so their counts are added up. Positions and other numbers are left out.
    """
    a = episodes.arrays
    slots = a["nodes"].shape[1]
    role = np.minimum(np.arange(slots), FIRST_DISTRACTOR)               # table, goal, gripper, target, distractor
    onto = np.eye(FIRST_DISTRACTOR + 1, dtype=np.int16)[role]           # (slots, roles)
    valid = np.repeat(episodes.node_mask, episodes.lengths, axis=0)
    kinds = (a["nodes"][..., :12] * valid[..., None]).astype(np.int16)  # category and colour
    contacts = a["contacts"].reshape(-1, slots, CONTACTS_PER_NODE).astype(np.int16)
    relations = np.einsum("tijr,ip,jq->tpqr", a["relations"].astype(np.int16), onto, onto)
    facts = [np.einsum("tif,ip->tpf", x, onto) for x in (kinds, contacts)] + [relations]
    return np.concatenate([f.reshape(len(valid), -1) for f in facts], axis=1)


class SymbolicNovelty:
    """How many facts separate a step from the most similar familiar step. No neural network involved."""

    def __init__(self, familiar):
        self.known = np.unique(symbolic_facts(familiar), axis=0)

    def __call__(self, episodes):
        facts, inverse = np.unique(symbolic_facts(episodes), axis=0, return_inverse=True)
        gaps = np.array([np.abs(self.known - f).sum(1).min() for f in facts], dtype=np.float64)
        return gaps[inverse.reshape(-1)]
