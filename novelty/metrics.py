"""Detection metrics, and bootstrap intervals that resample whole scenes. Higher scores mean more novel."""
from __future__ import annotations

import numpy as np


def wins(novel, familiar):
    """(novel, familiar) matrix: 1 where the novel episode scores higher, 0.5 for a tie. Its mean is the AUROC."""
    d = np.asarray(novel)[:, None] - np.asarray(familiar)[None]
    return (d > 0) + 0.5 * (d == 0)


def auroc(novel, familiar):
    return float(wins(novel, familiar).mean())


def auprc(novel, familiar):
    """Average precision. Depends on the share of novel episodes, which is its chance level."""
    scores = np.concatenate([novel, familiar])
    label = np.r_[np.ones(len(novel)), np.zeros(len(familiar))]
    order = np.argsort(-scores, kind="stable")
    scores, label = scores[order], label[order]
    last = np.r_[scores[1:] != scores[:-1], True]               # tied scores share one threshold
    tp, flagged = np.cumsum(label)[last], (np.arange(len(label)) + 1)[last]
    recall = tp / len(novel)
    return float(np.sum(np.diff(np.r_[0, recall]) * tp / flagged))


def fpr_at_tpr(novel, familiar, tpr=0.95):
    """Share of familiar episodes flagged by the strictest threshold that still flags this share of novel ones."""
    s = np.sort(novel)
    cut = s[int(np.floor((1 - tpr) * len(s) + 1e-9))]
    return float(np.mean(np.asarray(familiar) >= cut))


def scene_draws(novel_scenes, familiar_scenes, n, seed=0):
    """Bootstrap weights (n, episodes) for both groups. A drawn scene brings all its episodes, twins included."""
    scenes, index = np.unique(np.concatenate([novel_scenes, familiar_scenes]), return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=n)
    weights = draws[:, index.reshape(-1)].astype(np.float64)
    return weights[:, :len(novel_scenes)], weights[:, len(novel_scenes):]


def interval(matrix, novel_weights, familiar_weights, level=0.95):
    """Percentile interval of a mean over (novel, familiar) pairs, e.g. of wins() or a difference of two wins()."""
    total = np.einsum("bi,ij,bj->b", novel_weights, matrix, familiar_weights, optimize=True)
    pairs = novel_weights.sum(1) * familiar_weights.sum(1)
    values = total[pairs > 0] / pairs[pairs > 0]
    return tuple(np.percentile(values, [50 * (1 - level), 50 * (1 + level)]))
