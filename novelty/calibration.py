"""Episode-level scores and split conformal calibration on held-out familiar episodes.

Steps within an episode are strongly correlated, so the unit of calibration is one score per episode.
"""
from __future__ import annotations

import numpy as np

STATISTICS = ("initial", "max", "mean", "p95")


def episode_scores(scores, starts):
    """Per-step scores of episodes stored back to back -> {statistic: (episodes,)} and the index of the maximum."""
    parts = [scores[s:e] for s, e in zip(starts[:-1], starts[1:])]
    out = {"initial": np.array([p[0] for p in parts]), "max": np.array([p.max() for p in parts]),
           "mean": np.array([p.mean() for p in parts]), "p95": np.array([np.percentile(p, 95) for p in parts])}
    return out, np.array([int(p.argmax()) for p in parts])


def p_values(calibration, scores):
    """p = (1 + number of calibration scores >= s) / (N_cal + 1)"""
    c = np.sort(np.asarray(calibration))
    return (1 + len(c) - np.searchsorted(c, scores, side="left")) / (len(c) + 1)


def leave_one_out_p_values(scores):
    """p-value of each familiar episode against the others. Used on validation data, which has no calibration half."""
    c = np.sort(np.asarray(scores))
    return (len(c) - np.searchsorted(c, scores, side="left")) / len(c)


def combine(p_initial, p_max):
    """Bonferroni combination of the initial-scene and the maximum-score tests."""
    return np.minimum(1.0, 2 * np.minimum(p_initial, p_max))


def threshold(calibration, alpha):
    """A score is flagged at level alpha (p <= alpha) exactly when it is above this value.

    Infinite when there are too few calibration episodes for any score to reach alpha.
    """
    c = np.sort(np.asarray(calibration))[::-1]
    allowed = int(np.floor(alpha * (len(c) + 1) + 1e-9)) - 1        # calibration scores that may be >= s
    return np.inf if allowed < 0 else c[allowed]
