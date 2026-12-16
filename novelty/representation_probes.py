"""Diagnostic probes: can a factor be read out of a frozen representation?

Probes are trained on support scenes and tested on other scenes. Their labels never reach the tokenizer or the
novelty detectors. A probe that fails shows that this probe, with this much data, did not find the factor. It
does not prove that the information is absent.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from novelty.episodes import GOAL, NODE_POS, TARGET
from novelty.metrics import wins

FIRST_STEP = 7          # the downsampled memory has no token before this step


def features(vectors, episode, step):
    """Vector available at a step: the one of that step or, for the downsampled memory, the latest token so far."""
    key = vectors.episode.astype(np.int64) * 100_000 + vectors.step
    return vectors.x[np.searchsorted(key, episode.astype(np.int64) * 100_000 + step, side="right") - 1]


def sample_steps(allowed, starts, per_episode):
    """Up to per_episode evenly spaced allowed steps of every episode: (episode, step)."""
    episode, step = [], []
    for i, (s, e) in enumerate(zip(starts[:-1], starts[1:])):
        t = np.flatnonzero(allowed[s:e])
        t = t[t >= FIRST_STEP]
        if len(t) > per_episode:
            t = t[np.linspace(0, len(t) - 1, per_episode).round().astype(int)]
        episode.append(np.full(len(t), i))
        step.append(t)
    return np.concatenate(episode), np.concatenate(step)


def paired_steps(varied, twins, per_episode):
    """(episode, step) where the factor is present in the varied episode while its familiar twin is also running.

    The same episode numbers and steps are then read from both sets, so each scene and each moment occurs once
    with and once without the factor, and neither can give the answer away.
    """
    if varied.scene_ids != twins.scene_ids:
        raise ValueError("every varied episode needs its twin at the same index")
    allowed = varied.arrays["factor"].astype(bool).copy()
    for i, n in enumerate(twins.lengths):
        allowed[varied.starts[i] + n:varied.starts[i + 1]] = False
    return sample_steps(allowed, varied.starts, per_episode)


def _standardize(train, *others):
    mean, std = train.mean(0), train.std(0).clamp(min=1e-3)
    return [((x - mean) / std).double() for x in (train, *others)]


def _linear(x, y, l2):
    w = torch.zeros(x.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ w[:-1] + w[-1], y) + l2 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = w.detach()
    return lambda z: z @ w[:-1] + w[-1]


def _mlp(x, y, x_val, y_val, hidden, seed):
    """One hidden layer, stopped at the best loss on the validation scenes."""
    torch.manual_seed(seed)
    x, y, x_val, y_val = (v.float() for v in (x, y, x_val, y_val))
    net = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    best, state = np.inf, None
    for step in range(300):
        loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 9:
            with torch.no_grad():
                val = F.binary_cross_entropy_with_logits(net(x_val)[:, 0], y_val).item()
            if val < best:
                best, state = val, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return lambda z: net(z.float())[:, 0].detach()


def classify(support, test, cfg, seed):
    """Trains both probes. support and test are (features, labels, scene index); returns {probe: test logits}.

    The last quarter of the support scenes picks the linear probe's regularization and stops the MLP.
    """
    (xs, ys, scene), (xt, _, _) = support, test
    held = scene >= np.quantile(np.unique(scene), 0.75)
    fit, val = torch.as_tensor(~held), torch.as_tensor(held)
    x, xt = _standardize(xs, xt)
    y = torch.as_tensor(ys, dtype=torch.float64)
    loss = lambda f: F.binary_cross_entropy_with_logits(f(x[val]), y[val]).item()
    l2 = min(cfg["l2"], key=lambda v: loss(_linear(x[fit], y[fit], v)))
    mlp = _mlp(x[fit], y[fit], x[val], y[val], cfg["mlp_hidden"], seed)
    return {"linear": _linear(x, y, l2)(xt).numpy(), "mlp": mlp(xt).numpy()}


def probe_factor(support_vectors, test_vectors, support_steps, test_steps, cfg, seed):
    """support_vectors and test_vectors: (varied Vectors, twin Vectors) of one space. Rows of results per probe."""
    def stack(vectors, steps):
        x = torch.cat([features(v, *steps) for v in vectors])
        return x, np.r_[np.ones(len(steps[0])), np.zeros(len(steps[0]))], np.r_[steps[0], steps[0]]

    support, test = stack(support_vectors, support_steps), stack(test_vectors, test_steps)
    rows = []
    for probe, logits in classify(support, test, cfg, seed).items():
        y, scene = test[1], test[2]
        right = (logits > 0) == (y > 0.5)
        per_scene = np.array([right[scene == s].mean() for s in np.unique(scene)])
        draws = np.random.default_rng(0).integers(0, len(per_scene), (1000, len(per_scene)))
        low, high = np.percentile(per_scene[draws].mean(1), [2.5, 97.5])
        rows.append({"probe": probe, "accuracy": per_scene.mean(), "accuracy_low": low, "accuracy_high": high,
                     "auroc": wins(logits[y > 0.5], logits[y < 0.5]).mean(), "support_scenes": len(np.unique(support[2])),
                     "test_scenes": len(per_scene), "test_steps": len(y)})
    return rows


def positions(episodes, episode, step):
    """Target and goal position (m) at the given steps, (n, 6)."""
    nodes = episodes.arrays["nodes"][episodes.starts[episode] + step]
    return torch.as_tensor(np.concatenate([nodes[:, TARGET, NODE_POS], nodes[:, GOAL, NODE_POS]], 1), dtype=torch.float64)


def position_errors(train, test, l2=1e-2):
    """Ridge regression of target and goal position. train, test: (features, positions); mean errors in cm."""
    x, xt = _standardize(train[0], test[0])
    mean = train[1].mean(0)
    w = torch.linalg.solve(x.T @ x / len(x) + l2 * torch.eye(x.shape[1], dtype=torch.float64), x.T @ (train[1] - mean) / len(x))
    error = xt @ w + mean - test[1]
    return 100 * error[:, :3].norm(dim=1).mean().item(), 100 * error[:, 3:].norm(dim=1).mean().item()
