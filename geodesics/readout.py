"""Future labels, and the one small readout that every representation is compared with."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from novelty.episodes import CONTACTS_PER_NODE, FIRST_DISTRACTOR, GOAL, GRIPPER, TABLE, TARGET
from novelty.metrics import auroc
from novelty.representation_probes import sample_steps

OBJECTS = (TARGET, FIRST_DISTRACTOR)
PAIRS = ((TARGET, TABLE), (TARGET, GOAL), (TARGET, GRIPPER), (TARGET, FIRST_DISTRACTOR), (FIRST_DISTRACTOR, GRIPPER))


def choose_steps(episodes, per_episode, horizon, only_factor=False):
    """(episode, step) of evenly spaced steps that still have `horizon` steps after them.

    only_factor keeps the steps where the new factor is present or has already happened. It is used for test steps.
    """
    allowed = episodes.arrays["factor"].astype(bool).copy() if only_factor else np.ones(len(episodes.arrays["state"]), bool)
    for e in episodes.starts[1:]:
        allowed[max(e - horizon, 0):e] = False
    return sample_steps(allowed, episodes.starts, per_episode)


def future_labels(episodes, episode, step, horizon):
    """What a readout predicts: contacts `horizon` steps ahead, and which pairs change a relation until then.

    Returns (labels, defined), both (n, 17). Outputs about an object that the episode does not contain are undefined.
    """
    a, now = episodes.arrays, episodes.starts[episode] + step
    if (step + horizon >= episodes.lengths[episode]).any():
        raise ValueError("a label would lie after the end of its episode")
    mask = episodes.node_mask[episode]
    contacts = a["contacts"][now + horizon].reshape(len(now), -1, CONTACTS_PER_NODE)[:, OBJECTS]
    changed = (a["relations"][now + horizon] != a["relations"][now]).any(-1)
    labels = np.concatenate([contacts.reshape(len(now), -1), np.stack([changed[:, i, j] for i, j in PAIRS], 1)], 1)
    defined = np.concatenate([np.repeat(mask[:, OBJECTS], CONTACTS_PER_NODE, axis=1),
                              np.stack([mask[:, i] & mask[:, j] for i, j in PAIRS], 1)], 1)
    return labels.astype(np.float32), defined.astype(np.float32)


def losses(logits, labels, defined):
    """Mean binary cross-entropy over the defined outputs of every sample, (n,)."""
    each = F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * defined
    return each.sum(1) / defined.sum(1)


def fit_readout(x, labels, defined, weight, scene, cfg, seed):
    """A small multi-output MLP. x (n, dim) on the CPU; weight (n,) balances familiar and support samples.

    A quarter of the scenes picks the stopping step, so test scenes are never looked at. Returns x -> logits.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scenes = np.unique(scene)
    held = torch.as_tensor(np.isin(scene, rng.permutation(scenes)[: max(1, len(scenes) // 4)]))
    x, labels, defined, weight = x.float(), torch.as_tensor(labels), torch.as_tensor(defined), torch.as_tensor(weight).float()
    mean, std = x[~held].mean(0), x[~held].std(0).clamp(min=1e-3)
    scale = lambda v: ((v.float() - mean) / std).clamp(-20, 20)
    net = nn.Sequential(nn.Linear(x.shape[1], cfg["hidden"]), nn.SiLU(), nn.Linear(cfg["hidden"], cfg["hidden"]), nn.SiLU(),
                        nn.Linear(cfg["hidden"], labels.shape[1]))
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["steps"])
    z, fit, check = scale(x), torch.nonzero(~held)[:, 0], torch.nonzero(held)[:, 0]
    chance = (weight[fit] / weight[fit].sum()).numpy().astype(np.float64)
    chance /= chance.sum()
    best, state = np.inf, None
    for step in range(cfg["steps"]):
        rows = fit[torch.as_tensor(rng.choice(len(fit), min(512, len(fit)), p=chance))]
        loss = losses(net(z[rows]), labels[rows], defined[rows]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 50 == 49 or step == cfg["steps"] - 1:
            with torch.no_grad():
                value = float((losses(net(z[check]), labels[check], defined[check]) * weight[check]).sum() / weight[check].sum())
            if value < best:
                best, state = value, copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    net.eval()
    return lambda v: net(scale(v)).detach()


def mean_auroc(logits, labels, defined):
    """AUROC averaged over the outputs that have both classes among the defined samples."""
    found = []
    for j in range(labels.shape[1]):
        on = defined[:, j] > 0
        y, s = labels[on, j] > 0.5, logits[on, j]
        if 0 < y.sum() < len(y):
            found.append(auroc(s[y], s[~y]))
    return float(np.mean(found)) if found else float("nan")
