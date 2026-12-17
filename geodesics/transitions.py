"""A latent transition model: how surprising is the way a sequence moves along the manifold?

Distances to the manifold are blind to behavior that keeps its shape and changes its meaning. This model sees the
codes of two steps instead: z_{t+lag} - z_t given z_t, a Gaussian whose mean and variances come from a small network
fitted to familiar training episodes. Its score at step t + lag uses no later step.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn


def pairs(episode, lag):
    """Rows t for which t + lag belongs to the same episode. Steps of an episode are stored back to back."""
    episode = np.asarray(episode)
    rows = np.arange(len(episode) - lag)
    return rows[episode[rows] == episode[rows + lag]]


class Transitions:
    def __init__(self, net, lag, stats):
        self.net, self.lag, self.stats = net, lag, stats

    def _loss(self, now, change):
        mean, log_var = self.net(now).chunk(2, dim=1)
        log_var = 6 * torch.tanh(log_var / 6)               # keeps the variance within a factor of e^6 of the average one
        return 0.5 * ((change - mean) ** 2 * torch.exp(-log_var) + log_var).mean(1)

    def _scaled(self, z, rows):
        center, spread, step = self.stats
        z = z.float()
        return (z[rows] - center) / spread, (z[rows + self.lag] - z[rows]) / step

    @torch.no_grad()
    def surprise(self, z, episode):
        """(n,) negative log-likelihood per coordinate, without its constant. The first lag steps of an episode take the
        value of the first step that has one, or zero if the episode is too short."""
        rows, out = pairs(episode, self.lag), np.full(len(z), np.nan)
        out[rows + self.lag] = self._loss(*self._scaled(z, torch.as_tensor(rows, device=z.device))).cpu().numpy()
        for e in np.unique(episode):
            mine = np.flatnonzero(np.asarray(episode) == e)
            known = out[mine][~np.isnan(out[mine])]
            out[mine] = np.where(np.isnan(out[mine]), known[0] if len(known) else 0.0, out[mine])
        return out


def fit_transitions(z, episode, val, val_episode, cfg, seed=0):
    """z (n, d) codes of familiar training episodes; val picks the stopping step."""
    torch.manual_seed(seed)
    generator, d, device, lag = torch.Generator().manual_seed(seed), z.shape[1], z.device, cfg["lag"]
    rows, val_rows = (torch.as_tensor(pairs(e, lag), device=device) for e in (episode, val_episode))
    change = (z[rows + lag] - z[rows]).float()
    stats = z.float().mean(0), z.float().std(0).clamp(min=1e-6), change.pow(2).mean(0).sqrt().clamp(min=1e-6)
    net = nn.Sequential(nn.Linear(d, cfg["hidden"]), nn.SiLU(), nn.Linear(cfg["hidden"], cfg["hidden"]), nn.SiLU(),
                        nn.Linear(cfg["hidden"], 2 * d)).to(device)
    model = Transitions(net, lag, stats)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["steps"])
    train, held, best, state = model._scaled(z, rows), model._scaled(val, val_rows), math.inf, None
    for step in range(cfg["steps"]):
        some = torch.randint(0, len(rows), (min(1024, len(rows)),), generator=generator).to(device)
        loss = model._loss(train[0][some], train[1][some]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 50 == 49 or step == cfg["steps"] - 1:
            with torch.no_grad():
                value = float(model._loss(*held).mean())
            if value < best:
                best, state = value, copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    net.eval().requires_grad_(False)
    return model
