"""The familiar surface M = {D(z)}: the image of a small smooth decoder fitted to familiar training states.

The bank of examples only supplies starting points and local scales; the continuous image of D defines the surface.
That image also covers places no training episode visited, so a rare state along M can score low. code_gap() says how
far a footpoint is from the nearest familiar code.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from geodesics.metric import Everywhere
from geodesics.solver import tangent


class Autoencoder(nn.Module):
    """H -> hidden -> d -> hidden -> H with SiLU and a linear output.

    Inputs are centred and divided by one common scale; decode() undoes both, so D(z) is in native hidden units and
    the mean squared error stays the Euclidean metric of the hidden space.
    """

    def __init__(self, dim, d, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, d))
        self.decoder = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        for name, value in (("mean", torch.zeros(dim)), ("scale", torch.ones(())), ("code_mean", torch.zeros(d)),
                            ("code_std", torch.ones(d))):
            self.register_buffer(name, value)

    def encode(self, h):
        return (self.encoder((h - self.mean) / self.scale) - self.code_mean) / self.code_std

    def decode(self, z):
        return self.mean + self.scale * self.decoder(z * self.code_std + self.code_mean)


class Surface:
    """A frozen double-precision autoencoder with the codes of its training states."""

    def __init__(self, model, codes, report):
        self.model, self.codes, self.report = model, codes, report
        self.decoder, self.encode = Everywhere(model.decode), model.encode
        self.d = codes.shape[1]
        self.scale = float(model.scale)                 # RMS distance of a training state from the training mean
        self.zero = 1e-7 * self.scale                   # distances below this count as "on M"

    def code_gap(self, z, chunk=2048):
        """Distance to the nearest training code; codes have unit variance in every coordinate."""
        return torch.cat([torch.cdist(part, self.codes).min(1).values for part in z.split(chunk)])


def fit_surface(train, val, d, hidden=64, steps=8000, batch=1024, lr=2e-3, seed=0, device="cpu"):
    """Fits A and D to familiar training states (n, H) by mean squared error. val only picks the stopping point."""
    torch.manual_seed(seed)
    train, val = train.float().to(device), val.float().to(device)
    model = Autoencoder(train.shape[1], d, hidden).to(device)
    model.mean.copy_(train.mean(0))
    model.scale.copy_((train - model.mean).pow(2).sum(1).mean().sqrt())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

    def error(x):                                       # residual as a share of the states' variance
        return (model.decode(model.encode(x)) - x).pow(2).sum(1).mean() / model.scale ** 2

    best, kept = math.inf, None
    for step in range(1, steps + 1):
        x = train[torch.randint(len(train), (min(batch, len(train)),), device=device)]
        optimizer.zero_grad()
        error(x).backward()
        optimizer.step()
        schedule.step()
        if step % max(1, steps // 40) == 0 or step == steps:
            with torch.no_grad():
                now = float(error(val))
            if now < best:
                best, kept = now, (step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(kept[1])
    with torch.no_grad():                               # give every code coordinate unit variance on the training set
        raw = torch.cat([model.encoder((x - model.mean) / model.scale) for x in train.split(8192)])
        model.code_mean.copy_(raw.mean(0))
        model.code_std.copy_(raw.std(0).clamp(min=1e-6))
        train_error = float(error(train))
    model = model.double().eval().requires_grad_(False)
    surface = Surface(model, torch.cat([model.encode(x.double()) for x in train.split(8192)]), {})
    some = model.encode(val.double()[:: max(1, len(val) // 2000)])
    singular = torch.linalg.svdvals(tangent(surface.decoder, some))
    rank = (singular > 1e-3 * singular[:, :1]).sum(1)
    surface.report = {
        "d": d, "hidden": hidden, "steps": steps, "stopped_at": kept[0], "training_states": len(train),
        "train_residual_share": train_error, "val_residual_share": best,
        "val_rms_distance": math.sqrt(best) * surface.scale, "state_scale": surface.scale,
        "jacobian_full_rank_share": float((rank == d).double().mean()), "jacobian_rank_min": int(rank.min()),
        "singular_ratio_median": float((singular[:, -1] / singular[:, 0]).median())}
    return surface
