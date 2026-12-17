"""The familiar manifold M: the image of a small smooth decoder fitted to hidden states of familiar training episodes.

A bank of training points is not a differentiable manifold, so M is defined separately from the bank and from the
metric. M is the whole image of D, so it also contains states that lie beyond the training data: a query can have a
small distance to a part of M that no training episode ever visited. code_gap() measures how far that is the case.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn

from geodesics.metric import Everywhere
from geodesics.solver import tangent

RANK_TOLERANCE = 1e-3       # singular values of J_D below this share of the largest one count as zero


class SmoothAutoencoder(nn.Module):
    """Encoder A and decoder D with SiLU activations, so D is infinitely differentiable."""

    def __init__(self, dim, d, hidden=256):
        super().__init__()
        net = lambda a, b: nn.Sequential(nn.Linear(a, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                         nn.Linear(hidden, b))
        self.d, self.encoder, self.decoder = d, net(dim, d), net(d, dim)
        for name, value in (("mean", torch.zeros(dim)), ("scale", torch.ones(())), ("code_mean", torch.zeros(d)),
                            ("code_std", torch.ones(d))):
            self.register_buffer(name, value)

    def encode(self, h):
        return (self.encoder((h - self.mean) / self.scale) - self.code_mean) / self.code_std

    def decode(self, z):
        return self.mean + self.scale * self.decoder(z * self.code_std + self.code_mean)


class Manifold:
    """A fitted autoencoder in double precision, with the codes of its training states."""

    def __init__(self, model, codes, report):
        self.model, self.d, self.report = model, model.d, report
        self.decoder = Everywhere(model.decode)
        self.encode = model.encode
        self.codes = codes                              # (n, d), in the order of the training states
        self.scale = float(model.scale)                 # RMS distance of a training state from the training mean
        self.zero = 1e-7 * self.scale                   # distances below this are treated as "on M"

    def jacobian_rank(self, z):
        """(rank, smallest / largest singular value) of J_D at codes z."""
        s = torch.linalg.svdvals(tangent(self.decoder, z))
        return (s > RANK_TOLERANCE * s[:, :1]).sum(1), s[:, -1] / s[:, 0]

    def code_gap(self, z, chunk=2048):
        """Distance to the nearest training code; codes have unit variance in every coordinate."""
        return torch.cat([torch.cdist(q, self.codes).min(1).values for q in z.split(chunk)])


def fit_manifold(train, val, d, cfg, seed=0, device="cpu", log=None):
    """Fits A and D to the states of familiar training episodes (n, dim). val only picks the stopping epoch.

    The loss is the mean squared Euclidean reconstruction error, which is the metric of the space for lam = 0.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, val = train.float().to(device), val.float().to(device)
    model = SmoothAutoencoder(train.shape[1], d, cfg["hidden"]).to(device)
    model.mean.copy_(train.mean(0))
    model.scale.copy_((train - model.mean).pow(2).sum(1).mean().sqrt())
    size = min(cfg["batch"], len(train))
    batches = math.ceil(len(train) / size)
    epochs = max(1, math.ceil(cfg["steps"] / batches))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * batches)
    share = lambda x: float((model.decode(model.encode(x)) - x).pow(2).sum(1).mean() / model.scale ** 2)
    best, kept = math.inf, None
    check = max(1, epochs // 40)
    for epoch in range(epochs):
        order = torch.as_tensor(rng.permutation(len(train)), device=device)
        for rows in order.split(size):
            x = train[rows]
            loss = (model.decode(model.encode(x)) - x).pow(2).sum(1).mean() / model.scale ** 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        if epoch % check == check - 1 or epoch == epochs - 1:
            with torch.no_grad():
                error = share(val)
            if error < best:
                best, kept = error, (epoch + 1, copy.deepcopy(model.state_dict()))
            if log:
                log(epoch + 1, share(train), error)
    model.load_state_dict(kept[1])
    with torch.no_grad():                               # give every code coordinate unit variance on the training set
        raw = torch.cat([model.encoder((x - model.mean) / model.scale) for x in train.split(8192)])
        model.code_mean.copy_(raw.mean(0))
        model.code_std.copy_(raw.std(0).clamp(min=1e-6))
        error = share(train)
    model = model.double().eval().requires_grad_(False)
    codes = torch.cat([model.encode(x.double()) for x in train.split(8192)])
    manifold = Manifold(model, codes, {"d": d, "epoch": kept[0], "epochs": epochs, "training_states": len(train),
                                       "train_error_share": error, "val_error_share": best})
    some = model.encode(val.double()[:: max(1, len(val) // 2000)])
    rank, ratio = manifold.jacobian_rank(some)
    manifold.report.update(
        val_rmse=math.sqrt(best) * manifold.scale, state_scale=manifold.scale, jacobian_rank_min=int(rank.min()),
        jacobian_full_rank_share=float((rank == d).double().mean()), singular_ratio_median=float(ratio.median()),
        singular_ratio_min=float(ratio.min()))
    return manifold
