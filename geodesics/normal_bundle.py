"""A first-order normal extension of the familiar manifold: D_plus(z, eta, c) = D(z) + B(z, c) eta.

W (dim, k) holds new directions learned from the log vectors of an adaptation support set. At every reference point
the part of W that is tangent to M is removed and the rest is made orthonormal, both in the metric G = G_c(D(z)):

    P_N = I - J (J^T G J)^+ J^T G,     J = J_D(z),      B = metric_orthonormalize(P_N W, G)

Two approximations to keep in mind. Adding B eta is a straight step, not the Riemannian exponential map, so the
extension is only first order in eta. And one shared W assumes that the same ambient direction means the same thing
at every reference point and in every context; nothing is transported from one tangent space to another. A
DirectionField lifts the second one: W(z) then varies smoothly with the reference point.
"""
from __future__ import annotations

import copy
from collections import namedtuple

import numpy as np
import torch
import torch.nn as nn

from geodesics.solver import orthonormal, solve_gram, tangent

COLLAPSE = 1e-3         # an axis whose normal part is shorter than this share of its length counts as collapsed
Frame = namedtuple("Frame", ["q", "jacobian", "basis", "moved", "collapsed"])


def learn_basis(logs, k, centered=True):
    """(dim, k) leading directions of support log vectors (n, dim). Centering is the usual SVD baseline.

    Without centering, a displacement that all support vectors share counts as a direction too.
    """
    logs = logs - logs.mean(0) if centered else logs
    return torch.linalg.svd(logs, full_matrices=False)[2][:k].T


def random_basis(dim, k, seed, like):
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(dim, k, generator=g, dtype=torch.float64))[0].to(like)


class DirectionField(nn.Module):
    """k directions W(z) (n, dim, k) that vary smoothly with the code, from a small network."""

    def __init__(self, d, dim, k, hidden):
        super().__init__()
        self.k, self.dim = k, dim
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim * k))
        self.register_buffer("center", torch.zeros(d)), self.register_buffer("spread", torch.ones(d))

    def forward(self, z):
        return self.net((z - self.center) / self.spread).reshape(len(z), self.dim, self.k)


def fit_directions(decoder, z, logs, scene, k, cfg, seed=0):
    """A DirectionField whose normal part explains the log vectors (n, dim) at codes z, in least squares.

    One factor can point in different ambient directions at different places, where a shared W would need several
    coordinates. A quarter of the scenes picks the stopping step.
    """
    torch.manual_seed(seed)
    field = DirectionField(z.shape[1], logs.shape[1], k, cfg["hidden"]).to(z.device, z.dtype)
    field.center.copy_(z.mean(0)), field.spread.copy_(z.std(0).clamp(min=1e-9))
    scenes = np.unique(scene)
    held = torch.as_tensor(np.isin(scene, np.random.default_rng(seed).permutation(scenes)[: max(1, len(scenes) // 4)]), device=z.device)
    jacobian = tangent(decoder, z)
    plane, total = orthonormal(jacobian), (logs ** 2).sum(1)

    def left(rows):
        w, p = field(z[rows]), plane[rows]
        basis = orthonormal(w - p @ (p.transpose(1, 2) @ w))
        return (total[rows] - ((basis.transpose(1, 2) @ logs[rows][:, :, None]) ** 2).sum((1, 2))).sum() / total[rows].sum()

    optimizer = torch.optim.Adam(field.parameters(), lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["steps"])
    best, state = float("inf"), None
    for step in range(cfg["steps"]):
        loss = left(~held)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 25 == 24 or step == cfg["steps"] - 1:
            with torch.no_grad():
                value = float(left(held))
            if value < best:
                best, state = value, copy.deepcopy(field.state_dict())
    field.load_state_dict(state)
    return field.eval().requires_grad_(False)


def project_normal(jacobian, moved, w, moved_w, rounds=2):
    """(P_N w, G P_N w) for w (n, dim, k), given J, G J and G w.

    Repeated once, because a single pass leaves rounding errors behind.
    """
    gram = jacobian.transpose(1, 2) @ moved
    for _ in range(rounds):
        along = solve_gram(gram, moved.transpose(1, 2) @ w)[0]
        w, moved_w = w - jacobian @ along, moved_w - moved @ along
    return w, moved_w


def metric_orthonormalize(vectors, moved, size):
    """Gram-Schmidt in the metric G, given the vectors and G times the vectors, both (n, dim, k).

    Column by column, so every axis keeps its sign and its place across contexts. size (n, k) is the length each
    column had before it was projected. Returns (B, G B, collapsed); a collapsed axis is a zero column, so its
    coordinate has no effect.
    """
    basis, moved_basis, collapsed = [], [], []
    for j in range(vectors.shape[2]):
        b, gb = vectors[:, :, j], moved[:, :, j]
        for e, ge in zip(basis, moved_basis):
            c = (ge * b).sum(1, keepdim=True)
            b, gb = b - c * e, gb - c * ge
        squared = (b * gb).sum(1)
        flat = ~(squared > (COLLAPSE * size[:, j]) ** 2)
        inverse = torch.where(flat, torch.zeros_like(squared), torch.where(flat, torch.ones_like(squared), squared).rsqrt())
        basis.append(b * inverse[:, None]), moved_basis.append(gb * inverse[:, None]), collapsed.append(flat)
    return torch.stack(basis, 2), torch.stack(moved_basis, 2), torch.stack(collapsed, 1)


class ExpandedDecoder:
    """D_plus as a decoder with d + k coordinates (z, eta), usable by the same solvers as D.

    w is a (dim, k) tensor shared by all reference points, or a DirectionField. project=False skips the projection and
    the orthonormalization, so B = W everywhere (the unprojected baseline).
    The derivative of B with respect to z is included, because everything here is differentiable.
    """

    def __init__(self, decoder, metric, w, d, project=True):
        self.decoder, self.metric, self.w, self.d, self.project = decoder, metric, w, d, project
        self.k = w.k if isinstance(w, DirectionField) else w.shape[1]

    def select(self, rows):
        return ExpandedDecoder(self.decoder.select(rows), self.metric.select(rows), self.w, self.d, self.project)

    def frame(self, z):
        """Reference point, tangent J, new axes B, G B and which axes collapsed, at codes z (n, d)."""
        q, jacobian = self.decoder(z[:, None])[:, 0], tangent(self.decoder, z)
        w = self.w(z) if isinstance(self.w, DirectionField) else self.w.to(z).expand(len(z), -1, -1)
        moved, moved_w = self.metric.times(q, torch.cat([jacobian, w], 2)).split([self.d, self.k], dim=2)
        if not self.project:
            return Frame(q, jacobian, w, moved_w, torch.zeros(len(z), self.k, dtype=torch.bool, device=z.device))
        size = (w * moved_w).sum(1).clamp(min=0).sqrt()
        return Frame(q, jacobian, *metric_orthonormalize(*project_normal(jacobian, moved, w, moved_w), size))

    def __call__(self, code):
        """(n, points, d + k) -> (n, points, dim)."""
        n, points, _ = code.shape
        one = self if points == 1 else self.select(torch.arange(n, device=code.device).repeat_interleave(points))
        z, eta = code.reshape(n * points, -1).split([self.d, self.k], dim=1)
        frame = one.frame(z)
        return (frame.q + (frame.basis @ eta[:, :, None])[:, :, 0]).reshape(n, points, -1)

    def coordinates(self, z, log):
        """eta for a fixed z: the coordinates of the log vector along the new axes, least squares in G."""
        frame = self.frame(z)
        gram = frame.basis.transpose(1, 2) @ frame.moved
        return solve_gram(gram, frame.moved.transpose(1, 2) @ log[:, :, None])[0][:, :, 0], frame
