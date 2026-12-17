"""Projections onto the familiar surface M and point-to-manifold geodesics, for a batch of queries.

For a query y the unknowns of the geodesic are the code z of its starting point p_0 = D(z) and the interior knots
p_1 .. p_{K-1}, which move freely in the full hidden space. p_K = y is fixed. The minimized energy is

    E_K = K sum_i a_i,    a_i = |p_{i+1} - p_i|^2 + lam^2 |F_c(p_{i+1}) - F_c(p_i)|^2     (pullback metric)
                          a_i = (p_{i+1} - p_i)^T G(m_i) (p_{i+1} - p_i)                  (covariance, m_i = midpoint)

and the reported length is sum_i sqrt(a_i) on the optimized path. It is a numerical estimate of a locally minimizing
geodesic distance; neither the resolution nor the local search certifies a globally shortest path.
Decoders map (n, points, d) to (n, points, H).
"""
from __future__ import annotations

import math
from collections import namedtuple

import torch
from torch.func import jvp

from geodesics.lbfgs import CONVERGED, STATUS, ZERO, minimize
from geodesics.metric import Euclidean

RCOND = 1e-9        # eigenvalues of J^T G J below this share of the largest one count as zero
Fit = namedtuple("Fit", ["z", "q", "distance", "gradient", "status", "all_z", "all_distance", "all_status"])
Geodesic = namedtuple("Geodesic", [
    "z", "q", "path",           # code and position of the starting point; knots (n, K + 1, H)
    "length", "energy",         # sum of segment lengths, and E_K
    "start_energy", "straight",  # E_K and length of the straight line the solver started from. Not a solution.
    "gradient", "iterations", "status"])


def ok(status):
    return (status == CONVERGED) | (status == ZERO)


def status_names(status):
    return [STATUS[s] for s in status.tolist()]


def tangent(decoder, z):
    """J_D(z), (n, H, d). Its columns span the tangent space of M at D(z) wherever it has full rank."""
    d = z.shape[1]
    points = z[:, None].repeat(1, d, 1)
    directions = torch.eye(d, dtype=z.dtype, device=z.device).repeat(len(z), 1, 1)
    return jvp(decoder, (points,), (directions,))[1].transpose(1, 2)


def whitening(jacobian, floor=1e-8):
    """(n, d, d) change of code coordinates in which |J dz|^2 is half the squared length, so the Hessian is about I."""
    value, vector = torch.linalg.eigh(jacobian.transpose(1, 2) @ jacobian)
    value = torch.maximum(value, floor * value[:, -1:]).clamp(min=torch.finfo(value.dtype).tiny)
    return vector / (2 * value).sqrt()[:, None]


def best_converged(value, converged):
    """Index of the lowest value among the converged ones of each row, or among all if none converged."""
    value = torch.nan_to_num(value, nan=math.inf)
    return (value + torch.where(converged.any(1, keepdim=True) & ~converged, math.inf, 0.0)).argmin(1)


def picked(values, best):
    return values[torch.arange(len(best), device=best.device), best]


# ----------------------------------------------------------------------------- projections

class ProjectionProblem:
    """|lift(D(z)) - lift(y)|^2 as a function of scaled code coordinates."""

    def __init__(self, decoder, metric, y, z0, scale, target=None):
        self.decoder, self.metric, self.y, self.z0, self.scale = decoder, metric, y, z0, scale
        with torch.no_grad():
            self.target = metric.lift(y[:, None])[:, 0] if target is None else target

    def code(self, x):
        return self.z0 + (self.scale @ x[:, :, None])[:, :, 0]

    def energy(self, x):
        return ((self.metric.lift(self.decoder(self.code(x)[:, None]))[:, 0] - self.target) ** 2).sum(1)

    def select(self, rows):
        return ProjectionProblem(self.decoder.select(rows), self.metric.select(rows), self.y[rows], self.z0[rows],
                                 self.scale[rows], self.target[rows])


def project(decoder, y, starts, zero, metric=None, max_iter=200, gtol=1e-5):
    """min_z |lift(D(z)) - lift(y)| for y (n, H) from several codes (n, s, d); keeps the best converged one.

    Without a metric this is the Euclidean distance to M. With FrozenPullback or FrozenCovariance it is the distance
    in one constant matrix, and with PullbackMetric the lifted endpoint chord.
    """
    n, s, d = starts.shape
    metric = metric or Euclidean()
    rows = torch.arange(n, device=y.device).repeat_interleave(s)
    many, z0 = decoder.select(rows), starts.reshape(n * s, d)
    problem = ProjectionProblem(many, metric.select(rows), y[rows], z0, whitening(tangent(many, z0)))
    found = minimize(problem, torch.zeros_like(z0), max_iter, gtol, zero)
    z, distance = problem.code(found.x).reshape(n, s, d), found.energy.clamp(min=0).sqrt().reshape(n, s)
    status, gradient = found.status.reshape(n, s), found.gradient.reshape(n, s)
    best = best_converged(distance, ok(status))
    z_best = picked(z, best)
    return Fit(z_best, decoder(z_best[:, None])[:, 0], picked(distance, best), picked(gradient, best),
               picked(status, best), z, distance, status)


# ----------------------------------------------------------------------------- the path problem

class PathProblem:
    """E_K as a function of (code coordinates, bend coordinates).

    The knots are the straight line from D(z) to y plus a bend that vanishes at both ends, so z and the interior
    knots stay completely free. The bend is written in the eigenvectors of the discrete path energy, scaled so that
    the Hessian is the identity for lam = 0 and the number of iterations hardly depends on K.
    """

    def __init__(self, decoder, metric, y, z0, scale, knots, basis=None):
        self.decoder, self.metric, self.y, self.z0, self.scale, self.knots = decoder, metric, y, z0, scale, knots
        if basis is None:
            k = torch.arange(1, knots, dtype=y.dtype, device=y.device)
            modes = math.sqrt(2 / knots) * torch.sin(math.pi / knots * k[:, None] * k)
            basis = modes / (2 * knots * (2 - 2 * torch.cos(math.pi / knots * k))).sqrt()
        self.basis = basis

    def select(self, rows):
        return PathProblem(self.decoder.select(rows), self.metric.select(rows), self.y[rows], self.z0[rows],
                           self.scale[rows], self.knots, self.basis)

    def code(self, x):
        return self.z0 + (self.scale @ x[:, :self.z0.shape[1], None])[:, :, 0]

    def path(self, x):
        """p_0 .. p_K, (n, K + 1, H)."""
        q = self.decoder(self.code(x)[:, None])
        s = torch.arange(1, self.knots, dtype=x.dtype, device=x.device)[:, None] / self.knots
        bend = self.basis @ x[:, self.z0.shape[1]:].reshape(len(x), self.knots - 1, -1)
        return torch.cat([q, q + s * (self.y[:, None] - q) + bend, self.y[:, None]], dim=1)

    def energy(self, x):
        return self.knots * (self.metric.steps(self.path(x)) ** 2).sum((1, 2))


def geodesic(decoder, metric, y, starts, zero, knots=8, max_iter=300, gtol=1e-5):
    """Lowest-energy converged path from M to each y (n, H), over several starting codes (n, s, d)."""
    if knots < 2:
        raise ValueError("a path needs at least two segments")
    n, s, d = starts.shape
    rows = torch.arange(n, device=y.device).repeat_interleave(s)
    many, z0 = decoder.select(rows), starts.reshape(n * s, d)
    problem = PathProblem(many, metric.select(rows), y[rows], z0, whitening(tangent(many, z0)), knots)
    x0 = y.new_zeros(n * s, d + (knots - 1) * y.shape[1])
    with torch.no_grad():
        first = metric_lengths(problem.metric, problem.path(x0))
    found = minimize(problem, x0, max_iter, gtol, zero)
    best = best_converged(found.energy.reshape(n, s), ok(found.status).reshape(n, s)) + s * torch.arange(n, device=y.device)
    with torch.no_grad():
        path = problem.path(found.x)[best]
        length = metric_lengths(metric, path).sum(1)
    return Geodesic(problem.code(found.x)[best], path[:, 0], path, length, found.energy[best],
                    knots * (first[best] ** 2).sum(1), first[best].sum(1), found.gradient[best],
                    found.iterations.reshape(n, s).sum(1), found.status[best])


def metric_lengths(metric, path):
    """Length of every segment, (n, K)."""
    return metric.steps(path).norm(dim=2)


def diagnostics(decoder, metric, found):
    """Checks of a finished path, not scores: initial velocity v, its speed and its tangential share.

    v = K (-3 p_0 + 4 p_1 - p_2) / 2 estimates the initial velocity over unit time. At a free regular footpoint it is
    orthogonal to M in G(p_0), and its length in G(p_0) equals the path length. The tangential share is
    |P_T v| / |v| with P_T the G-orthogonal projection onto the span of J_D, computed with a pseudo-inverse, so it
    does not depend on the parameterization or on full rank.
    """
    p, knots = found.path, found.path.shape[1] - 1
    v = knots * (-3 * p[:, 0] + 4 * p[:, 1] - p[:, 2]) / 2
    speed, jacobian = metric.norm(found.q, v), tangent(decoder, found.z)
    moved = metric.times(found.q, jacobian)                                         # G J
    right = moved.transpose(1, 2) @ v[:, :, None]                                   # J^T G v
    gram = jacobian.transpose(1, 2) @ moved
    solved = torch.linalg.pinv(gram, rtol=RCOND, hermitian=True) @ right
    floor = torch.finfo(v.dtype).tiny
    pieces, zero = metric_lengths(metric, p), found.status == ZERO
    share = lambda x: torch.where(zero, torch.zeros_like(x), x)
    return {"tangent_fraction": share((right * solved).sum((1, 2)).clamp(min=0).sqrt() / speed.clamp(min=floor)),
            "speed_error": share((speed / found.length.clamp(min=floor) - 1).abs()),
            "unevenness": share(pieces.max(1).values / pieces.min(1).values.clamp(min=floor) - 1),
            "rank": torch.linalg.matrix_rank(jacobian)}
