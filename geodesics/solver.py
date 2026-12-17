"""Point-to-manifold geodesics: the shortest path, in the metric G_c, from the familiar manifold M to a hidden state.

For a query y the unknowns are the code z of the starting point q = D(z) and the interior knots p_1 .. p_{K-1} of a
path in the full hidden space. The end p_K = y is fixed; only p_0 = D(z) has to lie on M. The minimized energy is

    E_K = K * sum_i |Psi_c(p_{i+1}) - Psi_c(p_i)|^2,      Psi_c(h) = (h, lam F_c(h)).

A minimizer has constant speed, so E_K = length^2 there. The result is a local numerical solution, not a certified
global minimum. Conventions: decoders map (n, points, d) to (n, points, dim); see PullbackMetric for the metric.
"""
from __future__ import annotations

import math
from collections import namedtuple

import torch
from torch.func import jvp

from geodesics.lbfgs import CONVERGED, STATUS, ZERO, minimize

RCOND = 1e-9        # eigenvalues of J^T G J below this share of the largest one count as zero
Fit = namedtuple("Fit", ["z", "q", "distance", "status", "iterations", "all_z", "all_distance"])
Geodesic = namedtuple("Geodesic", [
    "z", "q", "log",            # code and position of the starting point, and the estimate of Log_q(y)
    "length", "energy",         # sum of the lifted segment lengths, and E_K
    "straight",                 # lifted length of the straight line the solver started from. Not a solution.
    "speed",                    # |log| in the metric G_c(q); equals the length for an exact geodesic
    "tangency",                 # share of log that is tangent to M, in the metric G_c(q): 0 normal, 1 tangent
    "unevenness",               # longest divided by shortest lifted segment, minus 1; 0 at constant speed
    "gradient", "iterations", "status", "path"])


def ok(status):
    return (status == CONVERGED) | (status == ZERO)


def status_names(status):
    return [STATUS[s] for s in status.tolist()]


# Linear algebra that copes with rank-deficient tangent spaces
def solve_gram(gram, right):
    """Pseudo-inverse of symmetric positive semidefinite (n, d, d) matrices times right (n, d, k), and their ranks."""
    return (torch.linalg.pinv(gram, rtol=RCOND, hermitian=True) @ right,
            torch.linalg.matrix_rank(gram.detach(), rtol=RCOND, hermitian=True))


def tangent(decoder, z):
    """J_D(z), (n, dim, d). Its columns span the tangent space of M at D(z), wherever it has full rank."""
    d = z.shape[1]
    points = z[:, None].repeat(1, d, 1)
    directions = torch.eye(d, dtype=z.dtype, device=z.device).repeat(len(z), 1, 1)
    return jvp(decoder, (points,), (directions,))[1].transpose(1, 2)


def orthonormal(vectors):
    """Orthonormal bases of the column spaces of (n, dim, k) matrices of full rank.

    The copy matters: in PyTorch 2.4.1 on a Mac, multiplying by the factor that qr returns can crash the process.
    """
    return torch.linalg.qr(vectors)[0].contiguous()


def whitening(jacobian, floor=1e-8):
    """(n, d, d) change of code coordinates in which |J dz|^2 is half the squared length, so the Hessian is about I."""
    value, vector = torch.linalg.eigh(jacobian.transpose(1, 2) @ jacobian)
    value = torch.maximum(value, floor * value[:, -1:]).clamp(min=torch.finfo(value.dtype).tiny)
    return vector / (2 * value).sqrt()[:, None]


# Euclidean projection onto M, which is the solution for lam = 0 and the start of the path solver
class FitProblem:
    def __init__(self, decoder, y, z0, scale):
        self.decoder, self.y, self.z0, self.scale = decoder, y, z0, scale

    def code(self, x):
        return self.z0 + (self.scale @ x[:, :, None])[:, :, 0]

    def energy(self, x):
        return ((self.y - self.decoder(self.code(x)[:, None])[:, 0]) ** 2).sum(1)

    def select(self, rows):
        return FitProblem(self.decoder.select(rows), self.y[rows], self.z0[rows], self.scale[rows])


def nearest_fit(decoder, y, starts, zero, max_iter=200, gtol=1e-5):
    """Euclidean closest point of M to y (n, dim), from several starting codes (n, s, d); keeps the best converged one."""
    n, s, d = starts.shape
    rows = torch.arange(n, device=y.device).repeat_interleave(s)
    many, z0, target = decoder.select(rows), starts.reshape(n * s, d), y[rows]
    problem = FitProblem(many, target, z0, whitening(tangent(many, z0)))
    found = minimize(problem, torch.zeros_like(z0), max_iter, gtol, zero)
    z, distance = problem.code(found.x).reshape(n, s, d), found.energy.clamp(min=0).sqrt().reshape(n, s)
    status, iterations = found.status.reshape(n, s), found.iterations.reshape(n, s)
    best = _best(distance, ok(status))
    pick = lambda v: v[torch.arange(n, device=y.device), best]
    return Fit(pick(z), decoder(pick(z)[:, None])[:, 0], pick(distance), pick(status), iterations.sum(1), z,
               torch.where(ok(status), distance, torch.full_like(distance, float("nan"))))


def _best(value, converged):
    """Index of the lowest value among the converged ones of each row, or among all if none converged."""
    value = torch.nan_to_num(value, nan=math.inf)
    penalty = torch.where(converged.any(1, keepdim=True) & ~converged, math.inf, 0.0)
    return (value + penalty).argmin(1)


# The path problem
class PathProblem:
    """E_K as a function of (code coordinates, bend coordinates).

    The knots are the straight line from D(z) to y plus a bend that vanishes at both ends, so z and the interior
    knots stay completely free. The bend is written in the eigenvectors of the discrete path energy, scaled so that
    the Hessian is the identity for lam = 0 and the number of iterations hardly depends on K.
    """

    def __init__(self, decoder, metric, y, z0, scale, knots, _parts=None):
        self.decoder, self.metric, self.y, self.z0, self.scale, self.knots = decoder, metric, y, z0, scale, knots
        if _parts is None:
            k = torch.arange(1, knots, dtype=y.dtype, device=y.device)
            modes = math.sqrt(2 / knots) * torch.sin(math.pi / knots * k[:, None] * k)
            basis = modes / (2 * knots * (2 - 2 * torch.cos(math.pi / knots * k))).sqrt()
            with torch.no_grad():
                _parts = basis, metric.lift(y[:, None])
        self.basis, self.end = _parts

    def select(self, rows):
        return PathProblem(self.decoder.select(rows), self.metric.select(rows), self.y[rows], self.z0[rows],
                           self.scale[rows], self.knots, (self.basis, self.end[rows]))

    @property
    def unknowns(self):
        return self.z0.shape[1] + (self.knots - 1) * self.y.shape[1]

    def code(self, x):
        d = self.z0.shape[1]
        return self.z0 + (self.scale @ x[:, :d, None])[:, :, 0]

    def path(self, x):
        """p_0 .. p_{K-1}, (n, K, dim). The last knot is y itself."""
        d = self.z0.shape[1]
        q = self.decoder(self.code(x)[:, None])
        s = torch.arange(1, self.knots, dtype=x.dtype, device=x.device)[:, None] / self.knots
        bend = self.basis @ x[:, d:].reshape(len(x), self.knots - 1, -1)
        return torch.cat([q, q + s * (self.y[:, None] - q) + bend], dim=1)

    def segments(self, x):
        return torch.cat([self.metric.lift(self.path(x)), self.end], dim=1).diff(dim=1)

    def energy(self, x):
        return self.knots * (self.segments(x) ** 2).sum((1, 2))


def point_to_manifold(decoder, metric, y, z0, zero, knots=8, max_iter=300, gtol=1e-5):
    """Optimized geodesics from M to each y (n, dim), starting from the codes z0 (n, d) of the Euclidean fit."""
    if knots < 2:
        raise ValueError("the velocity estimate needs at least two segments")
    problem = PathProblem(decoder, metric, y, z0, whitening(tangent(decoder, z0)), knots)
    start = y.new_zeros(len(y), problem.unknowns)
    with torch.no_grad():
        straight = problem.segments(start).norm(dim=2).sum(1)
    found = minimize(problem, start, max_iter, gtol, zero)
    with torch.no_grad():
        z, path = problem.code(found.x), torch.cat([problem.path(found.x), y[:, None]], dim=1)
        pieces = problem.segments(found.x).norm(dim=2)
    log, speed, tangency = logarithm(decoder, metric, z, path)
    length = pieces.sum(1)
    uneven = pieces.max(1).values / pieces.min(1).values.clamp(min=torch.finfo(y.dtype).tiny) - 1
    at_zero = length <= zero
    return Geodesic(z, path[:, 0], log, length, found.energy, straight, speed, torch.where(at_zero, 0 * length, tangency),
                    torch.where(at_zero, 0 * length, uneven), found.gradient, found.iterations, found.status, path)


def logarithm(decoder, metric, z, path):
    """Initial velocity of a path over time [0, 1], an estimate of Log_q(y) along the computed branch.

    Second-order one-sided difference. Returns it with its length in G_c(q) and its tangential share.
    """
    knots, q = path.shape[1] - 1, path[:, 0]
    v = knots * (-3 * path[:, 0] + 4 * path[:, 1] - path[:, 2]) / 2
    speed = metric.norm(q, v)
    return v, speed, tangential_share(metric, q, tangent(decoder, z), v, speed)


def tangential_share(metric, q, jacobian, v, speed):
    """Sine of the angle between v and the normal space of M at q, measured in G_c(q).

    It is |P_T v| / |v| with P_T the G-orthogonal projection onto the span of J_D, so it does not depend on how M is
    parameterized. It is zero exactly when J_D^T G_c(q) v = 0.
    """
    moved = metric.times(q, jacobian)                                               # G J
    right = moved.transpose(1, 2) @ v[:, :, None]                                   # J^T G v
    solved, _ = solve_gram(jacobian.transpose(1, 2) @ moved, right)
    return (right * solved).sum((1, 2)).clamp(min=0).sqrt() / speed.clamp(min=torch.finfo(v.dtype).tiny)


def frozen_metric_distance(decoder, metric, y, z):
    """The local approximation: D made affine and G_c held constant at the Euclidean fit D(z), then solved exactly.

    This is the length of (I - J (J^T G J)^+ J^T G)(y - q) in G = G_c(q). Nothing is optimized along a path.
    """
    q = decoder(z[:, None])[:, 0]
    jacobian, r = tangent(decoder, z), y - q
    moved = metric.times(q, jacobian)
    along, _ = solve_gram(jacobian.transpose(1, 2) @ moved, moved.transpose(1, 2) @ r[:, :, None])
    return metric.norm(q, r - (jacobian @ along)[:, :, 0])
