"""Metrics on the hidden space R^H, in the form the solvers need.

Every metric offers lift-based or midpoint-based path steps whose squared lengths add up to the path energy:

    steps(path)   (n, K + 1, H) knots -> (n, K, m) vectors; |steps_i| is the length of segment i
    times(h, v)   G(h) v for v (n, H, k)
    norm(h, v)    length of one tangent vector per row in G(h)
    select(rows)  the same metric for some of the queries

Metrics whose distance between two points is a norm in some lifted space also offer lift(h); projections use it.
"""
from __future__ import annotations

import torch
from torch.func import jvp, vjp


class Everywhere:
    """Makes a plain function usable where a problem can be restricted to some of its rows."""

    def __init__(self, function):
        self.function = function

    def __call__(self, x):
        return self.function(x)

    def select(self, rows):
        return self


class Euclidean:
    def select(self, rows):
        return self

    def lift(self, h):
        return h


class PullbackMetric:
    """G_c(h) = I + lam^2 J_F(h)^T J_F(h), the Euclidean metric pulled back through Psi_c(h) = (h, lam F_c(h)).

    downstream maps candidate states (n, points, H) to (n, points, m), with a context fixed for each of the n rows.
    The identity keeps directions that the rest of the transformer discards, so G is always positive definite.
    """

    def __init__(self, downstream, lam):
        if lam < 0:
            raise ValueError("lam must not be negative")
        self.downstream, self.lam = downstream, float(lam)

    def select(self, rows):
        return PullbackMetric(self.downstream.select(rows), self.lam)

    def lift(self, h):
        """Psi_c(h), (n, points, H + m)."""
        return torch.cat([h, self.lam * self.downstream(h)], dim=-1) if self.lam else h

    def steps(self, path):
        return self.lift(path).diff(dim=1)

    def push(self, h, v):
        """J_F(h) v for v (n, H, k) at h (n, H), without building the Jacobian."""
        points = h[:, None].repeat(1, v.shape[2], 1)
        return jvp(self.downstream, (points,), (v.transpose(1, 2),))[1].transpose(1, 2)

    def times(self, h, v):
        if not self.lam:
            return v
        points = h[:, None].repeat(1, v.shape[2], 1)
        pushed = jvp(self.downstream, (points,), (v.transpose(1, 2),))[1]
        back, = vjp(self.downstream, points)[1](pushed)
        return v + self.lam ** 2 * back.transpose(1, 2)

    def norm(self, h, v):
        squared = (v ** 2).sum(1)
        if self.lam:
            squared = squared + self.lam ** 2 * (self.push(h, v[:, :, None]) ** 2).sum((1, 2))
        return squared.sqrt()


class FrozenPullback:
    """The one matrix G_c(q), used everywhere. Its lift is linear: h -> (h, lam J_F(q) h)."""

    def __init__(self, metric, q):
        self.metric, self.q = metric, q

    def select(self, rows):
        return FrozenPullback(self.metric.select(rows), self.q[rows])

    def lift(self, h):
        if not self.metric.lam:
            return h
        pushed = self.metric.push(self.q, h.transpose(1, 2)).transpose(1, 2)
        return torch.cat([h, self.metric.lam * pushed], dim=-1)


class LocalCovariance:
    """G(p) = (Sigma(p) + ridge I)^-1, with Sigma the Gaussian-weighted covariance of bank states around p.

    Weights, mean and covariance are recomputed at every point and differentiated through. There is no hard choice of
    neighbours, so the metric is smooth. Unlike the pullback metric it can be smaller than the Euclidean one.
    """

    def __init__(self, bank, bandwidth, ridge):
        self.bank, self.bandwidth, self.ridge = bank, float(bandwidth), float(ridge)

    def select(self, rows):
        return self

    def factor(self, p):
        """Cholesky factor L (..., H, H) of Sigma(p) + ridge I for points p (..., H)."""
        flat = p.reshape(-1, p.shape[-1])
        square = (flat ** 2).sum(1, keepdim=True) - 2 * flat @ self.bank.T + (self.bank ** 2).sum(1)
        w = (-square / (2 * self.bandwidth ** 2)).softmax(-1)                                   # (points, bank)
        mean = w @ self.bank
        root = w.clamp(min=torch.finfo(w.dtype).tiny).sqrt()[:, :, None] * (self.bank[None] - mean[:, None])
        sigma = root.transpose(1, 2) @ root
        eye = torch.eye(p.shape[-1], dtype=p.dtype, device=p.device)
        return torch.linalg.cholesky(sigma + self.ridge * eye).reshape(*p.shape, p.shape[-1])

    def steps(self, path):
        """Segments measured with the matrix at their own midpoint."""
        factor = self.factor((path[:, 1:] + path[:, :-1]) / 2)
        return torch.linalg.solve_triangular(factor, path.diff(dim=1)[..., None], upper=False)[..., 0]

    def times(self, h, v):
        return torch.cholesky_solve(v, self.factor(h))

    def norm(self, h, v):
        return torch.linalg.solve_triangular(self.factor(h), v[:, :, None], upper=False).norm(dim=(1, 2))

    def log_likelihood(self, p):
        """Log density of p under N(mean(p), Sigma(p) + ridge I); picks bandwidth and ridge on familiar states."""
        square = torch.cdist(p, self.bank) ** 2
        mean = (-square / (2 * self.bandwidth ** 2)).softmax(-1) @ self.bank
        factor = self.factor(p)
        z = torch.linalg.solve_triangular(factor, (p - mean)[:, :, None], upper=False)[..., 0]
        return -(z ** 2).sum(1) / 2 - factor.diagonal(dim1=1, dim2=2).log().sum(1)


class FrozenCovariance:
    """LocalCovariance with the matrix at q used everywhere."""

    def __init__(self, factor):
        self.factor = factor                            # (n, H, H)

    @classmethod
    def at(cls, metric, q):
        return cls(metric.factor(q))

    def select(self, rows):
        return FrozenCovariance(self.factor[rows])

    def lift(self, h):
        return torch.linalg.solve_triangular(self.factor, h.transpose(1, 2), upper=False).transpose(1, 2)
