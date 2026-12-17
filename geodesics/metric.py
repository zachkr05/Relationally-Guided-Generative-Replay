"""The positive-definite pullback metric G_c(h) = I + lam^2 J_F(h)^T J_F(h).

It is the Euclidean metric of the augmented embedding Psi_c(h) = (h, lam * F_c(h)), pulled back to hidden space. The
identity keeps the directions that the rest of the transformer discards. That is a modelling choice: with
J_F^T J_F alone, moving along a discarded direction would cost nothing.
"""
from __future__ import annotations

import torch
from torch.func import jacrev, jvp, vjp


class Everywhere:
    """Makes a plain function usable where a problem can be restricted to some of its rows."""

    def __init__(self, function):
        self.function = function

    def __call__(self, x):
        return self.function(x)

    def select(self, rows):
        return self


class PullbackMetric:
    """downstream maps candidate states (n, points, dim) to (n, points, m), with a context fixed for each of the n rows."""

    def __init__(self, downstream, lam):
        if lam < 0:
            raise ValueError("lam must not be negative")
        self.downstream, self.lam = downstream, float(lam)

    def select(self, rows):
        return PullbackMetric(self.downstream.select(rows), self.lam)

    def lift(self, h):
        """Psi_c(h), (n, points, dim + m)."""
        return torch.cat([h, self.lam * self.downstream(h)], dim=-1) if self.lam else h

    def push(self, h, v):
        """J_F(h) v for tangent vectors v (n, dim, k) at h (n, dim): a Jacobian-vector product, no Jacobian is built."""
        points = h[:, None].repeat(1, v.shape[2], 1)
        return jvp(self.downstream, (points,), (v.transpose(1, 2),))[1].transpose(1, 2)

    def times(self, h, v):
        """G_c(h) v for v (n, dim, k): one Jacobian-vector and one vector-Jacobian product per column."""
        if not self.lam:
            return v
        points = h[:, None].repeat(1, v.shape[2], 1)
        pushed = jvp(self.downstream, (points,), (v.transpose(1, 2),))[1]
        back, = vjp(self.downstream, points)[1](pushed)
        return v + self.lam ** 2 * back.transpose(1, 2)

    def norm(self, h, v):
        """Length of one tangent vector per row, v (n, dim)."""
        squared = (v ** 2).sum(1)
        if self.lam:
            squared = squared + self.lam ** 2 * (self.push(h, v[:, :, None]) ** 2).sum((1, 2))
        return squared.sqrt()

    def jacobian(self, h):
        """J_F as dense (n, m, dim) matrices. Only for checks on a handful of points."""
        rows = [jacrev(lambda x, i=i: self.downstream.select(torch.tensor([i], device=h.device))(x[None, None])[0, 0])(h[i])
                for i in range(len(h))]
        return torch.stack(rows)

    def dense(self, h):
        """G_c as dense (n, dim, dim) matrices. Only for checks on a handful of points."""
        jacobian = self.jacobian(h)
        return torch.eye(h.shape[1], dtype=h.dtype, device=h.device) + self.lam ** 2 * jacobian.transpose(1, 2) @ jacobian
