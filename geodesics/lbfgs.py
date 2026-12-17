"""Batched L-BFGS: many small independent problems minimized side by side, each with its own history and step size."""
from __future__ import annotations

from collections import namedtuple

import torch

RUNNING, CONVERGED, ZERO, MAX_ITERATIONS, STALLED, NOT_FINITE = range(6)
STATUS = ("running", "converged", "zero", "max_iterations", "stalled", "not_finite")     # names of the codes
Minimum = namedtuple("Minimum", ["x", "energy", "gradient", "iterations", "status"])


def value_and_grad(problem, x):
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        energy = problem.energy(x)
        grad, = torch.autograd.grad(energy.sum(), x)
    return energy.detach(), grad


def minimize(problem, x, max_iter=200, gtol=1e-5, zero=0.0, memory=12, backtracks=20):
    """Minimizes problem.energy(x), which returns one nonnegative energy per row of x, for every row separately.

    problem.select(rows) must return the same problem restricted to some rows (a bool mask or an index).
    A row stops when |gradient| <= gtol * sqrt(energy). With coordinates scaled so that the Hessian is about the
    identity, as PathProblem and FitProblem do, the energy is then within a fraction gtol^2 / 2 of the minimum.
    It also stops when sqrt(energy) <= zero, where that ratio says nothing because the minimum is zero.
    """
    n, dim = x.shape
    out = Minimum(x.detach().clone(), x.new_full((n,), float("nan")), x.new_full((n,), float("nan")),
                  torch.zeros(n, dtype=torch.long, device=x.device),
                  torch.full((n,), RUNNING, dtype=torch.long, device=x.device))
    rows = torch.arange(n, device=x.device)             # which original row each active row is
    x = x.detach().clone()
    energy, grad = value_and_grad(problem, x)
    S, Y, R = [], [], []                                # steps, gradient changes, 1 / (s . y), or 0 for a skipped pair
    gamma = x.new_ones(n)

    for iteration in range(max_iter + 1):
        # 1. Which rows are finished
        size = grad.norm(dim=1)
        status = torch.full_like(rows, RUNNING)
        status[size <= gtol * energy.clamp(min=0).sqrt()] = CONVERGED
        status[energy.clamp(min=0).sqrt() <= zero] = ZERO
        status[~(torch.isfinite(energy) & torch.isfinite(size))] = NOT_FINITE
        if iteration == max_iter:
            status[status == RUNNING] = MAX_ITERATIONS
        open_ = out.status[rows] == RUNNING             # rows that had not finished before
        done = open_ & (status != RUNNING)
        _record(out, rows[done], x[done], energy[done], size[done], iteration, status[done])
        active = open_ & ~done
        if not active.any():
            break
        if active.float().mean() < 0.9:                 # drop finished rows once that saves real work
            keep = torch.nonzero(active)[:, 0]
            problem, rows, x, energy, grad, gamma, size = (problem.select(keep), rows[keep], x[keep], energy[keep],
                                                           grad[keep], gamma[keep], size[keep])
            S, Y, R = [s[keep] for s in S], [y[keep] for y in Y], [r[keep] for r in R]
            active = torch.ones_like(rows, dtype=torch.bool)

        # 2. Direction: the two-loop recursion
        d, a = grad.clone(), []
        for s, y, r in zip(reversed(S), reversed(Y), reversed(R)):
            a.append(r * (s * d).sum(1))
            d = d - a[-1][:, None] * y
        d = d * gamma[:, None]
        for s, y, r, alpha in zip(S, Y, R, reversed(a)):
            d = d + (alpha - r * (y * d).sum(1))[:, None] * s
        d = -d
        slope = (d * grad).sum(1)
        uphill = ~(slope < 0)
        if uphill.any():
            d[uphill], slope[uphill] = -grad[uphill], -(grad[uphill] ** 2).sum(1)

        # 3. Backtracking line search (Armijo), repeated only for the rows that need it
        step = torch.ones_like(energy)
        new_x = x + d
        new_energy, new_grad = value_and_grad(problem, new_x)
        for _ in range(backtracks):
            ok = new_energy <= energy + 1e-4 * step * slope + 1e-14 * energy.abs()
            retry = torch.nonzero(active & ~ok)[:, 0]
            if not len(retry):
                break
            t, rise = step[retry], new_energy[retry] - energy[retry]
            guess = -slope[retry] * t ** 2 / (2 * (rise - slope[retry] * t))        # minimum of the parabola
            t = torch.where(torch.isfinite(guess), torch.minimum(torch.maximum(guess, 0.1 * t), 0.5 * t), 0.1 * t)
            step[retry], new_x[retry] = t, x[retry] + t[:, None] * d[retry]
            new_energy[retry], new_grad[retry] = value_and_grad(problem.select(retry), new_x[retry])
        failed = active & ~(new_energy <= energy + 1e-4 * step * slope + 1e-14 * energy.abs())
        if failed.any():
            new_x[failed], new_energy[failed], new_grad[failed] = x[failed], energy[failed], grad[failed]
            history = torch.stack([r != 0 for r in R]).any(0) if R else torch.zeros_like(failed)
            stuck = failed & ~history                   # not even plain gradient descent helps any more
            _record(out, rows[stuck], x[stuck], energy[stuck], size[stuck], iteration, STALLED)
            for r in R:
                r[failed] = 0                           # otherwise forget the history and try once more
            gamma[failed] = 1

        # 4. History, only where the curvature along the step is positive
        s, y = new_x - x, new_grad - grad
        sy, yy = (s * y).sum(1), (y * y).sum(1)
        good = sy > 1e-10 * s.norm(dim=1) * yy.sqrt()
        S.append(s), Y.append(y), R.append(torch.where(good, 1 / sy, torch.zeros_like(sy)))
        gamma = torch.where(good, sy / yy, gamma)
        if len(S) > memory:
            del S[0], Y[0], R[0]
        x, energy, grad = new_x, new_energy, new_grad
    return out


def _record(out, rows, x, energy, gradient, iteration, status):
    out.x[rows], out.energy[rows], out.gradient[rows] = x, energy, gradient
    out.iterations[rows], out.status[rows] = iteration, status
