"""Slow, independent solver for one query at a time, with dense Jacobians. Only used to check geodesics.solver.

It shares no code with the batched solver: other parameterization (the raw knots), other optimizer (torch's L-BFGS
with a strong Wolfe line search), dense G. The interface is that of the accompanying robot_ood_reference.py, of which
only the last test was available when this was written:

    out = compare(y, D, F, starts, K=8, lam=1.0)        # {"euclidean", "frozen", "chord", "geodesic"}
    out = compare(y, D, None, starts, field=smooth_precision(bank, bandwidth, ridge))    # no "chord"

y (H,), D maps (d,) to (H,), F maps independent candidates (N, H) to (N, m), starts is a list of codes (d,). Every
entry holds score, z, q, gradient and ok; the geodesic also path, energy and start_energy.
"""
from __future__ import annotations

import torch


def jacobian(function, x):
    return torch.autograd.functional.jacobian(function, x)


def smooth_precision(bank, bandwidth, ridge):
    """p (N, H) -> (N, H, H): inverse of the Gaussian-weighted covariance of the bank around p, plus a ridge."""
    def field(p):
        out = []
        for x in p:
            w = torch.softmax(-((bank - x) ** 2).sum(1) / (2 * bandwidth ** 2), 0)
            centred = bank - w @ bank
            out.append(torch.linalg.inv(centred.T @ (w[:, None] * centred) + ridge * torch.eye(len(x), dtype=x.dtype)))
        return torch.stack(out)
    return field


def _minimize(energy, parts, steps, tolerance):
    parts = [p.detach().clone().requires_grad_(True) for p in parts]
    optimizer = torch.optim.LBFGS(parts, max_iter=steps, max_eval=4 * steps, tolerance_grad=tolerance / 100,
                                  tolerance_change=1e-15, history_size=30, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        value = energy(*parts)
        value.backward()
        return value
    optimizer.step(closure)
    value = energy(*parts)
    gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(value, parts)]).norm()
    good = bool(torch.isfinite(value)) and float(gradient) <= tolerance * max(1.0, float(value.detach().abs().sqrt()))
    return [p.detach() for p in parts], value.detach(), float(gradient), good


def compare(y, D, F, starts, K=8, lam=1.0, steps=500, field=None, tolerance=1e-5):
    y = y.detach()
    lift = (lambda p: torch.cat([p, lam * F(p)], 1)) if F is not None and lam else (lambda p: p)

    def best(solve, inits):
        found = [solve(init) for init in inits]
        return min(found, key=lambda r: (not r["ok"], float(r["energy"])))

    def projection(distance2):
        def solve(z):
            (z,), value, gradient, good = _minimize(distance2, [z], steps, tolerance)
            return {"score": float(value.clamp(min=0).sqrt()), "z": z, "q": D(z).detach(), "energy": value,
                    "gradient": gradient, "ok": good}
        return solve

    out = {"euclidean": best(projection(lambda z: ((D(z) - y) ** 2).sum()), starts)}
    q = out["euclidean"]["q"]
    if field is not None:
        G = field(q[None])[0].detach()
    else:
        G = torch.eye(len(y), dtype=y.dtype)
        if F is not None and lam:
            J = jacobian(lambda p: F(p[None])[0], q)
            G = G + lam ** 2 * J.T @ J
    refined = [out["euclidean"]["z"]] + [projection(lambda z: ((D(z) - y) ** 2).sum())(z)["z"] for z in starts]
    out["frozen"] = best(projection(lambda z: (D(z) - y) @ G @ (D(z) - y)), refined)
    if field is None:
        target = lift(y[None])[0].detach()
        out["chord"] = best(projection(lambda z: ((lift(D(z)[None])[0] - target) ** 2).sum()), refined)

    def segments(z, knots):
        path = torch.cat([D(z)[None], knots, y[None]])
        if field is None:
            return (lift(path).diff(dim=0) ** 2).sum(1)
        delta = path.diff(dim=0)
        return torch.einsum("ki,kij,kj->k", delta, field((path[1:] + path[:-1]) / 2), delta)

    def path_from(z):
        s = torch.arange(1, K, dtype=y.dtype)[:, None] / K
        start = D(z).detach() + s * (y - D(z).detach())
        first = K * segments(z, start).sum().detach()
        (z, knots), value, gradient, good = _minimize(lambda a, b: K * segments(a, b).sum(), [z, start], steps, tolerance)
        return {"score": float(segments(z, knots).clamp(min=0).sqrt().sum()), "z": z, "q": D(z).detach(), "energy": value,
                "start_energy": first, "gradient": gradient, "ok": good,
                "path": torch.cat([D(z)[None], knots, y[None]]).detach()}
    out["geodesic"] = best(path_from, refined)
    return out
