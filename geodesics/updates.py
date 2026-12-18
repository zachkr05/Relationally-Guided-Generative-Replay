from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch.func import jvp, vjp

from geodesics.solver import orthonormal, solve_gram, tangent


# Two families of changed decoders. Both start at the familiar decoder.
class Reweighted:

    def __init__(self, model, parameters):
        self.model, self.parameters = model, parameters

    @staticmethod
    def start(model):
        return tuple(p.detach().clone() for p in model.decoder.parameters())

    def select(self, rows):
        return self

    def __call__(self, z):
        m, (w1, b1, w2, b2, w3, b3) = self.model, self.parameters
        h = F.silu(F.linear(z * m.code_std + m.code_mean, w1, b1))
        return m.mean + m.scale * F.linear(F.silu(F.linear(h, w2, b2)), w3, b3)


class Modulated:

    def __init__(self, model, parameters):
        self.model, self.parameters = model, parameters

    @staticmethod
    def start(model):
        weight = model.decoder[0].weight
        return (weight.new_zeros(1, 4 * weight.shape[0]),)

    def select(self, rows):
        return self if len(self.parameters[0]) == 1 else Modulated(self.model, (self.parameters[0][rows],))

    def __call__(self, z):
        m, (scale1, shift1, scale2, shift2) = self.model, self.parameters[0][:, None].chunk(4, dim=-1)
        first, _, second, _, last = m.decoder
        h = F.silu(first(z * m.code_std + m.code_mean)) * (1 + scale1) + shift1
        return m.mean + m.scale * last(F.silu(second(h)) * (1 + scale2) + shift2)


FAMILIES = {"weights": Reweighted, "modulation": Modulated}


# What changes in a surface
def projector(jacobian):
    return jacobian @ solve_gram(jacobian.transpose(1, 2) @ jacobian, jacobian.transpose(1, 2))[0]


def shell_energy(old, new):
    metric, changed, mixed = old.transpose(1, 2) @ old, new.transpose(1, 2) @ new, old.transpose(1, 2) @ new
    relative = torch.linalg.solve(metric, changed - metric)
    overlap = torch.linalg.solve(metric, mixed) @ torch.linalg.solve(changed, mixed.transpose(1, 2))
    return torch.einsum("nij,nji->n", relative, relative) + old.shape[2] - overlap.diagonal(dim1=1, dim2=2).sum(1)


def tilt(old, new):
    a, b = (orthonormal(j) for j in (old, new))
    return torch.rad2deg(torch.linalg.svdvals(a.transpose(1, 2) @ b)[:, -1].clamp(max=1).arccos())


def split_change(decoder, changed, z):
    moved = (changed(z[:, None]) - decoder(z[:, None]))[:, 0]
    along = (projector(tangent(decoder, z)) @ moved[:, :, None])[:, :, 0]
    return moved - along, along


def shape_derivative(metric, q, log, velocity):
    return -(metric.times(q, log[:, :, None])[:, :, 0] * velocity).sum(1)


# Updates
def _same(points):
    return points


def reproject(decoder, z, goal, lift=_same):
    both = lambda codes: lift(decoder(codes))
    jacobian = tangent(both, z)
    gram = jacobian.transpose(1, 2) @ jacobian
    damped = gram + 1e-6 * gram.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(z.shape[1]).to(gram)
    return z + torch.linalg.solve(damped, jacobian.transpose(1, 2) @ (goal - both(z[:, None]))[:, 0, :, None])[:, :, 0]


def update(model, family, z, target, cfg, anchors=None, free=False, metric=None, anchor_metric=None, seed=0):
    build, generator = FAMILIES[family], torch.Generator().manual_seed(seed)
    old, parameters = Reweighted(model, Reweighted.start(model)), [p.requires_grad_() for p in build.start(model)]
    optimizer = torch.optim.Adam(parameters, lr=cfg["lr"][family])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["steps"])
    unit, lift = float(model.scale) ** 2, metric.lift if metric else _same
    draw = lambda n: torch.randperm(n, generator=generator)[:cfg["batch"]].to(z.device)
    with torch.no_grad():
        goal = lift(target[:, None])
        codes = z if anchors is None else torch.cat([z, anchors])
        shape = tangent(old, codes) if cfg["shell"] else None
    for step in range(cfg["steps"]):
        new = build(model, parameters)
        if free and step % cfg["every"] == 0:
            with torch.no_grad():
                z = reproject(new, z, goal, lift)
        loss = (lift(new(z[:, None])) - goal).pow(2).sum(-1).mean() / unit
        if anchors is not None:
            some = draw(len(anchors))
            held, lift_held = anchors[some][:, None], anchor_metric.select(some).lift if anchor_metric else _same
            with torch.no_grad():
                before = lift_held(old(held))
            loss = loss + cfg["anchor"] * (lift_held(new(held)) - before).pow(2).sum(-1).mean() / unit
        if cfg["shell"]:
            some = draw(len(codes))
            loss = loss + cfg["shell"] * shell_energy(shape[some], tangent(new, codes[some])).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return build(model, tuple(p.detach() for p in parameters))


def retrain(model, x, replay, cfg, joint):
    model = copy.deepcopy(model).requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters() if joint else model.decoder.parameters(), lr=cfg["lr"]["weights"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["steps"])
    unit = float(model.scale) ** 2
    for _ in range(cfg["steps"]):
        loss = sum((model.decode(model.encode(h)) - h).pow(2).sum(1).mean() / unit for h in (x, replay))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval().requires_grad_(False)


def linear_step(model, family, z, displacement, cfg, anchors=None, metric=None, anchor_metric=None):
    build, lift, lift_anchors = FAMILIES[family], *(m.lift if m else _same for m in (metric, anchor_metric))
    start = build.start(model)

    def linear(codes, lifted):
        at = lambda *p: lifted(build(model, p)(codes[:, None]))[:, 0]
        back = vjp(at, *start)[1]
        return (lambda d: jvp(at, start, d)[1]), back

    push, pull = linear(z, lift)
    with torch.no_grad():
        q = Reweighted(model, Reweighted.start(model))(z[:, None])
        s = (lift(q + displacement[:, None]) - lift(q))[:, 0]
    terms = [(push, pull, 1.0)]
    if anchors is not None:
        terms.append((*linear(anchors, lift_anchors), cfg["anchor_weight"] * len(z) / len(anchors)))
    dot = lambda a, b: sum((x * y).sum() for x, y in zip(a, b))
    right = pull(s)
    ridge = None

    def normal(d):
        out = [torch.zeros_like(x) for x in d]
        for forward, backward, weight in terms:
            out = [o + weight * b for o, b in zip(out, backward(forward(d)))]
        return tuple(out) if ridge is None else tuple(o + ridge * x for o, x in zip(out, d))

    ridge = cfg["damping"] * float(dot(right, normal(right)) / dot(right, right))     # relative to the size of J^T J
    delta, residual = tuple(torch.zeros_like(x) for x in start), right
    direction, size = residual, dot(residual, residual)
    first = float(size)
    for _ in range(cfg["iterations"]):
        moved = normal(direction)
        step = size / dot(direction, moved)
        delta = tuple(x + step * d for x, d in zip(delta, direction))
        residual = tuple(r - step * m for r, m in zip(residual, moved))
        new = dot(residual, residual)
        if float(new) < 1e-20 * first:
            break
        direction, size = tuple(r + new / size * d for r, d in zip(residual, direction)), new
    left = (s - push(delta))[:, :displacement.shape[1]]
    return build(model, tuple(a + b for a, b in zip(start, delta))), left
