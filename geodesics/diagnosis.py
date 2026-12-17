"""What kind of change do new data need: none, a bent surface, a context, or a new coordinate?

V is the normal displacement of a state from the familiar manifold, Q its footpoint and C a slow context. By the law of
total variance, the mean squared displacement splits into

    E|V|^2  =  what Q predicts      +  what C predicts on top   +  what neither predicts
               (bend the surface)      (modulate it)               (a new coordinate, and noise)

The last two are measured with a nearest-neighbour regression of V on Q. Familiar states that were not used for fitting
go through the same regression and give the noise level, so its own error cancels.

Samples are grouped by scene. A neighbour always comes from another scene and every scene counts once: steps of one
episode share whatever is special about it, and would make any displacement look predictable from the footpoint.
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np
import torch

from geodesics.solver import orthonormal, tangent

Displaced = namedtuple("Displaced", ["v", "z", "scene", "context"])     # (n, dim), (n, d), (n,), (n,) or None


def neighbours(query, bank, k, same_context=False, chunk=1024):
    """(n, k) rows of the bank: the closest codes of the k closest other scenes. -1 where there are fewer scenes."""
    scenes, index = np.unique(bank.scene, return_inverse=True)
    device = bank.z.device
    index, found = torch.as_tensor(index.reshape(-1), device=device), []
    own = torch.as_tensor(np.array([{s: i for i, s in enumerate(scenes)}.get(s, -1) for s in query.scene]), device=device)
    for rows in torch.arange(len(query.z), device=device).split(chunk):
        gap = torch.cdist(query.z[rows], bank.z)
        gap = gap.masked_fill(own[rows][:, None] == index[None], float("inf"))
        if same_context:
            at = rows.cpu().numpy()
            gap = gap.masked_fill(torch.as_tensor(query.context[at][:, None] != bank.context[None], device=device), float("inf"))
        if len(scenes) < len(bank.scene):                       # the closest sample of every scene
            best = torch.full((len(rows), len(scenes)), float("inf"), dtype=gap.dtype, device=device)
            best = best.scatter_reduce(1, index.expand(len(rows), -1), gap, "amin")
            values, chosen = best.topk(min(k, len(scenes)), largest=False)
            hit = (gap[:, None] == values[:, :, None]) & (index[None, None] == chosen[:, :, None])
            nearest = hit.float().argmax(2)
        else:
            values, nearest = gap.topk(min(k, len(scenes)), largest=False)
        found.append(nearest.masked_fill(~torch.isfinite(values), -1))
    return torch.cat(found)


def predicted(bank, rows):
    """Mean displacement of the neighbours: the estimate of E[V | Q], or of E[V | Q, C]. Zero without any neighbour."""
    used = (rows >= 0).to(bank.v)
    return (bank.v[rows.clamp(min=0)] * used[:, :, None]).sum(1) / used.sum(1, keepdim=True).clamp(min=1)


def own_past(left, scene, gap):
    """Mean of what the footpoint left unexplained earlier in the same episode, at least `gap` samples before each one.

    The simplest context an episode can have is a constant offset. The gap keeps neighbouring steps, which are always
    alike, from passing for a context. Samples of an episode are stored in temporal order. Zero without any past.
    """
    out, scene = torch.zeros_like(left), np.asarray(scene)
    for s in np.unique(scene):
        rows = torch.as_tensor(np.flatnonzero(scene == s), device=left.device)
        if len(rows) > gap:
            mean = left[rows].cumsum(0) / torch.arange(1, len(rows) + 1, device=left.device)[:, None]
            out[rows[gap:]] = mean[:len(rows) - gap]
    return out


def position(scene):
    """(n,) how many samples of the same episode come before each one."""
    out, scene = np.zeros(len(scene), dtype=int), np.asarray(scene)
    for s in np.unique(scene):
        rows = np.flatnonzero(scene == s)
        out[rows] = np.arange(len(rows))
    return out


def per_scene(squared, scene):
    """Mean over the samples of every scene, in the order of np.unique."""
    _, index = np.unique(scene, return_inverse=True)
    squared = squared.cpu().numpy()
    return np.bincount(index.reshape(-1), squared) / np.bincount(index.reshape(-1))


def larger(new, familiar, draws, seed=0):
    """One-sided permutation p-value for mean(new) > mean(familiar), exchanging whole scenes."""
    rng, both, n = np.random.default_rng(seed), np.concatenate([new, familiar]), len(new)
    observed = new.mean() - familiar.mean()
    total, count = both.sum(), 0
    for _ in range(draws):
        part = both[rng.permutation(len(both))[:n]].sum()
        count += part / n - (total - part) / (len(both) - n) >= observed - 1e-15
    return (1 + count) / (1 + draws)


def new_directions(bank, rows, reference, reference_rows, decoder, level=0.99):
    """How many directions vary at a fixed footpoint (and context) beyond the noise: the median over samples.

    At every sample, the covariance of its neighbours' displacements inside the normal space there. The threshold is a
    high quantile of the largest eigenvalue at familiar samples. A direction that turns within the neighbourhood
    can count twice, so this is an upper estimate.
    """
    def eigenvalues(data, at):
        at = at[(at >= 0).all(1)]
        some = torch.as_tensor(np.random.default_rng(0).permutation(len(at))[:400], device=at.device)
        at = at[some]
        if not len(at):
            return None
        basis = orthonormal(tangent(decoder, data.z[at[:, 0]]))
        v = data.v[at] - data.v[at].mean(1, keepdim=True)
        v = v - (v @ basis) @ basis.transpose(1, 2)
        return torch.linalg.svdvals(v) ** 2 / (at.shape[1] - 1)

    noise, found = eigenvalues(reference, reference_rows), eigenvalues(bank, rows)
    if noise is None or found is None:
        return float("nan")
    return float((found > torch.quantile(noise[:, 0], level)).sum(1).double().median())


def diagnose(new, familiar, decoder, cfg, gap=None):
    """Verdict for a set of new samples against familiar samples that were not used for fitting the surface.

    tau, rho_q and rho_qc are the mean squared displacement: all of it, what the footpoint leaves, and what footpoint and
    context leave, each divided by the same quantity of familiar samples. left_q and left_qc are the shares of the excess
    (tau - 1) that remain. The context is new.context if the samples have one. With a gap it is the episode itself (see
    own_past), and samples too early to have a context are left out of the last step. Without either, the last step is skipped and modulation is not told apart from a new coordinate.
    """
    k = min(cfg["k"], len(np.unique(new.scene)) - 1, len(np.unique(familiar.scene)) - 1)
    size = lambda v: (v ** 2).sum(1)
    rows0, rows = neighbours(familiar, familiar, k), neighbours(new, new, k)
    noise, rest0 = per_scene(size(familiar.v), familiar.scene), per_scene(size(familiar.v - predicted(familiar, rows0)), familiar.scene)
    raw, rest = per_scene(size(new.v), new.scene), per_scene(size(new.v - predicted(new, rows)), new.scene)
    tau, rho = raw.mean() / noise.mean(), rest.mean() / rest0.mean()
    excess = max(tau - 1, 1e-12)
    out = {"tau": tau, "p_tau": larger(raw, noise, cfg["draws"]), "rho_q": rho, "p_rho_q": larger(rest, rest0, cfg["draws"]),
           "left_q": max(rho - 1, 0) / excess, "rho_qc": float("nan"), "left_qc": float("nan"), "scenes": len(raw),
           "familiar_scenes": len(noise), "neighbours": k}
    last = rows
    if new.context is not None and len(np.unique(new.context)) > 1:
        last = neighbours(new, new, k, same_context=True)
        rest_c = per_scene(size(new.v - predicted(new, last)), new.scene)
        out["rho_qc"] = rest_c.mean() / rest0.mean()
        out["left_qc"], out["p_rho_qc"] = max(out["rho_qc"] - 1, 0) / excess, larger(rest_c, rest0, cfg["draws"])
    elif gap is not None:
        left, left0 = new.v - predicted(new, rows), familiar.v - predicted(familiar, rows0)
        def after_context(v, scene):                    # only samples whose context rests on at least `gap` earlier ones
            late = position(scene) >= 2 * gap
            return per_scene(size(v - own_past(v, scene, gap))[torch.as_tensor(late, device=v.device)], np.asarray(scene)[late])
        rest_c, rest0_c = after_context(left, new.scene), after_context(left0, familiar.scene)
        out["rho_qc"] = rest_c.mean() / rest0_c.mean()
        out["left_qc"], out["p_rho_qc"] = max(out["rho_qc"] - 1, 0) / excess, larger(rest_c, rest0_c, cfg["draws"])
    if out["p_tau"] > cfg["alpha"] or tau < cfg["least_change"]:
        out["verdict"], out["left_q"], out["left_qc"] = "no change", float("nan"), float("nan")     # shares of nothing
    elif out["left_q"] <= cfg["explained"]:
        out["verdict"] = "bend"
    elif out["left_qc"] <= cfg["explained"]:                    # False for nan
        out["verdict"] = "modulate"
    else:
        out["verdict"] = "expand"
    out["directions"] = new_directions(new, last, familiar, rows0, decoder) if out["verdict"] == "expand" else 0.0
    return out


def local_reach(decoder, z, cloud, chunk=256):
    """(n,) largest distance at which the footpoint D(z) is still the only closest point, judged by a cloud of points.

    min over p in the cloud of |p - q|^2 / (2 |normal part of p - q|), Federer's formula. Beyond it the footpoint, and
    with it everything in this module, is ambiguous.
    """
    out = []
    for part in z.split(chunk):
        basis = orthonormal(tangent(decoder, part))
        gap = cloud[None] - decoder(part[:, None])
        squared = (gap ** 2).sum(2)
        normal = (squared - ((gap @ basis) ** 2).sum(2)).clamp(min=0).sqrt()
        ratio = squared / (2 * normal).clamp(min=1e-30)
        out.append(torch.where(squared > 1e-12 * squared.max(), ratio, torch.full_like(ratio, float("inf"))).min(1).values)
    return torch.cat(out)
