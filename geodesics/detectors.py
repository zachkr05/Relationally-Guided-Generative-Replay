"""All six distance scores on the same queries, the same familiar states and the same preprocessing (none)."""
from __future__ import annotations

from collections import namedtuple

import numpy as np
import torch

from geodesics.manifold import fit_manifold
from geodesics.metric import PullbackMetric
from geodesics.solver import frozen_metric_distance, nearest_fit, ok, point_to_manifold
from novelty.episodes import CONTACTS_PER_NODE, GOAL, GRASPED, NODE_POS, TARGET
from novelty.extraction import Vectors
from novelty.geometric_detector import LocalTangent
from novelty.nearest_neighbor import mean_knn, nearest
from novelty.reference_bank import ReferenceBank

NEIGHBOURS = 64         # searched once per query; starting codes come from different episodes among them
Setting = namedtuple("Setting", ["d", "k", "pca_k", "rank"])
LABELS = {"nn": "Euclidean 1-NN", "knn": "Mean k-NN", "pca": "Local PCA, normal distance",
          "fit": "Euclidean fit on M (lam = 0)", "frozen": "Metric frozen at the fit", "geodesic": "Optimized geodesic",
          "rule": "Rule: color, side, grasp count", "elapsed": "Elapsed time only"}


def label(method):
    name, _, lam = method.partition("@")
    return LABELS[name] + (f", lam {'= ' + lam if lam != 'balanced' else 'balanced'}" if lam else "")


# The states a detector looks at
def hidden_states(extract, episodes, layer, per_batch=None, shift=0):
    """{"full_rate": ..., "stored_steps": ..., "stored_tokens": ...} as Vectors, in the order of the episodes."""
    found = extract(episodes, spaces=(f"layer{layer}", "memory"), per_batch=per_batch, shift=shift)
    full, tokens = found[f"layer{layer}"], found["memory"]
    rows = episodes.starts[tokens.episode] + tokens.step
    return {"full_rate": full, "stored_tokens": tokens,
            "stored_steps": Vectors(full.x[torch.as_tensor(rows)], tokens.episode, tokens.step)}


def first_rows(vectors):
    return np.flatnonzero(np.r_[True, vectors.episode[1:] != vectors.episode[:-1]])


def subset(vectors, rows):
    return Vectors(vectors.x[torch.as_tensor(rows)], vectors.episode[rows], vectors.step[rows])


def query_batches(kind, states, rows, blocks, heads, size):
    """Yields (positions within rows, y, F_c) for the given rows of states[kind], whole episodes at a time.

    The prefix always consists of the episode's own full-rate states, as in the transformer itself.
    """
    v, full = states[kind], states["full_rate"]
    episode, step = v.episode[rows], v.step[rows]
    first = np.searchsorted(full.episode, np.arange(full.episode[-1] + 2))
    present, counts = np.unique(episode, return_counts=True)
    group = np.cumsum(counts) // max(size, 1)
    if blocks.device.type == "cpu" and len(rows) >= 64 * len(present):
        group = np.arange(len(present))                 # long episodes one by one: they share one set of keys and values
    for g in np.unique(group):
        mine = present[group == g]
        at = np.flatnonzero(np.isin(episode, mine))
        for part in np.array_split(at, max(1, int(np.ceil(len(at) / size)))):
            y = v.x[torch.as_tensor(rows[part])].to(blocks.device, blocks.dtype)
            if kind == "stored_tokens":
                yield part, y, heads
                continue
            used, local = np.unique(episode[part], return_inverse=True)
            # states after the last query of an episode are cut off: they cannot matter, and need not be computed
            cut = [int(step[part][local == i].max()) + 1 for i in range(len(used))]
            prefixes = blocks.prefixes([full.x[first[e]:first[e] + n] for e, n in zip(used, cut)])
            yield part, y, prefixes.context(local.reshape(-1), step[part])


# Familiar states and everything fitted to them
class Reference:
    """One collection of familiar training states (all steps, or first steps only): the bank and the manifolds."""

    def __init__(self, vectors, episodes, val, cfg, seed, device):
        """vectors: states of the familiar training episodes; val: states (n, dim) of the validation episodes."""
        self.bank = ReferenceBank.from_vectors(vectors, episodes, device)
        self.episode = torch.as_tensor(vectors.episode, device=device)
        self.train, self.val, self.cfg, self.seed, self.device = vectors.x, val, cfg, seed, device
        self.manifolds = {}

    def manifold(self, d):
        if d not in self.manifolds:
            self.manifolds[d] = fit_manifold(self.train, self.val, d, self.cfg["manifold"], self.seed, self.device)
        return self.manifolds[d]

    def starting_codes(self, manifold, y, index, n):
        """(m, n, d): A(y) and the codes of the nearest training states of n - 1 different episodes."""
        codes = [manifold.encode(y)[:, None]]
        if n > 1:
            ids = self.episode[index]
            repeated = (ids[:, :, None] == ids[:, None, :]).tril(-1).any(2)
            order = (torch.arange(index.shape[1], device=y.device) + index.shape[1] * repeated).argsort(1)[:, :n - 1]
            codes.append(manifold.codes[index.gather(1, order)])
        return torch.cat(codes, 1)

    def neighbours(self, y, k):
        return self.bank.search(y.float(), min(max(k, NEIGHBOURS), len(self.bank)))

    def scores(self, y, downstream, setting, lambdas, solver, details=True):
        """({method: (m,) scores}, [one dict of per-query diagnostics for each lam]). lambdas: {name: value}."""
        distances, index = self.neighbours(y, max(setting.k, setting.pca_k))
        out = {"nn": nearest(distances), "knn": mean_knn(distances, setting.k),
               "pca": LocalTangent(y.float(), self.bank.x[index[:, :setting.pca_k]]).scores(setting.rank)[0]}
        m = self.manifold(setting.d)
        fit = nearest_fit(m.decoder, y, self.starting_codes(m, y, index, solver["starts"]), m.zero,
                          solver["max_iter"], solver["gtol"])
        out["fit"], notes = fit.distance, []
        for name, lam in lambdas.items():
            metric = PullbackMetric(downstream, lam)
            out[f"frozen@{name}"] = frozen_metric_distance(m.decoder, metric, y, fit.z)
            g = point_to_manifold(m.decoder, metric, y, fit.z, m.zero, solver["knots"], solver["max_iter"], solver["gtol"])
            out[f"geodesic@{name}"] = g.length
            if details:
                notes.append({"lam": name, "status": g.status, "fit_status": fit.status, "iterations": g.iterations,
                              "euclidean": fit.distance, "length": g.length, "straight": g.straight, "speed": g.speed,
                              "tangency": g.tangency, "unevenness": g.unevenness, "code_gap": m.code_gap(g.z),
                              "moved": (g.q - fit.q).norm(dim=1),
                              "downstream_share": 1 - g.log.pow(2).sum(1) / g.speed.pow(2).clamp(min=m.zero ** 2),
                              "ambiguous": ambiguous(m, fit)})
        arrays = lambda found: {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in found.items()}
        return {k: v.double().cpu().numpy() for k, v in out.items()}, [arrays(n) for n in notes]


def ambiguous(manifold, fit):
    """Another start ended at a clearly different point of M that is within 1% as close."""
    tie = (fit.all_distance - fit.distance[:, None]).abs() <= 0.01 * fit.distance[:, None]
    apart = (manifold.decoder(fit.all_z) - fit.q[:, None]).norm(dim=2) > 0.1 * fit.distance[:, None]
    return (tie & apart).any(1) & ok(fit.status)


# The symbolic comparison
def color_side_grasps(episodes):
    """(steps, 3) integers: target color, side of the target relative to the goal at the start, grasps so far.

    A grasp counts when the target is held after at least three steps without being held, so that a contact that
    flickers is one grasp. Every value at step t uses steps up to t only.
    """
    nodes = episodes.arrays["nodes"]
    held = episodes.arrays["contacts"].reshape(len(nodes), -1, CONTACTS_PER_NODE)[:, TARGET, GRASPED] > 0
    out = np.zeros((len(nodes), 3), dtype=int)
    y = range(*NODE_POS.indices(nodes.shape[2]))[1]
    for s, e in zip(episodes.starts[:-1], episodes.starts[1:]):
        out[s:e, 0] = nodes[s, TARGET, 5:12].argmax()
        out[s:e, 1] = np.sign(nodes[s, TARGET, y] - nodes[s, GOAL, y])
        free, count = 3, 0
        for t in range(s, e):
            count += bool(held[t]) and free >= 3
            free = 0 if held[t] else free + 1
            out[t, 2] = count
    return out


class Rule:
    """How many of the three values would have to change to match a step of the familiar training episodes."""

    def __init__(self, familiar):
        self.known = np.unique(color_side_grasps(familiar), axis=0)

    def __call__(self, episodes):
        return (color_side_grasps(episodes)[:, None] != self.known[None]).sum(2).min(1).astype(float)
