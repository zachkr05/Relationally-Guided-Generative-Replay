"""Runs every detector of one representation space on the same queries, bank and neighbours."""
from __future__ import annotations

from collections import namedtuple

import torch

from novelty.baselines import GlobalStatistics
from novelty.geometric_detector import LocalTangent
from novelty.nearest_neighbor import cosine, mean_knn, nearest

# setting: tangent rank (int) or its explained variance (float), PCA explained variance, or covariance shrinkage
Config = namedtuple("Config", ["method", "k", "setting"])

TANGENT = ("tangent_normal", "tangent_parallel", "tangent_ratio")
LABELS = {"nn": "Nearest neighbour", "knn": "Mean k-NN", "cosine": "Cosine nearest neighbour",
          "pca": "Global PCA error", "mahalanobis": "Mahalanobis", "symbolic": "Symbolic scene graph",
          "tangent_normal": "Tangent space: normal part (proposed)", "tangent_parallel": "Tangent space: tangential part",
          "tangent_ratio": "Tangent space: normal share", "centroid": "Distance to neighbours' centre",
          "elapsed": "Elapsed time only"}


def candidates(cfg):
    """Every configuration tried on the validation scenes."""
    out = [Config("nn", 1, None), Config("cosine", 1, None)]
    out += [Config("knn", k, None) for k in cfg["k"]]
    out += [Config("pca", None, v) for v in cfg["pca_variance"]]
    out += [Config("mahalanobis", None, s) for s in cfg["mahalanobis_shrinkage"]]
    out += [Config("centroid", k, None) for k in cfg["k"]]
    ranks = [(k, r) for k in cfg["k"] for r in [*cfg["ranks"], *cfg["explained_variance"]] if isinstance(r, float) or r < k]
    return out + [Config(m, k, r) for m in TANGENT for k, r in ranks]


class SpaceDetectors:
    def __init__(self, bank):
        self.bank, self.globals = bank, GlobalStatistics(bank.x)

    def scores(self, queries, configs, chunk=512):
        """({config: (n,) score per query}, {config: share of queries whose neighbourhood has a lower rank})"""
        out, short = {c: [] for c in configs}, {c: 0 for c in configs}
        most = max([c.k or 1 for c in configs])
        for q in queries.split(chunk):
            q = q.to(self.bank.x.device)
            distances, index = self.bank.search(q, most)
            patches = {}
            for c in configs:
                if c.method == "nn":
                    s = nearest(distances)
                elif c.method == "knn":
                    s = mean_knn(distances, c.k)
                elif c.method == "cosine":
                    s = cosine(self.bank, q)
                elif c.method == "pca":
                    s = self.globals.pca_error(q, c.setting)
                elif c.method == "mahalanobis":
                    s = self.globals.mahalanobis(q, c.setting)
                else:
                    if c.k not in patches:
                        patches[c.k] = LocalTangent(q, self.bank.x[index[:, :c.k]])
                    patch = patches[c.k]
                    if c.method == "centroid":
                        s = patch.total.sqrt()
                    else:
                        s = dict(zip(("tangent_normal", "tangent_parallel", "tangent_ratio"), patch.scores(c.setting)))[c.method]
                        if not isinstance(c.setting, float):
                            short[c] += int((patch.rank < c.setting).sum())
                out[c].append(s.double())
        return {c: torch.cat(v).cpu().numpy() for c, v in out.items()}, {c: n / len(queries) for c, n in short.items()}

    def decompose(self, queries, config):
        """(tangential vectors, normal vectors, indices of the k neighbours) for a tangent configuration."""
        queries = queries.to(self.bank.x.device)
        index = self.bank.search(queries, config.k)[1]
        along, across = LocalTangent(queries, self.bank.x[index]).components(config.setting)
        return along.float().cpu(), across.float().cpu(), index.cpu()
