"""The bank of familiar representations that every detector is fitted on."""
from __future__ import annotations

import numpy as np
import torch


class ReferenceBank:
    """H_l: one space's representations of the familiar training episodes, and where each vector came from."""

    def __init__(self, vectors, episode_ids, scene_ids, timestamps, device="cpu"):
        self.x = vectors.float().contiguous().to(device)
        self.episode_ids = np.asarray(episode_ids)      # (n,)
        self.scene_ids = np.asarray(scene_ids)          # (n,)
        self.timestamps = np.asarray(timestamps)        # (n,)
        if not len(self.x) == len(self.episode_ids) == len(self.scene_ids) == len(self.timestamps):
            raise ValueError("every bank vector needs an episode id, a scene id and a timestamp")
        self._squared = (self.x ** 2).sum(1)
        self._unit = None

    @classmethod
    def from_vectors(cls, vectors, episodes, device="cpu"):
        """vectors: output of Extractor for the EpisodeSet episodes, which must be familiar training episodes."""
        wrong = {m["condition"] for m in episodes.meta} - {"familiar"}
        if wrong:
            raise ValueError(f"only familiar episodes belong in the bank, got {sorted(wrong)}")
        scenes = np.array(episodes.scene_ids)
        return cls(vectors.x, vectors.episode, scenes[vectors.episode], vectors.step, device)

    def check_separate(self, scene_ids):
        shared = set(np.unique(self.scene_ids)) & set(scene_ids)
        if shared:
            raise ValueError(f"{len(shared)} scenes are in the reference bank too, e.g. {sorted(shared)[:3]}")

    def __len__(self):
        return len(self.x)

    @property
    def megabytes(self):
        return self.x.numel() * self.x.element_size() / 2 ** 20

    def search(self, queries, k, metric="euclidean", chunk=512):
        """The k nearest bank vectors of each query: (distances, indices), both (n, k), nearest first.

        Works in chunks, so memory stays bounded for a large bank. Distances come from the selected vectors
        themselves, because the fast ||a||^2 + ||b||^2 - 2ab form loses precision for close neighbours.
        """
        if k > len(self):
            raise ValueError(f"k={k} but the bank holds {len(self)} vectors")
        if metric == "cosine" and self._unit is None:
            self._unit = torch.nn.functional.normalize(self.x, dim=1)
        distances, indices = [], []
        for q in queries.float().to(self.x.device).split(chunk):
            if metric == "cosine":
                similarity = torch.nn.functional.normalize(q, dim=1) @ self._unit.T
                value, index = similarity.max(1, keepdim=True) if k == 1 else similarity.topk(k, dim=1)
                distances.append((1 - value).clamp(min=0))
            elif metric == "euclidean":
                approx = torch.addmm(self._squared[None], q, self.x.T, alpha=-2)    # ||q||^2 is the same for all
                index = approx.topk(k, dim=1, largest=False).indices
                exact = (self.x[index] - q[:, None]).norm(dim=2)
                value, order = exact.sort(dim=1)
                index = index.gather(1, order)
                distances.append(value)
            else:
                raise ValueError(f"unknown metric {metric}")
            indices.append(index)
        return torch.cat(distances), torch.cat(indices)
