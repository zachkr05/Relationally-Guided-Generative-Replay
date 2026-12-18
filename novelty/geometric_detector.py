from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch

EPS = 1e-12
_pool = None


def _eigh(matrices):
    global _pool
    if len(matrices) < 8:
        variance, u = torch.linalg.eigh(matrices.cpu())
    else:
        if _pool is None:
            threads = torch.get_num_threads()
            _pool = threads, ThreadPoolExecutor(threads, initializer=torch.set_num_threads, initargs=(1,))
        parts = list(_pool[1].map(torch.linalg.eigh, matrices.cpu().chunk(_pool[0])))
        variance, u = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    return variance.to(matrices.device), u.to(matrices.device)


class LocalTangent:

    def __init__(self, queries, neighbours):
        q, x = queries.double(), neighbours.double()
        self.k = x.shape[1]
        self.mu = x.mean(1)
        self.x = x - self.mu[:, None]
        self.delta = q - self.mu
        variance, u = _eigh(self.x @ self.x.transpose(1, 2))                    # ascending
        self.variance, self.u = variance.flip(1).clamp(min=0), u.flip(2)        # squared singular values, descending

        noise = self.variance[:, :1] * (max(x.shape[1:]) * torch.finfo(torch.float32).eps) ** 2 + EPS
        self.valid = self.variance > noise
        self.rank = self.valid.sum(1)
        projected = (self.u.transpose(1, 2) @ (self.x @ self.delta[:, :, None]))[:, :, 0]
        self.coords = torch.where(self.valid, projected / self.variance.clamp(min=EPS).sqrt(), torch.zeros_like(projected))
        self.total = (self.delta ** 2).sum(1)

    def ranks(self, rank):
        if isinstance(rank, float):
            share = self.variance.cumsum(1) / self.variance.sum(1, keepdim=True).clamp(min=EPS)
            r = (share < rank - 1e-9).sum(1) + 1
        else:
            if not 0 < rank < self.k:
                raise ValueError(f"the rank must be between 1 and k - 1 = {self.k - 1}, got {rank}")
            r = torch.full_like(self.rank, rank)
        return torch.minimum(r, self.rank)

    def scores(self, rank):
        r = self.ranks(rank)
        energy = torch.cat([torch.zeros_like(self.coords[:, :1]), (self.coords ** 2).cumsum(1)], 1)
        along = torch.minimum(energy.gather(1, r[:, None])[:, 0], self.total)
        across = self.total - along
        return across.sqrt(), along.sqrt(), across / (self.total + EPS)

    def basis(self, rank):
        r = self.ranks(rank)
        v = self.x.transpose(1, 2) @ self.u / self.variance.clamp(min=EPS).sqrt()[:, None]
        keep = torch.arange(self.k, device=r.device) < r[:, None]
        return v * keep[:, None], r

    def components(self, rank):
        q, _ = self.basis(rank)
        along = (q @ (q.transpose(1, 2) @ self.delta[:, :, None]))[:, :, 0]
        return along, self.delta - along
