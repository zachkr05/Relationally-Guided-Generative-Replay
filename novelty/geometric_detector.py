"""Local tangent-space novelty scores.

The k nearest familiar representations of a query span a small patch of the familiar data. Local PCA estimates
the main directions of that patch, and the query's displacement from the patch centre is split into a part along
those directions (tangential) and a part orthogonal to them (normal).

This is an empirical linear approximation from k samples. It is not the exact tangent space of a manifold, and
the distances are Euclidean, not geodesic.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch

EPS = 1e-12
_pool = None


def _eigh(matrices):
    """torch.linalg.eigh of a batch, spread over the CPU cores.

    torch works through a batch of small matrices one after the other, so a pool is several times faster. This
    step stays on the CPU when everything else runs on a GPU.
    """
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
    """Decomposition of queries h against their k nearest bank vectors.

    With X = [h_1 - mu; ...; h_k - mu] = U S V^T and delta = h - mu, the coordinates of delta in the basis V are
    V^T delta = S^-1 U^T X delta. So the (k, k) matrix X X^T = U S^2 U^T is all that has to be decomposed, and one
    decomposition gives the scores for every rank. No (d, d) projection matrix is formed.
    """

    def __init__(self, queries, neighbours):
        """queries (n, d), neighbours (n, k, d)"""
        q, x = queries.double(), neighbours.double()
        self.k = x.shape[1]
        self.mu = x.mean(1)
        self.x = x - self.mu[:, None]
        self.delta = q - self.mu
        variance, u = _eigh(self.x @ self.x.transpose(1, 2))                    # ascending
        self.variance, self.u = variance.flip(1).clamp(min=0), u.flip(2)        # squared singular values, descending
        # Numerical rank, by the usual rule for float32 data: singular values below largest * max(k, d) * eps are
        # rounding noise and not directions of the patch
        noise = self.variance[:, :1] * (max(x.shape[1:]) * torch.finfo(torch.float32).eps) ** 2 + EPS
        self.valid = self.variance > noise
        self.rank = self.valid.sum(1)
        projected = (self.u.transpose(1, 2) @ (self.x @ self.delta[:, :, None]))[:, :, 0]
        self.coords = torch.where(self.valid, projected / self.variance.clamp(min=EPS).sqrt(), torch.zeros_like(projected))
        self.total = (self.delta ** 2).sum(1)

    def ranks(self, rank):
        """Rank per query: a fixed integer, or the smallest one explaining a given fraction of the variance.

        Never more than the numerical rank of the neighbourhood.
        """
        if isinstance(rank, float):
            share = self.variance.cumsum(1) / self.variance.sum(1, keepdim=True).clamp(min=EPS)
            r = (share < rank - 1e-9).sum(1) + 1
        else:
            if not 0 < rank < self.k:
                raise ValueError(f"the rank must be between 1 and k - 1 = {self.k - 1}, got {rank}")
            r = torch.full_like(self.rank, rank)
        return torch.minimum(r, self.rank)

    def scores(self, rank):
        """(normal, tangential, ratio): ||delta_perp||, ||delta_parallel|| and ||delta_perp||^2 / ||delta||^2."""
        r = self.ranks(rank)
        energy = torch.cat([torch.zeros_like(self.coords[:, :1]), (self.coords ** 2).cumsum(1)], 1)
        along = torch.minimum(energy.gather(1, r[:, None])[:, 0], self.total)
        across = self.total - along
        return across.sqrt(), along.sqrt(), across / (self.total + EPS)

    def basis(self, rank):
        """(Q, r): orthonormal basis of the estimated tangent space, (n, d, k), with columns past r set to zero."""
        r = self.ranks(rank)
        v = self.x.transpose(1, 2) @ self.u / self.variance.clamp(min=EPS).sqrt()[:, None]
        keep = torch.arange(self.k, device=r.device) < r[:, None]
        return v * keep[:, None], r

    def components(self, rank):
        """(delta_parallel, delta_perp) as vectors, (n, d) each."""
        q, _ = self.basis(rank)
        along = (q @ (q.transpose(1, 2) @ self.delta[:, :, None]))[:, :, 0]
        return along, self.delta - along
