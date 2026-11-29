


import torch
import torch.nn as nn
from torch_geometric.nn import TransformerConv, global_mean_pool


class SceneGraphEncoder(nn.Module):

    def __init__(self, node_dim, edge_dim, d_model=128):
        super().__init__()

        self.conv = TransformerConv(
            node_dim,
            d_model,
            heads=4,
            concat=False,
            edge_dim=edge_dim,
        )

        self.norm = nn.LayerNorm(d_model)

    def forward(self, nodes, edges,
                node_mask=None, edge_mask=None):

        B, T, N, F = nodes.shape
        device = nodes.device

        if node_mask is None:
            node_mask = torch.ones(
                B, T, N, dtype=torch.bool, device=device
            )

        # Determine valid edges
        valid = (
            node_mask.unsqueeze(-1)
            & node_mask.unsqueeze(-2)
        )

        valid = valid & ~torch.eye(
            N, dtype=torch.bool, device=device
        )

        if edge_mask is not None:
            valid = valid & edge_mask

        # Convert dense graph to sparse graph
        g, i, j = valid.reshape(B * T, N, N).nonzero(
            as_tuple=True
        )

        edge_index = torch.stack([
            g * N + j,
            g * N + i,
        ])

        edge_attr = edges.reshape(
            B * T, N, N, -1
        )[g, i, j]

        # Graph transformer
        h = self.conv(
            nodes.reshape(B * T * N, F),
            edge_index,
            edge_attr,
        )

        h = self.norm(h)

        # Assign each node to its corresponding graph
        batch = torch.arange(
            B * T, device=device
        ).repeat_interleave(N)

        # Pool only existing nodes
        mask = node_mask.reshape(-1)

        graph_embedding = global_mean_pool(
            h[mask],
            batch[mask],
            size=B * T,
        )

        return graph_embedding.reshape(B, T, -1)

