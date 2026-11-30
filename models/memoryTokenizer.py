import torch
import torch.nn as nn

from models.sceneGraphEncoder import SceneGraphEncoder


class MemoryTokenizer(nn.Module):
    """Causal transformer over per-step scene-graph + robot embeddings.

    Emits one memory token every `stride` steps, plus one at each episode's last step.
    Right-padded batches are safe: causal attention keeps real steps from seeing padding,
    and `step_mask` places each episode's final token at its own last real step.
    """

    def __init__(self, node_dim, edge_dim, state_dim, action_dim,
                 contact_dim, reward_dim=1, d_model=128, max_steps=512,
                 stride=8, nhead=4, num_layers=4, dropout=0.1):
        super().__init__()
        if max_steps < 1 or stride < 1:
            raise ValueError('max_steps and stride must be positive')
        self.max_steps = max_steps
        self.stride = stride
        self.graph_encoder = SceneGraphEncoder(node_dim, edge_dim, d_model)
        input_dim = d_model + state_dim + action_dim + contact_dim + reward_dim
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Embedding(max_steps, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, activation='gelu', batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            layer, num_layers=num_layers, norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

    def forward(self, nodes, edges, robot_state, prev_action, contacts,
                reward, node_mask=None, edge_mask=None, timestamps=None,
                step_mask=None):
        B, T = robot_state.shape[:2]
        if not 1 <= T <= self.max_steps:
            raise ValueError(f'Episode length {T} outside [1, {self.max_steps}]')

        graph = self.graph_encoder(nodes, edges, node_mask, edge_mask)
        x = self.input_proj(torch.cat(
            [graph, robot_state, prev_action, contacts, reward], dim=-1
        ))  # (B, T, d_model)

        steps = torch.arange(T, device=x.device)
        x = x + self.pos_emb(steps).unsqueeze(0)

        causal_mask = torch.ones(T, T, device=x.device,
                                 dtype=torch.bool).triu(diagonal=1)
        full_memory = self.transformer(x, mask=causal_mask)  # (B, T, d_model)

        # Token k sits at step (k+1)*stride - 1; the last one moves to the episode's final step.
        lengths = (step_mask.sum(1) if step_mask is not None
                   else torch.full((B,), T, device=x.device, dtype=torch.long))
        K = (T + self.stride - 1) // self.stride
        k = torch.arange(K, device=x.device)
        index = torch.minimum(((k + 1) * self.stride - 1).unsqueeze(0),
                              (lengths - 1).unsqueeze(1))                         # (B, K)
        memory_mask = k.unsqueeze(0) < ((lengths + self.stride - 1) // self.stride).unsqueeze(1)

        if timestamps is None:
            timestamps = steps.unsqueeze(0).expand(B, -1)

        return {
            'memory': full_memory.gather(
                1, index.unsqueeze(-1).expand(-1, -1, full_memory.shape[-1])),  # (B, K, d_model)
            'timestamps': timestamps.gather(1, index),                          # (B, K)
            'memory_index': index,                                              # (B, K) step of each token
            'memory_mask': memory_mask,                                         # (B, K) valid tokens
            'full_memory': full_memory,
        }
