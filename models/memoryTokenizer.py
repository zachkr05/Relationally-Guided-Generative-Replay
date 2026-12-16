import torch
import torch.nn as nn

from .sceneGraphEncoder import SceneGraphEncoder

class MemoryTokenizer(nn.Module):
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
                step_mask=None, first_step=None):
        
        """
        step_mask:  (B, T) bool, True for real steps, when shorter episodes
                    are padded at the end.
        first_step: (B,) position of each episode's first step, default 0.
                    Training draws it at random so that all max_steps
                    position embeddings get trained, not only the first ones.
        """

        B, T = robot_state.shape[:2]

        if not 1 <= T <= self.max_steps:
            raise ValueError(f'Episode of {T} steps; the tokenizer takes 1 to {self.max_steps}')

        steps = torch.arange(T, device=robot_state.device)

        if step_mask is None:
            step_mask = torch.ones(B, T, dtype=torch.bool, device=steps.device)
        lengths = step_mask.sum(dim=1)

        if (lengths < 1).any() or not torch.equal(step_mask, steps < lengths[:, None]):
            raise ValueError('step_mask must have the real steps first and the padding last')

        positions = steps.expand(B, T)
        if first_step is not None:
            if (first_step < 0).any() or (first_step + lengths > self.max_steps).any():
                raise ValueError('first_step puts part of an episode outside max_steps')
            
            # the clamp only concerns padding
            positions = (positions + first_step[:, None]).clamp(max=self.max_steps - 1)

        graph = self.graph_encoder(nodes, edges, node_mask, edge_mask)
        x = self.input_proj(torch.cat(
            [graph, robot_state, prev_action, contacts, reward], dim=-1
        ))  # (B, T, d_model)
        x = x + self.pos_emb(positions)

        # Padding comes after the real steps, so this also hides it from them
        causal_mask = torch.ones(T, T, device=x.device,
                                 dtype=torch.bool).triu(diagonal=1)
        full_memory = self.transformer(x, mask=causal_mask)
        full_memory = full_memory.masked_fill(~step_mask[..., None], 0)

        # Every stride-th step of each episode, plus its last step
        ends = torch.arange(self.stride, T + self.stride, self.stride, device=x.device)
        idx = torch.minimum(ends, lengths[:, None]) - 1  # (B, M)
        memory_mask = ends - self.stride < lengths[:, None]
        memory = full_memory.gather(1, idx[..., None].expand(-1, -1, full_memory.shape[-1]))

        if timestamps is None:
            timestamps = steps.expand(B, T)

        return {
            'memory': memory.masked_fill(~memory_mask[..., None], 0),
            'timestamps': timestamps.gather(1, idx),
            'full_memory': full_memory,
            'memory_mask': memory_mask,  # (B, M), False where a shorter episode has no token
        }
