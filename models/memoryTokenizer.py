import torch
import torch.nn



class MemoryTokenizer(nn.Module):
    def __init__(self, node_dim, edge_dim, state_dim, action_dim,
                 contact_dim, reward_dim=1, d_model=128, max_steps=128,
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
                reward, node_mask=None, edge_mask=None, timestamps=None):
        B, T = robot_state.shape[:2]
        if not 1 <= T <= self.max_steps:
            raise ValueError('Invalid episode length')

        graph = self.graph_encoder(nodes, edges, node_mask, edge_mask)
        x = self.input_proj(torch.cat(
            [graph, robot_state, prev_action, contacts, reward], dim=-1
        ))  # (B, T, d_model)

        steps = torch.arange(T, device=x.device)
        x = x + self.pos_emb(steps).unsqueeze(0)

        causal_mask = torch.ones(T, T, device=x.device,
                                 dtype=torch.bool).triu(diagonal=1)
        full_memory = self.transformer(x, mask=causal_mask)

        idx = steps[self.stride - 1::self.stride]
        if T % self.stride:
            idx = torch.cat([idx, steps[-1:]])

        if timestamps is None:
            timestamps = steps.unsqueeze(0).expand(B, -1)

        return {
            'memory': full_memory.index_select(1, idx),
            'timestamps': timestamps.index_select(1, idx),
            'full_memory': full_memory,
        }

