"""Conditional diffusion over memory-token sequences: p(M | I0, G0).

M is the sequence of memory tokens MemoryTokenizer produces for one episode (one token per
`stride` steps). The condition is the episode's initial scene graph G0, encoded as one token
per node by a small graph transformer so attention can use objects and their relations, plus
optionally the initial image I0 (a small CNN, 8x8 patch tokens). Classifier-free guidance:
the condition is dropped with probability p_uncond during training, and sampling mixes the
conditional and unconditional predictions. The network predicts v = sqrt(ab)*eps -
sqrt(1-ab)*x0 (v-prediction): with plain noise prediction the implied clean tokens blow up at
high noise levels and DDIM samples drift off the data. A separate head predicts how many
memory tokens the episode has, since episode lengths vary.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv


def cosine_alpha_bar(T, s=0.008):
    """Cumulative signal fraction alpha_bar[t], t = 0..T-1, for the cosine schedule."""
    x = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((x + s) / (1 + s) * math.pi / 2) ** 2
    betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([args.sin(), args.cos()], dim=-1)                    # (B, dim)


class GraphConditioner(nn.Module):
    """Initial scene graph -> one token per node; relations enter through the edge features."""

    def __init__(self, node_dim, edge_dim, d_model, max_nodes, layers=2, heads=4):
        super().__init__()
        self.inp = nn.Linear(node_dim, d_model)
        self.slot = nn.Embedding(max_nodes, d_model)     # node order is fixed by the generator
        self.convs = nn.ModuleList([TransformerConv(d_model, d_model, heads=heads, concat=False,
                                                    edge_dim=edge_dim) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(layers)])

    def forward(self, nodes, edges, node_mask, edge_mask):
        B, N, _ = nodes.shape
        eye = torch.eye(N, dtype=torch.bool, device=nodes.device)
        valid = node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2) & edge_mask & ~eye
        g, i, j = valid.nonzero(as_tuple=True)
        edge_index = torch.stack([g * N + j, g * N + i])                   # message j -> i
        edge_attr = edges[g, i, j]
        h = (self.inp(nodes) + self.slot.weight[:N]).reshape(B * N, -1)
        for conv, norm in zip(self.convs, self.norms):
            h = h + conv(norm(h), edge_index, edge_attr)
        return h.reshape(B, N, -1)                                         # (B, N, d)


class ImageConditioner(nn.Module):
    """Initial RGB image (B, H, W, 3) uint8 -> (H/16 * W/16) patch tokens."""

    def __init__(self, d_model, image_size):
        super().__init__()
        chans = [3, 32, 64, 128, d_model]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 4, stride=2, padding=1), nn.GroupNorm(8, b), nn.GELU()]
        self.net = nn.Sequential(*layers)
        self.pos = nn.Parameter(torch.zeros(1, (image_size // 16) ** 2, d_model))

    def forward(self, image):
        x = image.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        return self.net(x).flatten(2).transpose(1, 2) + self.pos           # (B, P, d)


class MemoryDiffusion(nn.Module):
    def __init__(self, token_dim, node_dim, edge_dim, max_nodes, k_max, l_max, stride, d_model=256,
                 layers=6, heads=8, dropout=0.1, image_size=None, timesteps=1000):
        super().__init__()
        self.token_dim, self.k_max, self.l_max, self.T = token_dim, k_max, l_max, timesteps
        self.stride = stride
        self.register_buffer("alpha_bar", cosine_alpha_bar(timesteps))
        self.graph = GraphConditioner(node_dim, edge_dim, d_model, max_nodes)
        self.image = ImageConditioner(d_model, image_size) if image_size else None
        self.null = nn.Parameter(torch.zeros(1, 1, d_model))   # always visible; the only condition when dropped
        self.inp = nn.Linear(token_dim, d_model)
        self.pos = nn.Embedding(k_max, d_model)
        self.time = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        layer = nn.TransformerDecoderLayer(d_model, heads, 4 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, token_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.length_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
                                         nn.GELU(), nn.Linear(d_model, k_max))   # token count 1..k_max

    def condition(self, nodes, edges, node_mask, edge_mask, image=None):
        """Condition tokens (B, C, d) and mask (B, C) from G0 (and I0 if the model uses images)."""
        tokens, masks = [self.graph(nodes, edges, node_mask, edge_mask)], [node_mask]
        if self.image is not None:
            patches = self.image(image)
            tokens.append(patches)
            masks.append(torch.ones(patches.shape[:2], dtype=torch.bool, device=patches.device))
        return torch.cat(tokens, 1), torch.cat(masks, 1)

    def length_logits(self, cond, cond_mask):
        m = cond_mask.unsqueeze(-1).float()
        return self.length_head((cond * m).sum(1) / m.sum(1))       # logits for token counts 1..k_max

    def token_counts(self, lengths):
        return (lengths + self.stride - 1) // self.stride

    def denoise(self, x_t, t, mask, cond, cond_mask, drop):
        """Predict v for x_t (B, K, token_dim); drop (B,) bool hides the condition."""
        B, K, _ = x_t.shape
        temb = self.time(timestep_embedding(t, self.null.shape[-1]))        # (B, d)
        h = self.inp(x_t) + self.pos.weight[:K] + temb.unsqueeze(1)
        memory = torch.cat([temb.unsqueeze(1), self.null.expand(B, -1, -1), cond], 1)
        visible = torch.ones(B, 2, dtype=torch.bool, device=x_t.device)
        memory_mask = torch.cat([visible, cond_mask & ~drop.unsqueeze(1)], 1)
        h = self.blocks(h, memory, tgt_key_padding_mask=~mask, memory_key_padding_mask=~memory_mask)
        return self.out(h)

    def loss(self, x0, mask, cond, cond_mask, lengths, p_uncond=0.1):
        """v-prediction MSE on valid tokens (1.0 = predicting zero), and token-count cross-entropy."""
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        ab = self.alpha_bar[t].view(B, 1, 1)
        noise = torch.randn_like(x0)
        m = mask.unsqueeze(-1).float()
        x_t = (ab.sqrt() * x0 + (1 - ab).sqrt() * noise) * m
        drop = torch.rand(B, device=x0.device) < p_uncond
        v = self.denoise(x_t, t, mask, cond, cond_mask, drop)
        target = ab.sqrt() * noise - (1 - ab).sqrt() * x0
        diffusion = (((v - target) ** 2) * m).sum() / (m.sum() * x0.shape[-1])
        length = F.cross_entropy(self.length_logits(cond, cond_mask), self.token_counts(lengths) - 1,
                                 label_smoothing=0.1)
        return diffusion, length

    def sample_lengths(self, cond, cond_mask):
        """Episode lengths: token count from the length head, position inside the last chunk uniform."""
        probs = self.length_logits(cond, cond_mask).softmax(-1)
        n_tok = torch.multinomial(probs, 1).squeeze(1) + 1
        offset = torch.randint(1, self.stride + 1, n_tok.shape, device=n_tok.device)
        return ((n_tok - 1) * self.stride + offset).clamp(max=self.l_max)

    @torch.no_grad()
    def sample(self, cond, cond_mask, steps=50, guidance=1.5, lengths=None, clip=5.0):
        """DDIM sampling with classifier-free guidance. Returns normalized tokens, mask, lengths."""
        B, dev = cond.shape[0], cond.device
        if lengths is None:
            lengths = self.sample_lengths(cond, cond_mask)
        n_tok = self.token_counts(lengths)
        mask = torch.arange(int(n_tok.max()), device=dev).unsqueeze(0) < n_tok.unsqueeze(1)
        m = mask.unsqueeze(-1).float()
        x = torch.randn(B, mask.shape[1], self.token_dim, device=dev) * m
        ts = torch.linspace(self.T - 1, 0, steps, device=dev).round().long()
        keep = torch.zeros(B, dtype=torch.bool, device=dev)
        for i, t in enumerate(ts):
            tt = t.expand(B)
            v = self.denoise(x, tt, mask, cond, cond_mask, keep)
            if guidance != 1.0:
                v_u = self.denoise(x, tt, mask, cond, cond_mask, ~keep)
                v = v_u + guidance * (v - v_u)
            ab = self.alpha_bar[t]
            ab_prev = self.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=dev)
            x0 = (ab.sqrt() * x - (1 - ab).sqrt() * v).clamp(-clip, clip)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            x = (ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps) * m
        return x0 * m, mask, lengths

