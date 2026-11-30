import torch
import torch.nn as nn


class MemoryDecoder(nn.Module):
    """Rebuild a whole episode from its memory tokens.

    This is the half of the tokenizer that generative replay needs: sampled memory tokens
    are decoded back into per-step robot state, actions, contacts, node poses and
    scene-graph relations. One query per step self-attends and cross-attends to the
    memory tokens, each tagged with the step it summarizes.
    """

    def __init__(self, num_nodes, node_cont_dim, num_relations, contact_types,
                 state_dim=5, action_dim=4, d_model=128, nhead=4, num_layers=2,
                 max_steps=512, rel_rank=16, dropout=0.1):
        super().__init__()
        self.node_cont_dim = node_cont_dim
        self.num_relations, self.rel_rank = num_relations, rel_rank
        self.step_emb = nn.Embedding(max_steps, d_model)
        self.memory_step_emb = nn.Embedding(max_steps, d_model)
        # Each step's query starts from the token that summarizes its chunk, plus how many
        # steps before that token it lies; attention then refines from neighbouring tokens.
        self.chunk_proj = nn.Linear(d_model, d_model)
        self.offset_emb = nn.Embedding(max_steps, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers,
                                             norm=nn.LayerNorm(d_model))
        self.state_head = nn.Linear(d_model, state_dim)
        self.action_head = nn.Linear(d_model, action_dim)
        # One projection per node slot (node order is fixed by the generator), so each
        # object's pose is read out of the step embedding by its own weights.
        self.num_nodes = num_nodes
        self.node_proj = nn.Linear(d_model, num_nodes * d_model)
        self.node_head = nn.Linear(d_model, node_cont_dim + contact_types)
        self.rel_receiver = nn.Linear(d_model, num_relations * rel_rank)
        self.rel_sender = nn.Linear(d_model, num_relations * rel_rank)
        self.rel_bias = nn.Parameter(torch.zeros(num_relations))

    def forward(self, memory, memory_index, memory_mask, T, step_mask=None):
        """memory (B, K, d), memory_index (B, K) step of each token, memory_mask (B, K)."""
        B = memory.shape[0]
        steps = torch.arange(T, device=memory.device)
        # First token at or after step t covers it (tokens close their chunk).
        own = torch.searchsorted(memory_index.contiguous(),
                                 steps.unsqueeze(0).expand(B, -1).contiguous())
        own = torch.minimum(own, (memory_mask.sum(1) - 1).unsqueeze(1))        # (B, T)
        own_index = memory_index.gather(1, own)
        offset = (own_index - steps).clamp(0, self.offset_emb.num_embeddings - 1)
        own_token = memory.gather(1, own.unsqueeze(-1).expand(-1, -1, memory.shape[-1]))
        queries = (self.step_emb(steps).unsqueeze(0) + self.offset_emb(offset)
                   + self.chunk_proj(own_token))                               # (B, T, d)
        h = self.decoder(
            queries, memory + self.memory_step_emb(memory_index),
            tgt_key_padding_mask=None if step_mask is None else ~step_mask,
            memory_key_padding_mask=~memory_mask,
        )                                                                      # (B, T, d)
        u = nn.functional.gelu(self.node_proj(h)).unflatten(-1, (self.num_nodes, -1))  # (B, T, N, d)
        node_out = self.node_head(u)
        R, r = self.num_relations, self.rel_rank
        recv = self.rel_receiver(u).unflatten(-1, (R, r))                     # (B, T, N, R, r)
        send = self.rel_sender(u).unflatten(-1, (R, r))
        # edges[t, i, j] describes the message j -> i, so i is the receiver.
        relations = torch.einsum('btirk,btjrk->btijr', recv, send) + self.rel_bias  # (B, T, N, N, R)
        return {
            'state': self.state_head(h),                                       # (B, T, 5)
            'action': self.action_head(h),                                     # (B, T, 4) action taken at t
            'node_cont': node_out[..., :self.node_cont_dim],                   # (B, T, N, 12)
            'contact_logits': node_out[..., self.node_cont_dim:],              # (B, T, N, 6)
            'relation_logits': relations,
        }
