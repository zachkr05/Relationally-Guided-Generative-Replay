"""F_c: what the rest of the frozen computation makes of one candidate hidden state, with everything before it fixed.

For the state h_t after block `layer`, the context c is the same episode's states h_0 .. h_{t-1} after that block.
F_c(h) runs the remaining blocks and the final normalization on (h_0, ..., h_{t-1}, h) and returns the output at t.
Positions were added before the first block, so they are already part of these states and are not added again. Later
steps and padding never enter. Every point of a path is an alternative for the same step t: points do not see each other.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F


def layer_norm(norm, x):
    """nn.LayerNorm written out, with its own weights.

    The built-in one gives correct first derivatives, but the gradient of a forward-mode derivative through it is
    silently wrong (seen in PyTorch 2.4 and 2.9). The normal extension needs exactly that second derivative.
    """
    centered = x - x.mean(-1, keepdim=True)
    return centered / (centered.pow(2).mean(-1, keepdim=True) + norm.eps).sqrt() * norm.weight + norm.bias


class _Block:
    """A pre-norm nn.TransformerEncoderLayer with the attention and the normalization written out.

    The weights are the layer's own. PyTorch's fused attention has no forward-mode derivative, the plain softmax has.
    """

    def __init__(self, layer):
        a = layer.self_attn
        if not layer.norm_first or not a._qkv_same_embed_dim or a.bias_k is not None or a.add_zero_attn:
            raise ValueError("expected pre-norm blocks with standard self-attention, as in MemoryTokenizer")
        self.layer, self.attention = layer, a

    def heads(self, x):
        """Queries, keys and values of states (..., dim), each (..., heads, width)."""
        a = self.attention
        qkv = F.linear(layer_norm(self.layer.norm1, x), a.in_proj_weight, a.in_proj_bias)
        return qkv.unflatten(-1, (3, a.num_heads, a.head_dim)).unbind(-3)

    def finish(self, x, attended):
        """Adds the attention output (..., heads, width) and the feed-forward part to the states."""
        layer = self.layer
        x = x + self.attention.out_proj(attended.flatten(-2))
        return x + layer.linear2(layer.activation(layer.linear1(layer_norm(layer.norm2, x))))

    def episode(self, x):
        """Runs whole episodes (E, T, dim) through the block: (output, keys, values)."""
        q, k, v = (part.transpose(1, 2) for part in self.heads(x))
        later = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).triu(1)
        weight = (q @ k.transpose(2, 3) / math.sqrt(q.shape[-1])).masked_fill(later, -math.inf).softmax(-1)
        return self.finish(x, (weight @ v).transpose(1, 2)), k, v


class RemainingBlocks:
    """A frozen double-precision copy of the blocks after `layer` and of the final normalization."""

    def __init__(self, tokenizer, layer, dtype=torch.float64, device=None):
        if not 0 < layer < len(tokenizer.transformer.layers):
            raise ValueError("layer must leave at least one transformer block to run")
        transformer = copy.deepcopy(tokenizer.transformer).to(dtype=dtype, device=device).eval().requires_grad_(False)
        self.blocks, self.norm = [_Block(b) for b in transformer.layers[layer:]], transformer.norm
        self.dtype, self.device = dtype, next(transformer.parameters()).device

    @torch.no_grad()
    def prefixes(self, episodes):
        """Keys and values of every remaining block for a list of episodes, each (T_i, dim) states after `layer`."""
        x = torch.nn.utils.rnn.pad_sequence([e.to(self.device, self.dtype) for e in episodes], batch_first=True)
        caches = []
        for block in self.blocks:
            x, k, v = block.episode(x)                  # causal, so a prefix never depends on what comes after it
            caches.append((k, v))
        return Prefixes(self, caches, layer_norm(self.norm, x))


class Prefixes:
    def __init__(self, parent, caches, output):
        self.parent, self.caches = parent, caches
        self.output = output                            # (E, T, dim): the ordinary forward pass, for comparison

    def context(self, episode, step):
        """F_c for queries (episode, step); both (n,). Query i sees the steps before step[i] of its episode only."""
        episode, step = (torch.as_tensor(v, device=self.parent.device) for v in (episode, step))
        longest = max(int(step.max()), 1)
        seen = torch.arange(longest, device=step.device)[None] < step[:, None]
        episodes, local = torch.unique(episode, return_inverse=True)
        return Context(self.parent, [(k[episodes, :, :longest], v[episodes, :, :longest]) for k, v in self.caches], local, seen)


class Context:
    """caches: keys and values (episodes, heads, steps, width) of every remaining block, shared by the queries."""

    def __init__(self, parent, caches, episode, seen):
        self.parent, self.caches, self.episode, self.seen = parent, caches, episode, seen

    def select(self, rows):
        return Context(self.parent, self.caches, self.episode[rows], self.seen[rows])

    def _attend(self, q, own_k, own_v, k, v):
        """Attention of candidates (n, heads, points, width) to their prefix and to themselves."""
        n, heads, points, width = q.shape
        hidden = ~self.seen[:, None, None]
        if len(k) == 1:         # one episode: a single large product per head instead of n small ones
            wide = lambda x: x.transpose(0, 1).reshape(heads, n * points, -1)
            back = lambda x: x.reshape(heads, n, points, -1).transpose(0, 1)
            before, gather = back(wide(q) @ k[0].transpose(1, 2)), lambda w: back(wide(w) @ v[0])
        else:
            before, gather = q @ k[self.episode].transpose(2, 3), lambda w: w @ v[self.episode]
        scores = torch.cat([before.masked_fill(hidden, -math.inf), (q * own_k).sum(-1, keepdim=True)], dim=-1)
        weight = (scores / math.sqrt(width)).softmax(-1)
        return gather(weight[..., :-1]) + weight[..., -1:] * own_v

    def __call__(self, h):
        """Candidate states (n, points, dim) -> outputs at the same step (n, points, dim)."""
        for block, (k, v) in zip(self.parent.blocks, self.caches):
            q, own_k, own_v = (part.transpose(1, 2) for part in block.heads(h))             # (n, heads, points, width)
            h = block.finish(h, self._attend(q, own_k, own_v, k, v).transpose(1, 2))
        return layer_norm(self.parent.norm, h)


class PredictionHeads:
    """F for stored tokens: the frozen prediction heads, because no transformer block comes after a stored token.

    Regressions are in standardized units and flags are probabilities. Only outputs that were trained count: the
    slots of nodes that never occur in familiar episodes kept their random initial weights.
    """

    def __init__(self, decoders, node_mask, dtype=torch.float64, device=None):
        """node_mask (episodes, nodes): which nodes exist in the familiar training episodes."""
        used = torch.as_tensor(node_mask).any(0)
        nodes = len(used)
        pair = used[:, None] & used[None] & ~torch.eye(nodes, dtype=torch.bool)
        heads = decoders.heads
        kinds = heads["relations"].out_features // nodes ** 2
        pairs = pair[..., None].expand(-1, -1, kinds).reshape(-1)
        contacts = used[:, None].expand(-1, heads["contacts"].out_features // nodes).reshape(-1)
        keep = {"relations": pairs, "relation_change": pairs.repeat(len(decoders.horizons)), "contacts": contacts}
        take = lambda name, values: values[keep[name]] if name in keep else values
        pick = lambda names: (torch.cat([take(n, heads[n].weight) for n in names]).detach().to(device, dtype),
                              torch.cat([take(n, heads[n].bias) for n in names]).detach().to(device, dtype))
        self.numbers = pick(["state", "target", "goal", "future_state"])
        self.flags = pick(["relations", "contacts", "grasp", "relation_change"])

    def select(self, rows):
        return self

    def information(self, h):
        """Coordinates in which the Fisher information of the predictions is the Euclidean metric.

        For a probability p that is 2 arcsin(sqrt(p)), for a regression with unit variance its mean. With J the Jacobian
        of this map, KL(predictions at q || predictions at q + v) is about |J v|^2 / 2.
        """
        return torch.cat([F.linear(h, *self.numbers), 2 * torch.atan(torch.exp(F.linear(h, *self.flags) / 2))], dim=-1)

    def __call__(self, h):
        return torch.cat([F.linear(h, *self.numbers), F.linear(h, *self.flags).sigmoid()], dim=-1)


class Informed:
    """F for a task-aware metric: the remaining blocks, then the information coordinates of the frozen predictions.

    No policy reads this memory yet, so the prediction heads stand in for one.
    """

    def __init__(self, context, heads):
        self.context, self.heads = context, heads

    def select(self, rows):
        return Informed(self.context.select(rows), self.heads)

    def __call__(self, h):
        return self.heads.information(self.context(h))
