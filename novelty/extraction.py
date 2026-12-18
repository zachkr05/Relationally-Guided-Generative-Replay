from __future__ import annotations

import numpy as np
import torch

from novelty.episodes import EDGE_RELATIONS, collate

# In order of depth. "input" is the tokenizer's own standardized input, as a reference point; "memory" is
# full_memory at every stride-th step plus the last one.
SPACES = ("input", "graph", "fusion", "layer1", "layer2", "layer3", "layer4", "full_memory", "memory")


class Vectors:
    def __init__(self, x, episode, step):
        self.x, self.episode, self.step = x, episode, step      # (n, d), (n,) episode index, (n,) timestep


def flat_input(inputs):
    nodes = inputs["nodes"] * inputs["node_mask"][..., None]
    parts = [nodes, inputs["edges"][..., EDGE_RELATIONS], inputs["robot_state"], inputs["prev_action"], inputs["contacts"]]
    return torch.cat([p.flatten(2) for p in parts], dim=-1)


class Extractor:
    def __init__(self, tokenizer, scaler, use_reward=False):
        if tokenizer.training or any(p.requires_grad for p in tokenizer.parameters()):
            raise ValueError("freeze the tokenizer and put it in evaluation mode first")
        self.tokenizer, self.scaler, self.use_reward, self.captured = tokenizer, scaler, use_reward, {}
        self.device = next(tokenizer.parameters()).device
        modules = {"graph": tokenizer.graph_encoder, "fusion": tokenizer.input_proj}
        modules.update({f"layer{i + 1}": layer for i, layer in enumerate(tokenizer.transformer.layers)})
        for name, module in modules.items():
            module.register_forward_hook(lambda _m, _i, output, name=name: self.captured.__setitem__(name, output))

    @torch.no_grad()
    def run(self, batch, first_step=None):
        inputs = self.scaler.inputs(batch)
        out = self.tokenizer(**inputs, first_step=first_step)
        spaces = {"input": flat_input(inputs), **self.captured, "full_memory": out["full_memory"], "memory": out["memory"]}
        self.captured = {}
        return spaces, batch["step_mask"], out["memory_mask"], out["timestamps"]

    def __call__(self, episodes, spaces=SPACES, batch_size=16, shift=0, per_batch=None):
        pieces = {s: [None] * len(episodes) for s in spaces}
        tokens = [None] * len(episodes)
        order = np.argsort(episodes.lengths, kind="stable")     # similar lengths together, to limit padding
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            batch = collate([episodes.episode(i) for i in index], self.device, self.use_reward)
            first = torch.full((len(index),), shift, device=self.device) if shift else None
            found, step_mask, token_mask, token_steps = self.run(batch, first)
            for b, i in enumerate(index):
                tokens[i] = token_steps[b][token_mask[b]].cpu().numpy()
                for s in spaces:
                    pieces[s][i] = found[s][b][token_mask[b] if s == "memory" else step_mask[b]].cpu().clone()
            if per_batch is not None:
                per_batch(index, batch, found["full_memory"])
        steps = [np.arange(n) for n in episodes.lengths]
        out = {}
        for s in spaces:
            t = tokens if s == "memory" else steps
            out[s] = Vectors(torch.cat(pieces[s]), np.repeat(np.arange(len(t)), [len(x) for x in t]), np.concatenate(t))
        return out
