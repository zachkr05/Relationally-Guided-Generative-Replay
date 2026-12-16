"""Storage and batching of tokenizer episodes (does not need MuJoCo).

A set is one .npz with every episode stored back to back along time. The geometric edge features are not
stored, because they are a function of the node positions; rebuild_edges() restores them exactly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

# column layout produced by data_generator.SceneRecorder
NODE_POS = slice(12, 15)
NODE_CONTINUOUS = slice(12, 24)         # xyz, quaternion, half extents, mass, friction
NODE_IS_TARGET = 24
EDGE_GEOMETRY = slice(0, 4)             # source - receiver xyz, distance
EDGE_RELATIONS = slice(4, 12)
CONTACTS_PER_NODE = 6
TABLE, GOAL, GRIPPER, TARGET, FIRST_DISTRACTOR = range(5)      # node order within an episode
LEFT, RIGHT, PALM, ON_TABLE, OTHER_OBJECT, GRASPED = range(CONTACTS_PER_NODE)

PER_STEP = ("state", "nodes", "relations", "contacts", "prev_action", "reward", "factor", "phase")


def rebuild_edges(nodes, relations, node_mask):
    """nodes (..., N, F), relations (..., N, N, 8), node_mask (..., N) -> edges (..., N, N, 12)."""
    pos = nodes[..., NODE_POS]
    delta = pos[..., None, :, :] - pos[..., :, None, :]         # edge [i, j] goes from source j to receiver i
    edges = np.concatenate([delta, np.linalg.norm(delta, axis=-1, keepdims=True), relations], -1, dtype=np.float32)
    valid = node_mask[..., :, None] & node_mask[..., None, :] & ~np.eye(nodes.shape[-2], dtype=bool)
    return edges * valid[..., None]


class EpisodeSet:
    """Episodes of one condition and split."""

    def __init__(self, arrays, node_mask, meta):
        self.arrays, self.node_mask, self.meta = arrays, node_mask, meta
        self.lengths = np.array([m["length"] for m in meta], dtype=int)
        self.starts = np.concatenate([[0], np.cumsum(self.lengths)])

    def __len__(self):
        return len(self.meta)

    def episode(self, i):
        s, e = self.starts[i], self.starts[i + 1]
        ep = {k: v[s:e] for k, v in self.arrays.items()}
        ep["node_mask"] = np.broadcast_to(self.node_mask[i], (e - s, len(self.node_mask[i])))
        ep["edges"] = rebuild_edges(ep["nodes"], ep["relations"], ep["node_mask"])
        return ep

    def subset(self, index):
        index = list(index)
        arrays = {k: np.concatenate([v[self.starts[i]:self.starts[i + 1]] for i in index]) for k, v in self.arrays.items()}
        return EpisodeSet(arrays, self.node_mask[index], [self.meta[i] for i in index])

    @property
    def scene_ids(self):
        return [m["scene_id"] for m in self.meta]


def save_set(path, episodes):
    """episodes: list of (arrays, node_mask, meta)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.concatenate([a[k] for a, _, _ in episodes]) for k in PER_STEP}
    np.savez_compressed(path, node_mask=np.stack([m for _, m, _ in episodes]),
                        meta=np.array(json.dumps([m for _, _, m in episodes])), **arrays)


def load_set(path):
    with np.load(path) as z:
        return EpisodeSet({k: z[k] for k in PER_STEP}, z["node_mask"], json.loads(str(z["meta"])))


def concat_sets(sets):
    arrays = {k: np.concatenate([s.arrays[k] for s in sets]) for k in PER_STEP}
    return EpisodeSet(arrays, np.concatenate([s.node_mask for s in sets]), [m for s in sets for m in s.meta])


def collate(episodes, device="cpu", use_reward=False):
    """Right-pad a list of episode dicts into MemoryTokenizer inputs.

    The reward is 1 only on the last step of a successful episode, so it would hand the tokenizer the outcome
    label. It is zeroed unless use_reward is set; the input itself stays, so the architecture is unchanged.
    """
    lengths = [len(ep["state"]) for ep in episodes]
    T = max(lengths)

    def pad(key, dtype):
        out = np.zeros((len(episodes), T) + episodes[0][key].shape[1:], dtype)
        for b, ep in enumerate(episodes):
            out[b, :lengths[b]] = ep[key]
        return torch.as_tensor(out, device=device)

    batch = {"nodes": pad("nodes", np.float32), "edges": pad("edges", np.float32),
             "robot_state": pad("state", np.float32), "prev_action": pad("prev_action", np.float32),
             "contacts": pad("contacts", np.float32), "reward": pad("reward", np.float32),
             "node_mask": pad("node_mask", bool)}
    if not use_reward:
        batch["reward"].zero_()
    batch["step_mask"] = torch.arange(T, device=device)[None] < torch.as_tensor(lengths, device=device)[:, None]
    return batch
