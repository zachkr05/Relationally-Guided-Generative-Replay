"""Episode dataset for data_generator.py output, in SceneGraphEncoder's tensor layout.

    from torch.utils.data import DataLoader
    from memory_dataset import MemoryEpisodes, collate_episodes, feature_stats, normalize_

    train = MemoryEpisodes("data/memory_train", split="train")
    stats = feature_stats(train)              # compute on base/train data once, then keep fixed
    loader = DataLoader(train, batch_size=32, shuffle=True, num_workers=4,
                        collate_fn=collate_episodes)
    for batch in loader:
        batch = normalize_(batch, stats)
        z = encoder(batch["nodes"], batch["edges"], batch["node_mask"], batch["edge_mask"])

Batch layout (T = longest episode or window in the batch; padding is zero and masked):
    nodes (B,T,N,25)   edges (B,T,N,N,12)   contacts (B,T,N*6)   node_mask (B,T,N)
    edge_mask (B,T,N,N)   step_mask (B,T)   state (B,T,5)   prev_action (B,T,4)
    reward (B,T,1)   outcome (B,T,2)   timestamps (B,T)   lengths, start (B,)
    scenario, mode, route, realized_route (B,) long (-1 = unknown)   success (B,) bool
prev_action[t] is the command that produced observation t; the action taken at t is
prev_action[t + 1]. Splits are by scene, so attempts from one initial scene never
appear in both train and val.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

SEQ_KEYS = ("nodes", "edges", "contacts", "state", "prev_action", "reward", "outcome",
            "timestamps", "node_mask", "edge_mask")
MODES = ("nominal", "offset_grasp", "low_lift", "early_release")
ROUTES = ("direct", "left", "right")
# Continuous columns that get standardized; one-hots, relation flags and is_target stay 0/1.
NODE_CONT = slice(12, 24)   # x y z qw qx qy qz half_x half_y half_z mass friction
EDGE_CONT = slice(0, 4)     # source_dx source_dy source_dz distance
STATE_CONT = slice(0, 4)    # grip_x grip_y grip_z finger_qpos
STD_FLOOR = 0.01            # same floor as train_behavior_cloning.py


def scene_split(scene_id, val_frac):
    """Deterministic train/val assignment by scene id."""
    h = int(hashlib.sha1(scene_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_frac else "train"


class MemoryEpisodes(Dataset):
    def __init__(self, root, split="train", val_frac=0.1, scenarios=None, window=None,
                 success_only=False, images=False):
        if split not in ("train", "val", "all"):
            raise ValueError("split must be train, val or all")
        self.root = Path(root)
        cfg = json.loads((self.root / "dataset_config.json").read_text())
        self.scenarios = list(cfg["scenario_names"])
        self.max_nodes = int(cfg["max_nodes"])
        self.window, self.images = window, images
        rows = [json.loads(line) for line in (self.root / "manifest.jsonl").open()]
        self.rows = [r for r in rows
                     if (not scenarios or r["scenario"] in scenarios)
                     and (not success_only or r["success"])
                     and (split == "all" or scene_split(r["scene_id"], val_frac) == split)]
        if not self.rows:
            raise ValueError(f"No episodes for split={split!r}, scenarios={scenarios}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        m = self.rows[idx]
        with np.load(self.root / m["npz"]) as z:
            length = z["state"].shape[0]
            start = 0
            if self.window and length > self.window:
                start = int(torch.randint(0, length - self.window + 1, ()).item())
            sl = slice(start, start + (self.window or length))
            item = {k: torch.from_numpy(np.ascontiguousarray(z[k][sl])) for k in SEQ_KEYS}
            if self.images:
                item.update({k: torch.from_numpy(z[k]) for k in z.files
                             if k.startswith("initial_image_")})
        realized = (m.get("strategy") or {}).get("realized_route")
        item.update(scenario=self.scenarios.index(m["scenario"]),
                    mode=MODES.index(m["mode"]) if m["mode"] in MODES else -1,
                    route=ROUTES.index(m["route"]) if m["route"] in ROUTES else -1,
                    realized_route=ROUTES.index(realized) if realized in ROUTES else -1,
                    success=bool(m["success"]), start=start)
        return item


def collate_episodes(batch):
    lengths = torch.tensor([b["state"].shape[0] for b in batch])
    T = int(lengths.max())
    out = {}
    for k in SEQ_KEYS:
        first = batch[0][k]
        buf = first.new_zeros((len(batch), T) + tuple(first.shape[1:]))
        for n, b in enumerate(batch):
            buf[n, :b[k].shape[0]] = b[k]
        out[k] = buf
    out["step_mask"] = torch.arange(T)[None, :] < lengths[:, None]
    out["lengths"] = lengths
    for k in ("scenario", "mode", "route", "realized_route", "start"):
        out[k] = torch.tensor([b[k] for b in batch])
    out["success"] = torch.tensor([b["success"] for b in batch])
    for k in batch[0]:
        if k.startswith("initial_image_"):
            out[k] = torch.stack([b[k] for b in batch])
    return out


def feature_stats(dataset, max_episodes=2000, seed=0):
    """Mean/std of the continuous node, edge and state columns over valid entries."""
    picks = np.random.default_rng(seed).permutation(len(dataset))[:max_episodes]
    acc = {"nodes": [], "edges": [], "state": []}
    for i in picks:
        with np.load(dataset.root / dataset.rows[i]["npz"]) as z:
            acc["nodes"].append(z["nodes"][z["node_mask"]][:, NODE_CONT])
            acc["edges"].append(z["edges"][z["edge_mask"]][:, EDGE_CONT])
            acc["state"].append(z["state"][:, STATE_CONT])
    stats = {}
    for k, parts in acc.items():
        x = np.concatenate(parts).astype(np.float64)
        stats[k] = {"mean": x.mean(0).tolist(), "std": np.maximum(x.std(0), STD_FLOOR).tolist()}
    return stats


def normalize_(batch, stats):
    """Standardize continuous columns in place; padded/masked entries stay zero."""
    masks = {"nodes": batch["node_mask"], "edges": batch["edge_mask"], "state": batch["step_mask"]}
    for key, cols in (("nodes", NODE_CONT), ("edges", EDGE_CONT), ("state", STATE_CONT)):
        x = batch[key]
        mean = torch.tensor(stats[key]["mean"], dtype=x.dtype, device=x.device)
        std = torch.tensor(stats[key]["std"], dtype=x.dtype, device=x.device)
        x[..., cols] = (x[..., cols] - mean) / std * masks[key][..., None]
    return batch
