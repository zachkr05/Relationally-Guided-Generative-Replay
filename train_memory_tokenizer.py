import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from models.memoryTokenizer import MemoryTokenizer

from novelty.episodes import (CONTACTS_PER_NODE, EDGE_GEOMETRY, EDGE_RELATIONS, GOAL, GRASPED, NODE_POS, TARGET,
                              collate, concat_sets, load_set, rebuild_edges)

NODE_DIM, EDGE_DIM, STATE_DIM, ACTION_DIM, MAX_NODES, RELATION_DIM = 25, 12, 5, 4, 7, 8

NODE_SCALED = [12, 13, 14, 19, 20, 21, 22, 23]

FUTURE_DIM = STATE_DIM + 3


class Scaler:
    def __init__(self, stats):
        self.stats = {k: (torch.as_tensor(m, dtype=torch.float32), torch.as_tensor(s, dtype=torch.float32))
                      for k, (m, s) in stats.items()}

    @classmethod
    def fit(cls, episodes, horizons):
        a, floor = episodes.arrays, 0.01
        mean_std = lambda x: (x.mean(0, dtype=np.float64), np.maximum(x.std(0, dtype=np.float64), floor))
        valid = np.repeat(episodes.node_mask, episodes.lengths, axis=0)

        stats = {"robot_state": mean_std(a["state"]), "prev_action": mean_std(a["prev_action"]),
                 "target": mean_std(a["nodes"][:, TARGET, NODE_POS]), "goal": mean_std(a["nodes"][:, GOAL, NODE_POS])}

        mean, std = np.zeros(NODE_DIM), np.ones(NODE_DIM)
        mean[NODE_SCALED], std[NODE_SCALED] = (v[NODE_SCALED] for v in mean_std(a["nodes"][valid]))
        stats["nodes"] = mean, std

        edges = rebuild_edges(a["nodes"][::5], a["relations"][::5], valid[::5])
        pairs = valid[::5, :, None] & valid[::5, None, :] & ~np.eye(MAX_NODES, dtype=bool)

        mean, std = np.zeros(EDGE_DIM), np.ones(EDGE_DIM)
        mean[EDGE_GEOMETRY], std[EDGE_GEOMETRY] = (v[EDGE_GEOMETRY] for v in mean_std(edges[pairs]))

        stats["edges"] = mean, std

        changes = []

        for h in horizons:
            rows = np.concatenate([np.arange(s, e - h) for s, e in zip(episodes.starts[:-1], episodes.starts[1:])])
            now = np.concatenate([a["state"], a["nodes"][:, TARGET, NODE_POS]], axis=1)
            changes.append((now[rows + h] - now[rows]).std(0, dtype=np.float64))

        stats["change"] = np.zeros_like(changes), np.maximum(changes, 1e-4)
        return cls(stats)

    def __call__(self, key, x):
        mean, std = self.stats[key]
        return (x - mean.to(x.device)) / std.to(x.device)

    def inputs(self, batch):
        return {k: self(k, v) if k in self.stats else v for k, v in batch.items()}


class Decoders(nn.Module):
    def __init__(self, d_model, horizons):
        super().__init__()
        self.horizons = list(horizons)

        H, pairs = len(self.horizons), MAX_NODES * MAX_NODES * RELATION_DIM

        sizes = {"state": STATE_DIM, "target": 3, "goal": 3, "relations": pairs,
                 "contacts": MAX_NODES * CONTACTS_PER_NODE, "grasp": 1,
                 "future_state": H * FUTURE_DIM, "relation_change": H * pairs}
        
        self.heads = nn.ModuleDict({k: nn.Linear(d_model, n) for k, n in sizes.items()})

    def forward(self, memory):
        return {k: head(memory) for k, head in self.heads.items()}



def step_losses(pred, batch, scaler, horizons):
    nodes, mask, steps = batch["nodes"], batch["node_mask"], batch["step_mask"]
    B, T = steps.shape

    contacts = batch["contacts"].reshape(B, T, MAX_NODES, CONTACTS_PER_NODE)
    relations = batch["edges"][..., EDGE_RELATIONS]

    pairs = (mask[..., :, None] & mask[..., None, :] & ~torch.eye(MAX_NODES, dtype=torch.bool, device=mask.device))
    pairs = pairs[..., None].float()

    mse = lambda p, y: ((p - y) ** 2).mean(-1)

    def bce(logits, y, weight):
        loss = F.binary_cross_entropy_with_logits(logits.reshape(y.shape), y, reduction="none") * weight
        return loss.flatten(2).sum(-1) / (weight.expand_as(y).flatten(2).sum(-1) + 1e-9)

    out = {"state": (mse(pred["state"], scaler("robot_state", batch["robot_state"])), steps),
           "target": (mse(pred["target"], scaler("target", nodes[:, :, TARGET, NODE_POS])), steps),
           "goal": (mse(pred["goal"], scaler("goal", nodes[:, :, GOAL, NODE_POS])), steps),
           "relations": (bce(pred["relations"], relations, pairs), steps),
           "contacts": (bce(pred["contacts"], contacts, mask[..., None].float()), steps),
           "grasp": (F.binary_cross_entropy_with_logits(pred["grasp"][..., 0], contacts[:, :, TARGET, GRASPED],
                                                        reduction="none"), steps)}

    now = torch.cat([batch["robot_state"], nodes[:, :, TARGET, NODE_POS]], -1)
    future = pred["future_state"].reshape(B, T, len(horizons), FUTURE_DIM)

    flips = pred["relation_change"].reshape(B, T, len(horizons), *relations.shape[2:])
    state_loss, flip_loss, defined = [], [], []

    for n, h in enumerate(horizons):
        ahead = torch.arange(T, device=steps.device).add(h).clamp(max=T - 1)
        change = (now[:, ahead] - now) / scaler.stats["change"][1][n].to(now.device)
        
        state_loss.append(mse(future[:, :, n], change))
        flip_loss.append(bce(flips[:, :, n], (relations[:, ahead] != relations).float(), pairs))
        defined.append(steps[:, ahead] & (torch.arange(T, device=steps.device) + h < T))

    defined = torch.stack(defined)
    average = lambda losses: (torch.stack(losses) * defined).sum(0) / defined.sum(0).clamp(min=1)

    out["future_state"] = average(state_loss), defined.any(0)
    out["relation_change"] = average(flip_loss), defined.any(0)
    return out


def build_tokenizer(model_cfg):
    return MemoryTokenizer(NODE_DIM, EDGE_DIM, STATE_DIM, ACTION_DIM, MAX_NODES * CONTACTS_PER_NODE, **model_cfg)


def load_tokenizer(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)

    tokenizer, decoders = build_tokenizer(ck["model_cfg"]), Decoders(ck["model_cfg"]["d_model"], ck["horizons"])
    tokenizer.load_state_dict(ck["tokenizer"])
    decoders.load_state_dict(ck["decoders"])

    for module in (tokenizer, decoders):
        module.to(device).eval().requires_grad_(False)
    return tokenizer, decoders, Scaler(ck["scaler"]), ck


def batches(lengths, size, rng=None):
    order = np.argsort(lengths) if rng is None else rng.permutation(len(lengths))

    if rng is not None:
        chunk = 8 * size
        order = np.concatenate([c[np.argsort(lengths[c])] for c in np.split(order, range(chunk, len(order), chunk))])

    out = [order[i:i + size] for i in range(0, len(order), size)]
    return out if rng is None else [out[i] for i in rng.permutation(len(out))]


def mean_losses(tokenizer, decoders, scaler, episodes, cfg, device):
    total, count = {}, {}
    tokenizer.eval()

    with torch.no_grad():
        for index in batches(episodes.lengths, 16):
            batch = collate([episodes.episode(i) for i in index], device, cfg["use_reward"])
            memory = tokenizer(**scaler.inputs(batch))["full_memory"]

            for k, (loss, where) in step_losses(decoders(memory), batch, scaler, decoders.horizons).items():
                total[k] = total.get(k, 0.0) + float(loss[where].sum())
                count[k] = count.get(k, 0) + int(where.sum())

    return {k: total[k] / count[k] for k in total}


def train(cfg, seed, train_set, val_set, scaler, out, device):
    t_cfg, start = cfg["training"], time.time()
    torch.manual_seed(seed)

    rng = np.random.default_rng(seed)
    tokenizer = build_tokenizer(cfg["model"]).to(device)
    decoders = Decoders(cfg["model"]["d_model"], t_cfg["horizons"]).to(device)

    clone = lambda module: {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}

    def save(name, tok, dec, **extra):
        torch.save({"tokenizer": tok, "decoders": dec, "scaler": scaler.stats, "model_cfg": cfg["model"],
                    "horizons": t_cfg["horizons"], "use_reward": t_cfg["use_reward"], "seed": seed,
                    "train_scenes": sorted(set(train_set.scene_ids)), "val_scenes": sorted(set(val_set.scene_ids)),
                    **extra}, out / f"{name}_seed{seed}.pt")

    save("untrained", clone(tokenizer), clone(decoders), trained=False)
    params = [*tokenizer.parameters(), *decoders.parameters()]

    optimizer = torch.optim.Adam(params, lr=t_cfg["lr"])
    total = t_cfg["epochs"] * math.ceil(len(train_set) / t_cfg["batch_episodes"])

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / (0.05 * total)) * 0.5 * (1 + math.cos(math.pi * s / total)))

    best, history = None, []

    for epoch in range(t_cfg["epochs"]):
        tokenizer.train()
        running = []

        for index in batches(train_set.lengths, t_cfg["batch_episodes"], rng):
            batch = collate([train_set.episode(i) for i in index], device, t_cfg["use_reward"])
            first_step = None

            if t_cfg["random_first_step"]:
                room = cfg["model"]["max_steps"] - train_set.lengths[index]
                first_step = torch.as_tensor(rng.integers(0, room + 1) * (rng.random(len(index)) < 0.5), device=device)

            memory = tokenizer(**scaler.inputs(batch), first_step=first_step)["full_memory"]
            losses = step_losses(decoders(memory), batch, scaler, t_cfg["horizons"])
            loss = sum(t_cfg["loss_weights"][k] * l[where].mean() for k, (l, where) in losses.items())

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, t_cfg["grad_clip"])

            optimizer.step()
            schedule.step()
            running.append(loss.item())

        val = mean_losses(tokenizer, decoders, scaler, val_set, t_cfg, device)
        val_total = sum(t_cfg["loss_weights"][k] * v for k, v in val.items())

        history.append({"epoch": epoch + 1, "train": float(np.mean(running)), "val": val_total, **val})

        if best is None or val_total < best[0]:
            best = val_total, epoch + 1, clone(tokenizer), clone(decoders)
        print(f"seed {seed} epoch {epoch + 1:3d}  train {np.mean(running):.4f}  val {val_total:.4f}  "
              + "  ".join(f"{k} {v:.4f}" for k, v in val.items()) + f"  ({time.time() - start:.0f} s)", flush=True)
        
    save("tokenizer", best[2], best[3], trained=True, best_epoch=best[1], history=history)

    print(f"seed {seed}: best epoch {best[1]} (val {best[0]:.4f}) -> {out / f'tokenizer_seed{seed}.pt'}", flush=True)


def familiar_sets(data_dir):
    sets = {s: concat_sets([load_set(Path(data_dir) / f"{c}/{s}.npz") for c in ("familiar_demos", "familiar")]) for s in ("train", "val")}

    shared = set(sets["train"].scene_ids) & set(sets["val"].scene_ids)

    if shared or any(m["condition"] != "familiar" for s in sets.values() for m in s.meta):
        raise RuntimeError("training data must be familiar episodes with no scene shared with validation")
    
    return sets["train"], sets["val"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/memory_novelty.yaml")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int)

    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg["training"].update({k: v for k, v in (("epochs", args.epochs), ("lr", args.lr)) if v is not None})

    if args.threads:
        torch.set_num_threads(args.threads)

    out = Path(args.out or cfg["paths"]["checkpoints"])
    out.mkdir(parents=True, exist_ok=True)

    train_set, val_set = familiar_sets(cfg["paths"]["data"])
    scaler = Scaler.fit(train_set, cfg["training"]["horizons"])

    print(f"training on {len(train_set)} familiar episodes ({len(set(train_set.scene_ids))} scenes, "
          f"{train_set.lengths.sum()} steps), validating on {len(val_set)}, on {args.device}", flush=True)
    
    for seed in cfg["training"]["seeds"] if args.seeds is None else args.seeds:
        train(cfg, seed, train_set, val_set, scaler, out, args.device)


if __name__ == "__main__":
    main()
