"""Decode held-out episodes from their memory tokens and report errors in real units.

    python check_tokenizer.py --ckpt checkpoint/tokenizer/best.pt --data data/memory_train
    python check_tokenizer.py --ckpt checkpoint/tokenizer/best.pt --data data/memory_train --scenarios novel

Training losses are in normalized units. This reports what replay depends on: gripper,
goal-pad and target position error in cm, action error against predicting the mean,
and grip open/close and contact-flag accuracy.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from memory_dataset import MemoryEpisodes, collate_episodes, normalize_
from train_tokenizer import load_tokenizer

GOAL, TARGET = 1, 3   # node slots: table, goal_pad, gripper, target, distractors...


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val", choices=("train", "val", "all"))
    ap.add_argument("--scenarios", default="all", help="all, base, novel, or comma-separated names")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    names = json.loads((Path(args.data) / "dataset_config.json").read_text())["scenario_names"]
    scenarios = (None if args.scenarios == "all" else
                 [s for s in names if s.startswith(args.scenarios + "_")] if args.scenarios in ("base", "novel")
                 else [s.strip() for s in args.scenarios.split(",") if s.strip()])
    tok, dec, stats, _ = load_tokenizer(args.ckpt, args.device)
    ds = MemoryEpisodes(args.data, args.split, scenarios=scenarios)
    dev = args.device
    s_mean, s_std = (torch.tensor(stats["state"][k][:3], device=dev) for k in ("mean", "std"))
    n_mean, n_std = (torch.tensor(stats["nodes"][k][:3], device=dev) for k in ("mean", "std"))

    err = {"gripper": [], "goal_pad": [], "target": []}
    act_se, act_ref, grip_ok, contact_ok, n_tok, n_steps = [], [], [], [], 0, 0
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=32, collate_fn=collate_episodes):
            b = normalize_({k: v.to(dev) for k, v in batch.items()}, stats)
            sm, nm = b["step_mask"], b["node_mask"]
            out = tok(b["nodes"], b["edges"], b["state"], b["prev_action"], b["contacts"], b["reward"],
                      nm, b["edge_mask"], b["timestamps"], step_mask=sm)
            T, N = sm.shape[1], nm.shape[2]
            pred = dec(out["memory"], out["memory_index"], out["memory_mask"], T, step_mask=sm)

            grip = pred["state"][..., :3] * s_std + s_mean
            err["gripper"].append(((grip - (b["state"][..., :3] * s_std + s_mean)).norm(dim=-1) * 100)[sm])
            for name, n in (("goal_pad", GOAL), ("target", TARGET)):
                p = pred["node_cont"][:, :, n, :3] * n_std + n_mean
                y = b["nodes"][:, :, n, 12:15] * n_std + n_mean
                err[name].append(((p - y).norm(dim=-1) * 100)[sm])
            act, am = b["prev_action"][:, 1:], sm[:, 1:]          # action taken at t
            act_se.append(((pred["action"][:, :-1, :3] - act[..., :3]) ** 2).mean(-1)[am])
            act_ref.append(act[..., :3][am])
            grip_ok.append(((pred["action"][:, :-1, 3] > 0) == (act[..., 3] > 0.5))[am])
            c = b["contacts"].unflatten(-1, (N, 6)) > 0.5
            contact_ok.append(((pred["contact_logits"] > 0) == c)[nm].flatten())
            n_tok += int(out["memory_mask"].sum())
            n_steps += int(sm.sum())

    print(f"{len(ds)} {args.split} episodes, {n_steps} steps -> {n_tok} memory tokens "
          f"({n_steps / max(n_tok, 1):.1f} steps per token)")
    for name, v in err.items():
        v = torch.cat(v)
        print(f"  {name:8s} position error: median {v.median():5.2f} cm, 90th pct {v.quantile(0.9):5.2f} cm")
    ref = torch.cat(act_ref)
    print(f"  action dx/dy/dz MSE {torch.cat(act_se).mean():.4f} (predicting the mean: {ref.var(0).mean():.4f})")
    print(f"  grip open/close accuracy {torch.cat(grip_ok).float().mean():.3f}, "
          f"contact-flag accuracy {torch.cat(contact_ok).float().mean():.3f}")


if __name__ == "__main__":
    main()
