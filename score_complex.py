"""Does a model remember how a complex scene is solved? Applies the scenario's own rules to memories.

The cube-on-goal score of train_continual.py and sample_memories.py only looks at the red cube. Here
every memory is decoded and checked with complex_scenarios.judge: all parts of the task, in order.

    python score_complex.py --scene data/complex/goal_occupied_a --tokenizer checkpoint/tokenizer/best.pt
    python score_complex.py --scene data/complex/goal_occupied_b \
        --diffusion checkpoint/diffusion/best.pt checkpoint/complex/goal_occupied_ours_s0/last.pt

Rows: the recorded rollouts, the same rollouts after a round trip through the frozen tokenizer, and
samples from each diffusion checkpoint. The update never changes the tokenizer, so the second row is
about the best an updated model can reach. If it is near zero, the scenario needs a better tokenizer
before it can say anything about replay. Samples get the real rollouts' lengths, because training
episodes are too short for a task with several moves.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from complex_scenarios import TASKS, judge
from sample_memories import POS, decode, load_diffusion_checkpoint, load_scene, physical
from train_diffusion import GOAL, TARGET, load_frozen_tokenizer

Z_TOL = 0.02        # resting-height tolerance for decoded memories, as in sample_memories.py


def score(task, names: list, xyz: np.ndarray, closed: np.ndarray, lengths, goal_xy, z_tol: float) -> dict:
    """Share of episodes that solve the task and that fulfil each part of it.

    xyz (B, T, O, 3) are the paths of the objects `names`, closed (B, T) the gripper command."""
    parts = [judge(task, {n: xyz[b, :L, o] for o, n in enumerate(names)}, closed[b, :L], goal_xy, z_tol)
             for b, L in enumerate(int(v) for v in lengths)]
    return {"solved": float(np.mean([all(p.values()) for p in parts])),
            **{k: float(np.mean([p[k] for p in parts])) for k in parts[0]}}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, required=True, help="collect_complex_scene.py output")
    ap.add_argument("--diffusion", type=Path, nargs="*", default=[], help="diffusion checkpoints to score")
    ap.add_argument("--tokenizer", type=Path, help="default: the tokenizer of the first diffusion checkpoint")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--sample-steps", type=int, default=50, help="DDIM steps")
    ap.add_argument("--camera", default="front")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="also write the scores to this json file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    if not args.diffusion and not args.tokenizer:
        ap.error("give --tokenizer, --diffusion or both")
    tok_path = args.tokenizer or Path(torch.load(args.diffusion[0], map_location="cpu", weights_only=False)["tokenizer"])
    tok, dec, _, stats, tcfg = load_frozen_tokenizer(tok_path, dev)
    scene = load_scene(args.scene, None, tok, stats, args.camera, dev)
    rows, name = scene["rows"], scene["rows"][0]["scenario"]
    if name not in TASKS:
        raise SystemExit(f"{args.scene} is a {name} scene, not one of {list(TASKS)}")
    task, objects = TASKS[name], rows[0]["node_ids"][TARGET:]
    slots = slice(TARGET, TARGET + len(objects))
    goal_xy = scene["raw0"]["nodes"][GOAL, POS][:2].cpu().numpy()
    masks = scene["raw0"]["node_mask"], scene["raw0"]["edge_mask"]

    def decoded(tokens, mask, lengths):
        phys = physical(decode(dec, tokens, mask, lengths, tcfg["stride"]), stats, lengths, *masks)
        return score(task, objects, phys["node_cont"][:, :, slots, :3].cpu().numpy(),
                     phys["grip_closed"].cpu().numpy(), lengths, goal_xy, Z_TOL)

    T = int(scene["lengths"].max())
    xyz, closed = np.zeros((len(rows), T, len(objects), 3)), np.zeros((len(rows), T), bool)
    for b, r in enumerate(rows):
        with np.load(args.scene / r["npz"]) as z:
            L = len(z["state"])
            xyz[b, :L], closed[b, :L] = z["nodes"][:, slots, POS], z["state"][:, 4] > 0.5
    table = {"recorded rollouts": score(task, objects, xyz, closed, scene["lengths"], goal_xy, Z_TOL),
             "tokenizer round trip": decoded(scene["tokens"], scene["tok_mask"], scene["lengths"])}

    for path in args.diffusion:
        model, ck = load_diffusion_checkpoint(path, dev)
        if Path(ck["tokenizer"]).resolve() != tok_path.resolve():
            print(f"warning: {path} was trained on tokens from {ck['tokenizer']}, not {tok_path}")
        use_image = ck["cfg"]["image_size"] is not None
        if use_image and scene["image"] is None:
            raise SystemExit(f"{path} conditions on images but {args.scene} has none")
        torch.manual_seed(args.seed)
        S = args.samples
        rep = lambda x: x.expand(S, *x.shape[1:]).contiguous()                # noqa: E731
        cond, cmask = model.condition(*(rep(x) for x in scene["graph"]), rep(scene["image"]) if use_image else None)
        lengths = scene["lengths"][torch.arange(S, device=dev) % len(rows)]
        x0, mask, lengths = model.sample(cond, cmask, args.sample_steps, args.guidance, lengths=lengths)
        tokens = (x0 * ck["token_std"].to(dev) + ck["token_mean"].to(dev)) * mask.unsqueeze(-1)
        table[str(path)] = decoded(tokens, mask, lengths)

    cols = list(table["recorded rollouts"])
    width = max(len(k) for k in table)
    print(f"\n{scene['scene_id']}: {len(rows)} rollouts of {int(scene['lengths'].min())}-{T} steps, "
          f"{args.samples} samples per model")
    print(" " * width + "".join(f"  {c}" for c in cols))
    for k, v in table.items():
        print(k.ljust(width) + "".join(f"  {v[c]:>{len(c)}.2f}" for c in cols))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"scene": str(args.scene), "scene_id": scene["scene_id"],
                                        "scenario": name, "samples": args.samples, "scores": table}, indent=1))
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
