"""Draw synthetic memories of one scene from the trained diffusion model.

Each sample is one memory M ~ p(M | I0, G0). The diffusion model is conditioned on the
scene's initial scene graph G0, plus its initial image I0 if it was trained with images,
and generates a sequence of memory tokens. The tokenizer's decoder turns every memory into
a trajectory: gripper path and command, actions, object poses, contacts and relations.

Each memory gets two strategy labels and two outcome labels. The tokenizer's probe and
success head read them off the tokens. Rules read them off the decoded trajectory: the
strategy rules from train_diffusion.py, and the environment's success test (target within
4 cm of the goal pad, back at table height, gripper open). The scene's real rollouts are
tokenized and judged the same way, which shows how far each judge can be trusted on this
scene. The decoded start layout of every memory is also compared with this scene and with
every training scene of the same scenario.

    python sample_memories.py --diffusion checkpoint/diffusion/best.pt --scene data/novel_scene

Writes to OUT (default SCENE_memories):
  memories.npz   S memories, padded to K tokens / T steps (N node slots):
                 tokens (S,K,D) in tokenizer space, token_mask (S,K), lengths (S,), step_mask (S,T),
                 grip_xyz (S,T,3) m, finger_qpos (S,T), grip_closed (S,T),
                 action (S,T,4) [dx dy dz in [-1,1] (1 cm per unit), grip 0/1]; action[t] leads to t+1,
                 node_cont (S,T,N,12) [x y z qw qx qy qz half_x half_y half_z mass friction],
                 contact_prob (S,T,N,6), relation_prob (S,T,N,N,8) (edges[t,i,j]: j -> i),
                 strategy / probe_mode (S,) indices into modes, success_head / success_decoded (S,),
                 and the condition: nodes0, edges0, node_mask0, edge_mask0 (raw G0), initial_image
  summary.json   per-memory labels and the comparison with the real rollouts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from memory_dataset import MODES, NODE_CONT, MemoryEpisodes, collate_episodes, normalize_, scene_split
from train_diffusion import (GOAL, TARGET, decode, decoded_strategy, load_frozen_tokenizer, make_model,
                             summarize_tokens)

POS = slice(NODE_CONT.start, NODE_CONT.start + 3)   # x y z inside the raw node features
XY_TOL, Z_TOL = 0.04, 0.02                          # on the pad within 4 cm (env); back at table height


def load_diffusion_checkpoint(path: Path, device: str):
    """EMA model for sampling, plus the checkpoint dict (cfg, args, tokenizer path, token stats)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = make_model(ck["cfg"])
    model.load_state_dict(ck["ema"])
    return model.to(device).eval().requires_grad_(False), ck


def load_scene(root: Path, scene_id: str | None, tok, stats: dict, camera: str, device: str) -> dict:
    """Tokenize one scene's real rollouts; return them with the scene's condition (G0, I0)."""
    ds = MemoryEpisodes(root, "all", images=True)
    ids = sorted({r["scene_id"] for r in ds.rows})
    if scene_id is None and len(ids) > 1:
        raise SystemExit(f"{root} holds {len(ids)} scenes; choose one with --scene-id (e.g. {ids[0]})")
    scene_id = scene_id or ids[0]
    if scene_id not in ids:
        raise SystemExit(f"no scene {scene_id!r} in {root}")
    ds.rows = [r for r in ds.rows if r["scene_id"] == scene_id]
    b = collate_episodes([ds[i] for i in range(len(ds))])
    raw0 = {k: b[k][:, 0].clone() for k in ("nodes", "edges", "node_mask", "edge_mask")}
    image = b.get(f"initial_image_{camera}")                                  # (R, H, W, 3) uint8
    same = all(torch.allclose(v, v[:1].expand_as(v), atol=1e-5) for v in (raw0["nodes"], raw0["edges"]))
    if image is not None:                                                     # allow tiny renderer noise
        same = same and (image.float() - image[:1].float()).abs().max().item() <= 2
    b = normalize_({k: v.to(device) for k, v in b.items()}, stats)
    out = tok(b["nodes"], b["edges"], b["state"], b["prev_action"], b["contacts"], b["reward"],
              b["node_mask"], b["edge_mask"], b["timestamps"], step_mask=b["step_mask"])
    mask = out["memory_mask"]                                                 # (R, K)
    return {
        "scene_id": scene_id, "rows": ds.rows, "identical_start": same,
        "tokens": out["memory"] * mask.unsqueeze(-1), "tok_mask": mask, "lengths": b["lengths"],
        # condition of the first rollout, normalized like the training cache: (1, N, ...) each
        "graph": (b["nodes"][:1, 0], b["edges"][:1, 0], b["node_mask"][:1, 0], b["edge_mask"][:1, 0]),
        "image": None if image is None else image[:1].to(device),
        "raw0": {k: v[0].to(device) for k, v in raw0.items()},               # un-normalized G0
        "mode": torch.tensor([MODES.index(r["mode"]) if r["mode"] in MODES else -1 for r in ds.rows],
                             device=device),
        "success": torch.tensor([bool(r["success"]) for r in ds.rows], device=device),
    }


def training_reference(root: Path, scenario: str, exclude: str, val_frac: float) -> dict:
    """Episode lengths of the training scenes of this scenario (for --length-source data), and
    the start layout (goal, target) of each of those scenes: (M, 2, 3) metres."""
    rows = [json.loads(line) for line in (root / "manifest.jsonl").open()]
    rows = [r for r in rows if r["scene_id"] != exclude and scene_split(r["scene_id"], val_frac) == "train"]
    same = [r for r in rows if r["scenario"] == scenario]
    first = {}
    for r in same:
        first.setdefault(r["scene_id"], r)
    layouts = []
    for r in first.values():
        with np.load(root / r["npz"]) as z:
            layouts.append(z["nodes"][0][[GOAL, TARGET], POS])
    return {"lengths": torch.tensor([r["num_observations"] for r in (same or rows)]),
            "same_scenario": bool(same),
            "layouts": torch.tensor(np.stack(layouts)) if layouts else None}


def physical(pred: dict, stats: dict, lengths: torch.Tensor, node_mask: torch.Tensor,
             edge_mask: torch.Tensor) -> dict:
    """Decoder output in physical units; zero past each memory's length and on empty node slots."""
    dev = lengths.device
    steps = torch.arange(pred["state"].shape[1], device=dev).unsqueeze(0)
    valid = steps < lengths.unsqueeze(1)                                      # (B, T)
    acted = (steps < (lengths - 1).unsqueeze(1)).float().unsqueeze(-1)        # action[t]: step t -> t+1
    s_mean, s_std = (torch.tensor(stats["state"][k], device=dev) for k in ("mean", "std"))   # (4,)
    n_mean, n_std = (torch.tensor(stats["nodes"][k], device=dev) for k in ("mean", "std"))   # (12,)
    v = valid.float()
    nm = node_mask.view(1, 1, -1, 1).float() * v[..., None, None]             # (B, T, N, 1)
    em = edge_mask.view(1, 1, *edge_mask.shape, 1).float() * v[..., None, None, None]
    state = pred["state"][..., :4] * s_std + s_mean                           # (B, T, 4)
    # Actions in the dataset's units: dx dy dz in [-1, 1] (the env clips and moves 1 cm per unit).
    move = pred["action"][..., :3].clamp(-1.0, 1.0)
    return {
        "step_mask": valid,
        "grip_xyz": state[..., :3] * v.unsqueeze(-1),                         # (B, T, 3) m
        "finger_qpos": state[..., 3] * v,                                     # (B, T)
        "grip_closed": (pred["state"][..., 4] > 0) & valid,                   # (B, T)
        "action": torch.cat([move, (pred["action"][..., 3:] > 0).float()], -1) * acted,   # (B, T, 4)
        "node_cont": (pred["node_cont"] * n_std + n_mean) * nm,               # (B, T, N, 12)
        "contact_prob": pred["contact_logits"].sigmoid() * nm,                # (B, T, N, 6)
        "relation_prob": pred["relation_logits"].sigmoid() * em,              # (B, T, N, N, 8)
    }


def decoded_success(phys: dict, lengths: torch.Tensor) -> torch.Tensor:
    """The env's success test at the last step: target on the goal pad, resting, released."""
    rows = torch.arange(len(lengths), device=lengths.device)
    last = lengths - 1
    target, goal = phys["node_cont"][:, :, TARGET, :3], phys["node_cont"][:, :, GOAL, :3]
    on_goal = (target[rows, last, :2] - goal[rows, last, :2]).norm(dim=-1) < XY_TOL
    resting = (target[rows, last, 2] - target[:, 0, 2]) < Z_TOL
    return on_goal & resting & ~phys["grip_closed"][rows, last]


def at_goal(phys: dict, lengths: torch.Tensor, goal_xy: torch.Tensor) -> torch.Tensor:
    """Did the memory leave the cube on THIS scene's goal pad (goal_xy from the real G0)?

    decoded_success judges a memory against its own idea of where the goal is, so a memory that
    puts the goal in the wrong place can still count as a success; this test cannot be fooled so.
    """
    rows = torch.arange(len(lengths), device=lengths.device)
    last = lengths - 1
    target = phys["node_cont"][:, :, TARGET, :3]
    on_goal = (target[rows, last, :2] - goal_xy).norm(dim=-1) < XY_TOL
    resting = (target[rows, last, 2] - target[:, 0, 2]) < Z_TOL
    return on_goal & resting & ~phys["grip_closed"][rows, last]


def judge(dec, aux, stats: dict, tokens: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor,
          stride: int, node_mask: torch.Tensor, edge_mask: torch.Tensor) -> dict:
    """Decode memories and label each one twice: from the tokens and from the decoded trajectory."""
    pred = decode(dec, tokens, mask, lengths, stride)
    phys = physical(pred, stats, lengths, node_mask, edge_mask)
    _, probe, head = summarize_tokens(aux, tokens, mask)
    return {"phys": phys, "strategy": decoded_strategy(pred, lengths, stats), "probe_mode": probe,
            "success_head": head > 0.5, "success_decoded": decoded_success(phys, lengths),
            "layout": phys["node_cont"][:, 0][:, [GOAL, TARGET], :3]}         # (B, 2, 3) goal, target at t=0


def layout_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(A, 2, 3) x (B, 2, 3) layouts -> (A, B): the larger of the goal and target distances."""
    return (a.unsqueeze(1) - b.unsqueeze(0)).norm(dim=-1).max(-1).values


def spread(tokens: torch.Tensor, mask: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> float:
    """Mean pairwise distance between memories (mean-pooled normalized tokens)."""
    if len(tokens) < 2:
        return float("nan")
    z = ((tokens - mu) / sd * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return torch.pdist(z).mean().item()


def mix(labels: torch.Tensor) -> list:
    counts = torch.bincount(labels[labels >= 0], minlength=len(MODES)).float()
    return [round(v, 3) for v in (counts / max(len(labels), 1)).tolist()]


def hits(pred: torch.Tensor, truth: torch.Tensor) -> str:
    known = truth >= 0 if truth.dtype != torch.bool else torch.ones_like(truth)
    return f"{int((pred == truth)[known].sum())}/{int(known.sum())}"


def compare(syn: dict, real: dict, scene: dict, gen: torch.Tensor, gmask: torch.Tensor, glen: torch.Tensor,
            mu: torch.Tensor, sd: torch.Tensor, train_layouts: torch.Tensor | None):
    """Per-memory records and the synthetic-vs-real comparison."""
    true_layout = scene["raw0"]["nodes"][[GOAL, TARGET], POS]                 # (2, 3)
    g_err = (syn["layout"] - true_layout).norm(dim=-1) * 100                  # (S, 2) cm: goal, target
    r_err = (real["layout"] - true_layout).norm(dim=-1) * 100
    goal_xy = true_layout[0, :2]
    g_goal = at_goal(syn["phys"], glen, goal_xy)
    r_goal = at_goal(real["phys"], scene["lengths"], goal_xy)
    S = len(glen)
    memories = [{"index": i, "steps": int(glen[i]), "tokens": int(gmask[i].sum()),
                 "strategy": MODES[syn["strategy"][i]], "probe_mode": MODES[syn["probe_mode"][i]],
                 "success_head": bool(syn["success_head"][i]), "success_decoded": bool(syn["success_decoded"][i]),
                 "cube_on_this_scenes_goal": bool(g_goal[i]),
                 "start_error_cm": {"target": round(g_err[i, 1].item(), 2), "goal": round(g_err[i, 0].item(), 2)}}
                for i in range(S)]

    def median_err(err):
        return {"target": round(err[:, 1].median().item(), 2), "goal": round(err[:, 0].median().item(), 2)}

    comparison = {
        "success_rate": {"synthetic_head": round(syn["success_head"].float().mean().item(), 3),
                         "synthetic_decoded": round(syn["success_decoded"].float().mean().item(), 3),
                         "real": round(scene["success"].float().mean().item(), 3)},
        "cube_on_this_scenes_goal": {"synthetic": round(g_goal.float().mean().item(), 3),
                                     "real_decoded": round(r_goal.float().mean().item(), 3),
                                     "real": round(scene["success"].float().mean().item(), 3)},
        "strategy_mix": {"synthetic_decoded": mix(syn["strategy"]), "synthetic_probe": mix(syn["probe_mode"]),
                         "real_true": mix(scene["mode"])},
        "judges_on_real_rollouts": {"strategy_decoded": hits(real["strategy"], scene["mode"]),
                                    "strategy_probe": hits(real["probe_mode"], scene["mode"]),
                                    "success_head": hits(real["success_head"], scene["success"]),
                                    "success_decoded": hits(real["success_decoded"], scene["success"])},
        "mean_steps": {"synthetic": round(glen.float().mean().item(), 1),
                       "real": round(scene["lengths"].float().mean().item(), 1)},
        "start_error_cm_median": {"synthetic": median_err(g_err), "real_tokens": median_err(r_err)},
        "spread": {"synthetic": round(spread(gen, gmask, mu, sd), 3),
                   "real": round(spread(scene["tokens"], scene["tok_mask"], mu, sd), 3)},
    }
    if train_layouts is not None:
        # A memory that ignores the new layout and recalls a training scene starts closer to that scene.
        nearest = layout_distance(syn["layout"], train_layouts).min(1).values * 100        # (S,) cm
        closer = g_err.max(1).values < nearest
        for m, d, c in zip(memories, nearest.tolist(), closer.tolist()):
            m.update(nearest_training_layout_cm=round(d, 2), closer_to_this_scene=c)
        comparison["start_layout"] = {
            "this_scene_to_nearest_training_layout_cm":
                round(layout_distance(true_layout[None], train_layouts).min().item() * 100, 2),
            "memories_closer_to_this_scene": f"{int(closer.sum())}/{S}"}
    return memories, comparison


def report(memories: list, c: dict, n_real: int, table_rows: int = 20) -> None:
    def fmt_mix(dist):
        return ", ".join(f"{m} {p:.2f}" for m, p in zip(MODES, dist))

    if len(memories) <= table_rows:
        print("   #  steps  strategy: decoded / probe        success: head / decoded   "
              "start error cm: target / goal")
        yes = ["no", "yes"]
        for m in memories:
            print(f"  {m['index']:2d}  {m['steps']:5d}  {m['strategy']:>13s} / {m['probe_mode']:<13s}   "
                  f"{yes[m['success_head']]:>3s} / {yes[m['success_decoded']]:<3s}               "
                  f"{m['start_error_cm']['target']:5.1f} / {m['start_error_cm']['goal']:.1f}")
    else:
        print("(labels of every memory are in summary.json)")
    rate, e = c["success_rate"], c["start_error_cm_median"]
    rows = [("success rate", f"head {rate['synthetic_head']:.2f}, decoded {rate['synthetic_decoded']:.2f}",
             f"{rate['real']:.2f}"),
            ("on this goal", f"{c['cube_on_this_scenes_goal']['synthetic']:.2f}",
             f"{c['cube_on_this_scenes_goal']['real']:.2f} ({c['cube_on_this_scenes_goal']['real_decoded']:.2f} "
             f"decoded from the tokenizer alone)"),
            ("mean steps", f"{c['mean_steps']['synthetic']:.1f}", f"{c['mean_steps']['real']:.1f}"),
            ("start error (cm)", f"target {e['synthetic']['target']:.2f}, goal {e['synthetic']['goal']:.2f}",
             f"target {e['real_tokens']['target']:.2f}, goal {e['real_tokens']['goal']:.2f} (tokenizer alone)"),
            ("diversity", f"{c['spread']['synthetic']:.3f}", f"{c['spread']['real']:.3f}")]
    print(f"\n{'':18s}{f'synthetic ({len(memories)})':32s}real rollouts ({n_real})")
    for name, a, b in rows:
        print(f"{name:18s}{a:32s}{b}")
    print(f"{'strategy mix':18s}synthetic (decoded)  {fmt_mix(c['strategy_mix']['synthetic_decoded'])}")
    print(f"{'':18s}real                 {fmt_mix(c['strategy_mix']['real_true'])}")
    j = c["judges_on_real_rollouts"]
    print(f"judges on the real rollouts: strategy decoded {j['strategy_decoded']}, probe {j['strategy_probe']} | "
          f"success head {j['success_head']}, decoded {j['success_decoded']}")
    if "start_layout" in c:
        s = c["start_layout"]
        print(f"start layout: {s['memories_closer_to_this_scene']} memories are closer to this scene than to any "
              f"training scene (this scene is {s['this_scene_to_nearest_training_layout_cm']:.1f} cm from the "
              f"nearest training layout)")
    if c["sample_values_at_clip"] > 0.01:
        print(f"warning: {c['sample_values_at_clip']:.1%} of sampled token values hit the clip; "
              f"samples may be off the data")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diffusion", type=Path, default=Path("checkpoint/diffusion/best.pt"))
    ap.add_argument("--tokenizer", type=Path, help="default: the tokenizer the diffusion model was trained on")
    ap.add_argument("--scene", type=Path, default=Path("data/novel_scene"),
                    help="scene directory in the training-data format (collect_novel_scene.py output)")
    ap.add_argument("--scene-id", help="which scene, if the directory holds several")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--out", type=Path, help="default: SCENE_memories")
    ap.add_argument("--guidance", type=float, default=1.5, help="1 = plain conditional sampling")
    ap.add_argument("--sample-steps", type=int, default=50, help="DDIM steps")
    ap.add_argument("--length-source", choices=("data", "head", "real"), default="data",
                    help="episode lengths: training episodes of the same scenario (as in train_diffusion.py), "
                         "the model's length head, or the real rollouts' lengths (sample i gets rollout i's)")
    ap.add_argument("--train-data", type=Path,
                    help="default: the diffusion model's training data (lengths and training layouts)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = args.device

    # --- models: the diffusion model and the tokenizer it was trained on ---
    model, ck = load_diffusion_checkpoint(args.diffusion, dev)
    cfg, dargs = ck["cfg"], ck.get("args", {})
    mu, sd = ck["token_mean"].to(dev), ck["token_std"].to(dev)
    tok_path = args.tokenizer or Path(ck["tokenizer"])
    if not tok_path.exists():
        raise SystemExit(f"tokenizer {tok_path} not found; pass --tokenizer")
    if args.tokenizer and args.tokenizer.resolve() != Path(ck["tokenizer"]).resolve():
        print(f"warning: the diffusion model was trained on tokens from {ck['tokenizer']}, not {args.tokenizer}")
    tok, dec, aux, stats, tcfg = load_frozen_tokenizer(tok_path, dev)
    if tcfg["stride"] != cfg["stride"] or tcfg["d_model"] != cfg["token_dim"]:
        raise SystemExit(f"{tok_path} does not match the diffusion model (stride/token size)")
    uses_image = cfg["image_size"] is not None
    camera = dargs.get("camera", "front")

    # --- the scene: its condition (I0, G0) and its real rollouts ---
    scene = load_scene(args.scene, args.scene_id, tok, stats, camera, dev)
    scene_id, rows = scene["scene_id"], scene["rows"]
    scenario, n_real = rows[0]["scenario"], len(rows)
    if uses_image and (scene["image"] is None or scene["image"].shape[1] != cfg["image_size"]):
        raise SystemExit(f"the diffusion model conditions on {cfg['image_size']}px initial_image_{camera} "
                         f"images, which {args.scene} does not have")
    features = json.loads((args.scene / "dataset_config.json").read_text())["node_features"]
    n0 = scene["raw0"]["nodes"]
    if n0[GOAL, features.index("category_goal")] < 0.5 or n0[TARGET, features.index("is_target")] < 0.5:
        print(f"warning: goal pad / target are not in node slots {GOAL} / {TARGET}; positions will be mislabelled")
    trained = f"epoch {ck.get('epoch')}"
    if "continual" in ck:
        trained += f" + continual update on {ck['continual']['novel_scene']}"
    print(f"diffusion {args.diffusion} ({trained}, condition G0{' + I0' if uses_image else ''}) | "
          f"tokenizer {tok_path}")
    print(f"scene {scene_id}: {n_real} real rollouts, {int(scene['success'].sum())} succeeded"
          + ("" if scene["identical_start"] else
             " | warning: the rollouts do not share one initial state; conditioning on the first one's"))

    train_root = args.train_data or Path(dargs.get("data", ""))
    ref = None
    if (train_root / "manifest.jsonl").exists():
        ref = training_reference(train_root, scenario, scene_id, dargs.get("val_frac", 0.1))
    elif args.length_source == "data":
        raise SystemExit(f"--length-source data needs the training data ({train_root}/manifest.jsonl not found): "
                         f"pass --train-data, or use --length-source head or real")
    else:
        print(f"note: training data {train_root} not found; skipping the training-layout check")

    # --- S memories for this one condition ---
    torch.manual_seed(args.seed)
    S = args.samples
    rep = lambda x: x.expand(S, *x.shape[1:]).contiguous()                    # noqa: E731
    cond, cmask = model.condition(*(rep(x) for x in scene["graph"]),
                                  rep(scene["image"]) if uses_image else None)
    if args.length_source == "data":
        lengths = ref["lengths"][torch.randint(len(ref["lengths"]), (S,))].to(dev)
        source = f"training episodes of {scenario}"
        if not ref["same_scenario"]:
            source = f"all training episodes ({scenario} is not in the training data)"
    elif args.length_source == "real":
        lengths, source = scene["lengths"][torch.arange(S, device=dev) % n_real], "the real rollouts"
    else:
        lengths, source = None, "the length head"
    x0, gmask, glen = model.sample(cond, cmask, args.sample_steps, args.guidance, lengths=lengths)
    gen = (x0 * sd + mu) * gmask.unsqueeze(-1)                                # (S, K, D) tokenizer space

    # --- decode and judge synthetic and real memories the same way ---
    nmask0, emask0 = scene["raw0"]["node_mask"], scene["raw0"]["edge_mask"]
    syn = judge(dec, aux, stats, gen, gmask, glen, cfg["stride"], nmask0, emask0)
    real = judge(dec, aux, stats, scene["tokens"], scene["tok_mask"], scene["lengths"], cfg["stride"],
                 nmask0, emask0)
    layouts = None if ref is None or ref["layouts"] is None else ref["layouts"].to(dev)
    memories, comparison = compare(syn, real, scene, gen, gmask, glen, mu, sd, layouts)
    comparison["sample_values_at_clip"] = round((x0[gmask].abs() >= 4.99).float().mean().item(), 4)
    print(f"\n{S} memories | guidance {args.guidance}, {args.sample_steps} DDIM steps, lengths from {source}")
    report(memories, comparison, n_real)

    # --- save ---
    out = args.out or Path(f"{args.scene}_memories")
    if args.out is None and args.scene_id is not None:
        out = out / scene_id.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    arrays = {"tokens": gen, "token_mask": gmask, "lengths": glen, **syn["phys"],
              "strategy": syn["strategy"], "probe_mode": syn["probe_mode"],
              "success_head": syn["success_head"], "success_decoded": syn["success_decoded"],
              "nodes0": scene["raw0"]["nodes"], "edges0": scene["raw0"]["edges"],
              "node_mask0": nmask0, "edge_mask0": emask0}
    if scene["image"] is not None:
        arrays["initial_image"] = scene["image"][0]
    np.savez_compressed(out / "memories.npz", modes=np.array(MODES),
                        **{k: v.cpu().numpy() for k, v in arrays.items()})
    summary = {"diffusion": str(args.diffusion), "epoch": ck.get("epoch"), "continual": ck.get("continual"),
               "tokenizer": str(tok_path),
               "condition": "G0 + I0" if uses_image else "G0", "scene": str(args.scene), "scene_id": scene_id,
               "scenario": scenario, "node_ids": rows[0].get("node_ids"), "real_rollouts": n_real,
               "identical_start": scene["identical_start"], "samples": S, "seed": args.seed,
               "guidance": args.guidance, "sample_steps": args.sample_steps, "length_source": args.length_source,
               "memories": memories, "comparison": comparison}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\n-> {out / 'memories.npz'}, {out / 'summary.json'}")


if __name__ == "__main__":
    main()
