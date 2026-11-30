"""Collect expert rollouts on one new scene that none of the trained models has seen.

The scene gets a fresh layout seed that is not in the training manifest and whose target
and goal are at least --min-novelty-cm from every training layout of the same scenario.
With --layout swapped the goal and the object trade places: the goal sits where objects start
in training and the object where goals are, so the carry runs the opposite way to every
training episode (a placement the models have never seen, not just a new spot).
Every rollout starts from the same initial state and uses an independently sampled
expert strategy, so some succeed and some fail. Output is the training-data format
(same dataset_config features, max_nodes and image settings), so MemoryEpisodes, the
tokenizer, the diffusion model and the scene-graph encoder read it unchanged.

    MUJOCO_GL=egl python collect_novel_scene.py --train-data data/memory_train \
        --scenario base_red_cube --rollouts 10 --out data/novel_scene
"""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from data_generator import collect_episode, jsonable, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-data", type=Path, required=True,
                    help="dataset the tokenizer and diffusion model were trained on")
    ap.add_argument("--scenario", help="scenario for the new scene (default: first training scenario)")
    ap.add_argument("--rollouts", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("data/novel_scene"))
    ap.add_argument("--seed", type=int, default=12345, help="seed for the new scene and the strategies")
    ap.add_argument("--min-novelty-cm", type=float, default=2.0,
                    help="target and goal must be at least this far from every training layout")
    ap.add_argument("--layout", choices=("training", "swapped"), default="training",
                    help="training regions, or goal and object swapped (carry in the direction no training "
                         "episode has)")
    ap.add_argument("--strategy", choices=("sample", "cycle"), default="sample",
                    help="sample strategies from the expert's prior, or cycle through mode/route")
    ap.add_argument("--expert-module", default="expert")
    ap.add_argument("--expert-class", default="StochasticExpert")
    args = ap.parse_args()

    import pick_place_env
    from pick_place_env import MIN_GRASP_Z, SCENARIOS, TABLE_TOP, PickPlaceEnv, _sample_layout

    def new_layout(sc, rng, min_dist=0.08):
        layout = _sample_layout(sc, rng, min_dist)
        if args.layout == "swapped":
            layout["goal"], layout["target"] = layout["target"].copy(), layout["goal"].copy()
        return layout

    pick_place_env._sample_layout = new_layout          # the env builds every reset from this
    Expert = getattr(importlib.import_module(args.expert_module), args.expert_class)
    cfg = json.loads((args.train_data / "dataset_config.json").read_text())
    rows = [json.loads(line) for line in (args.train_data / "manifest.jsonl").open()]
    name = args.scenario or cfg["scenario_names"][0]
    if name not in SCENARIOS:
        ap.error(f"unknown scenario {name}; choices: {list(SCENARIOS)}")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error(f"output directory is not empty: {args.out}")

    # A layout seed no training episode used, far enough from every training layout.
    sc = SCENARIOS[name]
    train_seeds = {r["scene_seed"] for r in rows}
    train_layouts = [_sample_layout(sc, np.random.default_rng(s))
                     for s in sorted({r["scene_seed"] for r in rows if r["scenario"] == name})]
    rng = np.random.default_rng(args.seed)
    for _ in range(10000):
        scene_seed = int(rng.integers(0, 2**63 - 1))
        if scene_seed in train_seeds:
            continue
        layout = new_layout(sc, np.random.default_rng(scene_seed))
        nearest = min((max(np.linalg.norm(layout["target"] - t["target"]),
                           np.linalg.norm(layout["goal"] - t["goal"])) for t in train_layouts),
                      default=float("inf"))
        if nearest * 100 >= args.min_novelty_cm:
            break
    else:
        raise SystemExit("no layout that far from all training layouts; lower --min-novelty-cm")
    in_training = name in cfg["scenario_names"]
    print(f"new scene: {name}, layout seed {scene_seed} (not in training); target {np.round(layout['target'], 3)}, "
          f"goal {np.round(layout['goal'], 3)}; nearest training layout of this scenario "
          f"{'none' if not train_layouts else f'{nearest * 100:.1f} cm away'}"
          f"{'' if in_training else ' (scenario itself not in training)'}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    out_cfg = dict(cfg)
    out_cfg.update(out=str(args.out), scenario_names=[name], scenes=1, attempts_per_scene=args.rollouts,
                   strategy=args.strategy, seed=args.seed, novel_scene=True, scene_seed=scene_seed,
                   layout=args.layout,
                   scenario_in_training=in_training, source_training_data=str(args.train_data),
                   nearest_training_layout_cm=None if not train_layouts else round(nearest * 100, 2))
    write_json(args.out / "dataset_config.json", out_cfg)

    env = PickPlaceEnv(name, seed=args.seed, render=False, max_steps=cfg["max_steps"])
    combos = ([(m, r) for m in Expert.MODES for r in Expert.ROUTES] if args.strategy == "cycle" else [])
    strategy_rng = np.random.default_rng([args.seed, 1])
    scene_id = f"{name}/novel_scene" + ("_swapped" if args.layout == "swapped" else "")
    folder = args.out / scene_id
    folder.mkdir(parents=True, exist_ok=True)
    initial, outcomes = None, []
    try:
        with (args.out / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
            for k in range(args.rollouts):
                env.rng = np.random.default_rng(scene_seed)
                obs = env.reset()
                strategy_seed = int(strategy_rng.integers(0, 2**63 - 1))
                kwargs = dict(zip(("mode", "route"), combos[k % len(combos)])) if combos else {}
                expert = Expert(env, noise=cfg.get("noise", 0.0), rng=np.random.default_rng(strategy_seed),
                                table_top=TABLE_TOP, min_grasp_z=MIN_GRASP_Z, **kwargs)
                data, graphs, meta = collect_episode(env, obs, expert, cfg["max_nodes"], cfg["image_mode"],
                                                     cfg["cameras"], cfg["image_size"])
                if initial is None:
                    initial = (data["nodes"][0].copy(), data["edges"][0].copy())
                elif not (np.allclose(initial[0], data["nodes"][0], rtol=0, atol=1e-6)
                          and np.allclose(initial[1], data["edges"][0], rtol=0, atol=1e-6)):
                    raise RuntimeError("reset did not reproduce the new scene's initial state")
                stem = f"attempt_{k:03d}"
                npz, graph_path = folder / f"{stem}.npz", folder / f"{stem}_graphs.json"
                meta.update({"scene_id": scene_id, "scenario": name, "instruction": env.sc.instruction,
                             "scene_seed": scene_seed, "strategy_seed": strategy_seed, "attempt": k,
                             "novel_scene": True, "layout": args.layout, "npz": str(npz.relative_to(args.out)),
                             "graphs": str(graph_path.relative_to(args.out))})
                np.savez_compressed(npz, **data)
                write_json(graph_path, graphs)
                manifest.write(json.dumps(meta, default=jsonable) + "\n")
                outcomes.append(meta["success"])
                print(f"  rollout {k + 1:2d}: {meta['mode']:13s} {meta['route']:6s} retry={meta['retry']!s:5s} "
                      f"{'success' if meta['success'] else 'fail   '} ({meta['end_reason']}, "
                      f"{meta['num_actions']} steps)", flush=True)
    finally:
        env.close()
    n_ok = sum(outcomes)
    write_json(args.out / "summary.json", {"episodes": len(outcomes), "successful": n_ok,
                                           "failed": len(outcomes) - n_ok, "scene_seed": scene_seed})
    print(f"{n_ok}/{len(outcomes)} succeeded -> {args.out}")
    if n_ok in (0, len(outcomes)):
        print("warning: all rollouts had the same outcome; try another --seed or --strategy cycle")


if __name__ == "__main__":
    main()
