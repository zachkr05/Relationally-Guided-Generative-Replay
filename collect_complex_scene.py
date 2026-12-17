"""Collect expert rollouts on one scene of a complex scenario (complex_scenarios.py).

Same output as collect_novel_scene.py (the training-data format, one scene, every rollout from the
same start), so train_continual.py, sample_memories.py and score_complex.py read it unchanged. Image
and node settings are copied from the data the models were trained on.

    MUJOCO_GL=egl python collect_complex_scene.py --train-data data/memory_train \
        --scenario goal_occupied --rollouts 10 --seed 1 --out data/complex/goal_occupied_a

Another --seed gives another layout of the same scenario: train on one, test on the other.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from complex_scenarios import MAX_STEPS, TASKS, ComplexEnv, ComplexExpert
from data_generator import collect_episode, jsonable, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-data", type=Path, required=True,
                    help="dataset the tokenizer and diffusion model were trained on (only its dataset_config.json)")
    ap.add_argument("--scenario", required=True, choices=list(TASKS))
    ap.add_argument("--rollouts", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1, help="layout and strategies")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = json.loads((args.train_data / "dataset_config.json").read_text())
    if 3 + 1 + len(TASKS[args.scenario].scenario.distractors) > cfg["max_nodes"]:
        ap.error(f"the models were trained with {cfg['max_nodes']} node slots, too few for {args.scenario}")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error(f"output directory is not empty: {args.out}")

    scene_seed = [list(TASKS).index(args.scenario), args.seed]
    scene_id = f"{args.scenario}/complex_{args.seed}"
    folder = args.out / scene_id
    folder.mkdir(parents=True, exist_ok=True)
    out_cfg = dict(cfg)
    for key in ("layout", "nearest_training_layout_cm"):         # only meaningful for the source's own scene
        out_cfg.pop(key, None)
    out_cfg.update(out=str(args.out), scenario_names=[args.scenario], scenes=1, attempts_per_scene=args.rollouts,
                   seed=args.seed, max_steps=MAX_STEPS, novel_scene=True, scene_seed=scene_seed,
                   expert_module="complex_scenarios", expert_class="ComplexExpert",
                   scenario_in_training=False, source_training_data=str(args.train_data))
    write_json(args.out / "dataset_config.json", out_cfg)

    env, start, solved, steps = ComplexEnv(args.scenario), None, [], []
    try:
        with (args.out / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
            for k in range(args.rollouts):
                env.rng = np.random.default_rng(scene_seed)
                obs = env.reset()
                expert = ComplexExpert(env, noise=cfg.get("noise", 0.0), rng=np.random.default_rng(scene_seed + [k]))
                data, graphs, meta = collect_episode(env, obs, expert, cfg["max_nodes"], cfg["image_mode"],
                                                     cfg["cameras"], cfg["image_size"])
                if start is None:
                    start = data["nodes"][0].copy()
                elif not np.allclose(start, data["nodes"][0], rtol=0, atol=1e-6):
                    raise RuntimeError("reset did not reproduce the scene's initial state")
                npz, graph_path = folder / f"attempt_{k:03d}.npz", folder / f"attempt_{k:03d}_graphs.json"
                meta.update({"scene_id": scene_id, "scenario": args.scenario, "instruction": graphs[0]["instruction"],
                             "scene_seed": scene_seed, "attempt": k, "novel_scene": True, "parts": env.parts(),
                             "npz": str(npz.relative_to(args.out)), "graphs": str(graph_path.relative_to(args.out))})
                np.savez_compressed(npz, **data)
                write_json(graph_path, graphs)
                manifest.write(json.dumps(meta, default=jsonable) + "\n")
                solved.append(meta["success"])
                steps.append(meta["num_observations"])
                print(f"  rollout {k + 1:2d}: {meta['mode']:13s} {meta['route']:6s} "
                      f"{'success' if meta['success'] else 'fail   '} ({meta['end_reason']}, {steps[-1]} steps)",
                      flush=True)
    finally:
        env.close()
    write_json(args.out / "summary.json", {"episodes": len(solved), "successful": sum(solved),
                                           "failed": len(solved) - sum(solved), "scene_seed": scene_seed})
    print(f"{scene_id}: {sum(solved)}/{len(solved)} succeeded, {min(steps)}-{max(steps)} steps -> {args.out}")
    if sum(solved) in (0, len(solved)):
        print("warning: all rollouts had the same outcome; try another --seed")


if __name__ == "__main__":
    main()
