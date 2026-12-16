"""
Build the episode sets of the memory-novelty experiment (needs MuJoCo)

    python collect_memory_novelty_data.py                 # everything in configs/memory_novelty.yaml
    python collect_memory_novelty_data.py --only very_ood # just these conditions

Two sources, both real MuJoCo episodes:
    existing demos   base_train, novel_fewshot and novel_full, replayed to recover the per-step scene graphs and
                     contacts that the demo files do not contain; replays that do not match the recording are dropped
    new episodes     the current expert on new scenes: familiar ones, and varied copies that change one factor
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from novelty.conditions import BASE, CONDITIONS, record_condition, replay_demo, scene_indices
from novelty.episodes import save_set

FEWSHOT = {"demo_cylinder": "novel_cylinder", "demo_goal_color": "novel_goal_color", "demo_heavy": "novel_heavy",
           "demo_small": "novel_small", "demo_slippery": "novel_slippery", "demo_clutter": "novel_clutter"}
CURRENT_GRIPPER = {"novel_small"}       # recorded after the gripper's lowest position was raised; the rest before


def _run(job):
    kind, args = job
    return replay_demo(*args) if kind == "replay" else record_condition(*args)


def demo_groups(files):
    """Groups demos that share a layout (the red and blue sets do), so that a scene never spans two splits."""
    groups = defaultdict(list)
    for f in files:
        with open(f[:-4] + "_graph.json") as fh:
            nodes = json.load(fh)["nodes"]
        target = next(n for n in nodes if n.get("is_target"))["pos"][:2]
        goal = next(n for n in nodes if n["id"] == "goal_pad")["pos"][:2]
        groups[tuple(np.round([*target, *goal], 3))].append(f)
    return [groups[k] for k in sorted(groups)]


def demos(folder):
    files = sorted(glob.glob(f"{folder}/ep*.npz"))
    if not files:
        raise SystemExit(f"no demos in {folder}; README.md has the command that records them")
    return files


def plan(cfg):
    """{set name: [job, ...]}; a set name is <condition>/<split>."""
    d, sets = cfg["data"], {}
    rng = np.random.default_rng(d["seed"])

    groups = demo_groups([f for s in BASE for f in demos(f"data/base_train/{s}")])
    order, start = rng.permutation(len(groups)), 0
    for j, (split, share) in enumerate(d["demo_split"].items()):
        end = len(groups) if j == len(d["demo_split"]) - 1 else start + round(share * len(groups))
        files = [f for g in order[start:end] for f in groups[g]]
        sets[f"familiar_demos/{split}"] = [("replay", (f, "familiar", True)) for f in files]
        start = end
    for name, folder in FEWSHOT.items():
        files = demos(f"data/novel_fewshot/{folder}")
        sets[f"{name}/test"] = [("replay", (f, name, folder not in CURRENT_GRIPPER)) for f in files]
    swapped, start = demos("data/novel_full/novel_scene_swapped"), 0
    for split, n in d["swapped_split"].items():
        sets[f"scene_swapped/{split}"] = [("replay", (f, "scene_swapped", False)) for f in swapped[start:start + n]]
        start += n

    for split, n in d["familiar_scenes"].items():
        sets[f"familiar/{split}"] = [("record", ("familiar", split, i)) for i in range(n)]
    sets["familiar_rerun/test"] = [("record", ("familiar", "train", i, 1)) for i in range(d["varied_scenes"]["test"])]
    for name in CONDITIONS:
        if name != "familiar":
            for split, n in d["varied_scenes"].items():
                sets[f"{name}/{split}"] = [("record", (name, split, i)) for i in scene_indices(name, n)]
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/memory_novelty.yaml")
    ap.add_argument("--only", nargs="*", help="restrict to these conditions")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out, report = Path(cfg["paths"]["data"]), {}
    if (out / "collection_report.json").exists():
        report = json.loads((out / "collection_report.json").read_text())

    with Pool(args.workers) as pool:
        for name, jobs in plan(cfg).items():
            if args.only and name.split("/")[0] not in args.only:
                continue
            episodes = pool.map(_run, jobs, chunksize=4)
            kept = [e for e in episodes if e[2].get("faithful", True)]
            entry = {"recorded": len(episodes), "kept": len(kept), "steps": sum(e[2]["length"] for e in kept),
                     "scenes": len({e[2]["scene_id"] for e in kept}), "success": sum(e[2]["success"] for e in kept),
                     "end_reasons": dict(Counter(e[2]["end_reason"] for e in kept)),
                     "max_length": max((e[2]["length"] for e in kept), default=0)}
            if jobs and jobs[0][0] == "replay" and kept:
                entry["grip_error_mm_max"] = max(e[2]["grip_error_mm"] for e in kept)
                entry["finger_error_mm_max"] = max(e[2]["finger_error_mm"] for e in kept)
            if kept:
                save_set(out / f"{name}.npz", kept)
            report[name] = entry
            print(f"{name:28s} kept {entry['kept']:3d}/{entry['recorded']:3d}  scenes {entry['scenes']:3d}  "
                  f"steps {entry['steps']:6d}  longest {entry['max_length']:3d}  success {entry['success']:3d}"
                  + (f"  replay error {entry['grip_error_mm_max']:.2f} mm" if "grip_error_mm_max" in entry else ""), flush=True)
    (out / "collection_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
