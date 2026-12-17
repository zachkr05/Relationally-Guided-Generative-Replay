"""Record the fresh episodes score_geodesic_ood.py needs: familiar splits and unfamiliar conditions.

Every scene is one layout seed with one rollout. Familiar scenes come from the scenarios, regions and expert of the
training data, with layout seeds that occur nowhere in it:

  familiar_val    stops the surface fit and sets the covariance bandwidth
  familiar_bank   reference bank: starting points and local scales
  familiar_cal    alarm thresholds
  familiar_test   the controls every condition is compared with

Unfamiliar conditions:

  new_position    cube or pad 3 to 10 cm outside its training region; the task is unchanged
  swapped         cube and pad trade sides, as in data/novel_scene_swapped
  swapped_clutter, keep_out, goal_occupied, target_buried, stack_two, clear_both    (complex_scenarios.py)
  put_back        lifts the cube, puts it back, then does the task
  slip            the cube slides out of the closed fingers during the carry

put_back and slip are twins of familiar_test episodes: same scene and same strategy, identical until they diverge.
Twins share a group id, and score_geodesic_ood.py resamples by group.

    python collect_ood_episodes.py --train-data data/memory_train --out data/ood
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import pick_place_env
from complex_scenarios import TASKS, ComplexEnv, ComplexExpert
from data_generator import collect_episode, jsonable, write_json
from expert import StochasticExpert
from pick_place_env import GOAL_REGION, MIN_GRASP_Z, OBJ_REGION, SCENARIOS, TABLE_TOP, PickPlaceEnv

FAMILIAR = {"familiar_val": 120, "familiar_bank": 200, "familiar_cal": 200, "familiar_test": 150}
UNFAMILIAR = ["new_position", "swapped", *TASKS, "put_back", "slip"]
TWINS = ("put_back", "slip")


class PutBackExpert(StochasticExpert):
    """Lifts the cube, puts it back down, then does the whole task."""
    returned = False

    def _waypoint(self, obs):
        if self.phase != "put_back":
            return super()._waypoint(obs)
        if self.anchor is None:
            self.anchor = np.asarray(obs["grip_pos"]).copy()
        return np.r_[self.anchor[:2], self.pick_z + 0.004], 1.0

    def _advance(self, obs):
        if self.phase == "lift" and not self.returned:
            self.returned, self.pick_z = True, self.anchor[2]
            self.speeds["put_back"] = self.speeds["lower"]
            self._enter("put_back")
        elif self.phase == "put_back":
            self._enter("reopen")
        else:
            super()._advance(obs)


class SlipExpert(StochasticExpert):
    """The cube slides out of the closed fingers part-way through the carry; the expert carries on."""
    slip_at, slipped, friction = 0.5, False, None

    def act(self, obs):
        action = super().act(obs)
        m, name = self.env.model, self.env.sc.target.name
        geoms = [self.env.obj_geoms[name], *self.env.finger_geoms]
        if self.phase == "carry" and not self.slipped and self.carry_line is not None:
            p0, p1 = self.carry_line
            if (np.asarray(obs["grip_pos"])[:2] - p0) @ (p1 - p0) / ((p1 - p0) @ (p1 - p0)) > self.slip_at:
                self.slipped, self.friction = True, m.geom_friction[geoms].copy()
                m.geom_friction[geoms] = 1e-4
        elif self.friction is not None and not self.env.is_grasped(name):
            m.geom_friction[geoms], self.friction = self.friction, None
        return action


class LayoutEnv(PickPlaceEnv):
    """PickPlaceEnv whose layout is changed after it was drawn."""

    def __init__(self, scenario, change=None, **kw):
        super().__init__(scenario, **kw)
        self.change = change

    def reset(self):
        sample = pick_place_env._sample_layout
        if self.change is not None:
            pick_place_env._sample_layout = lambda sc, rng: self.change(sample(sc, rng), rng)
        try:
            return super().reset()
        finally:
            pick_place_env._sample_layout = sample


def swap(layout, rng):
    layout["goal"], layout["target"] = layout["target"].copy(), layout["goal"].copy()
    return layout


def move_outside(layout, rng):
    """Moves the cube or the pad 3 to 10 cm beyond one side of its region, clear of everything else."""
    key, region, sides = [("target", OBJ_REGION, [(0, 0), (0, 1), (1, 0)]),
                          ("goal", GOAL_REGION, [(0, 0), (0, 1), (1, 1)])][rng.integers(2)]
    others = [layout["goal" if key == "target" else "target"], *layout["distractors"]]
    while True:
        p = rng.uniform([r[0] for r in region], [r[1] for r in region])
        axis, end = sides[rng.integers(3)]
        p[axis] = region[axis][end] + (1 if end else -1) * rng.uniform(0.03, 0.10)
        if all(np.linalg.norm(p - q) > 0.08 for q in others):
            return {**layout, key: p}


def record(env, expert_class, scene_seed, strategy_seed, cfg, **changes):
    env.rng = np.random.default_rng(scene_seed)
    obs = env.reset()
    expert = expert_class(env, noise=cfg.get("noise", 0.0), rng=np.random.default_rng(strategy_seed),
                          table_top=TABLE_TOP, min_grasp_z=MIN_GRASP_Z)
    for k, v in changes.items():
        setattr(expert, k, v)
    return collect_episode(env, obs, expert, cfg["max_nodes"], "none", [], 0)


def diverges_at(a, b):
    """First observation at which two episodes differ."""
    n = min(len(a["state"]), len(b["state"]))
    same = [np.isclose(a[k][:n], b[k][:n], rtol=0, atol=1e-7).reshape(n, -1).all(1) for k in ("state", "nodes", "contacts")]
    different = ~np.all(same, 0)
    return int(np.argmax(different)) if different.any() else n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-data", type=Path, required=True, help="the data the tokenizer was trained on")
    ap.add_argument("--out", type=Path, default=Path("data/ood"))
    ap.add_argument("--scenes", type=int, default=60, help="scenes per unfamiliar condition")
    ap.add_argument("--familiar-scale", type=float, default=1.0, help=f"multiplies the familiar counts {FAMILIAR}")
    ap.add_argument("--seed", type=int, default=77)
    args = ap.parse_args()
    cfg = json.loads((args.train_data / "dataset_config.json").read_text())
    trained = [json.loads(line) for line in (args.train_data / "manifest.jsonl").open()]
    names = cfg["scenario_names"]
    known = [n for n in UNFAMILIAR if n in names]
    if known:
        ap.error(f"the tokenizer was trained on {known}; these conditions are not unfamiliar to it")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error(f"output directory is not empty: {args.out}")
    used = {r["scene_seed"] for r in trained}                           # no layout of the training data comes back

    def new_seed(rng):
        while True:
            seed = int(rng.integers(0, 2 ** 63 - 1))
            if seed not in used:
                used.add(seed)
                return seed

    def save(condition, jobs):
        """jobs yields (arrays, meta, group); writes one dataset directory in the training-data format."""
        root, n_ok, steps = args.out / condition, 0, []
        root.mkdir(parents=True)
        rows = []
        for i, (data, meta, group) in enumerate(jobs):
            scene_id = f"{meta['scenario']}/{condition}_{i:04d}"
            path = root / f"{i:04d}.npz"
            np.savez_compressed(path, **data)
            rows.append({**meta, "scene_id": scene_id, "group": group, "npz": path.name, "attempt": 0})
            n_ok, steps = n_ok + meta["success"], steps + [meta["num_observations"]]
        with (root / "manifest.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, default=jsonable) + "\n" for r in rows)
        write_json(root / "dataset_config.json", {**cfg, "out": str(root), "image_mode": "none", "seed": args.seed,
                                                  "scenario_names": sorted({r["scenario"] for r in rows}),
                                                  "source_training_data": str(args.train_data)})
        print(f"{condition:16s} {len(rows):4d} scenes, {n_ok / len(rows):4.0%} succeeded, steps median "
              f"{np.median(steps):.0f}, max {max(steps)}", flush=True)
        return rows

    def plain(condition, n, scenarios, change=None):
        rng = np.random.default_rng([args.seed, *condition.encode()])
        for i in range(n):
            name = scenarios[i % len(scenarios)]
            scene_seed, strategy_seed = new_seed(rng), int(rng.integers(0, 2 ** 63 - 1))
            env = LayoutEnv(name, change, max_steps=cfg["max_steps"])
            data, _, meta = record(env, StochasticExpert, scene_seed, strategy_seed, cfg)
            meta.update(scenario=name, scene_seed=scene_seed, strategy_seed=strategy_seed)
            yield data, meta, f"seed/{scene_seed}"

    def complex_scenes(name, n):
        rng = np.random.default_rng([args.seed, *name.encode()])
        env = ComplexEnv(name)
        for _ in range(n):
            scene_seed, strategy_seed = new_seed(rng), int(rng.integers(0, 2 ** 63 - 1))
            data, _, meta = record(env, ComplexExpert, scene_seed, strategy_seed, cfg)
            meta.update(scenario=name, scene_seed=scene_seed, strategy_seed=strategy_seed)
            yield data, meta, f"seed/{scene_seed}"

    def twins(condition, originals, n):
        """Same scene and strategy as a familiar test episode that went through on the first try."""
        rng, done = np.random.default_rng([args.seed, *condition.encode()]), 0
        for row in originals:
            if done == n:
                return
            if not row["success"] or row["retries"] or row["mode"] != "nominal":
                continue
            env = LayoutEnv(row["scenario"], max_steps=cfg["max_steps"])
            expert, changes = (PutBackExpert, {}) if condition == "put_back" else (SlipExpert, {"slip_at": rng.uniform(0.3, 0.7)})
            data, _, meta = record(env, expert, row["scene_seed"], row["strategy_seed"], cfg, **changes)
            with np.load(args.out / "familiar_test" / row["npz"]) as z:
                split = diverges_at(data, z)
            meta.update(scenario=row["scenario"], scene_seed=row["scene_seed"], strategy_seed=row["strategy_seed"],
                        twin=row["scene_id"], diverges_at=split)
            done += 1
            yield data, meta, row["group"]

    for condition, n in FAMILIAR.items():
        rows = save(condition, plain(condition, max(1, round(n * args.familiar_scale)), names))
    for condition in UNFAMILIAR:
        if condition in TWINS:
            save(condition, twins(condition, rows, args.scenes))        # rows: familiar_test, the last one saved above
        elif condition in TASKS:
            save(condition, complex_scenes(condition, args.scenes))
        else:
            # swapped uses the first training scenario, as data/novel_scene_swapped does
            change, scenarios = (swap, names[:1]) if condition == "swapped" else (move_outside, names)
            save(condition, plain(condition, args.scenes, scenarios, change))


if __name__ == "__main__":
    main()
