
"""Generate causal episodic-memory training data for PickPlaceEnv.

Place beside pick_place_env.py and expert.py (StochasticExpert). No changes to
PickPlaceEnv's step/reset API are required.

`action` is the executed command; `action_clean` is the expert's noise-free command
for the same step (identical when --noise 0). meta["strategy"] holds the sampled
strategy plus the carry route actually driven.

Example:
    MUJOCO_GL=egl python data_generator.py --scenarios base --scenes 100 \
        --attempts-per-scene 8 --out data/memory_train

Each episode has L observations and L-1 actions. prev_action[t] is the
command that produced observation t; reward[t] is the reward received then.
An episode is never discarded simply because it failed.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np


CATEGORIES = ("table", "goal", "gripper", "cube", "cylinder")
COLORS = ("red", "green", "blue", "yellow", "purple", "orange", "gray")
RELATIONS = ("on", "supports", "in", "holds", "near", "left_of", "right_of", "contact")
INVERSE = {"on": "supports", "supports": "on", "in": "holds", "holds": "in",
           "near": "near", "left_of": "right_of", "right_of": "left_of",
           "contact": "contact"}
CONTACT_TYPES = ("left_finger", "right_finger", "palm", "table", "other_object", "grasped")
NODE_FEATURES = (
    [f"category_{s}" for s in CATEGORIES]
    + [f"color_{s}" for s in COLORS]
    + ["x", "y", "z", "qw", "qx", "qy", "qz", "half_x", "half_y", "half_z",
       "mass", "friction", "is_target"]
)
EDGE_FEATURES = ["source_dx", "source_dy", "source_dz", "distance"] + list(RELATIONS)
STATE_FEATURES = ["grip_x", "grip_y", "grip_z", "finger_qpos", "grip_cmd"]
ACTION_FEATURES = ["dx", "dy", "dz", "grip_cmd"]


def jsonable(value):
    """Allow numpy values in JSON metadata."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def write_json(path, obj):
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, default=jsonable, separators=(",", ":"))


def one_hot(value, vocabulary):
    return [float(value == v) for v in vocabulary]


class SceneRecorder:
    """Convert the environment's symbolic graph and contacts into dense tensors.

    Node order is stable within an episode: table, goal, gripper, target,
    distractors, then padding. The edge at [i,j] is from source j to receiver i.
    """

    def __init__(self, env, max_nodes):
        self.env = env
        self.max_nodes = max_nodes
        self.object_ids = [s.name for s in env.obj_specs]
        self.ids = ["table", "goal_pad", "gripper"] + self.object_ids
        if len(set(self.ids)) != len(self.ids) or len(self.ids) > max_nodes:
            raise ValueError("Duplicate node IDs or too few --max-nodes")
        self.index = {name: i for i, name in enumerate(self.ids)}
        self.specs = {s.name: s for s in env.obj_specs}
        m = env.model
        self.geom = {n: m.geom(n).id for n in
                     ("table", "goal_pad", "left_pad", "right_pad", "palm")}
        self.hand = m.body("hand").id
        self.geom_entity = {self.geom["table"]: "table", self.geom["goal_pad"]: "goal_pad"}
        self.geom_entity.update({self.geom[n]: "gripper" for n in ("left_pad", "right_pad", "palm")})
        self.geom_entity.update({g: name for name, g in env.obj_geoms.items()})
        self.object_by_geom = {g: name for name, g in env.obj_geoms.items()}
        self.node_mask = np.arange(max_nodes) < len(self.ids)
        self.edge_mask = self.node_mask[:, None] & self.node_mask[None, :]
        np.fill_diagonal(self.edge_mask, False)

    def capture(self, obs):
        env, m, d = self.env, self.env.model, self.env.data
        graph = env.scene_graph()
        graph["nodes"].append({"id": "gripper", "category": "gripper"})
        raw_nodes = {n["id"]: n for n in graph["nodes"]}
        nodes = np.zeros((self.max_nodes, len(NODE_FEATURES)), np.float32)
        positions = np.zeros((self.max_nodes, 3), np.float32)
        for name, i in self.index.items():
            n = raw_nodes[name]
            quat = [1., 0., 0., 0.]
            half = [0., 0., 0.]
            if name == "gripper":
                pos = obs["grip_pos"]
                quat = d.xquat[self.hand]
            elif name in self.specs:
                pose = obs["object_poses"][name]
                pos, quat = pose[:3], pose[3:7]
                half = [self.specs[name].size] * 3
            else:
                gid = self.geom[name]
                pos = d.geom_xpos[gid]
                half = m.geom_size[gid].copy()
                if name == "goal_pad":  # cylinder: radius, half-height
                    half = [half[0], half[0], half[1]]
            n["pos"] = np.asarray(pos).tolist()
            n["quat_wxyz"] = np.asarray(quat).tolist()
            n["half_extents"] = np.asarray(half).tolist()
            positions[i] = pos
            nodes[i] = (
                one_hot(n["category"], CATEGORIES) + one_hot(n.get("color"), COLORS)
                + list(pos) + list(quat) + list(half)
                + [n.get("mass", 0.), n.get("friction", 0.), float(n.get("is_target", False))]
            )
        # Receiver i, sender j: relative position p_j - p_i.
        delta = positions[None, :, :] - positions[:, None, :]
        edges = np.zeros((self.max_nodes, self.max_nodes, len(EDGE_FEATURES)), np.float32)
        edges[..., :3] = delta
        edges[..., 3] = np.linalg.norm(delta, axis=-1)

        def relation(source, rel, target):
            if source not in self.index or target not in self.index or rel not in RELATIONS:
                return
            i, j = self.index[target], self.index[source]
            edges[i, j, 4 + RELATIONS.index(rel)] = 1.
            edges[j, i, 4 + RELATIONS.index(INVERSE[rel])] = 1.

        for source, rel, target in graph["edges"]:
            relation(source, rel, target)

        contact = np.zeros((self.max_nodes, len(CONTACT_TYPES)), np.float32)
        contact_pairs = set()
        kinds = {self.geom["left_pad"]: 0, self.geom["right_pad"]: 1,
                 self.geom["palm"]: 2, self.geom["table"]: 3}
        for c in d.contact[:d.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            ea, eb = self.geom_entity.get(a), self.geom_entity.get(b)
            if ea is not None and eb is not None and ea != eb:
                relation(ea, "contact", eb)
                contact_pairs.add(tuple(sorted((ea, eb))))
            for obj_geom, other in ((a, b), (b, a)):
                name = self.object_by_geom.get(obj_geom)
                if name is not None:
                    kind = kinds.get(other)
                    if kind is None and other in self.object_by_geom and other != obj_geom:
                        kind = 4
                    if kind is not None:
                        contact[self.index[name], kind] = 1.
        for name in self.object_ids:
            contact[self.index[name], 5] = float(env.is_grasped(name))
        graph["contact_pairs"] = sorted(contact_pairs)
        edges[~self.edge_mask] = 0.
        return nodes, edges, contact.reshape(-1), graph


def collect_episode(env, obs, expert, max_nodes, image_mode, cameras, image_size):
    recorder = SceneRecorder(env, max_nodes)
    arrays = {k: [] for k in ("state", "nodes", "edges", "contacts", "prev_action", "reward", "timestamps")}
    graphs, actions, clean_actions, phases = [], [], [], []
    images = {}
    renderer = None
    start_time = float(env.data.time)

    def record(obs, prev_action, reward):
        nodes, edges, contacts, graph = recorder.capture(obs)
        arrays["state"].append(np.asarray(env.state_vector(obs), np.float32).copy())
        arrays["nodes"].append(nodes)
        arrays["edges"].append(edges)
        arrays["contacts"].append(contacts)
        arrays["prev_action"].append(np.asarray(prev_action, np.float32).copy())
        arrays["reward"].append([reward])
        arrays["timestamps"].append(float(env.data.time) - start_time)
        graphs.append(graph)
        if renderer is not None and (image_mode == "all" or len(graphs) == 1):
            for cam in cameras:
                renderer.update_scene(env.data, camera=cam)
                images.setdefault(cam, []).append(renderer.render().copy())

    try:
        if image_mode != "none":
            import mujoco
            renderer = mujoco.Renderer(env.model, height=image_size, width=image_size)
        record(obs, np.zeros(4, np.float32), 0.)
        done = bool(env.is_success())
        while not done and not expert.done and len(actions) < env.max_steps:
            action = np.asarray(expert.act(obs), dtype=np.float32)
            # StochasticExpert can finish/abort inside act(); do not execute its dummy action.
            if expert.done:
                break
            if action.shape != (4,) or not np.isfinite(action).all():
                raise ValueError("Expert must return a finite [dx,dy,dz,grip] action")
            action = np.clip(action, [-1, -1, -1, 0], [1, 1, 1, 1]).astype(np.float32)
            clean = getattr(expert, "last_clean_action", None)  # read before stepping
            clean = action if clean is None else np.clip(np.asarray(clean, np.float32),
                                                         [-1, -1, -1, 0], [1, 1, 1, 1])
            phase = str(expert.phase_name)
            obs, reward, done, _ = env.step(action)
            actions.append(action.copy())
            clean_actions.append(clean.copy())
            phases.append(phase)
            record(obs, action, float(reward))
        success = bool(env.is_success())
        end_reason = ("success" if success else
                      str(getattr(expert, "failure_reason", None) or "expert_failed") if expert.failed else
                      "expert_finished" if expert.done else
                      "time_limit" if len(actions) >= env.max_steps else "environment_done")
    finally:
        if renderer is not None:
            renderer.close()

    result = {k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()}
    L = len(graphs)
    result["action"] = np.asarray(actions, dtype=np.float32).reshape(-1, 4)
    result["action_clean"] = np.asarray(clean_actions, dtype=np.float32).reshape(-1, 4)
    result["node_mask"] = np.broadcast_to(recorder.node_mask, (L, max_nodes)).copy()
    result["edge_mask"] = np.broadcast_to(recorder.edge_mask, (L, max_nodes, max_nodes)).copy()
    result["step_index"] = np.arange(L, dtype=np.int32)
    result["terminal"] = np.zeros(L, dtype=bool)
    result["terminal"][-1] = True
    # Outcome is observed only at termination; never broadcast final success backwards.
    result["outcome"] = np.zeros((L, 2), dtype=np.float32)
    result["outcome"][-1] = [1., float(success)]
    result["success"] = np.asarray(success)
    for cam, frames in images.items():
        result[f"initial_image_{cam}"] = np.asarray(frames[0], dtype=np.uint8)
        if image_mode == "all":
            result[f"image_{cam}"] = np.asarray(frames, dtype=np.uint8)
    meta = {"success": success, "end_reason": end_reason, "end_phase": str(expert.phase_name),
            "num_actions": len(actions), "num_observations": L,
            "node_ids": recorder.ids, "action_phases": phases,
            "mode": str(getattr(expert, "mode", "unknown")),
            "route": str(getattr(expert, "route", "unknown")),
            "retry": bool(getattr(expert, "retry", False)),
            "retries": int(getattr(expert, "retries", 0))}
    if hasattr(expert, "strategy"):
        meta["strategy"] = expert.strategy()  # sampled latents + realized carry route
    return result, graphs, meta


def select_scenarios(selection, scenarios):
    if selection == "base":
        names = [s for s in scenarios if s.startswith("base_")]
    elif selection == "novel":
        names = [s for s in scenarios if s.startswith("novel_")]
    elif selection == "all":
        names = list(scenarios)
    else:
        names = list(dict.fromkeys(s.strip() for s in selection.split(",") if s.strip()))
    if not names or any(s not in scenarios for s in names):
        raise ValueError(f"Unknown or empty scenario selection: {selection}. Choices: {list(scenarios)}")
    return names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenarios", default="base", help="base, novel, all, or comma-separated names")
    p.add_argument("--scenes", type=int, default=100, help="Initial scenes per scenario")
    p.add_argument("--attempts-per-scene", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("data/memory_train"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=400, help="Max executed control actions")
    p.add_argument("--max-nodes", type=int, default=None, help="Defaults to largest predefined scenario, including gripper")
    p.add_argument("--image-mode", choices=("initial", "all", "none"), default="initial")
    p.add_argument("--cameras", nargs="+", default=["front"],
                   help="front shows target, goal and gripper; wrist is an eye-in-hand view")
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--noise", type=float, default=0.)
    p.add_argument("--strategy", choices=("sample", "cycle"), default="sample",
                   help="Sample strategies or cycle through mode/route combinations")
    p.add_argument("--paired-style", action="store_true",
                   help="With --strategy cycle: reuse one strategy seed per scene, so attempts in a "
                        "scene differ only in mode/route (counterfactual twins)")
    p.add_argument("--expert-module", default="expert")
    p.add_argument("--expert-class", default="StochasticExpert")
    args = p.parse_args()
    if min(args.scenes, args.attempts_per_scene, args.max_steps, args.image_size) < 1 or args.seed < 0 or args.noise < 0:
        p.error("Counts must be positive; seed and noise must be nonnegative")
    if args.paired_style and args.strategy != "cycle":
        p.error("--paired-style needs --strategy cycle (otherwise every attempt would be identical)")

    from pick_place_env import PickPlaceEnv, SCENARIOS, TABLE_TOP, MIN_GRASP_Z
    Expert = getattr(importlib.import_module(args.expert_module), args.expert_class)
    names = select_scenarios(args.scenarios, SCENARIOS)
    max_nodes = args.max_nodes if args.max_nodes is not None else max(4 + len(s.distractors) for s in SCENARIOS.values())
    if max_nodes < max(4 + len(SCENARIOS[name].distractors) for name in names):
        p.error("--max-nodes too small for selected scenarios")
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f"Output directory is not empty: {args.out}. Use a new --out directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["out"] = str(args.out)
    config.update({"scenario_names": names, "max_nodes": max_nodes,
                   "node_features": NODE_FEATURES, "edge_features": EDGE_FEATURES,
                   "contact_types_per_node": CONTACT_TYPES, "state_features": STATE_FEATURES,
                   "action_features": ACTION_FEATURES, "outcome_features": ["terminal", "terminal_success"],
                   "edge_convention": "edges[t,i,j]: j -> i",
                   "alignment": "L observations; action[t] leads from state[t] to state[t+1]; prev_action[0]=0",
                   "action_clean": "noise-free expert command for the same step as action[t]",
                   "timestamps_unit": "seconds since episode reset (after settling)",
                   "reward_dim": 1, "reward_plus_outcome_dim": 3,
                   "node_dim": len(NODE_FEATURES), "edge_dim": len(EDGE_FEATURES),
                   "contact_dim": max_nodes * len(CONTACT_TYPES), "state_dim": 5, "action_dim": 4})
    write_json(args.out / "dataset_config.json", config)
    combos = [(mode, route) for mode in Expert.MODES for route in Expert.ROUTES] if args.strategy == "cycle" else []
    # Independent scene and strategy RNGs. Reusing the scene seed restores the same initial scene.
    master = np.random.default_rng(args.seed)
    total, successes = 0, 0
    counts = {}
    with (args.out / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for name in names:
            env = PickPlaceEnv(name, seed=args.seed, render=False, max_steps=args.max_steps)
            n_ok = 0
            try:
                for scene_idx in range(args.scenes):
                    scene_seed = int(master.integers(0, 2**63 - 1))
                    scene_strategy_seed = int(master.integers(0, 2**63 - 1)) if args.paired_style else None
                    scene_id = f"{name}/scene_{scene_idx:06d}"
                    folder = args.out / scene_id
                    folder.mkdir(parents=True, exist_ok=True)
                    initial_nodes = None
                    initial_edges = None
                    for attempt in range(args.attempts_per_scene):
                        env.rng = np.random.default_rng(scene_seed)
                        obs = env.reset()
                        strategy_seed = (scene_strategy_seed if args.paired_style
                                         else int(master.integers(0, 2**63 - 1)))
                        kwargs = {}
                        if combos:
                            kwargs["mode"], kwargs["route"] = combos[(scene_idx * args.attempts_per_scene + attempt) % len(combos)]
                        expert = Expert(env, noise=args.noise, rng=np.random.default_rng(strategy_seed),
                                        table_top=TABLE_TOP, min_grasp_z=MIN_GRASP_Z, **kwargs)
                        data, graphs, meta = collect_episode(env, obs, expert, max_nodes,
                                                             args.image_mode, args.cameras, args.image_size)
                        if initial_nodes is None:
                            initial_nodes, initial_edges = data["nodes"][0].copy(), data["edges"][0].copy()
                        elif not (np.allclose(initial_nodes, data["nodes"][0], rtol=0, atol=1e-6)
                                  and np.allclose(initial_edges, data["edges"][0], rtol=0, atol=1e-6)):
                            raise RuntimeError(f"Reset did not reproduce initial graph for {scene_id}")
                        stem = f"attempt_{attempt:03d}"
                        npz = folder / f"{stem}.npz"
                        graph_path = folder / f"{stem}_graphs.json"
                        meta.update({"scene_id": scene_id, "scenario": name,
                                     "instruction": env.sc.instruction, "scene_seed": scene_seed,
                                     "strategy_seed": strategy_seed, "attempt": attempt,
                                     "npz": str(npz.relative_to(args.out)),
                                     "graphs": str(graph_path.relative_to(args.out))})
                        np.savez_compressed(npz, **data)
                        write_json(graph_path, graphs)
                        manifest.write(json.dumps(meta, default=jsonable) + "\n")
                        manifest.flush()
                        total += 1
                        successes += int(meta["success"])
                        n_ok += int(meta["success"])
                        counts[meta["end_reason"]] = counts.get(meta["end_reason"], 0) + 1
                    print(f"{name}: scene {scene_idx + 1}/{args.scenes}, "
                          f"{n_ok}/{(scene_idx + 1) * args.attempts_per_scene} successes", flush=True)
            finally:
                env.close()
    summary = {"episodes": total, "successful": successes, "failed": total - successes,
               "end_reasons": counts}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
