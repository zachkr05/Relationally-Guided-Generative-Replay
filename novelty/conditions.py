"""Evaluation conditions of the memory-novelty experiment, and how to record an episode of each (needs MuJoCo).

Every episode is a MuJoCo rollout recorded with data_generator.collect_episode. A varied episode reuses the
scene and the strategy of a familiar episode (its twin) and changes one factor, so the pair differs only in
that factor and in what physically follows from it.
"""
from __future__ import annotations

import contextlib
import json

import mujoco
import numpy as np

import pick_place_env
from data_generator import RELATIONS, collect_episode
from expert import StochasticExpert
from novelty.episodes import (CONTACTS_PER_NODE, EDGE_RELATIONS, FIRST_DISTRACTOR, GOAL, GRASPED, LEFT,
                              OTHER_OBJECT, RIGHT, TARGET, rebuild_edges)
from pick_place_env import FULL_REGION, GOAL_REGION, MIN_GRASP_Z, OBJ_REGION, SCENARIOS, TABLE_TOP, PickPlaceEnv
from schemas import ObjSpec, Scenario

BASE = ("base_red_cube", "base_blue_cube", "base_red_with_distractor")
MAX_NODES = 7           # same as data_generator's default
MAX_STEPS = 500         # control steps; the tokenizer accepts 512 observations
NOISE = 0.1             # action noise used for the repo's demos
SPLITS = {"train": 1, "val": 2, "cal": 3, "test": 4, "support": 5}     # first entry of every scene seed
EMPTY_CLOSE = 0.032     # finger position (m) the gripper only passes when nothing is between the fingers
SLOW = (0.35, 0.50)     # speeds of the slow condition; the expert normally uses 0.6 to 1.0


# Environment with a chosen layout
class FixedSceneEnv(PickPlaceEnv):
    """PickPlaceEnv that resets to a given layout instead of sampling one."""

    def __init__(self, scenario, layout):
        super().__init__(scenario, max_steps=MAX_STEPS)
        self.fixed_layout = layout

    def reset(self):
        sample = pick_place_env._sample_layout
        pick_place_env._sample_layout = lambda sc, rng: self.fixed_layout
        try:
            super().reset()
        finally:
            pick_place_env._sample_layout = sample
        # With MuJoCo's default single contact point a cylinder sinks 5 mm into the table and rocks, which would
        # make its height a give-away. Boxes already have several contact points and are not affected.
        self.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_MULTICCD
        mujoco.mj_resetData(self.model, self.data)
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        return self._obs()


# Experts that change one thing about an otherwise nominal execution
class WrongObjectExpert(StochasticExpert):
    """Does the whole task with the distractor instead of the target."""

    def act(self, obs):
        return super().act({**obs, "target_pos": self.env.obj_pos(self.env.sc.distractors[0].name)})


class SlipExpert(StochasticExpert):
    """The object slides out of the closed fingers part-way through the carry; the expert carries on."""
    slip_at = 0.5           # fraction of the carry
    slipped = False

    def act(self, obs):
        action = super().act(obs)
        m, name = self.env.model, self.env.sc.target.name
        geoms = [self.env.obj_geoms[name], *self.env.finger_geoms]
        if self.phase == "carry" and not self.slipped and self.carry_line is not None:
            p0, p1 = self.carry_line
            done = (np.asarray(obs["grip_pos"])[:2] - p0) @ (p1 - p0) / ((p1 - p0) @ (p1 - p0))
            if done > self.slip_at:
                self.slipped, self.friction = True, m.geom_friction[geoms].copy()
                m.geom_friction[geoms] = 1e-4
        elif self.slipped and self.friction is not None and not self.env.is_grasped(name):
            m.geom_friction[geoms], self.friction = self.friction, None
        return action


class DragExpert(StochasticExpert):
    """Skips the lift, so the object slides along the table to the goal, held or pushed by the fingers."""

    def _advance(self, obs):
        if self.phase == "close":
            self._enter("carry")
        else:
            super()._advance(obs)


class PutBackExpert(StochasticExpert):
    """Lifts the object, puts it back down, then does the whole task: familiar events in a new order."""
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


class ReplayExpert:
    """Feeds recorded actions back to the simulator."""
    failed, phase_name = False, "replay"

    def __init__(self, actions):
        self.actions, self.i, self.done = actions, 0, False

    def act(self, obs):
        if self.i == len(self.actions):
            self.done = True
            return np.zeros(4)
        self.i += 1
        return self.actions[self.i - 1]


# Scenes
def _draw(rng, region):
    return rng.uniform([r[0] for r in region], [r[1] for r in region])


def _gap(p, region):
    return max(region[0][0] - p[0], p[0] - region[0][1], region[1][0] - p[1], p[1] - region[1][1])


def _away(p, others, min_dist=0.08):
    return all(np.linalg.norm(p - q) > min_dist for q in others)


def base_scene(split, i):
    """Scene i of a split: a base scenario with a layout drawn exactly as PickPlaceEnv draws it."""
    sc = SCENARIOS[BASE[i % 3]]
    return sc, pick_place_env._sample_layout(sc, np.random.default_rng([SPLITS[split], i, 0]))


def _outside(rng, region, others, directions, reach=(0.03, 0.10)):
    """A point beyond one side of a region, 3 to 10 cm outside it."""
    while True:
        p, d = _draw(rng, region), directions[rng.integers(len(directions))]
        axis = 0 if d[0] else 1
        p[axis] = region[axis][1 if d[axis] > 0 else 0] + d[axis] * rng.uniform(*reach)
        if _away(p, others):
            return p


# Conditions: (scenario, layout, rng) -> keyword arguments for record()
def _object_position(sc, layout, rng):
    others = [layout["goal"], *layout["distractors"]]
    return dict(layout={**layout, "target": _outside(rng, OBJ_REGION, others, [(-1, 0), (1, 0), (0, -1)])})


def _goal_position(sc, layout, rng):
    others = [layout["target"], *layout["distractors"]]
    return dict(layout={**layout, "goal": _outside(rng, GOAL_REGION, others, [(-1, 0), (1, 0), (0, 1)])})


def _slow_motion(sc, layout, rng):
    def adjust(expert):
        expert.speeds = {p: SLOW[0] + (s - 0.6) / 0.4 * (SLOW[1] - SLOW[0]) for p, s in expert.speeds.items()}
        expert.PHASE_TIMEOUT = 400
    return dict(adjust=adjust)


def _more_objects(sc, layout, rng):
    blue = [ObjSpec(name=f"blue_obj_{n}", color="blue") for n in range(3)]
    placed = [layout["goal"], layout["target"]]
    while len(placed) < 5:
        p = _draw(rng, FULL_REGION)
        if _away(p, placed):
            placed.append(p)
    return dict(scenario=Scenario("more_objects", sc.target, distractors=blue),
                layout={**layout, "distractors": placed[2:]})


def _very_ood(sc, layout, rng):
    target = ObjSpec("yellow_obj", shape="cylinder", color="yellow")
    return dict(scenario=Scenario("very_ood", target, goal_color="purple"), layout=layout)


def _stacked(sc, layout, rng):
    """The target starts on top of the distractor, at the spot where its twin starts on the table."""
    spot = layout["target"]

    def setup(env):
        d, m = env.data, env.model
        adr = m.jnt_qposadr[m.body_jntadr[env.obj_bodies[sc.target.name]]]
        d.qpos[adr:adr + 7] = [*spot, TABLE_TOP + 2 * sc.distractors[0].size + sc.target.size + 0.001, 1, 0, 0, 0]
        d.qvel[:] = 0
        for _ in range(100):
            mujoco.mj_step(m, d)
    return dict(layout={**layout, "target": layout["distractors"][0], "distractors": [spot]}, setup=setup)


def _goal_occupied(sc, layout, rng):
    return dict(layout={**layout, "distractors": [layout["goal"]]})


def wrong_object_layout(layout, rng):
    """Moves the distractor into the target's usual region, so picking it up is not also a new location."""
    while True:
        p = _draw(rng, OBJ_REGION)
        if _away(p, [layout["goal"], layout["target"]]):
            return {**layout, "distractors": [p]}


CONDITIONS = {
    "familiar": ("any", lambda sc, layout, rng: {}),
    "object_position": ("any", _object_position),
    "goal_position": ("any", _goal_position),
    "slow_motion": ("any", _slow_motion),
    "more_objects": ("red", _more_objects),
    "very_ood": ("plain", _very_ood),
    "stacked": ("distractor", _stacked),
    "goal_occupied": ("distractor", _goal_occupied),
    "wrong_object_twin": ("distractor", lambda sc, layout, rng: dict(layout=wrong_object_layout(layout, rng))),
    "wrong_object": ("distractor", lambda sc, layout, rng: dict(layout=wrong_object_layout(layout, rng),
                                                                 expert=WrongObjectExpert)),
    "grasp_failure": ("any", lambda sc, layout, rng: dict(mode="offset_grasp")),
    "repeated_grasp": ("any", lambda sc, layout, rng: dict(mode="offset_grasp", retry=True)),
    "object_slip": ("any", lambda sc, layout, rng: dict(expert=SlipExpert,
                                                         adjust=lambda e, f=rng.uniform(0.3, 0.7): setattr(e, "slip_at", f))),
    "dragged": ("any", lambda sc, layout, rng: dict(expert=DragExpert)),
    "put_back_first": ("any", lambda sc, layout, rng: dict(expert=PutBackExpert)),
}
SCENE_KINDS = {"any": (0, 1, 2), "red": (0,), "plain": (0, 1), "distractor": (2,)}     # scene index modulo 3


def scene_indices(condition, n):
    """The first n scenes of a split that a condition can use."""
    kinds, out, i = SCENE_KINDS[CONDITIONS[condition][0]], [], 0
    while len(out) < n:
        if i % 3 in kinds:
            out.append(i)
        i += 1
    return out


# Recording
def _pack(arrays, meta, condition):
    """data_generator arrays -> what novelty.episodes stores, plus where the condition's factor is present."""
    rel = arrays["edges"][..., EDGE_RELATIONS].astype(np.uint8)
    mask = arrays["node_mask"][0]
    if not np.array_equal(rebuild_edges(arrays["nodes"], rel, arrays["node_mask"]), arrays["edges"]):
        raise RuntimeError("edge features are not a function of node positions and relations")
    phases = meta["action_phases"] + meta["action_phases"][-1:]         # the last observation has no action
    factor, onset = find_factor(condition, arrays, np.array(phases))
    packed = {"state": arrays["state"], "nodes": arrays["nodes"], "relations": rel,
              "contacts": arrays["contacts"].astype(np.uint8), "prev_action": arrays["prev_action"],
              "reward": arrays["reward"], "factor": factor.astype(np.uint8), "phase": np.array(phases, dtype="U10")}
    return packed, mask, {"condition": condition, "length": len(arrays["state"]), "success": bool(meta["success"]),
                          "end_reason": meta["end_reason"], "onset": onset}


def find_factor(condition, arrays, phases):
    """(T,) bool: at which steps the condition's defining factor is present or has already happened; first such step.

    Read from simulator state. Used for probe labels and detection latency only, never as a tokenizer input.
    """
    T = len(arrays["state"])
    contact = arrays["contacts"].reshape(T, MAX_NODES, CONTACTS_PER_NODE) > 0
    closed, finger = arrays["state"][:, 4] > 0.5, arrays["state"][:, 3]
    held, other_held = contact[:, TARGET, GRASPED], contact[:, FIRST_DISTRACTOR:, GRASPED].any(1)
    empty = closed & (finger > EMPTY_CLOSE) & ~held & ~other_held
    since = lambda x: np.maximum.accumulate(x)
    event = None                                        # when the factor is first visible, if not factor itself
    if condition == "stacked":
        factor = contact[:, TARGET, OTHER_OBJECT]
    elif condition == "goal_occupied":
        factor = arrays["edges"][:, GOAL, FIRST_DISTRACTOR, EDGE_RELATIONS][:, RELATIONS.index("on")] > 0
    elif condition == "wrong_object":
        factor = other_held
    elif condition == "grasp_failure":
        factor = empty
    elif condition == "repeated_grasp":
        factor, event = since(phases == "reopen"), empty
    elif condition == "object_slip":
        factor = since(since(held) & empty)
    elif condition == "dragged":
        factor = (phases == "carry") & (contact[:, TARGET, LEFT] | contact[:, TARGET, RIGHT])
    elif condition == "put_back_first":
        factor = since(phases == "put_back")
    elif condition in ("familiar", "wrong_object_twin"):
        factor = np.zeros(T, bool)
    else:
        factor = np.ones(T, bool)                       # visible from the first observation
    event = factor if event is None else event
    return factor, int(np.argmax(event)) if event.any() else None


def record(scenario, layout, key, condition, mode="nominal", retry=False, expert=StochasticExpert, setup=None, adjust=None):
    """One rollout. key seeds the strategy and, separately, the action noise, so twins share both."""
    env = FixedSceneEnv(scenario, layout)
    obs = env.reset()
    if setup is not None:
        setup(env)
        obs = env._obs()
    agent = expert(env, noise=NOISE, rng=np.random.default_rng([*key, 1]), table_top=TABLE_TOP,
                   min_grasp_z=MIN_GRASP_Z, mode=mode, route="direct", retry=retry)
    agent.rng = np.random.default_rng([*key, 2])
    if adjust is not None:
        adjust(agent)
    arrays, _, meta = collect_episode(env, obs, agent, MAX_NODES, "none", [], 0)
    return _pack(arrays, meta, condition)


def record_condition(condition, split, i, strategy=None):
    """Episode of a condition on scene i of a split. strategy overrides the strategy seed (for re-runs)."""
    sc, layout = base_scene(split, i)
    key = [SPLITS[split], i] if strategy is None else [SPLITS[split], i, strategy]
    changes = CONDITIONS[condition][1](sc, layout, np.random.default_rng([SPLITS[split], i, 3]))
    changes = {"scenario": sc, "layout": layout, **changes}
    arrays, mask, meta = record(changes.pop("scenario"), changes.pop("layout"), key, condition, **changes)
    meta.update(scene_id=f"{split}/{i:04d}", twin=f"{split}/{i:04d}", source="current expert")
    return arrays, mask, meta


# Existing demos
@contextlib.contextmanager
def original_gripper_floor(enabled):
    """The demos of the first dataset were recorded when the gripper could go 1.2 cm lower (commit e116529)."""
    current = pick_place_env.FINGERTIP_DROP
    if enabled:
        pick_place_env.FINGERTIP_DROP = 0.003
    try:
        yield
    finally:
        pick_place_env.FINGERTIP_DROP = current


def demo_layout(graph):
    nodes = {n["id"]: n for n in graph["nodes"]}
    sc = SCENARIOS[graph["scenario"]]
    xy = lambda name: np.array(nodes[name]["pos"][:2])
    return sc, {"goal": xy("goal_pad"), "target": xy(sc.target.name), "distractors": [xy(d.name) for d in sc.distractors]}


def replay_demo(npz, condition, original_floor):
    """Re-runs a recorded demo to recover the per-step graph and contacts that the demo files do not contain.

    Returns None for the arrays if the replay does not reproduce the recording.
    """
    with open(npz[:-4] + "_graph.json") as f:
        sc, layout = demo_layout(json.load(f))
    demo = np.load(npz)
    with original_gripper_floor(original_floor):
        env = FixedSceneEnv(sc, layout)
        arrays, _, meta = collect_episode(env, env.reset(), ReplayExpert(demo["action"]), MAX_NODES, "none", [], 0)
    packed, mask, meta = _pack(arrays, meta, condition)
    n = min(len(demo["state"]), meta["length"])
    error = np.abs(packed["state"][:n] - demo["state"][:n]).max(0)
    meta.update(scene_id="demo/" + "_".join(f"{v:.3f}" for v in (*layout["target"], *layout["goal"])), twin=None,
                source=npz, grip_error_mm=float(1000 * error[:3].max()), finger_error_mm=float(1000 * error[3]))
    meta["faithful"] = bool(meta["success"] and meta["length"] == len(demo["state"]) + 1 and meta["grip_error_mm"] < 1.0)
    return packed, mask, meta
