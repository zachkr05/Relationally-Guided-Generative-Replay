"""

watch the expert just on the base_red_cube task:
python pick_place_env.py --scenario base_red_cube --view



run the expert in 20 episodes, check success rate:
python pick_place_env.py --scenario base_red_cube --episodes 20



get 20 demos from scripted expert (saves robot state, actions, camera images, and scene graph):
python pick_place_env.py --scenario novel_cylinder --collect 20 --render --out data/



Headless rendering: export MUJOCO_GL=egl

"""


import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import mujoco

# fixed description of the world + objects
TABLE_TOP = 0.42
GRIP_OFFSET = 0.065
FINGERTIP_DROP = 0.015                          # fingertips sit this far below the grip site
MIN_GRASP_Z = TABLE_TOP + FINGERTIP_DROP + 0.004  # lowest grip height with the tips clear of the table

COLORS = {
    "red": (0.85, 0.15, 0.15, 1), "green": (0.15, 0.7, 0.2, 1),
    "blue": (0.15, 0.3, 0.85, 1), "yellow": (0.9, 0.8, 0.1, 1),
    "purple": (0.55, 0.2, 0.7, 1), "orange": (0.95, 0.5, 0.1, 1),
    "gray": (0.5, 0.5, 0.5, 1),
}

# Scenario specs
@dataclass
class ObjSpec:
    name: str
    shape: str = "box"      # "box" | "cylinder"
    color: str = "red"
    size: float = 0.02
    mass: float = 0.05
    friction: float = 1.5


@dataclass
class Scenario:
    name: str
    target: ObjSpec
    distractors: list = field(default_factory=list)
    goal_color: str = "green"
    table_friction: float = 1.0

    @property
    def instruction(self):
        t = self.target
        return f"put the {t.color} {'cube' if t.shape == 'box' else 'cylinder'} on the {self.goal_color} pad"


def _cube(color, **kw):
    return ObjSpec(name=f"{color}_obj", color=color, **kw)


# the different task scenarios (including training and test set)
SCENARIOS = {
    # ---- base set: what the policy is pre-trained on ----
    "base_red_cube": Scenario("base_red_cube", _cube("red")),
    "base_blue_cube": Scenario("base_blue_cube", _cube("blue")),
    "base_red_with_distractor": Scenario(
        "base_red_with_distractor", _cube("red"), distractors=[_cube("blue")]),
    # ---- novel set: few-shot adaptation scenarios (same overall setting) ----
    "novel_cylinder": Scenario(
        "novel_cylinder", ObjSpec("yellow_obj", shape="cylinder", color="yellow")),
    "novel_heavy": Scenario("novel_heavy", _cube("red", mass=0.3)),
    "novel_small": Scenario("novel_small", _cube("purple", size=0.014)),
    "novel_slippery": Scenario("novel_slippery", _cube("orange", friction=0.5)),
    "novel_clutter": Scenario(
        "novel_clutter", _cube("red"),
        distractors=[_cube("blue"), _cube("gray"), ObjSpec("yellow_obj", "cylinder", "yellow")]),
    "novel_goal_color": Scenario("novel_goal_color", _cube("blue"), goal_color="purple"),
}


# scene description generation
OBJ_REGION = ((0.32, 0.58), (-0.25, -0.03))     # (x-range, y-range)
GOAL_REGION = ((0.32, 0.58), (0.06, 0.25))
FULL_REGION = ((0.30, 0.60), (-0.28, 0.28))


def _rgba(c):
    return " ".join(f"{v:.3f}" for v in COLORS[c])


def _sample_layout(sc, rng, min_dist=0.08):
    goal = rng.uniform([r[0] for r in GOAL_REGION], [r[1] for r in GOAL_REGION])
    target = rng.uniform([r[0] for r in OBJ_REGION], [r[1] for r in OBJ_REGION])
    placed = [goal, target]
    distractors = []
    for _ in sc.distractors:
        for _ in range(200):
            p = rng.uniform([r[0] for r in FULL_REGION], [r[1] for r in FULL_REGION])
            if all(np.linalg.norm(p - q) > min_dist for q in placed):
                break
        placed.append(p)
        distractors.append(p)
    return {"goal": goal, "target": target, "distractors": distractors}


def _obj_xml(spec, xy):
    if spec.shape == "box":
        size = f"{spec.size} {spec.size} {spec.size}"
    elif spec.shape == "cylinder":
        size = f"{spec.size} {spec.size}"
    else:
        raise ValueError(spec.shape)
    z = TABLE_TOP + spec.size + 0.001
    return f"""
    <body name="{spec.name}" pos="{xy[0]:.4f} {xy[1]:.4f} {z:.4f}">
      <freejoint name="{spec.name}_jnt"/>
      <geom name="{spec.name}_geom" type="{spec.shape}" size="{size}" mass="{spec.mass}"
            rgba="{_rgba(spec.color)}" friction="{spec.friction} 0.005 0.0001" condim="4"/>
    </body>"""


# note: no robot arm, only the gripper (no IK needed); can change this later if needed, done for simplicity
def build_xml(sc, layout):
    hx, hy, hz = 0.45, 0.0, 0.70
    objs = _obj_xml(sc.target, layout["target"])
    for spec, xy in zip(sc.distractors, layout["distractors"]):
        objs += _obj_xml(spec, xy)
    gx, gy = layout["goal"]
    return f"""
<mujoco model="pick_place_{sc.name}">
  <option timestep="0.002" cone="elliptic" impratio="10"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <light pos="0.5 0 2" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <light pos="1.5 1 1.5" dir="-1 -0.6 -1" diffuse="0.3 0.3 0.3"/>
    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.9 0.9 0.9 1"/>
    <geom name="table" type="box" pos="0.45 0 0.4" size="0.35 0.45 0.02"
          rgba="0.6 0.45 0.3 1" friction="{sc.table_friction} 0.005 0.0001"/>
    <geom name="goal_pad" type="cylinder" pos="{gx:.4f} {gy:.4f} {TABLE_TOP + 0.0005:.4f}"
          size="0.05 0.0005" rgba="{_rgba(sc.goal_color)}" contype="0" conaffinity="0"/>

    <camera name="front" pos="1.25 0 0.95" xyaxes="0 1 0 -0.45 0 1"/>
    <camera name="top" pos="0.45 0 1.35" xyaxes="0 -1 0 1 0 0"/>

    <body name="mocap" mocap="true" pos="{hx} {hy} {hz}"/>
    <body name="hand" pos="{hx} {hy} {hz}">
      <freejoint name="hand_jnt"/>
      <geom name="palm" type="box" size="0.02 0.065 0.02" mass="0.5" rgba="0.2 0.2 0.2 1"/>
      <site name="grip" pos="0 0 -{GRIP_OFFSET}" size="0.006" rgba="1 0 0 0.6"/>
      <camera name="wrist" pos="0.06 0 0.01" xyaxes="0 -1 0 0.6 0 0.8"/>
      <body name="left_finger" pos="0 0.05 -0.05">
        <joint name="left_slide" type="slide" axis="0 -1 0" range="0 0.045" damping="2"/>
        <geom name="left_pad" type="box" size="0.012 0.008 0.03" mass="0.05"
              rgba="0.3 0.3 0.3 1" friction="2 0.005 0.0001" condim="4"/>
      </body>
      <body name="right_finger" pos="0 -0.05 -0.05">
        <joint name="right_slide" type="slide" axis="0 1 0" range="0 0.045" damping="2"/>
        <geom name="right_pad" type="box" size="0.012 0.008 0.03" mass="0.05"
              rgba="0.3 0.3 0.3 1" friction="2 0.005 0.0001" condim="4"/>
      </body>
    </body>
{objs}
  </worldbody>
  <equality>
    <weld body1="mocap" body2="hand" solref="0.01 1"/>
    <joint joint1="right_slide" joint2="left_slide"/>
  </equality>
  <actuator>
    <position name="grip_act" joint="left_slide" kp="400" ctrlrange="0 0.045" forcerange="-25 25"/>
  </actuator>
</mujoco>"""


# Environment: includes reset, action, observation
class PickPlaceEnv:
    MAX_DELTA = 0.01   # m per control step
    N_SUBSTEPS = 10    # 0.002 s * 10 = 50 Hz control

    def __init__(self, scenario, seed=0, render=False, img_size=(224, 224),
                 cameras=("front", "wrist"), max_steps=400):
        self.sc = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
        self.rng = np.random.default_rng(seed)
        self.render_enabled = render
        self.img_size = img_size
        self.cameras = cameras
        self.max_steps = max_steps
        self.renderer = None
        self.model = self.data = None

    # lifecycle 
    def reset(self):
        self.layout = _sample_layout(self.sc, self.rng)
        self.model = mujoco.MjModel.from_xml_string(build_xml(self.sc, self.layout))
        self.data = mujoco.MjData(self.model)
        self._ids()
        self.t = 0
        self.grip_cmd = 0.0
        for _ in range(100):  # let objects settle
            mujoco.mj_step(self.model, self.data)
        if self.render_enabled:
            if self.renderer is not None:
                self.renderer.close()
            self.renderer = mujoco.Renderer(self.model, *self.img_size)
        return self._obs()

    def _ids(self):
        m = self.model
        self.grip_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grip")
        self.finger_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
                             for n in ("left_pad", "right_pad")}
        self.obj_specs = [self.sc.target] + list(self.sc.distractors)
        self.obj_bodies = {s.name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, s.name)
                           for s in self.obj_specs}
        self.obj_geoms = {s.name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{s.name}_geom")
                          for s in self.obj_specs}
        self.finger_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_slide")]

    def step(self, action):
        action = np.asarray(action, dtype=float)
        delta = np.clip(action[:3], -1, 1) * self.MAX_DELTA
        pos = self.data.mocap_pos[0] + delta
        # keep the gripper inside the workspace and above the table
        # (lowest hand height keeps the fingertips 2 mm above the table, so they can't jam into it)
        pos = np.clip(pos, [0.15, -0.45, TABLE_TOP + GRIP_OFFSET + FINGERTIP_DROP + 0.002],
                      [0.8, 0.45, 0.95])
        self.data.mocap_pos[0] = pos
        self.grip_cmd = float(action[3] > 0.5)
        self.data.ctrl[0] = 0.045 * self.grip_cmd
        for _ in range(self.N_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self.t += 1
        success = self.is_success()
        done = success or self.t >= self.max_steps
        return self._obs(), float(success), done, {"success": success}

    # observations 
    def obj_pos(self, name=None):
        return self.data.xpos[self.obj_bodies[name or self.sc.target.name]].copy()

    def _obs(self):
        d = self.data
        obs = {
            "grip_pos": d.site_xpos[self.grip_site].copy(),
            "finger_qpos": float(d.qpos[self.finger_qadr]),
            "grip_cmd": self.grip_cmd,
            "target_pos": self.obj_pos(),
            "goal_pos": np.array([*self.layout["goal"], TABLE_TOP]),
            "object_poses": {n: d.qpos[self.model.jnt_qposadr[self.model.body_jntadr[b]]:][:7].copy()
                             for n, b in self.obj_bodies.items()},
        }
        if self.render_enabled:
            for cam in self.cameras:
                self.renderer.update_scene(d, camera=cam)
                obs[f"image_{cam}"] = self.renderer.render().copy()
        return obs

    def state_vector(self, obs):
        """Low-dim proprio/state, e.g. for a state-based policy or pi0.5 'state' field."""
        return np.concatenate([obs["grip_pos"], [obs["finger_qpos"], obs["grip_cmd"]]])

    # task logic: contacts and successes
    def _touching(self, obj_name):
        g = self.obj_geoms[obj_name]
        fingers = set()
        for c in self.data.contact[: self.data.ncon]:
            if c.geom1 == g and c.geom2 in self.finger_geoms:
                fingers.add(c.geom2)
            elif c.geom2 == g and c.geom1 in self.finger_geoms:
                fingers.add(c.geom1)
        return fingers

    def is_grasped(self, obj_name=None):
        return len(self._touching(obj_name or self.sc.target.name)) == 2

    def is_success(self):
        p = self.obj_pos()
        on_goal = np.linalg.norm(p[:2] - self.layout["goal"]) < 0.04
        resting = p[2] < TABLE_TOP + self.sc.target.size + 0.01
        return bool(on_goal and resting and not self.is_grasped())

    # scene graph: 
    #   nodes = the table, goal pad, each object and their attributes (category, color, size, mass, friction, position)
    #   edges = (subject, relation, object)
    def scene_graph(self):
        """Symbolic scene graph: nodes with attributes + (subject, relation, object) edges."""
        nodes = [{"id": "table", "category": "table", "friction": self.sc.table_friction},
                 {"id": "goal_pad", "category": "goal", "color": self.sc.goal_color,
                  "pos": [*map(float, self.layout["goal"]), TABLE_TOP]}]
        edges = []
        pos = {}
        for s in self.obj_specs:
            p = self.obj_pos(s.name)
            pos[s.name] = p
            nodes.append({"id": s.name, "category": "cube" if s.shape == "box" else "cylinder",
                          "color": s.color, "size": s.size, "mass": s.mass,
                          "friction": s.friction, "pos": p.round(4).tolist(),
                          "is_target": s.name == self.sc.target.name})
            if self.is_grasped(s.name):
                edges.append((s.name, "in", "gripper"))
            elif p[2] < TABLE_TOP + s.size + 0.01:
                on_pad = np.linalg.norm(p[:2] - self.layout["goal"]) < 0.05
                edges.append((s.name, "on", "goal_pad" if on_pad else "table"))
        names = list(pos)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                da, db = pos[a], pos[b]
                if np.linalg.norm(da[:2] - db[:2]) < 0.10:
                    edges.append((a, "near", b))
                # camera 'front' looks along -x, so +y is to the viewer's right
                edges.append((a, "left_of", b) if da[1] < db[1] else (b, "left_of", a))
        return {"scenario": self.sc.name, "instruction": self.sc.instruction,
                "nodes": nodes, "edges": edges}

    def close(self):
        if self.renderer is not None:
            self.renderer.close()


# Scripted expert (for demonstrations)
#    state machine, 8 phases: approach, descent, close, lift, carry, lower,  open, pull-back
#    each phase ends on something the policy can also observe (no hidden wait counters)
class ScriptedExpert:
    """Waypoint state machine: approach -> descend -> close -> lift -> carry -> lower -> open -> retreat.

    Every phase ends on a condition the POLICY can also observe (gripper position, finger opening,
    object size via its start height). No hidden step counters: if the expert waited a fixed number
    of steps, those steps would look identical to a learned policy, with the label 'stay still'
    almost every time and 'move on' once, so the policy would learn to stay still forever.
    """
    PHASES = ["approach", "descend", "close", "lift", "carry", "lower", "open", "retreat"]
    PHASE_TIMEOUT = 150   # control steps before we call the episode a failure
    LOWER_TIMEOUT = 60    # rare fallback if the held object touches down before reaching place height
    PAD_INNER = 0.042     # finger inner face at qpos 0 (finger y 0.05 - pad half-thickness 0.008)

    def __init__(self, env, noise=0.0, rng=None):
        self.env, self.noise = env, noise
        self.rng = rng or np.random.default_rng()
        self.phase, self.steps_in_phase = 0, 0
        self.anchor = None
        self.failed = False
        # finger opening at which the pads touch the object (cube half-width / cylinder radius)
        self.q_contact = self.PAD_INNER - env.sc.target.size
        # small objects are grasped above their centre so the fingertips stay off the table;
        # the object then hangs this far below the grip site, which the place height must include
        self.grasp_dz = max(0.0, MIN_GRASP_Z - (TABLE_TOP + env.sc.target.size))

    @property
    def done(self):
        return self.phase >= len(self.PHASES) or self.failed

    @property
    def phase_name(self):
        return self.PHASES[self.phase] if self.phase < len(self.PHASES) else "finished"

    def _advance(self):
        self.phase += 1
        self.steps_in_phase, self.anchor = 0, None

    def _waypoint(self, obs):
        g, o, goal = obs["grip_pos"], obs["target_pos"], obs["goal_pos"]
        place_z = TABLE_TOP + self.env.sc.target.size + self.grasp_dz + 0.008
        if self.anchor is None:
            self.anchor = g.copy()          # gripper pose at the start of this phase
        p = self.phase
        if p == 0: return o + [0, 0, 0.12], 0           # object is static before grasp
        if p == 1: return np.r_[o[:2], max(o[2], MIN_GRASP_Z)], 0
        if p == 2: return self.anchor, 1                # hold still while the fingers close
        if p == 3: return self.anchor + [0, 0, 0.15], 1 # lift relative to grasp pose
        if p == 4: return np.r_[goal[:2], place_z + 0.12], 1
        if p == 5: return np.r_[goal[:2], place_z], 1
        if p == 6: return self.anchor, 0                # hold still while the fingers open
        return np.r_[goal[:2], place_z + 0.15], 0       # retreat

    def _phase_done(self, obs, err):
        q = obs["finger_qpos"]
        if self.phase == 2:                 # close: until the pads have reached the object
            return q >= self.q_contact - 0.003
        if self.phase == 6:                 # open: until the fingers are open again
            return q <= 0.003
        tol = 0.01 if self.phase == 5 else 0.006
        return np.linalg.norm(err) < tol

    def act(self, obs):
        if self.done:
            return np.array([0, 0, 0, 0.0])
        target, grip = self._waypoint(obs)
        err = target - obs["grip_pos"]
        action = np.r_[np.clip(err / self.env.MAX_DELTA, -1, 1), grip]
        if self.noise:
            action[:3] += self.rng.normal(0, self.noise, 3)

        self.steps_in_phase += 1
        if self._phase_done(obs, err):
            self._advance()
        elif self.phase == 5 and self.steps_in_phase > self.LOWER_TIMEOUT:
            self._advance()
        elif self.steps_in_phase > self.PHASE_TIMEOUT:
            self.failed = True
        return action


# Command-line runner: view / collect
def run_episode(env, expert_noise=0.0, viewer=None, record=False, obs=None):
    obs = env.reset() if obs is None else obs
    expert = ScriptedExpert(env, noise=expert_noise, rng=env.rng)
    graph0 = env.scene_graph()
    traj = {"state": [], "action": [], "images": {}}
    done, info = False, {"success": False}
    while not done:
        a = expert.act(obs)
        if record:
            traj["state"].append(env.state_vector(obs))
            traj["action"].append(a)
            for k, v in obs.items():
                if k.startswith("image_"):
                    traj["images"].setdefault(k, []).append(v)
        obs, _, done, info = env.step(a)
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(env.N_SUBSTEPS * env.model.opt.timestep)
        if expert.done:
            done = True
    info["success"] = env.is_success()
    info["end_phase"] = "timeout_" + expert.phase_name if expert.failed else expert.phase_name
    info["grasped"] = env.is_grasped()
    info["obj_pos"] = env.obj_pos().round(3).tolist()
    info["goal_xy"] = np.round(env.layout["goal"], 3).tolist()
    return traj, graph0, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="base_red_cube")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--view", action="store_true", help="watch episodes in the interactive viewer")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--collect", type=int, default=0, help="number of demos to save")
    ap.add_argument("--render", action="store_true", help="store camera images in demos")
    ap.add_argument("--noise", type=float, default=0.1, help="expert action noise for diversity")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.list:
        for k, v in SCENARIOS.items():
            print(f"{k:28s} '{v.instruction}'  distractors={len(v.distractors)}")
        return

    if args.view:
        import mujoco.viewer
        env = PickPlaceEnv(args.scenario, seed=args.seed)
        for ep in range(args.episodes):
            obs = env.reset()
            with mujoco.viewer.launch_passive(env.model, env.data) as v:
                _, graph, info = run_episode(env, args.noise, viewer=v, obs=obs)
            print(f"episode {ep}: success={info['success']} end={info['end_phase']} "
                  f"obj={info['obj_pos']} goal={info['goal_xy']}")
            print(json.dumps(graph, indent=1))
        return

    if args.collect:
        out = os.path.join(args.out, args.scenario)
        os.makedirs(out, exist_ok=True)
        env = PickPlaceEnv(args.scenario, seed=args.seed, render=args.render)
        n_ok, fails = 0, {}
        for ep in range(args.collect):
            traj, graph, info = run_episode(env, args.noise, record=True)
            if not info["success"]:
                fails[info["end_phase"]] = fails.get(info["end_phase"], 0) + 1
                continue  # keep only successful demos
            arrays = {"state": np.array(traj["state"]), "action": np.array(traj["action"])}
            arrays.update({k: np.array(v, dtype=np.uint8) for k, v in traj["images"].items()})
            np.savez_compressed(os.path.join(out, f"ep{n_ok:04d}.npz"), **arrays)
            with open(os.path.join(out, f"ep{n_ok:04d}_graph.json"), "w") as f:
                json.dump(graph, f)
            n_ok += 1
        print(f"saved {n_ok}/{args.collect} successful demos to {out}")
        if fails:
            print("failures by phase where the episode ended:", fails)
        env.close()
        return

    # default: quick headless success-rate check of the expert
    env = PickPlaceEnv(args.scenario, seed=args.seed)
    infos = [run_episode(env, args.noise)[2] for _ in range(args.episodes)]
    for i, info in enumerate(infos):
        print(f"  ep {i}: success={info['success']} end={info['end_phase']} "
              f"grasped={info['grasped']} obj={info['obj_pos']} goal={info['goal_xy']}")
    print(f"{args.scenario}: expert success {np.mean([i['success'] for i in infos]):.0%} "
          f"over {len(infos)} episodes")


if __name__ == "__main__":
    main()