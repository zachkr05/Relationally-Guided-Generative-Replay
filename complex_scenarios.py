"""Harder scenes for the continual update. Each one tests something the swapped scene does not.

  swapped_clutter  goal and cube trade sides (as in novel_scene_swapped), among three other objects.
                   Can the update combine a new placement with clutter it already knows?
  keep_out         the blue cube stands between the red cube and the pad, and may not be passed over.
                   Looks like an old base_red_with_distractor scene but asks for different behaviour,
                   so holding the old predictions and learning the new rule pull against each other.
  goal_occupied    the blue cube is on the pad: move it aside, then place the red cube.
  target_buried    the blue cube is on the red cube: move it aside, then place the red cube.
                   Same objects as goal_occupied; only the relation in the initial graph differs.
  stack_two        purple pad: blue cube on the pad, then the red cube on top of it.
                   A new final relation, and two objects that both have to end in the right place.
  clear_both       sides swapped, gray cube on the pad and blue cube on the red one: three moves.
                   Mostly longer than any training episode.

Everything fits the trained models as they are: at most 7 nodes, the same categories, colors and
relations, the red target in node slot 3 and at most 400 steps. The scenarios are kept out of
pick_place_env.SCENARIOS on purpose, so "--scenarios all" never puts them into the training data.

    python complex_scenarios.py                    # expert success and episode length, per scenario
    python complex_scenarios.py --sheet sheet.png  # also draw a start and an end of every scenario

collect_complex_scene.py records rollouts for train_continual.py; score_complex.py applies judge()
below to what a model remembers.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import mujoco
import numpy as np

import pick_place_env
from expert import StochasticExpert
from pick_place_env import FULL_REGION, GOAL_REGION, MIN_GRASP_Z, OBJ_REGION, TABLE_TOP, PickPlaceEnv, _cube
from schemas import ObjSpec, Scenario

HALF = 0.02                 # half the side of every object used here
REST = TABLE_TOP + HALF     # height of an object's centre on the table
ON_GOAL = 0.04              # on the pad / on the other cube: centres this close in xy (as in the env)
CLEARED = 0.06              # a blocker counts as out of the way beyond this distance
KEEP_OUT = 0.095            # keep_out: closest the carried cube may come to the blue one, in xy
LIFTED = 0.02               # the red cube counts as picked up this far above the table height
MAX_STEPS = 400

RED, BLUE, GRAY = "red_obj", "blue_obj", "gray_obj"
ASIDE, GOAL = "aside", "goal"


@dataclass(frozen=True)
class Task:
    scenario: Scenario
    layout: object          # rng -> {"goal", "target", "distractors"}, each xy in metres
    plan: tuple             # (object, destination) in order; destination: ASIDE, GOAL or an object
    on_top: tuple = ()      # (upper, lower): upper starts on lower
    on_pad: str = ""        # the object that starts on the goal pad
    keep_out: str = ""      # the object the red cube may not be carried over


# ----------------------------------------------------------------------------- layouts

def _draw(rng, region, placed=(), gap=0.10):
    """A point of the region at least `gap` from everything placed."""
    for _ in range(10000):
        p = rng.uniform([r[0] for r in region], [r[1] for r in region])
        if all(np.linalg.norm(p - q) > gap for q in placed):
            return p
    raise RuntimeError("no free spot left in this region")


def _near(rng, p, radius=0.008):
    angle = rng.uniform(0, 2 * np.pi)
    return p + radius * np.sqrt(rng.random()) * np.array([np.cos(angle), np.sin(angle)])


def _swapped_clutter(rng):
    goal, target = _draw(rng, OBJ_REGION), _draw(rng, GOAL_REGION)
    placed = [goal, target]
    for _ in range(3):
        placed.append(_draw(rng, FULL_REGION, placed, gap=0.08))     # same gap as the training scenes
    return {"goal": goal, "target": target, "distractors": placed[2:]}


def _keep_out(rng):
    while True:
        goal, target = _draw(rng, GOAL_REGION), _draw(rng, OBJ_REGION)
        if np.linalg.norm(goal - target) > 0.26:                     # room for the blue cube in between
            return {"goal": goal, "target": target, "distractors": [_near(rng, (goal + target) / 2)]}


def _goal_occupied(rng):
    goal, target = _draw(rng, GOAL_REGION), _draw(rng, OBJ_REGION)
    return {"goal": goal, "target": target, "distractors": [_near(rng, goal)]}


def _target_buried(rng):
    goal, target = _draw(rng, GOAL_REGION), _draw(rng, OBJ_REGION)
    return {"goal": goal, "target": target, "distractors": [target.copy()]}


def _stack_two(rng):
    goal, target = _draw(rng, GOAL_REGION), _draw(rng, OBJ_REGION)
    return {"goal": goal, "target": target, "distractors": [_draw(rng, FULL_REGION, [goal, target])]}


def _clear_both(rng):
    goal, target = _draw(rng, OBJ_REGION), _draw(rng, GOAL_REGION)
    return {"goal": goal, "target": target, "distractors": [target.copy(), _near(rng, goal)]}


TASKS = {
    "swapped_clutter": Task(
        Scenario("swapped_clutter", _cube("red"),
                 distractors=[_cube("blue"), _cube("gray"), ObjSpec("yellow_obj", "cylinder", "yellow")]),
        _swapped_clutter, ((RED, GOAL),)),
    "keep_out": Task(
        Scenario("keep_out", _cube("red"), distractors=[_cube("blue")]),
        _keep_out, ((RED, GOAL),), keep_out=BLUE),
    "goal_occupied": Task(
        Scenario("goal_occupied", _cube("red"), distractors=[_cube("blue")]),
        _goal_occupied, ((BLUE, ASIDE), (RED, GOAL)), on_pad=BLUE),
    "target_buried": Task(
        Scenario("target_buried", _cube("red"), distractors=[_cube("blue")]),
        _target_buried, ((BLUE, ASIDE), (RED, GOAL)), on_top=(BLUE, RED)),
    "stack_two": Task(
        Scenario("stack_two", _cube("red"), distractors=[_cube("blue")], goal_color="purple"),
        _stack_two, ((BLUE, GOAL), (RED, BLUE))),
    "clear_both": Task(
        Scenario("clear_both", _cube("red"), distractors=[_cube("blue"), _cube("gray")]),
        _clear_both, ((BLUE, ASIDE), (GRAY, ASIDE), (RED, GOAL)), on_top=(BLUE, RED), on_pad=GRAY),
}


# ----------------------------------------------------------------------------- the rules of each task

def judge(task: Task, xyz: dict, closed, goal_xy, z_tol: float = 0.01) -> dict:
    """Which parts of the task one episode fulfils; it solved the task if all of them are True.

    xyz maps every object to its path (T, 3) in metres and closed (T,) says when the gripper was
    commanded shut. The same rules judge the simulator and decoded memories. Memories obey no
    physics, so the order of the moves is checked too: a blocker has to be gone before the red cube
    is lifted (target_buried) or arrives at the pad (goal_occupied). z_tol is how far above its
    resting height an object may end; use a larger one for decoded memories.
    """
    red, goal_xy = xyz[RED], np.asarray(goal_xy)[:2]

    def apart(a, b):
        return np.linalg.norm(a[..., :2] - b[..., :2], axis=-1)

    def first(flags):
        return int(np.argmax(flags)) if flags.any() else len(flags) - 1

    lifted = red[:, 2] > REST + LIFTED
    arrived = apart(red, goal_xy) < ON_GOAL
    out = {}
    if task.plan[-1] == (RED, GOAL):
        out["red on pad"] = bool(arrived[-1] and red[-1, 2] < REST + z_tol)
    else:
        base = xyz[task.plan[-1][1]]
        out["blue on pad"] = bool(apart(base[-1], goal_xy) < ON_GOAL and base[-1, 2] < REST + z_tol)
        out["red on blue"] = bool(apart(red[-1], base[-1]) < ON_GOAL
                                  and abs(red[-1, 2] - base[-1, 2] - 2 * HALF) < z_tol)
    if task.on_pad:
        out["pad cleared first"] = bool(apart(xyz[task.on_pad], goal_xy)[first(arrived)] > CLEARED)
    if task.on_top:
        out["red uncovered first"] = bool(apart(xyz[task.on_top[0]], red)[first(lifted)] > CLEARED)
    if task.keep_out:
        carried = lifted if lifted.any() else np.ones(len(red), bool)
        out["kept clear of blue"] = bool(apart(xyz[task.keep_out], red)[carried].min() > KEEP_OUT)
    out["released"] = not bool(closed[-1])
    return out


# ----------------------------------------------------------------------------- environment

class ComplexEnv(PickPlaceEnv):
    """PickPlaceEnv with a task's own layout, stacked starts and success test."""

    def __init__(self, name: str, seed=0, max_steps=MAX_STEPS, **kw):
        self.task = TASKS[name]
        super().__init__(self.task.scenario, seed=seed, max_steps=max_steps, **kw)

    def reset(self):
        sample = pick_place_env._sample_layout
        pick_place_env._sample_layout = lambda sc, rng: self.task.layout(rng)
        try:
            super().reset()
        finally:
            pick_place_env._sample_layout = sample
        if self.task.on_top:                                # both start at the same xy: lift one, settle again
            upper, lower = self.task.on_top
            mujoco.mj_resetData(self.model, self.data)
            adr = self.model.jnt_qposadr[self.model.body_jntadr[self.obj_bodies[upper]]]
            self.data.qpos[adr + 2] = self.obj_height(lower) + 2 * HALF + 0.001
            for _ in range(100):
                mujoco.mj_step(self.model, self.data)
        self.path = [self._now()]
        return self._obs()

    def obj_height(self, name):
        return float(self.data.qpos[self.model.jnt_qposadr[self.model.body_jntadr[self.obj_bodies[name]]] + 2])

    def _now(self):
        return {s.name: self.obj_pos(s.name) for s in self.obj_specs}, self.grip_cmd

    def step(self, action):
        out = super().step(action)                          # asks is_success() for the state after the step
        self.path.append(self._now())
        return out

    def parts(self) -> dict:
        states = self.path + [self._now()]
        xyz = {n: np.array([s[0][n] for s in states]) for n in states[0][0]}
        return judge(self.task, xyz, [s[1] for s in states], self.layout["goal"])

    def is_success(self):
        return all(self.parts().values()) and not any(self.is_grasped(s.name) for s in self.obj_specs)

    def scene_graph(self):
        """Adds (a, "on", b) for an object resting on another; PickPlaceEnv only knows the table and pad."""
        graph, pos = super().scene_graph(), {s.name: self.obj_pos(s.name) for s in self.obj_specs}
        for a in pos:
            for b in pos:
                resting = abs(pos[a][2] - pos[b][2] - 2 * HALF) < 0.01 and not self.is_grasped(a)
                if a != b and resting and np.linalg.norm(pos[a][:2] - pos[b][:2]) < 2 * HALF:
                    graph["edges"].append((a, "on", b))
        graph["instruction"] = self.sc.instruction if not self.task.on_top and len(self.task.plan) == 1 else \
            ", then ".join(f"{o.split('_')[0]} to {d.split('_')[0]}" for o, d in self.task.plan)
        return graph


# ----------------------------------------------------------------------------- expert

class Move(StochasticExpert):
    """One pick-and-place of any object, put down `drop` metres above the table height."""

    def __init__(self, env, obj, place, drop=0.0, **kw):
        super().__init__(env, **kw)
        self.obj, self.place = obj, place
        self.place_z += drop
        self.rise = 0.12                                     # retreat height, as in StochasticExpert

    def act(self, obs):
        return super().act({**obs, "target_pos": self.env.obj_pos(self.obj),
                            "goal_pos": np.r_[self.place(), TABLE_TOP]})

    def _waypoint(self, obs):
        target, grip = super()._waypoint(obs)
        return (self.anchor + [0., 0., self.rise], grip) if self.phase == "retreat" else (target, grip)


class ComplexExpert:
    """Does the task's moves in order, each with its own sampled strategy.

    Same interface as StochasticExpert, so data_generator.collect_episode records it. The last move
    samples its strategy from the usual prior, so some episodes fail. Earlier moves are nominal nine
    times out of ten. Which free spot a blocker goes to, and the order of two blockers, also vary
    between rollouts of the same scene.
    """
    MODES, ROUTES = StochasticExpert.MODES, StochasticExpert.ROUTES

    def __init__(self, env, noise=0.0, rng=None, *, table_top=TABLE_TOP, min_grasp_z=MIN_GRASP_Z):
        self.env, self.noise = env, noise
        self.rng = np.random.default_rng() if rng is None else rng
        self.kw = dict(table_top=table_top, min_grasp_z=min_grasp_z)
        asides = [m for m in env.task.plan if m[1] == ASIDE]
        self.plan = [asides[i] for i in self.rng.permutation(len(asides))] + \
                    [m for m in env.task.plan if m[1] != ASIDE]
        self.finished_moves, self.i = [], 0
        self.move = self._start()

    def _free_spot(self, obj):
        """A spot on the table close to the object but clear of everything else."""
        here = self.env.obj_pos(obj)[:2]
        taken = [self.env.layout["goal"]] + [self.env.obj_pos(s.name)[:2] for s in self.env.obj_specs]
        for reach in (0.16, 0.22, 0.60):
            for _ in range(500):
                p = self.rng.uniform([r[0] for r in FULL_REGION], [r[1] for r in FULL_REGION])
                if np.linalg.norm(p - here) < reach and all(np.linalg.norm(p - q) > 0.10 for q in taken):
                    return p
        raise RuntimeError("no free spot on the table")

    def _start(self):
        obj, to = self.plan[self.i]
        last, task, rng = self.i == len(self.plan) - 1, self.env.task, self.rng
        prior = [0.65, 0.15, 0.10, 0.10] if last else [0.90, 0.10, 0.0, 0.0]
        if to not in (ASIDE, GOAL):
            prior = [0.75, 0.15, 0.0, 0.10]                  # a low lift would run into the lower cube
        kw = dict(mode=str(rng.choice(self.MODES, p=prior)))
        if not last:
            kw["route"] = "direct"
        elif task.keep_out:
            kw["route"] = str(rng.choice(["left", "right"]))
        if to == ASIDE:
            spot = self._free_spot(obj)
            place = lambda: spot                             # noqa: E731
        elif to == GOAL:
            place = lambda: self.env.layout["goal"]          # noqa: E731
        else:
            place = lambda: self.env.obj_pos(to)[:2]         # noqa: E731
        move = Move(self.env, obj, place, drop=0.0 if to in (ASIDE, GOAL) else 2 * HALF,
                    noise=self.noise, rng=rng, **kw, **self.kw)
        if len(self.plan) > 1:                               # brisk, so two moves fit the trained length
            move.approach_height, move.rise = rng.uniform(0.07, 0.10), 0.06
            move.approach_offset = move.approach_offset * 0.4
            if move.mode != "low_lift":
                move.lift_height = rng.uniform(0.07, 0.10)
            move.speeds = {p: (1.0 if p == "reopen" else rng.uniform(0.85, 1.0)) for p in move.speeds}
        if last and task.keep_out:
            move.detour = rng.uniform(0.13, 0.16)
        return move

    def act(self, obs):
        while True:
            action = self.move.act(obs)
            if self.move.phase != "finished" or self.i == len(self.plan) - 1:
                return action
            self.finished_moves.append(self.move.strategy())
            self.i += 1
            self.move = self._start()

    # what collect_episode reads
    failed = property(lambda self: self.move.failed)
    done = property(lambda self: self.move.done)
    failure_reason = property(lambda self: self.move.failure_reason)
    last_clean_action = property(lambda self: self.move.last_clean_action)
    mode = property(lambda self: self.move.mode)
    route = property(lambda self: self.move.route)
    retry = property(lambda self: self.move.retry)
    retries = property(lambda self: self.move.retries + sum(m["retries"] for m in self.finished_moves))
    phase_name = property(lambda self: f"{self.i + 1}_{self.move.phase_name}" if len(self.plan) > 1
                          else self.move.phase_name)

    def strategy(self):
        """Strategy of the current (normally the last) move, plus the plan and the earlier moves."""
        return dict(self.move.strategy(), plan=[list(m) for m in self.plan], earlier_moves=self.finished_moves)


# ----------------------------------------------------------------------------- command line

def run(env, rng):
    """One expert episode; returns (solved, observations, parts, failure)."""
    obs, expert = env._obs(), ComplexExpert(env, rng=rng)
    done, n = False, 1
    while not done:
        action = expert.act(obs)
        if expert.done:
            break
        obs, _, done, _ = env.step(action)
        n += 1
    return env.is_success(), n, env.parts(), expert.failure_reason or expert.phase_name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--episodes", type=int, default=20, help="scenes per scenario, one expert episode each")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sheet", help="also save a picture: first and last frame of a solved episode per scenario")
    args = ap.parse_args()
    rows = []
    print(f"{'scenario':17s} expert success   steps: median / 95% / max   over 200 steps   failed episodes ended in")
    for name in args.scenarios:
        env, solved, steps, ends, frames = ComplexEnv(name), [], [], {}, None
        for e in range(args.episodes):
            env.rng = np.random.default_rng([args.seed, e])
            env.reset()
            renderer = mujoco.Renderer(env.model, 240, 320) if args.sheet and frames is None else None
            if renderer:
                renderer.update_scene(env.data, camera="front")
                start = renderer.render().copy()
            ok, n, _, end = run(env, np.random.default_rng([args.seed, e, 1]))
            if renderer:
                renderer.update_scene(env.data, camera="front")
                if ok:
                    frames = np.concatenate([start, renderer.render()], 0)
                renderer.close()
            solved.append(ok)
            steps.append(n)
            if not ok:
                ends[end] = ends.get(end, 0) + 1
        print(f"{name:17s} {np.mean(solved):14.0%}   {np.median(steps):13.0f} / {np.quantile(steps, 0.95):3.0f} / "
              f"{max(steps):3d}   {np.mean(np.array(steps) > 200):14.0%}   {ends or ''}", flush=True)
        if frames is not None:
            rows.append((name, frames))
    if args.sheet:
        from PIL import Image, ImageDraw
        sheet = Image.fromarray(np.concatenate([f for _, f in rows], 1))
        draw = ImageDraw.Draw(sheet)
        for k, (name, _) in enumerate(rows):
            draw.text((320 * k + 8, 6), f"{name}: start", fill=(0, 0, 0))
            draw.text((320 * k + 8, 246), "end", fill=(0, 0, 0))
        sheet.save(args.sheet)
        print(f"-> {args.sheet}")


if __name__ == "__main__":
    main()
