"""Episodes that a rule on target color, relative side and grasp count cannot tell apart (needs MuJoCo).

    hover_return      the object is carried to the goal, back to where it was picked up, and to the goal again.
                      One grasp, like its familiar twin.
    distractor_first  the distractor is picked up and put back before the task. One grasp of the target, like its twin.
    hover_put_back    grasp, carry to the goal, carry back, put down; grasp, carry to the goal, place
    put_back_hover    grasp, put down; grasp, carry to the goal, carry back, carry to the goal, place

The last two contain the same moves the same number of times (two grasps, one put-down, two trips to the goal, one
trip back), on the same scene with the same seeds, and differ only in their order. They are each other's twin.
Both, like every varied episode, are identical to their twin until the two plans diverge; `onset` is that step.
"""
from __future__ import annotations

import numpy as np

from expert import StochasticExpert
from novelty.conditions import SCENE_KINDS, SPLITS, PutBackExpert, base_scene, record, wrong_object_layout


class TripExpert(StochasticExpert):
    """The nominal expert with one extra trip to the goal and back, and optionally one put-down."""
    extra_trip = 1              # after which lift of the object the extra trip happens
    put_down_after = None       # what the put-down follows: the first "lift", the first "carry", or nothing
    lifts = 0

    def _make_carry_targets(self, start, goal_xy):
        goal, = super()._make_carry_targets(start, goal_xy)
        if self.lifts != self.extra_trip:
            return [goal]
        there_and_back = [goal, np.asarray(start).copy()]
        return there_and_back if self.put_down_after == "carry" else [*there_and_back, goal]

    def _waypoint(self, obs):
        if self.phase != "put_back":
            return super()._waypoint(obs)
        if self.anchor is None:
            self.anchor = np.asarray(obs["grip_pos"]).copy()
        return np.r_[self.anchor[:2], self.pick_z + 0.004], 1.0

    def _advance(self, obs):
        if self.phase == "lift":
            self.lifts, self.pick_z = self.lifts + 1, self.anchor[2]
            if self.lifts == 1 and self.put_down_after == "lift":
                return self._put_back()
        elif self.phase == "carry" and self.lifts == 1 and self.put_down_after == "carry":
            if self.carry_idx + 1 == len(self.carry_targets):
                return self._put_back()
        elif self.phase == "put_back":
            return self._enter("reopen")
        super()._advance(obs)

    def _put_back(self):
        self.speeds["put_back"] = self.speeds["lower"]
        self._enter("put_back")


class HoverPutBack(TripExpert):
    extra_trip, put_down_after = 1, "carry"


class PutBackHover(TripExpert):
    extra_trip, put_down_after = 2, "lift"


class DistractorFirst(PutBackExpert):
    """Picks up the distractor and puts it back, then does the task with the target."""

    def act(self, obs):
        if not self.returned or self.phase in ("put_back", "reopen"):
            obs = {**obs, "target_pos": self.env.obj_pos(self.env.sc.distractors[0].name)}
        return super().act(obs)


# condition -> (expert, kind of scene, twin condition)
HARD = {"hover_return": (TripExpert, "any", "familiar"), "distractor_first": (DistractorFirst, "distractor", "wrong_object_twin"),
        "hover_put_back": (HoverPutBack, "any", "put_back_hover"), "put_back_hover": (PutBackHover, "any", "hover_put_back")}


def scenes(condition, n):
    """The first n scenes of a split that a condition can use, the same ones as its twin uses."""
    kinds = SCENE_KINDS[HARD[condition][1]]
    return [i for i in range(3 * n) if i % 3 in kinds][:n]


def _rollout(condition, split, i):
    sc, layout = base_scene(split, i)
    if condition in ("distractor_first", "wrong_object_twin"):
        layout = wrong_object_layout(layout, np.random.default_rng([SPLITS[split], i, 3]))
    expert = HARD[condition][0] if condition in HARD else StochasticExpert
    return record(sc, layout, [SPLITS[split], i], condition, expert=expert)


def record_hard(condition, split, i):
    """(arrays, node mask, meta) of one episode, in the format of novelty.episodes."""
    arrays, mask, meta = _rollout(condition, split, i)
    twin, _, _ = _rollout(HARD[condition][2], split, i)
    n = min(len(arrays["state"]), len(twin["state"]))
    same = np.all([(arrays[k][:n] == twin[k][:n]).reshape(n, -1).all(1) for k in ("state", "nodes", "contacts")], axis=0)
    onset = int(np.argmin(same)) if not same.all() else n
    arrays["factor"] = (np.arange(len(arrays["state"])) >= onset).astype(np.uint8)
    meta.update(onset=onset, scene_id=f"{split}/{i:04d}", twin=f"{split}/{i:04d}", twin_condition=HARD[condition][2],
                source="current expert")
    return arrays, mask, meta
