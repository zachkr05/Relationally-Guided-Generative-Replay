


"""Randomized pick/place attempts for a floating gripper.

Actions: [dx, dy, dz, grip], with grip 0=open and 1=close.
Pass the existing TABLE_TOP and MIN_GRASP_Z constants at construction.

Patched vs. original (same constructor, same RNG draw order, other phases unchanged):
  * carry uses heading-preserving (L2) command saturation instead of per-axis
    clipping, so "direct" is a straight chord and left/right do not depend on
    the world-frame direction of travel;
  * carry detours follow a quadratic Bezier (apex offset = detour) through
    pass-through waypoints, so the gripper does not stop at the apex;
  * the noise-free action for each step is kept in `last_clean_action`
    (DART-style labelling: execute the noisy action, store the clean one);
  * `strategy()` returns the sampled latents plus the route realized by the
    executed carry path (workspace clipping or early failure can make them differ).
"""
import numpy as np


class StochasticExpert:
    PHASES = ("approach", "descend", "close", "lift", "carry",
              "lower", "open", "retreat")
    MODES = ("nominal", "offset_grasp", "low_lift", "early_release")
    ROUTES = ("direct", "left", "right")
    PAD_INNER = 0.042
    PHASE_TIMEOUT = 150
    LOWER_TIMEOUT = 60
    CARRY_SAMPLES = 8   # Bezier waypoints per detour
    ROUTE_TAU = 0.02    # |peak lateral deviation| (m) below which a carry counts as "direct"

    def __init__(self, env, noise=0.0, rng=None, *, table_top,
                 min_grasp_z, mode=None, route=None, retry=None,
                 workspace_xy=None):
        self.env = env
        self.rng = np.random.default_rng() if rng is None else rng
        self.noise = noise
        self.table_top = table_top
        self.min_grasp_z = min_grasp_z
        self.workspace_xy = workspace_xy  # ((xmin, ymin), (xmax, ymax))
        self.size = float(env.sc.target.size)
        self.grasp_dz = max(0., min_grasp_z - (table_top + self.size))
        self.place_z = table_top + self.size + self.grasp_dz + 0.008
        self.q_contact = np.clip(self.PAD_INNER - self.size, 0., 0.045)
        # Pass-through radius >= one saturated step, so intermediate waypoints never brake.
        self.pass_radius = max(0.015, float(np.max(env.MAX_DELTA)))

        # Strategy is sampled once, not independently at every control step.
        self.mode = mode if mode is not None else self.rng.choice(
            self.MODES, p=[0.65, 0.15, 0.10, 0.10])
        self.route = route if route is not None else self.rng.choice(self.ROUTES)
        if self.mode not in self.MODES or self.route not in self.ROUTES:
            raise ValueError("Unknown interaction mode or route")
        self.retry = bool(self.rng.random() < 0.35) if retry is None else bool(retry)
        self.approach_height = self.rng.uniform(0.08, 0.18)
        self.approach_offset = self._sample_disk(0.05)
        self.grasp_offset = self._sample_disk(min(0.006, 0.2 * self.size))
        self.place_offset = self._sample_disk(0.008)
        self.lift_height = self.rng.uniform(0.10, 0.20)
        self.detour = self.rng.uniform(0.04, 0.12)
        self.speeds = {p: self.rng.uniform(0.60, 1.0) for p in self.PHASES}
        self.speeds["reopen"] = 1.0

        if self.mode == "offset_grasp":
            # Deliberate misalignment along the gripper's lateral x direction.
            self.grasp_offset[0] += self.rng.choice([-1., 1.]) * (
                self.size + self.rng.uniform(0.018, 0.04))
        elif self.mode == "low_lift":
            self.lift_height = self.rng.uniform(0.015, 0.045)

        self.failed = False  # Controller status, NOT simulator task success.
        self.failure_reason = None
        self.retries = 0
        self.lift_start_z = None
        self.carry_targets = []
        self.carry_idx = 0
        self.carry_line = None        # (p0, p1), each (2,): straight-line reference for carry
        self.carry_xy = []            # executed carry path, list of (2,)
        self.last_clean_action = None
        self._enter("approach")

    def _sample_disk(self, radius):
        theta = self.rng.uniform(0., 2. * np.pi)
        r = radius * np.sqrt(self.rng.random())
        return r * np.array([np.cos(theta), np.sin(theta)])

    @property
    def done(self):
        return self.failed or self.phase == "finished"

    @property
    def phase_name(self):
        return self.phase

    def strategy(self):
        """Sampled episode latents plus the route realized by the executed carry."""
        realized, peak = self.realized_route()
        return dict(mode=str(self.mode), route=str(self.route), retry=self.retry,
                    retries=self.retries, detour=float(self.detour),
                    approach_height=float(self.approach_height),
                    lift_height=float(self.lift_height),
                    realized_route=realized, realized_peak_dev=peak,
                    failed=self.failed, failure_reason=self.failure_reason)

    def realized_route(self):
        """('direct' | 'left' | 'right' | None, signed peak deviation in m; + = left, z-up)."""
        if self.carry_line is None or len(self.carry_xy) < 2:
            return None, 0.0  # carry never executed (e.g. failed grasp)
        p0, p1 = self.carry_line
        length = np.linalg.norm(p1 - p0)
        if length < 1e-6:
            return "direct", 0.0
        u = (p1 - p0) / length
        r = np.asarray(self.carry_xy) - p0                # (T, 2)
        dev = u[0] * r[:, 1] - u[1] * r[:, 0]             # (T,) 2D cross product
        peak = float(dev[np.argmax(np.abs(dev))])
        if abs(peak) < self.ROUTE_TAU:
            return "direct", peak
        return ("left" if peak > 0 else "right"), peak

    def _enter(self, phase):
        self.phase = phase
        self.steps_in_phase = 0
        self.anchor = None

    def _make_carry_targets(self, start, goal_xy):
        # Left/right are relative to the direction of travel in the XY plane.
        p0, z = start[:2].copy(), start[2]
        chord = goal_xy - p0
        length = np.linalg.norm(chord)
        self.carry_line = (p0, goal_xy.copy())
        if self.route == "direct" or length < 1e-6:
            return [np.r_[goal_xy, z]]
        normal = np.array([-chord[1], chord[0]]) / length        # (2,), left of travel
        sign = 1. if self.route == "left" else -1.
        # Quadratic Bezier; a control point at 2 * detour puts the apex at exactly detour.
        ctrl = 0.5 * (p0 + goal_xy) + 2. * sign * self.detour * normal
        s = np.linspace(0., 1., self.CARRY_SAMPLES + 1)[1:, None]           # (K, 1)
        xy = (1 - s) ** 2 * p0 + 2 * s * (1 - s) * ctrl + s ** 2 * goal_xy  # (K, 2)
        if self.workspace_xy is not None:
            xy[:-1] = np.clip(xy[:-1], *self.workspace_xy)  # never move the goal itself
        return [np.r_[p, z] for p in xy]

    def _waypoint(self, obs):
        g = np.asarray(obs["grip_pos"])
        o = np.asarray(obs["target_pos"])
        goal_xy = np.asarray(obs["goal_pos"])[:2] + self.place_offset
        grasp = np.r_[o[:2] + self.grasp_offset, max(o[2], self.min_grasp_z)]

        if self.anchor is None:
            self.anchor = g.copy()
            if self.phase == "lift":
                self.lift_start_z = float(o[2])
            elif self.phase == "carry":
                self.carry_targets = self._make_carry_targets(g, goal_xy)
                self.carry_idx = 0

        p = self.phase
        if p == "reopen":
            return self.anchor, 0.
        if p == "approach":
            return grasp + np.r_[self.approach_offset, self.approach_height], 0.
        if p == "descend":
            return grasp, 0.
        if p == "close":
            return self.anchor, 1.
        if p == "lift":
            return self.anchor + [0., 0., self.lift_height], 1.
        if p == "carry":
            return self.carry_targets[self.carry_idx], 1.
        if p == "lower":
            return np.r_[goal_xy, self.place_z], 1.
        if p == "open":
            return self.anchor, 0.
        return self.anchor + [0., 0., 0.12], 0.  # retreat

    def _phase_done(self, obs, err):
        q = float(np.asarray(obs["finger_qpos"]).item())
        if self.phase == "close":
            # Aperture is only a proxy; lift checks whether the object moved.
            return q >= max(0.002, self.q_contact - 0.003)
        if self.phase in ("open", "reopen"):
            return q <= 0.003
        if self.phase == "carry" and self.carry_idx + 1 < len(self.carry_targets):
            return np.linalg.norm(err) < self.pass_radius  # pass-through waypoint
        tol = 0.01 if self.phase == "lower" else 0.006
        return np.linalg.norm(err) < tol

    def _advance(self, obs):
        if self.phase == "reopen":
            self._enter("approach")
            return
        if self.phase == "lift":
            lifted = float(obs["target_pos"][2]) - self.lift_start_z
            if lifted < min(0.025, 0.5 * self.lift_height):
                if self.retry and self.retries == 0:
                    self.retries += 1
                    self.grasp_offset = self._sample_disk(min(0.004, 0.15 * self.size))
                    self._enter("reopen")
                else:
                    self.failed = True
                    self.failure_reason = "object_not_lifted"
                return
        if self.phase == "carry":
            if self.carry_idx + 1 < len(self.carry_targets):
                self.carry_idx += 1
                self.steps_in_phase = 0
                return
            if self.mode == "early_release":
                self._enter("open")  # Skip lowering; simulator determines outcome.
                return
        idx = self.PHASES.index(self.phase) + 1
        self._enter(self.PHASES[idx] if idx < len(self.PHASES) else "finished")

    def act(self, obs):
        """Executed action; the noise-free label for the same step is `last_clean_action`."""
        # Advance completed phases before producing the action for this observation.
        while not self.done:
            target, grip = self._waypoint(obs)
            err = target - np.asarray(obs["grip_pos"])
            if self._phase_done(obs, err):
                self._advance(obs)
                continue
            if self.phase == "lower" and self.steps_in_phase >= self.LOWER_TIMEOUT:
                self._advance(obs)
                continue
            if self.steps_in_phase >= self.PHASE_TIMEOUT:
                self.failed = True
                self.failure_reason = f"timeout_{self.phase}"
                break

            v = err / self.env.MAX_DELTA                         # (3,)
            if self.phase == "carry":
                v = v / max(1., np.linalg.norm(v))  # L2 saturation keeps the heading
            else:
                v = np.clip(v, -1., 1.)             # original per-axis saturation
            v = v * self.speeds[self.phase]
            self.last_clean_action = np.r_[v, grip]
            if self.noise:
                v = v + self.rng.normal(0., self.noise, 3)
            if self.phase == "carry":
                self.carry_xy.append(np.asarray(obs["grip_pos"])[:2].copy())
            self.steps_in_phase += 1
            return np.r_[np.clip(v, -1., 1.), grip]
        # Avoid opening the gripper implicitly if the controller aborts.
        hold = float(np.asarray(obs["finger_qpos"]).item() > 0.003)
        self.last_clean_action = np.array([0., 0., 0., hold])
        return self.last_clean_action.copy()
