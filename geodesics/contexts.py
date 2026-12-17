"""Contexts found online: when does the regime change, was it seen before, and which context fits an episode?

A change is looked for in the score against the context in use, not against the familiar manifold. Two regimes that
bend the surface by the same amount in opposite directions have the same distance to the familiar one, so a
detector on that distance misses the switch between them.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

from geodesics.diagnosis import Displaced, diagnose, neighbours, per_scene, predicted
from geodesics.metric import Everywhere, PullbackMetric
from geodesics.normal_bundle import ExpandedDecoder, fit_directions
from geodesics.solver import nearest_fit
from geodesics.transitions import fit_transitions
from geodesics.updates import Reweighted, update


class Cusum:
    """One-sided cumulative sum of standardized episode scores: S = max(0, S + score - slack), alarm when S > limit."""

    def __init__(self, mean, std, slack, limit):
        self.mean, self.std, self.slack, self.limit, self.total = mean, max(std, 1e-12), slack, limit, 0.0

    def add(self, score):
        self.total = max(0.0, self.total + (score - self.mean) / self.std - self.slack)
        return self.total > self.limit


def cusum_limit(calibration, slack, length, alpha, draws=2000, seed=0):
    """Limit that a familiar stream of this many episodes exceeds with probability alpha, by resampling."""
    c, rng = np.asarray(calibration, dtype=float), np.random.default_rng(seed)
    steps = (rng.choice(c, (draws, length)) - c.mean()) / max(c.std(), 1e-12) - slack
    total, highest = np.zeros(draws), np.zeros(draws)
    for t in range(length):
        total = np.maximum(0, total + steps[:, t])
        highest = np.maximum(highest, total)
    return float(np.quantile(highest, 1 - alpha))


def choose_contexts(squared, episode):
    """(n,) index of the context with the smallest summed squared distance so far, for squared distances (n, contexts).

    Uses the steps of the same episode up to and including the current one. Ties go to the earlier context.
    """
    squared, episode, out = np.asarray(squared, dtype=float), np.asarray(episode), np.zeros(len(squared), dtype=int)
    for e in np.unique(episode):
        rows = np.flatnonzero(episode == e)
        out[rows] = np.cumsum(squared[rows], axis=0).argmin(1)
    return out


def away(codes, alarmed, closer):
    """Familiar codes to hold in place: those with at least `closer` other familiar codes nearer than any alarmed one.

    Counting neighbours instead of fixing a radius works in any number of dimensions.
    """
    if not len(alarmed) or len(codes) <= closer:
        return codes
    own = torch.cat([torch.cdist(part, codes).topk(closer + 1, largest=False).values[:, -1] for part in codes.split(2048)])
    return codes[torch.cat([torch.cdist(part, alarmed).min(1).values for part in codes.split(2048)]) > own]


def with_weights(model, decoder):
    """The autoencoder with the weights of a Reweighted decoder. The encoder stays as it was."""
    model = copy.deepcopy(model)
    with torch.no_grad():
        for p, q in zip(model.decoder.parameters(), decoder.parameters):
            p.copy_(q)
    return model


def follow(model, x, scene, starts, codes, alarm, zero, cfg, free):
    """Bends the surface to states x of the next regime and forgets the previous one: the rule without contexts.

    codes: familiar codes that could be anchors; those near states with a squared distance above alarm are let go.
    """
    now = Everywhere(model.decode)
    fit = nearest_fit(now, x, starts(x), zero, cfg["solver"]["max_iter"], cfg["solver"]["gtol"])
    left = x - fit.q
    anchors = away(codes, fit.z[left.pow(2).sum(1) > alarm], cfg["anchor_neighbors"])
    data = Displaced(left, fit.z, np.asarray(scene), None)
    k = min(cfg["diagnosis"]["k"], len(np.unique(scene)) - 1)
    goal = x if free else fit.q + predicted(data, neighbours(data, data, k))
    return with_weights(model, update(model, "weights", fit.z, goal, cfg["update"], anchors if len(anchors) else None, free=free))


# Surfaces that can explain a state: the familiar one, modulated ones (contexts), and ones with new coordinates
class Surface:
    """A decoder with d codes, optionally with normal directions w as new coordinates (see ExpandedDecoder).

    noise is the mean squared distance of states that belong to it, measured on episodes it was not fitted to. cost() is
    twice the negative log-likelihood of a state under isotropic Gaussian noise of that size. New coordinates get a
    Gaussian prior, so a surface with more coordinates does not win on familiar states just by being larger.
    """

    def __init__(self, decoder, d, w=None, name="familiar"):
        self.decoder, self.d, self.name, self.w = decoder, d, name, w
        self.noise, self.spread = 1.0, None
        self.wobble = 0.0               # how much the mean squared distance of its own episodes varies, relative to noise
        if w is not None:
            self.plus = ExpandedDecoder(decoder, PullbackMetric(Everywhere(lambda h: h), 0.0), w, d)

    def explain(self, x, start, zero, solver):
        """(codes (n, d + k), squared distance (n,)) of states x from starting codes (n, s, d)."""
        fit = nearest_fit(self.decoder, x, start, zero, solver["max_iter"], solver["gtol"])
        left = x - fit.q
        if self.w is None:
            return fit.z, (left ** 2).sum(1)
        eta, frame = self.plus.coordinates(fit.z, left)
        return torch.cat([fit.z, eta], 1), ((left - (frame.basis @ eta[:, :, None])[:, :, 0]) ** 2).sum(1)

    def calibrate(self, codes, squared):
        self.noise = float(squared.mean())
        self.spread = codes[:, self.d:].pow(2).mean(0).clamp(min=1e-12)
        return self

    def cost(self, codes, squared, dim):
        free = dim - codes.shape[1]
        variance = self.noise / free
        return squared / variance + free * math.log(variance) + (codes[:, self.d:] ** 2 / self.spread + self.spread.log()).sum(1)


class Learner:
    """Follows a stream of episodes without being told when the regime changes.

    After an alarm it waits for `buffer` episodes and then: goes back to a stored context if one explains them, else
    diagnoses them and adds a context (bend) or new coordinates (expand). The familiar decoder is never changed, so
    every stored context stays exactly as it was. The motion along the manifold has its own alarm and its own models.
    """

    def __init__(self, model, familiar, transitions, cfg, zero, starts=None):
        """familiar: (x, episode, scene) of held-out familiar episodes. transitions: a model of familiar motion."""
        self.model, self.cfg, self.zero, self.familiar, self.log = model, cfg, zero, familiar, []
        self.starts = starts or (lambda x: model.encode(x)[:, None])
        base = Surface(Reweighted(model, Reweighted.start(model)), model.d)
        x, episode, scene = familiar
        codes, squared = base.explain(x, self.starts(x), zero, cfg["solver"])
        self.surfaces, self.motions, self.active = [base.calibrate(codes, squared)], [transitions], [0, 0]
        self.displaced = Displaced(x - base.decoder(codes[:, None])[:, 0], codes, np.asarray(scene), None)
        c = cfg["stream"]
        shape, motion = per_scene(squared / base.noise, episode), self._surprise(0, codes, episode)
        limit = lambda scores: cusum_limit(scores, c["slack"], c["length"], c["alpha"])
        self.usual = [(shape.mean(), shape.std(), limit(shape)), (motion.mean(), motion.std(), limit(motion))]
        self.levels = [self.usual[1][:2]]           # surprise (mean, std) of every motion model on its own regime
        self.alarms, self.waiting, self.reason = [self._cusum(0), self._cusum(1)], None, None
        self.frozen = Cusum(*self.usual[0][:2], c["slack"], self.usual[0][2])       # for comparison: never adapts

    def _cusum(self, which):
        mean, std, limit = self.usual[which]
        if which == 0:
            std = max(std, self.surfaces[self.active[0]].wobble)
        else:
            mean, std = self.levels[self.active[1]]
        return Cusum(mean, std, self.cfg["stream"]["slack"], limit)

    def _surprise(self, motion, codes, episode):
        s = self.motions[motion].surprise(codes[:, :self.model.d], episode)
        return np.array([s[np.asarray(episode) == e].mean() for e in np.unique(episode)])

    def explain(self, x):
        """Codes, squared distances and costs of states under every stored surface."""
        start, found = self.starts(x), []
        for s in self.surfaces:
            codes, squared = s.explain(x, start, self.zero, self.cfg["solver"])
            found.append((codes, squared, s.cost(codes, squared, x.shape[1])))
        return found

    def infer(self, x, episode):
        """(context, codes of that context's first d coordinates, squared distance) using only the past of each step."""
        found = self.explain(x)
        pick = choose_contexts(torch.stack([c for _, _, c in found], 1).cpu().numpy(), episode)
        rows = np.arange(len(x))
        codes = torch.stack([c[:, :self.model.d] for c, _, _ in found], 1)[rows, pick]
        return pick, codes, torch.stack([s for _, s, _ in found], 1)[rows, pick]

    def observe(self, x, scene):
        """One episode (T, dim). Appends what happened to the log."""
        surface, motion = self.active
        codes, squared = self.surfaces[surface].explain(x, self.starts(x), self.zero, self.cfg["solver"])
        one = np.zeros(len(x), int)
        shape = float(squared.mean()) / self.surfaces[surface].noise
        step = float(self._surprise(motion, codes, one)[0])
        base = squared if not surface else self.surfaces[0].explain(x, self.starts(x), self.zero, self.cfg["solver"])[1]
        entry = {"episode": len(self.log), "surface": surface, "motion": motion, "shape_score": shape, "motion_score": step,
                 "frozen_alarm": self.frozen.add(float(base.mean()) / self.surfaces[0].noise), "event": ""}
        if entry["frozen_alarm"]:
            self.frozen.total = 0.0
        self.log.append(entry)
        if self.waiting is None:
            fired = [self.alarms[0].add(shape), self.alarms[1].add(step)]
            if any(fired):
                self.waiting, self.reason = [], 0 if fired[0] else 1
                entry["event"] = ("shape", "motion")[self.reason] + " alarm"
            return
        self.waiting.append((x, scene))
        if len(self.waiting) == self.cfg["stream"]["buffer"]:
            entry["event"] = self._decide()
            self.waiting, self.alarms = None, [self._cusum(0), self._cusum(1)]

    def _decide(self):
        c = self.cfg["stream"]
        x = torch.cat([b for b, _ in self.waiting])
        episode = np.repeat(np.arange(len(self.waiting)), [len(b) for b, _ in self.waiting])
        scene = np.array([s for b, s in self.waiting for _ in range(len(b))])
        found = self.explain(x)
        best = int(np.argmin([float(cost.mean()) for _, _, cost in found]))
        event = ""
        if float(found[best][1].mean()) > c["known"] * self.surfaces[best].noise:
            out = diagnose(Displaced(x - self.surfaces[0].decoder(found[0][0][:, None])[:, 0], found[0][0], scene, None), self.displaced,
                           self.surfaces[0].decoder, self.cfg["diagnosis"])
            event = out["verdict"]
            if event != "no change":
                best = self.grow(event, x, episode, found[0][0], max(1, int(out["directions"])) if event == "expand" else 0)
        elif best != self.active[0]:
            event = f"recall {self.surfaces[best].name}"
        self.active[0] = best
        codes = self.surfaces[best].explain(x, self.starts(x), self.zero, self.cfg["solver"])[0][:, :self.model.d]
        found = [float(self._surprise(m, codes, episode).mean()) for m in range(len(self.motions))]
        known = [m for m, (mean, std) in enumerate(self.levels) if found[m] <= mean + c["known_motion"] * std]
        if not known:
            known = [self._learn_motion(codes, episode)]
            event, found = (event + ", new motion").strip(", "), found + [-math.inf]
        choice = min(known, key=lambda m: found[m])
        if choice != self.active[1] and found[choice] > -math.inf:
            event = (event + ", recall motion").strip(", ")
        self.active[1] = choice
        return event or "kept"

    def _learn_motion(self, codes, episode):
        """Adds a motion model fitted to three quarters of the episodes. Returns its index.

        A model of a few episodes is less sharp than the familiar one. It is therefore compared with its own level; with the
        familiar level it would raise an alarm in its own regime forever. The level comes from four such models, each
        scored on the quarter of the episodes that it was not fitted to. The last of them is kept.
        """
        own, index = [], len(self.motions)
        for part in range(4):
            fit, check = episode % 4 != part, episode % 4 == part
            self.motions[index:] = [fit_transitions(codes[fit], episode[fit], codes[check], episode[check], self.cfg["transitions"])]
            own.extend(self._surprise(index, codes[check], episode[check]))
        spread = np.std(own, ddof=1) * math.sqrt(1 + 1 / len(own))
        self.levels.append((float(np.mean(own)), max(self.levels[0][1], float(spread))))
        return index

    def grow(self, verdict, x, episode, z, k):
        """Adds a surface fitted to three quarters of the episodes and calibrated on the others. Returns its index."""
        check = torch.as_tensor(episode % 4 == 3, device=x.device)
        base = self.surfaces[0].decoder
        if verdict == "expand":
            logs = (x - base(z[:, None])[:, 0])[~check]
            field = fit_directions(base, z[~check], logs, episode[episode % 4 != 3], k, self.cfg["directions"])
            new = Surface(base, self.model.d, field, f"expanded {len(self.surfaces)}")
        else:
            fit = Displaced((x - base(z[:, None])[:, 0])[~check], z[~check], episode[episode % 4 != 3], None)
            s = predicted(fit, neighbours(fit, fit, min(self.cfg["diagnosis"]["k"], len(np.unique(fit.scene)) - 1)))
            decoder = update(self.model, "modulation", fit.z, base(fit.z[:, None])[:, 0] + s, self.cfg["update"])
            new = Surface(decoder, self.model.d, None, f"context {len(self.surfaces)}")
        codes, squared = new.explain(x, self.starts(x), self.zero, self.cfg["solver"])
        new.calibrate(codes[check], squared[check])
        held_out = len(np.unique(episode[episode % 4 == 3]))
        new.wobble = float(per_scene(squared / new.noise, episode).std(ddof=1)) * math.sqrt(1 + 1 / held_out)
        self.surfaces.append(new)
        return len(self.surfaces) - 1
