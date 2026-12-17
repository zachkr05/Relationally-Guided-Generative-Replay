"""
Tests of the manifold-update experiment

    python -m unittest tests.test_manifold_updates -v

Everything here is synthetic: analytic cases with known solutions, small random networks, and random episodes in the
shape of the real ones. No result is based on them.
"""
import copy
import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from geodesics.contexts import Cusum, Learner, Surface, away, choose_contexts, cusum_limit, follow
from geodesics.diagnosis import Displaced, diagnose, local_reach, neighbours, own_past, position, predicted
from geodesics.downstream import Informed, PredictionHeads
from geodesics.manifold import SmoothAutoencoder, fit_manifold
from geodesics.metric import Everywhere, PullbackMetric
from geodesics.normal_bundle import ExpandedDecoder, fit_directions, learn_basis
from geodesics.solver import nearest_fit, orthonormal, point_to_manifold, tangent
from geodesics.transitions import fit_transitions, pairs
from geodesics.updates import (Modulated, Reweighted, linear_step, projector, shape_derivative, shell_energy, split_change, tilt,
                               update)
from evaluate_normal_geodesics import load_config, scored_conditions
from update_manifold import NONE, differences, foretold, plant, settle
from tests.test_memory_novelty import fake_episodes
from train_memory_tokenizer import Decoders

ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "configs/manifold_updates.yaml") as f:
    CFG = yaml.safe_load(f)
double = torch.float64


def network(dim=5, d=2, hidden=6, seed=0):
    torch.manual_seed(seed)
    return SmoothAutoencoder(dim, d, hidden).double().eval().requires_grad_(False)


def gaussian(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=double)


class TestShapeDerivative(unittest.TestCase):
    """d/de 1/2 d^2 = -<v, W>_G, checked against finite differences of the solved distance."""

    def setUp(self):
        self.model = network(dim=4, hidden=16)
        self.z = gaussian(6, 2)
        m = gaussian(3, 4, seed=1)
        self.maps = {"euclidean": (Everywhere(torch.sin), 0.0), "constant": (Everywhere(lambda h: h @ m.T), 0.7),
                     "curved": (Everywhere(lambda h: torch.sin(h @ m.T)), 0.7)}

    def check(self, name, velocity_of, step=1e-4, tolerance=0.01):
        metric = PullbackMetric(*self.maps[name])
        decoder = Everywhere(self.model.decode)
        normal = gaussian(6, 4, 1, seed=2)
        normal = (normal - projector(tangent(decoder, self.z)) @ normal)[:, :, 0]
        # within the reach: farther out, a footpoint can be a saddle of the distance and the formula has no meaning
        y = self.model.decode(self.z) + 0.03 * normal / normal.norm(dim=1, keepdim=True)
        solve = lambda dec, z: point_to_manifold(dec, metric, y, z, 1e-12, 48, 3000, 1e-9)
        g = solve(decoder, self.z)
        velocity = velocity_of(g.z)
        half = [solve(Everywhere(lambda z, e=e: self.model.decode(z) + e * velocity_of(z)), g.z).length ** 2 / 2 for e in (-step, step)]
        measured, formula = (half[1] - half[0]) / (2 * step), shape_derivative(metric, g.q, g.log, velocity)
        self.assertLess((measured - formula).abs().max(), tolerance * velocity.norm(dim=1).max() * g.length.max())
        return measured

    def test_matches_finite_differences(self):
        a = gaussian(4, 2, seed=3)
        for name in self.maps:
            with self.subTest(name):
                self.assertGreater(self.check(name, lambda z: torch.sin(z @ a.T) + 0.3).abs().max(), 0.01)

    def test_sliding_along_the_surface_is_invisible(self):
        slide = lambda z: (tangent(Everywhere(self.model.decode), z.reshape(-1, 2)) @ torch.ones(2, 1, dtype=double)).reshape(*z.shape[:-1], 4)
        for name in self.maps:
            with self.subTest(name):
                self.assertLess(self.check(name, slide).abs().max(), 1e-3)


class TestUpdates(unittest.TestCase):
    def test_both_families_start_at_the_familiar_decoder(self):
        model, z = network(), gaussian(30, 1, 2)
        for family in (Reweighted, Modulated):
            self.assertTrue(torch.equal(family(model, family.start(model))(z), model.decode(z)))       # exact, not close

    def test_the_familiar_decoder_survives_every_update(self):
        model, z = network(), gaussian(20, 2)
        before, x = copy.deepcopy(model.state_dict()), model.decode(z) + 0.3
        cfg = {**CFG["update"], "steps": 5}
        update(model, "weights", z, x, cfg, z), update(model, "modulation", z, x, cfg, z, free=True)
        linear_step(model, "weights", z, x - model.decode(z), {**CFG["linear"], "iterations": 5}, z)
        follow(model, x, np.arange(20), lambda h: model.encode(h)[:, None], z, 0.01, 1e-9, {**CFG, "update": cfg}, False)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.parameters()))

    def dense(self, model, family, z, lift):
        start = family.start(model)
        sizes = [p.numel() for p in start]
        def flat(v):
            parts = [p.reshape(q.shape) for p, q in zip(v.split(sizes), start)]
            return lift(family(model, parts)(z[:, None]))[:, 0].reshape(-1)
        v = torch.cat([p.reshape(-1) for p in start])
        return torch.autograd.functional.jacobian(flat, v), v, sizes, start

    def test_linear_step_is_the_projected_minimum_norm_solution(self):
        """delta = P_A J^T (J P_A J^T)^-1 s for strong anchors and little damping."""
        model, z, anchors, s = network(hidden=24), gaussian(4, 2), gaussian(4, 2, seed=1), 0.1 * gaussian(4, 5, seed=2)
        j, v, sizes, start = self.dense(model, Reweighted, z, lambda h: h)
        a = self.dense(model, Reweighted, anchors, lambda h: h)[0]
        free = torch.eye(len(v), dtype=double) - torch.linalg.pinv(a) @ a
        delta = free @ j.T @ torch.linalg.solve(j @ free @ j.T, s.reshape(-1))
        error = []
        for weight, damping in ((10.0, 1e-4), (1e4, 1e-8), (1e5, 1e-12)):
            new, left = linear_step(model, "weights", z, s, {"anchor_weight": weight, "damping": damping, "iterations": 20000}, anchors)
            got = torch.cat([(p - q).reshape(-1) for p, q in zip(new.parameters, start)])
            normal, right = j.T @ j + weight * a.T @ a, j.T @ s.reshape(-1)
            ridge = damping * float(right @ normal @ right / (right @ right))
            exact = torch.linalg.solve(normal + ridge * torch.eye(len(v), dtype=double), right)
            self.assertLess((got - exact).norm() / exact.norm(), 1e-3)                  # the stated objective, always
            error.append(float((got - delta).norm() / delta.norm()))
        self.assertTrue(error[0] > error[1] > error[2] and error[2] < 0.02, error)      # and its limit
        self.assertLess(left.abs().max(), 1e-3)
        self.assertLess((a @ got).norm(), 1e-3 * s.norm())

    def test_linear_modulation_is_the_closed_form(self):
        """(sum N^T G N + ridge)^-1 sum N^T G s, with the residual that no context explains."""
        model, z, s, m = network(hidden=2), gaussian(12, 2), 0.1 * gaussian(12, 5, seed=2), gaussian(3, 5, seed=4)
        metric = PullbackMetric(Everywhere(lambda h: h @ m.T), 0.8)
        n, v, *_ = self.dense(model, Modulated, z, lambda h: h)
        g = torch.block_diag(*metric.dense(model.decode(z)))
        right, gram = n.T @ g @ s.reshape(-1), n.T @ g @ n
        ridge = 1e-3 * float(right @ gram @ right / (right @ right))
        c = torch.linalg.solve(gram + ridge * torch.eye(len(v), dtype=double), right)
        new, left = linear_step(model, "modulation", z, s, {"anchor_weight": 1.0, "damping": 1e-3, "iterations": 2000}, metric=metric)
        torch.testing.assert_close(new.parameters[0][0], c, rtol=1e-5, atol=1e-8)
        torch.testing.assert_close(left, s - (n @ c).reshape(s.shape), rtol=1e-5, atol=1e-8)
        self.assertGreater(left.norm(), 0.1 * s.norm())             # 8 numbers cannot explain 60

    def test_pinned_codes_keep_their_meaning_and_free_ones_slide(self):
        torch.manual_seed(0)
        z = gaussian(400, 2)
        surface = lambda c, bump=0.0: torch.stack([c[:, 0], c[:, 1], 0.3 * torch.sin(2 * c[:, 0]) + bump * torch.exp(-(c ** 2).sum(1))], 1)
        m = fit_manifold(surface(z), surface(gaussian(200, 2, seed=1)), 2, {"hidden": 32, "batch": 400, "lr": 3e-3, "steps": 1500})
        old = m.decoder
        x = surface(gaussian(300, 2, seed=2), 0.5)
        fit = nearest_fit(old, x, m.encode(x)[:, None], 1e-9)
        cfg = {**CFG["update"], "steps": 400}
        slides = {}
        for free in (False, True):
            new = update(m.model, "weights", fit.z, x, cfg, free=free)
            after = nearest_fit(new, x, fit.z[:, None], 1e-9).distance
            self.assertLess(after.pow(2).mean(), 0.2 * fit.distance.pow(2).mean())
            slides[free] = float(split_change(old, new, fit.z)[1].norm(dim=1).mean())
        self.assertLess(slides[False], 0.5 * slides[True])

    def test_split_change_and_tilt(self):
        plane = Everywhere(lambda z: torch.cat([z, 0 * z[..., :1]], -1))
        moved = Everywhere(lambda z: torch.cat([z + torch.tensor([0.2, 0.0], dtype=double), 0 * z[..., :1] + 0.5 + z[..., :1]], -1))
        z = gaussian(7, 2)
        normal, along = split_change(plane, moved, z)
        torch.testing.assert_close(along, torch.tensor([[0.2, 0.0, 0.0]], dtype=double).expand(7, -1))
        torch.testing.assert_close(normal[:, 2], 0.5 + z[:, 0])
        torch.testing.assert_close(tilt(tangent(plane, z), tangent(moved, z)), torch.full((7,), 45.0, dtype=double))


class TestShellEnergy(unittest.TestCase):
    def test_bending_is_the_change_of_the_unit_normal_in_codimension_one(self):
        for angle in (1e-2, 1e-3):
            old = torch.tensor([[[1.0, 0], [0, 1], [0, 0]]], dtype=double)
            new = torch.tensor([[[math.cos(angle), 0], [0, 1], [math.sin(angle), 0]]], dtype=double)
            change = (math.sin(angle) ** 2 + (1 - math.cos(angle)) ** 2)            # |n' - n|^2, no stretching here
            self.assertAlmostEqual(float(shell_energy(old, new)) / change, 1, delta=angle)

    def test_stretching_and_invariance(self):
        old, new = gaussian(5, 9, 3), gaussian(5, 9, 3, seed=1)
        torch.testing.assert_close(shell_energy(old, old), torch.zeros(5, dtype=double), atol=1e-10, rtol=0)
        torch.testing.assert_close(shell_energy(old, 1.1 * old), torch.full((5,), 3 * 0.21 ** 2, dtype=double))
        turn, codes = torch.linalg.qr(gaussian(9, 9, seed=2))[0], gaussian(3, 3, seed=3)
        torch.testing.assert_close(shell_energy(turn @ old, turn @ new), shell_energy(old, new))            # rigid motion
        torch.testing.assert_close(shell_energy(old @ codes, new @ codes), shell_energy(old, new))          # other coordinates
        planes = (projector(new) - projector(old)).pow(2).sum((1, 2)) / 2
        metric = old.transpose(1, 2) @ old
        stretch = torch.linalg.solve(metric, new.transpose(1, 2) @ new - metric)
        torch.testing.assert_close(shell_energy(old, new), planes + torch.einsum("nij,nji->n", stretch, stretch))


class TestDiagnosis(unittest.TestCase):
    """A flat surface in 12 dimensions: the first two are codes, the others normal."""

    decoder = Everywhere(lambda z: torch.cat([z, torch.zeros(*z.shape[:-1], 10, dtype=z.dtype)], -1))

    def sample(self, shift, scenes=60, steps=12, seed=0, context=None):
        g = np.random.default_rng(seed)
        z = torch.as_tensor(g.normal(size=(scenes * steps, 2)))
        scene = np.repeat(np.arange(scenes), steps) + 1000 * seed
        v = torch.as_tensor(np.concatenate([np.zeros((len(z), 2)), 0.1 * g.normal(size=(len(z), 10))], 1))
        v[:, 2:] += torch.as_tensor(shift(z.numpy(), np.repeat(np.arange(scenes), steps), g))
        return Displaced(v, z, scene, None if context is None else context(np.repeat(np.arange(scenes), steps)))

    def verdict(self, shift, **kw):
        gap = kw.pop("gap", None)
        return diagnose(self.sample(shift, seed=1, **kw), self.sample(self.nothing), self.decoder, CFG["diagnosis"], gap)

    nothing = staticmethod(lambda z, e, g: np.zeros((len(z), 10)))
    bump = staticmethod(lambda z, e, g: np.exp(-(z ** 2).sum(1, keepdims=True) / 4) * np.eye(10)[:1])

    def test_the_four_verdicts(self):
        sign = lambda e: np.where(e % 2, 1.0, -1.0)[:, None]
        switched = lambda z, e, g: sign(e) * self.bump(z, e, g)
        unknown = lambda z, e, g: g.normal(size=(len(z), 1)) * np.eye(10)[:1]
        none, bend = self.verdict(self.nothing), self.verdict(self.bump)
        context = self.verdict(switched, context=lambda e: e % 2)
        grow = self.verdict(unknown, context=lambda e: e % 2)
        self.assertEqual([r["verdict"] for r in (none, bend, context, grow)], ["no change", "bend", "modulate", "expand"])
        self.assertAlmostEqual(none["tau"], 1, delta=0.1)
        self.assertTrue(math.isnan(none["left_q"]))
        self.assertGreater(context["left_q"], 0.9)                  # the footpoint alone explains nothing of it
        self.assertEqual(grow["directions"], 1)
        self.assertEqual(self.verdict(switched)["verdict"], "expand")       # without a context it cannot be told apart

    def test_a_constant_offset_per_episode_counts_as_context(self):
        offset = lambda z, e, g: np.random.default_rng(5).normal(size=(e.max() + 1, 1))[e] * np.eye(10)[:1]
        out = self.verdict(offset, steps=40, gap=3)
        self.assertEqual(out["verdict"], "modulate")
        self.assertLess(out["left_qc"], 0.25)

    def test_steps_of_one_scene_never_explain_each_other(self):
        data = self.sample(self.nothing, scenes=15, steps=8)
        rows = neighbours(data, data, 10)
        self.assertTrue((data.scene[rows.numpy()] != data.scene[:, None]).all())
        self.assertTrue(all(len(set(data.scene[r])) == 10 for r in rows.numpy()))           # ten different scenes
        few = neighbours(data, data, 20)
        self.assertEqual(int((few < 0).sum()) if few.shape[1] == 15 else 120, 120)           # 14 others, the rest is marked
        with_context = data._replace(context=data.scene % 3)
        near = neighbours(with_context, with_context, 3, same_context=True).numpy()
        self.assertTrue((with_context.context[near] == with_context.context[:, None]).all())

    def test_neighbours_match_brute_force(self):
        data = self.sample(self.nothing, scenes=9, steps=5)
        for chunk in (7, 1000):
            rows = neighbours(data, data, 4, chunk=chunk)
            for i in range(len(data.z)):
                best = {}
                for j in range(len(data.z)):
                    if data.scene[j] != data.scene[i]:
                        gap = float((data.z[i] - data.z[j]).norm())
                        best[data.scene[j]] = min(best.get(data.scene[j], (9e9, -1)), (gap, j))
                self.assertEqual(rows[i].tolist(), [j for _, j in sorted(best.values())[:4]])

    def test_missing_neighbours_predict_zero(self):
        data = self.sample(self.nothing, scenes=2, steps=3)
        self.assertTrue(torch.equal(predicted(data, torch.full((6, 2), -1)), torch.zeros(6, 12, dtype=double)))
        torch.testing.assert_close(predicted(data, torch.tensor([[3, -1]] * 6))[0], data.v[3])

    def test_the_past_of_an_episode_is_causal(self):
        left, scene = gaussian(30, 4), np.repeat([0, 1], [18, 12])
        out = own_past(left, scene, 5)
        changed = left.clone()
        changed[10:] += 100
        torch.testing.assert_close(own_past(changed, scene, 5)[:15], out[:15])              # step 14 sees steps 0 to 9
        self.assertTrue(torch.equal(out[:5], torch.zeros(5, 4, dtype=double)) and torch.equal(out[18:23], torch.zeros(5, 4, dtype=double)))
        torch.testing.assert_close(out[9], left[:5].mean(0))
        torch.testing.assert_close(out[25], left[18:21].mean(0))

    def test_planted_changes_get_the_right_verdict(self):
        plain = self.sample(self.nothing, scenes=40, steps=40, seed=1)
        self.assertEqual(position(plain.scene)[38:43].tolist(), [38, 39, 0, 1, 2])
        for kind, verdict in (("bend", "bend"), ("offset per episode", "modulate"), ("new factor", "expand")):
            data = plant(plain, self.decoder, kind)
            torch.testing.assert_close((data.v - plain.v)[:, :2], torch.zeros(1600, 2, dtype=double), atol=1e-12, rtol=0)
            out = diagnose(data, self.sample(self.nothing, steps=40), self.decoder, CFG["diagnosis"], 3)
            self.assertAlmostEqual(out["tau"], 2, delta=0.2)
            self.assertEqual(out["verdict"], verdict)

    def test_reach_of_a_circle_is_its_radius(self):
        circle = Everywhere(lambda z: 1.7 * torch.cat([z.cos(), z.sin()], -1))
        z = torch.linspace(0, 2 * math.pi, 401, dtype=double)[:-1, None]
        torch.testing.assert_close(local_reach(circle, z[:20], circle(z[:, None])[:, 0]), torch.full((20,), 1.7, dtype=double), rtol=1e-6, atol=0)


class TestDirectionField(unittest.TestCase):
    def test_a_turning_direction_needs_one_coordinate(self):
        decoder = TestDiagnosis.decoder
        z = gaussian(600, 2)
        turn = torch.stack([torch.cos(z[:, 0]), torch.sin(z[:, 0])], 1)
        logs = torch.cat([torch.zeros(600, 2, dtype=double), gaussian(600, 1, seed=1) * turn, torch.zeros(600, 8, dtype=double)], 1)
        field = fit_directions(decoder, z, logs, np.arange(600) // 10, 1, {"hidden": 32, "lr": 1e-2, "steps": 600})
        flat, left = PullbackMetric(Everywhere(lambda h: h), 0.0), {}
        for name, w in (("field", field), ("shared", learn_basis(logs, 1))):
            plus = ExpandedDecoder(decoder, flat, w, 2)
            eta, frame = plus.coordinates(z, logs)
            self.assertLess((frame.basis.transpose(1, 2) @ frame.jacobian).abs().max(), 1e-9)
            torch.testing.assert_close(frame.basis.norm(dim=1), torch.ones(600, 1, dtype=double))
            left[name] = float((logs - (frame.basis @ eta[:, :, None])[:, :, 0]).pow(2).sum() / logs.pow(2).sum())
        self.assertLess(left["field"], 0.05)
        self.assertGreater(left["shared"], 0.3)


class TestOrthonormal(unittest.TestCase):
    def test_product_with_a_broadcast_difference(self):
        """This crashed the whole process in PyTorch 2.4.1 on a Mac when the factor of qr was used directly."""
        basis = orthonormal(gaussian(64, 3, 2))
        gap = gaussian(4000, 3)[None] - gaussian(64, 1, 3, seed=1)
        torch.testing.assert_close(gap @ basis, torch.einsum("nkd,nda->nka", gap, basis.clone()))


class TestTaskMetric(unittest.TestCase):
    def test_information_coordinates_give_the_kl_divergence(self):
        heads = PredictionHeads(Decoders(128, [5, 10]), fake_episodes((4,)).node_mask)
        q, v = gaussian(3, 128), 1e-3 * gaussian(3, 128, seed=1)
        def kl(a, b):
            numbers = lambda h: torch.nn.functional.linear(h, *heads.numbers)
            p, r = (torch.nn.functional.linear(h, *heads.flags).sigmoid() for h in (a, b))
            return ((numbers(a) - numbers(b)) ** 2).sum(1) / 2 + (p * (p / r).log() + (1 - p) * ((1 - p) / (1 - r)).log()).sum(1)
        metric = PullbackMetric(Everywhere(heads.information), 1.0)
        fisher = metric.norm(q, v) ** 2 - (v ** 2).sum(1)
        torch.testing.assert_close(fisher / 2, kl(q, q + v), rtol=2e-3, atol=0)

    def test_selecting_rows_keeps_their_contexts(self):
        context = Everywhere(lambda h: 2 * h)
        heads = PredictionHeads(Decoders(128, [5, 10]), fake_episodes((4,)).node_mask)
        h = gaussian(5, 1, 128)
        inner = Informed(context, heads)
        torch.testing.assert_close(inner.select(torch.tensor([3, 1]))(h[[3, 1]]), inner(h)[[3, 1]])


class TestTransitions(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(0)
        def walk(n, steps=40):              # turns counterclockwise, so the direction of time matters
            out = []
            for _ in range(n):
                a = g.uniform(0, 2 * math.pi) + 0.2 * np.arange(steps)
                out.append(np.stack([np.cos(a), np.sin(a)], 1) + 0.02 * g.normal(size=(steps, 2)))
            return torch.as_tensor(np.concatenate(out)), np.repeat(np.arange(n), steps)
        self.walk = walk
        self.model = fit_transitions(*walk(60), *walk(15), {"lag": 2, "hidden": 32, "lr": 3e-3, "steps": 500})

    def test_pairs_stay_inside_an_episode(self):
        self.assertEqual(pairs([0, 0, 0, 1, 1, 2], 2).tolist(), [0])
        self.assertEqual(pairs([0, 0, 0, 1, 1, 2], 1).tolist(), [0, 1, 3])

    def test_reversed_time_is_surprising_though_every_state_is_familiar(self):
        z, episode = self.walk(20)
        back = np.concatenate([np.flatnonzero(episode == e)[::-1] for e in range(20)]).copy()
        forward, reverse = self.model.surprise(z, episode), self.model.surprise(z[torch.as_tensor(back)], episode)
        self.assertGreater(reverse.mean(), forward.mean() + 2)

    def test_scores_use_no_later_step(self):
        z, episode = self.walk(2)
        changed = z.clone()
        changed[25:40] += 5
        a, b = self.model.surprise(z, episode), self.model.surprise(changed, episode)
        np.testing.assert_allclose(a[:25], b[:25])
        np.testing.assert_allclose(a[40:], b[40:])
        self.assertGreater(np.abs(a[25:27] - b[25:27]).min(), 1)
        self.assertEqual(self.model.surprise(z[:2], np.zeros(2)).tolist(), [0.0, 0.0])      # too short for a score


class TestStream(unittest.TestCase):
    def test_context_choice_is_causal_and_accumulates(self):
        squared, episode = np.random.default_rng(0).random((30, 3)), np.repeat([0, 1], 15)
        pick = choose_contexts(squared, episode)
        later = squared.copy()
        later[9:15] = later[9:15, ::-1] * 50
        np.testing.assert_array_equal(choose_contexts(later, episode)[:9], pick[:9])
        np.testing.assert_array_equal(choose_contexts(later, episode)[15:], pick[15:])
        self.assertEqual(pick[7], squared[:8].sum(0).argmin())
        self.assertEqual(choose_contexts(np.ones((3, 2)), [0, 0, 0]).tolist(), [0, 0, 0])

    def test_alarm_limit_keeps_its_false_alarm_rate_and_finds_a_shift(self):
        rng = np.random.default_rng(1)
        c = rng.gamma(4.0, size=400)
        limit, fired = cusum_limit(c, 0.5, 100, 0.05), 0
        for _ in range(300):
            alarm = Cusum(c.mean(), c.std(), 0.5, limit)
            fired += any([alarm.add(s) for s in rng.gamma(4.0, size=100)])
        self.assertLess(fired / 300, 0.11)
        alarm = Cusum(c.mean(), c.std(), 0.5, limit)
        self.assertLess(next(i for i in range(100) if alarm.add(rng.gamma(4.0) + 3 * c.std())), 8)

    def test_anchors_near_alarmed_codes_are_let_go(self):
        codes = gaussian(400, 2)
        self.assertEqual(len(away(codes, codes[:0], 5)), 400)
        kept = away(codes, torch.zeros(1, 2, dtype=double), 5)
        self.assertTrue(380 < len(kept) < 400)
        self.assertGreater(kept.norm(dim=1).min(), codes.norm(dim=1).min())

    def test_more_coordinates_do_not_win_on_familiar_states(self):
        decoder, z = TestDiagnosis.decoder, gaussian(3000, 2)
        noise = torch.cat([torch.zeros(3000, 2, dtype=double), 0.1 * gaussian(3000, 10, seed=1)], 1)
        moved = noise.clone()
        moved[:, 2] += gaussian(3000, seed=2)
        plain, grown = Surface(decoder, 2), Surface(decoder, 2, torch.eye(12, dtype=double)[:, 2:3])
        solver, start = CFG["solver"], z[:, None]
        plain.calibrate(*plain.explain(decoder(z[:, None])[:, 0] + noise, start, 1e-9, solver))
        grown.calibrate(*grown.explain(decoder(z[:, None])[:, 0] + moved, start, 1e-9, solver))
        for shift, winner in ((noise, plain), (moved, grown)):
            x = decoder(z[:, None])[:, 0] + shift
            cost = {s: float(s.cost(*s.explain(x, start, 1e-9, solver), 12).mean()) for s in (plain, grown)}
            self.assertIs(min(cost, key=cost.get), winner)

    def test_learner_adds_a_context_and_recalls_the_familiar_surface(self):
        g = np.random.default_rng(0)
        surface = lambda c: np.concatenate([c, 0.3 * np.sin(2 * c[:, :1]), np.zeros((len(c), 5))], 1)
        def episode(shift=0.0, steps=25):
            c = 0.6 * g.normal(size=(1, 2)) + np.cumsum(0.15 * g.normal(size=(steps, 2)), 0)
            x = surface(c) + 0.03 * g.normal(size=(steps, 8))
            x[:, 4] += shift * np.exp(-(c ** 2).sum(1) / 2)         # a bump: a function of the footpoint
            return torch.as_tensor(x)
        many = lambda n: (torch.cat([episode() for _ in range(n)]), np.repeat(np.arange(n), 25))
        (train, e_train), (val, e_val), (cal, e_cal) = many(80), many(20), many(30)
        m = fit_manifold(train, val, 2, {"hidden": 32, "batch": 512, "lr": 3e-3, "steps": 1500})
        motion = fit_transitions(m.codes, e_train, m.encode(val), e_val, {"lag": 1, "hidden": 16, "lr": 3e-3, "steps": 200})
        cfg = {**CFG, "update": {**CFG["update"], "steps": 500}, "stream": {**CFG["stream"], "buffer": 12}}
        learner = Learner(m.model, (cal, e_cal, e_cal), motion, cfg, m.zero)
        codes = m.codes[:50]
        before = learner.surfaces[0].decoder(codes[:, None]).clone()
        for i, shift in enumerate([0.0] * 10 + [0.6] * 25 + [0.0] * 25):
            learner.observe(episode(shift), i)
        events = [(a["episode"], a["event"]) for a in learner.log if a["event"]]
        self.assertTrue(10 <= events[0][0] <= 13 and events[0][1] == "shape alarm", events)
        self.assertEqual(events[1][1], "bend", events)
        self.assertEqual([s.name for s in learner.surfaces], ["familiar", "context 1"])
        self.assertIn("recall familiar", [e for _, e in events])
        self.assertTrue(torch.equal(learner.surfaces[0].decoder(codes[:, None]), before))
        pick, _, squared = learner.infer(torch.cat([episode(0.6), episode()]), np.repeat([0, 1], 25))
        self.assertGreater((pick[10:25] == 1).mean(), 0.8)
        self.assertGreater((pick[35:] == 0).mean(), 0.8)


    def test_a_new_motion_raises_one_alarm_and_is_remembered(self):
        """The states stay the same and only the order of time is reversed. The new model must not alarm in its own regime."""
        g = np.random.default_rng(0)
        def episode(turn=1, steps=40):
            a = g.uniform(0, 2 * math.pi) + turn * np.cumsum(0.2 + 0.1 * g.normal(size=steps))
            r = 0.7 + 0.1 * g.normal(size=steps)
            x = np.stack([r * np.cos(a), r * np.sin(a), 0.3 * np.sin(2 * r * np.cos(a)), 0 * a, 0 * a, 0 * a], 1)
            return torch.as_tensor(x + 0.02 * g.normal(size=x.shape))
        many = lambda n: (torch.cat([episode() for _ in range(n)]), np.repeat(np.arange(n), 40))
        (train, e_train), (val, e_val), (cal, e_cal) = many(80), many(20), many(40)
        m = fit_manifold(train, val, 2, {"hidden": 32, "batch": 512, "lr": 3e-3, "steps": 1000})
        motion = fit_transitions(m.codes, e_train, m.encode(val), e_val, {**CFG["transitions"], "steps": 600})
        learner = Learner(m.model, (cal, e_cal, e_cal), motion, CFG, m.zero)
        for i, turn in enumerate([1] * 10 + [-1] * 40 + [1] * 30):
            learner.observe(episode(turn), i)
        events = [(a["episode"], a["event"]) for a in learner.log if a["event"]]
        self.assertEqual([e for _, e in events], ["motion alarm", "new motion", "motion alarm", "recall motion"], events)
        self.assertTrue(10 <= events[0][0] <= 13 and 50 <= events[2][0] <= 56, events)
        self.assertEqual(len(learner.surfaces), 1)


class TestScript(unittest.TestCase):
    def test_running_mean_is_causal_and_stays_in_its_episode(self):
        scores = np.array([np.nan, 1.0, 3.0, 5.0, np.nan, 7.0])
        np.testing.assert_allclose(settle(scores, np.array([0, 4, 6]), 2), [1, 1, 2, 4, 7, 7])
        self.assertEqual(settle(np.array([np.nan, np.nan]), np.array([0, 2]), 2).tolist(), [0, 0])

    def test_prediction_errors_are_known_only_after_the_horizon(self):
        episodes = fake_episodes((30, 14))
        token = torch.randn(44, 128)

        class Run:
            cfg, device = {"adaptation": {"horizon": 10}}, "cpu"
            decoders = Decoders(128, [5, 10]).eval().requires_grad_(False)

        out = foretold(Run, episodes, token)
        self.assertEqual(np.flatnonzero(np.isnan(out)).tolist(), list(range(10)) + list(range(30, 40)))
        changed = token.clone()
        changed[5] += 10
        self.assertEqual(np.flatnonzero(~np.isclose(foretold(Run, episodes, changed), out, equal_nan=True)).tolist(), [15])

    def test_paired_differences(self):
        g = np.random.default_rng(0)
        level = g.normal(size=40)
        rows = [{"c": "a", "update": n, "scene": i, "value": level[i] + shift} for n, shift in ((NONE, 0.0), ("other", 0.5)) for i in range(40)]
        table = differences(pd.DataFrame(rows), ["c"], "update", {"minus_none": NONE}).set_index("update")
        self.assertAlmostEqual(table.minus_none["other"], 0.5)
        self.assertAlmostEqual(table.minus_none_high["other"], 0.5)         # scenes cancel, so the interval is tight
        self.assertTrue(math.isnan(table.minus_none[NONE]))

    def test_settings_name_real_conditions(self):
        current, base = load_config(ROOT / CFG["base"])
        used = set(CFG["real"]["diagnosis_conditions"]) | {b for b, _ in CFG["real"]["stream"]["blocks"]}
        self.assertLessEqual(used, set(base["conditions"]) | set(scored_conditions(current, base)))


if __name__ == "__main__":
    unittest.main()
