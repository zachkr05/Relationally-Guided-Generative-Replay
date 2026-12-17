"""
Tests of the normal-geodesics experiment

    python -m unittest tests.test_normal_geodesics -v

Everything here is synthetic: analytic cases with known solutions, and random episodes or untrained networks in the
shape of the real ones. Only TestRecordedData reads recorded episodes; it is skipped when they are missing.
"""
import copy
import hashlib
import math
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from evaluate_normal_geodesics import add_p_values, check_separate
from geodesics.detectors import Reference, Rule, Setting, color_side_grasps, hidden_states, query_batches, subset
from geodesics.downstream import PredictionHeads, RemainingBlocks
from geodesics.lbfgs import CONVERGED, STATUS, ZERO, minimize
from geodesics.manifold import fit_manifold
from geodesics.metric import Everywhere, PullbackMetric
from geodesics.normal_bundle import ExpandedDecoder, learn_basis, random_basis
from geodesics.readout import choose_steps, fit_readout, future_labels
from geodesics.solver import (PathProblem, frozen_metric_distance, nearest_fit, ok, point_to_manifold, solve_gram, tangent,
                              whitening)
from novelty.episodes import GOAL, GRASPED, TARGET, collate, load_set
from tests.test_memory_novelty import fake_episodes, frozen_extractor
from train_memory_tokenizer import Decoders

ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "configs/normal_geodesics.yaml") as f:
    CFG = yaml.safe_load(f)
with open(ROOT / CFG["base"]) as f:
    BASE = yaml.safe_load(f)
double = torch.float64
EXACT = math.sqrt(5) / 2 + math.asinh(2) / 4        # integral of sqrt(1 + 4 x^2) from 0 to 1


def affine(n=40, dim=9, d=3, m=5, seed=0):
    """D(z) = A z + b and F(h) = C h, with queries."""
    g = torch.Generator().manual_seed(seed)
    a, b, c, y = (torch.randn(*s, generator=g, dtype=double) for s in ((dim, d), (dim,), (m, dim), (n, dim)))
    return a, b, c, 3 * y, Everywhere(lambda z: z @ a.T + b), Everywhere(lambda h: h @ c.T)


class TestAnalyticGeodesics(unittest.TestCase):
    def test_lam_zero_is_the_euclidean_projection(self):
        a, b, _, y, decoder, _ = affine()
        z = torch.linalg.lstsq(a, (y - b).T).solution.T
        far = torch.randn(len(y), 1, 3, dtype=double)                       # a start that is not the solution
        fit = nearest_fit(decoder, y, far, 1e-9)
        torch.testing.assert_close(fit.z, z, atol=1e-6, rtol=0)
        metric = PullbackMetric(Everywhere(torch.sin), 0.0)                 # F must not matter
        g = point_to_manifold(decoder, metric, y, far[:, 0], 1e-9, 8, gtol=1e-9)
        torch.testing.assert_close(g.z, z, atol=1e-6, rtol=0)
        torch.testing.assert_close(g.length, (y - b - z @ a.T).norm(dim=1))
        torch.testing.assert_close(frozen_metric_distance(decoder, metric, y, fit.z), g.length)

    def test_lam_zero_on_a_curved_manifold(self):
        decoder = Everywhere(lambda z: torch.cat([z.cos(), z.sin()], -1))   # unit circle
        y = torch.tensor([[3.0, 0.0], [0.3, 0.4], [0.0, -2.0]], dtype=double)
        g = point_to_manifold(decoder, PullbackMetric(Everywhere(torch.sin), 0.0), y, torch.tensor([[0.5], [0.5], [-1.0]], dtype=double), 1e-9)
        torch.testing.assert_close(g.length, (y.norm(dim=1) - 1).abs())
        torch.testing.assert_close(g.q, y / y.norm(dim=1, keepdim=True), atol=1e-5, rtol=0)

    def test_affine_case_matches_the_constant_metric_solution(self):
        a, b, c, y, decoder, downstream = affine()
        for lam in (1.0, 5.0):
            G = torch.eye(9, dtype=double) + lam ** 2 * c.T @ c
            z = (torch.linalg.pinv(a.T @ G @ a) @ a.T @ G @ (y - b).T).T
            r = y - b - z @ a.T
            exact = torch.einsum("ni,ij,nj->n", r, G, r).sqrt()
            metric = PullbackMetric(downstream, lam)
            fit = nearest_fit(decoder, y, torch.zeros(len(y), 1, 3, dtype=double), 1e-9)
            g = point_to_manifold(decoder, metric, y, fit.z, 1e-9, 8, gtol=1e-8)
            self.assertTrue(ok(g.status).all())
            torch.testing.assert_close(g.z, z, atol=1e-6, rtol=0)
            torch.testing.assert_close(g.length, exact)
            torch.testing.assert_close(g.log, r, atol=1e-5, rtol=0)         # the log map of a constant metric is y - q
            torch.testing.assert_close(g.speed, exact)
            self.assertLess(float((a.T @ G @ g.log.T).abs().max()), 1e-5)   # J_D^T G v = 0
            self.assertLess(float(g.tangency.max()), 1e-6)
            self.assertGreater(float((fit.z - z).abs().max()), 1e-2)        # the Euclidean fit is a different point
            torch.testing.assert_close(frozen_metric_distance(decoder, metric, y, fit.z), exact)

    def test_parabola_converges_to_the_integral(self):
        decoder = Everywhere(lambda z: torch.cat([torch.zeros_like(z), z], -1))             # the line x = 0
        metric = PullbackMetric(Everywhere(lambda h: h[..., :1] ** 2), 1.0)
        y, start = torch.tensor([[1.0, 0.0]], dtype=double), torch.tensor([[0.7]], dtype=double)
        self.assertAlmostEqual(EXACT, 1.47894, places=5)
        lifted = metric.lift(torch.tensor([[[0.0, 0.0], [1.0, 0.0]]], dtype=double))[0]
        self.assertAlmostEqual(float((lifted[1] - lifted[0]).norm()), math.sqrt(2), places=12)
        error, uneven, speed = [], [], []
        for knots in (4, 8, 16, 32, 64):
            g = point_to_manifold(decoder, metric, y, start, 1e-9, knots, gtol=1e-8)
            self.assertEqual(int(g.status), CONVERGED)
            self.assertLess(float(g.z.abs()), 1e-6)
            self.assertLess(float(g.tangency), 1e-6)
            self.assertTrue(math.sqrt(2) < float(g.length) < EXACT)                         # chords are shorter than the curve
            error.append(EXACT - float(g.length)), uneven.append(float(g.unevenness)), speed.append(abs(float(g.speed) / EXACT - 1))
        self.assertLess(error[-1], 1e-4)
        for values in (error, uneven):                                                     # second order: a quarter per doubling
            self.assertTrue(all(0.2 < b / a < 0.3 for a, b in zip(values[1:], values[2:])), values)
        self.assertLess(speed[-1], 2e-3)
        self.assertTrue(all(b < a for a, b in zip(speed, speed[1:])))
        velocity = g.path.diff(dim=1)[0] * 64                                              # constant speed along the path
        mid = (g.path[0, 1:] + g.path[0, :-1]) / 2
        torch.testing.assert_close((velocity[:, 0] ** 2 * (1 + 4 * mid[:, 0] ** 2)).sqrt(), torch.full((64,), EXACT, dtype=double), rtol=1e-3, atol=0)

    def test_velocity_estimate_is_second_order(self):
        # the same surface, but from the line x = 0.5, where the path accelerates right from the start
        decoder = Everywhere(lambda z: torch.cat([torch.full_like(z, 0.5), z], -1))
        metric = PullbackMetric(Everywhere(lambda h: h[..., :1] ** 2), 1.0)
        arc = lambda x: x * math.sqrt(1 + 4 * x * x) / 2 + math.asinh(2 * x) / 4
        length, error = arc(1.5) - arc(0.5), []
        for knots in (16, 32, 64):
            g = point_to_manifold(decoder, metric, torch.tensor([[1.5, 0.0]], dtype=double), torch.zeros(1, 1, dtype=double), 1e-9, knots, gtol=1e-8)
            error.append(abs(float(g.log[0, 0]) - length / math.sqrt(2)))       # exact: speed `length` in a metric of 2 at x = 0.5
            self.assertAlmostEqual(float(g.speed), math.sqrt(2) * float(g.log[0, 0]), places=9)
        self.assertLess(error[-1], 1e-3)
        self.assertTrue(all(b < 0.3 * a for a, b in zip(error, error[1:])), error)

    def test_the_result_is_optimized_and_not_the_straight_line(self):
        torch.manual_seed(0)
        a, b, _, y, decoder, _ = affine(n=20)
        metric = PullbackMetric(Everywhere(lambda h: torch.sin(2 * h)), 2.0)
        fit = nearest_fit(decoder, y, torch.zeros(20, 1, 3, dtype=double), 1e-9)
        g = point_to_manifold(decoder, metric, y, fit.z, 1e-9, 16)
        done = ok(g.status)
        self.assertTrue(done.float().mean() > 0.9)
        self.assertTrue((g.length[done] < g.straight[done]).all())
        self.assertTrue((fit.distance[done] <= g.length[done] + 1e-9).all())                # G >= I
        self.assertTrue((g.length ** 2 <= g.energy * (1 + 1e-12)).all())                    # Cauchy-Schwarz
        # moving any interior knot or the starting code raises the energy
        problem = PathProblem(decoder, metric, y, g.z, whitening(tangent(decoder, g.z)), 16)
        line = g.q[:, None] + torch.arange(1, 16, dtype=double)[:, None] / 16 * (y - g.q)[:, None]
        bend = torch.linalg.solve(problem.basis, (g.path[:, 1:16] - line))
        x = torch.cat([torch.zeros(20, 3, dtype=double), bend.reshape(20, -1)], 1)
        torch.testing.assert_close(problem.energy(x), g.energy)
        for _ in range(5):
            self.assertTrue((problem.energy(x + 1e-2 * torch.randn_like(x)) > g.energy)[done].all())

    def test_agrees_with_another_optimizer(self):
        decoder = Everywhere(lambda z: torch.cat([z, torch.sin(z)], -1))
        metric = PullbackMetric(Everywhere(lambda h: h[..., :1] * h[..., 1:]), 1.0)
        y = torch.tensor([[0.2, 1.5]], dtype=double)
        fit = nearest_fit(decoder, y, torch.tensor([[[0.0]]], dtype=double), 1e-9)
        ours = point_to_manifold(decoder, metric, y, fit.z, 1e-9, 6, gtol=1e-8)
        z, knots = fit.z.clone().requires_grad_(True), (fit.q + torch.arange(1, 6, dtype=double)[:, None] / 6 * (y - fit.q)).requires_grad_(True)
        optimizer = torch.optim.LBFGS([z, knots], max_iter=500, tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn="strong_wolfe")

        def energy():
            lifted = metric.lift(torch.cat([decoder(z[None])[0], knots, y])[None])
            return 6 * (lifted.diff(dim=1) ** 2).sum()

        def closure():
            optimizer.zero_grad()
            e = energy()
            e.backward()
            return e
        optimizer.step(closure)
        torch.testing.assert_close(ours.energy[0], energy().detach(), rtol=1e-8, atol=0)
        torch.testing.assert_close(ours.z, z.detach(), atol=1e-5, rtol=0)

    def test_zero_distance(self):
        decoder = Everywhere(lambda z: torch.cat([z, z ** 2, z.sin()], -1))
        metric = PullbackMetric(Everywhere(torch.tanh), 1.0)
        z = torch.linspace(-1, 1, 5, dtype=double)[:, None]
        fit = nearest_fit(decoder, decoder(z), z[:, None] + 0.2, 1e-7)
        g = point_to_manifold(decoder, metric, decoder(z), fit.z, 1e-7)
        self.assertTrue((fit.status == ZERO).all() and (g.status == ZERO).all())
        self.assertLess(float(g.length.max()), 1e-6)
        for value in (g.length, g.log, g.speed, g.tangency, g.unevenness):
            self.assertTrue(torch.isfinite(value).all())
        self.assertEqual(float(g.tangency.max()), 0.0)

    def test_rank_deficient_tangent_space(self):
        a = torch.tensor([[1.0, 2.0], [0.0, 0.0], [1.0, 2.0]], dtype=double)                # rank 1 of 2
        decoder, c = Everywhere(lambda z: z @ a.T), torch.tensor([[0.0, 1.0, 1.0]], dtype=double)
        metric = PullbackMetric(Everywhere(lambda h: h @ c.T), 1.0)
        y = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, 5.0]], dtype=double)
        G = torch.eye(3, dtype=double) + c.T @ c
        q = (a @ torch.linalg.pinv(a.T @ G @ a) @ a.T @ G @ y.T).T
        g = point_to_manifold(decoder, metric, y, torch.ones(2, 2, dtype=double), 1e-9, gtol=1e-9)
        self.assertTrue(ok(g.status).all())
        torch.testing.assert_close(g.q, q, atol=1e-6, rtol=0)                               # z is not unique, q is
        torch.testing.assert_close(g.length, torch.einsum("ni,ij,nj->n", y - q, G, y - q).sqrt())
        self.assertLess(float(g.tangency.max()), 1e-5)
        self.assertEqual(solve_gram((a.T @ G @ a)[None], torch.eye(2, dtype=double)[None])[1].tolist(), [1])


class TestOptimizer(unittest.TestCase):
    def test_every_row_is_solved_on_its_own(self):
        class Bowls:
            def __init__(self, scale, centre):
                self.scale, self.centre = scale, centre

            def energy(self, x):
                return 1 + (self.scale * (x - self.centre) ** 2).sum(1) + (x - self.centre).pow(4).sum(1)

            def select(self, rows):
                return Bowls(self.scale[rows], self.centre[rows])
        torch.manual_seed(0)
        scale, centre = torch.logspace(-1, 3, 30, dtype=double)[:, None] * torch.rand(30, 6, dtype=double) + 0.1, torch.randn(30, 6, dtype=double)
        together = minimize(Bowls(scale, centre), torch.zeros(30, 6, dtype=double), gtol=1e-9)
        self.assertTrue((together.status == CONVERGED).all())
        torch.testing.assert_close(together.x, centre, atol=1e-5, rtol=0)
        alone = minimize(Bowls(scale[7:8], centre[7:8]), torch.zeros(1, 6, dtype=double), gtol=1e-9)
        torch.testing.assert_close(alone.x[0], together.x[7], atol=1e-7, rtol=0)

    def test_failures_are_reported(self):
        class Broken:
            def energy(self, x):
                return (x ** 2).sum(1) * torch.tensor([1.0, float("nan")], dtype=double)[: len(x)]

            def select(self, rows):
                return self
        found = minimize(Broken(), torch.ones(2, 3, dtype=double), max_iter=3)
        self.assertNotIn(int(found.status[1]), (CONVERGED, ZERO))


    def test_stall_in_the_step_that_drops_finished_rows(self):
        class Plateau:
            """Row 3 goes down once and then has a gradient that no step can follow; the other rows are easy."""

            def __init__(self, centre, flat):
                self.centre, self.flat = centre, flat

            def select(self, rows):
                return Plateau(self.centre[rows], self.flat[rows])

            def energy(self, x):
                along = x.sum(1)
                stuck = torch.where(along < 0.5, 5 - along, 4 - along + along.detach())
                return torch.where(self.flat, stuck, ((x - self.centre) ** 2).sum(1) + 1)

        flat = torch.arange(20) == 3
        found = minimize(Plateau(torch.ones(20, 2, dtype=double), flat), torch.zeros(20, 2, dtype=double), 50, 1e-8)
        self.assertEqual(STATUS[found.status[3]], "stalled")
        self.assertTrue((found.status[~flat] == CONVERGED).all())
        torch.testing.assert_close(found.gradient[3], torch.tensor(math.sqrt(2), dtype=double))


class TestTransformerMap(unittest.TestCase):
    """F_c on an untrained tokenizer of the real size and on random episodes."""

    @classmethod
    def setUpClass(cls):
        cls.episodes = fake_episodes()                                                      # 37, 130, 200 and 8 steps
        cls.extract = frozen_extractor(cls.episodes)
        cls.tokenizer = cls.extract.tokenizer
        cls.blocks = RemainingBlocks(cls.tokenizer, CFG["layer"])
        cls.heads = PredictionHeads(Decoders(128, [5, 10]), cls.episodes.node_mask)
        cls.states = hidden_states(cls.extract, cls.episodes, CFG["layer"])
        cls.final = cls.extract(cls.episodes, spaces=("full_memory",))["full_memory"].x

    def context(self, rows, states=None):
        states = states or self.states
        parts = list(query_batches("full_rate", states, np.asarray(rows), self.blocks, self.heads, 10 ** 6))
        return torch.cat([y for _, y, _ in parts]), parts

    def test_reproduces_the_original_forward_pass(self):
        for size in (7, 10 ** 6):
            for at, y, F_c in query_batches("full_rate", self.states, np.arange(375), self.blocks, self.heads, size):
                torch.testing.assert_close(F_c(y[:, None])[:, 0].float(), self.final[at], atol=1e-5, rtol=1e-5)

    def test_matches_the_real_modules_at_other_states_and_depths(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        torch.manual_seed(1)
        for layer in (2, 3):
            x = self.extract(self.episodes, spaces=(f"layer{layer}",))[f"layer{layer}"]
            episode = x.x[x.episode == 1].double()
            t, candidate = 61, episode[61] + torch.randn(128, dtype=double)
            real = copy.deepcopy(self.tokenizer.transformer).double()
            h = torch.cat([episode[:t], candidate[None]])[None]
            with sdpa_kernel(SDPBackend.MATH):
                for block in real.layers[layer:]:
                    h = block(h, src_mask=torch.ones(t + 1, t + 1, dtype=torch.bool).triu(1))
            F_c = RemainingBlocks(self.tokenizer, layer).prefixes([episode]).context([0], [t])
            torch.testing.assert_close(F_c(candidate[None, None])[0, 0], real.norm(h)[0, -1], atol=1e-12, rtol=1e-12)

    def test_derivatives(self):
        torch.manual_seed(0)
        y, ((_, _, F_c),) = self.context([36, 60, 300])[0], [p for p in self.context([36, 60, 300])[1]]
        metric, v, e = PullbackMetric(F_c, 1.7), torch.randn(3, 128, 4, dtype=double), 1e-5
        numeric = (F_c((y[:, :, None] + e * v).transpose(1, 2)) - F_c((y[:, :, None] - e * v).transpose(1, 2))).transpose(1, 2) / (2 * e)
        torch.testing.assert_close(metric.push(y, v), numeric, rtol=1e-6, atol=1e-8)
        jacobian, G = metric.jacobian(y), metric.dense(y)
        torch.testing.assert_close(metric.push(y, v), jacobian @ v)
        torch.testing.assert_close(G, torch.eye(128, dtype=double) + 1.7 ** 2 * jacobian.transpose(1, 2) @ jacobian)
        torch.testing.assert_close(metric.times(y, v), G @ v)
        torch.testing.assert_close(metric.norm(y, v[:, :, 0]), torch.einsum("ni,nij,nj->n", v[:, :, 0], G, v[:, :, 0]).sqrt())
        self.assertGreater(float(torch.linalg.eigvalsh(G).min()), 1 - 1e-9)
        # Psi really is the lift of this metric
        step = metric.lift((y + e * v[:, :, 0])[:, None]) - metric.lift((y - e * v[:, :, 0])[:, None])
        torch.testing.assert_close(step.norm(dim=2)[:, 0] / (2 * e), metric.norm(y, v[:, :, 0]), rtol=1e-6, atol=0)

    def test_later_steps_and_padding_never_enter(self):
        rows, t = np.array([37 + 60]), 60
        y, ((_, _, F_c),) = self.context(rows)[0], self.context(rows)[1]
        changed = {k: copy.copy(v) for k, v in self.states.items()}
        x = changed["full_rate"].x.clone()
        x[37 + t:37 + 130] = 1e3                                                            # this step and everything later
        changed["full_rate"].x = x
        episode = self.states["full_rate"].x[37:167]
        after = self.blocks.prefixes([x[37:167]]).context([0], [t])
        self.assertTrue(torch.equal(F_c(y[:, None]), after(y[:, None])))
        with_longer = self.blocks.prefixes([episode, self.states["full_rate"].x[167:367]]).context([0], [t])
        torch.testing.assert_close(with_longer(y[:, None]), F_c(y[:, None]), atol=1e-12, rtol=1e-12)
        # nothing before the first step: F_c still works, and the prefix does matter later on
        first = self.blocks.prefixes([episode]).context([0], [0])
        self.assertTrue(torch.isfinite(first(y[:, None])).all())
        self.assertGreater(float((first(y[:, None]) - F_c(y[:, None])).abs().max()), 1e-3)

    def test_scores_of_a_step_do_not_depend_on_the_future(self):
        reference = Reference(self.states["full_rate"], self.episodes, self.states["full_rate"].x[:50], {"manifold": {**CFG["manifold"], "steps": 50}}, 0, "cpu")
        episode, cut = self.episodes.episode(2), 90
        for k in ("state", "nodes", "contacts", "prev_action"):
            episode[k] = episode[k].copy()
            episode[k][cut:] += 3
        found = []
        for ep in (self.episodes.episode(2), episode):
            one = self.extract.run(collate([ep]))[0]["layer3"][0]
            F_c = self.blocks.prefixes([one]).context(np.zeros(cut, int), np.arange(cut))
            found.append(reference.scores(one[:cut].double(), F_c, Setting(4, 20, 20, 4), {"1": 1.0}, CFG["solver"])[0])
        for method in found[0]:
            np.testing.assert_array_equal(found[0][method], found[1][method], err_msg=method)

    def test_points_of_a_path_do_not_see_each_other(self):
        y, ((_, _, F_c),) = self.context([50])[0], self.context([50])[1]
        points = y[:, None] + torch.randn(1, 6, 128, dtype=double)
        torch.testing.assert_close(F_c(points)[:, 3:4], F_c(points[:, 3:4]), atol=1e-12, rtol=1e-12)

    def test_gradient_through_the_normal_frame(self):
        # this needs second derivatives of F_c, for which the built-in LayerNorm gives a wrong answer in forward mode
        torch.manual_seed(0)
        y, ((_, _, F_c),) = self.context([36, 60])[0], [p for p in self.context([36, 60])[1]]
        a = torch.randn(128, 3, dtype=double) / 10
        decoder = Everywhere(lambda z: torch.tanh(z @ a.T) * 3)
        plus = ExpandedDecoder(decoder, PullbackMetric(F_c, 4.0), random_basis(128, 1, 0, y), 3)
        x, u, d, e = torch.randn(2, 4, dtype=double), torch.randn(2, 128, dtype=double), torch.randn(2, 4, dtype=double), 1e-5
        value = lambda v: (plus(v[:, None])[:, 0] * u).sum()
        z = x.clone().requires_grad_(True)
        analytic = (torch.autograd.grad(value(z), z)[0] * d).sum()
        torch.testing.assert_close(analytic, (value(x + e * d) - value(x - e * d)) / (2 * e), rtol=1e-6, atol=1e-8)

    def test_no_weight_changes_and_no_gradient_is_kept(self):
        digest = lambda: hashlib.sha256(b"".join(p.numpy().tobytes() for p in self.tokenizer.state_dict().values())).hexdigest()
        before = digest()
        y, ((_, _, F_c),) = self.context([40, 90])[0], [p for p in self.context([40, 90])[1]]
        a = torch.randn(128, 2, dtype=double)
        point_to_manifold(Everywhere(lambda z: z @ a.T), PullbackMetric(F_c, 1.0), y, torch.zeros(2, 2, dtype=double), 1e-9)
        self.assertEqual(before, digest())
        for module in (self.tokenizer, self.blocks.blocks[0].layer, self.blocks.norm):
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in module.parameters()))

    def test_prediction_heads_use_trained_outputs_only(self):
        decoders = Decoders(128, [5, 10])
        heads, h = PredictionHeads(decoders, self.episodes.node_mask), torch.randn(3, 2, 128, dtype=double)     # 5 of 7 nodes exist
        self.assertEqual(heads(h).shape, (3, 2, 5 + 3 + 3 + 16 + 5 * 4 * 8 + 5 * 6 + 1 + 2 * 5 * 4 * 8))
        want = decoders.heads["contacts"](h.float()).sigmoid()[..., :30]
        self.assertLess(float((heads(h)[..., 27 + 160:27 + 190].float() - want).abs().max()), 1e-5)

    def test_stored_states_are_the_right_steps(self):
        stored, full, tokens = self.states["stored_steps"], self.states["full_rate"], self.states["stored_tokens"]
        self.assertEqual(stored.step[stored.episode == 0].tolist(), [7, 15, 23, 31, 36])    # the last stride is partial
        for i in (0, 3, 20):
            e, t = stored.episode[i], stored.step[i]
            row = self.episodes.starts[e] + t
            self.assertTrue(torch.equal(stored.x[i], full.x[row]))
            torch.testing.assert_close(tokens.x[i], self.final[row])


class TestManifold(unittest.TestCase):
    def test_fits_a_curved_surface_and_reports_rank_and_extrapolation(self):
        g = torch.Generator().manual_seed(0)
        u = torch.rand(4000, 2, generator=g) * 2 - 1
        w = torch.randn(6, 20, generator=g)
        surface = lambda u: torch.cat([u, u[:, :1] ** 2, u[:, 1:] * u[:, :1], torch.sin(2 * u)], 1) @ w
        x = surface(u)
        m = fit_manifold(x[:3500], x[3500:], 2, {"hidden": 64, "batch": 256, "steps": 2500, "lr": 3e-3})
        self.assertLess(m.report["val_error_share"], 0.01)
        self.assertEqual((m.report["jacobian_rank_min"], m.report["jacobian_full_rank_share"]), (2, 1.0))
        torch.testing.assert_close(m.codes.std(0), torch.ones(2, dtype=double), atol=1e-3, rtol=0)
        inside = nearest_fit(m.decoder, x[3500:3600].double(), m.encode(x[3500:3600].double())[:, None], m.zero)
        outside = nearest_fit(m.decoder, surface(3 * u[:100]).double(), m.encode(surface(3 * u[:100]).double())[:, None], m.zero)
        self.assertGreater(float(m.code_gap(outside.z).median()), 5 * float(m.code_gap(inside.z).median()))

    def test_tangent_is_the_jacobian_of_the_decoder(self):
        x = torch.randn(500, 12)
        m = fit_manifold(x, x[:50], 3, {"hidden": 16, "batch": 100, "steps": 20, "lr": 1e-3})
        z = torch.randn(4, 3, dtype=double)
        dense = torch.stack([torch.func.jacrev(m.model.decode)(v) for v in z])
        torch.testing.assert_close(tangent(m.decoder, z), dense)


class TestNormalBundle(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        a, c = torch.randn(10, 2, generator=g, dtype=double), torch.randn(5, 10, generator=g, dtype=double) / 3
        self.decoder = Everywhere(lambda z: torch.tanh(z @ a.T))
        self.metric, self.a = PullbackMetric(Everywhere(lambda h: torch.sin(h @ c.T)), 1.5), a
        self.z = torch.randn(6, 2, generator=g, dtype=double) / 2

    def test_frame_is_normal_and_orthonormal_in_the_metric(self):
        for k in (1, 2, 3):
            plus = ExpandedDecoder(self.decoder, self.metric, random_basis(10, k, 0, self.z), 2)
            f = plus.frame(self.z)
            G = self.metric.dense(f.q)
            self.assertLess(float((f.jacobian.transpose(1, 2) @ G @ f.basis).abs().max()), 1e-12)
            torch.testing.assert_close(f.basis.transpose(1, 2) @ G @ f.basis, torch.eye(k, dtype=double).expand(6, -1, -1), atol=1e-12, rtol=0)
            torch.testing.assert_close(f.moved, G @ f.basis)
            self.assertFalse(f.collapsed.any())
            # D_plus(z, 0) = D(z), and the rank grows by k
            zero = torch.cat([self.z, torch.zeros(6, k, dtype=double)], 1)
            torch.testing.assert_close(plus(zero[:, None])[:, 0], self.decoder(self.z[:, None])[:, 0], atol=1e-14, rtol=0)
            self.assertEqual(torch.linalg.matrix_rank(tangent(plus, zero)).tolist(), [2 + k] * 6)
            self.assertEqual(torch.linalg.matrix_rank(f.jacobian).tolist(), [2] * 6)

    def test_collapsed_and_repeated_axes_are_reported(self):
        z = torch.zeros(1, 2, dtype=double)
        along, other = self.a[:, :1] / self.a[:, :1].norm(), random_basis(10, 1, 0, z)      # at z = 0 the first one is tangent
        f = ExpandedDecoder(self.decoder, self.metric, torch.cat([along, other, other], 1), 2).frame(z)
        self.assertEqual(f.collapsed.tolist(), [[True, False, True]])
        self.assertEqual(f.basis[0, :, [0, 2]].abs().max().item(), 0.0)
        self.assertTrue(torch.isfinite(f.basis).all())

    def test_rank_deficient_tangent_space(self):
        decoder = Everywhere(lambda z: torch.tanh(z @ (self.a @ torch.tensor([[1.0, 2.0], [0.5, 1.0]], dtype=double)).T))
        f = ExpandedDecoder(decoder, self.metric, random_basis(10, 1, 0, self.z), 2).frame(self.z)
        G = self.metric.dense(f.q)
        self.assertLess(float((f.jacobian.transpose(1, 2) @ G @ f.basis).abs().max()), 1e-10)
        torch.testing.assert_close((f.basis.transpose(1, 2) @ G @ f.basis)[:, 0, 0], torch.ones(6, dtype=double))

    def test_joint_refit_recovers_a_normal_displacement(self):
        # states displaced along one unseen direction by an amount eta: the new coordinate has to find the amount
        torch.manual_seed(0)
        w = random_basis(10, 1, 3, self.z)
        truth = ExpandedDecoder(self.decoder, self.metric, w, 2)
        z, eta = torch.randn(60, 2, dtype=double) / 3, torch.linspace(0.05, 0.4, 60, dtype=double)[:, None]
        y = truth(torch.cat([z, eta], 1)[:, None])[:, 0]
        fit = nearest_fit(self.decoder, y, z[:, None] + 0.1, 1e-9)
        g = point_to_manifold(self.decoder, self.metric, y, fit.z, 1e-9)
        learned = learn_basis(g.log, 1, centered=True)
        plus = ExpandedDecoder(self.decoder, self.metric, learned, 2)
        fixed, _ = plus.coordinates(g.z, g.log)
        joint = point_to_manifold(plus, self.metric, y, torch.cat([g.z, fixed], 1), 1e-9)
        worst = point_to_manifold(ExpandedDecoder(self.decoder, self.metric, random_basis(10, 1, 9, w), 2), self.metric, y, torch.cat([g.z, 0 * fixed], 1), 1e-9)
        self.assertLess(float(joint.length.median()), 0.3 * float(g.length.median()))
        self.assertGreater(float(worst.length.median()), 2 * float(joint.length.median()))
        for found in (fixed, joint.z[:, 2:]):
            self.assertGreater(abs(float(torch.corrcoef(torch.cat([found, eta], 1).T)[0, 1])), 0.98)


class TestProtocol(unittest.TestCase):
    def test_shared_scenes_are_refused(self):
        check_separate(training=["train/1", "train/2"], test=["test/1"], support=["support/1"])
        with self.assertRaises(RuntimeError):
            check_separate(training=["train/1", "train/2"], support=["support/1"], test=["train/2"])

    def test_only_familiar_training_states_define_the_reference(self):
        novel = fake_episodes(condition="scene_swapped")
        v = subset(hidden_states(frozen_extractor(novel), novel, 3)["full_rate"], np.arange(375))
        with self.assertRaises(ValueError):
            Reference(v, novel, v.x, CFG, 0, "cpu")

    def test_alarms_follow_the_declared_rule(self):
        import pandas as pd
        rng = np.random.default_rng(0)
        frame = lambda split, n: pd.DataFrame({"states": "x", "setting": "s", "method": "m", "split": split, "initial": rng.random(n), "max": rng.random(n)})
        test = frame("test", 50)
        test.loc[0, ["initial", "max"]] = 2.0
        for n, possible in ((39, True), (38, False)):
            cal = frame("cal", n)
            out = add_p_values(pd.concat([cal, test], ignore_index=True), CFG["calibration"])
            got = out[out.split == "test"].reset_index(drop=True)
            want = lambda c, s: (1 + (cal[c].to_numpy()[None] >= s.to_numpy()[:, None]).sum(1)) / (n + 1)
            both = np.minimum(1, 2 * np.minimum(want("initial", test.initial), want("max", test["max"])))
            np.testing.assert_allclose(got.p, both)
            if possible:                                                    # 39 episodes: the smallest p is exactly 0.05
                np.testing.assert_array_equal(got.alarm, (both <= 0.05 + 1e-12).astype(float))
                self.assertEqual(got.alarm[0], 1.0)
            else:
                self.assertTrue(got.alarm.isna().all())

    def test_equal_time_peaks_ignore_later_steps(self):
        import tempfile
        import pandas as pd
        from geodesics.summary import add_window, same_length_peaks
        episodes = [("slip", 0, 30), ("slip", 1, 12), ("familiar", 0, 20)]
        step = np.concatenate([np.arange(n) for *_, n in episodes])
        score = step.astype(float)                                          # a score that only measures elapsed time
        stop = np.cumsum([n for *_, n in episodes])
        index = pd.DataFrame([{"states": "x", "setting": "s", "condition": c, "split": "test", "episode": e, "start": b - n, "stop": b}
                              for (c, e, n), b in zip(episodes, stop)])
        table = index[["states", "setting", "condition", "split", "episode"]].assign(run="r", method="m")
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "r"
            run.mkdir()
            index.to_csv(run / "steps_index.csv.gz", index=False)
            np.savez_compressed(run / "steps.npz", **{"x|s|step": step, "x|s|m": score})
            self.assertEqual(add_window(table, folder, 15).window.tolist(), [14, 11, 14])
            pairs = pd.DataFrame({"run": "r", "condition": ["slip"], "episode": [0], "twin": ["familiar"], "episode_twin": [0], "shared": [20]})
            self.assertEqual(same_length_peaks(folder, pairs)["x", "s", "m"].tolist(), [[19, 19]])

    def test_labels_come_from_later_steps_and_inputs_do_not(self):
        episodes = fake_episodes((40, 90))
        episode, step = choose_steps(episodes, 10, 10)
        self.assertTrue((step + 10 < episodes.lengths[episode]).all())
        labels, defined = future_labels(episodes, episode, step, 10)
        contacts = episodes.arrays["contacts"].reshape(-1, 7, 6)
        row = episodes.starts[episode[5]] + step[5]
        np.testing.assert_array_equal(labels[5, :6], contacts[row + 10, TARGET])
        self.assertEqual(defined.min(), 1.0)
        with self.assertRaises(ValueError):
            future_labels(episodes, np.array([0]), np.array([35]), 10)

    def test_readout_learns_and_ignores_constant_inputs(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(1200, 4)).astype(np.float32)
        y = np.stack([x[:, 0] > 0, x[:, 1] * x[:, 2] > 0], 1).astype(np.float32)
        x[:, 3] = 1.0
        cfg = {**CFG["adaptation"]["readout"], "steps": 600}
        predict = fit_readout(torch.as_tensor(x[:1000]), y[:1000], np.ones((1000, 2), np.float32), np.ones(1000) / 1000, np.arange(1000) // 10, cfg, 0)
        self.assertGreater(float(((predict(torch.as_tensor(x[1000:])) > 0).numpy() == (y[1000:] > 0)).mean()), 0.9)

    def test_rule_counts_grasps_causally(self):
        episodes = fake_episodes((30, 20))
        a = episodes.arrays
        contacts = a["contacts"].reshape(50, 7, 6)
        contacts[:, TARGET, GRASPED] = 0
        contacts[5:12, TARGET, GRASPED] = 1
        contacts[8, TARGET, GRASPED] = 0                                    # a flicker is not a second grasp
        contacts[20:25, TARGET, GRASPED] = 1
        a["nodes"][:, TARGET, 5:12] = np.eye(7)[0]
        a["nodes"][:30, TARGET, 13], a["nodes"][:30, GOAL, 13] = -0.1, 0.1
        values = color_side_grasps(episodes)
        self.assertEqual(values[[0, 4, 5, 11, 19, 20, 29], 2].tolist(), [0, 0, 1, 1, 1, 2, 2])
        self.assertEqual(set(values[:30, 1]), {-1})
        self.assertEqual(values[30, 2], 0)                                  # the next episode starts from zero
        rule = Rule(episodes)
        self.assertEqual(rule(episodes).max(), 0)
        a["nodes"][:, TARGET, 5:12] = np.eye(7)[3]
        self.assertGreaterEqual(rule(episodes).min(), 1)


@unittest.skipUnless((ROOT / CFG["paths"]["hard_pairs"] / "hover_return/test.npz").exists(), "run collect_hard_pairs.py first")
class TestRecordedData(unittest.TestCase):
    """The recorded pairs really share the three values of the rule, and really start the same."""

    def load(self, condition, split="test"):
        hard = ROOT / CFG["paths"]["hard_pairs"] / condition / f"{split}.npz"
        return load_set(hard if hard.exists() else ROOT / BASE["paths"]["data"] / condition / f"{split}.npz")

    def test_pairs(self):
        for condition, v in CFG["hard"].items():
            varied, twins = self.load(condition), self.load(v["twin"])
            at = {s: i for i, s in enumerate(twins.scene_ids)}
            values = [color_side_grasps(s) for s in (varied, twins)]
            for i, scene in enumerate(varied.scene_ids):
                j, onset = at[scene], varied.meta[i]["onset"]
                a, b = varied.episode(i), twins.episode(j)
                np.testing.assert_array_equal(a["nodes"][:onset], b["nodes"][:onset])
                np.testing.assert_array_equal(a["state"][:onset], b["state"][:onset])
                ends = [x[s.starts[k + 1] - 1].tolist() for x, s, k in zip(values, (varied, twins), (i, j))]
                self.assertEqual(ends[0], ends[1], f"{condition} {scene}")                 # color, side and grasp count agree
                self.assertTrue(varied.meta[i]["success"])

    def test_scenes_stay_in_their_split(self):
        data = ROOT / BASE["paths"]["data"]
        seen = {s: set() for s in ("train", "val", "cal", "test", "support")}
        for path in [*data.glob("*/*.npz"), *(ROOT / CFG["paths"]["hard_pairs"]).glob("*/*.npz")]:
            if path.parent.name != "familiar_rerun":
                seen[path.stem] |= set(load_set(path).scene_ids)
        check_separate(**seen)


@unittest.skipUnless(torch.cuda.is_available(), "no GPU on this machine")
class TestGpu(unittest.TestCase):
    def test_gpu_and_cpu_agree(self):
        episodes = fake_episodes()
        found = {}
        for device in ("cpu", "cuda"):
            extract = frozen_extractor(episodes)
            extract.tokenizer.to(device)
            extract.device = torch.device(device)
            blocks, states = RemainingBlocks(extract.tokenizer, 3, device=device), hidden_states(extract, episodes, 3)
            g = torch.Generator().manual_seed(0)
            a = torch.randn(128, 4, generator=g, dtype=double).to(device) / 5
            decoder, out = Everywhere(lambda z: torch.tanh(z @ a.T) * 4), []
            for _, y, F_c in query_batches("full_rate", states, np.arange(0, 375, 11), blocks, None, 64):
                metric = PullbackMetric(F_c, 3.0)
                geodesic = point_to_manifold(decoder, metric, y, torch.zeros(len(y), 4, dtype=double, device=device), 1e-9)
                plus = ExpandedDecoder(decoder, metric, random_basis(128, 1, 0, y), 4)
                eta, _ = plus.coordinates(geodesic.z, geodesic.log)
                out.append(torch.cat([geodesic.length[:, None], geodesic.q, eta], 1).cpu())
            found[device] = torch.cat(out)
        torch.testing.assert_close(found["cpu"], found["cuda"], rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
