"""Tests of the geodesic OOD score. All synthetic: exact solutions, an untrained tokenizer, random episodes.

    python -m unittest tests.test_geodesic_ood -v

The batched solver is compared with geodesics/reference.py. If robot_ood_reference.py is importable, the same
comparison also runs against that file.
"""
import copy
import importlib.util
import math
import unittest

import numpy as np
import torch

from geodesics.downstream import RemainingBlocks
from geodesics.metric import Everywhere, FrozenCovariance, FrozenPullback, LocalCovariance, PullbackMetric
from geodesics.reference import compare, jacobian, smooth_precision
from geodesics.solver import diagnostics, geodesic, ok, project
from geodesics.surface import Autoencoder
from models.memoryTokenizer import MemoryTokenizer
from score_geodesic_ood import auroc, average_precision, episode_max, p_values, run_tokenizer

double = torch.float64
EXACT = math.sqrt(1 + (math.sqrt(5) / 2 + math.asinh(2) / 4) ** 2)         # 1.78529325
REFERENCES = [compare]
if importlib.util.find_spec("robot_ood_reference"):
    import robot_ood_reference
    REFERENCES.append(robot_ood_reference.compare)


def curved():
    """D(z) = (0, 0, z), F(p) = p_1^2, y = (1, 1, 0.7)."""
    return (Everywhere(lambda z: torch.cat([torch.zeros_like(z), torch.zeros_like(z), z], -1)),
            PullbackMetric(Everywhere(lambda h: h[..., :1] ** 2), 1.0), torch.tensor([[1.0, 1.0, 0.7]], dtype=double),
            torch.tensor([[[0.1]]], dtype=double))


class TestExactSolutions(unittest.TestCase):
    def test_lam_zero_is_the_euclidean_projection(self):
        torch.manual_seed(0)
        a, b, y = torch.randn(9, 3, dtype=double), torch.randn(9, dtype=double), 3 * torch.randn(30, 9, dtype=double)
        decoder, start = Everywhere(lambda z: z @ a.T + b), torch.randn(30, 1, 3, dtype=double)
        exact = (y - b - (torch.linalg.pinv(a) @ (y - b).T).T @ a.T).norm(dim=1)
        metric = PullbackMetric(Everywhere(torch.sin), 0.0)
        torch.testing.assert_close(project(decoder, y, start, 1e-9).distance, exact)
        torch.testing.assert_close(project(decoder, y, start, 1e-9, metric).distance, exact)
        torch.testing.assert_close(geodesic(decoder, metric, y, start, 1e-9).length, exact)

    def test_zero_on_the_surface(self):
        decoder = Everywhere(lambda z: torch.cat([z, z ** 2, z.sin()], -1))
        z = torch.linspace(-1, 1, 5, dtype=double)[:, None]
        metric = PullbackMetric(Everywhere(torch.tanh), 1.0)
        g = geodesic(decoder, metric, decoder(z), z[:, None], 1e-9)
        self.assertTrue(ok(g.status).all())
        self.assertLess(float(g.length.max()), 1e-9)
        for value in diagnostics(decoder, metric, g).values():
            self.assertTrue(torch.isfinite(value.double()).all())

    def test_affine_case(self):
        torch.manual_seed(1)
        a, b, c = torch.randn(9, 3, dtype=double), torch.randn(9, dtype=double), torch.randn(5, 9, dtype=double)
        y, start = 3 * torch.randn(30, 9, dtype=double), torch.zeros(30, 1, 3, dtype=double)
        decoder, downstream = Everywhere(lambda z: z @ a.T + b), Everywhere(lambda h: h @ c.T)
        for lam in (1.0, 4.0):
            G = torch.eye(9, dtype=double) + lam ** 2 * c.T @ c
            z = (torch.linalg.pinv(a.T @ G @ a) @ a.T @ G @ (y - b).T).T
            r = y - b - z @ a.T
            exact = torch.einsum("ni,ij,nj->n", r, G, r).sqrt()
            metric = PullbackMetric(downstream, lam)
            euclid = project(decoder, y, start, 1e-9)
            g = geodesic(decoder, metric, y, euclid.all_z, 1e-9, gtol=1e-8)
            self.assertGreater(float((euclid.z - z).abs().max()), 1e-2)     # q_E is the wrong starting point here
            torch.testing.assert_close(g.z, z, atol=1e-6, rtol=0)
            for found in (g.length, project(decoder, y, start, 1e-9, metric).distance,
                          project(decoder, y, start, 1e-9, FrozenPullback(metric, euclid.q)).distance):
                torch.testing.assert_close(found, exact)
            checks = diagnostics(decoder, metric, g)
            self.assertLess(float(checks["tangent_fraction"].max()), 1e-6)
            self.assertLess(float(checks["speed_error"].max()), 1e-6)

    def test_curved_case(self):
        decoder, metric, y, start = curved()
        euclid = project(decoder, y, start, 1e-9)
        self.assertAlmostEqual(float(project(decoder, y, start, 1e-9, FrozenPullback(metric, euclid.q)).distance), math.sqrt(2), places=9)
        self.assertAlmostEqual(float(project(decoder, y, start, 1e-9, metric).distance), math.sqrt(3), places=9)
        error = []
        for knots in (8, 16, 32):
            g = geodesic(decoder, metric, y, euclid.all_z, 1e-9, knots, gtol=1e-7)
            self.assertTrue(bool(ok(g.status)))
            self.assertLess(float(g.energy), float(g.start_energy))
            error.append(abs(float(g.length) - EXACT))
        self.assertLess(error[-1], 2e-4)
        self.assertTrue(0.2 < error[1] / error[0] < 0.3 and 0.2 < error[2] / error[1] < 0.3, error)     # second order
        line = torch.linspace(0, 1, 33, dtype=double)[:, None] * (y[0] - g.q[0]) + g.q[0]
        self.assertGreater(float((g.path[0] - line).norm(dim=1).max()), 1e-2)                         # a bent path
        checks = diagnostics(decoder, metric, g)
        self.assertLess(float(checks["tangent_fraction"]), 1e-2)
        self.assertLess(float(checks["speed_error"]), 1e-2)


class TestAgainstTheReference(unittest.TestCase):
    """The same nonlinear problems, solved by a different optimizer with dense matrices."""

    def setUp(self):
        torch.manual_seed(2)
        self.model = Autoencoder(12, 2, 16).double().requires_grad_(False)
        self.c = torch.randn(12, 12, dtype=double) / 3
        self.y = self.model.decode(torch.randn(6, 2, dtype=double)) + 0.6 * torch.randn(6, 12, dtype=double)
        self.starts = torch.randn(6, 2, 2, dtype=double)

    def test_pullback(self):
        F = lambda h: torch.sin(2 * h @ self.c.T)                                                  # noqa: E731
        decoder, metric = Everywhere(self.model.decode), PullbackMetric(Everywhere(F), 1.0)
        euclid = project(decoder, self.y, self.starts, 1e-9, gtol=1e-7)
        frozen = project(decoder, self.y, euclid.all_z, 1e-9, FrozenPullback(metric, euclid.q), gtol=1e-7)
        chord = project(decoder, self.y, euclid.all_z, 1e-9, metric, gtol=1e-7)
        path = geodesic(decoder, metric, self.y, euclid.all_z, 1e-9, gtol=1e-7)
        for solve in REFERENCES:
            for i in range(len(self.y)):
                out = solve(self.y[i], lambda z: self.model.decode(z[None])[0], F, list(self.starts[i]), K=8, lam=1.0)
                for name, ours in (("euclidean", euclid.distance), ("frozen", frozen.distance), ("chord", chord.distance),
                                   ("geodesic", path.length)):
                    self.assertTrue(out[name]["ok"], name)
                    self.assertAlmostEqual(float(ours[i]), float(out[name]["score"]), places=6, msg=name)

    def test_covariance(self):
        bank = self.model.decode(torch.randn(300, 2, dtype=double)) + 0.2 * torch.randn(300, 12, dtype=double)
        decoder, metric = Everywhere(self.model.decode), LocalCovariance(bank, 1.0, 0.05)
        field = smooth_precision(bank, 1.0, 0.05)
        torch.testing.assert_close(metric.times(self.y, self.y[:, :, None])[:, :, 0],
                                   torch.einsum("nij,nj->ni", field(self.y), self.y))
        euclid = project(decoder, self.y, self.starts, 1e-9, gtol=1e-7)
        frozen = project(decoder, self.y, euclid.all_z, 1e-9, FrozenCovariance.at(metric, euclid.q), gtol=1e-7)
        path = geodesic(decoder, metric, self.y, euclid.all_z, 1e-9, gtol=1e-6, max_iter=1000)
        for i in range(2):
            out = compare(self.y[i], lambda z: self.model.decode(z[None])[0], None, list(self.starts[i]), K=8, field=field,
                          steps=1000)
            self.assertAlmostEqual(float(frozen.distance[i]), out["frozen"]["score"], places=5)
            self.assertAlmostEqual(float(path.length[i]), out["geodesic"]["score"], places=4)

    def test_synthetic_causal_suffix(self):
        """The transformer test of robot_ood_reference.py, against every available reference."""
        for solve in REFERENCES:
            torch.manual_seed(3)
            H = 128
            layer = torch.nn.TransformerEncoderLayer(H, 4, 512, 0.0, "gelu", batch_first=True, norm_first=True).double().eval()
            final = torch.nn.LayerNorm(H).double().eval()
            modules = (layer, final)
            for m in modules:
                m.requires_grad_(False)
            before = [p.detach().clone() for m in modules for p in m.parameters()]
            tokens = torch.randn(8, H, dtype=double)
            prefix = tokens[:4].clone()

            def forward(x):
                return final(layer(x, src_mask=torch.ones(x.shape[1], x.shape[1], dtype=torch.bool).triu(1)))

            def tail(p):
                return forward(torch.cat((prefix[None].expand(len(p), -1, -1), p[:, None]), dim=1))[:, -1]
            y, u = tokens[4].clone(), torch.nn.functional.normalize(tokens[6], dim=0)
            torch.testing.assert_close(tail(y[None])[0], forward(tokens[None])[0, 4])
            other = tokens.clone()
            other[5:] += 100 * torch.randn_like(other[5:])
            torch.testing.assert_close(forward(other[None])[0, 4], forward(tokens[None])[0, 4])
            sample = tokens[3:6].clone().requires_grad_()
            torch.testing.assert_close(tail(sample), torch.cat([tail(p[None]) for p in sample]))
            fd = (tail((y + 1e-5 * u)[None]) - tail((y - 1e-5 * u)[None]))[0] / 2e-5
            torch.testing.assert_close(jacobian(lambda p: tail(p[None])[0], y) @ u, fd, rtol=1e-5, atol=1e-7)
            Q, origin = torch.linalg.qr(torch.randn(H, 3, dtype=double)).Q, 1.1 * torch.randn_like(y)
            D = lambda z: origin + Q @ z                                                           # noqa: E731
            out = solve(D(tokens[0, :3]) + 0.05 * u, D, tail, [torch.zeros(3, dtype=double)], K=8, steps=120)
            self.assertTrue(all(r["ok"] for r in out.values()))
            self.assertGreaterEqual(out["geodesic"]["score"], out["chord"]["score"] - 1e-8)
            self.assertGreaterEqual(out["chord"]["score"], out["euclidean"]["score"] - 1e-8)
            params = [p for m in modules for p in m.parameters()]
            self.assertTrue(all(torch.equal(x, p) and p.grad is None for x, p in zip(before, params)))


def fake_batch(lengths, seed=0):
    g, T = torch.Generator().manual_seed(seed), max(lengths)
    b = {"nodes": torch.randn(len(lengths), T, 7, 25, generator=g), "edges": torch.randn(len(lengths), T, 7, 7, 12, generator=g),
         "state": torch.randn(len(lengths), T, 5, generator=g), "prev_action": torch.randn(len(lengths), T, 4, generator=g),
         "contacts": torch.randn(len(lengths), T, 42, generator=g), "reward": torch.zeros(len(lengths), T, 1),
         "node_mask": torch.ones(len(lengths), T, 7, dtype=torch.bool)}
    b["edge_mask"] = ~torch.eye(7, dtype=torch.bool).expand(len(lengths), T, 7, 7)
    b["step_mask"] = torch.arange(T)[None] < torch.tensor(lengths)[:, None]
    for k in ("nodes", "edges", "state", "prev_action", "contacts"):
        b[k] = b[k] * b["step_mask"].reshape(len(lengths), T, *[1] * (b[k].dim() - 2))
    return b


class TestTokenizerSuffix(unittest.TestCase):
    """F_c on an untrained tokenizer of the real size."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.tok = MemoryTokenizer(25, 12, 5, 4, 42).eval().requires_grad_(False)
        cls.lengths = [37, 130, 200, 8, 5]
        cls.batch = fake_batch(cls.lengths)
        cls.states, cls.final, cls.steps = run_tokenizer(cls.tok, cls.batch, 3)
        cls.blocks = RemainingBlocks(cls.tok, 3)

    def test_scored_steps_follow_the_tokenizer(self):
        for length, steps in zip(self.lengths, self.steps):
            expected = sorted(set(range(7, length, 8)) | {length - 1})
            self.assertEqual(steps.tolist(), expected)                      # every eighth step, the last one exactly once

    def test_reproduces_the_forward_pass(self):
        prefixes = self.blocks.prefixes(self.states)
        for e, length in enumerate(self.lengths):
            step = torch.arange(length)
            F_c = prefixes.context(torch.full((length,), e), step)
            torch.testing.assert_close(F_c(self.states[e].double()[:, None])[:, 0].float(), self.final[e], atol=2e-5, rtol=2e-5)

    def test_padding_batching_and_future_do_not_matter(self):
        alone = run_tokenizer(self.tok, {k: v[1:2, :130] for k, v in self.batch.items()}, 3)[0][0]
        torch.testing.assert_close(alone, self.states[1], atol=1e-5, rtol=1e-5)
        changed = {k: v.clone() for k, v in self.batch.items()}
        for k in ("nodes", "state", "contacts"):
            changed[k][1, 61:130] += 5
        after = run_tokenizer(self.tok, changed, 3)[0][1]
        torch.testing.assert_close(after[:61], self.states[1][:61], atol=1e-5, rtol=1e-5)
        x = self.states[1].double()
        y = x[[60]] + torch.randn(1, 4, 128, dtype=double)[0][:1]
        F_c = self.blocks.prefixes([x]).context([0], [60])
        x2 = x.clone()
        x2[60:] = 1e3
        self.assertTrue(torch.equal(self.blocks.prefixes([x2]).context([0], [60])(y[:, None]), F_c(y[:, None])))

    def test_candidates_are_independent_and_derivatives_are_right(self):
        torch.manual_seed(4)
        F_c = self.blocks.prefixes(self.states).context([1, 2, 0], [60, 151, 36])
        y = torch.stack([self.states[1][60], self.states[2][151], self.states[0][36]]).double()
        many = y[:, None] + torch.randn(3, 5, 128, dtype=double)
        torch.testing.assert_close(F_c(many), torch.cat([F_c(many[:, i:i + 1]) for i in range(5)], 1))
        metric, v, e = PullbackMetric(F_c, 1.0), torch.randn(3, 128, 2, dtype=double), 1e-5
        numeric = (F_c((y[:, :, None] + e * v).transpose(1, 2)) - F_c((y[:, :, None] - e * v).transpose(1, 2))).transpose(1, 2) / (2 * e)
        torch.testing.assert_close(metric.push(y, v), numeric, rtol=1e-6, atol=1e-8)

    def test_order_of_the_scores_and_frozen_weights(self):
        before = copy.deepcopy(self.tok.state_dict())
        torch.manual_seed(5)
        step = torch.tensor([7, 63, 129])
        y = self.states[1][step].double()
        metric = PullbackMetric(self.blocks.prefixes(self.states).context([1, 1, 1], step), 1.0)
        model = Autoencoder(128, 4).double().requires_grad_(False)
        decoder = Everywhere(model.decode)
        euclid = project(decoder, y, torch.randn(3, 2, 4, dtype=double), 1e-9)
        path = geodesic(decoder, metric, y, euclid.all_z, 1e-9)
        chord = project(decoder, y, torch.cat([euclid.all_z, path.z[:, None]], 1), 1e-9, metric)
        self.assertTrue((ok(path.status) & ok(chord.status)).all())
        self.assertTrue((euclid.distance <= chord.distance + 1e-6).all() and (chord.distance <= path.length + 1e-6).all())
        self.assertTrue((path.energy <= path.start_energy).all())
        for k, value in self.tok.state_dict().items():
            self.assertTrue(torch.equal(value, before[k]), k)


class TestEvaluation(unittest.TestCase):
    def test_p_values(self):
        cal = np.arange(19.0)
        np.testing.assert_allclose(p_values(np.array([-1.0, 18.0, 18.5]), cal), [1.0, 0.1, 0.05])

    def test_ranking_metrics(self):
        self.assertEqual(auroc(np.array([2.0, 3.0]), np.array([0.0, 2.0])), 0.875)
        self.assertEqual(average_precision(np.array([3.0, 1.0]), np.array([2.0])), (1 + 2 / 3) / 2)

    def test_episode_maximum_ignores_missing_tokens_and_later_steps(self):
        score, episode = np.array([1.0, np.nan, 5.0, 2.0]), np.array([0, 0, 1, 1])
        np.testing.assert_array_equal(episode_max(score, episode, 2), [1.0, 5.0])
        np.testing.assert_array_equal(episode_max(score, episode, 2, np.array([True, True, False, True])), [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
