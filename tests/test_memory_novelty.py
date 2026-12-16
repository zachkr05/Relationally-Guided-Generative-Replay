"""
Tests of the memory-novelty pipeline

    python -m unittest tests.test_memory_novelty -v

The tests of the recorded data are skipped until collect_memory_novelty_data.py has been run, and the test of the
simulated conditions is skipped when MuJoCo is not installed.
"""
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from novelty import calibration, metrics
from novelty.baselines import GlobalStatistics, SymbolicNovelty
from novelty.detectors import Config, SpaceDetectors, candidates
from novelty.episodes import EpisodeSet, collate, load_set, rebuild_edges
from novelty.extraction import SPACES, Extractor
from novelty.geometric_detector import LocalTangent
from novelty.reference_bank import ReferenceBank
from novelty.representation_probes import features, paired_steps
from train_memory_tokenizer import Decoders, Scaler, build_tokenizer, step_losses

ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "configs/memory_novelty.yaml") as f:
    CFG = yaml.safe_load(f)
DATA = ROOT / CFG["paths"]["data"]
LENGTHS = (37, 130, 200, 8)


def fake_episodes(lengths=LENGTHS, seed=0, condition="familiar"):
    """Random numbers in the shape of real episodes. Only for checking the code; no result is based on them."""
    rng = np.random.default_rng(seed)
    n, mask = sum(lengths), np.arange(7) < 5
    nodes = rng.normal(size=(n, 7, 25)).astype(np.float32) * mask[:, None]
    nodes[..., :12] = (nodes[..., :12] > 1)
    arrays = {"state": rng.normal(size=(n, 5)).astype(np.float32), "nodes": nodes,
              "relations": (rng.random((n, 7, 7, 8)) < 0.2).astype(np.uint8) * mask[:, None, None] * mask[:, None],
              "contacts": ((rng.random((n, 7, 6)) < 0.2) * mask[:, None]).reshape(n, 42).astype(np.uint8),
              "prev_action": rng.normal(size=(n, 4)).astype(np.float32), "reward": np.ones((n, 1), np.float32),
              "factor": np.ones(n, np.uint8), "phase": np.full(n, "lift")}
    meta = [{"length": int(l), "scene_id": f"{condition}{seed}/{i}", "condition": condition} for i, l in enumerate(lengths)]
    return EpisodeSet(arrays, np.tile(mask, (len(lengths), 1)), meta)


def frozen_extractor(episodes):
    torch.manual_seed(0)
    tokenizer = build_tokenizer(CFG["model"]).eval().requires_grad_(False)
    return Extractor(tokenizer, Scaler.fit(episodes, [5, 10]))


class TestLocalTangent(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.q, self.x = torch.randn(40, 128), torch.randn(40, 50, 128) * torch.linspace(3, 0.1, 128)
        self.patch = LocalTangent(self.q, self.x)

    def test_normal_residual_is_orthogonal_to_the_tangent_space(self):
        for rank in (2, 8, 32, 0.9, 0.99):
            basis, r = self.patch.basis(rank)
            _, normal = self.patch.components(rank)
            self.assertLess((basis.transpose(1, 2) @ normal[:, :, None]).abs().max(), 1e-9)
            gram = basis.transpose(1, 2) @ basis                        # orthonormal in its first r columns
            want = torch.diag_embed((torch.arange(50) < r[:, None]).double())
            self.assertLess((gram - want).abs().max(), 1e-9)

    def test_components_add_up_to_the_displacement(self):
        delta = self.q.double() - self.x.double().mean(1)
        for rank in (2, 16, 0.95):
            along, normal = self.patch.components(rank)
            self.assertLess((along + normal - delta).abs().max(), 1e-12)
            across, tangential, ratio = self.patch.scores(rank)
            torch.testing.assert_close(across, normal.norm(dim=1))
            torch.testing.assert_close(tangential, along.norm(dim=1))
            torch.testing.assert_close(ratio, normal.norm(dim=1) ** 2 / delta.norm(dim=1) ** 2)

    def test_matches_the_svd_definition(self):
        centred = self.x.double() - self.x.double().mean(1, keepdim=True)
        delta = self.q.double() - self.x.double().mean(1)
        _, s, vt = torch.linalg.svd(centred, full_matrices=False)
        for rank in (4, 16):
            q = vt[:, :rank].transpose(1, 2)
            want = (delta - (q @ (q.transpose(1, 2) @ delta[:, :, None]))[:, :, 0]).norm(dim=1)
            torch.testing.assert_close(self.patch.scores(rank)[0], want)
        share = (s ** 2).cumsum(1) / (s ** 2).sum(1, keepdim=True)
        torch.testing.assert_close(self.patch.ranks(0.95), (share < 0.95).sum(1) + 1)

    def test_rank_stays_below_k_and_within_the_numerical_rank(self):
        self.assertEqual(int(self.patch.rank.max()), 49)                # centring removes one dimension
        with self.assertRaises(ValueError):
            self.patch.ranks(50)
        flat = torch.randn(40, 50, 3) @ torch.randn(3, 128)             # neighbourhoods that span 3 dimensions
        patch = LocalTangent(self.q, flat)
        self.assertTrue((patch.rank == 3).all() and (patch.ranks(16) == 3).all())
        for c in candidates(CFG["detectors"]):
            if c.method.startswith("tangent") and not isinstance(c.setting, float):
                self.assertLess(c.setting, c.k)

    def test_moving_along_the_patch_is_tangential_and_off_it_is_normal(self):
        basis = torch.linalg.qr(torch.randn(128, 128))[0]
        patch_points = torch.randn(1, 100, 4) @ basis[:, :4].T
        centre = patch_points.mean(1)
        along, off = centre + 5 * basis[:, 0], centre + 5 * basis[:, 50]
        normal, tangential, _ = LocalTangent(torch.cat([along, off]), patch_points.expand(2, -1, -1)).scores(4)
        torch.testing.assert_close(normal, torch.tensor([0.0, 5.0]).double(), atol=1e-4, rtol=0)
        torch.testing.assert_close(tangential, torch.tensor([5.0, 0.0]).double(), atol=1e-4, rtol=0)


class TestReferenceBank(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        x = torch.randn(3000, 16)
        self.bank = ReferenceBank(x, np.arange(3000) // 100, [f"s{i // 100}" for i in range(3000)], np.arange(3000) % 100)

    def test_search_matches_brute_force_for_any_chunk_size(self):
        q = torch.randn(70, 16)
        want = torch.cdist(q, self.bank.x).sort(dim=1)
        for chunk in (1, 32, 512):
            distances, index = self.bank.search(q, 10, chunk=chunk)
            torch.testing.assert_close(distances, want.values[:, :10], atol=1e-4, rtol=1e-4)
            self.assertTrue(torch.equal(index, want.indices[:, :10]))
        similarity = torch.nn.functional.cosine_similarity(q[:, None], self.bank.x[None], dim=2)
        torch.testing.assert_close(self.bank.search(q, 1, metric="cosine")[0][:, 0], 1 - similarity.max(1).values, atol=1e-5, rtol=0)

    def test_a_bank_vector_is_at_distance_zero_from_itself(self):
        self.assertEqual(float(self.bank.search(self.bank.x[:5], 1)[0].max()), 0.0)

    def test_scores_do_not_depend_on_what_else_is_scored(self):
        q, detectors = torch.randn(20, 16), SpaceDetectors(self.bank)
        configs = [c for c in candidates({**CFG["detectors"], "ranks": [2, 4, 8]})]
        together, _ = detectors.scores(q, configs)
        for c in configs[::5]:
            np.testing.assert_allclose(detectors.scores(q[3:4], [c])[0][c], together[c][3:4], rtol=1e-4, atol=1e-5)

    def test_refuses_test_scenes_and_novel_episodes(self):
        self.bank.check_separate(["t1", "t2"])
        with self.assertRaises(ValueError):
            self.bank.check_separate(["t1", "s3"])
        novel = fake_episodes(condition="very_ood")
        vectors = frozen_extractor(novel)(novel, spaces=("full_memory",))["full_memory"]
        with self.assertRaises(ValueError):
            ReferenceBank.from_vectors(vectors, novel)


class TestTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = fake_episodes()
        cls.extract = frozen_extractor(cls.episodes)
        cls.vectors = cls.extract(cls.episodes)

    def batch(self, index):
        return collate([self.episodes.episode(i) for i in index])

    def test_later_steps_do_not_change_earlier_representations(self):
        cut, batch = 61, self.batch([1])
        before = self.extract.run(batch)[0]
        changed = {k: v.clone() for k, v in batch.items()}
        for k in ("nodes", "edges", "robot_state", "prev_action", "contacts"):
            changed[k][:, cut:] += 3 * torch.randn_like(changed[k][:, cut:])
        after = self.extract.run(changed)[0]
        for space in SPACES[:-1]:
            self.assertTrue(torch.equal(before[space][:, :cut], after[space][:, :cut]), space)
            self.assertFalse(torch.equal(before[space][:, cut:], after[space][:, cut:]), space)
        self.assertTrue(torch.equal(before["memory"][:, :cut // 8], after["memory"][:, :cut // 8]))

    def test_a_truncated_episode_has_the_same_representations(self):
        ep = self.episodes.episode(2)
        whole, part = (self.extract.run(collate([{k: v[:n] for k, v in ep.items()}]))[0]["full_memory"] for n in (200, 77))
        torch.testing.assert_close(whole[:, :77], part, atol=1e-5, rtol=1e-5)

    def test_gradients_do_not_reach_back_from_the_future(self):
        tokenizer = build_tokenizer(CFG["model"]).eval()
        batch = self.batch([0])
        batch["robot_state"].requires_grad_(True)
        # a random projection, because the final LayerNorm makes the plain sum of the outputs constant
        (tokenizer(**batch)["full_memory"][0, 20] * torch.randn(128)).sum().backward()
        grad = batch["robot_state"].grad[0].abs().sum(1)
        self.assertTrue((grad[:21] > 0).all() and (grad[21:] == 0).all())

    def test_padding_changes_nothing_and_never_reaches_the_bank(self):
        for i, n in enumerate(LENGTHS):
            alone = self.extract.run(self.batch([i]))[0]
            for space in SPACES:
                v = self.vectors[space]
                torch.testing.assert_close(v.x[v.episode == i], alone[space][0], atol=2e-5, rtol=1e-4)
        for space in SPACES[:-1]:
            self.assertEqual(len(self.vectors[space].x), sum(LENGTHS))
        out = self.extract.tokenizer(**self.extract.scaler.inputs(self.batch([0, 2])))
        self.assertEqual(float(out["full_memory"][0, 37:].abs().max()), 0.0)
        self.assertEqual(out["memory_mask"].sum(1).tolist(), [5, 25])
        self.assertEqual(float(out["memory"][0, 5:].abs().max()), 0.0)

    def test_padding_must_come_last(self):
        batch = self.batch([0, 2])
        batch["step_mask"] = batch["step_mask"].flip(1)
        with self.assertRaises(ValueError):
            self.extract.tokenizer(**batch)

    def test_episodes_longer_than_128_steps_are_not_truncated(self):
        v, m = self.vectors["full_memory"], self.vectors["memory"]
        for i, n in enumerate(LENGTHS):
            self.assertEqual(v.step[v.episode == i].tolist(), list(range(n)))
            want = sorted({*range(7, n, 8), n - 1})
            self.assertEqual(m.step[m.episode == i].tolist(), want)
            torch.testing.assert_close(m.x[m.episode == i], v.x[v.episode == i][want])
        limit = CFG["model"]["max_steps"]
        with self.assertRaises(ValueError):                             # beyond the limit: an error, not a silent cut
            self.extract.run(collate([fake_episodes((limit + 1,)).episode(0)]))

    def test_decoder_labels_stop_at_the_end_of_the_episode(self):
        batch, horizons = self.batch([0, 3]), [5, 10]
        losses = step_losses(Decoders(128, horizons)(torch.randn(2, 37, 128)), batch, self.extract.scaler, horizons)
        for name in ("future_state", "relation_change"):
            self.assertEqual(losses[name][1].sum(1).tolist(), [37 - 5, 8 - 5])
        self.assertEqual(losses["state"][1].sum(1).tolist(), [37, 8])

    def test_the_tokenizer_gets_no_outcome_and_no_labels(self):
        batch = self.batch([0, 1])
        self.assertEqual(set(batch), {"nodes", "edges", "robot_state", "prev_action", "contacts", "reward", "node_mask", "step_mask"})
        self.assertEqual(float(batch["reward"].abs().max()), 0.0)       # it marks the last step of a success

    def test_an_unfrozen_tokenizer_is_refused(self):
        with self.assertRaises(ValueError):
            Extractor(build_tokenizer(CFG["model"]).eval(), self.extract.scaler)


@unittest.skipUnless(torch.cuda.is_available(), "no GPU on this machine")
class TestGpu(unittest.TestCase):
    def test_gpu_and_cpu_agree(self):
        episodes, found = fake_episodes(), {}
        scaler, horizons = Scaler.fit(episodes, [5, 10]), [5, 10]
        for device in ("cpu", "cuda"):
            torch.manual_seed(0)
            tokenizer, decoders = build_tokenizer(CFG["model"]).to(device).eval(), Decoders(128, horizons).to(device)
            batch = collate([episodes.episode(i) for i in range(4)], device)
            first = torch.tensor([0, 100, 300, 7], device=device)
            losses = step_losses(decoders(tokenizer(**scaler.inputs(batch), first_step=first)["full_memory"]), batch, scaler, horizons)
            loss = sum(value[where].mean() for value, where in losses.values())
            loss.backward()
            vectors = Extractor(tokenizer.requires_grad_(False), scaler)(episodes)
            bank = ReferenceBank.from_vectors(vectors["full_memory"], episodes, device)
            queries = vectors["full_memory"].x[::7] + 0.1
            scores, _ = SpaceDetectors(bank).scores(queries, candidates(CFG["detectors"]))
            along, normal, _ = SpaceDetectors(bank).decompose(queries, Config("tangent_normal", 20, 8))
            found[device] = loss.item(), scores, normal
        self.assertAlmostEqual(found["cpu"][0], found["cuda"][0], places=3)
        for c, s in found["cpu"][1].items():
            np.testing.assert_allclose(s, found["cuda"][1][c], rtol=1e-2, atol=1e-2, err_msg=str(c))
        torch.testing.assert_close(found["cpu"][2], found["cuda"][2], rtol=1e-2, atol=1e-2)


class TestCalibrationAndMetrics(unittest.TestCase):
    def test_p_values_follow_the_formula(self):
        rng = np.random.default_rng(0)
        cal, s = rng.normal(size=50).round(1), rng.normal(size=30).round(1)
        want = [(1 + sum(c >= x for c in cal)) / 51 for x in s]
        np.testing.assert_allclose(calibration.p_values(cal, s), want)
        np.testing.assert_allclose(calibration.combine(np.array([0.01, 0.9]), np.array([0.3, 0.8])), [0.02, 1.0])
        for alpha in (0.025, 0.05, 0.2):
            np.testing.assert_array_equal(s > calibration.threshold(cal, alpha), calibration.p_values(cal, s) <= alpha)
        self.assertEqual(calibration.threshold(cal[:10], 0.05), np.inf) # too few episodes to ever reach 5%

    def test_false_alarms_stay_below_alpha_on_average(self):
        rng = np.random.default_rng(0)
        rates = [np.mean(calibration.p_values(x[:120], x[120:]) <= 0.05) for x in rng.normal(size=(2000, 270))]
        self.assertLess(np.mean(rates), 0.052)

    def test_episode_scores(self):
        s, top = calibration.episode_scores(np.array([1.0, 5, 2, 7, 0]), np.array([0, 3, 5]))
        self.assertEqual((s["initial"].tolist(), s["max"].tolist(), top.tolist()), ([1, 7], [5, 7], [1, 0]))

    def test_metrics(self):
        novel, familiar = np.array([3.0, 2, 2, 5]), np.array([1.0, 2, 0, 4, 1])
        self.assertAlmostEqual(metrics.auroc(novel, familiar), np.mean([[(a > b) + 0.5 * (a == b) for b in familiar] for a in novel]))
        self.assertAlmostEqual(metrics.auprc(np.array([3.0, 4]), np.array([1.0, 2])), 1.0)
        self.assertAlmostEqual(metrics.auprc(np.ones(3), np.ones(7)), 0.3)      # chance level: share of novel episodes
        self.assertAlmostEqual(metrics.fpr_at_tpr(novel, familiar), 2 / 5)
        weights = metrics.scene_draws(["a", "b", "b", "c"], ["a", "b", "c", "d", "e"], 200)
        self.assertTrue((weights[0][:, 1] == weights[0][:, 2]).all() and (weights[0][:, 0] == weights[1][:, 0]).all())
        low, high = metrics.interval(metrics.wins(novel, familiar), *weights)
        self.assertTrue(low <= metrics.auroc(novel, familiar) <= high)

    def test_global_baselines(self):
        torch.manual_seed(0)
        x = torch.randn(5000, 6) * torch.tensor([5.0, 3, 1, 0.1, 0.1, 0.1])
        g = GlobalStatistics(x)
        off = torch.tensor([[0.0, 0, 0, 2, 0, 0], [5.0, 0, 0, 0, 0, 0]])
        self.assertTrue(g.pca_error(off, 0.99)[0] > 1.5 > g.pca_error(off, 0.99)[1])
        want = ((off[0] - x.mean(0)).double() @ torch.linalg.inv(torch.cov(x.double().T)) @ (off[0] - x.mean(0)).double()).sqrt()
        torch.testing.assert_close(g.mahalanobis(off, 0.0)[0], want)

    def test_symbolic_novelty_is_zero_for_known_steps(self):
        episodes = fake_episodes((30, 20))
        novelty = SymbolicNovelty(episodes)
        self.assertEqual(novelty(episodes).max(), 0)
        self.assertGreater(novelty(fake_episodes((30,), seed=1)).min(), 0)


class TestProbes(unittest.TestCase):
    def test_pairs_share_scene_and_step_and_the_downsampled_memory_is_never_ahead(self):
        varied, twins = fake_episodes((60, 90)), fake_episodes((80, 40))
        varied.arrays["factor"][:60] = np.arange(60) >= 30
        episode, step = paired_steps(varied, twins, 12)
        self.assertTrue((step[episode == 0] >= 30).all() and (step[episode == 0] < 60).all() and (step[episode == 1] < 40).all())
        v = frozen_extractor(varied)(varied, spaces=("memory",))["memory"]
        got = features(v, episode, step)
        for row, (i, t) in enumerate(zip(episode, step)):
            latest = np.flatnonzero((v.episode == i) & (v.step <= t))[-1]
            self.assertTrue(torch.equal(got[row], v.x[latest]))


@unittest.skipUnless((DATA / "familiar/train.npz").exists(), "run collect_memory_novelty_data.py first")
class TestRecordedData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets = {p.relative_to(DATA).with_suffix("").as_posix(): load_set(p) for p in sorted(DATA.glob("*/*.npz"))}

    def test_no_scene_is_shared_between_splits(self):
        # wherever the cube and the goal are, down to 0.1 mm; a varied scene belongs to the split of its twin
        by_split = {}
        for name, s in self.sets.items():
            if name.startswith("familiar_rerun"):                       # new runs of training scenes, on purpose
                continue
            split = name.split("/")[1]
            by_split.setdefault(split, set()).update(s.scene_ids)
            layout = s.arrays["nodes"][s.starts[:-1]][:, [1, 3], 12:14].round(4).reshape(len(s), 4)
            if name.split("/")[0] in ("familiar", "familiar_demos", "scene_swapped"):
                by_split.setdefault(split + " layouts", set()).update(map(tuple, layout.tolist()))
        splits = [k for k in by_split if "layouts" not in k]
        for kind in ("", " layouts"):
            for i, a in enumerate(splits):
                for b in splits[i + 1:]:
                    if a + kind in by_split and b + kind in by_split:
                        # few-shot demos (test only) may share an id with nothing in training
                        self.assertFalse(by_split[a + kind] & by_split[b + kind], f"{a} and {b}{kind}")

    def test_training_episodes_are_familiar(self):
        for name in ("familiar/train", "familiar_demos/train", "familiar/cal", "familiar_demos/cal"):
            s = self.sets[name]
            self.assertEqual({m["condition"] for m in s.meta}, {"familiar"})
            nodes = s.arrays["nodes"]
            self.assertEqual(float(nodes[..., [4, 8, 9, 10, 11]].max()), 0.0)   # no cylinder, yellow, purple, orange, gray
            self.assertLess(float(nodes[:, 3, 13][s.starts[:-1]].max()), 0.0)   # the object starts on its usual side ...
            self.assertGreater(float(nodes[:, 1, 13].min()), 0.0)               # ... and the goal on the other

    def test_swapped_scenes_are_swapped(self):
        s = self.sets["scene_swapped/test"]
        self.assertGreater(float(s.arrays["nodes"][s.starts[:-1], 3, 13].min()), 0.0)
        self.assertLess(float(s.arrays["nodes"][:, 1, 13].max()), 0.0)

    def test_every_varied_episode_has_a_twin(self):
        for name, s in self.sets.items():
            condition, split = name.split("/")
            if CFG["conditions"].get(condition, {}).get("category") in ("B", "C", "very_ood"):
                twin = "wrong_object_twin" if condition == "wrong_object" else "familiar"
                self.assertTrue(set(s.scene_ids) <= set(self.sets[f"{twin}/{split}"].scene_ids), name)


class TestConditions(unittest.TestCase):
    def test_a_twin_is_identical_up_to_the_event(self):
        try:
            from novelty.conditions import record_condition
        except ImportError:
            self.skipTest("MuJoCo is not installed")
        twin = record_condition("familiar", "val", 2)[0]
        for condition in ("object_slip", "put_back_first", "dragged"):
            varied, _, meta = record_condition(condition, "val", 2)
            # the cause (lower friction, another target height) sets in a few steps before the effect is visible
            same = meta["onset"] - 10
            np.testing.assert_array_equal(twin["nodes"][:same], varied["nodes"][:same])
            np.testing.assert_array_equal(twin["state"][:same], varied["state"][:same])


if __name__ == "__main__":
    unittest.main()
