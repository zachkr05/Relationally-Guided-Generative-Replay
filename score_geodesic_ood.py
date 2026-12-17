"""Is an episode out of distribution for the frozen memory tokenizer? Geodesic score and its controls.

The state h_t after the third of the tokenizer's four transformer blocks is compared with a smooth surface
M = {D(z)} fitted to the same states of familiar training episodes. The geodesic score is the length of the shortest
path from M to h_t in the metric G = I + lam^2 J_F^T J_F, where F is the rest of the transformer on this episode's own
past. Every other score uses the same states, time steps, surface and episodes:

  nn              distance to the nearest familiar bank state
  euclid          straight distance to M
  frozen          distance to M in the one matrix G at the Euclidean footpoint
  chord           endpoint distance after lifting both ends through (h, lam F(h))
  line            length of the straight path from the Euclidean footpoint; nothing is optimized along it
  geodesic        optimized path with a free starting point on M
  euclid_local, geodesic_local    divided by the RMS score of the 64 nearest bank footpoints
  length          step number only: what can be had from longer episodes alone
  cov_frozen, cov_geodesic        the same with a local inverse covariance as metric, on a subset

An episode's score is its highest score over the steps the tokenizer keeps (every 8th and the last). An alarm is a
conformal p-value of at most 0.05 against familiar calibration episodes. A high score means a mismatch with this
fitted reference. It does not show that the network lacks a dimension or that the robot will fail.

    python collect_ood_episodes.py --train-data data/memory_train --out data/ood
    python score_geodesic_ood.py --tokenizer checkpoint/tokenizer/best.pt --train-data data/memory_train \
        --ood data/ood --extra data/novel_scene data/novel_scene_swapped --out results/geodesic_ood

Nothing is trained here except the surface, and that only on familiar training episodes. Output files are described
in GEODESIC_OOD.md.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from geodesics.downstream import RemainingBlocks
from geodesics.lbfgs import STATUS
from geodesics.metric import FrozenCovariance, FrozenPullback, LocalCovariance, PullbackMetric
from geodesics.solver import diagnostics, geodesic, ok, project, status_names
from geodesics.surface import fit_surface
from memory_dataset import MemoryEpisodes, collate_episodes, normalize_

ALPHA = 0.05
FAMILIAR = ("familiar_val", "familiar_bank", "familiar_cal", "familiar_test")
MAIN = ("nn", "euclid", "frozen", "chord", "line", "geodesic")
SCORES = MAIN + ("euclid_local", "geodesic_local", "length")
COVARIANCE = ("cov_frozen", "cov_geodesic")
LABELS = {"nn": "Hidden 1-NN", "euclid": "Euclidean surface distance", "frozen": "Frozen metric",
          "chord": "Lifted endpoint chord", "line": "Straight-line integral", "geodesic": "Transformer geodesic",
          "euclid_local": "Locally scaled Euclidean", "geodesic_local": "Locally scaled geodesic",
          "length": "Step number only", "cov_frozen": "Inverse covariance, frozen",
          "cov_geodesic": "Inverse covariance, full path"}


# ----------------------------------------------------------------------------- episodes and their hidden states

@torch.no_grad()
def run_tokenizer(tok, b, layer):
    """Per episode: states after block `layer` (T, H), final output (T, H) and the steps whose token is kept."""
    kept = []
    hook = tok.transformer.layers[layer - 1].register_forward_hook(lambda m, i, o: kept.append(o))
    try:
        out = tok(b["nodes"], b["edges"], b["state"], b["prev_action"], b["contacts"], b["reward"],
                  b["node_mask"], b["edge_mask"], step_mask=b["step_mask"])
    finally:
        hook.remove()
    lengths = b["step_mask"].sum(1).tolist()
    return ([kept[0][e, :n].clone() for e, n in enumerate(lengths)],
            [out["full_memory"][e, :n].clone() for e, n in enumerate(lengths)],
            [out["memory_index"][e][out["memory_mask"][e]].cpu() for e in range(len(lengths))])


class Episodes:
    """Episodes of one set with their hidden states."""

    def __init__(self, name, dataset, rows, tok, stats, layer, device, batch=32):
        self.name, self.rows = name, rows
        self.group = [r.get("group", f"seed/{r['scene_seed']}") for r in rows]
        dataset.rows = rows
        self.states, self.final, self.kept = [], [], []
        for s in range(0, len(rows), batch):
            b = collate_episodes([dataset[i] for i in range(s, min(s + batch, len(rows)))])
            b = normalize_({k: v.to(device) for k, v in b.items()}, stats)
            for mine, new in zip((self.states, self.final, self.kept), run_tokenizer(tok, b, layer)):
                mine.extend(new)
        self.lengths = np.array([len(x) for x in self.states])

    def __len__(self):
        return len(self.rows)

    def tokens(self, episodes=None, every_step=False):
        """(episode, step) of the scored steps."""
        episodes = range(len(self)) if episodes is None else episodes
        steps = [torch.arange(self.lengths[e]) if every_step else self.kept[e] for e in episodes]
        return (np.repeat(list(episodes), [len(s) for s in steps]).astype(int), torch.cat(steps).numpy())

    def gather(self, episode, step):
        return torch.stack([self.states[e][t] for e, t in zip(episode, step)])


def choose(rows, n, rng):
    """One episode from each of n scenes (all scenes if there are fewer)."""
    scenes = {}
    for r in rows:
        scenes.setdefault(r["scene_id"], []).append(r)
    names = sorted(scenes)
    picked = [names[i] for i in rng.permutation(len(names))[:n]]
    return [scenes[s][rng.integers(len(scenes[s]))] for s in picked], set(picked)


# ----------------------------------------------------------------------------- scores of single tokens

class Clock:
    def __init__(self, device):
        self.device, self.seconds, self.count = device, {}, {}

    def __call__(self, name, n, work):
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = work()
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start
        self.count[name] = self.count.get(name, 0) + n
        return out

    def ms(self, name):
        return 1000 * self.seconds[name] / self.count[name] if self.count.get(name) else float("nan")


class Scorer:
    """All scores that need one surface. bank: familiar states (n, H) with the episode each comes from."""

    def __init__(self, surface, bank, bank_episode, lam, knots, starts, clock):
        self.surface, self.bank, self.lam, self.knots, self.starts, self.clock = surface, bank, lam, knots, starts, clock
        self.bank_episode = torch.as_tensor(bank_episode, device=bank.device)
        self.codes = surface.encode(bank)
        self.local = None

    def initial_codes(self, y, own, starts):
        """1-NN distance, and A(y) with the codes of the nearest bank states from starts - 1 different episodes."""
        distance = torch.cdist(y, self.bank)
        if own is not None:                                                 # bank states are not their own neighbours
            distance = distance.masked_fill(torch.as_tensor(own, device=y.device)[:, None] == self.bank_episode, math.inf)
        near, index = distance.topk(min(64, len(self.bank)), largest=False)
        ids = self.bank_episode[index]
        repeated = (ids[:, :, None] == ids[:, None, :]).tril(-1).any(2)
        order = (torch.arange(index.shape[1], device=y.device) + index.shape[1] * repeated).argsort(1)[:, :starts - 1]
        return near[:, 0], torch.cat([self.surface.encode(y)[:, None], self.codes[index.gather(1, order)]], 1)

    def __call__(self, y, F_c, own=None, knots=None, starts=None, max_iter=300):
        """y (n, H) double. Returns {score: (n,)}, {diagnostic: (n,)} and the Euclidean footpoints."""
        n, s, time_ = len(y), self.surface, self.clock
        D, zero, metric = s.decoder, s.zero, PullbackMetric(F_c, self.lam)
        knots, starts = knots or self.knots, starts or self.starts
        nn, codes = time_("nn", n, lambda: self.initial_codes(y, own, starts))
        euclid = time_("euclid", n, lambda: project(D, y, codes, zero))
        frozen = time_("frozen", n, lambda: project(D, y, euclid.all_z, zero, FrozenPullback(metric, euclid.q)))
        chord = time_("chord", n, lambda: project(D, y, euclid.all_z, zero, metric))
        path = time_("geodesic", n, lambda: geodesic(D, metric, y, euclid.all_z, zero, knots, max_iter))

        # s_E <= chord <= geodesic has to hold. Restarting each projection from the footpoint of the longer distance
        # repairs a projection that had stopped in a worse local minimum.
        chord2 = project(D, y, path.z[:, None], zero, metric)
        better = ok(chord2.status) & (~ok(chord.status) | (chord2.distance < chord.distance))
        chord_d, chord_z = torch.where(better, chord2.distance, chord.distance), torch.where(better[:, None], chord2.z, chord.z)
        chord_ok = ok(chord.status) | better
        euclid2 = project(D, y, chord_z[:, None], zero)
        closer = ok(euclid2.status) & (~ok(euclid.status) | (euclid2.distance < euclid.distance))
        euclid_d, euclid_q = torch.where(closer, euclid2.distance, euclid.distance), torch.where(closer[:, None], euclid2.q, euclid.q)
        euclid_ok = ok(euclid.status) | closer
        restarted = (chord.distance - chord_d > 1e-6 * chord_d) | (euclid.distance - euclid_d > 1e-6 * euclid_d)

        checks = diagnostics(D, metric, path)
        line = geodesic_line(metric, euclid.q, y, knots)
        nan = lambda value, good: torch.where(good, value, torch.full_like(value, math.nan))     # noqa: E731
        scores = {"nn": nn, "euclid": nan(euclid_d, euclid_ok), "frozen": nan(frozen.distance, ok(frozen.status)),
                  "chord": nan(chord_d, chord_ok), "line": nan(line, euclid_ok), "geodesic": nan(path.length, ok(path.status))}
        notes = {"z": path.z, "q": path.q, "path": path.path.float(), "status": path.status, "iterations": path.iterations, "gradient": path.gradient, "energy": path.energy,
                 "start_energy": path.start_energy, "start_gain": 1 - path.length / path.straight.clamp(min=zero),
                 "moved": (path.q - euclid_q).norm(dim=1), "code_gap": s.code_gap(path.z), "restarted": restarted, **checks}
        return scores, notes, euclid_q

    def fit_local_scale(self, scores, footpoints, neighbours):
        """Scores of the bank states themselves, each with its own past, at their Euclidean footpoints."""
        good = torch.isfinite(scores["euclid"]) & torch.isfinite(scores["geodesic"])
        self.local = footpoints[good], {m: scores[m][good] for m in ("euclid", "geodesic")}, min(neighbours, int(good.sum()))
        self.floor = {m: float(torch.quantile(v, 0.05)) for m, v in self.local[1].items()}

    def local_scale(self, footpoints):
        where, values, k = self.local
        index = torch.cdist(footpoints, where).topk(k, largest=False).indices
        return {m: (v[index] ** 2).mean(1).sqrt().clamp(min=self.floor[m]) for m, v in values.items()}


def geodesic_line(metric, q, y, knots):
    """Length of the straight path from q to y in the variable metric, with the same number of segments."""
    s = torch.arange(knots + 1, dtype=y.dtype, device=y.device)[:, None] / knots
    with torch.no_grad():
        return metric.steps(q[:, None] + s * (y - q)[:, None]).norm(dim=2).sum(1)


def query_batches(episodes, episode, step, blocks, chunk):
    """Yields (rows, y, F_c) with whole episodes kept together. Each context is the episode's own full-rate past."""
    present, counts = np.unique(episode, return_counts=True)
    group = np.cumsum(counts) // chunk
    for g in np.unique(group):
        mine = present[group == g]
        at = np.flatnonzero(np.isin(episode, mine))
        prefixes = blocks.prefixes([episodes.states[e][:step[episode == e].max() + 1] for e in mine])
        for rows in np.array_split(at, math.ceil(len(at) / chunk)):
            y = episodes.gather(episode[rows], step[rows]).to(blocks.device, blocks.dtype)
            yield rows, y, prefixes.context(np.searchsorted(mine, episode[rows]), step[rows])


def score_tokens(scorer, episodes, episode, step, blocks, chunk, own=False, **kw):
    """Scores and diagnostics of the given tokens. Failed paths are retried once with more starts and iterations."""
    parts, where, foot = [], [], []
    for rows, y, F_c in query_batches(episodes, episode, step, blocks, chunk):
        ids = episode[rows] if own else None
        scores, notes, q = scorer(y, F_c, ids, **kw)
        values = {**scores, **notes}
        bad = np.flatnonzero(~np.all([torch.isfinite(scores[m]).cpu().numpy() for m in MAIN], axis=0))
        values["retried"] = torch.zeros(len(y), dtype=torch.bool, device=y.device)
        if len(bad):
            t = torch.as_tensor(bad, device=y.device)
            again, notes2, q2 = scorer(y[t], F_c.select(t), None if ids is None else ids[bad],
                                       **{**kw, "starts": 2 * scorer.starts, "max_iter": 2000})
            for k, v in {**again, **notes2}.items():
                values[k][t] = v
            q[t], values["retried"][t] = q2, True
        if scorer.local is not None:
            for m, scale in scorer.local_scale(q).items():
                values[f"{m}_local"] = values[m] / scale
        parts.append({k: v.cpu().numpy() for k, v in values.items()})
        where.append(rows)
        foot.append(q)
    order = np.argsort(np.concatenate(where))
    out = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    out["length"] = step.astype(float)
    return out, torch.cat(foot)[torch.as_tensor(order, device=foot[0].device)]


# ----------------------------------------------------------------------------- inverse covariance

def choose_covariance(bank, val, surface):
    """Bandwidth and ridge with the highest likelihood of familiar validation states. Never sees another condition."""
    base = float(torch.cdist(val, bank).topk(min(64, len(bank)), largest=False).values[:, -1].median())
    noise = surface.report["val_rms_distance"] ** 2 / bank.shape[1]
    tried, widths, ridges = [], (0.1, 0.15, 0.25, 0.35, 0.5, 0.7, 1.0), (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
    with torch.no_grad():
        for b in widths:
            for r in ridges:
                metric = LocalCovariance(bank, b * base, r * noise)
                tried.append((float(torch.cat([metric.log_likelihood(v) for v in val.split(32)]).mean()), b * base, r * noise))
    value, bandwidth, ridge = max(tried)
    edge = not (widths[0] * base < bandwidth < widths[-1] * base and ridges[0] * noise < ridge < ridges[-1] * noise)
    if edge:
        print("warning: the covariance bandwidth or ridge is at the edge of its grid")
    return LocalCovariance(bank, bandwidth, ridge), {"bandwidth": bandwidth, "ridge": ridge, "at_grid_edge": edge,
                                                     "val_log_likelihood": value, "tried": tried, "bank_states": len(bank)}


def covariance_scores(scorer, metric, episodes, episode, step, chunk, knots):
    """Frozen and full-path distance in the local inverse covariance. The transformer plays no part in it.

    The gradient tolerance is 1e-3 and not 1e-5: every step needs K Cholesky factors per token, and the lengths
    already agree to about six digits.
    """
    D, zero, out = scorer.surface.decoder, scorer.surface.zero, {k: [] for k in COVARIANCE}
    for rows in np.array_split(np.arange(len(step)), math.ceil(len(step) / chunk)):
        y = episodes.gather(episode[rows], step[rows]).to(scorer.bank.device, torch.float64)
        euclid = project(D, y, scorer.initial_codes(y, None, scorer.starts)[1], zero)

        def both():
            with torch.no_grad():
                frozen_metric = FrozenCovariance.at(metric, euclid.q)
            return project(D, y, euclid.all_z, 1e-7, frozen_metric)
        frozen = scorer.clock("cov_frozen", len(y), both)
        path = scorer.clock("cov_geodesic", len(y),
                            lambda: geodesic(D, metric, y, euclid.z[:, None], 1e-7, knots, 500, 1e-3))
        for k, value, status in (("cov_frozen", frozen.distance, frozen.status), ("cov_geodesic", path.length, path.status)):
            out[k].append(torch.where(ok(status), value, torch.full_like(value, math.nan)).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- episode level

def episode_max(score, episode, n, keep=None):
    """Highest finite score of each of n episodes, over the tokens marked by keep; NaN if an episode has none."""
    use = np.isfinite(score) if keep is None else np.isfinite(score) & keep
    out = np.full(n, -np.inf)
    np.maximum.at(out, episode[use], score[use])
    return np.where(np.isfinite(out), out, np.nan)


def p_values(scores, calibration):
    """Conformal tail probability of each score against the calibration episodes' scores."""
    cal = np.sort(calibration[np.isfinite(calibration)])
    return (1 + len(cal) - np.searchsorted(cal, scores, side="left")) / (len(cal) + 1)


def wins(varied, familiar):
    return (varied[:, None] > familiar[None]) + 0.5 * (varied[:, None] == familiar[None])


def auroc(varied, familiar):
    return float(wins(varied, familiar).mean())


def average_precision(varied, familiar):
    scores, label = np.r_[varied, familiar], np.r_[np.ones(len(varied)), np.zeros(len(familiar))]
    precision = [label[scores >= s].mean() for s in np.unique(varied)]
    return float(np.average(precision, weights=[(varied == s).sum() for s in np.unique(varied)]))


class Bootstrap:
    """Resamples independent scene groups. Twins of familiar test scenes move together with them."""

    def __init__(self, sets, draws, seed):
        rng = np.random.default_rng(seed)
        familiar = sorted(set(sets["familiar_test"].group))
        where = {g: i for i, g in enumerate(familiar)}
        shared = rng.multinomial(len(familiar), np.full(len(familiar), 1 / len(familiar)), size=draws).astype(float)
        self.weight = {}
        for name, s in sets.items():
            if all(g in where for g in s.group):
                self.weight[name] = shared[:, [where[g] for g in s.group]]
            else:
                groups = sorted(set(s.group))
                w = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws).astype(float)
                self.weight[name] = w[:, [groups.index(g) for g in s.group]] if len(groups) > 1 else None

    def auroc(self, name, varied, familiar):
        a, b = self.weight[name], self.weight["familiar_test"]
        if a is None:
            return None
        return np.einsum("bi,ij,bj->b", a, wins(varied, familiar), b) / np.maximum(a.sum(1) * b.sum(1), 1e-9)

    def rate(self, name, flags):
        a = self.weight[name]
        return None if a is None else (a * flags).sum(1) / np.maximum(a.sum(1), 1e-9)


def interval(draws):
    return (float("nan"), float("nan")) if draws is None else tuple(np.quantile(draws, [0.025, 0.975]).tolist())


def evaluate(sets, scores, methods, conditions, boot, cut=None):
    """{method: {condition: {...}}} from token scores. cut: only steps before it count, for calibration too."""
    out = {}
    for m in methods:
        top = {}
        for name, s in sets.items():
            t = scores[name]
            top[name] = episode_max(t[m], t["episode"], len(s), t["valid"] if cut is None else t["valid"] & (t["step"] < cut))
        cal, fam, out[m] = top["familiar_cal"], top["familiar_test"], {}
        for name in ("familiar_test", *conditions):
            p = p_values(top[name], cal)
            alarm, good = p <= ALPHA, np.isfinite(top[name])
            r = {"score": top[name], "p": p, "alarm": alarm, "alarm_rate": float(alarm[good].mean()),
                 "alarm_draws": boot.rate(name, alarm)}
            if name != "familiar_test":
                r.update(auroc=auroc(top[name], fam), draws=boot.auroc(name, top[name], fam), ap=average_precision(top[name], fam))
            out[m][name] = r
    return out


def mean_over(result, conditions, key):
    """Mean over conditions with its interval; every condition counts the same."""
    draws = [result[c][{"auroc": "draws", "alarm_rate": "alarm_draws"}[key]] for c in conditions]
    return float(np.mean([result[c][key] for c in conditions])), np.mean(draws, 0)


# ----------------------------------------------------------------------------- output

def write_csv(path, rows):
    if not rows:
        return
    with (gzip.open(path, "wt", newline="") if path.suffix == ".gz" else path.open("w", newline="")) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows])


def print_table(title, head, rows):
    width = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    print(f"\n{title}")
    for r in [head] + rows:
        print("  " + "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, width))))


def verdict(diff):
    """Reads the pre-declared decision rule off the paired AUROC differences at the first surface dimension."""
    def better(a, b):
        return diff[a, b]["low"] > 0
    lines = []
    if better("geodesic", "euclid"):
        lines.append("The transformer geodesic ranks episodes better than the Euclidean distance to the same surface.")
    else:
        lines.append("No reliable gain of the transformer geodesic over the Euclidean distance to the same surface.")
    if better("geodesic", "frozen") and better("geodesic", "chord"):
        lines.append("It also beats the frozen metric and the endpoint chord, so solving for the path adds something.")
    else:
        lines.append("It does not beat both the frozen metric and the endpoint chord, so no gain can be credited to the path.")
    d = diff["geodesic_local", "euclid_local"]
    lines.append("After local scaling the geodesic is " + ("better than" if d["low"] > 0 else "worse than" if d["high"] < 0
                                                            else "not distinguishable from") + " the Euclidean distance.")
    return lines


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", type=Path, default=Path("checkpoint/tokenizer/best.pt"))
    ap.add_argument("--train-data", type=Path, default=Path("data/memory_train"), help="what the tokenizer was trained on")
    ap.add_argument("--ood", type=Path, default=Path("data/ood"), help="collect_ood_episodes.py output")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="more recorded scenes to score, e.g. data/novel_scene_swapped")
    ap.add_argument("--out", type=Path, default=Path("results/geodesic_ood"))
    ap.add_argument("--layer", type=int, default=3, help="states after this transformer block")
    ap.add_argument("--dims", type=int, nargs="+", default=[4, 8, 16], help="surface dimensions; the first is the declared one")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--surface-steps", type=int, default=8000)
    ap.add_argument("--surface-episodes", type=int, default=3000)
    ap.add_argument("--trained-scenes", type=int, default=100,
                    help="scenes the tokenizer was trained on that are kept out of the surface fit and scored")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--knots", type=int, default=8, help="path segments")
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--neighbours", type=int, default=64, help="bank footpoints for the local scale")
    ap.add_argument("--cov-episodes", type=int, default=10, help="per condition, three times as many familiar; 0 = skip")
    ap.add_argument("--cov-every", type=int, default=2, help="use every nth scored step for the covariance comparison")
    ap.add_argument("--cov-bank", type=int, default=1000)
    ap.add_argument("--refine", type=int, default=12, help="tokens per condition solved again with 16 and 32 segments")
    ap.add_argument("--full-rate", type=int, default=12, help="episodes per set scored at every step; 0 = skip")
    ap.add_argument("--save-paths", action="store_true", help="also store every knot of every path (about 5 kB per token)")
    ap.add_argument("--draws", type=int, default=2000, help="bootstrap draws")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--limit", type=int, help="use only this many episodes per set (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev, rng, began = args.device, np.random.default_rng(args.seed), time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    # --- the frozen tokenizer ---
    from train_tokenizer import build_models                              # needs torch_geometric
    ck = torch.load(args.tokenizer, map_location=dev, weights_only=False)
    tok = build_models(ck["cfg"])[0]
    tok.load_state_dict(ck["tokenizer"])
    tok = tok.to(dev).eval().requires_grad_(False)
    stats, val_frac = ck["stats"], ck.get("args", {}).get("val_frac", 0.1)
    weights = hashlib.sha256(b"".join(v.cpu().numpy().tobytes() for v in tok.state_dict().values())).hexdigest()
    blocks = RemainingBlocks(tok, args.layer, device=dev)
    print(f"tokenizer {args.tokenizer} (epoch {ck.get('epoch')}, trained on {ck.get('args', {}).get('data')}), states after "
          f"block {args.layer} of {len(tok.transformer.layers)}, every {tok.stride}th step and the last")

    # --- episodes; splits are by scene seed ---
    train = MemoryEpisodes(args.train_data, "train", val_frac)
    trained_rows, held = choose(train.rows, args.limit or args.trained_scenes, rng)
    rest = [r for r in train.rows if r["scene_id"] not in held]
    surface_rows = [rest[i] for i in rng.permutation(len(rest))[:args.surface_episodes if not args.limit else 8 * args.limit]]
    load = lambda name, data, rows: Episodes(name, data, rows, tok, stats, args.layer, dev)      # noqa: E731
    sets = {"trained_scenes": load("trained_scenes", train, trained_rows), "surface": load("surface", train, surface_rows)}
    present = sorted(p.name for p in args.ood.iterdir() if (p / "manifest.jsonl").exists())
    missing = [n for n in FAMILIAR if n not in present]
    if missing:
        raise SystemExit(f"{args.ood} lacks {missing}; run collect_ood_episodes.py")
    order = [n for n in ("new_position", "swapped", "swapped_clutter", "keep_out", "goal_occupied", "target_buried",
                         "stack_two", "clear_both", "put_back", "slip") if n in present]
    order += [n for n in present if n not in order and n not in FAMILIAR]
    for name in (*FAMILIAR, *order):
        data = MemoryEpisodes(args.ood / name, "all")
        sets[name] = load(name, data, data.rows[:args.limit])
    extra = []
    for path in args.extra:
        data = MemoryEpisodes(path, "all")
        extra.append(f"recorded:{path.name}")
        sets[extra[-1]] = load(extra[-1], data, data.rows)
    all_trained = {f"seed/{json.loads(line)['scene_seed']}" for line in (args.train_data / "manifest.jsonl").open()}
    seen = {}
    for name in ("surface", "trained_scenes", *FAMILIAR):
        for g in set(sets[name].group):
            if g in seen or (name in FAMILIAR and g in all_trained):
                raise SystemExit(f"scene {g} of {name} is also in {seen.get(g, 'the training data')}")
            seen[g] = name
    for name in order + extra:
        for g in set(sets[name].group):
            if g in all_trained or seen.get(g, "familiar_test") != "familiar_test":
                raise SystemExit(f"scene {g} of {name} is also in {seen.get(g, 'the training data')}")
    n_cal = len(sets["familiar_cal"])
    if n_cal < 19:
        print(f"warning: {n_cal} calibration episodes can never raise an alarm at {ALPHA}; at least 19 are needed")
    (args.out / "splits.json").write_text(json.dumps(
        {n: [{"scene": r["scene_id"], "group": g, "steps": int(L), "success": bool(r["success"])}
             for r, g, L in zip(s.rows, s.group, s.lengths)] for n, s in sets.items()}, indent=0))
    print("episodes: " + ", ".join(f"{n} {len(s)}" for n, s in sets.items()) + f" ({time.time() - began:.0f}s)")

    # --- F_c must reproduce the tokenizer ---
    worst = 0.0
    with torch.no_grad():
        s = sets["familiar_val"]
        for rows, y, F_c in query_batches(s, *s.tokens(), blocks, args.chunk):
            e, t = (v[rows] for v in s.tokens())
            worst = max(worst, float((F_c(y[:, None])[:, 0].float() - torch.stack([s.final[a][b] for a, b in zip(e, t)])).abs().max()))
    if worst > 1e-3:
        raise SystemExit(f"the suffix differs from the tokenizer's own output by {worst:.1e}")

    # --- the familiar surface: the steps that get scored, and as many others from the same episodes ---
    def surface_states(s):
        e, t = s.tokens()
        other_e = rng.integers(len(s), size=len(e))
        other_t = (rng.random(len(e)) * s.lengths[other_e]).astype(int)
        return s.gather(np.r_[e, other_e], np.r_[t, other_t])
    fit_on, stop_on = surface_states(sets["surface"]), surface_states(sets["familiar_val"])

    conditions, tested = ["trained_scenes", *order, *extra], ["familiar_cal", "familiar_test", "trained_scenes", *order, *extra]
    scored = {n: sets[n] for n in tested}
    boot = Bootstrap(scored, args.draws, args.seed)
    cut = int(np.median(sets["familiar_cal"].lengths))
    bank = sets["familiar_bank"]
    run = {"config": {k: str(v) if isinstance(v, Path) else [str(x) for x in v] if k == "extra" else v for k, v in vars(args).items()},
           "tokenizer": {"path": str(args.tokenizer), "weights_sha256": weights, "epoch": ck.get("epoch"), "args": {k: str(v) for k, v in ck.get("args", {}).items()}},
           "suffix_max_difference": worst, "equal_time_steps": cut, "calibration_episodes": n_cal, "surfaces": {}, "unresolved_geodesics": {}, "verdict": {}}
    table, per_condition, differences, token_rows, episode_rows, solver_rows, twin_rows, refined, full_rows = [], [], [], [], [], [], [], [], []

    for d in args.dims:
        surface = fit_surface(fit_on, stop_on, d, args.hidden, args.surface_steps if not args.limit else 400, seed=args.seed, device=dev)
        r = run["surfaces"][d] = surface.report
        print(f"\nsurface d = {d}: familiar validation residual {r['val_residual_share']:.1%} of the variance, decoder Jacobian of "
              f"full rank at {r['jacobian_full_rank_share']:.0%} of the validation codes ({time.time() - began:.0f}s)", flush=True)
        clock = Clock(dev)
        be, bt = bank.tokens()
        scorer = Scorer(surface, bank.gather(be, bt).to(dev, torch.float64), be, args.lam, args.knots, args.starts, clock)
        own, foot = score_tokens(scorer, bank, be, bt, blocks, args.chunk, own=True)
        scorer.fit_local_scale({m: torch.as_tensor(own[m], device=dev) for m in MAIN}, foot, args.neighbours)
        clock.seconds, clock.count = {}, {}

        scores = {}
        for name, s in scored.items():
            e, t = s.tokens()
            scores[name], _ = score_tokens(scorer, s, e, t, blocks, args.chunk)
            scores[name].update(episode=e, step=t, valid=np.all([np.isfinite(scores[name][m]) for m in MAIN], 0))
        print(f"scored {sum(len(v['step']) for v in scores.values())} tokens ({time.time() - began:.0f}s)", flush=True)

        complete = evaluate(scored, scores, SCORES, conditions, boot)
        equal = evaluate(scored, scores, SCORES, conditions, boot, cut)
        for m in SCORES:
            a, ci = mean_over(complete[m], order, "auroc")
            b, cb = mean_over(equal[m], order, "auroc")
            det = mean_over(complete[m], order, "alarm_rate")
            table.append({"d": d, "method": m, "label": LABELS[m], "false_alarms_new_familiar": complete[m]["familiar_test"]["alarm_rate"],
                          "false_alarms_trained_scenes": complete[m]["trained_scenes"]["alarm_rate"], "detection": det[0],
                          "auroc": a, "auroc_low": interval(ci)[0], "auroc_high": interval(ci)[1],
                          "ap": float(np.mean([complete[m][c]["ap"] for c in order])),
                          "equal_time_false_alarms": equal[m]["familiar_test"]["alarm_rate"],
                          "equal_time_detection": mean_over(equal[m], order, "alarm_rate")[0],
                          "equal_time_auroc": b, "equal_time_low": interval(cb)[0], "equal_time_high": interval(cb)[1],
                          "ms_per_token": clock.ms(m)})
            for c in conditions:
                x, y_ = complete[m][c], equal[m][c]
                low, high = interval(x["draws"])
                per_condition.append({"d": d, "method": m, "condition": c, "episodes": len(scored[c]), "alarm_rate": x["alarm_rate"],
                                      "auroc": x["auroc"], "low": low, "high": high, "ap": x["ap"], "equal_time_alarm_rate": y_["alarm_rate"],
                                      "equal_time_auroc": y_["auroc"], "equal_time_low": interval(y_["draws"])[0], "equal_time_high": interval(y_["draws"])[1]})
            for name in ("familiar_test", *conditions):
                x = complete[m][name]
                episode_rows += [{"d": d, "set": name, "scene": row["scene_id"], "group": g, "steps": int(L), "success": bool(row["success"]),
                                  "method": m, "score": v, "p": p, "alarm": int(al)}
                                 for row, g, L, v, p, al in zip(scored[name].rows, scored[name].group, scored[name].lengths, x["score"], x["p"], x["alarm"])]
        pairs = [("geodesic", o) for o in ("euclid", "frozen", "chord", "line", "nn")] + [("geodesic_local", "euclid_local"), ("euclid", "nn")]
        for kind, result in (("complete", complete), ("equal_time", equal)):
            paired = {}
            for a, b in pairs:
                (va, da), (vb, db) = (mean_over(result[m], order, "auroc") for m in (a, b))
                (ra, ea), (rb, eb) = (mean_over(result[m], order, "alarm_rate") for m in (a, b))
                low, high = interval(da - db)
                paired[a, b] = {"low": low, "high": high}
                differences.append({"d": d, "episodes": kind, "method": a, "minus": b, "auroc": va - vb, "low": low, "high": high, "detection": ra - rb,
                                    "detection_low": interval(ea - eb)[0], "detection_high": interval(ea - eb)[1],
                                    "false_alarms": result[a]["familiar_test"]["alarm_rate"] - result[b]["familiar_test"]["alarm_rate"]})
            run["verdict"][f"d={d}, {kind}"] = verdict(paired)

        # --- if paths failed: the best and the worst those tokens could have done to the geodesic's AUROC ---
        unresolved = sum(int((~np.isfinite(v["geodesic"])).sum()) for v in scores.values())
        run["unresolved_geodesics"][d] = {"tokens": unresolved}
        if unresolved:
            for label, familiar_value, varied_value in (("worst", np.inf, 0.0), ("best", 0.0, np.inf)):
                top = {}
                for name, s in scored.items():
                    t = scores[name]
                    filled = np.where(np.isfinite(t["geodesic"]), t["geodesic"], familiar_value if name == "familiar_test" else varied_value)
                    top[name] = np.maximum.reduceat(filled, np.r_[0, np.flatnonzero(np.diff(t["episode"])) + 1])
                run["unresolved_geodesics"][d][f"{label}_mean_auroc"] = float(np.mean([auroc(top[c], top["familiar_test"]) for c in order]))

        # --- twins: equal up to the divergence, then? ---
        fam = {r["scene_id"]: i for i, r in enumerate(sets["familiar_test"].rows)}
        for name in order:
            rows = sets[name].rows
            if "twin" not in rows[0]:
                continue
            for m in SCORES:
                before, higher, n = 0.0, 0.0, 0
                for i, row in enumerate(rows):
                    if row["twin"] not in fam:
                        continue
                    mine, other = scores[name]["episode"] == i, scores["familiar_test"]["episode"] == fam[row["twin"]]
                    a = dict(zip(scores[name]["step"][mine], scores[name][m][mine]))
                    b = dict(zip(scores["familiar_test"]["step"][other], scores["familiar_test"][m][other]))
                    common = sorted(set(a) & set(b))
                    early = [abs(a[t] - b[t]) for t in common if t < row["diverges_at"]]
                    late = [t for t in common if t >= row["diverges_at"]]
                    before = max([before, *early])
                    if late:
                        x, z = max(a[t] for t in late), max(b[t] for t in late)
                        higher, n = higher + (x > z) + 0.5 * (x == z), n + 1
                twin_rows.append({"d": d, "condition": name, "method": m, "pairs": n, "max_difference_before_divergence": before,
                                  "share_higher_after_divergence_same_steps": higher / max(n, 1)})

        # --- solver record ---
        for name in tested:
            t = scores[name]
            solver_rows.append({"d": d, "set": name, "tokens": len(t["step"]), "valid": float(t["valid"].mean()),
                                "retried": float(t["retried"].mean()), "unresolved": int((~t["valid"]).sum()),
                                "statuses": " ".join(f"{k}:{v}" for k, v in zip(*np.unique(status_names(torch.as_tensor(t["status"])), return_counts=True))),
                                "projection_restart_helped": float(t["restarted"].mean()),
                                "order_violations": int(((t["euclid"] > t["chord"] * (1 + 1e-6)) | (t["chord"] > t["geodesic"] * (1 + 1e-6))).sum()),
                                "geodesic_over_euclid_median": float(np.nanmedian(t["geodesic"] / t["euclid"])),
                                "gain_over_straight_start_median": float(np.nanmedian(t["start_gain"])),
                                "tangent_fraction_95": float(np.nanquantile(t["tangent_fraction"], 0.95)),
                                "speed_error_95": float(np.nanquantile(t["speed_error"], 0.95)), "rank_min": int(t["rank"].min()),
                                "code_gap_median": float(np.nanmedian(t["code_gap"])), "iterations_median": float(np.median(t["iterations"]))})
            for i in range(len(t["step"])):
                token_rows.append({"d": d, "set": name, "episode": int(t["episode"][i]), "step": int(t["step"][i]), "valid": int(t["valid"][i]),
                                   "status": STATUS[t["status"][i]], **{m: t[m][i] for m in SCORES if m != "length"},
                                   **{k: t[k][i] for k in ("start_energy", "energy", "gradient", "iterations", "code_gap",
                                                           "tangent_fraction", "speed_error")}})
        np.savez_compressed(args.out / f"geodesics_d{d}.npz", **{
            f"{name}/{k}": scores[name][k].astype(np.float32 if k in ("z", "q", "path") else int)
            for name in tested for k in ("episode", "step", "z", "q", *(["path"] if args.save_paths else []))})

        if d != args.dims[0]:
            continue

        # --- checks on subsets, at the declared dimension only ---
        pick = np.random.default_rng([args.seed, 1])
        for name in ("familiar_test", *conditions):                      # early, middle and late steps of every condition
            t, s = scores[name], scored[name]
            third = np.minimum(3 * t["step"] // s.lengths[t["episode"]], 2)
            rows = np.sort(np.concatenate([pick.permutation(np.flatnonzero(third == k))[:max(1, args.refine // 3)] for k in range(3)]))
            by = {k: score_tokens(scorer, s, t["episode"][rows], t["step"][rows], blocks, args.chunk, knots=k)[0] for k in (args.knots, 16, 32)}
            many = score_tokens(scorer, s, t["episode"][rows], t["step"][rows], blocks, args.chunk, starts=8)[0]
            for i, row in enumerate(rows):
                fine = by[32]["geodesic"][i]
                refined.append({"set": name, "episode": int(t["episode"][row]), "step": int(t["step"][row]), "phase": ("early", "middle", "late")[third[row]],
                                **{f"length_{k}": v["geodesic"][i] for k, v in by.items()}, "change_to_32": abs(by[args.knots]["geodesic"][i] / fine - 1),
                                "change_16_to_32": abs(by[16]["geodesic"][i] / fine - 1),
                                **{f"tangent_fraction_{k}": v["tangent_fraction"][i] for k, v in by.items()},
                                **{f"speed_error_{k}": v["speed_error"][i] for k, v in by.items()},
                                "shorter_with_8_starts": 1 - many["geodesic"][i] / by[args.knots]["geodesic"][i]})
        print(f"refined {len(refined)} paths ({time.time() - began:.0f}s)", flush=True)

        if args.full_rate:
            tops = {}
            names = [n for n in ("familiar_test", "put_back", "slip") if n in scored]
            for name in names:
                s = scored[name]
                few = range(min(len(s), args.full_rate * (2 if name == "familiar_test" else 1)))
                e, t = s.tokens(few, every_step=True)
                every = score_tokens(scorer, s, e, t, blocks, args.chunk)[0]
                kept = np.isin(e * 10000 + t, scores[name]["episode"] * 10000 + scores[name]["step"])
                for m in SCORES:
                    tops[name, m] = episode_max(every[m], e, len(few)), episode_max(every[m], e, len(few), kept)
            for name in names[1:]:
                for m in SCORES:
                    full_rows.append({"condition": name, "method": m, "episodes": len(tops[name, m][0]), "familiar": len(tops["familiar_test", m][0]),
                                      "auroc_every_step": auroc(tops[name, m][0], tops["familiar_test", m][0]),
                                      "auroc_kept_steps": auroc(tops[name, m][1], tops["familiar_test", m][1])})
            print(f"full-rate check done ({time.time() - began:.0f}s)", flush=True)

        if args.cov_episodes:
            few_bank = scorer.bank[torch.as_tensor(np.sort(pick.permutation(len(scorer.bank))[:args.cov_bank]), device=dev)]
            v = sets["familiar_val"]
            ve, vt = v.tokens()
            some = np.sort(pick.permutation(len(ve))[:200])
            metric, run["covariance"] = choose_covariance(few_bank, v.gather(ve[some], vt[some]).to(dev, torch.float64), surface)
            tops, failed, total = {}, 0, 0
            for name in ("familiar_test", "trained_scenes", *order):
                s = scored[name]
                few = range(min(len(s), args.cov_episodes * (3 if name in ("familiar_test", "trained_scenes") else 1)))
                mine = np.flatnonzero(scores[name]["episode"] < len(few))[::-args.cov_every][::-1]
                e, t = scores[name]["episode"][mine], scores[name]["step"][mine]
                found = covariance_scores(scorer, metric, s, e, t, 16 if dev == "cpu" else args.chunk, args.knots)
                good = np.isfinite(found["cov_frozen"]) & np.isfinite(found["cov_geodesic"]) & scores[name]["valid"][mine]
                failed, total = failed + int((~np.isfinite(found["cov_geodesic"])).sum()), total + len(e)
                for m in SCORES + COVARIANCE:
                    tops[name, m] = episode_max(found[m] if m in COVARIANCE else scores[name][m][mine], e, len(few), good)
                print(f"covariance: {name} ({time.time() - began:.0f}s)", flush=True)
            run["covariance"].update(unresolved_paths=failed, tokens=total)
            finite = lambda x: x[np.isfinite(x)]                          # noqa: E731
            subset = [{"method": m, "label": LABELS[m], "ms_per_token": clock.ms(m),
                       **{c: auroc(finite(tops[c, m]), finite(tops["familiar_test", m])) for c in ("trained_scenes", *order)}}
                      for m in SCORES + COVARIANCE]
            for row in subset:
                row["mean"] = float(np.mean([row[c] for c in order]))
            write_csv(args.out / "covariance_subset.csv", subset)

    after = hashlib.sha256(b"".join(v.cpu().numpy().tobytes() for v in tok.state_dict().values())).hexdigest()
    if after != weights:
        raise SystemExit("the tokenizer's weights changed during scoring")
    run["seconds"] = time.time() - began
    for name, rows in (("table", table), ("conditions", per_condition), ("differences", differences), ("episodes", episode_rows),
                       ("solver", solver_rows), ("twins", twin_rows), ("refinement", refined), ("full_rate", full_rows)):
        write_csv(args.out / f"{name}.csv", rows)
    write_csv(args.out / "tokens.csv.gz", token_rows)
    (args.out / "run.json").write_text(json.dumps(run, indent=1, default=float))

    # --- what to look at ---
    d = args.dims[0]
    print_table(f"Episodes flagged as out of distribution (surface d = {d}; first two columns should be near {ALPHA:.0%})",
                ["", "trained", "new fam.", *[c.replace("recorded:", "*") for c in order + extra]],
                [[LABELS[m], *[f"{next(r for r in table if r['d'] == d and r['method'] == m)[k]:.0%}" for k in ("false_alarms_trained_scenes", "false_alarms_new_familiar")],
                  *[f"{next(r for r in per_condition if (r['d'], r['method'], r['condition']) == (d, m, c))['alarm_rate']:.0%}" for c in order + extra]] for m in SCORES])
    for dim in args.dims:
        print_table(f"Mean over {len(order)} unfamiliar conditions, surface d = {dim}",
                    ["", "false alarms", "detection", "AUROC", "95% interval", "AP", f"AUROC, first {cut} steps", "ms/token"],
                    [[r["label"], f"{r['false_alarms_new_familiar']:.1%}", f"{r['detection']:.0%}", f"{r['auroc']:.3f}", f"[{r['auroc_low']:.3f}, {r['auroc_high']:.3f}]",
                      f"{r['ap']:.3f}", f"{r['equal_time_auroc']:.3f}", f"{r['ms_per_token']:.2f}"] for r in table if r["d"] == dim])
        print_table("AUROC differences", ["", "complete episodes", f"first {cut} steps"],
                    [[f"{LABELS[a]} - {LABELS[b]}", *[next(f"{r['auroc']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]" for r in differences
                                                             if (r["d"], r["episodes"], r["method"], r["minus"]) == (dim, kind, a, b)) for kind in ("complete", "equal_time")]]
                     for a, b in pairs])
    print("\nunresolved geodesics: " + ", ".join(f"d = {k}: {v}" for k, v in run["unresolved_geodesics"].items()))
    for line in run["verdict"][f"d={d}, complete"]:
        print(line)
    print(f"\n-> {args.out} ({run['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
