"""
Compare geodesic distance to a learned familiar manifold with nearest-neighbour and local PCA distances

    python evaluate_normal_geodesics.py --budget small                        # the declared subset, every checkpoint
    python evaluate_normal_geodesics.py --budget full                         # every calibration and test episode
    python evaluate_normal_geodesics.py --budget full --runs tokenizer_seed0  # one checkpoint, then the summary of all
    python evaluate_normal_geodesics.py --budget full --summarize             # only the summary, from saved scores

Needs the episodes and checkpoints of the memory-novelty experiment, and collect_hard_pairs.py. For each frozen
tokenizer and each kind of state (full rate, stored steps, stored tokens):

    1. fit two familiar manifolds and two banks on familiar training scenes: first steps only, and all steps
    2. choose the second setting of every method on validation scenes (the first setting is fixed in the config)
    3. score calibration and test episodes with all methods, on the same states
    4. check the path solver on validation scenes: more knots, more starting points, time and memory

Nothing is written outside the results folder; checkpoints are only read.
"""
import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from evaluate_memory_novelty import SHIFT, episode_set, in_category
from geodesics.detectors import (Reference, Rule, Setting, first_rows, hidden_states, query_batches, subset)
from geodesics.downstream import PredictionHeads, RemainingBlocks
from geodesics.lbfgs import STATUS
from geodesics.metric import PullbackMetric
from geodesics.solver import frozen_metric_distance, nearest_fit, ok, point_to_manifold
from geodesics.summary import summarize
from novelty.calibration import combine, episode_scores, p_values
from novelty.episodes import load_set
from novelty.extraction import Extractor
from novelty.geometric_detector import LocalTangent
from novelty.metrics import auroc
from train_memory_tokenizer import familiar_sets, load_tokenizer, step_losses

CONVENTIONS = {
    "reference_set": "image of the smooth decoder D fitted to familiar training states; it can extend beyond them",
    "context": "the episode's own full-rate states before step t, the same for every point of a path",
    "metric": "G_c(h) = I + lam^2 J_F(h)^T J_F(h), depends on the query through its context",
    "episode_score": "p_start from the first step against first-step references, p_peak from the maximum over all "
                     "steps against all-step references, combined as min(1, 2 min(p_start, p_peak))",
}


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["base"]) as f:
        return cfg, yaml.safe_load(f)


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def peak_memory_mb(device):
    if str(device).startswith("cuda"):
        return torch.cuda.max_memory_allocated(device) / 2 ** 20
    unit = 2 ** 20 if sys.platform == "darwin" else 2 ** 10
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit


# Data
def category_of(cfg, base, condition):
    return "hard" if condition in cfg["hard"] else base["conditions"][condition]["category"]


def load_condition(cfg, base, condition, split):
    if condition == "familiar_shifted":                  # the same episodes; score_sets moves them in time
        condition = "familiar"
    if condition not in cfg["hard"]:
        return episode_set(base, condition, split)
    path = Path(cfg["paths"]["hard_pairs"]) / condition / f"{split}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run: python collect_hard_pairs.py")
    return load_set(path)


def scored_conditions(cfg, base):
    """Everything scored on test scenes. The older few-shot demos come from another expert and are left out."""
    skip = ("familiar_rerun", "familiar_demos")
    return [c for c, v in base["conditions"].items() if v["category"] != "demos" and c not in skip] + list(cfg["hard"])


def first_episodes(episodes, n):
    return episodes if n is None or n >= len(episodes) else episodes.subset(range(n))


def check_separate(**groups):
    """Raises if two groups of episodes share a scene. Twins and retries of a scene belong to one split."""
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(groups[a]) & set(groups[b])
            if shared:
                raise RuntimeError(f"{len(shared)} scenes are in both {a} and {b}, e.g. {sorted(shared)[:3]}")


# Fitted on training scenes
class Run:
    """One frozen tokenizer with everything fitted to its familiar states."""

    def __init__(self, cfg, base, checkpoint, device):
        self.cfg, self.base, self.device, self.path = cfg, base, device, Path(checkpoint)
        self.before = checksum(checkpoint)
        self.tokenizer, self.decoders, self.scaler, self.checkpoint = load_tokenizer(checkpoint, device)
        self.extract = Extractor(self.tokenizer, self.scaler, self.checkpoint["use_reward"])
        self.train, self.val = familiar_sets(base["paths"]["data"])
        self.blocks = RemainingBlocks(self.tokenizer, cfg["layer"], device=device)
        self.heads = PredictionHeads(self.decoders, self.train.node_mask, device=device)
        self.states = {"train": hidden_states(self.extract, self.train, cfg["layer"]),
                       "val": hidden_states(self.extract, self.val, cfg["layer"])}
        self.references, self.lambdas, self.scales = {}, {}, []

    def reference(self, kind, part):
        """part: "first" (first scored step of every episode) or "all"."""
        if (kind, part) not in self.references:
            pick = (lambda v: subset(v, first_rows(v))) if part == "first" else (lambda v: v)
            train, val = (pick(self.states[s][kind]) for s in ("train", "val"))
            self.references[kind, part] = Reference(train, self.train, val.x, self.cfg, self.checkpoint["seed"], self.device)
            self.lambdas[kind, part] = self._lambdas(kind, part)
        return self.references[kind, part]

    def _lambdas(self, kind, part, sample=64):
        """{name: lam}. Measures the size of J_F on familiar training states of different episodes."""
        states, rng = self.states["train"], np.random.default_rng(0)
        starts = np.r_[first_rows(states[kind]), len(states[kind].x)]
        some = np.sort(rng.permutation(len(starts) - 1)[:sample])
        rows = starts[some] if part == "first" else rng.integers(starts[some], starts[some + 1])
        singular = torch.cat([torch.linalg.svdvals(PullbackMetric(F, 1.0).jacobian(y))
                              for _, y, F in query_batches(kind, states, rows, self.blocks, self.heads, 256)])
        dim = states[kind].x.shape[1]
        average = float((singular ** 2).sum(1).mean() / dim)            # mean eigenvalue of J_F^T J_F
        values = {str(v): average ** -0.5 if v == "balanced" else float(v) for v in self.cfg["lambdas"]}
        for name, lam in values.items():
            self.scales.append({"states": kind, "reference": part, "lam": name, "value": lam,
                                "mean_eigenvalue_of_second_term": lam ** 2 * average,
                                "largest_eigenvalue_of_second_term_median": lam ** 2 * float((singular[:, 0] ** 2).median()),
                                "rank_of_J_F_median": float((singular > 1e-3 * singular[:, :1]).sum(1).double().median())})
        return values

    def score(self, kind, part, states, rows, setting, solver=None, details=True):
        """({method: (n,) scores}, {lam: {diagnostic: (n,)}}) for rows of states[kind]."""
        solver = {**self.cfg["solver"], **(solver or {})}
        reference, scores, notes = self.reference(kind, part), {}, {}
        for at, y, F in query_batches(kind, states, rows, self.blocks, self.heads, solver["chunk"]):
            found, extra = reference.scores(y, F, setting, self.lambdas[kind, part], solver, details)
            for k, v in found.items():
                scores.setdefault(k, np.empty(len(rows)))[at] = v
            for note in extra:
                store = notes.setdefault(note["lam"], {})
                for k, v in note.items():
                    if k != "lam":
                        store.setdefault(k, np.empty(len(rows), dtype=v.dtype))[at] = v
        return scores, notes


# Choices on validation scenes
def tune(run, kind):
    """Second setting of every method. Returns (Setting, table of everything tried)."""
    cfg, base, t = run.cfg, run.base, run.cfg["tuning"]
    tuned_on = in_category(base, "B") + in_category(base, "C")
    reference, peaks = run.reference(kind, "all"), {}
    for condition in ["familiar", *tuned_on]:
        episodes = episode_set(base, condition, "val")
        states = hidden_states(run.extract, episodes, cfg["layer"])
        v = states[kind]
        last = np.r_[v.episode[1:] != v.episode[:-1], True]
        rows = np.arange(len(v.x))
        if kind == "full_rate":
            rows = np.flatnonzero((v.step % t["val_step"] == t["val_step"] - 1) | (v.step == 0) | last)
        starts = np.r_[0, np.cumsum(np.bincount(v.episode[rows], minlength=len(episodes)))]
        found = {}
        for part in np.array_split(rows, max(1, len(rows) // 2048)):
            y = v.x[torch.as_tensor(part)].to(run.device)
            distances, index = reference.neighbours(y, max([*t["k"], *(k for k, _ in t["k_rank"])]))
            found.setdefault(("nn", 1), []).append(distances[:, 0])
            for k in t["k"]:
                found.setdefault(("knn", k), []).append(distances[:, :k].mean(1))
            for k, r in t["k_rank"]:
                found.setdefault(("pca", (k, r)), []).append(LocalTangent(y, reference.bank.x[index[:, :k]]).scores(r)[0])
            for d in t["d"]:
                m = reference.manifold(d)
                found.setdefault(("manifold", d), []).append(fitted_distance(m, reference, y.double(), index, cfg["solver"]))
        for key, parts in found.items():
            s = torch.cat([p.double() for p in parts]).cpu().numpy()
            peaks.setdefault(key, {})[condition] = episode_scores(s, starts)[0]["max"]
    table = pd.DataFrame([{"states": kind, "method": m, "setting": json.dumps(v),
                           "val_auroc": np.mean([auroc(p[c], p["familiar"]) for c in tuned_on])} for (m, v), p in peaks.items()])
    best = {m: json.loads(g.loc[g.val_auroc.idxmax(), "setting"]) for m, g in table.groupby("method")}
    return Setting(best["manifold"], best["knn"], *best["pca"]), table


def fitted_distance(manifold, reference, y, index, solver):
    starts = reference.starting_codes(manifold, y, index, solver["starts"])
    return nearest_fit(manifold.decoder, y, starts, manifold.zero, solver["max_iter"], solver["gtol"]).distance


# Scoring
def score_sets(run, settings, sets, out):
    """Scores every set with every setting.

    Writes episodes.csv, solver.csv, failures.csv, errors.csv, and every single score to steps.npz.
    """
    cfg, rule = run.cfg, Rule(run.train)
    episode_rows, solver_rows, failures, errors, traces, index = [], [], [], [], {}, []

    def trace(kind, name, condition, split, starts, step, scores):
        store = traces.setdefault(f"{kind}|{name}", {"step": [], **{m: [] for m in scores}})
        begin = sum(len(s) for s in store["step"])
        store["step"].append(np.asarray(step, dtype=np.int16))
        for m, s in scores.items():
            store[m].append(s.astype(np.float32))
        index.extend({"states": kind, "setting": name, "condition": condition, "split": split, "episode": i,
                      "start": begin + a, "stop": begin + b} for i, (a, b) in enumerate(zip(starts[:-1], starts[1:])))
    for (condition, split), episodes in sets.items():
        begin = time.time()
        meta = pd.DataFrame({"condition": condition, "category": category_of(cfg, run.base, condition), "split": split,
                             "episode": np.arange(len(episodes)), "scene": episodes.scene_ids, "length": episodes.lengths,
                             "onset": np.array([m["onset"] for m in episodes.meta], dtype=float),
                             "success": [m["success"] for m in episodes.meta]})

        def decode(index, batch, memory):                       # what the frozen prediction heads get wrong
            losses = step_losses(run.decoders(memory), batch, run.scaler, run.decoders.horizons)
            found = {k: (l * w).sum(1) / w.sum(1).clamp(min=1) for k, (l, w) in losses.items()}
            for b, i in enumerate(index):
                errors.append({"condition": condition, "split": split, "episode": int(i), **{k: v[b].item() for k, v in found.items()}})

        shift = SHIFT if condition == "familiar_shifted" else 0
        states = hidden_states(run.extract, episodes, cfg["layer"], per_batch=decode, shift=shift)
        clock = np.concatenate([np.arange(n) for n in episodes.lengths])
        simple = {"rule": rule(episodes), "elapsed": clock.astype(float) + shift}
        for method, per_step in simple.items():
            s, top = episode_scores(per_step, episodes.starts)
            episode_rows.append(meta.assign(states="-", setting="-", method=method, initial=s["initial"], max=s["max"],
                                            mean=s["mean"], max_step=top))
        trace("-", "-", condition, split, episodes.starts, clock, simple)
        for kind, by_name in settings.items():
            v = states[kind]
            first = first_rows(v)
            starts = np.r_[first, len(v.x)]
            for name, setting in by_name.items():
                opening, note_first = run.score(kind, "first", states, first, setting)
                running, note_all = run.score(kind, "all", states, np.arange(len(v.x)), setting)
                trace(kind, name, condition, split, starts, v.step, running)
                for method in running:
                    s, top = episode_scores(running[method], starts)
                    episode_rows.append(meta.assign(states=kind, setting=name, method=method, initial=opening[method],
                                                    max=s["max"], mean=s["mean"], max_step=v.step[first + top]))
                limit = {part: gap_limit(run, kind, part, setting.d) for part in ("first", "all")}
                for part, notes, where in (("first", note_first, first), ("all", note_all, np.arange(len(v.x)))):
                    for lam, n in notes.items():
                        solver_rows.append({"states": kind, "setting": name, "reference": part, "condition": condition,
                                            "split": split, "lam": lam, **solver_summary(n, limit[part])})
                        bad = np.flatnonzero(~converged(n["status"]) | ~converged(n["fit_status"]) | n["ambiguous"])
                        failures += [{"states": kind, "setting": name, "reference": part, "condition": condition, "split": split,
                                      "lam": lam, "episode": v.episode[where[i]], "step": v.step[where[i]],
                                      "status": STATUS[n["status"][i]], "fit_status": STATUS[n["fit_status"][i]],
                                      **{k: n[k][i] for k in ("ambiguous", "iterations", "length", "euclidean", "tangency", "code_gap")}}
                                     for i in bad]
        print(f"    {condition}/{split}: {len(episodes)} episodes, {time.time() - begin:.0f} s", flush=True)
    table = pd.concat(episode_rows, ignore_index=True)
    table = add_p_values(table, cfg["calibration"])
    table.to_csv(out / "episodes.csv", index=False, float_format="%.6g")
    pd.DataFrame(solver_rows).to_csv(out / "solver.csv", index=False, float_format="%.6g")
    columns = ["states", "setting", "reference", "condition", "split", "lam", "episode", "step", "status", "fit_status",
               "ambiguous", "iterations", "length", "euclidean", "tangency", "code_gap"]
    pd.DataFrame(failures, columns=columns).to_csv(out / "failures.csv", index=False, float_format="%.6g")
    pd.DataFrame(errors).sort_values(["condition", "split", "episode"]).to_csv(out / "errors.csv", index=False, float_format="%.6g")
    pd.DataFrame(index).to_csv(out / "steps_index.csv.gz", index=False)
    np.savez_compressed(out / "steps.npz", **{f"{k}|{m}": np.concatenate(v) for k, store in traces.items() for m, v in store.items()})
    return table


def converged(status):
    return np.isin(status, [STATUS.index("converged"), STATUS.index("zero")])


def gap_limit(run, kind, part, d):
    """99th percentile of the nearest-training-code distance over familiar validation states."""
    reference = run.reference(kind, part)
    manifold = reference.manifold(d)
    if "code_gap_99" not in manifold.report:
        val = reference.val[:: max(1, len(reference.val) // 2000)].to(run.device).double()
        manifold.report["code_gap_99"] = float(manifold.code_gap(manifold.encode(val)).quantile(0.99))
    return manifold.report["code_gap_99"]


def solver_summary(n, limit):
    q = lambda k, p: float(np.percentile(n[k], p))
    return {"queries": len(n["status"]), "failed_share": float(np.mean(~converged(n["status"]))),
            "fit_failed_share": float(np.mean(~converged(n["fit_status"]))), "ambiguous_share": float(np.mean(n["ambiguous"])),
            "iterations_median": q("iterations", 50), "iterations_max": int(n["iterations"].max()),
            "tangency_median": q("tangency", 50), "tangency_99": q("tangency", 99), "tangency_max": float(n["tangency"].max()),
            "speed_over_length_min": float(np.min(n["speed"] / np.maximum(n["length"], 1e-30))),
            "speed_over_length_max": float(np.max(n["speed"] / np.maximum(n["length"], 1e-30))),
            "unevenness_max": float(n["unevenness"].max()),
            "length_over_euclidean_median": float(np.median(n["length"] / np.maximum(n["euclidean"], 1e-30))),
            "straight_over_length_median": float(np.median(n["straight"] / np.maximum(n["length"], 1e-30))),
            "straight_over_length_max": float(np.max(n["straight"] / np.maximum(n["length"], 1e-30))),
            "start_moved_over_length_median": float(np.median(n["moved"] / np.maximum(n["length"], 1e-30))),
            "downstream_share_median": q("downstream_share", 50), "code_gap_median": q("code_gap", 50),
            "beyond_training_codes_share": float(np.mean(n["code_gap"] > limit))}


def add_p_values(table, cfg):
    """p_start, p_peak, their combination and the alarm, from familiar calibration episodes only.

    With fewer than cfg["minimum"] calibration episodes the alarm is missing; scores and p-values are still there.
    """
    key, parts = ["states", "setting", "method"], []
    for _, g in table.groupby(key, sort=False):
        cal, g = g[g.split == "cal"], g.copy()
        test = g.split == "test"
        start, peak = p_values(cal.initial, g.initial[test]), p_values(cal["max"], g["max"][test])
        g.loc[test, "p_start"], g.loc[test, "p_peak"], g.loc[test, "p"] = start, peak, combine(start, peak)
        possible = len(cal) >= cfg["minimum"]           # with fewer, even the smallest p-value stays above alpha
        g.loc[test, "alarm"] = (g.loc[test, "p"] <= cfg["alpha"] + 1e-12).astype(float) if possible else np.nan
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


# Numerical checks
def benchmark(run, kind, setting, out):
    """More knots, more starting points, time and memory on validation scenes. Writes resolution.csv, starts.csv and
    runtime.csv."""
    cfg, b = run.cfg, run.cfg["benchmark"]
    reference, rng = run.reference(kind, "all"), np.random.default_rng(0)
    manifold, knots, starts_rows, runtime = reference.manifold(setting.d), [], [], {}
    each = b["queries"] // len(b["conditions"])
    for condition in b["conditions"]:
        states = hidden_states(run.extract, load_condition(cfg, run.base, condition, "val").subset(range(10)), cfg["layer"])
        rows = np.sort(rng.permutation(len(states[kind].x))[:each])
        for at, y, F in query_batches(kind, states, rows, run.blocks, run.heads, 10 ** 6):
            _, index = reference.neighbours(y, setting.pca_k)
            codes = reference.starting_codes(manifold, y, index, b["starts"])
            fit = nearest_fit(manifold.decoder, y, codes, manifold.zero, cfg["solver"]["max_iter"], cfg["solver"]["gtol"])
            for lam_name, lam in run.lambdas[kind, "all"].items():
                metric, found = PullbackMetric(F, lam), {}
                for K in b["knots"]:
                    begin = time.time()
                    found[K] = point_to_manifold(manifold.decoder, metric, y, fit.z, manifold.zero, K,
                                                 cfg["solver"]["max_iter"], cfg["solver"]["gtol"])
                    runtime.setdefault((lam_name, K), []).append((time.time() - begin, len(y)))
                finest = found[b["knots"][-1]]
                for K, g in found.items():
                    knots += [{"states": kind, "condition": condition, "lam": lam_name, "knots": K, "query": i,
                               "length": float(g.length[i]), "length_change_to_finest": float(g.length[i] / finest.length[i] - 1),
                               "start_shift_to_finest": float((g.q[i] - finest.q[i]).norm() / finest.length[i]),
                               "speed_over_length": float(g.speed[i] / g.length[i]), "tangency": float(g.tangency[i]),
                               "unevenness": float(g.unevenness[i]), "iterations": int(g.iterations[i]),
                               "status": STATUS[int(g.status[i])]} for i in range(len(y))]
                # every distinct Euclidean solution as the start of its own path
                m, s = codes.shape[:2]
                each_row = torch.arange(m, device=y.device).repeat_interleave(s)
                g = point_to_manifold(manifold.decoder, metric.select(each_row), y[each_row], fit.all_z.reshape(m * s, -1),
                                      manifold.zero, cfg["solver"]["knots"], cfg["solver"]["max_iter"], cfg["solver"]["gtol"])
                length = torch.where(ok(g.status), g.length, torch.full_like(g.length, float("inf"))).reshape(m, s)
                q, chosen = g.q.reshape(m, s, -1), found[b["knots"][0]].length
                best = length.min(1)
                apart = (q - q[torch.arange(m, device=q.device), best.indices][:, None]).norm(dim=2) > 0.1 * best.values[:, None]
                close = length <= 1.01 * best.values[:, None]
                starts_rows += [{"states": kind, "condition": condition, "lam": lam_name, "query": i,
                                 "length_from_euclidean_best": float(chosen[i]), "length_best_of_all_starts": float(best.values[i]),
                                 "improvement": float(1 - best.values[i] / chosen[i]),
                                 "local_minima": int(len(torch.unique((length[i][length[i].isfinite()] / best.values[i] * 1e3).round()))),
                                 "ambiguous": bool((apart & close)[i].any()), "failed_starts": int((~length[i].isfinite()).sum())}
                                for i in range(m)]
    pd.DataFrame(knots).to_csv(out / f"resolution_{kind}.csv", index=False, float_format="%.6g")
    pd.DataFrame(starts_rows).to_csv(out / f"starts_{kind}.csv", index=False, float_format="%.6g")
    return [{"states": kind, "method": f"geodesic@{lam}", "knots": K, "ms_per_query": 1000 * sum(t for t, _ in v) / sum(n for _, n in v),
             "queries": sum(n for _, n in v)} for (lam, K), v in runtime.items()]


def time_methods(run, kind, setting):
    """Milliseconds per query of every method, each timed on its own from the hidden state to the score."""
    states, cfg = hidden_states(run.extract, run.val.subset(range(12)), run.cfg["layer"]), run.cfg["solver"]
    reference, rows = run.reference(kind, "all"), np.arange(len(states[kind].x))
    m, lam, total = reference.manifold(setting.d), list(run.lambdas[kind, "all"].items()), {}
    sync = torch.cuda.synchronize if str(run.device).startswith("cuda") else (lambda: None)
    for _, y, F in query_batches(kind, states, rows, run.blocks, run.heads, cfg["chunk"]):
        def fit():
            _, index = reference.neighbours(y, setting.pca_k)
            return nearest_fit(m.decoder, y, reference.starting_codes(m, y, index, cfg["starts"]), m.zero, cfg["max_iter"], cfg["gtol"])
        methods = {"nn": lambda: reference.bank.search(y.float(), 1), "knn": lambda: reference.bank.search(y.float(), setting.k),
                   "pca": lambda: LocalTangent(y.float(), reference.bank.x[reference.bank.search(y.float(), setting.pca_k)[1]]).scores(setting.rank),
                   "fit": fit}
        for name, value in lam:
            metric = PullbackMetric(F, value)
            methods[f"frozen@{name}"] = lambda metric=metric: frozen_metric_distance(m.decoder, metric, y, fit().z)
            methods[f"geodesic@{name}"] = lambda metric=metric: point_to_manifold(m.decoder, metric, y, fit().z, m.zero, cfg["knots"], cfg["max_iter"], cfg["gtol"])
        for name, f in methods.items():
            sync()
            begin = time.time()
            f()
            sync()
            total[name] = total.get(name, 0.0) + time.time() - begin
    return [{"states": kind, "method": k, "knots": cfg["knots"] if "geodesic" in k else np.nan,
             "ms_per_query": 1000 * t / len(rows), "queries": len(rows)} for k, t in total.items()]


def evaluate(cfg, base, checkpoint, budget, out, device):
    begin, limits = time.time(), cfg["budgets"][budget]
    out.mkdir(parents=True, exist_ok=True)
    run = Run(cfg, base, checkpoint, device)
    if not run.checkpoint["trained"]:
        print("    note: this is an untrained tokenizer", flush=True)
    sets = {("familiar", "cal"): first_episodes(load_condition(cfg, base, "familiar", "cal"), limits["cal"])}
    for condition in scored_conditions(cfg, base):
        n = limits["familiar"] if condition.startswith("familiar") else limits["varied"]
        sets[condition, "test"] = first_episodes(load_condition(cfg, base, condition, "test"), n)
    check_separate(training=run.checkpoint["train_scenes"] + run.train.scene_ids,
                   validation=run.checkpoint["val_scenes"] + run.val.scene_ids,
                   calibration=sets["familiar", "cal"].scene_ids,
                   test=[s for (_, split), e in sets.items() if split == "test" for s in e.scene_ids])

    declared = Setting(cfg["manifold"]["d"], cfg["neighbors"]["k"], cfg["neighbors"]["k"], cfg["neighbors"]["rank"])
    settings, tried = {}, []
    for kind in limits["states"] or cfg["states"]:
        settings[kind] = {"declared": declared}
        run.reference(kind, "all")
        if limits["tune"]:
            settings[kind]["tuned"], table = tune(run, kind)
            tried.append(table)
        print(f"    {kind}: lam {run.lambdas[kind, 'all']}, settings {settings[kind]}, {time.time() - begin:.0f} s", flush=True)
    if tried:
        pd.concat(tried).to_csv(out / "tuning.csv", index=False, float_format="%.6g")
    score_sets(run, settings, sets, out)
    runtime = []
    for kind, by_name in settings.items():
        runtime += benchmark(run, kind, by_name["declared"], out) + time_methods(run, kind, by_name["declared"])
    memory = peak_memory_mb(device)
    pd.DataFrame(runtime).assign(device=str(device), peak_memory_mb=memory).to_csv(out / "runtime.csv", index=False, float_format="%.6g")
    pd.DataFrame(run.scales).to_csv(out / "metric_scale.csv", index=False, float_format="%.6g")
    pd.DataFrame([{"states": kind, "reference": part, **m.report} for (kind, part), r in run.references.items()
                  for m in r.manifolds.values()]).to_csv(out / "manifold.csv", index=False, float_format="%.6g")
    if checksum(checkpoint) != run.before:
        raise RuntimeError(f"{checkpoint} changed during the evaluation")
    info = {"evidence": "real", "data": "recorded MuJoCo episodes", "budget": {budget: limits}, "checkpoint": str(checkpoint),
            "checkpoint_sha256": run.before, "tokenizer_trained": run.checkpoint["trained"],
            "tokenizer_best_epoch": run.checkpoint.get("best_epoch"), "tokenizer_epochs": len(run.checkpoint.get("history", [])),
            "layer": f"output of transformer block {cfg['layer']} of {base['model']['num_layers']}", **CONVENTIONS,
            "settings": {k: {n: s._asdict() for n, s in v.items()} for k, v in settings.items()},
            "episodes": {f"{c}/{s}": len(e) for (c, s), e in sets.items()}, "config": cfg, "device": str(device),
            "python": platform.python_version(), "torch": torch.__version__, "minutes": round((time.time() - begin) / 60, 1),
            "peak_memory_mb": round(memory)}
    (out / "run.json").write_text(json.dumps(info, indent=1))
    print(f"    finished in {info['minutes']} minutes, peak memory {memory:.0f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/normal_geodesics.yaml")
    ap.add_argument("--budget", default="small", help="a budget of the config: small or full")
    ap.add_argument("--checkpoints", help="folder with tokenizer_seed*.pt; default: the one of the base config")
    ap.add_argument("--runs", nargs="*", help="checkpoint names, e.g. tokenizer_seed0; default: every trained tokenizer")
    ap.add_argument("--out", help="default: the results folder of the config")
    ap.add_argument("--summarize", action="store_true", help="only rebuild the summary tables")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg, base = load_config(args.config)
    out = Path(args.out or cfg["paths"]["results"]) / args.budget
    if not args.summarize:
        folder = Path(args.checkpoints or base["paths"]["checkpoints"])
        runs = args.runs or sorted(p.stem for p in folder.glob("tokenizer_seed*.pt"))
        if not runs:
            raise SystemExit(f"no tokenizer in {folder}; run: python train_memory_tokenizer.py")
        for name in runs:
            print(name, flush=True)
            evaluate(cfg, base, folder / f"{name}.pt", args.budget, out / name, args.device)
    summarize(cfg, base, out)


if __name__ == "__main__":
    main()
