"""Turns the saved episode scores into metrics: per checkpoint, then across seeds with scene-level intervals.

Files written to the results folder:
    metrics.csv       one row per checkpoint, representation, method, episode statistic and comparison
    summary.csv       the same, mean and SD over seeds, with bootstrap intervals over scenes
    differences.csv   proposed score minus each alternative, AUROC, with paired bootstrap intervals
    latency.csv       steps from the start of an event to the first alarm
    information.csv   rank correlation of novelty scores with the tokenizer's own decoding error
    counts.json       sample sizes, and comparisons with too few episodes to support a conclusion
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from novelty.calibration import STATISTICS, combine, p_values, threshold
from novelty.detectors import LABELS
from novelty.metrics import auprc, fpr_at_tpr, interval, scene_draws, wins

SELECTED = "selected"           # stands for the representation each method picked on validation scenes
PROPOSED = "tangent_normal"
KEYS = ["trained", "space", "method", "statistic", "comparison"]
FEW = 20                        # fewer novel episodes than this is reported as too few


def _conditions(cfg, letters):
    return [c for c, v in cfg["conditions"].items() if v["category"] in letters]


def comparisons(cfg):
    """{name: (novel conditions, familiar conditions, calibration set, objective whose settings are used)}"""
    out = {}
    for c, v in cfg["conditions"].items():
        if c != "familiar":
            ref = "familiar_demos" if v["category"] == "demos" else "familiar"
            if c == "familiar_demos":                   # compared with new familiar episodes, calibrated on demos
                out[c] = [c], ["familiar"], "familiar_demos", "novel"
            else:
                out[c] = [c], [ref], ref, "novel"
    b, c = _conditions(cfg, "B"), _conditions(cfg, "C")
    out["B"] = b, ["familiar"], "familiar", "novel"
    out["C"] = c, ["familiar"], "familiar", "novel"
    out["C vs A and B"] = c, ["familiar", *b], "familiar", "missing"
    return out


class Scored:
    """Scores of one checkpoint, looked up by (objective, space, method)."""

    def __init__(self, folder):
        self.scores = pd.read_csv(folder / "scores.csv.gz")
        self.scores["scene"] = self.scores["scene"].astype(str)
        selection = pd.read_csv(folder / "selection.csv")
        self.groups = {k: g for k, g in self.scores.fillna({"k": -1, "setting": -1}).groupby(["space", "method", "k", "setting"])}
        self.config, self.best = {}, {}
        for r in selection.fillna({"k": -1, "setting": -1}).itertuples():
            self.config[r.objective, r.space, r.method] = (r.space, r.method, r.k, r.setting)
            if r.headline:
                self.best[r.objective, r.method] = r.space
                self.config[r.objective, SELECTED, r.method] = (r.space, r.method, r.k, r.setting)
        self.cache = {}

    def get(self, objective, space, method):
        """{(condition, split): DataFrame} with a p-value column for every statistic and for the combined test."""
        key = self.config.get((objective, space, method))
        if key is None:
            return None
        if key not in self.cache:
            table = self.groups[key]
            self.cache[key] = {k: g.sort_values("episode") for k, g in table.groupby(["condition", "split"])}
        return self.cache[key]


def _evidence(found, names, cal, statistic):
    """(values to rank, p-values, scenes) of the test episodes of some conditions."""
    g = pd.concat([found[n, "test"] for n in names])
    c = found[cal, "cal"]
    p = {s: p_values(c[s], g[s]) for s in (("initial", "max") if statistic == "combined" else (statistic,))}
    if statistic == "combined":
        p = combine(p["initial"], p["max"])
        return -p, p, g["scene"].to_numpy()
    return g[statistic].to_numpy(), p[statistic], g["scene"].to_numpy()


def detection(cfg, runs):
    """(metrics of every checkpoint, summary over seeds, proposed score minus each alternative)

    Works through one comparison at a time and only keeps the sum of the win matrices over seeds, because with
    hundreds of episodes on both sides the matrices of all comparisons together would take many gigabytes.
    """
    alpha, n_boot = cfg["calibration"]["alpha"], cfg["evaluation"]["bootstrap"]
    rows, limits, gaps = [], {}, []
    for comparison, (novel, familiar, cal, objective) in comparisons(cfg).items():
        total, by_seed, draws = {}, {}, None                # both keyed by (trained, space, method, statistic)
        for name, (trained, seed, scored) in runs.items():
            for space, method in sorted({(s, m) for _, s, m in scored.config}):
                found = scored.get(objective, space, method)
                if found is None or any((n, "test") not in found for n in [*novel, *familiar]):
                    continue
                for statistic in (*STATISTICS, "combined"):
                    x, px, sx = _evidence(found, novel, cal, statistic)
                    own_cal = "familiar" if comparison == "familiar_demos" else cal
                    y, py, sy = _evidence(found, familiar, own_cal, statistic)
                    row = dict(run=name, seed=seed, trained=trained, space=space, method=method, statistic=statistic,
                               comparison=comparison, n_novel=len(x), n_familiar=len(y), n_calibration=len(found[cal, "cal"]),
                               tpr=float(np.mean(px <= alpha)), fpr=float(np.mean(py <= alpha)))
                    if space == SELECTED:
                        row["chosen_space"] = scored.best[objective, method]
                    if own_cal == cal or statistic == "combined":       # raw scores with two calibrations do not compare
                        w = wins(x, y)
                        row.update(auroc=w.mean(), auprc=auprc(x, y), fpr95=fpr_at_tpr(x, y))
                        key = trained, space, method, statistic
                        total[key] = total.get(key, 0) + w.astype(np.float32)
                        by_seed.setdefault(key, {})[seed] = w.mean()
                        if draws is None:
                            draws = scene_draws(sx, sy, n_boot)
                        at = {s: i for i, s in enumerate(sy)}
                        pairs = [(i, at[s]) for i, s in enumerate(sx) if s in at] if len(familiar) == 1 else []
                        if len(pairs) == len(sx):
                            row["beats_twin"] = float(np.mean([w[i, j] for i, j in pairs]))
                    rows.append(row)

        for key, w in total.items():
            limits[(*key, comparison)] = interval(w / len(by_seed[key]), *draws)
        for trained, space, method, statistic in total:
            if method != PROPOSED:
                continue
            for other in {k[2] for k in total} - {PROPOSED, "elapsed"}:
                mine, theirs = (trained, space, PROPOSED, statistic), (trained, SELECTED if other == "symbolic" else space, other, statistic)
                if theirs not in total or by_seed[mine].keys() != by_seed[theirs].keys():
                    continue
                d = np.array([by_seed[mine][s] - by_seed[theirs][s] for s in by_seed[mine]])
                low, high = interval((total[mine] - total[theirs]) / len(d), *draws)
                gaps.append(dict(trained=trained, space=space, statistic=statistic, comparison=comparison, other=other,
                                 difference=d.mean(), low=low, high=high, seed_sd=d.std(ddof=1) if len(d) > 1 else np.nan,
                                 seeds_better=int((d > 0).sum()), seeds=len(d)))
    metrics = pd.DataFrame(rows)
    values = ["auroc", "auprc", "fpr95", "tpr", "fpr", "beats_twin"]
    grouped = metrics.groupby(KEYS)
    summary = grouped[values].mean().join(grouped[values].std().add_suffix("_sd"))
    summary = summary.join(grouped[["n_novel", "n_familiar", "n_calibration"]].first()).join(grouped.size().rename("seeds"))
    summary["auroc_low"], summary["auroc_high"] = np.array([limits.get(k, (np.nan, np.nan)) for k in summary.index]).T
    return metrics, summary.reset_index(), pd.DataFrame(gaps)


def latency(cfg, runs, folders):
    """Alarms of the combined detector, read step by step: at the first step, or when a step's score is extreme."""
    half = cfg["calibration"]["alpha"] / 2                  # each of the two tests gets half of alpha
    rows = []
    for name, (trained, seed, scored) in runs.items():
        if not (folders[name] / "traces.npz").exists():
            continue
        index, traces = pd.read_csv(folders[name] / "trace_index.csv"), np.load(folders[name] / "traces.npz")
        for key in traces.files:
            space, method = key.split("|")
            found, line = scored.get("novel", space, method), traces[key]
            sizes = index["tokens"] if space == "memory" else index["length"]
            starts = np.r_[0, np.cumsum(sizes)]
            if found is None or len(line) != starts[-1]:
                raise RuntimeError(f"{name}: trace {key} does not match its index")
            cal = found["familiar", "cal"]
            first, highest = threshold(cal["initial"], half), threshold(cal["max"], half)
            stride = cfg["model"]["stride"]
            for c in [c for c, v in cfg["conditions"].items() if v.get("event")]:
                early, waits, missed = 0, [], 0
                for i in index.index[(index.condition == c) & (index.split == "test")]:
                    if np.isnan(index.onset[i]):
                        continue
                    s = line[starts[i]:starts[i + 1]]
                    steps = np.arange(len(s)) if space != "memory" else np.minimum((np.arange(len(s)) + 1) * stride, index.length[i]) - 1
                    alarm = s > highest
                    alarm[0] |= s[0] > first
                    early += bool(alarm[steps < index.onset[i]].any())
                    after = steps[alarm & (steps >= index.onset[i])]
                    if len(after):
                        waits.append(after[0] - index.onset[i])
                    else:
                        missed += 1
                n = len(waits) + missed
                rows.append(dict(run=name, seed=seed, space=space, method=method, headline=scored.best.get(("novel", method)) == space or space == "-",
                                 condition=c, episodes=n, detected=len(waits) / n, alarm_before_event=early / n,
                                 median_steps=np.median(waits) if waits else np.nan, mean_steps=np.mean(waits) if waits else np.nan))
    return pd.DataFrame(rows)


def information(cfg, runs, folders):
    """Does a higher novelty score go with worse decoding by the tokenizer's own heads? Spearman, over test episodes."""
    use = _conditions(cfg, ["A", "B", "C", "swapped", "very_ood"])
    use = [c for c in use if c != "familiar_demos"]
    n_boot, rows, boots = cfg["evaluation"]["bootstrap"], [], {}
    rank = lambda x: pd.DataFrame(x).rank().to_numpy()
    for name, (trained, seed, scored) in runs.items():
        if not trained:
            continue
        errors = pd.read_csv(folders[name] / "decoder_errors.csv")
        errors = errors[(errors.split == "test") & errors.condition.isin(use)]
        heads = [c for c in errors.columns if c not in ("condition", "split", "episode")]
        for (objective, space, method) in scored.config:
            if objective != "novel" or space not in (SELECTED, "full_memory", "-"):
                continue
            table = pd.concat([scored.get("novel", space, method)[c, "test"] for c in use])
            both = table.merge(errors, on=["condition", "split", "episode"])
            scenes, at = np.unique(both.scene, return_inverse=True)
            picks = np.random.default_rng(0).integers(0, len(scenes), (min(n_boot, 200), len(scenes)))
            members = [np.flatnonzero(at == s) for s in range(len(scenes))]
            for statistic in ("max", "mean"):
                s, e = rank(both[[statistic]]), rank(both[heads])
                corr = [np.corrcoef(s[:, 0], e[:, j])[0, 1] for j in range(len(heads))]
                for h, r in zip(heads, corr):
                    rows.append(dict(run=name, seed=seed, space=space, method=method, statistic=statistic, error=h, spearman=r, episodes=len(both)))
            if space == SELECTED and method in (PROPOSED, "nn", "knn"):
                s = both["mean"].to_numpy()
                boot = []
                for p in picks:
                    rows_of = np.concatenate([members[q] for q in p])
                    r = rank(np.column_stack([s[rows_of], both[heads].to_numpy()[rows_of]]))
                    boot.append(np.corrcoef(r.T)[0, 1:])
                boots.setdefault(method, []).append(np.array(boot))
    table = pd.DataFrame(rows)
    gaps = []
    for other in ("nn", "knn"):
        if PROPOSED in boots and other in boots:
            d = np.mean(boots[PROPOSED], axis=0) - np.mean(boots[other], axis=0)
            for j, h in enumerate(heads):
                gaps.append(dict(error=h, other=other, low=np.percentile(d[:, j], 2.5), high=np.percentile(d[:, j], 97.5)))
    return table, pd.DataFrame(gaps)


def headline(cfg, summary, trained=True):
    """Share of episodes each method flags at 5% allowed false alarms, and how well it separates C from A and B."""
    s = summary[(summary.trained == trained) & (summary.space == SELECTED) & (summary.statistic == "combined")]
    flagged, scores = s.pivot(index="method", columns="comparison", values="tpr"), s.pivot(index="method", columns="comparison", values="auroc")
    false_alarms = s[s.comparison == "B"].set_index("method").fpr
    table = pd.DataFrame({"Familiar (false alarms)": false_alarms, "Swapped scene": flagged["scene_swapped"],
                          "Yellow cylinder, purple goal": flagged["very_ood"], "B: new values": flagged["B"],
                          "C: missing factors": flagged["C"], "AUROC, C vs A and B": scores["C vs A and B"]})
    return table.reindex([m for m in LABELS if m in table.index]).rename(index=LABELS)


def summarize(cfg, results):
    folders = {p.parent.name: p.parent for p in sorted((results / "runs").glob("*/scores.csv.gz"))}
    runs = {n: (n.startswith("tokenizer"), int(n.split("seed")[1]), Scored(f)) for n, f in folders.items()}
    print(f"summarizing {len(runs)} checkpoints: {', '.join(runs)}", flush=True)
    metrics, summary, differences = detection(cfg, runs)
    metrics.to_csv(results / "metrics.csv", index=False, float_format="%.5g")
    summary.to_csv(results / "summary.csv", index=False, float_format="%.5g")
    differences.to_csv(results / "differences.csv", index=False, float_format="%.5g")
    latency(cfg, runs, folders).to_csv(results / "latency.csv", index=False, float_format="%.5g")
    table, gaps = information(cfg, runs, folders)
    table.to_csv(results / "information.csv", index=False, float_format="%.5g")
    gaps.to_csv(results / "information_differences.csv", index=False, float_format="%.5g")
    for part in ("probes", "positions", "cost", "validation", "selection"):
        pd.concat([pd.read_csv(f / f"{part}.csv").assign(run=n) for n, f in folders.items()
                   if (f / f"{part}.csv").exists()]).to_csv(results / f"{part}.csv", index=False, float_format="%.5g")

    counts = metrics.groupby("comparison")[["n_novel", "n_familiar", "n_calibration"]].first()
    n_cal = int(counts.n_calibration.max())
    (results / "counts.json").write_text(json.dumps({
        "comparisons": json.loads(counts.to_json(orient="index")),
        "smallest_p_value": 1 / (n_cal + 1), "smallest_combined_p_value": 2 / (n_cal + 1),
        "too_few_episodes": sorted(counts.index[counts.n_novel < FEW])}, indent=1))
    for trained in (True, False):
        if (summary.trained == trained).any():
            print(f"\nShare of test episodes flagged, {'trained' if trained else 'untrained'} tokenizers "
                  f"(mean of {int(summary[summary.trained == trained].seeds.max())} seeds)")
            print(headline(cfg, summary, trained).round(2).to_string())
    print(f"\nAll tables are in {results}; next: python plot_novelty_results.py", flush=True)
