"""Tables over all evaluated tokenizers, from the per-episode scores. Intervals resample whole scenes, twins included."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from geodesics.detectors import label
from novelty.metrics import auprc, interval, scene_draws, wins

KEY = ["states", "setting", "method"]
ERRORS = ("relation_change", "future_state", "relations", "contacts")       # losses of the frozen prediction heads
DRAWS = 500


def load_runs(out, name):
    """One csv of every finished run below out, with a column for the run."""
    folders = sorted(p.parent for p in Path(out).glob("*/run.json"))
    return pd.concat([pd.read_csv(f / name).assign(run=f.name) for f in folders if (f / name).exists()], ignore_index=True)


def step_scores(out, run):
    """{(states, setting): (step of every row, {method: score of every row}, one line per episode with start and stop)}"""
    index, stored = pd.read_csv(Path(out) / run / "steps_index.csv.gz"), {}
    with np.load(Path(out) / run / "steps.npz") as z:
        for name in z.files:
            states, setting, method = name.split("|")
            stored.setdefault((states, setting), {})[method] = z[name]
    return {k: (v.pop("step"), v, index[(index.states == k[0]) & (index.setting == k[1])]) for k, v in stored.items()}


def add_window(episodes, out, window):
    """A column with the highest score of the first `window` steps, where long episodes get no extra chances."""
    rows = []
    for run in episodes.run.unique():
        for (states, setting), (step, scores, at) in step_scores(out, run).items():
            start, stop = at.start.to_numpy(), at.stop.to_numpy()
            assert start[0] == 0 and (start[1:] == stop[:-1]).all() and stop[-1] == len(step)
            for method, score in scores.items():
                peak = np.maximum.reduceat(np.where(step < window, score, -np.inf), start)
                rows.append(at[["condition", "split", "episode"]].assign(run=run, states=states, setting=setting, method=method, window=peak))
    return episodes.merge(pd.concat(rows), on=["run", "condition", "split", "episode", *KEY], how="left", validate="one_to_one")


def groups(cfg, base, conditions):
    """{comparison: (novel conditions, conditions they are compared with)}"""
    kind = lambda letter: [c for c in conditions if c not in cfg["hard"] and base["conditions"][c]["category"] == letter]
    hard = [c for c in cfg["hard"] if c in conditions]
    b, c = kind("B"), kind("C")
    out = {"B": (b, ["familiar"]), "C": (c, ["familiar"]), "hard": (hard, ["familiar"]), "C vs familiar and B": (c, ["familiar", *b])}
    out.update({x: ([x], ["familiar"]) for x in conditions if x != "familiar"})
    return {k: v for k, v in out.items() if v[0]}


class Scores:
    """Per-episode scores of one (states, setting, method), as (runs, episodes) arrays in a fixed episode order."""

    def __init__(self, g):
        g = g[g.split == "test"].sort_values(["run", "condition", "episode"])
        self.runs = g.run.nunique()
        one = g[g.run == g.run.iloc[0]]
        self.condition, self.scene = one.condition.to_numpy(), one.scene.to_numpy()
        self.value = {k: g[k].to_numpy().reshape(self.runs, -1) for k in ("initial", "max", "window", "mean", "p", "alarm")}

    def rows(self, conditions):
        return np.flatnonzero(np.isin(self.condition, conditions))

    def wins(self, statistic, novel, familiar):
        v = self.value[statistic]
        return np.mean([wins(r[novel], r[familiar]) for r in v], axis=0)


def compare(cfg, base, episodes):
    """comparison.csv and differences.csv"""
    scores = {k: Scores(g) for k, g in episodes.groupby(KEY, sort=False)}
    table, difference = [], []
    everything = groups(cfg, base, list(dict.fromkeys(episodes[episodes.split == "test"].condition)))
    draws = {}
    for (states, setting, method), s in scores.items():
        false = s.value["alarm"][:, s.rows(["familiar"])].mean()
        for name, (novel, familiar) in everything.items():
            n, f = s.rows(novel), s.rows(familiar)
            if name not in draws:
                draws[name] = scene_draws(s.scene[n], s.scene[f], DRAWS)
            matrix = s.wins("max", n, f)
            low, high = interval(matrix, *draws[name])
            table.append({"states": states, "setting": setting, "method": method, "comparison": name, "runs": s.runs,
                          "episodes": len(n), "familiar_episodes": len(f), "auroc": matrix.mean(), "auroc_low": low, "auroc_high": high,
                          "auroc_first_step": s.wins("initial", n, f).mean(), "auroc_window": s.wins("window", n, f).mean(),
                          "auprc": np.mean([auprc(r[n], r[f]) for r in s.value["max"]]), "chance_auprc": len(n) / (len(n) + len(f)),
                          "alarm_rate": s.value["alarm"][:, n].mean(), "false_alarm_rate": false})
            if method.startswith("geodesic"):
                lam = method.partition("@")[2]
                for other in ("nn", "knn", "pca", "fit", f"frozen@{lam}"):
                    row = {"states": states, "setting": setting, "method": method, "minus": other, "comparison": name}
                    for statistic, prefix in (("max", ""), ("window", "window_")):
                        gap = s.wins(statistic, n, f) - scores[states, setting, other].wins(statistic, n, f)
                        low, high = interval(gap, *draws[name])
                        row.update({f"{prefix}auroc_difference": gap.mean(), f"{prefix}low": low, f"{prefix}high": high})
                    difference.append(row)
    return pd.DataFrame(table), pd.DataFrame(difference)


def same_length_peaks(out, pairs):
    """Peak scores of each varied episode and of its twin over the steps that both of them have.

    Varied episodes are often longer, and a longer episode has more steps to reach a high score in.
    pairs: one row per (run, condition, episode, twin condition, episode_twin, shared). Returns {(states, setting,
    method): (varied peaks, twin peaks)} in the order of pairs.
    """
    found = {}
    for run, rows in pairs.groupby("run", sort=False):
        for (states, setting), (step, scores, at) in step_scores(out, run).items():
            at = at[at.split == "test"]
            where = {(c, e): (a, b) for c, e, a, b in zip(at.condition, at.episode, at.start, at.stop)}
            for method, score in scores.items():
                def peak(condition, episode, shared):
                    a, b = where[condition, episode]
                    return score[a:b][step[a:b] < shared].max(initial=-np.inf)
                both = [(peak(c, e, n), peak(t, f, n)) for c, e, t, f, n in
                        zip(rows.condition, rows.episode, rows.twin, rows.episode_twin, rows.shared)]
                found.setdefault((states, setting, method), []).append(np.array(both))
    return {k: np.concatenate(v) for k, v in found.items()}


def paired(cfg, base, episodes, out):
    """Episodes that start exactly like their twin and differ only from some step on: does the score rise?"""
    event = {c: ("wrong_object_twin" if c == "wrong_object" else "familiar") for c, v in base["conditions"].items() if v.get("event")}
    event.update({c: v["twin"] for c, v in cfg["hard"].items()})
    test, rows = episodes[episodes.split == "test"], []
    one = test[(test.states == "-") & (test.method == "rule")]
    matched = []
    for condition, twin in event.items():
        both = one[one.condition == condition].merge(one[one.condition == twin], on=["run", "scene"], suffixes=("", "_twin"))
        matched.append(both.assign(twin=twin, shared=np.minimum(both.length, both.length_twin)))
    matched = pd.concat(matched, ignore_index=True).sort_values("run", kind="stable").reset_index(drop=True)
    if not len(matched):
        return pd.DataFrame()
    peaks = same_length_peaks(out, matched)
    higher = lambda a, b: (a > b) + 0.5 * (a == b)

    def share(values, scene):
        per_scene = pd.Series(values).groupby(np.asarray(scene)).mean().to_numpy()
        draws = np.random.default_rng(0).integers(0, len(per_scene), (DRAWS, len(per_scene)))
        return per_scene.mean(), *np.percentile(per_scene[draws].mean(1), [2.5, 97.5])

    for key, g in test.groupby(KEY, sort=False):
        whole = g.set_index(["run", "condition", "episode"])[["initial", "max", "max_step"]]
        for condition, pairs in matched.groupby("condition", sort=False):
            a = whole.loc[pd.MultiIndex.from_frame(pairs[["run", "condition", "episode"]])].reset_index(drop=True)
            b = whole.loc[pd.MultiIndex.from_arrays([pairs.run, pairs.twin, pairs.episode_twin])].reset_index(drop=True)
            cut = peaks[key][pairs.index]
            up, low, high = share(higher(a["max"], b["max"]), pairs.scene)
            rows.append({**dict(zip(KEY, key)), "condition": condition, "twin": event[condition], "pairs": pairs.scene.nunique(),
                         "same_first_score": float(np.isclose(a.initial, b.initial, rtol=1e-4).mean()),
                         "higher_than_twin": up, "low": low, "high": high,
                         **dict(zip(("higher_same_length", "low_same_length", "high_same_length"), share(higher(cut[:, 0], cut[:, 1]), pairs.scene))),
                         "median_onset": pairs.onset.median(), "median_length": pairs.length.median(),
                         "median_length_twin": pairs.length_twin.median(),
                         "peak_after_onset": float((a.max_step.to_numpy() >= pairs.onset.to_numpy()).mean())})
    return pd.DataFrame(rows)


def _weighted_correlation(x, y, w):
    """Correlation of x and y under every weight vector, w (draws, n)."""
    total = w.sum(1)
    mean = lambda v: w @ v / total
    cov = lambda a, b: mean(a * b) - mean(a) * mean(b)
    return cov(x, y) / np.sqrt(np.maximum(cov(x, x) * cov(y, y), 1e-300))


def beyond_nearest_neighbour(episodes, errors):
    """Rank correlation of the mean score with the prediction heads' error, before and after removing 1-NN distance.

    "all" pools every test episode. "within condition" first removes each condition's mean rank, so a score cannot
    succeed just by telling the conditions apart.
    """
    test = episodes[episodes.split == "test"].merge(errors, on=["run", "condition", "split", "episode"])
    rank = lambda v: v.rank().to_numpy(dtype=float)
    rows = []
    for (states, setting), block in test.groupby(["states", "setting"], sort=False):
        if states == "-":
            continue
        block = block.sort_values(["run", "condition", "episode"])
        for method, g in block.groupby("method", sort=False):
            if method == "nn":
                continue
            for error in ERRORS:
                for scope in ("all", "within condition"):
                    plain, partial = [], []
                    for run, r in g.groupby("run"):
                        near = block[(block.run == run) & (block.method == "nn")]
                        assert (near.episode.to_numpy() == r.episode.to_numpy()).all()
                        x, y, c = rank(r["mean"]), rank(r[error]), rank(near["mean"])
                        if scope != "all":
                            x, y, c = (v - pd.Series(v).groupby(r.condition.to_numpy()).transform("mean").to_numpy() for v in (x, y, c))
                        scenes = pd.factorize(r.scene)[0]
                        rng = np.random.default_rng(0)
                        w = rng.multinomial(scenes.max() + 1, np.full(scenes.max() + 1, 1 / (scenes.max() + 1)), size=DRAWS)[:, scenes]
                        w = np.vstack([np.ones(len(x)), w]).astype(float)           # the first row is the estimate itself
                        xy, xc, yc = (_weighted_correlation(a, b, w) for a, b in ((x, y), (x, c), (y, c)))
                        plain.append(xy)
                        partial.append((xy - xc * yc) / np.sqrt(np.maximum((1 - xc ** 2) * (1 - yc ** 2), 1e-12)))
                    plain, partial = np.mean(plain, axis=0), np.mean(partial, axis=0)
                    low, high = np.percentile(partial[1:], [2.5, 97.5])
                    rows.append({"states": states, "setting": setting, "method": method, "error": error, "scope": scope,
                                 "spearman": plain[0], "partial_given_nn": partial[0], "low": low, "high": high})
    return pd.DataFrame(rows)


def headline(comparison, states="full_rate", setting="declared"):
    """The comparison table: one row per method."""
    c = comparison[((comparison.states == states) & (comparison.setting == setting)) | (comparison.states == "-")]
    order = list(dict.fromkeys(c.method))
    order = [m for m in order if m not in ("rule", "elapsed")] + ["rule", "elapsed"]
    columns = {"False alarms": c.groupby("method").false_alarm_rate.first()}
    names = {"scene_swapped": "swapped", "very_ood": "yellow/purple", "B": "B", "C": "C", "hard": "hard", "familiar_shifted": "shifted"}
    for statistic, title in (("alarm_rate", "alarms"), ("auroc", "AUROC"), ("auprc", "AUPRC")):
        wide = c.pivot_table(index="method", columns="comparison", values=statistic)
        for key, name in names.items():
            if key in wide:
                columns[f"{title} {name}"] = wide[key]
    for statistic, title in (("auroc", "AUROC C vs familiar and B"), ("auroc_window", "the same, equal time")):
        wide = c.pivot_table(index="method", columns="comparison", values=statistic)
        if "C vs familiar and B" in wide:
            columns[title] = wide["C vs familiar and B"]
    return pd.DataFrame(columns).loc[order].rename(index=label)


def summarize(cfg, base, out):
    """Writes every summary table next to the run folders."""
    out = Path(out)
    episodes = load_runs(out, "episodes.csv")
    if episodes.groupby("run").size().nunique() > 1:
        raise SystemExit("the runs scored different episodes; rerun them with the same budget and settings")
    window = int(episodes[episodes.split == "cal"].length.median())        # set by familiar calibration episodes only
    comparison, difference = compare(cfg, base, add_window(episodes, out, window))
    comparison.to_csv(out / "comparison.csv", index=False, float_format="%.4f")
    difference.to_csv(out / "differences.csv", index=False, float_format="%.4f")
    paired(cfg, base, episodes, out).to_csv(out / "pairs.csv", index=False, float_format="%.4f")
    beyond_nearest_neighbour(episodes, load_runs(out, "errors.csv")).to_csv(out / "beyond_nn.csv", index=False, float_format="%.4f")
    solver = load_runs(out, "solver.csv")
    weighted = lambda g, k: float(np.average(g[k], weights=g.queries))
    rows = [{**dict(zip(["states", "setting", "reference", "lam"], key)), "queries": int(g.queries.sum()),
             **{k: weighted(g, k) for k in ("failed_share", "fit_failed_share", "ambiguous_share", "iterations_median", "tangency_median",
                                            "length_over_euclidean_median", "straight_over_length_median", "downstream_share_median",
                                            "beyond_training_codes_share")},
             "iterations_max": int(g.iterations_max.max()), "tangency_max": g.tangency_max.max(),
             "straight_over_length_max": g.straight_over_length_max.max()}
            for key, g in solver.groupby(["states", "setting", "reference", "lam"], sort=False)]
    pd.DataFrame(rows).to_csv(out / "solver_summary.csv", index=False, float_format="%.6g")
    errors = load_runs(out, "errors.csv").query("split == 'test'")
    errors.groupby("condition", sort=False)[list(ERRORS)].mean().to_csv(out / "downstream_error.csv", float_format="%.4f")
    runtime = load_runs(out, "runtime.csv")
    speed = runtime[runtime.knots.isna() | (runtime.knots == cfg["solver"]["knots"])].groupby(["states", "method"]).ms_per_query.mean()

    runs, tables = sorted(p.parent.name for p in out.glob("*/run.json")), []
    print(f"\n{len(runs)} tokenizer(s), real episodes, budget {out.name}; tables in {out}")
    count = episodes[episodes.split == "cal"].groupby(["run", *KEY]).size().min()
    if episodes.alarm.isna().all():
        print(f"No alarm rates: {count} calibration episodes, at least {cfg['calibration']['minimum']} are needed. AUROC and AUPRC use raw scores.")
    print(f"Equal time: only the first {window} steps of every episode count, the median length of a calibration episode.\n")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        for states in dict.fromkeys(comparison.states[comparison.states != "-"]):
            for setting in dict.fromkeys(comparison.setting[comparison.states == states]):
                t = headline(comparison, states, setting)
                t["ms per query"] = speed.loc[states].rename(index=label)
                tables.append(t.rename_axis("method").reset_index().assign(states=states, setting=setting))
                print(f"{states}, {setting} settings")
                print(t.round(2).to_string(), "\n")
    pd.concat(tables).to_csv(out / "comparison_table.csv", index=False, float_format="%.3f")
