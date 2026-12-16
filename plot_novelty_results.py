"""
Plots of the memory-novelty experiment, from the files evaluate_memory_novelty.py saved

    python plot_novelty_results.py                       # all plots -> results/memory_novelty/plots
    python plot_novelty_results.py --only roc layers     # some of them
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from novelty.calibration import combine, p_values
from novelty.detectors import LABELS
from novelty.extraction import SPACES
from novelty.summary import PROPOSED, SELECTED, Scored

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
INK, MUTED, GRID, AXIS, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
# A method keeps its colour in every plot
COLORS = {PROPOSED: BLUE, "nn": ORANGE, "knn": AQUA, "cosine": YELLOW, "pca": MAGENTA, "mahalanobis": GREEN, "symbolic": VIOLET}
SPACE_LABELS = dict(zip(SPACES, ("Raw input", "Graph", "Fusion", "Layer 1", "Layer 2", "Layer 3", "Layer 4", "Full memory", "Every 8th step")))
GROUPS = {"B": "New values of familiar factors (B)", "C": "Candidate missing factors (C)",
          "scene_swapped": "novel_scene_swapped", "very_ood": "Yellow cylinder, purple goal"}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 10,
                     "axes.titlelocation": "left", "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False,
                     "legend.labelcolor": MUTED, "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight"})


class Results:
    def __init__(self, cfg):
        self.cfg, self.dir = cfg, Path(cfg["paths"]["results"])
        self.summary = pd.read_csv(self.dir / "summary.csv")
        self.folders = {p.parent.name: p.parent for p in sorted((self.dir / "runs").glob("*/scores.csv.gz"))}
        self.trained = {n: Scored(f) for n, f in self.folders.items() if n.startswith("tokenizer")}
        self.label = {c: v["label"] for c, v in cfg["conditions"].items()}

    def names(self, *categories):
        return [c for c, v in self.cfg["conditions"].items() if v["category"] in categories]

    def members(self, group):
        return self.names(group) if group in ("B", "C") else [group]


def finish(fig, results, name, title, note=None):
    fig.suptitle(title, x=0.01, y=1.0, ha="left", va="bottom", fontsize=12, fontweight="semibold")
    if note:
        fig.text(0.01, -0.01, note, ha="left", va="top", fontsize=8, color=MUTED, wrap=True)
    out = results.dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print(out / f"{name}.png")


def log_axis(ax, which):
    """Log scale with plain numbers, and more of them when the data span little more than one decade."""
    ax.set(**{f"{which}scale": "log"})
    axis, (low, high) = getattr(ax, f"{which}axis"), getattr(ax, f"get_{which}lim")()
    axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5) if high / low < 30 else (1,)))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def shared_legend(fig, handles, labels, columns=4):
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=columns, fontsize=8.5, handlelength=1.6, columnspacing=1.4)


def combined_evidence(found, names, cal="familiar"):
    g, c = pd.concat([found[n, "test"] for n in names]), found[cal, "cal"]
    return -combine(p_values(c["initial"], g["initial"]), p_values(c["max"], g["max"]))


def roc(r):
    """1. ROC curves of the combined initial + maximum detector, averaged over seeds."""
    grid = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, (group, title) in zip(axes, GROUPS.items()):
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls=(0, (5, 3)))
        for method, color in reversed(COLORS.items()):
            curves = []
            for scored in r.trained.values():
                found = scored.get("novel", SELECTED, method)
                novel, familiar = combined_evidence(found, r.members(group)), combined_evidence(found, ["familiar"])
                cuts = np.unique(np.r_[novel, familiar])[::-1]
                fpr = np.r_[0, [np.mean(familiar >= c) for c in cuts], 1]
                tpr = np.r_[0, [np.mean(novel >= c) for c in cuts], 1]
                curves.append(np.interp(grid, fpr, tpr))
            ax.plot(grid, np.mean(curves, 0), color=color, lw=2.6 if method == PROPOSED else 1.8, label=LABELS[method])
        ax.set(title=title, xlabel="Familiar episodes flagged", xlim=(-0.02, 1), ylim=(0, 1.02))
    axes[0].set_ylabel("Novel episodes flagged")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    shared_legend(fig, handles[::-1], labels[::-1])
    finish(fig, r, "roc", "ROC curves of the combined initial and maximum score",
           "Mean over seeds. Each method uses the representation and settings it picked on validation scenes. Dashed line: chance.")


def distributions(r):
    """2. Episode scores of familiar and novel episodes, in units of each detector's alarm threshold."""
    from novelty.calibration import threshold
    rows = [c for c in self_order(r) if c not in r.names("demos") and c != "familiar_demos"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.3 * len(rows) + 1.4), sharey=True)
    familiar = set(r.names("A", "control"))
    for ax, method in zip(axes, ("knn", PROPOSED)):
        for y, c in enumerate(rows[::-1]):
            values = []
            for scored in r.trained.values():
                found = scored.get("novel", SELECTED, method)
                values.append(found[c, "test"]["max"] / threshold(found["familiar", "cal"]["max"], r.cfg["calibration"]["alpha"]))
            low, q1, mid, q3, high = np.percentile(np.concatenate(values), [5, 25, 50, 75, 95])
            color = GRAY if c in familiar else BLUE
            ax.plot([low, high], [y, y], color=color, lw=1.2)
            ax.plot([q1, q3], [y, y], color=color, lw=7, solid_capstyle="butt")
            ax.plot(mid, y, "o", ms=7, color=color, mec="white", mew=1.6)
        ax.axvline(1, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        ax.set(title=LABELS[method], xlabel="Highest score in the episode / alarm threshold")
        log_axis(ax, "x")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [r.label[c] for c in rows[::-1]])
    keys = [plt.Line2D([], [], color=c, lw=7) for c in (GRAY, BLUE)]
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    shared_legend(fig, keys, ["Familiar", "Novel"])
    finish(fig, r, "score_distributions", "Scores of familiar and novel episodes",
           "Dot: median. Thick bar: middle half. Thin line: 5th to 95th percentile. All seeds. Dashed line: alarm threshold (5% false alarms).")


def self_order(r):
    return [c for k in ("A", "control", "B", "swapped", "very_ood", "C", "demos") for c in r.names(k)]


def timeline(r):
    """3. Score at every step of full_memory, with event conditions aligned at the event."""
    from novelty.calibration import threshold
    panels = ["familiar", "scene_swapped", "very_ood", "object_position", "wrong_object", "grasp_failure", "object_slip", "put_back_first"]
    half = r.cfg["calibration"]["alpha"] / 2
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharey=True)
    for ax, c in zip(axes.flat, panels):
        event = r.cfg["conditions"][c].get("event", False)
        axis = np.arange(-40, 81) if event else np.arange(0, 121)
        for method in ("knn", PROPOSED):
            curves = []
            for name, scored in r.trained.items():
                index, traces = pd.read_csv(r.folders[name] / "trace_index.csv"), np.load(r.folders[name] / "traces.npz")
                starts = np.r_[0, np.cumsum(index["length"])]
                line = traces[f"full_memory|{method}"]
                cut = threshold(scored.get("novel", "full_memory", method)["familiar", "cal"]["max"], half)
                for i in index.index[(index.condition == c) & (index.split == "test")]:
                    zero = int(index.onset[i]) if event and not np.isnan(index.onset[i]) else 0
                    at = axis + zero
                    ok = (at >= 0) & (at < index.length[i])
                    row = np.full(len(axis), np.nan)
                    row[ok] = line[starts[i]:starts[i + 1]][at[ok]] / cut
                    curves.append(row)
            curves = np.array(curves)
            enough = np.sum(~np.isnan(curves), 0) >= 0.5 * len(curves)
            low, mid, high = np.nanpercentile(curves[:, enough], [10, 50, 90], axis=0)
            ax.fill_between(axis[enough], low, high, color=COLORS[method], alpha=0.12, lw=0)
            ax.plot(axis[enough], mid, color=COLORS[method], label=LABELS[method])
        ax.axhline(1, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        if event:
            ax.axvline(0, color=AXIS, lw=1.2)
        ax.set(title=r.label[c], xlabel="Steps from the event" if event else "Step")
        log_axis(ax, "y")
    for ax in axes[:, 0]:
        ax.set_ylabel("Score / alarm threshold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    shared_legend(fig, handles[::-1], labels[::-1])
    finish(fig, r, "timeline", "Novelty score during the episode (full memory, every step)",
           "Line: median episode. Band: 10th to 90th percentile. All seeds. Dashed line: alarm threshold on the episode's highest score. "
           "Vertical line: the event.")


def layers(r):
    """4. AUROC at every representation, trained and untrained."""
    groups = {"B": GROUPS["B"], "C": GROUPS["C"], "scene_swapped": GROUPS["scene_swapped"], "very_ood": GROUPS["very_ood"],
              "C vs A and B": "C against familiar and B together"}
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.7), sharey=True)
    s = r.summary[r.summary.statistic == "combined"]
    for ax, (group, title) in zip(axes, groups.items()):
        for trained in (True, False):
            for method in (PROPOSED, "knn"):
                part = s[(s.comparison == group) & (s.method == method) & (s.trained == trained)].set_index("space").reindex(SPACES)
                if part.auroc.isna().all():
                    continue
                label = LABELS[method] + ("" if trained else ", untrained network")
                x = np.arange(len(SPACES))
                ax.plot(x, part.auroc, color=COLORS[method], lw=2 if trained else 1.3, ls="-" if trained else (0, (2, 2)),
                        marker="o" if trained else None, ms=5.5, mec="white", mew=1, label=label)
                if trained:
                    ax.fill_between(x, part.auroc_low, part.auroc_high, color=COLORS[method], alpha=0.12, lw=0)
        ax.axhline(0.5, color=MUTED, lw=1.2, ls=(0, (6, 4)))
        ax.set(title=title)
        ax.set_xticks(range(len(SPACES)), SPACE_LABELS.values(), rotation=55, ha="right")
    axes[0].set_ylabel("AUROC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    shared_legend(fig, handles, labels)
    finish(fig, r, "layers", "Detection at each representation",
           "Combined initial and maximum score, mean over seeds. Band: 95% interval over scenes. Dashed line: chance.")


def displacement(r):
    """5. Tangential against normal displacement at each episode's most novel step."""
    name = sorted(r.trained)[0]
    scored, index = r.trained[name], pd.read_csv(r.folders[name] / "trace_index.csv")
    space, normals = scored.best["novel", PROPOSED], np.load(r.folders[name] / "normals.npz")
    normal = np.linalg.norm(normals[f"{space}|normal"][:, 1], axis=1)
    tangential = normals[f"{space}|tangential_norm"][:, 1]
    test = (index.split == "test").to_numpy()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), sharex=True, sharey=True)
    for ax, (group, title) in zip(axes, GROUPS.items()):
        for names, color, size in ((["familiar"], GRAY, 14), (r.members(group), BLUE, 18)):
            at = test & index.condition.isin(names).to_numpy()
            ax.scatter(tangential[at], normal[at], s=size, color=color, alpha=0.75, lw=0.4, edgecolor="white")
        ax.set(title=title, xlabel="Tangential displacement")
    for ax in axes:
        log_axis(ax, "x")
        log_axis(ax, "y")
    axes[0].set_ylabel("Normal displacement")
    keys = [plt.Line2D([], [], color=c, marker="o", ls="", ms=6) for c in (GRAY, BLUE)]
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    shared_legend(fig, keys, ["Familiar", "Novel"])
    finish(fig, r, "tangential_vs_normal", "Displacement along and across the local tangent space",
           f"One dot per test episode, at its most novel step. {name}, {SPACE_LABELS[space].lower()}.")


def sensitivity(r):
    """6. Validation AUROC for every neighbourhood size and tangent rank."""
    table = pd.read_csv(r.dir / "validation.csv")
    table = table[table.run.str.startswith("tokenizer") & (table.space == "full_memory")]
    settings = [*r.cfg["detectors"]["ranks"], *r.cfg["detectors"]["explained_variance"]]
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    grids = {}
    for objective in ("novel", "missing"):
        mean = table.groupby(["method", "k", table.setting.fillna(0)])[objective].mean()
        grids[objective] = np.array([[mean.get(("knn", k, 0), np.nan), mean.get(("centroid", k, 0), np.nan)]
                                     + [mean.get((PROPOSED, k, s), np.nan) for s in settings] for k in r.cfg["detectors"]["k"]])
    low = min(np.nanmin(g) for g in grids.values())
    high = max(np.nanmax(g) for g in grids.values())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.1), sharey=True)
    for ax, (objective, title) in zip(axes, (("novel", "Any novelty against familiar"), ("missing", "Category C against familiar and B"))):
        g = grids[objective]
        ax.imshow(g, cmap=blues, vmin=low, vmax=high, aspect="auto")
        for (i, j), v in np.ndenumerate(g):
            dark = (v - low) / (high - low + 1e-9) > 0.45
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="white" if dark else INK)
        ax.set_xticks(range(g.shape[1]), ["Mean\nk-NN", "0\n(centre)", *(str(s) if isinstance(s, int) else f"{100 * s:.0f}%" for s in settings)])
        ax.set_yticks(range(len(g)), r.cfg["detectors"]["k"])
        ax.set(title=title, xlabel="Tangent rank, or variance it explains")
        ax.grid(False)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_xticks(np.arange(g.shape[1] + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(g) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
    axes[0].set_ylabel("Neighbours k")
    fig.tight_layout()
    finish(fig, r, "sensitivity", "AUROC on validation scenes by neighbourhood size and tangent rank",
           "Full memory, mean over seeds. Rank 0 is the distance to the neighbours' centre. –: invalid, the rank is not below k or exceeds the numerical rank.")


def resolution(r):
    """7. Full memory against the downsampled memory."""
    s = r.summary[(r.summary.statistic == "combined") & r.summary.trained]
    rows = [c for c in self_order(r) if c not in r.names("A", "control", "demos")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.3 * len(rows) + 1.5), sharey=True, sharex=True)
    for ax, method in zip(axes, ("knn", PROPOSED)):
        part = s[s.method == method].set_index(["space", "comparison"]).auroc
        for y, c in enumerate(rows[::-1]):
            full, down = part["full_memory", c], part["memory", c]
            ax.plot([full, down], [y, y], color=AXIS, lw=2)
            ax.plot(down, y, "o", ms=8, color=ORANGE, mec="white", mew=1.5)
            ax.plot(full, y, "o", ms=8, color=BLUE, mec="white", mew=1.5)
        ax.axvline(0.5, color=MUTED, lw=1.2, ls=(0, (6, 4)))
        ax.set(title=LABELS[method], xlabel="AUROC against familiar episodes")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [r.label[c] for c in rows[::-1]])
    keys = [plt.Line2D([], [], color=c, marker="o", ls="", ms=8) for c in (BLUE, ORANGE)]
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    shared_legend(fig, keys, ["Full memory, every step", "Downsampled memory, every 8th step"])
    finish(fig, r, "full_vs_downsampled", "What downsampling the memory costs", "Combined initial and maximum score, mean over seeds. Dashed line: chance.")


def probes(r):
    """8. Probe accuracy at every representation."""
    table = pd.read_csv(r.dir / "probes.csv")
    table["trained"] = table.run.str.startswith("tokenizer")
    factors = [c for c in self_order(r) if c in set(table.factor)]
    columns = 5
    count = -(-len(factors) // columns)
    fig, axes = plt.subplots(count, columns, figsize=(14, 2.5 * count + 0.9), sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat[len(factors):]:
        ax.axis("off")
    x = np.arange(len(SPACES))
    for n, (ax, factor) in enumerate(zip(axes.flat, factors)):
        for probe, color, label in (("linear", BLUE, "Linear probe"), ("mlp", ORANGE, "MLP probe")):
            for trained in (True, False):
                part = table[(table.factor == factor) & (table.probe == probe) & (table.trained == trained)]
                part = part.groupby("space")[["accuracy", "accuracy_low", "accuracy_high"]].mean().reindex(SPACES)
                if trained:
                    ax.fill_between(x, part.accuracy_low, part.accuracy_high, color=color, alpha=0.12, lw=0)
                    ax.plot(x, part.accuracy, color=color, marker="o", ms=5, mec="white", mew=1, label=label)
                elif not part.accuracy.isna().all():
                    ax.plot(x, part.accuracy, color=color, lw=1.2, ls=(0, (2, 2)), label=label + ", untrained network")
        ax.axhline(0.5, color=MUTED, lw=1.2, ls=(0, (6, 4)))
        ax.set(title=r.label[factor], ylim=(0.35, 1.03))
        ax.title.set_fontsize(9)
        if n + columns >= len(factors):
            ax.set_xticks(x, SPACE_LABELS.values(), rotation=55, ha="right")
            ax.tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (2.5 * count + 0.9)))
    shared_legend(fig, handles, labels)
    finish(fig, r, "probes", "Can a probe read the factor from each representation?",
           "Accuracy on held-out scenes; the familiar twin at the same step is the other class, so chance is 0.5 (dashed). Band: 95% interval over scenes.")


PLOTS = {"roc": roc, "score_distributions": distributions, "timeline": timeline, "layers": layers, "tangential_vs_normal": displacement,
         "sensitivity": sensitivity, "full_vs_downsampled": resolution, "probes": probes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/memory_novelty.yaml")
    ap.add_argument("--only", nargs="*", choices=list(PLOTS))
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    results = Results(cfg)
    for name in args.only or PLOTS:
        PLOTS[name](results)


if __name__ == "__main__":
    main()
