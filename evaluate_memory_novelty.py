"""
Novelty detection on the frozen MemoryTokenizer: select, calibrate, score, probe, summarize

    python evaluate_memory_novelty.py                             # every checkpoint, then the summary
    python evaluate_memory_novelty.py --runs tokenizer_seed0      # one checkpoint, without the summary
    python evaluate_memory_novelty.py --summarize                 # only the summary, from the saved scores

For each checkpoint (five trained tokenizers and five untrained controls):
    1. build one reference bank per representation from the familiar training episodes
    2. choose k, rank, ... and each method's representation on validation scenes only
    3. score calibration and test scenes with those choices
    4. train diagnostic probes on support scenes and test them on the test scenes

novel_scene_swapped and the yellow cylinder with the purple goal take no part in step 2, so nothing about the
detectors has been adapted to them.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from novelty.baselines import SymbolicNovelty
from novelty.calibration import STATISTICS, combine, episode_scores, leave_one_out_p_values, p_values
from novelty.detectors import Config, SpaceDetectors, candidates
from novelty.episodes import GOAL, NODE_POS, TARGET, load_set
from novelty.extraction import SPACES, Extractor
from novelty.metrics import auroc
from novelty.reference_bank import ReferenceBank
from novelty.representation_probes import features, paired_steps, position_errors, positions, probe_factor, sample_steps
from train_memory_tokenizer import familiar_sets, load_tokenizer, step_losses

TOKENIZER_SPACES = SPACES[1:]       # "input" is only a reference point and is never picked as a method's layer
SHIFT = 200                         # positions by which the time-shift control moves familiar episodes
# What the settings are chosen for: telling any novelty from familiar, or category C from everything else
OBJECTIVES = ("novel", "missing")
NO_SPACE = {"symbolic": Config("symbolic", None, None), "elapsed": Config("elapsed", None, None)}


# Data
def episode_set(cfg, name, split):
    episodes = load_set(Path(cfg["paths"]["data"]) / f"{name}/{split}.npz")
    if name == "familiar_demos" and split != "train":           # red and blue demos share layouts: one per scene
        episodes = episodes.subset(sorted(np.unique(episodes.scene_ids, return_index=True)[1]))
    return episodes


def reference_for(cfg, condition):
    """The familiar set a condition is calibrated on and compared with: the one recorded with the same expert."""
    demos = condition == "familiar_demos" or cfg["conditions"][condition]["category"] == "demos"
    return "familiar_demos" if demos else "familiar"


def in_category(cfg, letters):
    return [c for c, v in cfg["conditions"].items() if v["category"] in letters]


def starts_of(vectors, rows=None):
    episode = vectors.episode if rows is None else vectors.episode[rows]
    return np.concatenate([[0], np.cumsum(np.bincount(episode, minlength=vectors.episode[-1] + 1))])


# 2. Choices made on validation scenes
def validation_rows(vectors, every):
    """Every n-th step plus the first and last one. The downsampled memory keeps all its tokens."""
    last = np.r_[vectors.episode[1:] != vectors.episode[:-1], True]
    return np.flatnonzero((vectors.step % every == every - 1) | (vectors.step == 0) | last)


def choose(cfg, extract, detectors, symbolic):
    """(selection, validation table). selection[objective][method] = {space: Config}, plus the best space."""
    configs, every = candidates(cfg["detectors"]), cfg["detectors"]["val_step"]
    tuned_b, tuned_c = in_category(cfg, "B"), in_category(cfg, "C")
    scores = {}                                                 # (space, config) -> {condition: (initial, max)}
    short = {}
    for name in ["familiar", *tuned_b, *tuned_c]:
        episodes = episode_set(cfg, name, "val")
        detectors["full_memory"].bank.check_separate(episodes.scene_ids)
        vectors = extract(episodes)
        for space in SPACES:
            rows = np.arange(len(vectors[space].x)) if space == "memory" else validation_rows(vectors[space], every)
            found, lacking = detectors[space].scores(vectors[space].x[rows], configs)
            for c in configs:
                s, _ = episode_scores(found[c], starts_of(vectors[space], rows))
                scores.setdefault((space, c), {})[name] = s["initial"], s["max"]
                short[space, c] = max(short.get((space, c), 0), lacking[c])
        for c, per_step in (("symbolic", symbolic(episodes)), ("elapsed", np.concatenate([np.arange(n) for n in episodes.lengths]))):
            s, _ = episode_scores(per_step, episodes.starts)
            scores.setdefault(("-", NO_SPACE[c]), {})[name] = s["initial"], s["max"]

    table = []
    for (space, c), by_condition in scores.items():
        initial, highest = by_condition["familiar"]
        p = {"familiar": combine(leave_one_out_p_values(initial), leave_one_out_p_values(highest))}
        p.update({n: combine(p_values(initial, by_condition[n][0]), p_values(highest, by_condition[n][1]))
                  for n in [*tuned_b, *tuned_c]})
        pool = lambda names: -np.concatenate([p[n] for n in names])
        table.append({"space": space, "method": c.method, "k": c.k, "setting": c.setting,
                      "novel": np.mean([auroc(-p[n], -p["familiar"]) for n in [*tuned_b, *tuned_c]]),
                      "missing": auroc(pool(tuned_c), pool(["familiar", *tuned_b])),
                      # a rank that many neighbourhoods do not reach is not a valid combination
                      "valid": short.get((space, c), 0) <= 0.01})
    table = pd.DataFrame(table)

    selection = []
    for objective in OBJECTIVES:
        usable = table[table.valid]
        best = usable.loc[usable.groupby(["space", "method"])[objective].idxmax()].copy()
        best["objective"], best["value"] = objective, best[objective]
        eligible = best[best.space != "input"]
        best["headline"] = best.index.isin(eligible.groupby("method")[objective].idxmax())
        selection.append(best[["objective", "space", "method", "k", "setting", "value", "headline"]])
    return pd.concat(selection, ignore_index=True), table


def config_of(row):
    k = None if pd.isna(row.k) else int(row.k)
    setting = None if row.setting is None or pd.isna(row.setting) else float(row.setting)
    if row.method.startswith("tangent") and setting is not None and setting >= 1:
        setting = int(setting)                                  # a rank; explained variances stay floats
    return Config(row.method, k, setting)


# 3. Scores of calibration and test scenes
def scored_sets(cfg):
    """(name, split) of everything scored after the choices are made."""
    out = [("familiar", "cal"), ("familiar_demos", "cal")]
    return out + [(c, "test") for c in cfg["conditions"]]


def score_run(cfg, extract, decoders, scaler, detectors, symbolic, selection, out, trained):
    spaces = [s for s in SPACES if (selection.space == s).any()]
    chosen = {s: sorted({config_of(r) for r in selection[selection.space == s].itertuples()}, key=str) for s in spaces}
    keep = {(s, config_of(r)) for r in selection[selection.objective == "novel"].itertuples()
            for s in [r.space] if r.headline or s == "full_memory"}
    normal_at = {(r.space, config_of(r)) for r in selection[(selection.method == "tangent_normal")
                                                            & (selection.objective == "novel")].itertuples()
                 if r.headline or r.space == "full_memory"}
    rows, traces, traced, normals, errors = [], {}, [], {}, []

    for name, split in scored_sets(cfg):
        source, shift = ("familiar", SHIFT) if name == "familiar_shifted" else (name, 0)
        episodes = episode_set(cfg, source, split)
        if name != "familiar_rerun":                            # new runs of training scenes, on purpose
            detectors["full_memory"].bank.check_separate(episodes.scene_ids)
        meta = pd.DataFrame({"condition": name, "split": split, "episode": np.arange(len(episodes)),
                             "scene": episodes.scene_ids, "length": episodes.lengths,
                             "onset": np.array([m["onset"] for m in episodes.meta], dtype=float),       # NaN: no event
                             "success": [m["success"] for m in episodes.meta]})

        def decode(index, batch, memory):                       # error of the tokenizer's own decoders
            pred = decoders(memory)
            losses = step_losses(pred, batch, scaler, decoders.horizons)
            found = {k: (l * w).sum(1) / w.sum(1).clamp(min=1) for k, (l, w) in losses.items()}
            for key, slot in (("target", TARGET), ("goal", GOAL)):
                gap = (pred[key] - scaler(key, batch["nodes"][:, :, slot, NODE_POS])) * scaler.stats[key][1].to(memory.device)
                found[f"{key}_cm"] = 100 * (gap.norm(dim=-1) * batch["step_mask"]).sum(1) / batch["step_mask"].sum(1)
            for b, i in enumerate(index):
                errors.append({"condition": name, "split": split, "episode": int(i), **{k: v[b].item() for k, v in found.items()}})

        vectors = extract(episodes, spaces=spaces, shift=shift, per_batch=decode)
        per_step = {}
        for space in spaces:
            found, _ = detectors[space].scores(vectors[space].x, chosen[space])
            per_step.update({(space, c): (s, starts_of(vectors[space])) for c, s in found.items()})
        per_step["-", NO_SPACE["symbolic"]] = symbolic(episodes), episodes.starts
        clock = np.concatenate([np.arange(n) for n in episodes.lengths]) + shift
        per_step["-", NO_SPACE["elapsed"]] = clock, episodes.starts

        for (space, c), (s, starts) in per_step.items():
            summary, top = episode_scores(s, starts)
            steps = vectors[space].step if space != "-" else clock - shift
            k, setting = (np.nan if v is None else float(v) for v in (c.k, c.setting))
            rows.append(meta.assign(space=space, method=c.method, k=k, setting=setting, **summary,
                                    max_step=steps[starts[:-1] + top]))
            if (space, c) in keep or space == "-":
                traces.setdefault(f"{space}|{c.method}", []).append(s.astype(np.float32))
            if (space, c) in normal_at:
                at = np.stack([starts[:-1], starts[:-1] + top], 1).reshape(-1)          # first step, then the maximum
                along, across, _ = detectors[space].decompose(vectors[space].x[at], c)
                found = normals.setdefault(space, {"normal": [], "tangential_norm": []})
                found["normal"].append(across.reshape(len(top), 2, -1).numpy())
                found["tangential_norm"].append(along.norm(dim=1).reshape(len(top), 2).numpy())
        traced.append(meta.assign(tokens=[len(range(0, n, extract.tokenizer.stride)) for n in episodes.lengths]))
        print(f"    scored {name}/{split}: {len(episodes)} episodes", flush=True)

    number = lambda x: float(f"{x:.6g}")
    table = pd.concat(rows, ignore_index=True)
    for s in STATISTICS:
        table[s] = table[s].map(number)
    table.to_csv(out / "scores.csv.gz", index=False)
    pd.DataFrame(errors).sort_values(["condition", "split", "episode"]).to_csv(out / "decoder_errors.csv", index=False, float_format="%.6g")
    if trained:
        index = pd.concat(traced, ignore_index=True)
        index.to_csv(out / "trace_index.csv", index=False)
        np.savez_compressed(out / "traces.npz", **{k: np.concatenate(v) for k, v in traces.items()})
        np.savez_compressed(out / "normals.npz", **{f"{space}|{k}": np.concatenate(v).astype(np.float32)
                                                    for space, found in normals.items() for k, v in found.items()})


# 4. Probes
def probe_run(cfg, extract, seed, out):
    p, rng = cfg["probes"], np.random.default_rng(seed)
    factors = [c for c, v in cfg["conditions"].items() if v["category"] in ("B", "C", "very_ood")]
    rows, where = [], []

    def twin_of(varied, split):                                 # the familiar episodes of the same scenes
        name = "wrong_object_twin" if varied.meta[0]["condition"] == "wrong_object" else "familiar"
        twins = episode_set(cfg, name, split)
        at = {s: i for i, s in enumerate(twins.scene_ids)}
        return twins.subset([at[s] for s in varied.scene_ids])

    for factor in factors:
        sets, steps, vectors = {}, {}, {}
        for split in ("support", "test"):
            varied = episode_set(cfg, factor, split)
            sets[split] = varied, twin_of(varied, split)
            steps[split] = paired_steps(*sets[split], p["steps_per_episode"])
            vectors[split] = [extract(s) for s in sets[split]]
        if min(len(np.unique(s[0])) for s in steps.values()) < 10:
            print(f"    probe {factor}: too few scenes in which the factor overlaps with the familiar twin, skipped")
            continue
        for space in SPACES:
            pick = lambda split: tuple(v[space] for v in vectors[split])
            for r in probe_factor(pick("support"), pick("test"), steps["support"], steps["test"], p, seed):
                rows.append({"factor": factor, "space": space, **r})
        print(f"    probed {factor}", flush=True)

    # Where are the object and the goal? Read-outs fitted on familiar scenes, and on scenes of the same condition
    every = lambda s: sample_steps(np.ones(s.lengths.sum(), bool), s.starts, p["steps_per_episode"])
    def prepare(name, split, n=None):
        s = episode_set(cfg, name, split)
        s = s.subset(range(min(n or len(s), len(s))))
        steps = every(s)
        found = extract(s)
        return {space: (features(v, *steps), positions(s, *steps)) for space, v in found.items()}, len(s)
    familiar, n_familiar = prepare("familiar", "support", p["position_scenes"])
    for name in ("familiar", "object_position", "goal_position", "scene_swapped", "very_ood"):
        test, n_test = prepare(name, "test")
        fits = {"familiar": (familiar, n_familiar)}
        if name != "familiar":
            fits["same condition"] = prepare(name, "support", p["position_scenes"])
        for fitted_on, (train, n_train) in fits.items():
            for space in SPACES:
                target, goal = position_errors(train[space], test[space])
                where.append({"condition": name, "fitted_on": fitted_on, "space": space, "target_cm": target, "goal_cm": goal,
                              "support_scenes": n_train, "test_scenes": n_test})
    pd.DataFrame(rows).to_csv(out / "probes.csv", index=False, float_format="%.6g")
    pd.DataFrame(where).to_csv(out / "positions.csv", index=False, float_format="%.6g")


def measure_cost(extract, detectors, selection, episodes):
    """Time per step for one query at a time, as in use, and what each method has to keep in memory."""
    rows = []
    for r in selection[(selection.objective == "novel") & ((selection.space == "full_memory") | selection.headline)].itertuples():
        if r.space == "-":
            continue
        c, d = config_of(r), detectors[r.space]
        q = extract(episodes.subset(range(2)), spaces=(r.space,))[r.space].x[:20]
        d.scores(q[:1], [c])
        start = time.perf_counter()
        for one in q:
            d.scores(one[None], [c])
        single = (time.perf_counter() - start) / len(q)
        dim = d.bank.x.shape[1]
        kept = (dim + dim * dim + dim) * 8 / 2 ** 20 if c.method in ("pca", "mahalanobis") else d.bank.megabytes
        rows.append({"space": r.space, "method": r.method, "headline": r.headline, "ms_per_step": 1000 * single,
                     "bank_vectors": len(d.bank), "megabytes": kept})
    s = episodes.subset(range(4))
    start = time.perf_counter()
    extract(s, spaces=("full_memory",), batch_size=1)
    rows.append({"space": "tokenizer", "method": "forward pass", "headline": False,
                 "ms_per_step": 1000 * (time.perf_counter() - start) / int(s.lengths.sum()), "bank_vectors": 0, "megabytes": 0})
    return pd.DataFrame(rows)


def evaluate_run(cfg, checkpoint, out, device):
    start = time.time()
    tokenizer, decoders, scaler, ck = load_tokenizer(checkpoint, device)
    extract = Extractor(tokenizer, scaler, ck["use_reward"])
    train_set, _ = familiar_sets(cfg["paths"]["data"])
    if sorted(set(train_set.scene_ids)) != ck["train_scenes"]:
        raise RuntimeError("the checkpoint was trained on other scenes than the ones in the data folder")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{checkpoint.stem}: reference bank of {len(train_set)} episodes, {train_set.lengths.sum()} steps", flush=True)
    banks = {s: ReferenceBank.from_vectors(v, train_set, device) for s, v in extract(train_set).items()}
    detectors = {s: SpaceDetectors(b) for s, b in banks.items()}
    symbolic = SymbolicNovelty(train_set)

    selection, table = choose(cfg, extract, detectors, symbolic)
    selection.to_csv(out / "selection.csv", index=False, float_format="%.6g")
    table.to_csv(out / "validation.csv", index=False, float_format="%.6g")
    print(f"    choices made on validation scenes ({time.time() - start:.0f} s)", flush=True)
    measure_cost(extract, detectors, selection, episode_set(cfg, "familiar", "val")).to_csv(out / "cost.csv", index=False, float_format="%.4g")
    score_run(cfg, extract, decoders, scaler, detectors, symbolic, selection, out, ck["trained"])
    del banks, detectors
    probe_run(cfg, extract, ck["seed"], out)
    print(f"    done in {time.time() - start:.0f} s -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/memory_novelty.yaml")
    ap.add_argument("--runs", nargs="*", help="checkpoint names, e.g. tokenizer_seed0 untrained_seed0")
    ap.add_argument("--summarize", action="store_true", help="skip scoring, only summarize what is saved")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, help="CPU threads, to run several checkpoints side by side")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.threads:
        torch.set_num_threads(args.threads)
    results = Path(cfg["paths"]["results"])
    if not args.summarize:
        names = args.runs or [f"{kind}_seed{s}" for kind, seeds in (("tokenizer", cfg["training"]["seeds"]),
                                                                    ("untrained", cfg["evaluation"]["untrained_seeds"])) for s in seeds]
        for name in names:
            evaluate_run(cfg, Path(cfg["paths"]["checkpoints"]) / f"{name}.pt", results / "runs" / name, args.device)
    if args.summarize or not args.runs:
        from novelty.summary import summarize
        summarize(cfg, results)


if __name__ == "__main__":
    main()
