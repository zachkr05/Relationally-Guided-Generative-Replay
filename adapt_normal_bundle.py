"""
Does one new coordinate normal to the familiar manifold help to predict what happens next in a new situation?

    python adapt_normal_bundle.py --budget small
    python adapt_normal_bundle.py --budget full
    python adapt_normal_bundle.py --budget full --summarize

A separate experiment, run after evaluate_normal_geodesics.py has shown that the solver works. The tokenizer, its
heads and the familiar manifold stay frozen. For each new condition:

    1. estimate new directions W from the log vectors of its support episodes, and of nothing else
    2. give every state a code: z alone, or z and eta on the normal extension D_plus(z, eta, c) = D(z) + B(z, c) eta,
       with z kept from the familiar fit ("fixed") or fitted again together with eta ("joint")
    3. train the same small readout on familiar training and support episodes to predict contacts and relation
       changes 10 steps ahead, and test it on other scenes: the new condition, and familiar episodes

eta is inferred from the state at step t, which depends on steps up to t only. Alternatives with the same number of
coordinates: random directions, the learned directions without projection, and an autoencoder refitted with the
support states. Diffusion replay and policy fine-tuning are not part of this.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from evaluate_normal_geodesics import Run, check_separate, checksum, first_episodes, load_condition, load_config
from geodesics.detectors import hidden_states, query_batches
from geodesics.manifold import fit_manifold
from geodesics.metric import PullbackMetric
from geodesics.normal_bundle import ExpandedDecoder, learn_basis, random_basis
from geodesics.readout import choose_steps, fit_readout, future_labels, losses, mean_auroc
from geodesics.solver import nearest_fit, ok, point_to_manifold
from geodesics.summary import load_runs
from novelty.episodes import FIRST_DISTRACTOR, TARGET, collate, rebuild_edges
from novelty.representation_probes import features

SPACES = ("input", "graph", "fusion", "layer1", "layer2", "layer3", "full_memory", "memory")
SPACE_LABELS = {"input": "Raw features of the step", "graph": "Graph encoder", "fusion": "Input projection",
                "layer1": "Block 1", "layer2": "Block 2", "layer3": "Block 3", "full_memory": "Frozen token (every step)",
                "memory": "Latest stored token", "z": "Familiar coordinates z", "z+eta": "Expanded coordinates (z, eta)",
                "token+eta": "Frozen token and eta"}


class Sample:
    """Some steps of a set of episodes, with their states and labels."""

    def __init__(self, run, episodes, per_episode, horizon, only_factor=False):
        self.episodes = episodes
        self.episode, self.step = choose_steps(episodes, per_episode, horizon, only_factor)
        self.rows = episodes.starts[self.episode] + self.step
        self.scene = np.array(episodes.scene_ids)[self.episode]
        self.states = hidden_states(run.extract, episodes, run.cfg["layer"])
        self.labels, self.defined = future_labels(episodes, self.episode, self.step, horizon)
        self.horizon = horizon

    def batches(self, run, size):
        return query_batches("full_rate", self.states, self.rows, run.blocks, run.heads, size)

    def head_losses(self, run, at, token):
        """Error of the frozen heads, reading one reconstructed token per sample: relation changes until t + horizon."""
        e, t, a = self.episode[at], self.step[at], self.episodes.arrays
        now = self.episodes.starts[e] + t
        nodes = a["relations"].shape[1]
        flips = torch.as_tensor((a["relations"][now + self.horizon] != a["relations"][now]).astype(np.float32))
        mask = torch.as_tensor(self.episodes.node_mask[e])
        pairs = (mask[:, :, None] & mask[:, None] & ~torch.eye(nodes, dtype=torch.bool)).float()[..., None].expand_as(flips)
        logits = run.decoders.heads["relation_change"](token.float()).cpu()
        logits = logits.reshape(len(at), len(run.decoders.horizons), *flips.shape[1:])[:, run.decoders.horizons.index(self.horizon)]
        each = F.binary_cross_entropy_with_logits(logits, flips, reduction="none") * pairs
        return (each.flatten(1).sum(1) / pairs.flatten(1).sum(1)).numpy()


def solve(run, manifold, reference, y, F_c, lam, solver):
    """Familiar coordinates of a batch of states: the geodesic from M, and its log vector."""
    metric = PullbackMetric(F_c, lam)
    _, index = reference.neighbours(y, 1)
    codes = torch.cat([manifold.encode(y)[:, None], manifold.codes[index[:, :1]]], 1) if len(manifold.codes) == len(reference.bank) \
        else manifold.encode(y)[:, None]
    fit = nearest_fit(manifold.decoder, y, codes, manifold.zero, solver["max_iter"], solver["gtol"])
    return metric, point_to_manifold(manifold.decoder, metric, y, fit.z, manifold.zero, solver["knots"], solver["max_iter"], solver["gtol"])


def support_logs(run, manifold, reference, sample, lam, solver):
    logs = [solve(run, manifold, reference, y, F_c, lam, solver)[1] for _, y, F_c in sample.batches(run, solver["chunk"])]
    good = torch.cat([ok(g.status) for g in logs])
    return torch.cat([g.log for g in logs])[good]


def variants(logs, cfg, dim, k, like):
    """{name: (W, project)}. Every W has k columns."""
    out = {"normal, centered SVD": (learn_basis(logs, k, True), True), "normal, uncentered SVD": (learn_basis(logs, k, False), True),
           "unprojected SVD": (learn_basis(logs, k, True), False)}
    for n in range(cfg["random_bases"]):
        out[f"random {n}"] = (random_basis(dim, k, n, like), True)
    return out


def codes_of(run, sample, manifold, reference, refitted, bases, lam, solver):
    """Features of one sample for every variant, the frozen heads' error through them, and geometric checks."""
    d, n = manifold.d, len(sample.rows)
    out, heads, checks = {}, {}, []

    def put(store, name, at, value):
        value = np.asarray(value.detach().cpu() if torch.is_tensor(value) else value)
        store.setdefault(name, np.empty((n, *value.shape[1:])))[at] = value

    for at, y, F_c in sample.batches(run, solver["chunk"]):
        through = lambda q: sample.head_losses(run, at, F_c(q[:, None])[:, 0])
        metric, g = solve(run, manifold, reference, y, F_c, lam, solver)
        put(out, ("none", "fixed"), at, g.z)
        put(heads, ("none", "fixed"), at, through(g.q))
        put(heads, ("original state", "-"), at, through(y))
        for name, (w, project) in bases.items():
            plus = ExpandedDecoder(manifold.decoder, metric, w, d, project)
            eta, frame = plus.coordinates(g.z, g.log)
            fixed = torch.cat([g.z, eta], 1)
            put(out, (name, "fixed"), at, fixed)
            put(heads, (name, "fixed"), at, through(plus(fixed[:, None])[:, 0]))
            joint = point_to_manifold(plus, metric, y, fixed, manifold.zero, solver["knots"], solver["max_iter"], solver["gtol"])
            put(out, (name, "joint"), at, joint.z)
            put(heads, (name, "joint"), at, through(joint.q))
            if project:
                moved = metric.times(frame.q, frame.basis)          # G B again from the transformer, not from the frame
                gram = frame.basis.transpose(1, 2) @ moved
                unit = gram - torch.diag_embed((~frame.collapsed).to(gram))
                full = torch.cat([frame.jacobian, frame.basis], 2)
                rank = torch.linalg.matrix_rank(full / full.norm(dim=1, keepdim=True).clamp(min=1e-30), rtol=1e-6)
                at_zero = (plus(torch.cat([g.z, 0 * eta], 1)[:, None])[:, 0] - g.q).abs()
                checks.append({"basis": name, "samples": len(at), "JtGB_max": float((frame.jacobian.transpose(1, 2) @ moved).abs().max()
                                                                                  / frame.jacobian.norm(dim=1).max()),
                               "BtGB_minus_identity_max": float(unit.abs().max()), "D_plus_at_zero_minus_D_max": float(at_zero.max()),
                               "collapsed_share": float(frame.collapsed.double().mean()),
                               "rank_increase_min": int((rank - torch.linalg.matrix_rank(frame.jacobian)).min()),
                               "joint_failed_share": float((~ok(joint.status)).double().mean()),
                               "distance_left_after_joint_fit": float((joint.length / g.length.clamp(min=manifold.zero)).median()),
                               "eta_abs_median": float(eta.abs().median())})
        _, g2 = solve(run, refitted, reference, y, F_c, lam, solver)
        put(out, ("refitted autoencoder", "fixed"), at, g2.z)
        put(heads, ("refitted autoencoder", "fixed"), at, through(g2.q))
    return out, heads, checks


def run_condition(run, condition, limits):
    cfg, a = run.cfg, run.cfg["adaptation"]
    solver, lam_name = cfg["solver"], a["lam"]
    take = lambda name, split, n: first_episodes(load_condition(cfg, run.base, name, split), n)
    support, test = take(condition, "support", limits["support"]), take(condition, "test", limits["test"])
    familiar = take("familiar", "test", limits["familiar_test"])
    pick = np.sort(np.random.default_rng(0).permutation(len(run.train))[: limits["train"]])
    check_separate(training=run.checkpoint["train_scenes"] + run.train.scene_ids, validation=run.checkpoint["val_scenes"],
                   support=support.scene_ids, test=test.scene_ids + familiar.scene_ids)
    sample = lambda e, **kw: Sample(run, e, limits["steps"], a["horizon"], **kw)
    sets = {"train": sample(run.train.subset(pick)), "support": sample(support), "new": sample(test, only_factor=True),
            "familiar": sample(familiar)}

    reference = run.reference("full_rate", "all")
    manifold, lam = reference.manifold(cfg["manifold"]["d"]), run.lambdas["full_rate", "all"][lam_name]
    logs = support_logs(run, manifold, reference, sets["support"], lam, solver)
    bases = variants(logs, a, logs.shape[1], a["k"], logs)
    states = torch.cat([reference.train, sets["support"].states["full_rate"].x])
    refitted = fit_manifold(states, reference.val, manifold.d + a["k"], cfg["manifold"], run.checkpoint["seed"], run.device)

    codes, heads, checks = {}, {}, []
    for part, s in sets.items():
        codes[part], heads[part], found = codes_of(run, s, manifold, reference, refitted, bases, lam, solver)
        checks += [{"condition": condition, "part": part, **c} for c in found]

    # the same readout for every set of coordinates and for every representation of the frozen tokenizer
    inputs = {("coordinates", *key): {p: torch.as_tensor(codes[p][key]) for p in sets} for key in codes["train"]}
    spaces = {p: run.extract(s.episodes, spaces=SPACES) for p, s in sets.items()}
    for space in SPACES:
        inputs["representation", space, "-"] = {p: features(spaces[p][space], s.episode, s.step) for p, s in sets.items()}
    chosen = "normal, centered SVD", "joint"
    inputs["representation", "z", "-"] = inputs["coordinates", "none", "fixed"]
    inputs["representation", "z+eta", "-"] = inputs[("coordinates", *chosen)]
    inputs["representation", "token+eta", "-"] = {p: torch.cat([inputs["representation", "full_memory", "-"][p].double(),
                                                              inputs[("coordinates", *chosen)][p][:, manifold.d:]], 1) for p in sets}
    joined = lambda get: np.concatenate([get(sets["train"]), get(sets["support"])])
    labels, defined, scene = joined(lambda s: s.labels), joined(lambda s: s.defined), joined(lambda s: s.scene)
    n_train, n_support = len(sets["train"].rows), len(sets["support"].rows)
    balanced = np.r_[np.full(n_train, 0.5 / n_train), np.full(n_support, 0.5 / n_support)]
    rows, scenes = [], []

    def evaluate(kind, name, inference, x, weight, where):
        for seed in range(a["readout"]["seeds"]):
            use = weight > 0
            predict = fit_readout(torch.cat([x["train"], x["support"]])[torch.as_tensor(use)], labels[use], defined[use], weight[use],
                                  scene[use], a["readout"], seed)
            for part in ("new", "familiar"):
                s = sets[part]
                logits = predict(x[part])
                loss = losses(logits, torch.as_tensor(s.labels), torch.as_tensor(s.defined)).numpy()
                rows.append({"condition": condition, "kind": kind, "name": name, "inference": inference, "readout": where, "test": part,
                             "seed": seed, "dimensions": x["train"].shape[1], "loss": loss.mean(),
                             "auroc": mean_auroc(logits.numpy(), s.labels, s.defined), "samples": len(loss)})
                scenes.append(pd.DataFrame({"scene": s.scene, "loss": loss}).groupby("scene").loss.mean().reset_index()
                              .assign(condition=condition, kind=kind, name=name, inference=inference, readout=where, test=part, seed=seed))

    for (kind, name, inference), x in inputs.items():
        evaluate(kind, name, inference, x, balanced, "training and support")
    before = np.r_[np.full(n_train, 1.0 / n_train), np.zeros(n_support)]
    evaluate("coordinates", "none", "fixed", inputs["coordinates", "none", "fixed"], before, "training only")

    for part in ("new", "familiar"):                        # nothing is trained here: the frozen heads read D(z) or D_plus
        for (name, inference), loss in heads[part].items():
            rows.append({"condition": condition, "kind": "frozen heads", "name": name, "inference": inference, "readout": "none",
                         "test": part, "seed": 0, "loss": loss.mean(), "samples": len(loss)})
            scenes.append(pd.DataFrame({"scene": sets[part].scene, "loss": loss}).groupby("scene").loss.mean().reset_index()
                          .assign(condition=condition, kind="frozen heads", name=name, inference=inference, readout="none", test=part, seed=0))
    sizes = {p: {"episodes": len(s.episodes), "samples": len(s.rows)} for p, s in sets.items()}
    return rows, scenes, checks, {"support_logs": len(logs), "refitted_val_error_share": refitted.report["val_error_share"], **sizes}


def order_probe(run, limits):
    """Can the order of events be read from one state at the end, when both orders have led to the same situation?

    hover_put_back and put_back_hover contain the same moves. The probe is trained on support pairs and reads the steps
    in which the object is finally lowered onto the goal and released.
    """
    a, pair, data = run.cfg["adaptation"], ("hover_put_back", "put_back_hover"), {}
    for split, n in (("support", limits["support"]), ("test", limits["test"])):
        sets = [first_episodes(load_condition(run.cfg, run.base, c, split), n) for c in pair]
        x, y, scene, clock = {s: [] for s in SPACES}, [], [], []
        for label, episodes in enumerate(sets):
            found = run.extract(episodes, spaces=SPACES)
            final = np.isin(episodes.arrays["phase"], ("lower", "open"))
            rows = np.flatnonzero(final)
            episode = np.searchsorted(episodes.starts, rows, side="right") - 1
            step = rows - episodes.starts[episode]
            for s in SPACES:
                x[s].append(features(found[s], episode, step))
            y.append(np.full(len(rows), label)), scene.append(np.array(episodes.scene_ids)[episode]), clock.append(step)
        data[split] = ({**{s: torch.cat(v) for s, v in x.items()}, "elapsed time": torch.as_tensor(np.concatenate(clock), dtype=torch.float32)[:, None]},
                       np.concatenate(y).astype(np.float32)[:, None], np.concatenate(scene))
    check_separate(training=run.train.scene_ids, support=data["support"][2], test=data["test"][2])
    rows = []
    for name in data["support"][0]:
        (x, y, scene), (xt, yt, scene_t) = data["support"], data["test"]
        for seed in range(a["readout"]["seeds"]):
            one = np.ones_like(y)
            predict = fit_readout(x[name], y, one, one[:, 0] / len(one), scene, a["readout"], seed)
            logits = predict(xt[name]).numpy()
            right = pd.Series((logits[:, 0] > 0) == (yt[:, 0] > 0.5)).groupby(scene_t).mean().to_numpy()
            draws = np.random.default_rng(0).integers(0, len(right), (1000, len(right)))
            low, high = np.percentile(right[draws].mean(1), [2.5, 97.5])
            rows.append({"name": name, "seed": seed, "accuracy": right.mean(), "low": low, "high": high,
                         "auroc": mean_auroc(logits, yt, np.ones_like(yt)), "test_scenes": len(right), "test_steps": len(yt)})
    return pd.DataFrame(rows)


def blind_spots(run, episodes_per_row=10):
    """How far the block-3 state and the token move when something about the world or the record is changed.

    Distances are divided by the median distance of a familiar validation state to its nearest training state. Zero
    means that two different inputs give the same representation, so no distance or new coordinate can tell them apart.
    """
    spaces, rows = ("layer3", "full_memory"), []
    bank, val = run.extract(run.train, spaces=spaces), run.extract(run.val.subset(range(20)), spaces=spaces)
    usual = {s: float(torch.cdist(val[s].x[::5], bank[s].x).min(1).values.median()) for s in spaces}
    plain = load_condition(run.cfg, run.base, "familiar", "val").subset(range(episodes_per_row))
    crowded = load_condition(run.cfg, run.base, "more_objects", "val").subset(range(episodes_per_row))

    def changed(episodes, change):
        """Representations of all episodes after editing a copy of their recorded arrays."""
        found = {s: [] for s in spaces}
        for i in range(len(episodes)):
            ep = {k: np.array(v) for k, v in episodes.episode(i).items()}
            change(ep)
            ep["edges"] = rebuild_edges(ep["nodes"], ep["relations"], ep["node_mask"])
            out = run.extract.run(collate([ep], run.device))[0]
            for s in spaces:
                found[s].append(out[s][0].cpu())
        return {s: torch.cat(v) for s, v in found.items()}

    def swap_distractors(ep):
        order = np.arange(ep["nodes"].shape[1])
        order[[FIRST_DISTRACTOR, FIRST_DISTRACTOR + 1]] = order[[FIRST_DISTRACTOR + 1, FIRST_DISTRACTOR]]
        ep["nodes"], ep["relations"] = ep["nodes"][:, order], ep["relations"][:, order][:, :, order]
        ep["contacts"] = ep["contacts"].reshape(len(ep["nodes"]), len(order), -1)[:, order].reshape(len(ep["nodes"]), -1)

    def scale(column):
        def change(ep):
            ep["nodes"][:, TARGET, column] *= 2
        return change

    def fill_unused(ep):
        ep["nodes"][~ep["node_mask"]] = 5.0

    def recolor(ep):
        ep["nodes"][:, TARGET, 5:12] = np.eye(7)[3]         # yellow, a color that no training episode contains

    cases = [("outcome reward written into the record", plain, lambda ep: ep["reward"].fill(1.0)),
             ("numbers in the unused object slots", plain, fill_unused),
             ("two distractors listed in the other order", crowded, swap_distractors),
             ("target twice as heavy", plain, scale(22)), ("target friction doubled", plain, scale(23)),
             ("target yellow instead of its color", plain, recolor)]
    for name, episodes, change in cases:
        before, after = changed(episodes, lambda ep: None), changed(episodes, change)
        rows.append({"change": name, "states": len(before["layer3"]),
                     **{f"{s}_{k}": float(v) / usual[s] for s in spaces
                        for k, v in (("median", (after[s] - before[s]).norm(dim=1).median()), ("max", (after[s] - before[s]).norm(dim=1).max()))}})

    # the same final situation, reached through the same moves in another order
    pair = [load_condition(run.cfg, run.base, c, "support").subset(range(episodes_per_row)) for c in ("hover_put_back", "put_back_hover")]
    found, gaps = [run.extract(e, spaces=spaces) for e in pair], {s: [] for s in spaces}
    for i in range(episodes_per_row):
        final = [np.flatnonzero(np.isin(e.arrays["phase"][e.starts[i]:e.starts[i + 1]], ("lower", "open"))) + e.starts[i] for e in pair]
        for s in spaces:
            gaps[s].append(torch.cdist(found[0][s].x[final[0]], found[1][s].x[final[1]]).min(1).values)
    rows.append({"change": "same moves in another order, final placement (closest state of the twin)", "states": len(torch.cat(gaps["layer3"])),
                 **{f"{s}_{k}": float(f(torch.cat(gaps[s]))) / usual[s] for s in spaces for k, f in (("median", torch.median), ("max", torch.max))}})
    return pd.DataFrame(rows)


def evaluate(cfg, base, checkpoint, budget, out, device):
    begin, limits = time.time(), cfg["adaptation"]["budgets"][budget]
    out.mkdir(parents=True, exist_ok=True)
    run, results, scenes, checks, sizes = Run(cfg, base, checkpoint, device), [], [], [], {}
    for condition in limits["conditions"] or cfg["adaptation"]["conditions"]:
        found, per_scene, geometry, size = run_condition(run, condition, limits)
        results, scenes, checks, sizes[condition] = results + found, scenes + per_scene, checks + geometry, size
        print(f"    {condition}: {size}, {time.time() - begin:.0f} s", flush=True)
    pd.DataFrame(results).to_csv(out / "adaptation.csv", index=False, float_format="%.6g")
    pd.concat(scenes).to_csv(out / "adaptation_scenes.csv.gz", index=False, float_format="%.6g")
    pd.DataFrame(checks).to_csv(out / "adaptation_checks.csv", index=False, float_format="%.6g")
    order_probe(run, limits).to_csv(out / "order_probe.csv", index=False, float_format="%.6g")
    blind_spots(run).to_csv(out / "blind_spots.csv", index=False, float_format="%.4g")
    if checksum(checkpoint) != run.before:
        raise RuntimeError(f"{checkpoint} changed during the evaluation")
    (out / "run.json").write_text(json.dumps({
        "evidence": "real", "data": "recorded MuJoCo episodes", "checkpoint": str(checkpoint), "checkpoint_sha256": run.before,
        "tokenizer_epochs": len(run.checkpoint.get("history", [])), "budget": {budget: limits}, "lam": cfg["adaptation"]["lam"],
        "sizes": sizes, "config": cfg["adaptation"], "minutes": round((time.time() - begin) / 60, 1)}, indent=1))


def overview(table, condition, kind):
    """Loss on new and familiar test scenes side by side, with paired differences (negative is better) and intervals."""
    t = table[(table.condition == condition) & (table.kind == kind)]
    against = {"coordinates": ("no_expansion", "random", "unprojected", "refitted_autoencoder"), "frozen heads": ("no_expansion", "random"),
               "representation": ("frozen_token",)}[kind]
    rows = {}
    for r in t.to_dict("records"):
        row = rows.setdefault((SPACE_LABELS.get(r["name"], r["name"]), r["inference"], r["readout"]), {"dims": r["dimensions"]})
        row[f"{r['test']} loss"] = round(r["loss"], 4)
        for other in against if r["test"] == "new" else against[:1]:
            if not np.isnan(r[f"minus_{other}"]):
                row[f"{r['test']}, minus {other.replace('_', ' ')}"] = "{:+.3f} [{:+.3f}, {:+.3f}]".format(
                    *(r[f"minus_{other}{end}"] for end in ("", "_low", "_high")))
    out = pd.DataFrame.from_dict(rows, orient="index").dropna(axis=1, how="all").fillna("")
    if "dims" in out:
        out["dims"] = out.dims.astype(int)
    first = [c for c in out if not c.startswith("familiar")]
    return out[[*first, *(c for c in out if c not in first)]]


def summarize(out):
    """adaptation_table.csv: mean loss of every variant and its difference to two references, with scene intervals."""
    per_scene, results = load_runs(out, "adaptation_scenes.csv.gz"), load_runs(out, "adaptation.csv")
    per_scene["name"] = per_scene.name.str.replace(r"^random \d+$", "random directions", regex=True)
    results["name"] = results.name.str.replace(r"^random \d+$", "random directions", regex=True)
    key, rows = ["kind", "name", "inference", "readout"], []
    for (condition, test), g in per_scene.groupby(["condition", "test"], sort=False):
        mean = g.groupby([*key, "scene"]).loss.mean()               # over tokenizers, readout seeds and random bases
        dims = results[(results.condition == condition) & (results.test == test)].groupby(key)[["dimensions", "auroc"]].mean()
        draws = np.random.default_rng(0).integers(0, g.scene.nunique(), (1000, g.scene.nunique()))
        for k in dict.fromkeys(map(tuple, g[key].to_numpy())):
            loss = mean.loc[k].sort_index().to_numpy()
            row = {"condition": condition, "test": test, **dict(zip(key, k)), "dimensions": dims.loc[k, "dimensions"],
                   "loss": loss.mean(), "auroc": dims.loc[k, "auroc"], "scenes": len(loss)}
            for title, other in (("minus_no_expansion", (k[0], "none", "fixed", k[3])),
                                 ("minus_random", (k[0], "random directions", k[2], k[3])),
                                 ("minus_unprojected", (k[0], "unprojected SVD", k[2], k[3])),
                                 ("minus_frozen_token", (k[0], "full_memory", "-", k[3])),
                                 ("minus_refitted_autoencoder", (k[0], "refitted autoencoder", "fixed", k[3]))):
                if other in mean.index.droplevel("scene").unique() and other != k:
                    gap = loss - mean.loc[other].sort_index().to_numpy()
                    row[title], (row[title + "_low"], row[title + "_high"]) = gap.mean(), np.percentile(gap[draws].mean(1), [2.5, 97.5])
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(Path(out) / "adaptation_table.csv", index=False, float_format="%.4f")
    load_runs(out, "order_probe.csv").groupby("name", sort=False)[["accuracy", "low", "high", "auroc"]].mean().to_csv(
        Path(out) / "order_probe_table.csv", float_format="%.3f")
    load_runs(out, "blind_spots.csv").groupby("change", sort=False).mean(numeric_only=True).to_csv(
        Path(out) / "blind_spots_table.csv", float_format="%.3g")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        for condition in dict.fromkeys(table.condition):
            for kind in ("coordinates", "frozen heads", "representation"):
                print(f"\n{condition}: {kind}\n{overview(table, condition, kind).to_string()}")
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/normal_geodesics.yaml")
    ap.add_argument("--budget", default="small", help="small or full")
    ap.add_argument("--checkpoints", help="folder with tokenizer_seed*.pt; default: the one of the base config")
    ap.add_argument("--runs", nargs="*", help="checkpoint names; default: every trained tokenizer")
    ap.add_argument("--out", help="default: <results folder>/adaptation")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg, base = load_config(args.config)
    out = Path(args.out or Path(cfg["paths"]["results"]) / "adaptation") / args.budget
    if not args.summarize:
        folder = Path(args.checkpoints or base["paths"]["checkpoints"])
        runs = args.runs or sorted(p.stem for p in folder.glob("tokenizer_seed*.pt"))
        if not runs:
            raise SystemExit(f"no tokenizer in {folder}; run: python train_memory_tokenizer.py")
        for name in runs:
            print(name, flush=True)
            evaluate(cfg, base, folder / f"{name}.pt", args.budget, out / name, args.device)
    summarize(out)


if __name__ == "__main__":
    main()
