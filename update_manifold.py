"""
Bend, modulate or expand? Ways to update the familiar manifold for a new situation, on recorded episodes

    python update_manifold.py --budget small
    python update_manifold.py --budget full
    python update_manifold.py --budget full --parts adapt --runs tokenizer_seed0
    python update_manifold.py --budget full --summarize

Compares the update rules with the normal coordinate of adapt_normal_bundle.py, on the same episodes, steps, splits,
metric and readout. The tokenizer, its heads and the policy stay frozen. Four parts:

    diagnose  which change do the support episodes of a condition ask for?
    adapt     every update rule, fitted on support episodes and tested on other scenes
    stream    conditions in sequence, without labels: detect, recall or adapt; then test on all of them
    motion    does a model of the motion along the manifold notice what distances miss?
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from adapt_normal_bundle import Sample, solve, support_logs
from evaluate_normal_geodesics import Run, check_separate, checksum, first_episodes, load_condition, load_config, scored_conditions
from geodesics.contexts import Learner, choose_contexts, follow
from geodesics.detectors import hidden_states
from geodesics.diagnosis import Displaced, diagnose, local_reach, neighbours, predicted
from geodesics.downstream import Informed
from geodesics.metric import Everywhere, PullbackMetric
from geodesics.normal_bundle import ExpandedDecoder, fit_directions, learn_basis
from geodesics.readout import fit_readout, losses
from geodesics.solver import nearest_fit, tangent
from geodesics.summary import groups, load_runs
from geodesics.transitions import fit_transitions, pairs
from geodesics.updates import linear_step, projector, retrain, split_change, tilt, update
from novelty.calibration import episode_scores, p_values
from novelty.metrics import interval, scene_draws, wins
from novelty.representation_probes import features

NONE, CURRENT = "No update", "Normal coordinate, one shared direction (current)"
FIELD, MODULATED = "Normal coordinate, direction varies with the code", "Modulation, context inferred"
ACTION = {"no change": NONE, "bend": MODULATED, "modulate": MODULATED, "expand": FIELD}      # what each verdict leads to
CHOSEN, TOKEN = "Chosen by the diagnosis", "Frozen token (no manifold)"


def settings(path):
    with open(path) as f:
        u = yaml.safe_load(f)
    u["update"] = {**u["update"], **u["real"]["update"]}
    return (*load_config(u["base"]), u)


def numpy(x):
    return x.detach().cpu().numpy()


def changed(manifold, decoder):
    """The same manifold object with another decoder. Codes keep their old meaning as starting points only."""
    out = copy.copy(manifold)
    out.decoder = decoder
    return out


# Diagnosis
def displaced(run, reference, manifold, episodes, every, solver):
    """Euclidean displacements from the manifold of every `every`-th step, in temporal order."""
    v = hidden_states(run.extract, episodes, run.cfg["layer"])["full_rate"]
    rows = np.flatnonzero(v.step % every == 0)
    x = v.x[torch.as_tensor(rows)].to(run.device).double()
    fit = nearest(reference, manifold, x, solver)
    return Displaced(x - fit.q, fit.z, np.array(episodes.scene_ids)[v.episode[rows]], None)


def nearest(reference, manifold, x, solver):
    parts = []
    for y in x.split(2048):
        _, index = reference.neighbours(y, 1)
        starts = reference.starting_codes(manifold, y, index, 2)
        parts.append(nearest_fit(manifold.decoder, y, starts, manifold.zero, solver["max_iter"], solver["gtol"]))
    z, q = torch.cat([p.z for p in parts]), torch.cat([p.q for p in parts])
    return parts[0]._replace(z=z, q=q, distance=(x - q).norm(dim=1))


def plant(data, decoder, kind, seed=0):
    """Real familiar displacements plus a known change of the same mean square, so tau is about 2.

    A control: which verdict does a change get whose cause is known, with this many scenes and codes of this dimension?
    """
    g = torch.Generator().manual_seed(seed)
    draw = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64).to(data.v)
    size, direction = data.v.pow(2).sum(1).mean().sqrt(), draw(data.v.shape[1], 1)
    normal = (direction - projector(tangent(decoder, data.z)) @ direction)[:, :, 0]
    if kind == "bend":                                          # one slow wave over the codes, which have unit variance
        w = draw(data.z.shape[1])
        amount = 2 ** 0.5 * torch.sin(data.z @ (w / w.norm()) + 3.14 * draw(1))
    elif kind == "offset per episode":
        _, episode = np.unique(data.scene, return_inverse=True)
        amount = draw(episode.max() + 1)[torch.as_tensor(episode.reshape(-1), device=data.v.device)]
    else:                                                       # a factor that nothing here predicts
        amount = draw(len(data.v))
    amount = amount / amount.pow(2).mean().sqrt()
    return data._replace(v=data.v + size * amount[:, None] * normal / normal.norm(dim=1, keepdim=True))


def diagnose_conditions(run, u, d, limits):
    r, reference = u["real"], run.reference("full_rate", "all")
    manifold, rng, rows = reference.manifold(d), np.random.default_rng(0), []
    cloud = manifold.decoder(manifold.codes[torch.as_tensor(rng.permutation(len(manifold.codes))[:4000], device=run.device)][:, None])[:, 0]
    get = lambda name, split, n: displaced(run, reference, manifold, first_episodes(load_condition(run.cfg, run.base, name, split), n), r["every_step"], u["solver"])
    familiar = get("familiar", "cal", None)
    plain = get("familiar", "support", limits["support"])
    planted = {f"planted: {kind}": plant(plain, manifold.decoder, kind) for kind in ("bend", "offset per episode", "new factor")}
    for condition in [*planted, *r["diagnosis_conditions"]]:
        new = planted[condition] if condition in planted else get(condition, "support", limits["support"])
        some = torch.as_tensor(rng.permutation(len(new.z))[:400], device=run.device)
        reach, distance = local_reach(manifold.decoder, new.z[some], cloud), new.v[some].norm(dim=1)
        rows.append({"condition": condition, "d": d, **diagnose(new, familiar, manifold.decoder, u["diagnosis"], r["gap"]),
                     "distance": float(distance.median()), "reach": float(reach.median()), "beyond_reach": float((distance > reach).double().mean())})
    return rows


# Update rules for one condition
def explain(run, sample, manifold, reference, lam, solver, bases=()):
    """{name: {"coordinates", "distance", "heads"}} for the manifold itself ("") and for every (name, w, joint) of bases.

    distance is the geodesic length that is left, heads the error of the frozen prediction heads when they read the
    point of the surface instead of the state.
    """
    out, n = {}, len(sample.rows)

    def put(name, at, coordinates, distance, q, through):
        store = out.setdefault(name, {"coordinates": torch.empty(n, coordinates.shape[1], dtype=torch.float64),
                                      "distance": np.empty(n), "heads": np.empty(n)})
        store["coordinates"][torch.as_tensor(at)] = coordinates.detach().cpu()
        store["distance"][at], store["heads"][at] = numpy(distance), through(q)

    for at, y, F_c in sample.batches(run, solver["chunk"]):
        through = lambda q: sample.head_losses(run, at, F_c(q[:, None])[:, 0])
        metric, g = solve(run, manifold, reference, y, F_c, lam, solver)
        put("", at, g.z, g.length, g.q, through)
        for name, w in bases:
            plus = ExpandedDecoder(manifold.decoder, metric, w, manifold.d)
            eta, frame = plus.coordinates(g.z, g.log)
            code = torch.cat([g.z, eta], 1)
            left = g.log - (frame.basis @ eta[:, :, None])[:, :, 0]
            put(name, at, code, metric.norm(g.q, left), plus(code[:, None])[:, 0], through)
    return out


def whole(sample, run, lam):
    """All states of a sample as one batch: (states, their contexts, the metric)."""
    (at, y, F_c), = sample.batches(run, 10 ** 9)
    assert (at == np.arange(len(at))).all()
    return y, F_c, PullbackMetric(F_c, lam)


def informed_metric(run, F_c, y, rows=64):
    """G = I + lam^2 (Fisher information of the frozen predictions), with both terms equally large on average."""
    inner = Informed(F_c, run.heads)
    some = torch.as_tensor(np.random.default_rng(0).permutation(len(y))[:rows], device=y.device)
    average = float((PullbackMetric(inner.select(some), 1.0).jacobian(y[some]) ** 2).sum((1, 2)).mean() / y.shape[1])
    return inner, average ** -0.5


def run_condition(run, u, condition, d, limits):
    cfg, r, a = run.cfg, u["real"], run.cfg["adaptation"]
    solver, rows, info = cfg["solver"], [], {}
    take = lambda name, split, n: first_episodes(load_condition(cfg, run.base, name, split), n)
    support, test, familiar = (take(condition, "support", limits["support"]), take(condition, "test", limits["test"]),
                               take("familiar", "test", limits["familiar_test"]))
    pick = np.sort(np.random.default_rng(0).permutation(len(run.train))[: limits["train"]])
    check_separate(training=run.checkpoint["train_scenes"] + run.train.scene_ids, validation=run.checkpoint["val_scenes"],
                   support=support.scene_ids, test=test.scene_ids + familiar.scene_ids)
    sample = lambda e, **kw: Sample(run, e, limits["steps"], a["horizon"], **kw)
    sets = {"train": sample(run.train.subset(pick)), "support": sample(support), "new": sample(test, only_factor=True),
            "familiar": sample(familiar), "val": sample(run.val)}
    reference = run.reference("full_rate", "all")
    manifold, lam = reference.manifold(d), run.lambdas["full_rate", "all"][r["lam"]]
    old, model = manifold.decoder, manifold.model

    # 1. Where the support states are, and which displacement their footpoints predict
    y, F_c, metric = whole(sets["support"], run, lam)
    _, g = solve(run, manifold, reference, y, F_c, lam, solver)
    scene = sets["support"].scene
    def target(at):
        """Pinned targets: the footpoint plus the mean displacement of its neighbours among these samples."""
        rows = torch.as_tensor(np.flatnonzero(at), device=y.device)
        data = Displaced((y - g.q)[rows], g.z[rows], scene[at], None)
        k = min(u["diagnosis"]["k"], len(np.unique(data.scene)) - 1)
        return rows, g.q[rows] + predicted(data, neighbours(data, data, k))
    everything, goal = target(np.ones(len(y), bool))
    states, F_train, anchor_metric = whole(sets["train"], run, lam)
    codes = manifold.encode(states)
    away_from = np.quantile(explain(run, sets["val"], manifold, reference, lam, solver)[""]["distance"], 0.95)
    closer = torch.cdist(codes, g.z[g.length > away_from]).min(1).values if (g.length > away_from).any() else torch.full((len(codes),), float("inf")).to(codes)
    own = torch.cdist(codes, codes).topk(u["anchor_neighbors"] + 1, largest=False).values[:, -1]
    keep = torch.nonzero(closer > own)[:, 0]
    held = {"anchors": codes[keep], "anchor_metric": anchor_metric.select(keep)} if len(keep) else {}
    info["anchored_share"] = len(keep) / len(codes)

    # 2. All updates
    begin, seconds = time.time(), {}
    def clock(name, value):
        nonlocal begin
        seconds[name], begin = round(time.time() - begin, 1), time.time()
        return value
    cfg_u = u["update"]
    decoders = {"Bend, free codes": clock("Bend, free codes", update(model, "weights", g.z, y, cfg_u, free=True, metric=metric, **held)),
                "Bend, pinned codes": clock("Bend, pinned codes", update(model, "weights", g.z, goal, cfg_u, metric=metric, **held)),
                "Bend, pinned, one linear step": clock("Bend, pinned, one linear step", linear_step(model, "weights", g.z, goal - g.q, u["linear"], metric=metric, **held)[0])}
    inner, lam_task = informed_metric(run, F_c, g.q)
    task = {"anchors": codes[keep], "anchor_metric": PullbackMetric(Informed(F_train, run.heads), lam_task).select(keep)} if len(keep) else {}
    decoders["Bend, pinned, task-aware metric"] = clock("Bend, pinned, task-aware metric", update(model, "weights", g.z, goal, cfg_u, metric=PullbackMetric(inner, lam_task), **task))
    for name, joint in (("Autoencoder retrained, encoder frozen", False), ("Autoencoder retrained, both parts", True)):
        decoders[name] = Everywhere(clock(name, retrain(model, y, states, cfg_u, joint)).decode)
    scenes = np.unique(scene)
    check = np.isin(scene, np.random.default_rng(0).permutation(scenes)[: max(2, len(scenes) // 4)])
    part, part_goal = target(~check)
    trial = update(model, "modulation", g.z[part], part_goal, cfg_u, metric=metric.select(part), **held)
    modulated = clock(MODULATED, update(model, "modulation", g.z, goal, cfg_u, metric=metric, **held))
    logs = support_logs(run, manifold, reference, sets["support"], lam, solver)
    if len(logs) != len(y):
        raise RuntimeError("a support geodesic did not converge; lower real.k or inspect the solver")
    bases = [(CURRENT, learn_basis(logs, r["k"])), (FIELD, clock(FIELD, fit_directions(old, g.z, g.log, scene, r["k"], u["directions"])))]

    # 3. Every rule explains all samples
    found = {}
    for part_name, s in sets.items():
        base = explain(run, s, manifold, reference, lam, solver, bases)
        found[part_name] = {NONE: base[""], CURRENT: base[CURRENT], FIELD: base[FIELD]}
        for name, decoder in decoders.items():
            found[part_name][name] = explain(run, s, changed(manifold, decoder), reference, lam, solver)[""]
    usual = float((found["val"][NONE]["distance"] ** 2).mean())
    own_noise = float((explain(run, sets["support"], changed(manifold, trial), reference, lam, solver)[""]["distance"][check] ** 2).mean())
    info["context_noise"] = own_noise / usual
    for part_name, s in sets.items():
        options = [found[part_name][NONE], explain(run, s, changed(manifold, modulated), reference, lam, solver)[""]]
        cost = np.stack([o["distance"] ** 2 / n + np.log(n) for o, n in zip(options, (usual, own_noise))], 1)
        given = np.full(len(s.rows), int(part_name in ("support", "new")))
        inferred = choose_contexts(cost, s.episode)
        info[f"context_right_{part_name}"] = float((inferred == given).mean())
        for name, which in ((MODULATED, inferred), ("Modulation, context given", given)):
            mix = lambda key: np.where(which > 0, options[1][key], options[0][key])
            z = torch.where(torch.as_tensor(which > 0)[:, None], options[1]["coordinates"], options[0]["coordinates"])
            found[part_name][name] = {"coordinates": torch.cat([z, torch.as_tensor(which)[:, None].double()], 1), "distance": mix("distance"), "heads": mix("heads")}

    # 4. Measures, one value per scene
    def add(update_name, measure, part_name, values, seed=0):
        per = pd.Series(np.asarray(values)).groupby(sets[part_name].scene).mean()
        rows.extend({"condition": condition, "d": d, "update": update_name, "measure": measure, "test": part_name, "seed": seed, "scene": k, "value": v} for k, v in per.items())

    joined = lambda f: np.concatenate([f(sets["train"]), f(sets["support"])])
    labels, defined, all_scenes = joined(lambda s: s.labels), joined(lambda s: s.defined), joined(lambda s: s.scene)
    n_train, n_support = len(sets["train"].rows), len(sets["support"].rows)
    balanced = np.r_[np.full(n_train, 0.5 / n_train), np.full(n_support, 0.5 / n_support)]
    loss = lambda predict, x, s: losses(predict(x), torch.as_tensor(s.labels), torch.as_tensor(s.defined)).numpy()
    token = {p: features(run.extract(s.episodes, spaces=("full_memory",))["full_memory"], s.episode, s.step) for p, s in sets.items()}
    for seed in range(a["readout"]["seeds"]):
        fixed = fit_readout(found["train"][NONE]["coordinates"], sets["train"].labels, sets["train"].defined, np.full(n_train, 1 / n_train),
                            sets["train"].scene, a["readout"], seed)
        for name in found["train"]:
            x = {p: found[p][name]["coordinates"] for p in sets}
            predict = fit_readout(torch.cat([x["train"], x["support"]]), labels, defined, balanced, all_scenes, a["readout"], seed)
            for p in ("new", "familiar"):
                add(name, "readout, trained again", p, loss(predict, x[p], sets[p]), seed)
                add(name, "readout of the old codes", p, loss(fixed, x[p][:, :d], sets[p]), seed)
        predict = fit_readout(torch.cat([token["train"], token["support"]]), labels, defined, balanced, all_scenes, a["readout"], seed)
        for p in ("new", "familiar"):
            add(TOKEN, "readout, trained again", p, loss(predict, token[p], sets[p]), seed)
    for p in ("new", "familiar"):
        for name, f in found[p].items():
            add(name, "squared distance", p, f["distance"] ** 2 / usual)
            add(name, "frozen heads", p, f["heads"])
        x, context, _ = whole(sets[p], run, lam)
        add(TOKEN, "frozen heads", p, sets[p].head_losses(run, np.arange(len(x)), context(x[:, None])[:, 0]))
    z = found["familiar"][NONE]["coordinates"].to(run.device)
    unit, geometry = usual ** 0.5, []
    for name, decoder in {**decoders, "Modulation, context given": modulated}.items():
        normal, slide = split_change(old, decoder, z)
        geometry.append({"condition": condition, "d": d, "update": name, "seconds": seconds.get(name, seconds[MODULATED]),
                         "slide": float(slide.pow(2).sum(1).mean().sqrt()) / unit, "normal_change": float(normal.pow(2).sum(1).mean().sqrt()) / unit,
                         "tilt_95": float(tilt(tangent(old, z), tangent(decoder, z)).quantile(0.95))})
    info["cosine_log_and_residual"] = float(torch.nn.functional.cosine_similarity(g.log, y - nearest(reference, manifold, y, solver).q).median())
    return rows, geometry, {"condition": condition, "d": d, "log_vectors": len(logs), **info}


# Conditions in sequence
def run_stream(run, u, limits):
    c, reference = u["real"]["stream"], run.reference("full_rate", "all")
    manifold, stride = reference.manifold(c["d"]), c["stride"]
    model = manifold.model

    def strided(episodes):
        v = hidden_states(run.extract, episodes, run.cfg["layer"])["full_rate"]
        rows = np.flatnonzero(v.step % stride == 0)
        return v.x[torch.as_tensor(rows)].to(run.device).double(), v.episode[rows]

    def starts(x):
        _, index = reference.neighbours(x, 1)
        return reference.starting_codes(manifold, x, index, 2)

    v = run.states["train"]["full_rate"]
    rows = np.flatnonzero(v.step % stride == 0)
    x_val, e_val = strided(run.val)
    motion = fit_transitions(manifold.codes[torch.as_tensor(rows, device=run.device)], v.episode[rows], nearest(reference, manifold, x_val, u["solver"]).z,
                             e_val, u["transitions"], run.checkpoint["seed"])
    x, e = strided(first_episodes(load_condition(run.cfg, run.base, "familiar", "cal"), 60))
    learner = Learner(model, (x, e, e), motion, u, manifold.zero, starts)
    alarm = float(np.quantile(numpy((x - nearest(reference, manifold, x, u["solver"]).q).pow(2).sum(1)), 0.95))
    bent, used, events, begin, total = {"Bend every regime, free codes": model, "Bend every regime, pinned codes": model}, {}, [], 0, time.time()
    stored = {name: load_condition(run.cfg, run.base, name, "support") for name in dict.fromkeys(b for b, _ in c["blocks"])}
    for i, (name, n) in enumerate(c["blocks"]):
        first = used.get(name, 0)
        used[name] = first + n
        if used[name] > len(stored[name]):
            raise SystemExit(f"the stream needs {used[name]} support episodes of {name}, there are {len(stored[name])}")
        x, e = strided(stored[name].subset(range(first, first + n)))
        for j in range(n):
            learner.observe(x[torch.as_tensor(e == j, device=x.device)], 10 ** 6 * (i + 1) + j)
        log = learner.log[begin:]
        events.append({"block": i, "regime": name, "episodes": n, "first_alarm": next((a["episode"] - begin for a in log if a["event"]), None),
                       "events": "; ".join(f"{a['episode'] - begin}: {a['event']}" for a in log if a["event"])})
        begin += n
        if i:
            at = torch.as_tensor(e < u["stream"]["buffer"], device=x.device)
            for rule in bent:
                bent[rule] = follow(bent[rule], x[at], e[e < u["stream"]["buffer"]], starts, manifold.codes[:: max(1, len(manifold.codes) // 2000)],
                                    alarm, manifold.zero, u, "free" in rule)
    results = []
    tests = {name: first_episodes(load_condition(run.cfg, run.base, name, "test"), limits["test"]) for name in stored}
    check_separate(training=run.train.scene_ids, stream=[s for v in stored.values() for s in v.scene_ids], test=[s for t in tests.values() for s in t.scene_ids])
    usual = learner.surfaces[0].noise
    for name, episodes in tests.items():
        s = Sample(run, episodes, limits["steps"], run.cfg["adaptation"]["horizon"], only_factor=name != "familiar")
        y, F_c, _ = whole(s, run, 0.0)
        z0 = nearest(reference, manifold, y, u["solver"]).z

        def add(rule, squared, q, decoded, share=np.nan):
            per = pd.DataFrame({"scene": s.scene, "squared distance": numpy(squared) / usual, "frozen heads": s.head_losses(run, np.arange(len(y)), F_c(q[:, None])[:, 0]),
                                "change of old codes": numpy((decoded - manifold.decoder(z0[:, None])[:, 0]).pow(2).sum(1)) / usual})
            for measure in per.columns[1:]:
                results.extend({"regime": name, "rule": rule, "measure": measure, "scene": k, "value": v, "context_used": share}
                               for k, v in per.groupby("scene")[measure].mean().items())

        q = manifold.decoder(z0[:, None])[:, 0]
        add("Frozen", (y - q).pow(2).sum(1), q, q)
        for rule, m in bent.items():
            fit = nearest(reference, changed(manifold, Everywhere(m.decode)), y, u["solver"])
            add(rule, fit.distance ** 2, fit.q, m.decode(z0))
        explained = learner.explain(y)
        pick = choose_contexts(numpy(torch.stack([cost for _, _, cost in explained], 1)), s.episode)
        points = torch.stack([(k.decoder if k.w is None else k.plus)(z[:, None])[:, 0] for k, (z, _, _) in zip(learner.surfaces, explained)], 1)
        decoded = torch.stack([k.decoder(z0[:, None])[:, 0] for k in learner.surfaces], 1)
        at = np.arange(len(y))
        add("Diagnose, then act (no labels)", torch.stack([sq for _, sq, _ in explained], 1)[at, pick], points[at, pick], decoded[at, pick], float((pick > 0).mean()))
    if c["motion_check"]:
        x, e = strided(tests["familiar"])
        back = np.concatenate([np.flatnonzero(e == k)[::-1] for k in np.unique(e)])
        fresh = Learner(model, learner.familiar, motion, u, manifold.zero, starts)
        for k in np.unique(e):
            fresh.observe(x[torch.as_tensor(back[e[back] == k].copy(), device=x.device)], int(k))
        events.append({"block": len(c["blocks"]), "regime": "familiar, played backwards", "episodes": len(np.unique(e)),
                       "first_alarm": next((a["episode"] for a in fresh.log if a["event"]), None), "events": "; ".join(f"{a['episode']}: {a['event']}" for a in fresh.log if a["event"])})
    return results, events, {"surfaces": [s.name for s in learner.surfaces], "motion_models": len(learner.motions), "minutes": round((time.time() - total) / 60, 1)}


# Motion along the manifold as a detector
def foretold(run, episodes, token):
    """(steps,) error of the relation changes that the frozen heads predicted horizon steps ago, known only now."""
    a, h = episodes.arrays["relations"], run.cfg["adaptation"]["horizon"]
    episode = np.repeat(np.arange(len(episodes)), episodes.lengths)
    rows, out = pairs(episode, h), np.full(len(episode), np.nan)
    nodes, mask = a.shape[1], torch.as_tensor(episodes.node_mask)
    weight = (mask[:, :, None] & mask[:, None] & ~torch.eye(nodes, dtype=torch.bool)).float()[..., None]
    for part in np.array_split(rows, max(1, len(rows) // 4096)):
        logits = run.decoders.heads["relation_change"](token[torch.as_tensor(part)].to(run.device)).cpu()
        logits = logits.reshape(len(part), len(run.decoders.horizons), *a.shape[1:])[:, run.decoders.horizons.index(h)]
        flips, w = torch.as_tensor((a[part + h] != a[part]).astype(np.float32)), weight[torch.as_tensor(episode[part])].expand(-1, -1, -1, a.shape[3])
        each = torch.nn.functional.binary_cross_entropy_with_logits(logits, flips, reduction="none") * w
        out[part + h] = (each.flatten(1).sum(1) / w.flatten(1).sum(1)).numpy()
    return out


def settle(scores, starts, width):
    """Mean over the last `width` steps of the same episode. Steps without a score yet take the first one that exists."""
    out = np.empty(len(scores))
    for s, e in zip(starts[:-1], starts[1:]):
        x = pd.Series(scores[s:e]).bfill().fillna(0.0)
        out[s:e] = x.rolling(width, min_periods=1).mean()
    return out


def run_motion(run, u, limits):
    m, reference = u["real"]["motion"], run.reference("full_rate", "all")
    manifold, train = reference.manifold(m["d"]), run.states["train"]["full_rate"]
    val = run.states["val"]["full_rate"]
    motion = fit_transitions(manifold.codes, train.episode, nearest(reference, manifold, val.x.to(run.device).double(), u["solver"]).z, val.episode, m, run.checkpoint["seed"])
    names, rows = scored_conditions(run.cfg, run.base), []
    sets = {("familiar", "cal"): load_condition(run.cfg, run.base, "familiar", "cal")}
    sets.update({(c, "test"): first_episodes(load_condition(run.cfg, run.base, c, "test"), None if limits["score"] is None else limits["score"] * (3 if c == "familiar" else 1))
                 for c in names if c != "familiar_shifted"})
    window = int(np.median(sets["familiar", "cal"].lengths))
    for (condition, split), episodes in sets.items():
        found = run.extract(episodes, spaces=(f"layer{run.cfg['layer']}", "full_memory"))
        v = found[f"layer{run.cfg['layer']}"]
        x = v.x.to(run.device).double()
        fit, starts = nearest(reference, manifold, x, u["solver"]), episodes.starts
        near = np.concatenate([numpy(reference.neighbours(y, 1)[0][:, 0]) for y in x.split(2048)])
        scores = {"distance": numpy(fit.distance), "nn": near, "motion": settle(motion.surprise(fit.z, v.episode), starts, m["smooth"]),
                  "foretold": settle(foretold(run, episodes, found["full_memory"].x), starts, m["smooth"])}
        versions = [(condition, scores)]
        if condition == "familiar" and split == "test":
            back = np.concatenate([np.arange(s, e)[::-1] for s, e in zip(starts[:-1], starts[1:])])
            versions.append(("familiar, played backwards", {"distance": scores["distance"][back], "nn": near[back],
                                                            "motion": settle(motion.surprise(fit.z[torch.as_tensor(back.copy(), device=run.device)], v.episode), starts, m["smooth"])}))
        clock = np.concatenate([np.arange(n) for n in episodes.lengths])
        for name, by_method in versions:
            for method, s in by_method.items():
                early = np.maximum.reduceat(np.where(clock < window, s, -np.inf), starts[:-1])
                rows.append(pd.DataFrame({"condition": name, "split": split, "episode": np.arange(len(episodes)), "scene": episodes.scene_ids,
                                          "method": method, "max": episode_scores(s, starts)[0]["max"], "window": early}))
    return pd.concat(rows)


# One tokenizer
def evaluate(cfg, base, u, checkpoint, budget, out, device, parts):
    limits, run = u["real"]["budgets"][budget], Run(cfg, base, checkpoint, device)
    out.mkdir(parents=True, exist_ok=True)
    begin, done = time.time(), {}
    write = lambda name, rows: pd.DataFrame(rows).to_csv(out / name, index=False, float_format="%.6g")
    say = lambda text: print(f"    {text}, {time.time() - begin:.0f} s", flush=True)
    if "diagnose" in parts:
        write("diagnosis.csv", [row for d in limits["d"] for row in diagnose_conditions(run, u, d, limits)])
        say("diagnosis")
    if "adapt" in parts:
        results, geometry, infos = [], [], []
        for d in limits["d"]:
            for condition in limits["conditions"] or cfg["adaptation"]["conditions"]:
                rows, shape, info = run_condition(run, u, condition, d, limits)
                results, geometry, infos = results + rows, geometry + shape, infos + [info]
                write("updates.csv.gz", results), write("geometry.csv", geometry), write("update_info.csv", infos)
                say(f"{condition}, d = {d}")
    if "stream" in parts:
        results, events, done["stream"] = run_stream(run, u, limits)
        write("stream.csv", results), write("stream_events.csv", events)
        say(f"stream {done['stream']}")
    if "motion" in parts:
        write("motion.csv.gz", run_motion(run, u, limits))
        say("motion")
    if checksum(checkpoint) != run.before:
        raise RuntimeError(f"{checkpoint} changed during the evaluation")
    (out / "run.json").write_text(json.dumps({
        "evidence": "real", "data": "recorded MuJoCo episodes", "checkpoint": str(checkpoint), "checkpoint_sha256": run.before,
        "tokenizer_epochs": len(run.checkpoint.get("history", [])), "budget": {budget: limits}, "parts": parts, "lambdas": run.lambdas["full_rate", "all"],
        "manifolds": {d: m.report for d, m in run.reference("full_rate", "all").manifolds.items()}, "config": {k: v for k, v in u.items() if k != "testbed"},
        "minutes": round((time.time() - begin) / 60, 1), **done}, indent=1))


# Tables over tokenizers
def bootstrap(values, draws):
    return np.percentile(values[draws].mean(1), [2.5, 97.5])


def differences(table, keys, label, references, value="value"):
    """Mean of every (label, measure) and its paired difference to reference rows, with intervals over scenes."""
    rows = []
    for key, g in table.groupby(keys, sort=False):
        wide = g.groupby([label, "scene"], sort=False)[value].mean().unstack("scene")
        draws = np.random.default_rng(0).integers(0, wide.shape[1], (1000, wide.shape[1]))
        for name, v in wide.iterrows():
            row = {**dict(zip(keys, key)), label: name, "value": v.mean(), "scenes": len(v)}
            for title, other in references.items():
                if other in wide.index and other != name:
                    gap = (v - wide.loc[other]).to_numpy()
                    row[title], (row[title + "_low"], row[title + "_high"]) = gap.mean(), bootstrap(gap, draws)
            rows.append(row)
    return pd.DataFrame(rows)


def brackets(r, title, digits=3):
    return "" if title not in r or pd.isna(r[title]) else f"{r[title]:+.{digits}f} [{r[title + '_low']:+.{digits}f}, {r[title + '_high']:+.{digits}f}]"


def summarize(cfg, base, out, current):
    finished = lambda name: any((p.parent / name).exists() for p in out.glob("*/run.json"))
    with pd.option_context("display.width", 260, "display.max_columns", 40, "display.max_rows", 300, "display.max_colwidth", 120):
        if finished("diagnosis.csv"):
            t = load_runs(out, "diagnosis.csv")
            g = t.groupby(["d", "condition"], sort=False)
            table = g[["tau", "p_tau", "rho_q", "rho_qc", "left_q", "left_qc", "directions", "distance", "reach", "beyond_reach"]].mean()
            table["verdicts"] = g.verdict.agg(lambda v: ", ".join(f"{a} {n}" for a, n in v.value_counts().items()))
            table.to_csv(out / "diagnosis_table.csv", float_format="%.4g")
            print(f"\nDiagnosis of the support episodes, {t.run.nunique()} tokenizer(s). \"planted\" is a synthetic change of real familiar states\n"
                  f"{table.round(3).to_string()}")
        if finished("updates.csv.gz"):
            t = load_runs(out, "updates.csv.gz")
            if finished("diagnosis.csv"):
                verdict = load_runs(out, "diagnosis.csv").set_index(["run", "d", "condition"]).verdict
                key = pd.MultiIndex.from_frame(t[["run", "d", "condition"]])
                act = pd.Series(verdict.reindex(key).to_numpy(), index=t.index).map(ACTION)
                t = pd.concat([t, t[t["update"] == act].assign(update=CHOSEN)])
            table = differences(t, ["d", "condition", "test", "measure"], "update", {"minus_none": NONE, "minus_current": CURRENT, "minus_token": TOKEN})
            table.to_csv(out / "updates_table.csv", index=False, float_format="%.4f")
            shape = load_runs(out, "geometry.csv").groupby(["d", "condition", "update"], sort=False)[["slide", "normal_change", "tilt_95", "seconds"]].mean()
            shape.to_csv(out / "geometry_table.csv", float_format="%.4g")
            for (d, condition), g in table.groupby(["d", "condition"], sort=False):
                lines = {}
                for r in g.to_dict("records"):
                    row = lines.setdefault(r["update"], {})
                    short = {"squared distance": "distance^2", "frozen heads": "heads", "readout of the old codes": "old readout", "readout, trained again": "readout"}[r["measure"]]
                    row[f"{r['test']}: {short}"] = f"{r['value']:.3f}"
                    if r["test"] == "new" and short in ("readout", "heads"):
                        row[f"{short}, minus current"] = brackets(r, "minus_current")
                        if short == "readout":
                            row["readout, minus token"] = brackets(r, "minus_token")
                    if r["test"] == "familiar" and short == "heads":
                        row["familiar heads, minus none"] = brackets(r, "minus_none")
                print(f"\n{condition}, d = {d}: lower is better, distances relative to familiar validation states\n{pd.DataFrame.from_dict(lines, orient='index').fillna('').to_string()}")
                print(shape.loc[d, condition].round(2).to_string())
            print(load_runs(out, "update_info.csv").groupby(["d", "condition"], sort=False).mean(numeric_only=True).round(3).to_string())
        if finished("stream.csv"):
            t = load_runs(out, "stream.csv")
            table = differences(t, ["regime", "measure"], "rule", {"minus_frozen": "Frozen"})
            table.to_csv(out / "stream_table.csv", index=False, float_format="%.4f")
            wide = table.assign(text=[f"{v:.3f}" for v in table.value]).pivot(index=["measure", "rule"], columns="regime", values="text")
            print(f"\nAfter the whole stream, tested on other scenes of every regime\n{wide.to_string()}")
            print(load_runs(out, "stream_events.csv")[["run", "block", "regime", "episodes", "first_alarm", "events"]].to_string(index=False))
        if finished("motion.csv.gz"):
            motion_tables(cfg, base, out, current)


def motion_tables(cfg, base, out, current):
    """AUROC of the motion scores next to distances, and next to the geodesic of the current experiment if it was run."""
    t, extra = load_runs(out, "motion.csv.gz"), []
    for run in t.run.unique():
        path = current / run / "episodes.csv"
        if path.exists():
            e = pd.read_csv(path)
            e = e[(e.states == "full_rate") & (e.method == "geodesic@balanced") & (e.condition != "familiar_shifted")]
            extra += [e[e.setting == s].assign(run=run, method=f"geodesic ({s})", window=np.nan) for s in e.setting.unique()]
    if extra:
        have = t[["run", "condition", "split", "episode"]].drop_duplicates()
        t = pd.concat([t, pd.concat(extra)[list(t.columns)].merge(have, on=list(have.columns))])
    for (run, method), g in t.groupby(["run", "method"]):
        cal = g[g.split == "cal"]["max"]
        t.loc[(t.run == run) & (t.method == method), "p"] = p_values(cal, g["max"]) if len(cal) else np.nan
    both = t[t.method.isin(["distance", "motion"])].pivot_table(index=["run", "condition", "split", "episode", "scene"], columns="method", values="p").dropna().reset_index()
    # alarms by Bonferroni, ranking by the product of the p-values
    both["max"], both["window"], both["p"] = -np.log(both.distance) - np.log(both.motion), np.nan, np.minimum(1, 2 * np.minimum(both.distance, both.motion))
    t = pd.concat([t, both.assign(method="distance and motion")[list(t.columns)]])
    t = t[t.split == "test"]
    plain = [c for c in dict.fromkeys(t.condition) if "backwards" not in c]
    sides = {"false alarms (familiar)": (["familiar"], ["familiar"]), **groups(cfg, base, plain), "familiar, played backwards": (["familiar, played backwards"], ["familiar"])}
    rows = []
    for name, (novel, usual) in sides.items():
        base_wins = None
        for method in ("distance", "nn", "motion", "foretold", "distance and motion", "geodesic (declared)", "geodesic (tuned)"):
            g = t[t.method == method]
            runs = [r for _, r in g.groupby("run") if set(novel + usual) <= set(r.condition)]
            if not runs:
                continue
            a, b = ([r[r.condition.isin(side)].sort_values(["condition", "episode"]) for r in runs] for side in (novel, usual))
            if len({len(x) for x in a}) > 1 or len({len(x) for x in b}) > 1:
                continue
            score = lambda column: np.mean([wins(x[column], y[column]) for x, y in zip(a, b)], axis=0)
            weights, w = scene_draws(a[0].scene, b[0].scene, 500), score("max")
            low, high = interval(w, *weights)
            row = {"comparison": name, "method": method, "auroc": w.mean(), "low": low, "high": high, "flagged": np.mean([(x.p <= 0.05).mean() for x in a]),
                   "equal_time": score("window").mean() if a[0].window.notna().all() else np.nan, "episodes": len(a[0]), "tokenizers": len(runs)}
            if method == "distance":
                base_wins = w
            elif base_wins is not None and base_wins.shape == w.shape:
                row["minus_distance"], (row["minus_distance_low"], row["minus_distance_high"]) = (w - base_wins).mean(), interval(w - base_wins, *weights)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "motion_table.csv", index=False, float_format="%.4f")
    for column in ("auroc", "equal_time", "flagged"):
        wide = table.pivot(index="comparison", columns="method", values=column).reindex(index=list(sides))[list(dict.fromkeys(table.method))]
        print(f"\nMotion along the manifold, {column}\n{wide.round(2).to_string()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/manifold_updates.yaml")
    ap.add_argument("--budget", default="small", help="small or full")
    ap.add_argument("--parts", nargs="*", default=["diagnose", "adapt", "stream", "motion"], choices=["diagnose", "adapt", "stream", "motion"])
    ap.add_argument("--checkpoints", help="folder with tokenizer_seed*.pt; default: the one of the memory-novelty config")
    ap.add_argument("--runs", nargs="*", help="checkpoint names; default: every trained tokenizer")
    ap.add_argument("--out", help="default: the results folder of the config")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg, base, u = settings(args.config)
    out = Path(args.out or u["paths"]["results"]) / args.budget
    if not args.summarize:
        folder = Path(args.checkpoints or base["paths"]["checkpoints"])
        runs = args.runs or sorted(p.stem for p in folder.glob("tokenizer_seed*.pt"))
        if not runs:
            raise SystemExit(f"no tokenizer in {folder}; run: python train_memory_tokenizer.py")
        for name in runs:
            print(name, flush=True)
            evaluate(cfg, base, u, folder / f"{name}.pt", args.budget, out / name, args.device, args.parts)
    summarize(cfg, base, out, Path(cfg["paths"]["results"]) / args.budget)


if __name__ == "__main__":
    main()
