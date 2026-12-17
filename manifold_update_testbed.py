"""
Synthetic tests of three ways to change a manifold: bend it, modulate it, or add a coordinate

    python manifold_update_testbed.py                     # all parts, five seeds (under an hour on a laptop CPU)
    python manifold_update_testbed.py --part roll --seeds 10
    python manifold_update_testbed.py --summarize

    roll      a Swiss-roll decoder whose world changes inside a box of codes: diagnosis and all update rules
    growth    one new factor in 64 dimensions, whose direction turns along the manifold
    stream    regimes in sequence in 64 dimensions, without labels, including one that only changes the motion

The true surface is known here, so "meaning" can be measured: the distance between where a code decodes and where it
should decode now. Everything is synthetic. The recorded episodes are the job of update_manifold.py.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from geodesics.contexts import Learner, Surface, follow
from geodesics.diagnosis import Displaced, diagnose, local_reach, neighbours, predicted
from geodesics.manifold import SmoothAutoencoder, fit_manifold
from geodesics.metric import Everywhere, PullbackMetric
from geodesics.normal_bundle import ExpandedDecoder, fit_directions, learn_basis
from geodesics.solver import nearest_fit, orthonormal, tangent
from geodesics.transitions import fit_transitions
from geodesics.updates import Reweighted, linear_step, projector, retrain, split_change, tilt, update

double = torch.float64
ZERO = 1e-9
rms = lambda v: float(v.pow(2).sum(-1).mean().sqrt())


# The Swiss roll
LOW, HIGH = torch.tensor([-0.4, -0.6], dtype=double), torch.tensor([0.4, 0.6], dtype=double)


def roll(z):
    """Codes in [-1, 1]^2 -> (points, outward unit normals). Neighbouring sheets are 0.63 apart, so the reach is 0.31."""
    t = 3 * math.pi + 1.5 * math.pi * z[:, 0]
    r = 0.1 * t
    n = torch.stack([0.1 * t.sin() + r * t.cos(), 0 * t, r * t.sin() - 0.1 * t.cos()], 1)
    return torch.stack([r * t.cos(), z[:, 1], r * t.sin()], 1), n / n.norm(dim=1, keepdim=True)


def bump(z, height):
    u = (z - LOW) / (HIGH - LOW)
    inside = ((u > 0) & (u < 1)).all(1)
    return height * torch.where(inside, (torch.sin(math.pi * u) ** 2).prod(1), torch.zeros_like(u[:, 0]))


def fit_roll(cfg, seed):
    """An autoencoder of the familiar roll with known codes, as if a pretrained model had them."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    z = 2 * torch.rand(cfg["train"], 2, generator=g, dtype=double) - 1
    x = roll(z)[0] + cfg["sigma"] * torch.randn(len(z), 3, generator=g, dtype=double)
    model = SmoothAutoencoder(3, 2, cfg["hidden"]).double()
    model.mean.copy_(x.mean(0)), model.scale.copy_((x - x.mean(0)).pow(2).sum(1).mean().sqrt())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["steps"])
    for _ in range(cfg["steps"]):
        i = torch.randint(0, len(z), (512,), generator=g)
        loss = (model.decode(z[i]) - x[i]).pow(2).sum(1).mean() / model.scale ** 2 + (model.encode(x[i]) - z[i]).pow(2).sum(1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval().requires_grad_(False), z, x


def run_roll(cfg, seed):
    c, u = cfg["testbed"]["roll"], cfg["update"]
    model, codes, states = fit_roll(c, seed)
    old, g = Reweighted(model, Reweighted.start(model)), torch.Generator().manual_seed(1000 + seed)
    noise = lambda n: c["sigma"] * torch.randn(n, 3, generator=g, dtype=double)
    inbox = lambda n: LOW + (HIGH - LOW) * torch.rand(n, 2, generator=g, dtype=double)
    fit = lambda decoder, x, z: nearest_fit(decoder, x, z if z.dim() == 3 else z[:, None], ZERO)
    n, cloud = c["new"], old(codes[:4000, None])[:, 0]
    z_fam = inbox(n)
    x_fam = roll(z_fam)[0] + noise(n)
    f = fit(old, x_fam, z_fam)
    familiar = Displaced(x_fam - f.q, f.z, np.arange(n), None)
    z_new, z_eval, z_test, everywhere = inbox(n), inbox(2000), inbox(1000), 2 * torch.rand(4000, 2, generator=g, dtype=double) - 1
    margin = lambda z: ((z < LOW - 0.05) | (z > HIGH + 0.05)).any(1)
    outside, anchors = everywhere[margin(everywhere)], codes[margin(codes)][:800]
    late, late_test = np.arange(n) >= n // 2, np.arange(1000) >= 500
    sign = lambda late: torch.as_tensor(np.where(late, -1.0, 1.0))
    offsets = {"noise only": (0 * sign(late), 0 * sign(late_test)), "smooth bump": (bump(z_new, c["bump"]), bump(z_test, c["bump"])),
               "random offset": tuple(c["offset"] * torch.randn(m, generator=g, dtype=double) for m in (n, 1000)),
               "bump, then its opposite": (sign(late) * bump(z_new, c["bump"]), sign(late_test) * bump(z_test, c["bump"]))}
    place = lambda z, s: roll(z)[0] + s[:, None] * roll(z)[1]
    diagnoses, rows = [], []
    for regime, (s, s_test) in offsets.items():
        x, x_test = place(z_new, s) + noise(n), place(z_test, s_test) + noise(1000)
        f = fit(old, x, z_new)
        data = Displaced(x - f.q, f.z, np.arange(n) + n, late.astype(int))
        diagnoses.append({"seed": seed, "regime": regime, "reach": float(local_reach(old, f.z[:300], cloud).median()),
                          "encoder_gap": rms(model.encode(x) - f.z), "encoder_gap_familiar": rms(model.encode(x_fam) - familiar.z),
                          **diagnose(data, familiar, old, cfg["diagnosis"])})
        if regime == "noise only":
            continue
        smooth = f.q + predicted(data, neighbours(data, data, cfg["diagnosis"]["k"]))
        truth = place(z_eval, bump(z_eval, c["bump"]) if regime == "smooth bump" else 0 * z_eval[:, 0])

        def report(name, new, seconds=0.0, held=None):
            """held: distances of test points when the rule is more than one surface."""
            if held is None:
                start = torch.stack([z_test, fit(old, x_test, z_test).z], 1)
                held = fit(new, x_test, start).distance
            normal, slide = split_change(old, new, z_eval)
            rows.append({"seed": seed, "regime": regime, "update": name, "set": float(held.pow(2).mean().sqrt()),
                         "meaning": float("nan") if "then" in regime else rms(new(z_eval[:, None])[:, 0] - truth), "slide": rms(slide), "moved": rms(normal),
                         "drift": rms((new(outside[:, None]) - old(outside[:, None]))[:, 0]),
                         "old_set": rms(x_fam - fit(new, x_fam, z_fam).q), "tilt_95": float(tilt(tangent(old, z_eval), tangent(new, z_eval)).quantile(0.95)),
                         "seconds": seconds})

        def timed(name, make):
            begin = time.time()
            report(name, make(), time.time() - begin)

        report("No update", old)
        free = lambda family, **kw: lambda: update(model, family, f.z, x, u, free=True, **kw)
        pinned = lambda family, cfg=u, **kw: lambda: update(model, family, f.z, smooth, cfg, **kw)
        timed("Free codes + anchors", free("weights", anchors=anchors))
        timed("Pinned codes + anchors", pinned("weights", anchors=anchors))
        timed("Modulation, pinned + anchors", pinned("modulation", anchors=anchors))
        if regime == "smooth bump":
            timed("Free codes", free("weights"))
            timed("Pinned codes", pinned("weights"))
            timed("Pinned codes + anchors, no shell term", pinned("weights", {**u, "shell": 0.0}, anchors=anchors))
            timed("Pinned, one linear step", lambda: linear_step(model, "weights", f.z, smooth - f.q, cfg["linear"], anchors)[0])
            timed("Modulation, free codes + anchors", free("modulation", anchors=anchors))
            replay = states[margin(codes)][:800]
            for name, joint in (("Autoencoder, encoder frozen", False), ("Autoencoder, both trained", True)):
                timed(name, lambda: Everywhere(retrain(model, x, replay, u, joint).decode))
        if regime == "random offset":
            w = learn_basis(data.v, 1)
            plus = Surface(old, 2, w).explain(x_test, z_test[:, None], ZERO, cfg["solver"])[1].sqrt()
            report("New coordinate", old, held=plus)
        if "then" in regime:
            two = [update(model, "modulation", f.z[at], f.q[at] + predicted(part, neighbours(part, part, cfg["diagnosis"]["k"])), u, anchors=anchors)
                   for at, part in ((at, Displaced(data.v[at], data.z[at], data.scene[at], None)) for at in (~late, late))]
            report("Two contexts, given", old, held=torch.cat([fit(d, x_test[at], z_test[at]).distance for d, at in zip(two, (~late_test, late_test))]))
    return {"diagnosis": diagnoses, "updates": rows}


# A world in many dimensions
class World:
    """x(z) in R^dim with random low-frequency coordinates. Regimes bend it, add a factor, or change only the motion.

    Codes move on a noisy ring. "reversed" runs the ring the other way: the same states, equally often, another order.
    """

    def __init__(self, cfg, seed):
        g, dim = torch.Generator().manual_seed(seed), cfg["dim"]
        draw = lambda: (1.5 * torch.randn(dim, 2, generator=g, dtype=double), 2 * math.pi * torch.rand(dim, generator=g, dtype=double))
        self.dim, self.sigma, self.size, self.gain = dim, cfg["sigma"], cfg["size"], math.sqrt(2 / dim)
        self.surface, self.fields = draw(), [draw(), draw()]
        self.noise = self.sigma * math.sqrt(dim - 2)        # RMS distance of a familiar state to the true surface

    def normal(self, z, which):
        (w, p), (wf, pf) = self.surface, self.fields[which]
        jacobian = self.gain * torch.cos(z @ w.T + p)[:, :, None] * w
        v = torch.sin(z @ wf.T + pf)
        v = v - (projector(jacobian) @ v[:, :, None])[:, :, 0]
        return v / v.norm(dim=1, keepdim=True)

    def clean(self, z, regime, factor=None):
        x = self.gain * torch.sin(z @ self.surface[0].T + self.surface[1])
        if regime in ("bend", "opposite"):
            x = x + {"bend": 1, "opposite": -1}[regime] * self.size * torch.sigmoid(6 * z[:, :1]) * self.normal(z, 0)
        return x + factor[:, None] * self.normal(z, 1) if regime == "factor" else x

    def episodes(self, regime, n, seed, length=40):
        """(codes, states, episode index), stored back to back."""
        rng, z = np.random.default_rng(seed), np.empty((n, length, 2))
        angle, radius = rng.uniform(0, 2 * np.pi, n), 0.65 + 0.15 * rng.standard_normal(n)
        for t in range(length):
            z[:, t] = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
            angle = angle + (-0.2 if regime == "reversed" else 0.2) + 0.1 * rng.standard_normal(n)
            radius = radius + 0.1 * (0.65 - radius) + 0.065 * rng.standard_normal(n)
        z = torch.as_tensor(z.reshape(-1, 2))
        x = self.clean(z, regime, torch.as_tensor(self.size * rng.standard_normal(len(z))))
        return z, x + self.sigma * torch.as_tensor(rng.standard_normal((len(z), self.dim))), np.repeat(np.arange(n), length)


def fit_world(cfg, seed):
    c = cfg["testbed"]["world"]
    world = World(c, seed)
    (_, x, e), (_, x_val, e_val) = (world.episodes("familiar", n, 10 * seed + i) for i, n in ((1, 200), (2, 40)))
    manifold = fit_manifold(x, x_val, 2, {"hidden": c["hidden"], "batch": 1024, "steps": c["steps"], "lr": 2e-3}, seed)
    motion = fit_transitions(manifold.codes, e, manifold.encode(x_val), e_val, cfg["testbed"]["transitions"], seed)
    return world, manifold, motion


def run_growth(cfg, seed):
    """One new factor: how much of it do different new coordinates catch on other episodes? 1 is the noise floor."""
    world, m, _ = fit_world(cfg, seed)
    foot = lambda x: nearest_fit(m.decoder, x, m.encode(x)[:, None], m.zero)
    (_, x, e), (_, x_test, _) = (world.episodes("factor", n, 10 * seed + i) for i, n in ((3, 12), (4, 20)))
    f, test, rows = foot(x), foot(x_test), []
    logs, left = x - f.q, x_test - test.q
    flat = PullbackMetric(Everywhere(lambda h: h), 0.0)

    def report(name, w, k):
        eta, frame = ExpandedDecoder(m.decoder, flat, w, 2).coordinates(test.z, left)
        rest = left - (frame.basis @ eta[:, :, None])[:, :, 0]
        rows.append({"seed": seed, "new_coordinates": name, "k": k, "set": rms(rest) / (world.sigma * math.sqrt(world.dim - 2 - k))})

    rows.append({"seed": seed, "new_coordinates": "none", "k": 0, "set": rms(left) / world.noise})
    for k in (1, 2, 4, 8, 16):
        report("shared directions", learn_basis(logs, k), k)
    report("direction varies with the code", fit_directions(m.decoder, f.z, logs, e, 1, cfg["directions"], seed), 1)
    return {"growth": rows}


def run_stream(cfg, seed):
    """The learner without labels, against fixed rules that are told where every regime begins."""
    world, m, motion = fit_world(cfg, seed)
    model, blocks = m.model, cfg["testbed"]["blocks"]
    _, x, e = world.episodes("familiar", 60, 10 * seed + 3)
    learner = Learner(model, (x, e, e), motion, cfg, m.zero)
    foot = lambda decoder, x: nearest_fit(decoder, x, model.encode(x)[:, None], m.zero)
    base = learner.surfaces[0]
    alarm = float(np.quantile((x - foot(base.decoder, x).q).pow(2).sum(1), 0.95))
    state = {"Frozen": base.decoder, "Free codes, every regime": model, "Pinned codes, every regime": model}
    logs, events, begin = [], [], 0
    for i, (regime, n) in enumerate(blocks):
        _, x, e = world.episodes(regime, n, 1000 * seed + i)
        for j in range(n):
            learner.observe(x[e == j], 10 ** 6 * (i + 1) + j)
        log = learner.log[begin:]
        first = next((a["episode"] - begin for a in log if a["event"]), None)
        events.append({"seed": seed, "block": i, "regime": regime, "episodes": n, "first_alarm": first,
                       "events": "; ".join(f"{a['episode'] - begin}: {a['event']}" for a in log if a["event"])})
        begin += n
        if not i:
            continue
        x, e = x[e < cfg["stream"]["buffer"]], e[e < cfg["stream"]["buffer"]]
        for name in ("Free codes, every regime", "Pinned codes, every regime"):
            state[name] = follow(state[name], x, e, lambda h: model.encode(h)[:, None], m.codes[::10], alarm, m.zero, cfg, "Free" in name)
        f = foot(base.decoder, x)
        logs.append(x - f.q)
    state = {k: v if isinstance(v, Reweighted) else Everywhere(v.decode) for k, v in state.items()}
    shared = Surface(base.decoder, 2, orthonormal(torch.cat([learn_basis(v, 1) for v in logs], 1)))
    rows, regimes = [], list(dict.fromkeys(r for r, _ in blocks))
    for regime in regimes:
        z, x, e = world.episodes(regime, 20, 10 * seed + 9)
        truth = None if regime == "factor" else world.clean(z, regime)
        # codes of the true surface are known up to the autoencoder's own coordinates: follow the familiar footpoint of z
        codes = foot(base.decoder, world.clean(z, "familiar")).z

        def add(name, squared, found, decoded):
            rows.append({"seed": seed, "rule": name, "regime": regime, "set": math.sqrt(float(squared.mean())) / world.noise,
                         "meaning": float("nan") if truth is None else rms(decoded - truth) / world.noise,
                         "old_motion_model": float(motion.surprise(found, e).mean())})
        for name, decoder in state.items():
            f = foot(decoder, x)
            add(name, (x - f.q).pow(2).sum(1), f.z, decoder(codes[:, None])[:, 0])
        found, squared = shared.explain(x, model.encode(x)[:, None], m.zero, cfg["solver"])
        add("One shared direction per regime", squared, found[:, :2], base.decoder(codes[:, None])[:, 0])
        pick, found, squared = learner.infer(x, e)
        add("Diagnose, then act (no labels)", squared, found, torch.stack([s.decoder(codes[:, None])[:, 0] for s in learner.surfaces], 1)[range(len(x)), pick])
    switch = blocks[0][1] + blocks[1][1]
    events.append({"seed": seed, "block": len(blocks), "regime": "summary", "episodes": begin,
                   "events": f"surfaces: {[s.name for s in learner.surfaces]}; motion models: {len(learner.motions)}; "
                             f"distance to the familiar surface only, alarms per episode before and after bend -> opposite: "
                             f"{np.mean([a['frozen_alarm'] for a in learner.log[switch - 10:switch]]):.2f}, {np.mean([a['frozen_alarm'] for a in learner.log[switch:switch + 10]]):.2f}"})
    return {"stream": rows, "events": events}


PARTS = {"roll": run_roll, "growth": run_growth, "stream": run_stream}


def summarize(out):
    """Means over seeds, with the standard deviation between seeds in brackets."""
    show = lambda v, digits: "" if v.isna().all() else f"{v.mean():.{digits}f}" + (f" ({v.std():.{digits}f})" if len(v) > 1 else "")

    def table(name, keys, columns, digits):
        path = out / f"{name}.csv"
        if path.exists():
            t = pd.read_csv(path)
            g = t.groupby(keys, sort=False)[columns].agg(lambda v: show(v, digits))
            g.to_csv(out / f"{name}_table.csv")
            print(f"\n{name}, {t.seed.nunique()} seeds\n{g.to_string()}")
            return t

    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 200):
        t = table("diagnosis", ["regime"], ["tau", "rho_q", "rho_qc", "left_q", "left_qc", "directions", "reach", "encoder_gap", "encoder_gap_familiar"], 2)
        if t is not None:
            print(t.groupby("regime", sort=False).verdict.agg(lambda v: ", ".join(f"{a} {n}/{len(v)}" for a, n in v.value_counts().items())).to_string())
        table("updates", ["regime", "update"], ["set", "meaning", "slide", "moved", "drift", "old_set"], 4)
        table("growth", ["new_coordinates", "k"], ["set"], 3)
        t = table("stream", ["rule", "regime"], ["set", "meaning", "old_motion_model"], 2)
        if (out / "events.csv").exists():
            print(pd.read_csv(out / "events.csv")[["seed", "regime", "first_alarm", "events"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/manifold_updates.yaml")
    ap.add_argument("--part", nargs="*", choices=list(PARTS), default=list(PARTS))
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--out", help="default: <results folder>/testbed")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out = Path(args.out or Path(cfg["paths"]["results"]) / "testbed")
    out.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        for part in args.part:
            found = {}
            for seed in args.seeds or cfg["testbed"]["seeds"]:
                begin = time.time()
                for name, rows in PARTS[part](cfg, seed).items():
                    found.setdefault(name, []).extend(rows)
                    pd.DataFrame(found[name]).to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
                print(f"{part}, seed {seed}: {time.time() - begin:.0f} s", flush=True)
    summarize(out)


if __name__ == "__main__":
    main()
