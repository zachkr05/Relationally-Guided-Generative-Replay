"""Why does generated replay protect old memories less than stored replay?

Compares the replayed (generated) memories of the old training scenes with the stored ones, the
way the diffusion model sees them, and shows where each updated model changed what it predicts:

    python diagnose_replay.py --base checkpoint/diffusion/best.pt \
        --replay checkpoint/swapped_generative_2000_s0/replay.pt \
        --updated checkpoint/swapped_generative_2000_s0/last.pt checkpoint/swapped_real_2000_s0/last.pt

It prints
  1. how replayed memories differ from stored ones: spread of token values, step-to-step change,
     whether each stored memory's (scene, length) was replayed at all, and how close the nearest
     replayed memory of the same scene is;
  2. per noise level: how well a linear probe tells noised replayed memories from noised stored
     ones (0.5 = the same to the model, 1.0 = always told apart), the pre-update model's
     denoising loss on each, and from these an estimate of the sampling noise left in the
     replayed memories;
  3. per updated model and noise level: how far its prediction moved from the pre-update model's
     (mean squared change in v) on stored, held-out and replayed memories.
Nothing is trained or changed. The numbers are also written to diagnosis.json next to --replay.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from sample_memories import load_diffusion_checkpoint
from train_continual import episode_losses, scenes_of
from train_diffusion import VAL_T


def features(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-memory summary of tokens x (B, K, D): mean, spread and step-to-step change -> (B, 3D)."""
    m = mask.unsqueeze(-1).float()                                              # (B, K, 1)
    n = m.sum(1).clamp_min(1)                                                   # (B, 1)
    mean = (x * m).sum(1) / n                                                   # (B, D)
    std = ((((x - mean.unsqueeze(1)) ** 2) * m).sum(1) / n).sqrt()
    pair = m[:, 1:] * m[:, :-1]                                                 # both neighbours valid
    step = ((((x[:, 1:] - x[:, :-1]) ** 2) * pair).sum(1) / pair.sum(1).clamp_min(1)).sqrt()
    return torch.cat([mean, std, step], 1)


def auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """P(a positive scores above a negative), from ranks."""
    order = torch.cat([pos, neg]).argsort()
    ranks = torch.empty(len(order), device=order.device)
    ranks[order] = torch.arange(1, len(order) + 1, dtype=torch.float, device=order.device)
    return ((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))).item()


def probe(stored: torch.Tensor, replayed: torch.Tensor, fit_s: torch.Tensor, fit_r: torch.Tensor) -> float:
    """Logistic regression telling replayed (N, F) from stored (M, F) features; fitted on the rows
    marked by fit_s / fit_r (half of the scenes) and scored by AUROC on the other scenes."""
    x = torch.cat([stored, replayed]).double()
    y = torch.cat([torch.zeros(len(stored)), torch.ones(len(replayed))]).double().to(x.device)
    fit = torch.cat([fit_s, fit_r])
    x = (x - x[fit].mean(0)) / x[fit].std(0).clamp_min(1e-6)
    w = torch.zeros(x.shape[1] + 1, dtype=torch.double, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = x[fit] @ w[:-1] + w[-1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[fit]) + 1e-3 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    score = (x[~fit] @ w[:-1] + w[-1]).detach()
    return auroc(score[y[~fit] == 1], score[y[~fit] == 0])


@torch.no_grad()
def prediction_change(base, updated, x0: torch.Tensor, mask: torch.Tensor, cond_in: tuple, seed: int,
                      batch: int = 64) -> list:
    """Mean squared change in the predicted v between two models at each VAL_T noise level, on the
    same noised memories x0 (B, K, D)."""
    gen = torch.Generator().manual_seed(seed)
    total = torch.zeros(len(VAL_T))
    for s in range(0, len(x0), batch):
        xb, mb = x0[s:s + batch], mask[s:s + batch]
        ci = tuple(None if c is None else c[s:s + batch] for c in cond_in)
        (cb, cmb), (cu, cmu) = base.condition(*ci), updated.condition(*ci)
        m = mb.unsqueeze(-1).float()
        keep = torch.zeros(len(xb), dtype=torch.bool, device=xb.device)
        for k, t_val in enumerate(VAL_T):
            t = torch.full((len(xb),), t_val, dtype=torch.long, device=xb.device)
            ab = base.alpha_bar[t].view(-1, 1, 1)
            noise = torch.randn(xb.shape, generator=gen).to(xb.device)
            x_t = (ab.sqrt() * xb + (1 - ab).sqrt() * noise) * m
            d = updated.denoise(x_t, t, mb, cu, cmu, keep) - base.denoise(x_t, t, mb, cb, cmb, keep)
            total[k] += (((d ** 2) * m).sum((1, 2)) / (m.sum((1, 2)) * xb.shape[-1])).sum().item()
    return (total / len(x0)).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=Path("checkpoint/diffusion/best.pt"), help="pre-update model")
    ap.add_argument("--replay", type=Path, required=True, help="replay.pt written by train_continual.py")
    ap.add_argument("--updated", type=Path, nargs="*", default=[], help="last.pt of updated models to compare")
    ap.add_argument("--cache", type=Path, help="default: BASE_DIR/cache.pt")
    ap.add_argument("--memories", type=int, default=3000, help="memories per group for the per-noise-level rows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    torch.manual_seed(args.seed)

    base, ck = load_diffusion_checkpoint(args.base, dev)
    cache = torch.load(args.cache or args.base.parent / "cache.pt", map_location=dev, weights_only=False)
    mu, sd = ck["token_mean"].to(dev), ck["token_std"].to(dev)
    use_image = ck["cfg"]["image_size"] is not None
    stored_file = torch.load(args.replay, map_location=dev, weights_only=False)
    if Path(stored_file["signature"]["diffusion"]).name != args.base.name:
        print(f"warning: {args.replay} was generated by {stored_file['signature']['diffusion']}, not {args.base}")
    rep = dict(stored_file["buffer"], x0=stored_file["buffer"]["x0"].float())

    # stored memories of the old training scenes, in the order train_continual.py numbers the scenes
    groups = scenes_of(cache, ~cache["val"])
    old_ids = sorted(groups)
    first = torch.tensor([groups[s][0] for s in old_ids], device=dev)          # an episode of each scene
    idx = torch.tensor([i for s in old_ids for i in groups[s]], device=dev)
    scene = torch.tensor([k for k, s in enumerate(old_ids) for _ in groups[s]], device=dev)
    held = torch.nonzero(cache["val"]).squeeze(1)
    K = max(int(cache["tok_mask"].sum(1).max()), rep["x0"].shape[1])

    def stored(i):                                                              # normalized tokens, mask
        x, m = cache["tokens"][i], cache["tok_mask"][i]
        x = ((x - mu) / sd) * m.unsqueeze(-1)
        return torch.nn.functional.pad(x, (0, 0, 0, K - x.shape[1])), torch.nn.functional.pad(m, (0, K - m.shape[1]))

    def cond_of(i):                                                             # condition of episode i
        return (cache["nodes0"][i], cache["edges0"][i], cache["nmask0"][i], cache["emask0"][i],
                cache["image"][i] if use_image else None)

    xs, ms = stored(idx)                                                        # (S, K, D), (S, K)
    xr = torch.nn.functional.pad(rep["x0"], (0, 0, 0, K - rep["x0"].shape[1]))  # (R, K, D)
    mr = torch.nn.functional.pad(rep["mask"], (0, K - rep["mask"].shape[1]))
    print(f"{len(xr)} replayed and {len(xs)} stored memories of {len(old_ids)} old training scenes "
          f"(pre-update model {args.base}, epoch {ck.get('epoch')})\n")

    # --- 1. replayed vs stored memories ---
    fs, fr = features(xs, ms), features(xr, mr)
    D = xs.shape[-1]
    spread = (xr[mr].std(0) / xs[ms].std(0).clamp_min(1e-6)).mean().item()
    rough_s, rough_r = fs[:, 2 * D:].mean().item(), fr[:, 2 * D:].mean().item()

    def step_power(x, m):                                                       # mean squared step-to-step change
        pair = (m[:, 1:] & m[:, :-1]).unsqueeze(-1).float()
        return ((((x[:, 1:] - x[:, :-1]) ** 2) * pair).sum() / (pair.sum() * D)).item()

    noise_from_steps = max(0.0, (step_power(xr, mr) - step_power(xs, ms)) / 2) ** 0.5
    ks, kr = ms.sum(1), mr.sum(1)
    ps, pr = fs[:, :D], fr[:, :D]                                               # pooled tokens
    covered, to_replay, to_stored = [], [], []
    for k in range(len(old_ids)):
        s, r = scene == k, rep["cond"] == k
        if not r.any():
            continue
        covered.append((ks[s].unsqueeze(1) == kr[r].unsqueeze(0)).any(1))
        to_replay.append(torch.cdist(ps[s], pr[r]).min(1).values)
        if s.sum() > 1:
            to_stored.append((torch.cdist(ps[s], ps[s]) + torch.eye(int(s.sum()), device=dev) * 1e9).min(1).values)
    covered, to_replay, to_stored = torch.cat(covered), torch.cat(to_replay), torch.cat(to_stored)
    part1 = {"token_spread_replayed_over_stored": round(spread, 3),
             "step_to_step_change": {"replayed": round(rough_r, 3), "stored": round(rough_s, 3)},
             "stored_memories_whose_scene_and_length_were_replayed": round(covered.float().mean().item(), 3),
             "stored_to_nearest_replayed_same_scene": round(to_replay.median().item(), 3),
             "stored_to_nearest_other_stored_same_scene": round(to_stored.median().item(), 3)}
    print("replayed vs stored memories")
    print(f"  spread of token values, replayed / stored                {spread:.2f}")
    print(f"  step-to-step change, replayed vs stored                  {rough_r:.2f} vs {rough_s:.2f}")
    print(f"  stored memories whose scene and length were replayed     {covered.float().mean().item():.0%}")
    print(f"  stored memory -> nearest replayed memory of its scene    {to_replay.median().item():.2f}  "
          f"(nearest other stored memory of its scene {to_stored.median().item():.2f})\n")

    # --- 2. per noise level: separability, and the pre-update model's loss ---
    g = torch.Generator().manual_seed(args.seed)
    pick = lambda n: torch.randperm(n, generator=g)[:args.memories].to(dev)    # noqa: E731
    si, ri, hi = pick(len(xs)), pick(len(xr)), held[pick(len(held))]
    fit_s, fit_r = scene[si] % 2 == 0, rep["cond"][ri] % 2 == 0                 # fit on even scenes
    levels = [None] + list(VAL_T)
    rows = {"probe": []}
    for t in levels:
        ab = torch.ones((), device=dev) if t is None else base.alpha_bar[t]
        noisy = [(ab.sqrt() * x + (1 - ab).sqrt() * torch.randn(x.shape, generator=g).to(dev)) * m.unsqueeze(-1)
                 for x, m in ((xs[si], ms[si]), (xr[ri], mr[ri]))]
        rows["probe"].append(probe(features(noisy[0], ms[si]), features(noisy[1], mr[ri]), fit_s, fit_r))
    xh, mh = stored(hi)
    sets = {"stored (training scenes)": (xs[si], ms[si], cond_of(idx[si])),
            "stored (held-out scenes)": (xh, mh, cond_of(hi)),
            "replayed": (xr[ri], mr[ri], cond_of(first[rep["cond"][ri]]))}
    for name, (x, m, c) in sets.items():
        rows[name] = episode_losses(base, x, m, c, args.seed).mean(0).tolist()
    head = "".join(f"{'clean' if t is None else t:>8}" for t in levels)
    print(f"{'by noise level t':<44}{head}")
    print(f"  {'probe AUROC, replayed vs stored':<42}" + "".join(f"{v:8.2f}" for v in rows["probe"]))
    for name in sets:
        print(f"  {'pre-update loss, ' + name:<42}{'':>8}" + "".join(f"{v:8.4f}" for v in rows[name]))

    # White noise of std s left in a replayed memory adds 2 s^2 to its mean squared step-to-step change,
    # and s^2 / (1 - alpha_bar) to the v-loss at the highest noise level, where it cannot be predicted.
    ab = base.alpha_bar
    excess = rows["replayed"][-1] - rows["stored (training scenes)"][-1]
    noise_from_loss = max(0.0, excess * (1 - ab[VAL_T[-1]]).item()) ** 0.5
    s2 = ((noise_from_steps + noise_from_loss) / 2) ** 2
    ratio = (1 - ab) / ab                                                       # diffusion noise / signal power
    level = lambda k: int((ratio >= k * s2).nonzero()[0]) if s2 > 0 else 0     # noqa: E731
    part1["leftover_noise_std"] = {"from_step_to_step_change": round(noise_from_steps, 3),
                                   "from_loss_at_highest_level": round(noise_from_loss, 3),
                                   "equals_diffusion_noise_at_t": level(1), "is_a_tenth_of_it_at_t": level(10)}
    print(f"\nsampling noise left in the replayed memories, as a share of the tokens' own spread: "
          f"{noise_from_steps:.2f} (from step-to-step change), {noise_from_loss:.2f} (from the loss at "
          f"t = {VAL_T[-1]})")
    print(f"  a stored memory is that noisy at t = {level(1)}; the leftover noise falls to a tenth of the "
          f"diffusion noise at t = {level(10)}")

    # --- 3. where each updated model changed its predictions ---
    changes = {}
    if args.updated:
        print(f"\n{'change in prediction since the pre-update model (x1000)':<52}"
              + "".join(f"{t:>8}" for t in VAL_T))
    for path in args.updated:
        upd, _ = load_diffusion_checkpoint(path, dev)
        label = path.parent.name
        changes[label] = {name: prediction_change(base, upd, x, m, c, args.seed) for name, (x, m, c) in sets.items()}
        print(f"  {label}")
        for name, v in changes[label].items():
            print(f"    {'on ' + name:<48}" + "".join(f"{1000 * u:8.2f}" for u in v))
        del upd

    out = args.replay.parent / "diagnosis.json"
    out.write_text(json.dumps({"base": str(args.base), "replay": str(args.replay), "noise_levels": VAL_T,
                               "replayed_vs_stored": part1, "probe_auroc_clean_then_levels": rows["probe"],
                               "pre_update_loss": {k: rows[k] for k in sets}, "prediction_change": changes},
                              indent=1))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
