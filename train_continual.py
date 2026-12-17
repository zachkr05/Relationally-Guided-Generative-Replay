"""Continual update of the generative memory: learn a novel scene, keep the old ones.

The diffusion model p(M | I0, G0) is fine-tuned from its checkpoint on a buffer that mixes
  - the novel scene's real rollouts (collect_novel_scene.py), tokenized by the frozen tokenizer;
  - synthetic memories of the novel scene (sample_memories.py output), if given;
  - replay of the old training scenes. With --replay generative (default) these are memories
    sampled from the frozen pre-update model for each old training scene's (I0, G0), so only
    the old scenes' initial conditions are kept, not their trajectories. --replay real uses
    the stored old memories instead (an upper bound); --replay none is plain fine-tuning.
Replayed memories are trained on exactly like real ones (--replay-loss data), or only used to
hold the model to the pre-update model's predictions on them (--replay-loss hold), which cannot
pull the model toward its own samples. The tokenizer stays frozen; only the diffusion model
changes. The default 500 steps learn the novel scene with the least damage to old ones; 2000
steps learned it further but cost old scenes about twice as much.

Before and after the update it measures, on fixed memories and fixed noise (paired):
  - plasticity: the denoising loss of the novel scene's real memories (how familiar the model
    finds them) against old training scenes, and samples of the novel scene: start layout,
    strategy and outcome mix, and how close the real memories are to the nearest sample;
  - stability: the same loss on old training scenes (what the model was shown before) and on
    held-out old scenes, the seen-vs-unseen AUROC, and samples of old training scenes.

    python train_continual.py --diffusion checkpoint/diffusion/best.pt --novel data/novel_scene \
        --novel-synthetic data/novel_scene_memories/memories.npz --out checkpoint/continual

    python train_continual.py ... --replay-only   # only generate and check the old-scene replay

Writes OUT/last.pt (train_diffusion.py checkpoint format, so sample_memories.py reads it),
OUT/report.json (before/after metrics and the verdict), OUT/log.jsonl, OUT/replay.pt (the
generated old-scene memories, reused by later runs with the same settings) and
OUT/replay_check.json (how faithful those memories are to their own scenes).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sample_memories import compare, judge, layout_distance, load_diffusion_checkpoint, load_scene, mix
from train_diffusion import (GOAL, TARGET, VAL_T, data_lengths, decode, decoded_strategy, ema_update, evaluate,
                             inputs, load_frozen_tokenizer, summarize_tokens)

FORGET_LIMIT, AUROC_LIMIT = 0.10, 0.05      # verdict: share of the seen-unseen gap lost, AUROC drop


# ----------------------------------------------------------------------------- buffers

def pad_tokens(x: torch.Tensor, K: int) -> torch.Tensor:
    """Cut or zero-pad the token axis (dim 1) of (P, k, D) tokens or (P, k) masks to K."""
    x = x[:, :K]
    return F.pad(x, (0, 0, 0, K - x.shape[1])) if x.dim() == 3 else F.pad(x, (0, K - x.shape[1]))


def buffer(x0: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor, cond: torch.Tensor) -> dict:
    """Normalized tokens (P, K, D), token mask (P, K), episode lengths (P,), condition index (P,)."""
    return {"x0": x0 * mask.unsqueeze(-1), "mask": mask, "lengths": lengths, "cond": cond}


def concat_buffers(parts: list) -> dict:
    K = max(p["x0"].shape[1] for p in parts)
    return {k: torch.cat([pad_tokens(p[k], K) if k in ("x0", "mask") else p[k] for p in parts])
            for k in ("x0", "mask", "lengths", "cond")}


def scenes_of(cache: dict, split: torch.Tensor) -> dict:
    """{scene_id: [episode indices]} for the episodes selected by the bool mask `split`."""
    groups = {}
    for i in torch.nonzero(split).squeeze(1).tolist():
        groups.setdefault(cache["scene_id"][i], []).append(i)
    return groups


def cond_inputs(conds: dict, idx: torch.Tensor, use_image: bool) -> tuple:
    return (conds["nodes0"][idx], conds["edges0"][idx], conds["nmask0"][idx], conds["emask0"][idx],
            conds["image"][idx] if use_image else None)


@torch.no_grad()
def generative_replay(model, cache: dict, conds: dict, first: torch.Tensor, per_scene: int, args,
                      use_image: bool, own: torch.Tensor | None = None) -> dict:
    """per_scene memories for every old training scene, sampled from the frozen pre-update model.

    first[k] is the cache index of an episode of old scene k (its condition is conds[k]);
    lengths come from training episodes of the same scenario, as in train_diffusion.py. With
    own (S, per_scene), the cache indices of each scene's own episodes, memory j of scene k is
    sampled at the length of that scene's own episode own[k, j] instead (one integer kept per
    old episode), so every stored (scene, length) is replayed.
    """
    cond_ids = torch.arange(len(first), device=first.device).repeat_interleave(per_scene)
    parts = []
    for s in range(0, len(cond_ids), args.replay_batch):
        c = cond_ids[s:s + args.replay_batch]
        cond, cmask = model.condition(*cond_inputs(conds, c, use_image))
        lengths = (data_lengths(cache, first[c]) if own is None
                   else cache["lengths"][own.flatten()[s:s + args.replay_batch]])
        x0, mask, lengths = model.sample(cond, cmask, args.sample_steps, args.replay_guidance, lengths=lengths)
        parts.append(buffer(x0, mask, lengths, c))
    return concat_buffers(parts)


def draw(sources: list, conds: dict, use_image: bool):
    """One training batch: n random memories from each (buffer, n, is_replay) source, padded
    together. Also returns which rows are old-scene replay."""
    picked, flags = [], []
    for buf, n, is_replay in sources:
        if n > 0:
            i = torch.randint(len(buf["x0"]), (n,), device=buf["x0"].device)
            picked.append({k: v[i] for k, v in buf.items()})
            flags.append(torch.full((n,), is_replay, dtype=torch.bool, device=buf["x0"].device))
    b = concat_buffers(picked)
    K = int(b["mask"].sum(1).max())
    return (b["x0"][:, :K], b["mask"][:, :K], b["lengths"], cond_inputs(conds, b["cond"], use_image),
            torch.cat(flags))


def hold_loss(model, teacher, x0: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor, cond_in: tuple,
              from_replay: torch.Tensor, p_uncond: float, weight: float = 1.0):
    """The update's loss when replayed memories only hold the model in place (--replay-loss hold).

    Novel memories are fitted as in MemoryDiffusion.loss, with dropout on. On replayed old-scene
    memories the model, with dropout off, is matched to the frozen pre-update model's prediction
    at the same noised input, timestep and condition drop. That term is zero until the update
    changes what the model does on old scenes, so replay cannot pull the model toward its own
    samples; it can only resist the change. Dropout has to be off on those rows: matching the
    dropout-on model to the dropout-free pre-update model shifts the dropout-free model, which is
    the one that is evaluated. weight scales the hold term. Returns the diffusion loss (token-weighted
    mean over the batch, like MemoryDiffusion.loss), the token-count loss, and the novel and hold parts.
    """
    B, D = x0.shape[0], x0.shape[-1]
    t = torch.randint(0, model.T, (B,), device=x0.device)
    ab = model.alpha_bar[t].view(B, 1, 1)
    noise = torch.randn_like(x0)
    m = mask.unsqueeze(-1).float()                                              # (B, K, 1)
    x_t = (ab.sqrt() * x0 + (1 - ab).sqrt() * noise) * m                        # (B, K, D)
    drop = torch.rand(B, device=x0.device) < p_uncond
    r, n = from_replay, ~from_replay

    def rows(sel):
        return tuple(None if c is None else c[sel] for c in cond_in)

    cond, cmask = model.condition(*rows(n))                                     # novel rows, dropout on
    v = model.denoise(x_t[n], t[n], mask[n], cond, cmask, drop[n])
    target = ab[n].sqrt() * noise[n] - (1 - ab[n]).sqrt() * x0[n]
    novel = (((v - target) ** 2) * m[n]).sum()
    logits = [model.length_logits(cond, cmask)]
    model.eval()                                                                # replayed rows, dropout off
    cond, cmask = model.condition(*rows(r))
    v = model.denoise(x_t[r], t[r], mask[r], cond, cmask, drop[r])
    logits.append(model.length_logits(cond, cmask))
    with torch.no_grad():
        target = teacher.denoise(x_t[r], t[r], mask[r], *teacher.condition(*rows(r)), drop[r])
    model.train()
    hold = (((v - target) ** 2) * m[r]).sum()
    diffusion = (novel + weight * hold) / (m.sum() * D)
    length = F.cross_entropy(torch.cat(logits), model.token_counts(torch.cat([lengths[n], lengths[r]])) - 1,
                             label_smoothing=0.1)
    return diffusion, length, (novel / (m[n].sum() * D)).item(), (hold / (m[r].sum() * D)).item()


@torch.no_grad()
def replay_check(replay: dict, cache: dict, first: torch.Tensor, dec, aux, stats: dict, stride: int,
                 mu: torch.Tensor, sd: torch.Tensor, chunk: int = 256) -> dict:
    """Decode every replayed memory and compare it with its own scene and with the real old memories:
    does it start at its own scene's layout, and are its strategies and outcomes like the real ones?"""
    dev = mu.device
    p_mean, p_std = (torch.tensor(stats["nodes"][k][:3], device=dev) for k in ("mean", "std"))
    layouts = cache["nodes0"][first][:, [GOAL, TARGET], 12:15] * p_std + p_mean       # (C, 2, 3) old scenes
    starts, strategy, success = [], [], []
    for s in range(0, len(replay["x0"]), chunk):
        lengths = replay["lengths"][s:s + chunk]
        K = int(replay["mask"][s:s + chunk].sum(1).max())
        mask = replay["mask"][s:s + chunk, :K]
        tokens = (replay["x0"][s:s + chunk, :K] * sd + mu) * mask.unsqueeze(-1)  # tokenizer space
        pred = decode(dec, tokens, mask, lengths, stride)
        starts.append(pred["node_cont"][:, 0][:, [GOAL, TARGET], :3] * p_std + p_mean)
        strategy.append(decoded_strategy(pred, lengths, stats))
        success.append(summarize_tokens(aux, tokens, mask)[2] > 0.5)
    starts, strategy, success = torch.cat(starts), torch.cat(strategy), torch.cat(success)
    own = replay["cond"]
    err_own = (starts - layouts[own]).norm(dim=-1) * 100                              # (P, 2) cm: goal, target
    err_other = (starts - layouts[(own + 1) % len(layouts)]).norm(dim=-1) * 100
    closest = torch.cat([layout_distance(starts[s:s + 1024], layouts).argmin(1) for s in range(0, len(starts), 1024)])
    train = ~cache["val"]
    syn_mix, real_mix = mix(strategy), mix(cache["mode"][train])

    def med(err):
        return {"target": round(err[:, 1].median().item(), 2), "goal": round(err[:, 0].median().item(), 2)}

    return {"memories": len(starts), "scenes": len(layouts),
            "start_error_cm_own_scene": med(err_own), "start_error_cm_other_scene": med(err_other),
            "start_closest_to_own_scene": round((closest == own).float().mean().item(), 3),
            "strategy_mix": syn_mix, "real_strategy_mix": real_mix,
            "strategy_tv_vs_real": round(0.5 * sum(abs(a - b) for a, b in zip(syn_mix, real_mix)), 3),
            "success_head": round(success.float().mean().item(), 3),
            "real_success": round(cache["success"][train].float().mean().item(), 3)}


def print_replay_check(c: dict) -> None:
    e, o = c["start_error_cm_own_scene"], c["start_error_cm_other_scene"]
    names = ("nominal", "offset_grasp", "low_lift", "early_release")
    fmt = lambda d: ", ".join(f"{n} {p:.2f}" for n, p in zip(names, d))      # noqa: E731
    print(f"replay check ({c['memories']} memories of {c['scenes']} old scenes):")
    print(f"  start error target/goal {e['target']:.1f}/{e['goal']:.1f} cm from their own scene "
          f"({o['target']:.1f}/{o['goal']:.1f} cm from another scene); "
          f"{c['start_closest_to_own_scene']:.0%} start closest to their own scene of all {c['scenes']}")
    print(f"  strategy mix {fmt(c['strategy_mix'])} (TV {c['strategy_tv_vs_real']:.2f} from the real "
          f"{fmt(c['real_strategy_mix'])})")
    print(f"  success head {c['success_head']:.2f} (real memories {c['real_success']:.2f})")


# ----------------------------------------------------------------------------- evaluation

@torch.no_grad()
def episode_losses(model, x0: torch.Tensor, mask: torch.Tensor, cond_in: tuple, seed: int,
                   draws: int = 2, batch: int = 64) -> torch.Tensor:
    """Denoising loss of each memory at each fixed noise level VAL_T: (B, len(VAL_T)) v-MSE per
    token value, averaged over `draws` noise draws. The same seed gives the same noise, so models
    are paired."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    out = []
    for s in range(0, len(x0), batch):
        xb, mb = x0[s:s + batch], mask[s:s + batch]
        cond, cmask = model.condition(*(None if c is None else c[s:s + batch] for c in cond_in))
        m = mb.unsqueeze(-1).float()
        keep = torch.zeros(len(xb), dtype=torch.bool, device=xb.device)
        total = torch.zeros(len(xb), len(VAL_T), device=xb.device)
        for k, t_val in enumerate(VAL_T):
            t = torch.full((len(xb),), t_val, dtype=torch.long, device=xb.device)
            ab = model.alpha_bar[t].view(-1, 1, 1)
            for _ in range(draws):
                noise = torch.randn(xb.shape, generator=gen).to(xb.device)
                v = model.denoise((ab.sqrt() * xb + (1 - ab).sqrt() * noise) * m, t, mb, cond, cmask, keep)
                target = ab.sqrt() * noise - (1 - ab).sqrt() * xb
                total[:, k] += (((v - target) ** 2) * m).sum((1, 2)) / (m.sum((1, 2)) * xb.shape[-1])
        out.append(total / draws)
    return torch.cat(out)


def auroc(familiar: torch.Tensor, other: torch.Tensor) -> float:
    """P(a scene of the first group has the lower loss); 0.5 = indistinguishable."""
    a, b = familiar.unsqueeze(1), other.unsqueeze(0)
    return ((a < b).float().mean() + 0.5 * (a == b).float().mean()).item()


class Evaluator:
    """Fixed evaluation memories, noise and sampling seeds, so every model is measured the same way."""

    @torch.no_grad()
    def __init__(self, cache, scene, dec, aux, stats, cfg, mu, sd, use_image, args):
        self.cache, self.scene, self.dec, self.aux, self.stats = cache, scene, dec, aux, stats
        self.cfg, self.mu, self.sd, self.use_image, self.args = cfg, mu, sd, use_image, args
        gen = torch.Generator().manual_seed(args.seed)

        def pick(split, n):
            groups = scenes_of(cache, split)
            keys = sorted(groups)
            order = torch.randperm(len(keys), generator=gen).tolist()[:n or len(keys)]
            return [groups[keys[k]] for k in order]

        def group_inputs(groups):
            if not groups:
                return None
            idx = torch.tensor([i for g in groups for i in g], device=mu.device)
            x0, mask, ci = inputs(cache, idx, mu, sd, use_image)
            return x0, mask, ci, [len(g) for g in groups]

        seen, unseen = pick(~cache["val"], args.eval_scenes), pick(cache["val"], args.eval_scenes)
        self.n_seen, self.n_unseen = len(seen), len(unseen)
        self.seen_in, self.unseen_in = group_inputs(seen), group_inputs(unseen)
        # Samples of old training scenes: train_diffusion.evaluate on a view whose "val" marks them.
        chosen = {cache["scene_id"][g[0]] for g in seen[:args.eval_sample_scenes]}
        self.sample_view = dict(cache, val=torch.tensor([s in chosen for s in cache["scene_id"]],
                                                        device=mu.device))
        self.sample_args = argparse.Namespace(eval_scenes=len(chosen), eval_samples=args.eval_samples,
                                              length_source="data", sample_steps=args.sample_steps,
                                              guidance=args.guidance)
        # The novel scene: its real memories and the lengths of training episodes of its scenario.
        R = len(scene["lengths"])
        self.novel_x0 = (scene["tokens"] - mu) / sd * scene["tok_mask"].unsqueeze(-1)
        self.novel_cond = tuple(x.expand(R, *x.shape[1:]).contiguous() for x in scene["graph"]) + (
            scene["image"].expand(R, *scene["image"].shape[1:]).contiguous() if use_image else None,)
        self.masks0 = scene["raw0"]["node_mask"], scene["raw0"]["edge_mask"]
        self.real = judge(dec, aux, stats, scene["tokens"], scene["tok_mask"], scene["lengths"], cfg["stride"],
                          *self.masks0)
        scenario = scene["rows"][0]["scenario"]
        train = torch.nonzero(~cache["val"]).squeeze(1).tolist()
        same = [i for i in train if cache["scene_id"][i].split("/")[0] == scenario]
        # A scenario the model was never trained on (complex_scenarios.py) can need more steps than any
        # training episode, so its samples get the lengths of its own rollouts.
        self.pool = cache["lengths"][torch.tensor(same, device=mu.device)] if same else scene["lengths"]

    def pooled(self, tokens, mask):
        return ((tokens - self.mu) / self.sd * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

    @torch.no_grad()
    def losses(self, model) -> dict:
        seed = self.args.seed

        def per_scene(group):                                                  # (scenes, len(VAL_T))
            x0, mask, ci, sizes = group
            return torch.stack([c.mean(0) for c in episode_losses(model, x0, mask, ci, seed).split(sizes)])

        seen_t = per_scene(self.seen_in)
        unseen_t = per_scene(self.unseen_in) if self.unseen_in else seen_t.new_zeros(0, len(VAL_T))
        novel_t = episode_losses(model, self.novel_x0, self.scene["tok_mask"], self.novel_cond, seed).mean(0)
        seen, unseen, novel = seen_t.mean(1), unseen_t.mean(1), novel_t.mean()
        return {"novel": novel.item(), "seen": seen.mean().item(),
                "seen_by_noise_level": [round(v, 5) for v in seen_t.mean(0).tolist()],
                "unseen_by_noise_level": [round(v, 5) for v in unseen_t.mean(0).tolist()] if len(unseen) else [],
                "novel_by_noise_level": [round(v, 5) for v in novel_t.tolist()],
                "unseen": unseen.mean().item() if len(unseen) else float("nan"),
                "auroc_seen_vs_unseen": auroc(seen, unseen) if len(unseen) else float("nan"),
                "novel_more_familiar_than_seen": (seen > novel).float().mean().item(),
                "novel_more_familiar_than_unseen": (unseen > novel).float().mean().item() if len(unseen)
                else float("nan")}

    @torch.no_grad()
    def novel_samples(self, model) -> dict:
        a, scene = self.args, self.scene
        torch.manual_seed(a.seed)
        S = a.novel_samples
        rep = lambda x: x.expand(S, *x.shape[1:]).contiguous()                # noqa: E731
        cond, cmask = model.condition(*(rep(x) for x in scene["graph"]),
                                      rep(scene["image"]) if self.use_image else None)
        lengths = self.pool[torch.randint(len(self.pool), (S,), device=self.pool.device)]
        x0, gmask, glen = model.sample(cond, cmask, a.sample_steps, a.guidance, lengths=lengths)
        gen = (x0 * self.sd + self.mu) * gmask.unsqueeze(-1)
        syn = judge(self.dec, self.aux, self.stats, gen, gmask, glen, self.cfg["stride"], *self.masks0)
        _, c = compare(syn, self.real, scene, gen, gmask, glen, self.mu, self.sd, None)
        real = self.pooled(scene["tokens"], scene["tok_mask"])
        to_sample = torch.cdist(real, self.pooled(gen, gmask)).min(1).values.mean().item()
        others = torch.cdist(real, real) + torch.eye(len(real), device=real.device) * 1e9
        tv = 0.5 * sum(abs(p - q) for p, q in zip(c["strategy_mix"]["synthetic_decoded"],
                                                   c["strategy_mix"]["real_true"]))
        return {"start_error_cm": c["start_error_cm_median"]["synthetic"],
                "on_this_goal": c["cube_on_this_scenes_goal"]["synthetic"],
                "on_this_goal_tokenizer_alone": c["cube_on_this_scenes_goal"]["real_decoded"],
                "success_head": c["success_rate"]["synthetic_head"],
                "success_decoded": c["success_rate"]["synthetic_decoded"], "success_real": c["success_rate"]["real"],
                "strategy_tv_vs_real": round(tv, 3), "strategy_mix": c["strategy_mix"]["synthetic_decoded"],
                "real_to_nearest_sample": round(to_sample, 3),
                "real_to_nearest_other_real": round(others.min(1).values.mean().item(), 3),
                "diversity": c["spread"]["synthetic"]}

    @torch.no_grad()
    def old_samples(self, model) -> dict:
        torch.manual_seed(self.args.seed)
        r = evaluate(model, self.dec, self.aux, self.sample_view, self.cfg, self.stats, self.mu, self.sd,
                     self.sample_args, self.use_image)
        keys = ("start_error_cm_own_scene", "start_error_cm_wrong_scene", "decoded_mode_tv_distance",
                "pred_success_samples", "pred_success_real", "within_scene_spread_samples")
        return {k: r[k] for k in keys if k in r}

    def __call__(self, model, full: bool = True) -> dict:
        out = {"losses": self.losses(model)}
        if full:
            out.update(novel_samples=self.novel_samples(model), old_samples=self.old_samples(model))
        return out


def verdict(before: dict, after: dict) -> dict:
    b, a = before["losses"], after["losses"]
    gap = b["unseen"] - b["seen"]
    forget = (a["seen"] - b["seen"]) / gap if gap > 0 else float("nan")
    toward = b["novel"] - b["seen"]
    learned_frac = (b["novel"] - a["novel"]) / toward if toward > 0 else float("nan")
    auroc_drop = b["auroc_seen_vs_unseen"] - a["auroc_seen_vs_unseen"]
    return {"seen_unseen_gap": round(gap, 5),
            "forgetting_share_of_gap": round(forget, 3),
            "novel_progress_to_training_familiarity": round(learned_frac, 3),
            "auroc_drop": round(auroc_drop, 3),
            "novel_learned": a["novel_more_familiar_than_seen"] >= 0.5,
            "old_kept": bool(forget <= FORGET_LIMIT and auroc_drop <= AUROC_LIMIT) if gap > 0 else None}


def print_report(before: dict, after: dict, v: dict, ev: Evaluator, n_real: int) -> None:
    b, a = before["losses"], after["losses"]

    def row(name, x, y, note=""):
        print(f"  {name:38s}{x:>12s}{y:>12s}  {note}")

    pct = lambda x: f"{x:.0%}"                                                # noqa: E731
    progress, forget = v["novel_progress_to_training_familiarity"], v["forgetting_share_of_gap"]
    if not progress == progress:                                              # nan
        progress_note = ""
    elif progress >= 1:
        progress_note = f"below the old training scenes' {b['seen']:.4f}"
    else:
        progress_note = f"{progress:.0%} of the way to the old training scenes' {b['seen']:.4f}"
    if not forget == forget:
        forget_note = ""
    elif forget <= 0:
        forget_note = "; no forgetting"
    elif forget < 1:
        forget_note = f"; {forget:.0%} of the seen-unseen gap"
    else:
        forget_note = f"; {forget:.1f}x the seen-unseen gap"
    print(f"\n{'':40s}{'before':>12s}{'after':>12s}")
    print(f"novel scene ({n_real} real rollouts)")
    row("denoising loss", f"{b['novel']:.4f}", f"{a['novel']:.4f}", progress_note)
    row("more familiar than (training scenes)", pct(b["novel_more_familiar_than_seen"]),
        pct(a["novel_more_familiar_than_seen"]))
    row("more familiar than (held-out scenes)", pct(b["novel_more_familiar_than_unseen"]),
        pct(a["novel_more_familiar_than_unseen"]))
    if "novel_samples" in before:
        nb, na = before["novel_samples"], after["novel_samples"]
        row("samples: start error target/goal (cm)", f"{nb['start_error_cm']['target']:.1f}/"
            f"{nb['start_error_cm']['goal']:.1f}", f"{na['start_error_cm']['target']:.1f}/"
            f"{na['start_error_cm']['goal']:.1f}")
        row("samples: cube left on this scene's goal", f"{nb['on_this_goal']:.2f}", f"{na['on_this_goal']:.2f}",
            f"real {nb['success_real']:.2f}; tokenizer alone {nb['on_this_goal_tokenizer_alone']:.2f}")
        row("samples: success head/decoded", f"{nb['success_head']:.2f}/{nb['success_decoded']:.2f}",
            f"{na['success_head']:.2f}/{na['success_decoded']:.2f}", f"real {nb['success_real']:.2f}")
        row("samples: strategy-mix TV vs real", f"{nb['strategy_tv_vs_real']:.2f}", f"{na['strategy_tv_vs_real']:.2f}")
        row("real memory -> nearest sample", f"{nb['real_to_nearest_sample']:.2f}",
            f"{na['real_to_nearest_sample']:.2f}", f"nearest other real memory {nb['real_to_nearest_other_real']:.2f}")
    print(f"old training scenes ({ev.n_seen} scenes)")
    row("denoising loss", f"{b['seen']:.4f}", f"{a['seen']:.4f}",
        f"{(a['seen'] - b['seen']) / b['seen']:+.1%}{forget_note}")
    by_b, by_a = b.get("seen_by_noise_level"), a.get("seen_by_noise_level")
    if by_b and by_a:
        change = " ".join(f"{(y - x) / x:+.1%}" for x, y in zip(by_b, by_a))
        row("loss change at t = " + "/".join(str(t) for t in VAL_T), "", "", change)
    if "old_samples" in before and before["old_samples"]:
        ob, oa = before["old_samples"], after["old_samples"]

        def own(r):
            return f"{r['start_error_cm_own_scene']['target']:.1f}/{r['start_error_cm_wrong_scene']['target']:.1f}"

        row("samples: target start error own/wrong", own(ob), own(oa), "cm")
        row("samples: strategy-mix TV vs real", f"{ob['decoded_mode_tv_distance']:.2f}",
            f"{oa['decoded_mode_tv_distance']:.2f}")
        row("samples: success (head)", f"{ob['pred_success_samples']:.2f}", f"{oa['pred_success_samples']:.2f}",
            f"real {ob['pred_success_real']:.2f}")
    print(f"old held-out scenes ({ev.n_unseen} scenes)")
    row("denoising loss", f"{b['unseen']:.4f}", f"{a['unseen']:.4f}")
    row("seen-vs-unseen AUROC (old scenes)", f"{b['auroc_seen_vs_unseen']:.3f}", f"{a['auroc_seen_vs_unseen']:.3f}")
    kept = {True: "yes", False: "no", None: "n/a (no held-out scenes)"}[v["old_kept"]]
    print(f"\nnovel scene learned (as familiar as the median training scene): {'yes' if v['novel_learned'] else 'no'}")
    print(f"old memories kept (lost <= {FORGET_LIMIT:.0%} of the seen-unseen gap, AUROC drop <= {AUROC_LIMIT}): {kept}")


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diffusion", type=Path, default=Path("checkpoint/diffusion/best.pt"),
                    help="pre-update diffusion checkpoint")
    ap.add_argument("--tokenizer", type=Path, help="default: the tokenizer the diffusion model was trained on")
    ap.add_argument("--cache", type=Path, help="old scenes' tokens and conditions (default: DIFFUSION_DIR/cache.pt)")
    ap.add_argument("--novel", type=Path, default=Path("data/novel_scene"), help="collect_novel_scene.py output")
    ap.add_argument("--novel-synthetic", type=Path, help="sample_memories.py memories.npz for the novel scene")
    ap.add_argument("--out", type=Path, default=Path("checkpoint/continual"))
    ap.add_argument("--replay", choices=("generative", "real", "none"), default="generative",
                    help="old-scene replay: sampled from the frozen model, the stored old memories, or none")
    ap.add_argument("--replay-per-scene", type=int, default=12, help="generated memories per old training scene")
    ap.add_argument("--replay-loss", choices=("data", "hold"), default="data",
                    help="train on replayed memories as data, or only hold the model to the pre-update model's "
                         "predictions on them (dropout off), so replay cannot pull the model toward its own samples")
    ap.add_argument("--hold-weight", type=float, default=1.0,
                    help="with --replay-loss hold: weight of the hold term (higher keeps old scenes tighter)")
    ap.add_argument("--replay-lengths", choices=("scenario", "scene"), default="scenario",
                    help="lengths of generated replay: drawn from training episodes of the same scenario, or "
                         "each old scene's own episode lengths (keeps one integer per old episode)")
    ap.add_argument("--replay-guidance", type=float, default=1.0,
                    help="guidance for replay samples (1 = the model's own conditional distribution)")
    ap.add_argument("--replay-batch", type=int, default=512)
    ap.add_argument("--replay-only", action="store_true",
                    help="generate (or load) and check the old-scene replay, then stop without updating")
    ap.add_argument("--novel-frac", type=float, default=0.25,
                    help="share of each batch from the novel scene (the rest is old-scene replay)")
    ap.add_argument("--synthetic-frac", type=float, default=0.5,
                    help="share of the novel part from --novel-synthetic memories (the rest are real rollouts)")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of the steps")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=500, help="loss metrics during training (0 = off)")
    ap.add_argument("--eval-scenes", type=int, default=128, help="old scenes per split for the losses (0 = all)")
    ap.add_argument("--eval-sample-scenes", type=int, default=16, help="old training scenes to sample")
    ap.add_argument("--eval-samples", type=int, default=8, help="samples per old scene")
    ap.add_argument("--novel-samples", type=int, default=100, help="samples of the novel scene per evaluation")
    ap.add_argument("--guidance", type=float, default=1.5, help="guidance for evaluation samples")
    ap.add_argument("--sample-steps", type=int, default=50, help="DDIM steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.steps < 1 and not args.replay_only:
        ap.error("--steps must be at least 1")
    if args.replay_only and args.replay == "none":
        ap.error("--replay-only needs --replay generative or real")
    torch.manual_seed(args.seed)
    dev = args.device
    args.out.mkdir(parents=True, exist_ok=True)

    # --- the pre-update model, its tokenizer, and the old scenes ---
    base, ck = load_diffusion_checkpoint(args.diffusion, dev)
    cfg, dargs = ck["cfg"], ck.get("args", {})
    mu, sd = ck["token_mean"].to(dev), ck["token_std"].to(dev)
    tok_path = args.tokenizer or Path(ck["tokenizer"])
    if not tok_path.exists():
        raise SystemExit(f"tokenizer {tok_path} not found; pass --tokenizer")
    tok, dec, aux, stats, _ = load_frozen_tokenizer(tok_path, dev)
    use_image = cfg["image_size"] is not None
    cache_path = args.cache or args.diffusion.parent / "cache.pt"
    if not cache_path.exists():
        raise SystemExit(f"{cache_path} not found: it is written by train_diffusion.py; pass --cache")
    cache = torch.load(cache_path, map_location=dev, weights_only=False)
    if str(cache.get("tokenizer")) != str(ck["tokenizer"]):
        print(f"warning: {cache_path} was tokenized by {cache.get('tokenizer')}, the model by {ck['tokenizer']}")
    if use_image and cache["image"] is None:
        raise SystemExit(f"the model conditions on images but {cache_path} has none")

    # --- the novel scene ---
    with torch.no_grad():
        scene = load_scene(args.novel, None, tok, stats, dargs.get("camera", "front"), dev)
    if scene["scene_id"] in set(cache["scene_id"]):
        print(f"warning: {scene['scene_id']} is also an old scene; it is not novel")
    if use_image and scene["image"] is None:
        raise SystemExit(f"the model conditions on images but {args.novel} has none")
    train_groups = scenes_of(cache, ~cache["val"])
    old_ids = sorted(train_groups)
    first = torch.tensor([train_groups[s][0] for s in old_ids], device=dev)
    novel = len(old_ids)                                                      # condition index of the novel scene
    conds = {k: torch.cat([cache[k][first], scene["graph"][j]]) for j, k in
             enumerate(("nodes0", "edges0", "nmask0", "emask0"))}
    conds["image"] = torch.cat([cache["image"][first], scene["image"]]) if use_image else None
    R = len(scene["lengths"])
    real = buffer((scene["tokens"] - mu) / sd, scene["tok_mask"], scene["lengths"],
                  torch.full((R,), novel, device=dev))
    print(f"pre-update model {args.diffusion} (epoch {ck.get('epoch')}) | old scenes: {len(old_ids)} training, "
          f"{len(scenes_of(cache, cache['val']))} held-out | novel scene {scene['scene_id']}: {R} real rollouts")

    synthetic = None
    if args.novel_synthetic:
        z = np.load(args.novel_synthetic)
        if not np.allclose(z["nodes0"], scene["raw0"]["nodes"].cpu().numpy(), atol=1e-5):
            raise SystemExit(f"{args.novel_synthetic} holds memories of a different scene than {args.novel}")
        info = args.novel_synthetic.parent / "summary.json"
        info = json.loads(info.read_text()) if info.exists() else {}
        if info.get("diffusion") and Path(info["diffusion"]).resolve() != args.diffusion.resolve():
            print(f"warning: the synthetic memories came from {info['diffusion']}, not the model being updated")
        t = lambda k: torch.from_numpy(z[k]).to(dev)                         # noqa: E731
        synthetic = buffer((t("tokens") - mu) / sd, t("token_mask"), t("lengths"),
                           torch.full((len(z["lengths"]),), novel, device=dev))
        print(f"synthetic memories of the novel scene: {len(z['lengths'])} "
              f"(guidance {info.get('guidance', '?')}) from {args.novel_synthetic}")

    # --- old-scene replay ---
    old_idx = torch.tensor([i for s in old_ids for i in train_groups[s]], device=dev)
    pos = {s: k for k, s in enumerate(old_ids)}
    K = int(cache["tok_mask"][old_idx].sum(1).max())
    old_real = buffer((cache["tokens"][old_idx, :K] - mu) / sd, cache["tok_mask"][old_idx, :K],
                      cache["lengths"][old_idx],
                      torch.tensor([pos[cache["scene_id"][i]] for i in old_idx.tolist()], device=dev))
    if args.replay == "generative":
        sig = {"diffusion": str(args.diffusion.resolve()), "epoch": ck.get("epoch"), "scenes": len(old_ids),
               "per_scene": args.replay_per_scene, "guidance": args.replay_guidance,
               "sample_steps": args.sample_steps, "seed": args.seed}
        own = None
        if args.replay_lengths == "scene":      # each scene's own episodes, cycled to replay_per_scene
            sig["lengths"] = "scene"
            own = torch.tensor([[train_groups[s][j % len(train_groups[s])] for j in range(args.replay_per_scene)]
                                for s in old_ids], device=dev)
        path = args.out / "replay.pt"
        stored = torch.load(path, map_location=dev, weights_only=False) if path.exists() else None
        if stored is not None and stored["signature"] == sig:
            replay = dict(stored["buffer"], x0=stored["buffer"]["x0"].float())
            print(f"replay: {len(replay['x0'])} generated memories of old scenes from {path}")
        else:
            t0 = time.time()
            torch.manual_seed(args.seed)
            replay = generative_replay(base, cache, conds, first, args.replay_per_scene, args, use_image, own)
            torch.save({"signature": sig, "buffer": dict(replay, x0=replay["x0"].half())}, path)
            print(f"replay: generated {len(replay['x0'])} memories of {len(old_ids)} old scenes "
                  f"{'at their own episode lengths ' if own is not None else ''}in {time.time() - t0:.0f}s -> {path}")
    elif args.replay == "real":
        replay = old_real
        print(f"replay: the {len(old_idx)} stored memories of old training scenes (upper bound, not generative)")
    else:
        replay = None
        print("replay: none (plain fine-tuning on the novel scene)")

    check = None
    if replay is not None:
        check = replay_check(replay, cache, first, dec, aux, stats, cfg["stride"], mu, sd)
        print_replay_check(check)
    if args.replay_only:
        (args.out / "replay_check.json").write_text(json.dumps(check, indent=1))
        saved = f"{args.out / 'replay.pt'}, " if args.replay == "generative" else ""
        print(f"-> {saved}{args.out / 'replay_check.json'}")
        return

    n_novel = args.batch if replay is None else max(1, round(args.batch * args.novel_frac))
    n_syn = round(n_novel * args.synthetic_frac) if synthetic is not None else 0
    sources = [(real, n_novel - n_syn, False), (synthetic, n_syn, False), (replay, args.batch - n_novel, True)]
    sources = [src for src in sources if src[0] is not None and src[1] > 0]
    hold = replay is not None and args.replay_loss == "hold"
    print(f"batch of {args.batch}: {n_novel - n_syn} real novel, {n_syn} synthetic novel, "
          f"{args.batch - n_novel if replay is not None else 0} old replay"
          f"{' (holding the pre-update predictions)' if hold else ''} | {args.steps} steps")

    # --- before ---
    ev = Evaluator(cache, scene, dec, aux, stats, cfg, mu, sd, use_image, args)
    t0 = time.time()
    before = ev(base)
    print(f"evaluated the pre-update model in {time.time() - t0:.0f}s: loss novel {before['losses']['novel']:.4f}, "
          f"old training {before['losses']['seen']:.4f}, old held-out {before['losses']['unseen']:.4f}")

    # --- update: continue the checkpoint's own optimization (raw weights, Adam state, EMA), as
    # --resume would. Restarting Adam from empty moments on a converged model shakes every scene.
    model = copy.deepcopy(base).train().requires_grad_(True)
    ema = copy.deepcopy(base).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if "model" in ck and "optimizer" in ck:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        for g in opt.param_groups:
            g.update(lr=args.lr, initial_lr=args.lr, weight_decay=args.weight_decay)
    else:
        print("note: no raw weights / optimizer state in the checkpoint; fine-tuning the EMA weights")
    step0 = ck.get("step", 0)                                                 # EMA continues without re-warmup
    warm = max(1, int(args.warmup * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    p_uncond, length_weight = dargs.get("p_uncond", 0.1), dargs.get("length_weight", 0.1)
    log = [{"step": 0, **before["losses"]}]
    run, parts, t0 = 0.0, [0.0, 0.0], time.time()
    for step in range(1, args.steps + 1):
        model.train()
        x0, mask, lengths, ci, from_replay = draw(sources, conds, use_image)
        if hold:
            diffusion, length, a, b = hold_loss(model, base, x0, mask, lengths, ci, from_replay, p_uncond,
                                                args.hold_weight)
            parts = [parts[0] + a, parts[1] + b]
        else:
            cond, cmask = model.condition(*ci)
            diffusion, length = model.loss(x0, mask, cond, cmask, lengths, p_uncond)
        loss = diffusion + length_weight * length
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema_update(ema, model, step0 + step - 1, args.ema)
        run += diffusion.item()
        if args.eval_every and step % args.eval_every == 0 and step < args.steps:
            r = ev.losses(ema)
            n = args.eval_every
            train = {"train": run / n, **({"train_novel": parts[0] / n, "train_hold": parts[1] / n} if hold else {})}
            log.append({"step": step, **train, **r})
            note = f" (novel {parts[0] / n:.4f}, hold {parts[1] / n:.5f})" if hold else ""
            print(f"step {step:5d} {time.time() - t0:5.0f}s | train {run / n:.4f}{note} | loss novel "
                  f"{r['novel']:.4f}, old training {r['seen']:.4f}, old held-out {r['unseen']:.4f} | "
                  f"AUROC {r['auroc_seen_vs_unseen']:.3f}", flush=True)
            run, parts = 0.0, [0.0, 0.0]

    # --- after ---
    after = ev(ema)
    log.append({"step": args.steps, **after["losses"]})
    v = verdict(before, after)
    print_report(before, after, v, ev, R)

    cl = {"base": str(args.diffusion), "novel_scene": scene["scene_id"],
          **{k: (str(val) if isinstance(val, Path) else val) for k, val in vars(args).items()}}
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "epoch": ck.get("epoch"), "step": step0 + args.steps,
                "best_val": ck.get("best_val"), "cfg": cfg, "token_mean": mu.cpu(), "token_std": sd.cpu(),
                "args": dargs, "tokenizer": ck["tokenizer"], "continual": cl}, args.out / "last.pt")
    (args.out / "report.json").write_text(json.dumps({"before": before, "after": after, "verdict": v,
                                                      "replay_check": check, "config": cl}, indent=1))
    with (args.out / "log.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in log)
    print(f"\n-> {args.out / 'last.pt'}, {args.out / 'report.json'}")


if __name__ == "__main__":
    main()
