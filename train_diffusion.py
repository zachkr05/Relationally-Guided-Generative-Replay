"""Train the conditional memory diffusion p(M | I0, G0) on top of a frozen MemoryTokenizer.

1. Every episode is tokenized once by the trained tokenizer (frozen) and cached together
   with its initial scene graph G0 and initial image I0.
2. MemoryDiffusion learns to generate the token sequence M from (I0, G0). Attempts that
   share an initial scene give it several different M for one condition, so it has to learn
   the spread of strategies and outcomes rather than one average trajectory.
3. Every --eval-every epochs it samples memories for held-out scenes, decodes them with the
   tokenizer's decoder and reports whether they match their own scene (against a
   wrong-scene control), cover the strategy mix, keep the success rate and stay diverse.

    python train_diffusion.py --data data/memory_train --tokenizer checkpoint/tokenizer/best.pt \
        --out checkpoint/diffusion
    python train_diffusion.py ... --resume        # continue from OUT/last.pt
    python train_diffusion.py ... --eval-only     # sample and evaluate OUT/last.pt
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from memory_dataset import MODES, MemoryEpisodes, collate_episodes, normalize_, scene_split
from models.memoryDiffusion import MemoryDiffusion
from train_tokenizer import build_models

GOAL, TARGET = 1, 3                       # node slots: table, goal_pad, gripper, target, ...
VAL_T = (50, 200, 400, 600, 800, 950)     # fixed noise levels, so val loss is comparable


def load_frozen_tokenizer(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    tok, dec, aux = build_models(ck["cfg"])
    for m, key in ((tok, "tokenizer"), (dec, "decoder"), (aux, "aux")):
        m.load_state_dict(ck[key])
        m.to(device).eval().requires_grad_(False)
    return tok, dec, aux, ck["stats"], ck["cfg"]


@torch.no_grad()
def build_cache(args, tok, stats, tcfg, scenarios, device):
    """Tokenize every episode once; keep tokens, lengths, G0, I0 and labels for evaluation."""
    ds = MemoryEpisodes(args.data, "all", scenarios=scenarios, images=True)
    key = f"initial_image_{args.camera}"
    parts = {k: [] for k in ("tokens", "lengths", "nodes0", "edges0", "nmask0", "emask0", "image")}
    for b in DataLoader(ds, batch_size=32, collate_fn=collate_episodes, num_workers=args.workers):
        image = b.get(key)
        b = normalize_({k: v.to(device) for k, v in b.items()}, stats)
        out = tok(b["nodes"], b["edges"], b["state"], b["prev_action"], b["contacts"], b["reward"],
                  b["node_mask"], b["edge_mask"], b["timestamps"], step_mask=b["step_mask"])
        parts["tokens"].append(out["memory"].cpu())
        parts["lengths"].append(b["lengths"].cpu())
        for k, src in (("nodes0", "nodes"), ("edges0", "edges"), ("nmask0", "node_mask"),
                       ("emask0", "edge_mask")):
            parts[k].append(b[src][:, 0].cpu())
        if image is not None:
            parts["image"].append(image)
    K = max(t.shape[1] for t in parts["tokens"])
    tokens = torch.cat([F.pad(t, (0, 0, 0, K - t.shape[1])) for t in parts["tokens"]])
    lengths = torch.cat(parts["lengths"])
    stride = tcfg["stride"]
    tok_mask = torch.arange(K).unsqueeze(0) < ((lengths + stride - 1) // stride).unsqueeze(1)
    rows = ds.rows
    return {
        "tokens": tokens * tok_mask.unsqueeze(-1), "tok_mask": tok_mask, "lengths": lengths,
        "nodes0": torch.cat(parts["nodes0"]), "edges0": torch.cat(parts["edges0"]),
        "nmask0": torch.cat(parts["nmask0"]), "emask0": torch.cat(parts["emask0"]),
        "image": torch.cat(parts["image"]) if len(parts["image"]) == len(parts["tokens"]) else None,
        "val": torch.tensor([scene_split(r["scene_id"], args.val_frac) == "val" for r in rows]),
        "mode": torch.tensor([MODES.index(r["mode"]) if r["mode"] in MODES else -1 for r in rows]),
        "success": torch.tensor([bool(r["success"]) for r in rows]),
        "scene_id": [r["scene_id"] for r in rows], "tokenizer": str(args.tokenizer),
    }


def make_model(cfg):
    return MemoryDiffusion(cfg["token_dim"], cfg["node_dim"], cfg["edge_dim"], cfg["max_nodes"],
                           cfg["k_max"], cfg["l_max"], cfg["stride"], d_model=cfg["d_model"], layers=cfg["layers"],
                           heads=cfg["heads"], dropout=cfg["dropout"], image_size=cfg["image_size"],
                           timesteps=cfg["timesteps"])


def load_diffusion(path, device="cpu"):
    """Load the EMA diffusion model for replay: returns (model, cfg, token_mean, token_std)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = make_model(ck["cfg"])
    model.load_state_dict(ck["ema"])
    return model.to(device).eval(), ck["cfg"], ck["token_mean"].to(device), ck["token_std"].to(device)


def inputs(cache, idx, mu, sd, use_image, cond_idx=None):
    """Normalized tokens/mask for episodes idx, and condition inputs (G0, I0) for cond_idx."""
    c = idx if cond_idx is None else cond_idx
    K = int(cache["tok_mask"][idx].sum(1).max())
    mask = cache["tok_mask"][idx, :K]
    x0 = (cache["tokens"][idx, :K] - mu) / sd * mask.unsqueeze(-1)
    cond_in = (cache["nodes0"][c], cache["edges0"][c], cache["nmask0"][c], cache["emask0"][c],
               cache["image"][c] if use_image else None)
    return x0, mask, cond_in


def other_scene(cache, idx):
    """For each episode, the first episode of the next scene in sorted order (a wrong condition)."""
    ids = [cache["scene_id"][i] for i in idx.tolist()]
    scenes = sorted(set(ids))
    first = {}
    for i, s in zip(idx.tolist(), ids):
        first.setdefault(s, i)
    nxt = {s: first[scenes[(k + 1) % len(scenes)]] for k, s in enumerate(scenes)}
    return torch.tensor([nxt[s] for s in ids], device=idx.device)


@torch.no_grad()
def val_loss(model, cache, idx, mu, sd, use_image, batch, wrong_condition=False):
    model.eval()
    gen = torch.Generator().manual_seed(0)
    cond_all = other_scene(cache, idx) if wrong_condition else idx
    total, count, length_nll = 0.0, 0.0, 0.0
    for s in range(0, len(idx), batch):
        sl = slice(s, s + batch)
        x0, mask, ci = inputs(cache, idx[sl], mu, sd, use_image, cond_all[sl])
        cond, cmask = model.condition(*ci)
        m = mask.unsqueeze(-1).float()
        keep = torch.zeros(len(x0), dtype=torch.bool, device=x0.device)
        for t_val in VAL_T:
            t = torch.full((len(x0),), t_val, dtype=torch.long, device=x0.device)
            ab = model.alpha_bar[t].view(-1, 1, 1)
            noise = torch.randn(x0.shape, generator=gen).to(x0.device)
            v = model.denoise((ab.sqrt() * x0 + (1 - ab).sqrt() * noise) * m, t, mask, cond, cmask, keep)
            target = ab.sqrt() * noise - (1 - ab).sqrt() * x0
            total += (((v - target) ** 2) * m).sum().item() / x0.shape[-1]
            count += m.sum().item()
        length_nll += F.cross_entropy(model.length_logits(cond, cmask),
                                      model.token_counts(cache["lengths"][idx[sl]]) - 1,
                                      reduction="sum").item()
    return total / count, length_nll / len(idx)


def data_lengths(cache, cond_idx):
    """Episode lengths drawn from training episodes of the same scenario as each condition.

    Most length variation comes from the strategy, which the scene does not determine, so
    the length head can only overfit; the training distribution is the better source.
    """
    scenario = [s.split("/")[0] for s in cache["scene_id"]]
    pools = {}
    for i in torch.nonzero(~cache["val"]).squeeze(1).tolist():
        pools.setdefault(scenario[i], []).append(i)
    everything = [i for pool in pools.values() for i in pool]
    picks = []
    for c in cond_idx.tolist():
        pool = pools.get(scenario[c], everything)
        picks.append(pool[int(torch.randint(len(pool), ()))])
    return cache["lengths"][torch.tensor(picks, device=cache["lengths"].device)]


def decode(dec, tokens, mask, lengths, stride):
    k = torch.arange(mask.shape[1], device=mask.device)
    index = torch.minimum(((k + 1) * stride - 1).unsqueeze(0), (lengths - 1).unsqueeze(1))
    T = int(lengths.max())
    step_mask = torch.arange(T, device=mask.device).unsqueeze(0) < lengths.unsqueeze(1)
    return dec(tokens, index, mask, T, step_mask=step_mask)


def _debounce(flag):
    """Drop 1-2 step blips from a (B, T) bool sequence (morphological open, then close)."""
    x = flag.float().unsqueeze(1)
    erode = lambda v: -F.max_pool1d(-v, 3, 1, 1)      # noqa: E731
    dilate = lambda v: F.max_pool1d(v, 3, 1, 1)       # noqa: E731
    return erode(dilate(dilate(erode(x)))).squeeze(1) > 0.5


def classify_strategy(grip_xyz, grip_closed, target_xyz, lengths):
    """Label each trajectory's strategy from physical behaviour (positions in metres).

    offset_grasp: two grasps, or the gripper >2.5 cm off the object in x at the first close,
    or the object never lifted 1 cm. early_release: object >4 cm above its start height when
    the gripper opens. low_lift: object never above 7 cm. Otherwise nominal. Indices follow MODES.
    """
    B, T = grip_closed.shape
    dev = grip_closed.device
    valid = torch.arange(T, device=dev).unsqueeze(0) < lengths.unsqueeze(1)
    closed = _debounce(grip_closed) & valid
    n_close = (closed[:, 1:] & ~closed[:, :-1]).sum(1) + closed[:, 0].long()
    height = target_xyz[..., 2] - target_xyz[:, :1, 2]
    lift = height.masked_fill(~valid, float("-inf")).max(1).values
    rows = torch.arange(B, device=dev)
    first = closed.float().argmax(1)
    lateral = (grip_xyz[rows, first, 0] - target_xyz[rows, first, 0]).abs()
    opens = closed[:, :-1] & ~closed[:, 1:] & valid[:, 1:]               # closed at k, open at k+1
    last_open = (T - 2) - opens.flip(1).float().argmax(1)
    release = torch.where(opens.any(1), height[rows, last_open], torch.zeros_like(lift))
    offset = (n_close >= 2) | (closed.any(1) & (lateral > 0.025)) | (lift < 0.01)
    early = ~offset & (release > 0.04)
    low = ~offset & ~early & (lift < 0.07)
    label = torch.zeros(B, dtype=torch.long, device=dev)
    label[low], label[early], label[offset] = 2, 3, 1
    return label


def decoded_strategy(pred, lengths, stats):
    """classify_strategy on decoder output (de-normalized with the tokenizer's feature stats)."""
    dev = lengths.device
    s_mean, s_std = (torch.tensor(stats["state"][k][:3], device=dev) for k in ("mean", "std"))
    n_mean, n_std = (torch.tensor(stats["nodes"][k][:3], device=dev) for k in ("mean", "std"))
    grip = pred["state"][..., :3] * s_std + s_mean
    target = pred["node_cont"][:, :, TARGET, :3] * n_std + n_mean
    return classify_strategy(grip, pred["state"][..., 4] > 0, target, lengths)


def summarize_tokens(aux, tokens, mask):
    """Strategy probe and success head (from the tokenizer) applied to token sequences."""
    n = mask.sum(1)
    pooled = (tokens * mask.unsqueeze(-1)).sum(1) / n.clamp_min(1).unsqueeze(1)
    mode = aux["probe_mode"](pooled).argmax(-1)
    last_early = (n - 2).clamp_min(0)
    succ = aux["success"](tokens.gather(1, last_early.view(-1, 1, 1).expand(-1, 1, tokens.shape[-1])))
    return pooled, mode, (succ.view(-1) > 0).float()


@torch.no_grad()
def evaluate(model, dec, aux, cache, cfg, stats, mu, sd, args, use_image):
    """Sample memories for held-out scenes, decode them and compare with the real attempts."""
    model.eval()
    dev = mu.device
    val = torch.nonzero(cache["val"]).squeeze(1)
    scenes = sorted({cache["scene_id"][i] for i in val.tolist()})[:args.eval_scenes]
    if len(scenes) < 2:
        return {}
    by_scene = {s: [i for i in val.tolist() if cache["scene_id"][i] == s] for s in scenes}
    first = torch.tensor([by_scene[s][0] for s in scenes], device=dev)
    n = args.eval_samples
    rep = first.repeat_interleave(n)
    _, _, ci = inputs(cache, rep, mu, sd, use_image)
    cond, cmask = model.condition(*ci)
    lengths = data_lengths(cache, rep) if args.length_source == "data" else None
    x0, gmask, glen = model.sample(cond, cmask, args.sample_steps, args.guidance, lengths=lengths)
    clipped = (x0[gmask].abs() >= 4.99).float().mean().item()
    gen = (x0 * sd + mu) * gmask.unsqueeze(-1)
    real_idx = torch.tensor([i for s in scenes for i in by_scene[s]], device=dev)
    real, rmask, rlen = cache["tokens"][real_idx], cache["tok_mask"][real_idx], cache["lengths"][real_idx]

    pos_mean = torch.tensor(stats["nodes"]["mean"][:3], device=dev)
    pos_std = torch.tensor(stats["nodes"]["std"][:3], device=dev)

    def start_error(pred, g0_idx):
        """cm error of decoded goal/target positions at step 0 against the G0 of episodes g0_idx."""
        p = pred["node_cont"][:, 0, :, :3] * pos_std + pos_mean
        y = cache["nodes0"][g0_idx][:, :, 12:15] * pos_std + pos_mean
        return {name: ((p[:, s] - y[:, s]).norm(dim=-1) * 100).median().item()
                for name, s in (("goal", GOAL), ("target", TARGET))}

    gpred = decode(dec, gen, gmask, glen, cfg["stride"])
    rpred = decode(dec, real, rmask, rlen, cfg["stride"])
    wrong = first.roll(1).repeat_interleave(n)
    _, gmode, gsucc = summarize_tokens(aux, gen, gmask)
    _, rmode, rsucc = summarize_tokens(aux, real, rmask)
    gdist = torch.bincount(gmode, minlength=len(MODES)).float() / len(gmode)
    rdist = torch.bincount(rmode, minlength=len(MODES)).float() / len(rmode)
    # Second judge: strategy read off the decoded trajectories (exact on raw trajectories).
    true = cache["mode"][real_idx]
    d_gen, d_real = decoded_strategy(gpred, glen, stats), decoded_strategy(rpred, rlen, stats)

    def dist(labels):
        return torch.bincount(labels, minlength=len(MODES)).float() / len(labels)

    def confusion(pred_labels):
        c = torch.zeros(len(MODES), len(MODES), device=dev)
        c.index_put_((true, pred_labels), torch.ones_like(true, dtype=torch.float), accumulate=True)
        return [[round(v, 2) for v in row] for row in (c / c.sum(1, keepdim=True).clamp_min(1)).tolist()]

    def spread(tokens, mask, groups):
        """Mean pairwise distance between sequences of the same scene (normalized token space)."""
        z = ((tokens - mu) / sd * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        out, start = [], 0
        for g in groups:
            zz = z[start:start + g]
            start += g
            if g > 1:
                out.append(torch.pdist(zz).mean())
        return torch.stack(out).mean().item()

    return {
        "scenes": len(scenes), "samples_per_scene": n, "guidance": args.guidance,
        "length_source": args.length_source,
        "start_error_cm_own_scene": start_error(gpred, rep),
        "start_error_cm_wrong_scene": start_error(gpred, wrong),
        "start_error_cm_real_tokens": start_error(rpred, real_idx),
        "true_mode_dist_real": [round(v, 3) for v in dist(true).tolist()],
        "probe_accuracy_real": round((rmode == true).float().mean().item(), 3),
        "probe_confusion_real": confusion(rmode),
        "probe_mode_dist_samples": [round(v, 3) for v in gdist.tolist()],
        "probe_mode_dist_real": [round(v, 3) for v in rdist.tolist()],
        "mode_tv_distance": round(0.5 * (gdist - rdist).abs().sum().item(), 3),
        "decoded_accuracy_real": round((d_real == true).float().mean().item(), 3),
        "decoded_confusion_real": confusion(d_real),
        "decoded_mode_dist_samples": [round(v, 3) for v in dist(d_gen).tolist()],
        "decoded_mode_dist_real": [round(v, 3) for v in dist(d_real).tolist()],
        "decoded_mode_tv_distance": round(0.5 * (dist(d_gen) - dist(d_real)).abs().sum().item(), 3),
        "pred_success_samples": round(gsucc.mean().item(), 3),
        "pred_success_real": round(rsucc.mean().item(), 3),
        "true_success_real": round(cache["success"][real_idx].float().mean().item(), 3),
        "mean_length_samples": round(glen.float().mean().item(), 1),
        "mean_length_real": round(rlen.float().mean().item(), 1),
        "within_scene_spread_samples": round(spread(gen, gmask, [n] * len(scenes)), 3),
        "within_scene_spread_real": round(spread(real, rmask, [len(by_scene[s]) for s in scenes]), 3),
        "sample_values_at_clip": round(clipped, 4),
    }


@torch.no_grad()
def seen_vs_unseen(model, cache, mu, sd, use_image, n_scenes, draws=4):
    """Does the model know which scenes it was trained on?

    Familiarity of a scene = minus the denoising loss of its real memories under the model
    (the standard membership-inference signal for diffusion models). Compares training
    scenes with held-out scenes; AUROC 0.5 = cannot tell them apart, 1.0 = perfect recognition.
    """
    model.eval()
    dev = mu.device
    gen = torch.Generator().manual_seed(0)

    def groups(split):
        out = {}
        for i in torch.nonzero(split).squeeze(1).tolist():
            out.setdefault(cache["scene_id"][i], []).append(i)
        keys = sorted(out)
        return [out[keys[k]] for k in torch.randperm(len(keys), generator=gen).tolist()]

    unseen = groups(cache["val"])
    n = min(n_scenes, len(unseen))
    seen, unseen = groups(~cache["val"])[:n], unseen[:n]

    def scene_losses(scene_groups):
        rows = []
        for members in scene_groups:
            idx = torch.tensor(members, device=dev)
            x0, mask, ci = inputs(cache, idx, mu, sd, use_image)
            cond, cmask = model.condition(*ci)
            m = mask.unsqueeze(-1).float()
            keep = torch.zeros(len(idx), dtype=torch.bool, device=dev)
            per_t = []
            for t_val in VAL_T:
                t = torch.full((len(idx),), t_val, dtype=torch.long, device=dev)
                ab = model.alpha_bar[t].view(-1, 1, 1)
                total = 0.0
                for _ in range(draws):
                    noise = torch.randn(x0.shape, generator=gen).to(dev)
                    v = model.denoise((ab.sqrt() * x0 + (1 - ab).sqrt() * noise) * m, t, mask, cond, cmask, keep)
                    target = ab.sqrt() * noise - (1 - ab).sqrt() * x0
                    total += ((((v - target) ** 2) * m).sum() / (m.sum() * x0.shape[-1])).item()
                per_t.append(total / draws)
            rows.append(per_t)
        return torch.tensor(rows)                                         # (scenes, len(VAL_T))

    ls, lu = scene_losses(seen), scene_losses(unseen)

    def auroc(loss_seen, loss_unseen):                                    # P(seen looks more familiar)
        a, b = loss_seen.unsqueeze(1), loss_unseen.unsqueeze(0)
        return ((a < b).float().mean() + 0.5 * (a == b).float().mean()).item()

    return {"scenes_each": n, "loss_seen": round(ls.mean().item(), 4),
            "loss_unseen": round(lu.mean().item(), 4), "auroc": round(auroc(ls.mean(1), lu.mean(1)), 3),
            "auroc_by_noise_level": {str(t): round(auroc(ls[:, k], lu[:, k]), 3) for k, t in enumerate(VAL_T)}}


def ema_update(ema, model, step, decay):
    d = min(decay, (1 + step) / (10 + step))
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - d)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data_generator.py output directory")
    ap.add_argument("--tokenizer", required=True, help="trained tokenizer checkpoint (best.pt)")
    ap.add_argument("--out", required=True, help="checkpoint directory")
    ap.add_argument("--scenarios", default="all", help="all, base, novel, or comma-separated names")
    ap.add_argument("--camera", default="front", help="which initial_image_<camera> to condition on")
    ap.add_argument("--no-image", action="store_true", help="condition on G0 only")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--p-uncond", type=float, default=0.1, help="condition dropout for guidance")
    ap.add_argument("--length-weight", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--guidance", type=float, default=1.5, help="1 = plain conditional sampling")
    ap.add_argument("--sample-steps", type=int, default=50, help="DDIM steps")
    ap.add_argument("--length-source", choices=("data", "head"), default="data",
                    help="episode lengths for sampling: training episodes of the same scenario, "
                         "or the model's length head (overfits; kept for comparison)")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-scenes", type=int, default=32)
    ap.add_argument("--eval-samples", type=int, default=12, help="samples per held-out scene")
    ap.add_argument("--val-frac", type=float, default=0.1, help="must match the tokenizer run")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--rebuild-cache", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = args.device
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok, dec, aux, stats, tcfg = load_frozen_tokenizer(args.tokenizer, dev)
    names = json.loads((Path(args.data) / "dataset_config.json").read_text())["scenario_names"]
    scenarios = (None if args.scenarios == "all" else
                 [s for s in names if s.startswith(args.scenarios + "_")] if args.scenarios in ("base", "novel")
                 else [s.strip() for s in args.scenarios.split(",") if s.strip()])
    cache_path = out_dir / "cache.pt"
    if cache_path.exists() and not args.rebuild_cache:
        cache = torch.load(cache_path, weights_only=False)
    else:
        t0 = time.time()
        cache = build_cache(args, tok, stats, tcfg, scenarios, dev)
        torch.save(cache, cache_path)
        print(f"cached {len(cache['lengths'])} episodes in {time.time() - t0:.0f}s -> {cache_path}")
    cache = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in cache.items()}
    use_image = cache["image"] is not None and not args.no_image
    train_idx = torch.nonzero(~cache["val"]).squeeze(1)
    val_idx = torch.nonzero(cache["val"]).squeeze(1)
    valid = cache["tokens"][train_idx][cache["tok_mask"][train_idx]]
    mu, sd = valid.mean(0), valid.std(0).clamp_min(1e-3)

    cfg = {"token_dim": cache["tokens"].shape[-1], "node_dim": cache["nodes0"].shape[-1],
           "edge_dim": cache["edges0"].shape[-1], "max_nodes": cache["nodes0"].shape[1],
           "k_max": -(-tcfg["max_steps"] // tcfg["stride"]), "l_max": tcfg["max_steps"],
           "stride": tcfg["stride"], "d_model": args.d_model, "layers": args.layers,
           "heads": args.heads, "dropout": args.dropout, "timesteps": args.timesteps,
           "image_size": int(cache["image"].shape[1]) if use_image else None}
    last = out_dir / "last.pt"
    ck = torch.load(last, map_location=dev, weights_only=False) if (args.resume or args.eval_only) and last.exists() else None
    if ck is not None:
        cfg, mu, sd = ck["cfg"], ck["token_mean"].to(dev), ck["token_std"].to(dev)
        use_image = cfg["image_size"] is not None
    model = make_model(cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train_idx) // args.batch)
    total = args.epochs * steps_per_epoch
    warm = max(1, total // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    start, step, best = 1, 0, float("inf")
    if ck is not None:
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, step, best = ck["epoch"] + 1, ck["step"], ck["best_val"]
        print(f"loaded {last} (epoch {ck['epoch']})")
    if args.eval_only:
        result = evaluate(ema, dec, aux, cache, cfg, stats, mu, sd, args, use_image)
        result["seen_vs_unseen"] = seen_vs_unseen(ema, cache, mu, sd, use_image, args.eval_scenes)
        print(json.dumps(result, indent=1))
        return

    n_params = sum(p.numel() for p in model.parameters())
    print(f"train {len(train_idx)} / val {len(val_idx)} episodes, {len(set(cache['scene_id']))} scenes | "
          f"condition: G0{' + I0' if use_image else ''} | diffusion {n_params / 1e6:.2f}M params | "
          f"val loss 1.0 = ignoring the input", flush=True)
    for epoch in range(start, args.epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        perm = train_idx[torch.randperm(len(train_idx), device=dev)]
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            x0, mask, ci = inputs(cache, idx, mu, sd, use_image)
            cond, cmask = model.condition(*ci)
            diffusion, length = model.loss(x0, mask, cond, cmask, cache["lengths"][idx], args.p_uncond)
            loss = diffusion + args.length_weight * length
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            ema_update(ema, model, step, args.ema)
            run += diffusion.item()
        own, length_nll = val_loss(ema, cache, val_idx, mu, sd, use_image, args.batch)
        wrong, _ = val_loss(ema, cache, val_idx, mu, sd, use_image, args.batch, wrong_condition=True)
        print(f"epoch {epoch:4d} {time.time() - t0:4.0f}s | train {run / steps_per_epoch:.4f} | "
              f"val {own:.4f} (wrong scene {wrong:.4f}) | token-count NLL {length_nll:.2f} "
              f"(uniform {math.log(cfg['k_max']):.2f})", flush=True)
        log = {"epoch": epoch, "train": run / steps_per_epoch, "val": own, "val_wrong_scene": wrong,
               "length_nll": length_nll}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            log["eval"] = evaluate(ema, dec, aux, cache, cfg, stats, mu, sd, args, use_image)
            print("  eval", json.dumps(log["eval"]), flush=True)
        best = min(best, own)
        ck = {"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
              "scheduler": sched.state_dict(), "epoch": epoch, "step": step, "best_val": best,
              "cfg": cfg, "token_mean": mu.cpu(), "token_std": sd.cpu(), "args": vars(args),
              "tokenizer": str(args.tokenizer)}
        torch.save(ck, last)
        if own <= best:
            torch.save(ck, out_dir / "best.pt")
        with (out_dir / "log.jsonl").open("a") as f:
            f.write(json.dumps(log) + "\n")


if __name__ == "__main__":
    main()
