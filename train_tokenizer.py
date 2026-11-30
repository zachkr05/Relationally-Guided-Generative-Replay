"""Train MemoryTokenizer as an autoencoder for generative replay.

MemoryTokenizer has no loss of its own. Here it is paired with MemoryDecoder, which must
rebuild each episode from the memory tokens alone (one token per `stride` steps plus the
last step): robot state, the action taken at each step, contacts, node poses and
scene-graph relations. Replay needs exactly that, since sampled memory tokens have to
decode back into usable experience. A small auxiliary head predicts episode success
from the non-final tokens, so the memory keeps outcome-relevant information. Linear
probes on detached tokens report how well the tokens encode the expert's strategy; they
do not train the tokenizer.

    python train_tokenizer.py --data data/memory_train --out checkpoint/tokenizer
    python train_tokenizer.py --data data/memory_train --out checkpoint/tokenizer --resume
    python train_tokenizer.py --data data/memory_train --scenarios base --out checkpoint/tok_base
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from memory_dataset import (MODES, NODE_CONT, ROUTES, MemoryEpisodes, collate_episodes,
                            feature_stats, normalize_)
from models.memoryDecoder import MemoryDecoder
from models.memoryTokenizer import MemoryTokenizer

REL = slice(4, 12)        # relation flags inside the edge features
CONTACT_TYPES = 6
# Node positions get their own term: replay needs them, and inside one averaged node loss
# they were swamped by the orientation/size/mass columns (orientation is mostly jitter).
RECON_KEYS = ("state", "grip_cmd", "action", "action_grip", "node_pos", "node_attr",
              "contacts", "relations")
POS = slice(NODE_CONT.start, NODE_CONT.start + 3)   # x y z inside the node features


def build_models(cfg):
    tok = MemoryTokenizer(cfg["node_dim"], cfg["edge_dim"], cfg["state_dim"], cfg["action_dim"],
                          cfg["contact_dim"], reward_dim=1, d_model=cfg["d_model"],
                          max_steps=cfg["max_steps"], stride=cfg["stride"],
                          num_layers=cfg["layers"], dropout=cfg["dropout"])
    dec = MemoryDecoder(cfg["max_nodes"], NODE_CONT.stop - NODE_CONT.start, REL.stop - REL.start,
                        CONTACT_TYPES, state_dim=cfg["state_dim"], action_dim=cfg["action_dim"],
                        d_model=cfg["d_model"], num_layers=cfg["dec_layers"],
                        max_steps=cfg["max_steps"], dropout=cfg["dropout"])
    d = cfg["d_model"]
    aux = nn.ModuleDict({"success": nn.Linear(d, 1),
                         "probe_mode": nn.Linear(d, len(MODES)),
                         "probe_route": nn.Linear(d, len(ROUTES))})
    return tok, dec, aux


def load_tokenizer(path, device="cpu"):
    """Load a trained tokenizer and decoder for replay: returns (tokenizer, decoder, stats, cfg)."""
    ck = torch.load(path, map_location=device)
    tok, dec, _ = build_models(ck["cfg"])
    tok.load_state_dict(ck["tokenizer"])
    dec.load_state_dict(ck["decoder"])
    return tok.to(device).eval(), dec.to(device).eval(), ck["stats"], ck["cfg"]


def masked_mean(x, mask):
    m = mask.to(x.dtype)
    while m.dim() < x.dim():
        m = m.unsqueeze(-1)
    m = m.expand_as(x)
    return (x * m).sum() / m.sum().clamp_min(1.0)


def compute_losses(models, batch, success_weight):
    tok, dec, aux = models
    sm, nm, em = batch["step_mask"], batch["node_mask"], batch["edge_mask"]
    out = tok(batch["nodes"], batch["edges"], batch["state"], batch["prev_action"],
              batch["contacts"], batch["reward"], nm, em, batch["timestamps"], step_mask=sm)
    T, N = sm.shape[1], nm.shape[2]
    pred = dec(out["memory"], out["memory_index"], out["memory_mask"], T, step_mask=sm)

    act = torch.zeros_like(batch["prev_action"])        # action taken at t = prev_action[t + 1]
    act[:, :-1] = batch["prev_action"][:, 1:]
    act_mask = torch.zeros_like(sm)
    act_mask[:, :-1] = sm[:, 1:]
    contacts = batch["contacts"].unflatten(-1, (N, CONTACT_TYPES))
    bce, mse = F.binary_cross_entropy_with_logits, F.mse_loss
    losses = {
        "state": masked_mean(mse(pred["state"][..., :4], batch["state"][..., :4], reduction="none"), sm),
        "grip_cmd": masked_mean(bce(pred["state"][..., 4], batch["state"][..., 4], reduction="none"), sm),
        "action": masked_mean(mse(pred["action"][..., :3], act[..., :3], reduction="none"), act_mask),
        "action_grip": masked_mean(bce(pred["action"][..., 3], act[..., 3], reduction="none"), act_mask),
        "node_pos": masked_mean(mse(pred["node_cont"][..., :3], batch["nodes"][..., POS],
                                    reduction="none"), nm),
        "node_attr": masked_mean(mse(pred["node_cont"][..., 3:],
                                     batch["nodes"][..., POS.stop:NODE_CONT.stop], reduction="none"), nm),
        "contacts": masked_mean(bce(pred["contact_logits"], contacts, reduction="none"), nm),
        "relations": masked_mean(bce(pred["relation_logits"], batch["edges"][..., REL],
                                     reduction="none"), em),
    }

    mem, mmask = out["memory"], out["memory_mask"]
    n_tok = mmask.sum(1)
    k = torch.arange(mmask.shape[1], device=mmask.device)
    early = mmask & (k.unsqueeze(0) < (n_tok - 1).unsqueeze(1))   # the last token saw the final reward
    success = batch["success"].float()
    succ_logits = aux["success"](mem).squeeze(-1)                   # (B, K)
    losses["success"] = masked_mean(
        bce(succ_logits, success.unsqueeze(1).expand_as(succ_logits), reduction="none"), early)

    pooled = ((mem * mmask.unsqueeze(-1)).sum(1) / n_tok.clamp_min(1).unsqueeze(1)).detach()
    probe_loss, metrics = 0.0, {}
    for name, key in (("probe_mode", "mode"), ("probe_route", "realized_route")):
        target, logits = batch[key], aux[name](pooled)
        valid = target >= 0
        if valid.any():
            probe_loss = probe_loss + F.cross_entropy(logits[valid], target[valid])
            metrics[name + "_acc"] = ((logits.argmax(-1) == target)[valid].float().mean().item(),
                                      int(valid.sum()))
    first = early[:, 0]
    if first.any():
        metrics["success_acc_token1"] = (((succ_logits[:, 0] > 0) == batch["success"])[first]
                                         .float().mean().item(), int(first.sum()))
        last_early = succ_logits.gather(1, (n_tok - 2).clamp_min(0).unsqueeze(1)).squeeze(1)
        metrics["success_acc_last"] = (((last_early > 0) == batch["success"])[first]
                                       .float().mean().item(), int(first.sum()))
    with torch.no_grad():
        p, y, m = pred["relation_logits"] > 0, batch["edges"][..., REL] > 0.5, em.unsqueeze(-1)
        metrics["rel_counts"] = ((p & y & m).sum().item(), (p & ~y & m).sum().item(),
                                 (~p & y & m).sum().item())
    total = sum(losses[k] for k in RECON_KEYS) + success_weight * losses["success"] + probe_loss
    return total, losses, metrics


def run_epoch(models, loader, device, stats, success_weight, opt=None, sched=None, clip=1.0):
    training = opt is not None
    for m in models:
        m.train(training)
    sums, accs, n, rel = {}, {}, 0, [0, 0, 0]
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = normalize_({k: v.to(device, non_blocking=True) for k, v in batch.items()}, stats)
            total, losses, metrics = compute_losses(models, batch, success_weight)
            if training:
                opt.zero_grad(set_to_none=True)
                total.backward()
                nn.utils.clip_grad_norm_([p for m in models for p in m.parameters()], clip)
                opt.step()
                sched.step()
            n += 1
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            for k, v in metrics.items():
                if k == "rel_counts":
                    rel = [a + b for a, b in zip(rel, v)]
                else:
                    a = accs.setdefault(k, [0.0, 0])
                    a[0] += v[0] * v[1]
                    a[1] += v[1]
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["recon"] = sum(out[k] for k in RECON_KEYS)
    out.update({k: s / max(c, 1) for k, (s, c) in accs.items()})
    out["relation_f1"] = 2 * rel[0] / max(2 * rel[0] + rel[1] + rel[2], 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data_generator.py output directory")
    ap.add_argument("--out", required=True, help="checkpoint directory")
    ap.add_argument("--scenarios", default="all", help="all, base, novel, or comma-separated names")
    ap.add_argument("--stats", help="feature_stats.json to reuse (e.g. the base run's); default: computed on train")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of total steps")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4, help="tokenizer transformer layers")
    ap.add_argument("--dec-layers", type=int, default=2)
    ap.add_argument("--stride", type=int, default=8, help="steps per memory token")
    ap.add_argument("--max-steps", type=int, default=512, help="must exceed the longest episode")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--success-weight", type=float, default=0.1)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = json.loads((Path(args.data) / "dataset_config.json").read_text())
    if args.scenarios == "all":
        scenarios = None
    elif args.scenarios in ("base", "novel"):
        scenarios = [s for s in data_cfg["scenario_names"] if s.startswith(args.scenarios + "_")]
    else:
        scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    train_ds = MemoryEpisodes(args.data, "train", args.val_frac, scenarios=scenarios)
    val_ds = MemoryEpisodes(args.data, "val", args.val_frac, scenarios=scenarios)
    pin = args.device.startswith("cuda")
    kw = dict(batch_size=args.batch, collate_fn=collate_episodes, num_workers=args.workers,
              pin_memory=pin, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)

    cfg = {k: data_cfg[k] for k in ("node_dim", "edge_dim", "state_dim", "action_dim",
                                    "contact_dim", "max_nodes")}
    cfg.update(d_model=args.d_model, layers=args.layers, dec_layers=args.dec_layers,
               stride=args.stride, max_steps=args.max_steps, dropout=args.dropout)
    models = tuple(m.to(args.device) for m in build_models(cfg))
    params = [p for m in models for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    warm = max(1, int(args.warmup * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))

    start, best = 1, float("inf")
    last = out_dir / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location=args.device)
        for m, key in zip(models, ("tokenizer", "decoder", "aux")):
            m.load_state_dict(ck[key])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, best, stats = ck["epoch"] + 1, ck["best_val"], ck["stats"]
        print(f"resumed from {last} at epoch {ck['epoch']}")
    else:
        stats = json.loads(Path(args.stats).read_text()) if args.stats else feature_stats(train_ds)
    (out_dir / "feature_stats.json").write_text(json.dumps(stats))

    succ = sum(r["success"] for r in val_ds.rows) / len(val_ds)
    n_params = sum(p.numel() for p in models[0].parameters())
    print(f"train {len(train_ds)} / val {len(val_ds)} episodes | tokenizer {n_params / 1e6:.2f}M params | "
          f"val baselines: success majority {max(succ, 1 - succ):.2f}, mode chance {1 / len(MODES):.2f}, "
          f"route chance {1 / len(ROUTES):.2f}; normalized MSE 1.0 = predicting the mean", flush=True)

    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(models, train_loader, args.device, stats, args.success_weight, opt, sched)
        va = run_epoch(models, val_loader, args.device, stats, args.success_weight)
        print(f"epoch {epoch:3d} {time.time() - t0:5.0f}s | recon train {tr['recon']:.3f} val {va['recon']:.3f} "
              f"| val state {va['state']:.3f} node_pos {va['node_pos']:.3f} action {va['action']:.4f} "
              f"rel-F1 {va['relation_f1']:.3f} | success token1/last {va.get('success_acc_token1', float('nan')):.2f}"
              f"/{va.get('success_acc_last', float('nan')):.2f} "
              f"| probe mode {va.get('probe_mode_acc', float('nan')):.2f} "
              f"route {va.get('probe_route_acc', float('nan')):.2f}", flush=True)
        best = min(best, va["recon"])
        ck = {"tokenizer": models[0].state_dict(), "decoder": models[1].state_dict(),
              "aux": models[2].state_dict(), "optimizer": opt.state_dict(),
              "scheduler": sched.state_dict(), "epoch": epoch, "best_val": best,
              "cfg": cfg, "stats": stats, "val": va, "args": vars(args)}
        torch.save(ck, last)
        if va["recon"] <= best:
            torch.save(ck, out_dir / "best.pt")
        with (out_dir / "log.jsonl").open("a") as f:
            f.write(json.dumps({"epoch": epoch, "train": tr, "val": va}) + "\n")


if __name__ == "__main__":
    main()
