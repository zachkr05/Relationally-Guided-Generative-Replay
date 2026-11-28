"""
State-only behaviour cloning for pick-and-place

Policy input (16 dims):
    gripper state (4)  = grip xyz, finger opening                         from the .npz 'state'
    target start xyz (3), goal xyz (3)                                    from the _graph.json
    target - grip (3), goal - grip (3)                                    relative vectors (easier to learn)
Output: dx, dy, dz in [-1, 1] (MSE) and a gripper logit (BCE).

The last gripper command (state[4]) is deliberately NOT an input: it equals the next command on
~99% of steps, so a policy that sees it learns to copy it and never starts closing or opening
(the "copycat" problem in behaviour cloning).
"""

import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn

FEAT_DIM = 16
STD_FLOOR = 0.01   # metres; minimum spread used to normalise each input

# Features: shared by training and evaluation so they cannot drift apart
def graph_context(graph):
    target = next(n for n in graph["nodes"] if n.get("is_target"))
    goal = next(n for n in graph["nodes"] if n["id"] == "goal_pad")
    return np.asarray(target["pos"], np.float32), np.asarray(goal["pos"], np.float32)


def policy_features(state, graph):
    """state: (5,) or (T, 5) gripper state; graph: scene graph saved at episode start."""
    state = np.asarray(state, np.float32)
    single = state.ndim == 1
    state = np.atleast_2d(state)[:, :4]          # drop the last gripper command
    tgt, goal = graph_context(graph)
    grip = state[:, :3]
    T = len(state)
    feats = np.concatenate([state, np.tile(tgt, (T, 1)), np.tile(goal, (T, 1)),
                            tgt - grip, goal - grip], axis=1)
    return feats[0] if single else feats


# Data
def find_episodes(dirs):
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, "**", "ep*.npz"), recursive=True))
    if not files:
        raise SystemExit(f"no ep*.npz files found under {dirs}")
    return files


def transition_weights(grip, weight, window):
    """Per-step weight for the gripper loss: `weight` within `window` steps of an open/close switch.

    Each demo switches the gripper only twice (close at the cube, open at the goal), so those few
    steps are swamped by the hundreds of 'keep doing the same thing' steps. Upweighting them makes
    the policy actually learn WHEN to close and, above all, when to let go.
    """
    w = np.ones(len(grip), np.float32)
    switches = np.flatnonzero(np.diff(grip > 0.5)) + 1      # first step with the new command
    for s in switches:
        w[max(0, s - window): s + window + 1] = weight
    return w


def load_episodes(files, transition_weight=1.0, window=3):
    """Returns X (T, FEAT_DIM) and A (T, 5): the 4 action dims plus a gripper-loss weight column."""
    X, A = [], []
    for f in files:
        z = np.load(f)
        with open(f[:-4] + "_graph.json") as fh:
            graph = json.load(fh)
        act = z["action"].astype(np.float32)
        w = transition_weights(act[:, 3], transition_weight, window)
        X.append(policy_features(z["state"], graph))
        A.append(np.concatenate([act, w[:, None]], axis=1))
    return np.concatenate(X), np.concatenate(A)


# Model
class BCPolicy(nn.Module):
    def __init__(self, in_dim=FEAT_DIM, hidden=256):
        super().__init__()
        self.in_dim, self.hidden = in_dim, hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 4),
        )
        # input normalisation; fixed from BASE data and kept during fine-tuning
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))

    def forward(self, x):
        return self.net((x - self.x_mean) / self.x_std)

    @torch.no_grad()
    def act(self, feat):
        out = self(torch.as_tensor(feat, dtype=torch.float32)[None])[0].numpy()
        move = np.clip(out[:3], -1, 1)
        grip = float(out[3] > 0.0)
        return np.r_[move, grip]


def save_policy(policy, path, meta):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"state_dict": policy.state_dict(), "in_dim": policy.in_dim,
                "hidden": policy.hidden, "meta": meta}, path)


def load_policy(path):
    ck = torch.load(path, map_location="cpu")
    if ck["in_dim"] != FEAT_DIM:
        raise SystemExit(f"{path} was trained with {ck['in_dim']} inputs but the current features have "
                         f"{FEAT_DIM}; retrain it with this version of train_behavior_cloning.py")
    policy = BCPolicy(ck["in_dim"], ck["hidden"])
    policy.load_state_dict(ck["state_dict"])
    policy.eval()
    return policy, ck.get("meta", {})


# Training
def bc_loss(policy, x, a, grip_weight=1.0):
    out = policy(x)
    move_loss = nn.functional.mse_loss(out[:, :3], a[:, :3])
    w = a[:, 4] if a.shape[1] > 4 else torch.ones_like(a[:, 3])
    grip_loss = (nn.functional.binary_cross_entropy_with_logits(out[:, 3], a[:, 3], reduction="none")
                 * w).sum() / w.sum()
    return move_loss + grip_weight * grip_loss, move_loss.item(), grip_loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="dirs with ep*.npz (searched recursively)")
    ap.add_argument("--replay", nargs="*", default=[], help="extra dirs mixed in as replay data")
    ap.add_argument("--replay-ratio", type=float, default=0.5, help="fraction of each batch from replay")
    ap.add_argument("--init", help="checkpoint to fine-tune from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--val-frac", type=float, default=0.1, help="episodes held out for validation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--transition-weight", type=float, default=10.0,
                    help="gripper-loss weight on steps near an open/close switch (1 = off)")
    ap.add_argument("--transition-window", type=int, default=3,
                    help="steps on each side of a switch that get the extra weight")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # split by EPISODE
    files = find_episodes(args.data)
    rng.shuffle(files)
    n_val = int(len(files) * args.val_frac) if len(files) >= 10 else 0
    val_files, train_files = files[:n_val], files[n_val:]
    tw = (args.transition_weight, args.transition_window)
    X, A = load_episodes(train_files, *tw)
    Xv, Av = load_episodes(val_files, *tw) if val_files else (None, None)
    print(f"train: {len(train_files)} episodes / {len(X)} steps   val: {len(val_files)} episodes")

    Xr = Ar = None
    if args.replay:
        Xr, Ar = load_episodes(find_episodes(args.replay), *tw)
        print(f"replay: {len(Xr)} steps, ratio {args.replay_ratio}")

    if args.init:
        policy, meta = load_policy(args.init)
        policy.train()
        print(f"fine-tuning from {args.init} (keeping its input normalisation)")
    else:
        policy = BCPolicy(FEAT_DIM, args.hidden)
        policy.x_mean.copy_(torch.as_tensor(X.mean(0)))
        # floor the spread at STD_FLOOR: an input that never varies in the base data (e.g. the cube's
        # start height, always 0.44 m) would otherwise be divided by ~0 and explode for any new value
        policy.x_std.copy_(torch.as_tensor(np.maximum(X.std(0), STD_FLOOR)))
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

    X_t, A_t = torch.as_tensor(X), torch.as_tensor(A)
    steps_per_epoch = max(1, len(X) // args.batch)
    for epoch in range(1, args.epochs + 1):
        policy.train()
        tot = mv = gr = 0.0
        for _ in range(steps_per_epoch):
            if Xr is not None:
                n_rep = int(args.batch * args.replay_ratio)
                i = rng.integers(0, len(X), args.batch - n_rep)
                j = rng.integers(0, len(Xr), n_rep)
                xb = torch.as_tensor(np.concatenate([X[i], Xr[j]]))
                ab = torch.as_tensor(np.concatenate([A[i], Ar[j]]))
            else:
                i = torch.as_tensor(rng.integers(0, len(X), args.batch))
                xb, ab = X_t[i], A_t[i]
            loss, m, g = bc_loss(policy, xb, ab)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, mv, gr = tot + loss.item(), mv + m, gr + g
        if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            msg = (f"epoch {epoch:4d}  loss {tot / steps_per_epoch:.4f} "
                   f"(move {mv / steps_per_epoch:.4f}, grip {gr / steps_per_epoch:.4f})")
            if Xv is not None:
                policy.eval()
                with torch.no_grad():
                    vl, vm, vg = bc_loss(policy, torch.as_tensor(Xv), torch.as_tensor(Av))
                msg += f"   val {vl.item():.4f} (move {vm:.4f}, grip {vg:.4f})"
            print(msg)

    save_policy(policy, args.out, {"data": args.data, "replay": args.replay, "init": args.init,
                                   "epochs": args.epochs, "lr": args.lr})
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()