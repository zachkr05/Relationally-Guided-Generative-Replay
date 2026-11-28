"""
Evaluate the policy (or the scripted expert) on scenarios (base + novel) using the reserved evaluation seeds

    python evaluate_policy.py --expert --out results/expert.json                 # best score to expect
    python evaluate_policy.py --ckpt checkpoint/base.pt --out results/base.json
    python evaluate_policy.py --ckpt checkpoint/base.pt --only base_red_cube --episodes 3 --view
    python evaluate_policy.py --compare results/base.json results/ft_heavy.json  # forgetting table

Failed episodes are labelled:
    never_grasped   the cube was never held between both fingers
    held_at_end     still holding the cube when time ran out
    dropped         grasped at some point, then let go away from the goal
    released_off    released near the pad but outside the success radius
"""
import argparse
import json
import os
import time

import numpy as np

from pick_place_env import SCENARIOS, PickPlaceEnv, ScriptedExpert
from train_behavior_cloning import load_policy, policy_features

EVAL_SEED_OFFSET = 500_000


class ExpertAdapter:
    """Lets the scripted expert be evaluated through the same loop as a learned policy."""
    def __init__(self, env):
        self.expert = ScriptedExpert(env, noise=0.0)

    def act(self, obs):
        return self.expert.act(obs)


def rollout(env, policy, graph, obs, viewer=None, expert=False):
    ever_grasped = False
    done, info = False, {"success": False}
    agent = ExpertAdapter(env) if expert else None
    while not done:
        if expert:
            action = agent.act(obs)
        else:
            action = policy.act(policy_features(env.state_vector(obs), graph))
        obs, _, done, info = env.step(action)
        ever_grasped = ever_grasped or env.is_grasped()
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(env.N_SUBSTEPS * env.model.opt.timestep)

    success = bool(info["success"])
    if success:
        outcome = "success"
    elif not ever_grasped:
        outcome = "never_grasped"
    elif env.is_grasped():
        outcome = "held_at_end"
    else:
        d = np.linalg.norm(env.obj_pos()[:2] - env.layout["goal"])
        outcome = "released_off" if d < 0.10 else "dropped"
    return success, env.t, outcome


def evaluate(policy, names, n_episodes, view=False, expert=False):
    results = {}
    for name in names:
        k = list(SCENARIOS).index(name)
        env = PickPlaceEnv(name)
        succ, lens, outcomes = [], [], {}
        for i in range(n_episodes):
            env.rng = np.random.default_rng(EVAL_SEED_OFFSET + k * 1000 + i)
            obs = env.reset()
            graph = env.scene_graph()
            if view:
                import mujoco.viewer
                with mujoco.viewer.launch_passive(env.model, env.data) as v:
                    s, t, o = rollout(env, policy, graph, obs, viewer=v, expert=expert)
            else:
                s, t, o = rollout(env, policy, graph, obs, expert=expert)
            succ.append(s)
            lens.append(t)
            outcomes[o] = outcomes.get(o, 0) + 1
        results[name] = {"success": float(np.mean(succ)), "n": n_episodes,
                         "mean_steps": float(np.mean(lens)), "outcomes": outcomes}
        fails = {o: c for o, c in outcomes.items() if o != "success"}
        print(f"  {name:28s} success {results[name]['success']:5.0%}   "
              f"mean steps {results[name]['mean_steps']:4.0f}   failures {fails}")
    return results


def summarize(results):
    base = [v["success"] for k, v in results.items() if k.startswith("base_")]
    novel = [v["success"] for k, v in results.items() if k.startswith("novel_")]
    return {"base_mean": float(np.mean(base)) if base else None,
            "novel_mean": float(np.mean(novel)) if novel else None}


def compare(paths):
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append(json.load(f))
    names = list(runs[0]["scenarios"])
    labels = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    w = max(12, *map(len, labels))
    print(f"{'scenario':28s}" + "".join(f"{l:>{w + 2}s}" for l in labels))
    for n in names:
        print(f"{n:28s}" + "".join(f"{r['scenarios'].get(n, {}).get('success', float('nan')):>{w + 2}.0%}"
                                   for r in runs))
    fmt = lambda v: f"{v:>{w + 2}.0%}" if v is not None else f"{'-':>{w + 2}s}"
    for key in ("base_mean", "novel_mean"):
        print(f"{key:28s}" + "".join(fmt(r["summary"][key]) for r in runs))
    b0 = runs[0]["summary"]["base_mean"]
    for l, r in zip(labels[1:], runs[1:]):
        b1 = r["summary"]["base_mean"]
        if b0 is not None and b1 is not None:
            print(f"forgetting ({labels[0]} -> {l}): base success change = {b1 - b0:+.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--expert", action="store_true", help="evaluate the scripted expert (no noise)")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--only", nargs="*", help="restrict to these scenarios")
    ap.add_argument("--out", help="where to save results json")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--compare", nargs="+", help="results json files; first one is the reference")
    args = ap.parse_args()

    if args.compare:
        compare(args.compare)
        return
    if not args.ckpt and not args.expert:
        raise SystemExit("give --ckpt, --expert or --compare")

    policy, meta = (None, {"expert": True}) if args.expert else load_policy(args.ckpt)
    names = args.only or list(SCENARIOS)
    label = "scripted expert" if args.expert else args.ckpt
    print(f"evaluating {label} on {len(names)} scenarios x {args.episodes} episodes")
    results = evaluate(policy, names, args.episodes, view=args.view, expert=args.expert)
    summary = summarize(results)
    print(f"base mean {summary['base_mean']:.0%}   novel mean {summary['novel_mean']:.0%}"
          if summary["base_mean"] is not None and summary["novel_mean"] is not None else summary)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"ckpt": args.ckpt, "meta": meta, "scenarios": results, "summary": summary}, f, indent=2)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
