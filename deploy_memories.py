"""Deploy the memory model in the simulator before and after a continual update, and film it.

render_memories.py shows what the model recalls, with the gripper and cube placed by hand. Here the robot acts and
physics decides. For each attempt the model gets the start of the scene (G0, and I0 if it uses images) and generates
one memory; the frozen decoder turns it into a gripper path with open/close commands. The robot follows that path: at
every step it moves towards the remembered gripper position, at most 1 cm. It never looks at the cube and no expert
helps, so a wrong memory misses the cube. Success is the simulator's own test: the task done and the cube released.

    MUJOCO_GL=egl python deploy_memories.py --before checkpoint/diffusion/best.pt \
        --after checkpoint/swapped_ours_hold_2000_s0/last.pt --novel data/novel_scene_swapped

    # several new scenes, for example the trained layout (a) and the unseen one (b) of a complex scenario
    MUJOCO_GL=egl python deploy_memories.py --after checkpoint/complex/stack_two_ours_s0/last.pt \
        --novel data/complex/stack_two_a data/complex/stack_two_b --out videos/deploy/stack_two

Writes to OUT:
  <new scene>.mp4   one video per --novel scene; every column is another attempt on that scene
  old_scenes.mp4    every column is another old training scene, to see whether the update broke it
  deploy.json       success of every attempt
plus a PNG of each video's last frame. Attempts are shown in the order they were drawn, never picked by outcome.

"expert via tokenizer" in the output is the success of the scene's own successful expert episodes after one pass through
the frozen tokenizer, deployed the same way. The update does not change the tokenizer, so if this is near zero, even a
memory that reproduces the expert's tokens exactly would fail. It is a guide and not a strict upper bound: a generated
memory can still succeed, now and then, where the encoded expert episodes do not. Following the recorded expert paths
succeeds in 97 to 100% of episodes, still in 62 to 100% if the path is shifted by 2 cm, and never at 4 cm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from collect_ood_episodes import LayoutEnv, swap
from complex_scenarios import TASKS, ComplexEnv
from memory_dataset import scene_split
from render_memories import write_video
from sample_memories import POS, decode, load_diffusion_checkpoint, load_scene, physical
from train_diffusion import GOAL, TARGET, load_frozen_tokenizer

SETTLE = 25         # steps the last command is held after the memory ends (0.5 s)
REACH = 0.01        # metres the gripper can move per step


class Memory:
    """A diffusion checkpoint with its frozen tokenizer: the start of a scene in, gripper plans out."""

    def __init__(self, path: Path, dev: str):
        self.dev, self.path = dev, path
        self.model, self.ck = load_diffusion_checkpoint(path, dev)
        self.tok, self.dec, _, self.stats, _ = load_frozen_tokenizer(Path(self.ck["tokenizer"]), dev)
        self.mu, self.sd = self.ck["token_mean"].to(dev), self.ck["token_std"].to(dev)
        self.stride, self.use_image = self.ck["cfg"]["stride"], self.ck["cfg"]["image_size"] is not None

    def scene(self, root: Path, scene_id: str | None) -> dict:
        scene = load_scene(root, scene_id, self.tok, self.stats, self.ck.get("args", {}).get("camera", "front"), self.dev)
        if self.use_image and scene["image"] is None:
            raise SystemExit(f"{self.path} conditions on images but {root} has none")
        return scene

    def plans(self, scene: dict, tokens, mask, lengths) -> list:
        raw = scene["raw0"]
        p = physical(decode(self.dec, tokens, mask, lengths, self.stride), self.stats, lengths, raw["node_mask"], raw["edge_mask"])
        return [{"path": p["grip_xyz"][i, :n].cpu().numpy(), "open": p["action"][i, :n - 1, 3].cpu().numpy()}
                for i, n in enumerate(lengths.tolist())]

    @torch.no_grad()
    def recall(self, scene: dict, n: int, pool: list, seed: int, args) -> list:
        """n plans for a scene. pool: episode lengths to draw from. The same seed gives both models the same noise."""
        gen = np.random.default_rng(seed)
        lengths = torch.tensor(gen.choice(pool, n), device=self.dev)
        torch.manual_seed(seed)
        rep = lambda x: x.expand(n, *x.shape[1:]).contiguous()                # noqa: E731
        cond, cmask = self.model.condition(*(rep(x) for x in scene["graph"]), rep(scene["image"]) if self.use_image else None)
        x0, mask, lengths = self.model.sample(cond, cmask, args.sample_steps, args.guidance, lengths=lengths)
        return self.plans(scene, (x0 * self.sd + self.mu) * mask.unsqueeze(-1), mask, lengths)

    @torch.no_grad()
    def round_trip(self, scene: dict) -> list:
        """Plans from the scene's own successful episodes, encoded and decoded by the frozen tokenizer."""
        plans = self.plans(scene, scene["tokens"], scene["tok_mask"], scene["lengths"])
        return [p for p, good in zip(plans, scene["success"].tolist()) if good]


def make_env(row: dict, layout: str):
    """The scene's simulator, rebuilt from its seed."""
    if row["scenario"] in TASKS:
        return ComplexEnv(row["scenario"])
    return LayoutEnv(row["scenario"], swap if layout == "swapped" else None)


def start(env, row: dict):
    env.rng = np.random.default_rng(row["scene_seed"])
    return env.reset()


def check_layout(env, scene: dict, name: str):
    """The rebuilt scene has to be the recorded one, or every result below is about another scene."""
    nodes = scene["raw0"]["nodes"].cpu().numpy()
    off = max(np.abs(nodes[GOAL, POS][:2] - env.layout["goal"]).max(), np.abs(nodes[TARGET, POS] - env.obj_pos()).max())
    if off > 0.002:
        raise SystemExit(f"{name}: the rebuilt scene is {100 * off:.1f} cm off the recorded one")


def deploy(env, row: dict, plan: dict) -> dict:
    """Follows one plan in physics. Returns the simulator states (for the video) and whether the task got done."""
    obs = start(env, row)
    path, command = plan["path"], plan["open"]
    env.max_steps = len(path) + SETTLE
    states, done = [env.data.qpos.copy()], False
    for t in range(env.max_steps):
        move = (path[min(t + 1, len(path) - 1)] - obs["grip_pos"]) / REACH
        obs, _, done, info = env.step(np.r_[np.clip(move, -1, 1), command[min(t, len(command) - 1)]])
        states.append(env.data.qpos.copy())
        if done:
            break
    # write_video() reads the length from "grip" and the verdict from "on_goal"
    return {"grip": states, "on_goal": bool(info["success"]), "row": row, "model": env.model}


class Film:
    """Renders recorded simulator states. Columns may show different scenes, so there is one renderer per model."""

    def __init__(self, width: int, height: int):
        self.size, self.open = (height, width), {}
        self.camera = mujoco.MjvCamera()                                       # same view as render_memories.py
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = (0.45, 0.0, 0.47)
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 180.0, -45.0, 0.95

    def render(self, episode: dict, t: int) -> np.ndarray:
        key = str(episode["row"]["scene_id"])
        if key not in self.open:                                               # one scene = one model, whoever deployed on it
            model = episode["model"]
            self.open[key] = model, mujoco.MjData(model), mujoco.Renderer(model, *self.size)
        model, data, renderer = self.open[key]
        data.qpos[:] = episode["grip"][min(t, len(episode["grip"]) - 1)]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=self.camera)
        return renderer.render()

    def close(self):
        for _, _, renderer in self.open.values():
            renderer.close()
        self.open = {}


def rate(episodes: list) -> str:
    good = sum(e["on_goal"] for e in episodes)
    return f"{good}/{len(episodes)} ({good / len(episodes):.0%})" if episodes else "no successful episode to test"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", type=Path, default=Path("checkpoint/diffusion/best.pt"))
    ap.add_argument("--after", type=Path, required=True, help="the updated checkpoint (train_continual.py output)")
    ap.add_argument("--novel", type=Path, nargs="+", default=[Path("data/novel_scene_swapped")],
                    help="new scenes: collect_novel_scene.py or collect_complex_scene.py output")
    ap.add_argument("--train-data", type=Path, help="default: the before model's training data")
    ap.add_argument("--attempts", type=int, default=50, help="deployments per model on each new scene")
    ap.add_argument("--old-scenes", type=int, default=20, help="random old training scenes to deploy on; 0 = skip")
    ap.add_argument("--old-attempts", type=int, default=5, help="deployments per model on each old scene")
    ap.add_argument("--show", type=int, default=5, help="columns per video")
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--fps", type=int, default=25, help="one simulation step per frame, so 25 is half of real speed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("videos/deploy"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models = {"before": Memory(args.before, args.device), "after": Memory(args.after, args.device)}
    before = models["before"]
    if Path(before.ck["tokenizer"]).resolve() != Path(models["after"].ck["tokenizer"]).resolve():
        raise SystemExit("the two checkpoints use different tokenizers; --after must be an update of --before")
    root = args.train_data or Path(before.ck["args"]["data"])
    val_frac = before.ck["args"].get("val_frac", 0.1)
    trained = [json.loads(line) for line in (root / "manifest.jsonl").open()]
    trained = [r for r in trained if scene_split(r["scene_id"], val_frac) == "train"]
    update = models["after"].ck.get("continual") or {}
    replay = {"real": "stored old memories", "generative": "generated old memories", "none": "no replay"}.get(update.get("replay"), "?")
    note = (f"Update: {update.get('steps', '?')} steps on {update.get('novel_scene', 'the new scene')}, {replay}. Attempts are shown in the "
            f"order drawn, not picked by outcome.\nEach attempt generates one memory of the scene; the robot follows its gripper path in "
            f"physics, without looking at the cube.")
    film, report = Film(args.width, args.height), {"before": str(args.before), "after": str(args.after), "update": {
        k: v for k, v in update.items() if isinstance(v, (int, float, str, bool))}, "scenes": {}}

    def lengths_for(scenario, scene):
        same = [r["num_observations"] for r in trained if r["scenario"] == scenario]
        return same or scene["lengths"].tolist()                              # as in train_continual.py

    def attempts(folder, scene_id, layout, n, seed, name):
        """Both models on one scene, with the same noise and lengths, plus the expert episodes via the tokenizer."""
        scene = before.scene(folder, scene_id)
        row = scene["rows"][0]
        env = make_env(row, layout)
        start(env, row)
        check_layout(env, scene, name)
        pool = lengths_for(row["scenario"], scene)
        out = {k: [deploy(env, row, p) for p in m.recall(scene, n, pool, seed, args)] for k, m in models.items()}
        return out, [deploy(env, row, p) for p in before.round_trip(scene)]

    def finish(name, heading, done, expert, shown):
        report["scenes"][name] = {**{k: [e["on_goal"] for e in v] for k, v in done.items()}, "expert_via_tokenizer": [e["on_goal"] for e in expert]}
        title = (f"{heading}: the robot acting on its memory, before and after the update",
                 f"task done: before {rate(done['before'])}, after {rate(done['after'])} | expert via tokenizer {rate(expert)}")
        path = write_video(args.out / name, film, title, [("before\nthe update", shown["before"]), ("after\nthe update", shown["after"])],
                           note, args, captions=("task done", "failed"))
        film.close()
        print(f"{heading}\n  before {rate(done['before'])}   after {rate(done['after'])}   expert via tokenizer {rate(expert)}\n  -> {path}", flush=True)
        if expert and not any(e["on_goal"] for e in expert):
            print("  warning: expert episodes fail after the tokenizer here, so a low score may be its fault and not the update's")

    for folder in args.novel:
        layout = json.loads((folder / "dataset_config.json").read_text()).get("layout", "training")
        done, expert = attempts(folder, None, layout, args.attempts, args.seed, folder.name)
        finish(folder.name, f"New scene {folder.name}", done, expert, {k: v[:args.show] for k, v in done.items()})

    if args.old_scenes:
        ids = sorted({r["scene_id"] for r in trained})
        ids = [ids[i] for i in np.random.default_rng(args.seed).permutation(len(ids))[:args.old_scenes]]
        every, all_expert, shown = {"before": [], "after": []}, [], {"before": [], "after": []}
        for k, scene_id in enumerate(ids):
            done, expert = attempts(root, scene_id, "training", args.old_attempts, args.seed + 1 + k, scene_id)
            all_expert += expert
            for m in done:
                every[m] += done[m]
                shown[m] += done[m][:1] if k < args.show else []
        report["old_scene_ids"] = ids
        finish("old_scenes", f"{len(ids)} old training scenes", every, all_expert, shown)
    (args.out / "deploy.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
