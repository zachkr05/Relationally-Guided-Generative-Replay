"""Video of remembered episodes: real rollouts against memories before and after an update.

The diffusion model does not act; it remembers. Each panel replays one episode in the MuJoCo
scene it belongs to, with the gripper, fingers and cube placed where the episode says they
were at every step (kinematic playback, no physics). Real rollouts replay their recorded
states; memories replay what the tokenizer decodes from sampled memory tokens. The table and
goal pad come from the scene's real layout. Memories are drawn at random, not picked by
outcome, and the title gives the share of all sampled memories that leave the cube on the
scene's real goal pad.

    MUJOCO_GL=egl python render_memories.py --before checkpoint/diffusion/best.pt \
        --after checkpoint/continual_swapped/last.pt --novel data/novel_scene_swapped --out videos

Writes OUT/novel_scene.mp4 and OUT/old_scene.mp4 (animated GIFs if no ffmpeg is found), plus
a PNG of each video's last frame.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from memory_dataset import scene_split
from sample_memories import POS, at_goal, judge, load_diffusion_checkpoint, load_scene
from train_diffusion import GOAL, load_frozen_tokenizer

GREEN, RED, INK, PAPER = (40, 150, 60), (200, 50, 40), (30, 30, 30), (250, 250, 247)


def text_width(text: str, f) -> int:
    try:
        return int(f.getlength(text))
    except AttributeError:                                  # very old Pillow
        return f.getsize(text)[0]


def font(size: int):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                       # Pillow < 10.1
        return ImageFont.load_default()


# ----------------------------------------------------------------------------- episodes

@torch.no_grad()
def remember(diffusion: Path, scene_dir: Path, scene_id: str | None, n: int, train_data: Path | None,
             args, dev: str) -> dict:
    """Sample n memories of one scene from one checkpoint; decode them into trajectories."""
    model, ck = load_diffusion_checkpoint(diffusion, dev)
    cfg, dargs = ck["cfg"], ck.get("args", {})
    mu, sd = ck["token_mean"].to(dev), ck["token_std"].to(dev)
    tok, dec, aux, stats, _ = load_frozen_tokenizer(Path(ck["tokenizer"]), dev)
    scene = load_scene(scene_dir, scene_id, tok, stats, dargs.get("camera", "front"), dev)
    scenario = scene["rows"][0]["scenario"]
    root = train_data or Path(dargs["data"])
    rows = [json.loads(line) for line in (root / "manifest.jsonl").open()]
    pool = [r["num_observations"] for r in rows if r["scenario"] == scenario
            and scene_split(r["scene_id"], dargs.get("val_frac", 0.1)) == "train"]
    torch.manual_seed(args.seed)
    rep = lambda x: x.expand(n, *x.shape[1:]).contiguous()                    # noqa: E731
    uses_image = cfg["image_size"] is not None
    cond, cmask = model.condition(*(rep(x) for x in scene["graph"]), rep(scene["image"]) if uses_image else None)
    lengths = torch.tensor(pool, device=dev)[torch.randint(len(pool), (n,), device=dev)]
    x0, mask, lengths = model.sample(cond, cmask, args.sample_steps, args.guidance, lengths=lengths)
    tokens = (x0 * sd + mu) * mask.unsqueeze(-1)
    syn = judge(dec, aux, stats, tokens, mask, lengths, cfg["stride"], scene["raw0"]["node_mask"],
                scene["raw0"]["edge_mask"])
    on = at_goal(syn["phys"], lengths, scene["raw0"]["nodes"][GOAL, POS][:2])
    p = syn["phys"]
    episodes = [{"grip": p["grip_xyz"][i, :L].cpu().numpy(), "finger": p["finger_qpos"][i, :L].cpu().numpy(),
                 "nodes": p["node_cont"][i, :L, :, :3].cpu().numpy(), "quat": None, "on_goal": bool(on[i])}
                for i, L in enumerate(lengths.tolist())]
    return {"episodes": episodes, "on_goal": float(on.float().mean()), "scene": scene}


def recorded(scene_dir: Path, rows: list) -> list:
    """The real rollouts' recorded states, in the same form as decoded memories."""
    out = []
    for r in rows:
        with np.load(scene_dir / r["npz"]) as z:
            out.append({"grip": z["state"][:, :3], "finger": z["state"][:, 3], "nodes": z["nodes"][:, :, 12:15],
                        "quat": z["nodes"][:, :, 15:19], "on_goal": bool(r["success"])})
    return out


# ----------------------------------------------------------------------------- rendering

class Stage:
    """One scene's MuJoCo model, posed by hand at every frame and rendered from the front camera."""

    def __init__(self, scenario: str, scene_seed: int, layout: str, node_ids: list, width: int, height: int):
        import pick_place_env as ppe
        original = ppe._sample_layout

        def new_layout(sc, rng, min_dist=0.08):                # same rule as collect_novel_scene.py
            lay = original(sc, rng, min_dist)
            if layout == "swapped":
                lay["goal"], lay["target"] = lay["target"].copy(), lay["goal"].copy()
            return lay

        ppe._sample_layout = new_layout
        try:
            env = ppe.PickPlaceEnv(scenario, render=False)
            env.rng = np.random.default_rng(scene_seed)
            env.reset()
        finally:
            ppe._sample_layout = original
        self.env, self.m, self.d = env, env.model, env.data
        self.grip_offset = ppe.GRIP_OFFSET

        def qadr(name):
            return self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)]

        self.hand, self.left, self.right = qadr("hand_jnt"), qadr("left_slide"), qadr("right_slide")
        self.objects = [(qadr(f"{s.name}_jnt"), node_ids.index(s.name)) for s in env.obj_specs]
        self.q0 = self.d.qpos.copy()                           # settled start pose (object orientations)
        self.renderer = mujoco.Renderer(self.m, height, width)
        self.camera = mujoco.MjvCamera()                       # looks down at the table from the front
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = (0.45, 0.0, 0.47)
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 180.0, -45.0, 0.95

    def render(self, ep: dict, t: int) -> np.ndarray:
        t = min(t, len(ep["grip"]) - 1)
        q = self.q0.copy()
        q[self.hand:self.hand + 3] = ep["grip"][t] + np.array([0.0, 0.0, self.grip_offset])
        q[self.hand + 3:self.hand + 7] = (1.0, 0.0, 0.0, 0.0)
        q[self.left] = q[self.right] = float(np.clip(ep["finger"][t], 0.0, 0.045))
        for adr, slot in self.objects:
            q[adr:adr + 3] = ep["nodes"][t, slot]
            if ep["quat"] is not None:                         # memories keep the start orientation
                quat = ep["quat"][t, slot]
                q[adr + 3:adr + 7] = quat / max(np.linalg.norm(quat), 1e-8)
        self.d.qpos[:] = q
        mujoco.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera=self.camera)
        return self.renderer.render()

    def close(self):
        self.renderer.close()


def open_video(path: Path, width: int, height: int, fps: int):
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            exe = None
    if exe is None:
        return None
    return subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(path)],
                            stdin=subprocess.PIPE)


def write_video(path: Path, stage: Stage, title: str, rows: list, note: str, args,
                captions: tuple = ("cube on goal", "cube not on goal")) -> Path:
    """rows: [(label, [episodes])]. Every panel plays its episode, then holds its last frame."""
    W, H, label_w, title_h, cap_h = args.width, args.height, 210, 64, 26
    K = max(len(eps) for _, eps in rows)
    f_title, f_label, f_small = font(20), font(17), font(14)
    notes = note.split("\n")
    text = max([text_width(title[0], f_title), text_width(title[1], f_small)]
               + [text_width(line, f_small) for line in notes]) + 24
    width = (max(label_w + K * W, text) + 1) // 2 * 2
    height = (title_h + len(rows) * (H + cap_h) + 10 + 20 * len(notes) + 1) // 2 * 2
    T = max(len(e["grip"]) for _, eps in rows for e in eps) + args.fps            # hold one second
    proc = open_video(path.with_suffix(".mp4"), width, height, args.fps)
    gif = [] if proc is None else None
    for t in range(T):
        canvas = Image.new("RGB", (width, height), PAPER)
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), title[0], fill=INK, font=f_title)
        draw.text((12, 36), title[1], fill=INK, font=f_small)
        for r, (label, eps) in enumerate(rows):
            y = title_h + r * (H + cap_h)
            for i, line in enumerate(label.split("\n")):
                draw.text((12, y + H // 2 - 18 + 22 * i), line, fill=INK, font=f_label)
            for k, ep in enumerate(eps):
                x = label_w + k * W
                canvas.paste(Image.fromarray(stage.render(ep, t)), (x, y))
                if t >= len(ep["grip"]) - 1:                   # episode over: show its outcome
                    ok = ep["on_goal"]
                    draw.rectangle((x + 6, y + H + 3, x + W - 6, y + H + cap_h - 3), fill=GREEN if ok else RED)
                    draw.text((x + 12, y + H + 5), captions[0 if ok else 1], fill=(255, 255, 255), font=f_small)
        for i, line in enumerate(notes):
            draw.text((12, height - 6 - 20 * (len(notes) - i)), line, fill=(90, 90, 90), font=f_small)
        if t == T - 1:
            canvas.save(path.with_suffix(".png"))
        if proc is not None:
            proc.stdin.write(canvas.tobytes())
        else:
            gif.append(canvas.resize((width // 2, height // 2)).quantize(colors=128))
    if proc is not None:
        proc.stdin.close()
        proc.wait()
        return path.with_suffix(".mp4")
    gif[0].save(path.with_suffix(".gif"), save_all=True, append_images=gif[1:], duration=1000 // args.fps, loop=0)
    return path.with_suffix(".gif")


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", type=Path, default=Path("checkpoint/diffusion/best.pt"))
    ap.add_argument("--after", type=Path, required=True, help="the updated checkpoint (train_continual.py output)")
    ap.add_argument("--novel", type=Path, default=Path("data/novel_scene_swapped"),
                    help="collect_novel_scene.py output (the scene the update learned)")
    ap.add_argument("--train-data", type=Path, help="default: the before model's training data")
    ap.add_argument("--old-scene-id", help="old scene to show (default: a random training scene of the "
                                           "novel scene's scenario)")
    ap.add_argument("--samples", type=int, default=100, help="memories sampled per model and scene for the counts")
    ap.add_argument("--show", type=int, default=5, help="panels per row (random draws)")
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--fps", type=int, default=25, help="one simulation step per frame (the sim runs at 50 Hz)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("videos"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    rng = np.random.default_rng(args.seed)

    ck = torch.load(args.before, map_location="cpu", weights_only=False)
    update = torch.load(args.after, map_location="cpu", weights_only=False).get("continual") or {}
    replayed = {"real": "stored memories (experience replay)", "generative": "memories generated by the model",
                "none": "nothing"}.get(update.get("replay"), "?")
    how = (f"Update: {update.get('steps', '?')} steps on {update.get('novel_scene', 'the novel scene')}; "
           f"old scenes replayed from {replayed}.")
    train_root = args.train_data or Path(ck.get("args", {})["data"])
    val_frac = ck.get("args", {}).get("val_frac", 0.1)
    novel_cfg = json.loads((args.novel / "dataset_config.json").read_text())
    novel_rows = [json.loads(line) for line in (args.novel / "manifest.jsonl").open()]
    scenario = novel_rows[0]["scenario"]
    if args.old_scene_id is None:
        train_rows = [json.loads(line) for line in (train_root / "manifest.jsonl").open()]
        ids = sorted({r["scene_id"] for r in train_rows
                      if r["scenario"] == scenario and scene_split(r["scene_id"], val_frac) == "train"})
        args.old_scene_id = ids[int(rng.integers(len(ids)))]
    old_rows = [json.loads(line) for line in (train_root / "manifest.jsonl").open()]
    old_rows = [r for r in old_rows if r["scene_id"] == args.old_scene_id]
    if not old_rows:
        raise SystemExit(f"no scene {args.old_scene_id} in {train_root}")

    scenes = [("novel_scene", args.novel, None, novel_rows, novel_cfg.get("scene_seed", novel_rows[0]["scene_seed"]),
               novel_cfg.get("layout", "training"),
               "Novel scene" + (" (goal and cube swapped)" if novel_cfg.get("layout") == "swapped" else "")),
              ("old_scene", train_root, args.old_scene_id, old_rows, old_rows[0]["scene_seed"], "training",
               f"Old training scene {args.old_scene_id}")]
    for name, root, sid, rows, seed, layout, heading in scenes:
        before = remember(args.before, root, sid, args.samples, args.train_data, args, dev)
        after = remember(args.after, root, sid, args.samples, args.train_data, args, dev)
        real = recorded(root, rows)
        stage = Stage(rows[0]["scenario"], seed, layout, rows[0]["node_ids"], args.width, args.height)
        g0 = before["scene"]["raw0"]["nodes"][GOAL, POS][:2].cpu().numpy()
        if np.linalg.norm(np.asarray(stage.env.layout["goal"]) - g0) > 0.002:
            print(f"warning: rebuilt {name} goal {stage.env.layout['goal']} differs from the recorded {g0}")

        def pick(eps):
            return [eps[i] for i in sorted(rng.choice(len(eps), min(args.show, len(eps)), replace=False))]

        n_real = sum(e["on_goal"] for e in real)
        title = (f"{heading}: what the memory model recalls, before and after the update",
                 f"memories that leave the cube on this goal: before {before['on_goal']:.0%}, after "
                 f"{after['on_goal']:.0%} (of {args.samples} each) | real rollouts {n_real}/{len(real)}")
        rows_out = [("real rollouts\n(recorded)", pick(real)),
                    ("memories\nbefore update", pick(before["episodes"])),
                    ("memories\nafter update", pick(after["episodes"]))]
        note = (f"{how} Panels are random draws, not picked by outcome.\nMemories are decoded by the frozen "
                f"tokenizer and replayed kinematically (no physics); their cube keeps its starting orientation.")
        path = write_video(args.out / name, stage, title, rows_out, note, args)
        stage.close()
        print(f"{heading}: on goal before {before['on_goal']:.2f}, after {after['on_goal']:.2f}, "
              f"real {n_real}/{len(real)} -> {path}")


if __name__ == "__main__":
    main()
