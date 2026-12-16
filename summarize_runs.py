"""Results table from train_continual.py runs: one row per method, mean +- std over seeds.

    python summarize_runs.py checkpoint/table_*

Each folder must hold the report.json that train_continual.py writes. Runs are grouped by their
settings (read from the report), so folder names do not matter, and a run that appears twice
(same method and seed) is counted once. The first row, "Before the update", is the pre-update
model as every run evaluated it before training.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ORDER = ["Before the update", "No replay", "No replay, 500 steps", "Generative replay, as data", "Stored replay",
         "Ours: generative, hold + own lengths"]


def method(cfg: dict) -> str:
    """Row label of a run from the settings saved in its report."""
    replay, steps = cfg["replay"], cfg["steps"]
    if replay == "none":
        return "No replay" if steps == 2000 else f"No replay, {steps} steps"
    if replay == "real":
        name = "Stored replay"
    else:
        loss, own = cfg.get("replay_loss", "data"), cfg.get("replay_lengths", "scenario") == "scene"
        hold = loss == "hold"
        if loss not in ("data", "hold"):                 # runs made by an earlier version of the script
            name = f"Generative, replay loss '{loss}'" + (" + own lengths" if own else "")
        else:
            name = {(False, False): "Generative replay, as data", (False, True): "Generative, as data + own lengths",
                    (True, False): "Generative, hold", (True, True): "Ours: generative, hold + own lengths"}[hold, own]
        extra = [f"{k.replace('_', ' ')} {cfg[k]}" for k, default in
                 (("replay_per_scene", 12), ("sample_steps", 50), ("hold_weight", 1.0))
                 if cfg.get(k, default) != default and (k != "hold_weight" or hold)]
        name += f" ({', '.join(extra)})" if extra else ""
    return name if steps == 2000 else f"{name}, {steps} steps"


def metrics(part: dict, before: dict) -> dict:
    """Numbers of one evaluation (the report's "before" or "after") against the pre-update model."""
    seen, base = part["losses"]["seen"], before["losses"]["seen"]
    gap = before["losses"]["unseen"] - base
    return {"on_goal": part["novel_samples"].get("on_this_goal", float("nan")),
            "novel_loss": part["losses"]["novel"],
            "loss_change": 100 * (seen / base - 1),
            "gap_share": 100 * (seen - base) / gap,
            "auroc": part["losses"]["auroc_seen_vs_unseen"]}


def cell(values: list, fmt: str) -> str:
    values = [v for v in values if v == v]               # drop NaN (older reports lack some numbers)
    if not values:
        return "-"
    mean = statistics.fmean(values)
    return fmt.format(mean) + (f" +- {fmt.format(statistics.stdev(values)).lstrip('+')}" if len(values) > 1 else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+", help="run folders (each with a report.json)")
    args = ap.parse_args()

    rows, scenes = {}, set()                     # rows[label][seed] = metrics
    for run in args.runs:
        path = run / "report.json"
        if not path.exists():
            print(f"skipping {run}: no report.json (run not finished?)")
            continue
        r = json.loads(path.read_text())
        cfg = r.get("config")
        if cfg is None:
            print(f"skipping {run}: its report has no settings (made by an older train_continual.py)")
            continue
        scenes.add(cfg.get("novel_scene", "?"))
        rows.setdefault("Before the update", {}).setdefault(cfg["seed"], metrics(r["before"], r["before"]))
        if cfg["seed"] in rows.setdefault(method(cfg), {}):
            print(f"note: {run} repeats {method(cfg)!r}, seed {cfg['seed']}; using the first one")
            continue
        rows[method(cfg)][cfg["seed"]] = metrics(r["after"], r["before"])
    if not rows:
        raise SystemExit("no finished runs found")
    if len(scenes) > 1:
        print(f"warning: these runs use different novel scenes: {sorted(scenes)}")

    cols = (("Cube on new goal", "on_goal", "{:.2f}"), ("Novel-scene loss", "novel_loss", "{:.4f}"),
            ("Old-scene loss", "loss_change", "{:+.1f}%"), ("Share of gap lost", "gap_share", "{:+.1f}%"),
            ("Seen-unseen AUROC", "auroc", "{:.3f}"))
    labels = [m for m in ORDER if m in rows] + sorted(m for m in rows if m not in ORDER)
    table = [["Method", "Seeds"] + [c[0] for c in cols]]
    for label in labels:
        runs = [rows[label][s] for s in sorted(rows[label])]
        line = [label, str(len(runs))]
        for _, key, fmt in cols:
            blank = label == "Before the update" and key in ("loss_change", "gap_share")
            line.append("-" if blank else cell([m[key] for m in runs], fmt))
        table.append(line)
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    print(f"\nnovel scene: {', '.join(sorted(scenes))}")
    for i, row in enumerate(table):
        print("  ".join(c.ljust(w) if j == 0 else c.rjust(w) for j, (c, w) in enumerate(zip(row, widths))))
        if i == 0:
            print("  ".join("-" * w for w in widths))
    print("\nOld-scene loss: change in denoising loss on old training scenes. Share of gap lost: that change as a "
          "share of the\npre-update gap between old training and old held-out scenes. Values are mean +- std over "
          "seeds.")


if __name__ == "__main__":
    main()
