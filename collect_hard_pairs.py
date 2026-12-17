"""
Record the harder episode pairs of the normal-geodesics experiment (needs MuJoCo)

    python collect_hard_pairs.py

Writes data/normal_geodesics/<condition>/<split>.npz, in the same format as collect_memory_novelty_data.py.
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import yaml

from geodesics.hard_pairs import HARD, record_hard, scenes
from novelty.episodes import save_set


def _run(job):
    return record_hard(*job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/normal_geodesics.yaml")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    with Pool(args.workers) as pool:
        for condition in HARD:
            for split, n in cfg["hard_pairs"].items():
                episodes = pool.map(_run, [(condition, split, i) for i in scenes(condition, n)])
                save_set(Path(cfg["paths"]["hard_pairs"]) / condition / f"{split}.npz", episodes)
                metas = [m for _, _, m in episodes]
                print(f"{condition}/{split}: {len(metas)} episodes, {sum(m['success'] for m in metas)} successful, "
                      f"{min(m['length'] for m in metas)} to {max(m['length'] for m in metas)} steps", flush=True)


if __name__ == "__main__":
    main()
