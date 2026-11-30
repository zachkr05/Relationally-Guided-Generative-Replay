#!/usr/bin/env bash
# Baselines for the swapped-layout update. Run from the repo root.
#
#   stored replay   16 novel + 48 stored old memories per batch (the run that passed)
#   generative      16 novel + 48 generated old memories per batch
#   none, 2000      all 64 per batch are the 10 novel rollouts: same steps, 4x the novel exposure
#   none, 500       same number of novel draws as stored replay (500 x 64 = 2000 x 16)
#
# Then a second swapped scene that no update trains on: memorizing the 10 demos
# vs learning the swapped layout shows up there, not on the trained scene.
set -euo pipefail

NOVEL=data/novel_scene_swapped
TRAIN=data/memory_train
BASE=checkpoint/diffusion/best.pt
SEEDS="0 1 2"

for s in $SEEDS; do
  python train_continual.py --diffusion $BASE --novel $NOVEL --replay real --steps 2000 \
      --seed $s --out checkpoint/swapped_real_2000_s$s
  python train_continual.py --diffusion $BASE --novel $NOVEL --replay generative --steps 2000 \
      --seed $s --out checkpoint/swapped_generative_2000_s$s
  python train_continual.py --diffusion $BASE --novel $NOVEL --replay none --steps 2000 \
      --seed $s --out checkpoint/swapped_none_2000_s$s
  python train_continual.py --diffusion $BASE --novel $NOVEL --replay none --steps 500 \
      --seed $s --out checkpoint/swapped_none_500_s$s
done

# a second swapped scene (different seed, so a different layout), never trained on
MUJOCO_GL=egl python collect_novel_scene.py --train-data $TRAIN --scenario base_red_cube \
    --layout swapped --rollouts 10 --seed 777 --out data/novel_scene_swapped_b

# 100 memories of scene B from the base model and from every updated model
for ck in $BASE checkpoint/swapped_*_s*/last.pt; do
  name=$(basename "$(dirname "$ck")")
  python sample_memories.py --diffusion "$ck" --scene data/novel_scene_swapped_b \
      --out "results/scene_b/$name"
done
