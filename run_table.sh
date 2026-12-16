#!/usr/bin/env bash
# The rows of the results table on the swapped scene, for three seeds. Run from the repo root:
#
#     bash run_table.sh
#
#   No replay                             all 64 per batch are the 10 novel rollouts
#   No replay, 500 steps                  same novel exposure as the replay runs (500 x 64 = 2000 x 16)
#   Generative replay, as data            generated old memories, trained on like real ones
#   Stored replay                         every stored old episode (upper bound)
#   Ours: generative, hold + own lengths  generated old memories, used to hold the pre-update predictions
#
# "Before the update" needs no run of its own: every run evaluates the pre-update model first,
# and the summary prints it as the first row.
#
# Finished runs are skipped, so the script can be restarted. The first four use the same folder
# names as run_baselines.sh, so runs that sweep already finished are reused; then only the
# "ours" runs are left (about 6 minutes each on a GPU).
set -eu

NOVEL=data/novel_scene_swapped
BASE=checkpoint/diffusion/best.pt
SEEDS="0 1 2"

run() {   # run NAME SEED [train_continual.py flags...]
  name=$1; seed=$2; shift 2
  out=checkpoint/swapped_${name}_s${seed}
  if [ -f "$out/report.json" ]; then echo "done already: $out"; return; fi
  python train_continual.py --diffusion "$BASE" --novel "$NOVEL" --seed "$seed" --out "$out" "$@"
}

for s in $SEEDS; do
  run none_2000       "$s" --replay none --steps 2000
  run none_500        "$s" --replay none --steps 500
  run generative_2000 "$s" --replay generative --steps 2000
  run real_2000       "$s" --replay real --steps 2000
  run ours_hold_2000  "$s" --replay generative --replay-loss hold --replay-lengths scene --steps 2000
done

python summarize_runs.py checkpoint/swapped_none_2000_s* checkpoint/swapped_none_500_s* \
    checkpoint/swapped_generative_2000_s* checkpoint/swapped_real_2000_s* checkpoint/swapped_ours_hold_2000_s*
