#!/usr/bin/env bash
# Continual updates on the complex scenarios. Run from the repo root:
#
#     bash run_complex.sh gate                          # collect scenes, check the frozen tokenizer (minutes)
#     bash run_complex.sh train                         # update on every scenario
#     bash run_complex.sh train keep_out goal_occupied  # or only on these
#     bash run_complex.sh video                         # film the robot before and after each update
#
# gate   records two layouts per scenario: a is trained on, b is never trained on. Then it prints how
#        many real rollouts are still solved after a round trip through the tokenizer. Leave out of
#        "train" every scenario where that is near zero: its update cannot be judged.
# train  one update per scenario, method and seed, then the task score on layouts a and b.
#
#   ours           generated old memories, used to hold the pre-update predictions (as in run_table.sh)
#   none           no replay, same novel exposure (500 x 64 = 2000 x 16)
#   real           stored old episodes (upper bound)
#
# video  deploys the memories of seed 0 of "ours" in physics, before and after the update, on layouts a
#        and b and on old scenes. Writes videos/deploy/<scenario>/.
#
# Finished runs are skipped. SEEDS="0" bash run_complex.sh train  runs one seed.
set -eu

TRAIN=${TRAIN:-data/memory_train}
BASE=${BASE:-checkpoint/diffusion/best.pt}
SEEDS=${SEEDS:-0 1 2}
STEPS=${STEPS:-2000}
export MUJOCO_GL=${MUJOCO_GL:-egl}

step=${1:-}
[ $# -gt 0 ] && shift
SCENARIOS=${*:-swapped_clutter keep_out goal_occupied target_buried stack_two clear_both}

case "$step" in
gate)
  for sc in $SCENARIOS; do
    for layout in a:1 b:2; do
      out=data/complex/${sc}_${layout%%:*}
      if [ ! -f "$out/summary.json" ]; then
        python collect_complex_scene.py --train-data "$TRAIN" --scenario "$sc" --seed "${layout##*:}" --out "$out"
      fi
      python score_complex.py --scene "$out" --diffusion "$BASE" --out "results/complex/gate_${sc}_${layout%%:*}.json"
    done
  done ;;
train)
  for sc in $SCENARIOS; do
    models=""
    for s in $SEEDS; do
      for method in ours none real; do
        case $method in
          ours) flags="--replay generative --replay-loss hold --replay-lengths scene --steps $STEPS" ;;
          none) flags="--replay none --steps $((STEPS / 4))" ;;
          real) flags="--replay real --steps $STEPS" ;;
        esac
        out=checkpoint/complex/${sc}_${method}_s${s}
        if [ ! -f "$out/report.json" ]; then
          # shellcheck disable=SC2086
          python train_continual.py --diffusion "$BASE" --novel "data/complex/${sc}_a" --seed "$s" --out "$out" $flags
        fi
        models="$models $out/last.pt"
      done
    done
    for layout in a b; do
      # shellcheck disable=SC2086
      python score_complex.py --scene "data/complex/${sc}_$layout" --diffusion "$BASE" $models \
          --out "results/complex/${sc}_$layout.json"
    done
  done ;;
video)
  for sc in $SCENARIOS; do
    python deploy_memories.py --before "$BASE" --after "checkpoint/complex/${sc}_ours_s0/last.pt" \
        --novel "data/complex/${sc}_a" "data/complex/${sc}_b" --out "videos/deploy/$sc"
  done ;;
*) echo "usage: bash run_complex.sh gate|train|video [scenario ...]"; exit 1 ;;
esac
