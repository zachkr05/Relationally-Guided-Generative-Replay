#!/usr/bin/env bash
# Geodesic OOD score: tests, fresh episodes, scoring. Needs the trained tokenizer and the data it was trained on.
#
#   bash run_ood.sh                                                     # everything
#   TOKENIZER=... TRAIN_DATA=... OUT=... bash run_ood.sh                # other paths
#   bash run_ood.sh --dims 4                                            # extra arguments go to score_geodesic_ood.py
set -euo pipefail
TOKENIZER=${TOKENIZER:-checkpoint/tokenizer/best.pt}
TRAIN_DATA=${TRAIN_DATA:-data/memory_train}
OOD=${OOD:-data/ood}
OUT=${OUT:-results/geodesic_ood}

python -m unittest tests.test_geodesic_ood
[ -d "$OOD" ] || python collect_ood_episodes.py --train-data "$TRAIN_DATA" --out "$OOD"
python score_geodesic_ood.py --tokenizer "$TOKENIZER" --train-data "$TRAIN_DATA" --ood "$OOD" \
    --extra data/novel_scene data/novel_scene_swapped --out "$OUT" "$@"
