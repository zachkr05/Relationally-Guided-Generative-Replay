# Geodesic OOD score

Asks whether an episode is out of distribution for the frozen memory tokenizer, and whether the transformer-induced
(pullback) distance to the familiar states detects that better than plain distances do.

## Run it

Needs the tokenizer checkpoint and the data it was trained on. Nothing is trained except the small surface.

```bash
bash run_ood.sh          # tests, data/ood if it is missing, then results/geodesic_ood
```

or step by step:

```bash
python -m unittest tests.test_geodesic_ood -v
python collect_ood_episodes.py --train-data data/memory_train --out data/ood
python score_geodesic_ood.py --tokenizer checkpoint/tokenizer/best.pt --train-data data/memory_train \
    --ood data/ood --extra data/novel_scene data/novel_scene_swapped --out results/geodesic_ood
```

## The score

1. `h_t` is the output of transformer block 3 of 4 (128 numbers), at the steps whose token the tokenizer keeps: every
   8th step and the last one. Its context is the episode's own past at full rate.
2. A small autoencoder (128 -> 64 -> 4 -> 64 -> 128) is fitted to these states of familiar training episodes. The image
   of its decoder is the familiar surface `M`. d = 4 was declared before any result; 8 and 16 are sensitivity checks.
3. `F` is the rest of the transformer (block 4 and the final norm) as a function of the current state with the past held
   fixed. It gives the metric `G = I + lam^2 J_F^T J_F` with lam = 1.
4. The score is the length of the shortest path from `M` to `h_t` in `G`: 8 segments, with the starting point on `M` and
   all interior knots optimized together. It is a numerical estimate of a locally minimizing geodesic distance.
5. An episode's score is its highest token score. It raises an alarm if at most 5% of familiar calibration episodes
   would score as high.

A high score means a mismatch with this fitted reference. It does not prove that the network lacks a dimension, and it
does not predict failure.

## What it is compared with

Same states, steps, surface and episodes throughout: nearest familiar state, Euclidean distance to `M`, distance in the one
frozen matrix `G(q_E)`, lifted endpoint chord, straight-line integral (not optimized), locally scaled Euclidean and
geodesic, and the step number alone. On a subset, also a local inverse-covariance metric, frozen and as a full path.

The step number is there because states drift with elapsed time, so longer episodes tend to score higher whatever happens in
them. For the same reason every table also has an equal-time version, which uses only the steps before the median
length of the calibration episodes.

## Episodes

| set | what |
|---|---|
| `trained_scenes` | scenes the tokenizer was trained on, kept out of the surface fit |
| `familiar_val`, `_bank`, `_cal`, `_test` | new layouts of the trained scenarios; separate scenes for each use |
| `new_position` | cube or pad 3 to 10 cm outside its training region |
| `swapped` | cube and pad trade sides |
| `swapped_clutter` ... `clear_both` | the six tasks of `complex_scenarios.py` |
| `put_back`, `slip` | twins of `familiar_test` episodes: identical at first, then the cube is put back or slips |
| `recorded:*` | directories passed with `--extra` |

The scenario names in `data/memory_train` that start with `novel_` were in the tokenizer's training data, so they count as
familiar. The script stops if a scene occurs in two splits or in the training data.

## Output

| file | content |
|---|---|
| `table.csv` | one row per score and surface dimension: false alarms, detection, AUROC, AP, equal-time versions, ms/token |
| `conditions.csv` | the same per condition |
| `differences.csv` | paired differences between scores, intervals from resampling scenes |
| `episodes.csv`, `tokens.csv.gz` | scores of every episode and token, with energies, gradient and solver status |
| `geodesics_d*.npz` | code and starting point on `M` of every path; with `--save-paths` all knots |
| `twins.csv` | twins before and after they diverge |
| `solver.csv`, `refinement.csv`, `full_rate.csv` | convergence, order checks, 16 and 32 segments, scoring at every step |
| `covariance_subset.csv` | all scores and the inverse-covariance metric on the same subset |
| `splits.json`, `run.json` | scenes of every split; configuration, weights hash, surface fit, verdicts |

Unresolved paths are stored as missing and never replaced by another score.

## Code

`geodesics/`: `downstream.py` (F with its context), `metric.py`, `solver.py` with `lbfgs.py`, `surface.py`, and
`reference.py`, a slow separate solver that the tests compare the fast one with. The `robot_ood_reference.py` this was
meant to be checked against arrived cut off; only its last test was readable, and it is part of the test file. If the
complete file is put next to the scripts, the tests compare with it too.
