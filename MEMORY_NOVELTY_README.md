# Memory novelty experiment

Can the frozen `MemoryTokenizer` tell that it has never seen a scene? And when an episode contains something the tokenizer cannot represent, does the part of the displacement *normal* to the familiar data's local tangent space show it better than plain nearest-neighbour distance?

The second question is a hypothesis to test. Nothing in the code assumes that it is true.

This pipeline is separate from the behavior-cloning experiments. It does not touch the policy, `checkpoint/*.pt` or `results/*.json`.

A follow-up replaces the local PCA with a learned familiar manifold and a transformer pullback metric: `NORMAL_GEODESICS_README.md`.

## Running it

```bash
pip install -r requirements.txt -r requirements-novelty.txt

python -m unittest tests.test_memory_novelty -v    # includes a GPU check when there is a GPU
python collect_memory_novelty_data.py              # replays the demos and records new episodes
python train_memory_tokenizer.py                   # five seeds
python evaluate_memory_novelty.py                  # ten checkpoints, then the summary tables
python plot_novelty_results.py                     # eight plots
jupyter nbconvert --to notebook --execute --inplace memory_novelty_experiments.ipynb
```

Every setting is in `configs/memory_novelty.yaml`. Both long steps use a GPU when there is one (`--device` overrides this).

To run seeds side by side, for example on four or more GPUs:

```bash
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$s python train_memory_tokenizer.py --seeds $s & done; wait
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$s python evaluate_memory_novelty.py --runs tokenizer_seed$s untrained_seed$s --threads 8 & done; wait
python evaluate_memory_novelty.py --summarize
```

The local PCA always runs on the CPU, so more `--threads` make the evaluation faster.

**Data:** the demos in `data/base_train`, `data/novel_fewshot` and `data/novel_full` are in git. `data/memory_novelty` (33 MB) is not. The collection script rebuilds it from the demos, or it can be copied to skip MuJoCo on the server.

## Data

The demo files only hold the robot state and the actions. The collection script replays the recorded actions in MuJoCo to recover the scene graphs and contacts at every step, and drops a replay that does not match its recording (more than 1 mm off, or a different outcome). Here that dropped 4 of the 10 `novel_heavy` demos and nothing else. The first dataset was recorded when the gripper could go 1.2 cm lower, so those demos are replayed with that setting.

New episodes come from the current expert. A varied episode reuses the scene, the strategy and the noise of a familiar episode (its twin) and changes one factor.

| Set | Scenes |
|---|---|
| Training and reference bank | 203 from existing base demos (303 episodes) and 300 new ones |
| Validation | 60 familiar, 20 per varied condition |
| Calibration | 120 familiar (51 for conditions recorded with the old expert) |
| Test | 150 familiar, 100 swapped, 50 per varied condition |
| Probe support | 120 familiar, 60 swapped, 40 per varied condition |

No scene is in two splits. Red and blue demos that share a layout stay together.

| Group | Conditions |
|---|---|
| A, familiar | held-out scenes; training scenes with a new run; held-out existing demos |
| B, new values of familiar factors | object or goal 3 to 10 cm outside its usual area; slower motion; three distractors |
| C, candidate missing factors | target on top of another object; distractor on the goal; distractor picked up instead; failed grasp; failed grasp and retry; object slips out; object slid along the table; picked up, put back, picked up again |
| On their own | `novel_scene_swapped`; yellow cylinder with a purple goal |
| Controls | distractor near the target; familiar episodes moved 200 positions later |

The last two special scenes are not assigned to B or C in advance. They are also left out of every choice made on validation data, so neither the tokenizer nor the detectors have been adapted to them.

## Tokenizer

`models/memoryTokenizer.py` keeps its architecture. The changes:

- the two missing imports
- `max_steps` is 512 instead of 128, and a longer episode is an error, never a silent cut
- `step_mask` for padded batches, and `first_step` to start an episode at another position
- the output has an extra `memory_mask`

For an unpadded episode of up to 128 steps, the outputs are bit-identical to the original code.

There was no training objective, so linear decoders read the memory at step *t* and predict the robot state, target and goal position, relations, contacts and grasp at *t*, and the change of state and relations 5 and 10 steps later. Later steps are labels only. Half of the training episodes start at a random position so that all 512 position embeddings get trained.

The reward input is set to zero. It is 1 only on the last step of a successful episode, so it would hand the tokenizer the outcome.

## Detectors

All methods use the same frozen representations, bank and splits. They are compared at the raw input, graph encoder, fusion MLP, four transformer layers, `full_memory` (every step) and `memory` (every 8th step).

- **Baselines:** Euclidean 1-NN, mean k-NN, cosine NN, global PCA error, shrunk Mahalanobis, and a symbolic check that counts the scene-graph facts separating a step from the closest familiar one
- **Proposed:** `tangent_normal`, the length of the displacement outside the local tangent space
- **Ablations:** `tangent_parallel`, `tangent_ratio`, and `centroid` (rank 0, so it shows whether removing the tangential part helps at all)
- **Controls:** an untrained tokenizer, and `elapsed`, which only looks at the episode's length

Per episode, the score is summarized by its first, maximum, mean and 95th percentile value. Each is calibrated on held-out familiar episodes with split conformal p-values. The combined detector is `min(1, 2 * min(p_initial, p_max))`.

Settings and each method's representation are chosen on validation scenes, once for telling any novelty from familiar episodes (`novel`) and once for telling C from A and B (`missing`). The hypothesis is tested with the second choice.

The tangent space is a local PCA of the k nearest vectors. It is an approximation, not an exact manifold or geodesic computation.

## Results

Everything is written to `results/memory_novelty/`:

| File | Content |
|---|---|
| `summary.csv` | AUROC, AUPRC, TPR, FPR and FPR at 95% TPR: mean and SD over seeds, intervals over scenes |
| `metrics.csv` | the same for every checkpoint |
| `differences.csv` | proposed score minus each alternative, with paired intervals |
| `probes.csv`, `positions.csv` | what can be read out of each representation |
| `information.csv` | correlation of the scores with the tokenizer's own decoding errors |
| `latency.csv`, `cost.csv` | detection delay, time per step, bank size |
| `validation.csv`, `selection.csv` | all settings tried and the ones chosen |
| `counts.json` | sample sizes, and comparisons with too few episodes |
| `runs/<checkpoint>/` | score of every episode, score at every step, and the normal vectors |

In the tables, the representation `selected` stands for the one each method picked on validation scenes.

**Reading them**

- The hypothesis needs `C vs A and B` in `differences.csv` to be clearly above zero against `knn` *and* `centroid`. An interval that includes zero is no evidence for it.
- A large normal distance does not show that the representation lacks capacity. Check `probes.csv`: if a probe still reads the factor from the full memory, the information is there and only unfamiliar.
- A factor that probes read from an early representation but not from a later one points to a candidate bottleneck. A failed probe is not proof that the information is absent.
- For the swapped scene, compare the two rows per condition in `positions.csv`. A small error when the read-out is fitted on swapped scenes means their positions are encoded.

## Limits

- **Yellow, purple and cylinder** are inputs that are always zero in training, so their weights stay at random initial values. The network will react to them, but through untrained weights. Compare with the untrained control before crediting the training.
- **Episode length:** positions past the longest training episode (173 steps) have no bank vectors, so long episodes look new to every method. `elapsed` and the 200-position shift show how much of a result this explains. It matters most for slower motion, retries and putting the object back.
- **Neighbours can be consecutive steps of one episode**, above all before the transformer, where no position is encoded. The tangent space then mostly describes motion through time.
- **Choices on validation data use B and C episodes** (other scenes, same conditions). Results on B and C are therefore for known kinds of novelty. The swapped and yellow/purple scenes are the cleaner test.
- **Few-shot demos** (`demo_*`) have 6 to 10 episodes per condition. They are reported, but support no conclusion.
