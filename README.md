# Relationally Guided Generative Replay

This is the code for the MuJoCo pick-and-place environment, which includes a randomized scripted expert, an episodic scene-graph data generator, the memory tokenizer, behavior-cloning pilot, and three experiments on the tokenizer's representation (memory novelty, normal geodesics, and manifold updates).

The repo layout is as follows:
```
.
├── pick_place_env.py               # environment, scenarios, viewer / demo collection / expert check
├── schemas.py                      # ObjSpec and Scenario dataclasses
├── expert.py                       # StochasticExpert (randomized grasps, routes, failures)
├── data_generator.py               # records episodes as scene-graph sequences
├── models/
│   ├── sceneGraphEncoder.py        # graph transformer over one scene graph per timestep
│   └── memoryTokenizer.py          # MemoryTokenizer: episode -> memory tokens
│
├── train_behavior_cloning.py       # pilot: train / fine-tune a behavior-cloning policy
├── evaluate_policy.py              # pilot: evaluate a policy or the expert
│
├── collect_memory_novelty_data.py  # memory novelty: build the episode sets
├── train_memory_tokenizer.py       # memory novelty: train the tokenizer
├── evaluate_memory_novelty.py      # memory novelty: score every detector, summary tables
├── plot_novelty_results.py         # memory novelty: plots
├── novelty/                        # memory novelty: conditions, detectors, calibration, metrics
├── memory_novelty_experiments.ipynb
│
├── collect_hard_pairs.py           # normal geodesics: extra episodes
├── evaluate_normal_geodesics.py    # normal geodesics: geodesic OOD scores vs. baselines
├── adapt_normal_bundle.py          # normal geodesics: one new normal coordinate per new situation
├── normal_geodesics.ipynb
│
├── manifold_update_testbed.py      # manifold updates: synthetic testbed
├── update_manifold.py              # manifold updates: diagnose, adapt, stream, motion
├── geodesics/                      # metric, manifold, geodesic solver, updates
│
├── configs/                        # memory_novelty.yaml, normal_geodesics.yaml, manifold_updates.yaml
├── tests/                          # unit tests for the three experiments
├── data/                           # demos
├── checkpoint/                     # pilot checkpoints
├── results/                        # pilot results 
├── MEMORY_NOVELTY_README.md        # details of experiment 3
├── NORMAL_GEODESICS_README.md      # details of experiment 4
├── MANIFOLD_UPDATES_README.md      # details of experiment 5
├── memory_train.tar.xz.sha256      
├── requirements.txt
└── requirements-novelty.txt        # extra packages for experiments 3-5
```

---

### Setup:

First, create a conda environment with `Python 3.8` and install the requirements:
```bash
conda create -n relatGuideGenReply python=3.8 -y
conda activate relatGuideGenReply
pip install -r requirements.txt
pip install -r requirements-novelty.txt  # for experiments 3-5 only
```
MuJoCo must stay at 3.2.3, the version that is in `requirements.txt`.

For a machine without a display, set this before running anything that could render images:
```bash
export MUJOCO_GL=egl
```
and make sure that then conda env is not using the system's Python; instead, call the env's python directly at `~/miniforge3/envs/relatGuideGenReply/bin/python`.


---

### 0. Environment: `pick_place_env.py`
A floating two-finger gripper (with no arm) moves a target object onto a colored goal pad. Actions are `[dx, dy, dz, grip]`.

The following base and novel scenarios used here are:
| Scenario | Description |
|---|---|
| `base_red_cube` | red 2 cm cube |
| `base_blue_cube` | blue 2 cm cube |
| `base_red_with_distractor` | red cube and a blue distractor |
| `novel_cylinder` | yellow cylinder |
| `novel_heavy` | red cube, mass of 0.3 kg |
| `novel_small` | purple 1.4 cm cube |
| `novel_slippery` | orange cube, friction of 0.5 |
| `novel_clutter` | red cube and three distractors |
| `novel_goal_color` | blue cube, purple goal pad |
| `novel_scene_swapped` | red-cube task with the cube and goal regions swapped |

---

You can list all the scenarios with:
```bash
python pick_place_env.py --list
```

To watch the expert act just in the base_red_cube task, run:
```bash
python pick_place_env.py --scenario base_red_cube --view
```

To run the expert in 20 episodes of the base_red_cube, to check success rate:
```bash
python pick_place_env.py --scenario base_red_cube --episodes 20
```

The rest of the options for running this file are as follows:
| Option | Default | Description |
|---|---|---|
| `--scenario` | `base_red_cube` | gives the scenario name |
| `--list` | | print the scenarios and exit |
| `--view` | | open the MuJoCo viewer |
| `--episodes` | 3 | episodes to run (viewer or success check) |
| `--collect N` | 0 | make N attempts and save the successful ones |
| `--render` | | save `front` and `wrist` camera images |
| `--noise` | 0.1 | expert action noise |
| `--out` | `data` | output folder (demos go to `<out>/<scenario>/`) |
| `--seed` | 0 | random seed for layouts and noise |

Each saved demo includes the state, action, and images (when used with `--render`), as well as the scene graph at the start of every episode. Only successful attempts are saved.

---
## 1. Behavior-cloning pilot tests

A small behavior-cloning policy used to show catastrophic forgetting within this environment and to test the pipeline.
- `train_behavior_cloning.py` trains a small network to copy the expert's actions. Its input is 16 values, including the gripper position and finger opening, the target's start position, the goal position, and the vectors from the gripper to both the target's start and the goal position. Its output is a move and open/close pair. 10% of the episodes are held out for validation.
- `evaluate_policy.py` runs a checkpoint on all ten scenarios, with 50 episodes each, and labels for each type of failure (`never_grasped`, `held_at_end`, `dropped`, and `released_off`).


#### Collecting demos
The collected demos are already in `data/`. To collect them again (with 170 attempts per base scenario, and 10 per novel scenario), rin:
```bash
for s in base_red_cube base_blue_cube base_red_with_distractor; do
  python pick_place_env.py --scenario $s --collect 170 --out data/base_train --seed 0
done

for s in novel_cylinder novel_heavy novel_small novel_slippery novel_clutter novel_goal_color novel_scene_swapped; do
  python pick_place_env.py --scenario $s --collect 10 --out data/novel_fewshot --seed 100000
done
```

### Experiment 1. Train and evaluate the base policy
```bash
python evaluate_policy.py --expert --out results/expert.json
python train_behavior_cloning.py --data data/base_train --out checkpoint/base.pt
python evaluate_policy.py --ckpt checkpoint/base.pt --out results/base.json
```
Here, the `novel_small` scenario is the one with the lowest success rate. This makes sense, as it is the one scenario that requires different behavior, so adaptation and forgetting may show up here.

### Experiment 2. Continue with fine-tuning on this novel scenario
```bash
python train_behavior_cloning.py --data data/novel_fewshot/novel_small --init checkpoint/base.pt \
       --epochs 100 --lr 3e-4 --out checkpoint/ft_small.pt
python evaluate_policy.py --ckpt checkpoint/ft_small.pt --out results/ft_small.json
```
The `novel_small` success rate should sky-rocket, while all the other sucess rates remain small and close to zero. All it took was 10 demos; this drop is  **catastrophic forgetting**.

### Experiment 3. Train and evaluate experience replay baseline
Using the same fine-tuning, with half of each batch taken from the real base demos:
```bash
python train_behavior_cloning.py --data data/novel_fewshot/novel_small --replay data/base_train \
       --init checkpoint/base.pt --epochs 100 --lr 3e-4 --out checkpoint/er_small.pt
python evaluate_policy.py --ckpt checkpoint/er_small.pt --out results/er_small.json
```
Here, there is now some rise in the other tasks; experience replay is a way to mend what forgetting does to the performance.

Now compare the all three experiments:
```bash
python evaluate_policy.py --compare results/base.json results/ft_small.json results/er_small.json
```
Forgetting for the experience replay is around -46%, which is better than -100%. This also proves that there is room for improvement in our real method to improve the sucess rates across the board.

### Experiment 4. Out-of-distribution placement (novel_scene_swapped)

`novel_scene_swapped` puts the cube and the pad on each other's side of the table. Every base  demo has the cube at y<0 and the pad at y>0, si the base policy has never seen this placement. Ten demos are not enough to learn it, so this experiment uses 200:
```bash
python pick_place_env.py --scenario novel_scene_swapped --collect 200 --out data/novel_full --seed 100000
```
Keep these demos out of `data/base_train`: training loads every episode below the folder it is given.
```bash
python train_behavior_cloning.py --data data/novel_full/novel_scene_swapped --init checkpoint/base.pt \
       --epochs 100 --lr 3e-4 --out checkpoint/ft_swapped.pt
python evaluate_policy.py --ckpt checkpoint/ft_swapped.pt --out results/ft_swapped.json

python train_behavior_cloning.py --data data/novel_full/novel_scene_swapped --replay data/base_train \
       --init checkpoint/base.pt --epochs 100 --lr 3e-4 --out checkpoint/er_swapped.pt
python evaluate_policy.py --ckpt checkpoint/er_swapped.pt --out results/er_swapped.json

python evaluate_policy.py --compare results/base.json results/ft_swapped.json results/er_swapped.json
```
In a trial run (with three training seeds), the base policy scored 0% on the swapped scene. Fine-tuning alone reached 78% but dropped all three base tasks to 0%. Replay reached 98-100% and kept the base tasks at 93-98%.

### Options
The full list of options for the two files included are as follows:
 
`train_behavior_cloning.py`:
 
| Option | Default | Description |
|---|---|---|
| `--data` | (required) | folders with `ep*.npz` and `ep*_graph.json`, searched recursively |
| `--replay` | | folders mixed into each batch as replay data |
| `--replay-ratio` | 0.5 | share of each batch taken from `--replay` |
| `--init` | | checkpoint to fine-tune from |
| `--out` | (required) | checkpoint path |
| `--epochs` / `--batch` / `--lr` / `--hidden` | 200 / 256 / 1e-3 / 256 | training settings |
| `--val-frac` | 0.1 | share of episodes held out for validation |
| `--seed` | 0 | training seed |
| `--transition-weight` / `--transition-window` | 10 / 3 | extra weight on the gripper loss near open/close switches |
 

`evaluate_policy.py`:
 
| Option | Default | Description |
|---|---|---|
| `--ckpt` | | checkpoint to evaluate |
| `--expert` | | evaluate the scripted expert instead |
| `--episodes` | 50 | episodes per scenario |
| `--only` | all | restrict to these scenarios |
| `--out` | | save the results as JSON |
| `--view` | | watch the episodes in the viewer |
| `--compare` | | print a table from result files; the first is the reference |

---

## 2. Memory dataset: `data_generator.py`

This runs `StochasticExpert` and records every attempt, with failures included, as a sequence of scene graphs which include node and edge features, robot state, actions, outcome, and the initial camera image.

```bash
MUJOCO_GL=egl python data_generator.py --scenarios base --scenes 170 \
    --attempts-per-scene 12 --out data/memory_train
```

The options for this file are as follows:
| Option | Default | Description |
|---|---|---|
| `--scenarios` | `base` | `base`, `novel`, `all`, or comma-separated names |
| `--scenes` | 100 | initial layouts per scenario |
| `--attempts-per-scene` | 8 | expert attempts per layout |
| `--out` | `data/memory_train` | output folder (must be new or empty) |
| `--seed` | 0 | master seed |
| `--max-steps` | 400 | maximum actions per episode |
| `--image-mode` | `initial` | `initial`, `all`, or `none` |
| `--cameras` | `front` | `front` and/or `wrist` |
| `--image-size` | 128 | square image size |
| `--noise` | 0 | action noise |
| `--strategy` | `sample` | `sample` random strategies, or `cycle` through every mode and route |
| `--paired-style` | | with `cycle`: attempts in a scene differ only in mode and route |

---

## 3. Memory novelty

Can the frozen `MemoryTokenizer` tell that it has never seen a scene? This compares nearest-neighbor, Mahalanobis, PCA, and local tangent-space novelty scores on the tokenizer's hidden states, with conformal calibration. Full details can be found at: `MEMORY_NOVELTY_README.md`. The settings can be found  at: `configs/memory_novelty.yaml`.
```bash
python -m unittest tests.test_memory_novelty -v    
python collect_memory_novelty_data.py              # rebuilds data/memory_novelty from demos and new episodes
python train_memory_tokenizer.py                   # five seeds
python evaluate_memory_novelty.py                  # ten checkpoints, then the summary tables
python plot_novelty_results.py                     
jupyter nbconvert --to notebook --execute --inplace memory_novelty_experiments.ipynb
```
The results go to `results/memory_novelty/`. To run the seeds in parallel on several GPUs:
```bash
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$s python train_memory_tokenizer.py --seeds $s & done; wait
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$s python evaluate_memory_novelty.py --runs tokenizer_seed$s untrained_seed$s --threads 8 & done; wait
python evaluate_memory_novelty.py --summarize
```

---

## 4. Normal geodesics

The Riemannian OOD score is the geodesic distance from a hidden state to be a learned  manifold of familiar states, under a metric pulled back through the tokenizer's remaining layers. This also tests  whether one new coordinate, that is normal to that manifold,  helps to predict what happens in a new situation. This requires the episodes and tokenizers of experiment 3. Full details can be found at: `NORMAL_GEODESICS_README.md`. The settings can be found at: `configs/normal_geodesics.yaml`.
```bash
python -m unittest tests.test_normal_geodesics -v     
python collect_hard_pairs.py                          # 360 extra episodes
python evaluate_normal_geodesics.py --budget small    # quick check
python evaluate_normal_geodesics.py --budget full     # every calibration and test episode, every tokenizer
python adapt_normal_bundle.py --budget full           # the normal-coordinate expansion
```
The results go to `results/normal_geodesics/`. With `--runs tokenizer_seed<k>` and `CUDA_VISIBLE_DEVICES`, the tokenizers can run in parallel as in experiment 3, followed by `--summarize``.

---

## 5. Manifold updates

This asks what a new situation needs (if it requires no change, bending the familiar manifold, modulating it with a context, or a new coordinate) and compares ways of making each change. This requires the outputs of experiments 3 and 4. Full details can be found at: `MANIFOLD_UPDATES.md`. The settings can be found at: `configs/manifold_updates.yaml`.

```bash
python -m unittest tests.test_manifold_updates -v
python manifold_update_testbed.py                  # synthetic testbed, CPU
python update_manifold.py --budget small           # quick check on recorded episodes
python update_manifold.py --budget full            # every condition and tokenizer
```

The results go to `results/manifold_updates/`.


