# Relationally Guided Gnerative Replay

This is the code for the MuJoCo pick-and-place environment, a randomized scripted expert, an episodic scene-graph data generator, memory-model module, and a behavior-cloning pilot.

The repo layout is as follows:
```
.
├── pick_place_env.py          # environment, scenarios, viewer / collection 
├── schemas.py                 # ObjSpec and Scenario dataclasses
├── expert.py                  # StochasticExpert
├── data_generator.py          # records episodes as scene-graph sequences
├── models/
│   ├── sceneGraphEncoder.py   # SceneGraphEncoder
│   └── memoryTokenizer.py     # MemoryTokenizer (encoder)
├── train_behavior_cloning.py  # pilot: train / fine-tune a BC policy
├── evaluate_policy.py         # pilot: evaluate a policy or the expert
├── data/                      # pilot demos (base_train/, novel_fewshot/)
├── checkpoint/                # pilot checkpoints
├── results/                   # pilot evaluation results (JSON)
├── memory_train.tar.xz.sha256 # checksum for the memory dataset archive
└── requirements.txt
```
TODO: update diagram for latest repo updates!

---

### Setup:

First, create a conda environment with `Python 3.8`:
```bash
conda create -n relatGuideGenReply python=3.8 -y
conda activate relatGuideGenReply
pip install -r requirements.txt
```

For a machine without a display, set this before running anything that could render images:
```bash
export MUJOCO_GL=egl
```
and make sure that then conda env is not using the system's Python; instead, call the env's python directly at `~/miniforge3/envs/relatGuideGenReply/bin/python`.


---

### 0. Environment: `pick_place_env.py`

To watch the expert act just in the base_red_cube task, run:
```bash
python pick_place_env.py --scenario base_red_cube --view
```

To run the expert in 20 episodes of the base_red_cube, to check success rate:
```bash
python pick_place_env.py --scenario base_red_cube --episodes 20
```

---
#### 1. Pilot tests

#### Collecting demos
For collecting 20 demos (on novel_cylinder task) from the scripted expert (which saves robot state, actions, camera images, and scene graph):
```bash
python pick_place_env.py --scenario novel_cylinder --collect 20 --render --out data/
```
which should save each episode to `~/data`.

---
#### Collecting a real base dataset

For pre-training, 170 episodes per base scenario (base_red_cube, base_blue_cube, base_red_with_distractor) were collected.

To do a collection in the command line:
```bash
for s in base_red_cube base_blue_cube base_red_with_distractor; do
  python pick_place_env.py --scenario $s --collect 170 --out data/base_train --seed 0
done
```
The collection should go to `~/data/base_train/<scenario>`.

For the novel scenarios, a held-out set of 5-10 demos were used. Different `--seed` values were used so that the novel sets don't overlap.

For a collection in the command line:
```bash
for s in novel_cylinder novel_heavy novel_small novel_slippery novel_clutter novel_goal_color novel_scene_swapped; do
  python pick_place_env.py --scenario $s --collect 10 --out data/novel_fewshot --seed 100000
done
```
The collection should go to `~/data/novel_fewshot/<scenario>`.

---
#### Seeing how a simple behavior-cloning policy does in the continual-learning loop
This section is to show how the application of our method practice, and outline the problem that we are trying to solve by using small experiments built from our pilot tests.

This section is also to help with debugging for the pipeline (rather than using a heavier model first, like π0.5). Once the pipeline works, we training with π0.5 can be used.

`train_behavior_cloning.py` trains a small NN by behavior cloning (it copies the expert's actions):
- The input is 17 values: the gripper state, the cube's starting position and goal position, and the vectors from the gripper to each position.
- The output is a direction to move + open/close.
- It also holds out 10% of the episodes for validation

`evaluate_policy` runs a checkpoint on all 10 of the scenarios (50 episodes each):
- Seeds: episode i of scenario k uses 500_000 + k * 1000 + i, where k is the scenario's index in SCENARIOS. 
- Training data never uses seeds >= 500_000, so evaluation layouts are always unseen, and every checkpoint is evaluated on exactly the same layouts.

**Experiment 1.** Train and evaluate the base policy:
```bash
python evaluate_policy.py --expert --out results/expert.json
python train_behavior_cloning.py --data data/base_train --out checkpoint/base.pt
python evaluate_policy.py --ckpt checkpoint/base.pt --out results/base.json
```
Here, the novel_small scenario is the one with the lowest success rate. This makes sense, as it is the one scenario that requires different behavior, so adaptation and forgetting may show up here.

**Experiment 2.** Continue with fine-tuning on this novel scenario:
```bash
python train_behavior_cloning.py --data data/novel_fewshot/novel_small --init checkpoint/base.pt \
       --epochs 100 --lr 3e-4 --out checkpoint/ft_small.pt
python evaluate_policy.py --ckpt checkpoint/ft_small.pt --out results/ft_small.json
```
The novel_small success rate should sky-rocket, while all the other sucess rates remain small and close to zero. All it took was 10 demos; this drop is  **catastrophic forgetting**.

**Experiment 3.** Train and evaluate experience replay baseline (same fine-tuning, half of each batch in real base demos):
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

**Experiment 4.** Out-of-distribution placement (novel_scene_swapped). This is the base_red_cube task with the cube and the pad on each other's side of the table, at random positions within each side. In every base demo the cube starts at y < 0 and the pad is at y > 0, so the base policy has never seen this placement.

Ten demos are not enough to learn this scene (replay only reached 4% on it), so this experiment uses 200:
```bash
python pick_place_env.py --scenario novel_scene_swapped --collect 200 --out data/novel_full --seed 100000
```
Never put these demos under `data/base_train`: training loads every episode below the folder it is given.

```bash
# baseline: the base policy with no further training
python evaluate_policy.py --ckpt checkpoint/base.pt --out results/base.json

# naive fine-tuning on the swapped demos
python train_behavior_cloning.py --data data/novel_full/novel_scene_swapped --init checkpoint/base.pt \
       --epochs 100 --lr 3e-4 --out checkpoint/ft_swapped.pt
python evaluate_policy.py --ckpt checkpoint/ft_swapped.pt --out results/ft_swapped.json

# the same fine-tuning with experience replay
python train_behavior_cloning.py --data data/novel_full/novel_scene_swapped --replay data/base_train \
       --init checkpoint/base.pt --epochs 100 --lr 3e-4 --out checkpoint/er_swapped.pt
python evaluate_policy.py --ckpt checkpoint/er_swapped.pt --out results/er_swapped.json

python evaluate_policy.py --compare results/base.json results/ft_swapped.json results/er_swapped.json
```
In a trial run, the base policy scored 0% on the swapped scene. Fine-tuning alone reached 78% but dropped all three base tasks to 0%. Replay reached 98-100% and kept the base tasks at 93-98% (three training seeds).

**Experiment 5.** Memory novelty. Can the memory tokenizer tell that it has never seen a scene, such as `novel_scene_swapped` or a yellow cylinder with a purple goal? Commands and details are in `MEMORY_NOVELTY_README.md`.

---