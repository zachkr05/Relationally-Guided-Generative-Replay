# Project notes
### 0. Quick notes:

The pick-and-place environment file is:

```
pick_place_env.py
```

To watch the expert act just in the base_red_cube task, run:

```bash
python pick_place_env.py --scenario base_red_cube --view
```

To run the expert in 20 episodes of the base_red_cube, to check success rate:

```bash
python pick_place_env.py --scenario base_red_cube --episodes 20
```

---
### 1. Collecting demos

For collecting 20 demos (on novel_cylinder task) from the scripted expert (which saves robot state, actions, camera images, and scene graph):

```bash
python pick_place_env.py --scenario novel_cylinder --collect 20 --render --out data/
```
which should save each episode to `~/data`.

---
### 2. Collecting a real base dataset

For pre-training, 150 episodes per base scenario (base_red_cube, base_blue_cube, base_red_with_distractor) should work.

To do a collection in the command line:
```bash
for s in base_red_cube base_blue_cube base_red_with_distractor; do
  python pick_place_env.py --scenario $s --collect 150 --out data/base_train --seed 0
done
```
The collection should go to `~/data/base_train/<scenario>`.


For the novel scenarios, a held-out set of 5-10 demos might work (to match few-shot setup from proposal). Please use different `--seed` values so that the novel sets don't overlap.

For a collection in the command line:
```bash
for s in novel_cylinder novel_heavy novel_small novel_slippery novel_clutter novel_goal_color; do
  python pick_place_env.py --scenario $s --collect 10 --out data/novel_fewshot --seed 100000
done
```
The collection should go to `~/data/novel_fewshot/<scenario>`.


**Note.** Maybe consider making a `build_dataset.py` file for reproducibility later?