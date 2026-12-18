# Bend, modulate, or expand: updating the familiar manifold

The expansion in `NORMAL_GEODESICS_README.md` always answers a new situation with a new coordinate. This experiment asks first what kind of change the new states need, and compares several ways to make it:

| If the displacement from the familiar manifold is explained by | Change | Here |
|---|---|---|
| nothing beyond noise | none | `No update` |
| where on the manifold the state is (its footpoint) | bend the surface | new decoder weights, with free or pinned codes |
| the footpoint and a slow context | modulate the surface | a scale and a shift on every hidden unit of the frozen decoder |
| neither | add a coordinate | one normal direction, shared (the current method) or varying with the code |

It uses the same tokenizers, episodes, splits, metric and readout as the current experiment, and the current method is a row in the same table. The tokenizer, its heads and the policy stay frozen.

The proposal came with numbers from another testbed and a modulation module. Neither was available, so both are **reconstructed from the text** and may differ in details.

## Status on 2026-12-17

| Evidence | What it covers |
|---|---|
| Tests | 35 tests: the formulas against finite differences or dense solutions, causality, leakage between scenes |
| Synthetic | `manifold_update_testbed.py` on five seeds that were not used for choosing settings |
| Real, small check | Recorded MuJoCo episodes, `--budget small`, **one tokenizer trained for 20 epochs on a laptop**, two conditions, d = 8 |
| Untested | `--budget full`, the tokenizers trained on the server, d = 4 for the updates, a real GPU. On a simulated GPU, no CPU and GPU tensors were mixed |

The small check shows that the pipeline works. With 24 test scenes per condition and one tokenizer it decides nothing.

## Running it

Needs the episodes and tokenizers of the memory-novelty experiment and `collect_hard_pairs.py` of the current one. No new packages.

```bash
python -m unittest tests.test_manifold_updates -v
python manifold_update_testbed.py                  # synthetic, CPU, under an hour on a laptop

python update_manifold.py --budget small           # the declared subset
python update_manifold.py --budget full            # four conditions, d = 8 and d = 4, every tokenizer
```

One GPU per tokenizer:

```bash
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$s python update_manifold.py --budget full --runs tokenizer_seed$s & done; wait
python update_manifold.py --budget full --summarize
```

`--parts diagnose adapt stream motion` runs some of the parts. If `evaluate_normal_geodesics.py` has finished with the same budget, its geodesic scores appear in the motion tables. Results go to `results/manifold_updates`, settings are in `configs/manifold_updates.yaml`.

On a laptop CPU the small budget took 37 minutes, with another job running. The full budget has twice the conditions, twice the dimensions and about three to five times the states.

## What is computed

**Diagnosis** (`geodesics/diagnosis.py`). `tau` is the mean squared displacement of new states relative to held-out familiar ones. `rho_q` is what remains after a nearest-neighbour regression on the footpoint, `rho_qc` after footpoint and context, each relative to familiar states treated the same way. A neighbour always comes from another scene, and p-values exchange whole scenes. The verdict goes by the share of the excess `tau − 1` that is left, at most 0.25 for "explained". Fixed ratio cutoffs would depend on the size of the change.

**Context on real episodes.** The only context tried is a constant offset of an episode, estimated from its own past. Conditions are not labelled for the diagnosis.

**Updates** (`geodesics/updates.py`)

| Update | Objective |
|---|---|
| Free codes | distance of the states to the moving surface |
| Pinned codes | every state stays at the code of its old footpoint |
| Linear step | the pinned problem, linearized in the weights and solved once by conjugate gradients, with damping |
| Task-aware metric | pinned, with the Fisher information of the frozen prediction heads in the metric. No policy reads this memory, so the heads stand in for one |
| Modulation | pinned, `c = 0` gives the familiar decoder exactly. The context is given, or inferred from the episode so far |
| Retrained autoencoder | the usual way, with the encoder frozen or trained too |

Anchors hold familiar codes in place unless new states lie next to them. The shell term compares tangent projectors, which equals the change of the unit normal in codimension 1 and also works in higher ones.

**Measures.** *Squared distance* on other scenes, 1 for familiar validation states. *Readout, trained again* predicts contacts and relation changes 10 steps ahead, as in the current experiment. *Old readout* was fitted to the old codes and never retrained, so it tests whether codes kept their meaning. *Frozen heads* read the point of the surface instead of the state.

**Stream** (`geodesics/contexts.py`). A learner without labels: CUSUM alarm, then 12 episodes to collect, then recall a stored surface, or diagnose and add one. It watches the distance to the surface *in use*. Two opposite bends are equally far from the familiar surface, so a detector on that distance cannot see the switch.

**Motion** (`geodesics/transitions.py`). A model of `z(t+4) − z(t)` given `z(t)`, because distances cannot see behavior that visits familiar states in another order.

## Results: synthetic

Mean over five seeds. Distances are in units of the world; `d` = 2.

**Diagnosis on the Swiss roll: 20 of 20 verdicts right.**

| What happened | tau | rho_q | rho_qc | Verdict |
|---|---|---|---|---|
| noise only | 1.01 | 1.02 | 1.02 | no change |
| smooth bump | 7.77 | 1.04 | 1.14 | bend |
| random offset | 86.9 | 89.1 | 89.2 | expand |
| bump, then its opposite | 7.66 | 7.94 | 1.14 | modulate |

**Updates for the smooth bump.** *Meaning* is the distance between where a code decodes and where it should decode now.

| Update | Set | Meaning | Slide | Drift elsewhere |
|---|---|---|---|---|
| none | 0.033 | 0.031 | 0 | 0 |
| free codes + anchors | 0.018 | 0.026 | 0.022 | 0.006 |
| **pinned codes + anchors** | 0.019 | **0.015** | 0.004 | 0.005 |
| pinned, no shell term | 0.019 | 0.015 | 0.004 | 0.006 |
| pinned, no anchors | 0.015 | 0.011 | 0.005 | 0.159 |
| modulation, pinned + anchors | 0.021 | 0.018 | 0.005 | 0.007 |
| modulation, free + anchors | 0.019 | 0.024 | 0.018 | 0.008 |
| one linear step | 0.025 | 0.022 | 0.005 | 0.003 |
| autoencoder, encoder frozen | 0.043 | 0.304 | 0.292 | 0.054 |
| autoencoder, both trained | 0.021 | 0.361 | 0.356 | 0.922 |

- **Pinning works as proposed.** It costs 7% on the set and removes 52% of the error in meaning, against 17% with free codes.
- **Pinning helps, not modulation as such.** With free codes, modulation slides too.
- **The shell term changes nothing** at this strength. The anchors do the work.
- **Retraining the decoder with a frozen encoder is not the pinned objective here.** The encoder puts shifted states 0.07 code units from their footpoint, which is 0.33 in space. With footpoint codes the same training reaches 0.015.
- **A random offset** defeats every bend (0.112 to 0.113, as without an update). One new coordinate explains it, which is easy with a single normal direction.
- **The fold** that free codes caused in the proposal (82.7° tilt) did not appear here (at most 3.4°). Anchors and the shell term were on.

**Growth in 64 dimensions**, one factor whose direction turns along the manifold (1 is the noise floor):

| New coordinates | Set |
|---|---|
| none | 2.16 |
| 1 / 2 / 4 / 8 / 16 shared directions | 1.78 / 1.51 / 1.17 / 1.04 / 1.03 |
| 1 direction that varies with the code | 1.05 |

So one shared direction, as in the current experiment, can miss most of a single factor.

**Seven regimes in sequence, 64 dimensions, no labels.** Distance to the surface in use, 1 is the noise floor. The fixed rules are told where every regime begins; the learner is not.

| After the whole stream, tested on | familiar | bend | opposite bend | new factor |
|---|---|---|---|---|
| Frozen | 1.00 | 1.59 | 1.59 | 2.14 |
| Bend every regime, free codes | 1.42 | 1.29 | 1.96 | 2.18 |
| Bend every regime, pinned codes | 1.23 | 1.21 | 1.56 | 2.22 |
| One shared direction per regime | 0.95 | 1.13 | 1.13 | 1.71 |
| **Learner: diagnose, then act** | 1.00 | 1.11 | 1.10 | 1.05 |

- **It chose the right kind of change for every new regime** in all five streams: bend, bend, new motion, expand. It usually noticed within two episodes.
- **The familiar surface stays exact.** Rules without contexts forget it, pinned codes less than free ones. After free updates the old motion model no longer fits the codes of familiar episodes (surprise 1.74 instead of 0.02, with pinned codes 0.26).
- **It is not free of false alarms:** three in five streams of 165 episodes. One of them mixed two regimes in its buffer and added a surface that nobody needed, which the learner then recalled instead of the right context.
- **A detector on the distance to the familiar surface** raises an alarm in every episode before and after the switch from bend to opposite bend, so it cannot tell them apart.

## Results: small check (real episodes, one lightly trained tokenizer)

**Reach.** With d = 4, about 30% of the familiar states and up to two thirds of the new ones are farther from the manifold than its local reach, where the footpoint is ambiguous and none of this is well defined. With d = 8 it is at most 6%. That is why d = 8 comes first here, although the current experiment declared d = 4.

**Diagnosis (d = 8, 24 scenes).** The planted changes are synthetic changes of real familiar states. They show what the diagnosis can recognize with this much data.

| Condition | tau | share left by the footpoint | and by an offset per episode | Verdict |
|---|---|---|---|---|
| planted: bend | 2.03 | 0.19 | 0.17 | bend |
| planted: offset per episode | 2.01 | 1.39 | 0.25 | modulate (borderline) |
| planted: new factor | 2.00 | 1.38 | 1.28 | expand, 1 direction |
| familiar, object position, goal position, more objects, goal occupied, grasp failure | 1.00 to 1.18 | | | no change |
| scene swapped | 1.87 | 0.51 | 0.46 | expand, 0 directions |
| wrong object | 2.10 | 0.38 | 0.37 | expand, 0 directions |
| repeated grasp | 1.80 | 0.58 | 0.51 | expand, 0 directions |
| put back first | 1.92 | 0.64 | 0.55 | expand, 0 directions |
| dragged | 1.40 | 0.49 | 0.84 | expand, 0 directions |
| stacked, object slip, slow motion, hover and return | 1.22 to 1.27 | 0.60 to 1.50 | 0.45 to 1.19 | expand, 0 directions |

- **No real condition is a pure bend, and none shows one clear new direction.** About half of the change in the swapped scene follows from where the state is on the manifold. The rest is a mixture.
- **An offset per episode explains almost nothing more.** Other contexts were not tried.
- With 40 scenes the planted offset is missed by a hair at d = 8 (0.26 instead of 0.25).

**Updates.** Mean loss or relative squared distance, lower is better. In brackets: difference to the current method, 95% interval over test scenes.

| | Swapped scene: distance² | readout | old readout | Put back first: distance² | readout | old readout |
|---|---|---|---|---|---|---|
| No update | 2.02 | 0.046 (−0.023 [−0.049, −0.003]) | 0.546 | 2.54 | 0.265 (+0.045 [0.008, 0.081]) | 0.522 |
| **Normal coordinate, shared (current)** | 1.65 | 0.070 | 0.546 | 1.83 | 0.220 | 0.522 |
| Normal coordinate, varying direction | 1.38 | 0.071 (+0.001 [−0.027, 0.026]) | 0.546 | 1.73 | 0.208 (−0.012 [−0.033, 0.009]) | 0.522 |
| Bend, free codes | 1.39 | 0.038 (−0.032 [−0.057, −0.009]) | 0.547 | 1.85 | 0.229 (+0.009 [−0.030, 0.048]) | 0.461 |
| Bend, pinned codes | 1.44 | 0.046 (−0.024 [−0.050, −0.004]) | 0.554 | 2.08 | 0.229 (+0.009 [−0.026, 0.041]) | 0.513 |
| Bend, pinned, linear step | 1.47 | 0.048 (−0.021 [−0.047, −0.001]) | 0.533 | 2.20 | 0.246 (+0.026 [−0.011, 0.060]) | 0.517 |
| Bend, pinned, task-aware | 1.44 | 0.046 (−0.024 [−0.049, −0.004]) | 0.550 | 2.10 | 0.234 (+0.014 [−0.021, 0.046]) | 0.520 |
| Modulation, context inferred | 1.61 | 0.058 (−0.012 [−0.027, −0.001]) | 0.545 | 2.23 | 0.176 (−0.044 [−0.069, −0.021]) | 0.520 |
| Modulation, context given | 1.62 | 0.051 (−0.019 [−0.040, −0.003]) | 0.545 | 2.24 | 0.215 (−0.005 [−0.039, 0.027]) | 0.520 |
| Autoencoder, encoder frozen | 1.39 | 0.047 (−0.023 [−0.047, −0.003]) | 0.458 | 1.77 | 0.171 (−0.049 [−0.080, −0.019]) | 0.454 |
| Autoencoder, both trained | 1.38 | 0.052 (−0.018 [−0.046, 0.004]) | 0.347 | 1.76 | 0.167 (−0.053 [−0.091, −0.015]) | 0.394 |
| Frozen token, no manifold | | 0.053 (−0.017 [−0.048, 0.018]) | | | 0.175 (−0.045 [−0.079, −0.013]) | |

- **No update is clearly better than the plain frozen token.** On the swapped scene all 11 intervals of the difference include zero. On put-back episodes 8 of the 11 rows are worse than the token, and the other three (both autoencoders and modulation with inferred context) are level with it.
- **On the swapped scene the current method makes predictions worse** than no update. Bends avoid that, but only free codes improve on no update, barely (−0.008 [−0.018, −0.000]).
- **The advantage of pinning does not show up here.** The old readout works no better on new scenes with pinned than with free codes, and on put-back episodes it works worse. On familiar episodes free codes cost a little on the swapped scene (+0.004 [0.001, 0.008]), pinned ones nothing.
- **The gain of modulation on put-back episodes comes from inferring the context.** With the context given it disappears. The inferred context changes within an episode, so it probably tells the readout when the episode stopped looking familiar.
- **A varying direction** explains more distance than a shared one on both conditions, without a clear gain in prediction.
- **The task-aware metric** makes no visible difference.
- Every bend moves familiar states off the surface a little (squared distance 1.05 to 1.16). Modulation and new coordinates do not.

**Stream** (six blocks of 20 episodes, then familiar ones backwards; squared distance on other scenes, with the difference to frozen)

| | familiar | scene swapped | put back first | object slip |
|---|---|---|---|---|
| Frozen | 1.05 | 1.83 | 2.25 | 1.71 |
| Bend every regime, free codes | 1.22 (+0.17 [0.13, 0.21]) | 1.42 (−0.41 [−0.54, −0.27]) | 2.07 (−0.18 [−0.27, −0.10]) | 1.70 (−0.02 [−0.07, 0.04]) |
| Bend every regime, pinned codes | 1.19 (+0.14 [0.12, 0.17]) | 1.51 (−0.32 [−0.45, −0.19]) | 2.09 (−0.16 [−0.24, −0.09]) | 1.59 (−0.12 [−0.15, −0.09]) |
| **Learner: diagnose, then act** | 1.04 (−0.01 [−0.02, −0.00]) | 1.33 (−0.50 [−0.61, −0.40]) | 1.46 (−0.79 [−0.91, −0.66]) | 1.59 (−0.12 [−0.16, −0.09]) |

- **The learner keeps the familiar surface and fits the new regimes at least as well as the fixed rules.** It noticed the swapped scene and the put-back episodes at once and recalled the right surface when the swapped scene returned.
- **It missed the change to object slip**, and needed 5 episodes to notice the first return to familiar ones.
- **The frozen heads do not benefit.** Their error on all four conditions is the same with and without updates, within 0.004. Object slip is the largest difference (0.109 frozen, 0.107 learner, 0.105 bends).
- Episodes played backwards set off a motion alarm in the first episode.

**Motion**

| AUROC | Distance to M | 1-NN | Motion | Distance and motion |
|---|---|---|---|---|
| familiar episodes played backwards | 0.50 | 0.50 | 1.00 | 0.96 |
| slow motion (12 episodes) | 0.83 | 0.93 | 0.97 | 0.97 |
| C against familiar and B | 0.96 | 0.88 | 0.98 | 0.97 |
| the same, equal time | 0.92 | 0.83 | 0.91 | |

- **Motion sees what distances cannot.** Played backwards, an episode contains the same states, so every distance is blind by construction.
- **On the recorded conditions it adds little.** Over equal time there is no gain over the distance.
- The distance flagged 6 of 36 familiar episodes at a 5% level, all just above the threshold. The medians of both sets agree, so this is probably chance. Check `false alarms (familiar)` in the full run.

## Limits

- The diagnosis needs footpoints within the reach. For d = 4 it often does not have them.
- "Expand" means "not explained by the footpoint or the context that was tried". `directions` = 0 next to it means that no single new direction stands out, so the change is a mixture.
- A linear step with damping 1e-4 is cautious. It reaches the exact projection only for much smaller damping.
- The learner fits a new context to 9 episodes and calibrates it on the rest, so its noise level is rough.
- The diagnosis and the readout treat steps of one episode as one scene, but the updates weight every state equally.
- Policy fine-tuning and replay are not part of this experiment. Nothing here shows that a better manifold makes a better policy.
