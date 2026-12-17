# Normal geodesics in the memory tokenizer

Two questions about the frozen `MemoryTokenizer`:

1. Is the geodesic distance from a hidden state to a learned familiar manifold a better novelty score than nearest-neighbour or local PCA distance?
2. Does one new coordinate, normal to that manifold and learned from a few examples of a new situation, help to predict what happens next?

Both are hypotheses. Nothing in the code assumes that geometry wins.

The follow-up in `MANIFOLD_UPDATES_README.md` asks what else a new situation can need: a bent surface or a context instead of a new coordinate. It uses the expansion of this experiment as its baseline.

The experiment is separate from the behavior-cloning and memory-novelty experiments. It only reads their checkpoints and episodes. The detectors of `MEMORY_NOVELTY_README.md` stay as they are and serve as baselines. Their tangent space is a local PCA of neighbours; the metric and the manifold here are new.

## Status on 2026-12-16

| Evidence | What it covers |
|---|---|
| Synthetic | 38 tests: exact solutions, derivatives, causality, padding, leakage (two of them read recorded episodes, one needs a GPU) |
| Real, small check | Recorded MuJoCo episodes, `--budget small`, **one tokenizer trained for 20 epochs on a laptop**. All tables are in `normal_geodesics.ipynb`; the raw files are not in git |
| Untested | `--budget full`, the five tokenizers trained on the server, a real GPU. Both scripts ran on a simulated GPU that reports any mixing of CPU and GPU tensors, and it found none |

The small check is there to show that the pipeline works and what to look at. It has 12 test scenes per condition and one training seed, so it decides nothing. On a laptop CPU it took 31 minutes for the detectors (1.7 GB of memory) and 15 minutes for two conditions of the expansion. With the full budget, each tokenizer has about four times as much to score for the detectors and about nine times as much for the expansion.

## Running it

Needs the episodes and the trained tokenizers of the memory-novelty experiment (`collect_memory_novelty_data.py`, `train_memory_tokenizer.py`) and no new packages.

```bash
python -m unittest tests.test_normal_geodesics -v     # includes a GPU check when there is a GPU
python collect_hard_pairs.py                          # 360 extra episodes, under a minute (MuJoCo)

python evaluate_normal_geodesics.py --budget small    # the declared subset
python evaluate_normal_geodesics.py --budget full     # every calibration and test episode, every tokenizer
python adapt_normal_bundle.py --budget full           # the expansion experiment
```

One GPU per tokenizer:

```bash
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$s python evaluate_normal_geodesics.py --budget full --runs tokenizer_seed$s & done; wait
python evaluate_normal_geodesics.py --budget full --summarize
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$s python adapt_normal_bundle.py --budget full --runs tokenizer_seed$s & done; wait
python adapt_normal_bundle.py --budget full --summarize
```

Every setting is in `configs/normal_geodesics.yaml`. `normal_geodesics.ipynb` shows the tables and reruns the analytic case.

## The five components

| | Component | Code | Definition |
|---|---|---|---|
| 1 | Transformer Jacobian | `geodesics/downstream.py` | `F_c(h)`: block 4 and the final normalization on the episode's own states before step *t* plus a candidate state `h`, output at *t*. `J_F` is its Jacobian |
| 2 | Pullback metric | `geodesics/metric.py` | `Ψ_c(h) = (h, λ F_c(h))`, `G_c(h) = I + λ² J_Fᵀ J_F`, applied with one JVP and one VJP |
| 3 | Point-to-manifold geodesic | `geodesics/solver.py`, `lbfgs.py` | minimizes `K Σ |Ψ_c(p_{i+1}) − Ψ_c(p_i)|²` over the code `z` of `p_0 = D(z)` and all interior knots, with `p_K = y` fixed |
| 4 | Logarithmic map | `geodesics/solver.py` | `v = K(−3p_0 + 4p_1 − p_2)/2` as an estimate of `Log_q(y)`, with the tangency check `J_Dᵀ G_c(q) v ≈ 0` |
| 5 | Normal-bundle expansion | `geodesics/normal_bundle.py`, `adapt_normal_bundle.py` | `D₊(z, η, c) = D(z) + B(z, c) η`, with `B` the metric-orthonormal normal part of directions learned from support episodes |

**Two different Jacobians.** `J_D` is the Jacobian of the decoder and spans the tangent space of the manifold (`solver.tangent`). `J_F` belongs to the transformer and only defines the metric (`PullbackMetric.push`). The column space of `J_F` is not the tangent space of anything here.

**Familiar manifold.** `M` is the image of the decoder of a small SiLU autoencoder (`geodesics/manifold.py`), fitted to the states of familiar training episodes only. This image also covers places no training episode visited. `code_gap` records how far the fitted starting point is from the nearest training code.

**Layer and context.** The states are the output of the third of four blocks, at every step, before the stride-8 compression. The context is the episode's own full-rate prefix and stays fixed along a path, so the metric depends on the query. Positions are already in these states and are not added again.

**λ.** 0 is the Euclidean fit. 1 is the first value to try. `balanced` is the λ at which both terms of the metric have the same average eigenvalue over familiar training states. The identity is a modelling choice: it keeps directions that the transformer discards.

**Solver.** L-BFGS with its own history and line search for every query, in double precision. The knots are written as the straight line plus a bend in scaled sine modes. That changes only the conditioning: the code and all interior knots stay free. The start is the best Euclidean fit out of three starts, `A(y)` and the codes of the nearest training states from two different episodes. Results are local numerical solutions. `straight` in the outputs is the length of the initial line and is never reported as a geodesic.

**Derivatives.** The attention and LayerNorm are written out with the layer's own weights. Fused attention has no forward-mode derivative. PyTorch's built-in LayerNorm silently returns a wrong gradient of a forward-mode derivative (checked in 2.4.1 and 2.9.1). Only the expansion needs that second derivative, and `test_gradient_through_the_normal_frame` guards it.

**What "stored tokens" means here.** `stored_steps` repeats everything with the block-3 states of the steps whose token is stored. `stored_tokens` uses the stored tokens themselves. No block comes after them, so `F` is the only computation that does: the frozen prediction heads.

## Protocol

| Split | Used for |
|---|---|
| Training scenes | tokenizer, autoencoders, banks, readouts |
| Validation scenes | stopping the autoencoders, the `tuned` settings, the numerical checks of the solver |
| Calibration scenes, familiar only | p-values |
| Support scenes | new directions `W`, refitted autoencoder, readouts |
| Test scenes | results |

No scene is in two splits, and the scripts stop if one is. Twins and retries of a scene share its id, so they stay together. No scene id, outcome or scenario name reaches the tokenizer.

- **Episode score:** the first step against a bank and a manifold of first steps, and the highest score over all steps against all steps. `p = min(1, 2 min(p_start, p_peak))`, flagged at 0.05. This needs at least 39 calibration episodes.
- **Two settings:** `declared` was fixed in advance (d = 4, k = 20, rank 4, K = 8). `tuned` picks d, k and the PCA settings on validation scenes, with the same criterion for every method. The swapped scene, the yellow/purple scene and the hard pairs take no part in that.
- **Rule:** how many of target color, relative side and grasp count have to change to match a training step.
- **Time controls:** `elapsed` scores a step by its number. `familiar_shifted` moves familiar episodes 200 steps later.

**Hard pairs** (`geodesics/hard_pairs.py`) share color, side and grasp count with their twin, and are identical to it until the plans diverge:

| Condition | Differs from its twin in |
|---|---|
| `hover_return` | an extra trip to the goal and back, one grasp as usual |
| `distractor_first` | the distractor is picked up and put back before the task |
| `hover_put_back`, `put_back_hover` | each other's twin: the same two grasps, put-down and trips in another order |

## Results of the small check (real episodes, one lightly trained tokenizer)

Full-rate states, balanced λ. The first three columns are shares of episodes flagged. Every method flagged 0 to 5% of familiar episodes, and every method except elapsed time flagged all 12 swapped scenes.

| Method | New values (B) | New relations or events (C) | Yellow/purple | C against familiar and B, AUROC | the same, equal time |
|---|---|---|---|---|---|
| Euclidean 1-NN | 0.42 | 0.84 | 0.08 | 0.89 | 0.84 |
| Mean k-NN | 0.44 | 0.88 | 0.08 | 0.92 | 0.87 |
| Local PCA, normal distance | 0.62 | 0.92 | 0.08 | 0.92 | 0.87 |
| Euclidean fit on M, d = 4 (declared) | 0.27 | 0.73 | 0.67 | 0.89 | 0.81 |
| Metric frozen at the fit, d = 4 | 0.27 | 0.68 | 0.75 | 0.89 | 0.82 |
| Optimized geodesic, d = 4 | 0.27 | 0.77 | 0.75 | 0.91 | 0.84 |
| Euclidean fit on M, d = 8 (tuned) | 0.54 | 0.94 | 1.00 | 0.96 | 0.93 |
| Metric frozen at the fit, d = 8 | 0.44 | 0.93 | 1.00 | 0.99 | 0.94 |
| Optimized geodesic, d = 8 | 0.48 | 0.96 | 1.00 | 0.99 | 0.94 |
| Rule: color, side, grasp count | 0.00 | 0.22 | 1.00 | 0.61 | 0.57 |
| Elapsed time only | 0.33 | 0.20 | 0.00 | 0.48 | 0.47 |

"Equal time" counts only the first 117 steps of every episode, the median length of a calibration episode.

**Detection**

- **The geodesic clearly beats local PCA in one of six combinations** of states and settings. On full-rate states with d = 8, its AUROC for C against familiar and B is 0.070 [0.049, 0.087] higher. With the declared d = 4 there is no gain (-0.010 [-0.042, 0.019]). In three combinations it is worse, for example on stored steps with d = 8 (-0.034 [-0.075, -0.004]).
- **Most of that gain comes from the learned manifold, little from the geodesic.** The plain Euclidean fit already reaches 0.96. The optimized path adds 0.005 [0.000, 0.011] over the metric frozen at the fit.
- **λ = 1 is nearly Euclidean.** The second term of the metric has 2.7% of the size of the first, and the geodesic is 1.4% longer than the Euclidean distance.
- **All distances react to time.** Every method flags all 40 familiar episodes that were moved 200 steps later.
- **Hard pairs:** over equally many steps, every distance is higher when a distractor was moved first (12 of 12 pairs). For an extra trip that holds in 96% of the pairs with local PCA and with the geodesic at d = 8, 79% with 1-NN, and 71% with the geodesic at d = 4. The rule stays at chance, as intended.
- **Errors of the tokenizer:** within a condition, no manifold or geodesic distance predicts them beyond 1-NN distance (0 of 120 intervals above zero). Pooled over conditions, 35 of the 48 geodesic intervals are above zero, so the scores mostly show which condition an episode belongs to.

**Solver**

- 270,000 geodesics without a failure, at most 49 iterations, tangency at most 0.008.
- 8 instead of 32 segments changes the length by at most 0.06%, and `|v|` matches the length within 0.3%.
- In 6 to 7% of the benchmark queries, another starting point leads to a different minimum. The best one was up to 1.2% shorter on full-rate states and up to 12.5% shorter on stored tokens.
- 0.3% of the states have two starting points at almost the same distance (2.5% in the worst setting).
- 2 to 5 ms per state on the CPU, against 0.1 ms for 1-NN and local PCA.

**Expansion** (one new coordinate; mean loss when predicting contacts and relation changes 10 steps ahead, lower is better)

| | Put back first | Swapped scene | Familiar episodes |
|---|---|---|---|
| No new coordinate | 0.202 | 0.115 | 0.057 / 0.045 |
| Learned direction, normal to M | 0.172 | 0.108 | 0.046 / 0.049 |
| The same direction, not projected | 0.173 | 0.107 | 0.047 / 0.050 |
| Random directions, normal to M | 0.194 | 0.100 | 0.052 / 0.047 |
| Autoencoder refitted with one more dimension | 0.193 | 0.098 | 0.061 / 0.038 |
| Raw features of the step | 0.122 | 0.033 | 0.034 / 0.041 |
| Frozen token | 0.175 | 0.053 | 0.053 / 0.036 |

- **A learned direction helps on put-back episodes** (-0.030 [-0.057, -0.005]) and beats random ones (-0.022 [-0.040, -0.001]).
- **Being normal to M is not what helps.** The unprojected direction does equally well.
- **On the swapped scene it does not help** (-0.007 [-0.015, 0.002]), and random directions do at least as well.
- **Familiar episodes** got slightly better in the put-back experiment and slightly worse in the swapped one (+0.004 [0.000, 0.007]).
- **This is no evidence for a missing dimension.** The frozen tokens already predict better than the expanded coordinates on the swapped scene, and equally well on put-back episodes.
- The construction is right: `J_Dᵀ G B` at most 3e-16, `Bᵀ G B` equal to the identity within 2e-15, `D₊(z, 0, c) = D(z)` exactly, one more rank at every sample, and no failed refit.

**Blind spots** (`blind_spots_table.csv`, distances relative to a familiar state's usual distance to its nearest training state)

- No change at all: the outcome reward, numbers in unused object slots, the order in which distractors are listed.
- Hardly visible: a **yellow** target moves the state by a third of the usual distance. That fits with the neighbour methods missing the yellow/purple scene.
- The order of two events can be read from the final token in 61% [58, 64] of the steps, with 50% being chance. Earlier layers know less.

## Output files

`results/normal_geodesics/<budget>/`:

| File | Content |
|---|---|
| `comparison_table.csv` | one row per method: alarm rates, AUROC, AUPRC, time per query |
| `comparison.csv`, `differences.csv` | every comparison with intervals, and geodesic minus each other method |
| `pairs.csv` | varied episodes against their twins, over the whole episode and over equally many steps |
| `beyond_nn.csv`, `downstream_error.csv` | whether a score predicts the prediction heads' errors beyond 1-NN distance, and those errors |
| `solver_summary.csv` | failures, ambiguous fits, iterations, tangency, share of the metric's second term |
| `<tokenizer>/episodes.csv` | every episode and method: scores, p-values, alarm |
| `<tokenizer>/steps.npz`, `steps_index.csv.gz` | every single score |
| `<tokenizer>/failures.csv` | every query that did not converge or has two equally close starting points |
| `<tokenizer>/resolution_*.csv`, `starts_*.csv` | 8, 16 and 32 segments; six starting points |
| `<tokenizer>/manifold.csv`, `metric_scale.csv`, `tuning.csv`, `runtime.csv`, `run.json` | fits, λ, settings tried, cost, provenance |

`results/normal_geodesics/adaptation/<budget>/`: `adaptation_table.csv`, `order_probe_table.csv`, `blind_spots_table.csv`, and per tokenizer `adaptation.csv`, `adaptation_checks.csv`.

## How to read the results

- A large distance shows that a state is far from the familiar ones. It does not show that a concept is missing or that another dimension is needed.
- `tangency` checks the optimizer. A familiar state has a normal log vector too, so normality is no sign of novelty.
- `D₊(z, 0, c) = D(z)` holds exactly. Old predictions can still change, because new inference gives familiar states a nonzero `η`. Compare the familiar columns of `adaptation_table.csv`.
- An expansion only helps if it beats `none`, the random directions *and* the refitted autoencoder with equally many coordinates.

## Limits

- **Elapsed time.** The states contain their position in the episode. Longer episodes reach positions that no familiar episode has, and every distance grows there. Use `higher_same_length` in `pairs.csv` before crediting a detector with noticing an event.
- **Local solutions.** A shorter path from another part of `M` can exist. `starts_*.csv` shows how often another start was better.
- **First order only.** Adding `Bη` is a straight step and not the Riemannian exponential map. One shared `W` assumes that an ambient direction means the same at every reference point; nothing is transported between tangent spaces.
- **Blind spots.** Two inputs with the same token cannot be told apart by any distance or new coordinate computed from it. `blind_spots_table.csv` lists changes that leave the representation exactly or nearly unchanged.
- **Simulation.** "Real" means recorded MuJoCo episodes of the scripted expert, not robot data.
