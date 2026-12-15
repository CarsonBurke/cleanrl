# Learning what a write is worth

The most informative comparison is between `relation` and `frozen_relation`. Both have the same allocation of memory, event encoder, decoder and optimization budget. A small network gets two raw 16-vectors. Training it increases net reward from 0.5211 to 0.8098. The address function learns a sharp match even though the simulator never provides a match label.

## Experiment

Each lifetime has eight new random unit vectors, each independently associated with a fair hidden sign. In each of two rounds, every vector appears in three shuffled offers followed by one shuffled quiz per vector. An offer discloses the vector, source and price. Buying reveals a sign and immediately costs the price. Sources are equally likely and their probabilities of telling the truth are 0.95, 0.12, 0.50 and 0.70. Those rates are fixed across lifetimes and hidden from the agents. A quiz pays one for a correct binary guess and zero otherwise. Only the chosen action's payoff is observed. The sign persists across rounds. A perfect memory can therefore solve round two for free.

Seed 1, CUDA, 256 batches of 256 lifetimes per entry, 64 decisions per training lifetime. Candidates share external random draws with independent world and policy random number generators. Data budgets match. Optimizers, parameter counts and replay budgets differ. Counterfactual and hybrid take three optimizer steps per batch. Evaluation freezes slow parameters and resets fast memory. The score is realized reward less costs per quiz, averaged equally over four worlds of 2,048 new lifetimes each.

- Standard prices are uniform from 0.02 to 0.22.
- Long has nine offers per key. It changes both delay and opportunities.
- Costly prices are uniform from 0.25 to 0.55.
- Crowded has 24 keys with three offers each.

The oracle knows source statistics and the offer count. Backward induction integrates the positive part of expected continuation gain minus a uniform price. At zero offers left it takes the more likely sign. It adds one free point for round two and divides by two. Guessing without information scores 0.5 in expectation. Remembering only quiz feedback and never buying scores 0.75.

## Five entries

| Method | Standard | Long | Costly | Crowded | Mean |
|---|---:|---:|---:|---:|---:|
| Oracle | .8845 | .9215 | .7776 | .8845 | .8670 |
| Counterfactual | .8828 | .9046 | .7572 | .8827 | .8568 |
| Bellman | .8792 | .8980 | .7690 | .8792 | .8563 |
| Attention | .8751 | .8882 | .7767 | .8732 | .8533 |
| Association | .8804 | .8472 | .7549 | .8808 | .8408 |
| Recurrence | .8145 | .8514 | .5996 | .8047 | .7675 |

The table records the original competition. The first two are effectively tied at this resolution. Paired standard errors use the variance of within-lifetime differences, summed across independent worlds and divided by the squared number of worlds after scaling by sample count. They describe test noise for these fits only. A single training seed cannot establish typical training performance. The later controls are exploratory and reuse the same evaluation worlds.

Counterfactual predicts both cue signs and quiz payoffs, evaluates the same decoder after each possible write, and fits a premium for future offers by a detached Bellman target. Bellman estimates a purchase threshold using suffix sums of prediction errors settled against observed rewards. Attention learns signed evidence and verifies earlier prefixes. Association fits action values from future payoffs weighted by detached memory affinity. Recurrence updates a fixed matrix through multiplicative key features. The first four supply a similarity function that already favors identical keys.

## How much structure is needed?

| Control | Mean net | Repeated quiz | After 128 distractors |
|---|---:|---:|---:|
| Flat GRU | .5115 | — | — |
| Frozen independent projections | .5095 | — | — |
| Learned independent projections | .8348 | 99.73% | 87.43% |
| Frozen pair MLP | .5211 | 57.32% | 56.40% |
| Learned pair MLP | .8098 | 100% | 99.37% |
| Pair MLP with counterfactual purchases | .8485 | 99.66% | 95.75% |
| Counterfactual with supplied similarity | .8568 | 100% | 100% |

The recall test replays the first round of 512 lifetimes. It removes all second-round offers and inserts either zero or 128 unrelated fresh quizzes with binary feedback before querying the eight original keys again. This tests interference under a distribution shift. It uses 4,096 answers per condition with dependence within each lifetime. Dashes indicate unmeasured conditions.

The GRU receives the recurrent entry's prefix supervision and a flat 192-unit state. The other discovery controls start from Association. Each past event writes a learned vector. For a later query q the memory is the sum of earlier event vectors weighted by a learned function of q and each earlier key. For the pair MLP that function is

    sigmoid(w · SiLU(A q + B k) + b)

A and B start independently. There is no dot product between keys, equality test or distance input. Mean gate weights for identical and unrelated inputs went from .0457 and .0452 to .8184 and .00072. The network learns this through later action-reward prediction and purchase regression. A stopped copy of the gate also assigns future rewards to offers, so the purchase objective is approximate. The method supplies event storage, pairwise access and summation. Storage grows with history and all-pairs replay takes quadratic work. These results leave open whether bounded recurrent weights can discover the same behavior.

The hybrid uses a separate 16-unit pair MLP with the counterfactual objective. Its gate went from .0463 and .0457 to .9672 and .00139. The exact self-gate multiplies each hypothetical update, including the change in the offer count. On long sequences, second-round purchases fell from 1.362 per key for the 24-unit relation model to .0085 for the hybrid. This comparison changes the decoder, training objective and replay count as well as the purchase rule.

The writer gets gradients from external quiz and cue verification through the recorded writes. The option head cannot train the writer by inflating its own predictions. This is a deliberate restriction. It leaves the general self-modifying critic and the quality of a Bellman approximation to full lifetime gradients unresolved. The diagnostic named no_quiz_feedback replaces quiz rewards by 0.5. Some entries encode it as a loss, so it is a corruption test.

## What the Bellman term bought

Job 953 evaluated a fresh fit twice on identical draws, zeroing only the option premium for the second evaluation. The learned premium added .00300 mean net reward with paired standard error .00057. The difference between the two leading competitors in this rerun was .00034 with paired standard error .00062.

| World | With waiting | Without waiting | Difference |
|---|---:|---:|---:|
| Standard | .88294 | .87449 | +.00845 |
| Long | .90419 | .88705 | +.01714 |
| Costly | .75641 | .78000 | −.02359 |
| Crowded | .88310 | .87310 | +.01000 |

For long sequences, waiting reduced the first-round bill from .1614 to .1230 while losing only .0042 in accuracy. For costly offers it cut first-round purchases from .581 to .074 per key and accuracy from .753 to .533. The premium sees confidence and accumulated offer mass. It has no input for the prevailing price distribution or the true number of opportunities left. It prices waiting using training conditions. An empirical score can exceed the oracle expectation on a finite sample.

## Reproduction

From the repository root, use the following commands. Logs are written under runs/Toy__write_arena_*/ with TensorBoard events, results.json and paired.pt in each entry directory. The report uses the most recent completed run per entry. A repeat with the same seed can differ slightly on GPU.

```bash
mlq submit --name toy_write_competition --max-parallel-runs 1 --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 --env TORCHINDUCTOR_COMPILE_THREADS=1 -- \
  .venv/bin/python -u -m scripts.write_arena.compete \
  counterfactual association recurrence attention bellman plain discovery frozen \
  relation frozen_relation myopic hybrid
mlq submit --name toy_write_analysis --max-parallel-runs 1 --cwd "$PWD" -- \
  .venv/bin/python -m scripts.write_arena.report
mlq submit --name toy_write_tests --max-parallel-runs 1 --cwd "$PWD" -- \
  .venv/bin/python -m pytest -q tests/test_write_arena.py
```

All jobs had a parallel limit of one. Jobs 937 and 950 ran protocol tests, with eight passing in the final suite. Jobs 938–942 ran counterfactual, association, recurrence, attention and Bellman respectively. Jobs 943–947 ran the GRU, learned projections, frozen projections, pair MLP and standalone myopic control. Job 948 repeated the recall probes, 949 ran the hybrid, 951 produced an intermediate report, 952 froze the pair MLP, 953 ran the same-model intervention and 954 produced the paired comparison.
