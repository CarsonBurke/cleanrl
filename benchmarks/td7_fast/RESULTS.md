# Several TD7 arms in one process

`cleanrl/td7/fast/td7_practice_stack_v1.py` runs K arms of `td7_practice_control_v2` / `td7_practice_value_v11` side by side as one stacked learner.
Measured 2026-12-25 on an RTX 5090 and a Ryzen 9 9900X. Job numbers are mlq's.

| | arms x 500k steps | wall time | arm-steps/s |
|---|---|---|---|
| stack, 10 arms (final code, job 47350) | 10 | 21.7 min | 3,832 |
| stack, 8 arms (before the last speed-up, job 47307) | 8 | 19.7 min | 3,385 |
| old trainer, 8 processes, from its measured update rate | 8 | about 102 min of updates alone | at most 656 |

Wall times include compiling (about 20 s). Both stacks had the GPU to themselves; a few CPU jobs ran beside them.
**The target of 8 arms in 10 to 15 minutes was missed** for these arms. Why, and for which arms it is within reach, is under "What limits it now".

## Use

    mlq submit --name NAME --max-parallel-runs 12 --cpus 10 --vram 5G --time-limit 60m --cwd "$PWD" --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- \
      .venv/bin/python -u cleanrl/td7/fast/td7_practice_stack_v1.py --exp-name NAME --arms benchmarks/td7_fast/ten_arms.json --env-threads 10

An arm is a JSON object: `rule` (control_v2 or value_v11) and any field of `Arm` in the script. Each arm gets its own folder, `runs/HalfCheetah-v4__NAME_ARM__SEED__TIME`.

- Put about 10 arms in a stack. Do not run two stacks, or a stack and another trainer, at once without MPS: they take turns on the GPU.
- `scripts/autocull.py` cannot judge a stack, because one job has several run folders. Give an arm its own `stop_at`; stopping one by hand is not possible.
- An exception in one arm ends all of them.

## Where the time went

Updates per second of the old trainer (control_v2), nothing else on the GPU (jobs 47208 and 47209):

| processes | updates/s, all together | each | under a private MPS server |
|---|---|---|---|
| 1 | 1,425 | 1,425 | 1,292 |
| 2 | 1,318 | 659 | |
| 4 | 1,308 | 327 | 3,343 |
| 8 | 1,312 | 164 | 5,156 |

- One update was 355 kernels of 2 us on average: 699 us of kernels in 747 us. So the GPU was busy, but with kernels too small to fill it. The bet
  that launches dominate was half right: launching did not hold the GPU up, the smallness of the kernels did.
- Processes side by side gain nothing without MPS. Eight arms at once took as long as eight in a row.
- MPS alone gives 3.9 times the old rate with no change of code. That is the fallback for trainers the stack does not cover.
- An environment step cost 44-66 us, an action 95-115 us alone and 1,100 us beside seven other processes.

## The stack

Arm-updates per second, GPU otherwise idle (jobs 47338 and 47339; torch's peak memory with 501k rows of replay per arm):

| K | control arms | us per stacked update | all arms practising | memory |
|---|---|---|---|---|
| 1 | 2,120 | 472 | | 0.3 GB |
| 2 | 3,650 | 548 | | 0.5 GB |
| 4 | 6,484 | 617 | | 0.9 GB |
| 8 | 9,039 | 885 | 8,139 | 1.7 GB |
| 9 | 9,568 | 941 | | 1.9 GB |
| **10** | **9,969** | 1,003 | 8,898 | 2.1 GB |
| 12 | 8,541 | 1,405 | | 2.5 GB |
| 16 | 10,455 | 1,530 | | 3.3 GB |

K = 1, 2 and 4 are from job 47304, before the last change, which hardly touches them. The whole process took 2.4 GB with 8 arms and 2.8 GB with 10; an old one takes 1.2 GB.

It stops paying at 10. cuBLAS has a fast kernel that it uses only while a product has no more 64 x 64 tiles than the GPU has SMs (170): 10 arms fill 160.
Two stacks of 10 under MPS reach 11,065, 11% more than one (job 47340).

What made the difference, in the order it was found:

- One stacked batch and one CUDA graph for all arms. This is most of it.
- `bmm + bias` instead of `baddbmm`, which copied every bias first (40 kernels per update).
- Twin critics read a shared input once, and no gradient is formed for inputs that need none.
- Products are cut to the sizes cuBLAS is quick at (`gemms.py`).
- The replay sampler asks for a whole tree node at once instead of entry by entry: 44 to 19 us.
- Whole episodes are lived in C, one thread per arm. Evaluation runs in the background, planning in processes.

## What limits it now

In the 10-arm run 10,000 steps of every arm took 26 s: 22.7 s updates, 1.5 s physics, 0.9 s planning, 0.3 s other rollout work.

The updates are kernel time through and through (872 of 880 us at K = 8, before the last change): 537 us matrix products at about 50 TFLOP/s in TF32, 112 us Adam,
which is bound by memory traffic, 31 us replay, and about 190 us in some 110 small kernels. Going much faster needs fewer or cheaper operations, that is a change of
what is computed: fewer updates, or lower precision. Neither was tried.

At the measured 885 us, 8 control arms in normal physics need 14 minutes of updates, so they should finish in about 15. That was not run. The arms that were run
cost more: practising arms value every next state twice (+11%), and fine physics takes eight times the simulation.

## Does it learn the same?

**One update.** From the same weights, rows and noise (`tests/test_td7_stack.py`, three arms with different rules):

- fp32: weights agree to 1e-5 of an Adam step after 1 and 2 updates, as close as the old trainer compiled and uncompiled. After 50 updates the gap is below
  0.1% of the distance travelled. Counts, targets and value bounds are equal.
- TF32, which both use for training: the stack is off by 8e-3 to 9e-3 in the moments. The old trainer's own TF32 is off from its fp32 by 6e-3 to 2e-2.
- **A life from birth**: 43 episodes uploaded between bursts, 320 updates, 42,617 rows, all three kinds of target copies, and the weights exported to act. All
  networks end within 0.2% of the distance they moved, exported weights within 0.1% of their size, and change scales are equal. This holds when no draw falls on
  the edge of a row. With raw draws the old trainer, compiled against uncompiled, parts from itself by about a tenth within ten updates, and so does the stack
  (job 47389).
- After 100 to 250 updates rounding changes which rows are drawn, and learners part. The old trainer parts from itself in the same way after a change of
  one rounding in its weights (`agree.py`, job 47216).

**Neighbours.** An arm is bit for bit the same whatever runs beside it, however much that learns, and if it stops.

**Data.** With a stub for the learner, the real main loops of both trainers gave the same rows, wants, allocations, update counts, logs and evaluations in 16 comparisons,
with up to 26 broken episodes in an arm (`same_life/run.sh`, jobs 47249 to 47252). Two things differ: the last bit of some planned allocations, and the log lines of the last partial
episode, which is never learnt from. In the real runs the 26 random episodes are identical to the recorded old runs.

**One known difference.** The old sampler adds up priorities in float32. At 500k rows it draws another row than it should in 1.7% of draws; row probabilities are off by
0.3% in total. The stack samples exactly.

**Real runs, 8 against 8** (`streams/`, job 47386). The control arm to 200k steps, eight old runs and one stack of eight. Everything is at seed 1; only the random
numbers for the batches differ between runs. Pay in thousands, mean (sd) of eight:

| | old | stack | stack - old, 95% interval | p (permutation) |
|---|---|---|---|---|
| whole life to 200k | 1,902 (73) | 1,930 (52) | +28 +- 68 (+1.5%) | 0.39 |
| 150-200k only | 703 (36) | 715 (25) | +12 +- 33 (+1.7%) | 0.46 |
| evaluations from 150k on | 14,521 (1,127) | 14,729 (674) | +208 +- 994 | 0.68 |

No difference found. For this arm at 200k steps, the stack is between 2% worse and 5% better in life pay.

**Real runs to 500k.** Life pay in millions, one number per run (stack: jobs 47307 and 47350):

| arm | old | stack |
|---|---|---|
| control | 6.85, 6.74 | 6.50, 6.60 |
| control_fine | 5.35, 5.52 | 5.22, 5.06 |
| control, one update per step (old: earlier v1 trainers, not quite the same rules) | 6.32, 6.33 | 6.25, 6.41 |
| v11 | 10.40 | 8.76, 7.96 |
| v11_fine | 3.44 | 4.79, 4.79 |

In both control rows both old runs beat both stack runs, by 3 to 6%. That looked like a fault, and is why the 8 against 8 was run. At 200k steps the same
two pairs already showed 7% in the control row; with eight a side it vanished and changed sign, so those two pairs were chance. The 8 against 8 did not cover fine physics, v11, or
steps 200k to 500k. For those there are only the runs above, which are too few to show or exclude a difference, and v11's go opposite ways in the two physics.

## v2: the one rule as a third kind of arm

`cleanrl/td7/fast/td7_practice_stack_v2.py` adds `one_rule_v3`, the learner of `cleanrl/td7/one_rule/td7_one_rule_v3.py`. v1 is unchanged. The rule itself (`OneRule`), its prices and its
belief are imported, not copied; the belief is a field of the arm.

**The planned job** is `one_rule_ten.json`: four one_rule_v3, three value_v11, three control_v2, seed 1. Arms of a rule differ in `stream` alone (201 to 210), which seeds
the random numbers of the batches: rows, target noise, wants, actor noise. First weights, body, action noise and the rule's own draws come from seed 1 in all ten, so the
first 26 episodes are the same in all ten (checked).

    mlq submit --name one_rule_ten --max-parallel-runs 1 --cpus 10 --vram 6G --memory 12G --time-limit 60m --cwd "$PWD" --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- \
      .venv/bin/python -u cleanrl/td7/fast/td7_practice_stack_v2.py --exp-name one_rule_ten --arms benchmarks/td7_fast/one_rule_ten.json --env-threads 10 --seed 1
    .venv/bin/python benchmarks/td7_fast/life_pay.py one_rule_ten

**The arms of the new rule are not independent in one respect.** Which of several untried skills with equal prices goes first is drawn from the seed too, so all four try them in one order. In the
timing job below the order of first tries was identical in all four as far as each had got, 31 to 35 skills: pay, -4, +14, -15, +13, +2 and so on. A lucky or unlucky order is then shared by all four.
`"tie_seed"` in an arm changes this draw alone; `one_rule_ten.json` gives each of the four its own, since four arms with one order would share its luck and spread too little.

**Time: about 25 minutes, with the GPU to itself.** Estimated from a timing job of the ten arms over 80,000 steps, on other streams (47455): 10,000 steps of every arm take 31 s, 22.5 s of it updates, 7.0 s
prices and plans, 1.5 s the rest, level from 40,000 steps on. 3.9 GB of GPU memory. Beside another GPU job it would take much longer.

What a choice costs, with the price code of 14:18 on 25 December: 105 ms of kernels in 160 ms if all skills are solved in one batch, 220 to 235 ms in the trainer's batches of 12 (47451, 47454).
The first choice was the same in 60 of 60 states, the indices equal to 4e-5. Four arms at once:

| | four choices, s per episode end |
|---|---|
| in turn, batches of 12 (47449) | 1.0 |
| in four threads, batches of 12 (47449) | 1.05 |
| each rule in its own process, batches of 12, no MPS (47453) | 1.3 at 80,000 steps |
| **in turn, one batch of 36** (47455) | 0.7 |

The kernels alone would be 0.42 s, so staggering or parallel arms can't gain much. Fewer or smaller kernels in `exact_price.py` could; most of them interpolate its transition tables.

**The same learner?** `test_one_goal_at_a_time`: three arms with different goals, pay among them, changed twice. After 2 updates weights agree with the single trainer's to 1e-5 of an Adam step, after 50 to
between 2e-5 and 0.02. The old trainer compiled against uncompiled gives 1e-5 to 0.07 (47430).

**The same life?** `same_life/run_one_rule.sh`: both main loops with a stub for the learner, the real rule, belief and prices. Six lives of the
rule to step 40,000, three with normal physics (47502) and three with a simulator time step seven times as long, so that episodes break (47503): rows, goals, update counts, all 35 prices, decisions, evaluations
and 25 or 26 saved models each are identical. They include 7 returns to a saved state and 179 broken episodes, 167 of them told to the belief. A v11 arm beside them, and four old arms through v2 (47504), differ
from the old trainer only in the two known things above.

**A failing arm** ends alone: traceback in its folder's `failed.txt`, the others go on, the job ends with an error. This was seen for real when the belief was changed under a check: three arms died, the
fourth lived to its end (47425). What the arms share isn't covered: the learner, the episodes in C, running out of memory in an update.

**Life pay.** Every arm writes `episodes.jsonl` (pay, whether it broke, net changes) and `life/capped_pay`, which is `L` of `benchmarks/one_rule/DESIGN.md`. `life_pay.py` gives `L` of each arm and the
permutation test between rules. For `S`, the models at 200,000 steps are saved as `best_200000` (one rule) and `pay_200000` (the others). `benchmarks/one_rule/score.py` leaves broken and capped episodes out of its
mean, where `S` counts them as 0.

## v3: held acts and held practice

`cleanrl/td7/fast/td7_practice_stack_v3.py`, for the recording of `benchmarks/whole_life_v1/RECORDING.md`, where the choices made and the files written are listed. Same graph as before: what is new lies in
the wants drawn for a chunk (`set_goals`, a goal for every update) and in the acts (`habits` in `hc_lives.c`). v2 lost one_rule_v3 here and is itself unchanged. 60,000 steps of the ten arms took 87 s, those of v2 with
v11 in the held arms' places 92 s.

**Controls against v2.** Same ten places. v2 doesn't repeat itself bit for bit from process to process: 7 runs of it gave four outcomes, apart from the first burst on, and each outcome holds for all the arms
looked at. Fixing Python's hash seed doesn't pick one (47560, 47561). 7 runs of v3 gave three outcomes, all among v2's. In six pairs of a v2 and a v3 run with the same outcome all weights of the three control arms
are identical at every thousandth step up to 32,000, some 10,000 updates (47546, 47547, 47555 to 47558, 47560 to 47567). *Not found:* what picks the outcome. I take it for rounding that differs with the kernels chosen at
start, but the probe that would show it was not run. So equal streams aren't equal runs in two jobs, and arms of two jobs shouldn't be paired.

**The rest.** The recorded acts of 34,000 trained steps of every arm come out again to 2e-5 from the logged `w`, the saved weights and the seed; without `w` they are off by .4 (acts) and 2 (practice) (47552). The rms of `f`
in three arms is .095, .101 and .103, meant .1. Lengths, variations and table follow the law (`tests/test_td7_holds.py`, four standard errors). Old arms through v3 live the same lives, up to 26 broken episodes in an arm
(47548). 23 tests pass (47553). *Not checked:* a held arm with broken episodes.

## Files

- `cleanrl/shared/td7_stack.py` learner, `cleanrl/shared/hc_lives.{c,py}` episodes, `cleanrl/td7/fast/td7_practice_stack_v1.py` trainer
- `cleanrl/td7/fast/td7_practice_stack_v2.py`, `one_rule_ten.json`, `life_pay.py`; `measure_price.py`, `price_batches.py` the cost of prices
- `measure_old.py`, `measure_stack.py`, `two_stacks.sh`, `gemms.py` speed; `agree.py`, `same_life/`, `compare.py`, `streams/` equality
- `tests/test_td7_stack.py`, `tests/test_hc_lives.py`: 16 of them, with `tests/test_td7_holds.py` 23, all passing (job 47553)

## Measurements thrown away

Jobs 47134 and 47135 ran at the same time by mistake and slowed each other down; 47208 and 47209 replace them.
