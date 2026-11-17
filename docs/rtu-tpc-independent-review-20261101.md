# TPC and RTU: independent review and proposed experiments

Status: reviewed proposals, not submitted jobs. The lead owns implementation and the
[ordered research queue](research-queue-20261101.md). User order is TPC implementation
and tests, RTU implementation/information/update investigation, then streaming RTU.
All ablations belong in the main repository and shared `runs/`, using seed 1 and
MLQ with a 15-minute limit. Run complete useful experiments; a timing profile alone
is not learning evidence.

## 1. Temporal Predictive Coding

The full v2 paper and appendices were independently read. tPC-RTRL combines exact
RTRL temporal credit with iterative predictive-coding spatial credit. Its exact
backpropagation equivalence assumes predictive state propagation, converged inference,
and fixed feedforward predictions and derivatives. Practical finite-iteration runs
relax these assumptions. The paper's 52-fold reduction concerns recurrent-credit
storage in one H=128, I=4, T=200 example; it establishes no GPU speedup.

Proposed same-architecture comparisons, initially on HalfCheetah:

| Arm | Architecture and learning rule | Purpose |
|---|---|---|
| A | Existing SepClip control | Current score and wall-time reference |
| B | New RG-LRU; spatial backpropagation and exact RTRL | Architecture-matched reference |
| C | Same RG-LRU; tPC-RTRL, 2 inference iterations, beta .9, alpha 1 | Primary paper application |
| D | Same RG-LRU; tPC without historical trace, same inference | Isolate temporal credit |
| E | Same RG-LRU; spatial backpropagation, one-step temporal credit | Isolate spatial/temporal differences |
| F/G | C with 1 / 3 inference iterations | Learning versus wall-time frontier |

Start with A/B/C; use D/E and F/G to resolve the measured mechanism. Validate the
justified candidate and matched references on Hopper and Walker2d. Keep initialization,
objective, optimizer, data order and model size matched between B–G. Applying the
paper to PPO requires deriving its policy objective; action-target regression is not
an equivalent substitute.

Before training, verify recurrent derivatives including projected inputs and initial
states; equilibrium fixed-prediction PC versus spatial backpropagation, per layer;
finite-iteration gradient direction, norm and actual optimizer displacement; resets,
chunk carry, and state/trace refresh after parameter updates. Reference differentiation
must respect applicable user restrictions. During inference, distinguish recomputed
latent predictions from feedforward-anchored parameter updates and detach local
teaching signals. Differentiating through inference iterations is another algorithm.
With an intermediate readout latent, one simultaneous inference iteration can deliver
zero recurrent credit at initialization; the paper's one-iteration copy task uses a
direct linear readout. Log recurrent blocks separately; an all-parameter cosine can
hide their failure.

Measure return versus environment steps and end-to-end time to matched return,
including inference, traces, optimizer, rollout, compilation amortization and whole
process memory. Do not store all time-indexed traces and claim sequence-independent
storage.

## 2. Why the present RTU does not help

Job 15828 and source defaults confirm 16 environments × 1024 steps, one 16,384-sample
minibatch, 10 epochs, 8M steps, seed 1 and learning rate .0024. The behavior policy
stays fixed throughout each rollout. That does not test small, fresh updates.

Concrete implementation limitations requiring investigation:

- Existing exact-RTRL tests detach projected/encoded inputs and check recurrence
  parameters. They do not establish the gradient of the whole trainable network.
- The v3 trainable projection receives current-step credit rather than the historical
  derivative (`ppo_continuous_action_sepclip_rtu_rtrl_v3.py`, lines 381–392 at review).
- Refreshed forward states are rescanned after parameter changes while the rollout's
  q/nu/omega traces remain anchored to older parameters (lines 394–407). Existing
  refresh tests check forward values, not complete derivative refresh.

These are approximations to test, not demonstrated causes of the score deficit.
The model's information and the objective's incentive to retain it also need review.

Proposed attribution matrix, each row for both `off` and `rtrl`, fixed 16 environments
and 10 epochs:

| Regime | Rollout steps | Minibatches | Minibatch size | Comparison |
|---|---:|---:|---:|---|
| A | 1024 | 1 | 16384 | Existing reference |
| B | 1024 | 4 | 4096 | Smaller optimizer batches, same behavior freshness |
| C | 256 | 1 | 4096 | Matches B's update count/reuse, fresher behavior |

A→B changes optimizer-step count and batch statistics together. B→C keeps their counts
matched while changing policy freshness and the GAE segment length; that remaining
confound must be reported. Existing RTU rejects multiple minibatches and its phantom
path assumes a complete rollout: B requires a versioned implementation with correct
state/trace indexing before submission. Cached trace slicing at loss time can preserve
the full-rollout scan without backpropagating through time.

A four-arm A/C screening is cheaper but only tests the freshness/update-frequency
package. It does not isolate noise. Prefer 256 over 128 initially: the original RTU
run took about 674 seconds, and more frequent updates may exceed the wall-time limit.
Measure compile/update cost before committing to an experiment that cannot finish.
Smaller batches need not reduce gradient variance, and streamability alone establishes
no denoising property.

## 3. Streaming RTU

Keep this item after the first two priorities. Derive the streaming optimizer and
state/trace refresh contract from the audit; specify update frequency, optimizer,
credit trace and reset behavior before submitting it. Small-minibatch PPO is not by
itself the paper's streaming algorithm. No streaming GPU job is claimed here.
