# Credit kernels of the streaming actor-critic, HalfCheetah-v4, seed 1

Question: how long after an action does the TD error still carry credit for it, does that differ by neuron, and would longer
or learned traces help the streaming Intentional learner (v3 rule)?

`credit_kernel.py` measures c_p(k) = E[delta_{t+k} psi_{p,t}] on frozen checkpoints (2M transitions, 32 envs, lags 0-511, pairs
within one episode). The lambda=1 discounted gradient is G = sum_k gamma^k c(k). Every share is cross-fitted between two disjoint
halves of the envs. The split-half correlation of per-lag shares is 0.93-1.0. `tangent_shares.py` re-scores the kernels on the tangent
space of the unit-norm rows; no number moves by more than 0.01.

## Share of G by lag

| Checkpoint | Lag 0 | Lags 1-4 | Lags 5+ | lambda .8 captures | lambda .95 captures |
|---|---|---|---|---|---|
| v1, 2.84M, k=1 | 0.34 | 0.73 | -0.07 | 0.76 | 0.92 |
| v3, 3.40M, k=4 | -1.15 | 2.11 | 0.04 | 0.10 (cos -0.03) | 0.69 (cos 0.93) |
| v2, 13.98M, k=1 | 1.22 | -0.36 | 0.14 | 1.04 | 0.99 |

- Early, most credit arrives 1-4 steps after the action: the critic hasn't learned how an action's effect propagates through the
  plant. Late, the critic delivers essentially all of it at lag 0, and the trace shape stops mattering.
- At k=4 (3.4M) lag 0 points against G. At the readout, the Beta-mean directions carry the reversal (lag 0 -0.43, lags 1-5 +1.70).
  The concentration directions are lag-0 dominated (+1.23).
- Neurons don't differ much. Among the top quarter of units by gradient power, the lag where each reaches half its own gradient
  spans p10-p90 of 0-2 (2.8M), 3-4 (3.4M) and 0-0 (14M). The temporal structure comes from the broadcast delta, so it is shared.
  A memoryless feedforward actor has no unit-specific timescale for a per-neuron window to exploit.
- Upper bound on any kernel shape: with roughly equal noise per lag, the matched filter's SNR on the 2.8M kernel is about 0.54,
  against 0.46 for lambda .8 and 0.48 for a 5-step box. That is at most about 17% early and about 0 late.

## Training (8M, one seed)

| Variant | 1M | 2M | 3M | 4M | 5M |
|---|---|---|---|---|---|
| v4 lambda_a .8 / lambda_c .8 (= v3, bitwise) | 4578 | 5919 | 6872 | 7570 | 7970 |
| v4 .9 / .8 | 3489 | 5017 | 5778 | 6239 | 6677 |
| v4 .95 / .8 | 4539 | 5439 | 5783 | 6230 | 6524 |
| v4 .95 / .95 | 4368 | 5059 | 5466 | 5420 | 6125 |

The lambda .8 run finished at 8320 / 8606 / 8834 at 6M / 7M / 8M, trailing-20; job 27798. It is v3's first 8M point; the 16-env
control is about 8915. The three longer-lambda runs were cancelled at 5M, 1300-1850 behind. More signal at higher noise loses, as the SNR bound predicts.

v5 (`ppo_continuous_action_sepclip_stream_credit_kernel_v5.py`) learns a per-unit matched filter over four score-history bases
against a critic-free Monte Carlo gradient target. It was cancelled at 430k, at 916 against 2307 at 400k. The target's cross-fitted
power was negative (-4.8e-4): one stream can't resolve the lambda=1 gradient in a 262k-step window, so every unit's filter was
fitted to noise. The fixed delay kernel (`--kernel-mode fixed --kernel-weights 0 0 1 0`), which removes lag 0 as the frozen k=4 kernel suggests,
collapsed: 10 / 43 / 77 at 250k / 500k / 1M, against 851 / 2842 / 4578. Autocull ended it (27847). The frozen k=4 kernel doesn't
describe the live learner. v5's pooled estimate put nearly all weight on lag 0 (w0 = 0.97), but its target was noise, so that
isn't evidence either way. The live critic moves half of each TD error per step; that adaptation is the likeliest reason. Frozen-pair kernels are a property of that pair, not of learning.

## Conclusion

On this testbed, the trace shape isn't the bottleneck. Credit beyond lag 0 exists only while the critic lags the plant, it is shared
across neurons, and the most any kernel could buy is about 17% per-step SNR early. The live learner needs lag 0. What sets the kernel
is how fast the critic learns the action's consequences, so the lever is critic learning speed, not the trace.
