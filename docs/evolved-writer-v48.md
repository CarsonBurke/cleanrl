# V48 birth rule with a seeded optimizer

Evolve the V45 birth actor with a streaming parameter-space optimizer already present at birth. This trial supplies the optimizer mechanism. It tests whether outer selection maintains and uses that option. Only the final short episode of each of two independent lifetimes contributes to the mirrored evolution strategy and its single Adam update per generation.

## Mechanism

The 160 inherited policy and writer coefficients set the birth sphere and initialize the live center. An additional four inherited genes control the update. Their initial offsets give a reward gain of 0.002, eligibility decay of 0.90, exponential baseline rate of 0.05 and V45 local residual gain of zero. The reward gain can cross zero. The local writer can evolve away from zero. The control disables only the reward gain. Both arms use the same random founder and mutation layout.

Each action uses a new joint Power Spherical weight sample centered on the current policy. Given a unit center m, unit tangent v, concentration k, and sampled cosine c, the log-density gradient tangent to the sphere is k sqrt((1−c)/(1+c)) v. The squared RMS of this gradient is k² times 79.5/(k+78.5) in 160 dimensions. Divide by that RMS to put rates on an angular scale. This is a direction estimator for changes in the distribution center with fixed concentration. It does not differentiate the environment or the future writer.

A decaying sum stores the normalized scores. On arrival of the next reward, update the center along that trace scaled by the reward minus its preceding baseline, the birth radius and the inherited reward gain. Project onto the birth sphere. Each decision also computes the shared V45 local residual using the sampled actor and original birth rule. Apply this residual to the center and project again. The center persists independently of the exploratory sample. This distinction and the explicit trace and baseline are changes from V45. The episode boundary clears eligibility and the previous command after processing terminal feedback. The baseline and center survive until the end of life.

## Results

All jobs used seed 1 and parallel limit one. Job 1305 passed two tests for credit timing, paired streams, episode resets, norm preservation and directional learning. Jobs 1306 and 1307 trained v48_seeded and v48_off from scratch. Training lengths and native starts matched exactly. The native averages span generations 305–400 at five-generation intervals, 16 matched starts, 1,000 steps per episode.

| Arm | Episode 1 | Episode 2 | Episode 3 | Episode 4 | Episode 5 | Short fifth reward per step |
|---|---:|---:|---:|---:|---:|---:|
| Seeded | 2484 | 2281 | 826 | 573 | 381 | 2.26 |
| Optimizer off | 3636 | 3559 | 3342 | 3042 | 2707 | 3.02 |

Job 1310 tested the initial optimizer without training. For 1,024 decisions a hidden sign determined reward as plus or minus the first motor command. Both signs used identical random streams and observations. After clearing previous command and trace, score the retained actor center on identical observations and no reward input. Across 512 paired streams signed reward was +0.002931 ± 0.000007 SE with the optimizer, 0 with gain disabled and −0.002929 ± 0.000007 with gain reversed. This establishes small directional learning on a stationary one-motor objective.

The same job replayed five checkpoints with unmodified, disabled and sign-reversed eligibility gain. Unmodified native results reproduced the saved scores. At generation 100 fifth returns were 1559, 1439 and 1248. At generation 400 they were 864, 933 and 914. The gain fell to 0.000107 by generation 200, became slightly negative by 300 and ended at 0.0000715, 3.6% of its initial value. Providing this optimizer did not produce stable long-horizon improvement in this run. Between-arm comparisons reflect a single evolutionary seed. The optimizer's short effective eligibility horizon, unknown reward scale and substantial stochastic gradient variance limit generalization from this design.

The trainer is `cleanrl.weight_belief.evolved_writer_hc_v48`. The control flag is `--no-optimizer-on`. The paired replay and bandit probe live in `scripts.weight_belief.optimizer_seed_probe`.
