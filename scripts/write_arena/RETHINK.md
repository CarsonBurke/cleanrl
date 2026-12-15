# Separating memory stability, temporal credit and verification

Five independent proposals challenged the earlier [conditional gradient audit](CREDIT.md). The experiments below use the [24-step sign task](SELF.md). A sign costs 0.30 and prediction earns one minus squared error. The expected optimum is 0.70 per sign. All runs used CUDA, seed 1 and an mlq parallel limit of one. Replicated batches measure sampling variability within that seed. They are not independent training runs.

## What to measure

A derivative at W8 holding a prefix fixed is different from the gradient used to train W0. At W0 we ran 32 independent first updates of batch size 128. For each update we evaluated the forward Adam step, no step and the reversed step on the same 512 fresh lifetimes. We used float64 accumulation to calculate the clipping multiplier. The forced-purchase comparison removes the incentive to skip to save money.

| Initialization | Median largest lane share of squared gradient mass | Mean reward change, sampled buys | Mean change, all bought | Forward wins, all bought |
|---|---:|---:|---:|---:|
| Original | 99.944% | −.00397 | −.00354 | 14/32 |
| Neutral mixing | 15.963% | +.01939 | +.03418 | 32/32 |
| Neutral rate output | 99.995% | −.00442 | −.00450 | 13/32 |

A neutral mixer starts the bias mixing coefficient, its output weights and its observation offset at zero. It leaves all write permissions in place. The rate control instead zeros the output weights and observation offset for rate changes, retaining the high initial bias rate. Reversing the neutral-mixer step decreased forced-purchase reward by .05329 on average, with zero wins.

## The recurrent path

Every row uses its ordinary coefficients plus a learned multiple of the current bias h. When applied to the bias row itself the feature is (1 + m) h. The update to m is cumulative and depends on those features. Even a bounded output activation leaves the product of successive derivatives vulnerable to large gains.

[Rotation](rotation_v1.py) changes only this self-interaction in the forward rule. Split h into equal halves u and v. Replace the feature for the bias row with

    cos(m) h + sin(m) concat(−v, u)

The two terms use perpendicular vectors of the same length. The incoming norm is preserved for every m. The derivative with respect to m is still active. This controls one path through the Jacobian. It does not bound the full temporal Jacobian. The outer clipping norm also uses float64 accumulation.

All coordinates of the 55 × 50 matrix remain writable. Only the writer modifies the model during a lifetime. Training still uses Adam on W0 between batches and resets each training lifetime. No momentum state is carried by the writer.

## Four-write training

[Local replay](verify_v1.py) records the actual uninterrupted forward trajectory. It differentiates each four-write segment exactly, approximating the derivative of each segment's starting matrix with respect to W0 as the identity. This approximation is biased. The purchase score still receives realized future rewards, including purchase costs. Limiting backpropagation length does not limit the length of that reward sum.

At time t an auxiliary linear map of the post-write bias predicts observed inputs at t−1 through t−K. Skipped inputs have value zero. Only the training objective sees those earlier inputs. Evaluation discards the map. A shuffled control uses a different lane's targets. Each arm sees the same random signs and purchase uniforms, so its learned policy determines what it gets to observe.

Each entry trains for 1,200 updates of 128 lifetimes. The primary score is the final greedy reward on 1,024 held-out lifetimes. The probe arm scored .100, .297, .447 and .573 at updates 100, 400, 800 and 1,200. The 24-age probe knows the relevant age range, so this arm tests local optimization of a long memory objective. It does not establish discovery of the relevant horizon.

| Model | Final net per sign | Greedy buy fraction |
|---|---:|---:|
| Original self_v3, full BPTT | .6476 | 1 |
| Neutral mixing, full BPTT | .0000 | 0 |
| Rotation, full BPTT | .6825 | 1 |
| Rotation, four writes | −.00002 | 0 |
| Four writes with shuffled targets | −.00004 | 0 |
| Four writes with verification at ages 1–8 | −.00023 | 0 |
| Four writes with verification at ages 1–24 | .5728 | 1 |

The rotating writer improved forced-purchase performance after its first update in 32/32 trials. Its median largest-lane share was 8.44%. By contrast the neutral initialization alone eventually produced a gradient norm above 10²⁷ and stopped purchasing.

## What the bootstrap learned

[Rotation credit](rotation_credit.py) repeats the conditional audit at W8. A separate backward regression fits gradients from 4,096 trajectories. Scores use 16 held-out histories with 512 continuations per history. This measures conditional expected gradients on frozen checkpoints. The auxiliary verification probes in the table above are a different algorithm.

| Rotation checkpoint | Eight-step cosine | With bootstrap | Bootstrap relative error | Variance / full | History-only cosine |
|---|---:|---:|---:|---:|---:|
| Initial | .256 | .943 | .340 | .0335 | .801 |
| Trained | .208 | .996 | .092 | .0662 | .877 |

The largest single trajectory held 0.57% of squared gradient mass at initialization. The trained full gradient's mean across histories accounted for 98.43% of the squared norm of the per-history means. Shuffling the predicted tail between histories still achieved .987 cosine. Subtracting the shared component from both sides gave .877 alignment and .515 relative error. Overall alignment therefore overstates how precisely the bootstrap distinguishes particular histories.

## Without resets

[Stream evaluation](stream_check.py) feeds 512 independent lanes for 1,024 offers followed by another 24 offers to score the previous predictions. Charges are paired with the corresponding sign. There is no outer learning, no reset and no drain sequence between 64-offer windows. The distribution differs from training because offers continue during the final predictions.

The rotational model scored .681 on the first window and −.298 on the last. The local 24-age probe model went from .550 to −.362. In the original short task, freezing rotational dynamics rows dropped the score from .6824 to .3240. Replacing them with same-time rows from unrelated histories scored .6825. Replacing everything except the bias row scored .6821. All 2,750 coordinates actually changed. Much of this model's slow writing appears to follow a common schedule.

[Rate interventions](drift.py) change only the starting logit of every non-bias row by subtracting log(factor). This divides its initial update odds by the factor. All rows remain writable. This is a diagnostic chosen after seeing the failure, with the factor informed by the test length.

| Intervention | First 64 | Mean over 1,024 | Last 64 |
|---|---:|---:|---:|
| Intact | .681 | −.134 | −.298 |
| 4× lower initial odds | .656 | .360 | −.168 |
| 16× lower initial odds | .634 | .668 | .683 |
| Only bias row writable | .624 | .618 | .619 |
| Freeze bias controls only | .273 | −.331 | −.356 |
| Only ordinary bias coefficients writable | .462 | .455 | .457 |

## Reproduction

All jobs had a parallel limit of one. 1013 stopped when infinite float32 clipping norms failed JSON serialization. 1024 repeated it with float64 norm accumulation. 1016 ran the first-step control. 1019 trained rotation. 1020, 1021, 1022 and 1029 trained the plain, verified, shuffled and recent-only local arms. 1023 passed eight tests. 1026 was cancelled before starting and replaced by 1028 to include the probe checkpoint. 1027 and 1032 ran conditional and centered gradient audits. 1033 ran the rate interventions. 1034 extended the stream.

```bash
mlq submit --name toy_rotation_v1 --max-parallel-runs 1 --time-limit 6m --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 -- .venv/bin/python -u -m scripts.write_arena.rotation_v1
mlq submit --name toy_verify_probe --max-parallel-runs 1 --time-limit 6m --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 -- .venv/bin/python -u -m scripts.write_arena.verify_v1 probe
```

The other local arm arguments are plain, shuffle and recent. Pass the resulting rotation start.pt file to rotation_credit, rotation_centered and drift. The stream_check module takes the original and rotation start.pt paths followed by optional local variants. The first_step module takes no arguments.

## Extrapolation check

Job 1034 reused drift.evaluate with 512 lanes of 4,120 signs, scoring the first 4,096. The 16× intervention scored .668, .632, .216 and −.205 in successive 1,024-offer quarters. The 64× intervention scored .640, .666, .677 and .681. The bias-only control stayed between .617 and .619. Slowing updates can move failure beyond the chosen test window. It does not establish indefinite learning. A decisive future test would randomize the training horizon and hold the same initial rates fixed across unknown deployment lengths.
