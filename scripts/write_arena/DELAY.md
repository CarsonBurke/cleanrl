# Can a recurrent writer learn when information will matter?

## Task

Each of 64 independent fair signs costs 0.30 to see. Skipping gives a zero input. The prediction for sign t is scored D steps later by 1 − (prediction − sign)². D zero inputs drain the final predictions. Scoring is external and differentiable. Within a lifetime the writer only sees the bought signs or zeros. Across lifetimes supervised prediction error is available. Each delay has a separate fit.

A skipped sign is independent of all available evidence. Its best expected gross score is zero. A bought sign can earn at most one. A shift register with D+1 coordinates attains 0.70 net by buying everything. The learned model has 40 coordinates at every delay and gets no programmed shift, key, time or delay input. It learns three dense arrays from scratch, with A initialized to a scaled random orthogonal matrix.

    w' = w + [w (A − I) + x b]
    prediction = w' c

The term in brackets is the weight write. Equivalently this is a linear RNN. At evaluation the learned scalar purchase value determines whether to buy all or skip all. The current task is symmetric across offers. Training draws purchases independently with probability .90 or .25 depending on whether the estimated gain exceeds .30. Except in the myopic arm, a running average tracks the sample covariance of purchase count with total gross score divided by 64 p (1−p). This estimates the mean increase in gross score caused by a purchase, including interference with other predictions. It requires settled outcomes.

## Results

Mean net per sign after 1,200 batches of 256 lifetimes. Evaluation uses 4,096 held-out sequences and an explicit step-by-step rollout. Training seed 1. Entries are final checkpoints. No claim about training-seed variance or speed.

| Credit rule | D=24 | D=36 | D=39 |
|---|---:|---:|---:|
| Myopic purchase and local writer | .0000 | .0000 | — |
| Settled purchase and local writer | .4411 | .0000 | — |
| Settled purchase and four-lag truncation | .0000 | .0000 | — |
| One backup per update | .6980 | .0000 | .0000 |
| Two backups | .6977 | .6840 | .6221 |
| Four backups | .6982 | .6959 | .6930 |
| Eight backups | .6984 | .6976 | .6970 |
| Exact parallel gradient | .6988 | .6979 | .6981 |
| Full BPTT | .6988 | .6979 | .6981 |
| Optimal | .7000 | .7000 | .7000 |

A zero means the agent skipped. At D=24 the myopic writer could earn .3908 if forced to buy. At D=36 one backup had a forced score near −71,983. The recurrent dynamics amplified unrelated writes enormously. At update 100 its gradient cosine with full BPTT at the same parameters was .383. The later cosine rose above .99 after instability had set in. Final gradient agreement alone misses that failure.

## Mechanism

The external loss supplies one derivative g[k] per lag by correlating prediction errors with earlier purchased inputs. The forward response F[i] = b A^i is computed exactly. The approximation maintains the sensitivity J[j] of a future prediction to the current write.

    J[0] = c
    J[j+1] ← A J_old[j]
    dL/dA = sum over i,j of g[i+j+1] outer(F[i], J[j])

All lag columns update simultaneously. With eight backups the signal can propagate eight more positions per optimizer update, and already propagated information persists. Four-lag truncation instead discards every term with j ≥ 4. Local credit retains j=0. All have the same forward memory and full readout gradient. Changing A and c between backups makes the retained sensitivities stale. More backups reduce this discrepancy. The experiment varies backup depth, without separately identifying staleness and startup effects.

For a fixed linear writer both F and J can be computed exactly by doubling the number of columns with each matrix power. The contraction then gives the full gradient without an autograd tape of recurrent states. The implementation still uses a sequence-length lag bank and quadratic time-index matrices. BPTT runs at audit checkpoints to measure gradient agreement. The single backup is a recursion for read derivatives. The system has no learned scalar value critic, and the derivation relies on linear time-invariant dynamics. General nonlinear self-modification remains open.

## Reproduction

Run from the repository root. Use the same queue command with delay_v2 for local, short, myopic, one backup and BPTT at 24 and 36. The 39-step one-backup and BPTT controls call delay_v2.train with delay 39 and method bootstrap or bptt. See tests/test_write_delay.py for float64 gradient and randomized credit checks.

```bash
mlq submit --name toy_write_delay_v3 --max-parallel-runs 1 --time-limit 5m --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 -- .venv/bin/python -u -m scripts.write_arena.delay_v3
```

All jobs used limit one. Job 956 used direct purchase counterfactuals in v1 and is excluded. Job 957 stopped at an elementwise float32 audit. Job 958 used relative tensor norms and supplied the v2 results. Jobs 959 and 964 ran the tests. Job 960 accidentally repeated one backup, so its sweep is excluded. Job 961 stopped on a .000166 relative discrepancy between two computations of the exact gradient during an approximate run. Job 962 checked forward agreement for all arms and enforced the exact gradient threshold on the exact arm. It supplied the depth sweep. Job 963 supplied the 39-step controls.
