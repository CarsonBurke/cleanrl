# SB-OPO with a centered Epinet

[Trainer](../cleanrl/sbopo/ppo_continuous_action_sbopo_epinet_v1.py) · [Tests](../tests/test_sbopo_epinet_v1.py) · [Starting point](sbopo-gptd-throughput.md)

## Question

Can a nonlinear Epinet improve the speed or score of SB-OPO over a twin TD(0) critic? An earlier conditional PPO experiment mixed differences in the continuation policy with differences in the value hypothesis. Here every index evaluates the **same** continuation policy, the actor at index zero. No GAE, multistep returns, PPO ratio, or auxiliary return estimator enters training.

## Construction

SB-OPO learns SALE features by predicting the next state embedding. Its twin critic regresses each head on the raw reward plus the discounted minimum of two target values. Only a true termination zeros the discount. Every rollout refreshes the normalized replay window and recomputes every successor action under the current zero-index policy. A target critic travels with the encoder snapshot used to fit it. Both encoder snapshots start at the live encoder's initialization.

The two Epinet networks, learned and frozen, each implement the following function for a 16-dimensional standard Gaussian index z.

    h = W x + b
    e(x,z) = zᵀ V [ReLU(h + U z) + ReLU(h − U z)] / 2

This is the odd part of an indexed MLP. The sum E of the two outputs satisfies E(x,0) = 0 and E(x,−z) = −E(x,z). The conditional mean and its action derivative cancel exactly over antithetic draws at the same input. The nonlinearities still allow index-dependent changes in ranking. The prior sees asinh(raw state) and the bounded action. The learned head additionally sees the state-action embedding. Neither network updates the twin critic or the feature extractor. The actor differentiates through both action paths.

Each replay row i keeps one Gaussian vector uᵢ until eviction. For a fixed z the sign of uᵢ·z is stable across visits. With d the terminal-masked discount, fit E against

    δᵢ = rᵢ + d min Q_target(s′, π₀(s′)) − mean Q_target(s,a)
    labelᵢ(z) = d E_target(s′, π₀(s′), z) + sign(uᵢ·z) δᵢ

This wild bootstrap is a modeling choice. The sign multiplies the residual because an unweighted scalar residual has zero expected gradient for an odd function under symmetric indices. The bootstrapped term keeps the same index. The head sees one index per sampled row. The target weights are frozen for the 128 Epinet updates and refreshed before actor optimization. The learned embedding changes between rollouts. The procedure does not establish posterior calibration. In particular, TD residuals mix approximation error, policy drift and transition noise.

The actor optimizes equal-weight branches on the same states. One branch ascends the mean of the twins at index zero. The other ascends that mean plus E at its sampled action. Training draws fresh indices. Behavior draws once per episode and holds the index across rollout boundaries, reserving lane zero for exploitation. The network can change between rollouts within an episode. The empirical own-index gain compares sampled and exploit actions under the sampled score. It measures alignment with the learned objective. Environment returns determine whether that alignment helps.

## Controls and execution

Each job requests seed 1, HalfCheetah-v4, 8M steps, 16 environments, two physics threads and mlq limit 6. The initial policy ignores its index. The trainer uses stochastic uniform phase warmup, raw rewards and pooled observation normalization as required for a shared off-policy replay representation. Historical GPTD scores are context only because the warmup, initial encoder staging and actor-side target snapshot differ. All v1 controls train the Epinet with the same update counts and consume the same random draw shapes. Setting the bonus to zero removes its actor gradient. Setting the prior scale to zero retains the trained residual network.

| Job | Behavior | Actor objective on second branch | Prior | Name |
| --- | --- | --- | --- | --- |
| 841 | Episode index | Twin mean + E | Unit multiplier | sampled |
| 842 | Index zero | Twin mean + E | Unit multiplier | exploit |
| 843 | Index zero | Twin mean | Unit multiplier | base |
| 845 | Episode index | Twin mean + E | Zero | wild |

The 841–842 comparison isolates deploying indexed behavior. The 842–843 comparison isolates the training signal. The 841–845 comparison isolates the prior. Policy changes alter later data, so differences include feedback through the replay distribution.

Each rollout contains 16,384 transitions. The replay window spans eight rollouts. GPU graphs capture 1,024 critic and encoder updates, 128 Epinet updates and 256 actor updates. Blocks of 16 critic steps share batched frozen computations. Live encoder targets and Adam steps stay sequential. Jobs 844 and 846 ran the tests with limit 6. The final suite checks blocked versus direct targets, encoder staging, action gradients, oddness, prior immutability, bootstrap signs, termination handling, target refreshes and replay RNG.

```bash
submit_sbopo_epinet() {
    local name="sbopo_epinet_v1_$1"
    shift
    mlq submit --name "$name" --max-parallel-runs 6 --cwd "$PWD" --time-limit 180m \
      --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env CLEANRL_ENV_SPIN=5000 -- \
      .venv/bin/python -u -m cleanrl.sbopo.ppo_continuous_action_sbopo_epinet_v1 \
      --exp-name "$name" --env-id HalfCheetah-v4 --seed 1 --num-envs 16 \
      --env-threads 2 --total-timesteps 8000000 "$@"
}
submit_sbopo_epinet sampled
submit_sbopo_epinet exploit --no-thompson-behavior
submit_sbopo_epinet base --no-thompson-behavior --no-bonus
submit_sbopo_epinet wild --prior-scale 0
.venv/bin/python scripts/score_runs.py sbopo_epinet_v1 --at 250k,500k,750k,1M
```

## Decision

Keep **sampled** (841) as the default SB-OPO Epinet experiment for sample efficiency. All four jobs were cancelled. Scores below use complete ±50k windows of training episode returns. A dash means the run stopped before the window closed.

| Variant | 300k | 500k | 750k | 850k | 1M |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sampled | 3,491 | 7,756 | 9,179 | 9,086 | 9,747 |
| Exploit | 1,254 | 4,006 | 5,758 | 6,248 | — |
| Base | 585 | 4,489 | 8,024 | 7,753 | 8,430 |
| Wild | 2,579 | 6,860 | 6,508 | 6,402 | — |

Through 1M steps the sampled run averaged 6,003 across all episodes versus 4,261 for the base. Its zero-index lane scored 9,693 in the 1M window. A trailing 20-episode mean of 8,500 was first observed at a rollout boundary at 573,056 steps for sampled and 753,280 for base. Elapsed time after step 32,384 was approximately 318 and 350 seconds respectively under varying concurrent load. Epinet fitting used 0.803 of 9.355 seconds per update phase on average for sampled through 1M, excluding the first rollout. Both arms include that cost.

The data favor deploying the indexed policy with a frozen prior. Average absolute action separation from the zero-index policy fell from 0.051 at 300k to 0.007 at 1M. Own-index gain fell from +0.018 to −0.004. This suggests the largest behavioral effect came early. We have no matched unstructured-noise comparison, direct calibration test for this critic, or evidence of an 8M advantage. The trial used one seed and saved logs only.
