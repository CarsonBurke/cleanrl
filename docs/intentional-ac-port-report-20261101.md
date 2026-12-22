# Intentional AC on SepClip: port report, 2026-11-01

Sources: Sharifnassab et al., ICML 2026, arXiv 2604.19033v1 (`reading-list/markdown/2026-sharifnassab-intentional-updates-streaming-rl/paper.md`, read in full); official code `Intentional_RL` at e86e26fd. Port: `cleanrl/stream_intentional/ppo_continuous_action_sepclip_stream_intentional_v1.py`. It has no learning run yet.

Labels: **[paper]** a claim the paper makes. **[code]** what the official code does. **[derived]** my algebra. **[hypothesis]** untested. Numbers read from a figure are approximate.

## 1. The method

**Principle [paper, Eq. 3-5].** Pick an intended change in a scalar y, in y's units, and solve for the step. To first order, y changes by alpha * grad(y)^T d, so alpha = Delta / (grad(y)^T d). With d proportional to grad(y) this is NLMS. When the denominator is small, the paper suggests a floor or a Cauchy-Schwarz form.

**Critic [paper, Alg. 1; code, `optimizer.py:77-136`].** The target is V(s_t) moving by eta * delta (Eq. 6).

With a trace, one update moves past predictions too, so the target becomes aggregate. The discounted RMS change over recent states should be about eta |delta| (Eq. 9). Cauchy-Schwarz in the rho inner product gives the conservative step (Eq. 10-12):

```
nu    = bias-corrected EMA(g^2), beta .999       rho = 1 / (sqrt(nu) + 1e-8)
sigma = <g, rho g>                               sigma_bar = bias-corrected EMA(sigma), beta gamma lambda
z     = gamma lambda z + g
alpha = eta / sqrt(sigma_bar <z, rho z>)         floor 1e-8 in code only
w    += alpha delta_clipped rho z
```

Clipping (Eq. 17): delta is limited to 20 sqrt(EMA(delta^2)), beta .9998, with the EMA already holding the current delta.

**Actor [paper, Alg. 3; code, `optimizer.py:70-75`].** The target is the sampled log pi(a_t|s_t) moving by eta * A / A_bar (Eq. 14), with A the clipped delta and A_bar a bias-corrected EMA of |A|, beta .9998. The optimizer is otherwise the same. The gradient includes `xi * entropy * sign`, so entropy enters the trace and sigma (`intentional_ac.py:92-97`).

The paper calls this a proxy, "not an exact KL constraint" (Section 5). The hard guarantee does not exist: normalizing by A_bar sets a typical scale, and rare large advantages move further.

**Episode ends [code].** Only the trace clears, and only after that step's update (`optimizer.py:135-136`). nu, sigma, the EMAs and the counters persist. Truncation bootstraps; termination does not (`intentional_ac.py:80, 86`).

**Constants.** eta_critic .5 and eta_actor .05, from a coarse sweep over {.5, 1/3} and {.05, 1/30} on MuJoCo (D.1). lambda .8, gamma .99. The entropy coefficient is not stated in the paper text; the code default is .01 (`intentional_ac.py:166`).

### Where the paper and code differ, or the paper is ambiguous

| Item | Finding |
|---|---|
| sigma_bar | Eq. 11 is a discounted **sum**. Alg. 1 and `optimizer.py:115-116` use a normalized **EMA**. The sum is larger by 1/(1 - gamma lambda) = 4.81, so the literal step is smaller by sqrt(4.81) = 2.19 at steady state, and equal at t = 1 [derived]. Under the Algorithm, the Cauchy-Schwarz chain gives at most about 2.19 eta |delta|, not eta |delta| [derived]. The two coincide at lambda = 0, where the paper's fidelity table was measured |
| rho in Section 4 | The text has 1/sqrt(nu + eps); Alg. 1 and code have 1/(sqrt(nu) + eps) |
| RMSProp alpha in Section 4 | The inline formula drops eta, an apparent typo |
| Time feature | D.1 says one is appended. `intentional_ac.py` and `normalization_wrappers.py` have none at this commit, so what the paper's runs used cannot be settled from this code |
| Optimizer state | `sigma`, counters and error EMAs are plain attributes (`optimizer.py:38-51`), so `optimizer.state_dict` omits them [code]. The port saves them |
| `F.layer_norm(x, x.size())` | `intentional_ac.py:29, 32, 49, 52` normalizes over all dimensions, so a batched input would be normalized across the batch. It is correct on the unbatched input used there, and moot here because SepClip has no LayerNorm |

## 2. V critic and Q critic

**[paper]** Intentional AC has a V critic and no Q function. Q appears only in Intentional Q(lambda) on MinAtar and Atari, which is discrete, value-based and has no actor.

| | V, Intentional TD (Alg. 1) | Q, Intentional Q (Alg. 2) |
|---|---|---|
| Controlled y | V(s_t) | Q(s_t, a_t) |
| Target | r + gamma V(s') | r + gamma max_a' Q(s', a') |
| Gradient | grad V(s_t) | grad Q(s_t, a_t) |
| Step form | Eq. 12 | Eq. 12 with g replaced (paraphrase of Section 4) |
| Trace | Clears on done | Clears on done **or a non-greedy action** (`intentional_q_minatar.py:89`) [code] |
| Behaviour | Actor samples; delta drives the actor | Epsilon-greedy |
| eta | .5 | .25 |

**Bound.** The algebra is unchanged because it is linear in g. The derivation covers only per-sample prediction change; neither form bounds the moved target [derived from Section 8, which says Intentional TD controls change at the sampled input]. ObGD's sign test depends on `gamma g_{t+1} - g_t`, Intentional's does not. A target that moves with w is exactly what Intentional TD leaves uncontrolled, so `bound/xi_measured` in the port is informational, not a claim about the rule.

**For this port.** V is what the actor rule was evaluated with, so V is used. Q in continuous action would need a max or a reparameterized actor, an action input to the critic, and a "unit of change" the paper calls future work (Section 9). There is no evidence for it.

## 3. Baselines and the SAC gap

**Compared [paper, 7.1, 7.2, D.1; Fig. 1].** Intentional AC and StreamAC (batch 1), PPO, SAC. PPO and SAC are from CleanRL. SAC's batch of 256 is in Appendix E. PPO's 2048 appears only in the legend of the repository's `assets/mujoco_results.png`, not in the paper's text [code repo]. MuJoCo v4: Ant, HalfCheetah, Hopper, Humanoid, HumanoidStandup, Walker2d. 5M steps. Curves are means over 30 runs with 95% CI. The text says "each curve" is 30 runs and does not give a separate PPO or SAC count, so I read that as 30, not separately confirmed. One setting across tasks. DM Control, MinAtar and Atari are separate suites.

| Task, 5M | Intentional AC (Table 1, ± SE) | StreamAC (Table 1, ± SE) | PPO (Fig. 1, approx.) | SAC (Fig. 1, approx.) |
|---|---|---|---|---|
| HalfCheetah | 5064 ± 288 | 4830 ± 128 | 2500 | 14100 |
| Hopper | 2254 ± 71 | 2113 ± 91 | 2150 | 2250 |
| Walker2d | 3515 ± 113 | 3590 ± 110 | 3600 | 4850 |
| Ant | 5513 ± 54 | 4898 ± 84 | 2450 | 4400 |
| Humanoid | 6227 ± 80 | 4920 ± 51 | 600 | 5950 |
| HumanoidStandup | 189k ± 5.1k | 162k ± 1.2k | 120k | 164k |

**Reading it for this project.**

- On HalfCheetah, Intentional AC is about 2.8x below SAC at matched steps. "On par with batch" does not hold on this task. On Walker2d it is also below SAC.
- The endpoint margin over StreamAC on HalfCheetah is small (5064 ± 288 vs 4830 ± 128). The clearer difference in Fig. 1 is the early curve. On Walker2d StreamAC's endpoint is slightly higher.
- The compute-matched comparison (Table 5, HalfCheetah 5064 vs SAC 1383) uses the paper's FLOP model, under which one SAC update costs about 140x. It is cost per update, not wall time, and not sample efficiency.
- Table 3, averaged over Ant, Humanoid and HumanoidStandup only, shows the rule raising policy update variability: the effective update ratio is 2.61 against 1.83 without scaling, while critic falls to 1.84 from 2.99.
- Seed 1 here against 30 seeds there. The two are not comparable as scores.

**Project context [run].** Trailing-20 HalfCheetah: control `rtuaudit_A_off`, 2460 / 4693 / 5758 / 7849 at 1M / 2M / 3M / 5M, 8923 at 8M. S0 `sepclip_stream_ac_v1_off`, 319 / 1209 / 1474 at 1M / 2M / 3M, last 1454 at about 4.9M. Different stacks and seeds from the paper, so this sets the bar and predicts nothing.

## 4. Portability to SepClip

### What the evidence supports

- **[paper]** The principle does not prescribe d (Section 3), so swapping the score is formally allowed.
- **[paper]** The rule survived removing SparseInit, reward scaling and input normalization better than StreamAC did (Table 1), with one exception: Hopper without input normalization, 1067 ± 74 against 1092 ± 78. That is robustness on its own stack, under one ablation at a time.
- **[paper]** Linearization fidelity is close to 1 on Ant, Humanoid and HumanoidStandup (Table 2): policy p1-p99 .94-1.03, value .88-1.07.

### What it does not support

- **Table 2 was measured at lambda = 0.** There z = g and sigma_bar = sigma, so first-order fidelity is 1 by construction and the table tests only curvature, on three tasks that do not include HalfCheetah, Hopper or Walker2d. The rule as used at lambda .8 is not covered; the paper says so.
- **No retraction anywhere.** The derivation assumes w_{t+1} = w_t + alpha d.
- **No Beta anywhere.** MuJoCo evidence is state-dependent Gaussian with a softplus std.
- **LayerNorm is the closest ablation, and it hurts.** Without LayerNorm, HalfCheetah falls from 5064 to 2691 ± 158, close to StreamAC's 2666 ± 77. SepClip has no LayerNorm. It has unit normalization instead, a different operation, so this is a caution and not a prediction.
- **Action bias is measured only on Gaussian.** Table 4's cosine against the unbiased update has median .63 on Ant (5th percentile .025), .96 on Humanoid and .94 on HumanoidStandup, at lambda 0 after training at .8. Nothing covers Beta, HalfCheetah, Hopper or Walker2d.
- **Cross-sample effects** are unbounded by design (Appendix C), and the paper's guards did not help on its benchmarks.

### Retraction [derived; one case tested]

To first order, retraction replaces the change with `alpha delta <g, P rho z>`, where P removes the radial part of each row or column. Three consequences:

1. The step's denominator is pre-retraction, so it does not describe the change actually made. The discarded radial part still affects sigma, B and rho.
2. P is orthogonal in the Euclidean sense, not in rho's. Cauchy-Schwarz therefore gives `|<g, P rho z>| <= sqrt(<Pg, rho Pg> <z, rho z>)`, and `<Pg, rho Pg>` can exceed `<g, rho g>`. **Sigma's term is then not an upper bound even at first order.** Hand case in `test_radial_proxy_is_not_a_bound_under_the_projection`: w = (1,1)/sqrt(2), g = (1,-2), rho = (1,.1), giving 1.8 against 1.4.
3. Unconstrained blocks (head bias, readout gain) keep their full step. Rows and columns are rescaled, so the update's mix across blocks differs from the plan's.

**No form of the paper's bound is claimed for this port.** `functional/*` measures rather than assumes.

### Normalizer departure: first-step outlier [review probe, job 16366]

SepClip's `VectorRewardNorm` starts with count 1e-4 and clips at 10. The first raw reward, -.4324, normalizes to -10, giving delta -11.78. The source's `ScaleReward` has variance 1 at n = 1 and no clip, so its first reward stays near -.43 (`normalization_wrappers.py:21`).

The first critic update L1 is 69.5, against S0's cap of .5. This one sample was 35% of `clip_ema_sq` at t = 100 and 7% at t = 4096. S0 and the control share this normalizer, and S0's `max(|delta|, 1)` absorbs the outlier. This rule does not, and its adaptive clip stayed inactive throughout the 4096-step probe. The normalizer is kept as part of the contract, so read the earliest steps of a run with this in mind.

### Beta [derived]

The rule uses only the score and entropy gradient, which are pinned to autograd. What changes is the meaning of the unit. The paper's link from sampled log-prob change to KL (Eq. 13) is local and generic, but holds in expectation over a; one sampled change does not fix a KL. Under high concentration, the design document (2.3) shows Fisher information falling as concentration rises, so the same log-prob unit may mean something different than under a Gaussian.

### Hypotheses, none tested

- rho gives the head bias and gain per-coordinate steps, which could relieve the concentration starvation hypothesized for S0 (design 2.5).
- Removing the L1 budget may help S0's weak curve; retraction may absorb a large radial share and shrink the effect.
- A larger actor step with no ratio clip may collapse concentration.
- First-step entries are large relative to a unit row: at t = 1, rho z is sign(g) on every entry, so the first updates are the least trustworthy.

## 5. What the port measures, and what is still open

Logged per diagnostic window: actual change against intended on the same transition, against the pre-retraction and projected first-order predictions; sampled Eq. 9 aggregate over up to 32 measured past states in the episode; exact Beta KL; TD change; cosine of projected direction against actual parameter change; raw and actual update L1. Applied and literal Eq. 11 steps are logged under separate names.

**KL noise caveat.** `bound/policy_kl` is the exact Beta KL formula evaluated in FP32 in production, so its low tail is numerical noise. Treat values near 1e-6 as zero. Negative readings occurred: 2 of 112 in the review's probe, minimum -2.6e-7, and 18 of 112 were below 3e-6. Read p50, p99 and max only. The FP64 test does not cover this.

**One synthetic reading, not evidence about training** (job 16357; 7th update from init on random inputs, FP64, one transition). Actual over intended: critic .674, actor 1.252, so the actor's sampled change exceeded its intent here. Pre-retraction and projected predictions: critic .680 and .670, actor 1.271 and 1.250. Projected-to-actual cosine rounds to 1. Raw update L1: critic 5.90, actor .123; retracted: 5.82, .122. It was not representative: over 4096 real steps near init, the review's p50 was .56-.63 for the critic and .50-.57 for the actor (job 16366).

**Not established:** return on any task; fidelity on trained weights; radial share in training; whether sigma's proxy is exceeded in practice; action bias for Beta; collateral change on states outside the 32-state window; real per-step cost on a real env under load.

## 6. Planned test gaps for any later version

The trainer and tests are frozen for the submitted run. A later version should add:

- FP32 captured-against-eager agreement at rounding tolerance; it is asserted only in FP64.
- Functional diagnostics against the real update in FP32 and in captured mode; they are asserted only in FP64 eager.
- A differential test against the real `optimizer.py` when available. `SourceReference` is a hand transcription, and the 36 mutations show sensitivity, not that the transcription is right. The review's probe did this once, outside the suite.
- A renamed or strengthened serialization test. It copies tapes from the live learner, so it proves the saved statistics continue bitwise, not that `final_state.pt` can resume a run. Tapes, sampler state and env state are not saved, and `main` has no resume path.
- `bound/policy_kl` computed from FP64 concentrations in diagnostics, with a non-negativity test, and the log-prob change likewise if small-intent ratios matter.
