# Meta-Writer: literature on well-directed meta-gradients (2020-2026)

Date: 2026-11-03. Scope: `cleanrl/meta_writer/` (v2-v4). I checked every claim below against the paper
text (arXiv PDFs; the DiscoRL Methods section on nature.com). Where a point is my extrapolation to
our setup, I say so. Plain-text math throughout.

## Our symptoms, restated as mechanisms

Each symptom below has a candidate mechanism. They are hypotheses, not measurements.

- S1, bursty meta-gradients (norm about 10 -> 1e5-1e6). The chain term through K writes is a product of
  write Jacobians J_k = I + d(write_k)/d(theta_k). Nothing constrains the spectral radius of a learned
  writer (learned step size, momentum, normalized step) to stay at or below 1. Metz et al. 2021 and
  Harrison et al. 2022 trace exploding unrolled gradients to exactly this eigenvalue condition. A
  second, independent amplifier is the outer loss: grad log pi grows as the Beta head concentrates.
  LPG reports that near-deterministic policies cause exploding meta-gradients.
- S2, population halves at cosine -0.9 during bursts. BMG treats low consecutive meta-gradient cosine
  as the signature of ill-conditioning. LPG documents contradictory meta-gradients when agents need
  different update scales.
- S3, learned credit drifts from the true advantage, and the write's cosine with backprop falls to 0.
  Two terms in v4 allow this: psi = adv*(1+c1)+c2, and rule = exact*(1+r1)+rms*r2. Both permit
  sign flips (1+c1 < 0) and direction-free additive terms (c2, r2). The outer loss only grades the
  result, so it gives no pressure against drift that is locally neutral. FRODO and LPO argue that
  update parameterizations need structural anchoring for this reason.
- S4, concentration rises. A K=4-step policy-gradient meta-objective is myopic. Sharpening the policy
  pays off within 4 updates. BMG shows MG continually shrinking the entropy range (its Fig. 9), and
  LPG and DiscoRL both need entropy-type meta-regularizers.
- S5, repeated climb-then-crash. S1, S3 and S4 feed each other: concentration raises gradient scale,
  which produces bursts, which corrupt the rule, which raises drift.

## Papers

### Bootstrapped Meta-Learning (BMG). Flennerhag, Schroecker, Zahavy, van Hasselt, Silver, Singh. ICLR 2022. arXiv:2109.04504

**Mechanism.** BMG replaces the outer loss f(x_K(w)) with matching to a target:
w <- w - beta * grad_w mu(x_tilde, x_K(w)). The target x_tilde = x_{K+L-1} - alpha*grad f(x_{K+L-1})
is built by running the meta-learned rule L-1 more steps and then taking one plain gradient step
on the true objective. The gradient never flows through the target (it is a fixed TD-style goal).

- **Curvature.** Under standard MG "the meta-objective is subject to the same curvature as the learner".
  BMG decouples this through the matching function mu (KL between policies works best).
- **Myopia.** L extends the effective horizon without backpropagating further.
- **Guarantee.** Theorem 1 guarantees improvement for small step sizes when the target aligns with
  the descent direction.
- **Measured effect.** On Atari, consecutive meta-gradient cosine is "generally 2 orders of magnitude
  larger than that of STACX". KL matching beats L2.
- **Ablation that matters for us.** Using the meta-learned rule for all target steps, without the final
  true-gradient step, "leads to a positive feedback loop" and catastrophic loss.
- **Entropy.** MG with no meta-entropy regularizer collapsed entropy at any K. BMG with L=7 maintained it.

**What it addresses.** S1 (outer curvature), S2 (cosine), S4 (myopia-driven sharpening), S5.

**Adaptation.**

- Outer loss = KL(pi_target || pi_{theta_K}) on the newest rollout's states.
- The target is stop-grad: theta_target = theta_K + one exact PPO or REINFORCE-plus-GAE step, using
  the meta critic we already have and Adam on the true gradient. This is L=1, which BMG used on
  Atari with the same data.
- Optionally use L>1, with the meta-rule's own next writes as bootstrap steps. Our online lifetime
  produces these for free one or more rollouts later, so the meta-update would be delayed by L-1
  rollouts.

**Expected effect.** The meta-gradient becomes the gradient of a bounded divergence. It no longer
scales with 1/concentration the way -A*log pi does. Its direction is "make the rule's K-step result
look like (rule + one true step)", which is well-directed by construction. Every meta-step pulls the
writer toward a policy that true backprop would also endorse. This attacks S3 directly.

**Cost.** One extra true-gradient step and one KL evaluation per meta-step. That is cheap compared
with the K-step replay.

### Optimistic Meta-Gradients. Flennerhag, Zahavy, O'Donoghue, van Hasselt, Gyorgy, Singh. 2023. arXiv:2301.03236

**Mechanism.** The paper is theory in the convex setting. Momentum is a special case of meta-gradients.
A meta-learned update can improve convergence only by a constant factor. Acceleration requires
optimism (a prediction of the next gradient), and BMG's target is exactly such an optimistic step.

**What it addresses.** It is the theoretical justification for BMG over plain MG. It has no new stabilizer.

**Adaptation.** None beyond BMG. Read it as: use the target step, because the K-step MG alone cannot
exploit geometry.

### Persistent Evolution Strategies (PES). Vicol, Metz, Sohl-Dickstein. ICML 2021. arXiv:2112.13835

**Mechanism.** PES runs ES over truncated unrolls without resetting particles. Each particle
accumulates its perturbations xi over all past truncations and uses xi*L_t, which gives an unbiased
gradient of the Gaussian-smoothed full-unroll loss. Smoothing removes the "near-discontinuities and
chaotic structure" of unrolled meta-losses. Its variance depends on the covariance of per-step
gradients and grows with the number of truncations. Antithetic sampling is standard.

**What it addresses.** S1, completely, because no Jacobian products are formed. It also removes
truncation bias (myopia).

**Adaptation.** Each population agent is a particle that runs eta + eps_i with antithetic pairs. That
needs an even population with eps fixed per pair, and gives 2-8 pairs for us.

**Cost and caveat.** ES variance is linear in the meta-parameter dimension d. With 4-16 particles and a
meta-network of many thousands of parameters, the estimate is close to noise. It is viable only for a
low-dimensional slice, such as a global step-size, noise or credit-mixing controller (see Celo).
Hysteresis also applies, because particles carry state produced under older eta.

### Noise-Reuse ES (NRES). Li, Harrison, Sohl-Dickstein, Smith, Metz. NeurIPS 2023. arXiv:2304.12180

**Mechanism.** NRES is a family of unbiased online ES estimators. The minimum-variance member reuses
the same perturbation for the whole episode, rather than redrawing it per truncation as PES does. It
has provably lower variance than PES. The stated limitations are "hysteresis and variance's linear
dependence on the dimension d".

**What it addresses.** The same ground as PES, with lower variance.

**Adaptation.** Keep a fixed eps_i per agent for that agent's whole lifetime. That needs agent resets.
We currently have one 8M-step lifetime, so a lifetime is one episode and we would get one
low-variance estimate per lifetime. This argues for staggered agent resets (DiscoRL and Optim4RL both
reset agents). It applies to low-d controllers only, for the same d-scaling reason as PES.

### Gradients are Not All You Need. Metz, Freeman, Schoenholz, Kachman. 2021. arXiv:2111.05803

**Mechanism.** The paper is a diagnostic. Gradients through iterated dynamics explode when the product
of state Jacobians has eigenvalues above 1 (chaos). The listed fixes:

- change the system so the Jacobian is near identity by design (the LSTM-versus-RNN argument);
- use well-behaved proxy objectives;
- use black-box (ES) gradients.

Initializing near identity is not enough, because "the Jacobian drifts" during training.

**What it addresses.** It explains S1 and why v3's smaller meta-LR only delayed collapse. Bursts come
from the inner dynamics' spectrum, not from the meta step size.

**Adaptation.** Log the top singular value of J_k with a few power-iteration JVPs on the replayed write
before and during bursts. This is the cheapest way to confirm or refute the S1 mechanism. Then
constrain the writer so that J_k = I - P*H with P positive and bounded (see Harrison 2022).

### Meta-Gradient RL with an Objective Discovered Online (FRODO). Xu, van Hasselt, Hessel, Oh, Singh, Silver. NeurIPS 2020. arXiv:2007.08433

**Mechanism.** FRODO is the closest prior setting to ours: a single lifetime, online, with a learned
objective.

- The meta-network outputs a target G_eta, not a loss. The stated reason: "learning a target will
  lead to more stable online meta-gradients than learning a loss", because the induced rule "is
  inherently moving towards a target, rather than potentially away from it". This matters online
  because, unlike offline meta-learning, there is no next lifetime in which to correct a divergence.
- In their ablation, the loss-parameterized meta-network "performs poorly across all games".
- A consistency loss c*||stopgrad(R_{t+1} + gamma*G_{t+1}) - G_t||^2 is added to the outer loss, with
  c=0.1. Without it "performance dropped significantly and was also more unstable". c=1 hurt.

**What it addresses.** S3, and the general fragility of our parameterization. A direct weight writer
with a learned backward pass is further from "target" and closer to "free update" than FRODO's failed
loss variant.

**Adaptation.** Add a FRODO-style consistency term on the credit reader: psi_t should satisfy a
TD(lambda) or GAE-like recursion against the meta critic and the real rewards. This pulls psi toward
an advantage-like quantity without hard-coding it. Cost: one extra loss on existing tensors.

### STAC / STACX. Zahavy, Xu, Veeriah, Hessel, Oh, van Hasselt, Silver, Singh. NeurIPS 2020. arXiv:2002.12928

**Mechanism.**

- The outer loss is the IMPALA loss plus KL(pi_{theta~(eta)}, pi_theta), which "regularizes the
  eta-update not to change the policy".
- Sigmoid-bounded meta-parameters "ensure that they remain bounded".
- The inner loss is initialized to (almost) equal the outer loss.

**What it addresses.** S4 and S5, by penalizing the size of meta-induced policy change and keeping the
rule near a known-good point.

**Adaptation.** Add an outer KL between the pre-write and post-write policies. It is a regularizer, so
it is closer to a trust region than the structural fixes. BMG supersedes it (BMG beat STACX in a
ceteris-paribus test).

### Discovering RL Algorithms (LPG). Oh, Hessel, Czarnecki, Xu, van Hasselt, Singh, Silver. NeurIPS 2020. arXiv:2007.08794

**Mechanism.** LPG uses multi-lifetime meta-gradients through N agent updates.

- Stabilizers on the targets: entropy bonus on the predictions y, plus L2 penalties on pi_hat and
  y_hat ("prevents the updates from being too aggressive"). Without either, "training tends to be
  very unstable".
- Per-environment hyperparameter balancing by a bandit, because an environment-agnostic rule
  otherwise "would get contradicting meta-gradients between two environments".
- Early in training the random rule "tends to make agents diverge or deterministic, which eventually
  causes exploding meta-gradients". The fix is to reset the lifetime when policy entropy hits 0.

**What it addresses.** It confirms the S4 -> S1 link (determinism -> exploding meta-gradient). It
explains S2 as scale mismatch across agents.

**Adaptation.**

- Add an entropy or concentration penalty to the meta-objective, not to the agent. This shapes the
  rule's incentives without editing the agent's update.
- Penalize the write magnitude in L2 inside the meta-objective.
- Reset an agent when its Beta concentration crosses a ceiling. This bounds the worst-case outer
  gradient scale by construction.

### One Step at a Time: Multi-Step Meta-Gradient RL. Bonnet, Caron, Barrett, Davies, Laterre. 2021. arXiv:2111.00206

**Mechanism.** Multi-step meta-gradients are better in expectation but have sharply higher variance,
which comes from products of inner Hessians whose "spectral radii may explode". They propose
TD(lambda)-style mixing: all i-step meta-gradients weighted by kappa^i, normalized so the norm "does
not explode with n". n=3 with mixing cut variance about 3x at similar performance.

**What it addresses.** S1 versus v4's regression. v4 (direct terms only) is kappa=0, v3 is kappa=1,
and mixing interpolates between them.

**Adaptation.** Weight the chain term of depth i by kappa^i. Cost: none.

**Caveat.** It only bounds the burst when kappa * rho(J) < 1, so kappa is a tuned knob, not a
by-construction fix. Use it as a bridge while the structural fix lands.

### Debiasing Meta-Gradient RL by Learning the Outer Value Function. Bonnet, Caron, Barrett, Davies, Laterre. 2022. arXiv:2211.10550

**Mechanism.** Using the inner critic's advantages in the outer loss biases the meta-gradient toward
myopic policies. The fix is a separate outer value head trained with the outer discount.

**What it addresses.** Our separate meta critic already implements this.

**Adaptation.** Check that the meta critic uses the evaluation discount and lambda, and that its
advantages are not read by the rule. No change expected.

### Discovering state-of-the-art RL algorithms (DiscoRL). Oh, Farquhar, Kemaev, Calian, Hessel, Zintgraf, Singh, van Hasselt, Silver. Nature 648, 2025. doi:10.1038/s41586-025-09761-x

**Mechanism.** The meta-network outputs targets (pi_hat, y_hat, z_hat). Agents move toward these
targets by ordinary backprop plus Adam, so the meta-network never writes weights. The meta-gradient
backpropagates over 20 agent updates in a sliding window. The outer loss is A2C with a meta value
function (V-trace, gamma 0.997, lambda 0.95). The "Meta-optimization stabilization" section lists:

- the outer advantage normalized by its lifetime EMA mean and std;
- a separate Adam applied to each agent's meta-gradient before averaging,
  eta <- eta + (1/n) * sum_i ADAM(g_i), "to normalize the magnitude of the meta-gradients from each
  agent";
- an entropy meta-regularizer on y and z;
- a KL(pi_{theta-} || pi_hat) meta-regularizer against an EMA target network, which "prevents the
  meta-network from proposing excessively aggressive updates that could lead to collapse";
- staggered agent resets, with budgets sampled inversely to length;
- meta Adam with LR 1e-3 and grad clip 1.0;
- 90% replay in agent batches.

The paper names "myopic gradients caused by long lifetimes" as a core difficulty.

**What it addresses.** Per-agent Adam addresses S1 and S2. One agent's 1e6 burst becomes a unit-scale
step and can no longer outvote the population, though opposing directions still cancel. The KL to
the EMA target addresses S4 and S5. The target parameterization addresses S3.

**Adaptation.** All of these are cheap.

- Per-agent meta-Adam: one Adam state per agent, about 16x the meta-param memory. It is the single
  cheapest change against bursts.
- Lifetime-normalized advantage in the outer loss.
- The KL(pi_EMA || pi_post-write) meta-regularizer.
- Staggered resets. These also enable NRES and Optim4RL-style pipeline diversity.

Note that our FAMILY.md explicitly rejected DiscoRL's action-space targets to keep structural credit
learned. The evidence (FRODO, DiscoRL) is that this choice is the main source of the fragility.

### OPEN: Can Learned Optimization Make RL Less Difficult? Goldie, Lu, Jackson, Whiteson, Foerster. NeurIPS 2024. arXiv:2407.07082

**Mechanism.** OPEN is a learned per-parameter optimizer for RL, meta-trained with OpenAI-ES on final
return using rank-transformed fitness, not meta-gradients.

- Update: u_hat = alpha1 * m * exp(alpha2 * e), where small scaling constants serve "for stability".
- Learned per-parameter actor noise: alpha3 * delta * eps, kept permanently as a random walk.
- Inputs: training proportion, batch proportion, and dormancy.
- The final step zero-means the update (u = u_hat - E[u_hat]), because otherwise "agent parameters can
  grow to a point of numerical instability", especially in continuous action spaces.

**What it addresses.** It is the closest design to our row optimizer (step size, noise, momentum). It
also shows the successful recipe avoided backprop through RL training.

**Adaptation.**

- Bound the row optimizer's outputs as alpha * exp(small * o) around a nominal value.
- Add lifetime fraction as an input.
- Mean-center the noise and update channels.

### Learning to Optimize for RL (Optim4RL). Lan, Yan, Mahmood, Xu. RLC 2024. arXiv:2302.01470

**Mechanism.** This setting is very close to ours: a meta-gradient through M=4 inner updates with an
actor-critic outer loss. The paper identifies two problems:

- agent gradients are non-iid over the lifetime;
- agent gradients have "high bias and variance", so "meta-gradients are afflicted with large noise".

The two fixes:

- Pipeline training: n agents with resets staggered evenly over the interval, so the optimizer always
  sees every training stage.
- An update of fixed adaptive form, delta_theta = -alpha * m / sqrt(v + eps), with
  m = sign(g) * exp(o1) and v = exp(o2). Every coordinate's update therefore has the sign of the true
  gradient by construction, and the network learns only magnitudes.

**What it addresses.** S3 directly: a sign-locked update cannot reach cosine 0 with backprop. S2 via
pipeline diversity.

**Adaptation.**

- Parameterize each write as P_eta ⊙ g_true with P_eta > 0, either per element or per row on the
  sphere tangent. g_true is the exact REINFORCE or PPO gradient, which we already compute at update 1
  for the cosine diagnostic.
- Then g_true^T * write > 0 always. A positive diagonal preconditioner gives cosine > 0 for any
  learned output.
- Stagger agent resets across the population.

**Expected effect.** Credit and backward-pass drift can no longer reverse the step. The chain Jacobian
becomes I - P*H, a preconditioned-GD map, which is stable for bounded P.

**Cost.** Expressivity. The learned backward pass's structural-credit ambitions are confined to
magnitudes, unless kept as a bounded residual (next entry).

### A Closer Look at Learned Optimization: Stability, Robustness, Inductive Biases (STAR). Harrison, Metz, Sohl-Dickstein. NeurIPS 2022. arXiv:2209.11208

**Mechanism.** The paper uses an eigenvalue analysis of training dynamics on a noisy quadratic. Three
fixes:

- A nominal descent term: update = learned + alpha * nominal (Adam). This shifts eigenvalues into the
  stable region "even when the learned optimizer alone would cause gradient ascent in some
  direction".
- Large weight decay on the learned optimizer's own parameters, to bound the black-box term.
- Preconditioning applied to the output of the learned term rather than its input, which is more
  robust.

The resulting optimizer is more stable when run for far longer than its meta-training horizon.

**What it addresses.** S1 (the spectral radius of J_k) and S3.

**Adaptation.**

- Write = Adam(g_true) + bounded learned residual. Make the residual's norm at most rho times the
  nominal norm by a hard projection, with rho < 1, so the cosine with the nominal is at least
  sqrt(1 - rho^2).
- Apply weight decay on the rule's residual heads (r2, c2).

**Expected effect.** v4's exact*(1+r1)+rms*r2 already starts at backprop, but nothing keeps it there.
This keeps it there for the whole lifetime, by construction.

### VeLO. Metz, Harrison, Freeman, Merchant, Beyer, Bradbury, Agarwal, Poole, Mordatch, Roberts, Sohl-Dickstein. 2022. arXiv:2211.09760

**Mechanism.** VeLO is a large hypernetwork learned optimizer, ES-trained with about 4000 TPU-months.
The authors report it degrades beyond 200K inner steps (its meta-training horizon) and that it
"struggles to train the standard Ant task" in Brax RL.

**What it addresses.** It is negative evidence. Even huge-scale learned optimizers fail on RL and
beyond their horizon without RL-specific structure. The lesson for us: inductive bias matters more
than meta-training scale.

### Celo: Training Versatile Learned Optimizers on a Compute Diet. Moudgil, Knyazev, Lajoie, Belilovsky. TMLR 2025 / ICLR 2026. arXiv:2501.12670

**Mechanism.** Celo uses a simple per-parameter MLP update rule scaled by a learned LSTM scheduler
that outputs a positive scalar exp(.), from global loss and progress features. The two are trained
in decoupled stages (rule first, then scheduler with the rule frozen), with PES and task
augmentation by parameter rescaling. The exponential scheduler form is "crucial".

**What it addresses.** S1 via factorization. The global magnitude, where most chain amplification
lives, is split out into a low-d controller that ES can train unbiasedly.

**Adaptation.**

- Split the row optimizer's step size into a global exp(s_t) term and per-row relative terms.
- Train s_t (and the noise scale) by antithetic NRES across agents, and the per-row rule by
  meta-gradient.

### Efficient Long-Horizon Learning for Learned Optimization (ELO). Huang, Therien, Harrison, Belilovsky. 2026. arXiv:2607.06772

**Mechanism.** ELO observes that late-unroll divergence "can produce large meta-gradients that distort
the meta-optimizer's running statistics, such as momentum. Even if the loss recovers, these effects
can persist". Its fixes:

- A resume buffer to train on long horizons.
- Progressive expert supervision, a meta-loss mixed as (1 - a_t) * L_imitation + a_t * L_task, where
  the imitation loss decouples direction (1 - cos(delta_expert, delta_LO)) from magnitude.

**What it addresses.** S1 (bursts poisoning meta-Adam moments, which matches our "only delayed
collapse" observation) and S3 (a direction loss against an expert).

**Adaptation.** Add an auxiliary meta-loss (1 - cos(write, Adam(g_true))) with a small weight. The
annealed schedule is a tuned knob, so I prefer Harrison's hard projection, which gives the same
guarantee with no schedule.

### Discovered Policy Optimisation (LPO/DPO). Lu, Kuba, Letcher, Metz, de Witt, Foerster. NeurIPS 2022. arXiv:2210.05639

**Mechanism.** LPO meta-learns only the drift function of Mirror Learning, which "inherits theoretical
convergence guarantees by construction".

- Validity is enforced architecturally: f(r=1)=0 (inputs vanish at r=1 and there are no biases),
  zero gradient at r=1, and f >= 0 (via a shifted ReLU).
- The true normalized advantage is an input. The policy term E[r*A] is fixed, so the learned part can
  shape step geometry but cannot redefine credit.
- The drift is initialized at PPO's. The method is ES-trained on Brax and beats PPO.

**What it addresses.** S3: credit cannot drift because it is not learned. It is the cleanest
existing example of a learned RL update that is well-directed by construction.

**Adaptation.** Constrain the credit reader to psi = A_GAE * exp(c1) + c2, with
|c2| <= rho * |A| and E[c2] = 0, or emit it only as an LPO-style drift on the update. A positive
multiplicative gate preserves the per-step sign of credit. With the leave-one-out advantage as A,
this keeps the learned part a reweighting.

**Caveat.** A per-step positive reweighting does not by itself guarantee positive cosine with the
unweighted gradient. The hard guarantee comes from preconditioning the final gradient (Optim4RL).

### Discovering Temporally-Aware RL Algorithms (TA-LPG/TA-LPO). Jackson, Lu, Kirsch, Lange, Whiteson, Foerster. ICLR 2024. arXiv:2402.05828

**Mechanism.** The rule is conditioned on lifetime progress (fraction of budget). Meta-gradient LPG
"fail[s] to discover such adaptive objective functions while evolution strategies discover highly
dynamic" schedules. The authors attribute this to the myopic proxy objective.

**What it addresses.** S4 and S5. A myopic MG cannot learn when to stop sharpening.

**Adaptation.** Feed lifetime fraction to the row optimizer and credit reader (as OPEN does). Train the
schedule-like controllers non-myopically (BMG target, or NRES on the low-d slice).

### How Should We Meta-Learn RL Algorithms? Goldie, Wang, Cohen, Foerster, Whiteson. 2025. arXiv:2507.17668

**Mechanism.** An empirical comparison of meta-learning methods for RL components: ES, meta-gradient,
LLM proposal, and black-box and symbolic distillation. It finds ES usually beats meta-gradients
(citing Jackson et al. 2024), and that distillation is "usually worth trying for a potential cheap
performance boost".

**What it addresses.** It is the meta-choice. It supports moving the sensitive, low-d parts to ES and
keeping MG for the high-d parts only where the update is structurally anchored.

## Ranked recommendation

### 1. Anchor every write to the true gradient by construction

Sources: Optim4RL sign or positive-preconditioner form, STAR nominal term plus bounded residual,
LPO-style credit.

Rewrite the write as Adam_row(P_eta ⊙ g_true) + R_eta, with:

- P_eta = exp(bounded output) > 0;
- the residual hard-projected to ||R|| <= rho * ||nominal||;
- credit gated multiplicatively, A * exp(c1), not additively.

Why it is first:

- It is the only option that makes S3 impossible rather than penalized: the cosine with backprop is
  at least sqrt(1 - rho^2) for every learned output, at every point in the lifetime.
- It also converts S1's source, the chain Jacobian, into I - P*H, so the chain terms become usable
  again. v4's lost return from dropping the chain should then be recoverable.
- It costs no extra compute. g_true is already computed for the diagnostic.

The tradeoff is that structural credit becomes a bounded deviation from backprop rather than free.
The literature (FRODO's loss-versus-target result, VeLO's RL failure) suggests the free version is
not trainable online.

### 2. Replace the -A*log pi outer loss with a BMG KL-to-bootstrapped-target objective

Use L=1 to start: target = theta_K + one true PPO step with meta-critic GAE, stop-grad. Then try L>1
using the rule's own subsequent writes.

Why: in -A*log pi, the gradient magnitude grows as the Beta concentrates, which is the S4 -> S1
amplifier LPG documents. KL matching is bounded and well-conditioned. It gave about 100x higher
consecutive meta-gradient cosine than MG (the S2 metric), and in BMG's tests it maintained entropy
where MG collapsed it (S4).

The final true-gradient step in the target makes each meta-step point toward "what backprop would
do next". BMG showed that omitting this step causes runaway feedback. This is a direction guarantee
on the meta-update itself, not just on the agent update.

### 3. DiscoRL's population-level normalization package

Components:

- per-agent Adam on each agent's meta-gradient, then average;
- the outer advantage normalized by lifetime EMA statistics;
- a KL(pi_EMA || pi_post-write) meta-regularizer;
- staggered agent resets (also Optim4RL pipeline training).

Why: per-agent Adam makes a single agent's 1e5-1e6 burst a bounded-size vote. That handles the
magnitude half of S2 and stops bursts from poisoning the shared Adam moments, which ELO identifies
as why damage persists after a burst. A smaller LR cannot fix that persistence. Staggered resets keep
the population at diverse lifetime stages, which decorrelates the halves. They also enable NRES for
low-d controllers and bound how long a concentrated agent can keep producing outsized gradients.

It is ranked third because it treats symptoms of the meta-gradient rather than its direction. It
should be layered under items 1 and 2, not used instead of them.

### Diagnostics and bridges

- **Confirm the S1 mechanism before item 1.** Log the top singular value of J_k (power-iteration JVPs)
  and the Beta concentration at each burst. If rho(J) >> 1 coincides with bursts, item 1 is confirmed
  as the right lever. If bursts track concentration with rho(J) about 1, item 2 is the primary fix.
- **Bridge while item 1 lands.** Use kappa-mixing of chain depths (Bonnet 2021). It is a knob, not a
  guarantee.
