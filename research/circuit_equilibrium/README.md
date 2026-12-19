# Can a learner change the geometry of its own next update?

[The motivating conversation](https://gemini.google.com/share/be6dafb98ba2410691f472138815b259)
asks for a learning rule that survives application to itself. I use a precise
version of that requirement. The variables controlling which updates are cheap
must be learned from the very same objective as the predictor. They must also
be able to change from zero, with no trained initializer, outer optimizer,
backward tape or reward for a module assigned by another model.

The key distinction is between two derivatives. Holding a covariance fixed
tells you how far the current learner can move. Releasing it tells you whether
the learner should acquire a new way to move. The former can be identically
zero while the latter is large. This gives a concrete reason to keep the
second question alive even after the first one has converged.

## An exact result before running anything

Take four independent vectors a,b,c,d with zero mean and identity covariance.
Let the target be (a' U c)(b' V d), with U,V orthogonal 4 by 4 matrices
divided by two. It is a product of two unknown filters. A learner is allowed
all three ways of pairing the four inputs. Each pairing has infinitely many
possible filters. A unit filter pair costs λ per unit of amplitude. Set λ = .04.

| Population fit | Amplitude | Clean prediction MSE | Penalized objective without noise constant |
|---|---:|---:|---:|
| Both factors trained from exactly zero by first derivatives | 0 | 1 | .5 |
| All pairings available | .96 | .0016 | .0392 |
| Correct pairing duplicated | .96 combined | .0016 | .0392 |
| Correct pairing unavailable, alternatives fully refitted | .84 | .0256 | .1472 |

Why these numbers follow. Write T for the target coefficient tensor. Products
of the independent coordinates form an orthonormal basis in expectation.
Population squared error is therefore squared Euclidean distance to T. Its
correct unfolding has one singular value of 1. Each wrong unfolding is a
permuted Kronecker product with 16 singular values of 1/4. The minimum
sum of nuclear norms needed to represent T is 1 with the correct cut and 4
without it. For the lower bounds, take inner products with T and 4T respectively.
Both witnesses have spectral norm at most one on every available cut.
The upper bounds follow by using one cut. The same witnesses prove optimality
after soft thresholding the target amplitude by λ or 4λ. Independent
observation noise of standard deviation .1 adds .005 to both objectives.

This also solves a counterexample to frozen local credit. Split the .96
amplitude equally between identical branches. Removing one while freezing the
other raises the objective by .1152. Allowing the other to respond costs
**exactly zero**. Conversely either duplicate alone has zero replacement cost
while removing both costs .108. No additive attribution can reproduce all
three counterfactuals. The quantity to report depends on the intervention.

The finite stream uses delays 0, 1, 7, 31. Rows overlap, but each row has
the distribution used above. Train on 128 or 512 observations and leave a
gap before the held-out stream. I expect more ambiguity at 128, useful
pairing credit at 512, and very little prediction change after duplication.
These are predictions, not guarantees about a particular finite design.

## The equilibrium

Let X map a coefficient tensor to its evaluations. P_j reshapes a tensor into
a matrix along cut j. The effective tensor is v = sum_j P_j' W_j. Each
rank-one term s u v' in a branch computes a product of two learned functions
of disjoint inputs. Arbitrarily many such products can compete. The SVD
compresses their sum to a finite representation.

For each branch choose a positive semidefinite matrix M_j. Minimize

    ||y - Xv||²/(2n)
      + sum_j [ tr(W_j' M_j† W_j)/2 + λ² tr(M_j)/2 ].

Columns of W must lie in the range of M. The dagger denotes the inverse
on that range. This is jointly convex. For example the quadratic term is the
supremum over B of <B,W> − tr(B' M B)/2, a supremum of affine functions.
Minimizing over M gives M = sqrt(W W')/λ and cost λ ||W||_*.
Equivalently this is the least sum of absolute amplitudes over unit filter
pairs, by spectral/nuclear norm duality. Thus the lifting preserves the
best attainable regularized objective for unrestricted width in these cuts.

Write G = X'X/n, h = X'y/n, C_j = P_j(h − Gv). The two equilibrium laws are

    W_j = M_j C_j                 M_j = sqrt(W_j W_j') / λ
    ||C_j||_op <= λ              on every cut, including empty ones.

The inequality is essential. The two equalities alone also admit the
all-dead state. A new pair u,v of unit filters changes the objective at
zero amplitude at rate λ − u' C_j v. A singular mode above threshold can
invade even at exactly zero mass. Simultaneous learning of two zero factors
would have zero first derivative. This particular trap is a stationary point
of the factorization. No claim about escaping arbitrary strict local minima
of unrelated losses follows.

For fixed M the pooled covariance is K = sum_j P_j' (M_j ⊗ I) P_j.
For any square root B with BB' = K the effective response is

    R = B (I + B' G B)^-1 B'             v = R h.

Every update can rotate, create or remove the subspace in which the next
observation has influence. A rank-deficient covariance works without jitter.
This is regularization geometry. R omits the derivative of M and has no
general calibration as a posterior. The study logs ||Rh−v||.

## How signals move

The persistent state z contains active coefficients and unspent residual
correlation. Each branch performs the same operation on every cycle.
Decode z by subtracting τλ from its singular values and keeping the positive
part. The retained values divided by λ are the eigenvalues of M. This one
operation updates weights and the metric together. It follows by aligning
singular vectors in the squared distance proximal problem and minimizing
each remaining scalar quadratic.

* The direct version sends the pooled prediction error back along fixed
  feature edges, setting z_j = W_j + τ C_j. A row-sum bound on G times
  the number of branches bounds the gradient Lipschitz constant. The
  reciprocal gives a safe step. This is proximal gradient on a convex
  function. Each branch does need a matrix decomposition.
* The default uses Douglas–Rachford splitting to sum repeated linear
  feedback exactly. Reflect each branch to 2W−z. Pool to r. For J branches
  the quadratic proximal message is (I+τ J G)^-1(h−Gr). Set z_j to W_j
  plus τ times its reshaped message. This follows by summing the J proximal
  normal equations. A fixed point gives C_j above. The dense solve is
  shared across all cycles on a block. The direct version removes it.
* For a free label p the additional energy (p−x'v)²/2 is minimized at
  p=x'v and exerts zero force. This eliminates free predictions exactly.
  Clamping a label inserts its outer product and drive into the running
  moments. This explains why inference is a contraction and why the
  temporal implementation needs no tape. It assumes fixed causal features.
  It does not solve credit through unknown recurrent state transitions.

A global check needs no reference fit. For residual e = y−Xv take
q = e min(1, λ/max_j ||C_j||_op). Then

    (q'y − ||q||²/2)/n <= optimum <= current objective.

This follows by expanding a square and bounding each branch's linear
term by its nuclear cost. Report the difference as the gap. The gap also
bounds half the mean squared prediction distance to an optimum on the
training design. For an ablation subtract the unrestricted upper bound
from the restricted lower bound and vice versa. The resulting interval
allows comparisons even when one relaxation hits its cycle limit.
Floating point results are numerical diagnostics, not interval arithmetic.

## Choosing an action when the current geometry is blind

The contextual experiment offers eight actions per context. Every policy
gets the same first 128 random actions. Each subsequent decision sees one
reward only, with updates every 64 decisions. Evaluation alone sees all
potential outcomes. The metric is cumulative regret against the best
noise-free action in each context. All policies use the same predictor.

Greedy chooses the highest mean. Isotropic gives a bonus using (G+λI)^-1.
Adaptive uses R instead. Both use 0.6 times the square root of the query
quadratic form divided by n inside the root. This corresponds to a loss
budget δ = .18/n, twice the observation noise variance divided by n.
A finite sample confidence guarantee would require additional assumptions.

The fourth policy constructs two **achievable** improvements for query x
within δ of the current fit's objective, and takes the larger.

1. Hold M fixed. Recenter at Rh. The best improvement along the conditional
   ellipsoid is x'(Rh−v) + sqrt(2δ x'Rx). Releasing M afterward can only
   lower the cost.
2. Introduce a circuit with coefficient t x. The query is a product, hence
   rank one in every cut. Its extra nuclear cost is at most t λ ||x||.
   Set a = x'Gx and b = max(0, λ||x|| − x'(h−Gv)). The increase is at
   most a t²/2 + b t. Choose t = 2δ/(b + sqrt(b² + 2aδ)). The prediction
   gains t ||x||² even if Rx vanishes.

This lower bounds the best optimistic prediction in the loss sublevel set.
It is neither a statistical upper confidence bound nor a Bayes-optimal policy.
The new route may be too weak to alter choices or may chase irrelevant
directions. Compare regret with adaptive alone to find out.

## Transfer and cost

The HalfCheetah-v4 experiment generates 12 episodes from scratch. Six
train the model, two evaluate new independent actions and four hold each
action for five steps. It predicts forward velocity change from three pose
coordinates, three velocities, three motor commands and three velocities
four steps ago. Each group gets a constant coordinate. Missing controls and
contacts make the prediction problem partially observed. Normalize using
training statistics only. Linear ridge and ridge on identical tensor features
separate feature and geometry effects. This experiment measures dynamics
prediction, not episodic return.

For d coordinates in each of four groups, p=d⁴. Persistent moments require
O(p²) space, preprocessing a block of b samples costs O(bp²), a dense
factorization costs O(p³), and a cycle costs O(p² + Jd⁶). There is no
depth-independent runtime result. The experiment uses d=4. Extending the
representation to arbitrary tensor order without paying for every product
is a real open problem. No claim of inventing trace norm regression,
proximal splitting, or unrestricted self-modification is intended.

## Reproduce

Run from the repository root. The seed is 1. CUDA float64 keeps small gaps
resolvable. TensorBoard and results.jsonl share the same run directory.

```bash
mlq submit --name circuit_equilibrium_v1 --max-parallel-runs 1 --time-limit 10m --vram 3G --cpus 2 --cwd "$PWD" --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- .venv/bin/python -u research/circuit_equilibrium/study_v1.py
```

## V2 — removing dependence on the number of products

There is a stronger exact reduction than storing the full covariance. For a
cut, let L and H be the spans of its observed left and right feature vectors.
Project W to Π_L W Π_H. Every observed prediction is identical, and the
nuclear norm cannot increase under orthogonal projection. Thus some global
optimum lives entirely in those two spans.

Build each side's Gram matrix by multiplying the constituent Gram matrices
elementwise. If it factors as U D U', the observed coordinates are U sqrt(D)
and new coordinates are k_new U D^(-1/2) on its positive spectrum. The
implementation discards numerical null eigenvalues. No tensor product is
formed. In observation space the shared proximal solve becomes

    (I + τ/n sum_j (L_j L_j') ⊙ (H_j H_j')) m = (y − predictions)/n.

Each branch receives L_j' diag(m) H_j. Here L_j and H_j are coordinate
matrices. This works for arbitrary finite orders and positive semidefinite
factor kernels. Cost shifts to O(J n²) retained matrix entries and up to
O(J n³) work per cycle, plus kernel construction and storage of the inputs.
This version retains training anchors. The streaming sufficient-statistic
advantage of V1 and the dimension advantage of V2 do not come for free
simultaneously. Neither searches all possible partitions.

The first experiment compares predictions, objectives and gaps to V1 on a
full-column-rank candidate design. The second gives four sources four
different 10-bit words each, interleaved into a 40-bit input. A word has an
exact-match kernel. The training support is therefore at most 256 inputs
in a space of 2^40. A generic exact-match kernel predicts zero for every
held-out combination. A correct pairing instead reduces the problem to
rank-one completion on a 16 by 16 table. With noiseless signs, connectivity
of its observed bipartite graph suffices for exact recovery by sign
propagation. The convex regularizer need not attain that limit. Missing
edges and competing decompositions can hurt. The comparison includes the
correct cut alone and both incorrect cuts together. With a fifth, unobserved
word in the first group, every cut has an orthogonal side. All predictions
must then vanish. This is an intentional falsifier for claims about broader
generalization.

```bash
mlq submit --name circuit_equilibrium_v2 --max-parallel-runs 1 --time-limit 10m --vram 3G --cpus 2 --cwd "$PWD" --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- .venv/bin/python -u research/circuit_equilibrium/study_v2.py
```

## V3 — what updates the update rule?

Two worlds can agree on **every** mean and covariance and still require
different learning rules. Take four signs on a 2 by 2 rectangle. In one
world each sign is independent. In the other, each is the product of an
independent row sign and column sign. Both have zero mean and identity
covariance. In the second world the product around the rectangle is +1.
After seeing three entries the fourth is certain. In the first world it
is still a coin toss. This also happens across candidate pairings. All
begin with the same first two moments over the 256 possible observations.

For a binary query Q and future rewards Y, conditional expectation is
affine in Q because Q has only two values. For outcome s in {-1,+1},

    Pr(Q=s) E[Y | Q=s] = ((1+s E[Q]) E[Y] + s Cov(Y,Q))/2.

Thus full covariance and means suffice to price one query when the next
decision maximizes expected reward. They do not specify how to update
that covariance. Substituting YY' for Y needs third moments, and carrying
those forward in general needs fourth moments. The distinction matters
even with exact arithmetic.

For this family the hierarchy closes in a different representation.
Use a uniform prior over pairings. Within each pairing each connected
component has one independent fair root sign. A node equals its root
times a known relative sign. Observing an edge between components fixes
their relative sign, merges them, and multiplies that pairing's evidence
by 1/2. An edge within one component has likelihood zero or one. Normalize
the weights. By induction the resulting representation has precisely the
same form as before the observation. No model of the learning trajectory
is trained. Arbitrarily many successive updates use this same operation.

A prediction is constant or a signed product of two root signs. Two such
products are orthogonal unless their unordered pairs of roots coincide.
This gives every conditional second moment and then, by averaging over
pairings, the full predictive covariance. The component structure changes
which predictions can teach one another. In particular, two observations
can become perfectly correlated after other edges have been revealed.

V3 applies this update to the discrete family underlying V2. The four word
identities are given. Each query reveals one noiseless reward anywhere in
the table. After each acquisition evaluate decisions over all 64 contexts
with four actions apiece. Sum regret at budgets 0 through 63. Compare
random sampling without replacement, maximum variance and exact one-query
decision value. Ties use common random priorities. The study balances the
three true pairings across 48 tasks drawn in a single seed-one stream.
I expect variance to beat random as it avoids predictable entries. Decision
value may exploit useful correlations, but cannot see the future benefit
of creating them when all immediate gains tie. V3 has a stronger prior and
a different protocol than the noisy online bandit. It cannot be compared
numerically with V1's regret or credited as an improvement to that policy.

```bash
mlq submit --name circuit_equilibrium_v3 --max-parallel-runs 1 --time-limit 10m --vram 1500M --cpus 1 --cwd "$PWD" --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- .venv/bin/python -u research/circuit_equilibrium/study_v3.py
```

## Measurements

### V1 · mlq 43901 · 61 seconds · 824 MiB peak VRAM

| Observations | Circuit MSE | Same features, ridge | Useful cut removed | Gap of full fit |
|---:|---:|---:|---:|---:|
| 128 | .009628 | .445279 | .845350 | 5.45e-8 |
| 512 | .002330 | .016882 | .167952 | 1.22e-9 |

At 512 the ranks were (0,1,0), amplitude .959391 against .96 in the
population. Removing the middle cut increased held-out MSE about 72 times,
well above the 16 times population prediction. Even the correct population
direction is expensive to recover as a full-rank matrix in the other cuts
with finite noisy observations. The restricted fit hit its iteration cap.
Its gap was .000043. The training objective increase after refitting was
between .095787 and .095831, versus .480648 frozen. This bounds training
suboptimality only. Duplicating the good cut changed predictions by
2.48e-10 mean square and combined amplitude by .000006. The direct
iteration reached .002337 MSE in 608 cycles versus 64 for the shared solve.
The conditional reconstruction residual norm was 1.28e-5.

| Query policy | Total regret | After 128 shared random choices | Last 2,048 choices |
|---|---:|---:|---:|
| Greedy | 218.02 | 18.01 | 7.19 |
| Isotropic | 299.23 | 99.21 | 26.29 |
| Adaptive | 229.93 | 29.91 | 13.56 |
| Adaptive plus birth | 225.12 | 25.10 | 8.84 |

The shared prefix already cost 200.015. The best bonus still added 39%
regret compared to greedy afterward. The birth option recovered much of
the late excess over greedy. One trajectory cannot establish that this
persists. There is no evidence here to promote the bonus to a PPO trainer.

| HalfCheetah standardized MSE | Circuit | Tensor ridge | Linear ridge |
|---|---:|---:|---:|
| Independent actions | .40628 | .40750 | .42141 |
| Actions held five steps | .62471 | .65796 | .36280 |

The circuit barely beat tensor ridge under matched actions. Both nonlinear
fits lost badly to linear regression under persistence. The training gap
was 1.25e-7 after 4096 cycles. Better optimization of this objective is an
unlikely remedy. The design hides half the controls. Persistent controls
also change which histories and poses the model encounters. These results
cannot distinguish missing inputs from distribution shift or extrapolation.

### V2 · mlq 43902 · 45 seconds · 734 MiB peak VRAM

Explicit and implicit held-out predictions differed by .000654 RMS.
Both fits hit their cycle budget with gaps .000101 and .000136. Their
objectives differed by .00000245. The exact span argument holds in real
arithmetic. The finite runs did not reach the 1e-9 target.

| Observed combinations | All cuts MSE | True cut alone | True cut excluded | All cuts sign accuracy |
|---:|---:|---:|---:|---:|
| 48 | .28122 | .09720 | 1.10967 | 95.67% |
| 96 | .00573 | .00572 | 1.14198 | 100% |
| 160 | .00218 | .00218 | 1.02024 | 100% |

At 48 observations the all-cut gap was .000526, and signs alone hide
substantial amplitude error. At 96 the gap was below 1e-8, all 160
remaining combinations had the right sign, and the result matched giving
the model the pairing. Every fit returned exactly zero on the unseen word.
The largest side span here is only 16. This demonstrates recombination
on a sparse support, not learning a general 40-bit function.

### V3 · mlq 43918 · 9 seconds · 694 MiB peak VRAM

| Acquisition | Summed regret | Regret at 16 | Regret at 32 | Reward MSE at 32 |
|---|---:|---:|---:|---:|
| Random | 21.207 | .6881 | .1573 | .3369 |
| Maximum variance | 19.667 | .6783 | .0233 | .0685 |
| One-query value | 14.756 | .4622 | 0 | .2604 |

Decision value won on summed regret in all 48 paired comparisons against
each baseline. The mean reduction against variance was 4.910 with paired
standard error .275. At 32 queries it chose an optimal action in every
context despite larger reward error than variance. Even at 64 queries its
MSE was .0260 versus zero for variance. A decision objective leaves parts
of the world unidentified whenever their values cannot change the best
action. This is desirable for this fixed decision distribution and a
liability if future tasks change.

### V4 · direct information control

Hold the learner, teachers, random priorities and evaluation fixed. Rank
queries by the expected improvement from changing just the queried action
to its revealed value, keeping every other mean fixed. For a queried mean
m and best competing mean b, the new expected maximum is
(1+m)/2 + (1−m)b/2. Subtract max(m,b) and divide by 64. This tests whether
the full cross-action covariance matters when ranking queries. Both methods
still update the entire belief after observing the selected answer. A second
comparison uses maximum variance among tied gains before random priority.

```bash
mlq submit --name circuit_equilibrium_v4 --max-parallel-runs 1 --time-limit 10m --vram 1500M --cpus 1 --cwd "$PWD" --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- .venv/bin/python -u research/circuit_equilibrium/study_v4.py
```

Job 43927 finished in 7 seconds with 694 MiB peak VRAM.

| Query scoring | Summed regret | MSE at 32 | MSE at 64 |
|---|---:|---:|---:|
| Direct | 19.4941 | .11751 | .00391 |
| Full covariance | 14.7563 | .26042 | .02604 |
| Direct, variance breaks ties | 19.4946 | .06022 | 0 |
| Full covariance, variance breaks ties | 14.7603 | .06901 | 0 |

With the same learner, pricing indirect effects reduced regret by 4.738
(paired SE .284, 47 wins in 48), or 24.3%. With variance breaking ties
the reduction was 4.734 (SE .295, 47 wins). Using variance to break ties
in full decision value changed summed regret by +.004 (SE .069) and
eliminated residual prediction error by 64 observations. This is evidence
for prioritizing decision value and using variance when that objective is
indifferent. It is not evidence of exact equality in regret.

All four jobs ran with a declared concurrency limit of one. Raw rows are
in [V1](results/v1.jsonl), [V2](results/v2.jsonl), [V3](results/v3.jsonl)
and [V4](results/v4.jsonl). The repeated value arm uses the same tasks,
so V4 provides an ablation, not independent replication.

## Where the argument stops

The two constructions close different parts of the problem. The first
adapts a metric and circuit structure under one convex objective. The
second gives an exact, recursively closed belief and uses it to choose
observations. Replacing the latter covariance by the former would silently
assume away the distinction between a response at fixed structure and
uncertainty over structures. The noisy decision result is a reason to
take that distinction seriously. A general self-modifying network with
learned memory and reliable causal credit remains open.
