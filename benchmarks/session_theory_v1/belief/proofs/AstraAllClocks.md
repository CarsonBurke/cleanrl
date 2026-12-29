# What one spell says about the held rule under a joint body law

All equations here evaluate one supplied continuation. They use no simulated transitions. There are three different quantities.

- A cost in the realized body under a held rule.
- The conditional mean of that cost under a law over bodies.
- A fit with features and clock dependence specified by the learner.

I use h for the remaining paid turns of the comparison. A physical reset ends a comparison only if both continuations have the same value after that reset. A reset carrying different memories does not generally do so.

## 1. What disappears when the body is tied

For a fixed body θ, p and stationary experiment, let b be mean pay under p, P the transition under p, and P_a the transition after forcing a. Use V₀=0. Then

    V_h = b + P V_{h−1},
    A_h(s,a) = r(s,a)−b(s) + (P_a−P)V_{h−1}(s).

The operator on the right in the second line is evaluated at s. If no act changes either term, the advantage is zero. Flat immediate pay alone does not establish this. For example take cost c>0 while down, charged also on the turn that gets up, and zero thereafter. Suppose each turn a set of target mass q exits and all other acts remain in the same down state. Write T_h(t)=Σ_{j=0}^{h−1}t^j. At a command that stays,

    V_h = −c T_h(1−q),       A_h(stay) = −c q T_{h−1}(1−q).

The steady stay disadvantage can approach c even though all immediate pays agree. For q near .03, a price near 33c and a stay disadvantage near c are internally consistent for a long clock. The test is whether the observed duration agrees with this claim under the declared rule.

**First-order sensitivity.** With b fixed the derivative is

    dV_h = Σ_{j=0}^{h−2} P^j (dP) V_{h−1−j}.

This is a sensitivity identity in the true body. It is not a proposal to generate a future path. At fixed h the exact finite difference uses the new transition on the left of the change and the old continuation on its right. A perturbation to mean pay adds the analogous sum of perturbed rates. In particular an error of at most ε per turn in conditional pay can cost hε even with the right transition.

For the scalar stay probability λ and cost c, sensitivity is c T′_h(λ) ≤ c h(h−1)/2, sharp as λ approaches one. A small error in a long-lasting response is therefore expensive. In general each row of a transition difference has total mass zero. Its effect is bounded by its probability total variation times the span of the particular later value on its support. That later span cannot in general be read from the pay at the current row.

## 2. The equations available on one tape

Assume deterministic stationary pay and landing given a sufficient state s and command a. The child's physical state and any update of the held program must be known from the row. The held rule p may randomize; its expected next read is under its own command law. Treat p as fixed for evaluation, regardless of the behavior that collected the tape. If the continuation includes learning, keep the entire learning state and reconstruct the correct update. A retrospective fit to current weights does not automatically do this.

Let the tape contain (s_i,a_i,r_i,s′_i). Every body giving this observed response satisfies

    Q_h(s_i,a_i) − ∫ Q_{h−1}(s′_i,a) p(da|s′_i) = r_i.                       (1)

Consequently the posterior mean Q̄ satisfies exactly the same equation. There is no mean-product approximation at this forced transition. The expectation over the body's remaining unknowns occurs after the same observed landing in every consistent body.

Equation (1) holds at **every legitimate clock** of this stationary experiment. This applies to different remaining lengths of the same held program. A changed clock must not silently change the physical transition, reward, rule or memory update. If a known rule or update depends on the clock, its read and child must be reconstructed for that clock. A random reset or an unobserved disturbance is not another known deterministic child. The equations are consequences of one observation, not independent samples to count repeatedly.

**Linear version.** Let X have rows φ(s_i,a_i)′, and let Y have rows ∫φ(s′_i,a)′p(da|s′_i). With Q̄_h=φ′w_h the triangular equations are

    X w_h − Y w_{h−1} = r,      w₀=0.                                        (2)

Only the rows of X, Y and r are used. Full column rank of X and exact representation give a unique answer by induction. With deficient rank, a query l′w_h is identified by the equations precisely when its linear functional is in their stacked row space. Equivalently the following dual conditions have a solution,

    X′α_h=l,         X′α_j=Y′α_{j+1}  for 1≤j<h.

Then the answer is Σ_j α_j′r. Just being in the row space of X is insufficient. The continuation can ask for an unidentified direction at an earlier clock. With a clock basis use its actual stacked differences instead. A joint law can impose additional restrictions beyond (2). A null direction of this regression alone is not proof of the existence of another physical body.

**Exact distance from the posterior mean.** Let H denote the operator in (1) on arbitrary functions, including clocks. Let Φ be the feature map, L=HΦ and r_stack its repeated right side. For a state-action query write l=φ(query), or average φ under p for a state query. Write δ for that evaluation functional. For any α put n=l−L′α. If Q̄=Φw+e, then

    Q̄(query) − [α′r_stack + n′w₀] = n′(w−w₀) + (δ−H′α)e.                   (3)

Here w₀ denotes an anchor for the stacked coefficients, separate from the zero terminal value in (2). Indeed r_stack=Lw+He. Taking α=(L⁺)′l gives exactly the query of the minimum-change least-squares solution w₀+L⁺(r_stack−Lw₀). The minimum-change metric here is Euclidean in the supplied coordinates. An invertible prior whitening can change that metric, without changing membership in the row space.

For a specified approximation error |e_j|≤ε_j, the second term costs at most Σ_j ε_j |ν_j|(whole space), where in the unshared clock notation

    ν_j=1_{j=h}δ_query − Σ_i α_{ji}δ_{(s_i,a_i)}
                     + Σ_i α_{j+1,i}(δ_{s′_i} ⊗ p),         α_{h+1}=0.

Combine coincident atoms before taking the absolute mass. The bound is sharp as a functional on arbitrary bounded errors. A continuous action average need not cancel a point mass at a single issued command. For an error in a specified reproducing kernel space of norm ≤B the corresponding charge is B times the dual kernel norm of ν. No small error norm follows from small trained residuals. The first term is about what the assumed law supplies on the unread component.

Thus, wherever both terms vanish, an unpenalized own-difference solve on those equations already gives the posterior mean. Where either survives, measuring the whole landing can supply restrictions on untried actions and on the allowed clock shape. An independent prior on coefficients need not encode either.

## 3. A three-clock diagnostic

For an affine read Q_h=φ′b+(h−1)φ′g for h≥1, with Q₀=0 separately, every legitimate age in (2) reduces to

    Xb=r,       Xg=Yb,       (X−Y)g=0.                                      (4)

Indeed the residual at h=1 is Xb−r. At h≥2 it is

    (Xb−r) + (Xg−Yb) + (h−2)(X−Y)g.

Checking 1, 2 and 3 checks them all. When pay is known, take Q₁=r exactly and replace Yb by the known reference mean pay at the landing if available. Observing pay at one command does not by itself give that mean.

On the full state space of a known stationary body the condition for the state value to be affine for every positive clock is P²b=Pb, now using b for the mean pay function. This is because successive increments of V_h are P^{h−1}b. For action values on every command the corresponding condition is P_a P b=P_a b at every state and action. The latter can be stronger. At a permanent trap with common cost the affine form is right. At an intermediate recovery chance it is generally wrong.

At any three equally spaced positive clocks the maximum error of an affine read is at least one quarter the absolute second difference. For c T_h(λ) this gives

    max(error at h,h+d,h+2d) ≥ c λ^h (1−λ^d)²/[4(1−λ)],                      (5)

with zero by continuity at λ=1. Equality on those three clocks is attainable by shifting the endpoint chord by half its discrepancy at the middle. This is a representation error with the body known. Testing a shared clock is different from attaching an arbitrary weight to each clock in training.

## 4. How much a product of means can lose

At a fixed posterior and a held rule, let P̄=E P_θ and V̄_h=E V_h^θ. For deterministic known b,

    V̄_h = b + P̄ V̄_{h−1} + E[(P_θ−P̄)(V_{h−1}^θ−V̄_{h−1})].                  (6)

A mean-transition evaluation drops the last term. The term vanishes for a forced response known to be the same under all posterior bodies. It need not vanish when averaging over unobserved commands at the same place. Neither its sign nor its size is fixed in general. A new physical draw of the unknown transition on every turn is a different model.

For one common down state and an unknown stay probability λ, the exact cost is c E T_h(λ). The error from using the mean λ is bounded for h≥3 by

    Var λ ≤ E T_h(λ)−T_h(E λ) ≤ binom(h,3) Var λ.                              (7)

Indeed T″_h(t)/2 increases from 1 to binom(h,3) on [0,1], and Taylor's first-order term averages to zero. Both constants are limiting sharp bounds near their respective endpoints. Given just a mean and a support interval, the exact upper cost is the chord of T_h on that interval evaluated at the mean. Convexity gives the bound and a distribution on the two endpoints attains it.

**Two sure bodies.** While down, in one body a command in a fixed set E recovers permanently, and in the other no command does. All commands outside E produce identical rows. Pay is identical in both as a function of state and command. The features down and down times 1_E are exact with separate coefficients per clock. Let u be p's mass on E and w the posterior probability of the second body. On a tape containing no such command the odds stay at birth, conditional on all issued commands. Then

    cost = c[w h+(1−w)T_h(1−u)],         mean-transition cost = c T_h(1−(1−w)u).

At w=.5, u=.05, h=1,000 these are approximately 510c and 40c. With independent behavior mass .0001 on E, the common record of 612 consecutive commands outside E has probability .9406. Conditional on the common record, the Bayes squared uncertainty in price is w(1−w)c²[h−T_h(1−u)]². An arbitrary single answer incurs at least half the gap in absolute error on one of the two bodies.

The obstruction also survives with the behavior equal to p. At u=1/n and h=n, n misses have probability (1−1/n)^n approaching 1/e. The two prices differ by c n(1−1/n)^n, asymptotic to cn/e. Thus one spell does not guarantee a small fractional error even with a correct feature span. With a deterministic behavior avoiding E the entire row laws coincide. If the future may leave all previously observed states, two sure bodies can instead match every observed transition and differ by the full c(h−1) after one more down turn.

## 5. A path bound for the actual places, with no common hazard

Consider an observable spell, starting predictably. Define C_i as the true expected remaining number of turns in it under p at the history before command i, counting the present turn. Set C_i=0 at exit or end. The transition can be nonstationary. In particular it may depend on all prior progress. For an expectation in a fixed body use that body's C. For a Bayesian statement use the posterior-predictive law with the memory updated by the row. These are different probability statements.

The duration satisfies C_i=1+E_p[C_{i+1}|history]. Let W_n be the product of conditional p to behavior command likelihood ratios for rows 1 through n. Include boundary atoms of clipped commands. Stop at the exit or end. Under behavior,

    M_n = W_n ∏_{i=1}^n (1+C_{i+1})/C_i                                      (8)

is a nonnegative martingale starting at one when p is dominated by behavior, and a supermartingale for the absolutely continuous part without that coverage. Indeed the conditional mean of each factor, including that row's command likelihood ratio, is one in the dominated case. No independence between successive places is required. The conditional response given a command must agree between the two comparisons.

For δ in (0,1), stop at the first crossing of 1/δ. The probability of ever crossing is at most δ. Factoring the product gives the simultaneous statement for every prefix n≥2 up to and including the exit,

    Σ_{i=2}^n log(1+1/C_i) ≤ log[C_1/(δ W_n(1+C_{n+1}))].                    (9)

A zero likelihood gives no bound. If C_1≤H, Jensen's inequality for the decreasing convex function log(1+1/x) yields

    mean_{2…n} C_i ≥ 1 / expm1(log[H/(δ W_n)]/(n−1)).                        (10)

Use this form when the denominator is positive. A nonpositive log with a nonempty prefix is already in the excluded event. With p equal to behavior, H=1,000 and δ=.05 the respective lower bounds at n=612 and 960 are 61.20 and 96.34 turns, up to rounding. At a constant loss rate 4.54 or 5.99 this is about 278 or 577. This prices the **visited** places and clocks. A different entry distribution or a longer clock needs another premise.

For general costs replace 1+C_{i+1} by cost_i+C_{i+1} and C by the expected cost to go. The ratio argument requires positive denominators and nonnegative numerators almost surely on the target support. Signed gains relative to a reference rate need not meet that condition. Duration itself always does. When down turns cost at least c in expectation and recovery does not compensate that loss, a duration lower bound translates into a pay lower bound by multiplication by c.

The choice of δ illustrates a confidence statement. It does not enter behavior. An onset selected as the longest after reading the tape requires accounting for all candidate starts, for instance allocating error probability over them. A target policy chosen after seeing the rows likewise needs control for selection. The product W may remove most of the evidence in a long off-policy spell. An honest forecast of duration at each history cannot be uniformly tiny on a long on-policy spell very often. A true value at just one early history can be small if a rare bad branch was then taken.

## 6. Sharp probability of a uniformly small price

Here is a sharp alternative to (10) for a fixed cap on the true durations. It does not posit a hazard law. For M≥1 write m=⌊M⌋. Let E_n be the event that the next n histories are in the spell, with true C_i≤M at all of them. There must be enough turns available. Then, starting in the spell under p,

    Pr_p(E_n) ≤ 1                                         if n≤m,
              ≤ (M−1)/m · (1−1/M)^(n−m−1)                if n>m.            (11)

For M=1 any n>1 has probability zero. For integer M the second expression becomes (1−1/M)^(n−M).

Proof. Let f_j(x) bound the chance of j such histories starting from a history with C=x in [1,M]. For j=1 take f_1=1. For 2≤j≤m+1 the ordinary mean bound on remaining duration gives f_j(x)=min(1,(x−1)/(j−1)). At j=m+1 this is linear on [1,M]. For subsequent j, the ratio f_{j−1}(y)/y is increasing on [1,M]. On a good child it is at most f_{j−1}(M)/M, and a bad child contributes zero. Since E_p C_next=x−1, it follows that f_j(x)=(x−1) f_{j−1}(M)/M is a valid bound. Substituting M proves (11).

It is attainable. For n≤m have exactly n down turns. For n>m start at mean duration M. At each of the first n−m−1 transitions the spell continues at duration M with probability 1−1/M and otherwise ends. Next it continues into exactly m certain turns with probability (M−1)/m. All the continuing states have duration at most M. A deterministic body with a uniform command under p can implement these transitions by thresholds at the stated ages. This exhibits a known law for the proof, with no search for a command.

For n=612 and c=4.54 a price ≤150 throughout means M=150/4.54 under the constant-cost premise. Its probability is below 1.88·10⁻⁸. For n=960 and c=5.99 the corresponding bound is below 2.84·10⁻¹⁷. These numbers refer to supplied constants, fixed p and a single specified start. They are not significance levels for medians on selected spells. For behavior rows one still has E_beh[W_{n−1} 1_{E_n}]≤Pr_p(E_n), because the event is decided before command n.

## 7. A changing policy and a falling recovery hazard

There is a different conversion from observed commands when we can justify a monotone response. Start the spell predictably. Let z_i be the true conditional probability of leaving on the command actually to be drawn by the behavior. On a no-exit prefix n the survival indicator divided by ∏_{i≤n}(1−z_i) is a nonnegative martingale, or a supermartingale when an exit is certain, with zero after exit. Thus with probability at least 1−δ all such prefixes satisfy

    Σ_{i≤n} −log(1−z_i) ≤ log(1/δ).                                          (12)

For Gaussian commands of the same covariance, let d_i be the whitened distance between the two means. Let q_i be the probability of exit at this same history under a target p. Then

    z_i ≥ Φ(Φ⁻¹(q_i)−d_i).                                                     (13)

Here Φ is the standard normal distribution function. Under target coordinates the behavior likelihood ratio is exp(d_i T−d_i²/2), with T a standard normal coordinate in the direction of shift. The lower tail T≤Φ⁻¹(q_i) has target mass q_i. On subtracting its indicator from the exit probability function, the integral against the constant likelihood ratio at that cutoff vanishes. The integral against the difference from that constant is nonnegative pointwise. Integration on the lower tail gives (13). Pulling an event back through clipping preserves the inequality. It also holds for randomized exits conditional on the actual command.

These inequalities use the actual behavior hazards only. Thus the second inequality can convert them simultaneously for different p, even if today's p was selected after these rows, when the counterfactual command laws and response kernels at the same histories are meaningful. This is a different statement from choosing p after observing the path in (8). For a Bayesian response law, q_i here integrates a proposed command law against the original predictive response kernel immediately before command i. Conditioning that kernel on a future choice of policy, or replacing it by a later posterior, invalidates the conversion.

Suppose for the particular p that every earlier q_i on this prefix is at least the present exit chance q, and that along every subsequent surviving continuation the hazard stays at most q. This is a premise on transitions at places and commands. A declining pooled rate of observed exits does not prove it. Substitute q for all q_i in (13) and use (12). If all shifts vanish, q≤u=1−δ^(1/n). The constant-hazard experiment attains the failure probability δ at this boundary. Then for a future comparison of h turns from here,

    T_h(1−u) ≤ C_now ≤ h.                                                      (14)

For example n=612 and δ=.05 give u=.004883 and C_now≥202.29 at h=900, if such a clock is available from this place. This does not give a guarantee at a new entry that has yet to survive the early, riskier steps. For unequal shifts d_i one can still give an explicit bound using their observed mean d̄,

    q ≤ Φ(Φ⁻¹(1−δ^(1/n))+d̄).                                                  (15)

Indeed (12)–(13) bound Σ_i −log Φ(d_i−Φ⁻¹(q)) from above by log(1/δ). The function −log Φ is convex. Its second derivative is [φ(x)/Φ(x)] [x+φ(x)/Φ(x)]>0, since xΦ(x)+φ(x) is the integral of (x−t)φ(t) over t≤x, using the standard normal density φ. Jensen's inequality and inversion prove (15). With very different past commands a long record can still leave today's chance largely unresolved.

## 8. What one body law changes

The conditional value and advantage have to share every consequence of the observed deterministic transitions. That requirement gives (1), and in a sufficiently expressive identified linear family the row solve is already exact. A body law adds something when a landing discloses several command responses at once or when it constrains how the unknown transition repeats in future pay. The two-body example shows precisely what remains free otherwise.

A test on a live tape would separate three questions. Is the fitted price compatible with the lengths actually lived under comparable commands? Can the features even express the clock profile? Can different laws produce the same rows and require different answers? Equations (9)–(11), (4)–(5), and the example following (7) address those questions separately.

[Finite arithmetic checks](AstraAllClocksChecks.mjs)
