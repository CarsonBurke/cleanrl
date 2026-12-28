# Which lessons about a write transfer to a new memory?

All prices below are in total remaining pay. The life is finite. The latent body and its observation law stay fixed. Given the body and full physical state, the continuation law is determined by subsequent acts. Include any further hidden variables needed for this statement in the latent body. The value at a history is the value before issuing its command. The next history includes the actual posterior after observing the row. An optimal continuation is used unless a particular continuation is named. The comparisons describe supplied acts and laws. They do not require generating a body, fitting on a manufactured row, or finding an informative act.

Three questions differ.

* Does a critic for one place and memory price the next observation correctly?
* Can a price learned elsewhere be applied at this memory?
* Can the actor use a correct price if the act law starts near a local peak?

## 1. What the posterior identity buys

Keep the physical state x, horizon and feasible set of continuation rules fixed. A rule π specifies a command after each later history. It can keep learning. Hold the whole map fixed when changing the belief. Its expected pay under belief b is b·uπ, where uπ(θ) is its conditional pay in body θ. The Bayes value V(x,b) is the upper envelope of these linear functions. Assume bounded pay and attainment for ease of notation.

Suppose a row changes b to b⁺. For every fixed bounded f, E[b⁺·f]=b·f by iterated conditioning. In particular, for an optimal rule π_b before this signal,

    E V(x,b⁺) − V(x,b) = E[V(x,b⁺) − b⁺·uπ_b] ≥ 0.                         (1)

The right side is a loss avoided by using the signal. Repricing a fixed rule has zero mean. Comparing b⁺ with b at the *actual new place* requires care. If the row contains a landing X and further evidence, first condition on X and use b_X, the belief after the landing alone, in (1). This prices the extra evidence beyond X. Using the old b instead silently drops a term involving the dependence of uπ on X. If the entire row is determined by X, the extra evidence beyond X is worth exactly zero. X itself can still be very informative.

For a last decision with pay u′g−u′Ku/2 and fixed K>0, with no constraints on u, completing the square gives

    E V(b⁺) − V(b) = ½ tr K⁻¹ Cov(E[g | row])
                    = ½ tr K⁻¹ (Cov(g) − E Cov(g | row)).

K must be the same on both sides of the comparison. A fitted weight movement includes jitter unless it is truly a movement of the conditional mean being priced.

Neither the payoff vectors nor their association with the row follow from the martingale identity. A fair bit Y might equal a fair unknown sign θ or be independent. Every Y forecast agrees in the two laws. Both posteriors average back to their respective priors. Last pay θu−u²/2 makes the signal worth ½ and zero respectively. Any affine error in belief at a fixed place and time passes a test based only on the mean revision. These statements hold even if the internal martingale calculation is exact.

The Bellman test is stronger. With an honest law, V* and Q* the Bayes values, and a fixed system of forecasts for the parent and its possible written children,

    E[r + Vhat⁺ − Qhat | history, act]
      = E[Vhat⁺ − V*⁺ | history, act] − (Qhat − Q*).                          (2)

With Vhat the upper envelope, zero conditional error on all acts and histories and zero terminal value imply exactness by backward induction. Rows of a single rule usually check only part of this claim. Perfect consistency on them need not price an absent branch. A critic evaluated on the observed child can greatly reduce the noise of the target relative to raw pay to the end. Equation (2) states the additional premise on that child.

## 2. A local write and a local price

At a fixed physical place and time let m=(m₁,…,m_d) and let Δ_i V be the difference in value when piece i is changed between two specified contents, all other pieces held fixed. On a product of feasible memories,

    Δ_j Δ_i V = 0 for all i≠j and all changes
      iff V(x,m)=c(x)+Σ_i v_i(x,m_i).                                        (3)

One direction follows by cancellation. For the other, change the coordinates of a reference memory to their desired values in order. Each increment is unchanged if all other coordinates are restored to the reference values. The same proof works for one write alone. Its price depends only on a set of neighbours if the mixed differences with every omitted coordinate vanish. The rest of V can have arbitrary interactions.

For two backgrounds that differ in coordinates J, suppose a path of feasible single-coordinate changes joins them with the two endpoints of the questioned write feasible at every step. If the absolute mixed differences on this path are bounded by ε_ij per change, the two prices differ by at most Σ_{j in path} ε_ij, counting repeated changes. With no connecting path, a rectangle argument gives no transfer guarantee. A change in landing requires a further value difference between physical places.

### A sufficient condition on the body and the learner

Let the public state z include whatever describes an exogenous schedule of future uses. The currently active piece i is specified by z. Each piece holds its local physical state and a sufficient local memory. Remaining time is a further input. Assume the following equalities of conditional laws or of the corresponding expectations on the component values. They must hold under each feasible act imposed at the full history. Independence in the marginal distribution of the learner's chosen acts does not imply these equalities.

* The feasible acts, expected current pay, and law of (z⁺,m_i⁺) depend only on (z,m_i) and the supplied act.
* For each inactive j the law of (z⁺,m_j⁺) depends only on (z,m_j) and is independent of the act given them.
* The terminal value splits.

Then (3) holds at every time. If the next value splits, each inactive contribution E v_j(z⁺,m_j⁺) is independent of the decision. The active part is the optimal expected current pay plus its own next component. Hence the decomposition holds by induction. Correlated transitions are allowed. It is their conditional marginals that matter. Symmetry among pieces after accounting for the schedule lets them share a critic. Even two identical local beliefs can have different values when the laws of their future uses differ.

There is a slightly more general test. For all the component functions actually required by the induction, the conditional expected sum of current pay and next components may split into an act-dependent term of (z,m_i,act) and act-independent terms of the separate other pieces. This suffices even when the conditional marginal laws do not split for unrelated functions. The proof is the same.

Locally changing a parameter does not imply either premise. Even if two opportunities are independent, with one use left and their mean pays m₁,m₂, the choice value max(m₁,m₂) has mixed difference −1 on {0,1}². Steering towards a different future context can change the value of another piece without writing it.

### A hundred complementary observations

Let there be k independent fair hidden signs σ_i. One local row reveals its sign. A terminal decision u=±1 earns BuZ. With prior probability q, Z is the product of the signs. Otherwise Z is an independent fair sign. The complete law of any proper subset of readings together with Z is identical for all q. This remains true for adaptive reading orders that always leave at least one sign unread. Before Z is shown, conditional on the partial readings alone a missing sign is still independent and fair. The product is then fair, so the conditional distribution of Z is the same for all q.

Write b_i=1 if sign i has been read. Immediately before the terminal choice,

    V = Bq ∏_i b_i.

The k-fold difference in the read flags is Bq. No sum of terms each omitting at least one flag can represent it, since summing the k-fold differences of such terms gives zero. More locally, the last flag is worth Bq or zero depending on the earlier flags. Incomplete earlier cases can never reveal q if each has fresh signs and one terminal label, or if the entire tape shares a single fixed sign vector and Z and still misses a sign. Reusing the signs with two freshly generated terminal labels can change the conclusion. If the two selectors and substitute fair bits are independent then E[Z₁ Z₂]=q² even with no sign readings. Complementary observations on the same latent signs must instead be joined.

For an ordered stretch the progress and the running parity suffice when the tie is given. A long interaction can require very little storage. With certain completion, no other benefit and total incremental cost C, its value over the fallback is Bq−C. With random completion and no benefit on failure, replace Bq by the expected terminal gain times the completion indicator, E[1{complete} Bq], provided completion gives no further evidence about the link or Z. Include failures and recovery in C. The prior need only put this comparison on the right side of zero to settle entry. A correct one-step recursion propagates the terminal option through all k writes. It cannot create the missing relation to Z from an incomplete tape.

## 3. When a small learning is a reading of a large one

Let H_i include the entire past and the issued act before outcome i. Let S_i be a proposed summary, ℓ_i>0 a known unit of remaining pay, and B_i the conditional expected pay for the same act under a specified feasible comparator. To measure the extra value in (1), take a comparator that sees the landing but cannot condition its continuation on the extra signal. Whether the comparator can recover the observation by other means must be part of the definition.

The exact conditional-mean premise for a common price function is

    E[r_i+V*_{i+1}−B_i | H_i] = ℓ_i f(S_i).                                 (4)

Require it at the histories used to learn and those where the prediction is needed. This is necessary and sufficient for pricing each such history by that summary. For pricing only a particular population mean, equality of the corresponding averages suffices. Full exchangeability is stronger than necessary. One structural way to obtain (4) is a common conditional law of the *whole vector* of feasible posterior continuation contrasts after subtraction of a common level and scaling. A scalar uncertainty in the presently tried act does not imply that property.

Even (4) leaves f undetermined at a summary never represented unless some further relation ties it to represented summaries. Exact time left in a one-life summary is an obvious way this can happen. A bootstrap using hats contributes conditional bias E_i[Vhat⁺−V*⁺]−(Bhat_i−B_i). In particular, the change of realised pay before and after the write is generally not a label for (4).

Consider separate predictable uses sharing one f. For (5) condition on a fixed f if it is an unknown parameter. Write Y_i for a label with conditional mean ℓ_i f and conditional variance s_i²>0. When the errors are martingale differences in the reporting order, put

    I = Σ_i ℓ_i²/s_i².
    E[(Σ_i ℓ_i Y_i/s_i² − I f)²] = E I.                                     (5)

Expand the square. Earlier terms are known before the later difference. All cross terms have zero mean. This holds for a bounded stopping time under square integrability. A random I cannot be divided through the expectation. With conditionally Gaussian observations, predictable scales independent of the unknown parameter given the history, and no further likelihood for f in the selection design, these observations add precision I to a Gaussian prior on f. Overlapping later-pay labels and one common latent cause can violate the conditional-mean or martingale premise. A precisely paid small case with s_i proportional to ℓ_i can carry as much information as a large one. At fixed s_i the contribution falls quadratically in ℓ_i.

Selection by the past contributes no mean drift to the unnormalised sum in (5). When the missing history matters, take a reference distribution of histories at fixed S, normalised true conditional value U(H), and selection probability p(H). The selected mean differs from the reference mean by

    Cov(U,p | S) / E[p | S].

This follows by expanding E[Up | S]. If selection also uses the realised outcome, apply the identity to the realised label with the full selection variable. Keeping successes can raise the answer. Revisiting difficult failures can lower it. Neither selection nor averaging supplies evidence where the probability of representation is zero.

## 4. A tail can transfer even when the stakes differ

Suppose the conditional *mean* gain at the later decision relative to fallback is ℓ(X−t), where t is the earlier deficit in units of the change of the promise. The alternative can be retained if better. Let the law of X be shared for the comparisons in question. Define

    F(t) = E(X−t)₊,       F(t)−F(u) = ∫_t^u Pr(X>z) dz for t<u.

The identity follows by integrating the indicator of a positive excess. F is convex and 1-Lipschitz. Before the signal the expected value of the better alternative is ℓ(EX−t)₊. The value of the choice after the signal is ℓF(t). Their difference is the value of the information alone. If X is an unobserved terminal outcome, replace X here by its conditional mean at decision time. Otherwise the calculation overprices the choice.

No extrapolation in t is needed when a small and a large case have the same standardised deficit. Observing whole normalised outcomes may reveal more than observing average gains. For a shared rare Bernoulli event with probability p and N independent completed trials, a sample with zero successes gives the one-sided upper confidence limit 1−δ^(1/N) at confidence 1−δ. It gives no strictly positive distribution-free lower limit. This follows from the exact chance (1−p)^N. It does not apply to N repetitions of the same hidden bit.

### Equal laws for every small observation

Fix b≥1 and 0<p<1/(b+3). In each case X=0 with probability 1−p, else X=b+3+Y. In law I, Y=±1 equally. In law II, Y=±2 each with probability 1/8 and zero otherwise. X has identical first two moments. A row shows S=1{X>t}. The possible later pays are zero for the fallback, or a single binary outcome ±ℓC of conditional mean ℓ(X−t), where C=b+5. The hidden variables of each separate case can all be fixed in one body at birth. Each case can be used only once. Future cases use independent hidden variables conditional on the common law.

For t in [1,b] the initial mean favours fallback. Positive S has probability p and the conditional mean of the binary payoff is ℓ(b+3−t) on that branch. On the other branch X=0. The conditional means determine the complete conditional binary laws. Hence every small tape has the same distribution in the two laws, including for adaptive choices depending on previous small cases. Although the signal does not tell X itself, it tells the sign needed for retention. Its value is ℓF(t)=ℓp(b+3−t) in both.

At t=b+4 the value per unit scale is zero under I and p/8 under II. Entry must be decided and its incremental cost incurred before seeing the large-case signal. With scale L and incremental cost Lp/16 the signed entry values are −Lp/16 and +Lp/16. Whatever the learner does with the earlier tape, the probability of entering is the same in both laws. Its expected regret to a learner told the law is at least Lp/32 in one of them. All the small cases share the very same within-law tie to X. Their observations never distinguish the remaining tail. Uncensored observations of X would break this example.

## 5. Exactly which contrast can the observations identify?

This is a finite statement about information, not a proposal to enumerate bodies or plans. Let p be a distribution over a finite latent type, with the full probability simplex allowed. The known matrix K has rows for outcomes and columns for types. Kp gives the law of the available observation. Several supplied kinds of observations on independent new cases can be stacked as separate experiments. Include the constant row, already present in the span for a complete probability kernel. For one latent type shared over a life, the relevant K can instead be the joint kernel of the entire tape under the actual observation rule. A thousand component marginal laws do not necessarily specify that joint law.

For a fixed difference d of the type-conditional pay vectors of two rules, the signed price p′d is determined by Kp for all p precisely when d belongs to row(K). If d=K′w, then w′Kp is the price. Conversely let u be the component of d perpendicular to row(K). If u is nonzero, then Ku=0 and Σu_i=0. A small shift ±εu from any strictly interior p gives the same observation law and different prices.

This is identification from the *law* of the observations. To see the possible sampling cost, take one probability kernel and a supplied vector w with |d−K′w| at most η coordinatewise. If N independent cases with the same type distribution are observed, their mean w(outcome) has absolute bias at most η and standard deviation at most span(w)/(2√N). Acting on the wrong sign rather than the true sign of the price costs at most the absolute estimation error. Thus the expected cost of this single binary comparison is bounded by

    η + span(w)/(2√N).                                                        (6)

The variance bound follows by centring w at the midpoint of its range. The span may be large even if η is zero. A whole-tape kernel earns N=1 from one tape. This argument does not divide by the number of dependent turns.

**The conditional price needs more.** If the history of interest has type-likelihood vector b, let d now be the contrast of type-conditional continuation pays at that history, including its current state, memory and remaining opportunities. Then the conditional price is

    p′(b⊙d)/(p′b),       p′b>0.

When b is represented by the observations, the criterion concerns b⊙d. The price vector d alone may be insufficient. For example, if the row space is spanned by 1 and b=(0,½,1), take d=b−¾. The populations (0,1,0) and (½,0,½) give the same observation probabilities. Conditional on the event with likelihood b they give prices −¼ and +¼. More generally, if the ratio is nonconstant, both its numerator and denominator vectors must be represented. Differentiate the ratio along any null direction of K through two interior populations with different prices. Both directional derivatives must vanish, forcing both null products to vanish. If the ratio is constant no such condition on the denominator is needed.

**Allowing the future response to change.** For a finite decision tree the Bayes value before the next observation is continuous piecewise affine in p. So is a difference of two such values. Each feasible contingent policy has a fixed type-pay vector. On each open region with a particular pair of optimal continuations the slope is their vector difference, up to an additive constant vector on the simplex. For this unconditional price to be determined by Kp for all p, every slope on a full-dimensional affine region relative to the simplex must belong to row(K). Necessity follows by the same small null perturbation inside the region. Sufficiency follows by subdividing a line segment between populations with equal Kp. The price has zero slope along each subsegment. Use continuity on boundaries, or translate the segment into the interior and take the limit. This is a criterion for an exact *number*. A decision requires less. A shared sign of the comparison on each observationally indistinguishable set suffices.

No feature count is by itself a statement about K. Applying this argument requires a link from latent types to the observations. Known code fixes how an observation changes the memory. It does not specify that link.

## 6. A design matrix can suffice for one law and fail for another

With a correct Gaussian prior on the raw linear law and independent Gaussian measurement errors, a row y=x′θ+ε of known conditional variance s² adds xx′/s² to posterior precision and xy/s² to the corresponding information vector. Predictable selection of x does not alter the likelihood factor conditional on the past. With exact linear rows and prior covariance C₀, the posterior covariance instead is

    C₀^.5 (I−Proj_span{C₀^.5 x_i}) C₀^.5.

To prove this, whiten the prior coordinates. The observations reveal their projection onto the stated span and leave the independent orthogonal Gaussian component untouched. Duplicating an exact equation gives no new information. In both versions the raw observation law matters. An accumulated design of bootstrapped targets need not describe it.

For example, let stationary one-turn pay be x′β, with x_A=(1,0), x_B=(2,1), β Gaussian with mean (¼,−¼) and identity covariance. After observing exact pay −1 at A, β₁ is known and β₂ is unchanged. D=pay_B−pay_A has mean d=−1.25 and standard deviation 1. A gives no further news. B tells D. Its use now, followed by the better continuation, beats all A by

    d+(n−1)h,     h=E D₊=φ(1.25)−1.25 Pr(Z>1.25)≈.05059,

where Z is standard normal. This follows by integrating the Gaussian density on its positive part. A delay of k acts before the first B simply reduces n−1 to n−1−k. B pays in expectation with at least 26 turns left. An honest Bayes critic can prefer A with fewer turns even on a particular body where B pays more.

Here d and h suffice until B is tried, then D suffices. For the Gaussian law d and the variance determine h. In general they do not. Let D=−½+X with X=±1 equally, or X=±4 each with probability 1/32 and zero otherwise. The two D laws have the same mean and variance, with h=¼ or 3.5/32. At n=4 the entry values have opposite signs. A single prior can include a signal revealing which component law holds, with no movement in either of the first two moments of D. A recursively sufficient memory must be able to distinguish changes in relevant continuation comparisons even when fitted means and variances stand still.

## 7. A correct Bayes critic can still have a poor local peak

The examples in this section concern an act followed by the *optimal* Bayes continuation. No assumption about the local accuracy of a learner's critic is required. A trap for a slope-based actor does not show that the Bayes-optimal policy itself is trapped.

### An exact price all of whose upside is news

A fair hidden sign θ determines last pay θu−u²/2 for |u|≤1. The first command |a|≤1 costs .1a² and reveals a bit Y with Pr(Y=θ | θ,a)=(1+a²)/2. The posterior mean of θ is Ya². Completing the square gives

    Q₂(a)=−.1a²+a⁴/2.

All nonzero acts teach. More intense acts give a more informative experiment. Yet zero is a strict local maximum and either limit pays .4 more. Learning has increasing returns near zero. Replacing the sensor by Pr(Y=θ | θ,a)=(1+|a|)/2 makes the later value a²/2 instead. The prior and the terminal task are identical.

More generally with a quadratic last decision, let R(t) be the variance resolved in its mean slope in the inverse bend, where t=a². If the only effects are cost and the signal, the variable part of the value is R(t)/2−cost(t). Concavity of R and convexity of cost suffice to exclude a poor local peak in t and hence in a. A symmetric minimum at a=0 still has zero derivative if smooth. The condition is on the joint law of the row and what will be done with it, rather than on the width of the prior alone.

For even, absolutely continuous scalar Q on [−1,1] increasing then decreasing in |a|, averaging Q over clipped Gaussian commands preserves this form in |μ|. In precise terms define q(μ)=E Q(clip(μ+σZ)) for Z standard normal and σ>0. At μ>0 the derivative is

    q′(μ) = ∫₀¹ Q′(u) [φσ(u−μ)−φσ(u+μ)] du,

where φσ is the density of a centred normal of standard deviation σ. This follows by constant extension beyond the limits and integration by parts. For μ₂>μ₁>0 the ratio of the positive kernels at μ₂ and μ₁ is a positive constant times sinh(uμ₂/σ²)/sinh(uμ₁/σ²). This ratio increases with u, since x coth x increases for x>0. If the derivative integral is nonpositive at μ₁, multiplying the kernel by that ratio weights its negative side at least as heavily as its positive side relative to the ratio at the crossing. Thus it remains nonpositive at μ₂. The one-sign and constant cases are immediate. This excludes a lower isolated local maximum of the smoothed mean. An exactly centred actor can still have zero mean gradient.

### A proper posterior after a failure

In a single repeated place let the unknown paying threshold be uniform on (m,1) with m=.4. This is exactly the posterior from a uniform (0,1) birth after failures with largest issued magnitude .4. A supplied act a in [−1,1] pays 1{|a|≥θ}−.1a². Write V_n for the optimum with n turns to go and the given posterior. Let

    Q_n(a) = V_{n−1} − .1a² + J(a).

J contains the probability of success and the value of *both* outcomes, including learning on failure. For |a|≤m, J=0. Elsewhere

    Pr(θ≤|a|) ≤ J(a) ≤ 1.1.

The lower bound ignores the news. For the upper bound, an (n−1)-turn rule can imitate the first n−1 commands of the n-turn optimum, so V_n≤V_{n−1}+1. This uses the same place and belief at the start of each comparison and a time-homogeneous task with no additional terminal payoff. The ability to make the same observation tomorrow is already included in V_{n−1}. A large difference between a life that never tries and one that tries need not be the *marginal* price of trying now.

For a=clip(μ+.1Z), put c(μ)=E a². At μ=0 symmetry gives zero mean gradient. Differentiating the Gaussian density and using J=0 for |Z|≤4 gives

    q″(0) = −.1c″(0) + E[(Z²−1) J(a)]/.01
           ≤ −.1c″(0) + 2·1.1·4φ(4)/.01 < −.082.
    c″(0) = 2 Pr(|Z|<10) − 40φ(10).

Here φ is the standard normal density and ∫_b^∞ (z²−1)φ(z) dz=bφ(b). At μ=1 the payoff over V_{n−1} is at least .9−.1/(.6√(2π))>.833, by bounding the success shortfall by the mean negative excursion from 1 divided by .6. At μ=0 it is negative since the upper bound 1.1 Pr(|Z|>4) is below .1c(0). The claim holds at every remaining finite horizon. It is a local maximum in μ at fixed width. For positive freely varying width, ∂σ q=σ∂μμ q by Gaussian differentiation, so the width gradient at this point favours shrinking. It is not an interior stationary point in both variables. Zero mean and zero width together are a strict local maximum on the closed domain.

At birth with a uniform threshold on (0,1), J≥|a| already rules out the raw-act maximum at zero. This conclusion at birth does not persist at every written posterior. A calculation that prices successes but omits the changes of continuation after failure need not give the slope of the Bayes critic.

### Even full support at birth does not suffice

Instead let Pr(θ≤u)=u¹⁶ for 0≤u≤1. Every positive act magnitude can pay. For a supplied act with success probability p, a rule ignoring the signal can always follow the failure-branch continuation, defined arbitrarily on its null histories. It loses at most 1.1(n−1) on the success event compared with using the signal, and nothing on failure. Thus J≤[1+1.1(n−1)]p. At n≤100,000 and σ=.1,

    q″(0) ≤ −.1c″(0)+110000·σ¹⁴ E Z¹⁸ < −.162,

using E Z¹⁸=17!!=34,459,425. The expected J at μ=0 is at most 110000·σ¹⁶ E Z¹⁶ < .000023, before subtracting the cost. At μ=1 at least half the acts reach the limit, so the value exceeds V_{n−1} by at least .4. This is an exact matched prior with no gap in support. Its shape close to rest and the rate at which the signal changes the usable continuation are what matter.

## Scope

The factorisation and observation statements are conditions on supplied laws or on specified histories. No assertion here establishes that a HalfCheetah life satisfies them. A test on a small scale can reject a proposed tie on the support it actually visits. Passing the test does not establish the law of interactions and choices that were never represented there.
