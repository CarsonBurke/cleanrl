# A useful departure in a fixed analytic body

The unknowns here are weights of **one fixed response**. The agent sees each exact landing, receives a known function of that landing and the action, and has T turns. Nothing new is drawn after birth. Values are expected sums of received pay. Results are by hand. [AstraActLinks.md](AstraActLinks.md) separates single-action laws from the comparisons between actions. [AstraSmoothActLower.md](AstraSmoothActLower.md) gives the dimension obstruction without this strong form of transfer.

## 1. A polynomial controller with exact bounded loss

Take two independent unknown weights θ uniform on {−1,1} and u uniform on [−ε,ε]. Use ε=c=1/4. The observed position and pay from a command a∈[−1,1] are

    x′ = θ a^(3+j) + u a³,         pay = x′ − c a²,            j=2 or 4.

The response is a polynomial in the action and linear in the weights. The current position is observed but plays no further role. The zero habit gives no evidence and is a strict local maximum for every body. It is also the unique global maximizer of prior expected immediate pay. The best command told both weights is θ on every turn, paying 1−c+θu≥1/2. To check this put v=θa. For v≤0 the gain v^(3+j)+θu v³−c v² is nonpositive. For 0≤v≤1 its gap below the endpoint factors as

    (1−v)[1+v+...+v^(2+j) + θu(1+v+v²) − c(1+v)],

strictly positive for v<1.

**Theorem.** For T≥2 the unique optimal first magnitude is ε^(1/j). Both signs are optimal at birth. The next landing reveals the sign θ exactly, almost surely. Thereafter a=θ is optimal. The total Bayes loss to the informed agent is exactly

    1−c+c ε^(2/j).

Thus it is 13/16 for j=2 and 7/8 for j=4, independent of T. For T=1 zero is optimal.

**Proof.** A nonzero first stroke reveals y=x′/a³=u+θ a^j. If t=|a|^j/ε≤1, two uniform intervals overlap. On the overlap the sign remains fair and E[u|y]=y, so the next best expected immediate pay is zero, attained at zero since |y|≤ε. On the exclusive slices of total probability t the sign is known. The mean of θu there is ε(1−t). Hence the best possible sum of the first two expected pays is

    B_j(t) = −c ε^(2/j) t^(2/j) + t[1−c+ε(1−t)],             0≤t≤1.          (1)

At zero the same expression holds by direct evaluation. For t≥1 the two intervals separate and the two-turn sum is 1−c−c|a|², strictly decreasing with magnitude. On [0,1],

    B_j(1)−B_j(t)
       = (1−t)[1−c−εt] − c ε^(2/j)(1−t^(2/j))
       ≥ (1−t)[1−c−ε−c ε^(2/j)] > 0    for t<1.

Every turn after these two is worth at most the expected informed pay 1−c, however a policy trades the second pay against more evidence. At the indicated first magnitude every upper bound is met. This proves the theorem without assuming any prescribed learning phase. At the optimal first action one may use θ=sign(y), except on the null set y=0.

At j=4 with two moves left, (1) is −c a²+O(a⁴) near zero. Even the correct belief-dependent value has a strict suboptimal local maximum there. At j=2 its leading coefficient is positive, but the derivative at zero still vanishes. An exact optimum over commands and movement by a first derivative need not agree.

### What has to be read

For this known birth law no posterior covariance matrix is needed to execute the optimal trajectory. At birth the interval widths fix the magnitude. After the move only the sign matters. Any controller that cannot distinguish the two revealed signs, including through its current observation, cannot be optimal. If the sign is already present in an observation, no duplicate stored bit is required. After the cue vanishes from the physical state the sign, or an equivalent action-relevant distinction, must remain available. Mean-only *greed* fails. A mean coordinate plus a correct law for how that mean will move can be enough. These are different assertions.

Here the post-reading sign mean M is 0 or ±1. Put N=E[u|y]. The exact next optimal conditional gain is

    (1−c) M² + M N.

Consequently the two-turn value of the reading only needs the integral of this expression under its actual predictive law. At this prior it reduces to (1). A controller does not need to compute the density of every future state. It does need a reason that this one reading informs the best act at an untried point. The polynomial and the prior provide that reason.

The same moment formula for the next gain does not follow from the variance of the observed landing. For example replace u by an equal mixture of uniforms on the two intervals of half-width δ=ε/8 centered at ±q, where q²+δ²/3=ε²/3. Keep θ independent. Mean and covariance of the whole response function, and all joint moments through order three, agree. The endpoint proof still holds as q+δ<ε. For |a|^j≤δ the two bands do not cross, since q>2δ. Within each band the argument giving (1) applies with δ in place of ε and the common band center has zero average contribution on the revealed slices. For larger commands the second pay is bounded by 1−c. The optimal first magnitude is now δ^(1/j), strictly different. The distinct band supports are distinguishable from one-action laws. The stronger example in [AstraActLinks.md](AstraActLinks.md) preserves even those laws.

### What if noise or another body law is present?

The proof uses the exact normalized answer and the uniform widths. A perturbation in x′ is amplified by |a|^(−3) in y. If its absolute magnitude is bounded by η, disjoint sign supports are guaranteed when |a|^j > ε + η/|a|³. At a fixed radius r the sign mistake from simply reading sign(y) is at most

    min(1, (ε−r^j+η/r³)₊ /(2ε))

under the original uniform law. This concerns the sign decision only. It does not assert that the same first command remains optimal, or that observation errors can be ignored for an entire life. A small chance of retaining a wrong sign forever can cost order T times that chance. More generally, bounded perturbations of a deterministic map do not imply small total variation between exact observations.

## 2. A related family where even the response slopes vanish to all orders at rest

The dimension comparison in [AstraSmoothActLower.md](AstraSmoothActLower.md) keeps the same mean at every act while changing how a genuinely small reading constrains a distant optimum. In a direction hidden outside a narrow spherical cap, one first has to reach the cap. Even the Bayes controller can rationally wait at the known habit for an exponentially long horizon. In the variant with a shared exact projection at every small radius, d independent readings recover a d-dimensional hidden direction. The amplitude of that component can be arbitrarily small and flat to all orders at zero.

There is a distinction about existence. If arbitrarily small nonzero commands disclose a direction with the same exact fidelity, some optimal values in that variant are suprema and are not attained. A lower bound over policies applies in either case. The polynomial theorem above has an attained, finite optimum. No such limiting sequence of probes is needed.

## 3. What the result leaves unresolved

This is a one-state special case in the sense relevant to control. Actions choose physical landings but the preceding position does not restrict the next decision. There is no acquired ability to extrapolate an arbitrary long-term value from accurately predicting a single transition. The model ties all acts together through the same two coefficients and the reward is known globally. Also one can specify a fixed first command if the prior is known. The mathematical content is that its exact size and timing solve the sole return problem. It would be an extra assumption to transfer that command, the polynomial, the hidden sign, or the number of unknowns to a general agent.
