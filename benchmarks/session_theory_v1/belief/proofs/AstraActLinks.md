# Identical forecasts for every command, opposite optimal moves

**Claim by hand.** Two priors on three weights of one analytic response have identical full forecast distributions at every command, identical covariances between all commands and identical mixed third moments. With two moves left every optimal first command is strictly positive under one prior and strictly negative under the other. For any prescribed finite order there is an example matching all moments to that order. No new noise or terrain arrives during the life.

The example concerns what has to transfer **across** acts. The active decision uses just one conditional mean at the next move, and in the two-prior family just the missing sign distinguishes the best first moves. No claim is made that a critic must carry an entire prior. Section 5 gives the loss in return units.

## 1. A body and two priors

Let Z=(Z₀,Z₁,Z₂) be fixed at birth in the closed Euclidean unit ball of dimension three. At command a∈[−1,1] the observed landing and pay are

    n(a) = (1,cos πa,sin πa)/√2,       X(a) = n(a)·Z,
    pay(a) = a^25 X(a) − c a²,         c=1/10.

The actuator and response are the same on each of the two turns. Let v=n(1)=n(−1), Θ=v·Z. Denote the uniform volume density by p₀=3/(4π) inside the ball, zero outside. For w∈R³ define

    L(w) = w₀²−w₁²−w₂²,         P(w)=L(w) w₀ w₂,
    G(z) = (1−|z|²)₊^5,         h(z)=P(∂)G(z).

Use p_δ=p₀+δh for small positive or negative δ. All derivatives of G through order four are continuous and supported on the closed ball. The perturbation h is bounded and integrates to zero. Thus both signs give positive densities on the interior for |δ| ‖h‖∞ < 3/(4π). This construction changes only the prior on the fixed weights. Normalizing h by its maximum is equivalent to rescaling δ.

For any polynomial in Z of degree at most three, four integrations by parts show its expectation is unchanged. For a smooth test function f, even without a degree bound,

    ∫ h(z) f(n(a)·z) dz = P(n(a)) ∫ G(z) f⁽⁴⁾(n(a)·z) dz = 0,

since L(n(a))=0. The same one-dimensional law holds for every a. In all cases it is g(y)=3(1−y²)/4 for |y|≤1. In particular the entire immediate-pay mean is −c a² and all covariances of any pair of landings agree. The single-action likelihood cannot discriminate between these priors, no matter which action is chosen at birth.

## 2. Exactly what the later decision uses

For any posterior after the first reading, write μ=E[Θ | reading]. The best remaining pay is

    max_{|b|≤1} E[pay(b) | reading] = (|μ|−c)₊.                            (1)

Indeed n is Lipschitz with constant π/√2. Writing t=|b|, the posterior mean of X(b) differs from μ by at most (π/√2)(1−t), by comparison with the nearer endpoint. Thus the gain is bounded by

    t^25 (|μ|+(π/√2)(1−t)) − ct² ≤ t^25(|μ|−c).

For the inequality use 1−t^23≥23t^23(1−t) and 23c>π/√2. Zero and the endpoint of the favorable sign attain the best bound. The comparison used the whole interval of commands.

The sole missing quantity for this last act is the conditional mean of Θ. Its distribution under a first command controls whether a later change is worth making. At the uniform prior and given X(a)=y, it equals q(a)y, where

    q(a) = v·n(a) = (1−cos πa)/2.

For the perturbed law, integrate by parts with the extra linear factor v·z. The term in which no derivative hits that factor vanishes, since P(n)=0. Exactly one derivative can hit it. Hence

    ∫ h(z) (v·z) f(n(a)·z) dz
       = k(a) ∫ G(z) f⁽³⁾(n(a)·z) dz,
    k(a) = ∇P(n(a))·v = (1+cos πa) sin πa / 2.                             (2)

The projection of G along any unit vector has density H(y)=π(1−y²)₊^6/6, by integrating over the perpendicular disc. Three scalar integrations by parts in (2) give the exact numerator of the posterior mean

    μ_δ(a,y) g(y) = q(a)y g(y) − δ k(a) H'''(y).                           (3)

The correction integrates to zero against every polynomial of degree ≤2. In particular a linear regression on the signed reading and its second power will not see it. The correction is bounded after division by g, since H''' vanishes to order three at ±1.

## 3. The best first action changes sign

Write F_δ(a) for the expected sum of both pays at first command a with the last decision optimized. Equations (1)–(3) give

    F_δ(a) = −ca² + ∫ (|q(a)y g(y)−δ k(a)H'''(y)|−c g(y))₊ dy.               (4)

This is a continuous function on the compact interval. It satisfies F_δ(−a)=F_{−δ}(a). At δ=0,

    F₀(1) ≥ E|Y|−2c = 3/8−.2 = .175,
    F₀(a) ≤ q(a) E|Y| = 3q(a)/8.

Thus every maximizer of F₀ has q≥7/15. No maximizing action is an endpoint since q′(1)=0 and F₀′(1)=−2c, with the opposite statement at −1. Zero is no maximizer either. The positive maximum set M is nonempty, compact and strictly inside (0,1).

The following expansion holds uniformly near both maximum sets.

    F_δ(a) = F₀(a) + δ J(a) + O(δ²),
    J(a) = −k(a) ∫_{|y|>c/q(a)} sign(y) H'''(y) dy
         = 2 k(a) H''(c/q(a)).                                            (5)

Indeed the correction to the conditional mean is uniformly O(|δ|). A change of linear branch in (1) is possible only in O(|δ|)-wide strips around qy=±c, of probability O(|δ|) there. The integrand error is O(|δ|) on those strips. Direct differentiation gives

    H''(y) = 2π (1−y²)^4 (11y²−1)        for |y|<1.

For a∈M, c/q(a)≤3/14<1/√11, so J(a)<0 everywhere on M. On −M it is positive. The sign is uniform on small neighborhoods by compactness. All maximizers at small |δ| lie in those neighborhoods by uniform convergence to F₀. For δ>0 every positive candidate in them loses to its reflection. For δ<0 the conclusion reverses. The inequality is strict, so tie-breaking cannot remove the distinction.

At rest a=0, q=k=0. The posterior changes but its mean of the useful endpoint stays zero. In a neighborhood of zero the magnitude of (3) divided by g stays below c, so F_δ(a)=−ca² there. The exact belief-dependent score itself has a strict bad local maximum.

## 4. Any prescribed moment order

For an integer j≥0 use

    P_j(w) = L(w) w₀^(2j+1) w₂,         G_j(z)=(1−|z|²)₊^(2j+5).

The differentiation order is 2j+4. All moments through order 2j+3 match and all one-action distributions still match. The multiplier in (2) is now 2^(−j) k(a), and the scalar derivative in (3) is H_j^(2j+3), where H_j(y)=π(1−y²)₊^(2j+6)/(2j+6). Consequently (5) uses H_j^(2j+2), which has a fixed nonzero sign in a neighborhood of y=0 by its binomial expansion. Pick a positive c sufficiently small that c/(1−16c/3) lies inside that neighborhood. The inequality for q on the maximizing set is now q≥1−16c/3. Choose any odd payoff exponent N with (N−2)c>π/√2 in place of 25. The endpoint comparison and strict interior maximizer proof apply unchanged. One can match any specified number of moments while reversing every optimal first sign.

This is a statement across a class of analytic response and payoff functions. It does not imply that any fixed number of readouts fails on every body. In this particular example (3) is a short exact read. For a Gaussian weight law and linear observation the entire conditional mean really is set by the covariance. These priors are outside that family.

## 5. How much does the missing link cost?

Let J_* = max_{a∈M} |J(a)|>0. Suppose the sign of δ=±ε occurs with equal probabilities and the first controller sees only the common summaries. Even grant it the correct sign and full posterior immediately after acting. The unavoidable **average** excess over the two informed Bayes values is

    [max F_ε + max F_{−ε}]/2 − max_a [F_ε(a)+F_{−ε}(a)]/2
          = ε J_* + o(ε).                                                  (6)

The same order and leading coefficient hold for minimax first-act loss with policy randomization allowed, by symmetry. To prove (6), apply (5) on the neighborhoods already established. For either informed optimum the derivative from ε>0 is J_* by compactness, using a convergent subsequence of optimizers for the upper bound and a fixed maximizer for the lower bound. For the common act the two linear terms cancel. A symmetric mixture of a common maximizer and its reflection attains the average bound under either prior. Randomization here describes a lower bound valid even if the learner has extra coins. The optimal informed comparison needs no added randomness.

Declining to grant the missing link after observing y does not increase the leading average cost. At a maximizer of F₀ the terminal decision using q(a)y instead of (3) loses only O(ε²), by the same small-strip argument. The linear loss comes from the **first** decision between two initially tied optimal signs. For a single nondegenerate optimum with a quadratic gap and a small Lipschitz perturbation of its score, this effect is second order. Specifically, suppose Q₀(a₀)−Q₀(a)≥κ|a−a₀|²/2 and Lip(Q_ε−Q₀)≤Lε. Then the loss from a₀ is at most L²ε²/(2κ), by maximizing Lεu−κu²/2 over u≥0. For a finite comparison with a nominal best-to-runner-up gap Δ and uniform error ≤ε, only Δ≤2ε can lead to an error, and the loss is ≤2ε. If a distribution of decisions has Pr(Δ≤t)≤C t^β, the mean loss is ≤C(2ε)^(1+β). There is no distribution-free notion of a typical gap.

A broader stability statement avoids using the length of the life when possible. For any policy π in a common feasible class let L_π(z) be its nonnegative loss relative to the informed controller for the fixed body z. Assume all observation and pay mechanisms agree conditional on z. If an approximate prior q and true prior p satisfy

    1−η ≤ dp/dq ≤ 1+η       q-almost surely,       0≤η<1,

then a q-optimal policy has expected loss under p at most (1+η)/(1−η) times the p-optimal loss. This follows by multiplying the nonnegative losses by the likelihood ratio and using optimality under q. Thus the additional expected loss is at most 2η/(1−η) times the p-Bayes cost of ignorance, which may stay bounded through a very long life. If only TV distance η is available, pay per turn has range B, and the life has T turns, the universal policy comparison instead gives 2BTη by evaluating both policies under both priors. A small error in the deterministic landing map need not give small TV between exact observations. These are separate assumptions.

## 6. What the proof buys a learner

For the two-turn example the required comparison is precisely (4), or its difference from a reference action. The value of an unseen action is obtained from the joint weight law and the known immediate pay. No learned value at an unseen landing has been assumed. For a general body those ingredients are a modeling assumption or have to be learned from suitable earlier experience. A fitted scalar for the variance of each act cannot guarantee this comparison, even if all those fits are perfect. A useful positive case and its exact loss appear in [AstraFixedStroke.md](AstraFixedStroke.md). The cost of weaker sharing in higher dimension is treated separately in [AstraSmoothActLower.md](AstraSmoothActLower.md).
