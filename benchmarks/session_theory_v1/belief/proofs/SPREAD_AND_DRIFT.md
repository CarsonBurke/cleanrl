# What spread is worth when a slope moves

**Result.** For a scalar slope with independent additive Gaussian drift and a linear Gaussian read, there is one feedback for the variance of the departure,

    v(P) = (P/H²) / [1+√(1+(P/(Hs))²)].                                     (1)

P is the conditional slope variance before the row, H>0 the downward bend and s²>0 the innovation variance of the read. With a fixed squared departure and zero-mean sign, (1) attains the least long-run average loss for every constant drift variance q>0. With a Gaussian departure and the realized read entering the filter, its long-run loss is at most 11/8 of a lower bound for all such rules. The multiplier 11/8 is only a proof constant. For a known finite end the deterministic-exposure answer is (7) below. A moving learner needs a law for P. Formula (1) removes q from the command given P, not from the inference of P.

## 1. Scope of the calculation

The current unknown scalar g_t gives an interior quadratic payoff g_t u−H u²/2 up to a level. The command is its posterior mean divided by H plus a centered departure x_t of predictable variance v_t. Only the following likelihood informs the slope, conditional on the past and x_t,

    y_t=x_t g_t+ε_t,          g_{t+1}=g_t+ξ_t.

Take independent normal innovations with variances s² and q, an initially normal conditional belief, and an actuator innovation independent of the slope and observation error. Use a fixed level removal or a contrast that really has this likelihood. Assume that observing the rest of the row, including ordinary pay, supplies no extra information on g_t. Assume no motor clipping in this benchmark. The random drift of g_t and the attainable reference payoff are independent of the learner's choice. The unknown absolute pay level can therefore be removed when comparing expected pay. These assumptions give a tracking experiment. If a known intercept, changes of the mean, correlated errors or other observables teach the slope, this experiment may be a poor reduction of the real learner.

Let P_t=Var(g_t | information before t). The conditional cost relative to knowing the slope, and the exact variance write, are

    L_t = (P_t/H+H v_t)/2,          P_{t+1}=q+[1/P_t+x_t²/s²]⁻¹.               (2)

The first formula follows from completing the square. The second follows from the precision of the observed linear contrast. It uses the realized x_t². A random sign times √v_t buys deterministic exposure. A Gaussian command buys v_t Z_t². Since the inverse of a positive number is convex, substituting v_t for a random squared observation understates the expected remaining variance.

## 2. Why one half appears

In the continuous information model Ṗ=q−vP²/s², put I=1/P. Then İ=v/s²−q I² and, identically,

    ∫₀ᵀ (P/H+H v)/2 dt
    = Hs²(I_T−I₀)/2 + ∫₀ᵀ [P/H+Hs²q/P²]/2 dt.                              (3)

The first term is bounded below by −Hs² I₀/2. The integrand of the second term has its least value at P_c³=2H²s²q. Constant v=P_c/(2H²) reaches this equilibrium, as does the feedback v=P/(2H²). Thus the steady comparison is global in long-run average, including comparison to time-varying expenditures. The earlier anytime rule v=P/H² for a static scalar slope has ratio 2^(5/3)/3≈1.0583 in this exogenous drift limit.

At q=0, with no announced end, v=aP/H² yields cumulative continuous cost asymptotic to (1+a)s√T/√(2a). At a=1 the coefficient is √2. At a=1/2 it is 3/2. This comparison is against the known-end leading cost s√T of the static experiment. The two objectives, uniform performance on unknown prefixes and average loss with persistent drift, make different demands.

## 3. Exact discrete time and the command from P

Set C=Hs. Eliminate realized exposure in (2) by x_t²=s²[1/(P_{t+1}−q)−1/P_t]. For P₁>0 the exact sum of conditional estimation cost plus realized departure cost is

    Σ_{t=1}^T [P_t/H + H x_t²]/2
    = P₁/(2H) − Hs²/(2P₁) + Hs²/[2(P_{T+1}−q)] + Σ_{t=2}^T F(P_t),
    F(P) = [P/H + Hs²q/(P(P−q))]/2,        P>q.                            (4)

This is a path identity. In expectation x_t² can be replaced by v_t on the left. For q>0 a lower bound in average follows by dropping the nonnegative terminal term. Start the identity at t=2 if the initial precision is infinite or not integrable, since P₂≥q. Assume finite expected initial variance. The function 1/(P−q)−1/P is strictly convex. For q>0 the unique minimizer P_* satisfies

    1/(P_*−q)² − 1/P_*² = 1/C²,
    v_* = s²q/[P_*(P_*−q)] = (P_*/H²)(P_*−q)/(2P_*−q).                     (5)

No scalar root is needed for the command. Eliminating q in (5) gives (1) evaluated at P_*. At any P, using x²=v(P) changes precision before the next drift by

    [1/P + v(P)/s²]² = 1/P² + 1/C²,
    P⁺ = q+P/√(1+(P/C)²).                                                   (6)

The last map is increasing and a strict contraction on P≥q>0. It converges to P_*, where L(P_*)=[P_*/H+H v(P_*)]/2=F(P_*). Thus the lower bound is attained without specifying a settling time. At small P, v(P)∼P/(2H²). At large P, v(P) tends to s/H. The finite raw variance here follows from the observation law and positive bend. A motor box alone does not bound the maximizing raw Gaussian width, as pay equal to the square of a clipped zero-centered command shows.

## 4. The finite end

Continue to assume deterministic squared exposure with no motor constraint. Let l be the number of **later** uses after this row. Put x_*=P_*−q when q>0, and x_*=0 at q=0. For this section x denotes posterior variance immediately after observing the row, before adding drift. The optimum at l>0 is

    x=min{P, max(x_*, C/√l)},               v=s²(1/x−1/P).                    (7)

At l=0 use v=0. At P=0 the present row can add nothing and v=0. When q=0, (7) pays any useful exposure at once. Specifically, for N uses and initial variance P₁>0 the total purchased exposure is [(s/H)√(N−1)−s²/P₁]₊. Moving any positive part earlier keeps the cumulative departure price and reduces or preserves the uncertainty at all intermediate uses.

**Proof.** Write J_n(P) for the least remaining loss on n uses, J₀=0. Then

    J_{l+1}(P)=P/(2H)−Hs²/(2P)+min_{0<x≤P} F_l(x),
    F_l(x)=Hs²/(2x)+J_l(x+q).

F₀ decreases. For l≥1,

    F_l(x)= (x+q)/(2H)+Hs²q/[2x(x+q)] + min_{0<y≤x+q} F_{l−1}(y).

Each F_l is convex and continuously differentiable, since the last expression in the sum is convex and flattened to the right of its minimum if one exists. For q>0 put L=C²/x_*², so L>1 and C/√(L−1)=x_*+q. If l≥L, by induction x_*+q reaches the flat part of the last expression and F_l′(x_*)=0 by (5). If l≤L then C/√(l−1)−C/√l≥q, interpreting the first term as infinity for l=1. The difference grows as l falls. From x=C/√l all later optimal expenditures are zero by induction, giving F_l′(x)=−Hs²/(2x²)+l/(2H)=0 there. Differentiability includes the equality case. The branches agree. The second argument also covers q=0. This proves (7).

A single row remaining and many uses remaining can ask for different expenditure at the same memory. The clock cannot generally be discarded from a claim of exact optimality.

## 5. The Gaussian actuator, with actual exposure

Use (1) at the actual conditional P at each turn, then x=√v Z with fresh standard normal Z. Let

    r=11/8,             f(P)=P−P/√(1+(P/C)²),          f(P_*)=q.

For q>0, the long-run upper limit of expected average loss is at most r F(P_*). In particular this compares to the best possible rule with Gaussian commands, since (4) lower bounds even rules with less restricted exposure. This statement needs no assumption that the stochastic filter has a stationary distribution.

**Proof of the one-turn inequality.** Put a=√(1+(P/C)²)−1. Then P v(P)/s²=a. The conditional expected reduction of variance before drift is P(1−M) with

    M=E[1/(1+aZ²)] = ∫₀^∞ exp(−x−a x²/2) dx.

The integral follows by taking the Gaussian expectation of ∫₀^∞ exp(−x) cos(√a Zx) dx. For a>0 square the integral, pass to polar coordinates in the positive quadrant and use x+y≥√(x²+y²). This gives

    M² ≤ (π/2)∫₀^∞ u exp(−u−a u²/2) du = π(1−M)/(2a).

In particular M+(5/8)aM²≤1. Put z=1/√(1+(P/(rC))²) and y=(r−1+z)/r. Then y+(5/8)ay²≥1. To check it, multiply by the conjugate in a=√(1+(P/C)²)−1 and use √(r²−(r²−1)z²)≤r. It suffices that

    (5/8)r(1+z)(r−1+z)² − z(r+z) ≥ 0.

After multiplication by 4096 the left side is 3520z³+2064z²−2497z+495. Using z³≥z/3−2/27 leaves the positive quadratic 2064z²−3971z/3+6325/27 with negative discriminant. Thus M≤y and

    P(1−M) ≥ f(P/r).                                                        (8)

At P=0 this holds by continuity. The function f is convex and increasing. With ū_T=Σ E P_t/T, sum the expected variance recursion to get

    f(ū_T/r) ≤ q+E P₁/T.

It follows that limsup ū_T≤r P_*. The instantaneous loss L(P)=[P/H+Hv(P)]/2 is increasing and concave with L(0)=0. Indeed (H²v)′=1/[d(1+d)] where d=√(1+(P/C)²). Jensen now gives

    limsup (1/T) Σ E L(P_t) ≤ L(r P_*) ≤ r L(P_*) = r F(P_*).                (9)

This factor is a bound. The actuator uses (1) without any multiplier r.

**Transient.** The same inequalities give a finite transient without solving for the law of P. Denote J_t=E P_t, e_t=(J_t−rP_*)₊. For q=0 use P_*=0 here. The map u↦u+q−f(u/r) is increasing, and convexity with f(0)=0 gives f(x+y)≥f(x)+f(y) for x,y≥0. Consequently

    e_{t+1} ≤ e_t − f(e_t/r)
            ≤ e_t − e_t³/[2r(r²C²+e₁²)].

When e_t is positive this increases its inverse square by at least 1/[r(r²C²+e₁²)] or sends it to zero. By the slope of L at zero,

    Σ E L(P_t) ≤ rT L(P_*) + (3/(4H))[e₁+2√(r(r²C²+e₁²)(T−1))].             (10)

For q>0 a geometric bound e_t≤e₁[1−f′(P_*)/r]^{t−1} follows as well. The transient is real. An arbitrarily uncertain initial command can cost arbitrarily much even though its chosen variance is bounded.

**Static limit.** At q=0 and fixed 0<P₁<∞ the Gaussian version also has expected loss asymptotic to (3/2)s√T. Put I_t=C/P_t and b_t=√(1+I_t²)−I_t. Then

    I_{t+1}=I_t+b_t Z_t²,
    I_{t+1}²−I_t² = (1−b_t²) Z_t² + b_t² Z_t⁴.

Since b₁<1, the right side is at least (1−b₁²)Z_t². Thus I_t→∞, b_t→0, and the strong law applied to the second and fourth powers gives I_t²/t→1 almost surely by dropping an arbitrary finite prefix. Also t/I_t² has bounded expectation for t≥4 by comparison to t/[(1−b₁²) χ²_{t−1}], using E[1/χ²_m]=1/(m−2) for m>2. This gives uniform integrability of √t/I_t. As H²v(P_t)/P_t→1/2, we obtain √t E L(P_t)→3s/4, proving the stated asymptotic. A diffuse improper prior with infinite initial cost is outside the statement.

## 6. When the learner's own motion causes the drift

In the continuous model suppose the variance law on a supplied motion d_t is Ṗ=q(d_t)−vP²/s². Hold H,s fixed. Suppose this law and the other pay terms exhaust the effects of changes to the move. In particular, take q independent of P and v for this calculation. On a fixed path the cost of one infinitesimal increase in P_t is

    λ_t=∫_t^T exp(−∫_t^u 2P_l v_l/s² dl) du/(2H).

This follows by differentiating the variance flow. The marginal tracking costs of v and d are H/2−λP²/s² and λ∇q(d). At an unconstrained interior balance in v, λ=Hs²/(2P²). If q=q₀+d′A d and all remaining future pay effects are exactly g′d−d′K d/2, the local stationarity condition is

    (K+Hs² A/P²)d=g.                                                        (11)

For a constrained spread use the actual λ. At the end λ_T=0. A direct dependence of q on v adds λ∂q/∂v. Effects on subsequent means, at-risk places or attainable pay have to enter separately. If q is zero because the new slope is deterministically transported, movement alone is no evidence of this cost. For g(m)=θ−Hm and known H, the squared slope change H²d² comes with q=0.

**Two-turn failure of treating (11) as the whole answer.** A move d from zero changes a hidden slope to θ′=1/2+B d, B equally likely ±1 and fixed at birth. At the next place the command is u=d. Consider the two ordinary rewards

    r₁=θ′u−u²/2,                 r₂=−(θ′−u)²/2.

At the new place their difference is the action-independent level θ′²/2. Their slope laws, downward bends and tracking errors coincide, including q(d)=d². But E r₁=d/2−d²/2 while E r₂=−1/8+d/2−d². The respective maximizing displacements are 1/2 and 1/4. For the first reward the change in expected attainable pay cancels exactly the cost attributed to extra uncertainty. Hence pricing how fast a rule moves requires a statement about how the attainable level moves too.

## 7. Shared parameters, fixed misses and motor limits

Equation (2) is the special case of one scalar contrast. In a Gaussian linear law with prior covariance C₀ and raw observation y=Xθ+e with independent error covariance C_e, the fixed-design risk for a slope b′θ estimated by a centered linear read w′y is

    ‖b−X′w‖²_{C₀} + w′C_e w.

The optimal w=(X C₀ X′+C_e)⁺X C₀ b gives the posterior variance. With a correct conditional law this latter variance remains valid for adaptively obtained designs when the full observed history includes all causes of selection. The risk of an arbitrary fixed-design read need not have the same interpretation after selection. Under white noise and a completely free intercept the slope information is Σ(x_i−x̄)²/s². Further unknown levels require projection off their design. Looking at only the second term above makes a read w=0 look perfect.

**Later uses.** In a supplied exogenous sequence of places and observation designs, suppose the current scalar read is y=x b′θ+ε with variance s². At future use j let the slope be J_j θ and downward bend H_j positive definite. Let C_j⁻ be the covariance just before j, after all intervening reads, with the current read omitted. With independent Gaussian likelihoods and correctly updated means put

    p_j=b′C_j⁻b,            c_j=J_j C_j⁻b,           B_j=c_j′ H_j⁻¹ c_j.

Twice the expected loss saved by this one read over all following uses is

    Σ_{j>i} x² B_j/(s²+x²p_j).                                             (12)

Condition on all the other observations first, then insert the current read once. This gives (12) by the change in the covariance of each subsequent decision. Equivalently the sum is Σ(s²+x²p_j) ‖∂u_j/∂y‖²_{H_j}, where u_j is the later optimal command. Under a Gaussian departure x=√v Z, the derivative of (12) in v, averaged over Z, is Σ E[s² Z² B_j/(s²+v Z² p_j)²]. At zero the present cost is to be compared to Σ B_j/s². Other reads can displace the value of this one before it is put to use. A wide model needs these cross-responses, not a parameter count. In a fixed law the past determines current precision. It need not determine the number of future uses.

The intervening-read ordering fails when subsequent places or designs depend on the information obtained today. A derivative of a learning net can also reflect response to irrelevant variation. In those cases an exact retrospective comparison of actual pay is given in [What a change of spread buys through one write](AstraPayForSpread.md).

**Two smooth sure laws.** Let θ have variance P and U,V be independent N(0,s²), independent of θ and fixed at birth. A later turn cares about θ. The following two scalar landing laws on [−1,1] have identical one-row conditional laws N(xθ,s²) at every supplied x,

    Y_A=xθ+V,           Y_B=xθ+(x/2)U+√(1−x²/4)V.

Any two distinct readings of A identify θ exactly. Even all of B only reveal θ+U/2 and V, leaving variance P(s²/4)/(P+s²/4) under a Gaussian prior. To require θ to be the literal derivative at zero in both models, replace B by

    Y_B=xθ+U sin(π x³/(2a³))+V cos(π x³/(2a³)),         0<a≤1.

At ±a one learns just aθ+U and cannot reduce the remaining variance Ps²/(s²+a²P) by repeating those same commands. In A a single pair suffices. A fixed error function cannot be reduced to its one-turn size.

**Motor limits.** For pay m u−H u²/2, u∈[−1,1], the attained value F_H(m) is m²/(2H) when H>0 and |m|≤H, and |m|−H/2 otherwise. This includes H≤0. If a read shifts the posterior mean by an independent normal of variance Q, its expected gain on a later use is E F_H(m+√Q Z)−F_H(m). For Q>0 its derivative in Q is

    Pr(|m+√Q Z|<H)/(2H)        for H>0,
    φ(m/√Q)/√Q                 for H≤0,

with φ the standard normal density. The normal density obeys twice the variance derivative equal to the second spatial derivative. Integrate by parts twice against F_H. Its second derivative is the interior indicator divided by H or twice a point mass at zero. At |m|=H>0 the initial derivative is 1/(4H). Strictly beyond the face it is zero. With H≤0 and m=0 the gain itself is √(2Q/π).

The present price also changes. From mean u and actual clipped displacement d it is (Hu−m)E d+H E d²/2. At u=1, m>H>0 and clipped Gaussian width σ this becomes (m−H)σ/√(2π)+Hσ²/4 up to exponentially small terms. The first-order price can coexist with a vanishing marginal value of information. Neither (1) nor a reciprocal of the bend alone is a box theorem.
