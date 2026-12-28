# How strong must a shared reading be?

**By hand.** One unit vector θ, uniform on the sphere in d ≥ 3 dimensions, is fixed for life. A command ‖a‖≤1 enters the useful cap if θ·a>τ, with τ=1/2. Write p=Pr{θ₁>τ} for the mass of a blind unit command. Thus p is of order (1−τ²)^((d−1)/2)/√d. Before contact all body readings except the shared ones have a known law independent of θ. This includes the bare quadratic in AstraSmoothActLower.md.

The shared part of the landing at turn t, after subtracting known terms, is

    Y_t = H_t θ + σ Z_t,              Z_t independent standard Gaussian vectors.

The m rows of H_t may depend on the whole past and current command. Each has norm at most S. Put

    B = m S²/σ²,              Q_n = Σ_{t≤n} ‖H_t‖_F²/σ² ≤ nB.

The sum of squares of all entries is denoted by ‖·‖_F². The body is fixed. The Gaussian innovations describe uncertainty in reading its landings. They need not describe deterministic numerical errors or a single fixed nuisance observed repeatedly.

There are three conclusions.

1. **Crossover at all strengths.** Let H be the first turn entering the cap. When the available rows can cover directions evenly as specified below, the optimal expected number of turns to contact is, up to absolute constant factors,

       N = max{1, d/m, (d/B) log(1+B/(d p))}.                                  (1)

   At B=0 the last term means 1/p. More generally the infimum of E min(H,T) has order min(N,T). The lower bound permits arbitrary adaptive choices and holds without any coverage assumption.
2. **Sharp threshold on ordinary horizons.** For subexponentially many commands, the relevant quantity is the fraction of the hidden direction recovered by all readable rows. With well-spread full-rank information the transition is at Q_n/d²=τ²/(1−τ²)=1/3, up to a vanishing relative uncertainty in the location of the transition. Below any fixed gap the probability of contact is exponentially small. Above a fixed gap an informed next command succeeds with probability tending to one. Rank restrictions change the threshold.
3. **When this makes a polynomial difference.** With polynomially many channels and a well-spread design, inverse-polynomial S/σ suffices for polynomial cost. In this regime (1) is of order max{1,d/m,d²σ²/(m S²)}. If B is smaller than every inverse polynomial, no polynomial number of adaptive commands suffices. If B=exp(−b d+o(d)) with b>0 and m polynomial, the exponential growth rate of the cost is min{b,−log(1−τ²)/2}. Partial information can still improve the cost near the blind limit.

The constructions below witness attainable bounds. They do not specify extra terms for an actor's objective. Only commands on the actual body produce readings.

## What coverage the upper bounds use

For any desired noise-weighted total precision Q, assume O(1+d/m+Q/B) turns suffice to obtain balanced coordinate measurements with

    Σ H_tᵀ H_t /σ² = (Q/d) I.

Larger precision can be discarded. Freely oriented rows of norm at most S satisfy this by assigning the same number of rows to each coordinate. Inversion yields an estimate θ+ξ with ξ distributed as N(0,(d/Q)I). This uses ordinary linear readout of the actual measurements.

A smooth example with m≤d uses the same scalar cap pay as the zero-sharing case of AstraSmoothActLower.md and m additional observed coordinates with means

    S h(‖a‖²) θ·(U_j a) / max_{0≤u≤1} [u h(u²)].

Here h is its smooth cutoff, positive only for 0<‖a‖<τ, and U_j are the first m cyclic coordinate shifts. Choosing the maximizing radius along a coordinate reads m consecutive coordinates at strength S. A whole pass costs at most ceil(d/m) turns. Redundant rows can be discarded. The weak coordinates vanish on all cap commands.

If S instead bounds the norm of the entire derivative matrix in Frobenius norm, use B=S²/σ². Merely listing more outputs does not create more squared sensitivity. With an operator norm bound, B≤min(m,d)S²/σ². Many copies of one direction can reduce noise in that direction without giving broad coverage.

## Adaptive lower bound for first contact

Consider the auxiliary transcript in which the cap part always returns its known no-hit response. Keep the shared channels and all their dependence on earlier readings. Couple the real and auxiliary transcripts with the same θ, innovations and controller randomness. They agree up to selection of the first command entering the cap. The event H≤n is therefore exactly the event that some command on the auxiliary transcript lies in the cap.

**Rank.** Even giving each linear reading without noise can only help. Sequentially complete all its row directions and each candidate command to an orthonormal frame, ignoring redundant directions. The hidden direction in the orthogonal complement of all disclosed coordinates remains uniform. With at most n(m+1) directions the expected squared norm explained is at most n(m+1)/d, by the conditional symmetry argument in AstraSmoothActLower.md. A hit requires this norm squared to exceed τ². Thus

    Pr(H≤n) ≤ n(m+1)/(d τ²).

**Strength.** Let W contain the entire auxiliary transcript and independent controller coins. The following bound is in natural units of information,

    I(θ,W) ≤ E Q_n / [2(d−2)].                                               (2)

To see it, for a realized transcript w let f_w be the likelihood of w given θ divided by its marginal likelihood. Its sphere average is one. For any smooth positive f of sphere average one,

    E_sphere f log f ≤ E_sphere [‖∇_sphere f‖²/f] / [2(d−2)].                (3)

Here is a direct derivation. Lift f to F(g)=f(g/‖g‖) for g standard Gaussian. The squared gradient gains the factor 1/‖g‖² of expectation 1/(d−2), independent of direction. The Gaussian entropy inequality with factor 1/2 follows by putting P_s F(g)=E F(e^(−s)g+√(1−e^(−2s))G) for an independent standard Gaussian G. Gaussian integration by parts gives

    −d/ds E[(P_s F) log(P_s F)] = E[‖∇P_s F‖²/(P_s F)].

Since ∇P_s F=e^(−s) P_s ∇F, Cauchy–Schwarz bounds the right side by e^(−2s) E[‖∇F‖²/F]. Integrate to infinity. At the origin the lift can be smoothed in a ball of radius η by blending with a positive constant. Its extra energy is O(η^(d−2)), which vanishes. This proves (3).

Apply (3) to f_w and integrate over w. Holding the transcript fixed when differentiating also fixes every chosen row. Before tangential projection the likelihood score is

    Σ H_tᵀ (Y_t−H_t θ)/σ².

The summands are conditionally centered given θ and previous readings. Their squared norm in expectation sums to E Q_n. Projection cannot increase it. This proves (2). The proof also applies to smooth nonlinear reading means with their actual Jacobians in the energy term. The subsequent sharp linear calculation uses linearity.

Under the product of the marginals of θ and W the command list is independent of θ. Its hit probability is at most n p by a union bound. Applying the relative entropy inequality to this one binary event, whose binary entropy is at most log 2, yields for n p<1

    Pr(H≤n) ≤ [n B/(2(d−2)) + log 2] / log(1/(n p)).                         (4)

For clarity put x=B/(d p), L=log(1+x). If n≤c(d/B)L, then n p≤c L/x≤c/√(1+x), using log(1+x)≤x/√(1+x). The numerator is at most (3c/2)L+log 2, the denominator at least L/2+log(1/c). A sufficiently small absolute c makes the probability at most 1/2. The rank bound proves the same for n≤c d/m. Together these imply the lower half of (1), including truncation. No independence of the commands from their own earlier landings was assumed.

## Why the logarithm is attainable

For L≤1 a blind random unit command has mean waiting time 1/p, already of the required order. For L≥c₀ d with a fixed small c₀>0 take Q=64d². The balanced estimate has E‖ξ‖²=1/64. With probability at least 3/4 it is within distance 1/4 of θ, so its normalized direction enters the cap. This costs O(N) turns. Independent repeats give a bounded expected number of attempts.

In the remaining range 1<L<c₀ d, choose a large absolute C, put c₀=1/(100C), and use

    Q=C d L,             κ=√Q/d < 1/10,              v=(θ+ξ)/‖θ+ξ‖.

With probability bounded below uniformly for every fixed θ,

    κ/2 ≤ α=θ·v ≤ 3κ/2.

Indeed the noise in the true direction has standard deviation 1/√(C L), and the norm of its perpendicular part is within a factor 1±1/10 of 1/κ with high probability by the variance of a sum of squared standard normals. These assertions hold together for sufficiently large C in the stated range.

Use actual unit commands of the form κv+√(1−κ²)U with U uniform on the sphere perpendicular to v. Conditional on the estimate and the true direction, a hit requires one perpendicular coordinate to exceed

    (τ−κα)/√[(1−κ²)(1−α²)].

The right side decreases on the indicated α range because its derivative has the sign of τα−κ. At α=κ/2 it equals √[(τ²−κ²/4)/(1−κ²/4)]. Comparing the two spherical cap integrals gives hit probability at least

    c₁ p (1−κ²/4)^(−(d−2)/2) ≥ c₁ p exp(d κ²/16).

For this comparison the thresholds lie in a fixed interval strictly inside (0,1). In dimension j their cap probabilities are within constant factors of (1−t²)^((j−1)/2)/√j, by integrating the spherical density on [t,t+(1−t)/j] for a lower bound and integrating s times the density divided by t for an upper bound.

Taking C sufficiently large makes the last probability at least c₁ p (1+x). Thus O(1+1/[p(1+x)]) additional actual commands give constant conditional success probability. This number is O(N), since 1/[p(1+x)]≤d/B. Repeating with independent measurement errors and directions gives expected first-contact time O(N), uniformly in θ. Detection of contact is unnecessary for this statement about the time of the first physical hit. The gain near the blind limit comes from a small tilt that enlarges the cap probability before the estimated direction would itself be good enough.

## A finite-sample price for one estimate

There is a short, nearly exact bound that avoids asymptotics and any list of commands. Let q=E Q_n and let μ be the conditional mean of θ given the auxiliary transcript. With arbitrary adaptive rows,

    E‖θ−μ‖² ≥ (d−1)² / [(d−1)²+q].

With balanced rows of total precision q the attainable mean-square error is at most d²/(d²+q). Indeed, for the balanced estimate θ+ξ above, multiply by q/(d²+q) and expand the squared error. Thus even compared with fully adaptive designs the two constants differ by a factor tending to one.

For the lower bound, write P_θ=I−θθᵀ and let L be the tangential likelihood score. At fixed transcript the mean vector is fixed and the spherical divergence of P_θ μ is −(d−1)θ·μ. Integrating by parts against the transcript likelihood, then averaging, yields

    (d−1) E[θ·μ] = E[(P_θ μ)·L].

Now A=E[θ·μ]=E‖μ‖², while E‖P_θ μ‖²≤A−A² by Jensen and E‖L‖²≤q by the score calculation in (2). Therefore (d−1)² A²≤q(A−A²). Rearrangement proves the bound since mean-square error equals 1−A. In particular every transcript-based unit-ball command has expected alignment at most √[q/((d−1)²+q)].

## Sharp threshold with a subexponential list

The next result keeps the whole spectrum. Let G=Σ H_tᵀH_t/σ² for the n auxiliary readings, with a pathwise bound tr G≤C d². Define

    J(G) = tr[G(dI+G)⁻¹]/d,           m₀=(dI+G)⁻¹ Σ H_tᵀY_t/σ².

For any list of exp(o(d)) unit-ball vectors chosen from the transcript, with probability tending to one,

    ‖m₀‖² = J(G)+o(1),       max_v |(θ−m₀)·v| = o(1).                         (5)

For each fixed positive tolerance the failure probability is exponentially small. The list can include all attempted commands and the normalized m₀. In particular, below J=τ² by a fixed gap no listed command hits except with exponentially small probability. Above it by a fixed gap the normalized estimate hits with probability tending to one. Equality is a transition region.

**Proof.** First give the hidden vector the auxiliary Gaussian prior g distributed as N(0,I/d). For each fixed transcript the rows in its likelihood are fixed, even when selected using past readings. Completing the square gives the exact conditional law N(m₀,D), D=(dI+G)⁻¹. Its largest eigenvalue is at most 1/d. Conditional normal tails and a union bound give the list assertion for g. Moreover

    ‖g‖²=1+o(1),           ‖g−m₀‖²=tr D+o(1),           m₀·(g−m₀)=o(1).

For the squared norms the centered exponential moment of λ(Z²−1) is exp(−sλ)/√(1−2sλ) at argument s. Multiplying over eigenvalues with maximum 1/d and sum of squares at most 1/d gives exponentially small tails at fixed tolerance. The first two bounds also put ‖m₀‖≤3 except on an exponentially rare event, so the last term follows from the same conditional normal bound. Expansion gives ‖m₀‖²=1−tr D+o(1)=J(G)+o(1).

To return to the exact sphere, condition the Gaussian radius on [1,1+1/d]. Its probability is of order 1/√d by the radial density. Replacing g by its direction in the list inner products changes them by at most 1/d. For any fixed radius s in this shell compare the joint laws of the unit direction, controller coins and transcript when the actual signal uses θ or sθ. The likelihood ratio of the first law to the second has second moment at most

    exp((s−1)² C d²) ≤ exp(C).

Indeed at each reading the conditional second-moment factor is exp((s−1)²‖H_t θ‖²/σ²). Dividing the squared likelihood ratio by their running product gives a mean-one martingale, and the product has the displayed pathwise bound. By Cauchy–Schwarz the unit-radius bad-event probability is at most exp(C/2) times the square root of its probability under radius s. Average over the shell and use the Gaussian estimate. The polynomial cost of conditioning and the square root preserve exponential decay. This proves (5) for genuinely adaptive readings.

**Consequences.** If rank G≤βd and tr G≤γd², concavity of λ/(d+λ) gives

    J(G) ≤ βγ/(β+γ).

Equality holds when precision is spread equally over βd orthogonal directions. Thus β must exceed τ² for a fixed margin, and the needed strength is γ>βτ²/(β−τ²). At full rank this is γ>1/3. For a freely chosen tight frame of nm rows with per-row norm S use β=min(1,nm/d), γ=nm S²/(σ²d²). At low strength the number of turns is proportional to d²σ²/(m S²), at high strength independent directions become the constraint. For unbounded γ the rank obstruction still follows directly by giving away exact projections. The visible squared norm concentrates at β, and a subexponential list cannot obtain a fixed extra alignment from a residual uniform direction in a subspace of proportional dimension.

## What the threshold buys in return

For the cap pay M[2ψ(θ·a)−‖a‖²] of AstraSmoothActLower.md, every miss costs at least M relative to the told command. Thus the first-contact lower bound also gives an order M min(T,N) lower bound on regret. The first command alone costs at least M in expectation when N is bounded. If the cap pay is read exactly in addition to noisy shared coordinates, a first hit permits exact recovery in at most d−1 further commands by local inversion. This gives an upper bound of order M min(T,N+d). The d term need not be sharp when many channels are strong.

If the cap pay is itself noisy, a physical hit need not be recognized, and that exact inversion is unavailable. A useful polynomial guarantee needs neither detection nor inversion. Spend n≥ceil(d/m) well-spread turns obtaining precision of order nB, then use the normalized estimate. Its squared direction error is at most four times the squared vector estimation error. On unit commands the cap loss is bounded by C M times the squared direction error because ψ is smooth and ψ(1)=1. This gives

    R_T ≤ C M [n + (T−n) d²/(nB)].

A fixed positive fraction of the told return is therefore attainable once T is a sufficiently large multiple of max{1,d/m,d²/B}. This last bound is an attainable comparison, not a sharp long-run noisy-pay regret law.

**Why the error law matters.** Only specifying covariance σ²I does not justify the Gaussian lower bound. With independent errors ±σ and row norms S<σ the observed signs identify the errors themselves, leaving exact readings after subtraction. Conversely a single fixed unknown offset need not average away under repeated commands. In applications the sensitivity has to refer to the shared component that can actually be separated from the other landing terms, with the appropriate conditional error law.
