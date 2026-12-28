# The scale fit when the command comes from a draw

The vote uses the command actually issued. A draw can be fresh, held, stale, or from an approximate memory. Section 1 prices all of these from the tape. Sections 2–3 give a stronger conclusion under a much stronger observation law. The companion AstraScoreVote.md asks how to get a reading from actual pay and landings.

## 1. One change to the vote bound

Use AstraScaleFit §§1–2. Before voting, x_t=(w_t,λ_t) is the current maximizer of the old score F. The controller may issue any a in [−1,1]. Set B=[J,−a], b=Bx_t. On a full vote with signed reading q̂ let G be the old full-square Gram including any initial ridge, and l=B(G+BᵀB)†Bᵀ. The maximum of the score increases by at most

    R = q̂² − (1−l)(q̂−b)² = l q̂² + (1−l)(2q̂ b−b²).                         (1)

Indeed, the old score at x_t+y is at most max F−yᵀGy by constrained optimality and convexity of old one-sided losses. Add q̂²−(q̂−b−By)² and complete the square over all y. Equality holds for unconstrained full squares. At a face with a q̂≥0, drop or add the hold penalty as before and set R=0. Adding a nonpositive score cannot raise the maximum, even though a new hold may now move the fit. A negative R on a full vote is possible.

For a comparator u put d=clip(Ju)−a. For readability take Ju feasible at the visits. Let Q_t be return after a forced command followed by this learning controller, q_t its slope at a, and suppose

    Q_t(a+d)−Q_t(a) ≤ q_t d − κ d²/2 + β_t.

For every η>0 from an empty fit,

    Σ [Q_t(a+d)−Q_t(a)+(κ−η)d²/2]
      ≤ Σ [R/(2η)+β_t+(q_t−q̂_t)d].                                            (2)

For several separate heads sum the coordinate terms and use one joint chord inequality with β_t counted once. Replace the scalar lower curvature by a diagonal lower bound for the full bend. Proof: testing the cumulative score at η(u,1) earns at least 2η q̂ d−η²d² each turn, also on an outward face since q̂ d≤0. Sum (1) and apply the chord inequality. Initial fit, raw overshoot, refresh and change of visit law retain exactly their charges in AstraScaleFit (4), (7), (8). When a comes from x_t itself, the extra signed term on full votes is nonpositive. Otherwise keep it, including its sign. This is a bound against a comparator on this learner's visits. A different life can visit different states.

All of (1)–(2) are pathwise. The last term in (2) has expectation zero for a preselected comparator if the read is unbiased conditional on the information fixing d, including the issued command and relevant private state. For example, a derivative averaged over the action distribution alone does not imply this. A delayed target must also be available before the prediction that uses its vote. Unfinished or revised votes require the timing account of (8).

**Noiseless exception.** If the reading at every issued act, including any that will be dropped, obeys q̂=B x* exactly for one fixed x* with positive scale, issue from any x satisfying all past full equations and choosing the indicated face when its scale is zero. On a mistaken command the new reading is nonzero and retained. Its row is independent of all earlier retained rows. Otherwise Bx=q̂, incompatible with the issuing rule, which gives Bx=0 inside and q̂ Bx≤0 on retained faces. Thus at most d_features+1 such mistakes occur. It suffices for a held draw to keep fitting the equations. Holding it after evidence contradicts it forfeits this argument.

## 2. What an inverse Gram means

For a single actuator suppose a fixed parameter θ=(w,λ) gives the actual conditional reading law

    q̂_t = B_t θ + ε_t,      ε_t | past, command, θ ∼ N(0,s²),     s>0.

All signed labels are used, the design is known before the error, and there is no unaccounted information about θ in the places or other observations. Let the prior be Gaussian with covariance s²G₀⁻¹, restricted to κ≤λ≤K, 0<κ≤K, treating known λ separately. Then the untruncated Gaussian update uses

    G_t = G₀ + Σ_{i<t} B_iᵀB_i,      G_t m_raw = G₀ m_raw,0 + Σ_{i<t} B_iᵀ q̂_i.

Restrict this Gaussian to the same interval for λ. The restricted mean generally differs from the constrained least-squares mode. Its covariance C_t satisfies C_t ≼ s²G_t⁻¹. To see this, regress w on λ in the untruncated Gaussian. Its independent residual is unchanged. For a standard normal restricted to [l,h] with mean m, integrating (x−m)x times its density gives variance 1−[(h−m)φ(h)−(l−m)φ(l)]/[Φ(h)−Φ(l)]≤1. This proves the matrix assertion.

If an outward observation's magnitude is discarded, its sign alone gives likelihood Φ(aBθ/s). Neither a zero vote nor the hold penalty is that likelihood. Conditional variance, error correlation and changing slopes require their own justification. Recomputing a label from the same raw data is no independent evidence. With unknown s, a residual estimate on kept votes alone does not supply this posterior. Even a Gaussian restricted only to λ>0 generally has infinite second moment for Jw/λ when it retains positive density and numerator variance at λ=0. The issued command remains bounded. Its cumulative probability at −1≤u<1 is just Pr(Jw−uλ≤0 | allowed λ), including the atom at −1.

## 3. What a genuine slope observation buys

Assume the local quadratic comparison itself is true at those visits,

    Q_θ(a) = S a−λa²/2 + constant,       S=Jw,       κ≤λ≤K.

These can be local scores. For a whole-life comparison to an informed controller by telescoping, use that controller's own continuation values with the indicated quadratic gaps. A stationary slope law for scores does not prove that stronger interpretation.

**Any command.** Given the current posterior mean m and covariance C of θ, and any command chosen using that history and private randomness, put B_a=[J,−a]. The posterior expected loss relative to A=clip(S/λ) is bounded by

    [B_a C B_aᵀ + dist(B_a m, N(a))²]/(2κ),                                    (3)

where N is the outward normal cone, {0} inside, [0,∞) at +1 and (−∞,0] at −1. The posterior must condition on all information used in issuing a. For any n in the cone, n(A−a)≤0. Complete the square in (B_a θ−n)(A−a)−κ(A−a)²/2, take expectations and project the mean. One can also put the distance to the cone inside the expectation for a tighter bound. For the mean rule clip(E S/E λ) the distance term in (3) vanishes. For a held draw it measures current disagreement, also on adaptively selected places.

**Fresh posterior command.** Take an independent copy of the entire θ given the pre-draw history and call its optimal act Ã. Write μ=E A, n=S−λA, v=Var A, V=Var(S−μλ). The true expected loss L from this draw satisfies

    r = Cov(S−μλ,A) = E[n(A−μ)] + E[λ(A−μ)²] ≥ κv,
    L = E[n(A−μ)] + E[λ(A−μ)²]/2 + E[λ]v/2
      ≤ r + (E[λ]−κ)v/2
      ≤ (κ+E[λ]) V/(2κ²) ≤ (κ+K) E[B_Ã C B_Ãᵀ]/(2κ²).                        (4)

The first inequality uses n(A−μ)≥0. The equality for L follows by expanding Q_θ(A)−Q_θ(Ã). Cauchy–Schwarz gives r²≤vV, hence v≤V/κ² and r≤V/κ. The last quadratic average equals V+v Var λ.

Under Section 2 with all signed labels and bounded J, h_t=B_t G_t⁻¹B_tᵀ is bounded above by some H. By the determinant lemma

    Σ h_t ≤ [H/log(1+H)] log det(G_{T+1} G₁⁻¹),

with ratio 1 at H=0 and G₁=G₀ before the first reading. Thus the expected sum of losses in (4) is at most the expected right side times (κ+K)s²/(2κ²), logarithmic at fixed dimension and fixed positive prior precision. Equation (3) gives the corresponding mean-command bound with s²/(2κ). This argument uses the posterior from all rows, distinct from the censored regression in Section 1.

**Holding.** For an exogenous stretch of features and length conditionally independent of the joint pair (true parameter, draw) given the history just before that draw, one starting sample still has the right marginal for (4) at each of these features using the starting posterior. Put

    M = G_start⁻¹ᐟ² (Σ_stretch B_tᵀ B_t) G_start⁻¹ᐟ².

The charge in (4) now uses s² E tr M. When every such M has largest eigenvalue at most H, tr M ≤ [H/log(1+H)] log det(I+M), so the determinant still telescopes. Repeated readings in one direction can give a large H. A single initial draw held forever with constant J and nonzero variation of the best command pays constant expected loss per turn. For steered places or a stop chosen by the readings, use (1) or (3). Conditional independence of the held sample and the unknown given the observations does not make the sample a fresh posterior replicate.

**Decision.** With known λ the observation q̂+λa=S+ε has the same law for every command at the place. When features and later opportunities are exogenous, command variation buys no additional information at all. For a posterior supported on interior optima (a separate identity since an unbounded Gaussian need not have that support), a fresh draw costs exactly twice the posterior-mean command in expectation. With λ unknown, at an interior mean command B_a/E λ is the derivative of the ratio evaluated at the posterior mean. The slope measurement there already reads the combination that moves the optimum to first order. A departure can also teach curvature. The inverse Gram alone cannot price what that will enable. The pay-innovation observation of HOW_MUCH_TO_VARY has a different design that vanishes at the mean.

**Checks.** AstraScaleDraw.lean proves the scalar envelope, the signed regret sum including the overshoot charge, and the last scalar variance inequality with stated premises. The observation model, moment identities, covariance bound and visit conditions are hand arguments.

## Repairs from the independent check

The mathematics holds. Numbers: `bamdp/draw_check.py`. Hold votes, several heads and steered features were not simulated.

**Which slope reading is honest.** The bound needs only E[(q_t − q̂_t)d_t | past] = 0. The slope of Q at the final command, after any noise and clip, qualifies. A slope averaged over the noise doesn't: for a quadratic it adds λ Var(a) per turn. Nor does a slope taken through the clip, which is zero on a face and loses inward evidence. A score read with Gaussian noise and no clip has zero expected error in (2) for a comparator fixed beforehand, if its baseline is the exact conditional mean of Q. It is not unbiased given the command, and a baseline error is charged once per turn.

**Noiseless d+1.** The draw must also have λ ≥ 0. A ridge fit doesn't satisfy past rows exactly and isn't covered.

**The logarithmic bound for fresh draws** needs one fixed (w, λ) for every place with λ in a known range above zero, a prior true of the world, Gaussian errors of known and equal size, and every signed label used, outward ones included. Dropping outward votes breaks the posterior: with a raw target of 1.5 the loss over 300, 1,000 and 3,000 turns went 8.3, 17.3, 43.7, against 4.1, 4.9, 5.9 with all labels. So the drop fit of Section 1 and the posterior of Section 2 can't share one memory.

**Held draws.** Stopping when det G has doubled is not allowed, because G contains the issued commands and so the stop depends on the draw. For steered places, or a stop chosen by readings or commands, use (1) or (3). A stop computed from exogenous features alone is allowed.

**What a draw costs.** With known λ and optima inside the box, a fresh draw costs exactly twice the posterior-mean command in expectation. With unknown λ the ratio can be smaller, and at faces it can be arbitrarily large. All of this assumes every signed label is used. If outward labels are dropped, the command changes what is learned.
