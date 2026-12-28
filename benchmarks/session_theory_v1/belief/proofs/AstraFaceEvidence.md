# Which slope readings should vote at a clipped action?

**By hand.** A noisy slope pointing inward can be the only kind of reading a writer keeps at a correct upper limit. The resulting error persists even if the original slope estimates are unbiased. One remedy is to decide whether a face will vote **before** seeing its current slope. Past readings supply the sign. The new reading updates the sign evidence even when it has no vote in the action fit.

For the two scalar feature strengths 1 and 1/2, both wanting 1.5, the rule below makes only finitely many mistakes in expectation under conditionally sub-Gaussian noise. A separate comparison covers changing features and gives an explicit cost for predicting the face direction incorrectly.

## One slope reading per turn

At each turn the feature column J and the past are available before the slope reading q. Write μ for the conditional mean of q given everything known just before that reading, including the issued act a. Assume E[q² | past,J,a]≤K, using the same full conditioning throughout. Assume the feature and any private choices used for this turn's vote are also fixed before q.

The fit is x=(w,λ) with λ≥0. Start at zero. Issue

    a = clip(Jᵀw/λ, −1, 1)       if λ>0,
        sign(Jᵀw)                if λ=0, with sign(0)=0.

Put B=(J,−a) as a column and b=Bᵀx. Thus b=0 at an interior act and a b≥0 on a face. These identities include λ=0.

Maintain a signed sum S for each exact face group (J,a), initially zero. At an interior act always vote. At a face vote if the **previous** S≤0. After reading q do both of the following as applicable.

* For a vote add BBᵀ to G and qB to h, starting both at zero.
* At a face add a q to its S whether or not there was a vote.

Use the minimum Euclidean norm minimizer of xᵀGx−2hᵀx subject to λ≥0 for the next act. This is ordinary constrained least squares on the votes. One can solve first without the constraint and, if the minimum norm solution has negative λ, solve on λ=0. The variables G and h summarize the action fit. Each face group needs just one more scalar.

Multiplying all readings by the same positive number scales every S and x by that number and leaves the acts and votes unchanged. This statement uses the exact zero convention and exact minimum norm fit. An absolute numerical tolerance on the pay-scaled quantities need not share this property. K and the noise and curvature constants below are proof parameters. They are never used to select an act or a vote.

### Why the order matters

On a face put y=a q, d=a b. Dropping every outward reading gives the signed sum increment y 1{y≤0}. Even at a correct face with E y>0 its expectation is strictly negative whenever P(y<0)>0. For instance y equal to 1.5 or −0.5 with equal probabilities has mean 0.5 and retained increment of mean −0.25.

Making the positive readings one-sided in the fit changes the issue. If y>0 incurs half the squared positive part of y−d and y≤0 incurs the ordinary half square, the derivative at d≥0 has mean

    E[(d−y)(1{y≤0}+1{y>d})].

It is correct at zero. At large d, any fixed probability of an inward reading still charges a term growing linearly in the fitted outward margin. There is no general single-reading unbiased transform for min(E y,0). Point masses would force its expected output at each input y to be min(y,0), which fails for a fair mixture of ±1.

For the proposed rule the vote indicator I is already known when q arrives. Thus E[I q | past,J,a]=I μ. This removes selection on the current error. It leaves a distinct question about the accuracy of the earlier sign evidence.

## A least-squares comparison that tolerates missed votes

For an added row define its leverage using the Gram matrix **including** that row,

    ℓ = Bᵀ(G+BBᵀ)†B,

where G was the previous matrix and † is the pseudoinverse. This number is known before q and lies in [0,1]. Indeed evaluating G+BBᵀ≥BBᵀ on (G+BBᵀ)†B gives ℓ≥ℓ².

Let L be the previous minimum sum of squared residuals. At the old minimizer x any feasible change Δ increases that sum by at least ΔᵀGΔ, by first-order optimality on the half-space. Consequently the increase of L from a vote is at least

    min over all Δ of ΔᵀGΔ + (q−b−BᵀΔ)² = (1−ℓ)(q−b)².

The equality follows by completing the square, since B lies in the range of G+BBᵀ. For any fixed feasible comparison vector x₀ put p=Bᵀx₀ on each turn. Summation and evaluation of the final fit at x₀ give the pathwise inequality

    Σ_votes [(1−ℓ)(q−b)² − (q−p)²] ≤ 0.                              (1)

The conditional mean of each summand, before the reading, is

    2μp−p² − ℓ E[q² | past,J,a] + (1−ℓ)(b²−2μb).                      (2)

All uses below are over a finite prefix first. Integrability of the weighted fitted residuals follows from (1) with x₀=0. No bound on the unscaled fitted weights is needed.

### Comparison with feasible linear actions

Suppose the conditional score Q on [−1,1] satisfies at the issued act

    Q(v)−Q(a) ≤ μ(v−a) − κ(v−a)²/2,       κ>0.

For a fixed z with Jᵀz in [−1,1] at every visit let Reg be the sum of Q(Jᵀz)−Q(a) on the actual histories. Use x₀=(κz,κ) in (1). Then p=κ(Jᵀz−a), and 2μp−p² dominates 2κ times the score difference.

Call a face decision wrong if it adds a vote with aμ>0 or skips one with aμ<0. At an interior vote b=0. On a correctly included face μb≤0. On a wrongly included face b²−2μb≥−μ². At a correctly skipped face the comparison act cannot improve the score since aμ≥0. At a wrongly skipped face 2μp−p²≤μ². Thus for any predictable rule that always votes in the interior,

    2κ E Reg ≤ K E Σ_votes ℓ + E Σ_faces μ² 1{wrong}.                   (3)

This is a comparison at the visited histories. It does not value the different history another policy might have generated. Nor can one substitute clip(Jᵀz) for Jᵀz in this proof, since the same linear comparison vector must give p on every row.

## How much can the sign evidence cost?

### Repeated faces

Assume that the conditional slope mean on a particular face group is the same number μ on every visit and that ξ=q−μ is conditionally σ-sub-Gaussian. In full, E[exp(tξ) | past,J,a]≤exp(t²σ²/2) for every real t and some σ>0. Visits can be selected adaptively.

If μ≠0, the probability that visit n occurs and its vote decision is wrong is at most

    exp(−(n−1)μ²/(2σ²)).

Indeed a mistake requires the sum of signed errors on the first n−1 visits to oppose the drift by at least (n−1)|μ|. Multiply the conditional exponential bounds only on visits, using tilt −sign(aμ)|μ|/σ² for the signed errors aξ. The resulting exponential of the tilted sum minus its variance allowance is a nonnegative supermartingale starting at one. Stop at visit n−1 or the finite horizon, whichever comes first. On the indicated deviation at visit n−1 its value is at least exp((n−1)μ²/(2σ²)). The bound for n=1 is simply one. This argument never conditions on a future visit occurring.

Summing over n bounds the entire expected charge from this group in (3) by

    μ²/[1−exp(−μ²/(2σ²))] ≤ μ²+2σ².

At μ=0 the charge is zero. No positive lower bound on the normal is needed for this cost estimate. For a bound on the **count** of errors, a fixed direction with |μ|≥m>0 on every visit suffices even if the magnitude varies. The same stopped argument uses m in place of |μ|.

### A learned prediction for changing features

When exact faces rarely recur, let ψ be any feature column known before the reading on each face. Use ordinary least squares, initially zero, to predict μ̂ from ψ and **all previous face readings**. Vote on the face if aμ̂≤0. Always add the new face reading to the predictor after deciding the vote. Taking a separate indicator coordinate for each (J,a) gives the previous signed-sum rule because a positive count does not change the sign of a mean.

Write H for the predictor's old Gram matrix and r=ψᵀ(H+ψψᵀ)†ψ. For this unrestricted least squares fit the increment of its minimum squared error is exactly (1−r)(q−μ̂)² by the same square completion. Compare to any fixed coefficient θ and take conditional expectations. The noise variance terms cancel except for the part weighted by r, giving

    E Σ_faces (1−r)(μ−μ̂)²
      ≤ E Σ_faces (μ−ψᵀθ)² + E Σ_faces r Var(q | past,J,a).

At a wrong decision |μ−μ̂|≥|μ|. Hence μ² 1{wrong}≤(1−r)(μ−μ̂)²+rμ². Substitution into (3) yields

    2κ E Reg ≤ K E[Σ_votes ℓ + Σ_faces r] + E Σ_faces (μ−ψᵀθ)².         (4)

This allows conditional means to change. The residual term shows exactly where inadequate features can defeat the sign prediction. Leverage terms must also be controlled. Even bounded features can keep revealing new directions, and an almost singular early span can have a large cost.

## Finite expected mistakes for strengths 1 and 1/2

Let J=j be either 1 or 1/2 in any predictable order. On every turn suppose

    Q(a) = −κ(a−1.5)²/2 + an action-independent constant,
    q = κ(1.5−a) + ξ,

where κ>0 and ξ has the conditional sub-Gaussian bound above. Use the signed sums on exact faces. Both strengths want the same upper face. A shared weight of 2 attains it after clipping, while no shared linear weight gives 1 at both strengths. This is why (3) alone would leave the example open.

**Claim.** The expected number of turns with a<1 over the entire life is finite. In particular so is the expected cumulative loss against the best clipped weight, since each such turn costs at most 3κ.

For a finite horizon let N count votes with a<1, C votes with a=1, and D skipped readings with a<1. Every reading counted by C or D has a wrong face decision. The four possible face groups have |μ|≥κ/2 with constant sign. Therefore

    E(C+D) ≤ 4/[1−exp(−κ²/(8σ²))].

We still have to bound N. In (1) use x₀=(κ/4,0), just a comparison point in the slope fit. Its predictions satisfy κ/8≤p=jκ/4≤κ/4. On a mistaken act b≤0 because the act is interior or on the lower face. Since μ≥κ/2, (2) is at least

    κp−p²−Kℓ ≥ 7κ²/64−Kℓ.

On a correct act that voted, discard the nonnegative first square in (1) to bound its expected summand below by −2K−κ²/8. We obtain

    (7κ²/64) E N ≤ K E Σ_votes ℓ + (2K+κ²/8) E C.                     (5)

The particular comparison point in this proof is never used by the fit.

### Controlling leverage with the actual initialization

Let M=N+C be the number of votes. For M≥1 we have the deterministic bound

    Σ_votes ℓ ≤ 2+log(4M²).                                          (6)

The first act is zero and votes with j₁²≥1/4. Until the first nonzero act, all rows are (j,0) and the minimum norm fit has λ=0. Writing g for the accumulated sum of j², this part contributes at most 1+log(g/j₁²). The first leverage is one. Subsequent terms are (g_new−g_old)/g_new≤log(g_new/g_old).

If there is a first nonzero act, it has |a|=1 because λ is still zero. It votes because the face has no evidence yet. Its leverage is one and the new two-dimensional Gram determinant is g, where g was computed just before this vote. For each later vote the determinant ratio is 1+BᵀG⁻¹B and ℓ=1−1/(1+BᵀG⁻¹B), which is at most the logarithm of that ratio. The remaining contribution is therefore at most log(det G_final/g). Each row has squared norm at most two. The final determinant is at most (trace G_final/2)²≤M². Combining the bounds proves (6), including the case with only zero acts.

Apply Jensen to (6) in (5), using log(1+E N+E C) as an upper bound for E log M. The result bounds E N by a fixed constant plus a fixed multiple of log(1+E N), since E C is uniformly bounded. The linear left side must eventually exceed this logarithmic bound. Thus E N is bounded uniformly in the horizon. Monotone convergence applied to N+D proves the claim. No lower bound on the frequency of either strength was used.

## Which part extends to other faces?

Suppose there are finitely many possible feature columns J. For each there is a desired face s_J in {−1,1} and the conditional mean satisfies s_J μ≥m>0 for **every** issued act. Suppose also there is one vector w₀ with s_J Jᵀw₀>0 for all these columns. Keep the same moment and noise assumptions. Then the signed-sum rule makes only finitely many mistakes almost surely.

To see this, scale w₀ by a positive constant for the proof so that p=Bᵀ(w₀,0) satisfies 0<s_J p≤m/2. Its smallest absolute value is positive. On every mistaken act s_J b≤0. Consequently 2μp−p² is uniformly positive and b²−2μb≥0. The same argument as (5) applies with new constants. Again C and D have finite expected total count by the face-group bound.

For clarity, the deterministic bound (6) need not hold with the same constants. Let d be the dimension of B. On each infinite sequence, the span of the voting rows reaches its final rank after finitely many rank increases. On that fixed span, determinant telescoping from the last increase and the bounded row norms give

    Σ_votes ℓ ≤ L + d log(1+M)

simultaneously for all prefixes with a finite, possibly random L. This follows by bounding the final determinant on the span by a constant times (1+M)^d and absorbing the first determinant and the finite prefix into L. The zero-rank case is immediate.

For each positive integer j stop before the first vote that would violate this bound with L replaced by j. That decision is predictable because the new leverage and vote status are known before q. On this stopped sequence (5) and Jensen give finite expected mistakes with constants depending on j. Almost surely some integer j never stops the sequence, so the countable collection of stopped results proves almost sure finiteness. An integrable bound on L would also give finite expected mistakes directly.

The strict direction and shared separating vector are substantial assumptions. The proof does not cover conflicting desires attached to one feature, an interior optimum, or a normal that vanishes at the desired face. In those settings (3) and (4) still identify the charges for their stated linear comparisons. They require conditional calibration of the slope reading. A systematic error in that reading can survive indefinitely even when its sign is predicted perfectly.

## Limits, from the independent check

The claim holds. The finite count needs a few exact faces that keep recurring, each with a slope of fixed sign and bounded away from zero. The cost bound for a repeated face also needs the same mean slope at every visit. With other joints moving and the learner still writing, neither is automatic. If faces rarely recur, each new one can cost up to μ²+2σ², and only the comparison in AstraScaleFit.md applies. "Previsible" means that the vote, the features and any private coin are fixed before the current slope is read.
