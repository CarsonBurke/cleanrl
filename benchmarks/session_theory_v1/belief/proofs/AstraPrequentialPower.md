# A power correction learned from one path

A scalar correction can consistently estimate the conditional mean squared error of forecasts that were actually issued. The claim needs a probability law or a pathwise averaging condition, enough spread in the recorded uncertainties, and control of rare errors. A power correction generally cannot be substituted into a GP's variance update.

## What is observed

Before y_t is revealed, record the history and chosen input x_t, the forecast m_t, and its positive per-coordinate variance s_t. Include in the history the random choices used to select x_t. All these objects are predictable. Freeze them after the observation. The forecast may have been produced by a changing learner, a sliding kernel fit, or a policy that uses prior errors to choose its next action.

Set r_t = ||y_t − m_t||²/d, z_t = log s_t and q_t = (1,z_t)′. For θ = (a,p)′ write v_t(θ) = exp(q_t′θ) and c = exp(a). If s_t denotes a standard deviation, the reference exponent for squared error is 2. If it denotes variance, the reference is 1. A known positive definite output shape W_t can be handled by replacing the squared norm by the quadratic form with W_t⁻¹. For a noiseless exact repeat with a true predictive point mass, ordinary log variance is undefined. Handle the atom separately. Flooring variance defines a different forecast.

The conditional moment hypothesis is

    E[r_t | history including x_t] = v_t(θ₀).

The conditional mean of y_t need not be m_t. With mean m*_t and covariance V*_t under the chosen probability law, the left side is

    (tr V*_t + ||m*_t − m_t||²)/d.

A changing mean error can therefore induce an apparent exponent. This estimand alone does not identify a Bayesian posterior covariance or even the source of the mismatch.

## The fitted quantity

With an isotropic Gaussian forecast and fixed mean, the negative log score up to constants and a factor d/2 is

    L_n(θ) = Σ [q_t′θ + r_t exp(−q_t′θ)].

It is convex. Its conditional expected excess for u_t = q_t′(θ−θ₀) is u_t + exp(−u_t) − 1, strictly positive for u_t ≠ 0. This remains a proper score for the conditional second moment under non-Gaussian errors, although the Gaussian density may be wrong.

For a fixed p and unconstrained scale, ĉ(p) = mean(r_t s_t^(−p)). The derivative of the profiled score vanishes when the mean of z_t weighted by r_t s_t^(−p) equals its unweighted mean. The second derivative is n times the weighted variance of z_t. Compute the weighted mean with a log-sum-exp normalization, treating zero errors as zero weights. A compact convex parameter range containing θ₀ handles degenerate finite prefixes and boundary solutions. If all errors vanish, the unrestricted optimum for c approaches zero. If all z_t coincide, c and p are confounded.

A ratio of 195 between tail-bin mean squared errors and 8 between tail-bin mean variances gives log(195)/log(8) ≈ 2.54 only as a two-level approximation. The model implies a ratio of bin means of s_t^p under appropriate averaging, which generally differs from the power of the ratio of the bin means. Two bins cannot check the shape in between. Future-dependent empirical bin edges may select past residuals under adaptive sampling.

## An anytime confidence set and a finite-sample estimator bound

For a candidate θ define X_t = r_t/v_t(θ) − 1. In the proof evaluate all the following quantities at θ₀, so X_t has zero conditional mean. Assume E[X_t² | history] ≤ B with known B for a numerical certificate. This is a fourth-moment bound on normalized prediction errors. It holds with B = 2/d under an exact isotropic Gaussian predictive law.

    S = Σ q_t X_t
    G = Σ q_t q_t′
    H = Σ (1 + X_t) q_t q_t′
    A = λ I + Σ (B + X_t²) q_t q_t′
    R = log(det(A)/λ²) + 2 log(1/δ)

Here λ > 0 is chosen before observing the data. With probability at least 1−δ, for all n simultaneously,

    S′ A⁻¹ S ≤ R.

For every real x, exp(x − x²/2) ≤ 1 + x + x²/2. Subtract x − x²/2 from log(1 + x + x²/2) and differentiate to see its minimum occurs at zero. For any fixed vector l use x = (l′q_t)X_t, take conditional expectation and bound 1 + B(l′q_t)²/2 by its exponential. Multiplication over t gives a nonnegative supermartingale

    exp(l′S − l′(A − λ I)l/2).

Integrating l against the centered Gaussian with covariance I/λ yields

    E_n(θ) = λ exp(S′ A⁻¹ S/2) / sqrt(det A).

The mixture starts at one. Stopping at its first crossing of 1/δ and taking a monotone limit over bounded stopping times proves the simultaneous bound. Inverting the inequality in θ gives an observable confidence set. No union bound over θ is required for coverage of θ₀. A value B inferred from the same sample without independent justification does not support this coverage claim.

To test p = 1 with unknown scale, reject only when every allowed a at p = 1 is excluded. With unrestricted scale, E_n alone can tend to zero as c tends to zero. For that test one can use the half-and-half mixture of E_n and

    product_t [1/2 + r_t/(2 c s_t^p)].

The latter starts at one and is a nonnegative martingale under the moment hypothesis. It diverges as c tends to zero after any positive residual. A confidence set using the mixture gives the bound on the original score with δ replaced by δ/2.

Testing whether any power can fit calls for additional instruments. At an interior optimum the two fitted score coordinates vanish by construction. In the testing process alone, replace q_t in S and A by a k-vector of predictable features including fixed hinges in z_t, age of the current fit, or lagged errors, and replace λ in the numerator of E_n by λ^(k/2). Keep the original two-parameter X_t. Excluding all (a,p) now tests additional implications of conditional calibration. A failure to reject is not proof that every conditional moment is correct.

For invertible G, let

    b = sqrt(R λmax(G⁻¹/² A G⁻¹/²))
    κ = λmin(G⁻¹/² H G⁻¹/²)
    h = max_t q_t′ G⁻¹ q_t.

Write Δ = θhat − θ₀ where θhat minimizes L_n over a convex set containing θ₀. Let w² = Δ′GΔ. The optimality inequality Δ′∇L_n(θhat) ≤ 0 gives

    0 ≥ −Δ′S + Σ (1 + X_t) u_t (1 − exp(−u_t))
      ≥ −bw + κ w²/(1 + sqrt(h) w).

The second line uses u(1 − exp(−u)) ≥ u²/(1 + |u|), valid for both signs, and |u_t| ≤ sqrt(h) w. Therefore, whenever κ > sqrt(h) b,

    w ≤ b/(κ − sqrt(h) b).

The inequality is a deterministic implication of the single score bound at θ₀. No assumption of independence of θhat and the data is required. The numerical quantities involving θ₀ can be handled by inversion or bounded uniformly on the confidence set.

With zbar = mean(z_t) and D = Σ(z_t − zbar)²,

    w² = n(Δa + zbar Δp)² + D Δp²
    h = 1/n + max_t (z_t − zbar)²/D
    |Δp| ≤ w/sqrt(D)
    |Δa + z Δp| ≤ w sqrt(1/n + (z − zbar)²/D).

This displays the effects of fitting the intercept, sparse leverage, and extrapolation. The algebraic centering is done after the proof. An empirical full-sample center need not be predictable. If D is small, precise scale calibration near the observed center can coexist with little information on the exponent.

## Heavier tails and consistency

If E[|X_t|^r | history] ≤ B for 1 < r < 2, there is also a certificate without conditional fourth moments. Use

    k_t = (2B)^(2/r) t^((2−r)/r)
    A = λ I + Σ (X_t² + r k_t) q_t q_t′
    R = log(det(A)/λ²) + 2 log(1/δ) + (2−r) Σ 1/t.

The elementary bound exp(x − x²/2) ≤ 1 + x + 2|x|^r follows from the preceding quadratic inequality for |x| ≤ 1 and exp(x − x²/2) ≤ exp(1/2) for larger |x|. Weighted arithmetic–geometric mean gives

    2B |l′q_t|^r ≤ (r/2) k_t (l′q_t)² + (1 − r/2)/t.

Consequently the mixture above, multiplied by exp(−(1−r/2)Σ 1/t) and using the new A, is a supermartingale. The same estimator bound holds.

One convenient sufficient condition for consistency is bounded |z_t| and G/n ≥ g I eventually almost surely for some g > 0. Then h = O(1/n). For 1 < r ≤ 2, every entry of S and H−G is a sum M_n of martingale differences with uniformly bounded conditional r-th absolute moments. The inequality

    |a+b|^r ≤ |a|^r + r sign(a)|a|^(r−1) b + 2^(2−r) |b|^r

follows by integrating the derivative of |a|^r. Iterating conditional expectations gives E|M_n|^r = O(n). Applying the maximal inequality for the nonnegative submartingale |M_j|^r at dyadic horizons gives summable bounds O(2^(−k(r−1))) on exceeding ε 2^k in absolute value by time 2^k. Hence M_n/n → 0 almost surely and M_n = O_p(n^(1/r)). In particular κ → 1. Use the deterministic estimator inequality with b replaced by the exact score norm sqrt(S′G⁻¹S) to get θhat → θ₀ almost surely and θhat − θ₀ = O_p(n^(1/r−1)). The anytime certificate costs an extra sqrt(log n) under these conditions, since Σ X_t² ≤ (Σ |X_t|^r)^(2/r) = O_p(n^(2/r)).

No fixed rolling window guarantees consistency as the number of visits tends to infinity. A changing base learner is compatible with a pooled exponent only if the conditional law or an appropriate empirical average remains stable across versions. If it drifts, report the score over the chosen time span and test forecasts as they change.

A first moment alone is insufficient. Alternate two uncertainty levels and draw independent coins J_t with probability 2^(−t) of heads. Let 0 < a_L ≠ a_H < 1 and

    r_t = v_t(θ₀) [a(s_t) + (1 − a(s_t)) 2^t J_t].

The conditional mean is exactly v_t(θ₀). Almost surely only finitely many heads occur, so the fitted slope converges to p₀ + log(a_H/a_L)/log(s_H/s_L). There is positive probability of no heads at all. That entire trajectory is identical to one from a different power law with deterministic squared errors. A general consistency guarantee under the conditional first moment alone is therefore impossible.

## A bounded-influence alternative

The empirical certificate for the ordinary score can be wide after one large residual. A convex robust estimator is available if a conditional bound E[Y_t^r | history] ≤ K holds for Y_t = r_t/v_t(θ₀), with 1 < r ≤ 2. Assume the two feature coordinates have absolute value at most Q. At horizon n set

    L = log(10/δ)
    τ = max(e, (nK/L)^(1/r))
    J = sqrt(2nK τ^(2−r) L) + (2/3) τ L.

Minimize the loss whose derivative in log variance is 1 − min(r_t/v_t(θ), τ). It is the Gaussian score extended by its tangent line past the point r_t/v_t = τ on the low-variance side. The score contribution of one observation is bounded. A fixed cap changes the target, so the cap grows with n. Define

    b_τ = sqrt(2) Q (n K τ^(1−r) + J)/sqrt(λmin(G))
    κ_τ = 1 − K (τ/e)^(1−r) − 2 Q² J/λmin(G).

With probability at least 1−δ the following implication holds. Whenever G is invertible, κ_τ > 0 and e b_τ sqrt(h) < κ_τ, the error of any such minimizer satisfies

    sqrt(Δ′GΔ) ≤ e b_τ/κ_τ.

For the proof, the conditional bias of min(Y_t,τ) is at most K τ^(1−r) in absolute value, and its second moment is at most K τ^(2−r). Each of the two centered score coordinates has total conditional variance at most n Q² K τ^(2−r) and increments of absolute value at most Q τ. Define the retained-curvature matrix

    H_τ = Σ q_t q_t′ Y_t 1{Y_t ≤ τ/e}.

Its sum of conditional expectations dominates (1 − K (τ/e)^(1−r)) G. The same variance and increment bounds hold for each of its three distinct centered entries with Q replaced by Q². A scalar martingale Bernstein bound in both directions for each of these five sums bounds score deviations by Q J and matrix entry deviations by Q² J. To see the scalar bound, a centered increment bounded by b with conditional variance at most v has conditional log moment generating function at l bounded by l²v/(2(1−lb/3)) for 0 < l < 3/b, by its exponential series. Multiplication and optimization yield the upper-tail bound exp(−x²/(2(V + bx/3))) for total variance bound V. Taking x = sqrt(2VL) + (2/3)bL suffices.

Thus the score norm in G⁻¹ is at most b_τ and H_τ dominates κ_τ G. For sqrt(Δ′GΔ) ≤ 1/sqrt(h), all retained observations remain below the cap along the line from θ₀ to θ₀ + Δ. Their curvature is at least e⁻¹ times its original value. Outside radius e b_τ/κ_τ and inside this local region the outward directional derivative is positive. Convexity along every ray proves the bound. If G/n ≥ g I, the usual Euclidean error rate is O(K^(1/r) (L/n)^(1−1/r)), with constants depending on Q and g. This confidence statement is for a fixed horizon. To allow repeated looks, one may spend δ/[n(n+1)] at each n and recompute the cap for that horizon.

## One fixed body and evidence on later forecasts

Under a frequentist law that holds the deterministic body fixed, the label at a chosen x_t is fixed as well. Conditional on the full recorded history and chosen action, r_t is predictable. The conditional moment hypothesis then says the power formula is exact pointwise. Randomizing actions does not supply scalar error noise after conditioning on those actions.

Fresh randomized actions nevertheless allow a different test. Condition on the state, past, and s_t of the sampled action, leaving its exact identity hidden. If different actions with the same s_t satisfy the conditional moment hypothesis under the action distribution, the same proof applies. A weaker option conditions just before the action draw. Require the two policy averages E_A[W_t | past,state] = 0, where W_t = q_t(A_t) X_t(A_t), and a predictable matrix B_t bounding E_A[W_t W_t′ | past,state] from above. The same proof with x = l′W_t uses S = Σ W_t and A = λ I + Σ (B_t + W_t W_t′). The empirical curvature H must be checked separately because zero mean for W_t need not imply zero mean for X_t q_t q_t′. These policy-specific conditions concern the distribution of visited actions, without guaranteeing accuracy off policy.

Under a genuine prior over deterministic bodies the residual can be random given the history. A correct noiseless GP at positive variance has conditional standard normal innovations even at adaptively selected inputs. The scalar predictive variance then has p = 1, c = 1. A probability-one joint conclusion transfers to almost every body under that prior and almost every policy randomization for such bodies. It does not give a guarantee for an arbitrary fixed body. A finite-time joint coverage claim can also conceal a subset of bodies with poor coverage.

A weaker possible fixed-path conclusion uses the deterministic inequality directly. Bounded q_t, G/n ≥ g I, H/n ≥ k I, and S/n → 0 for some θ₀ suffice for pathwise convergence to the moment projection. Those empirical assumptions need a reason to hold. Marginal calibration over an ensemble alone is insufficient. For example, draw one common body sign U equally likely ±1 and set r_t/v_t = 1 + U ε at high s and 1 − U ε at low s with 0 < ε < 1. Ensemble means are correct while the fitted slope in a single life is shifted by log((1+U ε)/(1−U ε))/log(s_H/s_L).

To evaluate a readout chosen after inspecting a prefix, issue each later corrected forecast with θhat fitted only to earlier observations. Compare its accumulated Gaussian log score to an equally updated scale-only baseline. If the exact conditional Gaussian family is asserted, the statistic

    product_t f_{θhat_{t−1},t}(y_t) / sup_a product_t f_{(a,1),t}(y_t)

is anytime-valid against the composite p = 1 null. It is bounded by the likelihood-ratio martingale with the true a in the denominator. The numerator must be a product of normalized predictable densities. A retrospective plug-in numerator lacks that property. For moment-only claims use the score test above or report descriptive out-of-sample loss. For a model that changes its mean or kernel with θ, each candidate must replay its own predictable forecasts. The fixed-readout convex objective no longer applies. A reconstructed kernel fitted to a whole block cannot turn fitted residuals on that block into one-step predictions.

## A pathwise guarantee for predictive score

For an arbitrary fixed body, a sequential mixture can compete in log score with the best power readout chosen in hindsight. Start with a proper distribution on θ, predict using its weighted mixture of Gaussian forecast densities, and multiply each weight by the corresponding density after seeing y_t, then normalize. The product of the issued mixture densities equals the prior integral of the products of the candidate densities. Consequently, for any grid candidate of prior mass w, cumulative mixture negative log score is at most that candidate's cumulative negative log score plus log(1/w). This algebra is valid on every path.

For a continuous prior and interior optimizer θhat, suppose ||q_t|| ≤ Q and the prior density is at least ρ on the ball of radius 1/(Q sqrt(n)) around θhat. The fitted intercept gives Σ r_t/v_t(θhat) = n. The vanishing score and exp(−u) − 1 + u ≤ e u²/2 for |u| ≤ 1 imply L_n(θ) − L_n(θhat) ≤ e/2 throughout that ball. Its prior mass is at least π ρ/(n Q²). For full Gaussian negative log scores, the excess of the sequential mixture over the hindsight optimum is therefore at most

    log(n Q²/(π ρ)) + d e/4.

This bounds the score of the actual mixture density. Replacing that mixture by a single Gaussian with the same variance need not preserve the bound. It says nothing by itself about convergence of the exponent, unexplored inputs, or the true posterior of the body.

## GP update compatibility

Suppose two latent values have unit variance and correlation 1/2. With noiseless observation of the first, the ordinary GP writes a mean change for the second equal to half the innovation and reduces its variance to 3/4. Replacing variance s by c s^p while retaining that mean update would require

    c = c (3/4)^p + c/4

by the law of total variance. This forces p = 1 even without assuming joint Gaussianity of the corrected model.

Allowing the GP gains to change still gives no general powered posterior. Let x₁ and x₂ be independent unit-variance latent values, each with covariance 1/2 with a unit-variance target y. The covariance matrix is strictly positive definite. The original target variance is 3/4 after either observation and 1/2 after both. A transformed GP matching all powered posterior marginals must keep x₁ and x₂ independent, since observing either leaves the other's variance unchanged. The two variance reductions at y then add. Its corrected posterior variance after both would have to equal both

    c [2 (3/4)^p − 1]   and   c (1/2)^p.

Strict convexity or strict concavity of the power at the midpoint 3/4 excludes equality for every positive p other than 1. For p = 1 a constant covariance scale is coherent if observation noise is scaled with the kernel. A readout correction can still be scored on issued forecasts, used to rank predicted risk, and calibrated on fresh observations. Using it to justify Bayesian information gain or a posterior covariance update requires a separate joint model.
