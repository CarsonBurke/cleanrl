# One ordinary ReLU with a persistent weight posterior

For one unknown hidden bias there is an exact answer, including Gaussian outgoing weights, unknown correlations among 17 outputs, and a broad continuous bias prior. Under the parity condition below the answer is elementary. It costs O(k²) arithmetic per integration or write with maintained statistics for k distinct rows at fixed output count. A fresh dense kernel factorization costs O(k³). High-order partial fractions can be ill-conditioned. A second construction uses only positive approximations with error bounds. It also handles several units with two continuous nonlinear coordinates. Writing their cell statistics costs O(k²), with additional integration work depending on accuracy.

No input is designated a contact. No row needs a regime label. This is one model of a fixed function, with one posterior over all its weights. The small number of nonlinear degrees of freedom is a real structural restriction.

## An ordinary weight prior

For a scalar hidden preactivation and p outputs take

    f(z) = g(z) + h(z) c,       h(z) = [wᵀz − b]₊.

The background g can be a Gaussian readout of fixed smooth features or a differentiable GP. Its row Gram K must be positive definite on the distinct recorded sites for the inverses below. A finite background feature model can lose this property once the data span its features. Assume joint Gaussian background weights and outgoing weights conditional on a common output scale matrix Σ,

    g_sites | Σ ∼ matrix normal(0, K, Σ),
    c | Σ ∼ N_p(0, τ² Σ),      Σ ∼ inverse Wishart_p(ν₀, Λ).

Here the two Gaussian parts are conditionally independent, Λ is positive definite, and ν₀ > p+1 is an integer. The inverse Wishart density is proportional to |Σ|^(−(ν₀+p+1)/2) exp[−tr(ΛΣ⁻¹)/2]. For p = 1 this is the ordinary inverse-gamma amplitude prior. Initially w is fixed. Take an independent Student t bias with location μ, scale l and an odd number of degrees of freedom, for example three. This bias is an ordinary Gaussian with unknown inverse-gamma variance integrated out. Its density is rational in b. All weights and scales persist across rows.

The probability that a unit is active at an input is F_b(wᵀz). The probability it switches across two inputs is |F_b(wᵀz')−F_b(wᵀz)|. The size of its slope on the active side in direction v is (wᵀv)c. Rare switching over a small step and rare activation at a random site are different claims. A symmetric centered diffuse preactivation gives activation probability one half under a symmetric law. Rare large slopes require a suitable bias distribution, uncertainty about where the unit is active, or a distribution of strengths with occasional large values. The number of units and the prior still matter. The formulas do not infer rarity from the ReLU name.

## Exact posterior in two quadratics

Write Y for k by p recorded outputs after subtracting the known prior mean. Use h for the k-vector of hidden reads. Define

    P = K⁻¹,       A = Λ + Yᵀ P Y,       r = Yᵀ P h,
    D = 1 + τ² hᵀ P h,
    N = D − τ² rᵀ A⁻¹ r = 1 + τ² hᵀ (K + YΛ⁻¹Yᵀ)⁻¹ h,
    ν = ν₀ + k,       s = ν/2,       a = (ν−p)/2.

D and N are both at least one. The second expression for N follows from the inverse update and avoids cancellation. Between consecutive values of wᵀzᵢ, h is affine in b. Consequently D and N are positive quadratics or constants there, and r is affine.

Conditional on b, integrating c gives row covariance K+τ²hhᵀ. Its determinant is |K|D and its inverse is P−τ²PhhᵀP/D. The remaining output scatter is

    A_b = A − τ² r rᵀ/D,          |A_b| = |A| N/D.

Integrating Σ gives the full likelihood

    p(Y | b) = π^(−kp/2) |K|^(−p/2) |Λ|^(ν₀/2)
               × Γ_p(ν/2) / Γ_p(ν₀/2) × |A|^(−ν/2) × D^a / N^s.      (1)

Γ_p is the multivariate gamma function. Thus the bias density is its prior times D^a/N^s, normalized by a scalar integral. Conditional on b and the data,

    Σ ∼ inverse Wishart_p(ν, A_b),
    c | Σ ∼ N_p(τ² r/D, τ² Σ/D).

This is ordinary weight inference. If the sites are chosen from past observed answers and independent policy randomness, successive predictive likelihoods give (1) at the realized sites after the common policy factors cancel. This does not assert that conditioning retrospectively on all future site choices leaves the answers Gaussian.

For a target T such as a new value, directional derivative, or finite contrast, let k_T be its column of background cross covariances and let h_T be the same linear read of the hidden unit. Write

    d_T = h_T − k_Tᵀ P h,
    v_TU = K_TU − k_Tᵀ P k_U.

For a derivative along v, h_T = (wᵀv) 1{wᵀz > b}. Include the target's activation threshold in the integration breakpoints. The exceptional equality has posterior probability zero under the continuous bias law at a fixed target. The conditional moments of the vector output are

    m_T(b) = Yᵀ P k_T + d_T τ² r/D,
    C_TU(b) = (v_TU + τ² d_T d_U/D) A_b / (ν−p−1).

Average m_T and C_TU + m_T m_Uᵀ over b, then subtract the outer product of the averaged means. This retains the uncertainty about which side of the ReLU the target occupies. A remembered value has d_T = 0 and v_TT = 0, hence zero uncertainty. Its derivative can remain uncertain. The posterior of the latent weights need not collapse at a repeated value.

## One chronological write

Let kₓ be the background cross column of a new row, and use

    u = P kₓ,     q = Kₓₓ − kₓᵀu,
    e = yₓ − Yᵀu,     d(b) = hₓ − hᵀu.

For q > 0 the exact row update is

    A ← A + eeᵀ/q,
    r ← r + e d(b)/q,
    D ← D + τ² d(b)²/q.

Recompute N from D, r and A or maintain its own positive Gram update. These follow by a block inverse or by appending the whitened row. The residual e is relative to the smooth background. Given b the full innovation is e−d(b)τ²r/D using the preceding statistics. A large raw value that the earlier rows predict accurately need not support a new hidden effect. Exact repeats add no observation. A conflicting exact repeat contradicts this static noiseless model.

The k existing activation breakpoints partition the entire real line. Computing hᵀu on every interval takes one sweep. As b crosses wᵀzᵢ, remove uᵢ(wᵀzᵢ−b) from the affine sum. Equal breakpoints are handled together. Add the new breakpoint, then update each interval's coefficients in constant time at fixed p. The extra cost is O(k) after the O(k²) background factor update. An arbitrary deletion reverses the same rank-one contribution by using the deleted row's prediction from all the others. With pᵢ the ith column of P on the original sites, the deletion uses q = 1/Pᵢᵢ, e = Yᵀpᵢ/Pᵢᵢ, d = hᵀpᵢ/Pᵢᵢ. This gives the likelihood treating the remaining sites as supplied. Even deterministic deletion can lose information in adaptively chosen sites. For instance a surviving second site could equal the forgotten first answer.

## Exact elementary integration

For p odd, including 17, exactly one of a and s is half-integral and the other is integral. For p even both exponents are integral on prefixes with ν even. With p even and ν odd the two square roots generally require a different integral. The prior ν₀ stays fixed throughout. Formula (1) always holds.

On an interval the likelihood times the odd-degree Student bias density is rational in b times at most one square root, of D or N. Multiplication by any of the conditional first or raw second moments above introduces only rational factors. An inverse square root can be written as the square root divided by the quadratic. A nonconstant quadratic under the radical takes the form U = u₀ + u₂(b−b₀)² with u₀,u₂ > 0. Set

    b = b₀ + ½ √(u₀/u₂) (t−1/t),      t > 0,
    √U = ½ √u₀ (t+1/t).

Both b and its differential are now rational functions of t. The real-line endpoints are handled by limits. A constant U needs no substitution. Every required integral reduces to a rational primitive using powers, logs and arctangents. Repeated roots are allowed. Poles introduced by the substitution at zero are treated after cancellation. Proper priors and the bounded data likelihood make the normalizing integral finite. The stated first and second moments are finite for the t₃ bias.

**Cost of the primitive.** Expanding dense polynomials and then solving for partial fractions is unnecessary. Fix p and write m = floor(s). Each scalar term after substitution is of the form F(t) = R(t) B(t)^m with rational R,B of bounded degree independent of k. The fixed shift in the power of D depends on p and parity. The number of terms needed for each stated moment is bounded. The number of distinct poles is bounded, and each comes from the fixed-degree factors. Their multiplicities can be O(k).

At a pole t₀ of order l let g(x) = x^l F(t₀+x). Factor out any root first, so g(0) is nonzero and obtained from the leading local factors. Its logarithmic derivative

    g'/g = l/x + R'(t₀+x)/R(t₀+x) + m B'(t₀+x)/B(t₀+x)

is a rational function U(x)/V(x) of bounded degree with V(0) ≠ 0 after cancellation. If g(x) = ∑ cⱼ xʲ, equate coefficients in Vg' = Ug,

    (n+1)V₀ cₙ₊₁ = ∑ⱼ₌₀…ₙ Uⱼ cₙ₋ⱼ − ∑ⱼ₌₁…ₙ Vⱼ (n−j+1)cₙ₋ⱼ₊₁.

The sums have bounded width. The first l coefficients are the principal part, in O(l) operations. Expansion at infinity by t = 1/x similarly recovers any polynomial part. Integrating these terms takes O(k) arithmetic per interval, hence O(k²) overall, at fixed output count and number of targets. Powers of constants can also be evaluated within this count. This is an arithmetic result. Close roots, high multiplicities and cancellation can make finite-precision partial fractions unattractive. No fixed precision or fast wall-time guarantee follows.

The same result works for any one *linear coordinate* of the hidden weights given the same rational prior on that coordinate. If w = w₀ + θv and b = b₀ + θd, every preactivation has the form Aᵢ+Bᵢθ. It changes sign at most once as θ varies. The interval sweep flips the corresponding affine term according to the sign of Bᵢ. This permits an unknown orientation coordinate. An arbitrary 23-dimensional orientation is a different problem.

## Learning the scales from the same life

The exact chronological score is log p(Y through the new row) minus log p(previous rows), with the same hyperparameters and weights integrated in both. Keep the prefactor in (1) when comparing K, Λ or ν₀. Hyperparameter derivatives can be taken under the bias integral. For example the log τ score is the posterior expectation of

    2a (D−1)/D − 2s (N−1)/N.

For a Student bias with j degrees of freedom, the μ score and log l score are posterior expectations of

    (j+1)(b−μ)/(j l²+(b−μ)²),
    −1 + (j+1)(b−μ)²/(j l²+(b−μ)²).

They are rational, so the same exact primitives apply. For a change δw in the incoming direction, define δhᵢ = 1{wᵀzᵢ>b} zᵢᵀδw. The directional log likelihood score is the posterior expectation of

    2τ² [a δhᵀ P h/D − s δhᵀ (K+YΛ⁻¹Yᵀ)⁻¹ h/N].

The moving interval endpoints cancel since the value likelihood is continuous at a zero preactivation. This gives a score for an empirical Bayes direction, without pretending that a fitted direction is known exactly. If a hyperparameter changes, recompute the old likelihood under the new value or carry the required sufficient statistics. Previously integrated evidence increments under different fixed values cannot simply be multiplied to give the evidence of one static weight law. A prior over finitely many hyperparameter values can instead be updated exactly by their successive predictive likelihoods. No trial bodies are needed.

Positive rescaling of w, b, μ and l by the same factor and inverse rescaling of τ leave the law invariant. A normalization or identifiable ratio is needed. Moreover, observing one bias ever more accurately does not provide infinitely many draws from its bias hyperprior. Learning the distribution of rare effects requires shared structure across weights or genuinely informative finite prior information. The algebra alone supplies neither.

## A rare slope that a Gaussian variance match loses

Suppose the hidden unit is still inactive on the previous sites, meaning b ≥ t_max = maxᵢ wᵀzᵢ. Conditional on this event the posterior of b is the prior truncated to that tail. The hidden unit has contributed exactly nothing to those rows. At a test site t = wᵀz > t_max the activation probability on this branch is

    p_on = [F_b(t) − F_b(t_max)] / [1−F_b(t_max)].

For an output projection j and an action direction v, the hidden slope is zero with probability 1−p_on and otherwise (wᵀv)cⱼ. Conditional on Σ its fourth moment divided by its squared second moment is 3/p_on when the variance is positive. The same variance in a single centered Gaussian gives 3. Integrating Σ increases the ratio further when its second moment exists. A small p_on can therefore coexist with a large effect on the rare active rows.

On this previously inactive branch a new residual e has conditional scatter proportional to q_b = q + τ²[t−b]₊². After integrating Σ its density as a function of b is proportional to

    q_b^(−p/2) (1+eᵀ A⁻¹ e/q_b)^(−(ν+1)/2).

The likelihood ratio for a larger q_b versus a smaller one increases strictly with eᵀA⁻¹e. Thus coherent unexpected moves can shift mass toward the nearby active unit. The absolute size of the answer alone has no such interpretation. The inactive branch here is an analytical event in the weight posterior. It requires no extra actor input.

## Several units and two unknown continuous coordinates

Let F contain m ReLU read columns multiplied by their outgoing prior standard deviations. The corresponding outgoing weight matrix has independent rows N_p(0,Σ) given Σ. Allow all the hidden preactivations to be affine in a common vector θ of unknown incoming weights. For example two coordinates suffice for two biases or for a bias and a continuous variation in orientation. The following formulas apply at any dimension. Their cost is modest only at low effective dimension.

    G = I + Fᵀ P F,         R = Yᵀ P F,
    G₂ = G − RᵀA⁻¹R = I + Fᵀ (K+YΛ⁻¹Yᵀ)⁻¹ F,
    D = det G,              N = det G₂.

Both determinants are at least one. By the determinant lemma (1) holds exactly with these D and N. In particular A_θ = A − R G⁻¹ Rᵀ is the output scatter. Given θ and Σ, the outgoing weights have posterior mean G⁻¹Rᵀ, row covariance G⁻¹ and output covariance Σ. For a query replace d_T by the column F_T−FᵀP k_T. Its conditional mean correction is R G⁻¹d_T and the added row variance is d_TᵀG⁻¹d_T. These formulas condition on all the weights through a single joint likelihood.

For ordinary derivatives assume no target preactivation has positive posterior mass at zero. Otherwise specify a one-sided convention. On every activation cell F is affine and G,G₂ have quadratic entries. For the next site replace d in the chronological update by the vector Fₓ−Fᵀu. Then G gains ddᵀ/q and R gains edᵀ/q. A preactivation threshold is a hyperplane in θ space. With n = mk hyperplanes and fixed dimension r, their arrangement has at most ∑ⱼ₌₀…ᵣ binomial(n,j) cells, by inserting one hyperplane at a time. For r = 2 the total number of vertices and edges is also O(n²) because every line is cut at most n−1 times. Known query boundaries may be added for the corresponding moments.

Computing d as an entire affine function on the first cell costs O(mk). Traverse adjacent cells. Crossing one boundary changes one affine summand, whose coefficient in Fᵀu is already known. Coincident boundaries flip together. Incoming hyperplanes split old cells, whose previous polynomial statistics are inherited by each piece. Thus at fixed m and r ≤ 2 an update of all cell statistics uses O(k²) arithmetic after or alongside the background operation, given the arrangement. Generic line arrangements can be maintained by insertion and sorting the new intersections. This count concerns posterior storage and the write. Integrating at a specified accuracy has an additional cost described below. A full continuous arbitrary 23-coordinate direction need not admit this cheap representation.

## Certified integration without high-order partial fractions

The following construction covers Gaussian hidden weights as well as the preceding rational bias priors. It also works for even p with odd ν. It uses polynomial primitives on cells and a deterministic truncation certificate. It evaluates no imaginary trajectory or collection of sampled weights.

Restrict θ to a compact box, intersect the activation cells with it and, for r = 2, triangulate the resulting convex polygons. On each subcell obtain positive lower and upper bounds d ≤ D ≤ u, n₀ ≤ N ≤ v. Both lower bounds may start at one. Interval evaluation of the fixed-degree polynomials, with further subdivision as necessary, gives arbitrarily tight bounds by continuity.

Write D^a = D^M D^(−b₀), M = ceil(a), b₀ = M−a ∈ [0,1). Use the following positive polynomial approximations.

* For D^M use d^M times the first J+1 terms in the binomial expansion of (1+x)^M, x=(D−d)/d ≥ 0. The relative omission is at most [M(u−d)/d]^(J+1)/(J+1)!, and vanishes if J ≥ M.
* For any negative power T^(−b), b > 0, with 0 < t_min ≤ T ≤ t_max, set y = 1−T/t_max. Use t_max^(−b) times the sum of (b)ⱼ yʲ/j! for j from 0 to J, where (b)ⱼ is the rising factorial. The relative omission is at most

      (b)_{J+1} / (J+1)! × [(t_max−t_min)/t_min]^(J+1).

  This follows by bounding the next derivative at the actual y and dividing by (1−y)^(−b). Apply it to D^(−b₀), N^(−s) and any rational Student density factors. A zero exponent requires no approximation. For wide ranges, subdivide until the displayed bound is effective.
* For a Gaussian prior proportional to exp(E(θ)), pick a cell lower bound e₀ on the quadratic E and use exp(e₀) times the Taylor sum through J of exp(E−e₀). The relative omission is at most [max(E−e₀)]^(J+1)/(J+1)! by Taylor's theorem.

The product is a nonnegative polynomial lower approximation on each subcell. Its relative omission is no greater than the sum of the individual relative bounds. This is a sign statement about the function on the cell. Raw monomial coefficients need not be positive. Arithmetic enclosures are a separate numerical concern. In one dimension use polynomial primitives. On a triangle of area V, the exact integral of the barycentric monomial l₁^i l₂^j l₃^h is 2V i!j!h!/(i+j+h+2)!. At fixed polynomial degrees and bounded subdivision per cell the extra work is O(k²) for two coordinates. The required degrees or subdivisions can grow with k or with a sharp likelihood, so this is not an unconditional fixed-accuracy complexity claim.

For a tail bound divide the likelihood by the common peak bound obtained by replacing its determinant factor |K+FFᵀ| by |K| and its scatter determinant |A_θ| by |Λ|. The resulting likelihood is at most one because A_θ ≽ Λ. Let L be the integral of the scaled lower approximation, ρ < 1 the worst interior relative omission and δ an upper bound for the prior mass outside the box. Then the scaled evidence lies in

    [L, L/(1−ρ)+δ].

The exact posterior is a mixture of the normalized lower approximation and an omitted positive measure. Consequently its total variation distance to the normalized approximation is at most 1−L/[L/(1−ρ)+δ]. One may keep the exact conditional Gaussian and inverse-Wishart laws at every θ in this comparison. The bound then applies to their joint law and to any posterior event. If the tail estimate is too large relative to L, enlarge the box. Normal and odd-degree Student tails can be bounded or integrated directly.

For unbounded moments a total variation estimate alone is insufficient. Conditional moments above are rational functions of θ within each activation cell, with powers of D in the denominator. Expand additional reciprocal powers as above after separating signed polynomial numerators. An absolute numerator bound times the uniform reciprocal error bounds the integral error in each term. The tails can also be bounded directly. The conditional outgoing mean obeys

    ‖G⁻¹Rᵀ‖op ≤ ½ ‖P^(1/2)Y‖op,

since every singular multiplier x/(1+x²) is at most one half. Also G⁻¹ ≼ I and A_θ ≼ A. The conditional first and second moments of any fixed value, slope or contrast are thus bounded in absolute value by a computable constant times 1+‖θ‖², using the affine feature envelopes. Integrate this envelope against the exterior prior and the same peak bound. Gaussian and t₃ priors have the required finite moments. Divide by a positive evidence lower bound.

## When the outgoing weights must be marginally Gaussian

The exact elementary integration above uses conditionally Gaussian weights. Their marginal law after integrating Σ is Student. If a fixed known Σ is required, all the same activation-cell and chronological statistics still apply. For one unit the likelihood ratio to the smooth background is exactly

    D^(−p/2) exp[τ² rᵀΣ⁻¹r/(2D)].

The conditional covariance of a target uses Σ in place of A_b/(ν−p−1). For several units the exponent is tr(Σ⁻¹ R G⁻¹ Rᵀ)/2. It is nonnegative and bounded by tr(Σ⁻¹ YᵀP Y)/2. Write the exponent as E = U/D with U a polynomial. On a cell with lower and upper bounds e₀,e₁, expand exp(E) from below using terms exp(e₀)(U−e₀D)ʲ/(j!Dʲ). The relative omission after J is at most (e₁−e₀)^(J+1)/(J+1)!. The positive reciprocal expansions above apply term by term to D^(−p/2−j). A Gaussian bias density can be absorbed directly into E by subtracting its quadratic penalty on the cell. The product of the prior and the Gaussian likelihood has an exterior integral bounded by the prior tail times the peak Gaussian likelihood with covariance K and Σ. This gives the same evidence and posterior error certificate with fully Gaussian weights, using deterministic finite sums.

## What is lost by retaining only two incoming coordinates

For a Gaussian prior split the independent standardized coordinates into u, which are retained, and v ∼ N(0,I_r), which are omitted. Compare the full likelihood for F(u,v) with the one for F(u,0). This can be a *pathwise* check at the actual observed design. It does not require conditioning on that design as a fixed experiment.

Suppose the omitted part of preactivation j on the recorded sites is Bⱼv and its outgoing prior standard deviation is τⱼ. Coordinatewise Lipschitz continuity of ReLU gives

    ‖P^(1/2)[F(u,v)−F(u,0)]‖_F ≤ C ‖v‖,
    C² = λ_max(P) λ_max(∑ⱼ τⱼ² Bⱼᵀ Bⱼ).

This conservative bound uses only the design, the retained and omitted directions, and the prior. The gradient of log det(I+BᵀB) in B is 2B(I+BᵀB)⁻¹. Each singular value is at most one, so its Frobenius norm is at most √m for m columns. Since (K+YΛ⁻¹Yᵀ)⁻¹ ≼ P, equation (1) gives

    |log p(Y | u,v) − log p(Y | u,0)| ≤ L ‖v‖,      L = (a+s)√m C.

This L uses the inverse-Wishart marginal likelihood. For fixed Σ one can instead use L=C[p√m+‖P^(1/2)YΣ^(−1/2)‖_F²]/2 by differentiating the Gaussian log density and using ‖(I+BBᵀ)⁻¹B‖≤1/2. Let M(t) = E exp(t‖v‖). The ratio of full to reduced evidence lies between M(−L) and M(L). For r ≥ 1 use

    I₀(t) = √(2π) exp(t²/2) Φ(t),      I₁(t) = 1+t I₀(t),
    Iⱼ₊₁(t) = j Iⱼ₋₁(t) + t Iⱼ(t),       M(t) = Iᵣ₋₁(t)/Iᵣ₋₁(0).

These are the half-line Gaussian integrals by integration by parts. The full incoming-weight posterior differs in total variation from the reduced posterior times the original omitted prior by at most min(1,M(L)−1). Indeed the unnormalized likelihood ratio differs from one in mean absolute value by at most M(L)−1 under that product law. Normalization costs at most twice this L¹ error and total variation halves it. The estimate can be vacuous when much of the orientation remains unknown. It never asserts that a slowly updated direction is accurate merely because it changes slowly.

The target side of a derivative needs an additional check. For a target preactivation a(u)+bᵀv, its sign differs from the retained sign under the product approximation with conditional probability Φ(−|a(u)|/‖b‖) when b ≠ 0. For any margin γ > 0, the full posterior probability of a sign disagreement is at most

    reduced posterior mass of {|a(u)| ≤ γ} + Φ(−γ/‖b‖) + the total variation bound.

The first term can be computed using extra affine boundaries. If b = 0 the sign agrees identically. This bounds the side assignment. Changing the magnitude of a slope or its Gaussian conditional law requires a separate moment comparison. In particular a direction may be invisible in the observed preactivations and still matter at a new query. Correct fit on the old sites cannot certify it.

## Scope

The exact result is for one unknown ReLU coordinate and Gaussian outgoing weights with a shared output scale law. Several nonlinear coordinates need the arrangement calculation or a different representation. No distinct contact detector, per-place visit counter, or separate per-unit value function was used. This calculation identifies the posterior and the predictive law. It does not make a posterior variance alone into a return price, nor does it establish that this family calibrates a particular physical body.

For any signed-moment certificate, propagate both intervals through the ratio. If the numerator lies in [l,u] and evidence in [d,D] with d>0, use the smallest and largest of l/d, l/D, u/d, u/D. A numerator error divided by d alone ignores error in the normalizer.
