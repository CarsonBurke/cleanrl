# What one exact adaptive life can tell about a power

A fixed motion law gives exact values yₜ = f(zₜ), zₜ = (xₜ,aₜ). A row is predictable when the policy chooses zₜ from recorded history and its own independent randomness before seeing yₜ. There is one scalar coordinate below. Everything concerning probabilities of errors is conditional on an explicitly stated model for the unknown function, drawn once. Exact observations have no per-step physical noise. Pathwise identities and the counterexample need no model for truth.

## Two powers within one life on a constant body

Take f(a) = 1 and a zero-mean working kernel exp(−|a−a'|). Start at actions 0 and 1/2. For j = 1,2,… alternate h = 2^(−j−1) and 1−h. At h the old bracketing sites are 0 and 2h. At 1−h the previous rightmost site is 1−2h. The exponential kernel makes conditioning on those nearest sites sufficient. Its correlations to points farther away factor through the intervening site.

* At h the conditional mean is sech h and the variance is tanh h. Thus |e| ∼ h²/2 ∼ s⁴/2, with s the predicted standard deviation.
* At 1−h the conditional mean is exp(−h) and variance is 1−exp(−2h). Thus |e| ∼ h ∼ s²/2.

This is already a one-state deterministic control system. Both subsequences have comparable spreads at each scale. No one exponent describes both. A power claim has to specify which error, which geometry and which assumptions.

For any positive definite working kernel the exact pathwise identity is

    ∑ₜ eₜ²/sₜ² = ‖gₙ‖²_H,

where gₙ is the minimum-norm interpolant of the mean-subtracted observations and zero-variance redundant rows are omitted. At each insertion the new component is the residual kernel section, orthogonal to earlier sections, scaled by eₜ/sₜ². Its norm squared is eₜ²/sₜ². In particular if f−m₀ is in H, the sum is bounded by its squared norm and eₜ/sₜ → 0 on infinitely many novel rows. Unit standardized errors are no deterministic consequence of smoothness. With finite features, sₜ = 0 once the queried feature vector lies in the old span. A nonzero residual there contradicts that model. An exponent applied to zero cannot repair a missing direction.

## A spectral result valid at adaptive designs

Within a known smooth patch suppose a stationary Gaussian prior has spectral density

    Sᵥ(ω) ≍ (1+|ω|²)^(−v−d/2),   v > 0,

where ≍ means bounds above and below by positive constants. Let r be the distance to the nearest old site in that patch, 0 < r ≤ 1. Assume there are old sites within Cr carrying weights with bounded sum of absolute values which reproduce polynomials at the new point through degree p, where p+1 > v. For v < 1 one nearest neighbor suffices. For larger v this requires geometry, possibly a one-sided stencil. Use separate patch models if other patches are independent. The statement needs an appropriate conditional covariance bound if other observations convey extra information.

The exact kriging standard deviation satisfies sᵥ ≍ r^v. For the upper bound evaluate the error variance of that stencil. The Fourier multiplier after subtracting the weighted old exponentials has magnitude at most C min(1,(r|ω|)^(p+1)) by Taylor expansion. Squaring, integrating against Sᵥ and splitting at 1/r gives O(r^(2v)). The kriging predictor minimizes this variance. For the lower bound take a smooth bump φ((·−z)/r) supported inside the empty ball and equal to one at z. Its squared RKHS norm is at most C r^(−2v) by rescaling the Fourier integral of |φ̂ᵣ|²/Sᵥ. Its evaluations vanish on every old row. Cauchy–Schwarz against the residual kernel section gives 1 ≤ ‖φᵣ‖_H sᵥ. Both estimates hold for every realized eligible design.

For two such spectra with the same eligible geometry, s_* ≍ s₀^(v*/v₀). This compares two conditional spreads. If * is the true Gaussian law then the conditional squared risk of using mean m₀ is s_*² + (m_*−m₀)². A bias bound is needed to equate the two rates. The same distinction applies to a log-log fit to individual absolute errors. For a fixed smooth deterministic body there need not be a stochastic conditional variance to begin with.

## Direct identification from predictable local differences

Assume a compact patch, a single Gaussian draw with true index v, and infinitely many distinct predictable rows admitting a uniformly bounded stencil as above with p+1 exceeding the largest candidate index. Use a common predictable stencil mean mₜ and eₜ = yₜ−mₜ. Two facts do the work.

1. Almost surely |eₜ| ≤ Cδ rₜ^(v−δ) for each sufficiently small δ > 0. On compact sets Gaussian samples are uniformly Hölder of every noninteger order below v. Indeed the spectral integral for increments of derivatives of integer order k < v is O(|h|^(2a)) for a < min(1,v−k), by bounding |exp(iωh)−1| by C|ωh|^a. Gaussian moments and the continuity criterion give the exponents with arbitrarily small loss. Taylor subtraction and bounded stencil weights now give the claim uniformly, so site selection cannot invalidate it.
2. Given the past and the query the residual is shifted normal with standard deviation at least c rₜ^v. Its conditional density is bounded by C rₜ^(−v), regardless of the shift. This conditional statement uses predictability. Conditioning retrospectively on all future locations can invalidate it.

Select successively the first eligible new row with rⱼ ≤ 2^(−j), skipping all rows already used. Such rows exist since a compact set has only finitely many insertions at distance above any fixed threshold. The conditional probability of |eⱼ| ≤ rⱼ^(v+δ) is at most C 2^(−jδ). By summability and the first fact, log |eⱼ| / log rⱼ → v almost surely. This holds for each fixed true v. No resets, independent functions or repeated queries are used.

For a deterministic f the first fact by itself only bounds the error above. A pathwise alternative to the second is demonstrable lower variation, for instance |eⱼ| ≥ cδ rⱼ^(v+δ) eventually at the selected stencils for every δ > 0. That condition is substantive. An analytic or polynomial patch, a tangential approach to a singularity or a changing stencil can defeat a purported lower bound.

## Consistent one-step evidence on every eligible row

There is a simple all-row result for the predictive family

    qₜ(b,c) = N(mₜ, c² rₜ^(2b)).

The mean is the same predictable stencil for all exponents. Equivalently use s₀ instead of r and the target exponent becomes v/v₀ when s₀ ≍ r^v₀. This is a Gaussian predictive score, not an assertion that all these one-step means are posterior means of stationary kernels.

Take b,c in compact positive intervals with v in the interior of the b interval. Assume the two facts above and infinitely many eligible rows almost surely. Maximize the sum of one-step log scores, or update a continuous prior with positive mass in every open rectangle. Both select v consistently for every fixed true v. No claim is needed about convergence of the scale c.

To see this, index by eligible rows and write xₜ = −log rₜ → ∞. Apart from a constant the score is

    b xₜ − log c − eₜ² exp(2b xₜ)/(2c²).

Fix small ε > 0. Compare every outside candidate |b−v| ≥ ε to every comparator b' in [v−ε/2,v−ε/4]. Comparator penalties vanish uniformly by the first fact. Candidates b ≤ v−ε lose at least εxₜ/2−O(1) per row eventually. For b ≥ v+ε the penalty is at least C exp(εxₜ) outside Eₜ = {|eₜ| ≤ rₜ^(v+ε/2)}. This beats all linear score gains. On Eₜ a gain is at most C(1+xₜ) eventually. The conditional probability of Eₜ is at most C exp(−εxₜ/2). Thus Zₜ = (1+xₜ)1_{Eₜ} has uniformly bounded conditional second moment and conditional mean tending to zero. The average of Zₜ tends to zero by the martingale strong law, obtained by summing the centered increments divided by t and applying Kronecker's lemma. The outside candidates lose uniformly at least a fixed positive amount on average eventually. This proves the maximizer claim and exponential exclusion by the evidence ratio against the comparator interval. The argument still works pathwise whenever the upper bound and the vanishing exceptional average hold.

## Exact Gaussian model evidence

If the aim is updating full GP laws, use their own means and spreads. For any two candidates * and j the one-step Hellinger affinity of their normal predictors is

    ρₜ = √(2s_*sⱼ/(s_*²+sⱼ²)) exp(−(m_*−mⱼ)²/[4(s_*²+sⱼ²)]).

Under * the product of √(qⱼ/q_*)/ρₜ is a nonnegative mean-one martingale for positive spreads. Its convergence shows that ∑ −log ρₜ = ∞ forces the likelihood ratio to vanish. Common policy factors cancel. Equal exact point masses add no evidence. Mutually singular predictions eliminate the contradicted model on the row almost surely. Different indices under the local geometry above have diverging spread ratios in one direction or the other, so this proves pairwise separation and finite-model selection even if the means differ.

For a continuous hyperprior supported on indices admitting the identification argument almost surely, the index is a measurable function of the infinite observed transcript by the local-difference limit. For each rational threshold u the posterior CDF is the conditional expectation of 1_{v≤u} given that transcript so far. Martingale convergence gives the true indicator at all rational thresholds simultaneously. Hence exact posterior concentration holds for hyperprior-almost every truth. This qualification differs from the every-fixed-v guarantee for the common-stencil predictive score. Pairwise separation alone does not give a uniform continuous-family theorem.

What is identified is a restricted high-frequency decay index. Kernels agreeing on every accessible pair induce identical transcript laws under the same policy. For example k((u,t),(u',t')) and k((u,t),(u',t'))+tt' h(u,u') agree along t = 0 for any positive definite h. No one-life score distinguishes unobserved transverse behavior there.

## Contacts

For two unresolved regimes with probabilities p, 1−p, use the total variance

    p s₁² + (1−p)s₂² + p(1−p)(m₁−m₂)².

If within-regime standard deviations are of order r^v, the branch gap is of order r^κ and p(1−p) is of order r^γ, the pooled standard deviation has exponent min(v,κ+γ/2). A jump has κ = 0. A generic first-derivative kink crossed transversely has κ = 1. The visitation geometry and mode uncertainty affect γ. Known regimes permit separate one-sided stencils if there are enough observations. For an unknown boundary the conditional predictive mixture must be scored before observing the mode. A pooled error exponent can describe contact ambiguity without measuring the local spectrum of either patch.

## Stronger result for exact evidence at every fixed true index

Here is a uniform argument that removes the prior-almost-everywhere qualification for a concrete continuous family. The nets below are solely a device in the proof.

Let v range over a compact positive interval [a,b]. Use a common known mean and stationary spectra Sᵥ(ω) = c(v)(1+|ω|²)^(−v−d/2), where c is positive and continuously differentiable. Fix any true v₀ in the interval. Use exact GP predictive likelihoods on a compact patch, with infinitely many distinct predictable sites almost surely. Remove exact repeats. Set r₁ = 1 and for each later row let rᵢ be the nearest previous distance capped at one. Write

    xᵢ = −log rᵢ,   Aₙ = n + ∑ᵢ xᵢ,   Iₙ = ∑ᵢ eligible xᵢ.

Eligible rows admit a common bounded local polynomial stencil with p+1 > b. Suppose Iₙ/log Aₙ → ∞ almost surely. This holds in particular when all but finitely many rows qualify, since compactness forces rᵢ → 0. No lower bound on spacing is imposed. Then exact prequential maximum likelihood is strongly consistent for v₀, as is the posterior under a continuous density positive near v₀.

**Separation on all nets at once.** For any fixed ε > 0, on eligible rows and |v−v₀| ≥ ε/2 the two-sided uniform spread bounds give ρᵢ(v) ≤ C exp(−ε xᵢ/4). Other affinities are at most one. Since the average xᵢ over eligible rows tends to infinity, eventually log ∏ρᵢ ≤ −ε Iₙ/8 uniformly on this set. Let Lₙ(v) be the likelihood of the observed adaptive transcript, omitting common policy factors. For each level j ≥ 0 take the 2^j+1 equally spaced parameters in [a,b]. Average

    Mₙ(v) = √(Lₙ(v)/Lₙ(v₀)) / ∏ᵢρᵢ(v)

over that net and mix levels with weights 2^(−j−1). The mixture is a mean-one nonnegative martingale under the fixed v₀ and is almost surely bounded over all n. Thus log Mₙ(v) ≤ O_ω(1)+O(j) simultaneously for every net point and every n. At the first level with mesh at most Aₙ^(−3), j = O(log Aₙ). All net points at least ε/2 from truth eventually have log likelihood ratio at most −ε Iₙ/8, with room to spare. Taking a data-dependent level is valid because the bound holds simultaneously.

**Relative variation of the covariance.** At the observed sites let Kᵥ be the covariance matrix, q = minᵢ rᵢ. The lower empty-ball argument applies to each point given all the others, so every diagonal entry of Kᵥ⁻¹ is at most C q^(−2v). Consequently Kᵥ ≥ c q^(2v) Id/n in quadratic form order, uniformly in v. For R = 2 n^(1/a)/q and any vector u,

    |uᵀ K'ᵥ u| ≤ C(1+log R) uᵀ Kᵥ u ≤ C Aₙ uᵀ Kᵥ u.

Indeed differentiation multiplies Sᵥ by c'(v)/c(v)−log(1+|ω|²), giving the relative bound directly up to frequency R. On the remaining tail the squared Fourier sum is bounded by n ‖u‖². The derivative tail is at most C n ‖u‖² R^(−2v)(1+log R), dominated by the displayed bound since R^(−2v) ≤ n^(−2) q^(2v). All these inequalities are pathwise.

**Passage to continuous likelihood.** Integrate the relative derivative bound across |v−w| ≤ Aₙ^(−3). Covariances and their inverses lie within factors exp(±C/Aₙ²), and their log determinants differ by at most C n/Aₙ². In particular Qᵥ = yᵀKᵥ⁻¹y, with the common mean subtracted, changes by the same relative factors. The pointwise factorization

    2 log Lₙ(v) = −n log(2π) − log det Kᵥ − Qᵥ

holds for the realized design by successive Gaussian conditioning. It does not assert that the outputs given the entire adaptively chosen design are jointly Gaussian. Uniformly |log det Kᵥ| = |∑ᵢ log sᵥᵢ²| ≤ C Aₙ by the empty-ball lower bound and bounded marginal variances. At truth Qᵥ₀/n → 1 almost surely since standardized conditional innovations are independent standard normals. Thus any candidate with log likelihood at least log Lₙ(v₀)−ε Iₙ/16 has Qᵥ = O(Aₙ). Its log likelihood differs by o(1) from that at its nearest net point. The net separation proves that eventually no such contender is ε or more from truth. This gives strong consistency. The same comparison across a radius Aₙ^(−3) of v₀ gives a posterior denominator at least a constant times Aₙ^(−3) Lₙ(v₀) exp(−o(1)), proving posterior concentration.

This is an identification theorem under one specified stochastic law for a single unknown function. It says nothing universal about a deterministic body outside that law. In particular a fixed path with one anomalously tiny gap can carry large apparent evidence about roughness. The theorem requires sufficiently many geometrically informative observations relative to the logarithm of the design term Aₙ.

## Exact continuous maximum likelihood without any stencil or spacing condition

In fact there is a stronger and shorter result for maximum likelihood. Let v range over [a,b] inside (0,∞), with base spectrum Sᵥ(ω) = (1+|ω|²)^(−v−d/2). Let the true function be one Gaussian draw of index v₀ and variance multiplier τ₀. Allow an unknown variance multiplier τ in a compact positive interval containing τ₀. A common known mean is subtracted. Assume only infinitely many distinct predictable queries in a fixed compact subset of Euclidean space. The exact continuous prequential maximum-likelihood index converges almost surely to v₀ for every fixed v₀ and τ₀. No geometric coverage of the ambient space is needed.

Write Kᵥ for the base covariance matrix on the first n observed queries, D(v) = log det Kᵥ, Q(v) = yᵀ Kᵥ⁻¹ y. All depend on n. First establish a purely geometric fact.

**Nested-sequence proof.** Fix v and δ > 0. Let wᵢ be the kriging weights from the previous rows for the base covariance of index v, and sᵥᵢ its predicted standard deviation. Normalize each residual evaluation functional by sᵥᵢ. Its representer hᵢ in the RKHS of Kᵥ has unit norm and is orthogonal to all earlier representers by Gram–Schmidt. Put

    Tᵢ(ω) = [exp(iω·zᵢ) − ∑ⱼ<ᵢ wᵢⱼ exp(iω·zⱼ)] / sᵥᵢ.

The integral of |Tᵢ|² Sᵥ equals one. Using the v-weights as a feasible predictor under v+δ gives

    s²_{v+δ,i}/s²_{v,i} ≤ ∫ |Tᵢ(ω)|² Sᵥ(ω) (1+|ω|²)^(−δ) dω.

For a smooth compactly supported φ equal to one on the entire design region, Tᵢ(ω) is the evaluation of that normalized functional on φ(·)exp(iω·). Bessel's inequality in the complexified RKHS gives

    ∑ᵢ |Tᵢ(ω)|² ≤ ‖φ(·)exp(iω·)‖²_{Hᵥ} ≤ C(1+|ω|²)^(v+d/2).

The last bound follows by translating the rapidly decreasing Fourier transform of φ. For each fixed frequency Tᵢ(ω) tends to zero. On a fixed frequency ball use dominated convergence, and outside radius R bound the displayed integral by (1+R²)^(−δ). Taking R to infinity shows s_{v+δ,i}/s_{v,i} → 0 on every infinite nested sequence of distinct sites. Consequently [D(v)−D(v+δ)]/n → ∞ by the product of the conditional variances. The orthogonality is along the one sequence. An isolated new point near a single old neighbor does not in general give this vanishing ratio when both indices exceed one.

**Uniform determinant proof.** On any finite design instead sum the integral over i ≤ n. The same Bessel bound and frequency split yield

    ∑ᵢ s²_{v+δ,i}/s²_{v,i} ≤ C R^d + n R^(−2δ),   R ≥ 1.

Take R = n^(1/(d+2δ)) and apply the arithmetic-geometric mean inequality. This proves

    D(v)−D(v+δ) ≥ [2δ/(d+2δ)] n log n − C n

uniformly over all distinct sites, including arbitrarily clustered and lower-dimensional designs. All constants may depend on v, δ and the compact region. This proof concerns determinant separation. It need not yield any single power of nearest distance for individual predictions.

**Convexity and a likelihood martingale.** The base matrices decrease with v in positive semidefinite order. Thus D decreases and Q increases. Also D is convex. Indeed, expand the Fourier Gram determinant as

    det Kᵥ = (1/n!) ∫ |det[exp(iωⱼ·zₖ)]|² ∏ⱼ Sᵥ(ωⱼ) dω₁⋯dωₙ.

This identity follows by expanding both determinants and permuting variables. Hölder's inequality gives log convexity because the log spectrum is affine in v. These are pathwise facts about the realized matrices.

For the fixed alternative (v₁,τ₀) with v₁ > v₀ write B = D(v₀)−D(v₁). Let pᵢ and qᵢ be true and alternative one-step conditional densities. For 0 < λ < 1 the conditional expectation of (qᵢ/pᵢ)^λ is at most

    λ^(−1/2) (s_{v₁,i}/s_{v₀,i})^(1−λ).

To verify, bound pᵢ^(1−λ) by its supremum and integrate qᵢ^λ. The common τ₀ cancels. Dividing each likelihood increment to this power by its exact conditional expectation gives a mean-one nonnegative product martingale. It is bounded almost surely over all n. Thus

    λ log [L(v₁,τ₀)/L(v₀,τ₀)] ≤ −(1−λ)B/2 − n(log λ)/2 + O_ω(1).

Using 2 log L(v,τ) = −n log(2π) − n log τ − D(v) − Q(v)/τ yields

    Q(v₁)/τ₀ ≥ Q(v₀)/τ₀ + B/λ + n(log λ)/λ − O_ω(1)/λ.

Since B/n → ∞, taking countably many fixed λ decreasing to zero shows Q(v₁)/B → ∞ almost surely. The argument uses the one-step conditional laws. It never treats the outputs as Gaussian conditional on the whole future adaptive design.

**Exclude both tails.** We have Q(v₀)/τ₀ ∼ n almost surely by Gaussian conditional innovations. For v ≤ v₀−ε, monotonicity gives D(v)−D(v₀) ≥ D(v₀−ε)−D(v₀), which dominates n. The log likelihood loss follows uniformly since Q(v)/τ ≥ 0 and log τ is bounded. For v ≥ v₀+ε set v₁ = v₀+ε. Convexity gives

    D(v₀)−D(v) ≤ [(b−v₀)/ε] [D(v₀)−D(v₁)].

But Q(v)/τ ≥ Q(v₁)/τ_max dominates the right side almost surely by the martingale result. Excluding both tails for countably many ε proves the theorem. Empty tails at the endpoints are ignored. Multipliers depending continuously on v and bounded away from zero and infinity are also covered. Fixed length scales from a bounded positive interval can be allowed by uniform spectral comparison if the ordered base family uses the true length scale. No consistency of the length scale is implied.

The bounded multiplier matters to this proof. Profiling τ over all positive real values gives τ̂(v)=Q(v)/n and replaces the quadratic penalty by n log Q(v). The preceding bounded-multiplier argument alone does not justify that procedure.

**Sharp determinant lower bound via differentiation.** The preceding rates improve on a single fixed compact region. For every v in a fixed compact index interval the Fourier weight

    Wᵥ(ω) = Sᵥ(ω) ∑ᵢ≤ₙ |Tᵢ(ω)|²

has integral n and is bounded above by a common constant C by Bessel and the cutoff. The shifted cutoff norm is uniform on this interval by rapid Fourier decay. At fixed design, −D'(v) = tr(Kᵥ⁻¹(−K'ᵥ)) = ∫ log(1+|ω|²) Wᵥ(ω) dω. The normalized residual rows are a triangular matrix H with H Kᵥ H* = Id, hence H* H = Kᵥ⁻¹, which proves the trace identity without differentiating the weights. For t ≥ 0 the Wᵥ-mass of log(1+|ω|²) ≤ t is at most C' exp(dt/2) by volume. Integrate the remaining mass from zero to (2/d) log n. This gives

    −D'(v) ≥ (2/d)n log n − O(n),
    D(v)−D(v+δ) ≥ (2δ/d)n log n − O(δ n).

Constants are uniform for distinct designs contained in the same compact region and indices in the same compact positive interval. This supplies the determinant separation needed for exact maximum-likelihood consistency without the individual-ratio argument.

## Unknown overall scale

There are three different statements.

**Prefix normalization without bounds.** Estimate τ̃(v) = Qₘ(v)/m from any fixed finite prefix of m distinct sites. Score subsequent one-step predictions with this fixed scale at each index. Almost surely, the observed finite nonzero prefix makes τ̃(v) continuous and bounded above and below on [a,b], with random positive bounds. At v₀ the scale mismatch costs O_ω(n) compared to the oracle likelihood and the omitted prefix log likelihood is bounded uniformly in v. Both tails in the bounded-scale proof lose more than O(n) uniformly. Thus this selects v₀ consistently for every fixed positive true scale without spacing assumptions or preset bounds. It does not claim consistent scale estimation from a fixed prefix.

**Expanding profile range.** Maximize the exact likelihood over all indices and, at sample n, all τ in [1/log(n+2),log(n+2)]. Any deterministic intervals eventually covering each positive scale with sup |log τ| = o(log n) work. The rougher tail loses by the sharp determinant bound. For the smoother tail with v₁ = v₀+ε, set λₙ = n^(−ε/d) for n ≥ 2. Each fractional-affinity martingale with that fixed λₙ has expectation one at its own terminal time n. Markov's inequality and summability give an almost sure eventual bound n² at those terminal times. The preceding inequality now gives

    Q(v₁)/τ₀ ≥ [B − (ε/d)n log n − 4 log n]/λₙ ≥ (1/3) n^(ε/d) B

eventually, using B ≥ (2ε/d)n log n − O(n). Convexity bounds the total determinant advantage by a constant times B, and every allowed upper scale grows subpolynomially. This proves consistency on arbitrary distinct compact adaptive paths, for any fixed positive true scale. It uses expanding ranges in the optimization and does not assert that the full unrestricted optimizer lies inside them.

**Fully unrestricted profiling with a spacing hypothesis.** Suppose qₙ, the minimum pair distance capped at one, satisfies −log qₙ = O_ω(n^K) eventually for some fixed finite K. This permits exponentially close sites. Then the ordinary unrestricted profile τ̂(v) = Q(v)/n gives a strongly consistent maximum-likelihood index.

For the proof put u = log(τ/τ₀), dᵢ(v) = log(sᵥᵢ²/sᵥ₀ᵢ²). The negative log affinity for this alternative, even ignoring the predictive mean differences, is at least

    Hₙ(v,u) = (1/2) ∑ᵢ log cosh((u+dᵢ(v))/2).

Uniformly for |v−v₀| ≥ ε and all u, Hₙ(v,u)/(log n+|u|) → ∞. For |u| ≤ (ε/d) log n this follows from Jensen's inequality, ∑ᵢdᵢ(v) = D(v)−D(v₀), and the sharp determinant bound, giving cost of order at least n log n. Otherwise use the first m rows. For any fixed m the quantities dᵢ(v) for i ≤ m are uniformly bounded on the compact index interval on the realized path. Hence eventually those m rows cost at least m|u|/8, and m is arbitrary.

To pass from pointwise martingales to the continuous profile, at resolution 2^(−j) average the affinity-normalized martingales on a uniform index net and scale-log net covering |u| ≤ 2^j. The number of points is O(2^(3j)). Mix levels with summable weights proportional to 2^(−j). The nonnegative mixture is bounded almost surely, giving simultaneous log martingale bounds O_ω(1)+O(j). At any j = O(log n), the uniform affinity loss above dominates these terms on the wrong-index nets.

The profile log scale lies within a random polynomial range uniformly in v. Indeed Q(v) is bounded below by the first nonzero observation's squared residual divided by its marginal variance, while the inverse trace bound gives Q(v) ≤ C n qₙ^(−2b) ‖y‖². The compact-patch Gaussian path is bounded almost surely. The relative covariance derivative established earlier is O(1+log n+log(1/qₙ)), also polynomial. Choose a sufficiently fine polynomial mesh, for example resolution n^(−K−4) when K ≥ 1, with range large enough to cover the profile. Nearby net parameters change log det K and n log τ by o(1), while Q(v)/τ equals n at the profile and changes by a factor exp(o(1/n)). Hence every profile likelihood differs by o(1) in log score from that at some net point. The preceding affinity separation excludes both wrong tails uniformly. This last proof uses the spacing hypothesis only to bound the cost of the continuous net. It is not evidence that the hypothesis is necessary.

## What the evidence selects on every deterministic trajectory

There is a pathwise version that neither assumes a Gaussian truth nor requires a limiting smoothness. Use the ordered base spectra above on one fixed compact region with any infinite nested sequence of distinct sites and arbitrary real outputs after subtracting a common known mean. For each n define

    Aₙ(v) = −Dₙ'(v),
    Qₙ(v) = yᵀKᵥ⁻¹y = ∑ᵢ≤ₙ eᵥᵢ²/sᵥᵢ².

Aₙ decreases in v by convexity and is at least (2/d)n log n − O(n) uniformly, while Qₙ increases. Let tₙ be the clipped crossing of Qₙ(v) with Aₙ(v), the infimum of indices with Qₙ ≥ Aₙ and b if that set is empty. Then

* any exact prequential maximum-likelihood index with a fixed or bounded positive scale satisfies |v̂ₙ−tₙ| → 0,
* a continuous full-support prior on the index, with scale restricted to a compact positive interval, gives posterior mass tending to zero outside every fixed-radius neighborhood of tₙ.

The same is true if the allowed scale is fixed separately at each index and uniformly bounded above and below. The conclusion holds even if tₙ fails to converge. The crossing is a criterion for asymptotic location, not the finite-sample first-order condition. Replacing Aₙ by any fixed positive multiple gives the same tracking conclusion.

**Compact-interpolant lemma.** For fixed v < w, whenever Qₙ(w) → ∞, one has Qₙ(v) = o(Qₙ(w)). To prove it use the minimum-norm w-interpolant gₙ = ∑ᵢ≤ₙ aᵢ hᵢ, where hᵢ are the orthonormal normalized residual sections for w and aᵢ = e_{w,i}/s_{w,i}. These coefficients do not depend on the final sample size. The coefficients βₙᵢ = aᵢ/√Qₙ(w), extended by zero for i > n, have squared sum one and tend to zero coordinatewise. They therefore converge weakly to zero in the sequence Hilbert space. By the same Fourier representation as in the nested-sequence proof,

    ‖gₙ‖²_{Hᵥ}/Qₙ(w)
      = ∫ |∑ᵢ βₙᵢ Tᵢ(ω)|² S_w(ω) (1+|ω|²)^(−(w−v)) dω.

Complex conjugations have no effect on the modulus. At each frequency the sequence of Tᵢ is square summable by Bessel, so the integrand tends to zero. On bounded frequency regions the Bessel bound supplies an integrable majorant. The integral outside radius R is at most (1+R²)^(−(w−v)), since the normalized w-norm equals one. Hence the displayed ratio tends to zero. The same gₙ interpolates at index v and Qₙ(v) ≤ ‖gₙ‖²_{Hᵥ}, proving the lemma. If Qₙ(w) does not diverge it is bounded because minimum interpolation norms are nondecreasing in n.

**Tracking proof.** Take any subsequence on which tₙ → t. Consider ε > 0, ignoring tails outside [a,b]. For v ≤ t−ε compare against the fixed interval [t−ε/2,t−ε/4]. Put u = t−ε/4 and choose w strictly between u and t. Eventually Qₙ(w) ≤ Aₙ(w). If Qₙ(w) stays bounded, Qₙ(u) = o(Aₙ(w)) by the uniform lower bound on Aₙ. Otherwise the lemma gives the same conclusion. Every rough candidate loses at least (ε/2)Aₙ(w) in log determinant against every comparator. This dominates both the comparator's quadratic penalty and the O(n) scale terms.

For v ≥ t+ε choose t < w < u < t+ε and compare against [w,u]. Eventually Qₙ(w) ≥ Aₙ(w) → ∞. The lemma gives Qₙ(u) = o(Qₙ(t+ε)), while the entire determinant advantage of any smooth candidate is at most (b−a)Aₙ(w) ≤ (b−a)Qₙ(u). These terms and the O(n) scale terms are dominated by the candidate's quadratic cost, even with bounded scale variation. Thus both tails lose uniformly by a diverging amount to fixed comparator intervals of positive prior mass. This proves both claims along each subsequence with a limit of tₙ, and compactness gives the full statement.

**Identification under a true Gaussian law.** The bounded-scale GP proof above now yields posterior consistency for every fixed true index, without a spacing condition, and the same conclusion for the maximum-likelihood index. Indeed Qₙ(v₀) = O(n) almost surely and for any fixed ε > 0 with v₀+ε ≤ b the fractional-affinity inequality gives

    Qₙ(v₀+ε) ≫ Dₙ(v₀)−Dₙ(v₀+ε) ≥ ε Aₙ(v₀+ε),

where ≫ here means the ratio tends to infinity. This brackets tₙ at v₀ almost surely. The deterministic result describes the selected index on a fixed body outside the Gaussian model. Interpreting that index as physical smoothness, or as a power governing future errors, needs additional assumptions about the body's variation along the observed queries.
