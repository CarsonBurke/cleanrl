# A frozen Gaussian forecast on rows selected by later information

**Question.** At a checkpoint a belief gives a mean response and a covariance function. The learner goes on acting and writing. Several episodes later it sums the errors of that original mean, evaluated at the inputs it actually chose. Can using later information to choose the inputs account for a large squared error divided by the original variance of the sum?

The following bound tests that original ratio. It uses the dimensions informed by observations since the checkpoint. It allows a Gaussian process of infinite rank. It requires neither an input norm bound nor a finite menu of inputs.

## 1. Conditional experiment

Condition on all information available at the freeze. Include in this conditioning any fitted features, hyperparameters, preprocessing and private randomness already known. Subtract the frozen mean μ from each later response, without refitting the mean in the statistic. The Gaussian hypothesis to be tested is

    y_i = observed_i − μ(x_i) = f(x_i) + ε_i,
    f ∼ GP(0,k),       ε_i independent N(0,σ²),       σ²>0.                       (1)

The noises are independent of the fixed latent function. Its conditional covariance k is that **after** the training information, at the freeze. This is a hypothesis about the conditional law, not a consequence of estimating hyperparameters by evidence.

Each x_i is fixed before seeing its own response. It may depend arbitrarily on earlier data, including the learner's full sequence of writes, and on fresh private randomness independent of the unknowns. Formally, given the information through choosing x_i, y_i must have the usual one-step Gaussian conditional distribution given the previous observed pairs. A sufficient setup has no extra information about future responses in the input selection mechanism once those pairs are given. A side channel may depend on an observed response, but must then supply no further information about the unknowns. If a landing informs pay weights beyond the pay itself, use the joint law, or include the informative channel explicitly. Even a channel revealing the noise in a previous pay can break the scalar assumption. Legality of an action before the row is necessary but does not by itself imply this assumption.

Take all n informative rows after the freeze through the end of the tested sum. A fixed vector a selects the block of interest. For one episode a is its indicator, with zero entries on the preceding episodes. Set

    K_ij = k(x_i,x_j),         Σ = K+σ²I,
    R = a′y,                  V = a′Σa,
    T = R²/V,                 ℓ = a′Ka/V.                                      (2)

The sum, including its time or indices and any nonconstant coefficients, is specified at the freeze. Inputs within it can be adaptive. One may test multiple prespecified blocks as below. Selection of a particularly striking block after looking at its outcome requires accounting for that selection.

No particular input distribution, cardinality or bound on size is assumed. Kernel values must be finite, the Gaussian conditionals measurable and defined, and the fixed sum nontrivial. With continuous commands and a random function, use a jointly measurable version appropriate to the sequential observations. We do **not** assert that y conditional on the final input sequence has law N(0,Σ). Seeing which inputs were chosen can reveal earlier responses.

## 2. The bound

For numbers u,v>0 fixed before the responses, define

    Γ(u) = log det[(1+u)K+σ²I] − log det[K+σ²I]
         = Σ_j log(1+u λ_j/(λ_j+σ²))
         ≤ u d_read,                 d_read = tr[K(K+σ²I)⁻¹],                  (3)

where λ_j are the eigenvalues of K. Γ and ℓ are **evaluated on the realized inputs**. Under (1), for 0<δ<1, with probability at least 1−δ,

    T ≤ (1 + ℓ/u + (1−ℓ)/v) [Γ(u) + log(1+v) + 2 log(1/δ)].                      (4)

This is a joint probability statement about the random design and errors, conditional on the freeze. It never subtracts a revised mean from R. Setting v=u removes the dependence on ℓ. Separating u and v can help when latent uncertainty pays for a small part of V.

In fact the following nonnegative statistic has expectation at most one,

    E_{u,v} = exp{½[T/(1+ℓ/u+(1−ℓ)/v) − Γ(u) − log(1+v)]}.                       (5)

A weighted average over fixed choices of u,v with nonnegative weights summing to one is valid, as is replacing Γ by any pointwise upper bound. Choosing the most favorable pair after seeing the observations without accounting for the choice need not be valid. The numbers u,v are parameters of the statistical proof. They do not enter the learner or change the forecast.

### Proof by the likelihood of the observed rows

Let B=aa′/(a′a) be the projection onto the tested direction. In the proof compare (1) to the Gaussian experiment with covariance

    Σ₁ = Σ + Δ,                 Δ=uK+vσ²B.

This scales the latent covariance by 1+u and adds variance in one fixed direction of the noise. This algebra requires no alternative data and no new actions. At each time use the same design rule applied to the actual past. The conditional Gaussian densities of the observations exist under both experiments. Their ratio, multiplied along the observed sequence, has expectation one under (1) by conditioning a row at a time. The preceding design factors cancel. By triangular factorization the product is exactly

    M = exp{½[y′(Σ⁻¹−Σ₁⁻¹)y − log det Σ₁ + log det Σ]}.                        (6)

For a prefix of the experiment use the corresponding principal block of B with its **original** normalization. This ensures consistency. The determinant identity for adaptive designs follows because for the realized list of inputs each successive Schur complement is exactly the conditional variance used on its row. It is not a conditioning argument given that list.

To bound the quadratic in (6) let b=Σ^½a, z=Σ^−½ y and D=Σ^−½ Δ Σ^−½. Then

    y′(Σ⁻¹−Σ₁⁻¹)y = z′D(I+D)⁻¹z,          a′y=b′z.

Since Σa=Ka+σ²Ba, the vector b lies in the range of D. Cauchy on that range gives

    (a′y)² ≤ z′D(I+D)⁻¹z [ b′b + b′D⁺b ].

To see the price of b′D⁺b, factor D=LL′ with

    L = Σ^−½ [ √u K^½ ,  √v σ B ].

A solution of Lc=b is the stacked vector c=(K^½ a/√u, σa/√v). Its squared norm bounds the minimum squared norm b′D⁺b. Thus the bracket is at most V(1+ℓ/u+(1−ℓ)/v). The determinant lemma gives

    log det Σ₁ − log det Σ
       = Γ(u) + log[1+vσ² a′((1+u)K+σ²I)⁻¹a/(a′a)]
       ≤ Γ(u) + log(1+v).                                                      (7)

Using the exact second term is valid and can be sharper. Equations (6)–(7) imply M≥E_{u,v} pointwise. Taking expectations and applying Markov gives (4).

### Several episodes

For J fixed disjoint episode indicators, let B be the projection on their span. Replace log(1+v) by J log(1+v). The same event controls **all** their ratios at the common end. Indeed the proof controls every a in that fixed span by one quadratic. For a direct bound on their mean replace ℓ by the mean of their shares in (4), since the coefficient is affine in ℓ. The respective ratios use the original V of each episode. Alternatively apply (5) separately up to each episode end and average those statistics, which need not be independent. The result still has expectation at most one. A union bound is another option for simultaneous individual reporting.

For a fixed alternative designed from the start one can also use the maximal inequality for the nonnegative likelihood ratio process. One may include already completed block directions in the range of its fixed noise projection. An alternative redesigned for the most surprising stopping time is not covered by this observation.

## 3. Exactly what to retain from a kernel fit

For the notation in unsure_features.py, let X be the fixed training inputs, L the Cholesky factor of their regularized training Gram, and X_e the inputs of a later episode. The fitted network kernel before conditioning on training rows is κ. For each e compute

    k_e = κ(X_e,X),                   own_e = κ(X_e,X_e),
    W_e = L⁻¹ k_e′,                   K_ee = own_e − W_e′ W_e,
    K_ef = κ(X_e,X_f) − W_e′ W_f.

The script calls W_e by the name V. Work in its unscaled output units by using y=(observed−forecast)/√size and σ²=noise, including the stated diagonal term if it is part of the belief. Equivalently multiply both the covariance and noise variance by size. A purely numerical jitter added for a solve must not silently become a new physical uncertainty.

For an episode of length m_e only its own block is needed for (2),

    t_e = 1′K_ee 1 = sum(own_e) − ‖W_e 1‖²,
    V_e = t_e + m_e σ²,                       ℓ_e=t_e/V_e.

In these units the script's far is V_e times size. The existing numerator and denominator for T need no change. For exact Γ use the full posterior Gram K on all informative observations since the freeze through the tested end, including the cross blocks. **There is no need to form it for the following upper bounds.**

### A sum of episode prices

For any partition of that later tape into blocks e,

    Γ(u;K) ≤ Σ_e Γ(u;K_ee),        d_read(K) ≤ Σ_e d_read(K_ee).                (8)

The price includes all earlier blocks that could have informed the design. In particular a forecast frozen after episodes 0–49, tested on episodes 87–91, generally needs the blocks for episodes 50–91. Computing just the reported lag windows is insufficient. Training rows do not count a second time. If the calibration hypothesis is instead explicitly conditional on the full information just before episode 87 with that same frozen mean and covariance, no earlier block is needed, but that is a stronger hypothesis.

Proof of (8). Differentiate log det(σ²I+tK) in t,

    tr K(σ²I+tK)⁻¹ = [n−σ² tr(σ²I+tK)⁻¹]/t.

Each diagonal block of the inverse is at least the inverse of the corresponding diagonal block in positive semidefinite order. This is the Schur complement formula. Hence this derivative is at most the sum of the derivatives using the diagonal blocks separately. Take t=1 for d_read or integrate from 1 to 1+u for Γ.

Thus a single pass suffices. For each scored output use the eigenvalues of the symmetric posterior block K_ee once, accumulate the log(1+u λ/(λ+σ²)) contributions and keep running sums for all the fixed u in (5). This uses at most one later block and the training solve at a time. Check for material loss of positive semidefiniteness in the subtraction before trusting a small variance.

### Without a further matrix decomposition

Even if only diagonal variances and the forecast variance of the sum are available, one can retain two scalars per block,

    t = tr K_ee,               m = block length,             q = (1′K_ee 1)/m.

The notation t here is a trace, distinct from t_e above. Put φ(z)=log(1+u z/(z+σ²)). Then

    Γ(u;K_ee) ≤ φ(q) + (m−1) φ((t−q)/(m−1)).                                 (9)

For m=1 use φ(t) only. The same statement holds with φ(z)=z/(z+σ²) for d_read. Both functions are concave. Choose an orthonormal basis starting with the normalized constant direction in the episode. Each diagonal entry of the rotated matrix is a convex average of its eigenvalues. Jensen gives an upper bound by the sum of φ at the diagonals, and another Jensen on the last m−1 entries finishes the proof. Without q use mφ(t/m). Neither of these upper bounds needs the full weight covariance or a cross-episode kernel matrix.

For the script, tr K_ee=sum(own_e.diagonal())−‖W_e‖²_F and q=t_e/m. Both reductions already occur when computing the forecast variances. Bound (9) is deliberately conservative when strong correlations lie outside the constant direction. Bound (8) can be loose when many episodes test nearly the same directions.

## 4. Finite-dimensional version and the noise share

If the latent error has the form f(x)=φ(x)′ξ with ξ a standard normal d-vector, form B₀=Σ_i φ(x_i)φ(x_i)′/σ² on the post-freeze rows. Then d_read=tr B₀(I+B₀)⁻¹ and Γ(u)=log det[I+(1+u)B₀]−log det[I+B₀]. These follow from the common nonzero eigenvalues of a matrix times its transpose in the two orders. In original coordinates d_read=tr[I−C₀^−½ C_after C₀^−½] on the supported prior directions, where C₀ is the frozen covariance and C_after is the posterior covariance after the later rows. This matrix is used to measure the price of selection only. The center and denominator of the tested forecast are still frozen.

There is a direct finite-rank ceiling as well. With g=Σ a_i φ(x_i), s=σ‖a‖ and Z=a′ε/s,

    R = g′ξ+s Z,        V = ‖g‖²+s²,        T ≤ ‖ξ‖²+Z².

For a fixed schedule the last sum is χ² on d+1 degrees of freedom. This is domination by a random variable, not a deterministic cutoff. It does not require g to be independent of ξ or Z. If the noise is exactly absent the corresponding finite-rank bound uses χ²_d on the latent directions alone, and zero variance requires zero miss. For J disjoint fixed episodes the mean ratio is at most χ²_d+χ²_J/J with independent terms. A useful additional pathwise inequality for their mean is

    mean T_j ≤ [√(mean ℓ_j · ‖ξ‖²) + √(Σ_j Z_j²/J)]².

It follows by applying Cauchy to the latent component and the triangle inequality in episode space. The realized shares may be random. Use simultaneous bounds on the two chi-squares, without conditioning on those shares. A large white-noise share sharply reduces what selecting directions of a persistent latent error could have achieved.

The number of training rows in a kernel regression is generally **not** d. Even after conditioning on a finite training set, new evaluations of a full Gaussian field can contain independent residual directions. Equations (3)–(9) use the conditional covariance of the actual later observations and do not identify its rank with the training count.
