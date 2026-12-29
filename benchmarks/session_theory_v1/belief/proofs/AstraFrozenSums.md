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

## 5. What selection can and cannot explain

### One later row can incur the full price

Take a body with no choices. Its first d inputs are the basis vectors. The corresponding observations are y_i=θ_i+ε_i with θ standard Gaussian in d dimensions and the white errors of (1). The body then goes to x=y/‖y‖, using any fixed unit vector in the probability-zero case y=0. Only this last row x′θ+ε is scored. All inputs have unit norm and each was determined before its response. The frozen mean is zero and the frozen variance 1+σ².

Given y, θ has mean y/(1+σ²) and covariance σ²I/(1+σ²). The expected ratio on the last row is therefore

    E T = 1 + (d−1)/(1+σ²)².

As σ² decreases to zero it approaches d. At zero the ratio is exactly ‖θ‖². The Gram of the scored block is one-dimensional. Thus previsibility of the inputs alone does not make the frozen ratio have expectation one, or permit charging only the last block. A small effective dimension since freeze, a small latent share, or restrictions on the directions accessible to the later course can help. The theorem is an upper bound and can be loose. For instance, if K=κI for every realized path, each response is independent new information and T is exactly χ²₁ despite a large trace in (3).

### Exactly which covariance is needed

In a finite Gaussian model write the standardized unknowns including the tested noise direction as G, with covariance I at the freeze, and R=b′G, V=b′b. Let X record the selected design. Correct conditional first and second moments for this particular frozen projection require

    b′ E[G | X]=0,           b′ E[GG′ | X] b = b′b.

Selection can invalidate either statement even if the original prior was exactly right. The Gaussian field bound above does not assume these equalities after selection. For externally supplied fixed rows the projected variance only needs the scalar quadratic form for that direction. A law that must price all sums exactly needs its covariance on the span of the queries. If it must price all single queries and all their pair sums, polarization recovers every pairwise covariance from these variances. In general there is no diagonal shortcut for this requirement. A low-rank factor, a kernel, or a structured conditional law can represent the needed covariance without storing a dense matrix in weight space.

A weaker requirement for an upper bound is a dominating covariance on the specified query subspace, together with a law controlling selection. For example suppose residual uncertainty is bounded by τ² in spectral norm on the unrepresented directions. Let b_r be the residual feature vector of a fixed sum and V₀ its variance from the represented part. Zero cross-covariance permits the upper variance V₀+τ²‖b_r‖². With unknown cross-covariance use (√V₀+τ‖b_r‖)² by Cauchy. A bound on residual **pointwise** variances alone allows perfect alignment of the residuals. With pointwise standard deviations s_i the safe contribution to the variance of a fixed sum can then be as large as (Σ_i |a_i|s_i)². These statements concern a fixed query. They do not undo the selection effect.

### What a one-row write can explain about the original sum

Let S_i=Σ_{j≤i}a_j y_j with S₀=0. Suppose, before response i, the belief can give the revised conditional mean m_i and variance v_i of the **original** residual y_i. These need not equal zero and k(x_i,x_i)+σ². Let V_i be the original frozen covariance quadratic for the partial sum, at the inputs realized so far. Its increment is known before the current response,

    ΔV_i = a_i²[k(x_i,x_i)+σ²] + 2a_i Σ_{j<i} a_j k(x_i,x_j).

Write

    B_i = 2 S_{i−1} a_i m_i + a_i²(m_i²+v_i) − ΔV_i.

Assume the conditional moments are accurate and the displayed terms integrable, for example E[S_i²+V_i]<∞ at every fixed i with deterministic sum weights. Then S_n²−V_n−Σ_i B_i is a martingale from zero. Indeed B_i is the conditional expectation of the corresponding increment of S_i²−V_i. For conditionally Gaussian responses the conditional variance of that centered increment is

    4a_i² (S_{i−1}+a_i m_i)² v_i + 2a_i⁴ v_i².

The identity follows by writing y_i=m_i+√v_i z_i and using the orthogonality of z_i and z_i²−1. In particular E[S_n²−V_n]=EΣ B_i. This is not in general a formula for E[S_n²/V_n] since V_n can be random. It separates the predictable change in a squared sum from the uncertainty in the next response using scalar reads. It does not independently validate the original variance, which cancels algebraically after this compensation.

## 6. Scope for the saved data

For a model trained on a subset of the learner's rows, (1) asserts that the fitted law is conditionally valid given everything the learner will use at the freeze. Treating the omitted rows as irrelevant is a substantive assumption. If those rows tell the learner additional facts about the pay function, the assumption fails even if the GP would have been correct for a different observer. A model chosen using episodes 50–51 can be graded prospectively after that choice. Calling those two episodes untouched forecast trials of the selected model would be invalid.

Other model choices matter as well. A permanent miss on a repeated place and command is not independent noise, a joint landing can carry information about pay, and a random start may reveal information about the body. All informative channels must enter the conditioning. When they are observed in a joint Gaussian model, stack them and let a pick out only the pay coordinates of interest. For known nonidentity positive definite noise covariance, whiten in the fixed observations or row blocks, and transform the sum coefficients accordingly. The observation transformation must preserve the chronological filtration.

The bound is a conditional rejection tool for the specified law. An observed ratio below its upper limit does not establish calibration. An exceedance does not isolate which of the law's features, scales, noise structure or information assumptions failed.

## 7. Predictable weights, changing noise and stopping

A sum chosen row by row requires different normalization from (7). Suppose the fixed field still has covariance K. Let the independent standard normal noise on row i be multiplied by a positive scale σ_i chosen before that response. Write N=diag(σ_i²), Σ=K+N, and allow a_i to be chosen before response i as well. Require the corresponding Gaussian conditional hypothesis of §1. Set

    h=Na,      s=a′Na,      V=a′Σa,      R=a′y,
    Γ_N(u)=log det[(1+u)K+N]−log det[K+N].

For fixed u,c>0, with probability at least 1−δ, simultaneously at all prefixes,

    R² ≤ (V+a′Ka/u+c) [Γ_N(u)+log(1+s/c)+2 log(1/δ)].                         (10)

Proof. Replace Δ in (6) by uK+hh′/c. This describes the extra covariance of one scalar Gaussian with predictable coefficient h_i/√c. Each prefix uses the same coefficients on earlier rows. The row densities therefore form a consistent likelihood ratio process even for adaptive a and σ. In the factor proof use Σa=Ka+h. The two blocks cost a′Ka/u+c. The determinant price on the extra column is at most log(1+h′N⁻¹h/c)=log(1+s/c). Now use the nonnegative martingale maximal inequality. Γ_N is exactly (3) for the whitened Gram N^−½ K N^−½ at noise variance one, so the same block bounds apply.

When s is known in advance, setting c=s/v recovers (4) at the chosen end. Substituting a random final s into c would generally invalidate the proof. On this event one may even select an earlier prefix retrospectively. Omitting a row after seeing it and then resuming the sum is not covered.

This also explains when the selection price can be much smaller than a kernel trace suggests. If the law gives a part of the latent variance that is genuinely fresh and independent on every selected row, move that part into N and charge Γ_N only on what remains shared. With pure independent noise, constant variance and a fixed schedule, T has exactly the χ²₁ law. Predictability of a place does not make a permanent, unobserved local effect fresh again on its second visit. The split must be valid for the sequential law, not chosen by inspecting the completed Gram.

### A separate check conditional on the start of the scored episode

Return to constant noise and fixed weights for the scored episode, chosen along with the episode and the test parameters before its outcomes. For predictable weights use (10) conditionally instead. If the joint blocks are available, condition the frozen field on all informative data B between the freeze and the start of episode E. On its realized inputs define

    d_E = K_EB (K_BB+σ²I)⁻¹ y_B,
    K_c = K_EE − K_EB (K_BB+σ²I)⁻¹ K_BE,     V_c = a′(K_c+σ²I)a.

The function being evaluated in d_E was known at the start, even though the chosen evaluation points need not have been. Apply (4) inside that episode, with the conditional covariance K_c and its share ℓ_c. For its ORIGINAL sum,

    |R| ≤ |a′d_E| + √{V_c (1+ℓ_c/u+(1−ℓ_c)/v)
                              [Γ(u;K_c)+log(1+v)+2 log(1/δ)]}.                   (11)

Here a is restricted to E. This prices past selection by the actual change of mean projected on the selected rows, and subsequent selection by the remaining effective dimension. The first term is essential. The conditional check grants all information revealed before the episode, even a highly improbable earlier event. It complements rather than replaces the full test from the freeze. The per-episode upper bounds (8)–(9) require no cross blocks. The conditional calculation in (11) generally does.

## 8. A shortcut when most of the sum points in directions known at the freeze

Suppose the original kernel has high rank, and we have the scored block but no matrices for intervening blocks. A fixed, low-dimensional projection gives a second test. It uses the **number** of earlier rows, without their values or covariances. The condition that makes it useful concerns the variance of the sum, rather than the variance of the individual rows.

Under (1), fix r supported Gaussian directions of the field at the freeze. For instance, fix a single linear functional such as the average of the latent errors over the training inputs. Whiten these coordinates into U with law N(0,I_r). The field then has the decomposition

    f(x)=b(x)′U+g(x),          U independent of g,          Cov(g)=k_res.

Here b(x)=Cov(U,f(x)). The directions can depend on the data already known at the freeze. Do not choose them after seeing the later course. As in §1 a selects a fixed episode with n total scalar observations since the freeze through its end. Count any additional informative channels in the joint model. At the realized inputs let

    ζ = a′K_res a / V.

This number is the fraction of the frozen **total sum variance** due to the latent residual, excluding fresh noise. There exist independent chi-squares X and Y with r+1 and n degrees of freedom such that, pathwise,

    √T ≤ √((1−ζ)X) + √(ζ Y).                                                    (12)

Use simultaneous upper quantiles for X,Y. The realized ζ may depend on both. For instance use the 1−δ/2 quantile of each. For a fully explicit, slightly looser choice set t=log(2/δ) and replace each χ²_j by j+2√(jt)+2t. This follows by Chernoff's inequality using log E exp(λ(χ²_j−j)) ≤ jλ²/(1−2λ) at λ=√t/(√j+2√t). Without fresh noise the first term needs r degrees of freedom, with deterministic zero if r=0.

**Proof.** Use the generative interpretation in §1. Condition on U, all future independent row noises, and the independent random numbers the learner and design use. The remaining input sequence is predictable from past evaluations of g. Successive noiseless Gaussian conditioning gives

    (g(x_i))_{i≤n} = L_g z,              L_g L_g′=K_res,

where z has independent standard normal entries conditionally on those fixed quantities. The triangular factors on later rows can depend on earlier entries of z. A zero pivot is an exact linear dependence and its column can be zero, with an unused independent standard normal for that coordinate in the proof. This is the usual sequential Gram factorization applied to the latent residual, even though the learner never sees it separately. Equivalently a law specified only by the Gaussian conditionals of §1 has an equivalent representation using independent seeds for the design's actual history kernels and (1). The conditional densities on every prefix agree by the chain rule. No numerical generation is involved.

Now the contribution of g to the sum is bounded by ‖L_g′a‖ ‖z‖ = √(ζ V) ‖z‖. The other contribution is a projection of (U,Z) with Z=a′ε/(σ‖a‖), of squared coefficient norm (1−ζ)V. Thus X=‖U‖²+Z², Y=‖z‖² give (12). This does not condition on the final Gram. The forced example in §5 explains the n in the residual cost.

**Saved rows.** In §3's unscaled notation let C=LL′=κ(X,X)+σ²I for the training inputs X, and take fixed columns P specifying averages of f(X). With A=L⁻¹P and W_e=L⁻¹k_e′, the frozen posterior gives

    C₀ = Cov(P′f(X)) = σ²(P′P−σ² A′A),
    H_e = Cov(f(X_e), P′f(X)) = σ² W_e′ A,
    ζ = [1′K_ee 1 − (H_e′1)′ C₀⁺ (H_e′1)] / V_e,           r=rank C₀.          (13)

These follow by substituting κ(X,X)=C−σ²I in the posterior covariance. Only A and the already used row sum W_e 1 are needed in addition to §3's scalar reductions. A single column of ones in P costs one training triangular solve. For anchors elsewhere use the actual posterior cross-covariances instead. When the training inputs have an additional observation term not included in the later σ², use the training noise in C₀,H_e and the actual later noise in V_e.

The test can help when the unknown part of the episode average is essentially a fixed shared direction, even when many local deviations affect the individual readings. It buys little for large ζ. For illustration, n=42,000, r=1 and δ=.05 give an explicit limit about 35 for T at ζ=10⁻⁴, against a limit above 42,000 if the latent residual accounts for everything. This is a calculation under a stated share, not a measurement on the lives. A small trace of pointwise training error alone does not establish that share.
