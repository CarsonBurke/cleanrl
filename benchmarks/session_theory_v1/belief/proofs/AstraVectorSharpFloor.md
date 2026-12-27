# A sharp asymptotic lower bound from the final vector LQ design

## Statement

An unknown pair θ = (A,B) is drawn once and held fixed. There are d state coordinates and m action coordinates. Starting at a fixed observed x₀, the controller observes xₜ, chooses uₜ, then observes xₜ₊₁. The dynamics and known loss are

    xₜ₊₁ = A xₜ + B uₜ + Zₜ₊₁
    ℓₜ = ‖xₜ₊₁‖² + uₜᵀ R uₜ.

The noises are independent centered Gaussians with known covariance Ω. Both Ω and R are positive definite. A controller may use the entire observed history, the prior, the lifetime T and independent private randomness. It has no other plant-dependent observations. The loss is already determined by the observed transition and action.

Let ℛ_T be the expected excess over the T-step oracle told θ initially. Equivalently average the nonnegative conditional excess at each θ over the prior. Let ℛ★_T be the infimum over all controllers. Assume first that the fixed prior has a continuous positive density π on an open set of stabilizable pairs and assigns that set probability one. Stabilizability means that some feedback L makes the powers of A + B L tend to zero. This includes uniform measure on a full cube of stabilizable plants, ignoring its null boundary. The proof needs neither a common stabilizer nor stability of A.

At each plant define the positive definite stationary value matrix S and related quantities by

    S = I + P,       P = Kᵀ R K + Fᵀ S F
    H = R + Bᵀ S B,       K = −H⁻¹ Bᵀ S A,       F = A + B K
    Σ = F Σ Fᵀ + Ω
    κ = tr(Ω S F Σ Fᵀ S) = ‖Ω¹ᐟ² S F Σ¹ᐟ²‖F².

The feedback convention is u = Kx. Matrix square roots of positive semidefinite matrices are the symmetric positive semidefinite ones. The subscript F on a norm denotes Frobenius norm. Other matrix norms are operator norms.

For every sequence of adaptive controllers, and hence for the optimal Bayes excess,

    liminf ℛ_T / √T ≥ 2m E[√κ],          liminf ℛ★_T / √T ≥ 2m E[√κ].   (1)

More locally, if the prior ν merely dominates π(θ) dθ on an open stabilizable region O with π continuous and positive there, the lower bound is 2m ∫_O π √κ. No condition on the prior outside O is needed for this local statement. The proof allows an infinite right side by taking compact subsets.

The coefficient equals the minimum of the usual matrix allocation expression, as checked at the end. This note proves the lower bound. Attainment requires a separate argument.

## 1. Finite-horizon regret and a stationary prefix

Work on a fixed compact set C inside O. All constants in this section may depend on C and the fixed model data. With j decisions remaining, put

    S₀ = I
    Hⱼ = R + Bᵀ Sⱼ₋₁ B
    Kⱼ = −Hⱼ⁻¹ Bᵀ Sⱼ₋₁ A,        Fⱼ = A + B Kⱼ
    Sⱼ = I + Kⱼᵀ R Kⱼ + Fⱼᵀ Sⱼ₋₁ Fⱼ.

The oracle value at x is xᵀ(Sⱼ − I)x + ∑ₖ₌₀ʲ⁻¹ tr(Ω Sₖ). This follows by completing the square in uᵀ R u + (Ax + Bu)ᵀ Sⱼ₋₁ (Ax + Bu). Telescoping along the actual trajectory gives conditional excess

    ℛ_T(θ) = Eθ ∑_{t<T} (uₜ − Kⱼ xₜ)ᵀ Hⱼ (uₜ − Kⱼ xₜ),       j = T − t.   (2)

We record the uniform stability facts needed below. The minimizing quadratic form is order preserving in the preceding S, so Sⱼ increases from I. On C it is bounded above by hI for some h > 1. Indeed, at each point choose a stabilizing feedback L. Some positive power of A + B L has norm strictly below one, which persists on a neighborhood with a uniform strict margin. On a smaller bounded neighborhood all powers then decay geometrically, grouping them into blocks of that length. The infinite deterministic quadratic cost of using L bounds the finite deterministic optimum, hence bounds Sⱼ − I. A finite cover gives the asserted h.

The limit S solves the stationary equation. For ρ² = 1 − 1/h,

    Fⱼᵀ Sⱼ₋₁ Fⱼ ≤ Sⱼ − I ≤ ρ² Sⱼ,           Fᵀ S F ≤ ρ² S.             (3)

It follows that any k consecutive finite-horizon propagation factors, in the order in which the remaining horizon decreases, have product of norm at most √h ρᵏ. Also ‖Fᵏ‖ ≤ √h ρᵏ. Testing the stationary minimization at Kⱼ gives

    0 ≤ S − Sⱼ ≤ Fⱼᵀ (S − Sⱼ₋₁) Fⱼ.

Iterating proves uniform geometric convergence of Sⱼ, hence also Hⱼ and Kⱼ. The same comparison proves uniqueness among fixed points at least I, since each such point dominates all the iterates. The derivative of the Riccati update in its matrix argument at S is E ↦ Fᵀ E F, by the optimality equation R K + Bᵀ S F = 0. Its powers decay by (3), so the implicit function theorem gives smooth dependence of S and K on θ. The Lyapunov equation for Σ likewise has a unique smooth solution with Σ ≥ Ω.

For a nonnegative random variable Y write E_C Y = ∫_C Eθ Y ν(dθ), with no normalization. It suffices to consider any subsequence on which ℛ_T = O(√T). If the normalized liminf is finite, a subsequence approaching it has this property. In the finite closed loop write eₜ = uₜ − Kⱼ xₜ. Then

    xₜ₊₁ = Fⱼ xₜ + B eₜ + Zₜ₊₁,
    E_C ∑_{t<T} (‖xₜ‖² + ‖uₜ‖²) = O(T + ℛ_T) = O(T).                     (4)

Indeed, (2) controls the energy of eₜ since Hⱼ ≥ R. The input-to-state bound follows by convolution with √h ρᵏ from (3). For a scalar nonnegative input sequence, squaring its convolution by weighted Cauchy–Schwarz and summing costs at most the square of the sum of the weights times the input energy. The expected noise energy is O(T), and the gains are uniformly bounded.

Discard the last ⌈b log T⌉ decisions, and write N = T − ⌈b log T⌉ for the prefix length. Choose b large enough on C. On the prefix set

    J = ∑_{t<N} (uₜ − K xₜ)ᵀ H (uₜ − K xₜ).

The absolute change from the finite-horizon quadratic forms on this prefix is bounded by a constant times ρ raised to T − N times the energy in (4), by uniform geometric convergence. The expected change under E_C is o(√T). Since the omitted terms in (2) are nonnegative,

    ℛ_T ≥ E_C J − o(√T),                    E_C J = O(√T).              (5)

The discarded suffix only serves to compare the two gains. The design below uses the entire retained prefix, including the terminal observation x_N in its likelihood.

## 2. The observed design and its state covariance

Form the empirical matrices from the prefix, all at the observed trajectory,

    X = ∑_{t<N} xₜ xₜᵀ,              V = (X / T)¹ᐟ²
    M = (∑_{t<N} uₜ xₜᵀ) X⁻¹,        wₜ = uₜ − M xₜ
    W = ∑_{t<N} wₜ wₜᵀ.

Use M = 0 if X is singular. We only need the regression identity on the observed event

    G = { X/T ≥ γ I },                 γ = λ_min(Ω) / 2.

On G, ∑ wₜ xₜᵀ = 0. Expanding the square gives the exact pathwise decomposition

    J = tr(H W) + T ‖H¹ᐟ² (M − K) V‖F².                               (6)

In particular (5) implies

    E_C [1_G ‖M − K‖F²] = O(T⁻¹ᐟ²)
    E_C [1_G ‖(M − K) V‖F²] = O(T⁻¹ᐟ²)
    E_C [1_G (1 + ‖M‖F²)] = O(1).                                     (7)

We also have

    X/T → Σ in L¹ under E_C,       V → Σ¹ᐟ² in L² under E_C,
    E_C 1_{Gᶜ} → 0.                                                    (8)

To prove this, couple the actual state to z₀ = x₀, zₜ₊₁ = F zₜ + Zₜ₊₁ with the same innovations. The difference recursion has input B(uₜ − Kxₜ), so (3) and the convolution bound imply ∑_{t<N} ‖xₜ − zₜ‖² ≤ const · J. By (4), (5) and Cauchy–Schwarz, replacing x by z in X/T costs O(T⁻¹ᐟ⁴) in L¹. For z,

    Eθ[zₜ zₜᵀ] = Σ + Fᵗ (x₀ x₀ᵀ − Σ) (Fᵗ)ᵀ.

All fourth moments are uniformly bounded by Gaussianity and (3). Covariances between entries of zₜ zₜᵀ and zₜ₊ₖ zₜ₊ₖᵀ are O(ρ²ᵏ), by conditioning on zₜ and using the same second-moment formula k steps ahead. The empirical second moment of z therefore converges to Σ in L² uniformly on C, since N/T → 1. This proves the first claim in (8). For the second, use continuity of the matrix square root and uniform integrability of ‖V‖F² = tr(X/T) from the first claim. The last claim follows from Σ ≥ Ω. In particular E_C ‖V‖F² = O(1).

## 3. Likelihood directions chosen from the final regression

Fix a smooth nonnegative function g compactly supported in O where κ > 0, with g ≤ π. Choose C as above containing its support and lying in this same open region. In particular π and κ are bounded away from zero on C. The compact set, the prefix cutoff and all constants can be chosen separately for each fixed g. Write E_g Y = ∫ g(θ) Eθ Y dθ.

Fix the private randomness and the observed states x₁,…,x_N on G. The actions, X, M, V, W and membership in G are now constants when differentiating θ. The likelihood L is the product of successive Gaussian transition densities. For standard basis vectors fᵢ in the state space and eₐ in the action space let

    Dᵢₐ = fᵢ eₐᵀ,           ∂ᵢₐ = directional derivative along (−Dᵢₐ M, Dᵢₐ)
    Uᵢₐ = ∂ᵢₐ log L.

The score U is a d × m matrix. These directions are constant in θ at this fixed path. The derivative of the conditional mean at time t is Dᵢₐ wₜ. Therefore

    U = ∑_{t<N} Ω⁻¹ (xₜ₊₁ − A xₜ − B uₜ) wₜᵀ
    ∂ᵢₐ ∂ⱼᵦ log L = −(Ω⁻¹)ᵢⱼ Wₐᵦ.                                    (9)

Although M depends on the final observations, (9) is a pointwise derivative identity for their joint density. We will use integration by parts at that fixed trajectory. We make no claim about a conditional distribution given the final design.

For comparison let ∂ᵢₐ★ be the derivative along (−Dᵢₐ K,Dᵢₐ) at θ. Differentiating the stationary Riccati equation cancels the gain derivatives by optimality. The direct derivative of A + B K at fixed K is zero in this direction, so ∂ᵢₐ★ S = Fᵀ (∂ᵢₐ★ S) F = 0 by (3). Differentiating R K + Bᵀ S F = 0 gives

    ∂ᵢₐ★ K = −H⁻¹ eₐ fᵢᵀ S F
    ‖∂ᵢₐ K − ∂ᵢₐ★ K‖F ≤ const · ‖M − K‖F.                             (10)

The second relation follows from bounded ordinary derivatives of K on C and the difference Dᵢₐ(K − M) in the A component of the directions.

## 4. A matrix square with the exact constant

Introduce the smooth d × d matrix

    Q = S F Σ¹ᐟ² / √κ,                    tr(Ω Q Qᵀ) = 1.

At the fixed path, compare the two m × d matrices

    Y = √T H¹ᐟ² (M − K) V,              Z = −H¹ᐟ² Uᵀ Ω Q.

The score in Z is the bare likelihood score. All parameter-dependent coefficients, including the weight g, will be differentiated explicitly. Use the Frobenius inner product ⟨Y,Z⟩ = tr(Yᵀ Z).

### The score norm pays for the residual design

Set Cᵢₐ,ⱼᵦ = g Hₐᵦ (Ω Q Qᵀ Ω)ᵢⱼ. All coefficients are smooth with compact support, defined as zero outside the region where Q is needed. By the product rule and (9),

    L Uᵢₐ Uⱼᵦ = ∂ᵢₐ ∂ⱼᵦ L + L (Ω⁻¹)ᵢⱼ Wₐᵦ.

Multiply by Cᵢₐ,ⱼᵦ, sum over all indices and integrate in θ. Twice integrating by parts in the term with ∂ᵢₐ ∂ⱼᵦ L gives

    ∫ g L ‖Z‖F²
      = ∫ g L tr(H W) + ∫ L ∑ᵢₐⱼᵦ ∂ᵢₐ ∂ⱼᵦ Cᵢₐ,ⱼᵦ.                   (11)

Indeed the first term contracts Ω⁻¹ against Ω Q Qᵀ Ω to give tr(Ω Q Qᵀ) = 1. The absolute value of the second integral is bounded by

    const_g (1 + ‖M‖F²) ∫_C L ν(dθ).

This uses bounded second derivatives of the coefficient functions, the fixed directions of size at most 1 + ‖M‖F, and the lower bound on π on C. Now integrate on G over observations and private randomness. From (7),

    E_g [1_G ‖Z‖F²] = E_g [1_G tr(H W)] + O_g(1).                      (12)

This argument also proves integrability of the score square without any higher moment assumption on the adaptive actions.

### The cross term pays for gain sensitivity

At the same fixed trajectory the inner product divided by √T is

    −∑ᵢₐ Uᵢₐ [H(M − K) V Qᵀ Ω]ₐᵢ.

Use L Uᵢₐ = ∂ᵢₐ L and integrate by parts once. This yields

    ∫ g L ⟨Y,Z⟩ / √T
      = ∫ L ∑ᵢₐ ∂ᵢₐ [g H(M − K) V Qᵀ Ω]ₐᵢ.                          (13)

The main term differentiates −K and substitutes the first formula in (10). Its integrand after removing L equals

    g ∑ᵢₐ [eₐ fᵢᵀ S F V Qᵀ Ω]ₐᵢ = m g tr(S F V Qᵀ Ω).                 (14)

Each of the m action coordinates contributes the same trace. Replacing ∂ᵢₐ K by ∂ᵢₐ★ K incurs an absolute error bounded on C by const_g ‖M − K‖F ‖V‖F. Every term differentiating g, H or Q instead is bounded in sum by

    const_g (1 + ‖M‖F) ‖(M − K) V‖F.

The errors vanish off C. Integrating them against L on G over θ, observations and private randomness gives O_g(T⁻¹ᐟ⁴) by (7), (8), Cauchy–Schwarz and the lower bound on π on C. The left side of (13) is absolutely integrable by (6) and (12). Thus no uncontrolled interchange of a score derivative and the observation integral is required.

Finally use (8) to replace V by Σ¹ᐟ² in (14) and remove the indicator of G, with error tending to zero after integration. By definition of Q,

    tr(S F Σ¹ᐟ² Qᵀ Ω) = √κ.

We have proved

    E_g [1_G ⟨Y,Z⟩] / √T → m ∫ g √κ.                                  (15)

## 5. Lower bound and scope

The exact nonnegative square ‖Y − Z‖F² and equations (6), (12) give

    E_g [1_G J] = 2 E_g [1_G ⟨Y,Z⟩] + E_g [1_G ‖Y − Z‖F²] + O_g(1).

Since E_C J ≥ E_g [1_G J], equations (5) and (15) prove

    liminf ℛ_T / √T ≥ 2m ∫ g √κ.

This conclusion holds along every subsequence with bounded normalized excess. For any sequence with infinite normalized liminf it is automatic. It applies to the infima by taking controllers within one unit of the infimum on a subsequence with bounded normalized infima.

Take the supremum over smooth compactly supported 0 ≤ g ≤ π in O ∩ {κ > 0}. To justify the approximation, exhaust this open set by compact subsets. On a slightly larger compact neighborhood of each subset the continuous density has a positive minimum. Approximate it uniformly there by a smooth function, subtract a small margin greater than the approximation error, and multiply by a smooth cutoff equal to one on the subset and supported inside the neighborhood. The resulting g is nonnegative and at most π, with arbitrarily small uniform deficit on the subset. The region κ = 0 contributes zero. This proves (1) and its local form.

For positive definite Ω, R and S, κ vanishes exactly at A = 0. Indeed Σ ≥ Ω and F = (I + B R⁻¹ Bᵀ S)⁻¹ A, with the inverse well defined by similarity to a positive definite matrix. In particular there is no requirement that A or B have full rank. The factor m in (14) counts action coordinates, even when the image of the invisible gain derivative has dimension less than dm.

As an algebraic check, for a positive definite m × m matrix D the coefficient in the standard residual-design allocation is

    tr(H D) + κ tr(H⁻¹ D⁻¹).

Writing E = H¹ᐟ² D H¹ᐟ² reduces this to the sum of λ + κ/λ over the eigenvalues λ of E. Its minimum for κ > 0 is 2m √κ at D = √κ H⁻¹, and its infimum for κ = 0 is zero. The proof above obtains that coefficient directly from the actual final empirical regression, without assuming invertibility of its residual Gram matrix W, a Gaussian posterior given that design, or any distributional limit for the chosen action perturbations.

## 6. What equality forces on the actual design

Suppose the normalized excess of a controller sequence tends to the finite right side of (1) under the density assumption there. Fix g and its prefix as in Section 3. There is then a necessary equality of localized first moments,

    E_g W / √T → ∫ g √κ H⁻¹
    E_g [(M − K) X (M − K)ᵀ] / √T → ∫ g √κ H⁻¹.                       (16)

These are matrix limits for the empirical residual design and the error of its fitted gain. They do not imply convergence in probability of an individual realized design.

To see this, split the prior into g dθ and the remaining measure. The latter has density π − g on the open region where that difference is positive. Apply the local lower bound to the remaining measure, normalizing it first if its mass is positive. This is legitimate for the same controllers, since the lower bound applies to every history-dependent rule. By additivity, the limsup of the excess weighted by g, divided by √T, is at most 2m ∫ g √κ. The weighted versions of (2)–(5) bound that excess below by E_g J − o(√T). Thus the square identity of Section 5 and (15) force

    E_g [1_G ‖Y − Z‖F²] + E_g [1_{Gᶜ} J] = o(√T).

Put Y₀ = H⁻¹ᐟ² Y and Z₀ = H⁻¹ᐟ² Z. The same squared difference bound holds for these matrices because H ≥ R. On G their individual expected squared norms under g are O(√T) by (6) and (12). The matrix versions of (11) and (13) give

    E_g [1_G Z₀ Z₀ᵀ] = E_g [1_G W] + O_g(1)
    E_g [1_G Y₀ Z₀ᵀ] / √T → ∫ g √κ H⁻¹.

Indeed Z₀ Z₀ᵀ = Uᵀ Ω Q Qᵀ Ω U, so the same Hessian contraction gives each entry of W. In the second identity the leading derivative in entrywise integration by parts now sums to

    g ∑ᵢₐ H⁻¹ eₐ fᵢᵀ S F V Qᵀ Ω fᵢ eₐᵀ = g H⁻¹ tr(S F V Qᵀ Ω).

The remainder estimates from Section 4 apply entrywise. By Cauchy–Schwarz both displayed matrix expectations and E_g [1_G Y₀ Y₀ᵀ] differ from one another by o(√T). Finally X is nonsingular almost surely once N ≥ d + 1, since x₁,…,x_d have a joint density. Thus (6) holds almost surely on the entire sample space for large T. The traces of both W and Y₀ Y₀ᵀ are bounded by J / λ_min(R), so their contributions off G are o(√T). This proves (16).
