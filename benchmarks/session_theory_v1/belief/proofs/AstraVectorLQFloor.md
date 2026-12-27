# A finite-lifetime Bayes regret floor for fully unknown vector LQ control

## Result

Let d and m be positive integers. A single pair θ = (A,B), with A of size d × d and B of size d × m, is sampled at birth and held fixed for N ≥ 1 decisions. The state starts at x₀ = 0. At time t the controller observes xₜ, chooses uₜ in Rᵐ, then observes xₜ₊₁. Dynamics and loss are

    xₜ₊₁ = A xₜ + B uₜ + Zₜ₊₁
    ℓₜ = ‖xₜ₊₁‖² + r ‖uₜ‖².

The noises are independent standard d-dimensional Gaussians, independent of θ and all private randomness. The controller knows r > 0, the prior and the lifetime. It can use the full observed history and any private randomness, with no other θ-dependent side information. Observing the loss adds no information given the transition and action.

Let Rθ denote the controller's expected total loss at θ minus that of an oracle told θ before acting, with the same N decisions. Write R = E[Rθ]. Use Euclidean vector norms, operator matrix norms, and the subscript F for the Frobenius norm. Fix

    ‖A‖ ≤ α < 1,     ‖B‖ ≤ β < ∞.

Take θ uniform on any full-dimensional cube of side 0 < δ ≤ 1 contained in this region, with arbitrary orientation in the joint Frobenius coordinates. Put

    s² = E ‖A‖F² = ‖A_center‖F² + d² δ² / 12.

There are positive constants c and c′ depending only on d, m, r, α and β such that every controller satisfies

    R (δ⁻² + R) ≥ c s² (N − 1)
    R ≥ c′ min{ s² δ² (N − 1), s √(N − 1) }.                         (1)

In particular, for cubes whose centers satisfy ‖A_center‖F ≥ a > 0, uniformly over their widths, locations and orientations,

    R ≥ cₐ min{ δ² (N − 1), √(N − 1) }.                              (2)

The same conclusion holds with s ≥ a. No invertibility of A, lower bound on B, controllability condition, diagonal structure or common eigenbasis is needed. A prior that dominates p times the uniform probability measure on such a cube inherits p times its lower bound, since Rθ ≥ 0 for each policy at each θ. This includes densities bounded below on a smaller cube.

For any full cube the floor in (1) is positive as soon as N ≥ 2. At N = 1 the zero action is optimal. The stationary oracle leaves dm linearly independent parameter directions invisible, and the derivative of its feedback on those directions has rank m rank(A). The proof uses the finite-lifetime oracle throughout the regret comparison.

Section 6 gives a complementary bound from varying A alone. With τ² = E ‖B‖F², one can add c″ τ² log(1 + δ² (N − 1)) to the second line of (1) after decreasing c′. This term can matter when the cube approaches A = 0 while B stays appreciable.

## 1. The oracle and uniform stability

For a symmetric matrix S with I ≤ S ≤ hI in the positive semidefinite order, set

    h = 1 / (1 − α²)
    W(S) = rI + Bᵀ S B
    K(S) = −W(S)⁻¹ Bᵀ S A
    F(S) = A + B K(S)
    T(S) = I + r K(S)ᵀ K(S) + F(S)ᵀ S F(S).

The dependence on θ is implicit. For j ≥ 1 put S₀ = I, Sⱼ = T(Sⱼ₋₁), and use Wⱼ, Kⱼ and Fⱼ for W, K and F evaluated at Sⱼ₋₁. Write Pⱼ = Sⱼ − I. With j decisions left the oracle value at x is

    xᵀ Pⱼ x + ∑ₖ₌₀ʲ⁻¹ tr Sₖ.

Indeed, completing the square in r‖u‖² + (Ax + Bu)ᵀ Sⱼ₋₁ (Ax + Bu) gives xᵀPⱼx plus (u − Kⱼx)ᵀ Wⱼ (u − Kⱼx). The independent noise adds tr Sⱼ₋₁. Summing the Bellman differences along the actual trajectory gives the exact identity

    j = N − t,           eₜ = uₜ − Kⱼ xₜ
    Rθ = ∑ₜ₌₀ᴺ⁻¹ E[eₜᵀ Wⱼ eₜ | θ] ≥ r ∑ₜ₌₀ᴺ⁻¹ E[‖eₜ‖² | θ].       (3)

Assume R < ∞, since the claim otherwise follows directly. The zero-action comparison gives I ≤ T(S) ≤ I + Aᵀ S A ≤ hI. Also

    F(S)ᵀ S F(S) ≤ T(S) − I ≤ α² T(S).                               (4)

For any k consecutive oracle transitions, with the remaining horizon decreasing by one at each transition, their product has operator norm at most √h αᵏ. This follows by iterating (4) along the states and using I ≤ Sⱼ ≤ hI at both ends. It does not require a one-step bound ‖Fⱼ‖ ≤ α.

Here and below, unsubscripted S denotes the unique fixed point of T in this interval. Write P = S − I, W = W(S), K = K(S) and F = F(S). We will need uniform convergence of Kⱼ to K together with two parameter derivatives. The following argument supplies it.

The optimality equation r K(S) + Bᵀ S F(S) = 0 cancels the derivatives of the minimizing gain in T. Thus the derivative of T in its matrix argument, applied to E, is F(S)ᵀ E F(S). Iterating and using (4) gives

    ‖∂ₛ Tᵏ‖ ≤ h α²ᵏ

for the derivative with respect to the starting matrix, uniformly for I ≤ S ≤ hI. Indeed, starting from any such matrix, the factors in the derivative product act on a vector in reverse order of the iterates, exactly the order in (4). Pick b with λ = h α²ᵇ < 1. The map U = Tᵇ is a contraction on the closed convex matrix interval. Its unique fixed point is also fixed by T, since T commutes with U. The implicit function theorem applied to S − U(S) gives a smooth fixed point in the parameters, locally also at the boundary of the parameter region. All finite iterates are smooth as r > 0.

For clarity, convergence in two derivatives follows by differentiating Yₖ₊₁ = U(θ,Yₖ) with Y₀ = I. The first derivative has recursion

    Y′ₖ₊₁ = ∂ᵧU(θ,Yₖ) Y′ₖ + ∂θU(θ,Yₖ).

Subtract the fixed-point derivative equation and take suprema over the compact parameter region. The error is at most λ times its previous value plus a term tending uniformly to zero, by uniform convergence of Yₖ. Hence it tends to zero. The second derivative has the same linear part, with forcing ∂²U evaluated on two copies of the joint derivative (I,Y′ₖ). The same argument now applies to the second derivatives. Composing with the finitely many remaining powers of T and then K(S) proves the asserted uniform convergence, as well as uniform bounds. Finally T is order preserving by its minimizing quadratic form, so Sⱼ increases from I to S.

## 2. The information available at low regret

Define bₜ = uₜ − K xₜ. We claim

    ∑ₜ₌₀ᴺ⁻¹ E ‖bₜ‖² ≤ C (1 + R),                                      (5)

where C hereafter denotes a finite constant depending only on d, m, r, α and β and may change from line to line.

First expand xₗ from x₀ = 0 using xₜ₊₁ = Fⱼ xₜ + B eₜ + Zₜ₊₁. Conditional on θ the propagation factors are deterministic. The sum of the squared bounds on their norms is at most h ∑ₖ≥₀ α²ᵏ = h². The noise-only sum has expected squared norm at most d h². The other sum has squared norm at most β² h² ∑ₜ<ₗ ‖eₜ‖² by Cauchy–Schwarz. These two sums need not be independent. Using (3), for every l ≤ N,

    E[‖xₗ‖² | θ] ≤ 2 h² (d + β² Rθ / r).                              (6)

The fixed-point square completion telescopes to

    ∑ₜ₌₀ᴺ⁻¹ E[bₜᵀ W bₜ | θ]
      = Rθ + ∑ₖ₌₀ᴺ⁻¹ tr Sₖ − N tr S + E[x[N]ᵀ P x[N] | θ]
      ≤ Rθ + (h − 1) E[‖x[N]‖² | θ].

The terminal contribution is needed because the two square completions have different terminal values. Now W ≥ rI and (6) imply (5).

## 3. Invisible directions and their gain derivatives

Fix a d × m matrix D. Define the vector field v_D and its directional derivative L_D by

    v_D(θ) = (−D K, D)
    L_D f = ∂θ f [v_D(θ)].

At fixed (x,u) the derivative of the conditional next-state mean is D(u − Kx). The space of perturbations (ΔA,ΔB) keeping that mean fixed for every u = Kx is exactly the graph ΔA = −ΔB K, of dimension dm. Standard Gaussian innovations give full support in all state coordinates after one observation.

Write Qⱼ,D = L_D Kⱼ and Q∞,D = L_D K. Differentiating the fixed-point equation cancels the gain derivatives by optimality, and the remaining direct mean derivative is zero at u = Kx. Hence L_D S = Fᵀ (L_D S) F, which by (4) implies L_D S = 0. Differentiating rK + Bᵀ S F = 0 now gives

    Q∞,D = −W⁻¹ Dᵀ S F.                                               (7)

With C_B = BBᵀ / r one has F = (I + C_B S)⁻¹ A and S F = (S⁻¹ + C_B)⁻¹ A. Thus rank(S F) = rank(A). In (7) the m rows of Dᵀ range independently over Rᵈ and the left factor W⁻¹ is invertible. The rank of the linear map D ↦ Q∞,D is exactly m rank(A), leaving m(d − rank(A)) dimensions in the invisible space with zero first-order gain change.

Let Dᵢₖ = fᵢ gₖᵀ be the standard basis of d × m matrices, where fᵢ and gₖ are unit coordinate vectors in the state and action spaces. Sums over D below use this basis. Equation (7) gives

    ∑_D ‖Q∞,D‖F² = ‖W⁻¹‖F² ‖S F‖F² ≥ c₁ ‖A‖F²,                         (8)

since W ≤ (r + β² h)I and S⁻¹ + C_B ≤ (1 + β² / r)I. Positive constants with numbered subscripts have the same parameter dependence as C.

The convergence in Section 1 implies that Qⱼ,D converges to Q∞,D uniformly with one derivative. At A = 0, all Kⱼ and K vanish for every B, and v_D = (0,D), so all these Q vanish there too. Integrating their derivative differences along the line from (0,B) to (A,B) gives

    ‖Qⱼ,D − Q∞,D‖F ≤ εⱼ ‖A‖F,           εⱼ → 0.

Also ‖Qⱼ,D‖F ≤ C ‖A‖F and ‖L_D Qⱼ,D‖F ≤ C for every j. It follows from (8) and the triangle inequality for the collection of basis matrices that there exists a fixed integer J ≥ 1 such that

    ∑_D ‖Qⱼ,D‖F² ≥ c₂ ‖A‖F²          for j ≥ J.                         (9)

### The final decision

We also need (9) at j = 1 to cover every short lifetime. Here W₁ = rI + Bᵀ B, F₁ = (I + C_B)⁻¹ A, and differentiation of the one-step optimality equation yields

    −W₁ Q₁,D = Dᵀ F₁ + Bᵀ D (K₁ − K).

For fixed i multiply this identity for Dᵢₖ by gₖᵀ on the left and sum over k. The resulting row on the right is

    fᵢᵀ [m F₁ + B(K₁ − K)] = fᵢᵀ [(m + 1) F₁ − F].

There can be no complete cancellation. In fact, with L = (I + C_B)⁻¹ C_B and P = S − I,

    F = (I + L P)⁻¹ F₁
    (m + 1) F₁ − F = [(m + 1)I − (I + L P)⁻¹] F₁.

Both L and P are positive semidefinite. The eigenvalues of L P are nonnegative since its characteristic polynomial is that of P¹ᐟ² L P¹ᐟ² by the determinant identity for products. Thus the matrix in square brackets is invertible, with eigenvalues at least m. Its least singular value is bounded away from zero by continuity and compactness. This last step allows for a nonsymmetric product. Likewise ‖F₁‖F ≥ ‖A‖F / (1 + β²/r). Cauchy–Schwarz on the sum over k gives

    m ‖W₁‖² ∑_D ‖Q₁,D‖F² ≥ ‖(m + 1) F₁ − F‖F² ≥ c₃ ‖A‖F².

This proves (9) also at j = 1 after decreasing c₂ if necessary. No assertion about the intervening j is needed.

## 4. Integration by parts with an innovation test

Let q = d² + dm. In orthonormal coordinates z₁,…,z_q centered on the cube, put

    φ(θ) = ∏ᵢ [1 − 4 zᵢ² / δ²].

This weight vanishes on the boundary, lies in [0,1] and has gradient norm at most 4√q / δ. Its mean is μ = (2/3)ᑫ. Under the probability measure with density φ/μ relative to the uniform prior, the centered coordinates are independent with variance δ²/20, by direct integration. Their covariance is isotropic in every orthonormal basis. Thus

    E[φ ‖A‖F²] = μ (‖A_center‖F² + d² δ²/20) ≥ (3/5) μ s²
    sup ‖A‖F ≤ ‖A_center‖F + √q δ/2 ≤ C s,      s ≥ d δ / √12.         (10)

Fix t ≥ 1 and j = N − t ≥ 1. For a basis matrix D, condition on the controller's private randomness and hold the observed path through xₜ fixed. The actions on this path have no explicit θ dependence. The path density pθ is a product of Gaussian transition densities, so

    L_D log pθ = ∑ₗ₌₀ᵗ⁻¹ (D bₗ)ᵀ Zₗ₊₁
    Hₜ,D = div(φ v_D) + φ ∑ₗ₌₀ᵗ⁻¹ (D bₗ)ᵀ Zₗ₊₁.

The residual Zₗ₊₁ in these formulas means xₗ₊₁ − A xₗ − B uₗ, evaluated at θ. Then Hₜ,D pθ = div(φ v_D pθ). By conditional centering of the innovations, the score summands are orthogonal in mean square and have zero cross terms with the divergence. The field and its first derivatives are uniformly bounded. Using (5) and δ ≤ 1 gives

    E Hₜ,D² ≤ C (δ⁻² + R).                                            (11)

For a vector z write ψ(z) for its coordinatewise sine and Ψ(z) for the diagonal matrix of coordinatewise cosines. At fixed observations, L_D Zₜ = −D bₜ₋₁. Take Q = Qⱼ,D and use the scalar test eₜᵀ Q ψ(Zₜ) in integration by parts against div(φ v_D pθ). Its three factors all depend on θ. The boundary term vanishes, and the product rule gives

    E[eₜᵀ Yₜ,D] = E[φ (Q xₜ)ᵀ Q ψ(Zₜ)]
    Yₜ,D = Hₜ,D Q ψ(Zₜ) + φ (L_D Q) ψ(Zₜ) − φ Q Ψ(Zₜ) D bₜ₋₁.         (12)

In particular, the last term accounts for differentiating the innovation in the test. This test is a device for the proof and need not be computable by the controller.

Given θ and the history before Zₜ, xₜ is a fixed translate of Zₜ. For a standard Gaussian vector Z,

    E ψ(Z) = 0,            E[ψ(Z) Zᵀ] = exp(−1/2) I,

by independence and scalar Gaussian integration by parts. Consequently the right side of (12) equals exp(−1/2) E[φ ‖Q‖F²]. This identity avoids any sign requirement on individual entries and removes the unknown translate of the state.

The bounds on Q and L_D Q from Section 3, (5), (10), (11), and boundedness of ψ and Ψ give

    E ‖Yₜ,D‖² ≤ C [s² (δ⁻² + R) + 1 + s² (1 + R)]
               ≤ C s² (δ⁻² + R).                                     (13)

These bounds also justify integration over paths and private randomness in (12). At each fixed path ordinary integration by parts is valid on the compact cube. Absolute integrability of the products then follows from (3), (5), (6), (11), the bounded derivatives and Cauchy–Schwarz. No derivative of a policy or of a discontinuous prior boundary is used.

## 5. Summation and scope

When j = 1 or j ≥ J, sum (12) over the dm basis matrices. Equations (9) and (10) imply

    E[eₜᵀ ∑_D Yₜ,D] = exp(−1/2) E[φ ∑_D ‖Qⱼ,D‖F²] ≥ c₄ s².

By (13), E ‖∑_D Yₜ,D‖² ≤ C s² (δ⁻² + R). Cauchy–Schwarz yields

    E ‖eₜ‖² ≥ c₅ s² / (δ⁻² + R).

Among remaining lifetimes j = 1,…,N − 1 at least (N − 1)/J satisfy j = 1 or j ≥ J. Summing the last bound in (3) proves the first line of (1). At least one of R δ⁻² and R² is at least half the right side, proving the second line. For N = 1 the result follows separately from x₀ = 0.

The dependence on s matters when the plant itself shrinks. If A is identically zero, u = 0 is optimal at every horizon for all B. For a full cube centered at (0,0), both ‖A‖ and ‖B‖ are O(δ), so ‖Kⱼ‖ = O(δ²) uniformly. Under the zero policy E‖xₜ‖² ≤ d h. Applying (3) with the uniformly bounded Wⱼ gives R ≤ C δ⁴ (N − 1), ruling out a uniform positive constant in (2) over these shrinking cubes. For a fixed full cube, (1) always gives a positive multiple of √(N − 1) for sufficiently large N.

The rank in (7) describes local sensitivity inside the full parameter space. A lower-dimensional prior need not permit the perturbations v_D, and the full-cube result alone gives no rate for that case.

## 6. A complementary bound from observable directions

For the same full cube put τ² = E ‖B‖F² = ‖B_center‖F² + dm δ²/12. We prove

    R ≥ c₆ τ² log(1 + δ² (N − 1)).                                     (14)

Combining two lower bounds by taking half their sum gives the additive claim above.

For a d × d matrix G use the constant parameter direction (G,0). Write X = ∂ₐ S[G] for the derivative with respect to A at fixed B. Differentiating the fixed point and the gain optimality condition gives

    X = Fᵀ X F + Gᵀ S F + Fᵀ S G
    ∂ₐ K[G] = −W⁻¹ Bᵀ M(G),            M(G) = S G + X F.

The linear map M on d × d matrices is invertible. Indeed, M(G) = 0 would give S G = −X F, so the first equation would read X = −Fᵀ X F. Iterating (4) forces X = 0, hence G = 0. By continuity and compactness the inverse is uniformly bounded. Thus ∂ₐ K has rank d rank(B), and for the standard basis matrices G,

    ∑_G ‖∂ₐ K[G]‖F² ≥ c₇ ‖B‖F².

To see the norm bound, the sum of squared images of that basis under V ↦ −W⁻¹ Bᵀ V is d ‖W⁻¹ Bᵀ‖F². Composing on the right with M loses at most a factor ‖M⁻¹‖² in this lower bound, using the Frobenius norm on the matrix space.

Set Q = ∂ₐ Kⱼ[G]. When B = 0 these derivatives all vanish. Integrating their B derivatives from (A,0) to (A,B) as in Section 3 gives ‖Q‖F ≤ C ‖B‖F and a uniform convergence error at most εⱼ ‖B‖F with εⱼ → 0. At j = 1 the derivative is exactly −W₁⁻¹ Bᵀ G. Hence, increasing J if needed, for j = 1 or j ≥ J,

    ∑_G ‖∂ₐ Kⱼ[G]‖F² ≥ c₈ ‖B‖F².

In (10) the same moment estimates hold with B and τ in place of A and s, using dm coordinates. The score argument now uses G xₗ in place of D bₗ. For the resulting information bound we need

    ∑ₗ₌₀ᵗ⁻¹ E ‖xₗ‖² ≤ C (t + R).

In the expansion proving (6), the noise-only contributions sum to at most d h² t. For each l the part driven by the errors has norm bounded by √h β ∑ₖ<ₗ αˡ⁻¹⁻ᵏ ‖eₖ‖. Squaring by weighted Cauchy–Schwarz and summing in l costs at most h β² (1 − α)⁻² ∑ₖ<ₜ ‖eₖ‖². Apply (3) and the factor of two for the sum of the two parts.

Consequently (11) is bounded by C (δ⁻² + t + R) for the new score. In (12) replace the derivative L_D by ∂ₐ[ G ] and D bₜ₋₁ by G xₜ₋₁. The same Gaussian identity holds, and (6) bounds the new residual derivative in mean square. Equation (13) is then bounded by C τ² (δ⁻² + t + R), using τ ≥ √(dm/12) δ. As in Section 5,

    E ‖eₜ‖² ≥ c₉ τ² / (δ⁻² + t + R)            for j = 1 or j ≥ J.

Write T₀ = N − 1 and a₀ = δ⁻². For T₀ ≥ J the included times contain the first T₀ − J + 1 ≥ T₀/J terms of a decreasing sequence. For 1 ≤ T₀ < J the last term alone is at least 1/J² times the sum, since the first term is at most J times the last. Therefore (3) and integral comparison imply

    R ≥ c₁₀ τ² ∑ₜ₌₁ᵀ⁰ 1 / (a₀ + R + t)
      ≥ c₁₀ τ² log(1 + T₀ / (a₀ + R + 1)).

Finally put a₁ = a₀ + 1. The elementary bounds

    log(1 + T₀ / a₁) ≤ log(1 + T₀ / (a₁ + R)) + R / a₁
    log(1 + T₀ / a₁) ≥ (1/2) log(1 + T₀ / a₀)

follow from log(1 + y) ≤ y, a₁ ≤ 2a₀ and concavity of the logarithm. Since τ² is bounded above, absorbing the R / a₁ term into a constant multiple of R proves (14).
