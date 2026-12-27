> Referee's repair, not yet made in the text: in (8) read x′ − Ax − Bu for x′ − Fx, and in Section 5's main blocks x′ − Âx − B̂u for x′ − F̂x.

# Two unknown matrices in quadratic control

**Status.** Hand proof. It gives a sharp asymptotic constant against all adaptive controllers, including ones that use private randomness. The horizon is known. Section 7 gives a single continuation value attaining both local Bayes limits on the physical system. The controller used for the fixed-parameter-set upper bound has deterministic stages.

## Model and conclusions

In fixed dimensions d for the state and m for the control, let

    x_{t+1} = A x_t + B u_t + Ω^(1/2) ξ_{t+1}
    cost_t  = ‖x_{t+1}‖² + u_tᵀ R u_t.

The ξ are independent standard d-dimensional Gaussians. The initial state is fixed, the controls are unrestricted, and Ω and R are known positive definite matrices. The square roots in this note are symmetric. One pair θ = (A,B) is held throughout. A controller knows n, observes the states, and has no other information about θ beyond its specified prior or parameter set. Observing the cost adds no information. Write R_n(π,θ) for expected cost minus the optimal expected cost with θ revealed at the start, both over n steps from the same initial state. In particular R_n(π,θ) ≥ 0.

At a stabilizable pair define the steady control u = Kx and the matrices

    H = I + P,         D = R + BᵀHB,       K = −D⁻¹ BᵀHA,       F = A + BK,
    P = KᵀRK + FᵀHF,                      Σ = Ω + FΣFᵀ,
    L = Ω^(1/2) H F,                           κ = tr(LΣLᵀ).

P is the stabilizing solution. Put c(θ) = 2m√κ. All objects depend on the pair unless a center is specified. Matrix norms in bounds can be taken to be Frobenius norms.

**Fixed parameter set.** Let Θ be a sufficiently small closed ball of positive radius about a stabilizable pair. More explicitly, assume Θ lies strictly inside a larger bounded open ball whose closure consists of stabilizable pairs and for which all A + BK(θ′), with θ and θ′ in that closure, contract in a common norm by a factor below one. Such balls exist by continuity and stability. Then

    lim_n  inf_π sup_{θ in Θ} R_n(π,θ) / √n = max_{θ in Θ} c(θ).

For any probability density ρ supported on Θ, continuous on its interior, with respect to Lebesgue measure on all entries of (A,B),

    lim_n  inf_π ∫ R_n(π,θ) ρ(θ) dθ / √n = ∫ c(θ) ρ(θ) dθ.

The same deterministic sequence of controllers proves both upper bounds. It does not use ρ. A common stabilizing neighborhood is used for safe estimation. The density condition excludes singular priors, for which the answer can change.

**Local experiment.** Fix any stabilizable center. From now through the local proof, unadorned A, B, K, D and the other steady objects refer to this center. Write ℓ = log n and take n large. Introduce local coordinates T of size d by d and U of size d by m by

    B_n = B + n^(−1/4) Ω^(1/2) U D^(1/2),
    A_n = A − (B_n−B)K + n^(−1/2) Ω^(1/2) T.                              (1)

For the local minimax problem, give the center to the controller and let

    ‖T‖ ≤ ℓ⁴,      ‖U‖ ≤ ℓ².                                       (2)

Then the minimax regret divided by √n tends to c at the center. A sequence of priors attaining this lower bound has independent centered Gaussian rows of T and U with covariances ℓ⁶ I and ℓ² I respectively, all independent, conditioned on (2).

There is a more informative Bayes version. Keep the same law for T and replace the Gaussian row covariance of U before conditioning by p⁻¹ for any fixed positive definite m by m matrix p. Then the optimal Bayes regret divided by √n tends to

    f(p,κ) = min_{Y ⪰ 0} tr Y + κ tr[(p+Y)⁻¹]
           = ∑_i min_{s ≥ λ_i(p)} [s − λ_i(p) + κ/s].                (3)

One minimizer is Y = (√κ I − p)₊, where the positive part is spectral. Indeed, in an eigenbasis of p, each diagonal entry of (p+Y)⁻¹ is at least the reciprocal of the corresponding diagonal entry of p+Y by Cauchy–Schwarz. Replacing Y by its diagonal is feasible and cannot increase the objective. This argument never assumes that a competing design commutes with p. In particular f(ℓ⁻² I,κ) tends to 2m√κ, including when κ = 0.

The local scaling (1) is important. Ordinary feedback reveals T on the scale n^(−1/2). It gives no direct reading of U. Both perturbations shrink in physical coordinates. The local minimax result is also a lower bound inside each fixed neighborhood of its center.

## 1. Exact control loss and the derivatives that matter

For j steps remaining set P₀ = 0 and successively compute

    H_j = I + P_{j−1},   D_j = R + BᵀH_j B,   K_j = −D_j⁻¹ BᵀH_j A,
    F_j = A + BK_j,      P_j = K_jᵀ R K_j + F_jᵀ H_j F_j.

At a given true pair, completing the quadratic in u leaves the gap (u−K_j x)ᵀD_j(u−K_j x). The state-independent terms of the told value accumulate tr(H_j Ω). Telescoping along the actual trajectory gives exactly

    R_n(π,θ) = E_θ ∑_{t<n} (u_t−K_{n−t}(θ)x_t)ᵀ D_{n−t}(θ)
                                (u_t−K_{n−t}(θ)x_t).                 (4)

The state sequence can be different from the one visited by the told controller. Given any posterior, the conditional expectation of a summand splits into the square around the gain K̄ = (E D_j)⁻¹ E[D_j K_j], weighted by E D_j, plus xᵀ E[(K_j−K̄)ᵀD_j(K_j−K̄)] x.

Here are the regularity facts used below. The Riccati iteration is monotone from zero by minimization of quadratic forms. A stabilizing fixed gain bounds it above by the infinite sum of the corresponding noise-free quadratic costs. Its limit P solves the displayed steady equations, and

    P − FᵀPF = KᵀRK + FᵀF

forces F to be stable by testing an eigenvector with a putative eigenvalue of modulus at least one. Two stabilizing solutions coincide by evaluating each solution's Bellman inequality along the other's stable feedback and letting the terminal state decay. The derivative of the Riccati map in its input P at the fixed point sends E to FᵀEF, since the gain derivative cancels by optimality. This linear map has spectral radius below one. In a suitable norm the map is therefore contractive in a neighborhood of the fixed point, uniformly for nearby parameters. The finite iteration enters that neighborhood after a fixed number of steps by convergence at the center and continuity over those steps. The implicit function theorem gives smooth steady matrices, and the contraction gives

    ‖K_j−K‖ + ‖D_j−D‖ ≤ C r^j,       0 < r < 1.                      (5)

All bounds can be made uniform on a compact set of stabilizable pairs by a finite cover. A stable F also admits a contracting state norm, for instance from the sum of (Fᵀ)^k F^k over k ≥ 0.

For a perturbation (δA,δB), write W = δA + δB K and E = δP. Differentiation gives

    E − FᵀEF = WᵀHF + FᵀHW,
    D δK = −[δBᵀHF + Bᵀ(HW + EF)].                                 (6)

In the first equation the δK terms cancel against one another. In particular W = 0 gives E = 0 and D δK = −δBᵀHF. This entire subspace changes the best action while leaving the transition at u = Kx unchanged to first order. Some of its directions can have zero action derivative as well.

In (1) the consequence of (5), (6) and a uniform second-order Taylor bound is

    n^(1/4) D^(1/2) [K_j(A_n,B_n)−K] = −UᵀL + o(1),
    D_j(A_n,B_n) = D + o(1),                                       (7)

uniformly on (2) for j ≥ k_n = ⌈C₀ log n⌉ with C₀ large enough. The first remainder is bounded by a constant times n^(−1/4) ℓ⁴ + n^(1/4) r^{k_n} for large n. This uses the steady derivative only away from the last k_n decisions. The finite-horizon comparison throughout is (4).

## 2. An exact regression and a terminal identity

At each physical decision use the local action variable z_t = n^(1/4) D^(1/2)(u_t−Kx_t). The controller can choose any z_t. The observation obeys the exact equation

    Ω^(−1/2)(x_{t+1}−Fx_t) = (T x_t + U z_t)/√n + ξ_{t+1}.               (8)

Consider any prefix of length N. Write a_t = x_t/√n and b_t = z_t/√n, and form

    Q = ε I + ∑ a_t a_tᵀ,       C = ∑ b_t a_tᵀ,       B₀ = p_n + ∑ b_t b_tᵀ,
    J = C Q⁻¹,                  S = B₀ − C Q⁻¹Cᵀ,                      (9)

where ε = ℓ⁻⁶ and p_n is either p or ℓ⁻² I. These are the blocks and a Schur complement of the posterior column precision when the Gaussian prior is used without truncation. In particular S ⪰ p_n. One further row (a,b) updates it by

    S′ = S + (b−Ja)(b−Ja)ᵀ / (1+aᵀQ⁻¹a).                            (10)

This follows by the rank-one inverse formula. It records the component of a command left after regressing it on the state. Counting ∑ b_t b_tᵀ as the information about U would in general overcount it.

For every realized sequence and every U, completing a second square gives

    ∑ ‖b_t + UᵀL a_t‖²
      = tr(S−p_n) + tr[(J+UᵀL) Q (J+UᵀL)ᵀ] − ε ‖UᵀL‖².              (11)

The last norm is Frobenius. This identity includes all cross terms even when the sequence was chosen adaptively.

Under the unconditioned Gaussian prior, each row of [T,U] has posterior precision with blocks Q,Cᵀ,C,B₀. The rows are conditionally independent, and the U part of each row has covariance S⁻¹. To see this, fix the private seed and the observed path. The commands at that path are fixed, and the conditional likelihood is the product of the Gaussian factors in (8). Completion of the exponent gives exactly (9). No derivative of an adaptive command enters the likelihood.

If M is the posterior mean of U, the conditional expectation of the middle term in (11) is therefore

    tr[(J+MᵀL) Q (J+MᵀL)ᵀ] + tr(LQLᵀ) tr(S⁻¹).                     (12)

Only the second term will be needed for the lower bound. The first term is the precise cost of a mismatch between the fitted control line and the action suggested by the final belief.

## 3. Local lower bound for arbitrary adaptive rivals

Use the prefix N = n−k_n, dropping a nonnegative final portion of (4). It suffices to treat sequences of policies with Bayes regret O(√n) along the subsequence under study, since a diverging normalized regret cannot lower the limit inferior. In this section expectations include the prior conditioned on (2).

First, the empirical state Gram on this prefix converges in mean to Σ. Indeed, set e_t = u_t−K_{n−t}(A_n,B_n)x_t. By (4), E∑ ‖e_t‖² = O(√n). On the prefix the true dynamics under that finite gain are a uniform o(1) perturbation of F by (5) and (2). In a contracting norm their norm is at most r₁ < 1. The inputs to that recursion are B_n e_t and the fresh noise. Convolution by the scalar sequence r₁^j has bounded squared-sum operator norm by the triangle inequality on shifted sequences. Thus E∑ ‖x_t‖² = O(n). Couple x_t⁰ to the same noises and initial state with transition F and no other input. The difference recursion has inputs B_n e_t and a matrix of size O(n^(−1/4) ℓ² + r^{k_n}) times x_t. Applying the same convolution bound yields

    E ∑_{t<N} ‖x_t−x_t⁰‖² / n = O(n^(−1/2) ℓ⁴) = o(1).

For the stable Gaussian recursion x⁰ the expected Gram tends to Σ by the geometric series for its covariance, and each entry's variance is O(1/n). In fact cross covariances at lag j decay geometrically by propagation with F^j, and Gaussian fourth moments give the same summable bound for covariances of products. Cauchy–Schwarz transfers Gram convergence to the actual process. In particular Q tends to Σ in mean.

By (7) and the mean-square state bound,

    E R_n(π,θ) / √n ≥ E ∑_{t<N} ‖b_t + UᵀL a_t‖² − o(1),            (13)

where the expectation on the left averages R_n over θ. To check the approximation, the stack of n^(1/4)D^(1/2)e_t/√n has bounded expected squared norm by (4). Its difference from the stack on the right has expected squared norm o(1) by (7). The weight D_j in (4) differs relatively from D by o(1). These facts justify (13) without a pointwise bound on the rival's commands.

It remains to account for the truncation of the prior. Let E₀ denote the event (2) under the unconditioned joint law, and q the unconditioned posterior probability of its complement at the end of the prefix. Even for the adaptive policy,

    E[q | E₀] ≤ Pr(E₀ᶜ)/Pr(E₀) → 0.

Thus with probability tending to one under the conditioned law, q is bounded by a deterministic sequence tending to zero. At such a history the posterior covariance of all entries of U under conditioning is at least 1−o(1) times the unconditioned posterior covariance in positive semidefinite order. For any linear functional, standardize it to a unit Gaussian Z at the unconditioned posterior. Removing mass q deletes at most √(3q) of its second moment, and the conditional mean has magnitude at most √q/(1−q). This proves the uniform covariance comparison by testing all linear functionals. The unconditioned law is needed only to form a finite-path likelihood. No stability claim for its tails is used.

On these histories the conditional expectation of the middle term in (11) is at least

    (1−o(1)) tr(LQLᵀ) tr(S⁻¹).

The squared conditional mean is nonnegative. On all other histories both positive terms of (11) may be dropped. The expectation of the initial subtraction is O(ε ℓ²) = o(1) because the unconditioned second moment of U is O(ℓ²) and the conditioning event has probability tending to one. Since tr(LQLᵀ) tends to κ in probability, for every fixed 0 < a < κ the two positive terms together conditionally cost at least f(p_n,a) on histories of probability tending to one. This uses (3) with S ⪰ p_n. For fixed p let a increase to κ. For p_n = ℓ⁻² I the same argument gives 2m√κ in the limit. When κ = 0 the desired lower bound is zero. This proves both Bayes lower bounds, and the diffuse local prior proves the local minimax lower bound.

## 4. Local upper bounds with vanishing departures

We use O_q and o_q for bounds in the q-th mean norm, for each fixed finite q ≥ 1. For the minimax constructions these bounds are uniform over the indicated set. For a Bayes calculation they may average over the prior. Products can be bounded using twice the moment order and Hölder's inequality.

For the fixed-p prior take Y from (3). For the local minimax upper with κ > 0 use Y = √κ I. Write y_j for the m columns of Y^(1/2). For each column use b = ⌈n^(3/4)⌉ successive commands

    u_t = K x_t + n^(1/4) D^(−1/2) y_j / √b.

The departure size is O(n^(−1/8)). The closed loop for K is F + n^(−1/2) Ω^(1/2) T, uniformly stable for large n. The extra input is bounded, so all state moments are uniformly bounded by geometric summation of the noise and the input. Let r_j be the sum of the b whitened readings in (8) for column j divided by √b. Then

    r_j = U y_j + Ξ_j + O_q(ℓ⁴√(b/n)),                               (14)

where the Ξ_j are independent standard Gaussian vectors independent of the plant. The error follows directly from the bound on T and the state moments. Estimate U by

    Û = (∑ r_j y_jᵀ) (p+Y)⁻¹                    for fixed p,
    Û = (∑ r_j y_jᵀ) Y⁻¹                        for local minimax.

Project the estimate onto the Frobenius ball of radius 2ℓ² to ensure stability. Leaving this ball requires an error of size at least ℓ². Before projection the minimax estimation error is bounded in every fixed mean uniformly on (2) by (14). The fixed-p estimation error has the same moment property after averaging over its prior. In either case the projection changes the estimate by o_q(1) under the corresponding expectation, by the higher moment bounds. This keeps the sharp constant for the weighted quadratic loss.

For the remaining decisions use

    u_t = K x_t − n^(−1/4) D^(−1/2) Ûᵀ L x_t.

This single estimated gain is uniformly stabilizing by (2) and the projection. Its transition tends uniformly to F. For future use, if a stable transition G in a common contracting neighborhood is held fixed after a history ending at x, its conditional expected state Gram over the next k states divided by k equals

    Σ_G + O((1+‖x‖²)/k),        Σ_G = Ω + G Σ_G Gᵀ.                 (15)

Condition here also on the actual plant. This follows by summing the geometric decay of G^j(xxᵀ−Σ_G)(Gᵀ)^j. The map G ↦ Σ_G is smooth there by the invertible Lyapunov equation.

For the probing part the scaled loss in (13) tends to tr Y. Indeed ∑ ‖b_t‖² = tr Y and the target term ∑ E‖UᵀL a_t‖² is O(ℓ⁴ b/n) = o(1). The cross term tends to zero by Cauchy–Schwarz. During the remaining part (15) gives the scaled cost

    E tr[(Û−U)ᵀ LΣLᵀ (Û−U)] + o(1).

Both computations agree with (4) up to o(1) on the normalized scale. Equation (7) applies on the prefix, and the last k_n steps contribute O(k_n/√n) by bounded state and action moments. The predicted scaled stack is bounded in squared mean by (14), so the replacement of weights and gains in (7) works in both directions.

For fixed p, without the vanishing error in (14) or truncation the estimator is the Gaussian posterior mean with independent error rows of covariance (p+Y)⁻¹. Conditioning on (2) changes this expected quadratic loss by o(1) by the Gaussian moment bounds and the probability of the removed tails. Thus the total limit is (3). For the minimax estimate the error from the independent Ξ_j has row covariance Y⁻¹, with o_q(1) additional error uniformly in (2). The upper bound is tr Y + κ tr(Y⁻¹) = 2m√κ. If κ = 0, then L = 0 since Σ ⪰ Ω is positive definite. Using K throughout gives o(√n) regret by (7) and the terminal bound. This finishes the local claims.

## 5. A deterministic controller on a fixed parameter set

We now construct a single sequence of controllers satisfying, uniformly on Θ,

    R_n(π_n,θ) / √n = 2m√κ(θ) + o(1).                               (16)

In this section unadorned steady objects refer to the true pair. The controller uses estimated objects or a known center. The only stability assumption used for this construction is the common contraction specified for Θ and its larger ball. We give the controller for large n when both data-collection portions fit. For smaller n any known safe gain suffices.

### A sign choice and two regression estimates

During a block of b decisions dedicated to coordinate j, start c = 0. After seeing x_t choose s_t = +1 if cᵀ x_t ≤ 0 and −1 otherwise. Update c by adding s_t x_t. Pathwise,

    ‖∑ s_t x_t‖² ≤ ∑ ‖x_t‖².                                       (17)

This follows by expanding the square at each addition. The sign is chosen before the fresh noise, so s_t ξ_{t+1} is conditionally standard Gaussian given the history through x_t. By iteration the signed noises are independent standard vectors and independent of the history at the start of the blocks. No private excitation noise is needed.

At both data-collection stages there is one block for each of the m coordinates. The gains chosen at the start of a stage are fixed for that stage. They and the later gain stay in the safe set, and the extra inputs are uniformly bounded. Geometric summation in the common norm gives bounded state and command moments of all finite orders for the entire run.

We use the following moment bound. For a fixed-length list of b martingale differences with uniformly bounded moments of every finite order, the sum is O_q(√b). For completeness, for scalar differences and an even power 2k, expand the power of the partial sum after adding one more term. The term linear in that difference has zero expectation. If M is the maximum of the 2k mean norms of the partial sums, Hölder bounds the sum of the absolute expected contributions from powers 2 through 2k by C b(1+M^{2k−2}). Thus M^{2k} ≤ C b(1+M^{2k−2}), proving the claim. Apply this coordinatewise and increase the even power for an arbitrary fixed q.

Let G = b⁻¹∑ x_t x_tᵀ in a block. For each state except the first in the block, its conditional second moment before the preceding noise is Ω plus an outer product. Subtracting those conditional moments gives matrix martingale differences. Dropping the nonnegative first row contribution yields

    G ⪰ (1−1/b) Ω + E_b,                E_b = O_q(b^(−1/2)).

Replace eigenvalues of G below λ_min(Ω)/2 by that floor when inverting it, and call the modified Gram G₊. The replacement is needed with probability O(b^(−k)) for every fixed k by the moment bound and Markov's inequality. The modified inverse is uniformly bounded.

Suppose the observed whitened residual in this block has the form

    r_t = M x_t + v_j s_t + ξ_{t+1},

where M and v_j are a bounded matrix and vector determined by the plant and the history before the block. Then

    b⁻¹ ∑ s_t r_t = v_j + O_q(b^(−1/2)),
    (b⁻¹ ∑ r_t x_tᵀ) G₊⁻¹ = M + O_q(b^(−1/2)).                         (18)

The first follows from (17) and the signed Gaussian sum. In the second, the v_j term is controlled by (17) and the noise-state product is a martingale difference. The M term equals M except on the floor event, where its error remains bounded because the eigenvalues of G G₊⁻¹ lie in [0,1]. We can use the first block for the estimate of M and all blocks for the v_j.

### Pilot

Let K₀ be the steady gain at the known center of Θ. Use m blocks of b₀ = ⌈n^(1/3)⌉ decisions with u_t = K₀ x_t + s_t e_j, where e_j denotes a coordinate vector. Apply (18) to r_t = Ω^(−1/2) x_{t+1}. Here

    M = Ω^(−1/2)(A + B K₀),                  v_j = Ω^(−1/2) B e_j.

Solve these two linear identities for the pair using the estimates, and project that pair onto Θ in Euclidean parameter norm. The projection cannot increase its distance to the true pair. Call the result θ̂ = (Â,B̂). Uniformly,

    θ̂ − θ = O_q(n^(−1/6)).

Use hats on steady objects computed at θ̂. By smoothness on the compact set their errors have the same order.

### Main blocks

Set b = ⌈n^(2/3)⌉, α = max(κ̂,n^(−1/6))^(1/4) and β = κ^(1/4). Use m blocks with the same sign choice and

    u_t = K̂ x_t + n^(1/4) D̂^(−1/2) α s_t e_j / √b.

Define the following unknown coefficients only for analysis,

    M = Ω^(−1/2)(A + B K̂ − F̂),              U = n^(1/4) Ω^(−1/2)(B−B̂) D̂^(−1/2).

The observed r_t = Ω^(−1/2)(x_{t+1}−F̂ x_t) satisfies

    r_t = M x_t + α U s_t e_j / √b + ξ_{t+1}.

Here M = O_q(n^(−1/6)). The coefficient of s_t is uniformly bounded by compactness and n^(1/4)/√b ≤ 1. By (18) the state regression gives M̃−M = O_q(n^(−1/3)). Estimate U column by column with

    Û e_j = (α√b)⁻¹ ∑_{block j} s_t r_t.

By (17) and the signed-noise calculation,

    Û = U + α⁻¹ Ξ + O_q(n^(−1/8)),                                    (19)

where Ξ has independent standard Gaussian entries and is independent of the pilot. Indeed the omitted term in column j is M(∑ s_t x_t)/(α√b), and α⁻¹ ≤ n^(1/24).

Form the estimates

    B̃ = B̂ + n^(−1/4) Ω^(1/2) Û D̂^(1/2),          Ã = F̂ + Ω^(1/2) M̃ − B̃ K̂.

If this pair leaves the larger safe ball, replace it by the pilot estimate. The unmodified estimates have errors ΔB = B̃−B = O_q(n^(−5/24)) and ΔA = Ã−A of the same order, by (19) and the formula for Ã. Since the distance from Θ to the outside of that ball is positive, replacement has probability O(n^(−k)) for every fixed k. It changes all the error estimates below by terms smaller in mean than any prescribed inverse power, by Hölder and the estimates for higher moments.

For the final part of the run use the steady gain K̃ computed at this pair. The state coefficient error at the true gain is

    ΔA + ΔB K = Ω^(1/2)(M̃−M) + ΔB(K−K̂) = o_q(n^(−1/4)).                   (20)

The leading error is thus in exactly the subspace identified by (6). Smoothness and that equation give

    n^(1/4) D^(1/2)(K̃−K) = −α⁻¹ Ξᵀ L + o_q(1).                              (21)

In detail, the leading factor multiplying ΞᵀL is D^(−1/2) D̂^(1/2), which differs from I by O_q(n^(−1/6)). This absorbs the possible growth n^(1/24) of α⁻¹. The term from (20) vanishes at this scale. The scaled Taylor remainder is O_q(n^(1/4−10/24)).

The clipping of α merely handles centers where κ is small. The inequality for fourth roots gives α ≥ n^(−1/24) and |α−β| = O_q(n^(−1/24)). Also ‖L‖ ≤ C β² since Σ ⪰ Ω. Thus

    ‖L/α − L/β‖ ≤ C |α−β| (1 + |α−β|/α) = o_q(1),

where L/β is taken to be zero at β = 0. We may replace α by β in (21) with this convention. In particular the scaled gain error has bounded moments uniformly, including at κ = 0.

### Cost of the controller

In (4) we may use the true steady K,D at an additive O(1) error in expectation for this controller. This follows from (5) and the uniform second moments of the commands and states. The pilot costs O(n^(1/3)). The main blocks have expected total cost O(b n^(−1/3)) = O(n^(1/3)) from the difference K̂−K alone by Hölder. The direct cost of their extra inputs divided by √n is

    E[α² tr(D D̂⁻¹)] = m√κ + o(1).

The cross term between those inputs and the gain mismatch is o(√n) by Cauchy–Schwarz. These estimates account for all costs before K̃ is used.

In the final part, condition on the history at its start and the actual pair. Apply (15) with G = A+B K̃. Its covariance differs from Σ by O_q(n^(−1/4)) by (21) and smoothness, and the remaining length divided by n tends to one. With (21), Hölder and the bounded scaled gain moments, the normalized cost of that part is

    E tr[Ξᵀ LΣLᵀ Ξ] / β² + o(1) = m√κ + o(1)

with the same zero convention. Only the second moments of the iid entries are needed for the trace. This proves (16).

## 6. Passing from local to fixed lower bounds

For the fixed minimax problem take any center in the interior of Θ. Its entire local family (2) lies in Θ for large n. The local lower bound applies even if the center is given to the controller. Taking the supremum over interior centers gives the maximum over Θ by continuity.

For the Bayes lower bound one must compare prior densities. Let ψ be nonnegative, continuous, compactly supported inside the open set of interior points where ρ > 0, with ψ ≤ ρ. It need not have integral one. Mix the diffuse local priors from (1) and (2) over centers with density ψ. Their local coordinates have a common distribution independent of the center. Denote the density of the resulting finite measure by q_n.

Uniformly over (2), for fixed T,U the map taking a center to its actual pair in (1) is the identity plus a function whose value and first derivative are o(1) on a neighborhood of the support of ψ. This follows from the smoothness of the steady matrices and the powers of n in (1). To see the density comparison globally, multiply this displacement by a smooth cutoff equal to one near the support and zero outside the larger safe ball. The extended displacement has Lipschitz constant o(1) on the whole parameter space. For large n the extended map is a bijection by the contraction equation for its inverse. The inverse differs from the identity by o(1), and its Jacobian determinant tends uniformly to one. Change of variables and uniform continuity of ψ, extended by zero, now give

    sup_θ |q_n(θ)−ψ(θ)| → 0.

The support remains in a compact subset of the region where ρ is bounded below by a positive constant. Hence q_n ≤ (1+o(1))ρ pointwise. Nonnegativity of the regret implies that its integral under ρ dominates its integral under q_n up to that factor.

Take any sequence of controllers. At each center its conditional integral under the local prior has normalized limit inferior at least c at that center by Section 3, even if the controller were told the center. Fatou's lemma gives a lower bound ∫ c ψ. Continuous cutoffs supported inside the positive interior region can exhaust it, so these lower bounds approach ∫ c ρ. The boundary of the ball has Lebesgue measure zero. Taking controllers approaching the infimum proves the claimed Bayes lower bound. Together with (16) this completes the fixed-set theorem.

## 7. A single continuation value for the physical local Bayes problem

There is another way to attain **both local Bayes limits**, including the diffuse sequence of priors used for the lower bound. It uses unrestricted controls and can make initial commands of order n^(1/4). It uses the known local center. This result does not give a stage-free controller for the fixed-set theorem.

At the beginning of turn t, form Q,C,J,S from all past rows by (9). Let E_t denote expectation under the actual posterior given the past and current state. Write j = n−t, a = x_t/√n and β_t = κ(n−t)/n. Let V_j^θ be the told physical cost with j decisions remaining, computed by the Riccati recursion in Section 1, including its state-independent term. Use the single continuation

    W_t(x_t,belief) = E_t V_j^θ(x_t) + √n β_t tr(S⁻¹),                W_n = 0.

The rule minimizes the conditional expectation of the actual current cost plus W_{t+1} after the real write. By the posterior tower property and (4), the part that depends on the command, divided by √n, has the form

    (b−g_t)ᵀ N_t (b−g_t) + β_{t+1} tr[(S′)⁻¹],
    b = n^(−1/4) D^(1/2) (u_t−Kx_t),
    S′ = S + (b−Ja)(b−Ja)ᵀ / (1+aᵀQ⁻¹a),                           (22)
    N_t = D^(−1/2) (E_t D_j(θ)) D^(−1/2),
    g_t = n^(−1/4) D^(1/2) (K̄_t−K)x_t,
    K̄_t = (E_t D_j(θ))⁻¹ E_t[D_j(θ) K_j(θ)].

The two D matrices without a θ argument in N_t are at the known center. The precision blocks are determined by the belief, since on the interior of the truncation set the negative log density has their joint matrix as the Hessian in each row of [T,U]. The Schur update does not depend on the realized next state. Thus only current posterior expectations enter (22). This is an exact one-step backup of the displayed candidate value. The result concerns the policy's leading Bayes cost, without asserting an exact Bellman equation for that candidate.

**A simpler rule with the same limits** uses (22) with N_t = I and g_t = −M_tᵀL a. Here M_t can be the actual posterior mean of U or the unconditioned Gaussian regression mean of U projected onto the ball of radius ℓ². The latter requires only the design and the sum of responses times regressors. This rule uses the first-order physical action loss with the same remaining uncertainty estimate. In both rules N_t is uniformly bounded above and below by positive multiples of I.

Use a measurable global minimizer in (22). The score is continuous and coercive. Comparing with g_t bounds all minimizers inside the closed ellipsoid (b−g_t)ᵀ N_t (b−g_t) ≤ β_{t+1} tr(S⁻¹). A measurable choice exists by measurable minimization on this compact set, or by taking successively the smallest coordinate among minimizers. At zero radius the choice is unique.

### Reducing the action search

No simultaneous diagonalization of the action cost and the precision is needed. Suppress the turn index, put δ = 1+aᵀQ⁻¹a, c = g−Ja, w = S^(−1/2)(b−Ja) and s = ‖w‖². The rank-one inverse formula reduces (22), up to a constant, to

    wᵀ A_s w − 2 wᵀv,         ‖w‖² = s,
    A_s = S^(1/2) N S^(1/2) − β_{t+1} S⁻¹/(δ+s),     v = S^(1/2) N c.

The outer search is over one scalar s. A compact interval suffices since the comparison ellipsoid implies

    √s ≤ ‖S^(−1/2)‖ [‖c‖ + √(β_{t+1} tr(S⁻¹)/λ_min(N))].

For s = 0 take w = 0. Otherwise choose λ ≥ −λ_min(A_s) so that (A_s+λI)w = v and ‖w‖² = s. For λ above the endpoint the squared solution norm decreases continuously to zero, strictly when v ≠ 0. If it diverges or has limiting value greater than s as λ decreases to the endpoint, a root above the endpoint exists. In the remaining case v is orthogonal to the minimum eigenspace. At the endpoint augment the minimum norm solution by a vector from that eigenspace to attain the required length. For any other vector of the same length the objective difference is its squared displacement from w weighted by A_s+λI, which is nonnegative. This solves the inner problem globally. The remaining scalar search still requires a global minimum.

### One row at zero context

For any positive definite S with ordered eigenvalues λ₁ ≤ ... ≤ λ_m, and any β > 0, consider

    min_b  ‖b‖² + β tr[(S+bbᵀ)⁻¹].                                    (23)

If μ_i are the ordered eigenvalues after the row, rank-one interlacing gives λ_i ≤ μ_i ≤ λ_{i+1} with λ_{m+1} = ∞. The objective is the sum of μ_i + β/μ_i − λ_i. Each summand separately is minimized at ν_i equal to √β clamped to that interval. These choices are jointly attainable. Raise one smallest eigenvalue to max(λ₁,√β) by taking b in a smallest eigendirection with squared norm (√β−λ₁)₊, then sort. This gives precisely the ν_i. In particular m successive uses with constant β lift every eigenvalue below √β to that level.

This fact also solves the corresponding ideal regression problem. Suppose the inputs a_t are fixed, the observations are T a_t + U b_t + ξ_{t+1}, and the charged loss is ‖b_t+UᵀL a_t‖², with only the observation revealed. Use an unconditioned Gaussian prior as in (9), and put β_t = ∑_{i≥t} ‖L a_i‖². With at least m leading zero inputs, use the simpler version of (22) with the unprojected exact Gaussian mean. It first makes the design in (3). On all subsequent rows, choosing b = −MᵀL a in the comparison gives a telescoping upper bound V_t(S) on subsequent cost since the exact conditional variance term is ‖L a‖² tr(S⁻¹). Thus the total cost is at most f(p_n,β₀). The lower bound (11)–(12) is within ε E‖UᵀL‖² of that number. In particular it is sharp as this correction vanishes. In the physical problem the initial state need not be zero, and the inputs themselves depend on the controls. We handle those two issues next.

### Control of the physical trajectory

Write S_t for the precision before turn t, w_t = tr(S_t⁻¹), d_t = b_t−g_t and h_t = d_tᵀ N_t d_t. By comparison in (22) with b = g_t and monotonicity in (10),

    h_t ≤ β_{t+1}(w_t−w_{t+1}),
    ∑_{t≥i} [h_t + κ w_t/n] ≤ β_i w_i.                              (24)

In particular w_t decreases from w₀ = O(ℓ²). These inequalities hold also for κ = 0.

In physical coordinates the action has the form

    u_t = K_t^c x_t + n^(1/4) D^(−1/2) d_t,

where K_t^c is K̄_t for the exact backup and K−n^(−1/4)D^(−1/2) M_tᵀL for the simpler rule. For the exact backup, (5), smoothness of the steady gain and uniform boundedness of the weights and their inverses give

    ‖K_t^c−K‖ ≤ C (n^(−1/4) ℓ² + r^{n−t}).

The same holds for the simpler rule by ‖M_t‖ ≤ ℓ². The true transition at K_t^c hence contracts in a common state norm by r₁ < 1 up to the last fixed number of decisions. On that fixed suffix its norm is bounded by a constant. Products of any k successive transitions therefore still have norm at most C r₁^k, including for these adaptive coefficients. The total squared size of the second input in the action is bounded by C√n ℓ² pathwise by (24). Geometric convolution gives

    ∑_{t<n} ‖x_t‖² ≤ C (1 + √n ℓ² + ∑_{t≤n} ‖ξ_t‖²),
    ‖x_t‖ = O_q(1+n^(1/4) ℓ)     uniformly in t.                     (25)

The second bound follows by summing the noise with geometric weights and applying Cauchy–Schwarz to the inputs d_t. Coupling to the nominal x⁰ as in Section 3 gives

    E ∑_{t<n} ‖x_t−x_t⁰‖² / n = O(n^(−1/2) ℓ⁴).                       (26)

Indeed the squared input from r^{n−t} x_t is bounded in sum expectation by C√n ℓ² by (25) and the geometric series. The other terms are bounded by (24)–(25) exactly as in Section 3.

For t ≥ n−k_n the state and command have bounded second moments. Split the recursion at n−2k_n. The effect of that initial state is bounded in second mean by C r₁^{k_n}(1+n^(1/4) ℓ), which vanishes on enlarging C₀ if needed. The recent inputs have total squared magnitude at most C√n β_{n−2k_n}w₀ = O(k_n ℓ²/√n) by (24), and the geometrically weighted noise has bounded second moment. The command bound follows from the same input estimate.

### Conditional uncertainty and state averaging

For both versions of (22), the Bayes regret divided by √n is at most

    E ∑_{t<n} h_t + E ∑_{t<n} Var_t(UᵀL a_t) + o(1),                (27)

where Var_t is the trace of conditional covariance under the actual posterior. We justify this separately for the physical backup and the simpler version.

For the exact backup, write the normalized conditional loss from (4) in variable b as

    E_t [(b−b_θ)ᵀ N_θ (b−b_θ)],
    N_θ = D^(−1/2) D_j(θ) D^(−1/2),    b_θ = n^(1/4)D^(1/2)(K_j(θ)−K) a_t.

That loss splits into h_t and its minimum over b. On t < n−k_n, by (7) we have ‖N_θ−I‖ ≤ δ_n and ‖b_θ+UᵀL a_t‖ ≤ δ_n ‖a_t‖, where δ_n = O(n^(−1/4)ℓ⁴ + n^(1/4) r^{k_n}) tends to zero faster than any inverse power of ℓ for large enough C₀. Evaluating the minimum at b = −(E_t U)ᵀL a_t bounds it by Var_t(UᵀL a_t) + C δ_n(1+ℓ⁴)‖a_t‖². The error sums to o(1) by (25). On the last k_n turns the entire normalized expected physical loss is O(k_n/√n) by the terminal second moment estimate.

For the simpler rule, the expected sum of the normalized physical losses differs from E∑ ‖b_t+UᵀL a_t‖² by o(1). On the prefix this follows from the same bounds on N_θ,b_θ, (24), (25), and ‖U‖,‖M_t‖ ≤ ℓ². For the terminal part use the second moment estimate for actual loss, and (24) and the factor 1/n in the squared state terms for predicted loss. With M_t = E_t U the predicted conditional loss equals h_t + Var_t(UᵀL a_t). We check the substitute regression mean below.

Up to o(1) in the whole sum, the expected conditional variances in (27) are bounded above by

    E ∑_{t<n} w_t ‖L x_t‖²/n.                                        (28)

Indeed, under the unconditioned posterior the variance at that row is exactly w_t ‖L a_t‖². If its posterior mass outside (2) is q_t, conditioning increases the variance by at most a factor 1/(1−q_t), by centering at the old mean. Under the conditioned joint law the probability of any q_t > n⁻² is smaller than every inverse power of n. This follows by a union bound, Markov's inequality and the estimate in Section 3 because the Gaussian prior tail outside (2) is at most C exp(−c ℓ²). On the exceptional histories the actual conditional variances sum to at most C ℓ⁴∑ ‖x_t‖²/n. The expected contribution there is o(1) by (25) and Cauchy–Schwarz. On the other histories the factor error is negligible since w_t = O(ℓ²).

The same argument verifies the substitute mean. At a history with q_t ≤ n⁻² the Gaussian posterior mean differs from E_t U in Frobenius norm by at most √(d w_t q_t)/(1−q_t), by subtracting the unconditioned centered variable on the removed event and using Cauchy–Schwarz. Projection cannot increase its distance to E_t U. On the exceptional event both projected and true means have norm at most ℓ². Thus E∑ ‖(M_t−E_t U)ᵀL a_t‖² = o(1) by (25). The cross term with d_t is also o(1) by Cauchy–Schwarz and (24), since the former estimate is O(ℓ²/n²) plus a term decaying faster than every inverse power of n. This proves (27) for the projected mean.

The expression (28) differs from E∑ κ w_t/n by o(1), even though w_t is adaptive. First replace the states by x⁰ by (25), (26) and Cauchy–Schwarz at cost O(n^(−1/4) ℓ⁴). Next put

    Z_j = ∑_{t<j} (‖L x_t⁰‖²−κ).

The geometric covariance bound in Section 3 gives E|Z_j|² ≤ C n for every j ≤ n, including the bounded summed bias from a fixed initial state. On a grid of spacing ⌈√n⌉ the expected maximum absolute value is O(n^(3/4)) by summing these second moments before taking the square root. Between grid points the uncentered sums increase, so the maximum absolute value on the whole interval is at most the grid maximum plus κ⌈√n⌉, including the last endpoint in the grid. Summation by parts now bounds |∑ w_t(‖L x_t⁰‖²−κ)| by w₀ max_j |Z_j| pathwise because the weights decrease. Dividing by n proves the claim. For κ = 0, (24) and (27)–(28) already give o(1) normalized regret. Hence assume κ > 0 below.

### What the first m actual decisions do

For these finitely many turns, (25) gives a_t = O_q(n^(−1/4) ℓ), and (24) gives b_t = O_q(ℓ). From (9),

    ‖Q⁻¹‖ ≤ ℓ⁶,       J = O_q(n^(−1/4) ℓ⁸),       ‖S_t⁻¹‖ ≤ C ℓ².

On the first m turns we compare (22) to (23) with β = κ. At both the actual chosen b and a minimizer of (23), the difference is o_q(ℓ^(−k)) for every fixed k. Indeed ‖g_t‖ = O_q(n^(−1/4) ℓ³) by (25) and the bound on K_t^c−K. The matrix N_t differs from I by at most δ_n on these turns. The matrix difference between the update (10) and S_t + bbᵀ is bounded by

    2 ‖b‖ ‖Ja_t‖ + ‖Ja_t‖² + ‖b‖² a_tᵀQ⁻¹a_t.

This is O_q(n^(−1/2)) times a fixed power of ℓ. The inverse difference is bounded by that error times C ℓ⁴ by the inverse difference identity and the lower bound p_n on each updated matrix. Also |β_{t+1}−κ| = O(1/n) and a minimizer of (23) has bounded norm. Hence the chosen b has objective gap in (23) of o_q(ℓ^(−k)) for every k.

For clarity, this small objective gap controls the updated eigenvalues even in the diffuse case p_n → 0. Write μ_i for the eigenvalues of S_t + bbᵀ and ν_i for the clamped eigenvalues in (23). For g(s) = s+κ/s we have

    g(μ_i)−g(ν_i) ≥ κ(μ_i−ν_i)² / (μ_i ν_i²),

by subtracting the tangent at ν_i and using that its linear term toward the feasible μ_i is nonnegative. Each gap is nonnegative and bounded by the whole objective gap. The largest μ_i and ν_i are O_q(1+ℓ²) by (9), (24), (25) on these m turns. By Hölder, each eigenvalue error is therefore o_q(ℓ^(−k)) for every fixed k. The actual Schur update has the same conclusion by the matrix error estimate and the eigenvalue perturbation inequality. Clamping a fixed number to an interval is Lipschitz in the endpoints. Iterating for m turns gives the eigenvalues of S_m up to o_q(ℓ^(−k)) as

    max(λ_i(p_n),√κ),     i = 1,...,m.

The actual sum of h_t on these turns differs from tr(S_m−p_n) by o_1(1), by the same bounds for the mean shift and the Schur update. Also w_m differs in mean by o(1) from the sum of the reciprocals of the displayed eigenvalues, since all inverse norms grow at most as C ℓ².

Finally, (27)–(28) and the averaging argument bound normalized regret by E∑ [h_t+κ w_t/n]+o(1). The w_t terms for the first m decisions contribute o(1). On the remainder use (24) beginning at i = m. The resulting bound is

    E[tr(S_m−p_n) + β_m tr(S_m⁻¹)] + o(1) = f(p_n,κ) + o(1).

Section 3 proves the matching lower bounds for both sequences of priors. Each rule uses the same form of (22) on every turn. This argument explains why the unsaturated cost of living with the current uncertainty can suffice in a one-row backup. The first decisions themselves implement the spectral design, and the remaining costs are paid by the telescoping comparison. The rule requires a global minimum in (22). The proof gives no guarantee for an arbitrary stationary point.
