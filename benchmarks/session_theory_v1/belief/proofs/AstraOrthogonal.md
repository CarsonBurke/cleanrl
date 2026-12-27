# A finite family of unknown orthogonal actuators

An unknown fixed matrix B has prior p on N distinct orthogonal d-by-d matrices B_i. At each step the agent observes x, chooses any a in R^d, and sees y = x + B a + ε with fresh ε distributed as N(0,vI), v > 0. The stage loss is ‖y‖². A told agent uses a = −Bᵀx and pays dv in expectation. Write Z_n for the expected excess over n dv and OPT_n for the infimum of Z_n over all history-dependent controllers with the same prior and observations. A single analytic life value and its one-step greedy actor satisfy

    Z_n ≤ U_n ≤ K(p,B) OPT_n                 for n ≥ 2.

The constant is independent of n, x and v. For n = 1 the actor is optimal. With a mean-zero prior the bound below depends only on N and d. The construction allows singular B_i − B_k, including matrices that agree on whole subspaces. Remove zero initial masses and combine identical matrices first. For N = 1 use the told action throughout.

## Life value and closed-form backup

Use the current posterior p. Write H_ik = √(p_i p_k) for each unordered pair, λ = 1/(8v), M = 2(N−2), and A = 1 for N = 2, A = 2 otherwise. For a pair abbreviate

    D = B_i − B_k
    t = t_ik = ‖Dᵀx‖
    G = I + DᵀD/4
    k_ik = det(G)^(−1/2)
    b_ik = A v ‖D‖_F² / (1−k_ik).

All b_ik are finite and positive. Put b_max = max b_ik and C = A(1+2M)/λ + M b_max. Define

    F_ik(x) = A t_ik² + C + b_ik exp(−λ t_ik²)
    U_n(p,x) = Σ_{i<k} H_ik F_ik(x)         for n ≥ 1
    U_0 = 0.

The actor minimizes the following function of the current action alone.

    Q_n(a) = z(a) + E U_{n−1}(p',y)
    z(a) = Σ_i p_i ‖x + B_i a‖².

For n = 1 the minimizer is −(Σ_i p_i B_i)ᵀx. For n ≥ 2 the contribution of each pair to the expectation is

    H_ik exp(−λ s²) [
        A (‖r‖² + v ‖D‖_F²) + C + b_ik k_ik exp(−λ rᵀ G⁻¹ r)
    ]
    s = ‖Da‖
    m = x + (B_i+B_k)a/2
    r = Dᵀm.

Indeed, let q_i be the density of N(x+B_i a,vI) and q = Σ_i p_i q_i. Bayes' rule gives q √(p'_i p'_k) = H_ik √(q_i q_k). Completing the square makes √(q_i q_k) equal to exp(−λ s²) times the density of N(m,vI). The displayed formula follows by integrating the quadratic and exponential under that Gaussian, including when D is singular.

The score is continuous and coercive, so a minimizer exists. Any action scoring no worse than the explicit witness below suffices for the bound. For example, one can include the witness and the immediate minimizer in a finite list, score them with the formula, and keep any improvement. No action sequence, simulated observation, or fitted continuation is needed. Update p only from the actual observed y, using p'_i = p_i q_i(y)/q(y).

## Drift proof

Let j maximize p_j and take a = −B_jᵀx as a witness. Its excess is Σ_{i≠j} p_i t_ij². For a pair let Δ_ik be F_ik(x) minus its expected next contribution divided by H_ik. The formula above and b_ik(1−k_ik) = A v ‖D‖_F² imply

    Δ_ik ≥ A t² + C + b_ik exp(−λ t²)
            − exp(−λ s²) [A ‖r‖² + C + b_ik].

Write g(z) = 1 − exp(−λ z²). We use z² exp(−λ z²) ≤ g(z)/λ.

For each pair involving j, orthogonality gives s = t and m = (B_i−B_j)a/2, so ‖r‖ ≤ t. Therefore

    Δ_ij ≥ (A t² + C) g(t) ≥ A t² + (C−A/λ)g(t).

For N = 2 this proves the claim directly. For the other pairs put η = 1/(2M). The identity Dᵀ(B_i+B_k) = −(B_i+B_k)ᵀD gives ‖r‖ ≤ t+s. By (t+s)² ≤ (1+η)t² + (1+1/η)s²,

    Δ_ik ≥ −Aη t² − b_ik g(t)
             + [C − A(1+1/η)/λ] g(s)
           ≥ −Aη t² − b_max g(t).

For f(z) equal to z² or g(z), the triangle inequality gives

    f(t_ik) ≤ 2 [f(t_ij) + f(t_kj)].

For g this uses 1−exp(−2u−2w) ≤ 2(1−exp(−u)) + 2(1−exp(−w)) for u,w ≥ 0. Since H_ik ≤ H_ij and H_ik ≤ H_kj, summing H_ik f(t_ik) over pairs excluding j costs at most M times the sum over pairs involving j. The choice of C absorbs every negative g term. The remaining drift is at least

    A(1−Mη) Σ_{i≠j} H_ij t_ij²
    = Σ_{i≠j} H_ij t_ij² ≥ Σ_{i≠j} p_i t_ij².

Consequently Q_n(a) ≤ U_n for the witness, including the last step where the continuation vanishes. Summing conditional inequalities for the chosen actor proves Z_n ≤ U_n. In fact, the stationary witness by itself also has bounded total expected excess over an infinite life.

## Comparison to the adaptive optimum

In this section p is the initial prior. Write P = Σ_i p_i B_i, J = I − PPᵀ, H = Σ_{i<k} H_ik. The minimum first excess is

    R(x) = xᵀJx = Σ_{i<k} p_i p_k t_ik².

For any first action, put z = z(a) and p_min = min_i p_i. Since each ‖x+B_i a‖² ≤ z/p_min, every q_i dominates

    2^(−d/2) exp(−z/(v p_min)) times the density of N(0,vI/2).

This follows from ‖y−u‖² ≤ 2‖y‖² + 2‖u‖². For any adaptive second action a₂(y), the second expected excess is the integral of Σ_i p_i q_i(y) ‖B_iᵀ y + a₂(y)‖². Replacing all q_i by the common lower density and then minimizing pointwise gives at least v c exp(−z/(v p_min)), where c = 2^(−1−d/2) tr J > 0. Positivity follows from tr J = Σ_{i<k} p_i p_k ‖B_i−B_k‖_F². The argument also holds conditional on any policy randomness. Thus for n ≥ 2,

    OPT_n ≥ max{R(x), v min(p_min,c)},

by u + exp(−u) ≥ 1 for u ≥ 0. Since H_ik ≤ p_i p_k / p_min, a valid ratio is

    K(p,B) = A/p_min + H(C+b_max)/(v min(p_min,c)).

When P = 0, write T = ‖x‖². The first cost is T+‖a‖². Using the common density centered at x instead of 0 bounds the second cost below by

    2^(−d/2) exp(−‖a‖²/v) (T + dv/2).

It follows that OPT_n ≥ T + c_d v, where c_d = d·2^(−1−d/2) ≤ 1. Now t_ik² ≤ 4T gives the sharper ratio

    K = H max{4A, (C+b_max)/(c_d v)}.

This is bounded only in terms of N,d since H ≤ (N−1)/2 and b_ik ≤ 4 A v (1+d+√(1+d)). The latter uses det G ≥ 1+‖D‖_F²/4 and ‖D‖_F² ≤ 4d. The lower bound includes x = 0. At n = 1 the actor achieves the exact one-step optimum even when it is zero.

For B = ±1, v = 1 this potential reduces to 2√(p₁p₂) times [2x² + 4 + (4+2√2) exp(−x²/2)].
