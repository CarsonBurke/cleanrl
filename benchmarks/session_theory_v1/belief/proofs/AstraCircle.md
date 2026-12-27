# Continuous unknown rotations with a logarithmic life value

Consider the complex plane (d = 2) or the quaternions (d = 4), with their usual real Euclidean norm. A fixed unknown unit b acts by left multiplication. At each step observe x, choose any a, then observe

    y = x + b a + ε,       ε ∼ N(0,I_d) independently.

The stage loss is ‖y‖². Knowing b would allow a = −b̄ x, where the bar means conjugation, for expected loss d. Write Z_n for expected excess over n d, equivalently the expected sum of ‖x + b a‖². Let OPT_n minimize this excess among arbitrary history-dependent controllers with the same initial law and observations. For noise variance v > 0, apply everything below to x/√v and a/√v. Multiply the resulting costs by v and actions by √v.

Take the uniform initial law on the sphere, or any density proportional to exp(h·b) with respect to uniform measure on that sphere. The dot denotes a real inner product. The following holds at every such posterior, uniformly over x, h and horizon n ≥ 2.

    [w ‖x‖² + (α/3) log(1+n w)]/(1+α) ≤ OPT_n ≤ Z_n ≤ U_n
    α = 2(d−1)/(3π)
    w = 1 − ‖E b‖²
    U_n = 2w ‖x‖² + 4L w exp(−‖x‖²/2) + (4L/c) log(1+n w)
    L = 6d,       c = log(1+1/d).

Here Z_n refers to the actor defined below. This is a constant-factor guarantee on the price of uncertainty, even from x = 0. For n ≥ 2, log(1+n w) ≥ w log 3, so a ratio is

    (1+α) max{2, (12L/α)(1/log 3 + 1/c)}.

The constants are conservative. For one remaining step the actor minimizes immediate expected loss exactly. A point mass is the told case.

## Sufficient statistic and two variance inequalities

Let κ = ‖h‖ and choose u = h/κ if κ > 0, or any unit vector otherwise. Write μ = E b = ρu, w = 1−ρ², and V = Var(b·u). Observing y updates h to h + (y−x) ā. In fact the log likelihood, up to terms constant in b, is (y−x)·(b a) = ((y−x) ā)·b. The action choice can depend on all past data. The conditional likelihood still has this form.

One may compute ρ using the modified Bessel functions I_ν,

    ρ = I_{d/2}(κ)/I_{d/2−1}(κ)      when κ > 0
    V = w − (d−1)ρ/κ.

At κ = 0 use ρ = 0, V = 1/d. To see the formulas, the coordinate z = b·u has density proportional to exp(κ z)(1−z²)^((d−3)/2) on (−1,1). Integrating against its power series gives a normalizer proportional to κ^(1−d/2) I_{d/2−1}(κ). Its logarithmic derivative is ρ. Differentiating the mean gives ρ' = V > 0. Integrating the derivative of exp(κ z)(1−z²)^((d−1)/2) gives κ E(1−z²) = (d−1)ρ.

We will use

    (d−1)/(κ+d−1) ≤ w,       κw ≤ dρ,       V ≤ min(w/d, w²).

For the first bound, κw ≥ (d−1)ρ ≥ (d−1)ρ². For the second set R = κw−dρ. Direct differentiation gives

    (κ^(d−1) R)' = −2 κ^d ρ V.

Hence R < 0 when κ > 0, implying V ≤ w/d. To prove V ≤ w² it suffices to show F = κρw/(d−1) ≤ 1. This function starts at zero. At a hypothetical first hit of 1, the strict bound on κw implies ρ² > (d−1)/d. At that point V = w² and

    F' = (w/ρ)[1 − (3−1/(d−1))ρ²] < 0.

This contradicts a first hit from below. At κ = 0 all bounds hold directly.

## A closed-form actor backup

Take U_0 = 0 and use the displayed U_n for n ≥ 1. The exact actor backup scores z(a) + E U_{n−1}(h',y), where

    T = ‖x‖²,       r = ‖a‖²,       γ = x·(u a)
    z(a) = E ‖x + b a‖² = T + r + 2ρ γ.

The following analytic upper bound on that score already suffices for the theorem. For n ≥ 2 choose a minimizer of

    S_n(a) = z(a) + 2 min{J₀(a), J₁(a)} + 4L·2^(−d/2) w
               + (4L/c) log(1 + (n−1)w/(1+r w/d))
    J₀(a) = w(d+z(a)) − 4ρ V γ
    J₁(a) = d (z(a)+d+2)/r              for r > 0, or +∞ at 0.

For n = 1 take a = −μ̄ x. Only the observed transition is used for the posterior update. All inputs to S_n are current sufficient statistics and analytic moments. There is no need to fit a model, sample a latent actuator or branch over beliefs.

For fixed r the score is nondecreasing in γ because V ≤ w/d and d ≥ 2. Thus for T > 0 take a = −ℓ ū x/√T with ℓ ≥ 0, so r = ℓ² and γ = −ℓ√T. For T = 0 any fixed direction suffices. This reduces minimization to the lower of two scalar minima, one per J term. Evaluate ℓ = 0 for J₀ and the positive stationary points of both branches. The derivatives are rational. Clearing the positive factors

    (1+ℓ²w/d)(1+ℓ²w/d+(n−1)w)

and, for J₁, an extra ℓ³, yields polynomials of degree at most eight. Both branches diverge at infinity and J₁ diverges at zero. Alternatively, any candidate scoring at most S_n(−ū x) gives the same guarantee. This includes evaluating a finite set containing that action.

The exact backup can also be defined without any latent draws. Its predictive density at y equals

    (2π)^(−d/2) exp(−(‖y−x‖²+r)/2) Z(‖h+(y−x) ā‖) / Z(κ),

where Z is the spherical normalizer with respect to uniform measure. Minimizing the exact score obeys the same bound since it lies below S_n pointwise. The finite algebraic minimization above is for S_n.

## Verification of the upper bound

Write w' for the posterior variance trace given y. For any estimator of b based on y, its conditional squared-error risk is at least w'. This remains true after multiplication by any nonnegative function of y.

* Using the fixed estimator μ gives E[w' ‖y‖²] ≤ J₀. Indeed, ‖b−μ‖² = w − 2ρ(b·u−ρ), and E[(b·u−ρ)b] = V u by symmetry.
* For r > 0, the estimator (y−x) ā/r has squared error ‖ε‖²/r. Multiplying by ‖y‖² and averaging gives J₁, using E ‖ε‖⁴ = d(d+2).
* The estimator μ also yields E[w' exp(−‖y‖²/2)] ≤ 2^(−d/2) w by integrating the exponential against the Gaussian noise conditional on b.
* A fixed convex combination of μ and the second estimator has risk (1−s)²w + s²d/r at weight s for the second. Minimizing over s gives E w' ≤ w/(1+r w/d), also valid at r = 0. Jensen's inequality now bounds the expected logarithm in the continuation.

Together these prove that S_n dominates the exact score. For a witness take a = −ū x. Now r = T, γ = −T, and z(a) = qT for q = 2(1−ρ) ≤ 2w. The preceding variance bounds imply

    J₀ ≤ d w + 6w² T
    J₁ ≤ 2d w + d(d+2)/T             for T > 0
    min{J₀,J₁} ≤ [2d + √(6d(d+2))] w ≤ Lw.

The last line uses the geometric mean of the two T-dependent terms for T > 0 and J₀ alone at zero. The logarithmic drift at this witness is

    log(1+n w) − log(1+(n−1)w/(1+T w/d))
    ≥ log(1+min(T,1)w/d) ≥ c min(T,1)w.

The first inequality holds because the drift increases in T and for T ≤ 1 the denominator 1+(n−1)w+T w/d is at most 1+n w after combining the logarithms. The second follows by concavity. Since 1−exp(−T/2) ≤ min(T,1) and 2^(−d/2) ≤ 1/2, the logarithmic drift pays for the full continuation bound 4Lw less the current exponential term. Thus S_n(−ū x) ≤ U_n. At the final step z(−μ̄ x) = wT ≤ U_1. Summing the conditional inequalities proves Z_n ≤ U_n.

## A lower bound allowing arbitrary adaptive control

Fix any controller with finite total expected excess C over n steps. Index the initial state by 0. Let x_i, κ_i, w_i be pre-action quantities and Q_i = Σ_{j<i} E ‖a_j‖². Write T = ‖x_0‖². Every action has conditional expected excess at least w_i ‖x_i‖². In particular C ≥ wT.

For i ≥ 1 the actual state is a fresh standard Gaussian plus a random shift chosen before that noise. By symmetry and convexity, E ‖x_i‖ ≥ E ‖ε‖ ≥ √(2d/π), using ‖ε‖ ≥ Σ_j |ε_j|/√d. The variance lower bound and Cauchy–Schwarz yield

    E [w_i ‖x_i‖²] ≥ (d−1) (E ‖x_i‖)² / (d−1 + E κ_i).

The actual sufficient statistic is h_i = h + b Σ_{j<i} ‖a_j‖² + Σ_{j<i} ε_j ā_j. The noise sum has orthogonal increments in mean square even under adaptive actions. Therefore

    E κ_i ≤ κ + Q_i + √(d Q_i) ≤ κ + (3 Q_i + d)/2.

By ‖a_j‖² ≤ 2‖x_j+b a_j‖² + 2‖x_j‖² and E ‖x_{j+1}‖² = d + E ‖x_j+b a_j‖²,

    Q_i ≤ 4C + 2T + 2d(i−1).

It follows that d−1 + E κ_i ≤ 3d(i+R) for R = (κ+6C+3T)/(3d). Summing and integrating the decreasing reciprocal gives

    C ≥ wT + α Σ_{i=1}^{n−1} 1/(i+R)
      ≥ wT + α log(1+(n−1)/(1+R)).

For finite κ, w > 0. Since κw ≤ d, w ≤ 1 and wT ≤ C,

    w(1+R) ≤ 4/3 + 3C/d ≤ (3/2)(1+C).

For n ≥ 2 the last logarithm is thus at least

    log(1+n w/(3(1+C))) ≥ (1/3) log(1+n w) − C.

Here we used concavity of log and log(1+C) ≤ C. Rearranging proves the stated lower bound for every adaptive controller, including randomized ones. It uses only the actual state noise and the total action energy that an inexpensive controller can afford.
