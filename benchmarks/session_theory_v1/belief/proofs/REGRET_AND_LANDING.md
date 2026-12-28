# The centred critic and the effect of using a mean landing

This is the derivation for REGRET_TO_GO.md. It evaluates the commands supplied by a learner. All predictions at a current decision are formed before seeing that decision's outcome. Reusing an observation across clocks does not create additional evidence about a body.

## 1. Clock, belief and units

Use H for a history, z for the state presented to the critic and h for remaining turns. Both H and z include physical age and distinguish reset transitions. A decision state for the true benchmark must suffice for the conditional law of the next observation, reward and write. A critic may see a smaller state z. In that case starred values below are evaluated on H and fitted values on z. The same physical commands must be feasible for the comparison at a given place.

Let V*_h and Q*_h be Bayes-optimal values for the reference law. For a known harmonic scalar λ satisfying E_a λ(B⁺)=λ(B) for every command, put

    K*_h = h λ(B) − V*_h,        k*_h(a) = h λ(B) − Q*_h(a).
    k*_h(a) = E_a[λ(B) − r + K*_{h−1}(H⁺)].                                  (1)

Here B is the true information of the reference law, or λ must remain harmonic for the actually used write under this law. The choice λ=0 always works. The posterior mean of the told optimal long-run pay rate, when it exists, is harmonic by iterated expectation. It need never be evaluated for (1) with λ=0. Replacing it by zero changes an entire level at fixed B,h and no command ranking.

For a general function λ, the unbiased target is

    hλ(B) − r − (h−1)λ(B⁺) + K*_{h−1}(H⁺).

Using (1) instead adds (h−1)[λ(B⁺)−λ(B)] on that row. For a specified continuation the resulting expected discrepancy, relative to the intended level hλ(B)−V, is the expectation of

    Σ_{j=0}^{h−2}(h−1−j)[λ(B_{j+1})−λ(B_j)].

This follows by summing increments of λ. A fitted function with action-dependent drift can change command rankings. Conversely, the compensated target is invariant even on finite samples if the birth functions are shifted by hλ and all headings are refitted in order. The shifted child term cancels the compensation, and the parent shift cancels the birth shift. Equation (1) can remove an actual innovation if the harmonic scalar is known. That is an extra assumption.

With pay range R per turn, raw h-turn pay has standard deviation at most hR/2 by the elementary range bound. This neither determines a variance nor bounds an arbitrary learned forecast. The innovation of (1) with harmonic λ differs from the negative reward-value innovation by (h−1)[λ(B⁺)−λ(B)].

## 2. A fit that preserves constants

The use of a shorter clock is legitimate only when the conditional next-row law, reset rule and write given the current state and command do not depend on the changed remaining budget. This holds for a stationary body with physical age included and a true posterior write, even if the original decision to issue the command depended on the longer budget. It can fail for a procedural memory that itself changes the write with the deadline. No row in the fit uses a synthetic landing.

For any nonempty tape of length t let C=I−11′/t. At a fixed output h write Φ for the matrix with rows φ_h(z_i,a_i)′ and X=CΦ. Stack the actual targets less the birth claim as

    y_i = λ(B_i)−r_i+K_{h−1}(z_i⁺)−k⁰_h(z_i,a_i).

The child is held at the already determined current fit with one fewer turn left. Set A=X′X. Least squared error in y−1c−Φw, breaking ties by minimum norm of w alone, gives

    w=A† X′y,       c=ȳ−φ̄′w,       k_h(z,a)=k⁰_h(z,a)+ȳ+(φ_h(z,a)−φ̄)′w.       (2)

To prove this, first eliminate c by its normal equation, then use the minimum-norm solution of Xw=Cy in least squares. The empty tape gives zero correction by convention. Equation (2) shifts by exactly d under y↦y+d1, because X′1=0. For λ=0 and a fixed birth function, adding d to every observed pay shifts every nonempty-tape output k_h by −hd and leaves the fitted command unchanged, by induction from h=0. A flat pay tape alone need not give flat predictions with nonconstant birth functions or action corrections.

The dual weights for a prediction are

    α_i(z,a)=1/t+x_i′A†(φ_h(z,a)−φ̄),          Σ α_i=1.

They may have either sign. For φ_h(z,a)=v_h(z)+J_h(z)a, the difference of the weights for two commands a,b is x_i′A†J_h(z)(a−b). No intercept occurs in the contrast. This explains why the matrix in the original loss bound must now contain centred parent rows, including in any row restriction.

The direct head uses κ=.2 and k_h=f_h−κu_h′a+κ|a|²/2. Its command a is the box projection of u_h. For any b in the box,

    k_h(z,b)−k_h(z,a) = κ|b−a|²/2 + κ(a−u_h)′(b−a) ≥ κ|b−a|²/2.                (3)

The approximation is that the remaining gross worth before present effort is affine in this command. No statement in (3) assumes that the physical body or an optimal critic has this form.

## 3. Why existence and stability differ

Equations (2) are triangular in h. There is exactly one sequence of coefficient pairs selected by the stated minimum-norm convention, even with a clipped nonlinear child value. No parent residual sends a gradient into a child fit. The same observations occur in many outputs, so there is no independent product likelihood over clocks.

Take two child coefficient vectors with difference v. Along their line segment the derivative of the fitted child cost at a state is the feature at the child's own command. This follows by substitution in the clipped quadratic, including at box transitions. A common intercept disappears on centring. Write X₊(s) for the centred matrix of those child features at actual child states along the segment, and P_X=X A†X′. Then the difference of centred parent corrections on the tape is exactly

    P_X ∫₀¹ X₊(s) v ds.

Consequently X₊′P_X X₊≼A_{h−1} on the relevant coefficient differences at every intervening s suffices for nonexpansion from the child Gram seminorm to the parent one, by the triangle inequality. Replacing P_X by I is sufficient too. On the common range of two minimum-norm fits on the same tape it is enough to check this restriction there. A norm bound on a pseudoinverse that simply ignores a possible input null direction would need a separate null-space check. These are sufficient conditions. They control neither a free level, accumulated forcing, nor prediction at a new input. A constant-preserving fit can still amplify a nonconstant trend.

## 4. Loss on the learner's own history

At current clock h let a be the direct command and b a Bayes command at the same history, used only for comparison. Put d=a−b and let Δ take the value at a less the value at b. Use the same h in all the past rows below, even though more turns were actually left when those rows occurred. Define

    E_i = k*_h(H_i,a_i)−k⁰_h(z_i,a_i),       E = k*_h−k⁰_h,
    ξ_i = λ(B_i)−r_i+K*_{h−1}(H_i⁺)−k*_h(H_i,a_i),
    l_i = x_i′ A† J_h(z) d.

By (1) the ξ_i at this fixed h have conditional mean zero. They need not be independent across i, and their different-h versions on the same row are generally dependent. The fitted labels are not martingale innovations. In fact

    y_i=E_i+ξ_i−(K*_{h−1}(H_i⁺)−K_{h−1}(z_i⁺)).

Substitute in (2). The true one-turn Bayes loss equals

    k*_h(H,a)−k*_h(H,b) = B_t−Σ l_i ξ_i−[k_h(z,b)−k_h(z,a)],
    B_t=ΔE−Σ l_i E_i+Σ l_i[K*_{h−1}(H_i⁺)−K_{h−1}(z_i⁺)].                     (4)

In particular the successor error concerns the current fit, with no separate term for stale labels. Summing the left side in expectation gives the full Bayes loss by telescoping V* on the actual walk. No visited row identifies the whole ΔE by itself.

On each row for which the entire reward and written child are known in advance, ξ_i=0. Exact repeat in an observed deterministic body has this property except for additional random observations, for example a reset. The converse need not hold. Let U include the remaining rows, and assume bounds |ξ_i|≤s_i for i in U. Restrict the already centred X to U. Equations (3)–(4) and Cauchy–Schwarz give the pointwise bound

    gap ≤ [B_t]₊ + ‖X_U A† J_h(z)‖op² Σ_{i∈U} s_i² /(2κ).

The maximisation of a scalar quadratic in |d| here is just completing the square in the proof. The bound is pathwise and requires no independence between l and ξ. In particular a deterministic simulator does not eliminate the price of epistemic news. A deterministic error of a misspecified model is a different issue again, reflected in B_t or in failure of the stated assumptions.

## 5. Replacing an action score by one predicted landing

This section concerns a separate read of a supplied command at a lived parent. The child critic is a direct function at the supplied child input. There is no second call to a predicted transition. Denote by Y the whole observation needed to compute reward, next place and actual memory update T_a(Y). Let P_a be its correct conditional law under the reference belief, m_a its mean, and m̂_a the forecast mean. Write

    W_a(y)=r_a(y)−Khat_{h−1}(T_a(y)),              Ŝ_a=W_a(m̂_a),
    L_a=W_a(m̂_a)−E_a W_a(Y),                    U_a=E_a[K*_{h−1}(H_a⁺)−Khat_{h−1}(T_a(Y))].

Use a common harmonic level λ, for instance zero. The correct ranking score is S_a=E_a[r_a−K*_{h−1}(H_a⁺)]. Then Ŝ_a−S_a=L_a+U_a. The Bayes shortfall of the issued command a against b is therefore

    S_b−S_a = [Ŝ_b−Ŝ_a] + [L_a−L_b] + [U_a−U_b].                              (5)

The last two brackets are the replacement for B in this scoring convention. The first bracket is an execution term. The earlier nonnegative quadratic bracket cannot be used for this different score. Perfect mean knowledge does not make (5) an improvement theorem.

The error L splits into W_a(m̂_a)−W_a(m_a) and W_a(m_a)−E_a W_a(Y) if both evaluations are defined. For a slope bound L and Hessian bound M on the relevant convex hull, including the write,

    |L_a| ≤ L |m̂_a−m_a| + M tr Cov_a(Y)/2.

This is Taylor's formula with the mean-zero linear term removed. Lipschitz continuity alone gives L sqrt(tr Cov_a(Y)) for the second term. A single jump of height at most J across a surface adds at most J times the probability of a crossing from the mean to the actual landing, plus J for any crossing between the two means. This last statement assumes the indicated straight segments cross at most once and the smooth portions have the stated Lipschitz bound. With several crossings use the expected sum of jump magnitudes instead. A conditional law can put all its mass at physically possible landings while its mean is impossible. In that case the posterior update at the mean may not even be defined.

For a sharp example let θ=0 with probability ε and ±1 with the remaining probability split equally. A costly command shows Y=θ, while skipping gives no information. The next command binds a sign b for L payments bθ before another choice is possible. At the actual landing the optimal future value is L|Y|. At the supported mean zero it is zero. The mean read loses (1−ε)L from the claim even with a correct body mean and correct critic. Conversely, after a linear Gaussian observation, a final prediction of θ under squared loss has optimal value minus the posterior variance, independent of the realised innovation. Here reading the mean and applying the full covariance write prices the gain exactly. It is curvature of the continuation in the realised information that matters.

### An audit without an oracle

Use λ=0 and freeze the pre-row value function Vhat=−Khat for both child evaluations. On the recorded command put

    G_i=r_i+G_{>i},           d_i=Ŝ_i−r_i−Vhat_i(T_i(Y_i)).

Then G_i−Ŝ_i+d_i=G_{>i}−Vhat_i(T_i(Y_i)) on every recorded row. For nonnegative weights w_i measurable by the child, before future rewards, optimal continuation dominates the actual continuation in conditional expectation. Thus

    E Σ w_i [V*(H_i⁺)−Vhat_i(T_i(Y_i))]
      ≥ E Σ w_i [G_i−Ŝ_i+d_i]
      ≥ E Σ w_i [G_i−Ŝ_i−|d_i|].                                               (6)

The difference in the first inequality is the correspondingly weighted expected shortfall of the later learner. To interpret the average d_i as the substitution error conditional on the issued command, fix weights *before* the outcome. Conditioning on which lives eventually succeeded changes the comparison. A shorter observed return needs the end value or a bound on it. One tape need not estimate the expectations accurately.

For a change from c to a with immediate expected deficit C=E_c r−E_a r, an exact future cost read must satisfy E_c K*⁺−E_a K*⁺>C for a to be strictly better. This asks for a single signed contrast of the child laws. Additive constants cancel. A state-only target λ−r+K*⁺, however, has conditional mean k*_h(H,a), which exceeds K*_h(H) by the loss of a. A state-only fit to nonoptimal commands without correcting this gap cannot use (1) as its justification.

## 6. The part of the birth claim that reaches an unobserved comparison

Consider the state-only version of the centred fit in (2). Write k⁰_j for its cost at birth, and α_{j,i}(z) for the dual weights at clock j. Let y_i now denote a full state target **before** subtracting the birth claim. On a nonempty tape

    Khat_j(z) = k⁰_j(z) + Σ_i α_{j,i}(z) [y_i−k⁰_j(z_i)].

Take the difference Df=f(z_c⁺)−f(z_a⁺) at two supplied mean-written children and put C equal to their forecast immediate-pay difference r_c−r_a. Movement from c to a has higher score exactly when

    D k⁰_j − Σ_i (Dα_{j,i}) k⁰_j(z_i) > C − Σ_i (Dα_{j,i}) y_i.                 (7)

An exact mean over child laws, if available, would use the corresponding difference of conditional expectations throughout (7). At birth the two sums are zero. At one fitted clock (7) holds with the lower-clock targets fixed. Only the part of the birth difference left after interpolating the birth function itself from its values on the tape is directly available at that clock. The rest may still come back through the targets.

This can be expanded over the whole remaining life without adding any predicted transitions. Let Π_j f=Σ_i α_{j,i}(·) f(z_i) and P_j f=Σ_i α_{j,i}(·) f(z_i⁺), with z_i⁺ the actual children. Let b_j=Σ_i α_{j,i}(·) (λ_i−r_i−g_{j,i}), where g_{j,i} is the stated correction for the cost of issuing that command instead of an optimal one. The following identity does not supply the correction.

    Khat_j = (I−Π_j)k⁰_j + b_j + P_j Khat_{j−1}.

Multiplying by D and expanding down to Khat₀=0 gives

    D Khat_j = Σ_{u=1}^j D P_j … P_{u+1} [(I−Π_u)k⁰_u+b_u].                   (8)

An empty product is the identity. The weights sum to one at every nonempty fit. Thus the propagated signed functional has zero total mass at each step. Every constant term in b_u vanishes from (8). The first term of (8) is exactly the contribution of the birth functions at the given designs and corrections. It must exceed C less the second term. A sign-changing interpolation weight can also amplify a nonconstant error. If changing the birth function changes a correction, a command, or the later design, (8) is an identity for each fitted tape, not a causal intervention holding those changes fixed.
