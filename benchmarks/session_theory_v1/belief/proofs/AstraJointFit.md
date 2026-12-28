# One fit for the value, act slope and bend

**Decision.** Evaluate the tied slope at the current mean act and its predicted landing, identically in the row and at readout. Keep the actual landing in the value difference. In the linear quadratic check, freeing the slope correction then gives exactly the free regression, even at finite sample. Its limiting slope correction includes the error in the predicted mean landing.

## 1. The row

For a fixed rule m, average pay ρ and differential value h, put b=a−m(s) for the issued act a, and y for its actual landing. Write Q(s,a)=r(s,a)+h(F(s,a)) in a deterministic body, so Q(s,m)=ρ+h(s). Let

    T_h(s) = r_a(s,m)+B̂_mᵀ ∇h(ŷ_m),       ŷ_m = F̂(s,m).
    r = ρ+h(s)−h(y) + bᵀ[T_h(s)+D(s)] − ½ bᵀK b + e.                      (1)

A positive K means downward curvature. For a quadratic Q with common bend, the true mean slope q_m gives (1) with D=q_m−T_h and e=0. For smooth Q the exact bend for this displacement is 2∫₀¹(1−t)(−Q_aa)(s,m+tb)dt. A Lipschitz Hessian with constant L leaves at most L‖b‖³/6 if using the true mean bend. A common K can also miss variation by place. For stochastic landings the equality of conditional means does not make the realized h(y) an exogenous regressor. The deterministic check with independent additive pay noise avoids that problem. This evaluates a frozen rule. An adapting rule needs its memory transition inside the state and continuation.

Suppose h is linear in its coefficients with the additive gauge removed, and T_h lies in the chosen linear slope class for every h. Write q=T_h+D. The transformation between (ρ,h,q,K) and (ρ,h,D,K) is invertible. Thus fitting (1) with a Gaussian size τ on D amounts to fitting the raw row with a penalty on the coefficients of q−T_h. Vanishing penalty gives exactly the free solution in identifiable reads. Check this on the rows by projecting bᵀT_h (the offset and each h column) off the columns of bᵀD. Only the residual can change the unpenalized value equations. Off the rows, matching reads need the same representation there too. If only the truth is representable, consistency still requires identification, stable approximation and honest residuals.

## 2. What the data identify

Whiten by a specified positive definite error covariance. Let H contain the intercept and corrected h columns in (1). Let Z contain the quadratic columns and b times the features for D. With Π_Z the column projector, a linear read l of (ρ,h) is identified exactly when

    l ∈ range S,       S=Hᵀ(I−Π_Z)H.                                      (2)

Project out Z and solve. Any remaining null change in H can be canceled by Z. With unit whitened independent errors and fixed design the least-squares variance is lᵀS†l. For the combined act slope test the full design and its own read vector. Adaptive path design needs a sequential error argument. At b=0 the nuisance columns vanish. Such rows spanning H suffice. Far rows can also suffice with shared features and varied acts. If D can independently interpolate every row with b≠0, only the zero rows can anchor H without a prior. Repeated acts at one site can prevent such interpolation, even without a zero departure.

Restricted likelihood learns the scale of D only through its columns after projecting out H and the bend. An exactly aliased part supplies no evidence on that scale. Use the actual column rank for that projection and its residual degrees of freedom. A penalty can give a unique number without identifying it from the rows.

In fixed dimension with normalized full Gram uniformly positive, normalized error score tending to zero and bounded coordinate maps, any penalty on D of size o(n) gives the true limit under correct specification. This follows by dividing the normal equations by n. A hard tie also works if D*=0. In the script's finite grid of variance ratios g=τ²/s_e² including positive entries, assume independent Gaussian pay noise s_e>0 and a fixed limiting nonzero D*. With well-conditioned normalized residualized design, the omitted D* raises the limiting residual variance strictly at g=0. At any fixed g>0 this disappears and the extra log determinant is O(log n). The profiled likelihood eventually favors a positive grid entry, for which the penalty is O(1). No such conclusion follows at rank loss or under unmodeled drift.

## 3. Why the endpoint matters

Use the notation y=As+Ba, m=−G s, F=A−BG stable, pay −sᵀQ₀s−c‖a‖², c>0. Then h=sᵀHs with H=−P and P=Q₀+cGᵀG+FᵀPF. The physical slope and bend are

    q_m = L s,      L=2cG+2BᵀHF,      K=2(cI+BᵀPB).

With ŷ_m=F̂s the correction in (1) is exactly [L−2cG−2B̂ᵀHF̂]s. The true mean landing is unnecessary. Full quadratic value features, all b⊗s features and the full symmetric b⊗b span give the claimed coordinate equivalence. In the raw design the pure state block maps H to H−FᵀHF, invertible by stability. The other two blocks absorb the mixed and quadratic terms. Joint open support of (s,b) therefore suffices for population rank.

If instead subtracting the issued slope at y, the exact remainder is positive for concave Q,

    Q(a)−Q(m)−q(a)ᵀb = ∫₀¹ t bᵀ(−Q_aa)(m+tb)b dt.

With B̂=B+Δ in that slope, a free fit in the same basis then reads D=[L−2cG−2B̂ᵀHF]s and the row bend K+4 sym(ΔᵀPB), where sym takes the symmetric part. Expand y=Fs+Bb to check both. Adding that D to a mean read at F̂ leaves the slope error 2B̂ᵀH(F̂−F). In tied_free_slope.py, regressing y−B̂a on s gives F̂−F=−Δ times the fitted coefficient of b on s. An older rule can leave a nonvanishing error. The difference is specifically the inconsistent readout. An issued fit could instead recover the matching center if it knew F or estimated the missing transport.

For (1), tying K to 2(cI+B̂ᵀPB̂) incurs a first-order error in Δ against the physical bend. In the issued version that expression differs from its row bend by just 2ΔᵀPΔ. In a nonlinear body the exact physical bend also contains −Σ_j h'_j F_{j,aa} besides −r_aa−Bᵀh''B. A small value error alone gives no bound on either derivative.

## 4. Size and scope

* With independent b∼N(0,σ²I), put D₀=ssᵀ−FssᵀFᵀ and T(Z)=BZBᵀ. The true issued-derivative value columns are X=D₀+T(bbᵀ). If the positive bend term is omitted, the population biases with an intercept and ordinary least squares are

      ΔH = σ⁴ [Cov D₀ + 2σ⁴ TT*]⁻¹ (BKBᵀ),
      Δρ = σ² tr K / 2 − ⟨E X, ΔH⟩.

  This uses Frobenius coordinates and Cov(bbᵀ)=2σ⁴I on symmetric matrices. Thus ΔH is fourth order only if the state block stays well conditioned. The formula is for independent centered departures, not older off-center actions. A state-dependent bend can give second-order value bias. Weighting the residual as zero-mean noise cannot in general remove an omitted mean.
* With fixed nondegenerate state spread and independent exogenous error of common sd s_e, linear and quadratic act contrasts with well-conditioned residualized columns after rescaling cost orders s_e/(σ√n) and s_e/(σ²√n). With s and b both of size σ all nonconstant columns in this check have size σ². The second rate then also applies to H, and omitted-bend bias can stay order one. Exact realizability with zero error still gives exact recovery at full rank.
* The comparison in ONE_LIFE_BOUNDED_LOSS.md for tied_free_slope.py reports median relative slope error with pay noise .1 and 30% RMS relative Frobenius error in B. At 1,000 rows and σ=.1 the issued and mean versions give .15 and .14. At 10,000 they give .06 and .04, and for σ=.3 they give .041 and .010. These are small linear checks, not a universal crossover by row count. Under the regular root-n regime, doubling 10,000 to 20,000 scales the stochastic part by about .71 and leaves endpoint mismatch unchanged. This is a prediction, not a measured 20,000-row result.
* For a proposed write d the actual one-step gain differs from its quadratic prediction by (q−q̂)ᵀd−dᵀ(K_forward−K_used)d/2. A fitted average is not a uniform upper bound. For directions uniform on the unit sphere with uncentered residual bᵀKb/2 and zero other noise, a zero-mean Gaussian variance fit c_row²‖b‖⁴ gives (2c_row)²=[(tr K)²+2 tr(K²)]/[p(p+2)] by the fourth moments of a unit direction in p dimensions. For rank one in six acts this gives one quarter of the stiff bend. The missing-gain guarantee must pay for the adverse difference on the actual move.
* Refit frequency does not imply small target motion. In this linear body E=cG−BᵀPF gives dP−FᵀdP F=dGᵀ E+EᵀdG. The improving rule U=(cI+BᵀPB)⁻¹BᵀPA obeys dU=(cI+BᵀPB)⁻¹ BᵀdP(A−BU). Thus its sensitivity vanishes at a stable stationary optimum. Away from it, fit revisions and changes of the rule can both move the target. The coverage and motion assumptions of AstraEveryTurn still need checking.

## What the independent check adds

The algebra holds. The joint fit is **not used in the build**: on bodies that aren't linear, its free correction D swallows errors of h, and with act noise .1 and a right body it was often worse than no correction at all (`bamdp/arms_check.py`). Restricted likelihood does not prevent it. An exact example: s' = .9s + a, pay −s² − .1a², old act −.3s, current act −.5s, no act noise. The h, D and bend columns are then all multiples of s², and h = 0 with a slope 5.5 times too steep fits every row.

The column condition for the no-body limit fails for a learnt nonlinear landing unless D's features contain ∇h(f̂)B̂. So "a wrong landing prediction only makes D larger" holds only inside the linear class.
