# The price of variation when the level of pay moves

The observed pay can contain both the unknown level and the exact square of the error. For the independent Gaussian level walk below, the price in the small-step limit uses

    v = s² + r²/4,

where s² is the variance of the observation noise and r² is the variance of one step of the level. The factor 1/4 comes from the sharp upper bound of four on the squared gain of first differencing over all sequence lengths. Adjacent commands of opposite sign approach that gain.

## Law, scope and quantity charged

Use the agent's fixed command coordinates, in units where the known positive definite bend K is the identity. This is the change of variables by K^(1/2), applied to the target and its covariance too. There are d fixed coordinates. Commands are unrestricted. Before turn 1 the best command z₁ has a known Gaussian law with mean m₀ and positive definite covariance P₀. The only new observation after each command is its actual scalar pay Y_i.

    z_{i+1} = z_i + η_i,                 η_i independent N(0,W)
    L_i = L_{i−1} + ξ_i,                 ξ_i independent N(0,r²)
    Y_i = L_i − |a_i−z_i|²/2 + ε_i,     ε_i independent N(0,s²).

All three innovation streams, the initial target and the agent's private randomness are independent. Take L₀ fixed and known, r>0 fixed, s≥0 fixed. In particular there is already an unobserved level step ξ₁ **before the first reward**. All noise variances and W are known. The realized levels are hidden. This is an explicit assumption about level drift. An unspecified changing baseline alone gives no such variance v.

The command a_i may be any measurable function of earlier observations, commands and private coins. If m is a center held by the agent and a=m+x, the actual reading is

    L − |z−m|²/2 + x·(z−m) − |x|²/2 + ε.

The agent knows x and m. Both L and the first square remain in the observation. In particular, a zero departure can give information. The center need not be the posterior mean. No Gaussian posterior or linear update of that posterior is assumed.

Write C_T = E Σ_{i=1}^T |a_i−z_i|². This is **twice** the expected total shortfall against knowing each z_i before acting. All comparisons use one life and its own causal record. The upper bounds below exhibit comparison trajectories for the proof. They are not installed controllers.

* For W=0, the infimum of C_T is 2d √(vT) + o(√T) as T grows. The upper comparison uses the horizon and commands whose size grows with it.
* For W=w W₀ with fixed positive definite W₀, first take the long-run average at each fixed w>0, then let w decrease to zero. If w_j are the eigenvalues of W and p_j=(2v w_j)^(1/3), the sharp leading value of C_T/T is (3/2) Σ_j p_j + o(Σ_j p_j). The lower bound applies to the liminf of the best finite-horizon averages. The upper bound applies to the limsup of the comparison's averages.

These claims concern expected pay. They do not assert a horizon-free optimum for every T or any particular price for taking fresh draws from memory.

## Relation to the known-level bounds

Both this note and HOW_MUCH_TO_VARY.md count twice the shortfall. With the level known, the general lower bounds there scale as √2 d s √T for a settled target and Σ_j (s² w_j)^(1/3) per turn for a moving one. They count the full response of pay to the target, including the part from the square of the current estimation error. The reported known-level result below the linear moving floor is compatible with these bounds. The earlier figures are lower bounds, not matching leading constants.

Here the hidden level is a process with fixed r>0. Even in a long record, smooth changes of the squared estimation error are hard to separate from it. Equation (7) below makes their contribution lower order for a slowly moving target. Variation across adjacent commands can still be read and carries variance v in place of s². Taking r to zero after the small-drift limit does not prove the claim at r=0. The estimate in (7) contains 1/r².

For a settled target only, the sharper leading price 2d s √T also holds with s>0 and an independent, unknown **constant** Gaussian level of fixed variance τ²>0. Directly use R=s²I+τ²11ᵀ in (3) with v_δ=s². The differences in (4) below cancel that level exactly. This argument needs no moving level for the settled case. If the constant is known, τ²=0 removes the lower-bound term proportional to TB in (3). This proof then makes no assertion of the sharper constant.

## A score calculation for causal actions

At fixed data length t let C be the lower triangular matrix of ones, Δ=C⁻¹ the first-difference matrix with first row selecting the first entry, and R=s²I+r²CCᵀ. Integrating out the level gives residuals

    e_i = Y_i − L₀ + |a_i−z_i|²/2.

At the actual target path e has law N(0,R) before conditioning on the actions. Fix the private coins. For a given candidate path the change of variables from observed Y to e is a sequence of translations, each depending only on earlier observations and that path. The density of the observed record is therefore the Gaussian density at e. This follows by successive conditional densities even for discontinuous command rules. Holding the observations fixed when differentiating the likelihood holds the commands fixed. Conditioning on the complete adaptive command sequence as if it were chosen in advance could give a different answer.

Let the unknown parameter be the fixed z in the settled case or the finite path (z₁,…,z_t) in the moving case. Let u be a fixed direction in that parameter, writing u_i=u for a common translation of a fixed target. The directional score S_u is the derivative of the log joint density of the parameter and the observed data. Its expected square is

    E S_u² = J_prior(u) + E fᵀ R⁻¹ f,        f_i = u_i·(a_i−z_i).          (1)

Indeed the negative second derivative of the log likelihood is fᵀ R⁻¹ f plus Σ_i |u_i|² (R⁻¹e)_i. The latter term has mean zero. Integration by parts gives the expected negative log-density Hessian as the expected squared joint score. The same integration gives

    E[(g−l) S_u] = ∂_u l

for any data-based scalar estimate g of a linear parameter read l. In particular a read with ∂_u l=1 has squared error at least 1/E S_u² by Cauchy–Schwarz.

For these identities it suffices that the actions have finite second moments. At fixed observations the prior times the likelihood has Gaussian tail decay in the parameter, with derivatives bounded by a polynomial times that tail. The negative log-density Hessian has finite absolute expectation by (1)'s displayed terms. One may first integrate the squared score at fixed data, then average to obtain its finite second moment. Cauchy–Schwarz then justifies averaging the first-derivative identity for finite-error estimates. Infinite expected loss already satisfies the lower bounds.

Alternatively factor R=LLᵀ with L lower triangular. Given the target path and private coins, the coordinates of L⁻¹e are independent standard normals. The i-th coordinate of L⁻¹f is determined by that path, the coins and earlier observations. Hence the likelihood score (L⁻¹f)ᵀ(L⁻¹e) is a sum of orthogonal martingale differences, has mean zero given the path and coins, and has second moment E‖L⁻¹f‖². This proves (1) directly and justifies using estimates that depend on the whole observed prefix. The later split of f into two parts is a bound on the resulting quadratic form. Neither part has to be predictable.

Two covariance inequalities used below follow from |Δu|²≤4|u|² and the definition of R.

    R⁻¹ ≼ I/v,                R⁻¹ ≼ ΔᵀΔ/r².                              (2)

## Settled target

Let ā be the mean of the actual commands. Define H=E Σ|a_i−ā|² and B=E|ā−z|². Exactly C_T=H+TB. Apply the score identity to the vector estimate ā in the coordinate directions. Summing the d identities and using Cauchy–Schwarz gives d²≤BJ, where J is the sum of the d score second moments.

Fix 0<δ<1, and put v_δ=s²+(1−δ)r²/4, τ²=δr². The first column of C equals the ones vector 1, so CCᵀ≽11ᵀ. Also CCᵀ≽I/4. Combining them gives

    R ≽ v_δ I + τ²11ᵀ,
    J ≤ tr(P₀⁻¹) + H/v_δ + TB/(v_δ+Tτ²).

The last line follows from (1) by splitting each column of a_i−z into its mean and centered components. Rearranging and minimizing the sum of a reciprocal and a linear term in B yields

    C_T ≥ v_δ d²/B + [T−v_δ T/(v_δ+Tτ²)]B − v_δ tr(P₀⁻¹)
        ≥ 2d √v_δ · T / √(T+v_δ/τ²) − v_δ tr(P₀⁻¹).                    (3)

Let δ decrease to zero with δT tending to infinity. This proves the lower constant. Any sequence attaining the leading constant must have both H and TB asymptotic to d √(vT). Indeed after scaling (3) by d √(vT) the two positive terms become the reciprocal of TB/[d √(vT)] and that ratio itself, up to factors tending to one. Their sum can tend to two only at ratio one. This fixes the expected squared scatter around the realized command mean without prescribing its timing.

The first level innovation matters here. A first observation with known level and unbounded command would need separate treatment.

### A matching comparison for the proof

Take an even n tending to infinity with dn=o(√T). In one block of n turns for each axis j, use the fixed center m₀ and commands m₀+A σ_i e_j, where e_j is the coordinate unit vector and σ_i alternates between +1 and −1. Choose nA²=√(vT). Within that block the single scalar estimate

    U_j = Σ_{i=2}^n σ_i (Y_i−Y_{i−1}) / [2A(n−1)]                       (4)

uses local block numbering. Its mean conditional on z is z_j−m₀,j. The whole unknown square cancels because the center and z stay fixed. The level differences are independent increments. The observation noise has two endpoint coefficients of magnitude one and n−2 interior coefficients of magnitude two before division. Hence

    Var(U_j | z) = [r²(n−1)+s²(4n−6)]/[4A²(n−1)²]
                 = v/(nA²) · (1+O(1/n)).

Use m₀+U on all remaining turns. The alternating signs cancel the cross term in the cost of each block. Thus

    C_T = dn tr(P₀) + d nA² + (T−dn)d v/(nA²) · (1+O(1/n)).

This matches (3) to leading order. The calculation requires neither the value of an individual level nor the error square itself.

## Moving target. Lower bound

Rotate the command coordinates to diagonalize W. Consider one coordinate j. For this section abbreviate its step variance by h=w_j and write p=(2v h)^(1/3), λ=h/p. Choose a block length N growing as w decreases with Nλ→0 for every coordinate, for example N of order w^(−1/3). Use the first M full blocks. For each fixed w the discarded final incomplete block is negligible in the lower bound on a long-run average, since cost is nonnegative and MN/T tends to one.

Use scalar notation a_i,z_i for this coordinate only. Let ā_b be the command mean on block b. Write A for the average within-block command scatter per turn and B for the average error in estimating the target at the end of the block.

    A = (MN)⁻¹ Σ_b Σ_{i in b} E(a_i−ā_b)²,
    B = M⁻¹ Σ_b E(ā_b−z_{bN})².

If c is the actual average squared error of this coordinate on the MN turns, the triangle inequality gives

    |√c − √(A+B)| ≤ √(Nh).                                                (5)

Indeed replacing each z_i by its own block endpoint changes the vector of errors by root mean square at most √(Nh). With that replacement, centering the commands splits the squared error exactly. We may restrict the argument to c≤2p, since a larger c already exceeds the claimed bound. Thus A+B=O(p). All estimates below are uniform in M and the rule under this restriction.

At each endpoint t=bN use (1) on the data up to and including that endpoint. Take the path direction u_i=exp(−λ(t−i)) in coordinate j only. It has coefficient one at the endpoint. Write J_b for the resulting expected squared score. The block command mean is a function of the data, so the score inequality and the arithmetic-harmonic mean inequality give

    B ≥ M⁻¹ Σ_b 1/J_b ≥ 1 / (M⁻¹ Σ_b J_b).

The prior contribution to J_b is bounded by

    (P₀⁻¹)_{jj} + (1−exp(−λ))² / [h(1−exp(−2λ))]
    ≤ (P₀⁻¹)_{jj} + 1/(2p).

This uses the initial density and the independent Gaussian increments. For the observation term split f_i in (1) on block k≤b into

    F_i = u_i(a_i−ā_k),       G_i = u_i(ā_k−z_i).

For F use the first bound in (2). Squared weights on block k are at most exp(−2λN(b−k)). Sum the resulting geometric series over endpoints b≥k to obtain

    M⁻¹ Σ_b E Fᵀ R⁻¹ F ≤ N A / [v(1−exp(−2λN))]
                         = A/(2λv) + o(1/p).                             (6)

Here the vectors and the covariance in each summand run only to that endpoint. For G use the second bound in (2). Inside a block the difference is

    G_i−G_{i−1} = u_i [(1−exp(−λ))(ā_k−z_i) + exp(−λ)(z_{i−1}−z_i)].

Writing B_k=E(ā_k−z_{kN})² gives E(ā_k−z_i)²≤2B_k+2Nh. At the first index of a block, bound the squared difference by twice the sum of the two squared terms, using the same estimate for the new block and B_{k−1} for the preceding endpoint. At index 1 take the preceding term as zero. Thus, with a constant independent of M, w and the policy,

    M⁻¹ Σ_b E Gᵀ R⁻¹ G
      ≤ const · [(1+Nλ²)(B+Nh)+Nh] / [r²(1−exp(−2λN))]
      = o(1/p).                                                           (7)

The geometric series here is the same as in (6). The last estimate uses B=O(p), Nh=o(p), λ=p²/(2v), fixed r>0 and N→∞. This is the step that prevents the slowly varying part of the exact squared error from being counted as freely available slope information at leading order.

Cauchy–Schwarz bounds the average cross term by twice the geometric mean of (6) and (7). As 2λv=p², we obtain

    M⁻¹ Σ_b J_b ≤ 1/(2p) + A/p² + o(1/p),
    A+B ≥ A + p²/[p/2+A+o(p)] ≥ 3p/2 − o(p).

The last inequality is the bound x+p²/x≥2p for x>0. Equation (5) transfers it to c. Summing the coordinate bounds gives the claimed lower bound even though all coordinates share one scalar reward on every turn.

There is also a necessary amount of variation for any policy reaching the leading price. At the indicated block scale,

    A + p²/(p/2+A) − 3p/2 = (A−p/2)²/(A+p/2).

Thus each coordinate must satisfy A=p/2+o(p) and B=p+o(p) for a sequence attaining the bound. This follows coordinate by coordinate since d is fixed and all p_j have the same order. The measured variation here is the scatter of actual commands within short blocks. It can be deterministic. B measures the squared error of block averages. The argument needs no Gaussian posterior.

## Moving target. Matching comparison on the real observations

Use cycles of N=dn turns with n even and of order w^(−1/3). Hold a single center m fixed through each cycle, starting at m₀. Give each axis j one consecutive block of n turns with commands m+A_j σ_i e_j alternating as before. Set

    A_j² = d p_j/2,         γ_j = N w_j/p_j.

Number the cycle from 1 to N. In the next sum i runs over the last n−1 indices of the block for j, so the preceding index is always in that same block. Compute

    D_j = Σ_i σ_i (Y_i−Y_{i−1}+tr(W)/2) / [2A_j(n−1)],
    m'_j = m_j + γ_j D_j.

This comparison uses the known drift variance of the target and the actual observed pay. It makes no observation of the hidden level or the target. The added constant in the difference removes the expected change of the squared target error over one step at a fixed center.

To verify it, write E for the vector from m to the true target at the first turn of this cycle and u_i for the target displacement from that first turn. Thus u₁=0 and u_{N+1} includes the step into the next cycle. Put ζ_i=u_i−u_{i−1} for i≥2. Expectations below use the symbol 𝔼 to distinguish them from the vector E. Expanding the exact observed squares gives

    D_j = E_j + V_j + U_j + R_j,
    V_j = Σ_i σ_i (ξ_i + ε_i−ε_{i−1}) / [2A_j(n−1)],
    U_j = Σ_i (u_{i,j}+u_{i−1,j}) / [2(n−1)],
    R_j = −Σ_i σ_i [2(E+u_{i−1})·ζ_i + |ζ_i|² − tr W] / [4A_j(n−1)].

Use cycle indices also for the level and observation innovations here. Given the starting error and past, all three added terms are centered. The exact square of the memory error is retained in R_j. Correlations of U_j and R_j with the target displacement are allowed.

Write P_j=𝔼 E_j² and P=Σ_j P_j at the cycle start. The variance calculation of (4) and independence of V_j from the target increments yield

    𝔼 V_j² = [2v/(N p_j)] (1+O(1/n)),
    𝔼 (u_{N+1,j}−γ_j V_j)² = N w_j (2+O(1/n)),

since p_j³=2v w_j. The remaining terms satisfy

    𝔼 U_j² ≤ N w_j,       𝔼 R_j² ≤ const · w(P+Nw)/(N p_j).

The first bound is convexity of the square. For the second, the bracketed terms in R_j are orthogonal martingale differences. Conditional on the cycle-start past, E and u₁,…,u_{i−1}, the second moment of a bracket equals

    4(E+u_{i−1})ᵀ W(E+u_{i−1}) + 2 tr(W²).

This follows by vanishing of odd Gaussian moments and the fourth moment of a centered scalar Gaussian. Sum the second moments and use A_j² n=N p_j/2. Consequently

    γ_j² 𝔼 (U_j+R_j)² / (N w_j)
        ≤ const · [γ_j² + w(P+Nw)].

The new error is (1−γ_j)E_j + u_{N+1,j}−γ_j(V_j+U_j+R_j). Its cross term with the starting error vanishes by conditional centering. Cauchy–Schwarz on the remaining cross terms now gives

    P'_j ≤ (1−γ_j)² P_j + N w_j [2 + δ_w(1+P)],                           (8)

where δ_w tends to zero independently of the cycle number. For example one may take a fixed sufficiently large constant times 1/n + max_j γ_j + √w for all small w, using Nw≤1 and √P≤1+P.

To close the bound, all γ_j tend to zero and N tr(W)/min_j γ_j=O(w^(1/3)). Summing (8) gives P'≤(1−min_j γ_j/2)P + 3N tr(W) for small enough w. Thus P remains bounded throughout the life by a constant independent of small w, since the initial covariance is fixed. Apply (8) again in each coordinate to get

    limsup over cycles P_j ≤ (2+o(1)) N w_j / (2γ_j−γ_j²)
                            = p_j (1+o(1)).

The average squared error paid in one cycle is exactly

    P + (N−1) tr(W)/2 + Σ_j p_j/2.

Indeed the command signs balance at each axis, the target increments have zero mean, and their mean accumulated variance gives the middle term. This term is o(Σ_j p_j). For each sufficiently small fixed w a final incomplete cycle has bounded expected cost independently of the number of completed cycles. Taking the long-run average and then decreasing w proves the upper bound.

## Limits of the conclusion

The prices above are for a fixed-dimensional command with no clipping, no other observations and independent Gaussian motion with fixed known parameters. The small-W result uses a fixed positive level innovation variance and a fixed positive definite shape W₀. Its proof is not uniform when the level stops moving, the dimension grows or some relative target variances vanish. The settled comparison uses large early departures, and the moving comparison permits initial transients before the long-run average. Neither statement certifies the same constants on a bounded action set, on every finite life, or for a target whose motion is affected by these commands.

## Additions from the independent check

The statements and proofs hold as written. Numbers: `bamdp/level_check.py`, `level_check2.py`, `level_check3.py`.

**Fresh draws don't read at v.** Only variation that alternates from turn to turn does. In a long record, independent fresh draws carry information 1/[v(1+ρ)] per unit of squared variation, with ρ = r/√(r²+4s²). With a Gaussian memory of target and level, small steps and spread equal to the memory's, the leading cost is about 1.06(1+ρ)^⅓ times the moving price and √2·√(1+ρ) times the settled one. Draws whose sign alternates over long runs remove the factor 1+ρ. These are linear-memory calculations, not bounds for every rule.

**When the level hides the slow square.** At finite w this is expected only when r/s is well above about w/p (a scaling estimate). In simulation the rule that wins at a known level (.82 of the moving price in this run) already costs 1.31 at r/s = .03.

**What the memory must hold.** The target and the current level together, with their covariance, or pairs of turns whose level cancels. A level treated as constant fails: it cost 5.3 at ρ = .1 and overflowed at ρ ≥ .5.

**How to quote the half.** Any sequence of rules attaining the leading price has, on average over the life, within-block command scatter p_j/2 and block-mean squared error p_j. That doesn't say the variation is random, or that each turn has that size.
