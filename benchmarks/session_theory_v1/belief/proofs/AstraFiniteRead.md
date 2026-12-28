# Four coefficients for value and the signed effect of a landing

**Result by hand.** In the body below a continuous stroke steers the current arrival, selects a projection of the next patch of terrain and changes the command that can profit from that projection. Four numbers give the exact optimal value at every horizon. The same numbers give G, the covariance of return with any linear direction the current row can teach. The signed innovation and the covariance carried by the next decision can have opposite preferences between two finite acts.

A single unknown law of transfer can also be learnt on this body. A signed surprise times a quantity exposed by the next real landing identifies the law, even though the surprise alone has the same distribution at every act. A controller using fixed memory and one coefficient update per turn has expected excess cost O(log(1+T)) over T turns against the optimal agent told the transfer law. Neither agent is told the terrain. The exact Gaussian-free closure below is conditional on the law. The statistical comparison does not assume that a posterior over unknown laws closes in four numbers.

## 1. A body with a continuing reason to learn

At birth fix one terrain of independent vectors W_i=(U_i,V_i), uniform on the unit disc. Fix the initial position independently of the terrain. Travel is forward by one patch per turn with observed lateral position x. At patch i the continuous command a∈[−1,1] gives the observed pair (x′,z) and pay

    p = p(a) = w₀+w₁a,             0≤w₀±w₁≤1,
    n = (p, √(1−p²)),              z = n·W_{i+1},
    x′ = αx + a + U_i + s z,       pay = −x′²−2a²,
    α = s = 1/4,                   |x₀|≤3.                                      (1)

All possible strokes here encounter the same W_{i+1}. The component z of the arrival both deflects the vehicle and discloses a projection of the ground it will cross next. The command determines its alignment with the next load U_{i+1}. The whole pair is observed. In particular U_i=x′−αx−a−s z is known after the stroke. There is no separate query or process noise. The same equations hold on every turn. The bound |x|≤3 is invariant.

For now take w as known. Write ν=1/4 for the variance of either coordinate of a disc. At the current patch let m,P be the conditional mean and variance of U_i. At birth they are 0,ν. Conditional on z the perpendicular coordinate of W_{i+1} is uniform on the chord with endpoints ±√(1−z²). Thus

    𝔼[W_{i+1} | z] = n z,              Cov(W_{i+1} | z) = τ(I−nnᵀ),
    τ = (1−z²)/3,                     m′ = p z,           P′ = τ(1−p²).           (2)

At every turn z has the same symmetric marginal law, independent of the old load conditional on the past and act. In particular 𝔼 z²=𝔼 τ=ν. The old conditional disc law is centrally symmetric about its mean. Only the first two moments are needed for the actor. Section 3 describes what the signed directions need.

## 2. Exact value and exact choice over the whole interval

Use positive cost C for the negative of optimal value. Set t=αx+m, let h be the number of moves left, and start all coefficients at zero for h=0. Then

    C_h = A_h t² + 2b_h t + B_h P + c_h.                                           (3)

To pass from h−1 to h write A,b,B,c for the preceding coefficients and put

    ℓ = αs,                I = B−A,                   D = 1+α² A,
    H = 2+D−ν I w₁²,       j = α b + ν w₁(Aℓ−I w₀),
    c₀ = c + νs² + ν[A(ℓ+w₀)² + B(1−w₀²)].

Here c₀ denotes the constant before the current minimization. For any forced first stroke a followed by optimal learning the expected total cost is

    Qᶜ_h(t,P,a) = D(t²+P) + 2α b t + c₀ + 2(Dt+j)a + H a².                        (4)

Indeed put u=t+a and e=U_i−m. The physical place is x′=u+e+s z and the next argument of the value is

    t′ = αu + αe + (ℓ+p)z.

Averaging x′²+2a²+C_{h−1} gives

    D(u²+P)+2α b u+2a²+c+νs² + ν[A(ℓ+p)²+B(1−p²)].

The last bracket contains the physical cross term 2Aℓp and the learning term −(B−A)p².

Completing the square gives the entire update and the actual cost gap

    k = D/H,                 a* = −(Dt+j)/H,
    A_h = D−D²/H,            b_h = α b−k j,
    B_h = D,                 c_h = c₀−j²/H,
    Qᶜ_h(t,P,a)−C_h = H(a−a*)².                                                     (5)

No clipping or branch search is hidden here. The domain 0≤A≤B≤16/15, |b|≤1 is invariant. Indeed 1≤D≤16/15, |w₁|≤1/2, H≥44/15, 1/3≤k≤4/11 and |j|≤47/120. Equation (5) preserves the domain and |t|≤7/4 implies |a*|≤271/352<1. These inequalities also prove the induction giving (3). In particular B_h−A_h=D²/H>0 for every h≥1. The value has curvature in the predicted load specifically because a future act can respond to it.

To isolate the learning term for any h≥2, keep the actual arrival x′ but issue just the next command with m′ set to zero. Thereafter use the full posterior. By (5) at that next decision the extra cost is exactly (B−A)m′². Its expectation ν(B−A)p² cancels precisely the learning term. The physical cross term survives.

**A reversal from using the next answer.** Take p(a)=(1+a)/2 and two turns left at t=0. The last act is −(αx′+m′)/3, with A₁=2/3, B₁=1 and b₁=0. The first optimum is +3/580. If the final command is mechanically set to −αx′/3, it still reacts to the actual place. By (5) the extra future cost is m′²/3, of expectation p²/12. Adding that term to the same first-act cost changes its minimizer to −1/584. This is a comparison to a specified feasible rule. No optimality among rules seeing only x′ is claimed.

## 3. Closing the signed innovation equation

For a body direction f let M=𝔼[f | history] and G(f,a) be its conditional covariance with total remaining **pay** when a is forced and the later rule is followed. Let V⁺=−C_{h−1} at the actual next belief, and G⁺ the corresponding covariance of future pay. For any number c known before the row, total covariance gives

    G(f,a) = 𝔼[(M⁺−M)(pay+V⁺−c) + G⁺(f)].                                       (6)

The following formulas evaluate both parts. Define

    u=t+a,            l=D u+α b,             v=Aαu+b.

For any direction d of the present disc,

    G(d·W_i,a) = −2 Cov(d·W_i,U_i) l.                                               (7)

All of (7) comes from the signed innovation. After revealing U_i the old disc has no further effect at the actual new state. In averaging the cost polynomial, conditional symmetry makes the covariance with e² zero and independence removes mixed terms with z. The coefficient on e is 2l. At the optimal act l=A_h t+b_h by (5).

For the entering disc write d₁ for the first coordinate of d and d_n=d·n. Its mean innovation is d_n z. Directly from the coefficient of z in the same polynomial, with 𝔼 z³=𝔼 zτ=0,

    𝔼[(M⁺−M)(pay+V⁺−c)] = −2ν d_n [s u+(ℓ+p)v].

At the next turn (7) is the old-disc formula for this very direction. By (2) its covariance with U_{i+1} is τ(d₁−p d_n). The optimal next coefficient l is A t′+b. Therefore

    𝔼 G⁺(d·W_{i+1}) = −2ν(d₁−p d_n)v,
    G(d·W_{i+1},a) = −2ν[s d_n l + d₁ v].                                        (8)

This includes the change in what later commands can use. In particular the p d_n v terms cancel exactly. One can take any linear combination of (7) and (8). Earlier independent disc residuals no longer affect the return, and still later discs have zero mean innovation on this row. The claim concerns the directions whose conditional means this row can move. It requires no derivative with respect to an action at a boundary.

**Dropping G⁺ can reverse a finite-act difference.** Keep p(a)=(1+a)/2, let h=2 and t=−1, and take f=U_{i+1}. This state is in the support. For example from x₀=−3, a₀=1/2, U₀=−3/4 and z₀=−12/13 one obtains it, with a neighborhood of positive probability. For 0<d<1, subtract the answers at −d from those at +d. Equations (7)–(8) give

    difference of full G                    = −d/6,
    difference of the innovation part alone  =  d(1−d²)/24.

Indeed l=25(a−1)/24, v=(a−1)/6 and (a−1)p=(a²−1)/2 is even in a. The exact value of the actual arrival was used in both calculations. The sign changes persist in a neighborhood for any fixed d in this interval.

For the covariance in (7), store the preceding n,z or just the first column of the conditional disc covariance in (2). This is fixed-size information. At birth use ν times the identity. Formula (7) uses a covariance directly and stays valid if U_i is already certain. The four value coefficients and this local posterior suffice. A signed mean alone would not determine the term B P. Here B is fixed by the preceding A through (5), a structural restriction on how the same body steers and teaches.

### Evaluation of an imperfect controller

A specified feasible affine rule a=f_h t+g_h at each remaining horizon also closes. Substitute it in (4) to obtain

    A_h = D+2D f_h+H f_h²,       b_h = αb+Dg_h+j f_h+H f_h g_h,
    B_h = D,                    c_h = c₀+2j g_h+H g_h².

These are policy evaluation equations, without the optimal coefficient bounds. Formula (7) still holds. For the chosen rule write l_h(t)=D[(1+f_h)t+g_h]+αb. In the G⁺ line of (8) replace v by l_{h−1}(αu), using l₀=0. This is exact because l_{h−1} is affine, τ is even and the two residuals are independent. Keep v unchanged in the innovation part. Thus even the evaluated rule's future covariance is available with two more scalar coefficients. A controller changing its own estimate of w has additional state. The next sections bound that learner's cost directly.

## 4. An error account needing one coefficient update per real turn

Let S=(A,B,b), let F_w be (5) on these three entries and use the maximum norm. The additive value constant never affects the choice. On the domain in §2 the coefficient map and the actor π satisfy

    ‖F_w(S)−F_ŵ(Ŝ)‖ ≤ Δ/2 + ε/4,
    |π(S,w,t)−π(Ŝ,ŵ,t̂)| ≤ Δ + 2ε,                                                 (9)

where Δ=‖S−Ŝ‖, ε=‖w−ŵ‖ and |t−t̂|≤2ε. The last condition holds when both use the same observed x, previous act and z, recomputing the previous projection from their respective laws.

Here are explicit bounds to verify (9). Differentiate on the convex domain, with Δ,ε bounding the corresponding differentials. From the definitions,

    |dD|≤Δ/16,              |dH|≤3Δ/16+4ε/15,
    |dj|≤65Δ/128+5ε/12,     |dk|≤Δ/20+ε/25.

Use dk=(dD−k dH)/H for the last inequality. The three differentials in F are (1−2k)dD+k²dH, dD and α db−k dj−j dk. For the act use |da|≤[D|dt|+|t||dD|+|dj|+|a||dH|]/H. The bounds of §2 and integration along the segment give (9).

Let ŵ_i be any available estimate in the parameter domain. Start S₀=0. At turn i, use the actor π(S_i,ŵ_i,t̂_i), where t̂_i=αx_i+ p̂_i(a_{i−1}) z_{i−1} and the initial added term is zero. Update

    S_{i+1}=F_{ŵ_i}(S_i).

This is one forward coefficient update per turn, independent of the time remaining. Let S* be the fixed point of F_w, which exists by contraction. With d_i=‖S_i−S*‖ and ε_i=‖ŵ_i−w‖,

    d_{i+1}² ≤ d_i²/2 + ε_i²/8,
    Σ_{i<T} d_i² ≤ 2(16/15)² + Σ_{i<T} ε_i²/4.

The continuation coefficients of the true finite-life optimum are F_w applied T−i−1 times to zero. Their distance to S* is at most (16/15)2^(−(T−i−1)). Thus the action error relative to that optimum on the actual history is at most

    d_i + (16/15)2^(−(T−i−1)) + 2ε_i.

Summing the exact Bellman gaps (5) on this path telescopes to expected excess cost. Using H≤4, the square of a sum of three terms at most three times their squared sum and Σ_{j≥0}4^(−j)=4/3 gives

    expected excess over the T-turn optimum knowing w
        ≤ 46 + 51 Σ_{i<T} 𝔼 ‖ŵ_i−w‖².                                               (10)

The comparison policy knows w and must still learn the terrain from its physical observations. The inequality includes the finite end of life even if the proxy never sees a clock.

## 5. What one life can teach from signed surprises

Allow a fixed unknown w satisfying the bounds in (1). Every act gives the same law of z and the same conditional law of its fresh deflection s z. Their local spread cannot identify w. One turn later, the real arrival exposes

    U_{i+1} = x_{i+2}−αx_{i+1}−a_{i+1}−s z_{i+1}.

Set φ_i=(1,a_i)ᵀ and Y_i=4 z_i U_{i+1}. With ℱ_i the mathematical history including the terrain through W_i, a_i is fixed and W_{i+1} is fresh. Rotational symmetry gives

    𝔼[Y_i | ℱ_i] = p(a_i) = φ_iᵀ w,
    𝔼[z_i(U_{i+1}−p̂_i(a_i)z_i) | ℱ_i] = ν[p(a_i)−p̂_i(a_i)].                   (11)

The learner does not see ℱ_i. It uses the displayed Y_i only once both actual arrivals have happened. This signed moment estimates the projection of the future load onto the present innovation. The closure in §§2–3 converts that transfer into both the value difference and G. No body parameter is supplied to the learner as a training label.

For n completed pairs store only

    M_n = Σ_{i<n} φ_i φ_iᵀ,             b_n = Σ_{i<n} φ_i Y_i.

At decision i use n=max(i−1,0). Take the minimum-norm linear estimate M_n† b_n projected in Euclidean distance onto 0≤w₀±w₁≤1. Equivalently clip its two endpoint values to [0,1] and transform back. Empty data give zero. The one outstanding row and the state in §4 complete a constant-memory, constant-work rule.

### The actual commands have enough spread

Conditional on ℱ_{i−1}, for i≥1 the current ŵ_i and S_i are fixed. The newest completed Y_{i−2} uses U_{i−1}, so the apparent dependence on the fresh z_{i−1} cancels when the old load is reconstructed. In t̂_i the coefficient on z_{i−1} is αs+p̂_i(a_{i−1})≥1/16. The actor in (5) has slope magnitude at least 1/3. Hence

    Var(a_i | ℱ_{i−1}) ≥ ν/48² = v₀ > 0.                                           (12)

This also holds for a zero transfer estimate. It comes from reacting to the physical place. It requires no independent variation added to the act.

For n≥2 put k=⌊n/2⌋. Each squared difference (a_{2j+1}−a_{2j})² lies in [0,4] and has conditional expectation at least v₀ given ℱ_{2j}. The bounded-difference exponential inequality gives probability at most exp(−k v₀²/32) that their sum is below k v₀/2. Indeed the centered conditional moment generating function is at most exp(2t²) at argument t, and optimizing the exponential bound gives the stated exponent. On the complementary event,

    λ_min(M_n) ≥ det(M_n)/tr(M_n)
               ≥ Σ_{i<n}(a_i−ā)²/2
               ≥ Σ_{j<k}(a_{2j+1}−a_{2j})²/4
               ≥ n v₀/24.

The martingale differences for successive terrain vectors satisfy

    𝔼 ‖Σ_{i<n} φ_i(Y_i−φ_iᵀw)‖₂² ≤ 32n,

since ‖φ_i‖₂²≤2 and |Y_i|≤4. On the good event multiply this sum by M_n⁻¹ and use nonexpansiveness of projection. On the bad event the parameter diameter is at most 2. Consequently

    𝔼 ‖ŵ−w‖₂² ≤ 32(24/v₀)²/n + 4 exp(−⌊n/2⌋v₀²/32).                             (13)

The constants are deliberately loose. Equations (10) and (13) give a logarithmic upper bound on expected excess from a single life. The claim is an expectation over the single body fixed at birth. The proof does not compare fitted values from different histories or evaluate a policy on drawn bodies. The signed moment does not use the full information in the sharply bounded support. [AstraSmoothDisc.md](AstraSmoothDisc.md) gives a matching lower bound for a separate law whose density tapers at the boundary.

## 6. Outside the exact family

For a quantitative perturbation keep the same physical law but let the true alignment p_*(a) be any function into [0,1] satisfying |p_*(a)−φ(a)ᵀw|≤η on the whole interval for some admissible w. The measured Y_i in (11) now has bias at most η relative to that affine law. The excitation proof is unchanged. The additional term in the unnormalized regression sum has Euclidean norm at most √2 nη. Splitting the squared norm into twice each squared part gives

    𝔼 ‖ŵ−w‖₂² ≤ (24/v₀)²(64/n+4η²) + 4 exp(−⌊n/2⌋v₀²/32).

For control, evaluate the nominal finite-horizon value on each actual history using the nominal previous projection. Its current mean error is at most η and its variance error is at most 2η/3 by (2). The law of z is unchanged. In the conditional expectation of cost plus nominal next value, the only change from (4) is replacing the current t and P in D[(t+a)²+P]+2α b(t+a) by their true versions. Thus the absolute Bellman error for every act is at most

    [ (16/15)(11/2+2/3) + 1/2 ] η < 8η.

Telescope once under the learner and once under the true optimal policy. The nominal action gaps are nonnegative on the latter and bounded as in (10) on the former. The true expected excess over the optimum told p_* is therefore bounded by the right side of (10) plus 16Tη, giving O(log(1+T)+Tη²+Tη).

The physical assumptions do work here. The load just estimated is exposed by the next actual motion. Forward travel supplies fresh terrain directions. The law of the new projection is invariant to its angle, and the physical arrival itself excites the command. Without these properties the signed moments may lose rank, the load may remain hidden or future uncertainty may need more coordinates. No uniform claim about a general learned body follows from this example.
