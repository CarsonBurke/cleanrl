# Two numbers and the edge of a uniform disc

**Result by hand.** On the uniform terrain of [AstraFiniteRead.md](AstraFiniteRead.md), project a two-number transfer estimate onto each newly completed observation slab, then onto the allowed parameter diamond. After n completed rows,

    𝔼 ‖ŵ−w‖₂² ≤ C (n+1)^(−4/3)                                           (1)
    𝔼 ‖ŵ−w‖₂² ≤ C (1−w₀)⁻¹ (n+1)⁻²                 if w₀<1.               (2)

The constant C is uniform over the allowed laws. Both estimates also hold for the squared radius about truth of the entire feasible polygon under the conditional command coverage below. At w₀=1 an exact equality in the first completed observation identifies the law. Either rate suffices for bounded expected excess cost over any life length.

The two projections need only the current coefficient pair for estimating the law, beyond the ordinary controller state and its outstanding observation. They may violate older slabs. The rates give no small numerical ratio between the error of these two numbers and that of keeping the entire polygon. [AstraDiscCompressAlt.md](AstraDiscCompressAlt.md) gives a stronger uniform bound of order (1−w₀)²/(n+1)² with two stored upper endpoints and their commands.

## 1. What one completed observation rules out

The terrain consists of independent W_i=(U_i,V_i), each uniform on the unit disc and fixed at birth. The law w=(w₀,w₁) is fixed and unknown. Write

    K = {w with 0≤w₀±w₁≤1},         φ_i=(1,a_i)ᵀ,        p_i=φ_iᵀw,
    z_i = p_i U_{i+1} + √(1−p_i²) V_{i+1},
    x_{i+1} = αx_i+a_i+U_i+s z_i,       α=s=1/4.

The observed pair is x_{i+1},z_i. The command is in [−1,1] and the physical cost is x_{i+1}²+2a_i². The next actual stroke exposes

    U_{i+1} = x_{i+2}−αx_{i+1}−a_{i+1}−s z_{i+1}.

Thus row i is complete at decision i+2. Write u=U_{i+1} and z=z_i. For a candidate alignment q between −1 and 1, the observed pair is possible exactly when

    (z−qu)² ≤ (1−q²)(1−u²).

This includes the limiting relations z=±u at q=±1. Solving the quadratic gives

    L_i = zu−√[(1−z²)(1−u²)],           R_i = zu+√[(1−z²)(1−u²)],
    S_i = {v with L_i ≤ φ_iᵀv ≤ R_i}.                                       (3)

Always w∈S_i. One may also intersect the scalar interval with [0,1] before projecting.

**Singular evidence.** For p_i<1, z_i−U_{i+1} is a nonzero linear functional of a fresh disc. Its chance of vanishing is zero conditional on the earlier terrain. For p_i=1 the difference vanishes surely. With |a_i|<1, p_i is a strict convex combination of the two endpoint alignments. Hence an exact match z_i=U_{i+1} identifies w=(1,0) almost surely, simultaneously over all the countably many turns. The learner may set the estimate and feasible set to this singleton on a match. This uses exact observation and arithmetic. For the raw slab alone a match gives [2z²−1,1], which is weaker than the evidence in the event. Bound (1) holds even with just the raw slab.

## 2. Timing and the source of coverage

Use the actor and the one coefficient update from §4 of [AstraFiniteRead.md](AstraFiniteRead.md). Denote by b_i the transfer estimate used to choose a_i. It is in K and uses only completed rows through i−2. At decision i the number of completed rows is max(i−1,0). The act for i≥1 has the form

    a_i = −k_i [α(x_i−s z_{i−1}) + (αs+φ_{i−1}ᵀ b_i) z_{i−1}] − l_i,
    1/3 ≤ k_i ≤ 4/11,                   |a_i| ≤ a_max = 271/352 < 1.            (4)

The coefficient state starts at zero and follows the same recursion for either estimator. The offset l_i is j_i/H_i in the companion note.

Let ℱ_i contain the mathematical terrain through W_i, the initial position and any independent coins fixed in advance. This larger record is for the proof only. The act a_i is ℱ_i-measurable and the disc W_{i+1} is fresh. The estimate b_i, k_i, l_i and x_i−s z_{i−1} in (4) are already fixed at ℱ_{i−1}. Indeed the newest completed row uses U_{i−1}, whose reconstruction cancels the contribution of z_{i−1}. The projection z_{i−1} then has variance 1/4. Its coefficient in the command has magnitude at least 1/48, including for a zero estimate. Thus for i≥1

    Var(a_i | ℱ_{i−1}) ≥ v₀ = 1/(4·48²),
    𝔼[φ_i φ_iᵀ | ℱ_{i−1}] ≥ κ I,                 κ=v₀/2.                       (5)

The matrix inequality follows by determinant over trace. The determinant is that conditional variance and the trace is at most two. For the polygon proof any command law with the stated timing, interior bound and conditional matrix lower bound works. Selecting the estimate using the latest unmatched z can spoil this proof. A large empirical Gram matrix by itself is a different condition.

## 3. The two probabilities at an edge

Condition on ℱ_i and write p=p_i. Define the two slacks as R_i−p and p−L_i. For either slack Z and 0<r≤1 we will use

    Pr(Z≤r | ℱ_i) ≥ c r^γ.                                                    (6)

First, γ=3/2 works with an absolute c. Second, if w₀<1, γ=1 works with c proportional to √(1−w₀).

**A cap uniform in p.** For p<1 the two coordinates

    X = (u+z)/√[2(1+p)],             Y = (u−z)/√[2(1−p)]

are an orthogonal transformation of a uniform disc. Any possible q must have (u+z)²≤2(1+q) and (u−z)²≤2(1−q). Consequently

    p−L_i ≤ (1+p)(1−X²),             R_i−p ≤ (1−p)(1−Y²).

At p=1 the first bound holds with X=u and the second slack is zero. For a uniform-disc coordinate X,

    Pr(X²≥1−r/2) = (2/π) ∫₀^(r/2) √v / √(1−v) dv ≥ (4/(3π))(r/2)^(3/2).

This proves the first claim even at singular alignment.

**An angular sector away from p=1.** Put δ=(1−a_max)(1−w₀)>0. Since |w₁|≤1−w₀, every executed row has p≤1−δ. Write X=ρ cos θ, Y=ρ sin θ. The squared radius is uniform on [0,1] independently of the angle. For −1<q<1 feasibility is precisely

    ρ² [(1+p)cos²θ/(1+q) + (1−p)sin²θ/(1−q)] ≤ 1.

Take q=p+r to test the upper endpoint or q=p−r for the lower. If q is outside (−1,1), the corresponding slack is already at most r. Otherwise one coefficient in brackets exceeds one by at least r/2, and the other falls below one by at most r/δ. Restrict to angles where the squared direction cosine on the latter axis is at most δ/8. Their fraction is (2/π)arcsin√(δ/8)≥√δ/(π√2). On this set the bracket is at least

    1 + (r/2)(1−δ/8) − r/8 ≥ 1+r/4.

The conditional probability of violating the candidate inequality is at least r/(4+r)≥r/5. Since the true p lies in the interval, violation puts the corresponding endpoint strictly within r of p. This proves (6) with γ=1 and c=√δ/(5π√2).

## 4. Project onto the slab, then onto the diamond

Start b₀=b₁ at any fixed point of K. On completion of row i use two ordinary Euclidean projections,

    y_i = Proj_{S_i} b_{i+1},                 b_{i+2} = Proj_K y_i.

For the first step clip φ_iᵀ b_{i+1} to [L_i,R_i] and move along φ_i by the scalar correction divided by ‖φ_i‖₂². For the second, clip the two endpoint alignments to [0,1] and transform back. The endpoint transform is orthogonal up to a common scale. These operations take constant work and never use an unobserved terrain coordinate. If using the singular evidence rule, replace S_i by the singleton on a match.

Put e_i=b_i−w. For either projection a move of length d decreases squared distance to the truth by at least d², since the projected set is closed, convex and contains w. This argument does not require the final diamond projection to preserve the newest slab.

The estimate that chose the row was b_i. The one being updated is b_{i+1}, which can already be correlated with a_i. To keep the correct conditioning, use the three moves from b_i to y_{i−1}, then to b_{i+1}, then to y_i. Their lengths sum to at least dist(b_i,S_i). By the sum of the projection inequalities and Cauchy–Schwarz, for i≥1,

    ‖e_i‖₂²−‖e_{i+2}‖₂² ≥ dist(b_i,S_i)²/3.                                     (7)

Given ℱ_i, put d=φ_iᵀ e_i, so |d|≤1. If d≠0 use the slack on its side with r=|d|/2. On the event in (6) the distance in (7) is at least |d|/(2√2). The same lower bound applies when the observation is replaced by stronger singular evidence. Taking conditional expectations gives

    𝔼[‖e_i‖₂²−‖e_{i+2}‖₂² | ℱ_i] ≥ c |φ_iᵀe_i|^(2+γ)/(24·2^γ).

At ℱ_{i−1} the error e_i is fixed. Conditional Jensen and (5) bound the conditional mean of the last power below by κ^(1+γ/2) ‖e_i‖₂^(2+γ). Apply Jensen again to m_i=𝔼 ‖e_i‖₂². It obeys

    m_{i+2} ≤ m_i − C₀ m_i^(1+γ/2),                 C₀=c κ^(1+γ/2)/(24·2^γ).

On each parity starting at i=1 or i=2, either the error reaches zero or m_{i+2}^(−γ/2)≥m_i^(−γ/2)+γ C₀/2 by convexity. Therefore the expected squared error after n completed rows is O((1+c n)^(−2/γ)), absorbing the fixed κ in the constant. The two choices in (6) give (1) and (2). The parity split is only in the proof. Every completed row is processed.

## 5. All estimates in the full polygon at once

Put K_n=K intersected with all S_i for 0≤i<n, and let R_n^* be the largest Euclidean distance from w to K_n. The next proof controls the whole radius, allowing any selected point of this polygon. If that selection also commands the body, require the predictability and coverage in §2.

For any fixed unit vector v put b=√(κ/2). Since |φ_iᵀv|²≤2, (5) implies

    Pr(|φ_iᵀv|≥b | ℱ_{i−1}) ≥ κ/4.

Cover the unit circle by a fixed finite net of radius b/(2√2), of size N independent of n and the error level. For one net direction v and 0<r≤1, ask for the displayed event and a slack at most br/4 on the side indicated by the sign of φ_iᵀv. That sign is fixed at ℱ_i before the new disc. By (6) the joint conditional probability at ℱ_{i−1} is at least

    c₁ r^γ,                             c₁=(κ/4)c(b/4)^γ.

Such a row excludes every point w+ℓu with ℓ≥r and unit u in this net neighborhood. Indeed φ_iᵀu has the same sign and magnitude at least b/2. The row event is known at ℱ_{i+1}. Using i=1,3,5,… below n allows successive conditioning on all earlier events, without any assumption of independent commands. A union bound gives

    Pr(R_n^* ≥ r) ≤ min(1, N exp(−⌊n/2⌋ c₁ r^γ)).

The diamond has diameter one. Integrating this tail against 2r on [0,1] gives the same squared rates (1) and (2) for the radius. The net is only a finite cover in the proof. There is no grid of acts or parameters in either estimator.

## 6. Cost and scope

Apply equation (10) of [AstraFiniteRead.md](AstraFiniteRead.md) to the controller in §2. Against the optimal controller told w,

    expected excess through T turns ≤ 46 + 51 Σ_{i<T} 𝔼 ‖b_i−w‖∞².

The Euclidean bounds above and the summability of (n+1)^(−4/3) thus give a uniform finite upper bound independent of T. The controller continues to learn while steering. The estimate need not be a posterior mean or even remain feasible for every older observation in the two-number implementation.

**A matching order for total cost.** For every T≥2 the minimax expected excess is also at least 1/25600. To see this, consider the two admissible laws w=(1/2,±1/2) at the same fixed initial position. Use the horizon coefficients of equations (3)–(5) of [AstraFiniteRead.md](AstraFiniteRead.md), writing b_h^val for its linear value coefficient to distinguish it from our estimate. The two laws give the same D_h,H_h,k_h,A_h,B_h and opposite j_h,b_h^val. At the positive slope, for h≥2,

    j_h = α b_{h−1}^val + N_h,
    N_h = [A_{h−1}/16 − (B_{h−1}−A_{h−1})/2]/8
        = D_{h−1}(1−9k_{h−1})/128.

The bounds 1≤D≤16/15 and 1/3≤k≤4/11 give −1/50≤N_h≤−1/64. Starting from b₁^val=0, the recursion b_h^val=α(1−k_h)b_{h−1}^val−k_h N_h gives 0≤b_h^val≤1/100. Thus j_h≤1/400−1/64<−1/80. Before any observation the two optimal commands have a common center and opposite offsets of size |j_T|/H_T. Any first command, even randomized, has average initial Bellman gap over these laws at least j_T²/H_T≥1/25600 since H_T≤4. Later gaps are nonnegative. This lower bound and the uniform upper bound give order one for the worst-case total learning cost.

The uniform rate in (1) is an upper guarantee. It is not a lower bound on what the edge can teach. In particular the two upper rows of [AstraDiscCompressAlt.md](AstraDiscCompressAlt.md) avoid the slower lower-edge probability near perfect transfer. The moving hard boundary and exact observations matter. The smoothly tapered law in [AstraSmoothDisc.md](AstraSmoothDisc.md) has a logarithmic minimax cost instead.
