# Which updates does lifetime return determine? A general identity and bounds for fixed targets

**Scope.** Equation (1) applies to bodies whose motion and later opportunities depend on the acts and the hidden law. It accounts for the loss and supplies no general write. Section 2 describes a decision at a given belief. The constructive results in §§3–6 concern fixed targets the commands do not move. Even the adaptive reading result in §5 compares two readers on one common experiment.

**Main result.** Suppose the commands change neither the tasks nor the rows, every rule receives the same evidence, the joint law is Gaussian with positive definite row covariance, and command losses are quadratic with known weights. The smallest exact linear memory then has dimension equal to the largest rank, at any cut in the life, of the map from past rows to future optimal commands holding future raw rows fixed. For smaller memory, (6) counts both what is lost at each write and what a later row recovers in time. The closed upper bound (4) drops those recoveries. A separate ratio bound for a factored covariance is independent of dimension **given fixed comparison constants l,u** and fixed observation designs. Nothing bounds u/l as the network or tape grows. Under adaptive designs the ratio can be unbounded even with two outputs and fixed l,u.

The Gaussian results require the joint law of readings and of what commands will matter. They give no procedure for discovering that law at places never reached. The general control identity below states where this premise enters.

## 1. Information available to the writer

Let Z contain the public place, remaining time and **all** persistent state of the agent. Let b be the actual conditional law of the hidden body and any hidden state given Z. This law may differ from the agent's claim. After issuing a and seeing row Y, write c for the conditional law of the successor hidden state given Z,a,Y. The resulting code Z′ is a function of these inputs and possibly independent randomness. Include the new public place in it. Then b′, the law given Z′, is the conditional average of c given Z′. Assume the agent uses no further history, the physical state is sufficient given the hidden state, and all relevant expectations and optimal decisions exist.

Use V,Q for the true finite-life Bellman values with full memory available from the specified belief onward. With a common start,

    Bayes loss = Σ E[V(s,b) − Q(s,b,a)] + Σ E[V(s′,c) − V(s′,b′)].        (1)

This is the return form of AstraErasePrice §1. Substitute Q=E[pay+V(s′,c)|Z,a] and telescope. An initial erasure contributes its own term. The second sum is nonnegative since V at a common place is a supremum of linear functions of the law. If π(b) is an optimal contingent continuation and R_π its vector of future returns conditional on hidden state, the expected erasure price is exactly E c·[R_{π(c)}−R_{π(b′)}]. A merger is free exactly when the finer laws admit a common optimal continuation almost surely. A code may be injective in history and still read it badly. Its loss then sits in the first sum.

Hold all actual later reads and writes fixed. A candidate message z now selects a continuation R_z. The optimal write at this opportunity chooses a maximizer of c·R_z. With a given finite alphabet this can be a categorical decision. If every message can encode an arbitrary exact real number, counting coordinates alone does not bound information. The rank results below explicitly restrict the encoder. Joint optimization of a sequence of compressed writes also has to account for what will be recoverable later.

## 2. The price of a lagging actor

At a fixed s,b consider the issued act a, a constrained local maximum a_j in the box, d=a−a_j, n_j=∇Q(a_j), and V=max Q. If Q is twice continuously differentiable on the segment, then

    V−Q(a) = V−Q(a_j) − n_j·d
             + ∫₀¹(1−t) dᵀ[−Q_aa(a_j+t d)]d dt.                          (2)

The first charge is the cost of selecting a separated peak. It vanishes for tied global maxima. The second equals the sum of the outward normal components times inward slack at active limits. A strict face can cost linearly in issued error. If the upper bend along the segment is K I, the final term is at most K‖d‖²/2. The proof is Taylor's formula. This bound needs no curvature across different peaks. Without segment smoothness the exact change is the integral of the first derivative if the restriction is absolutely continuous. If a peak is chosen by maximizing a uniformly approximate curve, its value gap costs at most the oscillation of the error on the compared acts plus the maximization error.

Two useful distinctions apply even at faces.

* For Q(a)=constant−½‖a−w‖²_H with H positive definite and a the H-projection onto the box of a stored raw target ŵ, the gap is at most ½‖ŵ−w‖²_H. Subtract the two quadratic scores at the issued and best acts using the projection variational inequality at the issued act, then complete the square. A raw target mistake can have no effect at all behind a face.
* For a strongly concave Q with lower bend κ on the segment to the relevant maximum, if a satisfies the first-order inequality for a fitted curve, its gap to that maximum is at most ‖∇Q(a)−∇Qfit(a)‖²/(2κ). Indeed bound the gain by gradient times displacement minus κ times half the square and use the fitted first-order inequality. A wrong peak still incurs the first term of (2).

Sum at the actual states in (1). At an interior smooth optimum with nonsingular negative Hessian H, H⁻¹ times a slope change is only the first variation of the solution. It gives neither the size of a finite switch nor a promise that an uncertain optimum moves less.

## 3. A genuinely limited linear memory

Assume the raw vector rows Y₁,…,Y_N and desired commands d₁,…,d_N are jointly Gaussian with a known law. Subtract known means. The act at t precedes Y_t and incurs loss ½‖a_t−d_t‖²_{H_t}, H_t positive definite and known. The entire evidence channel, including all information in observed pay, must be equivalent to the same exogenous rows for every rule. For example, d_t can itself be shown after the act. The commands do not steer the rows or the future tasks. This condition is substantive.

Absorb the square roots of H_t into **each** command and desired target. All vectors in this section are in these pay units. The optimal full read is

    a* = L Y,      a*_t = E[d_t | Y_{<t}].

L is strictly block lower triangular. Twice the excess loss of any causal reader is Σ E‖a_t−a*_t‖² by conditional orthogonality. After t, put

    p_t = L_{>t,≤t} Y_{≤t},         p_t = R_t p_{t−1} + B_t Y_t,           (3)

where R_t drops the command due at t and B_t is the remaining block column. Take p₀=0 and p_N empty. These p_t are the contribution already committed to future decisions with later raw answers held fixed. They can differ sharply from predictions of the future decisions averaged over later answers.

Restrict storage to r real linear registers with deterministic time-dependent coefficients. There is no other route by which earlier rows, actions or rewards persist. The matrices of the law and the clock are supplied and do not carry realized observations. Write tail_r for the sum of eigenvalues after the largest r.

**Theorem.** Twice the infimum of whole-life excess obeys

    max_t tail_r Cov(p_t | Y_{>t})  ≤  2 loss_best(r)  ≤  Σ_t tail_r Cov(p_t).  (4)

If Cov(Y) is positive definite, the smallest r for zero excess is exactly max_t rank L_{>t,≤t}. For singular rows any valid causal representation L can be used. The upper bound can depend on L. The lower bound is invariant since the difference between two representations of p_t equals a known linear function of Y_{>t}. It can lose force when a later row reveals an earlier one exactly.

The upper bound can count one discarded direction at every later cut. If two independent standard numbers are read at turn one, both are needed only at the final decision, all intervening rows are independent and r=1, twice the actual excess is 1. The upper bound is N−1. In (6) the charge occurs only once.

Singular rows can prevent attainment. Take independent standard normal X,Z, rows (X,Z) then X, and due commands X at turn two and Z at turn three. Pay is settled after the final decision. One register storing X+εZ permits a squared error ε²/(1+ε²) for X, then recovers Z exactly by subtracting the next reading of X. Zero first error would need a register proportional to X alone and would lose Z.

**Causal upper construction.** At the start of t, let Z be the r registers and p̂=E[p_{t−1}|Z]. Issue its due block. Write Ŷ=E[Y_t|Z], S=Var(Y_t|Z). Then

    p̄_t = E[p_t | Z,Y_t]
         = R_t p̂ + B_t Ŷ
           + [B_t + R_t Cov(p_{t−1},Y_t|Z) S†] (Y_t−Ŷ).                   (5)

This is the posterior update on the available information. A dagger inverts on the support. For the next code retain the leading r principal coordinates of p̄_t using its unconditional covariance. The resulting prediction p̂_t=E[p_t|new code] is the orthogonal reconstruction of these components, by Gaussianity. The covariances depend only on the fixed design. The retained state has r coordinates even if forming the matrices is expensive.

Let E_t=E‖p_t−p̂_t‖² and define the recovery

    C_t = E‖R_t (E[p_{t−1}|Z,Y_t]−p̂)‖².

The row is too late to improve the command already issued, hence R_t here. Orthogonality before and after observing the row, then after compressing, yields

    E‖a_t−a*_t‖² + E_t = E_{t−1} − C_t + tail_r Cov(p̄_t).

This follows by dropping the due block from the old squared error and noting that B_t Y_t is known after the row. Therefore

    2 loss_this_write = Σ_t [tail_r Cov(p̄_t) − C_t].                     (6)

The summands can have either sign. Total covariance gives Cov(p̄_t) ≤ Cov(p_t), proving the upper bound. For the lower bound, grant a decoder all future rows after a cut. It can subtract their known linear contribution from future target commands a*. Conditional on these rows an r-dimensional linear record of the prefix reduces Cov(p_t | Y_{>t}) by a matrix of rank at most r. The remaining trace is at least its tail. Taking the maximum gives (4). Full-rank row covariance makes every conditional prefix covariance positive definite by a Schur complement. This proves the rank claim in both directions.

**A limit on the upper construction.** Take independent standard Gaussians X,Z and independent Gaussian η of variance 1/7. Rows one to three are X,Z,Z+η. The third and fourth wanted commands are X and 2Z. Settle the sum of their quadratic costs in a single payment after the final decision. There is no other feedback, and no action register outside the one number. After two rows the construction keeps Z and twice its excess is 1. Keeping X, then using 2E[Z|Z+η]=7(Z+η)/4, gives twice excess 1/2, attaining the lower bound since Cov(p₂|Y₃)=diag(1,1/2). As the variance of η tends to zero this ratio diverges. The final receipt occurs beyond the decision horizon and is excluded from Y.

**Sharper cut with causal side information.** At a cut, let F be all pre-compression coordinates and BF the proposed linear code. At future decision j allow all intervening raw rows Z_j=Y_{t+1:j−1}. Write

    E[d_j|F,Z_j] = L_j F + M_j Z_j,          S_j=Var(F|Z_j).

Twice the price of this erasure with later observations available is

    Σ_{j>t} min_{U_j} ‖(L_j−U_j B) S_j^½‖²_F.                              (7)

Indeed regress out Z_j on both sides, then project. If F is the whole prefix this is a lower bound for any subsequent processing of BF. If F is the actual incoming code and row, the prices (7) sum to twice the full-memory gap for readers optimal given each retained code. For each j telescope the conditional risks at the successive cuts, appending the same intervening rows. This is also (1) in the exogenous problem. In the example, disclosing X after decision three could recover Z from a mixed record of X and Z. The feedback convention therefore matters.

If all S_j are the same S, the best current rank-r linear write projects whitened F onto the top right singular directions of the stacked L_j S^½. The cost is half the squared singular-value tail. This follows by projecting each row of that matrix onto the kept subspace and maximizing its captured trace. The same result holds after absorbing known proportionality factors into the rows. When the S_j differ, one principal component calculation is generally insufficient.

## 4. A coarse covariance, once

Consider a single fixed prediction from a whole prefix of rows Y. T is the desired command in pay units. Let the true centered pair (T,Y) be jointly Gaussian. Let the reader use a second Gaussian law with the same means. Assume a joint covariance comparison

    l Cov(T,Y) ≤ Cov_alt(T,Y) ≤ u Cov(T,Y),          0<l≤u<∞,              (8)

where Cov(T,Y) here denotes the covariance of the **stacked** vector. One sufficient condition is the same sandwich on the prior over weights when all readings and targets are affine with common coefficients and independent additive noise whose law agrees, with l≤1≤u. The joint comparison can hold even when irrelevant weight directions violate it.

Let the true and alternative regression gains be G and G̃ and let S=Var(Y), P₊=Var(T|Y). With a fixed design,

    excess = ½ ‖(G̃−G) S^½‖²_F ≤ γ B,       B=½ tr P₊,
    γ = (u−l)²/(4ul).                                                       (9)

This charges the cost of a wrong read against the Bayes prediction cost. The same bound adds over a life of fixed designs. It applies to one coherent law per prefix, including the mean from that law. A program that repeatedly replaces its current covariance while retaining earlier mean errors does not automatically meet (8)–(9).

**Proof.** Orthogonality gives the equality. Whiten the true residual T−GY and Y separately on their supports. Their joint covariance is the identity. On these coordinates the alternative covariance W lies between lI and uI. Write its residual-by-reading block as D and its reading block as A. The change to the estimate of the whitened target is D A⁻¹ times the whitened reading. The reading block of the positive semidefinite matrix (W−lI)(uI−W) gives

    DᵀD ≤ (A−lI)(uI−A),        ‖D A⁻¹‖²_op ≤ max_{l≤a≤u} (a−l)(u−a)/a² = γ.

The maximum occurs at 2ul/(u+l). Undoing the whitening yields (G̃−G)S(G̃−G)ᵀ ≤ γ P₊. Common null spaces follow from the comparison, so zero-variance components add no error.

**Tight example with a single layer.** For independent standard Gaussian two-vectors X,Z let J be the 90-degree rotation and

    W = [X,U],        U = r JX + √(1−r²) Z,       0<r<1.

The normalized row and column second moments of W are both I. The Gaussian with their Kronecker product as its covariance has independent standard entries. For every input x, both laws give W x distributed as N(0,‖x‖² I), since J is skew. After reading X, predict U. The correct mean is r JX and the alternative mean is zero. The excess divided by Bayes cost equals r²/(1−r²), exactly (9) with l=1/(1+r), u=1/(1−r). The error concerns the link between inputs. Matching the full law at each input alone leaves this ratio unbounded.

## 5. What adaptive observations can cost

Here T remains a fixed linear target, in pay units, and the observations are predictable linear readings of one Gaussian vector, including any independent row noise as additional coordinates. The same physical observation rule and the same selection mechanism are conditioned on in both laws. Assume the joint sandwich for each fixed realized design. The next choices of input may depend on previous answers. This compares two readers on the same observations. It does not price changing the observation policy.

For a realized design the conditional Gaussian formulas are still correct by sequential conditioning. Let B be the conditional Bayes risk, B₀ its prior upper bound, and χ the sum of the squared standardized innovations. The block inequality in §4 gives the pointwise bound

    ½ ‖(G̃−G) Y‖² ≤ γ B χ.                                                  (10)

Subtract the known means of the realized design before using Y. The squared joint whitened length equals the innovation energy by triangular elimination, with the innovations standardized under the true law. With at most m scalar innovations, χ is dominated by a chi-square with m degrees of freedom, by padding the sequence with independent standard normals. Write b=E B>0 and h=log(B₀/E B), where B₀ bounds B for every design that can occur. Then

    E excess / b ≤ γ [m + 2√(mh) + 2h].                                   (11)

Indeed W=B/b has E W=1 and E W log W≤h. Jensen's inequality under this density gives t E[W(χ−m)] ≤ h+log E exp(t(χ−m)). The last log is at most mt²/(1−2t) for 0<t<1/2 from the Gaussian integral. Minimizing the bound after division by t gives (11), including h=0 by continuity. When b=0 the pathwise bound gives zero excess. Absolute expected excess is always at most γ m B₀ by (10).

**Scalar example.** Let X,Z be independent standard normals and U=rX+√(1−r²)Z. The reader assumes independent X,U with correct marginal laws. Read X, then read U only on |X|≤R. For predicting U both readers are exact there. On the complement the correct conditional mean is rX and the other is zero. The ratio of expected excess to expected Bayes cost is γ E[X² | |X|>R] with γ=r²/(1−r²). It grows without bound even though absolute excess vanishes.

**Why a constant multiplier can fail.** Take the layer above in even dimension d with an orthogonal skew J. Choose a fixed unit vector e and target eᵀU. Observe X, put v=JX/‖X‖ and let w be the normalized projection of e perpendicular to v. Observe wᵀU. The null events where normalization fails may be assigned any observation. The two posterior means differ by r eᵀJX, since wᵀJX=0. The remaining true target variance is (1−r²)(eᵀv)². The conditional ratio in (10) is γ‖X‖², and the ratio of expected excess to expected Bayes cost is dγ by independence of length and direction.

For a sharper counterexample let the physical display give eᵀU directly when ‖X‖≤R and the projected reading otherwise. Both errors vanish off the tail. In dimension two, b=(1−r²) exp(−R²/2)/4 and the ratio is γ(R²+2), with only three scalar readings. If only inputs can adapt and a whole output must be revealed, take the first column X, then the second column U on ‖X‖≤R and the first again otherwise. For the same scalar target, the ratio becomes γ(R²+2)/2 by rotational symmetry. These families witness limits on a guarantee. They suggest no threshold in an agent.

## 6. A gain changed at each write

Return to linear measurements with exact posterior means m_t and predictable innovation covariance S_t. Suppose the approximate reader uses the same measurement map A_t with a possibly different gain. For error E_t=m̃_t−m_t, true innovation e_t, F_t=I−G̃_t A_t and ΔG_t=G̃_t−G_t,

    E_{t+1}=F_t E_t+ΔG_t e_t.

Assume the regret from the issued decision is ½ E_tᵀ M_t E_t, with M_t positive semidefinite. This is exact for a free quadratic decision with linear target. An upper bound suffices, for example after projection onto the box in the matching metric. For deterministic coefficients put Λ_{N+1}=0 and

    Λ_t = M_t + F_tᵀ Λ_{t+1} F_t.

Then

    2 E loss = E‖E₁‖²_{Λ₁} + Σ E tr(Λ_{t+1} ΔG_t S_t ΔG_tᵀ).             (12)

Expand the square conditional on history and telescope. If the quadratic only bounds the decision loss above, (12) becomes an upper bound. This formula propagates a wrong write through the subsequent **actual** corrections. For adaptive coefficients the same proof gives an upper bound with Λ_t ≥ M_t+F_tᵀΛ_{t+1}F_t if the compared Λ_{t+1} is already known before e_t. If later uses depend on this answer the cross term need not vanish. Even the expected innovation square weighted by that later matrix need not factor. In the deterministic case (9) can bound each new charge using the current true covariance and the **local** gain approximation with the incoming mean held common. The old mean error is already propagated by F_t.

## 7. Why the gain and the readout do not give a price alone

On a fixed quadratic use with target T and cost matrix H, let an additional row have centered innovation e of covariance S, and suppose the command changes from the old conditional mean by L e. Completing the square gives expected improvement

    tr H [2 L Cov(e,T) − L S Lᵀ] / 2.                                      (13)

Here Cov(e,T) is the cross block. For a Gaussian optimum this is half the weighted mean square of the command shift. Equality to this square holds exactly when the shift is orthogonal in expected H inner product to the remaining prediction error. The optimal response suffices. Later shared observations can erase or reveal the price, as in (7) and AstraLessonOfAct. Changing the places or the rule can also change the uses.

Even knowing the entire optimal act as a function of the belief cannot recover the pay scale away from the tape. For an unknown vector θ let a final decision earn

    φ(a) + ∇φ(a)·(θ−a)

for differentiable strictly convex φ. Every such problem has the unique optimal readout a=E[θ|e] by the supporting-plane inequality. At a centered prior let a Gaussian row change the mean by δ of covariance W. Its price is E φ(δ)−φ(0). For φ(a)=‖a‖²/2 + C(vᵀa)⁴, C≥0, this is

    tr W/2 + 3C (vᵀ W v)².

The write, the readout everywhere and the local bend at zero all agree. When vᵀWv>0 the prices can differ arbitrarily. A smooth convex addition flat over any bounded interval of previously visited vᵀa gives the same warning even with derivatives of every order on that interval. One can integrate a smooth nonnegative second derivative twice, taking it zero on the interval and positive beyond it. The ambiguity concerns a row that can move the wanted command beyond the visited range.

For a fixed twice continuously differentiable φ with, for example, at most polynomial growth, Taylor expansion and Gaussian tail control give a small-reading price of tr(φ''(0) W)/2 + o(‖W‖) as W→0. The local bend and the distribution of the shift do fix that leading term. The limit need not be uniform over the curves just constructed. If pay is a known function of a landing, the missing curve concerns the law of that landing and its continuation.
