# What one improvement is worth at an actuator limit

**Setting.** On a turn the actor issues a=Π(v), where v=Jz and Π is Euclidean projection onto a box, coordinate by coordinate. Use b>0 with ‖J‖op≤b. Write Q for the action value of this learner including its future updates, q=∇Q(a), a* for a maximizing command, and n=∇Q(a*) for its outward normal. The gain left is m=Q(a*)−Q(a). All quantities can change on the next turn. They are evaluated at the actual history. Evaluating Q does not give the actor the unknown body. The assumptions concern the correctness of the read, not a way of obtaining q for free.

Unless stated otherwise Q is concave and twice differentiable with 0≼−Q″≼L I on the box, L>0. The update uses K>0, normally K≥L. Many results need only corresponding chord inequalities. The main rule is (1). The important qualifications are the margin required of one shared set of weights, the cost of an erroneous read, and the distinction between improving one command and improving a whole life.

## 1. Three writes from the same action value

Set s=q/K, p=Π(a+s), D=p−a, T=a+s, t=a*+n/K. In the table, h is the raw output change requested of the weights, and z⁺=z+Jᵀh/b². Put W(u)=|z₀−u₀|+Σ|u_{i+1}−u_i|. The table gives clean-read bounds with fixed K≥L and b. All comparisons are along the actual visits.

| Write | h | Sufficient comparator on each visit | What is bounded | Separating example |
|---|---|---|---|---|
| Raw target | T−v | Ju=t | Σm ≤ K b² W(u)². With positive lower curvature and coverage, squared comparator movement suffices. | Can lose 5/32 every two turns even with one common optimal weight. Tracks the rotating example after finitely many turns. |
| Projected command | D | Ju=t, with the extra margins below | Σm ≤ K b² W(u)². Squared movement alone need not suffice. | Loss ½ log² T + O(log T) on the rotation. |
| Signed square root | sign(D_i)√(2s_i D_i−D_i²) in each coordinate | Ju=t, with the extra margins below | Σm ≤ K b² W(u)². Also ‖h‖²≤2m/K. | Finite loss on the slow rotation and on the incompatible raw targets. Finite squared movement alone does not suffice (Section 7). |

For the last two writes, any coordinatewise fraction from 1/2 to 1 of the normal in t works for the constants in the table. For separable concave scores any larger fraction also works. For the canonical t the constant in all three rows strengthens to K b²/λ with λ from (4), and to K b²/2 for quadratics. These are upper bounds on the current rule's command gaps. For a bound against Bayes take expectations and use AstraEveryTurn.md (3). In particular, if Σ E m≤M², the whole-life loss is at most (M+B)²/(1−2α) under that continuation condition. Without it a rule can be optimal at every command it issues and poor over the life.

The square-root rule is

    g_i = sign(D_i) √(2 s_i D_i − D_i²),          z⁺ = z + Jᵀg/b².               (1)

Take sign(0)=0. The command sent on this turn remains a. No hypothetical row trains the controller. The proof uses J linear in the written weights, for example a final layer with the input fixed on this row. An affine offset is allowed if added to every raw comparison. Treating a nonlinear Jacobian as an exact finite displacement is an extra approximation.

**Why this size?** Given a, q and the bound K, the least possible value of m over all consistent concave K-smooth scores is

    ψ = max_{x in the box} [q·(x−a)−K|x−a|²/2] = q·D−K|D|²/2.

The quadratic lower support proves m≥ψ and the score equal to that quadratic attains equality. Thus (1) spends the largest squared output budget that always obeys K|g|²/2≤m from those data. In fact K|g|²/2=ψ. The weight change satisfies |z⁺−z|²≤2m/(K b²). This is a consequence of the single reward objective. An extra reward for large writes is unnecessary.

The gain separates over coordinates. Requiring equality on each coordinate and the sign of D gives (1) uniquely. Equivalently, require the total identity, consistency under deleting unrelated coordinates, and the sign of D in each coordinate. The total identity on one box alone leaves freedom. With a=0, s=(2,2), box [−1,1]², squared lengths 3 and 3 can be changed to 2.75 and 3.25 while keeping the signs, projected command and total. Nor is (1) the longest step satisfying the progress inequality alone. Taking s_i on moving coordinates and zero otherwise also satisfies the canonical progress proof below. Its size need not vanish when the available gain tends to zero. Equality to ψ selects a size only after requiring that the squared change be paid for by a guaranteed gain.

For each coordinate D_i lies between 0 and s_i. The number g_i lies between D_i and s_i, since g_i²−D_i²=2D_i(s_i−D_i)≥0 and s_i²−g_i²=(s_i−D_i)². Also Π(a+g)=p, and (v−a)·g≤0. The equality Π(a+g)=p is in command coordinates. Sharing usually gives a different next raw output even at the same place.

## 2. One-row progress

Let w=Ju. For any requested h the exact drop at fixed u is

    b²[|z−u|²−|z⁺−u|²] = 2(w−v)·h − |h|² + R_J(h),
    R_J(h)=|h|²−|Jᵀh|²/b² ≥ 0.                                               (2)

First take w=t. Define d=a*−a, ν=n/K and y=(q−n)/K. For the raw write the right side without R_J is |v−t|²−|T−t|². Expansion gives |v−t|²=|d|²+2ν·d−2(v−a)·d+|v−a−ν|²≥|d|²+2ν·d since (v−a)·d≤0.

For h=D or g, drop the favorable term −2(v−a)·h. Coordinate by coordinate,

    |a_i+h_i−t_i|² ≤ |a_i+s_i−t_i|² + ν_i².

Indeed this holds trivially at s_i. At D_i it follows by expanding the projection inequality (a_i+s_i−p_i)(p_i−a_i*)≥0 and completing a square. Convexity gives the intermediate points. Summing proves for **all three** writes

    b² drop ≥ |d|² + 2ν·d − |T−t|²
            = 2q·d/K − |q−n|²/K².                                             (3)

For K≥L, |q−n|²≤L(q−n)·d by averaging the Hessian along the chord. Since q·d≥m, (3) is at least (m+n·d)/K. On a quadratic Q, q·d=2m−n·d, so it is at least 2m/K. This is tight for the isotropic quadratic with curvature K at an interior point.

**Sharp constant for general scores on a box.** For K>L/2 define λ in (0,2) by

    ∫₀¹ 1/(2−λr) dr = K/L.                                                    (4)

There is one solution, since the left side increases from 1/2 to infinity. At K=L it is 1.593624 to six places. The lower bound in (3) is at least

    [λ m + (2−λ)n·d]/K.

Put H_r=−Q″(a+rd)/L and A_r=dᵀH_r d. Then q−n=L∫H_r d dr and m=n·d+L∫r A_r dr. Weighted Cauchy–Schwarz gives

    |∫H_r d dr|² ≤ ∫1/(2−λr) dr · ∫(2−λr) A_r dr

because |H_r d|²≤A_r. Substitution proves the bound. The same argument applies with an absolutely continuous gradient on the chord and the corresponding almost-everywhere Hessian representation.

For sharpness use [0,1]², J=I, b=1. Write w(x)=2−λx, l(x)=ε/w(x), C=1−ε. Put

    −Q(x,y)/L = U(x)+V(x)y+C y²/2,
    U″=l²/C,     V′=l,     U′(1)=V(1)=0.

The Hessian of −Q/L has entries (l²/C+l′y,l,l,C). Its determinant is C l′y≥0. For small ε its upper-left entry is O(ε), its off-diagonal is O(ε), and the determinant of its complement in I is ε+O(ε²)>0. Thus it lies between zero and I. At (1,0) the gradient is zero. From (0,0) the step is interior, with q/L=(∫l²/C,∫l). Since ∫1/w=K/L, K times the drop divided by m tends to

    [2∫w⁻²−K/L] / ∫x w⁻² = λ.

The example also works on a rescaled box. Strict inequalities below any proposed larger constant persist under a sufficiently small strongly concave perturbation. A curvature bound only on the box does not give the quadratic constant 2 in general.

**Fixed and moving targets.** For a fixed u, (2) telescopes. For a moving u retain the Euclidean length combining |z−u| and the square root of accumulated charged gains divided by b. Each write can only decrease this length. A change of comparator adds at most |u⁺−u|. This proves the path-length bounds in the table. The comparator can be selected in hindsight for this pathwise inequality.

**Squared movement for the raw write.** Assume in addition −Q″≽κI with κ>0 and Ju=t on each turn. Write γ=1−(1−κ/K)²>0. The map a↦a+q/K contracts by 1−κ/K on the segment to a*. Its difference is a symmetric matrix with spectrum in [0,1−κ/K] times a−a*. Therefore |T−t|²+|(T−t)−(a−a*)|²≤|a−a*|². Projection similarly gives |a−a*|²+|(a−a*)−(v−t)|²≤|v−t|². Adding and using the squared triangle inequality proves |T−v|²/2≤|v−t|²−|T−t|². The latter difference is also at least γ|v−t|².

Write X² for the sum of the expected drops against the pre-write targets, P² for Σ E|z−u|² and S² for Σ E|Δu|². Thus Σ E m≤K b² X², the time norm of weight changes is at most √2 X, and that of J(z−u) at most bX/√γ. Use the stretch coverage condition (2) of AstraEveryTurn.md with its μ,h and f. Its prefix-sum estimate gives P≤[b/√(γμ)+√2 f]X+fS. In detail, the time norm of the error relative to its stretch start is at most √[h(h−1)/2](√2X+S). Replacing the starting errors by the actual errors costs this quantity in P and at most b times this quantity in the feature norm. Now X²≤E|z₀−u₀|²+S²+2SP by expansion at each moved target. Solving gives (4) of that file with c=b/√(γμ)+√2 f. The coverage is a condition on the life and requires no grouped updates.

## 3. Which margins are admissible?

Consider the projected and square-root writes. For a separable score, g and D never point away from the optimal boundary in a coordinate whose optimum lies there. Any extra margin in the outward direction only increases (2). With coupled actions an extra margin x costs at most 2[−x·h]₊ in (2), including the signs of the other coordinates. This can be necessary. For −Q″ with diagonal 1 and off-diagonal .95, K=2, a*=(1,0), n=(.1,0), and a=(.9,1), the first slope is −.75. Both D and g point inward there. A sufficiently large extra margin makes the drop negative.

For the following weaker margin statement take K≥L. Write w=a*+c with c_i between ν_i/2 and ν_i in the oriented coordinate. Both the projected and square-root writes still have b² drop ≥ m/K. Here is the detail, since the coordinate inequalities at the full margin do not automatically extend to all smaller margins.

For D, |p_i−a_i*|²−2c_i(p_i−a_i*)≤|a_i+s_i−t_i|² by the projection estimate at ν_i and the sign of p_i−a_i*. Using 2c·d≥ν·d proves the result by cocoercivity. For g the possible loss in that argument is bounded as follows. It suffices per coordinate to prove

    2(d_i+c_i)g_i−g_i² ≥ 2d_i y_i + ν_i d_i − (17/16)y_i².

For ν_i=0 use Section 2. Reflect a lower active bound so ν_i>0 and d_i≥0, then suppress the index. For g≤0 the worst c is ν and Section 2 suffices. For 0<s≤d, g=s and the worst c is ν/2. The slack even with coefficient 1 on y² is ν(d−s)+ν²≥0. At d=0 the claim follows from g=0. In the remaining case s>d>0 put t₀=s−d, j=g−d, so t₀=j+j²/(2d). At c=ν/2 the slack with coefficient 1 is

    (t₀−ν)²+j(ν−j) = (t₀−ν−j/2)² + j(t₀−5j/4).

If negative it requires ν<j and j<d/2. Then y=d+t₀−ν>d and the slack is at least −j²/4≥−y²/16, as needed. To sum, put H_r=−Q″(a+rd)/K. The same weighted Cauchy inequality as in Section 2 gives |y|²≤log(2)∫(2−r)dᵀH_r d dr. Since (17/16)log(2)<1, summation gives m/K. The half-margin result concerns the lower constant 1, not the sharper λ.

**How to charge a misfit.** Choose any admissible w₀ at a visit. For the clean projected or square-root write, w=Ju may differ by δ=w−w₀. The loss of progress is at most 2[−δ·h]₊. It vanishes for a mismatch orthogonal or favorable to the current write, in particular when the commanded act is already best. Since |h|²≤2m/K, that loss is also at most m/(2K)+4|δ|². Thus a squared misfit bound exists at the cost of halving the guaranteed coefficient 1. The exact signed loss can be much smaller. At a boundary m itself may be first order in the action error. An unrestricted set of optimal raw outputs with no margin does not pay for that first-order term by squared distance alone.

## 4. Error in the slope and where it leaks

Let h be the requested change from q and ĥ the change using the measured slope q̂. For any fixed pre-row u let μ=E_t ĥ, Σ=Cov_t(ĥ). The exact conditional drop, even for a biased slope, is

    b² E_t drop = 2(w−v)·μ − |Jᵀμ|²/b² − tr(JJᵀΣ)/b².                          (5)

An unbiased q̂ does not generally make μ=h. For scalar s at fixed a, the root equals s while unclipped. On a crossed face with signed distance D it has derivative D/g where nonzero, of magnitude at most 1. It is continuous at the joins, including at a face. Consequently |ĝ−g|≤|q̂−q|/K, exactly as for D. The square-root sensitivity is to the remaining distance to the limit at a fixed outward slope, **not** to the size of an error in the slope at fixed a.

Here is an exact interpretation at the upper face with one scalar weight, J=b=1. Use Q(a)=(K+n)a−K a²/2, n>0. At raw v=1+u, u≥0, an error ε in q does nothing if n+ε≥0. Otherwise put z=−(n+ε)/K, l=min(z,2). The inward raw size is √(2zl−l²). The next inward command miss is

    d′=min(2,[√(2zl−l²)−u]₊).

The corresponding loss on the same score is n d′+K d′²/2. From just inside the face at distance d, a correct outward reading with q/K=d+ν gives raw displacement √(d²+2νd), leaving positive slack. From a command already on the face an outward reading never writes. In particular bounded error below a strict normal at the correct face is harmless.

A fixed unbiased noise floor can nevertheless cost linearly. Take independent errors ±h₀ with n<h₀<n+2K. Start at v=1 and put d=(h₀−n)/K. The raw value stays in [1−d,1+(h₀+n)/K]. At and above 1 a negative error subtracts d. Below 1 it sends v to 1−d. A positive error can never put v above the indicated upper bound. Therefore a fixed run of ⌈(h₀+n)/(h₀−n)⌉+1 negative errors ensures the next act is 1−d. Every sufficiently late time has a positive probability independent of T of this event. The resulting expected cumulative loss grows linearly. This example concerns the root. It does not assert that each noisy problem has this behavior.

**A pathwise alternative to pricing every noisy read.** For projected and root writes form a vector y in the proof, initially zero, with

    y⁺ = y + Jᵀ(ĥ−h)/b²,           z̄=z−y,           z̄⁺=z̄+Jᵀh/b².

All quantities here use the commands and features actually met. There is no second simulated path. Let w₀ be an admissible margin from Section 3 and set ṽ=J(z̄−u)+w₀. Then

    b²(|z̄−u|²−|z̄⁺−u|²)
      = 2(w₀−a)·h−|h|² + R_J(h) − 2(ṽ−a)·h
      ≥ m/K − [2(ṽ−a)·h−R_J(h)]₊.                                             (6)

The charge is zero if Π(ṽ)=a, since h points into the feasible tangent cone. A harmless raw deviation costs nothing until it changes a command in a relevant direction. A common initial comparison u therefore gives Σm≤K b²|z₀−u|² plus K times the sum of these charges. For a varying u, move the nonnegative charges to the right before applying the path-length argument. This gives √[Σm/(Kb²)]≤√[|z₀−u₀|²+Σcharge/b²]+Σ|Δu|. The filter is an accounting identity. Its inputs need the error of the true slope, which need not be available to the learner.

The immediate projected target alone cannot price all future leakage of the **raw** write. Alternate scalar features J=1 and 1/4 with b=1. Use Q_i(a)=−(a−2J_i)²/2, so u=2 is canonical everywhere. Start there. On the first kind of row use slope noise ±1, equally likely. Both 1 and 3 clip to 1, yet the raw weight resets to one of them. On the next kind of row the act is 1/4 or 3/4 instead of 1/2, losing 1/32. That noiseless update returns the weight to 17/16 or 47/16. The process repeats. Both D and g would stay at the original weight.

There is also an exact way to follow this leakage for the raw write. Suppose −Q″≽κI with κ>0. Write P=I−JᵀJ/b² and ξ=(q̂−q)/K. Follow a comparison vector y by the same linear part and the same noise as the real write,

    z⁺=Pz+Jᵀ(T+ξ)/b²,             y⁺=Py+Jᵀ(t+ξ)/b².

At each row let w be the projection of Jy onto a*+n/(2K)+N_box(a*), where N is the outward normal cone. Define l=a−Π(Jz+w−Jy). Then

    Σ m ≤ K b²|z₀−y₀|² + (2K²/κ−K) Σ|l|² + Σ[−n·l]₊.

Indeed b² times the drop of |z−y|² is at least |J(z−y)|²−|T−t|² by (2) applied to the difference. The projection comparison with w gives |J(z−y)|²≥|d+l|²+n·(d+l)/K. By the chord bound and q·d≥m+κ|d|²/2, |d|²−|T−t|²≥(m−n·d)/K+κ|d|²/(2K). Combine and minimize the terms in d, then sum. The comparison vector prices the effect of past raw errors where they reach commands. It does not require a common exact lift, though without one the charges can recur forever.

## 5. Sharp failures and the rotating body

All prescribed sequences of scores here can be read as online command losses. To realize them as action values with the same gaps, use unsteered places and a writer that computes its update from the intended command and the given slope read there, independently of a one-turn intervention on the issued command. The future then contributes an action-independent constant. These examples grant an excellent slope read.

**Incompatible margins.** Take J alternately 1 and 1/2, K=b=1, Q(a)=1.5a−a²/2 on [−1,1]. Both optimal commands are 1 and u=2 realizes them. Every J=1 raw write resets the weight to 1.5. The next command is .75 and loses 5/32. This repeats forever. A common realization of the commands is insufficient for the raw write. Both other writes have bounded loss since u=3 realizes a sufficient margin for both places. The best command need not be approached only asymptotically.

**Rotating features.** Take J_t the two-dimensional rotation by log(t+1) for t≥0. The body is unsteered by the commands in this example. The box is [−1,1]², Q(a)=2·1ᵀa−|a|²/2 up to a future constant, K=b=1 and z₀=0. Here 1 denotes (1,1). Every optimum is 1, every normal is 1, and J_tᵀJ_t=I. The comparator 2J_tᵀ1 has square-summable motion. The optimal raw quadrants even have square-summable Hausdorff displacement after restricting them to a ball of radius 4.

Every write satisfying |z⁺−z|≤C m would freeze if Σm were finite. Indeed its path would have finite length, so z would converge. The loss tending to zero would force both a limiting weight and its negative to clip to 1, since the angles approach both zero and π modulo 2π on subsequences. This is impossible. In particular the projected displacement fails. **Vanishing at best commands alone does not force this failure.** The root vanishes there too.

Write Δ_t=log((t+2)/(t+1)). After an update the raw vector in the current frame is v+h, then it rotates by Δ_t. For the projected displacement it is exactly (1,u_t) after each update, with u₀=1 and

    u_{t+1}=sin Δ_t + u_t cos Δ_t.

Indeed 1≤u_t≤1+log(t+1) by induction. The next first coordinate is cos Δ_t−u_t sin Δ_t in [−1,1] since (1+log(t+1))/(t+1)≤1. The second is at least 1. The recurrence gives u_t=log(t+1)+O(1) by summability of (1+log(t+1))Δ_t². The next inward miss is u_t Δ_t+O((1+u_t)Δ_t²). Its sum is ½ log² T+O(log T) and its squares sum to a finite value. This proves the stated loss. The squared path-length dependence is attained in order.

For the root, D_i=1−a_i and g_i=√(D_i²+2D_i). Use comparator 3J_tᵀ1. Whenever g_i>0 the raw coordinate v_i is below 1. Thus

    |z−u_t|²−|z⁺−u_t|² ≥ (4−√8) Σ_i g_i.

The path-length proof gives Σ_{t<N,i}g_{t,i}=O((1+log N)²) and |z_t|=O(1+log(t+1)). Rotation therefore perturbs each post-write coordinate by O((1+log(t+1))/(t+1)). This is eventually less than one. Any coordinate below −1 gains √8 before rotation. Once at least −1, its post-write value is at least 1, hence it stays above −1 thereafter. Consequently max_i D_{t,i}=O(log t/t). On each dyadic interval [N,2N) the sum of m=|g|²/2 is bounded by half the maximum g_i times the sum of all g_i, which is O((1+log N)^(5/2)/√N). These bounds sum over dyadic N. The total loss is finite. Finally the raw update sets the post-write vector to 2·1, so both coordinates stay clipped correctly after finitely many turns.

## 6. Rates, errors and what is known

* The actuator limit is part of the body. The current features give b² as an upper bound on the top eigenvalue of the small command Gram JJᵀ. For a varying b_t>0, (2) holds turn by turn with b_t. To bound unweighted sums use a uniform upper bound in the clean proof. A fixed b throughout simplifies the noise filters. If J=0 that row cannot move these weights.
* K is a supplied upper curvature scale for the stated guarantee. For K≥L, ψ_K≥(L/K)ψ_L by using the feasible fraction L/K of the step at L. Overestimating by two therefore preserves at least half that guaranteed gain and at least half the conservative drop coefficient per unit squared initial error. For a sharper comparison use (4) directly, with coefficient λ(K/L)/K. At K=L/2 an interior score Q(a)=−L a²/2 sends any nonzero a strictly inside [−1,1] to −a in the direct actor. It cycles forever with linear loss. For L/2<K<L the progress theorem still holds, though ψ may overstate the gain. For any K the true gain at p is at least ψ_K−(L−K)₊|D|²/2.
* A finite number of observed values generally cannot upper-bound curvature between them. Even concave one-dimensional scores with identical observations may concentrate a fixed slope change in an arbitrarily narrow unobserved interval. For example smooth a negative absolute value at an unobserved point by convolution with centered symmetric densities of differing tiny widths. Values and slopes outside the smoothing interval are unchanged, while maximum curvature scales inversely with width. A known quadratic family and enough independent contrasts can identify its bend. An action derivative at a single place cannot certify a global L. A hand-chosen K is not made intrinsic by this proof.
* Where no chord curvature is known, the purely algebraic part of (3) survives with the indicated n an outward normal at a maximizer. If q·d≥m−β, the charge is at most 2β/K+|q−n|²/K² against progress 2m/K. A one-sided linear bound alone does not remove that last cost. A quadratic with underestimated K already shows the failure.
* A tanh parameterization can lose the strict outward signal. With Q(a)=a and a=tanh z, the derivative in z is 1−a² while the loss is 1−a. A fixed positive gradient step gives z⁺=z+η(1−a²). Then exp(2z) grows asymptotically by 8η per turn and 1−a is asymptotic to 1/(4ηt). Total loss grows logarithmically. No finite z attains the optimum. Clipping has a different issue outside the box, where its ordinary derivative vanishes. The updates above implement a change toward the constrained improving command. They are not the chain derivative of a clip.
* The bound is on an affine read of the weights. Sharing across places, the quality of q, and reach under a different continuation are genuine assumptions. The observed frequency of commands near limits does not establish where optimal commands lie.

AstraBoxWrite.lean verifies the basic raw and lifted descent identities. AstraBoxLift.lean verifies the signed root, endpoint inequalities and finite-coordinate sums. The sharp integral constant, imperfect reads and rotating example are arguments by hand.

## 7. Repairs and additions from the independent check

No false inequality was found. Numbers: `bamdp/box_check.py`, `bamdp/avg_write.py`.

**The root also needs more than finite squared movement.** Turn the features of Section 5 by t^(−0.6) at turn t. Squared target movement stays under 45 and JᵀJ=I on every turn, yet the loss after 10⁴ and 10⁶ turns is 2,281 and 67,355 (projected 4,268 and 183,703; raw 7 and 7). Its general bound is the path length W(u). The root overshoots a face by only about √(2dν) after a miss d, and the turning keeps using that up. The growth is measured, not proved.

**Margins with coupled bends.** Between half and all of n/K in every coordinate is sufficient. That this exact band is necessary hasn't been shown: a large excess can hurt, a little needn't. That more margin is always fine is proved only for separable scores.

**No shared u, no bounded loss.** Ju must land in the admissible band at every visited place. If no shared u does this, the misfit is charged every turn. With one weight and wanted acts alternating between ±½, the write jumps to the last target and loses ½ a turn; the best fixed weight loses 1/8.

**Averaging over places.** Let h_i be the write that place i asks for, each with its own J_i, b_i, K_i and a right read of the present rule there, and write z⁺ = z + Σ p_i J_iᵀh_i/b_i² with weights p_i that sum to 1. Squared distance is convex, so the drop is at least Σ p_i (drop of write i), hence at least Σ p_i m_i/(K_i b_i²) for a u admissible at all of them. What is then charged is the average gain over those places, not the gain at this turn's place. In the example above the average over all rows so far loses .126 a turn. Averaging reads of an older rule, or taking the read of one place for another, is not covered.

**What carries over from AstraEveryTurn.md.** The second-moment half of (1), for a clean read and the projected and root writes: |z⁺−z|² ≤ 2m/(Kb²). The raw write lacks it: with the best command but the wrong margin, m=0 and the step is not zero. The first half with g_t=(K/2)Jᵀg, V=Kb²/2 and ρ=1/4 over the whole margin band. Fixed targets, path length and the factor 1/(1−2α). Coverage with squared movement, and targets that answer the learner's own writes, only for the raw write: for the others an error behind a face gives m=0 while J(z−u) is not zero.

**Martingale targets, for all three writes and without coverage.** With a clean read, suppose u_t is a martingale in the pre-row history and Ju_t is admissible at each visit. Put d²=E|z₀−u₀|². For the projected and root writes let X²=Σ E m/(Kb²); for the raw write let X² be the summed expected drops against the pre-write targets, so that Σ E m ≤ Kb²X² (Section 2). Then the write's time norm is at most √2 X and the old error averages out of the cross term. So X ≤ √2 S+√(d²+3S²), and finite squared movement is enough.

**An actor network v=f_z(s).** The bound on the size of the write survives. The drop survives for the linearized output v+J_z(u−z), not for f_u(s). Write w=v+J_z(u−z), let w₀ be admissible at this visit and δ=w−w₀. If 2[−δ·h]₊ ≤ θm/K for one fixed θ<1, then b² times the drop is at least (1−θ)m/K, and all fixed-target and path-length bounds hold with K/(1−θ) for K. For a fixed u the distance to u never grows, so the premise is needed only within the starting distance. It can fail outright: with f=z₁z₂, wanted output 1 and start (.1,−.1) the actor slides to zero slope and loses 1.5 a turn for ever. For a final linear layer on frozen features the premise is free, given a shared u.

Not independently checked: the Lean files. By hand only: the squared-movement bound for the raw write, the two linear-loss noise examples, the tanh rate and the curvature non-identification example.
