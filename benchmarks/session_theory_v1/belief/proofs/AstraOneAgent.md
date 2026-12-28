# One agent, one life, and the price of an unlearnt continuation

**Scope.** Finite life. A body law is fixed at birth. The agent acts on its observations and updated weights, and receives a single return. This is a performance theorem for an actual learner, including a poor one. It gives conditions under which the loss stays small. It does not prove that one continuous-control life supplies those conditions.

The main result is (8). There are **six** contributions when the critic estimates the value of the learner's own continuation and performance is charged on its own histories. A critic can know its rule perfectly and still miss the gain from changing a later decision somewhere the rule never goes. Conversely, a measure of distance to the critic's global best already includes reach.

## 1. Which agent

Let h_t be everything observed before command t, including time. Let z_t be what is available for deciding now. Include the place, time remaining, the retained belief, and any actor, critic and optimizer state influencing this decision. The current command is u_t=π_t(z_t). A realized row updates this state exactly once. The map from histories to z_t can be arbitrarily inaccurate. All policy comparisons keep the physical observation and action interface the same. A policy is a rule for responding to histories, including its future writes. When necessary one can include pre-existing controller randomness in its history.

Here is a concrete small instance. It fixes the objects being assessed. The theorem also covers other writers.

* Keep a mean m and covariance C of the weights of one predictor. At a place x and command a the predicted row Y has mean f, weight Jacobian A, and covariance S=A C Aᵀ+R. R is any actual observation covariance in the assumed law, zero for an exact reading. At this history the weight law is Gaussian with mean m and covariance C. It predicts Y=f+A(θ−m)+noise with independent centered Gaussian noise. Use the exact affine Gaussian write for that law, with e=Y−f,

      K=C Aᵀ S⁻¹,       M=m+K e,       T=K S Kᵀ,       P=C−T.                    (1)

  For singular S, take the Moore–Penrose inverse S† in (1) and require e in the range of S. The model does not prescribe a conditional law for inconsistent exact data. The controller keeps M,P. Using (1) for a moving nonlinear tangent or compressing it is an approximation. Dense storage is quadratic in the number of weights. Conditions for a smaller code belong to the error terms below.
* Fit one continuation value from actual rows. At command time its action score is

      L_t(z,a) = E_model F(a,Y,M,P),
      F = received-pay function + fitted continuation at the landing and written memory.       (2)

  The terminal continuation is zero for a return that includes the terminal pay on the last row. The intended continuation is the return under the same updating rule. The frozen function used to score this row can, for example, be updated afterwards on the one-row temporal difference F minus the current fitted value. No second reward is added. If the continuation read omits the later effects of updating the actor, critic or optimizer, the approximation is measured by (6). One can include any well-defined causal part of their update in F. The differentiated function must be fixed before this row. The next data fit is not a new independent observation.
* Use the following directional derivative estimate on the single real row to update the actor. A dot is differentiation in the command direction, holding this history fixed. Subscripts on F are partial derivatives. If S is invertible, R constant in the command, and the assumed Gaussian row law is correct, the estimate

      F_a + ⟨F_Y, f_dot + A_dot (M−m)⟩
          + ⟨F_M, P A_dotᵀ S⁻¹ e⟩ − ⟨F_P,T_dot⟩,       T_dot=K A_dot P+P A_dotᵀ Kᵀ,      (3)

  has conditional expectation L_dot. Here F_a means the explicit directional derivative. Use the actuator Jacobian for a weight direction. Equation (3) is one way to climb (2), without adding command noise or valuing novelty separately. No choice of step size or fit accuracy is supplied by this identity. The theorem assesses any actual updates, including ones that barely move.

To verify (3), keep the latent weight and observation disturbance fixed under differentiation. Conditional on Y, the mean of θ−m is M−m. Differentiating K gives K_dot=P A_dotᵀ S⁻¹−K A_dot K. Therefore the conditional mean of M_dot is P A_dotᵀ S⁻¹ e. Differentiating P gives −T_dot. The chain rule and conditional expectation prove (3) when the coupled paths are differentiable almost surely at the command and the difference quotients locally admit an integrable envelope. A jump at an observation threshold can give zero pathwise derivative almost surely and nonzero derivative of the expectation. If the physical row law is different, the expression need not be an unbiased gradient even of (2). A derivative error may therefore surface as failure to maximize (2). Singular changing support, switches and actuator constraints require finite comparisons or appropriate one-sided derivatives. The performance theorem below uses values and remains valid without differentiability.

## 2. A performance identity on the learner's own visits

Use rewards. Let p be the true birth law and q a reference prior on the same family of bodies. The family may include deterministic maps. A prior is a law before the life. The approximate memory need not be the exact posterior for q. Let J_b(π) and J_b* be expected return and optimal return under a prior b, and R_b(π)=J_b*−J_b(π). A known body can be used for every expectation in a controlled audit. Estimating such expectations from a single observed path is a separate issue.

For now judge by q. Write Q_t*(h,a) for the exact history-dependent Bayes action value and Q_t^π(h,a) for the value of forcing a once and letting the actual learner continue, including its updates on the forced row. Both use q's posterior for judging the unknown body. In particular

    Q_t^π(h,a) = E_{θ|h,q} Q_{t,θ}^π(h,a)                                      (4)

when the same history rule π is used in all bodies. Giving the later controller the true θ would change the right side.

Assume measurable kernels on histories including forced actions, integrable envelopes for returns and the score differences used separately below, measurable suprema including those in (7), and measurable maximizing choices when invoked. Bounded continuous action scores on a compact box with measurable dependence on history suffice for the ordinary maxima. For (7) one can use universally measurable suprema over feasible continuous paths and completed probabilities under those conditions. Supremum versions follow by taking arbitrarily accurate selections. With continuous actions fix the conditional distribution of h given z once, independently of the forced action. This is an intervention on the current command. Conditioning a data table on the command it happened to contain need not produce it.

Take the following two functions of the **same retained state** z and the same candidate a. The conditional distribution of histories is the one actually reached under q and π.

    B_t(z,a)=E[Q_t*(h,a) | z_t=z],       C_t(z,a)=E[Q_t^π(h,a) | z_t=z].
    G(F,u)=sup_a F(a)−F(u),             osc(f)=sup f−inf f.

We suppress time and z in the next display. Define the loss from the information in the write that the acting state no longer reveals,

    W = E[sup_a Q*(h,a) | z] − sup_a B(a) ≥ 0.                              (5)

It is zero whenever a common optimal act can be chosen on the histories pooled by this z. With attainment this condition is also necessary, up to conditional null sets. A bizarre but invertible encoding has W=0. If its readout is wrong the error appears in the other terms. This convention makes the measure invariant to renaming the memory coordinates. It asks only which decisions are lost. Future information loss is charged when the later decision is reached.

Define two signed differences,

    N = G(B,u)−G(C,u),              E = G(C,u)−G(L,u).                       (6)

N measures the change of the present gap when the future is allowed a better rule. E measures the critic through differences between commands at the same retained state. Both can have either sign. Explicit upper bounds are

    N ≤ osc(B−C),        (B−C)(a)=E[V*_{t+1}(h′)−V^π_{t+1}(h′) | z, force a],
    E ≤ sup_a |[C(a)−C(u)]−[L(a)−L(u)]| ≤ osc(C−L).

The first conditional expectation includes the effect of a on the write, the place, and the later rule. A large loss common to every continuation cancels. A constant bias in the level of the fitted value cancels as well. A mispredicted landing or a bad forecast under a hypothetical write can change a difference even if the level prediction on real rows is accurate.

To divide the actor error without a prescribed radius, let ℛ(L,u) be the endpoints of continuous feasible paths from u on which the fitted score never decreases. It includes u. This is a diagnostic set and is not computed by the acting controller. Other specified notions of reach repartition the same sum. Put

    A = sup_{a∈ℛ} L(a)−L(u),         H = sup_a L(a)−sup_{a∈ℛ} L(a).            (7)

A charges unfinished improvement even along nondecreasing routes. H charges an intervening dip. A zero slope at a saddle or on an escapable flat piece can leave A positive. A strictly suboptimal isolated local maximum gives H positive. If parameter sharing prevents taking an otherwise accessible act, the above convention charges A. One can use paths through the actual actor family instead if that is the diagnostic of interest. The total actor gap is A+H=G(L,u), never G(L,u)+H.

**Theorem.** Let π_p be a p-optimal policy. Write r_π(θ) for the expected lifetime return of a fixed history rule conditional on the body. Define

    Prior = (E_p−E_q)[r_{π_p}−r_π] − [J_q*−J_q(π_p)].

Then

    R_p(π) = Prior + Σ_t E_{q,π}[W_t + N_t + E_t + A_t + H_t].               (8)

All five terms inside the sum are measured at the learner's visits. The prior term is signed and uses differences of whole-policy returns. It equals R_p(π)−R_q(π). It need not be measurable on the learner's path. There is no claim of separate nonnegative causal blame for the six entries.

**Proof.** The conditional expectation of V_t*(h)−Q_t*(h,u) is W+G(B,u). Inserting (6) and (7) telescopes the maxima. Summing on the actual history law telescopes the Bayes values because the next history contains the forced row and the action actually taken. This gives R_q. The prior equality follows by adding and subtracting J_q(π_p) and J_q(π). This proof does not differentiate an argmax or take density ratios between exact and approximate beliefs.

**Equivalent comparison on the other path.** Apply the performance difference identity to V^π along a q-optimal policy π_q. Then

    R_q(π) = E_{q,π_q} Σ_t [Q_t^π(h,π_q(h))−Q_t^π(h,π(h))].                 (9)

Here π(h) is the action after feeding the learner that history, including the commands actually made. Use the common q posterior at histories generated by π_q, including those of zero probability under π. A version of a conditional expectation specified only almost surely under π is insufficient. Equation (9) needs its rule on histories it may never have visited. This eliminates N as a named term at the price of changing the distribution of comparisons. Keeping the learner's data distribution, its own continuation and no N term fails already in two turns.

## 3. When the contributions stay small

These conditions are sufficient. They concern the distribution of decisions on that life and are not automatically supplied by an architecture. In the bounds with action derivatives, take norms in a common act metric and its dual.

**Write W.** Suppose the true optimizing actions a*(h) are interior and Q*(h,·) has negative Hessian between κI and KI on the needed chords, 0<κ≤K. Then

    κ/2 E[||a*−E[a*|z]||² |z] ≤ W ≤ K/2 E[||a*−E[a*|z]||² |z].              (10)

Indeed W is the minimum conditional expected loss from using one common command. The lower bound minimizes a quadratic, and the upper uses the conditional mean, feasible in a convex box. At a boundary the upper bound can require the normal first-order term. For example a positive linear advantage at an upper limit costs first order in a small inward error. An upper bound with no derivative assumption is E[osc(Q*(h,·)−B) |z]. A fixed finite delay can be cheap even if the rest of the history is large. If a*=f(x_t,M_t) is L-Lipschitz in M_t=E[Z|h_t] for one square-integrable field Z, and z retains x_t and M_{(t−k)₊}, then Σ_t E[Var(a*_t | z_t)] ≤ k L² E||Z−M₀||², where Var denotes the trace of conditional covariance. The outer expectation over retained states is essential. Conditional means minimize squared error and each orthogonal martingale increment is charged at most k times. This uses a genuine shared law, not merely the fact that the weights drift slowly.

**Continuation N.** The sum of positive parts is bounded by the sum of expected ranges in (6). In particular it vanishes when the remaining shortfall is independent of the present command after conditional averaging. If the rule gets better equally on all branches this can be small despite bad values. Smallness can fail even if all rows it sees are fitted exactly. With unrestricted history rules, one exact greedy sweep at every history fixes the last decision. Backward induction gives optimality after at most T such sweeps. That statement gives no guarantee for improvement on one visited path.

**Critic E.** Only the indicated two-act difference matters. If command errors of the score have oscillation ε_t, charge ε_t. With a smooth, strongly concave C and Lip(C−L)≤b_t, one can instead use the joint bound

    G(C,u) ≤ 2 G(L,u) + 2 b_t²/κ.                                             (11)

For a maximizing v of C, strong concavity gives κ||v−u||²/2≤G(C,u). Also G(C,u)≤G(L,u)+b_t||v−u||. Substitution and the quadratic inequality prove (11). Thus gradient error enters quadratically with good geometry. The same argument applies between any two scores satisfying those assumptions. A derivative at just one point needs a valid upper quadratic on the whole chord to the competitor. The conditional mean of (3) at the acted command alone supplies no such fact.

**Actor A and reach H.** If L is κ-strongly concave, H=0 and A≤dist(∇L(u),N_box(u))²/(2κ), with outward normals for maximization. The same tangent bound restricted to ℛ controls only A. A separate comparison to disconnected maxima is necessary for H. A summable expected missed margin outside ℛ suffices. A hand-chosen distance to a previously seen state is not an error bound.

**Prior.** A direct sufficient bound is the change in the expected return contrast in (8), with the q margin subtracted. A different comparison can avoid multiplication of many irrelevant density ratios. Let D_b be the Bayes loss against an informed controller, and L_π(θ)≥0 the loss of π against that controller for a fixed body. Suppose 0<m≤M<∞ and

    E_p L_π ≤ M E_q L_π,               m E_q L_{π_p} ≤ E_p L_{π_p}.

Only these two loss comparisons are needed. Then

    R_p(π) ≤ (M/m−1) D_p + M R_q(π).                                          (12)

This is a joint bound. For the prior entry alone subtract R_q(π) on both sides, obtaining Prior ≤ (M/m−1)D_p + (M−1) R_q(π). Indeed E_q L_π=D_q+R_q(π), and D_q≤E_q L_{π_p}. Subtract D_p after the two comparisons. Pointwise m q≤p≤M q suffices but may be very wasteful. If the relevant nonnegative losses are sums of squared functions g of the body, the corresponding upper and lower second-moment bounds on those functions suffice. For affine g this only needs a comparison of the augmented second moment of [1;θ] on their span. A 10 percent variance mismatch in each independent centered coordinate then needs factors 1.1 and .9, independent of the number of coordinates. It is an assumption on actual closed-loop errors, not a statement that nonlinear feedback preserves affineness. The proof also works with singular priors when the two inequalities are true.

**Rates at a glance.** For t counted from 1 and constants uniform in the horizon, summable expected errors, including O(t^(−1−γ)) for any γ>0, give bounded contributions. O(1/t) gives at most logarithmic growth. A matching lower bound needs errors of the indicated size and sign, without cancellation. Here are concrete quantities to which this rule applies.

| Entry | Sufficient quantity to sum | Bounded example | Logarithmic upper regime |
|---|---|---|---|
| Write | conditional squared spread of the best act, with (10) | fixed lag of a posterior martingale | spread of order 1/t |
| Continuation | range of the future rule shortfall, (6) | no action dependence | range of order 1/t |
| Critic | error in the two-act comparison, or b_t² jointly with the actor under (11) | common additive bias | comparison O(1/t), or b_t=O(1/√t) under (11) |
| Local actor | squared projected gradient with a curvature bound | summable squared residuals | RMS residual O(1/√t) |
| Reach | missed score above the accessible maximum | concave fitted scores | expected missed margin O(1/t) |
| Prior | whole-life contrast in (8), or the joint bound (12) | fixed ratios and bounded D_p, R_q | fixed ratios and D_p, R_q both O(log T) |

For the last row the factor M on the other errors in (12) must also stay bounded. An arbitrarily chosen prior with no relation to the actual body gives neither guarantee.

## 4. Each entry can cost order T

These are proof examples of the accounting. They use the command interval [−1,1]. The true model and all forecasts not explicitly changed in an example are exact. The examples can be repeated without resetting the agent's memory. A clock can mark the phase of an explicitly two-turn body.

1. **Write alone.** A fixed fair sign is revealed at birth. Each payoff is −(a−θ)². An erased memory and the same physical place leave a=0 optimal for that code, even after pay, if all sign information is erased after every row. W=1 each turn and all other entries are zero. The full-history comparator simply keeps the sign.
2. **Continuation alone.** A known body gives −a²/2, lands at x=a, then pays 2xb−b² for the next command b. The current policy always takes zero, even at nonzero x. Its exact action score at birth is −a²/2. At the only second place it visits the exact score is −b². Both global maxima occur at the commanded zero. Yet a=b=1 gains 1/2. All of the loss is N at the first decision. The policy need not be greedy at histories it never visits, even if its critic there is exact. Repeating this pair gives linear loss.
3. **Critic alone.** True payoff −a². Fitted score −(a−1)² with the exact continuation constant added. The actor maximizes that score at 1. The gap charged to E is 1 each turn.
4. **Local actor alone.** The exact payoff and score up to a constant are −a². The actor keeps commanding 1/2 when zero is reachable without a dip. A=1/4 each turn.
5. **Reach alone.** True payoff and exact score up to a constant are 2a⁴−a². A slope actor sits at zero, a strict local maximum. The best attainable value by a nondecreasing path from zero is zero. Both endpoints earn 1. The entire gap is H.
6. **Prior alone.** Independent hidden signs are fixed at birth, one per turn. Under q every sign is fair. Under p each has mean δ with 0<δ<1. Pay is −(a−θ_t)². No past reading informs the next sign in either law. The exact q controller takes zero, the exact p controller takes δ. Only the prior term is nonzero, δ²T. The priors overlap on every finite trajectory of signs.

If a one-step score is specified directly in examples 3–5 it represents the scored action function in the theorem. An equivalent fitted continuation at a distinct intermediate landing a can realize the erroneous shape in example 3. Such a dummy terminal move costs a constant factor in length. To obtain examples of exact logarithmic or bounded sums, multiply the pay and fitted action scores of the j-th independent decision or pair by 1/j or 1/j². This last rescaling illustrates the arithmetic of the rates. It makes no claim about how natural learning curves arise.

## 5. What a one-life experiment can establish

In a known body family one can audit (8) by computing forced-action differences on the same history, evaluating the later rule with its writes, and comparing collapsed histories with the exact belief. E, N and W require more than observed pay. A single path cannot in general determine the posterior over histories that the code merged, the value of a different response at an unvisited place, or the prior link between a tried act and a different one. The continuation example makes even zero error in a critic of the current rule insufficient. An optimization residual of L is accessible where its assumed model is differentiable. Its missing global margin still needs a structural guarantee or a comparison. A policy satisfying a reachable information certificate can be good without ever estimating every hidden variable.

What follows from return alone is the accounting, the role of the current writer in the continuation, and the direction (3) under its specified law. No general theorem here makes the five within-life errors small on a single uncontrolled trajectory. The useful experimental question is which **contrasts** are predictable before an action is committed, on which distribution of states, with which continuation rule. Small error in the absolute value level does not answer that question.

## 6. Referee's report

Equations (8), (9), (12) and the bounds were recomputed by exact enumeration on 60 random small bodies with random memories, scores and rules, and agree to 2e-15 (`bamdp/oneagent_check.py`). Everything holds. Points a reader should carry along:

* With real-valued weights a compressed memory still has W close to 0, since the numbers it holds separate almost every history. Bad beliefs then show up in E, and through later acts in N. W is not a measure of how good the memory is.
* N is not a fault of its own. It is the shortfall of later decisions, seen from the present act, and those later decisions have entries of their own on branches the agent does not visit.
* Tighter one-sided bounds: with a_B the best act under B and a_C under C, N ≤ (B−C)(a_B) − (B−C)(u) and E ≤ (C−L)(a_C) − (C−L)(u). These need one comparison, not the full range.
* The joint bound (11) already contains A and H. Do not add them again.
* The 1/t row for N needs the influence of an act on later shortfall to fade. Nothing in the setting supplies that.
* The bounded and logarithmic examples get their rates only by shrinking the pay.
* The comparison (9) works with any rule w in place of the Bayes rule: J(w) − J(π) = E_w Σ [Q^π(h,w) − Q^π(h,π)]. Being right about the agent's own value along the life of one good rule is enough to match that rule. This is measurable when a good rule has been saved.
