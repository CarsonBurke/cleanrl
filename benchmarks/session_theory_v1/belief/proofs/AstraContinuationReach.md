# How good must the present rule be where a different rule would lead?

**Claim.** Under the response condition (3), the advantage of changing all the remaining decisions is at most the sum of the single-decision gains on the original life times 1/(1−2α). The threshold α=1/2 is sharp, even with a known scalar linear body, smooth reward, strictly concave action scores, and no noise. A conditional version separates physical displacement from the information the two rules retain. The conditions are checks on an objective. The acting rule needs no horizon for a probe, no added reward and no distribution of exploratory acts.

## 1. Compare two history rules under one birth law

Use the same setting as AstraOneAgent.md. The comparison here is under one prior q. A sufficient state y can always be the full history with time included. For a smaller y, the differences between commands in Q^π must be the same on histories identified by y, also on the histories of the competitor. Include the posterior of the judging law and the actual writer's state as needed. A current-policy critic averaged over the histories behind a code on π's visits need not meet this condition.

Write X_t for the state on the standing rule π, Y_t for the state on another history rule w, and a_t for w's command there. Evaluate π on the history actually supplied to it, including commands issued by w. Both rules can be learning. A forced command passes through the standing writer before continuation. Define

    m_t(y)   = max_a Q_t^π(y,a) − Q_t^π(y,π(y)),
    A_t(y,a) = Q_t^π(y,a) − Q_t^π(y,π(y)),
    M²       = Σ E m_t(X_t),
    R(w)     = J_q(w) − J_q(π) = Σ E A_t(Y_t,a_t).                              (1)

The last equality follows by summing the one-turn differences of the value of π on w's visits. It holds for every w. The maxima below can use any common maximizing command where the inequalities hold. All displayed expectations are assumed finite. Norms with no command-space subscript on random time sequences are square roots of sums of expected squares.

The exact obstacle is the change in the improvement available after displacing the life. Only the positive part matters. Let

    h_t = √m_t(Y_t),           j_t = √[m_t(Y_t)−A_t(Y_t,a_t)],
    e_t = distance(a_t,π(Y_t)),   H=‖h‖,   I=‖j‖.

Suppose at every reached Y_t both π(Y_t) and a_t lose at least κ/2 times squared distance to one common maximizer of Q_t^π, κ>0. This follows from strong concavity in commands on a convex feasible set even at a constrained optimum. Then

    e_t ≤ √(2/κ)(h_t+j_t),                  R(w)=H²−I².                         (2)

Only this two-command growth estimate is needed. The standing continuation may include future learning, state feedback and physical constraints.

## 2. A sharp sufficient inequality

Suppose for this w, some L,G≥0 and B≥0 give

    H ≤ M + B + L G ‖e‖,                   α=L G √(2/κ).                      (3)

For α<1/2,

    R(w) ≤ (M+B)²/(1−2α).                                                      (4)

Indeed, put s=H+I. From (2) and (3), H≤M+B+αs, so

    R(w)=s(2H−s) ≤ 2(M+B)s − (1−2α)s².

Complete the square. At α=1/2, M+B=0 still forces R(w)≤0. If m_t(Y_t)≤b, nonnegative R implies s≤2√(Tb), hence R≤4(M+B)√(Tb) at equality. A statement against Bayes needs this comparison for an optimal w, a sequence approaching it, or uniformly for all alternatives. Comparing one saved rule only bounds the gain of that rule. The proof uses no estimate of Q*.

For B=0 and a sufficient retained state without pooled current-policy action gaps, the signed sum of the continuation entries of AstraOneAgent.md is R_q(π)−M², bounded above by 2α M²/(1−2α). In general the identity is R_q(π)−Σ E[W+G(C,u)]. Do not replace a bound on a signed sum by the same bound on the sum of positive parts. The elementary bound Σ E N₊≤R_q(π) always holds.

What can be estimated on π's path? With m defined on full histories and its learned score L̂, one can replace M² by the sum of G(L̂,u)+osc(Q^π−L̂) on those visits. These are within-history command contrasts. With a code z and C=E[Q^π|z] as in AstraOneAgent, the exact conditional identity is

    E[m|z] = G(C,u) + E[max Q^π|z] − max C.

The last two terms together are a nonnegative loss of distinction between histories. It can be positive even when G(C,u)=0. At two turns with pay −a²/2 then 2ab−b²/2, a history code erasing a can make the second score −b²/2 on a zero life. A different rule taking a=b=1 gains one. The first command must enter the second score for (1) to hold on that rule.

## 3. How to establish (3)

**Marginal visits suffice.** Suppose √m_t is L-Lipschitz for a chosen distance on sufficient states. Under any coupling of the two marginal state laws at t,

    ‖√m_t(Y_t)‖₂ ≤ ‖√m_t(X_t)‖₂ + L ‖dist(Y_t,X_t)‖₂.

Take infima at each time, then use the triangle inequality over t. It suffices that

    Σ_t W₂²(law(X_t),law(Y_t)) ≤ G² E Σ_t e_t².                                (5)

One common trajectory coupling is unnecessary for this statement. One can even work directly with changes of norms of √m_t. Condition (5) is substantive. Geometric separation of two sample paths need not preclude it. Conversely, a smooth change of average reward alone does not imply it. When testing one rival, E Σ e_t² uses the rival's visits.

**A pathwise sufficient condition.** With a common initial state and disturbances, let F_t be the update of the full state. If the map y↦F_t(y,π(y)) contracts distances by ρ<1 and changing a at fixed y moves that update by at most D times the change, then

    d_{t+1} ≤ ρ d_t + D e_t,                  d_0=0.

The triangle inequality applied to a sum of shifts gives ‖d‖≤D‖e‖/(1−ρ). Use G=D/(1−ρ). More generally any bound on the gain over the actual horizon suffices. If common disturbances include a shared hidden body, evaluate action values with each marginal history's posterior, never a posterior conditioned on the two histories together.

**After k earlier changes.** Suppose in addition that F at the same command contracts by ρ_f. To compare at time t, start from X_{t−k} and apply the competitor's last k actual commands with the same disturbances, mathematically. For t≤k use its entire prefix. Call that state X̃_t. The distance from Y_t to X̃_t is at most ρ_f^k d_{t−k} for t>k and zero before. One can use G_k=ρ_f^k G in (3) with M replaced by any upper bound on ‖√m_t(X̃_t)‖. This requires a bound at the displaced states themselves. With random disturbances, a supremum over expected values for deterministic precommitted command strings can miss adaptive strings. This comparison is analytical and entails no rollout by the agent. One saved successor rule supplies one comparison. It does not certify all such suffixes.

**Memory need not contract.** If y=(x,b) and the improvement root is Lipschitz with constants L_x,L_b in place and read b, a valid choice uses L=L_x in (3) and B=L_b times the time norm of the memory differences under the same per-turn couplings as the places. Convergence of two memories alone says nothing about the sum of their squared distances. A distance of order 1/√t contributes order log T to B².

Suppose b_i=E[Z|history i] for a shared fact Z on a common-body coupling. The squared distance between two reads is at most twice the sum of the two expected drops in Var(Z) obtained by adding the other history. If at t both retain the joint prediction from t−k, and openings agree, then

    Σ_t E‖b_X−b_Y‖² ≤ k E‖Z−E[Z|opening]‖².                                   (6)

The difference of two conditional-expectation projections has operator norm at most one. It vanishes on the common older prediction and the residual orthogonal to the joined history. Apply it to the difference between the current and older joined predictions, then sum the orthogonal martingale increments. This comparison charges how long a relevant fact remains unavailable. It requires neither correct identification of irrelevant weights nor finite likelihood ratios. See AstraCoupledInformation.md for sharpness and how to combine this with marginal place transport.

A separate place coupling and information coupling cannot be mixed freely. Take θ uniform on a circle, first command a∈[−1,1], landing x a rotation of θ through π(1−a)/2, and first cost ε(1−a)². Last reward for d in the unit disc is (θ−x)·d/2−‖d‖²/2. One can observe the dot product through the final landing. The rule (a,d)=(1,0) has m=0 at both visits. Every a has the same marginal landing law, and every pair (a,x) reveals θ exactly. Yet taking −1 and then d=θ gains 1/2−4ε. It changes the pairing between place and knowledge.

**An alternative conditional calculation.** Let ν_X,ν_Y be the two place laws at a turn and μ_X(·|x), μ_Y(·|x) the conditional laws of the read. Put u_i(x)=√∫m_t(x,b) μ_i(db|x). Use a specified extension of μ_X at any new x. Suppose u_X is L_x-Lipschitz. Triangle inequalities now give (3) from (5) on places and

    B² = Σ_t ∫ (u_Y−u_X)₊² dν_Y.

At each x the integrand is at most ∫m_t(x,b)(√p_Y−√p_X)₊² dλ, using any common dominating measure λ for the two conditional laws and densities p_i. To see it, bound √(m p_Y) by √(m p_X)+√m(√p_Y−√p_X)₊ and take norms. The expression is finite whenever the Y contribution is finite, even if the two reads are mutually singular. A discrepancy away from all current-policy improvement carries no weight. This comparison concerns sufficiency for control. It may require knowledge of how a different life would use the same place.

## 4. The threshold occurs in a scalar smooth body

Start at x_0=0, use a∈[−1,1], x_{t+1}=ρx_t+D a_t, with 0≤ρ<1 and D>0. The standing rule is zero. For the basic case let pay be

    κ[(δ+c x)a−a²/2],             0≤δ≤1,  c≥0.

The standing rule has zero future reward from any state, so the displayed pay is its exact Q. With g=δ+c x, √m equals √(κ/2)|g| for |g|≤1 and √[κ(|g|−1/2)] otherwise. Its Lipschitz constant is c√(κ/2), including clipped optima. Thus α=cD/(1−ρ) and M²=Tκδ²/2. Constant command one earns, per turn in the limit, κ(δ+α−1/2). If α<1/2 choose δ=1−2α. This attains (4) in the limiting ratio. At α=1/2 the ratio is unbounded as δ decreases to zero. Above 1/2 choose δ=0. No one-step improvement is visible at any visit, yet the lost reward is linear in T.

For δ=0 the stationary reward along the single shared weight that adds command λ at every turn is κ(α−1/2)λ². Its bend changes sign at exactly the same threshold. Every isolated command costs κλ²/2. The gain from changing how the rule acts later is already present in the unchanged whole-life objective.

For the k-step comparison replace c x by c(x−R_k)₊ with R_k=D(1−ρ^k)/(1−ρ). All states after at most k prior deviations satisfy x≤R_k. The Lipschitz constant remains valid, α is replaced by cDρ^k/(1−ρ), and constant command one attains the same limiting formula with that replacement. This version is piecewise smooth in x. The basic example above is analytic and needs no such threshold in the body.

## 5. What the certificate does and does not show

The bound needs the variation of improvement away from the standing path. Neither κ nor L can be inferred in general from observations at a single resting state. Two different values of c in Section 4 give identical real observations there. Stability of the body with a fixed command is insufficient. The needed condition concerns changes of improvement in response to a changed life, with memory included. Large coefficients can make a valid bound uninformative.

AstraContinuationReach.lean checks the finite-sum comparison, the distance inequality from quadratic growth, the parabola, the critical case and sharp algebraic examples. The transport, memory and dynamical claims here are mathematical arguments in this note.

## Referee's repairs

* End of section 2: if the code merges no histories whose current-policy gaps differ, the signed sum is R_q(π) − M² − ΣE W ≤ 2αM²/(1−2α). It equals R_q(π) − M² only if the code also loses nothing for the best rule (W = 0).
* Section 3: on one fixed body with an exact start and deterministic rules, both laws are single points, and (5) is again a distance between paths. Any smoothing must come from spread in the start, the body or the noise.
