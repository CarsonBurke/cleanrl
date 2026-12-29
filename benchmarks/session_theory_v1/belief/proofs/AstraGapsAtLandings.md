# How much improvement can a sequence of one-step claims promise?

Fix the current reference rule p, n consecutive observed turns indexed i=0,…,n−1, states s₀,…,s_n, actions a_i, pay r_i, and h≥n turns left at s₀. Write h_i=h−i. Use the actual terminal value at the end. The body is deterministic given a sufficient state. A posterior here is conditioned on the observed rows. It must agree with those forced responses. A reference program carrying memory needs the appropriate state and update in both continuations. The identities do not reset the memory at an episode boundary.

## 1. A one-step consistency test at each visited state

For a point critic define V_k(s)=∫Q_k(s,a)p(da|s), and put

    y_i = s_{i+1},          Y_i(a) = F(s_i,a),
    g_i = V_{h_i}(s_i)−Q_{h_i}(s_i,a_i),
    δ_i(a) = r(s_i,a)+V_{h_i−1}(Y_i(a))−Q_{h_i}(s_i,a),
    δ_i = δ_i(a_i),          Δr_i = E_p r(s_i,a)−r_i.

Only the next command is averaged in E_p on this page unless a longer continuation is specified. The signed lift at the landing is L_i=E_p[V_{h_i−1}(Y_i(a))−V_{h_i−1}(y_i)]. Subtracting the two row equations gives

    g_i−δ_i−Δr_i = L_i−E_p δ_i(a).                                             (1)

A coherent value has zero expected miss under its own rule. The landing must then account for g_i−δ_i−Δr_i. For example g=4.84 and δ=−.01 require 4.85 less the change in immediate pay. With g=4.05 and δ=.38 that requirement is 3.67 less the pay change. These are illustrative combinations. A difference of medians need not be the median difference.

Suppose ω_i is a nondecreasing concave modulus of the value at the relevant pairs of landings using distance d. Then |L_i|≤ω_i(E_p d(Y_i,y_i)). Concavity is needed only for the bound in terms of mean distance. Without it, average the pointwise modulus. A local gradient at one endpoint need not bound a change through a contact.

For a more discriminating signed test, read a one-step mean landing f̂_i(a) at this lived place, without advancing it again. Let L̂_i replace Y_i by f̂_i and let Δr̂_i use the predicted mean pay with the actual r_i subtracted. Suppose the pay difference error is at most ε_i, the mean distance from Y_i to f̂_i is at most d_i, and the modulus holds between the predicted and real children. Then

    |E_p δ_i(a)| ≥ [|g_i−δ_i−Δr̂_i−L̂_i|−ε_i−ω_i(d_i)]₊.                         (2)

The same errors bound the discrepancy in the other direction. With a directional Lipschitz bound B_i(a) between the two children, the summed absolute errors in the lifts cost at most

    [Σ_i E_p B_i(a)²]^(1/2) [Σ_i E_p d(Y_i(a),f̂_i(a))²]^(1/2).

This is just Cauchy on the row and action measure. The landing error has to be priced in the directions and at the places that matter. A pooled variance explained for other places cannot supply either factor on these rows.

**What the belief average changes.** For a posterior over deterministic bodies θ and fixed p, the exact landing term is

    E_{θ,a}[V^θ_{h_i−1}(Y_i^θ(a))−V^θ_{h_i−1}(y_i)].

The forced y_i is common to the bodies. A uniform modulus for the body-specific values works. With just the current mean value V̄, there is an additional term E_{θ,a}[(V^θ−V̄)(Y_i^θ(a))]. One may equivalently use the value at the landing with the posterior written by that landing. If p itself learns, a valid modulus must cover the change in the sufficient state, including that memory.

The additional term can account for everything. For three turns let θ=±1 with equal chances. The old act lands at zero and a supplied alternative lands at θε. At the next state y, every command leads to z=θy/ε. Only the last turn pays, namely z. All old rows through zero agree. The mean second-turn value is zero at every fixed y. Even the mean alternative landing is zero. Yet the alternative returns one in either body. The physical model is known up to one bit and all immediate pay functions are known.

## 2. One endpoint range, and what must be earned before it

For any single consistent choice of the clock-indexed reads, including an approximate critic,

    Σ_i (g_i−δ_i) = V_h(s₀)−V_{h−n}(s_n)−Σ_i r_i.                              (3)

This follows by telescoping. A sum that uses the difference between V and Q at the child of each row instead of at its start omits the initial gap and may include a final one. The two sums have different endpoints.

For the true held value under the fixed body or the posterior mean of the held value, the lived misses vanish. Put G=Σ_i g_i. A second expansion of (3), this time using the definition of value from s₀, gives

    G = E_{θ,p} Σ_{i<n} (r_i^p−r_i)
        + E_{θ,p}[V^θ_{h−n}(S_n^p)−V^θ_{h−n}(s_n)].                          (4)

The first term is real pay forgone over n turns from the same start. The second costs at most **one** expected span at the common clock h−n, over the actual endpoint and the reference endpoints. At h=n it vanishes. Under a posterior, substituting an unconditioned mean value at S_n^p can lose the dependence in section 1. Equation (4) compares true quantities. It requires no model trajectory to check the necessary implications below.

For an approximate critic, the right side of (3) differs from that of (4) by just the error at s₀ less the error at s_n, with the relevant clocks. Thus evaluating the current rule from those same two places can grade a whole claimed sum. Observing its outcomes from the places where it happens to fall on its own need not do so.

Suppose all n observed places are down. Under p let τ count down turns up to first recovery, including the command that exits. If the mean gain over the corresponding observed pay is at most e per turn through that exit and at most B>e afterwards, then

    G ≤ span + n e + (B−e) E[(n−τ)₊].                                        (5)

An upper bound on the gain on each of the two events at each turn suffices. This form allows the crawl itself to pay better. A positive lower bound on the required number of recovered turns follows only where the right side without that improvement is too small.

**A sharp special case.** Let each down turn cost c>0, each up turn cost zero and recovered states remain up. Let U_k(s) be the expected number of up turns before the end. Then V_k=c(U_k−k). Substitution gives

    G/c = U_h(s₀)−U_{h−n}(s_n) ≤ U_h(s₀) = E[(h−τ)₊].                         (6)

For 1≤d≤h−1 and a down start,

    Pr(τ≤d) ≥ [G/c−(h−1−d)]₊/d.                                               (7)

On the event τ≤d the most up turns are h−1. Otherwise they are at most h−1−d. This proves (7). The conversion from a specified expected number of up turns to the probability is sharp by outcomes τ=1 and τ=d+1, or later for a zero lower bound. For the numerical illustration 959·4.84/5.99=774.885. With h≤1,000, a consistent claim would need at least about .776 probability of recovering before the end and .552 by 500 when that many turns remain. These are consequences of a supplied constant-cost example, not estimates of probabilities in the measured lives.

With re-entry, (6) still holds through the inequality for U defined as total up turns. The last equality and the implication about staying up need care. Total up turns are at most (h−τ)₊, so (7) still bounds the first exit. It does not bound the chance of ten consecutive up turns in the same way. In the first d future observations with no run of length k there must be at least ⌊d/k⌋ down turns. From a down start this permits as many as h−1−⌊d/k⌋ up turns in total. At h=1,000, d=500 and k=10, that is 949.

## 3. Reading progress at each future turn from the same fit

For a stationary continuation blind to remaining length, evaluate the same question at every clock. Write C_k for expected total number of down turns, with C₀=0. Then

    C_{j+1}(s)−C_j(s) = Pr_s(s_j down).                                        (8)

The command-conditional version is true too, with that command forced at time zero. This holds under a posterior mean by linearity. Every increment lies in [0,1]. For a count stopped at first exit it must also be nonincreasing. For a count including re-entry monotonicity need not hold. These are restrictions on an output, with no fitted parameters.

For a down-count critic let f_j be the right side of (8). Subtracting the two child prices and expanding the sum gives, in one body,

    Σ_i [C_{h_i−1}(y_i)−E_p C_{h_i−1}(Y_i)]
      = Σ_{j=0}^{h−2} Σ_{i : h_i≥j+2} [f_j(y_i)−E_p f_j(Y_i)].                  (9)

For a joint law integrate the whole identity over its posterior, keeping the dependence between the two quantities inside the expectation. The j=0 term is a difference in down occupancy on the very next turn. The remaining terms are what has to happen later. Under the constant-cost premise the left side times c is the sum of coherent stay gaps for the consecutive down commands. All these statements apply also when the body and held rule include observed progress variables. They require the same question at each clock, including how future memory will be handled.

**A bound using the actual feature sums.** The following concerns a supplied fixed linear head at each clock. It provides a necessary consistency check on that read. It is not an assumption that the true value must be in the head.

Let C_k(s)=ψ(s)′w_k and d_i=ψ(y_i)−E_pψ(Y_i). Set b_j=w_{j+1}−w_j and D_j=Σ_{i:h_i≥j+2}d_i. The left side of (9) is exactly Σ_j D_j′b_j. Contributions with opposing signs have already canceled in D_j. For any supplied reference distribution on features with covariance Σ, a probability read in [0,1] on that distribution has b_j′Σ b_j≤1/4. Thus whenever D_j is in the range of Σ,

    |D_j′b_j| ≤ ½ √(D_j′Σ⁺D_j).                                               (10)

The simple proof uses E f²≤E f for 0≤f≤1, then Cauchy in the covariance norm. Use of (10) on a posterior over bodies needs a single feature law that covers the dependence, or the bound separately within each body. A feature combination outside the measured range is not controlled by this particular norm.

There is also a version with **no landing read** for checking the critic's own claims. For a command-conditional count head φ(s,a)′w_k, put d_i=φ(s_i,a_i)−E_p φ(s_i,a), and D_j=Σ_{i:h_i≥j+1}d_i. The same identity and (10) now concern the directly claimed difference in total counts. This time the j=0 contribution must vanish for a count of the current pre-command state. The empirical covariance can be computed on just the observed commands. If D_j leaves its range or the bound is loose, there is no certification. The individual probability test (8) can still refute a read without any covariance calculation. In particular, if an increment exceeds the interval by b at a query, at least one of the two adjacent clock reads errs there by b/2 or more.

An intercept check applies even without a count. Adding a constant pay a to every turn of a fixed-length experiment must add exactly ka to every Q_k and leave all gaps unchanged. With fixed design and fixed linear solver, the response to that shift is the fit on unit pay. A penalized constant can violate this property. In a triangular least-squares fit, if X and Y both contain the same column of ones, the constant is unpenalized, and the step has a unique solution, induction gives the exact k at each clock for unit pay. Selection of regularization or features that changes with the outcome requires its own check.

## 4. Why an old walk can show no progress at all

Take three supplied states 0, ε, 2ε. At each down state the old act holds it there, and p advances by ε. State 2ε stays up. Pay is −c at the first two states, zero when up. Every old turn at zero lands at zero. The p command at each of those places would still be down on the next turn and would change no immediate pay. At all clocks k≥2, V_k(0)=−2c and V_k(ε)=−c. The gain from moving now is c for k≥3, since the child is priced at k−1. At k=2 both children still pay −c, so the last two gaps vanish. Over n≥2 turns to the end their sum is (n−2)c. Every value span is at most 2c. The landing distance can be arbitrarily small with the modulus increasing as c/ε. The lift equals c at every k≥3.

There is no contradiction. At each visited turn the old rule pays for delaying progress again. Under p the same cost is paid only through recovery on the second turn. Replacing the recovered state by a posture that still counts as down but earns c more gives the same gap with no exit possible. Therefore a bound involving a single span plus progress of the **old** trajectory, or only immediate crossings under p, is false. The relevant progress in (4) belongs to the held rule starting at the old place, and the improvement may occur without changing the down indicator.

[Finite arithmetic checks](AstraGapsAtLandingsChecks.mjs)
