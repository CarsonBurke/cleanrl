# The Shadow-Price Ratio Rule: Upper and Lower Bounds

Self-contained definitions and proofs (by hand; not yet in Lean). Plain words, no LaTeX.

---

## 1. Setup and exact definitions

Consider a finite-horizon single-state Bayes-adaptive decision problem over horizon h >= 0 (an integer number of turns).

- **Worlds and prior.** Theta is a measurable space of unknown worlds, with prior probability measure b_0 in P(Theta).
- **Acts and pay.** A is a nonempty set of acts. Each world theta in Theta assigns an expected immediate pay q(theta, a) in R to each act a in A, with sup_{a in A} |q(theta, a)| integrable under every reachable belief.
- **Observations and Bayes update.** Each (theta, a) defines an observation distribution P_theta(dy | a) on a measurable space Y (which may include realized pay, noisy measurements, or separate probes). Given a belief b in P(Theta) and act a in A, the predictive law of the observation is P_b(dy | a) = integral P_theta(dy | a) b(d theta), and the exact Bayes posterior after observing y is b' = B(b, a, y) in P(Theta). By Bayes' rule, E_{y ~ P_b(.|a)}[ E_{theta ~ B(b, a, y)}[ f(theta) ] ] = E_{theta ~ b}[ f(theta) ] for every integrable f.
- **Belief-level pay and regret quantities.** For any belief b in P(Theta) and act a in A:
  - Mean pay of act a: Q_b(a) := E_{theta ~ b}[ q(theta, a) ].
  - Best expected pay under b (greedy pay): Q*_b := sup_{a in A} Q_b(a).
  - Omniscient expected pay under b: V_omni(b) := E_{theta ~ b}[ sup_{a in A} q(theta, a) ].
  - **Immediate ignorance cost (greedy per-turn regret):**
    e(b) := V_omni(b) - Q*_b.
    Clearly e(b) >= 0 (since sup_a q(theta, a) >= q(theta, a') for every a', so taking E_b and then sup_{a'} gives V_omni(b) >= Q*_b).
  - **Immediate departure cost:**
    c_0(b, a) := Q*_b - Q_b(a) >= 0.
  - **Total immediate regret of act a:**
    c(b, a) := E_{theta ~ b}[ sup_{a'} q(theta, a') - q(theta, a) ] = e(b) + c_0(b, a).
    Note explicitly that c(b, a) contains e(b) as an additive term, so c(b, a) >= e(b) >= 0 for every (b, a).
  - **Expected one-step drop in ignorance cost:**
    g(b, a) := e(b) - E_{y ~ P_b(.|a)}[ e(B(b, a, y)) ].

**Lemma 0 (Exact identity and bounds for g).**
For every belief b and act a:
  g(b, a) = E_{y ~ P_b(.|a)}[ Q*_{B(b, a, y)} ] - Q*_b,
and 0 <= g(b, a) <= e(b).

*Proof.* By Bayes' tower property, E_y[ V_omni(B(b, a, y)) ] = V_omni(b). Subtracting E_y[ Q*_{B(b, a, y)} ] from both sides gives E_y[ e(B(b, a, y)) ] = V_omni(b) - E_y[ Q*_{B(b, a, y)} ], hence g(b, a) = E_y[ Q*_{B(b, a, y)} ] - Q*_b. For every fixed act a', Q*_{b'} >= Q_{b'}(a'), so taking E_y gives E_y[ Q*_{b'} ] >= E_y[ Q_{b'}(a') ] = Q_b(a'); taking sup_{a'} gives E_y[ Q*_{b'} ] >= Q*_b, so g(b, a) >= 0. Since e(b') >= 0 everywhere, E_y[ e(b') ] >= 0, so g(b, a) <= e(b). QED.

- **Horizon regret and Bayes optimum.** For any history-dependent (possibly randomized) policy pi and integer horizon h >= 0:
  R_h(pi; b) := E^{pi}_b[ sum_{t=0}^{h-1} c(b_t, a_t) ],   R_0(pi; b) := 0.
  The Bayes-optimal regret is R*_h(b) := inf_{pi} R_h(pi; b), which satisfies R*_0(b) = 0 and
  R*_{m+1}(b) = inf_{a in A} { c(b, a) + E_{y ~ P_b(.|a)}[ R*_m(B(b, a, y)) ] }.

---

## 2. The shadow-price ratio and the rule pi_S

For any belief b in P(Theta), define the **shadow-price ratio** in [0, +inf] by:
  lambda*(b) := inf { c(b, a) / g(b, a) : a in A, g(b, a) > 0 },
with the convention inf(empty set) = +inf. Thus, whenever g(b, a) = 0 for all a in A, lambda*(b) = +inf.

**Remark (Range of lambda*).** Whenever e(b) > 0 and g(b, a) > 0, we have c(b, a) >= e(b) >= g(b, a) > 0, so c(b, a) / g(b, a) >= 1. Hence lambda*(b) lies in [1, +inf] whenever e(b) > 0.

**Definition of the Shadow-Price Rule pi_S.**
At belief b with h = m + 1 >= 1 turns remaining (so m >= 0 turns remain after this act):
1. Set the capped shadow price:
     lambda(m, b) := min( m, lambda*(b) )   in [0, m].
   (When m = 0, lambda(0, b) = 0. When g(b, a) = 0 for all a, lambda*(b) = +inf so lambda(m, b) = m.)
2. Choose an act a_S = a_S(m, b) attaining the infimum:
     inf_{a in A} [ c(b, a) - lambda(m, b) * g(b, a) ].
   (If exact attainment fails on a noncompact A, choose an eps-minimizer within eps > 0; this adds at most 2 h eps to the upper bound below.)

Note that when g(b, a) = 0 for all a, c(b, a) - m * 0 = c(b, a), so pi_S plays a greedy act. When e(b) > 0 and lambda*(b) <= m, any act with g(b, a) = 0 gives c(b, a) - lambda*(b) * 0 = c(b, a) >= e(b) > 0, whereas the infimum over A equals 0 (Lemma 1 below), so pi_S automatically selects an informative act with g(b, a_S) > 0.

**Lemma 1 (Exact score values of pi_S).**
Fix b with e(b) > 0 and integer m >= 0, and assume exact minimizers exist (for eps-minimizers, add +eps to each RHS):
1. If lambda*(b) <= m, then inf_{a in A} [ c(b, a) - lambda*(b) g(b, a) ] = 0, so c(b, a_S) = lambda*(b) * g(b, a_S).
2. If lambda*(b) > m, then:
   (a) c(b, a_S) - m * g(b, a_S) <= e(b), and
   (b) if lambda*(b) < +inf, also c(b, a_S) - m * g(b, a_S) <= (lambda*(b) - m) * e(b).

*Proof.*
(1) For every a with g(b, a) > 0, c(b, a)/g(b, a) >= lambda*(b), so c(b, a) - lambda*(b) g(b, a) >= 0; for g(b, a) = 0, c(b, a) >= e(b) > 0. Conversely, take a sequence a_n with g(b, a_n) > 0 and c(b, a_n)/g(b, a_n) -> lambda*(b). Then 0 <= c(b, a_n) - lambda*(b) g(b, a_n) = (c(b, a_n)/g(b, a_n) - lambda*(b)) * g(b, a_n) <= (c(b, a_n)/g(b, a_n) - lambda*(b)) * e(b) -> 0. Hence the infimum is 0, and any exact minimizer a_S satisfies c(b, a_S) = lambda*(b) g(b, a_S).
(2a) For a greedy act a_0 (c_0(b, a_0) = 0), c(b, a_0) = e(b) and g(b, a_0) >= 0, so c(b, a_S) - m g(b, a_S) <= c(b, a_0) - m g(b, a_0) <= e(b).
(2b) If m < lambda*(b) < +inf, take a sequence a_n with g(b, a_n) > 0 and c(b, a_n)/g(b, a_n) -> lambda*(b). Since g(b, a_n) <= e(b) and c(b, a_n)/g(b, a_n) - m > 0 for large n, c(b, a_S) - m g(b, a_S) <= (c(b, a_n)/g(b, a_n) - m) g(b, a_n) <= (c(b, a_n)/g(b, a_n) - m) e(b) -> (lambda*(b) - m) e(b). QED.

---

## 3. Theorem 1: Universal upper bound (no condition on the body)

**Theorem 1.** Let phi: (0, +inf) -> [1, +inf] be ANY non-increasing function such that at every belief b reachable from b_0 with e(b) > 0,
  lambda*(b) <= phi(e(b)).
For integer h >= 0 and real e >= 0, define the concave potential:
  Phi(h, e) := integral from 0 to e of min(h, phi(u)) du.
Then for every h >= 0 and every reachable belief b (assuming exact minimizers exist; else add 2 h eps):
  R_h(pi_S; b) <= Phi(h, e(b)).

*Proof.* By induction on h. For h = 0, both sides are 0. Assume R_m(pi_S; b') <= Phi(m, e(b')) for all reachable b', and fix a reachable b with h = m + 1 and e := e(b). If e = 0, then c(b, a_0) = 0 and E[e(b')] <= e = 0 implies e(b') = 0 a.s., so R_{m+1}(pi_S; b) = 0 = Phi(m + 1, 0). Assume e > 0.

Since u -> min(m, phi(u)) is non-increasing on (0, +inf), the function u -> Phi(m, u) is concave on [0, +inf), and min(m, phi(e)) lies between its right derivative min(m, phi(e+)) and left derivative min(m, phi(e-)) at e. Hence min(m, phi(e)) is a valid supergradient of Phi(m, .) at e: for every e' >= 0,
  Phi(m, e') <= Phi(m, e) + min(m, phi(e)) * (e' - e).
Taking expectation over y ~ P_b(. | a_S) and using E[e - e'] = g(b, a_S) gives:
  E[ Phi(m, e(b')) ] <= Phi(m, e) - min(m, phi(e)) * g(b, a_S).  (*)

Now verify c(b, a_S) + E[ Phi(m, e(b')) ] <= Phi(m + 1, e) in all three exhaustive cases:
- **Case 1: lambda*(b) <= m.** By Lemma 1(1), c(b, a_S) = lambda*(b) g(b, a_S). Since lambda*(b) <= m and lambda*(b) <= phi(e), we have lambda*(b) <= min(m, phi(e)). Adding c(b, a_S) to (*) gives:
  c(b, a_S) + E[ Phi(m, e(b')) ] <= Phi(m, e) + (lambda*(b) - min(m, phi(e))) * g(b, a_S) <= Phi(m, e) <= Phi(m + 1, e).
- **Case 2: lambda*(b) > m and phi(e) >= m + 1.** Then min(m, phi(e)) = m, and for every u in (0, e], phi(u) >= phi(e) >= m + 1, so min(m + 1, phi(u)) - min(m, phi(u)) = 1. Thus Phi(m + 1, e) - Phi(m, e) = e. By Lemma 1(2a), c(b, a_S) <= e + m g(b, a_S). Adding to (*):
  c(b, a_S) + E[ Phi(m, e(b')) ] <= Phi(m, e) + e = Phi(m + 1, e).
- **Case 3: m < lambda*(b) <= phi(e) < m + 1.** Then min(m, phi(e)) = m and lambda*(b) < +inf. For every u in (0, e], phi(u) >= phi(e) > m, so min(m + 1, phi(u)) - min(m, phi(u)) >= min(m + 1, phi(e)) - m = phi(e) - m >= lambda*(b) - m. Integrating over (0, e] gives Phi(m + 1, e) - Phi(m, e) >= (lambda*(b) - m) e. By Lemma 1(2b), c(b, a_S) - m g(b, a_S) <= (lambda*(b) - m) e. Adding to (*):
  c(b, a_S) + E[ Phi(m, e(b')) ] <= Phi(m, e) + (lambda*(b) - m) e <= Phi(m + 1, e).

By the induction hypothesis, R_{m+1}(pi_S; b) = c(b, a_S) + E[ R_m(pi_S; b') ] <= c(b, a_S) + E[ Phi(m, e(b')) ] <= Phi(m + 1, e). QED.

**Remark on XOR.** On the two-bit XOR body, g(b_0, a) = 0 for both probes, so lambda*(b_0) = +inf, forcing phi(e_0) = +inf. Theorem 1 then yields R_h(pi_S; b_0) <= h * e(b_0), which is true and vacuous (matching the greedy loss).

---

## 4. Theorem 2: Lower bound under the integral-jump condition, and constant-factor optimality

**Theorem 2 (Integral-jump lower bound).** Let psi: (0, +inf) -> [0, +inf] be non-increasing, and set
  Psi(h, e) := integral from 0 to e of min(h, psi(u)) du.
Suppose there exists K >= 1 such that for every reachable belief b, every act a in A, and every integer 0 <= m < h,
  (IJ)    Psi(m, e(b)) - E_{y ~ P_b(.|a)}[ Psi(m, e(B(b, a, y))) ]  <=  K * c(b, a).
Then for EVERY policy pi (hence for the Bayes-optimal policy):
  R*_h(b_0) >= (1 / (K + 1)) * Psi(h, e(b_0)).
Moreover, if (IJ) holds with departure cost c_0(b, a) in place of c(b, a):
  (IJ_0)  Psi(m, e(b)) - E_{y ~ P_b(.|a)}[ Psi(m, e(B(b, a, y))) ]  <=  K * c_0(b, a),
then R*_h(b_0) >= (1 / K) * Psi(h, e(b_0)).

*Proof.* Set L(j, b) := (1 / (K + 1)) * Psi(j, e(b)) for 0 <= j <= h. Base case j = 0: L(0, b) = 0 = R*_0(b). Assume L(m, b') <= R*_m(b') for all reachable b'. For any reachable b and any act a in A:
  Psi(m + 1, e(b)) - E[ Psi(m, e(b')) ]
    = [ Psi(m + 1, e(b)) - Psi(m, e(b)) ] + [ Psi(m, e(b)) - E[ Psi(m, e(b')) ] ].
Since 0 <= min(m + 1, psi(u)) - min(m, psi(u)) <= 1 for all u, the first bracket is at most e(b) <= c(b, a). By (IJ), the second bracket is at most K * c(b, a). Summing and dividing by K + 1 gives L(m + 1, b) <= c(b, a) + E[ L(m, b') ] <= c(b, a) + E[ R*_m(b') ]. Taking inf_{a in A} gives L(m + 1, b) <= R*_{m+1}(b).
For the sharper (IJ_0) case with K >= 1: the first bracket is at most e(b) <= K e(b), and the second is at most K c_0(b, a), so their sum is at most K (e(b) + c_0(b, a)) = K c(b, a); dividing by K gives the claim. QED.

**Corollary 3 (Constant-factor optimality of pi_S).**
Suppose there exist a non-increasing phi: (0, +inf) -> [1, +inf] and constants alpha >= 1, K >= 1 such that:
1. At every reachable b with e(b) > 0: lambda*(b) <= alpha * phi(e(b));
2. (IJ) holds for psi = phi with constant K.
Then for every horizon h >= 0:
  R_h(pi_S; b_0) <= alpha * (K + 1) * R*_h(b_0)    (or alpha * K * R*_h(b_0) under (IJ_0)).

*Proof.* For alpha >= 1 and any h >= 0, u > 0, min(h, alpha * phi(u)) <= alpha * min(h, phi(u)). Thus Theorem 1 gives R_h(pi_S; b_0) <= alpha * Phi(h, e(b_0)), while Theorem 2 gives R*_h(b_0) >= Phi(h, e(b_0)) / (K + 1) (or / K). QED.

---

## 5. Exact corollaries and checkability from the body's law alone

**Lead's question: Can (IJ) be checked from the body's law alone, or only by already knowing e everywhere?**

Honest answer: in full generality, verifying (IJ) directly requires knowing how e(b) evolves on reachable beliefs. However, there are three clean structural classes where (IJ) follows directly from the law's parameters without solving a DP:

1. **Additive Fisher information / Fluid LQ with separate paid probe (M >= 0): exact leading constant 1.000 (M = 0) and within factor 2 (M > 0, fixed M).**
   Let the act be a pair (guess, separate paid probe d), with e(P) = kappa / P, precision update P' = P + M + d^2 / v, and immediate cost c(d) = kappa/P + H d^2 (c_0(d) = H d^2). (Note: when the probe is a departure of the guess itself rather than a separate paid probe, this fluid equation is only a surrogate.) Set A := H v kappa.
   - *At M = 0:* Write x := d^2 / (v P) > 0. Then g(d) = (kappa/P) x / (1 + x) and c(d) = (kappa/P) + H v P x, so
       c(d) / g(d) = (1 + x)(1/x + (H v / kappa) P^2) = 1/x + 1 + (A / e^2) + (A / e^2) x.
     Minimizing over x > 0 at x* = e / sqrt(A) gives the exact shadow-price ratio:
       lambda*(P) = (1 + sqrt(A) / e)^2.
     For the lower envelope psi(u) := A / u^2, check (IJ_0) directly from the law for EVERY d >= 0 (arbitrarily large):
       Psi(m, e(P)) - Psi(m, e(P')) <= integral from e(P') to e(P) of (A / u^2) du = A (1/e(P') - 1/e(P)) = H v (P' - P) = H d^2 = c_0(d).
     Thus (IJ_0) holds with K = 1 directly from the additive Fisher update P' = P + d^2/v, with ZERO DP!
     Theorem 2 gives R*_h(P) >= Psi(h, e(P)) = 2 sqrt(A h) - H v P (for h >= A / e(P)^2), while Theorem 1 with phi(u) = (1 + sqrt(A)/u)^2 gives
       R_h(pi_S; P) <= 2 sqrt(A h) + O(log h),
     matching the exact leading constant 1.000 (numerically verified in /var/tmp/oab/neon/verify_theorem_bounds.py: UB/LB = 1.477 at T = 10, 1.284 at T = 100, 1.126 at T = 1,000, 1.051 at T = 10,000).
   - *At fixed M > 0:* P' = P + M + d^2/v. For d = 0, c(0)/g(0) = (P + M)/M = 1 + kappa/(M e), so lambda*(P) <= phi(e) := min((1 + sqrt(A)/e)^2, 1 + kappa/(M e)). For the lower envelope psi(u) := min(A/u^2, kappa/(M u)), changing variables u = kappa/q gives
       Psi(m, e(P)) - Psi(m, e(P')) <= integral from P to P' of min(H v, kappa/(M q)) dq.
     Splitting [P, P'] = [P, P + M] union [P + M, P + M + d^2/v]: the first integral is at most M * (kappa/(M P)) = e(P), and the second is at most (d^2/v) * (H v) = H d^2. Summing gives (IJ) with K = 1 directly from the law!
     Theorem 2 then gives R*_h(P) >= (1/2) Psi(h, e(P)) (note: constant 1 without 1/2 is FALSE at P = M m, where Psi = kappa/M while R* = (kappa/M) log 2 = 0.693 kappa/M), and Theorem 1 gives R_h(pi_S; P) <= Phi(h, e(P)), proving R_h(pi_S) / R*_h <= 2 + o(1) as h -> inf for any FIXED M > 0 (not uniform in M; verified at M = 0.2 in verify_theorem_bounds.py: max(IJ)/c <= 0.9995, UB/LB = 2.193 at T = 10,000).

2. **Constant-ratio / single-reveal laws (e.g., Sharp Tie, revealing probe): upper bound factor 2.**
   Whenever psi(u) = psi_0 is constant on (0, e_0], Psi(m, e) - E[Psi(m, e')] = min(m, psi_0) * g(b, a) <= psi_0 * g(b, a), so (IJ) reduces identically to the one-step ratio lower bound c(b, a) >= (psi_0 / K) g(b, a) -- no integral over jumps is needed.
   *Sharp Tie (rho in {-1, +1}, any prior p in (0, 1)):* With m = 2p - 1 and e = 1 - m^2, action size r in (0, 1] has c(r) = 1 - 2|m|r + r^2 and g(r) = r e. Minimizing c(r)/g(r) = (1/r - 2|m| + r)/e gives r* = 1 and exact shadow-price ratio
     lambda*(b) = (2 - 2|m|) / (1 - m^2) = 2 / (1 + |m|)   in [1, 2]   for EVERY prior p in (0, 1).
   Taking constant phi = 2 in Theorem 1 gives R_h(pi_S; b) <= min(h, 2) * e(b). Meanwhile every policy loses at least e(b) on its first turn (c(b, a) >= e(b)), so R*_h(b) >= e(b) for every h >= 1. Hence R_h(pi_S; b) <= 2 * R*_h(b) for EVERY prior on {-1, +1} and EVERY h >= 1 (valid upper bound of 2, not tight: worst true ratio found by referee is 1.008).

3. **Bounded-jump subadditive laws (general law condition): factor M alpha + 1.**
   If a body has (i) a non-increasing envelope phi(e)/alpha <= lambda*(b) <= phi(e), and (ii) bounded step-wise curvature jump E[ phi(e') (e - e')_+ ] <= M * phi(e) * g(b, a) (no single act leaps across a wall of phi by more than factor M in expectation), then Theorem 1 directly gives R_h(pi_S) <= Phi(h, e_0) (no extra alpha factor), while:
     Phi(m, e) - E[Phi(m, e')] <= E[ min(m, phi(e')) (e - e')_+ ] <= M * min(m, phi(e)) * g(b, a) <= M * alpha * c(b, a),
   so (IJ) holds with K = M * alpha and Theorem 2 gives R*_h >= Phi(h, e_0) / (M alpha + 1), proving R_h(pi_S) <= (M alpha + 1) R*_h.

4. **Honest limitations of Theorems 1-2:**
   - *XOR / complementary probes:* lambda* = +inf on single acts, so Theorem 1 gives only the trivial bound h e_0.
   - *Hidden Ledge (AstraLedge):* Here lambda*(w) ~ 1/w, so Theorem 1 only certifies O(log h) (true, since it linearizes the concave potential at e), whereas exact grid DP at N = 1,000 gives 4.851 vs 4.704 (1.03x of exact grid DP; note the leading asymptotic formula (3/2) log_2(ln 1000) is 4.182, and exact continuous MC gives 4.874, 5.605, 6.254 at T = 1k, 10k, 100k, i.e., 1.17x-1.18x of (3/2) log_2(ln T)). Proving the tight O(log log h) bound for pi_S on the ledge requires keeping the concavity Jensen bonus (see companion note /var/tmp/oab/neon/shadow_ratio_extensions.md).
   - *Multi-state MDPs / HalfCheetah:* Theorems 1-2 cover single-state repeated decision problems (or rule-space optimization where an "act" is a rule direction). Using state-local e(s, b) directly fails on multi-state MDPs (referee counterexample: walking through a zero-ignorance door looks like learning and loses h); extending cleanly requires a joint state-belief meter W(s, b) satisfying (A) c - m g <= W and (B) inf c/g <= phi(W).
