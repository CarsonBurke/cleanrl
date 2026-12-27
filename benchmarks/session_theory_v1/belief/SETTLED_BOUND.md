# A settled price of learning is within a constant factor of the Bayes-optimal agent

Astra's argument, written out. Status: attacked by a separate reader, whose repairs are marked; its core is in Lean (`bamdp/BamdpSettled.lean`, `settled_le_twenty`). Taken there as named hypotheses, by hand here: `second_moment`, `settled_cost`, `other_cost`, the variance recursion, measurability. The noise is Gaussian.

## Setting
theta ~ N(m0, c). At t = 0..N-1 an act a_t in R is chosen from the past, pays theta a - a^2/2 (plus noise, variance v) and shows a reading of theta with precision
a^2/v. m_t, C_t: posterior mean and variance. h = N-1-t turns are left after this one. Z = sum (a_t - theta)^2 is twice the regret to an agent told theta.

**The rule.** Take sign(m) as positive. Given a rate F, Om(F) = h / (2 p (p + h F)), p = 1/C, is the worth of information if each later row brings F, and the frozen
score is -(m-a)^2/2 + a^2 Om/(v + a^2 C). The settled act a* >= m is the best act for F = a*^2/v.

[Repair: it exists, is unique, and the first order condition finds the global best.] With r(a) = h C^2/(v (1+z)^2 (1+hz)), z = C a^2/v, the condition is a - m = a r(a). It has a
root in [m, m + sqrt C], since a r(a) <= C/a <= sqrt C once a >= sqrt C; for m = 0 take r(a) = 1 if h C^2 > v and a = 0 otherwise. For a root a > 0 and any real b,
2 (score(a) - score(b)) = (a-b)^2 [m/a + (a-m)(a+b)^2 C/(a (v + b^2 C))] >= 0, so a root is a best act. r falls strictly and 1 - m/a does not, so there is one root.
For m = 0, h C^2 > v, a = 0 also solves the stationarity equation but is not a best act.

**Claim.** E Z(settled) <= 20 inf E Z over all adaptive agents, for every N >= 1, v, c > 0, m0.

## Ruler
f_t(theta) = v / (v/c + t theta^2 + sqrt(2 v t)),  S = sum_{t=1}^{N-1} E f_t.

## Lower bound, every agent
v/C_t = v/c + sum_{i<t} a_i^2 <= (1+eta)(v/c + t theta^2 + Z/eta) (Young). So f_t - (1+eta) C_t <= [sqrt(v/(2t)) - eta v/Z]_+, and summing the decreasing right side by its
integral from 0 gives Z/(2 eta). [Repair: at Z = 0 the bracket has no meaning; use the bound with every Z' > Z and let Z' fall to Z.] With E sum_t C_t <= E Z and C_0 = c, eta = 3/4:   S <= (29/12) E Z - (7/4) c.

## Upper bound, the settled rule
z = C a^2/v, alpha = (a-m)/a. The first order condition at settlement: 0 <= alpha <= 1 and C/(1+z)^2 = alpha (a^2 + v/(h C)). (a = 0: alpha = h C^2/v <= 1; h = 0: a = m.)
Hence (a-m)^2 <= C, and since m^2 + alpha a^2 <= a^2 and C - C/(1+z)^2 <= 2 (C_t - C_{t+1}):

    M_t := m_t^2 + C_t <= a_t^2 + v/(h C_t) + 2 (C_t - C_{t+1}).                                                                                  (E)

For t >= 1: B_t = v/c + sum_{i<t} M_i, H_t = sum_{i<t} 1/(N-1-i). Then t C_t <= B_t <= (1+H_t) v/C_t + 2 (c - C_t).
G_t = v/(B_t + sqrt(2 v t)). M_i = E[theta^2 | past of i], so by Jensen E G_t <= E f_t.
[Repair: the pasts differ with i, so Jensen is used twice. With b = v/c + sqrt(2vt), 1/(b + sum_{i<t} M_i) <= (1/t) sum_{i<t} 1/(b + t M_i), and for each i, given its own past,
1/(b + t M_i) <= E[1/(b + t theta^2) | past of i]. Nothing is asked of how the M_i depend on each other.]
g = [1 - 2(c-C_t)/B_t]_+, R = B_t C_t/v, A = 1 + H_t: gR <= A, g sqrt(R) <= sqrt(A), C_t/G_t <= R + sqrt(2R), so g C_t <= K_t G_t, K_t = A + sqrt(2A).
For L > 1: C_t <= L K_t G_t + C_t phi(B_t + C_t), phi(x) = min(1, [1 - L + 2 L c/x]_+). The intervals [B_t, B_t + C_t] do not overlap (increments M_t >= C_t) and start at c or above
[repair, the reason: t >= 1 and M_0 >= C_0 = c, so B_t >= v/c + c; v/c alone need not reach c],
so these charges add to at most int_c^inf phi = 2 L c log(L/(L-1)) - c. The mean of H_t over t = 1..N-1 is 1; K_t rises and E f_t falls with t, so the mean K_t <= 4 applies
[repair, the reasons: K is concave in H, and Chebyshev's sum inequality; in H_t, i < t <= N-1, so no term divides by zero; for N = 1 the sums are empty]:

    E Z <= 2 sum_t E C_t <= 8 L S + 4 L c log(L/(L-1)).

L = 31/30 and the lower bound: ratio <= 899/45 < 20, the c terms cancelling since log 31 < 3.5.

## Beside it
- m = 0: (1+z)^2 (1 + h z) = h C^2/v, a positive act only above the threshold. Loss from m0 = 0 has order c + min(N c, v^(3/4) N^(1/4)/sqrt(c)).
- Several unknowns, equal uncertainty, m = 0: no single settled act exists, since turning the act at fixed length always raises the frozen score. A settled SPREAD of acts exists.
- Not covered: a body, a critic that is learnt, acts with limits, a net.
