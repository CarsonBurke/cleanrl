# One actor is enough, and what a belief is worth has an equation of its own

Astra's results. Checked by hand by a second reader: section 2, section 3, and the first case of the threshold in section 1. The rest of section 1 is as reported, not checked.

## 1. The exact objective has no false top at rest (no body, theta ~ N(m, C), pay theta . a - |a|^2 / 2, noise v)
- m = 0, h turns left after this one, lam the largest eigenvalue of C, x = lam^2 / v, k_0 = 0, k_(j+1) = k_j + 1 / (1 - x k_j). If k_h exists and x k_h <= 1, standing still is the one best first act. If k_h
  exists and x k_h > 1, arbitrarily small acts along a leading direction are better.
- Once k has run off, which is usual in a long life, the gain of a small act e grows as |e| or |e|^(4/3), not |e|^2: a second derivative at rest is then the wrong thing to ask for.
- m with C m not 0: going a little beyond m always gains, to first order.
- At perfect symmetry no direction is preferred. Any first leaning chooses one; no lasting act noise is needed.

So the flat price at the actor's own act, for which a second actor was added, came from a critic that takes that act for granted. It isn't in the objective.

## 2. An equation for the worth of being less sure
b a belief over bodies, f a fixed number told by the body. Tilt b by 1 + e (f - b f). H_f(b) = half the second derivative in e of the best value V. For a held act and a row with new belief b+,
z = b+ f - b f, the row's chance under the tilt is 1 + e z times what it was, and b+ comes out tilted by e / (1 + e z) along the same f. For any g,

    d^2/de^2 [ (1 + e z) g(e / (1 + e z)) ] at 0  =  g''(0),

all first derivatives cancelling. Pay is linear in the tilt, so with the envelope theorem, at a smooth isolated best act,

    H_f(b) = 1/2 | (-Q_aa)^(-1/2) d/de Q_a |^2  +  E[ H_f(b+) ].

In words: being told f is worth how much the best act would shift for it now, plus the same from the next turn on. No discount; it ends with the life. For Gaussian b and f = u . theta:
H_f = u' C (V_mm / 2 - V_C) C u, the Omega of the price of a row.
- It is a property of the one V, not a term to add to it.
- It has the form of a value equation along the life being lived, so it could be learnt from lived rows. Nobody has to forecast which rows will come.
- It needs a credible write: the belief must predict its own rows. It fails where the best act jumps.

## 3. Climbing is enough for the bound
The rule of MANY_UNKNOWNS_BOUND.md keeps 10/3 with a local climb from a = m: on turns t < d, a stationary point without upward curvature along one direction no row has touched; later, any point not worse than m.
With y, b the act and mean times sqrt(c/v), P = C/c, T = 1 + y'Py, k^2 = h c^2 / v, q = y'Wy / T, 0 <= W <= k^2 P^2:
- along the untouched direction k^2 - q <= T, and q <= k^2 (1 - 1/T), hence T >= k;
- radially, score + |b|^2 = |y|^2 + q (1 - 2/T), |y|^2 >= T - 1. For T >= 2 this is >= T - 1 + (k^2 - T)(1 - 2/T) >= (k - 1)^2. For k <= T < 2 it is >= T - 1 + k^2 (1 - 1/T)(1 - 2/T), rising in T from (k - 1)^2.
That is what the proof there used of the best act.

## What one life can't show
Add to V any linear or quadratic function of w - w_t with its own size at each age: every value and every error along the lived life stays the same. So the worth of beliefs not held must come from the equation above
together with the write, never from lived values alone. And if the write is wrong the equation is wrong with it: two laws can agree on all rows lived and have opposite curvature.
