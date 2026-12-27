# With two or more unknowns, pricing the next row by how one's rows have come so far is within 10/3 of Bayes-optimal

Astra's argument, written out and checked line by line by hand; not in Lean.

## Setting
theta ~ N(0, c I) in d >= 2 dimensions. At t = 0..N-1 an act a_t in R^d, chosen from the past, pays theta . a - |a|^2 / 2 and shows theta . a + noise of variance v.
m_t, C_t: posterior mean and covariance. h = N-1-t. Z = E sum |a_t - theta|^2 is twice the regret to an agent told theta. Z*: its least value over all adaptive agents.

**The rule.** a_t is any global maximiser of  -|a - m|^2 / 2 + a' Om a / (v + a' C a),  Om = (1/2) sum over the h turns left of C C_s-like terms with later rows forecast as
F = the mean of the past rows a a' / v. All the proof uses of it: M = 2 Om obeys 0 <= M <= h C^2, with equality on directions no row has touched. (C and F commute here. F = 0
gives M = h C^2 and is covered too. A forecast from a window of recent rows generally doesn't commute, and isn't covered.)

**Claim.** Z(rule) <= (d/(d-1) + 2d/(d+1)) Z* <= (10/3) Z*  for N >= d, and 2 Z* for N < d.

Write g(x) = (sqrt(x c) - sqrt(v/c))_+^2,  B = N c - g(N).

## Upper bound
1. E |a_t - theta|^2 = E (tr C_t + l_t), l = |a - m|^2. One row lowers the trace by D = |C a|^2 / (v + a' C a). Summed by parts:  Z = N d c - E sum (h D - l).
2. a' M a / (v + a' C a) <= h D, and the act m scores >= 0, so h D - l >= max over x of [x' M x / (v + x' C x) - |x - m|^2] >= 0 at every turn.
3. For t < d some unit e is normal to all rows: C e = c e, M e = h c^2 e, m . e = 0. The acts x = s e give, at the best s, h D - l >= g(h) - |m|^2. And E |m_t|^2 <= t c, as C_t
   has lost at most t directions.
4. g rises by at most c per turn, so g(N-1-t) >= g(N) - (t+1) c. Summing t < d:  Z <= N d c - d g(N) + c d(d+1)/2 + c d(d-1)/2 = d B + d^2 c.

## Floors, every agent
- tr C_t >= (d-t) c, so Z* >= d(d+1) c / 2.
- Take the whole history. For a unit e normal to m_N, E[(e . (a_t - theta))^2 | history] = (e . a_t)^2 + e' C_N e. With A = sum (e . a_t)^2, e' C_N e >= 1 / (1/c + A/v). So the sum over
  turns is at least min over A >= 0 of A + N / (1/c + A/v) = B. There are d-1 such directions:  Z* >= (d-1) B.

Dividing the parts: d B / ((d-1) B) + d^2 c / (d(d+1) c / 2). For N < d use step 2 and tr C_t >= (d-t) c: Z <= N d c <= 2 Z*.

## What it says and doesn't
- The factor tends to d/(d-1) as N grows with d held. With many unknowns the forecast of later rows hardly matters (``update_price/many_unknowns.py`` measures the same).
  With one unknown it does: there F = 0 or the wrong F can cost a growing factor, and only the settled rate has a bound (SETTLED_BOUND.md).
- It is about global maximisers. A climber may stop on a lower hill.
- Not covered: acts with limits, unequal starting uncertainty, features that move, a body.
