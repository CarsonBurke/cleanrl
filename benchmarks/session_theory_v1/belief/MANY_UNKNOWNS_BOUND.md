# With two or more unknowns, pricing the next row by how one's rows have come so far is within 10/3 of Bayes-optimal

Astra's argument, written out and checked line by line by hand; not in Lean.

## Setting
theta ~ N(0, c I) in d >= 2 dimensions. At t = 0..N-1 an act a_t in R^d, chosen from the past, pays theta . a - |a|^2 / 2 and shows theta . a + independent Gaussian noise
of variance v (the pay as seen is that reading less the known cost; no noiseless pay is shown).
m_t, C_t: posterior mean and covariance. h = N-1-t. Z = E sum |a_t - theta|^2 is twice the regret to an agent told theta. Z*: its least value over all adaptive agents.

**The rule.** a_t is any global maximiser of  -|a - m|^2 / 2 + a' Om a / (v + a' C a),  2 Om = M = integral over s from 0 to h of (C^-1 + s F)^-2,
F = the mean of the past rows a a' / v, nought before the first. All the proof uses of it: M = 2 Om obeys 0 <= M <= h C^2, with equality on directions no row has touched. (C and F commute here. F = 0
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
- With d, c, v held and N growing, upper bound over floor tends to d/(d-1). With many unknowns the forecast of later rows hardly matters (``update_price/many_unknowns.py`` measures the same).
  With one unknown it does: F = 0 loses a growing factor there, by its first act alone; the settled rate has a bound (SETTLED_BOUND.md).
- It is about global maximisers. A climber may stop on a lower hill.
- Not covered: acts with limits, unequal starting uncertainty, features that move, a body.

## Holding an act, and learning late (Astra's, checked by hand)
The two cost different powers of d.
- **Held:** every act is repeated k times (k divides N). This is the same problem with N/k turns, noise v/k and regret times k, so the 10/3 holds against the best agent that must hold. Its floor
  from rank becomes k d(d+1) c / 2; the other is unchanged. As v -> 0 the floors from rank are reached in the limit, so with N >= k d holding costs (k-1) d(d+1) c / 2 more. With d >= N
  and v -> 0 the best expected pay is c N (N-1) / 4 for fresh acts and c N (N/k - 1) / 4 for held ones: about k times less.
- **Late:** act t pays and is read L turns on, with other acts chosen meanwhile. How sure one will be once the pending rows are read is known already, so price with
  Cbar^-1 = I/c + sum over ALL acts issued of a a' / v, m from what was read, h the acts that can still use the answer. Then Z = N d c - E sum (h D - l) again, the upper bound and the floor
  from rank both grow by L d c, and the ratio stays <= 10/3 (N >= d + L; else 2).
- An agent that learns once an episode learns late, and its net can still act differently from place to place. So neither is exactly its case.
