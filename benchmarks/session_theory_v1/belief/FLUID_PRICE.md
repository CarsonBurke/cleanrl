# The price the one objective implies when learning is smooth

Status: by hand, by me; not refereed. A limit, not a bound: belief spread small, precision growing smoothly, places in
their steady range. No claim yet about the exact problem beyond the two orders it reproduces.

## Setting

One direction of the body matters to the best act. p = precision held about it, h = turns left.
- Not knowing costs κH/p a turn (HOW_BELIEF_MOVES_THE_ACT.md; κ/p is the variance of the best act).
- Departing from the greedy act by an amount of energy E costs HE and adds E to p.
- Living greedily adds M a turn for nothing. M = 0 when steady living doesn't teach this direction.

The best remaining loss J(p,h) obeys

    J_h = κH/p + M J_p + min over E ≥ 0 of E (H + J_p),      J(p,0) = 0.

## Solution

Both the cost of departing and what it teaches are linear in E, so the best plan never spreads it out: buy at once, then
live greedily. Hence

    J(p,h) = H · min over P ≥ p of [ (P − p) + κ ∫₀ʰ dτ/(P + Mτ) ],

and the precision worth buying up to solves P(P + Mh) = κMh, or P² = κh when M = 0.

- M = 0: P = √(κh), and from p = 0 the loss is 2H√(κh): the √n of an act cost with two unknowns.
- M > 0, long life: P tends to κ, a fixed amount, and the loss is about H(κ/M) log(1 + Mh/P): the log n of bodies
  that ordinary living teaches.

Check at M = 0. Below P: J = H(2√(κh) − p), J_p = −H, and J_h = H√(κ/h) ≤ κH/p. Above: J = κHh/p, J_h = κH/p and
J_p = −κHh/p² ≥ −H. Both sides of the equation hold. ∎

## What it says

1. Explore early, in proportion to the life left, then stop. I had asked for one value from which departures² fall like
   1/√t. That was wrong when the turns left are known: the 1/√t rule costs at best 2√2·H√(κh), √2 times this. It
   is the shape suited to a life whose length is not known.
2. Whether a body is a √n or a log n body is not a kind to be told in advance. It is the size of M.
3. No constant is chosen: κ and H come from the critic and the belief, M from what greedy living teaches, h from the life.
4. Below P the value is exactly indifferent to how the buying is split. What this limit leaves out decides the split:
   a row at a place far larger than those seen teaches less per unit of cost, and big departures leave the range where
   the second-order cost is right.

## Many directions (proposal)

    J(Λ,h) = min over departures' energy D ⪰ 0 of  ½ tr[(−Q_aa) D] + h tr[ W (Λ + what D teaches)^(−1) ],

W = ½ G_a'(−Q_aa)^(−1) G_a averaged over the places lived. For a fixed way of living this is a convex problem, since the
inverse is convex and what D teaches is linear in D. When different ways of living need to know different things
(PRICE_IS_INFORMATION.md, point 4), W and M change with the way of living, and the minimum runs over those as well.

## Not settled

Whether this value, used after each real write in the exact problem, is within a small constant of the best; early in life
when the spread is not small; lumps; a body with no noise, where p is not a count of rows.
