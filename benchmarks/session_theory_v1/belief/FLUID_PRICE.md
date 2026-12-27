# The price the one objective implies when learning is smooth

Status: by hand, refereed (one formula and several statements corrected). A limit, not a bound: belief spread small, precision growing smoothly, places in
their steady range. No claim yet about the exact problem beyond the two orders it reproduces.

**Exact in one case.** For the scalar body with both numbers unknown, a fixed smooth prior and the start of life, 2H√(κn)
averaged over the prior is the exact leading term of the best excess over all policies as n grows
(proofs/AstraFluidLQ.md, refereed). Any policy that attains it must have bought nearly all that precision within a vanishing
share of the life. Everything else here is still a smooth-limit approximation. Two warnings from the same work: precision
alone can miss the value in mid-life, when the drift of the best act from past acts matters; and a value equal to this one
to leading order can make a greedy agent stay at act 0 for ever (B symmetric about 0), so being right to leading order
does not make the greedy step on it right.

## Setting

One direction of the body matters to the best act. p = precision held about it, h = turns left.
- Not knowing costs κH/p a turn (HOW_BELIEF_MOVES_THE_ACT.md; κ/p is the variance of the best act).
- Departing from the greedy act by an amount of energy E costs HE and adds E to p.
- Living greedily adds M a turn for nothing. M = 0 when steady living doesn't teach this direction.

The best remaining loss J(p,h) obeys

    min{ κH/p + M J_p − J_h ,  H + J_p } = 0,      J(p,0) = 0.

The first is zero where living greedily is best, the second where buying is.

## Solution

Both the cost of departing and what it teaches are linear in E, so the best plan never spreads it out: buy at once, then
live greedily. Hence

    J(p,h) = H · min over P ≥ p of [ (P − p) + κ ∫₀ʰ dτ/(P + Mτ) ],

and the precision worth buying up to solves P(P + Mh) = κh, so P² = κh when M = 0.

- M = 0: P = √(κh), and from p = 0 the loss is 2H√(κh): the √n of an act cost with two unknowns.
- M > 0, long life: P tends to κ/M, a fixed amount, and the loss is about H(κ/M) log(1 + Mh/P): the log n of bodies
  that ordinary living teaches.

Check at M = 0. Below P: J = H(2√(κh) − p), J_p = −H, and J_h = H√(κ/h) ≤ κH/p. Above: J = κHh/p, J_h = κH/p and
J_p = −κHh/p² ≥ −H. So the equation holds in both ranges. ∎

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

    J(Λ,h) = min over departures' energy D ⪰ 0 of  ½ tr[(−Q_aa) D] + ∫₀ʰ tr[ W (Λ + T(D) + Mτ)^(−1) ] dτ,

T(D) being what D teaches and W = ½ G_a'(−Q_aa)^(−1) G_a averaged over the places lived. For a fixed way of living, with W, T and M fixed and T linear, this is
convex, and buying at once stays best. T is linear only if g is linear in the act and departures of both signs cancel the
cross terms; one turn buys only one direction. 
In the vector body with both matrices unknown this solves in closed form (stated by Astra, derived again by the referee;
smooth limit, not a theorem on the exact body). H = −½Q_aa, X = the precision held about the directions steady living hides,
X̃ = H^½ X H^½, κ = tr(S F Σ Fᵀ S). The energy to buy is H^(−½) (√(κh) I − X̃)₊ H^(−½): fill only the directions of acts
that lie below the level √(κh), each up to it. From nothing held the loss is 2m√(κh): it grows with the number m of act
directions, not with the number of unknown weights except through κ. Each direction bought takes at least one turn.

When different ways of living need to know different things
(PRICE_IS_INFORMATION.md, point 4), W and M change with the way of living, and the minimum runs over those as well; that part is not convex.

## Checked against the real small body

Scalar x' = Ax + Bu + noise, loss x'² + .5u², prior square centred at (.55, .5), mean excess
(update_price/referee_fluid_price2.py; the rule minimises this turn's excess plus J after the write):

| side | turns | greedy | rule | J foretold |
|---|---|---|---|---|
| .2 | 10,000 | 8.5 | 8.5 | 7.4 |
| .8 | 100 | 2.8 | 3.3 | 4.3 |
| .8 | 1,000 | 18.6 | 24.7 | 23.6 |
| .8 | 10,000 | 178 ± 9 | 110 ± 4 | 105 |
| .8 | 100,000 | 1407 ± 139 | 396 ± 42 | 365 |

J foretells the rule's loss to about a tenth from 1,000 turns on the wide square. On the narrow one the belief starts
above P, and nothing is bought, as it should be. Greedy is better at 100 and 1,000 turns: greedy living taught it some of
what the rule paid for, which M = 0 leaves out. Buying half as much did as well; twice as much cost 27 to 50 percent more.
So the scale is supported, not a sharp best amount.

Choices the rule still needed: below P the value is exactly flat, so a tie had to be broken toward buying at once; p had to
mean the direction greedy rows don't teach; M was set to 0; the belief was a Gaussian matched to the clipped posterior.

**The flat price needs a tie rule; the frozen one doesn't.** Below P, J is exactly flat, and any fixed preference between
equal acts, however small, gives loss linear in n in the end (proofs/AstraGreedyFlat.md, refereed). So the table above must
not be read as √n growth. Charging instead what the rest of the life costs at the precision held after this write,
κh/p', as in HOW_BELIEF_MOVES_THE_ACT.md, isn't flat, needs no tie rule, and met 25.1, 120 ± 4 and 390 ± 22 at 1,000,
10,000 and 100,000 turns (update_price/referee_local.py). It reaches the exact leading cost when the prior is narrow about
a known body (proofs/AstraMatrixLocal.md, refereed). Its growth from a broad prior is not proved. Use this form.

## Not settled

Whether this value, used after each real write in the exact problem, is within a small constant of the best; early in life
when the spread is not small; lumps; a body with no noise, where p is not a count of rows.
