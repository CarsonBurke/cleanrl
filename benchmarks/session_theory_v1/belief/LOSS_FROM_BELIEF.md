# A bound for belief errors that show in the current row

(Astra; steps checked by hand by the lead, then refereed independently. The inequality is right. Its conditions rarely hold with useful constants where the choice of act decides what is learnt, which is the case that matters here. So it is not yet a bound on the whole goal.)

At a lived history let p be the exact posterior over bodies given place, time left and the full tape, and q the belief the agent acts on (any function of the tape and fresh coins). Q(b, a) is the exact Bayes-adaptive worth of an act: pay now plus the best that can be had afterwards, all later learning included. a is the act taken, u the truly best one, d = |u − a|, and D(b) = Q(b, u) − Q(b, a), with u and a held fixed as b varies. W maps a body to the law of everything seen, pay included, when a is taken.

**Conditions**, at every lived history

1. *The agent acts well by its own belief, with a margin:* D(q) ≤ ε − κ d²/2.
2. *An error that matters shows in this row:* for almost every b between q and p, with v = p − q, the change of D in the direction v is at most L d ‖Wv / √(Wb)‖.

**Then**

    true loss of the act, D(p)  ≤  ε + π² L² / (2κ) × H²,     H = ‖√(Wp) − √(Wq)‖,

and with constants that may differ from turn to turn

    pay below the Bayes-optimal agent  ≤  Σ E[ ε_t + π² L_t² H_t² / (2κ_t) ].

With one κ and L for the whole life the second part is at most π² L² / (2κ) × KL(law of the rows ‖ law the agent claimed), E being over the true prior.

If q is updated by exact Bayes from a wrong prior with the right row laws, that KL is at most KL(true prior ‖ agent's prior), whatever the length of the life. This is an average over a prior that the agent's prior must cover. For one actual body and a continuous belief it is infinite. A network's approximate updates are not covered: their KL can grow every turn.

**Why.** Go from q to p along b_s = (1−s)q + s p. Q is convex in b, so D has a derivative almost everywhere and is its integral, kinks included. By Cauchy ‖W(p−q)/√(W b_s)‖ ≤ H/√(s(1−s)), and ∫₀¹ ds/√(s(1−s)) = π. So D(p) ≤ ε − κd²/2 + π L H d, and the worst d gives the first line. H² is at most the KL of the next row, these add up over the life, and the losses D(p) add up to the loss against Bayes (`WHAT_IS_MISSING.md`).

## When it says something (exact small cases, referee)

- **All acts teach the same: useful.** Place moves by act + θ + noise, θ = ±1, pay −x²/2. Bound 5.04 for every length of life. True loss .68 at 100 turns, against 32 for an agent that never updates.
- **Acts teach differently: mostly empty.** Two acts, the safe one teaching half as much, 11 turns: loss .50, bound 6,795, while the worst possible agent loses 10. With each turn's own constants the bound is 7.4. The safe one teaching 1/20 as much, 6 turns: 45 with each turn's own constants, against a worst case of 5.2.

## Two ways condition 2 fails

- **A blind habit.** The habit shows nothing about the better act. True chance that a risky act is good .9, agent's .01, 50 turns: the agent never tries, loses 44.9, and forecasts every row it sees perfectly.
- **An error that matters only through what later rows would teach.** No act is blind here. Every act shows a yes/no row with chance θ; a small fee keeps the right to collect θ later. Truth: θ is ¼ or ¾, equally likely. Agent: θ is ½ for certain. Both forecast this row perfectly, the agent skips the fee, and loses. One row shows only the mean of θ, while the worth of learning depends on its spread.

## What it says

- Acting well by one's own belief (ε), a margin (κ), forecasts of the lived rows that are good (H), and errors that matter being visible (L) are together enough.
- Good forecasts of the lived rows can fail to be enough when condition 2 fails, in either of the two ways above.
- Errors about parts of the body that the lived rows don't show, and that don't matter, cost nothing here. Visible but irrelevant errors are still charged.

## What it does not say

- How to compute Q. That is all in ε. Agents v1 to v6 do not aim at this Q: theirs has no later learning and no time left in it.
- What κ and L are for HalfCheetah. With a continuum of bodies and later learning, the referee expects L to be infinite in general; not proved.
