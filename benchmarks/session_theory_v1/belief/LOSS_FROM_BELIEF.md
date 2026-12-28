# How much a wrong belief costs an agent that steers its own rows

(Astra; steps checked by hand by the lead. Not machine-checked. A sharper form and the noiseless case are in work.)

At a lived history let p be the true posterior over bodies and q the belief the agent acts on. Q(b, a) is the exact Bayes-adaptive worth of an act: pay now plus the best that can be had afterwards, all later learning included. a is the act taken, u the truly best one, d = |u − a|, and D(b) = Q(b, u) − Q(b, a). W maps a body to the law of the row that is seen when a is taken.

**Conditions**

1. *The agent acts well by its own belief, with a margin:* D(q) ≤ ε − κ d²/2.
2. *An error that matters shows up in the row:* for b between q and p and v = p − q, the change of D in the direction v is at most L d ‖Wv / √(Wb)‖.

**Then**

    true loss of the act, D(p)  ≤  ε + π² L² / (2κ) × H²,     H = ‖√(Wp) − √(Wq)‖,

and over the whole life

    pay below the Bayes-optimal agent  ≤  Σ E ε + π² L² / (2κ) × KL( law of the life's rows ‖ law the agent claimed for them ).

If q is updated by Bayes' rule from a wrong prior, that KL is at most the KL between the two priors. **It does not grow with the length of the life.**

**Why.** Go from q to p along b_s = (1−s)q + s p. By Cauchy ‖W(p−q)/√(W b_s)‖ ≤ H/√(s(1−s)), and ∫₀¹ ds/√(s(1−s)) = π. So D(p) ≤ ε − κd²/2 + π L H d, and the worst d gives the first line. H² is at most the KL of the next row, the KLs of successive rows add up to that of the life, and the losses D(p) add up to the loss against Bayes (`WHAT_IS_MISSING.md`, exact split, nothing erased).

## What it says

- Three things suffice together: maximise the worth that includes later learning (ε), hold a belief whose forecasts of the lived rows are good (KL), and have errors that matter be visible (condition 2).
- Forecasting the lived rows well is enough **only** given condition 2. A blind habit breaks it: a better act exists, the belief is wrong about it, and no row at the habit shows that. L is then infinite and the bound says nothing. This is the exact place where "an honest belief is enough" fails.
- The agent need not know which errors matter, or be right about the rest of the body.

## What it does not say

- It does not tell how to compute Q. All of that is in ε. Agents v1 to v6 do not even aim at this Q: theirs has no later learning and no time left in it, so their ε is not small.
- κ, L are not known for HalfCheetah. Curvature at the best act may be small, and contacts make kinks.
- In a body without noise the KL can be infinite after one wrong forecast. The bound with H stays finite per turn but then has no total over a life from this argument.
- Several separated good acts can break condition 1.
