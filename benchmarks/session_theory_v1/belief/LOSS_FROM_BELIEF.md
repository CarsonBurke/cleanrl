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

## When an error shows only later: each row is paid for once

(Astra; refereed.) Condition 2 can ask for the error to show in *any* later row, not in this one. P is the true law of the whole tape and Q the law the agent claims, Q being one coherent law of all rows, both under the same agent as it really lives and learns (same acts given the tape, coins included). H_t is the tape up to turn t.

**Condition 2'.** The error of the comparison is a difference between two forecasts of one thing the rest of the tape shows: for some function ψ_t of the later rows, named beforehand and of bounded swing, E_P[D(p_t) − D(q_t) | H_t] is at most E_P[ψ_t | H_t] − E_Q[ψ_t | H_t] + η_t d_t. η_t is the part that never shows.

At row j collect everything earlier turns still wait to learn from it: B_j(y) = E_Q[ Σ over t ≤ j of ψ_t | H_j, row j = y ], and let osc be its largest minus its smallest value. If E_P Σ osc(B_j)² ≤ G² E_P Σ d_t², then with condition 1

    pay below the Bayes-optimal agent  ≤  Σ E ε_t + [ G √(KL(P‖Q)/2) + ‖η‖ ]² / (2κ),      ‖η‖² = E_P Σ η_t².

*Why.* Going along the true tape, each forecast of ψ_t moves from E_Q[ψ_t | H_t] to ψ_t itself one row at a time. Swapping the sums, the whole visible error is exactly Σ_j E_P[(P_j − Q_j) B_j]. A row's share is at most √(KL_j/2) × osc(B_j) (Pinsker), then Cauchy over rows, then the worst d. ∎

G says how much one row can still tell about earlier turns. It is constant if the swing of ψ_t is in proportion to d_t and a row's news fades fast enough, and **it cannot be left out**: T turns, no news until a sign S = ±1 is shown at the end, when S Σa − Σa²/2 is paid. The agent believes S has mean 0, the truth is m. Then G² = 4T, KL is about m²/2, and the bound gives about T m²/2, the exact loss to leading order in m. One late bit can be worth a whole life.

*Where it is sharp and the earlier condition gave infinity.* In the fee case above, let a second yes/no row be shown even without the fee, and take ψ = ½ if the two rows agree, else 0. Then G = .5, κ = .06, KL = .0316: bound .0329, true loss .0325 (referee).

*What it measures against.* If p is a prior, the loss is against the best learner and averaged over that prior. If p is one body, it is against an agent told the body, and KL(P‖Q) can still be finite on a noisy body.

**Two prices for not knowing.** If the agent's claimed law gives the truth weight w, KL(P‖Q) ≤ log(1/w). So with ε = η = 0

    loss ≤ G² log(1/w) / (4κ).

With G and κ fixed, errors the agent's own later rows show are paid at log(1/w), which grows only in proportion to the number of unknowns. G need not stay fixed: it can grow with life or with the unknowns, as in the example above. An error they never show can cost (1 − w)/w times the price of a try, even for an exact maximiser with a cheap test, and most of a life where there is no cheap test (`GRAIN_OF_TRUTH.md`).

*Limits.* Condition 2' alone says little: wherever P and Q differ later on, some ψ_t can usually be scaled to fit. All the content is in G being small. The blind habit still fails: nothing about the untaken act is ever shown, so all of it is η. Condition 2' has not been shown for any body with real dynamics, and G is not known for HalfCheetah. ε still hides computing the worth.

## A ceiling on what leaving out later learning costs

(Astra; first statement checked by hand, not refereed.) Fix any bounded place worth h. For a body θ put R_θ(x, a) = E_θ[r + h(x')] − h(x). Let π be the rule that at every place takes the act with the highest mean of R under today's belief q. With N turns left, taking π(s) now and acting optimally afterwards loses at most

    (N − 1) × E_q[ sup over x, a of R_θ(x, a) − inf over x of R_θ(x, π(x)) ]  +  span h.

*Why.* Compare the Bayes walk with the walk of π held fixed, in the same body, and telescope h along both. At the first turn π is best on average. Every later pair of turns differs by at most that width, and the ends by span h.

The width has two parts: how far h is from solving the equation under the mean body, and how far bodies still possible under q differ from it. A level of pay common to all places and acts cancels. Only the second part shrinks as rows come in.

**The factor N is real.** With chance p one of M hidden acts pays 1, otherwise none does. Only at the first place can one pay ½ to be told which. Trying acts blindly earns at most p N(N+1)/(2M), being told earns p(N − 1) − ½. With M much larger than N the difference is close to p N, although every ordinary place looks the same.

So per turn of life, leaving out later learning costs at most about the width, and can cost a fixed share of it. It is surely harmless when the bodies still possible agree closely about pay everywhere, not merely on the lived path; it can be harmless otherwise. The supremum runs over places never visited, so for a net this is a way to think, not a number we can certify.

## A body without noise

(Astra; identity and example checked by hand.) A KL can be infinite after one wrong exact forecast, so measure the miss instead. Let the rows be exact linear readings y_t = A_t θ, the belief at birth Gaussian with mean m and covariance P, updated exactly, and A_t chosen in any way from earlier rows. Write the actual body as θ = m + P^½ v, e_t for the miss on row t and S_t for the variance the belief stated for it. Then on every single life

    Σ e_t' S_t† e_t  =  | projection of v on the directions read so far |²  ≤  |v|².

The misses of a whole life, measured in the belief's own stated uncertainty, have a fixed budget set at birth, however the agent steers. With condition 2 stated for misses (|D(p) − D(q)| ≤ L d |observed − predicted|) this bounds the cost of wrong forecasts over a life without any KL. The visibility condition remains.

Linearity is doing the work. With θ uniform on [0, 1], true θ = 0 and rows f(2ᵗθ − 1), f smooth, 0 up to 0 and 1 from ½ on, the exact belief foretells more than ¼ at every turn and sees 0 every time. The misses never end, because the reading grows ever more sensitive. Motion can do that.
