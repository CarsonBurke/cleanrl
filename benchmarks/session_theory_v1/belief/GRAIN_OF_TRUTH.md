# If the truth can be tested cheaply, a maximiser does nearly as well

(Astra; proofs below, checked by hand, main part refereed independently: every equation is right.) **What it is:** if some rule can test the truth at a bounded price, an agent that does at least as well as that rule under a belief giving the truth weight w loses at most ε + ((1 − w) C + δ)/w. **What it is not:** it supplies neither the test nor the maximiser. It converts the problem, it does not solve it.

A belief q over bodies gives weight w to the true law p: q = w p + (1 − w) r. p may itself be a prior, one body, or a small set of bodies. J_b(π) is the expected pay of a rule over the whole life under law b. Rules may depend on everything lived so far, so learning is part of the rule. V(b) = max over rules of J_b. The agent follows π_q, a rule with J_q(π_q) ≥ V(q) − δ.

## When trying has a bounded downside

Suppose some rule σ comes within ε of the best under the truth, J_p(σ) ≥ V(p) − ε, and gives up at most C against the agent's own rule if the truth is r instead: J_r(σ) ≥ J_r(π_q) − C. Then

    loss of the agent against the Bayes-optimal one, V(p) − J_p(π_q)  ≤  ε + (1 − w) C / w + δ / w.

*Proof.* J_q(π_q) ≥ J_q(σ) − δ. Both sides split as w J_p + (1 − w) J_r, so w [J_p(σ) − J_p(π_q)] ≤ (1 − w)[J_r(π_q) − J_r(σ)] + δ ≤ (1 − w) C + δ. Divide by w. ∎

The rule σ is only used in the proof. The agent does not look for it, and need not know p, C or w. It must be named beforehand for the bound to say anything: with σ = π_q afterwards it is trivially true. σ is typically "live as if p were true, and go back to π_q's way once the rows contradict p". C is then what is lost before one can tell, plus what cannot be won back. It can grow with life even if every act can be undone: where the try is noisy and the safe act shows nothing, the price over w was 3.1, 3.5, 5.9, 7.5 at 6, 11, 50, 200 turns.

**If w stays fixed and C, ε and δ do not grow with the length of life, neither does the loss.** No condition says that the agent's habit must show its errors. A blind habit is ruled out by the maximisation itself once life is long enough that w times the gain exceeds the cost of a try.

*Sharp example.* One place that always returns, T turns, a known safe act paying g, and an act that pays a > g under p and 0 under r. An agent that stays with the safe act must have w T (a − g) ≤ (1 − w) g + δ. Take δ = 0. With pay in [0, 1] its whole loss is at most T(1 − w)/[wT + 1 − w], below (1 − w)/w for every T.

## Maximising is more than is needed

(Astra; checked by hand, not yet refereed.) For any two rules π and σ, exactly,

    loss_p(π) = loss_p(σ) + [ (1 − w) (J_r(π) − J_r(σ)) + J_q(σ) − J_q(π) ] / w.

So δ need not be the shortfall against the best rule. **It is enough that the agent is at least as good under its own belief as one tester σ** (not necessary: it may lose to σ only where the truth is something else). Let σ live as the agent does up to some moment and only then differ. Up to that moment both have the same life, so the comparison is made at places the agent's own life reaches: its way of going on against σ's, both counted to the end of life with all later learning.

*Which errors are divided by w.* Let w_τ be the weight on the truth at that moment. If the agent wrongly prefers its own way by at most w_τ b, that costs at most the mean of b under the truth, with no division. A wrong level common to both ways cancels. An error about the truth's own component is not amplified. An error about how the two ways compare if the truth is something else is divided by w.

*What cannot be avoided.* One turn, a safe act paying 0 on both bodies, another paying 1 under p and 0 under r. An agent that rates both at 0 stays safe, foretells all its rows perfectly, is wrong by only w, and loses 1. **No test on the agent's own rows can find this.** The worth of σ's way is about acts not taken, and it has to come from something that ties them to acts taken. This is the same missing link as in `WHAT_IS_MISSING.md`, now with its size: it must be right to within about the weight the belief gives to the truth.

## When it has not

    w · loss under p + (1 − w) · loss under r  =  w V(p) + (1 − w) V(r) − V(q)        (δ = 0).

The right side is what q would pay to be told at birth which of the two holds. The proof is the definition of J_q. A little weight on the truth is not enough by itself: if the good act cannot be undone and is ruinous under r, staying safe is optimal for q, and the loss under p can be (1 − w) T.

## Tried on exact cases (referee; σ is the best rule under the truth, so ε = 0)

| case | turns | w | true loss | C | bound |
|---|---|---|---|---|---|
| blind habit: a try is good with chance .9, agent thinks .01 | 50 | .011 | 44.9 | 1 | 89 |
| same | 99 | .011 | 89.0 | 1 | 89 |
| same | 1,000 | .011 | 0 | 1 | 89 |
| safe act teaches half as much | 11 | .31 | .50 | 1.38 | 3.1 |
| same | 200 | .31 | .61 | 1.41 | 3.1 |
| fee for later learning | 4 | .1 | .22 | .03 | .27 |

In the second kind of case the earlier bound (`LOSS_FROM_BELIEF.md`) gave 6,795.

## C in a body that restarts

(Astra; checked by hand, not yet refereed.) Let every episode of H turns start afresh from the same law, given the one fixed body, with nothing about the body worn or changed across episodes. Pay per turn lies in a range of width Δ, life is T turns. The tester σ lives by a rule α that is within ε of the best under the truth, until some sign says the truth is something else. At the next restart it goes on as the agent π **from π's own birth memory**, for the turns that are left. Let L be the turns used up to that restart, L = T if no sign ever comes. Then

    loss_p(π)  ≤  ε + Δ E_p(T − L) + ((1 − w)/w) Δ E_r L + [ J_q(σ) − J_q(π) ] / w.

*Proof.* Under the truth σ falls short of α only after a false sign, by at most Δ(T − L). If the truth is something else, restarts are fresh, so the resumed life has exactly the law of the first T − L turns of π, however π learns. What σ lacks is π's last L turns, at most Δ L. ∎

So C is Δ times the expected time to find out, plus the rest of that episode. A fall that ruins the whole test episode is included. That the test may have spoilt what the learner knows is no objection either, since σ starts again from birth and loses only time. If each episode still in doubt has a chance of at least α₀ to disprove, E_r L is at most H/α₀. If some wrong bodies are never disproved, L is T there and the bound can be as large as life.

σ is a device of the proof. Nothing here is to be built into the agent.

## Many unknowns

Rough orders only: life pay 10⁶, w ≈ ρ^d for d unknowns known to a relative width ρ, a misfit costing a share ρ² of pay, C fixed. Best bound as a share of life pay:

| unknowns | C = 100 | C = 10,000 (an episode) |
|---|---|---|
| 1 | .4% | 8% |
| 5 | 13% | 48% |
| 10 | 34% | 72% |
| 100 | 92% | 99.6% |

It says something for a handful of unknowns and nothing for a network's weights taken one by one. The number of unknowns enters only through surprise: if the true bodies are drawn from a law with at most twice the agent's density, w is ½ in any dimension, and the promise is then an average over that law. **So the bound rewards a belief that already leans towards real bodies, not one that is open to everything.**

## What it says about the goal

- Four things together are enough: weight on the truth (w), a truth that can be told apart cheaply and tries that can be undone (C), a tester near the best (ε), and doing at least as well as it (δ).
- Good forecasts are not a separate condition because w already forces them: the KL of the life's rows is at most log(1/w). For an approximate agent they stay the main visible evidence about its belief.
- Trying new things comes out of maximising the full worth, with no bonus, noise or stage. But computing that worth is the exploration problem. The difficulty has moved into δ, it has not gone.
- Leaving out later learning or time left can make δ large. Every agent we have built leaves both out, and none has a known small δ. (It need not matter: where all acts teach alike and lead to places where that knowledge is worth the same, leaving out learning costs nothing.)

## What is open

- **δ over the whole life is divided by w.** For the bound to promise a loss below B, δ must be at most w(B − ε) − (1 − w)C. With 10 unknowns and C = 100 the table's 34% already assumes δ = 0; w is then about .002, and a δ of about 200 out of 10⁶ adds another 10% of life.
- If p is one body, the loss is against an agent that knows the body. If p is a neighbourhood or a prior, it is against the best learner and averaged over p; the share of p losing more than λ, against knowing the body, is at most (average loss + D)/λ, where D = E_p V(θ) − V(p) is what even the best learner under p loses for not knowing the body. No single body of a continuous belief is promised anything.
- In HalfCheetah a new episode starts every 1,000 turns, so C is about the pay of the episodes needed to find out. With 100 episodes and C of one episode the bound falls below half of life's pay only if w is above about 2%.
- q is the analyst's here. For a network the statement has content only once its actual behaviour is shown to match a named tester under a named belief.
