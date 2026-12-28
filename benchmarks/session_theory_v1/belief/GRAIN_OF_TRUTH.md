# Maximising the full worth under a belief that gives the truth some weight

(Astra; proofs complete below, checked by hand by the lead. Not machine-checked.)

A belief q over bodies gives weight w to the true law p: q = w p + (1 − w) r. p may itself be a prior, one body, or a small set of bodies. J_b(π) is the expected pay of a rule over the whole life under law b. Rules may depend on everything lived so far, so learning is part of the rule. V(b) = max over rules of J_b. The agent follows π_q, a rule with J_q(π_q) ≥ V(q) − δ.

## When trying has a bounded downside

Suppose some rule σ comes within ε of the best under the truth, J_p(σ) ≥ V(p) − ε, and gives up at most C against the agent's own rule if the truth is r instead: J_r(σ) ≥ J_r(π_q) − C. Then

    loss of the agent against the Bayes-optimal one, V(p) − J_p(π_q)  ≤  ε + (1 − w) C / w + δ / w.

*Proof.* J_q(π_q) ≥ J_q(σ) − δ. Both sides split as w J_p + (1 − w) J_r, so w [J_p(σ) − J_p(π_q)] ≤ (1 − w)[J_r(π_q) − J_r(σ)] + δ ≤ (1 − w) C + δ. Divide by w. ∎

The rule σ is only used in the proof. The agent does not look for it, and need not know p, C or w. σ is typically "live as if p were true, and go back to π_q's way once the rows contradict p". C is then what is lost before one can tell, plus what cannot be won back.

**If w stays fixed and C, ε and δ do not grow with the length of life, neither does the loss.** No condition says that the agent's habit must show its errors. A blind habit is ruled out by the maximisation itself.

*Sharp example.* One place that always returns, T turns, a known safe act paying g, and an act that pays a > g under p and 0 under r. An agent that stays with the safe act must have w T (a − g) ≤ (1 − w) g + δ. Take δ = 0. With pay in [0, 1] its whole loss is at most T(1 − w)/[wT + 1 − w], below (1 − w)/w for every T.

## Maximising is more than is needed

(Astra; checked by hand, not yet refereed.) For any two rules π and σ, exactly,

    loss_p(π) = loss_p(σ) + [ (1 − w) (J_r(π) − J_r(σ)) + J_q(σ) − J_q(π) ] / w.

So δ need not be the shortfall against the best rule. **The agent has to be at least as good under its own belief as one tester σ.** Let σ live as the agent does up to some moment and only then differ. Up to that moment both have the same life, so the comparison is made at places the agent's own life reaches: its way of going on against σ's, both counted to the end of life with all later learning.

*Which errors are divided by w.* Let w_τ be the weight on the truth at that moment. If the agent wrongly prefers its own way by at most w_τ b, that costs at most the mean of b under the truth, with no division. A wrong level common to both ways cancels. An error about the truth's own component is not amplified. An error about how the two ways compare if the truth is something else is divided by w.

*What cannot be avoided.* One turn, a safe act paying 0 on both bodies, another paying 1 under p and 0 under r. An agent that rates both at 0 stays safe, foretells all its rows perfectly, is wrong by only w, and loses 1. **No test on the agent's own rows can find this.** The worth of σ's way is about acts not taken, and it has to come from something that ties them to acts taken. This is the same missing link as in `WHAT_IS_MISSING.md`, now with its size: it must be right to within about the weight the belief gives to the truth.

## When it has not

    w · loss under p + (1 − w) · loss under r  =  w V(p) + (1 − w) V(r) − V(q)        (δ = 0).

The right side is what q would pay to be told at birth which of the two holds. The proof is the definition of J_q. A little weight on the truth is not enough by itself: if the good act cannot be undone and is ruinous under r, staying safe is optimal for q, and the loss under p can be (1 − w) T.

## What it says about the goal

- Three things carry an optimal-approximate agent: some weight on the truth (w), acts whose harm can be undone (C), and maximising a worth that contains the whole remaining life, learning included (δ). Good forecasts of the rows seen are not on the list. They enter through q being updated by Bayes' rule.
- Trying new things comes out of the maximisation. No bonus, noise or stage is added.
- An agent whose worth leaves out later learning or time left can have a large δ, and then the bound says nothing for it. Every agent we have built leaves both out. (It need not matter: with one place and a known body δ is zero.)

## What is open

- δ is divided by w. An approximate maximiser is only covered if it is accurate on the scale of w. This is the hard part.
- For a continuous belief take p as the bodies near the true one. w is then the weight of that neighbourhood and ε what its spread costs. In a body with many unknowns w can be tiny. The bound then holds on average over that neighbourhood. For the one true body θ add V(θ) − V(p) + J_p(π) − J_θ(π), which needs pay to change little between neighbouring bodies under the same rule. With exact continuous readings that can fail, since two close bodies are told apart and the rule reacts.
- In HalfCheetah a new episode starts every 1,000 turns, so a fall costs at most the rest of an episode. That suggests a C that does not grow with life for a rule that can be judged within a few episodes. Not proved. A network can also damage itself by what it learns from a try, and resets do not undo that.
- A network's update is not Bayes' rule, so q at birth does not fix what the agent does later. That gap sits in δ too.
