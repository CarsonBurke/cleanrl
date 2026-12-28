# What a prior must share between acts

**By hand (Astra), rechecked and tested exactly on small cases. A second reader reached the covariance form and the same conclusion on their own.** An agent that acts best under its belief q can lose in two ways. It expects too much of what it does, and its own path exposes that. Or it expects too little of something it hasn't tried, and nothing need expose that (`WHAT_RETURN_ASKS_OF_MEMORY.md`). This note asks what the belief must get right for the second loss to be small.

## The exact condition

Let b be the true prior over bodies and q the agent's. After history h let l(theta) be the likelihood of h at the acts really taken, m_b = b.l, m_q = q.l, and b_h, q_h the posteriors. For any way pi of living on, later learning included, let d_pi(theta) be its return minus that of the agent's own choice, and G_q(pi) = -q_h . d_pi >= 0 the margin by which the agent prefers its own. Then the loss of acting on q_h instead of b_h is exactly

    m_b L(b_h, q_h) = sup_pi { (b - q) . [ l d_pi ] - m_q G_q(pi) }.

It is Bayes' rule multiplied out; it says what matters, not how to compute it.

- The two priors need to agree only on the **joint** weight of having seen h *and* a later difference in pay, and only up to the margin. Forecasting each of the two well on its own is not enough.
- Errors common to all ways of living on cancel.

The same thing as a covariance. Let w = b/q be the true prior over the agent's (q > 0 wherever b > 0), E and Cov taken under q_h, and D_pi = d_pi the difference in return from the agent's own choice. Then

    L(b_h, q_h) = max_pi { Cov(w, D_pi) / E[w]  -  G_q(pi) }.

So an error w in the prior costs something only as far as it goes together with the *difference* between a life not led and the one led. The evidence of the life led grades E[w], not this covariance. Two priors that agree on every row law of the led life can still differ in it.

## One body can teach the link, if it is shared

One fixed body has a hidden coupling rho in [-1,1]. At each place there are two signs X and Y, each fair on its own, with E[XY | rho] = rho, independent between places given rho. X is seen before acting; an act a pays 2aY - a^2 and shows Y. The best act is a = X E[rho | h], and a belief that uses m instead loses exactly (m - E[rho | h])^2.

- Any number of X's and Y's from *different* places teaches nothing about rho.
- After n pairs, each from one place, using their mean product loses at most 1/n more than exact Bayes, whatever the prior on rho.
- A life that takes one act at every place shows the separate laws of X and of Y at most, never the tie, however long it is.
- If nothing is shared between places, no number of pairs elsewhere helps at a new one.
- An agent that starts sure that rho = 0 acts a = 0. Here it still sees Y, so it can learn. Where a = 0 shows nothing, it never would.

## What this says for a real body (a reading, not a result)

A noise-free body gives one landing for each place and act. The nearest thing to a pair is two rows close in place and different in act. What can be learnt from one life is then the *law tying such rows together*, shared over places: how far, and in which directions, one act's landing speaks for another's. In a Gaussian belief that is the kernel. A kernel with one set of lengths says the tie is the same everywhere. On HalfCheetah such a belief is about right on smooth turns and 3 to 13 times too sure on rough ones, so there the tie seems to depend on the place. The lives that never vary their acts contain no such pairs, which is why nothing about act slopes could be read from them.

## Open

- The rate for real pairs: near in place rather than at one place, and a tie that varies with a cue.
- Whether an agent acting on such a belief comes to vary its acts enough to have pairs, with no rule telling it to.
