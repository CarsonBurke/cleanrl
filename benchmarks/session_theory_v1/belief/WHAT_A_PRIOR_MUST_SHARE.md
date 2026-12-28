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
- An agent that expects rho = 0 but isn't sure takes a = 0 on the last turn. Here it still sees Y, so it learns. Where a = 0 shows nothing, it has to depart to learn (`UNUSUAL_ACTS_EMERGE.md`). An agent *sure* that rho = 0 never learns, whatever it sees.

## What this says for a real body (a reading, not a result)

A noise-free body gives one landing for each place and act. The nearest thing to a pair is two rows close in place and different in act. What can be learnt from one life is then the *law tying such rows together*, shared over places: how far, and in which directions, one act's landing speaks for another's. In a Gaussian belief that is the kernel. A kernel with one set of lengths says the tie is the same everywhere. On HalfCheetah such a belief is about right on smooth turns and 3 to 13 times too sure on rough ones, so there the tie seems to depend on the place. The lives that never vary their acts contain no such pairs, which is why nothing about act slopes could be read from them.

## How fast one life teaches the tie (check by a second reader pending)

Take the landing's law as K = theta_x K_x + theta_a K_a, a part due to place and a part due to act, with known shapes.

- **Information on log theta_a is (1/2) sum lambda_i^2**, where lambda_i in [0,1] is the act's share of each independent direction of the data. So its standard error is at least sqrt(2/n).
- **On a habit a = pi(x) it is unreadable**, for any n: only the law along the habit shows. A kernel with one length per input can seem to read it there. That comes from the assumed form, not from the data.
- **Just off the habit, information per row grows as the fourth power of the spread s**, until the act moves the landing about as much as the unexplained change of place does. After that it is limited by how many distinct slopes are met, not by rows.
- **On real rows with act spread .1** (first varied life, assumed lengths) one global tie strength is read to .04 to .08 in log at 4,000 rows; extrapolated, .025 to .05 at 10,000. This takes the form to be right, and a wrong place law can pass for act variance.
- **A tie that varies with the place** in a cue of d dimensions is read to about (2/(n share^2))^(1/(2+d)). For 10,000 independent pairs that is .09 for one dimension, .17 for two, and .75 for 23, which says nothing. For 23 weights on known features it is .14. With only 300 independent places these become .30, .40, .87 and .78.

So one life can teach a tie that depends on the place **only if it depends through something simple**: a cue of one or two dimensions, or few weights on features already known. Finding the cue costs extra.

**What an error costs.** For one act with smooth pay, a tie strength wrong by eps in log loses at most about .15 eps^2 of what knowing the act's effect would be worth. A told variance a third of the true one loses at most .125 of it, a thirteenth .43. Being too wide by 13 can lose 2.6 times it. This is for a single choice: if too small a variance stops a trial that would have paid, the loss grows with the life left.

## Being unsure how large effects can be

*(Astra. The example is checked exactly in `bamdp/scale_check.py`; the network law is in `proofs/AstraRareWeights.md`. Both reviewed.)*

**A belief needs more than right means and covariances at birth:** its covariance must also change with the answers. A linear body has weights G, X, P, Q: G standard normal, the others N(0, S) with one shared, unknown S, whose mean is under 1 but which may exceed 1. A first act s shows G + sX and costs s^2. A second act u shows P + uQ, costs u^2 a use, and tells how to earn from Q over H uses. The first act changes *no* mean of P or Q and is uncorrelated with both. Yet a large answer says effects are large in this body, so the second trial becomes worth making. With M the held mean of S after the first answer, that trial is worth max(sqrt M - 1, 0)^2 a use, and the first act is worth

    -s^2 + H E[ max(sqrt M - 1, 0)^2 ],

which is positive for long enough lives. A Gaussian belief with exactly the same means and covariances says -s^2 and never tries. For S = .5 or 4 (chance .07), s = 1 pays from 135 uses and s = .2 from 152,000. With two possible scales the gain near s = 0 is smaller than any power of s, so no slope at the habit shows it. That depends on the law of S: under the Student law below with 2 < alpha < 4 it goes about as s^(alpha - 2) and beats the cost s^2, but only if pay is unbounded. With bounded pay and a smooth later life it is again less than s^2 (`proofs/AstraHiddenScale.md`).

**A law for one body that carries this.** Take an ordinary network, sum_j v_j tanh(w_j . (state, act, 1)), and let each neuron's incoming vector w_j be Gaussian with *its own unknown scale*. That is a Student law on ordinary weights. Suppose the life so far has shown the part p_j of w_j along the inputs it visited. Then the unseen part of w_j, the effect of acts not yet varied, has variance in proportion to (alpha tau^2 + |p_j|^2), its sign still unknown, and it matters where p_j . x is near 0, where that neuron switches. So a sharp change seen along the habit foretells *where* untried acts may matter a lot. With one fixed scale for all neurons the "where" remains and the "a lot" is lost. Nothing about joints or contacts is put in. What *is* put in is that the parts of a neuron's weights share a scale. One life with a fixed number of neurons can never settle such a law of scales fully. The units of state against act, and that one scale covers all of a neuron's weights, are choices; they carry the whole transfer.

**When it matters.** Once rows vary the act at a neuron's switch, they teach its act weights directly and the transfer fades, after about 1/s^2 times as many rows at that switch for act spread s off a straight habit. On our varied lives the rows would teach act weights about as fast as state weights, helped by the actor's own curved and changing acts. So it should matter there only for sharp neurons that few rows have reached, and for neurons not yet used.

**Easy ways to lose it in practice.** One global scale, or one scale per weight, removes the transfer. A Gauss-Newton posterior at the mode is certain that unused neurons do nothing, which removes the rare strong effects: they must keep their prior law. Linearising a sharp neuron over a finite act is wrong by large factors either way.

## Open

- The rate for real pairs: near in place rather than at one place, and a tie that varies with a cue.
- Whether an agent acting on such a belief comes to vary its acts enough to have pairs, with no rule telling it to.
