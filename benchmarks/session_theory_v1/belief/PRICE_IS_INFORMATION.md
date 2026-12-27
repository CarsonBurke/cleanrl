# What not knowing the body costs: what the life teaches, plus how far it strays

Status: the identity is proved here by hand and passed an independent referee, who corrected the consequences below. The value in the last section is a proposal, not a theorem.

## Setting

A fixed unknown body b has prior p. Turn t: the agent sees x_t, does any a_t, and then
x_{t+1} = f_b(x_t, a_t) + √v Z, with fresh Z ~ N(0, I). The loss over a told agent is |f_b(x_t,a_t) − g_t(x_t)|²,
where g_t is KNOWN and is where a told agent would send the place, whatever the body.
Example: loss |x_{t+1}|², f_b = x + b a with b invertible, g = 0.

The strong assumption: every body in the prior can be made to move in the same best way. It rules out act costs,
bounded acts, and momentum that a single act can't cancel.

## Identity

For every policy, however it uses its past and its own coins, and every number of turns n:

    expected excess = 2v [ I(b ; life) + KL(life as the agent foresees it ‖ a told life) ].

"Life as the agent foresees it" is the life's law with b averaged over the prior. "A told life" uses the same rule for
acts, with each x_{t+1} drawn from N(g_t(x_t), v I).

Proof. Call the told-life law Q. The rule for acts given the past is the same under Q and under P_b, so it cancels, and
the chain rule gives KL(P_b ‖ Q) = Σ_t E_b |f_b(x_t,a_t) − g_t(x_t)|² / (2v). Q does not depend on b. Averaging over the
prior, E_b KL(P_b ‖ Q) = I(b ; life) + KL(E_b P_b ‖ Q). ∎

The same split holds turn by turn, conditional on the past: excess now = 2v [ information now + stray now ].

## What follows

"Excess" is the stated sum. It is the regret against a told agent only when the true loss has that form.

1. Accounting: each nat learnt about the body comes with exactly 2v of excess that same turn, besides stray. This does not
   say learning is worthless, since learning now can cut later stray. Unknown sign, x = 0, v = 1, two turns: the greedy
   act 0 costs 3.000, act −0.5 costs 2.907.
2. When the foreseen mean next place is the told one and the spread U of the foreseen means is small, stray is
   O(E|U|⁴/v²) and information about E|U|²/(2v): nearly all the excess is information. (An exactly matching foreseen
   law would force every body to move alike, so nothing would be learnt or paid.)
3. For a gain in [1,2], the act of least immediate excess is within Cv of the best policy for every life length
   (proofs/AstraContinuousGain.md). The identity alone does not give this: with an unknown sign, waiting k turns before
   a first probe learns the same total and costs more by order k²v.
4. It is FALSE that exploring on purpose is worth more than O(v) only where straying can go on without teaching (my
   conjecture, broken by Astra; checked by hand). Two unknowns θ₁, θ₂ ~ N(0,1), noise 1, a free shift a, a free
   z in [0,1]: x' = x − a + diag(√(1+3z), √(1−z)) θ + Z, loss |x'|². With posterior variances C₁, C₂ the excess of a
   turn is (1+3z)C₁ + (1−z)C₂. Greedy keeps z = 0 and pays 2 log n in all. One turn at z = 1 costs 4 against 2; from
   then on greedy itself keeps z = 1 and pays log n. Stray is bounded in total along both lives, and every act teaches
   in proportion to its stray. Exploring pays here because it changes which part of the body the agent will ever need to
   know. Greedy still loses only a factor 2 here.
5. For every policy, excess ≥ 2v I(b ; its own life). The right side depends on the policy, so this is no floor for all.

## Where it stops: a told life that differs between bodies

Known results for linear bodies with quadratic losses mark the edge (cited from memory, not rechecked here):

- No act cost, moves that can be cancelled (minimum-variance control, Lai and Wei): excess grows like log n. This is the
  setting above, where the price is information and ordinary living teaches enough.
- An act cost with both the place and act matrices unknown (Simchowitz and Foster 2020, "Naive exploration is optimal for online LQR"):
  excess grows like √n, for every method on the hard bodies. A steady rule a = Kx makes the act a function of the
  place, so its rows can't separate what the place did from what the act did. Straying goes on without teaching, and
  exploring on purpose is needed, with an energy per turn that falls like 1/√t.

HalfCheetah charges for acts and can't cancel its moves, so if anything it belongs with the second kind. The logdet
price below would then be too small: it counts what a told-like life teaches, not the directions that life never teaches.

## A value from the belief alone (proposal)

Let the belief over move weights be Gaussian with precision Λ, and let M be the precision one turn of a told-like life
adds (sensitivities of the move to the weights, over v). The information left in n such turns is
½ [logdet(Λ + nM) − logdet Λ], so the price of not knowing is about

    2v × that = v [ logdet(Λ + nM) − logdet Λ ],

plus the stray of the next act. Read after the real write (Λ becomes Λ + this turn's precision) it values learning with
the rate 2v set by the loss, not chosen.

It fails if M is held at the rate the life has shown so far: in the example of point 4 it stays at z = 0 for ever. M has to
be what the life after this write will teach, not what the life before it taught.
It leaves out all stray after the next act. The count must include what the next act itself teaches: for the gain case nM
alone is low by v log[(1+(N+s)σ²)/(1+Nσ²)] with s = x²/v, without limit in s. n and M still have to be supplied, and
the loss must weigh errors as the inverse of the noise covariance.

Other known ways it can fail: (a) a belief with separate lumps, such as an unknown sign, where the wrong lump is dear and rare,
and the price needs an extra log(1/p) or grows with n; (b) M depends on the policy, which depends on the belief; (c) a told
life that differs between bodies; (d) a precision that isn't honest, as ours isn't late in life.
