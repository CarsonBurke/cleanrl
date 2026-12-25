# What the lower bounds say

`Budget.plan_in_memory` bounds the return lost by planning inside a memory's model. These files ask whether the bound can be
improved, and which part of the prediction loss a given memory can never remove. Everything stated as proved is in the
Lean files; `./check.sh` compiles them and prints the axioms.

## The bound is the right one (`Tight.lean`)

Yes, in general. For every life length N there is a truth, a model and a return for which the loss comes within a factor
1 + 3e of the bound, constant included, for every tilt e up to 1/4 (`additive_tight`). The planner is the strict optimum of the
model, not the winner of a tie.

Long lives do not weaken it. Prediction loss can be spread evenly and thinly over all N steps, with a return in [0,1], and the
true loss is still at least one eighth of the square root of the total (`long_life_tight`). The constant is the same for every N.
We did not look for the best constant in this second family.

What does depend on the length is the spread c of the return. If the return is the average of N separate rewards, each hit by its
own coin, c is 1/(4N), and the loss is about the square root of K/(2N). Using only "the return is in [0,1]" would then
overstate it by a factor of about the square root of N. If one early choice is settled by all the evidence at the end, c is of order one
and the loss is of order the square root of K. So the relevant product is spread times accumulated loss.

In `additive_tight` the planner's prediction loss on its own data is exactly zero, while it loses N e. Low prediction loss on
the data an agent collects itself therefore certifies nothing about the agent it failed to become. The bound charges for the
loss on the comparison agent's data, and that charge is real.

Not covered: `additive_tight` makes only the comparison agent's term nonzero. We did not show that the sum of the two terms can be
approached when both are large.

## What a memory cannot avoid (`Forget.lean`)

The accumulated loss of any model that sees only the memory and the action is exactly the forgotten information plus the misfit
to the best such model (`budget_split`), and the minimum over models is the forgotten information, which is attained
(`forgotten_isLeast`). This is the full measure-theoretic statement, for standard Borel actions and observations, and it holds
even when the quantities are infinite. The memory's own space can be any measurable space.

The forgotten information is measured on one agent's data and given that agent's action. Both matter. The best model for one agent
need not be good for another, so a single model that must serve the planner and the comparison agent can have a higher
floor than either alone.

## Does forgetting force lost return? (`Relevant.lean`)

No. In `echo` the first observation is a fair coin and the second says whether the action matched it. The memory keeps nothing.

- Every agent that acts from the memory forgets exactly log 2 (`echo_forgets`).
- If the return is the first action, this costs nothing: with any model at all, the best agent in the model is best in
  truth (`echo_idle`).
- If the return is whether the second action matched, the expert earns 1 and every agent using the memory earns 1/2 (`echo_guess`).
- On the expert's data nothing at all is forgotten, because the expert's action reveals the coin (`echo_expert`). So the
  forgotten information of the comparison agent can be zero while the memory costs half the range.

So the forgotten information is neither sufficient for a loss nor, when measured on the expert's data only, a sign that there is none.

## The best possible for a memory

The exact answer is a difference of returns: the best true return over all agents, minus the best true return over agents
that act from the memory. In `echo` it is 0 for the first return and 1/2 for the second. No prediction loss equals it, since
prediction loss does not mention the return. This definition is ours to state, and the Lean files only evaluate the two
examples.

Prediction loss is a safe surrogate: driving it to zero for both agents drives the loss to zero. `plan_on_return` gives a sharper
one: the same bound with the error in the predicted law of the return alone, which is never larger than the
prediction loss (`return_kl_le`). It ignores forgotten information that the return does not depend on.

A practical target between the two is to predict the reward and the memory's own next state. We did not prove a bound for it. The
difficulty is that the comparison agent sees the whole history and cannot be run inside a model of the memory alone, so the
error would have to be controlled uniformly over histories and not only on average.
