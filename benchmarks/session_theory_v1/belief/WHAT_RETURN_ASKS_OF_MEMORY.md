# What the final return asks of a memory

**Astra's result, by hand; every step rechecked and tested on 300 small exact problems, independent review pending.** The question is the user's: can one objective, high returns at the end, make an agent hold memories, update them and act along the way?

Let b be the belief that what was actually lived justifies, and c the memory the agent chooses to keep and act on. Choosing c does not change the body. Let v(c) be, for each possible body, the expected final return of the best continuation for c, its later learning included. V(b) is the best return possible from b. Then the return the agent will really receive for keeping c is

    R(b,c) = b . v(c) = V(c) + (b - c) . v(c),        L(b,c) = V(b) - R(b,c) >= 0.

**Return is an honest scorer of memory.** L is the Bregman divergence of V: no memory does better than the honest one, c = b. No separate goal of predicting well is needed for that. The score is the return received, R. The return promised, V(c), is a different thing and rewards a memory for flattering itself.

**It asks for honesty only where that matters.** L = 0 exactly when c leads to a continuation that is also best for b. A confidence no later choice depends on is not corrected, and costs nothing.

**The gradient points towards the truth.** Where V is smooth, dR/dc = V''(c)(b - c). It vanishes at the honest memory, and it also vanishes where V is flat in c. So a memory far from the truth can sit still on a flat piece of V.

**Later life repairs an earlier memory.** With b' and c- the exact updates of both on the same row, under the act c chooses,

    L_t(b,c) = (what that act loses now) + E_b L_{t+1}(b', c-).

If the write replaces c- by c+, the whole excess over the best life is

    L_0 + E sum_t [ L(b', c+) - L(b', c-) ],

one term a write, each already counting everything it changes later. A write may be worth making because it corrects a wrong memory: a term can be negative.

## What it doesn't settle

- R averages over the bodies b allows. One life in one body gives a single noisy sample of it, at the end. How an agent gets the credit of each write from one life is open.
- b is not in the agent's hands when its memory is only approximate. The gradient needs b - c, or something lived that stands for it.
- With a shared writer (one network for all writes) only the part of the gradient it can express is followed.
- The prior is taken as given. If it rules out what an untried act would bring, the honest memory does too, and return never objects.
