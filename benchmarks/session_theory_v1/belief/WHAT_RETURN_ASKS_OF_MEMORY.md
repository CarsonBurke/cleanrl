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

## What one lived row can say (Astra; the reading of it is mine; review pending)

Finite set of bodies, c interior. For the act just issued let A(y, body) be the chance of row y, pay included, q = Ac the memory's own forecast, and s_y the gradient of log q_y in c along the simplex. Let I = E_c[s s^T]. Then for every b

    E_b s = I (b - c).

So a statistic of the row whose mean is M(b - c) for every b exists exactly when M ignores every direction the row can't read (ker I inside ker M). The one of least covariance at b = c is M I^+ s_y. If M asks for more, that part can't be got from this row by any rule.

**When plain surprise is enough.** An earlier version said that plain surprise has honest resting points wherever one row can teach what return wants. That is false (Astra): hidden bit, b = P(theta = 1), act a in [-1/2, 1/2], landing and pay y = 4(theta - 1/2)a^3 - 3a^4. The best act is a = b - 1/2 and V(b) = (b - 1/2)^4. The memory c = 1/2 chooses a = 0, which reveals nothing, and there I = V'' = 0. Neither surprise nor the gradient of return moves it, yet it loses (b - 1/2)^4. It rests at a wrong place because its own choice hides the evidence.

What does hold keeps the row law A of the act really issued fixed along the whole segment c_t = c + t(b - c):

- If Ab = Ac, nothing in the row can tell b from c, and return is indifferent exactly when (b - c)^T V''(c_t)(b - c) = 0 all along the segment (V twice differentiable; at a switch of act count the finite jump).
- Let I_A be the Fisher information of the row, and suppose alpha I_A <= V'' <= beta I_A along the segment. Then

      alpha KL(Ab || Ac) <= L(b,c) <= beta KL(Ab || Ac).

  A limited writer fitted by plain surprise then loses at most beta/alpha times what the best writer of its class loses, and at most (beta - alpha) times its smallest mean KL more than it. This is on a common set of rows and says nothing about acts never seen.

The exact Bayes write from c is Cov(c) s_y: the same score with another gain. What a memory holds should move by that write. What has to be *learnt* is the likelihood and prior behind it, over many rows.

These are statements about averages at a comparable situation. One life visits each memory once, so they apply to it only through a likelihood shared between rows.

## An intermediate score

For a fixed potential Phi with Phi(end) = 0, pay so far + Phi(c_k) telescopes: over a whole life it is received return minus Phi(c_0), whatever Phi is. If the sum is cut short and closed with the memory's *own* value, it can be flattered.

- *No learning left does not make it safe* (Astra). Hidden fair theta in {0,1}, act a = c now, pay -(a - theta)^2 much later. After the act nothing can be changed, so nothing is left to learn or decide. Claiming c = 1 raises the memory's own score by 1/4 and lowers the return received by 1/4.
- *Coherence and good forecasts do not either.* First show a fair coin unrelated to theta. A memory that holds "the coin is theta" averages to its old value and forecasts the coin perfectly. It claims 0 where the honest value is -1/4, and receives -1/2.

What is wrong in the second case is the *link* from what is seen now to what is met later. Only later outcomes or the prior can grade a link. The cut score is honest if it is closed with the value under the correct posterior, V(b_k): its mean is then R(b,c) + E L(b_k, c_k). If also E L_k <= rho L_0 with rho < 1, the honest memory leads by at least (1 - rho) L_0.

## What it doesn't settle

- R averages over the bodies b allows. One life in one body gives a single noisy sample of it, at the end. How an agent gets the credit of each write from one life is open.
- b is not in the agent's hands when its memory is only approximate. The gradient needs b - c, or something lived that stands for it.
- With a shared writer (one network for all writes) only the part of the gradient it can express is followed.
- The prior is taken as given. If it rules out what an untried act would bring, the honest memory does too, and return never objects.
