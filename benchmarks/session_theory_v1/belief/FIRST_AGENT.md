# The first agent: two independent drafts, compared

*Later design: [ONE_AGENT.md](ONE_AGENT.md).*

**A design under discussion, not a result. Nothing is built.** Astra and I each wrote a page without seeing the other's. The belief we have is honest on HalfCheetah between acts far apart, and too sure between close ones (THEORY.md, moves_box).

## Where both agree

- The return to the end of the one life is the only objective. No bonus, noise, schedule or sampled body.
- One learnt model of the body holds the belief: ordinary network weights, with an unknown scale for each neuron, and a mean and covariance written by each row as evidence.
- One critic and one actor, both reading that belief, learnt from real rows only. Later learning is inside the return, because the next turn is read with the next belief.
- A critic that knows only the lived path can't tell apart bodies that agree on it. So the worth of an untried act has to come through the belief.

## Where they differ

| | Astra | Lead |
|---|---|---|
| Critic reads | the mean weights and a learnt projection B P B^T of the whole covariance | the told next move and its spread *for this act at this place*, and the few numbers of the scale posterior |
| Actor | exact maximum of a Q quadratic in the act, over the whole act box | climbs Q in the act |
| Memory | k directions kept, those the critic reads kept first | readout exact, incoming weights rewritten now and then |

## What I take from each

- **Reading: local.** One life gives a single path of the mean weights and of B P B^T. A function of them can't be learnt from one path, whatever its form. The spread for an act at a place differs over thousands of places and acts within the same life, which is the coverage the transfer theorem needs. The price is that it can't show what a row would teach about other places. No bound is known for that loss. Astra's repair: with P the weights' covariance, A the row's slope in the weights and B a learnt map to the weight directions return depends on, read T = B P A^T as well. T R^+ T^T, with R = A P A^T, is what this row would remove from the uncertainty that matters elsewhere. So two landings equally unsure here can be told apart by what they teach.
- **Actor: the maximum over the whole box** (Astra). It is exact for a quadratic in the act and also finds far acts. That is lost if act-dependent spreads go into a network Q; the belief's numbers must enter through coefficients that are themselves polynomial in the act. A quadratic Q can't show two separate good acts.
- **What learning adds to an act can be compared exactly over the whole box, in one simple case** (Astra). Let the landing be one number Y = (c + A a) . theta with theta Gaussian of covariance P, let one later quantity L . theta matter with quadratic pay, and let present pay f be concave quadratic. Then the best act solves

      max over a of  f(a) + [L^T P (c + A a)]^2 / [(c + A a)^T P (c + A a)]
        =  max over lam, a of  f(a) + 2 lam L^T P (c + A a) - lam^2 (c + A a)^T P (c + A a).

  For each lam the act is an ordinary concave problem over the box, so one number is searched, whatever the count of actuators. lam is the gain with which the later act will use the answer, not a setting. Several landings or later quantities make lam a matrix, and then no such shortcut is known.
- **Memory: keep first what the critic reads** (Astra). What is dropped must go from the *mean* as well as from the covariance: put the mean back to its birth value in the dropped directions. Widening alone is inconsistent. Example: read theta_1 and theta_2 exactly, then forget only that theta_2 is known. A later reading of theta_2 + theta_3 moves the exactly right theta_2 by theta_3/2. Done properly, what the critic reads now survives exactly if its directions are kept. If its reading later changes by dB, what is lost is dB times the dropped part. The choice of what to keep depends on answers already seen, so this is not a proof that the shortened belief stays honest.

- **Keeping what the critic reads is not enough** (Astra; checked in `bamdp/transfer_memory_check.py`). Let P grow to P + D with B D = 0, so today's reading is untouched. A row A with noise V teaches the reading Delta = T R^-1 T^T, with T = B P A^T, R = A P A^T + V and gain K = T R^-1. After forgetting, T is the same but R is larger, and

      0 <= Delta - Delta_after <= K A D A^T K^T.

  So, while the reading B stays as it is, this forgetting can only make a row look *less* worth reading. If X is unknown and Z known, the row X + M Z teaches all of X. Forget Z and it teaches 1/(1 + M^2) of it. In random cases that kept only B, half the lesson was hidden (median). Keeping the directions K A as well, at most rank(B) more for each row, keeps the lesson, the gain and the updated mean exactly, if the mean is reset only along directions neither B nor K A reads. For several rows, compute each K A at the belief held when that row arrives, or stack the rows; taken each alone, the joint lesson can fall from 1 to .18. If B itself changes, none of this holds in general, and forgetting can then make a row look *more* worth reading (.36 remembered, .90 forgotten, with X unsure, Z known, row X + 3Z and B turned to .6X + .8Z). Which rows will matter later is not known in advance, so this is a repair for named rows, not a bound for a life.

## The failure to look for first

Over a life the spread falls while skill rises. A critic reading the spread may learn "unsure means poor" and turn the agent away from trying. Both designs have this. Turns left as an input does not cure it, and neither does comparing acts at the same place and age, as I first proposed.

**An exact case of the wrong sign** (Astra; simulated in `bamdp/unsure_sign_check.py`). Whether an earlier event taught the agent something useful, K = 1 or 0, also shaped a cue it now acts on: a is uniform on [0,1] and P(K = 1 | a) = 3/4 - a/2. The row Y = G + a theta teaches theta, and the last act uses both. For every history the act is worth 2K + a^2/(1 + a^2), which rises with a. But the mean return given place, act, spread and age is 3/2 - a + a^2/(1 + a^2), which falls throughout. A critic that sees only those would prefer a = 0 by .5 where a = 1 is better by .5. The reason is general: acts were chosen by a history the critic can't see, and that history has a worth of its own.

**A comparison that gets it right: the row's own surprise.** Once the act is chosen, how far the row falls from its forecast is chance under an honest belief, so it can't be tied to anything earlier. With z the miss in units of its foretold spread,

    E[ (z^2 - 1) G / 2 | history, act ]  =  a^2 / (1 + a^2),

G being the later return: exactly the worth of the reading. In words: does more return follow rows that surprised more? For a row of o numbers use (|z|^2 - o)/2. Two conditions:

- the forecast's spread must be honest, or the multiplier no longer averages to zero;
- in a moving body a surprising landing is also another *place*. The curve of the value over places enters the same average and has to be told apart from learning.

**One life is too short to learn from it** (check-gain; `/var/tmp/oab/bodyproof/unsure/referee`). The multiplier has variance o/2 = 8.5 for 17 numbers. Without a discount the error of the life's average is about 2 sd of the one-step value error *however long the life*, and splitting by act is worse. In a moving body the average also mixes learning with place, and misses the fall in P. It can serve as a rare audit. It can't teach a critic.

**A form that protects one act, and no more.** (Refereed by check-rotation; an earlier version of this passage claimed too much.) Let the critic be a best over acts of a mean over the belief,

    V(s, b) = max over d of E_b[ g(s, d, theta) ].

Let d be the act chosen under the old belief and b' the belief after a row. Then E_b'[g(s, d, theta)] <= V(s, b') at every place and row, for any g, since d is one of the acts in the max. So at the place reached, choosing again is never judged worse than keeping the old choice, with whatever follows scored by the same g.

It covers the whole later life in two cases only: d is a whole plan and g its return in body theta; or every later value is an exact Bellman step under the exactly updated belief, ending in a best of means whose g doesn't read the belief. **A fitted later value that reads the belief can bring the wrong sign back.** Example: a right bet pays 1/2 and the later value is 1 when unsure, 0 when sure. The inequality holds everywhere and the critic still prefers not to learn.

*It has not been shown to work from one life.* In the example above (`bamdp/best_of_means_check.py`) this form gives +.39 where the truth is +.50, and critics free in the act or in the belief after the row give -.50 when fitted exactly. But there g was fitted **with the true theta shown to it**. With the belief's mean in its place and d equal to that mean, d theta and d^2 are the same column and g can't be found. The price of the act by itself has to come from pay seen at once, or from chance in the act.

*It can be worse than a free critic.* It can't see harm even where its own g makes the later act harmful. Let theta = +-1 be fair, a first act tried half the time reveal it, and the later pay be u d theta + 2K with K hidden:

| Case | Best of means | Free critic | Truth |
|---|---|---|---|
| u = 1/3, P(K = 1) = 1/8 after a reveal and 7/8 otherwise | says +1/6, then plays d = -theta and gets -1/3 | says -7/6, doesn't reveal, gets 0 | +1/3 |
| u = 0, first act random, after a reveal d = theta if K = 1, else -theta | says +1/2 and would pay for nothing | says 0 | 0 |

*The size has no useful bound.* The hidden history's worth can leak into g, which erases the lesson's worth or blows it up. In the example, refitting on the critic's own new acts and dropping old rows drives the worth to 0.

What survives: under an honest belief the coefficient on the body's surprise, d (theta - m), can't be tied to history. Only the part that depends on d alone can.

**What first derivatives give, and the one thing they need** (Astra; summed exactly on a two-turn body in `bamdp/first_order_check.py`). Take any function f of the body, M_t its mean under the belief and G_t its covariance with the return still to come. With the rule held fixed as a function of what will be seen,

    G_t = E[ (M_t+1 - M_t)(r_t + V_t+1 - c) + G_t+1 | history ],   c any number known before the row.

So G is learnt from signed surprise times a one-step value error, with no product over the whole tail. An error in V before the row cancels; an error after it doesn't. At the best rule G is the slope of the value as the belief tilts toward f. The bend, which is what makes a row about f worth reading, is at smooth interior acts

    d^2 V = E sum over turns of (d act / d tilt) . (d G / d act),

later learning included. This is ONE_ACTOR.md's formula, since d G / d act is the tilt of Q's act slope. No squared surprise is needed, and no sight of the true body.

*The slope in the act can't be skipped.* A last pay of 2 d theta - d^2 and one of theta^2 have the same G for f = theta, 2 m P, at every m and P. The first has bend 2 P^2, the second none. Surprises at the acts taken give G. They don't give how G changes with the act.

*The slope can't be had from the landing alone.* I had hoped to take the part that this turn's landing carries, weigh it by a value of places, and drop the part later turns carry through the changed belief. **That fails** (Astra; `bamdp/two_act_gaps_check.py`). A first act a costs (a - 1/2)^2/2 and reveals theta (0 or 1, mean m, variance v) with chance a; a last act d is paid -(d - theta)^2 + c theta. The term c theta changes no decision. Yet the slope of G in a is (1 - 2m) v, and the landing's part of it is c v: nonzero where the truth is zero, zero where the truth isn't, or of opposite sign. The place values are exact here, so better fitting wouldn't help.

*An exact statement for acts any distance apart* (Astra; summed in random bodies of four turns, same script). Let c be the old belief, b the new one at the same place, and L the loss, judged by b, of going on by the plan that was best for c. With Q_b the best value under b, and a_b, a_c each belief's best act,

    L(b, c) = Q_b(a_b) - Q_b(a_c) + E[ L(b+, c+) | b, a_c ].

So L is the sum of two-act gaps along the *old* plan. Each is at least zero, so cutting the sum anywhere leaves a lower bound. It needs no smoothness and holds at switches. What may be cut is the sum over later turns, never a part inside one gap: Q_b has to hold the later learning.

*Where this leaves the critic.* Every exact route so far ends at the same object: the difference between two acts in a value that reads the belief after the row. No shortcut around it has a known sign. If the value is that of the agent's own present rule, its own learning included, choosing the better act by it improves the rule wherever the error in the difference is smaller than the difference. So what remains is how well one life can teach that difference.

**A small critic that holds the worth of learning** (Astra's closure; my check on a body outside its proof, `bamdp/closure_check.py`). The step that makes it work is to keep two things apart: the belief b that *judges*, and what the agent *holds*, xi: its place and all its weights and memory, as this row will leave them. Let J(xi, theta) be the return in body theta of the present rule started from xi, its own later learning included. Let f be some numbers of the body, mean mu and covariance P under b, and

    V(xi) = E_b J(xi, theta),    G(xi) = Cov_b(f, J(xi, theta)).

If changing what is held changes J by something of the form l(xi) + h(xi)^T f(theta), whatever J itself is, then the score of an act, up to a number common to all acts, is exactly

    E[ pay + V(xi_a) - V(xi_0) + (mu_Y - mu)^T P^+ (G(xi_a) - G(xi_0)) ],

with xi_0 any fixed state, xi_a the state the row leaves, and mu_Y the mean of f after the row. No small step, no derivative of a covariance. Three conditions: Y holds everything about the body that enters xi_a; xi_0 has the same turns left; and V and G are both judged by today's b. Outside this class the error of one act's score is at most the rms of what the form leaves out, under that act's own law of row and body; comparing two acts can cost the sum of both. It holds exactly, over any number of later turns, when place, memory, actor and write evolve affinely in what is held and theta jointly, so that no later act multiplies an unknown, and pay is quadratic. Then only f = theta is needed.

*Outside the proof.* A body y = a theta + noise with theta unknown, pay -(y - 1)^2, the exact write, and a fixed rule that goes on learning. The gain multiplies the act, so the class above doesn't hold. Loss from choosing the present act by each score, against the exact one:

| Turns left | f = theta | f = theta and theta^2 | later learning ignored |
|---|---|---|---|
| 1 | .000 | .000 | up to .116 |
| 5 | up to .063 | up to .015 | up to 2.41 |
| 30 | up to .203 | up to .203 | up to 21.4 |

Four beliefs each, from "sign unknown" to fairly sure. Unsure of the sign and with 30 turns left, the exact choice is a large act (size 1.5) and the closed score also takes a large one (1.1), where ignoring learning takes none. **Ignoring later learning is a weak rival** (check-gain, by separate simulation). Scoring by V(xi_a) - V(xi_0) and leaving G out already cuts the worst loss from about 21.8 to 1.1, and G takes it to .17. Over four rules and two noise levels the closure's worst loss was 1.5 of 26.6 with f = theta, no better than V alone, and .98 with theta^2 as well. The score itself is off by up to .6 of its spread over acts, so it ranks acts far better than it prices them.

*Where it fails completely* (Astra; `bamdp/closure_fails_check.py`). Let theta be standard normal, a first act a in [-1, 1] cost a^2 and land at a theta plus noise of sd 1/k^2, and a last act d be paid -(d - sin(k theta))^2. For every k >= 3 the closure with f = theta and theta^2 chooses a = 0. The exact best act is worth up to 1/2 as k grows. It misses all of it, and any fixed list of powers fails the same way for large enough k. Yet the single number f = sin(k theta) is exact. So **f can't be a list of coordinates of the body chosen beforehand**. It has to be how the return's difference between two held states depends on the body. My table used a body whose return is nearly quadratic in theta, which is why powers did well there. Its "exact" column is itself computed on grids, with 51 acts, and an equal choice of act doesn't show that the score was right.

*When it has the wrong sign* (check-gain). Let a last act d be paid 2 d g(theta) - d^2, and let R^2 be the share of g's variance that f explains linearly. For a weak row that reads g the closed worth is (2 R^2 - 1) times the true one: negative once f explains less than half. Effects that are rare and strong are of this kind.

*Can one life teach it?* (check-gain; small simulations, V given and not learnt.) Take one direction of the body, scaled to birth variance 1, and let sigma be the sd of the one-step value error.

- **G on the path lived: possible.** A direction is learnt only once, so the moves of its mean have total variance at most 1, and the summed estimate of G has an error of at most about sigma *whatever the length of the life*. More rows don't shrink it. A direction worth eta a turn over H turns stands out as eta H / sigma. An error in how V follows the belief's mean passes into G in full.
- **G at states not lived: only where what is held varies apart from the belief.** Let rho be the share of the held state's sd that the belief doesn't foretell, and Gamma how fast G/P changes per sd of held state. The relative error is about sigma / (rho Gamma). For the *memory* of an agent that writes exactly, rho = 0: hopeless at any length. For the *place*, and for a memory that lags or is shortened, it may be possible. Leaving the belief out of the regression hides the trouble behind a bias.
- **A belief that is too sure can't flip the sign of G**, unlike the squared surprise. But the score is a G part less a V part, so a G too small by half flips the score.

So the return can't teach what a better memory is worth by comparing memories, in an agent whose memory is exact. A memory matters only through the acts it changes. Its worth has to come from the difference between those acts, which is the two-act gap again.

*What this doesn't show.* J was computed from the known law, not learnt. It is one number of one body, with one rule and an honest belief. From one life only the true body's J(xi, theta) is lived. G along the life can be learnt from signed surprise, but G at the states other acts would leave needs what is held to vary in ways the belief's mean doesn't already give. If the agent holds nothing but that mean, the two can't be told apart.

*A correction to the form above.* A best over present acts of scores linear in the belief can bend in at most as many directions as there are actuators. The exact value can bend while the present best act never changes, because later acts do. The planes it is the maximum of belong to whole ways of going on, not to present acts.

Astra's checks, all on lived rows: the row just written must be foretold with no miss and no spread; the full and the shortened memory must be compared on the same later rows; and value surprises must be regressed on the acts, with the rank of that regression reported, since rank zero means blind.

## What HalfCheetah says about the two-act difference

Everything above needs the difference in value between two acts. After 10,000 lived rows neither the ordinary critic nor the belief's landing scored by a learnt value of places can tell two far acts apart, in two lives (THEORY.md, acts_worth). Handing over the true landing hardly helps. True returns at the lived places don't help either. True returns at places other acts reach do, but only with the true landing; the belief's landing loses the gain again. So the value away from the lived path and the finest part of the belief are both in the way, and the thing asked for, the worth of one act, is very small beside the differences between places. That was the present value only, without any worth of learning. Until this difference can be learnt, no form of critic above can be put to use.

## Without a bound today

The tangent (Gauss-Newton) write of a nonlinear net, which can land short of the truth and still call itself certain: with a landing tanh w, held w = 1 and true w = 2, one step misses 2 and leaves no uncertainty. The row must be solved for fully before it is counted once, and inner steps are not new evidence; the local reading; one update a row for a nonlinear critic; a quadratic Q.
