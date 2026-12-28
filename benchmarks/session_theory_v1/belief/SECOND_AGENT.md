# The second drafts, compared

**Designs under test. Nothing here has run as an agent.** Astra and the lead each wrote again without seeing the other's, after the holes of [ONE_AGENT.md](ONE_AGENT.md) were known. Both are below, unchanged.

## Where both landed

- **A narrow tape shows the slope in the act more readily than the bend.** The bend enters at second order. In Astra's draft the command still depends on it, so a mistaken prior on bend can move the command to a limit.
- **A change is a change in shared weights,** judged by all the rows it touches with their cross terms, and not act by act.
- **What a better way is worth is partly set by the law at birth.** Old rows cannot supply it. Nothing but a departure shows it. Astra adds: grade a claim on the first pass that truly differs, with its ends counted.
- **Neither has a rule for when to depart.** Both can rest for ever on what they now think best. This is the largest open part.
- Neither uses long products of learnt slopes.

## Where they differ

| | Astra | lead |
|---|---|---|
| believed in | the best way: g, H, loss below the top | the way now held: g, V, gain u'e over it |
| old rows | one fixed fact about the body, with a local approximation that can age | the same exact row, read anew as e = a − p(s) changes; the belief carried over to the new p is exact only to first order |
| g against loss | still open, left to the law at birth | gone for g while the way held is the way lived; once p moves, its g rests on the form of A and the law at birth, as in the other draft |
| the actor | no separate actor, the box maximum of the mean q | a way with weights, moved along the believed slope |
| how far to move | at an interior maximum the move from m is (E K)⁻¹ E b, where b = c − Km | open: needs the bend, from how the slope changes as the way moves |
| landing | one joint law with the pay | not in it |
| independent level at each place | dropped | not used |

Part W runs both on the same rows, net and step size: the best way's equation against the held way's. It tests the first row of this table. It does not test departures, nor the joint landing law, nor either draft's rule for how far to move.

*Cautions, by the lead.* With p moving, the held way's beliefs must move too, and doing that from the old belief is exact only to first order. Astra's square of the top's motion corrects the predicted row and its width but, as it says, still hides the direction under a law that does not know left from right.

## A belief about worth alone is not enough: the landing has to be in it, or in the rows read again

*Astra's, against the lead's draft; refereed, repaired; the move formulas also by number on a 6-place chain.* Place x, landing λa, pay xa − ½ka², way p_t(x) = t at every place. Then

    g_t = (λ − k/2)t²,   V_t = tx,   u_t(x) = x + (λ − k)t.

- *At rest, t = 0, the worth of the way says nothing of λ:* g, V, u and K are the same for every λ, and so are the landings at act 0. Yet for k = 1 leaving pays when λ = 1 and loses when λ = 0.
- *The slope alone does not save it, even watched as the way moves.* (k, λ) = (1, 0) and (3, 2) have the same u_t(x) everywhere and opposite bends of g, −1 and +1. The slope together with K does tell them apart.
- **So a belief on the held way's worth is not enough by itself to say what a move will do.** Two things repair it here: a belief on landing and pay together, or keeping the rows with their landings and reading them again under the new way. With acts that vary and the right form for V and A, the second gives g_t exactly for every t. It needs that form, and it gives no forecast at places and acts the rows do not reach. If every act was 0, neither shows λ.
- **A belief about the best way's worth alone fails too, already at the first slope** (Astra; checked by hand). Two turns, θ and Z independent standard normal and fixed for life. First pay −½a², landing Y = Z + (1 + λa)θ, last pay θb − ½b². Whether λ is +1 or −1, the told Q* is the same function of the body, −½a² + ½θ², and so is the whole worth of the resting way. The resting rows are the same too. Yet the best first act is worth −½a² + ½T(a), T = (1 + λa)²/[1 + (1 + λa)²], with slope +¼ or −¼ at rest. The sign of the best departure is decided by what an act makes the *landing* say about what matters later, which no belief on Q, of either kind, holds.
- So the row to believe in is landing and pay together, with their covariance with the worth. Astra's second draft has this. Reading old rows again, as in the lead's, gives the worth of new ways but not what a new landing will *tell*, so it does not repair this one.

**What has to be kept of a row.** (Astra; checked by number in `checks/news_by_channel.py`, not refereed.) Let Y be the row, landing and pay together, S its covariance before it is read, H the covariance of a later best act with it, K the bend there, all other rows held fixed. Its news for that use is

    F = ½ tr K H S⁻¹ H'.

- *Only H and S enter,* not the weights. The covariances among a fixed set of outputs (the rows' readings, their slopes in the act, the later best acts) update by themselves with each row, exactly. New features need new links.
- *For one use, at most as many readings as act numbers matter:* six of HalfCheetah's eighteen. With Z = K^½HS^−½, keeping r readings loses half the sum of the squared singular values left out. Many uses can need all of them.
- *At rest, where H = 0, keep how H changes with the act.* Keeping only what has a price today can lose the whole decision.
- **How much the landing tells against the pay cannot be had from counting 17 and 1.** The share can be anything from 0 to 1, and which is read first changes it: with pay = Z and landing = θ + Z, pay alone tells nothing of θ, the landing half, both all of it. It has to be measured under a law.
- *The value equation does not tie worth to body by itself.* A row of it ties them along that row only. At rest with pay θa − ½a² it reads 0 = 0 whatever slope the worth is given. If the later act is wrong for the body, √(2F) is off by at most the root mean square of that error in K.

*What a move does, exactly, for a given body.* With P the way's landing operator, μ its visits, Rf the summed excess of f over its mean along the way, L = ∂_aP, b = u'd for a move d:

    slope of g:        μ[b]
    change of u:       −Kd + L Rb
    second derivative of g: μ[d'Kd + 2d'(change of u)].

L Rb is how the act changes what later turns gain from the move. It is not a function of (g, V, u, K). **It is the act slope of a second critic whose pay is b, so rows with varied acts can teach it without a model of the landing.** The second derivative along a move is then read from lived rows: on one small chain, from 1,000,000 rows with varied acts and no landing model, −.951 against a true −.942 (`checks/step_from_rows.py`).

**Slope over bend is not yet the right step** (lead; exact critics, 400 random six-place chains a line, `checks/step_on_many_bodies.py`, not refereed). Median share of the best gain on the line, and how often the step loses pay, for the move d = u/K:

| how sharply acts move landings | K alone | loses | both critics | loses |
|---|---|---|---|---|
| .5 | 1.00 | 0% | .99 | 1% |
| 1.5 | .80 | 36% | .85 | 32% |
| 4 | far below 0 | 82% | far below 0 | 67% |

- *The bend is exact and does not save a step beyond where it holds.* Where acts move landings sharply the third and later terms rule, and in over half those chains the line bends upwards at the start, so the quadratic says to go on for ever.
- So "how far" is again a question of what is not known: how the slope and the bend change further on. A step fixed from one place's numbers cannot answer it, whichever numbers. An agent that moves a little, reads again and moves on does not need the whole answer at once, but then how much to move before reading again is the same question, smaller.

**No facts from the way now held, however many, give a safe step** (Astra; checked by hand, not refereed). Acts in [−1, 1]², pay −½|a − r(cos x, sin x)|² with 0 < r < 1, landing 2·arctan(λa₁^k), k ≥ 3, way p_t = (t, 0). For every λ the best way's whole worth is the same, the held way's whole worth at t = 0 is the same, and so are all its slopes and bends, the resting rows, and all act derivatives of the landing there below order k. The gain is

    rt[1 − (λt^k)²]/[1 + (λt^k)²] − ½t²,

with slope r and second derivative −1 for all λ. For λ = 0 the step r is best. For large λ it loses, and every paying step is shorter than λ^(−1/k). With λ·exp(−1/t²) in place of λt^k *all* derivatives at the way held agree. What is missing is how the *places visited* change with the way, further out.

- *What this rules out is one positive length good for every λ.* Under any fixed belief over finite λ, short enough steps still gain on average. With only E[λ²] known and z = t^k, the gain is at least rt(1 − z²E[λ²])/(1 + z²E[λ²]) − ½t². So a law on the unseen part does price the length.

- *What the belief says instead.* With G(t) the slope of mean pay along the line, the mean gain of a step is ∫₀ᵗE[G(s) | rows]ds. A best step lies where that mean slope crosses 0 downwards, the largest such area if there are several, and not at slope over bend. This is for a way then kept; that later choices answer to what is read adds to it.
- *It can be finite without a limit put in by hand.* If the law makes worth along the line a stationary Gaussian process whose covariance is smooth and whose slope dies out with distance, a positive slope read at 0 gives a mean gain that rises, peaks and falls back to 0. But the length at which it peaks is the law's. If the law over bodies does not say it, a chosen kernel would, and that is a setting again.
- *Reading more does not make steps shorter or longer in any fixed order.* It only makes the expected gain of the best choice no smaller.

So every one of the open quantities, levels at near places, the worth of a better way, the step, comes back to one object: **how what happens at one place and act bears on others not yet lived, which is the law over bodies.** One life can test such a law on what it lives next. It cannot do without one.

## Which law can one life test? One about steps, and only across gaps it has crossed

*Lead's idea; its strong form was broken by Astra. Both examples checked by number in `checks/law_on_steps.py`, not refereed.*

**The idea.** The worth of a way is one number a life. A hidden shift U in it ("What no old row can see") is one draw, so how large such shifts tend to be is hardly learnt. How one step bears on another is shown at many rows. Worth, the best way and the gain of a change are functions of the step map, once objective and way are given. So put the belief on the body, landing and pay, and let the belief on worth follow from it with no scale of its own.

**What broke.** "100,000 rows are 100,000 tests of how steps are tied" is false.

- *Across a gap no row has crossed, nothing is graded.* F_c(a) = √(1 − c²)Σ_j c^jX(a − j), X a smooth stationary Gaussian field with links ending at .25. On acts within a band of width .2 all c have one and the same law, derivatives of every order included. Yet F_c(1) = cF_c(0) + rest, with c anywhere from −1 to 1. The band does not even show the sign. Smooth and stationary together license nothing there, and the U of such a step law is as unseen as before.
- *Even inside the band some of the law stays unknown for ever.* For a step with covariance η·exp(−α|h|)/(2α), ever denser rows fix η and never α: the KL between α = 1 and 3 stops at 1.45 however many rows, while between η = 1 and 1.3 it grows without end (23.7 at 1,500 rows).
- *When a tie is learnt, exactly* (two laws under test, places chosen as one likes): the wrong one's odds go to 0 just when Σ(1 − ρ_i) diverges, ρ_i the overlap of the two forecasts of row i. A repeat of an exact row has ρ = 1 and adds nothing.

**What survives, and is of use.** Just past the edge of what has been tried the width needs only the part that is learnt: at a gap h it is ηh to leading order, whatever α. At .01 the variances for α = 1 and 3 are .0099 and .0097, at 1 they are .43 and .17.

- **So short extensions of the band can be priced honestly from the life itself, and long ones cannot.** Each extension, once made, grades the next. This is shown for this one family of laws.
- That is a reason, from the belief, for an agent to widen what it does step by step. *But* a paying way behind a gap where the near side says nothing good would not be reached so, and only the law at birth can send an agent across.
- An error in one fact used N times costs N times its size, so its variance grows as N² and not N.

*The physics helps less than hoped.* If the whole step were affine in the torque, seven acts at a place would fix it for all acts. Only the acceleration is, between contacts: x'' = a + x² from rest already gives at²/2 + a²t⁶/120 + …

*Also open:* small errors in steps can grow into large ones in worth, and in part U features with one-step forecasts within 10% of each other gave opposite signs for a change.

**Is there a pull away from rest in the objective itself?** For a supplied schedule the derivative of the news term in the way's weights exists in closed form where the readings are regular. At a way whose rows say nothing about the top it is 0, and if the whole problem is symmetric about rest every first derivative there is 0. **So if the way is also a flat point of its own mean worth, places moved included and no motor limit active, the whole objective is flat there, whether it is the best way or not.** Symmetry about rest gives this. What decides is then the bend. A rule that follows exact first slopes stays if it starts exactly there. If some direction bends upwards, a small disturbance grows, slowly at first: rest is then unstable (a strict saddle) and slow to leave, not a trap. Known names: Radner and Stiglitz's nonconcavity for the news, the turn-off phenomenon of cautious control for the agent that stops probing. Where the news is not regular, as with exact rows and a level already known, the derivative need not exist and this does not apply.

---

## Astra: second draft

I would keep the optimality equation as a restriction on the body. I would
drop the independent residual level at each new place, the Gaussian fit
directly to the top, and any claim that the restriction alone identifies
a better gait.

**Belief.** Keep the tape and one joint law on the weights of the landing
F, level H, slope c, positive bend K and mean pay g. Share features and
carry their uncertainty. With q(x,a)=c'a−a'Ka/2 and ℓ=max_box q−q, the
law predicts the landing F and the observed forward speed

    speed = motor cost + g + H(x) − H(F) − ℓ(x,a).

This uses the known pay definition. It specifies one joint observation
law. Bounded H, a single attainable mean g and one concave peak are
strong assumptions. Resets cost up to a span of H per stretch. The law
at birth still decides the spread of changes invisible on the old gait.

**Row and write.** Score the new landing and pay jointly before reading.
Use the current commanded m as coordinates. A displacement e=a−m
changes q by b'e−e'Ke/2 where b=c−Km. Carry uncertainty in b and K
together. Recentring by d changes b to b−Kd exactly. Narrow departures
read b at first order and K at second. A confident top obtained by
dividing by a poorly read bend is dangerous.

Project the joint write onto a Gaussian in all weights. Linearise F,H
and the heads, retaining the leading square of the displacement of the
top on each smooth free face. For a centred weight error u of covariance
P and predicted scalar y=y₀+v'u+u'Au/2 this gives

    mean=y₀+tr(AP)/2,   S=v'Pv+tr(APAP)/2,   Cov(u,y)=Pv.

Use gain times miss and remove Pv v'P/S. Use the polarised covariance
for a vector reading. These are the best affine update and its *average*
error covariance under the stated local Gaussian. Actual conditional
width can differ. Sign symmetry still hides direction. Changes of face,
feature motion and the discarded curvature have unknown cost.

**What ties places.** A signed sum w of rows with zero total weight
leaves only an endpoint level b_end'H and a contrast of losses. Its
level variance is b_end' Cov(H) b_end, including correlations with
losses in the joint write. It vanishes on balanced paths. Do not read
the sum again. For a near return the local metric is Cov(∇H). The
one-step constraint p=∂x(pay+ℓ)+F_x'p⁺ at fixed act ties p=∇H to
body slopes. Here it is an identity of the decoder. It supplies no
independent data and no long product of contact derivatives is used.
How well this birth law transfers is the main unknown.

**Command.** Issue the box maximum of the posterior mean q, using E K.
No actor rate. This minimises the immediate expected loss. It omits
steering and deliberate departures for news. A shared change must earn
its cost through the joint prefix precision of its readings before
each use. A single row can be redundant. I have no cheap general
maximiser of that lifetime comparison. The mean command can rest forever.

**Cost and rejection.** For p weights, fixed output count and low-rank
head squares, O(p²) storage and arithmetic per row plus derivatives
and the tape. Before a genuinely different pass, predict its signed
loss contrast with endpoints included. Reject if its errors stay large
in units of its own joint width despite accurate raw row predictions.
The previous value law missed by up to 15 such widths.

---

## Lead: second draft

**What I drop: the best way as the thing believed in.** The first equation put V and the loss under the *best* way, so that rows never age. The price was the hole in it: g and the loss trade off freely, the top is slope over a bend the tape does not show, and a wrong high top fits everything.

**One equation for the way p now held, true at every row of any age in a sure world:**

    pay = g_p + V_p(s) − V_p(s') + A_p(s, a),    A_p(s, p(s)) = 0,
    A_p(s, a) = u(s)'e − ½ e'K(s)e near p,        e = a − p(s).

- *g_p is the mean pay of the way held.* A(s, p(s)) = 0 pins it, so a higher g cannot hide in a loss.
- *No max.* Linear in g, V, u, K for a given trunk. A row with a wrong high claim has no place to come from except u'e at acts really taken.
- *Old rows stay exact.* When p moves only e is computed anew; the row is the same fact about another way. What changes is what is believed in, (g_p, V_p, u_p), and the old belief says how: to first order the new way's gain a turn is the mean of u'δp over its places.
- *What the tape shows is what the agent uses:* the slope u, not a top.

**The act rule is a change in weights and not an act.** A change h in the way's weights gains, to first order, G'h with G = mean of J_i'u(s_i). The belief over u gives a mean and a covariance for G. All places a change touches are counted together, with their covariance.

**How far.** The bend along h is how u changes as p moves. A life that moves its way sees this: u before and after, and the pay between. It is learnt with the same rows if u may depend on p's weights as well as the place. Before it has been seen, the law must say how large bends are.

**Departures.** u is taught by contrasts u'(e_i − e_j) round near-closed loops, read against what is unknown in levels. An agent that always takes p(s) has e = 0 and learns nothing of u at all. So the objective must bring departures in, by the closed form for several departures. I do not have the rule for which and when.

| known hole | here |
|---|---|
| g against loss | gone, A(s, p(s)) = 0 |
| top runs off | gone, no top. The step length takes its place and needs the bend |
| levels at near places | the same: by the law over bodies |
| a shared slope the lived acts never tried | the same: nothing but a departure along it shows it |
| false certainty of Part V | **the same kind of rows, so likely the same.** Part V differs only by a kernel in place of shared weights |

**Known already:** natural actor-critic with compatible features, Bayesian actor-critic, average-pay differential learning. The parts are old.

**What would kill it.** The harness of Part W with this equation in place of the best way's: the mean of u at the older actor's places, a step of fixed size along it, true pay in the simulator. If that does not pay either, the fault is in the shared part, exact one-step rows with a belief on levels, and not in the max.
