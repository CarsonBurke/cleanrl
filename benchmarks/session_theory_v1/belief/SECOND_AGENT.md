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

**What has to be kept of a row.** (Astra; checked by number in `checks/news_by_channel.py`; refereed, repaired.) Let Y be the row, landing and pay together, S its covariance before it is read, H the covariance of a later best act with it, K the bend there, all other rows held fixed. Its news for that use is

    F = ½ tr K H S⁻¹ H'.

- *Only H and S enter,* not the weights. The covariances among a fixed set of outputs (the rows' readings, their slopes in the act, the later best acts) update by themselves with each row, exactly. New features need new links.
- *For one use, as many mixtures of the row as there are act numbers are enough:* six of HalfCheetah's eighteen. With Z = K^½HS^−½, keeping r readings loses half the sum of the squared singular values left out. Many uses can need all of them.
- *At rest, where H = 0, keep how H changes with the act.* Keeping only what has a price today can lose the whole decision.
- **How much the landing tells against the pay cannot be had from counting 17 and 1.** The share can be anything from 0 to 1, and which is read first changes it: with θ and Z independent of equal variance, pay = Z and landing = θ + Z, pay alone tells nothing of θ, the landing half, both all of it. It has to be measured under a law.
- *The value equation does not tie worth to body by itself.* A row of it ties them along that row only. At rest with pay θa − ½a² it reads 0 = 0 whatever slope the worth is given. If a wrong later act â stands in for the body's own best act a*, the √(2F) computed with â is off by at most the root mean square of â − a*, measured in K.

**What the best way's equation fixes on a narrow band of acts** (Astra; refereed, repaired). Let pay and landing be known exactly at every place for all acts within a band around m(s), and q be one concave quadratic.

- *Given V, all else follows.* For each s, Y_s(a) = pay + V(landing) must be a concave quadratic on the band. Because q is assumed quadratic on the whole motor box, its continuation there is then unique; without that the band says nothing beyond itself. And max Q_s − V(s) must be one constant, g. So the size of the loss is not free, as the lead had guessed. On a finite tape with misses it is only loosely held, since reading a bend from a band of width ε multiplies errors by 1/ε².
- **V itself can stay open, and with it the direction of the best act.** Places and acts in [−1, 1], m = 0, band |a| < .2, landing 2a there, pay −½(a − x/2)². For every |β| < ¼ this fits all rows exactly, with the bend known and tops inside the box:

      V = βx,   g = 2β²,   loss = ½(a − x/2 − 2β)².

  The best act at x = 0 is 2β, of either sign. Each β is true of some bounded body that is the same on the band and differs outside it.
  These are all the solutions, up to a constant in V: a bend in V is ruled out.
- *The way held is pinned there:* g = 0 and V = −x²/8, and its gain over itself for acts in the band, ax/2 − a². So it does give a safe move, a = x/4 where that is inside the band, but at the resting place x = 0 that move is 0. It says truly what is so now and not which far way is better.
- *What removes the freedom:* that all the best acts lie inside the band, with bounded V and one common recurrent set of places. Or knowledge of the body outside it.

So good forecasts of pay on lived rows cannot vouch for the best way's equation, by proof and not only by suspicion.

*What a move does, exactly, for a given body.* With P the way's landing operator, μ its visits, Rf the summed excess of f over its mean along the way, L = ∂_aP, b = u'd for a move d:

    slope of g:        μ[b]
    change of u:       −Kd + L Rb
    second derivative of g: μ[d'Kd + 2d'(change of u)].

L Rb is how the act changes what later turns gain from the move. It is not a function of (g, V, u, K). **It is the act slope of a second critic whose pay is b, so rows with varied acts can teach it without a model of the landing.** The second derivative along a move is then read from lived rows: on one small chain, from 1,000,000 rows with varied acts and no landing model, −.951 against a true −.942 (`checks/step_from_rows.py`).

**Slope over bend is not yet the right step** (lead; exact critics, 400 random six-place chains a line, `checks/step_on_many_bodies.py`; refereed, repaired). Median share of the best gain on the line, and how often the step loses pay, for the move d = u/K:

| how sharply acts move landings | K alone | loses | both critics | loses |
|---|---|---|---|---|
| .5 | 1.00 | 0% | .99 | 1% |
| 1.5 | .80 | 36% | .85 | 32% |
| 4 | far below 0 | 82% | far below 0 | 67% |

d is u/max(K, .3), and the step is capped at 3 where the bend is not downward. At strength 4 some place needs the floor in 84% of chains, and most losses with both critics (219 of 268) are capped steps. Where K ≥ .3 everywhere the losses are 9% and 16% at strength 1.5, and 28% and 31% at 4. For a random upward move they are 13% and 13%, and 46% and 41%.

- *An exact bend is not enough.* Often it is not downward, and then slope over bend names no step at all. Where it is downward the step still loses in 50 of 174 chains at strength 4, since the line is not a parabola that far out. On these chains the second critic does not make the step safer once K is safely positive.
- So "how far" is again a question of what is not known: how the slope and the bend change further on. A step fixed from one place's numbers cannot answer it, whichever numbers. An agent that moves a little, reads again and moves on does not need the whole answer at once, but then how much to move before reading again is the same question, smaller.

**For a move that helps at some places and hurts at others, no facts at the way now held give a safe length** (Astra; refereed, repaired: the first title said no facts at all do, which is false). Acts in [−1, 1]², pay −½|a − r(cos x, sin x)|² with 0 < r < 1, landing 2·arctan(λa₁^k), k ≥ 3, way p_t = (t, 0). For every λ the best way's whole worth is the same, the held way's whole worth at t = 0 is the same, and so are all its slopes and bends, the resting rows, and all act derivatives of the landing there below order k. The gain is

    rt[1 − (λt^k)²]/[1 + (λt^k)²] − ½t²,

with slope r and second derivative −1 for all λ. For λ = 0 the step r is best. For large λ it loses, and every paying step is shorter than λ^(−1/k). With λ·exp(−1/t²) in place of λt^k *all* derivatives at the way held agree. What is missing is how the *places visited* change with the way, further out.

- *What this rules out is one positive length good for every λ.* Under any fixed belief over finite λ, short enough steps still gain on average. With only E[λ²] known and z = t^k, the gain is at least rt(1 − z²E[λ²])/(1 + z²E[λ²]) − ½t². So a law on the unseen part does price the length.

- **Facts at the way held do give safe moves of another kind** (referee). For any two ways, exactly, g' − g = the mean of A_p(s, p'(s)) over the places the *new* way visits. So a move with A_p ≥ 0 at every place cannot lose, however the visits change. Here a = r(cos x, sin x) gains ½r² for every λ, while (t, 0) hurts where cos x < t/(2r). The trouble starts when shared weights force one move on all places, or when A_p is not known at places the new way will reach. A life has both troubles.
- *What the belief says instead.* With G(t) the slope of mean pay along the line, the mean gain of a step is ∫₀ᵗE[G(s) | rows]ds. A best step lies where that mean slope crosses 0 downwards, the largest such area if there are several, or at the end of the allowed range, and not at slope over bend. This is for a way then kept; that later choices answer to what is read adds to it.
- *It can be finite without a limit put in by hand.* If the law makes worth along the line a stationary Gaussian process whose covariance is smooth and whose slope dies out with distance, a positive slope read at 0 gives a mean gain that rises, peaks and falls back to 0. But the length at which it peaks is the law's: with a squared-exponential covariance it is one length scale, whatever the size of the slope read. If the law over bodies does not say it, a chosen kernel would, and that is a setting again.
- *Reading more does not make steps shorter or longer in any fixed order.* It only makes the expected gain of the best choice no smaller.

So every one of the open quantities, levels at near places, the worth of a better way, the step, comes back to one object: **how what happens at one place and act bears on others not yet lived, which is the law over bodies.** One life can test such a law on what it lives next. It cannot do without one.

## Which law can one life test? One about steps, and only across gaps it has crossed

*Lead's idea; its strong form was broken by Astra. Checked by number in `checks/law_on_steps.py` and `checks/past_the_edge.py`; refereed and repaired, except the part on short extensions.*

**The idea.** What is drawn once in a life, such as a shift U shared by all places, shows its value if it is tried, but never how large such shifts tend to be. That is so for steps as for worth. What is drawn many times does show its scale: ties between rows, but also the gains of many comparable changes of the way. One step map feeds all of them, which is the reason to put the belief there, on landing and pay. The belief on worth then follows from it with no separate scale, but is graded on its own claims: each change of the way tests one.

**What broke.** "100,000 rows are 100,000 tests of how steps are tied" is false.

- *Across a gap no row has crossed, nothing is graded.* F_c(a) = √(1 − c²)Σ_j c^jX(a − j), X a smooth stationary Gaussian field with links ending at .25. On acts within a band of width .2 all c have one and the same law, derivatives of every order included. Yet F_c(1) = cF_c(0) + rest, with c anywhere from −1 to 1. The band does not even show the sign. Smooth and stationary together license nothing there, and the U of such a step law is as unseen as before.
- *Even inside the band some of the law stays unknown for ever.* For a step with covariance η·exp(−α|h|)/(2α), ever denser rows fix η and never α: the KL between α = 1 and 3 stops at 1.45 however many rows, while between η = 1 and 1.3 it grows without end (23.7 at 1,500 rows).
- *When a tie is learnt, exactly* (two laws under test, places chosen as one likes): the wrong one's odds go to 0 just when Σ(1 − ρ_i) diverges, ρ_i the overlap of the two forecasts of row i. A repeat of an exact row has ρ = 1 and adds nothing.

**Short extensions are not safe either, in general** (Astra; checked by number). A first version said that just past the edge of what has been tried the width needs only what is learnt. That holds for the family above (at a gap .01 the variances for α = 1 and 3 are .0099 and .0097, at 1 they are .43 and .17) and fails for its near neighbour. Take the covariance η·exp(−α|h|)/(2α) + ρη(|h| − L)₊·exp(−α(|h| − L)). On a band of length L every ρ gives the same law. Yet the variance just past it is (1 − ρ²) times that of ρ = 0 at any gap however small, and the mean shifts too: the new part is tied to the *far end* of the band.

- *What makes short extensions honest* is that something fresh, of a size that has been read inside, comes in with every bit of new ground, whatever is known of the whole band. That is an assumption about the body, stronger than smoothness and not the same as it. Granted it, with p derivatives known at the edge, the variance grows as h^{2p+1}, and for a change at many places at once it needs the joint matrix of the fresh parts and not their single sizes.
- **The exact condition is about a little more ground, not about the old band** (Astra; refereed, repaired). Let P and Q be two laws whose KL on the band and *some* extension of it is finite, and let ever smaller extensions hold no fact the band does not. Then the KL, expected under P, between their forecasts of an extension h, given the band, goes to 0 with h: it is KL(band and h) − KL(band). For Gaussian laws every linear gain on the extension, summed over any number of places with any weights, then has the same width under both in the limit, with means apart by a vanishing share of it. Shared errors are covered. So among such laws it does not matter to small steps which is true. The covariance above, valid for |ρ| ≤ ½ by its spectrum, fails it: on any ground past L, however short, the KL is infinite, so the size of ρ shows at once if rows are dense and exact. Two laws can agree on a small step and both be wrong. *No old score can prove the condition,* and a move that leads to places outside the extended ground is not covered.
- *A very smooth law errs the other way:* it may claim to know all beyond the edge.
- *For an average over places,* the honest upper width without knowing the ties is the average of the single widths, as if all errors were one. Dividing by √m is the optimistic end.
- *Even then* a paying way behind a gap where the near side says nothing good would not be reached so.
- An error in one fact used N times costs N times its size, so its variance grows as N² and not N.

*The physics helps less than hoped.* If the whole step were affine in the torque, seven acts at a place would fix it for all acts. Only the acceleration is, between contacts: x'' = a + x² from rest already gives at²/2 + a²t⁶/120 + …

*A grade that sees false certainty.* If a miss δ is shared by n rows and the law says independent errors of sd σ, the joint evidence against the law is nδ²/(2σ²), half the square of the widths by which the mean is off. At δ = .1σ and 1,000 rows that is 5 nats, and only .005 a row. So forecasts must be scored jointly over many rows. For acts never tried no score helps.

*Also open:* small errors in steps can grow into large ones in worth, and in part U features with one-step forecasts within 10% of each other gave opposite signs for a change.

**Crossing a stretch where nothing good is seen** (Astra; refereed, repaired). A supplied chain of links of size h out to a distance D. Each link takes a turn and costs ½Kh². At the end an unknown Z a turn may be kept or left, Z = μ plus independent increments of variance ηh a link, nothing gained before. With B = E(μ + √(ηD)N)₊ what the choice is worth a turn once made, and M = D/h links, crossing costs, against being told Z at once,

    MB + KD²/(2M),   least at h = √(2B/K) if that fits in.

- *The size of a link comes from the objective:* time lost against the cost of large acts. It grows with what the far side may be worth. If time did not matter, finer would always be cheaper.
- **Pricing one link at a time gives the wrong answer.** With μ < 0 what one short link shows is worth next to nothing, exponentially little in 1/h, while its cost is h². Yet with n turns left the whole crossing pays when (n − M)B > ½KD²/M. An agent that asks of each short link whether *it* pays never starts.
- At the best link size the two costs are equal, so crossing pays exactly when more than 2M = D√(2K/B) turns are left (whole links, motor limits apart). So it stops by itself near the end of a life. An agent that may turn back when the first links look bad does at least as well, so this is a lower bound on what crossing is worth.
- *Not from here:* what a cheetah would earn on the way or how likely a better gait is on the far side. μ, η and D are the law's.

**Is there a pull away from rest in the objective itself?** For a supplied schedule the derivative of the news term in the way's weights exists in closed form where the readings are regular. At a way whose rows say nothing about the top it is 0, and if the whole problem is symmetric about rest every first derivative there is 0. **So if the way is also a flat point of its own mean worth, places moved included and no motor limit active, the whole objective is flat there, whether it is the best way or not.** Symmetry about rest gives this. What decides is then the bend. A rule that follows exact first slopes stays if it starts exactly there. If some direction bends upwards, a small disturbance grows, slowly at first: rest is then unstable (a strict saddle) and slow to leave, not a trap. Known names: Radner and Stiglitz's nonconcavity for the news, the turn-off phenomenon of cautious control for the agent that stops probing. Where the news is not regular, as with exact rows and a level already known, the derivative need not exist and this does not apply.

## A bound on the whole life's loss, and what it asks for

*Astra's; refereed, repaired. Checked by exact sums on 75 small random bodies (`checks/held_way_bound.py`), where it is slack, loss at most .085 of it, and met exactly for λ = 1 by one hand-made body (referee, `checks/held_way_bound_tight.py`). So for λ = 1 it cannot be improved.*

Episodes of H turns with a true common restart, pays in a range of width R. U^p_j(s) is what the way p still earns to the end from place s at age j, A^p its advantage. After every turn t the agent writes a new way and acts by it. Compare with any fixed way σ. Suppose at each write

1. *safe:* A^{p_t}(s, p_{t+1}(s)) ≥ 0 at every place and age, and
2. *it keeps up with σ:* A^{p_t}(s, p_{t+1}(s)) ≥ λA^{p_t}(s, σ(s)) − δ_t at σ's places and all ages, 0 < λ ≤ 1.

Then over any number of episodes

    loss against σ  ≤  HR + Σδ_t   for λ = 1,     ≤  (1 + 1/λ)(HR + Σδ_t)   for λ < 1.

*Why (λ = 1).* Let d_{t,j} = U^σ_j − U^{p_t}_j. By 1 the new way is worth at least pay plus the old worth of the landing, so d_{t+1,j} ≤ P_σd_{t,j+1} + δ_t, and d_{t,H} = 0. A shortfall is handed on to the next age at each write and falls off the end after H of them. So each δ is counted once, at one episode's start, and what stood before the first write costs one episode. Writes in the middle of an episode only raise what the rest of it is worth. Loss here is in mean pay given the body. If landings, starts or acts are random, the realised sum adds noise of mean 0.

- **If σ is the told best way this is a bound against the best possible, and so against Bayes.** No rate, no mixing and no smoothness enter. An agent whose δ_t sum to something finite loses a bounded amount over its whole life; with δ_t ~ 1/t it loses about log t.
- *It favours writing every turn,* as long as each write is safe. H writes bring a way up to σ, whether they take H turns or H episodes.
- **What it asks for is the whole difficulty:** the advantage must be read well enough *at σ's places and all ages, at every write*, places the agent may not have seen. One life's tape does not give this. The theorem says what a good belief must deliver. It does not deliver it.
- *Errors within a known limit.* If advantages are known to ± ε, a change is certified safe when it reads at least ε. Every change with a true gain above 2ε then passes, and no harmful one does. Taking the one that reads best, or staying if none passes, has δ ≤ 2ε for λ = 1.
- **Writes need not be safe, only nearly** (referee). If a write may lose up to η_t, A ≥ −η_t, then for λ = 1

      loss ≤ HR + Σ[δ_t + (H − 1)η_t].

  At the top of a believed parabola that truly bends downward by at least κ, both δ and η are at most s²/(2κ), s the slope error at the act chosen, at motor limits too. So

      loss ≤ HR + (H/2κ)Σs_t²,

  second order in the slope's error, times the length of an episode. Checked on 60 random bodies, slackly; that the factor H − 1 is needed is not shown.
- *A narrow band of acts* serves if σ stays inside it, or if the band around p reaches a share λ of the way to σ at every place and A is concave along that line. That has not been shown for any real body.
- *A bounded loss does not make an agent near Bayes early in life.* Bayes may take a step that loses now for what it shows, and condition 1 forbids it.
- *Without such reach no bound of this kind exists.* One place, one-turn episodes, pay −a² near 0 and a better peak further off behind a dip: every small change loses, a safe agent stays for ever and loses the same amount every turn, though all near rows are known exactly.
- *Known as:* for λ = 1 the step is policy improvement doing at least as well as value iteration; writing on the walk is asynchronous policy iteration; moving a share λ is conservative policy iteration's mixture step. The count over a whole life was not found, which is no evidence that it is new.
- *The time left belongs in the worth.* The average-pay form would add up to one span of V at every restart, which is not a bounded loss.

## Can the agent's own rows bring the slope error down?

*Astra's results; refereed, repaired. Full proofs in `proofs/RESTART_BOUND.md`. Checked by hand and by exact sums (`checks/harm_on_two_walks.py`, `checks/slope_read_every_turn.py`); the free-level comparison and the reading for real bodies are the lead's.*

**Where a write's harm is paid.** Take λ = 1. Write number t is made after a row of age i; it is tested at age j = H−1−i. Let the shortfall be A(σ) − A(new) and the harm −A(new), both in the old worth and both with their sign, so gains count as negative harm. The loss of whole episodes splits exactly into the first gap, plus, for each write (in the last episode only the third part),

- the shortfall at age j on σ's own walk;
- the harm met by starting on σ's walk at age j and then following the *new way*, i ages of it;
- the harm met by starting at the place *really reached next* and then following the new way, H−1−i ages of it.

So the places that count are not σ's alone. Three routes show why: the way in force takes route t mod 3 and loses 1 at the end of route t−1 mod 3 only. Held fixed, every way loses nothing, which is the best there is, and no error shows at any place σ visits. Yet each episode loses 1, because the write in the middle of the episode spoils the route already taken.

For λ < 1 and writes safe everywhere, with δ_t the largest over ages of the shortfall averaged on σ's walk, the total sharpens from (1 + 1/λ)(HR + Σδ_t) to (HR + Σδ_t)/λ. Safety is needed for this. All this is for whole episodes; a last episode cut after k turns adds at most kR.

**When the tape is enough.** Premises: Gaussian prior and row noise; the slope of the held way's worth linear in one unknown θ shared by the whole life, as when landings are known and pay is linear in θ; that worth bends down by at least κ in the act for every θ in play; the act is the top of the mean worth in the box; G_t holds the rows read up to write t. Then the slope error at each place is linear in θ − m_t, m_t the exact posterior mean. Let Ω_t be the three walks' measure together, mass at most H, and A_t(θ) the squared slope rows summed over it. Let G_t be the same sum over all rows lived, noise s². If

    A_t(θ) ≼ H c (G_t + s²C₀⁻¹)/(t + 1)   for every θ still in play,

C₀ the prior's covariance, which stands in for rows not yet seen, then the expected charge at write t is at most H c s² d/(2κ(t + 1)), d the number of unknowns in θ. On average over bodies drawn from the belief,

    loss ≤ HR + (H c s² d/2κ)(1 + log T).

- *If the rows alone cover the tests,* with no help from the prior, d can be the largest tr[(G_t + s²C₀⁻¹)⁻¹G_t] ≤ rank G_t: what the rows have had to settle, not the size of the net. That fails at the start of life.
- *A second closure* needs no rate for G_t: if what is tested at each write is covered by the rows of the next H turns, the squared errors sum to a log determinant (`proofs/RESTART_BOUND.md`, (11′)).
- *Compare before averaging.* σ's places depend on θ itself. A row picked by the body in d dimensions reads d times what an independent row reads. Averaging over bodies first would miss that factor.
- *Visit ratios are not what is needed.* x⁺ = a with ways 0 and ε never share a place, however near they are. What must carry over is what the rows say of θ.
- *θ has to be about the body.* The worth of the way changes at each write, so a posterior on the last critic, carried over, does not meet the premise.

**An agent that meets it.** H ages, x⁺ = a in [−1, 1], pay (3 + x + a)θ_j − κa²/2 + noise, one θ_j per age for life. It writes every turn, plays the best act under its belief, adds no spread. Mean loss ≤ (H/κ)[c₀ + s²(1 + log episodes)], c₀ the prior variance of each θ_j. Nothing here is hard for it: every row reads θ_j, whatever the act.

**What makes the difference is whether every row reads the slope.** Same body, but pay m_j + (x + a)θ_j with m_j unknown. Now only variation in x + a reads the slope. Mean loss over 400 lives, H = 5, κ = s = 1:

| episodes | level tied to the slope | level known, taken off | level free, no spread | level free, spread of variance ½/√episode |
|---|---|---|---|---|
| 100 | 3.7 | 24 | 84 | 66 |
| 1,000 | 4.4 | 91 | 488 | 273 |
| 5,000 | 4.8 | 254 | 1,807 | 758 |
| 20,000 | 5.2 | 682 | 5,903 | 1,892 |

Knowing the level is not enough. Once it is known and taken off, a row reads x + a times θ, which can be near 0. In the first column the level itself carries 3θ, so no act can hide θ. That column is nearly flat; the free level grows with exponent .76 to .85, still rising; with spread .61 to .66, also rising. The square root is the calculation below; these runs do not show it. With a free level c grows as 1/(spread of acts)². Spread v costs about κv/2 a turn and leaves an error costing about s²d/(2κvt), so the best trade is v ~ 1/√t and a loss like √T. Broder and Rusmevichientong have both orders for pricing, √T in general and log T when no price is uninformative; Kleinberg and Leighton have the √T lower bound for random valuations. The spread in the table is put in by hand to show the price; it is not a proposal.

**Playing the best guess never settles** (Astra). One place, pay m + aθ − κa²/2 + noise s > 0, m and θ both unknown with a nonsingular joint Gaussian prior, so neither fixes the other, act = the clipped best act under the exact posterior. Then the variance of θ almost surely stops short of 0, and the expected loss per turn tends to something positive: the loss is linear, from any start. Let ā be the regressor's centre, n the count behind the level, d = a − ā. In the interior (n + 1)d_next = n d(1 + v·N(0,1)), with v → 0 if θ were being learnt. Then a small power of |n d| falls on average, d falls like 1/n, Σd² is finite, and θ is not learnt after all. If the act is clamped for ever, d falls like 1/n directly; switching for ever would need the best act exactly at the limit. Checked (`checks/best_guess_never_settles.py`, 3,000 lives of 100,000 turns, prior variances 1 and 10): the mean variance of θ is .880 after 100 turns and .8785 after 100,000; loss per turn .347 throughout. Known in kind as incomplete learning.

So at one place a moving act does not by itself supply the contrasts. The five-age body above is not covered by the proof. If acts drift like i^(−β), what they tell of the slope grows like n^(1−2β) for β < ½, like log n at ½, and stops above ½.

**What the worth of news does here** (lead, leading order only). With n turns left, P the variance of θ and the best act inside its limits, the later loss is about nP/(2κ). A departure d costs κd²/2 now and lowers P by about P²d²/s². Both are second order in d, so departing pays as long as

    nP² > κ²s²,   that is, until P ≈ κs/√n.

This is the condition n(KC)² > S₀ of ONE_AGENT.md. The same condition comes from choosing the total squared departure D that makes κD/2 + n s²/(2κD) least: D = s√n/κ, with a loss about s√n. The price leaves out later departures, so it is too high before the stop. At the stop none follow, so the stopping place is right. No spread, schedule or threshold is put in; the turns left, κ and s are. This takes the best act at the regressor's centre, the prior worth little beside the rows, and departures spent early, to both sides. As s → 0 the cost can be made as small as one likes: with a law that is exactly right, two distinct rows are enough.

**A whole-life bound for the priced agent** (Astra; refereed, repaired). Same place, a in [−1, 1], a life of T turns, n = T − t − 1 left, r the count behind the level, V = s²(1 + 1/r). Act on

    μa − κa²/2 + nP²(a − ā)²/(2κV),

belief mean plus the price of news, departures counted from the regressor's centre ā. With D = 1 + max(1, |ā₀|) and B₀ = 2 + 8√(Eθ²)/κ, on average over bodies drawn from the prior,

    loss against the told best act  ≤  6s√(B₀T) + κB₀(3 + D²)/2.

*Why.* Take each turn's mean loss given its past first, then split each history by its own B = 2 + 4M/κ, M the largest mean of |θ| its beliefs ever hold. After the first turn (r ≥ 1), while nP² > Bκ²s², the score is convex, the act is an end of the box at least ½ from ā, and each such row adds at least 1/(8s²) to the precision, so there are at most about 8s√T/(κ√B) of them. nP² only falls, so they come first. The first turn, one row of overshoot and the last turn are charged apart, at most κB/2 each. After them P ≤ κs√(B/n). Not knowing θ then costs at most P/(2κ) a turn, which sums to s√(BT). What departing costs beyond the best guess is at most its price, and P²d² = (V + Pd²)(P − P_next) makes the prices telescope to s√(BT) + D²κB/2. The split is a device of the proof; the agent has one score throughout. The price is approximate: it ignores later departures and the limits, and uses V for V + Pd².

Checked (`checks/priced_departures_scalar.py`; five settings of κ, s, prior and start; T from 100 to 100,000; 2,000 lives, 400 at the longest). The mean loss is .74 to 1.02 times s√T everywhere, 21 to 43 times under the bound. The best guess alone loses about 35,000 against 275 at T = 100,000 in the first setting. √T is the right order whenever the belief gives mass to |θ| < κ, as shown below.

- *The price is an approximation at a motor limit.* It assumes a better θ will change the act. When the mean act is held at a limit, the exact price of a small departure is 0 to every order in its size. An agent using only that local price can lock: μ₀ > κ and ā₀ = 1 plays 1 for ever, learns nothing of θ, and loses on average. The quadratic above does not lock.
- **At a motor limit, pricing one reading exactly is not enough** (Astra). Score each act by the best guess plus the exact worth of its one reading to all n later choices. This can still lose at least cT·exp(−C√log(eT)), for large T more than any power of T below 1. Example: κ = s = 1, m from N(0, 1), θ from N(2, 1/16). With chance at least ¾ the mean of θ stays in [1.5, 2.5] for life, so the best guess stays at the limit 1. Any other act chosen must teach more than 1 does, so 1 is never far from the regressor's centre compared with what has been learnt. Once the precision reaches about √log T no single reading is worth its cost. From then on it plays 1 for ever, which can raise the precision only by a constant factor, while θ keeps a chance of about exp(−C√log T) of lying where a smaller act is better. With enough turns left, several readings together are worth taking when no single one is (here only from about 10¹⁰ turns, so the example shows an order, not a practical loss). The quadratic price escapes because it counts news as if the limit were not there. It pays for this by buying news at a limit that it cannot use.
- *The form of the price is chosen by us,* and it uses T, κ and s as known. It shows that √T can be reached. It is a benchmark, not the design: the worth of news should come from the worth of the later life under the belief. One place, one slope. Many places are open.

**What the whole later life is worth, to leading order** (Astra). Same place and box, any nonsingular Gaussian belief, φ(θ) the best pay for a told θ. The worth W of the best way to live n more turns under the belief (expected level left out) is

    W_n = n Eφ(θ) − s√n Pr(|θ| < κ) + o(√n).

What not knowing costs is s√n times the belief's mass on bodies whose best act lies inside the limits. It holds also when the mean of θ is outside.

*Why.* A way losing only of order √n must have P_f → 0, so μ_f → θ; that is where the chance Pr(|θ| < κ) comes from. Let D be the scatter of the n acts, P_f, μ_f the final belief, f(μ, P) what not knowing θ costs a turn. For any way of living, exactly:

    s²/P_f = s²/P + D + nr/(n + r)·(mean act − ā)²,
    mean loss given the final tape = κD/2 + n f(μ_f, P_f) + n[φ(μ_f) − μ_f·(mean act) + κ(mean act)²/2],

the last bracket never negative. Inside the limits f ≈ P_f/(2κ), and κD/2 + nP_f/(2κ) is at least about s√n. At a limit the best act does not depend on θ and the leading cost is 0. A constructed way of living reaches this; it only shows the value is attained and is not a proposal.

- *It measures the chosen price above.* At T = 100,000 the priced agent lost .87, .92, .74 and .90 times s√T where the leading term is .65, .68, .30 and .22 (κ = s = 1 with mean θ .4, 0, 1.5; then κ = .3 with mean .4; standard errors 2 to 4%; the best possible at this T is not known). Split by body, it loses about 1.0 s√T when the best act is inside (.85 to 1.05), which is the leading term, and .6 to .9 when it is at a limit, where the leading term is 0. The excess is news bought at a limit that it cannot use.
- *From a fixed belief and for n large, a way that plays only one act for the rest of life loses in proportion to n.* After enough other rows, holding a limit for the rest can be right.
- *The leading term does not say what to do next.* It is the same on average after any first act.

**When to leave a habit** (Astra; refereed, sharpened by the referee). Let the habit be the best guess and also the regressor's centre: a₀ = ā = clip(μ/κ). Let D_t = P_t − P_{t+1} be what row t removes, c_t the pay it gives up against the best guess of that turn. For any way of living, exactly,

    total loss = n f(μ, P) + E Σ_t [ c_t − (n − 1 − t) f(μ_t, D_t) ].

So the worth of each reading to all later choices is a term of the one objective, limits included. Choosing each act by its own term alone forgets what it does to the later terms.

- *Staying for good is optimal* if P√(2(n − 1)) ≤ s·max(κ, |μ|), whatever could be done later. For U = EΣ(a_t − a₀)² the gain from any other way is at most U[P√((n − 1)/2)/s − max(κ, |μ|)/2]. Inside the limits, with n large and the level well known, leaving pays from about P√n > κs/√2. The first-order price waits until P√n > κs, because it leaves out what later departures teach. Beyond a limit the bar rises with |μ|.
- *For n large enough staying is beaten,* beyond a limit too. Once some way beats staying it does so for every larger n: add the habit at its end.
- *If staying is beaten, some best way leaves at once.* Rows of the habit teach nothing of θ by themselves; they sharpen the level against which a departure is read. That works as well just after the departure as before it, so the first departure can change places with the habit rows before it, and nothing changes on average. Waiting may be just as good; it is never needed.
- **A life with no announced end has no worth of its own.** With one turn left the habit is best; with enough turns left, under the same belief, leaving at once is. The number of turns left, or a law for it, must come with the problem. If it does not, choosing one is a choice of aim and should be named as such. Mean pay in the long run does not decide it either, since it charges nothing for any finite delay, nor for any loss that grows more slowly than n.

**What a slope's error is made of when the law is not exact** (Astra; refereed, repaired). Hold p. U is its true worth by age, h any guess, both 0 at the end. ε(s) = r_p + P_p h − h is the guess's one-turn miss at s when p is followed, the h after P_p being the one at the next age. ν_j is how a small change of the act now changes the law of the place j turns later. With û the slope got from the guess and the learnt body, exactly

    u − û = act slope of (r − r̂) + (P_a − P̂_a)h  +  Σ_{j≥1} ν_j ε.

- *Constants drop out,* a miss of g too, as long as the act cannot change when the life ends. In the second part what counts is how the miss *varies* along the directions the act moves the places. Its size alone bounds the error only if the landings are spread by noise. The first part, errors in the act slopes of pay and landing, counts as well.
- *Memory sets the price.* If the change in the law of places fades like Bρ^(j−1) (Wasserstein, per unit act) and ε has slope at most e_x, the second part is at most B e_x/(1 − ρ). With noise in p or in the body only the averaged law has to forget, not each path; with neither, this is the product of derivatives along the path. A raw error in the body can cost the memory twice: for x⁺ = ρx + a with pay x, u = 1/(1 − ρ), and a small error δ in ρ changes u by about δ/(1 − ρ)².
- *Meeting the lived path again is not enough.* a leads to x = a, which pays ε sin(Mx) and ends. All paths meet after two turns and the miss is at most ε, but the slope error reaches εM (at a = 0).
- *With p and the body deterministic, g known and the acts exactly p's, pay fixes V along each unbroken stretch up to one constant per stretch;* stretches that meet share it. With g unknown, a term linear in time is free as well, until the path closes. So what is left uncertain about V is these constants and everything off the path, which is where the slope looks. With varied acts the rows fix only V and A together.
- *Not shown:* that HalfCheetah's changes fade in this sense, or how fast. A speed that is forgotten in 10 to 100 turns does not establish it.

**What ties the act part to V** (Astra; refereed, repaired; proofs for this and the next three in `proofs/ANCHORED_ROWS.md`). With b = r_p − g, Δr = r_a − r_p and j = V(F_p) − V(F_a), the fall of V along a lived row is b + j and the act part is Δr − j. The pay shows only the sum b + Δr, so V and an act part of any shape can trade j. Two things tie it. One is an act part smooth in e = a − p that is 0 at p, with acts that vary around p at near places: the held way's equation is then the value at e = 0. Its variance grows by about 1 + ē²/v, ē the mean and v the variance of e nearby, and curvature left out adds a bias. On a made-up ramp with acts centred on p, V was found with the act part free. It was swallowed only when three things met: telescoping errors, no |e|² term and a weak prior. The other tie is the landing. It does not lean on the shape of the act part, and it leaves an equation for V alone:

    V(s) − V(F̃_p) = r̃_p − g,    F̃_p = F_a + [F̂(s, p) − F̂(s, a)],   r̃_p likewise.

It starts from the landing really seen, so what the learnt body gets wrong alike for both acts cancels, and at a = p it is exact.

**Even exact held landings do not fix V if the way held was never walked** (Astra). x⁺ = x + a for n turns, then pay ±(x − 1). Lived acts 1/n from x = 0, way held 0. Every pay seen is 0 and every held landing is known exactly, each only 1/n from the place lived at that age. Yet the held worth at the start is −1 or +1, and both fit every row, as does 0. The gaps add up to a whole walk not taken. All lived acts are the same here; walks with different acts would end at different places, and the end pay would show the sign.

What a tape does fix can be read. Let z be the error of V, e_i a bound on row i's miss at the true V plus the size of its miss at the fitted V. For any contrast ℓ of V between places and any signed weights w_i on the rows (summing to 0 if g is free),

    |ℓz| ≤ Σ|w_i|e_i + Lip(z)·(transport distance of what is left, ℓ − Σw_i(δ_s − δ_F̃)).

Where rows join exactly, a stretch pays its rows' e_i and its two ends, nothing for its length in places. Where they do not join, each gap pays too. Gaps cancel only when they lie over each other with opposite sign; at different places they add up. With a finite age, a place includes its age, and transport is only between places of the same age. Two things in it cannot be read from the tape: how steep the error may be, and how far the learnt body errs in the *difference* between the lived act and the held one, where the held one was not lived nearby. The miss of a fitted row shows neither. That the place holds everything that matters, and that the body stays the same, are premises (`checks/held_landings_never_walked.py`).

**An act slope whose smoothness is charged once** (Astra; refereed, repaired). For the slope only a small contrast of V is needed. Let h be the V fitted, z = V − h, ỹ the landing at the act in question, q̂ the learnt body's change of landing per unit act, D the held rows as differences of places. Take any signed weights w on the rows (summing to 0 if g is free), m = D'w what is left at the ends, t = Σm_v(v − ỹ), d₂ = Σ|m_v||v − ỹ|². With |∇z| ≤ L and ∇z Lipschitz with constant B,

    |q̂'∇z(ỹ) − w'Dz|  ≤  L|q̂ − t| + B d₂/2.

So if stretches of the tape can be joined so that all cancels but a few ends near ỹ, pointing along q̂, the fitted rows' own misses w'(r̃_p − g − Dh) give the slope error of that part. All ends left over must have the age of ỹ; at other ages the weights must cancel, and so must known ends of the life. A gap left far from ỹ is better charged as L times its transport distance. How many rows were joined does not enter this price. It does enter the next one, and there the weights are large, about |q̂| over the distance between the ends: each row's share of the learnt body's error in the difference between two acts, |w_i|(|Δerr_r| + Lip(V)|Δerr_F|), adds up. So do the body's own errors in the act slopes of pay and landing at ỹ. So does the distance between ỹ and the true landing, times |q̂| and the steepness of V's slope. The tape does not certify these, nor L and B. Lip(V) is at most L + Lip(h). With known linear features and z linear in them, w is one least-squares solve, the same as the fit of V. If h is itself that least-squares fit, this reading is 0 by construction; it says something new only for other weights, other rows or other features.

- *How good it can be* (Astra). If all that is known is that each row errs by at most ε, no reading of this kind beats an error of |q̂|·min(L, √(Bε)), however dense the rows: a bump in V' of height √(Bε) changes V by no more than ε. One row joining the two ends ±√(ε/B) reaches it; a stretch of N rows gives √(BNε). The body's own error in the act slope comes on top.
- *Shared errors can cancel.* If the rows' errors and the error in the act slope at ỹ come from one uncertain part of the body, their sum is what counts, and it can be 0, or larger than either. Bounding each error alone throws that away. It is a reason to hold one joint belief over the body's step.

- *A fair test of the act not taken* (Astra). Fix p, h and the one-step forecast before a row is lived, its act drawn as a = m + Σ^½z from a known normal law (p, h, the forecast and the law all fixed before the draw). If the forecast's miss e(a) of r + h(F) is quadratic in the act, then w(a)e(a) has mean e(p), with w = 1 + d'z + ½(dd' − I):(zz' − I) and d = Σ^(−½)(p − m). So fresh rows check the learnt body at the held act on average, with nothing fitted. The price is E w² = 1 + (number of joints + |d|⁴)/2: with six joints 4 at d = 0 and 44.5 at |d| = 3. At a kink in the act it can be wrong by any amount. With acts clipped at a limit the weights follow from the clipped law's own moments, joint by joint. With independent joints, all six centred exactly on a limit, the value costs 8.3, where six free joints cost 4. What a slope costs there depends on what is asked, σ being the spread before clipping: 1/σ² for a free joint; about 18/σ² at one limit if an unknown bend has to be told from the slope with acts on one side only; 2.9/σ² if the miss is linear in the act; and .82/σ² for the slope of the way that keeps its spread, with no assumption on shape, though this slope counts only the draws that stay inside. So a draw centred on the limit does not hide the direction. One centred well beyond it does: at 2σ beyond, telling the act slope costs about 175/σ² or more, while the value costs almost nothing extra. In the four v5 lives 8 to 17% of joint commands sit at a limit, and 36 to 64% of rows have no joint there. These are costs in weight, not measured errors. It is a check, not a further loss.

**What this says about the agent.**

- *What the law of the body ties together decides the order of the loss, before any question of how to try things out.* If levels and slopes share their unknowns across places, ordinary living teaches slopes. If each place has a level of its own, only departures do. The tie must be true: a wrong one gives a lasting slope error.
- *On HalfCheetah row noise may not be the main term.* The body is deterministic, so s² there stands for what the law cannot fit. A slope error b from a wrong law does not shrink with rows. A way that has settled on it loses up to b²/(2κ) a turn for the whole life, and one that keeps doing fresh harm up to H times that. Part V found claimed *gains* far outside their widths. That fits a wrong law, but it did not measure slopes, and in two of four lives fitted noise took up much of the misfit. The bound above assumes this term away.
- *Not shown:* that any learned law of a real body meets the premise, that κ > 0 there, or anything about crossing valleys.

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
