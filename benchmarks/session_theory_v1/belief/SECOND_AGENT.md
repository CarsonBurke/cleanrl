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

**A change shared by all places can be read from the agent's own spread, whatever its width** (Astra). Before each act fix the context v_i (|v_i| ≤ 1), the mean m_i, the spread Σ, a worth h and a baseline b_i. All may depend on earlier rows. The act is clip(m_i + Σ^½Z_i) with Z_i fresh and standard normal in d joints, the outcome depends on Z_i only through the act issued, and e_i = r + h(next) − b_i. Put

    Ĝ = Σ e_i E[Z_i | a_i] v_i',    G = Σ E[e_i Z_i | what came before act i] v_i'.

⟨G, U⟩ is the first-order change of Σ E[r + h(next)] at the contexts lived, if every mean had moved by Σ^½Uv_i. The terms of Ĝ − G are uncorrelated from turn to turn, so for any U, even one chosen after seeing the tape,

    E[⟨Ĝ − G, U⟩² / |U|²]  ≤  E|Ĝ − G|²  ≤  E Σ e_i² |E[Z_i | a_i]|² |v_i|²  ≤  n d M²   if |e_i| ≤ M.

No body model, no smoothness, and no count of the weights in U. If the life ends by a rule that looks only at past rows, n becomes its mean; a stretch picked afterwards is not covered. For a change of finite size, reweighting the same rows (at a limit, by the mean ratio given the act issued) gives E[sup_U |Δ̂ − Δ|² / (exp(|U|²/t) − 1)] ≤ nM²[(1−t)^(−d) − 1] for 0 < t < 1. This bounds the noise for every U at once. It does not make the read unbiased for a U picked because it read well.

- *Free of width is not free of the need to share.* |G|² = Σ_ij (g_i'g_j)(v_i'v_j), with g_i = E[e_iZ_i | before]. If slopes and contexts line up it grows like n², and the read improves with n. If contexts are at right angles it grows like n, as the noise does, and the cosine between read and truth stays where it is. The summed gain along the read, or along a direction named beforehand, still becomes surer like √n. In a small check at 300 rows, noise is within the bound at both widths, but the cosine is .91 at width 10 and .40 at width 1,000 (`checks/shared_change_from_own_spread.py`). Not all of that is width: the slope at each place is also ten times smaller at width 1,000 (.03 against .32).
- *The baseline is where a learnt body can help safely.* Any b_i fixed before the act leaves G as it is, and the finite change too; a poor one only adds noise. The same holds for a linear h = β'φ with β fitted on this very tape, if the features φ were fixed beforehand: read r and each feature's change as separate outcomes, combine them with (1, β), and divide by |(1, β)|² as well, with M a bound on all the outcomes together. This covers the noise. An error of β as a worth stays. In the same check a miss of size 1 takes the cosines to .64 and .02.
- *What it does not give.* It is about the way that keeps its spread, not one that acts at its mean. It holds at the contexts lived. For a finite change that leaves out the new places the changed way would meet; to first order this is right if h is the worth of the way now held. The part of an error in h that varies with the act goes straight into G. Contexts learnt from earlier rows are fine; contexts recomputed afterwards from the rows they are used on are not. If the contexts come from a net that is rewritten as it goes, U speaks of the features each row had then, not of today's. And it is a reading, not yet a rule for how far to move.

**The step that goes with this reading, and what a whole life of it loses** (Astra's step and turn to real pay, the latter also found separately here; the h charge and the spread balance are ours). Let the way's mean act depend on shared weights u, and J_i be the change of mean act per change of u at turn i, in units of the spread. Let q_i(u) be the expected pay plus h(next) at the place lived, ĝ_i = J_i' E[Z_i | a_i] e_i its slope read from one row, and H_i = J_i'K_iJ_i with K_i a lower bound on the downward bend, all fixed before the act. Take

    A_i = A_{i−1} + H_i,    u_{i+1} = u_i + A_i⁻¹ ĝ_i.

This is the exact maximiser of the quadratic reads so far, as long as no limit on u is met. There is no rate to choose, but A₋ and K_i must be supplied. Where the mean act nears a motor limit the bend of the clipped act flattens and can turn upward; what K_i then overstates goes into b_i below. Then for any way u fixed for the life (it may depend on the body, not on the draws),

    E Σ[q_i(u) − q_i(u_i)]  ≤  ½|u − u₀|²_{A₋} + ½ E Σ ĝ_i'A_i⁻¹ĝ_i + E Σ b_i,

where b_i is how far q_i(u) lies above the quadratic with bend H_i at u_i. The places are those of the real, changing life, and need not be independent. Proof: |u − u_{i+1}|² in the metric A_i is |u − u_i|² in A_{i−1}, plus |u − u_i|² in H_i, minus 2ĝ_i'(u − u_i), plus ĝ_i'A_i⁻¹ĝ_i. Sum, and use E[ĝ_i | before] = ∇q_i(u_i). Moving to the nearest point (in A_i) of a fixed convex range that holds u keeps the bound.

*It is real pay.* With h = V^u, the worth of the way compared with, the left side is exactly the pay lost against u over the life, because the worths telescope along the lived tape. Here u keeps the same spread at the same place and time, and V^u counts the turns left; with average worths instead, the end terms V^u(first) − E V^u(last) come off. If the lived spread is changed by what the tape showed, add Σ E[V^u(x_i) − q_i(u)], with q_i at the lived spread. No body slopes, no ratios over many turns. With another h the lost pay gains Σ of the change in E(V^u − h)(next) between the two ways at the lived place. If that is at most ε_i times the change in mean act, and the bend in raw acts is at least κ, putting only half the bend in A leaves a charge of at most Σ ε_i²/κ. The price of the reads may then double. This takes the mean act as linear in u; otherwise the rest goes into b_i.

*Against the Bayes-optimal agent.* That agent earns no more than one told the body. But a way that keeps a spread is not best among all ways, so the spread must be paid for here. Compare with V*, the worth of the told best way, and let u have its acts as means. The loss is then at most the step's bound, with K_i and b_i right for each body, averaged over the prior, plus the cost of the spread: at most ½ Σ tr(K̄Σ) inside the motor limits, with K̄ an upper bound on the bend. At a limit it is of first order, about the slope there times σ/√(2π) a joint. The agent does not have V*, so its own h pays the ε_i charge. If no u has those means, add what the class misses.

*If a fixed spread is kept, what it should be.* Let e_i have size about s apart from what the act itself causes, let the spread be σ in each of d joints, and L = log det(A_n A₋⁻¹), which is about the number of weight directions the rows span (joints times directions of context) times a log, and changes slowly with σ. With bend κ in every joint, away from the limits, and leaving out the start term, the reads cost about s²L/(2κσ²) and the spread costs ndκσ²/2. The best σ² is (s/κ)√(L/(nd)), and the sum is s√(ndL). So the loss is set by s, the miss of the baseline. In a body without chance and with an exact baseline s is 0, and the spread's own cost can shrink towards nothing. The reads still cost something: what the act causes in e_i is about the slope times σ, which adds about 3·slope²·L/(2κ) in one joint, whatever σ is, and fades only as the way nears the best. This is what a learnt body buys here: less spread needed.

Scalar linear body with chance of size .3 (so a miss of 0 is not s = 0), exact h and bend, no motor limits, 4,000 lives. It checks the inequality and the turn to pay, not learning of h. A₋ is set by the spread too, so the rows are not a test of the balance (`checks/exact_step_from_own_spread.py`):

| turns | spread | baseline miss | lost by the steps | bound | cost of the spread |
|---|---|---|---|---|---|
| 3,000 | .3 | 0 | 7.6 | 8.7 | 111 |
| 3,000 | .1 | 0 | 41 | 57 | 12 |
| 3,000 | .6 | 1 | 28 | 31 | 444 |
| 3,000 | .3 | 1 | 81 | 116 | 111 |
| 3,000 | .1 | 1 | 252 | 980 | 12 |

- *A safe range had to be given.* In that body noisy early steps made it unstable and the loss was astronomical, both with a fixed A₋ and with one matched to the noise. The inequality still holds then, but says nothing.
- *What is still missing.* Here h must be the worth of the best way, not of today's; the next passage eases this. The bend must be real over the whole distance from u_i to u; for a network's weights, or between two gaits, nothing here shows b_i is small. And the balance above uses s, κ and n, so the spread is worked out by us, not by the agent.

**The worth of today's way can be enough** (Astra; numbers ours). The step above asked for the worth of the best way σ, which the agent does not have. Let h = V^{p_i} instead, the worth of the way p_i held at turn i, as if it were kept for all the turns left (σ here is a way, not the spread, and both ways keep the same spread). The pay lost against σ over the real life is then, with worths that count the turns left, or up to the ends with average worths, E Σ of the local gains q_i(σ) − q_i(p_i) plus

    C_i = (P_σ − P_i)(V^σ − V^{p_i})(next) = Σ_{l≥1} (P_σ − P_i) P_σ^{l−1} A^{p_i}(σ),

with A^{p}(σ) the held advantage of σ's act. In a finite life the sum stops at the last turn; with average worths it needs the walk of σ to settle. C_i is the change of act now times the change of way later. That V^{p_i} rises gives C_i no sign.

Let σ be given by weights u, r_i = |u − u_i| in H_i, W² = E Σ r_i². Suppose the l-th term is at most γ_l r_i times the root of E_i|u − u_i|² in H_{i+l}, and Γ = Σγ_l. Let D_l = E Σ|u_{i+l} − u_i|² in H_{i+l}, let slope errors of h cost at most ε_i r_i with E_h² = E Σε_i², and put only a share α of the bend in A. The bend is that of r + V^{p_i}, today's way. With I = E|u − u₀|²_{A₋} and P = E Σ ĝ_i'A_i⁻¹ĝ_i, if κ_Γ = (1 − α)/2 − Γ > 0, then

    lost pay  ≤  (I + P)/2 + (E_h + Σγ_l√D_l)² / (4κ_Γ) + E Σ b_i.

*Proof.* The step gives (I + P)/2 with −(1 − α)W²/2 left over. The errors add E_h W. The C_i add at most ΓW² + W Σγ_l√D_l, as |u − u_i| ≤ |u − u_{i+l}| + |u_{i+l} − u_i|. Complete the square. D_l is at most l² times the sum of squared steps, each measured in the largest H of the next l turns, so slow change of the way makes it small. The γ_l are assumed, not derived: the l-th term lives on places σ would walk to, and γ_l must carry them back to the places lived. Where C_i ≤ Γr_i² holds turn by turn, as in the table, no D_l is needed. For α = ½, Γ = 0 it is the Σε_i²/κ of before.

*Is Γ small?* The bound asks that the two changes interact by less than a quarter of the bend (α = ½). In scalar linear bodies C_i is exact (`checks/critic_of_todays_way.py`):

| body (own rate, reach of the act) | C/r² over the stable ways |
|---|---|
| .9, .5 | −.70 to .02 |
| .99, .1 | −1.48 to .20 |
| .5, .5 | −.60 to .01 |

The bend in r² is that of today's way, as in the step. The low ends are cut by the grid, which stops short of the edge of stability; the high ends are not. Here there is a closed form. With g and g* the rates kept a turn by today's and the best way, c the price of the act, β its reach, and V^u = −W_u x²,

    C/r² = (c + β²W_{u*})(g*² − g²) / [2(1 − g²)(c + β²W_u)]  ≤  g*²/2.

So in such bodies Γ is always under a half, and any α < 1 − g*² will do, at the price of dearer reads (P grows as α falls). A quarter is not a law: with own rate .99 and reach .03 the top is .32, and α = ½ is then too much. Running the step for 3,000 turns with the exact worth of today's way lost 4.6 to 256; with the best way's worth 6.1 to 462. Today's was better in five of six settings and worse in one (139 against 80). Both had a safe range given, and both used α = ½. Each used its own bend, but swapping the bends moves the losses by at most about 13 in 100 and changes none of the six verdicts, nor does giving the best way's worth the full bend. The runs check the turn to pay. The bound itself is not computed there.

- *This is one kind of body.* All its ways are linear and its best way is unique. Between two gaits C can be large and the bound is then empty.
- *Today's worth was given.* An agent must learn V^{p_i} from its own rows while p_i moves. Its slope error is the ε_i, and what was said above about learning V applies in full.

**The bound on the local gains need not rest on a learnt worth: an update every turn from lived pay** (Astra's identity; the last form of the charge is ours). Within an episode of H turns let s_i = J_i'E[Z_i | a_i] be the score of the act in weight space, h_i any number fixed before act i, with h = 0 at the end, and

    L_i = Σ_{j≤i} s_j,   δ_i = pay_i + h_{i+1} − h_i,   A_i = A_{i−1} + αH_i,   u_{i+1} = u_i + A_i⁻¹L_iδ_i.

The number h_{i+1} is worked out once, from the landing and u_i, before u_{i+1} is made, and the same number is used again in δ_{i+1}. L starts afresh each episode, A does not. If A is singular its generalised inverse will do, as long as K_i is positive on every joint, for then A_i reaches all of L_i. Every row's news reaches all earlier acts of the episode at once, and no trace length is chosen. Let D_i be the pay really lived from i to the end, less h_i, and w_i = L_i'A_i⁻¹L_i. Then on every path, for any fixed u,

    Σ[s_i'(u − u_i) D_i − (α/2)|u − u_i|²_{H_i}]  =  ½(first − last distance²)  +  ½ Σ w_i (D_i² − D_{i+1}²).

This is for steps with no limit on u. Moving u back into a convex range (nearest point in A) at the end of an episode keeps it as an upper bound. Doing so inside an episode adds Σ D_{i+1}L_i'(the move back), which has no sign.

*Proof.* D_i = Σ_{t≥i} δ_t. Collect terms by t. Replacing u − u_i by u − u_t brings in Σ_{k<t} w_kδ_k. The step's own telescope gives ½Σw_kδ_k², and δ² + 2δD_next = D² − D_next².

In a fixed body the mean of s_iD_i before act i is the slope with the worth of the actual, changing life, whatever h is: A_i, L_{i−1}, h_i and u_i are fixed before the act, and the later life depends on Z_i only through the act and landing. So h does not bias that slope. But h does more than set the charge. Later updates use h and also the news of act i, so h is part of the life whose slope is read. That slope is not the slope of the way held today. In a hand-made case of four turns the way held has slope −1.61. With updates at A₋ = 600 it is −1.57 to −1.59 for three choices of h; at 60, −1.26 to −1.53; at 3, 8.5, 1.7 and −2.5. The gap fades as A grows. While steps are large, h can turn its sign.

*Each row is weighted by its own score, not by all H of them, if the cross term is small.* Sum by parts within an episode. L is 0 at its start and D is 0 at its end, so nothing is carried over although A is. Using that A grows:

    ½ Σ w_i(D_i² − D_{i+1}²)  ≤  ½ Σ D_i² s_i'A_i⁻¹s_i  +  Σ D_i² L_{i−1}'A_i⁻¹s_i.

The mean of the second term is through the slope of E_i D_i² in the act. It is 0 where the act does not change how large the miss will be. In general it need not be small: L_{i−1} can be about √H times one score, or H times if the scores line up. The first is each row's own term. A batch step at the end of the episode pays it too, plus cross terms of its own. The weight is one row's, but D_i² still grows with the turns left. Dropping D_{i+1}² instead gives a bound that is far too large (3,200 turns, scalar linear body, `checks/lived_return_every_turn.py`). These runs move u back into a safe range every turn, so the charge shown is not the whole right side. The range binds on under 1 turn in 100 with h about right, but on about 24 in 100 at H = 160 with no h, where the added term (about −20,000) is nearly as large as the charge:

| H | h | charge | first term | with D_{i+1}² dropped |
|---|---|---|---|---|
| 10 | none | 69 | 68 | 160 |
| 10 | about right | 11 | 12 | 32 |
| 10 | level off | 15 | 16 | 48 |
| 40 | none | 838 | 984 | 8,290 |
| 40 | about right | 60 | 67 | 712 |
| 40 | level off | 138 | 146 | 1,531 |
| 160 | none | 27,778 | 27,185 | 1,313,987 |
| 160 | about right | 773 | 836 | 43,000 |
| 160 | level off | 1,094 | 1,278 | 46,806 |

- *What a critic is for here.* It shrinks D. With h = 0, D is the whole pay left, of order H; with a good h it is the chance left, of order √H where rows have independent noise. In a body without chance a good h could take it down to what this and later departures and updates cause.
- *What is not closed.* What is bounded is the sum of local gains, with the worth of the life actually lived, later updates included. It is not yet the pay lost. That still needs the mixed term above, with that worth in place of V^{p_i}, and nothing here bounds it. The bend is still assumed, and it is now the bend of that worth, effects on later updates included. What falls short goes into Σ b_i as before.

**Two additions** (Astra; refereed).

- *With no premise on the cross term.* If |D_i| ≤ B, the expected charge is at most B²(1 + √(H−1))·E Σ s_i'A_i⁻¹s_i / 2. The scores have mean 0 given the past, so E Σw_i is at most H times the sum of the rows' own terms, and Cauchy gives the root. For the same reason B²/2 may be taken off D_i² in the cross term first, which halves it; without that the factor would be 1 + 2√(H−1).
- *To a finite change of way.* Take the whole history as the state, writes included. With the worth of the life actually lived, up to the end of the episode, the mixed term is C_i = Σ_l (P_σ − P_i)P_σ^{l−1}A^{life}_{i+l}(σ), and each later advantage is against what the learner would really do there, its memory having been written by σ's acts up to then. If the l-th term is at most γ_l r_i times the root of E_i r²_{i+l}, then E ΣC_i ≤ ΓW², and Γ < (1 − α)/2 is enough, with no term for how far the way moved meanwhile. The premise is now about laws over whole histories. These can remember every change, so a body that forgets its place does not prove it.

**A trace that ends itself** (Astra; refereed). L gives every earlier act of the episode a share of every later row, also when it no longer has any bearing. That is noise. Let t_i = c_i + s_i take the place of L_i in the step and in w_i, with c_i whatever was kept and c = 0 at the start. For any rule of keeping, the identity gains exactly

    Σ_{i<H−1} (t_i − c_{i+1})'(u − u_{i+1}) D_{i+1}

on the right (random paths, same check). Keep c_{i+1} = E[t_i | Z_{i+1}], where Z holds the place, u, A, h and whatever else the rest of the episode depends on, so that given Z the trace t_i says nothing more about D_{i+1}. Then the added term has mean 0. (The rest of the episode uses c_{i+1}, but that is itself fixed by Z.) So what is kept is what the present still tells about the scores of past acts, and no λ is set. If h leaves D with mean 0 at every Z, that is, if h is the worth of the lived life, nothing need be kept. This is close to expected eligibility traces (van Hasselt et al., 2021), there for learning values, here for scores of acts and with no discount or λ.

- *What it needs.* The mean of incoming scores given the present is a law backwards in time. An agent would have to learn it from its rows, and an error in it costs the displayed pairing. Z holds the weights u, which are themselves written by t_i and are never met twice in one life. So the exact mean cannot be counted up from rows, and may keep almost all of t_i. Leaving u out of Z makes it learnable, but the added term then need not have mean 0.
- *The bound by parts carries over in the mean,* with c_i in place of L_{i−1}, if Z also fixes the law of D_{i+1}²: given Z, the mean of t_i'A_i⁻¹t_i is at least c_{i+1}'A_i⁻¹c_{i+1}. The difference is the scatter of t_i given Z, and that is what is saved. For a trace kept by any other rule it is not shown.
- *What it leaves out.* All of this stops at the end of the episode. The worth of an act for what later episodes learn is not in it.

**The one objective does not ask for a spread** (Astra). Given the history, a coin says nothing about the body, so a random act is worth at most the best single act. Random acts are optimal only when almost all of them are. This is for the exact belief; it says nothing about a wrong law or a worst case. A spread kept everywhere is therefore a restriction we would add. The passages above say what can be read from variation that is there, not that it should be.

What the objective does set is how far to depart. Take a reading x·v'θ + noise of variance s² along a given direction v, belief covariance C, and later uses fixed in advance, each worth ½ of a squared slope error over the bend. Let k = v'Kv, c = v'Cv and b = v'CBCv, with B = Σ L_j'K_j⁻¹L_j over the later uses. Depart from an act that is best for now and inside the motor limits, with its own level known. If no other news will come, the net gain of departing by x is ½[b x²/(s² + c x²) − k x²], and the best size is

    x² = [s√(b/k) − s²]₊ / c.

It is zero once b ≤ k s², that is, when what is left to learn no longer pays. Other news can move it either way. News of the same thing lowers it, possibly to zero. News that separates what this reading mixes can raise it: reading θ₁ says nothing of an independent θ₂, but does once θ₁ + θ₂ is known. Several departures together can also pay where one alone does not. A departure that also steers the body to other places is not covered.

*The size comes from the objective, and the sign can be a coin at no cost* (lead). Inside the motor limits both signs are equally good in this calculation, so choosing between them at random loses nothing. Under the exact belief it also adds nothing. It buys a reading that needs no model: with sign ς and any baseline fixed before the act, ςe/x has mean [q(m+xv) − q(m−xv)]/(2x), the mean slope of the true body's q along the departure. An even bend drops out. One such read is noisy, by the noise and the baseline's miss over x, so many must be summed. At a motor limit this fails as written. Divide by the distance between the two acts issued, not by 2x; the read is then the mean slope between those acts, and the bend no longer drops out. If the mean sits on the limit, the outward sign issues the same act and teaches nothing, and the inward one has a first-order cost, so there the coin is not free. Where steering breaks the tie between the signs, the coin does cost something.

Two limits of the coin (Astra).

- *The step still works with it, along the direction tried.* Use ĝ_i = b'ςe/x and H_i = (κ/2)b'b, with b the change of the mean act along v per change of the weights. The bound above then holds along v, with an extra charge of at most M₃²x⁴/(36κ) a turn if the third derivative of q along v is at most M₃ and both acts are inside the limits. With an error ε_i in h as well, the two share the one half bend: (ε_i + M₃x²/6)²/κ. Told the body, the departure itself still costs up to K̄x²/2, with K̄ the largest bend, even where both signs tie under the belief.
- *What is not tried is not read.* If the best way differs from today's in a direction z across v, the bound gains ∇q·z − κ|z|²/2 a turn. That can add up over the whole life, and no sharing of contexts removes it. Drawing v at random, by a known law that reaches every direction, reads them all, at the price of a rarer read of each. It is free only if those choices tie too.

**What news is worth, priced by the learner's own later mistakes** (exact form by Astra, weighting by ours; refereed). One place, pay aθ − κa²/2 + noise of variance s², no motor limit, u* = θ/κ. The act is the guess m_i ± x_i with a fair sign and sizes x_i fixed in advance. The baseline is the true mean of the two pays. No agent has that, for it holds m_iθ; a baseline fitted to earlier rows adds its miss to the noise, which fades. A departure costs κx_i²/2 now. It makes every later guess better. For the step above, A_i = A_{i−1} + κ, the errors add up exactly: A_i(m_{i+1} − u*) = A_{i−1}(m_i − u*) + η_i/x_i, with η_i the row's noise. So over T turns (0 to T − 1) the loss against an agent told θ is exactly

    a start term  +  (κ/2) E Σ [x_i² + W_i s²/x_i²],    W_i = Σ_{j=i}^{T−2} A_j⁻²,

and the best size is x_i² = s√W_i. (On the last turn W = 0: no departure and no read.) Nobody sets the price of news: it is what this learner will itself lose later. Without an announced end let the sum in W_i run on for ever. It converges, so the size is still defined, about s/(κ√i). This does not undo the statement that a life without an end has no worth of its own. It changes the aim: the *loss* against the told agent has a rule within a constant factor of the best at every T, and to ask for that is a choice. The rule is best for no single T, and not quite the best of its own form: √(2/3) times that size gives √(8/3) = 1.63 below instead of 5/3.

*Reads should count by what they tell.* The step above counts a bold and a timid departure alike. A read made at x has variance s²/(κ²x²), so weigh it by x². The loss is then about (κ/2)Σ[x_t² + (s/κ)²/X_t] with X_t = Σ_{i<t} x_i². With the end known the best is to depart early, up to X = (s/κ)√T. With no end known, X_t = (s/κ)√(2t) is the best of all rules in this formula, if a rule is judged by the largest loss/√T it keeps coming back to. *Proof.* In units with s/κ = 1 let I = Σ1/X_t = y√T. If X + I ≤ C√T from some T on, then T·dy/dT ≥ 1/(C − y) − y/2. For C < 2√2 the right side stays above a positive number, so y would pass C, which it cannot. C = 2√2 is the √2 of the table. Sizes that depend on the tape do no better, as the mean of 1/X is at least 1 over the mean of X. The price from an endless sum does not carry over to these reads: 1/X_t² falls like 1/t and its sum has no limit.

| reads | end | limit, in s√T | T = 100 | 1,000 | 10,000 |
|---|---|---|---|---|---|
| alike | known | π/2 | 1.45 | 1.53 | 1.55 |
| alike | not known | 5/3 | 1.55 | 1.63 | 1.65 |
| by what they tell | known | 1 | .93 | .99 | 1.00 |
| by what they tell | not known | √2 | 1.17 | 1.29 | 1.35 |

(`checks/news_priced_by_own_later_mistakes.py`.) The 1 is the same number as the leading loss of the Bayes-optimal agent found above for bodies inside the limits. But that was for an *unknown* level. With the level known, as here, an act a ≠ 0 tells θ by itself, and the optimum's loss has no √T term: the best guess, kept at least √(s/κ)/t^¼ away from 0, lost .61, .46, .32 and .19 times s√T at T = 100 to 100,000. The comparison holds where the level is unknown and the baseline is fitted to earlier rows. The learner that knows the end then lost 1.03, 1.06 and 1.01 times s√T at T = 100, 1,000 and 10,000, so it appears to reach the optimum's leading term. That it stays within √2 without the end is then expected, not proved.

- *A is not a belief.* It adds up bends whatever was tried. What is known about θ grows with x². The two can give opposite answers to whether trying still pays.
- *How far this goes.* One place, one slope, baseline and s known, bend known, no motor limit. With early departures as large as (s/κ)√T in total, limits will bind in short lives. Where today's act changes later noise or places, this size need not be the best.

**The same at a motor limit, level unknown** (Astra; refereed). Acts lie in [−1, 1], pay is m + aθ − κa²/2 + noise, and m and θ have one joint Gaussian belief. An act pair with mean c and variance v is feasible exactly when |c| ≤ √(1 − v). So let u_i be the writer's centre, itself without limit, c its nearest feasible mean, and take two acts a₊, a₋ with that mean and variance. Near a limit they become a rare long departure inward; at |c| = √(1 − v) exactly the acts are the two limits themselves. With t = a₊ + a₋ − c, which may be anything from −1 + v/(1 + c) to 1 − v/(1 − c), y the pay with the known bend added back, and B predicting m + tθ,

    (a − c)(y − B)/v

has mean θ in the true body whatever B is, and variance (s² + Var(m + tθ))/v under the belief. t is chosen in its feasible range to make that smallest. Let φ be the best told pay apart from m. Keeping means within r = √(1 − v) costs at most vφ, since r times the told best act is allowed and earns at least r²φ. Moving to the nearest feasible mean never raises the rest of the loss above (κ/2)(u_i − u*)², also when u_i or u* is past the limit. So the loss, averaged over the belief it starts from, is at most the start term plus

    E Σ [(κ/2 + φ̄_i)v_i + κW_iS̄_i²/(2v_i)],    v_i = min(1, S̄_i√(κW_i/(κ + 2φ̄_i))),

with φ̄_i the belief's mean of φ and S̄_i² = s² + the larger of Var(m ± θ). v_i makes its own summand least. It may depend on the past, because each read's error has mean 0 given the body and the past, and W_i does not depend on the tape. The belief must be the exact one, with s and κ right. This is of order √T for every T, with no horizon given, also for bodies whose best act lies past the limit. For long lives the bound tends to (5/3)s√T times the mean of √(1 + 2φ/κ), here 2.20. In the check it is worked out from the beliefs met along the writer's own lives, so it is an estimate of the bound's mean, not a number known beforehand.

| centre | turns | loss in s√T | best act inside | past the limit | bound |
|---|---|---|---|---|---|
| the writer's | 100 | 1.52 | 1.51 | 1.56 | 2.66 |
| the writer's | 5,000 | 1.43 | 1.59 | 1.11 | 2.33 |
| the belief's mean | 100 | 1.35 | 1.31 | 1.43 | same |
| the belief's mean | 5,000 | 1.26 | 1.36 | 1.05 | same |

(`checks/news_at_a_motor_limit.py`.) Past the limit this is still a waste, and it does not fade: the rule goes on losing about s√(|θ|T/(2κ)) there, .86 s√T on average over the check's bodies. The optimum for an announced end has no √T term on such bodies, on average over them, so settling there should come sooner than this rule allows.

*The belief's own mean has the same bound* (Astra; refereed). On the tape it lives, run the writer above as a shadow, fed the same reads. The shadow's error adds up as before, whichever centre made the acts, because each read has mean θ about any centre. Given v, the belief's mean clipped to the feasible range earns the most expected pay this turn, so it loses no more than the shadow's centre would under the same belief. The formula is the same, with φ̄_i and S̄_i met on its own tape. This does not say it beats the writer when each lives its own tape.

**Spend on trying what not knowing still costs** (Astra; refereed). Let one context with d act directions come back every turn. Scale acts by K^½ and count pay in units of s/2, with s the read's noise. Let B be s times the precision of what is known about the best act. A departure of squared length sx along v costs x and is counted as giving B + x vv'. Not knowing costs tr B⁻¹ a turn. All that follows is about this ledger; what it leaves out is said at the end. The rule is

    x = tr B⁻¹,   along the direction least known.

So each turn the agent spends on trying exactly what it now expects to lose by not knowing. For every start B₀ > 0 and every number of turns n, its total is at most 4 times that of the best plan told n, also if plans may look at outcomes, since in the ledger outcomes do not change B and the bounds below hold on every path. As n grows the ratio goes to √2, and no rule that is not told n can stay below √2 for good.

*Proof of the 4.* Let b_1 ≤ … ≤ b_d be the start eigenvalues, r = √n, D = Σ(r − b_j)₊, R* = Σ 1/max(r, b_j) and T = Σ_{i≤n}Σ_{j≥i}1/b_j. Any plan pays at least D + nR* (let it buy everything first, then share the purchases out best over the eigenvalues), and at least T (each purchase has rank one, so after i − 1 of them the j-th least eigenvalue is at most b_{j+i−1}, and tr B⁻¹ ≥ Σ_{j≥i}1/b_j, which is 0 for i > d). The rule pays 2Σx. The rule keeps the eigenvectors of B₀, and x never rises. Take a purchase x that raises the least eigenvalue m; ties may be broken in any way. If m ≥ r, x ≤ R*. If m < r and x ≤ r, the part below r is charged to D, and the part above is at most xm/r ≤ R*. If m < r < x, all purchases before were larger than r too. Each lifted its direction above r > m, so none was bought twice, and at turn i the i − 1 least directions have been bought. Those now add at most R* to x, and the rest Σ_{j≥i}1/b_j. So Σx ≤ D + nR* + T, at most twice the best.

*Proof of the √2.* Under the rule the eigenvalues even out, so β = tr B grows by d²/β a turn, β ≈ d√(2n), and the total is 2β. The best plan told n pays about 2d√n. For any rule not told n let a = limsup E tr B_n/√n. As tr B⁻¹ ≥ d²/tr B, and by Jensen, not knowing has cost at least about 2d²√n/a by turn n. At the turns where E tr B_n is near a√n the total is then at least about (a + 2d²/a)√n ≥ 2√2·d√n. If a is 0 or without limit the ratio is unbounded.

In exact runs with d from 1 to 60 and starts from 10⁻⁵ to 10⁴ the ratio to that lower bound was never above 2.9, and 1.41 to 1.42 after 100,000 turns from even starts of 1 (`checks/spend_what_you_still_lose.py`). From most nearly unknown or very uneven starts it is still about 2 there. With b small the first purchase is 1/b, which can be far more than the whole life needs, or than motor limits allow; the 4 holds because the first turn costs 1/b anyway.

*It cannot hold for every sequence of places* (Astra). Let k turns come where a read is cheap, then k³ turns that each matter 1/k as much and teach 1/k as much for the same cost. A plan told the length k spends about √k, so a rule within a fixed factor at turn k has spent only order √k. Over the long life it then pays order k^1.5, where a plan told of it pays about 2k. The cheap chance has passed. So without a known length something more must be assumed. That chances to learn come back at a like price would remove this example. Episodes of one task from like starts may give that. It is not shown for places that shift as the agent learns.

*What the ledger leaves out: what the mean act itself teaches.* It counts only departures from today's best guess.

- *Level known.* Then an act teaches by its distance from 0, not from the guess, and the ledger is far too dear. The rule with the exact belief then lost .61, .39, .24 and .18 times s√T at T = 100, 1,000, 10,000 and 40,000 (one place, κ = s = 1, best act about 1 ± 1), while the ledger says 1.33 to 1.41. The rule still works, but the best plan does better than the ledger's best, and no factor 4 against it is shown.
- *Level unknown.* This is the case the ledger is about. An act then teaches by its distance from the centre of all acts so far. The guess wanders, and that teaches for nothing, by an amount of the same order √n as what is bought. In one place the rule with the exact belief lost 1.19, 1.21, 1.24 and 1.24 times s√T, not 1.41; leaving out chance in the precision, the count is √(3/2) = 1.22. So √2 is the least limit in the ledger, not in the body. Against an announced end the leading loss of the Bayes optimum is still s√T there. That the ledger's best is a lower bound for real plans at every finite n is not shown, so neither is the 4.

*Also not covered:* s and K are taken as known, there is no motor limit in the d-direction form, and acts do not steer. The balance is a rule with a proven factor in its ledger, not something derived as the Bayes optimum.

**The same rule with shared weights and changing places** (Astra; refereed). Row i has L_i = K_i^½J_i with k act directions, noise s_i, and belief precision Λ_i on the weights. Not knowing costs r_i = tr L_iΛ_i⁻¹L_i' this turn. The agent departs by a size with |z_i|² = r_i, along the act direction least known at that place, and Λ gains L_i'z_iz_i'L_i/s_i².

All of this passage is in the ledger of the last one: only departures from today's best guess count as reads. News that comes free as the guess wanders is left out. So is a cost: a read at a new place needs the level there, and what is not known of that level has to be counted in s_i. So "best" below is the best in the ledger, not the best for the body.

*How far from the best it was can be read afterwards,* for any places given in advance. Let C be the last covariance, M = ΣL_i'L_i, M_{>j} the part of it after row j, U = tr CM, B = tr CMCΛ_start, and G the largest over j of ‖L_jCM_{>j}CL_j'‖/s_j². Then every plan, also one told all, costs at least 2tU − t²B for each t with t²G ≤ 1. So the rule's ratio is at most 2(Σr_i/U)·max(1, √G). *Proof.* tr LΛ⁻¹L' ≥ 2 tr LZ − tr Z'ΛZ for any Z. Take Z = tCL_i' and collect each of the plan's purchases. A purchase z at row j enters as −t²z'L_jCM_{>j}CL_j'z/s_j², at most t²G|z|², which its price |z|² covers. For the ratio take t = min(1, 1/√G) and use B ≤ U, true because CΛ_startC ≼ C. The proof works for any fixed C; the rule's own last one is just a good choice.

*If chances come back* there is a bound beforehand. Suppose that in every block of m turns aI ≼ ΣL_i'L_i ≼ bI and s₋ ≤ s_i ≤ s₊. With R₀ = tr Λ_start⁻¹, at every number of turns the cost is at most

    (2 + 8k²) b R₀  +  (16/√3) k m (b/a)² (s₊/s₋) × (the best plan's cost).

The rule does not need m, a or b.

*Proof.* Write R_i = tr C_i for the covariance before row i, and h for the top eigenvalue of L_iC_iL_i', with v its direction, so r_i/k ≤ h ≤ r_i. A purchase lowers R by r_i|C_iL_i'v|²/(s_i² + r_ih). By Cauchy |C_iL_i'v|² ≥ h²/b, so the drop is at least r_i³/[bk²(s₊² + r_i²)]. Let U be the sum of r_i over a block (here not the U above). Then aR_end ≤ U ≤ bR_start, and by Hölder R drops by at least U³/[bk²(ms₊ + U)²].

1. Blocks with U ≥ ms₊ drop R by at least U/(4bk²) each, so together they have U-sum at most 4bk²R₀.
2. In the others R drops by at least δR_end³ with δ = a³/(4bk²m²s₊²). There R_end < ms₊/a, so δR_end² < ¼, and 1/R² grows by at least 3δ/4 a block. With n full blocks lived their U-sum is at most b(R₀ + 4√(n/(3δ))).
3. An unfinished last block still has U ≤ bR_start. It goes under 1 if U ≥ ms₊, and otherwise is the last term of the sum in 2.

So the rule pays at most (2 + 8k²)bR₀ + 8b√(n/(3δ)). A plan that spends X in all ends with C ≽ C_start/(1 + bXR₀/s₋²), so it pays at least X + naR₀/(1 + bXR₀/s₋²), and that is at least the smaller of naR₀ and s₋√(na/b). In the second case the root term is at most the stated multiple of it. In the first, use U ≤ bR₀ in every block of 2 instead.

The start charge cannot be dropped. Let two rows take turns for ever with one weight, L = ε and then L = 1, s = 1, and start precision ε². Here a = b, so the factor in front of the best plan is fixed. But at turn two the rule has paid about 1/ε², and a plan that buys at the first row about 2/ε: 50 times less at ε = .01. (With a start still far less known the rule buys enough at once, and the ratio is about 2 again.)

*For any places at all, also places its own acts lead to* (the referee). Suppose only ‖L_i‖² ≤ b and s_i ≤ s₊. After T turns the rule has paid at most

    4k²bR₀  +  2s₊√(kTΓ/ln 2),    Γ = log det(Λ_T Λ_start⁻¹) ≤ p log(1 + T(bR₀)²/(p s₋²)),

p the number of weights. *Proof.* Rows with r_i ≥ s_i lower R by at least r_i/(2bk²) each, so their sum is at most 2bk²R₀. For the others x = r_ih/s_i² ≤ 1, so log(1 + x) ≥ x ln 2 ≥ (r_i/s_i)² ln 2/k. The logs add up to at most Γ, and Cauchy gives the root. Nothing is asked of the order of the places, so it holds on every path. This is a cost of order s√(kpT log T), not a ratio: where a chance passes, a told plan can still pay far less.

- *From the ledger to pay.* If L_i, K_i and the reads are those of r + V^σ(next), σ the told best way, the ledger is twice the pay lost against σ, up to the ends: the worths telescope along the places really lived, wherever the acts led. The agent does not have V^σ. With a guess in its place the misses come on top (the ε_i and C_i above), and this bound says nothing of them. It also takes the law of the reads as linear with Gaussian noise. If the places themselves tell something of the weights, that needs its own argument.
- *What goes wrong at the start.* The first term needs one b for the whole life. While little is known the rule departs by |z|² = r_i, up to bR₀. In a body where acts move the place, that can carry it to places with larger L_i, where the bend is no longer the assumed one, or past the motor limits, where the departure cannot be made in full. Then b is not a constant but is set by the agent's own early acts. A start that is safe, or prior knowledge that keeps r_i below s_i, has to be supplied; the root term is not the problem.

*On HalfCheetah places.* Two saved lives of 40,000 turns, places taken as given, equal bend and noise everywhere, six act directions (`checks/certificate_on_visited_places.py`, cut to the first 40,000 rows; on all 100,000 the first line reads 2.7 and 2.8, shuffled 2.6 and 2.9):

| features | start precision | cost over best, at most: life 1 | life 2 | rows shuffled |
|---|---|---|---|---|
| linear, 18 | 1 | 2.4 | 2.6 | 2.3, 2.7 |
| linear, 18 | .01 | 7.1 | 7.4 | |
| random tanh, 49 | 1 | 1.8 | 2.1 | 1.9, 2.0 |
| random tanh, 49 | .01 | 5.4 | 5.7 | |

So on these tapes the rule was never far from the best in the ledger, and the numbers do not tell the lived order from a random one. They are upper limits, so they cannot show that the two are equally good. From start precision .01 the first 100 rows take about 70 in 100 of all that is spent with linear features and 47 with tanh, so there the start is the main cost. From start precision 1 they take 3 to 5 in 100. This says nothing about how much pay such an agent would get: the places are those another agent went to, and its departures would have changed them.

**When acts move the places: a bound on real pay lost, wherever the acts lead, for a narrow class of bodies** (Astra; refereed). Here nothing is compared in a ledger. The loss is against an agent told the body, over the real life, whatever places its own acts take it to. The proof is right. The premises are the hard part, and few bodies meet them all (see *Which bodies meet the premises* below).

Let one unknown θ hold what matters. Premise 1: told the body, the worth of act a at the place lived is some number V*(place, θ) less ½|K_i^½a − L_iθ|², with later turns counted in, ‖L_i‖ ≤ M at every place it may reach, and k act directions. So the best act is linear in θ, the bend K_i does not depend on θ, and there are no motor limits in reach. Let C_i be the covariance of θ under the *exact* belief, r_i = tr L_iC_iL_i'. The agent takes the belief's mean act and departs from it by ±√r_i along the least known direction v_i, the sign by a coin. Then the expected loss is exactly E Σ r_i, half from not knowing and half from trying, because the told worths telescope along the life really lived. Premise 2: by some later time, at most q turns on, the rows hold a number Z_i with

    Cov_i(θ, Z_i) = √r_i C_iL_i'v_i   and   Var_i Z_i ≤ S_i² + r_ih_i,   h_i = v_i'L_iC_iL_i'v_i.

Then for every λ > 0 (it is only in the proof)

    pay lost  ≤  2qkM² tr C₀ + 2kλM²T + 2√(q k log det(I + C₀/λ) · E Σ S_i²).

S_i² may depend on the past, but must be known before act i. With S bounded and λ ~ 1/√T this is of order √T up to a log, for any sequence of places, steered or not. The Bayes-optimal agent earns no more than the one told, so this bounds the loss against it too.

*Proof.* The exact belief at i + q knows Z_i and more, and on average no guess of θ beats it. So a linear guess of θ from Z_i shows, whatever else made C fall, E_iC_{i+q} ≼ C_i − r_i C_ib_ib_i'C_i/(S_i² + r_ih_i), b_i = L_i'v_i. As v_i is a top direction, h_i ≥ r_i/k. Where r_ih_i ≥ S_i², the trace falls by at least r_i/(2kM²) on average. Elsewhere, if r_i > 2kλM², log det(I + C/λ) falls by at least r_i²/(4kS_i²). Both can only fall on average, so each fall is counted at most q times. Add up, with Cauchy for the second group, and charge the small r_i directly.

**Lived pay is such a reading, with no worth learnt** (Astra; refereed). Suppose also, premise 3, that under the belief at each turn, on every history that can come up, the third central moments of θ are 0, as for a Gaussian. Let ℓ_j be the real loss of turn j. Then E_jℓ_j = r_j and E_j[θℓ_j] = m_jr_j: how much is lost says nothing on average about θ. Take

    Z_i = ς_i [pay lived from i to the end of the episode + Σ_{j>i} r_j − B_i],

with ς_i the coin and B_i any number fixed before the act. The pay lived is the told worth of act i less the later real losses. In the covariance with θ these can be exchanged for the r_j, which cancel. This is allowed although ς_i moves everything after it: ς_i is part of the history before act j, so take the mean given that history first, where ℓ_j − r_j has mean 0 and no covariance with θ. What is left is √r_iC_iL_i'v_i. So premise 2 holds with q = H. No critic, no held way and no mixed term enters the bound. But Z_i is a device of the proof. The agent acts on the exact belief about θ from all its rows, and for that it must know the law of the body up to θ.

*Which bodies meet the premises* (the referee).

- *The class is not empty.* Let x⁺ = Ax + B·Rot(x)a + w with B unknown, Rot(x) a known turn of the act that depends on the place, pay c'x⁺ − ½|a|², and episodes of H turns. Told B, the worth is linear in x, the best act is Rot(x)'B'λ_t, and the belief from all landings is exactly Gaussian. Acts pay only through later places, and they move the places. With H = 5 and four unknowns the rule's real pay lost was 37, 73 and 171 after 100, 1,000 and 10,000 turns, equal to the sum of told losses and, within error, to Σr (38, 75, 174). The bound gives 2,700, 7,900 and 26,000. Without trying it lost 45,000. Cov(θ, Z) at the first act was 6.31 and 6.08 where 6.31 and 6.11 are claimed.
- *It is narrow.* If pay and landing are linear in θ with Gaussian noise, premise 3 holds. But then what knowing θ is worth at a place, ½|L(x)θ|², is part of V*. If the acts could lead to places where it is larger, the told worth of an act would hold a term quadratic in θ, and premise 1 fails unless something cancels it. So the acts may move the places, but not towards places where knowing θ pays more. In the body above |L(x)θ|² is the same everywhere.
- *The other way out breaks premise 3.* With pay −½|a − L(x)θ|² premise 1 holds for any known steering. But the pay seen is then quadratic in θ, and the belief is skewed. With one weight, episodes of 3 turns and the exact belief, Cov(θ, Z) was .52, .44 and .61 of a claimed 1.00 at pay noise .3, 1 and 3; the skew accounts for the gap.
- *Premise 3 is close to saying Gaussian.* With one weight and reads linear in θ with Gaussian noise, a third moment of 0 after every outcome forces an exactly Gaussian belief. That belief has no bounds, so with real motor limits the told best act is out of reach with some chance and premise 1 fails. Strictly, then, no body with motor limits and such reads is covered.
- *It bears some skew.* If Cov_i(θ, Z_i) = √r_iC_ib_i + e_i, with e_i at most half of the first part both in plain length and in the metric (λI + C_i)⁻¹, the proof goes through with the first term of the bound 4 times and the last 2 times as large. That e_i is that small has to be shown for a given body. A like allowance for premise 1 is not worked out.

*Check* (`checks/spend_while_acts_move_places.py`: one-turn reads, q = 1, a new level every turn, 16 unknowns, 2 act directions). "Lost" is against the best act *for that turn's pay*. In the steered rows the best pay of a turn, ½|Lθ|², differs from place to place, so an agent told θ would also steer towards better places. That is not counted, premise 1 does not hold for the whole life, and these rows test the bound on Σr, not the real pay lost:

| places | turns | lost | sum of r | bound | lost with no trying |
|---|---|---|---|---|---|
| moved by the acts | 1,000 | 103 | 107 | 935 | 422 |
| moved by the acts | 10,000 | 277 | 281 | 3,164 | 4,218 |
| least known, from the belief | 1,000 | 168 | 169 | 935 | 1,129 |
| least known, from the belief | 10,000 | 324 | 323 | 3,164 | 11,289 |

- *The log is not slack of the proof.* One weight, start precision 1, L_i² = ρ(1 + ρ²)^i with ρ = ½√(log T/T): then r_i = ρ at every turn, and the rule pays ½√(T log T).
- *What carries the weight now.* The best act must be linear in the unknowns, on features fixed before the turn, and the told worth must be exactly quadratic in the act with bend K, which must be known. A body with two gaits breaks this. Early on r_i can be large, and then the acts tried are far out, where this is least likely to hold.
- *The belief must be exact.* m_i and C_i are those of the true posterior given everything seen. The theorem says what such an agent loses, not how to compute it. This is where the law of the body comes in again, which the lived pay seemed to make needless. A network's weights are not shown to give it.
- *The bound can be large.* S_i is the scatter of a whole episode's pay about B_i, and q = H enters under the root. It can be bounded: if each turn's pay is within ±ρ and |B_i| ≤ Hρ, then S_i ≤ 5Hρ, as the later r_j sum to at most 2Hρ on average from any turn on. That makes the root term of order H^1.5·ρ√(kΓT), with Γ the log det. (Pay with bounds again cannot go with an exactly Gaussian belief.) A good B_i and a belief that uses each row as it comes make the real loss smaller. The bound does not show by how much.

**A writer that can be run, for any places** (lead; refereed). The bounds above ask for the exact belief. Tracking only means and covariances is not a safe stand-in (Astra). Let θ = (0, ±1/√p) with chance p and (±1/√(1−p), 0) otherwise, signs fair, and read θ₁ exactly. If it is not 0, the next place reads θ₂; if it is 0, nothing does. The linear filter then reports a variance of θ₂ that averages p, while its squared error averages 1. What was seen chose what is seen next.

The coin alone repairs this. Use only signed reads

    y_i = ς_i(reading − B_i) = √r_i b_i'θ + ξ_i,   b_i = L_i'v_i,
    Λ_{i+1} = Λ_i + r_ib_ib_i'/S²,   m = the ridge mean,   r_i = tr L_iΛ_i⁻¹L_i'.

Given the *body* and the past, ξ_i has mean 0 by the coin, whatever the level at that place is and however it depends on past errors. Its size is another matter. ξ_i is the noise plus ς_i times all that the coin does not change: the level, and also the mean act's own part m'L'Lθ, less B_i. So a wild m makes large noise, which makes m wilder. The writer needs a ball known to hold θ, and m moved to its nearest point in Λ, which never raises the error. Then S is bounded by the sizes of the level, L and the ball. Let the tails of ξ_i be no heavier than a normal's with that known S, and let the bend be known. If the true scale is c times the S used, the part of the bound under the second root below grows c times; an S too large only makes the agent try more than it need. The self-normalised bound of linear bandits (Abbasi-Yadkori et al., 2011) then holds for places chosen in any way from the past. With chance 1 − δ, at all turns,

    |θ − m_i| in Λ_i  ≤  √β_i = |θ − m₀| in Λ₀ + √(log det(Λ_iΛ₀⁻¹) + 2 log(1/δ)).

If told the body the loss of a turn is ½|a − L_iθ|², its mean over the coin is ½|L_i(m_i − θ)|² + r_i/2 ≤ (1 + β_i)r_i/2. Whether the bound holds at turn i is settled before the coin of turn i, so the mean may be taken on the lives where it has held so far. The other lives, a share δ, are not counted. As β_i is itself of order p, and Σr_i of order S√(kpT), the loss of this rule is of order S·p^1.5·√(kT) up to logs, a factor of up to about p above the exact belief. Departing by β_ir_i in place of r_i brings it to S·p√(kT) and the factor to √p: then the loss of a turn is at most β_ir_i, and Σ√β_i·r_i is at most S√(kTΓ/ln 2) plus a start term. The first rule reaches the same order too, times √χ, if Σr_i|L_ie|² ≤ χΣr_i(b_i'e)² for its errors e (Astra). With one act direction χ = 1. Trying the least-known direction does not by itself make χ ≤ k. No prior over bodies has to be right, no moments have to vanish, and places need not come back.

*Without tails or δ* (the referee, by the energy step of the next passage). For one-turn reads it is enough that the variance of ξ_i given the past is at most S². With W = |m − θ|² in Λ and Γ the log det,

    E max W ≤ W₀ + Γ + 4√(W₀ + Γ),

and the mean loss is at most ½(1 + E max W) times the largest Σr_i. This also carries a motor limit. Take one joint, or joints with a diagonal bend tried one at a time, and let the told best act be inside. Use the two feasible acts with mean c and variance v = min(1, r) from above, and read (a − c)(reading − B)/√v. Its mean is √v·b'θ, and its variance stays bounded, though near a limit it is rarely very large. No belief is Gaussian here, so the clash with premise 1 is gone. The cut mean costs at most v times the best told gain, and the turns with r > 1, which are at most of order log T, cost no more than the box allows. In 300 lives of 10,000 turns with places aimed at the true error the loss was 475 (p = 4) and 781 (p = 12), and max W averaged 1.4 and 1.9 (bound 28 and 55).

In 240 lives of 10,000 turns the bound on the error held in every one, also with places aimed at the *true* error and a level that flips with its sign. The loss was 10 to 37 times below the bound on it (`checks/runnable_writer_any_places.py`). The check leaves the mean act's own part out of the noise. The referee put it back, with S² = 9.25 and 3,000 turns: without a ball the bound failed in 37 of 100 lives at p = 36 and some errors grew without limit; with the ball it held in all. Without the coin it failed in every life at p = 4. The loss of the rule grew like p^1.2 there, and with β_ir_i like p^0.9, though at these sizes the second lost more in all.

- *What it still needs.* The reading must be of the told worth of the act: pay, plus what the best way would earn from the landing. Where an act only counts at once, pay will do.
- *With lived pay in its place* ξ_i also holds ς_i times the later losses of the episode. Their mean given the body is half the difference d_i they make between the two signs, and that is not 0. Such a drift moves the error by at most √(Σd_i²)/S in Λ. If d_i is only known to be no more than the later losses, this closes only if H√(kΓβ₀) is well below 1, with Γ the log det. As β₀ holds Γ itself, that is never so in a long life, however good the start. The next passage gets round it. Within an episode m and Λ must then be held. In the turning body above, the signed lived pay at the first act had mean −1.10 ± .01 with them held, where the told slope says −1.10, and −1.27 ± .01 when they were rewritten every turn.

**The same writer on lived pay alone** (Astra; refereed). The circle above can be broken by an energy term that the self-normalised bound throws away. Hold m and Λ fixed within an episode of H turns. At its end make one ridge update with the rows

    X_i = √r_i b_i'/S,    R_i = ς_i [pay lived from i to the end + Σ_{j>i} r_j/2 − B_i]/S,    m⁺ = m + (Λ + X'X)⁻¹X'R.

Let z = X(m − θ), ε = z + R and W = |m − θ|² in Λ. Then exactly

    W⁺ − W  =  −Σz_i² + 2Σz_iε_i + |X'R|² in (Λ⁺)⁻¹.

If |R_i| ≤ Q always, the last term adds up to at most HQ² log det(Λ_end Λ_start⁻¹). (An episode's rows and pay depend on each other, so here a bound on the variance alone would not do.) Let d_i be the mean of ε_i given the body and the past: the trace that sign i leaves on later losses. If

    Σ E|z_id_i| ≤ γ Σ E z_i²   with γ < ½, up to every episode,

then Z = Σ E z_i² is at most (W₀ + that bound)/(1 − 2γ). What is left of z_iε_i has mean 0 given the past, and its sums over whole episodes form a martingale with variance at most HQ²Z. So

    E max W  ≤  W₀ + HQ² log det + 2γZ + 4Q√(HZ).

The expected pay lost is at most ½(1 + E max W) times the largest Σr_i. With Λ held in an episode the bound for any places changes only in its start term:

    Σr_i  ≤  kH(1 + kH)bR₀ + S√(kTΓ/ln 2),   ‖L_i‖² ≤ b,  R₀ = tr Λ_start⁻¹.

So the loss is of order H·S·p^1.5·√(kT)/(1 − 2γ) up to logs. Nothing has to be small at the start for this step, but γ < ½ is a real premise. No belief over θ enters, so no moments have to vanish either. A body with pay −½|a − L(x)θ|² and any steering, which the exact-belief bound had to leave out, is allowed here.

*What γ asks.* Told the body, the loss must be the quadratic of before. Then with e = m − θ and H_j = L_j'L_j,

    d_i = −e'F_ie/(2S),    F_i = Σ_{j>i} E_i[ς_i H_j].

So it is not steering that harms, but only a sign that changes how much later errors cost. If in every episode, given its start, Σ E F_i'F_i ≼ a² Σ E r_jb_jb_j', and |e| ≤ D, then γ = Da/2 will do, by Cauchy. It has to hold episode by episode, because e changes from one to the next. It asks that what a sign stirs up lies in the directions the same episode tries. And Da < 1 does ask for a small enough ball, or weak enough steering.

*Run on a body where acts pay only by moving the place* (x⁺ = Ax + B Rot(x)a + noise, B unknown, pay c'x⁺ − ½|a|²; 600 lives, `checks/lived_pay_runnable_writer.py`). No critic and no belief over bodies:

| H | size of B | turns | real pay lost | with no trying | Σzε/Σz² |
|---|---|---|---|---|---|
| 5 | 1 | 1,000 | 286 | 877 | .01 ± .03 |
| 5 | 1 | 10,000 | 1,007 | 9,024 | .01 ± .02 |
| 20 | 1 | 10,000 | 1,402 | 7,837 | .06 ± .11 |
| 20 | 3 | 1,000 | 4,837 | 6,005 | −.02 ± .05 |
| 20 | 3 | 10,000 | 20,350 | 59,861 | −.02 ± .04 |

- *These runs do not test γ.* In this body Rot(x) leaves |L_je|² the same at every place, so F_i and d_i are exactly 0 and the last column is noise about 0. It would also only show the signed sum, while the premise is on |z_id_i|. The referee ran a body where the sign does count: x⁺ = ½x + g·a + noise, pay −½(a − L(x)θ)² + noise, six cosine features, H = 4, d_i from paired runs with both signs. Σ|z_id_i|/Σz_i² was .07 at g = ½, .16 at g = 2, and .17 at g = 2 with |θ| three times larger. That is under ½, though these d_i carry some noise of their own. The loss was 137, 144 and 290 after 10,000 turns.
- *The rate.* At H = 5 the loss grew 3.9 and 3.5 times for each tenfold of turns, where √T gives 3.2, so √T with logs is a fair reading. At H = 20 and size 3 it grew 7.5 and then 4.2 times and is not there yet.
- *What was given.* The form of the body and of the features, A, c, the bend, H, a scale S, bounded L, and a ball known to hold θ. Each episode starts afresh, and the told best act is never out of reach. The noise in the run is normal, so |R| ≤ Q holds only with high chance there. Without the ball the first try blew up: a wild m makes the pay of its own acts the noise of its next reads. So |R| ≤ Q is a real premise. It is where a safe start enters.
- *What it costs.* With the exact belief from all landings, the referee's run on a like body lost 171 in 10,000 turns at H = 5. The set-ups differ, but reading only signed episode pay is clearly dear.
- *Not covered.* Features learnt from the same pay, a best act that is not linear in θ, two gaits, and motor limits with episode reads (for one-turn reads see above).

**Motor limits in place of a known range** (Astra; refereed). Two premises of the last passage were hard to swallow: a ball known to hold θ, and |R_i| ≤ Q, which fails when a wild m makes the noise of its own reads. Real motors remove both. Two others stay: the features are fixed, and m and Λ are held within an episode. The objective asks for neither. They are assumptions of the proof.

*The step.* Put the noise of the reads about the *true* told slope in place of R: ε_i = R_i − X_iθ, z = X(m − θ). For the ridge update of one episode, with M = XΛ⁻¹X',

    W⁺ − W  =  |ε|² − |ε − z|² in (I + M)⁻¹.

Let h_i = X_iΛ⁻¹X_i'. By Cauchy a'Ma ≤ HΣa_i²h_i for every a, so (I + M)⁻¹ is at least the diagonal of ω_i = 1/(1 + Hh_i), and

    W⁺ − W  ≤  Σ [ −ω_iz_i² + 2ω_iz_iε_i + (1 − ω_i)ε_i² ].

ω_i depends only on the place at i and on the held Λ and S. So it is fixed before coin i, though the place came from earlier coins. (One common ω from the largest h of the episode would not be.) It is therefore enough that the mean of ε_i² given the past is at most Q². As Hh/(1 + Hh) is concave in h, Σ(1 − ω_i) over an episode is at most HΣh/(1 + Σh) ≤ H log det(I + M), and the last terms add up on average to at most HQ² log det. m does not enter this price at all, so nothing has to keep m small. ω_i is only in the proof, not in the rule. The premise on the drift comes in two strengths, both with γ < ½. Let Z = Σ E ω_iz_i².

- *Signed*, Σ E ω_iz_id_i ≤ γZ up to every episode. This bounds the mean at each fixed episode, E W_n ≤ W₀ + HQ² log det, and (1 − 2γ)Z by the same. It does not bound E max W.
- *Unsigned*, Σ E ω_i|z_id_i| ≤ γZ. Then E max W ≤ W₀ + HQ² log det + 2γZ + 4Q√(HZ) as before.

The signed one can still give the pay, without a maximum, if the reads cover the errors that cost: Σv_i|L_ie|² ≤ χΣv_i(e in the direction read)², with v_i the variance tried. As |L_ie|² ≤ W r_i, Cauchy gives E Σ|L_ie|² ≤ S√(2χZ·T·max_n E W_n), apart from the few turns with Hh > 1 or r above the motor limit. With one act direction χ = 1. With more, χ is one more premise.

*The reads.* Let told Q be a constant less ½|z − Lθ|², z = K^½a, acts in a box, and K diagonal. Start from the point of the box nearest to the told best by m, which is then plain clipping. For any convex set, with P the nearest point, |Pu − u*|² − |Pu* − u*|² ≤ |u − u*|², also when u* is outside. So what the mean act loses against the best act inside is at most ½|L(m − θ)|² ≤ rW/2. Pick the joint j with the largest variance, v = min(r, K_jj), move its mean inside ±√(1 − v/K_jj), and use two feasible acts with that mean and variance. The read is ξ_i[pay to go + |z_i|²/2 + Σ_{j>i}v_j/2 − B_i]/S. ξ_i itself can be as large as 2/√v near a limit, but its variance is 1 and the acts are bounded. So if places, level and noise have bounded second moments, the second moment of the read is bounded whatever m is, and that is all the step needs. B_i, here a running mean of past reads, must be fixed before the episode.

Moving the mean inside shifts it by at most v/K_jj. So the loss of a turn is at most rW/2 + v/2 + Fv/√κ, with κ the least bend and F the greatest distance from a point of the box to Lθ. F is not the width of the box: with Lθ far outside, each bit of trying costs more. The rule need not know F, but the bound holds it. Σr stays of order S√(kTHΓ) plus the start term. So real pay lost is Õ(√T) with no range for θ given, under the unsigned premise, or under the signed one with χ. This is for a fixed S. For an S learnt from past reads it needs limits on S from both sides that the proof does not supply. For a K that is not diagonal the nearest point must be taken in K, and the constants gain its condition number.

*What to take off a read* (Astra). For fixed rows and acts the baseline that gives the least noise is E_i[ξ_i²U_i], U the read before its baseline. For two acts that is p₋E[U|+] + p₊E[U|−], with the chances *swapped*. Any forecast f_j(a) fixed before turn j's coin may also be taken off, less its own mean over the coin: f_j(a_j) − Σp_{ja}f_j(a). For a turn j after i it has mean 0 whatever sign i was and whatever the body is, so a wrong forecast costs noise and never leaning. At the read's own turn, j = i, ξ_i times it has a mean, √v_i times the slope of f_i. That is known and must be put back. The error of a forecast *landing* may not be taken off in this way, since its mean given the body is not known. So a learnt body can sit in the baseline and in f without making the reads lean, if both are fixed before the coin. A bad one still raises Q, and with it the bound, so its second moment must be bounded. These are the two places shown to be safe here. That there are no others is not shown.

*Run* (`checks/lived_pay_in_a_motor_box.py`, 400 lives of 10,000 turns, two joints in [−1, 1], six unknowns, 15 s to a minute). "Turn" is the body of before with a quarter-turn that jumps with the place. There no sign changes what later errors cost, so γ = 0 by its form. In "gain" the place makes the act .3 or 1.7 times as strong, and γ is tested. The rule takes S from past reads, as the root mean square of their residuals. The first episode only sets S and the baseline. S = 1 is a number set by hand, far too small at H = 20, and is shown only for comparison. γ is the signed sum over the whole life, for the rule.

| body | H | size of θ | no departing | by hand, S = 1 | the rule, S from past reads | its γ |
|---|---|---|---|---|---|---|
| turn | 5 | 1 | 6,548 | 441 ± 9 | 581 ± 14 | .02 ± .03 |
| turn | 20 | 1 | 6,087 | 1,036 ± 69 | 1,154 ± 46 | .01 ± .03 |
| turn | 20 | 3 | 30,266 | 4,065 ± 461 | 5,379 ± 247 | .00 ± .02 |
| turn | 20 | 10 | 121,216 | 18,852 ± 1,805 | 47,064 ± 1,864 | .00 ± .01 |
| gain | 5 | 1 | 3,840 | 421 ± 18 | 697 ± 57 | .02 ± .02 |
| gain | 20 | 1 | 3,841 | 1,537 ± 82 | 1,377 ± 60 | .14 ± .05 |
| gain | 20 | 3 | 18,653 | 5,662 ± 247 | 8,482 ± 272 | .28 ± .06 |
| gain, steering ×3 | 20 | 3 | 18,653 | 6,866 ± 356 | 8,005 ± 302 | .42 ± .05 |
| gain | 20 | 10 | 77,189 | 22,596 ± 1,103 | 46,366 ± 978 | .13 ± .04 |

- *No blow-up*, though no range was given and θ was up to ten times the size the start expects.
- *γ is not free, and it passes ½.* 200 lives of 100,000 turns (argument `long`), the rule in "gain" with H 20 and |θ| 3, at 10,000 / 30,000 / 100,000 turns:

| steering | γ so far (each ± .06 or .07) | W | lost | power of T from 30,000 on |
|---|---|---|---|---|
| ×1 | .25 / .31 / .34 | 53 / 52 / 51 | 8,269 / 14,216 / 23,553 | .42 ± .01 |
| ×3 | .44 / .52 / .61 | 89 / 109 / 164 | 8,192 / 15,450 / 28,775 | .52 ± .02 |
| ×10 | .49 / .57 / .62 | 81 / 110 / 158 | 8,280 / 16,013 / 30,454 | .53 ± .02 |

  With strong steering the premise fails and the proof then says nothing. W does grow, slowly, and up to here the loss still grows about like the root. So the premise is sufficient, and these runs do not suggest it is necessary. They do not show what happens later, as γ is still rising.
- *Against S = 1 there is no clear order.* At 10,000 turns S = 1 lost less in eight of the nine rows, though not beyond error in the second. At 100,000 turns, on the same 200 bodies, the rule less S = 1 came to −4,596 ± 2,323 (steering ×1), −6,385 ± 3,371 (×3), −1,872 ± 3,143 (×10), −1,707 ± 641 (|θ| 1, ×3), and +6,188 ± 1,336 in "turn". So only the last two are clear, and they point opposite ways. In the first three S = 1 has the heavier tail, and which one loses less in a single life is close to even. A hand-set S that did well in some of these runs is no reason to set S by hand. With S = 1, m is mostly noise in "gain" (W up to 100,000). That also swells Σz², so its small γ (at most .11 at 10,000 turns) says little.
- *Why the rule is slow early.* Not because it departs less. By 10,000 turns it had tried 3 to 18 times as much variance as S = 1. But S² gives the start Λ₀ more weight, so m stays pulled to 0: at |θ| 10 it had .3 of the size of θ after 10,000 turns. A start weaker by S² did not repair this. It lost more in three of four cases and about the same in the fourth, as it then tries still more. Leaving the first residual out of S, which is taken before there is a baseline, changed nothing beyond error.
- *Taking off its own later departures hardly pays.* The writer's m already gives a forecast, f_j(a) = a'L_jm − ½|a|². With S = 1 it made things worse (up to 1.4 times), since m is mostly noise. With S from past reads it changed the loss by between −9% and +2%. So its own later departures are not the main noise in these reads.
- *Still given:* the bend, the form of the features, H, fresh starts, and a best act linear in θ apart from the box.

*Features that miss* (Astra). Let the told best act before the box be L_iθ + β_i. The loss at the mean act moves by at most D|β_j| at turn j. Here D is the width of the box. The signs of an episode are orthogonal, so by Bessel what β adds to the drifts has Σ E ω_iδ_i² ≤ D₀ = 2(v_max + HD²)ΣE|β_i|²/S². Then (1 − 2γ)Z ≤ W₀ + HQ² log det + 2√(ZD₀). A miss that stays the same size makes D₀ grow like T, so W is no longer held to logs. This shows how a miss enters the shared weights; it does not yet bound the pay lost by a constant times T|β|².


**Where lived pay alone stops** (Astra and lead; the false peak and the weak-steering bound refereed, the certificate checked by hand only). The premise on γ cannot simply be dropped.

- *A false peak.* Two turns, one unknown θ = 0 used at both, told loss ½m² where the turn counts. A larger first act leaves the place where the second turn counts. The mean push on m is then −m(1 + P(m)) − ½m²P'(m), the slope of the agent's own return −½m²(1 + P(m)), P the chance that turn 2 counts. It is 0 also at m = .54. From a start that is wrong and sure enough, a life stays there forever with positive chance and loses a fixed amount every episode. In 300 lives of 20,000 episodes (`checks/lived_pay_can_settle_on_a_false_peak.py`) the share still there was 90 to 100% from sure wrong starts and at most 4% from unsure ones. A scale S learnt from very few reads can throw a life onto that peak even from a right start (2 to 4%, the referee), so S has to be bounded below. Landing noise above about .067 removes the peak.
- *In general the push is not the slope of the own return.* It is the sum of (v_i/S²)b_iu_i'∇Q, Q for the way now held, which weighs turns and directions differently and can point the other way.
- *Weak steering is safe.* If a sign can matter later only through a noisy landing, no premise on γ is needed: W grows at most like T^{cp/2} and the loss like T^{½ + cp/2}, with c set by steering against landing noise, the largest loss, H and k. It says something only if cp < 1. In our bodies cp is in the thousands or more, so there it is weaker than the trivial bound.
- *A test on the agent's own rows.* The later losses that lean a read have a known form in θ, ½|L_j(m − θ)|², with m and L_j seen. Put into the read, they give an equation whose mean at the true θ is 0 whatever happens later. Sums kept apart by age give a region that holds θ at all times with chance 1 − δ, with no premise on γ. Taking out the span of the squared unknowns leaves an ellipsoid, and its width says whether the rows rule out a false peak. The last turn has no lean, so what it covers is read cleanly. In simulation this cut the share at the false peak from 90 to 15% in one case and left 100% in the hardest, where turn 2 is almost never met. A region gives no chances, so by itself it does not say how much to depart.

*Size on HalfCheetah.* The noise of the reads makes all of this moot at 1,000 turns: by the count S√(kpT) the loss would fall to a tenth of the pay after about 500 million turns (`WHAT_TEACHES_THE_SLOPES.md`, "How noisy lived pay is on HalfCheetah"). The far part of the pay has to come from a critic, and its error has to be bounded.

**One belief over the worth and the way, written from single rows** (Astra's identity, lead's test; refereed). Lived pay to the end is too noisy, and a critic that writes its own guesses as labels and never corrects them is not safe. In sure physics there is a third way. Let the told worth of the best later way be V*(x) = φ(x)'w + ½|L(x)θ|², and Q*(x, z) = φ'w + z'Lθ − ½|z|². With x' the landing really seen, the row

    pay + ½|z|²  =  (φ(x) − φ(x'))'w  +  z'L(x)θ  −  ½|L(x')θ|²  +  pay noise

holds *exactly at the truth*. V* stays unknown on both sides, so no guess is ever written as a label. No model of the body, no lived return, no coin, no γ and no held episode enter. Acts must still depart, or nothing separates the act slope from the level. Place and act may depend on the past in any way, if the pay noise has mean 0 given the past, the place, the act *and the landing*. At the last turn of an episode the landing terms are absent.

This is the optimal Bellman equation with a Q quadratic in the act, as in normalized advantage functions (Gu et al., 2016), fitted by its residual. With a Kalman write it is close to Kalman temporal differences (Geist and Pietquin, 2010). Known too is that sure systems with Q* in the class can be learnt with few bad episodes (Wen and Van Roy, 2013), and that residual fitting leans when landings are noisy (Baird, 1995). What is added here is freeing the squares and dropping the nuisance.

*Written jointly* (Astra). Free the last square as unknowns θθ' and give the nuisance c = (w, θθ') no prior at all. With U the act parts, D the nuisance parts of the rows and P = I − DD⁺, let A = A₀ + U'PU and m = A⁻¹(A₀m₀ + U'Py). Then exactly

    |m − θ|² in A + the residual + |m − m₀|² in A₀  =  |θ − m₀|² in A₀ + |Pε|²,

ε what the row misses. This is algebra and holds for any data. With no pay noise and Q* in the class ε = 0, so the error in A never exceeds its start. With noise, the right side less the residual is a self-normalised sum. When the data choose the places it need not average the number of unknowns, and a bound needs the usual log term. In the runs it stayed near its stated size. Any height or ramp of V* that the features hold drops out, however large. Where rows cannot tell a level from an act slope, the precision A does not grow, so the write shows its own blindness. The loss with departures r = tr LA⁻¹L' is then of order √T if A grows on average at least like r², which is a condition to be measured and can fail.

*A form that scales* (lead). Take ½|L(x')θ|² straight at the held m, add its second-order variance ½tr(S₂²) to the row's noise, and add its mean ½tr S₂ to y, with S₂ = L(x')Cov(θ)L(x')'. (The table was run without the mean, which hardly changes it.) That is the best affine write of one row under a Gaussian belief. The unknowns are then only (θ, w), and each row is one Kalman step. But old rows are never taken straight again at the new m, and the part left out, ½|L(x')(m − θ)|², has one sign. For a network this is a Gauss-Newton step on pay + V(x') − Q(x, z) with the slope taken through *both* sides.

*Run* (`checks/joint_write_of_worth_and_way.py`; 60 lives of 30,000 turns, two joints, one set of weights for all ages, a ramp of 5 a turn, pay noise .3, written every turn, departures of variance r). Median pay lost, with the squared error of m over its stated value in brackets:

| episode length, trouble | joint, θθ' freed | straight at m | own guess as label, its variance as noise | never learning |
|---|---|---|---|---|
| 20 | 72 (.8) | 49 (.9) | 28,000 | 14,000 |
| 200 | 171 (1.0) | 108 (1.0) | 123,000 | 13,000 |
| 1,000 | 272 (.9) | 125 (.9) | 140,000 | 13,000 |
| 1,000, features miss by .1 | 458 (5) | 224 (6) | 133,000 | 12,500 |
| 1,000, features miss by .3 | 2,090 (34) | 1,100 (54) | 137,000 | 12,000 |
| 1,000, landing noise .1 | 2,310 (190) | 516 (110) | 115,000 | 12,800 |

- *The straight form is not safe from a start that is wrong and sure.* The medians above hide this. The referee ran 200 lives of 30,000 turns (H 1,000, noise .3), loss as median / mean:

| θ against its prior | θθ' freed | straight at m | straight, with the mean | never learning |
|---|---|---|---|---|
| as expected | 235 / 287 | 124 / 128 | 123 / 133 | 10,000 |
| 3 times larger | 151 / 177 | 108 / 2·10¹⁰ | 100 / 620 | 100,000 |
| 10 times larger | 677 / 973 | 3,500 / 4·10¹⁴ | 3,150 / 10¹² | 1,200,000 |

  The freed form kept its squared error at about .9 of the stated in all three. The straight form can also settle quietly on a wrong way. Take one unknown and one act, with L² jumping between .2 and 2 from turn to turn whatever the act. The mean push on m is −(m − θ)[r̄ + ½Vm(3m + θ)], with r̄ the mean of rL² and V half the squared jump of L². Once r̄ < Vθ²/24 there is a second point of rest, near m = −θ/3. Started there with a small variance, all of 2,000 lives stayed, 460 stated deviations off after 30,000 turns. From m = 0 it was .1% of lives with θ at the prior's scale, 2% at 3 times and 11% at 10 times. The freed form left it in every life.
- *What carries the result.* Not the pay lump at an episode's end: with no end at all the median loss after 10,000 turns was 179 against 155 (freed) and 93 against 83 (straight). Not the exact noise size: stated 3 times too small it lost 124 and 125, 3 times too large 302 and 154, though the stated error is then wrong by about the square. The straight form's mean suffers when it is stated too small (9,500). What does carry it is that Q* is in the class, with known features and bend, and that the landing is sure.
- *Why the usual target fails here.* The label rests on the held critic. Its error is shared by all rows, is never written again, and with shared weights and no discount feeds itself. Giving the row the critic's variance as noise is not enough with shared weights. This is a verdict on labels *written once and never redone*, not on every critic. A smaller start variance (4) did not help. A discount did: with .99 this rule lost 430 in 10,000 turns, against 86 for the straight form and 2,900 for never learning, though its error was still 25 times the stated. If all rows are labelled again until label and critic agree (least-squares temporal differences), the median was 65 at H 20 and 172 at H 1,000, close to the freed form, but a few of 40 lives blew up early. Relabelling by plain repetition, with no damping, blew up in most lives, with or without a discount. With separate weights for each age, where the last age anchors the rest, it was: about 3,300 lost against 27,000 (`checks/learn_backward_from_what_is_settled.py`), though there too it ended far too sure.
- *Sure physics matters.* With noise in the landing, V*(x') scatters around its mean and that scatter is tied to the row's own φ(x'). The write then leans and becomes too sure. A second landing from the same place and act would cure it, but one life has none. It is not the only cure. Weighing each row by its features at x alone, which are fixed before the landing, takes the lean away: that is least-squares temporal differences (Bradtke and Barto, 1996). With landing noise .1 and .3 at H 1,000 its squared error was 1.9 and 27 times the stated after 10,000 turns, against 35 and 400 for the straight form, and its median loss 195 and 347 against 200 and 692. The price is that it can be near singular early, and then single lives blew up. With θθ' freed as well it was honest but lost 10 times more or worse.
- *The features matter.* A miss makes it too sure and the loss grows in proportion to time.
- *Limits.* The body was built so that Q* is in the class: the pay is the told worth less the worth of the landing. Q* is quadratic in the act with a known bend, and there are 9 unknowns. For HalfCheetah none of this is known to hold. The departure rule is the one of before, not shown to be best.

**All lived rows refitted, and what small residuals promise** (lead and Astra; refereed).

*Refit.* The blow-ups of the straight form come from slopes taken at an old m and kept. Take the slope at the present m in *every* lived row, and lower the sum of squared residuals by Gauss-Newton steps kept only where the sum falls. In 100 lives of 3,000 turns at H = 1,000 (`checks/refit_all_lived_rows.py`) the median and mean loss were 38 and 40, then 53 and 87 with θ three times larger than its prior, and 489 and 916 at ten times. No life blew up, and the squared error over its stated value was .75 to .8. With features that miss by .3 it lost 135, which is what the miss costs by itself (.045 a turn), but the squared error is then 18 to 63 times its stated value.

*False minima.* They exist (the numbers here are from the lead's and the referee's scripts, not from the check above), also with a unique free fit (Astra: H = 2, a₁ = .4, a₂ = ±.08, sum t²[(.4 − t/2)² + 2·.08²], false minimum at t = .72). Against a fit started from the truth, none was found in 9 of 10 settings and 1% in the tenth (H 1,000, ten times the prior), gone by 3,000 turns. A simple test for a global minimum, Λ + Σr_iL'L/R_i ≽ 0, is right but held in at most 3% of the fits, as pay noise swamps it. Adding the free form's own precision U'PU of the act slopes keeps it right (Astra), since taking out the freed columns leaves exactly the act part of any change. That grows with the rows, and it held in 92 to 100% of the fits by 3,000 turns with features that fit, and in 55 to 88% with a miss of .3. The referee found the same shares, and no fit that passed it was a false minimum. It speaks of the sum of squares only: a global fit can still be wrong.

*What the residuals promise, for any function class.* Sure physics and pay without noise, one frozen fit, which may be chosen after all rows. Write Q = V − ℓ with ℓ ≥ 0 and least value 0, and δ = pay + V(x') − V(x) + ℓ. Let A_l and A_* be the sums of ℓ along the lived and the best life from the same starts, E = Σδ² over the lived rows, and D the visits. Then exactly

    best pay − lived pay  =  A_l − A_*  +  (D_* − D_l)δ.

Let C be the least number with |(D_* − D_l)f|² ≤ C(A_* + A_l)Σ_lived f² for every f the residual can be. Then

    loss lived  ≤  2A_l + CE/4,        loss of the fit's own best way  ≤  CE/4  (with its visits in the numerator).

So a small squared residual, with slopes through both sides, and a small cost of the lived acts by the final fit give a promise, *if* C is moderate. This is a statement after the fact, not yet an objective:

- C needs the best life's visits, which nobody knows, and it changes with the fit through ℓ. A fit that lowers E + A may raise C.
- If the best way uses acts at which the residual is not tied to the tape, C is infinite, however well the rows are fitted. The same holds if ℓ is 0 on both lives and their visits differ.
- Pay noise σ enters E as Tσ², so the bound then grows like T and says little. Taking the noise out needs an extra argument.

*Without the best life's visits.* Let p be the fit's best way. Suppose δ = d'c + u'β on all places that can be reached, with d a difference of features between place and landing and u act features that vanish at p. Take the d-part out of the rows, A = U'PU, E_⊥ = |Pδ|². If at every turn i of the best life u lies in the range of A, and |u|² in A⁺ is at most b_iℓ, then best pay − pay of p ≤ Σ_i b_i E_⊥/4. (A⁺ gives 0 to a direction never tried, so without the range condition the bound would be false.) A miss in the level that is only a potential costs nothing. A miss in what an act does to later pay stays.

*Why the fit is too sure when features miss* (Astra). The residual that is left holds only the part of the miss that did not lean the slope. The part that did lean it is orthogonal to that and leaves no trace. So a noise size learnt from the residuals cannot by itself say how far the slope is off. In the extreme a wrong top fits all rows exactly, if the level is free at each place and one act was tried there. Only fresh random departures at such places tell the two apart.

**Act slopes that a missing part of the critic does not lean** (Astra's identity, lead's one-turn form and test; refereed). The least-squares fit above is too sure when features miss. A coin read of the same turn's residual does not cure it. Let turn 1 pay −a²/2 and land at x = a, turn 2 pay tx − b²/2, and let the critic not know x at turn 2. The residual of turn 1 is 0 at every act, that of turn 2 is tx, and neither goes with its own turn's sign. Yet the first act slope is t. The news is in turn 1's sign times turn 2's residual.

*The cure.* Let s_i be act i's departure from its mean times its slope features, and W_j = E[Σ_{i<j}s_i | place j], what of the earlier departures the present place still shows. For any function ψ of place and age that is 0 at the end,

    E Σ_j (s_j + W_j)(ψ_j − ψ_{j+1})  =  0.

This needs the place to be a sufficient state and the way to be fixed. If the way changes, W must be the one of the way at that turn, given the weights too. So in the equation Σ(s_j + W_j)δ_j = 0 for the act slopes, any miss in the level cancels in the mean, whatever its size. Its noise does not cancel and grows with the miss. What is left out is of second order in the error of the held act, if the bend is right. W obeys a rule of one turn, W_{j+1} = E[W_j + s_j | place j+1], so it can be learnt from single turns. How far back it reaches is set by how fast places forget an act.

*A learnt W* (the referee). Let W = Φb be fitted by the one-turn rule on the same rows, without a ridge, and let ψ lie in the span of Φ. Then for the rows themselves, not only in the mean,

    Σ_j (s_j + W_j)(ψ_j − ψ_{j+1})  =  Σ_j s_jψ_j,

up to one term at an unfinished episode's end. For a ψ fixed beforehand the right side has mean 0 by the coin alone. So neither a changing way, nor a place that is not sufficient, nor using the rows twice leans the slopes, as long as Φ holds the miss. Outside the span what is left is a product: the error of W times the part of ψ that Φ does not hold.

No horizon and no discount are set by hand, but other things are: the 27 features of W and their scale, the ridge of 1 on its equation, and the start variance of θ. With every place remembered W's equation is near singular, and then the ridge does set a memory. This is where a memory of earlier acts comes in. It is close to the expected eligibility traces of van Hasselt et al. (2021; cited from memory). With the whole running sum in place of W it is the policy gradient with undiscounted advantages, and with a sum that decays by λ a turn it is generalised advantage estimation (Schulman et al., 2016).

*Its noise* (Astra). With I = ΣE|s|² and U = ΣE|W|², U ≤ τI with τ = Var(ΣW)/ΣE|W|², which for correlations fading like ρ^l is at most (1 + ρ)/(1 − ρ). For row noise σ² the variance of the sum is at most σ²(1 + τ)I: one power of the memory time.

*Run* (`checks/slopes_from_faded_signs.py`; 100 lives of 4,000 turns, pay noise .1, the level misses a wave of the given size, the best way stays in reach). Median loss, with the squared error of the slopes over its stated value in brackets:

| H, size of the miss | all rows by least squares | sign of the same turn only | with the faded signs |
|---|---|---|---|
| 20, 0 | 20 (.8) | 30 (1.2) | 31 (.8) |
| 20, 1 | 289 (250) | 189 (4) | 109 (.9) |
| 200, 1 | 130 (110) | 171 (6) | 90 (.8) |
| 1,000, 1 | 120 (62) | 162 (6) | 83 (1.0) |
| 1,000, 3 | 578 (240) | 678 (11) | 222 (.7) |

- With no miss the least-squares fit is better, as it uses more of each row.
- *The stated spread is not safe by proof.* It leaves out the cross-turn terms and the noise of the learnt W. By hand, for a place that fades by ρ a turn, with a share κ of its wander coming from departures, the stated variance of the miss's part is 2[(1 − ρ) + κ(1 + ρ)] times the true one. That is 4 when all wander comes from departures, as nearly here, but .06 at ρ = .99 and κ = .01. With a place that also turns by itself like a gait, the referee found squared errors of 1.5 to 2.4 times the stated.
- *Harder cases* (the referee; 60 lives, H 1,000, miss 1). With 10 or 20 numbers in the place it still held (.9, .7), as with a miss that jumps or is four times finer (.7). With W on the 3 plain numbers only the ratio was 4.4, with features five times too smooth 2.2, with a ridge of 30 or 1,000 it was 2.4 and 6.4.
- *It fails from a badly wrong start.* With θ ten times its prior it lost 23,000 in the median, against 990 for least squares. The part of second order in the error of the held act is then large, and it is the likely cause. At three times its prior it lost 227 against 179.
- *A decaying sum of signs is a near rival.* With λ = .8 it lost 132 at H 1,000 against 100, and 153 against 126 at H 20, at ratios of 1.2 and .6. But λ must then be chosen: .5 leans (3.6), .99 lost 429.
- **Correction: richer critic features beat this cure.** The memory W was given 24 random waves of the place which the critic did not have. Give them to the critic too, and plain least squares loses 65 / 44 / 41 / 51 on the four lines with a miss, against 109 / 90 / 83 / 222 for the faded signs in the table and 88 / 79 / 80 / 99 with faded signs and the richer critic. Its stated spread is still too small (squared error 2 to 30 times the stated). So features come first. The faded signs guard against what is still missing, at a price in noise. The identity for a learnt W says why: it removes just the misses that Φ holds, and a critic with Φ would not have them. The referee's runs agree. Least-squares temporal differences with the richer critic lost 45 at H 1,000 with a ratio of 1.2, and 76 with 3.7 at H 20. Even with a miss that jumps, which the waves do not hold, the richer critic lost 90 by least squares (ratio 4.7) and 108 by temporal differences (.9), against 184 for the faded signs.
- *No separate fit of W is needed* (Astra; argument `balance`). Take the level from Φ'δ = 0 and the slopes from s'δ = 0, with Φ the level features and D their one-turn drops. Taking the level out turns s into z = s + ΦB, B = −(D'Φ)⁻¹D's, so D'z = 0 exactly. With the richer Φ it loses 82 / 71 / 86 / 110, squared error 1.0 to 1.7 times the stated. With the critic's own poor Φ it loses 204 / 159 / 147 / 567: it works only as well as Φ holds W.

**A level miss of any fixed size costs no horizon** (Astra; checked in `checks/level_miss_costs_no_horizon.py`; refereed). Let the place be a sufficient state, let the way and the law of the departures depend on it alone and stay fixed, e_i(x) any fixed level miss with |e| ≤ M and e = 0 at the end, z_i = s_i + W_i with the exact W, W_i = E[z_{i−1} | x_i]. Then

    Σ z_i(e_i − e_{i+1})  =  Σ s_i e_i  +  Σ (W_i − z_{i−1}) e_i.

The first sum is a martingale forwards in time. The second is one backwards in time, as the past and the future are independent given the present state. This is the step that needs a sufficient state and a fixed way. And ΣE|W_i − z_{i−1}|² = I − E|z_last|² ≤ I. So the miss has mean zero in the slope equation and size at most 2M√I, with I = ΣE|s|², however long the episode and however slow the mixing. With a learnt W there is a further term Σ r_i e_i, r the misfit of W: a product of two misses, which can persist.

*When the way changes* (the referee). If it changes only between episodes, and W is the exact one for each episode's way, the bound holds episode by episode, and the episodes add like independent noise. If the way changes inside an episode, the weights belong to the state, and W must know them. Otherwise r is not small even when W is exact for the mixture. In a walk between walls of 200 turns, with acts pushing right with chance .35 or .65, the mean of the sum over M√I was:

| the way | exact W for that way | one W of the place only | whole sum of signs |
|---|---|---|---|
| changes between episodes | .01 | 1.09 | .00 |
| set by earlier signs in the episode | −.01 | .52 | .00 |

A mean does not average out, so it grows with the number of episodes. Regressing the running sum on the place over a life of changing ways is therefore not safe. The one-turn fit with features that hold the miss is, by the identity above. "Fixed" also means that e does not depend on the rows. A level fitted to the same rows has an e that does, and the bound does not cover that choice.

- The check takes a walk between walls, 10 to 1,000 turns, moves with chance 1, .1 and .01. Size over M√I is .1 to 2.0 with W. The same-turn sign has a lean of 5.2 on the longest and grows with H.
- The *whole* running sum of signs in place of W gives Σ s_i e_i alone, size M√I: for a level miss it is never worse than this bound, though W can be well below it (.1 to .9 with the smooth miss here). It is also the more robust one: it needs no sufficient state, no fixed way and no W, only an e_i fixed before coin i. What it pays for is fresh noise in the rows, H/2 times over. In sure physics there is no fresh noise, only misses, so W's advantage there rests on the misses of slope and bend, which this bound does not cover. For those see next.

**Against slope misses alone the faded signs are the best choice** (Astra; checked in `checks/faded_signs_are_best_for_slope_misses.py`; refereed). As in the last passage the way is fixed and the place is a sufficient state. Take z_i = s_i + u_i, u_i any function of the past. To cancel *every* fixed level miss in the mean one needs exactly E[u_i | x_i] = W_i. If only some level misses have to cancel, more choices are open. Let ν_i be a fixed miss of the present place, act and landing with mean zero over the act, such as a slope miss or a centred bend miss. With h_i = u_i − W_i,

    Var Σ (s_i + u_i)ν_i  =  Var Σ (s_i + W_i)ν_i  +  Σ E[h_i² ν_i²].

The price is a plain sum because h_i has mean 0 given x_i and all that follows, and ν_i has mean 0 given all that came before. So among these sums W has the least variance, in sure physics too. They all have the same mean pull on the slope, so the comparison is fair. How the turns' own signs s_i are weighed against each other is left as it was, and is not shown to be best. The whole running sum, which is lived pay with the fit as its baseline, pays extra for every earlier sign the place no longer shows. In the check that is 5,084 against 411 over 100 turns of fast mixing. For a level miss alone there is no single winner: where acts do not move the place (W = 0), a miss that is constant until the end costs W M² and the whole sum HM², and one that flips each turn costs them (4H − 3)M² and HM². The memory must be of the full state, age and the law of the acts. The mean part of a wrong bend is not covered.

*Both kinds of miss at once* (Astra's section 7; refereed). Then W is in general not the best. Let R_i be the sum of z_jδ_j so far, and p_{H+1} = 1. Going backwards with the law of the rows, A, B, C are the means of p_{i+1}, p_{i+1}δ_i and p_{i+1}δ_i² given x_i, p_i = A − B²/C, and the best addition to W_i is

    h_i = −(B/C)(R_i − E[R_i | x_i]).

It uses the chance part of the sum so far to cancel what is to come. For centred misses B = 0 and W is best again. The referee summed over all histories of four small bodies with misses of any kind. The rule met the least variance over all balanced sums to four digits: .26, .39, .59, .36, against .59, .58, .80, .52 for W and 1.4 to 3.2 for the whole sum. It needs the law of the misses, which the agent does not have. So this is a yardstick, not a rule to run.

Notes on the runs of the faded signs two passages above:

- W learnt by regressing the whole running sum of signs on the place blows up from H = 200 on: that sum is a long random walk seen in few episodes.
- W is learnt on 27 random features of a place with three numbers, and the best way is in the class. A miss in the *way* itself is a different matter: it costs what it costs, see above.
- That two fits disagree does not by itself say how large the next departures should be (Astra). A lean once known belongs in the mean act.

**First HalfCheetah run of the one belief: it failed, and why** (`cleanrl/one_belief_v1.py`, 100,000 turns, one life). Returns stayed between −350 and −670 throughout. The same fit on a saved good life explains the next 5,000 rows to .21 a turn (pay spread 1.23) at 90,000 rows, .29 at 50,000, .43 at 16,000. So on rows that contain running it can hold the worth. Live, it never made such rows.

- Every act of the whole life sat at a corner of the box. The belief began at bend 0, whose best act is a corner. There a² = 1 always, so the rows carry nothing about the bend, and it stayed 0. The departures drew the slopes only and took the bend as known. This is the binary-command case Astra had warned of. A belief must draw all it is unsure of. `one_belief_v2.py` draws slopes and bend together. That was not enough: still all acts at corners up to 45,000 turns, where it was stopped. The prior width of the bend was a separate number set by evidence. With no rows on the bend the evidence put it at 0, and not knowing became being sure. In `one_belief_v3.py` slopes and bend, both pay per act, share one width.
- The residual was .33 a turn while the return was near −550, against about 5,000 for v5 late in life. This fits the theorem (loss ≤ 2A + C·E/4) only because C, the coverage constant, is huge there. Small residuals on one's own rows promise little about ways not tried.

**A fresh draw every turn can stall, however good the belief** (Astra; exact sums in `checks/fresh_draws_each_turn_can_stall.py`; refereed). Two bodies, sure physics, an exact belief. At place 0 one waits for 0 or goes to place 1 for 0. At place 1 one returns for −½ or finishes, for +1 in the good body (prior chance p) and −1 in the bad one. Until one finishes the two bodies look the same. An agent that draws a body anew each turn and acts best for it must draw "good" twice in a row to learn anything, so it pays ½ for each lone advance and rarely finishes. All one can ever learn is the entropy of p. Expected loss over 1/(4p²) turns:

| p | turns | drawn each turn | drawn at place 0 and held | √(turns × entropy) |
|---|---|---|---|---|
| .1 | 24 | 2.1 | 1.3 | 2.8 |
| .01 | 2,500 | 22 | 1.5 | 12 |
| .003 | 27,777 | 74 | 1.5 | 24 |

- So no bound of the form √(turns × what the prior can learn) holds for fresh draws, even with bounded worths and a walk that forgets fast.
- *Fresh draws, with a premise* (Astra). E loss ≤ D√(d c q T I/2), D the range of the told worths at a place, d the rank of their table by act and body, and I what the life and the q turns after it tell of the body, in nats. The premise on c: at each turn, the variance over the belief of the told worth of the act drawn is on average at most c D²/2 times what the agent's own next q turns tell. Each row is counted in at most q windows, which gives the q. In the example c grows without limit as p falls. Nothing in the fit says c is finite.
- *One draw held over a natural episode.* With n true resets, E loss ≤ D_ep√(n d_ep I/2), D_ep the range of an episode's return, with no such c, since the episode's own pay reads the worth of the way followed. The price is d_ep, the rank of the table of episode returns by way and body, which can be huge. This is a bound for drawing from the belief, not the Bayes-optimal way. It needs:
  - an exact belief, and one body for the whole life. If the body drifts, I grows with the life.
  - starts that no earlier act can change, and episode lengths that the acts do not set. (In the example above the acts do set the length, so there the bound does not apply as it stands. The table is an exact sum and does not need it.)
  - a finite I. The number of ways may be infinite if the rank is finite. But in sure physics without pay noise, a body with real-valued unknowns can tell infinitely many nats, and then this bound and the one before say nothing. For finitely many ways, what the rows tell of the best way alone can stand in for I. It is at most the log of their number. Otherwise a coarser target is needed, or pay noise.
- *Holding is not better in general* (the referee). Its loss carries the whole length of an episode. Take one place, H turns an episode, and each turn the same two acts: 0, or +1 in the good body and −1 in the bad. Expected loss over 200 episodes:

| p | H | drawn each turn | held for the episode | held until news or reset |
|---|---|---|---|---|
| .5 | 1 | 1.0 | 1.0 | 1.0 |
| .5 | 20 | 1.0 | 20 | 10.5 |
| .5 | 1,000 | 1.0 | 1,000 | 500 |
| .1 | 1,000 | 1.8 | 1,800 | 900 |

  Here a fresh draw soon tries the act and learns all. A held "bad" draw waits out the episode and learns nothing. So a fresh draw fails where news needs several acts in a row that agree, and a held one where a single act would do and the episode is long. Drawing again when the belief changes mends only half of the second. HalfCheetah episodes are 1,000 turns, so holding for an episode is not a safe cure there. Neither rule weighs what an act would teach against what it costs. That is what is missing.
- The per-episode draw is posterior sampling as in Osband, Russo and Van Roy (2013), and the bounds follow the information ratio of Russo and Van Roy (2016) (both cited from memory).
- The one-belief runs v1 to v3 draw anew each turn, so they are open to this fault. That it is what held them back is not shown.

**In sure physics a held draw loses at most the number of unknowns times one episode's range** (Astra; checked by hand; refereed). The unknowns must count V as well as Q, see below. True resets after a fixed number of turns, starts that do not depend on the acts, pay without noise, an exact belief whose class holds the truth, and one draw held for each episode.

- The draw and the truth have the same law given the past. So the expected loss is the expected sum of *overclaims*: what the draw promises from the start, less what the episode pays. Worths are counted to the end of the episode, with the turns left as part of the place. With a pay per turn ρ and relative worths instead, each episode adds the worth of its last place.
- If every row of the draw's own equation Q(x, a) = pay − ρ + V(x') held along the episode, the sum would telescope to exactly the promise. This uses V(x) = Q(x, a) at the act played, so V must be the true maximum of the draw's own Q. So an episode with an overclaim holds at least one row that the draw gets wrong.
- Let each row be linear in d unknowns. The draw satisfies all earlier rows, and so does the truth, so the wrong row is outside their span. That can happen at most d times. Hence

      expected loss  ≤  D_ep · d,

  for a life of any length, with no coverage constant, no condition number, and for a prior on a continuum. This is close to what is known for sure systems and posterior draws (Wen and Van Roy 2013; Osband and Van Roy 2014; cited from memory).
- *What d counts* (the referee). V is a maximum, so it is not linear in Q's unknowns. The rows are linear only in Q, V and ρ taken side by side, each with its own unknowns ("freed"), and the maximum then only limits which values are allowed. So d is the rank of the joint table of (ρ, Q, V) over the bodies in the belief. It can be far above the rank of Q. Example: 2^m bodies, u_b the vectors ±1/√m in m dimensions. Act j at the start leads to y_j. The one act there ends the episode at 0 in body j. In any other body it leads to w_j. There one may leave for −5/2, or take an act k ≠ j that pays (u_j + 2m u_k)·u_b − 1 − 2m. All Q-tables together have rank m + 1. The V-tables have rank 2^m. Exact held draws from an even prior overclaim by 5/2 in (2^m − 1)/2 episodes on average:

| m | bodies | rank of Q | rank of V | episodes with an overclaim | loss |
|---|---|---|---|---|---|
| 2 | 4 | 3 | 4 | 1.5 | 3.75 |
| 5 | 32 | 6 | 32 | 15.5 | 38.75 |
| 8 | 256 | 9 | 256 | 127.5 | 318.75 |

  So "few features for Q" alone promises nothing. With the best act as a formula of slope and bend, V is again not in Q's span.
- *The draw when pay is sure.* The rows then have chance 0 beforehand, but the law of the body given what was seen still exists, and a draw from it meets all earlier rows with probability 1. It must be the law given the *observed numbers*. "The prior cut to the set where the equations hold" is not one law: it depends on how the equations are written. A Gaussian on the freed unknowns, conditioned on the rows, is not it either, since most of its draws break the maximum. The count of d needs only a draw that meets the rows and its own maximum. The first bullet needs the right law.
- *D_ep* must cover the claims too: from the least an episode can pay to the most that *any* body in the belief promises. The range of returns in the true body alone is not enough. An underclaim costs nothing in the bound.
- What it does not say: nothing when the class misses the truth, nothing for a best fit in place of a draw, and the bound is in the mean only. With a network d is in effect as large as one lets it be.

*What this shows in the run of `one_belief_v4.py`* (learnt features, one draw an episode). After 20,000 turns the rows are fitted to .03 a turn, the promise is about +.6 a turn, and episodes so far paid −.15 to −.8. Averaged over the rows, the promise ρ is the mean pay plus the told loss of the lived acts, up to the worths at the two ends of each episode. So the fit explains bad pay by blaming the acts, and as Q's slope in the act is a free function of the place, there is always another act not yet tried to praise. New rows miss by about −1 a turn, so each refit has a promise refuted. This is what a large d looks like. It is not an instance of the theorem: v4's draw is not from an exact belief. It moves slope and bend but keeps the level of the fit, so it does not meet the old rows, and the fit under it changes about every 3% of the life, many times an episode before turn 33,000. Small d needs a tie between the slope in the act and the rest. The body gives one: Q(x, a) = pay(x, a) + V(next place), and every turn shows the whole next place, not one number.

- *Outcome of both v4 runs* (100,000 turns). Held draw: −285 to −600 over the last ten episodes, promise between 0 and +.7 a turn after turn 20,000, about +.4 on average. Fresh draws: about −20 at the end, standing still, promise near 0 (it had been up to +.5 near turn 15,000). Neither learnt to run. The hole in the objective can be written down (Neon): any change of level, slope and bend that leaves Q alone at the lived acts and lifts the best act's worth by the same amount everywhere moves ρ with it and changes no row.

**With the body in it, an overclaim splits into three misses, each seen at the next turn** (Astra; checked by hand; refereed). Let r̂, f̂ be the one-step body, V̂, ρ̂ the fit held for the episode, M(x) the best of r̂ + V̂(f̂) over acts, and a the act that attains it. Then

    ρ̂ + V̂(x) − pay − V̂(x')  =  [ρ̂ + V̂(x) − M(x)]  +  [r̂ − pay]  +  [V̂(f̂) − V̂(x')].

- The first part is known before the act, the other two after it. If a is not quite the best act, its told loss M(x) − r̂ − V̂(f̂) is a fourth part. Along an episode V̂ telescopes, so the promise less the pay is the sum of the parts. If the fit changes within the episode, the changes of V̂ at the lived places must be added. No coverage constant enters the price of the overclaim. The loss itself also needs the starting claim to be honest in the mean.
- If V̂ solves its own equation at *every* place, the first part is 0. In sure physics an overclaim then means a wrong row of the body. If the body's rows are linear in d_body unknowns and the held body meets all earlier rows, this happens at most d_body times. V̂ need not be linear in anything.
- If V̂ solves it only at the places lived so far, the first part is free at each new place, and no count d_V + d_body holds. Astra gives a body known in full, three turns, two weights in V, and N overclaiming episodes for any N. The referee checked it in exact fractions for N = 3, 10 and 30. The true weights solve the equation at every place. Each later fit meets every earlier row exactly (9, 135 and 1,305 checks, none broken). Each episode overclaims by the same ε, all of it in the first part at the one new place. The places and acts grow in number with N, and ε shrinks (.04, .003, .0003), so with two weights the total loss stays small. The body is known, so the misses could be seen without acting: the first fit already breaks the equation at 932 of 964 places for N = 30.
- With d ≥ 6 bounded weights the total loss can grow faster than √N, as N^(1 − 2/(d − 1)) (by hand). That sequence is one a refit of the rows may follow, not one of draws from an exact belief.
- *The packing count.* Let the row residual, maximum included, be L-Lipschitz in all d fitted weights (the body's too if it is fitted), |weights| ≤ B, and all past rows met exactly. An episode of H turns that overclaims by more than u has a row missed by more than u/H. Every later fit meets that row, so it lies more than u/(HL) away. Balls of half that size do not overlap, so there are at most (1 + 2BHL/u)^d such episodes. Summed over u, N episodes overclaim by at most order N^(1 − 1/d) in all. This is slow, but o(N). It fails for fits that meet old rows only roughly, as all our runs do.
- So a fit to lived rows is not yet a belief. What is missing is that the claim must be coherent where the agent has not been. `one_belief_v5.py` logs the three parts and the told loss of the act on new rows. It refits every 20 turns, so over an episode they do not sum to promise less pay exactly.

**No weighting of the rows is right by itself** (Astra; checked by hand and on small matrices; refereed). Lead had asked for *the* weighting of rows that keeps slow parts of V. Write the true worth of the held way p as φw + e, with e what the features miss. With the body tied in, the row of an old act a at x is

    y  =  ρ + d(φw + e) + η,     d = at x, less at x', less at p's one-step landing, plus at a's one-step landing,

η the body's errors at p less those at a, in pay and in landing (a wrong landing counts by what it does to V). So the rows' covariance is d C_e d' + C_η + cross terms, and the implied fit weighs by its inverse. C_e is the law of the misses of V, across places. Sure physics alone does not give it.

- On the held way's own walk, with misses independent between places and a known end, this comes to the sum of squares of all suffix sums. That is the φ = 0 fit tried before. With landings of the held way that lie off an old walk, which is the common case, the rows no longer join up, and the same law gives plain equal weights, if the body is known. That jump is a fault of the law: with misses independent between places, a landing a hair off the old walk already cuts the rows apart. With a smooth law of the misses the tie fades with the distance, measured in the width of that law. So the width decides the weights, and it has to be learnt or argued for.
- The square of whole-episode sums grades a claim but cannot give the weights: two equal and opposite misses in one episode cost nothing.
- The first of the three parts, V's failure of its own equation, is known *before* the act at a new place. It uses only one-step reads there. It is a tie the read of V must obey, not a new row of evidence, and must not be counted as one.
- *What a row says about a new place* (Astra; the known best linear read with tied errors). Rows y = Xu + ν, wanted t = l'u + e*, R = cov ν, k = cov(ν, e*). With R invertible and l in the span of the rows of X, among reads w'y that are right in the mean for every u, the least squared error has w = R⁻¹k + R⁻¹X(X'R⁻¹X)⁺(l − X'R⁻¹k). A fit of u alone leaves out k: what the misses at lived places say about the miss at the new one. The one-belief fits v1 to v6 leave it out. A fit with a kernel over places, as in Part V, has it in, as far as its kernel is true.
- *Newness gives no direction.* With one old miss Y tied to the new one by +q or by −q, the leverage and the spread left are the same, and the right corrections are +qY and −qY. So no rule "claim less where it is new" follows from the leverage. (Taking the best of several rough claims does lean upwards. That comes from the picking, and a right joint law already allows for it.)
- *Agreeing with oneself is not evidence.* Adding the new place's own equation to the fit shrinks its residual, to 0 if the equation is held as sure. That says nothing on whether the claim is right. The bracket must be scored before it is imposed. A small bracket is needed for a right claim but does not show one.

**The best way's equation fitted on another way's rows does not carry over, measured** (Neon, jobs 49389 to 49393; rule and guesses fixed beforehand). v4's fit on the first 16,000, 50,000 and 90,000 turns of four saved v5 lives; its mean way then acted in the simulator for 5 episodes, as a measurement only.

| turns fitted | the life's own return then | promise | paid |
|---|---|---|---|
| 16,000 | 2,540 / 3,772 / 1,360 / 3,267 | 3,435 / 4,916 / 1,873 / 3,492 | −595 / −600 / −599 / −599 |
| 50,000 | 4,484 / 4,636 / 1,730 / 4,606 | 4,836 / 4,838 / 2,200 / 4,763 | −599 / −405 / −599 / −598 |
| 90,000 | 5,323 / 5,777 / 1,829 / 5,583 | 5,653 / 5,967 / 2,378 / 6,299 | −594 / −528 / −599 / −598 |

- Below the life it was fitted to in 12 of 12, with 67 to 100% of acts at corners. The miss is nearly the same at every turn.
- Three rounds of adding 5 lived episodes and refitting halve the gap in 0 of 4 at 90,000 and 50,000 turns and 2 of 4 at 16,000, mostly by a lower promise and not by more pay. Both pass rules fail.
- Guesses. Lead: below v5 in 4/4 (right), promise above pay in 4/4 (right), gap halved in 3+/4 (wrong, 0/4), beats v5 in 2+/4 (wrong, 0/4). Neon: Pass A and B both fail (right), gap halved in only 1 or 2 of 4 (wrong, 0/4), v5 beaten in 0 or 1 of 4 (right).
- *How it fails.* The fitted bend is not positive on 50 to 100% of the joints, so the best act is a corner. Six joints at ±1 hold the body still and cost .6 a turn, which is the −600. Promise and pay part at the same rate from the first turn on (half the gap at turn 500 in 48 of 48).
- *How refitting fails.* In some lives the way hops to another corner and the promise stays. In others it stays at its corner, the new rows of −.6 pull on the one number ρ against the old rows of +5, the promise sinks towards the mean of the tape and the pay does not move.
- This is one class (a free act slope). It says nothing yet on the class tied by the body.
- *The class tied by the body, live* (`cleanrl/one_belief_v6.py`, 100,000 turns, one life; the body's own doubt counts in the value of an act). Means of ten episodes: −461, −275, −54, −222, −380, −233, −313, −252, −226, −268; best episode 327. On new rows the misses of pay and landing were mostly within .05 a turn, and V's failure of its own equation up to about 1 a turn. So the critic of the best way fails here too. Lead's guess had been 50% for a last mean above 1,500 (wrong).


**How long to hold a draw is not a question the belief can answer; the objective answers another one** (Astra; checked by hand; refereed).

- Ask that at every turn, given the whole record with the agent's own acts, the act be drawn from the present belief. Then by the chain rule every way of tying the draws together gives the same law of lives as fresh draws, in every body. (The record holds places, acts and pays, not the draws. A held draw does not meet the condition: once an act of it is seen, the next act is no longer spread as the belief is.) So no smoother or slower-moving draw cures the two-step example while it keeps that condition.
- Let the draw move only when news comes. Then a draw that says "wait", where waiting tells nothing, stays for ever (in the example with resets, until the next one). In the good body the one-revealing-act example then loses at every turn.
- A draw held on purpose is a commitment. It gives up drawing from the present belief after its first act.
- In both examples the objective itself decides, with no duration. With n turns left at place 0 and chance p of the good body, trying once and then going on as the news says is worth p·⌊n/2⌋ − (1 − p) in the two-step body, and pn − (1 − p) in the one-act body, against 0 for waiting. Try if that is positive, at once (for odd n in the two-step body one turn's wait costs nothing), and finish what was begun: a try broken off costs ½ and tells nothing.
- So how long to persist depends on the pay still to be had and on the place, not on a clock or on the draw. The turns left n do enter. They come from the life, and in a life without end any p > 0 is worth a try in these bodies. Where the Bayes act is strictly best, any law that mixes unequal acts is already worse. This is a closed result for these two bodies only.

**Hold one way as the measure, and improve on it place by place** (Astra; checked by hand and by exact sums on small bodies; refereed). Let p be a fixed way, V^p its true worth in the body at hand, with the turns left in the episode as part of the place, and A^p(x, a) what act a at x gives above p's act when p is followed after. In each body, for any acts of the agent, the gain over p is exactly the sum of A^p along the agent's *own* walk. (With a pay per turn and no end, add the worth of p at the first place less that at the last.)

- *No step size is needed for this.* At each actual place let the agent take the act with the greatest mean of A^p given all it has seen. That mean is at least 0, since p's own act gives 0. So the expected total gain over p is at least 0, as long as p stays the same and the mean is the true mean of the belief. V^p need not be known, the belief may be updated at every turn on the agent's own rows, and the walk may depend on the acts: each term's mean given the past is at least 0, and so is the mean of the sum. Episodes in a row with one p add up. Doubt enters through the mean alone; shrinking it a second time would be wrong.
- *What this does not say* (the referee).
  - The gain is at least 0 in the mean over the belief, not in each body. If an act pays +1 with chance .6 and −1 otherwise, the rule takes it, and in the bad body it loses.
  - The mean must be that of pay + V^p(landing) taken jointly. Mean V at the mean landing is not it. Take two equally likely bodies. An act lands at a place worth −1 in either, but it is another place in each, and each place is worth +1 in the other body. The mean of the products is −1, the product of the means 0.
  - With a wrong mean m̂ the gain can fall below 0, by at most the sum of how far m̂ is too high at the acts taken. Those acts are picked for a high m̂, so errors there lean upwards. v4's claims ran above its pay in this way, and a held p does not by itself mend it.
- *If p is replaced now and then.* Let p give way to p'. From then on the floor is V^p' and no longer V^p. So the promise "no worse than the old p" is kept if the mean of V^p' − V^p, at the place where the change is made and under the belief held then, is at least 0. If it is below 0, the floor drops by just that much; the agent may still do better than its floor. What was earned before the change is kept. If every change passes, no later episode is worth less in the mean than the first p.
  - *The way just used, frozen into a map from places to acts, need not pass.* The agent's gain came from acts chosen after it saw where it was, and arriving somewhere is news. The map is chosen before. Example: at the start stay for 0 or go for .9. Going leads to x₁ in body 1 and to x₂ in body 2, equally likely. At x_i one act pays 0. The other pays −1 in body i and +3 in the other body. With p = stay, then 0, the agent goes, sees which body it is, takes 0 there, and gains .9. The frozen map takes the other act at both places, since its mean there is +1 before going. It is worth .9 − 1 = −.1. Measured against that map the agent now stays at the start: the whole gain is gone.
  - In a fully known body the frozen map always passes. So the danger is what is still in doubt at places the map would reach. In eight hand-made families of four small bodies (six episodes of five turns) the unchecked map did pass each time. Replacing p after every episode gave 20 to 28 in all over the first p, against 14 to 27 with p fixed.
  - If p' is a net that only roughly copies the map, its misfit is part of the same difference, and the bullet on shared weights below shows how that can go.
- *How far from Bayes-optimal.* As far as one likes. With p = wait, neither of the two bodies above is ever tried when p < ½: one trial followed by p loses 1 − 2p in the one-act body and ½ in the two-step body. The rule never counts what an act teaches, because p would not use the news. Expected pay over n turns with no resets:

| body | p | n | Bayes-optimal | this rule, wait held | drawn each turn |
|---|---|---|---|---|---|
| two-step | .1 | 24 | .3 | 0 | −.9 |
| two-step | .01 | 2,500 | 11.5 | 0 | −9.6 |
| two-step | .1 | 1,000 | 49.1 | 0 | 39.2 |
| one act | .1 | 1,000 | 99.1 | 0 | 98.2 |

  So the rule is safe where fresh draws are not, and it loses in proportion to the life where they do not.
- *The cure is to hold a way that learns.* Nothing in the proof needs p to be a map from places to acts. Let p be a rule that acts on place *and belief*, and V^p the worth of following it, learning included. The gain is still at least 0, and now news has a worth: what p would do with it. Hold "wait until the body is known, then do what is best in it". One round of the rule gives the Bayes-optimal pay in the one-act body, two rounds in the two-step body (exact sums: 0 → 99.1, and 0 → 0 → 11.5). Each round is one replacement of p by the improved rule *with its learning*, and such a replacement always passes. In a finite life with a finite choice of acts, enough rounds reach the optimum. So the state of the critic has to hold the belief, or enough of it. How to learn such a V^p cheaply is open.
- If the mean of A^p is g'd − d'Kd/2 in the departure d from p, over the whole box and with K positive definite, the act is K⁻¹g, brought into the box in the metric of K.
- *A lasting change of shared weights is another matter.* Two turns, old acts 0, next place x = a, pays ga − a²/2 and −c x³b − b²/2. On the old places every one-step law is the same for all c, with no doubt of any slope. One weight moves both acts, a = b = t. The old places claim gt − t²; the truth is gt − t² − ct⁴. As c grows, the best t goes to 0, and any fixed step loses. So no step size for a shared write follows from the doubt of the slopes. It depends on how the gain carries over to places that the change itself reaches.
- *The promise of such a way in full.* With the fit frozen, the promise less the pay is the sum on the new walk of the same three misses as above, the first now p's own equation in place of the best way's. All are seen by the next turn. A promise made in advance from old places has a fourth: the told gain summed over old places less that over new ones.

What remains is whether the fitted mean of A^p is right at the places the agent's own acts lead to, which can be measured, and how to let p learn.

**A draw held until it is refuted or comes back to where it began** (Astra; checked by hand; refereed). Sure physics, no resets, an exact belief as in the count of d, the same best mean pay ρ at all places. Draw at place x and follow that draw's best way until its own equation fails on a lived row, or until the first return to x; then draw anew. No duration is set. On the one-act body this is a fresh draw each turn, on the two-step body it finishes what it began.

    E[ Tρ − Σ pay ]  ≤  H·B·(d + 1),

B the range of pay a turn, over all bodies in the belief, d the rank of the joint table of (ρ, Q, V) as above, H a bound on the turns to a refutation or a return. H is not used by the agent, but it is a real premise: it must hold for the best way of *every* draw from *every* place where a draw is made. *Why:* on a loop that closes unrefuted, the loss is the number of turns times ρ_true − ρ_draw, which is not negative there. A refuted block costs at most HB beyond H(ρ_true − ρ_draw), and adds a row outside the span of all before, so there are at most d of them, and one unfinished block. At each start ρ_true − ρ_draw has mean 0.

*Where H fails* (the referee). A draw's best way may run into a loop that does not hold x. If x is a place one leaves for good, it never returns. Put such a place before the one-act body. A draw "bad" made there waits for ever and is never refuted, so in the good body it loses 1 a turn to the end: at least p(1 − p)(T − 1) in the mean, 90 at p = .1 and T = 1,000. No bound free of T holds then.

It asks for exact returns and exact equalities. A body like HalfCheetah may never return exactly, and a net that is only near would be refuted at every turn. So it answers the question for small sure bodies, not for ours. It is not Bayes-optimal either.

**The worth of learning still to come, one turn at a time** (Astra; checked by hand; refereed). Let p be a way that learns, B its memory, b the true law given the past, π_B the way with its weights frozen as they are now, and U_n(x, b; π) the mean pay of a frozen way over n turns. Write the worth of p as

    V_n(x, B)  =  U_n(x, b; π_B)  +  N_n(x, B),

the worth if learning stopped now, plus the worth of the learning still to come. After a row takes B to B' and b to b', let D be the told gain of that one write,

    D  =  U_{n−1}(x', b'; π_{B'})  −  U_{n−1}(x', b'; π_B).

Then exactly N_n(x, B) = E[D + N_{n−1}(x', B')], with N_0 = 0. An act a is worth E[pay + U_{n−1}(x', b'; π_B)] + E[D + N_{n−1}(x', B')]: what it brings by itself, and what its row will do for the way.

- *Both sides of D use the new law b' at the lived landing.* Lead had split it otherwise and called the change of a frozen way's worth zero in the mean. That holds at a landing fixed beforehand, not at the lived one, since the landing itself is news. Let θ = ±1 be a fair sign, x' = θ, then pay θx'. The worth at the lived place moves from 0 to 1 for sure, and nothing was gained by learning: U had it already, and D = 0.
- D is at least 0 only if the new frozen way is better than the old one under b' from x', as when it is an exact best answer, for b' and from x', in a class that holds the old one. A write by descent has no such promise.
- The agent's own code gives both ways, π_B and π_{B'}. It does not give the worth of either: a critic must, and its error enters D.
- *D for a write that moves the frozen way's settings by d* (Astra; checked by hand). With g the slope and K > 0 the bend (minus the second derivative) of U(x', b'; π) in the settings, at the old ones,

      D  =  |g|²/2 in the metric K⁻¹  −  |d − K⁻¹g|²/2 in the metric K  +  a third-order rest.

  The first term is all there is to gain, the second what the write leaves lying. The best write is d = K⁻¹g, and no rate enters. If the old way was best before the row, the write is the best answer, the slope is linear in the unknowns with matrix L, and place and K are fixed beforehand, then the mean of D is tr(K⁻¹ L T L')/2, T the covariance the row takes off the belief. If the landing picks K and L they must stay inside the mean: if K⁻¹ and L T L' are both nonzero only at one landing of chance 1/3, it is three times the split product.
- *D alone overprices news.* Three turns, θ unknown with variance t, used only at turn 3 (pay aθ − a²/2) and seen for sure at turn 2 for nothing. Seeing it at turn 1 already gives a mean D of t/2, and N at the next place falls by just as much. The act of looking early is worth 0. So the act's price needs both D and the next N: the second says what would have been learnt anyway.
- *N in full, for one simple class* (Astra; checked by hand and by a small simulation). Let the decisions to come be a'Lθ − a'Ka/2 with K and L given beforehand, so that no act moves the places to come, and the way always act on its mean m_j of θ. With B_j = L'K⁻¹L how much turn j uses θ, and C_j the covariance left then,

      N_i  =  ½ Σ_{j≥i} B_j : (C_i − E C_j).

  It is the mistakes of the later turns that learning will take away, and equals the earlier "price of news by one's own later mistakes". For one unknown, use b each turn, I of information each turn and n uses left it is (bC/2)[n − Σ_{l<n} 1/(1 + lIC)]. The number of uses left enters because it is a fact of the case; no horizon is set. There is no general law of the form constant/n.
- *Can N be learnt in one life?* B need not come back. What must be shared is the law of readings and uses. If some summary of (place, B) fixes both the mean of D and the law of the next summary, then N is a function of the summary. The spread of the next forecast is not such a summary: a reading of the same spread may show what later acts need, worth ½, or a nuisance, worth 0. The summary must know what the later acts will use.
- *U and N must be the worth of one and the same rule* (the referee). Let Ŵ(x, B) be any claim, and TŴ the best act's mean of pay + Ŵ at the next place and memory. An agent that takes the best act by Ŵ earns in the mean exactly

      Ŵ(start)  +  E Σ (TŴ − Ŵ)      along its own walk.

  - If Ŵ = U + N of one fixed learning rule, no term is below 0 and the floor holds, also when that rule is older and worse than what the agent now does. So it is no fault that the agent runs a better rule than the one N was learnt from. That *is* the improvement step. What is lost is only what further rounds would add.
  - That can be everything. A life of "wait until known" has N = 0 at every turn it lives. In the two-step body no such life ever shows the worth of a try, and 49.1 of 49.1 is lost (p = .1, n = 1,000). The two rounds need V at place 1, where that life never goes.
  - If U is taken of the present rule and N from the life of an older one, the floor is gone. What the better rule already does is counted again as still to be learnt. Example: at a place z the old rule acts badly and its first row mends that, U = 0 and N = 9. The new rule acts well there at once, U = 9 and N = 0. The mixed claim is 18. Against a sure 12 the agent goes to z and gets 9, where the old rule would have had 12. The loss is at most the sum of (Ŵ − TŴ) where that is positive.
  - Taken whole, the running code is one rule, its critic's weights being part of its memory, and its labels are then labels of that rule. But a label from an early turn belongs to an early memory. To use it later one needs a summary that knows how good the way has become.

**A lived label for the worth of learning** (Astra; identity and recursion checked by hand, the identity also by exact sums on 20 small cases; refereed). The identity is exact. The label without C is a good price only in smooth bodies with a way that is already the best answer. Let π_i be the way as it stood at turn i. At each later place x_j that was truly reached, let a = π_j(x_j) be the act taken and u = π_i(x_j) what the old way would have done there. With Q̄_j the present mean worth of π_j frozen as it is at turn j, V^π in C the worth of the frozen way π with the turns left, and E_j the mean under the true law then,

    N_i  =  E_i Σ_{j≥i} [ Q̄_j(x_j, a) − Q̄_j(x_j, u) + C_ij ],
    C_ij  =  E_j[(P_a − P_u)(V^{π_i} − V^{π_j})].

- In words: at each place the agent has reached, ask what its old self would have done, and price the difference with what it knows now. Only the present critic is needed, not the worth of every old way. All of it is read on lived places.
- If the act is linear in the memory's mean m_j, Q̄_j bends as K_j and π_j's act is the top of Q̄_j, the sum is ½ Σ_{j≥i} |m_j − m_i|² in the metric B_j = L'K_jL. One pass backwards gives it for every i at once. With d = m_{i+1} − m_i,

      Z_i = Z_{i+1} + d'b_{i+1} + ½d'A_{i+1}d,    b_i = b_{i+1} + A_{i+1}d,    A_i = B_i + A_{i+1}.

- *What is left out is C.* It is the part where old and new acts lead to different places and the two ways are worth different amounts there. For smooth bodies, a fixed number of turns, small doubt of variance t, and ways that are the best answer to within √t, it is at most of order t^{3/2} against t. The last premise is needed. If the way misses a part of the slope that does not shrink with t, as after a write by descent or in too small a class, C is of the same order as the label. In a smooth two-turn example the label gives N(1 + 1.5t) for a way that is best, and 4/3 of N at any small t for one that ignores a slope of ½.
- *How large C is when acts move the place* (the referee; exact sums, N = label + C):

| body | N | label | C |
|---|---|---|---|
| one act, tried once, p .1, n 100 | 89.1 | 89.1 | 0 |
| two-step, tried once, p .1, n 24 | 9.90 | 9.45 | .45 |
| walk to one of two ends 10 away, 200 turns | 95.5 | 105.0 | −9.5 |
| the same, 20 turns | 5.5 | 15.0 | −9.5 |
| 2^m bodies, m = 2, 48 turns | 26.6 | 21.5 | 5.1 |
| 2^m bodies, m = 4, 192 turns | 131.4 | 82.8 | 48.6 |
| climb: 10 right acts in a row earn 1 | .5 | 5.0 | −4.5 |
| cliff: 10 wrong acts in a row cost 1 | .5 | 0 | .5 |

  In the last two the first turn shows which act is right, and the old way is right half the time. Climb k steps and the label is k times N, since each step is charged with the whole prize. On the cliff the label is 0: one wrong act is mended by the new way, and only the old way kept up would fall. So the label can be wrong by any factor, both ways. Where each slip is paid for at once it is right. For a body that falls when many small wrongs add up it is the cliff that matters.
- *A sum with no C.* From the recursion of the last passage, N_i = E_i Σ_{j≥i} D_j, D_j the worth of π_{j+1} less that of π_j, both frozen, from the place reached and under the law held after row j. This is exact in any body (by hand). It needs a critic that prices a way kept up, for two neighbouring ways at a time. That is what the label had saved.
- *With the critic fitted on the same rows.* The label is right in the mean if Q̄_j is the true mean worth. It then measures how far the memory has moved, and takes every move for a gain: if a is the top of Q̄_j, no term is ever below 0. For moving means m_j the truth is |m_i − θ|² − |m_j − θ|², the label |m_j − m_i|². They agree in the mean only if what m_j still misses is unrelated to the way it moved. One unknown, one use a turn, 200 uses from turn 100:

| memory | true N | label |
|---|---|---|
| exact mean of the belief | .45 | .45 |
| plain mean of all rows | .46 | .45 |
| steps of fixed size .1 | .03 | 10.0 |
| prior 100 times too strong | 12.5 | 3.0 |

  So a net that keeps moving under a fixed step would be told that it learns, for ever. And for two acts of equal worth, a critic of plain means and an old self that keeps to the first, the label adds up to 35 over 1,000 uses (noise 1) where the truth is 0. As a target it can be used only with a memory whose moves are known to be repairs. The later rows can test that: do they fall nearer to m_j than to m_i, by as much as the label says?
- *An act not taken* (the referee). By itself the average of these labels over i says nothing about it. One life runs along one curve of (doubt left, turns left). Any function that is 0 on that curve can be added to a fitted N without changing one label, and an act that teaches more or less than usual leads off the curve. In the one-unknown example two functions that agree on every lived turn give .8 and 3.8 after one double reading. What can speak of such an act is (1) D for its row, worked out from the law of the body and the agent's own write, and (2) N as a known form in a summary, as the closed N above, where the lived labels only set a few constants. Acts that taught different amounts at like turns help with (2).
- It is a label from one life, not repeated trials at the same B. What carries over must still come from a shared law, as above. And it prices with the critic, whose error enters.
- *The same sum as a one-turn critic* (Astra). Let w be an old self kept as a separate input: Z(H, w) = ½|m − w|² in the metric B + E Z(H', w). It is exactly quadratic in w, as the agent's future takes no note of w. So one function with three outputs (A, b, Z) learnt from single turns does the work of the backward pass. After a write d the next value is Z + d'b + ½d'Ad at the new H'. The cross term d'b may be dropped only for a reason: for posterior means b is the mean of (uses to come) × (θ − m), the tie between where one will go and what one does not know.
- *Its noise.* For fixed uses and Gaussian readings the label has mean tr G/2 and variance tr G²/2, so its spread is at most √2 times its mean. That is far quieter than the pay to come. But a thousand uses of one fact told once are still one sample.

**Why a small step from a good held way loses what the critic promised** (identities by hand; not refereed). Freeze a worth h of the held way p and a level ρ. Let q_h(x, a) = pay + g·h(landing), and let e(x) be the held way's own one-turn miss, q_h(x, p) − h(x) − ρ. For a moved way p_t with visits μ_t,

  pay(p_t) − pay(p) = μ_t[q_h(p_t) − q_h(p)] + (μ_t − μ)e + (1 − g)(μ_t − μ)h + ends.

So a promise can fail in four ways: a wrong slope in the act, a miss e that grows along the new visits, a drift to worse places which a discount does not charge, and the ends. A level miss that is the same everywhere cancels.

- *Which one it is* (measurement only; four saved lives at 50,000 turns, five episodes a step, g = .99; per turn). A Newton step of 1/8:

| life | critic | promised | true | wrong contrast between acts | drift | rest |
|---|---|---|---|---|---|---|
| 0 | free q | +.82 | −.84 | 1.38 | .36 | −.08 |
| 1 | free q | +.60 | −.20 | .79 | .01 | 0 |
| 2 | free q | +.11 | −.05 | .16 | 0 | 0 |
| 3 | free q | +.92 | −.39 | 1.31 | −.01 | 0 |
| 0 | tied to a body | +.85 | −.21 | −.32 | −.01 | 1.40 |
| 1 | tied to a body | +.78 | −.26 | −.10 | 0 | 1.15 |
| 2 | tied to a body | +.14 | −.07 | .11 | 0 | .10 |
| 3 | tied to a body | +.30 | −2.78 | −.10 | .89 | 2.10 |

  The free critic's error is nearly all in the contrast between the new act and the held one: its slope, its bend, or both (for it, a growing own miss of the held way cannot be told from these here). The body-tied critic gets the next turn about right. Its error is that its worth stops meeting its own equation as soon as the walk moves. The discount matters only where the walk falls. Fitting the same critics at average pay (g = 1) is worse: levels of 7.0 against a true 4.7, and promises up to 116 a turn.
- *A caution on the two critics above and in the next table.* Their last layer was solved once more by least squares after training. Neon found that this solve blew the weights up (norm 4 to 37 and 5 to 58) and tripled the one-turn miss (2.2 to 6.8, 2.4 to 9.0). So the sizes of the inflated promises belong to a badly finished critic. The identities, and the true slopes and bends of the steps taken, stand. The critic that lived in the 50,000 turns has a miss of .86; its step of rms .1 still lost .21 a turn on life 0.
- *No test from held rows is general.* Let x' = a and pay = g₀a + cx, held at a = 0 from x = 0. Every c gives the same held rows and the same law at every visited place, yet a constant step t earns (g₀ + c)t. A habit without variation cannot be graded.
- *With real variation it can.* If the acts have a known law with score s for the move, and the visits' first change is w·μ, then w solves E w(x)[f(x) − f(x')] = E s f(x') for every f, and the first-order gain is E(s + w)δ, plus (1 − g)E w h under a discount, where δ is the held way's lived one-turn miss. A critic error enters only through what w fails to balance. The move must not be chosen on the rows that grade it.
- *Tried on the same lives* (measurement only). The held way now acts with its noise of .1; the critic saw only the first 50,000 turns; the grade uses 20 new episodes of the held way; the truth is half the difference between a step of rms .03 along the critic's slope and the same step backwards, 20 episodes each. "Bend" is what both steps lose on average. Per turn:

| life | critic | promised | true slope | graded, (s + w)δ | bend |
|---|---|---|---|---|---|
| 0 | free | .47 | .09 ± .04 | .12 ± .10 | −.13 |
| 1 | free | .47 | .03 ± .01 | .13 ± .11 | −.03 |
| 2 | free | .18 | .08 ± .00 | .10 ± .02 | −.03 |
| 3 | free | .53 | .10 ± .07 | .08 ± .04 | −.08 |
| 0 | body | .95 | .44 ± .12 | .38 ± .16 | −.41 |
| 1 | body | .65 | .17 ± .13 | .13 ± .09 | −.17 |
| 2 | body | .23 | .08 ± .01 | .11 ± .01 | −.04 |
| 3 | body | .34 | .05 ± .14 | .18 ± .04 | −.24 |

  The direction is right in all eight (three are within two standard errors of nothing). The promise is 2 to 14 times too large. The grade agrees with the truth within noise in seven of eight. And the bend is as large as the slope already at rms .03, which is .27 nats of change a turn under this noise. So the loss of a small step is a right direction, an inflated promise and an unseen bend together. The free critic's promises grow faster than in line with the step, so it sees no bend at all.

**One equation for any lived row, and what weighting of its misses does.** In a sure body the held way's worth V and centred act part A (E_p A(x, ·) = 0) satisfy, with no discount,

  r − ρ + V(x') − V(x) − A(x, a) = 0   for every act a, whoever chose it.

So old rows need no reweighting, and the full gradient of the squared miss is fair, as there is no luck in the landing. The true pair makes every weighting of the misses zero. Which weighting a finite fit should use is then a question of what the fit gets wrong.

- *Tried* (measurement only; 17 passes of the held way with noise .1 to fit, 3 unseen to choose when to stop, 40 new ones to judge; a step of rms .02 along the fitted slope; true slope per turn):

| fit | life 0 | life 1 | life 2 | life 3 |
|---|---|---|---|---|
| nets, miss of single turns | .008 ± .015 | .008 ± .005 | .005 ± .004 | −.001 ± .009 |
| nets, miss summed over 32 turns | .023 ± .009 | .031 ± .006 | .030 ± .008 | .026 ± .012 |
| the same with weight decay | .032 ± .005 | .040 ± .004 | .021 ± .004 | .057 ± .005 |
| nets, one turn, landing held fixed | −.016 ± .059 | .025 ± .006 | .020 ± .005 | −.034 ± .018 |
| Gaussian process, single turns, solved exactly | .017 ± .006 | .006 ± .006 | .003 ± .005 | .036 ± .187 |

  The sum over 32 turns helps on all four lives. Sums over the whole pass did not learn (17 rows of evidence).
- *What a sum weighs* (Astra; identity checked by hand). Let v be the error of the worth, e = (I − P)v the mean miss it causes at a place, and b = (P_a − P)v the error it causes in the act part. In a sure body

    E b² = ‖v‖² − ‖Pv‖² = 2⟨v, e⟩ − ‖e‖²,

  and the misses along the held walk sum to v_start − v_end + Σ b, with b uncorrelated from turn to turn. So E b², the squared error of the act part, is the long-run variance a turn of the summed miss. The square of a single turn's miss is the wrong price for a worth that cannot be exact: a slow error λ near 1 makes a miss of only (1 − λ)v but an act error of up to √(1 − λ²)·v. A sum over n turns, squared and divided by n, prices an error rightly once n is longer than that error's memory. Longer sums cost independent evidence, so 32 is not special. This is the price of an imperfect fit, not the law of the noise, which is why a better solve of single turns does not replace it.
- *Two other guesses failed.* (1) That descent is merely slow on single turns: the exact solve has no such trouble and does no better. (2) That misses are differences of a place's error and so cancel in a sum: given that choice, the evidence puts its size at .015 against .14 of plain noise.
- *Every fit is still far too sure.* The exact belief promises .08 to .33 with a stated error of .003 to .007, five to thirty times the truth. It stays inside the bound that whole-pass pay sets, J' ≤ √(E s² · Var(G)/H), which is .45 to 1.7 here and too loose to help.

**The same in an agent that learns at every turn.** Sending the slope of the summed miss through both ends failed in both forms tried: 12 lives stayed at about −550 to 100 a thousand turns (`one_life_windows_v1`, `v2`; stopped at 12,000 to 36,000 turns). The worth stayed small and acts not yet lived were overrated; v1 also valued the landing at the rule's mean act, which is never lived. v2 took the landing from four drawn acts inside the square, which also charges for their spread (Astra), so the direction of the lesson is not shown to be the only cause. The causal form works (`one_life_windows_v3`): with A = q − E_p q at the present rule p,

  q(s_j, a_j) ← Σ_{k=j..e} (r_k − ρ) − Σ_{k=j+1..e} A(s_k, a_k) + E_p q(s'_e, ·),   the right side held still.

In a sure body this is exact at the true q for any lived acts, so old rows need no weights. A stretch of one turn is the older agent (v5). Off its fixed point it is the known off-policy Q(λ) correction with λ = 1, which has no general promise of convergence. Mean pay of ten episodes at a time, 100,000 turns, two lives each, the same two starts:

| agent | 10k | 20k | 30k | 50k | 70k | 100k |
|---|---|---|---|---|---|---|
| v5, one turn, g = .99 | 1350 / 2799 | 2601 / 3747 | 2444 / 3530 | 4363 / 4131 | 4931 / 5004 | 5356 / 5910 |
| 32 turns, g = .99 | 931 / 419 | 2597 / 2082 | 3983 / 2845 | 4975 / 3913 | 5734 / 5173 | 5835 / 6197 |
| 32 turns, g = 1 | 501 / 705 | 2000 / 171 | 2548 / 308 | 4359 / 1262 | 5264 / 1611 | 6392 / 2991 |

Last ten episodes of 100,000 turns, over four starts that differ only by a last-digit nudge of a rate (so they show luck within one seed, not across seeds):

| agent | start 0 | start 1 | start 2 | start 3 |
|---|---|---|---|---|
| v5, one turn, g = .99 | 5356 | 5910 | 1797 | 5746 |
| 32 turns, g = .99 | 5835 | 6197 | 5753 | 7666 |
| 32 turns, g = .997 | 5530 | 338 | | |
| 32 turns, g = 1 | 6392 | 2991 | | |
| 8 turns, g = .99 | 4234 | 5879 | | |
| 8 turns, g = 1 | 7156 | 6929 | 6387 | 4370 |
| 1 turn, g = 1, landing over four acts | 5865 | 6249 | 4083 | 6281 |

32 turns at g = .99 ends above v5 on four of four and starts slower. The two settings by hand act together: a long reach wants a discount, a short one does without. One turn without a discount, with the landing averaged over four acts, is also above v5 on four of four. So part of the gain owes nothing to stretches. And at 32 turns the newest 32 rows are in every batch, against one row in v5 (Astra), so reach is not yet separated from the age of the rows; `one_life_windows_v5` tests that alone.

- *Why a long reach can fall without a discount* (Astra; a possible cause, not shown to be ours). Two places, stay or flip, no pay, old flips .01, new .10, one feature. The mean push on the only weight is outward (+.021) with equal stretches of 32 at g = 1, inward (−.105) at g = .99, and slightly inward (−.004) for single turns at g = 1.
- *A length read off the critic's own misses failed* (`one_life_windows_v4`). Taking the squared sum of misses as a line, 2P + b·(departure from the present rule), and passing misses back by P/(P + B + g²R), gave P = 0 or b = 0 most of the time, and lives below v3 (stopped near 70,000 turns: 3507 / 4851 at g = 1, 3303 / 4626 at g = .99). Errors on the way are not independent, so the line is wrong.
- *What the misses look like on turns not yet learnt from* (`miss_law.py`; sixteen lives, critic of 50,000 turns, the next 2,000 turns). If errors of the worth and of the act part went their own ways, lags beyond the first would be flat. They are small but mostly positive out to lag 32, so the law is only roughly right. Read with it anyway, lag 1 (−.04 to −.27 of the variance) would pass on about a fifth of a later miss at most, close to single turns, against what the lives show. Learning from 32 turns also does not make the misses smaller: their spread is 2 to 7 a turn against 1 to 1.4 for v5, and the miss summed over 32 turns is no smaller either. So why those lives earn more is not explained by a more exact critic on the lived walk.
- *Nor by better advice on acts* (`advice.py`, measurement only; critic and rule of 50,000 turns held, a move of rms .03 along the critic's slope, 20 paired episodes a side). True slope per turn: v5 .44 ± .13, .54 ± .18, .04 ± .01, .94 ± .24; 32 turns .15 ± .04, .11 ± .02, .21 ± .10, .27 ± .07. The step itself gains .03 to .08 a turn on all four v5 lives and nothing clear on the 32-turn ones. Each critic is judged at its own rule, and those rules differ in pay, so this does not rank the critics; it gives no support to the idea. v5's promise (.09 to .21) is below the true slope on three of four, so an inflated promise is not general either.
- *What the weights should be* (Astra; not refereed). For the present rule's own turns, let d be the later one-turn misses of a stretch and X the landing. The least-squares weights are E[dd']⁺ E[ff']1 with f = E[d | X]: a later miss counts by the part of it that the landing already foretells. The time law of the misses alone does not fix them.

**Most of the spread between lives is one early accident: which way up the body runs** (`gait.py`). The clean test of reach (`one_life_windows_v5`: same batches, draws and rows, later misses passed back or not) gave, at 100,000 turns, 1608 / 3652 / 5703 / 1161 with and 1852 / 1768 / 1967 / 1757 without. The first line should have matched v3's 5835 / 6197 / 5753 / 7666, from which it differs only in links among the first 31 rows. Neither is a fault in the code:

| lives at 100,000 turns | share of the last 90,000 turns on the back | pay |
|---|---|---|
| 7 lives (v5 1 of 4, without reach 4 of 4, with reach 2 of 4) | .94 to .99 | 1161 to 1967 |
| 22 other lives, upright by the end | mostly early, .0 to .7 by tenths | 2991 to 7666 |
| 1 life (32 turns, g = .997) | falls back late, .9 | 338 |

- Every episode starts upright. These seven lives turn over, learn to run on the back, and do so for 90 episodes or more, though the same learner earns three to four times as much upright. None of the seven came back.
- So the comparisons above, four lives each, mostly count who fell over early. "Above v5 on four of four" stands as a count and says little about the lesson. Among lives that end upright, v5 has 5356 / 5911 / 5747. With one turn and no discount there are 4083 to 6281 (four lives), and with stretches 2991 to 7666 (fifteen lives, middle one 5835). No ranking follows.
- This is the case the whole work is about. The loss is some 4,000 a thousand turns for as long as the life lasts, and what is missing is knowledge the agent could get by acting: its critic says the back is best, from rows of its own clumsy upright turns. An agent that counts what it would learn, over the turns it has left, should pay a few poor episodes to find out. A better critic of the present rule cannot tell it that.
- *What getting up would risk and win* (`price_of_getting_up.py`; saved lives only: the learning curves of the 22 lives that ended upright stand in for practice from nothing, against the mean curve of the seven on their back; those 22 are picked for having ended upright, so this prices success, not its chance):

| switch at episode | won over the rest of 100 (middle life) | deepest loss on the way (middle) | chance of success that pays for the try |
|---|---|---|---|
| 10 | +218,000 | −5,700 | .03 |
| 20 | +174,000 | −6,900 | .04 |
| 40 | +95,000 | −9,000 | .09 |
| 60 | +29,000 | −10,100 | .26 |
| 80 | −5,900 | −10,800 | none |

  So early in life a belief need only give a few per cent to the other way being good, and the case for trying fades with the turns left, without anyone setting a schedule.
- *A mean learning curve is not enough to decide it* (Astra; checked by hand). A safe way pays 1. The other pays aθ − 2a² for a in [−1, 1], one try shows θ, six turns are left. Belief A has θ = ±2, belief B has θ = 0 with chance .75 and ±4 with chance .125 each. Mean, spread, and the mean pay after the try (0, then .5) are the same. Under A the best to be had is .5, so never try. Under B it is 2 with chance .25: trying is worth −1 + 5·.25 = +.25, so try. What counts is E(best pay once known − pay of the safe way)₊, the part of the outcomes one would keep. The agent's own past gains alone do not fix it. It needs a law that ties what one way taught to what another may still hold.
- *Correction to the last column of the table above.* The chance that pays for the try assumes a failed try costs no more than the deepest loss of a successful one, so that the agent knows when to give up and gets its old way back. If the good case wins G net and every other case loses at most C, a chance above C/(G + C), held at the moment of trying, is enough for trying to beat never trying. C must cover everything against the mean pay of not trying: poor practice, winning the old way back, lasting harm, and settling on a way that only looked better. Believing the good gait exists, without such a bound on failure, is not (Astra).
- *Nothing seen inside the band of acts tried can say what lies outside it* (Astra; checked by hand). Let two bodies agree in all but one landing θψ(a), with ψ smooth, zero on the whole band and one at a = 1, and let the pay be c + landing − a². Every row and every slope inside the band has the same law for θ = 0 and θ = M, so any history that stays inside leaves the odds between them exactly where they were at birth. The best ways differ by at least M − 1 a turn. So no fit, small miss or smoothness inside the band certifies that nothing better exists. The chance of a far better way comes from what the agent held at birth, and from how its body ties untried acts to tried ones.
- *What the spread of pay does bound* (Astra; `checks/gap_law.py`). On a sure body with age in the place, let A(x,a) = φ(x,a)'w be the gain of an act over the held noisy rule p. Let G be the sum of φφ' over the turns under p, and h the sum of φ under another rule. Then the other rule's extra pay is h'w, and w'Gw is the variance of p's total pay from the start. So the extra is at most √(h'G⁺h · that variance) if h lies in the range of G. Whatever part of h lies outside is not graded at all. It needs a noisy p, one fixed start, and a class φ that holds the true gain exactly. On 2,000 small bodies the extra never passed .55 of this ceiling, and .965 in the referee's wider check. With every place and act its own class the ceiling grows so fast with the length of the walk that at 1,000 turns it says nothing. These are true averages, not estimates: a direction missing from the rows must not be given width zero.
- *A far better way that no slope at zero practice can see* (Astra's example; `checks/gap_law.py`). Effort A in [−1, 1] is chosen once an episode, t = A². It gives a reading Y = Aθ + noise of variance s², and pays c + AY − dt − kt²/2. The held way is A = 0, and θ ~ N(m, P) with m < d. Standing still is then a strict local best, yet once θ is known the best way wins F(θ) = [(θ−d)₊² − (θ−d−k)₊²]/2k.
  - Write B(v) for the mean of F when the agent's mean for θ is still to move by variance v. Readings of total size T give v = R(T) = P²T/(s² + PT).
  - Holding t for j of n uses and then acting on the new mean is worth (n−j)B(R(jt)) − j[(d−m)t + kt²/2]. Draws agree on four cases.
  - No rule, however it adapts, wins more in the mean than the sum of B(R(j)) for j = 1 to n−1, because that hands it the best readings free.
  - B is flat at v = 0 to every order, given m < d and noise s > 0. So the slope of worth in t at t = 0 shows only the cost, even under the right belief. This rests on the noise. With s = 0 any effort shows θ and the worth jumps at once; one use of t = .001 (P = 2, n = 100) is worth −.001 at s = 1, .4 at s = .1 and 13.8 at s = .01. HalfCheetah's body is sure, so to carry this over one must show that the misfit of the agent's model acts like s. That is not shown.
- *The slope is not flat once some practice is already coming.* B'(v) = [Φ((d+k−m)/√v) − Φ((d−m)/√v)]/2k: half the chance, over k, that the coming readings leave the mean where the choice of effort is still open. With m = 0, d = 1, k = .5, P = 2, s = 1, n = 100, j = 10:

  | t already held | gain side of the slope | cost side | worth of the way |
  |---|---|---|---|
  | .002 | .5 | 10.0 | −.02 |
  | .005 | 27.6 | 10.0 | −.02 |
  | .02 | 127 | 10.1 | +1.3 |
  | .1 | 38.5 | 10.5 | +6.5 |

  Below some practice the slope says stop, over a middle range it says more, and further up it says stop again. With P = .5 it says stop at every t in the script's list, up to .3. What must be priced is therefore a finite amount of practice, not the slope at rest. It need not be spread out: at the same total T = 1, one use of full size is worth 7.07, ten of size .1 are worth 6.54 and fifty of .02 worth 3.20. (An earlier version of this passage said practice over many uses, not one act; the referee showed that was wrong.) Many uses are needed only where one try cannot be big enough. Known relatives, from abstracts: Radner and Stiglitz 1984; Chade and Schlee 2002; Keppo, Moscarini and Smith 2008. That a gait has such a starting point within reach of the agent's own acts is not shown.
- *When the slope turns, exactly, for this way* (Astra; derived again by hand and checked in `checks/gap_law.py`). With x = d − m > 0 and v = R(jt), it points to more practice just when (n−j)(P−v)²B'(v)/s² > x + ks²v/[jP(P−v)]. In log v the left side is log-concave and the right log-convex, so this holds on one interval of practice at most: too little, or enough. A wider birth belief P only widens it. With P = .5 it holds nowhere, for the left side never passes .32 and the right is at least 1; that says nothing of other ways of practising.
- *Which readings can ever count* (Astra). Given the past and everything Z the agent will read anyway, a further reading Y settles, for a Gaussian gap θ, a variance of Cov(θ,Y|Z)²/Var(Y|Z). It is worth something only if it can change a choice. The law of Y alone cannot show this link: θ and Y may be tied at any strength with the same law for each. Grading the tie needs the later outcome to be seen, or a premise that carries it over from places where it was seen.
- *What earlier attempts can grade* (Astra; checked by hand). Call each earlier attempt a success or not by a test fixed before its outcome is read, each outcome known before the next attempt starts. Let p_i be its chance given all that came before, p the chance for the coming one, and q the share of k attempts that succeeded. Then E|p − q| ≤ E|p − mean p_i| + 1/(2√k), with no assumption that attempts are alike. If success wins G and failure loses C, entering exactly when q > C/(G+C) loses at most (G+C)·E|p − q| on average. Only the first term needs a premise, and none can be avoided: all earlier attempts may follow the same law while the next one surely succeeds in one body and surely fails in another. Attempts dropped before their end, overlapping ones, or only the survivors do not count as k. A way never tried gives no sample. What must be recorded is what the learner went on to earn over the whole attempt, net of the old way; a surprise in the next turn's pay grades only that one forecast.
- *Attempts given up early* (Astra; checked by hand). Two questions must be kept apart. What is starting an attempt worth, when the learner may give up? Then a given-up attempt is a finished case: count what it earned, net, with the old way restored. Nothing is missing. What would it have earned if forced to go on? Then its end is unknown, and it enters as an interval: L_i = 1 only for a seen success, U_i = 0 only for a seen failure. Let l and u be the means of their chances given the past, and τ = C/(G+C).
  - Enter when the mean of L_i is at least τ. If the coming chance p is at least l − d, with d ≥ 0, wrong entries cost at most (G+C)(E d + 1/(4√k)) in the mean. This says nothing about wrong refusals.
  - Reading the midpoint of the two means instead, both kinds of error cost at most (G+C)[E dist(p,[l,u]) + half the mean width + 1/(2√k)].
  - If τ lies inside [l,u] and nothing tells its points apart, every rule can lose AB/(A+B), with A = (G+C)(u−τ) and B = (G+C)(τ−l).
  - Given-up attempts count among the k. Which attempts count must be settled before their outcomes are seen.
- *What giving up needs* (Astra; checked by hand). With independent restarts and a body that does not change, going back to a copy p̃ of the old rule p loses at most HΔ·min(1, √(E_p Σ KL(p‖p̃)/2)) an episode of H turns, with Δ the range of one turn's pay. For motor noise of the same size σ, KL ≤ |difference of mean acts|²/2σ². The bound is loose at our sizes: with H = 1,000, six joints and σ = .1, a refit off by .01 a joint already gives 3.9 for the root, so it promises nothing. An exact copy of the old rule's weights, with whatever it uses to scale what it sees, has no such loss. One set of weights that is written over has no general guarantee. The copy bounds only the return to the old way; what a failed attempt costs before it is given up is separate.
- *What must be recovered is worth, not place* (Astra; checked by hand). Another place that pays the same for ever is as good as the old one, and a place that can be reached again, but only with a small chance a turn, may cost most of the life. The price of an attempt is the old rule's advantages lost on the way, plus the old worth less the restored worth where it ends, failures included.
- *Giving up can follow from the objective* (Astra; same scalar example). Let x = d − m > 0 and q = (n−1)P²/s². If x ≥ q/2k when q ≤ k², or x ≥ √q − k/2 when q ≥ k², then no further practice pays in the mean, however it adapts. Proof: the squared moves of the mean, summed over uses, are at most q times the total practice; Cauchy and completing the square do the rest. It is enough, not needed, and loose: with k = .5, n = 100, s = 1 and x = 1 it settles P = .1 but not P = .2 or .5. On a sure body (s = 0) it says nothing.
- *What small acts tell about a far one on a body without noise* (Astra's example, our numbers; `checks/small_acts_far_place.py`). I had guessed that repeats are worth nothing and size is everything. The first half stands for exact repeats, the second is wrong.
  - Take F(h) = h(1−h²)U + h²θ, so F(1) = θ, with U and θ unknown. One read at h leaves the same doubt a noisy reading would, with s²(1−h²)² in the place of s². Reads at +h and −h give θ exactly, however small h is. What counts is how many independent equations the reads make, not their size. At fresh places with unrelated U, each read does act like a noisy one, though nothing in the body is random.
  - Small reads are fragile. With h = .01 and var θ = 2, an error of 10⁻⁶ in each of the two reads leaves .00005, 10⁻⁴ leaves .4 and 10⁻³ leaves 1.92.
  - How far reads on a band [−b, b] reach is set by the law held at birth. Share of the variance of F(1) left after 21 even reads (F has spread 1):

    | birth law | band | exact reads | off by .001 | off by .1 |
    |---|---|---|---|---|
    | very smooth, length 1 | .1 | 0 | .08 | .30 |
    | very smooth, length .3 | .1 | .005 | .99 | 1.00 |
    | one slope, length 1 | .1 | .61 | .61 | .65 |
    | kinks, length 1 | .1 | .84 | .84 | .84 |
    | kinks, length 1 | .6 | .55 | .55 | .56 |

  - So a belief that takes the world as very smooth grows sure of far acts from tiny ones, and any misfit then makes that sureness false. A belief that allows kinks stays open whatever the accuracy of its reads, and only going further closes it. A body that strikes the ground has kinks. This is one act at one place; what a long walk makes of small acts is still open.
- *Where the doubt about a whole walk sits* (Astra; checked by hand). Fix a supplied way, its start and its command noise. Let G be its total pay and D the rows lived. Then Var(G | D) is the mean sum, over the turns of that walk, of how much each true row would move the expected total when it is shown. A row already seen at the same place and act adds nothing. But the doubt is not shared out by the number of unseen places: one unseen row that pays nothing itself, and only decides which of two known roads is taken, can hold all of it, (H−1)²/4 for roads paying 0 or 1 a turn at even odds. And many unseen places that all pay alike add none.
- *When distance keeps a question open* (Astra; checked by hand). On a line, under the kinked law with correlation e^(−distance/l), let everything up to b be read. Any weighted sum of the values beyond b + d then keeps at least 1 − r² of its birth variance, r = e^(−d/l), however many places it covers. This leans on b alone standing between the two sides. In general the number that matters is the largest correlation of the whole far block with the whole tape, not that of single pairs: the sum of n unrelated facts has correlation only 1/√n with each and is fully known once all are read. So kinks alone do not keep far questions open in a body of many dimensions, and the table above must not be read as if they did.
- *What it costs to count the same miss as fresh news* (Astra; checked by hand). Take y = U + hθ, with U and θ unknown but fixed, of variance s² and P. Seeing the same row n times is seeing it once. A memory that takes each as a fresh noisy reading claims a precision too large by (s² + nPh²)/(s² + Ph²), without limit in n. Its mean for θ is off from the right one by a mean square of (n−1)²P²h²s⁴/[(s² + nPh²)²(s² + Ph²)], which tends to s⁴/[h²(s² + Ph²)]. If one act is then fixed for L uses at pay aθ − ka²/2, the loss is L/2k times that. Small steps are not at fault in themselves; the claim of fresh evidence is. A replay learner that reads its rows many times makes this claim if it counts reads as rows.
- *When looking one step ahead is enough* (Astra; checked by hand). Along a supplied chain of steps let R_i be the worth of stopping to learn at step i and doing the best now justified, and b_i = E_i[r_i + R_{i+1}] − R_i the gain of one more step. The worth of being free to go on is D_i = [b_i + E_i D_{i+1}]₊, zero at the end. If b_i > 0, going on is right. If b_i ≤ 0, stopping is right exactly when E_i D_{i+1} ≤ −b_i; it is enough that no later b can be positive. A b that falls in the mean is not enough: −1 now, then +10 or −12 at even odds, is worth going on, since the later self may refuse the −12.
- *A sure contact where one step sees nothing* (Astra; checked by hand). The first act a in [0, 1] costs ca² and moves to x = a, both known. The next turn pays θ if x ≥ ½ and nothing otherwise, θ = ±1 at even odds. A last act b in [−1, 1] pays Mbθ. No first act teaches anything on its own row, and with the memory held still each only costs. Going to ½ earns M − c/4. Every landing was forecast rightly and the whole prize is missed. So "far" means the news still needed on the way to a choice, gates included, not the size of an act or the distance between places.
- *The lived rows cannot say where a stuck life's doubt sits.* Its many upright starts show what its own back-seeking acts do there. They need not show the first act that would keep it upright, nor what the gait after it pays (Astra).
- *Measured: a width that trusts its own features fails off the band* (Neon's `held_way_step_and_doubt_v2.py`, mlq jobs 49451–49455; four v5 lives held at 50k and 90k turns, two critic classes, critics refitted without the earlier weight blow-up). The step the critic calls best lost pay in 8 of 8 cases for both classes, even at an eighth of its length. A plain step along the critic's slope of size .03 (acts carry noise .1) had a true gain above zero in 5 of 8 cases for each class, but beyond twice its error in only 3 and 1. By size .1 the middle case lost. The gap between promised and true gain was, in the middle case, 125 and 68 times the width given by the uncertainty of the last layer. That width shrinks with rows and takes the learnt features as sure, so it says nothing about how wrong they are where no row has been. It did rank larger misses above smaller ones moderately (.45 to .67). I had guessed clear gains in at least 6 of 8 and 4 of 8 cases; both guesses were wrong.
- *Measured: a life's early surprises do not foretell its later ones* (Neon's `within_life_surprises.py`, mlq job 49471; 30 saved lives, 8 checkpoints each, pay after each checkpoint against that checkpoint's critic; one seed throughout). Over all 18 lives at g = .99 the size of the early misses predicts that of the late ones (about half the spread between lives explained), but nearly all of that is which way up the life runs. Among the 11 upright ones it explains about a tenth or less on most measures, and part of that is the learner's settings. Among the 7 on their back it does worse than the average of the others on 16 of 16. Early misses are three to four times smaller in the stuck lives, so a life that sized what it does not know by its own surprises would be surest just where it is stuck.
- *Measured: what a stuck life's critic says of being upright* (same job). It rates its own upright starts below its back by 1.9 at episode 2 and by 12 at episode 49 in the middle life; from episode 15 on this holds in 7 of 7, though one of them first rated upright higher. It even comes to rate places taken from upright lives in full run (pay above 4 a turn) below its back, by 5.5 at episode 49 in the middle life and in 7 of 7 there (1.0 to 15.2); upright lives rate the same places far above. This need not be a mistake: the critic prices the present rule, and that rule may well throw such a start away. Whether it does is not yet measured.
- *Measured: those critics are wrong, even for their own rule* (Neon's `verify_stuck_bank_truth.py`, mlq job 49472; the simulator is used to measure only). The body was put at 128 places taken from upright lives in full run, and at 128 of the life's own places on its back. The stuck life's own rule then ran 300 turns, twice with fresh noise. In the middle life the upright starts truly earned 33 more in discounted pay at episode 29 and 37 more at episode 49, where the critic had said 2.9 and 5.0 less. The sign was wrong in 13 of 14 cases, one of them too close to call. In the last case the upright starts did earn less (21.5 less, 6.2 claimed). The rule does fall on its back, within some 30 turns in the middle case, but the speed it starts with pays over 4 a turn for the first 20 turns; turns 20 to 100 pay .4 to 1.7. All seven lives share one seed, and some of the told gaps are tiny (−.5 to −1.4), nearer to "equal" than to "worse". For three upright lives the sign was right in 6 of 6, with the gap understated 1.3 to 4 times. Neon and I had both guessed the stuck critics would be right about the sign.
  - So the rating was a mistake in 12 of 14 cases clearly, with one too close to call and one right. It is a mistake far beyond the critic's own rows: all 128 places are faster than every upright turn that life had yet lived, by 4 to 6 of its own spreads (referee). That it carried the poor pay of slow upright turns over to fast ones is likely, not shown.
  - This does not show that a right critic of the present rule would get a stuck life up. The gain comes from speed handed to the body, not from staying upright, and the life itself never holds such a start.
- *What knowing the pay buys: a floor under fast places* (Astra; checked by hand). Pay is speed less effort, so with no discount the speed part of an episode is the distance covered. Let b be what the usual way earns a turn, c the most that effort costs, v the speed now, and suppose speed paid falls by at most d a turn in the mean. If afterwards the agent is never more than D behind its usual worth, then for any m turns this place is worth at least m(v − b − c) − d[m(m−1)/2 + αm] − D more than usual, α between ½ and 1. At the best m that is about (v − b − c)²/2d − D.
  - It is a floor, not a hope, and the prefix of m turns is found by the bound, not set. But d and D are premises. The largest drop on old rows does not prove either, and an unseen fast place may brake for long. So the wrong sign above is not proved wrong from the rows; it was measured to be wrong.
  - It is silent where v ≤ b + c. That is where the stuck lives stand (ours): upright turns that paid more than their back were under 1 in 100 in six lives and 3 in 100 in the seventh. The floor would mend the critic at places these lives never reach and say nothing at the ones they do.
  - For an ideal flat-ground body d follows from physics (Astra; checked by hand): with X and Z the centre of mass and friction μ, X + μZ never accelerates below −μg, impacts included. For HalfCheetah's stated friction, gravity and turn length that is .196 a turn. The bank's mean forward speed is 6.4. Against 1.8 on the back that gives 38 to 50 at g = .99 (effort from its most, .6 a turn, down to nothing), before the later deficit D and the difference between torso and centre of mass. The measured gains were 33 and 37 in the middle and ran from −21.5 to 65, so this is the right order of size and no more; D was not measured. Even as a size it is loose: 6.4 is the torso's speed, where the proof needs that of the centre of mass (Astra). (An earlier version used 5.5, got 23 to 33, and said it explained the number. The referee caught it.) It is no part of the method, since it uses constants the agent is not told.
  - One step back it can carry over (Astra; checked by hand). The floor rises and is convex in the speed, so if a slow place and act surely give at least mean pay r and mean next speed v′, the act beats the usual worth by at least r − b plus γ times the floor at v′. To show the act is better than usual, this must beat a ceiling on the usual worth; the gap between two floors shows nothing.
- *Speed that lasts on the old rows need not last when the act made it* (Astra; checked by hand). Over two turns let w = ±1, a = m + .1Z clipped, v₁ = w + a and v₂ = v₁ − 3a. On the held rows at m = 0, v₂ follows v₁ with slope .97, so a forecast that knows only speed says an act that adds speed keeps it. In truth raising m raises v₁ and lowers the sum v₁ + v₂. The share of later speed that goes with the act's own noise is −2 for each unit of v₁, and the held rows do show that. So a carry of worth from fast places to slow ones must follow the change the act makes, not speed at large.
  - What the act changes can be read from pairs of rows (Astra; checked by hand). For one supplied change of the held rule let s_i be the score of the act at turn i, δ_i the critic's miss there and h the critic. Fit h so that E s_{i−1}δ_i = 0 at every age, and read the slope as T = Σ E s_i(R_i + h_{i+1}). The true slope less T is then exactly Σ E[(W_i − c_iU_i)d_i] for any c_i, with W_i the mean of all earlier scores given the place, U_i that of the last score alone, and d_i the mean miss there. So matching the misses to the last act alone is enough where earlier acts tilt the chance of a place in the same direction as the last one. It fails for a mark written once and used much later, as in the latch. Not tested on lives; it serves the slope of the present rule only.
  - One pass back over the lived rows does this for every direction of the rule at once (Astra; proof by hand, identity and energy checked in `checks/backward_read.py`). Take features x_i known before act i, zero at the end. Going backwards set y_i = R_i + x_{i+1}'b_{i+1} and b_i = b_{i+1} + x_i(y_i − x_i'b_{i+1})/(1 + |x_i|²), then read T = Σ s_i(y_i − B_i). With I = Σ E s_i², its mean misses the true slope by at most √I times the root of E min_b[|b − b̂|² + Σ_{i≥1}(V_i − x_i'b)²/(1 + |x_i|²)], where b̂ is where the pass starts. So one fixed error in the critic's weights is charged once, not once a turn; a worth the features cannot express can still be charged at every turn. No stretch length is chosen, but the scale of the features takes its place: with x_i = c throughout and a start at zero, y_i is R_i plus c²/(1 + c²) times all later pay. That scale should not be set by hand. The pass also holds with x_i x_i' weighted by a matrix G_i known before act i, such as the critic's own doubt P_i over the variance of its misses, and that doubt over that variance is the best weight for one row's read of the weights when the next worth is known. When the next worth is itself an estimate, or for the whole slope, it need not be. A larger scale does not always give later pay more weight either: with x = c, then −c, then 0, the pay of the last turn enters the first read with weight c²(c² − 1)/(1 + c²)², negative for c < 1. What must be honest here is the mean of the weights on the histories lived. The width measured above to be 68 to 125 times too small was for a changed rule, which this read never asks about. If the worth is exactly linear in the features and the pass starts at the right posterior mean of the weights given the whole tape, the miss is zero in the mean over the birth belief, though not on each body. The spread of T can be large, and it is still the slope of the rule in use, not the gain of leaving it.
  - The same pass can price a supplied finite change, not only a slope (Astra; bias by hand, pass checked in `checks/backward_read.py`). With ρ_i the ratio of the new rule's chance of act i to the old one's and s_i = ρ_i − 1, put ρ_i y_i − s_i B_i in the place of y_i in the step for b. T then misses J_new − J_old by a bound of the same form, with V the new rule's worth at the old rule's places. No ratio of visits is needed. The cost I can still grow exponentially with length unless the change per turn is small beside the doubt left in the features. It grades a change one already has; it does not find one, and the new rule's worth at old places is assumed, not known.
  - *Measured: too noisy for one life, so dropped* (`update_price/backward_noise.py`, mlq job 49505; test and drop rule by Astra, set before the look; 20 saved episodes under the frozen rule of each of four v5 lives, everything cross-fitted, no simulator). The pass was asked for the gain along the v5 critic's own act slope, a step of .02 rms a joint over the life's earlier places. To tell a gain of .02 a turn from none with 80% power it would need about 1,860, 660, 95 and 1,400 episodes; a life has 100, and the rule was to drop it if three of four lives passed that. Its standard error over the 20 episodes was .016 to .069, against readings of .008 to .070. It was steadier than the score times all later pay in three of four lives. The same fitted critic with no doubt, reading one turn on, was steadier than the pass in three of four. These counts come from leaving out one of 20 episodes at a time and are rough, but three of them are far over the line. This is about a read of one direction from held rows, with the critic's last layer refitted; it does not say that the identity is wrong.
- *How far a changed rule can move the chance of reaching a place* (Astra; checked by hand). Let a rule with act noise σ reach some set before the end with chance p. Change its mean acts, by at most B in the sense that the squared changes over σ², summed along any path up to the hit, stay within B². The new chance then lies between Φ(Φ⁻¹(p) − B) and Φ(Φ⁻¹(p) + B), whatever the contacts do. So a better worth at fast upright places reaches the slope at a slow start only through a small p: with p = 10⁻⁵ and B = 1 the new chance is at most .00055. We do not know p. None of the 7 stuck lives has a single upright turn paying over 4 in 100,000 turns (their best pay 1.7 to 2.3), but their rules changed all along; for one fixed rule, no hits in 95 starts would only put p below .031. It holds for the same starts and the same σ, with the sum run to the end on paths that never hit, and it limits the true chance: a fitted critic can still leak worth from fast places to slow ones. A close relative is adaptive randomized smoothing (Lyu et al. 2024).
  - It does not make steps useless (ours). Over a 30-turn opening with six joints and σ = .1, a mean change of .02 on every joint and turn is already B = 2.7, and lets p = 10⁻⁵ rise to as much as .06. The bound says what is possible, not that a slope would go that way.
  - No firm limit on the change is needed (Astra; checked by hand). With A the summed squared change over σ² along the old rule's path and E the hit, for every b the new chance is at least Φ(Φ⁻¹(Pr(E and A ≤ b²)) − b) and at most Φ(Φ⁻¹(Pr(E or A > b²)) + b), both chances under the old rule. Proof: stop just before the turn that would carry A past b².
- *Right worths everywhere, and still stuck* (Astra's latch; checked by hand). A slow and a primed place both pay speed b. An act of at least .5 in the slow place only primes it. The same again in the primed place gives speed b + u for good, and anything smaller there drops back. Pay is speed less .1a², and the held rule is a = 0. The floor under fast places is then exact, and so is the held worth everywhere. Yet at the slow place every act but 0 truly loses .1a² under the held rule, .5 included, so even a full comparison of acts under an exact critic of the held rule, in a known body, stays put. Two acts of .5 in a row win (n − 1)u − .05 with n turns left. Improving the rule at the primed place first would open the way, but the life never visits it. Knowing what fast places are worth does not buy the way to them.
- *Three faults that look alike from outside* (Astra's distinction; a fourth, the one measured above, is a critic that is simply wrong). In the latch the body may be fully known: nothing is left to learn, and what is missing is that the later acts would change too. A critic of the best way, right about the primed place, solves it with no term for learning. In the two-episode body with the hidden sign the next place is the same after either act, and only the memory differs; there a critic of the best way that leaves the memory out fails. And in the low peak a full comparison of acts would do, where a slope does not. A stuck life that stays down under the true slope of its present rule could have any of the three.
- *An exact critic of a known body, holding no belief, can still leave the rule at a low peak* (Astra; checked by hand). The first act is a = m + .1Z, clipped to [−1, 1], and costs .1a². If a ≥ .6, each of the next 999 turns pays 4 more. The true slope of the mean pay is +.000058 at m = .001 and −.000016 at m = .0014, so following it stops near .0013, while m = .6 is worth about 1,998 more. For m up to .02 the leap is met by chance in at most 3 of 10⁹ episodes, so a sample that shows no gain does not prove a peak either. A true slope of the present rule, and a full comparison of acts under a true critic, are different tests.
- *Measured: the slope of the present rule does not get a stuck life up* (Neon's `perfect_critic_followup_v2.py`, mlq jobs 49497–49502; simulator used to measure only). The seven stuck rules of episode 49 were improved by natural steps of .02 rms, each from 128 to 384 fresh episodes, for up to 60 steps, at g = .99 and with no discount. None of 14 got up. All 14 earned more on their back (+244 to +616 an episode) and shortened their upright opening to a middle of 10 to 13 turns. The three upright controls from episode 5 passed in both arms, +1,000 within 6 to 31 steps. One had begun 17% on its back and ended at 0 to .3%.
  - *How near to perfect.* At the openings, the estimates went with true paired advantages at r = .82 to .92 at the start for g = .99 and .47 to .89 undiscounted, less well at the end. So this is a good critic followed by this step, not a perfect one. All seven lives share one seed, and all start from episode 49.
  - *What it does not separate.* Neon also changed one act at 32 upright openings a rule, at noise .1, and let the old rule go on. None of 896 such pairs stayed upright. Neon read this as no upright act being within reach. It shows less: no single changed act followed by the old rule. Several changed acts in a row, as in the latch, were not tried.
  - *Same pay today, different worth of practice* (ours, from the same runs). Under the same procedure at g = .99 and the same 128 episodes a step, a stuck rule began at 1,740 and gained 329 in 60 steps; an upright one began at 1,773 and gained 1,129 in 15. A critic of the present rule gives the two nearly the same worth, and it is right to. What sets them apart is what the rule becomes. This is one matched pair, of a rule at episode 49 and one at episode 5, so it is an example and not a rate.
- *What a birth belief has to do for the choice to get up* (Neon's argument, not a proof). Doubt that is independent from place to place averages out over a walk and never pays for a try; doubt that is wide everywhere sends the agent after everything. So the doubt must be shared along a whole way of moving. Only the part of the outcomes above the safe way counts, so its lower side may be quite wrong if the old way can be restored. With a Gaussian law and a prize 1.5 to 2 widths away, halving the width cuts the worth of trying 150 to 2,400 times and doubling it raises it 9 to 20 times, so a guessed width decides everything. The gravest gap: a belief that upright pays does not say which change of the acts stays upright.
- *Where can the worth of a way never tried come from?* Three sources: it is stated at birth; it is worked out from the belief about the body; or it is learnt from earlier finished cases. Astra adds two ways to get more out of the rows, both checked by hand. Neither tells anything about consequences never seen.
  - *Piecing together.* On a sure body, a critic of the best way can join turns lived in different episodes. If a dear and a cheap act both reach the same next place, and the tape holds cheap–dear and dear–cheap, then cheap–cheap is known without ever having been lived.
  - *Reweighting.* The worth of any supplied rule is a mean of old pay weighted by how much more often that rule would issue the acts seen. If the rule always reaches an event of old chance p, the mean squared weight is at least 1/p.
- *Measured: a stuck life has too little to piece together* (`update_price/upright_scraps.py`, the 7 saved lives on their back). Each holds 2,500 to 4,200 upright rows. Their middle pay is −.02 to .22 a turn against 1.16 to 1.94 on the back, and at most 3 in 100 of them pay more than the back does, under 1 in 100 in six lives. The best ten in a row paid less than the back in 7 of 7 lives (.93 to 1.46), but that alone does not rule out joining turns lived apart (Astra). The best 1,000 upright turns of each life, wherever lived, pay .61 to .84 a turn, below the back in 7 of 7, so without discount no whole upright episode that uses each row once can win. At g = .99, taken best first, they are still below in six lives but above in the seventh (130 against 116). Running is a loop, so repeats matter too: the longest loop of distinct upright turns that could out-pay the back is 0, 2, 4, 11, 21 and 48 turns in six lives and 298 in the seventh. Whether any such rows join was not measured. So in six of seven lives a critic that only joins lived rows has at most a short loop to find, and in the seventh this count settles nothing. It does not bind a fitted critic, which also guesses between and beyond its rows, rightly or wrongly. What such a life lacks must come from birth, from what its belief about the body says of places not yet seen, or from new acts.
- *No rule can choose rightly without a birth chance* (Astra; checked by hand). Every episode restarts at the same place with one act a in [−1, 1]. Speed is c + θ·sign(a) if |a| ≥ ½ and c otherwise, and pay is speed − .1a². θ is +1 or −1 with chance q/2 each, else 0. However many rows are lived inside the band, they are the same for every q; so are the known pay, the range of acts and the symmetry. With two episodes left, trying a = ½ costs .025, shows θ, and wins .975q − .025 in the mean: right exactly when q > 1/39. So an agent that chooses rightly must hold a q, and nothing else at hand supplies it.
- *Nor can a target that leaves the memory out.* In the same body a critic trained on r + max Q(x′,·), with the same next critic whatever was done, ranks the telling act .025 below the idle one even if it knows the law and the true mean pay. The missing term is the worth of the next place with the memory as it stands after that row, V(x′, B′). The next place is the same after both acts, and only B′ differs.
- *But being nearly right does not need q here* (ours). Suppose the agent simply tries. With n episodes left that wins .975q(n−1) − .025. Against the best rule that is told q, it is behind by at most .025, for every q and every n. Never trying is behind by up to .975(n−1) − .025. With 100 episodes left the break-even chance is .00026. So what the loss turns on is not the exact birth chance but the price of a try and the number of separate tries it takes to settle the matter. In this example that number is one, since one act shows θ for both signs. In HalfCheetah it is not known, and could be far too large. Nor does this say which act to try: here any act beyond the band would do.
- *The loss in general: price of a try times the number of tries that can still teach* (Astra; checked by hand). A sure body, unknown but the same throughout, with episodes that restart. Before episode i let U_i be a pay that this same learner would reach on some body still agreeing with every row lived, let Y_i be what it earns, and let ε_i be by how much U_i falls short of the best pay on the true body. Then the episode loses at most ε_i + (U_i − Y_i)₊. This is bookkeeping until the claims are high: U_i may always be the learner's own true pay, and then the whole loss sits in ε. A high claim must also be one this same learner would reach on some body still allowed; a learner that could not carry out the good way on any body gets no help here.
  - If the second part is above zero, the episode must have held a row the earlier ones did not settle; otherwise every body still allowed would have paid the same Y_i.
  - If each row, at its given place and act, is linear in the unknowns, with r independent ones left, that can happen in at most r episodes, however crooked the control and the body downstream. With a shortfall of at most C each, the loss against the Bayes best is at most the mean of Σε_i + C·min(r, episodes), for every birth law on this class at once.
  - A finer count asks only for rows that change pay. Let d(u) be the largest number of episodes of which each could still have paid over u more on some body matching all rows before it. Then C·r becomes the integral over u from 0 to C of min(episodes, d(u)). It is close to the eluder dimension (Russo and Van Roy 2013) and to a bound for sure systems (Wen and Van Roy 2013; both looked up as listings only).
  - Random starts and command noise do not weaken it (Astra; checked by hand): U_i need only be reachable in the mean over them. Run the true body and any body still allowed from the same start with the same noise. Extra pay on the second forces a row on the true walk that the earlier ones did not settle, so the count holds walk by walk. It needs starts and noise that do not depend on the body, and a body that adds no noise of its own.
  - When there are more unknowns than episodes, a count says nothing, but the size of the new directions still can (Astra; checked by hand). Let h be the agent's worth of place, memory and age, zero at the end, and R(y) the pay of a row y plus h after it, memory written. With s the slope of R at the lived row and ŷ its forecast, set η = h(now) − R(y) + s'(y − ŷ). Then U_i − Y_i is exactly the sum of η over the episode less s_i'e_i, where e_i are its forecast misses. If the forecasts come from one fixed covariance K over raw rows, with S_i what earlier rows leave open of episode i's, then Σ|U_i − Y_i| ≤ Σ_i|Σ_j η_j| + √(E·Σ_i s_i'S_i s_i), with E = (y − μ)'K⁺(y − μ). All of it can be read afterwards, and the body need not be Gaussian. A covariance that claims too little doubt pays through a large E. This too prices only claims that were too high.
  - *What it does not say.* An agent content on its back meets no surprises, so the second part can be zero while all its loss sits in ε. The bound rewards no one for being timid; it only says that an agent whose claims are high enough cannot be let down often. How to make such claims is not given, and searching for them is outside our limits. For HalfCheetah it is empty as it stands: with r of 100 or more there is no gain over counting every episode, and a body with contacts is not linear in a few unknowns. Whether d(u) is small there is not known.
- *When a try costs only its own pay* (Astra; checked by hand). Suppose what a try shows is at least as telling as what any other first episode would show, in the sense that the other's reading is this one with noise unrelated to the body added. Then all that follows is worth at least as much after the try, and its whole price is the mean pay given up in that one episode. That is why .025 was enough above. Without this, a cheap but idle try can put off an urgent good one, and that must be charged too.
- *Where being nearly right does need the birth belief* (Astra; checked by hand). Of M doors one pays 1 a visit and the rest nothing, with T visits. Whatever a learner does without a birth belief, for some door it loses at least L − L(L+1)/2M, with L the smaller of T and M: 49.5 of 100 for 100 doors and 95 of 100 for 1,000. An agent born knowing the door loses nothing. The doors can be smooth bumps along one act, ruled by one unknown number. So few unknowns do not mean few tries.
  - Taken together: without a birth belief the loss is small when the cost of a try times the number of separate tries needed is small against what the good way pays over the turns left. Otherwise a birth belief is needed, and it helps only as far as it is right and narrow; an even belief over the doors does no better than none. The .025 above also takes the edge at ½ as known. Trying a = 1 without knowing it costs .1, still the same for every number of episodes.
- *What one failed try says of another.* In a Gaussian linear law it is the share of the other's variance that the failed rows explain, anywhere from none to all. That both happen in one body fixes nothing. For HalfCheetah's upright tries this link is not known.
- **What practice is worth, measured in replayed lives** (`cleanrl/one_life_handover_v1.py`, jobs 49511–49519; `update_price/handover_read.py`; rows checked again by Neon). A stuck life is replayed to the bit up to episode 50. A supplied rule then acts for a while, the life's own unchanged learner learns from the rows, and the life acts alone to episode 100. "Up" means on its back for less than half the turns of the last 20 episodes. The untouched lives are never up after the fork.

  | what acted from episode 50 | lives up at the end |
  |---|---|
  | clumsy upright runner (1,774 an episode), 10 episodes | 7 of 7 |
  | the same, 3 episodes | 2 of 3 (carry1 n0 got up and fell back) |
  | the same, 1 episode | 5 of 5 |
  | the same, 100 turns | 1 of 1 (118 upright turns in a row, 83 of them at speed over 1) |
  | another life's back rule, 10 episodes | 0 of 5 |
  | the life's own rule, fresh noise, 10 episodes | 0 of 1 |
  | the life's own rule, noise 1.0, 10 episodes | 0 of 5 |
  | the rule the life was born with (it stands), 1 or 3 episodes, noise .1 to 1.0 | 0 of 8 |

  - *It goes through what is learnt.* With the learner frozen, the stuck rule falls back in 128 of 128 episodes after every handoff of up to 300 turns, in all seven lives (Neon, 49506–49510).
  - *It looks like a mistake at first.* After one clumsy episode in nudge2 the first episode alone pays 281 less than the untouched one, and the rest of the life 83,000 more. Its running sum fell at worst 150 behind. Across the five lives with one episode the worst was 1,144, in carry0 n1.
  - *More upright rows are not what matters.* Wild acts gave 444 to 1,766 upright turns, one of them 1,005 in a row, and standing gave up to 3,000. None helped. Rows of running upright did, from 118 turns on.
  - *Weaker runners* (jobs 49520, 49521; 3 episodes each; repaired after Neon's check). Nudge2, at about 1,740 on its back, left it after rules that averaged 3,170, 1,209 and 1,156 in the block. The second averaged 1,209 only because it fell in one episode (218); in the other two it ran at 1,698 and 1,711, which is near what the back paid. The third earned 1,129 to 1,182 an episode, was already tilted 60° to 90° for .53 of the block, and put nudge2 4,500 behind before it paid. A rule that lay on its back for 89% of the block and earned −482 did not free it. Carry1 n3 (1,164 on its back) ended under half its time on the back after all four; after the −482 rule only just (.39 back, .34 tilted, .28 within 60° of level), and 3,716 behind the untouched life. After the 1,156 rule both lives end mostly tilted (.69 and .78 of the turns). The 1,209 rule led to true running in both.
  - *What is open.* The lead guessed that a way is kept only once it pays about what the back pays. For the tilted walk in nudge2 that is refuted. For true running it is not: every rule that led nudge2 to run had itself run at about the back's pay or more. Three of the four rules were three episodes old (saved at turn 3,000).
  - *Which lives truly run.* All lives counted as up after the clumsy runner: within 60° of level for .59 to 1.00 of the last 20 episodes, tilted between 60° and 90° for at most .06.
  - *More practice can be worse than less* (Astra; repaired by Neon). In two of the three lives with both, ten clumsy episodes left lower pay than three by every fair count; from episode 50 on, 151,000 against 166,000 in nudge2 and 107,000 against 121,000 in carry1 n3. In carry1 n0 ten beat three, 114,000 to 112,000, and three relapsed. One episode beat ten in three of five lives.
  - *What it does not show.* The runner came from another life, so nothing here found it. The lives differ by tiny changes of one step size, on one task, and each arm is a single realised life. What a failed try costs with a rule like this is not known, so no break-even chance is claimed.
- **The rows hold a stuck life where it is, not the weights** (jobs 49522, 49523). At episode 50 nets were given newborn weights and an empty Adam, and every row was kept. No life got up: both nets 0 of 6 (five lives, one with two births), actor alone 0 of 1, critic alone 0 of 1. They were on the back again for 93–98% of the next five episodes and near their old pay within two or three. The lead had guessed 45%.
  - *What the lives that got up had and the stuck ones never had* (Neon, saved rows). Longest upright stretch with a 20-turn mean speed over 1, in the first 50 episodes: 986 to 997 turns in the five lives that got up, 2 to 21 in the seven that did not. Turns upright with speed over 1 in the first three episodes: 169 to 1,856 against 3 to 50. All seven stuck lives stood or flopped upright for 148 to 338 turns in a row in episode 0, at speed near 0. In the same early episodes the stuck lives were already finding pay on the back (.21 to .90 a turn, against −.57 to .04, but for six turns at .13 in one life). So two ways of moving compete, and the one that first fills the rows with pay wins. Two of the five turned upright before their first stretch of 100 turns, so 100 is not a threshold.
  - *What stayed.* The running mean and spread of the places, the clock and the replay stayed with the rows, and the first act after the fork was still the old actor's (Astra). So this tests newborn nets on an old memory and nothing wider.
  - *Starting afresh is no way out in general* (Astra; checked by hand). From the same birth memory, in a body that does not change, with private luck, tries are independent draws of one law, so its cost and chance can be learnt within a life. If the new start keeps the old rows they are not, and one bit kept can fail every time. If a try of L episodes succeeds with chance p, shows it, and costs c on average against the best pay, with D the most an episode can lose and at most d lost after a success, the loss over T episodes is at most c(1−(1−p)^M)/p + (T−ML)D(1−p)^M + d, M = ⌊T/L⌋. One failed try puts no lower limit on p. And the best manager of such tries can miss the optimum by about T: let each new start guess one of T² acts and repeat it, while the first landing tells which act is right.
  - *A test of any agent of ours.* The Bayes-optimal agent never expects less for remembering more, since it may ignore what it remembers. So the expected pay of starting with an empty memory, less that of going on, is a lower bound on what a learner loses against the optimum, wherever it is positive. Fresh lives' first 50 episodes less the stuck life's last 50: for v5, 144,000 (standard error 26,000, four lives that differ by a tiny change of one step size, nudge2 among them) less 89,000 in nudge2, or +55,000. For carry0 it is −17,000 to −30,000, as all four fresh lives get stuck too, and for carry1 +7,000 in n3 and −13,000 in n0 (standard error 17,000). Four near copies, compared with one life picked for being stuck, suggest that old rows cost v5 something and do not establish it. The others show nothing.
- **No saved life ever left a way that already paid well** (Neon, saved rows; `/var/tmp/oab/neon/audit_all_ends.py`). 33 untouched lives of 100 episodes of this learner family, 12 settings, all from one birth seed, so far fewer than 33 independent cases. The classes are for counting only.

  | where the last 20 episodes are spent | lives | settings | pay an episode, middle life | settled by episode, middle life |
  |---|---|---|---|---|
  | running level | 20 | 9 | 5,827 | 3.5 (0 to 84) |
  | running tilted on the nose | 4 | 4 | 3,955 | 20 (11 to 55) |
  | crawling on the back | 8 | 4 | 1,738 | 0 |
  | ran level for 45 episodes, then broke down on the back | 1 | 1 | 409 | 75 |

  - *Leaving happens only from ways that pay little.* Lives that spent five or more episodes in a row on the back and later ran level had never earned more than 387 in an episode wholly on the back; into the tilted run, never more than 1,066. All 8 crawlers and all 4 tilted runners stayed to the end. The tilted runners forgo about 1,900 an episode against the middle level runner. So the back is not special. Whatever pays first is kept, as a learner that follows the worth of its present rule would do.
  - *What it says of p in the bound below.* From an empty memory, a little over half of the lives come to run level (20 of 33; .56 with settings weighted alike), most within 15 episodes. From a memory full of a paying way, none did. One birth seed cannot bound how many other ends there are.
- **A design dropped before any run: a critic of life pay that reads how settled its fit is** (the lead's; the test and the rule to drop it set beforehand; Neon, jobs 49528, 49529, `/var/tmp/oab/neon/settled_rise_test.py`). The hope was that lived rows would teach it that pay rises where the memory is unsettled, so that trying would come from the objective with nothing added. 33 lives, 12 settings, one birth seed. Settledness is the closed-form ridge shrinkage on fixed random features of place and act, from earlier episodes only.
  - *It foretells no rise worth having.* With episode and place held alike, the most unsettled quarter of turns against the most settled one: later pay at like places rises by −.003 a turn over the next 20 episodes in lives on their back (95% −.013 to +.004) and by +.013 (+.008 to +.016) in lives that got up. The slope changes sign between the two halves of the settings. The raw link (.13 to .19) is the age of the life.
  - *Most unsettled places are left behind.* Within the next 5 episodes they are visited again 33 to 39 points less often than settled ones, so even these figures leave out many dead ends.
  - *It does widen the spread,* by 1.15 to 1.28, on both sides alike.
  - *How far this goes.* Seven versions of the features agree for the lives on their back. But the saved rows hold no case in which a life left a paying way, so they cannot show what such a case would have taught. The result says these lives cannot teach it, not that no memory summary could. With the hidden-turn result below, this form of the critic is out on two counts.
- **A stuck life can leave its back from its own turns once lying there stops paying, but what it found is a walk on its nose** (`cleanrl/one_life_routes_v1.py`, job 49526; nudge2 from episode 50, one life an arm; no act supplied; the split into upright and back is made by hand, for diagnosis only).

  | what is changed | last 20 episodes (untouched 1,811) | on its back | up |
  |---|---|---|---|
  | actor taught at upright places alone | 1,660, last episode 1,957 | .10 | yes |
  | a fall teaches the critic as though the body had stayed where it was | 1,861 | .98 | no |
  | both | −296 | .95 | no |
  | both, and the critic taught on upright turns alone | −462 | .97 | no |

  - *The same offline* (Neon, 49525). On the saved rows to episode 49 the critic's slope at upright starts tilts to the fall and against one-turn pay (cosine −.12 to −.21). With the worth of the back removed it turns to pay (+.16 to +.26) but hardly to speed (.09 to .14). Only a fit of one-turn pay on upright rows points to speed (.54). Yet a small step along any of these, or along the true speed slope, keeps the body up for 15 to 19 turns instead of 16, and none of 128 episodes stays up even at a large step. So no single slope step leads out here.
  - *Not upright running* (Neon). In episodes 90–99 the body is pitched about 80° forward (middle half 77° to 83°), walks on its front legs at speed 2.1, and is within 60° of level for 2% of the turns, against 99.8% in lives that run. "Up" in the table means only "not past 90°". The lead first wrote "upright running"; that was wrong.
  - *What seems to happen.* The actor forgets how to crawl on its back: pay falls from 1,780 to about −100 within two episodes. The critic, still taught honestly by the falls, then finds that the back pays nothing. Falling becomes rarer from about episode 56, stretches with a 20-turn mean speed over 1 reach 42 turns at episode 64, 147 at 66 and 657 at 90. Leaving the back begins only after five or six episodes in which the back paid nothing (Neon), and in the two arms where the critic cannot see that, never. So keeping back rows from the actor is not enough by itself. Whether it was also needed is open. With the falls hidden from the critic the actor forgets just as fast but goes on falling.
  - *What it corrects.* The lead had put the blame on the worth of the back entering the lessons of upright turns, and gave the arm that worked 10% and "both" 45%. That worth is honest, and with the falls hidden from the critic this life never learned to stay up. What keeps the life down is that the back really does pay now, and that nothing in the objective says what upright turns would come to pay with practice.
  - *What it costs.* 48,000 less than the untouched life by episode 99, with the pay per episode above it only from episode 93. One clumsy episode from outside led to true running and fell behind by at most about 150. So this learner can leave the back without help, at the price of pay forgone while it learns, and may land in another poor way of moving. Whether that is worth it depends on the life left, and this run ends too early to show it.
- **A smaller number to learn for pay that comes from learning** (Astra; checked by hand; proofs of this part in `proofs/PRACTICE_AT_ANY_TURN.md`, `proofs/PRACTICE_AND_ACCESS.md` and `proofs/RETAINED_WRITE.md`). With n episodes left, let U_e be the expected pay to the end of the life, learning included, and w_e = U_e/n − E_e R_e. Then w_last = 0 and w_e = (n−1)/n · E_e[R_{e+1} − R_e + w_{e+1}]. So one number read from memory says how much later episodes will improve on this one, and two neighbouring episodes give its label. The act's worth is then the expected pay to the end of the episode plus (n−1)E[R_{e+1}+w_{e+1}]. At the true w the misses of episodes two apart are uncorrelated, so the equation can be graded within one life. It does not make a kind of practice never lived predictable: two bodies can agree on every row so far and differ in what that practice brings.
  - *The same at every turn* (Astra; checked by hand). With n turns left in all and memory in the state, w = U/n − E r satisfies w_last = 0 and w = (n−1)/n · E[r_next − r + w_next]. No episode, place or way is singled out. It also counts pay that rises with learning switched off, such as speeding up. To take practice apart, let F be the worth of keeping today's rule to the end and N = U − F. At the same landing h′ let D = F(h′; memory after the write) − F(h′; memory before), both judged on the same evidence. Then N = E[Σ D] over the turns still to come: what practice is worth is the sum of what each write adds to the rule then held. An act's worth is its worth under the frozen rule plus how it shifts D + N_next.
  - *When giving up steady pay to practise is worth it* (Astra; checked by hand). For analysis only, let way j earn f_j(k) at its kth use, never falling with use and unchanged by a pause, while the crawl always pays c. Let S_j(k) = Σ_{i≤k}(f_j(i) − c), with n uses left. If the curves are told, the best gain over crawling is M = max(0, max_j S_j(n)), and splitting the uses among ways cannot beat it, as S_j(k) ≤ k·S_j(n)/n. Here S_j(n) = n(f_j(1) − c) + Σ_{i<n}(n−i)(f_j(i+1) − f_j(i)): the second part is what practice adds, and it must repay the first. A way can improve greatly with practice and still not be worth it, or lose to another way. If the curves are not known and crawling teaches nothing about them, the best gain W satisfies max(0, max_j E S_j(n)) ≤ W ≤ E M. If a stretch of l turns costs C, shows the lasting pay Z it leads to, and the crawl can be had back, it is worth starting exactly when (n−l)·E[(Z−c)₊] > C, with no other learning. Pay already forgone is sunk. A sure cost with nothing after it and the same first rows with a large gain after it call for opposite choices, so a prediction of the unseen rise cannot be avoided, though an update may carry it without naming it.
  - *What can be promised with no belief at all* (Astra; checked by hand). Take one way whose pay never falls with use and is unchanged by a pause, a crawl that always pays c, teaches nothing and stays available, and n uses left. Let S_f(k) be the first k pays of curve f less kc, and U_f(k) the most that any curve with the same first k pays could still gain over crawling. Then the smallest worst loss of a learner without luck, against one told the curve, is exactly D = sup_f min_k [U_f(k) − S_f(k)]: what has been paid plus what may still be hidden, at the best moment to stop. Stopping at the first k where the sum is at most D reaches it, and no stopping rule does better, since every curve with the same first pays stops there too. Drawing lots helps by at most a factor e. So the loss is small when the question is settled before the debt and the hope together grow large. Neither a ceiling nor the shape of the rise must be known.
  - *A turn away at birth is not cheap* (Astra, correcting the lead; checked by hand). The lead argued that before any way pays, trying another costs almost nothing. It costs the last turn of the way one would have kept. Let ways A and B be unchanged by a pause and never fall with use, A's curve known, a_i its pay and F_A(k) its total over k uses. Then all uses of A can go last, and k turns of B followed by A gain S(k) = F_B(k) + F_A(n − k) − F_A(n), whose kth step is b_k − a_{n−k+1}. The result above on the least loss without belief holds with this S. So an early try and a late one of the same length cost about the same once A would reach its height anyway. What an early try has more of is time left to use what it finds, and, for our learner, a memory not yet full of A.
  - *Nor does more life always favour trying* (same source). A pays .01 for five uses and then .9. B pays 0 once and then 1 for ever with chance .02, else 0. Trying B first gains .069 with 5 turns left, loses .713 with 50 and gains .187 with 500. If no B that fits the rows could beat A in the time left, settling at once is best however little is known. So no rule for how fast to settle follows from the present gap and the time left alone. It needs the chance per turn that practice brings news, and what the news is worth.
  - *No law for the size of a change from slope, sureness and time left* (Astra; checked by hand). A rule with one setting x is rewritten every turn to a. Speed is v₀ − k(a − θ)²/2 − c(a − x)²/2 − λx²/2, pay is speed − .1a², and θ is shown by the first landing whatever is done. With K = k + .2 and θ known, the best first change from x = 0 with n turns left is α_n·kθ/K, where α_n = (K + cα_{n−1})/(K + c + P_{n−1}), P_n = λ + c − c²/(K + c + P_{n−1}), α_0 = P_0 = 0. If λ = 0 it grows with the life left. If λ > c²/(K + c) it shrinks. With c = λ = 0 it goes all the way at once at any age. At birth both kinds of body show the same slope, the same sureness, the same pay and the same landing for every act. So what a change leaves behind in the body must enter; the best size of an update is not a function of the learner's evidence and clock alone.
  - *When to hand over to today's rule* (Astra; checked by hand). For a supplied learner let H_i be all pay still to come if its present rule takes over at turn i, later learning counted in. Practising on to a stopping time τ earns E Σ_{i<τ}(r_i + H_{i+1} − H_i) more than handing over now. No way is named. It says nothing about H for a handover never seen.
  - *With many ways it can be the whole life* (Astra; checked by hand). Let the crawl pay ½ and m ways each pay 0 for l uses, after which at most one of them pays 1. Any learner loses at least AB/(A + B) in the worst case, with A = m(l + 1)/2 and B = n/2 − l > 0. So with nothing known about how ways resemble each other, the price is the number of separate ways times the uses each needs before it shows itself, until that passes what the life has left to gain. A belief earns its place only by lowering that product.
  - *Not how many ends there are, but the cost of reaching one* (Astra, correcting the lead; checked by hand). The lead hoped that few ends of the learner's own climbing would make the loss small. Few ends are not enough: on the plane of acts let one of M small discs at radius ½ hold a smooth bump of speed 1, pay being speed − .1|a|². There are two ends, yet all else looks alike off the disc, down to every slope, and on average over the discs a learner loses at least .975(L − L(L+1)/2M), L = min(n, M), against one started at the best point of the right disc. What does suffice: if every stretch of climbing costs at most C (pay forgone, against the best rate g* this learner can reach) and has, given all before it, a chance of at least p to reach an end within ε of g* that it recognises and can keep, the loss is at most C/p + nε, plus what it costs to restore a lost crawl and the last unfinished stretch. The tries need not be alike and no belief is used, but the premise p > 0 holds the whole difficulty. It is about the way in, with this learner and the memory it then has, and the rise of the crawl says nothing about it. This is loss against the best this learner can reach, not against Bayes.
  - *Giving up the crawl from the one objective* (Astra; checked by hand). If a change under way costs C over l turns and after it the lasting rate is higher than the crawl by g with chance p and lower by d otherwise, whatever can be restored counted in, life pay prefers it to going on crawling exactly when (n − l)(pg − (1 − p)d) > C. No switch is needed, but the bet on p is.
  - *A critic of means can hold the worth of trying* (Astra; checked by hand). Let a try of l turns cost C, let X be the expected lasting gain a turn over the old way given what is seen at its end, and let the learner keep the change with chance q given that. Its mean gain over going on as before is −C + (n − l)g with g = E[qX] = E[q]E[X] + Cov(q, X) = E[X₊] − E[(1 − q)X₊ + qX₋]. So a try that gains nothing on average is still worth E|X|/2 a turn to a learner that keeps the good and drops the bad, and that is part of the mean of its life pay. Once that worth is known, no separate head for spread is needed (learning it from rows still needs how unsure the agent is). A learner that always keeps, always drops or cannot tell gets nothing from it, however wide the spread. What has to carry over from past cases is g alone; for a kind of practice never lived, g is itself a belief.
  - *Two warnings for such a critic* (Astra; checked by hand). Acts must be ranked by E r + w, the whole of life pay, never by w: an act that pays d too little once and is followed by the old way has w = (n − 1)d/n > 0 and only loses. And how settled the memory is cannot replace what the memory says: a row that shows a gain of +1 and one that shows −1 settle it equally.
  - *Where a turn-by-turn critic loses the worth of a try* (Astra; checked by hand). At turn 0 try for −C and learn a fair sign, or wait for 0. Turn 1 is neutral, and the critic reads the same input there after either choice. From turn 2 the learner earns 1 a turn if it tried and the sign was good, else 0. The try is worth (n − 2)/2 − C, but the equation from turn to turn gives it −C, with any amount of data and perfect later choices, since both choices land on the same prediction. A fit of the whole later pay would see it. In general, let C_i be what the critic reads at turn i and w*_i the right mean given it. The turn-by-turn equation has the right means as its solution exactly when E[W_{i+1} − w*_{i+1} | C_i] = 0 at every turn, W being the realised value. So something that tells practised from unpractised memories must be readable at every turn in between, not only at the place practised. How settled the present place is does not do that.
  - *What is enough to carry* (Astra; checked by hand). For one stated contrast between acts, with s_i its weight at turn i and T_i the sum of the s so far, it is enough that the critic can read E[T_i | place, act, memory] at every turn. For a single try that is one number: the chance, given the memory now held, that the try was made. It is not the whole memory, but it is as noisy as the full trace when the memory shows plainly what was done, and each contrast needs its own.
  - *What a life's one finished case says about an untried way* (Astra; checked by hand). Suppose, as an open birth belief, that the gains of two ways share a part of variance c and have a private part of variance d. Then a gain b seen on the back predicts μ + c(b − μ)/(c + d) upright, if the gains are jointly Gaussian; otherwise that is only the best linear guess. The one curve looks the same for every split of c and d, so the life cannot check it. That the seen way was the winner of a race misleads further: two laws can give the same winner, the same curve and the same first pay, while the loser's rate is 4 under one and 0 under the other. With the old way to fall back on, the spread counts, but only the part that practice settles before the choice.
- *With no starting belief, about half of what could be had can be lost (Astra; checked by hand).* Take two independent ways whose pay rises only with their own use, never falls, and is at most R. Let their last rates be a ≥ b, with n turns left, x = R−a and y = R−b. A fixed rule gives B some k uses on the history where neither rises. If B would have jumped to R just after its k-th use, the loss is the larger of (n−k)x and k(y−x), the second when even then A throughout is best; if A would have jumped just after its (n−k)-th, the loss is ky. Fixed counts never lose more than the larger of the two, so the best k is next to n·x/(x+y). When a = b, coins still leave a loss of at least ⌈n/2⌉(R−a)/2. For m ways with d_j = R−a_j, the best promise with divisible turns is n·min{min_j d_j, (m−1)/Σ_j(1/d_j)}: once one way pays well enough, the worst case itself favours full commitment. These are statements about a bound at the present history, not advice to share turns evenly.
- *The belief that is needed is only about late risers.* Let A pay a steadily. Let B pay b < a until its T-th use and between b and some R > a afterwards. Let 0 ≤ h ≤ n. Try B for h uses, keep it if it has risen above a and stays there, otherwise go back to A. Against an agent told T and the rates, when a risen B pays the same from then on, the expected loss is at most h(a−b) + (n−h)(R−a)·P(h ≤ T < n). A way that never rises costs only the first term. So the belief need not say how likely B is to rise, or how high; it must say how much chance is left for a rise that comes after h uses but within the life. The worst case above puts all its weight exactly there. This is one try of one way with a sharp, lasting rise; with gradual or noisy rises, or many ways, more is needed.
  - *Sharper, and what it leaves out (Neon; checked by hand).* When T ≥ h and the risen pay is R, the loss is exactly h(a−b) + [(n−T)(R−a) − T(a−b)]₊: a rise so late that even the told agent would not wait for it costs nothing more. So the expected loss is at most h(a−b) + E[((n−T)(R−a) − T(a−b))₊; h ≤ T < n], which also allows R and T to go together. What must be believed is the *gain still to be had* from late risers, not only their chance.
  - Three things are assumed and do not hold in our learner. Going back to A is taken to be free, but practising B can overwrite A when both live in the same weights (in the routes life the back fell from 1,780 to −100 in two episodes). T is taken to belong to the way, but it depends on how the way is practised: one clumsy running episode led to a rise in 5/5 lives, ten episodes of the birth rule in 0/8. And only one way is tried: with M failed ways before a good one, the first term is paid M times.
  - (T is the last low use, so at T = h the rise has not yet been seen; the first version left this case out.)
  - *Gradual, noisy rises (Astra; checked by hand).* Let B's mean rates f_i never fall with use, with noise of mean zero given the past. Stop trying at any time h read off what has been seen. With D = Σ_{i≤h}(a−f_i) and Z = Σ_{i>h}(f_i−a), the expected loss is E[(D−Z₊)₊] + E[Z₊; dropped] + E[Z₋; kept], with x₋ = max(0, −x): what the try cost, the gain left hidden, and the gain wrongly believed. What counts is the joint law of the evidence so far and the later gain, weighed by its size.
- *The same without a list of ways (Astra; the identity checked by hand and on random tapes).* Take one running learner. F_t is the pay still to come if the rule held now is kept and learning stops; going on means the same learner acts and writes once more. For someone told the body, let d_t = E[r_t + V_{t+1}] − F_t and V_t = F_t + (d_t)₊, all zero at the end. Stopping at τ loses exactly E[Σ_{t<τ}(d_t)₋ + (d_τ)₊]. Harm done by practice to the rule held is already in the first part, so nothing need be free or separate. For the agent itself the number to learn is the worth of going on, d_t = E_t[r_t + F_{t+1} − F_t + (d_{t+1})₊]. This is not the mean of the told one, which is larger or equal, and not the later pay of an agent that always stops.
  - *What it cannot do.* It judges only when to stop on the course this learner already takes. In stuck lives every stop we tested handed over a rule that falls back (128 of 128 in seven lives, stops within the first 300 turns after the handover), so better timing on that course is not what they lack. The loss there lies in the course: which acts are taken and what they write.
- *A pay curve alone does not say whether a way will still rise (Neon, 33 saved lives, `update_price/flat_practice_audit.py`; meanings fixed before looking).* With "flat" as ten episodes within 400 of each other and "rise" as a lasting gain of at least 1,000 or a quarter, 4 of 9 level lives rose after such a stretch, 20 to 50 episodes later, and 0 of the back lives did. A looser meaning gives 19/19 and 4/8, so the shares depend heavily on the wording. With present pay held fixed, the slope over the first 2 to 10 episodes adds almost nothing about later gain in level lives, and worsens the forecast in back lives (whole settings left out). A flat stretch is thus poor evidence that a way is finished.
  - These figures cannot supply P(h ≤ T < n) for upright practice from a stuck life: none of the 8 back lives completed one whole upright episode. No life practised the way it ended in for three flat episodes from the start, but that is selection: learners went on with ways that had already risen and left the others.
- *A slope can point the wrong way when the critic is exact for a body that is already known (Astra; numbers checked separately, `update_price/life_slope_trap.py`).* One place; act a = clip(μ + .1Z, −1, 1); pay 1 when |a| ≥ .8, less .1a². The learner starts at μ = 0 and, after its first paying act, holds that side's limit for good. Its memory is one number, and the critic knows the exact pay of the whole life, what the act writes included. At μ = 0 the slope of life pay in the mean of the present act is zero and its curve is −.2 for lives up to 100,000 turns, so every small move of the mean points back; more noise also lowers it at first. A paying act has chance 1.2e−15 a turn. The learner earns about −100 in 100,000 turns; one first act drawn around the limit, with the same learner after it, earns about 86,500.
  - In general, a fixed extra gain G on an event E adds G·P(E)·E[score | E] to the slope. That E can happen is not enough; the slope must also beat the present cost.
  - This is about *small moves of a Gaussian mean (and its width)*. Moving a little chance straight to the far acts has a positive slope here, equal to the difference in life worth between those acts and the present rule. So the failure belongs to the family of rules and how it is moved, not to every gradient. That difference is the critic's value at acts never tried, which lived rows do not supply: there the birth belief decides.
  - It shows that such a trap can exist, not that the stuck HalfCheetah lives are in one. There we know only that no single slope step of the present critic gets out.
  - ***Corrected after the user's challenge: this critic is not the Bayes critic, so it does not show that the right objective and critic fail.*** It holds the exact pay of one learner in one *known* body; there is no belief in it. Let the agent instead be unsure where paying acts begin, evenly between its furthest failed act and 1 (`update_price/life_slope_unsure.py`). At birth the slope of the belief-averaged worth points outward at every mean tried (.01 to .2), even if finding a paying act were worth nothing after that turn. Averaging over what is not known can turn the cliff into a ramp.
  - ***But an exact Bayes critic does not rule the trap out (Astra; bounds and numbers checked).*** In the same body, once acts up to .4 have failed, let the first act be followed by *optimal* Bayes behaviour, so that all a failure teaches is counted. For a life of any length the mean 0 is a strict poor peak (curve below −.082; narrowing the act also looks better), while a first mean of 1 is worth at least .83 more. The first version of this note said the slope points outward if a find is worth some 43 to the rest of the life. That is no way out: a good agent can make the same find next turn, so finding it now is worth little more than one turn's pay.
  - *A smaller case, with all the gain in what is learnt.* θ = ±1 with equal chance. The first act costs .1a² and gives a bit that is right with chance (1 + a²)/2; the last act u pays θu − u²/2. The exact worth is −.1a² + a⁴/2: a poor peak at 0, with .4 more at a = ±1. Every act but 0 teaches something and the critic counts all of it. The trap comes from news that grows faster than its cost. If the worth of the news has falling returns in t = a² and the cost rising ones, there is none.
  - *What stands.* In both cases the critic itself knows the far act is better; it is only the slope that does not read it. That is the ledger's g, worth claimed and passed over. So the critic must hold the belief, *and* the actor must follow the critic's differences between acts rather than its slope at one place.
- *How large an act's effect on later pay must be for one life to learn its sign (Astra; checked by hand and by draws).* Take B separate readings. Each has a known zero level (having to learn the level costs one reading) and is one unknown slope ±e times the sum of q act noises of width σ, plus unforeseen scatter s of the pay concerned. A wrong sign at most 5% of the time then needs e·σ/s ≥ t/√(Bq), with t the 95% point of Student's law with B degrees (6.3 for B = 1, 1.66 for B = 100). That is .0052 with 100,000 truly separate readings; .166 with one reading in each of 100 episodes; .0053 if all 1,000 writes of an episode share the one slope. Scatter s is that of the *whole* later pay concerned, so overlapping futures do not add readings. This is one hard case with nothing else to go on, not a law for our lives: foreseeable scatter can be taken out, and effects can be shared more widely.
  - Knowing the learning code gives how a write carries through later writes along the lived rows. It does not give how the act changed the landing and so what was written; and pay as a function of the memory still has to be learnt, one number for each separate direction the memory was moved in.
- *Where a life's loss sits, exactly (Astra; checked by hand).* The history h holds the turns left and the learner's own memory. Let Q_t be the critic's present claims about all pay still to come, and V_t their upper envelope over acts, with V = 0 at the end. On each lived turn let g = V_t − Q_t(h_t, a_t) be claimed worth passed over by the act; c the fall of the claim at the *same* old question when the row is learnt; and e = (claim after learning) − r_t − V_{t+1}(h_{t+1}), with V_{t+1} the value actually held after the write. Along every life these add up to V_0 − (pay earned). So, exactly, **loss = E[V*_0 − V_0] + E Σ(g + c + e)**, whatever chose the acts. V* is either the worth to an agent told the body, against which even the Bayes agent falls short at birth, or the Bayes agent's own worth, for which the exact Bayes critic has no birth shortfall, g = c = 0 and e zero on average.
  - *This softens the split above.* The critic need not be right at every untried act. It is enough that its claim at birth is not too low on average. That shortfall equals the mean sum of r + V_next − V along the best agent's walk (for any one critic defined along that walk, such as the birth critic held fixed), so only claims that are too low *there* cost anything. Some such belief is needed: a better act nobody tried, with every lived claim and pay zero, leaves no trace in any row. Starting at the most a life could pay is always safe, but may then have to be shed in full, and proves nothing by itself.
  - *Poor first tries need not kill a way that needs practice.* If a way pays nothing for l uses and then 1 a turn, its true worth stays n−l through all l unpaid uses, so an unpaid row the belief already expected calls for no fall at all. The fall c must follow from what the row says about the whole promise. Reading the memory allows this but does not ensure it: a fit with shared weights can wipe out the later promise after one poor row, and that shows up in c or e.
  - *The actor's part is g alone.* The slope trap is a large g beside an exact critic, whether of a known body or of the Bayes agent after failed acts. A single Gaussian as such is not at fault if its width may shrink; a fixed width can lose a little every turn.
  - *Not new:* summing optimism along a life and history-as-state are standard. Neon opened the three papers. Efroni et al. 2019 (Lemmas 2 and 7) sum optimism in the same way, for tables, with g = 0. Wen & Van Roy 2013 count how often an optimistic claim can fail and do not telescope; they bear on the ridge case below. Guez et al. 2013 (eq. 16–18) put the history in the state, for discounted pay. What is separate here is the learner's own write inside the state, kept apart from the critic's revision of a claim.
  - *Measured on saved lives (Neon, `update_price/twin_gradient_signal.py` and `_chk2.py`; birth seed 1).* Lives in a family share every noise draw and differ only in a critic step size by one part in a million. In the three main families their acts are a full noise width apart by turn 50 to 65 (medians). The pay still to come from the start then has a spread among twins of 138k (v5), 123k (carry 1) and 12.5k (carry 0, all on the back). In those three, 96–98% of that spread is which way of moving the life ended in; over six families it is about half, the rest being how fast and how soon level lives run.
  - A turn's own act noise foretells pay 1 turn later clearly and 10 turns later weakly. At 100 and 1,000 turns, for the next episode and for the rest of life, nothing is seen. That is "too small to see", not "none". With a slope linear in the place, one 100-episode life would show an effect on the next episode only above about 6 pay per noise width, and on the rest of life only above about 540. So raw later pay cannot teach a life what one act's write is worth, unless that worth is far larger than expected or is shared across many turns by something that reads the memory. The test sees only effects linear in the noise and the place (and one in its size).
  - *What this does not say (the user's point).* It limits learning from raw later pay. A critic of (place, memory) need not wait for that pay. With V the worth held at the memory *after* the write, r + V(next place, next memory) credits an act with what it taught on the very next turn, and the twins' later parting does not enter. This is bootstrapping in the belief, and it is the main road, not a side help. It passes worth back; it does not make it: V at memories never lived still rests on the birth belief and on what the critic carries over.
- *A high birth claim with an ordinary mean fit can still fail (Astra; run and checked).* One place, act A pays −1, act B pays 0. The place comes back every turn, and the fit is on r + V. Features A = (1,0), B = (2,1), birth weights (¼, −¼), unit ridge: both claims start at ¼, above the truth, and true worth is within the features. If the first tie goes to A, one row takes A's claim to −¼ and B's, never tried, to −¾. A is kept for the whole life. The fall at an untried act is set by the shared weights, not by what the row showed. The fit holds one best guess; that B is still largely unknown is nowhere in it. A Bayes agent's mean for B would fall below A's too. What would save B is the worth of finding out, which needs how unsure B is, and a single mean fit drops that.
  - *The ledger is bookkeeping, not cause (Astra).* Adding the same amount to every claim of a given age changes no act and no g, yet moves loss between the birth term and Σ(c + e). So "nearly all our learner's loss is there at birth" has no meaning beyond the zero chosen for its claims. Only g, and claims compared between acts, are free of this.
- *What bootstrapping in the belief gives, and what it cannot (Astra; checked by hand).* For any fixed plan (a rule from what is seen to acts) worth is linear in the belief, and the mean of the next belief is the present one. So news cannot change a fixed plan's worth on average, and E_b V(b⁺) − V(b) is exactly the gain from *answering* the news. No later pay has to be seen for this. It still needs two things from elsewhere: what each plan would pay in each body, and how the signal is tied to the body. A fair bit that names the body and one that means nothing have the same forecasts and both keep the mean, but the first is worth ½ and the second 0. An error in V that is linear in the belief passes this test unseen. A one-turn check that is zero at every act, place and memory, back from the end, proves V exact; zero on lived acts alone says nothing of the others.
- *How little the memory must keep beyond a best guess.* In the ridge example, hold a Gaussian belief on the pay weights with the same start. After one row A pays −1 for sure, and B is believed 1.25 worse, give or take 1. Trying B once and keeping it if better gains −1.25 + (n−1)·.0506, so it is the better choice from 26 turns left on, although B looks worse. Mean and spread are enough here; the learner's own matrix A_t holds the spread when the rows are true pay seen with Gaussian noise. That matrix built from moving bootstrap targets is in general not a spread of belief. Nor are mean and spread always enough: two laws with mean −.5 and variance 1 give opposite choices with 4 turns left. The memory needs only to tell apart histories whose acts have different worth.
- *Can many small learnings teach the worth of one large one? Yes in like units, no beyond their range (Astra; checked by hand and in fractions).* Say an act may change the forecast of a way that now looks worse, and the better way is then kept. Write its gain as ℓ(X − t)₊: ℓ the size of what is at stake for the rest of life, t how far behind the way is in units of ℓ, X the news in those units. If X has one law given what the memory carries, the worth of news is ℓ·F(t) with F(t) = E(X − t)₊. Then small cases teach large ones at the same t, however different ℓ is. Even a rare escape can be learnt so, if small cases have the same rare chance.
  - *Where it stops.* F(t) − F(u) is the chance of news beyond z, summed over z from t to u. Cases with t up to b tell nothing certain of F further out. Two laws of X with the same mean, variance and every reading for t in [1, b] give F(b+4) = 0 and p/8. With an entry cost of ℓp/16, any rule that has seen only the small cases loses at least ℓp/32 in one of them. And N cases without a success bound the chance from above only, never from below.
  - *So the share no life can teach is named:* news further out, in these units, than any lived case has reached. That the units are shared (one law of X, and ℓ known for the untried way) is itself a birth belief. Whether HalfCheetah lives hold small cases as far behind as the escape is not known.
  - *What must be alike (Astra; checked by hand).* Let B be the worth of going on by the best plan that ignores the news. Carrying over needs only that the mean of r + V_next − B, divided by the stake ℓ, is one function of what the memory carries, both where it is learnt and where it is used. Places need not be exchangeable, nor their scatter equal. How far the fit moved, or how pay changed after practice, is not that number. If the memory never repeats, as with real-valued weights, some tie between nearby memories must be believed.
  - *Going where the learner chose to go does not by itself lean the estimate,* if that mean holds and each forecast is fixed before its outcome. If the memory leaves out something that both raises worth and makes a case more likely to be lived, the lean is their covariance, given the memory, over the mean chance of being lived. Returning to successes leans it up; returning to hard failures can lean it down.
  - *No row carries its own precision.* It comes from how likely the seen pay and landing are in each body, counted once each. Where the body is sure, a repeat adds nothing. A matrix of bootstrap features means neither until something ties its errors to the body.
- *The strongest objection to this road (Neon), not answered.* V(place, memory) is learnt by comparing what follows different memories. A place is met again with other acts; a memory is not. One life never sees two different writes from the same place and memory, and in a stuck life every memory lived lies on the back. So nothing lived says what an upright write would be worth. That contrast comes wholly from the birth belief and from what is carried over from other places. With six joints, a claim kept high at every untried act takes too long to wear down act by act, and one that wears down broadly takes the good acts with it. Getting up needs some hundred acts that fit together, and a claim about single acts does not say how. The only reply so far is the one above: small learnings in like units, within the range lived.
  - *An answer in part (Astra; checked by hand).* The critic need not price a memory never lived; it needs the *difference* one write makes. That difference carries over from other memories exactly when the pieces of memory do not bear on each other's worth, so that V is a sum over pieces, each with its place. It holds if each act touches one piece, the pieces' pay and changes do not mix, and the act does not decide which piece comes next. When the last fails, the next piece's worth must be in the comparison; with one use left and two known chances the worth is max(m₁, m₂), which is no sum. If mixing is small, the error is at most the sum of the mixing terms between what differs.
  - *A stretch whose acts must all fit may be unreadable from its parts.* Take 100 hidden fair signs, one shown by each act, and a last act that gains or loses B. With chance q the right last act is the product of all signs, otherwise a fair coin. Whoever has read all 100 gains Bq; whoever lacks one gains nothing. Until a stretch is complete, no reading differs in law between any two values of q. The critic can pass the final worth back through 100 writes with a small memory (progress and running sign), but a million incomplete tries teach nothing about q.
  - *But not always: incomplete tries can teach the whole when the links are alike (Astra; formula and draws checked).* Let the stretch need L successes in a row, each seen, and let each link succeed with the same unknown chance p, whatever went before, at every fresh occurrence. The whole then succeeds with chance p^L, and scattered successes grade it. For L = 100, p = .9 and 10,000 fresh links, about .003 complete stretches are expected in 100 separate tries, yet p^L is known to about a third of its size. A belief on p prices the rest of the stretch one link at a time, W_j = E[p]·W_{j−1}(after one more success): bootstrapping at the written memory. Putting the mean of p to the power L is wrong. If the last link has a chance of its own, early links say nothing of it. A repeat of one sure row is no fresh link.
  - *So the least a birth belief must say about getting up:* the whole stretch, failures and recovery counted, is expected to bring more pay that lasts than is given up by trying it. It need not be exact, only on the right side of that comparison. This is the worst case, where half a stretch gives no hint. Whether half-done rising gives hints in this body is a question of fact.
  - *Right on average is not right where one arrives (Astra; checked in fractions; proofs in `proofs/BAYES_TRANSFER.md`).* With finitely many kinds of body, small cases can price a contrast for every mix of kinds exactly when it is a weighted sum of what they show. But an agent decides after certain evidence, and evidence and gain must then be seen *together*. Two mixes agree on every small reading and on the mean contrast (−¼), yet after a success the contrast is −¼ in one and +¼ in the other. So many small cases can give the chance of a sign and the mean gain, each correctly, and still miss what the sign says about the gain.
- *This learner is not seen to make a bet that pays only later (Neon, 33 saved lives, birth seed 1; `update_price/small_cases_vs_escape.py`, `small_cases_chk2.py`; meanings fixed before looking).* Lasting local changes of the rule had, beforehand, pay over the next 100 turns *above* the habit there (median +.53 of its usual spread; 1% more than one spread below). Those that started behind gained nothing over places that did not change.
  - *Lives that got up did not get up at a price over 100 turns.* In 6 of the 7 lives with five settled episodes behind them, the first upright running episode looked worse than habit on the next turn's pay and in 6 of 7 better over 100 turns. The crawl they left paid little (−6 to +326 an episode). None of the 8 stuck lives, whose crawl paid 553 to 1,196 by episodes 5–9, ever left it. So upright running came when it already looked better, not as an outlay on what practice would bring.
  - *A single turn's act noise is not seen to move the later rule* (183 toward against 160 away, z = 1.2, on replayed noise). Lasting change comes over many turns.
  - *What this does not decide.* Set against a settled crawl, a clumsy upright try would be some 8 to 18 spreads behind, far past any small case. But that spread is of ordinary pay. The unit in which small cases teach large ones is the stake for the rest of life, and there an episode's outlay may be small. Also, small cases far behind are missing because *this* learner does not take them; an agent that valued what it learns would live others. So the lives say nothing on whether such an agent could teach itself, and no saved life shows an escape from a paying crawl.
- *When the one objective pays for a chain of steps up to a large gain (Astra; checked by hand, the single route also by draws).* Let F be the best worth to come if only the fallback is ever open, V the Bayes worth with the further way open, and D = V − F ≥ 0. A step's true outlay is C = F(h) − E[r + F(h⁺)] ≥ 0; practice that pays by itself is already in F. A chain is worth starting exactly when some course has E[B at reaching the end] above its expected outlays, each chance taken after all writes before it. On one route with chances p_j, reach P_j = p_1⋯p_j and end gain B: when B·P_L > Σ_j P_{j−1}C_j. Then every later part of the route is worth going on with too, given that it has been reached.
  - *No step need look good by itself.* Each may cost pay and foretell no gain of its own. Under Bayes-best acts the mean of D rises by exactly the outlay made, so what is spent is held as worth still to come. If the gain is at most M, the chance of reaching the end is at least D_0/M; giving up on the other branches is right.
  - *Where there is a gap.* When every route passes a point the belief gives no worth beyond, nothing pays for a step toward it. A belief too low about the end, or about what the first steps will show, may never find out. So the birth belief is needed in two places: the gain at the end, and what the early steps tell of it.
  - *Beside the lives:* our learner is not seen to spend pay on what practice would bring. A critic for the present rule at γ = .99 has no place to hold D, so this is to be expected whatever the belief.
- *That practice has helped so far does not say how much more it will help (Astra; bounds checked by hand and by draws).* Even if the true chances of failing are known up to K uses and never rise, further practice may bring anything from no more gain to no more failures.
  - *A belief about how practice works carries further.* Suppose every fresh challenge has a difficulty u drawn from one fixed mix, and each lesson misses it with chance u. The chance it is still unmet after k lessons is then f_k = E u^k, and with drops d_k = f_{k−1} − f_k, f_K(f_K/f_{K−1})^j ≤ f_{K+j} ≤ f_K − d_K Σ_{l≤j}(d_K/d_{K−1})^l. No rate is set by hand, and some further fall is assured when the mix is not all 0 and 1. But not where it ends: with f = 1, .5, .3 so far, failing may vanish or stay near 1 in 6 for good; 100 successes in a row then have chance near 1, or 1.2e−8.
  - *Many exact chances fix the next ones closely:* two such mixes that agree through 10 uses differ by at most .0014 at 20. Ten lived tries are not ten chances, though, and noise in them can be magnified greatly.
  - So incomplete tries price a skill at the practice already lived. Beyond it, a belief about practice itself is needed. The difficulty mix is one example, not something shown for this body.
- *Early lived pay foretells the kind of life, but slower movement does not (Neon, saved lives).* Level running against the back, leaving out whole settings: AUROC .91 at turn 500, .975 at turn 2,000, .994 at turn 3,000. The mean first fall is at turn 210 in back lives and 598 in level ones. Lives that moved their rule less early did not run more often. This is not a causal test: 11 of 12 settings share one actor step size, and all lives come from birth seed 1. The windows v3 and v5 carry-1 settings run the same algorithm and gave 4/4 and 1/4 level lives, so at this size luck outweighs most differences between settings.
- *Short fresh tries are a weak bar* (`update_price/fresh_tries.py`; saved lives drawn again as separate tries, each with its own memory, keeping the one that paid best in its last episode; 100 episodes in all). In v5 (4 lives) the mean goes from 364k to at most 374k; the tenth from below reaches 353k with two tries of ten episodes, where the worst single life earned 160k. In windows carry 1 (8 lives) every mix lowers the mean (315k to 209–300k). In carry 0 (4 lives, all stuck) every mix lowers it too. Many mixes were looked at and the lives are few, so the small v5 gain in the mean is not evidence of a gain. Telling level from back early is not the same as picking the best payer early.
- *What this asks of the next agent.* Two things our critic lacks: a birth belief that keeps some chance on directions its rows have not touched, and a price on a finite amount of practice, bold or spread. The rows cannot set the first by themselves. They can inform it only under some further premise: a shared unknown, a symmetry of the body, or that attempts to come resemble those made. The last looks weak for a stuck life (Neon): it has seen only small gains, so it would grow surer that nothing better exists.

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
