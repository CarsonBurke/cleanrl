# How the principle came about (log, superseded by PRINCIPLE.md)

**Careful of discretizing; respect emergence and principles.**

## The identity
A learner lives `N` acts. `m_t` is everything it carries: body state, memory, weights, record. `F_n(m)` is any number it claims to earn in the `n` acts left, `F_0 = 0`. Then for every learner, world and prior, with `m_(t+1)` the memory **after** it has learnt from the act,

    pay of the life = F_N(m_0) - sum over t of E[ F_(N-t)(m_t) - r_t - F_(N-t-1)(m_(t+1)) ].

With `V*` the Bayes-optimal pay of a whole life:

    loss of the life = [ V* - F_N(m_0) ]  +  sum of the overclaims met on the way.

It is a sum that telescopes, so it is exact and holds nothing deep. But it says what there is to do. Exploring too little is the first term, a claim below what could be had. Exploring too much is the second, claims that the life then takes back. Memory enters in `m_(t+1)`: a claim may fall because of what was learnt, and that fall is counted. Nothing else exists: no skills, novelty or phases. `F = V*` makes both terms 0.

## The approximation (withdrawn: hope as a term of its own is a part; see "One latent, one objective")
`V*` over all memories can't be computed. Take the highest claim that the whole record still permits. With one critic `f` and `D` everything lived, never reset:

    maximise over f:   f(now)  -  lambda * sum over D of ( f(s,a) - r - gamma * max_a' f(s',a') )^2

and act greedily by `f`.
- **Belief** is the second part: how badly a claim fits everything lived. It is doubt about *worth*, not about the next state, which is where the per-step bonuses failed (`td7_infogain`).
- **Exploring** is the first part, and it lasts only as long as no evidence speaks against it.
- **Planning** is in the fit, since `f` has to agree with itself along the way.
- **`lambda`** is one over twice the variance of the misfit, so evidence is counted in nats. It is to be read from the record, not tuned.
- **KDA**: for an `f` linear in learned features, the sum over `D` is held in full by two running sums, which is what a linear attention memory carries across episodes. Its erase is the least-squares update.
- **Cost**: one more term in a loss that TD7 has already.
- The square needs no correction where the world has no noise, as here; with noise it is biased.

It is **not new**: GOLF (Jin, Liu and Miryoosefi 2021), which the user proposed at the start and which was not followed up, and Maximize to Explore (Liu and others 2023), which has this very loss. `BamdpTrips.linear_life` is its exact linear case. Ours would be the whole life in place of regret per episode, the claim after the write, and `lambda` as evidence.

## What isn't settled
1. It is optimism, not Bayes. How far from `V*` it can be over one life is to be proved, not assumed.
2. The bound needs a small dimension of the claims (Bellman eluder), and a network could claim anything where there is no record.
3. `f(now)` with discount .99 looks about 100 acts ahead, not over a life.
4. A hope may be given up after a few tries of a movement that needs thousands. The belief on dynamics was (`v6`). Whether hope over worth lasts longer depends on how fast evidence on one movement speaks against its improved forms.

## What decides
Proof of the identity and a bound; then the exact small worlds that broke the loop learner, those with pay never lived above all; then one stacked run, control against this loss. If it fails, the failing term of the identity is named and that term is worked on, nothing beside it.

## Which terms are needed? (asked by the user)
The exact equation has one: a claim that agrees with pay plus the next claim, read after the write. Everything else has to earn its place against leaving it out.
- **Hope `f(now)`: not in the exact equation.** Bayes has no bonus. It stands in for what one life can't fit, the claims at memories it never comes to. An ordinary greedy critic already claims beyond its record, and running outgrew its record that way. So hope may add nothing. Null: the same critic without it.
- **`lambda`: no quantity of its own where the world has no noise.** There the rule reads "of all claims that fit the record, the highest", and `lambda` only says how badly a network may fit. If it needs tuning, that is a mark against the rule.
- **KDA: not needed for the loss.** Replay holds the record and the body's state is seen in full. It earns a place only if it holds the record cheaper, or takes evidence in faster, than replay and gradient steps do.
- **TD7's lesser of two critics, value clip and checkpoints** push claims down or hold them back. A term that raises claims on top of terms that lower them would be a patch on a patch. Take away first.

Order of arms, each one change: TD7; TD7 less its pessimism; that plus hope. Hope stays only if the third beats the second.

## One latent, one objective (this replaces the hope loss)
The user's point: a mind has no separate part for prediction, belief or optimism, and the optimum likely has none either. That agrees with the exact equation. `V*` is one function of one state, body and memory together, and belief, the worth of finding out and commitment are only ways to describe how it behaves. Writing hope or doubt in as terms was my doing. The table of terms above was the same mistake in smaller form.

**The learner.** One recurrent latent (KDA) runs through the whole life and is never reset. Worth and act are read from it. One objective: the pay of the rest of the life, learnt by agreement of each claim with the pay that came plus the claim of the next latent, *after* it took in what happened. No hope term, `lambda`, bonus, wants or doubt.

**Why exploring could emerge.** If an act changes the latent in a way that has gone before better pay, its worth rises by that alone. Nobody has to say that it was exploring.

**What stands against it, from our own measurements.**
- Learning now happens in the weights, and the latent doesn't see it: one write moved the memory by about 1e-6. An act that teaches much leaves no mark the critic could give credit to. For anything to emerge, learning itself has to happen in the latent, with the weights as the slow part.
- One life is one path through latents. That finding out pays has to be learnt from the earlier part of the same life, so it needs a life in which such moments come back.
- In one fixed body seen in full, the weights can in the end hold everything, and the latent may be ignored.

**What would show it.** The same learner with its latent cut at each episode, or shuffled between times, does as well: then nothing emerged. The identity above stays as the measure of what is lost, not as parts of the learner.

## Not TD7 with changes
The user's next point, and right: TD7 is built on the opposite premise. It holds that a step is a loose sample from a fixed problem, drawn in any order, and that learning is what gradient steps do to the weights. A Bayes-adaptive learner holds that a life is one sequence and that learning is what happens to its state along it. No list of changes leads from the one to the other. **TD7 is from here on the score to beat and nothing else.**

**From a blank page.**
- *The life is one sequence*: state, act, pay, state, ..., straight through the episode ends, which are only one more thing seen.
- *One model reads it*, a KDA stack. Its state after step `t` is all the learner is at `t`: what it knows of the body, how it moves, what it is in the middle of trying. The next act is sampled from it, and the pay still to come is read from it.
- *Two speeds.* The state learns the body, within steps and episodes, without a gradient. The weights learn how the state should learn, by going over the learner's own life again, long stretches in order.
- *One objective*, the pay of the rest of the life. Credit runs through the state, so an act in one episode can be paid for by what it made possible many episodes later.
- *Left out unless shown to be needed*: a buffer of loose steps, twin critics, target networks, added noise, a separate encoder.

**Open, in the order in which it can fail.**
1. Do weights trained on a single life make the state learn anything the weights didn't already hold? In language models learning in context comes from very many different sequences. Here there is one body.
2. Old stretches were lived with older weights. How are they learnt from?
3. Credit over many episodes is one noisy number per act.
4. Reading a life again in order must cost about what TD7's updates cost.

## Writes are errors (the user's thought, proved in `BamdpWrites`)
Erase and write is one thing: the new value less what was believed, put along the key. So the stream of writes is the learner's own account of where it was wrong, and it ties the parts together:
- **What trains the weights.** Whatever can be foreseen of a write should have been believed already. So the weights are trained until the state's coming errors can't be foreseen from the state: every later step of the same life corrects every earlier belief. That is a dense error at each step, with a direction, from one life and without other worlds. It answers a part of points 1 and 3 above: learning how to learn doesn't hang on pay over episodes alone.
- **The target is what comes**, not the learner's own next belief. A state that never writes foresees its own writes perfectly and is wrong (`foreseen` is about the true mean).
- **Doubt** is how much one will yet be overwritten. It needs no width beside the memory and no bonus.
- **Worth is held in the same state and written by the same rule.** Its error is the TD error. Pay and body aren't two learners.
- **Acting** stays the open half. A right belief is not a good life: the act has to come from the worth of the state after the write, where an act that will overwrite much is good only if better pay follows.

**First check:** in the KDA used here one write moved the state by about 1e-6. Then the state isn't where errors are mended, and the rest can't happen. The size of a write has to follow from the error.

## The one objective, proved, and what it asks (`BamdpLatent`, `BamdpWriteRule`, `BamdpMoments`)
**At every memory: nothing foreseeable in the coming correction of worth under one's own act, and no act with a foreseeable gain.** That holds exactly for the Bayes-optimal life. World model, belief and exploring are not in it as parts.
1. *It has to hold off the way too.* Asked only of what is lived, it is met by a life that misses pay two acts aside. So the claims must be right at memories never come to. That comes from where the state starts, and from there by likeness. The lived stream can't show that it is missing (`rest_point`).
2. *Whether a kind of thing is ever tried can't depend on whether it is good.* The first try comes from where the state starts (its first claims), from chance in the acts, or **from what other kinds have shown**. The last one is the way for exploring to grow within a life: trying one unknown and finding pay raises the claim of others that look like it.
3. *Writes go along the doubt for the key*, not along the key. Then later errors can't be foreseen from earlier ones.
4. *All moments of not knowing should look alike in the latent*, so that few of them teach what trying is worth. If each looks new, one life can't teach it.
5. ~~Fit the change of worth~~: withdrawn after an independent read. The comparison wasn't fair; against its own spread the change is read worse than worth.

## Which way to write Bellman's equation (the user's framing)
The equation is given. What is open is the form that one life can solve at a fixed cost per step.

| written over | what it costs | what it loses |
|---|---|---|
| body state, solved in the weights (TD7) | little | learning has no worth: the state doesn't show what is known |
| whole histories | grows without end | nothing |
| a latent mended by its own errors | fixed per step | what the latent merges (`lossy`), what stays foreseeable (`cost`), and what one path can't teach (no price known yet) |

In the third form the equation and the learning are one thing: its error is the write to the state it is written in.

**A way to read the claim** (first written as a form to build; that would have been a part). With `n` acts left write the claim as `n * rate(m) + rest(m)`: the pay per act the learner believes it can keep up, and what the present moment adds. Put into Bellman's equation:

    0 = r - rate(m) + rest(m') - rest(m) + (n - 1) * ( rate(m') - rate(m) )      in the mean.

No discount. *Corrected (`BamdpPace`):* the worth of learning does not stand in the last term: with a bounded rest no act raises the rate in the mean, and the worth sits in the rest. *Danger:* the last term multiplies every error of `rate` by the life left. `rate` has to be right to about one part in `n`, or its noise drowns the rest. That danger is in any undiscounted claim over a long life, split or not; the split only makes it visible. Kin: average-reward and differential TD.

**What the high start can and can't do** (`BamdpHighStart`). Kept apart, unknowns are tried once each and the loss is small, measured at the places the learner itself comes to. Two things break it, and both bear on the latent, not on a split of the claim. (1) Where likeness overlaps, lowering one claim lowers others never tried, and a better way can be lost for good. So the latent has to learn *what is like what*, and claims must keep to the whole record. (2) Practice. An aim discounted at .99 doesn't want practice longer than about 141 acts at the sizes met here, even if success is certain. Without a discount what is hoped for must still exceed the whole cost of the practice. What keeps a learner going, at any discount, is a latent that shows how far practice has come: the claim for the next stage then hasn't been lowered by the last (`staged`, if progress isn't lost; it would keep the learner at a way that never pays too). That again is asked of the latent, nothing is added. *Corrected after an independent read; I had blamed the discount alone.*

## Cut the equation into pieces that can be solved (the user's point)
Pay now plus pay to go is the first cut. Further cuts are allowed if they add up exactly, if each piece has a target of its own that is seen often, and if no piece multiplies another's error. **It is the equation that is cut, not the learner**: one latent, one claim, and the pieces are terms of its error.

Write the memory as where the body is, `o`, and what is known, `k`. Adding and taking away `F(o', k)`:

    error = [ r + F(o', k) - F(o, k) ]  +  [ F(o', k') - F(o', k) ]
              living, knowledge held          learning, body held

- *Living* is the ordinary TD error at fixed knowledge: seen at every step, and all of what TD7 learns.
- *Learning* is what one write did to the claim **at the same place**. *Corrected (`BamdpPace`):* that is not what finding out is worth, and it can be negative in the mean when the new place is itself the news. The right account compares the new plan with the old one, both at the new memory.
- With `F = n * rate + rest`, learning is `n * (rate after - rate before)` at one place, plus the same for rest.
- A third way to look: which part of an error a write could still have mended, and which only better keys could. Both the state and the weights see the whole error; nothing sorts it.

A cut by length is possible too, `F` over `2n` acts being `F` over `n` twice, each half with a shorter target. Kin: TD(Δ), successor features, differential TD. Where it stands: exact as sums; that the pieces are easier to learn is a hope to be measured, by the variance of each.

## This is a Kalman TD (the user's recognition)
`only_rule` with `worth_key` is Kalman temporal differences (Geist and Pietquin 2010) come to from another side: claims `key . w`, the error of one act observed at the *difference* of two keys, `d = x - x'` without discount, written along the doubt, `P d / (v + d'P d)`. We should have named it.

**Why it reaches far.** One-step TD moves news back one link per write, so a claim `n` acts long takes about `n` passes. Here each link is a statement about a difference, and `P` holds how all claims hang together, so one write moves every claim that rests on that link. Differences add along the way, `x_0 - x_n = sum of d_i`: what is known of the links is known of the whole length, after a single pass, however long. Errors of links **add** and are not multiplied. That is what bootstrapping to great lengths needs, and it needs no discount.

**No discount (the user).** Geist and Pietquin carry one along, but only because the task they are given has one; the filter doesn't need it. TD needs it to keep a wrong guess from feeding on itself. Here a pay is an observation of a difference between two claims, and how far a claim can be trusted is what `P` says, not a number set beforehand. So none in the learner, and none to be tuned.
One thing follows. What is the same from step to step cancels in a difference of keys, so a claim over places alone can't hold a steady pay: on a loop of 5 places paying 1 an act in the mean it gets the places right relative to each other and is wrong by 1 at every act for ever. If the key also shows the acts left, the same write finds the 1 an act by itself, and only the noise remains (2,000 acts, one pass). So the claim is about the life that is left, and the state has to know how much that is.

**Chance, and a way through that adds nothing** (my proposal, being proved or broken). The next key `x'` is partly luck, and a write along `x - x'` moves the claim of what came as well. Under chance that makes lucky and unlucky outcomes look alike, and finding out lives on their being different: `BamdpStack.surprise`, and in small worlds plain Kalman TD ends with the smaller errors and the lower pay. But the state foretells the next key as it foretells everything. **Write along `x - x̂'`, the key it foretold**, and leave the claim at what really came as it is. The surprise is then noise of a size the state also knows. Where nothing is luck, as in the body here, `x̂'` becomes `x'` and it is Kalman TD again. If this holds, a world model isn't an extra: it is what the write of worth needs.

**What stands against it.**
- With chance in the world the noise of successive links is tied together, and the plain rule is biased (Geist and Pietquin's own finding; coloured noise repairs it for a held policy).
- The best next act changes as claims change, so old differences go out of date.
- Errors that add still add: a steady error `e` per link is `n e` at length `n`. Only errors that average out grow as the root.
- `P` is square in the width of the keys, and keys that learn make it stale. Measured: after 100k steps it thinks itself sure and mends 3e-4 of its errors.
- In our memory it is `P`, not the weights, that carries the far reach. A KDA without it is one-step TD.

## Born hopeful, corrected by its life (`PrincipleChecks`, by the independent reader)
**The one error doesn't bring exploring by itself; I had hoped it would, and that is refuted.** A learner can hold everything there is to know, never meet an error, and miss all there was. What decides is where it starts: *if nothing along its own life can be foreseen as an error, the life is optimal exactly if its first claim wasn't too low* (`start_decides`). And what a start too high costs is exactly the claims the life then takes back (`loss_split`).

This is Bayes, not a gap to fill with a mechanism. A Bayes-adaptive problem is only given with a prior, and in this learner the prior is what the state believes at birth, worth included. No term, bonus or switch: a state that starts by claiming much, and every later moment corrects it.

**Which worth.** The pay this learner will get in the life that is left, its own learning included. Not what one who knew the world would get: that one never lacks hope but doesn't see the price of finding out (`informed`).

**What stays open, and may be the best of it.** What the state expects of things it has never tried is itself something it foretells, and every first try corrects it (`from_others`). So hope needn't stay what it was at birth: a life in which new things paid comes to expect much of the new, one in which they didn't stops. Then only the very first hope is given and the rest is learnt. **Proved, with a limit** (`HopeChecks`): a start too high is then paid for once and not once for each kind, but hope is corrected both ways only while it is above what is known; once below, nothing is tried and it is frozen. So the start must be high *and firm* (height times firmness is the stock that failures use up; more doubt makes hope die sooner), on the scale of the rarest thing worth finding. Where trying pays in the mean, sharing hope gives nothing over a high start for each kind.

## The claim is of the pay to come (`BamdpPace`, `BamdpStack`, `PRINCIPLE_TEST.md`)
One state and one write already do all that the pieces would do (`parts_are_one`, `every_piece`). *Corrected after an independent read:* what is short in `key_must_know` is not the key but the claim. **A claim of the next act's pay sees nothing to gain in finding out. The claim must be of the pay to come, with what will be done after finding out counted in.** One state can hold that in two ways: a claim for each plan, or a key that shows what is known, doubt included. The second needs far fewer claims, and it is what depth gives, the reading of one layer shaping the question of the next (`BamdpStack.holds`: exact in that world; the reading must also show how doubts lean on each other, `cross_doubt`). So depth is the economical way, not the only one.

What this doesn't give: the toy learners could see their memory when they acted and still didn't explore where a first try is dear. Being able to hold the claim isn't yet learning it.

## Guard (the user, again): no parts
The cuts above (rate and rest, living and learning, what the state mends and what the weights) are ways to *look at* one error. None of them goes into the learner as a head, a loss, a switch or a rule. The learner is one state, one write, one error:

    the state foretells; what comes differs; the difference is written along the doubt.

Pay to come is foretold like everything else. If that is right, rate, moment and learning show up in the latent by themselves, and the cuts are how we check it. If one has to be put in by hand to make it work, the principle is short of something, and that is what to look for.
