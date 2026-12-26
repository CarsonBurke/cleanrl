# One policy, one memory, one value, one life

First draft, nothing measured or run. It replaces the goal lists of v3 to v11 and `one_rule`. Everything here is open to attack.

## What the proofs ask for (`session_theory_v1/THEORY.md`, "One policy for the whole life")
1. Claims run past the ends of episodes.
2. The policy commits: its acts are nearly certain given its memory, and differ from stretch to stretch.
3. The law of what it commits to moves by exponentiated claims, corrected by its own surprises (`one_life`).
4. With `m` trials in a life, a single trial has to be good with a chance of about `2 φ / m`, or trials have to tell about each other (`needed`, `few_nats`).
5. A way back.

## Draft
- **A want is a vector `z`** over what the body can change in a stretch, with pay as one of its coordinates. Living by pay is the direction `z = pay`, not a special case. One actor and one critic, both conditioned on `z`, trained off policy on the whole stream for the reward `z · x`, `x` the change over a stretch.
- **One memory for the life**, the KDA with writes along the uncertainty of the key. It reads each stretch (state code, `z`, `x`, pay) and holds two linear laws: what a movement pays, and what movement follows from committing to `z`. The second is where the learning shows: it grows with practice.
- **The law of `z` is a Gaussian that the claims tilt.** Base: the covariance of what the body has been seen to do, `S`. Claims linear in `z` with coefficients `θ`. Then `base × exp(η · claim)` is again a Gaussian, with the same covariance and its mean moved by `η S θ`. No list, no argmax, no bonus to add. This is the learner of `one_life` in closed form.
- **Keeping on** comes from memory of the own acts: go on with chance `k / (k + 1)`, or a law of the length learned from the same memory.
- **Giving up and living by pay** are the same tilt: when no movement promises more than pay, the mean of `z` is pay.

## Where I expect it to break
- *Pay is an outcome and a direction at once.* If pay is a coordinate of `x`, what movement pays is trivial along it and the tilt goes to pay for ever. The late gain must come from the claim "what committing to `z` will come to", and `practice_memory` found that such claims to the end of a life are far too narrow (23% within one width) and choose badly.
- *What is not known is what the body can do, not what pays* (`td7_selves/WANT.md`). There the width was about pay and never tried an unfree movement.
- *Practice changes the learner*, so the claims drift; `one_life` promises nothing against having practised all along.
- `η`, the length of a stretch, how fast `S` follows the body, and which coordinates count are still set by hand.

## To be known before any training (recorded lives only)
**The guess.** `p`: the chance that a draw from the tilted Gaussian, after the random steps, is a direction that later paid. Needed: about `2 φ / m`, 2 to 3% at 50 trials. Beside it the same for the untilted `S`, and for directions drawn evenly.
**The claim.** Does "what committing to `z` will come to", from the first `k` stretches of practice, rank the directions that later paid above those that did not, and better than the change reached so far?

---

# Attack on the draft (a second author)

## A. Written before the first number of this file

**Known already, so it can't count as success** (`WANT.md`, `practice_memory/RESULTS.md`):
- The coefficient of pay on +pitch is +3.8 (.35) at 26k, ten times any other, in 20 of 20 phases. Only pitch and height are free. With freedom in the body the pick is .95 pitch; with the covariance over 400 steps .71, cosine .7 in 19 of 20; with the plain covariance over 30 steps it is mostly speed (pitch .12).
- So "tilted + a body that knows freedom gives +pitch" is a known result under another name. New here: the chance under a finite tilt, for draws and not for the best pick; what the base does alone; how much hangs on units and on what "paid" means; and the claim at equal own practice.
- Change so far ranks +pitch first 50k before it pays in 7 of 7 lives, and claims to the end of a life hold 23% within one width.

**What the lives practised.** Bare signed coordinates (a quarter of life) and points on the ray from one signed coordinate to pay (another quarter). Never two coordinates at once. So "a direction that later paid" is, by the data, *one* direction with one tolerance measured: towards pay. That a draw at cosine .7 from +pitch would have paid is an assumption, and wants with little practice are unknown, not failed.

**The guess** (`guess.py`). 18 coordinates: 17 changes in ranges under random acting, and pay in its own random range. Base: *even* (in ranges; in units of the change per step, which v8 uses), `S30`, `S400` (covariance of change over 30 and over 400 steps), `F S30 F`. Draw `z ~ N(kappa S theta / sqrt(theta' S theta), S)`; `kappa` is `eta` times the spread of the claim under the base, so it has no units and costs `kappa^2 / 2` nats. `kappa` 0, 1, 2, 2.8 (the 3.9 nats that one life of 50 trials makes up), 6. `theta`: the coefficients of WANT.md (start state held), or pay alone, which is the draft read literally.
A draw *paid* if
- P1: its 17 movements have cosine .7 or more with +pitch;
- P2: its largest movement is +pitch (what a list of 34 would have called it);
- P3: *its answer paid.* Of all behaviours recorded in a life after rolling paid (each bare want, each kind of mixture, the pay self), the one with the largest `z . x` rolls and pays at least .9 of the pay self. This needs no single coordinate, but takes learning as finished and the recorded behaviours as all there are.

Reading: the guess is *good* if P1 is above .03 in at least 18 of 20 phases. It is *good because of the tilt* if the lift over `kappa` 0 is 2 times or more, *because of the base* if `kappa` 0 beats even directions by 2 times or more.

| forecast | P1 | P2 | P3 |
|---|---|---|---|
| even | < .001 | .03 | .35 |
| `S30`, no tilt / 2.8 on `theta` / 2.8 on pay | .005 / .02 / .005 | .02 / .05 / .02 | .35 / .5 / .2 |
| `S400` | .15 / .6 / .3 | .3 / .7 / .4 | .45 / .8 / .5 |
| `F S30 F` | .35 / .9 / .5 | .45 / .95 / .6 | .5 / .9 / .6 |

Chance that the literal draft (`S30`, pay in `x`) passes: .15. I also expect even directions to do well on P3 (.35), because in the long run every coordinate but pitch and distance only comes back to where it was: `z . x` over an episode is then nearly `z_pitch x turning + z_pay x pay` whatever `z` is. If so, the 17 dimensions are an illusion of choice and the number of trials isn't the bottleneck.

**The claim** (`claim.py`). For each life and each of the 34 bare wants, the first time its own practice reaches .25, .5, 1, 2, 4k steps. Scores at that moment, all online: *change* so far (last 1k own steps); *pay* so far; *draft*: the two linear laws, movement from practice (one law for all wants, growth per doubling, exact Gaussian write) times what movement pays, carried on to the want's practice at 30k own steps, with the pay law (a) frozen from the random phase, (b) written on through the life; each as mean and at one width; and `b0 f`, which needs no practice.
Read: rank of +pitch among the wants that got as far, over the lives where it paid; and the rank correlation with what each want later paid. The draft's claim is *of use* if in the lives where pitch paid it ranks +pitch strictly better than change so far on average at two of the five points and not worse at the others.
Forecast: change so far ranks +pitch about 5th of 30 at 1k and 2nd at 4k; (a) about 1.5 at all points, which is `b0`'s sign at work and known; (b) worse than change (chance .8). Of use beyond `b0 f`: .15.

## B. Written after the tables of A (jobs 47508, 47510) and before the next numbers

**P3 was badly posed.** After rolling first paid nearly every recorded self rolls, the pay self too, so "its answer rolls" is close to certain for any draw that likes pay or pitch (`z` = pay scores .98 to 1). It is no evidence for a guess. What a practising life needs is a want that *keeps to the roll before it pays*. **P4** (thought of afterwards): the same question among the behaviours recorded between the time bare +pitch first made 20 ranges per 1k steps and the time it paid; success is that the answer turns at 20 or more. Non-pitch behaviours come from all eleven lives in that span of life time. Forecast: even .45, pay alone 0, `S400` with 2.8 nat-widths on `theta` .75.

**The test that could kill the design of section C** (`price.py`). The design has no `z` that is drawn: one policy lives for `pay + p . x`, and `p`, the *shadow price of movement*, is the derivative of the whole-life value in the stock of movement `K` done so far:

    p_k = (T - t) x theta_k x (d rate_k / d K_k),    rate_k = c K_k^a,    so    d rate / d K = a rate_k / K_k

`theta` frozen from the random phase, `a` from the pay self alone: the slope of ln(its speed) on ln(distance it has covered) up to now. `K_k`: all forward movement lived so far along `k`, by any self, the random phase included. No number in it is fitted to pitch. The policy goes on practising as long as `p . x` is worth what it gives up:

    R_k = p_k x (rate_k - rate of the pay self) / (pay of the pay self - pay of self k)  >= 1

Beside it the same with own practice `n` in place of `K` (`rate / n`), which needs a `z` to be booked on. Looks every 5k steps from 40k on; `T` = 1M; rate and pay over the last 1k own steps, pay self over the last 20k life steps.
- *Holds*: in 6 of the 7 lives where pitch paid, `R` of +pitch is 1 or more at 80% of the looks between its first 1k own steps and the time it paid.
- *Before it moves* (20 ranges per 1k steps): the same share, reported apart. This is where I expect it to break, since `R` goes with the square of a rate that is then near 0.
- *Lets go*: of all own steps on the other 33 wants, at most 20% were lived while their `R` was 1 or more.
- *The law carries over*: the slope `a` of +pitch, first 1k steps to paying, is within a factor of 2 of the pay self's in 5 of 7 lives.
- *One life can't show it*: how much of ln `K` of the pay self is told by life time alone (R squared). Near 1 means that a value fitted by temporal differences on this life can't tell "I have practised" from "it is late".

The design is dead as written if it doesn't hold or doesn't let go. Forecast: holds .3, lets go .8, carries over .4, both of the first two .25.

## Written after the first run of `price.py` (job 47512), before the next numbers

By the reading above the design with `K` is dead as written: it holds in 5 of 7 lives, not 6. Booked on own practice `n` it holds in 7 of 7, but in v1 and v4, where pitch never paid, it holds on to the end as well. So the open question is no longer whether it holds on but whether anything makes it let go.

**Correction by its own surprises** (after the fact, one version, reported whatever it says). A want's claim over a doubling of its own practice is that the gap to the pay self closes by `theta (2^a - 1) rate`. At 1, 2, 4, 8 ... k own steps the memory compares and learns one factor `g` for that want, prior N(1, 1), noise learned from 1 pay per step. The rule then uses `max(g, 0) x R`. The gap and not the pay is used because all selves get better together (the fault of `one_rule`). Added life: v11_fine, where the roll came and paid less than running (its price uses `theta` of the coarse random phase).
Forecast: holds in 5 of 7 (.5); lets go for good before the end in v1 and v4 both (.35), in v11_fine (.25). There rolling did close the gap for a long time.

**Added at the coordinator's request, after `BamdpBodyKnown`** (`rho.py`)
- *p0*, the chance that an untilted draw paid. From the first tables: `S30` 0 in 80,000 draws by P1, `S400` .002, `F S30 F` .23, `S400` in units of a typical step .35. New: with each draw called by its largest movement, the chance under the two extreme fillings, all unknown wants fail or all pay. Unknown: under 10k own bare steps in every one of the eleven lives. Also at 5k.
- *rho*, over wants within a life: movement along the want in its first 3, 5 and 10 bare stretches against its pay over its last 1k own steps, for wants with 3k own steps or more; Pearson and rank; with pitch and without. Mean over lives with the standard error over lives, which is too small as the lives share body and wants. Beside movement: the same times `b0`, and `b0 f`.
- *Selection*: v1 and v1_pitchenc gave every want about 7k own steps, so they have nothing missing. For the others the two extreme fillings of rho: missing wants get the least or the most pay seen in that life, set so that rho is largest or smallest.

Forecast: rho of plain movement .0 (between -.15 and .15), of `b0` times movement .15; bounds in the lives with choice wider than -.6 to .6, so nothing learned from them; p0 between 1/34 and .9 by the list.

## Written after `VISION.md`, before the numbers of `write.py`

The design under test is now the one of `VISION.md`: one memory `b`, one value `V(o, b, life left)` with its target at the memory after the write, one policy that climbs it. Whether one function holds over time scales is tested by someone else. Here: **is there anything in "after the write" for a value to learn and a policy to climb?**

*Memory measured.* Fixed random features of (state, action), 256, unit length; exact Gaussian write; width `w = k' P k`, `P = (1 + sum k k')^-1`. Streams as recorded: the plain TD7 life (tape, 1M steps) and the rebuilt life of v11_fine (510k steps, half practice, pitch learnt from about 175k on).
1. *Size.* One write lowers the width at the next step's key by `c^2 / (1 + w)`, `c = k_next' P k`. Its share of that width, and that share over the spread of ln width between states. **The naive ablation is empty** if from 100k on the median share is under 1e-3 (TF32 products round at 5e-4) or under 1% of the spread. Forecast: share 1e-3 at 100k and 2e-4 at 500k, .1% of the spread: empty (.85).
2. *What a value would learn from replay.* Pay of the next 100 steps against ln width at the time, on the tape: *between states* (10k-step blocks held fixed), *over time* (64 regions held fixed), *both held fixed*. Only the last is "this region got narrower than the others did, and pay there rose more". Slopes with standard errors by region. **The sign can't be trusted** if between states and both-fixed differ in sign or by 3 times. Forecast: between -2, over time -5, both fixed -.5 and under 2 standard errors (.6). In words: a value learns first that narrow is where the policy already is, and so to stay there.
3. *Where the climb points.* To first order the worth of a write is `life left x k' P G P k / (1 + w)`, `G` the mean of `g'(w) k k'` over the places the policy lives in. With `g = -ln w` I compare this for steps that turn (over 20 ranges per 1k steps over 100 steps) and steps that don't, `G` from the last 20k steps that don't turn, in the v11_fine life at 60, 100, 150, 200, 300k. **It doesn't lead to the roll** if turning steps are worth less than the others at 3 of 5 cuts. Forecast: they are worth about half (.7), since a write at a far place narrows little at home.
4. *Its size.* With the both-fixed slope as the price: mean and spread over steps of the worth of a write, beside the spread of one-step pay. Usable if its spread is 10% or more. Forecast: yes (.7): `life left / steps lived` is large.

### Written after the first run of `write.py` (job 47523), before the order in time

Forecast 2 was wrong: the slope with both held fixed is -2.7 (.19) early and -1.2 (.16) late, close to the other two, so the reading set beforehand says the sign can be trusted. It still can't tell "practised, therefore better" from "better, therefore visited". What a policy climbs is pay that rises **after** the write. So, same cells: narrowing from block t to t+1 against the rise of pay in the 5 blocks after it, and against the rise in the 5 blocks before it, block means taken out, width at t held fixed. **The price is unusable** if the slope on the later rise isn't above 0 by 2 standard errors, or is no larger than on the earlier rise. This test was thought of after the numbers above. Forecast: earlier +1, later about 0 (.65).

---

# Results

## A. The guess and the claim of the draft

**Guess** (`guess.py`, job 47521; 20 random phases x 4,000 draws; tilt on `theta` with the start state held). P1, cosine .7 or more with +pitch:

| base | no tilt | tilt 2.8, `theta` | tilt 2.8, pay alone | forecast (none / `theta`) |
|---|---|---|---|---|
| even, in ranges | .001 | .024 | | < .001 / - |
| `S30`, the draft read literally | 0 of 80,000 | .000 | .000 | .005 / .02 |
| `S400` | .002 | .162 (least phase .005) | .023 | .15 / .6 |
| `S400`, units of a typical step | .350 | .971 | | not forecast |
| `F S30 F` | .234 | .927 (least phase .843) | .453 | .35 / .9 |

- The literal draft fails. `S400` passes only tilted, `F S30 F` with or without. What passes does so through freedom or through units, both known from `WANT.md`: no new success.
- **Units decide.** The same law in ranges or in typical steps gives .16 or .97. A reward vector drawn from the covariance of what it weighs isn't invariant to units; whitened, the base says nothing.
- **Two dimensions, not 18.** Reward on the change of a bounded coordinate cancels over an episode. Bounded coordinates reach 6 to 15 ranges per 1k steps (58 once), pitch 200 to 300. Only turning and distance last. "Pitch" is on the list because someone unwrapped it.
- *Paid* means "+pitch paid", since lives practised only bare signed coordinates and rays from one of them to pay. A direction with two coordinates was never tried.

**Untilted chance p0** (`rho.py`, job 47519). By P1: even .001, `S30` under 1e-4, `S400` .002, `F S30 F` .23. By largest movement, unknown wants all failing or all paying, at 10k own steps (6 known to fail, 27 unknown): even .029 to .82, `S30` .0004 to .91, `S400` .053 to .84, `F S30 F` .242 to .258. At 5k all 33 others count as failed, but pitch itself needed 11k to 51k, so 5k refutes nothing.

**rho**, early movement against later pay over wants. Only v1 and v1_pitchenc have no missing wants (34 each, about 7k own steps, none paid): +.04, -.04, -.12 and +.07, +.06, -.07 for 3, 5, 10 stretches, each with standard error .17. Forecast 0 +- .15: right. Everywhere else the extreme fillings span about -.7 to +.85. The data can't tell .1 from 0 or -.2.

**Claim** (`claim.py`, job 47510), mean rank of +pitch over the 7 lives where it paid, at .25 / .5 / 1 / 2 / 4k own steps, among about 24 / 16 / 11 / 6 / 4 wants:

| change so far | draft, pay law frozen | draft, pay law live | `b0 f`, no practice |
|---|---|---|---|
| 12.7 / 6.9 / 2.6 / 2.4 / 1.1 | 8.1 / 2.3 / 1.1 / 1.1 / 1.0 | 13.1 / 12.4 / 6.1 / 4.3 / 3.0 | 1.0 at all five |

By the reading set beforehand the frozen claim is of use against change. All of it is the sign of `b0`, known before; beyond `b0 f` it adds nothing, and the live law is worse than change. Both as forecast.

**The shadow price** (`price.py`, jobs 47512, 47520). Dead as written: with total movement `K` it holds in 5 of 7 lives, 6 needed. With own practice it holds in 7 of 7, but then it needs a `z` to book on.
*Correction of what I wrote above:* holding on in v1 and v4 is no failure to let go. +pitch had 2k to 7k own steps there and needed 11k to 51k elsewhere. The one real test of letting go is v11_fine, where the roll came and paid less: the rule corrected by surprises still held at the last look, 500k of 500k.
Its law of growth doesn't carry over: slope .57 to 1.07 for pitch, .25 to .59 for the pay self, within a factor 2 in 1 of 7 lives.

## B. The design with a want `z`

- Yes, it is a skill list in disguise. The list is in the coordinates, the unwrapping and the units.
- v8 already has the vector critic, the want in the actor and the units. The draft adds only the choosing law, which is the part that fails.
- The tilted Gaussian learns only from claims (`linear_stuck`); its corrections must be kept per want. Few wants last, so that is two or three numbers, not a law over 18 dimensions.
- 500 to 1,000 episodes hold about 50 practices of 5 to 15 episodes. A law over directions has 50 samples at best, and in most lives one success.

## B. The design of `VISION.md`

**What "after the write" is.** Write `V = L rho(b) + h(o, b)`, `L` life left, `rho` the outlook for pay per step. The error of Bellman's equation is

    r - rho(b) + L [rho(b') - rho(b)] + h(o', b') - h(o, b)

Target before the write drops the bracket, target after it keeps it. So the claim of the vision is, exactly to first order, one extra reward per step, `u = L [rho(b') - rho(b)]`. With Gaussian writes both ways a write can be worth something, less width and more chance to find a better mean, have the same form:

    u(k) = L k' P G P k / (1 + k' P k),    G = mean over places j the policy lives in of g_j k_j k_j',    g_j = sigma^2 rho_mm / 2 - rho_w

All the learning about learning sits in the weight `g`, its sign included.

**Numbers** (`write.py`, job 47527)

*1. One write is too small to be read.* Median share of the next key's width taken by one write: 7e-5 at 50k, 6e-6 at 100k, 1e-7 at 500k (forecast 1e-3 and 2e-4); in units of the spread between states 1e-5 and below; v11_fine 2e-6 at 100k. This isn't the features' fault: by Cauchy-Schwarz the share is at most `w / (1 + w)`, and `w` is about dimensions / steps. Counting evidence by episodes cancels out of it. Only forgetting raises it, and then the memory isn't one of a whole life. **Feeding a network the memory before or after the write compares two arms that are the same to rounding.** The bracket has to be computed in closed form.

*2. Its size is not the trouble, its price is.* Pay per step for one unit of ln width, on the plain TD7 life:

| | 30k to 300k | 300k to 1M |
|---|---|---|
| between states | -2.67 (.43) | -1.79 (.18) |
| over time | -3.15 (.05) | -1.02 (.05) |
| both held fixed | -2.66 (.19) | -1.24 (.16) |

The third row was forecast at -.5 and not significant: wrong. By level, narrow goes with pay. In order of time it turns round. Pay gained per unit of narrowing, over 5 blocks of 10k steps, all data:

| | width at t fixed (set beforehand) | nothing fixed | region's trend fixed |
|---|---|---|---|
| before the narrowing | -.50 (.10) | -.51 (.10) | -.74 (.06) |
| after it | **-.47 (.10)** | -.47 (.10) | -.69 (.07) |

Set beforehand: unusable unless the later rise is above 0 by 2 standard errors and larger than the earlier one. It is below 0 by 4 (early in life alone: -.08 (.24), nothing). Forecast "about 0": wrong in size, right in the verdict. So the same life prices a unit of narrowing at +2.1 by level and -.5 by order, and a value trained by its own Bellman error can land on either. Neither number is causal: the policy chose where to go.

*3. That price is multiplied by `L`.* With the level price the spread of `u` over steps is 6.9 at 100k, 3.0 at 200k, 2.2 at 300k, .45 at 500k, against a spread of one-step pay of 2.0, 2.6, 3.0, 3.2. So `u` is usable by the reading set (as forecast), and for the first 200k steps it outweighs pay, with a sign nobody knows.

*4. The climb has little direction.* Turning steps over others in v11_fine: 1.04 at 200k, 1.16 at 300k, .38 at 450k (forecast .5). At 60k, 100k and 150k hardly a step turned, so the reading "3 of 5 cuts" can't be taken, and nothing here shows that the climb starts a roll. Steps of the random phase are worth .6 to .9 of recent ones there. A write is worth about the same wherever it is made.

**Other faults, reasoned and not measured**
- `b` holds what the memory was told, not what the networks have learned. Practice pays through weights, which the write doesn't see. Width stands in for skill only as far as section 2 lets it.
- One life is one path in `b`, and `b` moves with the clock. What the policy climbs is the slope of `rho` off that path. Only a function that is the same for all keys and scales can supply it, which is the bet, tested elsewhere.
- Nothing in it lets go by itself, and the only recorded case of a skill that came and didn't pay is v11_fine.

## C. The version I would defend, and could be built

**Memory.** One matrix and two vectors per arm, never reset: `Lam = I + sum k k'`, `P` its inverse, `m = sum k y`. `k` is 256 fixed random features of (state, action), scaled on the random phase, unit length. Fixed, because keys made by an encoder that trains go stale. `y` is the mean pay of the next 100 steps. This is a KDA write with the exact gain in place of a learned gate and no decay. It is a sum, so it is written once per episode from the replay rows; ends of episodes need no care.

**Replay.** Nothing is stored per row. A sample is judged at *today's* memory: "what would doing this again be worth now". At each episode's end compute `P` (one 256 Cholesky, float64) and `M = P G P`, `G` from the last 20k steps. Per batch, with `K` the keys (256 x 256):

    w = ((K P) * K).sum(1);   u = L * ((K M) * K).sum(1) / (1 - w)      # 1 - w: P already holds this row

Two matrix products and a gather. I estimate 3 to 5% of an update; not timed.

**Value.** The critic stays TD7's, gamma .99, one episode deep. `L rho` is never regressed by it, and an error in the level of `rho` moves no action. In `_core` (`cleanrl/shared/td7_stack.py`) the only change is the reward:

    reward = reward + S["after"][:, None, None] * (u - u.mean(1, keepdim=True))[..., None]

The mean is taken out so that `u`, about 30 per step at 100k at the level price, doesn't fill the critic's range. Episodes have a fixed length here, so a constant reward changes no choice; with early ends it would. `S["after"]` is 0 or 1 per arm, data like `S["mean_target"]`, so one graph serves all arms.
`rho` is fitted once per episode, by ridge, on key-relative reads (prediction, ln width, ln steps, ln life left), with a target over m episodes: `[sum of pay over m episodes + (L - m) rho(b after them)] / L`. Its derivative gives `g`. What form it has is the question of the scales test.

**Policy.** TD7's actor, unchanged. It climbs `u` through the critic.

**Ablation.** Three arms, same seed, same graph, `u` computed and logged in all: *before* (`after` = 0), *after* (1), and *after, shuffled*: `u` permuted within the batch, same size, no aim. Without the third, a gain could be extra noise in the reward.

**Set by hand:** 256 features and their scale (sizes above depend on it, not the bound); 100 steps for `y` (the critic's horizon); 20k steps for `G`; m; the ridge on `rho`; length of life. No decay, bonus weight, list, phase or stopping rule. With `g` wrong nothing caps the damage; a share of episodes lived with `u` = 0 would (`insured`), at the price of a second policy.

**Most likely failure.** `g` comes out positive because narrow is where the good policy lives, `u` pays for staying there, and the arm is TD7 with less exploration.

## Verdict

No version is worth a training run yet. The run is cheap to build; the missing part is `g`. **What must come first:** a `rho` fitted on a life up to some time whose `u` ranks *later* gains, more than it ranks earlier ones and with the right sign. The plain width fails that. If the scales test yields such a function, build section C with the three arms. If it doesn't, a life that chooses its own practice can't supply the price. Practice shared out regardless of pay could, since only then is "narrowed, then better" not "better, then visited". v1 and v1_pitchenc come close: every want got about 7k own steps. They are the place to look next for the price of small gains. They can't price a large one, as no want paid there, and 11k to 51k steps for each of 34 wants don't fit in one life.

---

# Correction, and part C again: a memory of what I can do

**Correction to sections B and C above.** "After the write" is what a usual recurrent critic does. The bracket `L [rho(b') - rho(b)]` is therefore nothing new in the objective: the vision *is* a recurrent critic over a whole life. My closed form only made visible a term that such a critic has and can't resolve (1e-6 of its input, tens in a value of 1e7). The arm *before* is planning in the mean model and is not the one to beat. The three arms of C are withdrawn, with the width term.

## Written before the numbers of `ability.py`

**State.** Three parts, none a list, none read off the weights. (1) *What I have been doing here*: a KDA memory from fixed features of the state to my act less the act I would take with a blank memory, at decays that double from 100 steps up. (2) *How it goes*: gap of pay to running and movement made, at the same decays; fast less slow is how it has been moving. (3) *How it went when I did something like it*: a kernel over my own past stretches, near if they did the same thing, with gap, trend, movement and amount.
**Value.** `q` = worth of keeping on for as long again, over returning to running, per step of life left: `q(x) = E[ n gap / L + (L - n) / L max(settle(x'), q(x')) ]`, `settle` the gap to be expected if it is then kept for good; 0 is returning. Data: every stretch of life at every length, each doubling of own practice one sample.

**Known already** (`practice_course/RESULTS.md`): pay, change, their trends and own practice, booked per want, don't foresee the rise of pitch at 50k steps (error 2.49 against 2.53 for no change), unless lives in which pitch had paid are in the prior (1.60). So a pass that needs those is memory of pitch, not a law of skills. New here: the value of keeping on, its sign, booking without a list.

**Test that could kill it** (`ability.py`). State from stretches before t: gap `g` of the later half of own practice, its rise over the earlier half, movement along what it now does, its rise, ln amount, amount over life left. *Booked* per want (best case, uses the list) or *by likeness* (cosine of whitened movement, fourth power). Truth `Z`: the gap in the last quarter of twice the practice, where the life went that far. Fits, ridge on standardised features: *other lives* (twins v3 left out together), *other lives without pitch*, *own life so far*. Looks every 20k steps.
- **R1, rank.** Over wants at one look, rank correlation of `q` with `Z`, less that of the present gap with `Z`: above 0 by 2 standard errors over lives.
- **R2, sign.** `q` > 0 for +pitch at 70% of looks from 1k own steps to paying, in 5 of the 7 lives with take-off; and at no more than 20% of looks at wants that never paid, in lives with take-off and in those without (v1, v1_pitchenc, v3_pitchenc, v4), each taken by itself.
- **R3, letting go.** v11_fine: `q` of +pitch is 0 or less at the last look.

**The state is dead** if *other lives*, booked, fails R1 or R2: then it doesn't hold what is needed even for one who has seen other lives. **The design is dead for one life** if *own life*, by likeness, fails either. Forecast to pass both: other lives .3, without pitch .1, own life .05.
Caveats: only wants the life went on with have a `Z` (share reported); in lives with take-off few others got far; pitch is the only one that ever paid.

### Written after the first run of `ability.py` (job 47529), before the second

The first run had a fault: wants with one stretch have no earlier half, so everything booked came out undefined. By likeness, `q` was never above 0 for pitch in any fit but a few looks of *own life*: R2 fails as set.
But R2 may have been posed so that nothing could pass. Once the roll pays, the pay self rolls too, so the gap to *today's* running stays near 0 however much the practice was worth. Second run, faults mended, readings unchanged, with two additions thought of afterwards:
- **A seer.** The realised worth of keeping on, best stop among all later doublings, the gap at the stop taken from the last quarter. If the seer itself isn't above 0 at 70% of looks at pitch in 5 of 7 lives, R2 can't be asked of these recordings with that gap.
- **Gap to running as it was at the look**, which counts what practice gave to all selves, and also everything running would have learned anyway. The two gaps err in opposite directions, so only a result that holds in both counts.

Forecast: today's running, seer above 0 in 2 of 7 lives; running as it was, the seer in 7 of 7 but also at more than half of the looks at wants that never paid.

### Written after the third run of `ability.py` (job 47533), before the last

The seer says which gap can be asked. Today's running: above 0 at 70% of looks in 1 of 7 lives (v11), so R2 couldn't be passed. Running as it was: 5 of 7, and rarely above 0 at wants that never paid. So R2 is read on *running as it was*. My forecast that this gap would flatter every want was wrong.
In the second run (47530) that gap was chained over a doubling from two different levels of running. Mended (47533), `q` trained on its own Bellman error **diverges**: 65 to 140 pay per step in fits from other lives, up to 226 on own life, where no real gain exceeds a few. A max, a linear fit and few samples are enough for that.
Last form: `q` fitted straight on the realised worth, best stop in hindsight (for *own life*, among what was lived by the look). It can't diverge and leans towards the design. Same readings; no further form will be tried. Forecast: other lives, booked, R1 passes (.6), R2 fails (.8); own life by likeness fails (.95).

## Results of `ability.py` (final run 47537; earlier 47529, 47530, 47533)

`q` fitted straight on realised worth, gap to running as it was at the look. R1: rank correlation with the later gap, less that of the present gap, 9 lives with the twins as one. R2: lives of 7 in which `q` > 0 at 70% of looks at +pitch; then the share of looks at wants that never paid.

| fit | booked per want: R1 | R2 | by likeness: R1 | R2 |
|---|---|---|---|---|
| other lives | +.086 (.041) | **0 of 7**; .08 with take-off, .03 without | +.057 (.070) | 0 of 7; .04, .01 |
| other lives without pitch | +.026 (.060) | 0 of 7; .04, .01 | -.022 (.061) | 0 of 7; .03, .00 |
| own life so far | +.150 (.068) | 0 of 7; .10, .00 | **-.051 (.040)** | **0 of 7**; .08, .00 |
| *the seer* | | 5 of 7; 0 to .75, .00 to .02 | | |

- **By the readings set beforehand the state is dead, and so is the design for one life.** Even fitted on other lives, one that knows pitch paid there says "return to running" at 50 to 100% of the looks before pitch paid. Without pitch in the fit the gain in rank is gone too: memory of pitch, no law of skills. Both as forecast.
- There is something, not enough: booked on own life the state ranks later gaps better than the present gap does, by 2.2 standard errors. By likeness, without the list, that is gone. I looked at 24 such comparisons.
- R3 holds in every fit (`q` below 0 at the end of v11_fine), and is worth nothing: `q` is below 0 nearly everywhere. **It lets go because it never holds on.**
- On its own Bellman error `q` diverged.
- *Limits.* `q` is linear in six numbers. The outcome is known at 13 to 49% of looks, those the chooser went on with. Running as it was credits a want with what running would have learned anyway. One skill, one body. The last form was chosen after three runs, though its readings weren't changed.

## Part C on one page: a memory of what I can do

**What goes in.** Per step: fixed features of the state against *my act less the act of the same policy with a blank memory*, a KDA write at decays from 100 steps doubling to 50k. Per stretch: a row (what I did, as that map's direction; pay less running's pay; movement; steps). Never reset at ends of episodes.
**What is read.** What I am doing now that isn't running; from rows alike to it, gap and movement, late less early, and `n`, how long I have done things like this; steps of life left.
**The policy.** TD7's actor with these reads as inputs. Since it reads its own recent deviation it can go on with it, and that is commitment (`forget`: no separate draw is needed). A drop is an act: with chance `h` per step the read of the deviation is blanked and refilled with a variation of one remembered.
**The values.** The fast critic is TD7's, on replay. The slow one is `q` above, on every stretch of life at every length.
**The loss of the drop:** `min_h E[-(1 - h) L q(x)] + alpha KL(h || 1 / (n + 1))`, `alpha` per step of life.

*Why it would keep on longer with variations of what just paid.* A variation is like what it varies, so by likeness it inherits `n`. The prior then holds it for about as long again: going on with chance `n / (n + 1)` is `wait_free`, and is the ladder with no scale, phase or list named. What is varied is drawn by `exp(L q / alpha)`, so mostly what paid. If `q` knows more, `L q` lengthens the hold.
*What in the loss does it.* **Before a first success at a length, nothing in the return does.** `q` there is what the fit extrapolates, and `no_trace` says that no data of the life can correct it. The first try at each new length comes from the prior on `h` alone. The loss can only confirm or cut short.
*What makes it let go.* The prior, half the time at each doubling; and `q` < 0 once the gap no longer closes, sooner as `L` shrinks.

**Against ordinary recurrent TD7** with memory kept over episodes and claims past their ends:
- Objective and best policy: the same. The vision *is* a recurrent critic over a whole life.
- What differs is not in the objective. (1) The prior on the drop: the usual noise is fresh at each step, so the usual arm hardly ever makes a long try. (2) The slow value is learned as a difference from running, on doublings, not as a level of 1e7 whose steps are tens. (3) The memory is written by a fixed rule.
- (2) and (3) should only help to learn. **The test says that what (2) should learn isn't in this state, from one life.** What is left that does something is (1): a hand-chosen law of commitment on top of recurrent TD7. It should be sold as that. The arm to beat is then recurrent TD7 with the same prior on `h` and no `q`.

## The smallest new recording

These lives can't settle the ladder: going on was the chooser's decision, a third or less of the outcomes is known in lives with take-off, and no life shows running without the practice.
One stacked run, 10 arms x 500k steps (21.7 min at the throughput measured for the stack):
- 9 arms hold a random deviation of the acts for a length drawn by `1 / length`, whatever comes of it, half of the draws being variations of an earlier one *picked at random and not by pay*. Row per stretch: the deviation, movement, pay, steps.
- 1 arm never practises: running without it.

Then "does going on from length tau to 2 tau pay" has no selection. With an equal share of practice per doubling (10 of them, half of life practised) each length gets about 225k steps over the 9 arms: 110 tries of 2k steps, 22 of 10k, 4 of 50k. So a chance of 8% can be told from 0 up to about 5k steps and not at the 11k to 51k that pitch needed. **One life of 1M steps has less than a quarter of that.** It can't check the last rungs of its own ladder; they can only be bet on.
