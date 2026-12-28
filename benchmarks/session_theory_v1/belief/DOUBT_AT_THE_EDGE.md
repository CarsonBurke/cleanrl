# How unsure should the belief be somewhere new, and can life teach it?

(Astra, with the lead's two-scale question; refereed: the formulas are right.) `KNOWN_OR_WORKED_OUT.md` needs a belief that is not too surprised in the first turns of a new way. Our body nets state one noise level learnt on the path. Here: what a belief that learns its own scale can and cannot do.

## One unknown scale

One body θ for the whole life, θ given S is N(m, S P), S inverse-gamma(ν₀/2, B₀/2). Each row reads b + Aθ exactly, b and A fixed by the past before the row is seen. Let e be the miss divided by its unit-scale width (directions already read are dropped). The exact update is the usual one for m and P, and

    ν ← ν + d,        B ← B + |e|²,        d the number of new directions in the row.

The next d new readings are Student and not Gaussian. If the truth is a law over bodies with the same centre m and shape P and a fixed scale s² (a real premise), then with b = B/s² and r = |e|²/s² the log surprise is exactly

    L(r) = log Γ(ν/2) − log Γ((ν+d)/2) + (d/2) log(b/2) − r/2 + ((ν+d)/2) log(1 + r/b).

It is largest at r = ν + d − b (or 0). **For a given past and d new directions its ceiling K is finite, however the agent steers.** It is small if the scale learnt so far is about right and large if not: with ν = 100, d = 18 it is .08 nats at B/s² = ν, 70 at a tenth of that and 20 at ten times. Rows need not be alike or exchangeable. What is needed: given the scale, each new direction is a fresh draw whatever the past was. Choosing a row by its answer breaks this.

If the belief's centre is wrong too, by a steady miss whose squares (in units of s) add up to at most D over those readings, add (ν + d) asinh(√D / (2√b)). For fixed ν and d that grows only with the logarithm of the miss, where a Gaussian's grows with its square. This compares two laws over bodies. For one exact body outside the belief there is no such ratio.

**But one scale learnt from many readings is a fixed scale.** With 90,000 new directions read and a squared miss of 920 variances in one more, the density has dropped by 458 nats from its peak, against 460 for a Gaussian. A single global scale never learns that an unfamiliar direction may have a size of its own.

## Two unknown scales

Row variance s² + τ² f'Pf, P the shape at birth: s² for what a row always misses, τ² for how far the shared weights are from their centre. Ordinary rows teach s², new directions teach τ². For fixed features X and N rows let H = τ²XX'(s² + τ²XX')⁻¹, L = tr H, Q = tr H². The number of rows' worth of knowledge about τ², s² being unknown too, is

    (NQ − L²) / (N − 2L + Q).

It is 0 if every row reads its own direction, all equally strongly: the two scales cannot then be told apart. With repeats the row noise shows by itself and the count rises to the number of directions (eight directions read once: 0; twice: 3.2; ten times: 6.6). N repeats of one feature teach at most one draw. (Summing over rows the squared share of doubt, the lead's first idea, is wrong: for N repeats that together carry as much signal as noise it gives about 1/(2N) where Q is 1/4. When the agent steers, the matrix must also carry how the mean moves with τ.)

**What it costs to have been more doubtful.** Had the belief held τ² c times larger, its score on the rows lived so far would be worse by at most

    ½ log det[ I + (c − 1) H ],

½ log(1 + (c − 1)h) nats for a direction with share h, up to 3.4 at c = 900. If the weights came out at the size expected, the evidence against being thirty times wider is about 2.9 nats a direction, 290 for a hundred. **Assuming one width for all directions makes the belief sharp at the edge too, if the directions read so far were small.**

## What no scale can mend

If the features are the same at two places, every scale and every update of the last layer foretells the same for both. If the truth there differs, no doubt about the last layer covers the difference: after one place is read exactly it is certain of the other. Rows from one of the two say nothing about the difference. Rows from both show it, but the last layer can only book it as noise. The least that is needed is some variance left, given everything lived, in the *difference* between the two places, in directions that matter for pay. It has to come from doubt about the features themselves, or from an extra unknown function beside them.

## Measured: doubt in the last layer does not help, doubt in all weights does

(Neon, job 49284, guesses written first.) v5's body net after 50,000 rows of a poor life, then frozen and fed the better gait's true places, one step at a time. Row noise and prior width were chosen by the score of the poor life's own next rows only. Honest doubt would give 1 for squared miss over stated variance.

| belief | v4 → TD7: miss over stated | order of doubt right (rank) | pay promised (true 10.0) | stuck twin → good twins: miss over stated | order | pay promised (true 5.8) |
|---|---|---|---|---|---|---|
| one noise level | 646 | | 3.7 | 333 | | 2.6 |
| exact doubt, last layer | 723 | .40 | 3.7 | 326 | .83 | 2.6 |
| same, raw inputs added | 398 | −.05 | 5.8 | 235 | .76 | 3.2 |
| all weights, exact, 3,500 rows | 12 | .63 | 3.7 | 12 | .58 | 2.6 |
| all weights, per-layer factors, 50,000 rows | 48 | .60 | 3.7 | 10 | .74 | 2.6 |
| straight line in raw inputs | 36 | −.02 | 9.5 | 20 | −.23 | 4.9 |

- **The last layer is the case above.** Off the path its features hardly change, so it sees nothing new.
- **Doubt carried by all weights is 14 to 50 times more honest**, still 3 to 7 times too narrow in width, and it ranks rows by their true miss fairly well. The exact version saw only 3,500 rows, which by itself makes it wider, and it is overconfident on own rows too (5.1 on v4).
- **It mends the doubt and not the promise.** The mean is still the net's, 55 to 63% too low.
- **A straight line promises the better gait's pay within 5% and 16%**, with half to three quarters of the net's error there. On own rows it is three times worse than the net, and its doubt says nothing about where it errs. Own rows, scored as a whole, prefer the net.
- Adding the raw inputs beside the net's features helps little: the net's part has already explained the speed on the path, and stays flat off it.

What this suggests, untested: a law that is a straight line plus an unknown function which fades to nothing away from what was lived, both learnt together, would promise like the line off the path and be as sharp as the net on it, with doubt that grows in between. Which of the two explains what is then decided by the evidence and not by us.

## Measured: it mends quickly once there, and own life never shows the leap

(Neon, job 49285, guesses written first.) The poor lives' beliefs at turn 90,000 go on learning along the better gait's saved rows from an episode's start, foretelling each row first.

| belief | pay foretold over the first episode against true: v4 → TD7 (9.71) | stuck → good twin (5.86) | miss over stated, rows 301–1,000 | excess score, first 1,000 rows, nats |
|---|---|---|---|---|
| net, 1 update a row | 9.42 | 5.79 | 13 and 8 | 211,000 and 106,000 |
| net, 8 updates a row | 9.62 | 5.82 | 10 and 7 | 149,000 and 95,000 |
| exact last layer, frozen features | 9.04 | 5.67 | 85 and 27 | 1,045,000 and 351,000 |
| same with raw inputs | 9.43 | 5.72 | 52 and 24 | 639,000 and 296,000 |

- **The mean mends within an episode.** The false low promise of pay is mostly gone in the first 1,000 rows, for one step at a time. This is the good side of the mending bound.
- **The certainty does not.** The surprise K of that first episode is 10⁵ nats and more, which makes the bound empty. The fault is the stated width, not the speed of learning. The lead's guess for the exact last layer (within 10 times after 100 rows) was far off.
- **Own past does not foretell this.** At v4's own edge (rows whose speed first passes its past 95%, from turns 20,000 and 50,000) the squared miss is .04 to 1.0 of the stated variance: no surprise at all. The lead's idea that a life learns how wrong it is somewhere new from its own steps there is refuted for this life. It went faster by small steps and each was foretold.
- The other side of that: **where the agent widens its life by small steps, its stated doubt is honest.** It fails on a leap. Shown for one life and for speed only.

*Limits.* Two pairs of tapes, one net shape, one learning run each. Halfcheetah's pay is nearly linear in speed, so a straight line is favoured here; that is a fact about this body and not a principle.

## Measured: a line plus an unknown function, all beliefs on the same rows

(Neon, job 49286, guesses written first.) Every belief learns from the same 8,192 rows of the poor life (the net from all 90,000) and foretells the better gait's true places one step at a time. The function has a Matérn kernel that dies off with distance; sizes and lengths are set by own rows only. z is how many of the belief's own standard deviations the true pay lies from its promise, summed over one episode (true 9.52 and 5.88 there; the promises in the table are over 20,000 rows). The last layer and all-weights beliefs use a net already trained on far more rows, which favours them.

| belief | v4 → TD7: own next rows, nats a turn (lower is better) | miss over stated | pay promised (true 10.0) | z | stuck → good twin: own next rows | miss over stated | pay promised (true 5.8) | z |
|---|---|---|---|---|---|---|---|---|
| net, one noise level | −28.0 | 923 | 4.3 | | −23.2 | 357 | 3.1 | |
| exact last layer | −28.4 | 443 | 4.3 | 111 | −22.6 | 181 | 3.0 | 51 |
| line | −7.8 | 12.8 | 9.6 | 13.9 | −7.2 | 14.2 | 5.0 | 18.9 |
| function | −30.4 | 5.6 | 6.1 | 6.5 | −29.3 | 4.5 | 1.9 | 8.0 |
| **line + function** | −30.6 | 4.8 | 8.9 | **3.5** | −29.6 | 4.9 | 3.6 | **6.1** |
| all weights of the net | **−36.6** | 19 | 5.5 | 14.8 | **−32.6** | 8.4 | 2.1 | 12.5 |

- **Line + function has the smallest z in both pairs,** 8 to 30 times smaller than the last layer's. The same order holds for the difference in pay between the better gait and the present one.
- **It is still not enough.** The price in `WHEN_A_TRY_PAYS.md` goes with 1/Φ̄(z): about 4,300 at 3.5 and 2 billion at 6.1. So the bound says nothing useful for either pair.
- **What the untested suggestion above got wrong:** the promise is not simply the line's. It fell from 9.6 to 8.9 and from 5.0 to 3.6. A likely reason, not tested, is that the function takes over part of what the line would explain.
- **Own next rows are not a safe guide to the honest belief.** They prefer all weights of the net, by 6.0 and 3.0 nats a turn, and that one is 4 and 2 times further out in z. They did give a hint: its miss over stated on own rows was 1.42 and 1.33, against .86 and 1.01 for line + function.
- All weights fitted around the net's own forecast did worse still, z = 20.9 and 17.9.
- **The mean is told quickly, the certainty is not.** After 100 rows of the better gait every belief has the episode's pay within 7%, except the last layer in the first pair (18%). But for line + function miss over stated is still 10.3 and 7.2 after 5,000 rows, and the surprise of the first 1,000 is 121,000 and 43,800 nats.

*Guesses for line + function.* The lead's: promise within 15% (−11% held, −38% failed), miss over stated below 5 (held, barely), z below 4 (held, then failed), own rows foretold worse than by the net (wrong twice), surprise 3,000 to 30,000 nats (wrong twice). Neon's file: promise 5–12% and 10–20% off (held, failed), miss over stated on pay below 5 (6.6 and 21.9, failed), surprise 5,000–25,000 and 2,000–12,000 (wrong twice).

*Limits.* Two pairs, one learning run each. Pay is read at the better gait's saved places, not at places the belief would have foretold for it. HalfCheetah's pay is nearly linear in speed, which favours a line. An exact kernel on 8,192 rows is a reference, not something to run every turn.

## Measured: hiding a region of own life can show what the next row does not, but not on speed

(Neon, job 49287, guesses written first.) For v4 and the four twins, the 30% of own rows highest in one coordinate are hidden, every belief learns on 8,192 of the rest, and then foretells the hidden ones. The rank column compares the order of seven beliefs with their order on the first pair's better gait (1 = same). Scores are nats a turn, lower is better, means over five lives.

| hidden | rank by own next rows | rank by hidden rows | line + function | function | all weights | last layer | lives where line + function beats all weights |
|---|---|---|---|---|---|---|---|
| high torso pitch | −.26 | **.90** | .4 | .8 | 313 | 1,542 | 5 of 5 |
| high front-thigh angle | −.19 | **.69** | −14.2 | −14.3 | −14.0 | 6.4 | 3 of 5 |
| high speed | .19 | .37 | −19.0 | −18.3 | −20.8 | −10.4 | 2 of 5 |

- **Own next rows pick one of the two all-weights beliefs in 15 cases of 15. Hidden rows pick the function or line + function in 11 of 15,** and put the last layer below line + function in all 15. Against the second pair's order the hidden rows score .95, .81 and .45.
- **Part of that is easy:** the net and its last layer are last nearly everywhere. Among the other five beliefs the order against the first pair goes from −.62 to .74 on pitch, −.60 to .36 on the thigh, and only −.55 to −.27 on speed. **On speed, the coordinate the better gait leaves by, hidden rows still rank the serious beliefs the wrong way round.** Best there on the mean is all weights fitted around the net's own forecast (−21.5). Neon's guess of 3 to 5 lives there failed.
- **Over all 15 cases line + function is best, narrowly:** on the mean (−10.9), the median (−11.5) and the mean rank (1.9). Without the pitch cut all weights has the better mean, −17.4 against −16.6.
- **For line + function they do not show how large the error will be.** For the difference in pay between hidden and other rows its mean |z| is .5 to 1.7; at the better gaits it was 3.5 and 6.1. A likely reason is that a life can only hide leaps as long as those it has made.
- The cuts are for measuring. An agent should not have them.

*Limits.* Five related lives, one body, two better gaits to compare with, and averages over lives are ruled by the worst ones.

## Measured: scored far ahead, own life prefers the more honest belief; scored on the next rows it need not

(Neon, job 49288, guesses written first.) No region is hidden here. Each belief is frozen at turn t of a life, having learnt from 8,192 rows before t, and foretells rows a while later at their true places, one step at a time. "Improving" is v4 and three twins, though one of those stops improving after turn 20,000; "stuck" is the twin that never got past 1.8 a turn.

| improving lives, frozen at | rows later | line + function beats all weights | score, nats a turn: last layer / all weights / line + function | mean size of z of an episode's pay: same three | miss over stated, line + function |
|---|---|---|---|---|---|
| 10,000 | 100 | 4 of 4 | −13.8 / −20.6 / **−22.8** | 6.5 / 1.4 / .5 | 1.00 |
| | 10,000 | 4 of 4 | 29.6 / −1.0 / **−13.4** | 42 / 5.8 / 1.4 | .99 |
| | 40,000 | 4 of 4 | 175 / 31.9 / **−6.9** | 81 / 11 / 2.3 | .99 |
| 20,000 | 100 | 2 of 4 | −20.2 / **−25.2** / −24.5 | 6.7 / 1.8 / .8 | 1.05 |
| | 10,000 | 3 of 4 | 15.8 / −12.0 / **−15.2** | 24 / 4.6 / 1.0 | .98 |
| | 40,000 | 4 of 4 | 108 / 11.4 / **−9.3** | 51 / 9.3 / 1.4 | .86 |
| 40,000 | 100 | 0 of 4 | −25.7 / **−31.2** / −25.5 | 2.5 / 1.3 / .9 | 1.03 |
| | 10,000 | 1 of 4 | −9.9 / **−22.4** / −19.7 | 12 / 2.4 / .7 | .96 |
| | 40,000 | 4 of 4 | 51.4 / −3.4 / **−10.3** | 36 / 5.5 / .9 | 1.02 |

- **Forty thousand turns ahead line + function wins in all 12 improving cases.** The function alone wins all 12 too, about 1 nat behind, so most of the gain is from a function that fades and not from the line.
- **It is nearly honest there from 40,000 on, and too sure before:** z has root mean square 2.5, 1.6 and .9 by freeze (1 is honest), and it promises too little in 10 cases of 12. The last layer is 36 to 81 off.
- **So a life does hold evidence for the more honest belief, if a belief is scored on what it said long before.** Frozen at 40,000, with the net the same throughout, line + function wins 0, 0, 1 and 4 of 4 as the distance grows from 100 to 40,000.
- z of the episode's pay, unlike the step score, puts line + function first at every freeze already 100 turns on.
- The stuck life prefers line + function when frozen at 10,000 and 20,000 and all weights at 40,000, at every distance. Distance never changes its order.
- From freeze 10,000 to 40,000 the near score of all weights improves by 10.6 nats and that of line + function by 2.7. An early net is poor and early leaps are large; this job cannot tell the two apart.

*Guesses.* The lead's: the order changes by 10,000 turns in improving lives (held at 10,000 and mostly at 20,000, failed at 40,000), not in the stuck one (its order never changed with distance, though line + function led in it twice), z of line + function 2 to 4 at 40,000 (lower but for the first freeze). Neon's: no change at short distances (failed at 10,000, in part at 20,000, held at 40,000), changes at long ones from 10,000 and 20,000 (held), few from 40,000 (held 10,000 turns on, failed 40,000 on), none in the stuck life (held at 40,000, failed at 20,000).

**It is a sign, not yet a bound** (Astra). Foretelling single steps at the true places is not the promise a fixed body makes about a whole walk. *Example:* two signs are shown, paid 1 if equal, against a safe .75. They are independent; the belief says they are the same. Frozen at the start and told only the place, it gives each sign its right chances. Its promise is 1 and the truth ½. (z of the pay would catch this, the step scores do not.) What bounds the loss is the score of each step given all answers so far, summed along *both* ways compared. A life has the rows of one of them.

*Limits.* Five related lives on one body, one learning run each, with overlapping freezes: the 12 cases are nearer to four. "100 turns on" is 200 rows starting there. Later rows come from the agent's own later gaits, not from an unrelated one: at a better gait from another life z was 3.5 and 6.1.

## Measured: does scoring far ahead make a belief honest by itself? In part.

(Neon, job 49289, guesses written first.) One belief now holds all three candidates, line, fading function and all weights of the net, and own rows set their shares. A sets them by the usual evidence. B sets them by what earlier versions of the belief, frozen at a fifth, two, three and four fifths of the past, said about 2,000 to 4,000 later rows spread evenly over that past. Nothing after the freeze is used.

| 12 improving cases, rows this much later | B beats A | miss over stated A / B | mean size of z of pay A / B |
|---|---|---|---|
| 100 | 1 | 1.27 / .99 | 1.1 / .8 |
| 10,000 | 6 | 1.63 / 1.31 | 2.6 / 1.7 |
| 40,000 | **11** | 2.17 / 1.68 | 4.4 / 2.9 |

| better gait, belief frozen at | pay promised A / B | z of the pay difference A / B |
|---|---|---|
| first pair (true 10.0), 20,000 | 6.1 / 8.9 | 12.3 / **3.3** |
| 40,000 | 7.8 / 9.1 | 8.3 / **4.2** |
| 90,000 | 8.5 / 9.5 | 5.4 / 4.7 |
| second pair (true 5.8), 20,000 | 3.9 / 3.9 | 10.9 / 8.5 |
| 40,000 | 3.4 / 3.7 | 10.4 / 10.4 |
| 90,000 | 3.6 / 3.6 | **8.1** / 9.8 |

- **On its own later life the far score helps, mostly early.** The gain at 40,000 rows is 3 to 19 nats a turn when frozen at 10,000, about 2 to 6 at 20,000 and −1.7 to 1.1 at 40,000. In the improving lives it takes nearly all weight off the net's part for pay, not always for landings.
- **At a gait from another life it helps only where the life had itself improved.** The second pair starts from the stuck life. Frozen at 20,000 B still helps there a little; at 40,000 it does nothing or harm, at 90,000 harm. On the first pair at 90,000 z and the promise are a little better and the step score a little worse (41.5 against 37.7). This is one pair of each kind.
- **It does not do the job alone.** Without the line B beats A in 5 cases of 12 and promises the better gaits' pay 16 to 74% too low. Even with it B is less honest far ahead than line + function without the net's part (miss over stated 1.68 against about 1, mean size of z 2.9 against 1.5, from job 49288 on the same freezes and distance; in score they are close, −8.0 and −8.8).
- So a far score is better than a near one, and the form still matters. What a life has not met, no score of that life can teach.

*Guesses.* The lead's: B wins at least 9 of 12 far ahead (held, 11); z at better gaits about halved (held in two of six, failed over all); without the line B still beats A (failed, 5 of 12) and promises too little (held). Neon's: the usual evidence gives most weight to the net (failed: 72 to 90% went to the line for landings), 9 to 12 of 12 (held), z at least halved and misses cut threefold for the first pair at 90,000 (both failed), little gain for the second (held), without the line at least 8 of 12 (failed).
