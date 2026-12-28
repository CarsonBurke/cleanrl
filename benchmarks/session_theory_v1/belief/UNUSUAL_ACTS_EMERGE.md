# When unusual acts emerge from return alone

**Astra's result, by hand. Checked against a brute-force solution that does not use the formula (60 priors, up to 8 places: act sizes agree to the grid, values to 1e-9; `bamdp/depart_check.py`). The recursion, its growth with the life left, strict departure under uncertainty and the limit are proved in Lean (`bamdp/BamdpAstraTie.lean`), given the belief's moments before and after a reveal. That this body yields those moments is by hand. Independently reviewed.**

In short: on a body where a departure shows its effect sharply, every unsure agent departs. On a smooth body it takes a strong enough tie or a long enough life. Small steps then usually pay as soon as any do, with exceptions given below.

The question is the user's: does an agent that remembers what it did, and wants only a high return, come to do quite different things by itself?

## The body

One fixed, noise-free body and a row of T places. At each place a cue X (+1 or -1) is seen, and an act a in [-1,1] is chosen; a = 0 is the habit. The landing is G + aY, and pay is twice the landing minus a^2.

- G, uniform on [-1,1], is what the habit gives there. It is not known beforehand, so a landing alone does not say what the act did.
- Y is a fair sign, tied to the cue by one hidden number shared by all places: E[XY | rho] = rho.

Given rho the products XY are independent over places, G is independent of everything else, and the cues say nothing about rho. That one number is shared by all places is given to the agent in its prior.

A departure of size r = |a| reveals XY with chance r, and otherwise says nothing about rho. The habit never says anything about it.

## The optimal agent

Let m = E rho, and r_h the size of the best departure with h places left, under the belief held then. For **every** prior over rho:

    r_1 = |m|,      r_{h+1} = r_h + ( E[ r_h(next belief)^2 ] - r_h^2 ) / 2,      V_h - V_{h-1} = r_h^2,

the next belief being the one after XY is revealed. The act goes the way the cue and m point, either way if m = 0. From this:

- **Any honest uncertainty makes it depart more than greed would**, whenever a place is left after this one. With two places left the excess is Var(rho)^2 / (2(1 - m^2)).
- **At a given belief it departs more the more places are left**, rising towards sqrt(E rho^2). A greedy agent uses |E rho|, however well it remembers. The two squares differ by exactly Var(rho). So it takes memory *and* caring about later places.
- **It settles by itself** in a long life, if the prior covers the truth. As rho becomes known the two sizes meet, and what remains is the act of an agent told rho.
- **While places are left after this one, only a belief sure that rho = 0 stays home.** A belief sure of a wrong nonzero rho departs, but never corrects it.

For rho = +1 or -1, equally likely, a greedy agent never moves: E rho = 0. The optimal one uses .5, .875, .992 of the full act with 2, 3, 4 places left. Over any length of life it loses less than 2 in total, averaged over the two signs, to an agent told rho at birth.

There is one objective, the return. No bonus, noise, schedule or trial rule appears anywhere.

## With an approximate memory

*(Astra, by hand; checked by brute force in `bamdp/forget_check.py`; review pending.)*

**What an error costs, exactly.** Let b be what a perfect memory would believe on the life actually led, p = r_h(b) and m its mean of rho. For any memory and any actor whatever, the loss beyond the best agent is

    E sum [ (q - p)^2 + 4 q |m| (1 if the act goes against m, else 0) ],

q being the size of the departure taken. Trying a bit too much or too little costs little; going the wrong way costs in proportion.

**Two numbers are nearly enough.** Let the memory keep any code of the past, and act by the code's own honest E rho and E rho^2: go the way the mean points, with size sqrt(E rho^2). That is the best act's limit for a long life. Its loss against being told rho is at most

    2 (loss of the best agent)  +  2 E sum [ (m - m')^2 + (sqrt(E rho^2) - sqrt(E' rho^2))^2 ],

primes for the code's values. With nothing forgotten it is within a factor 2 for every prior and every length of life. In 60 random cases the worst factor was 1.61. A memory with **three states** (leaning one way, the other, or neither) had a median of 1.31 and a worst of 1.61.

**A memory may be honest and still never try.** Give the agent two places and a memory that can't hold what the first shows. The best agent *for that memory* never departs, since it could not use the answer. Its belief is then never wrong along its life, and for rho = +1 or -1 it loses 1/4 to the best agent with a memory. If acting and remembering are both learnt from return, "don't try" and "don't store" are a resting point: changing either one alone gains nothing, though changing both does. Training the memory to forecast what it saw does not remove this, because links that are invisible under the acts taken change no forecast. It goes away here if the write is defined for every *possible* observation, as Bayes' rule is.

**Forgetting makes it try again.** If the memory survives each turn with chance z, and a loss of it is noticed, then

    r_1 = |m|,     r_{h+1} = (1-z)|m| + z [ r_h + ( E[r_h(next)^2] - r_h^2 )/2 ].

After a wipe an unsure agent departs again. This is the best that memory can do, and it costs in proportion to the length of life; keeping the answer doesn't.

## On a smooth body the first step may not pay

*(Astra, `proofs/AstraSmoothTie.md`; thresholds confirmed by brute force in `bamdp/smooth_check.py`; reviewed.)*

In the body above a departure is either revealed sharply or not at all, so tiny ones already teach something in proportion to their size. A smooth body is less generous.

**An exact threshold.** Keep the body, but let the habit's landing G have a smooth density with location information J (1/sigma^2 for a Gaussian), and let rho be +delta or -delta. Let C_1 = 0 and C_h = (C_{h-1} + sqrt(C_{h-1}^2 + 4))/2. With h places the habit is the unique best way to live exactly when

    delta^4 J C_h^2 <= 1.

C_h grows like sqrt(2h), so a tie of any strength pays once the life is long enough. For sigma = 1/2 the brute-force agent stays home at .98 of the threshold delta and departs at 1.02 of it, for 2, 3, 5 and 8 places.

**Here small steps are enough.** Whenever any way of departing pays in this body, arbitrarily small departures already do. Below the threshold the habit is best outright. Just above it the value of a first step u starts upward at order u^2, and once the later places alone would pay, at order |u|.

**Two ways the habit can still be a trap**, a strict local best while a larger act is much better:

1. *The unknown shows only at second order in the act.* The first act s costs s^2 and lands at z, uniform but tilted by gamma S s^2 for a hidden fair sign S. A second act v, chosen once and for all, then pays 2Sv - v^2 for W turns. The value of s over the habit is exactly -s^2 + W gamma^2 s^4 / 3. Small steps lose and the full step wins once W gamma^2 > 3. The trap shrinks with life: the smallest paying step is sqrt(3/W)/gamma, which is .017 for W = 10,000 and gamma = 1. An unknown *slope* in the act shows at first order and gives no such trap.
2. *The tie is rare but strong.* Let rho be 0 except with chance w, when it is +1 or -1, and let G have standard deviation 1. Small steps pay only from about 1/(2 w^2) places. One plain full-size trial pays much sooner: for w = .01, from 4,454 places at the latest against 5,004; for w = .001, from 59,234 against 500,003 (`bamdp/rare_check.py`).

**In many directions** (leading order, by hand, not checked numerically) one direction that pays is enough to leave the habit, so more directions do not make traps by themselves. Spreading the same uncertainty over d independent directions multiplies the life needed by about d^2, 36 for six acts. Ties that correlate only at r between places multiply it by about 1/r^2.

**What this asks of an actor.** The slopes above are of the value *with the best life to follow*. The value of the habit itself is another thing: if later acts don't yet use what is learnt, a small departure is worth just -u^2, for any body and any length of life. "Don't try" and "don't use" then hold each other in place, as "don't try" and "don't store" do. That is the more general obstacle for an actor learning from its own present behaviour. Acts and their later use have to change together. An actor that compares far acts is needed only in the two cases above.

## Which departures: ties that vary, and falls

*(Astra, `proofs/AstraTiesInPlace.md`, whose author reports an independent review. I checked the fall formulas by brute force and the three-place example by hand, not the general theorem.)* Uniform body, places visited in a known order.

**Ties that vary with the place.** Let rho(x) be any fixed hidden field, and W the average gain in later pay from seeing today's XY before living on. The best departure has size min(1, |m| + W/2). W is zero exactly when one way of living on is best whatever today shows. So the agent departs beyond greed only where the answer would change something it does later.

- "Uncertain here, and to be met again" is not the right measure. A tie can be met 32,768 more times and still deserve no departure, because the next act will reveal it fully anyway.
- Two places can look unrelated in every mean and pair, and learning one still pay: it can say how to read a third.

**Falls.** Let a departure of size r end the good part of life with chance p(r). Let B be the later pay lost by a fall, for an agent that has learnt nothing today, and d = |m| + W/2 with later risks counted in W. Then the best size is

    min(1, 2d / (A + sqrt(A^2 + 6 lam W d))),  A = 1 + lam B,       if p = lam r^2,
    clip( (2d - lam B) / (2 + 2 lam W), 0, 1 ),                     if p = lam r.

In the second case it stays home when lam B >= 2d. Caution comes out of the return itself: the only cost of a fall is the later pay it loses.

## How a learner can get there

*(Astra, by hand; formulas and thresholds confirmed by brute force in `bamdp/improve_check.py`; review pending.)*

Start from the simplest agent that reads its belief: greedy, u = E rho. It uses whatever it has learnt but never tries anything for the sake of learning. Now improve it once against *its own* value, taken at every belief.

- **Sharp body.** One improvement departs more than greed under every unsure prior with a place left, also at E rho = 0 where greed never moves. The size is min(1, |m| + W/2), W >= 0 being what a reveal adds to the greedy agent's later pay. It can be far too bold. Repeating the improvement reaches the optimum after at most h - 1 rounds with h places left.
- **Smooth body**, rho = +delta or -delta, k = delta^4 J. From E rho = 0, one improvement departs exactly when

      (1 + k)^(h-1) > 2,        against        k C_h^2 > 1   for the optimum.

  For a long life the two ask for k > log(2)/h and k > 1/(2h). So one improvement needs a tie only 1.39 times as strong in k, or a life 1.39 times as long. In between, it stays home while the best agent leaves.
- **How much later acts use what is learnt sets the threshold.** If they follow u = lambda m, the worth of a small first step is u^2 times -1 + (2 lambda - lambda^2) k sum_{j<=h-2} (1 + k lambda^2)^j. At lambda = 0 it is -1 whatever the life: the habit that ignores its belief.
- **At exactly zero the slope is zero by symmetry**; the worth curves upward instead. A step either way pays, but a pure slope step from exactly zero stays.

**What this leaves open.** The improvement uses the value at beliefs the greedy life never reaches: there E rho stays 0. Two critics, or two actors, that agree along that life and differ elsewhere can't be told apart by it, neither by return nor by forecasting. Something must carry the value of knowing to a belief not yet held. The next section shows one way.

## Carrying the worth of knowing from one tie to another

*(Astra, by hand; the example and the Gaussian identity checked in `bamdp/transfer_check.py`; review pending.)*

**It can work exactly.** Let the ties be independent with one known law, each met at known times, each read only by its own departures, pay adding up over them, and the actor greedy on each. Then the value is a sum of one shared function of a tie's belief and its visits left, and what is lived on one tie is evidence about all.

Example: rho = +delta or -delta, + with chance (1 + delta)/2, L visits each. A greedy agent whose first reveal is negative is left at E rho = 0 and never tries that tie again. But other ties, still unrevealed after two visits, live on from exactly the belief that one more departure would give, or its mirror image. Their later pay averages to the worth of knowing at the stranded tie: 1.135 +- .002 lived against 1.138 needed (delta = .7, L = 6). One improvement then departs there, with no noise and no bonus.

**When it fails.** If every tie starts at E rho = 0, none is ever tried and there is nothing to carry over. With ties that depend on each other the sum breaks at two places. In general the lived beliefs must cover those a departure could lead to. A critic linear in fixed features needs only their *mean* covered in feature space. Sharing weights alone guarantees none of this.

**What a critic must get right for a Gaussian tie.** Let the belief be a mean m and variance P. A departure moves d of the variance into the mean, and for any smooth value U

    worth of the reading = integral over s from 0 to d of E[ U_mm / 2 - U_P ] at mean m + sqrt(s) Z, variance P - s.

So the critic must read the variance as well as the mean: the bend in m alone is not enough. U = m^2 + P and U = m^2 bend alike, yet the reading is worth 0 under the first and d under the second. Nor is the greedy agent's value quadratic in m, already with two visits left: U_2 = 2m^2 + P^2 m^2/(v + P m^2), v being the variance of the habit's own landing.

## What it doesn't show

- Places come in a known order and an act moves only its own landing. In a real body the act also chooses where one goes next.
- The approximate memories above hold honest averages of what they stand for. A learnt memory need not.
- The agent must hold the tie as uncertain. Section "One body can teach the link" of `WHAT_A_PRIOR_MUST_SHARE.md` says what that means; none of our HalfCheetah beliefs does it yet.
- Which case HalfCheetah is in.

## A flaw every small act hides, in a body with nothing random (Astra)

theta = +-1 is fair and U uniform on [-1, 1], both fixed at birth. An act a in [-1, 1] shows and pays

    x' = theta a^5 + e U a^3,        pay = x' - c a^2,        e = c = 1/4.

No noise, no fresh ground, one smooth law. Resting at a = 0 is a strict local best in **every** body the belief allows, and the best act of all on average. Told theta, the best act is a = theta at every turn, paying at least 1/2 in the worst body.

**The best agent that reads its belief takes |a| = 1/2 first and a = theta ever after, for any life of two turns or more.** It loses 13/16 once against the told agent, however long the life. An agent acting on the mean loses about 3/4 a turn for ever.

*Why 1/2.* What an act shows is y = e U + theta a^2, an interval of width 2e about either +a^2 or -a^2. With s = a^2/e <= 1 it tells theta with chance s. If it doesn't, the sign stays fair, |y| <= e, and the best next pay is 0. So the first two turns pay at most -c e s + s(1 - c + e(1 - s)), which rises up to s = 1. Beyond it the first turn only costs more. At s = 1 every bound is met. With theta a^7 in place of theta a^5 the same proof gives |a| = e^(1/4).

The size 1/2 isn't in the body's description and nobody set it: it is the smallest act that is sure to show the sign. All smaller steps look bad in every body, so no slope at the habit points that way. Checked on grids for 1 to 1,000 turns (`bamdp/hidden_flaw_check.py`).

*Limits.* One act dimension, two hidden numbers in a known law, and the exact belief. In particular the value at an act never tried comes from the known form of the law.

*Almost no prior is needed.* With only a fair sign for theta, and U symmetric with |U| <= 1/4, a full first stroke |a| = 1 always shows the sign and the total loss is exactly 1 for any life. The exact prior improves that only to 13/16. The bounded loss comes from exact reading and two numbers shared by all acts, not from fine planning. Proof: `proofs/AstraFixedStroke.md`.

## How long the best agent rests when an act has many dimensions (Astra, refereed)

A smooth law pays only inside a narrow cone of act directions, and nothing shows outside it. Let p be the chance that one full stroke, drawn blind, falls in the cone. The Bayes agent keeps resting unless the life is about as long as 1/p, and 1/p grows exponentially with the number of act dimensions, with the law's slopes, pay gap and prior held fixed. For a cone of half-angle 60 degrees:

| act dimensions | rests for lives up to | surely moves for lives beyond |
|---|---|---|
| 6 | 6.9 turns | 18.9 |
| 10 | 16 | 36 |
| 20 | 94 | 134 |
| 30 | 477 | 537 |
| 60 | 49,010 | 49,130 |

The theorem needs 7 dimensions or more; the row for 6 was computed directly. So for one act of six motors this is mild. It bites for a narrower cone (1/p = 348 at six dimensions when the cosine must pass .9), or when what must be found is a stroke over many turns: ten turns of six motors have 60 dimensions.

If the law also shows a small smooth signal of where the cone is, about as many acts as dimensions suffice. That is a statement about exact reading: the signal in the proof is at most 2e-8 of the pay, below single precision. With reading noise sigma and signal size S, a scaling estimate (not a proof) is d^2 (sigma/S)^2 rows, which helps only when well below 1/p. **So what makes long unusual strokes affordable is what the law shares between acts, and how clearly the rows show it.** How narrow the cone is on HalfCheetah isn't known; its rows also show the landing's 17 numbers, not just pay. Proof: `proofs/AstraSmoothActLower.md`; numbers: `bamdp/links_check.py`.

## No fixed list of moments is enough for every body (Astra, refereed)

Two bodies can agree in the forecast of every single act, in all covariances between acts and in all third moments, and still have opposite best first acts (-.90 and +.90) with two turns left. For every fixed list of moments there is a body that defeats it. The body is chosen after the list; no one body defeats all lists. In the example the harm is small: missing the difference costs about .1% of the value. It refutes a general claim and doesn't show that such links matter in practice. Proof: `proofs/AstraActLinks.md`.

## How clearly must ordinary rows show where the good stroke is? (Astra, refereed)

Now let every row also give m readings of the hidden direction (d numbers), each at most S strong against fresh Gaussian noise sigma. A stroke pays only inside a cone that a blind try hits with chance p, and shows nothing outside. Put B = m S^2/sigma^2, the information in a row. Whatever the agent chooses to read, the time to its first hit is at least of order

    max{ 1, d/m, (d/B) log(1 + B/(dp)) },

and it can be reached if the rows can cover all directions evenly. In a 60-degree cone the change is sharp for large d: no way of choosing or using the rows hits reliably before they have recovered a quarter of the direction's squared length. In small d it is wide: at 42 numbers and that point, half the tries hit. How evenly the rows cover the directions counts for more than how many numbers each holds. Placing every row along the present best guess was far worse than spreading them (.008 against .167 recovered).

**It doesn't explain why our HalfCheetah agents stay at the habit.** It would need one hidden direction, a cliff around the good stroke, that same direction showing in ordinary landings, and noise that is fresh each time. The simulator has no noise. What we call noise there is the part of a fixed law our forecast can't express, and it comes back the same at the same place and act. Proof: `proofs/AstraReadStrength.md`; checks: `bamdp/read_strength_check.py`.

## Where local slopes and draws from memory fall short

(Astra's proofs, independently refereed, repairs included: `proofs/AstraChangedRule.md`, with `AstraStrokeSum.md`, `AstraStrokeRay.md`, `AstraStrokePrecision.md`. The bodies are built for the purpose. They show what can happen, not what is usual.)

**A better rule that no local slope shows.** There is a body whose acts only pay through the product of k acts in a row. In a life of k+1 to 2k−1 turns, the agent's exact objective, future learning included, gains nothing from any small change of a resting rule: every derivative of the gain is zero. One larger change still gains. In longer lives with exact readings a tiny change is enough, so what lasts in general is a barrier set by the precision of the readings. Scoring one given change is cheap. Nothing here says which change to score.

**Draws from memory with many unknowns.** Let d unknown signs be seen only through one summed return, each hidden by a fixed quantity that responds to the same act. An agent that acts on full-size draws loses of order d·min(N, d) over N tries; the best agent loses at most of order d. The best agent uses two sizes of act, and the fixed quantity cancels between them. At one size it can't be separated from the sign. A smaller fixed size doesn't help. Draws centred on the memory's mean and scaled down change size as the memory learns, and are not covered.

This doesn't conflict with `HOW_MUCH_TO_VARY.md`, where the noise is fresh each turn and one size is enough.

## Can an agent learn the worth of a lesson from its own past lessons? (Astra, refereed)

The agent's memory is changed by known code. So one backward pass over the lived rows gives the slope of all later pay in each past act, including the part that came through what the act taught. The slopes of the body are estimated with today's evidence, while the learner's own code, weights and forecasts are kept as they were then. Proof, conditions and the traps: `proofs/AstraWriteWorth.md`.

**The label comes too late.** It can only see the part of the ignorance that has gone since. In a Gaussian memory with precision P_j and variance V_j at a later use j, read again at turn n, the readable lesson of an act a with reading noise s is a(V_j − V_n)/(s²P_j) on average. The true one is a V_j/(s²P_j). What is left to learn, V_n, is what a new act could use, and the label leaves out just that part.

**What it is worth on one body met once.** The act is the memory's mean plus or minus a departure. Pay is theta·u − u²/2 and the life is 4,000 turns. The departure starts at .3 and is rewritten every 100 turns at a gain of .1. The entries are the total loss.

| reading noise | what is unknown | slope of pay now only | with the past lessons | priced when acting |
|---|---|---|---|---|
| 1 | one number for life | 37 | 44 | 41 |
| 1 | a new number every 100 turns | 933 | 606 | 294 |
| 5 | one number for life | 294 | 776 | 228 |
| 5 | a new number every 100 turns | 1905 | 1880 | 1293 |
| 20 | one number for life | 1402 | 1776 | 882 |
| 20 | a new number every 100 turns | 1990 | 1990 | 2011 |

Never departing costs about 1,800 to 2,000. Past lessons helped clearly in one case of the six, and there a departure held at .3 did better still (448). At a gain of 1 they helped in none. With one unknown for life they can't be read well: every row shares the same unknown, so more rows don't average the error out.

**Priced when acting** needs no past lesson. With m turns left, bend K and precision P on the slope of pay, a departure of squared size e costs Ke/2 now and lowers the later loss from m/(2KP) to m/(2K(P + e/s²)). The least total is at

    e = max(0, s√m/K − s²P).

The departure is large at first, stops by itself once P reaches √m/(Ks), and is smaller the more clearly the rows read. Nothing in it is chosen by hand. It does take from outside a right memory, the noise s, the bend, the turns left, and that this is the last departure. The table uses K = 1.

**What follows for the build.** The backward pass isn't used to make the agent explore. It stays a way to look at old rows. The worth of a row should come from the memory's own spread at the time of acting. Two things are open: the same formula for a learnt curve with many shared weights, and what s means in a simulator without noise, where the leftover error of a fit comes back the same at the same place and act. One number and one act dimension don't settle either.
