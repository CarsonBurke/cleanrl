# Unusual acts emerge from remembering, with nothing added

**Astra's result, by hand. Checked against a brute-force solution that does not use the formula (60 priors, up to 8 places: act sizes agree to the grid, values to 1e-9; `bamdp/depart_check.py`). The recursion, its growth with the life left, strict departure under uncertainty and the limit are proved in Lean (`bamdp/BamdpAstraTie.lean`), given the belief's moments before and after a reveal. That this body yields those moments is by hand. Independent review pending.**

The question is the user's: does an agent that remembers what it did, and wants only a high return, come to do quite different things by itself?

## The body

One fixed, noise-free body and a row of T places. At each place a cue X (+1 or -1) is seen, and an act a in [-1,1] is chosen; a = 0 is the habit. The landing is G + aY, and pay is twice the landing minus a^2.

- G, uniform on [-1,1], is what the habit gives there. It is not known beforehand, so a landing alone does not say what the act did.
- Y is a fair sign, tied to the cue by one hidden number shared by all places: E[XY | rho] = rho.

A departure of size r = |a| reveals XY with chance r, and otherwise says nothing about rho. The habit never says anything about it.

## The optimal agent

Let m = E rho, and r_h the size of the best departure with h places left, under the belief held then. For **every** prior over rho:

    r_1 = |m|,      r_{h+1} = r_h + ( E[ r_h(next belief)^2 ] - r_h^2 ) / 2,      V_h - V_{h-1} = r_h^2,

the next belief being the one after XY is revealed. The act goes the way the cue and m point, either way if m = 0. From this:

- **Any honest uncertainty makes it depart more than greed would**, whenever a place is left after this one. With two places left the excess is Var(rho)^2 / (2(1 - m^2)).
- **It departs more the longer the life**, rising towards sqrt(E rho^2). A greedy agent uses |E rho|. The gap between the two is the uncertainty itself.
- **It settles by itself.** As rho becomes known the two sizes meet, and what remains is the act that is best for the body.
- **Only a belief sure that rho = 0 never departs.** A belief sure of a wrong nonzero rho departs, but never corrects it.

For rho = +1 or -1, equally likely, a greedy agent never moves: E rho = 0. The optimal one uses .5, .875, .992 of the full act with 2, 3, 4 places left. Over any length of life it loses less than 2 in total to an agent told rho at birth.

There is one objective, the return. No bonus, noise, schedule or trial rule appears anywhere.

## With an approximate memory

*(Astra, by hand; checked by brute force in `bamdp/forget_check.py`; review pending.)*

**What an error costs, exactly.** Let b be what a perfect memory would believe on the life actually led, p = r_h(b) and m its mean of rho. For any memory and any actor whatever, the loss beyond the best agent is

    E sum [ (q - p)^2 + 4 q |m| (1 if the act goes against m, else 0) ],

q being the size of the departure taken. Trying a bit too much or too little costs little; going the wrong way costs in proportion.

**Two numbers are nearly enough.** Let the memory keep any code of the past, and act by the code's own honest E rho and E rho^2: go the way the mean points, with size sqrt(E rho^2). That is the best act's limit for a long life. Its loss against being told rho is at most

    2 (loss of the best agent)  +  2 E sum [ (m - m')^2 + (sqrt(E rho^2) - sqrt(E' rho^2))^2 ],

primes for the code's values. With nothing forgotten it is within a factor 2 for every prior and every length of life. In 60 random cases the worst factor was 1.61. A memory with **three states** (leaning one way, the other, or neither) had a median of 1.31 and a worst of 1.61.

**A memory may be honest and still never try.** Give the agent two places and a memory that can't hold what the first shows. The best agent *for that memory* never departs, since it could not use the answer. Its belief is then never wrong along its life, and it loses 1/4. So if acting and remembering are both learnt from return, "don't try" and "don't store" hold each other in place. What was seen has to be written because it is evidence, before any use for it shows up in return.

**Forgetting makes it try again.** If the memory survives each turn with chance z, and a loss of it is noticed, then

    r_1 = |m|,     r_{h+1} = (1-z)|m| + z [ r_h + ( E[r_h(next)^2] - r_h^2 )/2 ].

After a wipe an unsure agent departs again. This is the best that memory can do, and it costs in proportion to the length of life; keeping the answer doesn't.

## What it doesn't show

- The tie is one number, the same at every place. If it varies with the place, one departure teaches less.
- A departure costs a^2 and nothing afterwards. A body that can fall adds a cost this body lacks.
- The approximate memories above hold honest averages of what they stand for. A learnt memory need not.
- The agent must hold the tie as uncertain. Section "One body can teach the link" of `WHAT_A_PRIOR_MUST_SHARE.md` says what that means; none of our HalfCheetah beliefs does it yet.
