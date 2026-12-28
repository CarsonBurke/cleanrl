# How unsure should the belief be somewhere new, and can life teach it?

(Astra, with the lead's two-scale question; checked by hand, not yet refereed.) `KNOWN_OR_WORKED_OUT.md` needs a belief that is not too surprised in the first turns of a new way. Our body nets state one noise level learnt on the path. Here: what a belief that learns its own scale can and cannot do.

## One unknown scale

One body θ for the whole life, θ given S is N(m, S P), S inverse-gamma(ν₀/2, B₀/2). Each row reads b + Aθ exactly, b and A fixed by the past before the row is seen. Let e be the miss divided by its unit-scale width (directions already read are dropped). The exact update is the usual one for m and P, and

    ν ← ν + d,        B ← B + |e|²,        d the number of new directions in the row.

The next d new readings are Student and not Gaussian. If the truth has the same shape with a fixed scale s², then with b = B/s² and r = |e|²/s² the log surprise is exactly

    L(r) = log Γ(ν/2) − log Γ((ν+d)/2) + (d/2) log(b/2) − r/2 + ((ν+d)/2) log(1 + r/b).

It is largest at r = ν + d − b (or 0). **So its ceiling K is finite, however long life is and however the agent steers.** Rows need not be alike or exchangeable. What is needed: given the scale, each new direction is a fresh draw whatever the past was. Choosing a row by its answer breaks this.

If the belief's centre is wrong too, by a steady miss whose squares (in units of s) add up to at most D over those readings, add (ν + d) asinh(√D / (2√b)). For fixed ν and d that grows only with the logarithm of the miss, where a Gaussian's grows with its square. This compares two laws over bodies. For one exact body outside the belief there is no such ratio.

**But one scale learnt from many rows is a fixed scale.** With ν = 90,000 and a squared miss of 920 widths the density has dropped by 458 nats, against 460 for a Gaussian. A single global scale never learns that an unfamiliar direction may have a size of its own.

## Two unknown scales

Row variance s² + τ² f'Pf: s² for what a row always misses, τ² for how far the shared weights are from their centre. Ordinary rows teach s², new directions teach τ². For fixed features X and N rows let H = τ²XX'(s² + τ²XX')⁻¹, L = tr H, Q = tr H². The number of rows' worth of knowledge about τ², s² being unknown too, is

    (NQ − L²) / (N − 2L + Q).

It is 0 if all directions have been read equally well: the two scales cannot then be told apart. N repeats of one feature teach at most one draw. (Summing over rows the squared share of doubt, the lead's first idea, is wrong: it gives about 1/(2N) where the truth is 1/4. When the agent steers, the matrix must also carry how the mean moves with τ.)

**What it costs to have been more doubtful.** Had the belief held τ² c times larger, its score on the rows lived so far would be worse by at most

    ½ log det[ I + (c − 1) H ],

about ½ log c nats for every direction read well. With c = 900 that is 3.4 nats a direction. So a life that has read a hundred directions well has strong evidence against being thirty times wider everywhere. **Learning one width for all directions makes the belief sharp at the edge too.**

## What no scale can mend

If the features are the same at two places, every scale and every update of the last layer foretells the same for both. If the truth there differs, no doubt about the last layer covers it, and no rows from places the features treat alike can say how large the difference is. The least that is needed is some variance left, given everything lived, in the *difference* between the two places, in directions that matter for pay. It has to come from doubt about the features themselves, or from an extra unknown function beside them.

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

*Limits.* Two pairs of tapes, one net shape, one learning run each. Halfcheetah's pay is nearly linear in speed, so a straight line is favoured here; that is a fact about this body and not a principle.
