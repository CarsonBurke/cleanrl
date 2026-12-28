# How unsure should the belief be somewhere new, and can life teach it?

(Astra, with the lead's two-scale question; checked by hand, not yet refereed.) `KNOWN_OR_WORKED_OUT.md` needs a belief that is not too surprised in the first turns of a new way. Our body nets state one noise level learnt on the path. Here: what a belief that learns its own scale can and cannot do.

## One unknown scale

One body θ for the whole life, θ given S is N(m, S P), S inverse-gamma(ν₀/2, B₀/2). Each row reads b + Aθ exactly, b and A fixed by the past before the row is seen. Let e be the miss divided by its unit-scale width (directions already read are dropped). The exact update is the usual one for m and P, and

    ν ← ν + d,        B ← B + |e|²,        d the number of new directions in the row.

The next d new readings are Student and not Gaussian. If the truth has the same shape with a fixed scale s², then with b = B/s² and r = |e|²/s² the log surprise is exactly

    L(r) = log Γ(ν/2) − log Γ((ν+d)/2) + (d/2) log(b/2) − r/2 + ((ν+d)/2) log(1 + r/b).

It is largest at r = ν + d − b (or 0). **So its ceiling K is finite, however long life is and however the agent steers.** Rows need not be alike or exchangeable. What is needed: given the scale, each new direction is a fresh draw whatever the past was. Choosing a row by its answer breaks this.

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

Whether our body nets are in this case is being measured (Neon): is the exact last-layer doubt large where the misses are large?
