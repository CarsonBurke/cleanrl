# How far to depart from the habitual act

**By hand, small numeric checks, independently reviewed; the repairs are under Limits.** One turn, one act direction, and a frozen worth w of each unit of remaining slope variance. It is not an agent.

**This is a check, not a part to build.** Unusual acts should come out of the agent's one choice, least charge + E D(next belief), with a belief that remembers what was already done. Repeating an act leaves that belief almost as it was, so it buys nothing. An act unlike the remembered ones can change it, and is chosen when that is worth its charge. An agent should show the sizes below in this small case without containing them. The case is also only local: it treats small changes around one habit, and says nothing about wholly different behaviour over many turns or episodes, which the same choice must also produce.

## What a habitual life cannot see

Let the act be a fixed function of the place, a = pi(x), and write r = a - pi(x). Take a stationary radial belief with squared input distance |dx + H dr|_A^2 + |dr|_B^2. For affine pi this is every full length metric, by completing the square. Then

    f_a = H' d/dx [f(x, pi(x))] + eta,

with eta independent of every on-graph row. Its variance per direction is s = (prior slope variance per scaled unit) * B. H and B have the same likelihood on every tape that stays on the graph, even if the life picks where to go on it. So on-graph rows teach nothing about eta, and what they seem to teach through H is an assumption. A metric with one length per input picks H by having no cross terms, which such a tape can't check. If the graph's prior is right but the true transfer is H/2, the misses have the foretold size and the step in f_a shares exactly half of the foretold amount with the slope error (initial zero-mean state). The decomposition is Astra's.

## The departure

Let q be the variance of the belief's forecast of the habitual move, and h r^2/2 today's charge.

**Slope constant along r.** One row at r removes s * s r^2/(s r^2 + q) from the variance of eta. With u = s r^2, the least of worth and charge is at

    u = ( s sqrt(2 w q / h) - q )_+ .

**Matérn 3/2 along r** (Astra's correction; A its variance, k its inverse length, s = A k^2). The row removes s^2 r^2 exp(-2k|r|) / [q + 2A(1 - (1 + k|r|) exp(-k|r|))]. For small r and q/r^2 the variance left is q/r^2 + (4/3) s k |r|, so as q -> 0 the best departure is (3q/(2 s k))^(1/3) and its charge vanishes like q^(2/3).

In both cases one row is not worth any departure once q >= 2 w s^2 / h: while the agent can't foretell its own habitual move, it can't read what a departure did. When the habit is well known, a small and cheap departure teaches most of eta there. The size comes from the belief's own forecast error and the worth of knowing.

## Limits

- *Unknown slope along the habit.* The formulas need H = 0 or the on-graph slope known. Otherwise a departure also reads x + Hr, which adds about r^2 H' Var(F_x) H to the noise. That does not shrink relative to s r^2, so even a tiny departure then teaches only part of eta.
- *Scope of the decomposition.* It is exact for beliefs stationary in (x, r). For one stationary in (x, a) it needs affine pi. "Exactly half" holds on average for any fixed past.
- *Matérn denominator.* With only f(x, pi(x)) known it should be S^2 q + A(1 - S^2), S = (1 + k|r|) exp(-k|r|). The form above agrees for small r and is conservative further out; the cube-root limit stands. With several on-graph rows the threshold is shown only for small r.
- "On-graph rows teach eta nothing" holds only until the first departure. After Y = X + r eta, the graph error X and eta have covariance -q r s/(q + r^2 s), and an on-graph reading of X then teaches eta. The belief must keep that term, and must not reset it when the policy moves.
- Two departures that share one graph error can be worth taking where one is not, so the threshold is for a single row.
- At q = 0 the best departure may not exist: smaller is always better.
- w is frozen. It should count what one departure teaches at other places, which rests on H and B. That transfer is the open part.
- Six act directions with one row a turn, and slopes that change with place, are not treated.
