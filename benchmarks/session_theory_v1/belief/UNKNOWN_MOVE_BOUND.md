# A body that doesn't know which way it moves: one value, within 6.36 of Bayes-optimal

Astra's argument, checked line by line by hand; not in Lean.

## Setting
x+ = x + theta a + sqrt(v) Z in d dimensions, theta = +-1 evenly likely at first, Z standard normal, v > 0, a any vector. Pay -|x+|^2, a known function of where one lands. An agent told theta plays a = -theta x and
still pays d v a turn. Count the excess, E sum |x + theta a|^2. m = E theta, H = sqrt(1 - m^2), q = |x|^2 / v, u = |a|^2 / v. A landing adds 2 a . (x+ - x) / v to the log odds.

**The rule.** With k = 2^(-d/2), D = 2 d / (1 - k), take the act that minimises known cost plus, AFTER the write, the one value of what is left
    U(x, m) = v H [2 q + 4 + D exp(-q / 2)]   (nought at the end of life).

**Claim.** Excess <= 6.36 times the least any agent can have, for every length of life, noise v > 0, start x and dimension d.

## Proof
1. The geometric mean of the two landing laws is exp(-u/2) times the normal at x, so for any g:  E[H+ g(x+)] = H exp(-u/2) E g(x + sqrt(v) Z).
2. So E U(after) = v H exp(-u/2) [2 q + 2 d + 4 + D k exp(-q/4)].
3. Take a = -sign(m) x. The excess now is 2 (1 - |m|) q v <= 2 H q v. What follows is at most v H exp(-q/2) (2 q + 4 + D), as 2 d + D k = D, and that is <= v H (4 + D exp(-q/2)). The sum is <= U.
   So U bounds from above whatever the greedy rule still pays, for any length of life.
4. First turn, m = 0, B = 4 + D: excess / v <= min over u of q + u + (2 q + B) exp(-u/2) <= q + 2 [1 + log((2 q + B) / 2)] <= (1 + 4/B) q + 2 [1 + log(B/2)].
5. Any rival with two turns or more pays q + u, then at least E[(H+)^2 |x+|^2 / v] >= d exp(-u/2) (1 + u)^(-3/2) >= d exp(-2 u). So its excess / v >= q + (1 + log 2d) / 2.
6. B <= (8 + 2 sqrt 2) d, and the ratio is largest at d = 1:  4 (1 + log(4 + sqrt 2)) / (1 + log 2) < 6.36. With one turn the rule is exact.

## What decides it
The act that would put things right in the likelier body also tells the two bodies apart, and does so most where taking one for the other costs most. Near x = 0 it doesn't, but the noise soon supplies a
place where it does; the exponential in U pays for the wait.

## Outside it
Moves unknown in more than a sign, limits on acts, momentum, mistakes one can't come back from. The value was found by hand for this body; nothing here says how an agent would come by such a value itself.
