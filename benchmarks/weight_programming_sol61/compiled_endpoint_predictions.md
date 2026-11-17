# Preregistered compiler endpoint

Written before running the compiled actor. Reset seeds 720000–720127 have not
been used in the exploratory or first held-out evaluations.

- On cached normalized states, the compiled actor's logits should differ from
  the source actor at the same concentration by less than 0.00005, and its Beta
  mode actions by less than 0.00001. Matrix reassociation changes fp32 rounding.
- At concentration 8, compiled sampled return should exceed 9000 and beat the
  original concentration-1 PPO sampler by at least 800 points.
- Compiled concentration-8 mean return should stay within 150 points of source
  concentration-8 mean return. Rare flips and chaotic trajectory divergence can
  make closed-loop samples differ despite open-loop numerical parity.
- No wall-time speedup is predicted from parameter or arithmetic counts alone.
  Actor-only timing and full evaluation timing must be reported separately.

The compiler algebra removes two 43×21 blocks of stored weights and their dense
matrix products: 1806 scalars and 1806 multiply-accumulates. The source actor has
13262 scalars and 13238 dense MACs; the compiled actor has 11456 scalars and 11432
dense MACs. Concentration is one additional configuration scalar. Nonlinearities,
normalization, memory traffic, and kernel launches are outside those MAC counts.

This actor inherits its locomotion from the original 8M-step PPO checkpoint.
Compilation and concentration programming use no optimizer, gradient training,
or reward fitting. They do not constitute a from-scratch learned controller.
