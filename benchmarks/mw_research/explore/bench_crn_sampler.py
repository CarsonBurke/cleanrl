"""Host cost of common-random-number Beta sampling (inverse CDF from shared uniforms) per rollout step,
for 4 agents x 16 envs x 6 actions, against numpy's own Beta draw."""
import time
import numpy as np
from scipy import special

rng = np.random.default_rng(0)
a = 1 + rng.random((64, 6)) * 20
b = 1 + rng.random((64, 6)) * 20
for name, fn in (("numpy beta", lambda: rng.beta(a, b)),
                 ("betaincinv", lambda: special.betaincinv(a, b, rng.random((64, 6))))):
    fn()
    t = time.perf_counter()
    for _ in range(2000):
        fn()
    print(name, f"{(time.perf_counter() - t) / 2000 * 1e6:.1f} us/step")
