# keep_lives_varied.py with other seeds only: bodies 2 and 3, networks 2 and 3, openings, spreads and learners of their own. Two lives no belief test has read. Written to /var/tmp/oab/leak/fresh_lives_50000.pt.
source = open("benchmarks/session_theory_v1/belief/update_price/keep_lives_varied.py").read()
for a, b in (("varied_lives_", "fresh_lives_"), ("seed=501 + i", "seed=503 + i"), ("[initial_networks(1, 17, 6, 18)] * K", "[initial_networks(2 + i, 17, 6, 18) for i in range(K)]"), ("Bodies([1] * K, [1] * K", "Bodies([2, 3], [1] * K"),
             ("np.repeat(np.random.default_rng(1).uniform(-1, 1, (1, EPISODE, 6)).astype(np.float32), K, 0)", "np.random.default_rng(2).uniform(-1, 1, (K, EPISODE, 6)).astype(np.float32)"), ("default_rng(9001 + k)", "default_rng(9003 + k)")):
    if a != "varied_lives_": assert source.count(a) == 1, a
    source = source.replace(a, b)
exec(source)
