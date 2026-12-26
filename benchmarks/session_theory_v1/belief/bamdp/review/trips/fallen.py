"""A world where the word promising buys something, by the definitions. One trip is T acts from `stand`. There 20 acts, each its own feature, may pay up to 1 (truth: at most .9) and stay; one act pays 0 and leads to `fallen`,
from where no act leads back: 480 acts, each its own feature, known beforehand to pay at most `cap` (truth: at most .1). 501 features. Counted with an empty record, m0 = 0, pay scale H = 1.
Promising: hope after the act against the best from the SAME state. Worth: pay on the way and hope against the best from the start. And the trips the learner of linear_life_fair loses, itself run."""
import numpy as np
rng = np.random.default_rng(1); T, E = 1000, 1000
up = np.r_[.9, rng.uniform(0, .8, 19)]; down = np.r_[.1, rng.uniform(0, .1, 479)]
rng.shuffle(up); rng.shuffle(down)
for cap in (1., .2):
    m = np.arange(T); low = cap * (m + 1); high = np.maximum(1. * (m + 1), 0)            # hope with m + 1 acts left, all acts new: fallen, standing
    P = [np.any(1 + np.r_[0, high[:-1]] >= .9 * (m + 1)), np.any(np.r_[0, low[:-1]] >= .9 * (m + 1)), np.any(low >= .1 * (m + 1))]
    t = T - 1 - m; W = [np.any(.9 * t + 1 + np.r_[0, high[:-1]] >= .9 * T), np.any(.9 * t + np.r_[0, low[:-1]] >= .9 * T), np.any(.9 * (t - 1) + low >= .9 * T)]
    count = lambda x: 20 * x[0] + x[1] + 480 * x[2]
    # the learner: pu, pd what it holds each act may pay; a trip chooses by hope with n acts left; ties go to falling, the worst case
    pu, pd, knows_fall, loss, bad = np.ones(20), np.full(480, cap), False, 0., 0
    for e in range(E):
        s, got = 'stand', 0.
        for n in range(T, 0, -1):
            if s == 'stand':
                if pd.max() * (n - 1) >= pu.max() * n - 1e-12 and (n > 1): s = 'fallen'; continue
                a = pu.argmax(); got += up[a]; pu[a] = up[a]
            else: a = pd.argmax(); got += down[a]; pd[a] = down[a]
        loss += .9 * T - got; bad += .9 * T - got > .5
    print(f'cap in fallen {cap}: promising {count(P)}, worth it {count(W)} of 501 features; bound in trips {count(P)} / {count(W)}; the learner loses {loss / T:.2f} trips\' most pay, over {bad} trips')
