# Goal and established facts

Goal (user's): replace RL with ONE network that writes its own weight updates (weights = belief, writing = belief update), is far more
sample efficient, generalises, and learns within one life. HalfCheetah is the eventual test. An ordinary gradient step may train the
network. The user distrusts value outputs ("nobody outputs W") and doubts that prediction should be the objective, but accepts it if instrumental.
User's core idea: the current self, with newer beliefs, goes back to old situations; the gap to what the old self did is regret,
which should approximate Bayes-adaptive (BAMDP) behaviour. Also theirs: weights with a mean and spread, sampled when acting.

Toy: two Bernoulli arms, uniform priors, H=60 pulls, regret (lower is better).
Exact beliefs (dynamic programming): optimal 1.438; one-step W=J+R credit 1.528; self-consistent "act as my real later self would" 1.726; greedy 1.884; Thompson 2.290.
Unknown arm vs one known to pay 0.6: optimal 1.017; "act as my real later self would" NEVER tries the unknown arm (4.800, any H).
Learned beliefs, one seed each, 4.1M lives: ordinary reward-to-go 1.69-1.72; imitating the later self collapses to 9.95 (= one arm always);
later self judging its own life collapses to 9.95 unless credit is rescaled; measured push toward the already-preferred arm was ~60x the true one.
Judge = sibling life in the same world: no collapse, 1.68, i.e. no better than ordinary credit; sibling's plain average reward 1.67.
At 128k lives (64 per update): ordinary 2.18, sibling beliefs 2.20, sibling average 1.97.
Exact ceiling, lives needed relative to ordinary credit: sibling average 0.17, sibling exact beliefs 0.26, perfect critic 0.41.
Theorem: if b_t is the correct posterior, E[b_later | b_t] = b_t, so for a fixed belief an honest self gains nothing on average from hindsight.

Lessons: check an exact ceiling and a plain-average control before training anything. Copying a real later self cannot discover what no self tried.
A later self trained on the judged action is a biased judge whenever its beliefs are not yet honest.
