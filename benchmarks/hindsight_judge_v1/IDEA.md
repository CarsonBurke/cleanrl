# The current self judges the previous self

A self is a policy together with the belief it acts from. J_w(pi) is its score in world w and
J_b(pi) = E_{w~b} J_w(pi). Life t is lived by pi_t from belief b_t; the outcome gives b_{t+1}.
Regret about the previous self, judged with what is known now:

    D_u = J_{b_u}(pi_u) - J_{b_u}(pi_{u-1})

## What holds
Checks are exact enumeration on two-arm bandits, in theory/, unless noted.

1. With honest beliefs, for any learner and T lives:
   E total score = T J_{b_1}(pi_1) + E sum_{u>=2} (T-u+1) D_u.
   This is the performance-difference lemma on the BAMDP with "stay the previous self" as the
   baseline. The first term matters: maximising D alone rewards playing badly first.
2. With the first term kept, wasting d of score costs exactly d.
3. Crediting life t with (T-t+1) J_{b_t}(pi_t) + sum_{u>t} (T-u+1) D_u gives the exact BAMDP policy
   gradient. Lower variance than raw return is usual, not guaranteed.
4. One life, no restarts: replace J by the believed score of living on from the present state,
   with the self frozen. The lives-left weight disappears.
5. One-step scoring is (n+1) J + n E[D] with n lives after this one, not J + n E[D]. It misses
   information that needs several tries; summing all later D does not.

## What it is not
Hindsight adds no information that an honest belief could not compute by looking ahead. It is a
credit estimator. Its rival is a critic of the whole lifetime, not PPO.
With learned beliefs the judge drifts, and no correction is both free and unbiased in real life.

## Design: the imagined world is the judge
Sample a world W from the belief and live in it. The belief z (mean and spread, read at learned
queries) keeps updating during the imagined life, and the policy reads it: a ~ pi(s, z).
C(s, W, z) is the score of living on in W from s while staying the self z. For each step
(s, z, a, r, s', z'):

    ordinary advantage   A = r + g C(s', W, z)  - C(s, W, z)      old self, world known
    regret               D = C(s', W, z') - C(s', W, z)           new self against old self
    credit_t = sum_k (g lam)^k A_{t+k} + sum_k g^(k+1) D_{t+k}

- lam = 1 telescopes to the imagined return minus C(s_t, W, z_t): unbiased whatever C is.
- If C is exact, later A average zero, so any lam is unbiased and small lam is quieter.
- C learns from the same steps: target r + g C(s', W, z), holding z although the self moved on.
- W is fixed before the action and does not learn from it, so it cannot echo it. Honest in
  imagination by construction; in reality only as good as the prior.
- Real life only updates the belief.

world_judge.py, H=60, 200k lives, exact C, lives needed relative to raw return:
world as judge 0.055 (slope 1.00); same baseline without D 0.140; exact lifetime critic 0.393 at
full trace and 0.047 at zero trace. The zero-trace critic is unbiased only if it is exact.

## Unproven
Learned C; learned belief writes; any gain on a continuous task. Worlds that are all wrong in the
same way give D = 0 and no credit rule repairs that.

## Falsifier
A point on a line must find a hidden target; readings are clear only on the side away from its
best guess. Dynamic programming gives the optimum. Same imagined worlds and compute for:
this credit; the same without D; a learned lifetime critic; a greedy learner.
Reject the credit rule if it does not beat the learned lifetime critic. Reject the approach if it
closes under half of the greedy-to-optimal gap.

## Outcome (hidden_target.py, 8 learners per arm)
Share of the gap closed: 0 is never expecting to learn, 1 is the dynamic-programming optimum.

From scratch (job 45155) every arm ends slightly below 0; none goes to look. Starting lives elsewhere
or already uncertain, longer lives, and entropy did not change that. A scripted "look first" player
scores -19.9 against -23.8 for never looking and -19.1 for the optimum, so looking does pay.

From one 0.74 copy of the optimum (job 45154), final medians by trace:

    trace                  0      .5     .9     1
    this credit         -0.97  -0.59  -0.88  -0.46
    lifetime critic      0.30   0.65   0.86   0.88     (sees the hidden target)
    lifetime critic                    0.85   0.83     (sees only the belief)
    greedy                            -0.03

- The credit rule is rejected: it loses to the learned lifetime critic at every trace.
- The approach fails from scratch too: nothing closes half the gap.
- At full trace each arm's average credit matches the measured worth of the action, so the loss there
  is not bias. Noise from a poor C is the likely cause, not measured. At short traces the credit is
  also biased (from x=-1: worth 4.0, credited -9.4).
- The greedy arm is this credit without D. It loses the trip to the clue; with D the trip survives in
  weakened form but the score ends lower still.
- Discovery: for a self that does not go on to look, one step towards the clue from the start costs
  about 1.5; for one that does, it gains about 1.6. The step pays only as part of the whole trip.
- Unexplained: from x=-1 the step is worth about +10 to the scratch learners, yet they step away.
