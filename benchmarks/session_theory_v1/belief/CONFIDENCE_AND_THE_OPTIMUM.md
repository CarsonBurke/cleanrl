# When does confidence learned from surprises give near-optimal acting?

**By hand, independently reviewed and repaired; the identities were also checked on 100 random three-turn problems.** p is the exact law of the body and life (the prior of the BAMDP). q is the law the agent believes, prior and update together. V_p(pi), V_q(pi) are the expected return of a policy under each, over T turns. pi_p and pi_q are the best policies for p and q, and the agent plays pi_q. All policies depend on the lived history only.

## 1. Two sources of loss

With eta = V_p* - V_q*, exactly

    V_p* - V_p(pi_q) = eta + [V_q(pi_q) - V_p(pi_q)].

(If the agent only nearly plays pi_q, add V_q* - V_q(pi).) Also, since V_q* >= V_q(pi_p),

    V_p* - V_p(pi_q) <= [V_p - V_q](pi_p) + [V_q - V_p](pi_q).

The last bracket concerns the life the agent leads. The first concerns the best life, which it may never lead. If eta <= 0, only the led life is left. Small brackets are enough for near-optimality but not needed: lowering every pay forecast by 1 makes both of size T and costs nothing. What matters for a choice is differences between acts at the same history, where shared errors cancel.

## 2. The life it leads: total value surprise

Let U be the q-value of continuing with pi_q. On every single life, by telescoping,

    U(start) - return = - sum_t [ r_t + U(h_{t+1}) - U(h_t) ].

So what the agent overrated in its own life is exactly minus the sum of its value surprises. This is finite, needs no p, and can be read off a life if U really is q's value for the policy played. In expectation over lives from p with pi_q it is the last bracket above.

A bound in terms of evidence, with p(y|h) the posterior forecast of p:

    last bracket <= E sum_t osc_t min(1, sqrt(KL_t/2)),     E sum_t KL_t = E log [p(life)/q(life)],

osc_t being the range of r + U over landings possible under p or q. It needs p << q. For Gaussian landings the range is infinite; sigma_t sqrt(2 KL_t) can replace it only if r + U is sub-Gaussian under q with proxy sigma_t^2. A Gaussian landing is not enough (r + U = y^2 already fails). If q gives p prior weight w, the sum of KL is at most ln(1/w), so this part of the loss grows at most like sqrt(T ln(1/w)) while one landing's effect on the value stays bounded.

**A bound without KL** (Astra; independently reviewed). Let W_t(y) be pay plus U after the landing y, the belief's whole update included. Let mu and C be q's forecast and its covariance, e = y - mu, g the gradient of W_t at mu, and B- <= W'' <= B+ on the chords used, known before the landing. Then on every life

    U(start) - return <= sum_t { -g'e + [tr(B+ C) - e' B- e]/2 },

with equality for quadratic W and B- = B+. The first term can be read off the life. If the misses are centred given the past with E ee' = rho C, that term averages zero and the quadratic case leaves (1 - rho) tr(W'' C)/2 a turn. So with centred misses it is the ratio weighted by the value's curvature that matters, and the gradient matters through any average miss. Ratios pooled over outputs, which are what we have measured so far, don't bound a loss. B+ must cover every chord q can land on; where the best act switches the value kinks upward and B+ can be infinite.

**What evidence comparisons say.** The expected log-evidence difference of two beliefs is the difference of their KL to p, on lives made by one common policy that itself carries no other evidence about the body. It does not lower the bound above by that many nats: each belief has its own policy, value and range, and the nats sit under a root. One realised lead of k nats still counts against the loser being the exact law (chance at most exp(-k)).

One-step-ahead evidence is a proper score on the histories visited, and says nothing off them. Confidence should be set by it and not by forecast return, which a flattering belief would raise.

## 3. The life it doesn't lead

With perfect forecasts of its own life the loss is exactly eta. Astra's example attains it: the agent's forecasts about its own choices are all right, yet it takes a costly reading when a free act would have told strictly more. Then eta = c a per group, which is all of the loss. Its uncertainty does move with the size of each surprise there, up for large ones and down for small ones, and that doesn't help.

Nothing measured on the led life bounds this part. It has to come from the prior over untried acts, or from trying them.

## 4. A prior under which the led life bounds the whole loss

**Astra's result; rederived, checked on 20,000 random cases, independently reviewed.**

*Order on what acts can show.* Let p and q agree on the payoff-relevant part T of the body and on the controlled motion, and let every possible query z show l(z,T) + N(z). If the clutter N under p has the law of the clutter under q plus an independent field, jointly over all inputs, with that extra field independent of T and of q's clutter, then anything achievable under p is achievable under q, so eta <= 0. For Gaussian clutter: K_p - K_q positive semidefinite on every finite set of inputs. Pointwise variances are not enough: with two readings whose true clutters cancel, the loss was .325 and the led life showed .025. It can fail if the clutter itself steers the body or enters pay (a try costs .1 and shows N, which can be collected next: a q sure that N = 0 never tries), or if a hidden scale must be learnt from the clutter. With the joint order, eta <= 0 and loss <= E[U(start) - return] for any number of turns. This is an average over bodies, so one life doesn't estimate it.

*A noise-free body has almost no clutter.* Roughness that later affects pay or motion is part of T, and it both blurs near rows and makes trying worth more. No direction of error in the variance is then safe, and this section says little.

*Exact loss in the class of the example in section 3.* theta has variance v given the lived history (set by past surprises). Act a costs c(a) and shows theta + clutter of relative variance h(a); then theta is guessed for squared loss. Given the local scale, theta and the clutter are independent centred Gaussians (or, more widely, the pair is centred elliptical); variances alone don't make the best guess linear, which the formula uses. Over several groups, their local vectors are mutually independent, the law of what came before is shared, and nothing else carries over. Write f = h/(1+h), u for the act q chooses, G(a) >= 0 for q's own margin of u over a, D(a) = f_p(a) - f_q(a), and rho = (1+h_p(u))/(1+h_q(u)), the true over told second moment of what the chosen act shows. Then

    loss = v (rho-1)^2 / [rho (1+h_q(u))] + max_a { v [D(u) - D(a)] - G(a) }.

The first term is misreading the act taken, the second is taking the wrong act. Only differences between acts count. If h_q <= h_p at every act, so that q never thinks an act less readable than it is, then

    loss <= v (rho-1) / (1 + h_q(u)),

which uses only the act taken and can be estimated from what it shows. So there the led life bounds the whole loss, with no bonus. The hope is about how clearly acts show things, not about reward.

*Limit.* If the strength of the signal itself is wrong, rho = 1 is compatible with opposite conclusions about untried acts, and nothing on the led life bounds the loss.

## 5. Many turns: the loss is at most the error in the confidence

**Astra's result; tested on small four-turn problems, independently reviewed and repaired.** Class of `proofs/AstraErasePrice.md`: a fixed body theta seen through known linear noiseless displays, motion known and independent of it, a free compensator, charges that are never negative, and the same informed benchmark under every prior.

Let the working belief be Gaussian with covariance C_q. Let the truth be Gaussian given hidden local scales lambda, with covariance C_lambda. Suppose that, as matrices over all directions jointly,

    C_lambda >= alpha_lambda C_q  (0 <= alpha <= 1)   and   E_p (theta - m)(theta - m)' <= beta C_q  (beta >= 1).

Then, for a life of any length,

    (cost of acting on q) / (best cost) <= beta / E alpha.

Beta is the price of being too sure, 1/alpha of being too unsure, and each is paid once and not per turn. If C_lambda >= C_q for every lambda (not just on average), eta <= 0 and only beta is left. The bound is attained: beta = 1, E alpha = 5/8, ratio 1.6. It needs q to be a fixed Gaussian; a q that learns local scales keeps the eta part but not beta. More generally, for any prior p that is Gaussian given lambda and any working q, eta <= U(C_q) - E U(C_lambda), with q free to learn local scales and change its motions as it goes.

*Why ratios measured on one's own life aren't enough.* Both conditions cover directions never tried. The led life can measure beta along what it reads. Nothing it reads shows alpha at an untried act; that part is a physical assumption in the prior. In the example of section 3 it is alpha that fails.

*It can be empty for function-valued bodies.* A wrong smoothness index gives alpha = 0 or beta infinite. For one actual body beta is about the number of rows read.

*It breaks when the unknown part also steers.* Choose "safe" at cost S, or "go" with x' = theta x, no later control, and final cost x^2. With the true variance only (1 + eps) times the told one, "go" costs (1 + eps)^T times what q foretells. With S just above q's figure, alpha = 1 and beta = 1 + eps, yet the loss ratio tends to (1 + eps)^T: about 22,000 at eps = .001 and T = 10,000. For smooth closed-loop costs J_pi(theta) there is a bound through their curvature in theta, summed over pi_p and pi_q. It grows about like T if the closed loop contracts and exponentially if it expands, and its pi_p half can't be read off the led life. What survives without change is unknown additive forcing in a linear-quadratic body whose reading places don't depend on the state.

## What this doesn't settle

- For a 10,000-turn noise-free body the KL bound is empty: given the actual body the landing is a point. The identity in section 2 is the useful form, and a bound from the value's slope times the miss is the form to work out.
- Section 4 is for one reading and one guess, and section 5 for motion that is known and doesn't depend on the unknown body. A body whose unknown part also steers it, as in locomotion, is open.
- The local-amplitude belief under test gives a forecast at every history and act, so it does define a joint law of lives under any policy, though perhaps not the law of any fixed body. That needs exact agreement on repeats and forecasts that don't depend on the order of the same queries. Evidence from one life can't check either; Gaussian-process mixtures have both by construction.
