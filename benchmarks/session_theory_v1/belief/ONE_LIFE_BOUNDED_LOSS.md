# One life, an unknown law, and a total loss that stays bounded

**Claim.** There is a body whose dynamics hold two unknown numbers w and where an agent with no added noise, bonus or schedule, living one life of any length T, loses in all at most a fixed amount against the best agent that was told w. The bound is the same for every w and T. Astra's theorem, refereed by check-rotation, who gave the proof of the bounded part below. By hand, not in Lean.

## The body

Each patch of ground i hides a fixed W_i = (U_i, V_i), uniform on the unit disc, drawn at birth and met once. With act a in [-1, 1] and h(a) = w0 + w1 a, 0 <= w0 +- w1 <= 1:

    z = h(a) U_{i+1} + sqrt(1 - h(a)^2) V_{i+1}
    x' = x/4 + a + U_i + z/4,        pay = -x'^2 - 2 a^2.

The agent sees x' and z. The act steers the place and also which part of the next patch shows. For known w the best value is quadratic with four numbers, at every horizon, and the best act is explicit (`proofs/AstraFiniteRead.md`).

z looks the same in law for every act and every w. What tells w is what z foretold: U_{i+1} is known exactly one turn later.

## The agent

It uses the best controller for its present estimate of w, one coefficient update a turn. The estimate is where the two results differ.

| Estimate of w | Total loss against the agent told w |
|---|---|
| least squares of 4 z U on (1, a) | O(log T) |
| any w that every completed pair still allows, chosen from completed pairs only | bounded, uniformly in w and T |

The second uses that the unseen V must fit in the disc, so each completed pair says exactly

    |h(a) - U z| <= sqrt((1 - U^2)(1 - z^2)).

## Why the second is bounded

- *Edge.* Let h = cos t, rho = 1 - |W|^2 (uniform on [0, 1]) and phi, t - phi the angles from W to the two directions. The lower end misses h by rho cos phi cos psi - sin phi sin psi + sqrt((sin^2 phi + rho cos^2 phi)(sin^2 psi + rho cos^2 psi)), psi = t - phi. If t <= sqrt(e), take rho <= e and |phi| <= sqrt(e); otherwise rho <= e and phi in the middle third of (0, t). Either way the miss is at most C e with chance at least c e^(3/2). The upper end has chance at least c e.
- *Directions.* The allowed set is convex and holds w. If its diameter passes 2L it holds w + L v for some unit v. The acts vary by themselves, since the next act depends on the fresh z: their Gram grows linearly but for an exponentially small chance. So on a fixed share of turns the act sees v, and each such turn rules out w + L v with chance at least c L^(3/2), whatever went before. With a finite net of directions, P(diameter > 2L) <= C exp(-c n L^(3/2)) + C exp(-c n).
- *Sum.* E diameter^2 <= C n^(-4/3), which can be summed. The loss of a turn is at most a constant times the squared error of w, with first and last turns included. For each w other than (1, 0) the rate is n^(-2). 4/3 can't be improved for "any allowed w" at w = (1, 0).

The Bayes agent for any prior on w, told T, has average loss no larger over its prior. The agent acting on the posterior mean from completed pairs has the bound at every w.

## Simulated

2,000 lives (`bamdp/one_life_exact.c`), estimate = mean of the allowed set's corners. Total loss; the cost itself is about .27 a turn.

| w | 256 turns | 1,024 | 4,096 | 16,384 |
|---|---|---|---|---|
| (.5, .45) | .054 | .063 | .066 | .066 |
| (.5, -.45) | .060 | .072 | .074 | .075 |
| (.2, .15) | .059 | .063 | .063 | .064 |
| (.7, .02) | .121 | .140 | .145 | .147 |
| (.8, .2) | .211 | .239 | .248 | .251 |

The referee took the allowed w *farthest* from the truth: 2.0 at (1, 0) after 3,000 turns, the worst of five tried.

Keeping only two numbers, the estimate moved just far enough to be allowed by each new pair, is far slower (`bamdp/one_life_two.c`): 2.4 at (.5, +-.45) after 16,384 turns and still rising.

**Four numbers are enough** (Astra, `proofs/AstraDiscCompressAlt.md`; refereed by check-rotation). Every pair says w0 + w1 a <= R for its act. Keep one such limit for each sign of the act, and let the estimate be where the two lines cross. When a new pair rules that point out, it replaces the kept limit of its sign. The squared error is O((1 - w0)^2 / n^2), so the total loss is again bounded. Simulated (`bamdp/one_life_four.c`, 2,000 lives, 16,384 turns, flat at the end but for the starred ones):

| w | all allowed w | four numbers | two numbers |
|---|---|---|---|
| (.5, .45) | .066 | .114 | 2.35* |
| (.5, -.45) | .075 | .118 | 2.39* |
| (.2, .15) | .064 | .860 | .27* |
| (.7, .02) | .147 | .064 | .34* |
| (.8, .2) | .251 | .049 | 1.70* |
| (1, 0) | .91* | .021 | not run |

The four-number estimate starts at w = (1, 0), the clearest body. That is probably why it wins when w0 is large and loses when it is small.

The simulation takes the nearest allowed point where the proof clips the slope. The rate 1/n^2 and the bounded loss hold for both. The factor (1 - w0)^2 is uniform only for clipping, which is the safer read-out.

**More than two unknown numbers** (check-rotation, by hand). For a law w . f(a) <= 1 with p unknown numbers, p kept limits, one for each of p narrow windows of acts, still give a squared error of order 1/n^2, if each window is visited with a fixed chance and near-tight rows come in proportion to the gap. This is a rate for the estimate, not for the loss. The windows are chosen by hand there, so it is no part of an agent. Open past two: taking every act, whether good acts visit enough different places by themselves, and whether fewer limits could do.

## What it doesn't give

- **The constants are useless.** The log bound says nothing before about 10^14 turns. It proves a rate.
- **Steering for knowledge hardly matters here.** An agent that knows w but ignores what its act will show loses at most 6e-5 a turn, in four w tried. So no unusual act appears.
- **It lives on exact support**: no noise, a known disc, and chance right up to its edge. If the law is off by e, the allowed set can become empty; widening each interval by e keeps it valid but leaves an error of that order for ever. Least squares degrades gently.
- **The form of the law is known.** Two unknown numbers in a known formula are far from HalfCheetah.
- **New places do two jobs**: they centre the error, and they make the acts vary. On ground met again both can stop. Fresh places are enough, not necessary: independence can be weakened to conditional moments, and to a floor on the chance of coming near the disc's edge.

## When a mistake shows on the act that made it (Astra)

This case has any number of unknowns, places that move and never repeat, and no resets.

**Body.** The landing is y = F0(x,a) + A(x,a) theta, with theta an unknown weight vector of any size and |A(x,a)| <= L. There is no noise.

**Condition.** Whatever weights z the agent holds and wherever it is, the act it picks by them loses at most C |F_theta(x,a) - F_z(x,a)|^2 against the told agent, the difference being read *at that same act*. Example: the loss is the squared distance of the landing from a known target g(x), and under every z some act is forecast to hit it.

**Write.** After each landing, make the smallest change of z that fits that one row.

**Then the whole life's loss is at most C L^2 |theta - z_0|^2, for every length of life and every sequence of places.**

*Proof.* Put e = theta - z. The write moves z by A^+ A e, the part of e that this row can see, so |e|^2 falls by exactly |A^+ A e|^2. The forecast error is A e = A (A^+ A e), so |A e|^2 <= L^2 |A^+ A e|^2. Each turn's loss is therefore at most C L^2 times what that turn removes from |e|^2, and |e|^2 can't fall below 0. QED.

The same bound holds if z is the smallest change from z_0 that fits *all* rows so far, which is the exact Bayes mean for a Gaussian prior centred at z_0 and equally wide in every direction (otherwise L and the distance are measured in the prior's own metric): that write moves z at a right angle to all it did before, so the squared moves again add up to at most |theta - z_0|^2.

So here one cheap update per turn, with the weights as the only memory, is enough. Nothing is tried for the sake of knowledge, and the bound doesn't contain the number of weights. The write is the projection rule long known in adaptive control.

Losses summed over a life in a three-number body with a drifting place (`bamdp/mistake_shows_check.py`; one body, one seed):

| weights per number | noise | write | 100 turns | 1,000 | 10,000 | bound |
|---|---|---|---|---|---|---|
| 50 | 0 | one row | .075 | .143 | .236 | .735 |
| 400 | 0 | one row | .014 | .029 | .048 | .735 |
| 4,000 | 0 | one row | .001 | .003 | .004 | .735 |
| 400 | 0 | all rows (Bayes) | .005 | .005 | .005 | .735 |
| 400 | .05 | one row | .64 | 6.6 | 58 | none |
| 400 | .05 | all rows (Bayes) | .05 | .21 | .49 | none |

**What noise changes.** Fitting each row in full also fits its noise, so the loss grows with the life. (With noise the one-row agent also came to weights under which its aim no longer hit, so its 58 mixes both faults.) The Bayes write takes smaller steps as it grows surer. That levelling is what noise asks for, and without noise the one-row write does without it.

**What it doesn't cover.** The condition is strong. It fails when a better act exists whose worth no row near the habit shows: the agent forecasts its own act perfectly every turn and loses 1.75 a turn for ever in the last check. It asks for a known target; when the best return isn't known, the error at the *better act not taken* enters the loss as well, and the proof has no hold on it. HalfCheetah's return is of that second kind. A network's landing is also not linear in its weights.

## Why the best agent tries acts it doesn't rate, and a certificate that its loss is bounded (Astra)

Places may move and laws may be of any kind. Q_theta is the told agent's value of an act (told the law, best from then on), V_b the Bayes value at belief b, and D(b) = E_b max_a Q_theta(a) - V_b >= 0 the return still to be lost for not knowing. All depend on the place and the turns left too.

**No optimism, exactly.** For every act a,

    Q_b(a) = E_b Q_theta(a) - E[ D(next) | a ],

because the Bayes agent goes on from the next belief, losing D(next) against the told one. So Bayes rates every act at or *below* what a told continuation would give. For the act it picks, V_b = Q_b(a), hence

    E_b[ max Q_theta - Q_theta(a) ] = D(now) - E[ D(next) | a ].

What it gives up now is exactly what it takes off its future loss. That is the whole reason it tries anything unusual: no bonus, no raised forecast.

**Certificate.** Let Z be any square-summable fact about the law (a vector, or a whole field) and M_t = E[Z | history]. Suppose that at every history *some* rule W reaches, its act has

    E_b[ max Q_theta - Q_theta(a) ]  <=  C E[ |M_next - M|^2 | a ] + l_t.

Then the Bayes agent's loss over the whole life is at most C E|Z - M_0|^2 + E sum l_t.

*Proof.* Against the told agent, a rule's loss is the sum of its acts' gaps in Q_theta. The moves of M are uncorrelated, so their expected squares add up to at most E|Z - M_0|^2. That bounds W, and the Bayes agent does no worse than W. QED.

W is only a witness in the proof. The agent needn't know it, and nothing is installed.

**Strokes of many turns.** The condition need not hold turn by turn. Cut W's life into blocks that end at times it can tell from what it has seen, and ask only that the expected loss over a block is at most C times the expected squared move of M over that block, plus l. The same sum closes. So a run-up that teaches nothing, or the return from a fall, can be paid for by what the stroke shows at its end. W must be able to tell when a block ends, the condition must hold at every block start W reaches, and Z and C are fixed before the life, C the same for every length T. A stroke cut short by the end of life needs no extra term if a turn's told gap is at most a charge that doesn't depend on T and the condition holds for the finished stroke. Otherwise add the cut stroke's expected cost. A bound on the average stroke isn't enough, because the end tends to fall in a long one.

**What it covers.**
- The hidden flaw (`UNUSUAL_ACTS_EMERGE.md`): Z = theta = +-1. The act 1/2 loses 13/16 and settles Z, so C = 13/16, which is the exact loss.
- Two facts that pay only together: two fair signs, an act that shows each and pays 0, and 1 a turn for matching both. Z = the pair. (A mismatch must cost at least 1; if it costs 0, knowing one sign already pays.) Each showing act loses 1 and moves M by 1, so the loss is at most 2 for any life. A one-step price of knowledge sees no worth in either act; this certificate does, because it counts what is learnt and not only what is learnt *that pays at once*.
- x' = theta a with pay x' - a^2/2, theta = +-1: resting forecasts itself perfectly, and the pay is evenly bent for either law, yet all the gain is hidden. So a bent pay alone doesn't make mistakes show. But a = 1 loses a fixed amount and settles theta, so the Bayes loss is bounded.

**The same condition gives a rule one can compute** (referee). If at every history the rule *itself* reaches some act has told gap c <= C E|M_next - M|^2 + l_t, then the rule "take the least c - C E|M_next - M|^2" loses at most C times the variance of Z plus the summed l_t. This is a yardstick; it puts a price on knowledge by hand and isn't our agent. The condition must hold where that rule goes, not only where W goes. Example: door A costs 1, settles an irrelevant sign Z and leads to safety. Door B is free, shows Z one time in ten and leads to a trap. The Bayes agent loses at most 1; the priced rule takes B and loses half a unit a turn for ever.

**What it doesn't give.** It bounds the *exact* Bayes agent, or any rule shown to meet the condition itself. For a rough agent the acts' gaps under the exact belief (`THEORY.md`) still have to be added. It needs one C for all beliefs met. Where the size of the needed act is itself unknown (`ACTS_THAT_KEEP_A_SKILL.md`) none exists, and the loss there does grow as log T. And for HalfCheetah no witness is known: it would take a stroke whose cost is within a fixed factor of what it teaches about the law. The method is close to the ratio of squared loss to knowledge gained used for bandits; here loss enters unsquared, which is why the bound doesn't grow.

**A bounded loss needn't have a witness** (Astra). A fair hidden sign; the safe act ends everything at 0 and shows nothing; guessing pays 1 once if right and -1 in every remaining turn if wrong. The told agent earns 1, so playing safe loses 1 for any life. But any rule with bounded loss may guess only with chance O(1/T), so it learns O(1/T) about anything while losing about 1, and no fixed C serves all T without slack. So failing to find a witness doesn't prove that the loss grows.

## The same with one gradient step on a nonlinear forecast (Astra)

Let F_z be any smooth forecast, theta weights that forecast every landing exactly, e = F_z(x,a) - y the error on the row just lived, J the slope of F_z in z there with |J| <= L, and g = J^T e the gradient. Suppose the forecast is straight enough toward theta on that row: |F_z - F_theta - J(z - theta)| <= alpha |e| with alpha < 1/2. Take

    z <- z - (|e|^2 / |g|^2) g.

Then |z - theta|^2 falls by at least (1 - 2 alpha) |e|^4/|g|^2 >= (1 - 2 alpha) |e|^2 / L^2. So if each turn's loss is at most C |e|^2, the whole life's loss is at most C L^2 |theta - z_0|^2 / (1 - 2 alpha).

*Proof.* <g, z - theta> = e . J(z - theta) >= (1 - alpha)|e|^2. Put this and the step into |z - ng - theta|^2 = |z - theta|^2 - 2n<g, z - theta> + n^2 |g|^2. QED.

The step size isn't chosen, but it clears a straight forecast's error only when the error is one number. For a vector, a median .37 of it was left in the referee's trials, and in 5% of them the error on that row grew while the weights still came nearer. A step (1 - alpha) times as long is safe for any alpha < 1. The straightness is a real demand. A flat spot gives no gradient, and a nearly flat one gives a huge step. The proof also needs weights that are exactly right and rows without noise. For a network no weights are exactly right, and nothing here says how large alpha is.

## The same when today's act must prepare for later loads (Astra)

x' = A x + B a + phi_t theta, with quadratic cost of state and effort, A and B known, and theta unknown of any size. The cues phi_t (|phi_t| <= L) are known ahead and don't depend on the acts. The told agent's act is -K_t x - sum_j W_tj phi_(t+j) theta, where |W_tj| <= C rho^j and rho < 1. The learner puts its z_t in place of theta and makes the one-row write. An error in a *later* load now costs before any row has shown it. Still, along the life actually lived,

    phi_(t+j)(theta - z_t) = phi_(t+j)(theta - z_(t+j)) + phi_(t+j) sum of the writes made from t to t+j-1.

The first part is the error seen j turns later. The root of its squared sum over t is at most L |theta - z_0|. The squared writes add up to at most |theta - z_0|^2, so the second part's is at most j L |theta - z_0|. The act errors thus have a root squared sum of at most C L |theta - z_0| / (1 - rho)^2, whatever the length of life. In this body the total loss is a fixed quadratic form in the act errors, so it is bounded too. QED.

So the best act's dependence on the future needn't break the bound. Known A and B, cues the acts can't change, and quadratic cost all matter. HalfCheetah has none of these.

## How far one step a turn gets on HalfCheetah's landings

Stored lives, each row forecast before it is learnt; mean squared error over 17 outputs, where 1 is forecasting the mean change (`update_price/one_step_writes.py`; life 0 / life 1):

| writer | rows 5,000-10,000 | 20,000-50,000 |
|---|---|---|
| kernel, all rows kept (exact belief) | .102 / .039 | not run |
| kernel, one row | .218 / .135 | not run |
| net, one untuned step on the row | .223 / .157 | .115 / .111 |
| net, half that step | .175 / .131 | .078 / .079 |
| net, the step on the row and 63 old ones | .168 / .100 | .088 / .084 |

The preset reading is **undecided**: the nets are 1.6 to 4 times worse than the exact belief, between "enough" (within 2 in both lives) and "not enough" (over 10). The untuned step never blew up. Most of the loss is not the network's: in the kernel's own function space, where the forecast is exactly straight in its weights, writing only the last row costs as much. A half step does better, which is what rows no weights fit exactly would ask for. Sixty-three old rows help little more than the half step.

The summed error keeps growing with the rows in every case (from about 200-600 at 1,000 rows to 400-1,800 at 10,000), so at this length the bounded-loss guarantee has no grip here. The life keeps meeting places it can't yet foresee.

## A bound read off the life itself, for a steered body with unknown best return (Astra)

No noise. Next place F(x,a), cost c(x,a) (minus the pay), end cost g, all true. Along the life the agent holds any vectors p_t, for example its critic's slope in the place at each turn, learnt in any way. Freeze those numbers and put

    H_t(x,a) = c(x,a) + p_(t+1) . F(x,a) - p_t . x,      H_T(x) = g(x) - p_T . x.

For every path that starts where the life started, the H_t add up to its total cost less p_0 . x_0: the p terms cancel. Suppose each H_t is bent upward by at least k > 0 in place and act together, over the region where the paths compared lie. Then

    cost of the life - least possible cost  <=  sum_t |slope of H_t at the lived (x_t, a_t)|^2 / (2k).

*Proof.* For the best path, each H_t is at least its value at the lived point, plus slope times the difference d, plus k|d|^2/2, and that is at least the lived value less |slope|^2/(2k). Sum over t. QED. (At an act's limit, use the slope left after the part pushing outward is removed.)

The slope has two parts, both read on lived rows:
- in the act: c_a + F_a' p_(t+1), what the actor should bring to zero;
- in the place: c_x + F_x' p_(t+1) - p_t, what the critic's slope should bring to zero. p_(t+1) is the critic *after* its write.

So with the true derivatives of the body, the actor's and the critic's own errors along one life bound the loss against the agent that knew everything. No value is needed at a place never visited, and it doesn't matter how the critic was learnt.

*Limits.* The agent has the forecast's derivatives and not the true ones, and that error enters squared too. Rows the habit makes needn't show it. The bend is the strong part: it must hold at every place and act the best path uses, and a second hill the agent has never seen breaks it. Legs that strike the ground surely break it over wide regions on HalfCheetah. There the bound can at best compare the life with *nearby* paths.

*Repairs by the referee.* Each turn needs one p_t, used in both neighbouring turns; it may be learnt from the same life, even in hindsight. The bend in place can be weakened, and must be, since as stated the bound is silent for a straight body with pay straight in the place. Let s and r be the lists of act and place slopes along the life. Suppose that against the path compared |dx| <= G|da| (root sums over the life), and that the H_t together bend by at least k|da|^2 - m|dx|^2 with m G^2 < k. Then the loss is at most (|s| + G|r|)^2 / (2(k - m G^2)). A stable gait supplies G. In 900 straight bodies nothing broke it. The bound was typically 1.3 times the loss with exact p, 3 times with slope errors of .01, and 73 times with .1, so it is only as good as the slopes. One direction that bends down refutes the condition, and no sampling proves it.

## One objective for both parts of the loss (Astra; derived again by hand, being refereed)

Costs, not pays. Phi is any critic on (place, the agent's memory), equal to the end cost at the end of life. K_t is the average, under the exact belief, of what the *told* agent would still pay from here, and U_t = Phi_t - K_t. Cut the life into blocks. Within a block let d be any change of the agent's rule, let the agent's own writes follow from it, and let

    J(d) = expected [ cost over the block + Phi at its end ].

**Identity.** J(d) - Phi_start = E[ informed gaps of the acts taken under d + U_end ] - U_start. (The told agent's costs telescope, and their average under the belief doesn't drift.)

**Bound.** Suppose that from each block's start:
- *something in reach pays its way*: some rule W, reached by a change d_W, has E[ its informed gaps ] <= U_start - E U_end + l;
- *J is bent on the way there*: along the straight line from 0 to d_W, J curves upward by at least k.

Then the agent's whole expected loss against the told one is at most

    E U_0 + sum over blocks of E[ l + |slope of J at 0|^2 / (2k) ].

*Proof.* Bend gives J(0) <= J(d_W) + |slope|^2/(2k), and the condition gives J(d_W) <= Phi_start + l. By the identity at d = 0 the block's informed gaps are at most U_start - E U_end + l + |slope|^2/(2k). Sum over blocks, with U = 0 at the end. QED.

With Phi the Bayes value, U is D, the return still to be lost for not knowing. With U = C times the belief's variance of a fact Z, the first condition is the witness certificate above. With nothing unknown and k the bend of the whole path, this is the bound read off the life itself.

**What it says to build.** One objective: what the block costs plus the critic at its end, *with the agent's writes inside the derivative*. Let p be the critic's slope in (place, weights) and let A, B carry small changes of (place, weights) and of the act forward one turn, through body and write. The slope of J is then made of two residuals per turn:

    in the act:                c_a + B' p_next
    in (place, weights):       c_z + A' p_next - p.

The worth of learning enters by the weight part of p_next, read at the weights after the write; it needs a critic that is bent in the weights. No bonus or price is added.

**What the referee added.** The identity and the bound hold, also for a lossy memory, for any sign of U, and for a different W in each block. But:

- *It can be empty.* W = the agent itself always qualifies with some l, and then the bound equals the loss. U_0 cancels out:

      loss <= sum over blocks of E[ W's gaps + U at W's end - U at the agent's end + |slope|^2/(2k) ].

  It says something only once a W with a bounded sum is shown, and slopes whose squares have a finite sum. A slope error that never shrinks costs in proportion to the life.
- *The habit with a hidden better act is excluded.* At zero slope the bend condition says W is no better than the agent. So this bound covers the near part and what is reached by a slope, not both parts whatever they are. The witness certificate covers the rest, for the exact Bayes agent only.
- *The critic must be one fixed function for the whole life.* Each upward revision is added at the joins. If the critic's own weights are inside the derivative, the agent can lower J by writing itself a rosier critic.
- *The worth of learning lives in the difference between the body and the forecast.* Let e be the row's error and J' the forecast's slope in its weights. Then the act's effect on the write is -eta [ J'(forecast's act slope - body's act slope) + (dJ/da)' e ]. Put the forecast in place of the body and both terms vanish. In a one-weight example the true slope of J was -.67 and the forecast's version gave .02. **An agent that differentiates through its own best forecast sees no reason to learn anything.** It has to average over what it is unsure of.
- When a change alters the rule and not one act, later acts move with the weights: use A + B pi_z and c_z + pi_z' c_a.

**What stays open.**
1. *Reach.* If the only rule that pays its way lies across a hill of J, the agent sits at a point of zero slope and the bound says nothing. A gradient agent has no more reach than its steps give it.
2. *The weight part of p.* It must be learnt from one life, where so far its error stayed about as large as the noise however long the life (`FIRST_AGENT.md`).
3. *True derivatives.* A and B are the body's own. The agent has its forecast's.
4. *Smoothness.* Where the best act jumps with the belief, or one row settles a fact outright, the derivative needn't exist. The identity still holds.
5. The memory must carry what decisions need. What it drops goes into l.

### Can the weight part of the critic's slope be learnt in one life? (Astra; checked by hand)

From returns its error stays about one noise size however long the life. By consistency from turn to turn it can do better, on two conditions. Suppose the slope needed is p_t = B(z_t) beta with **one shared** beta. Each lived turn gives an equation X_s beta = c_z,s with X_s = B(z_s) - A_s' B(z_(s+1)). Let N = sum X_s' X_s, let E be the summed squared error of these equations (wrong derivatives included), and let L beta be the part of the slope the present write asks for. Then least squares misses L beta by at most

    sqrt( |L N^+ L'| E ),

provided every direction the rows leave empty (N v = 0) is one the write doesn't ask for (L v = 0); otherwise that part isn't determined at all. No chance is assumed in the errors, and the bound can't be improved for errors of that total size. If |L N^+ L'| falls like 1/t and E stays finite, the error falls like 1/sqrt(t).

**The catch.** Weights that keep changing don't make the equations informative. If a turn only *adds* something to a weight, that weight's slope is carried over unchanged, X = 1 - 1 = 0, and its level is never seen: two lives with opposite end pays give the same equations throughout. For a slope that is constant, what makes X differ from 0 is a write that *shrinks* the effect of the old weight. (A steady misfit makes E grow like t, and then the error needn't shrink either.)

**Withdrawn.** An earlier version said the one-row write determines the worth of a write exactly in the directions earlier rows wrote. That held only for a slope constant over the life, the law held fixed, and the act and place left out. And a constant slope can't carry the worth of learning at all: the belief's mean moves by zero on average, so p . (move) averages to zero.

**Where the worth of learning sits.** Take theta ~ N(z, C), one act that reads theta exactly, then the pay 2 d theta - d^2 with d chosen after. The value before reading is z^2 + C. Its slope in z at z = 0 is zero, yet the reading is worth C. So the worth is in how the slope *changes* with the weights: to leading order half the bend of the value in the weights, less the value's slope in the variance still held, times the variance the row takes away. (z^2 + C, the value *before* a reading that is coming anyway, has the same bend, and another reading is worth nothing there.) In the objective above it enters because p_next is read at the weights *after* the write, and so moves together with what the row showed. If the memory is the belief's mean, a critic straight in it gives no worth to learning that is used *after* the block. Learning used inside the block is counted by J itself: read, then act, in one block earns the full C. A critic of the *variance* still held gives worth even if straight in it. The belief gives how far a row will move the weights; the bend, which says how later acts answer to that move, must come from somewhere else.

**Not covered.** The slope of the *Bayes* value in the weights has a further term, from the judging belief changing with them. One backward pass through the lived turns misses it. A body without noise doesn't remove that: the agent is still unsure of the law.

### The bend, written out, and two ways to get it wrong (Astra; checked by hand)

Let an extra reading arrive, everything else staying the same: later places, later rows, later rules, which are the best ones. To second order its worth is

    1/2 E sum over later turns t of | D pi_t . db_t |^2, in the metric of -Q's bend in the act at t.

D pi_t is how the act answers to the belief and db_t is *what is left at t* of the change the reading made, after every row lived in between has been written too. It is the second-order part of the one objective, nothing added, and it is never negative.

1. *The change must be carried forward.* Take T later pays 2 a theta - a^2, the first of which shows theta. A weak reading before them that moves the mean by variance v is worth v. Keeping its effect unchanged at every later turn says T v, however exactly the places repeat.
2. *The later rule must be the best one near this belief too, not just at it.* With one pay 2 a theta - a^2 and the rule a = k m (m the mean), the reading is worth (2k - k^2) v while the square says k^2 v. At k = 3 that is -3v against +9v, though the rule is exactly right at m = 0. For a rule that isn't the best, only the signed gap between the acts with and without the row is right.

Where the best act jumps, the worth is not second order: for pay a theta with |a| <= 1 and mean 0 it is sqrt(2v/pi). And all this prices *more information at the same places*. An act that also moves the body has the rest of its worth elsewhere.

**One thing is needed everywhere.** The actor's residual, the worth of a row and the witness condition all rest on how the return answers to a small change of an act. The belief and the rule supply the rest in closed form. On HalfCheetah that slope is the unsolved part.

## How wrong the return's slope in an act can be when carried back along the lived path (Astra; checked by hand)

Let g_t, h_t be the slopes of the turn's cost in the place and in the act, A_t, B_t those of the next place, all with the rule's own feedback inside. The true slopes are p_t = g_t + A_t' p_(t+1) and q_t = h_t + B_t' p_(t+1). Take *any* fitted p^ and forecast derivatives g^, h^, A^, B^. Let r_t = g^_t + A^_t' p^_(t+1) - p^_t be what is left of its own consistency, and

    E_t = (g^ - g) + (A^ - A)' p^_(t+1) - r_t,      e_t = (h^ - h) + (B^ - B)' p^_(t+1).

Then exactly

    q^_t - q_t = e_t + sum over j > t of (A_(j-1) ... A_(t+1) B_t)' E_j.

So a later mistake counts only as far as *this act's own push* is still alive when it is made. If those pushes fade so that their sizes add up to at most K, mistakes in the pay's slope are multiplied by about K, and mistakes in the body's tangent by about K times the size of p^, which is itself about K. A large tangent across the act and the value slope does no harm.

**Why this can see what fitting a value can't.** Let y' = rho y + a, with the rule a = 0 keeping y at 0 and cost b + y. Then V = v + c y fits every return and every consistency equation on the lived rows for *every* c, since y is always 0. The slope's equation is c = 1 + rho c, settled by one row, given rho. That is the catch as well: rows at y = 0 don't show rho either. The slope comes from what the forecast knows about the body near the path, which some earlier rows or the prior must have supplied.

## The whole derivative of the one objective, for a Gaussian belief (Astra; checked by hand)

Today's belief is theta ~ N(m, C). The act a gives the landing Y = f(a) + A(a)(theta - m) + noise, with variance S. The write is M = m + K(Y - f), K = C A' S^+, and P = C - T with T = K S K' the variance taken away. Let F(a, Y, M, P) be this turn's pay plus the value from the landing on with the belief (M, P). Dots are slopes in the act. Then

    dJ = E[ F_a + f. F_Y ]  +  1/2 S. : E F_YY  +  (AC). : E F_YM  +  T. : E[ F_MM/2 - F_P ].

(Y and M are jointly Gaussian with covariance blocks S, AC and T. Take the slope of a Gaussian average, then add what P does. It needs smooth F and a rank that doesn't change.) In order:

1. what the act pays, and where it is forecast to land;
2. being unsure of the landing, where the value is bent;
3. landing and lesson arriving together;
4. learning for later. The bracket equals D_P - D_MM/2, with D the return still to be lost for not knowing.

Everything to the left of the colons comes from the belief in closed form. The rest is the value's slopes and bends. Nothing is added to the return.

*Two checks.* theta standard normal in 2D, Y = cos(a) theta_1 + sin(a) theta_2, no noise. If the last pay is theta_1^2, which no later act can change, then V = M_1^2 + P_11 and the two parts of term 4 cancel: the lesson is worth nothing. If it is max over d of 2 d theta_1 - d^2, then V = M_1^2, and term 4, -sin(2a), is the whole answer. So the bend in the mean alone misprices learning; what the held variance does to the value must come off.

### The same derivative from one real landing (Astra)

With S of full rank, take the landing that really came, e = Y - f(a), and u = 1/2 S. S^-1 e. Then

    F_a + (f. + u) . F_Y + (K. e + K u) . F_M - T. : F_P

has average exactly dJ. *Why:* moving every landing by f. + u turns the Gaussian for a into the Gaussian for a + da, since E[u e' + e u'] = S. ; M and P follow through the write. So one turn's own surprise carries the whole derivative, the worth of learning included. It needs no second derivatives and no landing that didn't happen. Checked on a two-number landing with a three-number belief and a made-up F (`bamdp/one_row_slope_check.py`).

**A steadier form** (referee, same average, for noise that doesn't depend on the act):

    F_a + [ f. + A. (M - m) ] . F_Y + [ P A.' S^-1 e ] . F_M - T. : F_P.

The landing part is now the body's slope in the act under the belief *after* the row, and no slope of S or K is needed. Where S gets small the first form's spread blows up (4.8 to 452 in the referee's test, against a steady 1.45). The lesson part can't be bounded in general: near an act that shows nothing, its true size grows as one over the noise. One row's reading is then about 1.2 to 1.5 times as noisy as it is large.

*What it needs.* The belief's forecast must be honest, in its variance and in how that variance changes with the act. The critic, belief, noise size and any scales must be those from before the act; teaching them this row afterwards, for the next turn, is fine. Using the row again later, with a critic that has learnt from it, is not. If S has lost rank, use a square factor L of constant rank and u = L. L^+ e. And it needs F_M and F_P: how the value answers to the belief's mean and variance. Nobody has yet learnt those in one life. Without them only the first two parts are left, and that is a different approximation in each form. In the steadier form F_Y is read after the write, so its landing part already holds the pull between landing and lesson: for Y = aθ, θ standard normal, F = YM, that part alone averages the whole derivative, 1, all of it from that pull (Astra).

## What it costs to act as if this turn taught nothing

Let V be the Bayes value, b the belief before the row, x' and b' the place and belief after it. Consider the agent that takes the act with the best E[ pay + V(x', b) | a ]. It expects the landing but prices it with its belief held still. It still writes every row. Put

    L(a) = E[ V(x', b') - V(x', b) | a ],

the worth of what the turn teaches. Then

    its loss <= the Bayes agent's loss + E sum_t (range of L over acts).

*Proof.* Q_b(a) = E[pay + V(x', b)] + L(a). The first part is largest at the agent's act, so its gap is at most the range of L. Sum the gaps over the life (`THEORY.md`, wrong prior, rough memory and imperfect rule). QED. No smoothness, bend or Gaussian belief is used.

**So leaving out the worth of learning is cheap where every act teaches about the same.** The bound is one-sided: it says when learning's worth can be left out, not where it is needed. Where a habit hides something, L differs by a fixed amount at every turn and the loss can grow like T. Ordinary acts can also differ enough to cost a steady share of the unavoidable loss, as in the pairs body below.

*Withdrawn* (the referee broke it): the first version took the agent that averages the *told* values and read the range of E[D(next) | a] as the worth of the lesson. The inequality is true, but that range also counts where the act takes the body. Example: each round stay safe for .5, or enter a new patch and guess its fair hidden sign for +1 or -1. No act teaches anything useful, yet the told average prefers entering, earns 0 and loses .5 a round for ever.

*It isn't always a fixed amount* (Astra; I had guessed it was). At birth fix pairs theta_t, eta_t ~ N(0, 1/t). Turn t shows Y = theta_t/sqrt(t) + a eta_t and theta_(t-1), and pays -(a - 1/sqrt(t))^2 - (b - sin theta_(t-1))^2. All is smooth and evenly bent, and every variance that matters falls like 1/t. Yet with u = sqrt(t) a, ignoring learning picks u = 1 while the best is near .68. That costs about .08/t each turn, log T in all, against an unavoidable loss of about .42/t a turn. The reading turns from one unknown to the other over acts only 1/sqrt(t) apart.

*Limits.* V here is the exact Bayes value. A critic learnt from its own life has errors that come on top.

## Judge the agent as it will go on learning, and nothing is left out (Astra; checked by hand)

Let pi be one fixed way of going on from any history: how it acts *and how it writes and uses what it sees*, the same in every body. Let Q^pi_theta(h, a) be the return in body theta of taking a after history h and then going on as pi. Then

    E_b Q^pi_theta(h, a) = Q^pi_b(h, a),   exactly.

Averaged over the belief, the plain value of a learning agent already holds all that its lesson will earn it. A term for being unsure is needed only beside the *told* agent's values, who has nothing to learn.

**Improving on it.** Let pi+ take the best act for Q^pi_b at every history, and let d = V*_b - V^pi_b >= 0 be what pi falls short of Bayes. Then pi+ is nowhere worse than pi, and at each turn

    Q*_b(a*) - Q*_b(a+)  <=  E[ d(next) | a* ] - E[ d(next) | a+ ].

At most T such passes reach the Bayes agent. A rule that can't be improved at *any* history is the Bayes agent. So its fixed point ignores no learning.

**Three ways this goes wrong.**
1. *Judging only along its own path.* In the hidden-flaw body the agent that rests, and would go on resting whatever it saw, finds every single other act a loss. On its own path it is its own best improvement, for ever. What frees it is a critic that knows what it would do *after* a row it has never had.
2. *Judging today's rule frozen.* If the continuation is today's rule with today's weights, held still whatever comes, a trial is priced as if it would change nothing. In that body it stays at rest. Price the same trial with the weights the row would leave, and it moves. No improvement guarantee holds for swapping one frozen rule for the next.
3. *One body, one life.* The average is over bodies. Lived returns come from one, and are paid only for the acts taken. A critic fitted to them is right neither about the average nor, by any guarantee, about acts not taken.

**What this asks of an agent.** The critic must be read at the place *and at the weights the row would leave*, as was agreed from the start. The belief can supply the average over this turn's landing (the one-landing slope above). What the critic says at weights never yet held has to be right by its form, since no lived row checks it.

## Can a critic of places and acts, with the known actor, stand in for a critic of weights? (Astra; checked by hand)

I hoped so, since weights change the return only through the acts they lead to. Half of that is right. Let w and w' be two memories fed the *same* later history, and Q^v the value, under one judging belief, of going on as v, whose memory is updated on the act taken. Then exactly

    J(w') - J(w) = sum over the paths of w' of [ Q^w(act of w') - Q^w(act of w) ]
                 = sum over the paths of w  of [ Q^w'(act of w') - Q^w'(act of w) ].

So either the old critic or the old paths may be used without error, but not both, except to first order for a small change. For that the change of the weights must be carried through every later write with the lived rows held fixed.

**But Q must see the memory.** A first act a = +-1 lands at x = theta a, with theta a fair sign; the last act d earns theta d. Both first acts lead to the same places equally often. At x = 1 the best last act is +1 after a = +1 and -1 after a = -1. No Q(place, act) can hold both, even fitted on every place and every act. What differs is what the agent knows, and the place doesn't show it.

So the known actor tells how the acts would change, and not what the changed acts are worth *given what was learnt*. The critic has to read place and memory, as the user's picture has it, and this adds something to be learnt. It can't be derived from the rest.

## When good single acts are enough

(Astra's theorem; independently refereed with the last paragraphs, repairs included. Full notes: `proofs/AstraContinuationReach.md`, `proofs/AstraCoupledInformation.md`, `proofs/AstraSharedBend.md`; check: `bamdp/reach_check.py`.)

The worry was that an agent can judge every single act rightly and still be stuck, because a better act pays only if later acts change as well. Here is how strong that link must be before it matters.

Let y be everything that decides the future: the place and what the agent holds in memory. Let m(y) = max over acts of Q^π(y,a) − Q^π(y,π(y)): what the best single act would add if the agent then went on as it does. Let M² be the expected sum of m along the agent's own life. Suppose

* Q^π bends down by at least κ in the act,
* √m changes by at most L per unit of y,
* changing the acts by some root mean square amount moves y, place and memory together, by at most G times that amount. If only places obey this, use the version with B below.

The bend and the act distances are taken along the best rule's life, not the agent's; the √m condition links the two lives. Time and the belief about the body are part of y.

Put α = L G √(2/κ). If α < 1/2,

    loss against Bayes ≤ M² / (1 − 2α).

Proof. Along the best rule's life let q = √m and j = √(max Q^π − Q^π(its act)). The bend gives |its act − π's act| ≤ √(2/κ)(q + j). So ‖q‖ ≤ M + α(‖q‖ + ‖j‖). By the performance difference identity the loss is ‖q‖² − ‖j‖². With s = ‖q‖ + ‖j‖ this is (2‖q‖ − s)s ≤ 2Ms − (1 − 2α)s² ≤ M²/(1 − 2α).

The 1/2 is sharp. Take x' = ρx + Da, a in [−1,1], pay κ[(δ + c max(x,0))a − a²/2] and the rule that always rests. Then α = cD/(1 − ρ). At δ = 1 − 2α the bound is approached per turn as the life grows long. Above 1/2 with δ = 0, no single act pays anywhere on the agent's own life, yet over a long life the loss grows in proportion to its length.

So an agent that judges single acts well along its own life is safe when acts move the places gently and the worth of a better act does not vary fast from place to place. Otherwise it is not.

**Only the laws of places matter, not the paths.** The proof compares E m on the two lives turn by turn. So G may be read as: the distance between the *distributions* of places at turn t (Wasserstein-2), summed in squares over turns, against the change of acts. Two paths of a body with foot strikes part by a factor of 1.4 to 1.6 a turn on HalfCheetah, which makes G useless when read along paths. The distributions may move more smoothly if the start or the body is spread out. On HalfCheetah the pay averaged over 4,000 starts does have a steady slope along one change of rule from 1% to 5% of the way; that is an average over starts, not one life, and no proof that G is small.

**Memory does not fade like a place does.** A held weight keeps whatever was written, so no contraction bounds the distance between two memories. Split y into place and memory. If √m changes by at most L_b per unit of memory and B² = L_b² Σ E|memory on one life − memory on the other|², the same proof gives loss ≤ (M + B)²/(1 − 2α). Two repairs by Astra: place and memory must be compared jointly at each turn, since each may be distributed alike on both lives while their pairing differs; and B stays bounded only if the squared distances have a finite sum. A distance falling like 1/√t gives log T. B can grow with every turn if the agent's life never shows something that changes what a better act is worth. That is where failing to learn enters this bound; the bound grows, the loss itself need not. This counts exact posterior means: a fitted memory adds its own error.

**The same term counted in information** (Astra). Let Z be what decides good acts, and let each memory hold its mean of Z given its own life. Put both lives on the same body and let H be the two histories together. Then the expected squared distance between the memories is at most twice the sum of what each life's uncertainty about Z would drop by if it were also shown the other life. Exact landings are fine. This prices the memories on one and the same body; matching places by a different pairing adds its own cost, for what one knows can sit in a different place. That cost is real even when places are distributed alike and nothing is unknown (`proofs/AstraContinuationReach.md`, a rotated circle). If each memory at turn t holds everything both lives had shown up to turn t − k, then the sum over the whole life is at most k E|Z − first guess|². So what costs is how long a piece of knowledge stays missing, not only how large it is.

**What a drifting rule shows without trying** (Astra, `proofs/AstraSharedBend.md`). One shared weight moves many acts at once. If the weights drift slowly beside the time the body needs to settle, the pay the agent receives anyway shows how the average pay bends along that drift, including the pull between earlier and later acts, which no single changed act can show. It needs a settled, repeating motion and a drift that keeps to one direction long enough. Writing every turn is not sufficient by itself, and it does not move an agent that rests exactly.

## When writing every turn has bounded loss

(Astra's theorem; independently refereed, repairs included. Full note: `proofs/AstraEveryTurn.md`; check: `bamdp/every_check.py`.)

The section above turns M², the sum of what the best single act would add on the agent's own life, into a loss against Bayes. This one bounds M² for a learner that writes after every row.

Let z be the actor's weights, u_t weights that would give the best act at turn t (the agent need not know them), m_t what that act would add, and g_t the read from the new row. The write is z ← z + g_t/V. Suppose

* **the read** points toward u_t by at least m_t on average, and its mean square is at most V m_t;
* **the bend**: the squared miss in the act is at most 2 m_t/κ;
* **what is seen**: over stretches of bounded length, the acts asked for on the agent's own life test every part of the error in the weights;
* **the target** moves by a finite sum of squares S² over the life.

Then M² ≤ V R², where R grows with the first distance |z − u| and with S and not with the length of life. With α < 1/2 and B as above, loss ≤ (√V R + B)²/(1 − 2α). If the target stands still, the third premise isn't needed.

*Why:* each write brings z nearer to u_t by at least m_t/V in squared distance. So what is lost on acts is paid out of a distance that only the movement of the target can refill.

The read may be wrong on many turns: only the sums over the life enter. Its total bias and its total noise beyond V m_t must be finite. A noise floor that stays costs a fixed amount every turn with a constant step. It costs log T with steps that shrink like 1/t, if the target is fixed and every row covers it.

**What this does not settle.** All the premises hold together on one small body whose law is known but for one number. On HalfCheetah none is shown. The hardest is the read: it must be right about the agent's own future, and its noise must vanish as the gain does. The reads tried so far from old rows did not rank changes of the rule. Best acts at their limits break the premise outright and need their own accounting. That is no corner case: in two TD7 lives on HalfCheetah (exploration noise included), 19 to 21% of single acts were beyond .99 of the limit at 40,000 to 50,000 rows and at least one was on 70 to 74% of turns; earlier in life more. These are the acts TD7 took, not the best ones. And a learner that counts its own later writes can look better act by act and still lose more over its life; α passes 1/2 there.

## How far to write when best acts sit at their limits

(Astra's proof; independently refereed, repairs included. Full note: `proofs/AstraBoxWrite.md`; checks: `bamdp/box_check.py`, `bamdp/avg_write.py`.)

The section above breaks when the best act is at a limit: the gain m is then in proportion to the miss, not to its square. The repair is a different write. Let v = Jz be the raw output, a = clip(v) the act issued, q the slope of Q at a, and K at least the bend of Q within the limits. Put D = clip(a + q/K) − a and, act by act,

    g = sign(D) √(2(q/K)D − D²),      z ← z + Jᵀg/b²,      b² at least ‖J‖².

*Why this size.* From a, q and K alone, the least gain that must be there is q·D − K|D|²/2, summed over acts. That is exactly K|g|²/2. So the weights move as far as the promised gain pays for, act by act, and not at all when no gain is promised. Requiring this of each act, with the sign of D, leaves only this write.

*What it gives.* For any concave Q with bend at most K, each write brings z nearer in squared distance by at least m/(K b²) to weights that ask for the best act with a margin past its limit. So Σ m ≤ K b² × (first distance + path length of the target)². Noise too small to turn the slope at a limit writes nothing.

*What it doesn't give.*

* K must be supplied. No finite set of rows bounds the bend between them. Twice too large keeps at least half the guarantee; half the true value can cycle for ever.
* Noise that stays can cost a fixed amount every turn.
* If no shared weights fit all places, a write from the last row alone jumps from one demand to the next. Averaging the writes over places, each read under the present rule, keeps the average of the promised gains and settles on a compromise.
* The target's path length counts, not its squares: a target that keeps drifting fast enough gives unbounded loss.
* The proof is for a raw output linear in the weights. In a network it needs the straight-line forecast of the raw output at the target to miss by little compared with the gain, and there are small examples where it gets stuck.

## A write with no rate and no bend

(Astra's proof; independently refereed, repairs included. Full notes: `proofs/AstraScaleFit.md`, `proofs/AstraTurningLimit.md`, `proofs/AstraFaceEvidence.md`; checks: `bamdp/sf_check.py`, `bamdp/scale_fit.py`, `bamdp/hold_face.py`.)

The write above needs K, which no set of rows can bound. This one needs neither K nor a rate. For each joint, look for weights w and one scale λ ≥ 0 that best explain all slopes read so far as

    slope read = λ × (act the weights want − act taken) = Jw − λa,

by plain least squares, and act by clip(Jw/λ). If the act is at a limit and the slope points further out, the row gets no vote.

*What it gives.* Take any fixed weights whose raw outputs stay within the limits at the places visited. Judge each place by the learner's own Q as it was then. What those weights would have added there, summed over the life, is at most the sum of leverage × slope² over twice the bend. With a bend bounded away from zero and a settled set of features this grows like log T. If one set of weights explains every slope exactly, there are at most d + 1 corrections per joint in the whole life. Scaling all pay changes no act. Noise inside the limits averages out.

*What it doesn't give.* It counts the places this learner visited. Other weights would have led elsewhere, and that part can be as large as the life: there is a body where the learner stands still, reads every slope exactly and loses half a unit a turn. It assumes fixed features and one fixed best set of weights. Slopes read under an older memory keep their vote; reading them again has an exact price, given in the note.

**A limit for every such writer.** Take any deterministic rule that leaves the weights alone when its acts are already best. Then there is a slowly moving problem on which its loss has no bound, though the movement has a finite sum of p-th powers for every p > 1. So for these rules the length of the target's path is what counts.

## One correction for old rows and for noisy acts

A value fitted by Bellman residuals on rows with noisy acts is biased even in a body without chance: the next place moves with the act's noise, so the regressor and the residual share it. Take b = act taken − act the current rule would take. The first-order corrected row

    r − ρ_a·b = average pay + h(s) − [h(s') − ∇h(s')·B b]

removes that bias to first order, by the same step that lets rows from older rules speak about the current one. What is left has one sign, not a random one: with slopes taken at the act that was issued it is +½ b'Kb, where K is the bend of pay plus next value in the act. So add it to the row as one more unknown, 21 numbers for six joints:

    r − ρ_a·b = average pay + h(s) − [h(s') − ∇h(s')·B b] + ½ b'Kb.

In a body where K is the same everywhere and pay and h are quadratic, this is exact at any size of b. Checked with the true slopes and pay noise .1 (`bamdp/corrected_no_double_sample.py`), relative error of h:

| act noise | raw row | first order | with the bend | error of the bend read |
|---|---|---|---|---|
| .1 | .0134 | .0037 | .0034 | 3% |
| .2 | .062 | .017 | .002 | 1% |
| .4 | .30 | .20 | .002 | .2% |

The fit then also reads K, which is the number the actor's write needs in place of a step size. On a real body K changes from place to place, so one K is an average and not a bound. None of this is tested with learnt slopes or on HalfCheetah yet.

**When the learnt body is wrong.** The act slope can be read from the same rows with no body model at all, by fitting average pay, h, the slope q(s) at the current mean act and the bend together: r = average pay + h(s) − h(s') + q(s)·b − ½ b'Kb (Astra). That needs many rows when b is small. The body gives the slope from few rows, but its errors never average out. So use the body's slope as the first guess and add a free correction D(s)·b to the row, with the size of D set by the likelihood of the rows. Relative error of the slope, median of 20 random small bodies, rows from an older rule, pay noise .1 (`bamdp/tied_free_slope.py`):

| rows, act noise | body error | no body | body only | body + correction, slopes at the act issued | body + correction, slopes at the current mean act |
|---|---|---|---|---|---|
| 300, .1 | none | .39 | .06 | .09 | .09 |
| 300, .1 | 30% | .39 | .36 | .29 | .27 |
| 1,000, .1 | none | .17 | .02 | .02 | .02 |
| 1,000, .1 | 30% | .17 | .40 | .15 | .14 |
| 10,000, .1 | 30% | .04 | .46 | .06 | .04 |
| 10,000, .3 | 30% | .010 | .43 | .041 | .010 |

Take the slopes at the current mean act m and its predicted landing ŝ, the same in the row as when the slope is read out (Astra):

    r − ρ_a(m)·b = average pay + h(s) − h(s') + ∇h(ŝ)·B b − ½ b'Kb + D(s)·b.

The bend now enters with a minus. In a linear body this is the no-body fit in other coordinates, so as the limit on D is lifted the answer becomes the no-body one, and a wrong landing prediction only makes D larger. With slopes at the issued act a leftover error stays however many rows there are.

The combined fit is close to the better of the two, or better than both, in the cases with a wrong body. With an exact body and 300 rows it gives up a little (.09 against .06). Nobody has to say how far to trust the body.

*What the rows must hold* (Astra). The average pay and h can be read only through what is left of their columns after the bend and correction columns are projected out. If D can fit each place separately and b is never zero there, D can absorb any error of h while the fit looks perfect. Rows at b = 0 that cover the places anchor h. Rows near the current rule need a size or smoothness limit on D. Rows from far-off rules can do if they share features and overlap. The likelihood gives no warning when a part of D lines up exactly with h. The features here can express the truth exactly; on a real body this isn't tested.

**What it costs to read the bend.** Its error falls as sd(e)/(σ²√n) for act noise σ, against sd(e)/(σ√n) for a slope. At σ = .1 and 3,000 rows it is only read well if the row's leftover error is small, far below 1 in units of pay.

## The same correction without expansions, and what replaced the joint fit

The bend and the free correction above are expansions of one question: what would this row have said had I acted as I would now? Asked directly, with the learnt body's mean one-step prediction (r̂, f̂) at the lived place, a the act issued and m the act of the current rule:

    average pay + h(s) = r + h(s') + [r̂(s,m) + h(f̂(s,m))] − [r̂(s,a) + h(f̂(s,a))].

With a right body and no chance in the landing this is exact for any body and any size of departure, and needs no likelihood ratios. The target is the frozen current rule's average pay and value. A wrong body enters only as the difference of its errors at two acts of one place, but the same slope error enters the slope that is read out, and more rows don't remove it.

Independently checked on 20 bodies with a nonlinear part, median relative error of the act slope at the current rule's places (`bamdp/arms_check.py`):

| rows, act noise, nonlinearity | body | raw rows | body only, first order + bend | with free correction | unexpanded |
|---|---|---|---|---|---|
| 1,000, .1, mild | fitted | .33 | .17 | .17 | .16 |
| 10,000, .1, mild | fitted | .21 | .07 | .07 | .07 |
| 10,000, .1, strong | true | .31 | .20 | .37 | .21 |
| 10,000, .1, strong, far older rule | fitted | .39 | .30 | 1.06 | .24 |
| 10,000, .1, strong, far older rule | can't express it | .60 | .60 | 1.00 | .67 |

So the free correction is dropped: the small linear bodies above flattered it. The unexpanded row fails when the features of h are wrong (.49 at 10,000 rows with one missing term, even with the true body) or when the body can't express the truth. The worst tenth of the strong cases have errors of .65 to .99.

**Which residual to minimise.** Least squares on this row is biased again if the landing has chance in it or the body is wrong, because h(s') is then a noisy regressor. Weighting the residual by the gradient of h(s) − h(f̂(s,m)) instead cures the first case (.21 to .08) and costs nothing when there is no chance. That held for a value linear in fixed features. With a network trained by gradient steps on HalfCheetah it failed; see the next section.

**The write.** Don't write a + q/K place by place. Even with the true slope and bend it lost heavily in strongly nonlinear bodies, since the quadratic doesn't hold over so long a step. The row gives a whole curve r̂(s,a) + h(f̂(s,a)); a move can be judged on that, among acts the rows have covered. That is advice, not a tested rule.

## The first neural build on HalfCheetah

Body, value and actor are networks written every turn from the whole life, by the unexpanded row, with average pay and no discount. One life of 20 episodes of 1,000 turns, seed 1. Act noise .1, learning rates and update counts are set by hand.

| | first 5 episodes | mean of the last 10 | last | total |
|---|---|---|---|---|
| A: 2 body, 1 value, 1 actor update a turn | 3,083 | 1,549 | 2,324 | 20,680 |
| B: 8, 4, 4 | 4,804 | 2,065 | 3,375 | 24,645 |
| C: A with the instruments | −2,124 | −326 | −341 | −7,493 |
| earlier agent, discount .99 | −154 | 2,023 | 2,733 | 22,258 |
| earlier agent, average pay | 211 | 1,019 | 734 | 11,877 |

One seed each, so small gaps mean little.

**Where the pay goes.** Bad episodes are the ones spent on the back. Run B lay on its back for 47 to 99% of episodes 5 to 10. About nine tenths of the spread of h over lived places is the gap between lying on the back and being upright, except at the end of B (.70). At episode 5 of B that gap was about 550 turns' worth of pay and the value was far off on the next 1,000 rows (rms 32). It came back down once the agent learnt to get up. Check: `bamdp/hc_fallen_value.py`.

**An identity that shows when the agent fools itself.** For any h and any rule walked over a long path, h(landing) − h(place) sums to almost nothing, so

    true average pay of the rule − rho = average, over the places that rule really walks, of [ pay + h(landing) − h(place) − rho ].

The right side is the miss of the value row on the rule's own path. An agent whose rows fit perfectly can still be wrong, and by just the size of its misses on the places it goes to next.

**Why C failed.** Its rows fit almost perfectly (rms .04) with rho = .36, while the rule really earned −.32. The body was not at fault: at lived places the curve and the simulator's true landings agree on average to within .005. Put the true landings into the row and the average is .38 for the act m, −.09 for m with noise .1, and −.34 for the acts issued. So h was high at the landings of the noise-free act, and the agent never makes that act, so no row ever corrected it. The actor climbs toward the same landings. In A and B the same drop is .14 to .16 at the end of life, so there it is a small part of what is wrong. Checks: `bamdp/hc_unlived.py`, `bamdp/hc_optimism.py`.

**What follows.** The row should ask what the act really played would have earned, noise included, in the value and in the actor. Then rho is the pay the agent does get, and the landings it credits are of the kind it visits. That is the same objective stated for the rule that acts. It doesn't deal with new places reached when the rule changes, nor with the long spells on the back.

**Scoring the act that is played (v2).** Same as B, with the noise inside the value row and the actor. Total 18,621, mean of the last 10 1,079, last 1,536, one episode mostly on its back. So it fell less and also ran more slowly. rho stayed .4 to .9 above real pay outside the bad episode, so the correction didn't close that gap; the prediction that it would narrow, with the return hardly changed, was wrong on both counts. One seed: it doesn't show that v2 is worse.

**The limit of the act is part of the body.** On its back at episode 5 of B, 94% of the joint commands were beyond .95. The tanh at the end of the actor passed on only 3% of the slope there, against 63% upright, and the back's share of the actor's step was lost among the upright rows (cosine .10 with the whole step). Taking the tanh out of the way doesn't suffice by itself: with the nets frozen, moving the act straight up the learnt curve got it up in at most 3 of 32 starts, while the curve promised 62 a turn (`bamdp/hc_act_here.py`). The curve is wrong there too.

**The box in place of the tanh (v3).** v2 with the act clipped to its limits and the outward part of the slope blocked there. Total 29,217, mean of the last 10 2,366, last 2,431: the best total so far, one seed. On the back 18 to 29% of the commands now sat at a limit and the issued acts varied widely. It still took about five episodes (4 to 9) to learn to get up, as in B. So the tanh was in the way, but it isn't why getting up takes so long.

**How good are the agent's slopes?** One small write along its own slopes (.05 rms in the act), judged by 250 real turns from 96 lived places, at six checkpoints of A and B (`bamdp/hc_where_slopes.py`). Half the difference in return between the write and its opposite:

| slopes taken from | A 5 | A 10 | A 19 | B 5 | B 10 | B 19 |
|---|---|---|---|---|---|---|
| whole life | −14 | −8 | 114 | −.7 | −19 | −4 |
| last 1,000 places | −2 | 7 | 131 | −2.6 | 12 | −55 |
| last 200 places | −.6 | 24 | 103 | −4.4 | 33 | −12 |
| typical size of a random write | 12 | 12 | 71 | 4 | 17 | 21 |

Sampling errors are 3 to 13, less in B 5. So a single write is hardly better than chance, wherever the slopes come from; the agent improves by making very many. Recent places did better at episode 10 in both runs, when the agent was learning to get up, and not reliably elsewhere.

**Which places count, read from the value equations** (Astra). Let ψ_i = [1, features of h at place i], and D_i the coefficients of (rho, h weights) in row i. With A the mean of ψ_i D_iᵀ and Aᵀλ = the unit vector of rho, the slope of the fitted rho in the actor's weights is exactly the sum of w_i times the act slope of row i, where w_i = λᵀψ_i / n. The w_i sum to 1 and may be negative. It holds where the value equations are solved, for weights of h that enter linearly. On eight checkpoints of A and B it put 19 to 60% of the weight on the last 1,000 rows from episode 10 on, against 5 to 9% of the rows, without being told which are recent. Early on it rests on few rows (as few as 80 to 100 in effect). The real gain of one write was better than with equal weights in five cases of eight, which decides nothing (`bamdp/hc_adjoint.py`). It hasn't been used in a life.

**Learning the slope of h from the derivative of the row.** Differentiating rho + h(s) = r̂(s,m) + h(f̂(s,m)) in s gives an equation for the slope of h alone, without rho and with as many rows as the place has numbers. A network was fitted to it at the lived places with the body and actor frozen (`bamdp/hc_costate.py`). At A 19 it beat the slope of h (196 against 134, and 144 against 114). At the other five it made no reliable difference or was worse, and in A 5, A 10 and B 5 it grew without settling. The learnt body stretches some direction by a factor of 4 to 9 in one turn, and nothing in the derivative row alone holds the size down. It isn't used.

## What pricing each act at the actual history guarantees

(Astra's proof, independently refereed: `proofs/AstraPriceAtHistory.md`, `bamdp/BamdpAstraPrice.lean`.) Fix a rule m to compare with. At each turn price an act by the pay it is expected to bring, m being followed afterwards, less what m would bring from here, given everything seen. If every chosen act has a price of at least 0, the whole life earns at least as much as m on average over the prior. Errors in the prices cost at most their sum. This is the performance-difference identity averaged over the prior. It isn't nearness to the best agent, and single lives can still lose.

**A shared rule rewritten every turn.** Our actor isn't compared with a fixed m: it replaces its own rule. Then each replacement adds a term D, the expected remaining pay of the new rule less that of the old, at the same place and with the same knowledge. D can have either sign, even with perfect knowledge and tiny writes, because one weight serves many places. In 4,000 random smooth bodies with exact slopes, one shared write lowered the whole return this often (`bamdp/shared_rewrite_check.py`):

| slopes taken from | linear rule, small write | large | local features, small | large |
|---|---|---|---|---|
| this row only | 19% | 28% | 15% | 22% |
| the path of an older rule | 9% | 18% | 11% | 16% |
| the current rule's whole coming path | .1% | 13% | 1% | 10% |

The mean change was above 0 in every cell. Our actor takes its slopes from the whole life, which is nearest the second row. The percentages belong to those random bodies, not to HalfCheetah.

