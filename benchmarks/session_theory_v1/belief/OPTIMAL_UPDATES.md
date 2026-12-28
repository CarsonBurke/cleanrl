# What an optimal agent's updates are

A learning rate appears nowhere in the Bayes-adaptive equation

    V_n(s, b) = max_a E[ r + V_{n−1}(s', b'(s, a, r, s')) ].

Only the act is chosen. Everything our agents set by a rate is determined there by something else.

| what moves | in the optimal agent | in agents v1 to v6 |
|---|---|---|
| belief about the body | b' is Bayes' rule. For a model linear in its weights with Gaussian weights and Gaussian noise independent of them given the past (without Gaussianity this is only the best linear estimate): weight change = P φ / (s² + φᵀPφ) × miss, with P the uncertainty left in the weights and s² the row noise. Each row counts once. | Adam at 1e-3, 8 batches of 256 old rows a turn, weight decay 1e-4 |
| worth of places | the solution of the equation for the present belief; nothing to tune, only solved more or less fully | Adam at 3e-4, 4 batches a turn |
| average pay | part of the same solution | its own rate, 3e-3 |
| rule | the act where the worth is highest. When a row changes the worth, that act moves by K⁻¹ × (change in the slope), K the bend of the worth in the act, up to a box face | Adam at 3e-4, 4 batches a turn, gradient clipped at .5 |
| act variation | whatever the worth of the next memory makes worthwhile | noise of .1 |

The formula for the rule is the first-order change of a maximum at an interior point with K > 0. For large changes, or several separated good acts, the act must be found again.

## What the rates were standing in for

**In the body, a prior.** For squared error and a model linear in its weights, start at zero and follow the gradient for a time t. Along a direction in which the rows have total strength λ, that learns the fraction 1 − exp(−tλ) of what the rows say. Bayes learns λ/(λ + s²/v), v the prior variance. With t = v/s² the first is never below the second and at most 1.30 times it, for every λ. So rate × number of steps is a prior variance over row noise, set without saying so. (A known result on early stopping and ridge. For Adam on a net it is only an analogy.)

**In the rule, distrust of the worth.** If the worth were right, going straight to the best act would be best. In v5 a faster actor did worse (124,190 against 305,091 over a life). A small rate limits how far the rule runs on errors. The optimal agent needs no such limit. The part of its move that uses what it knows is already shrunk where the slope is uncertain. The part that serves learning can grow with uncertainty, so the whole move need not shrink (Astra).

**In the worth, a compromise with a moving target.** The rate decides how late it follows.

## What our proofs had said, and what we did

The update by uncertainty was in our results for the belief from early on, and the write for the rule is in `proofs/AstraBoxWrite.md`. The agents kept Adam with hand-set rates. That was a gap between the proofs and the build.

## Limits

- Bayes' update is optimal for the right family of bodies. Exact writes in the last layer alone made slopes worse (`WHAT_TEACHES_THE_SLOPES.md`), and solving the value head exactly gave no better direction (`WHY_IT_STALLS.md`). Exact updating of too small a memory is not optimal updating.
- For a memory too small to hold the posterior, Bayes no longer fixes the write. The best write is then the one after which the rest of the life pays most. That is a choice, and the only place where a write is chosen.
- Removing the rates does not supply the missing worth of memory (`WHAT_IS_MISSING.md`). It does supply what that needs: P says what a row is about to teach.

## What a coarse uncertainty costs

(Astra. Algebra checked by hand; `bamdp/coarse_gain.py` finds no violation in 20,000 random cases.) Unknown θ and row noise are Gaussian and independent of each other, the wanted act is Bθ, the loss is ½|a − Bθ|² in a metric H, and the acts do not change what is read. Replace the prior covariance P once, at birth, by any P̃ with l P ≤ P̃ ≤ u P and l ≤ 1 ≤ u, for example one factor per layer, and write every row with the gain P̃ implies. The extra loss of a decision is then at most

    (u − l)² / (4 l u) × the loss that even exact Bayes has there.

The number of weights and of rows enters only through l and u. Nothing shows that one factor per layer keeps u/l bounded as a net or its tape grows. A factor of 2 either way costs at most 56% more than Bayes' own loss, a factor of 10 at most 24.5 times it.

It does not yet cover our case. Refactoring the uncertainty after each row is a new approximation every time, and in a life the acts do decide what is read. When they do, the ratio to Bayes' loss has no bound that depends on l and u alone (refereed), though the expected extra loss is still at most that factor × the number of readings × the loss before any row was read.

## What follows for a network

Keep, beside the weights, how uncertain each direction of them still is, and write every row once with the resulting gain. The whole net has to take part, not the last layer. A full P for some 10⁵ weights is out of reach. A factored one per layer costs about as much as a few passes. That would replace 8 × 256 replayed rows a turn by one, so it bears on speed as well.

**First attempt: it failed** (Neon, `bamdp/one_pass_kekf_body.py`, job 49213; conditions for dropping it were fixed before the run). One write per row through all layers, one uncertainty factor pair per layer, row noise read from the net's own misses, on v4's recorded life of 100,000 rows, against v4's replayed Adam body on the same rows.

| | one pass | replayed | bar for dropping |
|---|---|---|---|
| miss on the next row, second half of life | .329 | .075 | more than 1.5 times |
| cosine of pay slope with the simulator, episodes 10 / 19 / 29 / 39 / 49 | .18 / .26 / .28 / .26 / .23 | .57 / .63 / .69 / .83 / .81 | .15 lower at three |
| squared miss over stated variance (honest: 1) | .26 | – | outside .3 to 3 |
| time a row (uncompiled for the one pass) | 2,510 us | 1,666 us | – |

All three bars are crossed, so this version is dropped. It does not refute updating by uncertainty. The body is deterministic, so its true row noise is near zero, and yet the net settled on a noise of .25 to .45 in units of the rows' own spread. It may be booking its own model error as noise, which lowers the gain, which keeps the error. That is a guess, not tested. What is shown is that a factor pair per layer with noise read from misses is not a usable stand-in for the full belief here.

So the claim "an optimal agent has no learning rates" stands as theory, and we have no cheap net that lives up to it.

## If the rule can be rewritten freely each turn, its old weights are only a store for work already done

(Astra; refereed.) Let each turn set the actor's weights to any v, act by π(z; v), and set them anew next turn. Going backwards from the last turn, the most that can still be earned depends on z = (place, belief) and **not on the old weights**. So, if the write is free, every turn can reach the same acts and working out has no limit:

- **There is no best update of the actor apart from the best act now.** A write is worth Q(z, π(z; v)), nothing more. Its bend is that of this one act seen through the weights, at most 6 directions here where the slope in the act is zero, and nothing is summed over places still to come. The lead expected such a sum. It belongs to another case, below.
- The actor's weights are not part of the state. The body's weights and their uncertainty are.
- A limit on the act, or a net whose act no longer moves with its weights there, still costs.

**If a write must last,** because later turns cannot redo it or can only do so by a set rule, later turns do enter. Let the pay of the whole life be J0 + f'd − d'Kd/2 in the present write d₀ and later ones d_F. A write that is never revised uses its own bend K₀₀. With later writes free to make up for it, the best present one is

    d₀ = K_eff⁻¹ f_eff,   K_eff = K₀₀ − K₀F K_FF⁻¹ K_F0,   f_eff = f₀ − K₀F K_FF⁻¹ f_F.

K_FF must bend the right way. If later writes follow a set rule d_F = Bd₀ instead, K = K₀₀ + K₀F B + B'K_F0 + B'K_FF B and f = f₀ + B'f_F. If they answer to news, read d_F as rules.

K⁻¹ × the *change* in slope, as above, supposes the old slope was already zero and the surface quadratic.

**One slope never tells the size of the step.** For Q = ua − ka²/2 at a = 0 the slope is u for every k and the best move u/k. So the step has to come from Q, or its slope, *as a function of the act*. For an actor whose worth is right, a learning rate stands in for a bend nobody looked at. In our agents it also stands in for doubt about the slope: with a noisy slope the best step is smaller than u/k.

**For a write that lasts, near the best rule, the sum over later places is right after all** (Astra; refereed). Let the rule be the best one at every state the *changed* walk can meet, worth be smooth, and d any small smooth change of its weights and later writes. With R_i d the change this makes to act i at the *same* state, counting how much of it survives later writes, and K_i the bend of the best worth in that act, the loss is to second order

    ½ E Σ |R_i d|² in the measure K_i.

*Why.* The loss is the sum of the gaps in worth along the changed life. Each gap is 0 with slope 0 before the change, so that the change also moves the walk enters only at third order. ∎ Only acts that no later write can put right are charged. Away from the best rule, or with an act pushed into a limit, this need not hold. Being best only at the places met is not enough: let a cost a²/2 and move the place to a, then −(c − place)²/2 be paid. With c = 0 kept, shifting a by d loses d², twice what the sum says.

## What a noisy critic does to the best write

(Astra; refereed.) Let the actor's settings w earn bᵀw − ½wᵀKw, where w either changes nothing about what will be seen or chosen later, or the worth already includes all of that. The critic reports the slope l̂ = b − Kw + error.

- **The best write is a jump to the best act of the mean worth**, E[K] w* = E[b] given the rows, inside the limits. This is not the mean of each possible world's best act. Staying at w loses ½|w − w*|² measured with E[K], plus a term where a limit holds.
- **The actor needs no smoothing beyond the belief about b.** If K is known and the critic's errors do not depend on the writes, the reports y = l̂ + Kw carry all the critic says. With a joint Gaussian law for b and the critic's errors over time, the best guess of b is the regression of b on all past reports. It follows what really moved and discounts errors that persist. A learning rate and an average are both crude forms of it.
- **Without a law for the errors, the critic's reports alone cannot say which part is error.** Let one slowly wandering report y be exactly right in one world and all error in another. Every actor sees the same and wanders the same, yet the best writes are to follow y or never to move. For an actor that stays at w = 0 even the pay agrees. Only pay from acts that differ tells the two apart. Two critics that share a bias agree with each other, so agreement proves little.
- Fitting the same tape again brings no new evidence about the body. Where two fits of one tape disagree, the disagreement is unfinished computing or the rule's prior, not news.
- **What a constant rate costs.** Along one direction with bend k, let each report be the best act plus a fixed bias c and noise of variance σ² with autocorrelation ρ_j, and let the write take a share λ of the gap, r = 1 − λ. The settled mean squared miss is c² + σ² [λ/(2−λ)] [1 + 2Σ_{j≥1} r^j ρ_j], and if the best act itself drifts independently by variance D a turn, r²D/(1−r²) more. The loss a turn is k/2 times this. Errors that persist for long are hardly averaged out by a small λ.
- *Scale on HalfCheetah* (job 49294, six agents pooled, own critic's direction): pay moves by about 2.4d − 21.5d² a turn for an act change d. It peaks at d ≈ .055 with +.066 a turn. This describes six frozen agents, and is no step size to install. If all the .20 to .25 that five of the lives moved in ten episodes were wander with nothing in common over that lag, it would cost about .3 to .7 a turn, reading the bend as 13 (random directions) to 21.5 (the critic's own) and carrying it past the largest size run, .10. The sixth life moved .37, and no bend was seen there. How much of it is wander is not yet measured.
- **Later rows can judge two writes against each other.** Fix two candidate writes d₁, d₂ first. If later rows give a slope g̃ and bend K̃ that are right on average for this way and these places, then (d₁ − d₂)ᵀ[g̃ − K̃(d₁ + d₂)/2] is on average exactly the advantage of d₁ (quadratic worth). One such reading is right on average without knowing its noise; how far to trust its sign still depends on that noise. Splitting one tape in time does not by itself make the reading right: the places and the way have changed.
- **When the reports' own correlation does name the error.** Suppose the best act x takes independent Gaussian steps of variance D, and the error obeys e_t = ρe_{t−1} + fresh noise of variance R. Then y_t − ρy_{t−1} is a clean reading of (1−ρ)x_{t−1} + step, and the best write moves the old guess m (variance P) by the share [(1−ρ)P + D]/[(1−ρ)²P + D + R] of the surprise. This share can exceed 1. The autocovariances of y's changes give ρ, D and R. This needs |ρ| < 1, R > 0, and steps of x independent of the error's fresh noise. Near ρ = 1 the two can hardly be told apart. A lasting bias or a critic that changes how it errs breaks it.
- **Predictable reversals prove waste.** A right mean belief moves only by surprises: nothing known now can tell which way it moves next. Write each report as y_i = l̂_i + Kw_i, for a worth that stands still. For any directions d_i chosen from the reports so far (none before the first or after the last), let B be the mean of Σ d_iᵀ(y_{i+1} − y_i). The summed loss from taking the reported best acts instead of the believed ones is at least B² / (2E Σ |d_{i−1} − d_i|²_K). So if the critic's best act tends to turn back on itself, that alone is a loss, with no second critic and no outside judge. K must be the true bend, or the actor's own movement shows up as a foreseen change of y. Lasting bias passes this test. If the worth itself drifts, its foreseen drift has to be taken out of B first. It is a statement about averages, not a significance test on one life.
- **Paying first steps need not be followed by more.** Let the worth stand still and each round jump to its critic's best act, the critic's error e_i being steady noise with lag covariances C_j. After the first round the acts all have the same law, so later rounds gain **nothing** on average, yet each promises tr K⁻¹(C₀ − C₁), all of it false. It holds even if two fits of one tape agree perfectly. It assumes K is right and the errors do not react to the acts. The error shows itself late: price the *same* old move again with the critic h rounds on, and the promise shrinks on average by tr K⁻¹(C₀ − C₁ − C_h + C_{h+1}), for errors that fade by ρ a round 1 − ρ^h of the whole. A right mean belief about a fixed worth would withdraw nothing on average at any lag, even for moves it chose itself.
- **Overrating is not the price of doubt as such.** The chosen move's mean promise misses by d·(fitted slope − mean slope given the rows). For a right mean this is 0. For a plain fit with sampling noise R and a full jump it is tr K⁻¹R on average over fresh fits, for a share λ of the jump λ times that. Knowing the variance of the belief fixes neither its size nor its sign.
- **Moves should shrink by as much as promises have failed** (no limits binding). For full jumps under a known bend, the best common multiplier for the next jumps of the same kind is ½ + ½ (mean true gain / mean promise): 1 when promises are kept, ½ when nothing comes, 0 when each promise turns into an equal loss, and no such move beyond that. This comes from the pay itself, with no rate chosen. Two cautions. It is right for the present distribution of decisions, which changing the write also changes. And the critic's reports alone cannot supply the true gain; only pay from acts that differ can.
- **Promise and gain part in four exact places.** With T the slope-and-bend estimate of the critic's own contrast Â, A the true contrast of the new way against the old one's continuation, L the replayed places, O the old walk and N the new: promise − gain = L(T − Â) + L(Â − A) + (L − O)A + (O − N)A. In words: too long a step for the curve, a wrong critic, stale places, and the step's own effect on where the walk goes. L, O and N are totals over the turns of one life, and replayed places must carry the same total weight. Judging the *present* way is not among them: with the new walk's places it is exact.
- **One account for a whole run of writes.** Let F(w) be the pay of way w on common starts, and C_i(w) the estimate, after round i, of F(w) − F(w₀). The writes go w₀, w₁, …, w_n, each promising C_i(w_{i+1}) − C_i(w_i). Then exactly

      sum of promises − true gain = Σ_j [C_{j−1}(w_j) − C_j(w_j)] + [C_n(w_n) − (F(w_n) − F(w₀))].

  First the promises taken back on the way, then the error still standing at the end. Only the present way and the first one have to be priced each round. For a right mean belief every term is 0 on average, and with a fixed quadratic worth of known bend and all ways within R of the first, the mean square of the whole is at most R² tr P₀, P₀ being the prior covariance of the slope, **however many writes were made** (every estimate gives C_i(w₀) = 0). So under its own prior the chance that such a learner's shortfall exceeds c after any given number of writes is at most R² tr P₀/c². A shortfall that grows without end speaks against the prior, the known bend, the standing worth or the arithmetic; it does not say which.
- **A life can check this on itself, with nothing run twice.** For a life made of fresh episodes j = 0..n, log the pay R_j and the gain p_i claimed for each move between episodes. Fit a line through (claims added up so far) − R_j against j. Its slope is a weighted mean of claimed minus true gains, the weights 6(i+1)(n−i)/[n(n+1)(n+2)] all positive, plus chance of variance at most 12σ²/[n(n+1)(n+2)], σ bounding the spread of one episode's pay: .095σ at 10 moves, .0035σ at 99. The claim must be for the pay of the next whole episode, with the writes made inside it, minus that of the last. Then writes within the episode do no harm. An honest claim for a frozen way instead adds −Σ u_i(h_{i+1} − h_i), u the weights above and h_j what learning inside episode j adds: nothing if that is steady, a false overrating if it fades. A claim of worth over the rest of life fails whenever the learner pays now to learn. An honest learner can still fail in one short life: its slope also carries what it had not yet learnt, so its spread can be several times the chance above. In a long life its slope goes to zero, except on bodies its prior rules out.
- *How sure is that slope?* Log after each episode both the pay b_i now ascribed to it and the pay c_i expected of the next, p_i = c_i − b_i. With u the weights above and u_{−1} = u_n = 0, put ξ_j = u_j(R_j − b_j) − u_{j−1}(R_j − c_{j−1}). The ξ_j add up to the slope's miss. If the claims are right mean beliefs they have mean 0 given the tape before episode j and are uncorrelated, so Σ ξ_j² estimates the squared error of the slope without bias, from the same life, and is never negative. It includes what the learner had not yet learnt, which the chance figure above leaves out.

## A critic that learns from its own predictions credits the wrong thing

(Astra; the example, the closed forms and the batch identity checked by hand and by number; refereed.)

One state, pay r + b·a − k a²/2, with r and b independent, mean 0, variances A and B. The way p is fixed before any row is seen. All lived acts are 0, so the rows show r and **nothing** about b. The critic has exactly the right family, and its steps use exactly the right prior spread.

- **The usual step (move Q at the row, hold the target still) learns something false.** It ends with no miss left on its own rows, r̂ = r, and with b̂ = γpB r/A. So it overrates p against 0 by γp²B r/A. For r > 0 either sign of p looks better than it is, and if γB r/A > k the slope at p even points further out, where the right one points back. This is for steps scaled by the belief's true spread. With another scale the error can vanish or change sign, and then the second form below is wrong too. How often a held target is copied makes no difference to where a converging fit ends.
- **Why.** Q(0) contains γ times the worth of p, so raising Q(0) also raises b̂. The target contains the same share, and in the right belief the two cancel exactly: r = Q(0) − γQ(p), and Cov(b, r) = 0. The usual step uses the first half only.
- For r < 0 the error has the other sign. So this alone does not say that critics flatter: averaged over bodies the error is 0 for a way fixed beforehand.
- **An actor that climbs this critic makes the error flattering on average** (Astra; checked by hand and by number). Fit once at a fixed p₀, removing a share λ of the miss. The fitted slope at 0 is then s = γBλp₀r/A, normal with variance S. The critic's best act in [−1, 1] is p₁ = clip(s/k), and it is overrated, against 0 or against p₀, by on average (S/k)·Pr(|N(0,S)| < k), always above 0.
  - *Refitting need not cure it.* Keep the weights and refit at p₁: the mean overclaim against 0 is unchanged, and against p₀ it is λ times the first. At λ = 1 no miss is left, so every further fit leaves it standing. Starting the fit again from zero at the new p₁ gives mean error 0 against 0 just after that fit; climbing once more brings it back.
  - *It is the climbing of one fitted critic that does it.* Separate fits from zero for +p and −p err by the same amount, so choosing between those two is fair. From p₀ = 0 it never starts.
  - The right belief's write has b̂ = 0 throughout, so its climbing actor overrates nothing here.

**In general.** Take the way as fixed. Let x and y be the critic's gradients at the row and at the target, v = x − γy, d the gradient of a contrast between acts, C the metric of the steps. Per unit of miss removed, the contrast first moves by

    d'Cx / v'Cx   for the usual step,      d'Cv / v'Cv   for the right write when C is the belief's covariance.

The second is exact for a critic linear in its weights, a Gaussian belief with C its *present* spread, sure landing, a true worth inside the family, and the mean over the next act taken exactly. The gap between the two is γ·Cov(d·w, y·w | v·w)/(v'Cx), w the weights: the usual step is right exactly when, once the row is known, the contrast says nothing more about the next place's worth.

If v'Cx ≤ 0 the usual step does not reduce the miss at all. Over a batch, e_n = (I − ηVCX')ⁿ e₀, and the contrast has moved by η d'CX' Σ_{i<n} (I − ηVCX')^i e₀. Where both fit the rows exactly, they differ only in directions the rows' own misses cannot see. **No check of that miss on the same rows under the same way will find the error.** Rows at other acts, a changed way, or enough rows to fix every weight can.

Limits:
- With chance in the landing, the second form is not a licence to descend the squared miss seen: the landing then also changes v, and the write needs the real likelihood. With sure physics, and the mean over the next act taken properly, the squared miss is no longer biased. The landing seen is still evidence about the body, and this equation leaves it out: let act 0 land at L or R, both worth 0, and act 1 pay +1 if act 0 lands at L and −1 if not. The row reads 0 = 0 and nothing is written, yet seeing L moves Q(1) from 0 to 1.
- Unless C describes the uncertainty, the second ratio is only a comparison, not the right answer.
- When the way changes, v changes for every old row. A belief about the body carries over; weights of one way's worth do not mean the same for the next (lead).

A related, simpler case: a critic Q(a) = (1 + ca)w with a wrong link c between acts, act 0 alone lived. It moves as w⁺ = r + γ(1+cp)w, so it settles on a false contrast cp·r/(1−g), g = γ(1+cp): 8.3 turns' pay at γ = .99, cp = .009, and no settling at all for g ≥ 1. Two questions, then: is the prior right, and is the write right? Here the prior is wrong, so an honest write on this family errs too. In the first example only the write is wrong.

*Known before (from memory, not looked up):* the biased squared miss and the residual gradient, Baird 1995; the write on x − γy, Gaussian-process TD (Engel and others 2003, 2005) and Kalman TD (Geist, Pietquin 2010); overrating by choosing, Thrun and Schwartz 1993, van Hasselt 2010.

**An actor can be pushed out whichever way it first leans** (Astra; refereed). Two turns, X = ±1 with equal chance. The first act a costs k a²/2 and leaves X alone; the last act b pays X·b. One setting p gives both acts. The critic of the last turn is exact, so this is slow regression on tangled rows and not learning from its own predictions. The first one is −k a²/2 + uX + va, and the truth is u = p, v = 0. On the old rows X and a have variance 1 and correlation ρ. Fitted from zero with p held still, the usual step gives

    v_n = (p/2) [(1 − η(1−ρ))ⁿ − (1 − η(1+ρ))ⁿ].

- For ρ > 0 and η ≤ 1/(1+ρ) this has the sign of p, so **either sign of p is favoured, on the same rows**. The worth of the place leaks into a liking for the act that went with it.
- For ρ < 1 it goes away, but only after about 1/[η(1−ρ)] fits. While p keeps moving, the leak keeps being renewed. At ρ = 1 it stays, v = p/2, with no miss left. For 0 < k < ½ the actor's slope at p is then (½ − k)p, outward to the limit, where the true one is −kp.
- An honest belief that holds u and v independent and equally uncertain beforehand splits them equally too when ρ = 1. So this is a fault of what was assumed, or of rows in which place and act never part. Knowing that a does not touch X, or rows where they do part, removes it.
- *What it suggests for our agents (lead, not measured):* acts stray little from what the place calls for, so on the tape act and place go closely together. That is the slow direction of this example.

**The two together can run away even when neither would alone** (Astra; refereed). Same body, 0 < ρ < 1, so every fixed p is learnt exactly in the end. Now let the actor always be the critic's exact best shared setting, p = v/k. Each critic step is then

    (u, v)⁺ = (I + ηD)(u, v),   D = [−1, 1/k − ρ; −ρ, ρ/k − 1],   tr D = ρ/k − 2,  det D = 1 − ρ².

For 0 < k < ρ/2 both eigenvalues of D have positive real part, so any small error grows until a limit stops it, **for every step size η > 0**, while the true pay −kp²/2 falls. A slower critic does not help. With ρ = .8, k = .25 the growth rate is .6.

**An exact fit to all the rows settles it, with the same greedy actor** (lead; refereed). Scale the step by the inverse of the rows' own spread, G⁻¹ with G = [1, ρ; ρ, 1]. Then D becomes [−1, 1/k; 0, −1]: v shrinks by 1 − η each step whatever p does, stable for every 0 < η < 2. It holds for any target that depends on the place alone, so the last critic may still be learning. This is the belief's own write only for exact targets, or in the limit of a flat prior or many rows. The runaway came from learning "place, not act" more slowly than the actor moved. Remarks:
- A slower *actor* also settles it (here for one that moves a share of the way to the critic's best act, the edge being near a quarter of the critic's rate), but that is a rate to choose, and an exact fit needs none.
- "Jump to the best act of the mean worth" is optimal for an honest belief. For a critic still partly fitted, the same jump can be what drives it away. Scaling each weight on its own, as Adam does, does not undo a correlation between weights.
- At ρ = 1 the rows cannot part place from act and no write helps; only a better assumption or other rows do.
- **This needs the fit to be exact.** With a centred prior of variance τ² on u and v alike, noise s², N rows and δ = s²/(Nτ²), the fitted leak is v/p = ρδ/[(1+δ)² − ρ²]. It is small when δ ≪ 1 − ρ, but close to ½ when 1 − ρ ≪ δ ≪ 1. If it exceeds k, the greedy actor still amplifies it (Astra; checked by hand).

**When the way changes, the old worth can be carried over instead of learnt again** (Astra; refereed). For one body let P_p be the law from one place-and-act to the next under way p, and G_p = (I − γP_p)⁻¹, a finite sum if time is in the state. Then Q_p = G_p r, and exactly

    Q_q = (I + A) Q_p,   A = γ G_q (P_q − P_p).

- *Body known, pay unknown:* the same map carries the belief's mean and its spread. No new fit of the pay is needed. For a small change G_p may stand in for G_q; the correction is then the old critic's own contrasts summed over the visits, where those visits are known.
- *Body unknown, belief not in the state:* the mean needs one more term, E[(A − EA)(Q_p − EQ_p)], and to first order that can be all there is. Let θ = ±1 be fair, the place shown be X = θ, and the last act b earn θb − b²/2. With the belief held at its start, every place shows slope 0 at b = 0; yet b = tX earns t − t²/2.
- *Belief in the state:* there is **no** such extra term. The identity holds with the belief's own one-step law. And where each act is already best at its full state, a small change of way does not move the worth to first order. That is a reason to want one critic over place and belief: near the best way its target barely moves with the actor. A shared actor whose slopes only cancel on average does not have this.
- The identity is about values. It does not say how the weights of a network should move.

**Over many turns, three exact solves feed the actor back differently** (Astra; refereed; the middle row is least-squares policy iteration). X holds the critic's gradients at the rows, Y those at the next place under the critic's own best act, V = X − γY, W the rows' weights, r the pay. Take a smooth fixed point at which the actor is best at *each* place inside the limits. Then moving the actor does not change Yθ to first order. If each round solves fully, a small error in the critic's weights is multiplied by:

| solve | equation | multiplier |
|---|---|---|
| fit a held target | Xθ⁺ ≈ r + γYθ | γ(X'WX)⁻¹X'WY |
| the present way's own equation | X'W(Vθ⁺ − r) = 0 | **0**, if X'WV can be inverted |
| Gaussian write, fixed prior of precision Λ | least squares in Vθ⁺ − r | (Λ + V'WV)⁻¹(dV)'We, e the miss left over |

- The first needs a condition on the rows, for example that γYz is smaller than Xz over the rows for every direction z. A full spread of rows is not enough. This is the kind our agents use, and they do not even solve it fully.
- The second has no first-order feedback from the actor at all, so nearby errors die out faster than any fixed rate.
- The third has feedback only through the miss it leaves. A fixed Gaussian prior on one way's weights is not one prior on bodies, which is where that comes from.
- All three statements are local. They do not say that the fixed point is good, that it is reached from far away, or that it holds for one shared actor whose slopes only cancel on average.

**A fixed prior on one way's weights can be unstable even with well-spread rows** (Astra; checked by hand). One weight θ, prior precision 1, rows of precision 1, γ = 1. Two states have Q = θ. The first pays s and leads to a last act worth aθ − ka²/2, the second pays −s and ends. With p = θ/k the refit is θ⁺ = [(1−p)(s − kp²/2) − s]/[2 + (1−p)²], whose slope at 0 is −s/(3k): as large as one likes, of either sign. For s < −3k no smaller step settles it (for s > 3k one does). The cause is the miss the fit cannot remove, times the change of the rows with p.

**What to take from it.** Asking for the worth of a new way is not a new observation. The rows should be read once, into a belief about the *body* (pay and landing), and the worth of any way follows from that. A fixed prior on the weights of one way's worth, used again for each new way, is not one belief about the body. Steps carried on from the last way's weights also count the old rows twice. In the two-turn body, a prior on what the last act earns, Y = αX + βa, read once, gives (u, v) = p(α, β) for every p, and if its mean already carries X rightly there is no leak at all. Reading once is not by itself a cure: with a mean β > k the greedy actor still moves outward. That is then honest to the prior, and only better rows correct it.

**What the honest write costs, and what a cheap one loses** (Astra; refereed). For a fixed way, v = x − γy takes one backward pass with the target left attached. Keeping the spread C right as well costs of the order d² per row for d weights, or n² for each new row, about n·d more for the products of slopes, and n³ from scratch when n rows are held. If the way changes, every v changes and the saving is gone; with the evidence kept about the body, only the readout changes.

Suppose the old mean is kept but its spread C is replaced by C̃. Let the next rows V have true spread S = VCV' + R, let G = CV'S⁻¹ be the right gain and G̃ the one used, and let the best act be Bθ with loss ½|·|²_H. The extra pay lost is on average

    ½ ‖H^½ B (G̃ − G) S^½‖²_F.

Only the gains on what the acts read matter, not how many rows are held. *Example*, for an act that reads θ₂ alone. θ₁ is already known exactly, θ₂ has variance 1, and the spread is reset to the identity. One exact row of θ₁ + θ₂ then moves θ₂ by half of what it should, a loss of 1/8 at every later use. Using an optimiser's scale in place of C has the same danger: that scale is not evidence.

**Belief in the state does not by itself make the critic stable** (Astra; refereed). It removes the feedback through *changing acts* and nothing else. For a fixed full-state write, changing the acts by u changes the worth of way p by

    dQ_i(z, a) = E_p Σ_{j>i} γ^{j−i} ∂Q_j/∂a (z_j, p_j) · u_j,

at most the product of two root-mean-squares summed over the later visits: the slopes still standing, and the act changes. It goes to zero as the slopes do. The other feedback runs through the target's *value*, γ(X'WX)⁻¹X'WY, and stays.

*Example with nothing unknown, a perfect actor and every place visited.* The first state has feature 1, pays −1 and leads to a last state with feature 2 − 1.5a², which is also its pay. Q = θ·feature is exact at θ = 1. The old row there has a = 1. Refitting fully to the held target gives θ⁺ = (−1 + 2θ + .25)/1.25, so an error grows 1.6 times each round. Solving the present way's own equation does not have this feedback. What would be enough for the held-target fit is that the critic's family can express, over the rows, the backup of every contrast that matters.

**How little of the belief has to be carried depends on what comes later** (Astra; refereed). The two-turn body with unknown carry: the first act a costs ka²/2, then Y = αX + βa is seen, X = ±1 known. The worth of a against 0 is, given the belief:

| last turn | contrast | has to be carried |
|---|---|---|
| a set act p pays pY | p·E[β]·a − ka²/2 | one number, E[β] |
| free act b, pays bY − hb²/2 | X·a·E[αβ]/h + a²(E[β²]/h − k)/2 | two numbers |
| best b in [−1, 1], pays bY | E abs(αX + βa) − E abs(α) − ka²/2 | possibly a whole function |

So no fixed summary is right for every body, and the correlation of act with place on the tape is not one: it belongs to the experiment and not to the belief. If later acts still learn from Y, the summary must also be enough to update itself; answering today's contrast is not enough.

**What a lossy memory costs has two parts** (Astra; refereed). Let Z be the full next state, C the code the agent keeps of it (place and time included), H the true later worth, h = E_μ[H | C] over the reference visits μ. A given change of acts shifts the law of the next state by ν, with density s against μ.

1. *Pricing a given change wrongly.* Exactly ν(H − h) = E_μ Cov(s, H | C), at most the rms of what C does not tell about s times the rms of what it does not tell about H. A critic with ĥ in place of h adds ν(h − ĥ). Any part of ν where μ never goes is not covered. So C needs to be right only for the shifts the agent will compare, not for all of the later worth.
2. *Not being able to choose differently.* Even with perfect prices given C, the agent loses E[max_a Q(Z, a) | C] − max_a E[Q(Z, a) | C] at each choice (Q the best worth with full memory, averaged over the agent's own visits; summed, a lower bound on the loss). Let a fair sign θ be shown and then forgotten, and the last act earn aθ − a²/2. The first part is 0 there, and the loss is 1/2.

A memory judged by the first part alone can look perfect and still lose.

**How stale may an exact solve be?** (Astra; refereed.) Keep the critic's features, the rows and their weights fixed, Q_θ(s', a) = c(a) + y(a)'θ. For way p let A_p = X'W(X − γY_p), b_p = X'W(r + γc_p), and A_p θ_p = b_p. The stored solve used at each row i its own older next act p̄_i: Ā θ̄ = b̄. Then exactly

    A_p (θ_p − θ̄) = γ X'W [Q_θ̄(p) − Q_θ̄(p̄)].

- **Only how far the act has moved at each row counts**, not the row's age. For a wanted slope l'θ with A_p'h = l, row i adds at most γ w_i |x_i'h| (|slope at p_i|·|Δp_i| + K_i |Δp_i|²/2). Where the acts are nearly best the slope is small, so the error is second order in the movement.
- **One correction with the stored inverse goes one order further.** Let u = γĀ⁻¹X'W[Q_θ̄(p) − Q_θ̄(p̄)] and M = γĀ⁻¹X'W(Y_p − Ȳ). Then θ_p = θ̄ + (I − M)⁻¹u, and θ̄ + u misses by at most ‖M‖‖u‖/(1 − ‖M‖) when ‖M‖ < 1: third order near the best acts, given a bounded inverse and smooth features. ‖M‖ can be computed, so the agent can tell when the old solve no longer serves.
- *Cost:* u needs only the change of Q at the rows' next places, no new solve, but it is still a sum over the rows.
- *Not covered:* features that move. In a network they do, and that brings a first-order error of its own. Nothing here says the solution itself is good where the rows read A badly.

**When the rows read the solve badly: two causes** (Astra; refereed).

1. *The test is blind though the rows are not.* Change the 1.6 example: the last feature and pay are 1.25 − ε − (.75 − ε)a², the first feature is 1 and pays −.25 + ε, the last act was recorded at 1 and is best at 0. Then X = (1, .5), V = (−.25 + ε, .5), so X'V = ε while V'V ≥ .25. At ε = 0 the projected equation X'(Vθ − r) = 0 says nothing, yet the two rows give θ = 1 exactly. With a stored next act off by d the projected answer is ε/[ε + (.75 − ε)d²], so any small d can ruin it, even with slope 0 at the best act. Using V as the test cures this here, because both rows are exact.
2. *The rows really do not say.* If Vz = 0 and l'z ≠ 0, θ and θ + z agree on every row and differ on the slope l'θ. Only a prior can fill this, and the doubt that remains should be kept.

*For a body with sure physics (lead; repaired by the referee).* The Gaussian write feeds the actor back only through (dV)'We. If the rows are exact, the family can fit them, **and V fixes every weight**, that is gone too, without the blind spot of case 1. With fewer independent rows than weights it is not: the fit stays exact while the unseen directions move with the way. One exact row cθ₁ − γpθ₂ = r − γkp²/2 with p = θ₂/k and a N(0, 1) prior has miss 0 in every round, yet an error in θ₂ is multiplied by −γr/(c²k), 4 at c = k = γ = 1, r = −4. A network has more weights than independent rows, so this case is ours. And for γ near 1 and slow features V is small, so V'V can be badly read too. With chance in the landing the argument fails altogether.

**Which contrasts have to be right together.** For a fixed way with law P and a wanted read LQ, the smallest set of linear reads that repeated backups keep closed, for any pay, is the span of L, LP, LP², … to the horizon. It can be one direction, if an act's effect dies in a turn. It can be as many as the turns left, if the effect keeps moving to new places. So the slope at the present act alone is not in general a cheaper thing to learn.

## A critic and actor kept exact at every row, with no learning rate

(Astra's construction; refereed. Most of it is known: recursive least-squares TD, least-squares policy iteration, and policy iteration as Newton's method, Kleinman 1968 for the linear-quadratic case; from memory. The running sum U, which re-prices all old rows under a new greedy way, we do not recognise.)

Let the critic be Q_w(z, a) = h(z)'w + a'B(z)u − ½a'K(z)a, with fixed features, a known bend K of the *whole* worth (what comes later included, the strongest assumption here), and u = Lw the r numbers through which any contrast between acts depends on the d weights. Inside the limits the best act is K⁻¹Bu, and the next place is worth h'w + ½u'Tu, T = B'K⁻¹B. For each row let x be its feature including the act, y its pay plus the act's known cost, z = x − γh_next. Keep D = A⁻¹ with A = Σxz', and f = D Σxy, U = γD Σx⊗T. One new row changes them exactly:

    k = Dx/(1 + z'Dx),   D ← D − k z'D,   f ← f + k(y − z'f),   U ← U + k⊗(γT − z'U).

With a₀ = Lf and M = LU, the greedy critic solves u = a₀ + ½M[u, u]. The exact solution of the projected equation for the way now greedy at u, its true worth only if the family holds it, is given by

    (I − M[u, ·]) u⁺ = a₀ − ½M[u, u],   and then exactly   u* − u⁺ = ½ (I − M[u, ·])⁻¹ M[u* − u, u* − u].

- **Every old row is re-priced under the present actor without being read again.** Nothing goes stale, there is no step size, and near the solution errors square at each step.
- *Cost per row:* about d² + d r² + r³, the same at row ten and row ten million.
- *Check by number* (d = 9, r = 3, two motors, 400 rows): the running sums agree with a batch solve to 1e-10; the error from u = 0 goes 2e-2, 7e-6, 3e-9 (this last from the starting A = 1e-6·I).
- *Assumed:* features that do not move, a known bend, acts inside the limits, an invertible A. A is not symmetric, so 1 + z'Dx can pass near 0 and D blow up; the small starting A is no prior. A limit reached changes the sums. r counts directions of slope over all places, not motors.

**The way can be dropped altogether** (lead; by hand and number). The trouble above was that a belief about *one way's* worth changes its meaning when the way does. The best way's worth has no way in it. For sure physics each row says one thing about it, once and for all:

    z'w − ½γ u'Tu = y.

A fixed prior on w is one consistent starting point, if w is taken as independent of the landings, which is odd for a real body. The rows enter through fixed sums over (w, uu'), inside the limits. Fitting it by Gauss–Newton is not a new method: it is the Gaussian write above, redone at each new greedy way. The belief can have several humps, and a fit finds the one its start leads to. In twelve such bodies, nine rows for nine unknowns left 2 to 6 exact solutions (a start at 0 found the true one in 7), ten rows left one. In the one-weight example above, for s < −3k this one belief has two humps with 0 between them; for s > 3k only the step is too long.

Limits of this second form:
- It is the best worth in the *known* body. It does not value learning. For that, place must become (place, belief); the landing is then a matter of chance under the belief, squaring the miss is biased again, and the first form, which allows chance, is the one to use.
- It leaves out what the landing says about the body beyond this equation.
- A fit gives a peak, not the mean, and the mean of w prices the best way as if the body were already told. With one row θ₁ − θ₂²/2 = −4, N(0, 1) priors and a last act earning aθ₂ − a²/2, the fit picks θ₂ = ±2.45 and earns −3 on average; the mean, 0, earns 0.
- With chance in the landing its error does not go away (.42, .39, .41 at 400, 4,000 and 40,000 rows); that of the first form does (.16, .04, .01).

**With the belief in the state, the running sums aim at the Bayes equation itself** (Astra; refereed). Fix the full state (place, belief), the features and the prior before the row. If the Bayes worth lies in the family, with weights w* and u* = Lw*, then given everything up to and including the act taken, on average under the belief's own law of the landing

    E[ x (y − z'w* + (γ/2) u*'T_next u*) ] = 0.

The best act is taken *after* the landing, so its worth enters linearly through T and one landing per row is enough: no double draw, however the acts were chosen. One tape gives a noisy sample of this equation. It still takes rows that part the contrasts that matter, noise that averages out, a family that fits, and the right one of several roots. The w fitted on the same rows cannot be put in w*'s place in the line above.

Two cautions (referee). The average is over bodies as the belief holds them: in one life the body is fixed, and the misses need not average to 0 over other lives of that same body; a wrong prior shifts the equation itself. And **one life says little about worth along the belief.** For a coin with a uniform prior, the summed squared spread of the belief's mean was .37, .71, 1.04 and 1.41 after 10², 10³, 10⁴ and 10⁵ turns: it grows like log n, where a place's grows like n. So the form aims at the right target, but one life may never pin it down along the belief. That part has to come from structure known beforehand.

**Two different things, then.** With the prior on bodies given, the best worth over (place, belief) is one fixed function: finding w is *working out*, not finding out. What is found out about the body lives in the carried belief, written once per row. So the remark above on "one fixed prior on w" is about a starting point for the working out. Such a prior need not give the right chances for pay and landing, and it does not carry what a landing tells about other acts. Dropping the way takes away one moving target; it does not replace the belief about the body.

**Acts at their limits** (Astra; refereed). At the next place of row i let H_i(u) be the most of a'B_iu − ½a'K_ia over the box. For a bend k on each motor alone, with s = b'u, it is Σ [s² − (|s| − k)₊²]/(2k), and the act is clip(s/k). With l_i = γLDx_i the greedy critic solves u = a₀ + Σ l_i H_i(u). Let v be the exact worth of the way now greedy at u:

    J(u)(v − u) = a₀ + Σ l_i H_i(u) − u,   J(u) = I − Σ l_i ∇H_i(u)'.

Then for any solution u*, however many limits are met or left on the way,

    J(u)(u* − v) = Σ l_i [H_i(u*) − H_i(u) − ∇H_i(u)'(u* − u)],   each bracket between 0 and ½|B_i(u* − u)|² in K_i⁻¹.

- So the error still squares at each step, with no smoothing and no margin from the limits needed. J may still be singular.
- *Price:* no fixed list of running sums answers this for every u, since each row's switching point matters. The rows' (x_i, B_i, K_i) have to be kept; l_i changes whenever D does. D and A do not change when a limit is met.

**The bend need not be known** (Astra; refereed). Let u also hold the weights of the quadratic act terms, with g_i(u) and K_i(u) linear in u, K positive. H_i(u) = max_a over the box of a'g_i(u) − ½a'K_i(u)a is a maximum of functions linear in u, so it is convex, and its slope is read at the best act a_u alone. The same solve and the same error identity hold. Each bracket H_i(v) − H_i(u) − ∇H_i(u)'(v − u) is now exactly what the best act for v gains, under v, over the best act for u, and

    ½|a_v − a_u|²_{K(v)} ≤ bracket ≤ ½|Δg − ΔK a_u|² in K(v)⁻¹,   limits included.

So the learnt bend sets the size of the actor's step, and nothing else does. The price is again a pass over the kept rows: once the bend varies with place no fixed list of sums is enough. Where the learnt bend is not positive the guarantee is lost.

**Each new row is a gain times a surprise** (Astra; refereed). Let w solve the greedy equation on the rows so far, A = Σ x_i v_i' with v_i = z_i − γL'∇H_i(u), and let a new row have the miss e = y + γH(u) − z'w. The first solve moves w by d = A⁻¹x e/(1 + v'A⁻¹x). The new exact solution w + Δ obeys

    Δ − d = γ (A + xv')⁻¹ Σ_all x_i [H_i(u + LΔ) − H_i(u) − ∇H_i(u)'LΔ].

What the gain leaves out is exactly what choosing the later acts afresh earns, passed through the solve. If the rows keep reading the wanted directions at a rate growing like t, and the exact solution moves by at most D/t a row, one solve per row stays within order 1/t² of it, if it starts close enough to that solution. This prices the arithmetic only, not the distance from the Bayes agent.

**When the features move** (Astra; refereed). A change x → Rx, z → Rz for all old rows, with R invertible, can be carried exactly: D → R⁻ᵀDR⁻¹, f → R⁻ᵀf, U → R⁻ᵀU, L → LRᵀ. A general change cannot. One last row of pay 1 with feature 1 + ηt, seen at t = 1 or at t = −1, leaves the same D, f, U and no miss at η = 0, yet the right weights 1/(1 ± η) move opposite ways. So a network whose features learn has to keep its rows, or a fixed basis in which its features stay. With no miss left the error is still first order in the change of features.

**From the solve to the loss against the Bayes agent** (Astra; [AstraStreamingCritic](proofs/AstraStreamingCritic.md), refereed). Let the state be the full one, the Bayes worth lie in the fixed family at w*, γ = 1 with time in the state, and let act t be greedy for u_t. Three facts join:

1. The act's true gap in Bayes worth at the next place is H(u*) − H(u_t) − ∇H(u_t)'(u* − u_t), the same bracket as in the solve, at most ½M|u_t − u*|², limits included.
2. The sum S_t of x_i times the Bayes miss of row i is a fair game however the acts were chosen, so E|S_t|² ≤ tσ².
3. If the rows read the wanted directions at a rate ∝ t, |(mean slope of the equations)⁻¹ in those directions| ≤ C/t between w* and the solution, then E|u_t − u*|² ≤ C²σ²/t.

So the whole life's expected loss is at most (M C² σ²/2)(1 + log T), plus a bounded amount for doing one solve per row. M, C and σ may themselves grow with the length of life, so this is a logarithm only if they do not.

**The premise that decides it is 3, and with belief in the state it is doubtful (lead).** Along the belief one life's spread grows like log t and not like t (the coin above), because a belief settles. So the rows of one life do not read those directions at rate t, and the bound does not apply to them as it stands. Either the worth along the belief comes from known structure, or the loss must be charged only where the errors still matter: a belief that has settled also stops needing worth at other beliefs. Which of the two is right is open.

**A bound that needs no cover, and why it is not yet a bound on pay** (Astra; refereed; the elliptical potential of Abbasi-Yadkori and others 2011, carried to this solve). Let D = Λ + Σ xx' over past rows, M the summed x·(Bayes miss) with the starting term, h = x'D⁻¹x and z = x'D⁻¹M for the next row, and σ² bound the miss's variance. Then

    Σ E[z²/(1 + h)] ≤ starting energy + σ² E log det(D_end/Λ),

however the acts were chosen and however few directions they read. At an exact solution z is the error of the critic as the lived row sees it, after projection and learning from its own predictions. The sum grows like log T. If z also bounded the error in the *next choice of act*, the life's loss would too. In general it does not.

*Counterexample with nothing uncertain* (acts without noise, started at 0). One state for T turns, pay −½(a − 1)². The family is Q = h_t v + ua − a²/2 − ½, h_t the share of turns left, and it holds the truth at v = 0, u = 1. Start at 0. The act is 0, so the row's feature for u is 0; the solve puts the miss into v and leaves u = 0; the next act is 0 again. The lived rows are read ever better, and the life loses T/2.

So value rows alone can leave an agent stuck though the law of the body is given. What the rows must be tied to is the *slope of worth in the act*. Either acts differ, or the slope is read from what is known of the pay and the landing. An honest agent told this body would do the second at once.

**Charging only what the present act needs** (Astra; refereed). Let W_i = K_i⁻¹ᐟ²B_iL be what the act at row i reads from the weights, so its true gap is at most ½|W_i(w_i − w*)|². Let F be the solved equations with their starting term, A_sec their mean slope between w* and w_i, D_i = Λ + Σ_past xx', and λ_i the smallest ‖R D_i^½‖² among R with R A_sec = W_i, infinite if there is none. Then on every tape

    gap_i ≤ (λ_i/2) · ( |F(w_i)| + |start(w*)| + |Σ_past x·miss| )²,   lengths in D_i⁻¹,

and with misses of light tails (scale σ) the last length squared is at most σ²[log det(D_i/Λ) + 2 log(1/β)] at all times at once with chance 1 − β, however the acts were chosen.

- λ_i is the number that matters: **how well the tape reads what this act is about to use.** Two things make it large. The acts' directions were not lived (the counterexample above, λ infinite), or V = x − γy nearly cancels a direction that x reads well.
- *It shows what would answer the doubt about the belief, in the simplest case.* Let the lived signal along one direction fade as x_i = 1/√i, so the tape knows only log i about it. If the act's need fades alike, W_i = 1/√i, then Σλ_i grows like log log T, and the bound with its bracket like its square: very little. If the need stays, W_i = 1, the *bound* is about T/log T. A belief that settles stops teaching its own worth, and as long as acts stop needing that worth equally fast, one life is enough.
- Not shown: that need and signal do fade alike on a given body, or that A_sec stays well behaved with a network's features.

## The effect of an act over many turns from two pays

(Astra; [AstraEndpointPay](proofs/AstraEndpointPay.md), refereed; identity by number on a 12-state body. Known relatives, from memory: Poisson's equation and perturbation analysis of Markov chains, visit-ratio methods such as DualDICE, double reinforcement learning.)

Let P be the one-step law of the way that goes on afterwards, the same at every turn, on states that are enough (place and carried belief). Starting from places μ, one act is changed in a given direction. It changes the pay of that turn by ṙ and the law of the next state by d = μṖ, which one step of a smooth sure body gives as h ↦ E_μ ∇h(landing)·Bu. Let g solve, over lived starts λ,

    E_λ g(Z₀)[h(Z₀) − h(Z₁)] = d h     for every test function h that matters.

Only single steps enter here. Then for any number of turns N, exactly,

    slope of the N-turn pay = μṙ + E_λ g(Z₀)[pay₀ − pay_{N−1}].

*Why.* The change of later pay is d h for h = Σ_{j≤N−2} P^j r. Put this h in the equation: h − Ph telescopes to r − P^{N−1}r. ∎

- **The noise need not grow with the horizon.** One reading has spread at most sd(ṙ) + range(pay)·‖g‖, whatever N. A sum of N pays would have the noise of all of them.
- With λ = μ the way's own long-run visits, g is how the visits answer a *lasting* change, and the mean pay's slope is E_μ[ṙ + g(Z₀)(pay₀ − mean of the N pays)].
- **When it works:** for pay tests of any shape, exactly when d can be written as such a g of finite size. If the change sits on something that never fades, the noise can grow like N². Smooth landings alone do not promise it. This is about what the change moves, not about the critic.
- The size ‖g‖ is thus the price of knowing a claim: about (range(pay)·‖g‖/claim)² lived rows, if rows were independent.
- ṙ is read at μ and the pays at λ; if these differ ṙ needs its own rows. The landing's one-step slope must be known too, and rows at the habit alone do not give it.
- Not free: g has to be found from the rows too, and with the same linear features for g and for worth this gives the same number as solving the way's own equation with pay₀ − pay_{N−1} in the place of the pay. What is new is the account of the noise. It prices a given change and does not choose one.
- **With both a rough worth and a rough g the errors multiply.** For any fixed v standing for h and any ĝ standing for g, read

      μ(ṙ + Ṗv) + E_λ ĝ(Z₀)[pay₀ − pay_{N−1} + v(Z₁) − v(Z₀)].

  Its error is exactly E_λ (ĝ − g)(I − P)(h − v), plus what is wrong in the one-step slopes of the body. It vanishes if either is right. With v = 0 it is at most range(pay)·‖ĝ − g‖, for any horizon.
- *Cautions.* Overlapping readings from one tape are not independent, so the row count above is a lower guide. Rows that chose v and ĝ do not judge them fairly. A clock in the state, a memory that never forgets, or one fixed start in a sure body can leave no g at all. The reading is at its best for changes pooled over the places of a steady gait.
- *Overlapping readings, when the gait forgets* (Astra; sum checked by hand). Let ρ(j), falling, bound the correlation of anything past with anything j turns later, S = Σρ(j) finite, and L = ‖ṙ + g·pay‖ + ‖g‖·max|pay|. Then the mean of m readings from consecutive starts has variance at most (3 + 12S)L²/m, for every horizon. So overlap costs a factor of the forgetting time, not of N. A sure body need not forget in this sense, so on HalfCheetah it has to be measured.

**Where an overclaim comes from, exactly** (Astra; refereed). Let Q be any critic, V its exact mean over the new way's acts, the new walk's acts drawn from that way, and δ = pay + γV(next) − Q(s, a) its miss on a row, less a common level if one likes. Claim and gain are sums here, not per turn. The claim is the sum over the old way's own N turns of γⁱ[V(s_i) − Q(s_i, a_i)]. From common starts,

    claim − gain = γᴺ (E_new V_N − E_old V_N) − (E_new − E_old) Σ_{i<N} γⁱ δ_i.

So a claim is wrong only through two things: how the critic values the *end places* of the two walks, and how its misses *differ* between the places the new way goes and those the old way goes. A miss alike on both does no harm. A small average miss on the training rows bounds neither term: the new walk may go elsewhere, and the end values are not tested by it. At γ = 1 a difference of 20 in the end values alone is .1 a turn over 200 turns.

**The doubt left in such a reading** (Astra; refereed). Fix tests φ on the visits, A = mean φ₀(φ₀ − φ₁)', b = mean ∇φ(landing)·(landing's velocity under the change), h = mean φ₀(pay₀ − pay_{N−1}). The slope read is the immediate one plus b'A†h. With A and h held fixed and q = A†h, a Gaussian belief about the landings gives the reading the doubt Var(ṙ) + 2 Cov(ṙ, b)'q + q'Cov(b)q, ṙ the immediate slope. The last term alone is right only if ṙ is known; in HalfCheetah pay comes from the landing's speed, so the two move together. Cov(b) must include how landings at different places vary together. This needs no draw and no simulated path; h still needs lived pays N − 1 turns apart. Missing tests, wrong places and the sampling of A and h come on top. Landings seen only along the habitual acts say nothing about these velocities unless the prior links them.

**A right belief does not overclaim, even about the actor it picked** (lead, corrected by Astra; items 1 to 4 refereed). Let b be the belief after the tape, right for the bodies the life could be in, and let J_θ(way) be a way's worth in body θ. Claim Ĵ_b(way) = E_b J_θ(way).

1. *Choice does no harm.* If the old and new ways are both chosen from the tape (and coins of their own), then E[claim − gain | tape] = 0, since given the tape the body still has law b. Climbing the claim makes no flattery on average. The flattery of a fitted critic comes from its estimate not being such a mean. Example: a slope g ~ N(0, S), seen as ĝ = g + noise of covariance C, with the actor moved by kĝ. Taking ĝ at its word claims k(tr S + tr C) on average and gains k tr S. Taking the belief's mean Wĝ, W = S(S + C)⁻¹, and moving by kWĝ, claims exactly what it gains on average.
2. *What must average zero on lived rows.* For a fixed way, with b' the belief after the row (s, a, pay, s'),

       E[ pay + γ V̄_{b'}(s') − Q̄_b(s, a) | tape, s, a ] = 0.

   The landing is valued with the belief that has *read the row*. With the unread belief b in its place the mean is −γ E[V̄_{b'}(s') − V̄_b(s')] = −γ Σ_{s'} Cov_b(P_θ(s' | s, a), V_θ(s')), the covariance taken over bodies, and not zero in general. If bodies that land more often at a place also make it worth more, the plain misses are *negative* on average though nothing is wrong. So the plain one-step miss of even a perfect averaged critic need not average zero. All this is for new rows, not rows already in the tape. *Reading this term is cheap* (Astra; checked by hand and on one example): at a lived landing, V̄_{b'}(s') − V̄_b(s') is one unbiased reading of Σ_{s'} Cov_b(P_θ, V_θ), for one more pass of a critic that takes the belief as input. For Gaussian beliefs and a worth bilinear in landing and body it is a closed form, the covariance of landing and body times the bend between them.
3. *A test from inside the life.* Along the life these misses, each judged by what was claimed before the row was seen, have mean zero given all that came before, so they do not correlate with one another, whatever rule picks the acts from the tape. When the way changes, the next row is judged by the new way at both ends, and the property holds again. A *mean* that stays away from 0 by more than the misses' own scatter allows, or any part that can be told in advance, is evidence that the belief is wrong or badly computed. The usual sign of a miss is not: rare large ones may balance it.

4. *But the claim measured in our jobs is not that one* (Astra; checked by hand). Item 1 is about the direct difference of the two ways' mean worths. We instead add up, along the *old* way's turns, what one frozen critic says the new way is better by. With A_b(h, a) = V̄_b(h) − Q̄_b(h, a) for the new way, and b_i the belief after i turns of the old walk from b_0,

       Ĵ(new) − Ĵ(old) = E_old Σ γⁱ A_{b_i}(h_i, a_i),
       E[frozen claim − gain | tape] = E_old Σ γⁱ [A_{b_0} − A_{b_i}](h_i, a_i).

   Here E_old also averages over bodies drawn from b_0, and the sums run over the whole horizon; cut at N turns, the second right-hand side gains γᴺ(E_new − E_old) V̄_{b_N}(h_N), and in the first the old walk is followed by the new way after turn N. The places a walk reaches are themselves news about the body. A critic that averages over b_0 at every place ignores it; one fitted to visits may pick up the part that the place itself shows. This alone can give a steady overclaim from a *perfect* averaged critic. Example: the body is a fair sign θ, the first landing puts the agent at x = θ for good, the old act pays 0 and the new one 1 − θx. Both ways earn 0 on every turn after the landing. The frozen mean at a given x promises +1 a turn; the belief that has seen the landing promises 0. With the sign turned round it underclaims as steadily. So an overclaim in jobs 49297 to 49308 may come from a wrong reader, from a critic that does not read the landings, or from a right belief that is simply off for this one body. Those jobs cannot tell which. The second part depends only on what the *old* way's walk reveals. The agent had already lived that ground, which argues for a small effect, but it was not measured.

5. *How large can that second part be?* (Astra; checked by hand, sharp case also by simulation.) Let the belief be Gaussian, b_0 = N(m, C), and b_i = N(m_i, C_i) after i turns. Let D_i = C − E C_i, the spread of the mean's move. Let g_i be the slope in m of the b_0-mean of the contrast at the record reached, G_i its covariance over old walks, and B a bound on the contrast's curvature in θ. The bias at turn i is at most

       tr √(D_i^½ G_i D_i^½) + tr(B D_i).

   In a regular family, with n rows behind every direction that matters, that averages to order √N/n + N/n² a turn over a walk of N turns, in units of the contrast's slope measured in single-row widths. The first term needs the *contrast to change from record to record*: uncertainty that touches every record alike costs nothing in it; the curvature term tr(B D_i) remains. All this needs Gaussian linear rows with known noise, B holding at every record and θ, and i small against n for the rate. This is where a frozen averaged critic is good enough.

   *Where it is not.* The n is the number of rows on that direction, not on the tape. Example: θ ~ N(0, 1/n), i fresh readings of it with unit noise, then a last act whose pay is −sign(sum of readings)·θ. The frozen claim is 0 and the gain is −√(2/π)·√(i/(n(n+i))). With one row behind the direction and one new one, that is .56. Exact readings move the belief at once, and a contrast over many turns can have a large slope. So the row count alone does not say that the overclaims in jobs 49297 to 49307 come from a wrong reader. It can be measured: read the walk's rows into the belief one by one and compare the two contrasts.

Limits: item 3 needs the same way to be meant at both ends of the row, named before the row is seen (it may include its own later writes). If the newly picked way is put at the landing instead, the mean is γE[V̄_{b'}^new − V̄_{b'}^named] there. Agents that move the actor after each row and use the new actor in the target, as ours do, are in this second case. At γ = 1 use a finite life, or a level that is right for each body with its mean taken off, not a fitted one. The mean in 1 is over the bodies of the prior. One life has one body, and its successive overclaims share that body's errors, so one life with overclaims of one sign does not by itself refute the reader; the row by row test in 3 is the one that adds up. Zero mean is also not enough: a claim that knows nothing and says so passes too. A proper score of the forecast of each row, made before it is read, tells good beliefs from idle ones.

**The one direction a claim has to be right in** (identity by Astra; refereed). Take one critic Q over (history, act), V its best act's value there, g = V − Q ≥ 0, δ = pay + γV(next, with its write) − Q, and any two ways σ and π from common starts. Let d be a way's discounted visits (history and act, not scaled to sum to 1), μ the way that supplies the rows, W = d(d_σ − d_π)/dμ. Then exactly

    J(σ) − J(π) = E_{d_π} g − E_{d_σ} g + E_{d_μ} W δ.

- If π takes the critic's best act the first term is 0 and the second only helps π. What π can lose against σ is then at most **one weighted mean of misses**, E_μ[Wδ]. No belief about the body is needed to state it, and misses alike along both ways cancel.
- *So a small miss is neither needed nor enough.* A critic can miss widely and be right here, or miss little and be wrong here. Job 49299 shows the like for a critic of a fixed actor, which has its own version of this identity: the one with the smallest misses had the worst claims.
- *What it does not suggest* (corrects the lead; Astra, checked by number): forcing E[Wδ] = 0 on the rows already read. Let the rows be t = Bθ + ξ, prior N(m, C), noise N(0, R), and M = R^−½BCB'R^−½, e = R^−½(t − Bm). After the exact write the weighted miss left on those rows is

       W'(t − Bm₊) = (R^½W)'(I + M)⁻¹e = E[W'ξ | rows].

   It is the noise the belief has rightly left out, a share 1/(1 + λ) in a mode whose signal is λ times its noise. The belief's error in W'Bθ still has mean zero, even for a W picked from the rows. Forcing the sum to zero would fit that noise. The moment to look at is that of *rows not yet read*. A net whose own next value sits in its target is not of this linear form, so the formula does not vouch for it.
- *What W is.* For a small change of way, W is the visit response of *The effect of an act over many turns from two pays* plus the change in the acts' own log chance, a second function about as dear as the critic. An actor without noise in its acts has in general no such W.
- *Where it must fail.* W must be finite: the rows must cover what the two ways do differently. With no structure that is also necessary for any bound by the size of the mean misses. With mean misses φ'c, the contrast l = E_{d_σ − d_π} φ must lie in the range of D = E_μ φφ', at price √(l'D†l). On full histories W can grow exponentially with the turns. The identity is about means: one life's sum is one draw of it. Example: a first coin picks a branch for good, A pays 0 and B pays θ = ±1. A life on A can score perfectly on every row and know nothing about B − A.
- Ways picked by looking at the same rows need new rows, or a bound that holds for all of them at once.
- *The weight may be learnt too* (Astra; checked by hand). With any Ŵ, and β the mean of δ at a history and act,

       J(σ) − J(π) ≤ E_{d_π} g + E_μ[Ŵ δ] + ‖Ŵ − W‖ ‖β‖,   norms over μ.

   So the two functions' errors multiply, and β itself is an error of the critic, γP(V − V*) − (Q − Q*). This comes from *dropping* the helpful term −E_{d_σ} g. Reading that term with Ŵ as well leaves an error even when Q is perfect.
- *The rows' own noise need not be paid for* (Astra; checked by hand). Keep the sign and do not square. With weights w_i and a range c_i for δ_i, both fixed before row i, and D a fixed bound on Σ w_i² c_i²,

       Σ w_i β_i ≤ Σ w_i δ_i + √(½ D log(1/α))   at all times at once, but for a chance α.

   For w_i = φ_i'v with v picked afterwards, the margin becomes ½|v|_D √(log(det D/det Λ) + 2 log(1/α)), D = Λ + Σ c_i² φ_i φ_i' with Λ any fixed start, for every v at once. This is a test for a proof, not a term in the agent's rule. It does not cover refitting Q on the rows that test it, nor how the places met in one life differ from those of fresh starts.

**The honest worth of an act from two place values** (Astra; refereed; matches simulation to .0002 at 1 to 5 turns). This starts from a law of the rows that holds no critic: X = χ(s, a) has d features, Y = (pay, φ(landing)) has 1 + r, and for each body Θ

    E[Y | s, a] = Θ'X.

Suppose the way π is fixed and does not read the belief, and E_π X = Dφ(s) with D known at *every* place that can be met, limits on the acts and time included. Suppose too that s² and Σ below are known, with the same Σ in the prior and in the noise. Then its worth over n turns is φ'v_n(Θ), v_{n+1} = D'Θ(1, v_n). Let the belief on Θ be matrix-normal with mean M and covariance C on the inputs times Σ on the outputs, and let v̄_n be the belief's mean of v_n. For one act changed by x in the features, then π, with α = (D'CD)†D'Cx, exactly

    E[x'Θ(1, v_n)] = x'M(1, v̄_n) + α'[v̄_{n+1} − D'M(1, v̄_n)].

*Why.* (x − Dα)'Θ is independent of D'Θ under the belief, and so of every v_n. The rest of x is α'v_{n+1}.

- The first term is the usual reading, mean body times mean worth. The second is the covariance between where the act lands and what that is worth. It needs the ordinary place worth at two neighbouring horizons and one projection, and no derivative along a path. It is 0 when what the changed act tests has no belief in common with what π goes on to use.
- *Proper law for a row*, with noise covariance s²Σ and no next value in the target. With S = s² + X'CX and e = Y − M'X: score the row by N(M'X, SΣ) before reading it, then M += CXe'/S and C −= CXX'C/S. Cost O(d² + dr + r²) a row.
- *Limits.* It prices one changed act. A lasting change adds the changed visits, each under its own belief. The features must be closed under π, and other parts of the landing must tell nothing more about the body. **v̄_n is not found by iterating M**: that is the mean body's worth, not the mean of the worths. A lived sum of pay estimates v_n of the one true body. Its mean given the tape is v̄_n only for pay *not yet on the tape*, lived under π, from starts that tell nothing more about the body, with M, C and α held at that same belief. Old sums are already in M, and reading new ones changes the belief. How to learn v̄_n honestly from one life is the part still missing.

**The same worth from two pays** (Astra; refereed, bound repaired). Setting as in the last paragraph. Take starts λ chosen independently of the body, G = E_λ φ₀φ₀', h = E φ₀(pay₀ − pay_n), M_f and M_r the landing and pay columns of M, q_n = v̄_{n+1} − D'M(1, v̄_n). For any t = Gu,

    contrast = x'M_r + u'h + [M_f'(x + Dt) − t]'v̄_n + (α + t)'q_n.

- *The usual solve*, t = M_f'(x + Dt), removes the third term and leaves (α + t)'q_n. So a right belief does not in general justify putting its mean one-turn matrix into the two-pay identity. What is left is 0 if D'C(x + Dt) = 0, and is at most √[(x + Dt)'CD(D'CD)†D'C(x + Dt)] · tr √(Σ_ff^½ Cov(v_n) Σ_ff^½), whose last factor is at most √r · √tr(Σ_ff Cov(v_n)). (Without the √r it is false; the referee has an example.)
- *The other choice*, t = −α, removes the covariance instead. What remains is l'v̄_n for the **one direction** l = M_f'(x − Dα) + α, and that can be read from lived sums of pay, l'G†E[φ₀ Σ_{j<n} pay_j], if l lies in the range of G and only from pay not yet on the tape. So an honest reading needs a long label in one direction only and no critic in any target. If l = 0 two pays are enough. Put together, with a(s) = α'G†φ(s) and c(s) = [M_f'(x − Dα)]'G†φ(s), it is x'M_r + E[a(s₀) Σ_{j=1..n} pay_j + c(s₀) Σ_{j=0..n−1} pay_j]: weighted sums of lived pay, the first begun one turn later.
- *If the features are not closed* (Astra; derivation not checked by me), the error is E_b[(d_θ − λ_a P_θ − λ_c)(V_{θ,n} − φ'f(D'Θ))] for any f, d_θ the true difference of first landings and λ_a, λ_c the starts weighted by a and c. It counts only where that signed measure does not vanish.
- *Limits.* These are means over the belief, not over repeated starts in one body. Starts that earlier learning picked are not independent of the body.

**The worth of a whole move, not of its slope** (Astra; refereed). The worth bends along a move for two reasons: pay and landing bend in the move itself (b₂ below), and the visits change (2g a). A slope reading misses both. For the way at t (0 the old one, 1 the moved one) let r_t, P_t be its pay and landing law, L_t = I − γP_t, h_t its worth, d_t its discounted visits from common starts ν, and G = d_1/d_0 − 1. Then exactly, for every test v,

    d_0[G L_1 v] = γ d_0 (P_1 − P_0) v,
    J_1 − J_0 = d_0[(1 + G)(r_1 − r_0 + γ(P_1 − P_0) h_0)].

- *One solve, at the old visits, with the new way's law on the left.* With G = φ'u it is A_1'u = b, A_1 = d_0 φ(φ − γP_1φ)', b = γ d_0(P_1 − P_0)φ. No path is generated. But P_1 at the old places, where the new way's acts land, must be known or covered by the rows. The slope reading has L_0 on the left, and so misses the part that comes from the changed visits. The second derivative at 0 is d_0[b₂ + 2g a], a = r' + γP'h_0, b₂ = r'' + γP''h_0, g = d_0'/d_0.
- *Two errors that multiply.* For any v and Ĝ let F = νv + d_0[(1 + Ĝ)(r_1 − L_1 v) − r_0]. Then

      F − (J_1 − J_0) = d_0[(Ĝ − G) L_1 (h_1 − v)].

  So v should approach the *new* way's worth.
- *No rate.* If F is larger than a proven bound on its error, the whole move pays, however long. If the move was picked by its F, the bound must hold at once for all the moves it was picked from.
- *Slope and bend are not enough* (Astra; checked by hand). Example: one weight t in [−1, 1] is used twice, x₁ = t, x₂ = t x₁, with pay t − t²/2 and then −x₂². The worth is t − t²/2 − t⁴: slope 1, bend −1, and the full Newton step t = 1 loses 1/2. Without the last pay it has the same slope and bend, and wins 1/2. With slope s, bend −K and a third derivative within H along the way, the step s/K is safe if Hs < 3K². Without such a bound no positive step read from local facts alone is safe.
- *Nor is the bend cheaper.* Reading J'' with errors that multiply needs four functions: h, h', and the first and second change of the visits. With L = I − γP, a(v) = r' + γP'v, b(v) = r'' + γP''v, u for h', ĝ and k̂ for the changes, it is d[b(v) + 2γP'u + 2ĝ(a(v) − Lu) + k̂(r − Lv)] (checked by number). The whole move needs two, v and Ĝ.
- *Acts at their limits* need no special care in the whole-move equation, as it uses the acts really issued. A slope-and-bend formula must add a jump at every place where an act meets its limit.
- *Limits.* The state must be sufficient, with the belief's own write in it if the body is hidden: one averaged body put in throughout is in general biased. The old visits must cover the new ones, or the features must be closed on the tests that matter. An error in the one-turn law enters to first order, d_0[(1 + Ĝ)(Δr_1 + γΔP_1 v) − Δr_0], and nothing multiplies it down (Δr_0 only if r_0 is modelled and not lived).

**A changed way read as a changed body** (Astra; checked by simulation, not refereed). In the same linear Gaussian setting, with features closed under every way considered, E_{π_t} X = D_t φ, a way's worth depends on way and body only through Z_t = D_t'Θ, by one function F. So the old way in a body drawn from the law of Z_t is worth what the new way is worth in ours. With L_t the ratio of the two laws of Z and rows lived by the *old* way,

    J_b(π_t) − J_b(π_0) = E_{b, old} Σ γⁱ pay_i [E_b(L_t | rows through i) − 1].

The weight is exp of the difference of two summed log forecast scores of the same rows (and of any other news about the body that is seen), under the prior and under the prior shifted to M + H(D_t − D_0)'M, C + H(D_t'CD_t − D_0'CD_0)H', H = CD_0(D_0'CD_0)†. Two rank-one writes a row; no critic, no visit weight, and it holds for acts without noise.

- *It is exact on average over bodies and, I expect, of no use for one known body* (lead). A life has one body, and its rows do not average over the belief. As the belief sharpens the weight becomes the likelihood ratio of the walk under two fixed bodies. Its spread stays finite but grows fast with the number of turns and with the shift measured in the row's noise. In one life the reading is also only as right as the belief's mean, which sets the shift. (I first wrote that the ratio grows without limit; that is L_t itself, not its mean given the rows.) D_0'CD_0 must be invertible, or its range must hold the shift and the change of covariance. It says where a change of way *can* be read without trying it: within what is still unsure about the body.

**The length of a step can come out of the objective** (example by Astra; checked by simulation, not refereed). A body has two unknown coefficients. A way with setting t in [0, 1] shows at every turn the same alignment error z = θ₀ + tθ₁, and each turn keeps a share exp(−z²/2) of the productive state. The pay at the end of N turns is (a + bt) times what is left, a, b > 0. If the belief has independent centred *Gaussian* coefficients with variances p and v, the honest worth is

    J(t) = (a + bt) / √(1 + N(p + vt²)),   best at t = min(1, b(1 + Np)/(aNv)).

- A critic that puts in the mean alignment says a + bt and goes all the way to t = 1. The honest mean starts with the same slope if p = 0, bends down at once, and stops by itself. *No rate and no price on doubt was put in*, and when the best t is below 1 the limit plays no part.
- The more turns the same unknown is met, and the less is known along the move, the shorter the step. A fixed share is lost at a distance of order 1/√(Nv); the best t itself shrinks like 1/(Nv) when p = 0. The law of the coefficients matters: with θ₁ = ±√v by a fair coin and p = 0 the worth is (a + bt) exp(−Nvt²/2). With d independent such directions the root becomes det(I + N Cov z_t)^½. As rows along the move bring v down, the step grows.
- The unknown is the *same* at every turn. The mean over bodies must be taken once over all N turns, not once a turn; averaging each turn on its own gives another law.
- *What it does not show.* That our agents fail for this reason. It is one body law, chosen so that most settings are poor. The bend is a consequence of that belief, and other beliefs bend up or not at all. It also picks the best setting held for a whole stroke. An agent that may change it at once can try a t to learn θ₁, and only the worth with the belief in the state counts that.
- *In general* (Astra; checked by hand and number): for z ~ N(m, S) and worth F_N(z),

      E F_N(z) − F_N(m) = ½ ∫₀¹ tr(S · E Hess F_N(m + √u ξ)) du,   ξ ~ N(0, S).

  The turns enter only through F_N. *Uncertainty can also raise the honest worth*: in the example with mean alignment m, more spread helps when Nm² > 1 + NS, because the gait may be better than it looks. So there is no fixed charge for being unsure, of either sign.
- *Far from what was lived does not by itself mean poor.* The honest worth goes back to the prior's when the rows say nothing about z_t, in mean and in spread. Being a long way off along the line is not that. And that most *ways* are poor in our body does not say that *this* way is poor in most bodies.

**How fast can the best act improve with one row?** (Astra; checked by hand and simulation, not refereed). Take one decision, at a fixed place with fixed time left. Q and Q_y are the honest worths before and after a row y, a and a_y their best acts, u = ∇Q_y(a) − ∇Q(a) the news about the slope. If the worth bends down by at least K > 0 between them (limits on acts allowed),

    Q_y(a_y) − Q_y(a) ≤ ½ |u|²_{K⁻¹},    |a_y − a|_K ≤ |u|_{K⁻¹},

with |x|²_K = x'Kx, and equality for a plain parabola away from the limits. The gain from a row is set by *what it says about the slope*, and there is no rate in it. For *one fixed* slope g = Lθ + const, u the change of its mean, and a Gaussian row y = Aθ + noise R, belief covariance C, the mean gain is at most half the trace of

    H = K^−½ L C A'(ACA' + R)⁻¹ A C L' K^−½.

- *In words:* add, over the directions the row reads, the share SNR/(1 + SNR) of the doubt it removes, counted only where that doubt touches the slope. If the slope has d equally unsure directions that matter and a row gives m independent readings of signal-to-noise s, one row can bring at most (m/d)·s/(1 + s) of ½ tr F, F the slope's whitened doubt. For a plain parabola without limits that is all the gain still to be had; with limits on acts it is only a budget, and no news helps an act that belongs at its limit for every slope still possible. Over many rows these budgets add up to no more than ½ tr F.
- *The number of weights in the actor does not appear.* Only the number of directions in which the body is unsure *and* the act cares.
- *A one-turn value target can throw the news away.* Example: a fair sign θ. A row shows θ and pays 0; then an act a in [−1, 1] pays aθ − a²/2. Knowing θ is worth 1/2, and the act should jump from 0 to ±1. But the target "pay + worth after" is 1/2 for either sign, so the critic's miss is zero in both. The row holds the direction and the miss does not. A critic of (place, act) with the belief as input has it; a scalar miss alone never can.
- *Jumps too* (Astra; checked by hand). Let the row change the whole rule from then on, later learning included, and let the worth of any one rule differ by at most B between bodies. If the row carries I nats about the body, its mean gain is at most B√(I/2). Loose, but with no bend and no slope.
- *Limits.* The allowed acts must form a convex set, K, L and A be fixed before the row, and place and time left stay the same when budgets are added over rows. In the first bounds K must be known to hold between the two acts, so jumps to a quite different way are not covered. The gain counts one decision, and what later acts could still make of the row comes on top. The bound does not yet say how slow our lives are: that needs d, s and the doubt left in HalfCheetah.

**What a one-number miss can carry** (Astra; checked by hand, not refereed). Same setting, z = K^−½ u the news about the slope in units of the bend, H = Cov z. Suppose the act is moved by a gain k, set before the row, times the critic's centred miss δ. The mean gain is exactly

    ½ |E[zδ]|² / E δ²  −  ½ E δ² · |k − E[zδ]/E δ²|².

- The second term is the price of a wrong gain. It is 0 at one value of k: *the right size of a write is a ratio of moments, not a rate to choose*.
- The first is at most half the *largest* eigenvalue of H, while the row itself is worth up to half the *sum*. So when a row brings news in m equal and independent directions, a fixed gain on one miss gets at most 1/m of it, and it may get none (the sign example above).
- A HalfCheetah row has 17 landing numbers and a pay. A learner that reads the whole landing can use up to 18 linear readings a row, one that reads the miss alone one. That is an upper limit on the factor and not a measured one: the directions may matter unequally or not at all.
- *This is not a verdict on every critic update.* A write that also takes the slope through the value at the landing depends on the landing, and is more than a fixed gain on a scalar. One with the slope through q(s, a) alone, as in our v5, is of the bounded kind for one row and one plain step. The 1/m is per row: rows at other places and acts can carry other directions, so it is not a factor on a whole life. Training again on the same rows brings no new independent miss.
- *Without Gaussian rows:* if g is Gaussian with whitened covariance F and a reading Y carries I nats about it, the gain is at most λ_max(F)·I, and for d equal directions at most a share 1 − exp(−2I/d) of ½ tr F.

**The honest worth of carrying on, without a simulation** (Astra; refereed). This is the v̄_n that *The honest worth of an act from two place values* needs. Write D'Θ, discount included, as its mean [b, A] plus a centred Gaussian error with row covariance S = D'CD and column covariance [σ, s'; s, T] (first entry the pay). From v_0 = p_0 = 0,

    v_{j+1} = b + A v_j + S p_j,
    p_{j+1} = s + A'p_j + T v_j.

- v_n is exact for n ≤ 3 at any covariance, and beyond that exact to first order in the covariance S ⊗ [σ, s'; s, T]. Of the higher orders it keeps the pairings of errors that follow one another and drops nested and crossing ones. The second vector p carries how the error already met is tied to the one still to come, because it is the same body at every turn. Setting S p to 0 gives the usual answer, the worth of the mean body.
- *Cost* O(r²) a turn, two vectors of r numbers. If the block matrix [A, S; T, A'] is stable the endless version is one linear solve, and with Σ and the way held a row changes the block matrix by rank two at most: O(r²) a row after O(d² + dr) for the write. If Σ is learnt too, keep its unnormalised sum and put the scale next to S; the change is then rank two but for the scale, which moves by order 1/n. This endless number is first order only (see below).
- *Check* (r = 4, a million bodies): at 20 turns the mean body misses the honest worth by .0155, .063 and .305 as the covariance goes 1 : 4 : 16; the pair misses by .0003 (all simulation error), .0045 and .128. So it removes nearly all of the bias when doubt is small, 93% in the middle, 58% when the spread of the worth itself has become large. It is an approximation and *fails when doubt times turns is large*.
- *A warning the agent can compute* (Astra; pairings checked by hand). With R = (I − zA)⁻¹, U = R S R', q = s + zT R b, the pair misses to leading order the coefficient of z^{N−1} in z³[U T U + tr(TU) U] q/(1 − z). In the check above, largest entry, it gives .003 where the pair is off by .004, and .045 where it is off by .09. So a large value is a warning, while a small one proves nothing about the orders beyond.
- *An endless honest worth may not exist.* With pay 1 a turn and a Gaussian gain γZ the terms grow like (2k − 1)!!(γ² Var Z)^k and the sum diverges for every γ > 0. A Gaussian belief always leaves some chance of a body that blows up. So the life must be finite, or the belief must know that the body is stable with a margin, or that pay is bounded with γ < 1. Stable in every body is not enough: with a decay uniform on (0, 1) the mean of 1/(1 − decay) is infinite.
- It is the worth of a way that does not learn from what it meets.
- *One act, then this way* (referee, by hand): x'M(1, v̄_n) + x'CD p̄_n, with no projection α. Exact with the exact p̄_n.

**The same worth exactly, for any finite life** (Astra; checked by simulation, and by the referee against exact sums). With R, U, q as in the warning above and u = Rb, as a power series in z,

    (1 − z) Σ_{n≥1} z^{n−1} v̄_n = u + Σ_{j≥0} z^{2j+1} j! [y^j] { det(I − 2y UT)^−½ (I − 2y UT)⁻¹ U q }.

- *No determinant is needed* (checked by number): write the j-th term as z^{2j+1} W_j q with W_0 = U, W_{j+1} = U[2(j + 1) T W_j + tr(T W_j) I]. All lives up to N turns cost O(N²r³) time and O(Nr²) memory, with R applied turn by turn as a recursion (multiplying the series out costs a factor N more). Astra also gives a bound on the pair's error from a few norms, a scalar sum, exact when A, S and T are multiples of I; proved in proofs/ONE_BODY_MOMENTS.md and checked by number, not yet used.
- v̄_N needs only the terms j ≤ (N − 2)/2: plain arithmetic on r by r matrices, no draw and no path. j = 0 is the first-order part, j = 1 the warning.
- *Check* (r = 4, two million bodies; largest entry at 20 turns):

  | covariance | simulated | this formula | pair | mean body |
  |---|---|---|---|---|
  | 4 | 4.1496 ± .0006 | 4.1494 | 4.147 | 4.104 |
  | 16 | 4.378 ± .003 | 4.377 | 4.287 | 4.104 |
  | 30 | 5.031 ± .012 | 5.028 | 4.480 | 4.104 |

- *What it is.* The honest mean worth of a way that does not learn, when the body is linear in closed features and the belief Gaussian. With *The honest worth of an act from two place values* it gives the honest worth of any one act followed by that way.
- *What it is not.* (1) The worth of a way that learns: what the agent would do with later news is not in it. (2) A cure for a wrong belief. A Gaussian belief gives some weight to bodies that blow up, and over a long life those few can rule the mean: the formula then reports the belief faithfully, and the belief is what is wrong. A real body is bounded.
- Code: `checks/honest_worth_pair.py`, `checks/honest_worth_exact.py`.

**What learning is worth, and where it is already counted** (Astra; refereed, repaired). Let J_θ(w) be *all* the pay still to come from a declared family of later ways w. F_b = E_b J, w₀ its best, K = −F_b''(w₀), and u the change that a row y makes in the slope at w₀. The gain from choosing again after y is I_y = max F_{b_y} − F_{b_y}(w₀). If u lies in the range of K and the bend stays within a share ρ < 1 of K over the whole region both parabolas use,

    |u|²_{K†} / [2(1 + ρ)]  ≤  I_y  ≤  |u|²_{K†} / [2(1 − ρ)].

- So the mean gain from one row is ½ tr H to leading order, H = Cov(K^−½ u). It falls as the belief settles. All later turns enter through the one slope, with no sum over turns to add.
- *K is the bend of the whole remaining pay.* For a free best act at every place of a sufficient state it is Σ E J_i'(−Q_aa)J_i over the visits, J_i how the act at turn i moves with w. For an actor that does not see the belief it also holds the changed visits.
- **It must not be added on top.** The next place is itself the news. If each landing is valued by the best that can be done *with the belief that has seen it*, and pay follows from the landing, the gain is already inside and ½ tr H counts it twice. It is missing only when the landing is valued with the old belief; then the revaluation is missing too, and it can have either sign.
- *So nothing like a bonus belongs in the objective.* A critic of (place, belief), its landing valued after the write and at the best next act, holds the worth of learning by itself. The formula says how large that part is, and so when leaving it out is cheap.
- *Limits.* A regular inner optimum in one family. At limits on the acts use the same two parabolas over the allowed changes, with the slope ∇F_b(w₀) + u in place of u. Where two different ways compete, the gain can grow like |u| and not |u|², and this says nothing about it.
- *Its size without draws* (Astra; checked by hand). For a Gaussian belief with mean m and a row that lowers its covariance by T, let B_j be the j-th derivative in m of the believed slope at w₀. Then exactly Cov u = Σ_{j≥1} B_j T^{⊗j} B_j'/j!. The first term needs one mixed second derivative of the honest worth, once in w and once in m. The row's input and w₀ are fixed before the row, so that T does not depend on what the row says. The rest is at most ρ²[Cov g − B₁CB₁'], g the slope and ρ the largest share of any direction's doubt that the row removes; a row that settles a direction at once has ρ = 1.
- *All rows together.* For one fixed task let D(b) = E_b max_w J − max_w E_b J, what full knowledge would add. The gain from each row is D before less the mean of D after, so the total never exceeds D(b₀). Fixed task means the same J throughout; pay already received leaves J, which changes the task. Where one setting serves several uses, dropping a use need not lower D, as two uses may have cancelled (θw and −θw together have D = 0). When the task itself changes, as when a life enters new ground, there is new D to gain and no such limit.

**Bodies that blow up: the belief is at fault, not the average** (Astra; refereed, repaired). If the features φ are bounded and closed under a way, every real body's B satisfies sup_s |φ(s)'Bv| ≤ sup_s |φ(s)'v|, because landings only average. So with bounded pay no real body's worth over N turns exceeds N times the largest pay, and a mean over real bodies cannot be ruled by explosions.

- A Gaussian belief over B with any spread in a direction places can show breaks this, whatever its size: a Gaussian number cannot stay within bounds. If the chance is tiny and the life short, the effect on the mean can still be negligible. The huge moments come from that law and not from the honest mean.
- *What is allowed:* landings whose mean features lie in the closed convex hull of the features places can have. That is support for the belief, from what a landing is. It is needed at every place and is not enough by itself: the mean pay must be bounded too, and a body in the hull may still be physically impossible. *What is not:* cutting off large values, taking a median (another objective), or multiplying in "the tape stayed bounded", which the rows' own likelihood already holds.
- *The price.* A belief with exactly that support has no closed form known to us (a smaller bounded one has, next section). Where physics gives a map from free coordinates to valid landings, the write can stay exact in those coordinates, but worth is then no longer linear in the features. This is one of the real gaps between the exact linear answer and HalfCheetah; features that are not closed, clipped acts and a way that learns are others.

**Which features?** (Astra; refereed, repaired)

- *Forecast scores of different features cannot be compared.* Shrink a feature by ε and its log density rises by −log ε with nothing better forecast. Score the same physical landing for all, change of variables included. When features lose part of the landing there is no change of variables, and each model needs a full law of the raw landing.
- *Unknown features are part of the unknown body.* The coherent belief is over features and body together, and worth is averaged over both. Taking the best-scoring features as known can leave an error of the first order: two feature maps that forecast every old row alike, with opposite slopes at an act never tried, score the same, while the honest slope there is 0 and either choice says ±1. A network runs this risk, since its features are chosen by its rows. How large the error is there has not been measured.
- *One belief for all ways* exists in a finite linear form exactly when the outputs (pay, γφ_π(landing)) of all of them lie in one finite span, and E[Y* | s, a] is itself linear in the inputs: Y_π = L_π'Y* gives M_π = M*L_π, Σ_π = L_π'Σ*L_π, C unchanged. Features η(s) ⊗ (1, a) with acts linear in ξ(s) do it, if pay is linear in (1, a) too. A known cost in |a|² must be added by hand or given its own features, a ⊗ a in the inputs and ξ ⊗ ξ in the outputs. Acts clipped at their limits in general do not. A belief over the raw landing always serves every way, but worth is then not a linear read of it.

**A belief with bounded support that still has the closed form** (Astra; checked by simulation; refereed, repaired)

Take a body whose landings have no noise, as in HalfCheetah given place and act, and which is linear in the features. Let the belief be uniform on an ellipsoid: Θ = M + C^½ U Σ^½, U uniform in the unit ball of its m free numbers. C and Σ are now shapes, not covariances (the covariance is theirs divided by m + 2).

- *The write stays exact.* For a row X → Y with k outputs, S = X'CX, e = Y − M'X, h = e'Σ⁻¹e/S:

      M ← M + CX e'/S,   C ← (1 − h)(C − CXX'C/S),   m ← m − k.

  A section of a ball is a smaller ball. S = 0 with e = 0 says nothing new; S = 0 with e ≠ 0 refutes the features. After d independent rows S is always 0, so a noiseless closed body is then fully known: with 257 features, 257 independent rows settle the belief or refute it. The density of a row before it is seen goes as (1 − h)^((m−k)/2).
- *It can be proved wrong by a row,* which a Gaussian cannot: h > 1 means no body in the ellipsoid gives that landing.
- *Uncertainty left depends on what was seen,* not only on where: a surprising row (h near 1) leaves a small ball. In a Gaussian belief of known noise the write of C does not see Y at all.
- *Worth, all orders:* the formula above with the shapes for S and Σ, and the j-th term divided by (m+2)(m+4)…(m+2j+2). Nothing else changes, nor does the cost.
- *Check* (`checks/bounded_body_belief.py`; r = 3, m = 12, two million bodies): at 20 turns, simulated .3333, .0367, .5931 (± at most .0007), formula .3330, .0365, .5928. With a wider ellipsoid that holds unstable bodies, −4.26, 8.82, 3.35 (± at most .13) against −4.40, 9.00, 3.36. The write and the law of h agree with kept draws.
- *Limits.* For any finite life the mean worth is finite and bounded. It stays within N times the largest pay only if every body in the ellipsoid is itself possible. One small enough for that may leave out the true body, and the uniform weight is an assumption, not a finding. With noise the write is no longer closed. With features that are not closed, h > 1 will come: the honest reading then is that the features are wrong, not that the ball should be widened by hand.

**The same with every contraction in the belief** (Astra; checked by simulation; refereed, repaired). The ellipsoid above can leave out possible bodies without need. Let U instead be uniform over *all* d by k matrices of operator norm at most 1. The body itself is a contraction only for suitable M, C and Σ.

- *Write,* exact row after row: M as above, C ← C − CXX'C/S, Σ ← Σ − ee'/S, d ← d − 1. A row's density goes as (1 − h)^((d−1)/2). Here the news shrinks the shape of the *landings* along the miss it showed, not the whole ball.
- *Worth, all orders:* the j-th term divided by m(m+2)…(m+2j), m = d + k + 1 at the present d. This holds for the products along one way. It is not a rule for all moments of U: in the expansion of tr((OB)^2l) only hook shapes appear, and the mean over O keeps only even rows, which leaves the single row.
- *Check* (`checks/bounded_body_operator.py`; r = 3, a million bodies): at 20 turns −1.636, 3.217, −.361 (± at most .006), formula −1.639, 3.222, −.362. Law of h and the write checked on a 2 by 2 ball drawn by rejection.
- *When is this the right support?* When the features of real places fill a ball or an ellipsoid (a constant feature apart; the map may also shift the others). In general the right size of a coefficient vector is sup_s |φ(s)'v|, and the ball is neither enough nor needed: with one-hot places, "both places go to the first" is a real body of Euclidean norm √2, while −I has norm 1 and is impossible.

**When the features miss something, the miss is not noise** (Astra; refereed, repaired)

Let the landing be M'x + e(z), e one fixed unknown function of place and act z, the world itself without noise.

- *The write,* for any prior: condition on F(z_i) = Y_i. A repeat of the same z then says nothing new.
- *Calling e noise makes a belief sure of the wrong thing.* Place A shows θ + e, place B pays θ; θ and e are independent, standard, fixed for life. After n visits to A, all showing y, the right belief about B has mean y/2 and variance ½, for every n. With e called fresh noise it has mean ny/(n+1) and variance 1/(n+1), while its true mean square error is (1 + n²)/(n + 1)². The true error grows to about √n of its stated widths. At A itself the same belief may be too wide.
- *What more rows can cure.* For a fixed way, a fixed comparison J of finite variance and m_i = E[J | H_i],

      Var(J | H_n) = E_n Σ_{i≥n} (m_{i+1} − m_i)² + E_n Var(J | H_∞).

  The first part is what this way of living will teach. The second no length of it will. The split belongs to the way: another way teaches other things. It says nothing when the truth lies outside the prior's support.
- *The error of a claim along a walk.* For any fitted continuation h̃ with end value 0,

      J − E h̃₀(s₀) = E_true Σ γ^i [pay_i + γh̃_{i+1}(s_{i+1}) − h̃_i(s_i)],

  and if h̃ = φ'v solves the mean body's own equations, each bracket has mean e_pay(z) + γe_φ(z)'v_{i+1}. So on a walk that was lived the way it is judged, the miss is read off directly, one draw a walk (averaged over the act for a random way). The rows give only the sum M'x + e; how it splits is part of the prior.
- *A walk not lived cannot be read by putting in the mean miss,* because the places it visits depend on the same e. x' = θx, θ = ±1 with equal chance, start 1, pay x₂ at the end: the mean body gives 0, and every body gives 1.
- A Gaussian write by formula needs a kernel; conditioning itself does not. Which places count as alike is part of the law, to be scored on the same physical rows, and is not ours to set.

**Features that miss nothing** (Astra; refereed, repaired)

- *They exist, with nothing installed.* Take a place as its own point mass. Every body then moves mixtures linearly, keeps chance, and never enlarges a value. For one body, one way and one pay r, the smallest closed set of tests is the closed span of r, Pr, P²r, …
- *They teach nothing by themselves:* a row at one place says nothing about another. What carries a row to unvisited places is the joint law over bodies, and nothing else.
- *No space of a fixed bounded kernel is closed under every body.* For any kernel of bounded size on infinitely many places, with some function in its space that tells two places apart, there is a sure body that takes that function out of the space: let blocks of n places go to the two in a pattern of signs, and the norm it would need is at least of order √n for every n. Closure needs something true about the body, not a richer kernel. (That body is as rough as one likes; this does not show that a kernel fails on smooth ones.)
- *So the work is in the law over bodies.* A network's weights with their prior are one such law, its features learnt with the body. What it lacks is an honest account of what the weights leave open.

**What later learning is worth, to first order** (Astra; the premise on rank is the lead's; refereed, repaired)

All that is unknown is fixed for life: θ = m + √t ξ, ξ Gaussian with covariance P. Rows are noiseless and linear in θ, and the life is finite. The told best act is unique, inner, with K_i ≥ κ > 0. U, Q are three times smooth near the nominal way and grow at most polynomially in θ. The rank of the rows *taken together* (of A_iP_i) is constant for all ways near the nominal one, and their nonzero singular values stay above a fixed size. The best act beats distant acts by a fixed margin, uniformly over places. The dynamics, the nominal way, K, L and what a turn shows are Lipschitz in place and act (a turn that shows θ₁ + √|a| θ₂ can give an error of order t^{4/3}). U_i, Q_i are the best worths of an agent *told* θ. At the nominal best act K_i = −Q_aa, L_i = Q_aθ, B_i = L_i'K_i⁻¹L_i. Along the nominal way P₀ = P and P_{i+1} = P_i − P_iA_i'(A_iP_iA_i')†A_iP_i, A_i what turn i shows. Then

    V*(x, b) = U₀(x, m) + (t/2)[ P:U₀,θθ − E Σ γ^i P_i:B_i ] + O(t^{3/2}).

- *Full proof:* `proofs/FIRST_ORDER_WORTH_OF_LEARNING.md` (Astra; refereed).
- *A smaller error.* If everything is four times smooth near the nominal way, with the best act on one smooth inner branch there, the error is O(t²): t enters through √t, whose sign cannot matter. Three derivatives are not enough.
- *How much of the belief must be kept.* For a linear Gaussian body whose rows and pays (pays too, even if not shown) span d directions, the mean and covariance on that span are enough, with the known noise, task and time left. A continuous summary that must give the worth of *every* such task needs all d + d(d+1)/2 numbers. One given task can need far fewer.
- *Why.* For any way, worth given θ is U₀(x, θ) less the sum of what each act gives up against the told best, which is ½|a − a*_θ|² in K_i. The best an unsure agent can do at turn i is to leave ½ t P_i:B_i.
- *The gain from answering to what the life shows,* against an actor that puts m into the told policy for ever, is (t/2) E Σ γ^i (P − P_i):B_i. First order in the uncertainty, not second.
- *It counts uncertainty about the best act, not about pay.* An unknown level of pay can be wholly learnable and worth nothing.
- *Why Gaussian:* θ₁ = ±√t and θ₂ = ±2√t fair coins, a row showing their sum gives θ₁ away: gain t/2, where the formula gives t/10. For other laws P_i must be the true conditional covariance.
- *With fresh noise the order changes.* θ₁, θ₂ independent, variances tp and tq, a landing shows θ₁ + θ₂, the last act pays aθ₁ − a²/2: worth tp²/[2(p + q)]. With noise of variance R > 0 it is t²p²/[2(R + t(p + q))], second order. So calling a fixed miss noise misprices learning. At a fixed size R it lowers the order, and learning looks worthless where it is not. At the miss's own size tq one row is priced right, and n repeats are priced tp²/[2(p + q/n)], more than they are worth: they are worth no more than one.
- *Not linear in P,* as the example shows, since P_i is not. A critic of it needs (place, P). Given what every turn of the life removes, a matrix critic on place alone prices all the later uses to this order.
- **A premise that matters: the rank of what a turn shows must not jump near the nominal way.** Let turn 1 pay −a₁²/2 and show a₁θ, and turn 2 pay a₂θ − a₂²/2, θ of mean 0 and variance t. The nominal act 0 shows nothing, and the formula gives the lesson no worth. Any a₁ ≠ 0 shows θ, so the best worth is t/2, first order, approached as a₁ → 0. In a world without noise, an agent that repeats itself exactly can lose first-order worth that departures as small as one likes would give. With noise R the gain is ½(√t − √(R/t))² when t² > R, and nothing below that. So the departure comes out of the objective, with its size, and vanishes when it is not worth it.
- **When the rank can jump, departures are paid for in the same coin** (Astra; checked by hand). Let μ_i, P_i be the mean and covariance of ξ given the actual past, and d_i the act less the nominal act at the actual place, divided by √t. What a way gives up against the told best is, to first order, t/2 times

      E Σ γ^i [ P_i:B_i + |d_i − K_i⁻¹L_iμ_i|²_{K_i} ].

  At each small t the best worth is the mean told worth less t/2 times the infimum of this whole sum over ways, with error O(t^{3/2}), also when ranks jump. No way need attain it. The infimum itself need not settle as t → 0: a smooth reading whose direction keeps turning near the nominal place makes V*/t swing for ever. It is not the envelope of P_i alone, which would take information as free. With constant ranks it is the formula above.
  - *Example.* θ₀, θ₁, θ₂ independent, variance t. First x = θ₀ is seen. An act a costs a²/2 and shows aθ₁ + xθ₂. The last act pays cθ₁ − c²/2. With X = x/√t the gain is (t/2)(1 − |X|)₊², on average (t/2)(.25). The nominal act gives 0, and taking information as free would give all of t/2.
  - So a departure of the size of the uncertainty itself, √t, is part of the first-order answer. The term P_i:B_i asks for news, the second asks to act on the present mean, and the balance has no weight to set.

**A critic for the worth of knowing** (Astra; refereed, repaired). In the setting of the last section, with constant ranks, let W be a matrix for each place, 0 at the end, along the nominal way:

    W_i(x) = B_i(x) + γ E[W_{i+1}(x⁺) | x].

It says how much the best acts still to come depend on each direction of the unknown. With ΔP_i = P_i − P_{i+1}, what row i removes,

    first-order gain from learning = (t/2) E Σ γ^{i+1} ΔP_i : W_{i+1}(x_{i+1}).

- *Why.* Swap the two sums in Σ γ^j (P − P_j):B_j: what is removed once is used at every later turn.
- *So the worth of learning splits in two:* what the row removes, which is the memory's own write, and W at the landing, which is learnt by the same one-step equation as any critic. W depends on place, turn and m, but not on P; when m moves, W must move with it. W is a matrix, not a number, and the product must be averaged jointly. This shares out the gain of the whole life. It is not what would be lost without row i, since a later row may show the same; that has its own one-direction recursion (ONE_AGENT.md, "What a row's news is worth later").
- *Error of a fitted Ŵ:* with ρ_i = B_i + γE Ŵ_{i+1} − Ŵ_i, true first-order gain less fitted is exactly (t/2) E Σ γ^j (P − P_j):ρ_j. With P̂_j also wrong (P̂₀ = P) it is (t/2) E Σ γ^j [(P − P̂_j):ρ_j + (P̂_j − P_j):B_j].
- *What it costs, and the open part.* With D_i = ∂a*_i/∂θ at m, B_i = D_i'K_iD_i: how the *told best act* moves with the unknown, through the whole told continuation, and how sharply worth bends in the act. In a declared linear family it can be computed. Levels of worth do not fix it: pays aθ − a²/2 and θ²/2 − a²/2 have the same told worth, with B = 1 and B = 0. For a network it means the change of the best act with the weights of the body, which we do not have cheaply.
- *This is a reading, not a term to add to the pay.* A value conditioned on the belief already holds it.

**How unsure is a network of its own claim, features included?** (Astra; refereed, repaired). F(w) is what the network says of all rows lived, J its derivative in *all* weights, g the whole derivative of the claimed contrast (any refit included), C the local prior covariance, R the row noise.

    σ² = min_c { |C^½(g − J'c)|² + c'Rc }.

- *In words:* explain the claim's derivative by the rows' derivatives; what cannot be explained is the uncertainty. With R = 0 its root σ is the largest change of the claim, to first order, over weight changes in the prior's unit ball that leave every row's forecast as it is. It is one least-squares problem, with products by J and J' only.
- *When it is honest.* Exact when all is linear and Gaussian, noise included. If the conditional weights are Gaussian with covariance P, |P^½E∇|² ≤ Var ≤ E|P^½∇|²; the derivative at the mean alone is neither bound (w² has slope 0 there and variance 2; sin 2w has squared slope 4 and variance .50). On curved exact rows, for any c, the sd differs from |P^½(g − J'c)| by at most (H/2)√E|z|⁴, with P the true conditional covariance, z = w − w₀ and H a bound on the second derivative of the claim less c'F between w₀ and the fits. This does not bound the error of σ, which uses C: bent rows can make P much smaller with H = 0.
- *What it misses.* Fits away from w₀, whether cut off from it or joined to it by a curved valley (exact row |w|² = 1, claim w₁, w₀ = (1, 0): σ = 0, true sd .71). For two families of features with chances p and 1 − p the variance gains p(1 − p)(μ₁ − μ₂)². If the older and newer features were the only two, and their gaps of .29–.96 on real lives were μ₁ − μ₂, the term would add an sd of at most .15–.48. Their chances are not known: two moments of one training are not two draws from a belief.

**Can the agent's own moves show how its best act depends on the unknown?** (Astra; refereed, repaired). Fix the place, turn, task and allowed act *before* a row comes. Let d be the actor's act there after the row less before it, Δ the change of the believed mean, T = E[ΔΔ'], R = ∂a*/∂m the response of the told best act, and e₊ the actor's distance from that act after the row. Averages are under the belief's own forecast of the row, so the news has mean 0; the act before the row is known. Then

    E[dΔ' | past] = RT + E[e₊Δ' | past] + E[(bend of a* along Δ)Δ' | past].

For Gaussian news the second-order bend averages out.

- The actor's error *before* the row drops out, because the news has mean 0. What is asked is that its error *after* the row is unrelated to the news.
- *It reads R only along what the rows open.* That is what the critic for the worth of knowing needs, as the products R·T.
- *Without waiting for rows:* write the row as its forecast plus S^½z and take the derivative of the actor through its own update in z. An actor that always sits at the best act gives R G, G the same derivative of the mean, GG' = T.
- *Lag spoils it.* An actor that goes a share η of the way shows ηR, and the squared use is too small by η². Seen j − i rows later the factor is 1 − (1 − η)^{j−i}, since later news is unrelated.
- *It cannot check itself.* A critic with wrong features gives its own response, possibly of the wrong sign, and the co-movement comes from the same critic.
- *More life does not always make it sure.* The news of a whole life is bounded, Σ E Δ_i² ≤ the first variance C₀. If each *change* of the actor carries its own fresh Gaussian error of variance σ², so that errors add up, the tape holds on average at most C₀/σ² of information about R at that place, however long. If instead the act is redrawn around its aim at each step, waiting averages the error away and there is no such limit. If the error of a change shrinks in proportion to the news, the reading improves as n^−½, only in directions the rows keep opening.
- *A one-sided reading:* for a guess U of the response, U and K fixed before the row and not chosen on it, 2⟨UΔ, d⟩_K − |UΔ|²_K has mean tr(R'KRT) − |(R − U)T^½|²_K, when the error after the row is unrelated to the news and R is linear. Unlike |d|², it does not count the actor's own noise as learning. It is one-sided for the actor's *own* response: one that overreacts, or follows a wrong critic, can be credited too much.

**Bodies that are possible and fixed at once** (Astra; refereed, repaired). A belief in which every body sends a place to a law over real landings cannot blow up if pay is bounded there. Two warnings and two examples:

- *It does not make the mean body good enough, at any order.* Three places in a ring, each landing x + θ mod 3, θ fixed and uniform on {0, 1, 2}. The mean body sends every place to the uniform law and forgets the start at once, and it is right about each of the first two landings taken alone, though not about the two together. After three steps every body is back at the start: pay for being there is 1, the mean body says ⅓. Rings with a prime number n of places agree with it for n − 1 steps, and fail at step n.
- *A landing drawn afresh at each visit from an unknown law is a noisy body:* there repeats teach. In a sure body the whole map is drawn once, and a repeat says nothing new.
- *Exact, cheap and too poor:* landings of distinct inputs drawn from one unknown law G with a Dirichlet prior of mass α and base H. A known input repeats its landing. A new one lands by (αH + Σ over distinct inputs δ)/(α + n), n the number of distinct inputs. It treats all new inputs alike, which a body is not.
- *Exact and richer:* where physics gives a known invertible map T_z from free numbers to possible landings, put the belief on one fixed function f and let the landing be T_z(f(z)). A row fixes f(z) = T_z⁻¹(y), its density with the Jacobian. For a Gaussian f this is the usual noiseless write. The mean worth is then no longer closed.
- *The first correction to the mean body, for any belief of valid bodies.* One supplied way, finite life, P and r the mean landing law and pay under it, D = γ(P_θ − P), e = r_θ − r, R = (I − γP)⁻¹, v = Rr, b = e + Dv. Then

      E v_θ − v = E[R D R b] + E[R_θ D R D R b].

  The first part joins two misses of the *same* body, with the mean continuation between them. Drawing a new body each turn loses it. The rest is at most Hγ²L² E[h d (osc e + γdL osc r)], H = Σγ^j, L = Σ(γρ)^j, ρ the mean body's contraction, h and d the largest total-variation change of a landing and of its differences (half the summed absolute difference, so h ≤ 1, d ≤ 2; ρ the largest over turns). It is loose: at most .6% of it was used in 30 random small cases. The correction can miss everything: on the ring of three all terms with two misses are 0 and the whole gap of ⅔ is in the rest.
- *For a sure body with spread-out doubt that bound does not shrink with the doubt:* h stays 1 however close the landings are. A finer distance needs something known about how smooth later worth is.
- *A row moves the choice between two ways only if the mean of their difference J, given the row, is not constant.* It can still teach the size of J, which matters for what a later row is worth. Valid bodies alone give neither. Two beliefs that agree on all lived landings and put opposite landings elsewhere score the same until a row tells them apart: the link must be in the law before the rows can grade it.

**How much should a miss seen now change what is thought of an earlier act?** (Astra; refereed, repaired). This is what λ in generalised advantage estimation (GAE) sets by hand.

For a contrast A fixed in advance, with m_i = E_i A, δ_i the one-step miss of a fixed critic, η_i = δ_i − E_i δ_i the part not foreseen:

    m_{i+1} − m_i = k_i η_i + u_i,    k_i = Cov_i(A, δ_i) / Var_i(δ_i).

- *So the weight is a share:* how much of the miss's surprise is about A. It comes from the belief. It can be negative or above 1, it is 0 for a known repeat, and nothing makes it a power of the time between. It must be fixed before the row and multiplies η_i, not δ_i.
- u_i is news in the landing that the number δ_i loses. It is 0 when all is Gaussian and linear and δ_i holds all the news. Using weights w_i instead costs exactly Σ E[(w_i − k_i)²Var_i(δ_i) + u_i²] in squared error.
- *Example without any noise.* Act a = ±1, then b = ±1 at random, pay aθ + bξ; θ and ξ fixed, independent, variances v and s². The first act's advantage is γaθ and the miss is aθ + bξ. The right λ is v/(v + s²). A fixed λ can be worse than that by any factor. Seeing the same a with the other b shows θ exactly.
- *The walk's sum of misses reads Q(s, a) − h(s).* The advantage also needs V(s) − h(s), which drops out only when acts at the same place are compared. And a row already written into the belief is not fresh evidence a second time.

- *When the actor has moved since.* For a target way π fixed in advance and a walk lived by changing ways, the first act the same, per body

      E Σ_{i≥0} γ^i δ_i − (Q^π(s, a) − h(s)) = E Σ_{i≥1} γ^i A^π(s_i, a_i).

  With small moves of the mean act near an inner best act this is second order in the moves (a change of spread gives first order), but there is no step size in it, and a close act at a switch can cost a whole future. In a right belief the lag needs no cap: it enters the share, Cov(A, L)/Var L for the lagged label L less its mean. A return label is not unbiased once π was chosen on the same rows.

**In a sure world the value equation itself has no noise** (lead; refereed, repaired). For one way π, with the mean over the next act taken over π itself and not over the one act drawn,

    pay_i = Q(s_i, a_i) − γ E_{a'~π} Q(s_i', a')

holds *exactly* at every row for the true Q of π. Each row is one exact linear fact about one unknown function. A belief over Q can be conditioned on it directly. It needs the full state, raw pay or one fixed scale, the act the world really received, one frozen π with its input scaling, the last real landing at a time limit, and pay = Q at a true end. At γ = 1 without a true end the level stays open. (Hopper and Walker2d show speeds cut at ±10, so there the fact is not exact.)

- No product of bodies appears and the features need not be closed. The multi-step weights k_i come out of the conditioning; λ is replaced by the law's own ratio of act part to place part, which must be earned on rows.
- **The mean can still blow up, and the sd will not say so.** Place 1 pays 1 and leads to place 2, which pays 0 for ever; features say Q = (w, 2w). At γ = .51 the one row gives (−50, −100) with sd 0; the truth is (1, 0). The sd never exceeds the prior's. |mean − Q| ≤ sd·‖Q‖ holds with ‖Q‖ the size of the true Q in the law's own measure, so what is needed is a law that finds the true Q ordinary. The sign of trouble is y'G⁻¹y/n far above 1, y the pays and G the covariance of the rows.
- **The mean over acts must be the same act draws at every landing.** a' = g(s', z_j) with stored z_j is itself a way, and the facts are exactly true for it. Fresh draws make each row a little false, and G⁻¹ enlarges that: in a small known world the error over sd went from .5/1.4 to 15/.8 at γ = .99.
- *Coherent for one π:* draw any body, draw Q apart from it, let pay be what Q needs. That law says landings tell nothing about Q and leaves out what is known of the pay rule. A fresh prior for each new π, chosen after the rows, is not one belief, and its sd does not cover the optimism of having picked π.
- *Forecasts of held-out rows judge it weakly:* a level error c shows only as (1 − γ)c. Judge differences between acts on walks really lived.
- It is not the usual squared miss with a moving target: both sides of the row are the unknown. In a noisy world the fact holds only on average, and this use would be biased.
- It reads rows of any age, under any acts, for the present π. When π moves the facts change with it: the same rows, reread with the new mean over acts. No belief over one Q says how Q for π and for the next π go together; that link is the body.
- What it still needs is the law over Q: which places count as alike. The rows do not settle that (see the older and newer features on real lives).
- **What a belief over Q alone leaves out** (Astra; refereed, repaired).
  - *Where one lands is news too, not only what it pays.* The row is pay = v'Q with v set by the landing, and how likely that v was may depend on Q. Treating v as given changes the mean of any target A by Cov_q(A, l_v)/E_q l_v, l_v the density of v given Q, q the belief written with v as given. Zero when l_v does not vary with Q. Example: one act pays 0 and lands by a hidden sign, the other act pays that sign. The first landing tells the second pay, while the row says 0 = 0.
  - *One Q does not say what a new way is worth.* A root goes to L or R by a hidden sign; act a pays a at L and −a at R. For the way that always acts 0, Q is the same whole function in both bodies, yet a change of the last act from 0 to 1, at both places, is worth ±γ.
  - **But the slope at the present way can be read on the present walk.** J' = Σ_i γ^i ∂π Q^π(s_i, π(s_i)) over the places the present way visits (with random acts, the mean over acts at each place; one walk is one draw). A walk lived with π gives those places, and Q^π gives the slopes. So for an agent whose walk is its present way, a right Q^π and its own places are enough for the first-order step. What is missing is only other ways' places and other starts, and the bend. If π moves during the walk, the places are no longer quite its own.
  - *What the rows of one walk leave open.* Let g be a change of Q that every row allows, h_i its mean over π's acts at place i, b_i = g(s_i, a_i) − h_i its part special to the act taken. Then h_i = γ^{n−i}h_n − Σ_{j≥i} γ^{j−i}b_j. A wrong tail fades with distance, but a new unknown b can enter at each row. On a walk with no spread in the acts and a true end, all levels are fixed exactly, also at γ = 1, and the rows alone say *nothing about the slopes in the act*. Only a tie in the law between level and slope can (Q = w(s + a): the levels give w). Otherwise what teaches the slopes is that the acts vary, together with what ties places together.
  - *What must be stored.* With Q linear in whitened Gaussian weights: the mean and the projector on what is still open, one rank-one write a row. The variance of the lived slope is |P l|². One last question needs two numbers. To go on updating even one question exactly, a rich span of dimension d with r still open needs at least r(d − r) numbers in a continuous summary, if any next row is possible: no small exact summary exists without more structure.

**How fast can one walk teach the slopes in the act?** (Astra; refereed, repaired). n different places on one walk, true end, one present way, acts leaving its mean by independent e_i of covariance V, given and not chosen. Q at place i is h_i + e_i'L_i g less a known bend; the levels h_i are unknown, the slope numbers g shared. The rows then say exactly

    y = Bh + Dg,   B = I − γ·shift,   D_i = e_i'L_i.

For Gaussian levels of covariance H and a prior C on g, the covariance left is U = (C⁻¹ + D'B⁻ᵀH⁻¹B⁻¹D)⁻¹.

- *The noise is what is not known of the levels,* not anything in the world. If places tie the levels down, the slopes come quickly. If the levels can imitate Dg, they do not come at all.
- *Later departures help the earlier rows.* With independent levels of variance s², a departure at place j enters every earlier equation, and its evidence counts 1 + γ² + … + γ^{2j} times. If instead each *pay* carried its own fixed error, the factor would be gone.
- *The rate.* With *independent* levels of variance s², n at least 2m + 2, and m act numbers sharing one slope over all n places and little known before, the variance of the slope (V = 1) is s²[(1 − γ)/n + m/n²] up to a fixed factor, and not s²/n. Other laws with the same level variance moved it up to four times either way in one test.
- *Check* (`checks/slope_rate.py`): that law times 1.0 to 4.8 over m = 1, 6, γ = 0 to 1, n = 50, 1000. At γ = .99, n = 1000 and six act numbers the variance is 25 times less than s²/n.
- *With d separate groups of n/d places the rate holds for each group.* So how much is shared between places decides the speed, and that is again the law.
- *As the acts spread less, V → 0,* the variance in g's own units grows as V⁻¹.
- *Proof in short.* Rotate time so that the precision is τ⁻²I + s⁻²Σ λ_j z_j z_j', z_j independent standard normal, λ_j the falling eigenvalues of B⁻ᵀB⁻¹, within fixed factors of n²/[j + n(1 − γ)]². Above: keep only the first k = max(2m + 2, n(1 − γ)) terms, each at least λ_k, and E[(Σ z z')⁻¹] = I/(k − m − 1). Below: drop the span of the first m/2 of the z_j and use Jensen on the rest, whose λ sum to at most a constant times n²/[m + n(1 − γ)]. Needs n ≥ 2m + 2 and Gaussian acts, so that turning time leaves the z_j independent.
- *As V → 0:* if the levels are known, or are fixed by finitely many unknown numbers with enough rows to part those from the slopes, any spread of the acts, however small, reads the slopes, up to an error of the bend times the spread and of the number precision over the spread. With an unknown level at each place it does not: one act a place is not a difference of two, and the information goes to 0 with V.

**The trace comes out of the belief** (one-row write: Astra; one hidden level and the closed form: lead; refereed, repaired). Same walk, no error in the rows themselves. Let the unknown levels be tied along it, correlation ρ from one place to the next.

- *The exact write needs one more unknown than the weights:* the level of the present place (d + 2 more stored numbers). Hold the joint belief over (g, h_i). At a row: let h_{i+1} = ρh_i + new part, condition on y_i = h_i − γh_{i+1} + D_i g with no noise, drop h_i, go on. Cost O(d²) a row. It equals the batch answer to rounding. *The covariance between the weights and the present level is the trace of past departures* times the weights' own covariance U: on a long walk Cov(g, h_i) = U·(γ − ρ)/(1 − γρ)·Σ_{j≥1} γ^{j−1}D_{i−j}. So the trace is part of the belief, not a device.
- *The credit it gives.* For γ < 1 and many more than 1/(1 − γ) turns from the start, a surprise now (what is left of the miss after all earlier rows), against the row itself as 1, counts for the departure j turns back by

      (γ − ρ) γ^{j−1}.

  Why: the misses' noise is (1 − γB)/(1 − ρB) of white noise, B one turn back, and undoing that gives 1 + (γ − ρ)B + (γ − ρ)γB² + …
- *What the tie does.* A stronger tie, up to ρ = γ, makes credit smaller at every distance with the same slow fade γ. The size of the level variance does not change it. At ρ = 0 it is λ = 1. At ρ = γ there is none. Beyond that each credit is slightly negative and together they matter: the total, the row included, is (1 − ρ)/(1 − γ), so a steady departure cannot be told from a steady level as ρ → 1.
- *What λ does.* Give each row its own independent error of variance σ² (what the critic cannot say about that row alone). At ρ = 0 the credit is then exactly (γλ)^j, with θ = γλ < γ the root of θ/(1 + θ²) = γs²/(s²(1 + γ²) + σ²). At γ = .9, σ²/s² = 0, .1, 1, 5 give λ = 1, .78, .40, .15. **So λ stands for row error against unknown level, and has a value set by the belief.** The tie ρ is a second thing that λ alone cannot say. (TD(λ)'s trace is the near relative; GAE uses raw misses of a fixed critic and does not divide by what is already known.)
- *What is known already.* Untied levels give the noise model of Gaussian-process TD (Engel, Mannor, Meir), whose whitening gives whole returns, and LSTD(λ) is known to answer to a choice of that noise. Carrying a hidden level is ordinary filtering. Added here: the noise read as fixed unknown levels, the tie ρ, and the credit to act slopes. We did not find these stated, after a short search.
- *Within this form nothing is set by hand;* the form, one chain, is. ρ and the level variance belong to the law and are scored by the rows' own likelihood.
- *What other writes lose* (`checks/exact_row_trace.py`, `checks/level_state_write.py`; six act numbers, 1000 rows, γ = .99, mean square error of the slope):

  | tie ρ | this write | its own variance | least squares, misses as noise |
  |---|---|---|---|
  | 0 | 3.1e-5 | 3.8e-5 | 1.9e-3 |
  | .5 | 1.1e-4 | 1.0e-4 | 8.0e-4 |
  | .9 | 1.4e-4 | 1.5e-4 | 2.0e-4 |
  | .99 | 2.0e-5 | 2.0e-5 | 2.0e-5 |
  | .999 | 2.4e-6 | 2.0e-6 | 3.8e-6 |

  At ρ = 0 a one-step rule of fixed rate .02 is left at 2.1e-2 however long it runs, some 600 times the first row. A falling rate would reach the last column at best.
- *Limits.* A made family: slopes shared by all places, one hidden chain of levels, π fixed, true bend known. A real critic's error is not one chain, and a place seen again breaks the chain. It says what the form of the write is, not how much HalfCheetah would gain.
- *For a critic Q = φ(z)'w + a level the acts share* (Astra; refereed). Hold z = (w, h_i), mean m, covariance P. With F = diag(I, ρ), e the last unit vector, x_i = φ(s_i, a_i) − γE_πφ(s_{i+1}, ·), H = [x_i', 1 − γρ], s² the variance of the new part of the level:

      S = HPH' + γ²s²,   u = FPH' − γs²e,
      m ← Fm + u(y_i − Hm)/S,   P ← FPF' + s²ee' − uu'/S.

  The credit formula is its steady state, for |ρ| < 1, γ < 1 and Gaussian levels, after the start has worn off. At γ = 1 use the recursion itself.
- **Where the chain fails: a place seen again.** Places A, B, A with levels a fixed function: the third level *is* the first, and the chain still gives it variance 1 − ρ². In general, if the levels are as assumed, a chain that leaves variance v where the old levels would leave v* loses ½[log(v/v*) + v*/v − 1] of forecast score at that row on average, without limit for an exact repeat. A gait comes back near its old places all the time, so on HalfCheetah this is the main case and not the exception: what comes back belongs in φ(z)'w, and only what does not belongs in the chain.
- **When the way moves, the old rows say something else** (Astra; refereed). V and Λ held fixed, prior mean 0. Rows stacked, X of rows x_i', V the covariance of the level misses, Λ the prior's precision, P = (Λ + X'V⁻¹X)⁻¹, m the mean. A small move of π changes X by dX and

      dm = P[dX'V⁻¹(y − Xm) − X'V⁻¹dX m],   dP = −P[dX'V⁻¹X + X'V⁻¹dX]P.

  - Without rereading rows this is possible only along directions of change known while the rows came in, by keeping their products too. For any other direction it is not: a row with x = 0 and pay y ≠ 0 leaves no mark on w, yet dx = ±1 moves the mean either way. So an agent whose actor moves must keep its rows, or lose something. For one life of 100,000 rows that is small.
  - It moves the algebra and not the body: one belief over bodies does not in general give the same prior on w and the same V for each π.
- **What one walk can and cannot tell about its own law** (Astra; refereed, repaired). With c = s²/(1 − ρ²) the row errors have covariances Γ₀ = c(1 + γ² − 2γρ), Γ_j = c(ρ − γ)(1 − γρ)ρ^{j−1}.
  - *ρ and s² can be learnt* from one long walk: ρ = Γ₂/Γ₁ (or ρ = γ when Γ₁ = 0), if the shared part is a fixed number of features that the rows keep exciting. This is not a promise for a network whose features drift.
  - *How far weights range beforehand cannot.* However many rows, they show one w. With a fixed number of weights whose scales are all free, two priors on w stay both possible for ever. If p weights share one scale and the rows fix them, that scale is learnt to about √(2/p) of itself.
  - *Nor, in general, what carries over.* With free weight covariance, part of the error can be moved between the weights and the levels without changing the chance of any row seen. The two then forecast differently at new places. No score on the rows decides it. This is what the older and newer features show on real lives, and it is why "optimal" is always optimal *for a law over bodies*.
