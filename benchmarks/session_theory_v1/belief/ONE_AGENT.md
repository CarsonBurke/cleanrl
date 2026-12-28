# One agent for one long life

*After the holes below were found, both wrote again: [SECOND_AGENT.md](SECOND_AGENT.md).*

**A design under test. Nothing here has run on HalfCheetah.** Astra and the lead each wrote a page without seeing the other's. Both are below, unchanged but for headings. First, what they share.

## Where both landed

    pay = g + V(s) − V(s') − loss(s, a),     loss(s, a) = max_a' q(s, a') − q(s, a) ≥ 0,

q quadratic in the act, the top taken inside the motor box, g the best pay a turn. For a life never reset, in a sure world where every place can be reached from every other in bounded time and a bounded V exists, the true V, loss and g fit every row, for any act and any age of row. Limits of that:

- *A quadratic q is only an approximation of it*, so with one the rows are no longer exact.
- *V need not be unique.* Two places, each with a loop that pays 1, and crossing pays 0 either way: every V(A) − V(B) in [−1, 1] fits all rows, with different losses.
- *Resets.* If each row uses the last real landing, V and g are those of a life never reset, and that g is not the best pay a turn of the real one. They differ by at most about span(V)/1000 a turn plus the effect of the last turns. The exact form needs the time left in V.
- That HalfCheetah has such reach and a bounded V is likely and not shown.

- **No separate actor.** The command is the top of q under the belief. So no actor rate and no lag.
- **No discount.** g is one more unknown.
- **All weights are the belief,** features too. Each row is conditioned on, not stepped towards.
- **Pay telescopes:** between two resets, pay is n·g less the losses, plus V(start) − V(end). So least loss is most pay up to one span of V per reset, with nothing added, *if V is bounded*.

## The hole both found

At the top of q the loss has no first derivative in the weights. **An agent that always takes its best command learns nothing to first order from that row about where the top is.** Checked on one place with pay g − ½(a − θ)², both unknown: after 200 rows the top had not moved from 0 (truth .7), its variance was still 1, and g had settled wrongly at .755 (truth 1). Three things can still teach: ties between the top and V or g through shared weights; old rows read again once the top has moved, since an old act is then no longer the top; and the *size* of the loss, which a linear write drops (with g known, one exact row gives |a − θ|). For the first, exactly (Astra): with P the joint covariance, v = ∇[g + V(s) − V(s')], S the variance of the miss, J the derivative in the weights of q's slope at the top, F the act numbers not at a limit, a row moves the top at any place by

    K_FF⁻¹ J_F P v · miss/S,

so by nothing exactly when J_F P v = 0: when the belief sees no link between how good places are and which acts are best. A shared trunk allows a link and does not promise one. And there is a law under which it never comes: if the belief is unchanged by flipping the sign of every act slope, an agent that always takes its mean act 0 learns how big the slopes are and never which way they point.

The theorem (OPTIMAL_UPDATES.md, "What later learning is worth, to first order") says the objective itself pays for departures d of the size of the uncertainty, at a cost ½|d|² in K. What the agent gives up at a turn is, to first order,

    ½ [ P:B + |d − Dμ|²_K ],     D = ∂(top of q)/∂w,  B = D'KD,

with P the weights' covariance and Dμ the shift to the top under the present mean. The first part is the price of not knowing.

*One reading, attacked (lead's; Astra's answer).* Command the top under weights drawn once from the belief. The theorem prices this; it does not choose it. At a place, with z the numbers of q, m their mean, D(z, z') what the top under z' gives up when z is true, z' a separate draw:

    E D(z, z') = E D(z, m) + E D(m, z').

What not knowing costs anyway, plus what the mean belief thinks the drawn act gives up. For one common bend and an inner top the two are equal.

- *It can pay for nothing for ever.* Every place has its own hidden sign, seen once and never needed again. Best is the act 0 at cost ½; a draw costs 1 at every turn.
- *At an act limit the second part can be any multiple of the first.* Pay slope 1 with chance 1 − p, else 0, bend ε small: the mean act costs pε/2, a draw p(1 − p).
- *When it can pay.* To first order a drawing agent loses ΣP_i:B_i along its own walk and a greedy one half that along its own. So a draw pays only if it cuts that sum by more than half. Where rows teach the same either way it only costs.
- **So a draw is a patch.** It has a natural size and no aim. The objective pays for a departure only where what it shows is used later, and we have no cheap way to read that.

## What a row's news is worth later

For one row with loading v and variance S, let d = Pv/√S: the row takes dd' off the covariance. Let b(x, d) = |D(x)d|²_K. Two different questions (Astra; checked by hand, the second also by number in `checks/row_marginal.py`):

- *Its share of all that is learnt.* u₀ = 0, u_n(x, d) = b(x, d) + γE[u_{n−1}(x⁺, d) | x], the same d at every step. A number and not a matrix, learnt by one-step targets on lived rows, for any d, because the walk does not depend on which old row is being priced. For any fitted û with residual e = b + γEû(x⁺) − û, the error is EΣγ^j e_j along the walk plus the end term. Without a discount, for one settled gait, u_N = Nρ_d + h_d − (the mean of h_d after N turns).
- *What is lost if that row alone goes unread.* The covariance without it is P + dd'. After a later reading A, with S = APA' + R, K = PA'S⁺ and y = Ad, it is P⁺ + d⁺d⁺' with

      d⁺ = (d − Ky)/√(1 + y'S⁺y),   or 0 if y is outside the range of S.

  So d is carried along with the write and the same b is summed. Exact for linear Gaussian readings on a common later schedule.
- *They can differ entirely.* If the same fact is told again before any act can use it, the first telling has the whole share and nothing is lost without it. **Only the second can enter what an act is worth for its news:** as the difference between the row it brings and the row the greedy act would bring, later rows held the same. A later reading can also turn d towards what matters more, so a trace factor on the share is not a substitute.
- *What this leaves out:* a different act also changes the places and rows that follow. And d has no summary in a few numbers that serves every use.

## When the objective itself leaves the top

*Astra's closed form, the lead's consequence; checked by number in `checks/leaving_the_top.py`; refereed, repaired.* Take one row, all others held fixed. For a later use j let P_j be the covariance from every other row before j, M_j = P_jB_jP_j, S_j = R + v'P_jv, R the variance of the reading. In units of pay the row brings exactly

    F = Σ_j γ^j v'M_jv / (2S_j).

The act moves v, by U = ∂v/∂a, which at an inner top is K times the slope of the top in the weights, less the change of ∂V(s')/∂w that comes from the act moving the landing. The first alone is right only if the landing stays, or V's slope there is known. Two cases:

- *The greedy row already says something about the top* (D_jP_jv ≠ 0). Then news has in general a slope at the greedy act, while the cost has none. If that slope is not 0, a small enough departure pays, with all else held; the gain is second order in the uncertainty unless the row's own variance is small. The places the act moves add a slope of the same order, which can add or cancel.
- *It says nothing* (D_jP_jv = 0 for all j). Then news has slope 0 and bend Σγ^j U'M_jU/S_j. **When this bend exceeds K in some direction, resting at the top for ever is not the best way:** one small departure, then going on as before, does better, if places and later rows are no worse for it.

With one act number, a level g independent of the top θ, pay g + Kθa − ½Ka², C the variance of θ, S₀ that of the greedy row and n later uses that teach nothing themselves, this reads

    n (KC)² > S₀.

KC is twice what not knowing the top costs a turn, and with a discount n is the discounted count. So resting for ever loses when KC times the square root of the uses left exceeds √S₀, the spread of what is unknown in the greedy row.

**This does not say that this turn is the one to depart, and the reverse is not true either** (both the referee's):

- *Condition met, waiting better.* K = C = S₀ = 1, exact rows, two later uses. Judged alone a = .644 gains .086. But a greedy act now shows the level, and a tiny contrast next turn then gains .5.
- *Condition not met, a pair pays.* Level nearly known, reading noise 1, n(KC)² = 1.5. One departure beside a greedy row has news bend .75 against a cost of 1. Two opposite ones have 1.5 each.

So rows must be priced together, over the way that follows. No spread, bonus or schedule is put in, and near the end of a life it stops by itself.

- **In a sure world a level once known makes news cheap.** Once S₀ is far below the square of the departure's effect, the news does not shrink with the departure: with K = C = 1 and level variance 1e-8, an act .001 off costs 5e-7 and brings .495 a later use, if the landing's worth is known. So resting for ever is not best at a place that returns exactly, has later uses, a top inside the motor box that is still uncertain, and smooth pay, if a small departure does not stop the place from returning. No smallest best departure exists there: precision and roughness set the size.
- **On HalfCheetah two things set the price.** *How much the level changes between near-returns:* with variance q the news fails once n(KC)² < q; at a = .1, cost .005, a use gains .25 for q = .01, .005 for q = 1, .0002 for q = 20. *The unknown worth of the moved landing:* with the level nearly known and landing-slope variance 0, 1, 10 it gains .495, .249, .045. This comes back in full if the whole loop closes, since the loop's pay is then read.
- *Where it fails altogether:* fine ripples or a kink at the top, a cliff that any departure falls off, a top surely beyond the motor limit.
- *Limits.* Only this row's own effect, with a quadratic later loss. Dropped: that another act leads to other places, other later rows and other later uses, and that behaviour answers to the news. With an exact row, the tiny departure is only as good as the assumed smoothness near the top: an error of the quadratic form counts as R, and it must be small against the square of the departure's effect. At a motor limit a departure has a first-order cost too.
- *This says when, from the memory's own write.* It is a condition and not yet a rule for the act in a body with many places.

## Departures priced together

*Astra's; closed forms checked by number in `checks/joint_departures.py`; refereed, repaired.* Rows y_i = g + h_i − γh_{i+1} + K e_iθ, known costs taken off, e_i the departures, Ω the covariance of everything but θ over all rows before a use. One departure at row k is read against

    S_k = 1/(Ω⁻¹)_kk,

what is unknown in that row given all the *other* rows. Several supplied departures teach (K²)e'Ω⁻¹e about θ, cross terms included, and leave-one-out values must never be added up.

- **With nothing known of g, only contrasts teach.** Let g have no bound, γ = 1, levels a walk with independent steps of variance s², and θ act alike at each turn. Then what is learnt is K²Σ(e_i − ē)²/s². A shift held through the whole tape teaches nothing, because it looks like another g. If g has variance w it teaches at most (Ke)²/w, however long it is kept. A shift set against earlier resting turns is a contrast.
- *What a row is read against* falls from s² + w (w the variance of g) to s² in a long walk, not further. If levels return towards a mean, h⁺ = ρh + step, with g and the first level known, the first of j rows is read against s²/[1 + (j − 1)(1 − ρ)²], for γ = 1. This goes to 0 as more rows follow it; row k has only the j − k rows after it. The same level met again lowers it, and a closed loop with g known cancels all levels.
- *A sure world alone does not make news cheap.* What counts is the unknown in the level of the *moved* landing. If that is of the size of the departure, the news stays bounded away from complete however small the departure is; if its variance falls more slowly than the departure squared, the news goes to 0.
- *A moved place can undo the news.* Pay g + aθ − ¾a², landing at a, next forced reading g + h + λaθ, then one use of θ, all of variance 1. The rows of a resting agent are the same for every λ, yet a small departure gains for λ = 0 and loses for λ = 1.
- *A change shared by many places* (one direction in the weights, J_ih the departure it causes at place i) is judged by one sum over all its rows with cross terms, against ½Σγ^i|J_ih|² in K. So the question is about a change in weights and not about one act. This is for a change fixed beforehand; departures that follow what is being learnt also change what is read.

## What no old row can see

*Astra's; checked by number in `checks/exact_rows_worse.py`; refereed, repaired.* A ring of m places, either act moves on one. The told way takes B, worth H_i. The lived walk took A, worth H_i + Z_i, so its exact rows are y_i = H_i − γH_{i+1} + Z_i.

- **More exact rows can make a claim worse while its own sd falls.** Truth H = 0 and Z = δ everywhere, the belief has all H and Z independent with sds s and τ. Then in the checked case the claimed mean of H moves further from 0 with every row and its sd shrinks. Almost all of it comes with the row that closes the ring: a turn, the claim goes from .003 at 59 rows to .080 at 60, the sd from .0127 to .0058. Before that the belief is still honest here. After the whole ring it is (1 − γ)s²δ/[(1 − γ)²s² + τ²], close to δ/(1 − γ) when τ is small, with an sd too small by about δ√m/τ. Nothing is wrong with the rows. The belief took one shared difference for m separate ones.
- **The shared difference is invisible.** Add any U to every H_i and take (1 − γ)U off every Z_i. No row changes, and the told way's pay a turn changes by (1 − γ)U while the lived way's does not. Any U_i, one per place, can be hidden this way, with U_i − γU_{i+1} off Z_i. The shared one matters most because it moves the told way's pay every turn, while a law with separate Z_i holds it nearly impossible. No row's chance changes along it, so only the law says how large it is.
- *It is the same hole as "a higher g or a larger loss" below:* add c to the told way's g and to every loss, and no row changes. There the told way is the best one, so losses cannot be negative and c is bounded below. Here the told way is any fixed one, and the difference can have either sign.
- *What does teach it:* acts that truly differ, on the same loop, with its start and end held fixed. So a claim about a change should be graded there, not by how well more old rows are fitted. Even then one life shows one U, which says little about how large such things are in general: that is in the law one is born with.
- *In general,* with exact rows L, claim a, belief covariance K, λ the weights of the rows and z = a − L'λ, truth less claim is exactly z'(Q − m₀), against a stated variance z'Kz. The width is honest only as far as Q − m₀ is typical of K along z. Learning one common scale from the rows does not change λ.
- *Limits.* The lived walk here never takes B. Real lives have some spread in their acts, and old and new ways overlap, so how much of a real claim lies along the unseen direction is not known.

## All that the rows alone say is in closed loops

*Astra's; checked by number in `checks/loop_contrasts.py`; refereed, repaired.* Write the lived rows as r = g1 + BH − ℓ, H = V, row i of B being +1 at its place and −1 at its landing. With g and H unrestricted, everything the rows say about the losses is

    c'r = −c'ℓ   for every c with 1'c = 0 and B'c = 0,

weights that sum to nothing and flow into each place as much as out of it. Within one walk that is one number fewer than there are independent loops: one loop prices g, each further one gives a contrast. Across resets, if every loop has signed length 0, g is not priced and each loop gives a contrast. Losses are also ≥ 0, so if one loop's mean loss exceeds another's by δ > 0, it is at least δ.

- **A life that never returns to a place exactly learns nothing about its losses from the rows alone,** however varied its acts. HalfCheetah's places are continuous, so all that is learnt there rests on what the belief says of levels: that near places are alike, or only that the span is bounded, which serves long stretches. So the law of V is not a detail of the critic. It decides what can be learnt at all.
- *No loop length has to be chosen.* Paths of any kind and signed loops count, and each new return closes one. A repeat of the same row also closes a loop and in a sure world says nothing new, so what counts are loops that differ in their acts. This is a fact about the rows, not a part to build.
- *Comparing two stretches* A and B by their mean pay leaves the levels at the four ends, b'H, of size at most span(V)·|b|₁/2, or 2·span(V)/n for two stretches of n turns. The sign of a difference in mean loss is certain once that is below the difference seen. Same start and end and same length: no end term, whatever happened inside. With a belief on the levels, difference variance V_Δ, end variance R, covariance t, the reading moves the difference by (V_Δ + t)/(V_Δ + 2t + R) of the miss and leaves (V_ΔR − t²)/(V_Δ + 2t + R). *So a loop that nearly closes is priced and not declared closed.*
- *If both stretches visit the same places equally often* the tops cancel too, and the contrast is linear in the numbers of q even at motor limits. If not, the difference of the tops stays, and it may be the whole answer.
- *An honest belief uses all of this by itself.* Reading contrasts by hand is a compression that drops what level laws and shared weights add, and must not be counted as extra evidence.

## How near places are tied, from the body and not from a smoothness setting

*Astra's; one small body checked by number in `checks/near_places.py`; refereed, repaired.* Sure body, a fixed smooth way, rows x₀…x_N, every allowed body landing where the lived rows did. With c_i the slope of the pay and A_i that of the landing, both in the place and with the way closed,

    p_i = c_i + γA_i'p_{i+1},     V(x₀ + d) − V(x₀) = p₀'d + rest,   |rest| ≤ L|d|²/2 if |V''| ≤ L.

So what is unknown about the difference of two near places is √(d'Cov(p₀)d), up to E[L²]^½|d|²/2. If the one-step slopes hang on shared θ with covariance P, the same backward pass gives J_i = ∂p_i/∂θ and the width is |P^½J₀'d| to first order. There is no length scale to set for V. How fast one-step slopes vary from place to place is still a smoothness statement, and it now sits in the law over bodies, as does L.
- *It needs the slope at the last place,* or enough shrinking along the walk to forget it. With no discount, as in our design, only the body's own shrinking does that.

- *It ties differences and not levels.* A constant is not seen by slopes.
- **It needs a belief on one-step slopes shared across places, and one life does not supply that by itself.** Rest at x = 0 with x' = αx: the rows are the same for every α, yet a place .1 away is worth .06 or .45 (α = −.8 or .8, γ = .97, pay x). What was a smoothness setting becomes the law over bodies, which is where it belongs, but it does not go away.
- *Long products of A_i may grow.* Even with bounded pay p can grow like 2^N, and there the bend L grows too, so the first-order tie holds only for very small |d|. The learnt bodies here did blow up over long walks, so on HalfCheetah this is a real obstacle and not a remark.
- *These are slopes of V for the way lived.* In our equation V is that of the best way, and the exact recursion there adds the slope of the loss along the lived way, ∇ℓ(x, π(x)). It vanishes at the true best act and not at the top of our own mean.

## A belief with only local links is sure of averages before it has seen anything

*Lead's; by hand; refereed, repaired.* What a new way gains is an average over the places it visits of what the acts gain there. Take a zero-mean belief about those gains whose links die out with distance. Over m nearly independent places of like variance its sd for the average falls as 1/√m. So before any row it is already nearly sure, against the sd at one place, that the average is 0, and rows elsewhere hardly change that. Real gains share causes across places, the same legs and the same motors, so their errors need not average away.

If the belief does not know places apart beforehand (an endless exchangeable set), it is a mixture of independent draws, and its sd for the average falls only to the sd of the common mean. That is 0 only if the belief is already sure of the common mean. Exchangeability allows a shared part and does not force one; its size is a choice of the law. In a network the shared trunk can carry that part, but nothing guarantees its size. *So how sure to be of a change of the way is set by what the places share, and one-step forecasts, which local links serve well, hardly test it.* Whether this is why the measuring belief of Part V is too sure has not been tested; its links there are long, so it may well not be.

## Other dangers

- **The rows cannot tell a higher g from a larger loss.** A gait that repeats one cycle at pay r fits its rows exactly with g = r + c and loss c a turn, for every c ≥ 0. On a repeated gait they fix only g less the mean loss. How much better the best way is, and where, comes from the law and from acts that differ. A repeat of the row adds nothing on it (Astra): the belief along the line of answers that fit stays the prior on that line. So optimism is free until an act refutes it.
- **Acts in a narrow band hardly show the bend** (Neon; read by the lead). With a = m(s) + ε the loss is ½(m − top)'K(m − top) + (m − top)'Kε + ½ε'Kε. The first part depends on the place alone, so g and free levels can hide it. The second shows only the slope K(m − top). The third shows K, but its mean looks like g too, and at a spread of .1 its variation has sd about .007 K a turn for each act number. So K can shrink while the top runs off. The first part then grows until the motor box caps it, and that is cheap as far as the levels can absorb it. Contrasts over the same places do not let them. The slope is what a tape can teach. The top, the slope over K, is mostly the law's.
- *A false second solution.* World x' = x + u, pay −(x² + u²). V = −1.618x², u = −.618x solves the rows. So does V = +.618x², u = +1.618x, which runs away while promising more, with K > 0 too. **A bound on pay is not enough** (Astra): x' = x + a − ½, pay −a². True best is a = 0, pay 0. But also exactly pay = −¼ + x − x' − (a − ½)², which commands a = ½ and earns −¼, a level well inside the range of pays. Its V = x grows without end along its own way. What excludes such answers is that V stays bounded, or that what is left of V divided by the turns goes to 0, along *every* way that matters, or a true end or restart inside the equation. Then all solutions give the same best level and every greedy way reaches it.
- *A wrongly high top* where no act was tried spreads through the rows. The agent then goes there and is refuted, one row a turn. Whether that is fast enough is unknown.
- *One quadratic a place* cannot hold two good acts, and a level with one gait's V cannot show another gait.
- *Landing news* is dropped by treating the landing as unrelated to V and q.

## What is known already

| part | known as |
|---|---|
| Gaussian filter on the weights of Q*, best-act equation, sure worlds first | [KTD-Q](https://arxiv.org/pdf/1406.3270), the closest |
| Q = V less a quadratic, the top read off, no actor | [NAF](https://arxiv.org/abs/1603.00748) |
| g learnt beside Q, no discount | [differential Q-learning](https://arxiv.org/abs/2006.16318), R-learning |
| a greedy choice settling on a wrong answer | [incomplete learning](https://www0.gsb.columbia.edu/faculty/azeevi/PAPERS/incomplete-learning_FINAL.pdf) |
| both sides of the row move | residual gradients, advantage learning |
| an act priced for what it teaches | dual control (Feldbaum) |
| news flat at an act that says nothing | Radner and Stiglitz's nonconcavity |
| acting on one draw | Thompson sampling, PSRL, randomized value functions |

From search summaries and memory, not from reading the papers. The parts are known. What may be new is their union with fixed unknown levels, and the price P:B read from the same weights.

## The test that could kill it

What the referee expects to break first, a judgement: writes that are too sure, because the quadratic is wrong at far acts and each row is taken as exact; then g and the losses rising together; then a stall at the top. So before any life, report on saved tapes the size of the misses against what was claimed (y'G⁻¹y/n), g less the mean loss against real pay, and the share of commands at the motor limits.

From saved tapes: read the rows by this law, take the command it moves to at the older actor's places, and measure in the simulator whether a move that way pays, against the life's own move of the same size.

---

## Lead: One agent for one long life (lead's draft, written before seeing Astra's)

**The turn in thought.** We kept a belief over Q for the *present* way, and every move of the actor changed what the old rows said. Put the belief on Q*, the worth under the told best way, instead. Q* is one fixed function of the body. It does not move when the actor moves.

1. **Each row is one exact fact about Q*.** The world is sure, so for the true Q*

       pay = Q*(s, a) − max_a' Q*(s', a'),

   whatever the act was, whoever chose it, however old the row. No act average, no drawn act, no noise, no target copy, nothing to retarget.
   Without a discount: write pay − g = Q*(s, a) − max Q*(s', ·), g the best pay a turn, one more unknown in the same belief. Only the level of Q* stays open, and no act depends on it. (Rows whose landing is a reset are read with the last real landing.)
2. **The actor is not a second thing.** With Q_w(s, a) = V_w(s) − ½|a − μ_w(s)|² in K_w(s), the best act is μ_w(s) and the max is V_w(s). The actor is a read of the belief. No actor rate, no lag, no actor error: the lag that spoiled "reading the best act's response" is gone.
3. **What the first-order theorem needed is now at hand.** It is stated for the told optimum: K = −Q*_aa, D = ∂a*/∂θ. Here K = K_w and D = ∂μ_w/∂w, derivatives of a network by its own weights. B = D'KD, so what uncertainty costs at a place, P:B, is one product a direction.
4. **The write.** Condition w on each row with its linear form x = ∂Q(s, a) − ∂V(s') + ∂g, by the envelope theorem exact to first order. All weights, so features move as part of the belief. What the network cannot say is one hidden level along the walk (the trace filter); ρ and s² from the rows' own likelihood. Old rows are read again when w has moved enough to bend x.
5. **Landing news.** The same trunk also says s' − s, as rows of the same belief. This ties the features to the body.

**What is lost, and what is unknown**

| approximation | loss |
|---|---|
| Q* quadratic in the act | exact near the best act; wrong at far acts, at the act limits, and with two good acts. Unknown size |
| belief over Q*, not over the body | landing news on Q* (partly back by 5) |
| Gaussian in w around the present fit | bent rows: no bound (referee's circle) |
| acting on the mean belief | (t/2)E Σ (P − P_i):B_i is what answering to news gains, and it is kept, since μ_w moves with every row. What is lost is only the part from departures for news |
| the law over w | nothing in one life can decide it |
| spread of the acts | not settled: the theorem prices a departure d at ½|d|²_K, now computable, against later P:B. Without any spread, slopes are learnt only through ties |

**A danger to test first.** The max makes a wrong high Q at an act never tried into a claim, and the exact rows spread it. The old remedy is a target copy, a pessimism or noise: all installed. The honest remedy is that the agent goes there and the next row refutes it. Whether that works at the speed of one row a turn is the question.

**Most likely to kill it:** on saved tapes, does μ_w from exact rows of Q* point to acts that truly pay more, and is its own width honest?

**A second danger: the exact rows have more than one solution.** World x' = x + u, pay −(x² + u²). The rows fit V = −1.618x² with u = −.618x (right), and just as exactly V = +.618x² with u = +1.618x, which runs away while promising more and more, and its K is positive too. Any act and any number of rows leave both. What tells them apart is a true end, or that pay cannot be above 0, so V cannot be. So the law must hold what is known of the pay (a true bound, or time left with a true end), and it may not be left to the starting weights.

---

## Astra: One life, a belief about what each command gives up

I would test whether the command preferred by a posterior can keep improving on evidence when the agent always takes it. I do not know a cheap full Bayes agent.

### One fixed body

At place x a shared network gives a level h, a vector c and K=LL'. Define

    q(x,a) = c(x)'a − a'K(x)a/2
    loss(x,a) = max over the motor box of q(x,·) − q(x,a)
    H(x) = h(x)+u(x)
    pay = ρ + H(x) − H(x⁺) − loss(x,a).

Take the landing x⁺ from an unknown fixed map independent of these heads at birth. The pay equation specifies forward displacement through the known motor cost. HalfCheetah omits absolute forward position from the ordinary place. This makes the equation a likelihood conditional on the landing. The strong independence assumption discards what the other landing channels tell about a good command, potentially the whole answer in the two-landing example.

Pay telescopes. For bounded H, zero loss maximises long-run mean pay without resets. Against every rule, finite-life shortfall is at most the sum of incurred losses plus one span of H per common restart stretch. That charge may be large after falls. A single level and quadratic peak can miss disconnected gaits. Their error here is unknown.

### Each row

Keep the tape, ρ, all weights, their joint uncertainty and the current u. Give each distinct place one fixed, conditionally independent Gaussian residual after the learned h. This assumes no transferable structure remains there. A proper initial law on weights and scale is a birth assumption.

Score incoming pay given the observed landing before updating. Linearise the scalar equation once in all weights. Condition weights and current u together by the Gaussian gain times the miss, carrying u(x⁺) and its cross covariance. Reuse u on a return. The level filter implies the trace because consecutive equations share a landing. With a shared unknown variance scale use the inverse-gamma update of the local linear model. Freezing old tangents and relative prior scales has unknown cost. Features move in the joint write. Freezing different fitted features gave opposite signs on the same tape.

For p coefficients the dense write costs O(p²) time and space plus network passes and the tape. Exact returns can require reconstructing old covariance rows. Block approximations have no demonstrated constant here.

### Each command

Issue the box maximum of the posterior mean quadratic, keeping the second moment of L in the mean of K. Approximate the heads by their local Gaussian law. No actor rate. The fall of mean loss prices this command. A lasting change needs its losses on its **new** visits. Using old visits costs exactly the changed-visit integral of new loss plus ignored endpoints and any body–visit covariance.

This minimises the immediate term of the bound. It misses steering toward easier places and learning from the command. The leading learning term in AstraFirstOrderWorth needs later responses we cannot yet read reliably. I would add no spread. At the mean optimiser the derivative of its own loss in weights vanishes. Only links to other outputs or acts can then teach direction in this write. It can rest forever.

**Kill test.** At the same saved places, project each row’s change of commands onto the independently measured direction of higher total pay, at equal command size. If that projection averages zero while the measured direction pays, the assumed link and linearised write have failed even if pay forecasts look good.
