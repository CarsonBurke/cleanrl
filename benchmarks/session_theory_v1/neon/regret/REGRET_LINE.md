# Price present loss as a cost that buys less regret later

The user's line: weight updates as regret, short experience of regret carried to long, a reward unit `τ`, and `ℓ`, the turns over which a change is of use. Neon leads it. This note keeps what is shown, by whom, what each result takes for granted, and what is open. "Proved" means checked by Lean with its three standard axioms; "by hand" means algebra checked by a second agent.

## Shown

**1. The worth of learning feeds on itself** (Neon, proved in `SelfBootstrapRegret.lean`). With `G` the best value less that of holding today's best rule for the turns left, `G` now is the best over acts of: pay given up now, plus the rise in rate that learning brings times the turns left, plus `G` after. `G` is convex in the turns left, so what short lives show bounds long ones from below. But `G` can be exactly nought for every short life and large for a long one, so stretching `G` itself can show nothing.

**2. Learning is a set of lines** (Lead, with Astra's recursion; proved in `HorizonFreeLines.lean`). Any stretch of learning has a final rate `R` and a cost `C` against that rate. Neither names a horizon. With `L` turns left the best value is the largest of `L R - C`, over all stretches, and every stretch is a lower bound at every `L`. In Neon's example where `G` is nought up to three, one try already shows the true line. `L` is only the place where the lines are read.

**3. The same with no list of stretches** (Neon, proved in `LegendreRegretDual.lean`). Extend `G` to real horizons `t ≥ 0` via the global course envelope `G_cont t b = sup_c (t (rate c b - greedyPay b) - cost c b)` (equals `G L b` at every integer `L`, vanishes on `[0, 1]`, obeys exact continuous Bellman `G_cont_bellman`). Its Legendre-Fenchel dual `Φ_cont(b, y) = sup_{t ≥ 0} (t y - G_cont t b)` is the least cost buying lasting rate gain `y`:
   - *Exact biconjugation & marginal rule:* at every integer `L`, `G L b = max_{y ≥ 0} (L y - Φ_cont(b, y))` with zero error (`biconjugate_nat_exact`), and `y*` is optimal at remaining life `t` iff `t ∈ ∂Φ_cont(b, y*)` (`marginal_optimality_iff`).
   - *Horizon-free dual Bellman recursion:* `Φ_cont` satisfies `lscLeft (T_dual Φ_cont b) y = Φ_cont b y` for all `y : ℝ` (`T_dual_eq_phiCont_interior`, `lsc_T_dual_eq_phiCont`) with neither `L` nor a menu of courses (boundary condition `Ψ = 0` on `y ≤ 0` excludes additive shifts `Ψ + c`). Discrete `Φ_disc` differs strictly from `Φ_cont` at fractional action crossings (`halfCrossing_strict_gap`: `1/2 < 5/8`).
   - *Finiteness & domain boundary:* whenever Bayes regret is sublinear (`R*(L, b) = o(L)`), `Φ_cont(b, y) < ∞` for every `y < EVPI(b)` (`phiCont_finite_of_sublinear_regret`, with explicit `C²/(4(EVPI - y))` bound under `C √L` regret) even when asymptotic total regret `C* = ∞`; under uninformative observations `Φ_cont(b, y) = ∞` for all `y > 0` (`uninformative_phiCont_top`), so the attainable asymptotic rate `g_∞(b)` is the true boundary.
   - *Links to (9) and (11):* `Φ_cont` is invariant to any unknown act-independent world level (`levelled_phiCont`), and restricting learning to `k`-episode stretches raises `Φ` to `Φ_k ≥ Φ` with total loss at any horizon `L` bounded by the horizon-free cost gap `Φ_k(b, y*) - Φ(b, y*)` (`short_stretch_loss_le_phi_gap`).

**4. A learning reward that cannot be farmed** (Lead, proved in the same file). Pay each turn, less the claimed rate, plus the change of the claim times the turns left. For any claims, true or false, a life's sum is its pay less `L` times the first claim. Paid for rises alone, a life without any pay earns without bound.

**5. Two limits on that** (Lead, proved in `ClaimJitter.lean`). The claim drops out of the critic's one-turn error, so teaching `G` beside a claim is teaching a critic of all the pay left: *the split by itself brings nothing new*. And an honest claim's squared moves sum, in the mean, to at most `K² - R²` over a course of any length.

**6. How long a reading is of use** (Astra's mixture, by hand; Lead's closed form, proved in `ReuseHorizon.lean`). In one direction of the weights, held to precision `p` and taught `z` a turn by ordinary life, `1/ℓ = 1/L + z/p`. Takes for granted that later rows do not change with what is learnt now.

**7. When learning turns the life elsewhere** (Astra; by hand). For one free extra *ordinary* turn of learning, the pay it adds, summed over `L` turns, is exactly the mean pay at the end less the mean pay now, however far the two lives part. For a row drawn from another law, `w` being how much likelier it makes what happened, the further term is the covariance of `w` with *all* the pay after it, in the learner's own ordinary lives. It needs no likelihood ratio after that first row, since the learner that follows is the same.

   *No reading of how much was learnt can stand in for it.* Let either of two commands bring the same risk down from 1 to 1/2, and let one of them leave the learner so that its next row settles the rest, the other so that nothing ever does. Over 100 turns the first is worth 51 times its first saving, the second -48 times, the ordinary toss between them 1.5 times. So what the act does to the life after it has to be learnt from lives, by a critic that reads the memory, or be told by a law that carries over. Where the act was never likely, there is no such covariance to read, and only a law that carries over is left.

**8. What must be read of the memory** (Astra, proved in part in `RateCostClosure.lean`). For a fixed learner, two memories may share one claim of `R` and `C` at all lengths if and only if they agree on the mean change of claim and the mean shortfall at every delay. This says what would do, not what is cheap.

**9. Only differences between ways of acting count** (Lead, proved in `OnlyContrasts.lean`; found at the same time by Astra for two ways, by hand). Add to every act's pay any level the world sets and no act changes, however unknown. `G` does not move. For two ways `A` and `B` with believed gap `g`, one row's rise in rate is exactly half of the mean of `|g after| - |g|`. *Why it matters:* in Astra's pair of problems every mean, variance, noise and squared covariance of the pays agrees, on any number of small cases, yet learning is worth `L - 2` in one and is a loss in the other. The reading tells `A - B` in the first and only what they share in the second. So newness must be read on contrasts, with the difference taken before squaring; a leverage of each act's own pay, or `ζ` in (6) taken on pay, misses it.

**10. When small events teach what a large one is worth** (Astra, by hand). If equal reads `z` give equal shortfall, equal rise, and the same law of the next read, the unit moving with it, then every forecast carries over at every length. For all reads this is needed as well as enough. No body symmetry gives it alone: belief, reset, what is seen and the learner's own write must go along.

**11. A short stretch already bounds the loss of a long life** (Lead, from Astra's label below; proved in `ShortStretch.lean`). Learn for `k` episodes, then hold the rule. The best learner for `k` alone suffers, over any longer life `L`, at most `L / k` times its regret in `k`, so at most `L / k` times the regret of the best learner for the whole life. Half a life of learning is within twice the least regret there can be. If those `k` episodes are chosen for `L` itself, the loss is exactly the mean `G` still left when they end. The `L / k` cannot be bettered for every learner that is best at `k`: in Neon's example with `k = 3`, holding and trying once tie at three; the first loses `L / 2`, the second never more than `3/2`. So learn over a short stretch, but *price it at the life's length*.

   *What it needs and does not.* It needs fresh starts each episode, exact beliefs, and a learner that is truly best over `k`. It needs no law that carries from place to place. The arithmetic under it asks still less (by hand): any learner at all, whose pay over `k` episodes sums to `S`, earns `(L / k) S` over `L` if it then holds a rule paying at least its own mean so far. How to find the good learner is not touched.

**12. A label made of lived pay alone** (Astra; proved in `LivedLines.lean`). With `r_i` the pay of episode `i`, `r_0 + ... + r_{k-1} + (L - k) r_k` has a mean no higher than the best value for `L`, for every `k` fixed ahead: it is what learning for `k` episodes and then repeating the next one, from the weights as they then were, would earn. No claim, critic or `ℓ` is in it. It is a true price of (11)'s stretches, but the last episode's noise comes in `L - k` times over, and taking the best `k` after looking is biased upward.

**13. What one life can tell, and what must be shared** (Astra for one choice; Lead for many; by hand, `many_signs.py` agrees). An episode's pay has noise `s`; `k` episodes are lived, `L - k` are left. Let one unknown sign decide which of two ways is better, by `s / (2 sqrt k)` either side of the middle. No reading of the tape is wrong less than .3085 of the time, whatever was done, so the way then held falls short of the better one by at least `.3085 s (L - k) / sqrt k` in the mean.

   Now let `d` such choices be independent, nothing learnt of one telling of another. Each episode afterwards then loses, in units of `s / sqrt k`:

   | what is seen | least loss an episode |
   |---|---|
   | only the episode's total | at least `.3085 d` |
   | each choice's own pay, the noise split evenly among them | `.3085 sqrt d` |

   *Seeing every pay is not enough* (Astra's counterexample; algebra checked). Let the ways chosen move the next place, which then pays slot by slot, all of it seen. If each choice moves every slot alike, the slots' differences are noise alone and the whole record tells no more than its total: back to `.3085 d`. In between, a choice moving its own slot by a share `α` and all slots alike by the rest, the floor is `.3085 d / sqrt(1 + (d - 1) α²)`; there it is a floor only. What counts is how separately the choices show in what is seen, set against its noise, not how many pays are written down. That is a fact of the body and of the ways tried, which no critic can mend.

   *The same with bounded pay and one body* (Astra; proved in `TapeLimits.lean`, `ComponentCredit.lean`, `CreditEstimator.lean`; compiled again by Lead). Each episode one of the `d` choices, drawn afresh, decides the pay, `+B` or `-B`, its mean leaning by `d δ` towards the right way. The pay has one law whether or not the learner is shown *which* choice decided it. Shown only the pay, some signing costs every learner an amount an episode of order `min(B, B d / sqrt k)`; shown which, of order `min(B, B sqrt(d / k))`, and there a plain average of signed pays gets within a constant of it, whatever ways were tried. A label that has nothing to do with the choice gives nothing. So the gain from credit is real, can be had without choosing what to try, and lies wholly in the part of the record that foretells the difference between ways. If the label is right only with chance `α`, the same average is within order `B sqrt(d / k) / α`, and the floor is of order `B d / sqrt(k (1 + (d - 1) α²))`; the two agree in order once `α` is above `1 / sqrt d`.

   *Scale, as ceilings.* If the mean pay between all choices wrong and all right spans at most `B`, `k` episodes cannot surely settle more than about `B sqrt k / s` choices from totals, nor more than about its square with every choice seen apart. These say what is out of reach, not what will be reached. With the 119 saved lives' episode noise (80 robust, 240 plain), `k = 50` and a supposed `B = 10,000`: some 300 to 900, and 90,000 to 800,000.

   *Limits.* The loss is against the better way as someone told the world would hold it, not against the best learner `W`: with a known prior the best learner may rightly suffer it. Against a learner that is not told which of the `2^d` signings holds, the same floor stands, on the average signing and so on at least one, measured from that signing's own best learner (Astra). Independent signs, even noise and a perfect split of pay are a worst case and an ideal; a real body is neither. That noise figure also holds changes in the agent itself.

**14. The price of learning, times what is unknown, under one root** (Lead, proved in `CreditSharing.lean`; the shape is Russo and Van Roy's information-ratio bound, cited from memory). Let `U` be any measure of what is still unknown that does not rise in the mean, such as the entropy of the right way to act. Suppose that at every belief some mixture of ways has a mean shortfall whose square is at most `Γ` times the mean fall of `U`. Then the best learner's regret over `L` episodes is at most `sqrt(Γ L U)`, and learning for `k` and holding costs at most `L sqrt(Γ U / k)`. Credit can lower `Γ`, and sharing can lower `U`: `d` independent choices hold `d` bits, but choices tied by a known law hold only the bits of that law's own unknowns. *It bounds a value and is no rule for choosing acts. It does not say that a body has a small `Γ`, and it is an upper bound only.*

   *But `Γ` is not credit and `U` is not sharing* (Astra, against my first reading; algebra checked). Only the two together mean anything: double `U` and `Γ` halves. Two measures of the unknown within a factor two of each other can have prices one and without bound, since one of them can stand still while something is learnt. And `Γ` holds the price of *access* too: let a safe way pay `1/2` and, with small chance `ε`, one of `N` others pay 1. Every try tells exactly what that way pays, so credit is perfect, and `U` goes to nought at `ε = 1 / sqrt N`; still `Γ` is at least of order `N / log N`, for each try says almost nothing of the rest. Where every way's pay is seen each episode there is no such case: with the entropy of the best way, `Γ` is at most half the squared range of pay. So there are three things, not two: which act earned what, what one try says of ways not tried, and how much is unknown at all.

**15. What an unknown tie costs** (Astra; proved in `TieTransfer.lean`, sample counts by hand). Small cases and large ones share an unknown sign `T`: what pays in the large case is `T` times what pays in the small. A small case read with reliability `r` and the large case read directly with reliability `s` leave a mean loss set by `max(s, r |t|)`, `t` being what the *other* pairs say of `T`. So:

   * where the large case is itself read as well as the small, not knowing the tie costs nothing;
   * where the large case has never been lived, everything rests on the tie, and one unknown sign can cost the whole of the pay over any number of large cases;
   * the tie is learnt only from pairs in which both ends were read. With both read faintly, at `ε`, that takes of the order of `ε^-4` pairs, against `ε^-2` readings to settle one sign directly.

   So the cost of learning a tie does not simply add to the cost of what is left (my guess). And small cases alone never show whether the large one keeps the same relation: flip it there only, and every small row is the same.

**16. What one body guarantees without any assumed relation** (Astra; identities checked by hand). Let the place be fully seen and the law of one turn be fixed.

   * What is unknown of the worth of *all* ways of acting together, however many, is at most what is unknown of the one-turn law. Ways multiply; the unknown does not.
   * One lived row moves the claims of every way that passes through it, by exactly the variance of its effect on each. That may be nought: if a worth hangs on two unknown rows as an exclusive-or, one of them alone tells nothing of it.
   * Where nothing is random, a way is settled once its rows have been lived, though the way as a whole was never tried; living them again costs and teaches nothing.
   * So where nothing is random, starts are fixed and places are finitely many, the best learner's whole regret, over a life of any length, is at most the range of an episode's pay times the number of place-and-act pairs still unknown (Astra, proved in `SureRows.lean`). Any way whose pay is still in doubt must meet a first unknown pair, and living it settles that pair. Were each way's pay a fact of its own, the count would be of ways, which can be exponentially many more. The bound fails with a hidden state, random turns, or places that never repeat.
   * The same holds with places without end if rows are linear in the unknown: then the count is the number of directions of the unknown still open (`finite_rank`, same file). So in such a body regret need not grow with the length of life at all. HalfCheetah has no noise but its reset, yet its law is not known to be linear in anything small.
   * *Nothing is guaranteed at a place not visited.* In a continuous body no place comes twice, so one law alone gives no carrying over at all. How far rows tell of other rows is a fact about the body, to be measured.

**17. Regret is at most what the body can still surprise with** (Astra; proved by Lead in `SurpriseBill.lean`). Let `U` be a budget in units of pay. Suppose that, for every way of acting and every body still possible, what the way would earn there beyond what is expected of it is paid by the mean fall of `U` when the way is lived, but for `ε`. Then the best learner's regret over `L` episodes is at most `U + L ε`. A level common to all ways in a body may be taken off first. All the counts of (16) are ways to supply `U`.

   What follows from it (Astra; by hand, checked):

   * *An unknown start costs nothing* if it is seen before the first act. If it is not, regret can grow as `sqrt L` with no noise in the turns at all, and a body with ever fresh, unrelated places can make it grow as `L`. So noise is not the only thing that makes regret grow, as I had written.
   * *Budget by ways, not by the best pay.* One unknown bit that says which of two ways pays leaves the best pay at 1 whatever it is, and still costs. The sum, over what is unknown of the one-turn law, of the most each can change *any fixed way's* pay, with all that follows from it, does work. Here pay is taken as it is: a level may be taken off first only if what was lived tells that level.
   * *Nearly sure, nearly linear.* If each turn is linear in `d` unknowns of size at most `R` but for an error `η`, at most about `d log(1 + R² / (d η²))` episodes can hold a turn that is really news. On every other episode each turn is foretold to within about `η sqrt(d log ...)`, and `ε` is the sum over the walk of what an error of that size does to the pay after it. Fewer episodes of news can be had for a coarser foretelling: with at most `d` of them, as in the sure case, each other turn is foretold to within order `η^(1/(d+1))` for a given `d`; with fewer than `2 d`, to within order `d^(1/4) sqrt(R η)`. All of these hold at once, so as `η` goes to nought the sure bound comes back, if the pay after does not jump. The learner sets nothing. (Proved in `VolumeGrowth`, `VolumeWidth`, `RankGeometry` and `RobustRows.lean`; the budget by ways in `WeightedRows.lean`; the two rates are by hand.) *Limit:* this budget falls only when a body is ruled out for good. Where every body stays possible and only grows unlikely, as with noise that can always have been chance, it never falls, and a budget that counts shrinking odds is needed.
   * *That last factor cannot be dropped.* With one-turn errors as small as one likes, a body that magnifies them can cost nearly the whole pay at every episode.

   * *Honest forecasts are not enough* (Astra, against my guess). In judging one given way, one-turn misses with mean nought cancel to first order, and only the curvature of the worth is left. In regret they do not: the bill sets each possible body against what is expected, and which way is best depends on the body. Let one of `N` ways pay `η` and the rest nought. Every forecast can be exactly right in the mean and no worth be bent, and still nearly `η` is lost each episode until the way is found. So misses that cancel over a life say that the ways *lived* are judged well, and nothing of ways not lived.

   * *Contacts* (Astra; by hand, checked). One two-turn body shows all three cases. The right way lands at `+η` or `-η` by a fair toss, the wrong one at nought, so every landing has mean nought in every body. If the pay after is `z² / 2`, the first loss is `η² / 4`; if `|z|`, a kink, `η / 2`; if it only asks whether `z` moved, a jump, `1/2`. For a kink of size `Δ`, a spread of at most `w` in the landing costs at most `|Δ| w / 2`, and only where the foretold landing is within `w` of the contact. So where contacts are met at evenly spread distances the cost is of second order in the mean; where the body rests at the edge of contact it is of first order. A steady lean in the forecasts always adds up to first order. This takes the errors to be small at *every* turn. If only their root mean square `s` over all turns is known, large ones may sit just at the contacts, and the mean cost of a kink can be of order `s^(4/3)`, not `s²`; an example meets that bound exactly (`SignedInnovation.lean`). So errors have to be measured near contacts, not pooled.

   So, for a body of this kind, regret is (episodes with real news) times (range of pay), plus life times (one-turn error, times how strongly the pay after hangs on it, along the walk). That is a bound for the best learner, not yet for one that takes the best-looking way.

**18. What honesty misses, exactly** (Astra; proved in `SelectionNews.lean`; kin to Russo and Van Roy's splitting). Let `p_x` be the chance, under the belief, that `x` is the best way. Told the body, one would earn, beyond the mean pay of the ways weighted by `p_x`, the sum over ways and turns of

   (change of the claim that `x` is best) times (change of the forecast of its pay), in the mean, along `x` itself.

   Each change has mean nought for an honest belief; their *product* need not. So the first loss of any learner is this sum, plus what it gives up against the weighting `p_x`. The first part is nought whenever a turn's surprise says nothing of which way is best, which is far less to ask than that every body foretell the same. Lived misses alone, signed or squared, never show it: one factor is about ways, not about pay. The weights are algebra here and no advice on how to act.

**19. The loss of the learner that is really run** (Astra; proved in `ChoiceBill.lean`, `ExecutedBill.lean`, `RegretPrice.lean`, `ClaimContrast.lean` on Neon's definition of a learner that is run; the small-chance example by hand). It joins (17) and (18). As there, `p` is the chance under the belief that a way is best, `J` its expected pay, and `w` the part of the fall of the budget `U` that living it is charged with. Let the learner act by any law `q` whatever. Then its loss in an episode, against one told the body, is exactly

   (`w` under its own acts) + (what the news of (18) costs beyond `w` under `p`) + (sum over ways of `(p - q)(J + w)`).

   Over a life the first part sums to at most `U`, since each fall is paid once. The second is at most `ε` an episode if the bill of (17) holds only in the mean over ways that might be best, which asks less than (17) did. The third is the learner's own doing. For one that takes the best-looking way the pay in it never counts against it; what can is `w`: news it would have had from ways that may be best and that it does not live.

   *It can last for ever.* A safe way pays nought. Another pays +1 with chance 1/4, else -1, fixed for life. The learner that takes the best-looking way stays with the safe one and loses 1/4 each episode, all its forecasts exact. The best learner tries once and loses at most 3/4 in all.

   *Only the sum is the loss; how it splits hangs on the budget chosen* (Astra, against my first reading). Let the untried way pay 1 with so small a chance that trying it is not worth it in `L` episodes. The learner that holds the true `G` rightly never tries, and loses under 3/8 in its whole life. Yet with the least budget that (17) allows, the third part is 1/2 at *every* episode, and the second is about -1/2 and pays it back. So a large third part is not proof of loss, unless the second is not below nought. What holds for every budget: summed over a life, the third part is at most the best learner's regret, plus what the errors of the claims cost, plus whatever the second part falls below nought.

   *One budget is not chosen but given: regret itself* (Astra; proved in `RegretPrice.lean`). With `k` episodes left after this one, charge a way with `w*`: the best learner's regret over those `k` from here, less its mean from where the way leaves one. Then:

   * `w*` is never negative, and is just what (1) already pays for learning: `k` times the mean rise in rate, plus the mean change of `G`. So expected pay plus `w*` orders the ways as the one objective does. Nothing is added to it.
   * Along any learner's life the `w*` it lives sum in the mean to no more than the best learner's regret.
   * For a learner that takes the best way by its own claims of `G`, the third part is at most the error of those claims, as weighed between the ways that might be best and the way taken. With true claims it is never above nought.

   So regret today is the price of less regret after, with no other term, and what a real learner loses beyond the best is the error of its claims of `G`, compared *between ways*. `w*` takes for granted that one knows how to go on best afterwards.

   *Which other budgets would do?* (Astra, `ClaimContrast.lean`.) One priced by its own expected fall sets every gap between ways right exactly when its error against regret, in the mean after a way, is the same for every way.

   `p`, `w` and `U` are terms of a proof. They are not a bonus to add nor a law to act by. What the line says of an objective is only this: *pay as now expected, however honest, leaves out one term, and that term is what learning is worth.* In (1) the same term is there already, as `G` after the act.

**20. A learner that acts on its own claims of `G`** (Neon, proved in `BootstrappedLearnerError.lean`; the third point Astra, `ClaimContrast.lean`). It takes the best way by expected pay plus what it claims for after.

   * It loses, against the best learner, at most the sum of its one-step inconsistencies along its own life and along the best learner's. The first could in principle be met in its own life, in the mean; the second it never sees. If its claims are never too low in the sense of the recursion, for *every* way, the second part goes. That condition cannot be checked from the life lived either.
   * With true claims it loses nothing. Errors of size `Δ` in the claims cost at most `2 Δ` an episode, an upper bound.
   * Only errors *between* the best way and the one taken count, less the margin by which the learner preferred its own. An error common to both costs nothing.
   * *Being consistent with oneself is not enough.* In the example of (1), claim the same constant worth of learning at every length, the end of life too, whenever nothing is known yet. No step then shows any inconsistency, and the learner puts off trying for ever: "I shall learn later". Set the claim right at the end only and it still puts it off, but now the inconsistency shows along its own life, and adds up to more than the loss. So claims made only from claims need the end of life, where learning is worth nought, to hold them. It is needed; (21) shows it is not enough.

   *What it says of our critics.* One taught as if life had no end has no such place to be held by.

**21. The end of life is not enough either, and what more it takes** (proved in `TwoLooks.lean`, `LivedSpan.lean`).

   *A faultless life that loses.* One way pays nought. The other pays 1 or -5 in the mean, evenly likely, and each try tells which only three times in four (the pay seen being 4 or -8, so that it tells no more; Astra). One good try does not make it worth taking; two do. Claim that learning beyond the next try is worth nothing. That is right at the end of life, and (1) credits what one try is worth to every later episode besides. Still the learner never tries, meets no inconsistency at all in the life it leads, and over `L + 2` episodes loses at least `L/8 - 9/4`. Its error shows only after one good try, which it never makes. So no score of a claim against the learner's own life, however exact, can by itself rule this out.

   *When a life lived does settle it.* Let the inconsistency at a situation be `θ` of its features, with `θ` linear and unknown: what is learnt in one place then speaks for others. The part of the loss never seen is `θ` of a single vector, the features summed along the best learner's path.

   * If that one vector lies in the span of the features lived, and the claims are right at the end of life and consistent on the learner's own path, the learner loses *nothing*. No situation of the best path need have been lived.
   * If it does not, some `θ` fits every lived row without fault and gives that vector any value one likes. That is true of the rows alone. *I first called this the exact dividing line for the learner, and it is not* (Astra): one that acts on its claims would leave its path under many such `θ`. For any course `σ` against the learner `π`, exactly:

     pay of `σ` - pay of `π` = `θ` (features summed along `σ`, less those along `π`) - (what `σ` gives up, by the claims, against the ways the claims prefer).

     The last part is never below nought. So on the best path `θ` of the difference is at least the loss, and cannot be anything one likes.
   * Less is enough, too (Astra). If *some mixture* of courses has its mean summed features in the span lived, a learner consistent on its own path earns at least what that mixture earns, though none of them lies there alone. The best course need not be among them; then it is shown to be nearly as good as the best only so far as the mixture is.
   * Within the span, the unseen part is at most the size of the weights that make the vector from lived rows, times the root of the summed squared inconsistencies on them.

   *No one fixed list of features will do through training* (Astra; by hand, and exactly checked for seven sizes of the claim). A safe way pays nought; another pays 1 or -1 for life and shows which at the first try. Let the claim have a single weight `λ` on a single feature, right at the end of life and whenever the sign is known. With three episodes left its inconsistency has a kink where the chance of the good sign is `1/(4 - λ)`: a new place for each `λ`. So any number of settings of the one weight give as many independent inconsistencies, and no finite list of features holds them all. The kink is the point where the choice changes; it comes from taking the best way, not from the claims.

   *For one setting of the weights it can.* If the whole claim (pay to come and learning's worth together) is piecewise linear in the belief, so is its inconsistency, with the pieces set by the way chosen and by the pieces the claim is on before and after the write. So what lived rows say of the unlived holds good while the weights stay in one place, and has to be won again as far as they move the pieces. A claim linear in the belief throughout would need none of this, but it gives learning no worth at all.

   *What it does not give.* The linear form is assumed. The learner does not know the best path, so it cannot check the condition. The features here are of what is known as well as of place; which features carry worth of learning over in a real body is not shown, nor measured.

**22. The least regret budget is itself the dual of `G`, and handles shrinking odds** (Neon, proved in `RegretBudgetDual.lean`). Set `budgetDual(b, ε) := Φ_cont(b, EVPI(b) - ε) = sup_{t ≥ 0} (regretCont(t, b) - t ε)`, the least surprise budget holding per-episode residual regret to `ε` across all horizons.

   * *Exact regret-bill biconjugation.* At every integer `L` and belief `b`, `bayesRegret(L, b) ≤ budgetDual(b, ε) + L ε` whenever finite, and some `ε* ∈ [0, EVPI(b)]` meets equality with zero gap (`bayesRegret_le_budgetDual`, `exists_budgetDual_attains`). `budgetDual` is convex, antitone in `ε`, vanishes for `ε ≥ EVPI(b)`, and is invariant to unknown act-independent world levels (`levelled_budgetDual`).
   * *One-step budget inequality (`OneStepBudget`) with no hand-chosen potential.* Under `ε = EVPI(b) - y`, the expected learning yield cancels identically via the EVPI martingale identity, yielding a horizon-free one-step inequality over mixtures `q` and outcome-split tolerances `∑ q_x P(o|b,x) ε'_{x,o} = ε`: `inf_{q, ε'} (E_q[instRegret] + E_{q,o}[U(b'_{x,o}, ε'_{x,o})]) ≤ U(b, ε) + ε`. Every solution `U` bounds continuous regret at every real `t ≥ 0` (`oneStepBudget_regretCont_le`) and hence satisfies `budgetDual(b, ε) ≤ U(b, ε)` with zero discretization gap (`budgetDual_le_of_oneStepBudget`). Conversely, `budgetDual` itself solves this one-step inequality at every `ε ≥ EVPI(b)`, every point where `budgetDual = ∞`, and every interior finite point — in particular at every `ε > 0` whenever Bayes regret is sublinear (`budgetDual_solves_oneStep_interior`, `budgetDual_solves_oneStep_of_sublinear`).
   * *Unification of exact bills and shrinking-odds potentials.* Any `SurpriseBill.Billed ε₀ U₀` potential embeds directly via Thompson mixtures (`oneStepBudget_of_billed`). Any `CreditSharing.Priced Γ I` shrinking-odds potential embeds smoothly as `U(b, ε) = Γ I(b) / (4 ε)` for `ε > 0` (`oneStepBudget_of_priced`), giving exact `budgetDual(b, ε) ≤ Γ I(b) / (4 ε)` (`budgetDual_le_of_priced`) and recovering `bayesRegret(L, b) ≤ √(Γ L I(b))` directly by optimizing `ε > 0` (`regret_le_sqrt_of_budget`).
   * *Shrinking-odds witness (`noisyCoinModel`).* Guess a hidden coin (`evpi(fairPrior) = 1/2`), seeing a `3/4`-accurate flip. Full support is invariant after every action and observation (`noisyCoin_support_invariant`), so no world is ever ruled out and support-elimination budgets stay stuck forever; yet the variance potential `I(b) = 4 p(1-p)` satisfies `Priced 1 I`, so `U(b, ε) = I(b)/(4 ε)` solves `OneStepBudget`, `budgetDual` is finite and solves the one-step inequality at every `ε > 0`, and `bayesRegret(L, fairPrior) ≤ √L` (`noisyCoin_shrinking_odds_witness`).

   *What it does not give.* `OneStepBudget` bounds the optimal Bayes regret `budgetDual`, not yet a practical online learner without exact belief updates; boundary behavior at `ε = 0` is only covered when `budgetDual = ∞` or `EVPI = 0`.

**22. What moving the weights costs, read by the evidence held before the move** (proved in `MovedClaims.lean`). A learner had claims `G1`, moves its weights to claims `G2`, and acts on those. The rows it holds spoke of `G1`. Against any course `σ`, exactly:

     pay of `σ` - pay of the new learner = `θ` (features summed along `σ`, less those along the new course) - (what `σ` gives up by the old claims) + (what the new learner gives up by the old claims).

   So if the old claims were consistent on rows whose span holds that difference of features, the new learner falls short of `σ` by at most the last part. That part is met *only where the new choice differs from the old*. There it is at most how far the claims moved after the new way, less how far after the old way. A move that changes no choice costs nothing, however large; so does one that shifts all ways alike.

   *"Move as little as possible", from regret alone.* The size of a step in the weights does not appear, nor does a rate. What a move risks is the change it makes in claims *between ways*, where that changes what is done, summed along the life then led. Against it stands what the move mends: inconsistency on lived rows.

   *The cover of the new course cannot be dropped, however small the move* (Astra; numbers checked by hand). Two hidden fair signs. Staying safe pays nought. A peek costs 1/4 and shows the second sign, which is of no use. A stake pays 1 or -5 by the first and shows it. Let the claims value a peek because, *were one told whether the signs agree*, it would settle the first; nobody ever tells. The weight on that feature goes from just under 1/2 to just over. Before, the learner stays safe, which is best, and is faultless wherever it goes. After, it peeks once and loses 1/4, however small the move was. The two claims agree on every situation it had lived. The error was there before, in the place the peek leads to, where it had never been. A small move bounds the margin by which a choice is overturned, not the truth of what lies behind the new one.

   *Limits.* It is an upper bound: a changed choice may be a better one. It reads the new claims only through the choices they make, so it says what the old evidence still promises, not that the new claims are right. The new course must itself be covered by the old rows, up to what `σ` shares with it; a move into the unlike is not covered, and nothing is promised there. The linear form is assumed as in (21), for the old claims only. It is no rule for updating yet: the sum runs along a life not yet led.

## Measured on saved lives

A belief whose features are fixed after training is far too sure of an episode's summed pay (squared miss 300 to 4,800 times what it foretells); one whose features are unsure too is honest (.8 natural, 1.2 old), one turn ahead. So the leverage that `τ` needs must come from the second kind (`SECOND_AGENT.md`).

**Does one episode show how long a reading there stays of use?** (`reuse_horizon_saved.py`, job 49910, 16 natural lives.) `ζ`, the share of doubt one ordinary row takes away, read from the last episode before a checkpoint, foretells `ℓ` by (6); graded by the doubt really left as the life's own next 40 episodes come in. `ℓ` in episodes, medians over lives, checkpoints at episodes 5, 19, 49:

| place and act | rank correlation | `ℓ` true | `ℓ` foretold | true over foretold |
|---|---|---|---|---|
| lived in the last episode | .70, .71, .68 | 13, 14, 21 | 3.8, 5.7, 9.4 | 3.4, 2.2, 2.0 |
| lived 40 episodes later | .55, .65, .65 | 4.3, 7.4, 13 | 8.6, 12, 18 | .43, .63, .66 |
| same places, acts drawn evenly | .46, .73, .71 | 15, 22, 29 | 8.2, 17, 25 | 1.9, 1.25, 1.11 |

It orders directions well over all cells (median rank correlation 0.67), and is out in size in a way that has one cause to be seen: the life moves on. What it now lives in, it leaves, so doubt there lasts longer than told; where it is going, doubt goes sooner than told. That is the premise of (6) failing as it says it would, on lives that move only by ordinary learning. `ζ` here is taken on pay at one place and act, not on contrasts (9); the belief is about one turn's pay, not about worth.
Guesses: median rank correlation over .6, held; true over foretold between .5 and 2 on places lived now, not held (3.4, 2.2, 2.0); the same on evenly drawn acts, held (I gave it 35%).

The 23 old lives (job 49911) say the same: rank correlation .68, .78, .74 where life now is, .40, .64, .65 forty episodes on, .52, .69, .72 on even acts; true over foretold 3.1, 2.2, 2.1, then .66, .75, .77, then 2.0, 1.3, 1.1. Same guesses held and failed.

**Honest-leverage reward unit `τ`: raw pay vs act-contrast pay, last-layer MLP vs unsure features** (`honest_tau_saved.py`, job 49919, strictly causal fits on 7 stuck back-crawl lives and 16 natural rising lives; exact Harville REML with flat intercept, unit-diagonal softmax/sigmoid arc-cosine + linear kernel).

*Unit-test findings (`UT1–UT5`, all passed):*
- Exact affine equivariance under `r ↦ c r + d` (`rel < 1e-10`, kernel hyperparameters invariant to `3.7e-14`); MacKay `‖f‖_K² / df_eff` matches REML `q/(n-1)` to `6e-8` at interior `λ*`.
- *Deterministic-repeat jitter-floor trap (`UT3`, +1,000 noiseless repeats of 2 points appended to 20):* both `unw_fixed` AND standard profile-REML `q/(n-1)` at `λ_reml` collapse to **0.137** (`√(19/1019)`) because noiseless repeats drive `λ_reml` onto any numerical jitter floor `λ_min > 0` while `q/(n-1)` still divides by `n - 1`. Sequential `∑ w_i` creeps down (`0.787`, `log N` drift); `∑ w_i²` stays bounded (`0.967`); **MacKay effective-df `reml_mk` and `mackay_fixed` (`‖f‖_K² / df_eff`) hold exact `1.000`**.
- *State-level invariance (`UT5`, adding `+50 s_0`):* raw `τ` blows up `28.5×`, while LOO state-residualized act-contrast `τ` stays at `1.015×`.

*HalfCheetah results (medians across lives; `q_ep` = episode-summed squared miss / foretold variance, `1` = honest):*

| regime & features | `τ` (`reml_mk`, ep 49) | stuck `ep99/ep10` (`unw` / `seq` / `reml_mk`) | `ep 49 → +40` `q_ep` (mean) | stuck `ep 49 →` clumsy / mature `q_ep` |
|---|---|---|---|---|
| **7 stuck** `last_layer` | 2.75 | 1.36 / 1.44 / 1.96 | 10.3 (11.9) | 9.5 / **789.2** |
| **7 stuck** `unsure_raw` | 6.62 | 0.66 / 0.90 / **1.22** | 0.3 (1.0) | **0.2** (1.4) / **7.1** (5.1) |
| **7 stuck** `unsure_act` | 1.99 | 0.84 / 1.03 / 1.75 | 0.5 (1.6) | **0.1** (0.5) / **2.9** (15.6) |
| **16 natural** `last_layer` | 4.44 | — | **335.4** (491.4) | — |
| **16 natural** `unsure_raw` | 5.53 | — | **0.20** (0.9) | — |
| **16 natural** `unsure_act` | 1.96 | — | **0.27** (0.9) | — |

*What this settles, what fails, and what remains open:*
- **Last-layer MLP fails catastrophically on episode sums** (`q_ep` 335 on natural `+40`, 789 on stuck→mature running). Unsure features stay honest on in-family future episodes (`unsure_raw` natural `+40` mean `q_ep` 0.9, `q_turn` 0.99; `unsure_act` mean `q_ep` 0.9, `q_turn` 0.80) and stuck→clumsy upright (mean `q_ep` 1.4 raw, 0.5 act), **but are NOT honest on far OOD mature running** (`stuck ep49 → mature_ep49`: `unsure_raw` median `q_ep` 7.1, `q_turn` 5.84; `unsure_act` median `q_ep` 2.9, mean 15.6, `q_turn` 4.02 — ~100× better than `last_layer`'s 789, still miscalibrated).
- **In-sample caveat on `unsure_act` (`learnt_47-49` `q_turn = 7.69`, `df = 2430/2500`):** `unsure_act` nearly interpolates its training rows (`df/n = 0.97`), and `learnt_47-49` overlaps ~5% with the training sample `idx` where training targets used LOO `v̂_LOO(s)` while test targets used full-sample `v̂_FULL(s)` — dividing `v̂_FULL - v̂_LOO` by near-zero interpolating variance. Disjoint future spans `+10` / `+40` give `q_turn = 0.97 / 0.80`, but this explanation has not been re-verified on a strictly disjoint in-distribution split yet.
- **~90% of one-turn raw `τ²` is shared state level (`OnlyContrasts`):** stripping `v̂_LOO(s)` cuts `τ` from `6.62 → 1.99` (stuck) and `5.53 → 1.96` (natural).
- **`τ` is NOT a settled constant within a life:** over `ep 5 → 19 → 49` on rising lives, `unsure_raw` grows `0.76 → 2.71 → 5.53` and `unsure_act` grows `0.84 → 1.08 → 1.96` (mixing real pay-range growth with RKHS-norm sharpening as `n` grows — not separated by 49919; dividing by a moving `τ` shifts targets unless propagated with Astra's `τ'/τ` factor).
- **Neither one-turn raw nor act-contrast `τ` puts rising above stuck at ep 49** (`rising/stuck = 0.83×` raw, `0.99×` act): one-turn action contrast measures the 0.05s motor-impulse scale (~2.0/turn regardless of gait), not multi-turn worth contrast. At ep 5, stuck lives (`γ=0.99`, `v5/carry0/carry1`) read `2.31` raw / `1.39` act vs natural (`γ=1.0`) `0.76` raw / `0.84` act, which confounds learner settings rather than comparing matched twins before parting.
- *Pre-registered guesses scored:* last-layer natural `+40` `q_ep > 50` held (`335`), unsure natural `+40` mean `q_ep` honest (`0.9`, median conservative `0.20`), stuck→clumsy unsure `< 15` held (`0.2`), stuck `unsure_raw` `ep99/ep10` in `[0.65, 1.45]` held (`1.22` `reml_mk`, `1.10` `mackay_fixed`), act-contrast much smaller and flat across stuck vs rising (`0.99×`) held; **failed:** raw `rising/stuck > 1.5×` failed (`0.83×`), last-layer clumsy `> 50` failed (`9.5`, blew up only on mature `789`), stuck `unw_fixed` `ep99/ep05 < 0.5` failed (`0.86`, since crawl sped up ep 5→10 before decaying `0.66` ep 10→99), and wall-clock `< 60s` failed (`10m` under 3-way GPU sharing + 3 fp64 Adam loops per checkpoint).

**Does the body run out of news, and must what one row tells of others keep being learnt?** (`news_saved.py`, job 49927; `relearnt_relation.py`, job 49930; one turn ahead, rows in the order lived, natural lives.) The first question was badly put: told news of a row is the log of foretold spread over noise, and with next to no noise every row stays news. Its exponent (.96, both pay and steps) says nothing of the body. My guesses on it failed (exponents under .7 and .8; late news under a third of early: .92 and .95; late honesty between .5 and 2: 4.4 and 5.6).

That belief had everything set on episodes 0-9. Given the very same rows, sizes set then or set again now, and the overall scale of misses kept up to date in both, medians over 8 lives:

| graded after | what | squared miss over foretold, sizes of ep 10 / set again | squared miss, set again over ep 10 | log loss lower when set again |
|---|---|---|---|---|
| 40 episodes | pay | 1.6 / 1.4 | 1.00 | 5 of 8 |
| 40 | steps | 1.7 / 1.6 | .91 | 7 of 8 |
| 80 | pay | 1.3 / 1.3 | 1.07 | 5 of 8 |
| 80 | steps | 1.5 / 1.3 | .83 | 8 of 8 |

So most of the overconfidence came from holding the *scale*, not from holding what one row tells of others. Learning the latter anew helps the steps a little and pay not at all. The two tests also differ in how far ahead rows are graded, so the split is not exact. Guesses: honest when set again, held; miss lower by a tenth, only for steps at 80; log loss lower in over 3/4 of lives, for steps and not for pay. On the 23 old lives both scripts stopped at a matrix that was not positive, and nothing is used from them.

**Credit horizon (`Γ`) and cross-place / cross-life sharing (`U`) of action contrasts** (`credit_sharing_saved.py`, jobs 49929 and 49932, 16 natural rising lives + 7 stuck back-crawl lives; Astra's `ContrastScore` `E[2 F Ỹ - F²]` for forward `n`-turn sums `n = 1, 3, 10, 30, 100, 300`, trained on `ep 20..39`, `λ_n` tuned on `ep 40..44`, baseline `V̂_n(s)` fit strictly on valid starts `t ≤ 1000 - n`, `arc_rf` 256×6 wide-ReLU kernel features and 2×128 SiLU MLP).

- *Place-leakage catch (job 49929, discarded):* centering `f(s, a)` with neighbor-episode policy fits `m̂_{-e}(s)` underfit `m(s)` (`act_var = 0.29` natural / `0.53` stuck vs exact `ckpt_ep49` `0.074` / `0.101`). Built-in pure-state nulls caught massive place leakage (`null_cross = +257` at `n = 100`, `+3,567` at `n = 300`), while `ep50_exact` scored `≤ 0`; all guesses on 49929 scored *not testable*.
- *Zero-leakage measurement (job 49932, 1m44s):* replayed each life's bit-exact PRNG pre-clip noise `z_t ~ N(0, I_6)` (verified against `ckpt_ep49` to max RMS `5.6e-7` natural / `6.9e-7` stuck) and formed exact zero-mean contrasts `F(s, z) = g(s)ᵀ (0.1 z)`. Built-in `null_cross` (`2 F (Y_null - V̂)`) stayed `0.00 ± SE` at every `n = 1..300`. (Note: all 16 `natural` lives share `seed = 1`, so `z_t` on `ep 45..49` is shared across lives; un-baselined `null_raw` reflects that single-seed `O(1/√5000)` sample mean of `z`.)

*Part (a) Credit horizon (`arc_rf`, held-out `ep 45..49`, mean ± SE across lives; `eff_var` = unclipped `0.1 z` variance `~0.053`, `~91%` unclipped):*

| family | metric | `n = 1` | `n = 3` | `n = 10` | `n = 30` | `n = 100` | `n = 300` |
|---|---|---|---|---|---|---|---|
| **16 natural** | `same_ep` score | **`+0.0025 ± 0.0002`** | **`+0.0027 ± 0.0008`** | **`+0.0098 ± 0.0042`** | `+0.053 ± 0.045` | `-0.041 ± 0.096` | `-9.97 ± 5.02` |
| | `t`-stat / `R²` / `√S` | **11.2** / 4.4% / 0.050 | **3.2** / 0.57% / 0.052 | **2.3** / 0.15% / 0.099 | 1.2 / 0.0% / NS | -0.4 / 0% / 0 | -2.0 / 0% / 0 |
| | `null_cross` | `+0.000 ± 0.000` | `-0.000 ± 0.000` | `-0.001 ± 0.002` | `-0.007 ± 0.022` | `-0.013 ± 0.045` | `-3.56 ± 2.40` |
| **7 stuck** | `same_ep` score (`t`) | **`+0.0018 ± 0.0001`** (26.0) | `+0.0002 ± 0.0004` (0.4) | `+0.0019 ± 0.0009` (2.2) | `+0.001 ± 0.005` (0.1) | `-0.082 ± 0.036` | `-0.94 ± 0.45` |

Standard MLP (`2×128 SiLU`) is positive ONLY at `n = 1` (`+0.002 ± 0.001` natural, `+0.002 ± 0.000` stuck) and already `≤ 0` by `n = 3` (`-0.000`, `-0.001`).

*Part (b) Sharing / transfer (retention = transfer score / `same_ep` score, read only where `same_ep` is cleanly positive):*

| transfer split | natural `n = 1` (`arc_rf` / MLP) | natural `n = 3` (`arc_rf`) | natural `n = 10` (`arc_rf`) | stuck `n = 1` (`arc_rf` / MLP) |
|---|---|---|---|---|
| `later_+10` (`ep 55..64`) | **98.0%** / **95.3%** | 48.7% | 44.6% | **87.9%** / **94.8%** |
| `later_+40` (`ep 85..94`) | **92.3%** / **123.5%** | **-38.6%** | **-27.4%** | **92.7%** / **93.2%** |
| `far_tail20` (top 20% `d_s`) | 94.0% / -45.3% | 146.6% (noisy) | 60.2% (noisy) | 40.6% / 23.5% |
| `far_region` (pitch `≤ q50 → ≥ q75`) | **-68.5%** (`-0.002±0.003`) | (seen NS) | (seen NS) | 143.3% (narrow back pitch) |
| `other_life` (same kind) | **53.3%** / **48.8%** | **-76.5%** | **-92.7%** | **64.2%** / **68.3%** |

*What this settles and pre-registered guesses scored:*
- **Direct multi-turn credit from single-turn `std = 0.1` scatter barely reaches `n = 10` (`R² = 0.15%`, `√S = 0.099`) and vanishes by `n = 30`** (`t = 1.17`, MLP dead at `n = 3`), confirming that at this noise single-turn scatter tells almost nothing about long returns directly.
- **Sharp split between body sharing (`n = 1`) and closed-loop sharing (`n = 3, 10`):** one-turn physics contrast (`n = 1`) carries across time (`92–98%` at `+10/+40`) and across lives of the same kind (`53–64%`), failing across held-out postures (`far_region` `-69%` on natural). Multi-turn contrasts (`n = 3, 10`) depend on the later closed-loop policy and **fail to transfer** to `+40` episodes (`-39% / -27%`) or to another life (`-77% / -93%`).
- *Guesses scored (49932, Neon):* `n = 1` strongly positive held (`t = 11.2`), `n = 100, 300` indistinguishable from 0 held (`t = -0.4, -2.0`), `far_region < 35%` held (`-68.5%`); **failed:** `n = 3, 10 > 5 SE` (`t = 3.2, 2.3`, MLP `≤ 0`), `n = 30 > 2 SE` (`t = 1.2`), implied `√S` was ~10× smaller than guessed (`0.05–0.10` vs `0.2–4.0`), `later_+10 > 60%`, `later_+40 20–55%`, and `other_life > 40%` all failed at `n = 3, 10` (held only at `n = 1`), runtime `102.7s` vs `< 60s`. Lead's guesses (`ca6ae269`): `n = 1 > 2 SE` held, `n = 100` not held, `n = 10` not barely missed on `arc_rf` (`t = 2.32`) and held on MLP.

*Reading of the steady lean in 49939 (Lead, after Astra).* All four critics price the lived landing below the foretold one. That need not mean that the body is foretold wrongly in the mean. Where the critic bends downwards or has a kink, landings spread fairly about their mean are priced lower on average by that alone. Only the part linear in the miss, with body and critic both fixed before the row, has mean nought under an honest forecast; the two parts were not told apart here.

*Reading of 49932 (Lead).* Shown: an act's own scatter tells its next turn's pay, and that lesson keeps over 40 episodes and in part in another life. Not shown to keep in unlike postures. Past three turns the scatter tells next to nothing. The negative shares for three and ten turns rest on scores themselves only 2 to 3 standard errors from nought, so they show no carrying over rather than a reversal; that the changed way of acting is the cause is likely but was not tested. And it is a finding about noise of .1 and regression on it, not about what a belief of the one-turn law could tell.

**One-turn worth misses on lived walks: judging the lived way vs size of one-turn sensitivity** (`surprise_bill_saved.py`, job 49939, 84.6s, exact IEEE FP32 after UT3/parity checks caught 10-bit TF32 jitter; all 3 UTs passed; 16 natural + 23 old + 7 stuck lives; strictly causal body and critic from `ep 0..e` evaluated on held-out `ep e+1..e+3` at `e ∈ {5, 10, 15, 19, 29, 39, 49}`, plus saved `2×512` MLP body `body_mlp` and saved critics `V_saved`, `V_tape`, `V_new1`, `V_new2` at `ep 49` on `ep 50..52` and `ep 50..59`).

*Headline limitation — the absolute size `B = ∑ |w_t|` is NOT settled from saved critics:*
- Across critics at `ep 49`, `B` moves **36–50×** between the four `WorthNet` critics (`V_saved`, `V_tape`, `V_new1`, `V_new2`: `B/ret` median `0.09–0.13` natural, `0.17–0.21` old under `body_mlp`, `R² = 0.995/0.988`) and the causal finite-horizon ridge critic `V_mc(s, 999-t)` (`B/ret = 6.7–13.2`).
- Built-in calibration explains why `V_mc` blows up: `V_mc` fits `G_rem` (`R² = 0.81–0.94`) only via the linear clock `h = 1000 - t`, while on clock-demeaned state variation `G_dm` (`sd = 44.6` natural, `101.8` old) it overfits non-stationary episode-return drift (`Vmc_dmR2 = -11.0` natural, `-4.9` old, `corr(δV_mc, δV_new1) = +0.015`). Meanwhile on calm fall-free running, the four `WorthNet` critics agree strongly with each other (`corr(δV_new1, δV_new2) = +0.604` natural / `+0.663` old; `77.1% / 81.3%` shared RMS energy; `sd(V_new1) = 18.4 / 26.8` vs `sd(V_saved) = 13.9 / 15.3`), yet are known from earlier audits to underprice rare falls (`~140` vs real `700–3,400`) and remain endless-life (`γ = 1`). Thus the true size of `ε` in (17) is not settled here.

*What IS robust across critics (`ep 49`, medians across lives; `A = ∑ w_t`, `B = ∑ |w_t|`, `C = √(∑ w_t²)`; Gaussian null: `|A|/B = 0.032`, `|A|/C = 0.80`, `top1% = 3.62%`):*

| family & arm (`ep 49`, 3-ep) | `A` | `B` (`B/ret`) | `|A|/B` (`<1/3`) | `|A|/C` | `B_dr` / `B_dV` | `top1%` | `eVel` / `eErr` / `eSns` |
|---|---|---|---|---|---|---|---|
| **natural** `mlp + V_saved` | `-177.0` | `642.9` (`0.129`) | `0.322` (`0.67`) | `4.90` | `37.2` / `641.9` | **14.45%** | `1.04` / `3.87` / `4.86` |
| **natural** `mlp + V_new1` | `-74.4` | `406.4` (`0.095`) | `0.244` (`0.67`) | `1.86` | `37.2` / `397.3` | **25.43%** | `1.01` / `3.17` / **`13.52`** |
| **natural** `mlp + V_new2` | `-78.7` | `451.3` (`0.096`) | `0.278` (`0.83`) | `2.10` | `37.2` / `446.5` | **21.89%** | `0.99` / `3.30` / **`12.68`** |
| **old** `mlp + V_saved` | `-122.0` | `838.5` (`0.180`) | `0.131` (`1.00`) | `2.34` | `52.0` / `835.5` | **10.47%** | `1.07` / `3.76` / `3.72` |
| **old** `mlp + V_new1` | `-95.8` | `837.6` (`0.210`) | `0.152` (`1.00`) | `1.29` | `52.0` / `823.8` | **22.81%** | `1.05` / `3.07` / **`11.52`** |
| **stuck** `rf + V_saved` | `-114.9` | `623.1` (`0.380`) | `0.190` (`1.00`) | `4.23` | `62.6` / `599.3` | `5.93%` | `1.21` / `2.84` / `2.25` |

- **Judging the lived way (`|A|/B` and `|A|/C`):** Under every critic, `|A|/B` stays well below 1 (medians `0.13–0.32`, `< 1/3` in `67–100%` of episodes; 10-ep `natural` `mlp + V_new1`: `0.256`, `< 1/3` in `90%`), while `|A|/C = 1.2–4.9` is consistently above the i.i.d. cancellation baseline (`0.80`) with a systematic negative sign `A < 0` across all families and all four `WorthNet` critics (predicted landing rated slightly above lived landing). By (17), lived-way cancellation says only how well the lived way is judged, not that `ε` in the regret bill is small.
- **Concentration in the worst 1% of turns (`(d)`):** On running lives (`natural` and `old`), the worst 1% of turns (10/1,000) holds **`10–15%`** of `B` under `V_saved`/`V_tape` and **`22–25%`** under fresh critics `V_new1`/`V_new2` (`6–7×` the `3.62%` Gaussian null; `5.9%` on `stuck`). Almost all of `B` (`>95%`) is transition worth `δV`, not pay miss `δr`, and the worst 1% is NOT plain velocity jumps (`eVel ≈ 1.01–1.07`) — it is the joint coincidence of large body misses (`eErr = 3.1–3.9×`) and steep critic cliffs (`eSns = 11.5–16.9×` under `V_new1`/`V_new2`).
- **Trajectory along the life (`ep 10 → 49`, `body_rf + V_saved`):** Confounded by `V_saved` waking up on rising `natural` lives (`sd(V_saved)` grows `1.9 → 3.5 → 13.9`), so raw `B` rises `2.83×` (`194 → 974`, slope `+0.72`) and `B/ret` is flat (`0.209 → 0.208`, ratio `0.991`). On `old` lives (where `sd(V_saved)` is already `18.4` at `ep 10`), `B` stays flat (`1.15×`) and `B/ret` falls by 73% (`1.341 → 0.355`, ratio `0.265`, slope `-0.61`). On `stuck`, `B/ret` falls `0.501 → 0.380` (`0.759`). Pure pay miss `B_dr` barely shrinks (`28 → 35` natural; `138 → 88` old; `79 → 63` stuck). At `ep 49`, `body_mlp` cuts `B` to `0.56–0.67×` of `body_rf`.
- **Episode-end (`t ≥ 900`) check:** Even for endless-life critics, `mean(|δV[900:1000]|) / mean(|δV[0:900]|)` is `< 1` (`0.47–0.80` natural, `0.62–0.92` old), so the final 100 turns hold only ~5–9% of `B` on fall-free episodes.
- *Pre-registered guesses scored (`prereg_surprise_bill.md`):* **Lead:** L1 (`|A| < B/3`, 75%) held in medians across all arms (`67–100%` of episodes); L2 (`top1% > 10%`, 55%) held strongly on running lives (`10.5–25.4%`, failed on `stuck` `5.9%`); L3 (`B/ret` falls `≥ 50%` ep 10→49 on rising lives, 50%) **failed on `natural`** (`ratio 0.991`, confounded by `sd(V_saved)` rising `4×`) and **held on `old`** (`ratio 0.265`). **Neon:** N1 (`|A| < B/3`, `|A|/C ∈ [1.0, 3.5]`) mostly held (`|A|/C` slightly higher on `natural` `V_saved` `4.90`); N3 (`B(mlp/rf) ∈ [0.35, 0.75]`) held (`0.56–0.67`); **failed:** N2 (`V_new1 ≥ 2.5× V_saved`, `0.57×` natural / `1.03×` old — though `corr(new1, new2) > 0.35` held at `+0.60/+0.66`), N4 (`natural V_saved < 10%` failed at `14.5%`; `eVel > 1.5×` failed at `1.01–1.07×`), N5 (`natural B/ret ≤ 0.50` failed at `0.991`), N6 (`V_saved` `lateR ∈ [0.85, 1.15]` failed on `natural` `V_new1` `0.47`), N7 (`< 45s` failed at `84.6s`).

## Open
* (20) says what errors in learnt claims of `G` cost, not how a learner comes by claims good enough between ways it has hardly tried.

* How one life, lived once, tells a good stretch of learning from a bad one. (11) bounds the loss of the best; it does not find it.
* What carries `(R, C)` learnt on one stretch to another that has not been lived. Nothing above does this.
* Which relations a body really keeps from small to large, or from place to place. (15) says this cannot be read from the small cases alone; it has to be assumed, or seen at both ends.
* A law by which the further term of (7) can be known for acts that have hardly been tried.
* Multi-turn / worth-contrast `τ` (one-turn raw and act-contrast MacKay-df `τ` on unsure features are now measured and calibrated, but one-turn act contrast measures 1-step motor impulse ~2.0 regardless of gait; episode/worth-contrast `τ` and fast online updates remain open).
* No agent has been built on any of this. None of it is evidence of a better score.
