# Loss against the Bayes-optimal agent, read on the agent's own path

(Astra, `proofs/AstraOneCritic.md`; refereed, and checked with exact sums on a three-turn case with the write differentiated through.) Earlier bounds asked about walks the agent never took, or charged for everything the belief might hold. This one asks how far the agent's own acts are from standing still under **one full slope: pay to come, through the body and through its own next belief.**

## The bound

Let z = (place, belief, turns left), z' = F(z, a, chance), the write included. W is the best value among allowed ways near the agent's own, with the agent's own way among them, all means under the agent's belief, W's slope in z being Q's at its best act (true for act limits that do not move with z), Q its worth of acts, b the best act at a lived z, a the act taken. η is what the best way of all earns beyond W.

1. The loss splits over the agent's own turns, exactly: loss = η + E Σ [Q_i(b_i) − Q_i(a_i)].
2. Let p be any guess at the slope of W in z, 0 at the end. Read on own rows

       g_i = E_i[pay slope in the act + F_a' p next],
       c_i = E_i[pay slope in z + F_z' p next] − p_i,

   and let T carry a change of act i through z to later turns j, later acts held as they were. Then f = g + Tc is the agent's **own full slope**, the same whatever p is.
3. The true slope is Q_a = f + T(H), H_j = Q_z(b_j) − Q_z(a_j), how much the later best acts differ from those taken.
4. Let Q bend down in the act by at least κ between a and b, and |H_j| ≤ L_j |b_j − a_j|. With w_i = |f_i, less any push into an act limit| / √(2κ_i), M_ij = ‖T_ij‖ L_j / √(κ_i κ_j), N turns and all sizes root mean square,

       **loss ≤ η + ‖(I + M + … + M^(N−1)) w‖².**

*Why.* Bend gives Q(b) − Q(a) ≤ |Q_a less push|²/(2κ) and |b − a| ≤ √(2/κ)·√(Q(b) − Q(a)). So the root losses X obey X ≤ w + MX. An act changes later turns only, so M is strictly triangular and the sum ends. ∎

**Bend in the act can be traded for two other conditions,** Δ_i = Q_i(b_i) − Q_i(a_i):

- √Δ_i ≤ α_i × |slope less push| . Bending down by κ gives α = 1/√(2κ). A stretch of equally good acts is fine if worth falls off at least quadratically beside it; a very flat top like −a⁴ is not.
- Near an act limit with a known bend κ, |slope less push| can be sharpened to √(|f|² − dist(f, κ(allowed moves))²), which is √(2κ × the most a quadratic could still gain). It counts the push rightly just inside the limit too.
- The gap between W and Q at the act taken, as a function of z, bends up by at most L_j and the act stays allowed nearby. The gap is never negative, so its slope obeys |H_j|² ≤ 2 L_j Δ_j. Two equal tops can break this: with Q = za on [−1, 1] the gap has a kink. For Q = za − κa²/2 the gap bends by 1/κ, so the act's bend comes back through L.

Then w_i = α_i |slope left| and M_ij = α_i ‖T_ij‖ √(2 L_j). Where the first fails, at a false top, add the root of the missing part (Δ_i − α_i²|slope|²)₊ to w_i. That is what a false top costs, and no slope shows it.

**In words: if there is no false top between its acts and the best ones, and later mistakes do not feed back strongly, an agent whose every act has nearly zero full slope loses little against the best way near its own.** The loss goes with the *square* of the slope that is left.

**How tight.** Three turns, one unknown weight, nine hand-picked agents: the bound held for all, at 1.5 to 2.2 times the loss for sensible ones and 4.9 for one far off. The leftover slope alone, without M, falls below the loss in several cases, so M is needed. Nothing is known at 1,000 turns.

**It is silent on failing to look at all.** Turn 1 shows Y = aθ + noise at cost ka²/2, turn 2 pays cθ − c²/2, all variances 1. At a = 0 every slope is 0, yet for k = .5 the best a is .64 and the loss .043. Worth bends *up* at 0 there: a false top. And f counts learning only as far as the agent's later acts already answer to it. If they ignore the belief, that worth sits in TH and in the later losses.

**The bend sees what the slope does not** (Astra; checked by hand). If a row at rest shows nothing about θ and an act of size t in direction u shows A_u θ t + noise of variance R, the landing depending on neither act nor answer, the worth of acts bends at rest by

    pay's own bend  +  D_next : [C A_u' R⁻¹ A_u C],      D from `ONE_CRITIC.md`.

In the example, with variances v and s², that is λ = v²/s² − k. **Here rest is a false top exactly when λ > 0.** (In general λ > 0 proves it is no top, and λ ≤ 0 does not prove it is one.) The loss is then (√(v²/s²) − √k)² s²/(2v) = .043. So the bound can take the bend in as well: where √Δ_i ≤ α |slope| + β × (upward bend) + e_i, add β × (upward bend) to w_i and charge only e_i as unseen. The price is one more thing no own row shows: at the only belief ever held here, every later gap and its slope is 0 and only its second derivative is not. With contacts, a better act a finite step away can stay hidden though every derivative is known.

## How it grows with the length of life

Read each act as the rule's own act plus a small change, act = π(z) + u, later turns going on by π. Everything above stays exact, with F_z replaced by the closed loop F_z + F_a π_z, the pay slope in z by r_z + r_a π_z, and H by the slope in z of W(z) − Q(z, π(z)), which is never negative. f is then another slope: later turns answer the nudge by π. If the actor's weights change by updates of their own, they belong in z. So what matters is how the *self-correcting* walk passes on a nudge, not the bare body.

Let 1/√(2μ) stand for α, L bound the bend of that gap, a first nudge be at most b and shrink by ρ each turn. With γ = b√(L/μ), if ρ + γ < 1,

    loss  ≤  η + [ (1 − ρ) / (1 − ρ − γ) ]² ‖w‖²,

with no N in it. **This holds for a known body only.** A belief about a fixed body never forgets a nudge: its mean carries it on whole, so ρ is 1 in that direction, and the factor on a root loss is (1 + γ)^(N−1), about 20,000 for γ = .01 and 1,000 turns. For the belief what has to be small is the nudge itself, which shrinks as the uncertainty does, times its effect on later losses, summed over the life (next section).

If nudges are gone after k turns, the same holds, again for a known body, with factor 1/(1 − kγ) in place of the bracket, for kγ < 1.

**Forgetting nudges is not enough by itself.** Mistakes can be relayed: this act is a bit wrong because the next one is, and so on. *Example:* z next = a, the agent always plays 0, Q_i = (q_i + Lz)a − κa²/2 with q_i = v_i + (L/κ)q_{i+1}. Every nudge is gone after one turn, and the bound is met with equality all along the life. So γ, how much a nudge now changes the *loss* of later acts, has to be small too. It is not measured for HalfCheetah.

### Through the belief

(The counterexample is Astra's, the bound the lead's; refereed.) Leave out the place and suppose a nudge to the belief is carried on whole. Then M_ij ≤ g_i h_j for all later j: g_i is how far act i can shift what will be believed, h_j how much the loss of act j answers to that. Exactly,

    (I − M)⁻¹ at (i, j)  =  g_i h_j Π_{i<k<j} (1 + g_k h_k)      for j > i, when M_ij = g_i h_j.

So the relays multiply by at most exp(Σ g_k h_k). They die out as acts stop being able to shift the belief, or as later losses stop answering to it. How fast depends on what limits a row:

- Where row noise does, g falls like the uncertainty. If that is 1/k and h stays level, the factor grows like N^c and not like (1 + γ)^N.
- **In a nearly exact body, as here, g falls like the root of the uncertainty.** The factor then grows like exp(2c√N), about 10¹³ for c = .5 and 1,000 turns. Directions not yet tried don't fall at all.

Even with no relays one shift reaches every later act, and the plain sum g_i Σ_j h_j w_j is left: up to √N times the size of w for one early shift, and up to order N if every act shifts the belief alike.

**That part cannot be paid for out of the uncertainty removed on the lived path.** The lead hoped so, since only so much can be removed in a life. *Counterexample:* θ ~ N(0, 1). The first act shows (a + 1/N)θ + noise. Then N times Y_j = θ/N² + noise is seen and bN²Y_j − b²/2 is paid. The first act's own pay is set so that its worth is quadratic with bend 1. The agent always plays 0. Then its slope on turn 1 is 0, all leftover slopes squared sum to about 1/(2N), the uncertainty removed goes like 1/N², and the loss is about ½ for every N. What the act taken taught is tiny. The best act, near 1, would have removed half of all the uncertainty, and that would have been used N times.

### A statement that does not grow with life, for a given worth of the lesson

(Astra; refereed.) Let π be the agent's own way of going on, a its first act, b the Bayes-optimal one, D(b) what the best later way gains from what b teaches, against the best later way without it. If under π the act a is within δ of b, and after b the agent's later acts fall short of the best by at most ε D(b), then

    loss  =  Q^π(b) − Q^π(a) + (shortfall of π after b)  ≤  δ + ε D(b).

For quadratic later tasks on rows the acts do not steer, later acts that miss the best *response to this lesson* by a share e, and nothing else, give ε = e². **An agent whose later acts make 95% of the best response loses a quarter of a percent of the lesson's worth before its cost.** (Throwing away 5% of the information loses 5% instead.)

**That can still be nearly everything there was to gain,** since D(b) may itself grow with life. In the family above, with its first pay kept and e = .05:

| turns | D(b) | .0025 × D(b) | net gain of the best way | share of it lost by the best first act for such an agent |
|---|---|---|---|---|
| 100 | 25 | .06 | .50 | under 1% |
| 1,000 | 250 | .63 | .50 | about 45% |
| 10,000 | 2,500 | 6.3 | .50 | about 92% |

**When acts steer, a share held at every turn is not yet a share of the whole.** Let β be the best way that goes on without the lesson, d_π and d_β the gaps in worth of the two at a state, F the gap between the best way and β. If d_π ≤ e² d_β at every turn of the agent's walk after b, then

    shortfall  ≤  e² D / (1 − ρ),      whenever  E_π Σ (next F under π − next F under β)  ≤  ρ E_π Σ d_β,   ρ < 1.

The term is 0 if both walks meet the same tasks. It is needed: *example,* N signs are told at once, each turn asks for a fresh one, loses s(sign − act)², and s falls to 0 for good if the act is 0. Without the lesson the best is to act 0, lose 1 and be done. An agent that answers (1 − e) of each sign loses e² a turn and keeps the stakes alive, N e² in all. Using the lesson well led to more places where it was needed. ρ is not measured for HalfCheetah.

The share also has to hold **after the act not taken**, at beliefs the agent has not had.

So what one would like from an agent is **a rule and a critic that answer rightly to beliefs it has not had yet**, and not only small slopes where it has been. With a small δ that is sufficient; it is not shown to be necessary. Own rows can refute it and cannot certify it, so much rests on the form.

## What it says about the agent we want

- **State (place, weights and their uncertainty), slope taken through the write.** This is the governing idea, now with a bound. An actor that treats its belief as fixed has the learning part of the slope still standing, in w.
- **One critic is enough as an object, with no second or third one,** if its slopes across the lived beliefs are right, which values on own rows cannot make sure of. The learning part is what comes back when the critic at the next (place, belief) is differentiated through the belief's own update. For a body linear in its weights, hold the row's standard-normal source of chance fixed and let the act move (e the surprise Y − b − Am)

      the landing by  b_dot + A_dot M,    the mean by  C' A_dot' S⁻¹ e,    the uncertainty by  −T_dot.

  (These are the averages given the row's answer, not the moves for one fixed draw.) A lived row is a fair draw of this at the act taken, *under the belief and not for the one actual body*, if: the body is linear in its weights and Gaussian, noise is fresh and of a size the act does not change, the act was chosen from the past alone, what a row can tell does not jump there, and the critic was fixed before the row and has the right slopes in place, mean and uncertainty. No inverse bend, no bonus, no extra row. It agreed with the exact slope to seven decimals at three acts; one draw is noisy, spread .29 to .42 on slopes of .03 to .96. (`ONE_CRITIC.md` has the average. Only the totals agree, not part by part.)
- **Small misses in worth are not enough.** c is a miss in the *slope* of worth. *Example:* act a costs κa²/2, moves the place to a, last pay is β × place. At a = 0 every pay and every miss is 0, and the loss is β²/(2κ).
- **Convex in the belief is not enough either.** Two tasks can agree on every value along all beliefs an act leads to and have learning slopes of opposite sign. What is missing is how worth changes *across* the lived beliefs.

## What it does not say

- η: a distant better way is outside it, always. No slope on own rows shows one.
- **No false tops between a and b,** or their cost added. With contacts that is a real assumption, not a detail, and so is a bounded bend of the gap in z.
- M can grow badly over 1,000 turns, through the belief if not through the walk.
- Everything is under the agent's belief. What the belief gets wrong is charged elsewhere (`KNOWN_OR_WORKED_OUT.md`).
- One tape gives draws of f and not its mean.

## Errors that average out, and those that don't

(Astra, [proof](proofs/AstraPooledSlope.md); refereed.) The bounds above add up squared slopes place by place. On a walking body those slopes are nearly all chance ([WHAT_TEACHES_THE_SLOPES](WHAT_TEACHES_THE_SLOPES.md), last section), so such a sum would be hopeless to measure. What a lasting change of the agent can and cannot mend come apart:

- Let c be the size of the slope of **whole-life pay in the agent's own settings**, measured with the summed bend, and r² what no setting can mend: the smallest summed bend-weighted gap between the best acts and any act the settings can reach. With α the size of what steering feeds back, as a share of the root of twice the loss, and α staying away from 1,

      √(2 loss) ≤ [αc + √(c² + (1−α²) r²)] / (1−α²).

  No single place's slope has to be known, only their sum through the settings. Own rows can estimate the slope that goes into c. The bend, r² and α involve the best worth and are not read off own rows. This wants the best act inside its limits and the worth quadratic in the act; elsewhere there are remainders.
- The feedback has a plain meaning. The slope of pay in a setting is the summed slope of the best worth in the acts, minus **how much the change alters visits to places, each weighted by what the agent already loses there**. Near the best that is second order, at a fixed length of life.
- r² is not noise in the readings. Two places that want +1 and −1 from one shared act, at a cost of half the squared miss, have c = 0 and lose ½ every turn. A small r needs an actor that can tell places and beliefs apart.
- Chance only enters through the summed reading. For one unrestricted unknown law, a mean over later pay cannot be estimated without bias from one life with a variance below the sum, over the turns not yet known, of the squared jump each turn makes in the forecast; pooling places that share a law is what lowers it, and a known body removes its share. A reader with a prior is not bound by this. "The effect squared over the scatter of pay" is **not** a limit: some known patterns of pay give away the sign at once (this corrects the lead).
- **When α stays away from 1.** In a steered walk whose unsteered share φ of a nudge survives a turn, and a setting wrong by g, α tends to |gφ|/(1−φ²), whatever the length: .27, .06 and .54 at 1,000 turns in three such walks, and 32 or 112 in two that never forget. Only the part of the feedback that hides the slope hurts, and in four of those five there was none, which gives √(2 loss) ≤ √(c² + r²). Not measured on HalfCheetah.
- **What a setting is here.** Something chosen once that acts all life long: how the agent sees, acts and writes. The actor's present weights are part of the state if they are rewritten, and are not such a setting. A slope of pay with later writes left out is not this c. For an agent that learns, much of a setting's effect runs through what it comes to know, and there α can come so close to 1 that the bound says nothing: with N later uses of one lesson never sought, c = 0, r² = 1/N, and the loss is about ½ for every N.
