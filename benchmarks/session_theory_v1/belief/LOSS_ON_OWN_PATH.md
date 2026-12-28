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

## How it grows with the length of life

Read each act as the rule's own act plus a small change, act = π(z) + u, later turns going on by π. Everything above stays exact, with F_z replaced by the closed loop F_z + F_a π_z, the pay slope in z by r_z + r_a π_z, and H by the slope in z of W(z) − Q(z, π(z)), which is never negative. f is then another slope: later turns answer the nudge by π. If the actor's weights change by updates of their own, they belong in z. So what matters is how the *self-correcting* walk passes on a nudge, not the bare body.

Let 1/√(2μ) stand for α, L bound the bend of that gap, a first nudge be at most b and shrink by ρ each turn. With γ = b√(L/μ), if ρ + γ < 1,

    loss  ≤  η + [ (1 − ρ) / (1 − ρ − γ) ]² ‖w‖²,

with no N in it. **This holds for a known body only.** A belief about a fixed body never forgets a nudge: its mean carries it on whole, so ρ is 1 in that direction, and the factor on a root loss is (1 + γ)^(N−1), about 20,000 for γ = .01 and 1,000 turns. For the belief what has to be small is the nudge itself, which shrinks as the uncertainty does, times its effect on later losses, summed over the life. That version is not worked out.

If nudges are gone after k turns, the same holds, again for a known body, with factor 1/(1 − kγ) in place of the bracket, for kγ < 1.

**Forgetting nudges is not enough by itself.** Mistakes can be relayed: this act is a bit wrong because the next one is, and so on. *Example:* z next = a, the agent always plays 0, Q_i = (q_i + Lz)a − κa²/2 with q_i = v_i + (L/κ)q_{i+1}. Every nudge is gone after one turn, and the bound is met with equality all along the life. So γ, how much a nudge now changes the *loss* of later acts, has to be small too. It is not measured for HalfCheetah.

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
