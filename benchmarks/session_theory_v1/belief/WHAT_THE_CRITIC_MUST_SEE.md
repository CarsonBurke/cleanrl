# What must a critic of the best later way see, and what can one life teach it?

(Astra; checked by hand and refereed, repairs applied.) `WHEN_A_TRY_PAYS.md`: a critic that values acts as if the present rule went on stalls at a habit, one that values the best later way nearly does not. The critics of v1 to v6 value the present rule and see only the place, not the memory. Both would have to change. Q*(b, a) is the exact worth of act a at a fixed place and time when the memory is b and everything later, learning included, is done as well as can be.

## How much of the memory

- **To be right to within ε at every act,** two memories may share a code exactly if, for every act, Q* differs by at most 2ε over all memories with that code.
- **To be learnable by a one-step equation for any way of going on,** it is enough that all memories with the same code also foretell, for each act, the same mean pay and the same chances of the next place and next code. It is needed if the equation is to hold for every function of place and code; a single pay may ask for less.
- Place, view μ and doubt v of a difference in pay are not enough in general: they must also fix how much of v each act can resolve, and its cost.

**If all later rows read one body law in r directions** (rows Gaussian and linear in U'θ, θ the body, U with r columns, the prior Gaussian, noise and row coefficients known at each place, pay known or itself such a row), the mean of U'θ and its r × r covariance are enough beside place and time. r counts every unknown direction that enters pay or the law of a later row on any allowed way.

**That many can be needed.** Two turns: choose a direction u in the unit ball, collect and see u'θ, then choose b in [−1, 1] and collect b u'θ. Then Q*(u) = u'm + E|u'θ|. From it one can read off m and all of the covariance. So a continuous exact code needs r + r(r + 1)/2 numbers. At m = 0 and covariances of at most 1, two memories that share a code to within ε can differ in covariance by at most 4ε√(π/2) in any unit direction.

So in general the critic must see the mean *and* the spread of the belief, in the directions that matter later. How small r is for HalfCheetah is not known.

**But not all of it for each act.** The count above is for one code that must answer for every act. Asked about the act in hand, the critic can do with less. Let act a show one row Y, after which one of a few fixed ways is chosen for good. Let the ways' differences in pay be L_a θ, with θ and Y jointly Gaussian and L_a and the ways' constants the same whatever Y turns out to be. With two ways and B from `WHEN_A_TRY_PAYS.md`,

    Q*(a) = mean pay of a + mean pay of the first way after a + B(L_a m, L_a C_θY C_YY⁻¹ C_Yθ L_a').

(C_YY includes the row's own noise.) So all that enters *for the worth of finding out* is two numbers, however large the body: **what the difference in pay looks like now, and how much this act would move that view.**

- That is what the critic must be *given*. To supply it for any act, the memory must still hold how each act's row goes together with later pay.
- If later acts can also be chosen by what Y was, more of the belief enters.
- **It does not cover a turn of walking,** where the row is also the next place, so that L depends on it. Which L matters after long steering is the main gap between this and a gait.

## What lived rows teach it

Let H be any critic with worth 0 at the end of life, g its best act, x = (place, code, time). At each lived row i write

    r_i  =  E_i[ pay + H(x', g(x')) ] − H(x_i, a_i),          A_i  =  φ(x_i, a_i)' − E_i φ(x', g(x'))',

E_i being over the *belief's* one-step law at the lived place, memory and act, and φ being 0 at the end of life. (Q* is a worth under the belief, so only that law makes the next line true. How far the belief's law is from the body's is a separate charge. In one life that miss does not average out.) If the critic's error is Q* − H = φ'b in some shared features φ, then exactly

    A b = r + η,        η_i = E_i[ V*(x') − Q*(x', g(x')) ] ≥ 0.

η is what the critic's own choice of the next act gives up. For a fixed rule in place of g and of the best it is 0.

- **What carries over.** If the difference between two unlived worths has features l = A'w, its error is w'r + w'η. For a fixed way of going on, that is all one-step equations at lived rows can say: if l is not such a combination, they leave the difference open.
- **A bound with η inside.** Let G = A'A, |x|_G† the length of x measured by G's inverse on its range, and let l and all differences d = φ(x', a) − φ(x', g(x')) lie in that range. If γ² = Σ_i (E_i sup_a |d|_G†)² < 1, then

      error of the difference  ≤  |l|_G† × |r| / (1 − γ).

  *Why.* η_i is at most E_i sup_a d'b, so |η| ≤ γ|Ab|, and |Ab| ≤ |r| + |η|. ∎

  Rows may carry any positive weights. **Without weights it is empty in the plainest case:** two stages, two acts, one feature per place and act, every act lived once gives γ = 2, and living it all fifty times still does. Weight .4 on the first stage gives γ = .8, with a bound of 11.8 on a true error of .55. Valid, loose.
- **A sharper one keeps signs.** For each next act write d = A'w and let g beat it by G in H. Its true advantage over g is exactly −G + w'r + w'η, and since η ≥ 0 only positive weights can swell it. With

      b_i = E_i sup_a (−G + w'r),      M_ij = E_i sup_a max(w_j, 0),      (w = 0 at a = g)

  η ≤ b + Mη. If M's spectral radius is below 1, η ≤ (I − M)⁻¹ b. **If positive weights fall only on rows of later turns, that always holds,** however large they are, and the sum ends after as many steps as there are turns. If the features miss Q* − H by up to ε, add ε(2 + 2|w|₁) inside the sup at a ≠ g, once, and ε(2 + 2|w₀|₁) for the wanted difference itself, w₀ its own weights.

- **One target needs less.** To bound w₀'η for a single wanted difference, any λ ≥ 0 with (I − M')λ ≥ w₀ gives w₀'η ≤ λ'b. Rows that feed only on themselves elsewhere don't matter.

**When it fails, rows can leave the answer open altogether.** Two turns. The lived root and the lived last act g both pay 0, and H = 0. Let φ be 1 at the root, 0 at (last place, g) and 1 at (last place, a), where the unlived act a pays θ ≥ 0. The features are exact, every miss is 0, and d lies in the range. Yet the equation for η₁ reads η₁ = η₁, and every θ fits. The root's worth is asked to tell what a pays, and what a pays is what the root's worth is made of. Feeding back at less than full weight does no such harm (M = ½ gives η ≤ 2b). **At full weight, the evidence about a later comparison must come from rows that read pay further on, or from the belief about the body, and not from the critic's own worth of the place that led there.**

**What this answers.** For one named *fixed* way, use its own critic: η = 0, no γ or M is needed, and the error is at most |l|_G† × |r|. For the *best later* way η has to be charged as above. Either way it answers "worked out correctly *from the belief*", not "true of the body". Rows of the unlived way are not needed if the features tie it to rows that were lived. All the weight is on that: an error that lives only at unlived places shows in no row. Being within ε everywhere can still lose up to 2ε at each turn, and these add up.

*If rows are used as they came* instead of with E_i, each adds its own miss s_i, [pay + V*(x')] less its mean, and the difference picks up −Σ w_i s_i. It averages out under the belief's law, not for one actual body. Weights chosen after seeing later rows give that sum no reason to average out. Rows already used to fit H are not fresh evidence.

## The hole that is left

The memory moves along one path. **From equations at lived memories alone, how the worth changes with the memory across that path can be missing,** near the path entirely. The view's expected next value is its present value, so a slope in the view that is the same at every next place cancels inside E_i, while a bend does not. Taking the derivative of the belief's own update tells where the memory would have gone, not what that would have been worth. In a body that restarts, the same places come back with a later memory, which gives some spread along the path.

So the worth of memory must be tied together by the form of the critic. Part of that form is known without any row:

- For a fixed later way, a rule from place and rows seen that does not itself read the belief, worth is exactly **linear** in the belief, taken as a law over bodies.
- The best later worth is the most of such lines, so it is **convex** in the belief. That bend is what finding out is worth.

Whether one form with this property is both true enough and small enough is open.

## Can the worth of memory be learnt from pay instead?

(Astra; checked by hand and refereed.) A critic with a free dependence on memory is not in itself worse, since it may happen to hold the right rule. What costs is dependence that is unknown and that only pay can tell.

Take r unknown numbers g ~ N(0, R² I/r). In each of N episodes the agent picks a loading x with |x| ≤ 1 and is paid x'g + s × chance, and nothing else tells of g.

- **Free.** After n episodes no agent, not even the Bayes-optimal one, can expect more from the next, on average over g, than

      R √min(n/r, nR²/(r²s² + nR²)).

  A fixed share of what there is to earn needs about max(r, r²s²/R²) episodes.
- **Given the direction.** Told only the *line* g lies on, neither its sign nor its size, the agent loses at most c_r R + 4s√N/√(2π) in all against knowing g (c_r ≤ 1 and near 1).

With r = N = 100 and R = s, the first earns at most 6.7R in the whole life, the second at least 82R.

This is an example, not an estimate for HalfCheetah. It fails to bite if ordinary rows tell more than the total does, or if few directions matter. What it prices is knowing *which direction* matters, not having a well-shaped critic. For the design: one life has about a hundred restarts, so **if** the many rows about the body tell that direction, how worth depends on memory should follow from the belief about the body and not be left for pay to teach.
