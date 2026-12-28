# What must a critic of the best later way see, and what can one life teach it?

(Astra; checked by hand, not yet refereed.) `WHEN_A_TRY_PAYS.md`: a critic that values acts as if the present rule went on stalls at a habit, one that values the best later way nearly does not. The critics of v1 to v6 value the present rule and see only the place, not the memory. Both would have to change. Q*(b, a) is the exact worth of act a at a fixed place and time when the memory is b and everything later, learning included, is done as well as can be.

## How much of the memory

- **To be right to within ε at every act,** two memories may share a code exactly if, for every act, Q* differs by at most 2ε over all memories with that code.
- **To be learnable by a one-step equation for any way of going on,** all memories with the same code must also foretell, for each act, the same mean pay and the same chances of the next place and next code.
- Place, view μ and doubt v of a difference in pay are not enough in general: they must also fix how much of v each act can resolve, and its cost.

**If all later rows read one body law in r directions** (rows Gaussian and linear in U'θ, θ the body, U with r columns), the mean of U'θ and its r × r covariance are enough. r counts every direction that later rows can read and that bears on pay, also those that pay nothing themselves but tell of others.

**That many can be needed.** Two turns: choose a direction u in the unit ball, collect and see u'θ, then choose b in [−1, 1] and collect b u'θ. Then Q*(u) = u'm + E|u'θ|. From it one can read off m and all of the covariance. So a continuous exact code needs r + r(r + 1)/2 numbers. At m = 0 and covariances of at most 1, two memories that share a code to within ε can differ in covariance by at most 4ε√(π/2) in any direction.

So the critic must see the mean *and* the spread of the belief, in the directions that matter later. How small r is for HalfCheetah is not known.

**But not all of it for each act.** The count above is for one code that must answer for every act. If the memory can be asked about the act in hand, the same example needs two numbers, u'm and u'Cu. More generally, let the last choice be between fixed ways whose differences in pay are linear, Lθ, and let act a show the row Y first. Then all that enters for a is the mean Lm and the covariance of how that mean would move,

    L C_θY C_YY⁻¹ C_Yθ L'.

With two ways that is two numbers, however large the body: **what the difference in pay looks like now, and how much this act would move that view.** The memory must still hold how the act's row goes together with later pay, and which L matters after long steering is not known.

## What lived rows teach it

Let H be any critic with worth 0 at the end of life, g its best act, x = (place, code, time). At each lived row i write

    r_i  =  E_i[ pay + H(x', g(x')) ] − H(x_i, a_i),          A_i  =  φ(x_i, a_i)' − E_i φ(x', g(x'))',

E_i being over the one-step law at the lived place and act only. If the critic's error is Q* − H = φ'b in some shared features φ, then exactly

    A b = r + η,        η_i = E_i[ V*(x') − Q*(x', g(x')) ] ≥ 0.

η is what the critic's own choice of the next act gives up. For a fixed rule in place of g and of the best it is 0.

- **What carries over.** If the difference between two unlived worths has features l = A'w, its error is w'r + w'η. For a fixed way of going on, that is all one-step equations at lived rows can say: if l is not such a combination, they leave the difference open.
- **A bound with η inside.** Let G = A'A, |x|_G† the length of x measured by G's inverse on its range, and let l and all differences d = φ(x', a) − φ(x', g(x')) lie in that range. If γ² = Σ_i (E_i sup_a |d|_G†)² < 1, then

      error of the difference  ≤  |l|_G† × |r| / (1 − γ).

  *Why.* η_i is at most E_i sup_a d'b, so |η| ≤ γ|Ab|, and |Ab| ≤ |r| + |η|. ∎

**This answers "worked out correctly" with a check on own rows** for one named way σ: small misses at lived rows, and features in which σ's difference from π is a combination of what those rows read. No rows of σ's walk are asked for. All the weight is on the features: that Q* − H is linear in them, that l is in the range, that γ < 1.

*If rows are used as they came* instead of with E_i, their chance part has to be charged too, and rows already used to fit H are not fresh evidence.

## The hole that is left

The memory moves along one path. **How the worth changes with the memory across that path can be missing from every row,** and a critic may have any slope there without one lived miss. Taking the derivative of the belief's own update tells where the memory would have gone, not what that would have been worth. In a body that restarts, the same places come back with a later memory, which gives some spread along the path and none across it.

So the worth of memory must be tied together by the form of the critic: by what the belief's mean and spread do to later pay in *any* direction, learnt where they did vary. Whether one such form is both true enough and small enough is open.
