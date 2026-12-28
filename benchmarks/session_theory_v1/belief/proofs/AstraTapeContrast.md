# How one tape can certify a contrast when later choices change

**Scope.** This is a check on solving a supplied belief's problem. It does
not establish that the belief knows the real body. The only equations used
are at the lived place, memory, time and issued act. Their one-step
expectations are under that belief. They need to be available in closed
form or supplied with error bounds. The statements are conditional on a
function class tying the wanted contrasts to those equations. A good fit
on the tape cannot certify that class outside it.

## 1. The missing quantity has a sign

Write x for the full information state including time, or an exact code
of it. The transition includes the write. Let H be an act critic with
best act g, and let H and all features be zero at the end. Use a column
of features φ(x,a). For each of N lived pairs define the linear
functional and observed quantities

    μ_i f = f(x_i,a_i) − E_i f(x',g(x'))
    A_i = (μ_i φ)'             r_i = E_i pay − μ_i H .

E_i is the conditional law at the pair, with the same rule and the same
belief calculation at each use. The letter μ_i denotes a signed measure
on pairs. The terminal term is omitted. For fixed later behaviour take
its act, or its distribution, in place of g.

Suppose the unknown error has the form

    Q* − H = φ'b + e .

Bellman's equation gives exactly

    A b = r + p − μ e,       p_i = E_i[V*(x') − Q*(x',g(x'))] ≥ 0.      (1)

For evaluation with the specified later behaviour in both the equation
and Q, p=0. In particular J_q(σ)−J_q(π) for two fixed complete learners
can be certified by evaluating the two separately at birth. Each
evaluation must use that learner's own internal transitions and future
actions. Include its memory in the state even when the lived first act
was supplied by a different rule. Off-path memories require the same
sharing premise. A state-value version using the other rule's present
act would also require its one-step law at that act.

For a wanted signed contrast ℓ, let d=ℓφ. Any row weights w with
A'w=d give

    ℓ(Q*−H) = w'r + w'p + (ℓ−Σ w_i μ_i)e.                            (2)

For a fixed later rule and e=0 this range condition is necessary and
sufficient from the linear equations alone if b is otherwise free.
An invisible change is a vector in ker A with nonzero inner product
with d. The least Euclidean norm of the representing weights is
√[d'(A'A)†d]. A law that constrains b further can give more.

Only the last signed integral in (2) needs a bound. With |e|≤ε its
absolute value is at most ε times the total mass of the variation of
ℓ−Σ w_i μ_i. For a difference of two acts, 2ε(1+Σ|w_i|) always suffices.
The signed integral can be much smaller when the same states cancel.
The same idea works with a Hilbert norm bound on e and the dual norm
of that signed functional. No number here is a learning rate.

## 2. When later acts can improve

For each successor x' at a lived pair and possible alternative a, take
ℓ to mean a less g at x'. Write G=H(x',g)−H(x',a) and let E_ℓ bound
the absolute value of the last term of (2). Write

    B_ℓ = −G + w'r + E_ℓ,           w⁺_j = max(w_j,0).

At g itself take w=0 and B=0. From (2) the true advantage of a over g
is at most B_ℓ + (w⁺)'p. Thus

    p ≤ c + M p,
    c_i = E_i sup_a B_ℓ,            M_ij = E_i sup_a w⁺_j .            (3)

The suprema may be replaced by any proved upper bounds from the
features and act limits. This is a mathematical certificate for a given
critic and given weights. The separate suprema can be loose. Retaining
the joint expression E_i sup_a [B_ℓ+(w⁺)'p] is sharper.

Three useful cases follow.

* When all positive representing weights refer to later rows, M is
  strictly upper triangular. Then p ≤ (I+M+...+M^(N−1))c. Large norms
  and large row counts do not invalidate this inequality. It is enough
  that each successor difference belongs to the span of the remaining
  rows. In a fully observed tabular finite-horizon example, eliminating
  the time layers from the end gives such weights directly. Global
  least-norm weights need not respect time.
* More generally, if the spectral radius of M is below one, the bound
  is (I−M)⁻¹c. This follows by iterating the inequality and taking a
  limit, assuming finite p.
* A single target needs still less. For its own signed weights w₀
  any λ≥0 with (I−M')λ ≥ w₀ proves w₀'p ≤ λ'c by (3). Unrelated
  self-dependence need not enter. This is a sufficient test of a
  supplied certificate, with no claim of necessity.

The last assertion for a target advantage gives the upper bound
B₀+λ'c. For the opposite bound reverse the contrast. One can also
bound unsupported branches by the full remaining range of pay if that
is known. Missing the range condition is otherwise a real obstruction.

**A sharp failure.** Two turns, a single action at the root, then a
choice between g and a. Both lived rows pay zero. Take H=0 with ties
going to g, φ(root)=1, φ(g)=0 and φ(a)=1. The untried terminal act pays
θ≥0. Then Q*=φθ, A=(1,0)', r=0 and the terminal feature difference
1 is in range. But p₁=θ is wholly undetermined. The inequality reads
p₁≤p₁. This compares candidate problems with identical one-step data
at the two lived pairs. If the pay of a is already known from the
body law, that is extra information. It is absent from these equations.

## 3. What a sampled row changes

Let the rows used in (1) employ an alternative one-step operator
denoted by a hat, possibly even the realized point masses. Use hats on
μ,A,r and on the expectation defining p. Add to the right of (1)

    s_i = (E_i − Ê_i)[pay + V*(x')] .

This follows by adding and subtracting the same one-step value. In (2)
the extra term is w's. A known coordinatewise bound on |s| costs
Σ|w_i| bound_i in E_ℓ. If true and assumed body laws differ, even a
perfectly fitted row can have systematic s. With the true predictive
law and a single random observation, the fluctuation is a martingale
difference under that law. Weights computed from future observations
are generally not predictable. No claim of square-root cancellation
holds for such weights without a further argument.

## 4. What the memory code costs

With a fixed place and time, a decoder of Q* to uniform error ε exists
on a code precisely when, for every act, its values on each fibre of
the code have range ≤2ε. Take the midpoint. For a decoder of contrasts
relative to a fixed act use those contrasts. A closed Bellman operator
on every bounded continuation function requires equal expected pay
and equal laws of next place and next code for each act within a fibre.
Use zero and indicator continuations to see necessity. To implement a
deterministic write from the observed row alone one additionally needs
the same next code when the present code and observed row agree.

When all future rows have known affine Gaussian laws in the same
r-dimensional projection of one Gaussian body, its conditional mean
and covariance close under the update. Include all information-bearing
rows in this assertion. Even a direction with no direct pay can teach
a paying direction. A continuous code answering every act may require
r+r(r+1)/2 numbers on an open set of beliefs. Choose u in the unit ball,
receive and see u'θ, then choose b in [−1,1] and receive b u'θ. For
θ given the tape distributed as N(m,C),

    Q*(u)=u'm+E|u'θ| .

The difference between u and −u gives 2u'm. With this known their sum
strictly increases with u'Cu. Thus the code is injective in m and C,
giving the dimension assertion by invariance of domain. Such beliefs
can arise at the same final place after earlier readings Aθ+η with
θ,η independent standard Gaussian vectors fixed at birth. Varying full
rank A and the readings covers all 0<C<I and all means. At zero mean
and C≤I, any ε-fibre has covariance diameter at most 4ε√(π/2) in
operator norm, by differencing the square roots of directional variances.

Here a query that supplies u needs only u'm and u'Cu. In general, if
the last comparison has fixed affine payoff differences Lθ and a
candidate act produces a jointly Gaussian reading Y, the conditional
means of the differences have current mean Lm and covariance

    L C_θY C_YY† C_Yθ L' .

These quantities suffice for the expected maximum of those differences.
The common baseline and the immediate pay are separate. A long walk
can make the differences nonlinear. Even with a perfect code, a term
in (2) entirely outside the measured rows can have either sign unless
the supplied class controls it.
