# Reading a long contrast from the first and last pays

An act can change the whole remaining walk. If its effect on the next
distribution is a difference of two visits under the continuing rule,
the average effect over any horizon can be read from two pays. Those
visits are signed and need not be probabilities. Their size is a price
of learning the effect. Smoothness of individual paths is neither
required nor sufficient.

## 1. One changed act

Fix the continuing rule, including any writes. On a sufficient state
Z let P be its time-homogeneous transition and r the conditional mean
of one pay R. Start at law μ. Change the first act only, then use this
same rule. A supplied direction gives immediate mean change c=μ r_dot
and signed change d=μ P_dot in the next-state law. Alternatively use
the actual differences c=μ(r_new−r), d=μ(P_new−P) for a finite change.
Derivatives may be weak functionals on the tests below. Require the
indicated interchanges of derivative and expectation.

With n=N−1 and h_n=Σ_{j=0}^{n−1}Pʲr (empty for n=0), the effect on
N turns is

    L_N = c + d h_n.                                                   (1)

Suppose a record of the continuing rule is available from a start law
λ. Ask for a square-integrable g on those starts with

    E_λ g(Z₀)[h(Z₀)−h(Z₁)] = d h.                                     (2)

This is a one-step equation. It only has to hold at h_n for the
particular comparison. For all horizons it suffices and is necessary
that it hold on the span of the functions Pʲr. Since
(I−P)h_n=r−Pⁿr, (1) becomes

    L_N = c + E_λ g(Z₀)[R₀−R_n].                                       (3)

The two actual pays are under the unchanged rule. The sample at the
right end is the last of N pays. It must belong to the same continuing
experiment, including how any resets and learning work. The immediate
change c has its own estimation requirement. When λ differs from μ,
one needs a separate read of c at μ or a justified transfer of that
term. The right side does not
assert one knows the response at an untried act.

With pay in an interval of width Δ, the standard deviation of the
random endpoint term is at most Δ ||g||₂ independently of N. Add
the standard deviation of any unbiased direct read of c. A single
available start does not ordinarily identify g.

**A lasting change.** Suppose the starting law remains fixed at
μ=λ and μP=μ at the original setting. If all decisions change in the
same direction, differentiation of the N-step expectation is the
sum of the N single-decision derivatives using the original visits.
Dividing by N gives exactly

    c + E_μ g(Z₀)[R₀ − (R₀+…+R_{N−1})/N].                              (4)

The bound on one label still holds. This superposition is for a
derivative. A finite change at every step also changes visits in the
inner terms. Formula (3) allows a finite change to the first decision.

If a stationary family of visit laws μ_t is differentiable and
μ_dot h=E_μ[g h], differentiating μ_t P_t=μ_t gives (2).
Conversely (2) by itself does not ensure there is a differentiable
stationary family. A solution need not be unique. Adding any signed
invariant flow that is representable at λ changes neither mean.

## 2. What the one-step law must supply

For any real test space H containing the needed h, the least L²(λ)
norm in (2) is the least G such that

    |d h| ≤ G ||(I−P)h||_{L²(λ)}      for every h in H.                 (5)

Cauchy proves necessity. Conversely (5) defines the bounded linear
functional (I−P)h ↦ d h on its image, even when several h give the
same image. Extend to the closure and use its Riesz representative.
This also handles a derivative that has no density on the entire
state space. If a test is unchanged by P on the available starts
but d h≠0, no score works there.

Here is a sharp stationary criterion. Let μ=λ be invariant, P a
contraction on L²(μ) as follows from Jensen, K its adjoint, and s
an L² density for d relative to μ. Write S_n=Σ_{j=0}^{n−1} Kʲs.
On the full test space the following are equivalent.

- There is g in L² with (I−K)g=s.
- sup_n ||S_n||₂ is finite.
- The future part of the contrast is bounded uniformly over horizons
  and all mean-square pay tests of norm at most one.

Indeed S_n=g−Kⁿg gives the forward bound 2||g||₂. Conversely for
bounded S_n let g_n=(S₁+…+S_n)/n. Then
(I−K)g_n=s−K S_n/n. A weakly convergent subsequence gives a solution.
The last equivalence is the norm of the functional r ↦ ⟨S_n,r⟩.
For just the closed span of the Pʲr, a P-invariant space, use the
orthogonal projection of s and the adjoint of the restricted P.
The partial sums there are the projections of S_n. One may miss a
persistent belief direction that never affects any of these pays.

If K contracts the carried directions by ρ<1, the geometric series
g=Σ_{j≥0} Kʲs has norm at most ||s||₂/(1−ρ). This is sufficient.
It is unnecessary, for example a sign that changes deterministically
to its opposite has eigenvalue −1 and g=s/2 on this direction.
A persistent sign with eigenvalue +1 and s on that direction instead
has S_n=n s. No horizon-free bound on all pay tests then exists.
This allows quadratic growth of a squared error. It does not force
variance when the law or relevant contrast is already known.

## 3. Approximate tests, physical derivatives and the tape

For any fixed v and any estimated ghat, consider the read

    c + d v + E_λ ghat(Z₀)[R₀−R_n + v(Z₁)−v(Z₀)].                    (6)

Subtracting (1) gives exactly

    [ghat λ (I−P) − d] (h_n−v).                                      (7)

If (2) holds on that difference, this equals
E_λ[(ghat−g)(I−P)(h_n−v)]. With v=0 its absolute size is at most
Δ||ghat−g||₂. With v=h_n no g is needed. Errors in c and in d v
have to be added. An estimate chosen from the same test labels need
not be unbiased.

For smooth deterministic landings F and a supplied perturbation
with velocity b, d v can be evaluated as E_μ ∇v(F)ᵀ b on one-step
observations if differentiation under the integral is valid. Include
the part of b in the learner's memory. A discontinuous contact can
give an extra boundary term. For a randomized rule with regular
common support one may instead use the one-action likelihood score
times the next test, if the conditional law of landing and write given
state and act is unchanged. Add the direct derivative of any explicit
change of the write. Formula (2) requires a response of the body or
an action law already generating the requisite variation. Knowing
only baseline landings is insufficient.

For example suppose starts have density p on a smooth domain, the
closed-loop landing is F(x) and b(x)=F_x(x) u(x). Assume smooth
p,u, positive interior density, integrability of the expression and
zero boundary term against the tests in the integration by parts.
Then

    d v = E_p [−div(p u)/p](X) v(F(X)).

Thus a motion along the place directions can give a weak response
even for deterministic physics. A motion transverse to the visited
states need not. The formula needs the source p and the velocity u
or an identified substitute. Smoothness of F alone does not supply
them. In x_next=2x+M a modulo 2π, all M agree on the habit a=0.
With uniform starts, pay cos x and the change a=t sin(2x), the
mean effect on N≥2 turns of one such act is −M/2. The first incoming
density is −M cos x. Its propagation vanishes after one more step.
The exact endpoints use g=−M cos x. A correct prior or other rows
must tell M. Large derivatives along individual paths are compatible
with this small, immediate response.

For tests φ and ghat=φᵀu, (2) has moment form

    Aᵀu=b,  A=E_λ φ(Z₀)[φ(Z₀)−φ(Z₁)]ᵀ,  b=dφ.

The score read in (3) then contributes uᵀ E_λ φ(Z₀)(R₀−R_n).
If the same moments give a consistent solve A v=E_λ φ(Z₀)(R₀−R_n),
this equals bᵀv. This transpose equivalence uses a difference of
endpoint pays as the target. Fitting ordinary one-step pay has a
different right side. A new fit on the same span of tests cannot
certify an untested direction.

A sufficient state can include a clock and an irreversible memory.
The first part of the note still holds on this augmented process if
the reference starts have the needed continuations. A countdown to
an absorbing terminal generally has no nondegenerate stationary law.
A reset of the physical state does not reset the learner. Conditioning
on a single deterministic initial state can turn d into a singular
motion. Use (5) on the actual tests and charge the residual in (7).
It is not legitimate to treat old places with newly attached memories
as fresh starts from their joint law without a transfer premise.

## 4. Overlapping reads can still average at a horizon-free rate

Here is one sufficient condition. On a stationary row process let ρ(j)
be the maximal correlation between functions of the entire past and
the future separated by j≥1 turns. Let S=Σ_{j≥1}ρ(j)<∞. This condition
can fail even for stationary deterministic dynamics. Use it only on
the process for which the labels are actually observed.

For Y_i=A_i+B_i C_{i+n}, with A,B,C fixed functions of a single row,
n≥1, and L=||A||₂+||B||₂||C||_∞, one has for m consecutive starts

    Var((Σ_i Y_i)/m) ≤ (3+12 S) L²/m.                                 (8)

For the endpoint read use A=direct pay slope+g times pay, B=−g
and C=pay on the unchanged tape, when the direct term is available
on this same row law. A common pay offset can be removed. The
formula for a lasting change is the average over n of these reads,
so the same uniform variance bound holds for a common set of starts,
using the triangle inequality in L² and the ordinary one-row bound
at n=0.

For j>n, |Cov(Y₀,Y_j)|≤ρ(j−n)L². At j=n use L². For 0<j<n expand
Y₀Y_j. Replace each product by the product of its single-time means
from left to right at the occupied times among 0,j,n,n+j. At each
split maximal correlation costs the coefficient of the gap times
the product of the displayed norms. This works for A and B in L²
because the first two times carry the potentially unbounded terms.
The last two have bounded C. Skipped times can only enlarge a gap.
For the product of the two means use the same replacements in each
mean, costing at most 2ρ(n)L². Summing gives

    |Cov(Y₀,Y_j)| ≤ L² [2ρ(j)+ρ(n−j)+2ρ(n)].

The sum of these bounds for j<n is at most 5SL², since ρ is
nonincreasing. Sum all lags including zero to obtain (8).
Use a fixed block of starts, selected independently of the labels.
Only starts with n more observed turns are available. A fixed
record of length T supplies at most T−n such pairs. Errors in fitting
the terms are not included in (8).

If the row process is stationary and mixing only conditional on one
fixed body θ, apply (8) there. For the unconditional variance the
result is

    E[(3+12 S_θ)L_θ²]/m + Var(E[Y₀ | θ]).

Even independent resets given a shared body can retain this last
term forever. A single body can teach its own conditional effect
without teaching the population average over other bodies.
