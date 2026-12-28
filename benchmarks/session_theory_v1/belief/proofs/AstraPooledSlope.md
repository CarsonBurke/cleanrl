# Which errors add up when one change of weights moves many acts?

A common change is judged by a sum of signed slopes. The price of
being unable to serve two different places with that same change is
a sum of squared action errors. Noise in estimates and actual errors
of the acts enter differently. All comparisons use expected pay over
the remaining life. No step size or exploration rule is assumed.

## 1. The size of the observation depends on what is already known

The reliability of a particular paired difference does not upper bound
the information in the observed rows. A fair signal ±d plus independent
noise ±s, 0<d<s, reveals the signal exactly in one pay. Its squared
size over noise variance tends to zero. A large Gaussian disturbance
to pay can also cancel if another part of the record discloses it.
Conversely a deterministic unknown payoff function at a new continuous
landing can have zero conditional noise while a finite table cannot
determine its integral.

For a genuine fresh channel y=g(θ,past)+independent N(0,s²), conditional
information about the body is at most

    ½ log(1+Var(g | past)/s²).

Subtract the noise entropy from the Gaussian upper bound on output
entropy. Equality holds when g is conditionally Gaussian. Chain over
the fresh observations only. Each conditioning includes the act.
This does not make overlapping returns fresh channels. For a square
integrable unknown target L, the drop in posterior mean-square risk
in expectation at this row is exactly Var(E[L | past,y] | past) by
total covariance. In a joint Gaussian experiment this is the usual
covariance sandwich. A Bayesian reader given the whole law can have
a computational problem without a statistical estimation problem.

**A sharp statistical experiment.** Suppose a landing z has known
law. A later pay G has unrestricted conditional law given z. The
target is E[l(z)G] with l known. For n independent visits with the
same law, any estimator unbiased for every such conditional law and
regular under bounded local perturbations has covariance at least

    E[l lᵀ Var(G | z)]/n.                                              (1)

To see this in a direction v, change the conditional density relative
to itself by 1+t s with s bounded and E[s|z]=0. The derivative of
the target is E[vᵀl(G−h)s] where h=E[G|z]. Differentiating unbiasedness
gives the covariance with the sum of n scores. Its variance is n E s².
Apply Cauchy and approximate vᵀl(G−h) by centred bounded truncations.
Assume all products in the bound square integrable.

For any independent fit hhat that allows integration against the given
z law, E_z[l hhat] plus the sample average of l(G−hhat) has conditional
covariance (1) plus Var_z(l(h−hhat))/n. This identifies the part payable
for a poor fit. The lower bound is local to this unrestricted experiment.
Further restrictions on the law can reduce it. A biased estimator is
not subject to this unbiasedness bound.

With standard Gaussian z of dimension r, use its coordinates and the
coordinates of (zzᵀ−I)/√2 in a Frobenius-orthonormal symmetric basis.
They are orthonormal. For constant residual variance s² the trace of
(1) is [r+r(r+1)/2]s²/n. For a unit projection it is s²/n. At r=18
these are in ratio 189. This count does not estimate how many episodes
a given agent requires.

**An entire adaptive record.** For a fixed observed statistic Y whose
expectation is wanted, let d_i be its conditional expectation just after
a row less that just before, with issued act given. Assume known policy
and fixed conditional mechanisms other than the indicated unknown rows.
Those mechanisms include any update as a fixed function of observations.
Unknown conditional laws may first vary separately at each history.
The sharp projection bound on the variance of a uniformly unbiased
estimator from one life is

    E Σ_unknown d_i².                                                  (2)

Indeed conditional scores form orthogonal martingale increments.
The derivative argument of (1) forces the same covariance as Y
against each such increment. Their orthogonal projection of Y−E Y
is exactly the sum of the indicated d_i. This proves (2) as a lower
bound without an assertion of global attainability by a computable
estimator. Include the start as a row if its law is unknown.

If the unknown rows use the same unrestricted Markov kernel given
(x,a), every admissible perturbation uses one score s(x,a,y) with
conditional mean zero. For a fixed number of uses, take I uniform on
the uses independently of the tape. Set

    dbar(x,a,y)=E[d_I | x_I=x, a_I=a, y_I=y].

It is centred under the kernel. The projection is now Σ_i dbar at the
uses. Indeed the inner product of Y with any sum of allowed scores is
E Σ_i d_i s_i=E Σ_i dbar_i s_i, and distinct increments are orthogonal.
Use its expected squared norm instead of (2). For random counts the
measure is expected occupation over uses, normalised by expected count.
This pooling is justified by the shared law. A lower-dimensional
parametric family restricts the score space further. If the target
statistic itself changes with the unknown law, include its own derivative.
If an unknown θ is fixed at birth, observations need not be independent
Markov readings on physical place alone. The actual score space matters.

## 2. The projection that the objective pays for

Use the full sufficient state z, including belief and time. Evaluate
expectations under the rule π actually followed. In this section Q*
is the optimal action value, b_i its interior maximiser, a_i the issued
act. Assume a strictly concave quadratic in the act at each lived state,
with negative Hessian K_i. Let J_i v describe act changes at a fixed
state from one persistent parameter variation v. The state z must contain everything the rule uses, the actor's own weights
included if they are rewritten. J is then the direct effect of v at fixed z
only. What v does through later writes is carried by the state, so it belongs
to T and to the change of visits, not to J.

    d_i=b_i−a_i,       y_i=K_i^{1/2}d_i=K_i^{-1/2} Q*_{a,i},
    G=E Σ J_iᵀK_iJ_i,                   l*=E Σ J_iᵀ Q*_{a,i}.

Use the Hilbert norm ‖y‖²=E Σ |y_i|² and project onto fields
(K_i^{1/2}J_i v)_i with one common v. Denote this projection by Π.
The own-path performance difference and orthogonal projection give

    2 loss = ‖y‖² = |l*|²_{G†} + r²,
    r² = min_v E Σ |d_i−J_i v|²_{K_i}.                                 (3)

Use |u|²_M=uᵀMu. The normal equations Gv=l* are consistent even
for singular G since any null vector produces zero act change almost
surely. Equation (3) concerns the gaps at these states. It does not
claim that executing a large v realises this gain.

Two equally frequent places wanting acts +1 and −1 with half squared
error and one constant actor at zero give l*=0, loss ½ per turn.
Every coherent direction is stationary. With N turns, a shared
representation of the best acts up to RMS action error e gives
r²≤N Kmax e² for K_i≤Kmax I. A bounded incoherent price follows
from a bounded sum of squared errors in this metric. For an exact
upper supporting parabola without quadratic equality use y_i defined
from the slope, r=‖(I−Π)y‖ and an upper bound in (3). The interpretation
of r as action error then needs further assumptions. Any violation of
the parabola contributes its positive excess to the loss. For stable
box faces restrict to free directions if both acts are on the same
face, otherwise retain the normal loss too.

**Only the projected transport is needed.** In feedback coordinates
let f be the full slope at the issued act when the actual rule continues.
Let l=E Σ J_iᵀ f_i and c=|l|_{G†}. For a differentiable rule family
with correct J, l is the derivative of its lifetime pay. In the notation
of AstraOneCritic, Q*_a=f+TH with T computed through the closed loop.
Suppose

    |l*−l|_{G†} = ‖Π K^{-1/2} TH‖ ≤ α ‖y‖,           0≤α<1.

Then exactly the same action representation as (3) gives

    √(2 loss) ≤ [α c + √(c²+(1−α²) r²)]/(1−α²).                       (4)

Indeed ‖Πy‖≤c+α‖y‖. Solve the quadratic in ‖y‖. α may be replaced by
the one-sided α₊ defined by ⟨l*−l, l*⟩ ≤ α₊|l*|‖y‖ in G†. The bound is
useful only if this number stays away from 1 as the life grows. It does so
for a walk that forgets nudges and small errors in the setting. It need not
when the setting acts through what is learnt. If acting in a
restricted comparison class add the outside cost once in loss units.
A bias in f enters c by the norm of EΣ Jᵀ(fhat−f) in G†. A noisy
estimate of l instead has expected squared norm equal to that of its
mean plus tr(G† Cov(lhat)) for a fixed metric. The covariance includes
all cross-times. Fitting or selecting the projection on the same
noise needs its own argument. A large variance in individual estimates
is compatible with a small projected error. Conversely correlated
errors can survive every visit.

There is an equivalent exact expression. Let μ_i^ψ be the marginal
law of the state under a smoothly parameterised rule. Assume the
environment on that state is fixed, J_i=∂_ψ π at fixed state and
Δ_i(z)=V*(z)−Q*(z,π(z)). Differentiate the loss itself,

    l*−l = Σ_i (∂_ψ μ_i^ψ) Δ_i.                                        (5)

Here only the measure is varied on the right. The entire transport
term is a change in visits priced by the previous nonnegative mistakes.
If the marginal laws admit square-integrable scores s_i at the rule,

    |l*−l|_{G†}² ≤ loss · λmax[G^{†/2} (E Σ Δ_i s_i s_iᵀ) G^{†/2}].

This follows from Cauchy in each unit direction with weight Δ_i.
If |s_i|_{G†}≤b on the mistakes the simpler estimate is b times loss
for the unsquared norm. A moving point mass does not have this score.
Equation (5) still applies to differentiable pairings if justified.
Any direct change to a transition or memory update outside π must
itself enter the command or be differentiated separately.

## 3. How much of one piece of news a shared write can use

This is a local price of information, conditional on a given observation
experiment. There is no instruction to add a measurement or to vary
an act randomly. Let the current law be N(m,C) for a fixed body θ.
Consider a weak refinement with standard normal answer z, such that

    m_new=m+ε C U z,           C_new=C−ε² C U Uᵀ C.

The matrix U is given. Require a valid joint Gaussian experiment, so
ε² Uᵀ C U≤I. The refinement supplies information, without a physical
change of place. Condition first on any physical landing already seen.
Assume the ordinary subsequent rows condition this Gaussian law by
affine Gaussian observations at each fixed raw history. Commands may
steer later observations and places. For each history include past
issued acts as interventions. The ordinary posterior N(m_i,C_i) is
computed on that same history.

At the fixed ordinary history, the conditional distribution of z has
mean ε Uᵀ(m_i−m), covariance H_i=I−ε²Uᵀ(C−C_i)U, and cross covariance
with θ equal to ε C_i U. Indeed z given θ is εUᵀ(θ−m) plus independent
noise with covariance I−ε²Uᵀ C U. Thus the refined mean at that
history is

    m_i+ε C_i U H_i⁻¹ [z−ε Uᵀ(m_i−m)],

and its covariance change is −ε² C_i U H_i⁻¹ Uᵀ C_i. These formulas
hold on the original support for sufficiently small ε. They compare
observations under fixed acts. Conditioning on a policy's choice as if
it revealed extra evidence about θ would give a different experiment.

Suppose the reference program at ε=0 implements the optimal response
as a map on nearby histories, with regular interior optima and positive
negative Hessians K_i. Let Z_i=Q_am,i C_i U at the unperturbed belief.
A write ε L z to the actor's memory changes its later acts to first
order by ε J_i L z at a fixed history, including survival through later
updates. There is no other input of z into those acts. Assume the
stated first-order expansions hold in quadratic mean along the changed
histories, the Taylor remainders are integrable o(ε²) in total, and
the quadratic terms converge in expectation to their baseline limits.
Uniform differentiability with appropriate domination is sufficient.

At each later history the optimal response to the refinement has
first derivative R_i*=K_i⁻¹ Z_i in the mean directions. The difference
of the two acts there is ε(J_i L−R_i*)z to first order. The same
ordinary-history action cancels, including changes induced in physical
place, earlier acts and the earlier conditioning. Telescope the
optimal performance gaps on the changed life and expand at the best
act. At ε=0 the ordinary history is independent of z. This proves

    loss relative to full use of the reading
       = ε²/2 E₀ Σ_i |J_i L−R_i*|²_{K_i,F} + o(ε²),                   (6)

where |D|²_{K,F}=tr(Dᵀ K D). The expectation is over ordinary future
uses, conditional on the history before the reading. The coefficient
for ignoring the reading is E₀ Σ tr(Z_iᵀ K_i⁻¹ Z_i), also equal to
tr W in the smooth recursion of AstraProjectedCritic. The equality
requires the interchanges there. This derivation does not cover ties
with moving switching boundaries.

For a given transmission J let

    G=E₀ Σ J_iᵀ K_i J_i,       S=E₀ Σ J_iᵀ Z_i.

Completing the square in (6) gives L=G† S, up to the null space.
It captures ε² tr(Sᵀ G† S)/2 to leading order over ignoring the
reading. With at most r real channels through a smooth encoder and
decoder of the small displacement, the linear map has rank at most r.
When every such linear map is feasible, write B=G^{†/2} S. The best
rank-r map is G^{†/2} B_r, where B_r retains the largest r singular
values. This follows by projecting G^{1/2}L onto B in Frobenius norm.
The captured leading coefficient is the sum of those squared singular
values. No rank lower bound is asserted for an arbitrary nonsmooth
code or if some past observation reaches the actor through another
route. For example an externally retained tape can itself be memory.

**Non-Gaussian form.** Only the first-order change of the law at a
fixed history is needed in this argument. If the given weak signal has
density relative to its uninformative version with first derivative
zᵀl(θ), conditioning on any later ordinary history replaces l by
l−E_i l. Under the same differentiation assumptions replace Z_i by
the act derivative of the conditional covariance of l with remaining
pay under the optimal history map selected at that act. This follows
by the envelope at fixed act, then differentiating the resulting
covariance as a function of the act. It does not follow from the
derivative of a single observed return. In the Gaussian case it is
exactly Q_am,i C_i U.

**Several weak readings.** Suppose null signals z_j are conditionally
standardised and independent of the ordinary baseline tape, each
entering only through its vanishing information and the corresponding
vanishing write. A first-order posterior tilt is the sum of the
individual tilts because the conditional likelihoods multiply.
Assume free centred future signals have zero first-order effect on
the optimal act at fixed current belief. This follows for a smooth
stable optimum and standard envelope interchanges when the ordinary
rule can ignore all later null signals. For several readings the
quadratic term in (6) before averaging is

    ε²/2 Σ_i |Σ_{j≤i} D_ij z_j|²_{K_i},
    D_ij=J_ij L_j−K_i⁻¹ Q_am,i C_i U_j.

It splits by reading if conditional on the whole ordinary baseline
tape, K_i is fixed, E[z_j|earlier signals]=0, E[z_j z_jᵀ|earlier
signals]=I, and D_ij is measurable given that tape and signals
strictly before j. Condition on the later index of each cross term.
Then apply the Gram calculation conditionally at each write. For a
single shared L sum the Grams and cross terms before the projection.

Predictable reading directions alone do not suffice. With independent
scalar null signals z₁,z₂ a final quadratic choice can have optimal
first-order response z₁+z₂. Transmit the first write z₁ with multiplier
1+z₂, and use second write (1+z₁)z₂. The two errors z₁z₂ coincide.
Their combined mean square is four, versus two if added separately.
Signals that also move the physical place can likewise affect later
Jacobians even at zero information.

Pointwise differentiability is also insufficient. With X uniform
on (0,1), payoff −a²/2 and a=ψ²/(X²+ψ²), the reference ψ=0 is
optimal everywhere and the pointwise derivative vanishes. A change
εz for standard normal z still costs order ε in expectation, by
integrating over X of order ε|z|. This is why (6) has an integrability
premise. All these results concern exact local prices or estimates
under their explicit premises. They do not make G,S or their unvisited
uses identifiable on one tape.
