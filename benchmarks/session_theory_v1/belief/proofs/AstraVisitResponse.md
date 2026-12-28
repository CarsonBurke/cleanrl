# Reading the effect of a lasting change from one-step rows

By Astra. Refereed up to section 5; the last paragraph of section 3 is the
referee's. The second read in section 4 and section 6 came later and are not refereed.

A change of a whole rule can have a well-defined average effect even
when multiplying the derivatives of one path is unusable. The question
is whether the derivative of visits can be represented on the same
states, for the functions that matter to pay. This is a consequence of
the lifetime objective for a supplied change. It does not select a
change or supply a law of the body.

## 1. The signed identity

Use a fixed finite lifetime N with state including everything needed
for the continuing rule and its writes. Keep time as an index. A scalar
parameter t describes a supplied change to the rule, including any
change to its update. At t=0 write μ_i for the distribution of state,
P_i for the full one-step expectation, r_i for conditional mean pay and
dots for derivatives in t. The initial law is allowed to move. Assume
the indicated derivatives, weak product rules and integrability hold.

For any fixed test h with h_N=0 write

    (Th)_i = h_i−P_i h_next,
    Λ(h)   = μ_dot,0 h₀ + Σ μ_i P_dot,i h_next,
    δ_i(h) = r_i−(Th)_i.

In pairing notation μ h denotes integration, and all sums here are
over actual time. The forward equation gives

    μ_dot,next=μ_dot,i P_i + μ_i P_dot,i,
    Σ μ_dot,i (Th)_i = Λ(h).                                           (1)

Substitute and telescope. With ℓ the derivative of expected lifetime
pay, this proves for every h

    ℓ = Σ μ_i r_dot,i + Λ(h) + Σ μ_dot,i δ_i(h).                       (2)

In particular h may be a learned function frozen when taking the
derivative. No differentiation of the fitting procedure is needed
unless the fitting procedure changes how the learner itself acts
or writes. Those changes must already enter r_dot, P_dot or μ_dot,0.
Taking h to be the true continuation value makes δ=0.

Suppose μ_dot,i has density s_i relative to μ_i or the same linear
functional on the required residuals. For any proposed shat and h put

    L(h,shat) = Σ μ_i r_dot,i + Λ(h) + Σ μ_i shat_i δ_i(h).
    L(h,shat) − ℓ = Σ μ_i (shat_i−s_i) δ_i(h).                        (3)

Thus either correct visits or a correct value suffices, with the true
one-step derivatives. The population error is at most the product of
their two errors in the summed L² norms. If V is the true value, the
exact error, without needing a density, is

    [Σ μ_i shat_i T − Λ](V−h).                                        (4)

Indeed TV=r. A one-step body derivative error in the first terms of
(3) is separate. Neither identity certifies the law itself. The
slope is that of the stated continuing learner. A comparison with
optimal later behaviour still needs the appropriate gap bound.

For on-rule observations a term of (3) can use

    r_dot + derivative of h_next through one transition
          + shat_i [pay + h_next − h_i].

Here the derivative has to estimate the derivative of the conditional
expectation at the current state. A contact or change in what can be
learnt may preclude ordinary pathwise differentiation. With h,shat
fixed first, the mean agrees with the population expression, including
the starting term when applicable. Estimation on the same record does
not imply unbiasedness. Sampling fluctuations also include the actual
dependence between the terms.

## 2. What the visited states must identify

Consider the test space needed in (4). The least L² norm of a scalar
visit score representing (1) on this space is the least G such that

    |Λ(h)| ≤ G ‖Th‖,             ‖u‖²=Σ μ_i u_i².                       (5)

Necessity is Cauchy. For sufficiency (5) defines a bounded functional
on the residuals Th. Represent it by its unique vector in their
closed span. No extension outside that span is needed. A score for
the full marginal law can fail to exist while the tested equations
still admit one. A score valid on the tests alone only certifies
their contribution. In particular applying (3) to a residual outside
the tested span would require more.

For h_i=φ_iᵀv define

    b=μ_dot,0 φ₀ + Σ μ_i P_dot,i φ_next,
    D=Σ μ_i (Tφ)_i (Tφ)_iᵀ.

The condition is b in the range of D. Then G²=bᵀ D† b. This expression
uses squares of conditional means. Squaring a single sampled difference
in their place generally adds transition variance. Lived rows do
give directly the following moment equation using φ itself as a test
for the score,

    A=E Σ φ_i(φ_i−φ_next)ᵀ,        C=E Σ φ_i φ_iᵀ,
    Aᵀu=b,                        shat_i=φ_iᵀ u.                       (6)

Terminal features are zero. The needed b involves only one-step
derivatives on the states of this rule. The least squared score norm
within the indicated span is bᵀ(Aᵀ C† A)† b when consistent. This
is an upper bound on the least norm in (5).

For a complete on-rule tape the symmetric part of A has a useful
identity. With y_i=φ_iᵀv,

    2 vᵀ A v = E[y₀²+Σ (y_i−y_next)²].                                (7)

It holds even for a single full record before expectations. The
right side bounds 2[1−cos(π/(N+1))] vᵀ C v from below. To see this,
the quadratic form in y₀,…,y_{N−1} has diagonal 2 and off-diagonal
−1, with sine eigenvectors and virtual zero endpoints. Thus A is
invertible on the feature span visited. A zero feature direction
there can still have b nonzero. Then (6) is inconsistent. A row that
moves to x'=a=0 and a next test equal to x' show exactly this
failure when a changes at unit speed. A perfectly conditioned solve
on the remaining columns says nothing about that omitted derivative.
A long nearly constant mode can also be poorly conditioned. Do not
substitute a reset for the terminal boundary of the lifetime.

In fact ker D=ker C. If Th vanishes on the visited states, backward
conditioning from the zero terminal boundary gives h=0 there. The
converse is immediate. By (7) these are also the kernels of A and
its transpose. Thus representability on these tests already implies
consistency of (6). Write α=1−cos(π/(N+1)). Then

    (α/2)D ≤ Aᵀ C† A ≤ D

in positive semidefinite order. The right side projects the conditional
residuals onto the feature span. For the left, Jensen and (7) give
vᵀ D v≤2vᵀ A v. Cauchy gives vᵀ Aᵀ C† A v≥(vᵀ A v)²/(vᵀ C v)
on that span. Apply (7). Thus the restricted score norm can exceed the
least norm by at most 1/sin(π/[2(N+1)]). This can be a large factor.

**What a second fit can and cannot change.** Let H=E Σ φ_i pay_i.
For any h=φᵀv and score solving (6),

    Λ(h)+Σ μ_i shat_i δ_i(h) = bᵀv+uᵀ(H−Av)=uᵀH.

If Av*=H it also equals bᵀv*. On the same empirical moments and same
span the two solves are transposes of each other. They give the same
answer. The correction vanishes on that very fit. A separate check
requires new information, such as held-out rows or additional test
directions. Higher accuracy is possible when the value is only partly
solved, the fitted spaces differ, or one side is independently known.
An exact head solve already tried on those same moments cannot be
repaired by simply renaming the transpose.

## 3. Singular memories and forgetting

For a smooth common-noise representation with velocity of the state
given by u_i(z)=E[total z_dot,i | z_i=z], one can have instead

    μ_dot,i h_i=μ_i (u_i·∇h_i),
    u_next(z')=E[F_z u_i(z_i)+F_dot | z_next=z'].                      (8)

The second identity uses fresh transition randomness conditionally
independent of the past given the sufficient state. The velocity in
the new state is obtained by conditioning the differentiated forward
recursion. Conditional averaging can make this operator much smaller
than the pathwise Jacobian product. A state that encodes the complete
past can leave no such gain.

More generally represent μ_dot,i h=μ_i(s_i h+u_i·∇h). The correction
in (3) becomes shat_i δ_i+uhat_i·∇δ_i with exact error the same sum
using shat−s and uhat−u in place of shat and uhat. This form makes
the cost of a transverse motion explicit. Sufficient differentiability
of the residuals is needed. A deterministic memory moving outside
its visited range cannot generally be charged as a scalar density.

If the one-turn injection μ_i P_dot,i has a score k_i at μ_next,
the pure score recursion reads

    s_next(z') = E[s_i(z_i) | z_next=z'] + k_i(z').

A bound ρ<1 on this conditional expectation operator on the carried
centred directions and a bound b on the injection norms imply
‖s_i‖₂≤ρ^i ‖s₀‖₂ + b(1−ρ^i)/(1−ρ). One-step contraction on every
function is unnecessary. The same reasoning applies over blocks
using the corresponding propagated injection. The condition can
fail for a persistent latent state or for a moving point mass.

With the learner's memory in the state a missing score is the usual
case, not an exception. Let θ be N(0,1), y_i=θ+s e_i, x_n=a+y_n with a
known, and m_n the posterior mean. A common shift of the acts moves x_n
at fixed m_n, and Var(x_n|m_n)=s²(1−1/n). The score has squared norm
n/[s²(n−1)]: none after one row, and none ever when rows are exact. A
posterior variance that is a fixed number at each time moves as a point
mass and never has a score. The part of a change that works through what
is learnt therefore needs the velocity term.

## 4. Exponentially growing path derivatives and a small pooled read

Let x₀ be uniform on a circle, x_next=2x+a modulo 2π, pay cos x,
and the given rule family a=t sin(2x). At t=0 all places are uniform.
The path derivative in x grows by two each turn. However

    μ_i P_dot,i h = E[sin(x_next) h'(x_next)] = −E[cos(x_next)h(x_next)].

The two preimages under doubling have opposite cosines. Thus s₀=0
and s_i(x)=−cos x for i≥1 by (1). The lifetime slope is −(N−1)/2.
With h=0 in (3) the lived read is −Σ_{i=1}^{N−1} cos² x_i. Its variance
is (N−1)/8 since the nonconstant Fourier frequencies are distinct.
There is no claim of independence. The same score lies in a single
place direction on the later turns, even though the true finite-life
place value contains an increasing number of frequencies.

This is a comparison of two ways to read a specified slope. It does
not show that a walking agent has the needed score, that a change of
any specified size will help, or that small errors in a learned body
give small errors in the weak derivative.

There is even an exact read on a single path in this example. In (8)
u₀=0 and u_i(x)=sin x for i≥1, since the two preimages have opposite
sines as well. Both the score and the velocity therefore represent
the same derivative. Half of each applied to cos x gives
−(cos² x+sin² x)/2=−1/2 at every later place. The halves here are
chosen by the trigonometric identity. There is no general rule to
weight two estimates equally. Replacing the dynamics by 2x+M a
keeps every observation at t=0 identical and multiplies the answer
by M. The response of the one-step law has to come from somewhere.

## 5. What changes on the places of older rules?

Fix the target rule and its change. Suppose ν_i is the distribution
of places and memories available for grading at time i. Assume the
needed target one-step expectations can be evaluated there. Let w_i
represent μ_i relative to ν_i and t_i represent μ_dot,i relative to
ν_i. These are distinct. Where the distributions have densities,
t_i=w_i s_i. For any fixed functions h,k with zero terminal value put

    e_i = r_i + P_i h_next − h_i,
    d_i = r_dot,i + P_dot,i h_next + P_i k_next − k_i.

Then exactly

    ℓ = μ_dot,0 h₀ + μ₀ k₀ + Σ ν_i [w_i d_i + t_i e_i].               (9)

This follows from (2) by telescoping k under μ. The exact errors of
using estimates of w and t are paired with d and e respectively.
For h the true value and k its true derivative both residuals vanish.
Without k, an error in transporting old visits multiplies the full
one-step derivative. A good h alone does not make that error small.

For example on data from the target rule use the actual pay and
successor in the e correction. If only the first derivative model
is wrong, the additional bias there is exactly

    Σ μ_i [(rhat_dot,i−r_dot,i) + (Phat_dot,i−P_dot,i) h_next].

A small level error need not bound this derivative. When the issuing
act also differs, a recorded row is not a target conditional draw.
One needs overlap on state and command, or a premise supplying the
difference between the acts there. A deterministic actor and a
different deterministic actor may have disjoint command graphs.

More generally the unrepresented signed measures μ_i−what_i ν_i
and μ_dot,i−that_i ν_i act on d_i and e_i. Only their pairings with
these residuals need be small. Measuring their action on a fitted
finite span certifies nothing on an unrestricted extension. The
two-sided error statement concerns fixed functions and population
averages. A target selected on the same record can introduce selection
bias in sample versions. No horizon, replay schedule, or compensation
for missing support follows from (9).

## 6. What a single life supplies when the state contains the weights

Let z_i consist of the physical place and the carried state of the
learner, up to sufficient statistics. Include the information needed
to judge the unknown body. If that is missing from the code, append
the raw history to the carried state. At a fixed z_i change the rule and
differentiate the transition once, including the change of the row
and the write it induces. A change only to the initial weights instead
enters μ_dot,0. In both cases later writes belong to the transitions.
The same earlier change must not also be differentiated through the
current weights in P_dot,i. Holding both pieces fixed may require a
transition defined off the graph of visited pairs. Replacing weights
by raw history instead changes the differentiation, as in (10).

Three distinct requirements matter for using the formulas on data.

1. **One-step response.** The scalar direction in the rule and its
   write are given. The agent needs the derivative of conditional
   mean pay and of the conditional expectation of each next test.
   Knowledge of the write gives its derivative at a supplied row. It
   cannot identify how a different act changes that row. Smooth
   pathwise differentiation needs a valid exchange with expectation.
   A contact with a jump can leave a boundary contribution. Even a
   correct derivative almost everywhere can then miss the response.
2. **Representability.** The observations must support the response
   on the functions used. For example, if s exists and δ_i(h) is a
   function of a smaller code c_i, the exact score it needs is just
   E[s_i | c_i]. If only a projection of δ is a function of the
   code, the dropped term is the pairing of s_i−E[s_i | c_i] with
   the unrepresented residual. Formula (4) still applies when there
   is no density. A moving deterministic memory can be singular even
   for perfectly smooth physical visit densities. Then a transverse
   derivative or another representation of its effect is needed.
3. **Sampling.** Equation (6) uses moments of actual visits at the
   relevant times. Sharing across times, starts or places must give
   those moments, or (9) must account for the mismatch. A restart of
   the body need not restart the memory. Full rank of one empirical
   system gives a fit on that record. It does not bound its sampling
   error, or its answer in a direction the tests omit.

There is another exact representation in the special case of a
smooth randomized policy with common support. Take the raw history
H_i of issued acts and received rows. At this *fixed history* compute
the derivative of the log density of the actual act,

    b_i = d/dt log π_t(a_i | H_i) at t=0.

This time the derivative includes the dependence of the current
memory on the parameter through earlier writes at fixed rows. It is
the derivative of a different conditional law from P_dot,i above.
Assume the body given that history and act is parameter independent,
including the pay, the initial raw state law is fixed, and density
derivatives can pass through both the conditional normalizations
and the pay integral. Then

    ℓ = E Σ_i b_i [Σ_{j≥i} pay_j − h_i(H_i)].                         (10)

Indeed differentiate the product of conditional densities and use
E[b_i | H_i]=0 for past pay and any predictable h_i. Use the actual
conditional act density, including how earlier rows reweight any
unrecorded writer randomness. Alternatively include independent
writer coins with fixed law in H_i if the act density stays regular.
Exposed parameter-dependent draws need their own scores. Do not
condition the act density on the draw that fixes the act.
Thus even a singular distribution over internal weights may allow a
read on raw histories. Its variance can be large. Deterministic
commands on moving graphs do not meet this hypothesis. Formula (10)
assumes the randomness already present in the acting law.

For a precise sampling statement freeze the tests first. Let Y_i be
the local reading in (3), including the starting term in the first
reading if random. Write F_i for history before row i and
W_i=E[Σ_{j≥i}Y_j | F_i], with W_N=0. Assume Y_i is known at F_next
and all terms are square integrable. The differences
Y_i+W_next−W_i have zero conditional mean. Orthogonality gives

    Var(Σ_i Y_i) = Var(W₀) + Σ_i E Var(Y_i+W_next | F_i).             (11)

This includes the correlations between visits. One cannot in
general divide a one-row variance by the number of rows. Let the
first fair sign X stay in memory, with pay t X on every turn. At
t=0 the direct read of the slope is NX and its variance is N²,
although the mean slope is zero. The doubling circle gives linear
variance or even zero with other representations. The number of
rows alone does not distinguish these situations.

To use (11) for (10), first regroup its sum into adapted terms
Y_i=(Σ_{j≤i} b_j) pay_i−b_i h_i(H_i). The conditional variances
in (11) are population quantities. A single observed sum need not
identify them.
