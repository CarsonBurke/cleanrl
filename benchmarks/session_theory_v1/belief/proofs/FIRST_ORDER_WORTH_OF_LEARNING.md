# What the Bayes agent gains from later learning

Fix a finite remaining life. Write the single unknown body as
θ=m+εξ, with Eξ=0, Cov ξ=P and t=ε². Include in ξ any fixed
unknown error of a prediction. The same ξ is met on every row.

For regular noiseless observations the leading gain from acting on
later evidence is

    t/2 E₀ Σ_i γⁱ (P−Pᵢ⁰) : Bᵢ(Xᵢ⁰).                                (1)

Pᵢ⁰ is the covariance in ξ units left by the nominal reading
directions. Bᵢ measures how much the best command at one place
depends on the body. The comparator plugs m into the told optimum
at every actual place forever. It can respond to changes of place.

The gain is first order in the size of the covariance. It is
generally nonlinear in its shape. If *every*
informative channel, pay included, carries fresh noise of fixed
positive size, the coefficient in (1) is zero.
At a change of observation rank, even (1) can fail in its leading
coefficient. Section 4 gives the joint variational statement there.
Section 6 gives the one-step equation that prices the uses of a
reading at later places. No extra reward is involved.

## 1. Setup and regularity

Use indices i=0,…,N−1 with terminal value zero. A known final pay
can be included in the last transition. Take γ=1 for the life
objective, or 0<γ≤1 throughout. For a told body let Uᵢ(x,θ) and
Qᵢ(x,a,θ) be its optimal remaining value and its value after fixing
only the present act. Both include future *optimal* feedback. Let

    ℓᵢ(x,a,θ) = Uᵢ(x,θ) − Qᵢ(x,a,θ) ≥ 0,
    αᵢ(x) = argmax_a Qᵢ(x,a,m).

Here x is a sufficient observable state given θ, including any clock
or known task state. Hᵢ is the full record available before choosing
aᵢ, with any independent policy randomness included. Use

    μᵢ=E[ξ | Hᵢ],       Pᵢ=Cov(ξ | Hᵢ).

At (x,αᵢ(x),m), with x and a held fixed in the partial derivatives,
put

    Kᵢ=−Qᵢ,aa,     Lᵢ=Qᵢ,aθ,     Rᵢ=Kᵢ⁻¹Lᵢ,    Bᵢ=Lᵢ'Kᵢ⁻¹Lᵢ.          (2)

Colon denotes the Frobenius pairing. The derivative of the optimal
act in a told body is Rᵢ, from differentiating Qᵢ,a=0. This is a
derivative of an optimizer of a total value. It need not be the
response of a fitted actor to one more gradient update.

Here are sufficient assumptions for the error orders below.

* The horizon is fixed. Use Gaussian ξ for (8), the explicit
  projection results and the Gaussian examples. The joint
  argument in (4)–(6) only needs finite fourth moment and the
  actual conditional moments of ξ. The state,
  action and observation spaces admit conditional laws and
  measurable policies. The expectations, conditioning and
  telescoping below are integrable. We use suprema if necessary.
* The nominal maxima are unique, uniformly interior and smooth,
  Kᵢ≥kI for k>0. Kᵢ,Lᵢ are bounded and Lipschitz in x. Taylor
  remainders of ℓᵢ in (a,θ) about (αᵢ,m), and of U₀ in θ, are
  bounded by a constant times the cube of the displacement.
  Integrable bounds giving the same expected remainder suffice.
  Assume the following uniform separation and comparison bounds
  for some k₀>0 and c<∞, writing e=θ−m,

      ℓᵢ(x,a,θ) ≥ k₀ |a−αᵢ(x)|² − c |e|²,
      ℓᵢ(x,αᵢ(x),θ) ≤ c |e|².                                      (3)

  These assumptions rule out cost-free switches to another gait.
  They can hold on a compact act box. A nominal optimum on its
  boundary requires separate treatment below.
* When replacing places by nominal ones, use common exogenous
  randomness independent of ξ in the two laws. Assume a perturbation of the body
  by εξ and of the feedback from αᵢ at its actual place by O(ε)
  in L² changes each place by O(ε) in L². Uniformly Lipschitz
  dynamics and nominal feedback with fixed N suffice. For
  Section 6 assume the nominal process is Markov on x and its
  future innovations are independent of the past given x.
* No rank assumption is needed for the joint envelope. For (1)
  also require the stability in Section 3.

It is enough that (3) and the cubic bound hold for |θ−m| below a
fixed size, if all losses grow at most polynomially beyond it. The
Gaussian tail then adds less than any power of t.

The constants can depend on N, inverse curvatures and the stability
of the observations. This is no uniform expansion in life length
or near a disappearing gait.

## 2. The statement that survives rank changes

For any feasible policy use the actual places Xᵢ, actual observations
and posterior under that policy. Write its displacement from the
nominal command at its *actual* place as

    dᵢ = (aᵢ−αᵢ(Xᵢ))/ε.

Define the following expected cost, evaluated under this same law.

    C_ε(π) = E Σ_i γⁱ [Pᵢ:Bᵢ(Xᵢ) + |dᵢ−Rᵢ(Xᵢ) μᵢ|²_{Kᵢ(Xᵢ)}].        (4)

Then the optimal Bayes value satisfies

    V*(x,m,ε) = U₀(x,m)
       + t/2 [P:U₀,θθ(x,m) − inf_π C_ε(π)] + O(t^{3/2}).              (5)

The infimum describes the value over admissible nonanticipating
policies. It is not an instruction to find probes. In particular
the two terms in (4) must refer to the *same* sequence of commands
and information. A policy cannot use a belief it would have
obtained under a different command.

**Proof.** For each true θ telescope U₀−J_θ(π) against the told
optimum. Averaging gives

    E U₀(x,θ) − J_b(π) = E Σ_i γⁱ ℓᵢ(Xᵢ,aᵢ,θ).                        (6)

Indeed replace Qᵢ by the conditional expected pay plus γUᵢ₊₁,
then telescope. It holds with arbitrary writes. At the nominal
optimum ℓ and its first derivatives in (a,θ) vanish. Its second
derivative blocks are K, −L and B. For the last block use the
envelope formula U_θθ=Q_θθ+Q_θa K⁻¹ Q_aθ at fixed place. Thus

    ℓᵢ = ε²/2 |dᵢ−Rᵢξ|²_{Kᵢ} + O(ε³ (|dᵢ|+|ξ|)³).

Conditioning the square on Hᵢ gives the bracket in (4). The
calculation is at actual Xᵢ, so its matrices are measurable at this
conditioning step.

For completeness, small *mean* loss alone would not justify
discarding rare, large commands in a Taylor expansion. The following
comparison makes the expansion uniform for both infima.
Let qᵢ=E[|ξ|² | Hᵢ]. From this history the policy that always uses
α has expected remaining told shortfall at most cNε²qᵢ, by (3).
Any present act has expected immediate shortfall at least
ε²(k₀|dᵢ|²−cqᵢ). Thus in taking the infimum we may restrict to
|dᵢ|≤C√qᵢ with a sufficiently large fixed proof constant C.
Replacing the continuation by α upon its first violation cannot
increase the expected loss. The identical argument applies to (4)
because the conditional square has a uniform quadratic lower
bound in dᵢ less a constant times qᵢ and d=0 everywhere costs at
most a constant times Nqᵢ. Take the larger proof constant and
enlarge it to at least sup ||Rᵢ||. This
comparison does not prescribe any cutoff in an agent.

Jensen now bounds E|dᵢ|⁴ uniformly by a constant times E|ξ|⁴.
The error in (6) is uniformly O(ε³) on this class. Taylor expansion
of E U₀ and taking the two infima prove (5). The same argument
allows either cost to be approximated arbitrarily well when an
optimizer does not exist. ∎

## 3. Regular observations and the coefficient on a fixed path

Assume the normalized conditional covariances satisfy, uniformly
on the comparison class just justified,

    E ||Pᵢ − Pᵢ⁰|| = O(ε).                                          (7)

Here (X⁰,P⁰) has the same law for every comparison. Pᵢ⁰ is a
process built from the nominal path X⁰, which
uses α under θ=m. At t=0 there may be no actual uncertainty.
Pᵢ⁰ is the limiting geometry of the *normalized* readings.

For example, take ξ Gaussian and noiseless readings whose informative
part conditional on the past is affine in θ, with design Aᵢ(Xᵢ,aᵢ).
The design can depend on earlier observations. Count every informative
channel including pay. At the actual design the exact update is

    Pᵢ₊₁=Pᵢ−Pᵢ Aᵢ' (Aᵢ Pᵢ Aᵢ')† Aᵢ Pᵢ.                            (8)

Conditioning on an observed adaptive design at each step gives the
same formula as the simultaneous linear constraints at those inputs.
For stacked past designs H, the covariance equals

    P^½ [I−Proj_row(H P^½)] P^½.

For Pᵢ⁰ use the nominal designs in this formula. Uniformly Lipschitz
maps (x,d) ↦ Aᵢ(x,αᵢ(x)+d), constant rank of every relevant
*stack* times P^½, and a
uniform lower bound on the nonzero singular values in a fixed
neighbourhood give (7). The row projector is locally Lipschitz
there, as seen by inversion on its fixed-rank range. Outside the
neighbourhood the projectors are bounded, and the perturbation
leaves it with probability O(ε²). Constancy of the rank of each
individual Aᵢ is insufficient. A first reading (1,0) and a second
(1,a) both have rank one but together jump in rank at a=0.

With the same Gaussian prior and affine channels, only independent
fresh Gaussian noise bounded away from zero, bounded loadings,
and no other information about θ, the
subtraction in normalized units is instead

    t Pᵢ Aᵢ' (Rᵢ,noise + t Aᵢ Pᵢ Aᵢ')⁻¹ Aᵢ Pᵢ.

Thus Pᵢ⁰=P for fixed N. A fixed unknown function evaluated again
is different. In a Gaussian process the finite set of noiseless
evaluations obeys the joint projection rule (8) on their span.
Use the generalized formula (5) whenever stability of the updated
shape has not been proved.

Under (7), the first term of (4) can be replaced in expectation by
Pᵢ⁰:Bᵢ(Xᵢ⁰) at O(ε) cost by Cauchy and the moment bounds. The
second term is nonnegative. It has leading value zero for
dᵢ=Rᵢ(Xᵢ)μᵢ with projection onto feasible displacements for
a box. Uniform interior distance makes the expected cost of that
projection O(ε²) by the fourth moment bound. For a general
uniformly interior choice use zero displacement outside the
guaranteed feasible ball for this proof, with the same bound.
In particular the
O(√t) commands responding to evidence do not spoil (7). We obtain

    V* = U₀(x,m) + t/2 [P:U₀,θθ(x,m)
                   − E₀ Σ_i γⁱ Pᵢ⁰:Bᵢ(Xᵢ⁰)] + O(t^{3/2}).            (9)

For the nominal feedback used forever, dᵢ=0 in (6). Replace the
matrices by their nominal values inside the *unconditioned* square.
The nominal process is independent of ξ when the exogenous randomness
is independent of the body. Its leading loss uses P in place of
Pᵢ⁰. Subtracting gives (1).

For a first example let θ have independent Gaussian components of variances
tp,tq. A compulsory reading shows θ₁+θ₂. The last act pays
aθ₁−a²/2. The exact value at zero mean is tp²/[2(p+q)].
There is no matrix independent of P giving this as a linear function
of P for all p,q>0. With additional fresh Gaussian noise of variance R>0
the exact answer is t²p²/[2(R+t(p+q))]. The first-order term
vanishes. The general error in (9) alone gives an O(t^{3/2})
remainder. Section 5 gives stronger conditions for second order.
If the two components are independent signs with respective sizes
√t and 2√t, their sum reveals both. The gain is t/2 instead of the
Gaussian t/10. And if the second component is a fixed bias of
variance tq, treating it as fresh Gaussian noise of the same size
gives the correct first reading and spuriously raises the value to
tp²/[2(p+q/n)] after n repeats. The true value has not moved.

## 4. What a jump of rank can cost

There is a precise limiting interpretation of (4). In the comparison
class of Section 2 take the joint laws of the finite lists
(dᵢ,μᵢ,Pᵢ,Kᵢ,Lᵢ), with the matrices evaluated at actual places.
They are tight in finite dimensions. The integrated cost is
continuous along weakly converging subsequences by uniform
integrability from the fourth moments and K≥kI. Let ℒ be all
subsequential limits as ε decreases to zero with feasible policies
possibly depending on ε. Then

    liminf_{ε→0} inf_π C_ε(π) =
       min_{law in ℒ} E Σ_i γⁱ [Pᵢ:Bᵢ + |dᵢ−Rᵢμᵢ|²_{Kᵢ}].             (10)

Indeed a sequence approaching the lower limit has a convergent
subsequence with that cost. Every other subsequential cost is at
least that lower limit. This is the lower envelope for *shortfall*
and thus describes the upper limit of the coefficient of value.
It is a true limit if a minimizing law can be approximated for
every sequence tending to zero. The finite-t expansion (5) needs
no such assumption.

**Free disclosure.** First pay −a²/2, read aθ exactly, then choose
c with pay cθ−c²/2, θ centred of variance t. The nominal act zero
teaches nothing. Arbitrarily small nonzero acts with a=o(√t)
disclose θ, so the value is t/2 as a supremum, unattained.
With independent Gaussian reading noise of variance R>0 and normal θ the
value is (√t−√(R/t))²/2 if t²>R and zero otherwise.

**Disclosure with a real first-order cost.** Let θ₀,θ₁,θ₂ be
independent centred normals of variance t. Observe x=θ₀ free,
then pay −a²/2 and see aθ₁+xθ₂. Finally choose c for
cθ₁−c²/2. Set X=x/√t, d=a/√t. Conditional on X, maximising
the total divided by t/2 is maximising

    d²/(d²+X²) − d².

For X≠0 the optimum has d²=(|X|−X²)_+. The exceptional X=0
has probability zero. The integrated value is
t/2 E[(1−|X|)_+²]. It is strictly between zero and t/2.
An o(√t) displacement does not earn a nonzero leading gain. Taking
a=t^{1/4} resolves almost all of θ₁ yet burns more than the whole
first-order budget. Minimising the covariance term alone over
nearby ways would give a spurious answer. The example uses three
smooth readings, each affine in the unknown at fixed input.

**Even a limit may fail.** In the last example instead have no
middle decision. At x≠0 read

    exp(−1/x²)[cos(ω log|x|) θ₁ + sin(ω log|x|) θ₂],

and at x=0 read zero. This map is smooth at zero. With exact
arithmetic, the last quadratic decision yields

    V*/t = ½ E cos²(ω log ε + ω log|X|).

For every fixed ω>0 this oscillates, because
|E exp(2iω log|X|)| = |Γ(½+iω)/Γ(½)| is never zero. The identity
uses exact zero noise. A positive resolution floor changes it.

## 5. When the next error has size t²

Here is a sufficient smooth-branch result. For Gaussian ξ use a
*signed* ε. In the recursion keep the mean μ and covariance P of ξ,
with the physical body given by m+εξ. For exact affine observations
with conditional mean y₀+εAμ, write S=A P A'. A common standard
normal innovation Z gives the following representation of the
one-step conditional integral for ε≠0 given by

    Y = y₀ + ε(Aμ+S^½ Z),
    μ⁺ = μ + P A' (S^½)† Z,
    P⁺ = P − P A' S† A P.

This is a change of variables in a proof. There is no need to draw
a body or generate readings in an agent. The right side defines a
smooth extension through ε=0 on a constant-rank stratum with an
appropriate singular gap. At zero the physical continuation does
not depend on that fictitious extra information about ξ. For an
independent positive-definite Gaussian noise covariance R use
S=R+ε²A P A', Y=y₀+εAμ+S^½ Z and replace the two posterior
increments by ε P A' S⁻½ Z and −ε² P A' S⁻¹ A P.

Suppose these parametrised Bellman integrands are four times
smooth in their arguments on the relevant strata, each required
derivative dominated under its conditional integral. Assume the
maximiser stays on a unique smooth interior branch with nonsingular
act Hessian and with the corresponding integrable bounds through
four derivatives of the value. For example polynomial derivative
bounds, uniform inverse bounds, Gaussian innovations and fixed
horizon suffice on such a branch. This is a stronger premise than
in Section 1. A gap only at the unperturbed initial state does not
guarantee it on all successors. It is enough that the premise holds
in a fixed tube around the nominal way, with polynomial growth
outside (sketched, not written out: rows leaving the tube change the
value by less than any power of ε, so the odd terms still vanish).

Backward induction gives four derivatives of value. Each expected
action value has four by differentiation under its integral. The
stationary condition gives three derivatives of the maximiser by
the implicit function theorem. The envelope identity then gives
four of the maximised value. At the initial centred Gaussian the
two signs of ε describe the identical experiment. Thus the first
and third derivatives of initial value vanish. The remainder in
(9) improves to O(ε⁴)=O(t²). The argument also applies to a
declared smooth fixed continuation. In particular a fresh-noise
learning gain with zero first coefficient is O(t²) here.

Evenness alone is insufficient. A compulsory payment
|θ|^{3+α} with 0<α<1 and scalar m=0 gives a three-times smooth
example with expectation proportional to t^{(3+α)/2}. An
independent strictly concave quadratic command can be included.

If a face of a box stays fixed for the entire smooth optimization,
apply the derivation in its free coordinates, with the normal
coordinates fixed and no competing better branch. A freely moving
optimum touching a face need not be smooth. For pay aθ−a²/2 on
a≥0 and an exact free reading of centred θ of variance t, the
Gaussian value is t/4. Treating the face as fixed gives zero and
ignoring the face gives t/2. Two equally good alternatives can
change even the order. Final pay aθ on |a|≤1 after that reading
has value √(2t/π).

## 6. The matrix critic for what a row will be used for

On the nominal path use the one-step equation on places and time

    W_N=0,     Wᵢ(x)=Bᵢ(x)+γ E₀[Wᵢ₊₁(X⁺) | Xᵢ=x].                     (11)

Use ΔPᵢ=Pᵢ⁰−Pᵢ₊₁⁰. The gain in (1) is exactly, to the displayed
order,

    t/2 E₀ Σ_i γ^{i+1} ΔPᵢ : Wᵢ₊₁(Xᵢ₊₁⁰).                            (12)

Expand P−Pⱼ⁰ as the sum of the previous decreases. Exchange finite
sums and condition just after each reading. The Markov premise
ensures the future uses of those directions have conditional mean
(11). Retain the joint expectation with the landing. If the reading
reveals something just through the landing, it is already counted.

The entire coefficient of Bayes value in (9) also contains
P:U₀,θθ. Equation (11) is a matrix critic for *use*. It does not
by itself give the curvature of the told value. To read the entire
remaining loss from ignorance, the direct recursion is on the
normalized covariance as well,

    D_N=0,   Dᵢ(x,P)=P:Bᵢ(x)+γ E₀ Dᵢ₊₁(X⁺,P⁺).

D is nonlinear in P even in the two-component example. The matrix
W can be much cheaper for a supplied direction v. Its scalar test
v'Wv has source |Lᵢv|² in Kᵢ⁻¹. The v in that test stays fixed
along subsequent uses. If ΔPᵢ has a small factorization, (12) needs
only its columns as tests. A changing direction in place of v
changes the equation.

**Residual of the read.** Let Ŵ_N=0 and

    ρᵢ(x) = Bᵢ(x) + γ E₀ Ŵᵢ₊₁(X⁺) − Ŵᵢ(x).

True minus estimated leading gain using (12) equals

    t/2 E₀ Σ_j γʲ (P−Pⱼ⁰) : ρⱼ(Xⱼ⁰).                                (13)

This follows by unrolling W−Ŵ and the same exchange of sums.
A wrong source B is charged inside ρ. With B exact and initial
covariance right, replacing Pⱼ⁰ by a supplied P̂ⱼ in (1) instead
costs, true minus estimated,

    t/2 E₀ Σ_j γʲ (P̂ⱼ−Pⱼ⁰) : Bⱼ(Xⱼ⁰).

For this last read the conditional mean of the covariance given
the evaluated place is sufficient. An unconditional mean loses
the dependence of the place and its uncertainty. Holding the
nominal covariance sequence fixed for the *value* in (9) does not
justify dropping its derivative when comparing different ways.

**What a lived row supplies.** Conditional on the nominal law and
correct source, Bᵢ+γ Ŵᵢ₊₁(X⁺) is a one-row target at the visited
place. Its conditional law changes if the actor, body, place or
remaining task changes. A lived row lands by the true θ and not by m,
so the target is off by O(√t); that changes the gain by O(t^{3/2})
only, if m is good. Even perfect measurements of landing levels
do not generally identify Lᵢ. For a smooth deterministic body f,
Lᵢ differentiates in θ the whole expression

    ∇ₐ r + γ fₐ' Uᵢ₊₁,x(f,θ),

at the given place and nominal act, including the mixed derivatives
of f and U. The direction may be read from a known conditional
body law and sufficient derivatives of its continuing value. It
does not follow from the scalar pay miss. A row revealing a fair
sign followed by maximizing aθ−a²/2 has the same next value 1/2
for either sign, and opposite optimal commands.

At a smooth regular point a second-order Taylor bound in θ shows
that averaging the coefficient of an O(t) term over the current
posterior instead of evaluating it at its mean changes that term
by O(t²). Here the mean and the normalized covariance shape are
held fixed as parameters of the coefficient, and the second
derivatives must have bounded expectation in the Taylor remainder.
The O(1) place value is different. Its O(t) correction is already
needed in (9). A poorly fitted mean or a change of rank is outside
this argument.

## 7. What must be kept from the belief

For a linear Gaussian body, write the informative part of each
possible observation as f(z)+A(z)θ with known independent fresh
noise covariance R(z), where z includes the state and command.
The two functions

    f(z)+A(z)m,          A(z) C A(z')'

on the relevant inputs, with R kept separately, specify all joint
predictive normal laws and therefore every sequential conditional
law under adaptive commands. Here C=tP is the physical covariance.
All observable consequences of a fixed unknown miss must be
included. Count expected pay as a row of A even when it is not
observed. If it is not linear in θ, the span must hold every
direction it uses. For a full state also keep the known pay rule, task and
time left. Support, feasible commands and terminal conventions
are part of the experiment.

For a finite-dimensional span of the rows of A of dimension d,
a projected mean and symmetric covariance on that span suffice.
This can be much smaller than weight space. In the worst case all
d+d(d+1)/2 numbers are needed by a continuous summary supporting
all such tasks. Terminal linear pay v'θ reads v'm. A free exact
reading of v'θ followed by maximising c v'θ−c²/2 reads
[(v'm)²+v'Cv]/2. Vary v over basis vectors and pair sums to
recover the whole mean and covariance. Therefore the summary is
injective on an open set of positive definite moments, and the
usual dimension bound for continuous injections applies. A
specific task or one scalar query can need far less.

Any invertible change of weight coordinates with the matching
inverse action on A leaves these functions unchanged. A one-to-one
change of observation units, including its noise covariance, is
equivalent if the policy can undo it. Multiplying all pay by a
positive common factor scales value and the leading gain by that
factor. Adding a known act-independent constant at each fixed time
shifts value by its summed amount and leaves the maximizing acts
unchanged. A random act-dependent duration can break the latter
invariance. These symmetries give no universal dimension reduction
when tasks and places distinguish all directions. For non-Gaussian
fixed errors even the two projected moments can be insufficient,
as the two-sign reading in Section 3 shows.
