# A whole-life bound from the advantages of the way now held

An agent rewrites a whole rule after every real row. For H-turn episodes
with common fresh starts, suppose each write improves the old rule
everywhere and gives up at most δ_t of the best one-step improvement
inside a fixed band. Against every rule in that band, its expected loss
over **any number of complete episodes** is at most

    H R + Σ_t E δ_t,                                                   (1)

where R bounds the range of one-turn mean pay. With a fractional
improvement condition λ in (0,1] the bound is (H R + Σ_t E δ_t)/λ.
For λ=1, a write allowed to hurt the old rule by η_t a turn instead
gives the bound H R + Σ_t E[δ_t+(H−1)η_t].

The precise result below replaces the worst-state errors by integrals
on specified visits. A write need only be good on those tests. Some of
these visits will generally be missing from a single lived tape. The
last sections state conditions under which the actual readings pay for
them, and give a steered example. There is no claim that a neural model
trained on its own visits already meets those conditions.

**Premises by result**

- The identities and (6) use common exogenous restarts within a body,
  finite age, integrable rewards, one incoming rule before each start
  and a fixed comparator in that body. The reward range must cover
  every state and act used in the comparisons.
- The sharper uniform bound (7) needs the safety conditions in §4.
  The local certificates in §5 need either interval accuracy or
  downward curvature on the actual comparisons. Reach is separate.
- The log bounds in §6 use λ=1, whole episodes, and an average over
  bodies drawn from the prior. They need a correct Gaussian law for
  *all* information, one θ kept for life, slope errors linear in it at
  the issued response, and a matrix comparison on the three walks. The
  curvature floor κ must hold for every θ in play. For a Gaussian θ this
  means that θ adds no act curvature that could cancel κ. The
  comparison may fail even when the actuators move every turn.
- Section 7 separates a persistent miss from uncertainty. Section 8
  explains how unknown levels change the information in a row. The
  example in §9 establishes one nontrivial sufficient case.

## 1. What is being compared

Fix the actual body for the proof. Include age j=0,…,H−1 in the state.
Starts have common law ν₀ independent of the preceding record in this
body. The incoming way is set before the new start is seen. Transitions
may have chance. Assume integrability throughout. Mean one-turn pay lies
in a common interval of width R within this body. We may average the
result over bodies with E R finite. A reset clock is essential here.
A final partial episode can be charged its length times R separately.

Write T=EH for the number of turns in E episodes. The way p_t in force
at turn t specifies an act or a law of acts at every place and age.
The agent uses it once. On seeing the row it replaces p_t by p_{t+1},
which can depend on all its observations. A policy held for evaluation
uses its specified decisions without any further external rewrite.
Any internal memory included in the evaluation must be part of the
state, with a common transition and the required reset property. In
particular a learner's weights persisting through resets should be in
the sequence of ways here, outside the reset state.

Let U^p_j be pay to the end under p, with U^p_H=0. With P_a the
one-step expectation under act a at the indicated age, put

    A^p_j(x,a) = r_j(x,a) + P_a U^p_{j+1}(x) − U^p_j(x).

Here and below P_a U(x) means integration at the successor from x.
For a rule use r_p, P_p and A^p_j(x,p) averaged over its actions.
Let σ be a fixed Markov comparator in this body. Its own age-j visits
are ν_j, with ν_{j+1}=ν_j P_σ. It may be the told optimum, or a rule
maximising pay in a specified fixed band. A bound against the told
optimum also bounds loss against Bayes in expectation over the prior.
A band comparator need not dominate Bayes.

The following functions are defined after the write at t. Suppress
the age index on transition operators and put p=p_t, p⁺=p_{t+1}.

    d_{t,j} = U^σ_j − U^p_j,             q_{t,j} = U^{p⁺}_j − U^p_j,
    a_{t,j} = A^p_j(·,p⁺),               b_{t,j} = A^p_j(·,σ),
    e_{t,j} = λ b_{t,j} − a_{t,j},       0<λ≤1.

λ states how much of a comparator's improvement the actual write
captures. It is a property of the comparison. No step size is chosen
in this argument.

## 2. The exact two identities

The Bellman equations of the held ways imply

    d_{t,j} = b_{t,j} + P_σ d_{t,j+1},
    q_{t,j} = a_{t,j} + P_{p⁺} q_{t,j+1}.

Subtract the second equation from the first deficit and substitute
λ times the first. This gives

    d_{t+1,j} = (1−λ)d_{t,j} + λP_σ d_{t,j+1}
                 + e_{t,j} − P_{p⁺} q_{t,j+1}.                         (2)

Separately, in a real episode the expected reward of the act taken
equals the old value here less its expected old continuation. Before
the next act that continuation is revised by q_{t,i+1} at the actual
landing X_{t+1}, with i=t mod H. Telescoping gives the exact expected
loss against σ,

    L = E Σ_{b=0}^{E−1} ν₀ d_{bH,0}
        − E Σ_{t: i<H−1} q_{t,i+1}(X_{t+1}).                          (3)

No independence of the new way from the just-read row is used.
In the second sum one must keep the realised landing jointly with
the new way. At starts the stated independence is what permits ν₀.
If the start has already helped select the incoming way, its joint
law with that selection must be kept instead.

There are two revisions in (2)–(3). The first starts at a comparator
place and takes the new act. The second is at the actual landing of
the old act. Their signs and sizes need not agree.

### Exact weights on the tests

Let m_{t,j}=ν_j d_{t,j} and m_{t,H}=0. Integration in (2) changes
the first two terms to the age shift

    (S m_t)_j = (1−λ)m_{t,j} + λ m_{t,j+1}.

If B_k has the binomial law with k trials and success probability λ,
then (S^k m)_0=Σ_{j<H} Pr(B_k=j)m_j by multiplication of the
polynomial in the shift. Consequently the first sum in (3) equals

    Σ_{b=0}^{E−1} (S^{bH} m₀)_0
    + Σ_{t,j} w_{t,j} ν_j [e_{t,j} − P_{p⁺}q_{t,j+1}],               (4)

before its expectation, where

    w_{t,j} = Σ_{b: t<bH<T} Pr(B_{bH−1−t}=j).

The binomial law is only an algebraic coefficient. It specifies no
randomisation for the agent. At λ=1 there is just one age tested per
write before the last episode,

    j = H−1−(t mod H).                                                 (5)

This is the **reverse** of the age at which the write was made.
Adequate predictions at the latter age alone do not meet the premise.

The first line of (4) is at most H R/λ. Indeed m_{0,j}≤(H−j)R.
Group the binomial increments into independent blocks of H trials.
If h≤H stages are left and s≤H successes occur, then
(h−s)_+ ≤ h(1−s/H). The expected remaining count after b blocks is
therefore at most H(1−λ)^b. Sum the geometric series. At λ=1 only
the first episode contributes.

For general λ the total weight at a single write is at most 1+1/λ.
Indeed Σ_j w_{t,j} samples the decreasing sequence Pr(B_k<H) every
H terms. Its full sum is H/λ, the mean number of trials to H successes.
Charge at most 1 for the first sample and at most 1/H of the full sum
for the rest. Section 4 improves the uniform bound by using safety.

## 3. The exact places where errors matter

Choose nonnegative δ_{t,j}≥e_{t,j} and η_{t,j}≥−a_{t,j}. These may
be functions of the place, body and write. Let

    M^t_{j:k}=P_{p⁺,j}···P_{p⁺,k−1},   M^t_{k:k}=I.

The kernel is for the new way held fixed. Induction in the second
Bellman identity gives −q_{t,j} ≤ Σ_{k≥j} M^t_{j:k} η_{t,k}.
Substitution in (3)–(4) yields

    L ≤ H R/λ + E Σ_t {
          Σ_j w_{t,j} ν_j δ_{t,j}
        + Σ_j w_{t,j} Σ_{k>j} ν_j M^t_{j:k} η_{t,k}
        + 1{i<H−1} Σ_{k≥i+1} [M^t_{i+1:k} η_{t,k}](X_{t+1})
        }.                                                           (6)

All age sums end at H−1. The three terms test, respectively,

1. shortfall against σ on σ's places,
2. harm on the rest of the **new** way after starting from σ's places,
3. harm on the rest of the **new** way from the actual next place.

If just the actual future revisions are nonnegative in expectation,
the third term can be dropped. The second still matters. More sharply,
in (4) one can charge the negative part of the expected revision itself.
If a write is safe at all states and ages, a_{t,j}≥0 and both harm
terms vanish. For λ=1, (5) now proves (1) with the single tested
comparator average at each relevant write.

For λ=1 with harm bounded by η_t uniformly, the two tail lengths
before the last episode are H−1−j=i and H−1−i. Together they cost
at most (H−1)η_t per write. During the last episode only the third
term remains. This proves the assertion about dropping safety.

**Why even a perfect test on σ can miss harm.** Take H=2 with routes
X,Y₀,Y₁,Y₂ from the start, zero first pay, and last choices paying 0 or
−1. Let σ use X and earn zero. Way p_t takes Y_{t mod 3}, and chooses
−1 only on Y_{(t−1) mod 3}. Every held way earns zero and both action
comparisons on σ's walk are zero. The actual write at the end of the
first row of each episode makes exactly its own landing bad, so the
agent loses one per episode. This is the last term of (6).

## 4. Sharper uniform result with safety

Suppose each write gives m_{t+1,j}≤m_{t,j} at every age, the
revisions ν_j P_{p⁺} q_{t,j+1} are nonnegative at every write and age, and the
actual revisions in (3) have nonnegative total expectation. Global
pointwise safety suffices. Assume ν_j e_{t,j}≤δ_t for all j and δ_t≥0.
Then

    L ≤ (H R + Σ_t E δ_t)/λ.                                         (7)

To see this let m_{bH,j}≤(H−j)v_b simultaneously, starting at v₀=R.
For a target age j put h=H−j. Within the H writes ending at (b+1)H,
use the age-shift upper bound (2) on any h indices, and use
monotonicity on the others. After h shifts, the propagated initial
bound at j is (h−E B_h)v_b=(1−λ)h v_b. Each selected δ enters with
weight at most one. Average the inequalities over the h-subsets.
Each write has weight h/H, so one may take

    v_{b+1}=(1−λ)v_b + (Σ_{bH≤t<(b+1)H} δ_t)/H.

Sum this inequality over blocks in (3). The proof uses no subset of
writes in the agent itself. With merely age-dependent control in mean
over random tapes, the same argument works on the expected m's and
the corresponding expected inequalities.

A constant deficit c per turn with a rule that never changes and
δ_t=λc shows why the asymptotic coefficient 1/λ on a uniform error
cannot be improved in general.

## 5. How an act comparison can imply the premises

At one state and age write A for the old advantage, z for the old
act and y for the new one. A(z)=0. In this section all three rules
are deterministic. Let B contain z and all acts being tested. If
σ lies outside B, its extra shortfall is at most

    [λ A(σ) − sup_{a in B} A(a)]₊.

It belongs in δ. A sufficient condition for zero extra shortfall is
that B reaches z+λ(σ−z) and A is concave on that segment. Comparing
to the optimum of each currently available band does not by itself
compare to a single good way over the life.

**Value errors.** If |Â−A|≤ε on B, a maximiser of Â loses at most
2ε against the best in B. A read of at least ε certifies nonnegative
gain. Every gain above 2ε passes this test. A positive gain below
2ε can be rejected. Staying if the largest read is below ε preserves
the 2ε bound and safety. Each conclusion follows by adding the two
one-sided errors. A fitted optimisation gap adds to the shortfall.

**Slope errors, including limits.** Suppose B is convex and, at y,
for the comparisons x in question,

    A(x) ≤ A(y) + ∇A(y)·(x−y) − κ |x−y|²/2,       κ>0.
    ∇Â(y)·(x−y) ≤ 0.

The second inequality holds at a constrained fitted maximum, including
a boundary maximum. If s_t(x_state)=|∇Â(y)−∇A(y)|, completing the square
gives A(x)−A(y) ≤ s_t²/(2κ). Taking x=z bounds η. Taking x=σ or an
adequate intermediate act bounds δ. The derivative must be read at y.
An accurate derivative at z alone does not give these inequalities.
No strong concavity away from the required chords has been used.

At λ=1 let Ω_t be the positive measure on (age, place) obtained by
adding the three integrations in (6), with the indicators and weights
shown there. Its mass is H before the last episode and H−1−i in that
episode. When all required comparisons have coverage and curvature,

    L ≤ H E[R] + (1/(2κ)) E Σ_t ∫ s_t² dΩ_t.                         (8)

Here and below E includes the body law if the body is random. A
uniform s_t yields the H/(2κ) coefficient immediately. Under safety
only the comparator integral is needed.

**A valley.** Take H=1, acts in [−1,1], and reward −a²+3θ B(a),
where B is a smooth function supported in (1/2,3/2) with B(1)=1
and θ is an equiprobable fixed bit. From 0 a way that moves only
inside a band of radius 1/2 and never loses cannot move. Its band
reads can be perfect. The act 1 earns either 2 or −1 and discloses
the bit. Taking it once and subsequently using 1 or 0 accordingly
earns T−1/2 in expectation. This is a lower bound on Bayes pay.
A connected chain of bands and exact reads on the current one
are compatible with linear loss against Bayes. The shortfall in
reach, or an assumption giving the far act's worth, is essential.

## 6. From the visits in the bound to the agent's rows

### What a ratio of visits would have to cover

For an arbitrary reference measure ζ_t a sufficient transfer for
nonnegative errors is Ω_t ≪ ζ_t with density bounded by c_t. The
right multiplier is the essential supremum of that density. It is
sharp over all nonnegative tests by taking indicators of sets where
the density is nearly maximal. Disintegration by age is allowed if
the corresponding masses are kept. A reference that has no mass at
the ages tested in (5) is inadequate.

Closeness of ways does not ensure a ratio close to one. On x⁺=a,
a change from 0 to ε produces disjoint point masses. Even Gaussians
of equal variance at different means have unbounded density ratio.
For a finite common support with a positive lower mass bound and
convergence in total variation, the ratio of like-normalised visit
laws does tend uniformly to one. These are statements within each
body, conditional on the information that chose the new rule. In
particular the last term of (6) is anchored at the actual landing.

### A sufficient condition on slope directions

Use t=0,…,T−1 and call the information after row t and its write
F_t. Assume θ has a nonsingular Gaussian prior of covariance C₋,
and the observations carrying information are

    Y_i = X_i θ + ξ_i,        ξ_i | θ,past,X_i ~ N(0,s² I).

The design is chosen from the past, with any fresh randomisation
independent of θ conditionally on that past. All informative channels
must be included. A start, landing or mask that itself discloses θ
cannot be treated as an ancillary design. Let

    G_t=Σ_{i≤t} X_i'X_i,    m_t=E[θ|F_t],
    C_t=Cov(θ|F_t)=(C₋⁻¹+G_t/s²)⁻¹.

This follows by multiplying conditional likelihoods. Adaptation of
the design does not change that multiplication. We require the vector
slope discrepancy at the fitted response to be L_t(j,x)(θ−m_t).
For example this holds for known transitions and pay linear in a
common θ plus known terms, with the same old rule held on both sides.
The floor κ in §5 must then hold for almost every θ. A Gaussian θ has no
bound, so an act curvature proportional to θ in the old advantage would
break it. In §9 the θ part is linear in the act and the floor is exact.
The next comparator places may depend on θ. Suppose almost surely

    A_t(θ) = ∫ L_t' L_t dΩ_t  ≼  H c G_t/(t+1).                       (9)

This compares the direction and scale of slope queries with what
the rows measured about the same unknown. It does not follow from
good value fits. Sandwich (9) by θ−m_t *before* conditioning. Now
the right matrix is measurable at F_t, so

    E ∫ s_t(j,x)² dΩ_t ≤ H c E tr(G_t C_t)/(t+1)
                       = H c s² E d_t/(t+1),
    d_t = tr[(G_t+s² C₋⁻¹)⁻¹ G_t] ≤ rank G_t.

The subscript on the slope error distinguishes it from the scalar
row noise s. Thus (8) gives, for d bounding d_t,

    L ≤ H E[R] + H c s²/(2κ) Σ_t E d_t/(t+1)
      ≤ H E[R] + H c s² d (1+log T)/(2κ).                            (10)

As written, (9) asks that the rows read so far already span every tested
direction, from the first write on. Early in life this fails, in §9 too.
The prior can stand in for the missing rows. With d₀=dim θ, suppose

    A_t(θ) ≼ H c (G_t+s² C₋⁻¹)/(t+1).                                 (9')

The trace against C_t is then exactly s² d₀, and (10) holds with d₀ in
place of d. The example of §9 meets (9') with c=8 max(1,c₀/s²).

A summable sequence of actual charges gives bounded loss. With
exact linear observations and coverage, θ−m_t is orthogonal to the
row space, so that charge vanishes. In a noiseless model an unseen
direction can still have its full prior width. For partial coverage
one may add a positive matrix B_t to the right of (9) and keep its
quadratic charge. Its trace against C_t is valid if B_t is measurable
at F_t. Otherwise one must retain the joint expectation.

Why condition in that order? For z standard normal in d dimensions
and ℓ=z/|z|, E(ℓ'z)²=d. An independent direction with the same
uniform marginal gives 1. Choosing the test place by the unknown can
have exactly this effect.

### A second route using one more lived row

An alternative to (9), with different units for c, is

    A_t(θ) ≼ c E[X_{t+1}'X_{t+1} | θ,F_t],        ||X_{t+1}||op ≤ χ.

Require that the next design is predictable or conditionally
independent of θ given F_t. The right side is then E[X_{t+1}'X_{t+1}|F_t],
known when the write is made: the place about to be lived and the new way
fix it. It uses no later row. There is no test at the last write.
Sandwich and take expectations to bound the sum of squared errors by
c Σ E tr(X_{t+1} C_t X_{t+1}'). For X=X_{t+1} split C_t into C_{t+1}
and the covariance removed. The eigenvalues u of X C_t X'/s² give

    tr(X C_{t+1} X') = s² Σ u/(1+u) ≤ s² log det(C_t C_{t+1}⁻¹),
    tr[X(C_t−C_{t+1})X'] ≤ χ² tr(C_t−C_{t+1}).

Consequently the extra loss in (8) is at most

    c/(2κ) E [s² log det(C₋ C_{T−1}⁻¹) + χ² tr(C₋−C_{T−1})].       (11)

We included the first row to simplify the upper bound. The log
determinant is bounded by d₀ log(1+T χ² ||C₋||op/s²) in dimension d₀.
This form makes no uniform eigenvalue assumption. Its premise is very
strong all the same. When the next place and act are fixed, one scalar
reading has a design of rank one, so every tested slope on all three
walks must be a multiple of that one reading. With more than one age or
direction in play this generally fails, and it fails in §9 for H>1.

The next H rows can take the place of one. Let W_t be known at F_t, with

    A_t(θ) ≼ c W_t,     W_t ≼ K_t := Σ_{u=t+1}^{min(t+H,T−1)} X_u'X_u  surely.

W_t is what the next rows are sure to read, whatever they show. Since
W_t is known at F_t, the charge is at most c E tr(W_t C_t), which is at
most c E tr(K_t C_t). Split C_t as before into the covariance after those
rows and the part removed. Each reading is counted in at most H sums, so
the extra loss is at most

    cH/(2κ) E [s² log det(C₋ C_{T−1}⁻¹) + H χ² tr(C₋−C_{T−1})].     (11')

The sure lower bound W_t cannot be replaced by the rows that happen to
come. Later designs depend on earlier readings and so on θ, and tr(K_t C_t)
need not then equal the mean squared error on K_t. In §9 the premise holds
with c=8 and W_t the identity on the ages still to come within the window.

## 7. When the law misses

Let the slope discrepancy be u_t+b_t, where u_t is the error for
which the statistical calculation is justified and b_t is everything
left out. In the joint measure giving mass E dΩ_t at turn t, write

    S=E Σ_t ∫ |u_t|² dΩ_t,     N=E Σ_t ∫ |b_t|² dΩ_t.

The triangle inequality in this space gives

    L ≤ H E[R] + (√S+√N)²/(2κ).                                       (12)

Thus a square summable miss on the three visits suffices for a finite
extra charge when the statistical error is square summable too.
A fixed miss b can cost as much as H b²/(2κ) per write in this bound.
The actual cost can be much smaller. A wrong posterior covariance
cannot certify S by (10) without a separate comparison.

For instance take observed rows Y_i=X_i θ*+e_i+ξ_i and use the
Gaussian formula anyway, with prior mean m₋. Put R_t=G_t+s² C₋⁻¹.
For the same realised design,

    m_t−θ* = R_t⁻¹ [Σ_{i≤t} X_i'(e_i+ξ_i) + s² C₋⁻¹(m₋−θ*)].

If the true slope is Lθ*+b_local up to a common known term, its
direct modelling error after the fit is

    b_local − L R_t⁻¹ Σ_{i≤t} X_i'e_i.

Even a small residual on the observed rows can leave a large error
on the tests. The decomposition is algebraic. In an adaptive design
the noise term cannot in general be analysed by conditioning on the
whole final design as if it were fixed independently of the noises.

**Which weighting does the objective support?** For direct slope
readings with the right visits, (8) charges squared error on Ω_t.
With different visits a density ratio, when it exists, translates
that charge. With readings of values it need not be a scalar weight
on each row. In a finite linear comparison let Q send an unknown
perturbation z to the vector of row changes and J to the relevant
slope changes, including square roots of the visit weights. A finite
constant in |Jz|≤c|Qz| exists exactly when ker Q is contained in
ker J. In that case J=J Q⁺ Q, with Q⁺ the Moore–Penrose inverse,
and the least constant is ||J Q⁺||op. The exact metric on consistent
row errors is Q⁺' J' J Q⁺. Its off-diagonal entries can have either
sign. For example, let two rows read a value at acts 0 and h, and let the
slope be their difference over h. Equal errors cost nothing. Opposite
errors ±e cost 4e²/h². So a scalar weight per row can always bound the
charge, the weight c² on every row for one, but in general it cannot
equal it. This is a property of the desired read, not a prescription for
a window or a likelihood. Both J and the visit weights may themselves
be unknown, and they change with every write. Row noise is a further error
on top of Qz and is not covered by this comparison. In a function space one also needs boundedness of that
map on the range.

## 8. What identifies slopes when levels are free

On a linear tape with level columns X, slope columns Z and independent
equal noise s², profiling a free level gives the slope precision

    G/s² = Z' (I−Π_X) Z / s²,       Π_X=X X⁺.                          (13)

Indeed its quadratic form at h is min_b |Zh−Xb|²/s². For a proper
Gaussian prior use the Schur complement of the augmented information
matrix including the prior. For a fixed positive row covariance,
whiten both sets of columns first. With singular noise, its null
space gives exact equalities, to impose before profiling the remaining
directions. A known covariance in this calculation must describe
the information actually observed. Reusing a transformed copy of
an old observation as an independent new row changes the precision.

A held deterministic way fixes what it earns on its own complete
paths. It does not fix the derivative transverse to those paths.
For example add β(x)'(a−p(x)) to reward. It vanishes on every held
row, even if all places are visited. Its act derivative there is β(x).
The same construction applies to an admissible perturbation of the
landing. Smoothness of the shared weights alone does not remove this
ambiguity. A different way helps only to the extent its data escape
the level space and previous constraints.

For an intercept and acts a_i=a∞+c i^(−β), c≠0, β>0, the new slope
information is proportional to Σ(a_i−mean a)². Subtracting squared
sums gives for 0<β<1/2

    Σ(a_i−mean a)² ~ c² β² n^(1−2β) / [(1−2β)(1−β)²].

It is asymptotic to c² log n at β=1/2 and stays bounded above 1/2.
These rates also describe the diverging term with any fixed proper
nonsingular prior. At fixed positive noise, sums of posterior slope
variances therefore have orders T^(2β), T/log T and T respectively.
In the exact intercept-and-slope law at zero noise two different
acts already suffice. A fixed model miss has another law entirely.

### What telescoping changes in (13)

For a deterministic fixed way let v=V−Vhat be the error on distinct
places and ξ=A−Â the error on recorded pairs, with gain separated.
Let D take the current level minus the actual next level, keeping
the true terminal convention. The residual vector is Dv+ξ. Conditional
on the row geometry, using the covariances under that conditioning,
its covariance is

    D C_v D' + C_ξ + D C_{vξ} + C_{ξv}D'.                              (14)

A repeat uses the same unknown. Independence of the errors after
conditioning would be an additional assumption. If both advantages
vanish at the held command, so does ξ there. More strongly, if
Â=r(a)−r(p)+Vhat(F_a)−Vhat(F_p) uses the true reward and landing,
then ξ=v(F_a)−v(F_p). Hence Dv+ξ=v(s)−v(F_p). Telescoping that
residual along the off-policy successors is generally incorrect.

For the special model of independent equal-variance level errors at
n+1 distinct sites and no other miss, D has n successive difference
rows. In a slope direction z the precision, with a free gain, is

    min_{c,g} Σ_{k=0}^n (c+Σ_{i=1}^k z_i−k g)² / s_V².

To prove this solve Dv=z−g1 with minimum squared norm. Equivalently
put K=(DD')⁻¹, K_{ij}=min(i,j)−ij/(n+1) for i,j starting at 1.
Multiplication by the tridiagonal DD' checks the inverse. If z has
second moment v I independently of the levels, mean precision is

    (v/s_V²) [tr K − (1'K²1)/(1'K1)] = v(n−1)(n+3)/(15 s_V²).

Here tr K=n(n+2)/6 and (K1)_i=i(n+1−i)/2. Adding even a small
independent row variance s_r² limits each inverse eigenvalue to
1/s_r². No part of (14) implies independent level errors. When D has
full row rank, every residual covariance can be expressed as pure
levels by taking C_v=D⁺ C_res D⁺'. Only additional structure or other
rows distinguish such explanations.

## 9. A steered case that closes

Take fresh episodes, x in [−1,1], x⁺=a in [−1,1], ages 0,…,H−1.
Let the θ_j be independent Gaussian unknowns of variance c₀, held
throughout life. Set θ_H=0. The observed pay is

    (3+x+a) θ_j − κ a²/2 + ξ,        ξ iid N(0,s²).

Assume the start carries no information about the unknowns. The
agent reads each row immediately and uses

    a_j=clip[(m_j+m_{j+1})/κ],       m_j=posterior mean of θ_j.

This is the best held command for the mean body. Conditional on the
body, the sum of mean pays in one episode, apart from terms independent
of the commands, is exactly

    Σ_j [(θ_j+θ_{j+1}) a_j − κ a_j²/2].

The coefficient of θ_j in each age-j reading is at least 1 whatever
the command. At the start of episode k+1, each variance is thus at
most c₀ for k=0 and s²/k for k≥1. This remains true within the
episode. Conditional independence of the unknowns holds under the
actual adaptive likelihood, since each factor involves only one θ_j
given the past. The squared slope error in conditional mean is at
most twice that variance bound. The constrained quadratic inequality
of §5 gives the whole loss to the told way over E episodes at most

    (H/κ) [c₀ + s² Σ_{k=1}^{E−1} 1/k]
       ≤ (H/κ) [c₀ + s²(1+log E)].

Here the direct sum removes the general factor for later harm. This
example has real steering and a posterior that changes on every row.
Its rate relies on the coefficient 3+x+a being separated from zero.
With a free level ℓ_j in place of 3 θ_j, the usable information comes
from the scatter of x+a, exactly as in (13). For an independent
Gaussian level of variance τ² and n readings z_i=x_i+a_i at this
age, the precision added for θ_j is instead

    Σ_i(z_i−mean z)²/s² + n (mean z)²/(s²+nτ²).

The second term stays bounded even if the same loading repeats.
Neither the log bound nor a guarantee about the actual HalfCheetah
slope error follows from accurate pay predictions on the tape alone.

## Referee's notes

*Judged: the version with sha256 beginning 49966e5ceacb. Derived by hand;
the algebra of (11) and (11') and the claims about §9 were also checked
on supplied designs.*

- **Sound as it stood:** (2)–(8), (10) given its premises, (11) given its
  premise, (12), the kernel condition in §7, (13), (14) and §9.
- **Added premise.** κ must hold for every θ in play. With a Gaussian θ,
  act curvature proportional to θ breaks any common floor.
- **(9) fails early, in §9 too:** the first row reads one age and the
  first test asks about others. (9') mends this with the prior.
- **(11) is not circular,** but asks one reading to cover every tested
  direction. (11') uses the next H rows. It costs a factor H in front and
  one more on the covariance term.
- **Checkable or not.** The right sides of (9), (9'), (11) and (11') are
  known at the write. The left side needs the comparator's visits in every
  body the belief allows. It can be shown for a stated family of bodies,
  as in §9. It cannot be read off one tape.
- **Scalar weights** can bound the slope charge but not in general equal it.
- **Letters changed:** χ for the row bound (it was M, also the kernels),
  N for the size of the miss, and Q, J for the two maps in §7 (they were
  R and B). m_{t,j} is a mean deficit; m_t alone is a posterior mean.
- **Not shown:** that a learned law of a real body meets any of these.
