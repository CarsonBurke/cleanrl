# What one walk can certify about a critic of place and belief

Companion to AstraBeliefBend. The unit of loss is expected pay over the
remaining finite life. The comparator is Bayes for the supplied law.
Errors in that law relative to the real body are a separate question.

One scalar critic suffices if its first derivatives are right in the
directions requested by the write. This is a real condition even with
every possible answer to the issued act in hand. Sections 1–2 state a
loss bound and its hidden terms. Sections 3–5 give the cheap derivative,
the role of the actor's actual update and the exact-row limit. Section
6 deals with the sampling error of a tape that reuses the same body.

## 1. A finite-life loss bound on the states of the learner

Let z be a sufficient state including place and belief for the
comparison problem. Time is indexed separately. All
information available to the decision maker is included or conditioned
on. Use the actual sequence of chosen acts a_i, allowing dependence
on the whole past. At an issued pair describe the one-step law by
pay r_i and z_next=F_i(z,a,innovation), with a fixed law for the
innovation. This represents conditional derivatives. No trajectories
at other acts are needed. The derivative of the one-step expectation
must factor through successor gradients, as for a differentiable
transport. An extension for likelihood derivatives follows below.
Assume the derivatives below exist, admit the
indicated interchanges, and all indicated norms are finite.

Let W_i be the best value in a given restriction of the act sets
containing the learner's actions. The full box is allowed. Write

    Q_i(z,a) = E[r_i + W_next(F_i) | z,a],        W_i(z)=max_a Q_i(z,a),
    η = E[V*_0 − W_0],                          W_N=V*_N=0.

The restriction is for the statement of the bound. Require the envelope
W_z=Q_z(z,b) at a best b on the lived states. Fixed feasible sets give
this at regular optima. If a moving boundary binds, include its envelope
term in H below. With a full box η=0. The cost of restricting the
comparison is charged once at birth. Nothing in a local fit certifies it.

All following quantities refer to the learner's states. E_i conditions
on the past through the issued act. Let A_i=F_z and B_i=F_a, holding the
innovation fixed. For an adapted sequence v of state covectors set

    (U v)_i=E_i[A_iᵀ v_next],    (B v)_i=E_i[B_iᵀ v_next],
    T=B(I−U)⁻¹=B(I+U+…+U^{N−1}).

There is no terminal covector. T is strictly upper triangular in time.
It takes state derivative errors to earlier act derivative errors.
Use any adapted estimate p_i of W_z, with p_N=0. It may be revised
each turn. Define the two one-step readings

    c_i=E_i[r_z]+(U p)_i−p_i,          g_i=E_i[r_a]+(B p)_i.            (1)

If p is the derivative of one approximate value, c is the state
derivative of its one-step miss at fixed act. A changing estimate must
use exactly the next p in (1), or charge the revision. For Gaussian
rows section 3 computes (1) by differentiating the entire write. A
miss in a derivative is different information from a miss in a level.

Put H_i=Q_z(z_i,b_i)−Q_z(z_i,a_i), b_i a best act for W. Then exactly

    e=W_z−p=c+H+Ue,
    Q_a(z_i,a_i)=(f+TH)_i,             f=g+Tc.                         (2)

The first line adds and subtracts Q_z at the issued act, then uses the
envelope. The second follows by differentiating Q at that act. In
particular f=E_i[r_a]+(T E[r_z])_i in sequence notation. The full
correction cancels p. This is the derivative with later actions fixed
as functions of the common innovations, conditionally projected onto
what can be known when acting. It is not in general the derivative
of keeping a feedback controller unchanged as its input moves.
A cheap certificate may use the uncorrected g and a bound on Tc.
Cancellations can be substantial.

For each lived pair let d_i=b_i−a_i, Δ_i=Q_i(b_i)−Q_i(a_i) and N_i
be the outward normal cone of the full box at a_i. Suppose, with
positive κ_i and finite L_i, that

    κ_i |d_i|²/2 ≤ Δ_i ≤ Q_a(z_i,a_i)·d_i − κ_i |d_i|²/2,
    |H_i| ≤ L_i |d_i|.                                                (3)

Only these comparisons are used. Strong concavity along the one
segment and a bounded mixed derivative there suffice when the segment
is feasible and b maximises on it. The restriction need not include
other segments. With moving boundaries use the full H in (3).
Take deterministic constants by time for simplicity.

Set X_i=√E Δ_i, and let ‖·‖₂ mean root mean square at that time.

    w_i = ‖dist(f_i,N_i)‖₂ / √(2κ_i),
    M_ij = ‖T_ij‖ L_j / √(κ_i κ_j)   for j>i,    zero otherwise.       (4)

The operator norms in (4) are between the respective L² spaces.
A bound on ‖T_ij H_j‖₂ / ‖d_j‖₂ may replace the numerator. Then

    Bayes loss = η + Σ_i X_i²
               ≤ η + |(I+M+…+M^{N−1})w|².                            (5)

Indeed, any n in N_i has n·d_i≤0. Complete the square in (3) after
subtracting n. This gives √(2κ_i Δ_i)≤dist(Q_a,N_i). Insert (2), use
the triangle inequality and ‖d_i‖₂≤√(2/κ_i) X_i. Hence X≤w+MX, and
back substitution proves (5). The loss identity telescopes W along
the actual life. With a common κ,L and G=‖T‖ on stacked sequences,
if GL<κ the same proof gives

    Bayes loss ≤ η + ‖dist(g+Tc,N)‖² / [2κ (1−GL/κ)²].               (6)

A cheaper numerator is (‖dist(g,N)‖+G‖c‖)². All stacked norms square
and sum over time and take expectation. For approximate readings add
their propagated errors before squaring. For example f replaced by
fhat costs at most ‖fhat−f‖ in the unsquared norm, and by time in (4).
The normal cone waives a correct outward slope exactly on a face.
There is a sharper form even near the face. Replace dist(v,N_i) in
(4)–(6) by

    Φ_i(v)=√[|v|²−dist(v,κ_i(box−a_i))²].

Its square divided by 2κ_i is exactly the upper parabola in (3)
maximised over feasible displacements, by coordinate clipping. It
is 1-Lipschitz. Indeed for q the projection of v onto κ_i(box−a_i),
Φ²=2v·q−|q|²≥|q|² because zero is feasible. Thus |∇Φ|=|q|/Φ≤1
where positive, and continuity handles the zero set. The same proof
works. Even without the lower inequality in (3), the upper inequality
and Δ≥0 give |d|≤2Φ(Q_a)/κ by testing d/2. Apply the proof to
‖Φ(Q_a)‖₂/√(2κ) instead of X, using 2M in (5).

There is no stability promise in (5). It may be huge. Conditional
expectations, gains, curvature and derivatives do not become observed
merely because all indices name lived states. A backwards sum of
realised products estimates the conditional adjoint under an honest
law. Its second moment can be much larger than that of the conditional
mean. The inequality uses the latter. No dynamics outside the chosen
class can be ruled out by errors in (1).

**Likelihood derivatives.** A differentiable probability alone need
not give a derivative through gradients on its support. A Bernoulli(a)
successor and value 3z²−2z³ have zero slope at both atoms but mean
with derivative one. If the one-step expectation operator P obeys

    ∂_z(PW)=S_z W + U W_z,           ∂_a(PW)=S_a W + B W_z,

use the stacked value and slope (W,W_z). Replace U, B and H by

    [[P,0],[S_z,U]],              [S_a,B],                 (Δ,H).

The level component of the reading is E_i r+P Vhat−Vhat and the two
derivative readings add S_z Vhat and S_a Vhat respectively. Here
differentiate expected immediate pay, including its law. Equation
(2) follows by the same subtraction. If Δ_j≤D_j, use
‖Δ_j‖₂≤√D_j X_j. Add ‖T_level,ij‖√D_j/√(2κ_i) to M_ij and use
the slope block of the new T in its original term. The triangular
argument is unchanged.

## 2. The part of a requested derivative that no row fixes

For a stated linear class there is a sharp charge. Stack the unknown
coefficients in h, with Euclidean bound |h|≤R. Suppose exact measured
equations are Lh=y, and the desired correction to f is Jh, both linear.
An affine offset can first be removed. J includes transport and any
cancellation between terms in (2), with the operators held fixed.
For example h may specify coefficients of a one-step miss whose
derivatives enter the partial sum of an adjoint. Let h₀=L†y and assume
the data consistent. In any supplied direction v the unread half-width
around vᵀJh₀ is exactly

    √(R²−|h₀|²) |(I−L†L)Jᵀv|.                                        (7)

The fit of least norm is orthogonal to the free part in ker L, where
both signs of the displayed direction attain the bound. A bound on
the norm of J(h−h₀) is the same radius times ‖J(I−L†L)‖. If
there is no norm bound, the contrast is fixed exactly when Jᵀv lies
in the range of Lᵀ, and is otherwise unbounded in this linear class.
Data-dependent L are fine for this deterministic statement. Fitted
residuals with random row errors are not exact equations. The same
argument applies to finitely many bounded linear readings in a Hilbert
space. All sharpness statements are relative to the full ball slice.

Example. First act a costs κa²/2 and sets the next place to a. The
last pay is β times place with |β|≤R. Issuing zero and fitting zero
gives zero scalar misses and zero immediate act slope at every visit.
The unmeasured state slope alone costs as much as R²/(2κ), attained
when ±R/κ are feasible. The first bound is tight with H=0. Even knowing
all derivatives at the visited states does not bound an unseen smooth
pay bump away from them. Such a bump breaks a global (3) or enters η.
Thus (7) is the smallest charge under the stated ball and equations.
There is no class-independent small charge from one walk.

## 3. A first derivative in place of a matrix of bends

For this section write a Gaussian body row and posterior as

    θ | history ∼ N(m,C),    Y=b+Aθ+noise,    noise ∼ N(0,R),
    S=ACAᵀ+R,     G=CAᵀS†,     e=Y−b−Am,
    M=m+Ge,       P=C−GSGᵀ,    T=C−P.

The noise is independent of θ and R is constant under the act
variation. A,B,T here and below are local symbols, separate from the
operators in sections 1–2. The next place is x'=F(x,a,Y) and pay is
r(x,a,Y). For a smooth continuation V let W=(x',M,P). A dot denotes
one given act direction, partial dots in F and r holding Y fixed.
On a constant observation rank patch the following conditional
velocities give the derivative of the expectation,

    y = b_dot + A_dot M,                ṁ_next=P A_dotᵀ S† e,
    T_dot=P A_dotᵀ Gᵀ + G A_dot P,       U=(F_dot + F_Y y, ṁ_next, −T_dot),
    Q_dot=E[r_dot + r_Yᵀ y + D V(W)[U]].                                (8)

D V[U] means a first directional derivative, distinct from the matrix
V_mm−2V_C. Equation (8) is the same slope as the three-part formula
in AstraBeliefBend before Gaussian integration by parts. The covariance
direction has rank at most twice the row dimension. No matrix of
second derivatives of the critic is needed. The critic still has to
answer a derivative involving covariance. Two scalar evaluations at
the prior and posterior generally cannot do this. Neither does the
rank assertion make the whole belief cheap.

Here is a proof including R=0. Use any factors C=LLᵀ and R=DDᵀ.
Write J=[L,0], Z=[AL,D], Π=Z†Z. With z a standard Gaussian variable
the joint distribution of the answer and the posterior is

    Y=b+Am+Zz,       M=m+JΠz,        P=C−JΠJᵀ.                           (9)

This identity describes the actual row law. It requires no sampled
body for an act evaluation. At locally constant rank,

    Π_dot=Z†Z_dot(I−Π)+(I−Π)Z_dotᵀ Z†ᵀ.

Indeed ZΠ=Z fixes one off-diagonal block on differentiating. Symmetry
fixes the other and Π²=Π forces the two diagonal blocks to vanish.
Differentiate (9) with z fixed and condition on Y, using E[z|Y]=Z†e.
With Z_dot=A_dot J this gives (8). The same construction differentiates
in place, m or C by including changes of every factor in (9). Use
smooth factors on the relevant rank strata, with the same regularity
and integrability assumptions as in section 1. The Gaussian innovation
here is a coordinate for a single transition kernel. It is unrelated
to deliberately varying an act.

For a predictable critic and the correct conditional law, the issued
row gives one unbiased term of (8) under that law. Re-evaluating old
rows of other acts is not the stated experiment. When the rank
changes, value itself may jump. In Y=aθ, a=0 tells nothing and every
nonzero a discloses θ. On either regular component the projection is
constant. More generally the change of information depends on rotation
of the resolved subspace. A small singular value alone is inconclusive.
Near a discontinuity use finite comparisons from the conditional law.
There is no uniform differentiable replacement.

**Which part does a fitted value need to supply?** Suppose even the
whole trace of V on the successor support at this act is known. Assume
a smooth embedded support with intrinsic derivatives of the trace
known. Write N(w) for orthogonal projection onto its normal space
in the stated coordinates and norm. The missing term of (8) is

    E[∇_normal V(W)·n(W)],         n(w)=N(w) E[U | W=w].                (10)

Conditioning first is essential when the place and belief do not
identify Y. The tangential derivative of the trace gives the rest.
If the unmeasured normal derivative is bounded in norm by L₀, the
sharp half-width for this direction is L₀ E|n(W)| among smooth
extensions with that bound on the support. On a regular tubular
neighbourhood extend a normal field by its inner product with normal
displacement from the nearest point. It has zero trace. Approximate
the two signs of L₀ n/|n| by bounded smooth normal fields in the
finite weighted measure |n| dPr, using compact exhaustion if needed.
This proves sharpness for the extension class. At folds and crossings
all restrictions on a common extension must hold together. If the
law imposes additional structure the allowed extensions can shrink.
With finite data even the trace may be unknown. At a kink (10) need
not hold. The sharp charge concerns the combined derivative, not
each partial derivative charged separately.

**Two scalar queries can miss the entire sign.** Let X,Z be independent
standard normals, Y=X+aZ+noise of variance s², and let the final pay
be b(X±Z)−b²/2 with unrestricted b. At a=0 both problems have the same
prior value and the same posterior value for every Y. Both have values
linear in the judging law for a fixed history rule, convex for the best
rule. Yet

    Q(a)=(1±a)²/[2(1+s²+a²)],      Q'(0)=±1/(1+s²).

The best b is the posterior mean of X±Z. The two signs are invisible
on the entire observed posterior curve. A supplied law of the last
pay would of course settle the sign. Convexity alone cannot.

## 4. Does the actor's update supply the response?

At fixed place let u=π(x;ψ(m,C)) and write U=π_ψ ψ_m. Include any
direct dependence on belief by the chain rule. For V=Q(m,C,u(m,C))
write D_f=f_mm−2 f_C, with D_Q holding the act fixed. At a smooth
point with K=−Q_aa positive definite, set U*=K⁻¹Q_am. Then

    D_V=D_Q+Q_ma K⁻¹Q_am − (U−U*)ᵀK(U−U*) + Σ_j Q_{a_j}D_{u_j}.        (11)

Indeed the cross terms of V_mm are Q_ma U+UᵀQ_am, the remaining
quadratic term is −UᵀKU and the other chain terms give the last
sum. Complete the square. At stationarity the derivative error costs
a square. On a stable box face restrict this calculation to free
coordinates, the others being locally constant. Off stationarity
the last term has either sign. At switching points use the finite
information identity in AstraBeliefBend.

If the actual update implements the optimum as a function of nearby
beliefs, U=U*. Agreement with the best act just here is insufficient.
With Q=ma−a²/2 all u=km agree at zero, but D_V=2k−k² and the optimal
answer is 1. The update's own derivative is exactly the response of
that learner. It need not be the response of the best later self.

## 5. A fixed residual in a nearly exact body

For a fixed residual v in Y=b+Aθ+v, condition everything on all earlier
rows and require (θ,v) jointly Gaussian under that conditional law.
Let D=Cov(θ,v). For inference on θ from this row
alone, regress v on θ. Replace A by A+DᵀC†, shift the intercept by
E v−DᵀC†m and use

    R_eff = Var(v)−DᵀC†D.

This is a conditional Schur complement. R_eff generally varies with
the act. Use (9) with all varying factors differentiated. If v matters
to later pay or later inference the next state must retain its joint
law or a sufficient projection. A law with correlated residuals can
be handled by augmenting the fixed body. Independent fresh noise is
valid only when the specified conditional experiment really has it.

An exactly repeated known input has zero innovation on a deterministic
body. If an exact baseline has been seen, a nearby difference can
instead be Y(a)−Y(0)=a(θ+v₁)+o(a) with unknown fixed residual slope
v₁. For independent Gaussian θ,v₁ and an exact linear difference,
every nonzero a removes Var(θ)²/[Var(θ)+Var(v₁)] from Var(θ). This
lies strictly between zero and full disclosure for positive variances.
A constant fresh variance would predict vanishing information, while
ignoring the residual slope would predict full disclosure. Neither
is implied by deterministic physics.

## 6. One body, many starts, one exact variance

Use the rule actually followed, including its later writes, and one
common end N. Let θ denote any fixed scalar projection. R is the
whole realised pay in this section. With the observed filtration at
turn i let

    A_i=E_i R,   m_i=E_i θ,   Z_i=Cov_i(θ,R),
    V_i=E_i[remaining pay],       δ_i=r_i+h_{i+1}−h_i,

where h is any adapted estimate with h_N=0. Random acts may be
included in the row transition if the rule randomises. Keep a common
nested filtration and condition consistently. Denote one-step changes
by Δ. Assume finite second moments of all products below. For start s,

    Y_s=Σ_{i≥s} (m_{i+1}−m_s) δ_i,       E_s Y_s=Z_s.

For Gaussian judging beliefs this covariance is the corresponding
component of C_s Ψ_s with the history rule frozen as a map from
observations to acts, differentiating on the support. The exact innovation
form of the error is

    n_{i+1}=Δm_i ΔA_i + ΔZ_i + Δm_i(V_i−h_i),
    Y_s−Z_s=Σ_{i≥s}[n_{i+1}+(m_i−m_s)ΔA_i].                            (12)

To see this, ΔA_i=r_i+V_{i+1}−V_i and Z_N=0. Summing by parts gives
Σ(m_{i+1}−m_s)(δ_i−ΔA_i)=ΣΔm_i(V_i−h_i). Total covariance gives
E_i[Δm_i ΔA_i]=Z_i−E_i Z_{i+1}. Thus both terms inside the sum are
martingale differences. There is no independence assumption on
overlapping starts.

Choose weights c_s known at their respective starts. Put
l_i=Σ_{s≤i} c_s and j_i=Σ_{s≤i} c_s(m_i−m_s). Orthogonality gives

    E |Σ_s c_s(Y_s−Z_s)|² = E Σ_i E_i |l_i n_{i+1}+j_i ΔA_i|².          (13)

If Z_s=f_sᵀβ with a shared coefficient, the target fᵀβ is read
without a transfer error when Σ c_s f_s=f. Otherwise add the signed
mismatch (Σ c_s f_s−f)ᵀβ. The row equation alone does not establish
this sharing across places or ways of acting. Weights chosen after
seeing the errors need a separate simultaneous argument. This is a
prior mean-square statement. Conditioning afterwards on the identity
of the one fixed body can change it.

With h=V, if all starts precede a single exact disclosure and final
pay θ, with no earlier information and no other pay, for
standard normal θ every Y_s=θ². Equal averaging has variance 2 for
any count. Independent local coordinates of one Gaussian body, each
paid and revealed once in separate disjoint records with the same
target variance, give variance 2/n for their average. Simply
restarting the body does not reset one's ignorance.

With h=V the closed one-step source is

    k_i=E_i[Δm_i ΔA_i],        Z_i=k_i+E_i Z_{i+1}.

In the linear Gaussian model, assuming Gaussian integration by parts
is valid on the row support, this is the conditional covariance using
C_i and the total landing derivative through the write, as in
AstraBeliefBend. With arbitrary h one can still check the predicted
source E_i[Δm_i δ_i] by the difference from the realised product.
Any previsible linear combination has mean zero and total variance
the sum of its expected conditional variances under the correct law.
For a full sum using h other than V, include the conditional level
term (m_i−m_s)E_i δ_i as well. Checking the predicted source for h
does not check that h is optimal.

A closed source removes sampling noise in that row. It need not
reduce the variance of a complete path sum. For h=V, replace Y_s by
Σ_{i≥s} k_i. Equation (12) then has increments Z_{i+1}−E_i Z_{i+1}
alone. A fair sign paid at the end is shown on the first row with
independent probability 1/2 and otherwise at the end. Y_0=1 always.
The closed sum is 1/2 or 3/2. The random first product had cancelled
the later variation. The case for closed k is as the conditional source
of the recursion, with lived products serving as a check wherever the
life supplies comparable rows.

If the implemented mean differs by e_i from m_i, holding fixed the
realised rows and h, summation by parts gives the additional term

    Σ_{i≥s} Δe_i (realised pay from i to the end − h_i).

Its conditional bias is E_s Σ Δe_i (r_i+V_{i+1}−h_i) by conditioning
on the next history. Even h=V need not cancel this.
