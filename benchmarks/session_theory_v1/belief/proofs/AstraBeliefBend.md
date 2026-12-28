# One lifetime value, its slope, and the part of its bend that pays

**Result.** A single vector factors out every candidate linear reading
at a fixed start. Using the covariance from the start requires the
partial landing slope at fixed posterior. Using the total slope through
the write requires the covariance at the row. A second identity accounts
for later improvements of the rule. It also has a finite form at a
switch of best acts. All three identities are for the same objective.

## 1. The distinction between judging and holding a belief

There is one unknown body θ, currently N(m,C), and a finite number of
turns. At the given place x and act a the whole informative row is

    Y=b+Aθ+noise,    S=ACAᵀ+R,    G=CAᵀS†,   e=Y−b−Am,
    M=m+Ge,         P=C−GSGᵀ,   T=C−P,       B=I−GA.

Here b,A can depend on x,a and time. The noise is independent Gaussian
of known covariance R, possibly zero. A fixed unknown residual met
again belongs in θ. The next place is F(x,a,Y), pay is r(x,a,Y).
Assume independent exogenous coins are conditioned on or averaged out
where necessary. With zero terminal value,

    Q(x,m,C,a) = E [r + V(next,M,P)],      V = max_a Q.                (1)

For evaluation of a fixed rule, include any carried state of the rule
in x and its actual write in F. Hold fixed its mapping from raw histories
and coins to acts. In that case m,C describe the law judging this rule.
A program that changes its initial held state when m changes requires
another derivative. For the optimal value the envelope theorem holds
at a differentiable optimum under the usual regularity conditions.

In differential identities assume the indicated derivatives, the
required integrability and interchange of differentiation and expectation.
Use ordinary positive definite S for the density proofs. At a singular
posterior require derivatives on the indicated subspace and a smooth
extension wherever they are evaluated outside it. Section 5 uses no
such derivatives.

## 2. One vector and two equivalent readings

Let Ψ=V_m, with gradients written as columns. Shift m at fixed e. Then
dY=A dm, dM=dm, dP=0. Thus at fixed act

    Q_m = Aᵀ E[r_Y + F_Yᵀ V_x(next,M,P)] + E Ψ(next,M,P).              (2)

The first slope is partial in place, holding M,P fixed. Along a smooth
best response Ψ=Q_m. Summing (2) prices a change of the initial mean.
It is the expectation of a sum along the subsequent rule, including
later changes to the rule. The expected gradient generally differs
from the gradient at the expected landing.

For a fixed rule, CΨ=Cov(θ,total pay) by differentiating the Gaussian
density on its span. At a differentiable optimum use the rule selected
there with its history mapping frozen. Accordingly for a supplied scalar
reading Z=φᵀθ+independent noise, the covariance of total pay with Z
is ΨᵀCφ. Its covariance with the standardised Z divides by sd(Z).
Differentiating in a setting ψ of a fixed later rule gives the mixed
coefficient (D_ψ Ψ)ᵀCφ. The reading is held fixed in this derivative.
Using this linear coefficient alone prices the full change in view of
the slope only when its conditional mean is affine in Z.

There is another reading that permits arbitrary fitted h with zero
terminal value. At turn i write d_i=E_i[r_i+h_{i+1}−h_i], conditioning
on the current history and act. The current posterior is m_i,C_i.
Then

    C Ψ = E Σ [(m_i−m)d_i
              + C_i A_iᵀ E_i total_D_Y(r_i+h_{i+1})].                 (3)

Indeed telescope the pay against h, multiply by θ−m and condition each
row. Split θ−m at m_i. Gaussian integration by parts on Y gives the
second term, including the entire derivative of the write in h.
Without smoothness use the conditional covariance directly, or use
(m_{i+1}−m)(r_i+h_{i+1}−h_i) as the whole row label.

With h=V, d_i vanishes on the evaluating rule. The total slope includes
G_iᵀ Ψ_next beyond (2). Since C_i A_iᵀ G_iᵀ=C_i−C_{i+1}, these terms
give exactly the difference between using C_i and using C at the start.
Reading θ exactly twice with pay θ only on the second turn illustrates
the error. With exact h=M after the first turn, using the starting C
twice with total slopes gives 2C in place of C. With h=0, the second
term of (3) alone gives zero, and the first gives C.

Equation (3) is an expectation under the judging law. A single fixed
body supplies correlated labels. Its time average need not equal the
expectation over bodies.

## 3. What a row is worth when the place also changes

Use the symmetric matrix inner product for derivatives in covariance.
Define the matrix

    D_V = V_mm − 2 V_C.

For a fixed history rule this is zero in the interior, by the Gaussian
heat identity. For the optimum it is positive semidefinite wherever
the smooth formula applies, by the finite argument below. An arbitrary
smooth fitted function need not have this property.

For any place value h, write Δ=M−m. At fixed Y evaluate the next Ψ,D
at (F,m+tΔ,C−t²T) inside the following integral. Then

    Q(a) = E[r+h(F)] + E[V(F,m,C)−h(F)]
           + ∫₀¹ E[ (Ψ_x F_Y):(CAᵀ) + t D_V:T ] dt.                   (4)

Differentiate V in t to get ΨᵀΔ−2t V_C:T. Gaussian integration by
parts on Y gives Ψ_x F_Y:CAᵀ + t V_mm:T in expectation for the first
term, proving (4). This is an identity provided values and derivatives
exist throughout the interpolation. An old belief paired with a new
place can be off the attainable set. Equation (1) does not require
this extension.

The mixed term in (4) has either sign. It accounts for the fact that
the same row both changes the place and tells about the body. Only the
D term is necessarily nonnegative. When the only question is the worth
of an extra record beyond a visible linear landing, first condition the
joint Gaussian on that landing. Apply the fixed-place version to the
remaining record. Its covariance removed is now conditional and is zero
if the place already reveals everything the record could teach.

The directional act derivative, for R independent of the act, is

    Q_dot = E[ r_dot + V_xᵀ F_dot
              + (r_Y+F_Yᵀ V_x)ᵀ(b_dot+A_dot M)
              + (Ψ_x F_Y):(P A_dotᵀ) + ½ D_V:T_dot ].               (5)

All next functions here are at the actual posterior. The first two
dots on the right hold Y fixed. One proof couples the row along the
act change by e_dot=A_dot G e. Its covariance derivative equals S_dot,
so this preserves the required Gaussian marginals. Then

    Y_dot=b_dot+A_dot M,     M_dot=P A_dotᵀ S⁻¹ e,
    T_dot=P A_dotᵀ Gᵀ + G A_dot P.

Before integration by parts the last two terms of (5) are simply
ΨᵀM_dot−V_C:T_dot. This first-derivative version can also be used for
dominated directional derivatives along the coupling. At rank changes
continuity itself can fail. For instance Y=aθ with no noise discloses
θ for every a≠0 and nothing at a=0.

## 4. The part that reaches the later self

For a fixed present act, then at a smooth interior best act a*,

    D_Q = E[Bᵀ D_next B],
    D_V = Q_ma D_m a* + E[Bᵀ D_next B].                              (6)

The first term on the second line is Q_ma(−Q_aa)⁻¹ Q_am when −Q_aa
is positive definite. A stable box face uses the inverse restricted to
its free coordinates. The derivative of the actual best response in
(6) eliminates the explicit inverse. A lagging actor's derivative has
no such identity.

For the first line differentiate the row density p(y) at fixed y. The
identities are p_mm=2p_C, M_m=B, M_mm=0,

    M_C[H]=B H Aᵀ S⁻¹ e,       P_C[H]=B H Bᵀ .

The cross terms involving p_m times M_m cancel those involving M_C in
the derivatives of p(y)V(F,M,P). The surviving terms are the first
line of (6). The second line follows by differentiating V_m=Q_m and
using V_C=Q_C. In the original query coordinates Ω=C D_V C/2 the fixed
act part is just E Ω_next since BC=P. A query direction is carried
through without inverting the remaining covariance.

## 5. Finite changes at switches and limits

For 0≤H≤C define the value gained by a Gaussian refinement, at fixed x,

    Λ_H V = E_η V(x,m+η,C−H) − V(x,m,C),       η ∼ N(0,H).

The expectation denotes the exact law of the supplied information.
The marginal body law is unchanged. Hold any baseline best act a*
fixed for the comparison. Let P be the posterior covariance after the
ordinary row at that act, and P₁ the posterior covariance using C−H
and that same act. Then exactly

    Λ_H V = E_η[(V−Q_{a*})(x,m+η,C−H)]
            + E_Y Λ_{P−P₁} V(next,M,P).                             (7)

Add and subtract the refined value of taking a*. The immediate pay has
the same marginal. Conditional on the ordinary row the refined mean
is Gaussian with mean M and covariance P−P₁ by the law of total
covariance. This proves (7), including singular exact observations.
Unrolling uses the baseline acts and their places. Both contributions
are nonnegative. In particular the differential limit is (6) at
regular points. Fixed history rules give zero refinement value.

At a tie the first term may be of order √‖H‖. For V=max(m,0) at m=0
it is √(H/(2π)). An ordinary point Hessian misses this. Even away from
ties a purely local read need not detect the worth of a finite change.
For |ψ|≤1 compare −ψ²/2 with −ψ²/2+θψ⁴, θ standard normal. The two
optimal values agree on a neighbourhood of mean zero, with all local
derivatives and the same local action bend. Exact disclosure is worth
zero in the first and E(θ−½)₊ in the second.

The identities describe one lifetime objective. They do not turn
off-path values, mixed derivatives or a correct belief into observed
data. They specify which parts must be supplied by form or established
from the tape.
