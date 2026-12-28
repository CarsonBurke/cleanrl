# A read of the value slope from one walk

There is an alternative to propagating a derivative backwards through
all the contacts in a walk. The act equations may already give exactly
the part of the later derivative that an earlier row needs. The test
is a linear equation on derivatives at the lived rows. Its conditioning
can be good even if the derivative of a long trajectory is enormous.
It can also be just as bad.

The result concerns the best value of a **given deterministic body**.
It applies body by body under a belief that fits the lived walk. It does
not turn the slopes of a fitted body into observed facts. It does not
differentiate a simulator trajectory generated at a changed act.

## 1. A system on the lived rows

Let x_{i+1}=F_i(x_i,a_i) be the actual rows, i=0,…,N−1. Take 0<γ≤1.
Let V_i be optimal remaining pay and define

    Q_i(x,a) = r_i(x,a) + γ V_{i+1}(F_i(x,a)),
    ℓ_i(x,a) = V_i(x) − Q_i(x,a).

For the average-pay version use γ=1 and subtract the constant optimal
gain g from each r_i in Q_i. This requires a common g on the region
in question and a differentiable solution of the average-pay equation.
A clock can instead include the actual terminal or reset conditions.

Take column gradients at each recorded pair. Assume all derivatives
used below exist along the given branch. Write

    p_i = ∇V_i(x_i),   c_i = ∂_x r_i,   q_i = ∂_a r_i,
    A_i = ∂_x F_i,     B_i = ∂_a F_i.

Here x and a are separate arguments. Differentiating the definition
of ℓ gives

    p_i = c_i + γ A_i' p_{i+1} + ∂_x ℓ_i,
      0 = q_i + γ B_i' p_{i+1} + ∂_a ℓ_i.                         (1)

The second equation holds at every act. At a true optimum the loss
gradients vanish in x and on the free act coordinates. At a strict
face the normal derivative need not vanish. If only free coordinates
are used, take just those columns in B_i and those entries in q_i and
∂_a ℓ_i. Alternatively retain the full equations and keep the normals.

For a specified state direction h introduce linear multipliers

    z₀=h,      z_{i+1}=A_i z_i+B_i v_i.                            (2)

All v_i are coefficients of equations. They are never issued to the
body. Multiplying the two equations in (1) by γⁱz_i and γⁱv_i, adding
and telescoping proves

    h'p₀ = Σ_i γⁱ [ c_i'z_i + q_i'v_i ] + γᴺ p_N'z_N
          + Σ_i γⁱ [ (∂_x ℓ_i)'z_i + (∂_a ℓ_i)'v_i ].              (3)

With known terminal slope one may use it. In particular it is zero
at a true end with zero terminal pay. For an interior segment the
terminal slope need not be known.

## 2. When the terminal slope can be eliminated

Write Φ_{j:i}=A_{j−1}···A_i, with an empty product the identity.
The exact criterion to have (2) and z_N=0 is

    Φ_{N:0} h ∈ range [ Φ_{N:i+1} B_i ]_{i=0,…,N−1}.                (4)

The right side is the column span of the concatenated blocks.
This follows by expanding (2). One can solve the sparse constraints
(2) with both ends fixed without forming any long product.

This is also necessary for identification of h'p₀ from (1) when its
forcing terms are given, its equations are consistent, the terminal
slope is unrestricted, and no further relations between the p_i are
used. If (4) fails there is a vector y orthogonal to all right-hand
blocks but with y'Φ_{N:0}h nonzero. Add γ^{N−i} Φ_{N:i}' y to p_i
for each i. Both equations are unchanged and h'p₀ moves. Repeated
states with known common slopes, known terminal conditions or a
structural prior can supply additional restrictions. Failure of (4)
does not preclude those.

To read one first-act slope d'∂_a Q₀ = d'q₀ + γ(B₀d)'p₁, start (2)
at row 1 with h=B₀d. The first act itself need not be optimal. The
omitted losses, if any, are those of the later rows.

### Size of errors

For exact A_i,B_i and unweighted Euclidean error of the stacked
forcing terms in (1), the least worst-case amplification of a linear
read exact on the equations and independent of the unknown p_N is

    G(h) = min [ Σ_i γ^{2i} (|z_i|² + |v_i|²) ]^½,                 (5)
           subject to (2) and z_N=0.

Indeed matching the coefficient of every p_i in a linear combination
of (1) gives exactly those constraints. Cauchy gives the upper bound,
and an error parallel to the stacked coefficients attains it. Thus (5)
is just the least-norm solution of a sparse linear system. With a
specified covariance of forcing errors the corresponding squared cost
is the quadratic form of that covariance on the same coefficients.
This is an error calculation for fixed coefficients. If the same
errors select the coefficients, use the pathwise bound or their joint
law. It is not an independent-noise claim about a fitted net.

A scalar A_i=λ>1 need not cost λᴺ. With B₀=1, v₀=−λh kills z₁, and
all remaining coefficients may be zero. If instead only B_{N−1}=1
is nonzero, (4) still holds, yet z_i=λⁱh for i<N and v_{N−1}=−λᴺh.
For γλ>1 the cost is exponential.

If hats denote fitted derivatives used in (2), take any computed
z,v with z₀=h. Put Lhat=Σ γⁱ(ĉ_i'z_i+qhat_i'v_i). The exact error is

    h'p₀ − Lhat = γᴺ p_N'z_N
      + Σ γⁱ [ (c_i−ĉ_i+∂_x ℓ_i)'z_i + (q_i−qhat_i+∂_a ℓ_i)'v_i ]
      + Σ γ^{i+1} p_{i+1}'(A_i z_i+B_i v_i−z_{i+1}).             (6)

In particular the term on the last line involves the true later
slope. A tiny residual in fitted equations alone cannot control it.

## 3. Charging the loss derivatives, including motor limits

Suppose the act value at each place is quadratic in the act with
positive definite bend K(x). Write μ(x) for the box maximiser, D=μ_x,
e=a−μ, and n=∂_a Q(x,μ). Then n is an outward normal at μ and

    ℓ=½e'K e−n'e,      ∂_a ℓ=K e−n.

Use a smooth branch with locally fixed free coordinates. D has zero
rows on the clamped coordinates, n vanishes on the free coordinates.
The exact contribution from the two loss gradients at one row is

    (K e−n)'(v−Dz) + ½ e'K_x[z]e − n_x[z]' e.                     (7)

For a free-coordinate read embed v by zeros on the clamped coordinates.
The n term in the first product then vanishes. With all coordinates
interior the total omitted amount in (3) is bounded in absolute value by

    √(2E) [ Σ γⁱ |v_i−D_i z_i|²_{K_i} ]^½
      + Σ γⁱ ℓ_i ||K_i^−½ K_{i,x}[z_i] K_i^−½||,                 (8)
    E=Σ γⁱ ℓ_i,          |w|²_K=w'K w.

This follows from Cauchy and ½e'Ke≤ℓ. For strict active normals and
multipliers v that vanish on the clamped coordinates, add

    Σ_i γⁱ ℓ_i max_{j active} |(n_{i,x}[z_i])_j / n_{ij}|,

using zero for the empty maximum. This works because
Σ_{j active}|n_j e_j|=−n'e≤ℓ. For unrestricted multipliers also add
|Σ γⁱ n_i'v_i|. Even at an optimal upper limit this term can be
nonzero. A changing active set or a vanishing normal requires direct
control of (7). At a contact or kink take only
derivatives justified on the side being used.

The two useful eliminations need not coincide. Imposing z_N=0 removes
the unknown terminal. Taking v_i=D_i z_i removes the first term in
(7). For the second choice, row by row,

    p_i = c_i + D_i' q_i + γ(A_i+B_i D_i)'p_{i+1} + r_i^D,         (9)
    (r_i^D)'z = ½ e_i' K_{i,x}[z] e_i − n_{i,x}[z]'e_i.

Equation (9) holds even if the act on the row was suboptimal. It is
a statement about the derivative of the **true best response**, not
the derivative of the behaviour that happened to make the row. With
a substitute Dhat, add (D−Dhat)'(q+γB'p_next) to the right side using
Dhat in the two explicit terms. The displayed r^D is unchanged.
Without a bound on D−Dhat even a small gap gives little assurance.
For example at terminal pay −a²/2 a behaviour a=δ+x/δ has gap δ²/2
at x=0, true value slope zero and behaviour pay slope −1.

If ||A_i+B_i D_i||≤ρ and γρ<1, the terminal error in (3) for this
choice is at most (γρ)ᴺ |h| |p_N|. Under the derivative bounds in
(8), the other residual is charged to actual gaps with the propagated
z_i. If K is constant and all optima are interior then r^D vanishes
identically. None of these bounds asserts contraction on HalfCheetah.

## 4. What the law has to supply

For an actual posterior over deterministic bodies fitting the same
tape, (3) is an identity within each body. If (4) holds with common
known A,B and vanishing loss gradients, let l stack the multipliers
γⁱ(z_i,v_i), and C be the joint conditional covariance of the pay
gradients (c_i,q_i). Then Var(h'p₀ | tape)=l'C l. With uncertain
A,B the multipliers themselves can move with the body. Their joint
law with the gradients matters. This is a variance of a derivative,
not an absolute variance of the level. If the value has Hessian norm
bounded along the segment by a random L with finite second moment,
the conditional standard deviation of V(x+h)−V(x) differs from that
of h'p₀ by at most |h|² (E[L² | tape])^½/2.

A true body derivative read requires a premise linking observed rows
to derivatives. If r itself is defined by the same V and ℓ that are
being checked, differentiating that definition merely returns (1).
It gives no second observation. Independent physical restrictions or
a calibrated law on how one-step landings and pay respond are needed.

Finally this proof uses deterministic rows. When the Bellman equation
holds only in conditional expectation, retrospective multipliers can
correlate with the innovations. Take γ=1, next place x+ζa for an
unobserved fresh fair sign ζ, immediate pay −a²/2 and terminal pay
equal to the next place. The true best act is 0 with p₀=1. Even if
a derivative oracle reveals ζ after that row, the sample-based v=−ζ
at h=1 kills z₁ and the immediate read is 0 on every sample.
Neither predictability nor orthogonality to the derivative
innovation holds. One fixed but unknown deterministic body does not
create that particular problem when the identities hold within each
body.

## Referee's notes

- Condition (4) is null controllability of the linearised body along the walk and (5) is its least-energy control; the p_i are the costates. These are standard ideas. What may be new is their use as a read with the loss terms charged.
- With 17 state numbers and 6 act numbers at least three rows are needed for a general h. That is needed and not enough.
- The first term of (8) goes like the square root of the gaps, so for a life far from best it is not small. For the way held in place of the best, −A_p stands in for the loss and its act slope does not vanish, so the act equations no longer remove the end slope for free.
- It is not new evidence. It turns the belief about the body into slopes of V and their widths, and does not grade that belief.
