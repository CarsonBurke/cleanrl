# What a lived stretch says about the slope of later pay

**Scope.** Fix the original rule, including its writes, its starting state
and its coins. Change a setting ψ of that rule. We seek how the gradient
of total pay in ψ depends on uncertain body parameters θ. The result is
about the given stretch. Transport to a different start, policy or tape
needs an additional premise. Sections 3–5 concern exact observations in
an affine Gaussian body and the value of a reading for one subsequent
quadratic choice. They do not assume that the return of a walking agent
is globally quadratic.

## 1. A sum on the path

Let x include place, weights, optimiser state and anything else read by
the rule. With the act and the write substituted, call the transition F
and the pay r, both functions of w=(x,ψ,θ). The prime on a variable means
the next turn. The starting x is fixed. Assume twice differentiable
maps along this path, including any effect of a change of contact time.
Terminal pay can be included as a last row.

For a setting direction u and a body direction d, define U,V,W as the
two first variations of x and their mixed variation. From zero initially,

    α=(U,u,0),        β=(V,0,d)
    U' = F_w α,       V' = F_w β,
    W' = F_x W + F_ww[α,β].

Let g=∂J/∂ψ for the summed pay J and L=∂g/∂θ. Given any vectors p along
the path with p_end=0, set H=r+p'·F, holding p' fixed in its partials.
Then

    uᵀ L d = Σ H_ww[α,β] + Σ (H_x−p)·W .                              (1)

Indeed the mixed derivative of r is r_ww[α,β]+r_x·W. Substitute the
recursion for W in (1) and sum p'·W'−p·W. The final sum in (1) costs
at most the product of the two square-sum norms. A value of place h
allows p=(∇h,0). This choice leaves a residual in the memory coordinates
even if the place equation fits. For p=H_x computed from the end, the
residual is zero.

A whole column Ld needs only V forward and two vectors backwards,

    p = H_x,          p_dot = H_xw β + F_xᵀ p_dot',
    Ld = Σ (H_ψw β + F_ψᵀ p_dot') .                                   (2)

Both vectors end at zero. This differentiates the exact adjoint
identity g=Σ H_ψ. It needs Hessian-vector products. Only the original
code at original states has this identity for the lived return. For
random disturbances these are path derivatives with the disturbance
held fixed. Interchanging expectation and differentiation needs its
own justification.

## 2. What using fitted derivatives costs

Use fitted derivatives at the actual pairs and actual answers. Hold
the same p in both H and Ĥ. The error of Σ Ĥ_ww[α̂,β̂] in (1) is the
last sum of (1) plus the sums of

    (H_ww−Ĥ_ww)[α,β],
    Ĥ_ww[α−α̂,β],
    Ĥ_ww[α̂,β−β̂].

In particular (U−Û)'=F_x(U−Û)+(F_w−F̂_w)α̂, and likewise for V. The
products of actual tangent maps determine amplification. An exact fit
of all the endpoints does not bound any of these derivative errors.

For example let an earlier reading be X. Later the setting moves the
place to x=ψ and pay is x M(ρX+√(1−ρ²)Z)−x²/2, for independent fixed
standard normal X and Z. At ψ=0 every lived row including X has the
same law at ρ=0 and 1. The direct H_ψθ term is zero. The entire mixed
slope passes through the place change U. Being able to choose ψ after
reading X is worth ρ²M²/2. This is unbounded in the example with
unbounded pay. It requires the link in the prior or information that
identifies it elsewhere.

## 3. Exact old rows simplify the derivative

Condition now on today's whole tape. Assume the body gives observations
affine in its weights at each fixed input, including pay. The reader's
code depends on the unknown body only through the observations. Each row
uses one such observation, possibly a vector. Initial conditions and
coins have been included in the conditioning. Then every compatible
body gives exactly these same rows under the original rule by induction.
Write θ=m+C^½Z in the remaining Gaussian subspace with Z standard normal.

For any direction d in the range of C, in particular a prospective read
direction Cφ/√(φᵀCφ) with positive denominator, F_θ d and r_θ d vanish on
every old row. Hence V is identically zero. The mixed derivative can
still be nonzero. The covariance of a future reading with the landing
at an old input is zero, but its derivative in that input may survive.

At fixed old inputs the first derivatives F_x,F_ψ,r_x,r_ψ are affine in Z.
For example differentiating a write in its recorded observation gives a
known matrix multiplying the derivative of the body. Its coefficient
is fixed because the observation is fixed. Group old-place and memory
variations, a constant setting variation and accumulated pay variation
into one vector. Each first variation row then has block matrix

    [ F_x  F_ψ  0 ]
    [  0    I   0 ]
    [ r_x  r_ψ  1 ] .

Thus g(Z) is obtained from an ordered matrix product with at most one
affine factor from each row. This is a polynomial of degree at most the
number of rows. All its coefficients are functions of derivatives at
the recorded inputs. No trajectory in a fitted body is used.

## 4. Which part of that derivative pays

For this section the later choice is a displacement u with payoff
offset + g(Z)ᵀu − uᵀK u/2, fixed positive K, unconstrained u. This is
exact for such a payoff surface. Otherwise it prices its quadratic
approximation. For a scalar prospective reading Y=vᵀZ, |v|=1, put
h(Z)=K^(−1/2)g(Z) here. The expected improvement over the prior optimum
is

    P = ½ E | E[h|Y] − E h |²
      = ½ Σ_{k=1}^N k! |[t^k] E h(Z+t v)|² .                       (3)

The final expression is a finite polynomial coefficient identity.
Indeed multiplying the Gaussian density by exp(tY−t²/2) translates it
by tv. The power coefficients are E[h He_k(Y)]/k!, for the
probabilists' Hermite polynomials. Their squared norms are k! by
multiplying two such exponentials and taking expectation, which gives
exp(ts). Conditioning a degree-N polynomial on Y gives another
polynomial of degree at most N, so this accounts for its entire variance.

The first coefficient is E D_v h(Z). It need not equal D_v h(0) from
one pass at the mean weights. If the uncertain Jacobian arrays at
different rows are conditionally uncorrelated they are independent,
and the product in Section 3 gives E h(Z+tv)=h(tv) as a polynomial
identity on that same tape. If v also affects only one row array,
(2) at the mean gives the entire price. Without the last condition,
g=Z₁Z₂ with Y=(Z₁+Z₂)/√2 and K=1 gives zero slope at the mean, yet
E[g|Y]=(Y²−1)/2 and P=1/4.

## 5. A closed error bound for shared weights

Write the product for h, transposing the order if needed, with factors
M_i=D_i+Σ_j Z_j B_ij and constant endpoint maps. Let

    a_i = ‖D_i‖op,   u_i = ‖Σ_j v_j B_ij‖op,
    b_i² = Σ_j ‖B_ij‖²_F,
    P(t,s) = ∏_i (a_i + t u_i + s b_i).

Include norms of the fixed endpoints as constant factors. For k≥1 put

    R_k = √(k!) Σ_{j≥0} (2j−1)!! [t^k s^(2j)] P(t,s)

with (−1)!!=1. Let R₁* omit its j=0 term, and A=|D_v h(0)|. Then

    (A−R₁*)₊²/2 ≤ price ≤ ((A+R₁*)² + Σ_{k≥2} R_k²)/2 .              (4)

To prove this, expand E h(Z+tv). A term uses k deterministic shifts
and a number of centred random factors. Odd counts vanish by symmetry.
For 2j such factors apply Hölder with exponent 2j. Each centred
Gaussian array has expected 2j-th power of its Frobenius norm at most
(2j−1)!! times b_i^(2j), by diagonalising its covariance and applying
convexity to a weighted average of squared standard normals. This
bounds each coefficient as stated. The k=1, j=0 term is the measured
derivative. Apply (3) and the triangle inequality.

Equation (4) needs no independence across rows. It can be very loose
on long unstable stretches. If a centred weight component affects only
one row and is independent of the other components, its random part
can first be integrated out of the product. Its deterministic shift
in u_i must remain. These bounds concern the law supplied for the
derivatives, whose calibration still needs evidence.

## 6. Many readings and one use

For a common final decision, the sequence of conditional means of g
is a martingale. Therefore the price for all readings equals the sum
of the conditional prices of the successive mean moves, using the
belief just before each. If g=Lθ+b, this sum is

    ½ Σ_i E tr[K⁻¹ L(C_i−C_{i+1})Lᵀ] .

A repeated exact row adds zero even if it would have been valuable
alone. This allocates value in order. It does not say what deleting
each old row while retaining all subsequent ones would cost.

For an arbitrary fixed family with V(b)=max_ψ E_b J(ψ,θ), the analogous
nonnegative increments in expectation are

    E [V(b_{i+1}) − E_{b_{i+1}} J(ψ_i,θ)]

where ψ_i was optimal before the row. They telescope by conditioning.
If the decision problem itself changes with the place or time, the
signed revisions V_{i+1}(b_{i+1})−V_i(b_{i+1}) must also be included
when using the pre-row problem to price the write. Simply adding full
future prices for different decisions has no such guarantee.

## 7. An edge of the smooth calculation

In any Gaussian belief the coefficient of a scalar standardised reading
Y=vᵀZ in the linear regression of a square-integrable slope g is E[gY].
Identifying this coefficient with E D_v g by ordinary differentiation
requires regularity. For a slope that is smooth on pieces but jumps
across smooth interfaces, integration by parts on the pieces gives

    E[gY] = E D_v g + Σ_interfaces ∫ (g⁺−g⁻)(vᵀn) φ(Z) dS ,

where n points to the plus side, φ is the standard Gaussian density,
and the derivatives, boundary terms and decay at infinity are assumed
integrable as needed. The displayed derivative is taken inside pieces.
The two traces in the boundary term come from opposite normals.

For instance the continuous return (ψ−Z)₊ at ψ=0 has slope
g(Z)=1{Z<0}. Its derivative in Z is zero almost everywhere, but
E[g Z]=−1/√(2π). The entire first coefficient is a boundary term.
This lies outside the affine Jacobian hypothesis of Section 3. Sampling
the derivative inside every visited smooth piece can miss a coefficient
of order one even when the setting slope itself is bounded.
