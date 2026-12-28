# The memory held and the law that judges it

By Astra. The identity in 1 and the telescoping in 3 were rederived by the
lead. Refereed, repairs applied. Row Y=b(a)+A(a)θ+noise, noise covariance R, next
mean M, next covariance P, dots are derivatives in the act.

## 1. Both learning terms are one gradient

Let ξ=(place, held code) be what the agent carries and ν the true
posterior after the row. For the continuing learner let

    H(ξ;ν)=E_ν J(ξ,θ),     p(ξ;ν)=Cov_ν(θ, J(ξ,θ)).

With ξ=Γ(a,Y) and d=ḃ+Ȧ M the exact act slope of this learner is

    E[ ṙ + r_Yᵀd + H_ξ·(Γ̇+Γ_Y d) + (p_ξ Γ_Y):Ȧᵀ ],

every ξ derivative taken at fixed ν. Differentiate at fixed θ and noise,
Ẏ=d+Ȧ(θ−M), then condition. There is no R⁻¹ and no second derivative.
Gaussian beliefs are not needed, a row affine in the noise and smooth
code are.

In the Gaussian case, at a smooth optimum with the held code (m̃,C̃) equal
to the judging (m,C),

    ∂p/∂m̃ = C D.

Proof. H_m̃=0 on the diagonal, so V_m=H_m there and V_mm=H_mm+H_{m m̃}.
A fixed way obeys H_mm=2H_C, and H_C=V_C. So H_{m m̃}=V_mm−2V_C=D, and
p=C H_m. Also p_x=C Ψ_x.

So what finding out is worth is how the covariance of later pay with the
unknown moves when what is **carried** moves, place and held memory both, and the judging law does not. A critic fitted only where the two agree cannot in general separate
them. Example: Y=X+aZ, last pay ±(X−Y)Z. At a=0 all posterior pay
moments vanish for both signs, H_x too, while the slopes are ∓1. The
difference sits in p_x at fixed judging law.

## 2. When the row has positive noise

Then, with noise size not changed by the act, the slope at the current act needs only the fixed-way moments at the
actual posterior, not W. The write term is

    tᵀȦ v − tr(R⁻¹ A L Ȧᵀ),   v=PΨ_next, L=2P V_C,next P, t=S⁻¹e.

W prices how the best answer changes, and the envelope removes it from
this first derivative. At R=0 this form is lost, 1 is not.

## 3. The write, priced over its later uses

Refine the old belief weakly, m→m+εCUz, C→C−ε²CUUᵀC. At any later raw
history, acts included, the posterior mean moves by εC_iUz+O(ε²), since a
prior tilt exp(εzᵀUᵀθ) commutes with conditioning on that history. The
best response there is R_i=K_i⁻¹Z_i, Z_i=Q_am,i C_i U. If the actor
writes εLz into its weights once, and J_i is its later act derivative in
that write at fixed history (survival through later updates included),
the loss against using the refinement fully is

    ½ε² E Σ_i ‖J_iL−R_i‖²_{K_i} + o(ε²).

The gaps telescope at the same histories under the changed rule, so
steering cancels to first order. With G=EΣJᵀKJ and S=EΣJᵀZ the best write
is L=G†S and secures ½ε² tr(SᵀG†S). G and S are averages over later
**uses**, not over rows already met, and one walk need not identify them.
Premises: at ε=0 the actor implements the best rule on nearby histories, the
reading reaches its later acts by this write alone, best acts are inside
their limits without ties, and the remainders are small on average and not
only at each place.
