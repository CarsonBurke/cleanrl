# What an extra row can still teach

**What the calculation requires.** The agent needs the joint conditional covariance of observations and future optimal commands, the costs of wrong commands, and the future uses of each reading. It must also know what part of the response its continuation value already includes.

A row earns the reduction of future decision loss left after the information already available at each use. The formula needs a joint law of the readings and the decisions they change. A deterministic simulator can give a highly uncertain reading today and no innovation whatever on an exact repeat.

## 1. Which quantity belongs in the return?

Condition throughout on the past. A proposed command a yields a vector Y=Y(a). At later use j the unknown wanted command d_j incurs loss ½‖u−d_j‖²_{H_j} at u, with H_j positive definite and known. Commands at the uses are freely chosen, and the places, costs and ordinary readings Z_j available before each use are fixed in common across the comparison. In particular the later commands do not control the readings. Assume one jointly Gaussian law for the potential readings, the targets and the ordinary readings at fixed designs, allowing singular covariance. This covers one fixed Gaussian body with affine observations. The observations can include rewards. These assumptions separate the information effect from any change of the places reached.

With T_j=Cov(d_j,Y | Z_j), S_j=Var(Y | Z_j), the extra expected return from using the row at j is

    I_j(Y | Z_j) = ½ tr(H_j T_j S_j† T_jᵀ).                                   (1)

Indeed the best command is the conditional mean. Its shift on adding Y to Z_j is T_j S_j† (Y−E[Y|Z_j]). Complete the square conditional on both readings, then average. The dagger inverts only on the innovation space. A zero innovation has zero value. Ordinary readings can occur after Y in time. Conditioning first on Z_j compares two information sets at the decision. No future answers enter the covariance formula.

## 2. Intervening observations can erase a price or unlock it

For use j write R_j=½ tr(H_j Cov(d_j)) and let ρ_j be the largest canonical correlation between Y and Z_j conditional on the past. Set it to zero for a zero span. Then

    0 ≤ I_j(Y|Z_j) ≤ ½ tr(H_j Cov(d_j|Z_j)),
    |I_j(Y|Z_j)−I_j(Y)| ≤ ρ_j R_j.                                             (2)

The first follows from the remaining conditional variance. For the second use centered random variables with the covariance inner product. Let U,W be the linear spans of the coordinates of Y,Z_j. The two prices are half the sums of squared projection lengths of the components of H_j^½ d_j, onto (I−P_W)U and U. Diagonalize P_U P_W P_U on U. An orthonormal eigenvector with eigenvalue ρ² has residual of length √(1−ρ²) after removal of W. The normalized residual makes angle with sine ρ to that vector. The planes from different eigenvectors are orthogonal, since their cross inner products before and after projection vanish. On each plane the difference of the two projectors has eigenvalues ±ρ for 0<ρ<1. A coincident direction gives zero and a lost direction gives norm one. This proves (2), sharp by choosing a scalar target along an extreme eigenvector of the projector difference.

If Y=Z_j=d_j is a unit Gaussian with H_j=1, ignoring Z_j prices ½ where nothing remains. If θ,η are independent unit Gaussians, Y=η, Z_j=θ+η, d_j=θ, H_j=1, the price goes from zero to ¼. In particular even its sign relative to another command can change. The error bounds add over uses.

For one slope of precision p>0, a row adding independent precision d>0 and ordinary measurements adding f≥0 before a use, the fraction of the original price retained is

    [1/(p+f)−1/(p+f+d)] / [1/p−1/(p+d)] = p(p+d)/[(p+f)(p+f+d)].                (3)

This aligned case always loses price with f. It need not describe a fixed function's correlated errors.

If an ordinary design is selected only from its preceding ordinary readings and independent randomness, the same on both branches, apply the fixed-design formulas on each realized design and average. Conditional on the recorded ordinary values and selection randomness, the selected Gaussian observation equations give the posterior. Use the canonical correlations at the realized designs. Average the individual covariance reductions T_j S_j† T_jᵀ before taking their scalar trace. Plugging in the averaged T_j and S_j or using the raw correlation with an adaptive transcript can fail. If Y changes which rows or tasks occur, (2) does not bound that extra change.

For m future uses with expected place distribution μ averaged over uses and a proxy ν from old places, the error in replacing Σ_j E I_j(Y) by m E_ν I_x(Y) is exactly m ∫ I_x(Y) d(μ−ν), provided x determines the whole price, including the task, conditional law and metric. Its magnitude is at most m osc_x I_x(Y) TV(μ,ν) when bounded, with TV the supremum event difference. This error is separate from (2). The empirical distribution of old places requires a transport assumption even if all covariance calculations are exact.

## 3. What the continuation already contains

Let q₀(a) be the return accounting for all physical effects and the best later uses of Z_j alone. Then the return with the additional reading is q₀(a)+Σ_j I_j(Y(a)|Z_j). Comparing two acts subtracts both prices, including the information the ordinary act already supplies. If a learnt q already estimates the full return of a specified learning rule, adding the price again does not evaluate that rule.

More precisely, suppose a baseline already uses the landing, with later command E[d_j|Z_j]+L_j (Y−E[Y|Z_j]). Its remaining shortfall to an optimal use of Y is

    ½ tr[H_j (T_j S_j†−L_j) S_j (T_j S_j†−L_j)ᵀ].                             (4)

Here L_j is fixed, or the display is conditional on Z_j if it depends on Z_j. This follows by completing the same square. The gain of that response over ignoring Y is (1) less (4), possibly negative. A place-only value h at the landing can already include a response even if h has no explicit memory input. Neither its input list nor an accurate landing forecast determines that response. A learnt mean score r̂(a)+h(f̂(a)) also needs the separate approximation h(E f) ≈ E h(f).

## 4. A shared write on a deterministic body

Include any uncertain remainder of the physical model in the same joint law over inputs. For scalar slope g with positive posterior variance the Gaussian regression of a scalar Y on g has loading Cov(Y,g)/Var(g) and residual variance

    Var(Y) − Cov(Y,g)²/Var(g).

These quantities depend on the entire tape and the new input. Residuals at different inputs generally remain correlated. If the target also depends on the remainder, include that dependence in Cov(d_j,Y). Treating a fixed miss as fresh noise on each visit would award information on exact repeats.

For a fixed group of uses with a common conditioning history, stack X=(H_j^½ d_j)_j, set K_ab=Cov(Y_a,Y_b), B_a=Cov(Y_a,X), G_ab=B_a B_bᵀ. The a,b denote arbitrary inputs. Then Σ I_j(Y_a)=½ tr(K_aa† G_aa). On receiving c set L_a=K_ac K_cc†. The updated kernels obey

    K⁺_ab = K_ab − L_a K_cb,
    G⁺_ab = G_ab − L_a G_cb − G_ac L_bᵀ + L_a G_cc L_bᵀ.                          (5)

Gaussian conditioning gives B⁺_a=B_a−L_a B_c. Multiplication gives (5). In particular K⁺_cc=0. For varying Z_j the same conditioning must be applied separately to the appropriate uses. Changing the use weights, command response or bend also changes G.

For Y_a=A_a θ, d_j=M_j θ up to known offsets, and current covariance P over θ, the two kernels have middle matrices P and P(Σ M_jᵀH_jM_j)P between A_a and A_bᵀ. A fixed residual can be included in θ, possibly with infinitely many coordinates. These are sufficient statistics for this pricing calculation. Issuing actual commands also needs means and the oriented responses. The formulas do not guarantee a small exact representation for an arbitrary function.

**In what sense necessary?** Given K on a finite collection Y, the prices of all scalar linear readings uᵀY determine G. Twice the price times uᵀKu is uᵀGu, including zero on the null space. Polarization recovers G. For a restricted set of readings the full matrix may be unnecessary. Separate prices alone can lose the ability to update. Take unit Gaussian Y₁,Y₂ of correlation ½ and scalar unit target d with Cov(d,Y₁)=½ and Cov(d,Y₂)=±½. Both laws exist, for example d=(Y₁+Y₂)/3+√(2/3)Z with independent unit Gaussian Z, or d=Y₁−Y₂. Both rows individually earn ⅛ under either law. After Y₁ the price of Y₂ is 1/24 or 3/8.

## 5. A size with no independent noise

Consider a given line of command changes t with current physical cost kt²/2, k>0. Suppose the scalar innovation on that line is U+tV, with U,V centered, s²=Var U, v=Var V, c=Cov(U,V). Put C=Cov(X,U), D=Cov(X,V) with X as in Section 4. The law may consist entirely of fixed weights. For positive denominator twice the price is

    ‖C+tD‖² / (s²+2ct+vt²).                                                       (6)

The derivative of the price at zero for s>0 is (CᵀD−c‖C‖²/s²)/s². Even near a physically stationary act there need not be a symmetric choice. In the symmetric case c=CᵀD=0 and s,v>0, set A=‖D‖²−v‖C‖²/s². The improvement relative to the ordinary command with e=t² is exactly

    J(e) = e [ A/(s²+ve) − k ] / 2.
    e₀ = 0                           if A ≤ ks²,
    e₀ = (s√(A/k)−s²)/v              otherwise.                                 (7)

The negative part in A charges the information diluted by departing. In the first case every e>0 loses. In the second, A s²=k(s²+ve₀)² gives J(e₀)−J(e)=kv(e−e₀)²/[2(s²+ve)]. This also gives monotonicity up to e₀ by differentiation. Restrict to the available length on the line. The result describes a given response law. A direction has been supplied for this calculation. An exact tie between signs remains a tie. For one slope of precision p, m equal uses with bend k, v=1/p, C=0, ‖D‖²=m v²/k, the positive solution reduces to s√m/k−s²p.

If Y(0) is known exactly, s=0. For a scalar innovation Y(t)−E Y(t)=tV+o_L²(t) with v>0, as t→0 through nonzero values the price tends to ‖D‖²/(2v), while an exact repeat earns zero. Divide the innovation by t in (1). Thus a fixed smooth miss can still permit arbitrarily cheap learning of the total directional derivative. If the law is exactly affine and this price is positive, the supremum on a continuous line with quadratic cost can be unattained. No positive size follows in this case. With several outputs, passing to the tangent in the pseudoinverse requires stable rank after rescaling. A component t²θ can reveal θ exactly despite a zero first derivative. A strictly positive size needs an actual tradeoff in the law.

**Scope.** Equations (1)–(7) price an information effect with fixed quadratic uses. Measuring the right joint law, finding its transfer to later decisions, and accounting for steering and the adapting controller remain open for the neural agent. `../bamdp/BamdpAstraLesson.lean` checks the scalar precision ratio in (3), the scalar square loss and both optimality branches in (7). The conditioning and projection arguments are hand proofs.

**From the independent check.** No equation was found wrong. Four things to keep in mind. The s of section 5 is what is still unknown about the habitual reading at the later use, so one s can't stand for uses that will know different things. Size (7) is the size along one line that is given, not a size for each axis, and it is far too large if ordinary rows will teach the same slope anyway. The averaging in section 2 needs costs H_j that the design doesn't choose. The necessity in section 4 is for all linear mixtures of readings. An agent that reads one input at a time needs G_ab for its next update only where K_ab is not zero, but later readings can fill such zeros, so G_ab can be dropped for good only between blocks that stay separate.
