# Rare strong action derivatives from ordinary network weights

**Scope.** One finite, smooth network represents one noiseless body throughout a life. A common random scale on the input weights and bias of each tanh neuron predicts both a rare strong effect and where it might occur. A steep state dependence learned along familiar actions raises uncertainty about unseen action derivatives nearby, even when their signs remain unknown. This is an exact statement about the weight posterior on an affine input patch. The patch is a condition on what the life observed. It is absent from the model.

## 1. The weight law

Write X=(z,1) with state and action in fixed units. Use M hidden neurons and p outputs,

    f(z) = M^(−1/2) sumⱼ vⱼ tanh(wⱼᵀX).

Adding the current state to the predicted change does not alter the action derivative. Take all the following base variables mutually independent within and across neurons

    vⱼ ∼ N(0,Σ),    Gⱼ ∼ N(0,I),    λⱼ ∼ Gamma(α/2, rate α/2)
    Rⱼ = τ/√λⱼ,    wⱼ = Rⱼ Gⱼ.

Assume Σ positive definite and α,τ>0. This gives ordinary multivariate Student input weights. The bias participates in the same scale. The architecture supplies saturation, finite width, an input metric and a shared magnitude within each incoming weight vector. All regions of sensitivity and their orientations follow from the weights. There is no label for a joint, contact or type of movement.

The results below condition on the hyperparameters unless explicitly integrated over them. Whenever averaging conditional moments over partly identified parameters or a hyperprior, assume those posterior moments exist and are finite. An unknown common scale shared by *all* neurons differs from an independent latent magnitude per neuron. Independent scales per coordinate would also lose the transfer in Section 2 in general.

## 2. An exact one-neuron calculation

Suppose all lived augmented inputs belong to a fixed subspace with orthogonal projector P, rank d. Write Q=I−P. Assume the realized data determine the projected weight p₁=P w₁ and output column v₁ of one neuron up to simultaneous sign. Section 3 supplies sufficient conditions. For a fixed subspace, before learning any point outside it the labels depend on w₁ only through p₁. For the moment take a single neuron and condition on one choice of sign.

The likelihood of p₁ given λ₁ is proportional to λ₁^(d/2) exp(−λ₁ ‖p₁‖²/(2τ²)). Gaussian conditioning and integration give

    λ₁ | p₁ ∼ Gamma((α+d)/2, rate (α+‖p₁‖²/τ²)/2)
    Q w₁ | p₁ ∼ Student with α+d degrees of freedom
                   and scale matrix (ατ²+‖p₁‖²) Q/(α+d).

For α+d>2 set b₁=(ατ²+‖p₁‖²)/(α+d−2). For action perturbations e,e′ augmented with zeros, and X,X′ in the observed subspace, put l(u)=sech²(u). Then

    E[Dₑ f(X) | p₁,v₁] = v₁ l(p₁ᵀX) p₁ᵀe
    Cov[Dₑ f(X),Dₑ′ f(X′) | p₁,v₁]
      = (eᵀQe′) b₁ v₁v₁ᵀ l(p₁ᵀX) l(p₁ᵀX′).                  (1)

Indeed Dₑ f(X)=v₁ l(p₁ᵀX)(p₁ᵀe+(Qw₁)ᵀe), and Var(Qw₁ | p₁)=τ² E[1/λ₁ | p₁] Q=b₁Q. Both moments are unchanged by the sign ambiguity. For M identified neurons sum the conditional means divided by √M and the conditional covariances divided by M. The remaining Q components are independent given the projected parameters and hyperparameters. A mixture over permutations and signs makes no change to these formulas.

At a visible transition p₁ᵀX=0 the unexplained slope variance along a unit direction in Q is proportional to ατ²+‖p₁‖². Far from it the same variance is suppressed by sech⁴(p₁ᵀX). Thus a large revealed input weight predicts a large, spatially concentrated possible action effect. In the unknown direction the sign remains symmetric. At fixed Gaussian scale the factor b₁ is just τ², independent of the evidence about p₁. The shape l still transfers in that case. The extra amplitude transfer is the distinguishing prediction here.

If p₁ is only partly known, the posterior covariance includes both the average of (1) and the covariance of its conditional means. If only α and τ are unknown after identification, average b₁ over their posterior. The conditional means in (1) then stay fixed. In a truly nonlinear, non-affine action policy the augmented input span may already be full. Formula (1) gives no residual direction in that case. The linear span alone does not establish that individual projected weights were identified.

**Limits and an exact new read.** As long as queries stay in the fixed patch, no number of them can distinguish different Qw₁ with the same projected parameters. Even an infinite adaptive tape confined there has that limitation. For a single identified neuron at X with v₁≠0, a new exact landing at X+h e, h≠0, gives

    w₁ᵀe = [atanh(v₁ᵀ f(X+h e)/‖v₁‖²) − p₁ᵀX]/h.

With M neurons and linearly independent known output columns the same recovery uses a left inverse of their matrix on √M f before atanh. This fails for general wide networks. Saturation and division by h can make even the exact inverse ill-conditioned under rounding.

## 3. What exact adaptive rows can identify

Use a fixed affine patch of input dimension k≥1, with nonempty relative interior and augmented span of dimension d=k+1. Suppose the adaptive policy stays on the patch and depends only on past data and independent coins. Conditional on the projected weights and output columns, its transcript law does not depend on the unobserved Q components. This proves the conditioning claim used in (1), including for adaptive stopping. Selecting a convenient patch after inspecting data acquired outside it would need a separate conditioning argument.

**Identification on the patch.** A dense set there determines the function by continuity. In intrinsic patch coordinates it is a sum of tanh of real affine forms with vector coefficients. Almost surely all projected input slopes are nonzero, the output columns are nonzero and the real zero hyperplanes are distinct. In one dimension use distinct zero points. These properties follow from the continuous weight density.

The function determines the projected parameters up to permutation and simultaneous sign. To see this, extend each tanh of a real affine form u to complex inputs. Its poles are the parallel hyperplanes u=iπ(n+1/2) for integers n. Two sums equal on an open real patch agree off their poles, by multiplying through by all cosh denominators and extending the resulting entire identity one variable at a time. No pole hyperplane of a generic neuron is shared by another. Its generic points therefore remain poles of the sum. The real zero plane groups the family, and its imaginary spacing determines the length of the real normal in intrinsic coordinates. The plane itself fixes the offset up to simultaneous sign. The pole residues determine the corresponding signed output column. For equal finite width there is no spare neuron for an alternative decomposition, since every distinct real zero plane needs at least one. The affine form on the patch determines P w uniquely. This establishes the stated identification.

**A finite exact-data condition.** Let D=M(d+p) be the number of projected parameters. For each fixed true body, n>D query inputs whose joint distribution conditional on that body has a density in the n-fold patch suffice almost surely to exclude every competing parameter giving a different function on the patch. The queries may be adapted. This is an identifiability statement with exact real data, with no assertion of efficient or stable recovery.

For the proof, parameterize a competing network by θ in a D-dimensional Euclidean space. At every input where the two networks agree but are different analytic functions on the patch, some discrepancy component has a first nonzero partial derivative of finite order. One derivative of the preceding order vanishes there and has a nonzero derivative in some input coordinate. For the n agreeing rows these n equations have separate nonzero input pivots. For each choice of components and derivative indices, the implicit function theorem puts their common regular set in countably many smooth charts of dimension D+nk−n. There are countably many such choices. Their projections to the nk input coordinates are null since D<n. Cover each chart by countably many bounded pieces with bounded derivative to see the null assertion. The same proof with 2D parameters and n>2D works simultaneously over all pairs. Randomized resets may supply a qualifying subsequence. Successive states from deterministic dynamics generally do not have a joint density in the full product of input spaces. The dense-patch argument does not need that density.

## 4. What one life says about the weight scales

Once all projected parameters have been identified, the part of the likelihood depending on α and τ is exactly proportional to

    productⱼ Γ((α+d)/2) / [Γ(α/2) (πατ²)^(d/2)]
               times (1+‖pⱼ‖²/(ατ²))^(−(α+d)/2)

with both factors inside the product. Equivalently update any proper hyperprior by the product of the d-dimensional Student densities of the recovered projections. Their product is invariant under all the sign and permutation ambiguities. If only part of the function is identified, use conditional expectations of weight likelihood ratios as below. Counting the turns as independent weight realizations would manufacture evidence.

For any two positive hyperparameter choices θ and θ₀ let Z be the prior density ratio on the M full incoming vectors. All laws have strictly positive densities and finite Z almost surely under θ₀. For any common adaptive policy and observed history Hₙ,

    dP_θ(Hₙ)/dP_θ₀(Hₙ) = E_θ₀[Z | Hₙ].                       (2)

This follows by integrating any bounded history statistic first over the realized network and independent policy coins. Thus the evidence ratio is a uniformly integrable martingale converging to E[Z | H_∞], finite and strictly positive almost surely. By Jensen the expected log evidence under θ relative to θ₀ is at most M times the single-weight relative entropy. Both results hold for arbitrary time horizons and designs. No estimator on a fixed-width single life can converge to the correct hyperparameter for every such choice. Even the infinite tape laws are mutually absolutely continuous. An increase in the number of independent weights or bodies is a different asymptotic regime.

For a fixed set of hidden weights, the fast output-column update is exact linear Gaussian conditioning. Write φ(X)=M^(−1/2) tanh(WX), and Φ for the previous rows of these features. With output matrix V and exact labels Y=ΦVᵀ, the mean of Vᵀ is Φ⁺Y and the residual feature projector is I−Φ⁺Φ. A new feature row has predictive covariance Σ times its squared projected norm. Updating appends one vector to the feature span if it is new. For hidden parameters still unknown this conditional Gaussian contribution must be supplemented by the variation of the conditional means across their posterior. A new exact row reweights the hidden law by the conditional density when that density exists. Once a feature row has zero conditional variance there are deterministic constraints. Ratios in (2) remain meaningful even when ordinary Lebesgue densities of long tapes do not exist. A pseudodeterminant Gaussian score alone does not perform inference across differently supported hidden models.

## 5. The actual tail of the action Jacobian

Use the Frobenius norm of J(z)=∂ₐf(z). For one neuron write K for the action components of G, H=GᵀX, σ²=‖X‖² and a for the action coordinates of z. Then

    K = a H/σ² + K₀,    K₀ independent of H
    Cov K₀ = I−aaᵀ/σ²,    H ∼ N(0,σ²).

The bias gives positive residual variance. The density of R is α c_R r^(−α−1) exp(−ατ²/(2r²)), with c_R=(ατ²/2)^(α/2)/Γ(1+α/2). Thus P(R>r) ∼ c_R r^(−α). At any prescribed site, as t grows,

    P(‖J(z)‖>t) ∼ M^((1−α)/2) C(z) t^(−α−1)                 (3)
    C(z) = [α c_R/(α+1)] [1/(√(2π) σ)]
           E[(‖v‖ ‖K₀‖)^(α+1)] ∫ l(u)^(α+1) du,

where integrals over preactivations are over the real line. The same result holds for scalar projections with the respective absolute projected magnitudes. Saturation costs one extra power. A large incoming weight must also have small enough projected preactivation at the prescribed site.

**Proof.** One unnormalized Jacobian is v Kᵀ R l(RH). Replacing K by K₀ discards a term bounded by ‖v‖ ‖a‖ sup |u|l(u)/σ², with Gaussian tails. Write A=‖v‖ ‖K₀‖ and change variables u=rH. The probability of R A l(RH)>t becomes

    E ∫ du ∫ from t/[A l(u)] to infinity
        α c_R r^(−α−2) exp(−ατ²/(2r²)) density_H(u/r) dr.

After multiplication by t^(α+1) the inner integral is dominated by a constant times A^(α+1) l(u)^(α+1). Its limit gives C(z). For a fixed finite sum the probability of two distinct terms of order t is O(t^(−2α−2)). With all but one term below εt/(M−1), the triangle inequality brackets the tail by a single term above (1±ε)t, with the √M normalization included. Take ε to zero. This argument also justifies neglecting the discarded Gaussian term.

**Peak versus prevalence.** For any bounded full-dimensional ball B with nonempty interior a different power governs the largest derivative anywhere in the ball.

    P(sup_B ‖J‖>t) ∼ M^(1−α/2) C_B t^(−α)                   (4)
    C_B = c_R E[(‖v‖ ‖K‖)^α 1{the plane GᵀX=0 meets closure(B)}].

Indeed put δ=inf_B |GᵀX|. The largest norm from one unit is R ‖v‖ ‖K‖ l(Rδ). For δ=0 take the ordinary product tail. For δ>0 this quantity has a finite upper bound at fixed G,v. The inequality P(R>t/[‖v‖ ‖K‖]) ≤ c_R (‖v‖ ‖K‖/t)^α justifies dominated convergence. Use the same large-unit proof in the supremum norm.

For a realized body write F_B(t) for the volume fraction of B with ‖J‖>t. Then

    E[F_B(t) | sup_B ‖J‖>t]
      ∼ [mean over B of C(z)] / [√M C_B t].                 (5)

Integrate (3) on B and divide by (4). The one-unit domination is uniform on compact sets because σ≥1 and the residual covariances are bounded by I. Thus a body with an exceptional peak has on average a shrinking region of exceptional sensitivity. This is a volume statement. An adaptive policy can oversample or undersample such regions.

For 1<α<3 the derivative has finite second moment and infinite fourth moment at a prescribed site. A finite expected squared maximum on B requires α>2. Every realized finite network nevertheless has a finite global derivative bound M^(−1/2) sumⱼ ‖vⱼ‖ ‖wⱼ,action‖. At infinite width with fixed hyperparameters and α>1 the finite-dimensional derivative laws converge to Gaussian by the central limit theorem. The fixed-width tail in (3) is not uniform in M.

## 6. How far an extreme derivative transfers

For distinct fixed inputs let h=(GᵀX,GᵀX′), and K₀ be the residual of K after regression on the pair. Suppose it has at least one nonzero direction, as for the full Jacobian with at least two action coordinates. With p_h the bivariate Gaussian density,

    P(‖J(z)‖>t, ‖J(z′)‖>t)
      ∼ M^(−α/2) [α c_R/(α+2)] p_h(0)
          E[(‖v‖ ‖K₀‖)^(α+2)]
          ∫∫ min(l(u),l(u′))^(α+2) du du′  t^(−α−2).

The same unit must stay in transition at both sites. In the proof of (3) change both variables u=r h₁, u′=r h₂. The regression part of the simultaneous minimum is bounded by a fixed multiple of ‖v‖ times (|u|+|u′|) min(l(u),l(u′)), uniformly bounded apart from ‖v‖. Independent large units cost O(t^(−2α−2)), lower order for α>0. For a scalar derivative precisely in the direction of the difference of the inputs the residual may be zero, so this leading constant can vanish.

At separation b/t with fixed displacement b the joint exceedance instead remains of order t^(−α−1). The upper bound follows from (3). For the lower bound restrict a single R to [t,2t], RH to a fixed small interval, and G to a fixed bounded region with ‖K‖ bounded below. The joint probability of these conditions is of order t^(−α−1), since the residual K₀ at the first input is nondegenerate. The second preactivation differs from the first by (R/t)Gᵀ(b,0), bounded independently of t. A sufficiently large fixed output norm then ensures both derivatives exceed 2t after normalization. The other neurons stay below t in aggregate with probability tending to one. Thus extreme effects transfer locally, with no prescribed neighborhood radius.

## 7. A finite change of action has a different tail

At any site each output projection has a sub-Gaussian tail since conditional on the hidden weights its Gaussian variance is at most the projected variance under Σ. For a fixed nonzero action step h the difference quotient has variance proxy at most four times that bound divided by h². Applying (3) as the far-tail law of that fixed quotient would be wrong.

For any unit action direction e and fixed δ>0, however,

    P(‖f(z+h e)−f(z)‖>δ) = Θ(|h|^(α+1))     as h→0.         (6)

For the upper bound, write U=RH, W=Kᵀe−βH independent of H and β=(aᵀe)/σ². The new preactivation is (1+βh)U+hRW. The change of tanh from U to (1+βh)U is O(|h|) uniformly since sup |u|l(u/2)<∞. Its product with V=‖v‖ has Gaussian tails at a fixed threshold. Conditional on R,V,W, the density of (1+βh)U is bounded by a constant divided by R. Since

    ∫ |tanh(u+s)−tanh(u)| du = 2|s|,

the probability that the remaining term times V exceeds c>0 is at most a constant times |h| V|W|/c, and is zero unless |h| RV|W|≥c. Integrate the upper bound for the R tail and use that V|W| has all moments. This gives O(|h|^(α+1)) after summing the finite units. For the lower bound take one R in [1/|h|,2/|h|], RH in a fixed small interval about zero, W bounded away from zero, and V sufficiently large. The probability is of order |h|^(α+1). The other independent increments tend to zero in probability and cannot cancel this lower bound.

For a fixed finite body the event in (6) is eventually impossible at every site. The population exponent is not the tail index of the top percentages of squared prediction errors in a lived tape. Assess the law by conditional evidence on fresh exact moves and, where available, conditional slope and finite-contrast errors separately. In particular (1) predicts which projected steep transitions should carry larger unseen action uncertainty. A wrong scale association there would directly challenge the shared incoming magnitude. No statement here establishes that these assumptions hold for a given simulator.
