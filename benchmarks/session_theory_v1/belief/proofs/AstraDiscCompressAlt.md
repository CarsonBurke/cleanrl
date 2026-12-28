# Two upper rows suffice on the uniform disc

**By hand.** On the body of [AstraFiniteRead.md](AstraFiniteRead.md), a learner can keep just two upper endpoints and their commands, regardless of elapsed life. No sample splitting, epochs, added excitation or fitted terrain are required. Put d=1−w₀. After n completed rows the squared coefficient error satisfies

    E ‖ŵₙ−w‖∞² ≤ C d²/(n+1)².                                               (1)

This holds both for a simple version accepting |a|≥1/64 and for the same update taking every nonzero command. The second statement needs extra work because two retained commands can be arbitrarily close. The constant is uniform in the admissible transfer law. In particular a nearly perfect transfer helps. At d=0 the answer is exact from the start. Section 4 of the companion note converts (1) to bounded expected lifetime excess cost against its controller told w. These bounds establish a rate and give a pathwise comparison certificate. They do not predict a particular finite-sample factor over another implementation.

## The actual update

Use the actor and one-step coefficient recursion of §§4–5 of the companion note. The newest completed row i at decision i+2 supplies

    U = xᵢ₊₂−αxᵢ₊₁−aᵢ₊₁−s zᵢ₊₁,
    Rᵢ = zᵢ U + √[(1−zᵢ²)(1−U²)],             p(aᵢ)=w₀+w₁aᵢ ≤ Rᵢ.

Store (A,R₊), (−B,R₋), initially (1,1), (−1,1). The two initial inequalities are part of the parameter domain. Always A,B>0. The raw intersection is

    I = (B R₊ + A R₋)/(A+B),                 S = (R₊−R₋)/(A+B).

On an accepted row replace the stored row of the same sign exactly when Rᵢ < I+aᵢS. Recompute I,S. The controller reads

    ŵ₀=I,            ŵ₁=clip(S,−min(I,1−I),min(I,1−I)).

Use the raw S for future violation tests. Clipping is only for the controller. Exactly zero commands can be skipped. The first command can be deterministic and all later ones have a density. The narrower version simply skips |a|<1/64. Neither version directs the actor to enter any window.

For the proof suppose d>0. Normalize

    e=(I−w₀)/d,          Δ=(S−w₁)/d,          ηᵢ=(Rᵢ−p(aᵢ))/d.

The two retained slacks are e+AΔ and e−BΔ. They are nonnegative, so their weighted average e is nonnegative. Also I≤1 and e≤1. A positive replacement decreases Δ, with intercept drop B times the decrease. A negative replacement increases Δ, with intercept drop A times the increase. This follows by holding the opposite equality fixed. In particular e is nonincreasing. Immediately after any accepted row, including one that did not replace anything,

    e + aᵢ Δ ≤ ηᵢ.                                                           (2)

All these assertions hold for the initial virtual rows. The output error divided by d is at most min(2,max(e,|Δ|)). Indeed |w₁|≤w₀≤I and |w₁|≤1−w₀, so clipping excludes the true slope by at most I−w₀. Both the clipped and true slopes have magnitude at most d. If d=0 then w=(1,0), every Rᵢ=1 and the initialization remains exact.

## How often a real upper edge is tight

Let ℱᵢ contain the fixed-at-birth terrain through Wᵢ and earlier history. The command aᵢ is fixed given ℱᵢ and Wᵢ₊₁ is independent and uniform on the unit disc. With p=p(aᵢ)<1,

    X=(zᵢ+U)/√[2(1+p)],                 Y=(zᵢ−U)/√[2(1−p)]

are uniform on the unit disc by an orthogonal change of coordinates. A candidate q=p+t(1−p), 0<t<1, is feasible precisely when

    (1+p) X²/(1+q) + Y²/(1−t) ≤ 1.

The first coefficient lies between 1/(1+t) and 1. Thus all squared radii up to 1−t are feasible. In the angular sector D=sin²θ−cos²θ>0, the conditional probability of infeasibility is at least

    1−(1−t²)/(1+tD) = t(t+D)/(1+tD) ≥ tD.

Here the squared radius is uniform. The angular average of max(D,0) is 1/π. As the true p belongs to the strip, infeasibility of q means q>Rᵢ. Hence

    t/π ≤ P(Rᵢ−p ≤ t(1−p) | ℱᵢ) ≤ t,                   0≤t≤1.               (3)

The endpoints follow directly or by continuity. At p=1 the slack vanishes identically. For d>0 the actual actor is strictly inside the command interval and p<1. Since (1−|a|)d ≤ 1−p(a) ≤ (1+|a|)d, we have

    P(ηᵢ≤y | ℱᵢ) ≥ y/(2π)                  for 0≤y≤2,
    P(ηᵢ≤y | ℱᵢ) ≤ min(1,y/(1−|aᵢ|))       for y≥0.                         (4)

The use of upper endpoints matters here. At p=1 the lower endpoint 2z²−1 approaches the truth with a different tail.

## The unmodified actor visits both signs

Write uᵢ=xᵢ−s zᵢ₋₁ for i≥1, ℓ=αs=1/16 and lᵢ=jᵢ/Hᵢ. The actual rule is

    aᵢ=−kᵢ[αuᵢ+(ℓ+p̂ᵢ(aᵢ₋₁))zᵢ₋₁]−lᵢ,          1/3≤kᵢ≤4/11.

All coefficients, uᵢ and p̂ᵢ in this formula are fixed given ℱᵢ₋₁. The completed pair i−2 uses Uᵢ₋₁, and reconstruction cancels the newest zᵢ₋₁. Consequently aᵢ given ℱᵢ₋₁ has density bounded by 96/π, since the coefficient of the fresh projection has magnitude at least 1/48 and its density is at most 2/π.

Here are slightly tighter bounds on the offset than those needed in the companion note. In the coefficient recursion let J=B_value−A_value. It starts at zero and its next value is D k≤64/165. With estimates always in the diamond,

    |ν ŵ₁(A_value ℓ−J ŵ₀)| ≤ max(A_value ℓ/8,J/16) ≤ 1/40.

The coefficient b updates to α(1−k)b minus k times this signed term. Hence |b|≤1/90 from initialization, |j|≤1/36 and |l|≤1/100. Conditional on ℱᵢ₋₂, for i≥2,

    uᵢ=(1−kᵢ₋₁)αuᵢ₋₁−lᵢ₋₁ + (e₁+β n(aᵢ₋₂))·Wᵢ₋₁,
    β=(1−kᵢ₋₁)ℓ−kᵢ₋₁ p̂ᵢ₋₁(aᵢ₋₂).

Here e₁ is the first coordinate vector. Since −1/3≤β≤1/24 and n has nonnegative first component, the last vector coefficient has norm between 2/3 and 53/50. Thus |uᵢ|≤|uᵢ₋₁|/6+1.07. From |u₁|≤11/4 we get |uᵢ|≤4/3 for i≥3.

Put c=1/64. At i≥4 the center of uᵢ has magnitude at most 2/9+1/100. A projection of the unit disc at least 4/5 in the desired direction therefore gives uᵢ of that sign and magnitude at least

    (2/3)(4/5)−2/9−1/100 > 1/9+12c.

If zᵢ₋₁ also has that sign, the command has the opposite sign and magnitude ≥c by |jᵢ|/Dᵢ≤1/36. The second sign has conditional probability 1/2. For either σ=±1,

    P(σ aᵢ≥c | ℱᵢ₋₂) ≥ (1/π) ∫_{4/5}¹ √(1−t²) dt ≥ 2/(25π) > 1/40.

The integral bound uses 1+t≥9/5. Combining with (4) gives a useful trial requiring three fresh discs,

    P(σ aᵢ≥c and ηᵢ≤y | ℱᵢ₋₂) ≥ y/(80π),          0≤y≤2.                    (5)

The sign and y may be chosen from ℱᵢ₋₂. A row in (5) will be called a hit. Disjoint trials use indices three apart. No independence of the commands is needed.

## Short proof for two broad windows

Let eₙ,Δₙ denote the intersection after processing rows 0 through n−1 in order. These are ℱₙ-measurable, even though the physical learner receives the last row one turn later. Every retained arm has magnitude ≥c. Hence |Δₙ|≤eₙ/c.

At t≥2 start with E=eₜ. Choose σ with σΔₜ≥0. In trial i=t+2 use y=E/2. A hit has conditional probability at least E/(160π). Write e′,Δ′ for the state after the three rows. If e′>E/2, (2) implies σΔ′≤−(e′−E/2) since |aᵢ|≤1. The motions of the slope have cost at least c(e′−E/2) in intercept. In either case

    e′ ≤ ρ E,          ρ=(1+c/2)/(1+c)=129/130.

Otherwise e cannot increase. With γ=(1−ρ²)/(160π), conditional expectation and Jensen give

    E[eₜ₊₃² | ℱₜ] ≤ eₜ²−γ eₜ³,           mₖ₊₁≤mₖ−γ mₖ^(3/2),

where mₖ=E e² after 2+3k rows. Taking inverse square roots, or stopping at zero, shows mₖ≤(1+γk/2)⁻². Thus for n≥2

    E ‖ŵₙ−w‖∞² ≤ d² min(4, c⁻² (1+γ⌊(n−2)/3⌋/2)⁻²).                      (6)

The constants are conservative. This proves (1) with two retained rows and constant arithmetic.

## Every nonzero command, with the same two stored rows

Only this section needs the upper bound in (4). The actual update contains no window or random choice. We first bound the intercept and then control the possibility that the denominator A+B becomes small.

### Intercept

There are universal C₁,c₁>0 with

    P(eₙ>x) ≤ C₁ exp(−c₁ n x),                  0<x≤1.                     (7)

Start at t≥2 with E=eₜ>0. Take m=⌈4096/E⌉ and consider three consecutive groups of m disjoint trials, at i=t+2+3j for 0≤j<3m. Ask for one hit per group of signs +,−,+ in order, each with η≤E/4. Each group misses conditionally with probability at most exp(−4), by (5). For this proof alone set b₀=10⁻⁸. Exclude any row i from t+2 through t+9m−1 with |aᵢ|≤b₀ and ηᵢ≤E. By the density bound and (4) the conditional probability per row given ℱᵢ₋₁ is at most 128 b₀ E. Thus all three hits occur and no excluded row occurs with conditional probability at least

    1−3 exp(−4)−9·4097·128 b₀ > 1/2.

Unless e has already halved, (2) forces Δ below −E/4, above E/4, then below −E/4 at those hits. Between the first and second hits the negative arm must have been replaced, since only a negative replacement increases Δ. At the second hit, and thereafter as long as Δ>0, the retained negative arm has slack e−BΔ≤E. It was acquired after the first hit, so its magnitude exceeds b₀. Until Δ next crosses zero every downward slope motion therefore costs at least b₀ times that motion in intercept. The crossing occurs by the third hit. The total decrease is at least b₀ E/4. In all cases e contracts by a factor ρ₀=1−b₀/4 or better with conditional probability at least 1/2 in at most 9·4097/E rows.

For clarity, let Tⱼ be the first n≥2 with eₙ≤ρ₀ʲ. While waiting to pass level j+1 after level j, a block of Lⱼ=⌈9·4097 ρ₀^(−j−1)⌉ rows has at least probability 1/2 of success conditional on its start, since e is decreasing. Thus (Tⱼ₊₁−Tⱼ)/Lⱼ is stochastically bounded by a geometric variable on the positive integers with success probability 1/2. Its exponential moment at log(4/3) is at most 2. For k minimal with ρ₀ᵏ≤x, the sum of Lⱼ for j<k is at most C/x by a geometric series. Convexity of the exponential with weights proportional to Lⱼ gives the same moment bound for (Tₖ−2)/ΣLⱼ. Markov's inequality proves (7), with no independence between blocks.

### Slope

The next argument controls a large raw slope even when the two retained arms have nearly the same command. Fix 0<u≤2, 0<x<u/8 and a final stretch of k rows starting at n−k≥2. On eₙ₋ₖ≤x all subsequent e are at most x. Call a row small in this proof if

    |a|≤2x/u,                 η≤3x.

If |Δₙ|>u then one of the following must happen.

1. One sign has no hit with η≤cu/2 on the final stretch.
2. Two distinct small rows occurred, at least one on the final stretch.

To see this, if every state on the stretch has |Δ|>u/2 and the sign never changes, a matching hit contradicts (2). If the sign changes in a single jump with both magnitudes >u/2, the arm opposite the slope before the jump and the new arm opposite the slope afterwards both have magnitude at most 2x/u and slack at most x. They are distinct and the latter is recent.

Otherwise start at a state with |Δ|≤u/2 and stop the first time afterwards that |Δ|>u. Suppose first passage is above u. The upward motions total more than u/2 and have total intercept cost at most x. At some upward motion the retained positive arm must therefore have A≤2x/u. Immediately before that motion |Δ|≤u, so its slack e+AΔ≤3x. The crossing itself introduces a negative arm with B≤x/u and slack ≤x. These two are distinct. The other direction is identical with signs exchanged. All small arms are actual rows since the virtual arms have magnitude one.

Each small-row event at i≥1 has conditional probability at most 512 x²/u given ℱᵢ₋₁, by the density bound and (4). Given ℱᵢ the bound 4x always holds, even at i=0. A row event at i is measurable in ℱᵢ₊₁. Thus a pair i<j with i≥1 and j≥i+2 costs at most (512 x²/u)² in probability. Consecutive rows cost at most (512 x²/u)·4x by conditioning on ℱⱼ. A pair with i=0 has the same latter bound since its later index is at least n−k≥2. There are at most nk pairs with the later row recent and at most 2k exceptional pairs. By (5), (7) and the two alternatives,

    P(‖ŵₙ−w‖∞ > d u)
        ≤ C₁ exp(−c₁(n−k)x) + 2 exp(−cu⌊k/3⌋/(160π))
          + C₂ [n k x⁴/u² + k x³/u].                                      (8)

For r=n u sufficiently large choose x=C₃ log(r)/n and k=⌈C₄ log(r)/u⌉ with fixed constants large enough to make both exponential terms O(r⁻⁴). For all sufficiently large r these choices have x<u/8 and k≤n/2. The last two terms in brackets are O(log⁵(r)/r³) and O(log⁴(r)/(n r²)), respectively. Since r≤2n, both are O(log⁵(r)/r³). The clipped error divided by d is at most 2. Integrating the tail of n‖ŵₙ−w‖∞/d against 2r dr now proves (1) since the integral of log⁵(r)/r² over the large-r tail is finite. The stopping blocks, c, b₀ and k in this section are proof devices only.

## A check against the full polygon from the same tape

An optional second pair gives a directly observable error bound. Store two lower endpoints from the strips, initialized to zero at commands ±1. Maintain their intersection by the same replacement rule with the inequality reversed, using its own raw slope. The intercept L of this pair never decreases and L≤w₀. For every law v compatible with the entire tape,

    L≤v₀≤I,          (I−v₀)/B ≥ S−v₁ ≥ −(I−v₀)/A.

The second inequality follows from the two stored upper rows. Therefore the distance in maximum norm from the clipped upper estimate to every point in the exact all-row polygon is at most (I−L)/min(A,B). This certificate is valid on each realized record, including one collected under another policy. It can be loose, particularly when a retained arm lies near zero. The rate proof uses the actual actor's exposure and requires only the upper pair.
