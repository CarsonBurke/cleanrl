# Learning the saturation threshold

A fixed sequence of iid uniform unit-disc pairs (U_i,V_i) is drawn at birth. The act a_i has magnitude r_i≤1. The observed row gives a_i+U_i and

    z_i=p_i U_{i+1}+√(1−p_i²)V_{i+1},     p_i=w min(r_i/d,1).

The cost is (a_i+U_i)²+0.1a_i². Put C=1.1, d₀=.28, d₁=.35 and w₀=.8, with d∈[d₀,d₁], w∈[w₀,1]. Regret compares expected total cost to a controller told w,d at birth, with the same access to the disc rows. Use z₀=p₀=0. All constants below are independent of lifetime.

For every fixed w<1 and every density of d the sharp order is log T. This remains the order with both unknown under a bounded joint density. At w=1 the order for unknown nondegenerate d is constant. A singular continuous prior is a separate case.

## Converting threshold error to regret

The density of a projection Z of the disc is 2√(1−z²)/π on [−1,1], irrespective of p. In particular E Z²=1/4. Given the preceding projection z with coefficient p, the mean of U is pz. The better sign of a opposes z. Put b=p|z|.

Let S_h(p) be the reduction in expected h-place cost associated with a preceding coefficient p, averaged over its fresh projection, omitting additive constants independent of p. The last-place expression is S₁(p)=p²/(4C). For h≥2 the radial cost at the current decision, up to a constant, is

    F(r)=C r²−2br−S_{h−1}(w min(r/d,1)).

Inductively S′_{h−1}(p)≥p/(2C). For r<d this gives

    F′(r) ≤ −2[w²/(4Cd²)−C]r−2b.

The bracket is positive throughout the stated range. Above d the minimum is at max(d,b/C). Thus the optimal magnitude is that maximum. Averaging the optimized score gives, again up to a constant,

    S_h(p)=E max_{d≤r≤1} [2p|Z|r−C r²],
    S′_h(p)=2E |Z| max(d,p|Z|/C) ≥ p/(2C).

The derivative follows directly on either side of the matching quadratic pieces. This proves the induction. One also has S′_h≤2E|Z|, so all the F are uniformly Lipschitz with constant at most 2C+2+2E|Z|/d₀.

Write R_t for the expected Bellman gap under the told controller's optimal continuation, evaluated at the actual history and decision. Summing R_t gives the regret by telescoping. On a nonterminal turn with |z_prev|≤1/4, either sign incurs a gap at least

    c₋(d−r)₊ + c₊(r−d)₊,
    c₋=w₀²/(4Cd₁)−Cd₁>0,       c₊=2Cd₀−1/2=.116.                (1)

Below d integrate F′ and use d²−r²≥d(d−r). Above d use the right derivative. Choosing a worse sign cannot lower the gap.

## The overlap calculation for w<1

Grant the learner w. Conditional on U=u, z is uniform on

    pu ± q√(1−u²),        q=√(1−p²).

For two coefficients p,p′ shift the wider interval to align centers, then shrink it. The two total variation costs averaged over u are bounded in sum by

    |p−p′|/(π max(q,q′)) + |q−q′|/max(q,q′).

Here E[|U|/√(1−U²)]=2/π. For a common act and thresholds separated by δ, |p−p′|≤wδ/d₀. Consequently one completed pair has total variation at most Kδ with

    K=K(w)=(w/d₀)[1/(π√(1−w²)) + w/(1−w²)].

Before act t≥2 there are t−2 completed pairs of the form (z_i,U_{i+1}), plus the first U₁ and the pending z_{t−1}. To couple the two histories, share the policy coins and U₁. After each determining act, on agreement so far couple the complete next pair by its common density, withholding its U until the corresponding landing. This is a proof of overlap, with no extra information given to the agent. The matched probability through the completed pairs is at least (1−Kδ)₊^(t−2). The pending projection is fresh with common law regardless of the action or threshold. Share it exactly. Write P₀=P(|Z|≤1/4)>0.

Let f be any probability density for d, extended by zero. Put

    A=1/c₋+1/c₊,       J(δ)=∫ min(f(d),f(d+δ)) dd.

At each height x>0 compare d with d+Ax. On matched histories either r≥d+x/c₊ in the first model or r≤d+Ax−x/c₋ in the second. Multiply by the overlapping prior density and integrate over d. The two one-sided tail probabilities, each restricted to the small projection event, therefore sum to at least P₀ J(Ax)(1−KAx)₊^(t−2). Integrating over x gives the expected cost in (1) on the left, hence

    E_f R_t ≥ P₀ ∫₀^∞ J(Ax)(1−KAx)₊^(t−2) dx.

There is no factor two since the directional tail integrals add to the loss. Translation continuity in L¹ gives J(δ)→1. This follows by approximating the density in L¹ by finite step functions. Substitute x=y/(t−2) and use Fatou's inequality. The bound holds uniformly over policies and horizons with t<T, so summing it gives

    liminf E_f Regret_T / log T ≥ P₀ / [A K(w)].                    (2)

A positive absolutely continuous component suffices, with its mass multiplying the constant. For jointly unknown parameters condition on w and grant it to the learner. Integrate the conditional lower bounds using Fatou. In particular any nonzero joint density component in the interior gives a positive constant.

## Matching upper bound with two scalar writes

A completed row with z=z_i, U=U_{i+1} obeys

    p₋ ≤ p_i ≤ p₊,       p₊,p₋ = Uz ± √((1−U²)(1−z²)).

This follows by rearranging (z−p_i U)²≤(1−p_i²)(1−U²). Keep lower bounds v≤w and ℓ≤d, initially w₀,d₀. If w is known initialize v=w. On each completed pair make the following updates,

* If its determining magnitude r≥d₁, replace v by max(v,p₋).
* If p₊<v, replace ℓ by max(ℓ,v r/p₊).

The first update uses guaranteed saturation. In the second the act was unsaturated, so d=wr/p_i≥v r/p₊. The policy below always uses positive acts, so p₊>0.

At act t the estimates use pairs through t−2. Choose the sign opposing z_prev and

    r_t=max(ℓ_t,v_t |z_prev|/C).

The fresh projection is independent of the completed past. The next two estimates justify the rate for every fixed w<1.

**Large projections.** On |z_prev|≥.5, r_t≥d₁. For 0<ε≤w−w₀ put p*=w−ε and D=1−p*. Conditional on this act take U=U_{t+1} in [1−D/8,1−D/16], an interval of probability at least a constant times D^(3/2). Write b_p(U)=pU+√(1−p²)√(1−U²) for the upper edge. Then

    b_w−b_{p*}=ε[U−(w+p*)√(1−U²)/(√(1−w²)+√(1−p*²))] ≥ ε/5.

Indeed U≥.975, √(1−U²)≤√D/2 and √(1−p*²)≥√(1.8D). For p≤p*<U the edge increases in p. The top strip of width ε/5 under b_w therefore excludes every p≤p*. Conditional on U its probability is at least a constant times ε/D, since the whole vertical interval has length at most √2 D and ε≤D. This makes v_{t+2}>w−ε with probability at least c ε√(1−w+ε), for some universal c>0, including the probability of the large cue.

**Small projections.** On |z_prev|≤1/4, r_t=ℓ_t. Suppose v_t≥w−ε and ℓ_t≤d−ε. Compare p=wℓ_t/d to p*=v_t ℓ_t/(d−ε). Then

    p*−p ≥ d₀(w₀−d₁)ε/d₁² > ε,       .64≤p<p*≤v_t.

For U in [−.1,0], the edge derivative in p is U−p√(1−U²)/√(1−p²)≤−.63 for all these p. A top strip of width .63ε under the true edge, intersected with the support, gives p₊<p*. This event has probability at least c′ε including the cue, since the whole conditional interval has length at most 2. The second write then gives ℓ_{t+2}>d−ε.

For clarity concerning dependence, use every other eligible turn in the probability bound. Conditional on completed pairs at such a turn, the pending projection and next pair have the fresh laws used above. By two turns later the update is available. The estimates never decrease. Use the first half of elapsed time for the upper bound on P(w−v_t≥ε) and the second half for the threshold once v is accurate. These halves are solely in the proof. The same rule runs every turn. For universal positive constants c₁,c₂,C₁ this gives

    P(d−ℓ_t≥ε) ≤ C₁[exp(−c₁t ε√(1−w+ε)) + exp(−c₂t ε)].

If ε>w−w₀ the first error is impossible and the second argument still applies. The bound on P(w−v_t≥ε) needs only the first exponential. Thus the expected errors are O(1/(t√(1−w))) for w<1. With w known the second bound alone gives O(1/t) for d.

The previous coefficient obeys w−p_prev≤(d−ℓ_{t−1})/d₀ since r_{t−1}≥ℓ_{t−1}. Thus the radial error against the told optimum is at most

    d−ℓ_t + [w−v_t+(d−ℓ_{t−1})/d₀]/C.

Use the uniform Lipschitz bound and absorb the first and final turns into a constant. The regret is O(log T/√(1−w)) for unknown w<1 and O(log T) for known w<1. The former integrates under any bounded joint density on the specified rectangle.

## The endpoint w=1

Here z_i=U_{i+1} exactly if r_i≥d, almost surely. Otherwise the equality is a line of zero area. Maintain an interval [L_t,H_t] containing d using these delayed comparisons. Let q_t be its midpoint and D_t its width. Choose

    r_t=max(q_t,|z_prev|/C).

On |z_prev|≤1/4 this is a midpoint comparison. The next pair completes by t+2, giving D_{t+2}≤D_t/2 on that event even with an intervening write. Therefore E D_{t+2}≤(1−P₀/2)E D_t. The previous coefficient differs from 1 by at most D_{t−1}/(2d₀). As above, the expected radial errors and gaps are summable, giving bounded regret. The first turn in (1) costs at least min(c₋,c₊) inf_r E|d−r|>0 for any nondegenerate prior. Thus the order is exactly constant. With w initially unknown a single guaranteed saturated first act and the following comparison identify w=1 versus w<1 almost surely at bounded cost.

## Why atomless alone is insufficient

Fix known w<1. Let d=.30+Σ_j B_j a_j where j starts at one, B_j are fair independent bits and a_j=.01·2^(−2^j). This law is atomless. Its support is compact and a first differing bit j implies distance in [a_j/2,2a_j], by the fast decrease of the tail. In the lower-bound writer for d, round the bound upward to the least support point at least as large. This remains a valid lower bound and the small-projection argument is unchanged. Equivalently one may use the nested binary intervals defining the support.

The error d−ℓ_t, when nonzero, has one of these scales. The exponential tail for known w then bounds its cumulative expectation by

    const · Σ_j a_j Σ_{t=1}^T exp(−c t a_j) ≤ const · Σ_j min(1,T a_j)
       = O(log log T).

The same order bounds regret. Thus a claim for every continuous distribution function without an absolute continuity or other thickness condition would be false.
