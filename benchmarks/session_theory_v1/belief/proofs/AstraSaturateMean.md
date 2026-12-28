# How an honest estimate finds the size of an informative action

This is a by-hand result for a body that reveals one new direction of a fixed terrain on every move. The action that earns most over the life has a **nonzero minimum magnitude** before the final turn. A controller that takes posterior means of the unknown response parameters learns that magnitude, even if it started by overestimating it. No optimistic selection from the posterior, opening policy or control noise is required.

The distinction between information about a patch and information about the shared law matters. The optimal formula here values learning the next patch. Substituting estimates of the shared law is an approximation. Bounds against an agent told the law also bound the cost of this approximation. For a body with no new hidden patches see [AstraFixedStroke.md](AstraFixedStroke.md).

## 1. Assumptions and statements

At birth there is one sequence of independent uniform unit discs (U_i,V_i), independent of fixed response parameters (w,d). At turn i the observed landing is (a_i+U_i,z_i), where

    r_i = |a_i| ≤ 1,            p_i = w min(r_i/d,1),
    z_i = p_i U_{i+1} + √(1−p_i²) V_{i+1},
    cost_i = (a_i+U_i)² + .1 a_i²,             k = 1.1.

The agent knows these equations, the disc law, and the range

    .8 ≤ w ≤ 1,          0 < b ≤ d ≤ D = .35.

The constant b can be arbitrarily small and fixed. The rate constants below may depend on b. Neither parameter depends on the length of life. The sequence is fixed across actions. An untried command would have projected the same next patch at a different angle.

The size of an action and the choice to get a clearer reading are the same control. From the arrival the agent recovers U_i. It completes the preceding pair (z_{i−1},U_i) and receives the next projection z_i. The latter on its own has the same law at every parameter and every command. In particular before acting at i≥2, the information for estimating (w,d) consists of pairs through i−2, the commands and any initial independent observations. Call this information H_i, omitting the outstanding z_{i−1}. Conditional on H_i and the parameters, z_{i−1} is fresh with density 2√(1−z²)/π on [−1,1]. One may use the same notation with z₀=0 at birth. The feedback rules below choose a sign opposing z_{i−1} and use a fixed tie choice at zero.

All excesses compare expected total cost to the best controller told w,d at birth, facing the same lack of knowledge of the terrain.

* At d=.30, for every w in the range, the informed controller saves more than half the long-run cost of a stationary habit. Every controller maximizing only current pay with the true current prediction loses this skill from any initial cue. Its total expected savings stay bounded.
* With d known, unknown w adds bounded total cost, uniformly including w=1. An interval and one pending row suffice.
* For known w<1 and **any** prior on d, substituting its posterior mean has O_b(log(1+T)) prior-average excess. With both parameters unknown this is O_b((1+E[(1−w)^(−1/2)]) log(1+T)) when the displayed expectation is finite. In particular this covers bounded joint densities. If instead there is mass at w=1, exact equality at a certainly saturated reading identifies that atom. Section 6 gives the corresponding endpoint result.
* For a density on d and fixed w<1 the logarithmic rate is necessary, even for the exact Bayes controller. It is necessary also under a joint density. A positive absolutely continuous component suffices. The proof and exceptions are in [AstraSaturateLower.md](AstraSaturateLower.md).
* A different controller using two scalar bounds, including the implementation that updates its estimate of the next load at the time the cue arrives, attains the logarithmic upper bound for each fixed w<1. It uses the favorable end of the allowed range. It serves as a memory-cost comparison. The posterior-mean controller needs no such choice. Neither proof claims that its plug-in policy is exactly Bayes.

## 2. Known law and the loss of a skill

Write t=p_{i−1}, with t=0 at birth. Conditional on z=z_{i−1}, the current load has mean tz. The mean squared load averaged over z is ν=1/4 whatever t is. Write F_n(t) for the expected saving from n remaining moves relative to nν, just before seeing this z. Then

    F₀(t)=0,
    F_n(t)=E_Z max_{0≤r≤1} [2t|Z|r−kr²+F_{n−1}(w min(r/d,1))],
    F₁(t)=νt²/k.

The formula applies at birth since t=0. Each F_j is increasing. A maximizer is at least t|Z|/k since the current part increases up to that radius. Thus F_j−F₁ is nondecreasing for j≥1. One proof differentiates the convex upper envelope at almost every t, where the slope is 2E |Z|r, and uses absolute continuity. All F_j are Lipschitz with constant ≤2E|Z|=8/(3π).

For n≥2, replacing r<d by d earns at least

    2t|z|(d−r) + (1−r²/d²) [νw²/k−kd²] > 0.

The bracket is uniformly positive since D < .8/(2k). Above d the last term in the maximum is constant. Hence the exact optimum is

    r*=max(d,t|z|/k)       if n≥2,        r*=t|z|/k       if n=1.            (1)

The floor in (1) is forced by the comparison over the entire action interval. It is absent on the last turn. After the first decision every nonfinal command is made with t=w. Its mean saving is

    νw²/k − k E(d−w|Z|/k)₊² ≥ νw²/k − 4k²d³/(3π w).

At d=.30 and w=.8 the lower bound exceeds .128, against .25 total habit cost. The bound rises with w. The terminal and initial transients are bounded independently of T.

The informed one-turn maximizer instead issues t|z|/k. From a positive start set X=log(t/w)≤0. Then X⁺=min(0,X+Y), where Y=log(w|Z|/(kd)) are independent from turn to turn. The integral E log |Z| = −log 2−1/2 follows by substituting z=sin u in the semicircle density, or by differentiating E|Z|^p=Γ((p+1)/2)/(√π Γ(2+p/2)). Thus the threshold is

    d_crit = w exp(−1/2)/(2k).

Above the threshold, E Y<0 and some 0<λ≤2 has E exp(λY)<1. Since capping only lowers t, its λ moment falls geometrically. The expected current saving νt²/k is summable. Convergence to zero holds almost surely as well. At equality the negative reflected walk has the time-reversed distribution of a zero-drift walk's running minimum, up to the initial term. Hence t tends to zero in probability while returning to the cap infinitely often almost surely. Below the threshold the positive-drift walk reaches the cap infinitely often from any positive start. The reversed running minimum then has a finite limit almost surely and the limiting mean saving is positive. At all parameters an exactly zero start stays there under the greedy rule. A positive start need not be maintained by any exogenous input.

## 3. The support of a real reading

A completed pair (z,U) gives the interval [L,R] of feasible p with

    L = Uz − √((1−U²)(1−z²)),     R = Uz + √((1−U²)(1−z²)).

Indeed (z−pU)²≤(1−p²)(1−U²). At p<1 the joint density is 1/(π√(1−p²)) on the ellipse. At p=1 it is singular with U=z. These observations are exact. The posterior uses the density and support where regular, with the singular component handled by ordinary conditional probability.

Two useful endpoint estimates for x>0 follow. The first is uniform on 0≤p≤1, interpreted by certainty at p=1.

    Pr(R−p ≤ x | p) ≥ (1/π) min(1,x/(1−p)).                          (2)
    Pr(p−L ≤ x | p) ≥ c x √(1−p+x)     for .8≤p≤1, 0<x≤p−.8.         (3)

For (2), let X=(z+U)/√(2(1+p)), Y=(z−U)/√(2(1−p)). These coordinates form a uniform disc. For the competing alignment q=p+u(1−p), 0<u<1, membership requires

    [(1+p)/(1+q)] X² + Y²/(1−u) ≤ 1.

The first coefficient is at least 1/(1+u). At angle θ, write j=sin²θ−cos²θ. On j>0 the chance of exclusion over the uniform squared radius is at least u(u+j)/(1+uj) ≥ uj. The angular mean of j₊ is 1/π.

For (3), set p*=p−x, Δ=1−p*. Take U in [1−Δ/8,1−Δ/16], of probability ≥c₀Δ^(3/2). Conditional on U, z is uniform on a chord whose upper end at parameter q is qU+√((1−q²)(1−U²)). The upper end at p exceeds the one at p* by at least x/5 since

    U − (p+p*)√(1−U²)/(√(1−p²)+√(1−p*²)) ≥ 1/5.

For every q≤p* the upper end is no larger, as U>p*. The chord length is at most √2 Δ. Its top x/5 strip therefore gives the claim, including p=1 by degeneracy.

A simple consequence for known d is worth separating. Apply (1) with a w estimate in [.8,1]. Every nonterminal row is saturated, so p=w. Keep the smallest R to date, capped at 1. It overestimates w with mean squared error O((1−w)²/(i+1)²) by (2). On any noninitial nonterminal turn the chosen radius and optimum are projections of two unconstrained quadratic optimizers onto the same [d,1]. The true gap is at most (estimate−w)²/k. To see this, the derivative of the optimized gain as a function of t|z| is 2 max(d,t|z|/k), with Lipschitz constant 2/k. The same estimate holds for the final unconstrained radius. Summing gives bounded excess. Leaving the entire feasible interval and using any point in it also gives summability, by the uniform cap bound in [AstraDiscEdge.md](AstraDiscEdge.md). An exact posterior mean satisfies this interval condition on a set of full prior probability.

## 4. Both parameters unknown, acting on posterior means

Put m_i=E[d|H_i], v_i=E[w|H_i]. Apply (1) substituting m_i for d and

    t̂_i = v_i min(r_{i−1}/m_i,1)

for t. Take t̂₁=0. The likelihood at issue uses the actual commands. It does not reinterpret their history as a sequence of actions from a different rule. There is no selection of a favorable d here.

The radial scores in §2 are uniformly Lipschitz in r with constant ≤2k+2+2E|Z|/b. Also

    |r_i−r*_i| ≤ |d−m_i| + [|w−v_i| + |d−m_i|/b]/k.                         (4)

This uses |min(r/d,1)−min(r/m,1)|≤|d−m|/b. The terminal comparison simply drops the first term. The true one-step gaps sum in expectation to excess against the informed optimum by telescoping the informed value on the actual histories. It suffices to bound the absolute errors in (4).

### What the large cues certify

Use u_i=max(.8, all L from completed rows with r≥D). This variable belongs to the analysis. It is a lower bound for every still possible w. For any b>0, successive cues |Z|≥.75 force

    r_i ≥ [(.8)(.75)/(kD)] min(r_{i−1},D).

The multiplier exceeds 1.55. Since every preceding nonterminal command is at least b, a fixed number of such cues forces r_i≥D. A trial in the proof can use a disjoint block of these cues plus the next disc to expose the completed row. Conditional on everything at the start, the probability of the string is a positive constant depending on b. Conditional on that string, the final command projects a fresh disc with p=w. By (3),

    Pr(w−u_i>x | w,d) ≤ C_b exp(−c_b i x √(1−w+x))
            for 0<x≤w−.8.                                                 (5)

Here and below fixed constants absorb the first and last partial blocks. The blocks are solely to prove the bound. The controller keeps updating on every turn. In particular for w<1,

    E[w−u_i|w,d] ≤ C_b min((i+1)^(−2/3), 1/((i+1)√(1−w))).

On the singular event, a fully saturated command producing U=z identifies w=1 almost surely. When this law is part of the prior, put u_i=1 after that event. The delay to that event at true w=1 has a geometric tail. Since v_i is a conditional mean and v_i≥u_i,

    E |w−v_i| ≤ 2 E(w−u_i).                                                (6)

This last inequality averages over the true prior. The conditional estimate (5) requires no correctness of the prior beyond the action range and exposure condition.

### How the mean corrects an overestimate

For the proof keep a lower bound ℓ_i on every surviving d, initially b. Each completed row with R<u at completion implies it was below saturation in every surviving law. Hence one can increase ℓ to max(ℓ,u r/R). All earlier bounds remain valid. Almost surely ℓ_i≤m_i and ℓ_i≤d. No controller needs to act on ℓ.

Condition for the next estimate on H_i and the true parameters, before seeing the pending z_{i−1}. Write y=(d−m_i)₊, δ=w−u_i. If y>0, the event |z_{i−1}|≤k b makes r=m_i. It has fixed positive probability and leaves the next disc fresh. The actual projection is p=w m_i/d. Now

    2 u_i m_i/(d+m_i) − p
         = w m_i y/[d(d+m_i)] − 2 m_i δ/(d+m_i)
         ≥ λ y − δ,       λ=.8 b/(2D²).

Consequently on δ≤λ y/2, an endpoint R≤p+λ y/4 gives R<u_i and forces

    ℓ_{i+2} ≥ u_i m_i/R ≥ (d+m_i)/2,        d−ℓ_{i+2} ≤ (d−ℓ_i)/2.           (7)

By (2), the conditional probability of this success is at least c_b y, including the cue. The delay is exactly the time to expose U_{i+1}. Restrict to y≥1/T. On each parity of i, at most 1+log₂(1+DT) successes of (7) are possible on any path. Indeed the gap is nonincreasing and is at least y before each such success. This counting needs no independence of overlapping trials. Summing the conditional success probabilities and paying y≤2δ/λ on the complementary large-δ event proves

    Σ E (d−m_i)₊ ≤ C_b [1+log(1+T)+Σ E(w−u_i)].                            (8)

Finally

    E[|d−m_i| | H_i] = 2 E[(d−m_i)₊ | H_i].                               (9)

Equations (4)–(9) prove the stated logarithmic upper bound. There is no assertion of a conditional factor two for each true d. An agent overpaying above the true threshold may collect no evidence that separates smaller thresholds on that path. Its average overpayment is controlled by the learnable undershoots under the same prior.

For clarity, a purely qualitative consistency argument also works. The posterior means converge as bounded martingales. The repeated large cues identify w. Small cues, at which r=m_i, identify p∞=w min(m∞/d,1), for example by averaging 4z_i U_{i+1} over those cues on a fixed parity. The selected martingale differences are bounded, those cues have positive limiting frequency and the conditional means converge. In the limiting information, if p∞<w then d is known. If p∞=w then d≤m∞ almost surely, and m∞ is the conditional mean of d, forcing equality. This does not give the rate by itself.

## 5. The two-number favorable endpoint and any positive initial lower bound

The following variant is included to specify the exact memory cost. Start u=.8, B=1/b. Before a turn put ℓ=max(b,u/B). Play r=max(ℓ,t̂|z|/k) except on the last turn. Either recompute t̂=u min(r_prev/ℓ,1), or keep the prediction u from the time the preceding nonterminal act was issued. The latter works because that rule always acted at or beyond its own ℓ. Use the sign opposing z. On every completion update u=max(u,L) and, **only if r equalled ℓ at issue**, B=min(B,R/r). Thus u≤w, B≥w/d and ℓ≤d by induction. The bounds are monotone. One pending pair and its binding indicator are needed. Real arithmetic is assumed.

The large cue argument (5) applies to both implementations. With the retained prediction, a single |Z|≥.5 suffices for saturation from the second command onwards. On |Z|≤k b a command equals ℓ. Then p=wℓ/d and R/ℓ−w/d=(R−p)/ℓ. By (2), conditional on this cue there is chance at least b x/π to make B−w/d≤x, for 0<x≤1. The cue itself has probability bounded below by a constant times b. Use disjoint pairs of turns for the bound. It follows that E[B_i−w/d]≤C_b/(i+1). Since

    d−ℓ ≤ (d/w)(w−u) + (d²/w)(B−w/d),

the earlier cost proof applies. For the retained prediction the current error |t̂−t| is bounded by w−u_prev+(d−ℓ_prev)/b. This is the version where even very small initial b can grow with the evidence. Constants deteriorate as b goes to zero. At b=0 a rule always issuing zero may be stranded.

## 6. The singular endpoint

Support alone does not treat U=z as proof of p=1. Even a point exactly on the diagonal satisfies an interval of regular models' support constraints. The correct write uses the probability law. For any prior including w=1, exact equality on a saturated row identifies this atom almost surely. On that component the identification time has a geometric tail. If w=1 is known from the outset it needs no test.

With w=1 known, a binding command r=m_i has U=z if and only if m_i≥d almost surely. When m_i<d, (2) has the stronger scale 1−p=(d−m_i)/d. Thus with fixed positive probability on a small cue, R≤p+[b/(2D)](1−p) and (7) holds since p/(1+p)≥b/(2D). The equality case also yields an upper bound d≤m_i. For the posterior mean the proof of summability is simpler than counting successful events. With y=(d−m_i)₊, the conditional expected reduction of d−ℓ_i over two turns is at least c_b y, since a success reduces it by at least y/2. Sum and apply (9) to the conditional prior on this atom. When w=1 is recognized only after several turns, use (9) on the event that recognition has already happened, measurable before the cue. The pre-recognition cost is bounded by its expected duration. This proves O_b(1) expected excess on the atom. For a mixture prior, on the not-yet-recognized event (6) and (9) hold after multiplying by that history-measurable indicator. Equations (5) and (8) cover the regular part, with bounded additional cost from the atom up to recognition.

For the two-number variant set u=1 at recognition. At r=ℓ<d there is conditional probability at least 1/(4π) that R≤p+(1−p)/4. On this event ℓ⁺≥ℓ/R and

    d−ℓ⁺ ≤ d(R−p)/R ≤ (d−ℓ)/(4R).

For a uniform contraction even if b is tiny, use R−p≤[b/(2D)](1−p) instead. This has probability at least b/(2πD) and gives d−ℓ⁺≤(d−ℓ)/2 since R≥p≥b/D. Binding cues occur at a positive rate. Thus the expected radius error decays geometrically after recognition. A nondegenerate law on d has positive unavoidable first-act cost by the uniform slope at the kink at birth. No logarithmic lower bound applies on this singular component.

## 7. Limits

Knowledge of the saturating form, the coefficient range, the shared law across commands, the fully observed first coordinate, the disc likelihood and the payoff all enter the proof. The approach does not estimate an arbitrary value at an unseen physical landing. Formula (1) transports it using the known body family. A habit that never moves has p=0 for every w,d and tests none of these links. A posterior assigning zero probability to every useful alignment need never correct that error. Agreement on rows from rest cannot remedy it.
