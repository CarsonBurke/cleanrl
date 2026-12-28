# What a departure past a hidden hinge is worth

A single noise-free hinge gives a strict local optimum at habit, an exact price for crossing it and either direction of error from a Gaussian law matching the whole mean and covariance function. In one example even the best response to the landing agrees under both laws. The error is entirely in deciding whether to go and look.

## The physical choice

Use one scalar command x in [−1,1]. The fixed body's landing is f(x), one instance of a smooth field plus C[w·z−B]₊ with z=(s,x). Take the smooth part zero and w along the command. A known smooth part can be subtracted from the reading. The examples use only the displayed landings, with no hidden sign or slope supplied.

The agent may make one preliminary movement x, paying κx² in travel and seeing its landing. It then chooses one of two routes, ending at f(−1) or f(1). Pay is terminal height less travel. Habit x=0 is free. The preliminary movement is a real movement of the same body. The two routes are the terminal physical options. There is no reward for obtaining a reading.

Let D=f(1)−f(−1), Z=f(x), and use [v]₊=max(v,0). Relative to choosing a route without the read, the gross gain is exactly

    G(x)=E([E(D | Z)]₊) − [E D]₊.                                 (1)

Indeed the conditional best height is the conditional mean left height plus the positive part of the conditional contrast. Thus the departure is worth G(x)−κx². In all examples the field vanishes on the whole interval [−b,b] with b>0. For κ>0 even the exact best-continuation value falls strictly on moving away from zero within that interval.

The matching Gaussian process has mean E f(x) and covariance Cov(f(x),f(y)) for *every* pair x,y. Such a process exists since those covariances are positive semidefinite. In these examples it can be taken continuous by the bounded second moment of the common Lipschitz constant and the Gaussian fourth moment bound. Its conditional mean contrast has normal law with mean E D and standard deviation

    v(x)=|Cov(D,Z)|/√Var Z.

At constant readings put v=0. With φ and Φ the standard normal density and distribution function, its assessed gain is

    Gᴺ(x)=v(x) H(|E D|/v(x)),        H(z)=φ(z)−z Φ(−z),             (2)

with zero gain at v=0. This is direct integration of a normal positive part. In particular at a tie Gᴺ=v/√(2π). Formula (2) concerns the Gaussian's own forecast before acting. Its received gain on the true body may differ from both (1) and (2).

## 1. A unit response, unknown side and unknown threshold

Take a fair sign S independent of B uniform on [b,1], with 0<b<1. Let

    f(x)=[Sx−B]₊,       d=1−b,       r=|x|,       t=(r−b)/d.

Both sides have the same price. For r≤b both gross gains vanish. For b<r≤1 the exact answers are

    G(r)  = d t(2−t)/4,
    Gᴺ(r) = d √t (3−t)/√[6π(8−3t)].                                (3)

To see the first, probe right. A positive height identifies the right side. At zero the whole left side remains possible while the strongest right landings have been excluded, so take left. Relative to always taking left the gain is E[(1−B)1{B<r}]/2. This gives (3). A zero landing can itself change the preferred act.

For the second put L=[r−B]₊ and K=1−B. Direct integration gives

    E L = d t²/2,      E L² = d² t³/3,      E KL = d² t²(3−t)/6.

Here Z=1{S=+1}L and D=SK. Hence

    Var Z=d² t³(8−3t)/48,        Cov(D,Z)=d² t²(3−t)/12.

Substitution in (2) gives the second formula. Near the first possible contact the true value grows linearly in t, the forecast as its square root. The actual read usually says zero. The Gaussian spreads the same second moment over ordinary outcomes.

There is a further difference after the read. The Gaussian's affine conditional mean sends the agent right exactly when Z>E Z=d t²/4. On the true body this gives up the right route for a strip of small positive heights. At this same probe the resulting loss relative to the true rule is

    d [t²(1−t)/8 + t⁴/64].

Indeed replace the upper limit t in (1/2)∫₀ᵗ d(1−u) du by t−t²/4. This calculation uses the continuous Gaussian regression version at Z=0.

**The same result holds with every terminal command in [−1,1] available.** The actual posterior mean is convex as an average of convex hinges, so an endpoint maximizes it. For the Gaussian after a right test, put U=B on right bodies and U=∞ otherwise. On the right, the coefficient Cov(f(x),Z)/Var Z is nonnegative and increasing weakly in x. Indeed for 0≤x<y the increment [y−U]₊−[x−U]₊ and the reading [r−U]₊ are both nonincreasing in U. Their covariance is nonnegative by taking half the mean product of their differences on two independent copies. On the left the covariance is −E f(x) E Z by exclusivity. The prior mean is symmetric and increasing with magnitude. A positive innovation therefore maximizes the conditional mean at +1, and a negative innovation maximizes it at −1. Zero gives a tie.

### The optimal departure and the jump

For later use allow a true gross gain m d t(2−t)/4 with m>0. Here m=1. The exact optimal net gain and break-even charge are

    [m d/4 − mκ/(m+4κd)]₊,         κ* = m d/[4b(2−b)].             (4)

Below κ* the best magnitude is m/(m+4κd). Above κ* it is zero. At equality zero and b(2−b) tie. On the active interval the net is

    m d/4 − m(1−r)²/(4d) − κr².

Completing the square proves the result, since the unconstrained maximum lies above b throughout the profitable range. The global departure starts at a finite distance from habit. A maximizer restricted to any radius at most b stays at zero even when the unrestricted optimum pays strictly.

The Gaussian comparison is also explicit. Write g(t)=Gᴺ(r)/d. Its break-even charge is

    κᴺ = d g(t₀)/(b+d t₀)²,

where t₀=1 if b≥17/20. Otherwise t₀ is the unique root in (0,1) of

    12b − (12b+36d)t + (3b+22d)t² − 3d t³ = 0.                     (5)

For κ below break-even the optimal active t is one when g′(1)≥2κ, otherwise the unique root of g′(t)=2κ(b+dt). At break-even the active maximum and zero tie. For the proof, g is increasing and strictly concave. Up to a positive constant g′ equals (4−4t+t²)/[√t (8−3t)^(3/2)] and its derivative has sign −32+16t. The sign of the derivative of the break-even ratio is that of (b+dt)g′−2dg, strictly decreasing from positive infinity. Clearing positive factors gives (5), whose value at one is 3−20d.

**Overpricing can be unbounded.** As b tends to zero, (5) gives t₀∼b/3. Indeed at b=0 the polynomial is negative on (0,1], and then balancing its first two terms gives the ratio. Substitution yields

    κᴺ ∼ 9/(64√π b^(3/2)),        κ* ∼ 1/(8b).

So a whole interval of travel prices induces costly Gaussian departures when every departure actually loses. This persists with a perfectly matched covariance at all commands.

**Underpricing occurs in the very same family.** For b≥17/20 the Gaussian charge is exactly 2d/√(30π). It is strictly below κ*=d/[4b(2−b)] since b(2−b)≤1 and 8<√(30π). At an intermediate charge a Gaussian agent stays home and receives no evidence about the discrepancy.

## 2. Two different hinge laws with exactly the same covariance function

Keep B uniform on [b,1]. Fix the right side and use a signed response C independent of B with E C=0, E C²=1. Let

    f(x)=C[x−B]₊.

Every such law has zero mean and the same covariance E[[x−B]₊[y−B]₊] at all x,y. The left route is safe at height zero. A leftward test never helps. With m=E|C| and r>b the rightward prices are

    G(r)  = m d t(2−t)/4,
    Gᴺ(r) = d √t (3−t)/√(24π).                                    (6)

The sign of a nonzero reading determines the better route. At a zero reading the residual mean is zero, by independence and centering. Thus G=E([C]₊) E[K 1{B<r}] with E([C]₊)=m/2. For the Gaussian use Cov(D,Z)=E KL and Var Z=E L² from Section 1. Its conditional contrast is a positive multiple of Z. **The two rules therefore choose the same best route at every reading, up to ties.** The error in the price precedes any read. Again all terminal commands in [−1,1] can be allowed. With positive response the right endpoint is best, and with negative response the left endpoint attains zero. For the Gaussian the conditional mean is Z times a nonnegative increasing function of the command because E[[x−B]₊L] increases with x.

The true optimum is (4). The common Gaussian charge is d g(t₀)/(b+dt₀)² with g(t)=√t(3−t)/√(24π). Differentiating as before gives the smaller root of 3b−(3b+9d)t+d t²=0, namely

    t₀=6b/[3b+9d+√((3b+9d)²−12bd)].

Take b=99/100. Since g is increasing,

    d/√(6π) ≤ κᴺ ≤ d/[b²√(6π)].

For the fair response C=±1, κ* exceeds 0.25d while κᴺ is below 0.24d. At κ=0.24d the Gaussian stays home and the true agent departs. Alternatively take

    C=√((1−p)/p) with probability p,
    C=−√(p/(1−p)) otherwise.

All responses are nonzero, the first two moments are unchanged, and m=2√(p(1−p)). At p=1/16 the true κ* is below 0.20d while the common Gaussian charge exceeds it. At κ=0.20d the Gaussian departs and the true agent stays home. As p tends to zero the ratio κᴺ/κ* diverges while the entire Gaussian law stays fixed.

## 3. A positive response with exponentially severe underpricing

Now S is right with probability p in (0,1/2), independently of B uniform on [b,c] where 0<b<c<1. Normalize the active endpoint by taking

    f(x)=[Sx−B]₊/(1−B).

The coefficient is positive and bounded. Exactly one endpoint has height one, the other zero. Put T(r)=Pr(B<r), equal to (r−b)/(c−b) clipped to [0,1]. The better unprobed route is left. Testing right gives gross gain pT(r). Testing left gives [p−(1−p)(1−T(r))]₊, no larger since their unclipped difference is (1−2p)(1−T(r)). Thus

    G_best(r)=pT(r),
    κ* = p/[4b(c−b)] if 2b≤c,       κ* = p/c² if 2b≥c.             (7)

The maximum of T(r)/r² is at min(2b,c). At positive charge the best active magnitude is p/[2κ(c−b)] clipped to [b,c], compared with zero by (7). For zero charge every r≥c works.

For the Gaussian let q be the probability of the tested side, Hᵣ=[r−B]₊/(1−B), A=E Hᵣ and U=E Hᵣ². For r>b put y=min(r,c), l=log((1−b)/(1−y)). Then

    A = [y−b−(1−r)l]/(c−b),
    U = [y−b−2(1−r)l+(1−r)²(1/(1−y)−1/(1−b))]/(c−b).

With σ=2√(p(1−p)) and z=(1−2p)/σ, its price from (2) is

    Gᴺ(r,q)=σ k H(z/k),       k²=(1−q)A²/(U−qA²).                 (8)

Indeed D=2·1{S right}−1, the magnitude of its covariance with the read is 2q(1−q)A and the read variance is qU−q²A². The function k² is decreasing weakly in q by A²≤U. The price increases in k, so the Gaussian also prefers to probe right.

For fixed b,c and p tending to zero the Gaussian break-even charge satisfies

    κᴺ ∼ σ H(z) ∼ σ φ(z)/z².                                      (9)

The true charge is proportional to p. The Gaussian charge is exponentially smaller in 1/p. The full test r=1 gives k=1 and proves the first lower bound. To prove sharpness, k²≤A²/U. On b<r≤1−ε this last ratio is bounded strictly below one uniformly for each ε>0. Indeed it tends to zero at b by A²/U≤T(r) and Hᵣ is nonconstant at every interior r. The ratio is continuous away from b. Also

    H(z)=φ(z) ∫₀^∞ t exp(−zt−t²/2) dt ∼ φ(z)/z²

by the substitution v=zt and dominated convergence. Hence for r≤1−ε the Gaussian price divided by r² is uniformly o(σ H(z)), using r>b for nonzero gain. For larger r it is at most σ H(z)/(1−ε)². Let ε decrease to zero. This proves (9) without a numerical search.

## 4. When does the same departure pay more than once?

For this comparison use the two terminal routes in Section 3. The endpoints sum to one identically. The Gaussian has the same identity almost surely since it matches mean and covariance. An actual landing at either endpoint therefore reveals both heights under either law.

* **Irreversible commitment.** If the chosen route must be used n times before a switch is possible, one preliminary read is worth n times (7) or (8) in gross return. The travel charge is paid once.
* **Immediate feedback.** If the first route landing is seen before the next choice and switching is free, a preliminary read is worth exactly the single-use gain, however many uses remain. From the second use onward both heights are already known either way.

For example take n=⌈1/p⌉ and κ=1/2. In the commitment case the Gaussian stays home for sufficiently small p by (9). A full departure earns at least 1/2 more in true expected return than staying home. With immediate feedback even the true agent stays home for all sufficiently small p by (7). Time left counts only through decisions that can still be changed by this read.

## 5. Why the form of the terminal choice matters

If the last act instead freely guesses a square-integrable scalar target D with squared error, the true gross gain is Var(E[D | Z]). The Gaussian price is Cov(D,Z)²/Var Z. The latter cannot exceed the former by projection onto affine functions of Z. Their difference is exactly the mean squared distance between the true conditional mean and its best affine fit. At a constant Z both gains vanish.

Two physical routes use a positive part in (1). The second moments leave the amount of probability crossing the route boundary undetermined. This is why the examples above allow both mistakes, including a wrong preliminary act despite agreement about how to use every reading.

In the contrast formulation, the Gaussian price uses the jointly Gaussian moment match for the target contrast and the reading. A Gaussian process for the output alone does not imply a Gaussian law for a nonlinear target. Information refers to evidence available before committing to the terminal decision.
