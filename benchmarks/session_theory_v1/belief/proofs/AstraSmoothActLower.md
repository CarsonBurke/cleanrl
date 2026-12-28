# A smooth body can hide the better act for exponentially long

**By hand.** One fixed deterministic function gives both regimes below. The prior mean at every command, the exact function at every unit command, the maximum pay and the derivatives of every order at the habit are unchanged across the regimes.

* With no shared readings, the Bayes agent stays exactly at the habit until the available horizon is of order the reciprocal of a spherical cap probability. This is exponential in dimension.
* An arbitrarily small smooth term that exposes d linear coordinates reduces the total cost of learning to order d. Partial sharing gives a calculable intermediate cost. The distinction uses exact real readings.

There are no fresh hidden variables, selected arms or action grid. The only observation is the pay of the command actually used.

## One family

Commands a lie in the unit ball of dimension d ≥ 2. Write u=‖a‖. Draw θ uniformly on the unit sphere once. Let P be a known orthogonal projection of rank r, k=d−r and τ=1/2. Define

    ψ(s) = exp(−(1−s)/(s−τ)) for s>τ,     zero otherwise,
    h(x) = exp(−1/x−1/(τ²−x)) for 0<x<τ², zero otherwise,
    Fθ(a) = M [2ψ(θ·a) − u² + ε h(u²) (Pθ)·a],        0<ε≤1/2,   M>0.

The no-sharing case is P=0. Both cutoffs are infinitely differentiable and flat where they turn on. For each fixed order j, the operator norms of action derivatives on the ball are bounded by C_j M independently of d, P and ε. This follows by the chain rule since the inner linear maps have norm at most one, and the squared norm has bounded first two derivatives and no others. Removing the last term changes the function by at most C_j M ε in each fixed C^j norm.

For 0<x<τ², h(x)≤x. Thus every nonzero command of radius ≤τ pays strictly less than zero for every body. The last term is flat at zero, and for u≥τ it vanishes identically. On [τ,1] one has s−τ≤s/2 and log s ≥ −(1−s)/s, so ψ(s)≤s². It follows that

    Fθ(a) ≤ M (θ·a)²,               Fθ(θ)=M.

Only θ attains the maximum. The small term has zero prior mean. Since E[(θ·a)₊²]=u²/(2d), the prior mean is at most −M(1−1/d)u². Hence the habit is both a strict local maximum on every single body and the unique global maximum of immediate mean pay. Its instantaneous regret to the told agent is exactly M.

Write R★_T for the infimum of expected cumulative loss Σ [M−Fθ(a_t)] over controllers using actual readings. Independent randomization and full memory are allowed. An infimum avoids assuming existence of an optimum when arbitrarily small probes return exact real measurements.

## How much sharing buys

Put z=Pθ, α=‖z‖. For α<τ and k≥1 let

    t_α = √[(τ²−α²)/(1−α²)],
    p(α) = Pr{U₁>t_α},      U uniform on the unit sphere in k dimensions.

Set p(τ)=1/2 and p(α)=1 above τ. Then for all horizons, with absolute positive comparison constants,

    R★_T ≍ M [min(T,d) + E[1{α≤τ} min(T,1/p(α))]].                            (1)

At r=0 use α=0. At r=d use α=1. In between, α² has the Beta(r/2,k/2) distribution, from normalizing independent standard normal coordinates. Thus (1) is an explicit one-dimensional integral for the entire rank and horizon dependence.

**Why this cap?** Even give the controller z at birth. Conditional on z, the hidden component is √(1−α²) U in the orthogonal complement. A large command gives precisely its known baseline unless θ·a>τ, called a hit below. The small-radius readings are all known once z is given. Suppose α<τ. At visible command norm w the highest chance of a hit uses the visible direction of z and all remaining radius in the hidden subspace. Its required hidden alignment is

    (τ−α w) / [√(1−α²) √(1−w²)].

Differentiation minimizes this at w=α/τ, giving t_α. At α=0 the visible part can just be omitted. At α=τ the supremum hit probability is 1/2, approached as w goes to one. At α>τ the direction z/α already gives a hit. In particular, for α<τ,

    p(α) ≤ (1/2) [(1−τ²)/(1−α²)]^((k−1)/2).                                 (2)

For the bound, write U as a normalized standard Gaussian vector. The first coordinate before normalization must exceed t_α/√(1−t_α²) times the norm of the other coordinates. Apply Pr{Z>s}≤exp(−s²/2)/2 for a standard normal Z and s≥0, then integrate the independent squared coordinates.

**Loss before the first hit.** Fix the controller's coins and z. Up to the first hit, all commands agree with the path that receives only the known no-hit responses. The union of the first t caps on that path has conditional probability at most t p(α), regardless of how the commands were chosen. On no hit through t the current pay is nonpositive. For α≤τ, summing at least up to min{T,floor(1/(2p(α)))} gives the second lower bound in (1). Removing the free disclosure of z can only increase loss.

**Loss from the number of directions.** Each reading is a function of a single linear projection of θ. Below radius τ this is θ·Pa. Above it the projection is θ·a. Even revealing the corresponding scalar exactly can only help. After adaptive exact projections the residual direction conditional on the observations is uniform in the remaining orthogonal complement. Extend the queried vectors to a predictable orthonormal frame one direction at a time, supplying an extra arbitrary orthogonal projection if a request was redundant. At step j the expected squared projection, conditional on the earlier ones, equals the remaining squared length divided by d−j+1. Hence the first t directions together explain expected squared length t/d. For a particular t use the first t−1 reading directions and the actual a_t as the last direction. This gives

    E[(θ·a_t)²] ≤ t/d,       t≤d.

The earlier pay bound now implies R★_T ≥ M Σ_{t≤min(T,d)} (1−t/d), at least M min(T,d)/4 for d≥2. Combining the two lower bounds by their maximum proves the lower half of (1).

**Attainment up to constants.** At any nonzero radius strictly below τ, r independent probes along a basis of the visible subspace recover z exactly by subtracting the known squared cost and dividing by the known nonzero coefficient. The case r=0 needs no probes. If α>τ use z/α. Otherwise choose the visible component as above and draw the hidden direction uniformly on its sphere, independently at each actual attempt. For each fixed body this hits with probability p(α) per attempt. At equality use a w sufficiently close to one to give probability at least 1/4. These are ordinary randomized commands on the real body.

On a hit the strictly increasing ψ supplies s=θ·a>τ by inversion. For each hidden basis vector e_i use the nearby command

    (a+η e_i)/(1+η),            0<η<(s−τ)/(1+τ).

It is in the ball and its alignment is at least (s−η)/(1+η)>τ. Reading it therefore recovers θ·e_i exactly. No additional hypotheses need to be tested. Thereafter use θ. Each command costs at most a constant times M relative to the maximum. Truncating at T proves the upper half of (1). This construction bounds the attainable cost. It does not prescribe phases for a Bayes agent.

## When the best Bayes agent never departs

Set r=0 and write p=p(0). For d≥7,

    T ≤ 1/p−1     implies     R★_T=MT,
    T > 1/p+2d−1  implies     R★_T<MT.                                      (3)

Thus the first profitable horizon is 1/p+O(d). The zero act is uniquely optimal along the life in the strict interior of the first range. The better act is present throughout. There is no approximation of belief or limitation of memory in this obstruction.

For a command of radius u, the hit probability is at most p u². To see this let H(t)=Pr(U₁>t) on the d-dimensional sphere, with density f(t) proportional to (1−t²)^((d−3)/2). Integrating s f(s) from t to one gives H(t)≤(1−t²) f(t)/[(d−1)t]. Hence t²H(t) is nonincreasing for t²≥2/(d+1), including t≥τ when d≥7. Apply this at t=τ/u for u>τ.

On the no-hit path let h_j be the probability of a first hit exactly at j and s_j the sum through j. Thus h_j≤p u_j² and s_j≤jp. Divide pay by M. First hitting at j earns at most T−j+1 from then on. No hit through j costs u_j² on that turn. Therefore total expected normalized pay is at most

    Σ_j [h_j (T−j+1) − (1−s_j) u_j²]
       ≤ Σ_j h_j [T−j+1 − (1−s_j)/p]
       ≤ Σ_j h_j [T+1−1/p].

If there is no hit probability at all, every nonzero command costs strictly. This proves the first assertion. Conversely, one unit command hits with probability p. On a miss stay at zero. On a hit use d−1 nearby directions orthogonal to the first, as in the inversion above, and then use θ. Each of the first d commands pays at least −M. The expected normalized return is at least −1+p(T−2d+1), proving the second assertion.

## Typical visibility and average cost differ

When r/d tends to a fraction f, α² has mean r/d and variance 2r(d−r)/(d²(d+2)). Thus a typical body crosses the directly visible threshold at f=τ². This does not yet determine the averaged long-life loss. The hard residual directions can be rare.

For r equal to f d rounded, 0≤f<1 fixed, put c=τ²=1/4 and define

    2L(f) = (1−f) log[4(1−f)/(1−c)] − (2−f) log(2−f).

There is one root f★ in (c,2c/(1+c)). As d grows,

    sup_T R★_T ≍_f M √d exp(d L(f))      for f<f★,
    sup_T R★_T ≍_f M d                   for f≥f★.                          (4)

Full rank obeys the second line directly. The constants are independent of the positive amplitude ε in the noiseless model.

For the proof, for 0≤t≤τ a k-sphere cap probability is bounded below by an absolute constant times (1−t²)^((k−1)/2)/√k. Integrate its density over [t,t+(1−t)/k], using that the density normalizer is of order √k. On this interval the ratio of 1−s² to 1−t² is at least 1−1/k. When t is bounded away from zero the matching upper bound follows from the density integral in (3). Bounded small k can be handled directly.

Writing X=α² and using (1), the expected reciprocal cap term in the unlimited-horizon bound is thus at most C√k times

    (1−c)^(−(k−1)/2) E[(1−X)^((k−1)/2)]
       = (1−c)^(−(k−1)/2) BetaFn(r/2,k−1/2)/BetaFn(r/2,k/2).               (5)

For 0<f<1, the gamma formula and Stirling's estimate give (5) of order exp(d L(f)), with constants depending on f. For f=0 the expectation is one and the same conclusion follows directly. The matching lower comparison applies when f<2c/(1+c). Indeed after multiplication by (1−X)^((k−1)/2) the normalized law is Beta(r/2,k−1/2), concentrating at f/(2−f)<c. On an interval strictly below c containing this point, t_α is bounded away from zero. Finally 2L has derivative log[(2−f)(1−c)/(4(1−f))], increasing in f. Direct substitution gives L(c)>0, L(2c/(1+c))<0 and L(1)=0 by continuity. This proves the stated root property and (4) by comparison with the unavoidable d term. The supremum in T comes from (1) by monotone convergence.

## Which kind of sharing matters?

**One unknown projection is not one known feature.** At P=0 each payoff has only one unknown direction. Yet the covariance of the unit-command payoffs has unbounded rank, for every P in this family. Take any number of distinct unit commands in order on a short arc of a great circle. As functions of θ on this circle their angular bumps are translates, supported on intervals of equal length. A linear combination of the centered bumps vanishing almost surely vanishes everywhere by continuity. Outside all those intervals the constant part must vanish. Moving across the ordered left endpoints then forces each coefficient to vanish in turn. The full unit-command law is exactly the same even for P equal to the identity. The small-radius readings determine whether the common direction can be recovered cheaply.

**Known linear features.** If the pay is instead θ·a−‖a‖²/2 with a centered Gaussian θ of covariance I/d and unrestricted actions, exact readings reveal ordinary projections everywhere. The told optimum is θ. The infimum regret for n=min(T,d) is

    (1/2) Σ_{t=1}^n [1−(t−1)/d].

Each command removes at most one unknown Gaussian dimension, proving the lower bound by conditional squared error. For attainment in the limit add an arbitrarily small nonzero orthogonal component to the known projection of θ, read the new coordinate exactly, and repeat. This comparison has the same strict habit optimum in prior mean. It does not have the common pointwise local maximum of the smooth family.

**Random acts and averaged readouts.** Randomly drawing one actual command from any distribution is covered by the no-hit bound. An oracle returning the exact payoff averaged over a distribution would change the channel. For example on the unit sphere let σ be uniform and take probability density 1+v·a relative to σ, with ‖v‖≤1. Integrating Fθ gives a constant plus

    2M E[U₁ ψ(U₁)] θ·v,

with strictly positive coefficient by symmetry and the support of ψ. Just d such averages would expose the direction, even at P=0. A controller receiving one real landing has no such readout.

## Ordinary curvature bounds at a variable payoff scale

For a dimension-dependent rate under just a Hessian cap, there is also a direct continuous location construction. On the ball of radius R in d dimensions choose θ uniformly in the annulus R/2≤‖θ‖≤R. Use

    Fθ(a) = B [φ(‖a−θ‖²/s²) − ‖a‖²/(2R²)],
    φ(x)=exp(−x/(1−x)) for 0≤x<1 and zero for x≥1,       s<R/4.

The habit is a strict local maximum for every body and the act θ pays at least B/2. The no-hit path has per-command coverage at most p=(s/R)^d/(1−2^(−d)). Every potentially useful command costs at least B/32 against the bare quadratic. For its jth such command the expected cost before any earlier hit is at least (B/32)[1−(j−1)p]. All gains starting at a first hit there, including its bump, are at most B p(T−j+1) in expectation. Summing gives nonpositive expected pay whenever Tp≤1/32, so even full Bayes stays at zero.

The Hessian operator norm is at most C B/s² by direct differentiation. Take s=R T^(−1/d)/128 and B=L s²/C. Then the bound is L, the coverage condition holds, and expected loss is at least a universal constant times

    L R² T^(1−2/d).

This last family may depend on the horizon. The earlier fixed family instead gives a constant payoff gap and exponentially long delay under one fixed prior. Smoothness alone supplies no lower bound on the information shared between separated commands.
