# A noiseless contact with a sharp single value

**By hand.** The action is continuous. An unknown fixed ledge lies at θ uniform on [0,1]. Command a in [0,1] lands safely iff a ≤ θ. Reward is a on a safe landing and −1 after a miss. The next decision has the same action set. There is no reset or sensor noise. The told agent earns θ a turn. Denote by R_n the least prior-mean cumulative loss to that agent.

One Bellman backup of the value below, used at every step, gives

    R_n ≤ R_n(rule) ≤ (3/2) log₂ ln n + O(1),
    R_n ≥ (3/2) log₂ ln n − O(1).

Recomputing the exact one-step improvement over the adapting myopic policy instead costs Θ(log n). The difference survives a perfect belief and exact act optimization. The posterior is just a distribution over the best command itself.

## The actual belief and objective

The posterior is uniform on [l,l+w]. A command outside it is dominated by an endpoint. Write a=l+uw, q=1−u, with u in [0,1]. The failure and success beliefs are [l,l+uw] and [l+uw,l+w], with probabilities u and q. Symbols f,s below refer to these children. Let ℓ=1+Eθ=1+l+w/2, so ℓ_f=1+l+uw/2, ℓ_s=ℓ_f+w/2. Then

    r(l,w,u)=uℓ_f+wq²/2,             ℓ=uℓ_f+qℓ_s,
    (T U)_n=min_u [r+u U_{n−1}(f)+q U_{n−1}(s)].

At zero width the loss is zero. Use zero for products on zero-probability branches. The true loss solves the same recursion with zero terminal value.

Myopic regret is minimized at u=0, since r−w/2=u(1+l−w)+wu². Under that policy there is no learning, so its true adaptive continuation is B_n=nw/2. Its one-step improvement at every state is

    u=(1−(1+l)/(nw))₊/2.

For nw≥4 this lies between 1/4 and 1/2. Each width then falls by a factor between 1/4 and 3/4. Starting at width one, at least order log n such decisions are unavoidable, each costing at least 1/4, and there are at most order log n of them. Once nw<4, the rest costs at most B_n<2 by the policy improvement inequality T B≤B. This proves the claimed Θ(log n).

## The one-value rule

Let s(w)>0 solve s exp s=1/w and put S=s(1/n) for n≥1. The scalar s is a resolution coordinate. Define U₀=0 and

    U_n(l,w)=min{nw/2, ℓ [1+max(0,log₂(S/s(w)))]}.                      (1)

Choose the actual command minimizing the single comparison T U, and repeat after observing the landing. No separate exploration reward or phase enters. The first branch is a feasible cost of sitting still. The other counts how many doublings of resolution a life can still use, weighted by the conditional cost of crossing. This second branch is an analytic upper bound. It is not asserted unique or equal to the finite-horizon optimum.

Here is why the logarithm of resolution occurs. Put s=s(w) and consider, for proof only, u=ws/2=exp(−s)/2. The failure child has s_f=2s exactly. The small chance of a cost of order one must be weighed against the waiting cost of order w a turn. Success raises log s by about u/s. Balancing these scales requires u of order ws. Jointly demanding exact doubling gives s exp s=1/w with this normalization. The upper and lower proofs below certify the coefficient of log₂ ln n independently of the normalization.

### Supersolution

If the first branch of (1) is cheaper, u=0 witnesses T U≤U. Otherwise nw≥2 and s≤S. Use the proof command above. Then u<1/2 and s≤s_s≤s_f=2s. Put z=ln(s_s/s). It satisfies z+s(exp z−1)=−ln(1−u). Since

    b+s(exp b−1) ≤ (1+s)(exp b−1) ≤ exp u−1 ≤ −ln(1−u)
    at b=u/(1+s),

one has z≥u/(1+s). The last inequality follows by differentiating, and the middle one by convexity of exp.

Thus the gain in the uncapped log potential pays the entire current loss,

    uℓ_f log₂(s_f/s)+qℓ_s log₂(s_s/s) ≥ uℓ_f+wq²/2.                    (2)

Indeed ℓ_s≥1+w/2, and it suffices to have s+u≥(1−u)(1+s) ln 2. For completeness replace ln 2 by 0.7. The difference becomes

    f(s)=0.3s−0.7+(1.7+0.7s)exp(−s)/2.

It is convex since f″=(0.3+0.7s)exp(−s)/2. Its tangent at 1 is positive at 0 and 7/3, with values 2.05/exp(1)−0.7 and 1/(15 exp(1)). For s≥7/3 the first two terms already suffice.

The remaining issue is crossing the cap, since a child can have s′>S. For both children,

    U_{n−1}(child) ≤ ℓ_child [1+log₂(S/s′)].                             (3)

This follows immediately for s′≤S by monotonicity of s(1/n). If s′>S put s′=(1+t)S with 0<t≤1. Write L=log₂(2/(1+t)). Then

    L ≥ log₂(S/s) ≥ 1/(1+S),        L ≥ (1−t)/2.

The first inequality uses s′≤2s and ln 2≤ln(nw)=ln(S/s)+S−s≤(1+S)ln(S/s). The last uses −ln(1−z)≥z. Hence

    (1+tS)L=(1−t)L+t(1+S)L ≥ (1−t)²/2+t ≥ 1/2,
    U_{n−1}(child) ≤ nw′/2 = 1/[2(1+t) exp(tS)] ≤ L.

This proves (3). Combining (2), (3) and conditional averaging of ℓ gives T U≤U. Induction bounds the loss of the recomputed minimizing policy by U. Since s(1/n)+ln s(1/n)=ln n, (1) gives the stated leading upper bound.

### Matching lower bound for every learner

Let h=3+ln(1/w), g(w)=log₂(h/3). We show

    E[ℓ_child g(w_child)]−ℓ g(w) ≤ r.                                    (4)

For log increments use ln(1+v)≤ln 2+(v−1)/2 at failure and ln(1+v)≤v at success. Since −q ln q≤u−u²/2 and ℓ_s/ℓ_f≤3/2, the left side minus uℓ_f is at most

    uℓ_f [ln(w/u)−u]/(2h ln 2).

With t=u/w≥u one has t[ln(1/t)−u]≤1/exp(1)−u²≤(1−u)². As ℓ_f≤2≤3 ln 2 this proves (4), including endpoints by continuity.

Telescope (4) from the initial width one. For any policy of expected cost R, the final width W satisfies E W≤2R/n since each earlier cost is at least w/2 and widths decrease. The function g is decreasing convex on (0,1]. Jensen with the final ℓ as weight and ℓ≤2 yields

    R ≥ ℓ₀ log₂[1+max(0,ln(nℓ₀/(4R)))/3],      ℓ₀=3/2.                    (5)

At the optimum substitute the proved upper bound into the right hand side. This gives the claimed lower bound including the coefficient. The companion AstraContactFloor.md strengthens the additive constant with a longer argument.

## Computing the actor

Only a scalar optimization is needed. In fact the expression can be minimized with at most three monotone scalar root solves and one explicit stationary point. Write m=n−1, A=1+l, B=A+w, z=uw, y=w−z. If m=0 take u=0. For m≥1 write g_m(t)=1+log₂(s(1/m)/s(t)). The current comparison multiplied by w is the lower envelope of

    Az+(z²+y²)/2+F(z)+G(y)

where F is mz²/2 or (Az+z²/2)g_m(z), and G is my²/2 or (By−y²/2)g_m(y). Each log term is considered only on t≥1/m, since the linear-cost bound wins below that point. These are algebraic pieces of one value. They do not restrict available commands.

Put d(t)=1/[(1+s(t)) ln 2], k(t)=s(t)/(1+s(t))². Then g_m′=d/t and d′=kd/t. With arguments on d,k suppressed,

    F_log″=g_m(z)+(A+3z/2+(A+z/2)k)d/z,
    G_log″=−g_m(y)+(B−3y/2+(B−y/2)k)d/y.

The latter multiplier is positive as B=A+w and y≤w≤1. With both logs and z<y, concavity of g_m gives g_m(y)−g_m(z)≤(y−z)d(z)/z, absorbed by the A term. With F linear and G log use g_m(y)≤1+log₂(my)≤m for integral m≥1. Thus each piece is strictly convex on its interval. The stationary point for both linear terms is z=(w−A/n)/2 before projection to the interval. Taking the least of the exact piece minima solves the original continuous comparison.

## What this does and does not say

A posterior over the optimal act suffices in this body because the same unknown defines both the payoff boundary and the observation. A generic dynamics problem needs the link between observations and the future decisions they inform. The logarithm of a logarithm is specific to the asymmetric cost of this contact. The result supplies a falsifiable example for a learned value, not an assumption that real contact mechanics are threshold comparisons.
