# How many signs fit through one rounded landing?

**By hand.** One body is fixed for life. The d signs θᵢ are fair. All the signs and offsets are mutually independent. Each Uᵢ is uniform on [−ε,ε]. Fix k≥2 and 0≤ε<c=1/(2k). Commands satisfy |a_{ti}|≤1, with zero prehistory. Write

    r_{ti} = product of the latest k commands in coordinate i,
    X_t = Σ_i r_{ti}³ (Uᵢ + θᵢ r_{ti}²).

True pay is X_t−c‖a_t‖². The action cost is known. The only read is X_t rounded to the nearest multiple of δ, with any fixed tie convention. There is no other reward precision. Quantizing pay instead and adding back the known cost gives the same bounds. All cells have width at most δ, with no saturation. The first k−1 sums are zero. T commands permit at most m=(T−k+1)₊ scalar responses that can depend on the body.

Put

    L = log₂(√d/δ),                    q = d/L.

For all sufficiently fine absolute resolutions 0<δ≤δ₀(k), specified below, the number of potentially informative responses needed for exact recovery has order max{1,q}, uniformly in d and δ. More sharply, for fixed k as d grows with L=o(d),

    minimum responses = (1+o(1)) d / log₂(√d/δ).                            (1)

The same leading lower bound holds even allowing o(d) expected sign errors. The upper bound recovers every sign for every allowed nuisance vector and every sequence of rounding errors of magnitude at most δ/2. In particular a fixed fine resolution permits about (log₂ d)/2 signs per scalar response, in the aggregate. This is a capacity statement across a record. It does not say a single scalar by itself reveals that many signs.

The upper bound is a comparison trajectory for the return problem. All its commands and the row identities below are specified algebraically. It requires no selection among possible bodies, trial computations on a model, or search for a good measurement matrix.

## Adaptive converse

Give the analyst U and all independent controller coins. Index the potentially informative responses by j, and let F be the information just before a response, including this extra disclosure. The current weights wᵢ=rᵢ⁵ are determined given F. The unknown part of this landing is w·θ. Let Q be the rounded scalar in units of δ and define

    V = Var(w·θ | F),
    D = E[‖E[θ | F,Q]−E[θ | F]‖² | F].

After the response the variance along w is at most δ²/4 because the cell has width δ. The variance of the mean change along w is at most ‖w‖²D≤dD. Therefore

    V ≤ δ²/4 + dD,                 Σ_j E D_j ≤ d.

The second inequality is orthogonality of successive conditional mean increments, with total squared length bounded by E‖θ‖²=d. It is essential here because the controller may have chosen a direction of large conditional variance.

The rounding error is bounded by δ/2, so Var(Q | F)≤2V/δ²+1/2. Adding a fresh uniform variable on [−1/2,1/2] to Q makes its differential entropy in bits exactly the discrete entropy of Q. This is only an entropy identity. No noise is added to the channel. The normal maximal-entropy inequality and Jensen's inequality now give

    I(θ, transcript | U, coins)
       ≤ (m/2) log₂ [2πe (13/12 + 2d²/(mδ²))].                               (2)

Indeed the added variance is 1/12, and 2V/δ² contributes at most 1/2+2dD/δ². For m=0 the information is zero. The commands give no additional information conditional on the coins and past responses.

For any final sign estimate with expected fraction e₀ of wrong coordinates, at least d[1−h₂(e₀)] bits are required, where h₂ is binary entropy. Given the estimate, the vector of error indicators determines the signs. Bounding its entropy by the sum of the coordinate entropies and using concavity proves the claim. This remains true with the extra disclosure, independent of θ at birth.

For e₀ bounded below 1/2 by a fixed gap, write s=1−h₂(e₀). When 1≤m≤d put x=d/m. Inequality (2) implies

    s x ≤ L + (log₂ x)/2 + C.

First x=O(L), then substitution gives m≥s d/[L+(log₂ L)/2+O(1)]. Larger m already suffices for this lower bound. This proves the converse in (1), and gives the uniform lower bound together with the need for at least one response. It also bounds how early a small sign error rate can occur before a later command.

## Eliminating the nuisance without a factor of two

Use the coordinates bᵢ=rᵢ³, f(b)=sgn(b)|b|^(5/3). A target product vector b gives the sum

    X(b)=Σ_i [bᵢ Uᵢ + f(bᵢ) θᵢ].

Set the following constants from k, with ℓ also depending on δ.

    a = (1−2^(−1/k))/8,
    D(y) = (y−a)^(5/3) − y^(5/3)        for 1/4≤y≤1/2,
    A = D(1/4)−D(1/2)>0,
    δ₀(k) = min{1/16, A/32},         ℓ = floor(log₂(A/(16δ))).

D is strictly decreasing. Split the coordinates into g disjoint groups. Given any desired weights w_{ji} in [0,1], define y_{ji} as the unique number in [1/4,1/2] with D(y_{ji})=D(1/2)+A w_{ji}. The reference j=0 has all weights zero. For each row j the target products are y_j and then y_j−a 1_G once for each group G. Here 1_G denotes the group indicator vector. With a tilde denoting the recorded value in the original units, the four-scalar contrast

    [ X̃(y_j−a 1_G)−X̃(y_j) ] − [ X̃(y₀−a 1_G)−X̃(y₀) ]

differs from A Σ_{i in G} θᵢ w_{ji} by at most 2δ. Both differences contain exactly the same term −a Σ_{i in G} Uᵢ. The reference also removes the constant part of D. Thus g group sums per row cost only g+1 readings plus one reference row shared by all rows. The error bound is deterministic even when rounding errors are reused.

### Exact rolling products

The construction above does not assume control of the products independently on adjacent turns. Work with the cubes of the commands, whose rolling product is b. For fixed j and coordinate i let y=y_{ji}, z=y^(1/k), λ=(y−a)/y. Start the row with k turns of command cube z, giving baseline b=y on the kth. In the next g turns let t₀ be the position assigned to i's group. Keep the cube z multiplied by

* λ at positions t₀+nk for integers n≥0,
* 1/λ at positions t₀+1+nk for integers n≥0,
* one elsewhere.

Only positions through g are used. At t₀ the rolling multiplier is λ. On every later turn it is one because each factor and inverse coexist in the window until a factor exits and is replaced. Before t₀ it is one. Since λ≥1−4a=(1+2^(−1/k))/2>2^(−1/k)≥z, all cubes lie in [0,1]. The actual commands are their real cube roots. The next row's k baseline turns remove the previous history completely. The other intervening readings need not be used. With h weight rows and the reference, the total physical length is exactly

    T_w = (h+1)(g+k).                                                        (3)

## Binary columns with an explicit inverse

Take h=2ⁿ for an integer n≥1. Index these h weight rows by z in {−1,1}ⁿ, distinct from the reference row. The same column construction is used separately within each group.

For each nonempty subset J of the n positions put |J| binary columns into the group. Column f_{J,b}, for b=1,…,|J|, depends only on z restricted to J. It equals one on the first 2^(|J|−b) patterns of positive parity in that restriction, in any fixed lexicographic order, and zero elsewhere. Positive parity means the product of the indicated signs is one. For any row function F define its Walsh coefficient by

    F̂(J) = 2^(−n) Σ_z F(z) ∏_{j in J} z_j.

The column f_{J,b} has coefficient 2^(−b) at J, and zero coefficients outside the subsets of J by cancellation in an unused coordinate. Thus the integer row sums of these columns with unknown sign multipliers determine the multipliers uniquely. In decreasing order of |J|, after subtracting all already decoded columns, the coefficient at J is exactly

    Σ_{b=1}^{|J|} θ_{J,b} 2^(−b).

This is a signed binary expansion of fixed length. Adding Σ_b 2^(−b) and dividing by two gives the ordinary binary expansion of the positive-sign indicators. Equal-size distinct subsets do not interfere. The number of signs in these columns is Σ_J |J|=n h/2.

In addition, for every row insert ℓ columns supported only on that row, with weights 2^(−b−2) for b=1,…,ℓ. Their total signed magnitude is less than 1/4. The normalized contrast error is at most 2δ/A≤1/16. Nearest-integer rounding therefore recovers the integer row sum exactly. The remaining fractional signed sum has spacing 2^(−ℓ−1), with half-spacing 2^(−ℓ−2)≥4δ/A. It too is uniquely determined. Ordinary binary reading and the preceding Walsh inverse recover all signs.

The group capacity is exactly h(n/2+ℓ) signs. An incompletely filled group simply omits the unused columns. One can equivalently add their known positive contributions during decoding. In particular there is no enumeration of sign assignments.

## Timing and limiting regimes

Take g=ceil(d/[h(n/2+ℓ)]). Suppose first that q=d/L tends to infinity and δ≤δ₀(k). Choose h to be the largest power of two at most q/log₂ q, for q sufficiently large. Then h tends to infinity and

    n/2+ℓ = L − O_k(log L),           g is of order log q.

Indeed log₂(d/h)=log₂ L+log₂ log₂ q+O(1) and log₂ q≤log₂ d≤2L. The capacity loss from rounding g up is at most one group. Both g and h diverge, so (3) equals (1+o(1))q. Subtracting the initial k−1 noninformative turns leaves the same leading count. This proves the achievability in (1) including actual physical timing.

For a simple dimension-uniform bound, when log₂(1/δ)<(log₂ d)/2 take n=floor((log₂ d)/2). Then h is of order √d and n/2+ℓ is of order L. Equation (3) gives O_k(d/L) commands. This case already requires large d because δ≤1/16.

For the other regime a scaled pair suffices. Put b=floor(log₂(1/(8δ)))≥1 and group at most b coordinates at a time. Within one group take r_i=2^(−j/5) at its jth coordinate, zero outside. The k−1 all-one commands followed by r and then the constant vector 1/2 give consecutive products r and r/2. Writing S(r)=Σ_i r_i³(Uᵢ+θᵢ r_i²), the exact difference S(r/2)−S(r)/8 equals

    −(3/32) Σ_j θ_j 2^(−j).

After division by −3/32 the rounding error is at most 6δ, below the half-spacing 2^(−b)≥8δ. This costs (k+1) ceil(d/b) commands. When log₂(1/δ)≥(log₂ d)/2 it is O_k(max{1,d/L}). In all cases the full physical horizon includes the first k−1 noninformative turns.

For δ≤2^(−d)/8, just k+1 commands give exact recovery. With fixed ε>0 this is also necessary for sufficiently large d, even for o(d) expected errors. Before the first informative reading the commands are independent of the body. Conditional on them let v=max_i |r_i|. At v=0 there is no information. Otherwise the first exact sum has support of length at most 2d(1+ε)v³. Conditional on θ and all nuisances except a maximizing coordinate, its entropy in bits as a continuous variable is log₂(2ε v³). Removing that extra conditioning can only increase entropy. Thus even before rounding this first sum supplies at most log₂(d(1+ε)/ε) bits about θ. The preceding sign entropy bound excludes a sublinear number of errors. With ε=0 this last obstruction disappears and one sufficiently fine response can encode the signs directly.

## Consequence for the original return

For δ≤δ₀(k), the optimal expected return loss against a controller told the body at birth is zero for T<k. For T≥k it has order

    d min{T−k+1, max(1,d/L)},                                                (4)

with constants depending only on k. This corollary uses the same fixed law and the actual unrounded pay.

A told comparison path repeats a period of k full-magnitude vectors whose coordinatewise product is θ, for example θ followed by k−1 all-one vectors. Its rolling product is θ on every turn from k onward. Through the kth turn its expected pay is d(1−kc)=d/2, while an uninformed controller has expected pay at most zero through that turn. Indeed no informative reading precedes the kth command.

At any later turn write w=θᵢ rᵢ and V=θᵢ Uᵢ. The coordinate loss against the told path is

    1+V−w⁵−Vw³−c(1−aᵢ²).

For w≥0 this is at least (1−ε−c)(1−w⁵), using |rᵢ|≤|aᵢ|. For w≤0 it is at least 1−2ε−c≥1/4. Thus the comparison path gives the pointwise maximum coordinate pay from k onward. A wrong sign prediction by sgn(rᵢ), breaking a zero tie arbitrarily, costs at least 1/4. The prediction uses only earlier readings. Inequality (2) forces a positive fraction of sign errors whenever there are fewer than a small constant times d/L previous potentially informative responses. For example apply the inversion of (2) with error fraction 1/4. Summing these costs and including the initial d/2 proves the lower bound in (4).

For the upper bound the algebraic comparison record can be followed by the same periodic full commands, using the recovered signs. After at most k−1 transition turns their products equal θ. No knowledge of U is needed for those commands. Each turn costs at most a constant times d compared with any told controller, and the subsequent pay attains its pointwise upper bound. Truncation at the given horizon, or the zero-command comparison when the horizon is short, proves (4). This bounds what the return objective permits without specifying how its optimizer selects commands.
