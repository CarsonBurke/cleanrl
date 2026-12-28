# Pay after a write, and what a crawl can leave open

The target is ordinary pay to the actual end of one life. There is no additional reward for changing a weight. The distinction is between evaluating the future behaviour of a specified learning program and evaluating Bayes-optimal use of future information.

## 1. A target on actual rows

Let H_j be the full mathematical history before the act, including memory m_j and the clock, even when the learner forgets part of that history. A program π chooses a_j, sees row y_j including reward r_j, and writes m_{j+1}=W_j(m_j,y_j). A critic predicting the program's remaining pay may evaluate the same function at every turn. Its input must be the written memory at that turn. If the weights themselves are memory, record the pre-action read at each turn. A learning program with fixed code can keep changing its rule.

At any actual edge u>t the following equality holds, with a zero terminal value,

    Y_{t:u} = r_t + V̂_{t+1} + Σ_{t<j<u} [r_j+V̂_{j+1}−Q̂_j(a_j)]
            = Σ_{t≤j<u} r_j + V̂_u + Σ_{t<j<u} [V̂_j−Q̂_j(a_j)].                    (1)

The two sums differ only by cancellation. In particular the next real row adds one current innovation to all applicable older targets. The edge u can be the end of the tape currently available. For the conditional statements take a fixed edge or a bounded stopping time whose inclusion of each action is decided before that action.

**Value of this learner.** Set V̂_j=E_{π_j} Q̂_j conditional on H_j. The reads in this centring must be made before the act. Then

    E[Y_{t:u}|H_t,a_t]−Q^π_t = E[V̂_u−V^π_u|H_t,a_t].                              (2)

The later brackets on the second line of (1) have conditional mean zero. At the true end the right side vanishes. At a shorter edge a comparison of two initial acts only pays the difference of the edge errors under their continuation laws.

When the life critic is exact, the act controls remove the variation due to the later private action draws in the martingale decomposition. Indeed a_j first contributes Q^π_j(a_j)−V^π_j, then the observation contributes r_j+V^π_{j+1}−Q^π_j(a_j). Both increments have mean zero given the information immediately before that draw. They are orthogonal to each other and to the corresponding increments of other turns. Subtracting a different predictable, conditionally centred function of a later act leaves its squared difference from the first increment as additional variance. This least-variance statement is for this class of controls and a fixed evaluation program. For a deterministic policy the act control is zero.

**Bayes-optimal value.** For a best-action head put ĝ_j=V̂_j−Q̂_j(a_j), and define g*_j analogously for the actual command against the optimal continuation. The same identity gives

    E[Y_{t:u}|H_t,a_t]−Q*_t
      = E[V̂_u−V*_u + Σ_{t<j<u} (ĝ_j−g*_j) | H_t,a_t].                              (3)

This follows by summing E_j[r_j+V*_{j+1}]=Q*_j(a_j) with the current command included in the conditioning. The fitted terms need no independence for this error identity. If each current read is greedy at its own current command then ĝ_j=0. Future mistakes the learner goes on to make lower its realised return, even if it knew the full terminal sum. A present fit reused on old actions can have nonzero ĝ on them. Its errors on these gaps then enter (3).

## 2. A contrast that forgets an earlier action

For two supplied laws of the act at t that are absolutely continuous relative to the actual one, let s_t be their signed density difference against it. Thus E_t s_t=0. The write and continuation conditional on that act must be the same. If private variables also affect the write and have different conditional laws, use the density difference for the joint input including those variables. This is an evaluation identity for supplied laws. Put δ_j=r_j+V̂_{j+1}−V̂_j. Let Z_j be a summary at a later turn, measurable before that act, and w_{tj}=E[s_t|H_t,Z_j]. The contrast in actual lifetime pay is

    E_t[s_t δ_t + Σ_{j>t} w_{tj} δ_j] + Σ_{j>t} E_t[(s_t−w_{tj})(E_j δ_j−f_j)],     (4)

where f_j is any function of (H_t,Z_j). All fitted reads in (4) are adapted and V̂_T=0. Telescope the δ terms with s_t on every row. Then condition the difference at j on H_j and subtract f_j by the definition of w. A sufficient summary for the predictable part of δ removes the second sum. The weight is zero on a region if both initial laws give the same conditional probabilities given H_t to every measurable subset of that region of Z_j. Equal conditional distributions after arrival are insufficient when the probabilities of reaching it differ. Retaining the entire history gives w=s_t and saves nothing. At uncovered commands the density need not exist.

## 3. Sensitivity of the learning code on the lived suffix

Perturb only the stored memory immediately after row t, holding fixed the physical child and the conditional distribution of the hidden body. Assume all subsequent dependence of the body on this perturbation runs through the commands. Let the later stochastic action densities have common support and differentiable log densities, and assume integrability allowing differentiation under the expectation. Include the scores of any other memory-dependent random draws. At a clip boundary the score must describe the actual law, or one may use the density of the recorded preclip command when it is the complete differentiated random input. The score of a parameter-independent random seed would be zero.

On the subsequent **actual** rows define

    d_{t+1}=d,        d_{j+1}=J_j d_j,       J_j=∂_m W_j(m_j,y_j) at fixed raw row,
    l_j=∂_m log π_j(a_j|x_j,m_j).

The derivative of the remaining expected pay in this direction is

    E[Σ_{j>t} (l_j′d_j)(G_j−b_j) | H_{t+1}],                                      (5)

with G_j actual pay from j to the end and b_j any predictable scalar baseline. In the path likelihood, at fixed raw outcomes, the body contributes no derivative. The derivative of each policy factor is transported through all preceding writes. Earlier pay and the baseline vanish by conditioning on the past before each draw. Under (2) the full Y_{j:T} may replace G_j with the same expectation. One reverse pass accumulates u_T=0 and u_j=l_j(G_j−b_j)+J_j′u_{j+1}. Its reading for the perturbation after t is d′u_{t+1}. No derivatives of the chosen control variates are added to this score read.

As a short case, take fixed-feature ridge on actual labels, A_j the Gram including prior precision before j. A change of one unit in the response to row t gives ∂m_j/∂y_t=A_j⁻¹x_t at fixed intervening raw rows and labels. The effect on the later mean action is (∂_m μ_j) A_j⁻¹x_t. This measures shared use of the earlier information. It does not measure its payoff without a pay response such as (5). For replay or moving labels use the derivative of the actual code including their changes.

Equation (5) is local. It does not move the physical child, change the true conditional law of the body, or price an unvisited finite change. With a deterministic differentiable actor a corresponding chain rule uses (∂_m μ_j)′∂_a Q^π_j in expectation. The last derivative incorporates the landing and subsequent write at that action, and is itself unknown. Equality of the body and all derivatives on one band is compatible with a smooth change outside it.

## 4. When earlier observations leave a different opportunity intact

Fix the clock, fallback and supplied continuation. Let Z be the integrable quantity being priced, such as the positive part of a terminal advantage. Let F_n be the growing record under the present programme, and M_n=E[Z|F_n] the honest mean. Write F_∞ for the information in the whole record. Then

    M_n=E Z at every n almost surely   iff   E[Z|F_∞]=E Z almost surely.

In one direction condition again. In the other take limits of conditional expectations of the fixed integrable Z. Equivalently Z−E Z is orthogonal to all bounded functions of the record. A lower floor m survives at every n exactly when M_∞≥m almost surely. Requiring that the mean can never fall below its birth value forces equality since its expectation is fixed. Keeping all positive-part forecasts E[(X−b)₊] at all fallback prices b fixes the entire conditional distribution of X, by the right derivative in b. An independent component retains its own distribution but does not preserve the price of an option if the fallback improves, time is spent or a shared component changes.

For exact linear Gaussian observations Xθ, write θ=m+C^{1/2}u, u standard Gaussian, and v=C^{1/2}l for the queried linear read l′θ. Given a fixed set of rows, let S be the span of their whitened directions C^{1/2}x. Conditional variance left is ||(I−P_S)v||² by orthogonal Gaussian projection. The mean survives every compatible reading if and only if v is orthogonal to S. Sequentially a predictable informative x moves the mean by

    (l′C_n x)/(x′ C_n x) · (observation−x′m_n).

Full mean survival requires a zero numerator at every informative row almost surely. This is a statement about random variables under an observation law. The function projection in AstraFieldReach concerns a specified deterministic starting function.

For plain descent an affine read is unchanged by arbitrary increments in the lived update span precisely when its vector is orthogonal to that span. For a nonlinear read F, the change under a positive step size η along −g is exactly

    −η ∫₀¹ ∇F(θ−sηg)′g ds.

Even zero inner product of the two current gradients **at every parameter** need not suffice at finite step. Let F(x,y)=xy and loss=(x²−y²+4)²/2. Their gradients are everywhere orthogonal. At (1,1) a step of 1/8 reaches (0,2), fits the row and erases F from 1 to 0. Along the straight segment the step direction remains the original one. Include the actual effects of regularisation, replay and preconditioning when computing this change.

## 5. What record ranks tell about a larger opportunity

For k+1 exchangeable, integrable, tie-free pay levels write M for the maximum of the first k, I for the event the last exceeds M, and Z₁<…<Z_{k+1} for sorted levels. Given the unordered set the record probability is p=1/(k+1). Given that set and I, M=Z_k, whereas without I, M=Z_{k+1}. Thus

    Cov(1_I,f(M)) = p(1−p) E[f(Z_k)−f(Z_{k+1})] < 0
    E[(X_{k+1}−M)₊] = p E[Z_{k+1}−Z_k].

The first equality holds for any bounded strictly increasing f, even without integrability of the levels. A proper exchangeable law therefore cannot give constant record odds conditional on all the actual values. Prior ranks alone retain the probability. The spacing remains unknown. Selection of which cases finish may invalidate even the premise of exchangeability.

For positive X_i=sY_i with an improper ds/s scale measure and a specified positive continuous exchangeable shape, conditioning on X₁=x formally restores the original joint law of Y by the substitution s=x/Y₁. In that calculation the odds are 1/2 and the expected gain is x E[(Y₂/Y₁−1)₊]. For iid Y uniform on [1,2], integrating (2−y)²/(2y) gives (2 log 2−5/4)x. For uniform [1,1+ε] the gain tends to zero, and for uniform (0,1) it is infinite. A known finite upper pay limit cuts off this symmetry. At k=2 even the improper common scale does not ensure the previous odds. For shape [1,2] and t=maximum/minimum, y=M/s has density proportional to y on [t,2]. The probability a new draw exceeds the maximum is

    2 − (2/3)(8−t³)/(4−t²),

which ranges from 4/9 down to 0 in the limiting cases. A single observed level x cannot fix a positive finite scale equivariant under all pay rescalings and translations. The change y↦a y+(1−a)x fixes x while multiplying the required scale by a.

A nonconstant field on nearby inputs cannot be both stochastically continuous and completely exchangeable across all distinct points on a domain without isolated points. Every pair would have the same difference law, and approaching the diagonal makes it zero. This gives a constant modification. Simultaneous pathwise constancy requires additional regularity. Restricted exchangeability is possible. For instance, normalize a common Gaussian random measure W on footprints A_z by W(A_z)/√measure(A_z) and use one common conditional transform. Disjoint footprints of finite positive measure give conditionally iid readings. Overlap gives correlation equal to normalized intersection before transformation. The footprints relevant to a post-practice outcome belong to the uncertainty used over the entire continuation. Separation of the initial places alone does not specify them.

For Gaussian readings y centred against a specified mean and covariance τ²G, the fixed-design scale likelihood depends on r=rank G and s=y′G†y as

    (τ²)^(−r/2) exp(−s/(2τ²)).

This uses the compatible observation subspace. With unit query shape variance and shape cross-column k, the additional conditional reads are k′G†y and 1−k′G†k. Before integrating the scale, the conditional variance is τ²(1−k′G†k). Exact repeats add no information. A distant independent component may inherit the inferred scale but no particular sign. With one nonzero reading, prior dτ/τ and k=0, integrating the Gaussian gives a Cauchy at the query. Its expected positive part is infinite. A record probability is no substitute for the law of a finite pay difference.

## 6. A small case where a poor reading still permits further use

The comparisons in this section are for a supplied continuation under stated probability laws. They do not specify a training stage or a list of choices for a physical agent.

Let fallback pay .6 per turn. Each further use of the continuation yields speed 0 or 1 with conditional mean as follows. Given an initial rate class and a ceiling, the draws are independent. Idling brings no news and freezes practice.

| Actual use count | Conditional mean |
|---|---|
| 1 | .25 if slow, .50 if fast |
| 2 | .50 |
| 3 | .75 if the ceiling is high, .50 if low |
| 4 and later | 1 if high, .50 if low |

At two real turns left following the first two uses, write p for the current probability of a high ceiling. One more use now followed by the better continuation after the observation has surplus above permanent fallback

    D(p)=.25p−.10 + [.35p−.05]₊ + [.15p−.05]₊.                                 (6)

The first term is the immediate difference. The two brackets are the expected gains of use 4 on the events of a 1 or a 0 at use 3, already multiplied by the probabilities of those events. For example the first bracket before truncation is p·.75·.4−(1−p)·.5·.1. Waiting for one turn instead gives at most [.25p−.10]₊. Thus continued use is strictly preferred exactly for p>1/4, with a tie at 1/4. At p=.26 the present cost is .035, the gain from committing to both uses is −.005, while (6) gives +.006. The option to change course after the next reading makes the difference.

With general nondecreasing mean curves μ_i(θ), fallback a, j uses so far, n remaining turns and no other opportunities, the surplus of continuing now with later choices lies between

    E Σ_{i=1}^n [μ_{j+i}(θ)−a]
    and
    E[ μ_{j+1}(θ)−a + (Σ_{i=2}^n [μ_{j+i}(θ)−a])₊ ].

The lower comparison commits. The upper comparison discloses θ after the next observation. With θ known, iid or conditionally mean-independent readings and no calendar effects, the subsequent expected increments are nondecreasing so the best prefix length is at an endpoint.

### Learning the association from earlier observations

Let one shared latent sign C have equal prior probabilities. Each new case is slow or fast with equal probability. Under C=+ the chances of a high ceiling are .5 if slow and 0 if fast. Under C=− they are reversed. In both laws the marginal high chance is .25. Conditional on a first reading of 0 the slow chance is .6, so the conditional high chances at the two signs are .30 and .20. A second reading is uninformative.

In an earlier case with first reading 0, observations 3 and 4 both equal to 1 have probability .25+.50p, i.e. .40 against .35. They give posterior probability 8/15 to C=+. If instead reading 4 is 0 the ceiling must be low and reading 3 gives no further evidence. The probabilities are .35 against .40 and the resulting posterior is 7/15. The first two observations of a new case with first reading 0 do not change these odds. Its probability of a high ceiling is .20+.10 P(C=+|history). For the two histories (6) therefore gives +.002 and −.002. The total gain scale and the marginal distribution of the ceiling were identical throughout. Evidence that ties early and late outcomes together is indispensable.

For the new comparison the decision price of using the wrong sign relative to someone who knows C is .03 in either law. For each fully observed case the log likelihood ratio increments under C=+ are

    +log(8/7), −log(8/7), +log(5/4), −log(5/4), 0

with probabilities (16,14,10,8,16)/64. Under C=− the signs reverse. To verify this, the first reading is 0 with probability 5/8. Given it, the high probabilities are .30 and .20. Given a first reading 1, these probabilities are 1/6 and 1/3. For high chance p, the probabilities of (reading 3, reading 4) in order (1,1),(0,1),(1,0),(0,0) are .25+.5p, .25, (1−p)/4, (1−p)/4. Group the joint outcomes by their likelihood ratio.

The table gives equality under independent cases conditional on C. Start with unit mass at integer coordinates (0,0) and convolve with the weights above at displacements (1,0),(−1,0),(0,1),(0,−1),(0,0). Sum the negative log-odds half-plane plus half the mass on the tie. Unique prime factors give equality only at (0,0). Equivalently let c(i,j) be the integer coefficient of X^i Y^j in (16X+14/X+10Y+8/Y+16)^n. The error is Σ_{i,j} min(c(i,j),c(−i,−j))/(2·64^n). The table was checked by this second formula using integer arithmetic, with no sampled trajectories.

| Cases | Probability of the wrong decision |
|---:|---:|
| 1 | .468750 |
| 10 | .406262 |
| 50 | .298561 |
| 100 | .227497 |
| 200 | .145409 |
| 300 | .097897 |

This is a calculation about the specified laws. It supplies no count for a saved physical life without a justified transfer and dependence law.

### Dependence, selection and the transfer premise

For two candidate associations let p_i⁺,p_i⁻ be conditional laws of the next **new** observation given the previous record and issued command. With common dominating measures define the conditional affinities ρ_i=∫√(p_i⁺ p_i⁻), cumulative J_n=Σ_{i≤n}−log ρ_i and likelihoods L_n⁺,L_n⁻. On paths before a perfectly separating draw,

    exp(J_n) √(L_n⁻/L_n⁺)

is a nonnegative martingale under +, by direct conditional integration. At a separating draw the sign is known. For equal prior weights, stopping at the first wrong odds decision with J_n≥x and using nonnegativity gives probability at most exp(−x) for such a crossing, and symmetrically under −. The threshold x indexes a probability bound only. For constant conditional affinity ρ the fixed-time error with equal priors is at most ρ^n/2 by integrating min(dP⁺,dP⁻)≤√(dP⁺dP⁻). Here ρ=(2+√14+√5)/8≈.99721567. Counting previously determined observations as fresh gives a spurious rate. Their true ρ_i is 1.

The minimum identification premise for the sign of a specified decision is that laws giving the same observed-record distribution agree on that sign conditional on the relevant prefix, up to null histories. For an exact numerical prediction replace the sign by the conditional surplus. This is identification from a distribution, not a finite-sample estimation guarantee. If the large association can reverse with conditional probability at most α, the example's error against the true large sign is bounded by .03 times the sum of α and the small-case sign error. No uniform improvement of the first term is possible for 0≤α≤1/2 if an independent unobserved reversal of probability α is allowed. In that case even knowing the smaller association leaves loss .03α. An upper bound on reversals alone does not imply an irreducible loss for each law. More generally for predicted continue-minus-stop d and true D, a bound D≥d−ε when continuing gives loss ≤[ε−d]₊. When stopping the other side D≤d+η gives loss ≤[η+d]₊. One side alone cannot protect both choices.

Choose the cases to be graded from information available before the response. Record failed and abandoned prefixes as well as completed ones, the learner setting, the pre-action forecast and decision, the conditional action law, the observation and write, remaining clock and reason for truncation. A stopping decision using only recorded history has no additional likelihood for the body conditional on that history. It gives no label for the unobserved end. If F indicates that the outcome Y was observed and Y lies in [l,u], the no-restriction mean bounds are

    E[F Y+(1−F)l] ≤ E Y ≤ E[F Y+(1−F)u].

Both endpoints are attainable when the missing outcomes are otherwise unrestricted. Sequential selection at random conditional on recorded information with positive continuation probabilities permits inverse-probability correction. A deterministic exclusion cannot be corrected that way.

In this small law the critic can carry the log odds on C and the conditional probabilities of high under each sign, together with the local predictive state needed to update them. It reads the weighted probability of high, cost, fallback and true clock. Such a statistic may be implicit in changing weights if they implement that update. The conditional mean of the local speed is .5 on the second use in both histories. Deterministic changes in a network's claims add no new likelihood to the observations that produced them. They can serve as a representation only where they retain the required information.

### A doubling law and the shared midpoint

A linear example of a cross-scale premise uses true observed changes Δ_j between levels after successive doublings of practice. Suppose the conditional mean of the next change given the whole history to j is θΔ_j. Iterated conditioning gives an expected further lift through m doublings of

    Δ_j Σ_{r=1}^m θ^r.

For 0≤θ,θ̂≤1 its forecast error from using θ̂ is at most |Δ_j| |θ̂−θ| m(m+1)/2. When both are at most ρ<1 the alternative bound is |Δ_j| |θ̂−θ|/(1−ρ)². Sum the inequalities |θ̂^r−θ^r|≤rρ^{r−1}|θ̂−θ|. The bound prices the endpoint of a supplied continuation. It does not supply the expected positive part needed by an agent able to change course. A law continuing without limit at θ≥1 after a strictly positive gain contradicts a bounded level, by the formula for the conditional mean. Doublings serve as comparisons in this proof and have no role as an action schedule.

There is a measurement hazard before any selection. Let observed levels be B_i=L_i+ε_i with zero-mean independent errors independent of the latent levels, with variances s_i². With X=B₁−B₀ and Y=B₂−B₁,

    Cov(X,Y)=Cov(Δ₁,Δ₂)−s₁²,       Var X=Var Δ₁+s₀²+s₁².

For a flat level and iid Gaussian errors E[Y|X]=−X/2. The appearance of mean reversion comes entirely from reusing the middle reading. Under the stated independence and positive latent variance, the latent linear regression slope is [Cov(X,Y)+s₁²]/[Var X−s₀²−s₁²]. Another possible identification is Cov(Z,Y)/Cov(Z,X) with nonzero denominator for a predictor Z orthogonal to the measurement errors and to the next latent innovation Δ₂−θΔ₁. Shared contact or model errors can violate these assumptions. An apparent cross-scale gain equation need not be a law of practice.

## 7. The exact loss when two histories become one read

Fix a large comparison between going on and stopping with specified continuations and clock. Write D for its conditional net surplus given full evidence, and let S be any compression of that evidence, including one set of weights. The best decision using S alone loses

    E[D₊] − E[(E[D|S])₊]
      = (E|D|−E|E[D|S]|)/2
      = E min{ E[D₊|S], E[(−D)₊|S] }.                                          (7)

The first equality uses x₊=(x+|x|)/2. For the second write E[D|S] as the difference of its two conditional parts. The loss vanishes exactly when the compression almost surely does not merge positive and negative surpluses with both sides carrying positive conditional mass. The triangle inequality and Cauchy–Schwarz bound (7) by ½√(E Var(D|S)), attained by two equally likely opposite gaps and an uninformative S.

For fair prior odds on two laws with respective surpluses a and −a, a>0, the price relative to disclosure is a times the probability of a wrong decision, with ties split. If P₊,P₋ are the record laws, the error is half the integral of the lesser density, or (1−TV(P₊,P₋))/2. These statements require no model draws.

With nested records and M_i the conditional mean of this same D, the conditional value of one further record is

    E[(M_{i+1})₊ | record_i] − (M_i)₊
      = E[(−M_{i+1})₊ | record_i]      when M_i ≥ 0,
      = E[( M_{i+1})₊ | record_i]      when M_i < 0.

Use E[M_{i+1}|record_i]=M_i. Only a change to the other decision side contributes. The increments telescope in expectation. This prices the information for a fixed future comparison. If collecting it also consumes life or changes the available opportunities, these effects must be accounted for as well. Squaring raw changes of the weights would not give this value.
