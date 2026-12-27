# Which beliefs can change a decision?

One body θ is fixed throughout a finite life. A prior describes what the agent knows. All expectations below are conditional on the history actually available, with the next action set by an intervention. No procedure here draws a second body. The initial results are exact for finite trees. The continuous version below uses bounded tests on real observations.

Three questions have different answers.

* **To quote the absolute regret D**, one needs a comparison with someone who knows the body. Even complete knowledge of what every executable rule earns in expectation can leave that comparison unidentified.
* **To make all choices among executable rules**, a smaller belief suffices. Keep the relative sizes and signs of the gains from changing one future action, including changes contingent on future observations. It has an online update in which the Bayes denominator cancels.
* **To choose just an optimal action**, less can suffice still. An exact criterion is agreement on a common best action in each memory class, provided the memory can actually be updated.

The last part gives a regression on real rows for the second object and bounds what approximation costs. No guarantee of small dimension or of identification from one unstructured trajectory is possible.

## What closes the regret equation?

Write h for the history, x for the current place including time left, b for the posterior, y for a readout including the next place and h⁺ for the extended history. A superscript * on the body-specific Q and V means the optimum of someone told θ. Set

    g(h,a) = E_b[V*θ(x) − Q*θ(x,a)]
           = e(h) + max_u Qbar(h,u) − Qbar(h,a)
    D(h) = min_a {g(h,a) + E[D(h⁺) | h,a]}.

Let z(h) include x. For a recursive scalar critic on z, there are three levels of precision.

1. At the particular optimal continuation, all the regret action values can be read from z exactly iff for each a the number g(h,a) + E[D(h⁺) | h,a] is constant among histories with the same z. For D alone, only the minimum must agree. For an optimal actor alone, the sets of minimizing actions at those histories must have nonempty common intersection. This last statement concerns acting optimally at every history under consideration.
2. For the backup of **every** bounded critic f on next memory to be readable from z, the necessary and sufficient conditions are equality of g for each action and equality of the conditional law of z(h⁺) under that action. Take f = 0, then indicators, to prove necessity. Integration proves sufficiency. This stronger condition permits arbitrary changes of the continuation critic.
3. An online write requires in addition z(h⁺) = U(z(h),a,y). On a finite tree the successor code must agree for each readout possible from both merged histories. Equality of the marginal next-code law alone need not supply such a write when y contains signals omitted by the code.

If y is exactly the next place and that place is retained, the coarsest code for levels 2 and 3 is obtained backwards. At the end keep the place. At each earlier history keep the place, the g vector and, for every a, the probability law of the already coded successor. This law identifies the successor for each possible y because its place component is y and the successor is deterministic given h,a,y. Inductively any other code with these properties refines this one, since its successor law projects to the coarser successor law. If terminal place is irrelevant the last readout can be discarded.

These are criteria for a proposed belief, including a posterior on an optimal action field K. They show why preserving every predicted joint displacement could be excessive for the particular optimal continuation. They do not guarantee that K closes even that weaker equation.

## All the told action values can agree

Let θ consist of three independent fair bits J,T,W. A forced initial transition displays J, then a forced transition returns to a common place x. Skip leads to a blank. Inspect costs c with 0 < c < 1/2 and leads to the readout T if J=1, W if J=0. On seeing the readout, guess T. The guess takes the body deterministically to Good or Bad according as it is right or wrong. The known reward is 1 at Good, 0 at Bad, less the known inspection charge if incurred. All randomness is in prior uncertainty about fixed dynamics.

Someone told the body skips and guesses T. At x the told values of skip and inspect are 1 and 1−c. At every possible guess place the told values depend only on T. Earlier forced states have told value 1. Thus after either initial display the **joint posterior over the whole fields K, Q* and V*** is the same, as is the marginal law of the next readout for each action at x.

Yet after J=1, D=c and inspect is uniquely best. After J=0, D=1/2 and skip is uniquely best. The histories differ in what the readout would teach about a later choice. An actor forced to use only the shared summary at x loses at least min(c,1/2−c)/2 in prior mean, even allowing perfect use of the original history afterwards.

One can hide the difference from every separate signal-to-target covariance. Under inspect show W first, then on a forced step show W xor T if J=1 and a fourth independent fixed bit U if J=0. Under skip show two blanks. Each signal alone is independent of the whole told-value field in either case. The pair still gives the preceding strict decision reversal. The sequential update must carry what makes a later row interpretable.

There is also a simpler failure at the last choice. Let two possible bodies with equal probability give opposite correct guesses. In one posterior their respective prizes for a correct guess are 1 and 1/4. In another they are 1/4 and 1. A wrong guess pays zero. Implement prizes by deterministic transitions to places with those known rewards. The same distribution of the correct action gives opposite strict Bayes choices because the losses differ.

## An observable family of decision queries

Fix one common reference rule μ depending on time and place. It can be randomized. For each body define

    Aθ(x,a) = Qθ^μ(x,a) − Vθ^μ(x).

The reference only defines coordinates. No knowledge of these body-specific quantities is needed for the labels below. For a future prefix e of prescribed actions and observed readouts starting from x, write I_e(θ) = 1 if those actions on this body give those readouts and 0 otherwise. Include the empty prefix. Define

    T_h(e,a) = E_b[I_e(θ) Aθ(x_e,a)].

Each entry is the expected return difference of two executable rules. Follow the prescribed actions up to e, agreeing everywhere off that event. At e one rule takes a and the other takes μ, then both use μ. This identity includes the probability of reaching e. It avoids conditioning an estimator on rare arrival.

Conversely the gain G_h(π) = J_h(π) − J_h(μ) of any deterministic contingent plan π is the sum of the corresponding T_h(e,π(e)) over its decision nodes. Indeed the expected sum of Aθ along the plan telescopes against Vθ^μ, first for a fixed body, then under b. Randomization gives mixtures of these identities. Continuation plans are compared at the same place with the same future observation interface, so either can use all future readouts.

Consequently two histories agree on **every cardinal plan contrast** iff they have equal T. These coordinates also specify all future choices among menus of plans with external lotteries. In fact the coarsest summary preserving **all rankings of randomized plans** is the positive ray [T], identifying T with sT for s > 0 and keeping zero separate.

To see necessity, choose a best and worst plan. If all tie, all tests vanish. Otherwise express each plan's value as the value of a lottery between these two. Preserving the ties with these lotteries forces the same relative positions between the endpoints. Thus all plan values at the two histories are related by a common increasing affine map. Subtracting μ removes the intercept. Taking the two rules for each query now proves the ray claim. Sufficiency follows by telescoping. This minimality concerns all menus and lotteries. An actor asked only to solve the original fixed problem may merge more histories.

The tests do not identify the additive comparison

    L(h) = E_b[V*θ(x) − Vθ^μ(x)].

Writing F(h) = max_π G_h(π), we have D(h) = L(h) − F(h). Equality of T and L is necessary and sufficient for all cardinal plan regrets at the current history, by considering μ and subtracting. For a recursive absolute critic L must also be available after the write. To see the obstacle, take a single terminal choice of arm with deterministic transitions to Good or Bad. With T₀ a fair fixed bit, one prior gives success bits (T₀,T₀) and another (T₀,1−T₀). Every executable rule induces exactly the same law of lived rows under both priors. The told values average 1/2 and 1 respectively. D is 0 and 1/2. No purely observational calibration of the absolute offset can be universal.

## A closed write that drops the evidence denominator

For any actually possible readout y,

    p_h(y | a) T_{h⁺}(e,u) = T_h((a,y) followed by e,u).

This is conditioning on the readout of the same fixed body. The entire vector on the left shares a positive multiplier. Hence prefix selection alone updates [T]. If every selected coordinate vanishes, all plans tie in the child and after every further possible observation. This follows by the same equality applied repeatedly.

There is an exact low-rank version whenever the relevant rank is small. At each place form the matrix whose rows are possible histories and whose columns are tests. Keep a basis of its columns, writing z_h for the vector of their values. Each immediate switch is a linear read ℓ_{x,a} z_h. Prefixing each child basis column gives a parent test, hence a matrix B_{x,a,y} with

    B_{x,a,y} z_h = p_h(y | a) z_{h⁺}.

Use any norm and set dir(v) = v / ‖v‖ for v ≠ 0, dir(0) = 0. The online update is dir(B_{x,a,y} dir(z_h)). The matrix rank is minimal for homogeneous linear reconstruction of all cardinal contrasts by matrix factorization. With an affine decoder the minimum width is the rank after adjoining a constant column, less one. No count of unrestricted real encodings follows from linear rank.

Every fixed plan gain is linear in z. Its upper envelope F_x is positively homogeneous. The ordinary recurrence of expected reward differences therefore becomes

    F_x(z) = max_a {ℓ_{x,a} z + Σ_y F_{x⁺}(B_{x,a,y} z)}.

Indeed each summand is p_h(y | a) F_{x⁺}(z_{h⁺}). The same optimizer works on any positive scale. This identity proves closure. A learned actor can read the direction and use the single write on the actual observation. Enumerating future prefixes, constructing a transition model and planning over the sum are unnecessary at execution. Finding a good basis is a separate statistical problem.

For an absolute recursive version one sufficient linear construction adds to the test columns every prefix probability and every masked reference regret

    E_b[I_e (V*θ(x_e) − Vθ^μ(x_e))].

All these columns are closed under prefixing. Normalize by the observed row's probability to recover their conditional values. In particular L is the empty-prefix reference regret. This stronger construction can retain physical information with no effect on choices.

## Continuous actions and readouts

Use bounded rewards and measurable policies with well-defined conditional laws. A test at delay j follows a prescribed causal rule ρ for j turns, applies a gate w in [0,1] to the observed prefix and switches to an action distribution κ at turn j with probability w, then follows μ. Compare this with omitting the switch. Its gain is

    T_h(j,ρ,w,κ) = E_b^ρ[w Aθ(x_j,κ)].

There is no conditioning on hitting a specified point of a continuous space. Any plan π has gain equal to the sum of one such test per future turn with prefix and switch from π and w = 1. The proof of affine uniqueness uses any two plans of distinct value as lottery endpoints. For values outside their interval, express the nearer endpoint as a lottery between the farther endpoint and the new value. No attainment of a global maximum is needed for this argument.

For a finite family of measurable child basis tests z, allow the test rule to read the next place when choosing the child test. The prefixed test with gates 1{y ∈ E} gives a signed vector measure

    M_{h,a}(E) = ∫_E z_{h,a,y} p_h(dy | a).

When these tests are in the parent span the measure equals B_{x,a}(E) z_h. Matrix entries can be chosen countably additive by solving on a fixed linearly independent set of parent rows. Under common domination by λ for the readout laws, the direction of (dB_{x,a}/dλ)(y) z_h is the child direction for p_h-almost every y, since the omitted density is then strictly positive almost surely. The homogeneous Bellman sum becomes an integral against λ of F applied to this density times z_h.

Common domination can fail for exact deterministic readouts. For nonzero z_h put u = dir(z_h). The variation measure of B(dy)u is ‖z_{h,a,y}‖ p_h(dy | a)/‖z_h‖ for each history with this direction. The vector derivative of B(dy)u against its own variation measure is precisely the child direction on this weighted law. This determines the correct direction almost surely wherever the true child vector is nonzero. Zero child vectors have zero weight and every subsequent action ties there. Exact recovery of the zero code on arbitrary mutually singular supports requires care. The actor may act arbitrarily on those branches. This argument requires measurable versions of the derivatives and avoids dividing by a Lebesgue likelihood for exact rows.

## A write trained with actual changes of action

One way to make test labels uses a frozen randomized reference μ. At a switch turn j let κ be absolutely continuous with respect to μ, and let R_j be the realized return from that turn onward while acting under μ. With any pre-action baseline b_j, the label

    w [dκ/dμ(a_j | history) − 1] (R_j − b_j)

has conditional mean equal to the requested test at the start of the prescribed prefix, if that prefix was followed. Condition on the history at j and integrate over the sampled action to see this. A bounded centered action feature ψ gives a local switch by taking dκ/dμ = 1 + cψ ≥ 0. If the behavior differs, multiply by the appropriate prefix and tail likelihood ratios, or use a shorter return with a checked continuation critic. Exact deterministic switches under a continuous behavior lack overlap. Long products can have intolerable variance. Using nearby randomized switches and short delays keeps the statistical question explicit.

Let L⁺ be a vector of delayed labels satisfying E[L⁺ | h⁺] = z_{h⁺} under the data collection rule. Conditional on a pre-row history h and chosen action a, use landing features φ, including possible contact gates and interactions with the memory. Define

    m = E[L⁺],     v = φ(y) − E[φ(y)],     S = E[v vᵀ],
    C = E[(L⁺ − m) vᵀ].

For finite second moments the best affine write of child test values is

    zhat⁺ = m + C S† v.

Here † denotes the Moore–Penrose inverse. Every null direction of S has zero centered feature almost surely and is killed by C. Orthogonal projection gives an exact reduction in mean squared error over predicting m alone,

    tr(C S† Cᵀ) = ‖C S†½‖²_F.

The reduction is identical whether scored against the delayed label L⁺ or the conditional target z_{h⁺}. Their difference is orthogonal to every function of the row. Constraining the innovation map to rank k retains the top k singular directions of C S†½. Discarding the rest costs the sum of their squared singular values, by completing the matrix square on the range of S and applying best rank-k approximation.

S describes variation in a prediction before seeing the row. A noiseless body needs no independent per-visit noise floor in this identity. The useful directions depend on cross-moments with later decision gains. A large raw displacement residual by itself has no guaranteed value. A held-out reduction in delayed-label error measures useful predictability, including the effect of changing place. It is not a causal reward for acquiring information.

In practice the conditional moments must be shared across histories using structural assumptions. Fit them from previously matured labels only, freeze the prediction before the landing, and score it when the corresponding future label matures. Delay or block validation to prevent overlapping labels leaking into the predictions. Grow the feature set when the omitted residual still predicts future switch labels under held-out gates. The two-readout example requires an interaction with earlier evidence. Using a normalized ray as input to a cardinal target may also require a separate scale estimate. The projection formula is exact for the stated conditioning and chosen features. It supplies no general one-life consistency theorem.

For the inspection example, code T and the inspected bit Y as signs and take a fair randomized guess A. Its terminal reward R gives

    A(R − 1/2) = T/2

on every trajectory. This is an exact label for the gain of switching to guess +1 over the fair reference. Before inspection S=1, m=0 and C=E[Y A(R−1/2)] equals 1/2 in the revealing mode and 0 in the other. The write CY is exact. The benefit of the resulting best guess is E|CY|, hence 1/2 or 0, to compare with c. The squared prediction improvement C² is a different quantity. The identity exhibits which moment the label can train. One sample cannot establish the two conditional moments without additional structure.

## Can one life tell whether the write improved?

Consider two causal predictions m₀,t and m₁,t of a future vector label L_t. Let F_t contain the information available when both predictions are fixed, including the landing if comparing two writes. Assume L_t is revealed by time t+k for a fixed k ≥ 1. Let z_t = E[L_t | F_t] and assume both realized squared losses are in [0,M]. Define

    X_t = ‖L_t − m₀,t‖² − ‖L_t − m₁,t‖².

The conditional mean of X_t is exactly ‖z_t − m₀,t‖² − ‖z_t − m₁,t‖². For n consecutive predictions, with probability at least 1−δ,

    |average X_t − average E[X_t | F_t]| ≤ M √(2k log(2/δ) / n).

To prove it, center X_t by its conditional mean. Within each residue class of t modulo k the previous centered terms are known at the next prediction time. Conditional Hoeffding gives a moment generating function bound exp(λ² M²/2) per term from the conditional range length 2M. Apply Hölder with exponent k to the k class exponentials and use the class bounds with argument kλ. This bounds the moment generating function of the full centered sum by exp(nkλ² M²/2). Optimize the two exponential tails. A bound simultaneous over n follows by using δ/[n(n+1)] in place of δ.

This comparison allows adaptive predictors and overlapping labels. It evaluates the rows reached by the actual behavior, under the same probability law that defines the conditional targets. There is no independence, stationarity or repeated-state premise. Selecting among many writers after looking at the scores needs a simultaneous bound. If labels depend on the rest of a long life or importance weights are enormous, k or M can make the result vacuous. Short bounded targets may then be useful, but bias relative to a full return needs a separate check.

## Error in decisions

**Tests at one history.** Suppose at delay j the predictions of all the relevant gated switches differ from truth by at most ε_j, after any common positive rescaling of all predictions at this history. The predicted gain of any plan, obtained by summing one test per turn, is within Σ_j ε_j. A plan maximizing that predicted score loses at most 2 Σ_j ε_j. No factor for the number of possible observation branches occurs. This is for following the selected plan. Reconsideration at future histories is covered by the next bound.

**Repeated decisions.** In a finite basis write the true plan gains as w_{x,π}ᵀ z_h. Let d_x be the diameter of the set of plan coefficients in the dual norm. At each actual history choose the first action of a plan maximizing w_{x,π}ᵀ zhat_h and repeat. For any positive s_h,

    J* − J_own ≤ E_own Σ_t d_{x_t} ‖z_{h_t} − s_{h_t} zhat_{h_t}‖.

At a history compare the maximizing true plan with the selected one. Their score difference on s_h zhat_h is nonpositive, so their true difference is at most the displayed summand. Making only the selected first choice and continuing optimally costs at most this difference. The sum of these optimal one-step losses telescopes under the actual learner. Approximate maximization adds its score gap times s_h at each step.

Taking s_h=1 in Euclidean norm, causal predictions and delayed labels L_t with E[L_t | h_t] = z_{h_t} give

    J* − J_own ≤ Σ_t √(E_own d_{x_t}² · E_own ‖L_t − zhat_{h_t}‖²).

This follows by Cauchy–Schwarz and orthogonality of the label residual. It needs true policy coverage for the labels and an upper bound on the coefficient diameter, which can be large for a poorly conditioned basis. Use the error of the actually updated memory. A one-step fit assuming a correct input memory can hide accumulated drift. The bound concerns population means and makes no independence assumption between successive predictions.

**A general critic certificate.** For an approximate recursion with predicted gap ghat, next memory law Phat, predicted regret action values qhat = ghat + Phat Dhat⁺ and Dhat = min qhat, define

    δ(h,a) = g(h,a) + E[Dhat(z⁺) | h,a] − qhat(z,a).

With zero terminal values, true excess regret of the greedy actor is bounded by

    E_own Σ_t max(δ_t,0) + E_best Σ_t max(−δ_t,0).

Indeed the expected total cost of any policy minus the initial Dhat is the sum in its own distribution of δ plus the predicted action cost above the predicted minimum. That second term vanishes for the greedy actor and is nonnegative for the comparator. In particular a uniform bound η_t on |δ| gives absolute error at most Σ_t η_t in D and at most 2 Σ_t η_t in the greedy actor's performance. A sufficient η_t is the gap prediction error plus the span of Dhat⁺ times total variation error of the successor law, with total variation defined as the supremum over events. Only the error against Dhat⁺ itself is needed.

There is a directly observable version with reward in place of told regret. Use any history-dependent baseline b and positive scale s during fitting. Set

    qtilde(h,a) = b(h) + s(h) q(z_h,a),      vtilde(h) = max_a qtilde(h,a),
    δ(h,a) = qtilde(h,a) − E[r + vtilde(h⁺) | h,a].

Set terminal vtilde to zero. Exactly the same signed bound holds for the reward loss of maximizing q, by telescoping with the reward sign reversed. A ray actor can discard both nuisance heads at execution. With the exact ray, the true reward values admit such a factorization because every plan value equals its reference value plus its gain, with all gains sharing a common positive scale. A realized temporal difference supplies a noisy label for the conditional residual. Small average errors only along the learner's own actions leave the comparator term uncontrolled.

The learning proposal is therefore to predict later advantages from actual innovations, retain the directions with validated predictive power and train one action-value head from lived rewards. The absolute regret remains a useful theoretical comparison, with its extra identification assumptions stated separately.
