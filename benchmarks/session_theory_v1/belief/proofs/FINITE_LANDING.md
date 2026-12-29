# A finite change read through one landing

These statements grade two supplied rules and transport a critic on observed transitions. They do not require a rollout in a fitted body. The main results are the two terms in (1), the single system in (6) and the correction of model error in (10).

## 1. Clock and notation

Compare p and q on a common finite clock of H paid turns with the same starting law. J_π is total expected pay. Use sufficient states s including the turn index in the objective. Throughout the calculation age means this index. A physical episode age that resets on an action-dependent event cannot replace it. A reset inside the actual objective is another transition. Functions of terminal states are zero. The same formulas apply to a separate episode when that episode is the object being graded. Let d_π be visits divided by H, a probability measure, and E the expectation of a row under p with age chosen uniformly. Write P_π h for the conditional expectation of h at the next state under π. The action laws include private act noise and physical clipping.

Hold the comparison fixed before grading. For any level h and the actual row (s,a,r,s⁺), put

    δ_h = r + h(s⁺) − h(s),            m = E_p[δ_h | s],
    D = E_q[δ_h | s] − m,              e = h − V^p.

The expression D compares the two entire conditional action laws. Evaluating only at the two mean commands is in general a different comparison. Put Y_h=r+h(s⁺) and Ŷ_h=r̂+h(F̂(s,a)), using only a one-step mean forecast at a lived state. The predicted contrast D̂ is (q−p)Ŷ_h, meaning the difference of the two conditional act averages.

## 2. The exact cost of using the old places

First take the true body. The difference between the delivered gain per turn and the landing claim on the old places is

    Δ = (J_q−J_p)/H,
    Δ − d_p D = (d_q−d_p)D − d_q(P_q−P_p)e
               = (d_q−d_p)(D+m).                                           (1)

Indeed J_π−E_start h = H d_π E_π[δ_h|s] by telescoping. Subtract for the two rules. Also m=−(I−P_p)e and (d_q−d_p)(I−P_p)=d_q(P_q−P_p). This proves both equalities. The first term in the first line of the error is the effect of visits on the promised local gains. The second is the part of the old value error that changes with the landing. An age-only additive error cancels. For smooth small moves with differentiable visits the first is second order, while the second can be first order. They can have opposite signs.

A stale value alone can reverse the sign. At the first turn the probability of entering A rises from .1 to .2. The alternative is B. The first pay is zero and the forced terminal payments at A and B are −1 and 0. A level reading +1 and 0 gives a total promise +.1 for an actual −.1. There is no second-turn action change. Visits alone can also reverse the sign with exact old values. Suppose the branch probability rises from .1 to .9, old terminal payments are zero and the new commands pay −1 at A and +.2 at B. The old-place total promise is +.08, the gain −.88.

If the actor compares r+gV(s⁺) while pay for grading is undiscounted, use h=gV at nonterminal states. The m in (1) is the mean of r+gV(s⁺)−gV(s). It contains the extra (1−g)V(s) relative to a discounted residual. If the comparison keeps a continuing h at the last landing, subtract (E_q h_H−E_p h_H)/H on the right of the gain identity. A genuine discounted objective uses its own discounted visits and discounted transitions throughout.

## 3. What can be recovered on the old tape

Where action and visit laws overlap put R=q(a|s)/p(a|s) and w=d_q/d_p−1. Define ζ=Y_h−Ŷ_h on the actual transition. Then

    Δ−d_p D̂ = E[(R−1)ζ] + E[w R δ_h].                                       (2)

The first term corrects the one-step model in units of pay. The second contains both terms in (1). In particular (1) does not require measuring V^p off the tape if the visit ratio and the conditional miss can be recovered. In population

    1+w_start=1,        1+w_next=E_p[(1+w)R | next].

The second equality follows by testing against a function of the actual next state. A physical place with hidden age, dynamics or memory may be insufficient. Prefix products of action ratios also change measure, often with excessive variance.

For any fixed level f with zero terminal and any fixed approximation χ to w,

    Δ − E[((1+χ)R−1)δ_f] = E[(w−χ) m_q^f],
    m_q^f = E_q[δ_f | s].                                                     (3)

Subtract the two telescoping expectations. The right side vanishes with either the correct visit ratio or f=V^q. With a normalized ratio at each age one may subtract the age mean from m_q^f on this right side. Thus a bound is the product of the two relevant root mean squares. Errors in the level and errors of visits separately can be much larger.

In the particular case f=V^q, (3) with χ=0 gives the reversal

    Δ=d_p (q−p) Q^q.

If the critic can be carried to the new rule, the old places are exactly the places needed to grade it.

## 4. The two-walk measurement

Once both rules have been lived, a direct decomposition uses only one-step ratios on each walk. It needs mutual action overlap at the states being compared, including p≪q on q rows. On rows of behavior β=p or q, let

    D_β = [(q−p)/β](a|s) δ_h,         m_β = [p/β](a|s) δ_h.

Their conditional means are D and m. Write avg_β for the actual pass average. The following four quantities add, even before expectation, to the realized difference in average pay with matched starts:

    avg_p D̂,    avg_p(D_p−D̂),    avg_q D_q−avg_p D_p,    avg_q m_q−avg_p m_p.   (4)

The interpretation is in expectation. In order, the four terms measure the old-place promise, model correction, visit shift applied to the true contrast, and cost of the error in the old value. The last m_q in (4) denotes the row statistic with denominator q, not a conditional residual under q. For different starts add the difference in h at the starts divided by H. Use the end correction from Section 2 if applicable. Identity (4) follows by cancellation because D_q+m_q=δ_h on q rows and m_p=δ_h on p rows.

When the conditional model averages are available, use the controls

    D_β = D̂ + [(q−p)/β](a|s) ζ,       m_β = pŶ_h−h + [p/β](a|s) ζ.

Their conditional means are unchanged. The four-term total is now exact in expectation. It subtracts conditional act fluctuations of the model forecast, and can still have large variation from visits.

## 5. One system for a finite change

Let B=V^q−h. The exact transport equation on old rows is

    B(s)=E_p[R(δ_h+B(s⁺)) | s],        B_end=0.                               (5)

Its immediate source is D+m. If h=V^p the source is just the mean old advantage under q. With a stale h the extra m is necessary. On the full state, backward induction gives the unique population solution over a finite clock.

For a projected write use fixed column features x at s and y at the actual s⁺, setting y=0 at the end. Define

    A = E[R x(x−y)′],      t = E[(R−1)(y−x)],
    c₀ = E[x δ_h],         c₁ = E[(R−1)x δ_h],
    A k=c₀+c₁,             A′l=t,       f=h+x′k,       χ=x′l.                  (6)

Assume A invertible. Ordinary linear solves suffice. The first solves (5) in moments. The second measures how much the changed places matter to that same solve. In population E[(R−1)x]=0. Keep y−x in t for the algebra on a finite tape. Substitution into (3) gives

    Δ = E[(R−1)δ_h] + t′A⁻¹c₀ + t′A⁻¹c₁ + rem,
    rem=E[(w−χ)m_q^f].                                                        (7)

Indeed E[R x δ_f]=0 and E[(R−1)δ_f]=E[(R−1)δ_h]+t′k. The first term can be split as d_p D̂+E[(R−1)ζ]. The middle terms estimate the cost of the old critic error and the effect of visits on D, respectively. They are individually exact if w lies in the features, or when the two returns with respective sources m and D under q are each in the features. Their sum is already exact when B lies there. This follows by applying (5) separately to the two sources or by using w=χ. The two contributions need not separately be exact if only their sum has a good representation.

For empirical moments these are identities of the fitted system. They cannot turn estimated conditional means into population ones. When assessing on independent records, (3) remains exact in expectation conditional on the fits. Same-tape selection and solving a random linear system can bias the result. Without coverage the population solution can be unidentified. Without conditioning of A it can be unstable. Disjoint features for each age give a block triangular system with invertible diagonal blocks when the within-age weighted Gram matrices have full rank. Sharing features across ages loses that automatic argument.

## 6. A bound on the error in the direction used

Define the balance defect b_start=−χ_start and at other ages

    b_next = E_p[(1+χ)R | next]−1−χ_next.

For any terminal-zero function F, conditioning on parent and child gives

    E[b F] = E[(w−χ)(I−P_q)F].

At the start the true w is zero. At every later age use w_next−χ_next=E_p[R(w−χ)|next]+b_next, multiply by F_next and sum over ages. Hence

    rem=E[b(V^q−h−x′k)],                E[b x]=t−A′l.                          (8)

For the population adjoint solve in (6), b is orthogonal to all features. Cauchy gives

    |rem| ≤ rms(b) × inf_v rms(V^q−h−x′v).                                   (9)

The norms use the old visits. There is no extra factor H in this per-turn bound, but an error in a value can itself grow with H. For a fixed approximate dual fit, an arbitrary comparison v gives the additional term |(t−A′l)′(v−k)|. Jensen bounds rms(b)² from above by the mean of χ_start² at the start and [(1+χ)R−1−χ_next]² on the transitions into the other ages, with H terms per pass. This is a population upper bound estimable on fresh rows. The second factor of (9) needs a representation premise or independent evidence about the target values. An in-sample fit does not supply it.

An alternative needs a mixing premise. Suppose χ is centred at every age and the operator u↦E_p[R u | next] has L² norm at most τ on age-wise mean-zero functions of the parent under old visits. The terminal is excluded. Then the same recurrence and the triangle inequality for sequences give

    |rem| ≤ (1+τ+...+τ^{H−1}) rms(b) rms(m_q^f−age_mean(m_q^f)).

This is useful when the balance defect and conditional residual are small and the response dies out. A fitted norm on a feature subspace need not bound the response outside that subspace. A mean forecast of speed or a one-step R² does not give τ.

## 7. A role for the one-step body that preserves the population moments

Let a=a_p(s,z) be the issued command and a′=a_q(s,z) the supplied change at the same state and recorded private noise z. The joint construction only has to preserve the two action marginals. Let Y denote either Y_h or the actual successor features y. For any fixed one-turn forecast Ŷ set

    T_Y = Ŷ(s,a′)−Ŷ(s,a) + (R−1)[Y−Ŷ(s,a)].                                 (10)

Given s the mean of the first difference is (q−p)Ŷ. The mean of the last term supplies (q−p)(E[Y|s,a]−Ŷ). Thus the conditional mean is the desired action contrast, even for a wrong forecast. Use both outputs to get

    c₁=E[x T_{Y_h}],       t=E T_y,       A=A_p−E[x T_y′],
    A_p=E[x(x−y)′],        E D=E T_{Y_h}.

Only one mean landing per command at an actual place enters the forecast. Every matrix is a moment of observed rows with a control. Nothing evaluates the learned body at a forecast's child. These controlled and raw versions agree in population. They need not give the same sample matrix. A useful implementation identity is T_{Y_{h+x′k}}=T_{Y_h}+T_y′k with the corresponding linear control.

At a differentiable path starting at p, with act score s_act and command change a_dot at fixed private noise, the derivative in (10) is

    ∇_a Ŷ · a_dot + s_act [Y−Ŷ].

The second piece corrects the derivative of the mean landing. Its residual is the error in the body read through the given value or features. It can be much smaller than a temporal difference. It can also be large near contacts. An action-dependent discontinuity can invalidate the pathwise derivative. The finite identity (10) does not require differentiability.

For observed raw Gaussian commands before clipping, use their likelihood ratio when downstream laws agree given the raw command and history. Ratios on physical commands need the boundary atoms and agreement given the clipped command. If writes use private information beyond that command, include it in the history and justify overlap for the joint observation. For a constant raw mean change d with covariance σ²I, E_p[(R−1)²|s]=exp(‖d‖²/σ²)−1. Clipping cannot increase this quantity when passing to the conditional physical-command ratio. With six coordinates of fixed rms .03 and σ=.1 the root is about .846172. By Cauchy the model part in (2) is at most .847 times the rms of the act-dependent part of ζ under that assumption. A change with only the same overall rms across states need not obey this number. Large rare changes can dominate the exponential. The ratio only multiplies the forecast error in (10). The paired forecast difference can itself have variance.

With an extra random variable in the move, such as the per-place noisy gradient in the saved landing comparison, integrate over it in the new density or include it in both laws as a common exogenous input. Reconstructing a private coin does not make a change chosen from that very coin predictable. Use fixed or properly cross-fitted comparisons when claiming an unbiased conditional correction.

## 8. Earlier policies and the actual write

For mixed rows from behavior β_i conditional on its history, use each logged denominator. For a supplied target π the analogue of the control is

    Ŷ(s,a_π) + (π/β_i)(a_{β_i}|s,history) [Y−Ŷ(s,a_{β_i})].

Its conditional expectation is the target action average. Let ν be the normalized mixture of logged visits, with common start law and clock. For both π=p and π=q take R_π=π/β_i, A_π=E_ν R_π x(x−y)′, A_π k_π=E_ν R_π xδ_h and A_π′l_π=E_start x/H. With λ_π=d_π/ν, the identity is

    (J_π−E_start h)/H = (E_start x)′k_π/H
                        + E_ν[(λ_π−x′l_π) m_π^{h+x′k_π}].

Apply it twice and subtract. The one-act ratio fixes conditional action moments, not the distribution of parent places. To see this identity, telescope using h+x′k_π on the target course, change the visit measure and subtract the zero projected residual. It requires overlap and enough state for the same conditional physics. The learner's full changing memory can destroy coverage.

For an implementation with h=x′v, use unnormalized sums and write b_p=Σ_old R_i^p x_i r_i. Add one fresh row denoted * and change from p to q. With A_q⁺ built on all the rows, the following is exact for the fitted system:

    A_q⁺(v⁺−v) = (b_p−A_p v)
                 + Σ_old (R_i^q−R_i^p)x_i δ_i(v) + R_*^q x_* δ_*(v).         (11)

Subtract the two equations, retaining the old solver error. This assumes the new system has been solved. For an approximate v⁺ subtract its remaining residual b_q⁺−A_q⁺v⁺ from the right side. The three terms are unfinished fitting, changed use of old observations and the new observation. When features change, the design differences must also be included. Only the last datum alone is a rank-one matrix update. Nothing here states that one stochastic optimizer step solves the new system.

An action-value version uses x_i=φ(s_i,a_i), y_i^π=E_π φ(s_i⁺,a), A_π=Σ x_i(x_i−y_i^π)′, b=Σ x_i r_i. The middle term is now Σ_old x_i(y_i^q−y_i^p)′v. The last is x_*δ_*^q(v). Read the new place value under q as well. There are no act ratios in this chosen projected fit. Exact conditioning within covered state-action pairs still requires an adequate representation. If y_i^π=B(π)ψ(s_i⁺), the aggregate Σ x_iψ(s_i⁺)′ suffices for this part of the update. A general changing network does not imply such a factorization.

### Which change reached the motors?

A direct field of changes and a shared network trained on that field can issue different commands even to first order. Let p_dir be the supplied direct rule and q the actor actually obtained. For any common forecast Ŷ_h the following additional term in the comparison of promises is observable at the same old places:

    d_p D̂(q,p) − d_p D̂(p_dir,p) = d_p (q−p_dir) Ŷ_h.

Add this term before using (2) for the delivered q if the original promise was for p_dir. Both differences can also be corrected for model error by (10). No change of visits enters this comparison. It isolates which finite move was implemented.

For a differentiable shared actor with act Jacobian J_s and mean local act slope g_s, let G_ν=E_ν[J_s′g_s] for a distribution of places ν. A weight change P G_ν has first-order gain G_{d_p}′P G_ν on the old places. Even for positive definite P it may be negative if the actor learned from a different distribution. In two states a shared scalar command has J_s=1. Let the true local slopes be +1 and −1. With .9 on the first state under the old rule and .1 in replay, the direct unit field along those slopes has gain 1 per unit. A shared update with P=1 instead has gain .8(−.8)=−.64. Making that step smaller cannot change its first-order sign. This example uses no critic or model error.

In the saved comparison, slope_by_landing.py injects a change at each visited state before issuing that command. In one_life_landing_v1.py, lessons supplies the newest state and replay states, then turn uses Adam on shared actor weights. Those two interventions need not coincide. The numerical sign reversal above is an example, not an attribution to the actual lives.

## 9. Two limitations

**Old rows and an arbitrarily good one-step fit.** For 300 turns a sure body counts positive coordinates among six commands. A count of at least 1006 sends the body to a steady speed paying either +1 or −1 for the remaining 700 turns. Otherwise pay is zero. The sign is the one physical difference between two bodies, and pay can be the known speed. With independent Gaussian noise .1 and means zero versus .03 per joint the two entry probabilities are the upper binomial tails for 1800 trials at .5 and Φ(.3). They are 3.19883×10⁻⁷ and .9999998594. One hundred old episodes miss the distinction with probability .999968. The new gain is about ±700. A near-perfect fit on the old states cannot provide a universally useful bound. This example retains the effect of many commands and is not a model of a measured gait.

**A perfect held-rule tracker.** One unchanged place offers safe pay zero and a command paying θ−.1 with a fixed unknown fair sign θ. There are two uses. Tracking the highest current mean stays safe twice. The other first command earns −.1 in expectation and discloses θ. The next command can take .9 in the positive half and zero otherwise. The worth of the changed memory is .45, and the gain over staying is .35. No physical visit shift is needed. Even an exact transported critic of every held rule on physical places can omit the continuation through the new information. This is a mechanism, not an identification of what happened in any specific calm life.

## 10. Finite checks

Use states j=0,1,2 with starting probabilities .2,.5,.3. At time i=0,…,H−1 a binary command a sends j to (j+a+1) mod 3 and earns

    r=(j²−2i+(1−j)a)/4 + .3 i(a−.5).

The old probability of 1 is .35+[(i+2j) mod 3]/8. The new probability adds d(1−.4[(j+i) mod 4]). Take h=.35(H−i)+.3j−.07ij for nonterminal rows and zero at the end. The error in the one-step model read ζ is .03(a+j−1)+.07i. Use the first one, two or three entries of (1,j−1,(j−1)²), with or without separate columns per age. Sum the exact row masses of this known example.

At H=5, d=.13, two features per age, the four mean contributions in (4) are .033414, .001673, .004073 and −.001209. True gain per turn is .037950. The fitted gain from (7) is .036263. The remainder is .001687 and the bound (9) is .073059×.155045=.011327, small enough to certify a positive move in this example. With all three features per age both signed corrections become exact.

For H in {2,3,4,5,6,8}, d in {−.22,−.13,−.04,0,.05,.11,.22}, the three feature sizes and both age conventions, 252 exact cases verify the two-walk split, transport, adjoint and remainder identities within 10⁻¹⁴. For a separate check of (10) and Section 8, use binary commands coupled by the same uniform coin, old probabilities {.22,.45,.8}, new {.12,.39,.62,.97}, logging {.17,.72}, Y=.5−.4a and Ŷ=.35+.19a. Integrating the constant pieces between the three cutpoints agrees with the known conditional means to 6×10⁻¹⁷ in all 24 cases. The empirical utility of the bound on a running HalfCheetah life has not been measured.
