# What delay means for a critic and a shared actor

A critic that retains a fixed share of its preceding value gives an inverse square root regret balance. The share has a test on consecutive writes. A critic updated on one row generally retains different shares in different directions. An exactly tracked critic can still give linear regret when a shared actor projects its moves on the wrong visits.

The main results are (5) for an arbitrary critic, (8) for the actual speed formula, (12) for the moving life and the two-turn counterexample in §6. These are statements about supplied rules on a fixed body. None requires simulating a fitted body. Each expectation used to grade a rule must be distinguished from what one tape can read.

## 1. Which rounds are being compared

Use a fixed body and bounded expected reward. Include age in the physical state. Fixed-length restarts from one law suffice. Assume every frozen rule p has stationary occupation d_p, average rate ρ_p in an interval of width B, and differential value H_p solving

    r_p + P_p H_p = ρ_p + H_p.                                             (1)

For an H-turn reset cycle, d_p is the average of its H age laws and ρ_p its expected episode pay divided by H. Normalize H_p to zero in mean at a reset. One can also work modulo constants. The statements about identifiability of H_p up to constants need uniqueness of that solution, as for a finite unichain. A mass at an unbounded transient history, including the entire growing memory, need not have a stationary distribution.

At physical turn t let p_t denote the rule which, if frozen, issues the actual current command distribution. The history can select that rule. Put H_t=H_{p_t}, d_t=d_{p_t} and ρ_t=ρ_{p_t}. A supplied fixed comparator u has d_*, H_*, ρ_*. The star does not require u to be optimal. For any place function h define

    F_h(p) = d_* [r_p + P_p h],        R_t = ρ_* − ρ_t,
    R̃_t = F_{h_t}(u) − F_{h_t}(p_t),   m_t(h) = r_{p_t} + (P_{p_t}−I)h.

These definitions include the conditional command noise and clipping. Only h is held fixed when differentiating F_h in p. Its argument is the field of mean commands at places. With the mean command treated directly as the decision, concavity is a separate premise. If the decision is a probability distribution, conditional expectation is linear in it.

Using d_*P_u=d_* and d_tP_{p_t}=d_t gives

    R_t = F_{H_t}(u) − F_{H_t}(p_t),
    e_t = R_t−R̃_t = (d_*−d_t)m_t(h_t)
        = d_* (P_u−P_{p_t})(H_t−h_t).                                     (2)

The first line is the average-reward performance difference lemma in Even-Dar, Kakade and Mansour, [Online Markov Decision Processes](https://homes.cs.washington.edu/~sham/papers/rl/onlineMDP.pdf#page=7), Lemma 4.1. Their statewise reduction uses action values for each state. Section 5 treats the extra cost of changing visits. Neither a command gradient nor one shared network is a statewise experts algorithm.

If the actor uses a field ĝ_t on replay measure ν_t, the difference between R̃_t and its linear claim is exactly

    (d_*−ν_t)[ĝ_t′(u−p_t)]
    + d_*[r_u−r_{p_t}+(P_u−P_{p_t})h_t−ĝ_t′(u−p_t)].                      (3)

The second line includes local curvature and model or slope errors. Only a supporting slope makes that line nonpositive. A bounded density ratio does not preserve the sign of the first. A projected-step error on d_* below is an alternative accounting for this issue. Do not bill both accounts for the same error.

## 2. What the one-row write retains

Choose any numbers 0≤λ_t≤1 with λ₁=0 for analysis. Let δ(h)=r+h(next)−h(here). Evaluate the two functions on exactly the same new row, under p_t. Put

    z_t = m_t(h_t) − λ_t m_t(h_{t−1})
        = E_{p_t}[δ(h_t)−λ_t δ(h_{t−1}) | place],
    b_t = (d_*−d_t)z_t,
    C_t = F_{h_t}(p_{t+1})−F_{h_t}(p_t),
    a_i = Σ_{t=i+1}^T ∏_{j=i+1}^t λ_j,       a_T=0.

In particular z_t is a conditional mean field. A realized miss is only a sample. Since (2) also holds at t+1 with h_t in place of h_{t+1},

    e₁=b₁,
    e_{t+1} = b_{t+1} + λ_{t+1}[ e_t + ρ_t−ρ_{t+1} + C_t ].                 (4)

Indeed the old contrast at the new command is R̃_t−C_t. Expanding the scalar recursion gives the exact ledger for arbitrary p_t and h_t,

    Σ R_t = Σ R̃_t + Σ (1+a_t)b_t + Σ_{t<T} a_t[ρ_t−ρ_{t+1}+C_t].          (5)

If d_* is absolutely continuous with respect to d_t then |b_t| ≤ sd_{d_t}(z_t) √χ²(d_*‖d_t) by centring and Cauchy. Only the part of the conditional miss that covaries with comparator visits enters. Under changing λ, the rate term is bounded above by (B/2)Σ_{i=1}^T |a_i−a_{i−1}| with a₀=0. It is nonpositive whenever rates improve monotonically.

### The positive case and a falsifiable clock

Suppose h₁=H₁ and, for t>1,

    h_t = λ h_{t−1} + (1−λ)H_t      up to arbitrary place-independent levels.

Then z_t=(1−λ)ρ_t is constant for t>1 and z₁=ρ₁. Conversely, if z_t is constant, integrating against d_t identifies the constant and (1) gives this recursion up to a level for a unichain. Constant on just the observed support need not identify anything outside it.

Let μ=λ/(1−λ) for 0≤λ<1. Then a_i=μ(1−λ^(T−i)), the rate term costs at most μB, and all b_t vanish. A test function f of place with d_t f=0 must satisfy, for t>1,

    μ = E[f δ(h_t)] / E[f (δ(h_{t−1})−δ(h_t))]                            (6)

when the denominator is nonzero. Both expectations are at the same policy p_t and the same state law d_t. More generally any state law centring f suffices under the pointwise premise. The denominator is the change due to the last write at the two ends of a fresh row. Correct centring removes ρ_t. A nonzero numerator with zero denominator rules out finite μ. Two zero moments are silent. Different ratios across tests refute a scalar clock. Regressing raw misses on one another instead would retain their shared noise.

A single evolving life does not give repeated conditional observations at every t. Pooled tests require orthogonality to the changing rate and a common retention law. Both critics and the test must be fixed before the action innovation. A place already used in fitting is a different sampling problem. The preceding result is not a guarantee that the ratio is identifiable or well estimated by a life.

### Testing retention as the rule keeps changing

There is a two-row test of (6) which needs no estimate of the changing ρ_t or of the visit laws. At turn t≥2 freeze p_t,h_t,h_{t−1} before the actuator innovation Z_t. Let f_t be any conditionally centred function of that innovation and the previous history, for example one coordinate of Z_t or a predictable direction dotted into it. On the following real transition evaluate the one-action likelihood ratio

    L = p_t(y_{t+1} | X_{t+1}) / p_{t+1}(y_{t+1} | X_{t+1}).

Here y is the logged raw command. The denominator is the actual issuing distribution after any writes. One needs support and the same physical transition law given the command. For equal Gaussian scale σ the conditional second moment of L under the denominator is exp(‖Δmean‖²/σ²). If only the clipped command was logged, use the clipped likelihood including the probability masses at the boundaries, provided the physical row depends only on this issued command. For a held rule L=1.

Put

    A_t = f_t L δ_{t+1}(h_t),
    B_t = f_t L [δ_{t+1}(h_{t−1})−δ_{t+1}(h_t)],
    C_t(μ) = A_t−μ B_t,       k_t=h_t+μ(h_t−h_{t−1}).

Only in this subsection C_t(μ) denotes a random test statistic. The denominator reading contains no direct reward term. Conditional on the full history before Z_t,

    E_t C_t(μ) = E_t [f_t m_t(k_t)(X_{t+1})].

The ratio integrates out the next action under the frozen p_t, including when p_{t+1} depends on Z_t. The scalar-retention premise makes m_t(k_t) the constant ρ_t, so this moment vanishes at every t. Functions evaluated at successors must use the saved normalizers. One can subtract a pre-Z_t constant from δ_{t+1}(k_t) inside the ratio. If the actor uses γV for the next level, taking h=γV here tests that actual level as an undiscounted potential at both ends. A successful test would not justify replacing a finite-life objective by a discounted one.

For a specified common μ under the null, C_t(μ) is measurable before Z_{t+2} and has conditional mean zero before Z_t. Distant cross terms vanish by the tower property even on an adaptive path. Thus for a scalar test and a fixed deterministic length,

    Var Σ C_t(μ) = E[Σ C_t(μ)² + 2 Σ C_t(μ) C_{t+1}(μ)] ≤ 2 E Σ C_t(μ)².

This is an exact expectation identity, not a confidence bound obtained by substituting fitted μ or a random denominator. Weak denominators can leave all speeds unresolved. A proper likelihood ratio is needed if the actor has changed. Reusing the fresh row to train either frozen critic first can invalidate the result.

The test sees only what the preceding command changes about the next conditional miss. For instance let a first fair command A=±1 be copied into two further places. All pays are zero. Later commands do nothing. Take the same h on both saved writes, zero at the first place and equal to A at both later places. The middle miss is zero, the last equals −A. Every adjacent test vanishes, yet the first command looks valuable through h. Pairing the first command with the last miss would detect it. More generally each additional intervening command needs its own change of measure under a moving rule. Success of a one-step test does not establish global tracking.

### Why an ordinary update need not be a delay

For an affine write W_t(h)=A_t h+c_t on the actual supplied row, define E_t=H_t−h_t and ξ_t=W_t(H_t)−H_t. Then

    E_{t+1} = A_t E_t + H_{t+1}−H_t − ξ_t.

The relevant responses are products of these operators as seen through (2). If ‖A_{t−1}…A_{i+1}‖≤k_{t−1−i} in a fixed value norm and ‖H_{i+1}−H_i‖≤L_H‖p_{i+1}−p_i‖, the movement part of ‖E_t‖ is at most L_H Σ_{i<t} k_{t−1−i}‖p_{i+1}−p_i‖. The initial error and ξ terms pass through the same products. Multiply by the dual norm of d_*(P_u−P_{p_t}) for a rate charge. An affine write gives A_t directly. Response of the true value and the comparator direction still require assumptions. For a nonlinear update the Jacobian at the observed weights gives only local sensitivity.

Even idealized expected temporal-difference learning can have several clocks. With a fixed p and synchronous h_next=h+α m(h) modulo constants, the bias error on an eigenfunction of P of eigenvalue β retains 1−α(1−β). Two nonconstant modes with distinct β and nonzero errors therefore give distinct readings in (6). Slow physical variation, slow parameter updates and fixed model miss are different effects.

## 3. The speed of a projected actor

Use a fixed closed convex set of command fields with diameter A in a Hilbert norm over d_*. Assume F_{h_t} has a supporting gradient g_t at p_t. It suffices that both the comparator and the next command satisfy their respective supporting inequalities. The command norm and payoff scale must agree. For k motors, dividing both the inner product and all pay by k keeps g_t numerically equal to the physical slopes and makes the box diameter at most 2.

A projected step of fixed size η gives Σ R̃_t ≤ ‖u−p₁‖²/(2η) + η Σ‖g_t‖²/2 and C_t≤η‖g_t‖². For the geometric law of §2 it follows that

    Σ R_t ≤ μB + ‖u−p₁‖²/(2η) + η(1/2+μ) Σ‖g_t‖².                       (7)

This is a bound for the sequence of frozen rates. The actual walk is treated in §5. The square root balance here is a balance of terms in an inequality, not a Bayes-optimal speed. The objective alone does not supply μ.

### A nonmonotone meter and a relaxed scout

Take meter values y_t≥0 with ‖g_t‖≤C y_t. For the code y_t is the square root of that turn's mean squared slope on the actor batches. A finite C at every turn is a substantive condition when gradients are sampled on replay. The theorem is pathwise given these inequalities. It abstracts from the numerical denominator floor in the implementation. Put

    S_t=Σ_{i≤t} y_i²,    G=max y_i,      d,D>0,
    α_t = 1/η_t = √[d(S_{t−1}+d y_{t−1}²)]/D.

D is a unit in the formula. A is the actual diameter in the proof. Take no step until a nonzero meter has been seen. Let l≥1 and use the ideal scout and actual motion

    q_t = Proj(p_t + l η_t g_t),        s_t = (q_t−p_t)/l = p_{t+1}−p_t.

With the same geometric law and concavity as in (7),

    Σ R_t ≤ μB + (A²/D + 2AC/3) √(d S_T)
          + (l+μ)[ (1+√2) D C² √(S_T/d) + (2+√2) A C G/l ].                (8)

Thus setting d comparable to l+μ balances the terms involving S_T up to constants when the norm and slope scales agree. This includes the effect of the extra last reading inside α_t, which can make the speed rise. It does not identify d for a real critic.

**Proof.** Put V_t=‖u−p_t‖²/2. The projection inequality ⟨g_t−α_t s_t,u−q_t⟩≤0 gives

    ⟨g_t,u−p_t⟩ ≤ α_t(V_t−V_{t+1}) + l⟨g_t,s_t⟩ − (l−1/2)α_t‖s_t‖².        (9)

The displacement satisfies ‖s_t‖≤min(A/l,‖g_t‖/α_t). The C_t term in (5) adds at most μ‖g_t‖‖s_t‖.

Replace α_t in the potential part by β_t=√(d S_t)/D. The β sum telescopes up to A²β_T/2. When α_t≤β_t the error is at most A²(β_t−β_{t−1})/2 because α_t≥β_{t−1}. When α_t>β_t the error is at most A(α_t−β_t)‖s_t‖. Set x=√d y_{t−1}/√S_t. Then

    (α_t−β_t)₊/α_t ≤ 1−1/√(1+x²) ≤ x/3.

For the last inequality use √(1+x²)(1+√(1+x²))≥1+x²+x≥3x. Hence the sum of these errors is at most 2AC√(d S_T)/3 since Σ y_t y_{t−1}/√S_t≤2√S_T. This last fact follows by the arithmetic-geometric mean inequality, monotonicity of S, and Σ y_t²/√S_t≤2√S_T. Ignore terms with both numerator and denominator zero.

For y_t²≤S_{t−1} and S_{t−1}>0,

    ‖g_t‖‖s_t‖ ≤ (D C²/√d)y_t²/√S_{t−1}
                  ≤ (1+√2)(D C²/√d)(√S_t−√S_{t−1}).

At jumps y_t²>S_{t−1} use A C y_t/l. The sum of y_t over jumps is at most (2+√2)G. Indeed each such y_t≤(1+√2)(√S_t−√S_{t−1}), and separating the final jump leaves the earlier sum at most (1+√2)G. The first nonzero meter, with no movement, costs at most A C y_t in regret and is covered by the same jump allowance after multiplying by (l+μ). This proves (8).

### How to charge the actual network

At a turn with α_t>0 let s_t be the actual motion in issued means. For a supplied field ĝ_t, (9) becomes equality on adding the signed defect

    E_t = ⟨ĝ_t−α_t s_t, u−p_t−l s_t⟩.                                    (10)

This holds even if the extrapolated command p_t+l s_t is outside the box. For an exact projected scout E_t≤0. For a real actor an upper bound is (A+l‖s_t‖)‖ĝ_t−α_t s_t‖. In (8) add E_t and

    [(l+μ)‖ĝ_t‖ + A(α_t−β_t)₊] · [‖s_t‖−min(A/l,‖ĝ_t‖/α_t)]₊

at each active turn, using a meter covering ĝ_t. To see this, use the excess displacement directly in the two estimates above. If the implemented field does not support F_{h_t}, also add the exact residuals

    R̃_t − ⟨ĝ_t,u−p_t⟩,         a_t [C_t−⟨ĝ_t,s_t⟩].

They are signed. Take a_T=0. For constant λ with model error also add Σ(1+a_t)b_t from (5). A change to the zero-meter convention needs its own first-step accounting. Weight averaging, incomplete optimization, the kink of a saturated command and stale replay all interact with (10). The proof does not say that averaging weights averages issued commands. The norm is over d_*. Coverage by the tape can bound positive squared errors in it. The equivalent signed projection on the wrong visits can still point the wrong way.

## 4. An old critic read at the new act

A pure delay h_t=H_{t−d} up to a level, for integer d and p_{s≤1}=p₁, is a different premise. Suppose F_{H_s} is concave with L-Lipschitz gradient. Set g_t=∇F_{H_{t−d}}(p_t), use ordinary projected steps with constant η, and write D₁=‖u−p₁‖. Then

    Σ R_t ≤ dB + D₁²/(2η) + [η(1/2+d)+Lη²d²/2] Σ‖g_t‖².

Reindex to R_{t−d}, losing at most dB. At s=t−d split the difference at p_t. The first part is bounded by ⟨g_t,u−p_t⟩. The second is at most ⟨g_t,p_t−p_s⟩+L‖p_t−p_s‖²/2. The sum of squared d-turn moves is at most d²η² Σ‖g_t‖² by Cauchy and projection. Another Cauchy gives the result. The L term arises because this is the older critic evaluated at today's act. With a delayed gradient evaluated at the older act, the usual reindexing directly bounds ⟨g_t,u−p_s⟩.

## 5. The life actually lived

At turn t let the actual place be X_t. Work on one fixed body, with h_t and p_t fixed conditional on history through X_t, before the act. Then

    E Σ(ρ_*−r_t) = E Σ R_t + E Σ [H_t(X_{t+1})−H_t(X_t)].                   (11)

Indeed (1) holds at the current place. The second sum is the difference of endpoint levels minus Σ_{t<T}(H_{t+1}−H_t)(X_{t+1}). A small movement of weights does not by itself bound these changes. Under the exact geometric law one can replace H_t by k_t defined just below, since row differences cancel the arbitrary level.

A form that does not require either H_t or d_t uses any μ≥0 as an identity. Set k₁=h₁ and k_t=h_t+μ(h_t−h_{t−1}) thereafter. The point mass at X_t is denoted by L_t. Then

    E Σ(ρ_*−r_t)
      = E { Σ R̃_t + μ(R̃_T−R̃₁) + μ Σ_{t<T} C_t
           + Σ (d_*−L_t)m_t(k_t) + Σ [k_t(X_{t+1})−k_t(X_t)] }.           (12)

To prove it, first replace R̃_t by F_{k_t}(u)−F_{k_t}(p_t). Adding the conditional miss difference and the expected last bracket gives precisely ρ_*−E[r_t | history]. For t>1 the replaced contrast is (1+μ)R̃_t−μ(R̃_{t−1}−C_{t−1}). Sum and telescope. This also proves the formula under nonstationary learning, without supposing that the extrapolated level k_t is accurate. The last bracket is directly observable before training on that row, given two saved functions. The conditional miss difference is not. Under exact scalar retention with μ=λ/(1−λ) it vanishes. Changing μ alone cannot change the right side of the exact identity.

Here is a sufficient movement condition for converting (8) into a sublinear bound for (11). Suppose the endpoints cost at most B_H in the chosen normalization and |(H_{t+1}−H_t)(X_{t+1})|≤L_H‖s_t‖. For the projected actor and S_first>0 at the first positive meter,

    Σ ‖s_t‖² ≤ [2D²C²/d + A²/(l² log 2)] log(S_T/S_first).

For a nonjump use y_t²/S_{t−1}≤2 log(S_t/S_{t−1}). Each subsequent jump at least doubles S. The first positive meter was skipped. Thus the extra cost is at most B_H + L_H √(T Σ‖s_t‖²). No motion bound is needed if the meter stays zero and the policy stands still. For fixed constants and bounded meters with a fixed positive first reading this gives sublinear regret pathwise for the frozen sum plus the movement estimate. An expectation bound needs integrability as well, for instance a deterministic upper bound on the meters and a positive deterministic lower bound on the first reading. The size of L_H in a contact system is open.

One can alternatively stay on the actual places throughout at a price. The exact expected loss equals

    E[H_*(X_{T+1})−H_*(X₁)]
    + E Σ [ r_u−r_{p_t}+(P_u−P_{p_t})h_t
               +(P_u−P_{p_t})(H_*−H_t)+(P_u−P_{p_t})(H_t−h_t) ](X_t).

This follows from (1) for u alone. The first bracket vanishes in expectation for complete cycles with common exogenous resets. The mixed term containing H_*−H_t remains even under perfect tracking. It is the price of using the learner's actual places in the comparison.

## 6. Why shared commands can cost a fixed amount every round

Two turns per independent cycle. The policy issues one shared scalar w∈[−1,1] at both turns. First act a pays a/4 and lands at x=a. Last act b pays xb. For fixed w the exact total is w/4+w². At w=−1/2 the first exact slope is 1/4+w and the second is x. At every reachable row both are negative as long as subsequent rules move left. A positively scaled projected common command and all averaging into that command keep w in [−1,−1/2]. Even if the two commands differ within this range, pay is at most .75 per cycle. The fixed +1 rule pays 1.25, leaving at least .5 per cycle. At its places the last slope is +1. The two pointwise Q functions are affine in the current act. No critic error, delay, nonlinear action value or uncertainty is needed.

There is also a full-coverage population example. Issue ±1 with mean w/2 and start at w=−1. The conditional gradients in w are −1/8 first and x/2 last. Their sum on current places is −3/8. On +1's places it is +1/8. Projection of the population gradient stays put, paying 1/8 per cycle against 3/8. Both second places have probability at least 1/4, and the density ratio is at most 3. This statement concerns an expected projection. A finite random batch can move. Conversely separate commands at each place need not suffer the conflict. In both examples the comparator itself belongs to the shared class.

## 7. Which regret includes learning

Against a blind fixed rule u chosen before the body is known,

    V_Bayes−E R = (E R_u−E R) + (V_Bayes−E R_u).

For the best blind rule the second term is the value of being able to adapt. It is not the value of information specifically missed by the learner. If instead u is chosen separately for each true body and the class contains the optimum for that body over the given life, subtract the nonnegative oracle advantage from the per-body regret. A valid per-body guarantee then suffices for an upper bound against Bayes. A restricted shared class or an average-rate oracle on an incomplete cycle need not dominate Bayes.

One place and n turns suffice to separate the claims. Fixed θ=±1 is fair. Safe pays zero and reveals nothing. The alternative pays θ−c every time for 0<c<1. Safe has zero regret against the best blind fixed policy. One observation of the other act reveals θ, so the Bayes surplus is [−c+(n−1)(1−c)/2]₊. A delayed first observation can only reduce its profitable uses. With θ known to be zero instead, all safe rows and the mean immediate field are unchanged but the surplus is zero. A tape confined to safe cannot identify the second term.
