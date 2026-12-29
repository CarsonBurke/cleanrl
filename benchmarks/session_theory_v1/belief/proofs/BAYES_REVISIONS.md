# When the residual is exactly a change of belief

**Question.** Along one life, how much squared disagreement can be genuine news to a critic that includes its own next write? Here is one answer that allows arbitrary movement and uses no old-to-new likelihood ratios. It is a test of a stated belief. It does not determine the belief from the rows.

## 1. Hold the future program fixed while changing the forecast

Use a finite clock. H_t is the observed history just before issuing act a_t. The actual program q may be adaptive. It has no private information about an unknown body Θ beyond that history. The reference program p includes all its future writes and must specify its response to a supplied act at every history q may reach. If a private variable in the act influences the update, include it in the recorded input.

Let B_t be the correct posterior through that command and before seeing row Y_t. Assume first that Y_t, including its pay r_t, is determined by Θ, the history and the issued command. Put

    F_t(θ) = expected pay from now to death in θ, including r_t,
             forcing this command and then using p from the resulting history.
    Q_t = B_t F_t,               h_{t+1} = p Q_{t+1},             h_end=0.
    e_t = r_t + h_{t+1} − Q_t.

Here B applied to a function means integration. F_t freezes the reference code and its state at the old history. The code will still process the forced row as it normally does. A new forecast about that same experiment differs from changing the code, feeding it the answer in advance or starting it from today's weights.

Every θ consistent with the new row gives the same current pay and the same observed successor. Thus, almost surely,

    B_{t+1} F_t = r_t + h_{t+1},        e_t = (B_{t+1}−B_t)F_t.                 (1)

In particular E_t e_t=0 conditional on the history through the act. The left read concerns the **old** question, evaluated under the new information. The forecast h_{t+1} concerns the **new** history and includes the response of the reference program to the row. They agree after adding the observed pay. This is a pointwise identity in the deterministic case.

For a stochastic observation kernel let G_t(θ,Y_t) be the current pay plus θ-specific future worth of p at the observed successor. Then F_t(θ)=E[G_t(θ,Y_t)|θ,H_t,a_t]. In general

    e_t=(B_{t+1}−B_t)F_t + B_{t+1}[G_t(·,Y_t)−F_t].                            (2)

The second term has conditional mean zero and conditional second moment at most B_t Var(G_t|θ,H_t,a_t) by Jensen. Its covariance with the first term need not vanish. New random resets can contribute this term even in an otherwise sure body. A fixed body may also be only partially observed. Conditioning on the latent must make the full row deterministic to drop it.

## 2. An atom in the law gives a pathwise price

Suppose the true body has birth mass w>0. On the realized row let p_t=B_t{θ producing Y_t}, and let R_t be the essential range width of F_t under B_t. The posterior is B_t restricted to that event. Decompose the previous mean by the event and its complement to get

    |e_t|/R_t ≤ 1−p_t,
    Σ_{t≤T} |e_t|/R_t ≤ T[1−w^(1/T)] ≤ log(1/w).                             (3)

Use zero for a zero-width term. Indeed ∏ p_t is the birth probability of all bodies consistent with the issued commands and observed rows along this history, at least w. Apply the arithmetic-geometric mean inequality. Conditional action probabilities cancel from the posterior even when q changes at every row.

Thus a known repeat has no cost and the normalized absolute price counts discovery once. If some R_t is proportional to the whole remaining life the price expressed in pay may still be large. If the true body has zero mass, the bound in w says nothing.

## 3. A shared representation gives a prior-average price even without atoms

Suppose that on the support still in play, for each history through the act,

    F_t(θ)=c_t + φ_t′Z(θ),      β_t=B_t Z,      C_t=Cov_{B_t} Z.

Z is a single square-integrable vector. The intercept and read φ_t can vary with the whole history, age and issued act. They must be determined before seeing Y_t. The features need to represent the **body-specific value of following p**, including future learning. The dimension of a network predicting mean landing does not imply this. Condition on the initial information throughout.

Write v_t=φ_t′C₁φ_t, the birth covariance norm of the current read. It is neither the present prediction variance nor an inverse sample count. For v_t=0 the read is constant in the unknown direction and e_t=0 almost surely. Otherwise, putting Δβ_t=β_{t+1}−β_t,

    e_t²/v_t = (φ_t′Δβ_t)²/v_t ≤ Δβ_t′C₁⁺Δβ_t,
    E_t[Δβ_t Δβ_t′] = C_t−E_t C_{t+1}.

The first line follows by Cauchy on the range of C₁. Components of Z with zero initial variance stay known. The second is conditional total variance. Therefore for any bounded stopping time τ measured in completed rows,

    E Σ_{t≤τ} e_t²/v_t ≤ tr[C₁⁺(C₁−E C_{τ+1})] ≤ rank C₁.                    (4)

Equivalently, the accumulated normalized squares plus tr(C₁⁺C_{t+1}) form a nonnegative supermartingale after each completed row. For a positive level b, the chance that the accumulated squares ever reach b is at most rank(C₁)/b. This follows by applying (4) at the first crossing, capped at death. More strongly the trace remaining at that time can be included in the crossing test. No crossing rule is part of the agent.

A one-row test of a latent Bernoulli(w) gives normalized square (1−w)/w on the rare outcome despite rank one. The expectation bound is over the birth law. It cannot be applied as a deterministic bound at a selected body.

The scale v_t prices a fixed direction at the original covariance. For the one unresolved coordinate Z measured in full by a row, F_t=Z, equality holds. For a changing read in the same coordinate, no adaptive policy can spend that same original variance repeatedly in expectation. If the law says there are d such coordinates, it predicts at most d units over a life even if every row changes the policy.

## 4. The price of representing the wrong thing

For a partial representation F_t=c_t+φ_t′Z+u_t(θ), retain only rows with v_t>0. Define

    D = tr[C₁⁺(C₁−E C_end)],
    M = E Σ_t Var_{B_t}(u_t)/v_t,
    N = E Σ_t B_t Var(G_t|θ,H_t,a_t)/v_t.

Then by (2), conditional total variance and the triangle inequality in the direct sum of the row L² spaces,

    (E Σ_t e_t²/v_t)^(1/2) ≤ √D + √M + √N.                                    (5)

Indeed (B_{t+1}−B_t)u_t has conditional second moment at most Var_{B_t}(u_t). This test concerns a correct posterior with an incomplete representation used for the bound. A fitted critic has an additional error equal to the miss of the read at the child less the miss at the current act. Neither fitting its own residual nor recomputing a value with changed weights establishes (1).

**A scalar latent need not mean one reusable direction.** Let Θ be uniform on [0,1], and Z_t its t-th binary digit recoded to ±1. These signs are independent. Choose a_t in {0,1} and pay a_t Z_t. Let p always issue zero and q always issue one. Each row reveals a fresh sign. Then F_t=Z_t, v_t=1, e_t=Z_t and the left side of (4) equals T. With Z the first T signs, C₁ is the identity of size T. The physical latent was one scalar. Every command has a deterministic consequence in the body. What counts is the dimension of the unknown responses on which pay depends. If every turn uses the very same sign instead, the first pay resolves it and the sum is one.

**What can be read.** The two programs' forecasts are needed only at actual histories for (1). The e_t on the left can be logged using the current pre-act Q and the next reference value after the write. A stated representation also supplies v_t at that same command. This can falsify a proposed explanation of large residuals as news. It cannot certify an unvisited alternative. Even a predictor that copies its own just-seen target may satisfy the old-row equality while being wrong about new acts. Reading the old question requires preserving the old controller context as distinct from the belief used to evaluate it.

[Finite arithmetic checks](bayes_revisions_checks.mjs)
