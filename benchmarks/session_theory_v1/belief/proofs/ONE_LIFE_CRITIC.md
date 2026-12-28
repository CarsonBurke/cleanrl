# One life, one critic of the written memory

*Draft. The one-row write below keeps stale targets and is not usable at our horizons; see "The whole agent on one page" in SECOND_AGENT.md.*

**Objective.** Maximise E Σ r over the real turns left. A reset changes place and preserves memory. I would give the agent a direct command head and correct it with one row at a time. This is a conditional design. **Under these limits the birth claim can only be stated as a premise and not derived for HalfCheetah.**

**Keep and write.** Keep the tape and a prior on one fixed landing function, including its fixed miss. For a concrete closure take a joint Gaussian function with mean M and covariance K. For lived p=(place,command) and landing Y, condition once

    L=K(·,p) K(p,p)†,      M⁺=M+L(Y−M(p)),      K⁺=K−L K(p,·).

An exact repeat adds nothing to the body belief. An impossible innovation refutes the law. Use the actual reset law. Persistence needs genuinely different chances even within one body, for example from fresh starts reaching new places.

**Read and act.** z=(place,age,n,M,K) with n turns left. Keep all mean and covariance changes in birth coordinates. Take the product of fixed place and clock features with (1,M−M₀,K₀−K) in each head. The fit reads cross terms by how they predict later pay. Features, heads at birth and regression units are explicit premises. With κ=.2 from motor effort, use

    Q_t(z,b)=f_t(z)+κ u_t(z)′b−κ|b|²/2 = Q₀(z,b)+(v(z)+J(z)b)′w_t,
    a_t=clip_box u_t(z_t),       V_t(z)=Q_t(z,clip_box u_t(z)),      V_t|n=0=0.

The head issues the command directly. The affine forecast of gross life pay before current effort can miss a distant peak. There is no extra reward.

**One row.** Start w=0, A=I in the declared regression units. After the body write form z⁺ with one fewer turn. Use the old critic on that new memory.

    x_t=v(z_t)+J(z_t)a_t,     y_t=r_t+V_t(z⁺)−Q₀(z_t,a_t),
    A⁺=A+x_t x_t′,           w⁺=w+(A⁺)⁻¹x_t(y_t−x_t′w).

Both heads are written. A is only the regression Gram plus its prior. Keep the actual successor inputs for audit.

**Loss on this walk.** Star denotes Bayes for the reference law and full history. In the proof only, take b to be its command here, d=b−a_t, ΔE_t=E_t(b)−E_t(a_t), E=Q*−Q₀ and k_i=x_i′A_t⁻¹J_t d for i<t. Past quantities below use the actual histories and their own written children. Define

    B_t=ΔE_t−Σ k_i E_i(a_i)+Σ k_i(V*⁺_i−V_t(z_i⁺)),
    c_t=J_t′A_t⁻¹ Σ x_i[V_t(z_i⁺)−V_i(z_i⁺)],      ξ_i=r_i+V*⁺_i−Q*_i(a_i).

**Proved.** Total expected loss is the expected sum of

    B_t + d′c_t − Σ k_i ξ_i − [Q_t(a_t)−Q_t(b)].

Expand A_t w_t=Σ x_i y_i and telescope the true action gaps. The bracket is at least κ|d|²/2. Target drift c_t is measurable by replay.

**Bounded under a premise.** If ξ is conditionally σ-sub-Gaussian, with probability ≥1−δ all gaps are bounded by

    [B_t]₊ + (|c_t| + σ √[λmax(J_t′A_t⁻¹J_t) log(det A_t/δ²)])²/(2κ).

Apply the Gaussian mixture martingale inequality, then complete the square. If every remaining return lies in a known interval of width H given its past, take σ=H/2. For expected loss, average the sum and add δH. At the first failed inequality the conditional expected remaining loss is at most H. A fitted residual alone certifies no such scale.

**Open.** B is the error in transferring lived corrections to the other command, including the error in the worth of its successors. My leading suspect in a stuck life is underpricing what a different landing lets later learning earn. Its size is unidentified. Only a one-sided bound on B_t for this contrast is needed. For example, if E(z,b)=(v+Jb)′β everywhere, its first two terms reduce to d′J_t′A_t⁻¹β. Even then the signed successor error must be small. The birth law must link entry, practice and recovery to later pay. Accurate motion on the old walk alone does not supply it.
