# One critic of the cost still to come

**Aim.** Maximise ordinary pay to the real end. Write z=(place, physical age, B), with the remaining clock h separate. Let ρ(B) be the posterior mean of the best long-run pay rate of the true body. In the proof, K*_h=hρ−V*_h. With a common told rate and integrable bias span C, K*_h≥−C. It includes the price of learning. The command gap depends on r−K*⁺, since E_a ρ(B⁺)=ρ(B) for every act.

**Memory.** Keep the tape. One illustrative belief B=(M,P) is Gaussian on the whole fixed landing function, including its fixed miss. At input p=(place,command), observed landing Y, condition once

    L=P(·,p) P(p,p)†,    M⁺=M+L(Y−M(p)),    P⁺=P−L P(p,·).

An exact repeat adds no evidence. An impossible innovation refutes the law. Preserve B across resets. Use all changes in M,P in birth coordinates, including cross terms, tensored with fixed place and age features. The pay fit contracts them into its heads. Features, body law and initial ordering are premises. Persistence requires that failures can leave genuinely new opportunities within one body.

**Direct head.** Use λ=ρ only if known as a conditional expectation. Otherwise use λ=0, the identical ordering with K shifted by −hρ. Stars below use this same convention. No rate is installed. With κ=.2 from effort,

    k_h(z,b)=f_h(z)−κu_h(z)′b+κ|b|²/2 = k⁰_h(z,b)+c_h+φ_h(z,b)′w_h,
    φ_h=v_h(z)+J_h(z)b,     a_h=clip_box u_h(z),     K_h=k_h(z,a_h),     K₀=0.

The command is a direct read. Affine gross worth can miss a distant peak even for affine landings.

**After one row.** Refit all outputs h=1,…,turns left in increasing h. Every tape row i supplies its actual parent, pay and written child. This needs the conditional row and posterior write independent of the remaining budget given z,a. At each h leave the scalar level c_h free. Write φ_i=φ_h(z_i,a_i) and let bars denote tape means. Use minimum norm for the remaining coefficients only, with zero correction on an empty tape.

    y_i=λ(B_i)−r_i+K_{h−1}(z_i⁺)−k⁰_h(z_i,a_i),     X rows x_i′=(φ_i−φ̄)′,
    A=X′X,    w_h=A† X′(y−ȳ1),    c_h=ȳ−φ̄′w_h.

Each child fit is current and held fixed. The same row supplies dependent labels across h. Adding d to all labels shifts every prediction by d and leaves the command unchanged. Pay range R bounds h-turn standard deviation by hR/2 but determines no prior variance. **Size needs checking.** X₊′X₊≼A_{h−1} for the **centred** child features along the segment between two child fits suffices for nonexpansion in the centred Gram seminorms. This controls neither the shared level nor an unseen input. Errors can grow exponentially. Cost is up to one tape pass per h per write.

**Loss on the actual walk.** At the current h let b be the Bayes command for the proof only, d=a_h−b, Δ mean chosen minus b, E=k*_h−k⁰_h, l_i=x_i′A†J_h d. Define

    B_t=ΔE−Σ l_i E(z_i,a_i)+Σ l_i(K*_{h−1}−K_{h−1})(z_i⁺),
    ξ_i=λ(B_i)−r_i+K*_{h−1}(z_i⁺)−k*_h(z_i,a_i).

**Proved.** Life loss is the expected sum of B_t−Σ l_i ξ_i−[k_h(z,b)−k_h(z,a_h)]. The bracket is ≥κ|d|²/2. No stale term. **Bounded under a premise.** ξ vanishes on predictable rows, including exact repeats without a new reset draw. Let U contain all other rows. If |ξ_i|≤s_i there, the gap is at most

    [B_t]₊ + ‖X_U A† J_h‖op² Σ_{i∈U} s_i² /(2κ).

Use the rows of the already centred X in X_U. A narrow news range needs a law. **Open.** B_t transfers the birth correction and child errors to the unchosen command. Only its positive part needs a bound. My leading suspect is missed later pay unlocked by a different landing. Neither rank nor good one-step fit prices that. Under these limits the birth claim can only be stated as a premise and not derived for HalfCheetah.
