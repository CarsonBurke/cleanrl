import BamdpFar
import BamdpPace


/-!
# Facts don't age: links read again with today's acts

A body without chance. A lived link (key, pay, the place it led to) stays true; what gets old is only the act taken next. Here every link is read with the act that is best by the weights as they are now.

**The fixed point.**
* `best_fit`: some weights leave least wrong of all facts, each read with the act that is best by those same weights.
* `settles`: where one act is the best alone at each next place, they are a fixed point: the state that takes in the links under these acts ends at just them. So nothing has to be forgotten.
* `chase`: reading again and fitting afresh need not get there. With keys that can't hold the truth it can flip for ever, and then no choice of single acts is a fixed point.

**What it is worth.**
* `three`: a life lacks at most what its claims at birth were too low by along the better life, what its own acts brought less than claimed, and what claims fell by at the places it came to. A claim that is too high anywhere else costs nothing.
* `too_low`: the first of these is, at each act, at most what the state is wrong by along the key read with today's act.
* `doubt_and_gap`: that is bounded by the state's own doubt, the start, the misfit, **and the true loss of today's acts at the places the record led to**.
* `sure_wrong`: the state doesn't see the last one. It can agree with every fact, be as sure as one likes, and be wrong by the whole pay. Its doubt is about today's acts.

**When one write is enough.**
* `moves`: one more link moves a claim by at most `|e| √(c·P c) / (2 √v)`. Where each best act leads by more, no act changes.
* `stale`: an act that is out of date costs at most the product of two changes, of its key and of the weights.

What it does not say.
* That reading again can be done by a state of weights and doubt alone. It can't: two links with the same key under yesterday's acts and different ones under today's leave the same state. The facts have to be held.
* That `left` can be made least by local steps, or that a small rest means good acts. For keys with misfit it need not.
* `best_fit` may lie where two acts tie; then the fixed point needs both.
* Not new: this is least-squares policy iteration (Lagoudakis, Parr) with the residual of Bellman's equation made least instead of its projection (Baird; Antos, Szepesvári, Munos; Maillard and others). `three` is the performance difference. The order of the links not mattering, and mistakes being left over, are `BamdpFar.fit` and `BamdpFarAct.mistakes_are_left`.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace Reread
open Finset LifeList Matrix Far

/-! ### What wrong claims cost a life -/

section Ways
variable {S A : Type*} [Fintype A] [Nonempty A] {f : S → A → S} {r : S → A → ℝ}

/-- The claim of the best act. -/
noncomputable def top (q : A → ℝ) : ℝ := univ.sup' univ_nonempty q

lemma le_top (q : A → ℝ) (a : A) : q a ≤ top q := le_sup' q (mem_univ a)

/-- **Only three things cost.** `Q t n s a` is what is claimed at time `t` of act `a` at place `s` with `n` acts left; a life of `N` acts takes the best by its claims of the time. Against any other life from the same place (`p`, `b`) it lacks at most: what the claims at birth were too low by along that life; what its own acts brought less than claimed; and what the claims fell by at the places it came to. Claims too high anywhere else cost nothing. -/
theorem three (Q : ℕ → ℕ → S → A → ℝ) (h0 : ∀ t s a, Q t 0 s a = 0) (N : ℕ) (s p : ℕ → S) (a b : ℕ → A) (hs : ∀ t, s (t + 1) = f (s t) (a t)) (hp : ∀ t, p (t + 1) = f (p t) (b t)) (same : p 0 = s 0)
    (best : ∀ t < N, Q t (N - t) (s t) (a t) = top (Q t (N - t) (s t))) :
    let V := fun t n s => top (Q t n s)
    ∑ t ∈ range N, r (p t) (b t) - ∑ t ∈ range N, r (s t) (a t) ≤
      ∑ t ∈ range N, (r (p t) (b t) + V 0 (N - (t + 1)) (p (t + 1)) - Q 0 (N - t) (p t) (b t)) +
      ∑ t ∈ range N, (Q t (N - t) (s t) (a t) - (r (s t) (a t) + V t (N - (t + 1)) (s (t + 1)))) +
      ∑ t ∈ range N, (V t (N - (t + 1)) (s (t + 1)) - V (t + 1) (N - (t + 1)) (s (t + 1))) := by
  intro V
  have z : ∀ t s, V t 0 s = 0 := fun t s => by
    have : Q t 0 s = fun _ => 0 := funext (h0 t s)
    simp [V, top, this]
  have t1 := sum_range_sub (fun t => V 0 (N - t) (p t)) N
  have t2 := sum_range_sub (fun t => V t (N - t) (s t)) N
  simp only [Nat.sub_self, z, Nat.sub_zero, same] at t1 t2
  have h1 : ∑ t ∈ range N, (r (p t) (b t) + V 0 (N - (t + 1)) (p (t + 1)) - V 0 (N - t) (p t)) ≤ ∑ t ∈ range N, (r (p t) (b t) + V 0 (N - (t + 1)) (p (t + 1)) - Q 0 (N - t) (p t) (b t)) :=
    sum_le_sum fun t _ => sub_le_sub_left (le_top _ _) _
  have h2 : ∑ t ∈ range N, (Q t (N - t) (s t) (a t) - (r (s t) (a t) + V t (N - (t + 1)) (s (t + 1)))) = ∑ t ∈ range N, (V t (N - t) (s t) - (r (s t) (a t) + V t (N - (t + 1)) (s (t + 1)))) :=
    sum_congr rfl fun t ht => by rw [best t (mem_range.1 ht)]
  rw [h2]
  simp only [sum_sub_distrib, sum_add_distrib] at h1 t1 t2 ⊢
  linarith
end Ways

/-! ### Links read again with today's acts -/

section Fit
variable {k A : Type*} [Fintype k] [DecidableEq k] [Fintype A] [Nonempty A] {v : ℝ} {P0 : Matrix k k ℝ} {w0 : k → ℝ} {x : ℕ → k → ℝ} {y : ℕ → A → k → ℝ} {r : ℕ → ℝ}

/-- What the best act is claimed to bring at the place that link `t` led to; `y t b` is the key of act `b` there. -/
noncomputable def ahead' (y : ℕ → A → k → ℝ) (u : k → ℝ) (t : ℕ) : ℝ := top fun b => y t b ⬝ᵥ u

/-- How far weights `u` are from the start, and what they leave wrong of the `n` links lived, each read with the act that is best by `u` itself. -/
noncomputable def left (v : ℝ) (P0 : Matrix k k ℝ) (w0 : k → ℝ) (x : ℕ → k → ℝ) (y : ℕ → A → k → ℝ) (r : ℕ → ℝ) (n : ℕ) (u : k → ℝ) : ℝ :=
  Belief.energy P0 w0 u + v⁻¹ * ∑ t ∈ range n, (r t + ahead' y u t - x t ⬝ᵥ u) ^ 2

/-- The keys of the links under next acts `b`. -/
def link (x : ℕ → k → ℝ) (y : ℕ → A → k → ℝ) (b : ℕ → A) (t : ℕ) : k → ℝ := x t - y t (b t)

lemma energy_pos {P : Matrix k k ℝ} (hP : P.PosDef) (μ w : k → ℝ) : 0 ≤ Belief.energy P μ w := by
  have h := hP.inv.posSemidef.dotProduct_mulVec_nonneg (w - μ)
  rwa [star_trivial] at h

lemma cont_top : ∀ t, Continuous fun u : k → ℝ => ahead' y u t := fun t => by
  unfold ahead' top
  exact Continuous.finset_sup'_apply _ fun b _ => by unfold dotProduct; fun_prop

lemma cont_left (n : ℕ) : Continuous (left v P0 w0 x y r n) := by
  unfold left Belief.energy
  have h : ∀ t, Continuous fun u : k → ℝ => ahead' y u t := cont_top
  have d : ∀ c : k → ℝ, Continuous fun u : k → ℝ => c ⬝ᵥ u := fun c => by unfold dotProduct; fun_prop
  have h1 : Continuous fun u : k → ℝ => ∑ t ∈ range n, (r t + ahead' y u t - x t ⬝ᵥ u) ^ 2 := continuous_finsetSum (range n) fun t _ => by
    have := h t
    have := d (x t)
    fun_prop
  have h2 : Continuous fun u : k → ℝ => (u - w0) ⬝ᵥ P0⁻¹ *ᵥ (u - w0) := Continuous.dotProduct (by fun_prop) (Continuous.matrix_mulVec continuous_const (by fun_prop))
  exact h2.add (continuous_const.mul h1)

/-- **There is a best fit to the facts under its own acts.** -/
theorem best_fit (hv : 0 < v) (hP : P0.PosDef) (n : ℕ) : ∃ w, ∀ u, left v P0 w0 x y r n w ≤ left v P0 w0 x y r n u := by
  set J := left v P0 w0 x y r n with hJ
  have low : ∀ u, Belief.energy P0 w0 u ≤ J u := fun u => by rw [hJ, left]; have : 0 ≤ v⁻¹ * ∑ t ∈ range n, (r t + ahead' y u t - x t ⬝ᵥ u) ^ 2 := by positivity
                                                             linarith
  have near : ∀ u i, (u i - w0 i) ^ 2 ≤ P0 i i * Belief.energy P0 w0 u := fun u i => by
    have h := far_error (d := fun _ => 0) (r := fun _ => 0) (w0 := w0) hv hP u (Pi.single i 1) 0
    simp [told, cov, Matrix.mulVec_single] at h
    nlinarith [h]
  set K : Set (k → ℝ) := Set.pi Set.univ fun i => Set.Icc (w0 i - √(P0 i i * J w0)) (w0 i + √(P0 i i * J w0))
  have hK : IsCompact K := isCompact_univ_pi fun i => isCompact_Icc
  have inK : ∀ u, J u ≤ J w0 → u ∈ K := fun u hu i _ => by
    have h1 := (near u i).trans (mul_le_mul_of_nonneg_left ((low u).trans hu) (hP.diag_pos (i := i)).le)
    have h2 := abs_le.1 (Real.abs_le_sqrt h1)
    exact ⟨by linarith [h2.1], by linarith [h2.2]⟩
  obtain ⟨w, -, hw⟩ := hK.exists_isMinOn ⟨w0, inK w0 le_rfl⟩ (cont_left (v := v) (P0 := P0) (w0 := w0) (x := x) (y := y) (r := r) n).continuousOn
  refine ⟨w, fun u => ?_⟩
  by_cases hu : J u ≤ J w0
  · exact hw (inK u hu)
  · exact (hw (inK w0 le_rfl)).trans (not_le.1 hu).le

/-- **It is a fixed point of its own acting**, if at each next place one act `b t` is the best by it alone: the state that takes the links in one after the other, each read with those acts, ends at just these weights. -/
theorem settles (hv : 0 < v) (hP : P0.PosDef) {n : ℕ} {w : k → ℝ} (least : ∀ u, left v P0 w0 x y r n w ≤ left v P0 w0 x y r n u) (b : ℕ → A) (alone : ∀ t < n, ∀ c ≠ b t, y t c ⬝ᵥ w < y t (b t) ⬝ᵥ w) :
    told v P0 w0 (link x y b) r n = w := by
  set d := link x y b
  set ŵ := told v P0 w0 d r n with hŵ
  have held : ∀ u, (∀ t < n, ahead' y u t = y t (b t) ⬝ᵥ u) → left v P0 w0 x y r n u = ∑ t ∈ range n, (Belief.spread v (cov v P0 d t) (d t))⁻¹ * (r t - d t ⬝ᵥ told v P0 w0 d r t) ^ 2 + Belief.energy (cov v P0 d n) ŵ u := fun u hu => by
    rw [met hv hP, left]; congr 2
    exact sum_congr rfl fun t ht => by rw [hu t (mem_range.1 ht)]; simp only [d, link, sub_dotProduct]; ring
  have is_top : ∀ u, (∀ t < n, ∀ c, y t c ⬝ᵥ u ≤ y t (b t) ⬝ᵥ u) → ∀ t < n, ahead' y u t = y t (b t) ⬝ᵥ u := fun u hu t ht => le_antisymm (sup'_le univ_nonempty _ fun c _ => hu t ht c) (le_top (fun b => y t b ⬝ᵥ u) (b t))
  have dc : ∀ c : k → ℝ, Continuous fun s : ℝ => c ⬝ᵥ (w + s • (ŵ - w)) := fun c => by unfold dotProduct; fun_prop
  have ev : ∀ᶠ s : ℝ in nhds 0, ∀ t < n, ∀ c, y t c ⬝ᵥ (w + s • (ŵ - w)) ≤ y t (b t) ⬝ᵥ (w + s • (ŵ - w)) := by
    have : ∀ᶠ s : ℝ in nhds 0, ∀ t ∈ range n, ∀ c, y t c ⬝ᵥ (w + s • (ŵ - w)) ≤ y t (b t) ⬝ᵥ (w + s • (ŵ - w)) := by
      rw [Finset.eventually_all]
      intro t ht
      rw [Filter.eventually_all]
      intro c
      by_cases hc : c = b t
      · exact .of_forall fun s => by rw [hc]
      · refine ((dc _).continuousAt.eventually_lt (dc _).continuousAt ?_).mono fun s hs => hs.le
        simpa using alone t (mem_range.1 ht) c hc
    exact this.mono fun s hs t ht => hs t (mem_range.2 ht)
  obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff.1 ev
  set s := min (ε / 2) 1
  have s0 : 0 < s := lt_min (by linarith) one_pos
  have s1 : s ≤ 1 := min_le_right _ _
  have near := hball (y := s) (by rw [Real.dist_eq, sub_zero, abs_of_pos s0]; exact lt_of_le_of_lt (min_le_left _ _) (by linarith))
  have hc := cov_pos (φ := d) hv hP n
  have atw : ∀ t < n, ∀ c, y t c ⬝ᵥ w ≤ y t (b t) ⬝ᵥ w := fun t ht c => by
    by_cases hc : c = b t
    · rw [hc]
    · exact (alone t ht c hc).le
  have h1 := least (w + s • (ŵ - w))
  rw [held _ (is_top _ near), held w (is_top w atw)] at h1
  have h2 : Belief.energy (cov v P0 d n) ŵ (w + s • (ŵ - w)) = (1 - s) ^ 2 * Belief.energy (cov v P0 d n) ŵ w := by
    have : w + s • (ŵ - w) - ŵ = (1 - s) • (w - ŵ) := by ext i; simp; ring
    rw [Belief.energy, this, mulVec_smul, dotProduct_smul, smul_dotProduct, Belief.energy]; simp only [smul_eq_mul]; ring
  rw [h2] at h1
  have h3 := energy_pos hc ŵ w
  have h4 : Belief.energy (cov v P0 d n) ŵ w = 0 := by
    have h5 : (1 - s) ^ 2 < 1 := by nlinarith
    by_contra hne
    have : 0 < Belief.energy (cov v P0 d n) ŵ w := lt_of_le_of_ne h3 (Ne.symm hne)
    nlinarith
  by_contra hne
  have := hc.inv.dotProduct_mulVec_pos (sub_ne_zero.2 (Ne.symm hne))
  rw [star_trivial] at this
  exact absurd h4 this.ne'

/-- **What right weights lack under today's acts is what those acts truly lose.** `θ` claims right up to `μ` for the best acts. Then the claim along any `c` is off by at most the state's own doubt times the start, the misfit, and `gap t`: the true loss of today's act `b t` at the place link `t` led to. The state doesn't see `gap`. -/
theorem doubt_and_gap (hv : 0 < v) (hP : P0.PosDef) (θ c : k → ℝ) {μ : ℝ} (n : ℕ) (right : ∀ t < n, |r t + ahead' y θ t - x t ⬝ᵥ θ| ≤ μ) (b : ℕ → A) :
    let gap := fun t => ahead' y θ t - y t (b t) ⬝ᵥ θ
    (∀ t, 0 ≤ gap t) ∧ (c ⬝ᵥ (told v P0 w0 (link x y b) r n - θ)) ^ 2 ≤ (c ⬝ᵥ cov v P0 (link x y b) n *ᵥ c) * (Belief.energy P0 w0 θ + v⁻¹ * ∑ t ∈ range n, (gap t + μ) ^ 2) := by
  intro gap
  have g0 : ∀ t, 0 ≤ gap t := fun t => sub_nonneg.2 (le_top (fun b => y t b ⬝ᵥ θ) (b t))
  refine ⟨g0, (far_error hv hP θ c n).trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl (mul_le_mul_of_nonneg_left (sum_le_sum fun t ht => ?_) (inv_nonneg.2 hv.le))) ?_)⟩
  · have h1 := abs_le.1 (right t (mem_range.1 ht))
    have e : r t - link x y b t ⬝ᵥ θ = (r t + ahead' y θ t - x t ⬝ᵥ θ) - gap t := by simp only [link, sub_dotProduct, gap]; ring
    rw [e]; exact sq_le_sq' (by linarith [h1.1]) (by linarith [h1.2, g0 t])
  · have := (cov_pos (φ := link x y b) hv hP n).posSemidef.dotProduct_mulVec_nonneg c
    rwa [star_trivial] at this

/-- **How much too low a claim is**, at any link: at most what the state is wrong by along the key read with today's act. -/
theorem too_low {u θ x' : k → ℝ} {z : A → k → ℝ} {ρ μ : ℝ} (right : ρ + top (fun b => z b ⬝ᵥ θ) - x' ⬝ᵥ θ ≤ μ) (b : A) (hb : top (fun b => z b ⬝ᵥ u) = z b ⬝ᵥ u) :
    ρ + top (fun b => z b ⬝ᵥ u) - x' ⬝ᵥ u ≤ (x' - z b) ⬝ᵥ (θ - u) + μ := by
  have := le_top (fun b => z b ⬝ᵥ θ) b
  rw [hb, sub_dotProduct, dotProduct_sub, dotProduct_sub]; linarith

/-- **An act that is out of date costs the product of two changes**: that of the act and that of the weights. -/
theorem stale {u u' : k → ℝ} {z : A → k → ℝ} (b b' : A) (hb : top (fun b => z b ⬝ᵥ u) = z b ⬝ᵥ u) (hb' : top (fun b => z b ⬝ᵥ u') = z b' ⬝ᵥ u') :
    0 ≤ top (fun b => z b ⬝ᵥ u') - z b ⬝ᵥ u' ∧ top (fun b => z b ⬝ᵥ u') - z b ⬝ᵥ u' ≤ (z b' - z b) ⬝ᵥ (u' - u) := by
  have h1 := le_top (fun b => z b ⬝ᵥ u) b'
  have h2 := le_top (fun b => z b ⬝ᵥ u') b
  refine ⟨by linarith, ?_⟩
  rw [hb', sub_dotProduct, dotProduct_sub, dotProduct_sub]; linarith

/-- **When one write is enough.** One more link with error `e` moves a claim along `c` by at most `|e| √(c·P c) / (2 √v)`. If each best act at a next place leads by more than that along the difference of the two keys, no act changes and nothing has to be read again. -/
theorem moves {P : Matrix k k ℝ} (hv : 0 < v) (hP : P.PosDef) (c d : k → ℝ) (e : ℝ) : (c ⬝ᵥ (e • Belief.gain v P d)) ^ 2 ≤ e ^ 2 * (c ⬝ᵥ P *ᵥ c) / (4 * v) := by
  have nn : ∀ z : k → ℝ, 0 ≤ z ⬝ᵥ P *ᵥ z := fun z => by have := hP.posSemidef.dotProduct_mulVec_nonneg z; rwa [star_trivial] at this
  have sym : d ⬝ᵥ P *ᵥ c = c ⬝ᵥ P *ᵥ d := by
    rw [dotProduct_mulVec, ← mulVec_transpose, show Pᵀ = P by simpa using hP.isHermitian.eq, dotProduct_comm]
  have cs : (c ⬝ᵥ P *ᵥ d) ^ 2 ≤ (c ⬝ᵥ P *ᵥ c) * (d ⬝ᵥ P *ᵥ d) := by
    have h : ∀ t : ℝ, 0 ≤ (d ⬝ᵥ P *ᵥ d) * (t * t) + (2 * (c ⬝ᵥ P *ᵥ d)) * t + c ⬝ᵥ P *ᵥ c := fun t => by
      have := nn (c + t • d)
      simp only [mulVec_add, mulVec_smul, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, sym] at this
      linarith
    have := discrim_le_zero h
    rw [discrim] at this; linarith
  set D := d ⬝ᵥ P *ᵥ d
  have hD : 0 ≤ D := nn d
  have hs : 0 < Belief.spread v P d := by rw [Belief.spread]; linarith
  rw [Belief.gain, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul, le_div_iff₀ (by positivity)]
  have h1 : (4 * v) * D ≤ Belief.spread v P d ^ 2 := by rw [Belief.spread]; nlinarith [sq_nonneg (v - D)]
  have h2 : ((Belief.spread v P d)⁻¹) ^ 2 * ((4 * v) * D) ≤ 1 := by
    rw [inv_pow, inv_mul_le_iff₀ (by positivity)]; linarith
  have h3 := nn c
  calc (e * ((Belief.spread v P d)⁻¹ * (c ⬝ᵥ P *ᵥ d))) ^ 2 * (4 * v) = e ^ 2 * (((Belief.spread v P d)⁻¹) ^ 2 * (4 * v) * (c ⬝ᵥ P *ᵥ d) ^ 2) := by ring
    _ ≤ e ^ 2 * (((Belief.spread v P d)⁻¹) ^ 2 * (4 * v) * ((c ⬝ᵥ P *ᵥ c) * D)) := by gcongr
    _ = e ^ 2 * (c ⬝ᵥ P *ᵥ c) * (((Belief.spread v P d)⁻¹) ^ 2 * ((4 * v) * D)) := by ring
    _ ≤ e ^ 2 * (c ⬝ᵥ P *ᵥ c) * 1 := by gcongr
    _ = _ := mul_one _
end Fit

/-! ### Two small bodies -/

section Small

/-- **The fit can chase its tail.** One weight, one link with pay 1 and key 0, two acts at the next place with keys 1 and -1. Whichever of them the link is read with, the fit makes the other the better one. -/
theorem chase (b : Bool) : let y : ℕ → Bool → Unit → ℝ := fun _ b _ => if b then 1 else -1
    let w := told 1 1 0 (link (fun _ => 0) y fun _ => b) (fun _ => 1) 1
    y 0 b ⬝ᵥ w < y 0 (!b) ⬝ᵥ w := by
  cases b <;> simp [told, link, cov, Belief.gain, Belief.spread, dotProduct] <;> norm_num

/-- **A state can be sure and wrong.** Key 0: an act that leads to a place with two acts, key 1 pays 0, key 2 would pay 1 and isn't tried; its first claim is -1. The first two were lived `m` times each. The claims agree with every fact under today's acts, which are the best by them; the doubt at key 0 is at most `2 v / m`; the claim there is 0 and the truth 1. What isn't known shows at key 2 alone, with the doubt it was born with. -/
theorem sure_wrong {v : ℝ} (hv : 0 < v) {m : ℕ} (hm : 0 < m) :
    let x : Fin 3 → Fin 3 → ℝ := fun i => Pi.single i 1
    let d : ℕ → Fin 3 → ℝ := fun t => if t % 2 = 0 then x 0 - x 1 else x 1
    let P := cov v (1 : Matrix (Fin 3) (Fin 3) ℝ) d (2 * m)
    let w := told v 1 ![0, 0, -1] d (fun _ => 0) (2 * m)
    w = ![0, 0, -1] ∧ x 0 ⬝ᵥ P *ᵥ x 0 ≤ 2 * v / m ∧ x 2 ⬝ᵥ P *ᵥ x 2 = 1 := by
  intro x d P w
  have hm' : (0:ℝ) < m := by exact_mod_cast hm
  have z : ∀ t, d t 2 = 0 := fun t => by simp only [d]; split_ifs <;> simp [x]
  have hw : ∀ n, told v 1 ![0, 0, -1] d (fun _ => 0) n = ![0, 0, -1] := fun n => by
    induction n with
    | zero => rfl
    | succ n ih =>
      have : d n ⬝ᵥ ![0, 0, -1] = 0 := by simp [dotProduct, Fin.sum_univ_three, z]
      rw [told, ih, this]; simp
  have hP : ∀ n, cov v (1 : Matrix (Fin 3) (Fin 3) ℝ) d n *ᵥ x 2 = x 2 := fun n => by
    induction n with
    | zero => simp [cov]
    | succ n ih =>
      have : d n ⬝ᵥ x 2 = 0 := by simp [x, z]
      rw [cov, Pace.step_sub, sub_mulVec, vecMulVec_mulVec, ih, ← dotProduct_mulVec, ih, this]; simp
  refine ⟨hw _, ?_, by rw [hP]; simp [x]⟩
  have sum2 : ∀ (g : ℕ → Fin 3 → ℝ) n, ∑ t ∈ range (2 * n), g t = ∑ i ∈ range n, (g (2 * i) + g (2 * i + 1)) := fun g n => by
    induction n with
    | zero => simp
    | succ n ih => rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring, sum_range_succ, sum_range_succ, sum_range_succ, ih, add_assoc]
  have e : ∑ t ∈ range (2 * m), (1 / m : ℝ) • d t = x 0 := by
    rw [sum2]
    have : ∀ i, (1 / m : ℝ) • d (2 * i) + (1 / m : ℝ) • d (2 * i + 1) = (1 / m : ℝ) • x 0 := fun i => by
      rw [← smul_add]; simp only [d]; rw [ite_eq_left (by omega), ite_eq_right (by omega), sub_add_cancel]
    rw [sum_congr rfl fun i _ => this i, sum_const, card_range, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]; field_simp; simp
  have h := put_together (d := d) hv PosDef.one (x 0) (fun _ => (1 / m : ℝ)) (2 * m)
  rw [e, sub_self, zero_dotProduct, add_zero, sum_const, card_range, nsmul_eq_mul] at h
  refine h.trans (le_of_eq ?_)
  push_cast; field_simp
end Small
end Reread
end Bamdp

#print axioms Bamdp.Reread.three
#print axioms Bamdp.Reread.best_fit
#print axioms Bamdp.Reread.settles
#print axioms Bamdp.Reread.doubt_and_gap
#print axioms Bamdp.Reread.too_low
#print axioms Bamdp.Reread.stale
#print axioms Bamdp.Reread.moves
#print axioms Bamdp.Reread.chase
#print axioms Bamdp.Reread.sure_wrong
