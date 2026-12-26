import BamdpKalmanHead
import BamdpNoChance

/-!
# One life, charged by the chance in it

`SecondHead.kalman_life` charges for the size of targets and, at every act, for the widest doubt. Here each act counts by how much chance it is told to have and how narrow the memory was before it.

* `learns_weighed`: the filter of `BamdpKalmanHead` pays `B²` a nat and `v |weights|²` on every record, `B` the chance in a target, if errors are weighed by the filter's own spread. No range of targets, no clipping.
* `So.far_eq`: what the rule here goes by is still the claim's squared error less that of the second head, each in units of its own spread. The rule (`cur`): of the claims within `E` of the memory live by the one with the highest rate; choose again once the memory has learned `τ` nats.
* `So.misled_life`: how seldom chance takes the memory `E` away from the mean targets of any claim: `card ι · exp(-(2/9) (E - 1 - 1.1 J))`, `J` the nats the life can learn (`So.nats_life`).
* `So.one_life_root`: loss at most `D (J/τ + 2) + 3/2 H J + √(6 e^τ E J (Vb + N ν)) + 3/2 e^τ E J B`, and the seldom case. `Vb`: the chance the life meets in the mean, squares added up. `So.life_by_worst`: `Vb = N β²`.
* `chance_life`: whoever acts, the variances of what a true claim says of the next state add up to `D² + 2 D M N` at most, `M` rate less pay, where the range alone gives `D² N`. `chance_own`: `D²/4 + D M N` while the claim is lived by. Both for claims that hold up to `ζ`.
* `So.life_by_pay`: hence `√(D N)` for `D √N`, if the chance told is within a factor `Λ` of that in the truth's own next state.
* `Gap.one_life`: with the rule of `BamdpNoChance` and room `B` for chance, its bound `(d + 2) D + d M` to the letter, if a claim that is wrong at an act is wrong there by more than `2 B`.

What it does not say. The learner is told `s`, a bound on the variance of the targets of EVERY claim at each act; `chance_life` speaks of the truth's only. Where some claim still in play has far more chance in its targets than the truth, `Λ` is large and `√(D N)` is lost.
As chance goes to nought `So.one_life_root` keeps `(D + H) J`, `J` about `d log N`, and not `d D`: a logarithm more than `NoChance`. Without the gap I have no bound that tends to `(d + 2) D`.
The truth is among the claims exactly (the life bounds take no `ζ`), claims and mean targets are linear in features that are told (a feature for each state and act always does, at `d` the number of these), and the class counts by its size, not by a prior.
Not new in kind: ellipsoids for linear bandits (Abbasi-Yadkori, Pal, Szepesvari 2011), regression weighed by variance with a floor that grows with width (Zhou, Gu, Szepesvari 2021; Zhou, Gu 2022), the sum of variances along a life (Lattimore, Hutter 2012; Azar, Osband, Munos 2017), seldom switching. Those are for episodes or a discount.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace LittleChance
open UntilWrong (Step World tot tot_nil tot_cons avg_le avg_const mean_le mean_add mean_mul mean_const)
open SecondHead (Claims mid luck off along luck_mean made_of_lived Made)

/-! ### The memory and the rule. They read the record and what the learner is told, nothing of the world. -/

/-- What the learner is told beside the claims: features `f`, how much chance an act has at most (`s` in the mean square, `B` at worst), the size `S` of squared weights.
`E` is how far a claim may be from the memory, `ν` a floor. -/
structure Told (X A k : Type*) where
  f : X → A → k → ℝ
  s : X → A → ℝ
  B : ℝ
  S : ℝ
  ν : ℝ
  E : ℝ

variable {X A O ι : Type*} [Fintype O] {k : Type*} [Fintype k] [DecidableEq k]

section Rule
variable (m : Told X A k) (c : Claims X A ι)

/-- What an act's outcome is worth to the memory: the chance in it, and more where the memory is still wide. -/
noncomputable def Told.level (P : Matrix k k ℝ) (x : X) (a : A) : ℝ := m.s x a + m.ν + m.B / 2 * √(m.E * (m.f x a ⬝ᵥ P *ᵥ m.f x a))

/-- The filter's coverage. The same for all claims. -/
noncomputable def Told.cover : List (Step X A) → Matrix k k ℝ
  | [] => m.S • 1
  | s :: R => Belief.stepP (m.level (Told.cover R) s.x s.a) (m.f s.x s.a) (Told.cover R)

noncomputable def Told.wide (R : List (Step X A)) (x : X) (a : A) : ℝ := m.f x a ⬝ᵥ m.cover R *ᵥ m.f x a
noncomputable def Told.lev (R : List (Step X A)) (x : X) (a : A) : ℝ := m.level (m.cover R) x a

/-- The filter's weights for the targets of claim `i`. -/
noncomputable def Told.weights (i : ι) : List (Step X A) → k → ℝ
  | [] => 0
  | s :: R => Told.weights i R + (c.target i s - m.f s.x s.a ⬝ᵥ Told.weights i R) • Belief.gain (m.lev R s.x s.a) (m.cover R) (m.f s.x s.a)

/-- What the memory has learned about the features, in nats. -/
noncomputable def Told.nats : List (Step X A) → ℝ := along fun R s => Real.log (1 + m.wide R s.x s.a / m.lev R s.x s.a)

/-- How far weights `u` are from what the memory holds of claim `i`, in the memory's own measure. -/
noncomputable def Told.far (i : ι) (u : k → ℝ) (R : List (Step X A)) : ℝ := Belief.energy (m.cover R) (m.weights c i R) u

variable (W : ι → k → ℝ) (pick : List (Step X A) → ι) (τ : ℝ)

/-- The claim lived by, what the memory knew when it was taken, and how often one was changed. A new one is taken once the memory has learned `τ` nats. -/
noncomputable def cur : List (Step X A) → ι × ℝ × ℕ
  | [] => (pick [], 0, 0)
  | s :: R => if m.nats (s :: R) < (cur R).2.1 + τ then cur R else (pick (s :: R), m.nats (s :: R), (cur R).2.2 + 1)

noncomputable def live (R : List (Step X A)) (x : X) : A := c.act (cur m pick τ R).1 x

/-- `pick` takes, of the claims the memory doesn't contradict, one with the highest rate. -/
def Picks (ε : ℝ) : Prop := ∀ R j, m.far c j (W j) R ≤ m.E → m.far c (pick R) (W (pick R)) R ≤ m.E ∧ c.rate j ≤ c.rate (pick R) + ε

lemma exists_pick [Fintype ι] [Nonempty ι] : ∃ pick, Picks m c W pick 0 := by
  classical
  have h : ∀ R : List (Step X A), ∃ i, ∀ j, m.far c j (W j) R ≤ m.E → m.far c i (W i) R ≤ m.E ∧ c.rate j ≤ c.rate i + 0 := fun R => by
    by_cases h : ∃ j, m.far c j (W j) R ≤ m.E
    · obtain ⟨j, hj⟩ := h
      obtain ⟨i, hi, hm⟩ := (univ.filter fun i => m.far c i (W i) R ≤ m.E).exists_max_image c.rate ⟨j, by simp [hj]⟩
      exact ⟨i, fun j hj => ⟨(mem_filter.1 hi).2, by rw [add_zero]; exact hm j (by simp [hj])⟩⟩
    · exact ⟨Classical.arbitrary ι, fun j hj => absurd ⟨j, hj⟩ h⟩
  choose p hp using h
  exact ⟨p, hp⟩
end Rule

/-! ### What the learner is told is so -/

/-- `F i` are the weights of the mean targets of claim `i`, `W i` those of the claim itself. The learner knows `W`, not `F`. -/
structure So (w : World X A O) (c : Claims X A ι) (m : Told X A k) (W F : ι → k → ℝ) : Prop where
  S_pos : 0 < m.S
  ν_pos : 0 < m.ν
  B_nonneg : 0 ≤ m.B
  E_big : 80 ≤ m.E
  s_nonneg : ∀ x a, 0 ≤ m.s x a
  claim : ∀ i x a, c.q i x a = m.f x a ⬝ᵥ W i
  mean : ∀ i x a, mid w c i x a = m.f x a ⬝ᵥ F i
  size : ∀ i, F i ⬝ᵥ F i ≤ m.S
  worst : ∀ i x a o, |luck w c i (w.step x a o)| ≤ m.B
  chance : ∀ i x a, ∑ o, w.p x a o * luck w c i (w.step x a o) ^ 2 ≤ m.s x a

section Memory
variable {w : World X A O} {c : Claims X A ι} {m : Told X A k} {W F : ι → k → ℝ}

lemma So.lev_ge (h : So w c m W F) (R) (x : X) (a : A) : m.s x a + m.ν ≤ m.lev R x a :=
  le_add_of_nonneg_right (mul_nonneg (div_nonneg h.B_nonneg zero_le_two) (Real.sqrt_nonneg _))

lemma So.lev_pos (h : So w c m W F) (R) (x : X) (a : A) : 0 < m.lev R x a := by
  linarith [h.lev_ge R x a, h.s_nonneg x a, h.ν_pos]

lemma So.cover_pos (h : So w c m W F) : ∀ R, (m.cover R).PosDef
  | [] => Matrix.PosDef.one.smul h.S_pos
  | s :: R => Belief.stepP_posDef (h.lev_pos R s.x s.a) (h.cover_pos R)

lemma So.wide_nonneg (h : So w c m W F) (R) (x : X) (a : A) : 0 ≤ m.wide R x a := Gaussian.form_nonneg (h.cover_pos R) _

lemma So.nat_nonneg (h : So w c m W F) (R) (x : X) (a : A) : 0 ≤ Real.log (1 + m.wide R x a / m.lev R x a) :=
  Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (h.wide_nonneg R x a) (h.lev_pos R x a).le))

lemma So.nats_nonneg (h : So w c m W F) (R) : 0 ≤ m.nats R := SecondHead.along_nonneg (fun R s => h.nat_nonneg R s.x s.a) R

lemma inv_unit {S : ℝ} (hS : 0 < S) : (S • (1 : Matrix k k ℝ))⁻¹ = S⁻¹ • 1 := by
  refine Matrix.inv_eq_right_inv ?_
  rw [smul_mul_smul_comm, one_mul, mul_inv_cancel₀ hS.ne', one_smul]

/-- One act: the distance grows by the error of `u` and falls by that of the filter, each in the units of its own spread. -/
lemma So.far_cons (h : So w c m W F) (i : ι) (u : k → ℝ) (s : Step X A) (R) :
    m.far c i u (s :: R) = m.far c i u R + (m.lev R s.x s.a)⁻¹ * (c.target i s - m.f s.x s.a ⬝ᵥ u) ^ 2
      - (m.lev R s.x s.a + m.wide R s.x s.a)⁻¹ * (c.target i s - m.f s.x s.a ⬝ᵥ m.weights c i R) ^ 2 := by
  have := Belief.bayes_step (φ := m.f s.x s.a) (h.lev_pos R s.x s.a) (h.cover_pos R) (m.weights c i R) u (c.target i s)
  simp only [Belief.spread] at this
  simp only [Told.far, Told.weights, Told.cover, Told.wide]
  exact (eq_sub_of_add_eq' this.symm)

lemma So.far_nil (h : So w c m W F) (i : ι) (u : k → ℝ) : m.far c i u [] = m.S⁻¹ * (u ⬝ᵥ u) := by
  simp [Told.far, Belief.energy, Told.cover, Told.weights, inv_unit h.S_pos, Matrix.smul_mulVec]

/-- **What the rule goes by is fault again**: squared error of the claim, less that of the second head, each prediction made before the act, each in units of its own spread. -/
theorem So.far_eq (h : So w c m W F) (i : ι) : ∀ R, m.far c i (W i) R = m.S⁻¹ * (W i ⬝ᵥ W i)
    + along (fun R s => (c.q i s.x s.a - c.target i s) ^ 2 / m.lev R s.x s.a - (m.f s.x s.a ⬝ᵥ m.weights c i R - c.target i s) ^ 2 / (m.lev R s.x s.a + m.wide R s.x s.a)) R
  | [] => by rw [h.far_nil]; simp [along]
  | s :: R => by rw [h.far_cons, h.far_eq i R]; simp only [along, h.claim]; ring

lemma So.far_nonneg (h : So w c m W F) (i : ι) (u) (R) : 0 ≤ m.far c i u R := Gaussian.form_nonneg (h.cover_pos R).inv _

/-- How much a direction `u` has shown, in the memory's measure. -/
noncomputable def Told.seen (m : Told X A k) (u : k → ℝ) (R : List (Step X A)) : ℝ := u ⬝ᵥ (m.cover R)⁻¹ *ᵥ u

lemma So.seen_nonneg (h : So w c m W F) (u) (R) : 0 ≤ m.seen u R := Gaussian.form_nonneg (h.cover_pos R).inv _

/-- Off by little so far in the memory's measure, off by little where the memory is narrow. -/
lemma So.reads (h : So w c m W F) (u) (R) (x : X) (a : A) : (m.f x a ⬝ᵥ u) ^ 2 ≤ m.wide R x a * m.seen u R := by
  have hP := (h.cover_pos R).inv
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp (h.cover_pos R).isUnit
  have e := Gaussian.form_sq_le hP (m.cover R *ᵥ m.f x a) u
  have e1 : (m.cover R)⁻¹ *ᵥ (m.cover R *ᵥ m.f x a) = m.f x a := by rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  rwa [Gaussian.symm_form hP, e1, dotProduct_comm u, dotProduct_comm (m.cover R *ᵥ m.f x a)] at e

lemma So.seen_cons (h : So w c m W F) (u) (s : Step X A) (R) : m.seen u (s :: R) = m.seen u R + (m.lev R s.x s.a)⁻¹ * (m.f s.x s.a ⬝ᵥ u) ^ 2 := by
  have hv : vecMulVec (m.f s.x s.a) (m.f s.x s.a) *ᵥ u = (m.f s.x s.a ⬝ᵥ u) • m.f s.x s.a := by
    ext i; simp only [mulVec, dotProduct, vecMulVec_apply, Pi.smul_apply, smul_eq_mul, sum_mul]; exact sum_congr rfl fun _ _ => by ring
  have e : m.level (m.cover R) s.x s.a = m.lev R s.x s.a := rfl
  rw [Told.seen, Told.cover, e, Belief.stepP_inv (h.lev_pos R s.x s.a) (h.cover_pos R), Matrix.add_mulVec, dotProduct_add, Matrix.smul_mulVec, hv, dotProduct_smul, dotProduct_smul,
    dotProduct_comm u (m.f s.x s.a), smul_eq_mul, smul_eq_mul, Told.seen]
  ring

/-- What a direction has shown grows no faster than the nats learned. -/
lemma So.seen_grows (h : So w c m W F) (u) (s : Step X A) (R) : m.seen u (s :: R) ≤ m.seen u R * Real.exp (Real.log (1 + m.wide R s.x s.a / m.lev R s.x s.a)) := by
  have hV := h.lev_pos R s.x s.a
  have hz := h.wide_nonneg R s.x s.a
  rw [h.seen_cons, Real.exp_log (by positivity)]
  have := mul_le_mul_of_nonneg_left (h.reads u R s.x s.a) (inv_pos.2 hV).le
  have e : m.seen u R * (1 + m.wide R s.x s.a / m.lev R s.x s.a) = m.seen u R + (m.lev R s.x s.a)⁻¹ * (m.wide R s.x s.a * m.seen u R) := by field_simp
  rw [e]; linarith

/-- Two weights near the memory are near each other. -/
lemma So.near (h : So w c m W F) {i : ι} {u u' : k → ℝ} {R} (h1 : m.far c i u R ≤ m.E) (h2 : m.far c i u' R ≤ m.E) : m.seen (u - u') R ≤ 4 * m.E := by
  have hP := (h.cover_pos R).inv
  have h3 := Gaussian.form_nonneg hP ((u - m.weights c i R) + (u' - m.weights c i R))
  have hs := Gaussian.symm_form hP (u - m.weights c i R) (u' - m.weights c i R)
  unfold Told.far Belief.energy at h1 h2
  rw [Told.seen, show u - u' = (u - m.weights c i R) - (u' - m.weights c i R) by abel]
  simp only [mulVec_add, mulVec_sub, dotProduct_add, dotProduct_sub, add_dotProduct, sub_dotProduct] at h1 h2 h3 hs ⊢
  linarith

/-- What there is to learn: a logarithm for each feature. -/
lemma So.nats_le [Nonempty k] (h : So w c m W F) {L : ℝ} (hL0 : 0 ≤ L) (hL : ∀ x a, m.f x a ⬝ᵥ m.f x a ≤ L) (R : List (Step X A)) :
    m.nats R ≤ Fintype.card k * Real.log (1 + R.length * L * m.S / (Fintype.card k * m.ν)) := by
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have hS := h.S_pos
  have hν := h.ν_pos
  have h1 : ∀ R, m.nats R = Fintype.card k * Real.log m.S - Real.log (m.cover R).det := by
    intro R
    induction R with
    | nil => simp [Told.nats, along, Told.cover, Real.log_pow]
    | cons s R ih =>
      have := Gaussian.logdet_step (φ := m.f s.x s.a) (h.lev_pos R s.x s.a) (h.cover_pos R)
      simp only [Told.nats, along, Told.cover, Told.wide, Told.lev] at ih this ⊢
      linarith
  have h2 : ∀ R : List (Step X A), (m.cover R)⁻¹.trace ≤ Fintype.card k / m.S + R.length * (L / m.ν) := by
    intro R
    induction R with
    | nil => simp [Told.cover, inv_unit hS, div_eq_inv_mul]
    | cons s R ih =>
      have e := Gaussian.trace_step (φ := m.f s.x s.a) (h.lev_pos R s.x s.a) (h.cover_pos R)
      have hV : m.ν ≤ m.lev R s.x s.a := by linarith [h.lev_ge R s.x s.a, h.s_nonneg s.x s.a]
      have : m.f s.x s.a ⬝ᵥ m.f s.x s.a / m.lev R s.x s.a ≤ L / m.ν := div_le_div₀ hL0 (hL _ _) hν hV
      simp only [Told.cover, Told.lev, List.length_cons] at e this ⊢
      rw [e]; push_cast; linarith
  have h3 := Gaussian.logdet_le_trace (h.cover_pos R).inv
  rw [det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv] at h3
  have ht := Gaussian.trace_inv_pos (h.cover_pos R)
  have h4 : Real.log ((m.cover R)⁻¹.trace / Fintype.card k) ≤ Real.log ((Fintype.card k / m.S + R.length * (L / m.ν)) / Fintype.card k) :=
    Real.log_le_log (by positivity) (div_le_div_of_nonneg_right (h2 R) hd.le)
  have h5 : Real.log m.S + Real.log ((Fintype.card k / m.S + R.length * (L / m.ν)) / Fintype.card k) = Real.log (1 + R.length * L * m.S / (Fintype.card k * m.ν)) := by
    rw [← Real.log_mul hS.ne' (by positivity)]; congr 1; field_simp
  rw [h1, ← h5, mul_add]
  have := mul_le_mul_of_nonneg_left h4 hd.le
  linarith

lemma So.nats_life [Nonempty k] (h : So w c m W F) {L : ℝ} (hL0 : 0 ≤ L) (hL : ∀ x a, m.f x a ⬝ᵥ m.f x a ≤ L) {N : ℕ} (R : List (Step X A)) (hR : R.length ≤ N) :
    m.nats R ≤ Fintype.card k * Real.log (1 + N * L * m.S / (Fintype.card k * m.ν)) := by
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have hS := h.S_pos
  have hν := h.ν_pos
  have hN : (R.length : ℝ) ≤ N := Nat.cast_le.2 hR
  refine (h.nats_le hL0 hL R).trans (mul_le_mul_of_nonneg_left (Real.log_le_log (by positivity) ?_) hd.le)
  gcongr
end Memory

/-! ### Chance -/

/-- A squared miss that is given back in full, and what chance adds to it. `m` is what the filter is off by, `z` its width, `V` its level of chance. -/
lemma one_bet {w : World X A O} {x : X} {a : A} {l : O → ℝ} {B E V z e s : ℝ} (h0 : ∑ o, w.p x a o * l o = 0) (hs : ∑ o, w.p x a o * l o ^ 2 ≤ s) (hl : ∀ o, |l o| ≤ B)
    (hV : 0 < V) (hz : 0 ≤ z) (hE : 80 ≤ E) (hsV : s ≤ V) (hB : 0 ≤ B) (hf : B / 2 * √(E * z) ≤ V) (he : e ^ 2 ≤ z * E) :
    ∑ o, w.p x a o * Real.exp (2 / 9 * (V⁻¹ * l o ^ 2 - (V + z)⁻¹ * (e + l o) ^ 2)) ≤ Real.exp (2 / 9 * (11 / 10 * (z / (V + z)))) := by
  have hU : 0 < V + z := by positivity
  set U := V + z with hUdef
  have hE0 : 0 < E := by linarith
  have hy := Real.sqrt_nonneg (E * z)
  have hy2 := Real.sq_sqrt (show 0 ≤ E * z by positivity)
  have hey : |e| ≤ √(E * z) := Real.abs_le_sqrt (by linarith)
  -- the two sizes that make the exponent small
  have hκ : B ^ 2 * z / (U * V) ≤ 1 / 20 := by
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    have h1 : (B / 2 * √(E * z)) ^ 2 ≤ V ^ 2 := pow_le_pow_left₀ (by positivity) hf 2
    have h2 : B ^ 2 * (E * z) ≤ 4 * V ^ 2 := by rw [mul_pow, hy2] at h1; linarith
    have h3 : B ^ 2 * z * 80 ≤ B ^ 2 * (E * z) := by nlinarith [mul_nonneg (sq_nonneg B) hz]
    nlinarith
  have hq : ∀ o, |2 * e * l o / U| ≤ 4 := fun o => by
    rw [abs_div, abs_of_pos hU, div_le_iff₀ hU, abs_mul, abs_mul, abs_two]
    have := mul_le_mul hey (hl o) (abs_nonneg _) hy
    nlinarith
  have hp : ∀ o, l o ^ 2 * z / (U * V) ≤ 1 / 20 := fun o => by
    refine le_trans ?_ hκ
    have : l o ^ 2 ≤ B ^ 2 := sq_le_sq' (abs_le.1 (hl o)).1 (abs_le.1 (hl o)).2
    gcongr
  have point : ∀ o, Real.exp (2 / 9 * (V⁻¹ * l o ^ 2 - U⁻¹ * (e + l o) ^ 2)) ≤
      Real.exp (-(2 / 9 * (e ^ 2 / U))) * (1 + 2 / 9 * (11 / 10 * (z / (U * V)) + e ^ 2 / U / V) * l o ^ 2 - 4 / 9 * (e / U) * l o) := fun o => by
    set p := l o ^ 2 * z / (U * V)
    set q := 2 * e * l o / U
    have hp0 : 0 ≤ p := by positivity
    have e1 : 2 / 9 * (V⁻¹ * l o ^ 2 - U⁻¹ * (e + l o) ^ 2) = -(2 / 9 * (e ^ 2 / U)) + 2 / 9 * (p - q) := by
      simp only [p, q, hUdef]; field_simp; ring
    rw [e1, Real.exp_add]
    refine mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le
    have hq' := abs_le.1 (hq o)
    have hp' := hp o
    have ht : |2 / 9 * (p - q)| ≤ 1 := abs_le.2 ⟨by linarith, by linarith⟩
    have hx := (abs_le.1 (Real.abs_exp_sub_one_sub_id_le ht)).2
    have hsq : (p - q) ^ 2 ≤ 9 * p ^ 2 + 9 / 8 * q ^ 2 := by nlinarith [sq_nonneg (8 * p + q)]
    have hpp : p ^ 2 ≤ 1 / 20 * p := by nlinarith
    have hqq : q ^ 2 ≤ 4 * (e ^ 2 / U / V * l o ^ 2) := by
      have : q ^ 2 = 4 * (e ^ 2 / U / U * l o ^ 2) := by simp only [q]; field_simp; ring
      rw [this]
      have : e ^ 2 / U / U ≤ e ^ 2 / U / V := div_le_div_of_nonneg_left (by positivity) hV (by linarith)
      nlinarith [sq_nonneg (l o)]
    have e2 : 1 + 2 / 9 * (11 / 10 * (z / (U * V)) + e ^ 2 / U / V) * l o ^ 2 - 4 / 9 * (e / U) * l o = 1 + 2 / 9 * (11 / 10 * p) + 2 / 9 * (e ^ 2 / U / V * l o ^ 2) - 2 / 9 * q := by
      simp only [p, q]; ring
    rw [e2]; nlinarith
  refine (avg_le point).trans ?_
  have e3 : ∀ o, w.p x a o * (Real.exp (-(2 / 9 * (e ^ 2 / U))) * (1 + 2 / 9 * (11 / 10 * (z / (U * V)) + e ^ 2 / U / V) * l o ^ 2 - 4 / 9 * (e / U) * l o)) =
      Real.exp (-(2 / 9 * (e ^ 2 / U))) * (w.p x a o + 2 / 9 * (11 / 10 * (z / (U * V)) + e ^ 2 / U / V) * (w.p x a o * l o ^ 2) - 4 / 9 * (e / U) * (w.p x a o * l o)) := fun o => by ring
  simp only [e3, ← mul_sum, sum_sub_distrib, sum_add_distrib]
  rw [w.one, h0]
  have h5 : 2 / 9 * (11 / 10 * (z / (U * V)) + e ^ 2 / U / V) * ∑ o, w.p x a o * l o ^ 2 ≤ 2 / 9 * (11 / 10 * (z / U) + e ^ 2 / U) := by
    refine (mul_le_mul_of_nonneg_left (hs.trans hsV) (by positivity)).trans (le_of_eq ?_)
    field_simp
  calc _ ≤ Real.exp (-(2 / 9 * (e ^ 2 / U))) * Real.exp (2 / 9 * (11 / 10 * (z / U) + e ^ 2 / U)) := by
        refine mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le
        have := Real.add_one_le_exp (2 / 9 * (11 / 10 * (z / U) + e ^ 2 / U))
        linarith
    _ = _ := by rw [← Real.exp_add]; congr 1; ring

section Chance
variable (w : World X A O) (c : Claims X A ι) (m : Told X A k) (W F : ι → k → ℝ)

/-- The memory has been near the mean targets of every claim, all life long. -/
def Sound : List (Step X A) → Prop
  | [] => True
  | s :: R => (∀ i, m.far c i (F i) (s :: R) ≤ m.E) ∧ Sound R

variable {w c m W F}

lemma So.sound (h : So w c m W F) : ∀ {R}, Sound c m F R → ∀ i, m.far c i (F i) R ≤ m.E
  | [], _, i => by
    rw [h.far_nil]
    have := mul_le_mul_of_nonneg_left (h.size i) (inv_pos.2 h.S_pos).le
    rw [inv_mul_cancel₀ h.S_pos.ne'] at this
    linarith [h.E_big]
  | _ :: _, hs, i => hs.1 i

/-- One act raises the mean of the bet by what the act teaches and no more, as long as the memory is near the mean targets. -/
lemma So.bet_step (h : So w c m W F) (i : ι) (x : X) (a : A) (R) (hR : m.far c i (F i) R ≤ m.E) :
    ∑ o, w.p x a o * Real.exp (2 / 9 * (m.far c i (F i) (w.step x a o :: R) - 11 / 10 * m.nats (w.step x a o :: R))) ≤ Real.exp (2 / 9 * (m.far c i (F i) R - 11 / 10 * m.nats R)) := by
  have hV := h.lev_pos R x a
  have hz := h.wide_nonneg R x a
  have hge := h.lev_ge R x a
  set V := m.lev R x a with hVd
  set z := m.wide R x a with hzd
  set e := m.f x a ⬝ᵥ m.weights c i R - m.f x a ⬝ᵥ F i with he
  have he2 : e ^ 2 ≤ z * m.E := by
    have h1 := h.reads (F i - m.weights c i R) R x a
    rw [dotProduct_sub] at h1
    have h2 : m.seen (F i - m.weights c i R) R = m.far c i (F i) R := rfl
    rw [h2] at h1
    have := mul_le_mul_of_nonneg_left hR hz
    rw [he]; linarith [show (m.f x a ⬝ᵥ m.weights c i R - m.f x a ⬝ᵥ F i) ^ 2 = (m.f x a ⬝ᵥ F i - m.f x a ⬝ᵥ m.weights c i R) ^ 2 by ring]
  have hf : m.B / 2 * √(m.E * z) ≤ V := by
    have : V = m.s x a + m.ν + m.B / 2 * √(m.E * z) := rfl
    linarith [h.s_nonneg x a, h.ν_pos]
  have hb := one_bet (luck_mean (w := w) (c := c) i x a) (h.chance i x a) (h.worst i x a) hV hz h.E_big (by linarith [h.ν_pos]) h.B_nonneg hf he2
  have hj : z / (V + z) ≤ Real.log (1 + z / V) := by
    have h := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + z / V by positivity)
    rwa [show 1 - (1 + z / V)⁻¹ = z / (V + z) by field_simp; ring] at h
  have e1 : ∀ o, w.p x a o * Real.exp (2 / 9 * (m.far c i (F i) (w.step x a o :: R) - 11 / 10 * m.nats (w.step x a o :: R))) =
      Real.exp (2 / 9 * (m.far c i (F i) R - 11 / 10 * m.nats R)) * Real.exp (-(2 / 9 * (11 / 10 * Real.log (1 + z / V)))) *
        (w.p x a o * Real.exp (2 / 9 * (V⁻¹ * luck w c i (w.step x a o) ^ 2 - (V + z)⁻¹ * (e + luck w c i (w.step x a o)) ^ 2))) := fun o => by
    have t : c.target i (w.step x a o) = m.f x a ⬝ᵥ F i - luck w c i (w.step x a o) := by rw [luck, ← h.mean i]; exact (sub_sub_cancel _ _).symm
    have n : m.nats (w.step x a o :: R) = Real.log (1 + z / V) + m.nats R := rfl
    rw [mul_left_comm, ← Real.exp_add, ← Real.exp_add, h.far_cons, n, t]
    congr 2
    simp only [World.step, ← hVd, ← hzd, he]
    ring
  simp only [e1, ← mul_sum]
  calc _ ≤ Real.exp (2 / 9 * (m.far c i (F i) R - 11 / 10 * m.nats R)) * Real.exp (-(2 / 9 * (11 / 10 * Real.log (1 + z / V)))) * Real.exp (2 / 9 * (11 / 10 * (z / (V + z)))) :=
        mul_le_mul_of_nonneg_left hb (by positivity)
    _ ≤ Real.exp (2 / 9 * (m.far c i (F i) R - 11 / 10 * m.nats R)) := by
        rw [mul_assoc, ← Real.exp_add]
        exact mul_le_of_le_one_right (Real.exp_pos _).le (Real.exp_le_one_iff.2 (by linarith))

open Classical in
noncomputable def misled (c : Claims X A ι) (m : Told X A k) (F : ι → k → ℝ) (R : List (Step X A)) : ℝ := if Sound c m F R then 0 else 1

variable [Fintype ι]

/-- **Chance seldom takes the memory far from the mean targets.** `J` nats at most are learned in the life. -/
theorem So.misled_le (h : So w c m W F) {N : ℕ} {J : ℝ} (hJ : ∀ R : List (Step X A), R.length ≤ N → m.nats R ≤ J) (π) : ∀ n R x, R.length + n = N → Sound c m F R →
    w.mean π (misled c m F) n R x ≤ ∑ i, Real.exp (2 / 9 * (m.far c i (F i) R - 11 / 10 * m.nats R)) * Real.exp (-(2 / 9 * (m.E - 11 / 10 * J)))
  | 0, R, x, _, hR => by simp only [World.mean, misled, ite_eq_left hR]; exact sum_nonneg fun i _ => by positivity
  | n + 1, R, x, hn, hR => by
    have hstep : ∑ o, w.p x (π R x) o * ∑ i, Real.exp (2 / 9 * (m.far c i (F i) (w.step x (π R x) o :: R) - 11 / 10 * m.nats (w.step x (π R x) o :: R))) * Real.exp (-(2 / 9 * (m.E - 11 / 10 * J)))
        ≤ ∑ i, Real.exp (2 / 9 * (m.far c i (F i) R - 11 / 10 * m.nats R)) * Real.exp (-(2 / 9 * (m.E - 11 / 10 * J))) := by
      simp only [mul_sum]
      rw [sum_comm]
      refine sum_le_sum fun i _ => ?_
      simp only [← mul_assoc, ← sum_mul]
      exact mul_le_mul_of_nonneg_right (h.bet_step i x (π R x) R (h.sound hR i)) (Real.exp_pos _).le
    refine le_trans (avg_le fun o => ?_) hstep
    by_cases hg : ∀ i, m.far c i (F i) (w.step x (π R x) o :: R) ≤ m.E
    · exact h.misled_le hJ π n _ _ (by simp only [List.length_cons]; omega) ⟨hg, hR⟩
    · push Not at hg
      obtain ⟨i, hi⟩ := hg
      have one : ∀ n R x, w.mean π (misled c m F) n R x ≤ 1 := by
        intro n
        induction n with
        | zero => intro R x; simp only [World.mean, misled]; split_ifs <;> norm_num
        | succ n ih => intro R x; exact (avg_le fun o => ih _ _).trans (avg_const _).le
      refine (one _ _ _).trans (le_trans ?_ (single_le_sum (fun i _ => by positivity) (mem_univ i)))
      rw [← Real.exp_add]
      refine Real.one_le_exp ?_
      have := hJ (w.step x (π R x) o :: R) (by simp only [List.length_cons]; omega)
      linarith

lemma So.misled_life (h : So w c m W F) {N : ℕ} {J : ℝ} (hJ : ∀ R : List (Step X A), R.length ≤ N → m.nats R ≤ J) (π) (x₀ : X) :
    w.mean π (misled c m F) N [] x₀ ≤ Fintype.card ι * Real.exp (-(2 / 9 * (m.E - 1 - 11 / 10 * J))) := by
  refine (h.misled_le hJ π N [] x₀ (by simp) trivial).trans ?_
  refine (sum_le_sum fun i _ => ?_).trans (by rw [sum_const, card_univ, nsmul_eq_mul])
  rw [← Real.exp_add]
  refine Real.exp_le_exp.2 ?_
  have h1 := mul_le_mul_of_nonneg_left (h.size i) (inv_pos.2 h.S_pos).le
  rw [inv_mul_cancel₀ h.S_pos.ne'] at h1
  have h2 : m.nats [] = 0 := rfl
  rw [h.far_nil, h2]; linarith
end Chance

/-! ### One life -/

/-- One act. `T E z` is what the claim lived by can be off by, squared, and `σ` the chance the act is told to have. -/
lemma act_size {z σ B E T o H η : ℝ} (hz : 0 ≤ z) (hσ : 0 < σ) (hB : 0 ≤ B) (hE : 0 < E) (hT : 1 ≤ T) (hη : 0 < η) (ho : o ^ 2 ≤ 4 * T * E * z) (hH : |o| ≤ H) :
    o ≤ η * σ + 3 / 2 * (T * E * (1 / η + B) + H) * Real.log (1 + z / (σ + B / 2 * √(E * z))) := by
  set y := √(E * z) with hyd
  have hy : 0 ≤ y := Real.sqrt_nonneg _
  have hy2 : y ^ 2 = E * z := Real.sq_sqrt (by positivity)
  have hV : 0 < σ + B / 2 * y := by positivity
  set V := σ + B / 2 * y with hVd
  have hr : 0 ≤ z / V := by positivity
  have hj := Real.le_log_one_add_of_nonneg hr
  set j := Real.log (1 + z / V)
  have hH0 : 0 ≤ H := (abs_nonneg o).trans hH
  have hj0 : 0 ≤ j := Real.log_nonneg (by linarith)
  rcases le_total z V with h | h
  · have hr1 : z / V ≤ 1 := (div_le_one hV).2 h
    have h1 : z ≤ 3 / 2 * j * V := by
      have : 2 / 3 * (z / V) ≤ 2 * (z / V) / (z / V + 2) := by rw [le_div_iff₀ (by positivity)]; nlinarith
      have : z / V ≤ 3 / 2 * j := by linarith
      rwa [div_le_iff₀ hV] at this
    set t := √T
    have ht2 : t ^ 2 = T := Real.sq_sqrt (by linarith)
    have ht1 : 1 ≤ t := Real.one_le_sqrt.2 hT
    set x := 2 * t * y with hx
    have hx0 : 0 ≤ x := by positivity
    have hyx : y ≤ x / 2 := by rw [hx]; nlinarith
    have hx2 : x ^ 2 = 4 * T * E * z := by rw [hx, mul_pow, mul_pow, ht2, hy2]; ring
    have hox : o ≤ x := (le_abs_self o).trans (abs_le_of_sq_le_sq (by rw [hx2]; exact ho) hx0)
    set a := η * σ with ha
    set b := 3 / 2 * T * E * j / η with hb
    set d := 3 / 2 * T * E * j * B with hd
    have ha0 : 0 ≤ a := by positivity
    have hb0 : 0 ≤ b := by positivity
    have hd0 : 0 ≤ d := by positivity
    have key : x ^ 2 ≤ 4 * a * b + d * x := by
      have e : 4 * a * b = 4 * T * E * (3 / 2 * j * σ) := by rw [ha, hb]; field_simp
      have h2 : 4 * T * E * z ≤ 4 * T * E * (3 / 2 * j * V) := mul_le_mul_of_nonneg_left h1 (by positivity)
      have h3 : 4 * T * E * (3 / 2 * j * V) = 4 * a * b + 2 * d * y := by rw [e, hd, hVd]; ring
      have h4 : 2 * d * y ≤ d * x := by nlinarith
      rw [hx2]; linarith
    have hxs : x ≤ a + b + d := by
      by_contra hc
      push Not at hc
      nlinarith [sq_nonneg (a - b), mul_nonneg (add_nonneg ha0 hb0) (sub_nonneg.2 hc.le), mul_nonneg hx0 (sub_nonneg.2 hc.le)]
    have e : 3 / 2 * (T * E * (1 / η + B) + H) * j = b + d + 3 / 2 * H * j := by rw [hb, hd]; ring
    rw [e]; linarith [mul_nonneg hH0 hj0]
  · have hr1 : 1 ≤ z / V := (one_le_div hV).2 h
    have : 2 / 3 ≤ 2 * (z / V) / (z / V + 2) := by rw [le_div_iff₀ (by positivity)]; linarith
    have h1 : 2 / 3 ≤ j := by linarith
    have h2 : 0 ≤ T * E * (1 / η + B) := by positivity
    have h3 : H ≤ 3 / 2 * H * j := by nlinarith
    have h4 : 0 ≤ η * σ := by positivity
    linarith [le_abs_self o, mul_nonneg h2 hj0]

section Life
variable {w : World X A O} {c : Claims X A ι} {m : Told X A k} {W F : ι → k → ℝ} {pick : List (Step X A) → ι} {τ ε D H η : ℝ} {i₀ : ι}

lemma So.off_eq (h : So w c m W F) (i : ι) (s : Step X A) : off w c i s = m.f s.x s.a ⬝ᵥ (W i - F i) := by rw [off, h.claim, h.mean, dotProduct_sub]

/-- The claim lived by: how far off it can be, what it promises, and how often it was changed. -/
lemma So.cur_spec (h : So w c m W F) (hτ : 0 < τ) (h0 : F i₀ = W i₀) (hp : Picks m c W pick ε) : ∀ R, Sound c m F R →
    m.seen (W (cur m pick τ R).1 - F (cur m pick τ R).1) R ≤ 4 * m.E * Real.exp (m.nats R - (cur m pick τ R).2.1) ∧ m.nats R < (cur m pick τ R).2.1 + τ ∧
    c.rate i₀ ≤ c.rate (cur m pick τ R).1 + ε ∧ ((cur m pick τ R).2.2 : ℝ) * τ ≤ (cur m pick τ R).2.1 ∧ (cur m pick τ R).2.1 ≤ m.nats R := by
  have fresh : ∀ R, Sound c m F R → m.seen (W (pick R) - F (pick R)) R ≤ 4 * m.E ∧ c.rate i₀ ≤ c.rate (pick R) + ε := fun R hR => by
    obtain ⟨h1, h2⟩ := hp R i₀ (h0 ▸ h.sound hR i₀)
    exact ⟨h.near h1 (h.sound hR _), h2⟩
  intro R
  induction R with
  | nil =>
    intro hR
    have n : m.nats [] = 0 := rfl
    simp only [cur, n, sub_zero, Real.exp_zero, mul_one, Nat.cast_zero, zero_mul, zero_add, le_refl, and_true]
    exact ⟨(fresh [] hR).1, hτ, (fresh [] hR).2⟩
  | cons s R ih =>
    intro hR
    obtain ⟨h1, h2, h3, h4, h5⟩ := ih hR.2
    have n : m.nats (s :: R) = Real.log (1 + m.wide R s.x s.a / m.lev R s.x s.a) + m.nats R := rfl
    have hj := h.nat_nonneg R s.x s.a
    unfold cur
    split_ifs with hf
    · refine ⟨(h.seen_grows _ s R).trans ((mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le).trans (le_of_eq ?_)), hf, h3, h4, by linarith⟩
      rw [mul_assoc, ← Real.exp_add, n]; congr 2; ring
    · push Not at hf
      refine ⟨?_, by simpa using hτ, (fresh _ hR).2, ?_, le_rfl⟩
      · simpa using (fresh _ hR).1
      · push_cast; linarith

/-- The chance in what the claims lived by were held against, added up. -/
noncomputable def lucks (w : World X A O) (c : Claims X A ι) (m : Told X A k) (pick : List (Step X A) → ι) (τ : ℝ) : List (Step X A) → ℝ := along fun R s => luck w c (cur m pick τ R).1 s

lemma lucks_mean : ∀ n R x, w.mean (live m c pick τ) (lucks w c m pick τ) n R x = lucks w c m pick τ R
  | 0, _, _ => rfl
  | n + 1, R, x => by
    simp only [World.mean, lucks_mean n]
    simp only [lucks, along, mul_add, sum_add_distrib, avg_const]
    rw [luck_mean, zero_add]

/-- What a nat about the features can cost. -/
noncomputable def price (m : Told X A k) (τ H η : ℝ) : ℝ := 3 / 2 * (Real.exp τ * m.E * (1 / η + m.B) + H)

lemma So.act_le (h : So w c m W F) (hτ : 0 < τ) (hη : 0 < η) (h0 : F i₀ = W i₀) (hp : Picks m c W pick ε) (hH : ∀ i s, |off w c i s| ≤ H) {R} (hR : Sound c m F R) (s : Step X A) :
    off w c (cur m pick τ R).1 s ≤ η * (m.s s.x s.a + m.ν) + price m τ H η * Real.log (1 + m.wide R s.x s.a / m.lev R s.x s.a) := by
  obtain ⟨h1, h2, -⟩ := h.cur_spec hτ h0 hp R hR
  have hE : 0 < m.E := by linarith [h.E_big]
  have hz := h.wide_nonneg R s.x s.a
  refine act_size hz (by linarith [h.s_nonneg s.x s.a, h.ν_pos]) h.B_nonneg hE (Real.one_le_exp hτ.le) hη ?_ (hH _ s)
  rw [h.off_eq]
  refine (h.reads _ R s.x s.a).trans ?_
  have h3 : Real.exp (m.nats R - (cur m pick τ R).2.1) ≤ Real.exp τ := Real.exp_le_exp.2 (by linarith)
  have h4 := mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left h3 (by positivity))) hz
  linarith

lemma So.short (h : So w c m W F) (hτ : 0 < τ) (hη : 0 < η) (h0 : F i₀ = W i₀) (hp : Picks m c W pick ε) (hH : ∀ i s, |off w c i s| ≤ H) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) {x₀ : X} :
    ∀ R x, Sound c m F R → w.Lived (live m c pick τ) x₀ R x →
    ∃ y, tot (fun s => c.rate i₀ - s.r) R ≤ R.length * (ε + η * m.ν) + η * tot (fun s => m.s s.x s.a) R + price m τ H η * m.nats R + lucks w c m pick τ R
      + c.v (cur m pick τ R).1 x - c.v (cur m pick τ R).1 y + D * (cur m pick τ R).2.2
  | [], x, _, _ => ⟨x, by simp [lucks, cur, Told.nats, along]⟩
  | s :: R, x, hS, hR => by
    obtain ⟨hR, o, hs, rfl⟩ := hR
    obtain ⟨y, hy⟩ := h.short hτ hη h0 hp hH hD R s.x hS.2 hR
    have hg := h.act_le hτ hη h0 hp hH hS.2 s
    have hr := (h.cur_spec hτ h0 hp R hS.2).2.2.1
    have ha : s.a = c.act (cur m pick τ R).1 s.x := by rw [hs]; rfl
    have hq : c.q (cur m pick τ R).1 s.x s.a = c.v (cur m pick τ R).1 s.x := by rw [ha]; rfl
    have hstep : tot (fun s => c.rate i₀ - s.r) (s :: R) ≤ (s :: R).length * (ε + η * m.ν) + η * tot (fun s => m.s s.x s.a) (s :: R) + price m τ H η * m.nats (s :: R) + lucks w c m pick τ (s :: R)
        + c.v (cur m pick τ R).1 s.y - c.v (cur m pick τ R).1 y + D * (cur m pick τ R).2.2 := by
      simp only [tot_cons, Told.nats, lucks, along, off, luck, Claims.target, hq, List.length_cons] at hy hg ⊢
      push_cast; linarith
    by_cases hf : m.nats (s :: R) < (cur m pick τ R).2.1 + τ
    · exact ⟨y, by rw [show cur m pick τ (s :: R) = cur m pick τ R by rw [cur, ite_eq_left hf]]; exact hstep⟩
    · refine ⟨s.y, ?_⟩
      have := hD (cur m pick τ R).1 s.y y
      rw [show cur m pick τ (s :: R) = (pick (s :: R), m.nats (s :: R), (cur m pick τ R).2.2 + 1) by rw [cur, ite_eq_right hf]]; push_cast; linarith

variable [Fintype ι]

/-- **One life, charged by the chance met.** `Vb` is the chance the life meets in the mean, squares added up. -/
theorem So.one_life (h : So w c m W F) (hτ : 0 < τ) (hη : 0 < η) (hε : 0 ≤ ε) (h0 : F i₀ = W i₀) (hp : Picks m c W pick ε) (hH : ∀ i s, |off w c i s| ≤ H) (hD : ∀ i x y, c.v i x - c.v i y ≤ D)
    {M J Vb : ℝ} (hM0 : 0 ≤ M) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) {N : ℕ} (hJ : ∀ R : List (Step X A), R.length ≤ N → m.nats R ≤ J) (x₀ : X)
    (hV : w.mean (live m c pick τ) (tot fun s => m.s s.x s.a) N [] x₀ ≤ Vb) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live m c pick τ) (tot Step.r) N [] x₀
      ≤ D * (J / τ + 2) + η * (Vb + N * m.ν) + price m τ H η * J + N * ε + N * (M + m.B) * (Fintype.card ι * Real.exp (-(2 / 9 * (m.E - 1 - 11 / 10 * J)))) := by
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have hoff : ∀ s, |off w c i₀ s| ≤ 0 := fun s => by rw [h.off_eq, h0, sub_self, dotProduct_zero, abs_zero]
  have hH0 : 0 ≤ H := (abs_nonneg _).trans (hH i₀ ⟨x₀, c.act i₀ x₀, 0, x₀⟩)
  have hE : 0 < m.E := by linarith [h.E_big]
  have hB := h.B_nonneg
  have hprice : 0 ≤ price m τ H η := by unfold price; positivity
  have hJ0 : 0 ≤ J := hJ [] (Nat.zero_le _)
  have hν := h.ν_pos
  have up := SecondHead.no_more hoff π (m := c.v i₀ x₀ - D) (fun y => by linarith [hD i₀ x₀ y]) N [] x₀
  have low : ∀ R x, R.length = N → w.Lived (live m c pick τ) x₀ R x →
      N * c.rate i₀ + -(D * (J / τ + 1) + N * (ε + η * m.ν) + price m τ H η * J) + (-1 * lucks w c m pick τ R + (-η * tot (fun s => m.s s.x s.a) R + -(N * (M + m.B)) * misled c m F R)) ≤ tot Step.r R := by
    intro R x hN hR
    have hsum : ∀ R : List (Step X A), tot (fun s => c.rate i₀ - s.r) R = R.length * c.rate i₀ - tot Step.r R := by
      intro R
      induction R with
      | nil => simp
      | cons s R ih => simp only [tot_cons, ih, List.length_cons]; push_cast; ring
    by_cases hS : Sound c m F R
    · obtain ⟨y, hy⟩ := h.short hτ hη h0 hp hH hD R x hS hR
      have h1 := hD (cur m pick τ R).1 x y
      obtain ⟨-, -, -, h4, h5⟩ := h.cur_spec hτ h0 hp R hS
      have h2 : ((cur m pick τ R).2.2 : ℝ) ≤ J / τ := by rw [le_div_iff₀ hτ]; linarith [hJ R hN.le]
      have h2 := mul_le_mul_of_nonneg_left h2 hD0
      have h3 := mul_le_mul_of_nonneg_left (hJ R hN.le) hprice
      rw [hsum, hN] at hy
      simp only [misled, ite_eq_left hS]
      linarith
    · have hpt : ∀ R x, w.Lived (live m c pick τ) x₀ R x → tot (fun s => c.rate i₀ - s.r) R - lucks w c m pick τ R ≤ R.length * (M + m.B) := by
        intro R
        induction R with
        | nil => intro x _; simp [lucks, along]
        | cons s R ih =>
          rintro x ⟨hR, o, hs, -⟩
          have h1 := ih _ hR
          have h2 : c.rate i₀ - s.r ≤ M := by rw [hs]; exact hM _ _ _
          have h3 := (abs_le.1 (hs ▸ h.worst (cur m pick τ R).1 s.x (live m c pick τ R s.x) o : |luck w c (cur m pick τ R).1 s| ≤ m.B)).1
          simp only [tot_cons, lucks, along, List.length_cons] at h1 ⊢; push_cast; linarith
      have h1 := hpt R x hR
      rw [hsum, hN] at h1
      have h2 : 0 ≤ D * (J / τ + 1) := by positivity
      have h3 : 0 ≤ price m τ H η * J := by positivity
      have h4 : 0 ≤ N * (ε + η * m.ν) := by positivity
      have h5 := mul_nonneg hη.le (UntilWrong.tot_nonneg (f := fun s : Step X A => m.s s.x s.a) (fun s => h.s_nonneg s.x s.a) R)
      simp only [misled, ite_eq_right hS]
      linarith
  have hm := mean_le N low N [] x₀ (by simp) rfl
  rw [mean_add, mean_const, mean_add, mean_add, mean_mul, mean_mul, mean_mul, lucks_mean] at hm
  have hbad := h.misled_life hJ (live m c pick τ) x₀
  have hl0 : lucks w c m pick τ [] = 0 := rfl
  rw [hl0] at hm
  simp only [tot_nil] at up
  have h1 := mul_le_mul_of_nonneg_left hbad (by positivity : 0 ≤ N * (M + m.B))
  have h2 := mul_le_mul_of_nonneg_left hV hη.le
  linarith

/-- The same with the best `η`, which only the bound knows of: the rule doesn't use it. -/
theorem So.one_life_root (h : So w c m W F) (hτ : 0 < τ) (hε : 0 ≤ ε) (h0 : F i₀ = W i₀) (hp : Picks m c W pick ε) (hH : ∀ i s, |off w c i s| ≤ H) (hD : ∀ i x y, c.v i x - c.v i y ≤ D)
    {M J Vb : ℝ} (hM0 : 0 ≤ M) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) {N : ℕ} (hN : 0 < N) (hJ0 : 0 < J) (hJ : ∀ R : List (Step X A), R.length ≤ N → m.nats R ≤ J) (x₀ : X) (hV0 : 0 ≤ Vb)
    (hV : w.mean (live m c pick τ) (tot fun s => m.s s.x s.a) N [] x₀ ≤ Vb) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live m c pick τ) (tot Step.r) N [] x₀
      ≤ D * (J / τ + 2) + 3 / 2 * H * J + √(6 * Real.exp τ * m.E * J * (Vb + N * m.ν)) + 3 / 2 * Real.exp τ * m.E * J * m.B + N * ε
        + N * (M + m.B) * (Fintype.card ι * Real.exp (-(2 / 9 * (m.E - 1 - 11 / 10 * J)))) := by
  have hE : 0 < m.E := by linarith [h.E_big]
  have hν := h.ν_pos
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hP : 0 < Vb + N * m.ν := by positivity
  set P := Vb + N * m.ν with hPd
  set Q := 6 * Real.exp τ * m.E * J with hQd
  have hQ : 0 < Q := by positivity
  set r := √(Q * P) with hrd
  have hr : 0 < r := Real.sqrt_pos.2 (by positivity)
  have hr2 : r * r = Q * P := Real.mul_self_sqrt (by positivity)
  have hb := h.one_life hτ (η := r / (2 * P)) (by positivity) hε h0 hp hH hD hM0 hM hJ x₀ hV π
  have e1 : r / (2 * P) * P = r / 2 := by field_simp
  have e2 : price m τ H (r / (2 * P)) * J = r / 2 + 3 / 2 * Real.exp τ * m.E * J * m.B + 3 / 2 * H * J := by
    have : 1 / (r / (2 * P)) * Q = 2 * r := by
      rw [one_div_div, div_mul_eq_mul_div, div_eq_iff hr.ne']; linarith
    have e : price m τ H (r / (2 * P)) * J = 1 / (r / (2 * P)) * Q / 4 + 3 / 2 * Real.exp τ * m.E * J * m.B + 3 / 2 * H * J := by rw [price, hQd]; ring
    rw [e, this]; ring
  rw [← hPd, e1, e2] at hb
  linarith
end Life

/-! ### How much chance a life can meet -/

section Spread
variable (w : World X A O) (c : Claims X A ι)

/-- The variance of what claim `i` says the next state is worth. -/
def spread (i : ι) (x : X) (a : A) : ℝ := ∑ o, w.p x a o * (c.v i (w.next x a o) - ∑ o', w.p x a o' * c.v i (w.next x a o')) ^ 2

variable {w c}

lemma spread_nonneg (i : ι) (x : X) (a : A) : 0 ≤ spread w c i x a := sum_nonneg fun o _ => mul_nonneg (w.pos x a o) (sq_nonneg _)

lemma spread_eq (i : ι) (x : X) (a : A) (z : ℝ) : spread w c i x a = ∑ o, w.p x a o * (c.v i (w.next x a o) - z) ^ 2 - (∑ o, w.p x a o * (c.v i (w.next x a o) - z)) ^ 2 := by
  have e : ∑ o, w.p x a o * (c.v i (w.next x a o) - z) = ∑ o, w.p x a o * c.v i (w.next x a o) - z := by simp only [mul_sub, sum_sub_distrib, avg_const]
  rw [e, spread]
  set t := ∑ o, w.p x a o * c.v i (w.next x a o) with ht
  have h1 : ∀ o, w.p x a o * (c.v i (w.next x a o) - t) ^ 2 = w.p x a o * (c.v i (w.next x a o) - z) ^ 2 - 2 * (t - z) * (w.p x a o * c.v i (w.next x a o)) + w.p x a o * (t ^ 2 - z ^ 2) := fun o => by ring
  simp only [h1, sum_add_distrib, sum_sub_distrib, ← mul_sum, avg_const, ← ht]
  ring

lemma worth_eq (i : ι) (x : X) (a : A) (z : ℝ) : ∑ o, w.p x a o * (c.v i (w.next x a o) - z) = mid w c i x a + c.rate i - ∑ o, w.p x a o * w.pay x a o - z := by
  have e : ∀ o, w.p x a o * c.target i (w.step x a o) = w.p x a o * w.pay x a o - w.p x a o * c.rate i + w.p x a o * c.v i (w.next x a o) := fun o => by simp only [Claims.target, World.step]; ring
  have : mid w c i x a = ∑ o, w.p x a o * w.pay x a o - c.rate i + ∑ o, w.p x a o * c.v i (w.next x a o) := by simp only [mid, e, sum_add_distrib, sum_sub_distrib, avg_const]
  simp only [mul_sub, sum_sub_distrib, avg_const]; linarith

/-- **Whoever acts, the chance in what the truth says of the next state adds up to the claim's spread times what the life could pay, and no more.** `2 K` is the spread, `μ` rate less mean pay of an act, `ζ` what the claim is off by. -/
theorem chance_met {i : ι} {K μ ζ z : ℝ} (hK : ∀ x, |c.v i x - z| ≤ K) (h0 : ∀ s, |off w c i s| ≤ ζ) (hμ : ∀ x a, c.rate i - ∑ o, w.p x a o * w.pay x a o ≤ μ) (hμ0 : 0 ≤ μ + ζ) (π : List (Step X A) → X → A) :
    ∀ n R x, w.mean π (tot fun s => spread w c i s.x s.a) n R x ≤ tot (fun s => spread w c i s.x s.a) R + n * (4 * K * (μ + ζ)) + (3 * K ^ 2 + 2 * K * (c.v i x - z) - (c.v i x - z) ^ 2)
  | 0, R, x => by
    have := abs_le.1 (hK x)
    simp only [World.mean, Nat.cast_zero, zero_mul, add_zero]; nlinarith
  | n + 1, R, x => by
    refine (avg_le fun o => chance_met hK h0 hμ hμ0 π n _ _).trans ?_
    set a := π R x
    have hc := spread_eq (w := w) (c := c) i x a z
    have hw := worth_eq (w := w) (c := c) i x a z
    have h1 : -ζ ≤ c.q i x a - mid w c i x a := (abs_le.1 (h0 ⟨x, a, 0, x⟩)).1
    have h2 : c.q i x a ≤ c.v i x := c.top i x a
    have h3 := hμ x a
    set u := c.v i x - z with hu
    set e := ∑ o, w.p x a o * (c.v i (w.next x a o) - z) with he
    have h4 : e ≤ u + (μ + ζ) := by linarith
    have hx := abs_le.1 (hK x)
    have he1 : -K ≤ e := (avg_const (w := w) (x := x) (a := a) (-K)).ge.trans (avg_le fun o => (abs_le.1 (hK _)).1)
    have he2 : e ≤ K := (avg_le fun o => (abs_le.1 (hK _)).2).trans (avg_const (w := w) (x := x) (a := a) K).le
    have key : 2 * K * e - e ^ 2 ≤ 2 * K * u - u ^ 2 + 4 * K * (μ + ζ) := by
      rcases le_total e u with h | h <;> nlinarith
    have e1 : ∀ o, w.p x a o * (tot (fun s => spread w c i s.x s.a) (w.step x a o :: R) + n * (4 * K * (μ + ζ)) + (3 * K ^ 2 + 2 * K * (c.v i (w.next x a o) - z) - (c.v i (w.next x a o) - z) ^ 2)) =
        w.p x a o * (spread w c i x a + tot (fun s => spread w c i s.x s.a) R + n * (4 * K * (μ + ζ)) + 3 * K ^ 2) + 2 * K * (w.p x a o * (c.v i (w.next x a o) - z)) - w.p x a o * (c.v i (w.next x a o) - z) ^ 2 := fun o => by
      simp only [tot_cons, World.step]; ring
    simp only [e1, sum_add_distrib, sum_sub_distrib, avg_const, ← mul_sum, ← he]
    push_cast; linarith

/-- Over a life of `N` acts: `(2 K)² + 2 (2 K) (μ + ζ) N`, not `(2 K)² N`. -/
theorem chance_life {i : ι} {K μ ζ z : ℝ} (hK : ∀ x, |c.v i x - z| ≤ K) (h0 : ∀ s, |off w c i s| ≤ ζ) (hμ : ∀ x a, c.rate i - ∑ o, w.p x a o * w.pay x a o ≤ μ) (hμ0 : 0 ≤ μ + ζ) (π : List (Step X A) → X → A) (N : ℕ) (x₀ : X) :
    w.mean π (tot fun s => spread w c i s.x s.a) N [] x₀ ≤ 4 * K ^ 2 + 4 * K * (μ + ζ) * N := by
  have h := chance_met hK h0 hμ hμ0 π N [] x₀
  rw [tot_nil] at h
  nlinarith [sq_nonneg (K - (c.v i x₀ - z))]

/-- While a claim is lived by, a quarter and a half of that. Here pay may be off the rate to either side by `μ`. -/
theorem chance_own {i : ι} {K μ ζ z : ℝ} (hK : ∀ x, |c.v i x - z| ≤ K) (h0 : ∀ s, |off w c i s| ≤ ζ) (hμ : ∀ x a, |c.rate i - ∑ o, w.p x a o * w.pay x a o| ≤ μ) {π : List (Step X A) → X → A} (hπ : ∀ R x, c.q i x (π R x) = c.v i x) :
    ∀ n R x, w.mean π (tot fun s => spread w c i s.x s.a) n R x ≤ tot (fun s => spread w c i s.x s.a) R + n * (2 * K * (μ + ζ)) + (K ^ 2 - (c.v i x - z) ^ 2)
  | 0, R, x => by
    have := abs_le.1 (hK x)
    simp only [World.mean, Nat.cast_zero, zero_mul, add_zero]; nlinarith
  | n + 1, R, x => by
    refine (avg_le fun o => chance_own hK h0 hμ hπ n _ _).trans ?_
    have hq := hπ R x
    set a := π R x
    have hc := spread_eq (w := w) (c := c) i x a z
    have hw := worth_eq (w := w) (c := c) i x a z
    have h1 : |c.q i x a - mid w c i x a| ≤ ζ := h0 ⟨x, a, 0, x⟩
    have h1 := abs_le.1 h1
    have h3 := abs_le.1 (hμ x a)
    set u := c.v i x - z with hu
    set e := ∑ o, w.p x a o * (c.v i (w.next x a o) - z) with he
    have hx := abs_le.1 (hK x)
    have he1 : -K ≤ e := (avg_const (w := w) (x := x) (a := a) (-K)).ge.trans (avg_le fun o => (abs_le.1 (hK _)).1)
    have he2 : e ≤ K := (avg_le fun o => (abs_le.1 (hK _)).2).trans (avg_const (w := w) (x := x) (a := a) K).le
    have h4 : |u - e| ≤ μ + ζ := abs_le.2 ⟨by linarith, by linarith⟩
    have key : u ^ 2 - e ^ 2 ≤ 2 * K * (μ + ζ) := by
      have h5 : |u + e| ≤ 2 * K := abs_le.2 ⟨by linarith, by linarith⟩
      calc u ^ 2 - e ^ 2 = (u + e) * (u - e) := by ring
        _ ≤ |(u + e) * (u - e)| := le_abs_self _
        _ = |u + e| * |u - e| := abs_mul _ _
        _ ≤ _ := mul_le_mul h5 h4 (abs_nonneg _) ((abs_nonneg _).trans h5)
    have e1 : ∀ o, w.p x a o * (tot (fun s => spread w c i s.x s.a) (w.step x a o :: R) + n * (2 * K * (μ + ζ)) + (K ^ 2 - (c.v i (w.next x a o) - z) ^ 2)) =
        w.p x a o * (spread w c i x a + tot (fun s => spread w c i s.x s.a) R + n * (2 * K * (μ + ζ)) + K ^ 2) - w.p x a o * (c.v i (w.next x a o) - z) ^ 2 := fun o => by
      simp only [tot_cons, World.step]; ring
    simp only [e1, sum_sub_distrib, avg_const]
    push_cast; linarith
end Spread

section Pay
variable {w : World X A O} {c : Claims X A ι} {m : Told X A k} {W F : ι → k → ℝ} {pick : List (Step X A) → ι} {τ ε D H : ℝ} {i₀ : ι} [Fintype ι]

/-- **`√(D N)` where there was `D √N`**, if the chance told is no more than `Λ` times that in the truth's own next state, and `κ`. -/
theorem So.life_by_pay (h : So w c m W F) (hτ : 0 < τ) (hε : 0 ≤ ε) (h0 : F i₀ = W i₀) (hp : Picks m c W pick ε) (hH : ∀ i s, |off w c i s| ≤ H) (hD : ∀ i x y, c.v i x - c.v i y ≤ D)
    {M J Λ κ z : ℝ} (hK : ∀ x, |c.v i₀ x - z| ≤ D / 2) (hΛ0 : 0 ≤ Λ) (hκ0 : 0 ≤ κ) (hΛ : ∀ x a, m.s x a ≤ Λ * spread w c i₀ x a + κ)
    (hM0 : 0 ≤ M) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) {N : ℕ} (hN : 0 < N) (hJ0 : 0 < J) (hJ : ∀ R : List (Step X A), R.length ≤ N → m.nats R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live m c pick τ) (tot Step.r) N [] x₀
      ≤ D * (J / τ + 2) + 3 / 2 * H * J + √(6 * Real.exp τ * m.E * J * (Λ * (D ^ 2 + 2 * D * M * N) + N * κ + N * m.ν)) + 3 / 2 * Real.exp τ * m.E * J * m.B + N * ε
        + N * (M + m.B) * (Fintype.card ι * Real.exp (-(2 / 9 * (m.E - 1 - 11 / 10 * J)))) := by
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  refine h.one_life_root hτ hε h0 hp hH hD hM0 hM hN hJ0 hJ x₀ (by positivity) ?_ π
  have hoff : ∀ s, |off w c i₀ s| ≤ 0 := fun s => by rw [h.off_eq, h0, sub_self, dotProduct_zero, abs_zero]
  have hμ : ∀ x a, c.rate i₀ - ∑ o, w.p x a o * w.pay x a o ≤ M := fun x a => by
    have := (avg_le (w := w) (x := x) (a := a) fun o => hM x a o).trans (avg_const M).le
    simpa only [mul_sub, sum_sub_distrib, avg_const] using this
  have h1 := chance_life hK hoff hμ (by linarith) (live m c pick τ) N x₀
  have hle : ∀ R : List (Step X A), tot (fun s => m.s s.x s.a) R ≤ Λ * tot (fun s => spread w c i₀ s.x s.a) R + R.length * κ := by
    intro R
    induction R with
    | nil => simp
    | cons s R ih => have := hΛ s.x s.a; simp only [tot_cons, List.length_cons]; push_cast; linarith
  have h2 := mean_le (w := w) (π := live m c pick τ) (x₀ := x₀) (F := tot fun s => m.s s.x s.a) (G := fun R => Λ * tot (fun s => spread w c i₀ s.x s.a) R + N * κ) N (fun R x hR _ => by rw [← hR]; exact hle R) N [] x₀ (by simp) rfl
  rw [mean_add (F := fun R => Λ * tot (fun s => spread w c i₀ s.x s.a) R) (G := fun _ => N * κ), mean_mul, mean_const] at h2
  have h3 := mul_le_mul_of_nonneg_left h1 hΛ0
  refine h2.trans (by linarith)

/-- With no more told than the worst chance `β`: it is the chance in targets that counts and not their size. -/
theorem So.life_by_worst (h : So w c m W F) (hτ : 0 < τ) (hε : 0 ≤ ε) (h0 : F i₀ = W i₀) (hp : Picks m c W pick ε) (hH : ∀ i s, |off w c i s| ≤ H) (hD : ∀ i x y, c.v i x - c.v i y ≤ D)
    {M J β : ℝ} (hβ : ∀ x a, m.s x a ≤ β ^ 2) (hM0 : 0 ≤ M) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) {N : ℕ} (hN : 0 < N) (hJ0 : 0 < J) (hJ : ∀ R : List (Step X A), R.length ≤ N → m.nats R ≤ J)
    (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live m c pick τ) (tot Step.r) N [] x₀
      ≤ D * (J / τ + 2) + 3 / 2 * H * J + √(6 * Real.exp τ * m.E * J * (N * β ^ 2 + N * m.ν)) + 3 / 2 * Real.exp τ * m.E * J * m.B + N * ε
        + N * (M + m.B) * (Fintype.card ι * Real.exp (-(2 / 9 * (m.E - 1 - 11 / 10 * J)))) := by
  refine h.one_life_root hτ hε h0 hp hH hD hM0 hM hN hJ0 hJ x₀ (by positivity) ?_ π
  have hle : ∀ R : List (Step X A), tot (fun s => m.s s.x s.a) R ≤ R.length * β ^ 2 := by
    intro R
    induction R with
    | nil => simp
    | cons s R ih => have := hβ s.x s.a; simp only [tot_cons, List.length_cons]; push_cast; linarith
  have h2 := mean_le (w := w) (π := live m c pick τ) (x₀ := x₀) (F := tot fun s => m.s s.x s.a) (G := fun _ => N * β ^ 2) N (fun R x hR _ => by rw [← hR]; exact hle R) N [] x₀ (by simp) rfl
  rwa [mean_const] at h2
end Pay

/-! ### The Kalman head by chance, on every record -/

section Head
variable {w : World X A O} {c : Claims X A ι} {f : X → A → k → ℝ} {v B S : ℝ}

/-- The width of `SecondHead.filter`, over `v`. -/
noncomputable def ratio (c : Claims X A ι) (f : X → A → k → ℝ) (v : ℝ) (i : ι) (R : List (Step X A)) (s : Step X A) : ℝ := f s.x s.a ⬝ᵥ (SecondHead.filter c f v i R).1 *ᵥ f s.x s.a / v

/-- **What the filter pays to learn is `B²` a nat and `v` times the squared weights, on every record**, if each act counts by how narrow the filter was before it. No clipping, no range of targets. -/
theorem learns_weighed (hv : 0 < v) {i : ι} {V : k → ℝ} (hV : ∀ x a, mid w c i x a = f x a ⬝ᵥ V) (hB : ∀ x a o, |luck w c i (w.step x a o)| ≤ B) : ∀ {R : List (Step X A)}, Made w R →
    along (fun R s => (1 + ratio c f v i R s)⁻¹ * ((f s.x s.a ⬝ᵥ (SecondHead.filter c f v i R).2 - c.target i s) ^ 2 - luck w c i s ^ 2)) R + v * Belief.energy (SecondHead.filter c f v i R).1 (SecondHead.filter c f v i R).2 V
      ≤ v * (V ⬝ᵥ V) + B ^ 2 * -Real.log (SecondHead.filter c f v i R).1.det
  | [], _ => by simp [along, SecondHead.filter, Belief.energy]
  | s :: R, hm => by
    have ih := learns_weighed hv hV hB (R := R) fun t ht => hm t (List.mem_cons_of_mem _ ht)
    obtain ⟨o, ho⟩ := hm s List.mem_cons_self
    have hl : luck w c i s ^ 2 ≤ B ^ 2 := by
      have := abs_le.1 (hB s.x s.a o); rw [← ho] at this; exact sq_le_sq' this.1 this.2
    have ht : c.target i s - f s.x s.a ⬝ᵥ V = -luck w c i s := by rw [luck, hV]; ring
    have hP := SecondHead.filter_pos (c := c) (f := f) (i := i) hv R
    have hs := Belief.spread_pos (φ := f s.x s.a) hv hP
    have hstep := Belief.bayes_step (φ := f s.x s.a) hv hP (SecondHead.filter c f v i R).2 V (c.target i s)
    have hdet := Gaussian.logdet_step (φ := f s.x s.a) hv hP
    have hw := Gaussian.form_nonneg hP (f s.x s.a)
    rw [ht] at hstep
    simp only [along, SecondHead.filter, ratio] at ih ⊢
    set P := (SecondHead.filter c f v i R).1
    set μ := (SecondHead.filter c f v i R).2
    set φ := f s.x s.a
    set z := φ ⬝ᵥ P *ᵥ φ
    set y := c.target i s
    set l := luck w c i s
    have hS : Belief.spread v P φ = v + z := rfl
    rw [hS] at hstep hs
    have h1 : z / (v + z) ≤ Real.log (1 + z / v) := by
      have h := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + z / v by positivity)
      rwa [show 1 - (1 + z / v)⁻¹ = z / (v + z) by field_simp; ring] at h
    have h2 : l ^ 2 * (z / (v + z)) ≤ B ^ 2 * Real.log (1 + z / v) := mul_le_mul hl h1 (by positivity) (sq_nonneg B)
    have h3 := congrArg (v * ·) hstep
    simp only [mul_add, ← mul_assoc, mul_inv_cancel₀ hv.ne', one_mul] at h3
    have e1 : (1 + z / v)⁻¹ * ((φ ⬝ᵥ μ - y) ^ 2 - l ^ 2) = v * (v + z)⁻¹ * (y - φ ⬝ᵥ μ) ^ 2 - l ^ 2 + l ^ 2 * (z / (v + z)) := by field_simp; ring
    have h4 : B ^ 2 * -Real.log (Belief.stepP v φ P).det = B ^ 2 * -Real.log P.det + B ^ 2 * Real.log (1 + z / v) := by rw [← hdet]; ring
    rw [e1, h4]
    linarith
end Head

/-! ### Chance too small to hide a wrong claim -/

namespace Gap
section Rule
variable (c : Claims X A ι) (B : ℝ) (pick : List (Step X A) → ι)

/-- Never off by more than chance can be. -/
def Holds (i : ι) (R : List (Step X A)) : Prop := ∀ s ∈ R, |c.q i s.x s.a - c.target i s| ≤ B

open Classical in
/-- `NoChance.cur` with room for chance: the claim lived by, and how often one was given up. -/
noncomputable def cur : List (Step X A) → ι × ℕ
  | [] => (pick [], 0)
  | s :: R => if |c.q (cur R).1 s.x s.a - c.target (cur R).1 s| ≤ B then cur R else (pick (s :: R), (cur R).2 + 1)

noncomputable def live (R : List (Step X A)) (x : X) : A := c.act (cur c B pick R).1 x
end Rule

variable {w : World X A O} {c : Claims X A ι} {B D M ε : ℝ} {pick : List (Step X A) → ι} {f : X → A → k → ℝ} {V : ι → k → ℝ} {i₀ : ι}

lemma err_eq (i : ι) (s : Step X A) : c.q i s.x s.a - c.target i s = off w c i s + luck w c i s := by simp only [off, luck]; ring

/-- With a gap an act shows a claim wrong just when it is. -/
lemma shows (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B) (hg : ∀ i s, off w c i s = 0 ∨ 2 * B < |off w c i s|) {s : Step X A} (hs : ∃ o, s = w.step s.x s.a o) (i : ι) :
    |c.q i s.x s.a - c.target i s| ≤ B ↔ off w c i s = 0 := by
  obtain ⟨o, ho⟩ := hs
  have h1 : |luck w c i s| ≤ B := by have := hl i s.x s.a o; rwa [← ho] at this
  rw [err_eq (w := w)]
  refine ⟨fun h => (hg i s).resolve_right fun h2 => ?_, fun h => by rw [h, zero_add]; exact h1⟩
  have := abs_sub_abs_le_abs_sub (off w c i s) (-luck w c i s)
  rw [abs_neg, sub_neg_eq_add] at this
  linarith

lemma true_holds (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B) (h0 : ∀ s, off w c i₀ s = 0) {R : List (Step X A)} (hR : Made w R) : Holds c B i₀ R := fun s hs => by
  obtain ⟨o, ho⟩ := hR s hs
  rw [err_eq (w := w), h0, zero_add]
  have := hl i₀ s.x s.a o; rwa [← ho] at this

lemma cur_spec (hp : ∀ R j, Holds c B j R → Holds c B (pick R) R ∧ c.rate j ≤ c.rate (pick R) + ε) : ∀ R, Holds c B i₀ R →
    Holds c B (cur c B pick R).1 R ∧ c.rate i₀ ≤ c.rate (cur c B pick R).1 + ε
  | [], h => hp [] _ h
  | s :: R, h => by
    have ih := cur_spec hp R fun t ht => h t (List.mem_cons_of_mem _ ht)
    unfold cur
    split_ifs with he
    · refine ⟨fun t ht => ?_, ih.2⟩
      rcases List.mem_cons.1 ht with rfl | ht
      · exact he
      · exact ih.1 t ht
    · exact hp _ _ h

lemma given_up_le (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B) (hg : ∀ i s, off w c i s = 0 ∨ 2 * B < |off w c i s|) (hf : ∀ i s, off w c i s = f s.x s.a ⬝ᵥ V i) (h0 : ∀ s, off w c i₀ s = 0)
    (hp : ∀ R j, Holds c B j R → Holds c B (pick R) R ∧ c.rate j ≤ c.rate (pick R) + ε) :
    ∀ R, Made w R → (cur c B pick R).2 ≤ Module.finrank ℝ (NoChance.shown f R)
  | [], _ => Nat.zero_le _
  | s :: R, hR => by
    have hR' : Made w R := fun t ht => hR t (List.mem_cons_of_mem _ ht)
    have ih := given_up_le hl hg hf h0 hp R hR'
    have hle : NoChance.shown f R ≤ NoChance.shown f (s :: R) := Submodule.span_mono fun u ⟨t, ht, hu⟩ => ⟨t, List.mem_cons_of_mem _ ht, hu⟩
    unfold cur
    split_ifs with he
    · exact ih.trans (Submodule.finrank_mono hle)
    · refine Nat.succ_le_of_lt (lt_of_le_of_lt ih (Submodule.finrank_lt_finrank_of_lt (lt_of_le_of_ne hle fun heq => he ((shows hl hg (hR s List.mem_cons_self) _).2 ?_))))
      let φ : (k → ℝ) →ₗ[ℝ] ℝ := { toFun := fun u => u ⬝ᵥ V (cur c B pick R).1, map_add' := fun u v => add_dotProduct _ _ _, map_smul' := fun m u => smul_dotProduct _ _ _ }
      have hker : NoChance.shown f R ≤ LinearMap.ker φ := Submodule.span_le.2 fun u ⟨t, ht, hu⟩ => by
        have h1 := (shows hl hg (hR' t ht) _).1 ((cur_spec hp R (true_holds hl h0 hR')).1 t ht)
        rw [hf] at h1
        rw [hu]; exact h1
      have hmem : f s.x s.a ∈ NoChance.shown f R := heq ▸ Submodule.subset_span ⟨s, List.mem_cons_self, rfl⟩
      rw [hf]
      exact hker hmem

open Classical in
/-- Chance in what an act is charged with: the claim's luck where the claim holds, the luck in pay where it is wrong. -/
noncomputable def lucks (w : World X A O) (c : Claims X A ι) (B : ℝ) (pick : List (Step X A) → ι) : List (Step X A) → ℝ :=
  along fun R s => if off w c (cur c B pick R).1 s = 0 then luck w c (cur c B pick R).1 s else ∑ o, w.p s.x s.a o * w.pay s.x s.a o - s.r

lemma lucks_mean : ∀ n R x, w.mean (live c B pick) (lucks w c B pick) n R x = lucks w c B pick R
  | 0, _, _ => rfl
  | n + 1, R, x => by
    simp only [World.mean, lucks_mean n]
    simp only [lucks, along, mul_add, sum_add_distrib, avg_const]
    rw [add_eq_right]
    set a := live c B pick R x
    by_cases h : off w c (cur c B pick R).1 ⟨x, a, 0, x⟩ = 0
    · have h' : ∀ o, off w c (cur c B pick R).1 (w.step x a o) = 0 := fun _ => h
      simp only [h', ite_true]; exact luck_mean _ _ _
    · have h' : ∀ o, ¬ off w c (cur c B pick R).1 (w.step x a o) = 0 := fun _ => h
      simp only [h', ite_false]
      simp only [World.step, mul_sub, sum_sub_distrib, avg_const, sub_self]

lemma short (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B) (hg : ∀ i s, off w c i s = 0 ∨ 2 * B < |off w c i s|) (h0 : ∀ s, off w c i₀ s = 0)
    (hp : ∀ R j, Holds c B j R → Holds c B (pick R) R ∧ c.rate j ≤ c.rate (pick R) + ε) (hD : ∀ i x y, c.v i x - c.v i y ≤ D)
    (hM : ∀ i x a, off w c i ⟨x, a, 0, x⟩ ≠ 0 → c.rate i - ∑ o, w.p x a o * w.pay x a o ≤ M) {x₀ : X} :
    ∀ R x, w.Lived (live c B pick) x₀ R x → ∃ y, R.length * c.rate i₀ - tot Step.r R ≤ R.length * ε + lucks w c B pick R
      + c.v (cur c B pick R).1 x - c.v (cur c B pick R).1 y + (D + M) * (cur c B pick R).2
  | [], x, _ => ⟨x, by simp [lucks, cur, along]⟩
  | s :: R, x, hR => by
    have hm := made_of_lived _ _ hR
    have hm' : Made w R := fun t ht => hm t (List.mem_cons_of_mem _ ht)
    obtain ⟨hR, o, hs, rfl⟩ := hR
    obtain ⟨y, hy⟩ := short hl hg h0 hp hD hM R s.x hR
    have hr := (cur_spec hp R (true_holds hl h0 hm')).2
    have hsh := shows hl hg (hm s List.mem_cons_self) (cur c B pick R).1
    have ha : s.a = c.act (cur c B pick R).1 s.x := by rw [hs]; rfl
    have hq : c.q (cur c B pick R).1 s.x s.a = c.v (cur c B pick R).1 s.x := by rw [ha]; rfl
    by_cases hf : off w c (cur c B pick R).1 s = 0
    · refine ⟨y, ?_⟩
      rw [show cur c B pick (s :: R) = cur c B pick R by rw [cur, ite_eq_left (hsh.2 hf)]]
      have e := err_eq (w := w) (c := c) (cur c B pick R).1 s
      rw [hf, hq, zero_add] at e
      simp only [lucks, along, ite_eq_left hf, tot_cons, List.length_cons] at hy ⊢
      rw [← e]; unfold Claims.target; push_cast; linarith
    · refine ⟨s.y, ?_⟩
      rw [show cur c B pick (s :: R) = (pick (s :: R), (cur c B pick R).2 + 1) by rw [cur, ite_eq_right (fun h => hf (hsh.1 h))]]
      have h1 := hD (cur c B pick R).1 s.x y
      have h2 := hM (cur c B pick R).1 s.x s.a hf
      simp only [lucks, along, ite_eq_right hf, tot_cons, List.length_cons] at hy ⊢
      push_cast; linarith

/-- **`NoChance.one_life` holds with chance, to the letter, once no claim that is wrong at an act is wrong by less than twice the worst luck.** -/
theorem one_life (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B) (hg : ∀ i s, off w c i s = 0 ∨ 2 * B < |off w c i s|) (hf : ∀ i s, off w c i s = f s.x s.a ⬝ᵥ V i) (h0 : ∀ s, off w c i₀ s = 0)
    (hp : ∀ R j, Holds c B j R → Holds c B (pick R) R ∧ c.rate j ≤ c.rate (pick R) + ε) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM0 : 0 ≤ M)
    (hM : ∀ i x a, off w c i ⟨x, a, 0, x⟩ ≠ 0 → c.rate i - ∑ o, w.p x a o * w.pay x a o ≤ M) (x₀ : X) (π : List (Step X A) → X → A) (N : ℕ) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live c B pick) (tot Step.r) N [] x₀ ≤ (Fintype.card k + 2) * D + Fintype.card k * M + N * ε := by
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have up := SecondHead.no_more (ζ := 0) (fun s => by rw [h0, abs_zero]) π (m := c.v i₀ x₀ - D) (fun y => by linarith [hD i₀ x₀ y]) N [] x₀
  have low : ∀ R x, R.length = N → w.Lived (live c B pick) x₀ R x → N * c.rate i₀ + -(D + (D + M) * Fintype.card k + N * ε) + -1 * lucks w c B pick R ≤ tot Step.r R := by
    intro R x hN hR
    obtain ⟨y, hy⟩ := short hl hg h0 hp hD hM R x hR
    have h1 := hD (cur c B pick R).1 x y
    have h2 : ((cur c B pick R).2 : ℝ) ≤ Fintype.card k := Nat.cast_le.2 ((given_up_le hl hg hf h0 hp R (made_of_lived R x hR)).trans ((Submodule.finrank_le _).trans (by simp)))
    have h3 := mul_le_mul_of_nonneg_left h2 (add_nonneg hD0 hM0)
    rw [hN] at hy; linarith
  have hm := mean_le N low N [] x₀ (by simp) rfl
  rw [mean_add, mean_const, mean_mul, lucks_mean] at hm
  have hl0 : lucks w c B pick [] = 0 := rfl
  rw [hl0] at hm
  simp only [tot_nil] at up
  linarith
end Gap
end LittleChance
end Bamdp

#print axioms Bamdp.LittleChance.learns_weighed
#print axioms Bamdp.LittleChance.So.misled_life
#print axioms Bamdp.LittleChance.So.nats_life
#print axioms Bamdp.LittleChance.So.one_life_root
#print axioms Bamdp.LittleChance.So.life_by_worst
#print axioms Bamdp.LittleChance.So.life_by_pay
#print axioms Bamdp.LittleChance.chance_life
#print axioms Bamdp.LittleChance.chance_own
#print axioms Bamdp.LittleChance.exists_pick
#print axioms Bamdp.LittleChance.Gap.one_life
