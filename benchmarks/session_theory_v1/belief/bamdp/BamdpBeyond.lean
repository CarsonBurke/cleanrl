import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic


/-!
# Wanting what an own episode did beyond the pay self

Episode `j` changed the state by `S j` in `T j` acts, the pay self changes it by `s` an act. Products are `⟪a, b⟫ = a · C⁻¹ b`. The want is `beyond = S - T s`, read by that product, its weight `max 0 ⟪S, beyond⟫`, the share of life for practice half of all weights over all sizes.

**1. The rule.**
* `no_weight_iff`: no weight just if the pay self goes as far along the episode in its time. `every_basis`.
* `overweight_iff`, `share_without_bound`: an episode the pay self goes against weighs more than its size, so the share isn't held to a half. `share_le_half`: it is if there is none.

**2. Undoing the pay self.**
* `undoes_iff`: exactly when. `across_undoes`: every movement square to the pay self's does it.
* `kept`: the nearest want that doesn't (`kept_never_undoes`, `kept_nearest`). With it no episode weighs more than its size (`kept_weight`), and what went straight against the pay self is dropped (`kept_opposite`).

**3. Does it end.** Three things keep the share open.
* `both_ways`: the life has gone both ways. `own_spread`: episodes scatter about the pay self's mean. `never_taken_over`: some direction isn't taken over; at least half of its part of all that was gone. The mended want doesn't close the last (`kept_across`).

**4. What could tell a movement not yet good from one that never pays.** A rule is any function of all that was seen, so of every claim that is made from it.
* `no_sooner`: nothing, as long as the two look alike.
* `either_loss`: so any rule loses `c Δ / (c + Δ)` an act of life in one of them; `c` is what practice costs an act, `Δ` what it brings once good. `least_practice`: never to miss more than `m` takes all of life but `m / Δ` acts.
* `worth_iff`: what pays only after `Δ / (c + Δ)` of life isn't worth it even if one knew.

What it does not say.
* The two bodies in 4 are the worst there are. If good ones show a sign after `n` acts of practice, `n` acts tell; how many that is, is a fact on bodies.
* `s` is taken as given. Weights of a learner that changes with what it practises are another matter.
* Not new: projection on a half space; two worlds that look alike; renting or buying.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace Beyond
open Finset Matrix
open scoped RealInnerProductSpace

section Rule
variable {E J : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- What an episode with net change `S` over `T` acts did beyond the pay self, whose mean change an act is `s`. -/
def beyond (S : E) (T : ℝ) (s : E) : E := S - T • s

/-- Its weight. -/
noncomputable def weight (S : E) (T : ℝ) (s : E) : ℝ := max 0 ⟪S, beyond S T s⟫

/-- The share of life for practice. -/
noncomputable def share (e : Finset J) (S : J → E) (T : J → ℝ) (s : E) : ℝ := (∑ j ∈ e, weight (S j) (T j) s) / (∑ j ∈ e, ‖S j‖ ^ 2) / 2

lemma inner_beyond (S : E) (T : ℝ) (s : E) : ⟪S, beyond S T s⟫ = ‖S‖ ^ 2 - T * ⟪S, s⟫ := by
  rw [beyond, inner_sub_right, real_inner_self_eq_norm_sq, inner_smul_right]

lemma le_weight (S : E) (T : ℝ) (s : E) : ‖S‖ ^ 2 - T * ⟪S, s⟫ ≤ weight S T s := by rw [← inner_beyond]; exact le_max_right _ _

/-- **No weight just if the pay self goes as far along the episode**, in the time the episode took. -/
theorem no_weight_iff (S : E) (T : ℝ) (s : E) : weight S T s = 0 ↔ ‖S‖ ^ 2 ≤ T * ⟪S, s⟫ := by
  rw [weight, max_eq_left_iff, inner_beyond, sub_nonpos]

/-- **An episode weighs more than its own size just if the pay self goes against it.** -/
theorem overweight_iff (S : E) (T : ℝ) (s : E) : ‖S‖ ^ 2 < weight S T s ↔ T * ⟪S, s⟫ < 0 := by
  rw [weight, inner_beyond, lt_max_iff]
  constructor
  · rintro (h | h)
    · linarith [sq_nonneg ‖S‖]
    · linarith
  · intro h; right; linarith

theorem share_le_half (e : Finset J) (S : J → E) (T : J → ℝ) (s : E) (h : ∀ j ∈ e, 0 ≤ T j * ⟪S j, s⟫) : 0 ≤ share e S T s ∧ share e S T s ≤ 1 / 2 := by
  have w0 : ∀ j ∈ e, 0 ≤ weight (S j) (T j) s := fun _ _ => le_max_left _ _
  refine ⟨div_nonneg (div_nonneg (sum_nonneg w0) (sum_nonneg fun _ _ => sq_nonneg _)) (by norm_num), ?_⟩
  rw [share]; gcongr
  exact div_le_one_of_le₀ (sum_le_sum fun j hj => not_lt.1 fun a => absurd ((overweight_iff _ _ _).1 a) (not_lt.2 (h j hj))) (sum_nonneg fun _ _ => sq_nonneg _)

/-- **So the share isn't held to a half, nor to one.** One episode of one act went back, the pay self goes forward `n` times as fast. -/
theorem share_without_bound (n : ℕ) : share {()} (fun _ => (-1 : ℝ)) (fun _ => 1) (n : ℝ) = (1 + n) / 2 := by
  have : weight (-1 : ℝ) 1 (n : ℝ) = 1 + n := by
    rw [weight, inner_beyond]; simp; positivity
  simp [share, this]

/-- **When a want asks the pay self to undo what it does.** -/
theorem undoes_iff (S : E) (T : ℝ) (s : E) : (0 < weight S T s ∧ ⟪beyond S T s, s⟫ < 0) ↔ T * ⟪S, s⟫ < ‖S‖ ^ 2 ∧ ⟪S, s⟫ < T * ‖s‖ ^ 2 := by
  rw [weight, inner_beyond, beyond, inner_sub_left, inner_smul_left, real_inner_self_eq_norm_sq, lt_max_iff]
  simp [sub_pos, sub_neg]

/-- **Any movement square to the pay self's does it.** -/
theorem across_undoes {S s : E} {T : ℝ} (hT : 0 < T) (hS : S ≠ 0) (hs : s ≠ 0) (h : ⟪S, s⟫ = 0) : 0 < weight S T s ∧ ⟪beyond S T s, s⟫ < 0 := by
  rw [undoes_iff, h, mul_zero]; exact ⟨by positivity, by positivity⟩

/-- The mended want: what is asked against `s` is taken out. -/
noncomputable def kept (S : E) (T : ℝ) (s : E) : E := beyond S T s + max 0 (-⟪beyond S T s, s⟫ / ‖s‖ ^ 2) • s

lemma kept_inner (S : E) (T : ℝ) (s : E) : ⟪kept S T s, s⟫ = max 0 ⟪beyond S T s, s⟫ := by
  rcases eq_or_ne s 0 with rfl | hs
  · simp
  have p : 0 < ‖s‖ ^ 2 := by positivity
  rw [kept, inner_add_left, inner_smul_left, real_inner_self_eq_norm_sq]
  simp only [conj_trivial]
  rcases le_total 0 ⟪beyond S T s, s⟫ with h | h
  · rw [max_eq_left (div_nonpos_of_nonpos_of_nonneg (by linarith) p.le), max_eq_right h]; ring
  · rw [max_eq_right (div_nonneg (by linarith) p.le), max_eq_left h]; field_simp; ring

/-- **It never asks the pay self to undo what it does**, -/
theorem kept_never_undoes (S : E) (T : ℝ) (s : E) : 0 ≤ ⟪kept S T s, s⟫ := by rw [kept_inner]; exact le_max_left _ _

/-- **and it is the nearest want that doesn't.** -/
theorem kept_nearest (S : E) (T : ℝ) (s h : E) (hh : 0 ≤ ⟪h, s⟫) : ‖kept S T s - beyond S T s‖ ≤ ‖h - beyond S T s‖ := by
  rcases eq_or_ne s 0 with rfl | hs
  · simp [kept]
  have p : 0 < ‖s‖ := by positivity
  rw [kept, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg (le_max_left _ _)]
  rcases le_total 0 ⟪beyond S T s, s⟫ with a | a
  · rw [max_eq_left (div_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)), zero_mul]; positivity
  · rw [max_eq_right (div_nonneg (by linarith) (by positivity))]
    have c := real_inner_le_norm (h - beyond S T s) s
    rw [inner_sub_left] at c
    rw [show -⟪beyond S T s, s⟫ / ‖s‖ ^ 2 * ‖s‖ = -⟪beyond S T s, s⟫ / ‖s‖ by field_simp, div_le_iff₀ p]; linarith

/-- **With it no episode weighs more than its size.** -/
theorem kept_weight {S s : E} {T : ℝ} (hT : 0 ≤ T) : 0 ≤ ⟪S, kept S T s⟫ ∧ ⟪S, kept S T s⟫ ≤ ‖S‖ ^ 2 := by
  rcases eq_or_ne s 0 with rfl | hs
  · simp [kept, beyond, real_inner_self_eq_norm_sq]
  have p : 0 < ‖s‖ ^ 2 := by positivity
  have cs := real_inner_mul_inner_self_le S s
  rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at cs
  have b : ⟪beyond S T s, s⟫ = ⟪S, s⟫ - T * ‖s‖ ^ 2 := by rw [beyond, inner_sub_left, inner_smul_left, real_inner_self_eq_norm_sq]; simp
  rw [kept, inner_add_right, inner_beyond, inner_smul_right, b]
  rcases le_total (T * ‖s‖ ^ 2) ⟪S, s⟫ with h | h
  · rw [max_eq_left (div_nonpos_of_nonpos_of_nonneg (by linarith) p.le)]
    have h0 : 0 ≤ ⟪S, s⟫ := le_trans (by positivity) h
    refine ⟨?_, by nlinarith⟩
    have : T * ⟪S, s⟫ * ‖s‖ ^ 2 ≤ ‖S‖ ^ 2 * ‖s‖ ^ 2 := by nlinarith
    have := le_of_mul_le_mul_right this p
    linarith
  · rw [max_eq_right (div_nonneg (by linarith) p.le)]
    have e : ‖S‖ ^ 2 - T * ⟪S, s⟫ + -(⟪S, s⟫ - T * ‖s‖ ^ 2) / ‖s‖ ^ 2 * ⟪S, s⟫ = ‖S‖ ^ 2 - ⟪S, s⟫ * ⟪S, s⟫ / ‖s‖ ^ 2 := by field_simp; ring
    rw [e]
    refine ⟨?_, by have := div_nonneg (mul_self_nonneg ⟪S, s⟫) p.le; linarith⟩
    rw [sub_nonneg, div_le_iff₀ p]; exact cs

/-- What went straight against the pay self is asked for no more. -/
theorem kept_opposite {s : E} {T c : ℝ} (hT : 0 ≤ T) (hc : 0 ≤ c) : kept (-(c • s)) T s = 0 := by
  rcases eq_or_ne s 0 with rfl | hs
  · simp [kept, beyond]
  have p : 0 < ‖s‖ ^ 2 := by positivity
  have b : beyond (-(c • s)) T s = -(c + T) • s := by rw [beyond]; module
  rw [kept, b, inner_smul_left, real_inner_self_eq_norm_sq]
  simp only [conj_trivial]
  rw [show -(-(c + T) * ‖s‖ ^ 2) / ‖s‖ ^ 2 = c + T by field_simp, max_eq_right (by linarith)]; module

/-! ### Does it end -/

/-- **Not if the life has gone both ways.** If its episodes cancel out in some mixture, no pay self has gone along them all: they keep their weight. -/
theorem both_ways (e : Finset J) (S : J → E) (T l : J → ℝ) (s : E) (hl : ∀ j ∈ e, 0 ≤ l j) (cancel : ∑ j ∈ e, (l j * T j) • S j = 0) :
    ∑ j ∈ e, l j * ‖S j‖ ^ 2 ≤ ∑ j ∈ e, l j * weight (S j) (T j) s := by
  have h : ∑ j ∈ e, l j * T j * ⟪S j, s⟫ = 0 := by
    have := congrArg (⟪·, s⟫) cancel
    simpa [sum_inner, inner_smul_left] using this
  calc _ = ∑ j ∈ e, l j * (‖S j‖ ^ 2 - T j * ⟪S j, s⟫) := by simp_rw [mul_sub, sum_sub_distrib, ← mul_assoc, h, sub_zero]
    _ ≤ _ := sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (le_weight _ _ _) (hl j hj)

/-- **Not even if all that is left is the pay self's own episodes.** `s` is their mean: some went further than it. What stays is at least their spread about it. -/
theorem own_spread (e : Finset J) (S : J → E) (T : ℝ) (s : E) (mean : ∑ j ∈ e, S j = (#e * T) • s) : ∑ j ∈ e, ‖S j - T • s‖ ^ 2 ≤ ∑ j ∈ e, weight (S j) T s := by
  have h : ∑ j ∈ e, ⟪S j, s⟫ = #e * T * ‖s‖ ^ 2 := by
    rw [← sum_inner, mean, inner_smul_left, real_inner_self_eq_norm_sq]; simp
  refine le_trans (le_of_eq ?_) (sum_le_sum fun j _ => le_weight (S j) T s)
  simp_rw [norm_sub_sq_real, inner_smul_right, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  rw [sum_add_distrib, sum_sub_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, ← mul_sum, h]; simp; ring

/-- **Nor where the pay self doesn't go**, `ρ` being the part of all that was gone that lies there. -/
theorem never_taken_over (e F : Finset J) (hF : F ⊆ e) (S : J → E) (T : J → ℝ) (s : E) {ρ : ℝ} (hT : ∀ j ∈ F, 0 ≤ T j) (off : ∀ j ∈ F, ⟪S j, s⟫ ≤ 0)
    (pos : 0 < ∑ j ∈ e, ‖S j‖ ^ 2) (part : ρ * ∑ j ∈ e, ‖S j‖ ^ 2 ≤ ∑ j ∈ F, ‖S j‖ ^ 2) : ρ / 2 ≤ share e S T s := by
  rw [share]; gcongr
  rw [le_div_iff₀ pos]
  refine part.trans ((sum_le_sum fun j hj => ?_).trans (sum_le_sum_of_subset_of_nonneg hF fun _ _ _ => le_max_left _ _))
  exact le_trans (by nlinarith [hT j hj, off j hj]) (le_weight _ _ _)

/-- The mended rule leaves open what is square to the pay self's way, too. -/
theorem kept_across {S s : E} {T : ℝ} (hT : 0 ≤ T) (h : ⟪S, s⟫ = 0) : min (weight S T s) ⟪S, kept S T s⟫ = ‖S‖ ^ 2 := by
  rw [weight, kept, inner_add_right, inner_beyond, inner_smul_right, h]; simp
end Rule

section Basis
variable {k : Type*} [Fintype k] [DecidableEq k]

/-- **The same in every linear basis.** Changes written as `P x`: every product the rule is made of stays, and so does what the want says of any change. -/
theorem every_basis (P C : Matrix k k ℝ) (hP : IsUnit P.det) (a b : k → ℝ) : (P *ᵥ a) ⬝ᵥ (P * C * Pᵀ)⁻¹ *ᵥ (P *ᵥ b) = a ⬝ᵥ C⁻¹ *ᵥ b := by
  have hP' : IsUnit Pᵀ.det := by rwa [det_transpose]
  rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, ← mulVec_mulVec, ← mulVec_mulVec, show P⁻¹ *ᵥ (P *ᵥ b) = b by rw [mulVec_mulVec, nonsing_inv_mul _ hP, one_mulVec],
    dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, transpose_nonsing_inv, transpose_transpose, nonsing_inv_mul _ hP, one_mulVec]
end Basis

/-! ### What could tell -/
section Tell
variable {O : Type*}

/-- A life that may practise one movement at every act, or not. `π` reads all that was seen, claims and all; `see i` is what the `i`-th act of practice shows, `rest t` what any other act does. The record, and the acts practised so far. -/
def life (π : List O → Bool) (see rest : ℕ → O) : ℕ → List O × ℕ
  | 0 => ([], 0)
  | t + 1 => let r := life π see rest t; if π r.1 then (see r.2 :: r.1, r.2 + 1) else (rest t :: r.1, r.2)

lemma life_le (π : List O → Bool) (see rest : ℕ → O) (t : ℕ) : (life π see rest t).2 ≤ t := by
  induction t with
  | zero => simp [life]
  | succ t ih => simp only [life]; split_ifs <;> simp <;> omega

/-- **Two bodies that look alike for the first `n` acts of practice get the same life from any rule**, as long as it practises no more than that. -/
theorem no_sooner (π : List O → Bool) (see see' rest : ℕ → O) {n : ℕ} (alike : ∀ i < n, see' i = see i) (t : ℕ) (h : (life π see rest t).2 ≤ n) : life π see' rest t = life π see rest t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simp only [life] at h ⊢
    by_cases p : π (life π see rest t).1
    · simp only [p, if_true] at h
      rw [ih (by omega)]; simp only [p, if_true]; rw [alike _ (by omega)]
    · simp only [p] at h
      rw [ih (by simpa using h)]; simp [p]

/-- What `n` acts of practice bring over the pay self's way: each costs `c` until `p` were done, and brings `Δ` from then on. -/
def brings (c Δ : ℝ) (p n : ℕ) : ℝ := ∑ i ∈ range n, if p ≤ i then Δ else -c

lemma brings_before (c Δ : ℝ) {p n : ℕ} (h : n ≤ p) : brings c Δ p n = -(c * n) := by
  rw [brings, sum_congr rfl fun i hi => if_neg (by have := mem_range.1 hi; omega)]; simp; ring

lemma brings_after (c Δ : ℝ) (p m : ℕ) : brings c Δ p (p + m) = Δ * m - c * p := by
  rw [brings, sum_range_add, sum_congr rfl fun i _ => if_pos (Nat.le_add_right p i)]
  have := brings_before c Δ (le_refl p)
  rw [brings] at this; rw [this]; simp; ring

/-- **What any rule pays.** `dead` never pays; `good n` looks like it for `n` acts of practice and pays from then on. The rule practises some `b` of `L` acts in the dead body, and loses `c b` by it. In `good b` it lives the very same life, and misses `Δ (L - b)` against going on. One of the two is at least `c Δ / (c + Δ)` an act of the whole life. -/
theorem either_loss (π : List O → Bool) (dead rest : ℕ → O) (good : ℕ → ℕ → O) (alike : ∀ n, ∀ i < n, good n i = dead i) {c Δ : ℝ} (hc : 0 < c) (hΔ : 0 < Δ) (L : ℕ) :
    ∃ b ≤ L, (life π dead rest L).2 = b ∧ (life π (good b) rest L).2 = b ∧ brings c Δ b L - brings c Δ b b = Δ * (L - b) ∧ c * Δ / (c + Δ) * L ≤ max (c * b) (Δ * (L - b)) := by
  have hb := life_le π dead rest L
  refine ⟨_, hb, rfl, by rw [no_sooner π dead _ rest (alike _) L le_rfl], ?_, ?_⟩
  · obtain ⟨m, hm⟩ := Nat.exists_eq_add_of_le hb
    generalize (life π dead rest L).2 = b at hm ⊢
    rw [hm, brings_after, brings_before c Δ le_rfl]; push_cast; ring
  · generalize ((life π dead rest L).2 : ℝ) = b
    by_contra h
    obtain ⟨h1, h2⟩ := max_lt_iff.1 (not_le.1 h)
    have s : 0 < c + Δ := by positivity
    rw [div_mul_eq_mul_div, lt_div_iff₀ s] at h1 h2
    nlinarith

/-- **The least practice that tells.** A rule that never misses more than `m` must practise the dead body for all but `m / Δ` acts, if a good one may look dead as long as one likes. -/
theorem least_practice (π : List O → Bool) (dead rest : ℕ → O) (good : ℕ → ℕ → O) (alike : ∀ n, ∀ i < n, good n i = dead i) {c Δ m : ℝ} (hΔ : 0 < Δ) (L : ℕ)
    (never : ∀ n ≤ L, brings c Δ n L - brings c Δ n (life π (good n) rest L).2 ≤ m) : L - m / Δ ≤ (life π dead rest L).2 := by
  have hb := life_le π dead rest L
  have h := never _ hb
  rw [no_sooner π dead _ rest (alike _) L le_rfl] at h
  obtain ⟨r, hr⟩ := Nat.exists_eq_add_of_le hb
  generalize (life π dead rest L).2 = b at *
  rw [hr, brings_after, brings_before c Δ le_rfl] at h
  rw [hr, sub_le_iff_le_add]; push_cast
  have : (r:ℝ) ≤ m / Δ := by rw [le_div_iff₀ hΔ]; linarith
  linarith

/-- **When it is worth it even if one knew**: if it pays from `p` acts on and `p` is under `Δ / (c + Δ)` of the life. -/
theorem worth_iff {c Δ : ℝ} (hc : 0 < c) (hΔ : 0 < Δ) (p m : ℕ) : 0 < brings c Δ p (p + m) ↔ (p : ℝ) < Δ / (c + Δ) * (p + m : ℕ) := by
  have s : 0 < c + Δ := by positivity
  rw [brings_after, div_mul_eq_mul_div, lt_div_iff₀ s]; push_cast
  constructor <;> intro h <;> nlinarith
end Tell
end Beyond
end Bamdp

#print axioms Bamdp.Beyond.no_weight_iff
#print axioms Bamdp.Beyond.overweight_iff
#print axioms Bamdp.Beyond.share_le_half
#print axioms Bamdp.Beyond.share_without_bound
#print axioms Bamdp.Beyond.undoes_iff
#print axioms Bamdp.Beyond.across_undoes
#print axioms Bamdp.Beyond.kept_never_undoes
#print axioms Bamdp.Beyond.kept_nearest
#print axioms Bamdp.Beyond.kept_weight
#print axioms Bamdp.Beyond.kept_opposite
#print axioms Bamdp.Beyond.both_ways
#print axioms Bamdp.Beyond.own_spread
#print axioms Bamdp.Beyond.never_taken_over
#print axioms Bamdp.Beyond.kept_across
#print axioms Bamdp.Beyond.every_basis
#print axioms Bamdp.Beyond.no_sooner
#print axioms Bamdp.Beyond.either_loss
#print axioms Bamdp.Beyond.least_practice
#print axioms Bamdp.Beyond.worth_iff
