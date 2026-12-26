import BamdpDrift

/-!
# One write whose width is honest over a whole life

A linear memory learns the pay from features while the learner that makes the features' states goes on changing. Its claim, `x · P x`, is the mean square it says a forecast `x` is off by; honest here means that the true mean square is not larger. The write: **one row for each error that is on its own, and after each row the doubt `Q` that a move of the readout adds**.

* `whole_life`: if the prior, the errors (variance `v t`) and the moves (covariance `Q t`) are not larger than was said, the claim covers the mean square after any number of rows, for each forecast fixed beforehand. No factor and no extra term.
* `no_better`, `any_linear`: if they are at least that large, no other memory of this form, and no weighing of all pays so far, is off by less, if the weights are fixed before the pays. So this doubt is the least honest claim among them. A write that looks at how large the surprise is can do better if the errors are not Gaussian.
* `never_surer`: with moves of variance `q` along a feature that is always the same, that is `√(q v)` at the least before every row, for ever. A memory that never forgets claims about `v / N`. That is less once `N` is above `√(v / q)`, so on a learner that keeps changing it is surely too sure from there on, by a factor that grows.

Why a row must be an error that is on its own:
* `together`, `stretches`: steps written one by one, with errors that go together over `m` steps, need an allowance up to `m` times that of white noise; `stretches_least`: that factor is reached. A row per stretch has nothing left to go together.
* `inner_off`, `inner_grows`, `no_allowance`: if the pay follows the features in one way inside a stretch and in another between stretches (the policy changes both and is not in the features), the memory of the steps is wrong for whole stretches by all the evidence from inside. The allowance it needs grows with the number of stretches, beyond any fixed one (`inner_real` is such a life). `means_honest`: mean features and mean pay leave the inside out and need only one relation between the means.

**What it does not say.** `v` and `Q` must be known, or not too small; nothing here finds them, and a life whose moves grow past `Q` breaks the claim. The features of the rows are given beforehand (`φ` is not random); states that are lived because of what the memory said, or that share luck with the pay of the same stretch, are outside. Moves are uncorrelated with what the memory is off by; a steady drift one way is not. All is about mean squares, not shares within a width, and not about all forecasts at once: a forecast picked for its large claim, as a list rule does, needs the allowance of `BamdpLeak` on top. `inner_grows` finds one forecast that is too sure, not that all are. `never_surer` is for rows with the same features.

`whole_life` and `no_better` are the filter of Kalman 1960, with bounds in place of known variances; the rest is elementary.
-/

open Matrix Finset MeasureTheory
set_option linter.unusedSectionVars false
namespace Bamdp.Together
open Bamdp.Leak Bamdp.Drift
variable {l ι κ : Type*} [Fintype l] [DecidableEq l]

/-! ### Errors that go together -/

section Errors
variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {χ : ι → l → ℝ} {s : Finset ι} {ξ : ι → Ω → ℝ} {C : ι → ι → ℝ} {D : Matrix l l ℝ} {c v : ℝ}

/-- The mean square of what the errors write into the memory along `u`. Only the products of errors enter. -/
theorem score_mean (hi : ∀ i ∈ s, ∀ j ∈ s, Integrable (fun ω => ξ i ω * ξ j ω) P) (hC : ∀ i ∈ s, ∀ j ∈ s, ∫ ω, ξ i ω * ξ j ω ∂P = C i j) (u : l → ℝ) :
    ∫ ω, (u ⬝ᵥ told χ (fun i => ξ i ω) s) ^ 2 ∂P = ∑ i ∈ s, ∑ j ∈ s, C i j * ((u ⬝ᵥ χ i) * (u ⬝ᵥ χ j)) := by
  have e : ∀ ω, (u ⬝ᵥ told χ (fun i => ξ i ω) s) ^ 2 = ∑ i ∈ s, ∑ j ∈ s, ξ i ω * ξ j ω * ((u ⬝ᵥ χ i) * (u ⬝ᵥ χ j)) := fun ω => by
    rw [told_dot, sq, sum_mul_sum]; exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  simp only [e]
  rw [integral_finsetSum _ fun i h => integrable_finsetSum _ fun j h' => (hi i h j h').mul_const _]
  refine sum_congr rfl fun i h => ?_
  rw [integral_finsetSum _ fun j h' => (hi i h j h').mul_const _]
  exact sum_congr rfl fun j h' => by rw [integral_mul_const, hC i h j h']

/-- A symmetric table whose rows sum to at most `c` in size stretches no vector's square by more than `c`. -/
lemma row_sum (sy : ∀ i ∈ s, ∀ j ∈ s, C i j = C j i) (hc : ∀ i ∈ s, ∑ j ∈ s, |C i j| ≤ c) (r : ι → ℝ) : ∑ i ∈ s, ∑ j ∈ s, C i j * (r i * r j) ≤ c * ∑ i ∈ s, r i ^ 2 := by
  have h1 : ∀ i ∈ s, ∀ j ∈ s, C i j * (r i * r j) ≤ |C i j| * r i ^ 2 / 2 + |C i j| * r j ^ 2 / 2 := fun i _ j _ => by
    have h2 : C i j * (r i * r j) ≤ |C i j| * |r i * r j| := by rw [← abs_mul]; exact le_abs_self _
    have h3 : |r i * r j| ≤ r i ^ 2 / 2 + r j ^ 2 / 2 := by rw [abs_le]; constructor <;> nlinarith [sq_nonneg (r i + r j), sq_nonneg (r i - r j)]
    nlinarith [mul_le_mul_of_nonneg_left h3 (abs_nonneg (C i j))]
  have h2 : ∑ i ∈ s, ∑ j ∈ s, |C i j| * r i ^ 2 ≤ c * ∑ i ∈ s, r i ^ 2 := by
    rw [mul_sum]; refine sum_le_sum fun i hi => ?_
    rw [← sum_mul]; exact mul_le_mul_of_nonneg_right (hc i hi) (sq_nonneg _)
  have h3 : ∑ i ∈ s, ∑ j ∈ s, |C i j| * r j ^ 2 = ∑ i ∈ s, ∑ j ∈ s, |C i j| * r i ^ 2 := by
    rw [sum_comm]; exact sum_congr rfl fun i hi => sum_congr rfl fun j hj => by rw [sy j hj i hi]
  calc _ ≤ ∑ i ∈ s, ∑ j ∈ s, (|C i j| * r i ^ 2 / 2 + |C i j| * r j ^ 2 / 2) := sum_le_sum fun i hi => sum_le_sum fun j hj => h1 i hi j hj
    _ = (∑ i ∈ s, ∑ j ∈ s, |C i j| * r i ^ 2) / 2 + (∑ i ∈ s, ∑ j ∈ s, |C i j| * r j ^ 2) / 2 := by simp only [sum_add_distrib, sum_div]
    _ ≤ _ := by rw [h3]; linarith

/-- **How much the allowance must grow.** The errors of the pays have mean products `C`, whose rows sum to at most `c`. Then the noise moves any claim by at most `√c` widths in the root mean square. White noise of variance `v` has `c = v`. -/
theorem together (hD : D.PosDef) (hi : ∀ i ∈ s, ∀ j ∈ s, Integrable (fun ω => ξ i ω * ξ j ω) P) (hC : ∀ i ∈ s, ∀ j ∈ s, ∫ ω, ξ i ω * ξ j ω ∂P = C i j) (hc : ∀ i ∈ s, ∑ j ∈ s, |C i j| ≤ c) (hc0 : 0 ≤ c) (x : l → ℝ) :
    ∫ ω, (((D + ev χ s)⁻¹ *ᵥ told χ (fun i => ξ i ω) s) ⬝ᵥ x) ^ 2 ∂P ≤ c * form (D + ev χ s)⁻¹ x := by
  have hL : (D + ev χ s).PosDef := hD.add_posSemidef (ev_psd χ s)
  set L := D + ev χ s with hLd
  have hd : IsUnit L.det := hL.isUnit.map Matrix.detMonoidHom
  have hs : L⁻¹ᵀ = L⁻¹ := by have h := hL.inv.1; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at h
  have e1 : ∀ z, (L⁻¹ *ᵥ z) ⬝ᵥ x = (L⁻¹ *ᵥ x) ⬝ᵥ z := fun z => by rw [dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, hs]
  have e2 : form L (L⁻¹ *ᵥ x) = form L⁻¹ x := by rw [form, mulVec_mulVec, mul_nonsing_inv _ hd, one_mulVec, dotProduct_comm, form]
  simp only [e1]
  rw [score_mean hi hC, ← e2]
  refine (row_sum (fun i h j h' => by rw [← hC i h j h', ← hC j h' i h]; simp only [mul_comm]) hc _).trans (mul_le_mul_of_nonneg_left ?_ hc0)
  rw [← ev_sq]; have := form_nonneg hD.posSemidef (L⁻¹ *ᵥ x)
  simp only [hLd, form, add_mulVec, dotProduct_add] at this ⊢; linarith

variable [DecidableEq κ] {g : ι → κ} {m : ℕ}

/-- **Stretches of `m` steps.** Errors of different stretches are uncorrelated, within a stretch their products are at most `v`. Then `m v` is enough. -/
theorem stretches (hD : D.PosDef) (hi : ∀ i ∈ s, ∀ j ∈ s, Integrable (fun ω => ξ i ω * ξ j ω) P) (apart : ∀ i ∈ s, ∀ j ∈ s, g i ≠ g j → ∫ ω, ξ i ω * ξ j ω ∂P = 0) (near : ∀ i ∈ s, ∀ j ∈ s, |∫ ω, ξ i ω * ξ j ω ∂P| ≤ v) (hv : 0 ≤ v)
    (hm : ∀ i ∈ s, (s.filter fun j => g j = g i).card ≤ m) (x : l → ℝ) : ∫ ω, (((D + ev χ s)⁻¹ *ᵥ told χ (fun i => ξ i ω) s) ⬝ᵥ x) ^ 2 ∂P ≤ m * v * form (D + ev χ s)⁻¹ x := by
  refine together hD hi (fun _ _ _ _ => rfl) (fun i h => ?_) (by positivity) x
  calc ∑ j ∈ s, |∫ ω, ξ i ω * ξ j ω ∂P| = ∑ j ∈ s.filter (fun j => g j = g i), |∫ ω, ξ i ω * ξ j ω ∂P| := by
        rw [sum_filter]; refine sum_congr rfl fun j h' => ?_
        split_ifs with e
        · rfl
        · rw [apart i h j h' (Ne.symm e), abs_zero]
    _ ≤ (s.filter fun j => g j = g i).card • v := sum_le_card_nsmul _ _ _ fun j h' => near i h j (mem_filter.1 h').1
    _ ≤ m * v := by rw [nsmul_eq_mul]; exact mul_le_mul_of_nonneg_right (by exact_mod_cast hm i h) hv

/-- **The factor `m` is reached.** One error for a whole stretch, features that stay the same in it: what is written is off by exactly `m` times what white noise of the same size would do, in every direction. -/
theorem stretches_least (hi : ∀ i ∈ s, ∀ j ∈ s, Integrable (fun ω => ξ i ω * ξ j ω) P) (apart : ∀ i ∈ s, ∀ j ∈ s, g i ≠ g j → ∫ ω, ξ i ω * ξ j ω ∂P = 0) (one : ∀ i ∈ s, ∀ j ∈ s, g i = g j → ∫ ω, ξ i ω * ξ j ω ∂P = v)
    (same : ∀ i ∈ s, ∀ j ∈ s, g i = g j → χ i = χ j) (hm : ∀ i ∈ s, (s.filter fun j => g j = g i).card = m) (u : l → ℝ) : ∫ ω, (u ⬝ᵥ told χ (fun i => ξ i ω) s) ^ 2 ∂P = m * v * form (ev χ s) u := by
  rw [score_mean hi (fun _ _ _ _ => rfl), ev_sq, mul_sum]
  refine sum_congr rfl fun i h => ?_
  calc _ = ∑ j ∈ s.filter (fun j => g j = g i), v * (u ⬝ᵥ χ i) ^ 2 := by
        rw [sum_filter]; refine sum_congr rfl fun j h' => ?_
        split_ifs with e
        · rw [one i h j h' e.symm, same i h j h' e.symm]; ring
        · rw [apart i h j h' (Ne.symm e), zero_mul]
    _ = _ := by rw [sum_const, hm i h, nsmul_eq_mul]; ring

end Errors

/-! ### Two relations: inside a stretch and between stretches -/

section Relations
variable {χ μ : ι → l → ℝ} {s : Finset ι} {D : Matrix l l ℝ} {θ γ : l → ℝ} {b : ℝ}

/-- `μ i` is the mean feature of the stretch that step `i` belongs to: what is left of the features is orthogonal to all means. -/
def Centred (χ μ : ι → l → ℝ) (s : Finset ι) : Prop := ∀ u w : l → ℝ, ∑ i ∈ s, (u ⬝ᵥ (χ i - μ i)) * (w ⬝ᵥ μ i) = 0

/-- **What the steps teach.** Inside a stretch the pay follows the features with `θ`, between stretches with `θ + γ`. The memory of the steps is off from `θ + γ`, the readout that is right for means of stretches, by the prior and by all the evidence from inside the stretches, times `γ`. -/
theorem inner_off (hD : D.PosDef) (hμ : Centred χ μ s) : (D + ev χ s)⁻¹ *ᵥ told χ (fun i => θ ⬝ᵥ χ i + γ ⬝ᵥ μ i) s - (θ + γ) = -((D + ev χ s)⁻¹ *ᵥ (D *ᵥ (θ + γ) + ev (fun i => χ i - μ i) s *ᵥ γ)) := by
  have hL : (D + ev χ s).PosDef := hD.add_posSemidef (ev_psd χ s)
  have hd : IsUnit (D + ev χ s).det := hL.isUnit.map Matrix.detMonoidHom
  have key : told χ (fun i => θ ⬝ᵥ χ i + γ ⬝ᵥ μ i) s = (D + ev χ s) *ᵥ (θ + γ) - (D *ᵥ (θ + γ) + ev (fun i => χ i - μ i) s *ᵥ γ) := by
    refine dotProduct_eq _ _ fun u => ?_
    rw [dotProduct_comm _ u, dotProduct_comm _ u, told_dot, dotProduct_sub, add_mulVec, dotProduct_add, dotProduct_add, ev_form, ev_form]
    have h1 := hμ u γ
    have h2 := hμ γ u
    have h3 : ∑ i ∈ s, (θ ⬝ᵥ χ i + γ ⬝ᵥ μ i) * (u ⬝ᵥ χ i) = ∑ i ∈ s, (u ⬝ᵥ χ i) * (χ i ⬝ᵥ (θ + γ)) - ∑ i ∈ s, (u ⬝ᵥ (χ i - μ i)) * ((χ i - μ i) ⬝ᵥ γ) + (∑ i ∈ s, (u ⬝ᵥ (χ i - μ i)) * (γ ⬝ᵥ μ i) - ∑ i ∈ s, (u ⬝ᵥ (χ i - μ i)) * (γ ⬝ᵥ μ i)) - ∑ i ∈ s, (γ ⬝ᵥ (χ i - μ i)) * (u ⬝ᵥ μ i) := by
      rw [← sum_sub_distrib, ← sum_sub_distrib, ← sum_add_distrib, ← sum_sub_distrib]
      refine sum_congr rfl fun i _ => ?_
      rw [dotProduct_comm (χ i - μ i) γ, dotProduct_comm (χ i) (θ + γ), add_dotProduct, dotProduct_sub, dotProduct_sub]; ring
    rw [h3, h1, h2]; ring
  rw [key, mulVec_sub, mulVec_mulVec, nonsing_inv_mul _ hd, one_mulVec]; abel

/-- Real means of stretches are such a `μ`. -/
theorem centred_means {K : Type*} (T : Finset K) {m : ℕ} (hm : 0 < m) (f : K → Fin m → l → ℝ) : Centred (fun i : K × Fin m => f i.1 i.2) (fun i => (m : ℝ)⁻¹ • ∑ j, f i.1 j) (T ×ˢ univ) := fun u w => by
  have m0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hm.ne'
  rw [sum_product]
  refine sum_eq_zero fun e _ => ?_
  show ∑ y, (u ⬝ᵥ (f e y - (m : ℝ)⁻¹ • ∑ j, f e j)) * (w ⬝ᵥ ((m : ℝ)⁻¹ • ∑ j, f e j)) = 0
  rw [← sum_mul]
  have : ∑ j, u ⬝ᵥ (f e j - (m : ℝ)⁻¹ • ∑ j, f e j) = 0 := by
    simp only [dotProduct_sub, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, dotProduct_smul, smul_eq_mul]
    rw [← mul_assoc, mul_inv_cancel₀ m0, one_mul, dotProduct_sum, sub_self]
  rw [this, zero_mul]

/-- **The allowance grows with the life.** Each of `K` stretches brings at least `p` of evidence from inside along `γ`, and at most `q` in all; the prior matters by at most `d`. If the memory of the steps is honest about the readout for means of stretches, with allowance `b` in every direction, then `b ≥ (K p - d)² / (d + K q)`. -/
theorem inner_grows (hD : D.PosDef) (hμ : Centred χ μ s) {K : ℕ} {p q d : ℝ} (hK : d ≤ K * p) (h1 : K * p ≤ form (ev (fun i => χ i - μ i) s) γ) (h2 : form (ev χ s) γ ≤ K * q) (hd : form D γ ≤ d) (hθ : -d ≤ γ ⬝ᵥ D *ᵥ (θ + γ)) (hb : 0 ≤ b)
    (h : Within (form (D + ev χ s)⁻¹) b ((D + ev χ s)⁻¹ *ᵥ told χ (fun i => θ ⬝ᵥ χ i + γ ⬝ᵥ μ i) s - (θ + γ))) : (K * p - d) ^ 2 ≤ b * (d + K * q) := by
  have hL : (D + ev χ s).PosDef := hD.add_posSemidef (ev_psd χ s)
  rw [inner_off hD hμ] at h
  set L := D + ev χ s with hLd
  have hu : IsUnit L.det := hL.isUnit.map Matrix.detMonoidHom
  set z := D *ᵥ (θ + γ) + ev (fun i => χ i - μ i) s *ᵥ γ with hz
  have hs : L⁻¹ᵀ = L⁻¹ := by have h := hL.inv.1; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at h
  have h3 := h (L *ᵥ γ)
  have back : L⁻¹ *ᵥ (L *ᵥ γ) = γ := by rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have e1 : (-(L⁻¹ *ᵥ z)) ⬝ᵥ (L *ᵥ γ) = -(γ ⬝ᵥ z) := by rw [neg_dotProduct, dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, hs, back]
  have e2 : form L⁻¹ (L *ᵥ γ) = form L γ := by rw [form, back, dotProduct_comm, form]
  rw [e1, e2, neg_sq] at h3
  have e3 : γ ⬝ᵥ z = γ ⬝ᵥ D *ᵥ (θ + γ) + form (ev (fun i => χ i - μ i) s) γ := by rw [hz, dotProduct_add, form]
  have e4 : form L γ = form D γ + form (ev χ s) γ := by simp only [hLd, form, add_mulVec, dotProduct_add]
  calc (K * p - d) ^ 2 ≤ (γ ⬝ᵥ z) ^ 2 := pow_le_pow_left₀ (by linarith) (by rw [e3]; linarith) 2
    _ ≤ b * form L γ := h3
    _ ≤ _ := mul_le_mul_of_nonneg_left (by rw [e4]; linarith) hb

/-- So a fixed `b` fails once `K` is large enough. -/
theorem no_allowance {p q d : ℝ} (hp : 0 < p) (hq : 0 ≤ q) (hd : 0 ≤ d) (b : ℝ) : ∃ K₀ : ℕ, ∀ K : ℕ, K₀ ≤ K → b * (d + K * q) < (K * p - d) ^ 2 := by
  obtain ⟨n, hn⟩ := exists_nat_gt ((2 * p * d + |b| * (d + q) + 1) / p ^ 2)
  refine ⟨n + 1, fun K hK => ?_⟩
  have k1 : (1 : ℝ) ≤ K := by exact_mod_cast (Nat.le_add_left 1 n).trans hK
  have k2 : (2 * p * d + |b| * (d + q) + 1) < K * p ^ 2 := by
    rw [div_lt_iff₀ (by positivity)] at hn
    have : (n : ℝ) ≤ K := by exact_mod_cast (Nat.le_succ n).trans hK
    nlinarith [sq_nonneg p]
  have k3 : b * (d + K * q) ≤ |b| * (K * (d + q)) := mul_le_mul (le_abs_self b) (by nlinarith) (by positivity) (abs_nonneg b)
  nlinarith [mul_le_mul_of_nonneg_left k2.le (by linarith : (0 : ℝ) ≤ K), sq_nonneg d]

/-- **No fixed allowance serves all lives.** Stretches of two steps with features 0 and 2, a pay of 1 at every step, prior 1: each allowance is broken by some number of stretches. -/
theorem inner_real (b : ℝ) (hb : 0 ≤ b) : ∃ K : ℕ, ¬ Within (form ((1 : Matrix Unit Unit ℝ) + ev (fun (i : ℕ × Fin 2) (_ : Unit) => 2 * ((i.2 : ℕ) : ℝ)) (range K ×ˢ univ))⁻¹) b
    (((1 : Matrix Unit Unit ℝ) + ev (fun (i : ℕ × Fin 2) (_ : Unit) => 2 * ((i.2 : ℕ) : ℝ)) (range K ×ˢ univ))⁻¹ *ᵥ told (fun (i : ℕ × Fin 2) (_ : Unit) => 2 * ((i.2 : ℕ) : ℝ)) (fun i => (0 : Unit → ℝ) ⬝ᵥ (fun _ => 2 * ((i.2 : ℕ) : ℝ)) + (1 : Unit → ℝ) ⬝ᵥ (fun _ => 1)) (range K ×ˢ univ) - (0 + 1)) := by
  obtain ⟨K, hK⟩ := no_allowance (p := 2) (q := 4) (d := 1) (by norm_num) (by norm_num) (by norm_num) b
  refine ⟨K + 1, fun h => ?_⟩
  have hc : Centred (fun (i : ℕ × Fin 2) (_ : Unit) => 2 * ((i.2 : ℕ) : ℝ)) (fun _ _ => 1) (range (K + 1) ×ˢ univ) := fun u w => by
    rw [sum_product]; refine sum_eq_zero fun e _ => ?_
    simp [Fin.sum_univ_two, dotProduct]; ring
  have k := inner_grows (γ := 1) (θ := 0) (K := K + 1) (p := 2) (q := 4) (d := 1) PosDef.one hc (by push_cast; nlinarith [Nat.cast_nonneg (α := ℝ) K]) ?_ ?_ ?_ ?_ hb h
  · exact absurd k (not_le.2 (hK (K + 1) (Nat.le_succ K)))
  · rw [ev_sq, sum_product]; simp [Fin.sum_univ_two, dotProduct]; norm_num; linarith
  · rw [ev_sq, sum_product]; simp [Fin.sum_univ_two, dotProduct]; norm_num
  · simp [form, dotProduct]
  · simp [dotProduct]
/-- **One write per stretch needs none of this.** Whatever the pay does inside a stretch: if the mean pays follow the mean features with one readout, up to `ξ`, the claims are honest with noise and prior alone. -/
theorem means_honest {T : Finset κ} {f : κ → l → ℝ} {y ξ : κ → ℝ} {a : ℝ} (hD : D.PosDef) (hy : ∀ e ∈ T, y e = θ ⬝ᵥ f e + ξ e) (hb : 0 ≤ b) (noise : ∀ u, (u ⬝ᵥ told f ξ T) ^ 2 ≤ b * form (D + ev f T) u) (size : form D θ ≤ a) :
    Within (form (D + ev f T)⁻¹) ((√b + √a) ^ 2) ((D + ev f T)⁻¹ *ᵥ told f y T - θ) := by
  have h := honest hD hy hb le_rfl noise size fun u => by simp
  rwa [Real.sqrt_zero, add_zero] at h
end Relations

/-! ### What a move costs -/

section Floor

/-- **The price of forgetting.** One feature; each write is followed by a move of variance `q`. A variance that starts at or above `√(q v)` never falls below it, however long the life. Without moves it falls like `v / N`. -/
theorem forget_floor {p : ℕ → ℝ} {q v : ℝ} (hq : 0 ≤ q) (hv : 0 < v) (h0 : √(q * v) ≤ p 0) (step : ∀ t, p (t + 1) = p t * v / (p t + v) + q) (t : ℕ) : √(q * v) ≤ p t := by
  set w := √(q * v)
  have w0 : 0 ≤ w := Real.sqrt_nonneg _
  have hw : w ^ 2 = q * v := Real.sq_sqrt (by positivity)
  induction t with
  | zero => exact h0
  | succ t ih =>
    have hp : 0 < p t + v := by linarith
    have h1 : w * v / (w + v) ≤ p t * v / (p t + v) := by rw [div_le_div_iff₀ (by positivity) hp]; nlinarith [mul_nonneg w0 hv.le, mul_le_mul_of_nonneg_right ih (sq_nonneg v)]
    have h2 : w ≤ w * v / (w + v) + q := by
      rw [← sub_le_iff_le_add, le_div_iff₀ (by positivity)]; nlinarith [mul_nonneg hq w0]
    rw [step]; linarith
end Floor
/-! ### One write for a whole life -/

section Whole
variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

/-- A memory that takes one row at a time, over a readout that moves. `e t` is how far the memory is off before row `t`, `φ t` its features, `g t` the direction of the write, `ξ t` the error of the pay, `δ t` the move of the readout after it. Error and move are fresh: the mean products with what the memory is off by, and with each other, are zero. The features and the directions are fixed beforehand. -/
structure Life (P : Measure Ω) (e δ : ℕ → Ω → l → ℝ) (ξ : ℕ → Ω → ℝ) (φ g : ℕ → l → ℝ) : Prop where
  step : ∀ t ω, e (t + 1) ω = e t ω - (φ t ⬝ᵥ e t ω) • g t + ξ t ω • g t - δ t ω
  start : ∀ x, MemLp (fun ω => x ⬝ᵥ e 0 ω) 2 P
  err : ∀ t, MemLp (ξ t) 2 P
  move : ∀ t x, MemLp (fun ω => x ⬝ᵥ δ t ω) 2 P
  fresh : ∀ t u, ∫ ω, (u ⬝ᵥ e t ω) * ξ t ω ∂P = 0
  fresh_move : ∀ t u x, ∫ ω, (u ⬝ᵥ e t ω) * (x ⬝ᵥ δ t ω) ∂P = 0
  apart : ∀ t x, ∫ ω, ξ t ω * (x ⬝ᵥ δ t ω) ∂P = 0

variable {e δ : ℕ → Ω → l → ℝ} {ξ : ℕ → Ω → ℝ} {φ g : ℕ → l → ℝ}

lemma Life.dot (h : Life P e δ ξ φ g) (t : ℕ) (x : l → ℝ) (ω : Ω) : x ⬝ᵥ e (t + 1) ω = (x - (g t ⬝ᵥ x) • φ t) ⬝ᵥ e t ω + (g t ⬝ᵥ x) * ξ t ω - x ⬝ᵥ δ t ω := by
  rw [h.step, dotProduct_sub, dotProduct_add, dotProduct_sub, dotProduct_smul, dotProduct_smul, sub_dotProduct, smul_dotProduct, dotProduct_comm x (g t)]
  simp only [smul_eq_mul]; ring

lemma Life.mem (h : Life P e δ ξ φ g) (t : ℕ) : ∀ x, MemLp (fun ω => x ⬝ᵥ e t ω) 2 P := by
  induction t with
  | zero => exact h.start
  | succ t ih => intro x; simp only [h.dot t x]; exact ((ih _).add ((h.err t).const_mul _)).sub (h.move t x)

/-- One row, exactly. -/
theorem Life.square (h : Life P e δ ξ φ g) (t : ℕ) (x : l → ℝ) :
    ∫ ω, (x ⬝ᵥ e (t + 1) ω) ^ 2 ∂P = ∫ ω, ((x - (g t ⬝ᵥ x) • φ t) ⬝ᵥ e t ω) ^ 2 ∂P + (g t ⬝ᵥ x) ^ 2 * ∫ ω, ξ t ω ^ 2 ∂P + ∫ ω, (x ⬝ᵥ δ t ω) ^ 2 ∂P := by
  set u := x - (g t ⬝ᵥ x) • φ t
  set a := g t ⬝ᵥ x
  have hA := h.mem t u; have hB := h.err t; have hC := h.move t x
  have iA := hA.integrable_sq; have iB := hB.integrable_sq; have iC := hC.integrable_sq
  have iAB : Integrable (fun ω => (u ⬝ᵥ e t ω) * ξ t ω) P := hA.integrable_mul hB
  have iAC : Integrable (fun ω => (u ⬝ᵥ e t ω) * (x ⬝ᵥ δ t ω)) P := hA.integrable_mul hC
  have iBC : Integrable (fun ω => ξ t ω * (x ⬝ᵥ δ t ω)) P := hB.integrable_mul hC
  have s : ∀ ω, (x ⬝ᵥ e (t + 1) ω) ^ 2 = (((u ⬝ᵥ e t ω) ^ 2 + a ^ 2 * ξ t ω ^ 2 + (x ⬝ᵥ δ t ω) ^ 2) + 2 * a * ((u ⬝ᵥ e t ω) * ξ t ω)) - (2 * ((u ⬝ᵥ e t ω) * (x ⬝ᵥ δ t ω)) + 2 * a * (ξ t ω * (x ⬝ᵥ δ t ω))) := fun ω => by rw [h.dot]; ring
  simp only [s]
  have i0 : Integrable (fun ω => (u ⬝ᵥ e t ω) ^ 2 + a ^ 2 * ξ t ω ^ 2) P := iA.add (iB.const_mul (a ^ 2))
  have i1 : Integrable (fun ω => (u ⬝ᵥ e t ω) ^ 2 + a ^ 2 * ξ t ω ^ 2 + (x ⬝ᵥ δ t ω) ^ 2) P := i0.add iC
  have i2 : Integrable (fun ω => ((u ⬝ᵥ e t ω) ^ 2 + a ^ 2 * ξ t ω ^ 2 + (x ⬝ᵥ δ t ω) ^ 2) + 2 * a * ((u ⬝ᵥ e t ω) * ξ t ω)) P := i1.add (iAB.const_mul (2 * a))
  have i3 : Integrable (fun ω => 2 * ((u ⬝ᵥ e t ω) * (x ⬝ᵥ δ t ω)) + 2 * a * (ξ t ω * (x ⬝ᵥ δ t ω))) P := (iAC.const_mul 2).add (iBC.const_mul (2 * a))
  rw [integral_sub i2 i3, integral_add i1 (iAB.const_mul (2 * a)), integral_add i0 iC, integral_add iA (iB.const_mul (a ^ 2)), integral_add (iAC.const_mul 2) (iBC.const_mul (2 * a))]
  simp only [integral_const_mul, h.fresh, h.fresh_move, h.apart]; ring

/-- The doubt of the memory: the write takes away, the move gives back. -/
noncomputable def doubt (v : ℕ → ℝ) (Q : ℕ → Matrix l l ℝ) (φ : ℕ → l → ℝ) (P₀ : Matrix l l ℝ) : ℕ → Matrix l l ℝ
  | 0 => P₀
  | t + 1 => post (v t) (doubt v Q φ P₀ t) (φ t) + Q t

variable {v : ℕ → ℝ} {Q : ℕ → Matrix l l ℝ} {P₀ : Matrix l l ℝ}

lemma doubt_psd (h0 : P₀.PosSemidef) (hv : ∀ t, 0 ≤ v t) (hQ : ∀ t, (Q t).PosSemidef) (t : ℕ) : (doubt v Q φ P₀ t).PosSemidef := by
  induction t with
  | zero => exact h0
  | succ t ih => exact (post_psd ih (hv t) _).add (hQ t)

lemma form_add (A B : Matrix l l ℝ) (x : l → ℝ) : form (A + B) x = form A x + form B x := by simp only [form, add_mulVec, dotProduct_add]

/-- **One write, honest over a whole life.** One row for each error that is on its own, written along `P φ`, and `Q` added for the move. If the prior, the errors and the moves are not larger than was said, the mean square of what the memory is off by is within its claim: after any number of rows, for each fixed forecast, with no factor. -/
theorem whole_life (h0 : P₀.PosSemidef) (hv : ∀ t, 0 ≤ v t) (hQ : ∀ t, (Q t).PosSemidef) (h : Life P e δ ξ φ fun t => gain (v t) (doubt v Q φ P₀ t) (φ t))
    (prior : ∀ x, ∫ ω, (x ⬝ᵥ e 0 ω) ^ 2 ∂P ≤ form P₀ x) (noise : ∀ t, ∫ ω, ξ t ω ^ 2 ∂P ≤ v t) (moves : ∀ t x, ∫ ω, (x ⬝ᵥ δ t ω) ^ 2 ∂P ≤ form (Q t) x) (t : ℕ) (x : l → ℝ) : ∫ ω, (x ⬝ᵥ e t ω) ^ 2 ∂P ≤ form (doubt v Q φ P₀ t) x := by
  induction t generalizing x with
  | zero => exact prior x
  | succ t ih =>
    rw [h.square, doubt, form_add, ← post_honest (doubt_psd h0 hv hQ t)]
    have := mul_le_mul_of_nonneg_left (noise t) (sq_nonneg (gain (v t) (doubt v Q φ P₀ t) (φ t) ⬝ᵥ x))
    linarith [ih (x - (gain (v t) (doubt v Q φ P₀ t) (φ t) ⬝ᵥ x) • φ t), moves t x]

/-- **No other directions do better.** Errors and moves at least as large: then for any directions `g` fixed beforehand the mean square is at least that doubt. So a memory with a smaller claim is too sure. -/
theorem no_better (h0 : P₀.PosSemidef) (hv : ∀ t, 0 < v t) (hQ : ∀ t, (Q t).PosSemidef) (h : Life P e δ ξ φ g)
    (prior : ∀ x, form P₀ x ≤ ∫ ω, (x ⬝ᵥ e 0 ω) ^ 2 ∂P) (noise : ∀ t, v t ≤ ∫ ω, ξ t ω ^ 2 ∂P) (moves : ∀ t x, form (Q t) x ≤ ∫ ω, (x ⬝ᵥ δ t ω) ^ 2 ∂P) (t : ℕ) (x : l → ℝ) : form (doubt v Q φ P₀ t) x ≤ ∫ ω, (x ⬝ᵥ e t ω) ^ 2 ∂P := by
  induction t generalizing x with
  | zero => exact prior x
  | succ t ih =>
    have pd := doubt_psd (φ := φ) h0 (fun t => (hv t).le) hQ t
    rw [h.square, doubt, form_add]
    have := least_width pd (φ t) (add_pos_of_pos_of_nonneg (hv t) (form_nonneg pd (φ t))) (g t) x
    have := mul_le_mul_of_nonneg_left (noise t) (sq_nonneg (g t ⬝ᵥ x))
    linarith [ih (x - (g t ⬝ᵥ x) • φ t), moves t x]

/-- `never_surer` for one feature that is always 1. -/
lemma never_surer_one {e δ : ℕ → Ω → Unit → ℝ} {g : ℕ → Unit → ℝ} {q v : ℝ} (hq : 0 ≤ q) (hv : 0 < v) (h : Life P e δ ξ (fun _ _ => 1) g)
    (prior : √(q * v) ≤ ∫ ω, e 0 ω () ^ 2 ∂P) (noise : ∀ t, v ≤ ∫ ω, ξ t ω ^ 2 ∂P) (moves : ∀ t, q ≤ ∫ ω, δ t ω () ^ 2 ∂P) (t : ℕ) : √(q * v) ≤ ∫ ω, e t ω () ^ 2 ∂P := by
  have f1 : ∀ (c : ℝ) (x : Unit → ℝ), form (c • (1 : Matrix Unit Unit ℝ)) x = c * x () ^ 2 := fun c x => by simp [form, smul_mulVec, dotProduct]; ring
  have sc : ∀ (x : Unit → ℝ) (f : Ω → Unit → ℝ), ∫ ω, (x ⬝ᵥ f ω) ^ 2 ∂P = x () ^ 2 * ∫ ω, f ω () ^ 2 ∂P := fun x f => by rw [← integral_const_mul]; simp [dotProduct, mul_pow]
  have p1 : ∀ c : ℝ, 0 ≤ c → (c • (1 : Matrix Unit Unit ℝ)).PosSemidef := fun c hc => PosSemidef.one.smul hc
  have k := no_better (v := fun _ => v) (Q := fun _ => q • 1) (P₀ := √(q * v) • 1) (p1 _ (Real.sqrt_nonneg _)) (fun _ => hv) (fun _ => p1 _ hq) h
    (fun x => by rw [f1, sc, mul_comm]; exact mul_le_mul_of_nonneg_left prior (sq_nonneg _)) noise (fun t x => by rw [f1, sc, mul_comm]; exact mul_le_mul_of_nonneg_left (moves t) (sq_nonneg _)) t (fun _ => 1)
  rw [sc] at k; simp only [one_pow, one_mul] at k
  refine le_trans ?_ k
  have pd := fun t => doubt_psd (φ := fun (_ : ℕ) (_ : Unit) => (1 : ℝ)) (p1 _ (Real.sqrt_nonneg (q * v))) (fun _ : ℕ => hv.le) (fun _ : ℕ => p1 q hq) t
  refine forget_floor (p := fun t => form (doubt (fun _ => v) (fun _ => q • (1 : Matrix Unit Unit ℝ)) (fun _ _ => 1) (√(q * v) • 1) t) fun _ => 1) hq hv (by simp [doubt, f1]) (fun t => ?_) t
  have nn := form_nonneg (pd t) fun _ => 1
  have hp : form (doubt (fun _ => v) (fun _ => q • (1 : Matrix Unit Unit ℝ)) (fun _ _ => 1) (√(q * v) • 1) t) (fun _ => 1) + v ≠ 0 := by positivity
  simp only [doubt] at hp ⊢
  rw [form_add, form_post, f1]
  change form _ _ - (v + form _ _)⁻¹ * (form _ _) ^ 2 + q * 1 ^ 2 = _
  rw [add_comm v]; field_simp; ring
/-- What is left of `x · θ t` after an estimate that weighs all pays so far with `c`. -/
def left (θ : ℕ → Ω → l → ℝ) (ξ : ℕ → Ω → ℝ) (φ : ℕ → l → ℝ) (c : ℕ → ℝ) (x : l → ℝ) (t : ℕ) (ω : Ω) : ℝ :=
  x ⬝ᵥ θ t ω - ∑ i ∈ range t, c i * (φ i ⬝ᵥ θ i ω + ξ i ω)

/-- **Nor does any weighing of all pays so far.** Refits, longer rows and shrinkage are among these. Weights are fixed before the pays. -/
theorem any_linear {θ δ : ℕ → Ω → l → ℝ} {ξ : ℕ → Ω → ℝ} {φ : ℕ → l → ℝ} {v : ℕ → ℝ} {Q : ℕ → Matrix l l ℝ} {P₀ : Matrix l l ℝ}
    (step : ∀ t ω, θ (t + 1) ω = θ t ω + δ t ω)
    (start : ∀ x, MemLp (fun ω => x ⬝ᵥ θ 0 ω) 2 P) (err : ∀ t, MemLp (ξ t) 2 P) (move : ∀ t x, MemLp (fun ω => x ⬝ᵥ δ t ω) 2 P)
    (fresh : ∀ t c x, ∫ ω, left θ ξ φ c x t ω * ξ t ω ∂P = 0) (fresh_move : ∀ t c x u, ∫ ω, left θ ξ φ c x t ω * (u ⬝ᵥ δ t ω) ∂P = 0)
    (apart : ∀ t x, ∫ ω, ξ t ω * (x ⬝ᵥ δ t ω) ∂P = 0)
    (h0 : P₀.PosSemidef) (hv : ∀ t, 0 < v t) (hQ : ∀ t, (Q t).PosSemidef)
    (prior : ∀ x, form P₀ x ≤ ∫ ω, (x ⬝ᵥ θ 0 ω) ^ 2 ∂P) (noise : ∀ t, v t ≤ ∫ ω, ξ t ω ^ 2 ∂P) (moves : ∀ t x, form (Q t) x ≤ ∫ ω, (x ⬝ᵥ δ t ω) ^ 2 ∂P)
    (c : ℕ → ℝ) (t : ℕ) (x : l → ℝ) : MemLp (left θ ξ φ c x t) 2 P ∧ form (doubt v Q φ P₀ t) x ≤ ∫ ω, (left θ ξ φ c x t ω) ^ 2 ∂P := by
  induction t generalizing x with
  | zero =>
    have z : left θ ξ φ c x 0 = fun ω => x ⬝ᵥ θ 0 ω := by funext ω; simp [left]
    exact ⟨by rw [z]; exact start x, by simpa [left, doubt] using prior x⟩
  | succ t ih =>
    have e : ∀ ω, left θ ξ φ c x (t + 1) ω = left θ ξ φ c (x - c t • φ t) t ω - c t * ξ t ω + x ⬝ᵥ δ t ω := fun ω => by
      simp only [left, sum_range_succ, step, dotProduct_add, sub_dotProduct, smul_dotProduct, smul_eq_mul]; ring
    obtain ⟨hA, ih'⟩ := ih (x - c t • φ t)
    have hB := err t; have hC := move t x
    refine ⟨by rw [show left θ ξ φ c x (t+1) = _ from funext e]; exact (hA.sub (hB.const_mul _)).add hC, ?_⟩
    have iAB := (hA.integrable_mul hB).const_mul (-2 * c t)
    have iAC := (hA.integrable_mul hC).const_mul 2
    have iBC := (hB.integrable_mul hC).const_mul (-2 * c t)
    have iB := hB.integrable_sq.const_mul (c t ^ 2)
    simp only [Pi.mul_apply] at iAB iAC iBC
    have s : ∫ ω, (left θ ξ φ c x (t + 1) ω) ^ 2 ∂P = ∫ ω, (left θ ξ φ c (x - c t • φ t) t ω) ^ 2 ∂P + c t ^ 2 * ∫ ω, ξ t ω ^ 2 ∂P + ∫ ω, (x ⬝ᵥ δ t ω) ^ 2 ∂P := by
      have s1 : ∀ ω, (left θ ξ φ c x (t + 1) ω) ^ 2 = ((((left θ ξ φ c (x - c t • φ t) t ω) ^ 2 + c t ^ 2 * ξ t ω ^ 2) + (x ⬝ᵥ δ t ω) ^ 2) + -2 * c t * (left θ ξ φ c (x - c t • φ t) t ω * ξ t ω) + 2 * (left θ ξ φ c (x - c t • φ t) t ω * (x ⬝ᵥ δ t ω))) + -2 * c t * (ξ t ω * (x ⬝ᵥ δ t ω)) := fun ω => by rw [e]; ring
      simp only [s1]
      have j1 : Integrable (fun ω => (left θ ξ φ c (x - c t • φ t) t ω) ^ 2 + c t ^ 2 * ξ t ω ^ 2) P := hA.integrable_sq.add iB
      have j2 : Integrable (fun ω => (left θ ξ φ c (x - c t • φ t) t ω) ^ 2 + c t ^ 2 * ξ t ω ^ 2 + (x ⬝ᵥ δ t ω) ^ 2) P := j1.add hC.integrable_sq
      have j3 : Integrable (fun ω => (left θ ξ φ c (x - c t • φ t) t ω) ^ 2 + c t ^ 2 * ξ t ω ^ 2 + (x ⬝ᵥ δ t ω) ^ 2 + -2 * c t * (left θ ξ φ c (x - c t • φ t) t ω * ξ t ω)) P := j2.add iAB
      have j4 : Integrable (fun ω => (left θ ξ φ c (x - c t • φ t) t ω) ^ 2 + c t ^ 2 * ξ t ω ^ 2 + (x ⬝ᵥ δ t ω) ^ 2 + -2 * c t * (left θ ξ φ c (x - c t • φ t) t ω * ξ t ω) + 2 * (left θ ξ φ c (x - c t • φ t) t ω * (x ⬝ᵥ δ t ω))) P := j3.add iAC
      rw [integral_add j4 iBC, integral_add j3 iAC, integral_add j2 iAB, integral_add j1 hC.integrable_sq, integral_add hA.integrable_sq iB]
      simp only [integral_const_mul, fresh, fresh_move, apart]; ring
    have pd := doubt_psd (φ := φ) h0 (fun t => (hv t).le) hQ t
    rw [s, doubt, form_add]
    by_cases hx : x = 0
    · subst hx
      have z : ∀ A : Matrix l l ℝ, form A 0 = 0 := fun A => by simp [form]
      rw [z, z, add_zero]
      have := integral_nonneg (μ := P) fun ω => sq_nonneg (left θ ξ φ c (0 - c t • φ t) t ω)
      have := integral_nonneg (μ := P) fun ω => sq_nonneg (ξ t ω)
      have := integral_nonneg (μ := P) fun ω => sq_nonneg ((0 : l → ℝ) ⬝ᵥ δ t ω)
      positivity
    · have xx : x ⬝ᵥ x ≠ 0 := fun h => hx (dotProduct_self_eq_zero.1 h)
      have gx : ((c t / (x ⬝ᵥ x)) • x) ⬝ᵥ x = c t := by rw [smul_dotProduct, smul_eq_mul, div_mul_cancel₀ _ xx]
      have k := least_width pd (φ t) (add_pos_of_pos_of_nonneg (hv t) (form_nonneg pd (φ t))) ((c t / (x ⬝ᵥ x)) • x) x
      rw [gx] at k
      have := mul_le_mul_of_nonneg_left (noise t) (sq_nonneg (c t))
      linarith [moves t x]

/-- **A memory over a learner that keeps changing never gets surer than `√(q v)`.** All rows have the features `c`, errors of variance at least `v`, moves of at least `q` along `c`, a start at least that unsure: for any directions fixed beforehand the mean square before each row is `√(q v)` or more. -/
theorem never_surer {g : ℕ → l → ℝ} {c : l → ℝ} {q v : ℝ} (hq : 0 ≤ q) (hv : 0 < v) (h : Life P e δ ξ (fun _ => c) g)
    (prior : √(q * v) ≤ ∫ ω, (c ⬝ᵥ e 0 ω) ^ 2 ∂P) (noise : ∀ t, v ≤ ∫ ω, ξ t ω ^ 2 ∂P) (moves : ∀ t, q ≤ ∫ ω, (c ⬝ᵥ δ t ω) ^ 2 ∂P) (t : ℕ) : √(q * v) ≤ ∫ ω, (c ⬝ᵥ e t ω) ^ 2 ∂P := by
  have d : ∀ (u : Unit → ℝ) (r : ℝ), (u ⬝ᵥ fun _ : Unit => r) = u () * r := fun u r => by simp [dotProduct]
  refine never_surer_one (e := fun t ω _ => c ⬝ᵥ e t ω) (δ := fun t ω _ => c ⬝ᵥ δ t ω) (ξ := ξ) (g := fun t _ => c ⬝ᵥ g t) hq hv ⟨fun t ω => ?_, fun x => ?_, h.err, fun t x => ?_, fun t u => ?_, fun t u x => ?_, fun t x => ?_⟩ prior noise moves t
  · funext _; simp only [h.step, dotProduct_sub, dotProduct_add, dotProduct_smul, d, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul, one_mul]
  · simp only [d]; exact (h.start c).const_mul _
  · simp only [d]; exact (h.move t c).const_mul _
  · simp only [d, mul_assoc, integral_const_mul, h.fresh, mul_zero]
  · have : ∀ ω, u () * (c ⬝ᵥ e t ω) * (x () * (c ⬝ᵥ δ t ω)) = u () * x () * ((c ⬝ᵥ e t ω) * (c ⬝ᵥ δ t ω)) := fun ω => by ring
    simp only [d, this, integral_const_mul, h.fresh_move, mul_zero]
  · have : ∀ ω, ξ t ω * (x () * (c ⬝ᵥ δ t ω)) = x () * (ξ t ω * (c ⬝ᵥ δ t ω)) := fun ω => by ring
    simp only [d, this, integral_const_mul, h.apart, mul_zero]
end Whole
end Bamdp.Together

#print axioms Bamdp.Together.score_mean
#print axioms Bamdp.Together.together
#print axioms Bamdp.Together.stretches
#print axioms Bamdp.Together.stretches_least
#print axioms Bamdp.Together.inner_off
#print axioms Bamdp.Together.centred_means
#print axioms Bamdp.Together.inner_grows
#print axioms Bamdp.Together.no_allowance
#print axioms Bamdp.Together.inner_real
#print axioms Bamdp.Together.means_honest
#print axioms Bamdp.Together.forget_floor
#print axioms Bamdp.Together.Life.square
#print axioms Bamdp.Together.whole_life
#print axioms Bamdp.Together.no_better
#print axioms Bamdp.Together.any_linear
#print axioms Bamdp.Together.never_surer
