import BamdpHeldPrice

/-!
# A cheap forecast that is good over a whole life

What comes next is `W φ + misfit + noise`: `φ` known features (`k` of them, `|φ| ≤ 1`), `W` fixed and not known, `d` outputs. The memory is two sums: the table `lam I + ∑ φ φᵀ`, one for all outputs, and `∑ y φᵀ`. The forecast is the ridge fit `W_r φ`, and `r` is old: the fit is solved anew only at the end of an episode of `H` steps, and only when the determinant of the table is at least `κ` times what it was at the last solving (`Rule`, `made`). The agent may act on its forecasts: the features are any function of the past.

**In short.** Write `K = k log (1 + T / (lam k))` for what `T` steps can teach (`nats`). In the mean the squared errors of the forecast in use, summed over the life, are at most a constant times `lam S + ζ² T + v d K`: the prior, the misfit, the noise. There is no second factor `K` or `log T`, neither for the old fit nor for the acts being chosen by the forecasts, and the misfit is not multiplied by `k` or a log. It is solved `K / log κ` times at most.

* **`account`**: on every path, for any features, noise, misfit and any times of solving. The errors of the steps whose fit is not too old (`Fresh`) are paid by the prior, the misfit, and noise terms. Each noise term is a noise times what was known before it, or its square times how new the feature was. All else here reads this off.
* **`cheap_forecast`**: `E ∑ |error|² ≤ 2 c (lam S + ζ² T + (2 c - 1) L v d K)` with `c = κ (1 + H / lam)`. No cap and no step left out. `lam = H` and `κ = 2` make `c = 4`, and the prior's part `8 H S`. `L = 1` is noise that is fair given all the past; for `L > 1` see below.
* **`cheap_forecast_capped`**: `L = 1`, any `lam > 0`, errors capped at `B²` a step: `c` becomes `κ`, and `H B² K / log κ` is added, one episode at the cap for each solving.
* `few_solved`: on every path the solvings number at most `K / log κ`. `few_stale`: the steps with too old a fit, at most `H` times that.
* `tame_given`: sub-Gaussian noise of width `v` is such noise. No more than mean zero and variance `v` is used.

**Noise that goes together within a chunk of `L` steps.**
* If the features and the misfit of a chunk are settled when it begins, and mean zero and variance hold given that beginning, `v` counts `L` times and nothing else changes (`cheap_forecast` with `L ∣ H`).
* `chunk_fooled`: if a feature inside a chunk may answer to what the chunk has shown, no allowance helps. Nothing is there to learn, the noise is `±1`, and the fit learns the noise as a law: the error of a fit solved anew at each chunk grows by a quarter a chunk, for ever, for every `lam` (for the rule with `κ`: by hand), and so for every one weight put on all rows, `1 / L` too. That its signs, taken as independent fair coins, have mean zero given the chunk's beginning is by hand.

**Why no second log.** The usual way bounds how far the fit is off by a width that holds at all times, about `v d K`, and pays it again for each doubling of what is known, `K` times. Here nothing is bounded at a given time. The least squares left over by the fit only grow, and end no larger than those of the true `W`. An old fit is a player that does not move for a while, and it loses to that sum at least `1 / (2 c)` of its squared errors, less the noise it could have fitted since it was solved. That noise costs `v` times how new each feature is, and newness sums to `K`.

**What it does not say.**
* All is in the mean over the noise, for each fixed `W`. No bound for nearly all paths, and none for a single step.
* The features must be known and given. Nothing here learns them.
* `S` and `v` are in the bound, not in the agent. `lam S` is paid even if `W` is easy.
* The factor `2 c (2 c - 1)` on the noise is not claimed to be needed.
* The rule must know the determinant: one factoring of the table for each episode, or `k²` work a step to keep it. The second keeps the inverse too, and then a fit that is never old costs `k² + d k` a step, the order of the sums themselves. What rare solving saves is the changing of the forecast, and all that is made from it.
* The features of a life are a hypothesis (`World`); that a given body and agent make one is not proved here.

**Not new in kind.** That ridge forecasts lose about `d K` to the best fit, whatever the rows: Vovk 2001, Azoury and Warmuth 2001. Solving when the determinant has grown: Abbasi-Yadkori, Pál and Szepesvári 2011. The determinant steps are `det_grows` and `det_mono` of `BamdpHeldPrice` and `logdet_le_trace` of `BamdpRate`.
-/

open Matrix Finset MeasureTheory ProbabilityTheory
open scoped BigOperators
set_option linter.unusedSectionVars false
namespace Bamdp.CheapForecast
open Bamdp.HeldPrice Bamdp.PricedEpisodes
variable {k : Type*} [Fintype k] [DecidableEq k]

/-! ### One output: the table, the fit, the stale fit -/

section Path
variable {lam c : ℝ} {φ : ℕ → k → ℝ} {y m n : ℕ → ℝ} {w : k → ℝ} {ρ : ℕ → Prop}

/-- What is known of each direction before step `t`: `lam I + ∑ φ φᵀ`. All outputs share this one table. -/
noncomputable def info (lam : ℝ) (φ : ℕ → k → ℝ) (t : ℕ) : Matrix k k ℝ := lam • (1 : Matrix k k ℝ) + ∑ s ∈ range t, vecMulVec (φ s) (φ s)

/-- The other sum, one per output: `∑ y φ`. -/
def told (φ : ℕ → k → ℝ) (y : ℕ → ℝ) (t : ℕ) : k → ℝ := ∑ s ∈ range t, y s • φ s

/-- The ridge fit before step `t`. -/
noncomputable def fit (lam : ℝ) (φ : ℕ → k → ℝ) (y : ℕ → ℝ) (t : ℕ) : k → ℝ := (info lam φ t)⁻¹ *ᵥ told φ y t

open Classical in
/-- When the fit in use at step `t` was solved, if it is solved anew at the end of each step with `ρ`. -/
noncomputable def held (ρ : ℕ → Prop) : ℕ → ℕ
  | 0 => 0
  | t + 1 => if ρ t then t + 1 else held ρ t

open Classical in
/-- The noise written since the last solving. -/
noncomputable def since (ρ : ℕ → Prop) (φ : ℕ → k → ℝ) (n : ℕ → ℝ) : ℕ → k → ℝ
  | 0 => 0
  | t + 1 => if ρ t then 0 else since ρ φ n t + n t • φ t

/-- The square of `z` in the widths of the table `G`. -/
noncomputable def ih (G : Matrix k k ℝ) (z : k → ℝ) : ℝ := z ⬝ᵥ G⁻¹ *ᵥ z

/-- What step `t` adds to the noise in widths. -/
noncomputable def inc (lam : ℝ) (φ : ℕ → k → ℝ) (n : ℕ → ℝ) (ρ : ℕ → Prop) (t : ℕ) : ℝ :=
  ih (info lam φ (t + 1)) (since ρ φ n t + n t • φ t) - ih (info lam φ t) (since ρ φ n t)

/-- How new the feature of step `t` is, between 0 and 1. -/
noncomputable def novel (lam : ℝ) (φ : ℕ → k → ℝ) (t : ℕ) : ℝ := ih (info lam φ (t + 1)) (φ t)

/-- After this step no direction is more than `c` times surer than when the fit in use was solved. -/
def Fresh (lam c : ℝ) (φ : ℕ → k → ℝ) (ρ : ℕ → Prop) (t : ℕ) : Prop := Under (info lam φ (t + 1)) (c • info lam φ (held ρ t))

lemma form_symm {G : Matrix k k ℝ} (h : G.PosDef) (x z : k → ℝ) : x ⬝ᵥ G *ᵥ z = z ⬝ᵥ G *ᵥ x := by
  have h1 : Gᵀ = G := by have := h.1; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
  rw [dotProduct_mulVec, ← mulVec_transpose, h1, dotProduct_comm]

lemma mul_inv_vec {G : Matrix k k ℝ} (h : G.PosDef) (z : k → ℝ) : G *ᵥ (G⁻¹ *ᵥ z) = z := by
  rw [mulVec_mulVec, mul_nonsing_inv _ h.det_pos.ne'.isUnit, one_mulVec]

lemma ih_nonneg {G : Matrix k k ℝ} (h : G.PosDef) (z : k → ℝ) : 0 ≤ ih G z := Gaussian.form_nonneg h.inv z

/-- Finishing the square. -/
lemma gain {G : Matrix k k ℝ} (h : G.PosDef) (x z : k → ℝ) : 2 * (x ⬝ᵥ z) - x ⬝ᵥ G *ᵥ x ≤ ih G z := by
  have h1 := Gaussian.form_nonneg h (x - G⁻¹ *ᵥ z)
  rw [mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, mul_inv_vec h, form_symm h (G⁻¹ *ᵥ z) x, mul_inv_vec h, dotProduct_comm (G⁻¹ *ᵥ z) z] at h1
  rw [ih]; linarith

lemma ih_anti {G G' : Matrix k k ℝ} (h : G.PosDef) (h' : G'.PosDef) (u : Under G G') (z : k → ℝ) : ih G' z ≤ ih G z := by
  have h1 := gain h (G'⁻¹ *ᵥ z) z
  have h2 := u (G'⁻¹ *ᵥ z)
  rw [mul_inv_vec h', dotProduct_comm _ z] at h2
  rw [dotProduct_comm _ z] at h1
  rw [ih]; linarith

lemma ih_add {G : Matrix k k ℝ} (h : G.PosDef) (x z : k → ℝ) (a : ℝ) : ih G (x + a • z) = ih G x + 2 * a * (x ⬝ᵥ G⁻¹ *ᵥ z) + a ^ 2 * ih G z := by
  simp only [ih, mulVec_add, mulVec_smul, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul]
  rw [form_symm h.inv z x]; ring

lemma ih_zero (G : Matrix k k ℝ) : ih G 0 = 0 := by simp [ih]

lemma info_pos (hl : 0 < lam) (t : ℕ) : (info lam φ t).PosDef :=
  (PosDef.one.smul hl).add_posSemidef (posSemidef_sum _ fun s _ => by simpa using posSemidef_vecMulVec_self_star (φ s))

lemma info_succ (t : ℕ) : info lam φ (t + 1) = info lam φ t + vecMulVec (φ t) (φ t) := by rw [info, sum_range_succ, ← add_assoc]; rfl

lemma told_succ (t : ℕ) : told φ y (t + 1) = told φ y t + y t • φ t := sum_range_succ _ _

lemma info_succ_vec (t : ℕ) (x : k → ℝ) : info lam φ (t + 1) *ᵥ x = info lam φ t *ᵥ x + (φ t ⬝ᵥ x) • φ t := by
  rw [info_succ, add_mulVec, vecMulVec_mulVec]; simp

lemma info_succ_form (t : ℕ) (x : k → ℝ) : x ⬝ᵥ info lam φ (t + 1) *ᵥ x = x ⬝ᵥ info lam φ t *ᵥ x + (φ t ⬝ᵥ x) ^ 2 := by
  rw [info_succ_vec, dotProduct_add, dotProduct_smul, smul_eq_mul, dotProduct_comm x (φ t)]; ring

lemma info_up (t : ℕ) : Under (info lam φ t) (info lam φ (t + 1)) := fun x => by rw [info_succ_form]; nlinarith [sq_nonneg (φ t ⬝ᵥ x)]

lemma info_mono {s t : ℕ} (h : s ≤ t) : Under (info lam φ s) (info lam φ t) := by
  induction t, h using Nat.le_induction with
  | base => exact fun x => le_rfl
  | succ t _ i => exact fun x => (i x).trans (info_up t x)

lemma held_le (t : ℕ) : held ρ t ≤ t := by
  induction t with
  | zero => exact le_rfl
  | succ t i => rw [held]; split_ifs <;> omega

lemma novel_nonneg (hl : 0 < lam) (t : ℕ) : 0 ≤ novel lam φ t := ih_nonneg (info_pos hl _) _

lemma novel_le (hl : 0 < lam) (t : ℕ) : novel lam φ t ≤ 1 := by
  have h1 := info_succ_form (lam := lam) (φ := φ) t ((info lam φ (t + 1))⁻¹ *ᵥ φ t)
  have h2 := Gaussian.form_nonneg (info_pos (φ := φ) hl t) ((info lam φ (t + 1))⁻¹ *ᵥ φ t)
  rw [mul_inv_vec (info_pos hl _), dotProduct_comm _ (φ t)] at h1
  change novel lam φ t = _ + novel lam φ t ^ 2 at h1
  nlinarith [novel_nonneg (φ := φ) hl t]

/-- The squares left if the readout is `g`, the ridge with them. -/
noncomputable def off (lam : ℝ) (φ : ℕ → k → ℝ) (y : ℕ → ℝ) (g : k → ℝ) (t : ℕ) : ℝ := ∑ s ∈ range t, y s ^ 2 - 2 * (g ⬝ᵥ told φ y t) + g ⬝ᵥ info lam φ t *ᵥ g

/-- The squares that no readout avoids. -/
noncomputable def least (lam : ℝ) (φ : ℕ → k → ℝ) (y : ℕ → ℝ) (t : ℕ) : ℝ := ∑ s ∈ range t, y s ^ 2 - ih (info lam φ t) (told φ y t)

lemma off_eq (hl : 0 < lam) (g : k → ℝ) (t : ℕ) : off lam φ y g t = least lam φ y t + ih (info lam φ t) (told φ y t - info lam φ t *ᵥ g) := by
  have h := info_pos (φ := φ) hl t
  have e := ih_add h (told φ y t) (info lam φ t *ᵥ g) (-1)
  have e1 : (info lam φ t)⁻¹ *ᵥ (info lam φ t *ᵥ g) = g := by rw [mulVec_mulVec, nonsing_inv_mul _ h.det_pos.ne'.isUnit, one_mulVec]
  rw [neg_one_smul, ← sub_eq_add_neg, e1] at e
  rw [e, off, least]
  have e2 : ih (info lam φ t) (info lam φ t *ᵥ g) = g ⬝ᵥ info lam φ t *ᵥ g := by rw [ih, e1, dotProduct_comm]
  rw [e2, dotProduct_comm (told φ y t)]; ring

lemma off_succ (g : k → ℝ) (t : ℕ) : off lam φ y g (t + 1) = off lam φ y g t + (y t - g ⬝ᵥ φ t) ^ 2 := by
  rw [off, off, sum_range_succ, told_succ, info_succ_form, dotProduct_add, dotProduct_smul, smul_eq_mul, dotProduct_comm (φ t) g]; ring

lemma off_sum (g : k → ℝ) (t : ℕ) : off lam φ y g t = ∑ s ∈ range t, (y s - g ⬝ᵥ φ s) ^ 2 + lam * (g ⬝ᵥ g) := by
  induction t with
  | zero => simp [off, told, info, smul_mulVec]
  | succ t i => rw [off_succ, i, sum_range_succ]; ring

/-- How far the fit solved at `r` is off at step `t` from what is to be forecast there. -/
noncomputable def err (lam : ℝ) (φ : ℕ → k → ℝ) (y m : ℕ → ℝ) (w : k → ℝ) (r t : ℕ) : ℝ := fit lam φ y r ⬝ᵥ φ t - (w ⬝ᵥ φ t + m t)

open Classical in
/-- What the noise of step `t` is multiplied by, known before it. -/
noncomputable def lever (lam c : ℝ) (φ : ℕ → k → ℝ) (y m : ℕ → ℝ) (w : k → ℝ) (ρ : ℕ → Prop) (t : ℕ) : ℝ :=
  if Fresh lam c φ ρ t then err lam φ y m w (held ρ t) t else (1 - novel lam φ t) * err lam φ y m w t t

/-- Two parts of a square, one of them small because the table has not grown much. -/
lemma part {G J : Matrix k k ℝ} (h : G.PosDef) (hc : 1 < c) (u : Under G (c • J)) {N E : k → ℝ} {ε : ℝ} (hε : 0 ≤ ε)
    (hE : ∀ x, (E ⬝ᵥ x) ^ 2 ≤ ε * (x ⬝ᵥ G *ᵥ x - x ⬝ᵥ J *ᵥ x)) : ih G (N - E) ≤ (1 - 1 / (2 * c)) * ε + (2 * c - 1) * ih G N := by
  have c0 : 0 < c := by linarith
  have h1 := hE (G⁻¹ *ᵥ E)
  have h2 := u (G⁻¹ *ᵥ E)
  rw [smul_mulVec, dotProduct_smul, smul_eq_mul] at h2
  rw [mul_inv_vec h] at h1 h2
  rw [dotProduct_comm (G⁻¹ *ᵥ E) E] at h1 h2
  change ih G E ^ 2 ≤ ε * (ih G E - _) at h1
  change ih G E ≤ _ at h2
  have p := ih_nonneg h E
  have h3 : c * ih G E ≤ (c - 1) * ε := by
    rcases p.eq_or_lt with q | q
    · rw [← q]; nlinarith
    · refine le_of_mul_le_mul_right ?_ q
      nlinarith [mul_le_mul_of_nonneg_left h2 hε, mul_le_mul_of_nonneg_left h1 c0.le]
  have s0 : 0 < 2 * (c - 1) := by linarith
  have h4 := ih_nonneg h (E + (2 * (c - 1)) • N)
  have h5 := ih_add h N E (-1)
  rw [ih_add h, form_symm h.inv E N] at h4
  rw [neg_one_smul, ← sub_eq_add_neg] at h5
  have h6 : 0 ≤ ih G E / (2 * (c - 1)) + 2 * (N ⬝ᵥ G⁻¹ *ᵥ E) + 2 * (c - 1) * ih G N := by
    have := div_nonneg h4 s0.le
    refine this.trans_eq ?_; field_simp
  have h7 : ih G E + ih G E / (2 * (c - 1)) ≤ (1 - 1 / (2 * c)) * ε := by
    have e1 : ih G E + ih G E / (2 * (c - 1)) = (c * ih G E) * ((2 * c - 1) / (2 * (c - 1) * c)) := by field_simp; ring
    have e2 : (1 - 1 / (2 * c)) * ε = ((c - 1) * ε) * ((2 * c - 1) / (2 * (c - 1) * c)) := by
      have : c - 1 ≠ 0 := by linarith
      field_simp
    rw [e1, e2]; exact mul_le_mul_of_nonneg_right h3 (div_nonneg (by linarith) (by positivity))
  rw [h5]; linarith

open Classical in
/-- What the steps so far must have left over, whatever the readout. -/
noncomputable def due (lam c : ℝ) (φ : ℕ → k → ℝ) (y m n : ℕ → ℝ) (w : k → ℝ) (ρ : ℕ → Prop) (t : ℕ) : ℝ :=
  ∑ s ∈ range t, (n s ^ 2 - 2 * n s * lever lam c φ y m w ρ s + if Fresh lam c φ ρ s then err lam φ y m w (held ρ s) s ^ 2 / (2 * c) - (2 * c - 1) * inc lam φ n ρ s else - (novel lam φ s * n s ^ 2))

lemma least_ge (hl : 0 < lam) (hc : 1 < c) (hy : ∀ t, y t = w ⬝ᵥ φ t + m t + n t) (t : ℕ) :
    due lam c φ y m n w ρ t ≤ least lam φ y t ∧ (Under (info lam φ t) (c • info lam φ (held ρ t)) → ∃ (E : k → ℝ) (ε : ℝ), 0 ≤ ε ∧
      (∀ x, (E ⬝ᵥ x) ^ 2 ≤ ε * (x ⬝ᵥ info lam φ t *ᵥ x - x ⬝ᵥ info lam φ (held ρ t) *ᵥ x)) ∧
      told φ y t - info lam φ t *ᵥ fit lam φ y (held ρ t) = since ρ φ n t - E ∧
      due lam c φ y m n w ρ t + (1 - 1 / (2 * c)) * ε + (2 * c - 1) * ih (info lam φ t) (since ρ φ n t) ≤ off lam φ y (fit lam φ y (held ρ t)) t) := by
  have anew : ∀ t, held ρ t = t → since ρ φ n t = 0 → due lam c φ y m n w ρ t ≤ least lam φ y t → ∃ (E : k → ℝ) (ε : ℝ), 0 ≤ ε ∧
      (∀ x, (E ⬝ᵥ x) ^ 2 ≤ ε * (x ⬝ᵥ info lam φ t *ᵥ x - x ⬝ᵥ info lam φ (held ρ t) *ᵥ x)) ∧
      told φ y t - info lam φ t *ᵥ fit lam φ y (held ρ t) = since ρ φ n t - E ∧
      due lam c φ y m n w ρ t + (1 - 1 / (2 * c)) * ε + (2 * c - 1) * ih (info lam φ t) (since ρ φ n t) ≤ off lam φ y (fit lam φ y (held ρ t)) t := fun t e1 e2 h => by
    have e3 : told φ y t - info lam φ t *ᵥ fit lam φ y t = 0 := by rw [fit, mul_inv_vec (info_pos hl t), sub_self]
    refine ⟨0, 0, le_rfl, fun x => by simp, by rw [e1, e2, e3, sub_zero], ?_⟩
    rw [e1, e2, off_eq hl, e3, ih_zero]; linarith
  induction t with
  | zero =>
    have h0 : due lam c φ y m n w ρ 0 ≤ least lam φ y 0 := by simp [due, least, told, ih]
    exact ⟨h0, fun _ => anew 0 rfl rfl h0⟩
  | succ t i =>
    obtain ⟨i1, i2⟩ := i
    have G0 := info_pos (φ := φ) hl t
    have G1 := info_pos (φ := φ) hl (t + 1)
    have ds : due lam c φ y m n w ρ (t + 1) = due lam c φ y m n w ρ t + _ := sum_range_succ _ _
    have res : ∀ r, y t - fit lam φ y r ⬝ᵥ φ t = n t - err lam φ y m w r t := fun r => by rw [hy, err]; ring
    by_cases f : Fresh lam c φ ρ t
    · obtain ⟨E, ε, e0, eC, eq, ei⟩ := i2 fun x => (info_up t x).trans (f x)
      rw [lever, ite_eq_left f, ite_eq_left f] at ds
      set g := fit lam φ y (held ρ t) with hg
      set e := err lam φ y m w (held ρ t) t with he
      have eC' : ∀ x, ((E + e • φ t) ⬝ᵥ x) ^ 2 ≤ (ε + e ^ 2) * (x ⬝ᵥ info lam φ (t + 1) *ᵥ x - x ⬝ᵥ info lam φ (held ρ t) *ᵥ x) := fun x => by
        rw [info_succ_form, add_dotProduct, smul_dotProduct, smul_eq_mul]
        have h1 := eC x
        set Q := x ⬝ᵥ info lam φ t *ᵥ x - x ⬝ᵥ info lam φ (held ρ t) *ᵥ x with hQ
        have Q0 : 0 ≤ Q := sub_nonneg.2 (info_mono (held_le t) x)
        set p := φ t ⬝ᵥ x
        have h2 : 2 * ((E ⬝ᵥ x) * (e * p)) ≤ ε * p ^ 2 + e ^ 2 * Q := by
          have h3 : ((E ⬝ᵥ x) * (e * p)) ^ 2 ≤ (ε * p ^ 2) * (e ^ 2 * Q) := by
            have := mul_le_mul_of_nonneg_right h1 (sq_nonneg (e * p)); nlinarith
          have a0 : 0 ≤ ε * p ^ 2 := by positivity
          have b0 : 0 ≤ e ^ 2 * Q := by positivity
          exact abs_le_of_sq_le_sq' (by nlinarith [sq_nonneg (ε * p ^ 2 - e ^ 2 * Q)]) (add_nonneg a0 b0) |>.2
        have : x ⬝ᵥ info lam φ t *ᵥ x + p ^ 2 - x ⬝ᵥ info lam φ (held ρ t) *ᵥ x = Q + p ^ 2 := by rw [hQ]; ring
        rw [this]; nlinarith
      have eq' : told φ y (t + 1) - info lam φ (t + 1) *ᵥ g = (since ρ φ n t + n t • φ t) - (E + e • φ t) := by
        have h1 : (y t - g ⬝ᵥ φ t) • φ t = n t • φ t - e • φ t := by rw [res, sub_smul]
        rw [told_succ, info_succ_vec, dotProduct_comm (φ t) g]
        rw [sub_smul] at h1
        calc _ = (told φ y t - info lam φ t *ᵥ g) + (y t • φ t - (g ⬝ᵥ φ t) • φ t) := by abel
          _ = _ := by rw [eq, h1]; abel
      have ei' : due lam c φ y m n w ρ (t + 1) + (1 - 1 / (2 * c)) * (ε + e ^ 2) + (2 * c - 1) * ih (info lam φ (t + 1)) (since ρ φ n t + n t • φ t) ≤ off lam φ y g (t + 1) := by
        rw [off_succ, res, ds, inc]
        have : e ^ 2 / (2 * c) = 1 / (2 * c) * e ^ 2 := by ring
        rw [this]; nlinarith
      have out : due lam c φ y m n w ρ (t + 1) ≤ least lam φ y (t + 1) := by
        have h1 := part G1 hc f (add_nonneg e0 (sq_nonneg e)) (N := since ρ φ n t + n t • φ t) eC'
        have h2 := off_eq (y := y) (φ := φ) hl g (t + 1)
        rw [eq'] at h2; linarith
      refine ⟨out, fun _ => ?_⟩
      by_cases r : ρ t
      · exact anew _ (by rw [held, ite_eq_left r]) (by rw [since, ite_eq_left r]) out
      · rw [held, ite_eq_right r, since, ite_eq_right r]
        exact ⟨_, _, add_nonneg e0 (sq_nonneg e), eC', eq', ei'⟩
    · have out : due lam c φ y m n w ρ (t + 1) ≤ least lam φ y (t + 1) := by
        rw [lever, ite_eq_right f, ite_eq_right f] at ds
        have h1 := off_eq (y := y) (φ := φ) hl (fit lam φ y t) (t + 1)
        have h2 := off_eq (y := y) (φ := φ) hl (fit lam φ y t) t
        have h3 : told φ y t - info lam φ t *ᵥ fit lam φ y t = 0 := by rw [fit, mul_inv_vec G0, sub_self]
        have h4 : told φ y (t + 1) - info lam φ (t + 1) *ᵥ fit lam φ y t = 0 + (n t - err lam φ y m w t t) • φ t := by
          rw [← res, told_succ, info_succ_vec, dotProduct_comm (φ t), sub_smul, ← h3]; abel
        rw [h3, ih_zero] at h2
        rw [h4, ih_add G1, ih_zero, zero_dotProduct, off_succ, res, h2] at h1
        change _ = _ + (_ + _ * novel lam φ t) at h1
        have a := novel_le (φ := φ) hl t
        rw [ds]; nlinarith [mul_nonneg (sub_nonneg.2 a) (sq_nonneg (err lam φ y m w t t))]
      refine ⟨out, fun u => ?_⟩
      by_cases r : ρ t
      · exact anew _ (by rw [held, ite_eq_left r]) (by rw [since, ite_eq_left r]) out
      · rw [held, ite_eq_right r] at u; exact absurd u f

open Classical in
/-- **The whole account, on every path.** Whatever the features, the noise, the misfit and the times of solving. Of the right side only the noise terms are random, and each of them is a noise times something known before it, or a square of noise times how new the feature was. -/
theorem account (hl : 0 < lam) (hc : 1 < c) (hy : ∀ t, y t = w ⬝ᵥ φ t + m t + n t) (T : ℕ) :
    ∑ t ∈ range T, (if Fresh lam c φ ρ t then err lam φ y m w (held ρ t) t ^ 2 else 0) ≤ 2 * c * (lam * (w ⬝ᵥ w) + ∑ t ∈ range T, (m t ^ 2 + 2 * n t * (m t + lever lam c φ y m w ρ t)
      + if Fresh lam c φ ρ t then (2 * c - 1) * inc lam φ n ρ t else novel lam φ t * n t ^ 2)) := by
  have h1 := (least_ge (m := m) (n := n) (w := w) (ρ := ρ) hl hc hy T).1
  have h2 := off_eq (y := y) (φ := φ) hl w T
  have h3 := ih_nonneg (info_pos (φ := φ) hl T) (told φ y T - info lam φ T *ᵥ w)
  rw [off_sum] at h2
  have h4 : due lam c φ y m n w ρ T ≤ ∑ s ∈ range T, (y s - w ⬝ᵥ φ s) ^ 2 + lam * (w ⬝ᵥ w) := by linarith
  have c0 : 0 < 2 * c := by linarith
  rw [← div_le_iff₀' c0, sum_div, ← sub_nonneg]
  rw [due, ← sub_nonneg] at h4
  refine h4.trans_eq ?_
  rw [add_comm, add_sub_assoc, add_sub_assoc, ← sum_sub_distrib, ← sum_sub_distrib]
  congr 1; refine sum_congr rfl fun t _ => ?_
  rw [hy]; split_ifs <;> ring
end Path

/-! ### How often it is solved, and how much there is to learn -/

section Count
variable {lam κ : ℝ} {φ : ℕ → k → ℝ} {n : ℕ → ℝ} {ρ : ℕ → Prop} {H L : ℕ}

/-- What `T` features can teach at most, in nats: `k log (1 + T / (lam k))`. -/
noncomputable def nats (k : Type*) [Fintype k] (lam : ℝ) (T : ℕ) : ℝ := Fintype.card k * Real.log (1 + T / (lam * Fintype.card k))

open Classical in
/-- When the fit in use was solved under the rule: at the end of an episode of `H` steps, if the determinant of the table is at least `κ` times what it was at the last solving. -/
noncomputable def made (lam κ : ℝ) (H : ℕ) (φ : ℕ → k → ℝ) : ℕ → ℕ
  | 0 => 0
  | t + 1 => if H ∣ t + 1 ∧ Real.log κ + Real.log (info lam φ (made lam κ H φ t)).det ≤ Real.log (info lam φ (t + 1)).det then t + 1 else made lam κ H φ t

/-- **The rule**: solve at the end of step `t`? -/
def Rule (lam κ : ℝ) (H : ℕ) (φ : ℕ → k → ℝ) (t : ℕ) : Prop :=
  H ∣ t + 1 ∧ Real.log κ + Real.log (info lam φ (made lam κ H φ t)).det ≤ Real.log (info lam φ (t + 1)).det

lemma made_held (t : ℕ) : held (Rule lam κ H φ) t = made lam κ H φ t := by
  induction t with
  | zero => rfl
  | succ t i =>
    rw [held, made, i]
    by_cases r : Rule lam κ H φ t
    · rw [ite_eq_left r, ite_eq_left (show _ ∧ _ from r)]
    · rw [ite_eq_right r, ite_eq_right (show ¬ (_ ∧ _) from r)]

lemma novel_log (hl : 0 < lam) (t : ℕ) : novel lam φ t ≤ Real.log (info lam φ (t + 1)).det - Real.log (info lam φ t).det := by
  have G0 := info_pos (φ := φ) hl t
  have G1 := info_pos (φ := φ) hl (t + 1)
  have h1 : (info lam φ t).det = (info lam φ (t + 1)).det * (1 - novel lam φ t) := by
    have e : info lam φ t = info lam φ (t + 1) + replicateCol Unit (-φ t) * replicateRow Unit (φ t) := by
      rw [← vecMulVec_eq, neg_vecMulVec, info_succ]; abel
    conv_lhs => rw [e]
    rw [det_add_replicateCol_mul_replicateRow G1.det_pos.ne'.isUnit]
    congr 1
    simp only [det_unique, Matrix.mul_assoc]
    rw [novel, ih, sub_eq_add_neg]
    rw [← dotProduct_neg, ← mulVec_neg]; rfl
  have h2 : 0 < 1 - novel lam φ t := by
    have := G0.det_pos; rw [h1] at this; exact (pos_iff_pos_of_mul_pos this).1 G1.det_pos
  rw [h1, Real.log_mul G1.det_pos.ne' h2.ne']
  linarith [Real.log_le_sub_one_of_pos h2]

lemma log_start : Real.log (info lam φ 0).det = Fintype.card k * Real.log lam := by simp [info]

lemma log_end (hl : 0 < lam) (hφ : ∀ t, φ t ⬝ᵥ φ t ≤ 1) (T : ℕ) : Real.log (info lam φ T).det - Real.log (info lam φ 0).det ≤ nats k lam T := by
  rcases isEmpty_or_nonempty k with e | e
  · simp [nats]
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have h1 := Gaussian.logdet_le_trace (info_pos (φ := φ) hl T)
  have h2 : (info lam φ T).trace ≤ Fintype.card k * lam + T := by
    rw [info, trace_add, trace_smul, trace_one, trace_sum, smul_eq_mul, mul_comm]
    have := sum_le_card_nsmul (range T) (fun t => (vecMulVec (φ t) (φ t)).trace) 1 fun t _ => by rw [trace_vecMulVec]; exact hφ t
    simp only [card_range, nsmul_eq_mul, mul_one] at this; linarith
  have h3 : Real.log ((info lam φ T).trace / Fintype.card k) ≤ Real.log lam + Real.log (1 + T / (lam * Fintype.card k)) := by
    rw [← Real.log_mul hl.ne' (by positivity)]
    refine Real.log_le_log (div_pos (info_pos hl T).trace_pos hd) ?_
    rw [div_le_iff₀ hd]; refine h2.trans_eq ?_; field_simp
  rw [log_start, nats]; nlinarith [mul_le_mul_of_nonneg_left h3 hd.le]

lemma novel_sum (hl : 0 < lam) (hφ : ∀ t, φ t ⬝ᵥ φ t ≤ 1) (T : ℕ) : ∑ t ∈ range T, novel lam φ t ≤ nats k lam T := by
  refine (sum_le_sum fun t _ => novel_log hl t).trans ?_
  rw [sum_range_sub fun t => Real.log (info lam φ t).det]; exact log_end hl hφ T

open Classical in
/-- **The solvings are few**, on every path: `k log (1 + T / (lam k)) / log κ` at most in `T` steps. -/
theorem few_solved (hl : 0 < lam) (hκ : 1 < κ) (hφ : ∀ t, φ t ⬝ᵥ φ t ≤ 1) (T : ℕ) :
    (#{t ∈ range T | Rule lam κ H φ t} : ℝ) ≤ nats k lam T / Real.log κ := by
  have l0 := Real.log_pos hκ
  have key : ∀ T, #{t ∈ range T | Rule lam κ H φ t} * Real.log κ + Real.log (info lam φ 0).det ≤ Real.log (info lam φ (made lam κ H φ T)).det := fun T => by
    induction T with
    | zero => simp [made]
    | succ T i =>
      rw [range_add_one, filter_insert]
      by_cases r : Rule lam κ H φ T
      · rw [ite_eq_left r, card_insert_of_notMem (by simp), made]
        rw [ite_eq_left (show _ ∧ _ from r)]; push_cast; linarith [r.2]
      · rw [ite_eq_right r, made, ite_eq_right (show ¬ (_ ∧ _) from r)]; exact i
  have h1 := key T
  have h2 := det_mono (info_pos (φ := φ) hl _) (info_pos (φ := φ) hl T) (info_mono (by rw [← made_held]; exact held_le T : made lam κ H φ T ≤ T))
  rw [le_div_iff₀ l0]; linarith [log_end hl hφ T]

lemma held_still (hρ : ∀ t, ρ t → H ∣ t + 1) (a : ℕ) {j : ℕ} (hj : j < H) : held ρ (a * H + j) = held ρ (a * H) := by
  induction j with
  | zero => rfl
  | succ j i =>
    rw [← add_assoc, held, ite_eq_right, i (by omega)]
    intro r
    have := (Nat.dvd_add_right (Dvd.intro_left a rfl)).1 (by simpa [add_assoc] using hρ _ r : H ∣ a * H + (j + 1))
    exact absurd (Nat.le_of_dvd (by omega) this) (by omega)

/-- At the start of an episode no direction is more than `κ` times surer than when the fit in use was solved. -/
lemma start_under (hl : 0 < lam) (hκ : 1 < κ) (i : ℕ) : Under (info lam φ (i * H)) (κ • info lam φ (made lam κ H φ (i * H))) := by
  have refl : ∀ t, Under (info lam φ t) (κ • info lam φ t) := fun t x => by
    rw [smul_mulVec, dotProduct_smul, smul_eq_mul]; nlinarith [Gaussian.form_nonneg (info_pos (φ := φ) hl t) x]
  rcases h : i * H with _ | t
  · exact refl 0
  · rw [made]; split_ifs with r
    · exact refl _
    · have hd : H ∣ t + 1 := h ▸ Dvd.intro_left i rfl
      have hm : made lam κ H φ t ≤ t + 1 := by rw [← made_held]; exact (held_le t).trans (Nat.le_succ t)
      by_contra u
      exact r ⟨hd, det_grows (info_pos hl _) (info_pos hl _) hκ (info_mono hm) u⟩

/-- A step that finds its fit too old is in an episode that ends in a solving. -/
lemma stale_solved (hl : 0 < lam) (hκ : 1 < κ) (h0 : 0 < H) {t : ℕ} (h : ¬ Fresh lam κ φ (Rule lam κ H φ) t) : Rule lam κ H φ ((t / H) * H + (H - 1)) := by
  have e1 : t / H * H + (H - 1) + 1 = (t / H + 1) * H := by rw [add_mul, one_mul]; omega
  have e2 : t / H * H + t % H = t := by rw [mul_comm]; exact Nat.div_add_mod t H
  have e3 := Nat.mod_lt t h0
  refine ⟨by rw [e1]; exact Dvd.intro_left _ rfl, ?_⟩
  have h1 := held_still (ρ := Rule lam κ H φ) (fun t r => r.1) (t / H) e3
  have h2 := held_still (ρ := Rule lam κ H φ) (fun t r => r.1) (t / H) (show H - 1 < H by omega)
  rw [e2] at h1
  rw [← made_held, h2, ← h1]
  refine det_grows (info_pos hl _) (info_pos hl _) hκ (info_mono ((held_le t).trans (by omega))) fun u => h fun x => ?_
  exact (info_mono (show t + 1 ≤ t / H * H + (H - 1) + 1 by omega) x).trans (u x)

open Classical in
/-- **Steps with too old a fit are few**: the solvings times the length of an episode. -/
theorem few_stale (hl : 0 < lam) (hκ : 1 < κ) (h0 : 0 < H) (hφ : ∀ t, φ t ⬝ᵥ φ t ≤ 1) (M : ℕ) :
    (#{t ∈ range (M * H) | ¬ Fresh lam κ φ (Rule lam κ H φ) t} : ℝ) ≤ H * (nats k lam (M * H) / Real.log κ) := by
  have h1 : #{t ∈ range (M * H) | ¬ Fresh lam κ φ (Rule lam κ H φ) t} ≤ H * #{t ∈ range (M * H) | Rule lam κ H φ t} := by
    refine card_le_mul_card_image_of_maps_to (f := fun t => t / H * H + (H - 1)) (fun t ht => ?_) H fun b _ => ?_
    · rw [mem_filter, mem_range] at ht ⊢
      refine ⟨?_, stale_solved hl hκ h0 ht.2⟩
      have h3 : t / H + 1 ≤ M := (Nat.div_lt_iff_lt_mul h0).2 ht.1
      have := Nat.mul_le_mul_right H h3
      rw [add_mul, one_mul] at this; omega
    · refine (card_le_card (t := Ico (b - (H - 1)) (b - (H - 1) + H)) fun t ht => ?_).trans (by simp)
      have h2 := (mem_filter.1 ht).2
      have e2 : t / H * H + t % H = t := by rw [mul_comm]; exact Nat.div_add_mod t H
      have e3 := Nat.mod_lt t h0
      rw [mem_Ico]; omega
  calc (_ : ℝ) ≤ ((H * #{t ∈ range (M * H) | Rule lam κ H φ t} : ℕ) : ℝ) := Nat.cast_le.2 h1
    _ ≤ _ := by push_cast; exact mul_le_mul_of_nonneg_left (by exact_mod_cast few_solved hl hκ hφ (M * H)) (Nat.cast_nonneg H)

/-- With a prior worth `lam` rows, no fit is ever older than `κ (1 + H / lam)` times. -/
lemma always_fresh (hl : 0 < lam) (hκ : 1 < κ) (h0 : 0 < H) (hφ : ∀ t, φ t ⬝ᵥ φ t ≤ 1) (t : ℕ) : Fresh lam (κ * (1 + H / lam)) φ (Rule lam κ H φ) t := by
  have e2 : t / H * H + t % H = t := by rw [mul_comm]; exact Nat.div_add_mod t H
  have e3 := Nat.mod_lt t h0
  have h1 := held_still (ρ := Rule lam κ H φ) (fun t r => r.1) (t / H) e3
  rw [e2] at h1
  have grow : ∀ a j x, x ⬝ᵥ info lam φ (a + j) *ᵥ x ≤ x ⬝ᵥ info lam φ a *ᵥ x + j * (x ⬝ᵥ x) := fun a j x => by
    induction j with
    | zero => simp
    | succ j i =>
      rw [← add_assoc, info_succ_form]
      have h2 : (φ (a + j) ⬝ᵥ x) ^ 2 ≤ (φ (a + j) ⬝ᵥ φ (a + j)) * (x ⬝ᵥ x) := by
        have := sum_mul_sq_le_sq_mul_sq univ (φ (a + j)) x
        simpa only [dotProduct, ← sq] using this
      have h3 : 0 ≤ x ⬝ᵥ x := sum_nonneg fun i _ => mul_self_nonneg _
      push_cast; nlinarith [hφ (a + j)]
  intro x
  have h2 := grow (t / H * H) (t % H + 1) x
  have h3 := start_under (φ := φ) (H := H) hl hκ (t / H) x
  have h4 : lam * (x ⬝ᵥ x) ≤ x ⬝ᵥ info lam φ (t / H * H) *ᵥ x := by
    have := info_mono (lam := lam) (φ := φ) (Nat.zero_le (t / H * H)) x
    simpa [info, smul_mulVec] using this
  have h5 : 0 ≤ x ⬝ᵥ x := sum_nonneg fun i _ => mul_self_nonneg _
  have h6 : ((t % H + 1 : ℕ) : ℝ) ≤ H := by exact_mod_cast e3
  rw [show t / H * H + (t % H + 1) = t + 1 by omega] at h2
  rw [h1, made_held]
  rw [smul_mulVec, dotProduct_smul, smul_eq_mul] at h3 ⊢
  have h7 : (H : ℝ) * (x ⬝ᵥ x) ≤ H / lam * (x ⬝ᵥ info lam φ (t / H * H) *ᵥ x) := by
    rw [div_mul_eq_mul_div, le_div_iff₀ hl]; nlinarith [mul_le_mul_of_nonneg_left h4 (Nat.cast_nonneg (α := ℝ) H)]
  have h8 : 0 ≤ 1 + (H : ℝ) / lam := by positivity
  calc _ ≤ (1 + H / lam) * (x ⬝ᵥ info lam φ (t / H * H) *ᵥ x) := by nlinarith [mul_le_mul_of_nonneg_right h6 h5]
    _ ≤ (1 + H / lam) * (κ * _) := mul_le_mul_of_nonneg_left h3 h8
    _ = _ := by ring
end Count

/-! ### The noise in widths, step by step and chunk by chunk -/

section Chunk
variable {lam c : ℝ} {φ : ℕ → k → ℝ} {n : ℕ → ℝ} {ρ : ℕ → Prop} {L : ℕ}

/-- What the noise of step `t` meets of the noise written before its chunk of `L` steps. -/
noncomputable def tilt (lam : ℝ) (φ : ℕ → k → ℝ) (n : ℕ → ℝ) (ρ : ℕ → Prop) (L t : ℕ) : ℝ := since ρ φ n (t / L * L) ⬝ᵥ (info lam φ ((t / L + 1) * L))⁻¹ *ᵥ φ t

lemma inc_le (hl : 0 < lam) (t : ℕ) : inc lam φ n ρ t ≤ 2 * n t * tilt lam φ n ρ 1 t + novel lam φ t * n t ^ 2 := by
  have h := ih_anti (info_pos (φ := φ) hl t) (info_pos hl (t + 1)) (info_up t) (since ρ φ n t)
  rw [inc, ih_add (info_pos hl _), tilt, novel]; simp only [Nat.div_one, mul_one]; linarith

lemma ih_sum {G : Matrix k k ℝ} (h : G.PosDef) (z : ℕ → k → ℝ) (L : ℕ) : ih G (∑ j ∈ range L, z j) ≤ L * ∑ j ∈ range L, ih G (z j) := by
  obtain ⟨C, hC⟩ := root h.inv.posSemidef
  have e : ∀ x, ih G x = ∑ i, (C *ᵥ x) i ^ 2 := fun x => by rw [ih, hC, form_root]; exact sum_congr rfl fun i _ => (sq _).symm
  simp only [e]
  rw [sum_comm, mul_sum]
  refine sum_le_sum fun i _ => ?_
  have := sum_mul_sq_le_sq_mul_sq (range L) (fun _ => (1 : ℝ)) fun j => (C *ᵥ z j) i
  simp only [one_mul, one_pow, sum_const, card_range, nsmul_eq_mul, mul_one] at this
  rwa [mulVec_sum, Finset.sum_apply]

/-- **Noise that goes together within a chunk counts at most `L` times.** -/
lemma inc_chunks (hl : 0 < lam) (h0 : 0 < L) (hρ : ∀ t, ρ t → L ∣ t + 1) (M : ℕ) :
    ∑ t ∈ range (M * L), inc lam φ n ρ t ≤ ∑ t ∈ range (M * L), (2 * n t * tilt lam φ n ρ L t + L * (novel lam φ t * n t ^ 2)) := by
  induction M with
  | zero => simp
  | succ M i =>
    rw [add_mul, one_mul, sum_range_add, sum_range_add]
    refine add_le_add i ?_
    set a := M * L with ha
    have s1 : ∀ j < L, since ρ φ n (a + j) = since ρ φ n a + ∑ i ∈ range j, n (a + i) • φ (a + i) := fun j hj => by
      induction j with
      | zero => simp
      | succ j i =>
        rw [← add_assoc, since, ite_eq_right, i (by omega), sum_range_succ, add_assoc]
        intro r
        have := (Nat.dvd_add_right (Dvd.intro_left M rfl)).1 (by simpa [add_assoc] using hρ _ r : L ∣ M * L + (j + 1))
        exact absurd (Nat.le_of_dvd (by omega) this) (by omega)
    have s2 : ∀ j ≤ L, ∑ i ∈ range j, inc lam φ n ρ (a + i) = ih (info lam φ (a + j)) (since ρ φ n a + ∑ i ∈ range j, n (a + i) • φ (a + i)) - ih (info lam φ a) (since ρ φ n a) := fun j hj => by
      induction j with
      | zero => simp
      | succ j i => rw [sum_range_succ, i (by omega), inc, s1 j (by omega), sum_range_succ, add_assoc, add_assoc]; ring
    have G1 := info_pos (φ := φ) hl (a + L)
    rw [s2 L le_rfl]
    have h1 := ih_add G1 (since ρ φ n a) (∑ i ∈ range L, n (a + i) • φ (a + i)) 1
    have h2 := ih_anti (info_pos (φ := φ) hl a) G1 (info_mono (Nat.le_add_right a L)) (since ρ φ n a)
    have h3 := ih_sum G1 (fun i => n (a + i) • φ (a + i)) L
    have h4 : ∀ i ∈ range L, ih (info lam φ (a + L)) (n (a + i) • φ (a + i)) ≤ novel lam φ (a + i) * n (a + i) ^ 2 := fun i hi => by
      have h5 := ih_add G1 0 (φ (a + i)) (n (a + i))
      rw [zero_add, ih_zero, zero_dotProduct] at h5
      have h6 := ih_anti (info_pos (φ := φ) hl (a + i + 1)) G1 (info_mono (by have := mem_range.1 hi; omega)) (φ (a + i))
      rw [h5, novel]; nlinarith [sq_nonneg (n (a + i))]
    have h7 : ∑ i ∈ range L, 2 * n (a + i) * tilt lam φ n ρ L (a + i) = 2 * (since ρ φ n a ⬝ᵥ (info lam φ (a + L))⁻¹ *ᵥ ∑ i ∈ range L, n (a + i) • φ (a + i)) := by
      rw [mulVec_sum, dotProduct_sum, mul_sum]
      refine sum_congr rfl fun i hi => ?_
      have e : (a + i) / L = M := by rw [ha, mul_comm, Nat.mul_add_div h0, Nat.div_eq_of_lt (mem_range.1 hi), add_zero]
      rw [tilt, e, add_mul, one_mul, ← ha, mulVec_smul, dotProduct_smul, smul_eq_mul]; ring
    rw [one_smul] at h1
    rw [h1, sum_add_distrib, h7, ← mul_sum]
    nlinarith [mul_le_mul_of_nonneg_left (sum_le_sum h4) (Nat.cast_nonneg (α := ℝ) L)]
end Chunk

/-! ### The world -/

section Mean
variable {Ω ι : Type*} [Fintype ι] {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ] {𝓕 : Filtration ℕ mΩ} {L H : ℕ}
  {φ : ℕ → Ω → k → ℝ} {m n : ℕ → Ω → ι → ℝ} {w : ι → k → ℝ} {ζ v lam c κ B S : ℝ}

/-- **The world**: what comes at step `t` is `w a · φ t + m t a + n t a` at output `a`. The features `φ` and the misfit `m` are any functions of what was known when the chunk of `t` began (`L` steps a chunk; `L = 1`: of the whole past). The noise `n` has mean zero and variance at most `v` given that. Within a chunk the noise may go together in any way, and so it may between the outputs. -/
structure World (μ : Measure Ω) (𝓕 : Filtration ℕ mΩ) (L : ℕ) (φ : ℕ → Ω → k → ℝ) (m n : ℕ → Ω → ι → ℝ) (ζ v : ℝ) : Prop where
  feature : ∀ t, StronglyMeasurable[𝓕 (t / L)] (φ t)
  short : ∀ t ω, φ t ω ⬝ᵥ φ t ω ≤ 1
  misfit : ∀ t a, StronglyMeasurable[𝓕 (t / L)] fun ω => m t ω a
  small : ∀ t ω, ∑ a, m t ω a ^ 2 ≤ ζ ^ 2
  noise : ∀ t a, StronglyMeasurable[𝓕 (t / L + 1)] fun ω => n t ω a
  square : ∀ t a, MemLp (fun ω => n t ω a) 2 μ
  fair : ∀ t a, μ[fun ω => n t ω a | 𝓕 (t / L)] =ᵐ[μ] 0
  width : ∀ t a, μ[fun ω => n t ω a ^ 2 | 𝓕 (t / L)] ≤ᵐ[μ] fun _ => v

/-- What is seen at output `a`. -/
def seen (w : ι → k → ℝ) (φ : ℕ → Ω → k → ℝ) (m n : ℕ → Ω → ι → ℝ) (a : ι) (ω : Ω) (t : ℕ) : ℝ := w a ⬝ᵥ φ t ω + m t ω a + n t ω a

/-- **The squared error of the forecast in use at step `t`**, all outputs together: the fit solved at `made t` against what the world does there but for its noise. -/
noncomputable def miss (lam κ : ℝ) (H : ℕ) (w : ι → k → ℝ) (φ : ℕ → Ω → k → ℝ) (m n : ℕ → Ω → ι → ℝ) (t : ℕ) (ω : Ω) : ℝ :=
  ∑ a, (fit lam (φ · ω) (seen w φ m n a ω) (made lam κ H (φ · ω) t) ⬝ᵥ φ t ω - (w a ⬝ᵥ φ t ω + m t ω a)) ^ 2

/-- Known at `𝓖`, with a mean square. -/
def Kn (μ : Measure Ω) (𝓖 : MeasurableSpace Ω) (f : Ω → ℝ) : Prop := StronglyMeasurable[𝓖] f ∧ MemLp f 2 μ

section Known
variable {𝓖 : MeasurableSpace Ω} {f g : Ω → ℝ}

lemma Kn.add (hf : Kn μ 𝓖 f) (hg : Kn μ 𝓖 g) : Kn μ 𝓖 fun ω => f ω + g ω := ⟨hf.1.add hg.1, hf.2.add hg.2⟩
lemma Kn.sub (hf : Kn μ 𝓖 f) (hg : Kn μ 𝓖 g) : Kn μ 𝓖 fun ω => f ω - g ω := ⟨hf.1.sub hg.1, hf.2.sub hg.2⟩
lemma Kn.sum {s : Finset ℕ} {f : ℕ → Ω → ℝ} (hf : ∀ i ∈ s, Kn μ 𝓖 (f i)) : Kn μ 𝓖 fun ω => ∑ i ∈ s, f i ω :=
  ⟨Finset.stronglyMeasurable_fun_sum s fun i hi => (hf i hi).1, memLp_finsetSum s fun i hi => (hf i hi).2⟩
lemma Kn.sum' {s : Finset k} {f : k → Ω → ℝ} (hf : ∀ i ∈ s, Kn μ 𝓖 (f i)) : Kn μ 𝓖 fun ω => ∑ i ∈ s, f i ω :=
  ⟨Finset.stronglyMeasurable_fun_sum s fun i hi => (hf i hi).1, memLp_finsetSum s fun i hi => (hf i hi).2⟩

lemma Kn.bdd (h𝓖 : 𝓖 ≤ mΩ) (hf : StronglyMeasurable[𝓖] f) {C : ℝ} (hC : ∀ ω, |f ω| ≤ C) : Kn μ 𝓖 f :=
  ⟨hf, MemLp.of_bound (hf.mono h𝓖).aestronglyMeasurable C (.of_forall hC)⟩

lemma Kn.mul_bdd (h𝓖 : 𝓖 ≤ mΩ) (hf : Kn μ 𝓖 f) (hg : StronglyMeasurable[𝓖] g) {C : ℝ} (hC : ∀ ω, |g ω| ≤ C) : Kn μ 𝓖 fun ω => f ω * g ω := by
  refine ⟨hf.1.mul hg, MemLp.of_le (hf.2.const_mul C) ((hf.1.mul hg).mono h𝓖).aestronglyMeasurable (.of_forall fun ω => ?_)⟩
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, abs_mul, mul_comm]
  exact mul_le_mul_of_nonneg_right ((hC ω).trans (le_abs_self C)) (abs_nonneg _)

open Classical in
lemma Kn.ite (h𝓖 : 𝓖 ≤ mΩ) {p : Ω → Prop} (hp : MeasurableSet[𝓖] {ω | p ω}) (hf : Kn μ 𝓖 f) (hg : Kn μ 𝓖 g) : Kn μ 𝓖 fun ω => if p ω then f ω else g ω := by
  have h : StronglyMeasurable[𝓖] fun ω => if p ω then f ω else g ω := StronglyMeasurable.ite hp hf.1 hg.1
  refine ⟨h, MemLp.of_le (hf.2.norm.add hg.2.norm) (h.mono h𝓖).aestronglyMeasurable (.of_forall fun ω => ?_)⟩
  simp only [Pi.add_apply]
  rw [Real.norm_of_nonneg (add_nonneg (norm_nonneg (f ω)) (norm_nonneg (g ω)))]
  split_ifs <;> linarith [norm_nonneg (f ω), norm_nonneg (g ω)]

/-- Noise times what was known before it has mean zero. -/
lemma fair_mul (h𝓖 : 𝓖 ≤ mΩ) {N U : Ω → ℝ} (hN : MemLp N 2 μ) (h0 : μ[N | 𝓖] =ᵐ[μ] 0) (hU : Kn μ 𝓖 U) : Integrable (fun ω => N ω * U ω) μ ∧ ∫ ω, N ω * U ω ∂μ = 0 := by
  have i : Integrable (N * U) μ := hN.integrable_mul hU.2
  refine ⟨i, ?_⟩
  have h1 := condExp_mul_of_stronglyMeasurable_right hU.1 i (hN.integrable one_le_two)
  change ∫ ω, (N * U) ω ∂μ = 0
  rw [← integral_condExp h𝓖, integral_congr_ae h1]
  refine integral_eq_zero_of_ae ?_
  filter_upwards [h0] with ω h; simp [h]

/-- The square of the noise times what was known before it. -/
lemma width_mul (h𝓖 : 𝓖 ≤ mΩ) {N K : Ω → ℝ} (hN : MemLp N 2 μ) (h0 : μ[fun ω => N ω ^ 2 | 𝓖] ≤ᵐ[μ] fun _ => v) (hK : StronglyMeasurable[𝓖] K) (k0 : ∀ ω, 0 ≤ K ω) {C : ℝ} (hC : ∀ ω, K ω ≤ C) :
    Integrable (fun ω => K ω * N ω ^ 2) μ ∧ ∫ ω, K ω * N ω ^ 2 ∂μ ≤ v * ∫ ω, K ω ∂μ := by
  have hb : ∀ ω, ‖K ω‖ ≤ C := fun ω => by rw [Real.norm_of_nonneg (k0 ω)]; exact hC ω
  have hK' := (hK.mono h𝓖).aestronglyMeasurable (μ := μ)
  have i : Integrable (K * fun ω => N ω ^ 2) μ := hN.integrable_sq.bdd_mul hK' (.of_forall hb)
  refine ⟨i, ?_⟩
  have h1 := condExp_mul_of_stronglyMeasurable_left hK i hN.integrable_sq
  change ∫ ω, (K * fun ω => N ω ^ 2) ω ∂μ ≤ _
  rw [← integral_condExp h𝓖, ← integral_const_mul]
  refine integral_mono_ae integrable_condExp ((Integrable.of_bound hK' C (.of_forall hb)).const_mul v) ?_
  filter_upwards [h1, h0] with ω h h'
  rw [h, Pi.mul_apply, mul_comm v]; exact mul_le_mul_of_nonneg_left h' (k0 ω)
end Known

/-- The rule's times for the path `ω`. -/
def Rl (lam κ : ℝ) (H : ℕ) (φ : ℕ → Ω → k → ℝ) (ω : Ω) : ℕ → Prop := Rule lam κ H (φ · ω)

section Meas
variable (W : World μ 𝓕 L φ m n ζ v)
include W

lemma feature_at (h0 : 0 < L) {s i : ℕ} (h : s < (i + 1) * L) : StronglyMeasurable[𝓕 i] (φ s) :=
  (W.feature s).mono (𝓕.mono (Nat.lt_succ_iff.1 ((Nat.div_lt_iff_lt_mul h0).2 h)))

lemma info_meas (h0 : 0 < L) {t i : ℕ} (h : t ≤ (i + 1) * L) : StronglyMeasurable[𝓕 i] fun ω => info lam (φ · ω) t := by
  have e : ∀ s ∈ range t, StronglyMeasurable[𝓕 i] fun ω => vecMulVec (φ s ω) (φ s ω) := fun s hs =>
    (show Continuous fun x : k → ℝ => vecMulVec x x by fun_prop).comp_stronglyMeasurable (feature_at W h0 ((mem_range.1 hs).trans_le h))
  have e' : StronglyMeasurable[𝓕 i] fun ω => ∑ s ∈ range t, vecMulVec (φ s ω) (φ s ω) := Finset.stronglyMeasurable_fun_sum _ e
  exact (stronglyMeasurable_const (b := lam • (1 : Matrix k k ℝ))).add e'

lemma logdet_meas {G : Ω → Matrix k k ℝ} {i : ℕ} (h : StronglyMeasurable[𝓕 i] G) : Measurable[𝓕 i] fun ω => Real.log (G ω).det :=
  Real.measurable_log.comp ((show Continuous fun x : Matrix k k ℝ => x.det by fun_prop).comp_stronglyMeasurable h).measurable

lemma made_meas (h0 : 0 < L) {i : ℕ} (t : ℕ) (h : t ≤ (i + 1) * L) : StronglyMeasurable[𝓕 i] fun ω => info lam (φ · ω) (made lam κ H (φ · ω) t) := by
  classical
  induction t with
  | zero => exact info_meas W h0 (Nat.zero_le _)
  | succ t j =>
    have j := j (by omega)
    have g := info_meas (lam := lam) W h0 h
    have hs : MeasurableSet[𝓕 i] {ω | H ∣ t + 1 ∧ Real.log κ + Real.log (info lam (φ · ω) (made lam κ H (φ · ω) t)).det ≤ Real.log (info lam (φ · ω) (t + 1)).det} :=
      (MeasurableSet.const _).inter (measurableSet_le (measurable_const.add (logdet_meas W j)) (logdet_meas W g))
    have e : StronglyMeasurable[𝓕 i] fun ω => if H ∣ t + 1 ∧ Real.log κ + Real.log (info lam (φ · ω) (made lam κ H (φ · ω) t)).det ≤ Real.log (info lam (φ · ω) (t + 1)).det
        then info lam (φ · ω) (t + 1) else info lam (φ · ω) (made lam κ H (φ · ω) t) := StronglyMeasurable.ite hs g j
    convert e using 2 with ω
    rw [made]; split_ifs <;> rfl

lemma rule_meas (h0 : 0 < L) {t i : ℕ} (h : t < (i + 1) * L) : MeasurableSet[𝓕 i] {ω | Rl lam κ H φ ω t} :=
  (MeasurableSet.const _).inter (measurableSet_le (measurable_const.add (logdet_meas W (made_meas W h0 t h.le))) (logdet_meas W (info_meas W h0 h)))

lemma fresh_meas (h0 : 0 < L) (t : ℕ) : MeasurableSet[𝓕 (t / L)] {ω | Fresh lam c (φ · ω) (Rl lam κ H φ ω) t} := by
  have ht : t < (t / L + 1) * L := (Nat.div_lt_iff_lt_mul h0).1 (Nat.lt_succ_self _)
  have hc : IsClosed {p : Matrix k k ℝ × Matrix k k ℝ | Under p.1 (c • p.2)} := by
    simp only [Under, Set.ofPred_forall]
    exact isClosed_iInter fun x => isClosed_le (by fun_prop) (by fun_prop)
  have hm := (info_meas (lam := lam) W h0 (Nat.succ_le_of_lt ht)).prodMk (made_meas (lam := lam) (κ := κ) (H := H) W h0 t ht.le)
  borelize (Matrix k k ℝ × Matrix k k ℝ)
  have : TopologicalSpace.PseudoMetrizableSpace (Matrix k k ℝ) := inferInstanceAs (TopologicalSpace.PseudoMetrizableSpace (k → k → ℝ))
  have := hm.measurable hc.measurableSet
  convert this using 1
  ext ω; simp only [Set.mem_ofPred_eq, Set.mem_preimage, Fresh, Rl, made_held]

lemma dir_meas (h0 : 0 < L) {r t i : ℕ} (hr : r ≤ (i + 1) * L) (ht : t < (i + 1) * L) (a : k) : StronglyMeasurable[𝓕 i] fun ω => ((info lam (φ · ω) r)⁻¹ *ᵥ φ t ω) a := by
  have g := info_meas (lam := lam) W h0 hr
  have e : StronglyMeasurable[𝓕 i] fun ω => (info lam (φ · ω) r)⁻¹ := by
    have d : StronglyMeasurable[𝓕 i] fun ω => (info lam (φ · ω) r).det⁻¹ := (continuous_id.matrix_det.comp_stronglyMeasurable g).inv₀
    have j : StronglyMeasurable[𝓕 i] fun ω => (info lam (φ · ω) r).adjugate := continuous_id.matrix_adjugate.comp_stronglyMeasurable g
    have q := d.smul j
    simp only [Matrix.inv_def, Ring.inverse_eq_inv']
    exact q
  have f := feature_at W h0 ht
  have c : Continuous fun p : Matrix k k ℝ × (k → ℝ) => p.1 *ᵥ p.2 := continuous_fst.matrix_mulVec continuous_snd
  have u := c.comp_stronglyMeasurable (e.prodMk f)
  exact (continuous_apply a).comp_stronglyMeasurable u

lemma dir_le (hl : 0 < lam) (r t : ℕ) (a : k) (ω : Ω) : |((info lam (φ · ω) r)⁻¹ *ᵥ φ t ω) a| ≤ 1 / lam := by
  have G := info_pos (φ := (φ · ω)) hl r
  set x := (info lam (φ · ω) r)⁻¹ *ᵥ φ t ω with hx
  have h1 : lam * (x ⬝ᵥ x) ≤ x ⬝ᵥ φ t ω := by
    have := info_mono (lam := lam) (φ := (φ · ω)) (Nat.zero_le r) x
    rw [hx, mul_inv_vec G, ← hx] at this
    simpa [info, smul_mulVec] using this
  have h2 : (x ⬝ᵥ φ t ω) ^ 2 ≤ (x ⬝ᵥ x) * (φ t ω ⬝ᵥ φ t ω) := by simpa only [dotProduct, ← sq] using sum_mul_sq_le_sq_mul_sq univ x (φ t ω)
  have h3 : x a ^ 2 ≤ x ⬝ᵥ x := by rw [sq]; exact single_le_sum (f := fun i => x i * x i) (fun i _ => mul_self_nonneg _) (mem_univ a)
  have h4 : 0 ≤ x ⬝ᵥ x := (sq_nonneg _).trans h3
  have h5 := W.short t ω
  have h6 : lam ^ 2 * (x ⬝ᵥ x) ≤ 1 := by
    by_contra hn
    have p : 0 < x ⬝ᵥ x := by by_contra q; have : x ⬝ᵥ x = 0 := by linarith
                              rw [this] at hn; norm_num at hn
    have h7 : (lam * (x ⬝ᵥ x)) ^ 2 ≤ x ⬝ᵥ x := (pow_le_pow_left₀ (by positivity) h1 2).trans (h2.trans (mul_le_of_le_one_right h4 h5))
    nlinarith
  refine abs_le_of_sq_le_sq ?_ (by positivity)
  rw [div_pow, one_pow, le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg lam]

lemma dot_known (hl : 0 < lam) (h0 : 0 < L) {r t i : ℕ} (hr : r ≤ (i + 1) * L) (ht : t < (i + 1) * L) {z : Ω → k → ℝ} (hz : ∀ a, Kn μ (𝓕 i) fun ω => z ω a) :
    Kn μ (𝓕 i) fun ω => z ω ⬝ᵥ (info lam (φ · ω) r)⁻¹ *ᵥ φ t ω :=
  Kn.sum' fun a _ => (hz a).mul_bdd (𝓕.le i) (dir_meas W h0 hr ht a) (dir_le W hl r t a)

lemma feature_le (t : ℕ) (a : k) (ω : Ω) : |φ t ω a| ≤ 1 := by
  have h3 : φ t ω a ^ 2 ≤ φ t ω ⬝ᵥ φ t ω := by rw [sq]; exact single_le_sum (f := fun i => φ t ω i * φ t ω i) (fun i _ => mul_self_nonneg _) (mem_univ a)
  exact abs_le_of_sq_le_sq (by linarith [W.short t ω]) zero_le_one

lemma feature_coord (h0 : 0 < L) {s i : ℕ} (h : s < (i + 1) * L) (a : k) : StronglyMeasurable[𝓕 i] fun ω => φ s ω a := (continuous_apply a).comp_stronglyMeasurable (feature_at W h0 h)

lemma aim_known (h0 : 0 < L) {s i : ℕ} (h : s < (i + 1) * L) (b : ι) : Kn μ (𝓕 i) fun ω => w b ⬝ᵥ φ s ω + m s ω b := by
  refine Kn.add (Kn.sum' fun a _ => ?_) (Kn.bdd (𝓕.le i) ((W.misfit s b).mono (𝓕.mono (Nat.lt_succ_iff.1 ((Nat.div_lt_iff_lt_mul h0).2 h)))) (C := |ζ|) fun ω => ?_)
  · exact (Kn.bdd (𝓕.le i) stronglyMeasurable_const (C := |w b a|) fun _ => le_rfl).mul_bdd (𝓕.le i) (feature_coord W h0 h a) (feature_le W s a)
  · refine sq_le_sq.1 ((single_le_sum (f := fun a => m s ω a ^ 2) (fun a _ => sq_nonneg _) (mem_univ b)).trans (W.small s ω))

lemma noise_known (h0 : 0 < L) {s i : ℕ} (h : s < i * L) (b : ι) : Kn μ (𝓕 i) fun ω => n s ω b :=
  ⟨(W.noise s b).mono (𝓕.mono ((Nat.div_lt_iff_lt_mul h0).2 h)), W.square s b⟩

lemma told_known (h0 : 0 < L) {r i : ℕ} (h : r ≤ i * L) (b : ι) (a : k) : Kn μ (𝓕 i) fun ω => told (φ · ω) (seen w φ m n b ω) r a := by
  simp only [told, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  refine Kn.sum fun s hs => ?_
  have h1 : s < i * L := (mem_range.1 hs).trans_le h
  have h2 : s < (i + 1) * L := h1.trans_le (Nat.mul_le_mul_right L (Nat.le_succ i))
  exact ((aim_known W h0 h2 b).add (noise_known W h0 h1 b)).mul_bdd (𝓕.le i) (feature_coord W h0 h2 a) (feature_le W s a)

lemma since_known (h0 : 0 < L) {i : ℕ} (b : ι) (a : k) (r : ℕ) (h : r ≤ i * L) : Kn μ (𝓕 i) fun ω => since (Rl lam κ H φ ω) (φ · ω) (fun t => n t ω b) r a := by
  classical
  induction r with
  | zero => exact Kn.bdd (𝓕.le i) stronglyMeasurable_const (C := 0) fun _ => by simp [since]
  | succ r j =>
    have h2 : r < (i + 1) * L := (Nat.lt_of_succ_le h).trans_le (Nat.mul_le_mul_right L (Nat.le_succ i))
    have h3 := Kn.ite (𝓕.le i) (rule_meas (lam := lam) (κ := κ) (H := H) W h0 h2) (Kn.bdd (𝓕.le i) stronglyMeasurable_const (C := 0) fun _ => (abs_zero (α := ℝ)).le)
      ((j (by omega)).add ((noise_known W h0 (Nat.lt_of_succ_le h) b).mul_bdd (𝓕.le i) (feature_coord W h0 h2 a) (feature_le W r a)))
    convert h3 using 2 with ω
    rw [since]; split_ifs <;> simp

/-- A fit solved at the end of a chunk is known, and so is the one in use. -/
lemma fit_known (hl : 0 < lam) (h0 : 0 < L) {r t : ℕ} (h : r ≤ t / L * L) (b : ι) : Kn μ (𝓕 (t / L)) fun ω => fit lam (φ · ω) (seen w φ m n b ω) r ⬝ᵥ φ t ω := by
  have ht : t < (t / L + 1) * L := (Nat.div_lt_iff_lt_mul h0).1 (Nat.lt_succ_self _)
  have := dot_known W hl h0 (h.trans (Nat.mul_le_mul_right L (Nat.le_succ _))) ht fun a => told_known (w := w) W h0 h b a
  convert this using 2 with ω
  rw [fit, dotProduct_comm, form_symm (info_pos hl r).inv]

lemma use_known (hl : 0 < lam) (h0 : 0 < L) (hH : L ∣ H) (b : ι) (t : ℕ) : Kn μ (𝓕 (t / L)) fun ω => fit lam (φ · ω) (seen w φ m n b ω) (made lam κ H (φ · ω) t) ⬝ᵥ φ t ω := by
  classical
  have ht : t < (t / L + 1) * L := (Nat.div_lt_iff_lt_mul h0).1 (Nat.lt_succ_self _)
  have key : ∀ r ≤ t, Kn μ (𝓕 (t / L)) fun ω => fit lam (φ · ω) (seen w φ m n b ω) (made lam κ H (φ · ω) r) ⬝ᵥ φ t ω := fun r hr => by
    induction r with
    | zero => exact fit_known W hl h0 (Nat.zero_le _) b
    | succ r j =>
      have j := j (by omega)
      by_cases d : H ∣ r + 1
      · have h1 : r + 1 ≤ t / L * L := by
          obtain ⟨q, hq⟩ := hH.trans d
          rw [hq, mul_comm]; exact Nat.mul_le_mul_right L ((Nat.le_div_iff_mul_le h0).2 (by rw [mul_comm, ← hq]; exact hr))
        have h3 := Kn.ite (𝓕.le _) (rule_meas (lam := lam) (κ := κ) (H := H) W h0 (show r < (t / L + 1) * L by omega)) (fit_known (w := w) W hl h0 h1 b) j
        convert h3 using 2 with ω
        by_cases q : Rl lam κ H φ ω r
        · rw [ite_eq_left q, made, ite_eq_left (show _ ∧ _ from q)]
        · rw [ite_eq_right q, made, ite_eq_right (show ¬ (_ ∧ _) from q)]
      · convert j using 2 with ω
        rw [made, ite_eq_right fun q => d q.1]
  exact key t le_rfl

lemma err_known (hl : 0 < lam) (h0 : 0 < L) (hH : L ∣ H) (b : ι) (t : ℕ) :
    Kn μ (𝓕 (t / L)) fun ω => err lam (φ · ω) (seen w φ m n b ω) (fun t => m t ω b) (w b) (held (Rl lam κ H φ ω) t) t := by
  have ht : t < (t / L + 1) * L := (Nat.div_lt_iff_lt_mul h0).1 (Nat.lt_succ_self _)
  have := (use_known (w := w) (κ := κ) W hl h0 hH b t).sub (aim_known (w := w) W h0 ht b)
  simpa only [err, Rl, made_held] using this

lemma tilt_known (hl : 0 < lam) (h0 : 0 < L) (b : ι) (t : ℕ) : Kn μ (𝓕 (t / L)) fun ω => tilt lam (φ · ω) (fun t => n t ω b) (Rl lam κ H φ ω) L t :=
  dot_known W hl h0 le_rfl ((Nat.div_lt_iff_lt_mul h0).1 (Nat.lt_succ_self _)) fun a => since_known W h0 b a _ le_rfl

lemma novel_meas (h0 : 0 < L) (t : ℕ) : StronglyMeasurable[𝓕 (t / L)] fun ω => novel lam (φ · ω) t := by
  have ht : t < (t / L + 1) * L := (Nat.div_lt_iff_lt_mul h0).1 (Nat.lt_succ_self _)
  exact Finset.stronglyMeasurable_fun_sum _ fun a _ => (feature_coord W h0 ht a).mul (dir_meas W h0 ht ht a)

/-- What a step may cost at most in the mean. -/
lemma step_mean {C : ℝ} (hl : 0 < lam) (h0 : 0 < L) (hC : 0 ≤ C) (b : ι) (t : ℕ) {U : Ω → ℝ} (hU : Kn μ (𝓕 (t / L)) U) :
    Integrable (fun ω => m t ω b ^ 2 + 2 * n t ω b * U ω + C * (novel lam (φ · ω) t * n t ω b ^ 2)) μ ∧
    ∫ ω, m t ω b ^ 2 + 2 * n t ω b * U ω + C * (novel lam (φ · ω) t * n t ω b ^ 2) ∂μ ≤ ∫ ω, m t ω b ^ 2 ∂μ + C * (v * ∫ ω, novel lam (φ · ω) t ∂μ) := by
  have i1 : Integrable (fun ω => m t ω b ^ 2) μ := (Kn.bdd (𝓕.le _) (W.misfit t b) (C := |ζ|) fun ω =>
    sq_le_sq.1 ((single_le_sum (f := fun a => m t ω a ^ 2) (fun a _ => sq_nonneg _) (mem_univ b)).trans (W.small t ω))).2.integrable_sq
  obtain ⟨i2, e2⟩ := fair_mul (𝓕.le _) (W.square t b) (W.fair t b) hU
  obtain ⟨i3, e3⟩ := width_mul (𝓕.le _) (W.square t b) (W.width t b) (novel_meas (lam := lam) W h0 t) (fun ω => novel_nonneg hl t) (fun ω => novel_le hl t)
  have e : ∀ ω, m t ω b ^ 2 + 2 * n t ω b * U ω + C * (novel lam (φ · ω) t * n t ω b ^ 2) = m t ω b ^ 2 + 2 * (n t ω b * U ω) + C * (novel lam (φ · ω) t * n t ω b ^ 2) := fun ω => by ring
  simp only [e]
  have i4 : Integrable (fun ω => m t ω b ^ 2 + 2 * (n t ω b * U ω)) μ := i1.add (i2.const_mul 2)
  refine ⟨i4.add (i3.const_mul C), ?_⟩
  rw [integral_add i4 (i3.const_mul C), integral_add i1 (i2.const_mul 2), integral_const_mul, integral_const_mul, e2]
  nlinarith [mul_le_mul_of_nonneg_left e3 hC]

lemma novel_int (hl : 0 < lam) (h0 : 0 < L) (t : ℕ) : Integrable (fun ω => novel lam (φ · ω) t) μ :=
  Integrable.of_bound ((novel_meas W h0 t).mono (𝓕.le _)).aestronglyMeasurable 1 (.of_forall fun ω => by rw [Real.norm_of_nonneg (novel_nonneg hl t)]; exact novel_le hl t)

/-- From the account on every path to the mean, one output. -/
lemma line_mean {C : ℝ} (hl : 0 < lam) (h0 : 0 < L) (hc : 0 ≤ c) (hC : 0 ≤ C) (hv : 0 ≤ v) (b : ι) (T : ℕ) {f : Ω → ℝ} {U : ℕ → Ω → ℝ} (hU : ∀ t, Kn μ (𝓕 (t / L)) (U t)) (f0 : ∀ ω, 0 ≤ f ω)
    (hf : ∀ ω, f ω ≤ 2 * c * (lam * (w b ⬝ᵥ w b) + ∑ t ∈ range T, (m t ω b ^ 2 + 2 * n t ω b * U t ω + C * (novel lam (φ · ω) t * n t ω b ^ 2)))) :
    ∫ ω, f ω ∂μ ≤ 2 * c * (lam * (w b ⬝ᵥ w b) + ∑ t ∈ range T, ∫ ω, m t ω b ^ 2 ∂μ + C * v * nats k lam T) := by
  have q := fun t => step_mean W hl h0 hC b t (hU t)
  have i1 := integrable_finsetSum (range T) fun t _ => (q t).1
  refine (integral_mono_of_nonneg (.of_forall f0) (((integrable_const _).add i1).const_mul (2 * c)) (.of_forall hf)).trans ?_
  rw [integral_const_mul]
  simp only [Pi.add_apply]
  rw [integral_add (integrable_const _) i1, integral_const, probReal_univ, one_smul, integral_finsetSum _ fun t _ => (q t).1, add_assoc]
  refine mul_le_mul_of_nonneg_left (add_le_add le_rfl ((sum_le_sum fun t _ => (q t).2).trans ?_)) (by linarith)
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← integral_finsetSum _ fun t _ => novel_int W hl h0 t]
  have h1 : ∫ ω, ∑ t ∈ range T, novel lam (φ · ω) t ∂μ ≤ nats k lam T := by
    refine (integral_mono (integrable_finsetSum _ fun t _ => novel_int W hl h0 t) (integrable_const _) fun ω => novel_sum hl (fun t => W.short t ω) T).trans_eq ?_
    rw [integral_const, probReal_univ, one_smul]
  rw [mul_assoc C]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h1 hv) hC)

/-- All outputs together. -/
lemma outputs_sum {C N : ℝ} (hl : 0 < lam) (hc : 0 ≤ c) (hS : ∑ a, w a ⬝ᵥ w a ≤ S) (T : ℕ) :
    ∑ a, 2 * c * (lam * (w a ⬝ᵥ w a) + ∑ t ∈ range T, ∫ ω, m t ω a ^ 2 ∂μ + C * v * N) ≤ 2 * c * (lam * S + ζ ^ 2 * T + C * v * Fintype.card ι * N) := by
  have i1 : ∀ t a, Integrable (fun ω => m t ω a ^ 2) μ := fun t b => (Kn.bdd (𝓕.le _) (W.misfit t b) (C := |ζ|) fun ω =>
    sq_le_sq.1 ((single_le_sum (f := fun a => m t ω a ^ 2) (fun a _ => sq_nonneg _) (mem_univ b)).trans (W.small t ω))).2.integrable_sq
  have h1 : ∑ a, ∑ t ∈ range T, ∫ ω, m t ω a ^ 2 ∂μ ≤ ζ ^ 2 * T := by
    rw [sum_comm]
    refine (sum_le_card_nsmul _ _ (ζ ^ 2) fun t _ => ?_).trans_eq (by rw [card_range, nsmul_eq_mul, mul_comm])
    rw [← integral_finsetSum _ fun a _ => i1 t a]
    refine (integral_mono (integrable_finsetSum _ fun a _ => i1 t a) (integrable_const _) (W.small t)).trans_eq ?_
    rw [integral_const, probReal_univ, one_smul]
  rw [← mul_sum, sum_add_distrib, sum_add_distrib, ← mul_sum, sum_const, card_univ, nsmul_eq_mul]
  refine mul_le_mul_of_nonneg_left ?_ (by linarith)
  nlinarith [mul_le_mul_of_nonneg_left hS hl.le]
end Meas

lemma miss_eq (t : ℕ) (ω : Ω) : miss lam κ H w φ m n t ω = ∑ a, err lam (φ · ω) (seen w φ m n a ω) (fun t => m t ω a) (w a) (held (Rl lam κ H φ ω) t) t ^ 2 := by
  simp only [miss, err, Rl, made_held]

lemma miss_nonneg (t : ℕ) (ω : Ω) : 0 ≤ miss lam κ H w φ m n t ω := sum_nonneg fun _ _ => sq_nonneg _

lemma miss_int (W : World μ 𝓕 L φ m n ζ v) (hl : 0 < lam) (h0 : 0 < L) (hH : L ∣ H) (t : ℕ) : Integrable (miss lam κ H w φ m n t) μ := by
  have : miss lam κ H w φ m n t = fun ω => ∑ a, err lam (φ · ω) (seen w φ m n a ω) (fun t => m t ω a) (w a) (held (Rl lam κ H φ ω) t) t ^ 2 := funext fun ω => miss_eq t ω
  rw [this]; exact integrable_finsetSum _ fun a _ => (err_known W hl h0 hH a t).2.integrable_sq

/-- **The cheap forecast is good over a whole life**, no cap and no step left out. One table for all outputs; the fit is solved anew only at the end of an episode and only when the determinant has grown by `κ`; the acts may use the forecasts. `c = κ (1 + H / lam)`, so `lam = H` gives `c = 2 κ`. The noise needs only a mean of zero and a variance, and within a chunk of `L` steps may go together in any way, if the features of a chunk are settled when it begins. -/
theorem cheap_forecast (W : World μ 𝓕 L φ m n ζ v) (hl : 0 < lam) (hκ : 1 < κ) (hH : 0 < H) (hL : L ∣ H) (hv : 0 ≤ v) (hS : ∑ a, w a ⬝ᵥ w a ≤ S) (hc : c = κ * (1 + H / lam)) (M : ℕ) :
    Integrable (fun ω => ∑ t ∈ range (M * H), miss lam κ H w φ m n t ω) μ ∧
    ∫ ω, ∑ t ∈ range (M * H), miss lam κ H w φ m n t ω ∂μ ≤ 2 * c * (lam * S + ζ ^ 2 * (M * H : ℕ) + (2 * c - 1) * L * v * Fintype.card ι * nats k lam (M * H)) := by
  have h0 : 0 < L := Nat.pos_of_dvd_of_pos hL hH
  have c1 : 1 < c := by
    have : 0 ≤ (H : ℝ) / lam := by positivity
    rw [hc]; nlinarith
  have hC : 0 ≤ (2 * c - 1) * L := mul_nonneg (by linarith) (Nat.cast_nonneg L)
  refine ⟨integrable_finsetSum _ fun t _ => miss_int W hl h0 hL t, ?_⟩
  have i1 : ∀ a, Integrable (fun ω => ∑ t ∈ range (M * H), err lam (φ · ω) (seen w φ m n a ω) (fun t => m t ω a) (w a) (held (Rl lam κ H φ ω) t) t ^ 2) μ := fun a =>
    integrable_finsetSum _ fun t _ => (err_known W hl h0 hL a t).2.integrable_sq
  have e : ∀ ω, ∑ t ∈ range (M * H), miss lam κ H w φ m n t ω = ∑ a, ∑ t ∈ range (M * H), err lam (φ · ω) (seen w φ m n a ω) (fun t => m t ω a) (w a) (held (Rl lam κ H φ ω) t) t ^ 2 := fun ω => by
    simp only [miss_eq]; rw [sum_comm]
  simp only [e]
  rw [integral_finsetSum _ fun a _ => i1 a]
  refine (sum_le_sum fun a _ => ?_).trans (outputs_sum (C := (2 * c - 1) * L) (N := nats k lam (M * H)) W hl (by linarith) hS (M * H))
  refine line_mean W hl h0 (by linarith) hC hv a (M * H) (U := fun t ω => m t ω a + err lam (φ · ω) (seen w φ m n a ω) (fun t => m t ω a) (w a) (held (Rl lam κ H φ ω) t) t
      + (2 * c - 1) * tilt lam (φ · ω) (fun t => n t ω a) (Rl lam κ H φ ω) L t) (fun t => ?_) (fun ω => sum_nonneg fun t _ => sq_nonneg _) fun ω => ?_
  · refine ((Kn.bdd (𝓕.le _) (W.misfit t a) (C := |ζ|) fun ω => ?_).add (err_known W hl h0 hL a t)).add ?_
    · exact sq_le_sq.1 ((single_le_sum (f := fun a => m t ω a ^ 2) (fun a _ => sq_nonneg _) (mem_univ a)).trans (W.small t ω))
    · have h := tilt_known (lam := lam) (κ := κ) (H := H) W hl h0 a t
      exact ⟨h.1.const_mul _, h.2.const_mul _⟩
  · have fr : ∀ t, Fresh lam c (φ · ω) (Rl lam κ H φ ω) t := fun t => hc ▸ always_fresh hl hκ hH (fun t => W.short t ω) t
    have h1 := account (y := seen w φ m n a ω) (m := fun t => m t ω a) (n := fun t => n t ω a) (w := w a) (ρ := Rl lam κ H φ ω) (φ := (φ · ω)) hl c1 (fun t => rfl) (M * H)
    simp only [fr, lever, ite_true] at h1
    refine h1.trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl ?_) (by linarith))
    obtain ⟨q, hq⟩ := hL
    have h2 := inc_chunks (n := fun t => n t ω a) (φ := (φ · ω)) (ρ := Rl lam κ H φ ω) hl h0 (fun t r => (Dvd.intro q hq.symm).trans r.1) (M * q)
    rw [show M * q * L = M * H by rw [hq]; ring] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 (show 0 ≤ 2 * c - 1 by linarith)
    rw [mul_sum, mul_sum] at h3
    rw [sum_add_distrib]
    refine (add_le_add le_rfl h3).trans_eq ?_
    rw [← sum_add_distrib]; exact sum_congr rfl fun t _ => by ring

/-- **The same with the error of a step capped at `B²`**, for any prior weight `lam > 0`, however long the episodes: `κ` stands where `κ (1 + H / lam)` stood, and each solving costs one episode at the cap at most. Chunks of one step. -/
theorem cheap_forecast_capped (W : World μ 𝓕 1 φ m n ζ v) (hl : 0 < lam) (hκ : 1 < κ) (hH : 0 < H) (hv : 0 ≤ v) (hS : ∑ a, w a ⬝ᵥ w a ≤ S) (M : ℕ) :
    Integrable (fun ω => ∑ t ∈ range (M * H), min (miss lam κ H w φ m n t ω) (B ^ 2)) μ ∧
    ∫ ω, ∑ t ∈ range (M * H), min (miss lam κ H w φ m n t ω) (B ^ 2) ∂μ ≤ 2 * κ * (lam * S + ζ ^ 2 * (M * H : ℕ) + (2 * κ - 1) * v * Fintype.card ι * nats k lam (M * H))
      + H * B ^ 2 * (nats k lam (M * H) / Real.log κ) := by
  classical
  have hC : 0 ≤ 2 * κ - 1 := by linarith
  have ek := fun a t => err_known (w := w) (κ := κ) (H := H) W hl one_pos (one_dvd H) a t
  have i0 : ∀ t, Integrable (fun ω => min (miss lam κ H w φ m n t ω) (B ^ 2)) μ := fun t => (miss_int W hl one_pos (one_dvd H) t).inf (integrable_const _)
  refine ⟨integrable_finsetSum _ fun t _ => i0 t, ?_⟩
  set F : ι → ℕ → Ω → ℝ := fun a t ω => if Fresh lam κ (φ · ω) (Rl lam κ H φ ω) t then err lam (φ · ω) (seen w φ m n a ω) (fun t => m t ω a) (w a) (held (Rl lam κ H φ ω) t) t ^ 2 else 0 with hF
  have i1 : ∀ a t, Integrable (F a t) μ := fun a t => by
    have h := Integrable.indicator (ek a t).2.integrable_sq (𝓕.le _ _ (fresh_meas (lam := lam) (c := κ) (κ := κ) (H := H) W one_pos t))
    have e : F a t = _ := funext fun ω => (Set.indicator_apply {ω | Fresh lam κ (φ · ω) (Rl lam κ H φ ω) t}
      (fun ω => err lam (φ · ω) (seen w φ m n a ω) (fun t => m t ω a) (w a) (held (Rl lam κ H φ ω) t) t ^ 2) ω).symm
    rw [e]; exact h
  have i2 : ∀ a, Integrable (fun ω => ∑ t ∈ range (M * H), F a t ω) μ := fun a => integrable_finsetSum _ fun t _ => i1 a t
  have pw : ∀ ω, ∑ t ∈ range (M * H), min (miss lam κ H w φ m n t ω) (B ^ 2) ≤ ∑ a, ∑ t ∈ range (M * H), F a t ω + H * B ^ 2 * (nats k lam (M * H) / Real.log κ) := fun ω => by
    have h1 : ∀ t ∈ range (M * H), min (miss lam κ H w φ m n t ω) (B ^ 2) ≤ ∑ a, F a t ω + if ¬ Fresh lam κ (φ · ω) (Rl lam κ H φ ω) t then B ^ 2 else 0 := fun t _ => by
      by_cases f : Fresh lam κ (φ · ω) (Rl lam κ H φ ω) t
      · simp only [hF, f, not_true, ite_true, ite_false, add_zero]; rw [← miss_eq]; exact min_le_left _ _
      · simp only [hF, f, not_false_eq_true, ite_true, ite_false, sum_const_zero, zero_add]; exact min_le_right _ _
    refine (sum_le_sum h1).trans ?_
    rw [sum_add_distrib, sum_comm, ← sum_filter, sum_const, nsmul_eq_mul]
    have h2 := mul_le_mul_of_nonneg_right (few_stale (φ := (φ · ω)) hl hκ hH (fun t => W.short t ω) M) (sq_nonneg B)
    refine add_le_add le_rfl (le_trans (le_of_eq ?_) (h2.trans_eq (by ring)))
    rfl
  refine (integral_mono (integrable_finsetSum _ fun t _ => i0 t) ((integrable_finsetSum _ fun a _ => i2 a).add (integrable_const _)) pw).trans ?_
  simp only [Pi.add_apply]
  rw [integral_add (integrable_finsetSum _ fun a _ => i2 a) (integrable_const _), integral_const, probReal_univ, one_smul, integral_finsetSum _ fun a _ => i2 a]
  refine add_le_add ((sum_le_sum fun a _ => ?_).trans (outputs_sum (C := 2 * κ - 1) (N := nats k lam (M * H)) W hl (by linarith) hS (M * H))) le_rfl
  refine line_mean W hl one_pos (by linarith) hC hv a (M * H) (U := fun t ω => m t ω a + lever lam κ (φ · ω) (seen w φ m n a ω) (fun t => m t ω a) (w a) (Rl lam κ H φ ω) t
      + if Fresh lam κ (φ · ω) (Rl lam κ H φ ω) t then (2 * κ - 1) * tilt lam (φ · ω) (fun t => n t ω a) (Rl lam κ H φ ω) 1 t else 0) (fun t => ?_)
      (fun ω => sum_nonneg fun t _ => by simp only [hF]; split_ifs <;> positivity) fun ω => ?_
  · have fm := fresh_meas (lam := lam) (c := κ) (κ := κ) (H := H) W one_pos t
    have z : Kn μ (𝓕 (t / 1)) fun _ => (0 : ℝ) := Kn.bdd (𝓕.le _) stronglyMeasurable_const (C := 0) fun _ => (abs_zero (α := ℝ)).le
    refine ((Kn.bdd (𝓕.le _) (W.misfit t a) (C := |ζ|) fun ω => ?_).add ?_).add ?_
    · exact sq_le_sq.1 ((single_le_sum (f := fun a => m t ω a ^ 2) (fun a _ => sq_nonneg _) (mem_univ a)).trans (W.small t ω))
    · have h1 : Kn μ (𝓕 (t / 1)) fun ω => err lam (φ · ω) (seen w φ m n a ω) (fun t => m t ω a) (w a) t t :=
        (fit_known (w := w) W hl one_pos (by simp) a).sub (aim_known (w := w) W one_pos (by simp) a)
      have h2 := h1.mul_bdd (𝓕.le _) (stronglyMeasurable_const.sub (novel_meas (lam := lam) W one_pos t)) (g := fun ω => 1 - novel lam (φ · ω) t) (C := 1) fun ω =>
        abs_le.2 ⟨by linarith [novel_le (φ := (φ · ω)) hl t], by linarith [novel_nonneg (φ := (φ · ω)) hl t]⟩
      convert Kn.ite (𝓕.le _) fm (ek a t) h2 using 2 with ω
      rw [lever, mul_comm (1 - _)]
    · have h := tilt_known (lam := lam) (κ := κ) (H := H) W hl one_pos a t
      exact Kn.ite (𝓕.le _) fm ⟨h.1.const_mul _, h.2.const_mul _⟩ z
  · have h1 := account (y := seen w φ m n a ω) (m := fun t => m t ω a) (n := fun t => n t ω a) (w := w a) (ρ := Rl lam κ H φ ω) (φ := (φ · ω)) hl hκ (fun t => rfl) (M * H)
    refine h1.trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum fun t _ => ?_)) (by linarith))
    have h2 := mul_le_mul_of_nonneg_left (inc_le (n := fun t => n t ω a) (φ := (φ · ω)) (ρ := Rl lam κ H φ ω) hl t) hC
    have h3 : 0 ≤ novel lam (φ · ω) t * n t ω a ^ 2 := mul_nonneg (novel_nonneg hl t) (sq_nonneg _)
    split_ifs
    · linarith
    · nlinarith
end Mean

/-! ### Noise as it is usually put -/

section Tame
open Real
variable {Ω : Type*} {𝓖 : MeasurableSpace Ω} {mΩ : MeasurableSpace Ω} {X : Ω → ℝ} {v : NNReal}

lemma sq_le_exp (x : ℝ) : x ^ 2 + 2 ≤ exp x + exp (-x) := by
  have pos : ∀ x : ℝ, 0 ≤ x → x ^ 2 + 2 ≤ exp x + exp (-x) := fun x hx => by
    have h1 := quadratic_le_exp_of_nonneg (show 0 ≤ x / 2 by linarith)
    have h2 : exp (x / 2) * exp (-(x / 2)) = 1 := by rw [← exp_add]; simp
    have h3 : exp x = exp (x / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    have h4 : exp (-x) = exp (-(x / 2)) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    have u0 := exp_pos (x / 2)
    have w0 := exp_pos (-(x / 2))
    set u := exp (x / 2)
    set r := exp (-(x / 2))
    have h5 : 0 ≤ u ^ 2 - 1 - x * u := by
      have h6 : 0 ≤ (u - (1 + x / 2 + (x / 2) ^ 2 / 2)) * (u + (1 + x / 2 + (x / 2) ^ 2 / 2) - x) := mul_nonneg (by linarith) (by nlinarith [sq_nonneg (x / 2)])
      nlinarith [sq_nonneg ((x / 2) ^ 2)]
    have h7 : x ≤ u - r := by
      refine le_of_mul_le_mul_right ?_ u0
      nlinarith
    rw [h3, h4]; nlinarith [pow_le_pow_left₀ hx h7 2]
  rcases le_total 0 x with h | h
  · exact pos x h
  · have := pos (-x) (by linarith); rw [neg_neg, neg_sq] at this; linarith

/-- Noise with sub-Gaussian width `v` has mean zero and variance at most `v`. -/
lemma tame {P : Measure Ω} [IsProbabilityMeasure P] (h : HasSubgaussianMGF X v P) : ∫ ω, X ω ∂P = 0 ∧ ∫ ω, X ω ^ 2 ∂P ≤ v := by
  have i1 := h.integrable
  have i2 : Integrable (fun ω => X ω ^ 2) P := (h.memLp 2).integrable_sq
  have small : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0), 0 < t ∧ exp (v * t ^ 2 / 2) ≤ 1 + v * t ^ 2 / 2 + (v * t ^ 2 / 2) ^ 2 := by
    have h1 : Filter.Tendsto (fun t : ℝ => (v : ℝ) * t ^ 2 / 2) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
      have : Continuous fun t : ℝ => (v : ℝ) * t ^ 2 / 2 := by fun_prop
      have := this.tendsto 0; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_div] at this
      exact this.mono_left nhdsWithin_le_nhds
    filter_upwards [self_mem_nhdsWithin, h1.eventually (ge_mem_nhds one_pos)] with t t0 t1
    refine ⟨t0, ?_⟩
    have h2 : 0 ≤ (v : ℝ) * t ^ 2 / 2 := by positivity
    have := abs_exp_sub_one_sub_id_le (x := (v : ℝ) * t ^ 2 / 2) (by rwa [abs_of_nonneg h2])
    linarith [le_abs_self (exp (v * t ^ 2 / 2) - 1 - v * t ^ 2 / 2)]
  have up : ∀ {Y : Ω → ℝ}, HasSubgaussianMGF Y v P → ∫ ω, Y ω ∂P ≤ 0 := fun {Y} hY => by
    have lim : Filter.Tendsto (fun t : ℝ => (v : ℝ) * t / 2 + v ^ 2 * t ^ 3 / 4) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
      have : Continuous fun t : ℝ => (v : ℝ) * t / 2 + v ^ 2 * t ^ 3 / 4 := by fun_prop
      have := this.tendsto 0; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_div, add_zero] at this
      exact this.mono_left nhdsWithin_le_nhds
    refine ge_of_tendsto lim ?_
    filter_upwards [small] with t ⟨t0, ht⟩
    have h1 : ∫ ω, t * Y ω + 1 ∂P ≤ ∫ ω, exp (t * Y ω) ∂P := integral_mono ((hY.integrable.const_mul t).add (integrable_const 1)) (hY.integrable_exp_mul t) fun ω => add_one_le_exp _
    rw [integral_add (hY.integrable.const_mul t) (integrable_const 1), integral_const_mul, integral_const, probReal_univ, one_smul] at h1
    have h2 := hY.mgf_le t
    rw [mgf] at h2
    refine le_of_mul_le_mul_left ?_ t0
    nlinarith
  refine ⟨le_antisymm (up h) ?_, ?_⟩
  · have := up h.neg; simp only [Pi.neg_apply, integral_neg] at this; linarith
  · have lim : Filter.Tendsto (fun t : ℝ => (v : ℝ) + v ^ 2 * t ^ 2 / 2) (nhdsWithin 0 (Set.Ioi 0)) (nhds (v : ℝ)) := by
      have : Continuous fun t : ℝ => (v : ℝ) + v ^ 2 * t ^ 2 / 2 := by fun_prop
      have := this.tendsto 0; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_div, add_zero] at this
      exact this.mono_left nhdsWithin_le_nhds
    refine ge_of_tendsto lim ?_
    filter_upwards [small] with t ⟨t0, ht⟩
    have j1 := h.integrable_exp_mul t
    have j2 := h.integrable_exp_mul (-t)
    have h1 : ∫ ω, t ^ 2 * X ω ^ 2 + 2 ∂P ≤ ∫ ω, exp (t * X ω) + exp (-t * X ω) ∂P := integral_mono ((i2.const_mul _).add (integrable_const 2)) (j1.add j2) fun ω => by
      have := sq_le_exp (t * X ω); dsimp only; rw [neg_mul]; linarith [mul_pow t (X ω) 2]
    rw [integral_add (i2.const_mul _) (integrable_const 2), integral_add j1 j2, integral_const_mul, integral_const, probReal_univ, one_smul] at h1
    have h2 := h.mgf_le t
    have h3 := h.mgf_le (-t)
    rw [mgf] at h2 h3
    rw [neg_sq] at h3
    refine le_of_mul_le_mul_left ?_ (pow_pos t0 2)
    nlinarith

/-- **Sub-Gaussian noise fits the world**: noise with conditional sub-Gaussian width `v` has the two things that `World` asks of it. -/
theorem tame_given [StandardBorelSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] (h𝓖 : 𝓖 ≤ mΩ) (h : HasCondSubgaussianMGF 𝓖 h𝓖 X v μ) :
    MemLp X 2 μ ∧ μ[X | 𝓖] =ᵐ[μ] 0 ∧ μ[fun ω => X ω ^ 2 | 𝓖] ≤ᵐ[μ] fun _ => (v : ℝ) := by
  have i : MemLp X 2 μ := by
    have h1 := memLp_of_mem_interior_integrableExpSet (X := X) (μ := μ) (by
      have : integrableExpSet X μ = Set.univ := Set.eq_univ_of_forall fun t => h.integrable_exp_mul t
      rw [this]; simp) 2
    exact_mod_cast h1
  have key : ∀ᵐ ω ∂μ, HasSubgaussianMGF X v (condExpKernel μ 𝓖 ω) := by
    refine ae_of_ae_trim h𝓖 ?_
    filter_upwards [Kernel.HasSubgaussianMGF.ae_forall_integrable_exp_mul h, h.mgf_le] with ω h1 h2 using ⟨h1, h2⟩
  refine ⟨i, ?_, ?_⟩
  · filter_upwards [key, condExp_ae_eq_integral_condExpKernel h𝓖 (i.integrable one_le_two)] with ω h1 h2
    rw [h2]; exact (tame h1).1
  · filter_upwards [key, condExp_ae_eq_integral_condExpKernel h𝓖 i.integrable_sq] with ω h1 h2
    rw [h2]; exact (tame h1).2
end Tame

/-! ### Why the features of a chunk must be settled when it begins -/

/-- Chunks of two steps. The first shows the chunk's luck `ξ i` and the second's feature is that luck. -/
def lucky (ξ : ℕ → ℝ) (t : ℕ) : Fin 1 → ℝ := fun _ => if t % 2 = 1 then ξ (t / 2) else 0

/-- **No allowance helps if acts inside a chunk answer to the luck of the chunk.** Nothing is to be learned (`W = 0`, no misfit), and what is seen is noise alone, `±1`, the same twice within a chunk. A feature that is the first of the two makes the second look like a law. The fit goes to that law on every path, and the squared error grows by a quarter a chunk at least, for ever, from chunk `lam` on. One weight on all rows is the same as another `lam`, so it does not help. -/
theorem chunk_fooled {lam : ℝ} (hl : 0 < lam) {ξ : ℕ → ℝ} (hξ : ∀ i, ξ i ^ 2 = 1) (M : ℕ) :
    ((M : ℝ) - lam - 1) / 4 ≤ ∑ i ∈ range M, (fit lam (lucky ξ) (fun t => ξ (t / 2)) (2 * i) ⬝ᵥ lucky ξ (2 * i + 1)) ^ 2 := by
  have o : ∀ i, (2 * i + 1) / 2 = i := fun i => by omega
  have e : ∀ i, info lam (lucky ξ) (2 * i) = (lam + i) • (1 : Matrix (Fin 1) (Fin 1) ℝ) ∧ told (lucky ξ) (fun t => ξ (t / 2)) (2 * i) = fun _ => (i : ℝ) := fun i => by
    induction i with
    | zero => exact ⟨by simp [info], by ext; simp [told]⟩
    | succ i j =>
      rw [show 2 * (i + 1) = 2 * i + 1 + 1 by ring, info_succ, info_succ, told_succ, told_succ, j.1, j.2]
      constructor
      · ext a b
        have : a = b := Subsingleton.elim a b
        subst this
        simp [vecMulVec_apply, lucky, o, ← sq, hξ]; ring
      · ext a; simp [lucky, o, ← sq, hξ]
  have f : ∀ i, (fit lam (lucky ξ) (fun t => ξ (t / 2)) (2 * i) ⬝ᵥ lucky ξ (2 * i + 1)) ^ 2 = (i / (lam + i)) ^ 2 := fun i => by
    have p : lam + i ≠ 0 := by positivity
    have q : ((lam + i) • (1 : Matrix (Fin 1) (Fin 1) ℝ))⁻¹ = (lam + i)⁻¹ • 1 := by
      refine inv_eq_left_inv ?_
      rw [smul_mul_smul_comm, Matrix.one_mul, inv_mul_cancel₀ p, one_smul]
    rw [fit, (e i).1, (e i).2, q]
    simp [dotProduct, smul_mulVec, lucky, o, mul_pow, hξ, div_pow]; field_simp
  simp only [f]
  induction M with
  | zero => simp; linarith
  | succ M i =>
    rw [sum_range_succ]; push_cast
    by_cases h : lam ≤ M
    · have : 1 / 2 ≤ (M : ℝ) / (lam + M) := by rw [div_le_div_iff₀ two_pos (by positivity)]; linarith
      nlinarith
    · have h1 : 0 ≤ ∑ x ∈ range M, ((x : ℝ) / (lam + x)) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
      nlinarith [sq_nonneg ((M : ℝ) / (lam + M))]

#print axioms account
#print axioms few_solved
#print axioms few_stale
#print axioms cheap_forecast
#print axioms cheap_forecast_capped
#print axioms tame_given
#print axioms chunk_fooled
end Bamdp.CheapForecast
