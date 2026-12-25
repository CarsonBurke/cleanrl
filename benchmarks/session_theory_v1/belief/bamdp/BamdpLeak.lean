import Mathlib.Tactic
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Which memory write does not break the list rule

`BamdpOwnStream.saved` follows the largest claim and needs that the claim followed is not below what the best version pays (`low`). It is enough that the best version itself never claims less than it pays, and the largest claim is followed (`never_low`). With one memory `m` for all versions the claim of version `i` is `m ⬝ᵥ φ i` plus a width, and what one version pays moves the claims of all that overlap with it. This file asks which write leaves `low` true.

**The claims, not the write direction, must be honest.** `Within Q b δ` says that no claim of any feature is off by more than `√(b Q)`.
* `within_write`: every write direction `g` keeps it, at any overlap, if the new width is that of the write, `Q (x - (g ⬝ᵥ x) φ) + v (g ⬝ᵥ x)²`. So a write along the key keeps the claims honest too, with that width. But at the full rate that width does not shrink below the noise (`key_width_floor`), so honest is not yet cheap.
* `least_width`, `post_honest`: the write along `P φ` is the one whose honest width is least, for all features at once. `loss_exact` is for this write, and so is the bound on `R` in `loss_rough`.
* `within_iff`: what must be true of the world: the distance of the true `θ` from the memory at the start, in units of the prior covariance, is at most `√b`.
  `start_not_enough`: it is not enough that each version claims more than it pays at the start. A prior that calls versions alike which are not loses N / 2 with the Bayes write. `alike_needs`: the allowance must grow as `1 / (1 - ρ)` for versions whose errors differ.

**Loss.**
* `loss_exact`: exact pays and the Bayes write lose at most `2 √(b X)` for each direction of the prior covariance, for any number of episodes, versions, and any overlap.
* `loss_rough`: with pays off by `e`, at most `2 e N + 2 √((b + N e² / v) N (v + X) R)`, `R` the information written. For `v` of the order of the widths an error costs about `e √R` in each episode, and `R` is about `d log N` for the Bayes write. The number of versions does not enter.
* `key_lost`, `tried_iff`, `key_loss`: writing along the key with rate `η`, claims that all start at the best pay, `n` bad versions, a safe one that pays `q`. If the bad versions come first, then the safe one, the best version is tried exactly if `(1 - η ρ) ^ n > q`. Below that the loss is linear in `N`. `shared_exist` gives the features.

**Errors and cheap covariances.**
* `stretch`, `tilt`: an error `e` on what was seen becomes at most `e` times the sum of the weights on what is extrapolated, and that has no limit if the versions seen are close.
* `within_mono`, `forget_wider`: a covariance that is too large, or that leaves out something learned while the memory keeps it, stays honest.
* `dropped`, `stuck`: a direction with no width is never learned, and with exact pays a claim that is too low has no second chance.
* `diagonal`: the diagonal of `P` is too small by a factor up to `d`; `diagonal_precision`: the diagonal of the precision is too small without a limit.

**What it does not say.** `loss_rough` uses a rule that knows `e` and `N`. Noise is only covered if it is bounded by `e`, which gives a loss linear in `N`; for the usual rate with probability see `BamdpLifeList.life_likely`. `R` is a hypothesis here; that it is about `d log N` for the Bayes write is the log det bound, proved in the same place. The bounds are upper bounds:
that a loss of order `e √d` in each episode cannot be avoided with many versions is known (Lattimore, Szepesvári, Weisz 2020) and not proved here. That bound is for lives short against the number of versions. `key_lost` has no width besides the high start, and its order rests on ties: if the safe version comes first, the best is tried. The case of a width from the version's own count is only computed. A rule that follows the features of a deep network has features that move, and nothing here covers that.

The Bayes write with this rule is the linear bandit rule of Abbasi-Yadkori, Pál, Szepesvári 2011 (OFUL, LinUCB), the width for any write is the Joseph form of the Kalman filter, and a rule with an allowance for `e` is in Lattimore et al.
-/

open Matrix Finset
set_option linter.unusedSectionVars false
namespace Bamdp.Leak
variable {k ι : Type*} [Fintype k] [DecidableEq k]

/-! ### An honest width -/

/-- The memory `m` is off by `δ = m - θ`. No claim `m ⬝ᵥ x` is off by more than `√(b Q x)`, for every feature `x`: the width is honest. -/
def Within (Q : (k → ℝ) → ℝ) (b : ℝ) (δ : k → ℝ) : Prop := ∀ x, (δ ⬝ᵥ x) ^ 2 ≤ b * Q x

/-- The width squared that a covariance `P` gives. -/
def form (P : Matrix k k ℝ) (x : k → ℝ) : ℝ := x ⬝ᵥ P *ᵥ x

/-- The memory after the pay `y` for the feature `φ`: erase the reading along `φ`, write along `g`. -/
def write (m g φ : k → ℝ) (y : ℝ) : k → ℝ := m + (y - m ⬝ᵥ φ) • g

/-- **Any write keeps an honest width, if the width is that of the write.** `g` is any direction. The pay is off by `ξ`, noise or error, `ξ² ≤ s v`. The new width must be at least what is left of the old one after the erasure, plus the noise that was written. Then the allowance grows by `s`, and
for an exact pay not at all. Which other claims overlap with `φ`, and how much, does not enter. -/
theorem within_write {Q Q' : (k → ℝ) → ℝ} {b s v ξ : ℝ} {m θ g φ : k → ℝ} (hQ : ∀ x, 0 ≤ Q x) (hb : 0 ≤ b) (hs : 0 ≤ s) (hv : 0 ≤ v) (hξ : ξ ^ 2 ≤ s * v) (h : Within Q b (m - θ))
    (honest : ∀ x, Q (x - (g ⬝ᵥ x) • φ) + v * (g ⬝ᵥ x) ^ 2 ≤ Q' x) : Within Q' (b + s) (write m g φ (θ ⬝ᵥ φ + ξ) - θ) := by
  intro x
  set c := g ⬝ᵥ x with hc
  set A := (m - θ) ⬝ᵥ (x - c • φ) with hA
  have e : (write m g φ (θ ⬝ᵥ φ + ξ) - θ) ⬝ᵥ x = A + ξ * c := by
    simp only [write, hA, hc, sub_dotProduct, add_dotProduct, smul_dotProduct, dotProduct_sub, dotProduct_smul, smul_eq_mul]; ring
  have h1 : A ^ 2 ≤ b * Q (x - c • φ) := h _
  have h2 := honest x
  rw [← hc] at h2
  set q := Q (x - c • φ)
  have hq : 0 ≤ q := hQ _
  have h3 : (ξ * c) ^ 2 ≤ s * (v * c ^ 2) := by rw [mul_pow, ← mul_assoc]; exact mul_le_mul_of_nonneg_right hξ (sq_nonneg _)
  have hw : 0 ≤ v * c ^ 2 := by positivity
  have h4 : 2 * (A * (ξ * c)) ≤ b * (v * c ^ 2) + s * q := by
    refine le_of_sq_le_sq ?_ (by positivity)
    have : (A * (ξ * c)) ^ 2 ≤ (b * q) * (s * (v * c ^ 2)) := by rw [mul_pow]; exact mul_le_mul h1 h3 (sq_nonneg _) (by positivity)
    nlinarith [sq_nonneg (b * (v * c ^ 2) - s * q)]
  rw [e]
  calc (A + ξ * c) ^ 2 = A ^ 2 + (ξ * c) ^ 2 + 2 * (A * (ξ * c)) := by ring
    _ ≤ (b + s) * (q + v * c ^ 2) := by nlinarith
    _ ≤ _ := mul_le_mul_of_nonneg_left h2 (by positivity)

/-- A width that is too large stays honest. -/
lemma within_mono {Q Q' : (k → ℝ) → ℝ} {b b' : ℝ} {δ : k → ℝ} (hQ : ∀ x, 0 ≤ Q x) (hb : b ≤ b') (hb' : 0 ≤ b') (h : ∀ x, Q x ≤ Q' x) (hw : Within Q b δ) : Within Q' b' δ := fun x =>
  (hw x).trans ((mul_le_mul_of_nonneg_right hb (hQ x)).trans (mul_le_mul_of_nonneg_left (h x) hb'))

section Forms
variable {P : Matrix k k ℝ}

lemma form_nonneg (hP : P.PosSemidef) (x : k → ℝ) : 0 ≤ form P x := by simpa [form] using hP.dotProduct_mulVec_nonneg x

lemma symm_form (hP : P.PosSemidef) (x y : k → ℝ) : x ⬝ᵥ P *ᵥ y = y ⬝ᵥ P *ᵥ x := by
  have h : Pᵀ = P := by have h := hP.1; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at h
  rw [dotProduct_mulVec, ← mulVec_transpose, h, dotProduct_comm]

lemma form_sub (hP : P.PosSemidef) (x φ : k → ℝ) (c : ℝ) : form P (x - c • φ) = form P x - 2 * c * (x ⬝ᵥ P *ᵥ φ) + c ^ 2 * form P φ := by
  simp only [form, mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul]
  rw [symm_form hP φ x]; ring

lemma cauchy (hP : P.PosSemidef) (x y : k → ℝ) : (x ⬝ᵥ P *ᵥ y) ^ 2 ≤ form P x * form P y := by
  have h : ∀ c : ℝ, 0 ≤ form P y * (c * c) + (-2 * (x ⬝ᵥ P *ᵥ y)) * c + form P x := fun c => by
    have := form_nonneg hP (x - c • y); rw [form_sub hP] at this; linarith
  have := discrim_le_zero h
  rw [discrim] at this; nlinarith

/-- **What must be true of the world.** Every claim of every feature lies within `√b` widths exactly if the distance of the world from the memory, in units of the covariance, is at most `√b`. -/
theorem within_iff (hP : P.PosDef) {b : ℝ} (hb : 0 ≤ b) (δ : k → ℝ) : Within (form P) b δ ↔ δ ⬝ᵥ P⁻¹ *ᵥ δ ≤ b := by
  have hd : IsUnit P.det := hP.isUnit.map Matrix.detMonoidHom
  have e : P *ᵥ (P⁻¹ *ᵥ δ) = δ := by rw [mulVec_mulVec, mul_nonsing_inv _ hd, one_mulVec]
  have e1 : form P (P⁻¹ *ᵥ δ) = δ ⬝ᵥ P⁻¹ *ᵥ δ := by rw [form, e, dotProduct_comm]
  have h0 : 0 ≤ δ ⬝ᵥ P⁻¹ *ᵥ δ := e1 ▸ form_nonneg hP.posSemidef _
  constructor
  · intro h
    have := h (P⁻¹ *ᵥ δ)
    rw [e1] at this
    rcases h0.eq_or_lt with h2 | h2 <;> nlinarith
  · intro h x
    have h1 : δ ⬝ᵥ x = x ⬝ᵥ P *ᵥ (P⁻¹ *ᵥ δ) := by rw [e, dotProduct_comm]
    rw [h1]
    refine (cauchy hP.posSemidef _ _).trans ?_
    rw [e1, mul_comm]; exact mul_le_mul_of_nonneg_right h (form_nonneg hP.posSemidef x)

/-- The write direction of the linear-Gaussian memory: the uncertainty of the key. -/
noncomputable def gain (v : ℝ) (P : Matrix k k ℝ) (φ : k → ℝ) : k → ℝ := (v + form P φ)⁻¹ • P *ᵥ φ

/-- The covariance after that write. -/
noncomputable def post (v : ℝ) (P : Matrix k k ℝ) (φ : k → ℝ) : Matrix k k ℝ := P - (v + form P φ)⁻¹ • vecMulVec (P *ᵥ φ) (P *ᵥ φ)

lemma form_post (v : ℝ) (P : Matrix k k ℝ) (φ x : k → ℝ) : form (post v P φ) x = form P x - (v + form P φ)⁻¹ * (x ⬝ᵥ P *ᵥ φ) ^ 2 := by
  simp only [form, post, sub_mulVec, smul_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul]
  rw [vecMulVec_mulVec]
  simp only [dotProduct_smul, op_smul_eq_smul, smul_eq_mul]
  rw [dotProduct_comm (P *ᵥ φ) x]; ring

/-- **Among all write directions the uncertainty of the key leaves the least honest width**, for every feature at once, and its covariance is honest for it. -/
theorem least_width (hP : P.PosSemidef) {v : ℝ} (φ : k → ℝ) (hs : 0 < v + form P φ) (g x : k → ℝ) : form (post v P φ) x ≤ form P (x - (g ⬝ᵥ x) • φ) + v * (g ⬝ᵥ x) ^ 2 := by
  rw [form_post, form_sub hP]
  have : 0 ≤ (v + form P φ) * (g ⬝ᵥ x - (v + form P φ)⁻¹ * (x ⬝ᵥ P *ᵥ φ)) ^ 2 := by positivity
  have e : (v + form P φ) * (g ⬝ᵥ x - (v + form P φ)⁻¹ * (x ⬝ᵥ P *ᵥ φ)) ^ 2 = (v + form P φ) * (g ⬝ᵥ x) ^ 2 - 2 * (g ⬝ᵥ x) * (x ⬝ᵥ P *ᵥ φ) + (v + form P φ)⁻¹ * (x ⬝ᵥ P *ᵥ φ) ^ 2 := by field_simp; ring
  rw [e] at this; nlinarith

lemma post_honest (hP : P.PosSemidef) (v : ℝ) (φ x : k → ℝ) : form P (x - (gain v P φ ⬝ᵥ x) • φ) + v * (gain v P φ ⬝ᵥ x) ^ 2 = form (post v P φ) x := by
  rw [form_post, form_sub hP, gain, smul_dotProduct, smul_eq_mul, dotProduct_comm (P *ᵥ φ) x]
  by_cases h : v + form P φ = 0
  · simp [h]
  · field_simp; ring

lemma post_psd (hP : P.PosSemidef) {v : ℝ} (hv : 0 ≤ v) (φ : k → ℝ) : (post v P φ).PosSemidef := by
  refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
  · have h : Pᵀ = P := by have h := hP.1; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at h
    simp only [IsHermitian, conjTranspose_eq_transpose_of_trivial, post, transpose_sub, transpose_smul, h, transpose_vecMulVec]
  · have := post_honest hP v φ x
    simp only [star_trivial]; change 0 ≤ form _ x; rw [← this]
    exact add_nonneg (form_nonneg hP _) (by positivity)

lemma post_le {v : ℝ} (hP : P.PosSemidef) (hv : 0 ≤ v) (φ x : k → ℝ) : form (post v P φ) x ≤ form P x := by
  rw [form_post]; have := form_nonneg hP φ; have : 0 ≤ (v + form P φ)⁻¹ * (x ⬝ᵥ P *ᵥ φ) ^ 2 := by positivity
  linarith
end Forms

/-! ### The list rule on one memory -/

section Rule
variable {ψ : ι → k → ℝ} {p : ℕ → ι} {m : ℕ → k → ℝ} {θ : k → ℝ} {Q : ℕ → (k → ℝ) → ℝ} {B : ℝ}

/-- Two widths of the version followed are all that an episode can lose. `μ i` is the true pay, off by at most `e` from what the features can say. -/
lemma two_widths {μ : ι → ℝ} {e : ℝ} (hμ : ∀ i, |μ i - θ ⬝ᵥ ψ i| ≤ e) {t : ℕ} (hw : Within (Q t) B (m t - θ))
    (hp : ∀ i, m t ⬝ᵥ ψ i + √(B * Q t (ψ i)) ≤ m t ⬝ᵥ ψ (p t) + √(B * Q t (ψ (p t)))) (i : ι) : μ i - μ (p t) ≤ 2 * e + 2 * √(B * Q t (ψ (p t))) := by
  have h : ∀ j, |m t ⬝ᵥ ψ j - θ ⬝ᵥ ψ j| ≤ √(B * Q t (ψ j)) := fun j => by rw [← sub_dotProduct]; exact Real.abs_le_sqrt (hw _)
  have h1 := abs_le.1 (h i); have h2 := abs_le.1 (h (p t)); have h3 := abs_le.1 (hμ i); have h4 := abs_le.1 (hμ (p t))
  linarith [hp i]

/-- With an honest width no claim is below the truth by more than `e`: `low` of `BamdpOwnStream.saved`, whatever the overlap. -/
lemma never_low {μ : ι → ℝ} {e : ℝ} (hμ : ∀ i, |μ i - θ ⬝ᵥ ψ i| ≤ e) {t : ℕ} (hw : Within (Q t) B (m t - θ)) (i : ι) : μ i ≤ m t ⬝ᵥ ψ i + √(B * Q t (ψ i)) + e := by
  have := abs_le.1 (Real.abs_le_sqrt (hw (ψ i))); rw [sub_dotProduct] at this
  linarith [(abs_le.1 (hμ i)).2]

/-- **Errors in the features, and noise if it is bounded by them.** The pay is off by at most `e` from what the features say. Any write `g` with the width that belongs to it, and an allowance `b + N e² / v`. `R` bounds the information written. For the Bayes write it is the fall of `log det P`, about `d log N`; for other writes it can grow with `N` (`key_width_floor`). The rule uses `e` and `N`.
The number of versions and their overlap do not enter. -/
theorem loss_rough {μ : ι → ℝ} {b e v X R : ℝ} {g : ℕ → k → ℝ} {y : ℕ → ℝ} {N : ℕ} (hv : 0 < v) (hb : 0 ≤ b) (hμ : ∀ i, |μ i - θ ⬝ᵥ ψ i| ≤ e) (hy : ∀ t, |y t - θ ⬝ᵥ ψ (p t)| ≤ e) (hQ : ∀ t x, 0 ≤ Q t x)
    (h0 : Within (Q 0) b (m 0 - θ)) (hm : ∀ t, m (t + 1) = write (m t) (g t) (ψ (p t)) (y t)) (honest : ∀ t x, Q t (x - (g t ⬝ᵥ x) • ψ (p t)) + v * (g t ⬝ᵥ x) ^ 2 ≤ Q (t + 1) x)
    (hp : ∀ t i, m t ⬝ᵥ ψ i + √((b + N * (e ^ 2 / v)) * Q t (ψ i)) ≤ m t ⬝ᵥ ψ (p t) + √((b + N * (e ^ 2 / v)) * Q t (ψ (p t))))
    (hX : ∀ t, Q t (ψ (p t)) ≤ X) (hR : ∑ t ∈ range N, Real.log (1 + Q t (ψ (p t)) / v) ≤ R) (i : ι) :
    ∑ t ∈ range N, (μ i - μ (p t)) ≤ 2 * e * N + 2 * √((b + N * (e ^ 2 / v)) * (N * ((v + X) * R))) := by
  have hs : 0 ≤ e ^ 2 / v := by positivity
  have hw : ∀ t, Within (Q t) (b + t * (e ^ 2 / v)) (m t - θ) := fun t => by
    induction t with
    | zero => simpa using h0
    | succ t ih =>
      have h1 : (y t - θ ⬝ᵥ ψ (p t)) ^ 2 ≤ e ^ 2 / v * v := by rw [div_mul_cancel₀ _ hv.ne']; exact sq_le_sq' (abs_le.1 (hy t)).1 (abs_le.1 (hy t)).2
      have := within_write (hQ t) (by positivity) hs hv.le h1 ih (honest t)
      rw [hm t, show ((t + 1 : ℕ) : ℝ) = t + 1 by push_cast; ring, add_mul, one_mul, ← add_assoc]
      simpa using this
  set B := b + N * (e ^ 2 / v) with hB
  have hB0 : 0 ≤ B := by positivity
  have h1 : ∑ t ∈ range N, (μ i - μ (p t)) ≤ ∑ t ∈ range N, (2 * e + 2 * √(B * Q t (ψ (p t)))) := sum_le_sum fun t ht => by
    refine two_widths hμ (within_mono (hQ t) ?_ hB0 (fun _ => le_rfl) (hw t)) (hp t) i
    have : (t : ℝ) ≤ N := by exact_mod_cast (mem_range.1 ht).le
    rw [hB]; nlinarith
  refine h1.trans ?_
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← mul_sum]
  have h2 : ∀ t, Q t (ψ (p t)) ≤ (v + X) * Real.log (1 + Q t (ψ (p t)) / v) := fun t => by
    set q := Q t (ψ (p t)); have hq : 0 ≤ q := hQ _ _
    have h3 : 0 < 1 + q / v := by positivity
    have h4 := Real.one_sub_inv_le_log_of_pos h3
    have h5 : 1 - (1 + q / v)⁻¹ = q / (v + q) := by field_simp; ring
    rw [h5] at h4
    calc q = (v + q) * (q / (v + q)) := by field_simp
      _ ≤ (v + X) * (q / (v + q)) := mul_le_mul_of_nonneg_right (by linarith [hX t]) (by positivity)
      _ ≤ _ := mul_le_mul_of_nonneg_left h4 (by linarith [hX t])
  have h3 : (∑ t ∈ range N, √(B * Q t (ψ (p t)))) ^ 2 ≤ B * (N * ((v + X) * R)) := by
    have h4 := sum_mul_sq_le_sq_mul_sq (range N) (fun _ => (1 : ℝ)) (fun t => √(B * Q t (ψ (p t))))
    simp only [one_mul, one_pow, sum_const, card_range, nsmul_eq_mul, mul_one] at h4
    refine h4.trans ?_
    calc (N : ℝ) * ∑ t ∈ range N, √(B * Q t (ψ (p t))) ^ 2 = N * (B * ∑ t ∈ range N, Q t (ψ (p t))) := by
          congr 1; rw [mul_sum]; exact sum_congr rfl fun t _ => Real.sq_sqrt (mul_nonneg hB0 (hQ _ _))
      _ ≤ N * (B * ((v + X) * R)) := by
          refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ hB0) N.cast_nonneg
          refine (sum_le_sum fun t _ => h2 t).trans ?_
          rw [← mul_sum]; exact mul_le_mul_of_nonneg_left hR (by linarith [hX 0, hQ 0 (ψ (p 0))])
      _ = _ := by ring
  have := Real.le_sqrt_of_sq_le h3
  linarith
end Rule

/-! ### Exact pay: the number of directions is all -/

section Exact
variable {P : Matrix k k ℝ}

/-- A write on a feature that still has some width takes one from the rank. -/
lemma rank_down (hP : P.PosSemidef) {φ : k → ℝ} (h : form P φ ≠ 0) : (post 0 P φ).rank + 1 ≤ P.rank := by
  have hle : LinearMap.ker P.mulVecLin ≤ LinearMap.ker (post 0 P φ).mulVecLin := fun x hx => by
    simp only [LinearMap.mem_ker, mulVecLin_apply] at hx ⊢
    have h1 : (P *ᵥ φ) ⬝ᵥ x = 0 := by rw [dotProduct_comm, symm_form hP, hx, dotProduct_zero]
    rw [post, sub_mulVec, smul_mulVec, vecMulVec_mulVec, hx, h1]; simp
  have hne : LinearMap.ker P.mulVecLin ≠ LinearMap.ker (post 0 P φ).mulVecLin := fun he => by
    have : φ ∈ LinearMap.ker (post 0 P φ).mulVecLin := by
      simp only [LinearMap.mem_ker, mulVecLin_apply]
      rw [post, sub_mulVec, smul_mulVec, vecMulVec_mulVec, zero_add, dotProduct_comm (P *ᵥ φ) φ]
      change P *ᵥ φ - (form P φ)⁻¹ • MulOpposite.op (form P φ) • P *ᵥ φ = 0
      rw [op_smul_eq_smul, smul_smul, inv_mul_cancel₀ h, one_smul, sub_self]
    rw [← he] at this
    simp only [LinearMap.mem_ker, mulVecLin_apply] at this
    exact h (by rw [form, this, dotProduct_zero])
  have h1 := Submodule.finrank_lt_finrank_of_lt (lt_of_le_of_ne hle hne)
  have h2 := P.mulVecLin.finrank_range_add_finrank_ker; have h3 := (post 0 P φ).mulVecLin.finrank_range_add_finrank_ker
  have e1 : P.rank = Module.finrank ℝ (LinearMap.range P.mulVecLin) := (finrank_range_mulVecLin P).symm
  have e2 : (post 0 P φ).rank = Module.finrank ℝ (LinearMap.range (post 0 P φ).mulVecLin) := (finrank_range_mulVecLin _).symm
  omega

/-- **No leak that breaks the rule, and no number of versions.** Exact pay, linear in the features, the Bayes write, and a start whose width is honest for the true `θ`. Then the loss against each version, over any number of episodes, is at most two widths at the start for each direction of the prior covariance. -/
theorem loss_exact {ψ : ι → k → ℝ} {p : ℕ → ι} {m : ℕ → k → ℝ} {θ : k → ℝ} {P : ℕ → Matrix k k ℝ} {b X : ℝ} (hb : 0 ≤ b) (hP : (P 0).PosSemidef) (h0 : Within (form (P 0)) b (m 0 - θ)) (hX : ∀ i, form (P 0) (ψ i) ≤ X)
    (hm : ∀ t, m (t + 1) = write (m t) (gain 0 (P t) (ψ (p t))) (ψ (p t)) (θ ⬝ᵥ ψ (p t))) (hP' : ∀ t, P (t + 1) = post 0 (P t) (ψ (p t)))
    (hp : ∀ t i, m t ⬝ᵥ ψ i + √(b * form (P t) (ψ i)) ≤ m t ⬝ᵥ ψ (p t) + √(b * form (P t) (ψ (p t)))) (i : ι) (N : ℕ) :
    ∑ t ∈ range N, (θ ⬝ᵥ ψ i - θ ⬝ᵥ ψ (p t)) ≤ (P 0).rank * (2 * √(b * X)) := by
  have hpsd : ∀ t, (P t).PosSemidef := fun t => by
    induction t with
    | zero => exact hP
    | succ t ih => rw [hP' t]; exact post_psd ih le_rfl _
  have hle : ∀ t x, form (P t) x ≤ form (P 0) x := fun t x => by
    induction t with
    | zero => exact le_rfl
    | succ t ih => rw [hP' t]; exact (post_le (hpsd t) le_rfl _ _).trans ih
  have hw : ∀ t, Within (form (P t)) b (m t - θ) := fun t => by
    induction t with
    | zero => exact h0
    | succ t ih =>
      have := within_write (ξ := 0) (s := 0) (v := 0) (form_nonneg (hpsd t)) hb le_rfl le_rfl (by simp) ih (Q' := form (P (t + 1))) (g := gain 0 (P t) (ψ (p t))) (φ := ψ (p t)) fun x => by rw [hP' t]; exact (post_honest (hpsd t) 0 _ x).le
      rw [hm t]; simpa using this
  have key : ∀ N, ∑ t ∈ range N, (θ ⬝ᵥ ψ i - θ ⬝ᵥ ψ (p t)) + (P N).rank * (2 * √(b * X)) ≤ (P 0).rank * (2 * √(b * X)) := fun N => by
    induction N with
    | zero => simp
    | succ N ih =>
      rw [sum_range_succ]
      have h1 := two_widths (Q := fun t => form (P t)) (μ := fun i => θ ⬝ᵥ ψ i) (e := 0) (fun i => by simp) (hw N) (hp N) i
      by_cases h : form (P N) (ψ (p N)) = 0
      · have h2 : (P (N + 1)).rank ≤ (P N).rank := by
          rw [hP' N, post, h]; simp
        have h3 : ((P (N + 1)).rank : ℝ) * (2 * √(b * X)) ≤ (P N).rank * (2 * √(b * X)) := mul_le_mul_of_nonneg_right (by exact_mod_cast h2) (by positivity)
        simp only [h, mul_zero, Real.sqrt_zero, add_zero] at h1
        linarith
      · have h2 : ((P (N + 1)).rank : ℝ) + 1 ≤ (P N).rank := by rw [hP' N]; exact_mod_cast rank_down (hpsd N) h
        have h3 : √(b * form (P N) (ψ (p N))) ≤ √(b * X) := Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left ((hle N _).trans (hX _)) hb)
        have h4 := mul_le_mul_of_nonneg_right h2 (show 0 ≤ 2 * √(b * X) by positivity)
        linarith
  have := key N
  have : (0 : ℝ) ≤ (P N).rank * (2 * √(b * X)) := by positivity
  linarith
end Exact

/-! ### Writing along the key -/

section Key
variable {n : ℕ}

/-- The best version, a safe one, and `n` that pay nothing. -/
inductive Ver (n : ℕ)
  | best | safe | bad (j : Fin n)
deriving DecidableEq

/-- What each version pays. -/
def pays (q : ℝ) : Ver n → ℝ
  | .best => 1 | .safe => q | .bad _ => 0

/-- First each bad version once, then the safe one for ever. -/
def course (n : ℕ) (t : ℕ) : Ver n := if h : t < n then .bad ⟨t, h⟩ else .safe

/-- The memory of a learner that writes along the key, with rate `η`; `η = 1` is a full erasure and write. -/
def along (ψ : Ver n → k → ℝ) (q η : ℝ) (W : k → ℝ) : ℕ → k → ℝ
  | 0 => W
  | t + 1 => write (along ψ q η W t) (η • ψ (course n t)) (ψ (course n t)) (pays q (course n t))

/-- What the claims are along that course. -/
def tell (n : ℕ) (q η ρ : ℝ) (t : ℕ) : Ver n → ℝ := fun i =>
  let a := 1 - η * ρ
  let u := a ^ min t n
  let s := q - (1 - η) ^ (t - n) * (q - a ^ n)
  match i with
  | .best => if t < n then u else a ^ n + ρ * (s - a ^ n)
  | .safe => if t < n then u else s
  | .bad j => (if t < n then u else a ^ n + ρ * (s - a ^ n)) - if j.1 < t then η * (1 - ρ) * a ^ j.1 else 0

/-- The claims on that course are `tell`. All features have length 1 and overlap `ρ`, all claims start at 1. -/
lemma along_tell {ψ : Ver n → k → ℝ} {W : k → ℝ} {q η ρ : ℝ} (h1 : ∀ i, ψ i ⬝ᵥ ψ i = 1) (h2 : ∀ i j, i ≠ j → ψ i ⬝ᵥ ψ j = ρ) (hW : ∀ i, W ⬝ᵥ ψ i = 1) (t : ℕ) : ∀ i, along ψ q η W t ⬝ᵥ ψ i = tell n q η ρ t i := by
  have step : ∀ t i, along ψ q η W (t + 1) ⬝ᵥ ψ i = along ψ q η W t ⬝ᵥ ψ i + η * (pays q (course n t) - along ψ q η W t ⬝ᵥ ψ (course n t)) * (if i = course n t then 1 else ρ) := fun t i => by
    simp only [along, write, add_dotProduct, smul_dotProduct, smul_eq_mul]
    split_ifs with h
    · rw [h, h1]; ring
    · rw [h2 _ _ (Ne.symm h)]; ring
  induction t with
  | zero =>
    intro i
    rcases Nat.eq_zero_or_pos n with h | h
    · subst h; rcases i with _ | _ | j
      · simp [along, tell, hW]
      · simp [along, tell, hW]
      · exact j.elim0
    · rcases i with _ | _ | j <;> simp [along, tell, hW, h]
  | succ t ih =>
    intro i
    rw [step, ih, ih]
    rcases lt_trichotomy (t + 1) n with h | h | h
    · have ht : t < n := by omega
      rcases i with _ | _ | j
      · simp [tell, course, ht, h, pays, Nat.min_eq_left ht.le, pow_succ]; ring
      · simp [tell, course, ht, h, pays, Nat.min_eq_left ht.le, pow_succ]; ring
      · rcases lt_trichotomy j.1 t with hj | hj | hj
        · have : j ≠ ⟨t, ht⟩ := fun e => by rw [e] at hj; exact lt_irrefl _ hj
          simp [tell, course, ht, h, pays, Nat.min_eq_left ht.le, pow_succ, hj, Nat.lt_succ_of_lt hj, this]; ring
        · have : j = ⟨t, ht⟩ := Fin.ext hj
          subst this
          simp [tell, course, ht, h, pays, Nat.min_eq_left ht.le, pow_succ]; ring
        · have : j ≠ ⟨t, ht⟩ := fun e => by rw [e] at hj; exact lt_irrefl _ hj
          simp [tell, course, ht, h, pays, Nat.min_eq_left ht.le, pow_succ, not_lt.2 hj.le, show ¬ j.1 < t + 1 by omega, this]; ring
    · have ht : t < n := by omega
      have hn : ¬ (t + 1 < n) := by omega
      have e : (1 - η * ρ) ^ n = (1 - η * ρ) ^ t * (1 - η * ρ) := by rw [← h, pow_succ]
      rcases i with _ | _ | j
      · simp [tell, course, ht, pays, Nat.min_eq_left ht.le, h, e]; ring
      · simp [tell, course, ht, pays, Nat.min_eq_left ht.le, h, e]; ring
      · rcases lt_trichotomy j.1 t with hj | hj | hj
        · have : j ≠ ⟨t, ht⟩ := fun e => by rw [e] at hj; exact lt_irrefl _ hj
          simp [tell, course, ht, pays, Nat.min_eq_left ht.le, h, e, hj, this]; ring
        · have : j = ⟨t, ht⟩ := Fin.ext hj
          subst this
          simp [tell, course, ht, pays, Nat.min_eq_left ht.le, h, e]; ring
        · exfalso; have := j.2; omega
    · have ht : ¬ t < n := by omega
      have hn : ¬ (t + 1 < n) := by omega
      have e : t + 1 - n = (t - n) + 1 := by omega
      rcases i with _ | _ | j
      · simp [tell, course, ht, hn, pays, e, pow_succ]; ring
      · simp [tell, course, ht, hn, pays, e, pow_succ]; ring
      · have hj : j.1 < t := by have := j.2; omega
        simp [tell, course, ht, hn, pays, e, pow_succ, hj, Nat.lt_succ_of_lt hj]; ring

/-- **A threshold in leak times number.** All features have length 1 and overlap `ρ`, all claims start at 1, the write goes along the key with rate `η`, so that the share `η ρ` of each change leaks to every other claim. If `(1 - η ρ) ^ n ≤ q`, then a rule that takes the largest claim, ties going to the bad versions first, then to the safe one,
tries the `n` bad versions, then stays with the one that pays `q` for ever, and never tries the best. -/
theorem key_lost {ψ : Ver n → k → ℝ} {W : k → ℝ} {q η ρ : ℝ} (hη : 0 ≤ η) (hη1 : η ≤ 1) (hρ : 0 ≤ ρ) (hρ1 : ρ ≤ 1) (hq : (1 - η * ρ) ^ n ≤ q) (h1 : ∀ i, ψ i ⬝ᵥ ψ i = 1) (h2 : ∀ i j, i ≠ j → ψ i ⬝ᵥ ψ j = ρ) (hW : ∀ i, W ⬝ᵥ ψ i = 1) (t : ℕ) :
    (∀ i, along ψ q η W t ⬝ᵥ ψ i ≤ along ψ q η W t ⬝ᵥ ψ (course n t)) ∧ course n t ≠ .best := by
  have a0 : 0 ≤ 1 - η * ρ := by nlinarith
  have a1 : 1 - η * ρ ≤ 1 := by nlinarith
  have key := along_tell (q := q) (η := η) h1 h2 hW
  refine ⟨fun i => ?_, by unfold course; split_ifs <;> simp⟩
  rw [key, key]
  have tail : ∀ j : ℕ, 0 ≤ η * (1 - ρ) * (1 - η * ρ) ^ j := fun j => mul_nonneg (mul_nonneg hη (by linarith)) (pow_nonneg a0 _)
  by_cases ht : t < n
  · rcases i with _ | _ | j <;> simp only [tell, course, ht, dite_eq_left, ite_true, lt_irrefl, ite_false, sub_zero, le_refl]
    split_ifs <;> linarith [tail j.1]
  · have h3 : (1 - η * ρ) ^ n ≤ q - (1 - η) ^ (t - n) * (q - (1 - η * ρ) ^ n) := by
      have : (1 - η) ^ (t - n) ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
      nlinarith
    rcases i with _ | _ | j <;> simp only [tell, course, ht, dite_eq_right, ite_false, not_false_eq_true, le_refl]
    · nlinarith
    · have := tail j.1
      split_ifs <;> nlinarith

/-- **And the threshold is exact.** Once the safe version has been followed, the best one claims more than it exactly if `q < (1 - η ρ) ^ n`. So `n η ρ` must stay below about `log (1 / q)`. -/
theorem key_threshold {ψ : Ver n → k → ℝ} {W : k → ℝ} {q η ρ : ℝ} (hη : 0 < η) (hη1 : η ≤ 1) (hρ1 : ρ < 1) (h1 : ∀ i, ψ i ⬝ᵥ ψ i = 1) (h2 : ∀ i j, i ≠ j → ψ i ⬝ᵥ ψ j = ρ) (hW : ∀ i, W ⬝ᵥ ψ i = 1) {t : ℕ} (ht : n < t) :
    along ψ q η W t ⬝ᵥ ψ .safe < along ψ q η W t ⬝ᵥ ψ .best ↔ q < (1 - η * ρ) ^ n := by
  rw [along_tell h1 h2 hW, along_tell h1 h2 hW]
  have hn : ¬ t < n := by omega
  have h3 : (1 - η) ^ (t - n) < 1 := pow_lt_one₀ (by linarith) (by linarith) (by omega)
  simp only [tell, hn, ite_false]
  set r := (1 - η) ^ (t - n); set u := (1 - η * ρ) ^ n
  have e : u + ρ * (q - r * (q - u) - u) - (q - r * (q - u)) = ((1 - ρ) * (1 - r)) * (u - q) := by ring
  have h4 : 0 < (1 - ρ) * (1 - r) := mul_pos (by linarith) (by linarith)
  rw [← sub_pos, e, mul_pos_iff_of_pos_left h4, sub_pos]

/-- The same against all other versions: after the safe one has been followed, the best is next exactly if `q < (1 - η ρ) ^ n`. -/
theorem tried_iff {ψ : Ver n → k → ℝ} {W : k → ℝ} {q η ρ : ℝ} (hη : 0 < η) (hη1 : η ≤ 1) (hρ : 0 ≤ ρ) (hρ1 : ρ < 1) (h1 : ∀ i, ψ i ⬝ᵥ ψ i = 1) (h2 : ∀ i j, i ≠ j → ψ i ⬝ᵥ ψ j = ρ) (hW : ∀ i, W ⬝ᵥ ψ i = 1) {t : ℕ} (ht : n < t) :
    (∀ i, i ≠ .best → along ψ q η W t ⬝ᵥ ψ i < along ψ q η W t ⬝ᵥ ψ .best) ↔ q < (1 - η * ρ) ^ n := by
  refine ⟨fun h => (key_threshold hη hη1 hρ1 h1 h2 hW ht).1 (h _ (by simp)), fun h i hi => ?_⟩
  rcases i with _ | _ | j
  · exact absurd rfl hi
  · exact (key_threshold hη hη1 hρ1 h1 h2 hW ht).2 h
  · have a0 : 0 < 1 - η * ρ := by nlinarith
    have hn : ¬ t < n := by omega
    have hj : j.1 < t := j.2.trans ht
    rw [along_tell h1 h2 hW, along_tell h1 h2 hW]
    simp only [tell, hn, hj, ite_false, ite_true]
    have : 0 < η * (1 - ρ) * (1 - η * ρ) ^ j.1 := mul_pos (mul_pos hη (by linarith)) (pow_pos a0 _)
    linarith

/-- **The honest width of a full write along the key does not shrink.** It keeps the claims honest, but with noise `v` the version just followed has a width squared of at least `v`, however often it was followed. -/
lemma key_width_floor {Q Q' : (k → ℝ) → ℝ} {v : ℝ} {φ : k → ℝ} (h1 : φ ⬝ᵥ φ = 1) (hQ : ∀ x, 0 ≤ Q x) (honest : ∀ x, Q (x - (φ ⬝ᵥ x) • φ) + v * (φ ⬝ᵥ x) ^ 2 ≤ Q' x) : v ≤ Q' φ := by
  have := honest φ; rw [h1] at this; have h := hQ (φ - (1:ℝ) • φ); linarith

/-- What that course loses against the best version: at least `1 - q` in each episode, for ever. -/
lemma key_loss {q : ℝ} (hq : 0 ≤ q) (N : ℕ) : N * (1 - q) ≤ ∑ t ∈ range N, (pays q (.best : Ver n) - pays q (course n t)) := by
  rw [← nsmul_eq_mul, ← card_range N, ← sum_const, card_range]
  refine sum_le_sum fun t _ => ?_
  unfold course; split_ifs <;> simp [pays, hq]

/-- Such features exist, one direction shared and one for each version, and a memory that claims 1 for all. -/
lemma shared_exist (n : ℕ) {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ ≤ 1) : ∃ (ψ : Ver n → (Option (Fin n ⊕ Bool)) → ℝ) (W : Option (Fin n ⊕ Bool) → ℝ), (∀ i, ψ i ⬝ᵥ ψ i = 1) ∧ (∀ i j, i ≠ j → ψ i ⬝ᵥ ψ j = ρ) ∧ ∀ i, W ⬝ᵥ ψ i = 1 := by
  let c : Ver n → Fin n ⊕ Bool := fun i => match i with | .best => .inr true | .safe => .inr false | .bad j => .inl j
  have hc : Function.Injective c := fun i j h => by rcases i with _ | _ | i <;> rcases j with _ | _ | j <;> simp_all [c]
  have s1 : √ρ * √ρ = ρ := Real.mul_self_sqrt h0
  have s2 : √(1 - ρ) * √(1 - ρ) = 1 - ρ := Real.mul_self_sqrt (by linarith)
  refine ⟨fun i o => match o with | none => √ρ | some z => if z = c i then √(1 - ρ) else 0, fun o => match o with | none => √ρ | some _ => √(1 - ρ), fun i => ?_, fun i j h => ?_, fun i => ?_⟩
  · simp only [dotProduct, Fintype.sum_option, mul_ite, ite_mul, mul_zero, zero_mul]; simp [s1, s2]
  · have : c j ≠ c i := fun e => h (hc e).symm
    simp only [dotProduct, Fintype.sum_option, mul_ite, ite_mul, mul_zero, zero_mul]; simp [s1, this]
  · simp only [dotProduct, Fintype.sum_option, mul_ite, mul_zero]; simp [s1, s2]

/-- **It forgets.** Two exact pays, written along the keys in full. Afterwards the claim for the first is off again, by the overlap times the second correction. The covariance of the Bayes write would give it the width 0, which is not honest for this write. -/
lemma forgets {m θ φ φ' : k → ℝ} (h1 : φ ⬝ᵥ φ = 1) : (write (write m φ φ (θ ⬝ᵥ φ)) φ' φ' (θ ⬝ᵥ φ')) ⬝ᵥ φ - θ ⬝ᵥ φ = (θ ⬝ᵥ φ' - write m φ φ (θ ⬝ᵥ φ) ⬝ᵥ φ') * (φ' ⬝ᵥ φ) := by
  simp only [write, add_dotProduct, smul_dotProduct, smul_eq_mul, h1]; ring
end Key

/-! ### Features that are not quite right -/

/-- **Errors come back by extrapolation.** If the memory is right up to `e` on some features, it is right up to `e` times the sum of the weights on what they combine to. -/
lemma stretch {J : Type*} [Fintype J] {m θ x : k → ℝ} {φ : J → k → ℝ} {c : J → ℝ} {e : ℝ} (hx : x = ∑ j, c j • φ j) (h : ∀ j, |m ⬝ᵥ φ j - θ ⬝ᵥ φ j| ≤ e) : |m ⬝ᵥ x - θ ⬝ᵥ x| ≤ e * ∑ j, |c j| := by
  have : m ⬝ᵥ x - θ ⬝ᵥ x = ∑ j, c j * (m ⬝ᵥ φ j - θ ⬝ᵥ φ j) := by
    rw [hx, dotProduct_sum, dotProduct_sum, ← sum_sub_distrib]; exact sum_congr rfl fun j _ => by rw [dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]; ring
  rw [this, mul_sum]
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => by rw [abs_mul, mul_comm e]; exact mul_le_mul_of_nonneg_left (h j) (abs_nonneg _))

/-- Two versions that differ by `2 h` in one direction, with pays off by `e` to either side, tilt the claim along that direction by `e / h`. -/
lemma tilt {m θ z x : k → ℝ} {e h : ℝ} (hh : h ≠ 0) (h1 : m ⬝ᵥ (z + h • x) = θ ⬝ᵥ (z + h • x) + e) (h2 : m ⬝ᵥ (z - h • x) = θ ⬝ᵥ (z - h • x) - e) : m ⬝ᵥ x = θ ⬝ᵥ x + e / h := by
  simp only [dotProduct_add, dotProduct_sub, dotProduct_smul, smul_eq_mul] at h1 h2
  field_simp; linarith

/-! ### A covariance that is too small somewhere -/

/-- **A direction that is dropped is never learned**, not even from its own evidence: the write does not touch it, and it stays dropped. -/
theorem dropped {P : Matrix k k ℝ} (hP : P.PosSemidef) {x : k → ℝ} (hx : P *ᵥ x = 0) (v y : ℝ) (m φ : k → ℝ) : write m (gain v P φ) φ y ⬝ᵥ x = m ⬝ᵥ x ∧ post v P φ *ᵥ x = 0 := by
  have h : (P *ᵥ φ) ⬝ᵥ x = 0 := by rw [dotProduct_comm, symm_form hP, hx, dotProduct_zero]
  constructor
  · simp [write, gain, add_dotProduct, smul_dotProduct, h]
  · rw [post, sub_mulVec, smul_mulVec, vecMulVec_mulVec, hx, h]; simp

/-- **With exact pays a claim that is too low has no second chance.** Once the claim followed is known exactly and is the largest, the write changes nothing any more, and it stays the largest for ever, whatever the others really pay. -/
theorem stuck {ψ : ι → k → ℝ} {i₀ : ι} {m : ℕ → k → ℝ} {θ : k → ℝ} {P : ℕ → Matrix k k ℝ} {b v : ℝ} (h0 : P 0 *ᵥ ψ i₀ = 0) (h1 : m 0 ⬝ᵥ ψ i₀ = θ ⬝ᵥ ψ i₀) (top : ∀ i, m 0 ⬝ᵥ ψ i + √(b * form (P 0) (ψ i)) ≤ m 0 ⬝ᵥ ψ i₀ + √(b * form (P 0) (ψ i₀)))
    (hm : ∀ t, m (t + 1) = write (m t) (gain v (P t) (ψ i₀)) (ψ i₀) (θ ⬝ᵥ ψ i₀)) (hP : ∀ t, P (t + 1) = post v (P t) (ψ i₀)) (t : ℕ) :
    (m t = m 0 ∧ P t = P 0) ∧ ∀ i, m t ⬝ᵥ ψ i + √(b * form (P t) (ψ i)) ≤ m t ⬝ᵥ ψ i₀ + √(b * form (P t) (ψ i₀)) := by
  have h : m t = m 0 ∧ P t = P 0 := by
    induction t with
    | zero => exact ⟨rfl, rfl⟩
    | succ t ih => rw [hm, hP, ih.1, ih.2]; simp [write, gain, post, h0, h1]
  exact ⟨h, by rw [h.1, h.2]; exact top⟩

/-- Three versions, each pair with the same correlation 0.97. -/
noncomputable def alike : Matrix (Fin 3) (Fin 3) ℝ := !![1, 97/100, 97/100; 97/100, 1, 97/100; 97/100, 97/100, 1]

/-- The feature of a version: its own unit vector. -/
def one (i : Fin 3) : Fin 3 → ℝ := Pi.single i 1

lemma one_dot (x : Fin 3 → ℝ) (i : Fin 3) : x ⬝ᵥ one i = x i := by simp [one]
lemma form_one (P : Matrix (Fin 3) (Fin 3) ℝ) (i : Fin 3) : form P (one i) = P i i := by simp [form, one]
lemma post_apply (P : Matrix (Fin 3) (Fin 3) ℝ) (i a b : Fin 3) : post 0 P (one i) a b = P a b - (P i i)⁻¹ * (P a i * P b i) := by
  simp only [post, form_one, zero_add, Matrix.sub_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]; simp [one]
lemma write_apply (P : Matrix (Fin 3) (Fin 3) ℝ) (m : Fin 3 → ℝ) (i a : Fin 3) (y : ℝ) : write m (gain 0 P (one i)) (one i) y a = m a + (y - m i) * ((P i i)⁻¹ * P a i) := by
  simp only [write, gain, form_one, zero_add, one_dot, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; simp [one]

/-- The course: each of the versions 0 and 1 once, then 1 for ever. -/
def settle : ℕ → Fin 3
  | 0 => 0 | _ + 1 => 1

noncomputable def covs : ℕ → Matrix (Fin 3) (Fin 3) ℝ
  | 0 => alike | t + 1 => post 0 (covs t) (one (settle t))

noncomputable def mems : ℕ → Fin 3 → ℝ
  | 0 => ![12/100, 11/100, 10/100] | t + 1 => write (mems t) (gain 0 (covs t) (one (settle t))) (one (settle t)) (![0, 1/2, 1] ⬝ᵥ one (settle t))

lemma covs_one : covs 1 = !![0, 0, 0; 0, 591/10000, 291/10000; 0, 291/10000, 591/10000] := by
  ext a b; rw [covs, covs, settle, post_apply]; fin_cases a <;> fin_cases b <;> norm_num [alike]
lemma mems_one : mems 1 = ![0, -64/10000, -164/10000] := by
  ext a; rw [mems, mems, settle, covs, write_apply, one_dot]; fin_cases a <;> norm_num [alike]
lemma after (t : ℕ) : covs (t + 2) = !![0, 0, 0; 0, 0, 0; 0, 0, 591/10000 - (291/10000) ^ 2 / (591/10000)] ∧ mems (t + 2) = ![0, 1/2, -164/10000 + 5064/10000 * (97/197)] := by
  induction t with
  | zero =>
    constructor
    · ext a b; rw [covs, covs_one, settle, post_apply]; fin_cases a <;> fin_cases b <;> norm_num
    · ext a; rw [mems, covs_one, mems_one, settle, write_apply, one_dot]; fin_cases a <;> norm_num
  | succ t ih =>
    constructor
    · ext a b; rw [covs, ih.1, settle, post_apply]; fin_cases a <;> fin_cases b <;> norm_num
    · ext a; rw [mems, ih.1, ih.2, settle, write_apply, one_dot]; fin_cases a <;> norm_num

/-- **Claims above the truth at the start are not enough.** The Bayes write, exact pays 0, 1/2 and 1, and three versions that each claim about 1.1 at the start, more than any of them pays. The prior calls them nearly alike, with correlation 0.97, and the world does not agree: `Within` fails for the differences. All else is as in `loss_exact`. There are no ties. The best version is never followed, and the loss is at least N / 2. -/
theorem start_not_enough : ∃ (m : ℕ → Fin 3 → ℝ) (P : ℕ → Matrix (Fin 3) (Fin 3) ℝ) (p : ℕ → Fin 3),
    (∀ i, ![0, 1/2, 1] ⬝ᵥ one i < m 0 ⬝ᵥ one i + √(1 * form (P 0) (one i))) ∧ ¬ Within (form (P 0)) 1 (m 0 - ![0, 1/2, 1]) ∧ (P 0).PosDef ∧
    (∀ t, m (t + 1) = write (m t) (gain 0 (P t) (one (p t))) (one (p t)) (![0, 1/2, 1] ⬝ᵥ one (p t))) ∧ (∀ t, P (t + 1) = post 0 (P t) (one (p t))) ∧
    (∀ t i, i ≠ p t → m t ⬝ᵥ one i + √(1 * form (P t) (one i)) < m t ⬝ᵥ one (p t) + √(1 * form (P t) (one (p t)))) ∧
    ∀ N : ℕ, (N : ℝ) / 2 ≤ ∑ t ∈ range N, ((![0, 1/2, 1] : Fin 3 → ℝ) ⬝ᵥ one 2 - ![0, 1/2, 1] ⬝ᵥ one (p t)) := by
  refine ⟨mems, covs, settle, fun i => ?_, fun h => ?_, ?_, fun t => rfl, fun t => rfl, fun t i hi => ?_, fun N => ?_⟩
  · rw [one_dot, one_dot, form_one]; fin_cases i <;> norm_num [mems, covs, alike]
  · have := h ![0, 1, -1]
    simp [covs, mems, alike, form, mulVec, dotProduct, Fin.sum_univ_three] at this
    norm_num at this
  · refine PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
    · ext a b; fin_cases a <;> fin_cases b <;> simp [covs, alike]
    · have hne : 0 < x 0 ^ 2 + x 1 ^ 2 + x 2 ^ 2 := by
        by_contra h
        refine hx (funext fun i => ?_)
        fin_cases i <;> (simp; nlinarith [sq_nonneg (x 0), sq_nonneg (x 1), sq_nonneg (x 2)])
      simp [covs, alike, mulVec, dotProduct, Fin.sum_univ_three]
      nlinarith [sq_nonneg (x 0 + x 1 + x 2)]
  · rw [one_dot, one_dot, form_one, form_one]
    rcases t with _ | _ | t
    · fin_cases i <;> first | exact absurd rfl hi | norm_num [mems, covs, alike, settle]
    · have h : (24/100 : ℝ) ≤ √(591/10000) := Real.le_sqrt_of_sq_le (by norm_num)
      rw [covs_one, mems_one]
      fin_cases i <;> first | exact absurd rfl hi | (simp only [settle]; norm_num at h ⊢; linarith) | (simp only [settle]; norm_num)
    · rw [(after t).1, (after t).2]
      have h : √(591/10000 - (291/10000) ^ 2 / (591/10000)) ≤ 1/4 := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
      fin_cases i <;> first | exact absurd rfl hi | (simp only [settle]; norm_num at h ⊢; linarith) | (simp only [settle]; norm_num)
  · rw [div_eq_mul_inv, ← nsmul_eq_mul, ← card_range N, ← sum_const, card_range]
    refine sum_le_sum fun t _ => ?_
    rw [one_dot, one_dot]; rcases t with _ | t <;> norm_num [settle]

/-- What nearly alike versions ask of the prior. If the errors of the claims at the start differ by `D` between two versions of length `σ` in the prior and correlation `ρ`, then an honest allowance is at least `D² / (2 σ² (1 - ρ))`. -/
lemma alike_needs {P : Matrix k k ℝ} (hP : P.PosSemidef) {b σ ρ D : ℝ} {δ φ φ' : k → ℝ} (h : Within (form P) b δ) (h1 : form P φ = σ ^ 2) (h2 : form P φ' = σ ^ 2) (h3 : φ ⬝ᵥ P *ᵥ φ' = ρ * σ ^ 2) (hD : δ ⬝ᵥ φ - δ ⬝ᵥ φ' = D) : D ^ 2 ≤ b * (2 * σ ^ 2 * (1 - ρ)) := by
  have := h (φ - (1 : ℝ) • φ')
  rw [form_sub hP, h1, h2, h3, one_smul, dotProduct_sub, hD] at this
  linarith

/-- **The diagonal is too small by up to the number of features**, and no more. -/
theorem diagonal {P : Matrix k k ℝ} (hP : P.PosSemidef) (x : k → ℝ) : form P x ≤ Fintype.card k * ∑ i, P i i * x i ^ 2 := by
  have h0 : ∀ i, 0 ≤ P i i := fun i => hP.diag_nonneg
  have hc : ∀ i j, x i * P i j * x j ≤ (P i i * x i ^ 2 + P j j * x j ^ 2) / 2 := fun i j => by
    have := form_nonneg hP (Pi.single i (x i) - Pi.single j (x j))
    have e : form P (Pi.single i (x i) - Pi.single j (x j)) = P i i * x i ^ 2 + P j j * x j ^ 2 - 2 * (x i * P i j * x j) := by
      have hs : P j i = P i j := by have := congrFun (congrFun hP.1 i) j; simpa using this
      simp only [form, mulVec_sub, dotProduct_sub, sub_dotProduct, single_dotProduct, mulVec_single, Pi.smul_apply, col_apply, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]; rw [hs]; ring
    linarith
  calc form P x = ∑ i, ∑ j, x i * P i j * x j := by simp only [form, dotProduct, mulVec, mul_sum]; exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
    _ ≤ ∑ i, ∑ j, (P i i * x i ^ 2 + P j j * x j ^ 2) / 2 := sum_le_sum fun i _ => sum_le_sum fun j _ => hc i j
    _ = _ := by
      simp only [add_div, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← mul_sum, ← sum_div]; ring

/-- All ones: the diagonal gives the direction of ones a width squared `d`, the truth is `d²`. -/
lemma diagonal_tight : form (Matrix.of fun _ _ : k => (1 : ℝ)) (fun _ => 1) = Fintype.card k * ∑ i : k, (Matrix.of fun _ _ : k => (1 : ℝ)) i i * (1 : ℝ) ^ 2 := by simp [form, mulVec, dotProduct]

/-- **A diagonal precision is too small without any limit.** All evidence, `s` of it, came along `(1, 1)`. Nothing was learned about the difference of the two features, and its width squared is still 2. The diagonal of the precision is `1 + s` in both places and gives `2 / (1 + s)`. -/
theorem diagonal_precision {P : Matrix (Fin 2) (Fin 2) ℝ} {s : ℝ} (h : P * !![1 + s, s; s, 1 + s] = 1) : form P ![1, -1] = 2 ∧ ∑ i, (!![1 + s, s; s, 1 + s] i i)⁻¹ * (![1, -1] i : ℝ) ^ 2 = 2 / (1 + s) := by
  have e : !![1 + s, s; s, 1 + s] *ᵥ ![1, -1] = ![1, -1] := by ext i; fin_cases i <;> simp [mulVec, dotProduct, Fin.sum_univ_two]
  have e1 : P *ᵥ ![1, -1] = ![1, -1] := by conv_lhs => rw [← e]
                                           rw [mulVec_mulVec, h, one_mulVec]
  constructor
  · rw [form, e1]; norm_num [dotProduct, Fin.sum_univ_two]
  · simp [Fin.sum_univ_two]; ring

/-- **Forgetting a write is safe.** With `P = P₀ -` what was learned, leaving out a learned direction `u` only widens. -/
lemma forget_wider (P : Matrix k k ℝ) (u x : k → ℝ) : form P x ≤ form (P + vecMulVec u u) x := by
  have : form (P + vecMulVec u u) x = form P x + (u ⬝ᵥ x) ^ 2 := by
    simp only [form, add_mulVec, dotProduct_add, vecMulVec_mulVec, op_smul_eq_smul, dotProduct_smul, smul_eq_mul]; rw [dotProduct_comm x u]; ring
  rw [this]; linarith [sq_nonneg (u ⬝ᵥ x)]

end Bamdp.Leak
#print axioms Bamdp.Leak.within_write
#print axioms Bamdp.Leak.least_width
#print axioms Bamdp.Leak.within_iff
#print axioms Bamdp.Leak.loss_exact
#print axioms Bamdp.Leak.loss_rough
#print axioms Bamdp.Leak.start_not_enough
#print axioms Bamdp.Leak.alike_needs
#print axioms Bamdp.Leak.key_lost
#print axioms Bamdp.Leak.tried_iff
#print axioms Bamdp.Leak.key_width_floor
#print axioms Bamdp.Leak.stretch
#print axioms Bamdp.Leak.tilt
#print axioms Bamdp.Leak.forget_wider
#print axioms Bamdp.Leak.dropped
#print axioms Bamdp.Leak.stuck
#print axioms Bamdp.Leak.diagonal
#print axioms Bamdp.Leak.diagonal_precision
