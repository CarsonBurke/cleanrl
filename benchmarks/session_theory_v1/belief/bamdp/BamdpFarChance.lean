import BamdpFar

/-!
# Where the plain difference form fails under chance

* `smear`: with the key that came, luck is smeared back over the acts before it; `foretold_error`: not with the key foretold; `half`: in a steady reversible world whose keys show the pay the plain form keeps half of the worth.
* `coloured`, `gathers`, `too_sure`: noise put on each claim and not on each pay is a fit of claims to the pay to come, and what it then says of its doubt.

Bias under chance and coloured noise are known (Engel, Mannor, Meir 2005; Geist, Pietquin 2010, theorems 1 to 3); the worked sizes are ours.
What it doesn't say: nothing about acts that change; claims fitted to the pay to come are then claims of the acts that were taken.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace FarChance
open Finset

/-! ### Luck is smeared back -/

/-- A draw at `s`, then one of two ways of `n` links, each as often. The upper way pays 1 at every act, the lower one nothing. `a i`, `b i` are the claims with `i` links to go. This is what the plain difference form makes least: the squares of all errors of links. -/
def plain (n : ℕ) (s : ℝ) (a b : ℕ → ℝ) : ℝ := (0 + a n - s) ^ 2 + (0 + b n - s) ^ 2 + ∑ i ∈ range n, (1 + a i - a (i + 1)) ^ 2 + ∑ i ∈ range n, (0 + b i - b (i + 1)) ^ 2

/-- **Two ways that differ by `n` are told to differ by less than 1.** However long the ways, and however often they were gone. -/
theorem smear {n : ℕ} (hn : 0 < n) {s : ℝ} {a b : ℕ → ℝ} (ha : a 0 = 0) (hb : b 0 = 0) (least : ∀ s' a' b', a' 0 = 0 → b' 0 = 0 → plain n s a b ≤ plain n s' a' b') : a n - b n = n / (n + 1) := by
  have hn' : (0:ℝ) < n := Nat.cast_pos.2 hn
  have cs : ∀ g : ℕ → ℝ, (∑ i ∈ range n, g i) ^ 2 ≤ n * ∑ i ∈ range n, g i ^ 2 := fun g => by
    have := sum_mul_sq_le_sq_mul_sq (range n) (fun _ => (1:ℝ)) g
    simpa using this
  have low : n * plain n s a b ≥ n * (n ^ 2 / (2 * (n + 1))) + (n + 1) / 2 * (a n - b n - n / (n + 1)) ^ 2 := by
    have h1 := cs fun i => 1 + a i - a (i + 1)
    have h2 := cs fun i => 0 + b i - b (i + 1)
    have e1 : ∑ i ∈ range n, (1 + a i - a (i + 1)) = n - a n := by
      have := sum_range_sub a n
      simp only [add_sub_assoc, sum_add_distrib]; rw [ha, sub_zero] at this
      have h3 : ∑ i ∈ range n, (a i - a (i + 1)) = -a n := by rw [← this, ← sum_neg_distrib]; exact sum_congr rfl fun _ _ => by ring
      rw [h3]; simp; ring
    have e2 : ∑ i ∈ range n, (0 + b i - b (i + 1)) = -b n := by
      have := sum_range_sub b n
      rw [hb, sub_zero] at this
      rw [← this, ← sum_neg_distrib]; exact sum_congr rfl fun _ _ => by ring
    rw [e1] at h1; rw [e2] at h2
    have h4 : n * plain n s a b = n * ((a n - s) ^ 2 + (b n - s) ^ 2) + n * ∑ i ∈ range n, (1 + a i - a (i + 1)) ^ 2 + n * ∑ i ∈ range n, (0 + b i - b (i + 1)) ^ 2 := by rw [plain]; ring
    have h5 : (a n - b n) ^ 2 / 2 ≤ (a n - s) ^ 2 + (b n - s) ^ 2 := by nlinarith [sq_nonneg (a n + b n - 2 * s)]
    have h6 : (n - (a n - b n)) ^ 2 / 2 ≤ (n - a n) ^ 2 + (-b n) ^ 2 := by nlinarith [sq_nonneg (n - a n - b n)]
    have h7 : (n:ℝ) * (n ^ 2 / (2 * (n + 1))) + (n + 1) / 2 * (a n - b n - n / (n + 1)) ^ 2 = n * ((a n - b n) ^ 2 / 2) + (n - (a n - b n)) ^ 2 / 2 := by field_simp; ring
    rw [h7, h4]; nlinarith [mul_le_mul_of_nonneg_left h5 hn'.le]
  have h1 : (n:ℝ) + 1 ≠ 0 := by positivity
  have up := least (n / 2) (fun i => i * (n + 2) / (2 * (n + 1))) (fun i => i / (2 * (n + 1)) * n) (by simp) (by simp)
  have e : plain n (n / 2) (fun i => i * (n + 2) / (2 * (n + 1))) (fun i => i / (2 * (n + 1)) * n) = n ^ 2 / (2 * (n + 1)) := by
    have e1 : ∀ i : ℕ, (1 + (i:ℝ) * (n + 2) / (2 * (n + 1)) - ((i + 1 : ℕ):ℝ) * (n + 2) / (2 * (n + 1))) ^ 2 = (n / (2 * (n + 1))) ^ 2 := fun i => by push_cast; field_simp; ring
    have e2 : ∀ i : ℕ, (0 + (i:ℝ) / (2 * (n + 1)) * n - ((i + 1 : ℕ):ℝ) / (2 * (n + 1)) * n) ^ 2 = (n / (2 * (n + 1))) ^ 2 := fun i => by push_cast; field_simp; ring
    simp only [plain, e1, e2, sum_const, card_range, nsmul_eq_mul]; field_simp; ring
  rw [e] at up
  have h2 : (n + 1) / 2 * (a n - b n - n / (n + 1)) ^ 2 ≤ 0 := by nlinarith [mul_le_mul_of_nonneg_left up hn'.le]
  have h3 : (a n - b n - n / (n + 1)) ^ 2 ≤ 0 := by
    by_contra h; push Not at h
    exact absurd h2 (not_le.2 (by positivity))
  linarith [pow_eq_zero_iff (two_ne_zero) |>.1 (le_antisymm h3 (sq_nonneg _))]

/-! ### Where it comes from, and the key that is foretold -/

section Draw
variable {k O : Type*} [Fintype k] [Fintype O] {q r : O → ℝ} {x' : O → k → ℝ}

lemma spread_out (hq : ∑ o, q o = 1) (g : O → ℝ) (c : ℝ) : ∑ o, q o * (g o - c) ^ 2 = (∑ o, q o * g o - c) ^ 2 + ∑ o, q o * (g o - ∑ o, q o * g o) ^ 2 := by
  set m := ∑ o, q o * g o with hm
  have e : ∀ o, q o * (g o - c) ^ 2 = q o * (g o - m) ^ 2 + 2 * (m - c) * (q o * g o) + (c ^ 2 - m ^ 2) * q o := fun o => by ring
  simp only [e, sum_add_distrib, ← mul_sum, hq, ← hm]; ring

/-- What the state foretells of the next key. -/
def mean (q : O → ℝ) (x' : O → k → ℝ) : k → ℝ := ∑ o, q o • x' o

/-- **What the plain form is wrong by.** After an act several things may come, `o` with chance `q o`. The squared error of the difference `x - x'` that came is the square of what could be foretold, and the spread of pay *plus the claim of where it led*. The last holds `w`: the fit is paid for claiming the same wherever luck leads. -/
theorem plain_error (hq : ∑ o, q o = 1) (x w : k → ℝ) : ∑ o, q o * (r o - (x - x' o) ⬝ᵥ w) ^ 2 = (∑ o, q o * r o - (x - mean q x') ⬝ᵥ w) ^ 2 + ∑ o, q o * (r o + x' o ⬝ᵥ w - (∑ o, q o * r o + mean q x' ⬝ᵥ w)) ^ 2 := by
  have e : mean q x' ⬝ᵥ w = ∑ o, q o * (x' o ⬝ᵥ w) := by rw [mean, sum_dotProduct]; exact sum_congr rfl fun o _ => by rw [smul_dotProduct, smul_eq_mul]
  have h := spread_out hq (fun o => r o + x' o ⬝ᵥ w) (x ⬝ᵥ w)
  have e2 : ∑ o, q o * (r o + x' o ⬝ᵥ w) = ∑ o, q o * r o + mean q x' ⬝ᵥ w := by rw [e, ← sum_add_distrib]; exact sum_congr rfl fun _ _ => by ring
  rw [e2] at h
  rw [sub_dotProduct, show ∑ o, q o * r o - (x ⬝ᵥ w - mean q x' ⬝ᵥ w) = ∑ o, q o * r o + mean q x' ⬝ᵥ w - x ⬝ᵥ w by ring, ← h]
  exact sum_congr rfl fun o _ => by rw [sub_dotProduct]; ring

/-- **With the next key as foretold, not as it came, the wrong term is gone**: what is left over beside the square holds no `w`. The key is then known before the pay, as `only_rule` asks. -/
theorem foretold_error (hq : ∑ o, q o = 1) (x w : k → ℝ) : ∑ o, q o * (r o - (x - mean q x') ⬝ᵥ w) ^ 2 = (∑ o, q o * r o - (x - mean q x') ⬝ᵥ w) ^ 2 + ∑ o, q o * (r o - ∑ o, q o * r o) ^ 2 := spread_out hq r _
end Draw

/-- **The state's own foretelling of the next key gives least squares TD.** `X` are the keys lived, `X'` the next ones, `G` the best straight-line foretelling of the next key from the key, on the same record. Then weights fit the pays by the differences `X - X G` exactly if they solve `Xᵀ (r - (X - X') w) = 0`. -/
theorem foretold_lstd {T k : Type*} [Fintype T] [Fintype k] [DecidableEq k] (X X' : Matrix T k ℝ) (r : T → ℝ) (G : Matrix k k ℝ) (hG : Xᵀ * X * G = Xᵀ * X') (h1 : IsUnit (1 - G)) (w : k → ℝ) :
    (X - X * G)ᵀ *ᵥ (r - (X - X * G) *ᵥ w) = 0 ↔ Xᵀ *ᵥ (r - (X - X') *ᵥ w) = 0 := by
  have e : X - X * G = X * (1 - G) := by rw [Matrix.mul_sub, Matrix.mul_one]
  have e2 : Xᵀ *ᵥ (r - (X - X * G) *ᵥ w) = Xᵀ *ᵥ (r - (X - X') *ᵥ w) := by
    simp only [mulVec_sub, sub_mulVec, mulVec_mulVec]
    rw [← Matrix.mul_assoc, hG]
  have h2 : IsUnit (1 - G)ᵀ := by rw [isUnit_iff_isUnit_det, det_transpose, ← isUnit_iff_isUnit_det]; exact h1
  rw [← e2]
  conv_lhs => rw [show (X - X * G)ᵀ = (1 - G)ᵀ * Xᵀ by rw [e, transpose_mul], ← mulVec_mulVec]
  constructor
  · intro h
    have := congrArg ((1 - G)ᵀ⁻¹ *ᵥ ·) h
    simpa only [mulVec_mulVec, ← Matrix.mul_assoc, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 h2), Matrix.one_mul, mulVec_zero] using this
  · intro h; rw [h, mulVec_zero]

/-- **In a steady world moved by chance, the plain form claims half the present pay, whatever the length.** `S0` is the mean product of a key with itself, `S1` with the next one. If the world looks the same backwards (`S1` symmetric) and the pay is `x · g`, the least error is at `w = g / 2`. The right weights have `(S0 - S1) θ = S0 g`. -/
theorem half {k : Type*} [Fintype k] [DecidableEq k] (S0 S1 : Matrix k k ℝ) (sym : S1ᵀ = S1) (h : IsUnit (S0 - S1)) (g w : k → ℝ) (least : (S0 + S0 - S1 - S1ᵀ) *ᵥ w = (S0 - S1ᵀ) *ᵥ g) : w = (1 / 2 : ℝ) • g := by
  rw [sym, show S0 + S0 - S1 - S1 = (2:ℝ) • (S0 - S1) by rw [two_smul]; abel, smul_mulVec] at least
  have := congrArg ((S0 - S1)⁻¹ *ᵥ ·) least
  simp only [mulVec_smul, mulVec_mulVec, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 h), one_mulVec] at this
  rw [← this, smul_smul]; norm_num

/-- For one key whose next value keeps the share `ρ` of it in the mean: the claim should be `g / (1 - ρ)`, so the plain form has the share `(1 - ρ) / 2` of it. -/
theorem share {ρ g θ w : ℝ} (right : θ = g + ρ * θ) (hw : w = g / 2) : w = (1 - ρ) / 2 * θ := by
  have : g = (1 - ρ) * θ := by linarith
  rw [hw, this]; ring

/-! ### Noise on each claim -/

section Coloured
variable {k : Type*} [Fintype k] {x : ℕ → k → ℝ} {r : ℕ → ℝ} {n : ℕ}

/-- **Noise on each claim, shared by neighbours, is the pay to come fitted by itself.** If the pays are differences of claims that each carry noise `η`, and at the end nothing is claimed, then the noise of the claim at `t` is all the pay from `t` on less that claim. So the least noise is the least squared error of claims against pay to come: the next key is nowhere in it, and luck isn't smeared. -/
theorem coloured {η : ℕ → ℝ} {w : k → ℝ} (h : ∀ t < n, r t = (x t - x (t + 1)) ⬝ᵥ w + (η t - η (t + 1))) (hx : x n = 0) (hη : η n = 0) : ∀ t ≤ n, η t = ∑ s ∈ Ico t n, r s - x t ⬝ᵥ w := fun t ht => by
  have h1 : ∑ s ∈ Ico t n, r s = (x t ⬝ᵥ w + η t) - (x n ⬝ᵥ w + η n) := by
    have e : ∀ m, ∑ s ∈ range m, ((x s ⬝ᵥ w + η s) - (x (s + 1) ⬝ᵥ w + η (s + 1))) = (x 0 ⬝ᵥ w + η 0) - (x m ⬝ᵥ w + η m) := sum_range_sub' fun s => x s ⬝ᵥ w + η s
    rw [sum_congr rfl fun s hs => show r s = (x s ⬝ᵥ w + η s) - (x (s + 1) ⬝ᵥ w + η (s + 1)) by rw [h s (mem_Ico.1 hs).2, sub_dotProduct]; ring, sum_Ico_eq_sub _ ht, e, e]; ring
  rw [h1, hx, hη, zero_dotProduct]; ring

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {v : ℝ} {z : ℕ → E}

/-- **What that noise is in truth.** The news met at each act is its own and of size `v`. Then the noise of the claims at `s` and at `t`, `s ≤ t`, is `(n - t) v` in common: it grows with the length and is not each claim's own. -/
theorem gathers (size : ∀ t, inner ℝ (z t) (z t) = v) (own : ∀ s t, s ≠ t → inner ℝ (z s) (z t) = 0) {s t : ℕ} (hst : s ≤ t) (ht : t ≤ n) : inner ℝ (∑ i ∈ Ico s n, z i) (∑ i ∈ Ico t n, z i) = ((n:ℝ) - t) * v := by
  have h1 : ∀ i ∈ Ico t n, inner ℝ (∑ j ∈ Ico s n, z j) (z i) = v := fun i hi => by
    rw [sum_inner, sum_eq_single i (fun j _ hj => own j i hj) (fun h => absurd (mem_Ico.2 ⟨hst.trans (mem_Ico.1 hi).1, (mem_Ico.1 hi).2⟩) h), size]
  rw [inner_sum, sum_congr rfl h1, sum_const, Nat.card_Ico, nsmul_eq_mul, Nat.cast_sub ht]

/-- **So the doubt of that form is too sure by the length.** With noise `v` on each claim, its doubt about the claim at any `t` lived is at most `v`, though that claim rests on one run of pays whose noise is `(n - t) v`. -/
theorem too_sure [DecidableEq k] {P0 : Matrix k k ℝ} (hv : 0 < v) (hP : P0.PosDef) (size : ∀ t, inner ℝ (z t) (z t) = v) (own : ∀ s t, s ≠ t → inner ℝ (z s) (z t) = 0) {t : ℕ} (ht : t < n) :
    x t ⬝ᵥ LifeList.cov v P0 x n *ᵥ x t ≤ v ∧ inner ℝ (∑ i ∈ Ico t n, z i) (∑ i ∈ Ico t n, z i) = ((n:ℝ) - t) * v := by
  refine ⟨?_, gathers size own le_rfl ht.le⟩
  have h := Far.put_together (d := x) hv hP (x t) (fun s => if s = t then 1 else 0) n
  have e1 : ∑ s ∈ range n, (if s = t then (1:ℝ) else 0) • x s = x t := by simp [ht]
  have e2 : ∑ s ∈ range n, (if s = t then (1:ℝ) else 0) ^ 2 = 1 := by simp [ht]
  rw [e1, e2] at h; simpa using h
end Coloured

end FarChance
end Bamdp

#print axioms Bamdp.FarChance.smear
#print axioms Bamdp.FarChance.plain_error
#print axioms Bamdp.FarChance.foretold_error
#print axioms Bamdp.FarChance.foretold_lstd
#print axioms Bamdp.FarChance.half
#print axioms Bamdp.FarChance.share
#print axioms Bamdp.FarChance.coloured
#print axioms Bamdp.FarChance.gathers
#print axioms Bamdp.FarChance.too_sure
