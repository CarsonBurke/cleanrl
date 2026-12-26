import BamdpReading
import Mathlib.MeasureTheory.Function.L2Space

/-!
# The only write that keeps a belief right

A memory of `k` numbers answers a key `x` with `x · M`. It takes a stream of keys, overlapping as they may, and at each the true value there with noise of size `v`. It erases its error along the key and writes along some direction `g t`. Chance numbers are vectors, `⟪X, Y⟫` the mean of `X Y`; so "can't be foreseen" means: has nothing to do with the errors made before, in the sense of straight lines. For normal noise and prior that is the full sense (by hand).

* `only_rule`: at no time and for no key can the next write be foreseen from the error just made, **exactly if** every `g t` is `P φ / (v + φ·P φ)`: erase along the key, write along the doubt at the key. `P` is the doubt, carried on by the same erase (`doubt_step`).
* `all_unforeseen`: then nothing can be foreseen from any earlier error either.
* `plain`: to write along the key itself is this rule only if there is no noise and the doubt at the key leans on no other key. Keys that overlap make it lean after the first write.
* `corrects`: one stream mends itself. The part of the errors that one who knew the right weights would have foreseen has, in squares summed over `n` steps, a mean between `v G` and `X / log (1 + X / v) · G`, `G` the log of how much the doubt shrank. For a stream in `p` directions `G` is about `p log n` (`BamdpReading.gain_few`), so the root mean square falls like `√(p log n / n)`. Keys that never overlap keep the doubt at each as it was: no fall.
* `noise_exists`: the premises can be met.

What it does not say.
* The keys are given before the life. For normal noise the rule stays right with keys chosen by what was seen (`BamdpPath`); not shown here.
* The true weights are fixed, and values are shown with noise that has nothing to do with the key. For claims of worth, where the value is pay plus the next claim, the right weights for that target must exist, and the next key carries the noise of the outcome: then this is right only in a world without chance (by hand).
* Not new: this is recursive least squares, the Kalman filter and its white innovations.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace WriteRule
open Finset LifeList

/-! ### One write -/

section One
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P : Matrix k k ℝ} {φ : k → ℝ}

/-- **When erasing and writing along the key itself is right**: only without noise, and only if doubt at the key doesn't lean on doubt at any other. With keys that overlap that fails after the first write. -/
theorem plain (hv : 0 ≤ v) (hs : 0 < Belief.spread v P φ) (h1 : φ ⬝ᵥ φ = 1) : Belief.gain v P φ = φ ↔ v = 0 ∧ P *ᵥ φ = (φ ⬝ᵥ P *ᵥ φ) • φ := by
  constructor
  · intro h
    have h2 : P *ᵥ φ = Belief.spread v P φ • φ := by
      have h3 := congrArg (Belief.spread v P φ • ·) h
      simpa only [Belief.gain, smul_smul, mul_inv_cancel₀ hs.ne', one_smul] using h3
    have h3 : φ ⬝ᵥ P *ᵥ φ = Belief.spread v P φ := by rw [h2, dotProduct_smul, h1, smul_eq_mul, mul_one]
    refine ⟨by unfold Belief.spread at h3; linarith, by rw [h3]; exact h2⟩
  · rintro ⟨rfl, h⟩
    have h3 : Belief.spread 0 P φ = φ ⬝ᵥ P *ᵥ φ := zero_add _
    rw [Belief.gain, h, smul_smul, h3, inv_mul_cancel₀ (h3 ▸ hs.ne'), one_smul]
end One

/-! ### A stream of writes -/

section Stream
variable {k E : Type*} [Fintype k] [DecidableEq k] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- What the errors `D` of a memory, one for each of its rows, make of a question `x`. Chance numbers are vectors, and `⟪X, Y⟫` is the mean of `X Y`. -/
def ask (x : k → ℝ) (D : k → E) : E := ∑ i, x i • D i

/-- What is still wrong with the memory after `t` writes. At time `t` the key is `φ t`, what is seen is the truth there plus noise `z t`. The error of what was believed is erased along the key, and written along `g t`. -/
def wrong (φ g : ℕ → k → ℝ) (z : ℕ → E) (D : k → E) : ℕ → k → E
  | 0 => D
  | t + 1 => fun i => wrong φ g z D t i - g t i • (ask (φ t) (wrong φ g z D t) + z t)

/-- The error of what was believed at time `t`: what is written. -/
def miss (φ g : ℕ → k → ℝ) (z : ℕ → E) (D : k → E) (t : ℕ) : E := ask (φ t) (wrong φ g z D t) + z t

local notation "⟪" x ", " y "⟫" => inner ℝ x y

/-- Doubt about `D`: the mean products of its rows. -/
def Doubt (P : Matrix k k ℝ) (D : k → E) : Prop := ∀ i j, ⟪D i, D j⟫ = P i j

lemma ask_inner (x : k → ℝ) (D : k → E) (y : E) : ⟪y, ask x D⟫ = ∑ i, x i * ⟪y, D i⟫ := by
  rw [ask, inner_sum]; exact sum_congr rfl fun i _ => by rw [real_inner_smul_right]

lemma doubt_ask {P : Matrix k k ℝ} {D : k → E} (h : Doubt P D) (x : k → ℝ) (i : k) : ⟪ask x D, D i⟫ = (P *ᵥ x) i := by
  rw [real_inner_comm, ask_inner, mulVec, dotProduct]; exact sum_congr rfl fun j _ => by rw [h, mul_comm]

lemma doubt_sq {P : Matrix k k ℝ} {D : k → E} (h : Doubt P D) (x : k → ℝ) : ⟪ask x D, ask x D⟫ = x ⬝ᵥ P *ᵥ x := by
  rw [ask_inner, dotProduct]; exact sum_congr rfl fun i _ => by rw [doubt_ask h]

/-- Noise: of size `v`, each its own, and nothing to do with what is wrong at the start. -/
structure Noise (v : ℝ) (z : ℕ → E) (D : k → E) : Prop where
  size : ∀ t, ⟪z t, z t⟫ = v
  own : ∀ s t, s ≠ t → ⟪z s, z t⟫ = 0
  apart : ∀ t i, ⟪z t, D i⟫ = 0

variable {v : ℝ} {P0 : Matrix k k ℝ} {φ g : ℕ → k → ℝ} {z : ℕ → E} {D : k → E}

lemma noise_later (hz : Noise v z D) : ∀ (t s : ℕ), t ≤ s → ∀ i, ⟪z s, wrong φ g z D t i⟫ = 0
  | 0, s, _, i => hz.apart s i
  | t + 1, s, h, i => by
    have h1 := noise_later hz t s (Nat.le_of_succ_le h)
    rw [wrong, inner_sub_right, h1, real_inner_smul_right, inner_add_right, ask_inner, sum_eq_zero fun j _ => by rw [h1, mul_zero], hz.own s t (by omega)]; ring

/-- One write from right doubt: the error made is told apart from what stays wrong only by the right direction. -/
lemma one_write {P : Matrix k k ℝ} (hz : Noise v z D) (t : ℕ) (hP : Doubt P (wrong φ g z D t)) :
    ⟪miss φ g z D t, miss φ g z D t⟫ = Belief.spread v P (φ t) ∧ ∀ i, ⟪miss φ g z D t, wrong φ g z D (t + 1) i⟫ = (P *ᵥ φ t) i - g t i * Belief.spread v P (φ t) := by
  have h0 := noise_later (φ := φ) (g := g) hz t t le_rfl
  have h1 : ⟪z t, ask (φ t) (wrong φ g z D t)⟫ = 0 := by rw [ask_inner]; exact sum_eq_zero fun j _ => by rw [h0, mul_zero]
  have h2 : ⟪miss φ g z D t, miss φ g z D t⟫ = Belief.spread v P (φ t) := by
    rw [miss, inner_add_left, inner_add_right, inner_add_right, doubt_sq hP, h1, real_inner_comm, h1, hz.size, Belief.spread]; ring
  refine ⟨h2, fun i => ?_⟩
  have h3 : wrong φ g z D (t + 1) i = wrong φ g z D t i - g t i • miss φ g z D t := rfl
  rw [h3, inner_sub_right, real_inner_smul_right, h2]
  congr 1
  rw [miss, inner_add_left, doubt_ask hP, h0, add_zero]

/-- Writing along the doubt at the key takes the doubt on by `stepP`. -/
lemma doubt_step {P : Matrix k k ℝ} (hs : Belief.spread v P (φ t) ≠ 0) (hz : Noise v z D) (hP : Doubt P (wrong φ g z D t)) (hg : g t = Belief.gain v P (φ t)) : Doubt (Belief.stepP v (φ t) P) (wrong φ g z D (t + 1)) := fun i j => by
  obtain ⟨_, h2⟩ := one_write (φ := φ) (g := g) hz t hP
  have h3 : ∀ i, wrong φ g z D (t + 1) i = wrong φ g z D t i - g t i • miss φ g z D t := fun _ => rfl
  have hgi : ∀ i, g t i * Belief.spread v P (φ t) = (P *ᵥ φ t) i := fun i => by rw [hg, Belief.gain, Pi.smul_apply, smul_eq_mul]; field_simp
  have h4 : ⟪miss φ g z D t, wrong φ g z D (t + 1) j⟫ = 0 := by rw [h2, hgi, sub_self]
  have h5 : ⟪wrong φ g z D t i, miss φ g z D t⟫ = (P *ᵥ φ t) i := by
    rw [real_inner_comm, miss, inner_add_left, doubt_ask hP, noise_later hz t t le_rfl, add_zero]
  have sym : ∀ i j, P i j = P j i := fun i j => by rw [← hP, ← hP, real_inner_comm]
  rw [h3 i, inner_sub_left, real_inner_smul_left, h4, mul_zero, sub_zero, h3 j, inner_sub_right, real_inner_smul_right, hP, h5]
  have h6 : (vecMulVec (Belief.gain v P (φ t)) (φ t) * P) i j = g t i * (P *ᵥ φ t) j := by
    rw [vecMulVec_mul, vecMulVec_apply, hg, vecMul, mulVec, dotProduct, dotProduct]
    congr 1; exact sum_congr rfl fun l _ => by rw [sym l j, mul_comm]
  have h7 : g t j * (P *ᵥ φ t) i = g t i * (P *ᵥ φ t) j := by rw [← hgi i, ← hgi j]; ring
  rw [Belief.stepP, Belief.kda, Matrix.add_apply, Matrix.sub_mul, Matrix.one_mul, Matrix.sub_apply, h6, vecMulVec_apply, Pi.zero_apply, mul_zero, add_zero, h7]

/-- **The only rule that keeps a belief right.** A memory over `k` numbers takes a stream of keys, overlapping as they may, and of values with noise. At each it erases its error along the key and writes along some `g t`. No later write, at whatever key, can be foreseen from the error just made, at any time up to `n`, exactly if every `g t` is the doubt at the key over its size, `P φ / (v + φ·P φ)`, with `P` carried on by the same rule. -/
theorem only_rule (hv : 0 < v) (hP : P0.PosDef) (hD : Doubt P0 D) (hz : Noise v z D) (n : ℕ) :
    (∀ t < n, ∀ x, ⟪miss φ g z D t, ask x (wrong φ g z D (t + 1))⟫ = 0) ↔ ∀ t < n, g t = Belief.gain v (cov v P0 φ t) (φ t) := by
  have one : ∀ t, Doubt (cov v P0 φ t) (wrong φ g z D t) → ((∀ x, ⟪miss φ g z D t, ask x (wrong φ g z D (t + 1))⟫ = 0) ↔ g t = Belief.gain v (cov v P0 φ t) (φ t)) := fun t h => by
    have hs := (Belief.spread_pos (φ := φ t) hv (cov_pos (φ := φ) hv hP t)).ne'
    have h2 := (one_write (φ := φ) (g := g) hz t h).2
    constructor
    · intro H
      funext i
      have h3 := H (Pi.single i 1)
      rw [ask_inner, Finset.sum_eq_single i (fun j _ hj => by rw [Pi.single_eq_of_ne hj, zero_mul]) (fun hi => absurd (mem_univ i) hi), Pi.single_eq_same, one_mul, h2] at h3
      rw [Belief.gain, Pi.smul_apply, smul_eq_mul]; field_simp; linarith
    · intro H x
      rw [ask_inner]
      refine sum_eq_zero fun i _ => ?_
      rw [h2, H, Belief.gain, Pi.smul_apply, smul_eq_mul]; field_simp; ring
  have carry : ∀ t, (∀ s < t, g s = Belief.gain v (cov v P0 φ s) (φ s)) → Doubt (cov v P0 φ t) (wrong φ g z D t) := fun t => by
    induction t with
    | zero => exact fun _ => hD
    | succ t ih => exact fun H => doubt_step (Belief.spread_pos hv (cov_pos hv hP t)).ne' hz (ih fun s hs => H s (hs.trans t.lt_succ_self)) (H t t.lt_succ_self)
  constructor
  · intro H t ht
    induction t using Nat.strong_induction_on with
    | _ t ih => exact (one t (carry t fun s hs => ih s hs (hs.trans ht))).1 (H t ht)
  · intro H t ht
    exact (one t (carry t fun s hs => H s (hs.trans ht))).2 (H t ht)

/-- And then nothing can be foreseen from any error made before, however long ago. -/
theorem all_unforeseen (hv : 0 < v) (hP : P0.PosDef) (hD : Doubt P0 D) (hz : Noise v z D) (hg : ∀ t, g t = Belief.gain v (cov v P0 φ t) (φ t)) (x : k → ℝ) (s : ℕ) : ∀ t, s < t → ⟪miss φ g z D s, ask x (wrong φ g z D t)⟫ = 0 := by
  have key : ∀ t, s < t → ∀ i, ⟪miss φ g z D s, wrong φ g z D t i⟫ = 0 := fun t => by
    induction t with
    | zero => exact fun h => absurd h (Nat.not_lt_zero _)
    | succ t ih =>
      intro h i
      rcases Nat.lt_succ_iff_lt_or_eq.1 h with h | rfl
      · have h1 : ⟪miss φ g z D s, miss φ g z D t⟫ = 0 := by
          have e1 : miss φ g z D t = ask (φ t) (wrong φ g z D t) + z t := rfl
          have e2 : miss φ g z D s = ask (φ s) (wrong φ g z D s) + z s := rfl
          rw [e1, inner_add_right, ask_inner, sum_eq_zero fun j _ => by rw [ih h, mul_zero], zero_add, real_inner_comm, e2, inner_add_right, ask_inner, sum_eq_zero fun j _ => by rw [noise_later hz s t h.le, mul_zero], hz.own t s h.ne', add_zero]
        have h2 : wrong φ g z D (t + 1) i = wrong φ g z D t i - g t i • miss φ g z D t := rfl
        rw [h2, inner_sub_right, real_inner_smul_right, h1, ih h, mul_zero, sub_zero]
      · have h3 := (only_rule (g := g) hv hP hD hz (s + 1)).2 (fun t _ => hg t) s s.lt_succ_self (Pi.single i 1)
        rwa [ask_inner, Finset.sum_eq_single i (fun j _ hj => by rw [Pi.single_eq_of_ne hj, zero_mul]) (fun hi => absurd (mem_univ i) hi), Pi.single_eq_same, one_mul] at h3
  exact fun t h => by rw [ask_inner]; exact sum_eq_zero fun i _ => by rw [key t h, mul_zero]

/-- **How much one stream corrects itself.** `u t`: the mean square of the part of the error at time `t` that one who knew the right weights would have foreseen. By the right rule, over `n` steps, it is worth at least `v` and at most `X / log (1 + X / v)` for every nat (times two) by which the stream has shrunk the doubt; `X` is the most doubt there is at a key. -/
theorem corrects {X : ℝ} (hv : 0 < v) (hX : 0 < X) (hP : P0.PosDef) (hD : Doubt P0 D) (hz : Noise v z D) (hg : ∀ t, g t = Belief.gain v (cov v P0 φ t) (φ t)) (hx : ∀ t, φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t ≤ X) (n : ℕ) :
    let u := fun t => ⟪ask (φ t) (wrong φ g z D t), ask (φ t) (wrong φ g z D t)⟫
    let G := Real.log P0.det - Real.log (cov v P0 φ n).det
    v * G ≤ ∑ t ∈ range n, u t ∧ ∑ t ∈ range n, u t ≤ X / Real.log (1 + X / v) * G := by
  intro u G
  have carry : ∀ t, Doubt (cov v P0 φ t) (wrong φ g z D t) := fun t => by
    induction t with
    | zero => exact hD
    | succ t ih => exact doubt_step (Belief.spread_pos hv (cov_pos hv hP t)).ne' hz ih (hg t)
  have hu : ∀ t, u t = φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t := fun t => doubt_sq (carry t) _
  have h0 : ∀ t, 0 ≤ φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t := fun t => Gaussian.form_nonneg (cov_pos hv hP t) _
  have hl : 0 < Real.log (1 + X / v) := Real.log_pos (by linarith [div_pos hX hv])
  have hG : G = ∑ t ∈ range n, Real.log (1 + φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t / v) := (bits hv hP n).symm
  rw [hG, mul_sum, mul_sum]
  refine ⟨sum_le_sum fun t _ => ?_, sum_le_sum fun t _ => ?_⟩
  · rw [hu]
    have := Real.log_le_sub_one_of_pos (show 0 < 1 + φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t / v by linarith [div_nonneg (h0 t) hv.le])
    calc _ ≤ v * (φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t / v) := mul_le_mul_of_nonneg_left (by linarith) hv.le
      _ = _ := by field_simp
  · rw [hu]
    set y := φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t
    have c := strictConcaveOn_log_Ioi.concaveOn.2 (Set.mem_Ioi.2 one_pos) (Set.mem_Ioi.2 (show (0:ℝ) < 1 + X / v by linarith [div_pos hX hv])) (sub_nonneg.2 ((div_le_one hX).2 (hx t))) (div_nonneg (h0 t) hX.le) (by ring)
    simp only [smul_eq_mul, Real.log_one, mul_zero, zero_add] at c
    have e : (1 - y / X) * 1 + y / X * (1 + X / v) = 1 + y / v := by
      have : y / X * (X / v) = y / v := by field_simp
      linear_combination this
    rw [e] at c
    have e2 : ∀ l : ℝ, l ≠ 0 → y = X / l * (y / X * l) := fun l hl => by field_simp
    calc y = X / Real.log (1 + X / v) * (y / X * Real.log (1 + X / v)) := e2 _ hl.ne'
      _ ≤ _ := mul_le_mul_of_nonneg_left c (div_pos hX hl).le

end Stream

open MeasureTheory in
/-- The premises can be met: such chance numbers exist. -/
theorem noise_exists {k : Type} [Fintype k] [DecidableEq k] {v : ℝ} (hv : 0 ≤ v) : ∃ (Ω : Type) (_ : MeasurableSpace Ω) (μ : Measure Ω) (z : ℕ → Lp ℝ 2 μ) (D : k → Lp ℝ 2 μ), Doubt (1 : Matrix k k ℝ) D ∧ Noise v z D := by
  let _ : MeasurableSpace (k ⊕ ℕ) := ⊤
  let μ : Measure (k ⊕ ℕ) := Measure.count
  have hf : ∀ a : k ⊕ ℕ, μ {a} ≠ ⊤ := fun a => by simp [μ, Measure.count_singleton]
  let e : k ⊕ ℕ → ℝ → Lp ℝ 2 μ := fun a x => indicatorConstLp 2 (MeasurableSet.singleton a) (hf a) x
  have i : ∀ (a b : k ⊕ ℕ) (x y : ℝ), inner ℝ (e a x) (e b y) = if a = b then x * y else 0 := fun a b x y => by
    simp only [e]
    rw [L2.inner_indicatorConstLp_indicatorConstLp (.singleton a) (.singleton b) (hf a) (hf b)]
    by_cases h : a = b
    · subst h; simp [μ, Measure.real, mul_comm]
    · simp [h, Set.singleton_inter_eq_empty.2 (show a ∉ ({b} : Set _) from h)]
  exact ⟨k ⊕ ℕ, ⊤, μ, fun t => e (.inr t) √v, fun j => e (.inl j) 1, fun a b => (i _ _ _ _).trans (by simp [Matrix.one_apply]), fun t => (i _ _ _ _).trans (by simp [Real.mul_self_sqrt hv]), fun s t h => (i _ _ _ _).trans (by simp [h]), fun t j => (i _ _ _ _).trans (by simp)⟩
end WriteRule
end Bamdp

#print axioms Bamdp.WriteRule.plain
#print axioms Bamdp.WriteRule.one_write
#print axioms Bamdp.WriteRule.doubt_step
#print axioms Bamdp.WriteRule.only_rule
#print axioms Bamdp.WriteRule.all_unforeseen
#print axioms Bamdp.WriteRule.corrects
#print axioms Bamdp.WriteRule.noise_exists
