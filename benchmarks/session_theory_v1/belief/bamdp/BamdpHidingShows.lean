import BamdpReached

/-!
# What hides now shows then

`BamdpReached` counts one look a block, and use that answers strongly can hide a way at any one moment. But it can do so only by acts, and acts are seen too. Here all looks of a block count.

* `looks`: on EVERY path, `N` looks at most 1 long take off the doubt about `x` at least the sum of `(φ ⬝ y)² / (1 + N X)`, `y = R⁻¹ x`, `X` what was left to learn at the start. No mean and no spread is needed: whatever goes along `y` teaches.
* `block`: so if every way shows at least `e` in the mean, summed over the block, `X` falls in the mean by `(e / D) X² / (1 + N X)`.
* `unrolled`: in a body `A s + B a + c` what a way `(P, Q)` of state and act shows at turn `j` is a sum over the acts so far, act `i` coming in by `bears j i`, and a part no act changes.
* `shows`: weigh the looks of a block by any `q`, and let `L` be the last act that bears on the weighed sum, by `h`. Use can answer all earlier draws there but not the one at `L`. So the looks along `(P, Q)`, squared and summed over the block, are in the mean at least `u |h|² / ∑ q²`. How strongly use answers doesn't come in.

**Reading.** With `q` the coefficients by which `A` cancels itself (its characteristic polynomial) a state's own course drops out of the weighed sum, and acts of some `D` turns are left (by hand). Every way that acts can move then has such an `L` with `h ≠ 0`, and shows itself at a rate set by the body and `u` alone, WHATEVER use is, once in so many turns. Hiding a way from one look is paid in the others.

## Limits

* One way at a time. `block` asks for one `e` for all ways, and `|h|²` is as small as one likes for ways near those where the last act drops out. With ONE act a floor for all ways can be had by hand, in which the spread `m` of use comes in only as `(u / m)` to the power `k / N`, `k` the size of the state, `N` the turns: a factor `e` once `N ≥ k log (m / u)`. With SEVERAL acts there is none free of `m`: in `s' = .9 s + a₁` use `a₁ = - .9 s`, `a₂ = - s / ε` keeps the way `s + ε a₂` at about `ε² u` for ever. `BamdpReached` holds there, with `m` in it.
* `fresh` is asked for: whatever sum of earlier acts stands beside it, the act at `L` has mean square at least `u |y|²` along `y`. It holds for a departure drawn apart from all before it (by hand).
* The next state linear in state and act, `φ` at most 1 long, normal noise 1, no word on what departures cost.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace HidingShows
open ShapeConvex Drawn LessToLearn CheapForecast

variable {d : Type*} [Fintype d] [DecidableEq d]

lemma many_pos {ι : Type*} (F : Finset ι) (φ : ι → d → ℝ) : (∑ s ∈ F, one (φ s)).PosSemidef := posSemidef_sum _ fun _ _ => one_pos _

/-- **What a run of looks takes off**, on every path: all of `(φ ⬝ y)²`, about its mean or not. -/
theorem looks {ι : Type*} {R : Matrix d d ℝ} (hR : R.PosDef) (F : Finset ι) {φ : ι → d → ℝ} (short : ∀ s ∈ F, φ s ⬝ᵥ φ s ≤ 1) (x : d → ℝ) :
    doubt (R + ∑ s ∈ F, one (φ s)) x ≤ doubt R x - (∑ s ∈ F, (φ s ⬝ᵥ R⁻¹ *ᵥ x) ^ 2) / (1 + #F * total R) := by
  have hS : (R + ∑ s ∈ F, one (φ s)).PosDef := hR.add_posSemidef (many_pos F φ)
  have X0 : 0 ≤ total R := AnyLife.total_nonneg hR
  set y := R⁻¹ *ᵥ x with hy
  set E := ∑ s ∈ F, (φ s ⬝ᵥ y) ^ 2 with hE
  have E0 : 0 ≤ E := sum_nonneg fun _ _ => sq_nonneg _
  set N := 1 + #F * total R with hN
  have N0 : 0 < N := by positivity
  set l := N⁻¹ with hl
  have l0 : 0 < l := inv_pos.2 N0
  set z := (R + ∑ s ∈ F, one (φ s))⁻¹ *ᵥ x with hz
  set q := ∑ s ∈ F, (l * (φ s ⬝ᵥ y)) • φ s with hq
  have h1 := below hR (x - q) z
  have form : z ⬝ᵥ (R + ∑ s ∈ F, one (φ s)) *ᵥ z = z ⬝ᵥ R *ᵥ z + ∑ s ∈ F, (φ s ⬝ᵥ z) ^ 2 := by
    rw [add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum]; simp only [one_form]
  have qz : ∀ v, q ⬝ᵥ v = ∑ s ∈ F, l * (φ s ⬝ᵥ y) * (φ s ⬝ᵥ v) := fun v => by
    rw [hq, sum_dotProduct]; simp only [smul_dotProduct, smul_eq_mul]
  have e1 : doubt R (x - q) = doubt R x - 2 * (q ⬝ᵥ y) + doubt R q := by
    have c := sym hR.inv x q
    unfold doubt
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, c]; ring
  have e2 : q ⬝ᵥ y = l * E := by rw [qz, hE, mul_sum]; exact sum_congr rfl fun _ _ => by ring
  have e3 : doubt R q ≤ #F * (l ^ 2 * E) * total R := by
    refine (FastThenSlow.no_more hR q).trans (mul_le_mul_of_nonneg_right ?_ X0)
    have each : ∀ i, q i * q i ≤ (∑ s ∈ F, (l * (φ s ⬝ᵥ y)) ^ 2) * ∑ s ∈ F, φ s i ^ 2 := fun i => by
      have h := sum_mul_sq_le_sq_mul_sq F (fun s => l * (φ s ⬝ᵥ y)) fun s => φ s i
      have : q i = ∑ s ∈ F, l * (φ s ⬝ᵥ y) * φ s i := by rw [hq, Finset.sum_apply]; rfl
      rw [this, ← pow_two]; exact h
    have e : ∑ s ∈ F, (l * (φ s ⬝ᵥ y)) ^ 2 = l ^ 2 * E := by rw [hE, mul_sum]; exact sum_congr rfl fun _ _ => by ring
    have b : ∑ i, ∑ s ∈ F, φ s i ^ 2 ≤ #F := by
      rw [sum_comm]
      calc _ ≤ ∑ _s ∈ F, (1 : ℝ) := sum_le_sum fun s hs => by simpa only [dotProduct, pow_two] using short s hs
        _ = _ := by simp
    calc q ⬝ᵥ q ≤ ∑ i, (l ^ 2 * E) * ∑ s ∈ F, φ s i ^ 2 := sum_le_sum fun i _ => by simpa only [e] using each i
      _ = (l ^ 2 * E) * ∑ i, ∑ s ∈ F, φ s i ^ 2 := (mul_sum _ _ _).symm
      _ ≤ (l ^ 2 * E) * #F := mul_le_mul_of_nonneg_left b (by positivity)
      _ = _ := by ring
  have h2 : 2 * (q ⬝ᵥ z) - ∑ s ∈ F, (φ s ⬝ᵥ z) ^ 2 ≤ l ^ 2 * E := by
    rw [qz, hE, mul_sum, mul_sum, ← sum_sub_distrib]
    exact sum_le_sum fun s _ => by nlinarith [sq_nonneg (l * (φ s ⬝ᵥ y) - φ s ⬝ᵥ z)]
  rw [← reached hS]
  change 2 * (x ⬝ᵥ z) - z ⬝ᵥ (R + ∑ s ∈ F, one (φ s)) *ᵥ z ≤ _
  rw [form]
  rw [sub_dotProduct, e1, e2] at h1
  have e4 : l ^ 2 * E + #F * (l ^ 2 * E) * total R = l * E := by
    have : l * N = 1 := inv_mul_cancel₀ N0.ne'
    calc _ = l * (l * N) * E := by rw [hN]; ring
      _ = _ := by rw [this, mul_one]
  have e5 : E / N = l * E := by rw [hl]; field_simp
  rw [e5]
  linarith

/-- **A block of looks**: `e` is how much every way shows in it, in the mean, summed over its turns. -/
theorem block [Nonempty d] {Ω : Type*} [Fintype Ω] {r : Ω → ℝ} (r0 : ∀ o, 0 ≤ r o) (r1 : ∑ o, r o = 1) {R : Matrix d d ℝ} (hR : R.PosDef) {N : ℕ} {φ : Ω → ℕ → d → ℝ} (short : ∀ o, ∀ j < N, φ o j ⬝ᵥ φ o j ≤ 1) {e : ℝ} (e0 : 0 ≤ e) (seen : ∀ y, e * (y ⬝ᵥ y) ≤ ∑ j ∈ range N, ∑ o, r o * (φ o j ⬝ᵥ y) ^ 2) :
    ∑ o, r o * total (R + ∑ j ∈ range N, one (φ o j)) ≤ total R - e / Fintype.card d * (total R ^ 2 / (1 + N * total R)) := by
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have X0 : 0 ≤ total R := AnyLife.total_nonneg hR
  have c0 : 0 < 1 + N * total R := by positivity
  have each : ∀ i, ∑ o, r o * doubt (R + ∑ j ∈ range N, one (φ o j)) (Pi.single i 1) ≤ doubt R (Pi.single i 1) - e * doubt R (Pi.single i 1) ^ 2 / (1 + N * total R) := fun i => by
    set y := R⁻¹ *ᵥ (Pi.single i 1 : d → ℝ) with hy
    have h := sum_le_sum fun o (_ : o ∈ (univ : Finset Ω)) => mul_le_mul_of_nonneg_left (looks hR (range N) (fun j hj => short o j (mem_range.1 hj)) (Pi.single i 1)) (r0 o)
    simp only [card_range, ← hy] at h
    refine h.trans ?_
    have e1 : ∀ o, r o * (doubt R (Pi.single i 1) - (∑ j ∈ range N, (φ o j ⬝ᵥ y) ^ 2) / (1 + N * total R)) = r o * doubt R (Pi.single i 1) - (∑ j ∈ range N, r o * (φ o j ⬝ᵥ y) ^ 2) / (1 + N * total R) := fun o => by rw [← mul_sum]; ring
    rw [sum_congr rfl fun o _ => e1 o, sum_sub_distrib, ← sum_mul, r1, one_mul, ← sum_div, sum_comm]
    refine sub_le_sub_left (div_le_div_of_nonneg_right (le_trans (mul_le_mul_of_nonneg_left ?_ e0) (seen y)) c0.le) _
    have e2 : doubt R (Pi.single i 1) = y i := by unfold doubt; simp [hy]
    rw [e2, dotProduct, pow_two]
    exact single_le_sum (f := fun j => y j * y j) (fun j _ => mul_self_nonneg _) (mem_univ i)
  have e : ∑ o, r o * total (R + ∑ j ∈ range N, one (φ o j)) = ∑ i, ∑ o, r o * doubt (R + ∑ j ∈ range N, one (φ o j)) (Pi.single i 1) := by
    simp only [total, mul_sum]; exact sum_comm
  rw [e]
  refine (sum_le_sum fun i _ => each i).trans ?_
  rw [sum_sub_distrib]
  refine sub_le_sub_left ?_ _
  have cs := sum_mul_sq_le_sq_mul_sq (univ : Finset d) (fun _ => (1 : ℝ)) fun i => doubt R (Pi.single i 1)
  simp only [one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one] at cs
  change total R ^ 2 ≤ _ at cs
  rw [← sum_div, ← mul_sum, div_mul_div_comm, div_le_div_iff₀ (by positivity) c0]
  have := mul_le_mul_of_nonneg_left cs (mul_nonneg e0 c0.le)
  linarith

/-! ## What hides now shows then -/

open Reached

variable {k n : Type*} [Fintype k] [DecidableEq k] [Fintype n] [DecidableEq n]
variable (A : Matrix k k ℝ) (B : Matrix k n ℝ) (c : ℕ → k → ℝ) (s₀ : k → ℝ)

/-- The body, from `s₀`, under acts `a`. -/
def goes (a : ℕ → n → ℝ) : ℕ → k → ℝ
  | 0 => s₀
  | j + 1 => A *ᵥ goes a j + B *ᵥ a j + c j

/-- How the act of turn `i` bears on way `P` at turn `j`. -/
def bears (P : k → ℝ) (Q : n → ℝ) : ℕ → ℕ → n → ℝ
  | 0, i => if i = 0 then Q else 0
  | j + 1, i => if i = j + 1 then Q else if i ≤ j then bears (Aᵀ *ᵥ P) (Bᵀ *ᵥ P) j i else 0

lemma move {q : Type*} [Fintype q] (M : Matrix k q ℝ) (v : q → ℝ) (P : k → ℝ) : (M *ᵥ v) ⬝ᵥ P = v ⬝ᵥ Mᵀ *ᵥ P := by
  rw [mulVec_transpose, dotProduct_comm, dotProduct_mulVec, dotProduct_comm]

/-- What a way of state and act shows is a sum over acts, and what no act changes. -/
lemma unrolled (a : ℕ → n → ℝ) : ∀ j P Q, goes A B c s₀ a j ⬝ᵥ P + a j ⬝ᵥ Q = ∑ i ∈ range (j + 1), a i ⬝ᵥ bears A B P Q j i + goes A B c s₀ 0 j ⬝ᵥ P
  | 0, P, Q => by simp [goes, bears]; ring
  | j + 1, P, Q => by
    have ih := unrolled a j (Aᵀ *ᵥ P) (Bᵀ *ᵥ P)
    have e1 : goes A B c s₀ a (j + 1) ⬝ᵥ P = goes A B c s₀ a j ⬝ᵥ Aᵀ *ᵥ P + a j ⬝ᵥ Bᵀ *ᵥ P + c j ⬝ᵥ P := by
      rw [goes, add_dotProduct, add_dotProduct, move, move]
    have e2 : goes A B c s₀ 0 (j + 1) ⬝ᵥ P = goes A B c s₀ 0 j ⬝ᵥ Aᵀ *ᵥ P + c j ⬝ᵥ P := by
      rw [goes, add_dotProduct, add_dotProduct, move]; simp
    rw [sum_range_succ, e1, e2, ih]
    have e3 : ∑ i ∈ range (j + 1), a i ⬝ᵥ bears A B P Q (j + 1) i = ∑ i ∈ range (j + 1), a i ⬝ᵥ bears A B (Aᵀ *ᵥ P) (Bᵀ *ᵥ P) j i := sum_congr rfl fun i hi => by
      have := mem_range.1 hi
      simp only [bears]; rw [ite_eq_right (by omega), ite_eq_left (by omega)]
    have e4 : bears A B P Q (j + 1) (j + 1) = Q := by simp [bears]
    rw [e3, e4]; ring

variable {Ω : Type*} [Fintype Ω]

/-- **What hides now shows then.** `h i = ∑ q j • bears j i` is what act `i` does to the sum of looks weighed by `q`. Where `L` is the last act that bears on it, the draw at `L` can't be answered in time. -/
theorem shows {r : Ω → ℝ} (r0 : ∀ o, 0 ≤ r o) {a : Ω → ℕ → n → ℝ} (P : k → ℝ) (Q : n → ℝ) {N L : ℕ} (hL : L < N) (q : ℕ → ℝ)
    (last : ∀ i, L < i → i < N → ∑ j ∈ range N, q j • (if i ≤ j then bears A B P Q j i else 0) = 0) {u : ℝ}
    (fresh : ∀ (f : Ω → ℝ) (y : n → ℝ), (∃ x : ℝ, ∃ v : ℕ → n → ℝ, ∀ o, f o = x + ∑ i ∈ range L, a o i ⬝ᵥ v i) → u * (y ⬝ᵥ y) ≤ ∑ o, r o * (f o + a o L ⬝ᵥ y) ^ 2) :
    u * ((∑ j ∈ range N, q j • (if L ≤ j then bears A B P Q j L else 0)) ⬝ᵥ (∑ j ∈ range N, q j • (if L ≤ j then bears A B P Q j L else 0)))
      ≤ (∑ j ∈ range N, q j ^ 2) * ∑ j ∈ range N, ∑ o, r o * (goes A B c s₀ (a o) j ⬝ᵥ P + a o j ⬝ᵥ Q) ^ 2 := by
  set h : ℕ → n → ℝ := fun i => ∑ j ∈ range N, q j • (if i ≤ j then bears A B P Q j i else 0) with hh
  set z : Ω → ℕ → ℝ := fun o j => goes A B c s₀ (a o) j ⬝ᵥ P + a o j ⬝ᵥ Q with hz
  set x : ℝ := ∑ j ∈ range N, q j * (goes A B c s₀ 0 j ⬝ᵥ P) with hx
  have sum_eq : ∀ o, ∑ j ∈ range N, q j * z o j = (x + ∑ i ∈ range L, a o i ⬝ᵥ h i) + a o L ⬝ᵥ h L := fun o => by
    have e1 : ∀ j ∈ range N, q j * z o j = ∑ i ∈ range N, a o i ⬝ᵥ (q j • (if i ≤ j then bears A B P Q j i else 0)) + q j * (goes A B c s₀ 0 j ⬝ᵥ P) := fun j hj => by
      have hj := mem_range.1 hj
      simp only [hz]; rw [unrolled, mul_add, mul_sum]
      congr 1
      have sub : range (j + 1) ⊆ range N := range_subset_range.2 hj
      rw [← sum_subset sub]
      · exact sum_congr rfl fun i hi => by rw [ite_eq_left (by have := mem_range.1 hi; omega), dotProduct_smul, smul_eq_mul]
      · intro i _ hi; rw [ite_eq_right (by simpa using hi)]; simp
    rw [sum_congr rfl e1, sum_add_distrib, sum_comm]
    simp only [← dotProduct_sum]
    have e2 : ∑ i ∈ range N, a o i ⬝ᵥ h i = ∑ i ∈ range (L + 1), a o i ⬝ᵥ h i := by
      refine (sum_subset (range_subset_range.2 hL) fun i hi hi' => ?_).symm
      have : h i = 0 := last i (by simpa using hi') (mem_range.1 hi)
      rw [this, dotProduct_zero]
    change ∑ i ∈ range N, a o i ⬝ᵥ h i + x = _
    rw [e2, sum_range_succ]; ring
  have f := fresh (fun o => x + ∑ i ∈ range L, a o i ⬝ᵥ h i) (h L) ⟨x, h, fun _ => rfl⟩
  refine f.trans ?_
  rw [sum_comm, mul_sum]
  refine sum_le_sum fun o _ => ?_
  rw [← sum_eq, ← mul_sum, mul_left_comm]
  exact mul_le_mul_of_nonneg_left (sum_mul_sq_le_sq_mul_sq (range N) q (z o)) (r0 o)

end HidingShows
end Bamdp
#print axioms Bamdp.HidingShows.looks
#print axioms Bamdp.HidingShows.block
#print axioms Bamdp.HidingShows.shows
