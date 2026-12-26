import BamdpOwnDoubt

/-!
# `BamdpOwnDoubt`, read against itself

* `nought_unknown`, `never_nought`, `comes_back`: a column told nought can read nought where the memory is wrong by all of the chance `V`; one told noise never reads nought at the key just written; and a key tested fully reads more than nought again once another is written. So neither reads "tested".
* `nothing_lost`: keys that don't hang on one another, given beforehand: the plain write with any steps but nought lets every pay be read back, two memories told different pays differ. So `honest_two` is about what the memory says and not about what it has lost.
* `own_least`: the step of `own_step` is the one that leaves the least wrong at the key.
* `too_narrow`: `C` is as well too narrow for some records.
* `low_rank`: rows at right angles, however few and however chosen, give a doubt that holds at ALL keys and is nought in their span: `all_keys` is about bare readings only.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false

open Finset Matrix

namespace Bamdp
namespace UntilWrongOwn
open OwnDoubt

variable {k : Type*} [Fintype k] [DecidableEq k]

/-- What the plain write leaves at the key it wrote. -/
lemma at_key (β V : ℝ) (C : Matrix k k ℝ) (f : k → ℝ) : f ⬝ᵥ moved β V C f *ᵥ f = (1 - β * (f ⬝ᵥ f)) ^ 2 * (f ⬝ᵥ C *ᵥ f) + (β * (f ⬝ᵥ f)) ^ 2 * V := by
  rw [moved_form, show f - (β * (f ⬝ᵥ f)) • f = (1 - β * (f ⬝ᵥ f)) • f by rw [sub_smul, one_smul]]
  simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring

/-- **Read nought, and as wrong as one pay**: after one write of the full step nothing is left of the key, and the memory's mean square error there is `V`, whatever it was before (so more than before, if that was less). -/
theorem nought_unknown {β : ℝ} {f : k → ℝ} (hβ : β * (f ⬝ᵥ f) = 1) (V : ℝ) (C : Matrix k k ℝ) :
    (1 - β • vecMulVec f f) *ᵥ f = 0 ∧ f ⬝ᵥ moved β V C f *ᵥ f = V := by
  refine ⟨?_, by rw [at_key, hβ]; ring⟩
  rw [Matrix.sub_mulVec, one_mulVec, smul_mulVec, vecMulVec_mulVec, op_smul_eq_smul, smul_smul, hβ, one_smul, sub_self]

/-- **The step of `own_step` leaves the least**: `V q / (V + q)`, and any other plain step leaves more. -/
theorem own_least {V : ℝ} {C : Matrix k k ℝ} {f : k → ℝ} (hV : 0 < V) (hq : 0 ≤ f ⬝ᵥ C *ᵥ f) (β : ℝ) :
    f ⬝ᵥ moved β V C f *ᵥ f = V * (f ⬝ᵥ C *ᵥ f) / (V + f ⬝ᵥ C *ᵥ f) + (V + f ⬝ᵥ C *ᵥ f) * (β * (f ⬝ᵥ f) - (f ⬝ᵥ C *ᵥ f) / (V + f ⬝ᵥ C *ᵥ f)) ^ 2 := by
  have h : V + f ⬝ᵥ C *ᵥ f ≠ 0 := by positivity
  rw [at_key]; field_simp; ring

/-- So a column told noise doesn't read nought at the key just written, unless nothing was wrong there before. -/
theorem never_nought {V : ℝ} {C : Matrix k k ℝ} {f : k → ℝ} (hV : 0 < V) (hq : 0 < f ⬝ᵥ C *ᵥ f) (β : ℝ) :
    0 < V * (f ⬝ᵥ C *ᵥ f) / (V + f ⬝ᵥ C *ᵥ f) ∧ V * (f ⬝ᵥ C *ᵥ f) / (V + f ⬝ᵥ C *ᵥ f) ≤ f ⬝ᵥ moved β V C f *ᵥ f := by
  refine ⟨by positivity, ?_⟩
  rw [own_least hV hq.le β]
  exact le_add_of_nonneg_right (by positivity)

/-- **A tested key comes back**: nothing left of `y`, something left of `f`, not at right angles: after a write at `f` something is left of `y`. -/
theorem comes_back {T : Matrix k k ℝ} {β : ℝ} {f y : k → ℝ} (hy : T *ᵥ y = 0) (hf : T *ᵥ f ≠ 0) (hβ : β ≠ 0) (h : f ⬝ᵥ y ≠ 0) : (T - β • vecMulVec (T *ᵥ f) f) *ᵥ y ≠ 0 := by
  rw [Matrix.sub_mulVec, hy, zero_sub, smul_mulVec, vecMulVec_mulVec, op_smul_eq_smul, smul_smul, ← neg_smul]
  exact smul_ne_zero (neg_ne_zero.2 (mul_ne_zero hβ h)) hf

/-- The plain write on keys `f i`, steps `β i`, told `y i`. -/
def wrote (f : ℕ → k → ℝ) (β y : ℕ → ℝ) : ℕ → k → ℝ
  | 0 => 0
  | n + 1 => wrote f β y n + (β n * (y n - f n ⬝ᵥ wrote f β y n)) • f n

lemma wrote_sum (f : ℕ → k → ℝ) (β y : ℕ → ℝ) : ∀ n, wrote f β y n = ∑ i ∈ range n, (β i * (y i - f i ⬝ᵥ wrote f β y i)) • f i
  | 0 => rfl
  | n + 1 => by rw [sum_range_succ, ← wrote_sum f β y n, wrote]

/-- **Nothing is lost** while no key hangs on the others: from the memory alone, the keys and steps known, every pay can be had back. The filter's mean and its spread are then made of `m`, whatever the steps. -/
theorem nothing_lost {n : ℕ} {f : ℕ → k → ℝ} {β y y' : ℕ → ℝ} (hf : LinearIndependent ℝ fun i : Fin n => f i) (hβ : ∀ i < n, β i ≠ 0) (h : wrote f β y n = wrote f β y' n) : ∀ i < n, y i = y' i := by
  have h1 : ∀ i < n, β i * (y i - f i ⬝ᵥ wrote f β y i) = β i * (y' i - f i ⬝ᵥ wrote f β y' i) := by
    rw [wrote_sum, wrote_sum, ← sub_eq_zero, ← sum_sub_distrib] at h
    simp only [← sub_smul] at h
    rw [← Fin.sum_univ_eq_sum_range (fun i => (β i * (y i - f i ⬝ᵥ wrote f β y i) - β i * (y' i - f i ⬝ᵥ wrote f β y' i)) • f i)] at h
    exact fun i hi => sub_eq_zero.1 (Fintype.linearIndependent_iff.1 hf _ h ⟨i, hi⟩)
  have h2 : ∀ i ≤ n, wrote f β y i = wrote f β y' i := fun i hi => by
    rw [wrote_sum, wrote_sum]
    exact sum_congr rfl fun l hl => by rw [h1 l ((mem_range.1 hl).trans_le hi)]
  intro i hi
  have h3 := mul_left_cancel₀ (hβ i hi) (h1 i hi)
  rw [h2 i hi.le] at h3
  exact sub_left_injective h3

/-- **`C` is not always too wide.** What `m` has wrong in the mean at the record at hand is `P` and `(x · (s - m))²` THERE. Unless that is the same at all records, it is more than `C` at some. -/
theorem too_narrow {Ω : Type*} [Fintype Ω] {ρ : Ω → ℝ} {w m s : Ω → k → ℝ} {C P R : Matrix k k ℝ} (h : Told ρ w m s C P R) (x : k → ℝ) {i₀ : Ω} (hp : 0 < ρ i₀) (hd : x ⬝ᵥ P *ᵥ x + (x ⬝ᵥ (s i₀ - m i₀)) ^ 2 < x ⬝ᵥ C *ᵥ x) :
    ∃ i, 0 < ρ i ∧ x ⬝ᵥ C *ᵥ x < x ⬝ᵥ P *ᵥ x + (x ⬝ᵥ (s i - m i)) ^ 2 := by
  by_contra hc
  push Not at hc
  set g := x ⬝ᵥ C *ᵥ x - x ⬝ᵥ P *ᵥ x with hg
  have h1 : ∑ i, ρ i * (x ⬝ᵥ (s i - m i)) ^ 2 < ∑ i, ρ i * g := sum_lt_sum (fun i _ => by
    rcases (h.nn i).eq_or_lt with e | e
    · rw [← e]; simp
    · exact mul_le_mul_of_nonneg_left (by linarith [hc i e]) e.le) ⟨i₀, mem_univ _, mul_lt_mul_of_pos_left (by linarith) hp⟩
  rw [h.apart, ← sum_mul, h.one, one_mul] at h1
  exact lt_irrefl _ h1

/-- **A doubt that holds at all keys, with as few rows as one likes.** `U` keeps some directions at right angles, of length 1, and what `w` has along them. Whoever chose them, and by whatever: at every key the forecast from these is off by `S` times the length that isn't in their span, at most; and in their span not at all. -/
theorem low_rank {j : Type*} [Fintype j] [DecidableEq j] {U : Matrix j k ℝ} (hU : U * Uᵀ = 1) {w : k → ℝ} {S : ℝ} (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) :
    (∀ x, |x ⬝ᵥ w - U *ᵥ x ⬝ᵥ U *ᵥ w| ≤ S * √(x ⬝ᵥ x - U *ᵥ x ⬝ᵥ U *ᵥ x)) ∧ ∀ c, (Uᵀ *ᵥ c) ⬝ᵥ (Uᵀ *ᵥ c) - U *ᵥ (Uᵀ *ᵥ c) ⬝ᵥ U *ᵥ (Uᵀ *ᵥ c) = 0 := by
  have back : ∀ x y : k → ℝ, (Uᵀ *ᵥ (U *ᵥ x)) ⬝ᵥ y = U *ᵥ x ⬝ᵥ U *ᵥ y := fun x y => by rw [mulVec_transpose, dotProduct_mulVec]
  have twice : ∀ c : j → ℝ, U *ᵥ (Uᵀ *ᵥ c) = c := fun c => by rw [Matrix.mulVec_mulVec, hU, one_mulVec]
  constructor
  · intro x
    set v := x - Uᵀ *ᵥ (U *ᵥ x) with hv
    have h1 : v ⬝ᵥ w = x ⬝ᵥ w - U *ᵥ x ⬝ᵥ U *ᵥ w := by rw [hv, sub_dotProduct, back]
    have h2 : v ⬝ᵥ v = x ⬝ᵥ x - U *ᵥ x ⬝ᵥ U *ᵥ x := by
      rw [hv, sub_dotProduct, back, dotProduct_sub, dotProduct_comm x (Uᵀ *ᵥ _), back, mulVec_sub, twice, sub_self, dotProduct_zero, sub_zero]
    rw [← h1, ← h2]
    refine abs_le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt (HeldPlan.dot_nonneg v), mul_comm]
    exact (sq_dot v w).trans (mul_le_mul_of_nonneg_left hS (HeldPlan.dot_nonneg v))
  · intro c
    rw [twice, mulVec_transpose, ← dotProduct_mulVec, ← mulVec_transpose, twice, sub_self]

end UntilWrongOwn
end Bamdp

#print axioms Bamdp.UntilWrongOwn.nought_unknown
#print axioms Bamdp.UntilWrongOwn.own_least
#print axioms Bamdp.UntilWrongOwn.never_nought
#print axioms Bamdp.UntilWrongOwn.comes_back
#print axioms Bamdp.UntilWrongOwn.nothing_lost
#print axioms Bamdp.UntilWrongOwn.too_narrow
#print axioms Bamdp.UntilWrongOwn.low_rank
