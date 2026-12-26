import BamdpNearReturn
import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff


/-!
# The claim of a learner that gets better: what it has to be, and what holds it

A body without chance. `z` is all that is read, what is known included; one act later it is `f z`. The learner's own acts are in `f`.

**The form.**
* `way_ahead`, `one_more_act`: the claim with `n + 1` acts left less that with `n` is the pay `n` acts from now. So as a function of the acts left the claim is the whole curve of the pay ahead, and nothing less will do.
* `line_no_progress`: acts left times a rate, and a rest, says that from the next act on the pay stays the same.

**What holds it.**
* `open_ahead`: nothing in the record, if what is read never comes back and no law ties one reading to another. That is so even if it is known how what is read will move.
* `law_closes`: with a law it can be all in the record, though nothing comes back. If what is read moves by a fixed matrix of `k` numbers, `2 k` pays settle all pays to come among laws of that size.

**Early pieces.**
* `level_stays`: if the pay stayed level for `k + 1` pieces, every law of `k` numbers that fits says it stays level for ever.
* `jump_ahead`: with `T + 1` numbers a law shows nothing for `T` pieces and then anything.

So the size of the law decides what early pieces say, and that isn't in the record of these pieces.

What it does not say.
* `law_closes` is for pay without luck. With luck, to foretell far by a law is badly posed, the worse the more numbers it has.
* These laws are told by pay alone. Something else that is read may move while the pay is level. Then the law of its moving can be learnt from the pieces, but not what it will pay: `open_ahead` again.
* Not new: the first is the equation itself; the laws are linear recurrences (Cayley, Hamilton; Kronecker; Ho and Kalman).
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace Ahead
open Finset Matrix

section Form
variable {S : Type*} {f : S → S} {p : S → ℝ} {V : ℕ → S → ℝ}

/-- The claim fulfils its equation. `z` is all that is read, what is known included; one act later it is `f z`; `p` is the pay. The learner's own acts are in `f` and `p`. -/
def Claims (f : S → S) (p : S → ℝ) (V : ℕ → S → ℝ) : Prop := (∀ z, V 0 z = 0) ∧ ∀ n z, V (n + 1) z = p z + V n (f z)

/-- The claim is the pay along the way ahead. -/
theorem way_ahead (h : Claims f p V) (n : ℕ) : ∀ z, V n z = ∑ i ∈ range n, p (f^[i] z) := by
  induction n with
  | zero => intro z; simp [h.1]
  | succ n ih => intro z; rw [h.2, ih, sum_range_succ']; simp [add_comm]

/-- **What one more act of life adds to the claim is the pay at that act.** So the claim, read at all numbers of acts left, holds the whole curve of the pay ahead. It can't be less than that. -/
theorem one_more_act (h : Claims f p V) (n : ℕ) (z : S) : V (n + 1) z - V n z = p (f^[n] z) := by
  rw [way_ahead h, way_ahead h, sum_range_succ]; ring

/-- **A line in the acts left says that nothing gets better after the next act.** -/
theorem line_no_progress (h : Claims f p V) {g u : S → ℝ} {z : S} (line : ∀ n : ℕ, 1 ≤ n → V n z = n * g z + u z) (n : ℕ) (hn : 1 ≤ n) : p (f^[n] z) = g z := by
  rw [← one_more_act h, line _ (by omega), line n hn]; push_cast; ring

/-- **What the record leaves open without a law.** A life that never reads the same twice. Even if one knows how what is read will move, the pay from now on can be any curve `c`: the pays lived stay as they were. -/
theorem open_ahead (p : S → ℝ) (s : S) (new : Function.Injective fun t => f^[t] s) (T : ℕ) (c : ℕ → ℝ) :
    ∃ p' : S → ℝ, (∀ t < T, p' (f^[t] s) = p (f^[t] s)) ∧ ∀ V, Claims f p' V → ∀ n, V n (f^[T] s) = ∑ i ∈ range n, c i := by
  classical
  let p' : S → ℝ := fun x => if h : ∃ i, f^[T + i] s = x then c h.choose else p x
  have at_ : ∀ i, p' (f^[T + i] s) = c i := fun i => by
    have h : ∃ j, f^[T + j] s = f^[T + i] s := ⟨i, rfl⟩
    simp only [p', dif_pos h]
    congr 1; have := new h.choose_spec; omega
  refine ⟨p', fun t ht => ?_, fun V h n => ?_⟩
  · exact dif_neg fun ⟨i, hi⟩ => by have := new hi; omega
  · rw [way_ahead h]
    refine sum_congr rfl fun i _ => ?_
    rw [← Function.iterate_add_apply, add_comm i T, at_]
end Form

/-! ### With a law -/

section Law
variable {k k' : Type*} [Fintype k] [DecidableEq k] [Fintype k'] [DecidableEq k']

/-- Pay after `n` steps by a law of as many numbers as `k` has: the numbers `z` move by `A`, the pay is `w · z`. -/
def ahead (A : Matrix k k ℝ) (w z : k → ℝ) (n : ℕ) : ℝ := w ⬝ᵥ (A ^ n) *ᵥ z

/-- If the first `card k` are 0, all are. -/
lemma nil (A : Matrix k k ℝ) (w z : k → ℝ) (h : ∀ n < Fintype.card k, ahead A w z n = 0) (n : ℕ) : ahead A w z n = 0 := by
  rcases isEmpty_or_nonempty k with e | e
  · simp [ahead, dotProduct]
  let F : Matrix k k ℝ →ₗ[ℝ] ℝ := 
    { toFun := fun B => w ⬝ᵥ B *ᵥ z, map_add' := fun B C => by rw [add_mulVec, dotProduct_add], map_smul' := fun a B => by rw [smul_mulVec, dotProduct_smul]; rfl }
  change F (A ^ n) = 0
  rw [Matrix.pow_eq_aeval_mod_charpoly, Polynomial.aeval_eq_sum_range, map_sum]
  refine sum_eq_zero fun i hi => ?_
  rw [map_smul]
  have deg : (Polynomial.X ^ n %ₘ A.charpoly).natDegree < Fintype.card k := by
    have := Polynomial.natDegree_modByMonic_lt (Polynomial.X ^ n) A.charpoly_monic (fun h1 => by
      have := A.charpoly_natDegree_eq_dim; rw [h1, Polynomial.natDegree_one] at this; exact Fintype.card_ne_zero this.symm)
    rwa [A.charpoly_natDegree_eq_dim] at this
  rw [show F (A ^ i) = 0 from h i (by have := mem_range.1 hi; omega), smul_zero]

/-- **With a law the record can hold it all, though nothing ever comes back.** Two laws of `k` and `k'` numbers that agree on the first `k + k'` pays agree for ever. -/
theorem law_closes (A : Matrix k k ℝ) (w z : k → ℝ) (A' : Matrix k' k' ℝ) (w' z' : k' → ℝ) (h : ∀ n < Fintype.card k + Fintype.card k', ahead A w z n = ahead A' w' z' n) (n : ℕ) : ahead A w z n = ahead A' w' z' n := by
  have pow : ∀ n, fromBlocks A 0 0 A' ^ n = fromBlocks (A ^ n) 0 0 (A' ^ n) := fun n => by
    induction n with
    | zero => simp
    | succ n ih => rw [pow_succ, ih, fromBlocks_multiply]; simp [pow_succ]
  have e : ∀ n, ahead (fromBlocks A 0 0 A') (Sum.elim w (-w')) (Sum.elim z z') n = ahead A w z n - ahead A' w' z' n := fun n => by
    rw [ahead, pow, fromBlocks_mulVec, sumElim_dotProduct_sumElim]; simp [ahead, sub_eq_add_neg]
  have := nil (fromBlocks A 0 0 A') (Sum.elim w (-w')) (Sum.elim z z') (fun n hn => by rw [e, h n (by simpa using hn), sub_self]) n
  rw [e] at this; linarith

/-- **Early pieces that show nothing foretell nothing.** If the pay stayed at `c` for `k + 1` pieces, every law of `k` numbers that fits says that it stays at `c` for ever. -/
theorem level_stays (A : Matrix k k ℝ) (w z : k → ℝ) (c : ℝ) (h : ∀ n < Fintype.card k + 1, ahead A w z n = c) (n : ℕ) : ahead A w z n = c := by
  have one : ∀ n, ahead (1 : Matrix Unit Unit ℝ) (fun _ => c) (fun _ => 1) n = c := fun n => by simp [ahead, dotProduct]
  rw [← one n]
  exact law_closes A w z 1 _ _ (fun n hn => by rw [one]; exact h n (by simpa using hn)) n

/-- **And a law of more numbers says anything.** With `T + 1` numbers there is one that shows nothing for `T` pieces and then any `x`. -/
theorem jump_ahead (T : ℕ) (x : ℝ) : ∃ (A : Matrix (Fin (T + 1)) (Fin (T + 1)) ℝ) (w z : Fin (T + 1) → ℝ), (∀ n < T, ahead A w z n = 0) ∧ ahead A w z T = x := by
  let A : Matrix (Fin (T + 1)) (Fin (T + 1)) ℝ := fun i j => if (j:ℕ) = i + 1 then 1 else 0
  let z : ℕ → Fin (T + 1) → ℝ := fun n i => if (i:ℕ) + n = T then 1 else 0
  have step : ∀ n, A *ᵥ z n = z (n + 1) := fun n => by
    ext i
    simp only [mulVec, dotProduct, A, z, ite_mul, one_mul, zero_mul]
    by_cases h : (i:ℕ) + 1 < T + 1
    · rw [sum_eq_single (⟨i + 1, h⟩ : Fin (T + 1)) (fun j _ hj => if_neg fun e => hj (Fin.ext e)) (by simp)]
      simp [add_assoc, add_comm 1 n]
    · rw [sum_eq_zero fun j _ => if_neg (by omega), if_neg (by omega)]
  have all : ∀ n, (A ^ n) *ᵥ z 0 = z n := fun n => by
    induction n with
    | zero => simp
    | succ n ih => rw [pow_succ', ← mulVec_mulVec, ih, step]
  have val : ∀ n, ahead A (Pi.single 0 x) (z 0) n = if n = T then x else 0 := fun n => by
    rw [ahead, all, single_dotProduct]; simp [z]
  exact ⟨A, Pi.single 0 x, z 0, fun n hn => by rw [val, if_neg hn.ne], by rw [val, if_pos rfl]⟩
end Law
end Ahead
end Bamdp

#print axioms Bamdp.Ahead.way_ahead
#print axioms Bamdp.Ahead.one_more_act
#print axioms Bamdp.Ahead.line_no_progress
#print axioms Bamdp.Ahead.open_ahead
#print axioms Bamdp.Ahead.law_closes
#print axioms Bamdp.Ahead.level_stays
#print axioms Bamdp.Ahead.jump_ahead
