import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.LinearAlgebra.AffineSpace.AffineSubspace.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic

/-!
# When earlier versions of a way of acting foretell the pay of a later one

`key i` is how version `i` is read, `new` how the later one is. The pay of a version is a straight law of its key, and a rest of at most `ε`: the rest is what the reading leaves out.

* `foretold_iff`: without a rest, the pays of the earlier versions settle the pay of the later one just if its key is a mix, with weights that sum to one, of the earlier keys. That the versions lie on a line is one case of this.
* `rest_of_mix`: with a rest, such a mix is off by at most `ε (1 + ∑ |a i|)`.
* `reach`: on a line, lived from `0` to `1` and read at `m`, the two ends foretell to within `2 m ε`, and no rule does better.

What it does not say.
* That versions lie on a line is not enough: the number of the version puts them on one too. The small rest says that pay goes straight along that line, and it is a claim on the body, not on the reading alone.
* `m` is taken as known. To foretell how far the way will have moved is a second law, of the keys.
* Worst case for the rest. Luck that is new each time averages out over many versions; what is left out does not.
* Not new: linear estimates and their worst case.
-/

namespace Bamdp
namespace OwnWay
open Finset

variable {ι V : Type*} [AddCommGroup V] [Module ℝ V]

/-- **What must be kept, what must be left out.** Every straight law that fits the earlier versions says the same of the later one, just if its key lies in the flat through theirs. A number that is new with each version takes it out of there. -/
theorem foretold_iff [Nonempty ι] (key : ι → V) (new : V) :
    (∀ (L L' : V →ₗ[ℝ] ℝ) (c c' : ℝ), (∀ i, L (key i) + c = L' (key i) + c') → L new + c = L' new + c') ↔ new ∈ affineSpan ℝ (Set.range key) := by
  obtain ⟨o⟩ := ‹Nonempty ι›
  have ho : key o ∈ affineSpan ℝ (Set.range key) := subset_affineSpan ℝ _ ⟨o, rfl⟩
  constructor
  · intro h
    by_contra hn
    have hd : new - key o ∉ (affineSpan ℝ (Set.range key)).direction := fun hd => hn (by
      simpa using AffineSubspace.vadd_mem_of_mem_direction hd ho)
    obtain ⟨L, hL, h0⟩ := Submodule.exists_le_ker_of_notMem hd
    have := h L 0 (-L (key o)) 0 fun i => by
      have : L (key i - key o) = 0 := h0 (AffineSubspace.vsub_mem_direction (subset_affineSpan ℝ _ ⟨i, rfl⟩) ho)
      rw [map_sub] at this; simp; linarith
    apply hL; rw [map_sub]; simp at this; linarith
  · intro hm L L' c c' h
    refine affineSpan_induction (p := fun x => L x + c = L' x + c') hm (by rintro _ ⟨i, rfl⟩; exact h i) fun t x y z hx hy hz => ?_
    simp only [vsub_eq_sub, vadd_eq_add, map_add, map_smul, map_sub, smul_eq_mul]
    linear_combination t * hx - t * hy + hz

/-- **What is left out is paid for by the weights.** -/
theorem rest_of_mix [Fintype ι] (key : ι → V) (new : V) (L : V →ₗ[ℝ] ℝ) (c ε P : ℝ) (p a : ι → ℝ) (rest : ∀ i, |p i - (L (key i) + c)| ≤ ε)
    (rest' : |P - (L new + c)| ≤ ε) (one : ∑ i, a i = 1) (mix : ∑ i, a i • key i = new) : |P - ∑ i, a i * p i| ≤ ε * (1 + ∑ i, |a i|) := by
  have e : L new + c = ∑ i, a i * (L (key i) + c) := by
    simp_rw [← mix, map_sum, map_smul, smul_eq_mul, mul_add, sum_add_distrib, ← sum_mul, one, one_mul]
  have e' : P - ∑ i, a i * p i = (P - (L new + c)) - ∑ i, a i * (p i - (L (key i) + c)) := by
    rw [e]; simp_rw [mul_sub, sum_sub_distrib]; ring
  have b : |∑ i, a i * (p i - (L (key i) + c))| ≤ ∑ i, |a i| * ε := (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left (rest i) (abs_nonneg _))
  rw [e']; refine (abs_sub _ _).trans ?_
  rw [← sum_mul] at b; linarith

/-- The pays `p` along the line, and `P` at `m`, go straight but for a rest of at most `ε`. -/
def Straight (s : ι → ℝ) (m ε : ℝ) (p : ι → ℝ) (P : ℝ) : Prop := ∃ b c : ℝ, (∀ i, |p i - (b * s i + c)| ≤ ε) ∧ |P - (b * m + c)| ≤ ε

/-- **How far ahead, at what price.** Versions lived from `0` to `1` on a line, the later one at `m`. The two ends foretell it to within `2 m ε`. No rule, whatever it makes of all the versions lived, is always nearer. -/
theorem reach (s : ι → ℝ) (i0 i1 : ι) (h0 : s i0 = 0) (h1 : s i1 = 1) (within : ∀ i, 0 ≤ s i ∧ s i ≤ 1) {m ε : ℝ} (hm : 1 ≤ m) (hε : 0 ≤ ε) :
    (∀ p P, Straight s m ε p P → |P - (m * p i1 - (m - 1) * p i0)| ≤ 2 * m * ε) ∧
    ∀ rule : (ι → ℝ) → ℝ, ∃ p P, Straight s m ε p P ∧ 2 * m * ε ≤ |P - rule p| := by
  refine ⟨fun p P ⟨b, c, h, h'⟩ => ?_, fun rule => ?_⟩
  · have a0 := abs_le.1 (h i0); have a1 := abs_le.1 (h i1); have a := abs_le.1 h'
    rw [h0] at a0; rw [h1] at a1
    rw [abs_le]; constructor <;> nlinarith [mul_le_mul_of_nonneg_left a0.1 (sub_nonneg.2 hm), mul_le_mul_of_nonneg_left a0.2 (sub_nonneg.2 hm), mul_le_mul_of_nonneg_left a1.1 (zero_le_one.trans hm), mul_le_mul_of_nonneg_left a1.2 (zero_le_one.trans hm)]
  · have up : Straight s m ε (fun _ => 0) (2 * m * ε) := ⟨2 * ε, -ε, fun i => by
      rw [abs_le]; constructor <;> nlinarith [mul_nonneg hε (within i).1, mul_nonneg hε (sub_nonneg.2 (within i).2)], by
      rw [show 2 * m * ε - (2 * ε * m + -ε) = ε by ring, abs_of_nonneg hε]⟩
    have down : Straight s m ε (fun _ => 0) (-(2 * m * ε)) := ⟨-(2 * ε), ε, fun i => by
      rw [abs_le]; constructor <;> nlinarith [mul_nonneg hε (within i).1, mul_nonneg hε (sub_nonneg.2 (within i).2)], by
      rw [show -(2 * m * ε) - (-(2 * ε) * m + ε) = -ε by ring, abs_neg, abs_of_nonneg hε]⟩
    rcases le_total (rule fun _ => 0) 0 with h | h
    · exact ⟨_, _, up, by rw [le_abs]; left; linarith⟩
    · exact ⟨_, _, down, by rw [le_abs]; right; linarith⟩

end OwnWay
end Bamdp

#print axioms Bamdp.OwnWay.foretold_iff
#print axioms Bamdp.OwnWay.rest_of_mix
#print axioms Bamdp.OwnWay.reach
