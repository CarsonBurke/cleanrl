import BamdpLessons


/-!
# Near returns, and when pieces of a practice are lessons

One life, claims as in `BamdpLessons`: acts left times a rate of the memory, and a rest.

**A return that is only near.**
* `near_return`: between two moments the rest of the claim moved by `ε` and the rate by `η`. Then the mean pay in between tells the rate up to `(ε + (acts left) η) / (acts in between)`. At a steady drift the second part is what the rate would still rise in all of the life left, the same for a stride as for an episode.
* `carried`: a claim lived `m` acts ago brings that error into the worth of a try `m` times.
* `hidden_drift`: it can be so bad. If no memory comes back, rates and rests can be changed together so that all lived links fit as before, with only a small drift of the rates more.

So a lesson lived `m` acts ago can be judged if the rate rose less in these `m` acts than the lesson adds to it.

**Pieces.**
* `pieces`: a practice put together from kinds of pieces is as well known as `Σ 1 / (times lived)` over the kinds allows. Pieces may come from different practices if their ends read alike. By `needed` the rarest kind sets the limit.
* `last_piece`: as long as the last piece was never lived, the others leave the worth of the whole wholly open, however many they are. For a learner of any kind `Stack.must_be_brought` says the same of its acts.

What it does not say.
* The bounds are for claims of this form that fit the lived links exactly.
* `pieces` takes the key of the whole to be the sum of the mean pieces. That is the likeness; it is assumed, not found. Where it holds and the last piece was lived once, early pieces get their share of the worth at once, by `tied`.
* `last_piece` needs something in the key that only the last piece changes. If the key lacks it, the whole is judged by the early pieces, and so wrongly if they pay less.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace NearReturn
open Finset Matrix Lessons
open LifeList (cov)

section Near
variable {K M : Type*} {mem : K → M} {κ : ℕ → K} {r : ℕ → ℝ} {N : ℝ} {T : ℕ} {g g' : M → ℝ} {u u' : K → ℝ}

/-- **A near return.** Between `a` and `b` the rest of the claim may have moved by `ε` and the rate by `η`. Then the rate at `a` is the mean pay in between up to `(ε + (acts left) η) / (b - a)`. The drift counts once for each act that is left, since it is claimed for all of them. -/
theorem near_return (h : Fits mem κ r N T g u) {a b : ℕ} (ab : a ≤ b) (hb : b ≤ T) (hN : (b:ℝ) ≤ N) {ε η : ℝ} (hu : |u (κ b) - u (κ a)| ≤ ε) (hg : |g (mem (κ b)) - g (mem (κ a))| ≤ η) :
    |((b:ℝ) - a) * g (mem (κ a)) - ∑ t ∈ Ico a b, r t| ≤ ε + (N - b) * η := by
  have h1 := tied h a (ab.trans hb)
  have h2 := tied h b hb
  rw [sum_Ico_eq_sub _ ab]
  simp only [Lessons.claimed] at h1 h2
  have e : ((b:ℝ) - a) * g (mem (κ a)) - (∑ t ∈ range b, r t - ∑ t ∈ range a, r t) = (u (κ b) - u (κ a)) + (N - b) * (g (mem (κ b)) - g (mem (κ a))) := by linarith
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add hu ?_)
  rw [abs_mul, abs_of_nonneg (sub_nonneg.2 hN)]
  exact mul_le_mul_of_nonneg_left hg (sub_nonneg.2 hN)

/-- **What it leaves open in the worth of a try.** Two sets of claims fit all that was lived, and their rates at the memories of `i` and `j` differ by at most `ρ`, `ρ'`. With `n` acts left they differ on the two moments by at most `ρ` for each act since `i` and `ρ'` for each since `j`. -/
theorem carried (h : Fits mem κ r N T g u) (h' : Fits mem κ r N T g' u') {i j : ℕ} (hi : i ≤ T) (hj : j ≤ T) {ρ ρ' : ℝ} (hρ : |g (mem (κ i)) - g' (mem (κ i))| ≤ ρ) (hρ' : |g (mem (κ j)) - g' (mem (κ j))| ≤ ρ') (n : ℝ) :
    |(Lessons.claimed mem g u n (κ i) - Lessons.claimed mem g u n (κ j)) - (Lessons.claimed mem g' u' n (κ i) - Lessons.claimed mem g' u' n (κ j))| ≤ |n - (N - i)| * ρ + |n - (N - j)| * ρ' := by
  have a1 := tied h i hi
  have a2 := tied h j hj
  have b1 := tied h' i hi
  have b2 := tied h' j hj
  simp only [Lessons.claimed] at *
  have e : (n * g (mem (κ i)) + u (κ i) - (n * g (mem (κ j)) + u (κ j))) - (n * g' (mem (κ i)) + u' (κ i) - (n * g' (mem (κ j)) + u' (κ j))) =
      (n - (N - i)) * (g (mem (κ i)) - g' (mem (κ i))) - (n - (N - j)) * (g (mem (κ j)) - g' (mem (κ j))) := by linarith
  rw [e]
  refine (abs_sub _ _).trans (add_le_add ?_ ?_) <;> rw [abs_mul]
  · exact mul_le_mul_of_nonneg_left hρ (abs_nonneg _)
  · exact mul_le_mul_of_nonneg_left hρ' (abs_nonneg _)

/-- **It can be as bad as that.** No memory comes back. Raise each rate by `x` over the acts then left and lower every rest by `x`. All lived links fit as before and no rest moves against another; only the rates drift a little otherwise, by `x (b - a) / ((N - a) (N - b))` between `a` and `b`. A claim lived `m` acts ago is off by `x m` over the acts left then. -/
theorem hidden_drift [DecidableEq K] {g u : K → ℝ} (h : Fits id κ r N T g u) (once : ∀ i ≤ T, ∀ j ≤ T, κ i = κ j → i = j) (hN : (T:ℝ) < N) (x : ℝ) :
    ∃ g' u' : K → ℝ, Fits id κ r N T g' u' ∧ (∀ i ≤ T, g' (κ i) = g (κ i) + x / (N - i)) ∧ (∀ k, u' k = u k - x) ∧ ∀ i ≤ T, ∀ n, Lessons.claimed id g' u' n (κ i) = Lessons.claimed id g u n (κ i) + (n - (N - i)) * (x / (N - i)) := by
  classical
  let at_ : K → ℝ := fun k => if hk : ∃ i ≤ T, κ i = k then (hk.choose : ℝ) else 0
  have hat : ∀ i ≤ T, at_ (κ i) = i := fun i hi => by
    have hk : ∃ j ≤ T, κ j = κ i := ⟨i, hi, rfl⟩
    simp only [at_, dif_pos hk]
    exact congrArg _ (once i hi _ hk.choose_spec.1 hk.choose_spec.2.symm).symm
  have pos : ∀ i ≤ T, N - (i:ℝ) ≠ 0 := fun i hi => by have : (i:ℝ) ≤ T := by exact_mod_cast hi
                                                      linarith
  have own : ∀ i ≤ T, ∀ n, Lessons.claimed id (fun k => g k + x / (N - at_ k)) (fun k => u k - x) n (κ i) = Lessons.claimed id g u n (κ i) + (n - (N - i)) * (x / (N - i)) := fun i hi n => by
    have := pos i hi
    simp only [Lessons.claimed, id, hat i hi]; field_simp; ring
  refine ⟨_, _, fun t ht => ?_, fun i hi => by simp only [hat i hi], fun k => rfl, own⟩
  rw [own t ht.le, own (t + 1) ht, sub_self, sub_self, zero_mul, zero_mul, add_zero, add_zero]; exact h t ht
end Near

section Pieces
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {d : ℕ → k → ℝ}

/-- **When pieces count as lessons.** A practice is put together from kinds of pieces, `Q`, the last one and what comes after it among them. Pieces of a kind may come from different practices, if each ends in a moment that reads as the next begins, so that their mean differences add to the key `c` of the whole. Then the doubt of the whole is at most the luck of one piece times the sum of `1 / (times lived)` over the kinds. By `needed` it is no less than for the rarest kind alone. -/
theorem pieces {ι Q' : Type*} [DecidableEq ι] [DecidableEq Q'] (hv : 0 < v) (hP : P0.PosDef) (n : ℕ) (J : Finset ι) (Q : Finset Q') (kind : ι → Q') (hk : ∀ i ∈ J, kind i ∈ Q) (some' : ∀ q ∈ Q, 0 < #{i ∈ J | kind i = q})
    (I : ι → Finset ℕ) (l : ℕ) (inside : ∀ i ∈ J, I i ⊆ range n) (len : ∀ i ∈ J, #(I i) ≤ l) (apart : (J : Set ι).PairwiseDisjoint I)
    (c : k → ℝ) (whole : c = ∑ q ∈ Q, (1 / (#{i ∈ J | kind i = q} : ℝ)) • ∑ i ∈ J with kind i = q, ∑ t ∈ I i, d t) :
    c ⬝ᵥ cov v P0 d n *ᵥ c ≤ v * l * ∑ q ∈ Q, 1 / (#{i ∈ J | kind i = q} : ℝ) := by
  have h := enough (d := d) hv hP n J I (fun i => 1 / (#{j ∈ J | kind j = kind i} : ℝ)) l inside len apart c (by
    rw [whole, ← sum_fiberwise_of_maps_to hk]
    exact sum_congr rfl fun q _ => by
      rw [smul_sum]; exact sum_congr rfl fun i hi => by rw [(mem_filter.1 hi).2])
  refine h.trans (le_of_eq ?_)
  congr 1
  rw [← sum_fiberwise_of_maps_to hk]
  refine sum_congr rfl fun q hq => ?_
  have p : (#{i ∈ J | kind i = q} : ℝ) ≠ 0 := by exact_mod_cast (some' q hq).ne'
  rw [sum_congr rfl fun i hi => by rw [(mem_filter.1 hi).2], sum_const, nsmul_eq_mul]
  field_simp

/-- **Before the last piece was lived the others say nothing of the whole.** `y` is what only the last piece changes in the key. However many of the others were lived, the doubt of the whole stays above one and the same number, and weights that agree on all that was lived give the whole any worth. -/
theorem last_piece (hv : 0 < v) (hP : P0.PosDef) (n : ℕ) (c y : k → ℝ) (only : ∀ t < n, d t ⬝ᵥ y = 0) (whole : c ⬝ᵥ y = 1) :
    1 ≤ (c ⬝ᵥ cov v P0 d n *ᵥ c) * (y ⬝ᵥ P0⁻¹ *ᵥ y) ∧ ∀ (θ : k → ℝ) (x : ℝ), ∃ θ' : k → ℝ, (∀ t < n, d t ⬝ᵥ θ' = d t ⬝ᵥ θ) ∧ c ⬝ᵥ θ' = x := by
  refine ⟨by simpa using needed (d := d) hv hP n ∅ c y whole (fun t ht _ => only t ht) (by simp), fun θ x => ⟨θ + (x - c ⬝ᵥ θ) • y, fun t ht => ?_, ?_⟩⟩
  · rw [dotProduct_add, dotProduct_smul, only t ht, smul_zero, add_zero]
  · rw [dotProduct_add, dotProduct_smul, whole, smul_eq_mul, mul_one]; ring
end Pieces
end NearReturn
end Bamdp

#print axioms Bamdp.NearReturn.near_return
#print axioms Bamdp.NearReturn.carried
#print axioms Bamdp.NearReturn.hidden_drift
#print axioms Bamdp.NearReturn.pieces
#print axioms Bamdp.NearReturn.last_piece
