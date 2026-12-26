import BamdpLessons

/-!
# What pins a claim in one life: checks by an independent reader

* `nearly_back`: what a return that isn't exact says of the rate: the miss in reading counts `acts left / acts between` times.
* `doubt_never_back`: a memory whose reading holds the doubt of the key, `P k`, never reads the same twice, as the moment itself was written in between. So `Lessons.pinned` holds of nothing in the design of PRINCIPLE_LEARNER.
* `rate_open`: for such a memory the rate is open, by `Lessons.never_back`.
* `same_memory`: at one memory the claimed worth of a try is the same with any number of acts left.
* `lesson_not_a_line`: the worth of the try in `Lessons.own_acts` isn't of that form.
* `one_rate`: two returns to one reading with different mean pay: no claims fit.
* `both_lifted`: why reading again can turn the sign of a try.
-/

namespace Bamdp
namespace LessonsChecks
open Finset Matrix Lessons

section Pins
variable {K M : Type*} {mem : K → M} {κ : ℕ → K} {r : ℕ → ℝ} {N : ℝ} {T : ℕ} {g : M → ℝ} {u : K → ℝ}

theorem nearly_back (h : Fits mem κ r N T g u) {a b : ℕ} (ab : a ≤ b) (hb : b ≤ T) :
    ((b:ℝ) - a) * g (mem (κ a)) = ∑ t ∈ Ico a b, r t + (N - b) * (g (mem (κ b)) - g (mem (κ a))) + (u (κ b) - u (κ a)) := by
  have h1 := tied h a (ab.trans hb)
  have h2 := tied h b hb
  rw [sum_Ico_eq_sub _ ab]
  simp only [Lessons.claimed] at h1 h2
  linarith

theorem same_memory {i j : K} (same : mem i = mem j) (n : ℝ) : Lessons.claimed mem g u n i - Lessons.claimed mem g u n j = u i - u j := by rw [Lessons.claimed, Lessons.claimed, same]; ring

/-- `true` the try, `false` not; both from the state that knows nothing. -/
theorem lesson_not_a_line (g : Unit → ℝ) (u : Bool → ℝ) :
    ¬ ∀ n : ℕ, Lessons.claimed (fun _ => ()) g u (n + 1) true - Lessons.claimed (fun _ => ()) g u (n + 1) false = (1 + kept 1 true n) - kept 1 false (n + 1) := fun h => by
  have h0 := h 0
  have h1 := h 1
  rw [(own_acts 0).1] at h0
  rw [(own_acts 1).1] at h1
  simp only [Lessons.claimed] at h0 h1
  norm_num at h0 h1; linarith

theorem one_rate {a b c d : ℕ} (ab : a < b) (cd : c < d) (hb : b ≤ T) (hd : d ≤ T) (e1 : κ b = κ a) (e2 : κ d = κ c) (e : mem (κ a) = mem (κ c))
    (other : (∑ t ∈ Ico a b, r t) / ((b:ℝ) - a) ≠ (∑ t ∈ Ico c d, r t) / ((d:ℝ) - c)) : ¬ Fits mem κ r N T g u := fun h => by
  have p : (0:ℝ) < b - a := sub_pos.2 (by exact_mod_cast ab)
  have q : (0:ℝ) < d - c := sub_pos.2 (by exact_mod_cast cd)
  apply other
  rw [← comes_back h ab.le hb e1, ← comes_back h cd.le hd e2, e, mul_div_cancel_left₀ _ p.ne', mul_div_cancel_left₀ _ q.ne']
end Pins

section Doubt
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {φ : ℕ → k → ℝ}

theorem doubt_never_back (hv : 0 < v) (hP : P0.PosDef) {a b : ℕ} (ab : a < b) (h0 : φ a ≠ 0) (same : φ b = φ a) : LifeList.cov v P0 φ b *ᵥ φ b ≠ LifeList.cov v P0 φ a *ᵥ φ a := fun e => by
  have ha := LifeList.cov_pos (φ := φ) hv hP a
  have hb := LifeList.cov_pos (φ := φ) hv hP b
  set x := LifeList.cov v P0 φ a *ᵥ φ a with hx
  have fa := Far.sure_form (d := φ) hv hP x a
  have fb := Far.sure_form (d := φ) hv hP x b
  rw [show (LifeList.cov v P0 φ a)⁻¹ *ᵥ x = φ a from Far.inv_mulVec ha _] at fa
  rw [← e, show (LifeList.cov v P0 φ b)⁻¹ *ᵥ (LifeList.cov v P0 φ b *ᵥ φ b) = φ b from Far.inv_mulVec hb _, e, same] at fb
  have p : 0 < φ a ⬝ᵥ x := by simpa using ha.dotProduct_mulVec_pos h0
  have s : ∑ t ∈ range a, (φ t ⬝ᵥ x) ^ 2 + (φ a ⬝ᵥ x) ^ 2 ≤ ∑ t ∈ range b, (φ t ⬝ᵥ x) ^ 2 := by
    rw [← sum_range_succ (fun t => (φ t ⬝ᵥ x) ^ 2)]
    exact sum_le_sum_of_subset_of_nonneg (range_subset_range.2 ab) fun _ _ _ => sq_nonneg _
  have := mul_lt_mul_of_pos_left (lt_of_lt_of_le (lt_add_of_pos_right _ (pow_pos p 2)) s) (inv_pos.2 hv)
  linarith

/-- The reading `(k, P k)` of the design, for any life with keys other than 0, and any claims that fit it. The rate may hang on the whole reading. -/
theorem rate_open (hv : 0 < v) (hP : P0.PosDef) (h0 : ∀ t, φ t ≠ 0) {r : ℕ → ℝ} {N : ℝ} {T : ℕ} {M : Type*} [DecidableEq M] {mem : (k → ℝ) × (k → ℝ) → M} {g : M → ℝ} {u : (k → ℝ) × (k → ℝ) → ℝ}
    (h : Fits mem (fun t => (φ t, LifeList.cov v P0 φ t *ᵥ φ t)) r N T g u) (m : M) (x : ℝ) : ∃ g' u', Fits mem (fun t => (φ t, LifeList.cov v P0 φ t *ᵥ φ t)) r N T g' u' ∧ g' m = x := by
  classical
  obtain ⟨g', u', h1, h2, -⟩ := never_back h m (fun i _ j _ _ e => by
    obtain ⟨e1, e2⟩ := Prod.ext_iff.1 e
    dsimp only at e1 e2
    rcases lt_trichotomy i j with l | l | l
    · exact absurd e2.symm (doubt_never_back hv hP l (h0 i) e1.symm)
    · exact l
    · exact absurd e2 (doubt_never_back hv hP l (h0 j) e1)) x
  exact ⟨g', u', h1, h2⟩
end Doubt

/-- The life of `lessons.py`, a thing of `h + l` acts: practice is `h` acts without pay, then `l` acts; the sure act pays `s`, the found one `p`. If the sure act has one key wherever it is taken, and today's best act after it is the found one, then not trying is claimed `s + p (h + l - 1)` and the try `p l`. For `h ≥ 1` the try is Lessons.claimed the worse, however good it is. -/
theorem both_lifted {s p h l : ℝ} (hs : 0 < s) (hp : 0 < p) (hh : 1 ≤ h) : p * l - (s + p * (h + l - 1)) = -(s + p * (h - 1)) ∧ p * l < s + p * (h + l - 1) := by
  constructor
  · ring
  · nlinarith [mul_nonneg hp.le (sub_nonneg.2 hh)]
end LessonsChecks
end Bamdp

#print axioms Bamdp.LessonsChecks.nearly_back
#print axioms Bamdp.LessonsChecks.same_memory
#print axioms Bamdp.LessonsChecks.lesson_not_a_line
#print axioms Bamdp.LessonsChecks.one_rate
#print axioms Bamdp.LessonsChecks.doubt_never_back
#print axioms Bamdp.LessonsChecks.rate_open
#print axioms Bamdp.LessonsChecks.both_lifted
