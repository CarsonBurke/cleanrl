import Mathlib.Tactic

/-!
# What a write loses after allowing for the rest of the actual tape

A finite outcome includes the body, the course and all randomness. There is no
independence hypothesis on the rows. At cut t a reader sees memory t together
with the suffix of the recorded tape, starting at row t. This reader is a
proof device. A learner at t has no access to the suffix.

All averages can use unnormalised nonnegative weights. The terminal read
is arbitrary. The theorem separates its decoding error from the part of
each write's loss that later rows did not restore.
-/

namespace MemoryBill
noncomputable section
open Finset
open scoped Classical

variable {Ω X Y M : Type*} [Fintype Ω]

def cost (p u v : Ω → ℝ) : ℝ := ∑ i, p i * (u i - v i)^2

def visible (x : Ω → X) (v : Ω → ℝ) : Prop :=
  ∀ i j, x i = x j → v i = v j

def mean (p u : Ω → ℝ) (x : Ω → X) (i : Ω) : ℝ :=
  (∑ j with x j = x i, p j * u j) / ∑ j with x j = x i, p j

theorem visible_mean (p u : Ω → ℝ) (x : Ω → X) :
    visible x (mean p u x) := by
  intro i j hij
  unfold mean
  simp only [hij]

theorem cost_nonneg {p : Ω → ℝ} (hp : ∀ i, 0 ≤ p i) (u v : Ω → ℝ) :
    0 ≤ cost p u v :=
  sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)

private theorem unbiased {p : Ω → ℝ} (hp : ∀ i, 0 ≤ p i) (u : Ω → ℝ)
    (x : Ω → X) (a : Ω) :
    ∑ i with x i = x a, p i * (u i - mean p u x a) = 0 := by
  let s := univ.filter (fun i => x i = x a)
  change ∑ i ∈ s, p i * (u i - (∑ j ∈ s, p j * u j) / ∑ j ∈ s, p j) = 0
  simp only [mul_sub, sum_sub_distrib, ← sum_mul]
  by_cases h : ∑ i ∈ s, p i = 0
  · have hz := (sum_eq_zero_iff_of_nonneg fun i (_ : i ∈ s) => hp i).mp h
    have hzu : ∑ i ∈ s, p i * u i = 0 := by
      exact sum_eq_zero fun i hi => by rw [hz i hi, zero_mul]
    simp only [h, hzu, zero_mul, sub_self]
  · rw [mul_div_cancel₀ _ h, sub_self]

theorem orthogonal {p : Ω → ℝ} (hp : ∀ i, 0 ≤ p i) (u : Ω → ℝ)
    {x : Ω → X} {v : Ω → ℝ} (hv : visible x v) :
    ∑ i, p i * (u i - mean p u x i) * v i = 0 := by
  have hmap : ∀ i ∈ (univ : Finset Ω), x i ∈ univ.image x :=
    fun i hi => mem_image_of_mem x hi
  rw [← sum_fiberwise_of_maps_to hmap]
  refine sum_eq_zero fun b hb => ?_
  obtain ⟨a, _, rfl⟩ := mem_image.mp hb
  calc
    _ = ∑ i with x i = x a, p i * (u i - mean p u x a) * v a := by
      refine sum_congr rfl fun i hi => ?_
      have h := (mem_filter.mp hi).2
      rw [hv i a h, visible_mean p u x i a h]
    _ = 0 := by rw [← sum_mul, unbiased hp u x a, zero_mul]

theorem projection {p : Ω → ℝ} (hp : ∀ i, 0 ≤ p i) (u : Ω → ℝ)
    {x : Ω → X} {v : Ω → ℝ} (hv : visible x v) :
    cost p u v = cost p u (mean p u x) + cost p (mean p u x) v := by
  have hvis : visible x (fun i => 2 * (v i - mean p u x i)) := by
    intro i j h
    simp only [visible_mean p u x i j h, hv i j h]
  have hzero := orthogonal hp u hvis
  unfold cost
  rw [← add_zero (∑ i, p i * (u i - v i)^2), ← hzero,
    ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/-- Equal memories and equal remaining tapes force equal later memories.
Row 0 is the first row and cut n has an empty suffix. -/
def cut (n : ℕ) (row : ℕ → Ω → Y) (mem : ℕ → Ω → M) (t : ℕ) (i : Ω) :
    M × (ℕ → Option Y) :=
  (mem t i, fun j => if t ≤ j ∧ j < n then some (row j i) else none)

variable {n : ℕ} {row : ℕ → Ω → Y} {mem : ℕ → Ω → M}

def writes (n : ℕ) (row : ℕ → Ω → Y) (mem : ℕ → Ω → M) : Prop :=
  ∀ t < n, ∀ i j, mem t i = mem t j → row t i = row t j → mem (t+1) i = mem (t+1) j

omit [Fintype Ω] in
theorem next_cut (hw : writes n row mem) {t : ℕ} (ht : t < n) (i j : Ω)
    (h : cut n row mem t i = cut n row mem t j) :
    cut n row mem (t+1) i = cut n row mem (t+1) j := by
  have hm := congrArg Prod.fst h
  have hs := congrArg Prod.snd h
  refine Prod.ext (hw t ht i j hm ?_) ?_
  · simpa [cut, ht] using congrFun hs t
  · funext k
    by_cases hk : t+1 ≤ k ∧ k < n
    · have htk : t ≤ k ∧ k < n := ⟨by omega, hk.2⟩
      simpa only [cut, htk, hk] using congrFun hs k
    · simp only [cut, hk]
      rfl

/-- A disjoint decomposition of the excess error above the full record.
The initial memory is included in that record. -/
theorem bill {p : Ω → ℝ} (hp : ∀ i, 0 ≤ p i) (u : Ω → ℝ)
    (hw : writes n row mem) {ans : Ω → ℝ} (ha : visible (mem n) ans) :
    let z := fun t => mean p u (cut n row mem t)
    cost p u ans - cost p u (z 0) =
      cost p (z n) ans + ∑ t ∈ range n, cost p (z t) (z (t+1)) := by
  let z := fun t => mean p u (cut n row mem t)
  have step (t : ℕ) (ht : t ∈ range n) :
      cost p (z t) (z (t+1)) = cost p u (z (t+1)) - cost p u (z t) := by
    have hv : visible (cut n row mem t) (z (t+1)) :=
      fun i j hij => visible_mean p u _ i j (next_cut hw (mem_range.mp ht) i j hij)
    exact eq_sub_of_add_eq' (projection hp u hv).symm
  have last : visible (cut n row mem n) ans := fun i j hij => ha i j (congrArg Prod.fst hij)
  have full : cost p u ans = cost p u (z n) + cost p (z n) ans := projection hp u last
  have total : ∑ t ∈ range n, cost p (z t) (z (t+1)) =
      cost p u (z n) - cost p u (z 0) :=
    (sum_congr rfl step).trans (sum_range_sub (fun t => cost p u (z t)) n)
  change cost p u ans - cost p u (z 0) =
      cost p (z n) ans + ∑ t ∈ range n, cost p (z t) (z (t+1))
  rw [total, full]
  ring

/-- Near-closure suffices. Use any reconstruction of each old answer from
the next cut. Each local squared reconstruction error is paid at most once. -/
theorem near_closed {p : Ω → ℝ} (hp : ∀ i, 0 ≤ p i) (u : Ω → ℝ)
    (hw : writes n row mem) {ans : Ω → ℝ} (ha : visible (mem n) ans)
    (v : ℕ → Ω → ℝ) (hv : ∀ t < n, visible (cut n row mem (t+1)) (v t)) :
    let z := fun t => mean p u (cut n row mem t)
    cost p u ans - cost p u (z 0) ≤
      cost p (z n) ans + ∑ t ∈ range n, cost p (z t) (v t) := by
  let z := fun t => mean p u (cut n row mem t)
  refine (bill hp u hw ha).trans_le (add_le_add_right (sum_le_sum ?_) _)
  intro t ht
  have lt := mem_range.mp ht
  have mayRead {f : Ω → ℝ} (h : visible (cut n row mem (t+1)) f) :
      visible (cut n row mem t) f :=
    fun i j hij => h i j (next_cut hw lt i j hij)
  have h₁ : cost p u (v t) = cost p u (z t) + cost p (z t) (v t) :=
    projection hp u (mayRead (hv t lt))
  have h₂ : cost p u (v t) = cost p u (z (t+1)) + cost p (z (t+1)) (v t) :=
    projection hp u (hv t lt)
  have h₃ : cost p u (z (t+1)) = cost p u (z t) + cost p (z t) (z (t+1)) :=
    projection hp u (mayRead (visible_mean p u _))
  change cost p (z t) (z (t+1)) ≤ cost p (z t) (v t)
  linarith only [h₁, h₂, h₃, cost_nonneg hp (z (t+1)) (v t)]

end
end MemoryBill

#print axioms MemoryBill.projection
#print axioms MemoryBill.bill
#print axioms MemoryBill.near_closed
