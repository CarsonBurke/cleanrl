import MemoryBill

/-!
# When a change of command changes the landing

One coin times b times the issued change enters the landing. Its
mean-square error contributes b² times the squared change. Observations
about θ are exogenous, so the law of the successive histories x is the
same under every supplied choice of commands. With a fresh, independent
centred perturbation of θ observed as the target, an additional constant
variance cancels. Observing only the resulting pay need not have this property.

u 0 is given. u (t+1) is issued after seeing x t. The total excess over
the best tracking cost is a sum of squared deviations from a single
feedback law, evaluated along the course itself.
-/

namespace SwitchWrite
noncomputable section
open Finset MemoryBill

theorem physical (b θ u v : ℝ) :
    ((v + b * (v-u) - θ)^2 + (v - b * (v-u) - θ)^2)/2 =
      (v-θ)^2 + b^2 * (v-u)^2 := by ring

def price (b : ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 => b^2 * (1 + price b n) / (1 + price b n + b^2)

def bend (b : ℝ) (n : ℕ) := 1 + price b n + b^2
def move (b : ℝ) (n : ℕ) (m x : ℝ) := x + (1 + price b n) / bend b n * (m - x)

theorem nonneg (b : ℝ) (n : ℕ) : 0 ≤ price b n := by
  induction n with
  | zero => simp [price]
  | succ n ih => rw [price]; positivity

theorem pos (b : ℝ) (n : ℕ) : 0 < bend b n := by
  unfold bend
  have := nonneg b n
  positivity

private theorem complete (b m x y : ℝ) (n : ℕ) :
    (1 + price b n)*(y-m)^2 + b^2*(y-x)^2 =
      price b (n+1)*(x-m)^2 + bend b n*(y - move b n m x)^2 := by
  rw [move, price]
  have h := (pos b n).ne'
  unfold bend at *
  field_simp
  ring

variable {Ω H : Type*} [Fintype Ω] {p : Ω → ℝ}

def step (p θ : Ω → ℝ) (x : Ω → H) (b : ℝ) (n : ℕ) (u : Ω → ℝ) : Ω → ℝ :=
  fun i => move b n (mean p θ x i) (u i)

private theorem row (hp : ∀ i, 0 ≤ p i) (θ : Ω → ℝ) (x : Ω → H)
    (b : ℝ) (n : ℕ) {u v : Ω → ℝ} (hu : visible x u) (hv : visible x v) :
    cost p θ v + b^2 * cost p v u + price b n * cost p θ v =
    price b (n+1) * cost p θ u +
      (1 + price b n - price b (n+1)) * cost p θ (mean p θ x) +
      bend b n * cost p v (step p θ x b n u) := by
  have eq :
      (1 + price b n) * cost p (mean p θ x) v + b^2 * cost p v u =
      price b (n+1) * cost p (mean p θ x) u +
      bend b n * cost p v (step p θ x b n u) := by
    unfold cost step
    simp only [mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    have hi := complete b (mean p θ x i) (u i) (v i) n
    linear_combination p i * hi
  rw [projection hp θ hv, projection hp θ hu]
  linear_combination eq

/-- A single end-to-end identity. Its first two costs do not depend
on the writes if the initial command and information are fixed. -/
theorem life (hp : ∀ i, 0 ≤ p i) (θ : Ω → ℝ) (x : ℕ → Ω → H)
    (b : ℝ) (T : ℕ) (u : ℕ → Ω → ℝ)
    (hv : ∀ t < T, visible (x t) (u t) ∧ visible (x t) (u (t+1))) :
    (∑ t ∈ range T, (cost p θ (u (t+1)) + b^2 * cost p (u (t+1)) (u t))) =
      price b T * cost p θ (u 0) +
      (∑ t ∈ range T, (1 + price b (T-(t+1)) - price b (T-t)) *
        cost p θ (mean p θ (x t))) +
      ∑ t ∈ range T, bend b (T-(t+1)) *
        cost p (u (t+1)) (step p θ (x t) b (T-(t+1)) (u t)) := by
  let f := fun t => price b (T-t) * cost p θ (u t)
  have h := sum_range_sub' f T
  rw [show f T = 0 by simp [f, price], sub_zero, show f 0 = price b T * cost p θ (u 0) by simp [f]] at h
  rw [← h, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun t ht => ?_
  have hh := mem_range.mp ht
  obtain ⟨a, c⟩ := hv t hh
  have hr := row hp θ (x t) b (T-(t+1)) a c
  rw [show T - (t+1) + 1 = T-t by omega] at hr
  unfold f
  linear_combination hr

/-- Nested histories retain the preceding command. The recursion
that makes every deviation zero is therefore a feasible course. -/
theorem attainable (p θ : Ω → ℝ) (x : ℕ → Ω → H) (b : ℝ) (T : ℕ)
    (u₀ : Ω → ℝ) (start : visible (x 0) u₀)
    (keeps : ∀ t i j, x (t+1) i = x (t+1) j → x t i = x t j) :
    ∃ u : ℕ → Ω → ℝ, u 0 = u₀ ∧ ∀ t,
      visible (x t) (u t) ∧ visible (x t) (u (t+1)) ∧
        u (t+1) = step p θ (x t) b (T-(t+1)) (u t) := by
  let u := Nat.rec (motive := fun _ => Ω → ℝ) u₀
    (fun t v => step p θ (x t) b (T-(t+1)) v)
  have vis (t : ℕ) (h : visible (x t) (u t)) : visible (x t) (u (t+1)) := by
    intro i j he
    change move b _ (mean p θ (x t) i) (u t i) = move b _ (mean p θ (x t) j) (u t j)
    rw [h i j he, visible_mean p θ (x t) i j he]
  refine ⟨u, rfl, fun t => ?_⟩
  have h : visible (x t) (u t) := by
    induction t with
    | zero => exact start
    | succ t ih => exact fun i j e => vis t ih i j (keeps t i j e)
  exact ⟨h, vis t h, rfl⟩

/-- A supplied future write that uses a one-row-old slope can itself
make adjustment costly, even with no physical switching effect. -/
theorem stale (gap d : ℝ) :
    ((d-gap)^2 + d^2)/2 = gap^2/4 + (d-gap/2)^2 := by ring

end
end SwitchWrite

#print axioms SwitchWrite.physical
#print axioms SwitchWrite.life
#print axioms SwitchWrite.stale
#print axioms SwitchWrite.attainable
