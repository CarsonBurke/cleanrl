import Mathlib.Tactic
import Mathlib.LinearAlgebra.Dual.Lemmas

/-!
What the planner is asked to do.
P1: with the dynamics completely KNOWN and linear in 2nm + n + 1 features, planning decides SAT.
P2: with one single behavior and unknown dynamics, evaluating optimism decides MaxCut.
P3: with no prior restriction on the world, optimism is indifferent between all untried directions.
-/
open Finset

namespace NeonPlanning

/-! ### P1. SAT inside `s' = W φ(s,a)` with W known -/

/-- A formula: `sat j i b` says that giving variable `i` the value `b` satisfies clause `j`. -/
abbrev Formula (n m : ℕ) := Fin m → Fin n → Bool → Bool

/-- State: one-hot clock `τ ∈ ℝ^(n+1)` and one flag per clause, 1 = not yet satisfied. -/
abbrev State (n m : ℕ) := (Fin (n + 1) ⊕ Fin m) → ℝ
/-- Feature index: the clock itself, and clock × action × clause flag. Total `n + 1 + 2 n m`. -/
abbrev Feat (n m : ℕ) := Fin (n + 1) ⊕ (Fin n × Bool × Fin m)

theorem card_feat (n m : ℕ) : Fintype.card (Feat n m) = n + 1 + n * (2 * m) := by
  simp [Fintype.card_sum, Fintype.card_prod]

/-- Fixed features (bilinear in state × action); they do not depend on the formula. -/
def φ {n m : ℕ} (s : State n m) (a : Bool) : Feat n m → ℝ
  | .inl t => s (.inl t)
  | .inr (i, b, j) => s (.inl i.castSucc) * (if a = b then 1 else 0) * s (.inr j)

/-- The known dynamics matrix, with 0/1 entries read off the formula. -/
def W {n m : ℕ} (F : Formula n m) : (Fin (n + 1) ⊕ Fin m) → Feat n m → ℝ
  | .inl t, .inl t' => if (t : ℕ) = t' + 1 then 1 else 0
  | .inl _, .inr _ => 0
  | .inr _, .inl _ => 0
  | .inr j, .inr (i, b, j') => if j' = j ∧ F j i b = false then 1 else 0

def step {n m : ℕ} (F : Formula n m) (s : State n m) (a : Bool) : State n m :=
  fun k => ∑ f, W F k f * φ s a f

def start (n m : ℕ) : State n m
  | .inl t => if (t : ℕ) = 0 then 1 else 0
  | .inr _ => 1

/-- State after the first `t` actions of the open-loop plan `x`. -/
def roll {n m : ℕ} (F : Formula n m) (x : ℕ → Bool) : ℕ → State n m
  | 0 => start n m
  | t + 1 => step F (roll F x t) (x t)

theorem roll_eq {n m : ℕ} (F : Formula n m) (x : ℕ → Bool) (t : ℕ) (ht : t ≤ n) :
    (∀ k : Fin (n + 1), roll F x t (.inl k) = if (k : ℕ) = t then 1 else 0) ∧
    ∀ j, roll F x t (.inr j) = if ∀ i : Fin n, (i : ℕ) < t → F j i (x i) = false then 1 else 0 := by
  induction t with
  | zero => exact ⟨fun k => rfl, fun j => by simp [roll, start]⟩
  | succ t ih =>
    obtain ⟨hc, hu⟩ := ih (Nat.le_of_succ_le ht)
    have htn : t < n := ht
    constructor
    · intro k
      simp only [roll, step, Fintype.sum_sum_type, W, φ, hc, zero_mul, sum_const_zero, add_zero]
      rw [Finset.sum_eq_single (⟨t, by omega⟩ : Fin (n + 1))]
      · simp
      · intro b _ hb
        have : (b : ℕ) ≠ t := fun h => hb (Fin.ext h)
        simp [this]
      · simp
    · intro j
      simp only [roll, step, Fintype.sum_sum_type, W, φ, zero_mul, sum_const_zero, zero_add,
        Fintype.sum_prod_type, hc, hu]
      rw [Finset.sum_eq_single (⟨t, htn⟩ : Fin n), Finset.sum_eq_single (x t), Finset.sum_eq_single j]
      · have hiff : (∀ i : Fin n, (i : ℕ) < t + 1 → F j i (x i) = false) ↔
            F j ⟨t, htn⟩ (x t) = false ∧ ∀ i : Fin n, (i : ℕ) < t → F j i (x i) = false := by
          constructor
          · exact fun h => ⟨h ⟨t, htn⟩ (Nat.lt_succ_self t), fun i hi => h i (Nat.lt_succ_of_lt hi)⟩
          · rintro ⟨h1, h2⟩ i hi
            rcases Nat.lt_succ_iff_lt_or_eq.mp hi with h | h
            · exact h2 i h
            · have : i = ⟨t, htn⟩ := Fin.ext h
              subst this; exact h1
        simp only [hiff]
        by_cases h1 : F j ⟨t, htn⟩ (x t) = false <;> simp [h1]
      · intro b _ hb; simp [hb]
      · simp
      · intro b _ hb; simp [hb.symm]
      · simp
      · intro b _ hb
        have : (b : ℕ) ≠ t := fun h => hb (Fin.ext h)
        simp [this]
      · simp

/-- Known, linear terminal reward: minus the number of unsatisfied clauses. -/
def ret {n m : ℕ} (F : Formula n m) (x : ℕ → Bool) : ℝ := -∑ j, roll F x n (.inr j)

/-- P1. The best return in this fully known world is 0 exactly when the formula is satisfiable. -/
theorem planning_decides_sat {n m : ℕ} (F : Formula n m) :
    (∃ x, ret F x = 0) ↔ ∃ x : ℕ → Bool, ∀ j, ∃ i : Fin n, F j i (x i) = true := by
  refine exists_congr fun x => ?_
  have hu := (roll_eq F x n le_rfl).2
  unfold ret
  rw [neg_eq_zero, Finset.sum_eq_zero_iff_of_nonneg]
  · refine ⟨fun h j => ?_, fun h j _ => ?_⟩
    · have := h j (mem_univ j)
      rw [hu] at this
      by_contra hne
      push Not at hne
      simp [hne] at this
    · obtain ⟨i, hi⟩ := h j
      rw [hu, ite_eq_right]
      intro hall
      simp [hall i i.isLt] at hi
  · intro j _; rw [hu]; split_ifs <;> norm_num

theorem ret_eq {n m : ℕ} (F : Formula n m) (x : ℕ → Bool) :
    ret F x = -((univ.filter fun j => ∀ i : Fin n, F j i (x i) = false).card : ℝ) := by
  have hu := (roll_eq F x n le_rfl).2
  unfold ret
  simp only [hu, Fin.is_lt, true_imp_iff]
  rw [card_filter]; push_cast; rfl

/-- P1'. No learning is left in this world, yet any agent whose total regret over `N` episodes is at most `B < N`
has played a satisfying assignment. A polynomial-time agent with regret `≤ d Δ` would therefore solve SAT. -/
theorem bounded_regret_solves_sat {n m : ℕ} (F : Formula n m) (x : ℕ → ℕ → Bool) (N : ℕ) (B : ℝ) (hB : B < N)
    (hreg : ∑ t ∈ range N, (0 - ret F (x t)) ≤ B) :
    ∃ t < N, ∀ j, ∃ i : Fin n, F j i (x t i) = true := by
  by_contra hne
  push Not at hne
  have h1 : ∀ t ∈ range N, (1 : ℝ) ≤ 0 - ret F (x t) := by
    intro t ht
    obtain ⟨j, hj⟩ := hne t (mem_range.mp ht)
    rw [ret_eq, zero_sub, neg_neg, Nat.one_le_cast, Nat.one_le_iff_ne_zero, ← Nat.pos_iff_ne_zero, card_pos]
    exact ⟨j, mem_filter.mpr ⟨mem_univ j, fun i => by simpa using hj i⟩⟩
  have h2 := sum_le_sum h1
  simp only [sum_const, card_range, nsmul_eq_mul, mul_one] at h2
  linarith

/-! ### P2. Optimism is hard even when there is nothing to plan -/

/-- Two-step system without any choice of action: `s₁ = w` (the unknown column of `W` on the constant feature,
prior support = all sign vectors) and return `∑ᵢⱼ Aᵢⱼ (1 - wᵢ wⱼ)/2`, linear in the products `s₁ᵢ s₁ⱼ`. -/
noncomputable def oneRet {n : ℕ} (A : Fin n → Fin n → ℝ) (w : Fin n → ℝ) : ℝ := ∑ i, ∑ j, A i j * ((1 - w i * w j) / 2)

/-- Weight of a cut, over ordered pairs. -/
noncomputable def cut {n : ℕ} (A : Fin n → Fin n → ℝ) (S : Fin n → Bool) : ℝ :=
  ∑ i, ∑ j, if S i = S j then 0 else A i j

/-- P2. The optimistic value of this single behavior reaches `k` iff the graph has a cut of weight `k`.
Playing the behavior once would have revealed its value. -/
theorem optimism_decides_maxcut {n : ℕ} (A : Fin n → Fin n → ℝ) (k : ℝ) :
    (∃ w : Fin n → ℝ, (∀ i, w i = 1 ∨ w i = -1) ∧ k ≤ oneRet A w) ↔ ∃ S, k ≤ cut A S := by
  have key : ∀ S : Fin n → Bool, oneRet A (fun i => if S i then 1 else -1) = cut A S := by
    intro S
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    cases hi : S i <;> cases hj : S j <;> norm_num [hi, hj]
  constructor
  · rintro ⟨w, hw, hk⟩
    refine ⟨fun i => decide (w i = 1), ?_⟩
    rw [← key]
    convert hk using 2
    funext i
    rcases hw i with h | h <;> rw [h] <;> norm_num
  · rintro ⟨S, hS⟩
    exact ⟨_, fun i => by cases S i <;> simp, (key S).symm ▸ hS⟩

/-! ### P3. Without a prior restriction optimism gives no guidance -/

/-- Any behavior outside the known span has unbounded optimistic value, so optimism ranks all of them equally. -/
theorem unrestricted_optimism_is_blind {V : Type*} [AddCommGroup V] [Module ℝ V] (K : Submodule ℝ V)
    (θ : V →ₗ[ℝ] ℝ) (v : V) (hv : v ∉ K) (M : ℝ) :
    ∃ θ' : V →ₗ[ℝ] ℝ, (∀ u ∈ K, θ' u = θ u) ∧ θ' v = M := by
  obtain ⟨f, hf, hK⟩ := Submodule.exists_le_ker_of_notMem hv
  refine ⟨θ + ((M - θ v) / f v) • f, fun u hu => ?_, ?_⟩
  · have : f u = 0 := hK hu
    simp [this]
  · simp [div_mul_cancel₀ _ hf]

end NeonPlanning

#print axioms NeonPlanning.card_feat
#print axioms NeonPlanning.planning_decides_sat
#print axioms NeonPlanning.bounded_regret_solves_sat
#print axioms NeonPlanning.optimism_decides_maxcut
#print axioms NeonPlanning.unrestricted_optimism_is_blind
