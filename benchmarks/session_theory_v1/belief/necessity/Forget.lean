import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic

/-! # When an old skill survives practice of another one

`q` is the feature vector (key) of the old behaviour, `q ⬝ᵥ S` its readout. One value channel is enough. -/

open Finset Matrix

namespace Necessity.Forget

variable {ι : Type*} [Fintype ι]

/-- One KDA write: `S ← (I - β k kᵀ) diag(α) S + β k v`. -/
def write (α : ι → ℝ) (β : ℝ) (k S : ι → ℝ) (v : ℝ) : ι → ℝ := α * S + (β * (v - k ⬝ᵥ (α * S))) • k

lemma read_write (α : ι → ℝ) (β : ℝ) (k S : ι → ℝ) (v : ℝ) (q : ι → ℝ) :
    q ⬝ᵥ write α β k S v = (q * α) ⬝ᵥ S + β * (q ⬝ᵥ k) * (v - k ⬝ᵥ (α * S)) := by
  have : q ⬝ᵥ (α * S) = (q * α) ⬝ᵥ S := by simp only [dotProduct, Pi.mul_apply, mul_assoc]
  rw [write, dotProduct_add, dotProduct_smul, this, smul_eq_mul]; ring

/-- State after `T` writes. -/
def run (α : ℕ → ι → ℝ) (β : ℕ → ℝ) (k : ℕ → ι → ℝ) (v : ℕ → ℝ) (S : ι → ℝ) : ℕ → ι → ℝ
  | 0 => S
  | t + 1 => write (α t) (β t) (k t) (run α β k v S t) (v t)

lemma run_congr (α : ℕ → ι → ℝ) (β : ℕ → ℝ) (k : ℕ → ι → ℝ) {v v' : ℕ → ℝ} (S : ι → ℝ) (T : ℕ) (h : ∀ t < T, v t = v' t) :
    run α β k v S T = run α β k v' S T := by
  induction T with
  | zero => rfl
  | succ T ih => simp only [run, ih fun t ht => h t (ht.trans (Nat.lt_succ_self T)), h T (Nat.lt_succ_self T)]

/-- **Exact condition.** Decay gates in `[0,1]`, any schedule of gates and keys that does not depend on the stored content
(input-only gating). The readout of the old skill survives `T` writes, whatever was stored and whatever is written, iff at
EVERY step there is no decay on the features it uses and the write direction is orthogonal to it. (For gates read from the
state only `←` applies: see `bayes_movement_budget` for what such gates can do instead.) -/
theorem preserved_iff (α : ℕ → ι → ℝ) (β : ℕ → ℝ) (k : ℕ → ι → ℝ) (hα : ∀ t i, 0 ≤ α t i ∧ α t i ≤ 1) (q : ι → ℝ) (T : ℕ) :
    (∀ S v, q ⬝ᵥ run α β k v S T = q ⬝ᵥ S) ↔
      ∀ t < T, (∀ i, q i ≠ 0 → α t i = 1) ∧ β t * (q ⬝ᵥ k t) = 0 := by
  classical
  constructor
  · suffices h : ∀ T (q' c : ι → ℝ), (∀ i, 0 ≤ c i ∧ c i ≤ 1) → q' = c * q → (∀ S v, q' ⬝ᵥ run α β k v S T = q ⬝ᵥ S) →
        q' = q ∧ ∀ t < T, (∀ i, q i ≠ 0 → α t i = 1) ∧ β t * (q ⬝ᵥ k t) = 0 from fun hp =>
      (h T q 1 (fun i => by simp) (by simp) hp).2
    intro T
    induction T with
    | zero =>
      intro q' c _ _ hp
      refine ⟨?_, by simp⟩
      funext i
      simpa [run] using hp (Pi.single i 1) 0
    | succ T ih =>
      intro q' c hc hq hp
      have hβ : β T * (q' ⬝ᵥ k T) = 0 := by
        have e1 := hp 0 (fun _ => 0)
        have e2 := hp 0 (fun t => if t = T then 1 else 0)
        have e3 : run α β k (fun t => if t = T then (1 : ℝ) else 0) 0 T = run α β k (fun _ => 0) 0 T :=
          run_congr _ _ _ _ _ fun t ht => by simp [ht.ne]
        simp only [run, read_write, e3, ite_true] at e1 e2
        linarith
      have hp' : ∀ S v, (q' * α T) ⬝ᵥ run α β k v S T = q ⬝ᵥ S := fun S v => by
        have := hp S v
        simpa only [run, read_write, hβ, zero_mul, add_zero] using this
      obtain ⟨h1, h2⟩ := ih (q' * α T) (c * α T) (fun i => ⟨mul_nonneg (hc i).1 (hα T i).1,
        by have := hc i; have := hα T i; show c i * α T i ≤ 1; nlinarith⟩) (by rw [hq]; ring) hp'
      have hone : ∀ i, q i ≠ 0 → c i = 1 ∧ α T i = 1 := by
        intro i hi
        have e := congrFun h1 i
        simp only [hq, Pi.mul_apply] at e
        have e' : c i * α T i = 1 := by
          have : (c i * α T i - 1) * q i = 0 := by linarith
          rcases mul_eq_zero.1 this with h | h
          · linarith
          · exact absurd h hi
        have := hc i; have := hα T i
        constructor <;> nlinarith
      have hqq : q' = q := by
        funext i
        by_cases hi : q i = 0
        · simp [hq, hi]
        · simp [hq, (hone i hi).1]
      refine ⟨hqq, fun t ht => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 ht with h | rfl
      · exact h2 t h
      · exact ⟨fun i hi => (hone i hi).2, by rw [← hqq]; exact hβ⟩
  · intro h S v
    induction T with
    | zero => rfl
    | succ T ih =>
      have hT := h T (Nat.lt_succ_self T)
      have : q * α T = q := by
        funext i
        by_cases hi : q i = 0
        · simp [hi]
        · simp [hT.1 i hi]
      rw [run, read_write, hT.2, this, zero_mul, add_zero]
      exact ih fun t ht => h t (ht.trans (Nat.lt_succ_self T))

/-- With uniform decay `a` and practice orthogonal to the old skill, its readout is exactly `a^T` times the stored one. -/
theorem decay_exact (a : ℝ) (β : ℕ → ℝ) (k : ℕ → ι → ℝ) (v : ℕ → ℝ) (S q : ι → ℝ) (T : ℕ) (h : ∀ t < T, q ⬝ᵥ k t = 0) :
    q ⬝ᵥ run (fun _ _ => a) β k v S T = a ^ T * (q ⬝ᵥ S) := by
  induction T with
  | zero => simp [run]
  | succ T ih =>
    rw [run, read_write, h T (Nat.lt_succ_self T), mul_zero, zero_mul, add_zero]
    have : (q * fun _ => a) = a • q := by funext i; simp [mul_comm]
    rw [this, smul_dotProduct, ih fun t ht => h t (ht.trans (Nat.lt_succ_self T)), smul_eq_mul]; ring

/-- **Forgetting time.** The old skill is worth `g`, the practised one `h < g`. Once the gap `T` reaches
`log(g/h) / (1-a)` the memory ranks the old skill below the new one, so a policy that acts on the readout does not go back
and pays `g - h` on every later step. -/
theorem forgotten_after {a g h : ℝ} (ha0 : 0 < a) (_ha : a < 1) (hh : 0 < h) (hgh : h < g) (T : ℕ)
    (hT : Real.log (g / h) ≤ T * (1 - a)) : a ^ T * g ≤ h := by
  have hg : 0 < g := hh.trans hgh
  have h1 : Real.log a ≤ a - 1 := Real.log_le_sub_one_of_pos ha0
  have h2 : Real.log (a ^ T) ≤ Real.log (h / g) := by
    rw [Real.log_pow, ← inv_div g h, Real.log_inv]
    have : (T : ℝ) * Real.log a ≤ T * (a - 1) := by gcongr
    linarith
  have h3 := (Real.log_le_log_iff (by positivity) (by positivity)).1 h2
  rwa [le_div_iff₀ hg] at h3

/-- Conversely the old skill keeps its rank through a gap `T` if `T (1-a) / a < log(g/h)`. -/
theorem kept_if {a g h : ℝ} (ha0 : 0 < a) (hh : 0 < h) (hgh : h < g) (T : ℕ)
    (hT : T * ((1 - a) / a) < Real.log (g / h)) : h < a ^ T * g := by
  have hg : 0 < g := hh.trans hgh
  have h1 : -((1 - a) / a) ≤ Real.log a := by
    have := Real.log_le_sub_one_of_pos (inv_pos.2 ha0)
    rw [Real.log_inv] at this
    have e : (1 - a) / a = a⁻¹ - 1 := by field_simp
    linarith
  have h2 : Real.log (h / g) < Real.log (a ^ T) := by
    rw [Real.log_pow, ← inv_div g h, Real.log_inv]
    have : (T : ℝ) * -((1 - a) / a) ≤ T * Real.log a := by gcongr
    linarith
  have h3 := (Real.log_lt_log_iff (by positivity) (by positivity)).1 h2
  rwa [div_lt_iff₀ hg] at h3

/-- **Interference without any decay.** All data are noiseless and consistent with one world `W`. After `T` constant-gain
writes at a unit key `k`, the error at the old skill has moved by exactly `(q·k)(1 - (1-β)^T)` times the initial error
at `k`. If the old skill was read perfectly, it ends with error `-(q·k)(1-(1-β)^T)(k·(W-S))`. -/
theorem lms_interference (β : ℝ) (k W S q : ι → ℝ) (hk : k ⬝ᵥ k = 1) (T : ℕ) :
    q ⬝ᵥ (W - run (fun _ _ => 1) (fun _ => β) (fun _ => k) (fun _ => k ⬝ᵥ W) S T) =
      q ⬝ᵥ (W - S) - (q ⬝ᵥ k) * (1 - (1 - β) ^ T) * (k ⬝ᵥ (W - S)) := by
  suffices h : ∀ T, W - run (fun _ _ => 1) (fun _ => β) (fun _ => k) (fun _ => k ⬝ᵥ W) S T =
      (W - S) - ((1 - (1 - β) ^ T) * (k ⬝ᵥ (W - S))) • k by
    rw [h, dotProduct_sub, dotProduct_smul, smul_eq_mul]; ring
  intro T
  induction T with
  | zero => simp [run]
  | succ T ih =>
    set R := run (fun _ _ => 1) (fun _ => β) (fun _ => k) (fun _ => k ⬝ᵥ W) S T with hR
    have e : ((fun _ => 1) * R : ι → ℝ) = R := by funext i; simp
    have hRW : k ⬝ᵥ W - k ⬝ᵥ R = (1 - β) ^ T * (k ⬝ᵥ (W - S)) := by
      rw [← dotProduct_sub, ih, dotProduct_sub, dotProduct_smul, hk, smul_eq_mul]; ring
    rw [run, ← hR, write, e, hRW, ← sub_sub, ih, sub_sub, ← add_smul]
    congr 2; ring

/-! ### The Bayes gain protects old skills through coverage -/

/-- Coverage after one more visit to `k` (observation noise `σ`). -/
noncomputable def cover (σ : ℝ) (P : Matrix ι ι ℝ) (k : ι → ℝ) : Matrix ι ι ℝ :=
  P - (σ + k ⬝ᵥ P *ᵥ k)⁻¹ • vecMulVec (P *ᵥ k) (P *ᵥ k)

lemma quad_cover (σ : ℝ) (P : Matrix ι ι ℝ) (k q : ι → ℝ) :
    q ⬝ᵥ cover σ P k *ᵥ q = q ⬝ᵥ P *ᵥ q - (q ⬝ᵥ P *ᵥ k) ^ 2 / (σ + k ⬝ᵥ P *ᵥ k) := by
  rw [cover, sub_mulVec, dotProduct_sub, smul_mulVec, dotProduct_smul, vecMulVec_mulVec, smul_eq_mul]
  rw [dotProduct_comm (P *ᵥ k) q]
  simp only [dotProduct, Pi.smul_apply, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  rw [← sum_congr rfl fun i _ => (mul_assoc (q i) ((P *ᵥ k) i) _), ← sum_mul]; ring

lemma cs {P : Matrix ι ι ℝ} (hP : P.PosSemidef) (q k : ι → ℝ) : (q ⬝ᵥ P *ᵥ k) ^ 2 ≤ (q ⬝ᵥ P *ᵥ q) * (k ⬝ᵥ P *ᵥ k) := by
  have hs : k ⬝ᵥ P *ᵥ q = q ⬝ᵥ P *ᵥ k := by
    have : Pᵀ = P := by simpa using hP.isHermitian.eq
    rw [dotProduct_mulVec, ← mulVec_transpose, this, dotProduct_comm]
  have h : ∀ x : ℝ, 0 ≤ (k ⬝ᵥ P *ᵥ k) * (x * x) + (2 * (q ⬝ᵥ P *ᵥ k)) * x + q ⬝ᵥ P *ᵥ q := fun x => by
    have := hP.dotProduct_mulVec_nonneg (q + x • k)
    simp only [star_trivial, mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct,
      smul_eq_mul, hs] at this
    linarith
  have := discrim_le_zero h
  rw [discrim] at this; linarith

lemma cover_psd {σ : ℝ} (hσ : 0 < σ) {P : Matrix ι ι ℝ} (hP : P.PosSemidef) (k : ι → ℝ) : (cover σ P k).PosSemidef := by
  have hk : 0 ≤ k ⬝ᵥ P *ᵥ k := by simpa using hP.dotProduct_mulVec_nonneg k
  refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun q => ?_
  · unfold cover
    refine hP.isHermitian.sub ?_
    ext i j; simp [vecMulVec_apply, mul_comm]
  · rw [star_trivial, quad_cover, sub_nonneg, div_le_iff₀ (by positivity)]
    have hq : 0 ≤ q ⬝ᵥ P *ᵥ q := by simpa using hP.dotProduct_mulVec_nonneg q
    nlinarith [cs hP q k]

noncomputable def coverRun (σ : ℝ) (k : ℕ → ι → ℝ) (P : Matrix ι ι ℝ) : ℕ → Matrix ι ι ℝ
  | 0 => P
  | t + 1 => cover σ (coverRun σ k P t) (k t)

/-- The Bayes write moves the readout at `q` by `(q·P k)/(σ + k·P k)` times the innovation, whose predictive variance is
`σ + k·P k`. So this is the expected squared movement at step `t`. -/
noncomputable def movement (σ : ℝ) (P : Matrix ι ι ℝ) (k q : ι → ℝ) : ℝ :=
  ((q ⬝ᵥ P *ᵥ k) / (σ + k ⬝ᵥ P *ᵥ k)) ^ 2 * (σ + k ⬝ᵥ P *ᵥ k)

/-- **Coverage is a finite movement budget.** Over any number of writes at any keys, the total expected squared movement
of the old skill's readout equals the drop in its variance, hence never exceeds the variance `q·P q` it had when practice
of it stopped. No dependence on `T`, on overlap, or on what is practised. -/
theorem bayes_movement_budget {σ : ℝ} (hσ : 0 < σ) {P : Matrix ι ι ℝ} (hP : P.PosSemidef) (k : ℕ → ι → ℝ) (q : ι → ℝ)
    (T : ℕ) : ∑ t ∈ range T, movement σ (coverRun σ k P t) (k t) q = q ⬝ᵥ P *ᵥ q - q ⬝ᵥ coverRun σ k P T *ᵥ q ∧
      ∑ t ∈ range T, movement σ (coverRun σ k P t) (k t) q ≤ q ⬝ᵥ P *ᵥ q := by
  have psd : ∀ t, (coverRun σ k P t).PosSemidef := fun t => by
    induction t with
    | zero => exact hP
    | succ t ih => exact cover_psd hσ ih _
  have h1 : ∑ t ∈ range T, movement σ (coverRun σ k P t) (k t) q = q ⬝ᵥ P *ᵥ q - q ⬝ᵥ coverRun σ k P T *ᵥ q := by
    induction T with
    | zero => simp [coverRun]
    | succ T ih =>
      have hk : 0 ≤ k T ⬝ᵥ coverRun σ k P T *ᵥ k T := by simpa using (psd T).dotProduct_mulVec_nonneg (k T)
      rw [sum_range_succ, ih, coverRun, quad_cover, movement]
      field_simp; ring
  refine ⟨h1, ?_⟩
  have : 0 ≤ q ⬝ᵥ coverRun σ k P T *ᵥ q := by simpa using (psd T).dotProduct_mulVec_nonneg q
  rw [h1]; linarith

end Necessity.Forget

#print axioms Necessity.Forget.preserved_iff
#print axioms Necessity.Forget.forgotten_after
#print axioms Necessity.Forget.kept_if
#print axioms Necessity.Forget.lms_interference
#print axioms Necessity.Forget.bayes_movement_budget
