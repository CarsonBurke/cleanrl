import BamdpHeldPlan
import BamdpBayesFactor

/-!
`BamdpHeldPlan`, and point 5 of "What it adds up to" in THEORY.md, read against their prose.

`HeldPlan`
* `no_past`: `Near` can't hold where a place holds the past, or a clock: nothing is come to twice. So `sure_near`, `chancy_near` are for a body whose places come back exactly.
* `rows_all`: rows that never read too little for any weights of the ball have squares of `d` at least. `rows_one`: for ONE `w` a single row will do, and it is `w`. So `by_rows` is no way to a cheaper doubt; its `Z` has to be the same for all worlds.

Point 5: "not a doubt added to the critic", "`V` holds it already if it reads how much the memory knows".
* `added`, `doubt_added`: in the world of `one_bit` the box doubt and one fixed price on the question loses `lam + η`, less than `1 / K` of what the box doubt alone loses. So what fails there is a doubt that only bounds the error in pay, not an added one.
* `settled`: a `V` that reads whether the memory knows, is right to the letter wherever it does, and has no error at any act of its own life, never tries, and loses the whole gain at every act.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
open Finset Matrix
namespace Bamdp
namespace HeldPlan
namespace Checks

theorem no_past {G A X : Type*} [Fintype X] {Q : Map G A X} {τ : ℝ} {f : G → G → ℝ} (K : Near Q τ f) (len : G → ℕ) (grows : ∀ g a x, len g < len (Q.go g a x)) {g g' : G} (h : g ≠ g') (hl : len g' ≤ len g) : False := by
  have key : ∀ n : ℕ, ∀ g, g ≠ g' → len g' ≤ len g → (n : ℝ) ≤ f g' g := fun n => by
    induction n with
    | zero => intro g _ _; simpa using K.pos g' g
    | succ n ih =>
      intro g h hl
      obtain ⟨a, ha⟩ := K.step g' g h
      have h1 : (n : ℝ) ≤ ∑ x, Q.c g a x * f g' (Q.go g a x) := by
        calc (n : ℝ) = ∑ x, Q.c g a x * n := by rw [← sum_mul, Q.one, one_mul]
          _ ≤ _ := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ih _ (fun e => by have := grows g a x; rw [e] at this; omega) (hl.trans (grows g a x).le)) (Q.nn _ _ _)
      push_cast; linarith
  obtain ⟨n, hn⟩ := exists_nat_gt τ
  linarith [key n g h hl, K.most g' g]

section Rows
variable {j k : Type*} [Fintype j] [Fintype k] [DecidableEq k] {S : ℝ} {Z : Matrix j k ℝ}

theorem rows_all (hS : 0 < S) (h : ∀ w : k → ℝ, w ⬝ᵥ w ≤ S ^ 2 → ∀ i, (Pi.single i 1 : k → ℝ) ⬝ᵥ w ≤ S * √(Z *ᵥ Pi.single i 1 ⬝ᵥ Z *ᵥ Pi.single i 1)) : (Fintype.card k : ℝ) ≤ size Z := by
  have h1 : ∀ i, 1 ≤ ∑ l, Z l i * Z l i := fun i => by
    have h2 := h (Pi.single i S) (by simp [sq]) i
    simp only [mulVec_single_one, single_dotProduct, one_mul, Pi.single_eq_same] at h2
    have h3 : 1 ≤ √(Z.col i ⬝ᵥ Z.col i) := by by_contra h4; nlinarith [not_le.1 h4]
    have := Real.one_le_sqrt.1 h3
    simpa [dotProduct, Matrix.col_apply] using this
  calc (Fintype.card k : ℝ) = ∑ _i : k, (1 : ℝ) := by simp
    _ ≤ ∑ i, ∑ l, Z l i * Z l i := sum_le_sum fun i _ => h1 i
    _ = _ := by rw [sum_comm]; rfl

/-- One row does for one `w`: `w` itself. Its square is 1 at most, whatever `d`. -/
theorem rows_one (hS : 0 < S) {w : k → ℝ} (hw : w ⬝ᵥ w ≤ S ^ 2) : let Z : Matrix Unit k ℝ := fun _ => S⁻¹ • w
    (∀ f : k → ℝ, f ⬝ᵥ w ≤ S * √(Z *ᵥ f ⬝ᵥ Z *ᵥ f)) ∧ size Z ≤ 1 := by
  intro Z
  constructor
  · intro f
    have e : Z *ᵥ f ⬝ᵥ Z *ᵥ f = (S⁻¹ * (f ⬝ᵥ w)) ^ 2 := by
      have : (Z *ᵥ f) () = S⁻¹ * (f ⬝ᵥ w) := by change (S⁻¹ • w) ⬝ᵥ f = _; rw [smul_dotProduct, dotProduct_comm, smul_eq_mul]
      simp only [dotProduct, univ_unique, sum_singleton, PUnit.default_eq_unit] at this ⊢; rw [this, sq]
    rw [e, Real.sqrt_sq_eq_abs, abs_mul, abs_of_pos (inv_pos.2 hS), ← mul_assoc, mul_inv_cancel₀ hS.ne', one_mul]
    exact le_abs_self _
  · have e : size Z = S⁻¹ ^ 2 * (w ⬝ᵥ w) := by
      simp only [size, univ_unique, sum_singleton, Z, smul_dotProduct, dotProduct_smul, smul_eq_mul]; ring
    rw [e, inv_pow, inv_mul_le_iff₀ (by positivity), mul_one]; exact hw
end Rows
end Checks
end HeldPlan

namespace BayesFactor
namespace Checks5
open UntilWrong (Step)

/-! ### A doubt that is added, and does -/

/-- A fixed price on the question, and nothing else. -/
def extra (lam : ℝ) (x : ℕ) (a : Bool) : ℝ := if x = 0 ∧ a = true then lam else 0

/-- Takes an act of the largest claim, the price added. -/
def Priced (lam η ε : ℝ) (π : ℕ → List (Step ℕ Bool) × ℕ → Bool) : Prop :=
  ∀ n R x b, claim (ask 1 lam η ε) (fun _ => 1) R x b + extra lam x b ≤ claim (ask 1 lam η ε) (fun _ => 1) R x (π n (R, x)) + extra lam x (π n (R, x))

theorem added {lam η ε : ℝ} (hη : 0 < η) (hl : 0 ≤ lam) {π} (hπ : Priced lam η ε π) {w : Fin 1 → ℝ} (hw : |w 0| ≤ 1) : (ask 1 lam η ε).lost w π (1 + 1) ([], 0) ≤ lam + η := by
  have hw' := abs_le.1 hw
  have own : ∀ x a i j, (ask 1 lam η ε).φ x a i ≠ 0 → (ask 1 lam η ε).φ x a j ≠ 0 → i = j := fun _ _ _ _ _ _ => Subsingleton.elim _ _
  have h1 : π 1 ([], 0) = true := by
    by_contra h2
    have h3 := hπ 1 [] 0 true
    rw [Bool.eq_false_of_not_eq_true h2] at h3
    simp [claim, ask, Ground.touched, read, dotProduct, extra, abs_of_pos hη] at h3
    linarith
  rw [Ground.lost_succ, h1, ask_road]
  have h2 : (ask 1 lam η ε).gap w 1 0 true ≤ lam + η := Ground.road_le (nx := fun x => x + 1) ask_road w 1 _ _ fun b => by
    have h3 : tail ε w 0 = w 0 := by simp [tail]
    rw [ask_zero, ask_zero, h3]
    have := mul_le_mul_of_nonneg_left hw'.1 hη.le
    cases b <;> simp <;> linarith
  set R := [(ask 1 lam η ε).step w 0 true]
  have h3 : (ask 1 lam η ε).lost w π 1 (R, 0 + 1) = 0 := by
    rw [Ground.lost_succ, Ground.lost_zero, add_zero]
    refine le_antisymm (Ground.road_le (nx := fun x => x + 1) ask_road w 0 _ _ fun b => ?_) (Ground.gap_nonneg _ _ _ _)
    have h4 := hπ 0 R (0 + 1) b
    have h5 : ∀ i ∈ Ground.touched (ask 1 lam η ε).supp R, read (ask 1 lam η ε) R i = w i := read_in own [] 0 true fun i hi => absurd hi (notMem_empty i)
    have h6 : (Ground.touched (ask 1 lam η ε).supp R)ᶜ = ∅ := by
      ext i; simp only [mem_compl, notMem_empty, iff_false, not_not]
      refine mem_union_left _ (mem_filter.2 ⟨mem_univ i, ?_⟩)
      obtain rfl : i = 0 := Subsingleton.elim _ _
      simpa [ask, Ground.step] using hη.ne'
    rw [claim_sub h5, claim_sub h5, h6] at h4
    simp [extra] at h4 ⊢; exact h4
  linarith

/-- **An added doubt does, if it is the right one.** Box doubt and a fixed price on the question, against box doubt alone, in the world of `one_bit`. -/
theorem doubt_added {K : ℝ} (hK : 1 ≤ K) : ∃ lam η ε : ℝ, ∀ π π', Greedy (ask 1 lam η ε) (fun _ => 1) π → Priced lam η ε π' →
    K * av ∅ (fun w => (ask 1 lam η ε).lost w π' (1 + 1) ([], 0)) (fun _ => 1) < av ∅ (fun w => (ask 1 lam η ε).lost w π (1 + 1) ([], 0)) fun _ => 1 := by
  have h0 : 0 < K := by linarith
  have h2 : 1 / (8 * K) ≤ 1 := by rw [div_le_one (by positivity)]; linarith
  refine ⟨1 / (4 * K), 1 / (8 * K), 1 / (8 * K), fun π π' hπ hπ' => ?_⟩
  have h3 := ask_least (w := fun _ : Fin 1 => (1 : ℝ)) (γ := 1) (ε := 1 / (8 * K)) (η := 1 / (8 * K)) (lam := 1 / (4 * K)) π zero_le_one le_rfl
    (Or.inl (rule_passes hπ (by positivity) (by positivity) h2 (fun _ => zero_le_one) (by
      simp only [univ_unique, sum_singleton, mul_one]
      exact one_div_lt_one_div_of_lt (by positivity) (by linarith))))
  have h4 : av ∅ (fun w => (ask 1 (1 / (4 * K)) (1 / (8 * K)) (1 / (8 * K))).lost w π' (1 + 1) ([], 0)) (fun _ => 1) ≤ 1 / (4 * K) + 1 / (8 * K) := by
    rw [← av_const (T := (∅ : Finset (Fin 1))) (w := fun _ => (1 : ℝ)) (1 / (4 * K) + 1 / (8 * K))]
    exact av_le fun ε' => added (by positivity) (by positivity) hπ' (by rw [turn_abs, abs_one])
  simp only [abs_one, univ_unique, sum_singleton, one_mul] at h3
  refine lt_of_lt_of_le ?_ h3
  calc _ ≤ K * (1 / (4 * K) + 1 / (8 * K)) := mul_le_mul_of_nonneg_left h4 h0.le
    _ = 3 / 8 := by field_simp; norm_num
    _ < 1 := by norm_num

/-! ### A `V` that reads what is known, has no error on its own life, and never tries -/

/-- What the unknown act paid, if it was tried. -/
def mem : List (Step Unit Bool) → Option ℝ
  | [] => none
  | s :: R => if s.a then some s.r else mem R

/-- `Q n μ a`: claimed with `n` acts left. It is the whole truth once the act was tried, for every pay `v`; and on the way that is lived, without a try, it solves its equation to the letter. -/
theorem settled (b : ℝ) : ∃ Q : ℕ → Option ℝ → Bool → ℝ, (∀ μ a, Q 0 μ a = 0) ∧
    (∀ n v a, Q (n + 1) (some v) a = (if a then v else b) + max (Q n (some v) false) (Q n (some v) true)) ∧
    (∀ n, Q (n + 1) none false = b + max (Q n none false) (Q n none true)) ∧
    ∀ π : ℕ → List (Step Unit Bool) × Unit → Bool, (∀ n R x a, Q (n + 1) (mem R) a ≤ Q (n + 1) (mem R) (π n (R, x))) →
      ∀ v n, (arm b).lost (fun _ => v) π n ([], ()) = n * max (v - b) 0 := by
  let Q : ℕ → Option ℝ → Bool → ℝ := fun n μ a => match n, μ with
    | 0, _ => 0
    | n + 1, some v => (if a then v else b) + n * max v b
    | n + 1, none => (n + 1) * b - if a then 1 else 0
  refine ⟨Q, fun _ _ => rfl, fun n v a => ?_, fun n => ?_, fun π hπ v => ?_⟩
  · cases n with
    | zero => simp [Q]
    | succ n =>
      simp only [Q, Bool.false_eq_true, ite_false, ite_true]
      rw [max_add_add_right, max_comm b v]; push_cast; ring
  · cases n with
    | zero => simp [Q]
    | succ n =>
      simp only [Q, Bool.false_eq_true, ite_false, ite_true]
      rw [max_eq_left (by linarith)]; push_cast; ring
  · have key : ∀ n R, mem R = none → (arm b).lost (fun _ => v) π n (R, ()) = n * max (v - b) 0 := fun n => by
      induction n with
      | zero => intro R _; rw [Ground.lost_zero]; simp
      | succ n ih =>
        intro R hR
        have h1 : π n (R, ()) = false := by
          by_contra h2
          have h3 := hπ n R () false
          rw [hR, Bool.eq_true_of_not_eq_false h2] at h3
          simp only [Q, Bool.false_eq_true, ite_false, ite_true] at h3; linarith
        rw [Ground.lost_succ, h1, arm_gap, show (arm b).next () false = () from rfl, ih _ (by simp [mem, Ground.step, hR])]
        simp only [Bool.false_eq_true, ite_false]; push_cast; ring
    exact fun n => key n [] rfl
end Checks5
end BayesFactor
end Bamdp

#print axioms Bamdp.HeldPlan.Checks.no_past
#print axioms Bamdp.HeldPlan.Checks.rows_all
#print axioms Bamdp.HeldPlan.Checks.rows_one
#print axioms Bamdp.BayesFactor.Checks5.added
#print axioms Bamdp.BayesFactor.Checks5.doubt_added
#print axioms Bamdp.BayesFactor.Checks5.settled
