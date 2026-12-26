import BamdpBetween

/-!
# `BamdpBetween`, read against its prose

* `swings`: `joined` holds the acts still between changes, and that can't be dropped. Places mix (`C = 3`), the measure is held, and at every moment, by the acts in force, no single act betters anything at the place one is at. But the acts in force change with the place, and an eighth an act is lacking. So who goes on bettering between changes isn't covered: each change of the acts has to count as a change of what is held.
* `planned`: under the same `Mixed` the plan of `HeldPlan` has `2 C R` for each change and nothing left, in place of `(C² + 4 C) R` and `C left`.
* `nought_everywhere`: if nothing is left at all places the acts are the plan.
* `sure_moves`: with one move that surely leads where another act surely doesn't, there is no `C` at all.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
open Finset Matrix
namespace Bamdp
namespace Between
namespace Checks
open Ladder LossyMemory Account HeldPlan
open ActByAct (gain)

section Swing
/-- Two places. An act names one, and leads there 3 times out of 4. -/
noncomputable def loose : Map Bool Bool Bool := ⟨fun _ a x => if x = a then 3 / 4 else 1 / 4, fun _ _ x => x, fun _ _ _ => by split_ifs <;> norm_num, fun _ a => by cases a <;> norm_num [Fintype.sum_bool]⟩

/-- To stay pays: 1 at `true`, 1/4 at `false`. To leave pays nothing. -/
noncomputable def keeps (g a : Bool) : ℝ := if g then (if a then 1 else 0) else if a then 0 else 1 / 4

/-- What is in force where one is: at `true` "always to `true`", at `false` "always to `false`". -/
def force (here : Bool) : ℕ → Bool → Bool := fun _ _ => here

lemma lead (g a : Bool) (F : Bool → ℝ) : ∑ x, loose.c g a x * F (loose.go g a x) = if a then 3 / 4 * F true + 1 / 4 * F false else 1 / 4 * F true + 3 / 4 * F false := by
  cases a <;> simp [loose, Fintype.sum_bool]

lemma loose_mixed : Mixed loose 3 := fun f hf g a g' a' => by
  have := hf true; have := hf false
  rw [lead, lead]; cases a <;> cases a' <;> simp <;> linarith

lemma force_true : ∀ n : ℕ, earn (body loose keeps) (force true) (n + 1) true = earn (body loose keeps) (force true) (n + 1) false + 1 := fun n => by
  rw [worth_succ, worth_succ, lead, lead]; simp [force, keeps]; ring

lemma force_false : ∀ n : ℕ, earn (body loose keeps) (force false) (n + 1) false = earn (body loose keeps) (force false) (n + 1) true + 1 / 4 := fun n => by
  rw [worth_succ, worth_succ, lead, lead]; simp [force, keeps]; ring

/-- **Nothing left at any moment, and an eighth an act is lacking.** -/
theorem swings : Mixed loose 3 ∧ (∀ n g, single loose keeps (force g) n g = 0) ∧ ∀ n : ℕ, (n : ℝ) / 8 - 1 / 4 ≤ short loose keeps (fun n g => force g n g) (n + 1) false := by
  refine ⟨loose_mixed, fun n g => le_antisymm (sup'_le _ _ fun a _ => ?_) (single_nonneg n g), fun n => ?_⟩
  · rw [gain_eq, worth_succ, lead, lead]
    cases n with
    | zero => cases g <;> cases a <;> simp [force, keeps, earn]
    | succ n =>
      have h1 := force_true n; have h2 := force_false n
      cases g <;> cases a <;> simp [force, keeps] at h1 h2 ⊢ <;> linarith
  · have up : ∀ n : ℕ, 3 / 4 * (n : ℝ) ≤ plan loose keeps (n + 1) false ∧ 3 / 4 * (n : ℝ) + 1 ≤ plan loose keeps (n + 1) true := fun n => by
      induction n with
      | zero =>
        have h1 := plan_ge (Q := loose) keeps 0 false true
        have h2 := plan_ge (Q := loose) keeps 0 true true
        rw [lead] at h1 h2; simp [keeps, plan] at h1 h2 ⊢
      | succ n ih =>
        have h1 := plan_ge (Q := loose) keeps (n + 1) false true
        have h2 := plan_ge (Q := loose) keeps (n + 1) true true
        rw [lead] at h1 h2; simp only [keeps, ite_true, ite_false, Bool.false_eq_true] at h1 h2
        push_cast; exact ⟨by linarith [ih.1, ih.2], by linarith [ih.1, ih.2]⟩
    have own : ∀ n : ℕ, earn (body loose keeps) (fun n g => force g n g) (n + 1) false ≤ 5 / 8 * n + 1 / 4 ∧
        earn (body loose keeps) (fun n g => force g n g) (n + 1) true ≤ earn (body loose keeps) (fun n g => force g n g) (n + 1) false + 3 / 2 := fun n => by
      induction n with
      | zero => rw [worth_succ, worth_succ, lead, lead]; simp [force, keeps, earn]; norm_num
      | succ n ih =>
        rw [worth_succ, worth_succ, lead, lead]; simp only [force, keeps, ite_true, ite_false, Bool.false_eq_true] at ih ⊢
        push_cast; exact ⟨by linarith [ih.1, ih.2], by linarith [ih.1, ih.2]⟩
    rw [short]; linarith [(up n).1, (own n).1]
end Swing

section Rest
variable {G A X O : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X}

/-- **Nothing left anywhere is the plan.** -/
theorem nought_everywhere {u : G → A → ℝ} {π : ℕ → G → A} (h : ∀ n g, single Q u π n g ≤ 0) : ∀ n g, earn (body Q u) π n g = plan Q u n g := by
  have up : ∀ n g, short Q u π n g ≤ 0 := fun n => by
    induction n with
    | zero => intro g; simp [short, plan, earn]
    | succ n ih => exact fun g => (short_up n g).trans (add_nonpos (h n g) (sum_nonpos fun x _ => mul_nonpos_of_nonneg_of_nonpos (Q.nn _ _ _) (ih _)))
  have low : ∀ n g, 0 ≤ short Q u π n g := fun n => by
    induction n with
    | zero => intro g; simp [short, plan, earn]
    | succ n ih => exact fun g => (sum_nonneg fun x _ => mul_nonneg (Q.nn _ _ _) (ih _)).trans (short_own n g)
  intro n g
  have h1 := up n g; have h2 := low n g
  simp only [short] at h1 h2; linarith

/-- **One sure move spoils `C`**: an act that surely leads to `y`, and one that surely doesn't. -/
theorem sure_moves {C : ℝ} {g g' : G} {a a' : A} {y : G} (h : ∀ x, Q.go g a x = y) (h' : ∀ x, Q.go g' a' x ≠ y) : ¬ Mixed Q C := fun hC => by
  classical
  have := hC (fun z => if z = y then 1 else 0) (fun z => by split_ifs <;> norm_num) g a g' a'
  simp only [h, h', ite_true, ite_false, mul_one, mul_zero, sum_const_zero, Q.one] at this
  linarith

/-- **The plan, under the same `Mixed`.** Told the moves and what mixes no more than in `joined`: `2 C R` for each change, and nothing is left. -/
theorem planned {k : Type*} [Fintype k] [DecidableEq k] [Nonempty k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E C : ℝ} {N : ℕ} {g₀ : G} (hC : Mixed Q C) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hN : 0 < N) (hB0 : 0 ≤ B)
    (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    {H : Type*} {L : Life H A O} {b : H → G} (K : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (filter φ v ζ E lo R)) (agent Q (filter φ v ζ E lo R)) N (g₀, (1, 0), (1, 0)) ≤
      2 * √(2 * E) * (√B * (nats k B v N / Real.log 2) + √(N * (v * (nats k B v N / Real.log 2)))) + 2 * N * ζ + 2 * (C * R) * (nats k B v N / Real.log 2 + 1) + R := by
  have R0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  exact chancy hv hY hζ hN hB0 hr' hc hS hB hE hlo hhi (fun _ h _ n g g' _ _ => hC.plan_spread (lo := lo) (fun _ _ => cut_low _ _ _) (fun _ _ => cut_top R0 _) n g g') (fun n g g' _ _ => hC.plan_spread hlo hhi n g g') K σ hx
end Rest

end Checks
end Between
end Bamdp

#print axioms Bamdp.Between.Checks.swings
#print axioms Bamdp.Between.Checks.nought_everywhere
#print axioms Bamdp.Between.Checks.sure_moves
#print axioms Bamdp.Between.Checks.planned
