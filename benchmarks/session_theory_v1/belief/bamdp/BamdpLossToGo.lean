import BamdpPriceOfNats

/-!
# The loss still to come

`NearBayes` counts claims, `PriceOfNats` nats: each takes a quantity that falls as the agent learns and prices acts by it, and each fails where the other holds. The quantity needn't be chosen. It is `U n R x`, the loss still to come with `n` acts left,
of the record and of where one stands, and it has a Bellman equation of its own: no discount, no rate, nothing left once what matters is known.

* `exact`: the equation `U (n + 1) = min over acts (price + mean of U n after it)` has a solution, `least`, and who acts by it pays the least there is. This is the Bellman equation over the history, for the loss.
* `all_pay`: a `U` that no act beats is a lower bound for every agent, the Bayes-optimal one too.
* `factor`, `near_bayes`: **a factor stays a factor.** Who pays at each act at most `κ` times what the act takes off such a `U` loses at most `κ` times what any agent loses, but for `(κ + 1) D`, however long the life. Errors an act makes in proportion to its price don't add up;
  those that come where nothing is given away do (`free`).
* `hindsight`: what an act gave away can be judged by any later posterior without bias. That is one draw, not the mean.

What it does not say. `factor` is two telescoping sums; the weight is in `Below` and `Pays`. How to find such a `U`, or acts that pay so little. `Below` is asked for at every act and every record that can come, not only along the life. `hindsight` is for the exact posterior; what a lossy memory's later judgement is off by isn't bounded, and one life gives one falling course of `U`.
Finitely many worlds. Not new in kind: sub- and supersolutions of a positive stochastic shortest path problem, on beliefs; that a posterior's mean is a martingale is Doob's.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace LossToGo
open UntilWrong (Step World tot tot_nil tot_cons)
open SecondHead (Claims along)
open PriceOfNats

variable {X A O Θ : Type*} [Fintype O] [Fintype Θ]

section Defs
variable (w : Θ → World X A O) (ρ : Θ → ℝ)

/-- What `V` is in the mean of the posterior after one act. -/
noncomputable def after (V : List (Step X A) → X → ℝ) (R : List (Step X A)) (x : X) (a : A) : ℝ :=
  ∑ θ, post w ρ R θ * ∑ o, (w θ).p x a o * V ((w θ).step x a o :: R) ((w θ).step x a o).y

/-- **No act is cheaper than what it takes off `U`.** -/
def Below (f : Θ → X → A → ℝ) (U : ℕ → List (Step X A) → X → ℝ) : Prop :=
  (∀ R x, U 0 R x ≤ 0) ∧ ∀ n R x a, 0 < whole w ρ R → U (n + 1) R x ≤ costs w ρ f R x a + after w ρ (U n) R x a

/-- **Agent `π`, which may know how many acts are left, pays at most `κ` times what its acts take off `U`**, and `free` beside it. -/
def Pays (f : Θ → X → A → ℝ) (U : ℕ → List (Step X A) → X → ℝ) (κ : ℝ) (free : List (Step X A) → X → ℝ) (N : ℕ) (π : List (Step X A) → X → A) : Prop :=
  (∀ R x, 0 ≤ U 0 R x) ∧ ∀ n R x, n + 1 + R.length = N → 0 < whole w ρ R → costs w ρ f R x (π R x) ≤ κ * (U (n + 1) R x - after w ρ (U n) R x (π R x)) + free R x

/-- The least mean price of the acts that are left. -/
noncomputable def least [Fintype A] [Nonempty A] (f : Θ → X → A → ℝ) : ℕ → List (Step X A) → X → ℝ
  | 0 => fun _ _ => 0
  | n + 1 => fun R x => univ.inf' univ_nonempty fun a => costs w ρ f R x a + after w ρ (least f n) R x a
end Defs

variable {w : Θ → World X A O} {ρ : Θ → ℝ} {f : Θ → X → A → ℝ} {U : ℕ → List (Step X A) → X → ℝ} {π σ : List (Step X A) → X → A} {x₀ : X} {κ D : ℝ}

/-- The whole argument: what is paid from a record on is at most `U`, if every act pays for what it leaves. -/
lemma paid (hρ : ∀ θ, 0 ≤ ρ θ) (g : Θ → List (Step X A) → X → A → ℝ) (N : ℕ) (h0 : ∀ R x, 0 ≤ U 0 R x)
    (h : ∀ n R x, n + 1 + R.length = N → 0 < whole w ρ R → ∑ θ, post w ρ R θ * g θ R x (π R x) + after w ρ (U n) R x (π R x) ≤ U (n + 1) R x) :
    ∀ n R x, n + R.length = N → on w ρ π (fun θ R => along (fun R s => g θ R s.x s.a) R) n R x ≤ ∑ θ, mass w ρ R θ * along (fun R s => g θ R s.x s.a) R + whole w ρ R * U n R x
  | 0, R, x, _ => by
    have := mul_nonneg (sum_nonneg fun θ (_ : θ ∈ univ) => mass_nonneg (w := w) hρ θ R) (h0 R x)
    simp only [on, World.mean]; unfold whole; linarith
  | n + 1, R, x, hN => by
    by_cases hR : 0 < whole w ρ R
    · rw [on_succ]
      refine (sum_le_sum fun s _ => paid hρ g N h0 h n (s :: R) s.y (by rw [List.length_cons]; omega)).trans ?_
      have e : ∀ s : Step X A, ∑ θ, mass w ρ (s :: R) θ * along (fun R s => g θ R s.x s.a) (s :: R) + whole w ρ (s :: R) * U n (s :: R) s.y =
          ∑ θ, mass w ρ (s :: R) θ * (along (fun R s => g θ R s.x s.a) (s :: R) + U n (s :: R) s.y) := fun s => by simp only [whole, mul_add, sum_add_distrib, sum_mul]
      simp only [e]
      rw [← split x (π R x) R fun θ s => along (fun R s => g θ R s.x s.a) (s :: R) + U n (s :: R) s.y]
      have e2 : ∀ θ, mass w ρ R θ * ∑ o, (w θ).p x (π R x) o * (along (fun R s => g θ R s.x s.a) ((w θ).step x (π R x) o :: R) + U n ((w θ).step x (π R x) o :: R) ((w θ).step x (π R x) o).y) =
          mass w ρ R θ * along (fun R s => g θ R s.x s.a) R + whole w ρ R * (post w ρ R θ * g θ R x (π R x) + post w ρ R θ * ∑ o, (w θ).p x (π R x) o * U n ((w θ).step x (π R x) o :: R) ((w θ).step x (π R x) o).y) := fun θ => by
        rw [mul_add, ← mul_assoc, ← mul_assoc, whole_post hρ]
        have e3 : ∀ o, along (fun R s => g θ R s.x s.a) ((w θ).step x (π R x) o :: R) = g θ R x (π R x) + along (fun R s => g θ R s.x s.a) R := fun o => rfl
        simp only [e3, mul_add, sum_add_distrib, ← sum_mul, (w θ).one]; ring
      simp only [e2]
      rw [sum_add_distrib, ← mul_sum, sum_add_distrib]
      have h1 := mul_le_mul_of_nonneg_left (h n R x (by omega) hR) hR.le
      unfold after at h1
      linarith
    · rw [on_dead hρ hR]
      have hw : whole w ρ R = 0 := le_antisymm (not_lt.1 hR) (sum_nonneg fun θ _ => mass_nonneg hρ θ R)
      have hm : ∀ θ, mass w ρ R θ = 0 := fun θ => (sum_eq_zero_iff_of_nonneg fun θ _ => mass_nonneg hρ θ R).1 hw θ (mem_univ θ)
      simp [hw, hm]

lemma after_mul (b : ℝ) (V : List (Step X A) → X → ℝ) (R x a) : after w ρ (fun R x => b * V R x) R x a = b * after w ρ V R x a := by
  simp only [after, mul_sum]; exact sum_congr rfl fun θ _ => sum_congr rfl fun o _ => by ring

/-- **From below.** If no act is cheaper than what it takes off `U`, every agent pays at least `U`. -/
theorem all_pay (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (h : Below w ρ f U) (σ : List (Step X A) → X → A) (N : ℕ) : U N [] x₀ ≤ bar w ρ σ x₀ (fun θ => spent f θ) N := by
  have h1 := paid (π := σ) (U := fun n R x => -1 * U n R x) hρ (fun θ _ x a => -1 * f θ x a) N (fun R x => by have := h.1 R x; linarith) (fun n R x _ hR => by
    have h2 := h.2 n R x (σ R x) hR
    have e : ∑ θ, post w ρ R θ * (-1 * f θ x (σ R x)) = -1 * costs w ρ f R x (σ R x) := by rw [costs, mul_sum]; exact sum_congr rfl fun θ _ => by ring
    rw [after_mul, e]; linarith) N [] x₀ (by simp)
  have e : (fun (θ : Θ) R => along (fun _ s => -1 * f θ s.x s.a) R) = fun θ R => -1 * spent f θ R := by
    funext θ R; rw [spent_eq]
    induction R with
    | nil => simp [along]
    | cons s R ih => simp only [along] at ih ⊢; rw [ih]; ring
  rw [e] at h1
  have h2 : bar w ρ σ x₀ (fun θ R => -1 * spent f θ R) N ≤ -1 * U N [] x₀ := by simpa [bar, on, mass, whole, along, hρ1] using h1
  rw [bar_mul] at h2; linarith

/-- **From above.** An agent that pays at most `κ` times what its acts take off `U` pays at most `κ U` in all, and what `free` adds up to. -/
theorem pays_all (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {free : List (Step X A) → X → ℝ} (hκ : 0 ≤ κ) {N : ℕ} (h : Pays w ρ f U κ free N π) :
    bar w ρ π x₀ (fun θ => spent f θ) N ≤ κ * U N [] x₀ + bar w ρ π x₀ (fun _ => along fun R s => free R s.x) N := by
  have h1 := paid (π := π) (U := fun n R x => κ * U n R x) hρ (fun θ R x a => f θ x a + -1 * free R x) N (fun R x => mul_nonneg hκ (h.1 R x)) (fun n R x hN hR => by
    have h2 := h.2 n R x hN hR
    have h3 : ∑ θ, post w ρ R θ = 1 := by simp only [post, ← sum_div]; exact div_self hR.ne'
    have e : ∑ θ, post w ρ R θ * (f θ x (π R x) + -1 * free R x) = costs w ρ f R x (π R x) - free R x := by
      simp only [mul_add, sum_add_distrib, ← sum_mul, h3, costs]; ring
    rw [after_mul, e]; linarith) N [] x₀ (by simp)
  have e : (fun (θ : Θ) R => along (fun R s => f θ s.x s.a + -1 * free R s.x) R) = fun θ R => spent f θ R + -1 * along (fun R s => free R s.x) R := by
    funext θ R; rw [spent_eq]
    induction R with
    | nil => simp [along]
    | cons s R ih => simp only [along] at ih ⊢; rw [ih]; ring
  rw [e] at h1
  have h2 : bar w ρ π x₀ (fun θ R => spent f θ R + -1 * along (fun R s => free R s.x) R) N ≤ κ * U N [] x₀ := by simpa [bar, on, mass, whole, along, hρ1] using h1
  rw [bar_add, bar_mul (F := fun _ => along fun R s => free R s.x)] at h2; linarith

/-- **A factor stays a factor.** Off by a factor `κ` at each act, off by `κ` in the whole life, however long: `π` pays at most `κ` times what any agent pays. -/
theorem factor (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (hκ : 0 ≤ κ) {N : ℕ} {free : List (Step X A) → X → ℝ} (hπ : Pays w ρ f U κ free N π) (h : Below w ρ f U) (σ : List (Step X A) → X → A) :
    bar w ρ π x₀ (fun θ => spent f θ) N ≤ κ * bar w ρ σ x₀ (fun θ => spent f θ) N + bar w ρ π x₀ (fun _ => along fun R s => free R s.x) N := by
  have h1 := pays_all (x₀ := x₀) hρ hρ1 hκ hπ
  have h2 := mul_le_mul_of_nonneg_left (all_pay (x₀ := x₀) hρ hρ1 h σ N) hκ
  linarith

/-- The same as loss against being told the world: `hs` is `PriceOfNats.short_eq` for the price `gap`, `short_dues` for `dues`. -/
theorem near_bayes {c : Claims X A Θ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (hκ : 0 ≤ κ) {N : ℕ} (hs : ∀ π, |short w ρ c π x₀ N - bar w ρ π x₀ (fun θ => spent f θ) N| ≤ D)
    {free : List (Step X A) → X → ℝ} (hπ : Pays w ρ f U κ free N π) (h : Below w ρ f U) (σ : List (Step X A) → X → A) :
    short w ρ c π x₀ N ≤ κ * short w ρ c σ x₀ N + (κ + 1) * D + bar w ρ π x₀ (fun _ => along fun R s => free R s.x) N := by
  have h1 := factor (x₀ := x₀) hρ hρ1 hκ hπ h σ
  have h2 := (abs_le.1 (hs π)).2
  have h3 := mul_le_mul_of_nonneg_left (abs_le.1 (hs σ)).1 hκ
  linarith

/-- **Later memory judges earlier acts without bias.** What the posterior expects of `h` now is the mean of what it will expect after `n` more acts, whatever the agent does.
So what an act gave away, `h θ = f θ x a`, may be read off a later record. -/
theorem hindsight (hρ : ∀ θ, 0 ≤ ρ θ) (h : Θ → ℝ) : ∀ n R x, on w ρ π (fun _ R' => ∑ θ, post w ρ R' θ * h θ) n R x = whole w ρ R * ∑ θ, post w ρ R θ * h θ
  | 0, R, x => by simp only [on, World.mean, whole, sum_mul]
  | n + 1, R, x => by
    have e : ∀ R, whole w ρ R * ∑ θ, post w ρ R θ * h θ = ∑ θ, mass w ρ R θ * h θ := fun R => by
      rw [mul_sum]; exact sum_congr rfl fun θ _ => by rw [← mul_assoc, whole_post hρ]
    rw [on_succ, sum_congr rfl fun s _ => (hindsight hρ h n (s :: R) s.y).trans (e _), e, ← split x (π R x) R fun θ _ => h θ]
    exact sum_congr rfl fun θ _ => by rw [← sum_mul, (w θ).one, one_mul]

section Exact
variable [Fintype A] [Nonempty A]

lemma least_below : Below w ρ f (least w ρ f) := ⟨fun _ _ => le_rfl, fun n R x a _ => by rw [least]; exact inf'_le _ (mem_univ a)⟩

/-- **The equation holds exactly for one `U`**, and who takes the act that solves it pays the least there is. -/
theorem exact (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (N : ℕ) : ∃ π : List (Step X A) → X → A, bar w ρ π x₀ (fun θ => spent f θ) N = least w ρ f N [] x₀ := by
  have hex : ∀ R x, ∃ a, least w ρ f (N - R.length) R x = if N - R.length = 0 then 0 else costs w ρ f R x a + after w ρ (least w ρ f (N - R.length - 1)) R x a := fun R x => by
    rcases hn : N - R.length with _ | n
    · exact ⟨Classical.arbitrary A, by rw [ite_eq_left rfl, least]⟩
    · obtain ⟨a, -, ha⟩ := exists_mem_eq_inf' (univ_nonempty (α := A)) fun a => costs w ρ f R x a + after w ρ (least w ρ f n) R x a
      exact ⟨a, by rw [ite_eq_right n.succ_ne_zero, Nat.add_sub_cancel, ← ha, least]⟩
  choose π hπ using hex
  refine ⟨π, le_antisymm ?_ (all_pay hρ hρ1 least_below π N)⟩
  have h : Pays w ρ f (least w ρ f) 1 (fun _ _ => 0) N π := ⟨fun _ _ => le_rfl, fun n R x hN _ => by
    have h1 := hπ R x
    rw [show N - R.length = n + 1 by omega, ite_eq_right n.succ_ne_zero, Nat.add_sub_cancel] at h1
    linarith⟩
  have h1 := pays_all (x₀ := x₀) hρ hρ1 zero_le_one h
  have h2 : (fun (_ : Θ) => along fun (_ : List (Step X A)) (_ : Step X A) => (0 : ℝ)) = fun _ _ => 0 := by
    funext _ R
    induction R with
    | nil => rfl
    | cons s R ih => simp only [along] at ih ⊢; rw [ih, add_zero]
  rw [h2, bar_const hρ1] at h1; linarith
end Exact

end LossToGo
end Bamdp

#print axioms Bamdp.LossToGo.near_bayes
#print axioms Bamdp.LossToGo.hindsight
#print axioms Bamdp.LossToGo.exact
