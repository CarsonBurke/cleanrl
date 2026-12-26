import BamdpDoubtToGo

/-!
# Checks on `BamdpDoubtToGo`

* `own_along`: what `own_near` asks is needed only along the way of the agent one is held against, at the acts THAT one takes; errors there add up.
* `Shut.own_way`: on the agent's own way it is worth nothing. An agent that knows its own loss exactly, everywhere, and at each place it meets takes the best act by it, strictly; nothing is in doubt; and it loses `n` where 0 was to be had. (In `Ladder.Checks.unseen` the critic is wrong at the act not taken; here it is right.)
* `too_low`, `share`: a share `c` of the Bayes loss costs a factor `c⁻¹ ^ n` at most, so a shortfall of `1 / n` does no harm; and `n` misses, for any `c < 1`, if a miss is less than `1 - c` tries.
* `same_keys`: the two doubts of `needs_known` come from one start by one act, so what was asked, place and time together aren't enough either.
* `once`: the plan that reads ONE later answer, whenever it likes. It lies between `bayes` and `held`, it is safe to act by, and it is right in all three worlds where `held` fails. Not in larger ones: with two unknown acts after the question, or three clues, it fails as `held` does (computed, not proved).
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace UntilWrongDoubt
open UntilWrong (Step)
open BayesFactor DoubtToGo Doubt

variable {X A k Θ : Type*} [Fintype k] [DecidableEq k] [Fintype A] [Nonempty A] [DecidableEq Θ]
variable {Q : Doubt X A k Θ} {α : ℕ → Finset Θ → X → A} {S : Finset Θ}

/-! ### One's own loss: along which way? -/

/-- `e` at each act of `π`, added up over the doubts it meets. -/
noncomputable def along (Q : Doubt X A k Θ) (e : ℕ → Finset Θ → X → A → ℝ) (π : ℕ → List (Step X A) × X → A) : ℕ → Finset Θ → List (Step X A) → X → ℝ
  | 0, _, _, _ => 0
  | n + 1, S, R, x => e n S x (π n (R, x)) + ∑ r ∈ S.image fun θ => Q.G.pay (Q.W θ) x (π n (R, x)), along Q e π n (Q.cut S x (π n (R, x)) r) (⟨x, π n (R, x), r, Q.G.next x (π n (R, x))⟩ :: R) (Q.G.next x (π n (R, x)))

/-- **Only the way of the other counts.** Let `e` be what `own_near`'s condition fails by. Against any agent `π` on the record one's loss is within `κ`, and what `e` comes to at the doubts `π` meets and the acts `π` takes. For `π` the Bayes agent: nothing is asked elsewhere. -/
theorem own_along {κ : ℝ} {e : ℕ → Finset Θ → X → A → ℝ} (h : ∀ n S x a, own Q α (n + 1) S x ≤ κ * Q.cost n S x a + Q.rest (own Q α) n S x a + e n S x a) (π : ℕ → List (Step X A) × X → A) :
    ∀ n S R x, own Q α n S x ≤ κ * Q.loss π n S R x + along Q e π n S R x
  | 0, S, R, x => by simp [own, along, loss, Ground.lost_zero]
  | n + 1, S, R, x => by
    rw [loss_succ, along]
    have h1 := h n S x (π n (R, x))
    have h2 := sum_le_sum fun r (_ : r ∈ S.image fun θ => Q.G.pay (Q.W θ) x (π n (R, x))) => own_along h π n (Q.cut S x (π n (R, x)) r) (⟨x, π n (R, x), r, Q.G.next x (π n (R, x))⟩ :: R) (Q.G.next x (π n (R, x)))
    rw [sum_add_distrib, ← mul_sum] at h2
    rw [rest] at h1
    linarith

namespace Shut

/-- At `false` nothing pays; one may go to `true`, for good, where one act pays 1 and the other costs 1. All is known. -/
def door : Doubt Bool Bool Unit Unit := ⟨⟨fun x a => if x then (if a then 1 else -1) else 0, fun _ _ _ => 0, fun x a => x || a⟩, fun _ _ => 0, fun _ => 1, fun _ => zero_le_one⟩

lemma pay (x a) : door.G.pay (door.W ()) x a = if x then (if a then 1 else -1) else 0 := by simp [door, Ground.pay, dotProduct]

lemma told_in : ∀ n : ℕ, door.G.told (door.W ()) n true = n
  | 0 => by simp [Ground.told]
  | n + 1 => by
    rw [Ground.told, Finset.sup'_congr univ_nonempty rfl fun a _ => by rw [pay, show door.G.next true a = true from rfl, told_in n]]
    refine le_antisymm (sup'_le _ _ fun a _ => ?_) (le_trans (le_of_eq ?_) (le_sup' _ (mem_univ true)))
    · cases a <;> push_cast <;> simp <;> linarith
    · push_cast; simp; ring

lemma told_out : ∀ n : ℕ, door.G.told (door.W ()) (n + 1) false = n
  | 0 => by
    rw [Ground.told, Finset.sup'_congr univ_nonempty rfl fun a _ => by rw [pay, Ground.told]]; simp
  | n + 1 => by
    rw [Ground.told]
    refine le_antisymm (sup'_le _ _ fun a _ => ?_) (le_trans (le_of_eq ?_) (le_sup' _ (mem_univ true)))
    · rw [pay]; cases a
      · rw [show door.G.next false false = false from rfl, told_out n]; push_cast; simp
      · rw [show door.G.next false true = true from rfl, told_in]; push_cast; simp
    · rw [pay, show door.G.next false true = true from rfl, told_in]; push_cast; simp

/-- It stays out, and would take the wrong act within. -/
def shy : ℕ → Finset Unit → Bool → Bool := fun _ _ _ => false

lemma rest_is (U : ℕ → Finset Unit → Bool → ℝ) (n x a) : door.rest U n {()} x a = U n {()} (x || a) := by
  rw [rest, image_singleton, sum_singleton, cut, filter_true_of_mem fun θ _ => rfl]; rfl

lemma own_in : ∀ n : ℕ, own door shy n {()} true = 2 * n
  | 0 => by simp [own]
  | n + 1 => by
    have h : own door shy (n + 1) {()} true = door.cost n {()} true false + door.rest (own door shy) n {()} true false := rfl
    rw [h, rest_is, cost, sum_singleton, Ground.gap, told_in, pay, show door.G.next true false = true from rfl, told_in]
    simp only [Bool.or_false]
    rw [own_in n, show door.ρ () = 1 from rfl]; push_cast; simp; ring

lemma own_out : ∀ n : ℕ, own door shy (n + 1) {()} false = n
  | 0 => by
    have h : own door shy 1 {()} false = door.cost 0 {()} false false + door.rest (own door shy) 0 {()} false false := rfl
    rw [h, rest_is, cost, sum_singleton, Ground.gap, told_out, pay]; simp [own, Ground.told]
  | n + 1 => by
    have h : own door shy (n + 2) {()} false = door.cost (n + 1) {()} false false + door.rest (own door shy) (n + 1) {()} false false := rfl
    rw [h, rest_is, cost, sum_singleton, Ground.gap, told_out, pay, show door.G.next false false = false from rfl, told_out]
    simp only [Bool.or_false]
    rw [own_out n, show door.ρ () = 1 from rfl]; push_cast; simp; ring

/-- **One's own way shows nothing.** The agent stays at the first place. There its act is best by its own loss to come, and strictly so against the act it doesn't take, for which that loss is exact too. It loses `n` in `n + 1` acts, and Bayes nothing. -/
theorem own_way (n : ℕ) : (∀ m a, door.cost m {()} false (shy m {()} false) + door.rest (own door shy) m {()} false (shy m {()} false) ≤ door.cost m {()} false a + door.rest (own door shy) m {()} false a) ∧
    (door.cost (n + 1) {()} false false + door.rest (own door shy) (n + 1) {()} false false < door.cost (n + 1) {()} false true + door.rest (own door shy) (n + 1) {()} false true) ∧
    door.loss (door.agent {()} shy) (n + 1) {()} [] false = n ∧ door.bayes (n + 1) {()} false = 0 := by
  have go : ∀ m : ℕ, door.cost m {()} false true + door.rest (own door shy) m {()} false true = 2 * m := fun m => by
    rw [rest_is, cost, sum_singleton, Ground.gap, told_out, pay, show door.G.next false true = true from rfl, told_in]; simp [own_in]
  have stay : ∀ m : ℕ, door.cost m {()} false false + door.rest (own door shy) m {()} false false = m := own_out
  refine ⟨fun m a => ?_, ?_, (own_start _ _ _).trans (own_out n), bayes_one _ _ _⟩
  · have := (Nat.cast_nonneg m : (0 : ℝ) ≤ m)
    rw [show shy m {()} false = false from rfl, stay]; cases a
    · exact (stay m).ge
    · rw [go]; linarith
  · rw [go, stay]; push_cast; linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
end Shut

/-! ### Too low -/

/-- **What a share of the Bayes loss can cost at most.** Act by `c` times the loss, `c ≤ 1`: a factor `c⁻¹ ^ n` in `n` acts. With `c = 1 - 1 / n` that is a constant. -/
theorem too_low {c : ℝ} (h0 : 0 < c) (h1 : c ≤ 1) (h : Q.By (fun n S x => c * Q.bayes n S x) α) (n S x) : Q.loss (Q.agent S α) n S [] x ≤ c⁻¹ ^ n * Q.bayes n S x := by
  refine pays_start (U := fun n S x => c⁻¹ ^ n * Q.bayes n S x) ⟨fun _ _ => by simp [bayes], fun n S x => ?_⟩ n S x
  obtain ⟨a, -, ha⟩ := exists_mem_eq_inf' (univ_nonempty (α := A)) fun a => Q.cost n S x a + Q.rest Q.bayes n S x a
  have h2 := h n S x a
  rw [rest_mul, rest_mul] at h2
  have r0 : 0 ≤ Q.rest Q.bayes n S x a := sum_nonneg fun r _ => bayes_nonneg _ _ _
  have h3 : Q.cost n S x (α n S x) + c * Q.rest Q.bayes n S x (α n S x) ≤ Q.bayes (n + 1) S x := by
    rw [bayes_succ, ha]; nlinarith
  have i1 : 1 ≤ c⁻¹ ^ (n + 1) := one_le_pow₀ ((one_le_inv₀ h0).2 h1)
  have h4 := mul_le_mul_of_nonneg_left h3 (zero_le_one.trans i1)
  have h5 := mul_le_mul_of_nonneg_right i1 (cost_nonneg (Q := Q) n S x (α n S x))
  have e : c⁻¹ ^ (n + 1) * (c * Q.rest Q.bayes n S x (α n S x)) = c⁻¹ ^ n * Q.rest Q.bayes n S x (α n S x) := by rw [pow_succ]; field_simp
  have r1 : Q.rest (fun n S x => c⁻¹ ^ n * Q.bayes n S x) n S x (α n S x) = c⁻¹ ^ n * Q.rest Q.bayes n S x (α n S x) := by simp only [rest, mul_sum]
  rw [r1]
  change _ ≤ c⁻¹ ^ (n + 1) * Q.bayes (n + 1) S x
  linarith

section Arm
variable {ρ v : Θ → ℝ} {nn : ∀ θ, 0 ≤ ρ θ} {b : ℝ} {β : ℕ → Finset Θ → Unit → Bool}

/-- **`half` for any share below 1**, with no tie: a miss that costs less than `1 - c` tries is made for ever. -/
theorem share {c : ℝ} (h0 : 0 ≤ c) (hv : Function.Injective v) (h : (armed ρ v nn b).By (fun n S x => c * (armed ρ v nn b).bayes n S x) β) (hS : miss ρ v b S < (1 - c) * tryOnce ρ v b S) (n : ℕ) :
    (armed ρ v nn b).loss ((armed ρ v nn b).agent S β) n S [] () = n * miss ρ v b S ∧ (armed ρ v nn b).bayes n S () ≤ tryOnce ρ v b S := by
  have hb : ∀ n S, (armed ρ v nn b).bayes n S () ≤ tryOnce ρ v b S := fun n S => by
    cases n with
    | zero => exact try_nn (nn := nn) S
    | succ n =>
      rw [bayes_succ]; refine (inf'_le _ (mem_univ true)).trans ?_
      simp only [armed_try, rest_try hv (bayes_one n), add_zero]; exact le_rfl
  have never : ∀ n, β n S () = false := fun n => by
    by_contra h1
    have h2 := h n S () false
    rw [Bool.eq_true_of_not_eq_false h1, armed_try, armed_miss, rest_try hv (fun θ x => by rw [bayes_one, mul_zero]), rest_miss (fun x => by rw [bayes_none, mul_zero])] at h2
    have := mul_le_mul_of_nonneg_left (hb n S) h0; linarith
  have key : ∀ n : ℕ, own (armed ρ v nn b) β n S () = n * miss ρ v b S := fun n => by
    induction n with
    | zero => simp [own]
    | succ n ih =>
      have e : own (armed ρ v nn b) β (n + 1) S () = (armed ρ v nn b).cost n S () (β n S ()) + (armed ρ v nn b).rest (own (armed ρ v nn b) β) n S () (β n S ()) := rfl
      rw [e, never, armed_miss, rest_miss (fun x => by rw [← own_start]; simp [loss]), ih]; push_cast; ring
  exact ⟨(own_start _ _ _).trans (key n), hb n S⟩
end Arm

/-- **Not of what was asked either.** From one start one act leads to both doubts of `needs_known`, by its answer. -/
theorem same_keys : choice.cut univ () (some true) 2 = knows true ∧ choice.cut univ () (some true) (-2) = knows false := by
  constructor <;> ext ⟨s, t⟩ <;> simp only [cut, mem_filter, ch_pay, knows, mem_insert, mem_singleton] <;> cases s <;> cases t <;> simp [sgn] <;> norm_num

/-! ### One later answer -/

/-- The least mean loss of a plan that reads one answer, whenever it likes, or none. -/
noncomputable def once (Q : Doubt X A k Θ) : ℕ → Finset Θ → X → ℝ
  | 0, _, _ => 0
  | n + 1, S, x => univ.inf' univ_nonempty fun a => Q.cost n S x a + min (Q.rest Q.held n S x a) (once Q n S (Q.G.next x a))

lemma once_le (n S x a) : once Q (n + 1) S x ≤ Q.cost n S x a + min (Q.rest Q.held n S x a) (once Q n S (Q.G.next x a)) := inf'_le _ (mem_univ a)

lemma once_held : ∀ n S x, once Q n S x ≤ Q.held n S x
  | 0, _, _ => le_rfl
  | n + 1, S, x => by
    rw [held_succ]
    exact le_inf' _ _ fun a _ => (once_le n S x a).trans (add_le_add_right ((min_le_right _ _).trans (once_held n _ _)) _)

lemma part (I : Finset ℝ) (f : Θ → ℝ) (hf : ∀ θ ∈ S, f θ ∈ I) (g : Θ → ℝ) : ∑ i ∈ I, ∑ θ ∈ S.filter (fun θ => f θ = i), g θ = ∑ θ ∈ S, g θ := sum_fiberwise_of_maps_to hf g

/-- Any cut of the doubt makes such a plan no worse. -/
lemma once_cut (I : Finset ℝ) (f : Θ → ℝ) (hf : ∀ θ ∈ S, f θ ∈ I) : ∀ n x, ∑ i ∈ I, once Q n (S.filter fun θ => f θ = i) x ≤ once Q n S x
  | 0, x => by simp [once]
  | n + 1, x => by
    refine le_inf' _ _ fun a _ => (sum_le_sum fun i _ => once_le n _ x a).trans ?_
    rw [sum_add_distrib]
    refine add_le_add (part I f hf _).le (le_min ((sum_le_sum fun i _ => min_le_left _ _).trans ?_) ((sum_le_sum fun i _ => min_le_right _ _).trans (once_cut I f hf n _)))
    have e : ∀ i, Q.rest Q.held n (S.filter fun θ => f θ = i) x a = ∑ r ∈ S.image fun θ => Q.G.pay (Q.W θ) x a, Q.held n (Q.cut (S.filter fun θ => f θ = i) x a r) (Q.G.next x a) := fun i =>
      rest_over (fun θ h => mem_image_of_mem _ (mem_filter.1 h).1) fun x => held_none n x
    simp only [e]
    rw [sum_comm]
    refine sum_le_sum fun r _ => ?_
    have c : ∀ i, Q.cut (S.filter fun θ => f θ = i) x a r = (Q.cut S x a r).filter fun θ => f θ = i := fun i => by simp only [cut, filter_filter]; exact filter_congr fun _ _ => and_comm
    simp only [c]
    exact held_cut I _ (part I f fun θ h => hf θ (mem_filter.1 h).1) n _

/-- **Safe to act by**: some agent does pay for it. -/
theorem once_pays : ∃ β, Q.Pays (once Q) β := by
  have : ∀ n S x, ∃ a, once Q (n + 1) S x = Q.cost n S x a + min (Q.rest Q.held n S x a) (once Q n S (Q.G.next x a)) := fun n S x => by
    obtain ⟨a, -, h⟩ := exists_mem_eq_inf' (univ_nonempty (α := A)) fun a => Q.cost n S x a + min (Q.rest Q.held n S x a) (once Q n S (Q.G.next x a)); exact ⟨a, h⟩
  choose β h using this
  refine ⟨β, fun _ _ => le_rfl, fun n S x => ?_⟩
  rw [h n S x]
  exact add_le_add_right (le_min (rest_mono fun r => once_held _ _ _) (once_cut _ _ (fun θ h => mem_image_of_mem _ h) n _)) _

theorem between (n S x) : Q.bayes n S x ≤ once Q n S x ∧ once Q n S x ≤ Q.held n S x := by
  obtain ⟨β, h⟩ := once_pays (Q := Q); exact ⟨bayes_pays_le h n S x, once_held n S x⟩

lemma once_safe (h : Q.By (once Q) α) (n S x a) : Q.loss (Q.agent S α) (n + 1) S [] x ≤ Q.cost n S x a + Q.rest (once Q) n S x a := by
  obtain ⟨β, h1⟩ := once_pays (Q := Q); exact safe h1 h n S x a

lemma once_one (n θ x) : once Q n {θ} x = 0 := le_antisymm ((once_held _ _ _).trans (held_one _ _ _).le) ((bayes_nonneg _ _ _).trans (between _ _ _).1)
lemma once_none (n x) : once Q n ∅ x = 0 := le_antisymm ((once_held _ _ _).trans (held_none _ _).le) ((bayes_nonneg _ _ _).trans (between _ _ _).1)

/-- **`overpays` is gone**: Bayes-optimal, at any price and length. -/
theorem question_right {lam η : ℝ} (h0 : 0 < η) (h1 : η ≤ lam) (n : ℕ) {α} (h : (question lam η).By (once (question lam η)) α) :
    (question lam η).loss ((question lam η).agent univ α) (n + 2) univ [] false = (question lam η).bayes (n + 2) univ false := by
  refine le_antisymm ?_ ((bayes_met _ _ _).2 _)
  rw [(overpays h0 h1 n).1]
  refine le_min ((once_safe h (n + 1) univ false true).trans ?_) ((once_safe h (n + 1) univ false false).trans ?_)
  · rw [q_tells h0 (once_one _), q_cost h0 h1]; simp
  · rw [q_silent (once_none _), q_cost h0 h1]
    have := once_le (Q := question lam η) n univ true true
    rw [q_tells h0 (held_one _), q_cost h0 h1] at this
    have h3 := this.trans (add_le_add_right (min_le_left _ _) _)
    simpa using h3

/-- **`two_wrong` is gone**: `2 p` at most, at any length. -/
theorem two_right {p : ℝ} {hp0 : 0 ≤ p} {hp1 : p ≤ 1} (n : ℕ) {α} (h : (DoubtToGo.two p hp0 hp1).By (once (DoubtToGo.two p hp0 hp1)) α) :
    (DoubtToGo.two p hp0 hp1).loss ((DoubtToGo.two p hp0 hp1).agent univ α) (n + 1) univ [] () ≤ 2 * p := by
  refine (once_safe h n univ () true).trans ?_
  have c1 : (DoubtToGo.two p hp0 hp1).cost n univ () true = p := by rw [two_cost, Fintype.sum_prod_type]; simp [twoW]; norm_num
  rw [c1, (two_rest (once_none n) ()).1]
  have h1 : once (DoubtToGo.two p hp0 hp1) n {(true, true), (true, false)} () ≤ 0 := (once_held _ _ _).trans (by
    rw [two_held, two_cost, two_cost, sum_pair (by simp), sum_pair (by simp)]
    norm_num [twoW]; exact mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg n) (min_le_left _ _))
  have h2 : once (DoubtToGo.two p hp0 hp1) n {(false, true), (false, false)} () ≤ p := by
    cases n with
    | zero => exact hp0
    | succ n =>
      refine (once_le n _ () false).trans ((add_le_add_right (min_le_left _ _) _).trans ?_)
      rw [rest_tells (fun θ hθ θ' hθ' e => ?_) (held_one n), two_cost, sum_pair (by simp)]
      · norm_num [twoW]
      · rw [two_pay, two_pay] at e; simp only [mem_insert, mem_singleton] at hθ hθ'
        rcases hθ with rfl | rfl <;> rcases hθ' with rfl | rfl <;> first | rfl | (norm_num [twoW] at e)
  linarith

/-- **`together` is gone** for two clues: both are bought, `2 lam` in the mean. -/
theorem clues_right {lam η L : ℝ} (h0 : 0 < η) (h1 : η ≤ lam) (hL : 0 ≤ L) {α} (h : (clues lam η L).By (once (clues lam η L)) α) :
    (clues lam η L).loss ((clues lam η L).agent univ α) 3 univ [] 0 ≤ 8 * lam := by
  have ne : -lam + η ≠ -lam - η := by intro h; linarith
  refine (once_safe h 2 univ 0 true).trans ?_
  have asks : (clues lam η L).cost 2 univ 0 true = 4 * lam := by
    simp only [cost, cl_gap h0 h1 hL, show ∀ θ, (clues lam η L).ρ θ = 1 from fun _ => rfl]
    rw [Fintype.sum_prod_type]; simp only [Fintype.sum_bool]; simp [sgn]; ring
  have half : (clues lam η L).rest (once (clues lam η L)) 2 univ 0 true = once (clues lam η L) 2 {(true, true), (true, false)} 1 + once (clues lam η L) 2 {(false, true), (false, false)} 1 := by
    rw [rest_over (I := {-lam + η, -lam - η}) (fun θ _ => by rw [cl_pay]; rcases θ with ⟨s, t⟩; cases s <;> cases t <;> simp [sgn, sub_eq_add_neg]) (once_none 2), sum_pair ne]
    congr 1 <;> congr 1 <;> ext ⟨s, t⟩ <;> simp only [cut, mem_filter, cl_pay] <;> cases s <;> cases t <;> simp [sgn, sub_eq_add_neg] <;> intro <;> linarith
  have h2 : ∀ s, once (clues lam η L) 2 {(s, true), (s, false)} 1 ≤ 2 * lam := fun s => by
    refine (once_le 1 _ 1 true).trans ((add_le_add_right (min_le_left _ _) _).trans ?_)
    rw [rest_tells (fun θ hθ θ' hθ' e => ?_) (held_one 1), cost, sum_pair (by simp), cl_gap h0 h1 hL, cl_gap h0 h1 hL]
    · cases s <;> simp [clues, sgn] <;> linarith
    · rw [cl_pay, cl_pay] at e; simp only [mem_insert, mem_singleton] at hθ hθ'
      rcases hθ with rfl | rfl <;> rcases hθ' with rfl | rfl <;> cases s <;> simp [sgn] at e ⊢ <;> linarith
  rw [asks, half]; linarith [h2 true, h2 false]
end UntilWrongDoubt
end Bamdp

#print axioms Bamdp.UntilWrongDoubt.own_along
#print axioms Bamdp.UntilWrongDoubt.Shut.own_way
#print axioms Bamdp.UntilWrongDoubt.too_low
#print axioms Bamdp.UntilWrongDoubt.share
#print axioms Bamdp.UntilWrongDoubt.same_keys
#print axioms Bamdp.UntilWrongDoubt.once_pays
#print axioms Bamdp.UntilWrongDoubt.between
#print axioms Bamdp.UntilWrongDoubt.question_right
#print axioms Bamdp.UntilWrongDoubt.two_right
#print axioms Bamdp.UntilWrongDoubt.clues_right
