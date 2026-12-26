import UntilWrongMoves
import BamdpLossToGo
import BamdpLittleChance

/-!
`BamdpLossToGo`, `BamdpPriceOfNats` and `BamdpLittleChance`, read against their prose.

* `ToGo`: `Below` and `Pays` together leave nothing at the end (`nought`) and make the last act greedy within `κ` (`last_act`). A `κ > 1` comes for free from `κ = 1` (`scaled`). An act that costs and takes nothing off `U` is paid at no `κ` (`no_fall`).
* `Count`: food in one of `d` places of any map, price `dues`. The count of open places gives a `U` that isn't the exact one and that no act beats (`count_below`). A step to an open place pays its fall to the letter (`step_pays`), a step to a known one costs 1 and takes nothing off (`walk_pays`).
  So every agent pays `(d - 1) / 2` on any map (`every_agent`), where nats give `log₂ d / 2`.
* `Row.empty`: on a row `moves_lose` says nothing as a statement of loss: its `D` is more than what it gives.
* `Safe`: every agent pays at least a nat's price for a nat, all of a bit is unknown, and nothing need be lost. `must_lose` needs `Needed`.
* `Level`: `fallen` depends on the level of each claim's `v`, which no life can tell. Only its sum with the ends means something.
* `Somewhere`: a wrong claim off by more than `2 B` somewhere, and by less where it goes, is lived by for good. `Gap.one_life` needs the gap at every act.
* `Two.instance_so`: `LittleChance.So` met by a world with chance and moves that wasn't made for it.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
open Finset
namespace Bamdp
namespace ToGo
open UntilWrong (Step World tot tot_nil tot_cons)
open SecondHead (Claims along)
open PriceOfNats LossToGo

section General
variable {X A O Θ : Type*} [Fintype O] [Fintype Θ] {w : Θ → World X A O} {ρ : Θ → ℝ} {f : Θ → X → A → ℝ} {U : ℕ → List (Step X A) → X → ℝ} {π : List (Step X A) → X → A} {κ : ℝ}
  {free : List (Step X A) → X → ℝ} {N : ℕ}

lemma nought (h : Below w ρ f U) (hπ : Pays w ρ f U κ free N π) (R x) : U 0 R x = 0 := le_antisymm (h.1 R x) (hπ.1 R x)

/-- With one act left the agent is greedy but for `κ`. -/
theorem last_act (hκ : 0 ≤ κ) (h : Below w ρ f U) (hπ : Pays w ρ f U κ free N π) {R : List (Step X A)} (hN : 1 + R.length = N) (hR : 0 < whole w ρ R) (x a) :
    costs w ρ f R x (π R x) ≤ κ * costs w ρ f R x a + free R x := by
  have z : ∀ b, after w ρ (U 0) R x b = 0 := fun b => by simp [after, nought h hπ]
  have h1 := hπ.2 0 R x (by omega) hR
  have h2 := h.2 0 R x a hR
  rw [z] at h1 h2
  have := mul_le_mul_of_nonneg_left h2 hκ
  linarith

/-- Any `κ ≥ 1` is met by a `U` that isn't the exact one, by dividing one that is met at `κ = 1`. -/
theorem scaled (hρ : ∀ θ, 0 ≤ ρ θ) (hf : ∀ θ x a, 0 ≤ f θ x a) (hκ : 1 ≤ κ) (h : Below w ρ f U) (hπ : Pays w ρ f U 1 free N π) :
    Below w ρ f (fun n R x => κ⁻¹ * U n R x) ∧ Pays w ρ f (fun n R x => κ⁻¹ * U n R x) κ free N π := by
  have k0 : 0 < κ := by linarith
  have ki : κ⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hκ
  refine ⟨⟨fun R x => by simp [nought h hπ], fun n R x a hR => ?_⟩, fun R x => by simp [nought h hπ], fun n R x hN hR => ?_⟩
  · have hc : 0 ≤ costs w ρ f R x a := sum_nonneg fun θ _ => mul_nonneg (post_nonneg hρ R θ) (hf θ x a)
    have h1 := mul_le_mul_of_nonneg_left (h.2 n R x a hR) (inv_nonneg.2 k0.le)
    have h2 := mul_le_mul_of_nonneg_right ki hc
    rw [after_mul]; linarith
  · have h1 := hπ.2 n R x hN hR
    rw [after_mul, ← mul_sub, ← mul_assoc, mul_inv_cancel₀ k0.ne']; exact h1

theorem no_fall (hκ : 0 ≤ κ) (hπ : Pays w ρ f U κ (fun _ _ => 0) N π) {n : ℕ} {R : List (Step X A)} {x : X} (hN : n + 1 + R.length = N) (hR : 0 < whole w ρ R) (hc : 0 < costs w ρ f R x (π R x)) :
    after w ρ (U n) R x (π R x) < U (n + 1) R x := by
  have h1 := hπ.2 n R x hN hR
  by_contra hcon
  nlinarith [mul_nonneg hκ (sub_nonneg.2 (not_lt.1 hcon))]
end General

/-! ### Count what is open -/

section Count
variable {X A : Type*} [Fintype X] [DecidableEq X] [Nonempty X] {go : X → A → X} {c : Claims X A X} {D : ℝ}

/-- `k` times what `n` acts must cost with `k` places open. -/
def S : ℕ → ℕ → ℕ
  | 0, _ => 0
  | _ + 1, 0 => 0
  | n + 1, k + 1 => k + S n k

lemma S_zero (n : ℕ) : S n 0 = 0 := by cases n <;> rfl
lemma S_one (n : ℕ) : S n 1 = 0 := by cases n <;> simp [S, S_zero]
lemma S_mono : ∀ n k, S n k ≤ S n (k + 1)
  | 0, _ => le_rfl
  | n + 1, 0 => Nat.zero_le _
  | n + 1, k + 1 => by have := S_mono n k; simp only [S]; omega
lemma S_step (n : ℕ) : ∀ k, S (n + 1) k ≤ k + S n k
  | 0 => by simp [S]
  | k + 1 => by have := S_mono n k; simp only [S]; omega
lemma S_all : ∀ n k, k ≤ n → 2 * S n k = k * (k - 1)
  | 0, k, h => by obtain rfl : k = 0 := by omega
                  rfl
  | n + 1, 0, _ => rfl
  | n + 1, k + 1, h => by
    have := S_all n k (by omega)
    simp only [S, mul_add, this, Nat.add_sub_cancel]
    cases k with
    | zero => rfl
    | succ k => simp only [Nat.add_sub_cancel]; ring

/-- What is still to be lost by the count alone. -/
noncomputable def count (go : X → A → X) (n : ℕ) (R : List (Step X A)) (_ : X) : ℝ := (S n #(opens (food go) R) : ℝ) / #(opens (food go) R)

lemma opens_met {R : List (Step X A)} {x : X} {a : A} (h : go x a ∈ opens (food go) R) : opens (food go) ((food go (go x a)).step x a :: R) = {go x a} := by
  ext t; rw [opens_cons, mem_singleton]
  constructor
  · rintro ⟨-, h2⟩
    by_contra hne
    have := congrArg Step.r h2
    simp [NoChance.Body.step, food, Ne.symm hne] at this
  · rintro rfl; exact ⟨h, rfl⟩

lemma opens_unmet {R : List (Step X A)} {x θ : X} {a : A} (h : θ ≠ go x a) : opens (food go) ((food go θ).step x a :: R) = (opens (food go) R).erase (go x a) := by
  ext t; rw [opens_cons, mem_erase, and_comm]
  refine and_congr_left fun _ => ⟨fun h2 ht => ?_, fun ht => by simp [NoChance.Body.step, food, Ne.symm ht, Ne.symm h]⟩
  have := congrArg Step.r h2
  simp [NoChance.Body.step, food, ht, Ne.symm h] at this

lemma after_count (n : ℕ) (R : List (Step X A)) (x : X) (a : A) :
    after (still (food go)) (even X) (count go n) R x a = (#(opens (food go) R) : ℝ)⁻¹ * (#((opens (food go) R).erase (go x a)) * ((S n #((opens (food go) R).erase (go x a)) : ℝ) / #((opens (food go) R).erase (go x a)))) := by
  have e : after (still (food go)) (even X) (count go n) R x a = (#(opens (food go) R) : ℝ)⁻¹ * ∑ θ ∈ opens (food go) R, count go n ((food go θ).step x a :: R) x := by
    rw [after, ← post_mean]
    refine sum_congr rfl fun θ _ => ?_
    rw [Fintype.sum_unique]; exact congrArg _ (one_mul _)
  rw [e]; congr 1
  have h1 : ∀ θ ∈ (opens (food go) R).erase (go x a), count go n ((food go θ).step x a :: R) x = (S n #((opens (food go) R).erase (go x a)) : ℝ) / #((opens (food go) R).erase (go x a)) :=
    fun θ hθ => by rw [count, opens_unmet (ne_of_mem_erase hθ)]
  by_cases h : go x a ∈ opens (food go) R
  · rw [← add_sum_erase _ _ h, sum_congr rfl h1, sum_const, nsmul_eq_mul, count, opens_met h, card_singleton, S_one]; simp
  · conv_lhs => rw [← erase_eq_of_notMem h]
    rw [sum_congr rfl h1, sum_const, nsmul_eq_mul]

/-- A step to an open place costs just what it takes off the count, with any number of acts left. -/
theorem step_pays (hrate : ∀ θ, c.rate θ = 1) (n : ℕ) {R : List (Step X A)} {x : X} {a : A} (h : go x a ∈ opens (food go) R) :
    costs (still (food go)) (even X) (dues (still (food go)) c) R x a = count go (n + 1) R x - after (still (food go)) (even X) (count go n) R x a := by
  rw [after_count, food_costs hrate, count]
  obtain ⟨k, hk⟩ : ∃ k, #(opens (food go) R) = k + 1 := ⟨_, (Nat.succ_pred_eq_of_pos (card_pos.2 ⟨_, h⟩)).symm⟩
  rw [card_erase_of_mem h, hk, Nat.add_sub_cancel]
  rcases k.eq_zero_or_pos with rfl | hk0
  · simp [S, S_zero]
  · have : (0 : ℝ) < k := by exact_mod_cast hk0
    simp only [S]; push_cast; field_simp; ring

/-- A step to a place known to be bare costs 1 and, with as many acts left as places, takes nothing off. -/
theorem walk_pays (hrate : ∀ θ, c.rate θ = 1) {n : ℕ} {R : List (Step X A)} {x : X} {a : A} (hk : 0 < #(opens (food go) R)) (hn : #(opens (food go) R) ≤ n) (h : go x a ∉ opens (food go) R) :
    costs (still (food go)) (even X) (dues (still (food go)) c) R x a = 1 ∧ count go (n + 1) R x - after (still (food go)) (even X) (count go n) R x a = 0 := by
  have k0 : (#(opens (food go) R) : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  rw [after_count, food_costs hrate, count, erase_eq_of_notMem h]
  have e : S (n + 1) #(opens (food go) R) = S n #(opens (food go) R) := by have h1 := S_all n _ hn; have h2 := S_all (n + 1) _ (hn.trans n.le_succ); omega
  refine ⟨inv_mul_cancel₀ k0, ?_⟩
  rw [e, ← mul_assoc, inv_mul_cancel₀ k0, one_mul, sub_self]

/-- **No act beats the count, on any map.** -/
theorem count_below (hrate : ∀ θ, c.rate θ = 1) : Below (still (food go)) (even X) (dues (still (food go)) c) (count go) := by
  refine ⟨fun R x => by simp [count, S], fun n R x a hR => ?_⟩
  by_cases h : go x a ∈ opens (food go) R
  · rw [step_pays hrate n h]; linarith
  · have hk : 0 < #(opens (food go) R) := by
      by_contra hc; rw [whole_even, show #(opens (food go) R) = 0 by omega] at hR; simp at hR
    have k0 : (0 : ℝ) < #(opens (food go) R) := by exact_mod_cast hk
    rw [after_count, food_costs hrate, count, erase_eq_of_notMem h, inv_mul_cancel₀ k0.ne', ← mul_assoc, inv_mul_cancel₀ k0.ne', one_mul, div_le_iff₀ k0, add_mul, one_mul, div_mul_cancel₀ _ k0.ne']
    exact_mod_cast S_step n _

/-- **Half the places, on any map, by any agent**, in steps that don't pay. -/
theorem every_agent (hrate : ∀ θ, c.rate θ = 1) (π : List (Step X A) → X → A) (x₀ : X) {N : ℕ} (hN : Fintype.card X ≤ N) :
    ((Fintype.card X : ℝ) - 1) / 2 ≤ bar (still (food go)) (even X) π x₀ (fun θ => spent (dues (still (food go)) c) θ) N := by
  refine le_trans (le_of_eq ?_) (all_pay even_nonneg even_sum (count_below hrate) π N)
  have hd : 0 < Fintype.card X := Fintype.card_pos
  have h1 := S_all N _ hN
  have h2 : (2 : ℝ) * S N (Fintype.card X) = Fintype.card X * (Fintype.card X - 1) := by
    have := congrArg (Nat.cast (R := ℝ)) h1; push_cast [Nat.cast_sub (show 1 ≤ Fintype.card X from hd)] at this; exact this
  have hd' : (Fintype.card X : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  rw [count, show #(opens (food go) []) = Fintype.card X by simp [opens]]
  field_simp; linarith

/-- The same as loss: `moves_lose` with `(d - 1) / 2` for `log₂ d / 2`, and nothing that goes to nought. -/
theorem map_loses (hrate : ∀ θ, c.rate θ = 1) (h0 : ∀ θ, NoChance.True' (food go θ) c θ) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (π : List (Step X A) → X → A) (x₀ : X) {N : ℕ} (hN : Fintype.card X ≤ N) :
    ((Fintype.card X : ℝ) - 1) / 2 - D ≤ short (still (food go)) (even X) c π x₀ N := by
  have h1 := every_agent (go := go) hrate π x₀ hN
  have h2 := (abs_le.1 (short_dues (x₀ := x₀) (π := π) (still_closed h0) hD even_nonneg even_sum N)).1
  linarith
end Count

/-! ### A row swallows it -/

namespace Row
open UntilWrong.Checks.Line (toward toward_val)
variable {n : ℕ} {c : Claims (Fin n) (Fin n) (Fin n)} {D : ℝ}

/-- With the food at one end, each place further off is worth one less. -/
lemma falls (hrate : ∀ θ, c.rate θ = 1) (h0 : ∀ θ, NoChance.True' (food toward θ) c θ) (h2 : 0 < n) : ∀ j m (hm : m + 2 + j = n), c.v ⟨0, h2⟩ ⟨m + 1, by omega⟩ + 1 ≤ c.v ⟨0, h2⟩ ⟨m, by omega⟩ ∨ m = 0 := by
  intro j
  induction j with
  | zero =>
    intro m hm
    by_cases hm0 : m = 0
    · exact .inr hm0
    left
    set x : Fin n := ⟨m + 1, by omega⟩
    have h := h0 ⟨0, h2⟩ x (c.act ⟨0, h2⟩ x)
    have hv := toward_val x (c.act ⟨0, h2⟩ x)
    have hlt := (c.act ⟨0, h2⟩ x).isLt
    have hq : c.q ⟨0, h2⟩ x (c.act ⟨0, h2⟩ x) = c.v ⟨0, h2⟩ x := rfl
    rw [hq, hrate] at h
    simp only [food] at h
    have hx : (x : ℕ) = m + 1 := rfl
    have hne : toward x (c.act ⟨0, h2⟩ x) ≠ ⟨0, h2⟩ := fun e => by have := congrArg Fin.val e; rw [hv, hx] at this; simp only at this; split_ifs at this; omega
    rw [ite_eq_right hne] at h
    rcases (by rw [hv, hx]; split_ifs <;> omega : (toward x (c.act ⟨0, h2⟩ x) : ℕ) = m + 1 ∨ (toward x (c.act ⟨0, h2⟩ x) : ℕ) = m) with e | e
    · rw [show toward x (c.act ⟨0, h2⟩ x) = x from Fin.ext e] at h; linarith
    · rw [show toward x (c.act ⟨0, h2⟩ x) = ⟨m, by omega⟩ from Fin.ext e] at h; linarith
  | succ j ih =>
    intro m hm
    by_cases hm0 : m = 0
    · exact .inr hm0
    left
    have up := (ih (m + 1) (by omega)).resolve_right (by omega)
    set x : Fin n := ⟨m + 1, by omega⟩
    have h := h0 ⟨0, h2⟩ x (c.act ⟨0, h2⟩ x)
    have hv := toward_val x (c.act ⟨0, h2⟩ x)
    have hq : c.q ⟨0, h2⟩ x (c.act ⟨0, h2⟩ x) = c.v ⟨0, h2⟩ x := rfl
    rw [hq, hrate] at h
    simp only [food] at h
    have hx : (x : ℕ) = m + 1 := rfl
    have hne : toward x (c.act ⟨0, h2⟩ x) ≠ ⟨0, h2⟩ := fun e => by have := congrArg Fin.val e; rw [hv, hx] at this; simp only at this; split_ifs at this; omega
    rw [ite_eq_right hne] at h
    rcases (by rw [hv, hx]; split_ifs <;> omega : (toward x (c.act ⟨0, h2⟩ x) : ℕ) = m + 2 ∨ (toward x (c.act ⟨0, h2⟩ x) : ℕ) = m + 1 ∨ (toward x (c.act ⟨0, h2⟩ x) : ℕ) = m) with e | e | e
    · rw [show toward x (c.act ⟨0, h2⟩ x) = ⟨m + 1 + 1, by omega⟩ from Fin.ext e] at h; linarith
    · rw [show toward x (c.act ⟨0, h2⟩ x) = x from Fin.ext e] at h; linarith
    · rw [show toward x (c.act ⟨0, h2⟩ x) = ⟨m, by omega⟩ from Fin.ext e] at h; linarith

/-- Any true claims on a row of `n` places have a spread of `n - 2` at least. -/
lemma wide (hrate : ∀ θ, c.rate θ = 1) (h0 : ∀ θ, NoChance.True' (food toward θ) c θ) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (h2 : 2 ≤ n) : (n : ℝ) - 2 ≤ D := by
  have h : ∀ m (hm : m + 1 < n), c.v ⟨0, by omega⟩ ⟨m + 1, hm⟩ + m ≤ c.v ⟨0, by omega⟩ ⟨1, by omega⟩ := by
    intro m
    induction m with
    | zero => intro hm; simp
    | succ m ih =>
      intro hm
      have h1 := (falls hrate h0 (by omega) (n - (m + 1 + 2)) (m + 1) (by omega)).resolve_right (by omega)
      have h3 := ih (by omega)
      push_cast; linarith
  have h1 := h (n - 2) (by omega)
  have h3 := hD ⟨0, by omega⟩ ⟨1, by omega⟩ ⟨n - 2 + 1, by omega⟩
  rw [Nat.cast_sub h2] at h1; push_cast at h1; linarith

lemma room : ∀ m : ℕ, m + 3 ≤ 2 ^ (2 * m + 2)
  | 0 => by norm_num
  | m + 1 => by have := room m; rw [show 2 * (m + 1) + 2 = (2 * m + 2) + 2 by ring, pow_add]; omega

/-- **On a row of three places or more what `moves_lose` finds is less than the `D` it gives away.** -/
theorem empty (hrate : ∀ θ, c.rate θ = 1) (h0 : ∀ θ, NoChance.True' (food toward θ) c θ) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (h3 : 3 ≤ n) : Real.log n / (2 * Real.log 2) ≤ D := by
  refine le_trans ?_ (wide hrate h0 hD (by omega))
  have l2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  have hp : n ≤ 2 ^ (2 * (n - 2)) := by
    have := room (n - 3); rwa [show n - 3 + 3 = n by omega, show 2 * (n - 3) + 2 = 2 * (n - 2) by omega] at this
  have h := Real.log_le_log (by exact_mod_cast (by omega : 0 < n)) (show (n : ℝ) ≤ 2 ^ (2 * (n - 2)) by exact_mod_cast hp)
  rw [Real.log_pow] at h
  push_cast [Nat.cast_sub (show 2 ≤ n by omega)] at h
  rw [div_le_iff₀ (by positivity)]; linarith
end Row

/-! ### A price for nats and nothing lost -/

namespace Safe
/-- Act `true` pays 1 and tells nothing. Act `false` pays 0 or -1 and tells the world. -/
def b (θ : Bool) : NoChance.Body Unit Bool := ⟨fun _ a => if a then 1 else if θ then 0 else -1, fun _ _ => ()⟩

/-- The true claims. -/
def c : Claims Unit Bool Bool where
  q θ _ a := (b θ).pay () a - 1
  rate _ := 1
  act _ _ := true
  top θ _ a := by cases θ <;> cases a <;> norm_num [b]

lemma dues_eq (θ : Bool) (x a) : dues (still b) c θ x a = if a then 0 else if θ then 1 else 2 := by cases θ <;> cases a <;> norm_num [dues, still, b, c]

/-- **`AtLeast` for every agent, all of a bit unknown, and nothing lost.** So "no agent learns for less, so all lose" needs `Needed`. -/
theorem nothing_lost : (∀ θ, NoChance.True' (b θ) c θ) ∧ (∀ π, AtLeast (still b) (even Bool) (dues (still b) c) () (1 / Real.log 2) π) ∧ 1 / Real.log 2 * unknown (still b) (even Bool) [] = 1 ∧
    ∀ N, short (still b) (even Bool) c (fun _ _ => true) () N = 0 := by
  classical
  have l2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  refine ⟨fun θ x a => by cases θ <;> cases a <;> norm_num [b, c, Claims.v], fun π R x hR => ?_, ?_, fun N => ?_⟩
  · have hk := opens_pos hR
    have k0 : (0 : ℝ) < #(opens b R) := by exact_mod_cast hk
    cases h : π R x
    · have h1 := tells_le (b := b) (x := x) (a := false) one_le_two hk {(b true).step x false, (b false).step x false} card_le_two fun θ _ => by cases θ <;> simp
      refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans ?_
      rw [costs_even, ← div_eq_inv_mul, le_div_iff₀ k0]
      have h2 : ∑ _θ ∈ opens b R, (1 : ℝ) ≤ ∑ θ ∈ opens b R, dues (still b) c θ x false := sum_le_sum fun θ _ => by rw [dues_eq]; cases θ <;> norm_num
      rw [sum_const, nsmul_eq_mul, mul_one] at h2
      push_cast; rw [one_div, inv_mul_cancel₀ l2.ne', one_mul]; exact h2
    · rw [tells_alike hk fun θ _ θ' _ => by simp [NoChance.Body.step, b], costs_even]; simp [dues_eq]
  · rw [unknown_even]; simp [opens]; exact inv_mul_cancel₀ l2.ne'
  · have : ∀ θ : Bool, NoChance.told c θ = fun _ _ => true := fun θ => rfl
    simp [short, this]
end Safe

/-! ### The level of a claim's worth -/

namespace Level
variable {X A ι : Type*}

/-- The same claims, `v i` higher by `z i`. No target is hit any better or worse, no act changes. -/
def lift (c : Claims X A ι) (z : ι → ℝ) : Claims X A ι := ⟨fun i x a => c.q i x a + z i, c.rate, c.act, fun i x a => by linarith [c.top i x a]⟩

lemma err_lift (c : Claims X A ι) (z : ι → ℝ) (i s) : NoChance.err (lift c z) i s = NoChance.err c i s := by simp only [NoChance.err, Claims.target, Claims.v, lift]; ring

lemma cur_lift (c : Claims X A ι) (z : ι → ℝ) (pick) : ∀ R, NoChance.cur (lift c z) pick R = NoChance.cur c pick R
  | [] => rfl
  | s :: R => by simp only [NoChance.cur, err_lift, cur_lift c z pick R]

/-- **What "fell away" at the changes can be made any number by a choice of level that nothing in a life can tell.** Only with the ends does it mean something, and there it is the pay again. -/
theorem fallen_lift (c : Claims X A ι) (z : ι → ℝ) (pick) : ∀ R, NoChance.rule (lift c z) pick R = NoChance.rule c pick R ∧ fallen (lift c z) pick R = fallen c pick R + z (pick []) - z (NoChance.cur c pick R).1
  | [] => ⟨rfl, by simp [fallen, NoChance.cur]⟩
  | s :: R => by
    refine ⟨by funext x; simp only [NoChance.rule, cur_lift]; rfl, ?_⟩
    simp only [fallen, err_lift, cur_lift, (fallen_lift c z pick R).2]
    by_cases h : NoChance.err c (NoChance.cur c pick R).1 s = 0
    · simp only [NoChance.cur, h, ite_true, add_zero]
    · simp only [NoChance.cur, h, ite_false, Claims.v, lift]; ring
end Level

/-! ### Off by much, but not where it goes -/

namespace Somewhere
open LittleChance.Gap

/-- One state, no chance. Act `true` pays 1, act `false` nothing. -/
def w : World Unit Bool Unit := ⟨fun _ _ _ => 1, fun _ a _ => if a then 1 else 0, fun _ _ _ => (), fun _ _ _ => zero_le_one, fun _ _ => by simp⟩

/-- Claim `true` is the truth. Claim `false` promises 3/2 an act for act `false`, and is off by 3/2 there and by 19/2 at the act it never takes. -/
noncomputable def c : Claims Unit Bool Bool where
  q i _ a := if i then (if a then 0 else -1) else if a then -10 else 0
  rate i := if i then 1 else 3 / 2
  act i _ := i
  top i _ a := by cases i <;> cases a <;> norm_num

open Classical in
noncomputable def pick (R : List (Step Unit Bool)) : Bool := if Holds c 2 false R then false else true

lemma off_eq (i : Bool) (s : Step Unit Bool) : SecondHead.off w c i s = if i then 0 else if s.a then -(19 / 2) else 3 / 2 := by
  obtain ⟨x, a, r, y⟩ := s
  cases i <;> cases a <;> norm_num [SecondHead.off, SecondHead.mid, w, c, Claims.target, Claims.v, World.step]

lemma stays : ∀ n R, (cur c 2 pick R).1 = false → w.mean (live c 2 pick) (tot Step.r) n R () = tot Step.r R
  | 0, _, _ => rfl
  | n + 1, R, h => by
    have ha : live c 2 pick R () = false := h
    have h1 : (cur c 2 pick (w.step () false () :: R)).1 = false := by
      have e : |c.q false (w.step () false ()).x (w.step () false ()).a - c.target false (w.step () false ())| ≤ 2 := by norm_num [w, c, Claims.target, Claims.v, World.step]
      unfold cur; rw [h, ite_eq_left e]; exact h
    simp only [World.mean, Fintype.sum_unique, ha]
    have h2 := stays n _ h1
    rw [show w.p () false default = 1 from rfl, one_mul]
    refine h2.trans ?_
    rw [tot_cons]; simp [w, World.step]

/-- **All of `Gap.one_life` is met but that the gap is asked somewhere, not everywhere**, and the rule loses 1 at each act of a life of any length. -/
theorem lived_by : (∀ i x a o, |SecondHead.luck w c i (w.step x a o)| ≤ 2) ∧ (∀ i, (∀ s, SecondHead.off w c i s = 0) ∨ ∃ s, 2 * 2 < |SecondHead.off w c i s|) ∧ (∀ s, SecondHead.off w c true s = 0) ∧
    (∀ R j, Holds c 2 j R → Holds c 2 (pick R) R ∧ c.rate j ≤ c.rate (pick R) + 0) ∧ ∀ n, w.mean (fun _ _ => true) (tot Step.r) n [] () - w.mean (live c 2 pick) (tot Step.r) n [] () = n := by
  refine ⟨fun i x a o => ?_, fun i => ?_, fun s => by simp [off_eq], fun R j hj => ?_, fun n => ?_⟩
  · cases i <;> cases a <;> norm_num [SecondHead.luck, SecondHead.mid, w, c, Claims.target, Claims.v, World.step]
  · cases i
    · right; exact ⟨⟨(), true, 0, ()⟩, by rw [off_eq]; norm_num [abs_of_pos]⟩
    · left; intro s; simp [off_eq]
  · by_cases h : Holds c 2 false R
    · rw [pick, ite_eq_left h]; exact ⟨h, by cases j <;> norm_num [c]⟩
    · rw [pick, ite_eq_right h]
      cases j
      · exact absurd hj h
      · exact ⟨hj, by simp⟩
  · have h1 : ∀ n R, w.mean (fun _ _ => true) (tot Step.r) n R () = tot Step.r R + n := fun n => by
      induction n with
      | zero => intro R; simp [World.mean]
      | succ n ih =>
        intro R
        simp only [World.mean, Fintype.sum_unique]
        rw [show w.p () true default = 1 from rfl, one_mul]
        refine (ih _).trans ?_
        rw [tot_cons]; simp [w, World.step]; ring
    rw [h1, stays n [] (by simp [cur, pick, Holds])]; simp
end Somewhere
end ToGo

/-! ### `So` is met -/

namespace UntilWrong.Checks.Two
/-- What the learner is told in `Two`: which state and act, and that a target's variance is 1 at most. -/
noncomputable def told : LittleChance.Told Bool Bool (Bool × Bool) where
  f := f
  s _ _ := 1
  ν := 1
  B := 1
  S := 16
  E := 80

/-- With `F θ = W θ` in world `θ`, as `one_life` asks. -/
theorem instance_so (θ : Bool) : LittleChance.So (w θ) c2 told (fun i z => c2.q i z.1 z.2) (best θ) ∧ best θ θ = fun z => c2.q θ z.1 z.2 := by
  refine ⟨⟨by norm_num [told], by norm_num [told], by norm_num [told], by norm_num [told], fun _ _ => by norm_num [told], fun i x a => by simp [told, f], fun i x a => mid_key θ i x a, fun i => best_le θ i, fun i x a o => luck_le θ i x a o, fun i x a => ?_⟩, ?_⟩
  · refine (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ((sq_le_one_iff_abs_le_one _).2 (luck_le θ i x a o)) ((w θ).pos x a o)).trans ?_
    simp only [told, mul_one]; exact ((w θ).one x a).le
  · funext z; simp only [best, c2, c]
end UntilWrong.Checks.Two
end Bamdp

#print axioms Bamdp.ToGo.last_act
#print axioms Bamdp.ToGo.scaled
#print axioms Bamdp.ToGo.no_fall
#print axioms Bamdp.ToGo.step_pays
#print axioms Bamdp.ToGo.walk_pays
#print axioms Bamdp.ToGo.map_loses
#print axioms Bamdp.ToGo.Row.empty
#print axioms Bamdp.ToGo.Safe.nothing_lost
#print axioms Bamdp.ToGo.Level.fallen_lift
#print axioms Bamdp.ToGo.Somewhere.lived_by
#print axioms Bamdp.UntilWrong.Checks.Two.instance_so
