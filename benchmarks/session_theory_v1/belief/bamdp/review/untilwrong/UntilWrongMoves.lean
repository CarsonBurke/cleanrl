import UntilWrongPlain
import BamdpNearBayes
import BamdpLearnedKeys

/-!
`BamdpNearBayes` in worlds with moves, and an instance of `BamdpLearnedKeys.learned_life`.

* `Map`: food in one unknown place of a known map. On any map every agent loses at least `E[rank] - E[T]`, `T` the way to the food (`everyone_loses`), so the likely claim first is within `D + 1` of Bayes-optimal (`near`).
* `Line`: the map is a row of `n` places. `not_dear`: `Dear` holds there for no `lam > 0` unless `r` is the number of places on one side. So `NearBayes.near_bayes` can't be used, though what it wants to say is true with `lam = 1`, `r = 1`.
* `Arms`: rates differ. `Dear` holds with `lam = 1/2`, every hypothesis of `near_bayes` is met, and the rule loses all of `N E[g]` while another agent loses at most `1/2`.
* `ways_lost_lots`: `ways_spent` for agents that draw lots, as loss.
* `Two.instance_learned`: every hypothesis of `learned_life` met where the truth has to be learned, the right keys unknown and wrong for the first `t` acts.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
open Finset
namespace Bamdp
namespace UntilWrong
namespace Checks

section Lots
open NoChance
variable {X A Θ : Type*} [Fintype Θ] {w : Θ → Body X A} {c : SecondHead.Claims X A Θ} {x₀ : X} {D C : ℝ} {L b : ℕ}

/-- `ways_spent` for agents that draw their behaviour by lot, as loss against being told. -/
theorem ways_lost_lots {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1) {π : Ω → List (Step X A) → X → A} (hC : 0 < C) (hb : 2 ≤ b) (h : ∀ z, Ways w c x₀ L b C (π z))
    (h0 : ∀ θ, True' (w θ) c θ) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) {N : ℕ} (hN : L * Fintype.card Θ ≤ N) {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {e : Θ ≃ Fin (Fintype.card Θ)} (he : NoChance.Falling ρ e) :
    C * ∑ θ, ρ θ * (Nat.log b (e θ + 1) : ℕ) - D ≤ ∑ z, μ z * ∑ θ, ρ θ * NoChance.loss w c (π z) x₀ N θ := by
  have one : ∀ z, C * ∑ θ, ρ θ * (Nat.log b (e θ + 1) : ℕ) - D ≤ ∑ θ, ρ θ * NoChance.loss w c (π z) x₀ N θ := fun z => by
    have h1 := ways_spent hC hb (h z) hN hρ he
    have h2 := sum_le_sum fun θ (_ : θ ∈ univ) => mul_le_mul_of_nonneg_left (loss_ge (π := π z) (x₀ := x₀) (h0 θ) hD N) (hρ θ)
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hρ1, one_mul] at h2
    linarith
  have := sum_le_sum fun z (_ : z ∈ univ) => mul_le_mul_of_nonneg_left (one z) (hμ z)
  rwa [← sum_mul, hμ1, one_mul] at this
end Lots

/-! ### Food in an unknown place of a known map -/

namespace Map
open NoChance (Body True' earns_eq told told_spent rule Holds)
variable {X A : Type*} [Fintype X] [DecidableEq X] (go : X → A → X)

/-- Coming to `θ`, or staying there, pays 1, all else nothing. -/
def food (θ : X) : Body X A := ⟨fun x a => if go x a = θ then 1 else 0, go⟩

/-- No food anywhere. -/
def bare : Body X A := ⟨fun _ _ => 0, go⟩

lemma same_step {θ x : X} {a : A} (h : go x a ≠ θ) : (food go θ).step x a = (bare go).step x a := by simp [Body.step, food, bare, h]

/-- Where `n` acts lead if no food is met. -/
def seen (π : List (Step X A) → X → A) (x₀ : X) (n : ℕ) : Finset X := (range n).image fun m => ((bare go).life π x₀ (m + 1)).2

lemma as_bare (π : List (Step X A) → X → A) (x₀ θ : X) : ∀ n, θ ∉ seen go π x₀ n → (food go θ).life π x₀ n = (bare go).life π x₀ n
  | 0, _ => rfl
  | n + 1, h => by
    have ih := as_bare π x₀ θ n fun h' => h (image_subset_image (range_subset_range.2 n.le_succ) h')
    have h1 : go ((bare go).life π x₀ n).2 (π ((bare go).life π x₀ n).1 ((bare go).life π x₀ n).2) ≠ θ := fun e => h (mem_image.2 ⟨n, by simp, e⟩)
    simp only [Body.life, ih, same_step go h1]
    rfl

lemma bare_earns (π : List (Step X A) → X → A) (x₀ : X) : ∀ n, (bare go).earns π x₀ n = 0
  | 0 => by simp [Body.earns, Body.life]
  | n + 1 => by
    have ih := bare_earns π x₀ n
    simp only [Body.earns, Body.life, tot_cons] at ih ⊢
    rw [ih]; simp [Body.step, bare]

lemma earns_slow (π : List (Step X A) → X → A) (x₀ θ : X) (n : ℕ) : ∀ m, (food go θ).earns π x₀ (n + m) ≤ (food go θ).earns π x₀ n + m
  | 0 => by simp
  | m + 1 => by
    have ih := earns_slow π x₀ θ n m
    rw [← add_assoc]
    simp only [Body.earns, Body.life, tot_cons] at ih ⊢
    have : ((food go θ).step ((food go θ).life π x₀ (n + m)).2 (π ((food go θ).life π x₀ (n + m)).1 ((food go θ).life π x₀ (n + m)).2)).r ≤ 1 := by
      simp only [Body.step, food]; split_ifs <;> norm_num
    push_cast; linarith

/-- **On any map every agent loses at least a unit for each likelier place**, but for the way `T` that one who is told has to go: an act visits one place. -/
theorem everyone_loses {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1) (π : Ω → List (Step X A) → X → A) {c : SecondHead.Claims X A X} (h0 : ∀ θ, True' (food go θ) c θ) (hrate : ∀ θ, c.rate θ = 1)
    {T : X → ℝ} {x₀ : X} (hT : ∀ θ y, c.v θ y - c.v θ x₀ ≤ T θ) {N : ℕ} (hN : Fintype.card X ≤ N) {ρ : X → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) {e : X ≃ Fin (Fintype.card X)} (he : NoChance.Falling ρ e) :
    ∑ θ, ρ θ * (e θ : ℕ) - ∑ θ, ρ θ * T θ ≤ ∑ z, μ z * ∑ θ, ρ θ * NoChance.loss (food go) c (π z) x₀ N θ := by
  have one : ∀ z, ∑ θ, ρ θ * (e θ : ℕ) - ∑ θ, ρ θ * T θ ≤ ∑ θ, ρ θ * NoChance.loss (food go) c (π z) x₀ N θ := fun z => by
    have pos : ∀ θ, 0 ≤ N - (food go θ).earns (π z) x₀ N := fun θ => by
      have := earns_slow go (π z) x₀ θ 0 N
      simp only [Nat.zero_add] at this
      have h0 : (food go θ).earns (π z) x₀ 0 = 0 := by simp [Body.earns, Body.life]
      linarith
    have hB : ∀ n, #{θ | ⌊N - (food go θ).earns (π z) x₀ N⌋₊ < n} ≤ id n := fun n => by
      by_cases hn : n ≤ N
      · refine (card_le_card (t := seen go (π z) x₀ n) fun θ hθ => ?_).trans (card_image_le.trans_eq (card_range n))
        have h1 := (Nat.floor_lt (pos θ)).1 (mem_filter.1 hθ).2
        by_contra h2
        have h3 := earns_slow go (π z) x₀ θ n (N - n)
        have h4 : (food go θ).earns (π z) x₀ n = 0 := by rw [Body.earns, as_bare go _ _ _ _ h2]; exact bare_earns go _ _ _
        rw [Nat.add_sub_cancel' hn, h4, Nat.cast_sub hn] at h3
        linarith
      · exact (card_le_univ _).trans (hN.trans (not_le.1 hn).le)
    have h1 := NoChance.falling_least hρ he (h := fun θ => (e θ : ℕ)) hB fun θ n hn => hn
    have h2 : ∀ θ, (⌊N - (food go θ).earns (π z) x₀ N⌋₊ : ℝ) - T θ ≤ NoChance.loss (food go) c (π z) x₀ N θ := fun θ => by
      have a1 := earns_eq (h0 θ) (told c θ) x₀ N
      rw [told_spent, hrate] at a1
      have a2 := Nat.floor_le (pos θ)
      rw [NoChance.loss]; linarith [hT θ ((food go θ).life (told c θ) x₀ N).2]
    have h3 := sum_le_sum fun θ (_ : θ ∈ univ) => mul_le_mul_of_nonneg_left (h2 θ) (hρ θ)
    simp only [mul_sub, sum_sub_distrib] at h3
    linarith
  have := sum_le_sum fun z (_ : z ∈ univ) => mul_le_mul_of_nonneg_left (one z) (hμ z)
  rwa [← sum_mul, hμ1, one_mul] at this

/-- **On any map the likely claim first is within the factor `D + 1`** of any agent, the Bayes-optimal one too. -/
theorem near {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1) (π : Ω → List (Step X A) → X → A) {c : SecondHead.Claims X A X} (h0 : ∀ θ, True' (food go θ) c θ) (hrate : ∀ θ, c.rate θ = 1)
    {D : ℝ} (hD : ∀ i x y, c.v i x - c.v i y ≤ D) {T : X → ℝ} {x₀ : X} (hT : ∀ θ y, c.v θ y - c.v θ x₀ ≤ T θ) {N : ℕ} (hN : Fintype.card X ≤ N) {ρ : X → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {e : X ≃ Fin (Fintype.card X)} (he : NoChance.Falling ρ e)
    {pick : List (Step X A) → X} (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ (pick R = j ∨ e (pick R) < e j)) :
    ∑ θ, ρ θ * NoChance.loss (food go) c (rule c pick) x₀ N θ ≤ (D + 1) * (∑ z, μ z * ∑ θ, ρ θ * NoChance.loss (food go) c (π z) x₀ N θ + ∑ θ, ρ θ * T θ) + 2 * D := by
  have h1 := everyone_loses go hμ hμ1 π h0 hrate hT hN hρ he
  have h2 := NoChance.likely_first_loses (x₀ := x₀) (M := 1) (g := fun _ => 0) hp h0 hD zero_le_one
    (fun θ i x a _ => by rw [hrate]; simp only [Body.step, food]; split_ifs <;> norm_num) (fun _ => le_rfl) (fun _ _ _ => by rw [hrate, hrate]; norm_num) hρ hρ1 N
  have hD0 : 0 ≤ D := by simpa using hD x₀ x₀ x₀
  have h3 := mul_le_mul_of_nonneg_left (by linarith : ∑ θ, ρ θ * ((e θ : ℕ) : ℝ) ≤ ∑ z, μ z * ∑ θ, ρ θ * NoChance.loss (food go) c (π z) x₀ N θ + ∑ θ, ρ θ * T θ) (by linarith : 0 ≤ D + 1)
  simp only [mul_zero, sum_const_zero, add_zero] at h2
  linarith
end Map

/-! ### A row of places -/

namespace Line
open NoChance (Body True' Dear spent spent_succ gap)
variable {n : ℕ}

/-- One step towards `j`. -/
def toward (x j : Fin n) : Fin n := if h : x < j then ⟨x + 1, by omega⟩ else if j < x then ⟨x - 1, by omega⟩ else x

lemma toward_val (x j : Fin n) : (toward x j : ℕ) = if (x : ℕ) < j then (x : ℕ) + 1 else if (j : ℕ) < x then (x : ℕ) - 1 else x := by
  unfold toward; simp only [Fin.lt_def]; split_ifs <;> rfl

/-- Acts that pay nothing on the straight way from `x` to `i`. -/
def far (x i : Fin n) : ℕ := (x : ℕ) - i + (i - x) - 1

lemma far_step (x i a : Fin n) : far x i + (if toward x a = i then 1 else 0) ≤ 1 + far (toward x a) i := by
  simp only [far, Fin.ext_iff, toward_val]; split_ifs <;> omega

lemma far_near (x i : Fin n) : far x i + (if toward x i = i then 1 else 0) = 1 + far (toward x i) i := by
  simp only [far, Fin.ext_iff, toward_val]; split_ifs <;> omega

/-- Claim `i`: the food is at `i`. -/
def claims : SecondHead.Claims (Fin n) (Fin n) (Fin n) where
  q i x a := (if toward x a = i then 1 else 0) - 1 - far (toward x a) i
  rate _ := 1
  act i _ := i
  top i x a := by
    have h1 : ((far x i + (if toward x a = i then 1 else 0) : ℕ) : ℝ) ≤ (1 + far (toward x a) i : ℕ) := Nat.cast_le.2 (far_step x i a)
    have h2 : ((far x i + (if toward x i = i then 1 else 0) : ℕ) : ℝ) = (1 + far (toward x i) i : ℕ) := congrArg _ (far_near x i)
    push_cast at h1 h2; linarith

lemma v_eq (i x : Fin n) : claims.v i x = -(far x i : ℝ) := by
  have h2 : ((far x i + (if toward x i = i then 1 else 0) : ℕ) : ℝ) = (1 + far (toward x i) i : ℕ) := congrArg _ (far_near x i)
  push_cast at h2; simp only [SecondHead.Claims.v, claims]; linarith

lemma true_line (θ : Fin n) : True' (Map.food toward θ) claims θ := fun x a => by rw [v_eq]; simp only [claims, Map.food]; ring

lemma spread_line (i x y : Fin n) : claims.v i x - claims.v i y ≤ (n : ℝ) := by
  have h : (far y i : ℝ) ≤ n := Nat.cast_le.2 (by simp only [far]; omega)
  rw [v_eq, v_eq]; linarith [(Nat.cast_nonneg (far x i) : (0 : ℝ) ≤ far x i)]

lemma way_line (x₀ θ y : Fin n) : claims.v θ y - claims.v θ x₀ ≤ (far x₀ θ : ℝ) := by
  rw [v_eq, v_eq]; linarith [(Nat.cast_nonneg (far y θ) : (0 : ℝ) ≤ far y θ)]

/-- `Map.near` on the row, with what every agent loses there. -/
theorem near_line {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1) (π : Ω → List (Step (Fin n) (Fin n)) → Fin n → Fin n) (x₀ : Fin n) {N : ℕ} (hN : Fintype.card (Fin n) ≤ N)
    {ρ : Fin n → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {e : Fin n ≃ Fin (Fintype.card (Fin n))} (he : NoChance.Falling ρ e)
    {pick : List (Step (Fin n) (Fin n)) → Fin n} (hp : ∀ R j, NoChance.Holds claims j R → NoChance.Holds claims (pick R) R ∧ (pick R = j ∨ e (pick R) < e j)) :
    ∑ θ, ρ θ * (e θ : ℕ) - ∑ θ, ρ θ * (far x₀ θ : ℝ) ≤ ∑ z, μ z * ∑ θ, ρ θ * NoChance.loss (Map.food toward) claims (π z) x₀ N θ ∧
    ∑ θ, ρ θ * NoChance.loss (Map.food toward) claims (NoChance.rule claims pick) x₀ N θ ≤ (n + 1) * (∑ z, μ z * ∑ θ, ρ θ * NoChance.loss (Map.food toward) claims (π z) x₀ N θ + ∑ θ, ρ θ * (far x₀ θ : ℝ)) + 2 * n :=
  ⟨Map.everyone_loses toward hμ hμ1 π true_line (fun _ => rfl) (way_line x₀) hN hρ he, Map.near toward hμ hμ1 π true_line (fun _ => rfl) spread_line (way_line x₀) hN hρ hρ1 he hp⟩

/-- Go on to the last place `t`; stay where there is food. -/
noncomputable def sweep (t : Fin n) : List (Step (Fin n) (Fin n)) → Fin n → Fin n
  | [], _ => t
  | s :: _, x => if s.r = 1 then x else t

lemma sweep_free (t : Fin n) (ht : ∀ x, x ≤ t) (x₀ θ : Fin n) (h : x₀ < θ) : ∀ m, spent (Map.food toward) claims θ (sweep t) x₀ m = 0 ∧
    ((((Map.food toward θ).life (sweep t) x₀ m).2 < θ ∧ sweep t ((Map.food toward θ).life (sweep t) x₀ m).1 ((Map.food toward θ).life (sweep t) x₀ m).2 = t) ∨
      (((Map.food toward θ).life (sweep t) x₀ m).2 = θ ∧ sweep t ((Map.food toward θ).life (sweep t) x₀ m).1 ((Map.food toward θ).life (sweep t) x₀ m).2 = θ))
  | 0 => ⟨by simp [spent, Body.life], Or.inl ⟨h, rfl⟩⟩
  | m + 1 => by
    obtain ⟨h1, h2⟩ := sweep_free t ht x₀ θ h m
    rw [spent_succ, h1]
    simp only [Body.life]
    set z := (Map.food toward θ).life (sweep t) x₀ m
    rcases h2 with ⟨h2, h3⟩ | ⟨h2, h3⟩
    · rw [h3]
      have hs : toward z.2 t = toward z.2 θ := Fin.ext (by have := ht θ; rw [toward_val, toward_val]; simp only [Fin.lt_def, Fin.le_def] at h2 this; split_ifs <;> omega)
      have hv : (toward z.2 t : ℕ) = z.2 + 1 := by have := ht θ; rw [toward_val]; simp only [Fin.lt_def, Fin.le_def] at h2 this; split_ifs <;> omega
      refine ⟨?_, ?_⟩
      · have : gap claims θ z.2 t = 0 := by simp only [gap, SecondHead.Claims.v, claims]; rw [hs, sub_self]
        rw [this]; norm_num
      · by_cases hq : toward z.2 t = θ
        · right; exact ⟨hq, by simp [Body.step, Map.food, sweep, hq]⟩
        · left
          refine ⟨?_, by simp [Body.step, Map.food, sweep, hq]⟩
          have : (toward z.2 t : ℕ) ≠ θ := fun e => hq (Fin.ext e)
          simp only [Map.food, Fin.lt_def] at h2 ⊢; omega
    · rw [h3, h2]
      have hs : toward θ θ = θ := by simp [toward]
      exact ⟨by simp [gap, SecondHead.Claims.v, claims], Or.inr ⟨hs, by simp [Body.step, Map.food, sweep, hs]⟩⟩

/-- **`Dear` is false on a row** for the agent that walks one way, whatever `L` and however small `lam`, unless every place ahead may be free. Walking on is free in every world where the food lies ahead, and tells of a place at each step.
From the middle place half of all worlds must be let off, and `lam (E[rank] - (r - 1)) - D` is then below nought for an even prior (by hand, not proved here). -/
theorem not_dear (t : Fin n) (ht : ∀ x, x ≤ t) (x₀ : Fin n) {L r : ℕ} {lam : ℝ} (hlam : 0 < lam) (h : Dear (Map.food toward) claims x₀ L r lam (sweep t)) : #{θ : Fin n | x₀ < θ} ≤ r := by
  obtain ⟨l, -, Q, -, hQ, -, E, -, hE, hp⟩ := h 0 univ ⟨t, mem_univ t⟩ fun _ _ _ _ => rfl
  refine (card_le_card fun θ hθ => ?_).trans hE
  by_contra hn
  have h1 := hp θ (mem_univ θ) hn
  rw [(sweep_free t ht x₀ θ (mem_filter.1 hθ).2 0).1, (sweep_free t ht x₀ θ (mem_filter.1 hθ).2 (0 + l)).1] at h1
  have h2 : (0 : ℝ) < #Q := Nat.cast_pos.2 hQ.card_pos
  have := mul_pos hlam h2; linarith
end Line

/-! ### Rates that differ -/

namespace Arms
open NoChance (Body True' Dear spent spent_succ gap Holds rule cur err Same)

/-- One act (`false`) pays a half for sure. The other pays 1 in world `true` and nothing in world `false`. -/
noncomputable def w (θ : Bool) : Body Unit Bool := ⟨fun _ a => if a then (if θ then 1 else 0) else 1 / 2, fun _ _ => ()⟩

noncomputable def c : SecondHead.Claims Unit Bool Bool where
  q i _ a := if a = i then 0 else -1 / 2
  rate i := if i then 1 else 1 / 2
  act i _ := i
  top i _ a := by simp only [ite_true]; split_ifs <;> norm_num

lemma true_arms (θ : Bool) : True' (w θ) c θ := fun x a => by cases θ <;> cases a <;> norm_num [w, c, SecondHead.Claims.v]

lemma v0 (i : Bool) (x : Unit) : c.v i x = 0 := by simp [SecondHead.Claims.v, c]

/-- Settling costs a half, for every agent. -/
theorem dear (π : List (Step Unit Bool) → Unit → Bool) : Dear w c () 1 1 (1 / 2) π := fun n S hS _ => by
  have pay : ∀ θ, θ ≠ π ((w θ).life π () n).1 ((w θ).life π () n).2 → spent w c θ π () n + 1 / 2 * (1 : ℕ) ≤ spent w c θ π () (n + 1) := fun θ h => by
    rw [spent_succ, gap, v0]; simp only [c]; rw [ite_eq_right (Ne.symm h)]; norm_num; linarith
  rename_i hsame
  obtain ⟨t, ht⟩ := hS
  set a := π ((w t).life π () n).1 ((w t).life π () n).2 with ha
  have act : ∀ θ ∈ S, π ((w θ).life π () n).1 ((w θ).life π () n).2 = a := fun θ hθ => by rw [hsame θ hθ t ht]
  by_cases h : a ∈ S
  · refine ⟨1, le_rfl, {a}, by simpa using h, singleton_nonempty _, fun θ _ h1 θ' _ h2 => ?_, {a}, Subset.rfl, by simp, fun θ hθ h1 => ?_⟩
    · have : θ = θ' := by simp only [mem_singleton] at h1 h2; revert h1 h2; cases θ <;> cases θ' <;> cases a <;> simp
      rw [this]
    · rw [card_singleton]; exact pay θ (by rw [act θ hθ]; simpa using h1)
  · refine ⟨1, le_rfl, {t}, by simpa using ht, singleton_nonempty _, fun θ hθ h1 θ' hθ' h2 => ?_, ∅, empty_subset _, by simp, fun θ hθ _ => ?_⟩
    · have : θ = θ' := by simp only [mem_singleton] at h1 h2; revert h1 h2; cases θ <;> cases θ' <;> cases t <;> simp
      rw [this]
    · rw [card_singleton]; exact pay θ (by rw [act θ hθ]; exact fun e => h (e ▸ hθ))

/-- Try the unsure act once. -/
noncomputable def tryer : List (Step Unit Bool) → Unit → Bool
  | [], _ => true
  | s :: _, _ => decide (s.r = 1)

lemma tryer_true : ∀ n, (w true).earns tryer () n = n ∧ tryer ((w true).life tryer () n).1 () = true
  | 0 => by simp [Body.earns, Body.life, tryer]
  | n + 1 => by
    obtain ⟨h1, h2⟩ := tryer_true n
    simp only [Body.earns, Body.life, tot_cons] at h1 ⊢
    rw [h1, h2]; constructor
    · simp [w, Body.step]; ring
    · simp [w, Body.step, tryer]

lemma tryer_false : ∀ n, (w false).earns tryer () (n + 1) = n / 2 ∧ tryer ((w false).life tryer () (n + 1)).1 () = false
  | 0 => by simp [Body.earns, Body.life, tryer, w, Body.step]
  | n + 1 => by
    obtain ⟨h1, h2⟩ := tryer_false n
    rw [Body.earns] at h1 ⊢; rw [Body.life]; simp only [tot_cons]
    rw [h1, h2]; constructor
    · simp [w, Body.step]; ring
    · simp only [tryer, w, Body.step]; norm_num

lemma sure (θ : Bool) {pick : List (Step Unit Bool) → Bool} (hp : pick [] = false) : ∀ n, (w θ).earns (rule c pick) () n = n / 2 ∧ (cur c pick ((w θ).life (rule c pick) () n).1).1 = false
  | 0 => by simp [Body.earns, Body.life, cur, hp]
  | n + 1 => by
    obtain ⟨h1, h2⟩ := sure θ hp n
    simp only [Body.earns, Body.life, tot_cons] at h1 ⊢
    have ha : rule c pick ((w θ).life (rule c pick) () n).1 ((w θ).life (rule c pick) () n).2 = false := by rw [rule, h2]; rfl
    rw [h1, ha]; constructor
    · simp [w, Body.step]; ring
    · have : NoChance.err c (cur c pick ((w θ).life (rule c pick) () n).1).1 ((w θ).step ((w θ).life (rule c pick) () n).2 false) = 0 := by
        rw [h2]; simp [NoChance.err, SecondHead.Claims.target, v0, Body.step, w]; simp [c]
      rw [cur, ite_eq_left this]; exact h2

lemma told_all (θ : Bool) (N : ℕ) : (w θ).earns (NoChance.told c θ) () N = N * c.rate θ := by
  have h := NoChance.earns_eq (true_arms θ) (NoChance.told c θ) () N
  rw [NoChance.told_spent, v0] at h; linarith

/-- **`N E[g]` is really lost.** The sure claim is likelier. `Dear` holds with `lam = 1/2`, `r = 1` (`dear`), so do all other hypotheses of `near_bayes`, `D = 0`, `M = 1`, `g true = 1/2`. The rule in falling order loses `N ρ(true) / 2`, all of `N E[g]`, and who tries the other act once at most `1/2`. -/
theorem poor_for_good {ρ : Bool → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {e : Bool ≃ Fin (Fintype.card Bool)} (he : e false < e true) {pick : List (Step Unit Bool) → Bool}
    (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ (pick R = j ∨ e (pick R) < e j)) (N : ℕ) :
    ∑ θ, ρ θ * NoChance.loss w c (rule c pick) () N θ = N * (ρ true * (1 / 2)) ∧ ∑ θ, ρ θ * NoChance.loss w c tryer () N θ ≤ 1 / 2 ∧
      (∀ (θ i : Bool) (x : Unit) (a : Bool), NoChance.err c i ((w θ).step x a) ≠ 0 → c.rate i - (w θ).pay x a ≤ 1) ∧ (∀ i x y, c.v i x - c.v i y ≤ 0) ∧ ∀ θ i, e i < e θ → c.rate θ ≤ c.rate i + if θ then 1 / 2 else 0 := by
  have h0 : pick [] = false := by
    rcases (hp [] false fun _ h => by simp at h).2 with h | h
    · exact h
    · cases hq : pick [] with
      | false => rfl
      | true => rw [hq] at h; exact absurd h (not_lt.2 he.le)
  rw [Fintype.sum_bool] at hρ1
  refine ⟨?_, ?_, fun θ i x a _ => ?_, fun i x y => by rw [v0]; norm_num, fun θ i h => ?_⟩
  · simp only [Fintype.sum_bool, NoChance.loss, told_all, (sure _ h0 N).1]; simp [c]; ring
  · simp only [Fintype.sum_bool, NoChance.loss, told_all, (tryer_true N).1]
    match N with
    | 0 => simp [Body.earns, Body.life]
    | n + 1 => rw [(tryer_false n).1]; simp [c]; nlinarith [hρ true, hρ false]
  · cases θ <;> cases i <;> cases a <;> norm_num [c, w]
  · cases θ <;> cases i
    · exact absurd h (lt_irrefl _)
    · exact absurd h (not_lt.2 he.le)
    · norm_num [c]
    · exact absurd h (lt_irrefl _)
end Arms

/-! ### `learned_life` -/

namespace Two
open SecondHead (blend moving along Made)

/-- Two memories to choose from. One never has keys, the other has the right ones after `t` acts. -/
noncomputable def keys (t : ℕ) (m _i : Bool) (R : List (Step Bool Bool)) (x a : Bool) : Bool × Bool → ℝ := if m ∧ t ≤ R.length then f x a else 0

lemma mid_le (θ i x a : Bool) : SecondHead.mid (w θ) c2 i x a ^ 2 ≤ 4 := by rw [mid_eq]; cases θ <;> cases i <;> cases x <;> cases a <;> norm_num [win, pays]

lemma left_out (θ i : Bool) (t : ℕ) : ∀ R : List (Step Bool Bool), along (fun R s => (SecondHead.mid (w θ) c2 i s.x s.a - keys t true i R s.x s.a ⬝ᵥ best θ i) ^ 2) R ≤ 4 * min R.length t
  | [] => by simp [along]
  | s :: R => by
    have ih := left_out θ i t R
    simp only [along, List.length_cons]
    by_cases h : t ≤ R.length
    · have e : keys t true i R s.x s.a = f s.x s.a := by simp [keys, h]
      rw [e, ← mid_key, sub_self]
      rw [min_eq_right (by exact_mod_cast h)] at ih
      rw [min_eq_right (by exact_mod_cast h.trans R.length.le_succ)]; linarith
    · have e : keys t true i R s.x s.a = 0 := by simp [keys, h]
      rw [e, zero_dotProduct, sub_zero]
      have h1 : R.length + 1 ≤ t := by omega
      rw [min_eq_left (by exact_mod_cast (R.length.le_succ.trans h1))] at ih
      rw [min_eq_left (by exact_mod_cast h1)]
      have := mid_le θ i s.x s.a; push_cast; linarith

/-- **Every hypothesis of `learned_life`, met in both worlds by one rule** that is told neither the world nor which memory has the right keys, nor when. `must_learn`: the two worlds can't both be served without learning. -/
theorem instance_learned {b η β : ℝ} (hb : 1 ≤ b) (hη : 0 < η) (hβ : 0 < β) (hβ1 : β ≤ 1) (t N : ℕ) : ∃ pick, ∀ (θ x₀ : Bool) (π),
    let G := ((4 : ℝ) ^ 2 + 4 * 4 * 0) / β + 4 * 2 ^ 2 * (β * 1 * N) + 8 * 2 ^ 2 * Real.log 2 + 3 / 2 * (4 * t) + b
    let J := Fintype.card (Bool × Bool) * Real.log (1 + N * 1 * 4 / (Fintype.card (Bool × Bool) * (b + G)))
    (w θ).mean π (tot Step.r) N [] x₀ - (w θ).mean (SecondHead.live c2 (blend c2 (fun _ => 1 / 2) (fun m => moving c2 (keys t m) β 4 2) 2) (fun _ => 4 * 1 ^ 2 * Real.log 2) pick (b + G)) (tot Step.r) N [] x₀
      ≤ 1 * (2 * J + 2) + N * (η * (25 / 12 * (b + G) + SecondHead.debt (fun _ => 4 * 1 ^ 2 * Real.log 2) b 0 N θ) + 0 + 0) + 9 / 2 * J / η + N * (1 + 1) * (6 * Real.exp (-b / (4 * 1 ^ 2))) := by
  obtain ⟨pick, hp⟩ := exists_best (blend c2 (fun _ : Bool => 1 / 2) (fun m => moving c2 (keys t m) β 4 2) 2) η
  refine ⟨pick, fun θ x₀ π => ?_⟩
  have hl2 := Real.log_nonneg one_le_two
  have hG : (0 : ℝ) ≤ ((4 : ℝ) ^ 2 + 4 * 4 * 0) / β + 4 * 2 ^ 2 * (β * 1 * N) + 8 * 2 ^ 2 * Real.log 2 + 3 / 2 * (4 * t) + b := by positivity
  have ha : 0 < b + (((4 : ℝ) ^ 2 + 4 * 4 * 0) / β + 4 * 2 ^ 2 * (β * 1 * N) + 8 * 2 ^ 2 * Real.log 2 + 3 / 2 * (4 * t) + b) := by linarith
  exact SecondHead.learned_life (w := w θ) (c := c2) (f := keys t) (P := fun _ => 1 / 2) (U := fun i _ => best θ i) (β := β) (r := 4) (Y := 2) (L := 1) rfl hβ (by norm_num) (by linarith) zero_le_one two_pos
    (fun m i R x a => by unfold keys; split_ifs; exacts [keyL x a, by simp]) (target_le θ) (fun _ => by norm_num) (Summable.of_finite) (by rw [tsum_fintype]; norm_num) (fun _ => true) (fun _ => by norm_num)
    (Λ := Real.log 2) (V := 0) (Z := 4 * t) (fun _ => by norm_num) hl2 (fun i _ => (best_le θ i).trans (by norm_num)) le_rfl
    (fun i R _ => le_of_eq (by induction R with | nil => rfl | cons s R ih => simp only [SecondHead.path, along] at ih ⊢; rw [ih (by simp only [List.length_cons] at *; omega)]; simp)) (by positivity)
    (fun i R _ _ => (left_out θ i t R).trans (by have : ((min R.length t : ℕ) : ℝ) ≤ t := Nat.cast_le.2 (min_le_right _ _); linarith)) p0_nonneg (i₀ := θ) (fun s => by rw [off_eq]; simp) one_pos zero_le_one hη (by linarith) le_rfl kraft hp (luck_le θ) spread2 (short2 θ) rfl
    (fun i s => (off_le θ i s).trans (by linarith)) (SecondHead.New.linear ha (by norm_num : (0 : ℝ) < 4) (gap θ) (gap_le θ) (off_key θ))
    (fun R hR => by have := SecondHead.learned_le ha (by norm_num : (0 : ℝ) < 4) (gap θ) (gap_le θ) (off_key θ) zero_le_one keyL R; rw [hR] at this; exact this) x₀ π
end Two

end Checks
end UntilWrong
end Bamdp

#print axioms Bamdp.UntilWrong.Checks.ways_lost_lots
#print axioms Bamdp.UntilWrong.Checks.Map.everyone_loses
#print axioms Bamdp.UntilWrong.Checks.Map.near
#print axioms Bamdp.UntilWrong.Checks.Line.near_line
#print axioms Bamdp.UntilWrong.Checks.Line.not_dear
#print axioms Bamdp.UntilWrong.Checks.Arms.dear
#print axioms Bamdp.UntilWrong.Checks.Arms.poor_for_good
#print axioms Bamdp.UntilWrong.Checks.Two.instance_learned
