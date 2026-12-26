import UntilWrongChecks
import BamdpNoChance
import BamdpKalmanHead

/-! The doors with any prior: what every agent loses, exactly. The doors inside `NoChance`. An instance of `SecondHead.kalman_life`. A price hidden in `InNats.Names`. -/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
open Finset
namespace Bamdp
namespace UntilWrong
namespace Checks

/-! ### 1. The doors with any prior -/

namespace Doors
variable {ι : Type*} [Fintype ι] [DecidableEq ι] (D : ℝ)

/-- What an agent has made at most in each world, by the order in which it tries the doors. -/
lemma lose_rank (hD : 0 ≤ D) (π : List (Step Bool ι) → Bool → ι) : ∀ (m : ℕ) (S : Finset ι), #S = m → ∀ n R, 2 * m ≤ n →
    ∃ r : ι → ℕ, Set.InjOn r S ∧ (∀ θ ∈ S, r θ < m) ∧ ∀ θ ∈ S, (w D θ).mean π (tot Step.r) n R false ≤ tot Step.r R - D * r θ
  | 0, S, hS, n, R, _ => by rw [card_eq_zero.1 hS]; exact ⟨fun _ => 0, by simp, by simp, by simp⟩
  | m + 1, S, hS, n, R, hn => by
    obtain ⟨n, rfl⟩ : ∃ k, n = k + 2 := ⟨n - 2, by omega⟩
    set a := π R false with ha
    set R' : List (Step Bool ι) := ⟨true, π (⟨false, a, 0, true⟩ :: R) true, -D, false⟩ :: ⟨false, a, 0, true⟩ :: R with hR'
    have wrong : ∀ θ, θ ≠ a → (w D θ).mean π (tot Step.r) (n + 2) R false = (w D θ).mean π (tot Step.r) n R' false := fun θ h => by
      simp only [World.mean, univ_unique, sum_singleton, w, World.step, one_mul, ← ha, ite_eq_right (Ne.symm h), ite_true, Bool.false_eq_true, ite_false, hR']
    have hR'' : tot Step.r R' = tot Step.r R - D := by simp [hR']; ring
    -- the door tried, or any other if that one is known to be wrong
    obtain ⟨t, ht, hta⟩ : ∃ t ∈ S, ∀ θ ∈ S, θ ≠ t → θ ≠ a := by
      by_cases h : a ∈ S
      · exact ⟨a, h, fun _ _ h => h⟩
      · obtain ⟨t, ht⟩ : S.Nonempty := card_pos.1 (by omega)
        exact ⟨t, ht, fun θ hθ _ e => h (e ▸ hθ)⟩
    obtain ⟨r, h1, h2, h3⟩ := lose_rank hD π m (S.erase t) (by rw [card_erase_of_mem ht, hS]; rfl) n R' (by omega)
    refine ⟨fun θ => if θ = t then 0 else r θ + 1, ?_, ?_, ?_⟩
    · intro x hx y hy hxy
      by_cases e1 : x = t <;> by_cases e2 : y = t
      · rw [e1, e2]
      · simp [e1, e2] at hxy
      · simp [e1, e2] at hxy
      · simp only [e1, e2, ite_false, Nat.add_right_cancel_iff] at hxy
        exact h1 (mem_coe.2 (mem_erase.2 ⟨e1, hx⟩)) (mem_coe.2 (mem_erase.2 ⟨e2, hy⟩)) hxy
    · intro θ hθ
      by_cases e : θ = t
      · simp [e]
      · have := h2 θ (mem_erase.2 ⟨e, hθ⟩); simp only [e, ite_false]; omega
    · intro θ hθ
      by_cases e : θ = t
      · simpa [e] using no_gain D hD t π (n + 2) R false
      · have := h3 θ (mem_erase.2 ⟨e, hθ⟩)
        rw [wrong θ (hta θ hθ e)]; rw [hR''] at this
        simp only [e, ite_false]; push_cast; linarith

/-- Short of being told, in the mean of world `θ`. -/
noncomputable def loss (π : List (Step Bool ι) → Bool → ι) (N : ℕ) (θ : ι) : ℝ :=
  (w D θ).mean (fun _ _ => θ) (tot Step.r) N [] false - (w D θ).mean π (tot Step.r) N [] false

/-- **Each agent ranks the doors, whatever it does, and loses `D` for each door ranked before the right one**, in every single world. -/
theorem loses_by_rank (hD : 0 ≤ D) (π : List (Step Bool ι) → Bool → ι) {N : ℕ} (hN : 2 * Fintype.card ι ≤ N) :
    ∃ r : ι ≃ Fin (Fintype.card ι), ∀ θ, D * (r θ : ℕ) ≤ loss D π N θ := by
  obtain ⟨r, h1, h2, h3⟩ := lose_rank D hD π (Fintype.card ι) univ card_univ N [] hN
  have hb : Function.Bijective fun θ => (⟨r θ, h2 θ (mem_univ θ)⟩ : Fin (Fintype.card ι)) :=
    (Fintype.bijective_iff_injective_and_card _).2 ⟨fun x y h => h1 (by simp) (by simp) (Fin.mk.inj_iff.1 h), by simp⟩
  refine ⟨Equiv.ofBijective _ hb, fun θ => ?_⟩
  have := h3 θ (mem_univ θ)
  rw [loss, told D hD, tot_nil]
  simp only [tot_nil, Equiv.ofBijective_apply] at this ⊢; linarith

/-- The doors by falling chance. -/
def Falling (ρ : ι → ℝ) (e : ι ≃ Fin (Fintype.card ι)) : Prop := ∀ i j, e i ≤ e j → ρ j ≤ ρ i

lemma exists_falling (ρ : ι → ℝ) : ∃ e, Falling ρ e := by
  let q := Fintype.equivFin ι
  let s := Tuple.sort fun i => -ρ (q.symm i)
  refine ⟨q.trans s.symm, fun i j h => ?_⟩
  have := Tuple.monotone_sort (fun i => -ρ (q.symm i)) h
  simpa [s] using this

/-- No other ranking has a smaller mean than that by falling chance. -/
lemma falling_least {ρ : ι → ℝ} {e : ι ≃ Fin (Fintype.card ι)} (he : Falling ρ e) (r : ι ≃ Fin (Fintype.card ι)) : ∑ θ, ρ θ * (e θ : ℕ) ≤ ∑ θ, ρ θ * (r θ : ℕ) := by
  let I (n m : Fin (Fintype.card ι)) : ℝ := if n < m then 1 else 0
  have k : ∀ m : Fin (Fintype.card ι), ((m : ℕ) : ℝ) = ∑ n, I n m := fun m => by
    simp only [I]
    rw [sum_boole, show univ.filter (fun n => n < m) = Iio m by ext; simp, Fin.card_Iio]
  have q : ∀ (s : ι ≃ Fin (Fintype.card ι)) n, ∑ θ, I n (s θ) = ∑ j, I n j := fun s n => Equiv.sum_comp s (I n)
  have h : ∀ n, ∑ θ, ρ θ * I n (e θ) ≤ ∑ θ, ρ θ * I n (r θ) := fun n => by
    have h0 : 0 ≤ ∑ θ, (ρ θ - ρ (e.symm n)) * (I n (r θ) - I n (e θ)) := sum_nonneg fun θ _ => by
      by_cases h1 : n < e θ
      · have h2 := he (e.symm n) θ (by simpa using h1.le)
        have h3 : I n (r θ) ≤ 1 := by simp only [I]; split_ifs <;> norm_num
        have h4 : I n (e θ) = 1 := ite_eq_left h1
        rw [h4]; exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith)
      · have h2 := he θ (e.symm n) (by simpa using not_lt.1 h1)
        have h3 : 0 ≤ I n (r θ) := by simp only [I]; split_ifs <;> norm_num
        have h4 : I n (e θ) = 0 := ite_eq_right h1
        rw [h4]; exact mul_nonneg (by linarith) (by linarith)
    have h1 : ∑ θ, (ρ θ - ρ (e.symm n)) * (I n (r θ) - I n (e θ)) = ∑ θ, ρ θ * I n (r θ) - ∑ θ, ρ θ * I n (e θ) - ρ (e.symm n) * (∑ θ, I n (r θ) - ∑ θ, I n (e θ)) := by
      rw [← sum_sub_distrib, ← sum_sub_distrib, mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun θ _ => by ring
    rw [h1, q, q, sub_self, mul_zero, sub_zero] at h0; linarith
  simp only [k, mul_sum]
  rw [sum_comm, sum_comm (s := univ (α := ι))]
  exact sum_le_sum fun n _ => h n

/-- **Any prior.** With chances `ρ`, doors ranked `0, 1, 2, …` by falling chance, every agent, the Bayes-optimal one too, loses at least `D ∑ ρ θ · rank θ` in the mean. -/
theorem any_prior_lost (hD : 0 ≤ D) {ρ : ι → ℝ} {e : ι ≃ Fin (Fintype.card ι)} (he : Falling ρ e) (π : List (Step Bool ι) → Bool → ι) {N : ℕ} (hN : 2 * Fintype.card ι ≤ N) (hρ : ∀ θ, 0 ≤ ρ θ) :
    D * ∑ θ, ρ θ * (e θ : ℕ) ≤ ∑ θ, ρ θ * loss D π N θ := by
  obtain ⟨r, hr⟩ := loses_by_rank D hD π hN
  have h1 := falling_least he r
  refine (mul_le_mul_of_nonneg_left h1 hD).trans ?_
  rw [mul_sum]
  exact sum_le_sum fun θ _ => by have := mul_le_mul_of_nonneg_left (hr θ) (hρ θ); linarith

/-- The same for an agent that draws its whole behaviour by lot. -/
theorem any_prior_lost_lots {Ω : Type*} [Fintype Ω] (hD : 0 ≤ D) {ρ : ι → ℝ} {e : ι ≃ Fin (Fintype.card ι)} (he : Falling ρ e) (π : Ω → List (Step Bool ι) → Bool → ι) (μ : Ω → ℝ)
    (h0 : ∀ z, 0 ≤ μ z) (h1 : ∑ z, μ z = 1) {N : ℕ} (hN : 2 * Fintype.card ι ≤ N) (hρ : ∀ θ, 0 ≤ ρ θ) :
    D * ∑ θ, ρ θ * (e θ : ℕ) ≤ ∑ θ, ρ θ * ∑ z, μ z * loss D (π z) N θ := by
  have h := sum_le_sum fun z (_ : z ∈ univ) => mul_le_mul_of_nonneg_left (any_prior_lost D hD he (π z) hN hρ) (h0 z)
  rw [← sum_mul, h1, one_mul] at h
  refine h.trans (le_of_eq ?_)
  simp only [mul_sum]; rw [sum_comm]
  exact sum_congr rfl fun θ _ => sum_congr rfl fun z _ => by ring

/-- For each agent that draws no lots there is a world where it loses `D (d - 1)`: twice what the even prior gives. -/
theorem worst_world [Nonempty ι] (hD : 0 ≤ D) (π : List (Step Bool ι) → Bool → ι) {N : ℕ} (hN : 2 * Fintype.card ι ≤ N) : ∃ θ, D * (Fintype.card ι - 1) ≤ loss D π N θ := by
  obtain ⟨r, hr⟩ := loses_by_rank D hD π hN
  have hc : 0 < Fintype.card ι := Fintype.card_pos
  refine ⟨r.symm ⟨Fintype.card ι - 1, by omega⟩, ?_⟩
  have := hr (r.symm ⟨Fintype.card ι - 1, by omega⟩)
  rw [Equiv.apply_symm_apply] at this
  simpa [Nat.cast_sub hc] using this

/-- How often the record was down. -/
def downs (R : List (Step Bool ι)) : ℕ := (R.map fun s => if s.x then 1 else 0).sum

/-- Try the doors in the order `e`, and stay with the one that isn't wrong. -/
noncomputable def inOrder [Nonempty ι] (e : ι ≃ Fin (Fintype.card ι)) (R : List (Step Bool ι)) (_ : Bool) : ι :=
  if h : downs R < Fintype.card ι then e.symm ⟨downs R, h⟩ else Classical.arbitrary ι

lemma inOrder_ge [Nonempty ι] (hD : 0 ≤ D) (e : ι ≃ Fin (Fintype.card ι)) (θ : ι) : ∀ n R, downs R ≤ (e θ : ℕ) →
    tot Step.r R - D * ((e θ : ℕ) - downs R) ≤ (w D θ).mean (inOrder e) (tot Step.r) n R false
  | 0, R, h => by
    have : (downs R : ℝ) ≤ (e θ : ℕ) := Nat.cast_le.2 h
    simp only [World.mean]; nlinarith [mul_nonneg hD (sub_nonneg.2 this)]
  | n + 1, R, h => by
    have hle : (downs R : ℝ) ≤ (e θ : ℕ) := Nat.cast_le.2 h
    have hlt : downs R < Fintype.card ι := lt_of_le_of_lt h (e θ).2
    by_cases hq : downs R = e θ
    · have ha : inOrder e R false = θ := by rw [inOrder, dite_eq_left hlt]; rw [Equiv.symm_apply_eq]; exact Fin.ext hq
      have ih := inOrder_ge hD e θ n (⟨false, θ, 0, false⟩ :: R) (by simpa [downs] using h)
      simp only [World.mean, univ_unique, sum_singleton, w, World.step, one_mul, ha, ite_true, Bool.false_eq_true, ite_false] at ih ⊢
      simpa [downs] using ih
    · have ha : inOrder e R false ≠ θ := by
        rw [inOrder, dite_eq_left hlt]; intro h'; rw [Equiv.symm_apply_eq] at h'; exact hq (congrArg Fin.val h')
      match n with
      | 0 =>
        simp only [World.mean, univ_unique, sum_singleton, w, World.step, one_mul, tot_cons, Bool.false_eq_true, ite_false]
        nlinarith [mul_nonneg hD (sub_nonneg.2 hle)]
      | n + 1 =>
        have ih := inOrder_ge hD e θ n (⟨true, inOrder e (⟨false, inOrder e R false, 0, true⟩ :: R) true, -D, false⟩ :: ⟨false, inOrder e R false, 0, true⟩ :: R)
          (by simp only [downs, List.map_cons, List.sum_cons] at h hq ⊢; simp; omega)
        simp only [World.mean, univ_unique, sum_singleton, w, World.step, one_mul, ha, ite_true, Bool.false_eq_true, ite_false] at ih ⊢
        refine le_trans (le_of_eq ?_) ih
        simp [downs]; ring

/-- **The bound is met**: trying the doors by falling chance loses no more than it. So `D ∑ ρ θ · rank θ` is what the Bayes-optimal agent loses, exactly. -/
theorem any_prior_met [Nonempty ι] (hD : 0 ≤ D) {ρ : ι → ℝ} (e : ι ≃ Fin (Fintype.card ι)) (hρ : ∀ θ, 0 ≤ ρ θ) (N : ℕ) :
    ∑ θ, ρ θ * loss D (inOrder e) N θ ≤ D * ∑ θ, ρ θ * (e θ : ℕ) := by
  rw [mul_sum]
  refine sum_le_sum fun θ _ => ?_
  have h := inOrder_ge D hD e θ N [] (by simp [downs])
  have : loss D (inOrder e) N θ ≤ D * (e θ : ℕ) := by rw [loss, told D hD]; simp [downs] at h ⊢; linarith
  have := mul_le_mul_of_nonneg_left this (hρ θ); linarith
end Doors

/-! ### 2. The doors inside `NoChance` -/

section Tight
open NoChance (Body Holds True' cur rule true_holds life_made given_up_le')
open SecondHead (Claims)
variable {X A ι : Type*} {w : Body X A} {c : SecondHead.Claims X A ι} {pick : List (Step X A) → ι} {k : Type*} [Fintype k] {f : X → A → k → ℝ} {V : ι → k → ℝ} {D M ε : ℝ}

lemma short_tight (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ i x a, NoChance.err c i (w.step x a) ≠ 0 → c.rate i - w.pay x a ≤ M)
    {i₀ : ι} (hp : ∀ R, Holds c i₀ R → Holds c (pick R) R ∧ c.rate i₀ ≤ c.rate (pick R) + ε) (h0 : True' w c i₀) (x₀ : X) : ∀ n, ∃ y, n * c.rate i₀ - w.earns (rule c pick) x₀ n ≤
      n * ε + c.v (cur c pick (w.life (rule c pick) x₀ n).1).1 (w.life (rule c pick) x₀ n).2 - c.v (cur c pick (w.life (rule c pick) x₀ n).1).1 y + (D + M) * (cur c pick (w.life (rule c pick) x₀ n).1).2
  | 0 => ⟨x₀, by simp [Body.earns, Body.life, cur]⟩
  | n + 1 => by
    obtain ⟨y, hy⟩ := short_tight hD hM hp h0 x₀ n
    have hg := (NoChance.cur_spec hp _ (true_holds h0 (life_made (w := w) (rule c pick) x₀ n))).2
    simp only [Body.earns, Body.life, tot_cons] at hy ⊢
    set z := w.life (rule c pick) x₀ n
    set i := (cur c pick z.1).1 with hi
    set a := rule c pick z.1 z.2 with ha
    have hv : c.q i z.2 a = c.v i z.2 := rfl
    have hr : (w.step z.2 a).r = w.pay z.2 a := rfl
    rw [hr]
    by_cases he : NoChance.err c i (w.step z.2 a) = 0
    · refine ⟨y, ?_⟩
      have e : cur c pick (w.step z.2 a :: z.1) = cur c pick z.1 := by rw [cur, ite_eq_left he]
      rw [e, ← hi]
      have h1 : c.q i z.2 a - (w.pay z.2 a - c.rate i + c.v i (w.next z.2 a)) = 0 := he
      push_cast; linarith
    · refine ⟨w.next z.2 a, ?_⟩
      have e : cur c pick (w.step z.2 a :: z.1) = (pick (w.step z.2 a :: z.1), (cur c pick z.1).2 + 1) := by rw [cur, ite_eq_right he]
      rw [e]
      have h1 := hD i z.2 y
      have h2 := hM i z.2 a he
      push_cast; linarith

/-- `NoChance.one_life` with `M` asked for only where a claim is shown wrong. -/
theorem one_life_tight (hf : ∀ i s, (∃ x a, s = w.step x a) → NoChance.err c i s = ∑ j, f s.x s.a j * V i j) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM0 : 0 ≤ M)
    (hM : ∀ i x a, NoChance.err c i (w.step x a) ≠ 0 → c.rate i - w.pay x a ≤ M)
    (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ c.rate j ≤ c.rate (pick R) + ε) {i₀ : ι} (h0 : True' w c i₀) (x₀ : X) (π : List (Step X A) → X → A) (N : ℕ) :
    w.earns π x₀ N - w.earns (rule c pick) x₀ N ≤ (Fintype.card k + 2) * D + Fintype.card k * M + N * ε := by
  obtain ⟨y, hy⟩ := short_tight hD hM (fun R => hp R i₀) h0 x₀ N
  have h1 := NoChance.no_more h0 π x₀ N
  have hm := life_made (w := w) (rule c pick) x₀ N
  have h2 : ((cur c pick (w.life (rule c pick) x₀ N).1).2 : ℝ) ≤ Fintype.card k := Nat.cast_le.2 (given_up_le' hf (fun R => hp R i₀) hm (true_holds h0 hm))
  have h3 := hD i₀ x₀ (w.life π x₀ N).2
  have h4 := hD (cur c pick (w.life (rule c pick) x₀ N).1).1 (w.life (rule c pick) x₀ N).2 y
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have h5 := mul_le_mul_of_nonneg_left h2 (add_nonneg hD0 hM0)
  linarith

/-- `NoChance.in_order` with `M` asked for only where a claim is shown wrong. -/
theorem in_order_tight [Fintype ι] (before : ι → ι → Prop) [∀ j, DecidablePred fun i => before i j] (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM0 : 0 ≤ M)
    (hM : ∀ i x a, NoChance.err c i (w.step x a) ≠ 0 → c.rate i - w.pay x a ≤ M) {i₀ : ι} {g : ℝ} (hg0 : 0 ≤ g) (hg : ∀ i, before i i₀ → c.rate i₀ ≤ c.rate i + g)
    (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ (pick R = j ∨ before (pick R) j)) (h0 : True' w c i₀) (x₀ : X) (π : List (Step X A) → X → A) (N : ℕ) :
    w.earns π x₀ N - w.earns (rule c pick) x₀ N ≤ 2 * D + (D + M) * #{i | before i i₀} + N * g := by
  classical
  have hp' : ∀ R, Holds c i₀ R → Holds c (pick R) R ∧ c.rate i₀ ≤ c.rate (pick R) + g := fun R h => ⟨(hp R i₀ h).1, by
    rcases (hp R i₀ h).2 with e | e
    · rw [e]; linarith
    · exact hg _ e⟩
  obtain ⟨y, hy⟩ := short_tight hD hM hp' h0 x₀ N
  have h1 := NoChance.no_more h0 π x₀ N
  have hh := true_holds h0 (life_made (w := w) (rule c pick) x₀ N)
  obtain ⟨-, -, S, hS, hw⟩ := NoChance.given_up_set before hp _ hh
  have ha : (cur c pick (w.life (rule c pick) x₀ N).1).2 ≤ #{i | before i i₀} := hS ▸ card_le_card fun i hi => by simpa using (hw i hi).1
  have h2 : ((cur c pick (w.life (rule c pick) x₀ N).1).2 : ℝ) ≤ #{i | before i i₀} := Nat.cast_le.2 ha
  have h3 := hD i₀ x₀ (w.life π x₀ N).2
  have h4 := hD (cur c pick (w.life (rule c pick) x₀ N).1).1 (w.life (rule c pick) x₀ N).2 y
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have h5 := mul_le_mul_of_nonneg_left h2 (add_nonneg hD0 hM0)
  linarith

/-- A pick as `in_order` wants it exists for any ranking of finitely many claims. -/
theorem exists_ranked [Fintype ι] [Nonempty ι] (c : SecondHead.Claims X A ι) (r : ι → ℕ) (hr : Function.Injective r) :
    ∃ pick : List (Step X A) → ι, ∀ R j, Holds c j R → Holds c (pick R) R ∧ (pick R = j ∨ r (pick R) < r j) := by
  classical
  have : ∀ R, ∃ i, ∀ j, Holds c j R → Holds c i R ∧ (i = j ∨ r i < r j) := fun R => by
    by_cases h : ∃ j, Holds c j R
    · obtain ⟨j, hj⟩ := h
      obtain ⟨i, hi, hm⟩ := (univ.filter fun i => Holds c i R).exists_min_image r ⟨j, by simp [hj]⟩
      refine ⟨i, fun j hj => ⟨(mem_filter.1 hi).2, ?_⟩⟩
      rcases (hm j (by simp [hj])).eq_or_lt with h | h
      · exact Or.inl (hr h)
      · exact Or.inr h
    · exact ⟨Classical.arbitrary ι, fun j hj => absurd ⟨j, hj⟩ h⟩
  choose pick h using this
  exact ⟨pick, h⟩

/-- A pick as `NoChance` wants it exists for finitely many claims, with `ε = 0`. -/
theorem exists_hopeful [Fintype ι] [Nonempty ι] (c : SecondHead.Claims X A ι) : ∃ pick : List (Step X A) → ι, ∀ R j, Holds c j R → Holds c (pick R) R ∧ c.rate j ≤ c.rate (pick R) + 0 := by
  classical
  have : ∀ R, ∃ i, ∀ j, Holds c j R → Holds c i R ∧ c.rate j ≤ c.rate i + 0 := fun R => by
    by_cases h : ∃ j, Holds c j R
    · obtain ⟨j, hj⟩ := h
      obtain ⟨i, hi, hm⟩ := (univ.filter fun i => Holds c i R).exists_max_image c.rate ⟨j, by simp [hj]⟩
      exact ⟨i, fun j hj => ⟨(mem_filter.1 hi).2, by rw [add_zero]; exact hm j (by simp [hj])⟩⟩
    · exact ⟨Classical.arbitrary ι, fun j hj => absurd ⟨j, hj⟩ h⟩
  choose pick h using this
  exact ⟨pick, h⟩

/-- A world without chance, as one with. -/
def toWorld (w : Body X A) : World X A Unit where
  p _ _ _ := 1
  pay x a _ := w.pay x a
  next x a _ := w.next x a
  pos _ _ _ := zero_le_one
  one _ _ := by simp

lemma mean_life (w : Body X A) (π) (x₀ : X) (F : List (Step X A) → ℝ) : ∀ n m, (toWorld w).mean π F n (w.life π x₀ m).1 (w.life π x₀ m).2 = F (w.life π x₀ (m + n)).1
  | 0, m => rfl
  | n + 1, m => by
    have h := mean_life w π x₀ F n (m + 1)
    simp only [World.mean, univ_unique, sum_singleton]
    rw [show m + (n + 1) = m + 1 + n by ring, ← h]
    exact one_mul _

lemma mean_earns (w : Body X A) (π) (x₀ : X) (N : ℕ) : (toWorld w).mean π (tot Step.r) N [] x₀ = w.earns π x₀ N := by
  have := mean_life w π x₀ (tot Step.r) N 0
  rw [Nat.zero_add] at this; exact this
end Tight

namespace Doors
open NoChance (Body Holds True' cur rule true_holds life_made given_up_le')
variable {ι : Type*} [Fintype ι] [DecidableEq ι] (D : ℝ)

/-- The doors as `NoChance` has worlds. -/
def b (θ : ι) : Body Bool ι := ⟨fun x _ => if x then -D else 0, fun x a => if x then false else if a = θ then false else true⟩

lemma same_world (θ : ι) : toWorld (b D θ) = w D θ := rfl

/-- The same claims. -/
def c' (hD : 0 ≤ D) : SecondHead.Claims Bool ι ι where
  q := (c D hD).q
  rate := (c D hD).rate
  act := (c D hD).act
  top := (c D hD).top

lemma true' (hD : 0 ≤ D) (θ : ι) : True' (b D θ) (c' D hD) θ := by
  intro x a
  cases x <;> by_cases h : a = θ <;> simp [b, c', c, SecondHead.Claims.v, h]

/-- One feature for each door but the right one. -/
def feat (θ : ι) (x : Bool) (a : ι) (j : {j // j ≠ θ}) : ℝ := if x then 0 else if a = j then D else if a = θ then -D else 0

lemma feat_ok (hD : 0 ≤ D) (θ : ι) : ∀ i s, (∃ x a, s = (b D θ).step x a) → NoChance.err (c' D hD) i s = ∑ j : {j // j ≠ θ}, feat D θ s.x s.a j * (if i = j then 1 else 0) := by
  rintro i _ ⟨x, a, rfl⟩
  by_cases hi : i = θ
  · have : ∀ j : {j // j ≠ θ}, (if i = (j : ι) then (1 : ℝ) else 0) = 0 := fun j => ite_eq_right fun h => j.2 (h.symm.trans hi)
    simp only [this, mul_zero, sum_const_zero]
    subst hi
    have h := true' D hD i x a
    simp only [NoChance.err, SecondHead.Claims.target, Body.step]
    rw [h]; ring
  · rw [sum_eq_single (⟨i, hi⟩ : {j // j ≠ θ}) (fun j _ hj => by rw [ite_eq_right fun h => hj (Subtype.ext h.symm), mul_zero]) (fun h => absurd (mem_univ _) h)]
    have hi' : ¬ θ = i := fun h => hi h.symm
    cases x <;> by_cases h1 : a = i <;> by_cases h2 : a = θ <;> simp_all [NoChance.err, b, c', c, feat, SecondHead.Claims.target, SecondHead.Claims.v, Body.step]

/-- As `NoChance` asks for `M`, it is at least `D` in this world. -/
theorem M_is_D [Nonempty ι] (hD : 0 ≤ D) (θ : ι) {M : ℝ} (hM : ∀ (i : ι) (x : Bool) (a : ι), (c' D hD).rate i - (b D θ).pay x a ≤ M) : D ≤ M := by
  have := hM θ true θ; simpa [c', c, b] using this

lemma cards (θ : ι) : (Fintype.card {j // j ≠ θ} : ℝ) = Fintype.card ι - 1 := by
  have hc : 0 < Fintype.card ι := Fintype.card_pos_iff.2 ⟨θ⟩
  rw [show Fintype.card {j // j ≠ θ} = Fintype.card ι - 1 by simp [Fintype.card_subtype_compl], Nat.cast_sub hc]; simp

/-- **`NoChance.one_life` as it stands, in this world**: `2 d D` for `d` doors, `d - 1` features. -/
theorem as_it_stands (hD : 0 ≤ D) {pick : List (Step Bool ι) → ι} (hp : ∀ (R : List (Step Bool ι)) (j : ι), Holds (c' D hD) j R → Holds (c' D hD) (pick R) R ∧ (c' D hD).rate j ≤ (c' D hD).rate (pick R) + 0) (θ : ι) (N : ℕ) (π : List (Step Bool ι) → Bool → ι) :
    (b D θ).earns π false N - (b D θ).earns (rule (c' D hD) pick) false N ≤ 2 * Fintype.card ι * D := by
  have h := NoChance.one_life (M := D) (ε := 0) (feat_ok D hD θ) (fun i x y => spread D hD i x y) hD (fun i x a => by cases x <;> simp [c', c, b, hD]) hp (true' D hD θ) false π N
  rw [cards] at h; linarith

/-- **Both sides in one world.** The rule loses at most `(d + 1) D` in every world of `d` doors; every agent loses `(d - 1) D / 2` in the mean of the even prior, and `(d - 1) D` in some world if it draws no lots. -/
theorem both_sides [Nonempty ι] (hD : 0 ≤ D) {pick : List (Step Bool ι) → ι} (hp : ∀ (R : List (Step Bool ι)) (j : ι), Holds (c' D hD) j R → Holds (c' D hD) (pick R) R ∧ (c' D hD).rate j ≤ (c' D hD).rate (pick R) + 0)
    {N : ℕ} (hN : 2 * Fintype.card ι ≤ N) :
    (∀ θ, loss D (rule (c' D hD) pick) N θ ≤ (Fintype.card ι + 1) * D) ∧
    (∀ π, (Fintype.card ι - 1) / 2 * D ≤ ∑ θ : ι, 1 / (Fintype.card ι : ℝ) * loss D π N θ) ∧ ∀ π, ∃ θ : ι, (Fintype.card ι - 1) * D ≤ loss D π N θ := by
  have hc : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.2 Fintype.card_pos
  refine ⟨fun θ => ?_, fun π => ?_, fun π => ?_⟩
  · have h := one_life_tight (M := 0) (ε := 0) (feat_ok D hD θ) (fun i x y => spread D hD i x y) le_rfl
      (fun i x a he => by
        cases x
        · simp [c', c, b]
        · exact absurd (by simp [NoChance.err, b, c', c, SecondHead.Claims.target, SecondHead.Claims.v, Body.step]) he) hp (true' D hD θ) false (fun _ _ => θ) N
    rw [cards] at h
    rw [loss, ← same_world, mean_earns, mean_earns]; linarith
  · have h := spread_per_feature_lost D hD π N hN
    rw [← mul_sum]
    have : ∑ θ, loss D π N θ = ∑ θ, ((w D θ).mean (fun _ _ => θ) (tot Step.r) N [] false - (w D θ).mean π (tot Step.r) N [] false) := rfl
    rw [this, one_div, inv_mul_eq_div, le_div_iff₀ hc]; linarith
  · obtain ⟨θ, h⟩ := worst_world D hD π hN
    exact ⟨θ, by linarith⟩

lemma wrong_is_cheap (hD : 0 ≤ D) (θ i : ι) (x : Bool) (a : ι) (he : NoChance.err (c' D hD) i ((b D θ).step x a) ≠ 0) : (c' D hD).rate i - (b D θ).pay x a ≤ 0 := by
  cases x
  · simp [c', c, b]
  · exact absurd (by simp [NoChance.err, b, c', c, SecondHead.Claims.target, SecondHead.Claims.v, Body.step]) he

lemma ranked_before (e : ι ≃ Fin (Fintype.card ι)) (θ : ι) : #{i | (e i : ℕ) < e θ} = (e θ : ℕ) := by
  have h : ({i | (e i : ℕ) < e θ} : Finset ι).map e.toEmbedding = Finset.Iio (e θ) := by
    ext j
    simp only [mem_map, mem_filter, mem_univ, true_and, mem_Iio, Equiv.toEmbedding_apply]
    exact ⟨fun ⟨i, h, e⟩ => e ▸ h, fun h => ⟨e.symm j, by simpa using h, by simp⟩⟩
  rw [← card_map e.toEmbedding, h, Fin.card_Iio]

/-- **`NoChance.in_order_bayes` against the best there is, in one world and for any prior.** The claims tried by falling chance lose at most two spreads more than the Bayes-optimal agent, which loses `D ∑ ρ θ · rank θ`. -/
theorem likely_first (hD : 0 ≤ D) {ρ : ι → ℝ} {e : ι ≃ Fin (Fintype.card ι)} (he : Falling ρ e) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {pick : List (Step Bool ι) → ι}
    (hp : ∀ (R : List (Step Bool ι)) (j : ι), Holds (c' D hD) j R → Holds (c' D hD) (pick R) R ∧ (pick R = j ∨ (e (pick R) : ℕ) < e j)) {N : ℕ} (hN : 2 * Fintype.card ι ≤ N) :
    ∑ θ, ρ θ * loss D (rule (c' D hD) pick) N θ ≤ 2 * D + D * ∑ θ, ρ θ * (e θ : ℕ) ∧ ∀ π, D * ∑ θ, ρ θ * (e θ : ℕ) ≤ ∑ θ, ρ θ * loss D π N θ := by
  refine ⟨?_, fun π => any_prior_lost D hD he π hN hρ⟩
  have h : ∀ θ, loss D (rule (c' D hD) pick) N θ ≤ 2 * D + D * (e θ : ℕ) := fun θ => by
    have h := in_order_tight (M := 0) (g := 0) (fun i j => (e i : ℕ) < e j) (fun i x y => spread D hD i x y) le_rfl (wrong_is_cheap D hD θ) le_rfl (fun i _ => by simp [c', c]) hp (true' D hD θ) false (fun _ _ => θ) N
    rw [ranked_before] at h
    rw [loss, ← same_world, mean_earns, mean_earns]; linarith
  refine (sum_le_sum fun θ _ => mul_le_mul_of_nonneg_left (h θ) (hρ θ)).trans (le_of_eq ?_)
  simp only [mul_add]
  rw [sum_add_distrib, ← sum_mul, hρ1, one_mul, mul_sum]
  exact congrArg _ (sum_congr rfl fun θ _ => by ring)

/-- `in_order_bayes` as it stands: its `M` is `D` here, so the count is paid twice. -/
theorem likely_first_as_it_stands (hD : 0 ≤ D) {ρ : ι → ℝ} (e : ι ≃ Fin (Fintype.card ι)) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {pick : List (Step Bool ι) → ι}
    (hp : ∀ (R : List (Step Bool ι)) (j : ι), Holds (c' D hD) j R → Holds (c' D hD) (pick R) R ∧ (pick R = j ∨ (e (pick R) : ℕ) < e j)) (N : ℕ) (π : List (Step Bool ι) → Bool → ι) :
    ∑ θ, ρ θ * (b D θ).earns π false N - ∑ θ, ρ θ * (b D θ).earns (rule (c' D hD) pick) false N ≤ 2 * D + 2 * D * ∑ θ, ρ θ * (e θ : ℕ) := by
  rw [← sum_sub_distrib]
  have h : ∀ θ, (b D θ).earns π false N - (b D θ).earns (rule (c' D hD) pick) false N ≤ 2 * D + 2 * D * (e θ : ℕ) := fun θ => by
    have h := NoChance.in_order (M := D) (g := 0) (fun i j => (e i : ℕ) < e j) (feat_ok D hD θ) (fun i x y => spread D hD i x y) hD (fun i x a => by cases x <;> simp [c', c, b, hD]) le_rfl
      (fun i _ => by simp [c', c]) hp (true' D hD θ) false π N
    rw [ranked_before] at h
    have h2 : ((min (Fintype.card {j // j ≠ θ}) (e θ : ℕ) : ℕ) : ℝ) ≤ (e θ : ℕ) := Nat.cast_le.2 (min_le_right _ _)
    have h3 := mul_le_mul_of_nonneg_left h2 (add_nonneg hD hD)
    push_cast at h h3; linarith
  have h' : ∀ θ ∈ univ, ρ θ * (b D θ).earns π false N - ρ θ * (b D θ).earns (rule (c' D hD) pick) false N ≤ ρ θ * (2 * D + 2 * D * (e θ : ℕ)) := fun θ _ => by
    rw [← mul_sub]; exact mul_le_mul_of_nonneg_left (h θ) (hρ θ)
  refine (sum_le_sum h').trans (le_of_eq ?_)
  simp only [mul_add]
  rw [sum_add_distrib, ← sum_mul, hρ1, one_mul, mul_sum]
  exact congrArg _ (sum_congr rfl fun θ _ => by ring)
end Doors

/-! ### 3. `SecondHead.kalman_life` holds where something must be learned -/

namespace Two
open SecondHead (kalman)

noncomputable def c2 : SecondHead.Claims Bool Bool Bool where
  q := c.q
  rate := c.rate
  act := c.act
  top := c.top

noncomputable def f (x a : Bool) : Bool × Bool → ℝ := Pi.single (x, a) 1

lemma mid_eq (θ i x a : Bool) : SecondHead.mid (w θ) c2 i x a = pays x - win i i + win θ a := by
  cases θ <;> cases i <;> cases x <;> cases a <;> norm_num [SecondHead.mid, w, c2, c, SecondHead.Claims.target, SecondHead.Claims.v, World.step, win, pays]

lemma off_eq (θ i : Bool) (s : Step Bool Bool) : SecondHead.off (w θ) c2 i s = win i s.a - win θ s.a := by
  rw [SecondHead.off, mid_eq]; simp only [c2, c]; ring

lemma win_near (i θ a : Bool) : |win i a - win θ a| ≤ 1 := by
  cases i <;> cases θ <;> cases a <;> rw [abs_le] <;> constructor <;> norm_num [win]

lemma keyL (x a : Bool) : f x a ⬝ᵥ f x a ≤ 1 := by simp [f]

/-- The best weights for claim `i` in world `θ`. -/
noncomputable def best (θ i : Bool) (z : Bool × Bool) : ℝ := pays z.1 - win i i + win θ z.2

lemma mid_key (θ i x a : Bool) : SecondHead.mid (w θ) c2 i x a = f x a ⬝ᵥ best θ i := by rw [mid_eq, f]; simp [best]

lemma best_le (θ i : Bool) : best θ i ⬝ᵥ best θ i ≤ 16 := by cases i <;> cases θ <;> norm_num [dotProduct, Fintype.sum_prod_type, win, pays, best]

/-- What claim `i` is off by in world `θ`, as weights. -/
noncomputable def gap (θ i : Bool) (z : Bool × Bool) : ℝ := win i z.2 - win θ z.2

lemma gap_le (θ i : Bool) : gap θ i ⬝ᵥ gap θ i ≤ 4 := by cases i <;> cases θ <;> norm_num [dotProduct, Fintype.sum_prod_type, win, gap]

lemma off_key (θ i : Bool) (s : Step Bool Bool) : SecondHead.off (w θ) c2 i s = f s.x s.a ⬝ᵥ gap θ i := by rw [off_eq, f]; simp [gap]

lemma off_le (θ i : Bool) (s : Step Bool Bool) : SecondHead.off (w θ) c2 i s ^ 2 ≤ 1 := by rw [off_eq]; exact (sq_le_one_iff_abs_le_one _).2 (win_near i θ s.a)

lemma target_le (θ i x a o : Bool) : |c2.target i ((w θ).step x a o)| ≤ 2 := by
  cases θ <;> cases i <;> cases x <;> cases a <;> cases o <;> rw [abs_le] <;> constructor <;> norm_num [w, c2, c, SecondHead.Claims.target, SecondHead.Claims.v, World.step, win, pays]

lemma luck_le (θ i x a o : Bool) : |SecondHead.luck (w θ) c2 i ((w θ).step x a o)| ≤ 1 := by
  rw [SecondHead.luck]; simp only [World.step]; rw [mid_eq]
  cases θ <;> cases i <;> cases x <;> cases a <;> cases o <;> rw [abs_le] <;> constructor <;> norm_num [w, c2, c, SecondHead.Claims.target, SecondHead.Claims.v, win, pays]

lemma spread2 (i x y : Bool) : c2.v i x - c2.v i y ≤ 1 := by cases i <;> cases x <;> cases y <;> norm_num [c2, c, SecondHead.Claims.v, win, pays]

lemma short2 (θ x a o : Bool) : c2.rate θ - (w θ).pay x a o ≤ 1 := by cases θ <;> cases x <;> norm_num [w, c2, c, win, pays]

lemma p0_nonneg (_ : Bool) : (0 : ℝ) ≤ 4 * 1 ^ 2 * Real.log 2 := by have := Real.log_nonneg one_le_two; positivity

lemma kraft : ∑ _i : Bool, Real.exp (-(4 * 1 ^ 2 * Real.log 2) / (4 * 1 ^ 2)) ≤ 1 := by
  rw [Fintype.sum_bool, show -(4 * 1 ^ 2 * Real.log 2) / (4 * 1 ^ 2) = -Real.log 2 by ring, Real.exp_neg, Real.exp_log two_pos]; norm_num

/-- Of two claims one has the best score. -/
lemma exists_best (g : SecondHead.Head Bool Bool Bool) (η : ℝ) :
    ∃ pick : List (Step Bool Bool) → Bool, ∀ R j, SecondHead.score c2 g (fun _ => 4 * 1 ^ 2 * Real.log 2) η j R ≤ SecondHead.score c2 g (fun _ => 4 * 1 ^ 2 * Real.log 2) η (pick R) R + 0 := by
  have : ∀ R, ∃ i, ∀ j, SecondHead.score c2 g (fun _ => 4 * 1 ^ 2 * Real.log 2) η j R ≤ SecondHead.score c2 g (fun _ => 4 * 1 ^ 2 * Real.log 2) η i R + 0 := fun R => by
    obtain ⟨i, -, hi⟩ := exists_max_image univ (fun j => SecondHead.score c2 g (fun _ => 4 * 1 ^ 2 * Real.log 2) η j R) univ_nonempty
    exact ⟨i, fun j => by rw [add_zero]; exact hi j (mem_univ j)⟩
  choose pick hp using this
  exact ⟨pick, hp⟩

/-- What the filter pays to learn, for two worlds, two states and two acts. -/
noncomputable def G (N : ℕ) : ℝ := 1 * 16 + 4 * (2 : ℝ) ^ 2 * (Fintype.card (Bool × Bool) * Real.log (1 + N * 1 / (Fintype.card (Bool × Bool) * 1)))

/-- Every hypothesis of `kalman_life`, met in both worlds by one rule; `must_learn` says the two worlds can't both be served without learning. -/
theorem instance_kalman {b η : ℝ} (hb : 1 ≤ b) (hη : 0 < η) (N : ℕ) : ∃ pick, ∀ (θ x₀ : Bool) (π),
    (w θ).mean π (tot Step.r) N [] x₀ - (w θ).mean (SecondHead.live c2 (kalman c2 f 1 2) (fun _ => 4 * 1 ^ 2 * Real.log 2) pick (b + G N)) (tot Step.r) N [] x₀
      ≤ 1 * (2 * (Fintype.card (Bool × Bool) * Real.log (1 + N * 1 * 4 / (Fintype.card (Bool × Bool) * (b + G N)))) + 2)
        + N * (η * (25 / 12 * (b + G N) + SecondHead.debt (fun _ => 4 * 1 ^ 2 * Real.log 2) b 0 N θ) + 0 + 0)
        + 9 / 2 * (Fintype.card (Bool × Bool) * Real.log (1 + N * 1 * 4 / (Fintype.card (Bool × Bool) * (b + G N)))) / η + N * (1 + 1) * (3 * Real.exp (-b / (4 * 1 ^ 2))) := by
  have hG : 0 ≤ G N := by
    have := Real.log_nonneg (show (1 : ℝ) ≤ 1 + N * 1 / (Fintype.card (Bool × Bool) * 1) from le_add_of_nonneg_right (by positivity))
    unfold G; positivity
  have ha : 0 < b + G N := by linarith
  obtain ⟨pick, hp⟩ := exists_best (kalman c2 f 1 2) η
  refine ⟨pick, fun θ x₀ π => ?_⟩
  exact SecondHead.kalman_life (w := w θ) (c := c2) (f := f) (v := 1) (Y := 2) (L := 1) (g := kalman c2 f 1 2) rfl (S := 16) one_pos zero_le_one keyL (target_le θ)
    (F := best θ) (mid_key θ) (best_le θ) (by norm_num) p0_nonneg (i₀ := θ) (fun s => by rw [off_eq]; simp) one_pos zero_le_one hη (by linarith) le_rfl kraft hp (luck_le θ) spread2 (short2 θ) rfl
    (fun i s => (off_le θ i s).trans (show (1 : ℝ) ≤ b + G N by linarith)) (SecondHead.New.linear ha (by norm_num : (0 : ℝ) < 4) (gap θ) (gap_le θ) (off_key θ))
    (fun R hR => by have := SecondHead.learned_le ha (by norm_num : (0 : ℝ) < 4) (gap θ) (gap_le θ) (off_key θ) zero_le_one keyL R; rw [hR] at this; exact this) x₀ π
end Two

/-! ### 4. In `InNats` the number of worlds comes back through `b` -/

/-- `Names` for all worlds of `against_bayes` at once: a claim whose mean target differs from world to world forces `p i + b ≥ 8 B² log (number of worlds)`.
So for a prior that is nearly sure of claim `i`, `p i` near nothing, `b` pays for the worlds the prior has ruled out. -/
theorem names_price {X A ι κ Θ : Type*} [Fintype κ] [Fintype Θ] [Nonempty Θ] {c : Claims X A ι κ} {T : Θ → ι → κ} {p : ι → ℝ} {r : κ → ℝ} {B b : ℝ} (hB : 0 < B)
    (hn : ∀ θ, InNats.Names c (T θ) p r b) (hrk : ∑ k, Real.exp (-r k / (8 * B ^ 2)) ≤ 1) (i : ι) (hT : Function.Injective fun θ => T θ i) :
    8 * B ^ 2 * Real.log (Fintype.card Θ) ≤ p i + b := by
  classical
  have h1 : ∑ θ, Real.exp (-r (T θ i) / (8 * B ^ 2)) ≤ 1 := by
    refine le_trans ?_ hrk
    rw [← sum_image (s := univ) (g := fun θ => T θ i) (f := fun k => Real.exp (-r k / (8 * B ^ 2))) fun x _ y _ h => hT h]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => (Real.exp_pos _).le
  have hB' : 0 < 8 * B ^ 2 := by positivity
  have h2 : ∑ _θ : Θ, Real.exp (-(p i + b) / (8 * B ^ 2)) ≤ 1 := (sum_le_sum fun θ _ => Real.exp_le_exp.2 (by
    have := (hn θ).mean i
    exact div_le_div_of_nonneg_right (by linarith) hB'.le)).trans h1
  rw [sum_const, card_univ, nsmul_eq_mul] at h2
  have hc : (0 : ℝ) < Fintype.card Θ := Nat.cast_pos.2 Fintype.card_pos
  have h3 := Real.log_nonpos (by positivity) h2
  rw [Real.log_mul hc.ne' (Real.exp_pos _).ne', Real.log_exp, neg_div] at h3
  have h4 : Real.log (Fintype.card Θ) ≤ (p i + b) / (8 * B ^ 2) := by linarith
  rw [le_div_iff₀ hB'] at h4; linarith

end Checks
end UntilWrong
end Bamdp

#print axioms Bamdp.UntilWrong.Checks.Doors.loses_by_rank
#print axioms Bamdp.UntilWrong.Checks.Doors.any_prior_lost
#print axioms Bamdp.UntilWrong.Checks.Doors.any_prior_lost_lots
#print axioms Bamdp.UntilWrong.Checks.Doors.any_prior_met
#print axioms Bamdp.UntilWrong.Checks.Doors.worst_world
#print axioms Bamdp.UntilWrong.Checks.one_life_tight
#print axioms Bamdp.UntilWrong.Checks.exists_hopeful
#print axioms Bamdp.UntilWrong.Checks.Doors.as_it_stands
#print axioms Bamdp.UntilWrong.Checks.Doors.both_sides
#print axioms Bamdp.UntilWrong.Checks.Doors.M_is_D
#print axioms Bamdp.UntilWrong.Checks.Doors.likely_first
#print axioms Bamdp.UntilWrong.Checks.Doors.likely_first_as_it_stands
#print axioms Bamdp.UntilWrong.Checks.exists_ranked
#print axioms Bamdp.UntilWrong.Checks.Two.instance_kalman
#print axioms Bamdp.UntilWrong.Checks.names_price
