import BamdpSecondHead
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.LinearAlgebra.Dimension.Constructions

/-!
# One life without chance

A world without chance; the state may hold the whole past. The rule: live by the claim with the highest rate that has never been off, and take a new one at the first act that shows it wrong.

* `given_up_le`: each claim given up has shown a direction no act before it had, so at most `d` are, `d` the number of features claims are off by. The rule isn't told the features.
* `one_life`, `against_bayes`: the loss against any agent is at most `(d + 2) D + d M + N ε`, whatever the length of the life. `D`: the most a claim puts one state ahead of another. `M`: rate less pay of an act that shows the claim wrong.
* Against that stands `review/untilwrong`, `Doors.spread_per_feature_lost`: a world without chance where every agent, the Bayes-optimal one too, loses at least `D (d - 1) / 2` in the mean of an even prior.
  So for the worst prior the rule is within a factor of about 2 of the best there is, for large `d` and small `M / D`. That bound doesn't use the prior.
* `in_order`, `in_order_bayes`: claims tried in any order, by a prior or otherwise. The loss is at most `2 D + (D + M) E[claims before the truth, d at most] + N E[g]`,
  `g` how far the least hopeful claim before the truth falls short of its rate. Hope buys `g = 0`, likelihood buys a small count; a long life weighs `g` more.
  It is an upper bound: an agent whose one act tests many claims can do far better. But with `d` doors and any prior the order of falling chance has the least loss any agent can have, up to `2 D`:
  `review/untilwrong`, `Doors.likely_first`, `any_prior_lost`, `any_prior_met` (the reader's).

What it does not say. The truth is among the claims exactly and what claims are off by is exactly linear; a misfit needs `BamdpSecondHead`. Finding the most hopeful claim is left open (`ε`). `D` holds for all claims, so practice that pays late makes it large.
Not new in kind: optimistic constraint propagation (Wen and Van Roy 2013) has the count of dimensions, for episodes.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace NoChance
open UntilWrong (Step tot tot_nil tot_cons)
open SecondHead (Claims)

variable {X A ι : Type*}

/-- A world without chance. The state may hold the whole past. -/
structure Body (X A : Type*) where
  pay : X → A → ℝ
  next : X → A → X

def Body.step (w : Body X A) (x : X) (a : A) : Step X A := ⟨x, a, w.pay x a, w.next x a⟩

section Rule
variable (c : Claims X A ι)

/-- What claim `i` was off by at an act, read off the record. -/
def err (i : ι) (s : Step X A) : ℝ := c.q i s.x s.a - c.target i s

/-- Never off so far. -/
def Holds (i : ι) (R : List (Step X A)) : Prop := ∀ s ∈ R, err c i s = 0

variable (pick : List (Step X A) → ι)

open Classical in
/-- The claim lived by, and how often one was given up: keep it until an act shows it wrong. -/
noncomputable def cur : List (Step X A) → ι × ℕ
  | [] => (pick [], 0)
  | s :: R => if err c (cur R).1 s = 0 then cur R else (pick (s :: R), (cur R).2 + 1)

noncomputable def rule (R : List (Step X A)) (x : X) : A := c.act (cur c pick R).1 x
end Rule

/-- The record of `n` acts under `π` from `x₀`, and where they lead. -/
def Body.life (w : Body X A) (π : List (Step X A) → X → A) (x₀ : X) : ℕ → List (Step X A) × X
  | 0 => ([], x₀)
  | n + 1 => let z := w.life π x₀ n; (w.step z.2 (π z.1 z.2) :: z.1, w.next z.2 (π z.1 z.2))

/-- What `n` acts pay. -/
def Body.earns (w : Body X A) (π : List (Step X A) → X → A) (x₀ : X) (n : ℕ) : ℝ := tot Step.r (w.life π x₀ n).1

section Life
variable {w : Body X A} {c : Claims X A ι} {pick : List (Step X A) → ι} {k : Type*} [Fintype k] {f : X → A → k → ℝ} {V : ι → k → ℝ} {D M ε : ℝ}

/-- Claim `i` solves its equation in this world. -/
def True' (w : Body X A) (c : Claims X A ι) (i : ι) : Prop := ∀ x a, c.q i x a = w.pay x a - c.rate i + c.v i (w.next x a)

lemma life_made (π) (x₀ : X) : ∀ n, ∀ s ∈ (w.life π x₀ n).1, s = w.step s.x s.a
  | 0, s, h => by simp [Body.life] at h
  | n + 1, s, h => by
    simp only [Body.life, List.mem_cons] at h
    rcases h with rfl | h
    · rfl
    · exact life_made π x₀ n s h

lemma true_holds {i : ι} (h : True' w c i) {R : List (Step X A)} (hR : ∀ s ∈ R, s = w.step s.x s.a) : Holds c i R := fun s hs => by
  have e := hR s hs
  have h1 := h s.x s.a
  have h2 : c.target i s = w.pay s.x s.a - c.rate i + c.v i (w.next s.x s.a) := by rw [e]; rfl
  rw [err, h1, h2, sub_self]

/-- The claim lived by has never been off, and promises no less than the truth. -/
lemma cur_spec {i₀ : ι} (hp : ∀ R, Holds c i₀ R → Holds c (pick R) R ∧ c.rate i₀ ≤ c.rate (pick R) + ε) : ∀ R, Holds c i₀ R →
    Holds c (cur c pick R).1 R ∧ c.rate i₀ ≤ c.rate (cur c pick R).1 + ε
  | [], h => hp [] h
  | s :: R, h => by
    have ih := cur_spec hp R fun t ht => h t (List.mem_cons_of_mem _ ht)
    unfold cur
    split_ifs with he
    · refine ⟨fun t ht => ?_, ih.2⟩
      rcases List.mem_cons.1 ht with rfl | ht
      · exact he
      · exact ih.1 t ht
    · exact hp _ h

/-- The directions a record has shown. -/
def shown (f : X → A → k → ℝ) (R : List (Step X A)) : Submodule ℝ (k → ℝ) := Submodule.span ℝ {u | ∃ s ∈ R, u = f s.x s.a}

/-- **Each claim given up has shown a direction that no act before it had.** -/
lemma given_up_le (hf : ∀ i s, (∃ x a, s = w.step x a) → err c i s = ∑ j, f s.x s.a j * V i j) {i₀ : ι} (hp : ∀ R, Holds c i₀ R → Holds c (pick R) R ∧ c.rate i₀ ≤ c.rate (pick R) + ε) :
    ∀ R, (∀ s ∈ R, s = w.step s.x s.a) → Holds c i₀ R → (cur c pick R).2 ≤ Module.finrank ℝ (shown f R)
  | [], _, _ => Nat.zero_le _
  | s :: R, hR, h => by
    have hR' : ∀ t ∈ R, t = w.step t.x t.a := fun t ht => hR t (List.mem_cons_of_mem _ ht)
    have h' : Holds c i₀ R := fun t ht => h t (List.mem_cons_of_mem _ ht)
    have ih := given_up_le hf hp R hR' h'
    have hle : shown f R ≤ shown f (s :: R) := Submodule.span_mono fun u ⟨t, ht, hu⟩ => ⟨t, List.mem_cons_of_mem _ ht, hu⟩
    unfold cur
    split_ifs with he
    · exact ih.trans (Submodule.finrank_mono hle)
    · refine Nat.succ_le_of_lt (lt_of_le_of_lt ih (Submodule.finrank_lt_finrank_of_lt (lt_of_le_of_ne hle fun heq => he ?_)))
      -- what has been shown is blind to the claim, the new act is not
      let φ : (k → ℝ) →ₗ[ℝ] ℝ := { toFun := fun u => ∑ j, u j * V (cur c pick R).1 j, map_add' := fun u v => by simp [add_mul, sum_add_distrib], map_smul' := fun m u => by simp [mul_assoc, mul_sum] }
      have hker : shown f R ≤ LinearMap.ker φ := Submodule.span_le.2 fun u ⟨t, ht, hu⟩ => by
        have h1 := (cur_spec hp R h').1 t ht
        rw [hf _ t ⟨_, _, hR' t ht⟩] at h1
        rw [hu]; exact h1
      have hmem : f s.x s.a ∈ shown f R := heq ▸ Submodule.subset_span ⟨s, List.mem_cons_self, rfl⟩
      rw [hf _ s ⟨_, _, hR s List.mem_cons_self⟩]
      exact hker hmem

lemma given_up_le' (hf : ∀ i s, (∃ x a, s = w.step x a) → err c i s = ∑ j, f s.x s.a j * V i j) {i₀ : ι} (hp : ∀ R, Holds c i₀ R → Holds c (pick R) R ∧ c.rate i₀ ≤ c.rate (pick R) + ε)
    {R : List (Step X A)} (hR : ∀ s ∈ R, s = w.step s.x s.a) (h : Holds c i₀ R) : (cur c pick R).2 ≤ Fintype.card k :=
  (given_up_le hf hp R hR h).trans ((Submodule.finrank_le _).trans (by simp))

lemma short (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ i x a, err c i (w.step x a) ≠ 0 → c.rate i - w.pay x a ≤ M) 
    {i₀ : ι} (hp : ∀ R, Holds c i₀ R → Holds c (pick R) R ∧ c.rate i₀ ≤ c.rate (pick R) + ε) (h0 : True' w c i₀) (x₀ : X) : ∀ n, ∃ y, n * c.rate i₀ - w.earns (rule c pick) x₀ n ≤
      n * ε + c.v (cur c pick (w.life (rule c pick) x₀ n).1).1 (w.life (rule c pick) x₀ n).2 - c.v (cur c pick (w.life (rule c pick) x₀ n).1).1 y + (D + M) * (cur c pick (w.life (rule c pick) x₀ n).1).2
  | 0 => ⟨x₀, by simp [Body.earns, Body.life, cur]⟩
  | n + 1 => by
    obtain ⟨y, hy⟩ := short hD hM hp h0 x₀ n
    have hh := true_holds h0 (life_made (w := w) (rule c pick) x₀ n)
    have hg := (cur_spec hp _ hh).2
    simp only [Body.earns, Body.life, tot_cons] at hy ⊢
    set z := w.life (rule c pick) x₀ n
    set i := (cur c pick z.1).1 with hi
    set a := rule c pick z.1 z.2 with ha
    have hv : c.q i z.2 a = c.v i z.2 := rfl
    have hr : (w.step z.2 a).r = w.pay z.2 a := rfl
    rw [hr]
    by_cases he : err c i (w.step z.2 a) = 0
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

lemma no_more {i₀ : ι} (h0 : True' w c i₀) (π : List (Step X A) → X → A) (x₀ : X) : ∀ n, w.earns π x₀ n + c.v i₀ (w.life π x₀ n).2 ≤ n * c.rate i₀ + c.v i₀ x₀
  | 0 => by simp [Body.earns, Body.life]
  | n + 1 => by
    have ih := no_more h0 π x₀ n
    simp only [Body.earns, Body.life, tot_cons] at ih ⊢
    set z := w.life π x₀ n
    have h1 := h0 z.2 (π z.1 z.2)
    have h2 := c.top i₀ z.2 (π z.1 z.2)
    have hr : (w.step z.2 (π z.1 z.2)).r = w.pay z.2 (π z.1 z.2) := rfl
    rw [hr]; unfold Claims.v at *; push_cast; linarith

/-- **One life without chance.** Live by the most hopeful claim that was never off, until it is. The loss against any agent, told the world or not, is at most `d + 2` spreads, however long the life. -/
theorem one_life (hf : ∀ i s, (∃ x a, s = w.step x a) → err c i s = ∑ j, f s.x s.a j * V i j) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM0 : 0 ≤ M) (hM : ∀ i x a, err c i (w.step x a) ≠ 0 → c.rate i - w.pay x a ≤ M)
    (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ c.rate j ≤ c.rate (pick R) + ε) {i₀ : ι} (h0 : True' w c i₀) (x₀ : X) (π : List (Step X A) → X → A) (N : ℕ) :
    w.earns π x₀ N - w.earns (rule c pick) x₀ N ≤ (Fintype.card k + 2) * D + Fintype.card k * M + N * ε := by
  obtain ⟨y, hy⟩ := short hD hM (fun R => hp R i₀) h0 x₀ N
  have h1 := no_more h0 π x₀ N
  have hm := life_made (w := w) (rule c pick) x₀ N
  have h2 : ((cur c pick (w.life (rule c pick) x₀ N).1).2 : ℝ) ≤ Fintype.card k := Nat.cast_le.2 (given_up_le' hf (fun R => hp R i₀) hm (true_holds h0 hm))
  have h3 := hD i₀ x₀ (w.life π x₀ N).2
  have h4 := hD (cur c pick (w.life (rule c pick) x₀ N).1).1 (w.life (rule c pick) x₀ N).2 y
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have h5 := mul_le_mul_of_nonneg_left h2 (add_nonneg hD0 hM0)
  linarith

/-- The same against the Bayes-optimal agent of any prior: the rule isn't told the world, the prior or the features. -/
theorem against_bayes {Θ : Type*} [Fintype Θ] {w : Θ → Body X A} {f : Θ → X → A → k → ℝ} {V : Θ → ι → k → ℝ} (hf : ∀ θ i s, (∃ x a, s = (w θ).step x a) → err c i s = ∑ j, f θ s.x s.a j * V θ i j)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM0 : 0 ≤ M) (hM : ∀ θ i x a, err c i ((w θ).step x a) ≠ 0 → c.rate i - (w θ).pay x a ≤ M)
    (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ c.rate j ≤ c.rate (pick R) + ε) {i₀ : Θ → ι} (h0 : ∀ θ, True' (w θ) c (i₀ θ)) (ρ : Θ → ℝ) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1)
    (x₀ : X) (π : List (Step X A) → X → A) (N : ℕ) :
    ∑ θ, ρ θ * (w θ).earns π x₀ N - ∑ θ, ρ θ * (w θ).earns (rule c pick) x₀ N ≤ (Fintype.card k + 2) * D + Fintype.card k * M + N * ε := by
  rw [← sum_sub_distrib]
  refine (sum_le_sum fun θ _ => ?_).trans (by rw [← sum_mul, hρ1, one_mul])
  rw [← mul_sub]
  exact mul_le_mul_of_nonneg_left (one_life (hf θ) hD hM0 (hM θ) hp (h0 θ) x₀ π N) (hρ θ)
/-! ### A prior that knows something -/

/-- The claims given up are all different, all shown wrong, and each was taken while the truth could have been. -/
lemma given_up_set [DecidableEq ι] (before : ι → ι → Prop) (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ (pick R = j ∨ before (pick R) j)) {i₀ : ι} : ∀ R, Holds c i₀ R →
    Holds c (cur c pick R).1 R ∧ ((cur c pick R).1 = i₀ ∨ before (cur c pick R).1 i₀) ∧ ∃ S : Finset ι, #S = (cur c pick R).2 ∧ ∀ i ∈ S, before i i₀ ∧ ¬ Holds c i R
  | [], h => ⟨(hp [] i₀ h).1, (hp [] i₀ h).2, ∅, by simp [cur], by simp⟩
  | s :: R, h => by
    have h' : Holds c i₀ R := fun t ht => h t (List.mem_cons_of_mem _ ht)
    obtain ⟨h1, h2, S, hS, hw⟩ := given_up_set before hp R h'
    have old : ∀ i, ¬ Holds c i R → ¬ Holds c i (s :: R) := fun i hi hc => hi fun t ht => hc t (List.mem_cons_of_mem _ ht)
    unfold cur
    split_ifs with he
    · refine ⟨fun t ht => ?_, h2, S, hS, fun i hi => ⟨(hw i hi).1, old i (hw i hi).2⟩⟩
      rcases List.mem_cons.1 ht with rfl | ht
      · exact he
      · exact h1 t ht
    · have hn : (cur c pick R).1 ∉ S := fun hi => (hw _ hi).2 h1
      have hb : before (cur c pick R).1 i₀ := h2.resolve_left fun e => he (by rw [e]; exact h s List.mem_cons_self)
      refine ⟨(hp _ i₀ h).1, (hp _ i₀ h).2, insert (cur c pick R).1 S, by rw [card_insert_of_notMem hn, hS], fun i hi => ?_⟩
      rcases mem_insert.1 hi with rfl | hi
      · exact ⟨hb, fun hc => he (hc s List.mem_cons_self)⟩
      · exact ⟨(hw i hi).1, old i (hw i hi).2⟩

/-- **Claims tried in any order.** The loss counts only the claims that come before the truth, never more than `d` of them, and `g`: how far the least hopeful of those falls short of the truth's rate, over the whole life.
The most hopeful first makes `g` nought. The likely first makes the count small. A prior can weigh the one against the other. -/
theorem in_order [Fintype ι] (before : ι → ι → Prop) [∀ j, DecidablePred fun i => before i j] (hf : ∀ i s, (∃ x a, s = w.step x a) → err c i s = ∑ j, f s.x s.a j * V i j)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM0 : 0 ≤ M) (hM : ∀ i x a, err c i (w.step x a) ≠ 0 → c.rate i - w.pay x a ≤ M) {i₀ : ι} {g : ℝ} (hg0 : 0 ≤ g) (hg : ∀ i, before i i₀ → c.rate i₀ ≤ c.rate i + g)
    (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ (pick R = j ∨ before (pick R) j)) (h0 : True' w c i₀) (x₀ : X) (π : List (Step X A) → X → A) (N : ℕ) :
    w.earns π x₀ N - w.earns (rule c pick) x₀ N ≤ 2 * D + (D + M) * min (Fintype.card k) #{i | before i i₀} + N * g := by
  classical
  have hp' : ∀ R, Holds c i₀ R → Holds c (pick R) R ∧ c.rate i₀ ≤ c.rate (pick R) + g := fun R h => ⟨(hp R i₀ h).1, by
    rcases (hp R i₀ h).2 with e | e
    · rw [e]; linarith
    · exact hg _ e⟩
  obtain ⟨y, hy⟩ := short hD hM hp' h0 x₀ N
  have h1 := no_more h0 π x₀ N
  have hm := life_made (w := w) (rule c pick) x₀ N
  have hh := true_holds h0 hm
  obtain ⟨-, -, S, hS, hw⟩ := given_up_set before hp _ hh
  have ha : (cur c pick (w.life (rule c pick) x₀ N).1).2 ≤ #{i | before i i₀} := hS ▸ card_le_card fun i hi => by simpa using (hw i hi).1
  have h2 : ((cur c pick (w.life (rule c pick) x₀ N).1).2 : ℝ) ≤ (min (Fintype.card k) #{i | before i i₀} : ℕ) := Nat.cast_le.2 (le_min (given_up_le' hf hp' hm hh) ha)
  have h3 := hD i₀ x₀ (w.life π x₀ N).2
  have h4 := hD (cur c pick (w.life (rule c pick) x₀ N).1).1 (w.life (rule c pick) x₀ N).2 y
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have h5 := mul_le_mul_of_nonneg_left h2 (add_nonneg hD0 hM0)
  push_cast at h5 ⊢
  linarith

/-- In the mean over a prior. -/
theorem in_order_bayes [Fintype ι] {Θ : Type*} [Fintype Θ] {w : Θ → Body X A} {f : Θ → X → A → k → ℝ} {V : Θ → ι → k → ℝ} (before : ι → ι → Prop) [∀ j, DecidablePred fun i => before i j]
    (hf : ∀ θ i s, (∃ x a, s = (w θ).step x a) → err c i s = ∑ j, f θ s.x s.a j * V θ i j) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM0 : 0 ≤ M) (hM : ∀ θ i x a, err c i ((w θ).step x a) ≠ 0 → c.rate i - (w θ).pay x a ≤ M)
    {i₀ : Θ → ι} {g : Θ → ℝ} (hg0 : ∀ θ, 0 ≤ g θ) (hg : ∀ θ i, before i (i₀ θ) → c.rate (i₀ θ) ≤ c.rate i + g θ)
    (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ (pick R = j ∨ before (pick R) j)) (h0 : ∀ θ, True' (w θ) c (i₀ θ))
    (ρ : Θ → ℝ) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (x₀ : X) (π : List (Step X A) → X → A) (N : ℕ) :
    ∑ θ, ρ θ * (w θ).earns π x₀ N - ∑ θ, ρ θ * (w θ).earns (rule c pick) x₀ N ≤
      2 * D + (D + M) * ∑ θ, ρ θ * min (Fintype.card k : ℝ) #{i | before i (i₀ θ)} + N * ∑ θ, ρ θ * g θ := by
  rw [← sum_sub_distrib]
  have h := sum_le_sum fun θ (_ : θ ∈ univ) => mul_le_mul_of_nonneg_left (in_order before (hf θ) hD hM0 (hM θ) (hg0 θ) (hg θ) hp (h0 θ) x₀ π N) (hρ θ)
  simp only [mul_sub] at h
  refine h.trans (le_of_eq ?_)
  have e : ∀ θ, ρ θ * (2 * D + (D + M) * ((min (Fintype.card k) #{i | before i (i₀ θ)} : ℕ) : ℝ) + N * g θ) =
      ρ θ * (2 * D) + (D + M) * (ρ θ * min (Fintype.card k : ℝ) #{i | before i (i₀ θ)}) + N * (ρ θ * g θ) := fun θ => by push_cast; ring
  push_cast at e ⊢
  rw [sum_congr rfl fun θ _ => e θ, sum_add_distrib, sum_add_distrib, ← sum_mul, hρ1, one_mul, ← mul_sum, ← mul_sum]
end Life

end NoChance
end Bamdp

#print axioms Bamdp.NoChance.one_life
#print axioms Bamdp.NoChance.against_bayes
#print axioms Bamdp.NoChance.in_order_bayes
