import BamdpNoChance

/-!
# How far the likely claim first is from Bayes-optimal

Worlds without chance (`NoChance.Body`), one claim to a world, a prior `ρ` that may say a lot. `NoChance.in_order_bayes` caps what the rule loses by the claims likelier than the true one. Here is what every agent must lose.

* `Dear`: settling a world has a price. Of the worlds that have looked the same so far, within `L` acts some are settled; at most `r` of them get off free, all others give away `lam` for each one settled. An act may tell a lot if it costs a lot. `dear_of_few`: at most `m` settled at a time and `C` for the rest is `r = m`, `lam = C / m`.
* `everyone_loses`: then any agent, the Bayes-optimal one and those that draw lots too, loses at least `lam (E[rank] - (r - 1)) - D` in the mean, rank `0, 1, …` by falling chance.
* `near_bayes`: so the rule in that order loses at most `(D + M) / lam` times (what any agent loses, plus `D`), plus `2 D + (D + M) (r - 1) + N E[g]`. No features asked for.
* `ways_spent`: with no bound on how much an act tells, only on the ways `b` it can come out, still `C E[⌊log_b (rank + 1)⌋]` is given away.
* `ask_near_bayes`: doors with any questions beside them, each answered alike in all but `m` worlds, for `C`: factor `D / lam`, `lam = min D (C / m)`. `blocks_near_bayes`: blocks of `m` doors, factor `m D / C`. `doors_near_bayes`: nothing to ask, factor 1 and `3 D`.
* `price_needed`: **without the price it is false.** One question that tells all: who asks loses `C`, who lives by claims `D E[rank] - D`, in any order. So the factor can't be the logarithm: that bounds what must be lost, not what the rule does.

What it does not say. **`N E[g]` stays**: `g` is how far a likelier claim's rate falls short of the true one's. If rates differ, the likely claim first may live by a poor claim for good, and nothing here is near Bayes. The truth is among the claims, each world has a claim of its own, and there is no chance. `Dear` is a property of the worlds to be shown for each family; where many can be told apart for little, it holds only with a small `lam`. Constants are not the best: the doors alone are exact up to `2 D` (`review/untilwrong`). `N` must be at least `L` times the number of worlds.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace NoChance
open UntilWrong (Step tot tot_nil tot_cons)
open SecondHead (Claims)

variable {X A Θ : Type*} [Fintype Θ]

/-! ### What an act costs in a world -/

/-- What act `a` gives away for good in world `θ`. Nought is right. -/
def gap (c : Claims X A Θ) (θ : Θ) (x : X) (a : A) : ℝ := c.v θ x - c.q θ x a

/-- What `n` acts gave away. -/
def spent (w : Θ → Body X A) (c : Claims X A Θ) (θ : Θ) (π : List (Step X A) → X → A) (x₀ : X) (n : ℕ) : ℝ := tot (fun s => gap c θ s.x s.a) ((w θ).life π x₀ n).1

/-- Knowing the world. -/
def told (c : Claims X A Θ) (θ : Θ) : List (Step X A) → X → A := fun _ => c.act θ

/-- Short of being told. -/
def loss (w : Θ → Body X A) (c : Claims X A Θ) (π : List (Step X A) → X → A) (x₀ : X) (N : ℕ) (θ : Θ) : ℝ := (w θ).earns (told c θ) x₀ N - (w θ).earns π x₀ N

variable {w : Θ → Body X A} {c : Claims X A Θ} {π : List (Step X A) → X → A} {x₀ : X} {D M lam C : ℝ} {L r b : ℕ}

lemma gap_nonneg (θ : Θ) (x : X) (a : A) : 0 ≤ gap c θ x a := sub_nonneg.2 (c.top θ x a)

lemma spent_succ (θ : Θ) (n : ℕ) : spent w c θ π x₀ (n + 1) = gap c θ ((w θ).life π x₀ n).2 (π ((w θ).life π x₀ n).1 ((w θ).life π x₀ n).2) + spent w c θ π x₀ n := by
  simp only [spent, Body.life, tot_cons, Body.step]

lemma spent_mono (θ : Θ) : Monotone (spent w c θ π x₀) := monotone_nat_of_le_succ fun n => by rw [spent_succ]; linarith [gap_nonneg (c := c) θ ((w θ).life π x₀ n).2 (π ((w θ).life π x₀ n).1 ((w θ).life π x₀ n).2)]

lemma earns_eq {θ : Θ} (h : True' (w θ) c θ) (π : List (Step X A) → X → A) (x₀ : X) : ∀ n, (w θ).earns π x₀ n + c.v θ ((w θ).life π x₀ n).2 + spent w c θ π x₀ n = n * c.rate θ + c.v θ x₀
  | 0 => by simp [Body.earns, Body.life, spent]
  | n + 1 => by
    have ih := earns_eq h π x₀ n
    rw [spent_succ]
    simp only [Body.earns, Body.life, tot_cons, Body.step, gap] at ih ⊢
    rw [h]; push_cast; linarith

lemma told_spent (θ : Θ) : ∀ n, spent w c θ (told c θ) x₀ n = 0
  | 0 => by simp [spent, Body.life]
  | n + 1 => by rw [spent_succ, told_spent θ n]; simp [gap, told, Claims.v]

/-- What is given away is lost, but for one spread at the end. -/
lemma loss_ge {θ : Θ} (h : True' (w θ) c θ) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (N : ℕ) : spent w c θ π x₀ N - D ≤ loss w c π x₀ N θ := by
  have h1 := earns_eq h π x₀ N
  have h2 := earns_eq h (told c θ) x₀ N
  rw [told_spent] at h2
  rw [loss]; linarith [hD θ ((w θ).life (told c θ) x₀ N).2 ((w θ).life π x₀ N).2]

/-! ### Ranks by falling chance -/

/-- Worlds by falling chance. -/
def Falling (ρ : Θ → ℝ) (e : Θ ≃ Fin (Fintype.card Θ)) : Prop := ∀ i j, e i ≤ e j → ρ j ≤ ρ i

/-- No set of as few worlds is likelier than the first ones. -/
lemma first_most {ρ : Θ → ℝ} {e : Θ ≃ Fin (Fintype.card Θ)} (hρ : ∀ θ, 0 ≤ ρ θ) (he : Falling ρ e) {S : Finset Θ} {k : ℕ} (hS : #S ≤ k) : ∑ θ ∈ S, ρ θ ≤ ∑ θ with (e θ : ℕ) < k, ρ θ := by
  classical
  by_cases hk : k < Fintype.card Θ
  · set T : Finset Θ := univ.filter fun θ => (e θ : ℕ) < k with hT
    have cT : #T = k := by
      have : T.map e.toEmbedding = Iio (⟨k, hk⟩ : Fin (Fintype.card Θ)) := by
        ext j; simp only [mem_map_equiv, hT, mem_filter, mem_univ, true_and, Equiv.apply_symm_apply, mem_Iio, Fin.lt_def]
      rw [← card_map e.toEmbedding, this, Fin.card_Iio]
    set τ := ρ (e.symm ⟨k, hk⟩)
    have h1 : ∑ θ ∈ S \ T, ρ θ ≤ #(S \ T) * τ := by
      rw [← nsmul_eq_mul]; refine sum_le_card_nsmul _ _ _ fun θ hθ => he _ _ ?_
      have : ¬ (e θ : ℕ) < k := fun h => (mem_sdiff.1 hθ).2 (by simp [hT, h])
      rw [Equiv.apply_symm_apply, Fin.le_def]; exact not_lt.1 this
    have h2 : #(T \ S) * τ ≤ ∑ θ ∈ T \ S, ρ θ := by
      rw [← nsmul_eq_mul]; refine card_nsmul_le_sum _ _ _ fun θ hθ => he _ _ ?_
      have : (e θ : ℕ) < k := by have := (mem_sdiff.1 hθ).1; simpa [hT] using this
      rw [Equiv.apply_symm_apply, Fin.le_def]; exact this.le
    have h3 : (#(S \ T) : ℝ) ≤ #(T \ S) := by
      have a1 := card_sdiff_add_card_inter S T
      have a2 := card_sdiff_add_card_inter T S
      rw [inter_comm] at a2
      exact_mod_cast (by omega : #(S \ T) ≤ #(T \ S))
    have h4 := mul_le_mul_of_nonneg_right h3 (hρ (e.symm ⟨k, hk⟩))
    have a3 := sum_inter_add_sum_sdiff S T ρ
    have a4 := sum_inter_add_sum_sdiff T S ρ
    rw [inter_comm] at a4
    linarith
  · refine sum_le_sum_of_subset_of_nonneg (fun θ _ => ?_) fun θ _ _ => hρ θ
    simp only [mem_filter, mem_univ, true_and]; exact lt_of_lt_of_le (e θ).2 (not_lt.1 hk)

/-- If at most `B n` worlds get by with less than `n`, whichever they are, the mean is no less than if the likeliest did. -/
lemma falling_least {ρ : Θ → ℝ} {e : Θ ≃ Fin (Fintype.card Θ)} (hρ : ∀ θ, 0 ≤ ρ θ) (he : Falling ρ e) {W h : Θ → ℕ} {B : ℕ → ℕ} (hB : ∀ n, #{θ | W θ < n} ≤ B n)
    (hh : ∀ θ n, n < h θ → B (n + 1) ≤ e θ) : ∑ θ, ρ θ * h θ ≤ ∑ θ, ρ θ * W θ := by
  classical
  set K := ∑ θ, h θ
  have lay : ∀ θ, (h θ : ℝ) = ∑ n ∈ range K, if n < h θ then (1 : ℝ) else 0 := fun θ => by
    have hK : h θ ≤ K := single_le_sum (f := h) (fun _ _ => Nat.zero_le _) (mem_univ θ)
    rw [sum_boole]; congr 1
    rw [show (range K).filter (fun n => n < h θ) = range (h θ) by ext n; simp only [mem_filter, mem_range]; omega, card_range]
  have low : ∀ θ, ∑ n ∈ range K, (if n < W θ then (1 : ℝ) else 0) ≤ W θ := fun θ => by
    rw [sum_boole]
    exact_mod_cast (card_le_card (fun n hn => by simpa using (mem_filter.1 hn).2 : (range K).filter (fun n => n < W θ) ⊆ range (W θ))).trans_eq (card_range _)
  refine le_trans ?_ (sum_le_sum fun θ _ => mul_le_mul_of_nonneg_left (low θ) (hρ θ))
  simp only [lay, mul_sum]
  rw [sum_comm, sum_comm (s := univ (α := Θ))]
  refine sum_le_sum fun n _ => ?_
  have h1 := first_most hρ he (hB (n + 1))
  have s1 := sum_filter_add_sum_filter_not univ (fun θ => W θ < n + 1) ρ
  have s2 := sum_filter_add_sum_filter_not univ (fun θ => (e θ : ℕ) < B (n + 1)) ρ
  simp only [mul_ite, mul_one, mul_zero, ← sum_filter]
  have h2 : ∑ θ with n < h θ, ρ θ ≤ ∑ θ with ¬ (e θ : ℕ) < B (n + 1), ρ θ :=
    sum_le_sum_of_subset_of_nonneg (fun θ hθ => by simp only [mem_filter, mem_univ, true_and] at hθ ⊢; exact not_lt.2 (hh θ n hθ)) fun θ _ _ => hρ θ
  have h3 : univ.filter (fun θ => ¬ W θ < n + 1) = univ.filter fun θ => n < W θ := by ext θ; simp only [mem_filter, mem_univ, true_and]; omega
  rw [h3] at s1; linarith

/-! ### A price for each world settled -/

/-- These worlds have looked the same for `n` acts. -/
def Same (w : Θ → Body X A) (π : List (Step X A) → X → A) (x₀ : X) (n : ℕ) (S : Finset Θ) : Prop := ∀ θ ∈ S, ∀ θ' ∈ S, (w θ).life π x₀ n = (w θ').life π x₀ n

/-- **Settling a world has a price.** Take worlds `S` that have looked the same so far. Within `L` acts some `Q` of them are settled, the rest still looking the same; at most `r` of these get off free, and everyone else gives away `lam` for each one settled.
So an act may settle many if it is worth it. -/
def Dear (w : Θ → Body X A) (c : Claims X A Θ) (x₀ : X) (L r : ℕ) (lam : ℝ) (π : List (Step X A) → X → A) : Prop :=
  ∀ n (S : Finset Θ), S.Nonempty → Same w π x₀ n S → ∃ l ≤ L, ∃ Q ⊆ S, Q.Nonempty ∧ (∀ θ ∈ S, θ ∉ Q → ∀ θ' ∈ S, θ' ∉ Q → (w θ).life π x₀ (n + l) = (w θ').life π x₀ (n + l)) ∧
    ∃ E ⊆ Q, #E ≤ r ∧ ∀ θ ∈ S, θ ∉ E → spent w c θ π x₀ n + lam * #Q ≤ spent w c θ π x₀ (n + l)

/-- In particular if at most `m` worlds are settled, some perhaps free, while all others give away `C`. -/
lemma dear_of_few {m : ℕ} (hm : 1 ≤ m) (hC : 0 ≤ C) (h : ∀ n (S : Finset Θ), S.Nonempty → Same w π x₀ n S → ∃ l ≤ L, ∃ Q ⊆ S, Q.Nonempty ∧ #Q ≤ m ∧
    (∀ θ ∈ S, θ ∉ Q → ∀ θ' ∈ S, θ' ∉ Q → (w θ).life π x₀ (n + l) = (w θ').life π x₀ (n + l)) ∧ ∀ θ ∈ S, θ ∉ Q → spent w c θ π x₀ n + C ≤ spent w c θ π x₀ (n + l)) : Dear w c x₀ L m (C / m) π := fun n S hS hsame => by
  obtain ⟨l, hl, Q, h1, h2, h3, h4, h5⟩ := h n S hS hsame
  refine ⟨l, hl, Q, h1, h2, h4, Q, Subset.rfl, h3, fun θ hθ hq => ?_⟩
  have hm0 : (0 : ℝ) < m := by exact_mod_cast hm
  have a1 : C / m * #Q ≤ C / m * m := mul_le_mul_of_nonneg_left (Nat.cast_le.2 h3) (div_nonneg hC hm0.le)
  rw [div_mul_cancel₀ _ hm0.ne'] at a1; linarith [h5 θ hθ hq]

/-- A numbering of a set with some of it first. -/
lemma number [DecidableEq Θ] {E Q : Finset Θ} (h : E ⊆ Q) : ∃ q : Θ → ℕ, Set.InjOn q Q ∧ (∀ θ ∈ Q, q θ < #Q) ∧ ∀ θ ∈ E, q θ < #E := by
  let f := E.equivFin
  let g := (Q \ E).equivFin
  have hc := card_sdiff_add_card_eq_card h
  refine ⟨fun θ => if h : θ ∈ E then f ⟨θ, h⟩ else if h : θ ∈ Q \ E then #E + g ⟨θ, h⟩ else 0, ?_, ?_, ?_⟩
  · intro x hx y hy hxy
    simp only at hxy
    by_cases h1 : x ∈ E <;> by_cases h2 : y ∈ E
    · rw [dite_eq_left h1, dite_eq_left h2] at hxy
      exact congrArg Subtype.val (f.injective (Fin.ext hxy))
    · have h2' : y ∈ Q \ E := mem_sdiff.2 ⟨hy, h2⟩
      rw [dite_eq_left h1, dite_eq_right h2, dite_eq_left h2'] at hxy
      have := (f ⟨x, h1⟩).2; omega
    · have h1' : x ∈ Q \ E := mem_sdiff.2 ⟨hx, h1⟩
      rw [dite_eq_left h2, dite_eq_right h1, dite_eq_left h1'] at hxy
      have := (f ⟨y, h2⟩).2; omega
    · have h1' : x ∈ Q \ E := mem_sdiff.2 ⟨hx, h1⟩
      have h2' : y ∈ Q \ E := mem_sdiff.2 ⟨hy, h2⟩
      rw [dite_eq_right h1, dite_eq_right h2, dite_eq_left h1', dite_eq_left h2'] at hxy
      exact congrArg Subtype.val (g.injective (Fin.ext (Nat.add_left_cancel hxy)))
  · intro θ hθ
    by_cases h1 : θ ∈ E
    · simp only [dite_eq_left h1]; have := (f ⟨θ, h1⟩).2; omega
    · have h1' : θ ∈ Q \ E := mem_sdiff.2 ⟨hθ, h1⟩
      simp only [dite_eq_right h1, dite_eq_left h1']; have := (g ⟨θ, h1'⟩).2; omega
  · intro θ hθ; simp only [dite_eq_left hθ]; exact (f ⟨θ, hθ⟩).2

/-- An agent ranks the worlds, whatever it does, and gives away the price for each world ranked before the true one, but for `r - 1`. -/
lemma lose_rank (hlam : 0 ≤ lam) (hr : 1 ≤ r) (h : Dear w c x₀ L r lam π) {N : ℕ} : ∀ (m : ℕ) (S : Finset Θ), #S = m → ∀ n, n + L * m ≤ N → Same w π x₀ n S →
    ∃ q : Θ → ℕ, Set.InjOn q S ∧ (∀ θ ∈ S, q θ < m) ∧ ∀ θ ∈ S, spent w c θ π x₀ n + lam * (q θ - (r - 1)) ≤ spent w c θ π x₀ N := by
  classical
  intro m
  induction m using Nat.strong_induction_on with
  | _ m ih =>
    intro S hS n hn hsame
    rcases S.eq_empty_or_nonempty with rfl | hne
    · exact ⟨fun _ => 0, by simp, by simp, by simp⟩
    obtain ⟨l, hl, Q, hQ, hQ0, hrest, E, hE, hEr, hpay⟩ := h n S hne hsame
    have hc := card_sdiff_add_card_eq_card hQ
    have hq0 : 1 ≤ #Q := hQ0.card_pos
    have hL : L * #(S \ Q) + L ≤ L * m := by rw [← mul_add_one]; exact Nat.mul_le_mul_left L (by omega)
    obtain ⟨q', j1, j2, j3⟩ := ih #(S \ Q) (by omega) (S \ Q) rfl (n + l) (by omega) fun θ hθ θ' hθ' => hrest θ (mem_sdiff.1 hθ).1 (mem_sdiff.1 hθ).2 θ' (mem_sdiff.1 hθ').1 (mem_sdiff.1 hθ').2
    obtain ⟨q, k1, k2, k3⟩ := number hE
    have hr' : (1 : ℝ) ≤ r := by exact_mod_cast hr
    have hN : n + l ≤ N := by omega
    refine ⟨fun θ => if θ ∈ Q then q θ else #Q + q' θ, ?_, ?_, ?_⟩
    · intro x hx y hy hxy
      simp only at hxy
      by_cases h1 : x ∈ Q <;> by_cases h2 : y ∈ Q
      · rw [ite_eq_left h1, ite_eq_left h2] at hxy; exact k1 h1 h2 hxy
      · rw [ite_eq_left h1, ite_eq_right h2] at hxy; have := k2 x h1; omega
      · rw [ite_eq_right h1, ite_eq_left h2] at hxy; have := k2 y h2; omega
      · rw [ite_eq_right h1, ite_eq_right h2] at hxy
        exact j1 (mem_coe.2 (mem_sdiff.2 ⟨hx, h1⟩)) (mem_coe.2 (mem_sdiff.2 ⟨hy, h2⟩)) (Nat.add_left_cancel hxy)
    · intro θ hθ
      by_cases h1 : θ ∈ Q
      · simp only [ite_eq_left h1]; have := k2 θ h1; omega
      · simp only [ite_eq_right h1]; have := j2 θ (mem_sdiff.2 ⟨hθ, h1⟩); omega
    · intro θ hθ
      by_cases h1 : θ ∈ E
      · simp only [ite_eq_left (hE h1)]
        have a1 : (q θ : ℝ) + 1 ≤ r := by exact_mod_cast (k3 θ h1).trans_le hEr
        have a2 := spent_mono (w := w) (c := c) (π := π) (x₀ := x₀) θ (by omega : n ≤ N)
        have a3 := mul_nonneg hlam (by linarith : (0 : ℝ) ≤ r - 1 - q θ)
        linarith
      · have a1 := hpay θ hθ h1
        by_cases h2 : θ ∈ Q
        · simp only [ite_eq_left h2]
          have a2 := spent_mono (w := w) (c := c) (π := π) (x₀ := x₀) θ hN
          have a3 : (q θ : ℝ) ≤ #Q := by exact_mod_cast (k2 θ h2).le
          have a4 := mul_le_mul_of_nonneg_left (by linarith : (q θ : ℝ) - (r - 1) ≤ #Q) hlam
          linarith
        · simp only [ite_eq_right h2]
          have a2 := j3 θ (mem_sdiff.2 ⟨hθ, h2⟩)
          push_cast; linarith

/-- **What this agent gives away in the mean**: the price for each likelier world. -/
theorem dear_spent (hlam : 0 ≤ lam) (hr : 1 ≤ r) (h : Dear w c x₀ L r lam π) {N : ℕ} (hN : L * Fintype.card Θ ≤ N) {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {e : Θ ≃ Fin (Fintype.card Θ)} (he : Falling ρ e) :
    lam * (∑ θ, ρ θ * (e θ : ℕ) - (r - 1)) ≤ ∑ θ, ρ θ * spent w c θ π x₀ N := by
  classical
  obtain ⟨q, h1, -, h3⟩ := lose_rank hlam hr h (N := N) _ univ card_univ 0 (by omega) fun _ _ _ _ => rfl
  have hB : ∀ n, #{θ | q θ < n} ≤ n := fun n => by
    refine (card_le_card_of_injOn q (t := range n) (fun θ hθ => ?_) fun x _ y _ hxy => h1 (by simp) (by simp) hxy).trans_eq (card_range n)
    simpa using hθ
  have h4 := falling_least hρ he (h := fun θ => (e θ : ℕ)) (B := id) hB fun θ n hn => hn
  have h5 := sum_le_sum fun θ (_ : θ ∈ univ) => mul_le_mul_of_nonneg_left (h3 θ (mem_univ θ)) (hρ θ)
  have h6 : ∑ θ, ρ θ * (spent w c θ π x₀ 0 + lam * (q θ - (r - 1))) = lam * (∑ θ, ρ θ * (q θ : ℝ) - (r - 1)) := by
    have : ∀ θ, ρ θ * (spent w c θ π x₀ 0 + lam * (q θ - (r - 1))) = lam * (ρ θ * q θ) - lam * (r - 1) * ρ θ := fun θ => by simp [spent, Body.life]; ring
    rw [sum_congr rfl fun θ _ => this θ, sum_sub_distrib, ← mul_sum, ← mul_sum, hρ1]; ring
  rw [h6] at h5
  exact (mul_le_mul_of_nonneg_left (by linarith) hlam).trans h5

/-- **Every agent loses that much**, the Bayes-optimal one too, and with lots `z` drawn for its whole behaviour. -/
theorem everyone_loses {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1) {π : Ω → List (Step X A) → X → A} (hlam : 0 ≤ lam) (hr : 1 ≤ r) (h : ∀ z, Dear w c x₀ L r lam (π z))
    (h0 : ∀ θ, True' (w θ) c θ) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) {N : ℕ} (hN : L * Fintype.card Θ ≤ N) {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {e : Θ ≃ Fin (Fintype.card Θ)} (he : Falling ρ e) :
    lam * (∑ θ, ρ θ * (e θ : ℕ) - (r - 1)) - D ≤ ∑ z, μ z * ∑ θ, ρ θ * loss w c (π z) x₀ N θ := by
  have one : ∀ z, lam * (∑ θ, ρ θ * (e θ : ℕ) - (r - 1)) - D ≤ ∑ θ, ρ θ * loss w c (π z) x₀ N θ := fun z => by
    have h1 := dear_spent hlam hr (h z) hN hρ hρ1 he
    have h2 := sum_le_sum fun θ (_ : θ ∈ univ) => mul_le_mul_of_nonneg_left (loss_ge (π := π z) (x₀ := x₀) (h0 θ) hD N) (hρ θ)
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hρ1, one_mul] at h2 ⊢
    simp only [mul_sub] at h1
    linarith
  have := sum_le_sum fun z (_ : z ∈ univ) => mul_le_mul_of_nonneg_left (one z) (hμ z)
  rwa [← sum_mul, hμ1, one_mul] at this

/-- The rule in falling order of chance. No features are asked for. -/
theorem likely_first_loses {pick : List (Step X A) → Θ} {e : Θ ≃ Fin (Fintype.card Θ)} (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ (pick R = j ∨ e (pick R) < e j))
    (h0 : ∀ θ, True' (w θ) c θ) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM0 : 0 ≤ M) (hM : ∀ θ i x a, err c i ((w θ).step x a) ≠ 0 → c.rate i - (w θ).pay x a ≤ M)
    {g : Θ → ℝ} (hg0 : ∀ θ, 0 ≤ g θ) (hg : ∀ θ i, e i < e θ → c.rate θ ≤ c.rate i + g θ) {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (N : ℕ) :
    ∑ θ, ρ θ * loss w c (rule c pick) x₀ N θ ≤ 2 * D + (D + M) * ∑ θ, ρ θ * (e θ : ℕ) + N * ∑ θ, ρ θ * g θ := by
  classical
  have one : ∀ θ, loss w c (rule c pick) x₀ N θ ≤ 2 * D + (D + M) * (e θ : ℕ) + N * g θ := fun θ => by
    have hD0 : 0 ≤ D := by simpa using hD θ x₀ x₀
    have h := in_order (w := w θ) (c := c) (pick := pick) (k := Θ) (f := fun x a j => err c j ((w θ).step x a)) (V := fun i j => if j = i then 1 else 0) (fun i j => e i < e j)
      (fun i s ⟨x, a, hs⟩ => by rw [hs]; simp [Body.step]) hD hM0 (hM θ) (hg0 θ) (hg θ) hp (h0 θ) x₀ (told c θ) N
    refine h.trans ?_
    have h1 : ((min (Fintype.card Θ) #{i | e i < e θ} : ℕ) : ℝ) ≤ (e θ : ℕ) := by
      refine Nat.cast_le.2 ((min_le_right _ _).trans ?_)
      rw [← card_map e.toEmbedding, show (univ.filter fun i => e i < e θ).map e.toEmbedding = Iio (e θ) by ext j; simp [mem_map_equiv], Fin.card_Iio]
    have h2 := mul_le_mul_of_nonneg_left h1 (add_nonneg hD0 hM0)
    push_cast at h2 ⊢; linarith
  refine (sum_le_sum fun θ _ => mul_le_mul_of_nonneg_left (one θ) (hρ θ)).trans (le_of_eq ?_)
  have : ∀ θ, ρ θ * (2 * D + (D + M) * (e θ : ℕ) + N * g θ) = ρ θ * (2 * D) + (D + M) * (ρ θ * (e θ : ℕ)) + N * (ρ θ * g θ) := fun θ => by ring
  rw [sum_congr rfl fun θ _ => this θ, sum_add_distrib, sum_add_distrib, ← sum_mul, hρ1, one_mul, ← mul_sum, ← mul_sum]

/-- **The likely claim first is near Bayes-optimal**: within the factor `(D + M) / lam` of any agent, spread over price, and a few spreads. -/
theorem near_bayes {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1) {π : Ω → List (Step X A) → X → A} (hlam : 0 < lam) (hr : 1 ≤ r) (h : ∀ z, Dear w c x₀ L r lam (π z))
    {pick : List (Step X A) → Θ} {e : Θ ≃ Fin (Fintype.card Θ)} (hp : ∀ R j, Holds c j R → Holds c (pick R) R ∧ (pick R = j ∨ e (pick R) < e j))
    (h0 : ∀ θ, True' (w θ) c θ) (hD0 : 0 ≤ D) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM0 : 0 ≤ M) (hM : ∀ θ i x a, err c i ((w θ).step x a) ≠ 0 → c.rate i - (w θ).pay x a ≤ M)
    {g : Θ → ℝ} (hg0 : ∀ θ, 0 ≤ g θ) (hg : ∀ θ i, e i < e θ → c.rate θ ≤ c.rate i + g θ) {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (he : Falling ρ e) {N : ℕ} (hN : L * Fintype.card Θ ≤ N) :
    ∑ θ, ρ θ * loss w c (rule c pick) x₀ N θ ≤ (D + M) / lam * (∑ z, μ z * ∑ θ, ρ θ * loss w c (π z) x₀ N θ + D) + (2 * D + (D + M) * (r - 1)) + N * ∑ θ, ρ θ * g θ := by
  have h1 := everyone_loses hμ hμ1 hlam.le hr h h0 hD hN hρ hρ1 he
  have h2 := likely_first_loses (x₀ := x₀) hp h0 hD hM0 hM hg0 hg hρ hρ1 N
  have h3 : ∑ θ, ρ θ * ((e θ : ℕ) : ℝ) - (r - 1) ≤ (∑ z, μ z * ∑ θ, ρ θ * loss w c (π z) x₀ N θ + D) / lam := by rw [le_div_iff₀ hlam]; linarith
  have h4 := mul_le_mul_of_nonneg_left h3 (add_nonneg hD0 hM0)
  rw [div_mul_eq_mul_div, mul_div_assoc]; linarith

/-! ### However much an act tells -/

/-- Within `L` acts all but one of the worlds give away `C`, and those come out in at most `b` ways. No bound on how many are told apart. -/
def Ways (w : Θ → Body X A) (c : Claims X A Θ) (x₀ : X) (L b : ℕ) (C : ℝ) (π : List (Step X A) → X → A) : Prop :=
  ∀ n (S : Finset Θ), S.Nonempty → Same w π x₀ n S → ∃ l ≤ L, ∃ t, (∃ Z : Finset (List (Step X A) × X), #Z ≤ b ∧ ∀ θ ∈ S, θ ≠ t → (w θ).life π x₀ (n + l) ∈ Z) ∧
    ∀ θ ∈ S, θ ≠ t → spent w c θ π x₀ n + C ≤ spent w c θ π x₀ (n + l)

/-- `1 + b + b² + …`, `n` terms. -/
def many (b : ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 => 1 + b * many b n

lemma le_many (hb : 1 ≤ b) : ∀ n, n ≤ many b n
  | 0 => le_rfl
  | n + 1 => by have := le_many hb n; have := Nat.mul_le_mul_right (many b n) hb; simp only [many]; omega

lemma many_le (hb : 2 ≤ b) : ∀ n, many b n + 1 ≤ b ^ n
  | 0 => le_rfl
  | n + 1 => by have := Nat.mul_le_mul_left b (many_le hb n); rw [pow_succ']; simp only [many]; rw [mul_add_one] at this; omega

lemma few_cheap (h : Ways w c x₀ L b C π) {N : ℕ} : ∀ k n (S : Finset Θ), n + L * k ≤ N → Same w π x₀ n S → ∀ T ⊆ S, (∀ θ ∈ T, spent w c θ π x₀ N < spent w c θ π x₀ n + C * k) → #T ≤ many b k
  | 0, n, S, hn, _, T, _, hT => by
    have : T = ∅ := eq_empty_of_forall_notMem fun θ hθ => by
      have h1 := hT θ hθ
      have h2 := spent_mono (w := w) (c := c) (π := π) (x₀ := x₀) θ (by omega : n ≤ N)
      simp only [Nat.cast_zero, mul_zero, add_zero] at h1; linarith
    simp [this, many]
  | k + 1, n, S, hn, hsame, T, hTS, hT => by
    classical
    rcases S.eq_empty_or_nonempty with rfl | hne
    · simp [subset_empty.1 hTS]
    obtain ⟨l, hl, t, ⟨Z, hZ, hin⟩, hpay⟩ := h n S hne hsame
    rw [mul_add_one] at hn
    have h1 : ∀ z ∈ Z, #((T.erase t).filter fun θ => (w θ).life π x₀ (n + l) = z) ≤ many b k := fun z _ => by
      refine few_cheap (N := N) h k (n + l) _ (by omega) (fun θ hθ θ' hθ' => (mem_filter.1 hθ).2.trans (mem_filter.1 hθ').2.symm) _ Subset.rfl fun θ hθ => ?_
      obtain ⟨h2, h3⟩ := mem_erase.1 (mem_filter.1 hθ).1
      have h4 := hT θ h3
      have h5 := hpay θ (hTS h3) h2
      push_cast at h4; linarith
    have h2 := card_le_mul_card_image_of_maps_to (s := T.erase t) (t := Z) (f := fun θ => (w θ).life π x₀ (n + l)) (fun θ hθ => hin θ (hTS (mem_erase.1 hθ).2) (mem_erase.1 hθ).1) (many b k) h1
    have h3 : #T ≤ #(T.erase t) + 1 := by have := pred_card_le_card_erase (s := T) (a := t); omega
    have h4 := Nat.mul_le_mul_left (many b k) hZ
    simp only [many]; rw [mul_comm b]; omega

/-- **However much an act tells, the logarithm of the rank is lost.** -/
theorem ways_spent (hC : 0 < C) (hb : 2 ≤ b) (h : Ways w c x₀ L b C π) {N : ℕ} (hN : L * Fintype.card Θ ≤ N) {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) {e : Θ ≃ Fin (Fintype.card Θ)} (he : Falling ρ e) :
    C * ∑ θ, ρ θ * (Nat.log b (e θ + 1) : ℕ) ≤ ∑ θ, ρ θ * spent w c θ π x₀ N := by
  classical
  have s0 : ∀ θ, 0 ≤ spent w c θ π x₀ N := fun θ => by simpa [spent, Body.life] using spent_mono (w := w) (c := c) (π := π) (x₀ := x₀) θ (Nat.zero_le N)
  have hB : ∀ n, #{θ | ⌊spent w c θ π x₀ N / C⌋₊ < n} ≤ many b n := fun n => by
    by_cases hn : n ≤ Fintype.card Θ
    · refine few_cheap (N := N) h n 0 univ (by have := Nat.mul_le_mul_left L hn; omega) (fun _ _ _ _ => rfl) _ (subset_univ _) fun θ hθ => ?_
      have h1 := (Nat.floor_lt (div_nonneg (s0 θ) hC.le)).1 (mem_filter.1 hθ).2
      rw [div_lt_iff₀ hC] at h1
      simp only [spent, Body.life, tot_nil, zero_add] at h1 ⊢; linarith
    · exact (card_le_univ _).trans ((not_le.1 hn).le.trans (le_many (by omega) n))
  have h1 := falling_least hρ he (h := fun θ => Nat.log b (e θ + 1)) hB fun θ n hn => by
    have a1 := many_le hb (n + 1)
    have a2 := Nat.pow_le_of_le_log (by omega) (Nat.succ_le_of_lt hn)
    simp only [Nat.succ_eq_add_one] at a2; omega
  refine (mul_le_mul_of_nonneg_left h1 hC.le).trans ?_
  rw [mul_sum]
  refine sum_le_sum fun θ _ => ?_
  have h2 := mul_le_mul_of_nonneg_left (Nat.floor_le (div_nonneg (s0 θ) hC.le)) hC.le
  rw [mul_div_cancel₀ _ hC.ne'] at h2
  have := mul_le_mul_of_nonneg_left h2 (hρ θ); linarith

/-! ### From single acts -/

variable {Idle : X → Prop} {Ok : A → Prop}

/-- Where nothing can be told, wait an act. -/
lemma wake (hi : ∀ x, Idle x → ∀ a θ θ', (w θ).step x a = (w θ').step x a ∧ ¬ Idle ((w θ).next x a)) {n : ℕ} {S : Finset Θ} (hS : S.Nonempty) (h : Same w π x₀ n S) :
    ∃ l ≤ 1, ∃ z : List (Step X A) × X, ¬ Idle z.2 ∧ ∀ θ ∈ S, (w θ).life π x₀ (n + l) = z := by
  obtain ⟨t, ht⟩ := hS
  by_cases hx : Idle ((w t).life π x₀ n).2
  · refine ⟨1, le_rfl, (w t).life π x₀ (n + 1), (hi _ hx _ t t).2, fun θ hθ => ?_⟩
    have h1 := (hi _ hx (π ((w t).life π x₀ n).1 ((w t).life π x₀ n).2) θ t).1
    have h2 : (w θ).next ((w t).life π x₀ n).2 (π ((w t).life π x₀ n).1 ((w t).life π x₀ n).2) = (w t).next ((w t).life π x₀ n).2 (π ((w t).life π x₀ n).1 ((w t).life π x₀ n).2) := congrArg Step.y h1
    simp only [Body.life, h θ hθ t ht, h1, h2]
  · exact ⟨0, zero_le_one, _, hx, fun θ hθ => h θ hθ t ht⟩

lemma life_step {θ : Θ} {n : ℕ} {z : List (Step X A) × X} (h : (w θ).life π x₀ n = z) : (w θ).life π x₀ (n + 1) = (((w θ).step z.2 (π z.1 z.2)) :: z.1, ((w θ).step z.2 (π z.1 z.2)).y) := by
  simp only [Body.life, h]; rfl

/-- `Dear`, act by act. -/
lemma dear_of_act (hπ : ∀ R x, Ok (π R x)) (hi : ∀ x, Idle x → ∀ a θ θ', (w θ).step x a = (w θ').step x a ∧ ¬ Idle ((w θ).next x a))
    (h : ∀ x, ¬ Idle x → ∀ a, Ok a → ∀ S : Finset Θ, S.Nonempty → ∃ Q ⊆ S, Q.Nonempty ∧ (∀ θ ∈ S, θ ∉ Q → ∀ θ' ∈ S, θ' ∉ Q → (w θ).step x a = (w θ').step x a) ∧ ∃ E ⊆ Q, #E ≤ r ∧ ∀ θ ∈ S, θ ∉ E → lam * #Q ≤ gap c θ x a) :
    Dear w c x₀ 2 r lam π := fun n S hS hsame => by
  obtain ⟨l, hl, z, hz, hall⟩ := wake hi hS hsame
  obtain ⟨Q, h1, h2, h3, E, h4, h5, h6⟩ := h z.2 hz (π z.1 z.2) (hπ _ _) S hS
  refine ⟨l + 1, by omega, Q, h1, h2, fun θ hθ hq θ' hθ' hq' => ?_, E, h4, h5, fun θ hθ hE => ?_⟩
  · rw [← add_assoc, life_step (hall θ hθ), life_step (hall θ' hθ'), h3 θ hθ hq θ' hθ' hq']
  · rw [← add_assoc, spent_succ, hall θ hθ]
    linarith [h6 θ hθ hE, spent_mono (w := w) (c := c) (π := π) (x₀ := x₀) θ (Nat.le_add_right n l)]

/-- `Ways`, act by act. -/
lemma ways_of_act (hi : ∀ x, Idle x → ∀ a θ θ', (w θ).step x a = (w θ').step x a ∧ ¬ Idle ((w θ).next x a))
    (h : ∀ x, ¬ Idle x → ∀ a, ∃ t, (∃ Z : Finset (Step X A), #Z ≤ b ∧ ∀ θ, θ ≠ t → (w θ).step x a ∈ Z) ∧ ∀ θ, θ ≠ t → C ≤ gap c θ x a) : Ways w c x₀ 2 b C π := fun n S hS hsame => by
  classical
  obtain ⟨l, hl, z, hz, hall⟩ := wake hi hS hsame
  obtain ⟨t, ⟨Z, h1, h2⟩, h3⟩ := h z.2 hz (π z.1 z.2)
  refine ⟨l + 1, by omega, t, ⟨Z.image fun s => (s :: z.1, s.y), card_image_le.trans h1, fun θ hθ ht => ?_⟩, fun θ hθ ht => ?_⟩
  · rw [← add_assoc, life_step (hall θ hθ)]; exact mem_image_of_mem _ (h2 θ ht)
  · rw [← add_assoc, spent_succ, hall θ hθ]
    linarith [h3 θ ht, spent_mono (w := w) (c := c) (π := π) (x₀ := x₀) θ (Nat.le_add_right n l)]

/-! ### Doors, and things to ask -/

section Ask
variable {κ B : Type*} [DecidableEq Θ] {tell : κ → Θ → B} {b₀ : B} {m : ℕ}

/-- One of the doors is right. A wrong one leads down (`none`), where the next act pays `-D` and leads home. Or ask `k`, for `C`: the answer is `tell k θ`. -/
def ask (D C : ℝ) (tell : κ → Θ → B) (b₀ : B) (θ : Θ) : Body (Option B) (Θ ⊕ κ) where
  pay x a := match x, a with
    | none, _ => -D
    | some _, .inl _ => 0
    | some _, .inr _ => -C
  next x a := match x, a with
    | none, _ => some b₀
    | some y, .inl i => if i = θ then some y else none
    | some _, .inr k => some (tell k θ)

/-- Claim `i`: door `i` is right. -/
def doors (hD : 0 ≤ D) (hC : 0 ≤ C) : Claims (Option B) (Θ ⊕ κ) Θ where
  q i x a := match x, a with
    | none, _ => -D
    | some _, .inl j => if j = i then 0 else -D
    | some _, .inr _ => -C
  rate _ := 0
  act i _ := .inl i
  top i x a := by
    rcases x with _ | x
    · exact le_rfl
    · rcases a with j | k
      · simp only [ite_true]; split_ifs <;> linarith
      · simp only [ite_true]; linarith

variable (hD : 0 ≤ D) (hC : 0 ≤ C)

lemma doors_v (i : Θ) (x : Option B) : (doors (κ := κ) hD hC).v i x = if x = none then -D else 0 := by cases x <;> simp [Claims.v, doors]

lemma ask_true (θ : Θ) : True' (ask D C tell b₀ θ) (doors hD hC) θ := fun x a => by
  rw [doors_v]
  rcases x with _ | x <;> rcases a with j | k <;> simp [ask, doors]

lemma ask_spread (i : Θ) (x y : Option B) : (doors (κ := κ) hD hC).v i x - (doors (κ := κ) hD hC).v i y ≤ D := by
  rw [doors_v, doors_v]; split_ifs <;> linarith

lemma ask_shown (θ i : Θ) (x : Option B) (a : Θ ⊕ κ) (h : err (doors hD hC) i ((ask D C tell b₀ θ).step x a) ≠ 0) : (doors (κ := κ) (B := B) hD hC).rate i - (ask D C tell b₀ θ).pay x a ≤ 0 := by
  rcases x with _ | x <;> rcases a with j | k
  · exact absurd (by simp [err, Claims.target, doors_v, Body.step, ask]; simp [doors]) h
  · exact absurd (by simp [err, Claims.target, doors_v, Body.step, ask]; simp [doors]) h
  · simp [ask, doors]
  · exact absurd (by simp [err, Claims.target, doors_v, Body.step, ask]; simp [doors]) h

lemma ask_idle (x : Option B) (hx : x = none) (a : Θ ⊕ κ) (θ θ' : Θ) : (ask D C tell b₀ θ).step x a = (ask D C tell b₀ θ').step x a ∧ ¬ (ask D C tell b₀ θ).next x a = none := by
  subst hx; simp [ask, Body.step]

/-- A door settles one world, and costs `D` if it isn't that. -/
lemma door_act (hl : lam ≤ D) (y : B) (j : Θ) (S : Finset Θ) (hS : S.Nonempty) : ∃ Q ⊆ S, Q.Nonempty ∧
    (∀ θ ∈ S, θ ∉ Q → ∀ θ' ∈ S, θ' ∉ Q → (ask D C tell b₀ θ).step (some y) (.inl j) = (ask D C tell b₀ θ').step (some y) (.inl j)) ∧ ∃ E ⊆ Q, #E ≤ 1 ∧ ∀ θ ∈ S, θ ∉ E → lam * #Q ≤ gap (doors (κ := κ) hD hC) θ (some y) (.inl j) := by
  have dear : ∀ θ, θ ≠ j → lam * (1 : ℕ) ≤ gap (doors (κ := κ) hD hC) θ (some y) (.inl j) := fun θ h => by
    rw [gap, doors_v]; simp [doors, h.symm, hl]
  have same : ∀ θ, θ ≠ j → (ask D C tell b₀ θ).step (some y) (.inl j) = ⟨some y, .inl j, 0, none⟩ := fun θ h => by simp [ask, Body.step, h.symm]
  by_cases hj : j ∈ S
  · refine ⟨{j}, by simpa using hj, singleton_nonempty _, fun θ _ h θ' _ h' => ?_, {j}, Subset.rfl, by simp, fun θ _ h => ?_⟩
    · rw [same θ (by simpa using h), same θ' (by simpa using h')]
    · rw [card_singleton]; exact dear θ (by simpa using h)
  · obtain ⟨t, ht⟩ := hS
    have ne : ∀ θ ∈ S, θ ≠ j := fun θ h e => hj (e ▸ h)
    exact ⟨{t}, by simpa using ht, singleton_nonempty _, fun θ h _ θ' h' _ => by rw [same θ (ne θ h), same θ' (ne θ' h')], ∅, empty_subset _, by simp, fun θ h _ => by rw [card_singleton]; exact dear θ (ne θ h)⟩

/-- **If each answer is the same in all but `m` worlds**, everything any agent can do is `Dear`, the price being `min D (C / m)`. -/
lemma ask_dear [DecidableEq B] (h0 : 0 ≤ lam) (hl : lam ≤ D) (hm : 1 ≤ m) (hlm : lam * m ≤ C) (ht : ∀ k, ∃ y, #{θ | tell k θ ≠ y} ≤ m) (x₀ : Option B) (π : List (Step (Option B) (Θ ⊕ κ)) → Option B → Θ ⊕ κ) :
    Dear (ask D C tell b₀) (doors hD hC) x₀ 2 1 lam π := by
  refine dear_of_act (Idle := fun x => x = none) (Ok := fun _ => True) (fun _ _ => trivial) ask_idle fun x hx a _ S hS => ?_
  obtain ⟨y, rfl⟩ := Option.ne_none_iff_exists'.1 hx
  rcases a with j | k
  · exact door_act hD hC hl y j S hS
  obtain ⟨z, hz⟩ := ht k
  have pay : ∀ θ : Θ, gap (doors (κ := κ) hD hC) θ (some y) (.inr k) = C := fun θ => by rw [gap, doors_v]; simp [doors]
  have low : ∀ n : ℕ, n ≤ m → lam * n ≤ C := fun n hn => (mul_le_mul_of_nonneg_left (Nat.cast_le.2 hn) h0).trans hlm
  have same : ∀ θ, tell k θ = z → (ask D C tell b₀ θ).step (some y) (.inr k) = ⟨some y, .inr k, -C, some z⟩ := fun θ h => by simp [ask, Body.step, h]
  by_cases hq : (S.filter fun θ => tell k θ ≠ z).Nonempty
  · refine ⟨_, filter_subset _ _, hq, fun θ h h1 θ' h' h1' => ?_, ∅, empty_subset _, by simp, fun θ _ _ => ?_⟩
    · rw [same θ (by simpa [h] using h1), same θ' (by simpa [h'] using h1')]
    · rw [pay]; exact low _ ((card_le_card (filter_subset_filter _ (subset_univ S))).trans hz)
  · have all : ∀ θ ∈ S, tell k θ = z := fun θ h => by by_contra hc; exact hq ⟨θ, mem_filter.2 ⟨h, hc⟩⟩
    obtain ⟨t, ht⟩ := hS
    exact ⟨{t}, by simpa using ht, singleton_nonempty _, fun θ h _ θ' h' _ => by rw [same θ (all θ h), same θ' (all θ' h')], ∅, empty_subset _, by simp, fun θ _ _ => by rw [pay, card_singleton]; exact low 1 hm⟩

/-- **Things to ask, any prior.** The likely door first, never asking, is within a factor `D / lam` of any agent, for `lam` up to `min D (C / m)`. -/
theorem ask_near_bayes [DecidableEq B] (h0 : 0 < lam) (hl : lam ≤ D) (hm : 1 ≤ m) (hlm : lam * m ≤ C) (ht : ∀ k, ∃ y, #{θ | tell k θ ≠ y} ≤ m) {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1)
    (π : Ω → List (Step (Option B) (Θ ⊕ κ)) → Option B → Θ ⊕ κ) {pick : List (Step (Option B) (Θ ⊕ κ)) → Θ} {e : Θ ≃ Fin (Fintype.card Θ)} (hp : ∀ R j, Holds (doors hD hC) j R → Holds (doors hD hC) (pick R) R ∧ (pick R = j ∨ e (pick R) < e j))
    {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (he : Falling ρ e) {N : ℕ} (hN : 2 * Fintype.card Θ ≤ N) :
    ∑ θ, ρ θ * loss (ask D C tell b₀) (doors hD hC) (rule (doors hD hC) pick) (some b₀) N θ ≤ D / lam * (∑ z, μ z * ∑ θ, ρ θ * loss (ask D C tell b₀) (doors hD hC) (π z) (some b₀) N θ + D) + 2 * D := by
  have h := near_bayes (x₀ := some b₀) (M := 0) (g := fun _ => 0) hμ hμ1 h0 le_rfl (fun z => ask_dear (b₀ := b₀) hD hC h0.le hl hm hlm ht (some b₀) (π z)) hp (ask_true hD hC) hD (ask_spread hD hC) le_rfl (ask_shown hD hC)
    (fun _ => le_rfl) (fun _ _ _ => by simp [doors]) hρ hρ1 he hN
  simpa using h

/-- **Doors in blocks of `m`**, and for `C` one may ask whether it is in block `k`. Every agent loses `C / m` for each likelier door, but for one spread; the likely door first, never asking, is within `m D / C` of it. -/
theorem blocks_near_bayes {κ : Type*} [Fintype κ] [DecidableEq κ] (hm : 1 ≤ m) (hC0 : 0 < C) (hCD : C ≤ m * D) {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1)
    (π : Ω → List (Step (Option Bool) ((κ × Fin m) ⊕ κ)) → Option Bool → (κ × Fin m) ⊕ κ) {pick : List (Step (Option Bool) ((κ × Fin m) ⊕ κ)) → κ × Fin m} {e : κ × Fin m ≃ Fin (Fintype.card (κ × Fin m))}
    (hp : ∀ R j, Holds (doors hD hC) j R → Holds (doors hD hC) (pick R) R ∧ (pick R = j ∨ e (pick R) < e j))
    {ρ : κ × Fin m → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (he : Falling ρ e) {N : ℕ} (hN : 2 * Fintype.card (κ × Fin m) ≤ N) :
    C / m * ∑ θ, ρ θ * (e θ : ℕ) - D ≤ ∑ z, μ z * ∑ θ, ρ θ * loss (ask D C (fun k θ => decide (θ.1 = k)) false) (doors hD hC) (π z) (some false) N θ ∧
    ∑ θ, ρ θ * loss (ask D C (fun k θ => decide (θ.1 = k)) false) (doors hD hC) (rule (doors hD hC) pick) (some false) N θ ≤
      m * D / C * (∑ z, μ z * ∑ θ, ρ θ * loss (ask D C (fun k θ => decide (θ.1 = k)) false) (doors hD hC) (π z) (some false) N θ + D) + 2 * D := by
  have hm0 : (0 : ℝ) < m := by exact_mod_cast hm
  have hl : C / m ≤ D := by rw [div_le_iff₀ hm0]; linarith
  have hlm : C / m * m ≤ C := (div_mul_cancel₀ _ hm0.ne').le
  have ht : ∀ k : κ, ∃ y, #{θ : κ × Fin m | decide (θ.1 = k) ≠ y} ≤ m := fun k => ⟨false, by
    refine (card_le_card_of_injOn Prod.snd (t := univ) (fun _ _ => by simp) fun x hx y hy hxy => ?_).trans_eq (by simp)
    simp only [ne_eq, decide_eq_false_iff_not, not_not, coe_filter, mem_univ, true_and, Set.mem_ofPred_eq] at hx hy
    exact Prod.ext (hx.trans hy.symm) hxy⟩
  constructor
  · have h := everyone_loses hμ hμ1 (div_pos hC0 hm0).le le_rfl (fun z => ask_dear (b₀ := false) hD hC (div_pos hC0 hm0).le hl hm hlm ht (some false) (π z)) (ask_true hD hC) (ask_spread hD hC) hN hρ hρ1 he
    simpa using h
  · have h := ask_near_bayes hD hC (b₀ := false) (div_pos hC0 hm0) hl hm hlm ht hμ hμ1 π hp hρ hρ1 he hN
    rwa [div_div_eq_mul_div, mul_comm D] at h

/-- **The doors**: nothing to ask. The likely door first is within `3 D` of any agent. -/
theorem doors_near_bayes (h0 : 0 < D) {tell : Empty → Θ → Unit} {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : ∀ z, 0 ≤ μ z) (hμ1 : ∑ z, μ z = 1) (π : Ω → List (Step (Option Unit) (Θ ⊕ Empty)) → Option Unit → Θ ⊕ Empty)
    {pick : List (Step (Option Unit) (Θ ⊕ Empty)) → Θ} {e : Θ ≃ Fin (Fintype.card Θ)} (hp : ∀ R j, Holds (doors h0.le h0.le) j R → Holds (doors h0.le h0.le) (pick R) R ∧ (pick R = j ∨ e (pick R) < e j))
    {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (he : Falling ρ e) {N : ℕ} (hN : 2 * Fintype.card Θ ≤ N) :
    ∑ θ, ρ θ * loss (ask D D tell ()) (doors h0.le h0.le) (rule (doors h0.le h0.le) pick) (some ()) N θ ≤ ∑ z, μ z * ∑ θ, ρ θ * loss (ask D D tell ()) (doors h0.le h0.le) (π z) (some ()) N θ + 3 * D := by
  have h := ask_near_bayes (b₀ := ()) (tell := tell) h0.le h0.le h0 le_rfl le_rfl (by simp) (fun k => k.elim) hμ hμ1 π hp hρ hρ1 he hN
  rw [div_self h0.ne', one_mul] at h; linarith

/-- **Whatever can be asked**, with `b` answers: every agent gives away `min D C` times the logarithm of the rank. -/
theorem ask_ways [Fintype B] (h0 : 0 < lam) (hl : lam ≤ D) (hlC : lam ≤ C) (hb : 2 ≤ Fintype.card B) (x₀ : Option B) (π : List (Step (Option B) (Θ ⊕ κ)) → Option B → Θ ⊕ κ) {N : ℕ} (hN : 2 * Fintype.card Θ ≤ N)
    {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) {e : Θ ≃ Fin (Fintype.card Θ)} (he : Falling ρ e) [Nonempty Θ] :
    lam * ∑ θ, ρ θ * (Nat.log (Fintype.card B) (e θ + 1) : ℕ) ≤ ∑ θ, ρ θ * spent (ask D C tell b₀) (doors hD hC) θ π x₀ N := by
  classical
  refine ways_spent h0 hb (ways_of_act (Idle := fun x => x = none) ask_idle fun x hx a => ?_) hN hρ he
  obtain ⟨y, rfl⟩ := Option.ne_none_iff_exists'.1 hx
  rcases a with j | k
  · refine ⟨j, ⟨{⟨some y, .inl j, 0, none⟩}, by rw [card_singleton]; omega, fun θ h => by simp [ask, Body.step, h.symm]⟩, fun θ h => ?_⟩
    rw [gap, doors_v]; simp [doors, h.symm, hl]
  · refine ⟨Classical.arbitrary Θ, ⟨univ.image fun z => ⟨some y, .inr k, -C, some z⟩, card_image_le, fun θ _ => by simp [ask, Body.step]⟩, fun θ _ => ?_⟩
    rw [gap, doors_v]; simp [doors, hlC]

/-! ### The price is needed -/

/-- Ask, then take the door that was named. -/
def asker (j : Θ) : List (Step (Option Θ) (Θ ⊕ Unit)) → Option Θ → Θ ⊕ Unit
  | [], _ => .inr ()
  | _ :: _, x => .inl (x.getD j)

lemma asker_life (j θ : Θ) : ∀ n, ((ask D C (fun _ : Unit => id) j θ).life (asker j) (some j) (n + 1)).1 ≠ [] ∧ ((ask D C (fun _ : Unit => id) j θ).life (asker j) (some j) (n + 1)).2 = some θ ∧ (ask D C (fun _ : Unit => id) j θ).earns (asker j) (some j) (n + 1) = -C
  | 0 => by simp [Body.earns, Body.life, asker, ask, Body.step]
  | n + 1 => by
    obtain ⟨h1, h2, h3⟩ := asker_life j θ n
    rw [Body.earns] at h3 ⊢
    rw [Body.life]
    set z := (ask D C (fun _ : Unit => id) j θ).life (asker j) (some j) (n + 1)
    obtain ⟨s, R, hR⟩ := List.exists_cons_of_ne_nil h1
    have ha : asker j z.1 z.2 = .inl θ := by rw [hR, h2]; rfl
    refine ⟨by simp, ?_, ?_⟩
    · change (ask D C (fun _ : Unit => id) j θ).next z.2 (asker j z.1 z.2) = _; rw [ha, h2]; simp [ask]
    · simp only [tot_cons]; rw [h3]; change ((ask D C (fun _ : Unit => id) j θ).step z.2 (asker j z.1 z.2)).r + _ = _; rw [ha, h2]; simp [ask, Body.step]

include hD hC in
lemma ask_earns_le (θ : Θ) (π) (x₀ : Option B) : ∀ n, (ask D C tell b₀ θ).earns π x₀ n ≤ 0
  | 0 => by simp [Body.earns, Body.life]
  | n + 1 => by
    have ih := ask_earns_le θ π x₀ n
    simp only [Body.earns, Body.life, tot_cons] at ih ⊢
    have : ∀ x a, ((ask D C tell b₀ θ).step x a).r ≤ 0 := fun x a => by rcases x with _ | x <;> rcases a with j | k <;> simp [ask, Body.step, hD, hC]
    linarith [this ((ask D C tell b₀ θ).life π x₀ n).2 (π ((ask D C tell b₀ θ).life π x₀ n).1 ((ask D C tell b₀ θ).life π x₀ n).2)]

/-- **One question that tells all.** Who asks loses `C` at most, whatever the number of doors. Who lives by claims, in whatever order, loses `D` for each likelier door, but for one spread: a factor as large as you like. -/
theorem price_needed (j : Θ) (pick : List (Step (Option Θ) (Θ ⊕ Unit)) → Θ) {N : ℕ} (hN : 2 * Fintype.card Θ ≤ N) {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {e : Θ ≃ Fin (Fintype.card Θ)} (he : Falling ρ e) :
    ∑ θ, ρ θ * loss (ask D C (fun _ : Unit => id) j) (doors hD hC) (asker j) (some j) N θ ≤ C ∧
    D * ∑ θ, ρ θ * (e θ : ℕ) - D ≤ ∑ θ, ρ θ * loss (ask D C (fun _ : Unit => id) j) (doors hD hC) (rule (doors hD hC) pick) (some j) N θ := by
  constructor
  · refine (sum_le_sum fun θ _ => mul_le_mul_of_nonneg_left (?_ : _ ≤ C) (hρ θ)).trans_eq (by rw [← sum_mul, hρ1, one_mul])
    have h1 := ask_earns_le (b₀ := j) (tell := fun _ : Unit => (id : Θ → Θ)) hD hC θ (told (doors hD hC) θ) (some j) N
    rw [loss]
    match N with
    | 0 => simpa [Body.earns, Body.life] using hC
    | n + 1 => linarith [(asker_life (D := D) (C := C) j θ n).2.2]
  · have h : Dear (ask D C (fun _ : Unit => id) j) (doors hD hC) (some j) 2 1 D (rule (doors hD hC) pick) := by
      refine dear_of_act (Idle := fun x => x = none) (Ok := fun a => ∃ i, a = .inl i) (fun R x => ⟨(cur (doors hD hC) pick R).1, rfl⟩) ask_idle fun x hx a ⟨i, hi⟩ S hS => ?_
      obtain ⟨y, rfl⟩ := Option.ne_none_iff_exists'.1 hx
      subst hi; exact door_act hD hC le_rfl y i S hS
    have := everyone_loses (Ω := Unit) (μ := fun _ => 1) (fun _ => zero_le_one) (by simp) (π := fun _ => rule (doors hD hC) pick) hD le_rfl (fun _ => h) (ask_true hD hC) (ask_spread hD hC) hN hρ hρ1 he
    simpa using this
end Ask
end NoChance
end Bamdp

#print axioms Bamdp.NoChance.everyone_loses
#print axioms Bamdp.NoChance.near_bayes
#print axioms Bamdp.NoChance.ways_spent
#print axioms Bamdp.NoChance.ask_near_bayes
#print axioms Bamdp.NoChance.blocks_near_bayes
#print axioms Bamdp.NoChance.doors_near_bayes
#print axioms Bamdp.NoChance.ask_ways
#print axioms Bamdp.NoChance.price_needed
