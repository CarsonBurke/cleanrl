import BamdpActByAct

/-!
# `BamdpActByAct`, and point 8 of "What it adds up to", read against their prose

* `written`, `written_bound`: in one world, a memory that holds the place and is written step by step, and an agent that acts by it: `δ` is nought, whatever else the memory forgets. So there "what the memory hides" is no third thing: all of it is in `C` and `left`.
* `untried`: `C`, `left` and `δ` can't be made small one by one. If the memory tells whether an act was ever tried, an agent that would lose at most `R` where that act is good has `C ≥ Δ N / R` where it isn't, against who leaves it alone.
* `failed`: in `Changes` a change that doesn't come off counts all the same, against its text: behind a door that opens half of the times `b` is all the life.
* `Off`, `met_off`, `door_once`: a wider condition for which the text is true, with the same bound; the same door then counts once.
* `mixed`: a `C` for a life without a break, that doesn't grow with it: where one act may lead from anywhere to anywhere at chances alike up to `C`.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
open Finset
namespace Bamdp
namespace ActByAct
namespace Checks
open Ladder LossyMemory

section Written
variable {H A O M : Type*} [Fintype O] {L : Life H A O} {m : H → M} {upd : M → A → O → M} {p' pay' : M → A → O → ℝ} {π : ℕ → M → A}

lemma earn_written (hp : ∀ h a o, L.p h a o = p' (m h) a o) (hr : ∀ h a o, L.pay h a o = pay' (m h) a o) (hm : ∀ h a o, m (L.next h a o) = upd (m h) a o) :
    ∀ n h h', m h = m h' → earn L (fun n h => π n (m h)) n h = earn L (fun n h => π n (m h)) n h'
  | 0, _, _, _ => rfl
  | n + 1, h, h', e => by
    simp only [earn, hp, hr, e]
    exact sum_congr rfl fun o _ => by rw [earn_written hp hr hm n (L.next h _ o) (L.next h' _ o) (by rw [hm, hm, e])]

/-- **Nothing is hidden.** What pays and where one gets hang on what the memory holds (the place is in it, one world), the memory is written from itself, and the agent acts by it. Then what an act betters is the same at all records held for the same. -/
theorem written (hp : ∀ h a o, L.p h a o = p' (m h) a o) (hr : ∀ h a o, L.pay h a o = pay' (m h) a o) (hm : ∀ h a o, m (L.next h a o) = upd (m h) a o) (n : ℕ) {h h' : H} (e : m h = m h') (a : A) :
    gain L (fun n h => π n (m h)) n h a = gain L (fun n h => π n (m h)) n h' a := by
  have h1 := earn_written (π := π) hp hr hm
  rw [gain, gain, price, price, h1 (n + 1) h h' e]
  simp only [hp, hr, e]
  congr 2
  exact sum_congr rfl fun o _ => by rw [h1 n (L.next h a o) (L.next h' a o) (by rw [hm, hm, e])]

/-- So `covered_own` is `C left`. -/
theorem written_bound [DecidableEq M] [Fintype M] [Fintype A] [Nonempty A] {σ : ℕ → H → A} {N : ℕ} {h₀ : H} {C : ℝ} (hp : ∀ h a o, L.p h a o = p' (m h) a o) (hr : ∀ h a o, L.pay h a o = pay' (m h) a o) (hm : ∀ h a o, m (L.next h a o) = upd (m h) a o)
    (hC0 : 0 ≤ C) (hC : ∀ n μ, meets L σ m N h₀ n μ ≤ C * meets L (fun n h => π n (m h)) m N h₀ n μ) :
    earn L σ N h₀ - earn L (fun n h => π n (m h)) N h₀ ≤ C * left L (fun n h => π n (m h)) m N h₀ := by
  have := covered_own (δ := 0) hC0 hC fun n h h' _ _ e => by rw [add_zero, written hp hr hm n e]
  simpa using this
end Written

section Untried
variable {H A O M : Type*} [Fintype O] {L L₁ L₂ : Life H A O} {α σ : ℕ → H → A} {U : H → Prop} [DecidablePred U] {b : A}

/-- Chance that `b` is untried still when the last act comes. -/
noncomputable def still (L : Life H A O) (α : ℕ → H → A) (U : H → Prop) [DecidablePred U] : ℕ → H → ℝ := toll L α fun n h => if n = 0 ∧ decide (U h) = true then 1 else 0

lemma still_succ (n h) : still L α U (n + 2) h = ∑ o, L.p h (α (n + 1) h) o * still L α U (n + 1) (L.next h (α (n + 1) h) o) := by
  rw [still, toll]; simp

lemma still_one (h) : still L α U 1 h = if U h then 1 else 0 := by simp [still, toll]

lemma still_nonneg (n h) : 0 ≤ still L α U n h := toll_nonneg (fun _ _ => by split_ifs <;> norm_num) _ _

lemma still_le : ∀ n h, still L α U (n + 1) h ≤ 1
  | 0, h => by rw [still_one]; split_ifs <;> norm_num
  | n + 1, h => by
    rw [still_succ, ← L.one h (α (n + 1) h)]
    exact sum_le_sum fun o _ => mul_le_of_le_one_right (L.nn _ _ _) (still_le n _)

lemma still_gone (hU : ∀ h a o, U (L.next h a o) → U h) : ∀ n h, ¬U h → still L α U (n + 1) h = 0
  | 0, h, hh => by rw [still_one, ite_eq_right hh]
  | n + 1, h, hh => by rw [still_succ]; exact sum_eq_zero fun o _ => by rw [still_gone hU n _ fun h1 => hh (hU _ _ _ h1), mul_zero]

/-- The two worlds can't be told apart while `b` is untried. -/
lemma still_same (hn : ∀ h a o, L₁.next h a o = L₂.next h a o) (hU : ∀ h a o, U (L₁.next h a o) ↔ U h ∧ a ≠ b) (hp : ∀ h a o, a ≠ b → L₁.p h a o = L₂.p h a o) : ∀ n h, still L₁ α U (n + 1) h = still L₂ α U (n + 1) h
  | 0, h => by rw [still_one, still_one]
  | n + 1, h => by
    rw [still_succ, still_succ]
    refine sum_congr rfl fun o _ => ?_
    by_cases ha : α (n + 1) h = b
    · have h1 : ¬U (L₁.next h (α (n + 1) h) o) := fun h1 => ((hU _ _ _).1 h1).2 ha
      rw [← hn, still_gone (fun h a o h2 => ((hU h a o).1 h2).1) n _ h1, still_gone (fun h a o h2 => ((hU h a o).1 (by rwa [hn])).1) n _ h1, mul_zero, mul_zero]
    · rw [hp _ _ _ ha, ← hn, still_same hn hU hp n]

lemma still_never (hU : ∀ h a o, U (L.next h a o) ↔ U h ∧ a ≠ b) (hσ : ∀ n h, U h → σ n h ≠ b) : ∀ n h, U h → still L σ U (n + 1) h = 1
  | 0, h, hh => by rw [still_one, ite_eq_left hh]
  | n + 1, h, hh => by
    rw [still_succ, ← L.one h (σ (n + 1) h)]
    exact sum_congr rfl fun o _ => by rw [still_never hU hσ n _ ((hU _ _ _).2 ⟨hh, hσ _ _ hh⟩), mul_one]

/-- Where `b` is good, each act that leaves it untried costs `Δ`. -/
lemma still_costs (hU : ∀ h a o, U (L.next h a o) ↔ U h ∧ a ≠ b) {Δ : ℝ} (hΔ : 0 ≤ Δ) {e : ℕ → H → ℝ} (e0 : ∀ n h, 0 ≤ e n h) (he : ∀ n h, U h → α n h ≠ b → Δ ≤ e n h) : ∀ (n : ℕ) h, Δ * n * still L α U (n + 1) h ≤ toll L α e (n + 1) h
  | 0, h => by simpa using toll_nonneg (L := L) (σ := α) e0 1 h
  | n + 1, h => by
    have go := fun h a o h2 => ((hU h a o).1 h2).1
    by_cases hh : U h
    · by_cases ha : α (n + 1) h = b
      · have : still L α U (n + 2) h = 0 := by
          rw [still_succ]; exact sum_eq_zero fun o _ => by rw [still_gone go n _ fun h1 => ((hU _ _ _).1 h1).2 ha, mul_zero]
        rw [this, mul_zero]; exact toll_nonneg e0 _ _
      · have h1 := he _ _ hh ha
        have h2 := still_le (L := L) (α := α) (U := U) (n + 1) h
        have h3 : Δ * n * still L α U (n + 2) h ≤ ∑ o, L.p h (α (n + 1) h) o * toll L α e (n + 1) (L.next h (α (n + 1) h) o) := by
          rw [still_succ, mul_sum]
          refine sum_le_sum fun o _ => ?_
          have := mul_le_mul_of_nonneg_left (still_costs hU hΔ e0 he n (L.next h (α (n + 1) h) o)) (L.nn h (α (n + 1) h) o); linarith
        rw [toll]; push_cast
        have h4 := mul_le_mul_of_nonneg_left h2 hΔ
        linarith
    · rw [still_gone go _ _ hh, mul_zero]; exact toll_nonneg e0 _ _

/-- **`C` is dear for a memory that tells what was tried.** Two worlds that differ only in what `b` does. `m` tells whether `b` was ever tried. In the first `σ` leaves `b` alone, as is best where `b` is worthless. In the second each act that leaves `b` untried costs `Δ` against the best. An agent that lacks `R` to the best in the second has `C ≥ Δ N / R` against `σ` in the first. -/
theorem untried [Fintype A] [Nonempty A] [Fintype M] [DecidableEq M] (hn : ∀ h a o, L₁.next h a o = L₂.next h a o) (hU : ∀ h a o, U (L₁.next h a o) ↔ U h ∧ a ≠ b) (hp : ∀ h a o, a ≠ b → L₁.p h a o = L₂.p h a o)
    {m : H → M} {f : M → Bool} (hf : ∀ h, f (m h) = decide (U h)) (hσ : ∀ n h, U h → σ n h ≠ b) {Δ : ℝ} (hΔ : 0 ≤ Δ) (he : ∀ n h, U h → α n h ≠ b → Δ ≤ price L₂ (best L₂) n h (α n h))
    {N : ℕ} {h₀ : H} (h0 : U h₀) {C : ℝ} (hC : ∀ n μ, meets L₁ σ m (N + 1) h₀ n μ ≤ C * meets L₁ α m (N + 1) h₀ n μ) :
    Δ * N ≤ C * (best L₂ (N + 1) h₀ - earn L₂ α (N + 1) h₀) := by
  have fm : f ∘ m = fun h => decide (U h) := funext hf
  have h1 := coarser f hC 0 true
  rw [fm] at h1
  have h2 : 1 ≤ C * still L₁ α U (N + 1) h₀ := (still_never hU hσ N h₀ h0).symm.le.trans h1
  have hU' : ∀ h a o, U (L₂.next h a o) ↔ U h ∧ a ≠ b := fun h a o => by rw [← hn]; exact hU h a o
  have h3 := still_costs (α := α) hU' hΔ (fun n h => (best_top (L := L₂)).2 n h (α n h)) he N h₀
  rw [toll_price (L := L₂) (π := α) (Φ := best L₂) (fun h => (best_top (L := L₂)).1 h), ← still_same hn hU hp] at h3
  have q0 := still_nonneg (L := L₁) (α := α) (U := U) (N + 1) h₀
  have c0 : 0 ≤ C := by
    by_contra hc; have := mul_nonpos_of_nonpos_of_nonneg (not_le.1 hc).le q0; linarith
  have h4 := mul_le_mul_of_nonneg_left h3 c0
  have h5 := mul_le_mul_of_nonneg_left h2 (mul_nonneg hΔ (Nat.cast_nonneg N : (0 : ℝ) ≤ N))
  linarith
end Untried

section Half
/-- The room behind a door that opens half of the times one pushes. -/
noncomputable def half : Life Bool Bool Bool := ⟨fun _ _ _ => 1 / 2, fun i a o => i || (a && o), fun _ _ _ => 0, fun _ _ _ => by norm_num, fun _ _ => by simp⟩

/-- **A push that fails counts.** -/
theorem failed {b : ℕ → Bool → ℕ} (hb : Changes half shy bold b) : ∀ n, n ≤ b n false
  | 0 => Nat.zero_le _
  | n + 1 => by
    rcases hb.count n false with h | h
    · have := h fun i => if i then 1 else 0
      norm_num [step, half, shy, bold] at this
    · have h1 : b n false < b (n + 1) false := h false
      have := failed hb n; omega
end Half

section Off
variable {H A O : Type*} [Fintype O] [Fintype A] [Nonempty A] [DecidableEq A] {L : Life H A O} {α σ : ℕ → H → A} {ε : ℝ} {h0 : 0 ≤ ε} {h1 : ε ≤ 1}

/-- **Only what comes off counts**: beside the outcomes that use up a change, the other's act leads nowhere more often than the own does. -/
structure Off (L : Life H A O) (α σ : ℕ → H → A) (b : ℕ → H → ℕ) : Prop where
  keep : ∀ n h a o, b n (L.next h a o) ≤ b (n + 1) h
  count : ∀ n h (f : H → ℝ), (∀ x, 0 ≤ f x) → step L h (σ n h) f ≤ step L h (α n h) f + ∑ o, if b n (L.next h (σ n h) o) < b (n + 1) h then L.p h (σ n h) o * f (L.next h (σ n h) o) else 0

lemma Off.of {b : ℕ → H → ℕ} (hb : Changes L α σ b) : Off L α σ b := ⟨hb.keep, fun n h f hf => by
  rcases hb.count n h with h1 | h1
  · rw [h1]; exact le_add_of_nonneg_right (sum_nonneg fun o _ => by split_ifs; exacts [mul_nonneg (L.nn _ _ _) (hf _), le_rfl])
  · simp only [h1, ite_true]; exact le_add_of_nonneg_left (sum_nonneg fun o _ => mul_nonneg (L.nn _ _ _) (hf _))⟩

/-- `met`, by changes that come off. -/
theorem met_off {b : ℕ → H → ℕ} (hb : Off L α σ b) (hε : 0 < ε) {f : ℕ → H → ℝ} (hf : ∀ n h, 0 ≤ f n h) : ∀ n h,
    toll (shake L ε h0 h1) σ f n h ≤ (Fintype.card A / ε) ^ b n h * toll (shake L ε h0 h1) α f n h
  | 0, h => by simp [toll]
  | n + 1, h => by
    have hA := card_pos' (A := A)
    have hA1 : (1 : ℝ) ≤ Fintype.card A := by exact_mod_cast Fintype.card_pos
    set r : ℝ := Fintype.card A / ε with hr
    have r1 : 1 ≤ r := by rw [hr, one_le_div hε]; linarith
    have rε : r * (ε / Fintype.card A) = 1 := by rw [hr]; field_simp
    set S := shake L ε h0 h1
    set B := b (n + 1) h with hB
    set T := toll S α f n with hT
    set s := σ n h with hs
    have T0 : ∀ x, 0 ≤ T x := toll_nonneg hf n
    have ih : ∀ x, toll S σ f n x ≤ r ^ b n x * T x := fun x => met_off hb hε hf n x
    have q0 : 0 ≤ ε / Fintype.card A := div_nonneg h0 hA.le
    have rB : 0 ≤ r ^ B := by positivity
    have e : ∀ τ a, ∑ x, S.p h a x * toll S τ f n (S.next h a x) = (1 - ε) * step L h a (toll S τ f n) + ε / Fintype.card A * ∑ b, step L h b (toll S τ f n) := fun τ a => shake_sum h a fun b o => toll S τ f n (L.next h b o)
    -- what the changes that come off are worth
    set X := ∑ o, if b n (L.next h s o) < B then L.p h s o * T (L.next h s o) else 0 with hX
    have X0 : 0 ≤ X := sum_nonneg fun o _ => by split_ifs; exacts [mul_nonneg (L.nn _ _ _) (T0 _), le_rfl]
    have all : ∀ a, step L h a (toll S σ f n) ≤ r ^ B * step L h a T := fun a => by
      rw [step, step, mul_sum]
      refine sum_le_sum fun o _ => ?_
      have := mul_le_mul_of_nonneg_left ((ih (L.next h a o)).trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ r1 (hb.keep n h a o)) (T0 _))) (L.nn h a o)
      linarith
    -- at the other's own act: what comes off counts `1 / r` of that
    have own : step L h s (toll S σ f n) ≤ r ^ B * step L h s T - r ^ B * X + r ^ B * (ε / Fintype.card A) * X := by
      rw [step, step, hX, mul_sum, mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
      refine sum_le_sum fun o _ => ?_
      have pn := L.nn h s o
      split_ifs with hd
      · obtain ⟨j, hj⟩ : ∃ j, B = j + 1 := ⟨B - 1, by omega⟩
        have h2 := mul_le_mul_of_nonneg_left ((ih (L.next h s o)).trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ r1 (show b n (L.next h s o) ≤ j by omega)) (T0 _))) pn
        have h3 : r ^ B * (ε / Fintype.card A) = r ^ j := by rw [hj, pow_succ, mul_assoc, rε, mul_one]
        rw [h3]; linarith
      · have h2 := mul_le_mul_of_nonneg_left ((ih (L.next h s o)).trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ r1 (hb.keep n h s o)) (T0 _))) pn
        linarith
    have cnt := mul_le_mul_of_nonneg_left (hb.count n h T T0) rB
    rw [← hB, ← hs, ← hX] at cnt
    rw [toll, toll, e, e, mul_add]
    refine add_le_add (le_mul_of_one_le_left (hf _ _) (one_le_pow₀ r1)) ?_
    have rest := sum_le_sum fun a (_ : a ∈ univ.erase s) => all a
    rw [← mul_sum] at rest
    rw [← hs, ← add_sum_erase univ (fun a => step L h a (toll S σ f n)) (mem_univ s), ← add_sum_erase univ (fun a => step L h a T) (mem_univ s)]
    have h2 := mul_le_mul_of_nonneg_left own (sub_nonneg.2 h1)
    have h3 := mul_le_mul_of_nonneg_left own q0
    have h4 := mul_le_mul_of_nonneg_left rest q0
    have h5 := mul_le_mul_of_nonneg_left cnt (sub_nonneg.2 h1)
    -- the change costs `(1 - ε + ε / |A|) (ε / |A|)` of it, and a drawn act gives `ε / |A|`
    have c1 : 1 - ε + ε / Fintype.card A ≤ 1 := by have : ε / Fintype.card A ≤ ε := div_le_self h0 hA1
                                                   linarith
    have h6 := mul_le_mul_of_nonneg_right c1 (mul_nonneg q0 (mul_nonneg rB X0))
    linarith

/-- The door that opens half of the times counts once. -/
theorem door_once : Off half shy bold fun _ i => if i then 0 else 1 where
  keep n i a o := by cases i <;> cases a <;> cases o <;> simp [half]
  count n i f hf := by
    have := hf false
    cases i <;> simp [step, half, shy, bold] <;> linarith [hf false, hf true]
end Off

section Mixed
variable {H A O M : Type*} [Fintype O] [DecidableEq M] {L : Life H A O} {α σ : ℕ → H → A} {m : H → M}

/-- **A life without a break**: if what the memory holds after an act is, from any record and by any act, at most `C` times as likely as from any other and by any other, then `C` does for the whole life, whatever its length and whatever the two agents do. -/
theorem mixed {C : ℝ} (hC : 1 ≤ C) (h : ∀ x y a a' μ, ∑ o, L.p x a o * (if m (L.next x a o) = μ then 1 else 0) ≤ C * ∑ o, L.p y a' o * (if m (L.next y a' o) = μ then 1 else 0)) (N : ℕ) (h₀ : H) (n : ℕ) (μ : M) :
    meets L σ m N h₀ n μ ≤ C * meets L α m N h₀ n μ := by
  have none : ∀ (τ : ℕ → H → A) K x, K ≤ n → toll L τ (fun n' h => if n' = n ∧ m h = μ then (1 : ℝ) else 0) K x = 0 := fun τ K => by
    induction K with
    | zero => intro _ _; rfl
    | succ K ih => intro x hK; rw [toll]; simp only [ih _ (by omega), mul_zero, sum_const_zero, add_zero]; simp; omega
  have one : ∀ (τ : ℕ → H → A) x, toll L τ (fun n' h => if n' = n ∧ m h = μ then (1 : ℝ) else 0) (n + 1) x = if m x = μ then 1 else 0 := fun τ x => by
    rw [toll]; simp only [none τ n _ le_rfl, mul_zero, sum_const_zero, add_zero, true_and]
  have more : ∀ K x y, toll L σ (fun n' h => if n' = n ∧ m h = μ then (1 : ℝ) else 0) (n + 2 + K) x ≤ C * toll L α (fun n' h => if n' = n ∧ m h = μ then (1 : ℝ) else 0) (n + 2 + K) y := fun K => by
    induction K with
    | zero =>
      intro x y
      rw [Nat.add_zero, toll, toll]; simp only [one]
      simpa using h x y (σ (n + 1) x) (α (n + 1) y) μ
    | succ K ih =>
      intro x y
      rw [← Nat.add_assoc, toll, toll]
      have z : ¬(n + 2 + K = n) := by omega
      simp only [z, false_and, ite_false, zero_add]
      set P := toll L σ (fun n' h => if n' = n ∧ m h = μ then (1 : ℝ) else 0) (n + 2 + K)
      set Q := toll L α (fun n' h => if n' = n ∧ m h = μ then (1 : ℝ) else 0) (n + 2 + K)
      calc _ = ∑ o', L.p y (α (n + 2 + K) y) o' * ∑ o, L.p x (σ (n + 2 + K) x) o * P (L.next x (σ (n + 2 + K) x) o) := by rw [← sum_mul, L.one, one_mul]
        _ ≤ ∑ o', L.p y (α (n + 2 + K) y) o' * (C * Q (L.next y (α (n + 2 + K) y) o')) := sum_le_sum fun o' _ => mul_le_mul_of_nonneg_left (by
            calc _ ≤ ∑ o, L.p x (σ (n + 2 + K) x) o * (C * Q (L.next y (α (n + 2 + K) y) o')) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih _ _) (L.nn _ _ _)
              _ = _ := by rw [← sum_mul, L.one, one_mul]) (L.nn _ _ _)
        _ = _ := by rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
  rcases Nat.lt_or_ge n N with hN | hN
  · rcases Nat.lt_or_ge (n + 1) N with hN' | hN'
    · obtain ⟨K, rfl⟩ := Nat.exists_eq_add_of_le hN'
      exact more K h₀ h₀
    · obtain rfl : N = n + 1 := by omega
      rw [meets, meets, one, one]; split_ifs <;> linarith
  · rw [meets, meets, none σ N _ hN, none α N _ hN, mul_zero]
end Mixed

end Checks
end ActByAct
end Bamdp

#print axioms Bamdp.ActByAct.Checks.written
#print axioms Bamdp.ActByAct.Checks.written_bound
#print axioms Bamdp.ActByAct.Checks.untried
#print axioms Bamdp.ActByAct.Checks.failed
#print axioms Bamdp.ActByAct.Checks.met_off
#print axioms Bamdp.ActByAct.Checks.door_once
#print axioms Bamdp.ActByAct.Checks.mixed
