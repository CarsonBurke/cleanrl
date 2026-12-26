import BamdpPlans

/-!
# Signs of progress: how much a broken promise can cost

`BamdpPlans` charges a broken promise with `p` for each episode of its phase. How long that can be was assumed. Here it is derived, or shown to be out of reach. `BamdpFinds` gets rid of the question by claiming only what an episode at a find pays; this file is for a rule that compares pay to come, and says when a course can be broken off early.

**The account.** `account`: the loss is the sum of the errors on the own path (what was foretold for the episode less what it paid, and the state that was foretold less the one that came), and at each refresh what the state in hand falls in worth, measured against the pay that an episode of life is worth.

**Three cases.**
1. *It is known what progress is worth*, `H` of the state, and only the speed of progress must be learned (`stretch`, `worth_known`). Then the refresh term is gone. The loss is the learning term and at most the worth of what progress there can be. No assumption on when surprises come. Instance with nothing assumed: `ladder` (`Y` rungs, speeds unknown).
2. *It must be learned, but no memory claims more than `S` more for one state in play than for another.* Then a refresh costs at most `2 S`, not the time that is left (`signs`). `pace` is why: such claims have a common pace, and only the differences can break. `S = p D` if in truth at most `D` episodes lead from each state to any other or to one that is claimed as much (`regained`, `span_true`). `signs_linear`: one linear memory foretells pay and signs, and a unit of sign is worth at most `λ`:
   the loss is at most `2 β (1 + Σ λ) √(N e^ℓ (v + X) room) + 2 S (refreshes + 1)`. `S` and `λ` are assumed there of what the memory claims, not of the truth alone. `signs_counted`: for signs that are 0 or 1 no slope need be assumed, `λ = S`. Instance with nothing assumed: `path` (`X` steps, neither the wants that move on nor the pays known).
3. *It is not known and there is no other hold.* Then signs do not help: `BamdpFinds.building_needed`. Each practice shows, everybody foretells progress without error, and still `(K - 1) M` are lost by any rule.
So the weakest condition is not that signs come before the pay. It is that one knows what they are worth, or that no state is worth more than a bounded amount over another. The second does not turn broken promises into a learning term. It bounds each by `2 S`, and nothing shows that this many are needed.

**What was computed** (seed 1).
* The noisy lives of `BamdpPlans`, 2 wants, `N` = 10, 20, 40, 80, 6 lives each (job 47061). Neither term explains the loss there. Own widths alone are 2.6, 1.6, 1.0, .6 times the best plan, the bounded differences over 10 to 25 refreshes 3.2, 4.6, 6.4, 8.9 times. So the bound is many times the whole life. The real loss is .23 to .52 of the best plan. In the account errors are of about its size, and two larger terms, worth misjudged and time undervalued, nearly cancel (`N = 80`: .33 + .97 - .96).
  With progress seen, errors halve, but the loss is .29 to .39, not clearly less.
* `path` (job 47123): no violation in 24 settings; the bound is 1,101 to 27,787 where the loss is 1.3 to 20 for little noise in the memory (`v = .01`). `ladder`: none in 1,000 lives, loss 2.8 to 11 against 56 to 822.

**HalfCheetah** (recorded lives and forks, seed 1, jobs 47062, 47086, 47104, 47109; nothing new was trained). The sign that would play progress is the change of forward pitch in one episode. It is seen within about 10,000 own steps of practice (.8 to about 70 ranges). A bounded and known slope from it to pay is not supported. Within a life the slope of the net pay on the change is -12 to +52 per range below 80 ranges and -20 to +43 above;
at the same change, 80 ranges, the want was paid 2,600 to 5,700; three lives of 5,500 to 6,700 own steps and one more never reached .9 of what the pay policy makes. For the other wants the change says almost nothing (correlation .24), and most do not move. Less drag before the pitch moves came in 7 of 7 lives that took it up, but also in 58 of 103 wants that never moved. So this is case 3 until pitch itself pays, and a rule may not break off or go on by such a sign as if its worth were known.

What it does not say.
* `Follows` and `Climbs` ask for memories within their widths. That holds without noise (`path`, `ladder`); with noise it is assumed here.
* Whether signs can lower the order of the loss in case 2 is not settled. The lower bound is for case 3 only.
No claim that anything here is new. A bounded difference between states and a way back are the span and the diameter of average-pay control (UCRL2, REGAL), and `told` is shaping by a potential. From memory, no source was looked up.
-/

open Finset
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Signs
open Plans

/-! ### The account: errors on the own path, and the worth of what is in hand -/

section Account
variable {Z : Type*} {U : ℕ → ℕ → Z → ℝ} {ρ : ℕ → ℝ} {τ : ℕ → ℕ} {x : ℕ → Z} {g err : ℕ → ℝ} {N : ℕ}

/-- What memory `s` says the state `z` is worth, with `n` episodes to go: its claim less the pace `ρ s` for the time left. -/
def worth (U : ℕ → ℕ → Z → ℝ) (ρ : ℕ → ℝ) (s n : ℕ) (z : Z) : ℝ := U s n z - ρ s * n

/-- At a refresh: by how much the state in hand is worth less to the new memory than to the old one. -/
noncomputable def drop (U : ℕ → ℕ → Z → ℝ) (ρ : ℕ → ℝ) (τ : ℕ → ℕ) (x : ℕ → Z) (N t : ℕ) : ℝ :=
  if τ (t + 1) = t + 1 then worth U ρ (τ t) (N - (t + 1)) (x (t + 1)) - worth U ρ (t + 1) (N - (t + 1)) (x (t + 1)) else 0

/-- **The account.** `U s n z`: pay in `n` episodes from state `z` that the memory of time `s` holds possible. `close`: the pay of an episode and the claim from the state that was reached fall short of the claim before it by at most `err`.
Then what the paces promised is lost only by these errors on the own path and by drops of the worth of the state in hand. When a surprise comes does not matter, nor how long a phase was. -/
theorem account (h0 : τ 0 = 0) (hτ : ∀ t, τ (t + 1) = τ t ∨ τ (t + 1) = t + 1) (zero : ∀ s z, U s 0 z = 0)
    (close : ∀ t < N, U (τ t) (N - t) (x t) ≤ g t + U (τ t) (N - (t + 1)) (x (t + 1)) + err t) :
    ∑ t ∈ range N, ρ (τ t) + worth U ρ 0 N (x 0) ≤ ∑ t ∈ range N, g t + ∑ t ∈ range N, err t + ∑ t ∈ range N, drop U ρ τ x N t := by
  have key : ∀ n ≤ N, ∑ t ∈ range n, ρ (τ t) + worth U ρ 0 N (x 0) ≤ ∑ t ∈ range n, g t + ∑ t ∈ range n, err t + ∑ t ∈ range n, drop U ρ τ x N t + worth U ρ (τ n) (N - n) (x n) := fun n => by
    induction n with
    | zero => intro _; simp [h0]
    | succ n ih =>
      intro hn
      have h1 := ih (by omega)
      have h2 := close n (by omega)
      have h3 : worth U ρ (τ n) (N - n) (x n) + ρ (τ n) ≤ g n + err n + worth U ρ (τ n) (N - (n + 1)) (x (n + 1)) := by
        have : ((N - n : ℕ) : ℝ) = ((N - (n + 1) : ℕ) : ℝ) + 1 := by rw [← Nat.cast_succ]; congr 1; omega
        simp only [worth, this]; linarith
      have h4 : worth U ρ (τ n) (N - (n + 1)) (x (n + 1)) ≤ drop U ρ τ x N n + worth U ρ (τ (n + 1)) (N - (n + 1)) (x (n + 1)) := by
        by_cases hr : τ (n + 1) = n + 1
        · rw [drop, ite_eq_left hr, hr]; linarith
        · rw [drop, ite_eq_right hr, (hτ n).resolve_right hr, zero_add]
      simp only [sum_range_succ]; linarith
  have := key N le_rfl
  have e : worth U ρ (τ N) (N - N) (x N) = 0 := by simp [worth, zero]
  linarith
end Account

/-! ### A pace exists as soon as no state is worth more than `S` over another -/

section Pace
variable {Z : Type*} {U : ℕ → Z → ℝ} {p S : ℝ} {N : ℕ}

/-- Claims that are built episode by episode. `one`: an episode pays between 0 and `p`. `step`: if with `n` to go never more than `c` is claimed over `m` to go, the same holds after one episode before each. Any maximum over wants and over credible outcomes, with or without chance, is of this kind. -/
structure Claims (p : ℝ) (U : ℕ → Z → ℝ) : Prop where
  zero : ∀ z, U 0 z = 0
  one : ∀ z, 0 ≤ U 1 z ∧ U 1 z ≤ p
  step : ∀ n m c, (∀ z, U n z ≤ U m z + c) → ∀ z, U (n + 1) z ≤ U (m + 1) z + c

namespace Claims
variable (C : Claims p U)
include C

lemma more : ∀ n z, U n z ≤ U (n + 1) z
  | 0, z => by rw [C.zero]; exact (C.one z).1
  | n + 1, z => by simpa using C.step n (n + 1) 0 (fun z => by simpa using more n z) z

lemma less : ∀ n z, U (n + 1) z ≤ U n z + p
  | 0, z => by have := C.zero z; have := (C.one z).2; simp only [zero_add]; linarith
  | n + 1, z => C.step (n + 1) n p (less n) z

lemma steps {n m : ℕ} {c : ℝ} (h : ∀ z, U n z ≤ U m z + c) : ∀ j z, U (n + j) z ≤ U (m + j) z + c
  | 0, z => h z
  | j + 1, z => C.step _ _ c (steps h j) z

lemma nonneg : ∀ n z, 0 ≤ U n z
  | 0, z => (C.zero z).ge
  | n + 1, z => (nonneg n z).trans (C.more n z)

lemma le (n : ℕ) (z : Z) : U n z ≤ p * n := by
  induction n with
  | zero => simp [C.zero]
  | succ n ih => push_cast; linarith [C.less n z]

lemma less_many (n i : ℕ) (z : Z) : U (n + i) z ≤ U n z + p * i := by
  induction i with
  | zero => simp
  | succ i ih => push_cast; have := C.less (n + i) z; rw [← add_assoc]; linarith

lemma mono {n m : ℕ} (h : n ≤ m) (z : Z) : U n z ≤ U m z := monotone_nat_of_le_succ (fun n => C.more n z) h

lemma times_le {n : ℕ} {u : ℝ} (hu : ∀ z, U n z ≤ u) : ∀ j z, U (j * n) z ≤ j * u
  | 0, z => by simp [C.zero]
  | j + 1, z => by
    have h := C.steps (n := n) (m := 0) (c := u) (fun z => by rw [C.zero, zero_add]; exact hu z) (j * n) z
    rw [zero_add] at h
    rw [show (j + 1) * n = n + j * n by ring]; push_cast; linarith [times_le hu j z]

lemma le_times {n : ℕ} {l : ℝ} (hl : ∀ z, l ≤ U n z) : ∀ j z, j * l ≤ U (j * n) z
  | 0, z => by simp [C.zero]
  | j + 1, z => by
    have h := C.steps (n := 0) (m := n) (c := -l) (fun z => by rw [C.zero]; linarith [hl z]) (j * n) z
    rw [zero_add] at h
    rw [show (j + 1) * n = n + j * n by ring]; push_cast; linarith [le_times hl j z]

/-- **Pace.** If for up to `N` episodes no state is worth more than `S` over another, the claims are one pace times the time left, up to `S`. -/
theorem pace [Nonempty Z] (span : ∀ n ≤ N, ∀ z z', U n z ≤ U n z' + S) : ∃ ρ, ∀ n ≤ N, ∀ z, |U n z - ρ * n| ≤ S := by
  have a1 : ∀ n, BddAbove (Set.range (U n)) := fun n => ⟨p * n, by rintro _ ⟨z, rfl⟩; exact C.le n z⟩
  have a0 : ∀ n, BddBelow (Set.range (U n)) := fun n => ⟨0, by rintro _ ⟨z, rfl⟩; exact C.nonneg n z⟩
  set u := fun n => ⨆ z, U n z
  set l := fun n => ⨅ z, U n z
  have hu : ∀ n z, U n z ≤ u n := fun n z => le_ciSup (a1 n) z
  have hl : ∀ n z, l n ≤ U n z := fun n z => ciInf_le (a0 n) z
  have cross : ∀ m n : ℕ, m * l n ≤ n * u m := fun m n => by
    have z := Classical.arbitrary Z
    refine (C.le_times (hl n) m z).trans ?_
    rw [mul_comm]; exact C.times_le (hu m) n z
  have osc : ∀ n ≤ N, u n ≤ l n + S := fun n hn => ciSup_le fun z => by
    have : U n z - S ≤ l n := le_ciInf fun z' => by linarith [span n hn z z']
    linarith
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · refine ⟨0, fun n hn z => ?_⟩
    have z' := z
    have := span 0 le_rfl z z
    rw [Nat.le_zero.1 hn, C.zero]; simp; linarith
  obtain ⟨k, hk, hρ⟩ := exists_max_image (Icc 1 N) (fun n => l n / n) ⟨1, mem_Icc.2 ⟨le_rfl, hN⟩⟩
  have hk0 : (0 : ℝ) < k := by exact_mod_cast (mem_Icc.1 hk).1
  refine ⟨l k / k, fun n hn z => ?_⟩
  have h1 : l n ≤ l k / k * n := by
    rcases Nat.eq_zero_or_pos n with rfl | h
    · have := hl 0 z; rw [C.zero] at this; simpa using this
    · have := hρ n (mem_Icc.2 ⟨h, hn⟩)
      have hn0 : (0 : ℝ) < n := by exact_mod_cast h
      rwa [div_le_iff₀ hn0] at this
  have h2 : l k / k * n ≤ u n := by
    have := cross n k
    rw [div_mul_eq_mul_div, div_le_iff₀ hk0]; linarith
  have := osc n hn
  exact abs_le.2 ⟨by linarith [hl n z], by linarith [hu n z]⟩
end Claims

/-- **What is in hand is worth no more than the time it truly takes to regain it.** `cred`: what truly happens is among what is held possible. If from any state a true course of at most `D` episodes leads to one that is claimed to be as good as `z`, no state is worth more than `p D` over another. The claims themselves need nothing else. -/
theorem regained {A : Type*} {L : Learner Z A} {q : Z → A → ℝ} {D : ℕ} (C : Claims p U) (hp : 0 ≤ p) (cred : ∀ n z, ∀ a ∈ L.menu z, q z a + U n (L.mv z a) ≤ U (n + 1) z) (h0 : ∀ z a, 0 ≤ q z a)
    (back : ∀ z z', ∃ i ≤ D, ∃ h : ℕ → A, (∀ t < i, h t ∈ L.menu (way L z' h t)) ∧ ∀ n ≤ N, U n z ≤ U n (way L z' h i)) : ∀ n ≤ N, ∀ z z', U n z ≤ U n z' + p * D := fun n hn z z' => by
  obtain ⟨i, hi, h, ok, up⟩ := back z z'
  have go : ∀ j ≤ i, ∀ m, U m (way L z' h j) ≤ U (m + j) z' := fun j => by
    induction j with
    | zero => intro _ m; exact le_rfl
    | succ j ih =>
      intro hj m
      have h1 := cred m _ _ (ok j (by omega))
      have h2 := ih (by omega) (m + 1)
      rw [show m + (j + 1) = m + 1 + j by ring]
      change U m (L.mv (way L z' h j) (h j)) ≤ _
      linarith [h0 (way L z' h j) (h j)]
  have hD : p * i ≤ p * D := mul_le_mul_of_nonneg_left (by exact_mod_cast hi) hp
  rcases le_total i n with hin | hin
  · obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hin
    linarith [up _ hn, C.less_many m i (way L z' h i), go i le_rfl m]
  · have : p * n ≤ p * i := mul_le_mul_of_nonneg_left (by exact_mod_cast hin) hp
    linarith [C.le n z, C.nonneg n z']
end Pace

/-! ### The loss, with no assumption on when surprises come -/

/-- **Broken promises cost the way back, not the time left.** Claims `U s` of each memory on the states `R s` that it holds possible, the own ones among them; `span`: to no memory is one of its states worth more than `S` over another; `close`: errors `err` on the own path; `Q`: anything that all memories hold possible, such as the pay of the best plan.
Then the loss is at most the errors and `2 S` for each refresh and one more. Neither the length of a phase nor when a surprise comes nor the time left is in it. -/
theorem signs {Z : Type*} {U : ℕ → ℕ → Z → ℝ} {R : ℕ → Set Z} {τ : ℕ → ℕ} {x : ℕ → Z} {g err : ℕ → ℝ} {N : ℕ} {p S Q : ℝ} (own : ∀ s ≤ N, ∀ t ≤ N, x t ∈ R s) (C : ∀ s ≤ N, Claims p fun n (z : R s) => U s n z)
    (span : ∀ s ≤ N, ∀ n ≤ N, ∀ z ∈ R s, ∀ z' ∈ R s, U s n z ≤ U s n z' + S)
    (h0 : τ 0 = 0) (hτ : ∀ t, τ (t + 1) = τ t ∨ τ (t + 1) = t + 1) (close : ∀ t < N, U (τ t) (N - t) (x t) ≤ g t + U (τ t) (N - (t + 1)) (x (t + 1)) + err t) (hQ : ∀ s ≤ N, Q ≤ U s N (x 0)) :
    Q ≤ ∑ t ∈ range N, g t + ∑ t ∈ range N, err t + 2 * S * (((range N).filter fun t => τ (t + 1) = t + 1).card + 1) := by
  have le : ∀ t, τ t ≤ t := fun t => by
    induction t with
    | zero => exact h0.le
    | succ t ih => rcases hτ t with h | h <;> omega
  -- outside `s ≤ N` the claims play no part
  let U' : ℕ → ℕ → Z → ℝ := fun s n z => if s ≤ N ∧ n ≠ 0 then U s n z else 0
  have e : ∀ s ≤ N, ∀ n, ∀ t ≤ N, U' s n (x t) = U s n (x t) := fun s hs n t ht => by
    simp only [U', hs, true_and, ne_eq]
    split_ifs with h
    · rw [h]; exact ((C s hs).zero ⟨x t, own s hs t ht⟩).symm
    · rfl
  have ex : ∀ s, ∃ ρ, s ≤ N → ∀ n ≤ N, ∀ t ≤ N, |U s n (x t) - ρ * n| ≤ S := fun s => by
    by_cases hs : s ≤ N
    · have : Nonempty (R s) := ⟨⟨x 0, own s hs 0 (Nat.zero_le _)⟩⟩
      obtain ⟨ρ, h⟩ := (C s hs).pace fun n hn z z' => span s hs n hn z z.2 z' z'.2
      exact ⟨ρ, fun _ n hn t ht => h n hn ⟨x t, own s hs t ht⟩⟩
    · exact ⟨0, fun h => absurd h hs⟩
  choose ρ hρ using ex
  have hS : 0 ≤ S := by have o := own 0 (Nat.zero_le _) 0 (Nat.zero_le _); have := span 0 (Nat.zero_le _) 0 (Nat.zero_le _) _ o _ o; linarith
  have h1 := account (U := U') (ρ := ρ) (x := x) (g := g) (err := err) (N := N) h0 hτ (fun s z => by simp [U']) fun t ht => by
    rw [e _ ((le t).trans ht.le) _ t ht.le, e _ ((le t).trans ht.le) _ (t + 1) ht]; exact close t ht
  have h2 : ∑ t ∈ range N, drop U' ρ τ x N t ≤ 2 * S * ((range N).filter fun t => τ (t + 1) = t + 1).card := by
    calc _ ≤ ∑ t ∈ range N, if τ (t + 1) = t + 1 then 2 * S else 0 := sum_le_sum fun t ht => by
          have ht := mem_range.1 ht
          rw [drop]; split_ifs with h
          · have a := (abs_le.1 (hρ (τ t) ((le t).trans ht.le) (N - (t + 1)) (Nat.sub_le _ _) (t + 1) ht)).2
            have b := (abs_le.1 (hρ (t + 1) ht (N - (t + 1)) (Nat.sub_le _ _) (t + 1) ht)).1
            simp only [worth, e _ ((le t).trans ht.le) _ (t + 1) ht, e (t + 1) ht _ (t + 1) ht]; linarith
          · exact le_rfl
      _ = _ := by rw [← sum_filter, sum_const, nsmul_eq_mul, mul_comm]
  have h3 : -S ≤ worth U' ρ 0 N (x 0) := by rw [worth, e 0 (Nat.zero_le _) _ 0 (Nat.zero_le _)]; exact (abs_le.1 (hρ 0 (Nat.zero_le _) N le_rfl 0 (Nat.zero_le _))).1
  have h4 : Q ≤ ∑ t ∈ range N, ρ (τ t) + S := by
    have a : ∀ t ≤ N, Q - S ≤ ρ (τ t) * N := fun t ht => by
      have := (abs_le.1 (hρ (τ t) ((le t).trans ht) N le_rfl 0 (Nat.zero_le _))).2
      linarith [hQ (τ t) ((le t).trans ht)]
    rcases Nat.eq_zero_or_pos N with rfl | hN
    · have := a 0 le_rfl; simp at this ⊢; linarith
    · have hN0 : (0 : ℝ) < N := by exact_mod_cast hN
      have b := sum_le_sum fun t (ht : t ∈ range N) => a t (mem_range.1 ht).le
      rw [sum_const, card_range, nsmul_eq_mul, ← sum_mul, mul_comm] at b
      linarith [le_of_mul_le_mul_right b hN0]
  linarith

/-! ### Claims over credible next states -/

section Foresee
variable {Z A : Type*} {menu : Z → Finset A} {ne : ∀ z, (menu z).Nonempty} {r : Z → A → ℝ} {B : Z → A → Set Z} {p : ℝ}

/-- Largest pay in `n` episodes, if an episode of `a` in state `z` can pay up to `r z a` and can lead to any state in `B z a`. -/
noncomputable def foresee (menu : Z → Finset A) (ne : ∀ z, (menu z).Nonempty) (r : Z → A → ℝ) (B : Z → A → Set Z) : ℕ → Z → ℝ
  | 0, _ => 0
  | n + 1, z => (menu z).sup' (ne z) fun a => r z a + sSup (foresee menu ne r B n '' B z a)

lemma foresee_le (hp : ∀ z, ∀ a ∈ menu z, r z a ≤ p) (hB : ∀ z a, (B z a).Nonempty) : ∀ n z, foresee menu ne r B n z ≤ p * n
  | 0, z => by simp [foresee]
  | n + 1, z => sup'_le _ _ fun a ha => by
      have : sSup (foresee menu ne r B n '' B z a) ≤ p * n := csSup_le ((hB z a).image _) (by rintro _ ⟨y, -, rfl⟩; exact foresee_le hp hB n y)
      push_cast; linarith [hp z a ha]

lemma foresee_bdd (hp : ∀ z, ∀ a ∈ menu z, r z a ≤ p) (hB : ∀ z a, (B z a).Nonempty) (n : ℕ) (z : Z) (a : A) : BddAbove (foresee menu ne r B n '' B z a) :=
  ⟨p * n, by rintro _ ⟨y, -, rfl⟩; exact foresee_le hp hB n y⟩

/-- What is credible is claimed. -/
lemma le_foresee (hp : ∀ z, ∀ a ∈ menu z, r z a ≤ p) (hB : ∀ z a, (B z a).Nonempty) (n : ℕ) {z y : Z} {a : A} (ha : a ∈ menu z) (hy : y ∈ B z a) :
    r z a + foresee menu ne r B n y ≤ foresee menu ne r B (n + 1) z := by
  have h1 := le_sup' (fun a => r z a + sSup (foresee menu ne r B n '' B z a)) ha
  have h2 := le_csSup (foresee_bdd (ne := ne) hp hB n z a) (Set.mem_image_of_mem _ hy)
  simp only [foresee]; linarith

lemma foresee_claims {R : Set Z} (h0 : ∀ z, ∀ a ∈ menu z, 0 ≤ r z a) (hp : ∀ z, ∀ a ∈ menu z, r z a ≤ p) (hB : ∀ z a, (B z a).Nonempty) (stay : ∀ z ∈ R, ∀ a ∈ menu z, B z a ⊆ R) : Claims p fun n (z : R) => foresee menu ne r B n z := by
  have one : ∀ z, foresee menu ne r B 1 z = (menu z).sup' (ne z) (r z) := fun z => by
    simp only [foresee]
    congr 1; funext a
    have : (fun _ : Z => (0 : ℝ)) '' B z a = {0} := (hB z a).image_const 0
    change r z a + sSup ((fun _ => (0 : ℝ)) '' B z a) = _
    rw [this, csSup_singleton, add_zero]
  refine ⟨fun _ => rfl, fun z => ?_, fun n m c h z => sup'_le _ _ fun a ha => ?_⟩
  · obtain ⟨a, ha⟩ := ne z
    rw [one]; exact ⟨(h0 z a ha).trans (le_sup' (r z) ha), sup'_le _ _ fun a ha => hp z a ha⟩
  · have h1 := le_sup' (fun a => r z a + sSup (foresee menu ne r B m '' B z a)) ha
    have h2 : sSup (foresee menu ne r B n '' B z a) ≤ sSup (foresee menu ne r B m '' B z a) + c := csSup_le ((hB z a).image _) (by
      rintro _ ⟨y, hy, rfl⟩
      exact (h ⟨y, stay z z.2 a ha hy⟩).trans (add_le_add_left (le_csSup (foresee_bdd hp hB m z a) (Set.mem_image_of_mem _ hy)) c))
    simp only [foresee] at h1 ⊢; linarith

/-- A state that may do all that another may, with credible outcomes at least as good, is claimed to be worth as much. -/
lemma foresee_up {R : Z → Z → Prop} (hp : ∀ z, ∀ a ∈ menu z, r z a ≤ p) (hB : ∀ z a, (B z a).Nonempty) (sim : ∀ x y, R x y → ∀ a ∈ menu x, a ∈ menu y ∧ r x a ≤ r y a ∧ ∀ u ∈ B x a, ∃ u' ∈ B y a, R u u') :
    ∀ n x y, R x y → foresee menu ne r B n x ≤ foresee menu ne r B n y
  | 0, _, _, _ => le_rfl
  | n + 1, x, y, h => sup'_le _ _ fun a ha => by
      obtain ⟨h1, h2, h3⟩ := sim x y h a ha
      refine (add_le_add h2 (csSup_le ((hB x a).image _) ?_)).trans (le_sup' (fun a => r y a + sSup (foresee menu ne r B n '' B y a)) h1)
      rintro _ ⟨u, hu, rfl⟩
      obtain ⟨u', hu', h4⟩ := h3 u hu
      exact (foresee_up hp hB sim n u u' h4).trans (le_csSup (foresee_bdd hp hB n y a) (Set.mem_image_of_mem _ hu'))
end Foresee

/-! ### One linear memory that foretells pay and signs -/

section Linear
open Matrix LifeList Gaussian
variable {k I Z A : Type*} [Fintype k] [DecidableEq k] [Fintype I] {v ℓ β X p : ℝ} {P0 : Matrix k k ℝ} {θ : k → ℝ} {Θ : I → k → ℝ} {f : Z → A → k → ℝ} {N : ℕ}

/-- Signs that the memory `(P, T)` holds possible after an episode with features `f`: within `β` widths of what it foretells, and among those that are not excluded by what is known, `K`. -/
def credible (β : ℝ) (P : Matrix k k ℝ) (T : I → k → ℝ) (K : Set (I → ℝ)) (f : k → ℝ) : Set (I → ℝ) := {m ∈ K | ∀ i, |m i - f ⬝ᵥ T i| ≤ β * width P f}

/-- Pay in `n` episodes that the memory `(P, S, T)` holds possible. `next z a m`: the state after an episode of `a` in state `z` that showed the signs `m`. An episode pays at most `p`. -/
noncomputable def promise (menu : Z → Finset A) (ne : ∀ z, (menu z).Nonempty) (next : Z → A → (I → ℝ) → Z) (K : Z → A → Set (I → ℝ)) (f : Z → A → k → ℝ) (β p : ℝ) (P : Matrix k k ℝ) (S : k → ℝ) (T : I → k → ℝ) : ℕ → Z → ℝ :=
  foresee menu ne (fun z a => min p (hope β P S (f z a))) fun z a => next z a '' credible β P T (K z a) (f z a)

/-- What truly happens: signs are linear in the features. -/
def truly (menu : Z → Finset A) (ne : ∀ z, (menu z).Nonempty) (next : Z → A → (I → ℝ) → Z) (f : Z → A → k → ℝ) (Θ : I → k → ℝ) : Learner Z A := ⟨menu, ne, fun z a => next z a fun i => f z a ⬝ᵥ Θ i⟩

/-- A life by the rule: in each episode a want with the largest claim, by the memory of the last refresh. -/
structure Follows (menu : Z → Finset A) (ne : ∀ z, (menu z).Nonempty) (next : Z → A → (I → ℝ) → Z) (K : Z → A → Set (I → ℝ)) (f : Z → A → k → ℝ) (Θ : I → k → ℝ) (v ℓ β p : ℝ) (P0 : Matrix k k ℝ) (N : ℕ)
    (x : ℕ → Z) (w : ℕ → A) (φ S : ℕ → k → ℝ) (T : I → ℕ → k → ℝ) : Prop where
  move : ∀ t, x (t + 1) = (truly menu ne next f Θ).mv (x t) (w t)
  feat : ∀ t, φ t = f (x t) (w t)
  pick : ∀ t < N, let s := fresh v ℓ P0 φ t; let U := promise menu ne next K f β p (cov v P0 φ s) (S s) fun i => T i s
    w t ∈ menu (x t) ∧ U (N - t) (x t) = min p (hope β (cov v P0 φ s) (S s) (f (x t) (w t))) + sSup (U (N - (t + 1)) '' (next (x t) (w t) '' credible β (cov v P0 φ s) (fun i => T i s) (K (x t) (w t)) (f (x t) (w t))))

variable {menu : Z → Finset A} {ne : ∀ z, (menu z).Nonempty} {next : Z → A → (I → ℝ) → Z} {K : Z → A → Set (I → ℝ)} {x : ℕ → Z} {w : ℕ → A} {φ S : ℕ → k → ℝ} {T : I → ℕ → k → ℝ}

/-- With the memory within its widths, what truly happens is among what it holds possible: its promises are claims on any states `R` that it does not leave, a true episode is claimed, and so is the best plan of all. -/
lemma promise_true {s : ℕ} (hs : s ≤ N) (h0 : ∀ z a, 0 ≤ f z a ⬝ᵥ θ) (hp : ∀ z a, f z a ⬝ᵥ θ ≤ p) (hK : ∀ z a, (fun i => f z a ⬝ᵥ Θ i) ∈ K z a)
    (sure : Sure β (cov v P0 φ) S θ N) (sureT : ∀ i, Sure β (cov v P0 φ) (T i) (Θ i) N) : let U := promise menu ne next K f β p (cov v P0 φ s) (S s) fun i => T i s; let L := truly menu ne next f Θ
    (∀ z a, (fun i => f z a ⬝ᵥ Θ i) ∈ credible β (cov v P0 φ s) (fun i => T i s) (K z a) (f z a)) ∧ (∀ R : Set Z, (∀ z ∈ R, ∀ a ∈ menu z, ∀ m ∈ credible β (cov v P0 φ s) (fun i => T i s) (K z a) (f z a), next z a m ∈ R) → Claims p fun n (z : R) => U n z) ∧
      (∀ n z, ∀ a ∈ L.menu z, ∀ m ∈ credible β (cov v P0 φ s) (fun i => T i s) (K z a) (f z a), f z a ⬝ᵥ θ + U n (next z a m) ≤ U (n + 1) z) ∧ ∀ n z, best L (fun z a => f z a ⬝ᵥ θ) n z ≤ U n z := by
  intro U L
  have high : ∀ z a, f z a ⬝ᵥ θ ≤ min p (hope β (cov v P0 φ s) (S s) (f z a)) := fun z a => by
    refine le_min (hp z a) ?_
    have h2 := (abs_le.1 (sure s hs (f z a))).1
    rw [dotProduct_sub] at h2
    simp only [hope]; linarith
  have band : ∀ z a, (fun i => f z a ⬝ᵥ Θ i) ∈ credible β (cov v P0 φ s) (fun i => T i s) (K z a) (f z a) := fun z a => ⟨hK z a, fun i => by
    have := sureT i s hs (f z a); rwa [dotProduct_sub, abs_sub_comm] at this⟩
  have full : ∀ z a, (next z a '' credible β (cov v P0 φ s) (fun i => T i s) (K z a) (f z a)).Nonempty := fun z a => ⟨_, _, band z a, rfl⟩
  have cred : ∀ n z, ∀ a ∈ L.menu z, ∀ m ∈ credible β (cov v P0 φ s) (fun i => T i s) (K z a) (f z a), f z a ⬝ᵥ θ + U n (next z a m) ≤ U (n + 1) z := fun n z a ha m hm =>
    (add_le_add_left (high z a) _).trans (le_foresee (fun z a _ => min_le_left _ _) full n ha ⟨m, hm, rfl⟩)
  refine ⟨band, fun R hR => foresee_claims (fun z a _ => (h0 z a).trans (high z a)) (fun z a _ => min_le_left _ _) full (fun z hz a ha => by rintro _ ⟨m, hm, rfl⟩; exact hR z hz a ha m hm), cred, fun n => ?_⟩
  induction n with
  | zero => intro z; exact le_rfl
  | succ n ih => intro z; exact sup'_le _ _ fun a ha => (add_le_add_right (ih _) _).trans (cred n z a ha _ (band z a))

/-- **Signs and pay, both linear in the record.** `sure`, `sureT`: the memory is within `β` widths, for pay and for each sign. `R s`: states that the memory of time `s` holds possible from the first one on (`first`, `stay`). `slope`: in what a memory claims of these, a unit of sign `i` is worth at most `lam i`. `span`: none of them is claimed to be worth more than `D` over another.
Then the loss to the best plan of all is a learning term, `1 + ∑ lam` times the one of `Plans.plans`, and `2 D` for each refresh and one more. That surprises come soon is not assumed. -/
theorem signs_linear {lam : I → ℝ} {D : ℝ} {R : ℕ → Set Z} (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (h0 : ∀ z a, 0 ≤ f z a ⬝ᵥ θ) (hp : ∀ z a, f z a ⬝ᵥ θ ≤ p) (hK : ∀ z a, (fun i => f z a ⬝ᵥ Θ i) ∈ K z a) (hlam : ∀ i, 0 ≤ lam i)
    (life : Follows menu ne next K f Θ v ℓ β p P0 N x w φ S T) (sure : Sure β (cov v P0 φ) S θ N) (sureT : ∀ i, Sure β (cov v P0 φ) (T i) (Θ i) N) (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X)
    (first : ∀ s ≤ N, x 0 ∈ R s) (stay : ∀ s ≤ N, ∀ z ∈ R s, ∀ a ∈ menu z, ∀ m ∈ credible β (cov v P0 φ s) (fun i => T i s) (K z a) (f z a), next z a m ∈ R s)
    (slope : ∀ s ≤ N, ∀ n ≤ N, ∀ z ∈ R s, ∀ a ∈ menu z, ∀ m ∈ credible β (cov v P0 φ s) (fun i => T i s) (K z a) (f z a), ∀ m' ∈ credible β (cov v P0 φ s) (fun i => T i s) (K z a) (f z a),
      let U := promise menu ne next K f β p (cov v P0 φ s) (S s) fun i => T i s; U n (next z a m) ≤ U n (next z a m') + ∑ i, lam i * |m i - m' i|)
    (span : ∀ s ≤ N, ∀ n ≤ N, ∀ z ∈ R s, ∀ z' ∈ R s, let U := promise menu ne next K f β p (cov v P0 φ s) (S s) fun i => T i s; U n z ≤ U n z' + D) :
    best (truly menu ne next f Θ) (fun z a => f z a ⬝ᵥ θ) N (x 0) ≤ ∑ t ∈ range N, φ t ⬝ᵥ θ + 2 * β * (1 + ∑ i, lam i) * √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) +
      2 * D * (((range N).filter fun t => fresh v ℓ P0 φ (t + 1) = t + 1).card + 1) := by
  set L := truly menu ne next f Θ with hL
  let U : ℕ → ℕ → Z → ℝ := fun s => promise menu ne next K f β p (cov v P0 φ s) (S s) fun i => T i s
  have tr := fun s (hs : s ≤ N) => promise_true (menu := menu) (ne := ne) (next := next) hs h0 hp hK sure sureT
  have own : ∀ s ≤ N, ∀ t ≤ N, x t ∈ R s := fun s hs t => by
    induction t with
    | zero => exact fun _ => first s hs
    | succ t ih => intro ht; rw [life.move]; exact stay s hs _ (ih (by omega)) _ (life.pick t ht).1 _ ((tr s hs).1 _ _)
  have h1 := signs (U := U) (R := R) (τ := fresh v ℓ P0 φ) (x := x) (g := fun t => φ t ⬝ᵥ θ) (err := fun t => 2 * β * (1 + ∑ i, lam i) * width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t)) (N := N) (S := D) own (fun s hs => (tr s hs).2.1 (R s) (stay s hs))
    span rfl (fresh_or hv hP) (fun t ht => ?_) (fun s hs => (tr s hs).2.2.2 N _)
  · have hw := mul_le_mul_of_nonneg_left (widths (φ := φ) hv hP hℓ hX N) (by have := sum_nonneg fun i (_ : i ∈ univ) => hlam i; positivity : 0 ≤ 2 * β * (1 + ∑ i, lam i))
    rw [← mul_sum] at h1
    linarith
  · obtain ⟨ha, e⟩ := life.pick t ht
    set s := fresh v ℓ P0 φ t
    have hs : s ≤ N := (fresh_le (ℓ := ℓ) (φ := φ) hv hP t).trans ht.le
    have band := (tr s hs).1 (x t) (w t)
    have h3 := fun m hm => slope s hs (N - (t + 1)) (Nat.sub_le _ _) (x t) (own s hs t ht.le) (w t) ha m hm _ band
    change U s (N - t) (x t) ≤ φ t ⬝ᵥ θ + U s (N - (t + 1)) (x (t + 1)) + _
    refine e.le.trans ?_
    rw [← life.feat] at band h3 ⊢
    set W := width (cov v P0 φ s) (φ t) with hW
    have hW0 : 0 ≤ W := Real.sqrt_nonneg _
    have a1 : min p (hope β (cov v P0 φ s) (S s) (φ t)) ≤ φ t ⬝ᵥ θ + 2 * β * W := by
      have h2 := (abs_le.1 (sure s hs (φ t))).2
      rw [dotProduct_sub] at h2
      refine (min_le_right _ _).trans ?_
      simp only [hope]; linarith
    have a2 : sSup (U s (N - (t + 1)) '' (next (x t) (w t) '' credible β (cov v P0 φ s) (fun i => T i s) (K (x t) (w t)) (φ t))) ≤ U s (N - (t + 1)) (x (t + 1)) + 2 * β * (∑ i, lam i) * W := by
      refine csSup_le ⟨_, _, ⟨_, band, rfl⟩, rfl⟩ ?_
      rintro _ ⟨_, ⟨m, hm, rfl⟩, rfl⟩
      have e2 : x (t + 1) = next (x t) (w t) fun i => φ t ⬝ᵥ Θ i := by rw [life.move, life.feat]; rfl
      rw [e2]
      refine (h3 m hm).trans (add_le_add_right ?_ _)
      calc _ ≤ ∑ i, lam i * (2 * β * W) := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by
            have b1 := abs_le.1 (hm.2 i)
            have b2 := abs_le.1 (band.2 i)
            exact abs_le.2 ⟨by linarith, by linarith⟩) (hlam i)
        _ = _ := by rw [← sum_mul]; ring
    calc _ ≤ _ := add_le_add a1 a2
      _ = _ := by ring

/-- **Signs that are counted.** If two signs that are known to be possible differ by at least 1 somewhere, no slope has to be assumed: a false sign costs at most `D`, as a refresh does. -/
theorem signs_counted {D : ℝ} {R : ℕ → Set Z} (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (hD : 0 ≤ D) (h0 : ∀ z a, 0 ≤ f z a ⬝ᵥ θ) (hp : ∀ z a, f z a ⬝ᵥ θ ≤ p) (hK : ∀ z a, (fun i => f z a ⬝ᵥ Θ i) ∈ K z a)
    (count : ∀ z a, ∀ m ∈ K z a, ∀ m' ∈ K z a, m ≠ m' → ∃ i, 1 ≤ |m i - m' i|)
    (life : Follows menu ne next K f Θ v ℓ β p P0 N x w φ S T) (sure : Sure β (cov v P0 φ) S θ N) (sureT : ∀ i, Sure β (cov v P0 φ) (T i) (Θ i) N) (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X)
    (first : ∀ s ≤ N, x 0 ∈ R s) (stay : ∀ s ≤ N, ∀ z ∈ R s, ∀ a ∈ menu z, ∀ m ∈ credible β (cov v P0 φ s) (fun i => T i s) (K z a) (f z a), next z a m ∈ R s)
    (span : ∀ s ≤ N, ∀ n ≤ N, ∀ z ∈ R s, ∀ z' ∈ R s, let U := promise menu ne next K f β p (cov v P0 φ s) (S s) fun i => T i s; U n z ≤ U n z' + D) :
    best (truly menu ne next f Θ) (fun z a => f z a ⬝ᵥ θ) N (x 0) ≤ ∑ t ∈ range N, φ t ⬝ᵥ θ + 2 * β * (1 + Fintype.card I * D) * √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) +
      2 * D * (((range N).filter fun t => fresh v ℓ P0 φ (t + 1) = t + 1).card + 1) := by
  have h1 := signs_linear (lam := fun _ : I => D) hv hP hℓ hβ h0 hp hK (fun _ => hD) life sure sureT hX first stay (fun s hs n hn z hz a ha m hm m' hm' => ?_) span
  · simpa only [sum_const, card_univ, nsmul_eq_mul] using h1
  · intro U
    by_cases e : m = m'
    · rw [e]; simp
    · obtain ⟨i, hi⟩ := count z a m hm.1 m' hm'.1 e
      refine (span s hs n hn _ (stay s hs z hz a ha m hm) _ (stay s hs z hz a ha m' hm')).trans (add_le_add_right ?_ _)
      calc D ≤ D * |m i - m' i| := le_mul_of_one_le_right hD hi
        _ ≤ _ := single_le_sum (f := fun i => D * |m i - m' i|) (fun i _ => mul_nonneg hD (abs_nonneg _)) (mem_univ i)

/-- **`span` from the truth alone.** If from any state a true course of at most `D` episodes leads to one that is claimed to be as good as any other, no memory within its widths claims one state to be worth more than `p D` over another. Nothing is asked of the claims themselves but that the state is as good. -/
theorem span_true [Nonempty A] {D : ℕ} (h0 : ∀ z a, 0 ≤ f z a ⬝ᵥ θ) (hp : ∀ z a, f z a ⬝ᵥ θ ≤ p) (hK : ∀ z a, (fun i => f z a ⬝ᵥ Θ i) ∈ K z a) (sure : Sure β (cov v P0 φ) S θ N) (sureT : ∀ i, Sure β (cov v P0 φ) (T i) (Θ i) N) {s : ℕ} (hs : s ≤ N)
    (back : ∀ z z', ∃ i ≤ D, ∃ h : ℕ → A, (∀ t < i, h t ∈ menu (way (truly menu ne next f Θ) z' h t)) ∧ ∀ n ≤ N,
      promise menu ne next K f β p (cov v P0 φ s) (S s) (fun i => T i s) n z ≤ promise menu ne next K f β p (cov v P0 φ s) (S s) (fun i => T i s) n (way (truly menu ne next f Θ) z' h i)) :
    ∀ n ≤ N, ∀ z z', let U := promise menu ne next K f β p (cov v P0 φ s) (S s) fun i => T i s; U n z ≤ U n z' + p * D := fun n hn z z' => by
  have tr := promise_true (menu := menu) (ne := ne) (next := next) hs h0 hp hK sure sureT
  have C := tr.2.1 Set.univ fun _ _ _ _ _ _ => Set.mem_univ _
  exact regained (L := truly menu ne next f Θ) (q := fun z a => f z a ⬝ᵥ θ) ⟨fun z => C.zero ⟨z, trivial⟩, fun z => C.one ⟨z, trivial⟩, fun n m c h z => C.step n m c (fun z => h z) ⟨z, trivial⟩⟩
    ((h0 z (Classical.arbitrary A)).trans (hp _ _)) (fun n z a ha => tr.2.2.1 n z a ha _ (tr.1 z a)) h0 back n hn z z'

/-- The rule exists: finitely many wants, whatever comes as noise `u` on the pay and `u'` on the signs. -/
theorem follows_exists [Nonempty A] (hv : 0 < v) (hP : P0.PosDef) (menu : Z → Finset A) (ne : ∀ z, (menu z).Nonempty) (next : Z → A → (I → ℝ) → Z) (K : Z → A → Set (I → ℝ)) (f : Z → A → k → ℝ) (θ S0 : k → ℝ) (Θ T0 : I → k → ℝ) (u : ℕ → ℝ) (u' : I → ℕ → ℝ) (N : ℕ) (z0 : Z) :
    ∃ w : ℕ → A, let x := way (truly menu ne next f Θ) z0 w; let φ := fun t => f (x t) (w t);
      Follows menu ne next K f Θ v ℓ β p P0 N x w φ (center v P0 S0 φ fun t => φ t ⬝ᵥ θ + u t) fun i => center v P0 (T0 i) φ fun t => φ t ⬝ᵥ Θ i + u' i t := by
  let x : (ℕ → A) → ℕ → Z := way (truly menu ne next f Θ) z0
  let Φ : (ℕ → A) → ℕ → k → ℝ := fun w t => f (x w t) (w t)
  let s : (ℕ → A) → ℕ → ℕ := fun w t => fresh v ℓ P0 (Φ w) t
  let R : (ℕ → A) → ℕ → k → ℝ := fun w t => center v P0 S0 (Φ w) (fun t => Φ w t ⬝ᵥ θ + u t) (s w t)
  let T : (ℕ → A) → ℕ → I → k → ℝ := fun w t i => center v P0 (T0 i) (Φ w) (fun t => Φ w t ⬝ᵥ Θ i + u' i t) (s w t)
  let P : (ℕ → A) → ℕ → Matrix k k ℝ := fun w t => cov v P0 (Φ w) (s w t)
  let G : Matrix k k ℝ → (k → ℝ) → (I → k → ℝ) → ℕ → Z → A → ℝ := fun P S T n z a => min p (hope β P S (f z a)) + sSup (promise menu ne next K f β p P S T n '' (next z a '' credible β P T (K z a) (f z a)))
  have ex : ∀ P S T n z, ∃ a ∈ menu z, promise menu ne next K f β p P S T (n + 1) z = G P S T n z a := fun P S T n z => exists_mem_eq_sup' (ne z) _
  obtain ⟨w, hw⟩ := exists_seq (fun w t => (ex (P w t) (R w t) (T w t) (N - (t + 1)) (x w t)).choose) fun w w' t h => by
    have hx : ∀ u ≤ t, x w u = x w' u := fun u hu => way_congr fun j hj => h j (by omega)
    have h0 : ∀ u < t, Φ w u = Φ w' u := fun u hu => by simp only [Φ]; rw [hx u hu.le, h u hu]
    have hf := fresh_le (ℓ := ℓ) (φ := Φ w') hv hP t
    have es : s w t = s w' t := fresh_congr hv hP h0
    have eP : P w t = P w' t := by simp only [P]; rw [es]; exact cov_congr fun u hu => h0 u (lt_of_lt_of_le hu hf)
    have eR : R w t = R w' t := by simp only [R]; rw [es]; exact center_congr (fun u hu => h0 u (lt_of_lt_of_le hu hf)) fun u hu => by rw [h0 u (lt_of_lt_of_le hu hf)]
    have eT : T w t = T w' t := by funext i; simp only [T]; rw [es]; exact center_congr (fun u hu => h0 u (lt_of_lt_of_le hu hf)) fun u hu => by rw [h0 u (lt_of_lt_of_le hu hf)]
    simp only [eP, eR, eT, hx t le_rfl]
  refine ⟨w, fun _ => rfl, fun _ => rfl, fun t ht => ?_⟩
  have := (ex (P w t) (R w t) (T w t) (N - (t + 1)) (x w t)).choose_spec
  rw [← hw t, show N - (t + 1) + 1 = N - t by omega] at this
  exact this
end Linear

/-! ### A world in which all this holds: a path of `X` steps, neither its wants nor its pays known -/

section Path
open Matrix LifeList Gaussian
variable {A : Type*} [Fintype A] {X : ℕ}

/-- The level after `y`. -/
def up (y : Fin (X + 1)) : Fin (X + 1) := ⟨min (y + 1) X, by omega⟩

/-- One may practise any want from any level that was reached: the weights of each are saved. What a wrong practice does to the learner is put back. -/
noncomputable def menu (A : Type*) [Fintype A] (X : ℕ) (x : Fin (X + 1)) : Finset (Fin (X + 1) × A) := univ.filter fun e => e.1 ≤ x

lemma menu_ne [Nonempty A] (x : Fin (X + 1)) : (menu A X x).Nonempty := ⟨(x, Classical.arbitrary A), by simp [menu]⟩

/-- The highest level reached, after a practice `e` that showed the sign `m`: 1 if it moved on, 0 if not. -/
noncomputable def moved (x : Fin (X + 1)) (e : Fin (X + 1) × A) (m : Unit → ℝ) : Fin (X + 1) := if m () = 1 then max x (up e.1) else x

/-- A sign is 0 or 1. -/
def bit (_ : Fin (X + 1)) (_ : Fin (X + 1) × A) : Set (Unit → ℝ) := {m | m () = 0 ∨ m () = 1}

/-- One feature for each pair of level and want: nothing is taken over from one to another. -/
noncomputable def pair (_ : Fin (X + 1)) (e : Fin (X + 1) × A) : Fin (X + 1) × A → ℝ := Pi.single e 1

/-- Whether want `e.2` moves the learner on from level `e.1`. -/
noncomputable def opens (g : Fin (X + 1) → A → Prop) (_ : Unit) (e : Fin (X + 1) × A) : ℝ := if g e.1 e.2 then 1 else 0

lemma pair_dot (x : Fin (X + 1)) (e : Fin (X + 1) × A) (θ : Fin (X + 1) × A → ℝ) : pair x e ⬝ᵥ θ = θ e := by simp [pair]

lemma energy_one {k : Type*} [Fintype k] [DecidableEq k] (θ : k → ℝ) (h0 : ∀ e, 0 ≤ θ e) (h1 : ∀ e, θ e ≤ 1) : Belief.energy (1 : Matrix k k ℝ) 0 θ ≤ Fintype.card k := by
  have e : Belief.energy (1 : Matrix k k ℝ) 0 θ = ∑ i, θ i * θ i := by simp [Belief.energy, dotProduct]
  rw [e]
  calc _ ≤ ∑ _i : k, (1 : ℝ) := sum_le_sum fun i _ => by nlinarith [h0 i, h1 i]
    _ = _ := by simp

lemma room_one {k : Type*} [Fintype k] [DecidableEq k] [Nonempty k] {v : ℝ} (hv : 0 < v) (N : ℕ) : room v 1 N (1 : Matrix k k ℝ) = Fintype.card k * Real.log (1 + N / (Fintype.card k * v)) := by
  have : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  simp only [room, det_one, Real.log_one, zero_add, inv_one, trace_one]
  congr 2; field_simp

/-- **The way is not known, nor what its levels pay, nor how far it goes.** `X + 1` levels, wants `A`; the pay `u` of each want on each level is any number in `[0, 1]`, and `g y a` says whether `a` moves the learner on from level `y`; on some level it may be that no want does. No noise. What is reached is saved. The rule knows none of `u` and `g`; it sees the pay of each episode and whether it moved on.
Then it loses to every plan told `u` and `g`, with any number of changes of wants, at most the right-hand side, `d` being the number of pairs of level and want. Nothing is assumed on when surprises come, on slopes or on widths. -/
theorem path [Nonempty A] {v : ℝ} (hv : 0 < v) (u : Fin (X + 1) × A → ℝ) (u0 : ∀ e, 0 ≤ u e) (u1 : ∀ e, u e ≤ 1) (g : Fin (X + 1) → A → Prop) (N : ℕ)
    {x : ℕ → Fin (X + 1)} {w : ℕ → Fin (X + 1) × A} {φ : ℕ → Fin (X + 1) × A → ℝ}
    (life : Follows (menu A X) menu_ne moved bit pair (opens g) v 1 √(Fintype.card (Fin (X + 1) × A)) 1 1 N x w φ (center v 1 0 φ fun t => φ t ⬝ᵥ u) fun i => center v 1 0 φ fun t => φ t ⬝ᵥ opens g i)
    {h : ℕ → Fin (X + 1) × A} (ok : ∀ t < N, h t ∈ menu A X (way (truly (menu A X) menu_ne moved pair (opens g)) (x 0) h t)) :
    let d : ℝ := Fintype.card (Fin (X + 1) × A); let J := d * Real.log (1 + N / (d * v))
    ∑ t ∈ range N, u (h t) ≤ ∑ t ∈ range N, u (w t) + 2 * √d * (1 + X) * √(N * (Real.exp 1 * ((v + 1) * J))) + 2 * X * (J + 1) := by
  intro d J
  set L := truly (menu A X) menu_ne moved pair (opens g) with hL
  have hP : (1 : Matrix (Fin (X + 1) × A) (Fin (X + 1) × A) ℝ).PosDef := PosDef.one
  have o0 : ∀ i e, 0 ≤ opens g i e := fun i e => by unfold opens; split_ifs <;> norm_num
  have o1 : ∀ i e, opens g i e ≤ 1 := fun i e => by unfold opens; split_ifs <;> norm_num
  have wide : ∀ θ : Fin (X + 1) × A → ℝ, (∀ e, 0 ≤ θ e) → (∀ e, θ e ≤ 1) → Sure √(Fintype.card (Fin (X + 1) × A)) (cov v 1 φ) (center v 1 0 φ fun t => φ t ⬝ᵥ θ) θ N := fun θ a b s hs y =>
    (sure_exact hv hP φ N s hs y).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (energy_one θ a b)) (Real.sqrt_nonneg _))
  have sure := wide u u0 u1
  have sureT := fun i => wide (opens g i) (o0 i) (o1 i)
  have q0 : ∀ z e, 0 ≤ pair z e ⬝ᵥ u := fun z e => by rw [pair_dot]; exact u0 e
  have q1 : ∀ z e, pair z e ⬝ᵥ u ≤ 1 := fun z e => by rw [pair_dot]; exact u1 e
  have hK : ∀ z e, (fun i => pair z e ⬝ᵥ opens g i) ∈ bit z e := fun z e => by
    simp only [bit, Set.mem_ofPred_eq, pair_dot, opens]; split_ifs <;> simp
  have unit : ∀ t, φ t ⬝ᵥ φ t = 1 := fun t => by rw [life.feat, pair_dot]; simp [pair]
  -- signs that the memory of time `s` holds possible, and the levels it holds possible: those below which no level is known to be the end
  let cr : ℕ → Fin (X + 1) → Fin (X + 1) × A → Set (Unit → ℝ) := fun s z e => credible √(Fintype.card (Fin (X + 1) × A)) (cov v 1 φ s) (fun i => center v 1 0 φ (fun t => φ t ⬝ᵥ opens g i) s) (bit z e) (pair z e)
  let R : ℕ → Set (Fin (X + 1)) := fun s => {z | x 0 ≤ z ∧ ∀ y, x 0 ≤ y → y < z → ∃ a, ∃ m ∈ cr s y (y, a), m () = 1}
  have stay : ∀ s ≤ N, ∀ z ∈ R s, ∀ e ∈ menu A X z, ∀ m ∈ cr s z e, moved z e m ∈ R s := fun s _ z hz e he m hm => by
    unfold moved; split_ifs with h1
    · refine ⟨hz.1.trans (le_max_left _ _), fun y y0 hy => ?_⟩
      rcases lt_max_iff.1 hy with h2 | h2
      · exact hz.2 y y0 h2
      · have hez : e.1 ≤ z := by simpa [menu] using he
        have : y ≤ e.1 := Fin.le_def.2 (by have := Fin.lt_def.1 h2; simp only [up] at this; omega)
        rcases this.lt_or_eq with h3 | rfl
        · exact hz.2 y y0 (h3.trans_le hez)
        · exact ⟨e.2, m, hm, h1⟩
    · exact hz
  have h1 := signs_counted (D := (X : ℝ)) (R := R) hv hP one_pos (Real.sqrt_nonneg _) (Nat.cast_nonneg _) q0 q1 hK (fun z e m hm m' hm' ne => ⟨(), ?_⟩) life sure sureT (X := 1) (fun t => by rw [one_mulVec]; exact (unit t).le)
    (fun s _ => ⟨le_rfl, fun y a b => absurd b (not_lt.2 a)⟩) stay fun s hs n hn z hz z' hz' => ?_
  · have h2 := plan_le (L := L) (q := fun z e => pair z e ⬝ᵥ u) (x 0) ok
    simp only [pair_dot] at h1 h2
    have e1 : ∀ t, φ t ⬝ᵥ u = u (w t) := fun t => by rw [life.feat, pair_dot]
    simp only [e1] at h1
    have hJ := bits_le (φ := φ) hv hP zero_le_one (fun t => (unit t).le) N
    have hr := (refreshes (ℓ := 1) (φ := φ) hv hP N).trans hJ
    rw [room_one hv] at hJ hr
    rw [mul_one] at hr
    change _ ≤ J at hJ hr
    have h3 : √(N * (Real.exp 1 * ((v + 1) * (Real.log (1 : Matrix (Fin (X + 1) × A) (Fin (X + 1) × A) ℝ).det - Real.log (cov v 1 φ N).det)))) ≤ √(N * (Real.exp 1 * ((v + 1) * J))) := Real.sqrt_le_sqrt (by gcongr)
    have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ 2 * √d * (1 + X))
    have h5 := mul_le_mul_of_nonneg_left hr (by positivity : (0 : ℝ) ≤ 2 * X)
    simp only [Fintype.card_unit, Nat.cast_one, one_mul] at h1
    linarith
  · rcases hm with a | a <;> rcases hm' with b | b
    · exact absurd (funext fun i => by rw [show i = () from rfl, a, b]) ne
    · rw [a, b]; norm_num
    · rw [a, b]; norm_num
    · exact absurd (funext fun i => by rw [show i = () from rfl, a, b]) ne
  · -- the memory itself holds a way up possible, one level in each episode, as far as it holds levels possible
    intro U
    have tr := promise_true (menu := menu A X) (ne := menu_ne) (next := moved) hs q0 q1 hK sure sureT
    have C := tr.2.1 (R s) (stay s hs)
    have mono : ∀ n a b, a ≤ b → U n a ≤ U n b := by
      simp only [U]; unfold promise
      refine foresee_up (R := fun a b => a ≤ b) (p := 1) ?_ ?_ ?_
      · exact fun z a _ => min_le_left _ _
      · exact fun z a => Set.Nonempty.image _ ⟨_, tr.1 z a⟩
      intro a b hab e he
      refine ⟨?_, le_rfl, ?_⟩
      · simp only [menu, mem_filter, mem_univ, true_and] at he ⊢; exact he.trans hab
      · rintro _ ⟨m, hm, rfl⟩
        refine ⟨_, ⟨m, hm, rfl⟩, ?_⟩
        simp only [moved]; split_ifs
        · exact max_le_max hab le_rfl
        · exact hab
    rcases le_total z z' with hzz | hzz
    · exact (mono n z z' hzz).trans (le_add_of_nonneg_right (Nat.cast_nonneg _))
    · have climb : ∀ i m, ∀ y ∈ R s, y ≤ z → (z : ℕ) - y ≤ i → U m z ≤ U (m + i) y := fun i => by
        induction i with
        | zero => intro m y _ h1 h2; exact mono m z y (Fin.le_def.2 (by omega))
        | succ i ih =>
          intro m y hy h1 h2
          rcases h1.lt_or_eq with h3 | rfl
          · obtain ⟨a, c, hc, one⟩ := hz.2 y hy.1 h3
            have hm : (y, a) ∈ menu A X y := by simp [menu]
            have e2 : moved y (y, a) c = up y := by
              rw [moved, ite_eq_left one]; exact max_eq_right (Fin.le_def.2 (by simp only [up]; omega))
            have h5 := tr.2.2.1 (m + i) y (y, a) hm c hc
            have h6 := ih m (up y) (by rw [← e2]; exact stay s hs y hy _ hm c hc) (Fin.le_def.2 (by have := Fin.lt_def.1 h3; simp only [up]; omega)) (by have := Fin.lt_def.1 h3; simp only [up]; omega)
            rw [e2] at h5
            rw [← add_assoc]
            linarith [q0 y (y, a)]
          · exact C.mono (Nat.le_add_right m (i + 1)) ⟨_, hy⟩
      have h1 := climb X n z' hz' hzz (by have := z.2; omega)
      have h2 := C.less_many n X ⟨z', hz'⟩
      simp only [one_mul] at h2
      exact h1.trans h2

/-- Such a life exists, from any level. -/
theorem path_exists [Nonempty A] {v : ℝ} (hv : 0 < v) (u : Fin (X + 1) × A → ℝ) (g : Fin (X + 1) → A → Prop) (N : ℕ) (x0 : Fin (X + 1)) :
    ∃ w : ℕ → Fin (X + 1) × A, let x := way (truly (menu A X) menu_ne moved pair (opens g)) x0 w; let φ := fun t => pair (x t) (w t);
      Follows (menu A X) menu_ne moved bit pair (opens g) v 1 √(Fintype.card (Fin (X + 1) × A)) 1 1 N x w φ (center v 1 0 φ fun t => φ t ⬝ᵥ u) fun i => center v 1 0 φ fun t => φ t ⬝ᵥ opens g i := by
  obtain ⟨w, hw⟩ := follows_exists (ℓ := 1) (β := √(Fintype.card (Fin (X + 1) × A))) (p := 1) hv PosDef.one (menu A X) menu_ne moved bit pair u 0 (opens g) 0 (fun _ => 0) (fun _ _ => 0) N x0
  simp only [add_zero, Pi.zero_apply] at hw
  exact ⟨w, hw⟩
end Path

/-! ### If the worth of progress is known, nothing is left but errors -/

section Known
open Matrix LifeList Gaussian
variable {k Z A : Type*} [Fintype k] [DecidableEq k] {v ℓ β X ρ : ℝ} {P0 : Matrix k k ℝ} {θ : k → ℝ} {N : ℕ}

/-- Whoever gains at most `ρ + e t` per episode, counting pay and the worth `H` of what was reached, is paid at most the pace and the worth it had at the start. -/
theorem told {H : Z → ℝ} {x : ℕ → Z} {r e : ℕ → ℝ} (h : ∀ t < N, r t + H (x (t + 1)) - H (x t) ≤ ρ + e t) : ∑ t ∈ range N, r t ≤ ρ * N + (H (x 0) - H (x N)) + ∑ t ∈ range N, e t := by
  have h1 := sum_le_sum fun t (ht : t ∈ range N) => h t (mem_range.1 ht)
  have h2 := sum_range_sub (fun t => H (x t)) N
  simp only [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, add_sub_assoc] at h1
  linarith

/-- A life by the rule that needs no look ahead: practise the want with the largest claim for **pay plus worth of the progress made** in this one episode. -/
structure Climbs (menu : Z → Finset A) (f : Z → A → k → ℝ) (v ℓ β : ℝ) (P0 : Matrix k k ℝ) (x : ℕ → Z) (w : ℕ → A) (φ S : ℕ → k → ℝ) : Prop where
  feat : ∀ t, φ t = f (x t) (w t)
  pick : ∀ t, w t ∈ menu (x t) ∧ ∀ a ∈ menu (x t), hope β (cov v P0 φ (fresh v ℓ P0 φ t)) (S (fresh v ℓ P0 φ t)) (f (x t) a) ≤ hope β (cov v P0 φ (fresh v ℓ P0 φ t)) (S (fresh v ℓ P0 φ t)) (f (x t) (w t))

variable {menu : Z → Finset A} {f : Z → A → k → ℝ} {H : Z → ℝ} {x : ℕ → Z} {w : ℕ → A} {φ S : ℕ → k → ℝ} {r slack noise : ℕ → ℝ}

/-- **What a phase, or any stretch of a life, can lose if the worth `H` of progress is known.** `seen`: pay plus the worth of the progress made is linear in the features, up to `noise`. `top`: in every state that is met some want brings the pace `ρ`, up to `slack`.
The stretch from `i` to `j` falls short of the pace by at most the errors of what was foretold in it, and by the worth of the progress it made. No promise about the time after it is in this. -/
theorem stretch (hv : 0 < v) (hP : P0.PosDef) (life : Climbs menu f v ℓ β P0 x w φ S) (sure : Sure β (cov v P0 φ) S θ N) (seen : ∀ t < N, r t + H (x (t + 1)) - H (x t) = φ t ⬝ᵥ θ + noise t)
    (top : ∀ t < N, ∃ a ∈ menu (x t), ρ - slack t ≤ f (x t) a ⬝ᵥ θ) {i j : ℕ} (hij : i ≤ j) (hj : j ≤ N) :
    ρ * ((j : ℝ) - i) - ∑ t ∈ Ico i j, r t ≤ ∑ t ∈ Ico i j, (2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t) + slack t - noise t) + (H (x j) - H (x i)) := by
  have one : ∀ t < N, ρ ≤ r t + H (x (t + 1)) - H (x t) + (2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t) + slack t - noise t) := fun t ht => by
    obtain ⟨a, ha, h1⟩ := top t ht
    have h2 := (life.pick t).2 a ha
    have hs := (fresh_le (ℓ := ℓ) (φ := φ) hv hP t).trans ht.le
    have h3 := (abs_le.1 (sure _ hs (f (x t) a))).1
    have h4 := (abs_le.1 (sure _ hs (φ t))).2
    rw [← life.feat] at h2
    rw [dotProduct_sub] at h3 h4
    simp only [hope] at h2
    rw [seen t ht]; linarith
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le hij
  clear hij
  induction n with
  | zero => simp
  | succ n ih =>
    have h1 := ih (by omega)
    have h2 := one (i + n) (by omega)
    rw [← add_assoc, sum_Ico_succ_top (by omega), sum_Ico_succ_top (by omega)]
    push_cast at h1 ⊢; linarith

/-- **Broken promises become a second learning term.** The whole life under `stretch`, against the pace: the widths, once, and the worth of the progress of the whole life, once. There is no term for refreshes. -/
theorem worth_known (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (life : Climbs menu f v ℓ β P0 x w φ S) (sure : Sure β (cov v P0 φ) S θ N) (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (seen : ∀ t < N, r t + H (x (t + 1)) - H (x t) = φ t ⬝ᵥ θ + noise t)
    (top : ∀ t < N, ∃ a ∈ menu (x t), ρ - slack t ≤ f (x t) a ⬝ᵥ θ) :
    ρ * N ≤ ∑ t ∈ range N, r t + 2 * β * √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) + (H (x N) - H (x 0)) + (∑ t ∈ range N, slack t - ∑ t ∈ range N, noise t) := by
  have h1 := stretch hv hP life sure seen top (Nat.zero_le N) le_rfl
  have hw := mul_le_mul_of_nonneg_left (widths (φ := φ) hv hP hℓ hX N) (by positivity : 0 ≤ 2 * β)
  rw [Nat.Ico_zero_eq_range, sum_sub_distrib, sum_add_distrib, ← mul_sum] at h1
  push_cast at h1; linarith

/-- The rule exists, for finitely many wants. `mv`: the states; `y`: what is seen, pay plus worth of progress, noise included. -/
theorem climbs_exists [Nonempty A] (hv : 0 < v) (hP : P0.PosDef) (ne : ∀ z, (menu z).Nonempty) (f : Z → A → k → ℝ) (mv : Z → A → Z) (θ S0 : k → ℝ) (u : ℕ → ℝ) (z0 : Z) :
    ∃ w : ℕ → A, let x := way ⟨menu, ne, mv⟩ z0 w; let φ := fun t => f (x t) (w t); Climbs menu f v ℓ β P0 x w φ (center v P0 S0 φ fun t => φ t ⬝ᵥ θ + u t) := by
  let x : (ℕ → A) → ℕ → Z := way ⟨menu, ne, mv⟩ z0
  let Φ : (ℕ → A) → ℕ → k → ℝ := fun w t => f (x w t) (w t)
  let Q : (ℕ → A) → ℕ → A → ℝ := fun w t a => hope β (cov v P0 (Φ w) (fresh v ℓ P0 (Φ w) t)) (center v P0 S0 (Φ w) (fun t => Φ w t ⬝ᵥ θ + u t) (fresh v ℓ P0 (Φ w) t)) (f (x w t) a)
  have ex : ∀ (q : A → ℝ) z, ∃ a ∈ menu z, ∀ b ∈ menu z, q b ≤ q a := fun q z => exists_max_image (menu z) q (ne z)
  obtain ⟨w, hw⟩ := exists_seq (fun w t => (ex (Q w t) (x w t)).choose) fun w w' t h => by
    have hx : ∀ u ≤ t, x w u = x w' u := fun u hu => way_congr fun j hj => h j (by omega)
    have h0 : ∀ u < t, Φ w u = Φ w' u := fun u hu => by simp only [Φ]; rw [hx u hu.le, h u hu]
    have hf := fresh_le (ℓ := ℓ) (φ := Φ w') hv hP t
    have e : Q w t = Q w' t := by
      simp only [Q]
      rw [fresh_congr hv hP h0, cov_congr fun u hu => h0 u (lt_of_lt_of_le hu hf), center_congr (fun u hu => h0 u (lt_of_lt_of_le hu hf)) fun u hu => by rw [h0 u (lt_of_lt_of_le hu hf)], hx t le_rfl]
    simp only [e, hx t le_rfl]
  refine ⟨w, fun _ => rfl, fun t => ?_⟩
  have := (ex (Q w t) (x w t)).choose_spec
  rw [← hw t] at this; exact this
end Known

/-! ### An instance: a ladder, speeds unknown, the worth of height known -/

section Ladder
open Matrix LifeList Gaussian
variable {J A : Type*} [Fintype J] [Fintype A] {Y : ℝ} {g : J → A → ℝ} {stage : ℝ → J}

/-- Height after an episode of `a`: at height `z < Y` it adds the speed of `a` in the stage of `z`. -/
noncomputable def rise (Y : ℝ) (stage : ℝ → J) (g : J → A → ℝ) (z : ℝ) (a : A) : ℝ := if z < Y then z + g (stage z) a else z

/-- An episode pays 1 from height `Y` on, and nothing before. -/
noncomputable def high (Y z : ℝ) : ℝ := if z < Y then 0 else 1

/-- One feature for each pair of stage and want, and one for "arrived". -/
noncomputable def rung (Y : ℝ) (stage : ℝ → J) (z : ℝ) (a : A) : Option (J × A) → ℝ := if z < Y then Pi.single (some (stage z, a)) 1 else Pi.single none 1

/-- The learner that climbs. -/
noncomputable def climber [Nonempty A] (Y : ℝ) (stage : ℝ → J) (g : J → A → ℝ) : Learner ℝ A := plain (rise Y stage g)

/-- What the memory has to learn: the speeds, and that an episode at the top pays 1. -/
def speeds (g : J → A → ℝ) : Option (J × A) → ℝ := fun o => o.elim 1 fun e => g e.1 e.2

lemma rung_dot (z : ℝ) (a : A) : rung Y stage z a ⬝ᵥ speeds g = high Y z + rise Y stage g z a - z := by
  unfold rung high rise; split_ifs <;> simp [speeds]

/-- **The speeds are not known, the worth of height is.** In each stage some want has the largest speed 1, another one in another stage; the rule does not know which. Nothing is paid below `Y`. No noise. The rule sees pay and height after each episode.
It loses to every plan told the speeds, with any number of changes of wants, at most a learning term and the `Y + 1` episodes of one climb. No broken promises, and nothing assumed beyond the world as described. -/
theorem ladder [Nonempty A] {v : ℝ} (hv : 0 < v) (hY : 0 ≤ Y) (g0 : ∀ j a, 0 ≤ g j a) (g1 : ∀ j a, g j a ≤ 1) (way_on : ∀ j, ∃ a, g j a = 1) (N : ℕ) {w : ℕ → A}
    (life : let x := way (climber Y stage g) 0 w; let φ := fun t => rung Y stage (x t) (w t); Climbs (fun _ => univ) (rung Y stage) v 1 √(Fintype.card (Option (J × A))) 1 x w φ (center v 1 0 φ fun t => φ t ⬝ᵥ speeds g)) (h : ℕ → A) :
    let d : ℝ := Fintype.card (Option (J × A))
    ∑ t ∈ range N, high Y (way (climber Y stage g) 0 h t) ≤ ∑ t ∈ range N, high Y (way (climber Y stage g) 0 w t) + 2 * √d * √(N * (Real.exp 1 * ((v + 1) * (d * Real.log (1 + N / (d * v)))))) + (Y + 1) := by
  intro d
  set L := climber Y stage g with hL
  set φ := fun t => rung Y stage (way L 0 w t) (w t) with hφ
  have hP : (1 : Matrix (Option (J × A)) (Option (J × A)) ℝ).PosDef := PosDef.one
  have s0 : ∀ o, 0 ≤ speeds g o := fun o => by cases o <;> simp [speeds, g0]
  have s1 : ∀ o, speeds g o ≤ 1 := fun o => by cases o <;> simp [speeds, g1]
  have sure : Sure √d (cov v 1 φ) (center v 1 0 φ fun t => φ t ⬝ᵥ speeds g) (speeds g) N := fun s hs y =>
    (sure_exact hv hP φ N s hs y).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (energy_one _ s0 s1)) (Real.sqrt_nonneg _))
  have unit : ∀ t, φ t ⬝ᵥ φ t = 1 := fun t => by simp only [hφ, rung]; split_ifs <;> simp
  have low : ∀ (w : ℕ → A) t, 0 ≤ way L 0 w t ∧ way L 0 w t ≤ Y + 1 := fun w t => by
    induction t with
    | zero => exact ⟨le_rfl, by change (0 : ℝ) ≤ _; linarith⟩
    | succ t ih =>
      change 0 ≤ rise Y stage g _ _ ∧ rise Y stage g _ _ ≤ Y + 1
      unfold rise; split_ifs with hz
      · exact ⟨by linarith [g0 (stage (way L 0 w t)) (w t)], by linarith [g1 (stage (way L 0 w t)) (w t)]⟩
      · exact ih
  have h1 := worth_known (N := N) (H := id) (r := fun t => high Y (way L 0 w t)) (ρ := 1) (slack := fun _ => 0) (noise := fun _ => 0) (X := 1) hv hP one_pos (Real.sqrt_nonneg _) life sure (fun t => by rw [one_mulVec]; exact (unit t).le)
    (fun t _ => by rw [add_zero]; exact (rung_dot _ _).symm) fun t _ => by
      obtain ⟨a, ha⟩ := way_on (stage (way L 0 w t))
      refine ⟨a, mem_univ _, ?_⟩
      rw [rung_dot]; unfold high rise; split_ifs
      · rw [ha]; linarith
      · linarith
  have h2 := told (N := N) (H := id) (x := way L 0 h) (r := fun t => high Y (way L 0 h t)) (ρ := 1) (e := fun _ => 0) fun t _ => by
    change high Y (way L 0 h t) + rise Y stage g (way L 0 h t) (h t) - way L 0 h t ≤ _
    unfold high rise; split_ifs
    · linarith [g1 (stage (way L 0 h t)) (h t)]
    · linarith
  have hJ := bits_le (φ := φ) hv hP zero_le_one (fun t => (unit t).le) N
  rw [room_one hv] at hJ
  have h3 : √(N * (Real.exp 1 * ((v + 1) * (Real.log (1 : Matrix (Option (J × A)) (Option (J × A)) ℝ).det - Real.log (cov v 1 φ N).det)))) ≤ √(N * (Real.exp 1 * ((v + 1) * (d * Real.log (1 + N / (d * v)))))) := Real.sqrt_le_sqrt (by gcongr)
  have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ 2 * √d)
  simp only [sum_const_zero, id, sub_zero, add_zero] at h1 h2
  have a1 := (low w N).2
  have a2 := (low h N).1
  have a3 : way L 0 w 0 = 0 := rfl
  have a4 : way L 0 h 0 = 0 := rfl
  linarith

/-- Such a life exists. -/
theorem ladder_exists [Nonempty A] {v : ℝ} (hv : 0 < v) (Y : ℝ) (stage : ℝ → J) (g : J → A → ℝ) :
    ∃ w : ℕ → A, let x := way (climber Y stage g) 0 w; let φ := fun t => rung Y stage (x t) (w t); Climbs (fun _ => univ) (rung Y stage) v 1 √(Fintype.card (Option (J × A))) 1 x w φ (center v 1 0 φ fun t => φ t ⬝ᵥ speeds g) := by
  obtain ⟨w, hw⟩ := climbs_exists (menu := fun _ => univ) (ℓ := 1) (β := √(Fintype.card (Option (J × A)))) hv PosDef.one (fun _ => univ_nonempty) (rung Y stage) (rise Y stage g) (speeds g) 0 (fun _ => 0) 0
  simp only [add_zero] at hw
  exact ⟨w, hw⟩
end Ladder

/-! ### If it is not known, no sign helps -/

end Signs
end Bamdp

#print axioms Bamdp.Signs.account
#print axioms Bamdp.Signs.Claims.pace
#print axioms Bamdp.Signs.regained
#print axioms Bamdp.Signs.signs
#print axioms Bamdp.Signs.signs_linear
#print axioms Bamdp.Signs.signs_counted
#print axioms Bamdp.Signs.span_true
#print axioms Bamdp.Signs.follows_exists
#print axioms Bamdp.Signs.path
#print axioms Bamdp.Signs.path_exists
#print axioms Bamdp.Signs.told
#print axioms Bamdp.Signs.stretch
#print axioms Bamdp.Signs.worth_known
#print axioms Bamdp.Signs.climbs_exists
#print axioms Bamdp.Signs.ladder
#print axioms Bamdp.Signs.ladder_exists
