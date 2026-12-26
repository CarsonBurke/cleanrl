import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic

/-!
# Can hope be learnt within one life?

`K` unknown kinds are met one after another. One try shows what a kind is worth: `y o`, all its moments counted, bad ones left after the try. Worths are drawn alike, `o` with chance `q o`; nobody told the learner `q`. Leaving a kind alone pays 0.

The learner holds one number for what an untried kind is worth, written by its error along its doubt, and tries the next kind if that number isn't below 0.

* `state_is_stock`: that number, times how firmly it is held, is a stock: the height of the start times its firmness `k`, and all that tries have brought.
* `earn_is_run`: this learner is one of the rules that `known` and `no_free_hope` speak of.
* `known`: who knows the law earns `K` times the mean worth `V`, or 0; no rule earns more.
* `paid_once`: under every law, however bad, the learner loses at most its stock `H` and one bad try. The number of kinds isn't in it. A learner that starts high for each kind apart earns `K V`, so it loses `K |V|` where `V < 0`, and nothing where `V ≥ 0`.
* `hope_lives`: under a good law hope dies with chance at most `exp (-l H)`, and `K V exp (-l H)` is lost at most; `l` as in the ruin of a gambler. `rate`: `l = V / (g c + (g - c) V)` will do. `near`: so at most `2 g c K / (e H)` for `V ≤ c`.
* `no_free_hope`: the other side, for every rule: one that stops after `n` tries if all were bad loses at least `(q b) ^ n (K - n) V`.
-/

open Finset
namespace Bamdp
namespace HopeChecks

/-- The state after the worths `ys` (latest first): claim `m` held as firmly as `k` kinds would make it. The write is the error times doubt over doubt and spread. -/
noncomputable def state (k m : ℝ) : List ℝ → ℝ
  | [] => m
  | y :: ys => state k m ys + (y - state k m ys) / (k + ys.length + 1)

theorem state_is_stock {k : ℝ} (hk : 0 < k) (m : ℝ) : ∀ ys : List ℝ, (k + ys.length) * state k m ys = k * m + ys.sum
  | [] => by simp [state]
  | y :: ys => by
    have ih := state_is_stock hk m ys
    have : k + ys.length + 1 ≠ 0 := by positivity
    rw [state, List.length_cons, List.sum_cons]; push_cast
    rw [← add_assoc, mul_add, mul_div_cancel₀ _ this]; linarith

/-- So it tries exactly while the stock isn't used up. -/
theorem tries_iff {k : ℝ} (hk : 0 < k) (m : ℝ) (ys : List ℝ) : 0 ≤ state k m ys ↔ 0 ≤ k * m + ys.sum := by
  rw [← state_is_stock hk m ys]; exact (mul_nonneg_iff_of_pos_left (by positivity)).symm

variable {O : Type*} [Fintype O] {q y : O → ℝ}

/-- What the learner earns in the mean of `K` kinds to come, from stock `w`. Once below 0 it tries no more, and so learns no more. -/
noncomputable def earn (q y : O → ℝ) : ℕ → ℝ → ℝ
  | 0, _ => 0
  | K + 1, w => if w < 0 then 0 else ∑ o, q o * (y o + earn q y K (w + y o))

/-- The chance that hope is gone by then. -/
noncomputable def gone (q y : O → ℝ) : ℕ → ℝ → ℝ
  | 0, w => if w < 0 then 1 else 0
  | K + 1, w => if w < 0 then 1 else ∑ o, q o * gone q y K (w + y o)

/-- What any rule earns. It may go by all it saw: the kinds it left and what the tried ones showed. -/
noncomputable def run (q y : O → ℝ) (x : List (Option O) → Bool) : ℕ → List (Option O) → ℝ
  | 0, _ => 0
  | K + 1, h => if x h then ∑ o, q o * (y o + run q y x K (some o :: h)) else run q y x K (none :: h)

lemma mean_add (h1 : ∑ o, q o = 1) (c : ℝ) (f : O → ℝ) : ∑ o, q o * (c + f o) = c + ∑ o, q o * f o := by
  simp only [mul_add, sum_add_distrib, ← sum_mul, h1, one_mul]

theorem known (h0 : ∀ o, 0 ≤ q o) (h1 : ∑ o, q o = 1) (x : List (Option O) → Bool) : ∀ K h, run q y x K h ≤ K * max 0 (∑ o, q o * y o)
  | 0, h => by simp [run]
  | K + 1, h => by
    have m0 := le_max_left 0 (∑ o, q o * y o)
    have m1 := le_max_right 0 (∑ o, q o * y o)
    rw [run]; push_cast
    split_ifs
    · have : ∑ o, q o * (y o + run q y x K (some o :: h)) ≤ ∑ o, q o * (K * max 0 (∑ o, q o * y o) + y o) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by linarith [known h0 h1 x K (some o :: h)]) (h0 o)
      rw [mean_add h1] at this; linarith
    · linarith [known h0 h1 x K (none :: h)]

/-- What the tried kinds of `h` have shown (latest first). -/
def shown (y : O → ℝ) : List (Option O) → List ℝ
  | [] => []
  | none :: h => shown y h
  | some o :: h => y o :: shown y h

open Classical in
/-- The learner with the one state is such a rule, and `earn` is what it earns. -/
theorem earn_is_run {k : ℝ} (hk : 0 < k) (m : ℝ) : ∀ K h, run q y (fun h => decide (0 ≤ state k m (shown y h))) K h = earn q y K (k * m + (shown y h).sum)
  | 0, h => rfl
  | K + 1, h => by
    have ih := earn_is_run hk m K
    rw [run, earn]
    by_cases b : k * m + (shown y h).sum < 0
    · rw [ite_eq_left b, decide_eq_false (by rw [tries_iff hk]; exact not_le.2 b), ite_eq_right Bool.false_ne_true, ih]
      cases K <;> simp [earn, shown, b]
    · rw [ite_eq_right b, decide_eq_true (by rw [tries_iff hk]; exact not_lt.1 b), ite_eq_left rfl]
      refine sum_congr rfl fun o _ => ?_
      rw [ih]; simp only [shown, List.sum_cons]; congr 3; ring

/-- One that starts high for each kind apart tries them all. -/
theorem each_apart (h1 : ∑ o, q o = 1) : ∀ K h, run q y (fun _ => true) K h = K * ∑ o, q o * y o
  | 0, h => by simp [run]
  | K + 1, h => by
    simp only [run, ite_true, each_apart h1 K]; push_cast
    rw [sum_congr rfl fun o _ => by rw [add_comm], mean_add h1]; ring

/-- **A wrong start is paid once.** No worth is below `-c`. Whatever the law and however many kinds: not more than the stock and one bad try. -/
theorem paid_once {c : ℝ} (h0 : ∀ o, 0 ≤ q o) (h1 : ∑ o, q o = 1) (hy : ∀ o, -c ≤ y o) : ∀ K w, -c ≤ w → -(w + c) ≤ earn q y K w
  | 0, w, hw => by simp [earn]; linarith
  | K + 1, w, hw => by
    rw [earn]
    split_ifs with h
    · linarith
    · calc -(w + c) = ∑ o, q o * (-(w + c) + 0) := by rw [mean_add h1]; simp
        _ ≤ _ := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by linarith [paid_once h0 h1 hy K (w + y o) (by linarith [hy o])]) (h0 o)

section Good
variable {l : ℝ}

lemma step (hl : ∑ o, q o * Real.exp (-l * y o) ≤ 1) (w : ℝ) : ∑ o, q o * Real.exp (-l * (w + y o)) ≤ Real.exp (-l * w) := by
  calc _ = Real.exp (-l * w) * ∑ o, q o * Real.exp (-l * y o) := by rw [mul_sum]; exact sum_congr rfl fun o _ => by rw [mul_add, Real.exp_add]; ring
    _ ≤ _ := mul_le_of_le_one_right (Real.exp_pos _).le hl

lemma low (l0 : 0 ≤ l) {w : ℝ} (h : w < 0) : 1 ≤ Real.exp (-l * w) := Real.one_le_exp (by nlinarith)

theorem hope_dies (h0 : ∀ o, 0 ≤ q o) (l0 : 0 ≤ l) (hl : ∑ o, q o * Real.exp (-l * y o) ≤ 1) : ∀ K w, gone q y K w ≤ Real.exp (-l * w)
  | 0, w => by rw [gone]; split_ifs with h; exacts [low l0 h, (Real.exp_pos _).le]
  | K + 1, w => by
    rw [gone]; split_ifs with h
    · exact low l0 h
    · exact (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hope_dies h0 l0 hl K _) (h0 o)).trans (step hl w)

theorem hope_lives (h0 : ∀ o, 0 ≤ q o) (h1 : ∑ o, q o = 1) (l0 : 0 ≤ l) (hl : ∑ o, q o * Real.exp (-l * y o) ≤ 1) (hV : 0 ≤ ∑ o, q o * y o) : ∀ K w, K * (∑ o, q o * y o) - earn q y K w ≤ K * (∑ o, q o * y o) * Real.exp (-l * w)
  | 0, w => by simp [earn]
  | K + 1, w => by
    set V := ∑ o, q o * y o with hVd
    have e0 := Real.exp_pos (-l * w)
    have kv : 0 ≤ (K:ℝ) * V := mul_nonneg (Nat.cast_nonneg _) hV
    rw [earn]; push_cast
    split_ifs with h
    · rw [sub_zero]; exact le_mul_of_one_le_right (by linarith) (low l0 h)
    · have a1 : (K + 1) * V - ∑ o, q o * (y o + earn q y K (w + y o)) = ∑ o, q o * (K * V - earn q y K (w + y o)) := by
        simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, ← sum_mul, h1]; rw [← hVd]; ring
      have a2 : ∑ o, q o * (K * V - earn q y K (w + y o)) ≤ ∑ o, q o * (K * V * Real.exp (-l * (w + y o))) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hope_lives h0 h1 l0 hl hV K _) (h0 o)
      have a3 : ∑ o, q o * (K * V * Real.exp (-l * (w + y o))) = K * V * ∑ o, q o * Real.exp (-l * (w + y o)) := by rw [mul_sum univ _ (K * V)]; exact sum_congr rfl fun o _ => by ring
      have a4 := mul_le_mul_of_nonneg_left (step hl w) kv
      have a5 := mul_nonneg hV e0.le
      linarith
end Good

/-- **How fast doubt about hope fades.** Worths between `-c` and `g`, their mean `V > 0`. -/
theorem rate {c g : ℝ} (h0 : ∀ o, 0 ≤ q o) (h1 : ∑ o, q o = 1) (hc : 0 < c) (hg : c ≤ g) (hy : ∀ o, -c ≤ y o ∧ y o ≤ g) (hV : 0 ≤ ∑ o, q o * y o) (K : ℕ) (w : ℝ) :
    let V := ∑ o, q o * y o
    K * V - earn q y K w ≤ K * V * Real.exp (-(V / (g * c + (g - c) * V)) * w) := by
  intro V
  set S := g * c + (g - c) * V with hS
  have S0 : 0 < S := add_pos_of_pos_of_nonneg (mul_pos (hc.trans_le hg) hc) (mul_nonneg (by linarith) hV)
  have Vg : V ≤ g := by
    calc V ≤ ∑ o, q o * g := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hy o).2 (h0 o)
      _ = g := by rw [← sum_mul, h1, one_mul]
  have l0 : 0 ≤ V / S := div_nonneg hV S0.le
  have lc : V / S * c ≤ 1 := by
    rw [div_mul_eq_mul_div, div_le_one S0]
    have := mul_le_mul_of_nonneg_right Vg hc.le
    have := mul_nonneg (show 0 ≤ g - c by linarith) hV
    linarith
  refine hope_lives h0 h1 l0 ?_ hV K w
  have sq : ∑ o, q o * y o ^ 2 ≤ S := by
    calc _ ≤ ∑ o, q o * (g * c + (g - c) * y o) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by nlinarith [(hy o).1, (hy o).2]) (h0 o)
      _ = S := by rw [mean_add h1, hS, mul_sum]; congr 1; exact sum_congr rfl fun o _ => by ring
  have ex : ∀ x : ℝ, x ≤ 1 → Real.exp x ≤ 1 + x + x ^ 2 := fun x hx => by
    rcases le_or_gt (-1) x with h | h
    · have := (abs_le.1 (Real.abs_exp_sub_one_sub_id_le (abs_le.2 ⟨h, hx⟩))).2; linarith
    · have := Real.exp_le_one_iff.2 (show x ≤ 0 by linarith); nlinarith
  calc _ ≤ ∑ o, q o * (1 + (-(V / S) * y o + (V / S) ^ 2 * y o ^ 2)) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by
          have := ex (-(V / S) * y o) (by nlinarith [mul_le_mul_of_nonneg_left (hy o).1 l0])
          linarith [show (-(V / S) * y o) ^ 2 = (V / S) ^ 2 * y o ^ 2 by ring]) (h0 o)
    _ = 1 + (-(V / S) * V + (V / S) ^ 2 * ∑ o, q o * y o ^ 2) := by
      rw [mean_add h1]; congr 1; simp only [mul_add, sum_add_distrib, mul_sum, V]
      congr 1 <;> exact sum_congr rfl fun o _ => by ring
    _ ≤ 1 := by
      have := mul_le_mul_of_nonneg_left sq (sq_nonneg (V / S))
      have e : (V / S) ^ 2 * S = V / S * V := by field_simp
      linarith

/-- Laws that are hardly good are the worst, and cost about `K / H`. -/
theorem near {c g : ℝ} (h0 : ∀ o, 0 ≤ q o) (h1 : ∑ o, q o = 1) (hc : 0 < c) (hg : c ≤ g) (hy : ∀ o, -c ≤ y o ∧ y o ≤ g) (hV : 0 ≤ ∑ o, q o * y o) (small : ∑ o, q o * y o ≤ c) (K : ℕ) {H : ℝ} (hH : 0 < H) :
    K * (∑ o, q o * y o) - earn q y K H ≤ 2 * g * c * K / (Real.exp 1 * H) := by
  refine (rate h0 h1 hc hg hy hV K H).trans ?_
  set V := ∑ o, q o * y o
  have g0 := hc.trans_le hg
  have S0 : 0 < g * c + (g - c) * V := add_pos_of_pos_of_nonneg (mul_pos g0 hc) (mul_nonneg (by linarith) hV)
  have S1 : g * c + (g - c) * V ≤ 2 * g * c := by nlinarith [mul_le_mul_of_nonneg_left small (show 0 ≤ g - c by linarith)]
  have a1 : V / (2 * g * c) * H ≤ V / (g * c + (g - c) * V) * H := mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_left hV S0 S1) hH.le
  set t := V / (2 * g * c) * H with ht
  have a2 : t ≤ Real.exp (t - 1) := by linarith [Real.add_one_le_exp (t - 1)]
  have a3 : t * Real.exp (-t) ≤ Real.exp (-1) := by
    calc _ ≤ Real.exp (t - 1) * Real.exp (-t) := mul_le_mul_of_nonneg_right a2 (Real.exp_pos _).le
      _ = _ := by rw [← Real.exp_add]; congr 1; ring
  have e : (K:ℝ) * V = 2 * g * c * K / H * t := by rw [ht]; field_simp
  calc _ ≤ K * V * Real.exp (-t) := mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) (by positivity)
    _ = 2 * g * c * K / H * (t * Real.exp (-t)) := by rw [e]; ring
    _ ≤ 2 * g * c * K / H * Real.exp (-1) := mul_le_mul_of_nonneg_left a3 (by positivity)
    _ = _ := by rw [Real.exp_neg]; field_simp

/-- How often a rule tries if every try shows `b`. -/
def tried (b : O) (x : List (Option O) → Bool) : ℕ → List (Option O) → ℕ
  | 0, _ => 0
  | K + 1, h => if x h then tried b x K (some b :: h) + 1 else tried b x K (none :: h)

/-- **No rule has hope for nothing.** Tries that all fail tell a poor law from a good one only by their number. -/
theorem no_free_hope (h0 : ∀ o, 0 ≤ q o) (h1 : ∑ o, q o = 1) (hV : 0 ≤ ∑ o, q o * y o) (b : O) (x : List (Option O) → Bool) : ∀ K h,
    tried b x K h ≤ K ∧ q b ^ tried b x K h * ((K - tried b x K h) * ∑ o, q o * y o) ≤ K * (∑ o, q o * y o) - run q y x K h
  | 0, h => by simp [tried, run]
  | K + 1, h => by
    classical
    set V := ∑ o, q o * y o with hVd
    have up : ∀ h, 0 ≤ K * V - run q y x K h := fun h => by have := known (y := y) h0 h1 x K h; rw [max_eq_right hV] at this; linarith
    have qb : q b ≤ 1 := h1 ▸ single_le_sum (fun o _ => h0 o) (mem_univ b)
    rw [tried, run]
    split_ifs
    · obtain ⟨i1, i2⟩ := no_free_hope h0 h1 hV b x K (some b :: h)
      refine ⟨by omega, ?_⟩
      have a1 : ((K + 1 : ℕ):ℝ) * V - ∑ o, q o * (y o + run q y x K (some o :: h)) = ∑ o, q o * (K * V - run q y x K (some o :: h)) := by
        simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, ← sum_mul, h1]; rw [← hVd]; push_cast; ring
      have a2 : q b * (K * V - run q y x K (some b :: h)) ≤ ∑ o, q o * (K * V - run q y x K (some o :: h)) := single_le_sum (f := fun o => q o * (K * V - run q y x K (some o :: h))) (fun o _ => mul_nonneg (h0 o) (up _)) (mem_univ b)
      have a3 := mul_le_mul_of_nonneg_left i2 (h0 b)
      rw [a1, pow_succ]; push_cast; linarith
    · obtain ⟨i1, i2⟩ := no_free_hope h0 h1 hV b x K (none :: h)
      refine ⟨by omega, ?_⟩
      have a4 := mul_le_mul_of_nonneg_right (pow_le_one₀ (n := tried b x K (none :: h)) (h0 b) qb) hV
      push_cast; linarith

end HopeChecks
end Bamdp

#print axioms Bamdp.HopeChecks.state_is_stock
#print axioms Bamdp.HopeChecks.tries_iff
#print axioms Bamdp.HopeChecks.known
#print axioms Bamdp.HopeChecks.earn_is_run
#print axioms Bamdp.HopeChecks.each_apart
#print axioms Bamdp.HopeChecks.paid_once
#print axioms Bamdp.HopeChecks.hope_dies
#print axioms Bamdp.HopeChecks.hope_lives
#print axioms Bamdp.HopeChecks.rate
#print axioms Bamdp.HopeChecks.near
#print axioms Bamdp.HopeChecks.no_free_hope
