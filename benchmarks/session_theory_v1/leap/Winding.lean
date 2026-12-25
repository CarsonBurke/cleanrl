import Mathlib.Algebra.BigOperators.Pi
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic

/-!
# Winding classes and the price of an unseen skill

Part 1. `rate_objective_collapse`: on a state space that is a bounded cell repeated by Z^m, the total of ANY rate
objective along ANY trajectory is a linear function of the m winding counts, up to a constant independent of time.

Part 2. `no_agent_beats_running` / `commit_beats_running`: one life of N episodes, K programmes that may or may not pay,
and any history-dependent randomised agent. Worlds look the same until a programme has been practised n times. The
decision is then settled by prior mass per programme, whatever else the agent has seen.

Part 3. `same_winding_blind`: the counterexample to Part 1 as a guide to exploration.
-/

open Finset

namespace Winding

/-! ## Part 1 -/

/-- `x t = h t +ᵥ d t` with `d t` in the cell `D`. `f` changes by the additive amount `c g` under the symmetry `g`,
which is what makes its one-step change a function of the state seen modulo the symmetry. -/
theorem rate_objective_collapse {X : Type*} {m : ℕ} [AddAction (Fin m → ℤ) X] (D : Set X) (f : X → ℝ)
    (c : (Fin m → ℤ) →+ ℝ) (hf : ∀ g x, f (g +ᵥ x) = c g + f x) (B : ℝ) (hB : ∀ d ∈ D, |f d| ≤ B)
    (x : ℕ → X) (h : ℕ → Fin m → ℤ) (d : ℕ → X) (hd : ∀ t, d t ∈ D) (hx : ∀ t, x t = h t +ᵥ d t) (T : ℕ) :
    |∑ t ∈ range T, (f (x (t + 1)) - f (x t)) - ∑ i, ((h T i - h 0 i : ℤ) : ℝ) * c (Pi.single i 1)| ≤ 2 * B := by
  have hc : ∀ g : Fin m → ℤ, c g = ∑ i, (g i : ℝ) * c (Pi.single i 1) := by
    intro g
    conv_lhs => rw [← Finset.univ_sum_single g]
    rw [map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : (Pi.single i (g i) : Fin m → ℤ) = g i • Pi.single i 1 := by
      rw [← Pi.single_smul]; simp
    rw [this, map_zsmul]; simp
  have hdiff : ∑ i, ((h T i - h 0 i : ℤ) : ℝ) * c (Pi.single i 1) = c (h T) - c (h 0) := by
    rw [hc (h T), hc (h 0), ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    push_cast; ring
  rw [Finset.sum_range_sub (fun t => f (x t)), hdiff, hx T, hx 0, hf, hf]
  have h1 := abs_le.mp (hB _ (hd T)); have h0 := abs_le.mp (hB _ (hd 0))
  rw [abs_le]; constructor <;> linarith [h1.1, h1.2, h0.1, h0.2]

/-! ## Part 2 -/

section Life
variable {K : ℕ} {O Ω : Type*}

/-- An episode either runs (`none`) or practises programme `j`. A world is `none` (nothing else pays) or `some j`. -/
abbrev Act (K : ℕ) := Option (Fin K)

/-- History, newest episode first. -/
abbrev Hist (K : ℕ) (O : Type*) := List (Act K × O)

/-- Number of past episodes that practised `j`. -/
def cnt (h : Hist K O) (j : Fin K) : ℕ := h.countP (fun e => decide (e.1 = some j))

/-- How often the chosen programme has been practised already; running needs no count. -/
def age (h : Hist K O) : Act K → ℕ
  | none => 0
  | some j => cnt h j

/-- `obs w a k t` is everything seen in episode `t` of world `w` when doing `a` for the `k`-th time. -/
def hist (obs : Act K → Act K → ℕ → ℕ → O) (π : Hist K O → Act K) (w : Act K) : ℕ → Hist K O
  | 0 => []
  | t + 1 => let h := hist obs π w t; (π h, obs w (π h) (age h (π h)) t) :: h

/-- Return above running, summed over the first `T` episodes. -/
def total (obs : Act K → Act K → ℕ → ℕ → O) (g : Act K → Act K → ℕ → ℝ) (π : Hist K O → Act K) (w : Act K) (T : ℕ) : ℝ :=
  ∑ t ∈ range T, g w (π (hist obs π w t)) (age (hist obs π w t) (π (hist obs π w t)))

variable (obs : Act K → Act K → ℕ → ℕ → O) (g : Act K → Act K → ℕ → ℝ) (π : Hist K O → Act K)

lemma cnt_succ (w : Act K) (t : ℕ) (j : Fin K) : cnt (hist obs π w (t + 1)) j =
    cnt (hist obs π w t) j + if π (hist obs π w t) = some j then 1 else 0 := by
  simp [hist, cnt, List.countP_cons]

lemma cnt_le (w : Act K) (t : ℕ) (j : Fin K) : cnt (hist obs π w t) j ≤ t := by
  induction t with
  | zero => simp [hist, cnt]
  | succ t ih => rw [cnt_succ]; split_ifs <;> omega

/-- Worlds `none` and `some j` give the same episode unless `j` is being done for the `n`-th time or later. -/
def Alike (n : ℕ) : Prop := ∀ j a k t, (a ≠ some j ∨ k < n) → obs (some j) a k t = obs none a k t

/-- Until `j` has been practised `n` times the two lives are the same life. `v` is either world. -/
lemma same_life {n : ℕ} (hA : Alike obs n) (j : Fin K) (v : Act K) (hv : v = none ∨ v = some j) (t : ℕ)
    (hc : cnt (hist obs π v t) j ≤ n) : hist obs π (some j) t = hist obs π none t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [cnt_succ] at hc
    have e := ih (by omega)
    have ev : hist obs π v t = hist obs π none t := by rcases hv with rfl | rfl <;> simp [e]
    rw [ev] at hc
    have : obs (some j) (π (hist obs π none t)) (age (hist obs π none t) (π (hist obs π none t))) t =
        obs none (π (hist obs π none t)) (age (hist obs π none t) (π (hist obs π none t))) t := by
      apply hA
      by_cases ha : π (hist obs π none t) = some j
      · right; rw [ha] at hc ⊢; simp only [age, ite_true] at hc ⊢; omega
      · exact Or.inl ha
    simp only [hist, e, this]

/-- Running is the zero of the scale; practice costs at least `c` an episode; only the paying programme, once practised
`n` times, can earn more than running, and then by at most `Δ`. -/
structure Pays (n : ℕ) (c Δ : ℝ) : Prop where
  run : ∀ w k, g w none k ≤ 0
  cost : ∀ w j k, (w ≠ some j ∨ k < n) → g w (some j) k ≤ -c
  gain : ∀ j k, g (some j) (some j) k ≤ Δ

variable {g}

lemma total_null {n : ℕ} {c Δ : ℝ} (hP : Pays g n c Δ) (T : ℕ) :
    total obs g π none T ≤ -c * ∑ j, (cnt (hist obs π none T) j : ℝ) := by
  induction T with
  | zero => simp [total, hist, cnt]
  | succ T ih =>
    have hs : total obs g π none (T + 1) = total obs g π none T +
        g none (π (hist obs π none T)) (age (hist obs π none T) (π (hist obs π none T))) := by
      simp [total, sum_range_succ]
    simp only [cnt_succ, Nat.cast_add, sum_add_distrib, mul_add]
    rw [hs]
    refine add_le_add ih ?_
    cases ha : π (hist obs π none T) with
    | none => simpa using hP.run none _
    | some i =>
      have := hP.cost none i (age (hist obs π none T) (some i)) (Or.inl (by simp))
      simpa using this

lemma total_pay {n : ℕ} {c Δ : ℝ} (hc : 0 ≤ c) (hP : Pays g n c Δ) (j : Fin K) (T : ℕ) :
    total obs g π (some j) T ≤
      -c * (min (cnt (hist obs π (some j) T) j) n : ℕ) + Δ * (cnt (hist obs π (some j) T) j - n : ℕ) := by
  induction T with
  | zero => simp [total, hist, cnt]
  | succ T ih =>
    have hs : total obs g π (some j) (T + 1) = total obs g π (some j) T +
        g (some j) (π (hist obs π (some j) T)) (age (hist obs π (some j) T) (π (hist obs π (some j) T))) := by
      simp [total, sum_range_succ]
    rw [hs, cnt_succ]
    generalize hk : cnt (hist obs π (some j) T) j = k at ih ⊢
    by_cases ha : π (hist obs π (some j) T) = some j
    · rw [ha]; simp only [age, hk, ite_true]
      by_cases hkn : k < n
      · have := hP.cost (some j) j k (Or.inr hkn)
        have e1 : min (k + 1) n = min k n + 1 := by omega
        have e2 : k + 1 - n = k - n := by omega
        rw [e1, e2]; push_cast at ih ⊢; linarith
      · have := hP.gain j k
        have e1 : min (k + 1) n = min k n := by omega
        have e2 : k + 1 - n = (k - n) + 1 := by omega
        rw [e1, e2]; push_cast at ih ⊢; linarith
    · simp only [ha, ite_false, add_zero]
      have : g (some j) (π (hist obs π (some j) T)) (age (hist obs π (some j) T) (π (hist obs π (some j) T))) ≤ 0 := by
        cases hb : π (hist obs π (some j) T) with
        | none => exact hP.run _ _
        | some i =>
          have hij : (some j : Act K) ≠ some i := fun e => ha (by rw [hb, e])
          linarith [hP.cost (some j) i (age (hist obs π (some j) T) (some i)) (Or.inl hij)]
      linarith

/-- Programmes carried to `n` practices in the world where nothing pays. -/
def finished (n N : ℕ) : Finset (Fin K) := univ.filter fun j => n ≤ cnt (hist obs π none N) j

/-- Prior-weighted return above running, for one draw of all randomness. -/
def bayes (g : Act K → Act K → ℕ → ℝ) (p₀ : ℝ) (p : Fin K → ℝ) (N : ℕ) : ℝ :=
  p₀ * total obs g π none N + ∑ j, p j * total obs g π (some j) N

lemma bayes_le {n N : ℕ} {c Δ p₀ : ℝ} {p : Fin K → ℝ} (hc : 0 ≤ c) (hΔ : 0 ≤ Δ) (hp₀ : 0 ≤ p₀) (hp : ∀ j, 0 ≤ p j)
    (hA : Alike obs n) (hP : Pays g n c Δ) :
    bayes obs π g p₀ p N ≤ ∑ j ∈ finished obs π n N, (p j * ((N - n) * Δ - n * c) - p₀ * (n * c)) := by
  have h0 : total obs g π none N ≤ ∑ j ∈ finished obs π n N, -(n * c) := by
    refine (total_null obs π hP N).trans ?_
    rw [neg_mul, sum_neg_distrib, neg_le_neg_iff, mul_sum]
    refine (sum_le_sum fun j hj => ?_).trans (sum_le_sum_of_subset_of_nonneg (subset_univ _) fun j _ _ => by positivity)
    have : (n : ℝ) ≤ cnt (hist obs π none N) j := by exact_mod_cast (mem_filter.mp hj).2
    nlinarith
  have hj : ∀ j, total obs g π (some j) N ≤ if j ∈ finished obs π n N then (N - n) * Δ - n * c else 0 := by
    intro j
    have ht := total_pay obs π hc hP j N
    split_ifs with hm
    · have hn : n ≤ cnt (hist obs π (some j) N) j := by
        by_contra hlt
        have e := same_life obs π hA j (some j) (Or.inr rfl) N (by omega)
        rw [e] at hlt; exact hlt (mem_filter.mp hm).2
      have hN := cnt_le obs π (some j) N j
      rw [min_eq_right hn, Nat.cast_sub hn] at ht
      have : (cnt (hist obs π (some j) N) j : ℝ) ≤ N := by exact_mod_cast hN
      nlinarith
    · have hlt : cnt (hist obs π none N) j < n := by
        by_contra hge; exact hm (mem_filter.mpr ⟨mem_univ _, by omega⟩)
      have e := same_life obs π hA j none (Or.inl rfl) N hlt.le
      rw [e, Nat.sub_eq_zero_of_le hlt.le] at ht
      have : 0 ≤ c * (min (cnt (hist obs π none N) j) n : ℕ) := by positivity
      simp only [Nat.cast_zero, mul_zero, add_zero] at ht; linarith
  unfold bayes
  rw [sum_sub_distrib, sub_eq_neg_add]
  refine add_le_add ?_ ?_
  · calc p₀ * total obs g π none N ≤ p₀ * ∑ j ∈ finished obs π n N, -(n * c) := mul_le_mul_of_nonneg_left h0 hp₀
      _ = _ := by rw [mul_sum, ← sum_neg_distrib]; exact sum_congr rfl fun _ _ => by ring
  · calc ∑ j, p j * total obs g π (some j) N
        ≤ ∑ j, p j * (if j ∈ finished obs π n N then (N - n) * Δ - n * c else 0) :=
          sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hj j) (hp j)
      _ = _ := by simp [mul_ite, sum_ite_mem]

/-- **No agent beats running** when every programme's prior mass is below cost over gain. Randomness of worlds and agent
is the finite draw `ω`: `obs ω` and `π ω` may depend on it in any way. -/
theorem no_agent_beats_running [Fintype Ω] (μ : Ω → ℝ) (hμ : ∀ ω, 0 ≤ μ ω)
    (obs : Ω → Act K → Act K → ℕ → ℕ → O) (g : Ω → Act K → Act K → ℕ → ℝ) (π : Ω → Hist K O → Act K)
    {n N : ℕ} {c Δ p₀ : ℝ} {p : Fin K → ℝ} (hc : 0 ≤ c) (hΔ : 0 ≤ Δ) (hp₀ : 0 ≤ p₀) (hp : ∀ j, 0 ≤ p j)
    (hA : ∀ ω, Alike (obs ω) n) (hP : ∀ ω, Pays (g ω) n c Δ)
    (thin : ∀ j, p j * ((N - n) * Δ - n * c) ≤ p₀ * (n * c)) :
    ∑ ω, μ ω * bayes (obs ω) (π ω) (g ω) p₀ p N ≤ 0 :=
  sum_nonpos fun ω _ => mul_nonpos_of_nonneg_of_nonpos (hμ ω) <|
    (bayes_le (obs ω) (π ω) hc hΔ hp₀ hp (hA ω) (hP ω)).trans (sum_nonpos fun j _ => by linarith [thin j])

/-- Practise `j` for `n + 1` episodes, and go on only if some episode showed that it pays. -/
def commit (n : ℕ) (tell : O → Bool) (j : Fin K) : Hist K O → Act K :=
  fun h => if h.length ≤ n ∨ (∃ e ∈ h, tell e.2 = true) then some j else none

/-- **Committing beats running** above a matching threshold. Here the payoffs are exact and episode `n` tells. -/
theorem commit_beats_running {n N : ℕ} {c Δ p₀ : ℝ} {p : Fin K → ℝ} (hN : n < N) (hsum : p₀ + ∑ i, p i = 1)
    (tell : O → Bool) (j : Fin K)
    (htell : ∀ w k t, tell (obs w (some j) k t) = decide (w = some j ∧ n ≤ k))
    (hrunobs : ∀ w k t, tell (obs w none k t) = false)
    (hrun : ∀ w k, g w none k = 0) (hcost : ∀ w k, (w ≠ some j ∨ k < n) → g w (some j) k = -c)
    (hgain : ∀ k, n ≤ k → g (some j) (some j) k = Δ)
    (thick : (1 - p j) * ((n + 1) * c) < p j * ((N - n) * Δ - n * c)) :
    0 < bayes obs (commit n tell j) g p₀ p N := by
  set σ := commit (K := K) n tell j with hσ
  have hlen : ∀ w t, (hist obs σ w t).length = t := by
    intro w t; induction t with
    | zero => rfl
    | succ t ih => simp [hist, ih]
  -- the paying world: practise for ever
  have hpay : ∀ t, cnt (hist obs σ (some j) t) j = t ∧ (n < t → ∃ e ∈ hist obs σ (some j) t, tell e.2 = true) ∧
      σ (hist obs σ (some j) t) = some j := by
    intro t; induction t with
    | zero => refine ⟨by simp [hist, cnt], by omega, by simp [hσ, commit, hist]⟩
    | succ t ih =>
      obtain ⟨h1, h2, h3⟩ := ih
      have hc' : cnt (hist obs σ (some j) (t + 1)) j = t + 1 := by rw [cnt_succ, h1, h3]; simp
      have he : n < t + 1 → ∃ e ∈ hist obs σ (some j) (t + 1), tell e.2 = true := by
        intro hlt
        refine ⟨_, List.mem_cons_self, ?_⟩
        simp only [h3, age, h1, htell]; simp; omega
      refine ⟨hc', he, ?_⟩
      simp only [hσ, commit]; rw [ite_eq_left]
      by_cases hle : t + 1 ≤ n
      · left; rw [← hσ, hlen]; exact hle
      · right; exact he (by omega)
  have tpay : total obs g σ (some j) N = (N - n) * Δ - n * c := by
    unfold total
    have : ∀ t ∈ range N, g (some j) (σ (hist obs σ (some j) t))
        (age (hist obs σ (some j) t) (σ (hist obs σ (some j) t))) = if t < n then -c else Δ := by
      intro t _
      obtain ⟨h1, -, h3⟩ := hpay t
      rw [h3]; simp only [age, h1]
      split_ifs with ht
      · exact hcost _ _ (Or.inr ht)
      · exact hgain _ (by omega)
    rw [sum_congr rfl this, sum_ite]
    have a1 : (range N).filter (· < n) = range n := by ext; simp; omega
    have a2 : ((range N).filter (fun t => ¬ t < n)).card = N - n := by
      have := card_filter_add_card_filter_not (s := range N) (p := (· < n))
      rw [a1] at this; simp only [card_range] at this; omega
    simp only [sum_const, a1, a2, card_range, nsmul_eq_mul, Nat.cast_sub hN.le]; ring
  -- every other world: n + 1 practices, then run
  have hother : ∀ w : Act K, w ≠ some j → total obs g σ w N = -((n + 1) * c) := by
    intro w hw
    have hq : ∀ t, ∀ e ∈ hist obs σ w t, tell e.2 = false := by
      intro t; induction t with
      | zero => simp [hist]
      | succ t ih =>
        intro e he
        rcases List.mem_cons.mp he with rfl | he
        · by_cases hb : (hist obs σ w t).length ≤ n ∨ ∃ e ∈ hist obs σ w t, tell e.2 = true
          · have : σ (hist obs σ w t) = some j := by simp only [hσ, commit] at hb ⊢; rw [ite_eq_left hb]
            simp only [this, htell]; simp [hw]
          · have : σ (hist obs σ w t) = none := by simp only [hσ, commit] at hb ⊢; rw [ite_eq_right hb]
            simp only [this, hrunobs]
        · exact ih e he
    unfold total
    have : ∀ t ∈ range N, g w (σ (hist obs σ w t)) (age (hist obs σ w t) (σ (hist obs σ w t))) =
        if t < n + 1 then -c else 0 := by
      intro t _
      have hno : ¬ ∃ e ∈ hist obs σ w t, tell e.2 = true := by
        rintro ⟨e, he, h⟩; rw [hq t e he] at h; cases h
      split_ifs with ht
      · have : σ (hist obs σ w t) = some j := by
          have hl := hlen w t
          simp only [hσ, commit] at hl hno ⊢; rw [ite_eq_left (Or.inl (by omega))]
        rw [this]; exact hcost _ _ (Or.inl hw)
      · have : σ (hist obs σ w t) = none := by
          have hl := hlen w t
          simp only [hσ, commit] at hl hno ⊢; rw [ite_eq_right]; rintro (h | h)
          · omega
          · exact hno h
        rw [this]; exact hrun _ _
    have a1 : (range N).filter (· < n + 1) = range (n + 1) := by ext; simp; omega
    rw [sum_congr rfl this, sum_ite, a1, sum_const, sum_const_zero, card_range, nsmul_eq_mul]
    push_cast; ring
  unfold bayes
  rw [hother none (by simp), ← add_sum_erase univ _ (mem_univ j), tpay,
    sum_congr rfl fun i hi => by rw [hother (some i) (by simpa using (mem_erase.mp hi).1)], ← sum_mul]
  have hs : p₀ + (p j + ∑ i ∈ univ.erase j, p i) = 1 := by rw [add_sum_erase univ _ (mem_univ j)]; exact hsum
  have hr : ∑ i ∈ univ.erase j, p i = 1 - p j - p₀ := by linarith
  rw [hr]; linarith

/-- The two thresholds on one concrete family, so neither set of hypotheses is empty. `K` programmes share prior mass `q`
equally. Below the line no agent gains; above it some agent does. The lines differ by the factor `(1 - q)` and one episode. -/
theorem mass_per_programme_decides (K n N : ℕ) (hK : 0 < K) (hN : n < N) (c Δ q : ℝ) (hc : 0 ≤ c) (hΔ : 0 ≤ Δ)
    (hq : 0 ≤ q) (hq1 : q ≤ 1) :
    let obs : Act K → Act K → ℕ → ℕ → Bool := fun w a k _ => decide (a ≠ none ∧ w = a ∧ n ≤ k)
    let g : Act K → Act K → ℕ → ℝ := fun w a k => if a = none then 0 else if w = a ∧ n ≤ k then Δ else -c
    (q / K * ((N - n) * Δ - n * c) ≤ (1 - q) * (n * c) →
      ∀ π : Hist K Bool → Act K, bayes obs π g (1 - q) (fun _ => q / K) N ≤ 0) ∧
    ((1 - q / K) * ((n + 1) * c) < q / K * ((N - n) * Δ - n * c) →
      ∃ π : Hist K Bool → Act K, 0 < bayes obs π g (1 - q) (fun _ => q / K) N) := by
  intro obs g
  constructor
  · intro thin π
    have hA : Alike obs n := by
      intro j a k t h
      cases a with
      | none => simp [obs]
      | some i =>
        simp only [obs, decide_eq_decide]
        constructor
        · rintro ⟨_, e, hk⟩; rcases h with h | h
          · exact absurd e.symm h
          · omega
        · rintro ⟨_, e, _⟩; cases e
    have hP : Pays g n c Δ := by
      refine ⟨fun w k => by simp [g], fun w j k h => ?_, fun j k => ?_⟩
      · have : ¬ (w = some j ∧ n ≤ k) := by rintro ⟨e, hk⟩; rcases h with h | h; exacts [h e, by omega]
        simp [g, this]
      · by_cases hk : n ≤ k
        · simp [g, hk]
        · simp only [g, hk, and_false]; simp; linarith
    refine (bayes_le obs π hc hΔ (by linarith) (fun _ => by positivity) hA hP).trans (sum_nonpos fun j _ => ?_)
    linarith
  · intro thick
    refine ⟨commit n id ⟨0, hK⟩, commit_beats_running obs hN ?_ id ⟨0, hK⟩ ?_ ?_ ?_ ?_ ?_ thick⟩
    · have : (K : ℝ) ≠ 0 := by positivity
      simp; field_simp; ring
    · intro w k t; simp [obs]
    · intro w k t; simp [obs]
    · intro w k; simp [g]
    · intro w k h
      have : ¬ (w = some (⟨0, hK⟩ : Fin K) ∧ n ≤ k) := by rintro ⟨e, hk⟩; rcases h with h | h; exacts [h e, by omega]
      simp [g, this]
    · intro k hk; simp [g, hk]

end Life

/-! ## Part 3 -/

/-- Two states, no winding at all. Every rate objective totals at most `2 B` for ever, along the resting life and along the
alternating life alike, yet alternating earns 1 a step and resting earns 0. Rate practice cannot point to it. -/
theorem same_winding_blind : ∃ (r : Bool → Bool → ℝ) (rest alt : ℕ → Bool),
    (∀ (f : Bool → ℝ) (B : ℝ), (∀ s, |f s| ≤ B) → ∀ T, |∑ t ∈ range T, (f (alt (t + 1)) - f (alt t))| ≤ 2 * B ∧
      |∑ t ∈ range T, (f (rest (t + 1)) - f (rest t))| ≤ 2 * B) ∧
    (∀ T, ∑ t ∈ range T, r (rest t) (rest (t + 1)) = 0) ∧ (∀ T, ∑ t ∈ range T, r (alt t) (alt (t + 1)) = T) := by
  refine ⟨fun a b => if a = b then 0 else 1, fun _ => false, fun t => decide (t % 2 = 1), ?_, by simp, ?_⟩
  · intro f B hB T
    rw [sum_range_sub (fun t => f (decide (t % 2 = 1))), sum_range_sub (fun _ => f false)]
    constructor
    · have a := abs_le.mp (hB (decide (T % 2 = 1))); have b := abs_le.mp (hB (decide (0 % 2 = 1)))
      rw [abs_le]; constructor <;> linarith [a.1, a.2, b.1, b.2]
    · simp; linarith [(abs_nonneg _).trans (hB false)]
  · intro T
    have : ∀ t : ℕ, (decide (t % 2 = 1) = decide ((t + 1) % 2 = 1)) = False := by
      intro t; simp only [eq_iff_iff, iff_false, decide_eq_decide]; omega
    simp [this]

end Winding

#print axioms Winding.rate_objective_collapse
#print axioms Winding.no_agent_beats_running
#print axioms Winding.commit_beats_running
#print axioms Winding.mass_per_programme_decides
#print axioms Winding.same_winding_blind
