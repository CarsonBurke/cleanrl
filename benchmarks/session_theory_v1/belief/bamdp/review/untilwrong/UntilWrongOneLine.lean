import BamdpOneLine
import UntilWrongByDone

/-!
# A reading of `BamdpOneLine`

**The log of `near_any` isn't needed.** `four`: with finitely many ways there is, for every record to start from, one agent that isn't told how long it lives and loses at most `4` times what ANY agent loses, at every length. It lives best plans one after another, each as long as the best loss from the start stays under twice what was allowed the plan before. All it uses is `ahead_next`: later records are no worse to plan from. `near_any` is that and a plan as long as what was lived. What `near_any` keeps over this: its agent chooses by the record and `m` alone, and is one for all records to start from.

**The line of one ask, priced at each record and not at the start.** `line_direct`: if at every record some way has a line of at most `cert + (1 - q) (m + 1) cert + a √(m + 1)`, the agent of one ask loses at most `(2 / q) (cert + 2 a √N)`. No log, no curvature, any corners; and it holds where `leaves` makes `one_line` empty, as where an episode tells nothing with chance `1 - q`.

**In bodies.** `cert_sure`: with a bend, `cert` is between the doubt and `κ` times it. `bent_line`: so where the best way by `count_done` costs `a √(m + 1)`, the agent of the LINE (not of the doubt) loses at most `2 κ s₀ + 4 κ a √N`. `chain_line`: so in the linear-quadratic chain, `2 s₀ + 18 d Y √(N reach ρ) / b`. It is assumed there that the least of the line is found (`Lives` with `e = 0`).

**Not in Lean.** For the agents of the line itself the log is real. Hidden numbers `w 1 … w K`; not to know `w i` costs `2 ^ -i` an episode; to be told one costs `1`, to be told all costs `3` (an ask is two acts with keys that cancel in what is paid). At `m = 2 ^ i` the line asks for the `i`th alone. Computed, `K = 14`, `N = 2 ^ 14`: it loses 28.8, and asking for all at once 4; planning as deep as it has lived, 22.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OneLine
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone
namespace Checks
local notation "sure" => PricedEpisodes.doubt

section Plans
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {act : ℕ → H → U}

/-! ### Best plans of any length, and with no end -/

lemma tell_sup {f : ℕ → H → ℝ≥0∞} (hf : ∀ n, Measurable (f n)) (mono : Monotone f) (u o l) : ∀ w h, B.tell M (fun _ h => ⨆ n, f n h) u o l w h = ⨆ n, B.tell M (fun _ h => f n h) u o l w h := by
  induction l with
  | zero => exact fun _ _ => rfl
  | succ l ih =>
    intro w h
    have mt : ∀ n, Measurable fun y => nrm Y (B.key l u o ⬝ᵥ w) y * B.tell M (fun _ h => f n h) u o l w (M.nx h (B.key l u o) y) := fun n =>
      (nrm_meas _).mul ((B.tell_meas M (f := fun _ h => f n h) (snd_meas (hf n)) o l).comp ((measurable_const (a := u)).prodMk ((measurable_const (a := w)).prodMk (M.mnx.comp ((measurable_const (a := h)).prodMk ((measurable_const (a := B.key l u o)).prodMk measurable_id))))))
    simp only [Body.tell, ih, ENNReal.mul_iSup]
    refine lintegral_iSup mt fun n n' hn y => mul_le_mul_right ?_ _
    exact tell_goes B M u o l w _ fun h' _ => mono hn h'

lemma next_sup {f : ℕ → H → ℝ≥0∞} (hf : ∀ n, Measurable (f n)) (mono : Monotone f) (h u) : next B M (fun h => ⨆ n, f n h) h u = ⨆ n, next B M (f n) h u := by
  have mt : ∀ o n, Measurable fun w => M.bel h w * B.tell M (fun _ h => f n h) u o L w h := fun o n =>
    (M.bel_meas h).mul ((B.tell_meas M (f := fun _ h => f n h) (snd_meas (hf n)) o L).comp ((measurable_const (a := u)).prodMk (measurable_id.prodMk (measurable_const (a := h)))))
  have mm : ∀ o, Monotone fun n => ∫⁻ w, M.bel h w * B.tell M (fun _ h => f n h) u o L w h := fun o n n' hn => lintegral_mono fun w => mul_le_mul_right (tell_goes B M u o L w h fun h' _ => mono hn h') _
  simp only [next, after]
  rw [← ENNReal.finsetSum_iSup_of_monotone (f := fun o n => ENNReal.ofReal (B.p u o) * ∫⁻ w, M.bel h w * B.tell M (fun _ h => f n h) u o L w h) fun o n n' hn => mul_le_mul_right (mm o hn) _]
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [← ENNReal.mul_iSup]
  congr 1
  simp only [tell_sup hf mono, ENNReal.mul_iSup]
  exact lintegral_iSup (mt o) fun n n' hn w => mul_le_mul_right (tell_goes B M u o L w h fun h' _ => mono hn h') _

variable (B M top) in
/-- What the best plan of `n` episodes loses. -/
noncomputable def best (n : ℕ) (h : H) : ℝ≥0∞ := ahead B M top n 0 h

variable (B M top) in
/-- What a best plan loses: of `d + 1` episodes, or with no end. -/
noncomputable def costs : Option ℕ → H → ℝ≥0∞
  | some d, h => best B M top (d + 1) h
  | none, h => ⨆ n, best B M top n h

/-- What is left of a plan after an episode of it, if anything is. -/
def left : Option ℕ → Option (Option ℕ)
  | some 0 => none
  | some (d + 1) => some (some d)
  | none => some none

lemma best_zero (h : H) : best B M top 0 h = 0 := by simp [best, ahead]

lemma best_mono (n) : ∀ h, best B M top n h ≤ best B M top (n + 1) h := by
  induction n with
  | zero => intro h; rw [best_zero]; exact zero_le
  | succ n ih => exact fun h => iInf_mono fun u => add_le_add le_rfl (next_mono B M ih h u)

lemma best_mono' : Monotone (best B M top) := monotone_nat_of_le_succ fun n h => best_mono n h

lemma best_meas [Countable U] (ht : Measurable top) (n) : Measurable (best B M top n) := ahead_meas ht ((cert_meas_of ht).const_mul _) n

lemma best_next [Countable U] (hY : 0 < Y) (ht : Measurable top) (n h a) : next B M (best B M top n) h a ≤ best B M top n h := ahead_next hY ht ENNReal.zero_ne_top (fun d => best_meas ht d) n h a

/-- The best plan of `n` episodes loses no more than any agent does in `n`. -/
lemma best_le [Countable U] (ht : Measurable top) (ha : ∀ m, Measurable (act m)) (n m h) : best B M top n h ≤ lost B M top act n m h := by
  have := ahead_any (B := B) (M := M) (act := act) ht ha ENNReal.zero_ne_top n m h
  rwa [zero_mul, add_zero] at this

lemma costs_meas [Countable U] (ht : Measurable top) : ∀ p, Measurable (costs B M top p)
  | some d => best_meas ht (d + 1)
  | none => Measurable.iSup fun n => best_meas ht n

lemma costs_next [Countable U] (hY : 0 < Y) (ht : Measurable top) : ∀ p h a, next B M (costs B M top p) h a ≤ costs B M top p h
  | some d, h, a => best_next hY ht (d + 1) h a
  | none, h, a => by
    refine (next_sup (fun n => best_meas ht n) best_mono' h a).le.trans (iSup_mono fun n => best_next hY ht n h a)

variable (B M top) in
/-- What is lost by a way, and by what is left of the plan. -/
noncomputable def pays (p : Option ℕ) (h : H) (u : U) : ℝ≥0∞ := lacks B M top h u + ((left p).elim 0 fun p' => next B M (costs B M top p') h u)

/-- A best plan has at each record a best way, with no end to it too. -/
lemma has_way [Finite U] [Nonempty U] (hY : 0 < Y) (ht : Measurable top) (p h) : ∃ u, pays B M top p h u ≤ costs B M top p h := by
  have some_least : ∀ f : U → ℝ≥0∞, ∃ u, f u ≤ ⨅ u, f u := fun f => by
    obtain ⟨u, hu⟩ := exists_eq_ciInf_of_finite (f := f); exact ⟨u, hu.le⟩
  match p with
  | some 0 =>
    obtain ⟨u, hu⟩ := some_least fun u => line B M top 0 0 h u
    refine ⟨u, ?_⟩
    simp only [pays, left, Option.elim, add_zero]
    exact le_self_add.trans hu
  | some (d + 1) => exact some_least fun u => line B M top (d + 1) 0 h u
  | none =>
    obtain ⟨u, hu⟩ := some_least fun u => ⨆ n, line B M top n 0 h u
    refine ⟨u, ?_⟩
    have e : pays B M top none h u = ⨆ n, line B M top n 0 h u := by
      simp only [pays, left, Option.elim, line]
      rw [← ENNReal.add_iSup]
      exact congrArg _ (next_sup (fun n => best_meas ht n) best_mono' h u)
    have mo : ∀ u, Monotone fun n => line B M top n 0 h u := fun u n n' hn => add_le_add le_rfl (next_mono B M (fun h => best_mono' hn h) h u)
    rw [e]
    refine hu.trans ?_
    rw [← iSup_iInf_of_monotone mo]
    exact iSup_le fun n => le_iSup (fun n => best B M top n h) (n + 1)

/-! ### One plan after another -/

/-- Where an agent is that lives plans of lengths `T 0, T 1, …`: in which, and what is left of it. -/
def place (T : ℕ → Option ℕ) : ℕ → ℕ × Option ℕ
  | 0 => (0, T 0)
  | m + 1 => match left (place T m).2 with
    | none => ((place T m).1 + 1, T ((place T m).1 + 1))
    | some p => ((place T m).1, p)

lemma place_up (T : ℕ → Option ℕ) (m) : (place T m).1 ≤ (place T (m + 1)).1 := by
  rw [place]; cases left (place T m).2 <;> simp

/-- A plan is over before the next begins. -/
lemma place_far (T : ℕ → Option ℕ) (m) : (∀ d, T (place T m).1 = some d → ∃ d', (place T m).2 = some d' ∧ d ≤ m + d') ∧ (T (place T m).1 = none → (place T m).2 = none) ∧ ∀ j, (place T m).1 = j + 1 → ∃ d, T j = some d ∧ d + 1 ≤ m := by
  induction m with
  | zero => exact ⟨fun d h => ⟨d, h, by omega⟩, fun h => h, fun j h => by simp [place] at h⟩
  | succ m ih =>
    obtain ⟨i1, i2, i3⟩ := ih
    rw [place]
    rcases hT : T (place T m).1 with _ | d
    · have e := i2 hT
      simp only [e, left]
      refine ⟨fun d h => by rw [hT] at h; simp at h, fun _ => trivial, fun j hj => ?_⟩
      obtain ⟨d, h1, h2⟩ := i3 j hj; exact ⟨d, h1, by omega⟩
    · obtain ⟨d', h1, h2⟩ := i1 d hT
      rcases d' with _ | d'
      · simp only [h1, left]
        refine ⟨fun d h => ⟨d, h, by omega⟩, fun h => h, fun j hj => ?_⟩
        obtain rfl : (place T m).1 = j := by omega
        exact ⟨d, hT, by omega⟩
      · simp only [h1, left]
        refine ⟨fun d₁ h => ⟨d', rfl, ?_⟩, fun h => by rw [hT] at h; simp at h, fun j hj => ?_⟩
        · rw [hT] at h; simp only [Option.some.injEq] at h; omega
        · obtain ⟨d, h1, h2⟩ := i3 j hj; exact ⟨d, h1, by omega⟩

/-- **Plans one after another lose no more than each would from the start.** -/
lemma one_by_one [Countable U] (hY : 0 < Y) (ht : Measurable top) (T : ℕ → Option ℕ) (ha : ∀ m h, pays B M top (place T m).2 h (act m h) ≤ costs B M top (place T m).2 h) (K n) :
    ∀ m, (∀ i < n, (place T (m + i)).1 ≤ K) → ∀ h, lost B M top act n m h ≤ costs B M top (place T m).2 h + ∑ j ∈ Ico ((place T m).1 + 1) (K + 1), costs B M top (T j) h := by
  induction n with
  | zero => exact fun _ _ _ => zero_le
  | succ n ih =>
    intro m hm h
    have h1 := ih (m + 1) fun i hi => by have := hm (i + 1) (by omega); rwa [show m + (i + 1) = m + 1 + i by ring] at this
    have mS : ∀ s : Finset ℕ, Measurable fun h => ∑ j ∈ s, costs B M top (T j) h := fun s => Finset.measurable_sum _ fun j _ => costs_meas ht _
    have nS : ∀ s : Finset ℕ, next B M (fun h => ∑ j ∈ s, costs B M top (T j) h) h (act m h) ≤ ∑ j ∈ s, costs B M top (T j) h := fun s => by
      rw [next_sum B M s (fun j => costs_meas ht _) hY]; exact sum_le_sum fun j _ => costs_next hY ht _ h _
    have h0 := ha m h
    rw [lost]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · have : next B M (lost B M top act 0 (m + 1)) h (act m h) = 0 := next_const B M hY 0 h _
      rw [this, add_zero]
      exact (le_self_add.trans h0).trans le_self_add
    rcases e : left (place T m).2 with _ | p
    · have e1 : place T (m + 1) = ((place T m).1 + 1, T ((place T m).1 + 1)) := by rw [place, e]
      have lK : (place T m).1 + 1 ≤ K := by have := hm 1 (by omega); rwa [e1] at this
      rw [e1] at h1
      rw [pays, e] at h0; simp only [Option.elim, add_zero] at h0
      refine add_le_add h0 ?_
      rw [Finset.sum_eq_sum_Ico_succ_bot (by omega)]
      have h2 : ∀ h, lost B M top act n (m + 1) h ≤ ∑ j ∈ Ico ((place T m).1 + 1) (K + 1), costs B M top (T j) h := fun h => by
        rw [Finset.sum_eq_sum_Ico_succ_bot (by omega)]; exact h1 h
      rw [← Finset.sum_eq_sum_Ico_succ_bot (f := fun j => costs B M top (T j) h) (by omega : (place T m).1 + 1 < K + 1)]
      exact (next_mono B M h2 h _).trans (nS _)
    · have e1 : place T (m + 1) = ((place T m).1, p) := by rw [place, e]
      rw [e1] at h1
      rw [pays, e] at h0; simp only [Option.elim] at h0
      calc _ ≤ lacks B M top h (act m h) + (next B M (costs B M top p) h (act m h) + ∑ j ∈ Ico ((place T m).1 + 1) (K + 1), costs B M top (T j) h) := by
            refine add_le_add le_rfl ((next_mono B M h1 h _).trans ?_)
            rw [next_add B M (costs_meas ht p)]; exact add_le_add le_rfl (nS _)
        _ ≤ _ := by rw [← add_assoc]; exact add_le_add h0 le_rfl

/-- The longest plan that loses no more than `b`. -/
lemma longest {V : ℕ → ℝ≥0∞} (hV : Monotone V) {b : ℝ≥0∞} (h1 : V 1 ≤ b) : (∀ n, V n ≤ b) ∨ ∃ d, V (d + 1) ≤ b ∧ b < V (d + 2) := by
  classical
  by_cases h : ∀ n, V n ≤ b
  · exact Or.inl h
  · push Not at h
    have hf := Nat.find_spec h
    have hm := fun i (hi : i < Nat.find h) => not_lt.1 (Nat.find_min h hi)
    have : 2 ≤ Nat.find h := by
      by_contra hc
      exact absurd hf (not_lt.2 ((hV (by omega : Nat.find h ≤ 1)).trans h1))
    refine Or.inr ⟨Nat.find h - 2, hm _ (by omega), ?_⟩
    rwa [show Nat.find h - 2 + 2 = Nat.find h by omega]

/-- **Not being told how long it lives costs a factor of `4` and no log, in every body with finitely many ways.** For the record `h` to start from there is one agent; for every length and every other agent. -/
theorem four [Finite U] [Nonempty U] (B : Body k U O L) (M : Mind k H Y) (hY : 0 < Y) (ht : Measurable top) (h : H) :
    ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ ∀ N, 0 < N → ∀ σ' : ℕ → H → U, (∀ n, Measurable (σ' n)) →
      ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 4 * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  classical
  have : Countable U := Finite.to_countable
  set V : ℕ → ℝ≥0∞ := fun n => best B M top n h with hV
  have mV : Monotone V := fun n n' hn => best_mono' hn h
  -- the plans: the `j`th loses `2 ^ j` times one episode's loss at most, from the start
  have pl : ∀ j : ℕ, ∃ p : Option ℕ, costs B M top p h ≤ 2 ^ j * V 1 ∧ ∀ d, p = some d → 2 ^ j * V 1 < V (d + 2) := fun j => by
    rcases longest mV (b := 2 ^ j * V 1) (le_mul_of_one_le_left' (one_le_pow₀ (by norm_num))) with h1 | ⟨d, h1, h2⟩
    · exact ⟨none, iSup_le h1, fun d hd => by simp at hd⟩
    · exact ⟨some d, h1, fun d' hd => by rwa [← Option.some.inj hd]⟩
  choose T hT1 hT2 using pl
  obtain ⟨a, sa⟩ := exists_surjective_nat U
  have mp : ∀ p u, Measurable fun h => pays B M top p h u := fun p u => by
    refine (lacks_meas ht u).add ?_
    rcases left p with _ | p'
    · exact measurable_const
    · exact next_meas B M (costs_meas ht p') u
  have ex : ∀ m h, ∃ i, pays B M top (place T m).2 h (a i) ≤ costs B M top (place T m).2 h := fun m h => by
    obtain ⟨u, hu⟩ := has_way (B := B) (M := M) hY ht (place T m).2 h
    obtain ⟨i, rfl⟩ := sa u; exact ⟨i, hu⟩
  refine ⟨fun m h => a (Nat.find (ex m h)), ?_, ?_⟩
  · exact fun m => measurable_from_nat.comp (measurable_find (ex m) fun i => measurableSet_le (mp _ _) (costs_meas ht _))
  intro N hN σ' hσ'
  have ma : ∀ m, Measurable ((fun m h => a (Nat.find (ex m h)) : ℕ → H → U) m) := fun m => measurable_from_nat.comp (measurable_find (ex m) fun i => measurableSet_le (mp _ _) (costs_meas ht _))
  have ha' : ∀ m, Measurable ((fun m => σ' (N - 1 - m)) m) := fun m => hσ' _
  have e1 := lost_is (B := B) (M := M) hY ht ha' N N le_rfl h
  simp only [lose_run N N le_rfl] at e1
  rw [lost_is hY ht ma N N le_rfl, e1, Nat.sub_self]
  refine le_trans ?_ (mul_le_mul_right (best_le ht ha' N 0 h) 4)
  change _ ≤ 4 * V N
  set K := (place T (N - 1)).1 with hK
  have pm : Monotone fun m => (place T m).1 := monotone_nat_of_le_succ (place_up T)
  have h1 := one_by_one (B := B) (M := M) hY ht T (fun m h => Nat.find_spec (ex m h)) K N 0 (fun i hi => pm (by omega : 0 + i ≤ N - 1)) h
  have h2 : lost B M top (fun m h => a (Nat.find (ex m h))) N 0 h ≤ ∑ j ∈ range (K + 1), 2 ^ j * V 1 := by
    refine h1.trans ?_
    rw [Finset.range_eq_Ico, Finset.sum_eq_sum_Ico_succ_bot (Nat.succ_pos K)]
    exact add_le_add (hT1 0) (sum_le_sum fun j _ => hT1 j)
  have geo : ∀ n : ℕ, ∑ j ∈ range n, (2 : ℝ≥0∞) ^ j ≤ 2 ^ n := fun n => by
    induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, pow_succ, mul_two]; exact add_le_add ih le_rfl
  rw [← sum_mul] at h2
  rcases hK' : K with _ | j
  · rw [hK'] at h2
    refine h2.trans ?_
    simp only [zero_add, sum_range_one, pow_zero, one_mul]
    exact (mV hN).trans (le_mul_of_one_le_left' (by norm_num))
  · obtain ⟨d, d1, d2⟩ := (place_far T (N - 1)).2.2 j (by rw [← hK, hK'])
    have h3 : 2 ^ j * V 1 ≤ V N := (hT2 j d d1).le.trans (mV (by omega))
    calc _ ≤ 2 ^ (K + 1) * V 1 := h2.trans (mul_le_mul_left (geo _) _)
      _ = 4 * (2 ^ j * V 1) := by rw [hK']; ring
      _ ≤ _ := mul_le_mul_right h3 4

/-! ### The line of one ask, priced at each record -/

/-- **One ask, with no log, no curvature, and where an episode may tell nothing.** -/
theorem line_direct (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (hl : Lives B M top (fun _ => 0) 0 act) {q a : ℝ} (q0 : 0 < q) (q1 : q ≤ 1) (a0 : 0 ≤ a) (fin : ∀ h, cert B M top h ≠ ⊤)
    (asks : ∀ (m : ℕ) h, ∃ u, line B M top 0 (m + 1 : ℕ) h u ≤ cert B M top h + ENNReal.ofReal ((1 - q) * (m + 1)) * cert B M top h + ENNReal.ofReal (a * √(m + 1))) (N : ℕ) (h : H) :
    lost B M top act N 0 h ≤ ENNReal.ofReal (2 / q) * (cert B M top h + ENNReal.ofReal (2 * a * √N)) := by
  have fall : ∀ (m : ℕ) h, next B M (cert B M top) h (act m h) ≤ ENNReal.ofReal (1 - q) * cert B M top h + ENNReal.ofReal (a / √(m + 1)) := fun m h => by
    obtain ⟨u, hu⟩ := asks m h
    have h1 := hl m h
    rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at h1
    have h2 := (h1.trans (iInf_le _ u)).trans hu
    have e : next B M (ahead B M top 0 (m + 1 : ℕ)) h (act m h) = (m + 1 : ℕ) * next B M (cert B M top) h (act m h) := next_mul B M (ENNReal.natCast_ne_top _) h _
    rw [line, e, add_assoc] at h2
    have h3 := (ENNReal.add_le_add_iff_left (fin h)).1 ((add_le_add (iInf_le _ (act m h)) le_rfl).trans h2)
    have m0 : (0 : ℝ) < m + 1 := by positivity
    have s0 := Real.sqrt_pos.2 m0
    have e2 : ENNReal.ofReal ((1 - q) * (m + 1)) * cert B M top h + ENNReal.ofReal (a * √(m + 1)) = (m + 1 : ℕ) * (ENNReal.ofReal (1 - q) * cert B M top h + ENNReal.ofReal (a / √(m + 1))) := by
      have e3 : a * √((m : ℝ) + 1) = ((m + 1 : ℕ) : ℝ) * (a / √(m + 1)) := by
        push_cast; field_simp; rw [Real.sq_sqrt m0.le]
      rw [e3, ENNReal.ofReal_mul (by linarith), ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast, show ((m : ℝ) + 1) = ((m + 1 : ℕ) : ℝ) by push_cast; ring, ENNReal.ofReal_natCast]
      ring
    rw [e2] at h3
    exact (ENNReal.mul_le_mul_iff_right (by exact_mod_cast Nat.succ_ne_zero m) (ENNReal.natCast_ne_top _)).1 h3
  have iq : ENNReal.ofReal (1 / q) * ENNReal.ofReal (1 - q) + 1 = ENNReal.ofReal (1 / q) := by
    rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_one, ← ENNReal.ofReal_add (mul_nonneg (by positivity) (by linarith)) zero_le_one]
    congr 1; field_simp; ring
  have h1 : ∀ n m h, dim B M top act n m h ≤ ENNReal.ofReal (1 / q) * (cert B M top h + ENNReal.ofReal (∑ j ∈ range n, a / √((m + j : ℕ) + 1))) := by
    intro n
    induction n with
    | zero => exact fun _ _ => zero_le
    | succ n ih =>
      intro m h
      set s := ∑ j ∈ range n, a / √((m + 1 + j : ℕ) + 1) with hs
      have s0 : 0 ≤ s := sum_nonneg fun j _ => by positivity
      have es : ∑ j ∈ range (n + 1), a / √((m + j : ℕ) + 1) = s + a / √((m : ℝ) + 1) := by
        rw [sum_range_succ', hs, add_zero]
        congr 1
        exact Finset.sum_congr rfl fun j _ => by rw [show m + (j + 1) = m + 1 + j by ring]
      rw [dim, es, ENNReal.ofReal_add s0 (by positivity)]
      calc _ ≤ cert B M top h + ENNReal.ofReal (1 / q) * (next B M (cert B M top) h (act m h) + ENNReal.ofReal s) := by
            refine add_le_add le_rfl ((next_mono B M (ih (m + 1)) h _).trans ?_)
            rw [next_mul B M ENNReal.ofReal_ne_top, next_add B M hc, next_const B M hY]
        _ ≤ cert B M top h + ENNReal.ofReal (1 / q) * ((ENNReal.ofReal (1 - q) * cert B M top h + ENNReal.ofReal (a / √(m + 1))) + ENNReal.ofReal s) := by gcongr; exact fall m h
        _ = (ENNReal.ofReal (1 / q) * ENNReal.ofReal (1 - q) + 1) * cert B M top h + ENNReal.ofReal (1 / q) * (ENNReal.ofReal s + ENNReal.ofReal (a / √(m + 1))) := by ring
        _ = _ := by rw [iq]; ring
  have root : ∀ n : ℕ, ∑ j ∈ range n, a / √((j : ℝ) + 1) ≤ 2 * a * √n := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      have p : 0 < √((n : ℝ) + 1) := Real.sqrt_pos.2 (by positivity)
      have s1 := Real.sq_sqrt (by positivity : (0 : ℝ) ≤ (n : ℝ) + 1)
      have s2 := Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) n)
      have : a / √((n : ℝ) + 1) ≤ a * (2 * √((n : ℝ) + 1) - 2 * √(n : ℝ)) := by
        rw [div_eq_mul_inv]
        refine mul_le_mul_of_nonneg_left ?_ a0
        rw [inv_le_iff_one_le_mul₀ p]
        nlinarith [sq_nonneg (√((n : ℝ) + 1) - √(n : ℝ))]
      push_cast; linarith
  have h2 := twice hY ht hc hl N 0 h
  rw [Nat.cast_zero, zero_mul, zero_add] at h2
  have h3 := h1 N 0 h
  simp only [zero_add] at h3
  calc _ ≤ 2 * (ENNReal.ofReal (1 / q) * (cert B M top h + ENNReal.ofReal (2 * a * √N))) := h2.trans (mul_le_mul_right (h3.trans (mul_le_mul_right (add_le_add le_rfl (ENNReal.ofReal_le_ofReal (root N))) _)) _)
    _ = _ := by rw [show 2 / q = 2 * (1 / q) by ring, ENNReal.ofReal_mul (p := 2) (by norm_num), ENNReal.ofReal_ofNat]; ring
end Plans

section Bent
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y κ : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {o₀ : O} {act : ℕ → H → U}

/-- With a bend, what isn't known is the doubt, but for `κ`. -/
lemma cert_sure (R : Bends B top g κ) (hY : 0 < Y) (hat : ∀ m, ∃ u, B.pay m u = top m) (h) : ENNReal.ofReal (sure g (M.C h)⁻¹) ≤ cert B M top h ∧ cert B M top h ≤ ENNReal.ofReal (κ * sure g (M.C h)⁻¹) := by
  refine ⟨le_iInf fun u => (ENNReal.ofReal_le_ofReal ?_).trans (lacks_ge R hY h u), ?_⟩
  · linarith [R.up (M.mean h) u]
  · obtain ⟨u, hu⟩ := hat (M.mean h)
    refine (iInf_le _ u).trans ((lacks_up R hY h u).trans (le_of_eq ?_))
    rw [hu, sub_self, zero_add]

/-- **The agent of the line, where the best way by `count_done` costs `a √(m + 1)`.** It is told no doubt and no bend. One course. -/
theorem bent_line [Subsingleton O] (R : Bends B top g κ) (hY : 0 < Y) (hat : ∀ m, ∃ u, B.pay m u = top m) (hc : Measurable (cert B M top)) (hl : Lives B M top (fun _ => 0) 0 act) {a : ℝ} (a0 : 0 ≤ a)
    (asks : ∀ m h, ∃ u, count_done B M top g o₀ m h u ≤ a * √(m + 1)) (N : ℕ) (h : H) :
    lost B M top act N 0 h ≤ ENNReal.ofReal (2 * κ * sure g (M.C h)⁻¹ + 4 * κ * a * √N) := by
  have k1 := R.hκ
  refine (line_direct (q := 1) (a := κ * a) hY R.mtop hc hl one_pos le_rfl (by positivity) (fun h => ne_top_of_le_ne_top ENNReal.ofReal_ne_top (cert_sure R hY hat h).2) (fun m h => ?_) N h).trans ?_
  · obtain ⟨u, hu⟩ := asks m h
    refine ⟨u, ?_⟩
    set d := sure g (then_known B M o₀ h u) with hd
    have g0 := sub_nonneg.2 (R.up (M.mean h) u)
    have h1 : next B M (ahead B M top 0 (m + 1 : ℕ)) h u ≤ (m + 1 : ℕ) * ENNReal.ofReal (κ * d) := by
      refine (next_mul B M (ENNReal.natCast_ne_top _) h u).le.trans (mul_le_mul_right ?_ _)
      refine (next_goes B M (g := fun _ => ENNReal.ofReal (κ * d)) fun o h' hh => (cert_sure R hY hat h').2.trans (le_of_eq ?_)).trans (next_const B M hY _ h u).le
      rw [goes_told B M hY _ _ _ _ _ hh, Subsingleton.elim o o₀]; rfl
    rw [line, lacks_is hY R.up hat R.mtop, sub_self, zero_mul, ENNReal.ofReal_zero, zero_mul, add_zero, add_assoc]
    refine add_le_add le_rfl ((add_le_add le_rfl h1).trans ?_)
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    rw [count_done, ← hd] at hu
    push_cast
    have dn : 0 ≤ d := by
      have : (then_known B M o₀ h u).PosDef := by
        obtain ⟨h', hh⟩ : ∃ h', Goes B M u o₀ L h h' := by
          have : ∀ l h, ∃ h', Goes B M u o₀ l h h' := fun l => by
            induction l with
            | zero => exact fun h => ⟨h, rfl⟩
            | succ l ih => exact fun h => by obtain ⟨h', hh⟩ := ih (M.nx h (B.key l u o₀) 0); exact ⟨h', 0, hh⟩
          exact this L h
        rw [then_known, ← goes_told B M hY _ _ _ _ _ hh]; exact (M.pos h').inv
      exact PricedEpisodes.doubt_nonneg this
    rw [← ENNReal.ofReal_add g0 (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    nlinarith [mul_le_mul_of_nonneg_left hu (by linarith : 0 ≤ κ)]
  · rw [div_one, ENNReal.ofReal_ofNat]
    calc _ ≤ 2 * (ENNReal.ofReal (κ * sure g (M.C h)⁻¹) + ENNReal.ofReal (2 * (κ * a) * √N)) := by gcongr; exact (cert_sure R hY hat h).2
      _ = _ := by
        rw [← ENNReal.ofReal_add (mul_nonneg (by linarith) (sure_nn h)) (by positivity), ← ENNReal.ofReal_ofNat, ← ENNReal.ofReal_mul (by norm_num)]; congr 1; ring

/-- **The linear-quadratic chain, by one ask of the line**: no log, for every `N`, from every record. With the floor of `ByDone.Checks.chain_free` that is a constant beside any agent. -/
theorem chain_line {S b : ℕ} {ρ : ℝ} (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS0 : 0 < S) (hb : 0 < b) (hS : 4 * (b * Fintype.card k) ≤ S) {act : ℕ → H → Fin S → k → ℝ} (hl : Lives (chain S ρ) M (crown S ρ) (fun _ => 0) 0 act) (N : ℕ) (h : H) :
    lost (chain S ρ) M (crown S ρ) act N 0 h ≤ ENNReal.ofReal (2 * sure (rays S ρ) (M.C h)⁻¹ + 18 * Fintype.card k * Y * √(N * reach S ρ * ρ) / b) := by
  have b0 : (0 : ℝ) < b := by exact_mod_cast hb
  have t0 := reach_nonneg (S := S) hρ
  have go0 : ∀ m : k → ℝ, (chain S ρ).pay m (go ρ m) = crown S ρ m := fun m => by
    have := chain_loss (S := S) hρ m (go ρ m); simp only [sub_self, zero_dotProduct, sum_const_zero, mul_zero] at this; linarith
  have R := chain_bends (S := S) (k := k) hρ
  have hat : ∀ m : k → ℝ, ∃ u, (chain S ρ).pay m u = crown S ρ m := fun m => ⟨_, go0 m⟩
  have hc : Measurable (cert (chain S ρ) M (crown S ρ)) := cert_meas R.mtop (b := fun h => go ρ (M.mean h)) (go_meas M) fun h u => by
    rw [lacks_is hY R.up hat R.mtop h (go ρ (M.mean h)), go0, sub_self, ENNReal.ofReal_zero, add_zero]; exact iInf_le _ u
  refine (bent_line (o₀ := ()) R hY hat hc hl (by positivity) (ByDone.Checks.chain_can M hY hρ hS0 hb hS) N h).trans (ENNReal.ofReal_le_ofReal ?_)
  have e : √(20 * (reach S ρ * ρ)) * √N = √20 * √(N * reach S ρ * ρ) := by rw [← Real.sqrt_mul (by positivity), ← Real.sqrt_mul (by norm_num)]; congr 1; ring
  have h20 : √(20 : ℝ) ≤ 4.479 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  set r := √(N * reach S ρ * ρ)
  have r0 : 0 ≤ r := Real.sqrt_nonneg _
  have h1 := mul_le_mul_of_nonneg_right (by linarith : 4 * √20 ≤ 18) (by positivity : 0 ≤ Fintype.card k * Y * r / b)
  calc _ = 2 * sure (rays S ρ) (M.C h)⁻¹ + 4 * √20 * (Fintype.card k * Y * r / b) := by linear_combination (4 * (Fintype.card k : ℝ) * Y / b) * e
    _ ≤ 2 * sure (rays S ρ) (M.C h)⁻¹ + 18 * (Fintype.card k * Y * r / b) := by linarith
    _ = _ := by ring
end Bent
end Checks
end OneLine
end Bamdp

#print axioms Bamdp.OneLine.Checks.four
#print axioms Bamdp.OneLine.Checks.line_direct
#print axioms Bamdp.OneLine.Checks.bent_line
#print axioms Bamdp.OneLine.Checks.chain_line
