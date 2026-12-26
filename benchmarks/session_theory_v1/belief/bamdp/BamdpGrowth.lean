import BamdpClimb

/-!
# Ways that grow with their own practice, in one life

The way `x` pays `r x k` after `k` acts of its own. All ways share one stream.

**Order and price.** Every single life, any curves.
* `counts`: what a life earns hangs on how often each way was done, not on when.
* `one_way`: if practice never makes a way worse, nobody earns more than the best single way done all life long. So breadth is worth nothing but what it finds out.
* `lacks`: what breadth costs is the end of the best way, not its beginning. An act of breadth early in life, when all ways pay little, costs as much as a late one: an act at the pay that the best way ends with. Early is better for another reason: what is found is used only after it is found.
* `locked`, `greedy_loses`: who does what pays most now, told for free what all ways pay now, does the first at birth for ever. It earns `u N` where another way alone earns `G (N - T)`.

**How much.**
* `half`: whatever breadth finds, if more of it finds no less and each further share no more than the one before, then more than half a life of breadth is never better than as much less than half, and one half is within a factor 2 of the best share.
* `tries`: `m` draws of `n` acts, then the one that paid best at its end for good. It earns at least `g` in every act after the tries with chance `1 - (1 - ν {g ≤ r x (n - 1)}) ^ m`, for all `g` at once.
* `gets`, `uses`: the same without parts and without `n` or `N`. `law`: after `j` acts of the same go on with chance `j / (j + 1)`, else draw. In any world, for every set `E` of ways and every `n` at once, some way of `E` has been held `n` acts in a row after `(1 + log (N + 1)) n / ν E` acts in the mean. With part of each round given to what has paid best it earns at least `g (N - that)` over `N` rounds.
* `look`: how much an early sign is worth. A look after the share `θ` of the practice that keeps the share `q` makes finds `s` times cheaper just if the correlation of being kept with being good is at least `(s (θ + q (1 - θ)) - q) / √(q (1 - q) (1 - p) / p)`.

What it does not say.
* The ways are any continuum with a law `ν`, and likeness is in `ν E`: near a good way others are good. That practice of one way helps those near it is not used. It only helps the plans here, but `one_way` fails then: if all practice is shared the best life changes its way whenever another becomes the better one (by hand).
* No noise in what a try shows at its end; what is found is not lost again. `half` is about plans of two parts. One who can tell at once that a way is good stops looking then and does better than any fixed share (by hand).
* Pay is counted over the whole life. If only the pay at the end counts, breadth costs less than here.
* `uses` is empty where `(1 + log N) n / ν E` is longer than the life, and for one life of HalfCheetah it is. `tries` isn't.
* Not new: rising bandits (Heidari, Kearns and Roth 2016), improving bandits (Patil and others 2023, Blum and Ravichandran 2024), by name.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Growth
open Climb
universe u

/-! ### Counts, not order -/

section Order
variable {Z : Type*} {r : Z → ℕ → ℝ} {z : ℕ → Z}

open Classical in
/-- How often `x` was done in the first `t` acts of the life `z`. -/
noncomputable def own (z : ℕ → Z) (t : ℕ) (x : Z) : ℕ := ((Finset.range t).filter fun i => z i = x).card

/-- What the life `z` earns, if the way `x` pays `r x k` after `k` acts of its own. -/
noncomputable def earned (r : Z → ℕ → ℝ) (z : ℕ → Z) (N : ℕ) : ℝ := ∑ t ∈ Finset.range N, r (z t) (own z t (z t))

open Classical in
lemma own_succ (z : ℕ → Z) (t : ℕ) (x : Z) : own z (t + 1) x = own z t x + if z t = x then 1 else 0 := by
  rw [own, Finset.range_add_one, Finset.filter_insert]
  split_ifs with h
  · rw [Finset.card_insert_of_notMem (by simp), own]
  · rw [own, add_zero]

open Classical in
lemma own_ge {z : ℕ → Z} {t : ℕ} {x : Z} {V : Finset ℕ} (h : ∀ k ∈ V, k < t ∧ z k = x) : V.card ≤ own z t x :=
  Finset.card_le_card fun k hk => Finset.mem_filter.2 ⟨Finset.mem_range.2 (h k hk).1, (h k hk).2⟩

open Classical in
lemma own_all {z : ℕ → Z} {x : Z} (h : ∀ t, z t = x) (t : ℕ) : own z t x = t := by
  rw [own, Finset.filter_true_of_mem fun i _ => h i, Finset.card_range]

open Classical in
/-- **Only the counts matter, not the order.** What a life earns is what each way it did earns by its own acts. -/
theorem counts (r : Z → ℕ → ℝ) (z : ℕ → Z) (N : ℕ) : earned r z N = ∑ x ∈ (Finset.range N).image z, ∑ k ∈ Finset.range (own z N x), r x k := by
  have h : ∀ (V : Finset Z) (n : ℕ), (∀ t < n, z t ∈ V) → earned r z n = ∑ x ∈ V, ∑ k ∈ Finset.range (own z n x), r x k := fun V n => by
    induction n with
    | zero => intro _; simp [earned, own]
    | succ n ih =>
      intro hV
      have h1 : ∀ x, ∑ k ∈ Finset.range (own z (n + 1) x), r x k = ∑ k ∈ Finset.range (own z n x), r x k + if x = z n then r (z n) (own z n (z n)) else 0 := fun x => by
        rw [own_succ]
        by_cases hx : z n = x
        · subst hx; simp [Finset.sum_range_succ]
        · simp [hx, Ne.symm hx]
      rw [earned, Finset.sum_range_succ, ← earned, ih fun t ht => hV t (by omega)]
      simp only [h1, Finset.sum_add_distrib, Finset.sum_ite_eq', hV n (by omega), if_true]
  exact h _ N fun t ht => Finset.mem_image_of_mem z (Finset.mem_range.2 ht)

open Classical in
lemma own_sum (z : ℕ → Z) (N : ℕ) : ∑ x ∈ (Finset.range N).image z, own z N x = N := by
  have := Finset.card_eq_sum_card_image z (Finset.range N)
  rw [Finset.card_range] at this; exact this.symm

lemma part_le {f : ℕ → ℝ} (hf : Monotone f) (n : ℕ) : ∀ j : ℕ, (n + j : ℕ) * ∑ k ∈ Finset.range n, f k ≤ n * ∑ k ∈ Finset.range (n + j), f k := fun j => by
  have h1 : ∑ k ∈ Finset.range n, f k ≤ n * f n := by
    calc _ ≤ ∑ _ ∈ Finset.range n, f n := Finset.sum_le_sum fun k hk => hf (Finset.mem_range.1 hk).le
      _ = _ := by simp
  have h2 : (j:ℝ) * f n ≤ ∑ k ∈ Finset.range j, f (n + k) := by
    calc _ = ∑ _ ∈ Finset.range j, f n := by simp
      _ ≤ _ := Finset.sum_le_sum fun k _ => hf (Nat.le_add_right n k)
  rw [Finset.sum_range_add]; push_cast
  nlinarith [mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg (α := ℝ) n), mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (α := ℝ) j)]

/-- **To one who knows, breadth is worth nothing.** If practice never makes a way worse, no life, whatever it does and when, earns more than the best single way done for all of it. So all breadth is for finding out. -/
theorem one_way (hr : ∀ x, Monotone (r x)) {N : ℕ} {B : ℝ} (h : ∀ x, ∑ k ∈ Finset.range N, r x k ≤ B) (z : ℕ → Z) : earned r z N ≤ B := by
  classical
  rcases N.eq_zero_or_pos with rfl | hN
  · simpa [earned] using h (z 0)
  have N0 : (0:ℝ) < N := Nat.cast_pos.2 hN
  have h1 : ∀ x, own z N x ≤ N := fun x => (Finset.card_filter_le _ _).trans_eq (Finset.card_range N)
  have h2 : ∀ x, N * ∑ k ∈ Finset.range (own z N x), r x k ≤ own z N x * B := fun x => by
    have := part_le (hr x) (own z N x) (N - own z N x)
    rw [Nat.add_sub_cancel' (h1 x)] at this
    exact this.trans (mul_le_mul_of_nonneg_left (h x) (Nat.cast_nonneg _))
  have h3 : N * earned r z N ≤ N * B := by
    rw [counts, Finset.mul_sum]
    refine (Finset.sum_le_sum fun x _ => h2 x).trans_eq ?_
    rw [← Finset.sum_mul, ← Nat.cast_sum, own_sum]
  exact le_of_mul_le_mul_left h3 N0

open Classical in
/-- **What breadth costs is the end of the best way, not its beginning.** Against the way `x` for all of the life, a life that gave it only `n` acts lacks what `x` pays from its `n`-th act on, less what the other ways paid. It is the same whenever in the life they were done. -/
theorem lacks (r : Z → ℕ → ℝ) (z : ℕ → Z) (N : ℕ) (x : Z) : ∑ k ∈ Finset.range N, r x k - earned r z N =
    ∑ k ∈ Finset.Ico (own z N x) N, r x k - ∑ y ∈ ((Finset.range N).image z).erase x, ∑ k ∈ Finset.range (own z N y), r y k := by
  have h1 : own z N x ≤ N := (Finset.card_filter_le _ _).trans_eq (Finset.card_range N)
  have h2 : ∑ y ∈ (Finset.range N).image z, ∑ k ∈ Finset.range (own z N y), r y k = ∑ k ∈ Finset.range (own z N x), r x k + ∑ y ∈ ((Finset.range N).image z).erase x, ∑ k ∈ Finset.range (own z N y), r y k := by
    by_cases hx : x ∈ (Finset.range N).image z
    · exact (Finset.add_sum_erase _ _ hx).symm
    · have : own z N x = 0 := by
        rw [own, Finset.card_eq_zero, Finset.filter_eq_empty_iff]
        exact fun i hi h => hx (h ▸ Finset.mem_image_of_mem z hi)
      rw [this, Finset.erase_eq_of_notMem hx]; simp
  rw [counts, h2, ← Finset.sum_range_add_sum_Ico _ h1]; ring

/-- **Greedy locks in what pays most at birth.** Let the life always do what pays most now, told for free what every way would pay now. If `a` is the first at birth, and practice does it no harm, `a` is all it ever does, whatever the other ways would have come to. -/
theorem locked {a : Z} (ha : Monotone (r a)) (first : ∀ x ≠ a, r x 0 < r a 0) (greedy : ∀ t x, r x (own z t x) ≤ r (z t) (own z t (z t))) (N : ℕ) : (∀ t, z t = a) ∧ earned r z N = ∑ k ∈ Finset.range N, r a k := by
  classical
  have h1 : ∀ t, z t = a := fun t => by
    induction t using Nat.strong_induction_on with
    | _ t ih =>
      by_contra hx
      have h2 : own z t (z t) = 0 := by
        rw [own, Finset.card_eq_zero, Finset.filter_eq_empty_iff]
        exact fun i hi h => hx (h ▸ ih i (Finset.mem_range.1 hi))
      have h3 := greedy t a
      rw [h2] at h3
      linarith [first _ hx, ha (Nat.zero_le (own z t a))]
  refine ⟨h1, Finset.sum_congr rfl fun t _ => ?_⟩
  rw [h1, own_all h1]

/-- The smallest such world: one way pays `u` from the start, the other nothing for `T` acts and then `G`. Greedy earns `u N`, the other way alone `G (N - T)`. -/
theorem greedy_loses {u G : ℝ} (hu : 0 < u) {T N : ℕ} (hT : 0 < T) (hN : T ≤ N) : let r : Bool → ℕ → ℝ := fun x k => if x then u else if k < T then 0 else G
    (∀ z, (∀ t x, r x (own z t x) ≤ r (z t) (own z t (z t))) → earned r z N = N * u) ∧ earned r (fun _ => false) N = (N - T) * G := by
  intro r
  refine ⟨fun z hz => ?_, ?_⟩
  · have h1 : ∀ x ≠ true, r x 0 < r true 0 := fun x hx => by
      rw [Bool.eq_false_of_not_eq_true hx]; simpa [r, hT] using hu
    rw [(locked (a := true) (r := r) (z := z) (fun _ _ _ => by simp [r]) h1 hz N).2]
    simp [r]
  · have h1 : ∀ t, own (fun _ : ℕ => false) t false = t := own_all fun _ => rfl
    simp only [earned, h1, r]
    rw [← Finset.sum_range_add_sum_Ico _ hN, Finset.sum_eq_zero fun k hk => by simp [Finset.mem_range.1 hk], Finset.sum_congr rfl (g := fun _ => G) fun k hk => by simp [(Finset.mem_Ico.1 hk).1]]
    simp [Nat.cast_sub hN]

end Order

/-! ### How much breadth -/

/-- **A share fixed beforehand: never more than half, and half is within a factor 2.** `F s` is what is found, in the mean, if the share `s` of a life goes into breadth: more of it finds more, each further share no more than the one before. What is found is used in the rest, at a pay that stays as it is; pay during the tries isn't counted. If the find still grows the first half holds and the second doesn't. One who looks until something good is found isn't bound by this. More than half is no better than as much less than half, and one half is within a factor 2 of the best share, whatever `F` is. -/
theorem half {F : ℝ → ℝ} (mono : MonotoneOn F (Set.Icc 0 1)) (h0 : 0 ≤ F 0) (less : ∀ s t, 0 < s → s ≤ t → t ≤ 1 → s * F t ≤ t * F s) {s : ℝ} (hs : 0 ≤ s) (hs1 : s ≤ 1) :
    (1 / 2 ≤ s → s < 1 → (1 - s) * F s ≤ (1 - (1 - s)) * F (1 - s)) ∧ (1 - s) * F s ≤ 2 * ((1 - 1 / 2) * F (1 / 2)) := by
  have h1 : 1 / 2 ≤ s → s < 1 → (1 - s) * F s ≤ (1 - (1 - s)) * F (1 - s) := fun h h' => by
    have := less (1 - s) s (by linarith) (by linarith) hs1
    rwa [sub_sub_cancel]
  have F0 : ∀ x ∈ Set.Icc (0:ℝ) 1, 0 ≤ F x := fun x hx => h0.trans (mono ⟨le_rfl, zero_le_one⟩ hx hx.1)
  have hh : (1 / 2 : ℝ) ∈ Set.Icc (0:ℝ) 1 := by constructor <;> norm_num
  have h2 : ∀ x, 0 ≤ x → x ≤ 1 / 2 → F x ≤ F (1 / 2) := fun x h h' => mono ⟨h, by linarith⟩ hh h'
  have h3 := F0 _ hh
  refine ⟨h1, ?_⟩
  rcases le_total s (1 / 2) with h | h
  · nlinarith [h2 s hs h, F0 s ⟨hs, hs1⟩]
  · rcases eq_or_lt_of_le hs1 with rfl | h'
    · linarith
    · nlinarith [h1 h h', h2 (1 - s) (by linarith) (by linarith), F0 (1 - s) ⟨by linarith, by linarith⟩]

/-- What early looks are worth. Of what is begun the share `p` is good; a look after the part `θ` of the practice keeps the share `q`, and `c` is the correlation of being kept with being good, so that `a = q + c √(q (1 - q) (1 - p) / p)` of the good ones are kept. Seeing one good way through then costs `(θ + q (1 - θ)) / (p a)` full practices instead of `1 / p`. It is `s` times cheaper just if `c` is at least this. -/
theorem look {p q θ c s : ℝ} (hp : 0 < p) (hp1 : p < 1) (hq : 0 < q) (hq1 : q < 1) (ha : 0 < q + c * √(q * (1 - q) * (1 - p) / p)) :
    (θ + q * (1 - θ)) / (p * (q + c * √(q * (1 - q) * (1 - p) / p))) * s ≤ 1 / p ↔ (s * (θ + q * (1 - θ)) - q) / √(q * (1 - q) * (1 - p) / p) ≤ c := by
  have h1 : 0 < q * (1 - q) * (1 - p) / p := div_pos (mul_pos (mul_pos hq (by linarith)) (by linarith)) hp
  have h2 := Real.sqrt_pos.2 h1
  rw [div_le_iff₀ h2, div_mul_eq_mul_div, div_le_div_iff₀ (mul_pos hp ha) hp]
  constructor
  · intro h
    have : p * (s * (θ + q * (1 - θ))) ≤ p * (q + c * √(q * (1 - q) * (1 - p) / p)) := by linarith
    linarith [le_of_mul_le_mul_left this hp]
  · intro h
    have := mul_le_mul_of_nonneg_left h hp.le
    linarith


/-! ### A plan of two parts, and what it finds -/

/-- **`m` tries of `n` acts, then the best of them for good.** The ways are any continuum with a law `ν` to draw from. In this world, unknown, `Good` ways pay at least `g` from their `n`-th act on. The plan sees only what each try paid at its end. It earns at least `g` in all acts after the tries, with a chance of at least `1 - (1 - ν Good) ^ m`: for all `g` at once, whatever the curves are. Ways alike need not be told apart: that near a good way others are good is in `ν Good`. -/
theorem tries {Z : Type*} [MeasurableSpace Z] {ν : Measure Z} [IsProbabilityMeasure ν] {r : Z → ℕ → ℝ} (hr : ∀ x, Monotone (r x)) (h0 : ∀ x k, 0 ≤ r x k) {m n N : ℕ} (hn : 0 < n) (hN : m * n ≤ N)
    {pick : (Fin m → Z) → Fin m} (hpick : ∀ (ω : Fin m → Z) (i : Fin m), r (ω i) (n - 1) ≤ r (ω (pick ω)) (n - 1)) {g : ℝ} (hG : MeasurableSet {x | g ≤ r x (n - 1)}) :
    1 - (1 - ν {x | g ≤ r x (n - 1)}) ^ m ≤ (Measure.pi fun _ : Fin m => ν) {ω | (N - m * n) * g ≤ earned r (fun t => if h : t / n < m then ω ⟨t / n, h⟩ else ω (pick ω)) N} := by
  classical
  set G := {x | g ≤ r x (n - 1)} with hGd
  have h1 : (Set.univ.pi fun _ : Fin m => Gᶜ)ᶜ ⊆ {ω : Fin m → Z | (N - m * n) * g ≤ earned r (fun t => if h : t / n < m then ω ⟨t / n, h⟩ else ω (pick ω)) N} := fun ω hω => by
    have : ∃ i, ω i ∈ G := by
      by_contra hc; push Not at hc
      exact hω fun i _ => hc i
    obtain ⟨i, hi⟩ := this
    have hg : g ≤ r (ω (pick ω)) (n - 1) := le_trans hi (hpick ω i)
    set z : ℕ → Z := fun t => if h : t / n < m then ω ⟨t / n, h⟩ else ω (pick ω) with hz
    have h2 : ∀ t, m * n ≤ t → z t = ω (pick ω) ∧ n ≤ own z t (ω (pick ω)) := fun t ht => by
      have h3 : ¬t / n < m := not_lt.2 ((Nat.le_div_iff_mul_le hn).2 ht)
      refine ⟨by rw [hz]; exact dite_eq_right h3, ?_⟩
      set j := pick ω
      have h6 : j.1 * n + n ≤ m * n := by
        calc _ = (j.1 + 1) * n := by ring
          _ ≤ _ := Nat.mul_le_mul_right n j.2
      have := own_ge (z := z) (t := t) (x := ω j) (V := Finset.Ico (j.1 * n) (j.1 * n + n)) fun k hk => by
        obtain ⟨hk1, hk2⟩ := Finset.mem_Ico.1 hk
        have h5 : k / n = j.1 := Nat.div_eq_of_lt_le hk1 (by rw [add_mul, one_mul]; exact hk2)
        refine ⟨by omega, ?_⟩
        rw [hz]; simp only [h5, j.2, dite_true]
      rwa [Nat.card_Ico, Nat.add_sub_cancel_left] at this
    show (N - m * n) * g ≤ earned r z N
    rw [earned, ← Finset.sum_range_add_sum_Ico _ hN]
    have h7 : (N - m * n) * g ≤ ∑ t ∈ Finset.Ico (m * n) N, r (z t) (own z t (z t)) := by
      calc _ = ∑ _ ∈ Finset.Ico (m * n) N, g := by simp [Nat.cast_sub hN]
        _ ≤ _ := Finset.sum_le_sum fun t ht => by
          obtain ⟨h8, h9⟩ := h2 t (Finset.mem_Ico.1 ht).1
          rw [h8]; exact hg.trans (hr _ (by omega))
    have h10 : 0 ≤ ∑ t ∈ Finset.range (m * n), r (z t) (own z t (z t)) := Finset.sum_nonneg fun t _ => h0 _ _
    linarith
  refine le_trans ?_ (measure_mono h1)
  rw [prob_compl_eq_one_sub (MeasurableSet.univ_pi fun _ => hG.compl), Measure.pi_pi, Finset.prod_const, Finset.card_univ, Fintype.card_fin, prob_compl_eq_one_sub hG]

/-! ### One law instead of a plan -/

section Law
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O] [MeasurableEq A]

/-- To do the same as in the last act. -/
def Same : ∀ t, Set (Past S A O t × A)
  | 0 => ∅
  | _ + 1 => {y | y.2 = y.1.2.1}

lemma same_meas : ∀ t, MeasurableSet (Same (S := S) (A := A) (O := O) t)
  | 0 => MeasurableSet.empty
  | _ + 1 => measurableSet_eq_fun measurable_snd ((measurable_fst.comp measurable_snd).comp measurable_fst)

/-- For how many acts, and one more, the same has been done without a break. -/
noncomputable def streak (t : ℕ) (h : Past S A O t) : ℝ := now Same 1 (fun _ _ => 1) t h

/-- The chance to stay with it: `j / (j + 1)` after `j` acts. -/
noncomputable def stay (t : ℕ) (h : Past S A O t) : ℝ := was Same 1 (fun _ _ => 1) t h / now Same 1 (fun _ _ => 1) t h

lemma stay_meas (t : ℕ) : Measurable (stay (S := S) (A := A) (O := O) t) :=
  (was_now_meas same_meas (fun _ => measurable_const) t).1.div (was_now_meas same_meas (fun _ => measurable_const) t).2

lemma stay_mem (t : ℕ) (h : Past S A O t) : 0 ≤ stay t h ∧ stay t h ≤ 1 := by
  obtain ⟨h1, h2, h3, -⟩ := was_now (On := Same) (l := fun t (_ : Past S A O (t + 1)) => (1:ℝ)) one_pos (fun _ _ => ⟨zero_le_one, le_rfl⟩) t h
  exact ⟨div_nonneg h1 (by linarith), (div_le_one (by linarith)).2 h2⟩

/-- **The law.** After `j` acts of the same go on with chance `j / (j + 1)`, else begin something drawn from `ν`. -/
noncomputable def law (ν : Measure A) : Policy S A O
  | 0 => Kernel.const _ ν
  | t + 1 => ⟨fun h => ENNReal.ofReal (stay (t + 1) h) • Measure.dirac h.2.1 + ENNReal.ofReal (1 - stay (t + 1) h) • ν, by
      refine Measure.measurable_of_measurable_coe _ fun s hs => ?_
      simp only [add_apply, smul_apply, smul_eq_mul, Measure.dirac_apply' _ hs]
      exact (((stay_meas (t + 1)).ennreal_ofReal).mul ((measurable_one.indicator hs).comp (measurable_fst.comp measurable_snd))).add (((measurable_const.sub (stay_meas (t + 1))).ennreal_ofReal).mul_const _)⟩

lemma law_succ (ν : Measure A) (t : ℕ) (h : Past S A O (t + 1)) : law ν (t + 1) h = ENNReal.ofReal (stay (t + 1) h) • Measure.dirac h.2.1 + ENNReal.ofReal (1 - stay (t + 1) h) • ν := rfl

instance law_markov (ν : Measure A) [IsProbabilityMeasure ν] : ∀ t, IsMarkovKernel (law (S := S) (O := O) ν t)
  | 0 => by rw [law]; infer_instance
  | t + 1 => ⟨fun h => ⟨by
      obtain ⟨h1, h2⟩ := stay_mem (t + 1) h
      rw [law_succ]; simp only [add_apply, smul_apply, smul_eq_mul, measure_univ, mul_one]
      rw [← ENNReal.ofReal_add h1 (by linarith), add_sub_cancel, ENNReal.ofReal_one]⟩⟩

lemma law_rule (ν : Measure A) [IsProbabilityMeasure ν] [NullSingletonClass ν] : Rule (law (S := S) (O := O) ν) Same 1 (fun _ _ => 1) := fun t h => by
  cases t with
  | zero => simp [Same, was]
  | succ t =>
    have e : {a | (h, a) ∈ Same (S := S) (O := O) (t + 1)} = {h.2.1} := rfl
    have ms : MeasurableSet ({h.2.1} : Set A) := measurableSet_eq_fun measurable_id measurable_const
    rw [e, measureReal_def, law_succ]
    simp only [add_apply, smul_apply, smul_eq_mul, measure_singleton, mul_zero, add_zero, Measure.dirac_apply' _ ms]
    rw [Set.indicator_of_mem rfl, Pi.one_apply, mul_one, ENNReal.toReal_ofReal (stay_mem _ _).1, stay]

/-- Something of `E` has been done for `n` acts without a break. -/
def Got (E : Set A) (n : ℕ) : ∀ t, Set (Past S A O t)
  | 0 => ∅
  | t + 1 => {h | h.1 ∈ Got E n t ∨ (h.2.1 ∈ E ∧ (n:ℝ) + 1 ≤ streak (t + 1) h)}

lemma got_meas {E : Set A} (hE : MeasurableSet E) (n : ℕ) : ∀ t, MeasurableSet (Got (S := S) (O := O) E n t)
  | 0 => MeasurableSet.empty
  | t + 1 => ((past_meas t) (got_meas hE n t)).union ((hE.preimage (measurable_fst.comp measurable_snd)).inter (measurableSet_le measurable_const (was_now_meas same_meas (fun _ => measurable_const) (t + 1)).2))

lemma met_mem {st : ∀ t, Θ × Past S A O t → ℕ} {hope : ∀ t, Θ × Past S A O t → ℝ} (h : ∀ t x, 0 ≤ hope t x ∧ hope t x ≤ 1) (t : ℕ) (x : Θ × Past S A O t) (y : A × O) : 0 ≤ met st hope t x y ∧ met st hope t x y ≤ 1 := by
  rw [met]; split_ifs
  exacts [⟨zero_le_one, le_rfl⟩, h _ _, ⟨le_rfl, zero_le_one⟩]

open Classical in
/-- What is in hand is of `E` and not yet done for `n` acts. -/
noncomputable def way (E : Set A) (n : ℕ) : ∀ t, Past S A O t → ℝ
  | 0, _ => 0
  | t + 1, h => if h.2.1 ∈ E ∧ streak (t + 1) h ≤ n then 1 else 0

open Classical in
/-- **It gets there without knowing where, or how long it takes.** The world may be any at all. For every set `E` of ways and every `n`, at once: the time before some way of `E` has been held for `n` acts in a row is in the mean at most `(1 + log (N + 1)) n / ν E`. -/
theorem gets {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] {q : World Θ S A O} [∀ t, IsMarkovKernel (q t)] (ν : Measure A) [IsProbabilityMeasure ν] [NullSingletonClass ν] {E : Set A} (hE : MeasurableSet E) (pos : 0 < ν.real E) {n : ℕ} (hn : 0 < n) (N : ℕ) :
    ∑ t ∈ Finset.range N, ∫ x, (if x.2 ∈ Got (S := S) (O := O) E n t then 0 else 1) ∂life μ q (law ν) t ≤ (1 + Real.log (N + 1)) * (n / ν.real E) := by
  have n1 : (1:ℝ) ≤ n := by exact_mod_cast hn
  have st1 : ∀ {t} {x : Θ × Past S A O t}, (if x.2 ∈ Got (S := S) (O := O) E n t then 1 else 0) < 1 → x.2 ∉ Got (S := S) (O := O) E n t := fun h h' => by rw [ite_eq_left h'] at h; exact lt_irrefl _ h
  have hs : ∀ t (h : Past S A O (t + 1)), streak (t + 1) h = (if (h.1, h.2.1) ∈ Same t then streak t h.1 else 1) + 1 := fun t h => rfl
  -- what an act of a way of `E` leaves of the hope, if what it makes of the streak was at most `n`
  have good : ∀ t (x : Θ × Past S A O t) (a : A) (o : O), a ∈ E → streak (t + 1) (x.2, (a, o)) ≤ n + 1 →
      met (fun t (x : Θ × Past S A O t) => if x.2 ∈ Got (S := S) (O := O) E n t then 1 else 0) (fun t x => way E n t x.2) t x (a, o) = 1 ∨ x.2 ∈ Got (S := S) (O := O) E n t := fun t x a o ha hle => by
    by_cases hx : x.2 ∈ Got (S := S) (O := O) E n t
    · exact Or.inr hx
    left
    by_cases h' : (x.2, (a, o)) ∈ Got (S := S) (O := O) E n (t + 1)
    · rw [met, ite_eq_left]; rw [ite_eq_right hx, ite_eq_left (show ((x.1, (x.2, (a, o))) : Θ × Past S A O (t + 1)).2 ∈ _ from h')]; exact one_pos
    · have h2 : streak (t + 1) (x.2, (a, o)) ≤ n := by
        by_contra hc
        refine h' (Or.inr ⟨ha, ?_⟩)
        rw [hs] at hc ⊢
        have cast : ∃ j : ℕ, streak t x.2 = j := by
          clear hc hle hx h'
          obtain ⟨θ, h⟩ := x
          induction t with
          | zero => exact ⟨1, by simp [streak, now]⟩
          | succ t ih =>
            rw [hs]
            split_ifs
            · obtain ⟨j, hj⟩ := ih h.1; exact ⟨j + 1, by push_cast; rw [← hj]⟩
            · exact ⟨2, by norm_num⟩
        obtain ⟨j, hj⟩ := cast
        simp only [hj] at hc ⊢
        split_ifs at hc ⊢ <;> norm_cast at hc ⊢ <;> omega
      rw [met, ite_eq_right, ite_eq_left]
      · exact ite_eq_left ⟨ha, h2⟩
      · rw [ite_eq_right hx, ite_eq_right (show ((x.1, (x.2, (a, o))) : Θ × Past S A O (t + 1)).2 ∉ _ from h')]
      · rw [ite_eq_right hx, ite_eq_right (show ((x.1, (x.2, (a, o))) : Θ × Past S A O (t + 1)).2 ∉ _ from h')]; exact lt_irrefl _
  have L : Ladder q (law ν) Same 1 (fun _ _ => 1) (fun t (x : Θ × Past S A O t) => if x.2 ∈ Got (S := S) (O := O) E n t then 1 else 0) (fun t x => way E n t x.2) 1 (fun _ => n) (fun _ => ν.real E) 0 := by
    have way01 : ∀ t (h : Past S A O t), 0 ≤ way E n t h ∧ way E n t h ≤ 1 := fun t h => by
      cases t with
      | zero => simp [way]
      | succ t => rw [way]; split_ifs <;> simp
    have met0 : ∀ t (x : Θ × Past S A O t) y, 0 ≤ met (fun t (x : Θ × Past S A O t) => if x.2 ∈ Got (S := S) (O := O) E n t then 1 else 0) (fun t x => way E n t x.2) t x y := fun t x y => (met_mem (fun t x => way01 t x.2) t x y).1
    refine ⟨fun t => Measurable.ite ((got_meas hE n t).preimage measurable_snd) measurable_const measurable_const, fun t => ?_, fun t x => (way01 _ _).1, fun t x => (way01 _ _).2, fun t x _ h => ?_, fun t x hx a ha => ?_, fun t x hx => ?_, fun t x hx a => ?_, fun t x a o h => ?_⟩
    · cases t with
      | zero => exact measurable_const
      | succ t => exact (Measurable.ite ((hE.preimage (measurable_fst.comp measurable_snd)).inter (measurableSet_le (was_now_meas same_meas (fun _ => measurable_const) (t + 1)).2 measurable_const)) measurable_const measurable_const).comp measurable_snd
    · cases t with
      | zero => exact absurd rfl h
      | succ t =>
        rw [way] at h
        by_contra hc
        exact h (ite_eq_right fun h' => hc h'.2)
    · by_cases h : way E n t x.2 = 0
      · rw [h]; exact integral_nonneg fun o => met0 t x (a, o)
      cases t with
      | zero => exact absurd rfl h
      | succ t =>
        have h1 : x.2.2.1 ∈ E ∧ streak (t + 1) x.2 ≤ n := by
          by_contra hc; exact h (by rw [way, ite_eq_right hc])
        have ha' : a = x.2.2.1 := ha
        have h2 : ∀ o, met (fun t (x : Θ × Past S A O t) => if x.2 ∈ Got (S := S) (O := O) E n t then 1 else 0) (fun t x => way E n t x.2) (t + 1) x (a, o) = 1 := fun o =>
          (good (t + 1) x a o (ha' ▸ h1.1) (by rw [hs, ite_eq_left (show (x.2, a) ∈ Same (t + 1) from ha)]; linarith [h1.2])).resolve_right (st1 hx)
        simp only [h2, integral_const, probReal_univ, one_smul]; exact (way01 _ _).2
    · have hx' := st1 hx
      set M := met (fun t (x : Θ × Past S A O t) => if x.2 ∈ Got (S := S) (O := O) E n t then 1 else 0) (fun t x => way E n t x.2) t x with hM
      have mE : MeasurableSet {a | (x.2, a) ∈ Same (S := S) (O := O) t} := (same_meas t).preimage measurable_prodMk_left
      have h1 : ∀ a ∈ {a | (x.2, a) ∈ Same (S := S) (O := O) t}ᶜ, a ∈ E → ∫ o, M (a, o) ∂q t (x, a) = 1 := fun a ha haE => by
        have h2 : ∀ o, M (a, o) = 1 := fun o => (good t x a o haE (by rw [hs, ite_eq_right (show (x.2, a) ∉ Same t from ha)]; linarith)).resolve_right hx'
        simp only [h2, integral_const, probReal_univ, one_smul]
      have h3 : ∀ a, ∫ o, M (a, o) ∂q t (x, a) ≤ 1 := fun a => by
        have h4 : ∀ o, M (a, o) ≤ 1 := fun o => (met_mem (fun t x => way01 t x.2) t x (a, o)).2
        calc _ ≤ ∫ _, (1:ℝ) ∂q t (x, a) := integral_mono_of_nonneg (Filter.Eventually.of_forall fun o => met0 t x (a, o)) (integrable_const _) (Filter.Eventually.of_forall h4)
          _ = 1 := by simp
      have key : ν.real E * (law (S := S) (O := O) ν t x.2).real {a | (x.2, a) ∈ Same t}ᶜ ≤ (law (S := S) (O := O) ν t x.2).real ({a | (x.2, a) ∈ Same t}ᶜ ∩ E) := by
        cases t with
        | zero => simp [Same, law]
        | succ t =>
          have e : {a | (x.2, a) ∈ Same (S := S) (O := O) (t + 1)} = {x.2.2.1} := rfl
          have ms : MeasurableSet ({x.2.2.1} : Set A) := measurableSet_eq_fun measurable_id measurable_const
          have e1 : ν ({x.2.2.1}ᶜ ∩ E) = ν E := by
            rw [Set.inter_comm, ← Set.sdiff_eq, measure_sdiff_null (measure_singleton _)]
          have e2 : ν ({x.2.2.1}ᶜ) = 1 := by rw [prob_compl_eq_one_sub ms, measure_singleton, tsub_zero]
          rw [e, measureReal_def, measureReal_def, measureReal_def, law_succ]
          simp only [add_apply, smul_apply, smul_eq_mul, e1, e2, Measure.dirac_apply' _ ms.compl, Measure.dirac_apply' _ (ms.compl.inter hE)]
          simp [mul_comm]
      refine key.trans ?_
      have m1 : AEStronglyMeasurable (fun a => ∫ o, M (a, o) ∂q t (x, a)) ((law (S := S) (O := O) ν t x.2).restrict {a | (x.2, a) ∈ Same t}ᶜ) := by
        refine (int_acts x ?_).aestronglyMeasurable
        have mj : Measurable fun y : A × O => ((x.2, y) : Past S A O (t + 1)) := measurable_prodMk_left
        have mg := (got_meas (S := S) (O := O) hE n (t + 1)).preimage mj
        have e3 : M = fun y => if (x.2, y) ∈ Got (S := S) (O := O) E n (t + 1) then 1 else if y.1 ∈ E ∧ streak (t + 1) ((x.2, y) : Past S A O (t + 1)) ≤ n then 1 else 0 := by
          funext y
          rw [hM, met]; simp only [ite_eq_right hx']
          by_cases h' : (x.2, y) ∈ Got (S := S) (O := O) E n (t + 1)
          · simp [h']
          · simp only [h', ite_false, lt_irrefl, ite_true, way]
        rw [e3]
        exact Measurable.ite mg measurable_const (Measurable.ite ((hE.preimage measurable_fst).inter (measurableSet_le ((was_now_meas same_meas (fun _ => measurable_const) (t + 1)).2.comp mj) measurable_const)) measurable_const measurable_const)
      have i1 : Integrable (fun a => ∫ o, M (a, o) ∂q t (x, a)) ((law (S := S) (O := O) ν t x.2).restrict {a | (x.2, a) ∈ Same t}ᶜ) :=
        Integrable.of_bound m1 1 (Filter.Eventually.of_forall fun a => by rw [Real.norm_eq_abs, abs_of_nonneg (integral_nonneg fun o => met0 t x (a, o))]; exact h3 a)
      calc _ = ∫ a in {a | (x.2, a) ∈ Same t}ᶜ, E.indicator (fun _ => (1:ℝ)) a ∂law (S := S) (O := O) ν t x.2 := by
            rw [setIntegral_indicator hE, setIntegral_const]; simp
        _ ≤ _ := setIntegral_mono_on ((integrable_const _).indicator hE) i1 mE.compl fun a ha => by
            by_cases haE : a ∈ E
            · rw [Set.indicator_of_mem haE, h1 a ha haE]
            · rw [Set.indicator_of_notMem haE]; exact integral_nonneg fun o => met0 t x (a, o)
    · simp only [ite_eq_right (st1 hx), not_lt_zero, ite_false, integral_zero, zero_mul, le_refl]
    · by_cases h1 : x.2 ∈ Got (S := S) (O := O) E n t
      · rw [ite_eq_left (show ((x.1, (x.2, (a, o))) : Θ × Past S A O (t + 1)).2 ∈ Got (S := S) (O := O) E n (t + 1) from Or.inl h1)]
      · rw [ite_eq_right h1] at h; exact absurd h (by norm_num)
  have h := climb (μ := μ) (q := q) (π := law ν) same_meas one_pos (fun _ => measurable_const) (fun _ _ => ⟨zero_le_one, le_rfl⟩) (law_rule ν) L (fun _ => n1) (fun _ => pos) le_rfl N (by simp)
  have e : cost (fun _ => (n:ℝ)) (fun _ => ν.real E) 1 N / (1 - 0 * cost (fun _ => (n:ℝ)) (fun _ => ν.real E) 1 N) = (1 + Real.log (N + 1)) * (n / ν.real E) := by simp [cost]
  rw [e] at h
  refine (Finset.sum_congr rfl fun t _ => ?_).trans_le h
  have h5 := mean_past (μ := μ) (q := q) (π := law ν) (t := t) (f := fun h : Past S A O t => if h ∈ Got (S := S) (O := O) E n t then (0:ℝ) else 1) (Measurable.ite (got_meas hE n t) measurable_const measurable_const)
  rw [mean, mean] at h5
  rw [← h5]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  by_cases hx : x.2.1 ∈ Got (S := S) (O := O) E n t <;> simp [hx]

open Classical in
/-- **And uses it.** Let one act stand for a round: one part of it goes by `law`, the other does what has paid best. `y` is the pay of the round, at least `g` once a way of `E` has been held for `n` rounds. Then `N` rounds earn at least `g (N - (1 + log (N + 1)) n / ν E)`: for every `g`, `n` and `E` of which this is true, at once. No parts of the life are set apart, and the length of the life is not asked. -/
theorem uses {μ : Measure (Θ × S)} [IsProbabilityMeasure μ] {q : World Θ S A O} [∀ t, IsMarkovKernel (q t)] (ν : Measure A) [IsProbabilityMeasure ν] [NullSingletonClass ν] {E : Set A} (hE : MeasurableSet E) (pos : 0 < ν.real E) {n : ℕ} (hn : 0 < n)
    {y : ∀ t, Past S A O (t + 1) → ℝ} (my : ∀ t, Measurable (y t)) {G g : ℝ} (hy : ∀ t h, 0 ≤ y t h ∧ y t h ≤ G) (hg : 0 ≤ g) (pays : ∀ t (h : Past S A O (t + 1)), h.1 ∈ Got (S := S) (O := O) E n t → g ≤ y t h) (N : ℕ) :
    g * (N - (1 + Real.log (N + 1)) * (n / ν.real E)) ≤ worth μ q (law ν) y N := by
  have h1 := gets (μ := μ) (q := q) ν hE pos hn N
  have h2 : ∀ t, g * (1 - ∫ x, (if x.2 ∈ Got (S := S) (O := O) E n t then 0 else 1) ∂life μ q (law ν) t) ≤ mean μ q (law ν) (t + 1) (y t) := fun t => by
    have hP := life_prob (μ := μ) (q := q) (π := law ν) t
    have hP' := life_prob (μ := μ) (q := q) (π := law ν) (t + 1)
    have mf : Measurable fun h : Past S A O t => if h ∈ Got (S := S) (O := O) E n t then (0:ℝ) else 1 := Measurable.ite (got_meas hE n t) measurable_const measurable_const
    have bf : ∀ h : Past S A O t, |if h ∈ Got (S := S) (O := O) E n t then (0:ℝ) else 1| ≤ 1 := fun h => by split_ifs <;> simp
    have h5 := mean_past (μ := μ) (q := q) (π := law ν) mf
    rw [mean, mean] at h5
    rw [← h5]
    have i1 : Integrable (fun x : Θ × Past S A O (t + 1) => if x.2.1 ∈ Got (S := S) (O := O) E n t then (0:ℝ) else 1) (life μ q (law ν) (t + 1)) := int_bd (f := fun h : Past S A O (t + 1) => if h.1 ∈ Got (S := S) (O := O) E n t then (0:ℝ) else 1) (mf.comp (past_meas t)) fun h => bf h.1
    have e1 : g * (1 - ∫ x, (if x.2.1 ∈ Got (S := S) (O := O) E n t then (0:ℝ) else 1) ∂life μ q (law ν) (t + 1)) = ∫ x, g * (1 - if x.2.1 ∈ Got (S := S) (O := O) E n t then (0:ℝ) else 1) ∂life μ q (law ν) (t + 1) := by
      rw [integral_const_mul, integral_sub (integrable_const _) i1]; simp
    rw [e1]
    refine integral_mono (((integrable_const _).sub i1).const_mul g) (int_bd (my t) (K := G) fun h => by rw [abs_of_nonneg (hy t h).1]; exact (hy t h).2) fun x => ?_
    beta_reduce
    by_cases hx : x.2.1 ∈ Got (S := S) (O := O) E n t
    · simp only [hx, ite_true, sub_zero, mul_one]; exact pays t x.2 hx
    · simp only [hx, ite_false, sub_self, mul_zero]; exact (hy t x.2).1
  calc _ ≤ ∑ t ∈ Finset.range N, g * (1 - ∫ x, (if x.2 ∈ Got (S := S) (O := O) E n t then 0 else 1) ∂life μ q (law ν) t) := by
        rw [← Finset.mul_sum, Finset.sum_sub_distrib]; simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one]
        exact mul_le_mul_of_nonneg_left (by linarith) hg
    _ ≤ _ := Finset.sum_le_sum fun t _ => h2 t

end Law
end Growth
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Growth.counts
#print axioms Bamdp.WholeLife.Growth.one_way
#print axioms Bamdp.WholeLife.Growth.lacks
#print axioms Bamdp.WholeLife.Growth.locked
#print axioms Bamdp.WholeLife.Growth.greedy_loses
#print axioms Bamdp.WholeLife.Growth.half
#print axioms Bamdp.WholeLife.Growth.look
#print axioms Bamdp.WholeLife.Growth.tries
#print axioms Bamdp.WholeLife.Growth.gets
#print axioms Bamdp.WholeLife.Growth.uses
