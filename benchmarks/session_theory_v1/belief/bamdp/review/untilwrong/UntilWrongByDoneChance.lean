import BamdpByDoneChance
import UntilWrongLeastPlan

/-!
# A reading of `BamdpByDoneChance`

**What the bound is beside counting.** `by_counting`: by counting episodes alone the agent is within `(κ + 2) N` of any other. So `15 (1 + 24 (1 + log N))` of `coin_done` says something from about `950` episodes on.

**A count with no log** (`mean_direct`, `ask_direct`). Where some way has a count of `a √(m + 1)` at most, but for a part `1 - q` of what isn't known, the agent loses at most `(κ + 2) (5 s₀ + 4 a √N) / q`, `s₀` the first doubt. It asks for a best way and no more: not for `Asks`, not how two ways compare. It bounds the loss itself, and not the loss beside another agent's.
* `coin_small`: with the coin at most `30 s₀ + 8.5 Y √N`.
* `kicked_direct`: in a kicked chain at most `15 s₀ + 58 d m Y √(N ρ reach) / S`, without `p`, `G`, `χ`.
* `any_courses`: at most `30 s₀ + 652 d³ Y √(N ρ reach) / S` with ANY number of courses, however rare, where `S ≥ 8 d²`. The sway needn't be unseen in every course: one of `4 d` sways is mostly unseen in most courses.

**The class.**
* `few_coins`, `no_coin_each_act`: if the courses show `j` coins that fall any way, `kicked_done` wants more than `2 ^ (j + 1)` acts, and its number is above `8 ^ j`. A coin at every act is never covered.
* `worth_askable`: where every course tells, `Worth` is `Askable`; the list of parts isn't needed.
* `units_asks`, `plain_asks`: the class doesn't hang on the units of the keys. So `1 / a` in `lost` isn't made to fit: lost episodes whose acts else count once are in the class too, with the same `c`.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace ByDoneChance
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone
namespace Checks
local notation "sure" => PricedEpisodes.doubt

section General
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N : ℕ} {Y κ c q β : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {T : Finset O} {η : H → ℝ} {act σ' : ℕ → H → U}

/-! The next three are those of the file read, with no more asked than that there is a best way. -/

lemma gives_on (R : Bends B top g κ) (best : ∀ m, ∃ u, B.pay m u = top m) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g η act) (w n) : n ≤ N → ∀ h : H,
    count B M (fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (run act N m h))) (run act N) n w h ≤ ENNReal.ofReal 2 * count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) n w h + ENNReal.ofReal ((N - n : ℕ) * sure g (M.C h)⁻¹) := by
  have mc : ∀ _ : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (sure g (M.C p.2)⁻¹) := fun _ => (doubt_meas.comp measurable_snd).ennreal_ofReal
  induction n with
  | zero => intro _ h; simp [count]
  | succ n ih =>
    intro hN h
    simp only [count]
    set a := run act N n h with ha'
    set cs := count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) n
    have h1 : ∀ o, B.tell M (count B M (fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (run act N m h))) (run act N) n) a o L w h ≤ ENNReal.ofReal 2 * B.tell M cs a o L w h + ENNReal.ofReal ((N - n : ℕ) * sure g (then_known B M h a o)) := fun o => by
      have := tell_goes B M a o L (f := count B M (fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (run act N m h))) (run act N) n) (g := fun w h' => ENNReal.ofReal 2 * cs w h' + ENNReal.ofReal ((N - n : ℕ) * sure g (then_known B M h a o))) w h fun h' g' => by
        have := ih (by omega) h'
        rwa [goes_told B M hY _ _ _ _ _ g'] at this
      rwa [B.tell_add M hY (fun _ => ENNReal.ofReal ((N - n : ℕ) * sure g (then_known B M h a o))), B.tell_mul M (f := cs) (count_meas B M mc (fun n => ha _) n)] at this
    have s0 := sure_nn (M := M) (g := g) h
    have nn : ∀ o, 0 ≤ ((N - n : ℕ) : ℝ) * sure g (then_known B M h a o) := fun o => mul_nonneg (Nat.cast_nonneg _) (PricedEpisodes.doubt_nonneg (known_pos h a o))
    have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_right (h1 o) (ENNReal.ofReal (B.p a o))
    simp only [mul_add, sum_add_distrib, mul_left_comm (ENNReal.ofReal (B.p a _)) (ENNReal.ofReal 2), ← Finset.mul_sum, ← ENNReal.ofReal_mul (B.nn a _)] at h2
    rw [← ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (B.nn a o) (nn o)] at h2
    have e1 : ∑ o, B.p a o * (((N - n : ℕ) : ℝ) * sure g (then_known B M h a o)) = (N - n : ℕ) * left_open B M g h a := by
      rw [left_open, mul_sum]; exact Finset.sum_congr rfl fun o _ => by ring
    rw [e1] at h2
    have h3 : ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) a) + ENNReal.ofReal ((N - n : ℕ) * left_open B M g h a) ≤ ENNReal.ofReal 2 * ENNReal.ofReal (sure g (M.C h)⁻¹) + ENNReal.ofReal ((N - (n + 1) : ℕ) * sure g (M.C h)⁻¹) := by
      rw [← ENNReal.ofReal_add (sub_nonneg.2 (R.up _ _)) (mul_nonneg (Nat.cast_nonneg _) (left_nn h a)), ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by positivity) (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      obtain ⟨u, hu⟩ := best (M.mean h)
      have h3 := hn (N - 1 - n) h u
      have h4 := left_less (B := B) (M := M) (g := g) h u
      have e : ((N - 1 - n : ℕ) : ℝ) + 1 = (N - n : ℕ) := by exact_mod_cast (by omega : N - 1 - n + 1 = N - n)
      have e' : ((N - n : ℕ) : ℝ) = (N - (n + 1) : ℕ) + 1 := by exact_mod_cast (by omega : N - n = N - (n + 1) + 1)
      rw [count_done, count_done, hu, sub_self, zero_add, e] at h3
      have h5 := mul_le_mul_of_nonneg_left h4 (Nat.cast_nonneg (α := ℝ) (N - n))
      have h6 := hη.doubt h
      have : act (N - 1 - n) h = a := rfl
      rw [this] at h3
      rw [e'] at h3 h5 ⊢; linarith
    calc _ ≤ _ := add_le_add le_rfl h2
      _ = (ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) a) + ENNReal.ofReal ((N - n : ℕ) * left_open B M g h a)) + ENNReal.ofReal 2 * ∑ o, ENNReal.ofReal (B.p a o) * B.tell M cs a o L w h := by ring
      _ ≤ _ := (add_le_add h3 le_rfl).trans (le_of_eq (by ring))

lemma gives (R : Bends B top g κ) (best : ∀ m, ∃ u, B.pay m u = top m) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g η act) (N : ℕ) (h : H) :
    given B M top (run act N) N h ≤ ENNReal.ofReal 2 * unknown B M g (run act N) N h := by
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have mc : ∀ _ : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (sure g (M.C p.2)⁻¹) := fun _ => (doubt_meas.comp measurable_snd).ennreal_ofReal
  have m1 : Measurable fun w => M.bel h w * count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) N w h := (M.bel_meas h).mul ((count_meas B M mc (fun n => ha _) N).comp mh)
  rw [given, unknown, ← lintegral_const_mul _ m1]
  refine lintegral_mono fun w => ?_
  rw [mul_left_comm]
  refine mul_le_mul_right ?_ _
  simpa using gives_on R best hY hη ha hn w N le_rfl h

lemma some_agent [TopologicalSpace U] [TopologicalSpace.SeparableSpace U] [Nonempty U] (M : Mind k H Y) (R : Bends B top g κ) (hβ : 0 ≤ β) {l : ι} (hg : g l ≠ 0)
    (cp : ∀ o, Continuous fun u => B.p u o) (ck : ∀ l o, Continuous fun u => B.key l u o) (cf : Continuous B.fare) : ∃ η act, Close M g β η ∧ (∀ m, Measurable (act m)) ∧ Nearly B M top g η act := by
  have cd : ∀ {f f' : U → k → ℝ}, Continuous f → Continuous f' → Continuous fun u => f u ⬝ᵥ f' u := fun h h' => continuous_finsetSum _ fun i _ => ((continuous_apply i).comp h).mul ((continuous_apply i).comp h')
  have c1 : Continuous B.keys := continuous_finsetSum _ fun o _ => by
    exact (cp o).smul (continuous_finsetSum (range L) fun l _ => ck l o : Continuous fun u => ∑ l ∈ range L, B.key l u o)
  have c2 : ∀ h o, Continuous fun u => then_known B M h u o := fun h o => by
    refine continuous_matrix fun i j => ?_
    simp only [then_known, Body.told, Matrix.add_apply, Matrix.sum_apply, Matrix.smul_apply, vecMulVec_apply]
    have hh : ∀ l, Continuous fun u => (Y ^ 2)⁻¹ • (B.key l u o i * B.key l u o j) := fun l => continuous_const.mul (((continuous_apply i).comp (ck l o)).mul ((continuous_apply j).comp (ck l o)))
    have hs : Continuous fun u => ∑ l ∈ range L, (Y ^ 2)⁻¹ • (B.key l u o i * B.key l u o j) := continuous_finsetSum _ fun l _ => hh l
    exact continuous_const.add hs
  have c3 : ∀ h o, Continuous fun u => (then_known B M h u o)⁻¹ := fun h o => by
    have e : ∀ u, (then_known B M h u o)⁻¹ = (then_known B M h u o).det⁻¹ • (then_known B M h u o).adjugate := fun u => by rw [Matrix.inv_def, Ring.inverse_eq_inv']
    simp only [e]
    exact ((c2 h o).matrix_det.inv₀ fun u => (known_pos h u o).det_pos.ne').smul (c2 h o).matrix_adjugate
  have c4 : ∀ m h, Continuous fun u => count_done B M top g m h u := fun m h => by
    simp only [count_done, left_open, Body.pay]
    have h1 : ∀ o, Continuous fun u => B.p u o * sure g (then_known B M h u o) := fun o => (cp o).mul (Continuous.const_mul (continuous_finsetSum _ fun l _ => cd continuous_const (Continuous.matrix_mulVec (c3 h o) continuous_const)) _)
    exact (continuous_const.sub ((cd c1 continuous_const).sub cf)).add ((continuous_finsetSum _ fun o _ => h1 o).const_mul _)
  refine there_is M R hβ hg (TopologicalSpace.denseSeq U) fun m h u ε hε => ?_
  obtain ⟨i, hi⟩ := (TopologicalSpace.denseRange_denseSeq U).exists_mem_open ((isOpen_Iio (a := count_done B M top g m h u + ε)).preimage (c4 m h)) ⟨u, by simpa using hε⟩
  exact ⟨i, le_of_lt hi⟩
lemma loses (R : Bends B top g κ) (best : ∀ m, ∃ u, B.pay m u = top m) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g η act) (N : ℕ) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal (κ + 2) * unknown B M g (run act N) N h := by
  have κ0 := R.hκ
  refine (lose_split R hY (fun n => ha _) h).trans ((add_le_add (gives R best hY hη ha hn N h) le_rfl).trans (le_of_eq ?_))
  change ENNReal.ofReal 2 * unknown B M g (run act N) N h + ENNReal.ofReal κ * unknown B M g (run act N) N h = _
  rw [← add_mul, ← ENNReal.ofReal_add (by norm_num) (by linarith), add_comm κ]

lemma first (R : Bends B top g κ) (hY : 0 < Y) (hσ' : ∀ n, Measurable (σ' n)) (hN : 0 < N) (h : H) : ENNReal.ofReal (sure g (M.C h)⁻¹) ≤ ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  refine le_trans ?_ ((le_add_of_nonneg_left zero_le).trans (LeastPlan.Checks.lose_ge R hY hσ' h))
  calc _ = ∫⁻ w, M.bel h w * ENNReal.ofReal (sure g (M.C h)⁻¹) := by rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
    _ ≤ _ := lintegral_mono fun w => mul_le_mul_right (by simp only [count]; exact le_self_add) _

/-- **By counting alone**: within `(κ + 2) N` of any agent. `by_done` says something only where its number is less. -/
theorem by_counting (R : Bends B top g κ) (A : Asks B Y top g T q c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g η act) (hσ' : ∀ n, Measurable (σ' n)) (hN : 0 < N) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal ((κ + 2) * N) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  rw [ENNReal.ofReal_mul (by linarith [R.hκ]), ENNReal.ofReal_natCast, mul_assoc]
  exact (loses R A.best hY hη ha hn N h).trans (mul_le_mul_right ((unknown_fin M hY N h).trans (mul_le_mul_right (first R hY hσ' hN h) _)) _)

/-! ### A direct count in the mean, with no log -/

lemma root_step (i : ℕ) : 1 / √((i : ℝ) + 1) ≤ 2 * (√((i : ℝ) + 1) - √i) := by
  set r := √((i : ℝ) + 1)
  have n0 : (0 : ℝ) < i + 1 := by positivity
  have r0 : 0 < r := Real.sqrt_pos.2 n0
  have r2 : r * r = i + 1 := Real.mul_self_sqrt n0.le
  have q2 : √(i : ℝ) * √(i : ℝ) = i := Real.mul_self_sqrt (Nat.cast_nonneg i)
  rw [div_le_iff₀ r0]; nlinarith [sq_nonneg (r - √i)]

/-- What isn't known over the rest of a life, in the mean over the courses: `i` episodes are done. -/
lemma rest (R : Bends B top g κ) (hY : 0 < Y) (hη : Close M g β η) (hn : Nearly B M top g η act) (q0 : 0 < q) {a : ℝ} (a0 : 0 ≤ a)
    (asks : ∀ m h, ∃ u, count_done B M top g m h u ≤ a * √(m + 1) + (1 - q) * ((m + 1) * sure g (M.C h)⁻¹)) (w n) : n ≤ N → ∀ h : H,
    count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) n w h ≤ ENNReal.ofReal ((2 / q + (⌈2 / q⌉₊ - (N - n) : ℕ)) * sure g (M.C h)⁻¹ + 4 * a / q * (√N - √((N - n : ℕ) : ℝ))) := by
  induction n with
  | zero => intro _ h; simp [count]
  | succ n ih =>
    intro hN h
    set i := N - (n + 1) with hi
    have hi' : N - n = i + 1 := by omega
    set u := run act N n h with hu
    have hu' : u = act i h := by rw [hu, run, hi]; congr 1; omega
    set K := ⌈2 / q⌉₊ with hK
    set s := sure g (M.C h)⁻¹ with hs
    have s0 : 0 ≤ s := sure_nn h
    set α : ℝ := 2 / q + (K - (i + 1) : ℕ) with hα
    have α0 : 0 < α := by positivity
    have root : √((i : ℝ) + 1) ≤ √N := Real.sqrt_le_sqrt (by exact_mod_cast (by omega : i + 1 ≤ N))
    set b := 4 * a / q * (√N - √((i : ℝ) + 1)) with hb
    have b0 : 0 ≤ b := mul_nonneg (by positivity) (sub_nonneg.2 root)
    set l := left_open B M g h u with hl
    have l0 : 0 ≤ l := left_nn h u
    have h1 : ∀ o, B.tell M (count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) n) u o L w h ≤ ENNReal.ofReal (α * sure g (then_known B M h u o) + b) := fun o => by
      refine (tell_goes B M u o L (g := fun _ _ => ENNReal.ofReal (α * sure g (then_known B M h u o) + b)) w h fun h' g' => ?_).trans (le_of_eq (tell_same B M hY _ _ _ _ _ _))
      have := ih (by omega) h'
      rw [goes_told B M hY _ _ _ _ _ g', hi'] at this
      push_cast at this; exact this
    have nn : ∀ o, 0 ≤ α * sure g (then_known B M h u o) + b := fun o => add_nonneg (mul_nonneg α0.le (PricedEpisodes.doubt_nonneg (known_pos h u o))) b0
    rw [count]
    refine (add_le_add le_rfl (sum_le_sum fun o _ => mul_le_mul_right (h1 o) _)).trans ?_
    simp only [← ENNReal.ofReal_mul (B.nn _ _)]
    rw [← ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (B.nn _ _) (nn o), ← ENNReal.ofReal_add s0 (sum_nonneg fun o _ => mul_nonneg (B.nn _ _) (nn o))]
    refine ENNReal.ofReal_le_ofReal ?_
    have e1 : ∑ o, B.p u o * (α * sure g (then_known B M h u o) + b) = α * l + b := by
      simp only [mul_add, sum_add_distrib, ← sum_mul, B.one, one_mul, hl, left_open, mul_sum]
      congr 1; exact Finset.sum_congr rfl fun o _ => by ring
    rw [e1]
    have l1 : l ≤ s := left_less h u
    have step := root_step i
    set r := √((i : ℝ) + 1) with hr
    have r0 : 0 < r := Real.sqrt_pos.2 (by positivity)
    have r2 : r * r = i + 1 := Real.mul_self_sqrt (by positivity)
    have key : a / q * (1 / r) ≤ a / q * (2 * (r - √i)) := mul_le_mul_of_nonneg_left step (by positivity)
    rcases lt_or_ge i K with hiK | hiK
    · have e2 : ((K - i : ℕ) : ℝ) = (K - (i + 1) : ℕ) + 1 := by exact_mod_cast (by omega : K - i = K - (i + 1) + 1)
      have h2 := mul_le_mul_of_nonneg_left l1 α0.le
      have h3 : 0 ≤ a / q * (1 / r) := by positivity
      rw [e2, hb]
      have e3 : 4 * a / q * (√N - √(i : ℝ)) = 4 * a / q * (√N - r) + 2 * (a / q * (2 * (r - √i))) := by ring
      rw [e3]; linarith
    · have e2 : ((K - i : ℕ) : ℝ) = 0 := by exact_mod_cast (by omega : K - i = 0)
      have e3 : α = 2 / q := by rw [hα]; have : ((K - (i + 1) : ℕ) : ℝ) = 0 := by exact_mod_cast (by omega : K - (i + 1) = 0)
                                rw [this, add_zero]
      obtain ⟨v, hv⟩ := asks i h
      have h2 := (hn i h v).trans (add_le_add hv (hη.doubt h))
      have h3 := sub_nonneg.2 (R.up (M.mean h) (act i h))
      rw [count_done, ← hu', ← hl] at h2
      rw [← hu'] at h3
      have i0 : (0 : ℝ) < i + 1 := by positivity
      -- `l ≤ a / r + (1 - q / 2) s`
      have h4 : 2 / q ≤ (i : ℝ) + 1 := (Nat.le_ceil _).trans (by exact_mod_cast (by omega : K ≤ i + 1))
      have h5 : 1 ≤ q / 2 * (i + 1) := by rw [div_le_iff₀ q0] at h4; linarith
      have h6 : l ≤ a / r + (1 - q / 2) * s := by
        refine le_of_mul_le_mul_left ?_ i0
        have e4 : ((i : ℝ) + 1) * (a / r + (1 - q / 2) * s) = a * r + (1 - q) * ((i + 1) * s) + q / 2 * (i + 1) * s := by
          have : ((i : ℝ) + 1) * (a / r) = a * r := by rw [← r2]; field_simp
          rw [mul_add, this]; ring
        rw [e4]
        have := mul_le_mul_of_nonneg_right h5 s0
        linarith
      have h7 := mul_le_mul_of_nonneg_left h6 (by positivity : 0 ≤ 2 / q)
      have e5 : 2 / q * (a / r + (1 - q / 2) * s) = 2 * (a / q * (1 / r)) + 2 / q * s - s := by field_simp; ring
      rw [e2, e3, hb, add_zero]
      have e3 : 4 * a / q * (√N - √(i : ℝ)) = 4 * a / q * (√N - r) + 2 * (a / q * (2 * (r - √i))) := by ring
      rw [e3]; linarith

/-- **No log, no price, no `c`.** If at every record some way has a count of `a √(m + 1)` at most, but for the episodes that tell nothing, the agent loses at most `(κ + 2) (5 s₀ + 4 a √N) / q`, `s₀` the first doubt, for every `N`. -/
theorem mean_direct (R : Bends B top g κ) (best : ∀ m, ∃ u, B.pay m u = top m) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g η act) (q0 : 0 < q) (q1 : q ≤ 1) {a : ℝ} (a0 : 0 ≤ a)
    (asks : ∀ m h, ∃ u, count_done B M top g m h u ≤ a * √(m + 1) + (1 - q) * ((m + 1) * sure g (M.C h)⁻¹)) (N : ℕ) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal ((κ + 2) / q * (5 * sure g (M.C h)⁻¹ + 4 * a * √N)) := by
  have κ0 := R.hκ
  have s0 : 0 ≤ sure g (M.C h)⁻¹ := sure_nn h
  refine (loses R best hY hη ha hn N h).trans ?_
  have key : ∀ w, count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) N w h ≤ ENNReal.ofReal (1 / q * (5 * sure g (M.C h)⁻¹ + 4 * a * √N)) := fun w => by
    refine (rest R hY hη hn q0 a0 asks w N le_rfl h).trans (ENNReal.ofReal_le_ofReal ?_)
    simp only [Nat.sub_self, Nat.sub_zero, Nat.cast_zero, Real.sqrt_zero, sub_zero]
    have h1 := (Nat.ceil_lt_add_one (by positivity : 0 ≤ 2 / q)).le
    have h2 : 1 ≤ 1 / q := by rw [le_div_iff₀ q0]; linarith
    have h0 : 2 / q = 2 * (1 / q) := by ring
    have h3 : 2 / q + (⌈2 / q⌉₊ : ℝ) ≤ 5 * (1 / q) := by linarith
    have h4 := mul_le_mul_of_nonneg_right h3 s0
    calc _ ≤ 5 * (1 / q) * sure g (M.C h)⁻¹ + 4 * a / q * √N := by linarith
      _ = _ := by ring
  rw [show (κ + 2) / q * (5 * sure g (M.C h)⁻¹ + 4 * a * √N) = (κ + 2) * (1 / q * (5 * sure g (M.C h)⁻¹ + 4 * a * √N)) by ring, ENNReal.ofReal_mul (by linarith)]
  refine mul_le_mul_right ((lintegral_mono fun w => mul_le_mul_right (key w) _).trans (le_of_eq ?_)) _
  rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
end General

/-! ### What asking for a whole direction does -/

section Direct
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N : ℕ} {Y κ c q β : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {T : Finset O} {η : H → ℝ} {act σ' : ℕ → H → U}

lemma doubt_bound {K : Matrix k k ℝ} (hK : K.PosDef) {z : ℝ} (hz : 0 < z) (h : ∀ y : k → ℝ, z * (y ⬝ᵥ y) ≤ y ⬝ᵥ K *ᵥ y) : sure g K ≤ (∑ l, g l ⬝ᵥ g l) / (2 * z) := by
  have h1 : ∀ l, g l ⬝ᵥ K⁻¹ *ᵥ g l ≤ g l ⬝ᵥ g l / z := fun l => by
    set x := K⁻¹ *ᵥ g l with hx
    have e := inv_form_eq hK (g l)
    have h2 := h x
    have h3 : 0 ≤ (g l - z • x) ⬝ᵥ (g l - z • x) := self_nonneg' _
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm x (g l)] at h3
    rw [← hx] at e
    rw [le_div_iff₀ hz]; nlinarith
  rw [PricedEpisodes.doubt]
  have h2 := sum_le_sum fun l (_ : l ∈ univ) => h1 l
  rw [← sum_div] at h2
  calc _ ≤ 1 / 2 * ((∑ l, g l ⬝ᵥ g l) / z) := by linarith
    _ = _ := by field_simp

/-- **Where every course tells, the list of parts adds nothing**: what has a price can be asked for at that price at once. -/
theorem worth_askable (hβ : 0 ≤ β) {e : ℝ} {X : Matrix k k ℝ} (h : Worth B Y top g univ β e X) : Askable B Y top g univ β e X := by
  have psd : ∀ (P : Matrix k k ℝ) u o, P.PosDef → (P + B.told Y L u o).PosDef := fun P u o hP => hP.add_posSemidef (told_psd B L u o)
  induction h with
  | part h => exact h
  | nought => exact ⟨le_rfl, .zero, fun y => by simp, fun m u₀ t _ => ⟨u₀, by simp, fun P _ => by simp⟩⟩
  | @add e e' Z Z' _ _ h h' =>
    obtain ⟨e0, z0, zb, hv⟩ := h
    obtain ⟨e0', z0', zb', hv'⟩ := h'
    refine ⟨add_nonneg e0 e0', z0.add z0', fun y => ?_, fun m u₀ t ht => ?_⟩
    · have a1 := zb y
      have a2 := zb' y
      rw [one_form] at a1 a2 ⊢
      rw [add_mulVec, dotProduct_add]; linarith
    · obtain ⟨v, v1, v2⟩ := hv m u₀ t ht
      obtain ⟨v', v1', v2'⟩ := hv' m v t ht
      refine ⟨v', by linarith, fun P hP => (v2' P hP).trans ?_⟩
      have := v2 (P + t • Z') (hP.add_posSemidef (z0'.smul ht.le))
      simp only [mem_univ, ite_true, smul_add] at this ⊢
      refine (le_of_eq ?_).trans (this.trans (le_of_eq ?_)) <;> exact Finset.sum_congr rfl fun o _ => by congr 2; abel
  | @less e e' X Z _ hX hZ he h =>
    obtain ⟨e0, z0, zb, hv⟩ := h
    refine ⟨e0.trans he, hX, fun y => ?_, fun m u₀ t ht => ?_⟩
    · have a1 := (hZ y).trans (zb y)
      rw [one_form] at a1 ⊢
      exact a1.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left he hβ) (self_nonneg' y))
    · obtain ⟨v, v1, v2⟩ := hv m u₀ t ht
      refine ⟨v, v1.trans (by have := mul_le_mul_of_nonneg_left he ht.le; linarith), fun P hP => (v2 P hP).trans (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ?_ (B.nn _ _))⟩
      simp only [mem_univ, ite_true]
      refine doubt_mono ((psd P u₀ o hP).add_posSemidef (hX.smul ht.le)) ((psd P u₀ o hP).add_posSemidef (z0.smul ht.le)) fun y => ?_
      have := mul_le_mul_of_nonneg_left (hZ y) ht.le
      simp only [add_mulVec, dotProduct_add, smul_mulVec t, dotProduct_smul t, smul_eq_mul]; linarith

/-- **One price for all directions together is enough**: where `z` along every direction can be asked for at the cost `e`, the agent loses at most `(κ + 2) (5 s₀ + 4 √(2 e G N / z)) / q`, `G` the sum of `|g|²`. How the ways compare (`c`), and the log, don't come in. -/
theorem ask_direct (R : Bends B top g κ) (A : Asks B Y top g T q c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g η act) (q1 : q ≤ 1) {e z : ℝ} (e0 : 0 < e) (z0 : 0 < z) (G0 : 0 < ∑ l, g l ⬝ᵥ g l)
    (hZ : Askable B Y top g T β e (z • (1 : Matrix k k ℝ))) (N : ℕ) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal ((κ + 2) / q * (5 * sure g (M.C h)⁻¹ + 4 * √(2 * e * (∑ l, g l ⬝ᵥ g l) / z) * √N)) := by
  classical
  refine mean_direct R A.best hY hη ha hn A.hq q1 (Real.sqrt_nonneg _) (fun m h => ?_) N h
  set G := ∑ l, g l ⬝ᵥ g l with hG
  obtain ⟨_, Z0, _, hv⟩ := hZ
  obtain ⟨u₀, hu⟩ := A.best (M.mean h)
  have m0 : (0 : ℝ) < m + 1 := by positivity
  set x := √(2 * e * G / z) * √((m : ℝ) + 1) with hx
  have x0 : 0 < x := mul_pos (Real.sqrt_pos.2 (by positivity)) (Real.sqrt_pos.2 m0)
  have x2 : x * x = 2 * e * G / z * (m + 1) := by
    rw [hx, mul_mul_mul_comm, Real.mul_self_sqrt (by positivity), Real.mul_self_sqrt m0.le]
  set t := x / (2 * e) with ht
  have t0 : 0 < t := by positivity
  obtain ⟨v, v1, v2⟩ := hv (M.mean h) u₀ t t0
  refine ⟨v, ?_⟩
  have h1 := v2 _ (M.pos h).inv
  set s := sure g (M.C h)⁻¹ with hs
  have s0 : 0 ≤ s := sure_nn h
  have h2 : ∀ o, B.p u₀ o * sure g ((M.C h)⁻¹ + B.told Y L u₀ o + if o ∈ T then t • z • (1 : Matrix k k ℝ) else 0) ≤ if o ∈ T then B.p u₀ o * (G / (2 * (t * z))) else B.p u₀ o * s := fun o => by
    have K0 : ((M.C h)⁻¹ + B.told Y L u₀ o).PosDef := known_pos h u₀ o
    split_ifs with ho
    · refine mul_le_mul_of_nonneg_left (doubt_bound (K0.add_posSemidef (Z0.smul t0.le)) (by positivity) fun y => ?_) (B.nn _ _)
      have := form_nonneg K0 y
      rw [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, one_form, smul_eq_mul]; linarith
    · rw [add_zero, A.silent u₀ o ho, add_zero]
  have h3 := h1.trans (sum_le_sum fun o _ => h2 o)
  rw [sum_ite, ← sum_mul, ← sum_mul, Finset.filter_mem_eq_inter, univ_inter] at h3
  have tot : ∑ o ∈ T, B.p u₀ o + ∑ o ∈ univ.filter (· ∉ T), B.p u₀ o = 1 := by
    rw [← B.one u₀, ← sum_filter_add_sum_filter_not univ (· ∈ T), Finset.filter_mem_eq_inter, univ_inter]
  have t1 := A.tells u₀
  have t2 : 0 ≤ ∑ o ∈ univ.filter (· ∉ T), B.p u₀ o := sum_nonneg fun o _ => B.nn _ _
  set p := ∑ o ∈ T, B.p u₀ o
  set p' := ∑ o ∈ univ.filter (· ∉ T), B.p u₀ o
  set W := G / (2 * (t * z)) with hW
  have W0 : 0 ≤ W := by positivity
  have h4 : p * W + p' * s ≤ W + (1 - q) * s := add_le_add (mul_le_of_le_one_left W0 (by linarith)) (mul_le_mul_of_nonneg_right (by linarith) s0)
  have h5 : left_open B M g h v ≤ W + (1 - q) * s := h3.trans h4
  have h6 := mul_le_mul_of_nonneg_left h5 m0.le
  have e1 : t * e = x / 2 := by rw [ht]; field_simp
  have e2 : ((m : ℝ) + 1) * W = x / 2 := by
    have : x * x * z = 2 * e * G * (m + 1) := by rw [x2]; field_simp
    rw [hW, ht]; field_simp; linear_combination -this
  rw [count_done]
  rw [mul_add, e2] at h6
  rw [hu, sub_self, zero_add, e1] at v1
  linarith
end Direct

/-! ### The coin, in small numbers -/

section Coin
variable {H : Type*} [MeasurableSpace H] {Y : ℝ}

/-- **The coin with no log**: one agent, not told `N`, loses at most `30 s₀ + 8.5 Y √N`. -/
theorem coin_small (M : Mind Unit H Y) (hY : 0 < Y) : ∃ act : ℕ → H → ℝ, (∀ m, Measurable (act m)) ∧ ∀ (N : ℕ) h,
    ∫⁻ w, M.bel h w * (lost push (1 / 2) (by norm_num) (by norm_num)).lose M height (run act N) N w h ≤ ENNReal.ofReal (30 * sure (fun _ _ => 1 : Unit → Unit → ℝ) (M.C h)⁻¹ + 17 / 2 * Y * √N) := by
  have A := lost_asks (push_asks hY fun _ _ => 1) (a := 1 / 2) (by norm_num) (by norm_num)
  have R := lost_bends push_bends (a := 1 / 2) (by norm_num) (by norm_num)
  obtain ⟨η, act, h1, h2, h3⟩ := there_is_smooth M R A (l := ()) (fun e => one_ne_zero (congrFun e ())) (fun o => by simp only [lost, push]; exact continuous_const) (fun l o => by
    simp only [lost]; split_ifs
    · exact (continuous_pi fun _ => continuous_id : Continuous fun (u : ℝ) (_ : Unit) => u).const_smul (1 / 2 : ℝ)⁻¹
    · exact continuous_const) (by simp only [lost, push]; fun_prop)
  refine ⟨act, h2, fun N h => (mean_direct R A.best hY h1 h2 h3 A.hq (by norm_num) (a := 17 / 48 * Y) (by positivity) (fun m h => ?_) N h).trans (le_of_eq (by congr 1; ring))⟩
  set r := √((m : ℝ) + 1) with hr
  have r0 : 0 < r := Real.sqrt_pos.2 (by positivity)
  have r2 : r * r = m + 1 := Real.mul_self_sqrt (by positivity)
  set x := √(3 / 8 * Y * r) with hx
  have x2 : x ^ 2 = 3 / 8 * Y * r := Real.sq_sqrt (by positivity)
  have x0 : 0 ≤ x := Real.sqrt_nonneg _
  obtain ⟨u, u1, u2⟩ : ∃ u : ℝ, (u - M.mean h ()) ^ 2 = x ^ 2 ∧ x ^ 2 ≤ u ^ 2 := by
    rcases le_total 0 (M.mean h ()) with hm | hm
    · exact ⟨M.mean h () + x, by ring, by nlinarith⟩
    · exact ⟨M.mean h () - x, by ring, by nlinarith⟩
  refine ⟨u, ?_⟩
  have hP := (M.pos h).inv
  have b1 : sure (fun _ _ => 1 : Unit → Unit → ℝ) ((M.C h)⁻¹ + ((1 / 2 : ℝ) ^ 2)⁻¹ • push.told Y 1 u ()) ≤ 1 / (2 * (4 * (Y ^ 2)⁻¹ * x ^ 2)) := by
    refine (doubt_bound (hP.add_posSemidef ((told_psd _ _ _ _).smul (by norm_num))) (z := 4 * (Y ^ 2)⁻¹ * x ^ 2) (by rw [x2]; positivity) fun y => ?_).trans (le_of_eq (by simp [dotProduct]))
    have a1 := form_nonneg hP y
    rw [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, push_told, smul_eq_mul]
    have a2 := mul_le_mul_of_nonneg_left u2 (by positivity : 0 ≤ 4 * (Y ^ 2)⁻¹ * y () ^ 2)
    simp only [dotProduct, univ_unique, sum_singleton, PUnit.default_eq_unit] at a1 ⊢
    nlinarith
  have lo : left_open (lost push (1 / 2) (by norm_num) (by norm_num)) M (fun _ _ => 1 : Unit → Unit → ℝ) h u = 1 / 2 * sure (fun _ _ => 1 : Unit → Unit → ℝ) ((M.C h)⁻¹ + ((1 / 2 : ℝ) ^ 2)⁻¹ • push.told Y 1 u ()) + 1 / 2 * sure (fun _ _ => 1 : Unit → Unit → ℝ) (M.C h)⁻¹ := by
    rw [left_open, Fintype.sum_prod_type]
    simp only [then_known, Fintype.sum_bool, univ_unique, sum_singleton, PUnit.default_eq_unit, lost_told, lost_none, add_zero]
    simp only [lost, push]; norm_num
  rw [count_done, lost_pay, push_loss, lo, u1, x2]
  have b2 := mul_le_mul_of_nonneg_left b1 (by positivity : 0 ≤ ((m : ℝ) + 1) * (1 / 2))
  have e : ((m : ℝ) + 1) * (1 / 2) * (1 / (2 * (4 * (Y ^ 2)⁻¹ * x ^ 2))) = 1 / 6 * Y * r := by rw [x2, ← r2]; field_simp; norm_num
  rw [e] at b2
  linarith
end Coin

/-! ### Units: acts that count once -/

section Units
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N : ℕ} {Y κ c q β a : ℝ}
variable {B : Body k U O L} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {T : Finset O}

/-- The body `B` with every key `a` times as long. -/
noncomputable def units (B : Body k U O L) (a : ℝ) : Body k U O L where
  p := B.p
  key l u o := a • B.key l u o
  fare := B.fare
  nn := B.nn
  one := B.one
  mp := B.mp
  mkey l o := (B.mkey l o).const_smul a
  mfare := B.mfare

/-- An episode comes to nothing with the chance `1 - a`, and else every act counts ONCE. -/
noncomputable def plain (B : Body k U O L) (a : ℝ) (a0 : 0 < a) (a1 : a ≤ 1) : Body k U (O × Bool) L where
  p u o := B.p u o.1 * if o.2 then a else 1 - a
  key l u o := if o.2 then B.key l u o.1 else 0
  fare := B.fare
  nn u o := mul_nonneg (B.nn u _) (by split_ifs <;> linarith)
  one u := by simp [Fintype.sum_prod_type, ← mul_add, B.one]
  mp o := (B.mp o.1).mul_const _
  mkey l o := by split_ifs; exacts [B.mkey l o.1, measurable_const]
  mfare := B.mfare

lemma plain_eq (a0 : 0 < a) (a1 : a ≤ 1) : plain B a a0 a1 = lost (units B a) a a0 a1 := by
  simp only [plain, lost, units, smul_smul, inv_mul_cancel₀ a0.ne', one_smul]

lemma units_pay (v u) : (units B a).pay v u = B.pay (a • v) u := by
  have : (units B a).keys u = a • B.keys u := by
    simp only [Body.keys, units, ← Finset.smul_sum]
    rw [Finset.smul_sum]; exact Finset.sum_congr rfl fun o _ => smul_comm _ _ _
  rw [Body.pay, Body.pay, this, smul_dotProduct, dotProduct_smul]; rfl

lemma units_told (u o) : (units B a).told Y L u o = a ^ 2 • B.told Y L u o := by
  simp only [Body.told, units, Finset.smul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [smul_vecMulVec, vecMulVec_smul, smul_smul, smul_smul, smul_smul]; congr 1; ring

lemma sure_units (K : Matrix k k ℝ) : sure (fun l => a • g l) K = a ^ 2 * sure g K := by
  simp only [PricedEpisodes.doubt, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, ← mul_sum]; ring

lemma units_bends (R : Bends B top g κ) : Bends (units B a) (fun v => top (a • v)) (fun l => a • g l) κ := by
  have e : ∀ (x v m : k → ℝ), (a • x) ⬝ᵥ (v - m) = x ⬝ᵥ (a • v - a • m) := fun x v m => by rw [smul_dotProduct, ← dotProduct_smul, smul_sub]
  refine ⟨R.hκ, R.mtop.comp (measurable_id.const_smul a), fun v u => by rw [units_pay]; exact R.up _ _, fun m => ?_, fun m => ?_⟩
  · obtain ⟨x, hx⟩ := R.low (a • m)
    exact ⟨a • x, fun v => by simp only [e]; exact hx (a • v)⟩
  · obtain ⟨x, hx⟩ := R.high (a • m)
    exact ⟨a • x, fun v => by simp only [e]; exact hx (a • v)⟩

lemma units_worth (a0 : 0 < a) {e : ℝ} {X : Matrix k k ℝ} (h : Worth B Y top g T β e X) : Worth (units B a) Y (fun v => top (a • v)) (fun l => a • g l) T (β * a ^ 2) e (a ^ 2 • X) := by
  classical
  have a2 : 0 < a ^ 2 := by positivity
  induction h with
  | nought => rw [smul_zero]; exact .nought
  | add _ _ h h' => rw [smul_add]; exact .add h h'
  | less _ hX hZ he h => exact .less h (hX.smul a2.le) (fun y => by simp only [smul_mulVec, dotProduct_smul, smul_eq_mul]; exact mul_le_mul_of_nonneg_left (hZ y) a2.le) he
  | @part e Z hZ =>
    obtain ⟨e0, z0, zb, hv⟩ := hZ
    refine .part ⟨e0, z0.smul a2.le, fun y => ?_, fun m u₀ t ht => ?_⟩
    · have := mul_le_mul_of_nonneg_left (zb y) a2.le
      rw [one_form] at this ⊢
      rw [smul_mulVec, dotProduct_smul, smul_eq_mul]
      exact this.trans (le_of_eq (by ring))
    · obtain ⟨v, v1, v2⟩ := hv (a • m) u₀ t ht
      refine ⟨v, by simpa only [units_pay] using v1, fun P hP => ?_⟩
      have hP' : ((a ^ 2)⁻¹ • P).PosDef := hP.smul (by positivity)
      have e1 : ∀ X : Matrix k k ℝ, X.PosSemidef → sure (fun l => a • g l) (P + a ^ 2 • X) = sure g ((a ^ 2)⁻¹ • P + X) := fun X hX => by
        rw [sure_units, show P + a ^ 2 • X = a ^ 2 • ((a ^ 2)⁻¹ • P + X) by rw [smul_add, smul_smul, mul_inv_cancel₀ a2.ne', one_smul], sure_scale (hP'.add_posSemidef hX) a2, ← mul_assoc, mul_inv_cancel₀ a2.ne', one_mul]
      have e2 : ∀ o, sure (fun l => a • g l) (P + a ^ 2 • B.told Y L u₀ o + if o ∈ T then t • a ^ 2 • Z else 0) = sure g ((a ^ 2)⁻¹ • P + B.told Y L u₀ o + if o ∈ T then t • Z else 0) := fun o => by
        rw [add_assoc, show (a ^ 2 • B.told Y L u₀ o + if o ∈ T then t • a ^ 2 • Z else 0) = a ^ 2 • (B.told Y L u₀ o + if o ∈ T then t • Z else 0) by rw [smul_add]; split_ifs; exacts [by rw [smul_comm t], by rw [smul_zero]], e1 _ ((told_psd B L u₀ _).add (by split_ifs; exacts [z0.smul ht.le, .zero])), add_assoc]
      have h4 := v2 _ hP'
      simp only [units_told, e1 _ (told_psd B L v _), e2]
      exact h4

/-- The class doesn't hang on the units of the keys. -/
theorem units_asks (A : Asks B Y top g T q c β) (a0 : 0 < a) : Asks (units B a) Y (fun v => top (a • v)) (fun l => a • g l) T q c (β * a ^ 2) where
  hc := A.hc
  hβ := mul_nonneg A.hβ (sq_nonneg a)
  hq := A.hq
  tells := A.tells
  silent u o ho := by rw [units_told, A.silent u o ho, smul_zero]
  best m := by simp only [units_pay]; exact A.best _
  drawn w u u' := by
    obtain ⟨j, D, d, X, x, j0, j1, j2, hD, hX, near, dumb, cost⟩ := A.drawn (a • w) u u'
    refine ⟨j, a ^ 2 • D, d, fun o o' => a ^ 2 • X o o', x, j0, j1, j2, units_worth a0 hD, fun o o' => units_worth a0 (hX _ _), fun o ho o' => (near o ho o').imp id fun h y => ?_, fun o ho o' => (dumb o ho o').imp id fun h => by rw [units_told, h, smul_zero], by simpa only [units_pay] using cost⟩
    have := mul_le_mul_of_nonneg_left (h y) (sq_nonneg a)
    rw [units_told, units_told]
    simp only [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul] at this ⊢; linarith

/-- **Lost episodes with no `1 / a`**: any body of the class whose episodes come to nothing with the chance `1 - a`, and else count once, is in the class, with the same `c`. -/
theorem plain_asks (A : Asks B Y top g T q c β) (R : Bends B top g κ) (a0 : 0 < a) (a1 : a ≤ 1) :
    Bends (plain B a a0 a1) (fun v => top (a • v)) (fun l => a • g l) κ ∧ Asks (plain B a a0 a1) Y (fun v => top (a • v)) (fun l => a • g l) (T ×ˢ {true}) (q * a) c β := by
  rw [plain_eq]
  refine ⟨lost_bends (units_bends R) a0 a1, ?_⟩
  have := lost_asks (units_asks A a0) a0 a1
  rwa [mul_div_assoc, div_self (by positivity), mul_one] at this
end Units

/-! ### Kicks: how many courses, and what is lost -/

section Kicked
variable {k H O A : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace A] [Fintype O] [DecidableEq O] {Y ρ p G χ : ℝ} {S : ℕ}

/-- **Few coins in a long chain.** If the courses show `j` coins that may fall any way, a chain for `kicked_done` has more than `2 ^ (j + 1)` acts, and `m² / p` is above `8 ^ j`. -/
theorem few_coins [Nonempty k] (Q : Kicks k O A S p G χ) {j : ℕ} (f : O → Fin j → Bool) (hf : Function.Surjective f) {m : ℕ} (hm : Fintype.card O * Fintype.card k < m) (hS : 2 * m ≤ S) :
    2 ^ (j + 1) < S ∧ (8 : ℝ) ^ j < m ^ 2 / p := by
  have h1 : 2 ^ j ≤ Fintype.card O := by simpa using Fintype.card_le_of_surjective f hf
  have h2 : Fintype.card O ≤ Fintype.card O * Fintype.card k := Nat.le_mul_of_pos_right _ Fintype.card_pos
  refine ⟨by rw [pow_succ]; omega, ?_⟩
  have h3 : (Fintype.card O : ℝ) * p ≤ 1 := by
    have := sum_le_sum fun o (_ : o ∈ univ) => Q.rare Q.free o
    rwa [Q.one, sum_const, card_univ, nsmul_eq_mul] at this
  have p0 := Q.p0
  have h4 : (2 : ℝ) ^ j ≤ Fintype.card O := by exact_mod_cast h1
  have h5 : (2 : ℝ) ^ j < m := by exact_mod_cast (by omega : 2 ^ j < m)
  have h6 := mul_le_mul_of_nonneg_right h4 p0.le
  have b0 : (0 : ℝ) < 2 ^ j := by positivity
  rw [lt_div_iff₀ p0, show (8 : ℝ) ^ j = (2 ^ j) ^ 2 * 2 ^ j by rw [← pow_mul, ← pow_add, show (8 : ℝ) = 2 ^ 3 by norm_num, ← pow_mul]; congr 1; ring, mul_assoc]
  have h7 : ((2 : ℝ) ^ j) ^ 2 < m ^ 2 := pow_lt_pow_left₀ h5 b0.le two_ne_zero
  nlinarith [mul_nonneg b0.le p0.le, sq_nonneg ((2 : ℝ) ^ j)]

/-- So a chain with a coin at every act is never covered. -/
theorem no_coin_each_act [Nonempty k] (f : O → Fin S → Bool) (hf : Function.Surjective f) {m : ℕ} (hm : Fintype.card O * Fintype.card k < m) : ¬ 2 * m ≤ S := fun hS => by
  have h1 : 2 ^ S ≤ Fintype.card O := by simpa using Fintype.card_le_of_surjective f hf
  have h2 : Fintype.card O ≤ Fintype.card O * Fintype.card k := Nat.le_mul_of_pos_right _ Fintype.card_pos
  have := Nat.lt_two_pow_self (n := S)
  omega

variable (Q : Kicks k O A S p G χ) (W : Submodule ℝ (O → Fin S → k → ℝ))

/-- **The kicked chain with no log, no `p`, no `G`, no `χ`**: one agent, not told `N`, loses at most `15 s₀ + 58 d m Y √(N ρ reach) / S`. -/
theorem kicked_direct [Nonempty k] [TopologicalSpace A] [TopologicalSpace.SeparableSpace A] (cr : ∀ o, Continuous fun α => Q.r α o) (ct : Continuous Q.toll) {m : ℕ} (hm : Fintype.card O * Fintype.card k < m) (hS : 2 * m ≤ S) (blind : ∀ a : Fin S → k → ℝ, (fun _ => a) ∈ W) (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hχ : 0 ≤ χ) :
    ∃ act : ℕ → H → W × A, (∀ m, Measurable (act m)) ∧ ∀ N h,
      ∫⁻ w, M.bel h w * (kicked Q W ρ).lose M (crest Q ρ) (run act N) N w h ≤ ENNReal.ofReal (15 * sure (rays S ρ) (M.C h)⁻¹ + 58 * Fintype.card k * m * Y * √(N * reach S ρ * ρ) / S) := by
  have := Q.free
  have : Nonempty A := ⟨this⟩
  have A' := kicked_asks Q W hm hS blind hY hρ hχ
  have R := kicked_bends Q W hρ
  obtain ⟨j⟩ := ‹Nonempty k›
  have d0 : 0 < Fintype.card k := Fintype.card_pos_iff.2 ⟨j⟩
  have S0' : 0 < S := by omega
  have t0 := reach_pos hρ S0'
  have g0 : rays S ρ j ≠ 0 := fun e => by
    have := congrFun e j
    simp only [rays, Pi.single_eq_same, Pi.zero_apply] at this
    exact (Real.sqrt_pos.2 t0).ne' this
  have cp : ∀ l, Continuous fun u : Fin S → k → ℝ => place u l := fun l => continuous_finsetSum _ fun s _ => by split_ifs <;> fun_prop
  have cu : ∀ o, Continuous fun u : W × A => u.1.1 o := fun o => (continuous_apply o).comp (continuous_subtypeVal.comp continuous_fst)
  have cr' : ∀ o, Continuous fun u : W × A => Q.r u.2 o := fun o => (cr o).comp continuous_snd
  obtain ⟨η, act, h1, h2, h3⟩ := there_is_smooth M R A' g0 cr' (fun l o => (cp l).comp ((cu o).add continuous_const)) (by
    refine (continuous_finsetSum _ fun o _ => (cr' o).mul (Continuous.const_mul (continuous_finsetSum _ fun s _ => ?_) _)).add (ct.comp continuous_snd)
    have h := (continuous_apply s).comp (cu o)
    exact continuous_finsetSum _ fun i _ => ((continuous_apply i).comp h).mul ((continuous_apply i).comp h))
  refine ⟨act, h2, fun N h => ?_⟩
  have m0 : (0 : ℝ) < m := by exact_mod_cast (by omega : 0 < m)
  have S0 : (0 : ℝ) < S := by exact_mod_cast S0'
  have dd : (0 : ℝ) < Fintype.card k := by exact_mod_cast d0
  have w := worth_sum univ fun (i : k) _ => kicked_part Q W hm hS blind hY hρ (Pi.single i (1 : ℝ) : k → ℝ)
  have one : ∑ i : k, (Y ^ 2)⁻¹ • vecMulVec (Pi.single i (1 : ℝ) : k → ℝ) (Pi.single i 1 : k → ℝ) = (Y ^ 2)⁻¹ • (1 : Matrix k k ℝ) := by
    rw [← Finset.smul_sum]; congr 1
    ext a b
    simp [Matrix.sum_apply, vecMulVec_apply, Pi.single_apply, Matrix.one_apply]
  rw [one] at w
  have sq1 : ∀ i : k, (Pi.single i (1 : ℝ) : k → ℝ) ⬝ᵥ (Pi.single i 1 : k → ℝ) = 1 := fun i => by simp
  simp only [sq1, mul_one, sum_const, card_univ, nsmul_eq_mul] at w
  have gg : ∑ l : k, (rays S ρ l : k → ℝ) ⬝ᵥ (rays S ρ l : k → ℝ) = Fintype.card k * reach S ρ := by
    have : ∀ l : k, (rays S ρ l : k → ℝ) ⬝ᵥ (rays S ρ l : k → ℝ) = reach S ρ := fun l => by rw [rays, single_dotProduct, Pi.single_eq_same, Real.mul_self_sqrt t0.le]
    simp only [this, sum_const, card_univ, nsmul_eq_mul]
  refine (ask_direct R A' hY h1 h2 h3 le_rfl (by positivity) (by positivity) (by rw [gg]; positivity) (worth_askable A'.hβ w) N h).trans (ENNReal.ofReal_le_ofReal ?_)
  rw [gg]
  have e : √(2 * (Fintype.card k * (ρ / 2 * (23 * m ^ 2 / S ^ 2))) * (Fintype.card k * reach S ρ) / (Y ^ 2)⁻¹) = √23 * √(reach S ρ * ρ) * (Fintype.card k * m * Y / S) := by
    rw [show 2 * (Fintype.card k * (ρ / 2 * (23 * (m : ℝ) ^ 2 / S ^ 2))) * (Fintype.card k * reach S ρ) / (Y ^ 2)⁻¹ = 23 * (reach S ρ * ρ) * (Fintype.card k * m * Y / S) ^ 2 by field_simp, Real.sqrt_mul (by positivity), Real.sqrt_mul (by norm_num), Real.sqrt_sq (by positivity)]
  have e' : √((N : ℝ) * reach S ρ * ρ) = √(reach S ρ * ρ) * √N := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
  have h23 : √(23 : ℝ) ≤ 4.8 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  rw [e, e']
  have h4 := mul_le_mul_of_nonneg_right (by linarith : 12 * √(23 : ℝ) ≤ 58) (by positivity : 0 ≤ √(reach S ρ * ρ) * √N * (Fintype.card k * m * Y / S))
  calc _ = 15 * sure (rays S ρ) (M.C h)⁻¹ + 12 * √23 * (√(reach S ρ * ρ) * √N * (Fintype.card k * m * Y / S)) := by ring
    _ ≤ 15 * sure (rays S ρ) (M.C h)⁻¹ + 58 * (√(reach S ρ * ρ) * √N * (Fintype.card k * m * Y / S)) := by linarith
    _ = _ := by ring
end Kicked

/-! ### Any number of courses -/

section Many
open Module

/-- What orthonormal patterns show of a space adds up to no more than its directions. -/
lemma seen_part {E J : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [Fintype J] (V : Submodule ℝ E) [FiniteDimensional ℝ V] {c : J → E} (hc : Orthonormal ℝ c) : ∑ j, ‖V.orthogonalProjectionOnto (c j)‖ ^ 2 ≤ finrank ℝ V := by
  set v := stdOrthonormalBasis ℝ V
  have h1 : ∀ x, ‖V.orthogonalProjectionOnto x‖ ^ 2 = ∑ r, ‖inner ℝ x (v r : E)‖ ^ 2 := fun x => by
    rw [← v.sum_sq_norm_inner_left]
    exact Finset.sum_congr rfl fun r _ => by rw [Submodule.inner_orthogonalProjectionOnto_eq_of_mem_right]
  simp only [h1]
  rw [sum_comm]
  refine (sum_le_sum fun r _ => (hc.sum_inner_products_le (v r : E) (s := univ)).trans (le_of_eq (?_ : _ = (1 : ℝ)))).trans (by simp)
  have : ‖(v r : E)‖ = 1 := (Submodule.norm_coe _).trans (v.norm_eq_one r)
  rw [this, one_pow]

/-- A path swayed by patterns: what lies in the path's own space may be undone, no more. -/
lemma still_tells {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {k : Type*} [Fintype k] (x : k → E) {c : k → E} (hc : Orthonormal ℝ c) (a : ℝ) (y : k → ℝ) :
    a ^ 2 * (1 - ∑ i, ‖(Submodule.span ℝ (Set.range x)).orthogonalProjectionOnto (c i)‖ ^ 2) * (y ⬝ᵥ y) ≤ ‖∑ i, y i • x i + a • ∑ i, y i • c i‖ ^ 2 := by
  classical
  set V := Submodule.span ℝ (Set.range x)
  set z := a • ∑ i, y i • c i with hz
  have hx : ∑ i, y i • x i ∈ V := Submodule.sum_mem _ fun i _ => V.smul_mem _ (Submodule.subset_span ⟨i, rfl⟩)
  have h1 := V.norm_sq_eq_add_norm_sq_projection
  have h2 : Vᗮ.orthogonalProjectionOnto (∑ i, y i • x i + z) = Vᗮ.orthogonalProjectionOnto z := by
    have h0 : Vᗮ.orthogonalProjectionOnto (∑ i, y i • x i) = 0 := Submodule.orthogonalProjectionOnto_eq_zero_iff.2 (V.le_orthogonal_orthogonal hx)
    rw [map_add, h0, zero_add]
  have h3 := h1 (∑ i, y i • x i + z)
  have h4 := h1 z
  rw [h2] at h3
  have h5 : ‖z‖ ^ 2 = a ^ 2 * (y ⬝ᵥ y) := by
    rw [hz, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, ← real_inner_self_eq_norm_sq, hc.inner_sum]
    simp [dotProduct]
  have h6 : ‖V.orthogonalProjectionOnto z‖ ^ 2 ≤ a ^ 2 * ((y ⬝ᵥ y) * ∑ i, ‖V.orthogonalProjectionOnto (c i)‖ ^ 2) := by
    rw [hz, map_smul, map_sum, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
    refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg a)
    have := norm_sum_le univ fun i => V.orthogonalProjectionOnto (y i • c i)
    refine (pow_le_pow_left₀ (norm_nonneg _) this 2).trans ?_
    simp only [map_smul, norm_smul, Real.norm_eq_abs]
    refine (sum_mul_sq_le_sq_mul_sq univ (fun i => |y i|) _).trans (le_of_eq ?_)
    simp [dotProduct, sq]
  have h7 := sq_nonneg ‖V.orthogonalProjectionOnto (∑ i, y i • x i + z)‖
  linarith

/-- `m` slow patterns, one after the other. -/
lemma bumps {S m : ℕ} (m0 : 0 < m) (hS : 2 * m ≤ S) :
    ∃ c : Fin m → ℕ → ℝ, (∀ b, c b 0 = 0) ∧ (∀ b, ∑ s ∈ range S, c b s ^ 2 = 1) ∧ (∀ b, ∑ s ∈ range S, (c b (s + 1) - c b s) ^ 2 ≤ 23 * m ^ 2 / S ^ 2) ∧ ∀ b b', b ≠ b' → ∀ s, c b s * c b' s = 0 := by
  set j := S / m with hj
  have j2 : 2 ≤ j := (Nat.le_div_iff_mul_le m0).2 hS
  have j0 : 0 < j := by omega
  have jS : j * m ≤ S := Nat.div_mul_le_self S m
  have Sj : S < (j + 1) * m := by have := Nat.lt_div_mul_add (a := S) m0; rw [add_mul, one_mul]; exact this
  set a' : Fin m → ℕ → ℝ := fun b x => if x = b then 1 else 0 with ha'
  have a3 : ∀ b, ∑ x ∈ range m, a' b x ^ 2 = 1 := fun b => by
    rw [Finset.sum_eq_single (b : ℕ)]
    · simp [ha']
    · intro x _ hx; simp [ha', hx]
    · intro hx; exact (hx (mem_range.2 b.2)).elim
  have z0 : ∀ b s, j * m ≤ s → hills j (a' b) s = 0 := fun b s hs => by
    have : ¬ s / j < m := by rw [not_lt, Nat.le_div_iff_mul_le j0, mul_comm]; exact hs
    have h2 : s / j ≠ b := fun h => this (h ▸ b.2)
    simp [hills, ha', h2]
  have J : (2 : ℝ) ≤ j := by exact_mod_cast j2
  set F : ℝ := ((j : ℝ) ^ 5 - j) / 30 with hF
  have F0 : 0 < F := by
    have : (j : ℝ) ^ 5 - j = j * (j ^ 2 - 1) * (j ^ 2 + 1) := by ring
    have h1 : 0 < (j : ℝ) ^ 2 - 1 := by nlinarith
    rw [hF, this]; positivity
  have h1 : ∀ b₀, ∑ s ∈ range S, hills j (a' b₀) s ^ 2 = F := fun b₀ => by
    rw [cut jS _ fun s hs => by rw [z0 b₀ s hs]; simp, by_stretch]
    calc _ = ∑ b ∈ range m, a' b₀ b ^ 2 * F := Finset.sum_congr rfl fun b _ => by
          rw [Finset.sum_congr rfl fun i hi => by rw [hills_at (a' b₀) b (mem_range.1 hi).le j0, mul_pow], ← mul_sum, hill_sq, hF]; ring
      _ = F := by rw [← sum_mul, a3 b₀, one_mul]
  have h2 : ∀ b₀, ∑ s ∈ range S, (hills j (a' b₀) (s + 1) - hills j (a' b₀) s) ^ 2 = ((j : ℝ) ^ 3 - j) / 3 := fun b₀ => by
    rw [cut jS _ fun s hs => by rw [z0 b₀ s hs, z0 b₀ (s + 1) (by omega)]; simp, by_stretch]
    calc _ = ∑ b ∈ range m, a' b₀ b ^ 2 * (((j : ℝ) ^ 3 - j) / 3) := Finset.sum_congr rfl fun b _ => by
          rw [Finset.sum_congr rfl fun i hi => by rw [add_assoc, hills_at (a' b₀) b (mem_range.1 hi).le j0, hills_at (a' b₀) b (Nat.succ_le_of_lt (mem_range.1 hi)) j0, ← mul_sub, mul_pow], ← mul_sum, hill_steps]; ring
      _ = _ := by rw [← sum_mul, a3 b₀, one_mul]
  have sF := Real.sq_sqrt F0.le
  refine ⟨fun b s => (√F)⁻¹ * hills j (a' b) s, fun b => by simp [hills], fun b => ?_, fun b => ?_, fun b b' hb s => ?_⟩
  · simp only [mul_pow, ← mul_sum, h1, inv_pow, sF]; exact inv_mul_cancel₀ F0.ne'
  · simp only [← mul_sub, mul_pow, ← mul_sum, h2, inv_pow, sF]
    have S0 : (0 : ℝ) < S := by exact_mod_cast (by omega : 0 < S)
    have p1 : (S : ℝ) ≤ 3 / 2 * j * m := by
      have : (S : ℝ) ≤ (j + 1) * m := by exact_mod_cast Sj.le
      have mm : (0 : ℝ) < m := by exact_mod_cast m0
      nlinarith
    have p2 : (S : ℝ) ^ 2 ≤ (3 / 2 * j * m) ^ 2 := pow_le_pow_left₀ S0.le p1 2
    have h4 : 0 < (j : ℝ) ^ 2 - 1 := by nlinarith
    rw [inv_mul_eq_div, div_le_div_iff₀ F0 (by positivity)]
    have e1 : ((j : ℝ) ^ 3 - j) / 3 = j * (j ^ 2 - 1) / 3 := by ring
    have e2 : F = j * (j ^ 2 - 1) * (j ^ 2 + 1) / 30 := by rw [hF]; ring
    have p3 : 0 ≤ (j : ℝ) * (j ^ 2 - 1) / 3 := by positivity
    have p4 := mul_le_mul_of_nonneg_left p2 p3
    rw [e1, e2]
    have : 0 ≤ (j : ℝ) * (j ^ 2 - 1) * m ^ 2 := by positivity
    nlinarith
  · have : a' b (s / j) * a' b' (s / j) = 0 := by
      simp only [ha']; split_ifs with h h'
      · exact (hb (Fin.ext (h.symm.trans h'))).elim
      all_goals simp
    simp only [hills]
    linear_combination ((√F)⁻¹ ^ 2 * (((s % j : ℕ) : ℝ) * (j - (s % j : ℕ))) ^ 2) * this

variable {k H O A : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace A] [Fintype O] [DecidableEq O] {Y ρ p G χ : ℝ} {S : ℕ}
variable (Q : Kicks k O A S p G χ) (W : Submodule ℝ (O → Fin S → k → ℝ))

lemma place_many {J : Type*} (s : Finset J) (f : J → Fin S → k → ℝ) (l : ℕ) : place (∑ i ∈ s, f i) l = ∑ i ∈ s, place (f i) l := by
  simp only [place, Finset.sum_apply]
  rw [sum_comm]
  exact Finset.sum_congr rfl fun s _ => by split_ifs <;> simp

lemma place_times (a : ℝ) (f : Fin S → k → ℝ) (l : ℕ) : place (a • f) l = a • place f l := by
  simp only [place, Finset.smul_sum]
  exact Finset.sum_congr rfl fun s _ => by split_ifs <;> simp

/-- In a kicked chain, whatever the kicks and however many the courses, some slow sway asks for enough, but for half of what isn't known. -/
lemma sways_can [Nonempty k] (hS : 8 * Fintype.card k ^ 2 ≤ S) (blind : ∀ a : Fin S → k → ℝ, (fun _ => a) ∈ W) (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (n : ℕ) (h : H) :
    ∃ u, count_done (kicked Q W ρ) M (crest Q ρ) (rays S ρ) n h u ≤ 4 * √46 * Fintype.card k ^ 3 * Y * √(reach S ρ * ρ) / S * √(n + 1) + (1 - 1 / 2) * ((n + 1) * sure (rays S ρ) (M.C h)⁻¹) := by
  classical
  set d := Fintype.card k with hd
  have d0 : 0 < d := Fintype.card_pos
  have S0' : 0 < S := lt_of_lt_of_le (by positivity) hS
  have dd : (0 : ℝ) < d := by exact_mod_cast d0
  have S0 : (0 : ℝ) < S := by exact_mod_cast S0'
  have t0 := reach_pos hρ S0'
  obtain ⟨c, c0, c1, c2, c3⟩ := bumps (S := S) (m := 4 * d * d) (by positivity) (by nlinarith)
  let e : Fin (4 * d) × k ≃ Fin (4 * d * d) := Fintype.equivFinOfCardEq (by simp [hd])
  set C : Fin (4 * d) × k → EuclideanSpace ℝ (Fin S) := fun i => WithLp.toLp 2 fun l : Fin S => c (e i) l with hC
  have orth : Orthonormal ℝ C := by
    rw [orthonormal_iff_ite]
    intro i i'
    have h1 : inner ℝ (C i) (C i') = ∑ l : Fin S, c (e i) l * c (e i') l := by simp [hC, PiLp.inner_apply, mul_comm]
    rw [h1]
    split_ifs with hi
    · subst hi; rw [← c1 (e i), sum_range]; exact Finset.sum_congr rfl fun l _ => by ring
    · exact Finset.sum_eq_zero fun l _ => c3 _ _ (fun h => hi (e.injective h)) l
  -- the way that is best by the mean, as it is kicked
  set v := M.mean h with hv
  set X : O → k → EuclideanSpace ℝ (Fin S) := fun o j => WithLp.toLp 2 fun l : Fin S => place (go ρ v + Q.ξ o) l j with hX
  set f : Fin (4 * d) → O → ℝ := fun b o => ∑ i, ‖(Submodule.span ℝ (Set.range (X o))).orthogonalProjectionOnto (C (b, i))‖ ^ 2 with hf
  set r := Q.r Q.free with hr
  have r0 : ∀ o, 0 ≤ r o := fun o => Q.p0.le.trans (Q.rare _ o)
  have f0 : ∀ b o, 0 ≤ f b o := fun b o => sum_nonneg fun _ _ => sq_nonneg _
  have all : ∀ o, ∑ b, f b o ≤ d := fun o => by
    have h1 := seen_part (Submodule.span ℝ (Set.range (X o))) orth
    rw [Fintype.sum_prod_type] at h1
    exact h1.trans (by exact_mod_cast finrank_range_le_card (R := ℝ) (X o))
  have : Nonempty (Fin (4 * d)) := ⟨⟨0, by omega⟩⟩
  obtain ⟨b, -, hb⟩ := exists_le_of_sum_le (s := univ) (f := fun b => ∑ o, r o * f b o) (g := fun _ => (1 / 4 : ℝ)) univ_nonempty (by
    rw [sum_comm]
    simp only [← mul_sum]
    refine (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (all o) (r0 o)).trans (le_of_eq ?_)
    rw [← sum_mul, Q.one]; simp; ring)
  -- how far to sway
  set R := √((n : ℝ) + 1) with hR
  have R0 : 0 < R := Real.sqrt_pos.2 (by positivity)
  have R2 : R * R = n + 1 := Real.mul_self_sqrt (by positivity)
  set t := reach S ρ with ht
  set cc : ℝ := d * (23 * (4 * d * d) ^ 2 / S ^ 2) with hcc
  have cc0 : 0 < cc := by positivity
  set a := 4 * √46 * d ^ 3 * Y * √(t * ρ) / S with ha
  have a0 : 0 < a := by positivity
  have a2 : a ^ 2 = 2 * ρ * cc * (d * t) * Y ^ 2 := by
    rw [ha, div_pow, mul_pow, mul_pow, mul_pow, mul_pow, Real.sq_sqrt (by norm_num), Real.sq_sqrt (by positivity), hcc]; field_simp; ring
  set E := √(a * R / (ρ * cc)) with hE
  have E2 : E ^ 2 = a * R / (ρ * cc) := Real.sq_sqrt (by positivity)
  have E0 : 0 < E ^ 2 := by rw [E2]; positivity
  set q : Fin S → k → ℝ := ∑ i, E • sway (fun l : Fin S => c (e (b, i)) l) (Pi.single i 1) with hq
  have pq : ∀ l : Fin S, ∀ y : k → ℝ, place q l ⬝ᵥ y = E * ∑ i, y i * c (e (b, i)) l := fun l y => by
    rw [hq, place_many, sum_dotProduct, mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [place_times, sway_place _ _ l l.2, smul_dotProduct, smul_dotProduct, single_dotProduct, smul_eq_mul, smul_eq_mul]; ring
  have cost : ∑ s, q s ⬝ᵥ q s ≤ E ^ 2 * cc := by
    have h1 : ∀ s, q s ⬝ᵥ q s = E ^ 2 * ∑ i, sway (fun l : Fin S => c (e (b, i)) l) (Pi.single i (1 : ℝ) : k → ℝ) s ⬝ᵥ sway (fun l : Fin S => c (e (b, i)) l) (Pi.single i (1 : ℝ) : k → ℝ) s := fun s => by
      have h2 : ∀ j, q s j = E * (c (e (b, j)) s - if h : 0 < (s : ℕ) then c (e (b, j)) (s - 1 : ℕ) else 0) := fun j => by
        simp only [hq, sway, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
        rw [Finset.sum_eq_single j]
        · simp
        · intro i _ hi; simp [Ne.symm hi]
        · simp
      simp only [dotProduct, h2, mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.sum_eq_single j]
      · simp [sway]; ring
      · intro i _ hi; simp [sway, hi]
      · simp
    simp only [h1, ← mul_sum]
    refine mul_le_mul_of_nonneg_left ?_ E0.le
    rw [sum_comm]
    refine (sum_le_sum fun i _ => (sway_steps (c0 (e (b, i))) (Pi.single i (1 : ℝ) : k → ℝ)).trans ?_).trans (le_of_eq (by rw [sum_const, card_univ, nsmul_eq_mul]))
    have : (Pi.single i (1 : ℝ) : k → ℝ) ⬝ᵥ (Pi.single i 1 : k → ℝ) = 1 := by simp
    rw [this, mul_one]
    exact (c2 _).trans (le_of_eq (by push_cast; ring))
  refine ⟨(⟨_, blind (go ρ v + q)⟩, Q.free), ?_⟩
  set u : W × A := (⟨_, blind (go ρ v + q)⟩, Q.free) with hu
  set s := sure (rays S ρ) (M.C h)⁻¹ with hs
  have s0 : 0 ≤ s := sure_nn h
  have gg : ∑ l : k, (rays S ρ l : k → ℝ) ⬝ᵥ (rays S ρ l : k → ℝ) = d * t := by
    have : ∀ l : k, (rays S ρ l : k → ℝ) ⬝ᵥ (rays S ρ l : k → ℝ) = t := fun l => by rw [rays, single_dotProduct, Pi.single_eq_same, Real.mul_self_sqrt t0.le]
    simp only [this, sum_const, card_univ, nsmul_eq_mul, hd]
  set w := d * t * Y ^ 2 / E ^ 2 with hw
  have w0 : 0 ≤ w := by positivity
  -- each course: enough is told, or the pattern was mostly seen
  have each : ∀ o, sure (rays S ρ) (then_known (kicked Q W ρ) M h u o) ≤ w + 2 * f b o * s := fun o => by
    rcases le_or_gt (f b o) (1 / 2) with ho | ho
    · refine (doubt_bound (known_pos h u o) (z := E ^ 2 / (2 * Y ^ 2)) (by positivity) fun y => ?_).trans ?_
      · have h1 := still_tells (X o) (c := fun i => C (b, i)) (orth.comp _ fun i i' h => (Prod.ext_iff.1 h).2) E y
        have h2 : ‖∑ i, y i • X o i + E • ∑ i, y i • C (b, i)‖ ^ 2 = ∑ l : Fin S, (place (u.1.1 o + Q.ξ o) l ⬝ᵥ y) ^ 2 := by
          rw [EuclideanSpace.real_norm_sq_eq]
          refine Finset.sum_congr rfl fun l _ => ?_
          have h3 : u.1.1 o + Q.ξ o = (go ρ v + Q.ξ o) + (1 : ℝ) • q := by simp only [hu, one_smul]; abel
          rw [h3, place_add, one_smul, add_dotProduct, pq]
          simp [hX, hC, dotProduct, mul_comm]
        rw [h2] at h1
        have h4 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ (Y ^ 2)⁻¹)
        rw [← kicked_told Q W (ρ := ρ)] at h4
        have h5 := form_nonneg (M.pos h).inv y
        have h6 : E ^ 2 / (2 * Y ^ 2) * (y ⬝ᵥ y) ≤ (Y ^ 2)⁻¹ * (E ^ 2 * (1 - f b o) * (y ⬝ᵥ y)) := by
          have : (Y ^ 2)⁻¹ * (E ^ 2 * (1 - f b o) * (y ⬝ᵥ y)) = E ^ 2 / (2 * Y ^ 2) * (y ⬝ᵥ y) * (2 * (1 - f b o)) := by field_simp
          rw [this]
          exact le_mul_of_one_le_right (mul_nonneg (by positivity) (self_nonneg' y)) (by linarith)
        rw [then_known, add_mulVec, dotProduct_add]; linarith
      · rw [gg]
        have h1 : 0 ≤ 2 * f b o * s := mul_nonneg (mul_nonneg (by norm_num) (f0 _ _)) s0
        refine le_trans (le_of_eq ?_) (le_add_of_nonneg_right h1)
        rw [hw]; field_simp
    · have h1 : sure (rays S ρ) (then_known (kicked Q W ρ) M h u o) ≤ s := doubt_mono (M.pos h).inv (known_pos h u o) (known_more h u o)
      have h2 := mul_le_mul_of_nonneg_right ho.le s0
      linarith
  have h1 : left_open (kicked Q W ρ) M (rays S ρ) h u ≤ w + 1 / 2 * s := by
    refine (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (each o) ((kicked Q W ρ).nn u o)).trans ?_
    have h2 : ∑ o, (kicked Q W ρ).p u o * (w + 2 * f b o * s) = w + 2 * s * ∑ o, r o * f b o := by
      have : ∀ o, (kicked Q W ρ).p u o = r o := fun _ => rfl
      simp only [this, mul_add, sum_add_distrib, ← sum_mul, mul_sum]
      rw [show ∑ o, r o = 1 from Q.one _, one_mul]; congr 1
      exact Finset.sum_congr rfl fun o _ => by ring
    rw [h2]
    have := mul_le_mul_of_nonneg_left hb (by positivity : 0 ≤ 2 * s)
    linarith
  have h2 : crest Q ρ v - (kicked Q W ρ).pay v u ≤ a * R / 2 := by
    rw [kicked_loss Q W hρ]
    simp only [hu, Q.toll_free, add_zero, Pi.add_apply, add_sub_cancel_left, ← sum_mul, Q.one, one_mul]
    refine (mul_le_mul_of_nonneg_left cost (by positivity)).trans (le_of_eq ?_)
    rw [E2]; field_simp
  have h3 : ((n : ℝ) + 1) * w = a * R / 2 := by
    rw [hw, E2, ← R2]; field_simp; linear_combination (-1 : ℝ) * a2
  have h4 := mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ n + 1)
  rw [mul_add, h3] at h4
  rw [count_done, ← hv]
  linarith

/-- **A kicked chain with any number of courses, however rare**, as with a coin at every act: where `S ≥ 8 d²`, one agent, not told `N`, loses at most `30 s₀ + 652 d³ Y √(N ρ reach) / S`. Neither how many the courses are, nor `p`, nor the kicks come in. -/
theorem any_courses [Nonempty k] [TopologicalSpace A] [TopologicalSpace.SeparableSpace A] (cr : ∀ o, Continuous fun α => Q.r α o) (ct : Continuous Q.toll) (hS : 8 * Fintype.card k ^ 2 ≤ S) (blind : ∀ a : Fin S → k → ℝ, (fun _ => a) ∈ W) (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) :
    ∃ act : ℕ → H → W × A, (∀ m, Measurable (act m)) ∧ ∀ N h,
      ∫⁻ w, M.bel h w * (kicked Q W ρ).lose M (crest Q ρ) (run act N) N w h ≤ ENNReal.ofReal (30 * sure (rays S ρ) (M.C h)⁻¹ + 652 * Fintype.card k ^ 3 * Y * √(N * reach S ρ * ρ) / S) := by
  have : Nonempty A := ⟨Q.free⟩
  have : Nonempty (W × A) := ⟨(0, Q.free)⟩
  have R := kicked_bends Q W hρ
  obtain ⟨j⟩ := ‹Nonempty k›
  have : Nonempty k := ⟨j⟩
  have d0 : 0 < Fintype.card k := Fintype.card_pos
  have S0' : 0 < S := lt_of_lt_of_le (by positivity) hS
  have t0 := reach_pos hρ S0'
  have g0 : rays S ρ j ≠ 0 := fun e => by
    have := congrFun e j
    simp only [rays, Pi.single_eq_same, Pi.zero_apply] at this
    exact (Real.sqrt_pos.2 t0).ne' this
  have cp : ∀ l, Continuous fun u : Fin S → k → ℝ => place u l := fun l => continuous_finsetSum _ fun s _ => by split_ifs <;> fun_prop
  have cu : ∀ o, Continuous fun u : W × A => u.1.1 o := fun o => (continuous_apply o).comp (continuous_subtypeVal.comp continuous_fst)
  have cr' : ∀ o, Continuous fun u : W × A => Q.r u.2 o := fun o => (cr o).comp continuous_snd
  obtain ⟨η, act, h1, h2, h3⟩ := some_agent (Y := Y) M R (β := 0) le_rfl g0 cr' (fun l o => (cp l).comp ((cu o).add continuous_const)) (by
    refine (continuous_finsetSum _ fun o _ => (cr' o).mul (Continuous.const_mul (continuous_finsetSum _ fun s _ => ?_) _)).add (ct.comp continuous_snd)
    have h := (continuous_apply s).comp (cu o)
    exact continuous_finsetSum _ fun i _ => ((continuous_apply i).comp h).mul ((continuous_apply i).comp h))
  refine ⟨act, h2, fun N h => ?_⟩
  refine (mean_direct R (fun v => ⟨(⟨_, blind (go ρ v)⟩, Q.free), by have := kicked_loss Q W hρ v (⟨_, blind (go ρ v)⟩, Q.free); simp [Q.toll_free] at this; linarith⟩) hY h1 h2 h3 (q := 1 / 2) (by norm_num) (by norm_num) (by positivity) (sways_can Q W hS blind M hY hρ) N h).trans (ENNReal.ofReal_le_ofReal ?_)
  have e' : √((N : ℝ) * reach S ρ * ρ) = √(reach S ρ * ρ) * √N := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
  have h46 : √(46 : ℝ) ≤ 6.79 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  rw [e']
  have h4 := mul_le_mul_of_nonneg_right (by linarith : 96 * √(46 : ℝ) ≤ 652) (by positivity : 0 ≤ √(reach S ρ * ρ) * √N * (Fintype.card k ^ 3 * Y / S))
  calc _ = 30 * sure (rays S ρ) (M.C h)⁻¹ + 96 * √46 * (√(reach S ρ * ρ) * √N * (Fintype.card k ^ 3 * Y / S)) := by ring
    _ ≤ 30 * sure (rays S ρ) (M.C h)⁻¹ + 652 * (√(reach S ρ * ρ) * √N * (Fintype.card k ^ 3 * Y / S)) := by linarith
    _ = _ := by ring
end Many

end Checks
end ByDoneChance
end Bamdp

#print axioms Bamdp.ByDoneChance.Checks.by_counting
#print axioms Bamdp.ByDoneChance.Checks.mean_direct
#print axioms Bamdp.ByDoneChance.Checks.worth_askable
#print axioms Bamdp.ByDoneChance.Checks.ask_direct
#print axioms Bamdp.ByDoneChance.Checks.coin_small
#print axioms Bamdp.ByDoneChance.Checks.units_asks
#print axioms Bamdp.ByDoneChance.Checks.plain_asks
#print axioms Bamdp.ByDoneChance.Checks.few_coins
#print axioms Bamdp.ByDoneChance.Checks.no_coin_each_act
#print axioms Bamdp.ByDoneChance.Checks.kicked_direct
#print axioms Bamdp.ByDoneChance.Checks.any_courses
