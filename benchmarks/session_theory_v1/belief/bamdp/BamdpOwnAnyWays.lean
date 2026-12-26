import BamdpOwnCritic
import BamdpAnyBody

/-!
# The own critic, with any ways

`Own` (`BamdpOwnCritic`): `W m` is the least of living `m + 1` episodes by the mean, and of the best way now and `W (m + 1)` next. Here the ways are any compact set and not finitely many: acts from a bounded continuum, rules that answer the kicks within an episode. Moves are known; pay is linear in hidden numbers, with normal noise, and the belief is normal and exact. `cert` is what an episode loses by the mean.

**In short** (`every_body`, `runs`). In every such body the equation has one solution. There are agents that go by it within any slack above nought, and each with `g < 1` loses at most a log times what any agent does. The best agent loses at most `C N ^ (2/3)` here, and `C √N (1 + log N)` by `every_body_root` in the review.

**1. One solution** (`own_own`, `own_only`, `settles_in`). Any set of ways, not even compact; only the best pay has to be measurable. Used again and again from ANY critic, the equation comes within the factor `1 + 2 (m + 1) / (m + D + 1)` of the solution after `m + 2 + 2 D` uses, both ways. `own_between`: the solution is between what the best agent loses in `m + 1` more episodes and 3 times that.

**2. The agent** (`Takes`, `any_ways`, `any_ways_best`). Its way is the least by the critic but for a part `e / (m + 1)` of that and a part `g` of `cert`. With `g + s ≤ 1` it is within `9 exp (2 + 3 e) / s * (log₂ N + 3)` of any agent. `near_any_ways` has the errors of the critic too, `a cert` too low and `b cert` too high: `(1 + e) (3 a + b) + g + s ≤ 1`.
* The plan with an end, what the best agent loses in `m + 1` more episodes, does as a critic too, with 3 for 9 (`best_near`). That one is no equation, and it changes slowly (3).
* Such agents there are (`chooser`): the first way of a dense list that does. A least way is there at each record (`least_way`); that one can choose it measurably isn't shown, and a slack is enough.

**3. How it hangs on the belief.** `own_cont`, `ahead_cont`: continuous in the mean and the covariance, with compact ways. How fast, for the mean at one covariance, `x` the most that one episode's loss can change as the world is moved so (`2 K |δ|` with every part of a key up to `K`, `|δ|` the sum of the parts of the move):
* `best_slowly`, `best_lipschitz`: what the best agent loses in `n` more episodes changes by `n x` at most.
* `own_slowly`: the solution by `(3 (m + 1) + 4 D) x`, and a part `2 (m + 1) / (m + D + 1)` of itself, for every `D`. Whether by a fixed number times `(m + 1) x` isn't settled.
* Against `g cert`: a critic of `m` episodes needs the mean to about `g cert / (m + 1)` in pay.

**4. Units** (`own_units`). Hidden numbers, noise and fares `c` times as large make it `c` times as large, exactly.

**5. The best agent** (`power`, `best_there`). Ask a few ways whose keys span all the others, `N ^ (2/3)` times each, then live by the mean. After `n` episodes of a way what isn't known of its pay is at most `1 / (n + 1)` of a number, in squares and in the mean (`held_vague`). `C` hangs on the body, the noise and the belief at the start, and isn't bounded over them.

**6. A runner** (`Runner`, `runs`). Known moves with finitely many kicks, from one start; a way gives each act by all the kicks before it. So the best way is the best rule, and not the best list of acts.

What it does not say.
* An episode's rule can't answer the pays told within it. Neither can the agents it is held against.
* Kicks are finitely many, known in chance and seen. Every episode has the same start and the same length. No unknown moves.
* `2/3` isn't sharp (`every_body_root`). No floor is shown here.
* `W` is a function of the whole belief. How to find it, or a least way by it, isn't treated.
* Change with the covariance is only shown to be continuous.
* Not new in kind: to try for `N ^ (2/3)` and then stay is the plain rule for such problems.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory Filter
open scoped ENNReal NNReal Topology
namespace Bamdp
namespace OwnAnyWays
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone OneLine OwnCritic

/-! ### One solution, whatever the ways -/

section One
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {F G V W : ℕ → H → ℝ≥0∞} {act : ℕ → H → U}

variable (B M top) in
/-- The equation used once. -/
noncomputable def once (F : ℕ → H → ℝ≥0∞) (m : ℕ) (h : H) : ℝ≥0∞ := min ((m + 1 : ℕ) * cert B M top h) (⨅ u, now B M top F m h u)

variable (B M top) in
/-- And `n` times. -/
noncomputable def often (F : ℕ → H → ℝ≥0∞) : ℕ → ℕ → H → ℝ≥0∞
  | 0 => F
  | n + 1 => once B M top (often F n)

variable (B M top) in
/-- To live as long again by the mean. -/
noncomputable def plain (m : ℕ) (h : H) : ℝ≥0∞ := (m + 1 : ℕ) * cert B M top h

/-- How near `m + 1 + 2 D` uses come after `m` episodes: within the factor `1 + 2 (m + 1) / (m + D + 1)`. -/
noncomputable def close (m D : ℕ) : ℝ≥0∞ := 1 + 2 * (m + 1 : ℕ) * ((m + D + 1 : ℕ) : ℝ≥0∞)⁻¹

lemma close_top (m D) : close m D ≠ ⊤ := by
  have : ((m + D + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := ENNReal.inv_ne_top.2 (by simp)
  unfold close; finiteness

lemma close_one (m D) : 1 ≤ close m D := le_self_add

lemma close_none (m) : close m 0 = 3 := by
  rw [close, add_zero, mul_assoc, ENNReal.mul_inv_cancel (by simp) (ENNReal.natCast_ne_top _)]; norm_num

lemma close_ends (m) : Tendsto (close m) atTop (𝓝 1) := by
  have h1 : Tendsto (fun D : ℕ => ((m + D + 1 : ℕ) : ℝ≥0∞)⁻¹) atTop (𝓝 0) :=
    ENNReal.tendsto_inv_nat_nhds_zero.comp (tendsto_atTop_mono (fun D => (by change D ≤ _; omega)) tendsto_id)
  have h2 := (ENNReal.Tendsto.const_mul (a := 2 * ((m + 1 : ℕ) : ℝ≥0∞)) h1 (Or.inr (by finiteness))).const_add 1
  rwa [mul_zero, add_zero] at h2

/-- What holds but for `close` holds. -/
lemma in_the_end {x y : ℝ≥0∞} (m) (h : ∀ D, x ≤ close m D * y) : x ≤ y := by
  have := ENNReal.Tendsto.mul_const (b := y) (close_ends m) (Or.inl one_ne_zero)
  rw [one_mul] at this
  exact ge_of_tendsto' this h

lemma once_mono (h : ∀ m h, F m h ≤ G m h) (m h₀) : once B M top F m h₀ ≤ once B M top G m h₀ :=
  min_le_min le_rfl (iInf_mono fun _ => add_le_add le_rfl (next_mono B M (h (m + 1)) _ _))

lemma often_mono (h : ∀ m h, F m h ≤ G m h) (n) : ∀ m h, often B M top F n m h ≤ often B M top G n m h := by
  induction n with
  | zero => exact h
  | succ n ih => exact once_mono ih

lemma once_plain (F : ℕ → H → ℝ≥0∞) (m h) : once B M top F m h ≤ plain B M top m h := min_le_left _ _

/-- **The equation draws together**: a part of what is open is closed with each use, since an episode loses `cert` at least. -/
lemma draws {m D : ℕ} (hF : ∀ h, F (m + 1) h ≤ close (m + 1) D * G (m + 1) h) (h) : once B M top F m h ≤ close m (D + 1) * once B M top G m h := by
  have c1 := close_one m (D + 1)
  rw [once, once, mul_min, ENNReal.mul_iInf_of_ne (zero_lt_one.trans_le c1).ne' (close_top _ _)]
  refine le_min ((min_le_left _ _).trans (le_mul_of_one_le_left' c1)) (le_iInf fun u => ?_)
  set l := lacks B M top h u with hl
  set n := next B M (G (m + 1)) h u with hn
  have cl : cert B M top h ≤ l := iInf_le _ _
  rcases le_total n ((m + 1 : ℕ) * l) with g | g
  · refine (min_le_right _ _).trans ((iInf_le _ u).trans ?_)
    have h1 : now B M top F m h u ≤ l + close (m + 1) D * n := by
      rw [now, hn, ← next_mul B M (close_top _ _)]; exact add_le_add le_rfl (next_mono B M hF h u)
    refine h1.trans ?_
    change _ ≤ close m (D + 1) * (l + n)
    rw [close, close, show m + 1 + D + 1 = m + (D + 1) + 1 by ring]
    set t := ((m + (D + 1) + 1 : ℕ) : ℝ≥0∞)⁻¹
    calc _ = l + n + 2 * (m + 1 : ℕ) * t * n + 2 * t * n := by push_cast; ring
      _ ≤ l + n + 2 * (m + 1 : ℕ) * t * n + 2 * t * ((m + 1 : ℕ) * l) := by gcongr
      _ = _ := by ring
  · refine (min_le_left _ _).trans ?_
    calc _ ≤ (m + 1 : ℕ) * l := by gcongr
      _ ≤ 1 * (l + n) := by rw [one_mul]; exact g.trans le_add_self
      _ ≤ _ := by gcongr; rfl

/-- What the best agent loses in `m + 1` more episodes is under all uses, from `plain` on. -/
lemma ahead_plain (hY : 0 < Y) (ht : Measurable top) (d) : ∀ n m, n ≤ m + 1 → ∀ h, ahead B M top n 0 h ≤ often B M top (plain B M top) d m h := by
  have low : ∀ n m, n ≤ m + 1 → ∀ h, ahead B M top n 0 h ≤ plain B M top m h := fun n m hn h => by
    have := ahead_far (B := B) (M := M) hY ht 0 n ENNReal.zero_ne_top h
    rw [zero_add, zero_add] at this
    refine this.trans ?_
    change (n : ℝ≥0∞) * _ ≤ (m + 1 : ℕ) * _
    gcongr
  induction d with
  | zero => exact low
  | succ d ih =>
    intro n m hn h
    refine le_min (low n m hn h) ?_
    cases n with
    | zero => rw [ahead_none]; exact zero_le
    | succ n => exact iInf_mono fun u => add_le_add le_rfl (next_mono B M (ih n (m + 1) (by omega)) h u)

lemma plain_ahead (d) : ∀ m h, often B M top (plain B M top) d m h ≤ ahead B M top d (m + 1 + d : ℕ) h := by
  induction d with
  | zero => exact fun _ _ => le_rfl
  | succ d ih => exact fun m h => (min_le_right _ _).trans (iInf_mono fun u => add_le_add le_rfl (next_mono B M (fun h => (ih (m + 1) h).trans_eq (by rw [show m + 1 + 1 + d = m + 1 + (d + 1) by ring])) h u))

lemma three (hY : 0 < Y) (ht : Measurable top) (m h) : often B M top (plain B M top) (m + 1) m h ≤ 3 * ahead B M top (m + 1) 0 h := by
  refine (plain_ahead (m + 1) m h).trans ?_
  refine (ENNReal.mul_le_mul_iff_right (a := ((m + 1 : ℕ) : ℝ≥0∞)) (by simp) (ENNReal.natCast_ne_top _)).1 ((ahead_end hY ht (m + 1) (m + 1 + (m + 1)) h).trans (le_of_eq ?_))
  push_cast; ring

/-- Uses from `plain` on come near each other, uniformly in the record. -/
lemma plain_near (hY : 0 < Y) (ht : Measurable top) (D) : ∀ m d h, often B M top (plain B M top) (m + 1 + 2 * D) m h ≤ close m D * often B M top (plain B M top) d m h := by
  induction D with
  | zero => intro m d h; rw [close_none]; exact (three hY ht m h).trans (mul_le_mul_right (ahead_plain hY ht d _ m le_rfl h) _)
  | succ D ih =>
    intro m d h
    rw [show m + 1 + 2 * (D + 1) = (m + 1 + 1 + 2 * D) + 1 by ring]
    cases d with
    | zero => exact (once_plain _ m h).trans (le_mul_of_one_le_left' (close_one _ _))
    | succ d => exact draws (ih (m + 1) d) h

variable (B M top) in
/-- **The own critic**, for any set of ways: the least of all uses of the equation, from living by the mean on. -/
noncomputable def own (m : ℕ) (h : H) : ℝ≥0∞ := ⨅ d, often B M top (plain B M top) d m h

lemma plain_own (hY : 0 < Y) (ht : Measurable top) (D m h) : often B M top (plain B M top) (m + 1 + 2 * D) m h ≤ close m D * own B M top m h := by
  rw [own, ENNReal.mul_iInf_of_ne (zero_lt_one.trans_le (close_one _ _)).ne' (close_top _ _)]
  exact le_iInf fun d => plain_near hY ht D m d h

/-- **It solves the equation**: any set of ways, nothing asked of it, nor of `cert`. -/
theorem own_own (hY : 0 < Y) (ht : Measurable top) : Own B M top (own B M top) := fun m h => by
  refine le_antisymm (le_min (iInf_le _ 0) (le_iInf fun u => in_the_end (m + 1) fun D => ?_)) (le_iInf fun d => ?_)
  · refine (iInf_le _ (m + 1 + 1 + 2 * D + 1)).trans ((min_le_right _ _).trans ((iInf_le _ u).trans ?_))
    rw [now, now, mul_add, ← next_mul B M (close_top _ _)]
    exact add_le_add (le_mul_of_one_le_left' (close_one _ _)) (next_mono B M (plain_own hY ht D (m + 1)) h u)
  · cases d with
    | zero => exact min_le_left _ _
    | succ d => exact once_mono (fun m h => iInf_le _ d) m h

lemma often_own (hO : Own B M top W) (n) : often B M top W n = W := by
  induction n with
  | zero => rfl
  | succ n ih => funext m h; rw [often, ih]; exact (hO m h).symm

/-- **The equation has one solution**, whatever the ways. -/
theorem own_only (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top W) : W = own B M top := by
  have up : ∀ d m h, W m h ≤ often B M top (plain B M top) d m h := fun d m h => by
    have := often_mono (B := B) (M := M) (top := top) (F := W) (G := plain B M top) (fun m h => (hO m h).trans_le (min_le_left _ _)) d m h
    rwa [often_own hO] at this
  have low : ∀ n m, n ≤ m + 1 → ∀ h, ahead B M top n 0 h ≤ W m h := fun n => by
    induction n with
    | zero => intro m _ h; rw [ahead_none]; exact zero_le
    | succ n ih =>
      intro m hn h
      rw [hO m h]
      exact le_min (ahead_plain hY ht 0 (n + 1) m hn h) (iInf_mono fun u => add_le_add le_rfl (next_mono B M (ih (m + 1) (by omega)) h u))
  have near : ∀ D m h, often B M top (plain B M top) (m + 1 + 2 * D) m h ≤ close m D * W m h := fun D => by
    induction D with
    | zero => intro m h; rw [close_none]; exact (three hY ht m h).trans (mul_le_mul_right (low _ m le_rfl h) _)
    | succ D ih =>
      intro m h
      rw [show m + 1 + 2 * (D + 1) = (m + 1 + 1 + 2 * D) + 1 by ring]
      have := draws (ih (m + 1)) h (B := B) (M := M) (top := top)
      rwa [show once B M top W m h = W m h from (hO m h).symm] at this
  funext m h
  exact le_antisymm (le_iInf fun d => up d m h) (in_the_end m fun D => (iInf_le _ _).trans (near D m h))

/-- What the best agent loses in `m + 1` more episodes, but for a factor `3`. -/
theorem own_between (hY : 0 < Y) (ht : Measurable top) (m h) : ahead B M top (m + 1) 0 h ≤ own B M top m h ∧ own B M top m h ≤ 3 * ahead B M top (m + 1) 0 h :=
  ⟨le_iInf fun d => ahead_plain hY ht d _ m le_rfl h, (iInf_le _ _).trans (three hY ht m h)⟩

/-- **From any critic**, after `m + 2 + 2 D` uses, within the factor `1 + 2 (m + 1) / (m + D + 1)` of the solution both ways, at every record. -/
theorem settles_in (hY : 0 < Y) (ht : Measurable top) (X : ℕ → H → ℝ≥0∞) (D m h) :
    often B M top X (m + 2 + 2 * D) m h ≤ close m D * own B M top m h ∧ own B M top m h ≤ close m D * often B M top X (m + 2 + 2 * D) m h := by
  have up : ∀ n m h, often B M top X (n + 1) m h ≤ often B M top (plain B M top) n m h := fun n => by
    induction n with
    | zero => exact fun m h => once_plain X m h
    | succ n ih => exact once_mono ih
  have low : ∀ d n m, n ≤ m + 1 → n ≤ d → ∀ h, ahead B M top n 0 h ≤ often B M top X d m h := fun d => by
    induction d with
    | zero => intro n m _ hn h; rw [Nat.le_zero.1 hn, ahead_none]; exact zero_le
    | succ d ih =>
      intro n m hn hd h
      refine le_min (ahead_plain hY ht 0 n m hn h) ?_
      cases n with
      | zero => rw [ahead_none]; exact zero_le
      | succ n => exact iInf_mono fun u => add_le_add le_rfl (next_mono B M (ih n (m + 1) (by omega) (by omega)) h u)
  have near : ∀ D m h, own B M top m h ≤ close m D * often B M top X (m + 2 + 2 * D) m h := fun D => by
    induction D with
    | zero => intro m h; rw [close_none]; exact (own_between hY ht m h).2.trans (mul_le_mul_right (low _ _ m le_rfl (by omega) h) _)
    | succ D ih =>
      intro m h
      rw [show m + 2 + 2 * (D + 1) = (m + 1 + 2 + 2 * D) + 1 by ring, own_own hY ht m h]
      exact draws (ih (m + 1)) h
  refine ⟨?_, near D m h⟩
  rw [show m + 2 + 2 * D = m + 1 + 2 * D + 1 by ring]
  exact (up _ m h).trans (plain_own hY ht D m h)

/-! ### The agent, with a slack -/

variable (B M top) in
/-- **A chooser as it can be**: at each record its way is the least by the critic, but for a part `e / (m + 1)` of that and a part `g` of `cert`, of what an episode loses at least. -/
def Takes (W : ℕ → H → ℝ≥0∞) (e g : ℝ≥0) (act : ℕ → H → U) : Prop :=
  ∀ m h, now B M top W m h (act m h) ≤ (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * (⨅ u, now B M top W m h u) + g * cert B M top h

lemma takes_falls {e g r η s : ℝ≥0} (hc : ∀ h, cert B M top h ≠ ⊤) (hf : Takes B M top W e g act) (hs : Sound B M top W r η) (h1 : (1 + e) * η + g + s ≤ 1) : Falls B M top W (r + e + r * e) s act := fun m h => by
  set i := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ with hi
  have i1 : i ≤ 1 := part_le m
  set c := cert B M top h with hcd
  set l := lacks B M top h (act m h) with hl
  set N := next B M (W (m + 1)) h (act m h) with hN
  have cl : c ≤ l := iInf_le _ _
  set K : ℝ≥0∞ := (((1 + e) * η + g : ℝ≥0) : ℝ≥0∞) with hK
  have a1 : l + N ≤ (1 + (r + e + r * e : ℝ≥0) * i) * W m h + K * c := by
    calc _ ≤ (1 + e * i) * ((1 + r * i) * W m h + η * c) + g * c := (hf m h).trans (add_le_add (mul_le_mul_right (hs m h) _) le_rfl)
      _ = (1 + (r + e + r * e * i) * i) * W m h + ((1 + e * i) * η + g) * c := by ring
      _ ≤ (1 + (r + e + r * e * 1) * i) * W m h + ((1 + e * 1) * η + g) * c := by gcongr
      _ = _ := by rw [hK]; push_cast; ring
  have a2 : (s * l + N) + K * c ≤ l + N := by
    have h2 : (K + s : ℝ≥0∞) ≤ 1 := by rw [hK]; exact_mod_cast h1
    calc _ ≤ (s * l + N) + K * l := by gcongr
      _ = (K + s) * l + N := by ring
      _ ≤ 1 * l + N := by gcongr
      _ = _ := by rw [one_mul]
  exact (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top ENNReal.coe_ne_top (hc h))).1 (a2.trans a1)

/-- **Near every agent**, any set of ways, a critic with errors and a chooser with slack: too low by `a cert`, too high by `b cert`. -/
theorem near_any_ways (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (fin : ∀ h, cert B M top h ≠ ⊤) (hA : ∀ d, Measurable (ahead B M top d 0)) {a b e g s : ℝ≥0}
    (low : ∀ m h, own B M top m h ≤ V m h + a * cert B M top h) (high : ∀ m h, V m h ≤ own B M top m h + b * cert B M top h) (s0 : 0 < s) (h1 : (1 + e) * (3 * a + b) + g + s ≤ 1)
    (ha : ∀ m, Measurable (act m)) (hf : Takes B M top V e g act) {N : ℕ} (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 3 * (ENNReal.ofReal (Real.exp (2 + e + 2 * e : ℝ≥0)) * (3 + b) * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have hs : Sound B M top V 2 (3 * a + b) := fun m h => by
    have h2 := own_sound hY ht (own_own (B := B) (M := M) (top := top) hY ht) m h
    rw [ENNReal.coe_zero, zero_mul, add_zero] at h2
    set i := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹
    have i1 : i ≤ 1 := part_le m
    set c := cert B M top h with hcd
    calc _ ≤ ⨅ u, (now B M top (own B M top) m h u + b * c) := iInf_mono fun u => by
          rw [now, now, add_assoc]
          refine add_le_add le_rfl ((next_mono B M (fun h => (high (m + 1) h).trans_eq (add_comm _ _)) h u).trans ?_)
          rw [next_add B M (hc.const_mul _), next_mul B M ENNReal.coe_ne_top, add_comm]
          exact add_le_add le_rfl (mul_le_mul_right (cert_next hY ht h u) _)
      _ = (⨅ u, now B M top (own B M top) m h u) + b * c := ENNReal.iInf_add.symm
      _ ≤ (1 + (2 : ℝ≥0) * i) * (V m h + a * c) + b * c := by gcongr; exact h2.trans (mul_le_mul_right (low m h) _)
      _ = (1 + (2 : ℝ≥0) * i) * V m h + ((1 + (2 : ℝ≥0) * i) * a * c + b * c) := by ring
      _ ≤ (1 + (2 : ℝ≥0) * i) * V m h + ((1 + (2 : ℝ≥0) * 1) * a * c + b * c) := by gcongr
      _ = _ := by push_cast; ring
  refine near_by_critic hY ht hA ha (δ := 0) (by finiteness) (le_add_right (by norm_num)) s0 (le_add_self.trans h1) (by simp) (takes_falls fin hf hs h1) hN (fun m _ h => ?_) hσ' h
  rw [zero_mul, add_zero, add_mul]
  refine (high m h).trans (add_le_add (own_between hY ht m h).2 (mul_le_mul_right ?_ _))
  rw [← ahead_one (B := B) (M := M) (top := top) hY h]; exact ahead_grow (by omega) h

/-- **What the best agent loses in `m + 1` more episodes is itself a critic that does**, and by a smaller factor. No equation, a plan with an end. -/
theorem best_near (hY : 0 < Y) (ht : Measurable top) (fin : ∀ h, cert B M top h ≠ ⊤) (hA : ∀ d, Measurable (ahead B M top d 0)) {e g s : ℝ≥0} (s0 : 0 < s) (h1 : g + s ≤ 1)
    (ha : ∀ m, Measurable (act m)) (hf : Takes B M top (fun m => ahead B M top (m + 1) 0) e g act) {N : ℕ} (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 3 * (ENNReal.ofReal (Real.exp (2 + e + 2 * e : ℝ≥0)) * 1 * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have hs : Sound B M top (fun m => ahead B M top (m + 1) 0) 2 0 := fun m h => by
    rw [ENNReal.coe_zero, zero_mul, add_zero]
    change ahead B M top (m + 1 + 2) 0 h ≤ _
    refine (ahead_far hY ht (m + 1) 2 ENNReal.zero_ne_top h).trans ?_
    have h2 := ahead_end (B := B) (M := M) hY ht (m + 1) 2 h
    refine (ENNReal.mul_le_mul_iff_right (a := ((m + 1 : ℕ) : ℝ≥0∞)) (by simp) (ENNReal.natCast_ne_top _)).1 ?_
    rw [zero_add]
    refine h2.trans (le_of_eq ?_)
    have := part_mul 2 m (ahead B M top (m + 1) 0 h)
    rw [ENNReal.coe_ofNat, mul_left_comm, this]; push_cast; ring
  exact near_by_critic hY ht hA ha (δ := 0) (by finiteness) le_rfl s0 (le_add_self.trans h1) (by simp) (takes_falls fin hf hs (by simpa using h1)) hN (fun m _ h => by simp) hσ' h
end One

/-! ### The belief moved, and other units -/

section Moves
variable {k H H' U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace H'] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y Y' c : ℝ} {δ : k → ℝ}
variable {B B' : Body k U O L} {M : Mind k H Y} {M' : Mind k H' Y'} {top top' : (k → ℝ) → ℝ}

lemma lint_moved {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] (μ : Measure E) [μ.IsAddHaarMeasure] (hc : 0 < c) (δ : E) (F : E → ℝ≥0∞) :
    ∫⁻ w, F w ∂μ = ENNReal.ofReal (c ^ Module.finrank ℝ E) * ∫⁻ w, F (c • w + δ) ∂μ := by
  have e1 : ∫⁻ w, F (c • w + δ) ∂μ = ENNReal.ofReal |(c ^ Module.finrank ℝ E)⁻¹| * ∫⁻ w, F w ∂μ := by
    have h1 := lintegral_map_equiv (μ := μ) (fun w => F (w + δ)) (MeasurableEquiv.smul₀ c hc.ne')
    have h2 : Measure.map (MeasurableEquiv.smul₀ c hc.ne' : E ≃ᵐ E) μ = ENNReal.ofReal |(c ^ Module.finrank ℝ E)⁻¹| • μ := Measure.map_addHaar_smul μ hc.ne'
    rw [h2, lintegral_smul_measure, lintegral_add_right_eq_self (μ := μ) F δ] at h1
    exact h1.symm
  have cp : 0 < c ^ Module.finrank ℝ E := pow_pos hc _
  rw [e1, ← mul_assoc, ← ENNReal.ofReal_mul cp.le, abs_of_pos (inv_pos.2 cp), mul_inv_cancel₀ cp.ne', ENNReal.ofReal_one, one_mul]

/-- **The same belief in other words**: numbers `c` times as large, and moved by `δ`. -/
def Moved (M : Mind k H Y) (M' : Mind k H' Y') (c : ℝ) (δ : k → ℝ) (h : H) (h' : H') : Prop := M'.C h' = c ^ 2 • M.C h ∧ M'.mean h' = c • M.mean h + δ

lemma Moved.nx (hY : 0 < Y) (hc : 0 < c) (e : Y' = c * Y) {h : H} {h' : H'} (s : Moved M M' c δ h h') (z : k → ℝ) (y : ℝ) : Moved M M' c δ (M.nx h z y) (M'.nx h' z (c * y + z ⬝ᵥ δ)) := by
  have sp : Belief.spread (Y' ^ 2) (c ^ 2 • M.C h) z = c ^ 2 * Belief.spread (Y ^ 2) (M.C h) z := by
    simp only [Belief.spread, smul_mulVec, dotProduct_smul, smul_eq_mul, e]; ring
  have g : Belief.gain (Y' ^ 2) (c ^ 2 • M.C h) z = Belief.gain (Y ^ 2) (M.C h) z := by
    have p := Belief.spread_pos (φ := z) (sq_pos_of_pos hY) (M.pos h)
    rw [Belief.gain, Belief.gain, sp, smul_mulVec, smul_smul]
    congr 1; field_simp
  refine ⟨?_, ?_⟩
  · rw [M'.C_nx, M.C_nx, s.1, Belief.stepP, Belief.stepP, g, Belief.kda, Belief.kda, mul_smul_comm, smul_add]
    congr 1
    ext i j; simp [vecMulVec_apply]
  · rw [M'.mean_nx, M.mean_nx, s.1, s.2, g, dotProduct_add, dotProduct_smul, smul_eq_mul, smul_add, smul_smul]
    rw [show c * y + z ⬝ᵥ δ - (c * z ⬝ᵥ M.mean h + z ⬝ᵥ δ) = c * (y - z ⬝ᵥ M.mean h) by ring]
    abel

lemma Moved.back (hc : 0 < c) {h : H} {h' : H'} (s : Moved M M' c δ h h') : Moved M' M c⁻¹ (-(c⁻¹ • δ)) h' h := by
  refine ⟨?_, ?_⟩
  · rw [s.1, smul_smul, ← mul_pow, inv_mul_cancel₀ hc.ne', one_pow, one_smul]
  · rw [s.2, smul_add, smul_smul, inv_mul_cancel₀ hc.ne', one_smul, add_neg_cancel_right]

lemma nrm_moved (hc : 0 < c) (e : Y' = c * Y) (a b y : ℝ) : ENNReal.ofReal c * nrm Y' (c * a + b) (c * y + b) = nrm Y a y := by
  rw [nrm, nrm, ← ENNReal.ofReal_mul hc.le, Belief.normal, Belief.normal, e]
  congr 1
  rw [show 2 * Real.pi * (c * Y) ^ 2 = c ^ 2 * (2 * Real.pi * Y ^ 2) by ring, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le, mul_inv, ← mul_assoc, ← mul_assoc, mul_inv_cancel₀ hc.ne', one_mul]
  congr 2
  rw [show c * y + b - (c * a + b) = c * (y - a) by ring, mul_pow, mul_pow, mul_inv]
  field_simp

lemma bel_moved (hc : 0 < c) {h : H} {h' : H'} (s : Moved M M' c δ h h') (w : k → ℝ) : ENNReal.ofReal (c ^ Fintype.card k) * M'.bel h' (c • w + δ) = M.bel h w := by
  rw [Mind.bel, Mind.bel, ← ENNReal.ofReal_mul (by positivity), Belief.normalVec, Belief.normalVec, s.1, s.2]
  congr 1
  have dp := (M.pos h).det_pos
  have hu : IsUnit (M.C h).det := dp.ne'.isUnit
  have cu : IsUnit (c ^ 2) := (pow_pos hc 2).ne'.isUnit
  have e1 : √(c ^ 2 • M.C h).det = c ^ Fintype.card k * √(M.C h).det := by
    rw [det_smul, ← pow_mul, mul_comm 2, pow_mul, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by positivity)]
  have e2 : Belief.energy (c ^ 2 • M.C h) (c • M.mean h + δ) (c • w + δ) = Belief.energy (M.C h) (M.mean h) w := by
    have i : (c ^ 2 • M.C h)⁻¹ = (c ^ 2)⁻¹ • (M.C h)⁻¹ := by
      refine Matrix.inv_eq_left_inv ?_
      rw [smul_mul_smul_comm, inv_mul_cancel₀ (by positivity), nonsing_inv_mul _ hu, one_smul]
    rw [Belief.energy, Belief.energy, add_sub_add_right_eq_sub, ← smul_sub, i]
    simp only [smul_mulVec, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
    field_simp
  rw [e1, e2]
  have : c ^ Fintype.card k ≠ 0 := by positivity
  rw [← mul_assoc]; congr 1
  rw [mul_left_comm, mul_inv, ← mul_assoc, mul_inv_cancel₀ this, one_mul]

lemma tell_moved (hY : 0 < Y) (hc : 0 < c) (e : Y' = c * Y) (hk : B'.key = B.key) {f' : H' → ℝ≥0∞} {f : H → ℝ≥0∞} (hf : ∀ h h', Moved M M' c δ h h' → f' h' ≤ f h) (u o l) :
    ∀ w h h', Moved M M' c δ h h' → B'.tell M' (fun _ h => f' h) u o l (c • w + δ) h' ≤ B.tell M (fun _ h => f h) u o l w h := by
  induction l with
  | zero => exact fun _ h h' s => hf h h' s
  | succ l ih =>
    intro w h h' s
    simp only [Body.tell, hk]
    set z := B.key l u o
    rw [lint_moved volume hc (z ⬝ᵥ δ), Module.finrank_self, pow_one, ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine lintegral_mono fun y => ?_
    rw [smul_eq_mul, ← mul_assoc, show z ⬝ᵥ (c • w + δ) = c * (z ⬝ᵥ w) + z ⬝ᵥ δ by rw [dotProduct_add, dotProduct_smul, smul_eq_mul], nrm_moved hc e]
    exact mul_le_mul_right (ih w _ _ (s.nx hY hc e z y)) _

lemma mean_moved (hc : 0 < c) {F' : (k → ℝ) → ℝ≥0∞} {F : (k → ℝ) → ℝ≥0∞} (hF : ∀ w, F' (c • w + δ) ≤ F w) {h : H} {h' : H'} (s : Moved M M' c δ h h') : ∫⁻ w, M'.bel h' w * F' w ≤ ∫⁻ w, M.bel h w * F w := by
  rw [lint_moved volume hc δ, Module.finrank_pi, ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun w => ?_
  rw [← mul_assoc, bel_moved hc s]
  exact mul_le_mul_right (hF w) _

lemma next_moved (hY : 0 < Y) (hc : 0 < c) (e : Y' = c * Y) (hp : B'.p = B.p) (hk : B'.key = B.key) {f' : H' → ℝ≥0∞} {f : H → ℝ≥0∞} {a x : ℝ≥0∞} (ha : a ≠ ⊤) (hf : ∀ h h', Moved M M' c δ h h' → f' h' ≤ x + a * f h) {h h'} (s : Moved M M' c δ h h') (u) :
    next B' M' f' h' u ≤ x + a * next B M f h u := by
  have h1 : next B' M' f' h' u ≤ next B M (fun h => x + a * f h) h u := by
    simp only [next, after, hp]
    exact Finset.sum_le_sum fun o _ => mul_le_mul_right (mean_moved hc (fun w => tell_moved hY hc e hk hf u o L w h h' s) s) _
  refine h1.trans (le_of_eq ?_)
  rw [next_add B M measurable_const, next_const B M hY, next_mul B M ha]

variable (hY : 0 < Y) (hc : 0 < c) (e : Y' = c * Y) (hp : B'.p = B.p) (hk : B'.key = B.key) {x : ℝ≥0∞} (hx : ∀ w u, ENNReal.ofReal (top' (c • w + δ) - B'.pay (c • w + δ) u) ≤ x + ENNReal.ofReal c * ENNReal.ofReal (top w - B.pay w u))
include hc hx

lemma lacks_moved {h h'} (s : Moved M M' c δ h h') (u) : lacks B' M' top' h' u ≤ x + ENNReal.ofReal c * lacks B M top h u := by
  refine (mean_moved (F := fun w => x + ENNReal.ofReal c * ENNReal.ofReal (top w - B.pay w u)) hc (fun w => hx w u) s).trans (le_of_eq ?_)
  simp only [mul_add, mul_left_comm _ (ENNReal.ofReal c)]
  rw [lintegral_add_left ((M.bel_meas h).mul_const _), lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, bel_const]; rfl

lemma cert_moved {h h'} (s : Moved M M' c δ h h') : cert B' M' top' h' ≤ x + ENNReal.ofReal c * cert B M top h := by
  rw [cert, cert, ENNReal.mul_iInf_of_ne (ENNReal.ofReal_pos.2 hc).ne' ENNReal.ofReal_ne_top, ENNReal.add_iInf]
  exact iInf_mono fun u => lacks_moved hc hx s u

include hY e hp hk

/-- What the best agent loses, from the belief moved. -/
lemma ahead_moved (X : ℝ≥0∞) (n) : ∀ {h h'}, Moved M M' c δ h h' → ahead B' M' top' n X h' ≤ (n + X) * x + ENNReal.ofReal c * ahead B M top n X h := by
  induction n with
  | zero =>
    intro h h' s
    rw [ahead, ahead, Nat.cast_zero, zero_add]
    exact (mul_le_mul_right (cert_moved hc hx s) X).trans (le_of_eq (by ring))
  | succ n ih =>
    intro h h' s
    rw [ahead, ahead, ENNReal.mul_iInf_of_ne (ENNReal.ofReal_pos.2 hc).ne' ENNReal.ofReal_ne_top, ENNReal.add_iInf]
    refine iInf_mono fun u => (add_le_add (lacks_moved hc hx s u) (next_moved hY hc e hp hk ENNReal.ofReal_ne_top (fun h h' s => ih s) s u)).trans (le_of_eq ?_)
    push_cast; ring

lemma often_moved (d) : ∀ m {h h'}, Moved M M' c δ h h' → often B' M' top' (plain B' M' top') d m h' ≤ (m + 1 + 2 * d : ℕ) * x + ENNReal.ofReal c * often B M top (plain B M top) d m h := by
  induction d with
  | zero =>
    intro m h h' s
    exact (mul_le_mul_right (cert_moved hc hx s) _).trans (le_of_eq (by simp only [often, plain]; push_cast; ring))
  | succ d ih =>
    intro m h h' s
    change min _ _ ≤ _ + _ * min _ _
    rw [mul_min, ENNReal.mul_iInf_of_ne (ENNReal.ofReal_pos.2 hc).ne' ENNReal.ofReal_ne_top, ← min_add_add_left, ENNReal.add_iInf]
    refine min_le_min ?_ (iInf_mono fun u => (add_le_add (lacks_moved hc hx s u) (next_moved hY hc e hp hk ENNReal.ofReal_ne_top (fun h h' s => ih (m + 1) s) s u)).trans (le_of_eq ?_))
    · refine (mul_le_mul_right (cert_moved hc hx s) _).trans ?_
      calc _ = ((m + 1 : ℕ) : ℝ≥0∞) * x + ENNReal.ofReal c * ((m + 1 : ℕ) * cert B M top h) := by ring
        _ ≤ _ := add_le_add (mul_le_mul_left (by exact_mod_cast (by omega)) _) le_rfl
    · rw [now]; push_cast; ring

/-- **The own critic from the belief moved.** `D` is free. -/
theorem own_moved (ht : Measurable top) (D m) {h h'} (s : Moved M M' c δ h h') : own B' M' top' m h' ≤ (3 * (m + 1) + 4 * D : ℕ) * x + ENNReal.ofReal c * (close m D * own B M top m h) := by
  refine (iInf_le _ (m + 1 + 2 * D)).trans ((often_moved hY hc e hp hk hx (m + 1 + 2 * D) m s).trans (add_le_add (le_of_eq ?_) (mul_le_mul_right (plain_own hY ht D m h) _)))
  congr 2; ring
end Moves

section Slowly
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ}

/-- Two records with the same covariance, the means `δ` apart. -/
def Apart (M : Mind k H Y) (δ : k → ℝ) (h h' : H) : Prop := M.C h' = M.C h ∧ M.mean h' = M.mean h + δ

lemma Apart.moved {δ : k → ℝ} {h h' : H} (s : Apart M δ h h') : Moved M M 1 δ h h' := ⟨by rw [s.1, one_pow, one_smul], by rw [s.2, one_smul]⟩

/-- **What the best agent loses in `n` more episodes changes slowly with the mean**: by `n` times what one episode's loss can change with the world. -/
theorem best_slowly (hY : 0 < Y) {δ : k → ℝ} {x : ℝ} (hx : ∀ w u, (top (w + δ) - B.pay (w + δ) u) - (top w - B.pay w u) ≤ x) (n) {h h' : H} (s : Apart M δ h h') :
    ahead B M top n 0 h' ≤ n * ENNReal.ofReal x + ahead B M top n 0 h := by
  have := ahead_moved (B := B) (B' := B) (M := M) (M' := M) (top := top) (top' := top) hY one_pos (one_mul Y).symm rfl rfl (x := ENNReal.ofReal x) (δ := δ) (fun w u => by
    rw [one_smul, ENNReal.ofReal_one, one_mul]
    exact (ENNReal.ofReal_le_ofReal (by linarith [hx w u] : _ ≤ x + (top w - B.pay w u))).trans ENNReal.ofReal_add_le) 0 n s.moved
  simpa using this

/-- **The own critic changes slowly with the mean**, but for a part of itself that is as small as one likes. -/
theorem own_slowly (hY : 0 < Y) (ht : Measurable top) {δ : k → ℝ} {x : ℝ} (hx : ∀ w u, (top (w + δ) - B.pay (w + δ) u) - (top w - B.pay w u) ≤ x) (D m) {h h' : H} (s : Apart M δ h h') :
    own B M top m h' ≤ (3 * (m + 1) + 4 * D : ℕ) * ENNReal.ofReal x + close m D * own B M top m h := by
  have := own_moved (B := B) (B' := B) (M := M) (M' := M) (top := top) (top' := top) hY one_pos (one_mul Y).symm rfl rfl (x := ENNReal.ofReal x) (δ := δ) (fun w u => by
    rw [one_smul, ENNReal.ofReal_one, one_mul]
    exact (ENNReal.ofReal_le_ofReal (by linarith [hx w u] : _ ≤ x + (top w - B.pay w u))).trans ENNReal.ofReal_add_le) ht D m s.moved
  simpa using this
end Slowly

section Units
variable {k H H' U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace H'] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y c : ℝ}
variable {B B' : Body k U O L} {M : Mind k H Y} {M' : Mind k H' (c * Y)} {top top' : (k → ℝ) → ℝ}

/-- **Units**: hidden numbers, noise, fares and pay all `c` times as large, the critic is `c` times as large. This is exact, for every body and count. -/
theorem own_units (hY : 0 < Y) (hc : 0 < c) (ht : Measurable top) (ht' : Measurable top') (hp : B'.p = B.p) (hk : B'.key = B.key) (hf : ∀ u, B'.fare u = c * B.fare u) (hh : ∀ w, top' (c • w) = c * top w) (m) {h : H} {h' : H'} (s : Moved M M' c 0 h h') :
    own B' M' top' m h' = ENNReal.ofReal c * own B M top m h := by
  have pay : ∀ w u, B'.pay (c • w) u = c * B.pay w u := fun w u => by
    simp only [Body.pay, Body.keys, hp, hk, hf, dotProduct_smul, smul_eq_mul]; ring
  have c0 := (ENNReal.ofReal_pos.2 hc).ne'
  have ci : 0 < c⁻¹ := inv_pos.2 hc
  have inv : ENNReal.ofReal c * ENNReal.ofReal c⁻¹ = 1 := by rw [← ENNReal.ofReal_mul hc.le, mul_inv_cancel₀ hc.ne', ENNReal.ofReal_one]
  refine le_antisymm (in_the_end m fun D => ?_) (in_the_end m fun D => ?_)
  · have := own_moved (B := B) (B' := B') (M := M) (M' := M') (top := top) (top' := top') hY hc rfl hp hk (x := 0) (δ := 0) (fun w u => by
      rw [add_zero, zero_add, hh, pay, ← mul_sub, ENNReal.ofReal_mul hc.le]) ht D m s
    rw [mul_zero, zero_add] at this
    exact this.trans (le_of_eq (by ring))
  · have e : ∀ w : k → ℝ, c • c⁻¹ • w = w := fun w => by rw [smul_smul, mul_inv_cancel₀ hc.ne', one_smul]
    have b := s.back hc
    rw [smul_zero, neg_zero] at b
    have := own_moved (B := B') (B' := B) (M := M') (M' := M) (top := top') (top' := top) (mul_pos hc hY) ci (by field_simp) hp.symm hk.symm (x := 0) (δ := 0) (fun w u => by
      rw [add_zero, zero_add, ← ENNReal.ofReal_mul ci.le]
      refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
      have h1 := hh (c⁻¹ • w); have h2 := pay (c⁻¹ • w) u
      rw [e] at h1 h2
      rw [h1, h2, ← mul_sub, ← mul_assoc, inv_mul_cancel₀ hc.ne', one_mul]) ht' D m b
    rw [mul_zero, zero_add] at this
    calc _ ≤ ENNReal.ofReal c * (ENNReal.ofReal c⁻¹ * (close m D * own B' M' top' m h')) := mul_le_mul_right this _
      _ = _ := by rw [← mul_assoc, inv, one_mul]
end Units

/-! ### Ways that aren't finitely many: what is measurable, and a chooser -/

section Half
variable {X Z : Type*} [TopologicalSpace X] {f g G : X → ℝ≥0∞}

lemma lsc_mul (hf : LowerSemicontinuous f) (hg : LowerSemicontinuous g) : LowerSemicontinuous fun x => f x * g x := fun x => by
  refine lowerSemicontinuousAt_iff_le_liminf.2 ?_
  exact (mul_le_mul' (lowerSemicontinuousAt_iff_le_liminf.1 (hf x)) (lowerSemicontinuousAt_iff_le_liminf.1 (hg x))).trans ENNReal.le_liminf_mul

/-- A mean of what can only jump up is such a thing itself (Fatou). -/
lemma lsc_int [FirstCountableTopology X] [TopologicalSpace Z] [MeasurableSpace Z] [OpensMeasurableSpace Z] {μ : Measure Z} {F : X × Z → ℝ≥0∞} (hF : LowerSemicontinuous F) : LowerSemicontinuous fun x => ∫⁻ z, F (x, z) ∂μ := fun x => by
  refine lowerSemicontinuousAt_iff_le_liminf.2 ?_
  refine le_trans (lintegral_mono fun z => ?_) (lintegral_liminf_le fun x => (hF.comp (g := fun z => (x, z)) (by fun_prop)).measurable)
  exact lowerSemicontinuousAt_iff_le_liminf.1 ((hF.comp (g := fun x => (x, z)) (by fun_prop)) x)

lemma lsc_sub (hG : Continuous G) (hf : UpperSemicontinuous f) : LowerSemicontinuous fun x => G x - f x := fun x a ha => by
  have h1 : a + f x < G x := lt_tsub_iff_right.1 ha
  have at_ : a ≠ ⊤ := (le_self_add.trans_lt h1).ne_top
  have h2 : f x < G x - a := by rw [lt_tsub_iff_right, add_comm]; exact h1
  obtain ⟨b, hb, hb'⟩ := exists_between h2
  rw [lt_tsub_iff_right] at hb'
  filter_upwards [hf x b hb, (hG.continuousAt (x := x)).eventually_const_lt hb'] with y h3 h4
  change a < G y - f y
  rw [lt_tsub_iff_right, add_comm]
  exact ((ENNReal.add_lt_add_iff_right at_).2 h3).trans h4

lemma usc_sub (hG : Continuous G) (Gt : ∀ x, G x ≠ ⊤) (hf : LowerSemicontinuous f) : UpperSemicontinuous fun x => G x - f x := fun x a ha => by
  rcases eq_or_ne (f x) 0 with f0 | f0
  · simp only [f0, tsub_zero] at ha
    filter_upwards [(hG.continuousAt (x := x)).eventually_lt_const ha] with y hy using tsub_le_self.trans_lt hy
  · obtain ⟨b, hb, hb'⟩ : ∃ b < f x, G x < a + b := by
      have a0 : 0 < a := zero_le.trans_lt ha
      by_cases hg : G x < a
      · exact ⟨0, pos_iff_ne_zero.2 f0, by rwa [add_zero]⟩
      · have at_ : a ≠ ⊤ := ne_top_of_le_ne_top (Gt x) (not_lt.1 hg)
        have h1 : G x - a < f x := by
          have h2 : G x < a + f x := by
            by_contra k
            refine absurd ha (not_lt.2 ?_)
            exact ENNReal.le_sub_of_add_le_right (ne_top_of_le_ne_top (Gt x) (le_add_self.trans (not_lt.1 k))) (not_lt.1 k)
          exact ENNReal.sub_lt_of_lt_add (not_lt.1 hg) (by rwa [add_comm])
        obtain ⟨b, h2, h3⟩ := exists_between h1
        exact ⟨b, h3, by rw [add_comm]; exact (ENNReal.sub_lt_iff_lt_right at_ (not_lt.1 hg)).1 h2⟩
    filter_upwards [(hG.continuousAt (x := x)).eventually_lt_const hb', hf x b hb] with y h1 h2
    have bt : b ≠ ⊤ := (hb.trans_le le_top).ne
    refine lt_of_le_of_lt (tsub_le_tsub_left h2.le _) ?_
    by_cases k : b ≤ G y
    · exact (ENNReal.sub_lt_iff_lt_right bt k).2 h1
    · rw [tsub_eq_zero_of_le (not_le.1 k).le]; exact zero_le.trans_lt ha
end Half

section Look
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [TopologicalSpace H] [MeasurableSpace U] [TopologicalSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ}

/-- How far a world is out, as something whose mean is known. -/
noncomputable def wide (w : k → ℝ) : ℝ := 1 + ∑ i, (Real.exp (w i) + Real.exp (-w i))

lemma wide_pos (w : k → ℝ) : 0 < wide w := by unfold wide; positivity

/-- **What is asked of a body with any ways**: chances, keys and fare of a way continuous in it, the best pay continuous in the world, and what a way loses bounded, for all ways at once, by `A · wide`. -/
structure Smooth (B : Body k U O L) (top : (k → ℝ) → ℝ) : Prop where
  p : ∀ o, Continuous fun u => B.p u o
  key : ∀ l o, Continuous fun u => B.key l u o
  fare : Continuous B.fare
  best : Continuous top
  bound : ∃ A : ℝ, 0 ≤ A ∧ ∀ w u, top w - B.pay w u ≤ A * wide w

/-- The topology on records is that of the belief: records are near if covariance and mean are. -/
abbrev ByBelief (M : Mind k H Y) : Prop := Topology.IsInducing fun h => (M.C h, M.mean h)

variable (M) in
/-- What acts with the keys `z` tell. -/
noncomputable def told_by (f : H → ℝ≥0∞) : ℕ → (ℕ → k → ℝ) → (k → ℝ) → H → ℝ≥0∞
  | 0, _, _, h => f h
  | l + 1, z, w, h => ∫⁻ y, nrm Y (z l ⬝ᵥ w) y * told_by f l z w (M.nx h (z l) y)

variable (ind : ByBelief M)
include ind

lemma C_cont : Continuous M.C := continuous_fst.comp ind.continuous
lemma mean_cont : Continuous M.mean := continuous_snd.comp ind.continuous

lemma first : FirstCountableTopology H := by
  have : FirstCountableTopology (Matrix k k ℝ) := inferInstanceAs (FirstCountableTopology (k → k → ℝ))
  exact ind.firstCountableTopology

lemma opens : OpensMeasurableSpace H := ⟨by
  refine MeasurableSpace.generateFrom_le fun s hs => ?_
  obtain ⟨t, ht, rfl⟩ := ind.isOpen_iff.1 hs
  exact (M.mC.prodMk M.mmean) ht.measurableSet⟩

lemma nx_cont (hY : 0 < Y) : Continuous fun p : H × (k → ℝ) × ℝ => M.nx p.1 p.2.1 p.2.2 := by
  have c1 : Continuous fun p : H × (k → ℝ) × ℝ => M.C p.1 := (C_cont ind).comp continuous_fst
  have c2 : Continuous fun p : H × (k → ℝ) × ℝ => M.mean p.1 := (mean_cont ind).comp continuous_fst
  have c3 : Continuous fun p : H × (k → ℝ) × ℝ => Belief.spread (Y ^ 2) (M.C p.1) p.2.1 := by
    unfold Belief.spread
    exact continuous_const.add (Continuous.dotProduct (by fun_prop) (Continuous.matrix_mulVec c1 (by fun_prop)))
  have c4 : Continuous fun p : H × (k → ℝ) × ℝ => Belief.gain (Y ^ 2) (M.C p.1) p.2.1 := by
    unfold Belief.gain
    exact (c3.inv₀ fun p => (Belief.spread_pos (φ := p.2.1) (sq_pos_of_pos hY) (M.pos p.1)).ne').smul (Continuous.matrix_mulVec c1 (by fun_prop))
  refine ind.continuous_iff.2 (Continuous.prodMk ?_ ?_)
  · simp only [M.C_nx, Belief.stepP, Belief.kda]
    refine ((continuous_const.sub (Continuous.matrix_vecMulVec c4 (by fun_prop))).matrix_mul c1).add ?_
    exact Continuous.matrix_vecMulVec c4 continuous_const
  · simp only [M.mean_nx]
    exact c2.add (((by fun_prop : Continuous fun p : H × (k → ℝ) × ℝ => p.2.2).sub (Continuous.dotProduct (by fun_prop) c2)).smul c4)

lemma bel_cont : Continuous fun p : H × (k → ℝ) => M.bel p.1 p.2 := by
  have c1 : Continuous fun p : H × (k → ℝ) => M.C p.1 := (C_cont ind).comp continuous_fst
  have c2 : Continuous fun p : H × (k → ℝ) => M.mean p.1 := (mean_cont ind).comp continuous_fst
  have d := c1.matrix_det
  have c3 : Continuous fun p : H × (k → ℝ) => (M.C p.1)⁻¹ := by
    simp only [Matrix.inv_def, Ring.inverse_eq_inv']
    exact (d.inv₀ fun p => (M.pos p.1).det_pos.ne').smul c1.matrix_adjugate
  have c4 : Continuous fun p : H × (k → ℝ) => p.2 - M.mean p.1 := continuous_snd.sub c2
  unfold Mind.bel Belief.normalVec Belief.energy
  refine ENNReal.continuous_ofReal.comp (Continuous.mul (Continuous.inv₀ (continuous_const.mul d.sqrt) fun p => ?_) (Real.continuous_exp.comp (((c4.dotProduct (c3.matrix_mulVec c4)).neg).div_const 2)))
  exact mul_ne_zero (pow_ne_zero _ (Real.sqrt_pos.2 (by positivity)).ne') (Real.sqrt_pos.2 (M.pos p.1).det_pos).ne'

omit ind in
lemma nrm_cont : Continuous fun p : ℝ × ℝ => nrm Y p.1 p.2 := by unfold nrm Belief.normal; exact ENNReal.continuous_ofReal.comp (by fun_prop)

lemma tell_lsc (hY : 0 < Y) (hk : ∀ l o, Continuous fun u => B.key l u o) {f : H → ℝ≥0∞} (hf : LowerSemicontinuous f) (o l) :
    LowerSemicontinuous fun p : (H × U) × (k → ℝ) => B.tell M (fun _ h => f h) p.1.2 o l p.2 p.1.1 := by
  have i1 := first ind
  have hs : ∀ l, LowerSemicontinuous fun p : (H × (ℕ → k → ℝ)) × (k → ℝ) => (told_by M f l p.1.2 p.2 p.1.1) := fun l => by
    induction l with
    | zero => exact hf.comp (g := fun p : (H × (ℕ → k → ℝ)) × (k → ℝ) => p.1.1) (by fun_prop)
    | succ l ih =>
      refine lsc_int (F := fun q : ((H × (ℕ → k → ℝ)) × (k → ℝ)) × ℝ => nrm Y (q.1.1.2 l ⬝ᵥ q.1.2) q.2 * told_by M f l q.1.1.2 q.1.2 (M.nx q.1.1.1 (q.1.1.2 l) q.2)) (lsc_mul ?_ ?_)
      · refine (nrm_cont.comp (Continuous.prodMk ?_ continuous_snd)).lowerSemicontinuous
        exact Continuous.dotProduct (by fun_prop) (by fun_prop)
      · refine ih.comp (g := fun q : ((H × (ℕ → k → ℝ)) × (k → ℝ)) × ℝ => ((M.nx q.1.1.1 (q.1.1.2 l) q.2, q.1.1.2), q.1.2)) ?_
        exact (((nx_cont ind hY).comp (by fun_prop : Continuous fun q : ((H × (ℕ → k → ℝ)) × (k → ℝ)) × ℝ => (q.1.1.1, q.1.1.2 l, q.2))).prodMk (by fun_prop)).prodMk (by fun_prop)
  have e : ∀ u l w h, B.tell M (fun _ h => f h) u o l w h = told_by M f l (fun l => B.key l u o) w h := fun u l => by
    induction l with
    | zero => exact fun _ _ => rfl
    | succ l ih => intro w h; simp only [Body.tell, told_by, ih]
  simp only [e]
  exact (hs l).comp (g := fun p : (H × U) × (k → ℝ) => ((p.1.1, fun l => B.key l p.1.2 o), p.2)) (((by fun_prop : Continuous fun p : (H × U) × (k → ℝ) => p.1.1).prodMk (continuous_pi fun l => (hk l o).comp (by fun_prop))).prodMk (by fun_prop))

/-- What comes next in the mean can only jump up where what comes can only jump up, in the record and the way together. -/
lemma next_lsc (hY : 0 < Y) (hB : Smooth B top) [FirstCountableTopology U] {f : H → ℝ≥0∞} (hf : LowerSemicontinuous f) : LowerSemicontinuous fun p : H × U => next B M f p.1 p.2 := by
  have i1 := first ind
  unfold next after
  refine lowerSemicontinuous_sum fun o _ => lsc_mul (ENNReal.continuous_ofReal.comp ((hB.p o).comp continuous_snd)).lowerSemicontinuous ?_
  exact lsc_int (F := fun q : (H × U) × (k → ℝ) => M.bel q.1.1 q.2 * B.tell M (fun _ h => f h) q.1.2 o L q.2 q.1.1) (lsc_mul ((bel_cont ind).comp (by fun_prop : Continuous fun q : (H × U) × (k → ℝ) => (q.1.1, q.2))).lowerSemicontinuous (tell_lsc ind hY hB.key hf o L))

variable (M) in
omit ind in
/-- The mean of `wide`: what stands over all losses. -/
noncomputable def far (A : ℝ) (h : H) : ℝ≥0∞ := ∫⁻ w, M.bel h w * ENNReal.ofReal (A * wide w)

lemma far_cont {A : ℝ} (hA : 0 ≤ A) : Continuous (far M A) ∧ ∀ h, far M A h ≠ ⊤ := by
  have e : far M A = fun h => ENNReal.ofReal A * (1 + ∑ i, (ENNReal.ofReal (Real.exp (M.mean h i + M.C h i i / 2)) + ENNReal.ofReal (Real.exp (-M.mean h i + M.C h i i / 2)))) := by
    funext h
    have t1 : ∀ i, ∫⁻ w, M.bel h w * ENNReal.ofReal (Real.exp (w i)) = ENNReal.ofReal (Real.exp (M.mean h i + M.C h i i / 2)) := fun i => by
      have := Lists.tilt_is (M := M) (Pi.single i 1) h
      simpa [Lists.tilt, mean] using this
    have t2 : ∀ i, ∫⁻ w, M.bel h w * ENNReal.ofReal (Real.exp (-w i)) = ENNReal.ofReal (Real.exp (-M.mean h i + M.C h i i / 2)) := fun i => by
      have := Lists.tilt_is (M := M) (-Pi.single i 1) h
      simpa [Lists.tilt, mean, mulVec_neg] using this
    have m1 : ∀ i, Measurable fun w : k → ℝ => ENNReal.ofReal (Real.exp (w i)) := fun i => by fun_prop
    have m2 : ∀ i, Measurable fun w : k → ℝ => ENNReal.ofReal (Real.exp (-w i)) := fun i => by fun_prop
    have b := M.bel_meas h
    have e1 : ∀ w, M.bel h w * ENNReal.ofReal (A * wide w) = ENNReal.ofReal A * (M.bel h w + ∑ i, (M.bel h w * ENNReal.ofReal (Real.exp (w i)) + M.bel h w * ENNReal.ofReal (Real.exp (-w i)))) := fun w => by
      rw [wide, ENNReal.ofReal_mul hA, ENNReal.ofReal_add zero_le_one (by positivity), ENNReal.ofReal_sum_of_nonneg fun i _ => by positivity, ENNReal.ofReal_one]
      rw [mul_left_comm, mul_add, mul_one, mul_sum]
      simp only [ENNReal.ofReal_add (Real.exp_pos _).le (Real.exp_pos _).le, mul_add]
    simp only [far, e1]
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_add_left b, M.bel_one, lintegral_finsetSum (f := fun i (w : k → ℝ) => M.bel h w * ENNReal.ofReal (Real.exp (w i)) + M.bel h w * ENNReal.ofReal (Real.exp (-w i))) _ fun i _ => (b.mul (m1 i)).add (b.mul (m2 i))]
    refine congrArg _ (congrArg _ (Finset.sum_congr rfl fun i _ => ?_))
    rw [← t1, ← t2]; exact lintegral_add_left (b.mul (m1 i)) _
  have c1 := C_cont ind
  have c2 := mean_cont ind
  refine ⟨?_, fun h => ?_⟩
  · rw [e]
    refine (ENNReal.continuous_const_mul ENNReal.ofReal_ne_top).comp ?_
    refine Continuous.add (f := fun _ => (1 : ℝ≥0∞)) continuous_const (continuous_finsetSum _ fun i _ => ?_)
    have a1 : Continuous fun h => M.mean h i := (continuous_apply i).comp c2
    have a2 : Continuous fun h => M.C h i i := c1.matrix_elem i i
    exact (ENNReal.continuous_ofReal.comp (by fun_prop)).add (ENNReal.continuous_ofReal.comp (by fun_prop))
  · rw [e]
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ENNReal.add_ne_top.2 ⟨ENNReal.one_ne_top, ENNReal.sum_ne_top.2 fun i _ => ENNReal.add_ne_top.2 ⟨ENNReal.ofReal_ne_top, ENNReal.ofReal_ne_top⟩⟩)

omit ind [TopologicalSpace H] in
lemma wide_meas (A : ℝ) : Measurable fun w : k → ℝ => ENNReal.ofReal (A * wide w) := by unfold wide; fun_prop

omit ind [TopologicalSpace H] in
lemma far_mean (A : ℝ) : far M A = mean M fun w _ => ENNReal.ofReal (A * wide w) := rfl

omit ind in
/-- In the mean it stays the same whatever is told. -/
lemma far_next (hY : 0 < Y) (A : ℝ) (h : H) (u : U) : next B M (far M A) h u = far M A h := by
  rw [far_mean, next_mean B M hY ((wide_meas A).comp measurable_fst), after]
  simp only [tell_world hY]
  rw [← sum_mul, chances, one_mul]; rfl

omit ind in
lemma far_meas (A : ℝ) : Measurable (far M A) := by
  rw [far_mean]; exact mean_meas M ((wide_meas A).comp measurable_fst)

/-- What comes next in the mean can only jump down where what comes can only jump down, if that stands under `far`. -/
lemma next_usc (hY : 0 < Y) (hB : Smooth B top) [FirstCountableTopology U] {f : H → ℝ≥0∞} (hf : UpperSemicontinuous f) {c : ℝ≥0∞} (hc : c ≠ ⊤) {A : ℝ} (hA : 0 ≤ A) (le : ∀ h, f h ≤ c * far M A h) : UpperSemicontinuous fun p : H × U => next B M f p.1 p.2 := by
  have i1 := opens ind
  obtain ⟨fc, ft⟩ := far_cont ind hA
  have gc : Continuous fun h => c * far M A h := (ENNReal.continuous_const_mul hc).comp fc
  have fin : ∀ h, c * far M A h ≠ ⊤ := fun h => ENNReal.mul_ne_top hc (ft h)
  have fm : Measurable f := hf.measurable
  have e : ∀ h u, next B M f h u = c * far M A h - next B M (fun h => c * far M A h - f h) h u := fun h u => by
    have h1 : next B M f h u + next B M (fun h => c * far M A h - f h) h u = c * far M A h := by
      rw [← next_add B M fm, ← far_next (B := B) hY A h u, ← next_mul B M hc]
      exact congrArg (fun F => next B M F h u) (funext fun h => add_tsub_cancel_of_le (le h))
    exact ENNReal.eq_sub_of_add_eq (ne_top_of_le_ne_top (fin h) (h1 ▸ le_add_self)) h1
  simp only [e]
  exact usc_sub (gc.comp continuous_fst) (fun p => fin p.1) (next_lsc ind hY hB (lsc_sub gc hf))

omit ind in
lemma pay_cont (hB : Smooth B top) : Continuous fun p : (k → ℝ) × U => top p.1 - B.pay p.1 p.2 := by
  have hk : Continuous B.keys := by
    unfold Body.keys
    refine continuous_finsetSum _ fun o _ => Continuous.smul (hB.p o) ?_
    exact continuous_finsetSum (s := range L) (f := fun l u => B.key l u o) fun l _ => hB.key l o
  exact (hB.best.comp continuous_fst).sub (Continuous.sub (Continuous.dotProduct (hk.comp continuous_snd) continuous_fst) (hB.fare.comp continuous_snd))

/-- What is a mean of something continuous in the world and the way can only jump up. -/
lemma mean_lsc [FirstCountableTopology U] {φ : (k → ℝ) → U → ℝ≥0∞} (hφ : LowerSemicontinuous fun q : (k → ℝ) × U => φ q.1 q.2) : LowerSemicontinuous fun p : H × U => ∫⁻ w, M.bel p.1 w * φ w p.2 := by
  have i1 := first ind
  have b : Continuous fun q : (H × U) × (k → ℝ) => M.bel q.1.1 q.2 := Continuous.comp (g := fun p : H × (k → ℝ) => M.bel p.1 p.2) (f := fun q : (H × U) × (k → ℝ) => (q.1.1, q.2)) (bel_cont ind) (by fun_prop)
  have c : LowerSemicontinuous fun q : (H × U) × (k → ℝ) => φ q.2 q.1.2 := hφ.comp (g := fun q : (H × U) × (k → ℝ) => (q.2, q.1.2)) (by fun_prop)
  exact lsc_int (F := fun q : (H × U) × (k → ℝ) => M.bel q.1.1 q.2 * φ q.2 q.1.2) (lsc_mul b.lowerSemicontinuous c)

omit ind [TopologicalSpace H] in
lemma lacks_far {A : ℝ} (hb : ∀ w u, top w - B.pay w u ≤ A * wide w) (h : H) (u : U) : lacks B M top h u ≤ far M A h :=
  lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (hb w u)) _

omit ind in
lemma lacks_split (hB : Smooth B top) {A : ℝ} (hb : ∀ w u, top w - B.pay w u ≤ A * wide w) (h : H) (u : U) :
    lacks B M top h u + ∫⁻ w, M.bel h w * (ENNReal.ofReal (A * wide w) - ENNReal.ofReal (top w - B.pay w u)) = far M A h := by
  rw [lacks, ← lintegral_add_left (f := fun w => M.bel h w * ENNReal.ofReal (top w - B.pay w u)) ((M.bel_meas h).mul (loss_meas hB.best.measurable u))]
  exact lintegral_congr fun w => by rw [← mul_add, add_tsub_cancel_of_le (ENNReal.ofReal_le_ofReal (hb w u))]

/-- What a way loses is continuous in the record and the way together. -/
lemma lacks_cont (hB : Smooth B top) [FirstCountableTopology U] {A : ℝ} (hA : 0 ≤ A) (hb : ∀ w u, top w - B.pay w u ≤ A * wide w) : Continuous fun p : H × U => lacks B M top p.1 p.2 := by
  obtain ⟨fc, ft⟩ := far_cont ind hA
  have c1 := ENNReal.continuous_ofReal.comp (pay_cont hB)
  have c2 : Continuous fun q : (k → ℝ) × U => A * wide q.1 := by unfold wide; fun_prop
  have l2 := mean_lsc (M := M) ind (φ := fun w u => ENNReal.ofReal (A * wide w) - ENNReal.ofReal (top w - B.pay w u)) (lsc_sub (ENNReal.continuous_ofReal.comp c2) c1.upperSemicontinuous)
  have e : (fun p : H × U => lacks B M top p.1 p.2) = fun p => far M A p.1 - ∫⁻ w, M.bel p.1 w * (ENNReal.ofReal (A * wide w) - ENNReal.ofReal (top w - B.pay w p.2)) := funext fun p =>
    ENNReal.eq_sub_of_add_eq (ne_top_of_le_ne_top (ft p.1) (lacks_split hB hb p.1 p.2 ▸ le_add_self)) (lacks_split hB hb p.1 p.2)
  refine continuous_iff_lower_upperSemicontinuous.2 ⟨mean_lsc ind (φ := fun w u => ENNReal.ofReal (top w - B.pay w u)) c1.lowerSemicontinuous, ?_⟩
  rw [e]
  exact usc_sub (fc.comp continuous_fst) (fun p => ft p.1) l2

/-! ### All that is used can be measured, whatever the ways -/

omit ind [MeasurableSpace H] [MeasurableSpace U] in
lemma usc_inf {f : H → U → ℝ≥0∞} (hf : UpperSemicontinuous fun p : H × U => f p.1 p.2) : UpperSemicontinuous fun h => ⨅ u, f h u :=
  upperSemicontinuous_iInf fun u => hf.comp (g := fun h : H => (h, u)) (by fun_prop)

omit ind [MeasurableSpace H] in
lemma usc_mul {f : H → ℝ≥0∞} (hf : UpperSemicontinuous f) (n : ℕ) : UpperSemicontinuous fun h => (n : ℝ≥0∞) * f h :=
  (ENNReal.continuous_const_mul (ENNReal.natCast_ne_top n)).comp_upperSemicontinuous hf fun _ _ h => mul_le_mul_right h _

section Bounded
variable [FirstCountableTopology U] [Nonempty U] {A : ℝ}

lemma cert_usc (hB : Smooth B top) (hA : 0 ≤ A) (hb : ∀ w u, top w - B.pay w u ≤ A * wide w) : UpperSemicontinuous (cert B M top) ∧ ∀ h, cert B M top h ≤ far M A h :=
  ⟨usc_inf (lacks_cont ind hB hA hb).upperSemicontinuous, fun h => (iInf_le _ (Classical.arbitrary U)).trans (lacks_far hb h _)⟩

lemma now_usc (hY : 0 < Y) (hB : Smooth B top) (hA : 0 ≤ A) (hb : ∀ w u, top w - B.pay w u ≤ A * wide w) {f : H → ℝ≥0∞} (hf : UpperSemicontinuous f) {c : ℝ≥0∞} (hc : c ≠ ⊤) (le : ∀ h, f h ≤ c * far M A h) :
    UpperSemicontinuous fun p : H × U => lacks B M top p.1 p.2 + next B M f p.1 p.2 :=
  (lacks_cont ind hB hA hb).upperSemicontinuous.add (next_usc ind hY hB hf hc hA le)

lemma ahead_usc (hY : 0 < Y) (hB : Smooth B top) (hA : 0 ≤ A) (hb : ∀ w u, top w - B.pay w u ≤ A * wide w) (X : ℕ) (d) : UpperSemicontinuous (ahead B M top d X) ∧ ∀ h, ahead B M top d X h ≤ (d + X : ℕ) * far M A h := by
  induction d with
  | zero =>
    refine ⟨usc_mul (cert_usc ind hB hA hb).1 X, fun h => ?_⟩
    rw [zero_add]; exact mul_le_mul_right ((cert_usc ind hB hA hb).2 h) _
  | succ d ih =>
    refine ⟨usc_inf (now_usc ind hY hB hA hb ih.1 (ENNReal.natCast_ne_top _) ih.2), fun h => (iInf_le _ (Classical.arbitrary U)).trans ?_⟩
    refine (add_le_add (lacks_far hb h _) (next_mono B M ih.2 h _)).trans_eq ?_
    rw [next_mul B M (ENNReal.natCast_ne_top _), far_next hY]; push_cast; ring

lemma often_usc (hY : 0 < Y) (hB : Smooth B top) (hA : 0 ≤ A) (hb : ∀ w u, top w - B.pay w u ≤ A * wide w) (d) : ∀ m, UpperSemicontinuous (often B M top (plain B M top) d m) ∧ ∀ h, often B M top (plain B M top) d m h ≤ (m + 1 : ℕ) * far M A h := by
  have c := cert_usc ind hB hA hb
  induction d with
  | zero => exact fun m => ⟨usc_mul c.1 _, fun h => mul_le_mul_right (c.2 h) _⟩
  | succ d ih =>
    refine fun m => ⟨(usc_mul c.1 _).inf (usc_inf (now_usc ind hY hB hA hb (ih (m + 1)).1 (ENNReal.natCast_ne_top _) (ih (m + 1)).2)), fun h => ?_⟩
    exact (once_plain _ m h).trans (mul_le_mul_right (c.2 h) _)

/-- The solution can only jump down with the belief, for any ways: so it can be measured. -/
lemma own_usc (hY : 0 < Y) (hB : Smooth B top) (hA : 0 ≤ A) (hb : ∀ w u, top w - B.pay w u ≤ A * wide w) (m) : UpperSemicontinuous (own B M top m) :=
  upperSemicontinuous_iInf fun d => (often_usc ind hY hB hA hb d m).1
end Bounded

/-! ### An agent there is, with the least slack -/

omit ind [TopologicalSpace H] [MeasurableSpace U] [MeasurableSpace H] in
lemma inf_dense [TopologicalSpace.SeparableSpace U] [Nonempty U] {f : U → ℝ≥0∞} (hf : UpperSemicontinuous f) : ⨅ n, f (TopologicalSpace.denseSeq U n) = ⨅ u, f u := by
  refine le_antisymm (le_iInf fun u => le_of_forall_gt fun b hb => ?_) (le_iInf fun n => iInf_le _ _)
  obtain ⟨n, hn⟩ := (TopologicalSpace.denseRange_denseSeq U).exists_mem_open (hf.isOpen_preimage b) ⟨u, hb⟩
  exact (iInf_le _ n).trans_lt hn

/-- **A chooser that can be, for any critic that only jumps down and is nought where nothing is lost**: the first way of a dense list that does within the slack. The list needs a way that loses nothing in any world, if there is one such; `flawless` gives it for compact ways. -/
theorem chooser [FirstCountableTopology U] [TopologicalSpace.SeparableSpace U] [Nonempty U] (hY : 0 < Y) (hB : Smooth B top) {W : ℕ → H → ℝ≥0∞} (hW : ∀ m, UpperSemicontinuous (W m)) (hl : ∀ m, ∃ c : ℕ, ∀ h, W m h ≤ c * cert B M top h)
    (h0 : ∃ u, ∀ h, cert B M top h = 0 → lacks B M top h u = 0) {e g : ℝ≥0} (eg : 0 < e + g) : ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Takes B M top W e g act := by
  classical
  have i1 := opens ind
  obtain ⟨A, hA, hb⟩ := hB.bound
  obtain ⟨u₀, hu₀⟩ := h0
  choose c hc using hl
  have ct := cert_usc ind hB hA hb
  have ft := (far_cont ind hA).2
  have nu : ∀ m, UpperSemicontinuous fun p : H × U => now B M top W m p.1 p.2 := fun m =>
    now_usc ind hY hB hA hb (hW (m + 1)) (ENNReal.natCast_ne_top (c (m + 1))) fun h => (hc _ h).trans (mul_le_mul_right (ct.2 h) _)
  have ml : ∀ m u, Measurable fun h => now B M top W m h u := fun m u => ((nu m).comp (g := fun h : H => (h, u)) (by fun_prop)).measurable
  have mr : ∀ m, Measurable fun h => (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * (⨅ u, now B M top W m h u) + g * cert B M top h := fun m =>
    ((usc_inf (nu m)).measurable.const_mul _).add (ct.1.measurable.const_mul _)
  let b : ℕ → U := fun n => Nat.casesOn n u₀ (TopologicalSpace.denseSeq U)
  have ex : ∀ m h, ∃ i, now B M top W m h (b i) ≤ (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * (⨅ u, now B M top W m h u) + g * cert B M top h := fun m h => by
    have nx : ∀ u, next B M (W (m + 1)) h u ≤ c (m + 1) * cert B M top h := fun u =>
      (next_mono B M (hc (m + 1)) h u).trans ((next_mul B M (ENNReal.natCast_ne_top _) h u).trans_le (mul_le_mul_right (cert_next hY hB.best.measurable h u) _))
    by_cases k : cert B M top h = 0
    · refine ⟨0, ?_⟩
      have := nx u₀
      rw [k, mul_zero] at this
      have z : now B M top W m h u₀ = 0 := by rw [now, hu₀ h k, nonpos_iff_eq_zero.1 this, add_zero]
      exact z.trans_le zero_le
    · set I := ⨅ u, now B M top W m h u with hI
      have I1 : cert B M top h ≤ I := iInf_mono fun u => le_self_add
      have I2 : I ≠ ⊤ := ne_top_of_le_ne_top (ENNReal.add_ne_top.2 ⟨ft h, ENNReal.mul_ne_top (ENNReal.natCast_ne_top (c (m + 1))) (ft h)⟩)
        ((iInf_le _ u₀).trans (add_le_add (lacks_far hb h u₀) ((nx u₀).trans (mul_le_mul_right (ct.2 h) _))))
      have I3 : I < (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * I + g * cert B M top h := by
        rw [add_mul, one_mul, add_assoc]
        refine ENNReal.lt_add_right I2 fun z => ?_
        rw [add_eq_zero, mul_eq_zero, mul_eq_zero, mul_eq_zero] at z
        have e0 : e = 0 := by
          rcases z.1 with (z | z) | z
          · exact_mod_cast z
          · exact absurd z (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _))
          · exact absurd (nonpos_iff_eq_zero.1 (I1.trans_eq z)) k
        have g0 : g = 0 := by
          rcases z.2 with z | z
          · exact_mod_cast z
          · exact absurd z k
        rw [e0, g0, add_zero] at eg; exact eg.false
      have hd : ⨅ n, now B M top W m h (TopologicalSpace.denseSeq U n) = I := inf_dense ((nu m).comp (g := fun u : U => (h, u)) (by fun_prop))
      obtain ⟨n, hn⟩ := iInf_lt_iff.1 (hd.trans_lt I3)
      exact ⟨n + 1, hn.le⟩
  exact ⟨fun m h => b (Nat.find (ex m h)), fun m => measurable_from_nat.comp (measurable_find (ex m) fun i => measurableSet_le (ml m _) (mr m)), fun m h => Nat.find_spec (ex m h)⟩

/-! ### Ways without a hole: least ways, and a solution that is continuous in the belief -/

omit ind [MeasurableSpace H] [MeasurableSpace U] in
lemma lsc_inf [CompactSpace U] {f : H → U → ℝ≥0∞} (hf : LowerSemicontinuous fun p : H × U => f p.1 p.2) : LowerSemicontinuous fun h => ⨅ u, f h u := fun x a ha => by
  obtain ⟨b, h1, h2⟩ := exists_between ha
  have := isCompact_univ.eventually_forall_of_forall_eventually (x₀ := x) (K := (Set.univ : Set U)) (P := fun h u => b < f h u) fun u _ => hf (x, u) b (h2.trans_le (iInf_le _ u))
  filter_upwards [this] with y hy using h1.trans_le (le_iInf fun u => (hy u trivial).le)

omit ind [MeasurableSpace U] [MeasurableSpace H] [TopologicalSpace H] in
lemma least_there [CompactSpace U] [Nonempty U] {f : U → ℝ≥0∞} (hf : LowerSemicontinuous f) : ∃ u, f u = ⨅ u, f u := by
  obtain ⟨u, -, hu⟩ := (hf.lowerSemicontinuousOn Set.univ).exists_isMinOn Set.univ_nonempty isCompact_univ
  exact ⟨u, le_antisymm (le_iInf fun v => hu (Set.mem_univ v)) (iInf_le _ _)⟩

/-- If nothing need be lost at one record, one way loses nothing in any world. -/
lemma flawless [FirstCountableTopology U] [CompactSpace U] [Nonempty U] (hB : Smooth B top) : ∃ u, ∀ h, cert B M top h = 0 → lacks B M top h u = 0 := by
  by_cases k : ∃ h, cert B M top h = 0
  · obtain ⟨h, hh⟩ := k
    obtain ⟨A, hA, hb⟩ := hB.bound
    obtain ⟨u, hu⟩ := least_there (((lacks_cont (M := M) ind hB hA hb).lowerSemicontinuous).comp (g := fun u : U => (h, u)) (by fun_prop))
    refine ⟨u, fun h' _ => ?_⟩
    have h1 : lacks B M top h u = 0 := hu.trans hh
    have m1 := loss_meas (B := B) hB.best.measurable u
    replace h1 := (lintegral_eq_zero_iff (f := fun w => M.bel h w * ENNReal.ofReal (top w - B.pay w u)) ((M.bel_meas h).mul m1)).1 h1
    refine (lintegral_eq_zero_iff (f := fun w => M.bel h' w * ENNReal.ofReal (top w - B.pay w u)) ((M.bel_meas h').mul m1)).2 ?_
    filter_upwards [h1] with w hw
    have : M.bel h w ≠ 0 := by
      have := (M.pos h).det_pos
      unfold Mind.bel Belief.normalVec
      rw [Ne, ENNReal.ofReal_eq_zero, not_le]; positivity
    exact mul_eq_zero_of_right _ ((mul_eq_zero.1 hw).resolve_left this)
  · exact ⟨Classical.arbitrary U, fun h hh => absurd ⟨h, hh⟩ k⟩

section Compact
variable [FirstCountableTopology U] [CompactSpace U] [Nonempty U]

lemma cert_lsc (hB : Smooth B top) : LowerSemicontinuous (cert B M top) := by
  obtain ⟨A, hA, hb⟩ := hB.bound
  exact lsc_inf (lacks_cont ind hB hA hb).lowerSemicontinuous

lemma now_lsc (hY : 0 < Y) (hB : Smooth B top) {f : H → ℝ≥0∞} (hf : LowerSemicontinuous f) : LowerSemicontinuous fun p : H × U => lacks B M top p.1 p.2 + next B M f p.1 p.2 := by
  obtain ⟨A, hA, hb⟩ := hB.bound
  exact (lacks_cont ind hB hA hb).lowerSemicontinuous.add (next_lsc ind hY hB hf)

omit ind [MeasurableSpace H] [MeasurableSpace U] [FirstCountableTopology U] [CompactSpace U] [Nonempty U] in
lemma lsc_times {f : H → ℝ≥0∞} (hf : LowerSemicontinuous f) (n : ℕ) : LowerSemicontinuous fun h => (n : ℝ≥0∞) * f h :=
  (ENNReal.continuous_const_mul (ENNReal.natCast_ne_top n)).comp_lowerSemicontinuous hf fun _ _ h => mul_le_mul_right h _

lemma ahead_lsc (hY : 0 < Y) (hB : Smooth B top) (X : ℕ) (d) : LowerSemicontinuous (ahead B M top d X) := by
  induction d with
  | zero => exact lsc_times (cert_lsc ind hB) X
  | succ d ih => exact lsc_inf (now_lsc ind hY hB ih)

lemma often_lsc (hY : 0 < Y) (hB : Smooth B top) (d) : ∀ m, LowerSemicontinuous (often B M top (plain B M top) d m) := by
  induction d with
  | zero => exact fun m => lsc_times (cert_lsc ind hB) _
  | succ d ih => exact fun m => (lsc_times (cert_lsc ind hB) _).inf (lsc_inf (now_lsc ind hY hB (ih (m + 1))))

/-- **The solution is continuous in the belief.** -/
theorem own_cont (hY : 0 < Y) (hB : Smooth B top) (m) : Continuous (own B M top m) := by
  obtain ⟨A, hA, hb⟩ := hB.bound
  refine continuous_iff_lower_upperSemicontinuous.2 ⟨fun h a ha => ?_, own_usc ind hY hB hA hb m⟩
  have at_ : a ≠ ⊤ := (ha.trans_le le_top).ne
  have t : Tendsto (fun D => close m D * a) atTop (𝓝 (1 * a)) := ENNReal.Tendsto.mul_const (close_ends m) (Or.inr at_)
  rw [one_mul] at t
  obtain ⟨D, hD⟩ := (t.eventually_lt_const ha).exists
  filter_upwards [often_lsc ind hY hB (m + 1 + 2 * D) m h _ (hD.trans_le (iInf_le _ _))] with y hy
  exact lt_of_mul_lt_mul_left' (hy.trans_le (plain_own hY hB.best.measurable D m y))

/-- And so is what the best agent loses in `d` more episodes. -/
theorem ahead_cont (hY : 0 < Y) (hB : Smooth B top) (X d : ℕ) : Continuous (ahead B M top d X) := by
  obtain ⟨A, hA, hb⟩ := hB.bound
  exact continuous_iff_lower_upperSemicontinuous.2 ⟨ahead_lsc ind hY hB X d, (ahead_usc ind hY hB hA hb X d).1⟩

/-- **A least way is there** at each record. -/
theorem least_way (hY : 0 < Y) (hB : Smooth B top) (m) (h : H) : ∃ u, now B M top (own B M top) m h u = ⨅ u, now B M top (own B M top) m h u :=
  least_there ((now_lsc ind hY hB (own_cont ind hY hB (m + 1)).lowerSemicontinuous).comp (g := fun u : U => (h, u)) (by fun_prop))
end Compact
end Look

/-! ### All of it, for a body with any ways -/

section All
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [TopologicalSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ}

/-- **Any ways**: a compact set of them, chances, keys and fares continuous. The equation has a solution and only one; for every slack there is an agent that goes by it within the slack; and every such agent is near every agent, told its length or not. -/
theorem any_ways [SecondCountableTopology U] [CompactSpace U] [Nonempty U] (M : Mind k H Y) (hY : 0 < Y) (hB : Smooth B top) :
    ∃ W, Own B M top W ∧ (∀ W', Own B M top W' → W' = W) ∧ (∀ m, Measurable (W m)) ∧
      (∀ m h, ∃ u, now B M top W m h u = ⨅ u, now B M top W m h u) ∧
      (∀ e g : ℝ≥0, 0 < e + g → ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Takes B M top W e g act) ∧
      ∀ (e g s : ℝ≥0) (act : ℕ → H → U), 0 < s → g + s ≤ 1 → (∀ m, Measurable (act m)) → Takes B M top W e g act → ∀ N : ℕ, 0 < N → ∀ σ' : ℕ → H → U, (∀ n, Measurable (σ' n)) → ∀ h,
        ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 9 * (ENNReal.ofReal (Real.exp (2 + 3 * e : ℝ≥0)) * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  let _ : TopologicalSpace H := TopologicalSpace.induced (fun h => (M.C h, M.mean h)) inferInstance
  have ind : ByBelief M := ⟨rfl⟩
  have i1 := opens ind
  have ht := hB.best.measurable
  obtain ⟨A, hA, hb⟩ := hB.bound
  have ct := cert_usc ind hB hA hb
  refine ⟨own B M top, own_own hY ht, fun W' h => own_only hY ht h, fun m => (own_usc ind hY hB hA hb m).measurable, least_way ind hY hB,
    fun e g eg => chooser ind hY hB (own_usc ind hY hB hA hb) (fun m => ⟨m + 1, fun h => iInf_le _ 0⟩) (flawless ind hB) eg, fun e g s act s0 h1 ha hf N hN σ' hσ' h => ?_⟩
  refine (near_any_ways (a := 0) (b := 0) (V := own B M top) hY ht ct.1.measurable (fun h => ne_top_of_le_ne_top ((far_cont ind hA).2 h) (ct.2 h)) (fun d => (ahead_usc ind hY hB hA hb 0 d).1.measurable)
    (fun m h => le_self_add) (fun m h => le_self_add) s0 (by simpa using h1) ha hf hN hσ' h).trans_eq ?_
  rw [show (2 + 3 * e : ℝ≥0) = 2 + e + 2 * e by ring]; push_cast; ring

/-- The same for the plan with an end, at a third of the factor: `X m`, what the best agent loses in `m + 1` more episodes. -/
theorem any_ways_best [SecondCountableTopology U] [CompactSpace U] [Nonempty U] (M : Mind k H Y) (hY : 0 < Y) (hB : Smooth B top) :
    (∀ e g : ℝ≥0, 0 < e + g → ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Takes B M top (fun m => ahead B M top (m + 1) 0) e g act) ∧
      ∀ (e g s : ℝ≥0) (act : ℕ → H → U), 0 < s → g + s ≤ 1 → (∀ m, Measurable (act m)) → Takes B M top (fun m => ahead B M top (m + 1) 0) e g act → ∀ N : ℕ, 0 < N → ∀ σ' : ℕ → H → U, (∀ n, Measurable (σ' n)) → ∀ h,
        ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 3 * (ENNReal.ofReal (Real.exp (2 + 3 * e : ℝ≥0)) * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  let _ : TopologicalSpace H := TopologicalSpace.induced (fun h => (M.C h, M.mean h)) inferInstance
  have ind : ByBelief M := ⟨rfl⟩
  have i1 := opens ind
  have ht := hB.best.measurable
  obtain ⟨A, hA, hb⟩ := hB.bound
  have ct := cert_usc ind hB hA hb
  have au : ∀ d, UpperSemicontinuous (ahead B M top d 0) := fun d => by simpa using (ahead_usc ind hY hB hA hb 0 d).1
  refine ⟨fun e g eg => chooser ind hY hB (fun m => au (m + 1)) (fun m => ⟨m + 1, ahead_plain hY ht 0 (m + 1) m le_rfl⟩) (flawless ind hB) eg, fun e g s act s0 h1 ha hf N hN σ' hσ' h => ?_⟩
  refine (best_near hY ht (fun h => ne_top_of_le_ne_top ((far_cont ind hA).2 h) (ct.2 h)) (fun d => (au d).measurable) s0 h1 ha hf hN hσ' h).trans_eq ?_
  rw [show (2 + 3 * e : ℝ≥0) = 2 + e + 2 * e by ring]; push_cast; ring

/-! ### The best pay as the most of the ways' pays -/

/-- What the best way of a world pays. -/
noncomputable def most (B : Body k U O L) (w : k → ℝ) : ℝ := ⨆ u, B.pay w u

/-- Keys and fares, in the mean of an episode, bounded by `K`. -/
def Within (B : Body k U O L) (K : ℝ) : Prop := (∀ u i, |B.keys u i| ≤ K) ∧ ∀ u, |B.fare u| ≤ K

omit [TopologicalSpace U] in
lemma Within.move {K : ℝ} (hK : Within B K) (w δ : k → ℝ) (u : U) : |B.pay (w + δ) u - B.pay w u| ≤ K * ∑ i, |δ i| := by
  rw [show B.pay (w + δ) u - B.pay w u = B.keys u ⬝ᵥ δ by unfold Body.pay; rw [dotProduct_add]; ring, dotProduct, mul_sum]
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => by rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hK.1 u i) (abs_nonneg _))

omit [TopologicalSpace U] in
lemma Within.size {K : ℝ} (hK : Within B K) (w : k → ℝ) (u : U) : |B.pay w u| ≤ K * (1 + ∑ i, |w i|) := by
  have h1 := hK.move 0 w u
  have h2 : B.pay 0 u = -B.fare u := by simp [Body.pay]
  rw [zero_add, h2] at h1
  have := hK.2 u
  rw [abs_le] at *; constructor <;> linarith [h1.1, h1.2]

omit [TopologicalSpace U] in
lemma Within.above {K : ℝ} (hK : Within B K) (w : k → ℝ) : BddAbove (Set.range (B.pay w)) := ⟨_, fun _ ⟨u, hu⟩ => hu ▸ (le_abs_self _).trans (hK.size w u)⟩

omit [TopologicalSpace U] in
/-- The best pay moves no faster than the pays. -/
lemma Within.best [Nonempty U] {K : ℝ} (hK : Within B K) (w δ : k → ℝ) : most B (w + δ) - most B w ≤ K * ∑ i, |δ i| := by
  rw [sub_le_iff_le_add]
  refine ciSup_le fun u => ?_
  have : B.pay w u ≤ most B w := le_ciSup (hK.above w) u
  linarith [(abs_le.1 (hK.move w δ u)).2]

/-- **Bounded and continuous is enough.** -/
theorem smooth [Nonempty U] {K : ℝ} (hK : Within B K) (hp : ∀ o, Continuous fun u => B.p u o) (hk : ∀ l o, Continuous fun u => B.key l u o) (hf : Continuous B.fare) : Smooth B (most B) := by
  have K0 : 0 ≤ K := (abs_nonneg _).trans (hK.2 (Classical.arbitrary U))
  refine ⟨hp, hk, hf, ?_, 2 * K, by positivity, fun w u => ?_⟩
  · refine (LipschitzWith.of_le_add_mul (⟨K * Fintype.card k, by positivity⟩ : ℝ≥0) fun x y => ?_).continuous
    have h1 := hK.best y (x - y)
    rw [add_sub_cancel] at h1
    have h2 : ∑ i, |(x - y) i| ≤ Fintype.card k * dist x y := by
      rw [← nsmul_eq_mul]
      exact sum_le_card_nsmul _ _ _ fun i _ => dist_le_pi_dist x y i
    have := mul_le_mul_of_nonneg_left h2 K0
    change _ ≤ _ + K * Fintype.card k * _
    linarith
  · have h1 : most B w ≤ K * (1 + ∑ i, |w i|) := ciSup_le fun u => (le_abs_self _).trans (hK.size w u)
    have h2 := (abs_le.1 (hK.size w u)).1
    have h3 : 1 + ∑ i, |w i| ≤ wide w := add_le_add le_rfl (sum_le_sum fun i _ => abs_le.2 ⟨by linarith [Real.add_one_le_exp (-w i), Real.exp_pos (w i)], by linarith [Real.add_one_le_exp (w i), Real.exp_pos (-w i)]⟩)
    have := mul_le_mul_of_nonneg_left h3 K0
    linarith

omit [TopologicalSpace U] in
/-- How fast what the best agent loses changes with the mean, in such a body: `2 K |δ|` for each episode. -/
theorem best_lipschitz [Nonempty U] (hY : 0 < Y) {K : ℝ} (hK : Within B K) (n) {δ : k → ℝ} {h h' : H} (s : Apart M δ h h') :
    ahead B M (most B) n 0 h' ≤ n * ENNReal.ofReal (2 * K * ∑ i, |δ i|) + ahead B M (most B) n 0 h :=
  best_slowly hY (fun w u => by linarith [hK.best w δ, (abs_le.1 (hK.move w δ u)).1]) n s

/-- With compact ways a bound is there. -/
lemma within [CompactSpace U] [Nonempty U] (hp : ∀ o, Continuous fun u => B.p u o) (hk : ∀ l o, Continuous fun u => B.key l u o) (hf : Continuous B.fare) : ∃ K, Within B K := by
  have ck : Continuous B.keys := by
    unfold Body.keys
    refine continuous_finsetSum _ fun o _ => Continuous.smul (hp o) ?_
    exact continuous_finsetSum (s := range L) (f := fun l u => B.key l u o) fun l _ => hk l o
  obtain ⟨a, ha⟩ := (isCompact_range (hf.abs)).bddAbove
  obtain ⟨b, hb⟩ := (isCompact_range (ck.norm)).bddAbove
  exact ⟨max a b, fun u i => ((norm_le_pi_norm (B.keys u) i).trans (hb ⟨u, rfl⟩)).trans (le_max_right _ _), fun u => (ha ⟨u, rfl⟩).trans (le_max_left _ _)⟩
end All

/-! ### How little the best agent can lose, whatever the ways -/

section Power
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ}
open AnyBody (wid wid_sq wid_nn wid_meas sums least_told least_told_pos told_own told_psd goes_C goes_wid next_met by_number)

variable (B M) in
/-- `n` episodes by one way, and then `f`. -/
noncomputable def held (u : U) (f : H → ℝ≥0∞) : ℕ → H → ℝ≥0∞
  | 0 => f
  | n + 1 => fun h => next B M (held u f n) h u

variable {f g : H → ℝ≥0∞}

lemma held_in (u : U) (n) : held B M u f (n + 1) = held B M u (fun h => next B M f h u) n := by
  induction n with
  | zero => rfl
  | succ n ih => funext h; rw [held, ih]; rfl

lemma held_mono (le : ∀ h, f h ≤ g h) (u : U) (n) : ∀ h, held B M u f n h ≤ held B M u g n h := by
  induction n with
  | zero => exact le
  | succ n ih => exact fun h => next_mono B M ih h u

lemma held_meas (hf : Measurable f) (u : U) (n) : Measurable (held B M u f n) := by
  induction n with
  | zero => exact hf
  | succ n ih => exact next_meas B M ih u

lemma held_add (hf : Measurable f) (u : U) (n) : ∀ h, held B M u (fun h => f h + g h) n h = held B M u f n h + held B M u g n h := by
  induction n with
  | zero => exact fun _ => rfl
  | succ n ih => intro h; simp only [held]; rw [funext ih, next_add B M (held_meas hf u n)]

lemma held_mul {c : ℝ≥0∞} (hc : c ≠ ⊤) (u : U) (n) : ∀ h, held B M u (fun h => c * f h) n h = c * held B M u f n h := by
  induction n with
  | zero => exact fun _ => rfl
  | succ n ih => intro h; simp only [held]; rw [funext ih, next_mul B M hc]

/-- What no telling makes more in the mean. -/
def Shrinks (B : Body k U O L) (M : Mind k H Y) (f : H → ℝ≥0∞) : Prop := Measurable f ∧ ∀ h u, next B M f h u ≤ f h

lemma Shrinks.held (hf : Shrinks B M f) (u : U) (n) : ∀ h, held B M u f n h ≤ f h := by
  induction n with
  | zero => exact fun _ => le_rfl
  | succ n ih => exact fun h => (next_mono B M ih h u).trans (hf.2 h u)

lemma Shrinks.add (hf : Shrinks B M f) (hg : Shrinks B M g) : Shrinks B M fun h => f h + g h :=
  ⟨hf.1.add hg.1, fun h u => (next_add B M hf.1 h u).trans_le (add_le_add (hf.2 h u) (hg.2 h u))⟩

lemma shrinks_const (hY : 0 < Y) (c : ℝ≥0∞) : Shrinks B M fun _ => c := ⟨measurable_const, fun h u => (next_const B M hY c h u).le⟩

lemma Shrinks.mul (hf : Shrinks B M f) {c : ℝ≥0∞} (hc : c ≠ ⊤) : Shrinks B M fun h => c * f h :=
  ⟨hf.1.const_mul _, fun h u => (next_mul B M hc h u).trans_le (mul_le_mul_right (hf.2 h u) _)⟩

lemma shrinks_sum (hY : 0 < Y) {F : U → H → ℝ≥0∞} (hF : ∀ u, Shrinks B M (F u)) (l : List U) : Shrinks B M fun h => (l.map fun u => F u h).sum := by
  induction l with
  | nil => exact shrinks_const hY 0
  | cons u l ih => simpa using (hF u).add ih

variable (B M) in
/-- `n` episodes by each way of a list, and then `f`. -/
noncomputable def tour (n : ℕ) (f : H → ℝ≥0∞) : List U → H → ℝ≥0∞
  | [] => f
  | u :: l => held B M u (tour n f l) n

lemma tour_mono (le : ∀ h, f h ≤ g h) (n) (l : List U) : ∀ h, tour B M n f l h ≤ tour B M n g l h := by
  induction l with
  | nil => exact le
  | cons u l ih => exact held_mono ih u n

lemma tour_add (hf : Shrinks B M f) (n) (l : List U) : ∀ h, tour B M n (fun h => f h + g h) l h ≤ f h + tour B M n g l h := by
  induction l with
  | nil => exact fun _ => le_rfl
  | cons u l ih =>
    exact fun h => (held_mono ih u n h).trans ((held_add hf.1 u n h).trans_le (add_le_add (hf.held u n h) le_rfl))

lemma tour_mul {c : ℝ≥0∞} (hc : c ≠ ⊤) (n) (l : List U) : ∀ h, tour B M n (fun h => c * f h) l h = c * tour B M n f l h := by
  induction l with
  | nil => exact fun _ => rfl
  | cons u l ih => intro h; simp only [tour]; rw [funext ih, held_mul hc]

/-! What a tour costs. -/

lemma ahead_held (hY : 0 < Y) (ht : Measurable top) (u : U) (d n) : ∀ h, ahead B M top (n + d) 0 h ≤ n * lacks B M top h u + held B M u (ahead B M top d 0) n h := by
  induction n with
  | zero => intro h; simp [held]
  | succ n ih =>
    intro h
    rw [show n + 1 + d = (n + d) + 1 by ring]
    refine (iInf_le _ u).trans ((add_le_add le_rfl (next_mono B M ih h u)).trans_eq ?_)
    rw [next_add B M ((lacks_meas ht u).const_mul _), next_mul B M (ENNReal.natCast_ne_top _), lacks_next hY ht, held]
    push_cast; ring

lemma lacks_shrinks (hY : 0 < Y) (ht : Measurable top) (u : U) : Shrinks B M fun h => lacks B M top h u := ⟨lacks_meas ht u, fun h a => (lacks_next hY ht h u a).le⟩

lemma ahead_tour (hY : 0 < Y) (ht : Measurable top) (n X) (l : List U) : ∀ h, ahead B M top (n * l.length + X) 0 h ≤ n * (l.map fun u => lacks B M top h u).sum + tour B M n (ahead B M top X 0) l h := by
  induction l with
  | nil => intro h; simp [tour]
  | cons u l ih =>
    intro h
    have s := (shrinks_sum hY (lacks_shrinks (B := B) (M := M) hY ht) l).mul (ENNReal.natCast_ne_top n)
    rw [List.length_cons, show n * (l.length + 1) + X = n + (n * l.length + X) by ring]
    refine (ahead_held hY ht u _ n h).trans ((add_le_add le_rfl ((held_mono ih u n h).trans ((held_add s.1 u n h).trans_le (add_le_add (s.held u n h) le_rfl)))).trans_eq ?_)
    simp only [List.map_cons, List.sum_cons, tour]; ring

/-! What a tour tells. -/

variable (B M) in
/-- What isn't known of the pay of a way. -/
noncomputable def vague (u : U) (h : H) : ℝ≥0∞ := ENNReal.ofReal (wid M h (B.keys u) ^ 2)

variable (B M) in
/-- And of what its courses pay. -/
noncomputable def vagues (u : U) (h : H) : ℝ≥0∞ := ENNReal.ofReal (∑ o, B.p u o * wid M h (sums B u o) ^ 2)

lemma vague_shrinks (hY : 0 < Y) (u : U) : Shrinks B M (vague B M u) :=
  ⟨((wid_meas _).pow_const 2).ennreal_ofReal, fun h a => (next_met fun _ _ _ g => ENNReal.ofReal_le_ofReal (pow_le_pow_left₀ (wid_nn _ _) (goes_wid hY g _) 2)).trans (next_const B M hY _ h a).le⟩

lemma vagues_shrinks (hY : 0 < Y) (u : U) : Shrinks B M (vagues B M u) :=
  ⟨(Finset.measurable_sum _ fun _ _ => ((wid_meas _).pow_const 2).const_mul _).ennreal_ofReal, fun h a =>
    (next_met fun _ _ _ g => ENNReal.ofReal_le_ofReal (sum_le_sum fun _ _ => mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (wid_nn _ _) (goes_wid hY g _) 2) (B.nn u _))).trans (next_const B M hY _ h a).le⟩

/-- What is left unknown of a number after a course, against any other number `z - c s`. -/
lemma left_vague (hY : 0 < Y) {u : U} {o : O} {h h' : H} (g : Goes B M u o L h h') (z : k → ℝ) (c : ℝ) :
    wid M h' z ^ 2 ≤ wid M h (z - c • sums B u o) ^ 2 + c ^ 2 / least_told L Y := by
  have q0 := least_told_pos (L := L) hY
  set q := least_told L Y with hq
  have iv : ((M.C h)⁻¹)⁻¹ = M.C h := nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 (M.pos h).isUnit)
  have pd := (M.pos h).inv.add_posSemidef (told_psd (B := B) (Y := Y) u o L)
  rw [wid_sq, wid_sq, goes_C hY g]
  set y := ((M.C h)⁻¹ + B.told Y L u o)⁻¹ *ᵥ z with hy
  have e1 : y ⬝ᵥ ((M.C h)⁻¹ + B.told Y L u o) *ᵥ y = z ⬝ᵥ y := by rw [hy, (PricedEpisodes.undo pd z).1, dotProduct_comm]
  rw [add_mulVec, dotProduct_add] at e1
  have e2 := inv_form_ge (M.pos h).inv (z - c • sums B u o) y
  rw [iv] at e2
  have e3 := told_own (B := B) hY u o y
  rw [← hq] at e3
  have e4 : (z - c • sums B u o) ⬝ᵥ y = z ⬝ᵥ y - c * (sums B u o ⬝ᵥ y) := by rw [sub_dotProduct, smul_dotProduct, smul_eq_mul]
  rw [e4] at e2
  set t := sums B u o ⬝ᵥ y
  have e5 : 2 * c * t - q * t ^ 2 ≤ c ^ 2 / q := by
    rw [le_div_iff₀ q0]; nlinarith [sq_nonneg (q * t - c)]
  linarith

/-- **One episode of a way tells of its pay**, for any `c`, whatever course comes. -/
lemma vague_step (hY : 0 < Y) (u : U) (h : H) {c : ℝ} (c1 : 2 * c ≤ 1) :
    next B M (vague B M u) h u ≤ ENNReal.ofReal (1 - 2 * c) * vague B M u h + ENNReal.ofReal (c ^ 2) * (vagues B M u h + ENNReal.ofReal (1 / least_told L Y)) := by
  have q0 := least_told_pos (L := L) hY
  set q := least_told L Y with hq
  set z := B.keys u with hz
  have h1 : next B M (vague B M u) h u ≤ ∑ o, ENNReal.ofReal (B.p u o) * ENNReal.ofReal (wid M h (z - c • sums B u o) ^ 2 + c ^ 2 / q) := by
    refine sum_le_sum fun o _ => mul_le_mul_right ?_ _
    calc _ ≤ ∫⁻ w, M.bel h w * B.tell M (fun _ _ => ENNReal.ofReal (wid M h (z - c • sums B u o) ^ 2 + c ^ 2 / q)) u o L w h :=
          lintegral_mono fun w => mul_le_mul_right (tell_goes B M u o L w h fun h' g => ENNReal.ofReal_le_ofReal (left_vague hY g z c)) _
      _ = _ := by simp only [tell_same B M hY, bel_const]
  refine h1.trans (le_of_eq ?_)
  have e : ∀ o, B.p u o * (wid M h (z - c • sums B u o) ^ 2 + c ^ 2 / q) = B.p u o * wid M h z ^ 2 - 2 * c * ((B.p u o • sums B u o) ⬝ᵥ M.C h *ᵥ z) + c ^ 2 * (B.p u o * wid M h (sums B u o) ^ 2) + B.p u o * (c ^ 2 / q) := fun o => by
    rw [wid_sq, wid_sq, wid_sq, mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, smul_dotProduct, form_swap (M.pos h).1 z (sums B u o)]
    simp only [smul_eq_mul]; ring
  have e2 : ∑ o, (B.p u o • sums B u o) ⬝ᵥ M.C h *ᵥ z = wid M h z ^ 2 := by rw [← sum_dotProduct, wid_sq]; rfl
  have s0 : 0 ≤ ∑ o, B.p u o * wid M h (sums B u o) ^ 2 := sum_nonneg fun o _ => mul_nonneg (B.nn u o) (sq_nonneg _)
  rw [vague, vagues, ← ENNReal.ofReal_add s0 (by positivity), ← ENNReal.ofReal_mul (by linarith), ← ENNReal.ofReal_mul (sq_nonneg c), ← ENNReal.ofReal_add (mul_nonneg (by linarith) (sq_nonneg _)) (by positivity)]
  simp only [← ENNReal.ofReal_mul (B.nn u _)]
  rw [← ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (B.nn u o) (by positivity)]
  congr 1
  simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, B.one, e2]
  ring

variable (B M) in
/-- What a way's telling starts from. -/
noncomputable def start (u : U) (h : H) : ℝ≥0∞ := vague B M u h + (vagues B M u h + ENNReal.ofReal (1 / least_told L Y))

lemma start_shrinks (hY : 0 < Y) (u : U) : Shrinks B M (start B M u) := (vague_shrinks hY u).add ((vagues_shrinks hY u).add (shrinks_const hY _))

/-- **After `n` episodes of a way its pay is known to `1 / (n + 1)`**, in the mean, in squares. -/
lemma held_vague (hY : 0 < Y) (u : U) (n : ℕ) : ∀ h, held B M u (vague B M u) n h ≤ ENNReal.ofReal (1 / (n + 1)) * start B M u h := by
  induction n with
  | zero => intro h; simp only [held, Nat.cast_zero, zero_add, div_one, ENNReal.ofReal_one, one_mul]; exact le_self_add
  | succ n ih =>
    intro h
    have c1 : 2 * (1 / (n + 2) : ℝ) ≤ 1 := by rw [mul_one_div, div_le_one (by positivity)]; linarith [Nat.cast_nonneg (α := ℝ) n]
    have ss := (vagues_shrinks (B := B) (M := M) hY u).add (shrinks_const hY (ENNReal.ofReal (1 / least_told L Y)))
    rw [held_in]
    refine (held_mono (fun h => vague_step hY u h c1) u n h).trans ?_
    rw [held_add ((vague_shrinks hY u).1.const_mul _), held_mul ENNReal.ofReal_ne_top, held_mul ENNReal.ofReal_ne_top]
    calc _ ≤ ENNReal.ofReal (1 - 2 * (1 / (n + 2))) * (ENNReal.ofReal (1 / (n + 1)) * start B M u h) + ENNReal.ofReal ((1 / (n + 2)) ^ 2) * start B M u h := by
          refine add_le_add (mul_le_mul_right (ih h) _) (mul_le_mul_right ((ss.held u n h).trans le_add_self) _)
      _ = ENNReal.ofReal ((1 - 2 * (1 / (n + 2))) * (1 / (n + 1)) + (1 / (n + 2)) ^ 2) * start B M u h := by
          rw [ENNReal.ofReal_add (mul_nonneg (by linarith) (by positivity)) (by positivity), ENNReal.ofReal_mul (by linarith)]; ring
      _ ≤ _ := by
          refine mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _
          push_cast
          rw [← sub_nonneg]
          have : (1 / ((n : ℝ) + 1 + 1) - ((1 - 2 * (1 / (n + 2))) * (1 / (n + 1)) + (1 / (n + 2)) ^ 2)) = 1 / ((n + 1) * (n + 2) ^ 2) := by field_simp; ring
          rw [this]; positivity

lemma tour_vague (hY : 0 < Y) (n : ℕ) (l : List U) : ∀ h, tour B M n (fun h => (l.map fun u => vague B M u h).sum) l h ≤ ENNReal.ofReal (1 / (n + 1)) * (l.map fun u => start B M u h).sum := by
  induction l with
  | nil => intro h; simp [tour]
  | cons u l ih =>
    intro h
    have ss := (shrinks_sum hY (start_shrinks (B := B) (M := M) hY) l).mul (c := ENNReal.ofReal (1 / (n + 1))) ENNReal.ofReal_ne_top
    simp only [List.map_cons, List.sum_cons, tour]
    refine (held_mono (fun h => (tour_add (vague_shrinks hY u) n l h).trans (add_le_add le_rfl (ih h))) u n h).trans ?_
    rw [held_add (vague_shrinks hY u).1, mul_add]
    exact add_le_add (held_vague hY u n h) (ss.held u n h)

/-! What is left to lose. -/

open ProbabilityTheory in
lemma vague_mean (u : U) (h : H) : ∫⁻ w, M.bel h w * ENNReal.ofReal ((B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2) = vague B M u h := by
  rw [by_number M h (B.keys u) (g := fun t => ENNReal.ofReal ((t - B.keys u ⬝ᵥ M.mean h) ^ 2)) (by fun_prop), vague, wid_sq]
  set a := B.keys u ⬝ᵥ M.mean h
  set V := B.keys u ⬝ᵥ M.C h *ᵥ B.keys u with hV
  have v0 : 0 ≤ V := form_nonneg (M.pos h) _
  have m : MemLp (fun t : ℝ => t - a) 2 (gaussianReal a V.toNNReal) := (memLp_id_gaussianReal 2).sub (memLp_const a)
  rw [← ofReal_integral_eq_lintegral_ofReal m.integrable_sq (Filter.Eventually.of_forall fun _ => sq_nonneg _)]
  have := variance_eq_integral (μ := gaussianReal a V.toNNReal) (X := fun t : ℝ => t) aemeasurable_id
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at this
  rw [← this, Real.coe_toNNReal _ v0]

lemma vague_sum (l : List U) (h : H) : ∫⁻ w, M.bel h w * ENNReal.ofReal (l.map fun u => (B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2).sum = (l.map fun u => vague B M u h).sum := by
  induction l with
  | nil => simp
  | cons u l ih =>
    have m : Measurable fun w : k → ℝ => ENNReal.ofReal ((B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2) := (((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).ennreal_ofReal
    simp only [List.map_cons, List.sum_cons]
    rw [← ih, ← vague_mean u h, ← lintegral_add_left (f := fun w => M.bel h w * ENNReal.ofReal ((B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2)) ((M.bel_meas h).mul m)]
    refine lintegral_congr fun w => ?_
    rw [← mul_add, ← ENNReal.ofReal_add (sq_nonneg _) (List.sum_nonneg fun x hx => by obtain ⟨u, -, rfl⟩ := List.mem_map.1 hx; exact sq_nonneg _)]

/-- **What an episode loses by the mean**, where a list of ways spans all: by what isn't known of the pays of these. -/
lemma cert_vague (hhat : ∀ v, ∃ u, B.pay v u = top v) (hle : ∀ v u, B.pay v u ≤ top v) {l : List U} {A τ : ℝ} (hA : 0 ≤ A) (hτ : 0 < τ) (hs : ∀ u x, |B.keys u ⬝ᵥ x| ≤ A * (l.map fun u => |B.keys u ⬝ᵥ x|).sum) (h : H) :
    cert B M top h ≤ ENNReal.ofReal (A * τ * l.length) + ENNReal.ofReal (A / τ) * (l.map fun u => vague B M u h).sum := by
  obtain ⟨a, ha⟩ := hhat (M.mean h)
  refine (iInf_le _ a).trans ?_
  have key : ∀ w, top w - B.pay w a ≤ A * τ * l.length + A / τ * (l.map fun u => (B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2).sum := fun w => by
    obtain ⟨b, hb⟩ := hhat w
    have h1 := hle (M.mean h) b
    have h2 := (abs_le.1 (hs b (w - M.mean h))).2
    have h3 := (abs_le.1 (hs a (w - M.mean h))).1
    have h4 : ∀ l : List U, 2 * (l.map fun u => |B.keys u ⬝ᵥ (w - M.mean h)|).sum ≤ τ * l.length + 1 / τ * (l.map fun u => (B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2).sum := fun l => by
      induction l with
      | nil => simp
      | cons u l ih =>
        have h5 : 2 * |B.keys u ⬝ᵥ (w - M.mean h)| ≤ τ + 1 / τ * (B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2 := by
          rw [dotProduct_sub, ← sq_abs (B.keys u ⬝ᵥ w - _)]
          set x := |B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h|
          have : τ + 1 / τ * x ^ 2 - 2 * x = (x - τ) ^ 2 / τ := by field_simp; ring
          have := div_nonneg (sq_nonneg (x - τ)) hτ.le
          linarith
        simp only [List.map_cons, List.sum_cons, List.length_cons]; push_cast; linarith
    have h6 := mul_le_mul_of_nonneg_left (h4 l) hA
    rw [← hb]
    simp only [Body.pay, dotProduct_sub] at *
    have : A * (τ * l.length + 1 / τ * (l.map fun u => (B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2).sum) = A * τ * l.length + A / τ * (l.map fun u => (B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2).sum := by ring
    linarith
  have n0 : ∀ w, 0 ≤ (l.map fun u => (B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2).sum := fun w => List.sum_nonneg fun x hx => by obtain ⟨u, -, rfl⟩ := List.mem_map.1 hx; exact sq_nonneg _
  calc _ ≤ ∫⁻ w, (M.bel h w * ENNReal.ofReal (A * τ * l.length) + ENNReal.ofReal (A / τ) * (M.bel h w * ENNReal.ofReal (l.map fun u => (B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h) ^ 2).sum)) := lintegral_mono fun w => by
        dsimp only
        rw [mul_left_comm (ENNReal.ofReal (A / τ)), ← mul_add, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (mul_nonneg (by positivity) (n0 w))]
        exact mul_le_mul_right (ENNReal.ofReal_le_ofReal (key w)) _
    _ = _ := by rw [lintegral_add_left ((M.bel_meas h).mul_const _), bel_const, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, vague_sum]

/-- **A few ways span all**, with bounded shares, if the keys are bounded. -/
lemma few_span {K : ℝ} (hK : ∀ u i, |B.keys u i| ≤ K) (K0 : 0 ≤ K) : ∃ (l : List U) (A : ℝ), 0 ≤ A ∧ ∀ u x, |B.keys u ⬝ᵥ x| ≤ A * (l.map fun u => |B.keys u ⬝ᵥ x|).sum := by
  classical
  obtain ⟨b, hb, hs, hl⟩ := exists_linearIndependent ℝ (Set.range B.keys)
  have : Finite b := hl.finite
  have := Fintype.ofFinite b
  let S := Submodule.span ℝ (Set.range ((↑) : b → k → ℝ))
  let e : Module.Basis b ℝ S := Module.Basis.span hl
  choose way hw using fun j : b => hb j.2
  let f : b → S →L[ℝ] ℝ := fun j => LinearMap.toContinuousLinearMap (e.coord j)
  refine ⟨(univ : Finset b).toList.map way, ∑ j, ‖f j‖ * K, sum_nonneg fun j _ => by positivity, fun u x => ?_⟩
  have mem : B.keys u ∈ S := by
    change _ ∈ Submodule.span ℝ (Set.range ((↑) : b → k → ℝ))
    rw [Subtype.range_coe, hs]; exact Submodule.subset_span ⟨u, rfl⟩
  have h1 : B.keys u = ∑ j, f j ⟨_, mem⟩ • (j : k → ℝ) := by
    have := congrArg (Subtype.val) (e.sum_repr ⟨_, mem⟩)
    refine Eq.trans this.symm ?_
    simp only [Submodule.coe_sum, Submodule.coe_smul]
    refine Finset.sum_congr rfl fun j _ => ?_
    have ej : ((e j : S) : k → ℝ) = j := congrArg Subtype.val (Module.Basis.span_apply hl j)
    rw [ej]; rfl
  have h2 : ∀ j, |f j ⟨_, mem⟩| ≤ ∑ j, ‖f j‖ * K := fun j => by
    have n1 : ‖(⟨_, mem⟩ : S)‖ ≤ K := (pi_norm_le_iff_of_nonneg K0).2 fun i => hK u i
    exact (((f j).le_opNorm _).trans (mul_le_mul_of_nonneg_left n1 (norm_nonneg _))).trans (single_le_sum (f := fun j => ‖f j‖ * K) (fun j _ => by positivity) (mem_univ j))
  rw [List.map_map, Finset.sum_map_toList]
  have h3 : B.keys u ⬝ᵥ x = ∑ j, f j ⟨_, mem⟩ * ((j : k → ℝ) ⬝ᵥ x) := by
    conv_lhs => rw [h1]
    rw [sum_dotProduct]; exact Finset.sum_congr rfl fun j _ => by rw [smul_dotProduct, smul_eq_mul]
  rw [h3, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
  rw [abs_mul, Function.comp_apply, hw]
  exact mul_le_mul_of_nonneg_right (h2 j) (abs_nonneg _)

/-- **The best agent loses at most a power of the count below 1**, in any body with bounded keys: `N ^ (2/3)`. The rival asks a few ways that span all, each `N ^ (2/3)` times, and then lives by the mean. -/
theorem power (hY : 0 < Y) (ht : Measurable top) (hhat : ∀ v, ∃ u, B.pay v u = top v) (hle : ∀ v u, B.pay v u ≤ top v) {K : ℝ} (hK : ∀ u i, |B.keys u i| ≤ K) (h : H) (fin : ∀ u, lacks B M top h u ≠ ⊤) :
    ∃ C : ℝ≥0, ∀ N : ℕ, 0 < N → ahead B M top N 0 h ≤ C * ENNReal.ofReal ((N : ℝ) ^ (2 / 3 : ℝ)) := by
  obtain ⟨l, A, hA, hs⟩ := few_span (B := B) (K := max K 0) (fun u i => (hK u i).trans (le_max_left _ _)) (le_max_right _ _)
  set S := (l.map fun u => lacks B M top h u).sum with hS
  set Z := (l.map fun u => start B M u h).sum with hZ
  have St : S ≠ ⊤ := by
    rw [hS]; clear_value S; clear hs hS hZ Z S
    induction l with
    | nil => simp
    | cons u l ih => simpa using ⟨fin u, ih⟩
  have Zt : Z ≠ ⊤ := by
    rw [hZ]; clear_value S Z; clear hs hZ hS St S Z
    induction l with
    | nil => simp
    | cons u l ih => simpa using ⟨by unfold start vague vagues; finiteness, ih⟩
  refine ⟨(2 * S + ENNReal.ofReal (A * l.length) + ENNReal.ofReal A * Z).toNNReal, fun N hN => ?_⟩
  rw [ENNReal.coe_toNNReal (by finiteness)]
  have N1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  set x : ℝ := (N : ℝ) ^ (1 / 3 : ℝ) with hx
  have x1 : 1 ≤ x := Real.one_le_rpow N1 (by norm_num)
  have x3 : x ^ 3 = N := by rw [hx, ← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]; norm_num
  have x2 : (N : ℝ) ^ (2 / 3 : ℝ) = x ^ 2 := by rw [hx, ← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]; norm_num
  rw [x2]
  set n := ⌈x ^ 2⌉₊ with hn
  have n1 : x ^ 2 ≤ n := Nat.le_ceil _
  have n2 : (n : ℝ) ≤ 2 * x ^ 2 := by have := Nat.ceil_lt_add_one (sq_nonneg x); nlinarith
  have c1 : ∀ h, ahead B M top N 0 h ≤ ENNReal.ofReal (N * (A * (1 / x) * l.length)) + ENNReal.ofReal (N * (A / (1 / x))) * (l.map fun u => vague B M u h).sum := fun h => by
    have := ahead_plain (B := B) (M := M) (top := top) hY ht 0 N (N - 1) (by omega) h
    refine this.trans ?_
    change ((N - 1 + 1 : ℕ) : ℝ≥0∞) * _ ≤ _
    rw [show N - 1 + 1 = N by omega]
    refine (mul_le_mul_right (cert_vague hhat hle hA (by positivity : 0 < 1 / x) hs h) _).trans_eq ?_
    rw [ENNReal.ofReal_mul (p := (N : ℝ)) (by positivity), ENNReal.ofReal_mul (p := (N : ℝ)) (by positivity), ENNReal.ofReal_natCast]; ring
  calc _ ≤ ahead B M top (n * l.length + N) 0 h := ahead_grow (by omega) h
    _ ≤ n * S + tour B M n (ahead B M top N 0) l h := ahead_tour hY ht n N l h
    _ ≤ n * S + (ENNReal.ofReal (N * (A * (1 / x) * l.length)) + ENNReal.ofReal (N * (A / (1 / x))) * (ENNReal.ofReal (1 / (n + 1)) * Z)) := by
        refine add_le_add le_rfl ((tour_mono c1 n l h).trans ((tour_add (shrinks_const hY _) n l h).trans (add_le_add le_rfl ?_)))
        rw [tour_mul ENNReal.ofReal_ne_top]
        exact mul_le_mul_right (tour_vague hY n l h) _
    _ ≤ ENNReal.ofReal (2 * x ^ 2) * S + (ENNReal.ofReal (A * l.length * x ^ 2) + ENNReal.ofReal (A * x ^ 2) * Z) := by
        refine add_le_add (mul_le_mul_left ?_ _) (add_le_add (ENNReal.ofReal_le_ofReal (le_of_eq ?_)) ?_)
        · rw [← ENNReal.ofReal_natCast]; exact ENNReal.ofReal_le_ofReal n2
        · rw [← x3, show x ^ 3 * (A * (1 / x) * l.length) = A * l.length * x ^ 2 * (x * (1 / x)) by ring, mul_one_div_cancel (by positivity), mul_one]
        · rw [← mul_assoc, ← ENNReal.ofReal_mul (by positivity)]
          refine mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _
          rw [← x3, div_div_eq_mul_div, div_one, mul_one_div, div_le_iff₀ (by positivity)]
          have : 0 ≤ A * x ^ 2 * (n + 1 - x ^ 2) := mul_nonneg (by positivity) (by linarith)
          nlinarith
    _ = _ := by
        rw [ENNReal.ofReal_mul (p := 2) (by norm_num), ENNReal.ofReal_mul (p := A * l.length) (by positivity), ENNReal.ofReal_mul (p := A) (q := x ^ 2) hA, ENNReal.ofReal_ofNat]; ring
end Power

/-! ### Every body with bounded acts and known moves -/

section Every
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [TopologicalSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {top : (k → ℝ) → ℝ}

/-- **An agent as good as the best, but for a factor 2**, if it is told how long it lives. -/
theorem best_there [SecondCountableTopology U] [CompactSpace U] [Nonempty U] (M : Mind k H Y) (hY : 0 < Y) (hB : Smooth B top) {N : ℕ} (hN : 0 < N) :
    ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ ∀ h, ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 2 * ahead B M top N 0 h := by
  let _ : TopologicalSpace H := TopologicalSpace.induced (fun h => (M.C h, M.mean h)) inferInstance
  have ind : ByBelief M := ⟨rfl⟩
  have i1 := opens ind
  have ht := hB.best.measurable
  obtain ⟨A, hA, hb⟩ := hB.bound
  have cm := (cert_usc ind hB hA hb).1.measurable
  have g0 : (0 : ℝ≥0) < (N : ℝ≥0)⁻¹ := by positivity
  obtain ⟨act, ha, hf⟩ := chooser ind hY hB (W := fun m => ahead B M top (N - m) 0) (fun m => by simpa using (ahead_usc ind hY hB hA hb 0 (N - m)).1) (fun m => ⟨N - m + 1, ahead_plain hY ht 0 (N - m) (N - m) (by omega)⟩) (flawless ind hB) (e := 0) (g := (N : ℝ≥0)⁻¹) (by simpa using g0)
  set g : ℝ≥0∞ := (((N : ℝ≥0)⁻¹ : ℝ≥0) : ℝ≥0∞) with hg
  have claim : ∀ n m, m + n = N → ∀ h, lost B M top act n m h ≤ ahead B M top n 0 h + (n * g) * cert B M top h := fun n => by
    induction n with
    | zero => intro m _ h; simp [lost]
    | succ n ih =>
      intro m hm h
      have h1 := hf m h
      rw [now, show N - (m + 1) = n by omega, ENNReal.coe_zero, zero_mul, add_zero, one_mul] at h1
      have h2 : (⨅ u, now B M top (fun m => ahead B M top (N - m) 0) m h u) = ahead B M top (n + 1) 0 h := by
        simp only [now, show N - (m + 1) = n by omega]; rfl
      rw [h2] at h1
      have c1 : (n * g : ℝ≥0∞) ≠ ⊤ := by rw [hg]; finiteness
      calc _ ≤ lacks B M top h (act m h) + (next B M (ahead B M top n 0) h (act m h) + (n * g) * cert B M top h) := by
            refine add_le_add le_rfl ((next_mono B M (ih (m + 1) (by omega)) h _).trans ?_)
            rw [funext fun h => add_comm (ahead B M top n 0 h) _, next_add B M (cm.const_mul _), next_mul B M c1, add_comm]
            exact add_le_add le_rfl (mul_le_mul_right (cert_next hY ht h _) _)
        _ ≤ (ahead B M top (n + 1) 0 h + g * cert B M top h) + (n * g) * cert B M top h := by rw [← add_assoc]; exact add_le_add h1 le_rfl
        _ = _ := by push_cast; ring
  refine ⟨act, ha, fun h => ?_⟩
  rw [lost_is hY ht ha N N le_rfl, Nat.sub_self]
  refine (claim N 0 (zero_add N) h).trans ?_
  have e : (N * g : ℝ≥0∞) = 1 := by rw [hg]; exact_mod_cast mul_inv_cancel₀ (show (N : ℝ≥0) ≠ 0 by positivity)
  rw [e, one_mul, two_mul]
  refine add_le_add le_rfl ?_
  rw [← ahead_one (B := B) (M := M) (top := top) hY h]; exact ahead_grow hN h

/-- **The one statement.** A body in episodes with known moves, its ways a compact set (acts from a bounded continuum, rules that answer kicks), chances, keys and fares continuous; the hidden linear pay believed normal, from any such belief. Then the best agent loses at most `C N ^ (2/3)`, and every agent that goes by the own critic within the slack loses at most a log times what any agent does. -/
theorem every_body [SecondCountableTopology U] [CompactSpace U] [Nonempty U] (M : Mind k H Y) (hY : 0 < Y) (hp : ∀ o, Continuous fun u => B.p u o) (hk : ∀ l o, Continuous fun u => B.key l u o) (hf : Continuous B.fare) :
    ∃ W, Own B M (most B) W ∧ (∀ W', Own B M (most B) W' → W' = W) ∧
      (∀ e g : ℝ≥0, 0 < e + g → ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Takes B M (most B) W e g act) ∧
      ∀ h, ∃ C : ℝ≥0, (∀ N : ℕ, 0 < N → ∃ σ : ℕ → H → U, (∀ n, Measurable (σ n)) ∧ ∫⁻ w, M.bel h w * B.lose M (most B) σ N w h ≤ C * ENNReal.ofReal ((N : ℝ) ^ (2 / 3 : ℝ))) ∧
        ∀ (e g s : ℝ≥0) (act : ℕ → H → U), 0 < s → g + s ≤ 1 → (∀ m, Measurable (act m)) → Takes B M (most B) W e g act → ∀ N : ℕ, 0 < N →
          (∀ σ' : ℕ → H → U, (∀ n, Measurable (σ' n)) → ∫⁻ w, M.bel h w * B.lose M (most B) (run act N) N w h ≤ 9 * (ENNReal.ofReal (Real.exp (2 + 3 * e : ℝ≥0)) * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M (most B) σ' N w h) ∧
          ∫⁻ w, M.bel h w * B.lose M (most B) (run act N) N w h ≤ 9 * (ENNReal.ofReal (Real.exp (2 + 3 * e : ℝ≥0)) * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * (C * ENNReal.ofReal ((N : ℝ) ^ (2 / 3 : ℝ))) := by
  obtain ⟨K, hK⟩ := within hp hk hf
  have hB := smooth hK hp hk hf
  have hle : ∀ v u, B.pay v u ≤ most B v := fun v u => le_ciSup (hK.above v) u
  have hhat : ∀ v, ∃ u, B.pay v u = most B v := fun v => by
    have c : Continuous (B.pay v) := by
      have := hB.best
      have c2 := (pay_cont hB).comp (by fun_prop : Continuous fun u : U => (v, u))
      have e : B.pay v = fun u => most B v - (most B v - B.pay v u) := by funext u; ring
      rw [e]; exact continuous_const.sub c2
    obtain ⟨u, -, hu⟩ := isCompact_univ.exists_isMaxOn Set.univ_nonempty c.continuousOn
    exact ⟨u, le_antisymm (hle v u) (ciSup_le fun u' => hu (Set.mem_univ u'))⟩
  obtain ⟨W, h1, h2, -, -, h3, h4⟩ := any_ways M hY hB
  refine ⟨W, h1, h2, h3, fun h => ?_⟩
  have fin : ∀ u, lacks B M (most B) h u ≠ ⊤ := fun u => by
    let _ : TopologicalSpace H := TopologicalSpace.induced (fun h => (M.C h, M.mean h)) inferInstance
    have ind : ByBelief M := ⟨rfl⟩
    obtain ⟨A, hA, hb⟩ := hB.bound
    exact ne_top_of_le_ne_top ((far_cont ind hA).2 h) (lacks_far hb h u)
  obtain ⟨C, hC⟩ := power hY hB.best.measurable hhat hle hK.1 h fin
  have best : ∀ N : ℕ, 0 < N → ∃ σ : ℕ → H → U, (∀ n, Measurable (σ n)) ∧ ∫⁻ w, M.bel h w * B.lose M (most B) σ N w h ≤ (2 * C : ℝ≥0) * ENNReal.ofReal ((N : ℝ) ^ (2 / 3 : ℝ)) := fun N hN => by
    obtain ⟨act, ha, hb⟩ := best_there M hY hB hN
    refine ⟨run act N, fun n => ha _, (hb h).trans ?_⟩
    rw [ENNReal.coe_mul, mul_assoc]; exact mul_le_mul_right (hC N hN) _
  refine ⟨2 * C, best, fun e g s act s0 hs ha hf N hN => ?_⟩
  have h5 := fun σ' hσ' => h4 e g s act s0 hs ha hf N hN σ' hσ' h
  obtain ⟨σ, hσ, h6⟩ := best N hN
  exact ⟨h5, (h5 σ hσ).trans (mul_le_mul_right h6 _)⟩
end Every

/-! ### A runner -/

section Runner
variable {k A E X : Type*} [Fintype k] [Fintype E] [TopologicalSpace A] [TopologicalSpace X] {L : ℕ}

/-- **A body that moves**: from `start`, by known moves with kicks from finitely many of known chance; an act at a place costs `cost`, known, and has the key `φ`, by which the hidden numbers pay. -/
structure Runner (k A E X : Type*) [Fintype k] [Fintype E] [TopologicalSpace A] [TopologicalSpace X] where
  start : X
  step : X → A → E → X
  φ : X → A → k → ℝ
  cost : X → A → ℝ
  q : E → ℝ
  nn : ∀ e, 0 ≤ q e
  one : ∑ e, q e = 1
  cstep : ∀ e, Continuous fun p : X × A => step p.1 p.2 e
  cφ : Continuous fun p : X × A => φ p.1 p.2
  ccost : Continuous fun p : X × A => cost p.1 p.2

/-- A way to go through an episode: each act by all the kicks before it, so by the place too. -/
abbrev Rule (A E : Type*) (L : ℕ) := (l : Fin L) → (Fin l → E) → A

/-- The act at `l`. -/
def does (r : Rule A E L) (o : Fin L → E) (l : Fin L) : A := r l fun i => o ⟨i, i.2.trans l.2⟩

variable (R : Runner k A E X)

/-- The place before the act `l`. -/
def Runner.place (r : Rule A E L) (o : Fin L → E) : ℕ → X
  | 0 => R.start
  | l + 1 => if h : l < L then R.step (Runner.place r o l) (does r o ⟨l, h⟩) (o ⟨l, h⟩) else Runner.place r o l

lemma does_cont (o : Fin L → E) (l) : Continuous fun r : Rule A E L => does r o l := (continuous_apply _).comp (continuous_apply l)

lemma Runner.place_cont (o : Fin L → E) (l) : Continuous fun r : Rule A E L => R.place r o l := by
  induction l with
  | zero => exact continuous_const
  | succ l ih =>
    by_cases h : l < L
    · simp only [Runner.place, h, dite_eq_left]; exact (R.cstep _).comp (ih.prodMk (does_cont o _))
    · simp only [Runner.place, h, dite_eq_right, not_false_eq_true]; exact ih

/-- The key of the act `l`. -/
def Runner.keyed (l : ℕ) (r : Rule A E L) (o : Fin L → E) : k → ℝ := if h : l < L then R.φ (R.place r o l) (does r o ⟨l, h⟩) else 0

lemma Runner.keyed_cont (l : ℕ) (o : Fin L → E) : Continuous fun r : Rule A E L => R.keyed l r o := by
  unfold Runner.keyed
  by_cases h : l < L
  · simp only [h, dite_eq_left]; exact R.cφ.comp ((R.place_cont o l).prodMk (does_cont o _))
  · simp only [h, dite_eq_right, not_false_eq_true]; exact continuous_const

/-- What an episode costs in the mean. -/
noncomputable def Runner.toll (r : Rule A E L) : ℝ := ∑ o : Fin L → E, (∏ l, R.q (o l)) * ∑ l : Fin L, R.cost (R.place r o l) (does r o l)

lemma Runner.toll_cont : Continuous fun r : Rule A E L => R.toll r :=
  continuous_finsetSum _ fun o _ => continuous_const.mul (continuous_finsetSum (s := (univ : Finset (Fin L))) (f := fun (l : Fin L) (r : Rule A E L) => R.cost (R.place r o l) (does r o l)) fun l _ => R.ccost.comp ((R.place_cont o l).prodMk (does_cont o l)))

variable [SecondCountableTopology A] [MeasurableSpace A] [BorelSpace A]

/-- The runner as a body in episodes: a way is a rule, a course the kicks. -/
noncomputable def Runner.body (L : ℕ) : Body k (Rule A E L) (Fin L → E) L where
  p _ o := ∏ l, R.q (o l)
  key := R.keyed
  fare := R.toll
  nn _ o := prod_nonneg fun l _ => R.nn _
  one _ := by rw [← Fintype.prod_sum (fun (_ : Fin L) e => R.q e)]; simp [R.one]
  mp _ := measurable_const
  mkey l o := (R.keyed_cont l o).measurable
  mfare := R.toll_cont.measurable

/-- **So it is in**: acts from any compact set, each by all that went before in the episode. -/
theorem runs [CompactSpace A] [Nonempty A] [DecidableEq k] {H : Type*} [MeasurableSpace H] {Y : ℝ} (M : Mind k H Y) (hY : 0 < Y) :
    ∃ W, Own (R.body L) M (most (R.body L)) W ∧ (∀ W', Own (R.body L) M (most (R.body L)) W' → W' = W) ∧
      (∀ e g : ℝ≥0, 0 < e + g → ∃ act : ℕ → H → Rule A E L, (∀ m, Measurable (act m)) ∧ Takes (R.body L) M (most (R.body L)) W e g act) ∧
      ∀ h, ∃ C : ℝ≥0, (∀ N : ℕ, 0 < N → ∃ σ : ℕ → H → Rule A E L, (∀ n, Measurable (σ n)) ∧ ∫⁻ w, M.bel h w * (R.body L).lose M (most (R.body L)) σ N w h ≤ C * ENNReal.ofReal ((N : ℝ) ^ (2 / 3 : ℝ))) ∧
        ∀ (e g s : ℝ≥0) (act : ℕ → H → Rule A E L), 0 < s → g + s ≤ 1 → (∀ m, Measurable (act m)) → Takes (R.body L) M (most (R.body L)) W e g act → ∀ N : ℕ, 0 < N →
          (∀ σ' : ℕ → H → Rule A E L, (∀ n, Measurable (σ' n)) → ∫⁻ w, M.bel h w * (R.body L).lose M (most (R.body L)) (run act N) N w h ≤ 9 * (ENNReal.ofReal (Real.exp (2 + 3 * e : ℝ≥0)) * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * (R.body L).lose M (most (R.body L)) σ' N w h) ∧
          ∫⁻ w, M.bel h w * (R.body L).lose M (most (R.body L)) (run act N) N w h ≤ 9 * (ENNReal.ofReal (Real.exp (2 + 3 * e : ℝ≥0)) * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * (C * ENNReal.ofReal ((N : ℝ) ^ (2 / 3 : ℝ))) :=
  every_body M hY (fun _ => continuous_const) R.keyed_cont R.toll_cont
end Runner
end OwnAnyWays
end Bamdp

#print axioms Bamdp.OwnAnyWays.own_own
#print axioms Bamdp.OwnAnyWays.own_only
#print axioms Bamdp.OwnAnyWays.own_between
#print axioms Bamdp.OwnAnyWays.settles_in
#print axioms Bamdp.OwnAnyWays.near_any_ways
#print axioms Bamdp.OwnAnyWays.best_near
#print axioms Bamdp.OwnAnyWays.best_slowly
#print axioms Bamdp.OwnAnyWays.own_slowly
#print axioms Bamdp.OwnAnyWays.own_units
#print axioms Bamdp.OwnAnyWays.own_cont
#print axioms Bamdp.OwnAnyWays.ahead_cont
#print axioms Bamdp.OwnAnyWays.least_way
#print axioms Bamdp.OwnAnyWays.chooser
#print axioms Bamdp.OwnAnyWays.any_ways
#print axioms Bamdp.OwnAnyWays.any_ways_best
#print axioms Bamdp.OwnAnyWays.best_lipschitz
#print axioms Bamdp.OwnAnyWays.held_vague
#print axioms Bamdp.OwnAnyWays.power
#print axioms Bamdp.OwnAnyWays.best_there
#print axioms Bamdp.OwnAnyWays.every_body
#print axioms Bamdp.OwnAnyWays.runs
