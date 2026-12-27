import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.Probability.IdentDistrib
import Mathlib.Tactic

/-!
# The settled act loses at most 20 times what the best agent loses: the algebra

One unknown `θ`, prior variance `c`, an act `a` pays `θ a - a²/2` and reads `θ` with precision `a²/v`. With `h` turns left the settled act is
the best act of the frozen score for the rate `a²/v` it itself brings. The hand proof is `SETTLED_BOUND.md`.
`exists_unique_settled`: there is exactly one settled act. `second_moment_le`: inequality (E), from the act being a maximiser.
`two_sides`, `charge_le`, `sum_charge_le`, `lower_pointwise`: the links along one life.
`settled_le_twenty`: the ratio, for lives on any two probability spaces. What it takes from Gaussian conditioning is listed there by name.
-/

open Finset MeasureTheory
namespace BamdpSettled

/-- Worth of information when each of `h` later rows brings `F`. -/
noncomputable def worth (C h F : ℝ) : ℝ := h / (2 * C⁻¹ * (C⁻¹ + h * F))
/-- The frozen score of the act `b` at mean `m`, variance `C`. -/
noncomputable def score (m C v Om b : ℝ) : ℝ := -(m - b) ^ 2 / 2 + b ^ 2 * Om / (v + b ^ 2 * C)
/-- `a` is a best act for the rate `a²/v` that it brings itself. -/
structure Settled (m C v h a : ℝ) : Prop where
  le : m ≤ a
  best : ∀ b, score m C v (worth C h (a ^ 2 / v)) b ≤ score m C v (worth C h (a ^ 2 / v)) a

section Act
variable {m C v h a : ℝ}

lemma worth_eq (hC : 0 < C) (hv : 0 < v) (hh : 0 ≤ h) : worth C h (a ^ 2 / v) = h * C ^ 2 * v / (2 * (v + h * C * a ^ 2)) := by
  have : 0 < v + h * C * a ^ 2 := by positivity
  have h2 : 0 < 1 + C * (h * a ^ 2 / v) := by positivity
  unfold worth; field_simp

/-- The share of the act that is looking, `(a - m) / a`, at a settled act. -/
noncomputable def share (C v h a : ℝ) : ℝ := h * C ^ 2 * v ^ 2 / ((v + C * a ^ 2) ^ 2 * (v + h * C * a ^ 2))

lemma share_nonneg (hv : 0 < v) (hC : 0 < C) (hh : 0 ≤ h) : 0 ≤ share C v h a := by unfold share; positivity

/-- A maximiser satisfies the first order condition. -/
lemma Settled.first_order (hC : 0 < C) (hv : 0 < v) (hh : 0 ≤ h) (s : Settled m C v h a) : a - m = a * share C v h a := by
  set Om := worth C h (a ^ 2 / v) with hOm
  have hD : v + a ^ 2 * C ≠ 0 := by positivity
  have d : HasDerivAt (score m C v Om) ((m - a) + 2 * a * Om * v / (v + a ^ 2 * C) ^ 2) a := by
    have h1 : HasDerivAt (fun b : ℝ => b ^ 2) (2 * a) a := by simpa using hasDerivAt_pow 2 a
    have h2 := (((hasDerivAt_id a).const_sub m).pow 2).neg.div_const 2
    have h3 := (h1.mul_const Om).div ((h1.mul_const C).const_add v) hD
    refine (h2.add h3).congr_deriv ?_
    simp only [id]; field_simp; ring
  have z := (IsLocalMax.hasDerivAt_eq_zero (Filter.Eventually.of_forall s.best) d)
  rw [hOm, worth_eq hC hv hh] at z
  have : a * share C v h a = 2 * a * (h * C ^ 2 * v / (2 * (v + h * C * a ^ 2))) * v / (v + a ^ 2 * C) ^ 2 := by
    have : 0 < v + h * C * a ^ 2 := by positivity
    unfold share; rw [mul_comm (a ^ 2) C] at *; field_simp
  linarith

/-- Not acting is settled only while information is worth less than its price. -/
lemma Settled.zero_le (hC : 0 < C) (hv : 0 < v) (hh : 0 ≤ h) (hm : 0 ≤ m) (s : Settled m C v h 0) : h * C ^ 2 ≤ v := by
  have hm0 : m = 0 := le_antisymm s.le hm
  subst hm0
  by_contra hc; push Not at hc
  set b := Real.sqrt ((h * C ^ 2 - v) / (2 * C)) with hb
  have hq : 0 < (h * C ^ 2 - v) / (2 * C) := div_pos (by linarith) (by positivity)
  have hb2 : b ^ 2 = (h * C ^ 2 - v) / (2 * C) := Real.sq_sqrt hq.le
  have k := s.best b
  rw [worth_eq hC hv hh] at k
  simp only [score, hb2] at k
  have e : v + (h * C ^ 2 - v) / (2 * C) * C = (h * C ^ 2 + v) / 2 := by field_simp; ring
  rw [e] at k
  have hp : 0 < h * C ^ 2 + v := by nlinarith
  have e2 : -(0 - b) ^ 2 / 2 = -((h * C ^ 2 - v) / (2 * C)) / 2 := by rw [← hb2]; ring
  rw [e2] at k
  have : (h * C ^ 2 - v) / (2 * C) * (h * C ^ 2 * v / (2 * (v + h * C * 0 ^ 2))) / ((h * C ^ 2 + v) / 2)
      = (h * C ^ 2 - v) / (2 * C) * (h * C ^ 2 / (h * C ^ 2 + v)) := by field_simp; ring
  rw [this] at k
  have k2 : 1 / 2 < h * C ^ 2 / (h * C ^ 2 + v) := by rw [lt_div_iff₀ hp]; linarith
  simp at k
  nlinarith

/-- A solution of the first order condition is a best act over all of `ℝ`, not just a stationary one. -/
lemma settled_of_first_order (hC : 0 < C) (hv : 0 < v) (hh : 0 ≤ h) (hm : 0 ≤ m) (hma : m ≤ a) (e : a - m = a * share C v h a)
    (e0 : a = 0 → h * C ^ 2 ≤ v) : Settled m C v h a := by
  refine ⟨hma, fun b => ?_⟩
  have hE : 0 < v + b ^ 2 * C := by positivity
  have hD : 0 < v + a ^ 2 * C := by positivity
  rcases (hm.trans hma).eq_or_lt with h0 | ha
  · subst h0
    have hm0 : m = 0 := le_antisymm hma hm
    subst hm0
    rw [worth_eq hC hv hh]
    have : h * C ^ 2 * v / (2 * (v + h * C * 0 ^ 2)) / (v + b ^ 2 * C) ≤ 1 / 2 := by
      have := e0 rfl
      rw [div_div, div_le_div_iff₀ (by positivity) (by norm_num)]
      nlinarith [mul_nonneg hv.le (mul_nonneg (sq_nonneg b) hC.le)]
    have := mul_le_mul_of_nonneg_left this (sq_nonneg b)
    simp only [score]; rw [mul_div_assoc]; norm_num at this ⊢; nlinarith
  · set Om := worth C h (a ^ 2 / v) with hOm
    have hO : Om * v = (a - m) * (v + a ^ 2 * C) ^ 2 / (2 * a) := by
      rw [e, hOm, worth_eq hC hv hh]
      have : 0 < v + h * C * a ^ 2 := by positivity
      unfold share; rw [mul_comm (a ^ 2) C] at *; field_simp
    have key : score m C v Om a - score m C v Om b
        = (a - b) ^ 2 * (m / a + (a - m) * (a + b) ^ 2 * C / (a * (v + b ^ 2 * C))) / 2 := by
      have h1 : a ^ 2 * Om / (v + a ^ 2 * C) - b ^ 2 * Om / (v + b ^ 2 * C)
          = (Om * v) * (a ^ 2 - b ^ 2) / ((v + a ^ 2 * C) * (v + b ^ 2 * C)) := by field_simp; ring
      have : score m C v Om a - score m C v Om b = ((m - b) ^ 2 - (m - a) ^ 2) / 2
          + (a ^ 2 * Om / (v + a ^ 2 * C) - b ^ 2 * Om / (v + b ^ 2 * C)) := by unfold score; ring
      rw [this, h1, hO]; field_simp; ring
    have : 0 ≤ (a - b) ^ 2 * (m / a + (a - m) * (a + b) ^ 2 * C / (a * (v + b ^ 2 * C))) / 2 := by
      have := sub_nonneg.2 hma; positivity
    linarith

lemma share_anti (hC : 0 < C) (hv : 0 < v) (hh : 0 < h) {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) : share C v h b < share C v h a := by
  unfold share
  have hs : a ^ 2 < b ^ 2 := by nlinarith
  apply div_lt_div_of_pos_left (by positivity) (by positivity)
  have h1 : v + C * a ^ 2 < v + C * b ^ 2 := by nlinarith
  have h2 : v + h * C * a ^ 2 < v + h * C * b ^ 2 := by nlinarith [mul_pos hh hC]
  have : 0 < v + C * a ^ 2 := by positivity
  have : 0 < v + h * C * a ^ 2 := by positivity
  exact mul_lt_mul'' (pow_lt_pow_left₀ h1 (by positivity) (by norm_num)) h2 (by positivity) (by positivity)

lemma mul_share_le (hC : 0 < C) (hv : 0 < v) (hh : 0 ≤ h) (ha : Real.sqrt C ≤ a) : a * share C v h a ≤ Real.sqrt C := by
  have hs := Real.sqrt_pos.2 hC
  have ha0 : 0 < a := hs.trans_le ha
  have hC2 := Real.sq_sqrt hC.le
  have h1 : share C v h a ≤ C / a ^ 2 := by
    unfold share
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have : v ^ 2 ≤ (v + C * a ^ 2) ^ 2 := pow_le_pow_left₀ hv.le (by nlinarith [mul_pos hC (pow_pos ha0 2)]) 2
    calc h * C ^ 2 * v ^ 2 * a ^ 2 = C * (v ^ 2 * (h * C * a ^ 2)) := by ring
      _ ≤ C * ((v + C * a ^ 2) ^ 2 * (v + h * C * a ^ 2)) := by gcongr; linarith
  calc a * share C v h a ≤ a * (C / a ^ 2) := by gcongr
    _ = Real.sqrt C * (Real.sqrt C / a) := by
      have := Real.mul_self_sqrt hC.le
      field_simp; nlinarith
    _ ≤ Real.sqrt C * 1 := by gcongr; exact (div_le_one ha0).2 ha
    _ = _ := mul_one _

lemma continuous_share (hC : 0 < C) (hv : 0 < v) (hh : 0 ≤ h) : Continuous (share C v h) := by
  unfold share
  refine Continuous.div (g := fun a => (v + C * a ^ 2) ^ 2 * (v + h * C * a ^ 2)) continuous_const (by fun_prop) fun x => ?_
  have : 0 < (v + C * x ^ 2) ^ 2 * (v + h * C * x ^ 2) := by positivity
  exact this.ne'

/-- There is exactly one settled act. -/
theorem exists_unique_settled (hC : 0 < C) (hv : 0 < v) (hh : 0 ≤ h) (hm : 0 ≤ m) : ∃! a, Settled m C v h a := by
  have hs := Real.sqrt_pos.2 hC
  have ex : ∃ a, Settled m C v h a := by
    rcases hm.eq_or_lt with h0 | hm0
    · subst h0
      by_cases hc : h * C ^ 2 ≤ v
      · exact ⟨0, settled_of_first_order hC hv hh le_rfl le_rfl (by simp) fun _ => hc⟩
      push Not at hc
      have h1 : share C v h (Real.sqrt C) ≤ 1 := by
        have := mul_share_le hC hv hh le_rfl
        exact le_of_mul_le_mul_left (by simpa using this) hs
      have h2 : 1 ≤ share C v h 0 := by
        unfold share
        rw [le_div_iff₀ (by positivity)]
        nlinarith [mul_le_mul_of_nonneg_right hc.le (sq_nonneg v)]
      obtain ⟨a, ha, he⟩ := intermediate_value_Icc' hs.le (continuous_share hC hv hh).continuousOn ⟨h1, h2⟩
      refine ⟨a, settled_of_first_order hC hv hh le_rfl ha.1 (by rw [he]; ring) ?_⟩
      rintro rfl
      unfold share at he
      rw [div_eq_one_iff_eq (by positivity)] at he
      have : v ^ 2 * (h * C ^ 2 - v) = 0 := by linear_combination he
      rcases mul_eq_zero.1 this with h | h
      · exact absurd h (by positivity)
      · linarith
    · have c1 : ContinuousOn (fun a => a - m - a * share C v h a) (Set.Icc m (m + Real.sqrt C)) :=
        ((continuous_id.sub continuous_const).sub (continuous_id.mul (continuous_share hC hv hh))).continuousOn
      have h1 : m - m - m * share C v h m ≤ 0 := by nlinarith [mul_nonneg hm (share_nonneg (a := m) hv hC hh)]
      have h2 : 0 ≤ m + Real.sqrt C - m - (m + Real.sqrt C) * share C v h (m + Real.sqrt C) := by
        have := mul_share_le (a := m + Real.sqrt C) hC hv hh (by linarith); linarith
      obtain ⟨a, ha, he⟩ := intermediate_value_Icc (by linarith) c1 ⟨h1, h2⟩
      simp only at he
      exact ⟨a, settled_of_first_order hC hv hh hm ha.1 (by linarith) fun h => absurd ha.1 (by linarith)⟩
  have two : ∀ a b, Settled m C v h a → Settled m C v h b → ¬ a < b := by
    intro a b sa sb hab
    have ea := sa.first_order hC hv hh
    have eb := sb.first_order hC hv hh
    have ha : 0 ≤ a := hm.trans sa.le
    have hb : 0 < b := ha.trans_lt hab
    rcases hh.eq_or_lt with h0 | hh0
    · subst h0; simp [share] at ea eb; linarith
    have lt := share_anti hC hv hh0 ha hab
    rcases ha.eq_or_lt with h0 | ha0
    · subst h0
      have z := sa.zero_le hC hv hh hm
      have hm0 : m = 0 := le_antisymm sa.le hm
      have h1 : share C v h 0 ≤ 1 := by
        unfold share
        rw [div_le_one (by positivity)]
        nlinarith [mul_le_mul_of_nonneg_right z (sq_nonneg v)]
      rw [hm0] at eb
      nlinarith
    · have : a * (b - m) = a * b * share C v h b := by rw [eb]; ring
      have : b * (a - m) = a * b * share C v h a := by rw [ea]; ring
      nlinarith [mul_pos ha0 hb, mul_lt_mul_of_pos_left lt (mul_pos ha0 hb)]
  obtain ⟨a, ha⟩ := ex
  exact ⟨a, ha, fun b hb => le_antisymm (not_lt.1 (two a b ha hb)) (not_lt.1 (two b a hb ha))⟩

lemma Settled.share_le_one (hC : 0 < C) (hv : 0 < v) (hh : 0 ≤ h) (hm : 0 ≤ m) (s : Settled m C v h a) : share C v h a ≤ 1 := by
  rcases (hm.trans s.le).eq_or_lt with h0 | ha
  · subst h0
    have z := s.zero_le hC hv hh hm
    unfold share
    rw [div_le_one (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_right z (sq_nonneg v)]
  · have := s.first_order hC hv hh
    by_contra hc; push Not at hc
    nlinarith

/-- What the share says: the price of looking against its worth. -/
lemma share_mul (hC : 0 < C) (hv : 0 < v) (hh : 0 < h) :
    share C v h a * (a ^ 2 + v / (h * C)) = C * (v / (v + C * a ^ 2)) ^ 2 := by
  have : 0 < v + h * C * a ^ 2 := by positivity
  unfold share; field_simp; ring

/-- A settled act lies within one deviation of the mean. -/
theorem Settled.sq_sub_le (hC : 0 < C) (hv : 0 < v) (hh : 0 ≤ h) (hm : 0 ≤ m) (s : Settled m C v h a) : (a - m) ^ 2 ≤ C := by
  have e := s.first_order hC hv hh
  have l1 := s.share_le_one hC hv hh hm
  have l0 := share_nonneg (a := a) hv hC hh
  rcases hh.eq_or_lt with h0 | hh0
  · subst h0; simp [share] at e; rw [e]; simp [hC.le]
  have k := share_mul (a := a) hC hv hh0
  have hu : v / (v + C * a ^ 2) ≤ 1 := (div_le_one (by positivity)).2 (by nlinarith [mul_nonneg hC.le (sq_nonneg a)])
  have hu0 : 0 ≤ v / (v + C * a ^ 2) := by positivity
  have hw : 0 ≤ share C v h a * (v / (h * C)) := by positivity
  have h1 : (a - m) ^ 2 ≤ share C v h a * a ^ 2 := by
    rw [e, mul_pow]; nlinarith [mul_nonneg (mul_nonneg l0 (sub_nonneg.2 l1)) (sq_nonneg a)]
  nlinarith [mul_le_mul_of_nonneg_left (pow_le_one₀ (n := 2) hu0 hu) hC.le]

/-- Inequality (E). `C * v / (v + C a²)` is the variance after the act. -/
theorem Settled.second_moment_le (hC : 0 < C) (hv : 0 < v) (hh : 0 < h) (hm : 0 ≤ m) (s : Settled m C v h a) :
    m ^ 2 + C ≤ a ^ 2 + v / (h * C) + 2 * (C - C * v / (v + C * a ^ 2)) := by
  have e := s.first_order hC hv hh.le
  have l1 := s.share_le_one hC hv hh.le hm
  have l0 := share_nonneg (a := a) hv hC hh.le
  have k := share_mul (a := a) hC hv hh
  set u := v / (v + C * a ^ 2) with hu
  have hw : 0 < v / (h * C) := by positivity
  have h1 : m ^ 2 + share C v h a * a ^ 2 ≤ a ^ 2 := by
    have : m = a * (1 - share C v h a) := by linarith
    rw [this]; nlinarith [mul_nonneg (mul_nonneg l0 (sub_nonneg.2 l1)) (sq_nonneg a)]
  have : C * v / (v + C * a ^ 2) = C * u := by rw [hu]; ring
  rw [this]
  nlinarith [mul_nonneg hC.le (sq_nonneg (1 - u)), mul_le_mul_of_nonneg_right l1 hw.le]

end Act

/-- One life of any agent as numbers: `C` the variance before each act, falling as the acts `a` read. -/
structure Life (c v : ℝ) (a C : ℕ → ℝ) : Prop where
  hc : 0 < c
  hv : 0 < v
  start : C 0 = c
  next : ∀ t, C (t + 1) = C t * v / (v + C t * a t ^ 2)

namespace Life
variable {c v : ℝ} {a C : ℕ → ℝ} (l : Life c v a C)
include l

lemma pos (t : ℕ) : 0 < C t := by
  have := l.hv
  induction t with
  | zero => rw [l.start]; exact l.hc
  | succ t ih => rw [l.next]; positivity

lemma le_succ (t : ℕ) : C (t + 1) ≤ C t := by
  have h1 := l.pos t; have h2 := l.hv
  rw [l.next, div_le_iff₀ (by positivity)]
  nlinarith [mul_nonneg (mul_nonneg h1.le h1.le) (sq_nonneg (a t))]

lemma anti : Antitone C := antitone_nat_of_succ_le l.le_succ

lemma le_start (t : ℕ) : C t ≤ c := l.start ▸ l.anti (Nat.zero_le t)

lemma precision (t : ℕ) : v / C t = v / c + ∑ i ∈ range t, a i ^ 2 := by
  induction t with
  | zero => simp [l.start]
  | succ t ih =>
    have h1 := l.pos t; have h2 := l.hv
    rw [sum_range_succ, ← add_assoc, ← ih, l.next]; field_simp

/-- The other side: against any agent, with `Z` its summed squared error up to at least `t`. -/
theorem lower_pointwise {η θ Z : ℝ} (hη : 0 < η) {t : ℕ} (ht : 0 < t) (hZ : ∑ i ∈ range t, (a i - θ) ^ 2 ≤ Z) :
    v / (v / c + t * θ ^ 2 + √(2 * v * t)) - (1 + η) * C t ≤ max 0 (√(v / (2 * t)) - η * v / Z) := by
  have hv := l.hv; have hc := l.hc; have hC := l.pos t
  have ht' : (0 : ℝ) < t := by exact_mod_cast ht
  have hZ0 : 0 ≤ Z := (sum_nonneg fun i _ => sq_nonneg _).trans hZ
  set X := v / c + t * θ ^ 2 with hX
  have hX0 : 0 < X := by positivity
  set s := √(2 * v * t) with hs
  have hs0 : 0 < s := Real.sqrt_pos.2 (by positivity)
  have hs2 : s ^ 2 = 2 * v * t := Real.sq_sqrt (by positivity)
  have hsv : √(v / (2 * t)) = v / s := by
    rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
    rw [div_mul_div_comm, ← sq s, hs2]; field_simp
  have young : v / C t ≤ (1 + η) * (X + Z / η) := by
    rw [l.precision t]
    have : ∀ i ∈ range t, a i ^ 2 ≤ (1 + η) * θ ^ 2 + (1 + 1 / η) * (a i - θ) ^ 2 := fun i _ => by
      have : (1 + η) * θ ^ 2 + (1 + 1 / η) * (a i - θ) ^ 2 - a i ^ 2 = (η * θ - (a i - θ)) ^ 2 / η := by field_simp; ring
      have : 0 ≤ (η * θ - (a i - θ)) ^ 2 / η := by positivity
      linarith
    have := sum_le_sum this
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← mul_sum] at this
    have h2 : (1 + 1 / η) * ∑ i ∈ range t, (a i - θ) ^ 2 ≤ (1 + 1 / η) * Z := by gcongr
    have h3 : (1 + η) * (X + Z / η) = v / c + η * (v / c) + t * ((1 + η) * θ ^ 2) + (1 + 1 / η) * Z := by rw [hX]; field_simp; ring
    have : 0 ≤ η * (v / c) := by positivity
    linarith
  have hY : 0 < X + Z / η := by positivity
  have hCl : v / (X + Z / η) ≤ (1 + η) * C t := by
    rw [div_le_iff₀ hC] at young
    rw [div_le_iff₀ hY]; linarith
  rcases le_total (Z / η) s with hle | hle
  · refine le_max_of_le_left ?_
    have : v / (X + s) ≤ v / (X + Z / η) := by gcongr
    linarith
  · refine le_max_of_le_right ?_
    have hZp : 0 < Z / η := hs0.trans_le hle
    have e1 : η * v / Z = v / (Z / η) := by field_simp
    have : v / (X + s) - v / (X + Z / η) ≤ v / s - v / (Z / η) := by
      rw [div_sub_div _ _ (by positivity) hY.ne', div_sub_div _ _ hs0.ne' hZp.ne']
      have : 0 ≤ v * (Z / η) - s * v := by nlinarith
      rw [show v * (X + Z / η) - (X + s) * v = v * (Z / η) - s * v by ring]
      gcongr <;> linarith
    rw [hsv, e1]; linarith

end Life

/-- `∑_{i<t} 1/(N-1-i)`; for `t ≤ N-1` no term divides by zero. -/
noncomputable def H (N t : ℕ) : ℝ := ∑ i ∈ range t, 1 / ((N - 1 - i : ℕ) : ℝ)
noncomputable def K (N t : ℕ) : ℝ := (1 + H N t) + √(2 * (1 + H N t))
/-- The ruler that the agent itself can compute: `v/c` plus the second moments it has held. -/
noncomputable def B (c v : ℝ) (m C : ℕ → ℝ) (t : ℕ) : ℝ := v / c + ∑ i ∈ range t, (m i ^ 2 + C i)
noncomputable def G (c v : ℝ) (m C : ℕ → ℝ) (t : ℕ) : ℝ := v / (B c v m C t + √(2 * v * t))
/-- The share of `C t` that may be charged to the prior. -/
noncomputable def φ (L c x : ℝ) : ℝ := min 1 (max 0 (1 - L + 2 * L * c / x))

lemma H_nonneg (N t : ℕ) : 0 ≤ H N t := sum_nonneg fun _ _ => by positivity

/-- A life of the settled rule: `m` the means held; the act has the sign of the mean. -/
structure SettledLife (N : ℕ) (c v : ℝ) (a m C : ℕ → ℝ) : Prop extends Life c v a C where
  sign : ∀ t, 0 ≤ a t * m t
  settled : ∀ t < N, Settled |m t| (C t) v ((N - 1 - t : ℕ) : ℝ) |a t|

namespace SettledLife
variable {N : ℕ} {c v : ℝ} {a m C : ℕ → ℝ} (l : SettledLife N c v a m C)
include l

theorem sq_sub_le {t : ℕ} (ht : t < N) : (a t - m t) ^ 2 ≤ C t := by
  have := (l.settled t ht).sq_sub_le (l.pos t) l.hv (Nat.cast_nonneg _) (abs_nonneg _)
  have e : |a t| * |m t| = a t * m t := by rw [← abs_mul, abs_of_nonneg (l.sign t)]
  calc (a t - m t) ^ 2 = (|a t| - |m t|) ^ 2 := by
        rw [sub_sq, sub_sq, sq_abs, sq_abs, mul_assoc, mul_assoc, e]
    _ ≤ _ := this

theorem two_sides {t : ℕ} (ht : t < N) :
    t * C t ≤ B c v m C t ∧ B c v m C t ≤ (1 + H N t) * (v / C t) + 2 * (c - C t) := by
  have hv := l.hv; have hc := l.hc
  constructor
  · have : ∑ i ∈ range t, C t ≤ ∑ i ∈ range t, (m i ^ 2 + C i) :=
      sum_le_sum fun i hi => by nlinarith [sq_nonneg (m i), l.anti (mem_range.1 hi).le]
    rw [sum_const, card_range, nsmul_eq_mul] at this
    have : 0 < v / c := by positivity
    unfold B; linarith
  · have step : ∀ i ∈ range t, m i ^ 2 + C i ≤ a i ^ 2 + 1 / ((N - 1 - i : ℕ) : ℝ) * (v / C t) + 2 * (C i - C (i + 1)) := by
      intro i hi
      have hi := mem_range.1 hi
      have hh : (0 : ℝ) < ((N - 1 - i : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < N - 1 - i)
      have k := (l.settled i (by omega)).second_moment_le (l.pos i) hv hh (abs_nonneg _)
      rw [sq_abs, sq_abs, ← l.next i] at k
      have : v / (((N - 1 - i : ℕ) : ℝ) * C i) ≤ 1 / ((N - 1 - i : ℕ) : ℝ) * (v / C t) := by
        have h1 := l.pos t
        have h2 := l.anti hi.le
        rw [div_mul_div_comm, one_mul]; gcongr
      linarith
    have s := sum_le_sum step
    simp only [sum_add_distrib] at s
    rw [← sum_mul, ← mul_sum, sum_range_sub', l.start] at s
    have p := l.precision t
    unfold B H; simp only [sum_add_distrib]; linarith

omit l in
lemma B_step (t : ℕ) : B c v m C t + C t ≤ B c v m C (t + 1) := by
  unfold B; rw [sum_range_succ]; nlinarith [sq_nonneg (m t)]

/-- After one turn the ruler is at least `c`: through the first second moment, not through `v/c`. -/
lemma c_le_B {t : ℕ} (ht : 0 < t) : c ≤ B c v m C t := by
  have hv := l.hv; have hc := l.hc
  have : m 0 ^ 2 + C 0 ≤ ∑ i ∈ range t, (m i ^ 2 + C i) :=
    single_le_sum (f := fun i => m i ^ 2 + C i) (fun i _ => add_nonneg (sq_nonneg _) (l.pos i).le) (mem_range.2 ht)
  rw [l.start] at this
  have : 0 < v / c := by positivity
  unfold B; nlinarith [sq_nonneg (m 0)]

lemma G_pos {t : ℕ} (ht : 0 < t) : 0 < G c v m C t := by
  have := l.hv; have := l.hc.trans_le (l.c_le_B ht); unfold G; positivity

/-- What is left after the charge to the prior is within `K` of the ruler. -/
theorem part_le {t : ℕ} (ht : 0 < t) (htN : t < N) :
    max 0 (1 - 2 * (c - C t) / B c v m C t) * C t ≤ K N t * G c v m C t := by
  obtain ⟨b1, b2⟩ := l.two_sides htN
  have hv := l.hv; have hC := l.pos t; have hB := l.hc.trans_le (l.c_le_B ht); have hG := l.G_pos ht
  have hA : 0 < 1 + H N t := by linarith [H_nonneg N t]
  set b := B c v m C t with hb
  set g := max 0 (1 - 2 * (c - C t) / b) with hg
  set A := 1 + H N t
  have g0 : 0 ≤ g := le_max_left _ _
  have g1 : g ≤ 1 := max_le zero_le_one (by
    have : 0 ≤ 2 * (c - C t) / b := div_nonneg (by linarith [l.le_start t]) hB.le
    linarith)
  have gB : g * b ≤ A * (v / C t) := by
    rcases max_choice 0 (1 - 2 * (c - C t) / b) with h | h <;> rw [hg, h]
    · rw [zero_mul]; positivity
    · rw [sub_mul, div_mul_cancel₀ _ hB.ne']; linarith
  have gBC : g * b * C t ≤ A * v := by
    have := mul_le_mul_of_nonneg_right gB hC.le
    rwa [mul_assoc A, div_mul_cancel₀ _ hC.ne'] at this
  have root : g * C t * √(2 * v * t) ≤ √(2 * A) * v := by
    rw [← abs_of_nonneg (mul_nonneg (mul_nonneg g0 hC.le) (Real.sqrt_nonneg _)), ← Real.sqrt_sq_eq_abs,
      show √(2 * A) * v = √(2 * A * v ^ 2) by rw [Real.sqrt_mul (by positivity : 0 ≤ 2 * A) (v ^ 2), Real.sqrt_sq hv.le]]
    apply Real.sqrt_le_sqrt
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    calc (g * C t) ^ 2 * (2 * v * t) = 2 * v * (g * (g * (t * C t) * C t)) := by ring
      _ ≤ 2 * v * (1 * (g * b * C t)) := by gcongr
      _ ≤ 2 * v * (1 * (A * v)) := by gcongr
      _ = _ := by ring
  have hs : 0 < b + √(2 * v * t) := by positivity
  unfold G K
  rw [← hb, ← mul_div_assoc, le_div_iff₀ hs]
  calc g * C t * (b + √(2 * v * t)) = g * b * C t + g * C t * √(2 * v * t) := by ring
    _ ≤ A * v + √(2 * A) * v := add_le_add gBC root
    _ = _ := by ring

theorem charge_le {L : ℝ} (hL : 1 < L) {t : ℕ} (ht : 0 < t) (htN : t < N) :
    C t ≤ L * K N t * G c v m C t + C t * φ L c (B c v m C t + C t) := by
  have p := l.part_le ht htN
  have hC := l.pos t; have hcB := l.c_le_B ht; have hc := l.hc; have hB := hc.trans_le hcB
  set b := B c v m C t
  set g := max 0 (1 - 2 * (c - C t) / b)
  have g0 : 0 ≤ g := le_max_left _ _
  have key : 1 - φ L c (b + C t) ≤ L * g := by
    have h1 : (c - C t) / b ≤ c / (b + C t) := by
      rw [div_le_div_iff₀ hB (by positivity)]; nlinarith
    have h2 : 1 - 2 * (c - C t) / b ≤ g := le_max_right _ _
    have h3 : 1 - L * g ≤ 1 - L + 2 * L * c / (b + C t) := by
      have : 2 * L * c / (b + C t) = 2 * L * (c / (b + C t)) := by ring
      have : 2 * (c - C t) / b = 2 * ((c - C t) / b) := by ring
      nlinarith
    have : 1 - L * g ≤ φ L c (b + C t) := le_min (by nlinarith) (h3.trans (le_max_right _ _))
    linarith
  nlinarith [mul_le_mul_of_nonneg_right key hC.le, mul_le_mul_of_nonneg_left p (by linarith : (0 : ℝ) ≤ L)]

end SettledLife

section Charge
variable {L c : ℝ}

/-- Part of the area under `φ` between `2c`, where it leaves 1, and `2Lc/(L-1)`, where it reaches 0. -/
noncomputable def clampTo (L c x : ℝ) : ℝ := max (2 * c) (min x (2 * L * c / (L - 1)))
/-- The area under `φ` from `c` to `x`. -/
noncomputable def area (L c x : ℝ) : ℝ :=
  min x (2 * c) - c + ((1 - L) * (clampTo L c x - 2 * c) + 2 * L * c * Real.log (clampTo L c x / (2 * c)))

lemma area_step (hL : 1 < L) (hc : 0 < c) {x y : ℝ} (hcx : c ≤ x) (hxy : x ≤ y) : (y - x) * φ L c y ≤ area L c y - area L c x := by
  have hL0 : 0 < L - 1 := by linarith
  set X := 2 * L * c / (L - 1) with hX
  have hXm : X * (L - 1) = 2 * L * c := div_mul_cancel₀ _ hL0.ne'
  have hX2 : 2 * c ≤ X := by rw [hX, le_div_iff₀ hL0]; nlinarith
  have hy : 0 < y := by linarith
  set p := clampTo L c x with hp
  set q := clampTo L c y with hq
  have hp0 : 2 * c ≤ p := le_max_left _ _
  have hpq : p ≤ q := max_le_max_left _ (min_le_min_right _ hxy)
  have hq0 : 0 < q := by linarith
  have hp1 : 0 < p := by linarith
  have φ0 : 0 ≤ φ L c y := le_min zero_le_one (le_max_left _ _)
  have φ1 : φ L c y ≤ 1 := min_le_left _ _
  have hlog : (q - p) / q ≤ Real.log (q / (2 * c)) - Real.log (p / (2 * c)) := by
    rw [← Real.log_div (by positivity) (by positivity), show q / (2 * c) / (p / (2 * c)) = q / p by field_simp]
    have := Real.one_sub_inv_le_log_of_pos (div_pos hq0 hp1)
    rwa [inv_div, one_sub_div hq0.ne'] at this
  have mid : φ L c y * (q - p) ≤ (1 - L) * (q - p) + 2 * L * c * ((q - p) / q) := by
    rcases hpq.eq_or_lt with h | h
    · rw [h]; simp
    have : φ L c y ≤ 1 - L + 2 * L * c / q := by
      have hqX : q ≤ X := max_le hX2 (min_le_right _ _)
      have pos : 0 ≤ 1 - L + 2 * L * c / q := by
        have : L - 1 ≤ 2 * L * c / q := by rw [le_div_iff₀ hq0]; nlinarith
        linarith
      refine (min_le_right _ _).trans (max_le pos ?_)
      have : q ≤ y := by
        refine max_le ?_ (min_le_left _ _)
        by_contra hn; push Not at hn
        have : q = 2 * c := max_eq_left ((min_le_left _ _).trans hn.le)
        linarith
      gcongr
    calc φ L c y * (q - p) ≤ (1 - L + 2 * L * c / q) * (q - p) := mul_le_mul_of_nonneg_right this (by linarith)
      _ = _ := by ring
  have low : (min y (2 * c) - min x (2 * c)) * φ L c y ≤ min y (2 * c) - min x (2 * c) :=
    mul_le_of_le_one_right (sub_nonneg.2 (min_le_min_right _ hxy)) φ1
  have split : ∀ w, w = min w (2 * c) + (clampTo L c w - 2 * c) + (max w X - X) := by
    intro w
    unfold clampTo; rw [← hX]
    rcases le_total w (2 * c) with h1 | h1
    · rw [min_eq_left h1, min_eq_left (h1.trans hX2), max_eq_left h1, max_eq_right (h1.trans hX2)]; ring
    · rcases le_total w X with h2 | h2
      · rw [min_eq_right h1, min_eq_left h2, max_eq_right h1, max_eq_right h2]; ring
      · rw [min_eq_right h1, min_eq_right h2, max_eq_right hX2, max_eq_left h2]; ring
  have top : (max y X - max x X) * φ L c y ≤ 0 := by
    rcases le_total y X with h | h
    · rw [max_eq_right h, max_eq_right (hxy.trans h)]; simp
    · have : φ L c y = 0 := by
        have : 2 * L * c / y ≤ L - 1 := by rw [div_le_iff₀ hy]; nlinarith
        unfold φ; rw [max_eq_left (by linarith)]; simp
      rw [this]; simp
  have hm := mul_le_mul_of_nonneg_left hlog (by positivity : 0 ≤ 2 * L * c)
  have e : y - x = (min y (2 * c) - min x (2 * c)) + (q - p) + (max y X - max x X) := by
    have := split y; have := split x; linarith
  rw [e]; unfold area; rw [← hp, ← hq]
  nlinarith

lemma area_nonneg (hL : 1 < L) (hc : 0 < c) {x : ℝ} (hcx : c ≤ x) : 0 ≤ area L c x := by
  have h := area_step hL hc le_rfl hcx
  have φ0 : 0 ≤ φ L c x := le_min zero_le_one (le_max_left _ _)
  have : area L c c = 0 := by
    have : clampTo L c c = 2 * c := max_eq_left ((min_le_left _ _).trans (by linarith))
    unfold area; rw [this, min_eq_left (by linarith), div_self (by positivity)]; simp
  nlinarith [mul_nonneg (sub_nonneg.2 hcx) φ0]

lemma area_le (hL : 1 < L) (hc : 0 < c) {x : ℝ} (hcx : c ≤ x) : area L c x ≤ 2 * L * c * Real.log (L / (L - 1)) - c := by
  have hL0 : 0 < L - 1 := by linarith
  set X := 2 * L * c / (L - 1) with hX
  have hX2 : 2 * c ≤ X := by rw [hX, le_div_iff₀ hL0]; nlinarith
  have h1 := area_step hL hc hcx (le_max_left x X)
  have φ0 : 0 ≤ φ L c (max x X) := le_min zero_le_one (le_max_left _ _)
  have h2 : area L c (max x X) = 2 * L * c * Real.log (L / (L - 1)) - c := by
    have : clampTo L c (max x X) = X := by unfold clampTo; rw [← hX, min_eq_right (le_max_right _ _), max_eq_right hX2]
    unfold area
    rw [this, min_eq_right (hX2.trans (le_max_right _ _)), show X / (2 * c) = L / (L - 1) by rw [hX]; field_simp, hX]
    field_simp; ring
  nlinarith [mul_nonneg (sub_nonneg.2 (le_max_left x X)) φ0]

/-- Everything charged to the prior, over a whole life of any length. -/
theorem SettledLife.sum_charge_le {N : ℕ} {v : ℝ} {a m C : ℕ → ℝ} (l : SettledLife N c v a m C) (hL : 1 < L) (n : ℕ) :
    ∑ t ∈ range n, C (t + 1) * φ L c (B c v m C (t + 1) + C (t + 1)) ≤ 2 * L * c * Real.log (L / (L - 1)) - c := by
  have hc := l.hc
  have hB := fun t : ℕ => l.c_le_B (Nat.succ_pos t)
  have : ∑ t ∈ range n, C (t + 1) * φ L c (B c v m C (t + 1) + C (t + 1)) ≤ area L c (B c v m C (n + 1)) := by
    induction n with
    | zero => simpa using area_nonneg hL hc (hB 0)
    | succ n ih =>
      rw [sum_range_succ]
      have hC := l.pos (n + 1)
      have s1 := area_step hL hc (hB n) (by linarith : B c v m C (n + 1) ≤ B c v m C (n + 1) + C (n + 1))
      have s2 := SettledLife.B_step (c := c) (v := v) (m := m) (C := C) (n + 1)
      have hx : c ≤ B c v m C (n + 1) + C (n + 1) := by linarith [hB n]
      have s3 := area_step hL hc hx s2
      have φ0 : 0 ≤ φ L c (B c v m C (n + 1 + 1)) := le_min zero_le_one (le_max_left _ _)
      nlinarith [mul_nonneg (sub_nonneg.2 s2) φ0]
  exact this.trans (area_le hL hc (hB n))

end Charge

/-- The turns-left weights average exactly one. -/
lemma sum_H (n : ℕ) : ∑ t ∈ range n, H (n + 1) (t + 1) = n := by
  unfold H
  have : ∀ t ∈ range n, ∑ i ∈ range (t + 1), 1 / ((n + 1 - 1 - i : ℕ) : ℝ)
      = ∑ i ∈ range n, if i ≤ t then 1 / ((n - i : ℕ) : ℝ) else 0 := by
    intro t ht
    have ht := mem_range.1 ht
    rw [← sum_filter]
    refine sum_congr ?_ fun _ _ => by simp
    ext i; simp; omega
  rw [sum_congr rfl this, sum_comm]
  have : ∀ i ∈ range n, (∑ t ∈ range n, if i ≤ t then 1 / ((n - i : ℕ) : ℝ) else 0) = 1 := by
    intro i hi
    have hi := mem_range.1 hi
    have hc : #{t ∈ range n | i ≤ t} = n - i := by
      rw [show {t ∈ range n | i ≤ t} = Ico i n by ext t; simp; omega]; simp
    rw [← sum_filter, sum_const, hc, nsmul_eq_mul]
    have : ((n - i : ℕ) : ℝ) ≠ 0 := by exact_mod_cast (by omega : n - i ≠ 0)
    field_simp
  rw [sum_congr rfl this]; simp

lemma sum_K_le (n : ℕ) : ∑ t ∈ range n, K (n + 1) (t + 1) ≤ 4 * n := by
  have : ∀ t ∈ range n, K (n + 1) (t + 1) ≤ 5 / 2 + 3 / 2 * H (n + 1) (t + 1) := by
    intro t _
    have h0 := H_nonneg (n + 1) (t + 1)
    have hs := Real.sq_sqrt (by linarith : 0 ≤ 2 * (1 + H (n + 1) (t + 1)))
    unfold K; nlinarith [sq_nonneg (√(2 * (1 + H (n + 1) (t + 1))) - 2)]
  refine (sum_le_sum this).trans ?_
  rw [sum_add_distrib, ← mul_sum, sum_H]; simp; linarith

lemma K_mono (N : ℕ) : Monotone (K N) := by
  intro s t hst
  have : H N s ≤ H N t := sum_le_sum_of_subset_of_nonneg (range_mono hst) fun _ _ _ => by positivity
  unfold K; gcongr

/-- A growing weight against a falling one: the mean weight, at most 4, applies. -/
theorem sum_K_mul_le (n : ℕ) (f : ℕ → ℝ) (hf : Antitone f) (hf0 : ∀ t, 0 ≤ f t) :
    ∑ t ∈ range n, K (n + 1) (t + 1) * f t ≤ 4 * ∑ t ∈ range n, f t := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have ch : (n : ℝ) * ∑ t ∈ range n, K (n + 1) (t + 1) * f t ≤ (∑ t ∈ range n, K (n + 1) (t + 1)) * ∑ t ∈ range n, f t := by
    have h : ∑ i ∈ range n, ∑ j ∈ range n, (K (n + 1) (i + 1) - K (n + 1) (j + 1)) * (f i - f j) ≤ 0 :=
      sum_nonpos fun i _ => sum_nonpos fun j _ => by
        rcases le_total i j with h | h
        · exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 (K_mono _ (Nat.succ_le_succ h))) (sub_nonneg.2 (hf h))
        · exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.2 (K_mono _ (Nat.succ_le_succ h))) (sub_nonpos.2 (hf h))
    simp only [sub_mul, mul_sub, sum_sub_distrib, ← mul_sum, ← sum_mul, sum_const, card_range, nsmul_eq_mul] at h
    have e : ∑ x ∈ range n, K (n + 1) (x + 1) * (n * f x) = n * ∑ x ∈ range n, K (n + 1) (x + 1) * f x := by
      rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
    linarith
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have := mul_le_mul_of_nonneg_right (sum_K_le n) (sum_nonneg fun t (_ : t ∈ range n) => hf0 t)
  have : (n : ℝ) * ∑ t ∈ range n, K (n + 1) (t + 1) * f t ≤ n * (4 * ∑ t ∈ range n, f t) := by linarith
  exact le_of_mul_le_mul_left this hn'

/-- The decreasing sum of the lower side, against its integral. -/
lemma sum_pos_part_le {η v Z : ℝ} (hη : 0 < η) (hv : 0 < v) (hZ0 : 0 < Z) (n : ℕ) :
    ∑ t ∈ range n, max 0 (√(v / (2 * ((t + 1 : ℕ) : ℝ))) - η * v / Z) ≤ Z / (2 * η) := by
  set κ := η * v / Z with hκ
  have hκ0 : 0 ≤ κ := by positivity
  have root : ∀ n : ℕ, ∑ t ∈ range n, √(v / (2 * ((t + 1 : ℕ) : ℝ))) ≤ √(2 * v * n) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      refine (add_le_add ih le_rfl).trans ?_
      have hn : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
      set y := √(2 * v * ((n + 1 : ℕ) : ℝ)) with hy
      have hy0 : 0 < y := Real.sqrt_pos.2 (by positivity)
      have hy2 : y ^ 2 = 2 * v * ((n + 1 : ℕ) : ℝ) := Real.sq_sqrt (by positivity)
      have e : √(v / (2 * ((n + 1 : ℕ) : ℝ))) = v / y := by
        rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity), div_mul_div_comm, ← sq y, hy2]; field_simp
      have hle : v / y ≤ y := by rw [div_le_iff₀ hy0, ← sq, hy2]; push_cast; nlinarith [mul_nonneg hv.le (Nat.cast_nonneg (α := ℝ) n)]
      have : √(2 * v * n) ≤ y - v / y := by
        rw [Real.sqrt_le_left (sub_nonneg.2 hle)]
        have : (y - v / y) ^ 2 = y ^ 2 - 2 * v + (v / y) ^ 2 := by field_simp; ring
        rw [this, hy2]; push_cast; nlinarith [sq_nonneg (v / y)]
      rw [e]; linarith
  induction n with
  | zero => simp; positivity
  | succ n ih =>
    rcases le_or_gt (√(v / (2 * ((n + 1 : ℕ) : ℝ))) - κ) 0 with h | h
    · rw [sum_range_succ, max_eq_left h, add_zero]; exact ih
    · have : ∀ t ∈ range (n + 1), max 0 (√(v / (2 * ((t + 1 : ℕ) : ℝ))) - κ) = √(v / (2 * ((t + 1 : ℕ) : ℝ))) - κ := by
        intro t ht
        have ht := mem_range.1 ht
        have : √(v / (2 * ((n + 1 : ℕ) : ℝ))) ≤ √(v / (2 * ((t + 1 : ℕ) : ℝ))) := by gcongr; omega
        exact max_eq_right (by linarith)
      rw [sum_congr rfl this, sum_sub_distrib, sum_const, card_range, nsmul_eq_mul]
      have r := root (n + 1)
      have : √(2 * v * ((n + 1 : ℕ) : ℝ)) ≤ ((n + 1 : ℕ) : ℝ) * κ + Z / (2 * η) := by
        rw [Real.sqrt_le_left (by positivity)]
        have : ((n + 1 : ℕ) : ℝ) * κ * (Z / (2 * η)) = v * ((n + 1 : ℕ) : ℝ) / 2 := by rw [hκ]; field_simp
        nlinarith [sq_nonneg (((n + 1 : ℕ) : ℝ) * κ - Z / (2 * η))]
      linarith

/-- The ruler `f_t(θ)`: it does not depend on the agent. -/
noncomputable def f (c v : ℝ) (t : ℕ) (θ : ℝ) : ℝ := v / (v / c + t * θ ^ 2 + √(2 * v * t))

/-- The lower side along one life, summed. Exact play (`Z = 0`) needs no case of its own: the bound holds for every larger `Z`. -/
theorem Life.sum_lower {c v η θ : ℝ} {a C : ℕ → ℝ} (l : Life c v a C) (hη : 0 < η) (n : ℕ) :
    ∑ t ∈ range n, (f c v (t + 1) θ - (1 + η) * C (t + 1)) ≤ (∑ i ∈ range (n + 1), (a i - θ) ^ 2) / (2 * η) := by
  set Z := ∑ i ∈ range (n + 1), (a i - θ) ^ 2 with hZ
  have hZ0 : 0 ≤ Z := sum_nonneg fun _ _ => sq_nonneg _
  have : ∀ ε > 0, ∑ t ∈ range n, (f c v (t + 1) θ - (1 + η) * C (t + 1)) ≤ Z / (2 * η) + ε := by
    intro ε hε
    have hp : 0 < Z + 2 * η * ε := by positivity
    refine (sum_le_sum fun t ht => l.lower_pointwise (θ := θ) (Z := Z + 2 * η * ε) hη (Nat.succ_pos t) ?_).trans
      ((sum_pos_part_le hη l.hv hp n).trans_eq (by field_simp))
    have ht := mem_range.1 ht
    have : ∑ i ∈ range (t + 1), (a i - θ) ^ 2 ≤ Z :=
      sum_le_sum_of_subset_of_nonneg (range_mono (by omega)) fun _ _ _ => sq_nonneg _
    have : 0 ≤ 2 * η * ε := by positivity
    linarith
  exact le_of_forall_pos_le_add this

/-- The upper side along one life, summed. -/
theorem SettledLife.sum_upper {n : ℕ} {c v L : ℝ} {a m C : ℕ → ℝ} (l : SettledLife (n + 1) c v a m C) (hL : 1 < L) :
    ∑ t ∈ range n, C (t + 1) ≤ L * ∑ t ∈ range n, K (n + 1) (t + 1) * G c v m C (t + 1) + (2 * L * c * Real.log (L / (L - 1)) - c) := by
  have h := sum_le_sum fun t (ht : t ∈ range n) => l.charge_le hL (Nat.succ_pos t) (Nat.succ_lt_succ (mem_range.1 ht))
  rw [sum_add_distrib] at h
  have e : ∑ t ∈ range n, L * K (n + 1) (t + 1) * G c v m C (t + 1) = L * ∑ t ∈ range n, K (n + 1) (t + 1) * G c v m C (t + 1) := by
    rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
  have := l.sum_charge_le hL n
  linarith

lemma log_31_le : Real.log 31 ≤ 7 / 2 := by
  have h : Real.log ((31 : ℝ) ^ 2) ≤ 7 := by
    rw [Real.log_le_iff_le_exp (by norm_num)]
    have e : (2.7 : ℝ) ≤ Real.exp 1 := by
      have := Real.sum_le_exp_of_nonneg (zero_le_one (α := ℝ)) 5
      norm_num [Finset.sum_range_succ, Nat.factorial] at this ⊢; linarith
    calc (31 : ℝ) ^ 2 ≤ 2.7 ^ 7 := by norm_num
      _ ≤ Real.exp 1 ^ 7 := by gcongr
      _ = Real.exp 7 := by rw [← Real.exp_natCast_mul]; norm_num
  rw [Real.log_pow] at h; push_cast at h; linarith

/-- The constant. -/
theorem constant {c S Es Eb : ℝ} (hc : 0 ≤ c) (hb : 0 ≤ Eb) (up : Es ≤ 8 * (31 / 30) * S + 4 * (31 / 30) * c * Real.log 31)
    (low : S ≤ 29 / 12 * Eb - 7 / 4 * c) : Es ≤ 899 / 45 * Eb ∧ Es ≤ 20 * Eb := by
  have := mul_le_mul_of_nonneg_left log_31_le hc
  constructor <;> linarith

section Expectation
variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Jensen with nested pasts. Each `M i` is the mean of `X` given its own past; the `M i` may be adaptive and dependent. -/
theorem jensen {X : Ω → ℝ} {M : ℕ → Ω → ℝ} {F : ℕ → MeasurableSpace Ω} (hF : ∀ i, F i ≤ mΩ) (hX : Integrable X μ) (hX0 : ∀ ω, 0 ≤ X ω)
    (hM0 : ∀ i ω, 0 ≤ M i ω) (hM : ∀ i, StronglyMeasurable[F i] (M i)) (hcond : ∀ i, M i =ᵐ[μ] μ[X | F i])
    {b v : ℝ} (hb : 0 < b) (hv : 0 < v) {t : ℕ} (ht : 0 < t) :
    ∫ ω, v / (b + ∑ i ∈ range t, M i ω) ∂μ ≤ ∫ ω, v / (b + t * X ω) ∂μ := by
  have ht' : (0 : ℝ) < t := by exact_mod_cast ht
  set g : ℕ → Ω → ℝ := fun i ω => v / (b + t * M i ω) ^ 2 with hg
  have gm : ∀ i, StronglyMeasurable[F i] (g i) := fun i =>
    (((hM i).measurable.const_mul (t : ℝ)).const_add b |>.pow_const 2 |>.const_div v).stronglyMeasurable
  have gb : ∀ i ω, ‖g i ω‖ ≤ v / b ^ 2 := fun i ω => by
    have := mul_nonneg ht'.le (hM0 i ω)
    show ‖v / (b + t * M i ω) ^ 2‖ ≤ _
    rw [Real.norm_of_nonneg (by positivity)]
    gcongr; linarith
  have Mi : ∀ i, Integrable (M i) μ := fun i => integrable_condExp.congr (hcond i).symm
  have gX : ∀ i, Integrable (fun ω => g i ω * X ω) μ := fun i =>
    hX.bdd_mul ((gm i).mono (hF i)).aestronglyMeasurable (Filter.Eventually.of_forall (gb i))
  have gM : ∀ i, Integrable (fun ω => g i ω * M i ω) μ := fun i =>
    (Mi i).bdd_mul ((gm i).mono (hF i)).aestronglyMeasurable (Filter.Eventually.of_forall (gb i))
  have orth : ∀ i, ∫ ω, (g i ω * X ω - g i ω * M i ω) ∂μ = 0 := fun i => by
    rw [integral_sub (gX i) (gM i), sub_eq_zero, ← integral_condExp (hF i)]
    refine integral_congr_ae ?_
    filter_upwards [condExp_stronglyMeasurable_mul_of_bound (hF i) (gm i) hX _ (Filter.Eventually.of_forall (gb i)), hcond i] with ω h1 h2
    rw [h2]; exact h1
  have Sm : ∀ ω, 0 ≤ ∑ i ∈ range t, M i ω := fun ω => sum_nonneg fun i _ => hM0 i ω
  have point : ∀ ω, v / (b + ∑ i ∈ range t, M i ω) ≤ v / (b + t * X ω) + ∑ i ∈ range t, (g i ω * X ω - g i ω * M i ω) := by
    intro ω
    set S := ∑ i ∈ range t, M i ω with hS
    have tan : ∀ p q : ℝ, 0 < p → 0 < q → v / p - v / p ^ 2 * (q - p) ≤ v / q := fun p q hp hq => by
      have : v / q - (v / p - v / p ^ 2 * (q - p)) = v * (q - p) ^ 2 / (p ^ 2 * q) := by field_simp; ring
      have : 0 ≤ v * (q - p) ^ 2 / (p ^ 2 * q) := by positivity
      linarith
    have hs : 0 < b + S := by linarith [Sm ω]
    have each : ∀ i ∈ range t, v / (b + S) - v / (b + S) ^ 2 * (t * M i ω - S) - t * (g i ω * X ω - g i ω * M i ω) ≤ v / (b + t * X ω) := by
      intro i _
      have hm : 0 < b + t * M i ω := by linarith [mul_nonneg ht'.le (hM0 i ω)]
      have hx : 0 < b + t * X ω := by linarith [mul_nonneg ht'.le (hX0 ω)]
      have h1 := tan _ _ hs hm
      have h2 := tan _ _ hm hx
      have : t * (g i ω * X ω - g i ω * M i ω) = v / (b + t * M i ω) ^ 2 * (b + t * X ω - (b + t * M i ω)) := by simp only [hg]; ring
      have : v / (b + S) ^ 2 * (t * M i ω - S) = v / (b + S) ^ 2 * (b + t * M i ω - (b + S)) := by ring
      linarith
    have h := sum_le_sum each
    rw [sum_sub_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, sum_sub_distrib, ← mul_sum, ← hS] at h
    simp only [sum_const, card_range, nsmul_eq_mul, sub_self, mul_zero, sub_zero] at h
    rw [← mul_sub] at h
    linarith [le_of_mul_le_mul_left h ht']
  have fi : Integrable (fun ω => v / (b + t * X ω)) μ := by
    refine Integrable.of_bound (C := v / b) ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · exact ((hX.aemeasurable.const_mul (t : ℝ)).const_add b |>.const_div v).aestronglyMeasurable
    · have := mul_nonneg ht'.le (hX0 ω)
      rw [Real.norm_of_nonneg (by positivity)]; gcongr; linarith
  have oi : ∀ i ∈ range t, Integrable (fun ω => g i ω * X ω - g i ω * M i ω) μ := fun i _ => (gX i).sub (gM i)
  have gi : Integrable (fun ω => v / (b + ∑ i ∈ range t, M i ω)) μ := by
    refine Integrable.of_bound (C := v / b) ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · have : AEMeasurable (fun ω => ∑ i ∈ range t, M i ω) μ := by
        have := (integrable_finsetSum (range t) fun i _ => Mi i).aemeasurable
        simpa using this
      exact (this.const_add b |>.const_div v).aestronglyMeasurable
    · have := Sm ω
      rw [Real.norm_of_nonneg (by positivity)]; gcongr; linarith
  calc _ ≤ ∫ ω, (v / (b + t * X ω) + ∑ i ∈ range t, (g i ω * X ω - g i ω * M i ω)) ∂μ :=
        integral_mono gi (fi.add (integrable_finsetSum _ oi)) point
    _ = _ := by rw [integral_add fi (integrable_finsetSum _ oi), integral_finsetSum _ oi, sum_congr rfl fun i _ => orth i]; simp

end Expectation

/-- **The ratio.** `μ` carries lives of the settled rule, `ν` lives of any other agent, both of `n + 1` turns on the same prior.
Taken from Gaussian conditioning, as hypotheses:
`second_moment`: `m² + C` is the mean of `θ²` given the past; `settled_cost`: the mean squared error of an act is its distance to the mean plus `C`;
`other_cost`: no act of the other agent has less mean squared error than its variance `C'`. -/
theorem settled_le_twenty {Ω Ω' : Type*} [mΩ : MeasurableSpace Ω] [MeasurableSpace Ω'] {μ : Measure Ω} {ν : Measure Ω'}
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] {n : ℕ} {c v : ℝ}
    {θ : Ω → ℝ} {a m C : ℕ → Ω → ℝ} {F : ℕ → MeasurableSpace Ω} {θ' : Ω' → ℝ} {a' C' : ℕ → Ω' → ℝ}
    (life : ∀ ω, SettledLife (n + 1) c v (a · ω) (m · ω) (C · ω)) (life' : ∀ ω, Life c v (a' · ω) (C' · ω))
    (same_prior : ProbabilityTheory.IdentDistrib θ θ' μ ν) (hθ : Integrable (fun ω => θ ω ^ 2) μ)
    (hF : ∀ i, F i ≤ mΩ) (hm : ∀ i, StronglyMeasurable[F i] (m i)) (hC : ∀ i, StronglyMeasurable[F i] (C i))
    (hC' : ∀ i, AEStronglyMeasurable (C' i) ν) (hZ' : ∀ i, Integrable (fun ω => (a' i ω - θ' ω) ^ 2) ν)
    (second_moment : ∀ i, (fun ω => m i ω ^ 2 + C i ω) =ᵐ[μ] μ[fun ω => θ ω ^ 2 | F i])
    (settled_cost : ∀ i < n + 1, ∫ ω, (a i ω - θ ω) ^ 2 ∂μ = ∫ ω, ((a i ω - m i ω) ^ 2 + C i ω) ∂μ)
    (other_cost : ∀ i < n + 1, ∫ ω, C' i ω ∂ν ≤ ∫ ω, (a' i ω - θ' ω) ^ 2 ∂ν) :
    ∑ i ∈ range (n + 1), ∫ ω, (a i ω - θ ω) ^ 2 ∂μ ≤ 20 * ∑ i ∈ range (n + 1), ∫ ω, (a' i ω - θ' ω) ^ 2 ∂ν := by
  obtain ⟨ω₀⟩ : Nonempty Ω := by
    by_contra h; rw [not_nonempty_iff] at h
    have := measure_univ (μ := μ); simp [Measure.eq_zero_of_isEmpty] at this
  have hc : 0 < c := (life ω₀).hc
  have hv : 0 < v := (life ω₀).hv
  have fm : ∀ t, Measurable (f c v t) := fun t => by unfold f; fun_prop
  have fpos : ∀ t x, 0 ≤ f c v t x := fun t x => by unfold f; positivity
  have fle : ∀ t x, ‖f c v t x‖ ≤ c := fun t x => by
    rw [Real.norm_of_nonneg (fpos t x)]; unfold f
    calc v / (v / c + t * x ^ 2 + √(2 * v * t)) ≤ v / (v / c) := by
          gcongr; have : 0 ≤ t * x ^ 2 + √(2 * v * t) := by positivity
          linarith
      _ = c := by field_simp
  have f_i : ∀ t, Integrable (fun ω => f c v t (θ ω)) μ := fun t =>
    Integrable.of_bound ((fm t).comp_aemeasurable same_prior.aemeasurable_fst).aestronglyMeasurable c (Filter.Eventually.of_forall fun _ => fle t _)
  have f_i' : ∀ t, Integrable (fun ω => f c v t (θ' ω)) ν := fun t =>
    Integrable.of_bound ((fm t).comp_aemeasurable same_prior.aemeasurable_snd).aestronglyMeasurable c (Filter.Eventually.of_forall fun _ => fle t _)
  have same : ∀ t, ∫ ω, f c v t (θ ω) ∂μ = ∫ ω, f c v t (θ' ω) ∂ν := fun t => (same_prior.comp (fm t)).integral_eq
  have C_i : ∀ i, Integrable (C i) μ := fun i =>
    Integrable.of_bound ((hC i).mono (hF i)).aestronglyMeasurable c (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_of_nonneg ((life ω).pos i).le]; exact (life ω).le_start i)
  have C_i' : ∀ i, Integrable (C' i) ν := fun i =>
    Integrable.of_bound (hC' i) c (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_of_nonneg ((life' ω).pos i).le]; exact (life' ω).le_start i)
  set S := ∑ t ∈ range n, ∫ ω, f c v (t + 1) (θ ω) ∂μ with hS
  -- the other agent
  have low : S ≤ 29 / 12 * ∑ i ∈ range (n + 1), ∫ ω, (a' i ω - θ' ω) ^ 2 ∂ν - 7 / 4 * c := by
    have h := integral_mono (μ := ν)
      (integrable_finsetSum (range n) fun t _ => (f_i' (t + 1)).sub ((C_i' (t + 1)).const_mul (1 + 3 / 4)))
      ((integrable_finsetSum (range (n + 1)) fun i _ => hZ' i).div_const (2 * (3 / 4)))
      (fun ω => by simpa using (life' ω).sum_lower (θ := θ' ω) (η := 3 / 4) (by norm_num) n)
    rw [integral_finsetSum _ fun t _ => (f_i' (t + 1)).sub ((C_i' (t + 1)).const_mul (1 + 3 / 4)), integral_div,
      integral_finsetSum _ fun i _ => hZ' i] at h
    have e : ∀ t ∈ range n, ∫ ω, (f c v (t + 1) (θ' ω) - (1 + 3 / 4) * C' (t + 1) ω) ∂ν
        = ∫ ω, f c v (t + 1) (θ ω) ∂μ - (1 + 3 / 4) * ∫ ω, C' (t + 1) ω ∂ν := fun t _ => by
      rw [integral_sub (f_i' _) ((C_i' _).const_mul _), integral_const_mul, same]
    have h' := (sum_congr rfl e).symm.trans_le h
    rw [sum_sub_distrib, ← mul_sum, ← hS] at h'
    have k := sum_le_sum fun i (hi : i ∈ range (n + 1)) => other_cost i (mem_range.1 hi)
    rw [sum_range_succ', show ∫ ω, C' 0 ω ∂ν = c by simp [fun ω => (life' ω).start]] at k
    have fin : ∀ s A Z : ℝ, s - (1 + 3 / 4) * A ≤ Z / (2 * (3 / 4)) → A + c ≤ Z → s ≤ 29 / 12 * Z - 7 / 4 * c := fun s A Z h1 h2 => by
      have e : Z / (2 * (3 / 4)) = 2 / 3 * Z := by ring
      rw [e] at h1; linarith
    exact fin _ _ _ h' k
  -- the settled rule
  have G_i : ∀ t, Integrable (fun ω => G c v (m · ω) (C · ω) (t + 1)) μ := fun t => by
    refine Integrable.of_bound (C := c) ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · have h1 : ∀ i, Measurable (m i) := fun i => ((hm i).mono (hF i)).measurable
      have h2 : ∀ i, Measurable (C i) := fun i => ((hC i).mono (hF i)).measurable
      refine Measurable.aestronglyMeasurable ?_
      unfold G B; fun_prop
    · have l := life ω
      have hs : 0 ≤ ∑ i ∈ range (t + 1), (m i ω ^ 2 + C i ω) := sum_nonneg fun i _ => add_nonneg (sq_nonneg _) (l.pos i).le
      rw [Real.norm_of_nonneg (l.G_pos (Nat.succ_pos t)).le]; unfold G B
      calc v / (v / c + ∑ i ∈ range (t + 1), (m i ω ^ 2 + C i ω) + √(2 * v * ((t + 1 : ℕ) : ℝ))) ≤ v / (v / c) := by
            gcongr; have := Real.sqrt_nonneg (2 * v * ((t + 1 : ℕ) : ℝ)); linarith
        _ = c := by field_simp
  have Gf : ∀ t, ∫ ω, G c v (m · ω) (C · ω) (t + 1) ∂μ ≤ ∫ ω, f c v (t + 1) (θ ω) ∂μ := fun t => by
    have j := jensen (μ := μ) (F := F) (X := fun ω => θ ω ^ 2) (M := fun i ω => m i ω ^ 2 + C i ω) hF hθ (fun _ => sq_nonneg _)
      (fun i ω => add_nonneg (sq_nonneg _) ((life ω).pos i).le) (fun i => ((hm i).pow 2).add (hC i)) second_moment
      (b := v / c + √(2 * v * ((t + 1 : ℕ) : ℝ))) (v := v) (by positivity) hv (Nat.succ_pos t)
    unfold G B f
    simpa only [add_right_comm] using j
  have f_anti : Antitone fun t => ∫ ω, f c v (t + 1) (θ ω) ∂μ := fun s t hst =>
    integral_mono (f_i _) (f_i _) fun ω => by
      show f c v (t + 1) (θ ω) ≤ f c v (s + 1) (θ ω)
      unfold f; gcongr
  have up1 : ∑ t ∈ range n, ∫ ω, C (t + 1) ω ∂μ ≤ 31 / 30 * (4 * S) + (2 * (31 / 30) * c * Real.log 31 - c) := by
    have KG : ∀ t ∈ range n, Integrable (fun ω => K (n + 1) (t + 1) * G c v (m · ω) (C · ω) (t + 1)) μ := fun t _ => (G_i t).const_mul _
    have h := integral_mono (μ := μ) (integrable_finsetSum (range n) fun t _ => C_i (t + 1))
      (((integrable_finsetSum (range n) KG).const_mul (31 / 30)).add (integrable_const (2 * (31 / 30) * c * Real.log 31 - c)))
      (fun ω => by
        have := (life ω).sum_upper (L := 31 / 30) (by norm_num)
        rw [show (31 / 30 : ℝ) / (31 / 30 - 1) = 31 by norm_num] at this
        simpa using this)
    simp only [Pi.add_apply] at h
    rw [integral_finsetSum _ fun t _ => C_i (t + 1), integral_add ((integrable_finsetSum _ KG).const_mul _) (integrable_const _),
      integral_const_mul, integral_finsetSum _ KG] at h
    simp only [integral_const_mul, integral_const, probReal_univ, one_smul] at h
    have h2 : ∑ t ∈ range n, K (n + 1) (t + 1) * ∫ ω, G c v (m · ω) (C · ω) (t + 1) ∂μ
        ≤ ∑ t ∈ range n, K (n + 1) (t + 1) * ∫ ω, f c v (t + 1) (θ ω) ∂μ :=
      sum_le_sum fun t _ => mul_le_mul_of_nonneg_left (Gf t) (by have := H_nonneg (n + 1) (t + 1); unfold K; positivity)
    have h3 := sum_K_mul_le n _ f_anti fun t => integral_nonneg fun ω => fpos _ _
    linarith
  have cost : ∀ i ∈ range (n + 1), ∫ ω, (a i ω - θ ω) ^ 2 ∂μ ≤ 2 * ∫ ω, C i ω ∂μ := fun i hi => by
    rw [settled_cost i (mem_range.1 hi), ← integral_const_mul]
    refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun ω => add_nonneg (sq_nonneg _) ((life ω).pos i).le) ((C_i i).const_mul 2)
      (Filter.Eventually.of_forall fun ω => ?_)
    have := (life ω).sq_sub_le (mem_range.1 hi)
    show (a i ω - m i ω) ^ 2 + C i ω ≤ 2 * C i ω
    linarith
  have up : ∑ i ∈ range (n + 1), ∫ ω, (a i ω - θ ω) ^ 2 ∂μ ≤ 8 * (31 / 30) * S + 4 * (31 / 30) * c * Real.log 31 := by
    refine (sum_le_sum cost).trans ?_
    rw [← mul_sum, sum_range_succ', show ∫ ω, C 0 ω ∂μ = c by simp [fun ω => (life ω).start]]
    linarith
  exact (constant hc.le (sum_nonneg fun i _ => integral_nonneg fun ω => sq_nonneg _) up low).2

end BamdpSettled

#print axioms BamdpSettled.exists_unique_settled
#print axioms BamdpSettled.Settled.second_moment_le
#print axioms BamdpSettled.SettledLife.sum_charge_le
#print axioms BamdpSettled.Life.sum_lower
#print axioms BamdpSettled.jensen
#print axioms BamdpSettled.settled_le_twenty
