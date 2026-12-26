import BamdpNearBestMoves
import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# A walking body that is thrown back: any agent loses `d Y √N`, one agent is near that

Beside `UntilWrongBest.ratio_moved` this has one thing more: **losses are against who is told in the same body**, who itself never comes to rest and loses `~ N q / s` against 1 an act. There all losses are against 1 an act.

**The body** (`walk`). Places are the points of the unit ball in `d = 2 m` numbers. An act names the next place, which is reached if it is within `s`. With chance `q` at each act the body is thrown back to the middle. A place `g` pays `g · v` in the mean, seen as `Y` or `- Y`. `v` and its prior are those of `BamdpNearBest`. Moves are known, `v` isn't, and the best act hangs on both `v` and the place.

* `walk_floor`: any agent loses `7 √3 / 160 · d Y √N` in the mean over the prior, for `N ≥ 3 d² Y²`. `walk_dear` puts the body under `NearBestMoves.Dear`.
* `ratio`: in every world the agent `seeks` loses at most `55` times what any agent does in the mean, and `15 d / s`. No logs. It walks to each axis, asks there `Y √N` times, and then walks out where its sums point.
* `told_walks`: who is told earns `out`, by walking straight out. `stays`: who stays in the middle earns nothing.

**Chance in the moves isn't enough to be taught.** This body is thrown about and still the floor is `√N`: it is thrown to the middle, where all worlds look alike, and its way back to `v` shows nothing across. In `BamdpNearBestMoves` it is thrown across, and `log N` is enough.

What it does not say.
* `64 q ≤ s` and `64 ≤ s N`: falls are rare beside the time it takes to walk back.
* The body is round, with nothing in the way, so no hard plan is tested. Pay is linear in the place and `|v| = 1` is known.
* The agent has two phases and is told `Y`, `N` and `s`.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace NearBestWalk
open Ladder LossyMemory Account HeldPlan NearBest NearBestMoves

/-! ### A body that walks and is thrown back -/

section Length
variable {k : Type*} [Fintype k]

/-- Length. -/
noncomputable def len (x : k → ℝ) : ℝ := √(x ⬝ᵥ x)

lemma len_norm (x : k → ℝ) : len x = ‖WithLp.toLp 2 x‖ := by
  rw [len, EuclideanSpace.norm_eq]; congr 1; simp [dotProduct, sq]

lemma len_nonneg (x : k → ℝ) : 0 ≤ len x := Real.sqrt_nonneg _
lemma len_sq (x : k → ℝ) : len x ^ 2 = x ⬝ᵥ x := Real.sq_sqrt (dot_nonneg x)
lemma len_add (x y : k → ℝ) : len (x + y) ≤ len x + len y := by simp only [len_norm, WithLp.toLp_add]; exact norm_add_le _ _
lemma len_smul (c : ℝ) (x : k → ℝ) : len (c • x) = |c| * len x := by simp only [len_norm, WithLp.toLp_smul, norm_smul, Real.norm_eq_abs]
lemma len_zero : len (0 : k → ℝ) = 0 := by simp [len]
lemma len_eq_zero {x : k → ℝ} (h : len x = 0) : x = 0 := by
  have := len_sq x; rw [h] at this; exact dotProduct_self_eq_zero.1 (by linarith)
lemma ball_len (x : Ball k) : len x.1 ≤ 1 := Real.sqrt_le_one.2 x.2
lemma len_ball {x : k → ℝ} (h : len x ≤ 1) : x ⬝ᵥ x ≤ 1 := by rw [← len_sq]; exact pow_le_one₀ (len_nonneg x) h
lemma dot_len (x v : k → ℝ) (hv : v ⬝ᵥ v = 1) : x ⬝ᵥ v ≤ len x := by
  have h := dot_nonneg (x - len x • v)
  simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, hv, dotProduct_comm v x, ← len_sq x] at h
  rcases (len_nonneg x).eq_or_lt with e | e
  · rw [len_eq_zero e.symm]; simp [len]
  · exact le_of_mul_le_mul_left (by linarith) e
lemma dot_abs (x : Ball k) {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) : |x.1 ⬝ᵥ v| ≤ 1 := by
  have h2 := dot_nonneg (x.1 - v)
  have h3 := dot_nonneg (x.1 + v)
  simp only [sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add, dotProduct_comm v] at h2 h3
  exact abs_le.2 ⟨by linarith [x.2], by linarith [x.2]⟩
end Length

section Walk
variable {k H : Type*} [Fintype k]

/-- The middle. -/
def mid : Ball k := ⟨0, by simp⟩

open Classical in
/-- **The body.** A place is a point of the ball. An act names the next place, and the body steps there if it is within `s`; if not it stays. But with chance `q` it is thrown back to the middle. -/
noncomputable def walk (k : Type*) [Fintype k] {s q : ℝ} (hq : 0 ≤ q) (hq1 : q ≤ 1) : Map (Ball k) (Ball k) Bool where
  c _ _ x := if x then q else 1 - q
  go g a x := if x then mid else if len (a.1 - g.1) ≤ s then a else g
  nn _ _ x := by split_ifs <;> linarith
  one _ _ := by simp

/-- What who is told earns in `n` acts from a point `ρ` of the way out. -/
noncomputable def out (s q : ℝ) : ℕ → ℝ → ℝ
  | 0, _ => 0
  | n + 1, ρ => ρ + (q * out s q n 0 + (1 - q) * out s q n (min 1 (ρ + s)))

variable {s q : ℝ} (hs : 0 < s) (hs1 : s ≤ 1) (hq : 0 ≤ q) (hq1 : q ≤ 1)

include hq hq1 in
lemma out_mono : ∀ n {ρ ρ' : ℝ}, ρ ≤ ρ' → out s q n ρ ≤ out s q n ρ'
  | 0, _, _, _ => le_rfl
  | n + 1, ρ, ρ', h => by
    have h1 := mul_le_mul_of_nonneg_left (out_mono n (min_le_min_left 1 (add_le_add_left h s))) (sub_nonneg.2 hq1)
    rw [out, out]; linarith

include hq hq1 in
lemma out_le : ∀ n {ρ : ℝ}, ρ ≤ 1 → out s q n ρ ≤ n
  | 0, _, _ => by simp [out]
  | n + 1, ρ, h => by
    have h1 := mul_le_mul_of_nonneg_left (out_le n (min_le_left 1 (ρ + s))) (sub_nonneg.2 hq1)
    have h2 := mul_le_mul_of_nonneg_left (out_le n zero_le_one) hq
    rw [out]; push_cast; linarith

include hq hq1 in
lemma out_next : ∀ n {ρ : ℝ}, ρ ≤ 1 → out s q (n + 1) ρ ≤ 1 + out s q n ρ
  | 0, _, h => by simp [out, h]
  | n + 1, ρ, h => by
    have h1 := mul_le_mul_of_nonneg_left (out_next n (min_le_left 1 (ρ + s))) (sub_nonneg.2 hq1)
    have h2 := mul_le_mul_of_nonneg_left (out_next n zero_le_one) hq
    rw [show out s q (n + 1 + 1) ρ = ρ + (q * out s q (n + 1) 0 + (1 - q) * out s q (n + 1) (min 1 (ρ + s))) from rfl, show out s q (n + 1) ρ = ρ + (q * out s q n 0 + (1 - q) * out s q n (min 1 (ρ + s))) from rfl]; linarith

include hs hs1 hq hq1 in
/-- It lacks the way out once, and once again for each time it is thrown. -/
lemma out_lack : ∀ n {ρ : ℝ}, 0 ≤ ρ → ρ ≤ 1 → n - out s q n ρ ≤ (1 - ρ) / s + n * (q / s)
  | 0, ρ, _, h => by simp [out]; exact div_nonneg (by linarith) hs.le
  | n + 1, ρ, h0, h => by
    have h1 := mul_le_mul_of_nonneg_left (out_lack n (le_min zero_le_one (by linarith)) (min_le_left 1 (ρ + s))) (sub_nonneg.2 hq1)
    have h2 := mul_le_mul_of_nonneg_left (out_lack n le_rfl zero_le_one) hq
    have h3 : (1 - ρ) + (1 - min 1 (ρ + s)) / s ≤ (1 - ρ) / s := by
      rw [← le_sub_iff_add_le', ← sub_nonneg, show (1 - ρ) / s - (1 - ρ) - (1 - min 1 (ρ + s)) / s = ((1 - ρ) - (1 - ρ) * s - (1 - min 1 (ρ + s))) / s by field_simp]
      refine div_nonneg ?_ hs.le
      rcases le_total 1 (ρ + s) with e | e
      · rw [min_eq_left e]; nlinarith
      · rw [min_eq_right e]; nlinarith
    have h4 : 0 ≤ (1 - min 1 (ρ + s)) / s := div_nonneg (by linarith [min_le_left 1 (ρ + s)]) hs.le
    have h5 := mul_nonneg hq h4
    have e : q * ((1 - 0) / s) = q / s := by ring
    rw [mul_add, e] at h2
    rw [out]; push_cast; linarith

variable {Y : ℝ} (hY : 2 ≤ Y)

/-- What a place pays: how far out it is along `v`. -/
def pay (v : k → ℝ) (g _a : Ball k) : ℝ := g.1 ⬝ᵥ v

include hY in
lemma pay_ok {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) (g a : Ball k) : |pay v g a| ≤ Y / 2 := (dot_abs g hv).trans (by linarith)

/-- The life of a body that walks, with any record. -/
noncomputable def walks {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) (s : ℝ) (b : H → Ball k) (nx : H → Ball k → Bool × Bool → H) : Life H (Ball k) (Bool × Bool) :=
  lives (seen (walk k (s := s) hq hq1) (two_pos.trans_le hY) (pay_ok hY hv)) b nx

lemma walks_step {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) {b : H → Ball k} {nx : H → Ball k → Bool × Bool → H} (σ : ℕ → H → Ball k) (n h) : earn (walks hq hq1 hY hv s b nx) σ (n + 1) h =
    (b h).1 ⬝ᵥ v + ∑ o, (seen (walk k (s := s) hq hq1) (two_pos.trans_le hY) (pay_ok hY hv)).p (b h) (σ n h) o * earn (walks hq hq1 hY hv s b nx) σ n (nx h (σ n h) o) := earn_step _ _ σ n h

lemma walks_mean {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) (g a : Ball k) (F : Ball k → ℝ) : ∑ o, (seen (walk k (s := s) hq hq1) (two_pos.trans_le hY) (pay_ok hY hv)).p g a o * F ((walk k (s := s) hq hq1).go g a o.1) =
    q * F mid + (1 - q) * F ((walk k (s := s) hq hq1).go g a false) := by
  have := (seen (walk k (s := s) hq hq1) (two_pos.trans_le hY) (pay_ok hY hv)).moves g a F
  refine Eq.trans this ?_
  rw [Fintype.sum_bool]; simp [walk]

lemma between {x u : k → ℝ} {θ : ℝ} (h0 : 0 ≤ θ) (h1 : θ ≤ 1) (hx : len x ≤ 1) (hu : len u ≤ 1) : len (x + θ • (u - x)) ≤ 1 := by
  rw [show x + θ • (u - x) = (1 - θ) • x + θ • u by rw [smul_sub, sub_smul, one_smul]; abel]
  refine (len_add _ _).trans ?_
  rw [len_smul, len_smul, abs_of_nonneg h0, abs_of_nonneg (by linarith : 0 ≤ 1 - θ)]
  nlinarith [len_nonneg x, len_nonneg u]

include hs in
lemma part {x u : k → ℝ} (h : ¬len (u - x) ≤ s) : 0 ≤ s / len (u - x) ∧ s / len (u - x) ≤ 1 := by
  have := hs.trans (not_le.1 h)
  exact ⟨div_nonneg hs.le this.le, (div_le_one this).2 (not_le.1 h).le⟩

open Classical in
/-- A step towards `u`, `s` long, or to `u` itself. -/
noncomputable def toward (hs : 0 < s) (x u : Ball k) : Ball k := if h : len (u.1 - x.1) ≤ s then u else ⟨x.1 + (s / len (u.1 - x.1)) • (u.1 - x.1), len_ball (between (part hs h).1 (part hs h).2 (ball_len x) (ball_len u))⟩

lemma toward_go (x u : Ball k) : (walk k (s := s) hq hq1).go x (toward hs x u) false = toward hs x u := by
  have : len ((toward hs x u).1 - x.1) ≤ s := by
    unfold toward
    split_ifs with h
    · exact h
    · have h1 := hs.trans (not_le.1 h)
      simp only [add_sub_cancel_left]; rw [len_smul, abs_of_nonneg (part hs h).1, div_mul_cancel₀ _ h1.ne']
  simp only [walk, Bool.false_eq_true, ite_false]; exact ite_eq_left this

/-- Along the way out. -/
lemma toward_ray {x u : Ball k} (hu : len u.1 = 1) {ρ : ℝ} (h1 : ρ ≤ 1) (hx : x.1 = ρ • u.1) : (toward hs x u).1 = min 1 (ρ + s) • u.1 := by
  have e : u.1 - x.1 = (1 - ρ) • u.1 := by rw [hx, sub_smul, one_smul]
  have l : len (u.1 - x.1) = 1 - ρ := by rw [e, len_smul, hu, mul_one, abs_of_nonneg (by linarith)]
  unfold toward
  split_ifs with h
  · rw [min_eq_left (by linarith), one_smul]
  · have h2 : 0 < 1 - ρ := by linarith
    simp only [l] at h ⊢
    rw [min_eq_right (by linarith), e, hx, smul_smul, div_mul_cancel₀ _ h2.ne', ← add_smul]

/-- Off it: there, or `s` nearer. -/
lemma toward_off (x u : Ball k) : toward hs x u = u ∨ len (u.1 - (toward hs x u).1) = len (u.1 - x.1) - s := by
  unfold toward
  split_ifs with h
  · exact .inl rfl
  · right
    have h1 := hs.trans (not_le.1 h)
    simp only
    rw [show u.1 - (x.1 + (s / len (u.1 - x.1)) • (u.1 - x.1)) = (1 - s / len (u.1 - x.1)) • (u.1 - x.1) by rw [sub_smul, one_smul]; abel, len_smul, abs_of_nonneg (by linarith [(part hs h).2])]
    field_simp

variable {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) {b : H → Ball k} {nx : H → Ball k → Bool × Bool → H} (hb : ∀ h a o, b (nx h a o) = (walk k (s := s) hq hq1).go (b h) a o.1)

include hs hb in
/-- **Who walks out along `u` for good** earns `u · v` of what who is told earns. -/
theorem along {σ : ℕ → H → Ball k} {u : Ball k} (hu : len u.1 = 1) {I : H → Prop} (hI : ∀ h a o, I h → I (nx h a o)) (hσ : ∀ n h, I h → σ n h = toward hs (b h) u) : ∀ n h ρ, I h → 0 ≤ ρ → ρ ≤ 1 → (b h).1 = ρ • u.1 →
    earn (walks hq hq1 hY hv s b nx) σ n h = u.1 ⬝ᵥ v * out s q n ρ
  | 0, h, ρ, _, _, _, _ => by simp [earn, out]
  | n + 1, h, ρ, hh, h0, h1, hx => by
    rw [walks_step]
    have e1 : ∀ o, (seen (walk k (s := s) hq hq1) (two_pos.trans_le hY) (pay_ok hY hv)).p (b h) (σ n h) o * earn (walks hq hq1 hY hv s b nx) σ n (nx h (σ n h) o) =
        (seen (walk k (s := s) hq hq1) (two_pos.trans_le hY) (pay_ok hY hv)).p (b h) (σ n h) o * (u.1 ⬝ᵥ v * out s q n (if o.1 then 0 else min 1 (ρ + s))) := fun o => by
      congr 1
      have h2 : (b (nx h (σ n h) o)).1 = (if o.1 then (0 : ℝ) else min 1 (ρ + s)) • u.1 := by
        rw [hb, hσ n h hh]
        rcases o with ⟨x, y⟩
        cases x
        · rw [toward_go]; simp only [Bool.false_eq_true, ite_false]; exact toward_ray hs hu h1 hx
        · simp [walk, mid]
      refine along hu hI hσ n _ _ (hI _ _ _ hh) ?_ ?_ h2
      · split_ifs; exacts [le_rfl, le_min zero_le_one (by linarith)]
      · split_ifs; exacts [zero_le_one, min_le_left _ _]
    rw [sum_congr rfl fun o _ => e1 o, Fintype.sum_prod_type, Fintype.sum_bool, Fintype.sum_bool, Fintype.sum_bool, hx, smul_dotProduct, smul_eq_mul, out]
    simp only [seen, walk, ite_true, Bool.false_eq_true, ite_false]; ring

include hs hs1 hb in
/-- And from off that way, the way there at most. -/
theorem off_way {σ : ℕ → H → Ball k} {u : Ball k} (hu : len u.1 = 1) (hc : 0 ≤ u.1 ⬝ᵥ v) {I : H → Prop} (hI : ∀ h a o, I h → I (nx h a o)) (hσ : ∀ n h, I h → σ n h = toward hs (b h) u) : ∀ n h, I h →
    out s q n 0 - earn (walks hq hq1 hY hv s b nx) σ n h ≤ n * (1 - u.1 ⬝ᵥ v) + 2 * (len (u.1 - (b h).1) / s + 1)
  | 0, h, _ => by simp [earn, out]; have := div_nonneg (len_nonneg (u.1 - (b h).1)) hs.le; linarith
  | n + 1, h, hh => by
    have hc1 : u.1 ⬝ᵥ v ≤ 1 := (abs_le.1 (dot_abs u hv)).2
    have ray : ∀ h' (ρ : ℝ), I h' → 0 ≤ ρ → ρ ≤ 1 → (b h').1 = ρ • u.1 → out s q n 0 - earn (walks hq hq1 hY hv s b nx) σ n h' ≤ n * (1 - u.1 ⬝ᵥ v) := fun h' ρ i1 i2 i3 i4 => by
      rw [along hs hq hq1 hY hv hb hu hI hσ n h' ρ i1 i2 i3 i4]
      have h1 := mul_le_mul_of_nonneg_left (out_mono (s := s) hq hq1 n i2) hc
      have h2 := mul_le_mul_of_nonneg_right (out_le (s := s) hq hq1 n zero_le_one) (sub_nonneg.2 hc1)
      linarith
    set W := seen (walk k (s := s) hq hq1) (two_pos.trans_le hY) (pay_ok hY hv)
    have h1 : ∀ o, out s q n 0 - earn (walks hq hq1 hY hv s b nx) σ n (nx h (σ n h) o) ≤ n * (1 - u.1 ⬝ᵥ v) + 2 * (len (u.1 - (b h).1) / s) := fun o => by
      have l0 := div_nonneg (len_nonneg (u.1 - (b h).1)) hs.le
      rcases o with ⟨x, y⟩
      cases x
      · have e := hb h (σ n h) (false, y)
        rw [hσ n h hh] at e ⊢
        simp only at e; rw [toward_go] at e
        rcases toward_off hs (b h) u with e' | e'
        · exact (ray _ 1 (hI _ _ _ hh) zero_le_one le_rfl (by rw [e, e', one_smul])).trans (by linarith)
        · have h2 := off_way hu hc hI hσ n (nx h (toward hs (b h) u) (false, y)) (hI _ _ _ hh)
          rw [e, e', sub_div, div_self hs.ne'] at h2; linarith
      · exact (ray _ 0 (hI _ _ _ hh) le_rfl zero_le_one (by rw [hb]; simp [walk, mid])).trans (by linarith)
    have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (h1 o) (W.nn (b h) (σ n h) o)
    rw [← sum_mul, W.one, one_mul] at h2
    simp only [mul_sub, sum_sub_distrib] at h2
    rw [← sum_mul, W.one, one_mul] at h2
    have h3 := out_next (s := s) hq hq1 n zero_le_one
    have h4 := (abs_le.1 (dot_abs (b h) hv)).1
    rw [walks_step]; push_cast; linarith
end Walk

section WalkFloor
open MeasureTheory
variable {H : Type*} {m : ℕ} {s q : ℝ}

/-- What a place has wrong on one circle, for a body as far out. -/
noncomputable def bend (i : Fin m) (t : Fin m → Circle) (g : Ball (Fin m × Bool)) : ℝ := ‖(⟨g.1 (i, true), g.1 (i, false)⟩ : ℂ) - len g.1 * ((t i : ℂ) / (√m : ℝ))‖

lemma bend_nonneg (i : Fin m) (t : Fin m → Circle) (g : Ball (Fin m × Bool)) : 0 ≤ bend i t g := norm_nonneg _

lemma bend_sq (i : Fin m) (t : Fin m → Circle) (g : Ball (Fin m × Bool)) : bend i t g ^ 2 = (g.1 (i, true) - len g.1 * dir t (i, true)) ^ 2 + (g.1 (i, false) - len g.1 * dir t (i, false)) ^ 2 := by
  rw [bend, Complex.sq_norm, Complex.normSq_apply]
  simp only [dir, ite_true, Bool.false_eq_true, ite_false, Complex.sub_re, Complex.sub_im, Complex.re_ofReal_mul, Complex.im_ofReal_mul, Complex.div_ofReal_re, Complex.div_ofReal_im]; ring

lemma bend_sum (hm : 0 < m) (t) (g : Ball (Fin m × Bool)) : ∑ i, bend i t g ^ 2 = 2 * len g.1 ^ 2 - 2 * len g.1 * (g.1 ⬝ᵥ dir t) := by
  have h1 : ∑ i, bend i t g ^ 2 = (g.1 - len g.1 • dir t) ⬝ᵥ (g.1 - len g.1 • dir t) := by
    simp only [bend_sq, dotProduct, Fintype.sum_prod_type, Fintype.sum_bool, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; exact sum_congr rfl fun i _ => by ring
  rw [h1]; simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dir_sq hm, dotProduct_comm (dir t) g.1, ← len_sq g.1]; ring

lemma bend_turn (i : Fin m) (u : Circle) (t) (g : Ball (Fin m × Bool)) :
    |bend i (turnBy i u * t) g - bend i t g| ≤ len g.1 * (‖(u : ℂ) - 1‖ / √m) ∧ len g.1 * (‖(u : ℂ) - 1‖ / √m) ≤ bend i t g + bend i (turnBy i u * t) g := by
  have e : ‖(len g.1 : ℂ) * (((u : ℂ) - 1) * t i / (√m : ℝ))‖ = len g.1 * (‖(u : ℂ) - 1‖ / √m) := by
    rw [norm_mul, norm_div, norm_mul, Circle.norm_coe, mul_one, Complex.norm_real, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _), Real.norm_of_nonneg (len_nonneg _)]
  rw [← e]
  simp only [bend, turn_here, Circle.coe_mul]
  constructor
  · refine (abs_norm_sub_norm_le _ _).trans (le_of_eq ?_)
    rw [← norm_neg]; congr 1; ring
  · refine le_trans (le_of_eq ?_) (norm_sub_le _ _)
    congr 1; ring

lemma bend_dot (hm : 0 < m) (i : Fin m) (u : Circle) (t) (g : Ball (Fin m × Bool)) : len g.1 * (g.1 ⬝ᵥ dir t - g.1 ⬝ᵥ dir (turnBy i u * t)) = (bend i (turnBy i u * t) g ^ 2 - bend i t g ^ 2) / 2 := by
  have h1 := dir_on hm t i
  have h2 := dir_on hm (turnBy i u * t) i
  rw [← dotProduct_sub, dotProduct, Fintype.sum_prod_type, sum_eq_single i (fun j _ hj => by simp [dir, turn_same i j hj]) (by simp), Fintype.sum_bool, bend_sq, bend_sq]
  simp only [Pi.sub_apply]
  linear_combination (len g.1 ^ 2 / 2) * (h1 - h2)

/-- **The body that walks is of that kind.** -/
theorem walk_dear (hm : 0 < m) (hs : 0 < s) (hq : 0 ≤ q) (hq1 : q ≤ 1) : Dear (walk (Fin m × Bool) (s := s) hq hq1) (fun t => pay (dir t)) (fun i t g _ => bend i t g ^ 2) (fun g _ => 1 - len g.1 ^ 2) (fun _ n g => out s q n (len g.1)) where
  nn _ _ _ _ := sq_nonneg _
  b0 g _ := sub_nonneg.2 (pow_le_one₀ (len_nonneg _) (ball_len g))
  last _ _ := le_rfl
  gap t n g a := by
    have h1 : len ((walk (Fin m × Bool) (s := s) hq hq1).go g a false).1 ≤ min 1 (len g.1 + s) := by
      refine le_min (ball_len _) ?_
      simp only [walk, Bool.false_eq_true, ite_false]
      split_ifs with h
      · calc len a.1 = len (g.1 + (a.1 - g.1)) := by congr 1; abel
          _ ≤ _ := (len_add _ _).trans (by linarith)
      · linarith
    have h2 := mul_le_mul_of_nonneg_left (out_mono (s := s) hq hq1 n h1) (sub_nonneg.2 hq1)
    have h3 := dot_len g.1 (dir t) (dir_sq hm t)
    have h4 := ball_len g
    have h5 : g.1 ⬝ᵥ dir t + 1 / 2 * ∑ i, bend i t g ^ 2 ≤ len g.1 := by rw [bend_sum hm]; nlinarith [len_nonneg g.1]
    have e1 : (walk (Fin m × Bool) (s := s) hq hq1).go g a true = mid := rfl
    rw [Fintype.sum_bool, out, e1]
    simp only [walk, ite_true, Bool.false_eq_true, ite_false, pay] at h2 ⊢
    simp only [mid, len_zero]; linarith
  far i u t g a := by
    have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
    simp only [Real.sqrt_sq (bend_nonneg _ _ _)]
    have := pow_le_pow_left₀ (mul_nonneg (len_nonneg _) (by positivity)) (bend_turn i u t g).2 2
    rw [mul_pow, div_pow, Real.sq_sqrt hm'.le] at this
    linarith
  across i u t g a := by
    have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
    simp only [Real.sqrt_sq (bend_nonneg _ _ _)]
    rcases (len_nonneg g.1).eq_or_lt with h | h
    · simp only [pay, len_eq_zero h.symm, zero_dotProduct, sub_zero]; rw [sq, zero_mul]; positivity
    · have h1 := bend_dot hm i u t g
      have h2 := sq_le_sq' (by linarith [(abs_le.1 (bend_turn i u t g).1).1]) (abs_le.1 (bend_turn i u t g).1).2
      rw [mul_pow, div_pow, Real.sq_sqrt hm'.le] at h2
      have h3 := mul_le_mul_of_nonneg_right h2 (sq_nonneg (bend i t g + bend i (turnBy i u * t) g))
      refine le_of_mul_le_mul_left (a := len g.1 ^ 2) ?_ (by positivity)
      rw [← mul_pow]; simp only [pay]; rw [h1]; linarith
  poor t g a := by
    have h1 := dot_len g.1 (dir t) (dir_sq hm t)
    simp only [pay]; nlinarith [sq_nonneg (len g.1 - 1)]
  cr g a := continuous_finsetSum _ fun i _ => continuous_const.mul (dir_cont i)
  ce i g a := by
    simp only [bend_sq]
    exact ((continuous_const.sub (continuous_const.mul (dir_cont _))).pow 2).add ((continuous_const.sub (continuous_const.mul (dir_cont _))).pow 2)

variable {Y : ℝ}

/-- **What no agent gets round in the body that walks.** `out N 0` is what who is told earns from the middle. -/
theorem walk_floor (hm : 0 < m) (hs : 0 < s) (hs1 : s ≤ 1) (hq : 0 ≤ q) (hq1 : q ≤ 1) (hY : 2 ≤ Y) {N : ℕ} (hN : 12 * (m * Y) ^ 2 ≤ N) (way : (1 + N * q) / s ≤ N / 32)
    {b : H → Ball (Fin m × Bool)} {nx : H → Ball (Fin m × Bool) → Bool × Bool → H} (hb : ∀ h a o, b (nx h a o) = (walk (Fin m × Bool) (s := s) hq hq1).go (b h) a o.1) (σ : ℕ → H → Ball (Fin m × Bool)) {h₀ : H} (h0 : b h₀ = mid) :
    7 * √3 / 80 * m * Y * √N ≤ ∫ t, (out s q N 0 - earn (walks hq hq1 hY (dir_sq hm t).le s b nx) σ N h₀) ∂even m := by
  have h1 := out_lack hs hs1 hq hq1 N le_rfl zero_le_one
  refine dear (two_pos.trans_le hY) (fun t => pay_ok hY (dir_sq hm t).le) hm (walk_dear hm hs hq hq1) hb hN (fun t => ?_) ?_ σ
  · rw [h0]; simp [mid, len_zero]
  · refine h1.trans (le_trans (le_of_eq ?_) way); field_simp; ring
end WalkFloor

/-! ### An agent for it -/

section Seek
variable {k : Type*} [Fintype k] [DecidableEq k] [Nonempty k] {s q Y : ℝ}

/-- Where the sums point. -/
noncomputable def aimAt (S : k → ℝ) : Ball k := if S = 0 then axis 0 else unit S

lemma len_axis (l : ℕ) : len (axis (k := k) l).1 = 1 := by simp [len, axis]

lemma len_aimAt (S : k → ℝ) : len (aimAt S).1 = 1 := by
  unfold aimAt
  split_ifs with h
  · exact len_axis 0
  · have : 0 < len S := (len_nonneg S).lt_of_ne fun e => h (len_eq_zero e.symm)
    change len ((len S)⁻¹ • S) = 1
    rw [len_smul, abs_of_nonneg (inv_nonneg.2 this.le), inv_mul_cancel₀ this.ne']

lemma aim_near {r : ℝ} (hr : 0 < r) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) (S : k → ℝ) :
    1 - (aimAt S).1 ⬝ᵥ v ≤ 2 / r ^ 2 * ((S - r • v) ⬝ᵥ (S - r • v)) ∧ ((aimAt S).1 ⬝ᵥ v < 0 → 2 ≤ 2 / r ^ 2 * ((S - r • v) ⬝ᵥ (S - r • v))) := by
  by_cases h : S = 0
  · have e : 2 / r ^ 2 * ((S - r • v) ⬝ᵥ (S - r • v)) = 2 := by
      rw [h]; simp only [zero_sub, neg_dotProduct_neg, smul_dotProduct, dotProduct_smul, smul_eq_mul, hv]; field_simp
    rw [e]; exact ⟨by linarith [(abs_le.1 (dot_abs (aimAt S) hv.le)).1], fun _ => le_rfl⟩
  · have e : aimAt S = unit S := ite_eq_right h
    rw [e]
    refine ⟨unit_near hr hv S, fun hc => ?_⟩
    have h0 : 0 < len S := (len_nonneg S).lt_of_ne fun e => h (len_eq_zero e.symm)
    have h1 : S ⬝ᵥ v = len S * ((unit S).1 ⬝ᵥ v) := by
      change _ = len S * (((len S)⁻¹ • S) ⬝ᵥ v); rw [smul_dotProduct, smul_eq_mul, mul_inv_cancel_left₀ h0.ne']
    have h2 : S ⬝ᵥ v < 0 := by rw [h1]; exact mul_neg_of_pos_of_neg h0 hc
    rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, hv, dotProduct_comm v S]
    nlinarith [dot_nonneg S, mul_pos hr (neg_pos.2 h2)]

/-- Where it wants to be: at each axis in turn till it has `r` answers there, then where its sums point. The record is the place, a count of answers and a sum for each number. -/
noncomputable def want (r : ℕ) (h : Ball k × ℕ × (k → ℝ)) : Ball k := if h.2.1 < r * Fintype.card k then axis (h.2.1 / r) else aimAt h.2.2

open Classical in
/-- It writes only where it wanted to ask. -/
noncomputable def jot (hq : 0 ≤ q) (hq1 : q ≤ 1) (s Y : ℝ) (r : ℕ) (h : Ball k × ℕ × (k → ℝ)) (a : Ball k) (o : Bool × Bool) : Ball k × ℕ × (k → ℝ) :=
  ((walk k (s := s) hq hq1).go h.1 a o.1, if h.2.1 < r * Fintype.card k ∧ h.1 = want r h then (h.2.1 + 1, h.2.2 + (if o.2 then Y else -Y) • h.1.1) else h.2)

/-- **The agent**: it walks to where it wants to be. -/
noncomputable def seeks (hs : 0 < s) (r : ℕ) : ℕ → Ball k × ℕ × (k → ℝ) → Ball k := fun _ h => toward hs h.1 (want r h)

noncomputable def goal' (v : k → ℝ) (r l : ℕ) : k → ℝ := ∑ i ∈ range l, v (turnOf k (i / r)) • Pi.single (turnOf k (i / r)) 1

lemma goal_all (v : k → ℝ) {r : ℕ} (hr : 0 < r) : goal' v r (r * Fintype.card k) = (r : ℝ) • v := by
  have h1 : ∀ j, goal' v r (r * j) = (r : ℝ) • goal v j := fun j => by
    induction j with
    | zero => simp [goal, goal']
    | succ j ih =>
      rw [goal', Nat.mul_succ, sum_range_add, ← goal', ih, goal, goal, sum_range_succ, smul_add]
      congr 1
      rw [sum_congr rfl fun x hx => by rw [Nat.mul_add_div hr, Nat.div_eq_of_lt (mem_range.1 hx), add_zero]]
      simp [Nat.cast_smul_eq_nsmul]
  rw [h1]; have := goal_round v 1; rw [one_mul, Nat.cast_one, one_smul] at this; rw [this]

open Classical in
/-- The way to where it wants to be. -/
noncomputable def trek (s : ℝ) (x u : Ball k) : ℝ := if x = u then 0 else 3 * (len (u.1 - x.1) / s + 1)

variable (hs : 0 < s) (hs1 : s ≤ 1) (hq : 0 ≤ q) (hq1 : q ≤ 1) (hqs : 64 * q ≤ s) (hY : 2 ≤ Y)

include hs in
lemma trek_nonneg (x u : Ball k) : 0 ≤ trek s x u := by
  unfold trek; split_ifs; exacts [le_rfl, by have := div_nonneg (len_nonneg (u.1 - x.1)) hs.le; linarith]

include hs in
lemma trek_mid (u : Ball k) : trek s mid u ≤ 3 * (1 / s + 1) := by
  have h1 : len (u.1 - (mid : Ball k).1) / s ≤ 1 / s := by gcongr; simpa [mid] using ball_len u
  have h2 : 0 ≤ 1 / s := by positivity
  unfold trek; split_ifs <;> linarith

include hs in
lemma trek_most (x u : Ball k) : trek s x u ≤ 3 * (2 / s + 1) := by
  have h0 : len (u.1 - x.1) ≤ 2 := by
    have := len_add u.1 (-x.1)
    rw [← sub_eq_add_neg, show -x.1 = (-1 : ℝ) • x.1 by simp, len_smul] at this
    norm_num at this; linarith [ball_len u, ball_len x]
  have h1 : len (u.1 - x.1) / s ≤ 2 / s := by gcongr
  have h2 : 0 ≤ 2 / s := by positivity
  unfold trek; split_ifs <;> linarith

variable {v : k → ℝ} (hv : v ⬝ᵥ v = 1)

include hs hs1 in
/-- When all is asked. -/
lemma seek_rest {r : ℕ} (hr : 0 < r) (n) (x : Ball k) (S : k → ℝ) :
    out s q n 0 - earn (walks hq hq1 hY hv.le s Prod.fst (jot hq hq1 s Y r)) (seeks hs r) n (x, r * Fintype.card k, S) ≤ trek s x (aimAt S) + n * (2 / (r : ℝ) ^ 2 * ((S - (r : ℝ) • v) ⬝ᵥ (S - (r : ℝ) • v))) := by
  obtain ⟨a1, a2⟩ := aim_near (Nat.cast_pos.2 hr : (0 : ℝ) < r) hv S
  have t0 := trek_nonneg hs x (aimAt S)
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rcases lt_or_ge ((aimAt S).1 ⬝ᵥ v) 0 with hc | hc
  · have h1 := out_le (s := s) hq hq1 n zero_le_one
    have h2 : -(n : ℝ) ≤ earn (walks hq hq1 hY hv.le s Prod.fst (jot hq hq1 s Y r)) (seeks hs r) n (x, r * Fintype.card k, S) := by
      have h3 := earn_lack (Q := walk k (s := s) hq hq1) (two_pos.trans_le hY) (pay_ok hY hv.le) (b := Prod.fst) (nx := jot hq hq1 s Y r) (seeks hs r) n (x, r * Fintype.card k, S)
      have h4 := toll_le (L := lives (seen (walk k (s := s) hq hq1) (two_pos.trans_le hY) (pay_ok hY hv.le)) Prod.fst (jot hq hq1 s Y r)) (π := seeks hs r) (N := n) (h₀ := (x, r * Fintype.card k, S)) (e := fun n h => 1 - pay v h.1 (seeks hs r n h)) (e' := fun _ _ => 2)
        (fun n h _ => by have := (abs_le.1 (dot_abs h.1 hv.le)).1; simp only [pay]; linarith) n _ .start
      rw [h3, Account.toll_const] at h4
      change -(n : ℝ) ≤ earn (lives _ _ _) _ _ _; linarith
    have h3 := mul_le_mul_of_nonneg_left (a2 hc) hn
    linarith
  · have hI : ∀ h a o, h.2 = (r * Fintype.card k, S) → (jot hq hq1 s Y r h a o).2 = (r * Fintype.card k, S) := fun h a o e => by
      simp only [jot]; rw [ite_eq_right (by rw [e]; simp), e]
    have hσ : ∀ (n : ℕ) (h : Ball k × ℕ × (k → ℝ)), h.2 = (r * Fintype.card k, S) → seeks hs r n h = toward hs h.1 (aimAt S) := fun n h e => by
      simp only [seeks, want]; rw [e]; simp
    have h3 := mul_le_mul_of_nonneg_left a1 hn
    by_cases hx : x = aimAt S
    · have h1 := along hs hq hq1 hY hv.le (fun _ _ _ => rfl) (len_aimAt S) (I := fun h => h.2 = (r * Fintype.card k, S)) hI hσ n (x, r * Fintype.card k, S) 1 rfl zero_le_one le_rfl (by rw [one_smul, hx])
      have h2 := mul_le_mul_of_nonneg_left (out_mono (s := s) hq hq1 n zero_le_one) hc
      have h4 := mul_le_mul_of_nonneg_right (out_le (s := s) hq hq1 n zero_le_one) (sub_nonneg.2 (abs_le.1 (dot_abs (aimAt S) hv.le)).2)
      rw [h1]; linarith
    · have h1 := off_way hs hs1 hq hq1 hY hv.le (fun _ _ _ => rfl) (len_aimAt S) hc (I := fun h => h.2 = (r * Fintype.card k, S)) hI hσ n (x, r * Fintype.card k, S) rfl
      have h2 : trek s x (aimAt S) = 3 * (len ((aimAt S).1 - x.1) / s + 1) := ite_eq_right hx
      have h4 := div_nonneg (len_nonneg ((aimAt S).1 - x.1)) hs.le
      rw [h2]; simp only at h1; linarith

include hs hs1 hqs in
/-- **What it loses**, in every world, against who is told and starts from the middle. -/
theorem seek_loss {r : ℕ} (hr : 0 < r) (n) (h : Ball k × ℕ × (k → ℝ)) (hl : h.2.1 ≤ r * Fintype.card k) :
    out s q n 0 - earn (walks hq hq1 hY hv.le s Prod.fst (jot hq hq1 s Y r)) (seeks hs r) n h ≤
      17 / 8 * ((r * Fintype.card k : ℕ) - h.2.1 : ℝ) + 9 / s * (Fintype.card k - (h.2.1 / r : ℕ) : ℝ) + trek s h.1 (want r h) +
      n * (2 / (r : ℝ) ^ 2 * ((h.2.2 - goal' v r h.2.1) ⬝ᵥ (h.2.2 - goal' v r h.2.1) + ((r * Fintype.card k : ℕ) - h.2.1 : ℝ) * Y ^ 2)) := by
  have hr' : (0 : ℝ) < r := Nat.cast_pos.2 hr
  have hsi : 1 ≤ 1 / s := (one_le_div hs).2 hs1
  have hq6 : q * (3 * (1 / s + 1)) ≤ 1 / 8 := by
    have h1 : q * (1 / s) ≤ 1 / 64 := by rw [mul_one_div, div_le_div_iff₀ hs (by norm_num)]; linarith
    have h2 : q ≤ q * (1 / s) := le_mul_of_one_le_right hq hsi
    linarith
  set n₀ := r * Fintype.card k with hn₀
  set W := seen (walk k (s := s) hq hq1) (two_pos.trans_le hY) (pay_ok hY hv.le) with hW
  induction n generalizing h with
  | zero =>
    have h1 : (h.2.1 : ℝ) ≤ n₀ := by exact_mod_cast hl
    have h2 : ((h.2.1 / r : ℕ) : ℝ) ≤ Fintype.card k := by exact_mod_cast Nat.div_le_of_le_mul hl
    have h3 := trek_nonneg hs h.1 (want r h)
    have h4 := mul_nonneg (by positivity : 0 ≤ 9 / s) (sub_nonneg.2 h2)
    simp only [out, earn]; push_cast at *; linarith
  | succ n ih =>
    obtain ⟨x, l, S⟩ := h
    simp only at hl ⊢
    rcases hl.lt_or_eq with hlt | heq
    swap
    · have h1 := seek_rest hs hs1 hq hq1 hY hv hr (n + 1) x S
      have e1 : want r (x, l, S) = aimAt S := ite_eq_right heq.not_lt
      rw [e1, heq, hn₀, goal_all v hr, Nat.mul_div_cancel_left _ hr]; simpa using h1
    have hl' : (l : ℝ) + 1 ≤ n₀ := by exact_mod_cast hlt
    set u : Ball k := axis (l / r) with hu
    have ew : want r (x, l, S) = u := ite_eq_left hlt
    set a := seeks hs r n (x, l, S) with ha
    have ea : a = toward hs x u := by rw [ha, seeks, ew]
    have xv := (abs_le.1 (dot_abs x hv.le)).1
    have o1 := out_next (s := s) hq hq1 n zero_le_one
    have e1 := walks_step hq hq1 hY hv.le (b := Prod.fst) (nx := jot hq hq1 s Y r) (seeks hs r) n (x, l, S) (s := s)
    rw [← ha] at e1
    -- it is enough to bound what comes after
    have rest : ∀ {c : ℝ}, ∑ o, W.p x a o * (out s q n 0 - earn (walks hq hq1 hY hv.le s Prod.fst (jot hq hq1 s Y r)) (seeks hs r) n (jot hq hq1 s Y r (x, l, S) a o)) ≤ c →
        out s q (n + 1) 0 - earn (walks hq hq1 hY hv.le s Prod.fst (jot hq hq1 s Y r)) (seeks hs r) (n + 1) (x, l, S) ≤ 2 + c := fun {c} hc => by
      simp only [mul_sub, sum_sub_distrib] at hc
      rw [← sum_mul, W.one, one_mul] at hc
      rw [e1]; linarith
    have means : ∀ F : Bool → ℝ, ∑ o, W.p x a o * F o.1 = q * F true + (1 - q) * F false := fun F => by
      rw [Fintype.sum_prod_type]
      simp only [Fintype.sum_bool, hW, seen, walk, ite_true, Bool.false_eq_true, ite_false]; ring
    rw [ew]
    by_cases hx : x = u
    · -- it asks
      set y := x.1 with hy
      have x1 : y ⬝ᵥ y = 1 := by rw [hy, hx, hu]; simp [axis]
      have xv' : y ⬝ᵥ v = v (turnOf k (l / r)) := by rw [hy, hx, hu]; simp [axis]
      have eg : goal' v r (l + 1) = goal' v r l + (y ⬝ᵥ v) • y := by rw [goal', sum_range_succ, ← goal', xv', hy, hx, hu]; rfl
      set e := S - goal' v r l with he
      have hp : ∑ o, W.p x a o * W.pay x a o = y ⬝ᵥ v := seen_pay _ _ _ _
      have en : ∀ o, jot hq hq1 s Y r (x, l, S) a o = ((walk k (s := s) hq hq1).go x a o.1, l + 1, S + W.pay x a o • y) := fun o => by simp only [jot]; rw [ite_eq_left ⟨hlt, by rw [ew]; exact hx⟩]; rfl
      have eu : a = u := by rw [ea, hx]; unfold toward; exact dite_eq_left (by simp [len_zero, hs.le])
      have place : ∀ o : Bool × Bool, 9 / s * (Fintype.card k - ((l + 1) / r : ℕ) : ℝ) + trek s ((walk k (s := s) hq hq1).go x a o.1) (want r ((walk k (s := s) hq hq1).go x a o.1, l + 1, S + W.pay x a o • y)) ≤ 9 / s * (Fintype.card k - (l / r : ℕ) : ℝ) + (if o.1 then 3 * (1 / s + 1) else 0) := fun o => by
        have p0 : (0 : ℝ) ≤ if o.1 then 3 * (1 / s + 1) else 0 := by split_ifs <;> positivity
        rw [Nat.succ_div]
        by_cases hd : r ∣ l + 1
        · rw [ite_eq_left hd]
          have := trek_most hs ((walk k (s := s) hq hq1).go x a o.1) (want r ((walk k (s := s) hq hq1).go x a o.1, l + 1, S + W.pay x a o • y))
          have e2 : 3 * (2 / s + 1) ≤ 9 / s := by rw [show 2 / s = 2 * (1 / s) by ring, show 9 / s = 9 * (1 / s) by ring]; linarith
          push_cast; linarith
        · rw [ite_eq_right hd, add_zero]
          have h2 : l + 1 < n₀ := lt_of_le_of_ne hlt fun h => hd (h ▸ Dvd.intro _ rfl)
          have h3 : want r ((walk k (s := s) hq hq1).go x a o.1, l + 1, S + W.pay x a o • y) = u := by
            simp only [want]; rw [ite_eq_left h2, Nat.succ_div, ite_eq_right hd, add_zero]
          rw [h3]
          rcases o with ⟨o, _⟩
          cases o
          · have h4 : (walk k (s := s) hq hq1).go x a false = u := by rw [ea, toward_go, ← ea, eu]
            simp only [h4, trek, ite_true, Bool.false_eq_true, ite_false]; exact le_rfl
          · have h4 : (walk k (s := s) hq hq1).go x a true = mid := rfl
            simp only [h4, ite_true]; linarith [trek_mid hs u]
      have h1 : ∀ o, out s q n 0 - earn (walks hq hq1 hY hv.le s Prod.fst (jot hq hq1 s Y r)) (seeks hs r) n (jot hq hq1 s Y r (x, l, S) a o) ≤
          17 / 8 * ((n₀ : ℝ) - (l + 1)) + 9 / s * (Fintype.card k - (l / r : ℕ) : ℝ) + (if o.1 then 3 * (1 / s + 1) else 0) + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ y) * (W.pay x a o - y ⬝ᵥ v) + (W.pay x a o - y ⬝ᵥ v) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2)) := fun o => by
        have := ih ((walk k (s := s) hq hq1).go x a o.1, l + 1, S + W.pay x a o • y) hlt
        rw [en]
        have e2 : S + W.pay x a o • y - goal' v r (l + 1) = e + (W.pay x a o - y ⬝ᵥ v) • y := by rw [eg, he]; ext j; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
        simp only [e2] at this
        have e3 : (e + (W.pay x a o - y ⬝ᵥ v) • y) ⬝ᵥ (e + (W.pay x a o - y ⬝ᵥ v) • y) = e ⬝ᵥ e + 2 * (e ⬝ᵥ y) * (W.pay x a o - y ⬝ᵥ v) + (W.pay x a o - y ⬝ᵥ v) ^ 2 := by
          simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, x1, dotProduct_comm y e]; ring
        rw [e3] at this
        have h2 := place o
        push_cast at this h2 ⊢; linarith
      have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (h1 o) (W.nn x a o)
      have v0 : ∑ o, W.p x a o * (W.pay x a o - y ⬝ᵥ v) = 0 := by simp only [mul_sub, sum_sub_distrib, hp, ← sum_mul, W.one]; ring
      have v1 : ∑ o, W.p x a o * (W.pay x a o - y ⬝ᵥ v) ^ 2 ≤ Y ^ 2 := by
        have e3 : ∀ o, W.p x a o * (W.pay x a o - y ⬝ᵥ v) ^ 2 = W.p x a o * Y ^ 2 - 2 * (y ⬝ᵥ v) * (W.p x a o * W.pay x a o) + W.p x a o * (y ⬝ᵥ v) ^ 2 := fun o => by
          have : W.pay x a o ^ 2 = Y ^ 2 := by simp only [hW, seen]; split_ifs <;> ring
          rw [← this]; ring
        simp only [e3, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, W.one, hp]; nlinarith [sq_nonneg (y ⬝ᵥ v)]
      have e4 : ∑ o, W.p x a o * (17 / 8 * ((n₀ : ℝ) - (l + 1)) + 9 / s * (Fintype.card k - (l / r : ℕ) : ℝ) + (if o.1 then 3 * (1 / s + 1) else 0) + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ y) * (W.pay x a o - y ⬝ᵥ v) + (W.pay x a o - y ⬝ᵥ v) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2))) =
          17 / 8 * ((n₀ : ℝ) - (l + 1)) + 9 / s * (Fintype.card k - (l / r : ℕ) : ℝ) + q * (3 * (1 / s + 1)) + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ y) * (∑ o, W.p x a o * (W.pay x a o - y ⬝ᵥ v)) + ∑ o, W.p x a o * (W.pay x a o - y ⬝ᵥ v) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2)) := by
        have h3 := means fun o => if o then 3 * (1 / s + 1) else 0
        simp only [ite_true, Bool.false_eq_true, ite_false, mul_zero, add_zero] at h3
        have : ∀ o, W.p x a o * (17 / 8 * ((n₀ : ℝ) - (l + 1)) + 9 / s * (Fintype.card k - (l / r : ℕ) : ℝ) + (if o.1 then 3 * (1 / s + 1) else 0) + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ y) * (W.pay x a o - y ⬝ᵥ v) + (W.pay x a o - y ⬝ᵥ v) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2))) =
            W.p x a o * (17 / 8 * ((n₀ : ℝ) - (l + 1)) + 9 / s * (Fintype.card k - (l / r : ℕ) : ℝ) + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + ((n₀ : ℝ) - (l + 1)) * Y ^ 2))) + W.p x a o * (if o.1 then 3 * (1 / s + 1) else 0) + n * (2 / (r : ℝ) ^ 2) * (2 * (e ⬝ᵥ y)) * (W.p x a o * (W.pay x a o - y ⬝ᵥ v)) + n * (2 / (r : ℝ) ^ 2) * (W.p x a o * (W.pay x a o - y ⬝ᵥ v) ^ 2) := fun o => by ring
        simp only [this, sum_add_distrib, h3]; simp only [← mul_sum, ← sum_mul, W.one]; ring
      rw [e4, v0] at h2
      have h3 : n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ y) * 0 + ∑ o, W.p x a o * (W.pay x a o - y ⬝ᵥ v) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2)) ≤ ((n + 1 : ℕ) : ℝ) * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + ((n₀ : ℝ) - l) * Y ^ 2)) := by
        have q0 : 0 ≤ 2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + ((n₀ : ℝ) - l) * Y ^ 2) := mul_nonneg (by positivity) (add_nonneg (dot_nonneg _) (mul_nonneg (by linarith) (sq_nonneg _)))
        have q1 : 2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ y) * 0 + ∑ o, W.p x a o * (W.pay x a o - y ⬝ᵥ v) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2) ≤ 2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + ((n₀ : ℝ) - l) * Y ^ 2) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
        have := mul_le_mul_of_nonneg_left q1 (Nat.cast_nonneg (α := ℝ) n)
        push_cast; linarith
      have h4 := rest h2
      have h5 := trek_nonneg hs x u
      linarith
    · -- on its way
      have en : ∀ o, jot hq hq1 s Y r (x, l, S) a o = ((walk k (s := s) hq hq1).go x a o.1, l, S) := fun o => by simp only [jot]; rw [ite_eq_right fun h => hx (h.2.trans ew)]
      set R := 17 / 8 * ((n₀ : ℝ) - l) + 9 / s * (Fintype.card k - (l / r : ℕ) : ℝ) + n * (2 / (r : ℝ) ^ 2 * ((S - goal' v r l) ⬝ᵥ (S - goal' v r l) + ((n₀ : ℝ) - l) * Y ^ 2)) with hR
      have t : trek s x u = 3 * (len (u.1 - x.1) / s + 1) := ite_eq_right hx
      have l0 := div_nonneg (len_nonneg (u.1 - x.1)) hs.le
      have h1 : ∀ o, out s q n 0 - earn (walks hq hq1 hY hv.le s Prod.fst (jot hq hq1 s Y r)) (seeks hs r) n (jot hq hq1 s Y r (x, l, S) a o) ≤ (if o.1 then R + 3 * (1 / s + 1) else R + 3 * (len (u.1 - x.1) / s)) := fun o => by
        have h2 := ih ((walk k (s := s) hq hq1).go x a o.1, l, S) hl
        have e2 : want r ((walk k (s := s) hq hq1).go x a o.1, l, S) = u := ite_eq_left hlt
        rw [e2] at h2
        rw [en]
        rcases o with ⟨o, _⟩
        cases o
        · have h4 : (walk k (s := s) hq hq1).go x a false = toward hs x u := by rw [ea, toward_go]
          have h5 : trek s (toward hs x u) u ≤ 3 * (len (u.1 - x.1) / s) := by
            rcases toward_off hs x u with h | h
            · rw [h]; simp only [trek, ite_true]; linarith
            · unfold trek; split_ifs
              · linarith
              · rw [h, sub_div, div_self hs.ne']; linarith
          simp only [h4] at h2 ⊢; simp only [Bool.false_eq_true, ite_false]; linarith
        · have h4 : (walk k (s := s) hq hq1).go x a true = mid := rfl
          simp only [h4, ite_true] at h2 ⊢; linarith [trek_mid hs u]
      have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (h1 o) (W.nn x a o)
      rw [means fun o => if o then R + 3 * (1 / s + 1) else R + 3 * (len (u.1 - x.1) / s)] at h2
      simp only [ite_true, Bool.false_eq_true, ite_false] at h2
      have h3 := rest h2
      have q0 : 0 ≤ 2 / (r : ℝ) ^ 2 * ((S - goal' v r l) ⬝ᵥ (S - goal' v r l) + ((n₀ : ℝ) - l) * Y ^ 2) := mul_nonneg (by positivity) (add_nonneg (dot_nonneg _) (mul_nonneg (by linarith) (sq_nonneg _)))
      have h4 := mul_nonneg hq l0
      rw [t]; push_cast; rw [hR] at h3; linarith

include hs hs1 hqs in
/-- With `Y √N` answers to each number: `33 / 8 · d Y √N`, and the walking. -/
theorem seek_most {N : ℕ} (hN : 0 < N) :
    out s q N 0 - earn (walks hq hq1 hY hv.le s Prod.fst (jot hq hq1 s Y ⌈Y * √N⌉₊)) (seeks hs ⌈Y * √N⌉₊) N (mid, 0, 0) ≤ 33 / 8 * Fintype.card k * (Y * √N) + (12 * Fintype.card k + 6) / s := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hx : 0 < Y * √N := mul_pos (two_pos.trans_le hY) (Real.sqrt_pos.2 hN')
  have hx2 : (Y * √N) ^ 2 = N * Y ^ 2 := by rw [mul_pow, Real.sq_sqrt hN'.le]; ring
  have h1 := seek_loss hs hs1 hq hq1 hqs hY hv (Nat.ceil_pos.2 hx) N (mid, 0, 0) (Nat.zero_le _)
  have r1 := Nat.le_ceil (Y * √N)
  have r2 := (Nat.ceil_lt_add_one hx.le).le
  have t1 := trek_mid hs (want ⌈Y * √N⌉₊ ((mid : Ball k), 0, 0))
  set r := (⌈Y * √N⌉₊ : ℝ) with hrd
  have r0 : 0 < r := hx.trans_le r1
  simp only [goal', range_zero, sum_empty, sub_zero, dotProduct_zero, zero_add, Nat.zero_div] at h1
  push_cast at h1
  rw [← hrd] at h1
  have hd : (0 : ℝ) ≤ Fintype.card k := Nat.cast_nonneg _
  have e1 : (N : ℝ) * (2 / r ^ 2 * ((r * Fintype.card k - 0) * Y ^ 2)) = 2 * Fintype.card k * ((Y * √N) ^ 2 / r) := by rw [hx2]; field_simp; ring
  have e2 : (Y * √N) ^ 2 / r ≤ Y * √N := by rw [div_le_iff₀ r0, sq]; exact mul_le_mul_of_nonneg_left r1 hx.le
  rw [e1] at h1
  have h2 := mul_le_mul_of_nonneg_left e2 (by positivity : 0 ≤ 2 * (Fintype.card k : ℝ))
  have h3 := mul_le_mul_of_nonneg_left r2 (by positivity : 0 ≤ 17 / 8 * (Fintype.card k : ℝ))
  have hsi : 1 ≤ 1 / s := (one_le_div hs).2 hs1
  have h4 := mul_le_mul_of_nonneg_left hsi (by positivity : 0 ≤ 17 / 8 * (Fintype.card k : ℝ) + 3)
  have e3 : (12 * (Fintype.card k : ℝ) + 6) / s = 9 / s * Fintype.card k + 3 * Fintype.card k * (1 / s) + 6 * (1 / s) := by field_simp; ring
  have h5 : 0 ≤ (Fintype.card k : ℝ) * (1 / s) := by positivity
  rw [e3]; linarith
end Seek

section Ratio
open MeasureTheory
variable {H : Type*} {m : ℕ} {s q Y : ℝ}

/-- **Near Bayes where the act is the move.** In every world, against 55 times what ANY agent loses in the mean over the prior, on any record that keeps the place, and `15 d / s` for walking, which doesn't grow with `N`. -/
theorem ratio (hm : 0 < m) (hs : 0 < s) (hs1 : s ≤ 1) (hq : 0 ≤ q) (hq1 : q ≤ 1) (hqs : 64 * q ≤ s) (hY : 2 ≤ Y) {N : ℕ} (hN : 12 * (m * Y) ^ 2 ≤ N) (hsN : 64 ≤ s * N)
    {b : H → Ball (Fin m × Bool)} {nx : H → Ball (Fin m × Bool) → Bool × Bool → H} (hb : ∀ h a o, b (nx h a o) = (walk (Fin m × Bool) (s := s) hq hq1).go (b h) a o.1) (σ : ℕ → H → Ball (Fin m × Bool)) {h₀ : H} (h0 : b h₀ = mid) (t : Fin m → Circle) :
    haveI : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
    out s q N 0 - earn (walks hq hq1 hY (dir_sq hm t).le s Prod.fst (jot hq hq1 s Y ⌈Y * √N⌉₊)) (seeks hs ⌈Y * √N⌉₊) N (mid, 0, 0) ≤
      55 * ∫ t, (out s q N 0 - earn (walks hq hq1 hY (dir_sq hm t).le s b nx) σ N h₀) ∂even m + 30 * m / s := by
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hN0 : (0 : ℝ) < N := by by_contra h; nlinarith [Nat.cast_nonneg (α := ℝ) N]
  have way : (1 + N * q) / s ≤ N / 32 := by rw [div_le_div_iff₀ hs (by norm_num)]; nlinarith
  have h1 := walk_floor hm hs hs1 hq hq1 hY hN way hb σ h0
  have h2 := seek_most hs hs1 hq hq1 hqs hY (dir_sq hm t) (N := N) (by exact_mod_cast hN0)
  refine h2.trans ?_
  have h3 : (Fintype.card (Fin m × Bool) : ℝ) = 2 * m := by simp; ring
  rw [h3]
  have h5 : 1.732 ≤ √(3 : ℝ) := Real.le_sqrt_of_sq_le (by norm_num)
  have h7 : 0 ≤ m * (Y * √N) := by positivity
  have h9 := mul_le_mul_of_nonneg_right h5 h7
  have h6 : 7 * √3 / 80 * m * Y * √N = 7 / 80 * (√3 * (m * (Y * √N))) := by ring
  rw [h6] at h1
  have h10 : (12 * (2 * (m : ℝ)) + 6) / s ≤ 30 * m / s := by gcongr; linarith
  linarith

/-- Who is told does earn `out`, by walking out along `v`. -/
theorem told_walks (hm : 0 < m) (hs : 0 < s) (hq : 0 ≤ q) (hq1 : q ≤ 1) (hY : 2 ≤ Y) {b : H → Ball (Fin m × Bool)} {nx : H → Ball (Fin m × Bool) → Bool × Bool → H} (hb : ∀ h a o, b (nx h a o) = (walk (Fin m × Bool) (s := s) hq hq1).go (b h) a o.1) {h₀ : H} (h0 : b h₀ = mid) (t : Fin m → Circle) (N : ℕ) :
    earn (walks hq hq1 hY (dir_sq hm t).le s b nx) (fun _ h => toward hs (b h) ⟨dir t, (dir_sq hm t).le⟩) N h₀ = out s q N 0 := by
  rw [along hs hq hq1 hY (dir_sq hm t).le hb (u := ⟨dir t, (dir_sq hm t).le⟩) (by simp [len, dir_sq hm]) (I := fun _ => True) (fun _ _ _ _ => trivial) (fun _ _ _ => rfl) N h₀ 0 trivial le_rfl zero_le_one (by rw [h0]; simp [mid]), dir_sq hm, one_mul]

/-- What one gets for nothing: who stays in the middle earns nothing. -/
theorem stays (hm : 0 < m) (hq : 0 ≤ q) (hq1 : q ≤ 1) (hY : 2 ≤ Y) {b : H → Ball (Fin m × Bool)} {nx : H → Ball (Fin m × Bool) → Bool × Bool → H} (hb : ∀ h a o, b (nx h a o) = (walk (Fin m × Bool) (s := s) hq hq1).go (b h) a o.1) (t : Fin m → Circle) : ∀ (n : ℕ) (h : H), b h = mid → earn (walks hq hq1 hY (dir_sq hm t).le s b nx) (fun _ _ => mid) n h = 0
  | 0, _, _ => rfl
  | n + 1, h, h0 => by
    rw [walks_step, sum_eq_zero fun o _ => by rw [stays hm hq hq1 hY hb t n _ (by rw [hb, h0]; simp [walk]), mul_zero], h0]; simp [mid]
end Ratio
end NearBestWalk
end Bamdp

#print axioms Bamdp.NearBestWalk.out_lack
#print axioms Bamdp.NearBestWalk.along
#print axioms Bamdp.NearBestWalk.off_way
#print axioms Bamdp.NearBestWalk.walk_dear
#print axioms Bamdp.NearBestWalk.walk_floor
#print axioms Bamdp.NearBestWalk.seek_loss
#print axioms Bamdp.NearBestWalk.seek_most
#print axioms Bamdp.NearBestWalk.ratio
#print axioms Bamdp.NearBestWalk.told_walks
#print axioms Bamdp.NearBestWalk.stays
