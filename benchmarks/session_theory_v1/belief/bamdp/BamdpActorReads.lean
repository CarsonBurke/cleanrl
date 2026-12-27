import BamdpAllThree

/-!
# An actor that reads its use of news from the critic keeps looking, and gets there

In `BamdpAllThree` the use follows its true slope. Here it follows what the critic holds. The worth of an act tells how to use the news by the term where news and act come TOGETHER; the critic holds that term as `ρ g`, news and act each in units of its own spread, and learns it at the pace `ρ`, the gain `θ` at `2 ρ`. `u = e^l` is what is shown, `c` the use.

* `rises`: `l + (r / (2 ρ)) θ - (r / 4) lacks`, `lacks = (1 - c - g)² + g²`, rises while `u` is small, however far the critic lags: the lag drops out of `1 - c - g`.
* `in_bounds`: and `lacks` never grows past 1 there.
* `kept_off`: so from `lacks ≤ 1`, with `U (9 b + 6 b² / ρ) ≤ b - a`, while `u ≤ U` it keeps the very floor of `BamdpAllThree`, reading the use from the critic costs nothing in it.
* `gets_there`: and with `<` there and `r > 0` it can't stay under `U` for good: a bound on how long. Not only is looking not lost, it grows to a size that its worth sets.

**Reading.** Spread, use and the critic's two terms, all learned at once from one start with no use and nothing held, need no order, bonus or floor. What it asks of a critic: news and act TOGETHER, not a part for each added up, or the use has nothing to read, and if it starts too low to pay, looking dies (by hand); and both in units of their own spread. In plain units the reader found no trap in this term, but losses in `log u` that went as one over the start.

## Limits

* No noise: `BamdpNoisySlope`. Exact means, a flow, one way to look, one linear use, the idealised loss, news in the units of its own spread.
* `U` is a level for the proof, of the order of `(b - a) / (9 b)` or less; the agent has no part of it. Beyond it nothing is said.
* In numbers (3000 draws) the floor was never broken; 88% got to `.7` of the greatest `U`, in at most a third of the bound, and the rest ran out of steps, none past its bound.
* The bound on the time is as long as `e^{-m}`: long from a shy start.
* The critic is right in form: it holds just these terms and is wrong only in their size.
-/

namespace Bamdp
namespace ActorReads

open Set AllThree

variable {a b r ρ T : ℝ} {l θ c g : ℝ → ℝ}

/-- What the use still lacks, the critic's lag counted in. -/
def lacks (c g : ℝ) : ℝ := (1 - c - g) ^ 2 + g ^ 2

/-- What it lacks doesn't grow past 1. -/
theorem in_bounds (b0 : 0 < b)
    (dc : ∀ t ∈ Icc 0 T, HasDerivAt c (ρ * g t) t) (dg : ∀ t ∈ Icc 0 T, HasDerivAt g (2 * b * Real.exp (l t) * (1 - c t * (1 + Real.exp (l t))) - ρ * g t) t)
    (small : ∀ t ∈ Icc 0 T, 9 * Real.exp (l t) ≤ 1 ∧ 6 * b * Real.exp (l t) ≤ ρ) (start : lacks (c 0) (g 0) ≤ 1) {t : ℝ} (ht : t ∈ Icc 0 T) : lacks (c t) (g t) ≤ 1 := by
  have d : ∀ x ∈ Icc 0 T, HasDerivAt (fun s => -lacks (c s) (g s)) (4 * b * Real.exp (l x) * (1 - c x * (1 + Real.exp (l x))) * (1 - c x - 2 * g x) + 2 * ρ * g x ^ 2) x := fun x hx => by
    unfold lacks
    convert ((((dc x hx).const_sub 1).sub (dg x hx)).pow 2 |>.add ((dg x hx).pow 2)).neg using 1
    norm_num; ring
  have := stays d (m := -1) (by linarith) (fun x hx h => by
    obtain ⟨s1, s2⟩ := small x hx
    have p := Real.exp_pos (l x)
    set u := Real.exp (l x)
    have e : 4 * b * u * (1 - c x * (1 + u)) * (1 - c x - 2 * g x) + 2 * ρ * g x ^ 2 = 4 * b * u * ((1 + u) * ((1 - c x - g x) ^ 2 - g x ^ 2) - u * (1 - c x - 2 * g x)) + 2 * ρ * g x ^ 2 := by ring
    rw [e]
    set D := 1 - c x - g x with hD
    have hE : 1 < D ^ 2 + g x ^ 2 := by have : -lacks (c x) (g x) < -1 := h; unfold lacks at this; linarith
    have hw : 1 - c x - 2 * g x = D - g x := by rw [hD]; ring
    rw [hw]
    have h1 : u * (D - g x) ≤ u * (D ^ 2 + g x ^ 2 + 1 / 2) := mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (D - 1 / 2), sq_nonneg (g x + 1 / 2)]) p.le
    have h2 : 6 * b * u * (2 * g x ^ 2) ≤ ρ * (2 * g x ^ 2) := mul_le_mul_of_nonneg_right s2 (by positivity)
    have bu : 0 < b * u := by positivity
    have h3 : 0 ≤ (1 + u) * (D ^ 2 - g x ^ 2) - u * (D - g x) + 3 * g x ^ 2 := by nlinarith [sq_nonneg D, sq_nonneg (g x)]
    nlinarith [mul_nonneg bu.le h3]) ht
  linarith

theorem bounds {c g u : ℝ} (h : lacks c g ≤ 1) (u0 : 0 ≤ u) (u1 : 9 * u ≤ 1) : c + c ^ 2 ≤ 9 ∧ (1 - c * (1 + u)) ^ 2 ≤ 3 := by
  unfold lacks at h
  have q : (1 - c) ^ 2 ≤ 2 := by nlinarith [sq_nonneg (1 - c - 2 * g)]
  have q1 : 1 - c ≤ 3 / 2 := by nlinarith
  have q2 : -(3 / 2) ≤ 1 - c := by nlinarith
  refine ⟨by nlinarith, ?_⟩
  have e : (1 - c * (1 + u)) ^ 2 = (1 + u) ^ 2 * (1 - c) ^ 2 - 2 * u * (1 + u) * (1 - c) + u ^ 2 := by ring
  rw [e]
  have h1 : (1 + u) ^ 2 * (1 - c) ^ 2 ≤ (1 + u) ^ 2 * 2 := mul_le_mul_of_nonneg_left q (by positivity)
  have h2 : 2 * u * (1 + u) * -(1 - c) ≤ 2 * u * (1 + u) * (3 / 2) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  nlinarith

/-- **What only rises**, with the use read from the critic. -/
theorem rises (ρ0 : 0 < ρ) {t : ℝ} (dl : HasDerivAt l (r * (θ t - Real.exp (l t) * a)) t)
    (dθ : HasDerivAt θ (2 * ρ * (Real.exp (l t) * (b * (2 * c t - c t ^ 2 * (1 + 2 * Real.exp (l t)))) - θ t)) t)
    (dc : HasDerivAt c (ρ * g t) t) (dg : HasDerivAt g (2 * b * Real.exp (l t) * (1 - c t * (1 + Real.exp (l t))) - ρ * g t) t) :
    HasDerivAt (fun x => l x + r / (2 * ρ) * θ x - r / 4 * lacks (c x) (g x))
      (r * Real.exp (l t) * (b - a - b * Real.exp (l t) * (c t + c t ^ 2) - 2 * b ^ 2 * Real.exp (l t) / ρ * (1 - c t * (1 + Real.exp (l t))) ^ 2)
        + r * ρ / 2 * (g t - 2 * b * Real.exp (l t) * (1 - c t * (1 + Real.exp (l t))) / ρ) ^ 2) t := by
  unfold lacks
  convert (dl.add (dθ.const_mul (r / (2 * ρ)))).sub ((((dc.const_sub 1).sub dg).pow 2 |>.add (dg.pow 2)).const_mul (r / 4)) using 1
  simp only [Pi.sub_apply]
  field_simp
  norm_num
  ring

theorem sizes (a0 : 0 ≤ a) (b0 : 0 < b) (ρ0 : 0 < ρ) {U : ℝ} (U0 : 0 < U) (level : U * (9 * b + 6 * b ^ 2 / ρ) ≤ b - a) : 9 * U ≤ 1 ∧ 6 * b * U ≤ ρ := by
  have h1 : 0 ≤ U * (6 * b ^ 2 / ρ) := by positivity
  have h2 : 0 ≤ U * (9 * b) := by positivity
  constructor
  · refine le_of_mul_le_mul_right ?_ b0; linarith
  · have : U * (6 * b ^ 2 / ρ) ≤ b := by linarith
    rw [mul_div_assoc', div_le_iff₀ ρ0] at this
    refine le_of_mul_le_mul_right ?_ b0; linarith

section
variable (a0 : 0 ≤ a) (b0 : 0 < b) (r0 : 0 ≤ r) (ρ0 : 0 < ρ) (dl : ∀ t ∈ Icc 0 T, HasDerivAt l (r * (θ t - Real.exp (l t) * a)) t)
  (dθ : ∀ t ∈ Icc 0 T, HasDerivAt θ (2 * ρ * (Real.exp (l t) * (b * (2 * c t - c t ^ 2 * (1 + 2 * Real.exp (l t)))) - θ t)) t)
  (dc : ∀ t ∈ Icc 0 T, HasDerivAt c (ρ * g t) t) (dg : ∀ t ∈ Icc 0 T, HasDerivAt g (2 * b * Real.exp (l t) * (1 - c t * (1 + Real.exp (l t))) - ρ * g t) t)
  (use : lacks (c 0) (g 0) ≤ 1) {U : ℝ} (U0 : 0 < U) (level : U * (9 * b + 6 * b ^ 2 / ρ) ≤ b - a) (small : ∀ t ∈ Icc 0 T, Real.exp (l t) ≤ U)
include a0 b0 r0 ρ0 dl dθ dc dg use U0 level small

omit dl dθ in
/-- How fast it rises, at least. -/
theorem pace {t : ℝ} (ht : t ∈ Icc 0 T) : r * Real.exp (l t) * (b - a - U * (9 * b + 6 * b ^ 2 / ρ)) ≤
    r * Real.exp (l t) * (b - a - b * Real.exp (l t) * (c t + c t ^ 2) - 2 * b ^ 2 * Real.exp (l t) / ρ * (1 - c t * (1 + Real.exp (l t))) ^ 2)
        + r * ρ / 2 * (g t - 2 * b * Real.exp (l t) * (1 - c t * (1 + Real.exp (l t))) / ρ) ^ 2 := by
  obtain ⟨s1, s2⟩ := sizes a0 b0 ρ0 U0 level
  have p := Real.exp_pos (l t)
  have uU := small t ht
  obtain ⟨k1, k2⟩ := bounds (in_bounds b0 dc dg (fun x hx => ⟨by linarith [small x hx], by nlinarith [small x hx]⟩) use ht) p.le (by linarith)
  have h1 : b * Real.exp (l t) * (c t + c t ^ 2) ≤ b * U * 9 := (mul_le_mul_of_nonneg_left k1 (by positivity)).trans (by nlinarith)
  have h2 : 2 * b ^ 2 * Real.exp (l t) / ρ * (1 - c t * (1 + Real.exp (l t))) ^ 2 ≤ 2 * b ^ 2 * U / ρ * 3 := mul_le_mul (by gcongr) k2 (sq_nonneg _) (by positivity)
  have e : U * (9 * b + 6 * b ^ 2 / ρ) = b * U * 9 + 2 * b ^ 2 * U / ρ * 3 := by ring
  have h3 : 0 ≤ r * ρ / 2 * (g t - 2 * b * Real.exp (l t) * (1 - c t * (1 + Real.exp (l t))) / ρ) ^ 2 := by positivity
  have := mul_le_mul_of_nonneg_left (show b - a - U * (9 * b + 6 * b ^ 2 / ρ) ≤ b - a - b * Real.exp (l t) * (c t + c t ^ 2) - 2 * b ^ 2 * Real.exp (l t) / ρ * (1 - c t * (1 + Real.exp (l t))) ^ 2 by linarith) (show 0 ≤ r * Real.exp (l t) by positivity)
  linarith

/-- **The use read from the critic, the same floor.** -/
theorem kept_off {m : ℝ} (hm : m ≤ l 0) (start : m + r / (2 * ρ) * (a * Real.exp m - θ 0) + r / 4 ≤ l 0) {t : ℝ} (ht : t ∈ Icc 0 T) : Real.exp m ≤ Real.exp (l t) := by
  have k0 : 0 ≤ r / (2 * ρ) := by positivity
  have P : ∀ s ∈ Icc 0 T, l 0 + r / (2 * ρ) * θ 0 - r / 4 * lacks (c 0) (g 0) ≤ l s + r / (2 * ρ) * θ s - r / 4 * lacks (c s) (g s) := fun s hs =>
    stays (f := fun x => l x + r / (2 * ρ) * θ x - r / 4 * lacks (c x) (g x)) (fun x hx => rises ρ0 (dl x hx) (dθ x hx) (dc x hx) (dg x hx)) le_rfl (fun x hx _ =>
      le_trans (mul_nonneg (by positivity) (by linarith)) (pace a0 b0 r0 ρ0 dc dg use U0 level small hx)) hs
  refine Real.exp_le_exp.2 (stays dl hm (fun x hx h => mul_nonneg r0 ?_) ht)
  have e := mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 h.le) a0
  by_contra! bad
  have h1 := mul_le_mul_of_nonneg_left (show θ x ≤ a * Real.exp m by linarith) k0
  have h2 := mul_le_mul_of_nonneg_left use (show 0 ≤ r / 4 by positivity)
  have h3 : 0 ≤ r / 4 * lacks (c x) (g x) := by unfold lacks; positivity
  linarith [P x hx]

/-- **And it gets there**: how long it can stay under `U`. -/
theorem gets_there {m Θ : ℝ} (hm : m ≤ l 0) (start : m + r / (2 * ρ) * (a * Real.exp m - θ 0) + r / 4 ≤ l 0) (h0 : θ 0 ≤ Θ) (hΘ : U * b ≤ Θ) (T0 : 0 ≤ T) :
    r * Real.exp m * (b - a - U * (9 * b + 6 * b ^ 2 / ρ)) * T ≤ Real.log U + r / (2 * ρ) * (Θ - θ 0) + r / 4 - l 0 := by
  have k0 : 0 ≤ r / (2 * ρ) := by positivity
  have hT : T ∈ Icc 0 T := ⟨T0, le_rfl⟩
  set δ := b - a - U * (9 * b + 6 * b ^ 2 / ρ) with hδ
  have δ0 : 0 ≤ δ := by linarith
  have P := stays (f := fun x => l x + r / (2 * ρ) * θ x - r / 4 * lacks (c x) (g x) - r * Real.exp m * δ * x) (fun x hx => (rises ρ0 (dl x hx) (dθ x hx) (dc x hx) (dg x hx)).sub ((hasDerivAt_id x).const_mul (r * Real.exp m * δ))) le_rfl (fun x hx _ => by
    have h1 := pace a0 b0 r0 ρ0 dc dg use U0 level small hx
    have h2 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (kept_off a0 b0 r0 ρ0 dl dθ dc dg use U0 level small hm start hx) r0) δ0
    linarith) hT
  have θT := stays (f := fun x => -θ x) (m := -Θ) (fun x hx => (dθ x hx).neg) (by linarith) (fun x hx h => by
    have p := Real.exp_pos (l x)
    have h1 : b * (2 * c x - c x ^ 2 * (1 + 2 * Real.exp (l x))) ≤ b * 1 := mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (c x - 1), mul_nonneg (sq_nonneg (c x)) p.le]) b0.le
    have h2 := mul_le_mul_of_nonneg_left h1 p.le
    have h3 := mul_le_mul_of_nonneg_right (small x hx) b0.le
    have : 0 ≤ 2 * ρ * (θ x - Real.exp (l x) * (b * (2 * c x - c x ^ 2 * (1 + 2 * Real.exp (l x))))) := mul_nonneg (by positivity) (by linarith)
    linarith) hT
  have h1 := mul_le_mul_of_nonneg_left (show θ T ≤ Θ by linarith) k0
  have h2 := mul_le_mul_of_nonneg_left use (show 0 ≤ r / 4 by positivity)
  have h3 : 0 ≤ r / 4 * lacks (c T) (g T) := by unfold lacks; positivity
  have h4 : l T ≤ Real.log U := (Real.le_log_iff_exp_le U0).2 (small T hT)
  simp only [mul_zero, sub_zero] at P
  linarith

end

end ActorReads
end Bamdp
#print axioms Bamdp.ActorReads.in_bounds
#print axioms Bamdp.ActorReads.rises
#print axioms Bamdp.ActorReads.kept_off
#print axioms Bamdp.ActorReads.gets_there
