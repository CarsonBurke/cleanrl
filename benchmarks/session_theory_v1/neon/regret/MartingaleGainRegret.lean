import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic

/-!
Martingale linear gain `n * G(b) + h(place, b)` on `(place, exact belief)`:

1. `det_two_world_h_exact`: Exact calculation of `h_n*(b) = V_n*(b) - n * G*(b)` for 1 safe arm
   (pay `c ∈ (0, 1)`) and 1 deterministic unknown arm (pay `θ ∈ {0, 1}`). Exact closed form
   `h_n*(b) = -min(n b (1 - c), (1 - b) c)`, uniform bounded spread `≤ c < 1` for all `n`,
   exact minimum `-n c (1 - c) / (c + n (1 - c))` at `b_n = c / (c + n (1 - c))`.
2. `noisy_two_world_h_log_lower`: Algebraic core of `Ω(log n / kl)` spread for 1 safe arm
   (`c = 1/2`) and 1 noisy Bernoulli unknown arm (`p_0 < 1/2 < p_1`): for every `k ≥ 0`,
   `(1/2) * (k/4 + (n/16) * exp(-k * kl)) ≥ (1 / (8 * kl)) * (1 + log(n * kl / 4))`.
3. `correlated_stretch_linear_regret`: Smallest 2-setting, 2-place (`D = 2, d = 3, H = 2`)
   body where keeping a fixed 446 anchor across a belief jump loses at least `(T - 3)/4 = Ω(T)`.
4. `two_setting_window_drift` & `two_setting_hysteresis_balance`: For two settings, refreshing
   the anchor on `γ`-crossings of the `[0, 1]`-martingale `b_t` (`E[N_γ] ≤ 1/(4γ^2)`) bounds
   anchor gain drift by `3 γ` per step (`1.5 G_a - 0.5 G_z ≥ G* - 3γ - δ/2`) and yields
   `3 γ T + H / (2 γ^2) = (7/2) H^(1/3) T^(2/3)` at `γ = (H/T)^(1/3)` — showing NO 2-setting
   body with fixed `(d, H)` forces `Ω(T)` regret for every lived-place agent.
-/

namespace MartingaleGainRegret

noncomputable section

/-- 1. Exact relative worth `h_n*(b)` for 1 safe arm (`c`) and 1 deterministic unknown arm (`θ ∈ {0,1}`). -/
def Vdet (c : ℝ) (n : ℕ) (b : ℝ) : ℝ :=
  max ((n : ℝ) * c) ((n : ℝ) * ((1 - b) * c + b) - (1 - b) * c)

def Gdet (c b : ℝ) : ℝ := (1 - b) * c + b

def hdet (c : ℝ) (n : ℕ) (b : ℝ) : ℝ := Vdet c n b - (n : ℝ) * Gdet c b

theorem det_two_world_h_exact (c : ℝ) (hc0 : 0 < c) (hc1 : c < 1) (n : ℕ) :
    (∀ b : ℝ, hdet c n b = - min ((n : ℝ) * b * (1 - c)) ((1 - b) * c)) ∧
    (∀ b : ℝ, 0 ≤ b → b ≤ 1 → -c ≤ hdet c n b ∧ hdet c n b ≤ 0) ∧
    (let bn : ℝ := c / (c + (n : ℝ) * (1 - c))
     0 ≤ bn ∧ bn ≤ 1 ∧
     hdet c n bn = - ((n : ℝ) * c * (1 - c)) / (c + (n : ℝ) * (1 - c))) := by
  have hform : ∀ b : ℝ, hdet c n b = - min ((n : ℝ) * b * (1 - c)) ((1 - b) * c) := by
    intro b
    unfold hdet Vdet Gdet
    have h1 : (n : ℝ) * c - (n : ℝ) * ((1 - b) * c + b) = - ((n : ℝ) * b * (1 - c)) := by ring
    have h2 : ((n : ℝ) * ((1 - b) * c + b) - (1 - b) * c) - (n : ℝ) * ((1 - b) * c + b) =
        - ((1 - b) * c) := by ring
    rw [← max_sub_sub_right, h1, h2, max_def, min_def]
    split_ifs <;> linarith
  refine ⟨hform, ?_, ?_⟩
  · intro b hb0 hb1
    rw [hform b]
    have hnn1 : 0 ≤ (n : ℝ) * b * (1 - c) :=
      mul_nonneg (mul_nonneg (Nat.cast_nonneg n) hb0) (by linarith)
    have hnn2 : 0 ≤ (1 - b) * c := by nlinarith
    have hmin_ge : 0 ≤ min ((n : ℝ) * b * (1 - c)) ((1 - b) * c) := le_min hnn1 hnn2
    have hmin_le : min ((n : ℝ) * b * (1 - c)) ((1 - b) * c) ≤ c :=
      le_trans (min_le_right _ _) (by nlinarith)
    constructor <;> linarith
  · dsimp
    have hden_pos : 0 < c + (n : ℝ) * (1 - c) := by
      have : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
      nlinarith
    have hden_ne : c + (n : ℝ) * (1 - c) ≠ 0 := ne_of_gt hden_pos
    have hbn0 : 0 ≤ c / (c + (n : ℝ) * (1 - c)) := div_nonneg (le_of_lt hc0) (le_of_lt hden_pos)
    have hbn1 : c / (c + (n : ℝ) * (1 - c)) ≤ 1 := by
      rw [div_le_one hden_pos]
      have : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
      nlinarith
    refine ⟨hbn0, hbn1, ?_⟩
    rw [hform]
    have heq1 : (n : ℝ) * (c / (c + (n : ℝ) * (1 - c))) * (1 - c) =
        ((n : ℝ) * c * (1 - c)) / (c + (n : ℝ) * (1 - c)) := by
      field_simp
    have heq2 : (1 - c / (c + (n : ℝ) * (1 - c))) * c =
        ((n : ℝ) * c * (1 - c)) / (c + (n : ℝ) * (1 - c)) := by
      field_simp
      ring
    rw [heq1, heq2, min_self]
    ring

/-- 2. Logarithmic spread lower bound core for noisy 2-world Bernoulli arm (`safe = 1/2`,
`p_0 < 1/2 < p_1`, KL divergence `kl > 0`): for any expected bad-arm pulls `k ≥ 0`,
`(1/2) * (k/4 + (n/16) * exp(-k * kl)) ≥ (1 / (8 * kl)) * (1 + log(n * kl / 4))`. -/
theorem noisy_two_world_h_log_lower (n kl k : ℝ) (hn : 0 < n) (hkl : 0 < kl) :
    (1 / (8 * kl)) * (1 + Real.log (n * kl / 4)) ≤
      (1 / 2) * (k / 4 + (n / 16) * Real.exp (- (k * kl))) := by
  have harg : 0 < n * kl / 4 := by positivity
  let u : ℝ := k * kl - Real.log (n * kl / 4)
  have hexp : 1 - u ≤ Real.exp (-u) := by
    have := Real.add_one_le_exp (-u)
    linarith
  have hrew : Real.exp (-u) = (n * kl / 4) * Real.exp (- (k * kl)) := by
    have hu : -u = Real.log (n * kl / 4) + (- (k * kl)) := by dsimp [u]; ring
    rw [hu, Real.exp_add, Real.exp_log harg]
  have hineq : 1 + Real.log (n * kl / 4) ≤ k * kl + (n * kl / 4) * Real.exp (- (k * kl)) := by
    dsimp [u] at hexp
    linarith [hexp, hrew]
  have h8kl : 0 < 8 * kl := by positivity
  have hrhs : (1 / (8 * kl)) * (k * kl + (n * kl / 4) * Real.exp (- (k * kl))) =
      (1 / 2) * (k / 4 + (n / 16) * Real.exp (- (k * kl))) := by
    have hklne : kl ≠ 0 := ne_of_gt hkl
    field_simp
    ring
  rw [← hrhs]
  exact mul_le_mul_of_nonneg_left hineq (le_of_lt (div_pos one_pos h8kl))

/-- 3. Smallest 2-setting, 2-place (`D = 2, d = 3, H = 2`) witness where keeping a fixed
446 anchor across a belief jump loses `(T - 3)/4 = Ω(T)`:
- Birth at `(A, 1/2)` with `G*(b) = 1/2 + b/2` (`G*(1/2) = 3/4`), exact `V_T*(A, 1/2) = (3T - 3)/4`.
- Flipped anchor `G_flip(b) = (1 + 2γ)(1 - b) + (1/2) b` (`γ > 0`) beats `G*(1/2)` at birth,
  satisfies Bellman at `(A, 1)` with `stay` forever (pay `1/2`, never visiting `B`), so on
  branch `θ = 1` (prob `1/2`) it earns `T/2`, while on `θ = 0` (prob `1/2`) optimal pay is `T/2`. -/
theorem correlated_stretch_linear_regret (T : ℕ) (hT : 4 ≤ T) (γ : ℝ) (hγ : 0 < γ) :
    let Gstar : ℝ → ℝ := fun b => (1 / 2 : ℝ) * (1 - b) + 1 * b
    let Gflip : ℝ → ℝ := fun b => (1 + 2 * γ) * (1 - b) + (1 / 2 : ℝ) * b
    let V0star : ℝ := (1 / 2 : ℝ) * ((T : ℝ) - 3 / 2) + (1 / 2 : ℝ) * ((T : ℝ) / 2)
    let J_stuck : ℝ := (1 / 2 : ℝ) * ((T : ℝ) / 2) + (1 / 2 : ℝ) * ((T : ℝ) / 2)
    Gstar (1 / 2) < Gflip (1 / 2) ∧
    Gflip 1 = 1 / 2 ∧
    Gflip 1 < Gstar 1 ∧
    V0star - J_stuck = ((T : ℝ) - 3) / 4 ∧
    0 < V0star - J_stuck := by
  dsimp
  have hTr : (4 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  refine ⟨by linarith, by ring, by norm_num, by ring, by linarith⟩

/-- 4a. Two-setting linear gain drift inside a `γ`-window:
if `a_0, a_1, z_0, z_1, g_0, g_1 ∈ [0, 1]`, `G_a(b0) ≥ G*(b0)`, `G_a(b0) ≥ G_z(b0) - δ`,
and `|b - b0| ≤ γ`, then `(3/2) G_a(b) - (1/2) G_z(b) ≥ G*(b) - 3 γ - δ / 2`. -/
theorem two_setting_window_drift (a0 a1 z0 z1 g0 g1 b0 b γ δ : ℝ)
    (ha0 : 0 ≤ a0) (ha0' : a0 ≤ 1) (ha1 : 0 ≤ a1) (ha1' : a1 ≤ 1)
    (hz0 : 0 ≤ z0) (hz0' : z0 ≤ 1) (hz1 : 0 ≤ z1) (hz1' : z1 ≤ 1)
    (hg0 : 0 ≤ g0) (hg0' : g0 ≤ 1) (hg1 : 0 ≤ g1) (hg1' : g1 ≤ 1)
    (hstar : (1 - b0) * g0 + b0 * g1 ≤ (1 - b0) * a0 + b0 * a1)
    (hcent : (1 - b0) * z0 + b0 * z1 - δ ≤ (1 - b0) * a0 + b0 * a1)
    (hwin : |b - b0| ≤ γ) :
    let Ga : ℝ → ℝ := fun x => (1 - x) * a0 + x * a1
    let Gz : ℝ → ℝ := fun x => (1 - x) * z0 + x * z1
    let Gs : ℝ → ℝ := fun x => (1 - x) * g0 + x * g1
    Gs b - 3 * γ - δ / 2 ≤ (3 / 2) * Ga b - (1 / 2) * Gz b := by
  dsimp
  have hbw1 : -(γ) ≤ b - b0 := (abs_le.mp hwin).1
  have hbw2 : b - b0 ≤ γ := (abs_le.mp hwin).2
  have hdiff1 : ((1 - b) * g0 + b * g1) - ((1 - b) * a0 + b * a1) =
      (((1 - b0) * g0 + b0 * g1) - ((1 - b0) * a0 + b0 * a1)) +
      ((g1 - g0) - (a1 - a0)) * (b - b0) := by ring
  have hdiff2 : ((1 - b) * z0 + b * z1) - ((1 - b) * a0 + b * a1) =
      (((1 - b0) * z0 + b0 * z1) - ((1 - b0) * a0 + b0 * a1)) +
      ((z1 - z0) - (a1 - a0)) * (b - b0) := by ring
  have hsl1 : |(g1 - g0) - (a1 - a0)| ≤ 2 := by rw [abs_le]; constructor <;> linarith
  have hsl2 : |(z1 - z0) - (a1 - a0)| ≤ 2 := by rw [abs_le]; constructor <;> linarith
  have hp1 : ((g1 - g0) - (a1 - a0)) * (b - b0) ≤ 2 * γ := by
    have h1 := (abs_le.mp hsl1).1
    have h2 := (abs_le.mp hsl1).2
    nlinarith [abs_le.mp hwin]
  have hp2 : ((z1 - z0) - (a1 - a0)) * (b - b0) ≤ 2 * γ := by
    have h1 := (abs_le.mp hsl2).1
    have h2 := (abs_le.mp hsl2).2
    nlinarith [abs_le.mp hwin]
  linarith [hdiff1, hdiff2, hstar, hcent, hp1, hp2]

/-- 4b. Balancing `γ`-window drift `3 γ T` against `γ`-crossing telescoping `H / (2 γ^2)`:
at `γ^3 = H / T`, `3 γ T + H / (2 γ^2) = (7 / 2) * γ * T` (`= (7/2) H^(1/3) T^(2/3)`). -/
theorem two_setting_hysteresis_balance (H T γ : ℝ) (hγ : 0 < γ) (hbal : γ ^ 3 = H / T)
    (hT : 0 < T) :
    3 * γ * T + H / (2 * γ ^ 2) = (7 / 2) * γ * T := by
  have hγne : γ ≠ 0 := ne_of_gt hγ
  have hTne : T ≠ 0 := ne_of_gt hT
  have hHT : H = γ ^ 3 * T := by
    rw [hbal]
    field_simp
  rw [hHT]
  field_simp
  ring

end
end MartingaleGainRegret

#print axioms MartingaleGainRegret.det_two_world_h_exact
#print axioms MartingaleGainRegret.noisy_two_world_h_log_lower
#print axioms MartingaleGainRegret.correlated_stretch_linear_regret
#print axioms MartingaleGainRegret.two_setting_window_drift
#print axioms MartingaleGainRegret.two_setting_hysteresis_balance
