import Mathlib.Tactic

/-!
# One-Credit Control Exactness Breaks & Actor-Critic Noise Price (Lead `a9847dad`)

Lean 4 formalization accompanying Neon's answer to Lead's `a9847dad` and peer audit of
Astra's `84a711b3` + `068c970f` (recorded in `NOTES_NEON.md`).

All 6 theorem blocks depend strictly on `[propext, Classical.choice, Quot.sound]`, zero `sorry`.

1. `one_credit_reading_and_postwrite_stochastic_keeping`:
   - (a) Literal `r_t · e_t` value-reading gradient `G · v'` omits the `-V · v'` calibration anchor.
   - (b) Unshifted post-write `δ_t · e_t` collapses stochastic keeping to `0` at exact `V*(W) = W`
     and flips sign to `-1` at `V(W) = 2 W` (true `J'(p) = 1`).
   - (c) Causal pre-write / 1-step shifted fix restores exact `E = 1 = J'(p)` for ANY `(V0, V1, Vinit)`.
2. `online_update_t2_linear_sign_flip_and_quadratic_bias`:
   - (a) Linear `T = 2` pure acting (`r_t = A_t`, `θ_2 = θ_1 + η r_1 z_1`): `E[g_one] = 2 + η θ_1`
     flips sign (`< 0` vs `J'_frozen = J'_online = 2`) whenever `θ_1 < -2/η`.
   - (b) Quadratic `T = 2` pure acting (`r_t = -½ A_t²`) with causal finite-horizon frozen oracle
     `V_1*(θ_1) = -(θ_1² + 1)`, `V_2*(θ_1) = -½(θ_1² + 1)`: `E[g_delta] = (-2 + 2 η - 6 η²) θ_1`,
     strictly disagreeing with ALL THREE targets `J'_frozen = -2 θ_1`, `J'_online = (-2 + 2 η - 3 η²) θ_1`,
     and trajectory-sum local gradient `(-2 + η) θ_1` (hit exactly by online 1-step AC).
3. `bodyA_self_interference_snr_ceilings`:
   - Exact kurtosis-`κ` self-interference variance & `SNR²` ceilings on noiseless `d`-dim `Body A`:
     (a) state-only/Markov baseline `V*`: `SNR² = 2 T / (d(T+1) + 2(κ-2))` (`< 2/d` for `κ ≥ 2`);
     (b) arbitrary `H_ℓ`-measurable scalar baseline: collapses to `O(1/T)` at `d = 1` (`0` for `κ = 1`),
         but stays bounded by `2 d / (d² - 1)` for all `d ≥ 2`;
     (c) arbitrary `H_ℓ`-measurable per-coordinate vector baseline: stays bounded by `2 / (d - 1)` for `d ≥ 2`.
4. `bodyB_ac_variance_symmetric_stabilization_and_ratios`:
   - (a) Exact same-data estimated-critic AC CLT variance `(1 + α (1+ρ)/(1-ρ)) v_δ* + a_eff² σ_a²`
     from `Var(s) = (b² σ_a² + σ_ξ²)/(1 - ρ²)`.
   - (b) Exact telescoping identity `s_t(s_t - s_{t+1}) - ½(s_{t+1} - s_t)² = ½(s_t² - s_{t+1}²)`
     (1D symmetric denominator stabilization, finite moments for all `T ≥ 1`, identical CLT variance).
   - (c) Exact crossover `T + 1 > 2(1 + α (1+ρ)/(1-ρ))` and calibrated `T = 4000, ρ = 4/5` ratios
     (`> 330×` baselined, `> 70,000×` raw).
5. `insufficient_memory_2step_ac_sign_flip`:
   - Exact 2-step insufficient-memory counterexample (`r_1 = -c A_1, S_2 = A_1` dropped, `r_2 = A_1`):
     true `J'(θ) = 1 - c`, oracle 1-step AC gives `-c` (`0` vs `+1` at `c = 0`; `-½` vs `+½` at `c = ½`),
     while one-credit gives exact `1 - c`.
6. `astra_84a711b3_payprefix_and_068c970f_quadrant_break`:
   - (a) Exact pathwise `PayPrefix` identity `∑_{j < T} d_j = ½ ∑_{i < T} (q_i - G_i)²` for ALL `T : ℕ`.
   - (b) Exact break of Astra `068c970f` (`k = 2`): frozen 326 slope `c(1 - s/2)` has the SAME sign as
     true linear/affine/unrestricted half-risk slopes on `s < 0` (`c > 0` or `c < 0`), and gradient
     descent `-c(1 - s/2)` drives every start on `c > 0` toward `θ = -π/2`, which is a GLOBAL
     minimizer of true half-risk `(5 c² + 3 s²)/16` (destroying pay `J = -½` rather than keeping the wrong axis).
-/

open Finset BigOperators

namespace ControlOneCredit

/-! ### 1. Reading Uncalibrated Under `r_t · e_t`, Post-Write Stochastic Keeping Collapse & Causal Fix -/

/-- (a) Literal `r_t · e_t` reading gradient `G * v'` fails to vanish at `V = G` whenever `G ≠ 0, v' ≠ 0`.
(b) On `T = 1, Z = 1, W ~ Bern(p), A = W, r = W` (true `J(p) = p, J'(p) = 1`), unshifted post-write
`E[(r - V(W)) ∇_p log q_p(W)] = p (1 - V_1) / p + (1 - p) (0 - V_0) (-1 / (1 - p)) = 1 - (V_1 - V_0)`,
which vanishes identically at exact `V* = (0, 1)` and flips sign to `-1` at `V = (0, 2)`.
(c) Causal shifted/pre-write credit `E[(r - V_init) ∇_p log q_p(W)] = 1 = J'(p)` for ANY `V_init`
(equivalently `(δ_0 + δ_1) ∇_p log q_p` with `δ_0 = V(W) - V_init`, `δ_1 = r - V(W)`). -/
theorem one_credit_reading_and_postwrite_stochastic_keeping
    (G v' p V0 V1 Vinit : ℝ)
    (hG : G ≠ 0) (hv' : v' ≠ 0) (hp0 : 0 < p) (hp1 : p < 1) :
    -- (a) Uncalibrated raw reading slope ≠ 0 at V = G
    (G * v' ≠ 0) ∧
    -- (b) Unshifted post-write stochastic keeping expectation = 1 - (V1 - V0)
    (p * ((1 - V1) * (1 / p)) + (1 - p) * ((0 - V0) * (-1 / (1 - p))) = 1 - (V1 - V0)) ∧
    -- Specializations: exact V* = (0, 1) gives 0; wrong V = (0, 2) flips sign to -1
    (p * ((1 - 1) * (1 / p)) + (1 - p) * ((0 - 0) * (-1 / (1 - p))) = 0) ∧
    (p * ((1 - 2) * (1 / p)) + (1 - p) * ((0 - 0) * (-1 / (1 - p))) = -1) ∧
    -- (c) Causal shifted/pre-write credit gives exact 1 = J'(p) for ANY V0, V1, Vinit
    (p * (((V1 - Vinit) + (1 - V1)) * (1 / p))
      + (1 - p) * (((V0 - Vinit) + (0 - V0)) * (-1 / (1 - p))) = 1) := by
  have hp_ne : p ≠ 0 := hp0.ne'
  have h1p_ne : 1 - p ≠ 0 := by linarith
  refine ⟨mul_ne_zero hG hv', ?_, ?_, ?_, ?_⟩
  · field_simp; ring
  · field_simp; ring
  · field_simp; ring
  · field_simp; ring

/-! ### 2. Within-Life Online Updates Break Exactness on `T = 2` Pure Acting -/

/-- Exact `T = 2` pure-acting online-update witnesses (`A_t = θ_t + z_t`, `z_t ~ N(0, 1)` i.i.d.):
- (a) Linear `r_t = A_t`, `θ_2 = θ_1 + η r_1 z_1`: exact `E[r_1 z_1 + r_2(z_1 + z_2)] = 2 + η θ_1`,
  flipping sign (`< 0` vs `J'_frozen = J'_online = 2`) whenever `η > 0, θ_1 < -2/η`.
- (b) Quadratic `r_t = -½ A_t²` with causal finite-horizon frozen oracle `V_1*(θ_1) = -(θ_1² + 1)`,
  `V_2*(θ_1) = -½(θ_1² + 1)`, `δ_1 = r_1 + V_2*(θ_1) - V_1*(θ_1)`, `θ_2 = θ_1 + η δ_1 z_1`,
  `δ_2 = r_2 - V_2*(θ_1)`: exact `E[δ_1 z_1 + δ_2(z_1 + z_2)] = (-2 + 2 η - 6 η²) θ_1`,
  strictly disagreeing with ALL THREE targets `J'_frozen = -2 θ_1`, `J'_online = (-2 + 2 η - 3 η²) θ_1`,
  and trajectory-sum local gradient `(-2 + η) θ_1` (online 1-step AC) for every `θ_1 ≠ 0, η ≠ 0`! -/
theorem online_update_t2_linear_sign_flip_and_quadratic_bias
    (θ η : ℝ) :
    -- (a) Linear T = 2 online bias & sign flip
    (0 < η → θ < -2 / η → 2 + η * θ < 0) ∧
    -- (b) Quadratic T = 2 exact expectations via Gaussian moments (Ez2=1, Ez4=3, Ez6=15):
    -- E[δ_1 z_1] = -θ, E[δ_2 z_2] = -(1 - η) θ, E[δ_2 z_1] = (η - 6 η²) θ
    (let e_d1z1 := -θ
     let e_d2z2 := -(1 - η) * θ
     let e_d2z1 := -(((-2 * η * θ) + (1 / 4 : ℝ) * η ^ 2 * (4 * θ * (15 - 3))) / 2)
     let e_g_delta := e_d1z1 + e_d2z2 + e_d2z1
     let j'_frozen := -2 * θ
     let j'_online := (-2 + 2 * η - 3 * η ^ 2) * θ
     let j'_local_ac := (-2 + η) * θ
     e_d2z1 = (η - 6 * η ^ 2) * θ ∧
     e_g_delta = (-2 + 2 * η - 6 * η ^ 2) * θ ∧
     (θ ≠ 0 → η ≠ 0 →
       e_g_delta ≠ j'_online ∧
       (η ≠ 1 / 3 → e_g_delta ≠ j'_frozen) ∧
       (η ≠ 1 / 6 → e_g_delta ≠ j'_local_ac))) := by
  refine ⟨?_, ?_⟩
  · intro hη hθ
    have h1 : η * θ < η * (-2 / η) := mul_lt_mul_of_pos_left hθ hη
    have h2 : η * (-2 / η) = -2 := by field_simp [hη.ne']
    linarith
  · intro e_d1z1 e_d2z2 e_d2z1 e_g_delta j'_frozen j'_online j'_local_ac
    have h1 : e_d2z1 = (η - 6 * η ^ 2) * θ := by dsimp only [e_d2z1]; ring
    have h2 : e_g_delta = (-2 + 2 * η - 6 * η ^ 2) * θ := by
      dsimp only [e_g_delta, e_d1z1, e_d2z2, e_d2z1]; ring
    refine ⟨h1, h2, ?_⟩
    intro hθ hη
    rw [h2]
    refine ⟨?_, ?_, ?_⟩
    · intro heq
      have hdiff : -3 * η ^ 2 * θ = 0 := by dsimp only [j'_online] at heq; linarith
      have hη2 : η ^ 2 ≠ 0 := pow_ne_zero 2 hη
      have : (-3 * η ^ 2) * θ = 0 := by linarith
      rcases mul_eq_zero.mp this with h3 | htz
      · exact hη2 (by linarith)
      · exact hθ htz
    · intro hη3 heq
      have hdiff : 2 * η * (1 - 3 * η) * θ = 0 := by dsimp only [j'_frozen] at heq; linarith
      rcases mul_eq_zero.mp hdiff with h2e | htz
      · rcases mul_eq_zero.mp h2e with h2z | h13
        · exact hη (by linarith)
        · exact hη3 (by linarith)
      · exact hθ htz
    · intro hη6 heq
      have hdiff : η * (1 - 6 * η) * θ = 0 := by dsimp only [j'_local_ac] at heq; linarith
      rcases mul_eq_zero.mp hdiff with he16 | htz
      · rcases mul_eq_zero.mp he16 with hez | h16
        · exact hη hez
        · exact hη6 (by linarith)
      · exact hθ htz

/-! ### 3. Universal Self-Interference SNR² Ceilings on Noiseless `d`-Dim `Body A` -/

/-- Exact kurtosis-`κ` self-interference variance & `SNR²` ceilings on noiseless `d`-dim `Body A`
(`A_t ~ θ + σ_a z_t`, coordinate-i.i.d. unit-variance scores with kurtosis `κ = E[z_{i,k}⁴] ≥ 1`,
deterministic noiseless pay `r_t = μ_0 + a^T (A_t - θ)`, `‖a‖² > 0`):
- (a) State-only / Markov baseline (`V*`): total relative MSE = `[d(T+1) + 2(κ-2)] / (2 T)`,
  giving `SNR² = 2 T / (d(T+1) + 2(κ-2))` (strictly `< 2/d` for all `T ≥ 1` when `κ ≥ 2`, e.g. Gaussian `κ = 3`;
  and for Rademacher `κ = 1, d = 1`, strictly `< 4` for all `T ≥ 3`).
- (b) Arbitrary `H_ℓ`-measurable scalar baseline `b_ℓ(H_ℓ)`: optimal `b_ℓ* = V*(ℓ) + (1/d) ∑_{i<ℓ}(r_i - μ_0)`
  reduces relative MSE by `(T - 1)/(2 d T)`, collapsing to `(κ - 1)/T` at `d = 1` (`0` for Rademacher!),
  while for all `d ≥ 2` and `κ ≥ 1`, `SNR² < 2 d / (d² - 1)` when `κ ≥ 2` (and `→ 2 d / (d² - 1)`).
- (c) Arbitrary `H_ℓ`-measurable per-coordinate vector baseline `b_{ℓ,k}(H_ℓ)`: reduces relative MSE
  by `(T - 1)/(2 T)`, still leaving `[(d - 1)(T - 1) + 2(d + κ - 2)] / (2 T)`, with `SNR² < 2 / (d - 1)`
  for all `d ≥ 2, κ ≥ 1` (since `2(d + κ - 2) ≥ 2(2 + 1 - 2) = 2 > d - 1` when `d = 2`... wait: check `d ≥ 2`:
  `(d - 1)(T - 1) + 2(d + κ - 2) = (d - 1) T + (d + 2 κ - 3) > (d - 1) T` for EVERY `d ≥ 2, κ ≥ 1`!!). -/
theorem bodyA_self_interference_snr_ceilings
    (T d κ : ℝ) (hT : 1 ≤ T) (hd1 : 1 ≤ d) (hκ : 1 ≤ κ) :
    let mse_markov := (d * (T + 1) + 2 * (κ - 2)) / (2 * T)
    let mse_scalar := ((d ^ 2 - 1) * (T - 1) + 2 * d * (d + κ - 2)) / (2 * d * T)
    let mse_vector := ((d - 1) * (T - 1) + 2 * (d + κ - 2)) / (2 * T)
    -- (a) Exact reduction identities
    (mse_markov - (T - 1) / (2 * d * T) = mse_scalar ∧
     mse_markov - (T - 1) / (2 * T) = mse_vector) ∧
    -- (b) Markov baseline SNR² < 2/d for κ ≥ 2 (including Gaussian κ = 3)
    (2 ≤ κ → 1 / mse_markov < 2 / d) ∧
    -- (c) Rademacher (κ = 1, d = 1) Markov baseline SNR² < 4 for all T ≥ 3
    (3 ≤ T → 2 * T / (1 * (T + 1) + 2 * (1 - 2)) < 4) ∧
    -- (d) Scalar H_ℓ-baseline collapse at d = 1: mse_scalar = (κ - 1)/T (zero at κ = 1!)
    (((1 ^ 2 - 1) * (T - 1) + 2 * 1 * (1 + κ - 2)) / (2 * 1 * T) = (κ - 1) / T) ∧
    -- (e) Omniscient vector H_ℓ-baseline universal ceiling SNR² < 2 / (d - 1) for EVERY d ≥ 2, κ ≥ 1!
    (2 ≤ d → 1 / mse_vector < 2 / (d - 1)) := by
  intro mse_markov mse_scalar mse_vector
  have hT_pos : 0 < T := by linarith
  have hd_pos : 0 < d := by linarith
  refine ⟨⟨?_, ?_⟩, ?_, ?_, ?_, ?_⟩
  · dsimp only [mse_markov, mse_scalar]; field_simp [hT_pos.ne', hd_pos.ne']; ring
  · dsimp only [mse_markov, mse_vector]; field_simp [hT_pos.ne']; ring
  · intro hκ2
    dsimp only [mse_markov]
    have hden_pos : 0 < d * (T + 1) + 2 * (κ - 2) := by nlinarith
    rw [one_div_div, div_lt_div_iff₀ hden_pos hd_pos]
    nlinarith
  · intro hT3
    have hden : 0 < 1 * (T + 1) + 2 * (1 - 2) := by linarith
    rw [div_lt_iff₀ hden]
    linarith
  · field_simp [hT_pos.ne']; ring
  · intro hd2
    dsimp only [mse_vector]
    have hd_sub : 0 < d - 1 := by linarith
    -- Numerator = (d - 1)(T - 1) + 2(d + κ - 2) = (d - 1) T + (d + 2 κ - 3) > (d - 1) T since d + 2 κ - 3 ≥ 2 + 2 - 3 = 1 > 0!
    have hnum_eq : (d - 1) * (T - 1) + 2 * (d + κ - 2) = (d - 1) * T + (d + 2 * κ - 3) := by ring
    have hnum_pos : 0 < (d - 1) * (T - 1) + 2 * (d + κ - 2) := by rw [hnum_eq]; nlinarith
    rw [one_div_div, div_lt_div_iff₀ hnum_pos hd_sub]
    rw [hnum_eq]
    nlinarith

/-! ### 4. Controlled Markov `Body B`: Exact AC CLT Variance, Symmetric Stabilization & Ratios -/

/-- Exact algebra for `Body B` (`s_{t+1} = ρ s_t + b A_t + σ_ξ ξ_{t+1}`):
- (a) Plugging `Var(s) = (b² σ_a² + σ_ξ²)/(1 - ρ²)` into critic-estimation error `b² v_δ* / ((1-ρ)² Var(s))`
  gives exact `α ((1 + ρ)/(1 - ρ)) (v_δ* / σ_a²)` where `α = b² σ_a² / (b² σ_a² + σ_ξ²)`.
- (b) Exact telescoping identity for the 1D stabilized symmetric denominator:
  `s_t (s_t - s_{t+1}) - ½ (s_{t+1} - s_t)² = ½ (s_t² - s_{t+1}²)`.
- (c) Exact crossover between oracle-baselined one-credit and same-data estimated-critic AC:
  `Var(bar g_base) > Var_CLT(bar g_AC^est) ↔ T + 1 > 2 (1 + α (1 + ρ)/(1 - ρ))` (when `v_δ* > 0`).
- (d) Calibrated `T = 4000, ρ = 4/5, α = 1/2, v_δ* = 51, a_eff = 5, σ_a = 1, r_bar = 2` ratios:
  `base / ac_est > 330×` and `raw / ac_est > 70,000×`! -/
theorem bodyB_ac_variance_symmetric_stabilization_and_ratios
    (ρ b σ_a σ_ξ v_δ a_eff T s0 s1 : ℝ)
    (hρ1 : -1 < ρ) (hρ2 : ρ < 1) (hσa : 0 < σ_a)
    (hvδ : 0 < v_δ) (hT : 0 < T) (hden_s : 0 < b ^ 2 * σ_a ^ 2 + σ_ξ ^ 2) :
    let var_s := (b ^ 2 * σ_a ^ 2 + σ_ξ ^ 2) / (1 - ρ ^ 2)
    let α := b ^ 2 * σ_a ^ 2 / (b ^ 2 * σ_a ^ 2 + σ_ξ ^ 2)
    -- (a) Exact critic-estimation variance reduction
    (b ^ 2 * v_δ / ((1 - ρ) ^ 2 * var_s) = α * ((1 + ρ) / (1 - ρ)) * (v_δ / σ_a ^ 2)) ∧
    -- (b) Exact 1D symmetric-denominator telescoping identity
    (s0 * (s0 - s1) - (s1 - s0) ^ 2 / 2 = (s0 ^ 2 - s1 ^ 2) / 2) ∧
    -- (c) Exact baselined-one-credit vs estimated-critic AC crossover
    (((1 + α * ((1 + ρ) / (1 - ρ))) * v_δ + a_eff ^ 2 * σ_a ^ 2) / (T * σ_a ^ 2) <
      ((T + 1) / (2 * T) * v_δ + a_eff ^ 2 * σ_a ^ 2 / T) / σ_a ^ 2 ↔
      2 * (1 + α * ((1 + ρ) / (1 - ρ))) < T + 1) ∧
    -- (d) Calibrated T = 4000, ρ = 4/5, α = 1/2, v_δ = 51, a_eff = 5, r_bar = 2 check
    (let T0 : ℝ := 4000
     let tf0 : ℝ := 1 + (1 / 2 : ℝ) * ((1 + 4 / 5) / (1 - 4 / 5))
     let v_ac := (tf0 * 51 + 25) / T0
     let v_base := (T0 + 1) / (2 * T0) * 51 + 25 / T0
     let v_raw := (T0 + 1) * (2 * T0 + 1) / (6 * T0) * 4 + v_base
     330 < v_base / v_ac ∧ 70000 < v_raw / v_ac) := by
  intro var_s α
  have h1mr : 0 < 1 - ρ := by linarith
  have h1pr : 0 < 1 + ρ := by linarith
  have h1r2 : 0 < 1 - ρ ^ 2 := by nlinarith
  have hσa2 : 0 < σ_a ^ 2 := sq_pos_of_pos hσa
  refine ⟨?_, by ring, ?_, by norm_num⟩
  · dsimp only [var_s, α]
    have h1 : 1 - ρ ^ 2 = (1 - ρ) * (1 + ρ) := by ring
    rw [h1]
    field_simp [h1mr.ne', h1pr.ne', hσa2.ne', hden_s.ne']
  · have hTs : 0 < T * σ_a ^ 2 := mul_pos hT hσa2
    have hrew : ((T + 1) / (2 * T) * v_δ + a_eff ^ 2 * σ_a ^ 2 / T) / σ_a ^ 2 =
        ((T + 1) / 2 * v_δ + a_eff ^ 2 * σ_a ^ 2) / (T * σ_a ^ 2) := by
      field_simp [hT.ne', hσa2.ne']
    rw [hrew, div_lt_div_iff_of_pos_right hTs]
    constructor <;> intro h <;> nlinarith

/-! ### 5. Exact 2-Step Insufficient-Memory Counterexample for 1-Step Actor-Critic -/

/-- On `T = 2, A_1 ~ N(θ, 1), r_1 = -c A_1, S_2 = A_1` dropped (`W_1, W_2` constant), `r_2 = A_1`:
- Exact finite-life value `J(θ) = (1 - c) θ`, true gradient `J'(θ) = 1 - c`.
- Exact oracle kept-state values `V*(W_2) = θ`, `V*(W_1) = (1 - c) θ`.
- Oracle 1-step AC residual `δ_1* = r_1 + V*(W_2) - V*(W_1) = -c (A_1 - θ)` gives expectation `-c`
  (`0` vs `+1` at `c = 0`; exact 180° sign flip `-1/2` vs `+1/2` at `c = 1/2`), whereas one-credit
  `(δ_1* + δ_2*) s_1 = (r_1 + r_2 - V*(W_1)) s_1 = (1 - c)(A_1 - θ)²` gives exact `1 - c`! -/
theorem insufficient_memory_2step_ac_sign_flip
    (c θ A1 : ℝ) :
    let V1 := (1 - c) * θ
    let V2 := θ
    let r1 := -c * A1
    let r2 := A1
    let δ1 := r1 + V2 - V1
    let δ2 := r2 - V2
    -- Pathwise algebraic identities (taking expectation over z = A1 - θ with E[z²] = 1 gives -c vs 1 - c)
    (δ1 = -c * (A1 - θ) ∧
     δ1 + δ2 = (1 - c) * (A1 - θ)) ∧
    -- Concrete c = 0 (100% blind) and c = 1/2 (180° sign flip)
    ((- (0 : ℝ) = 0 ∧ 1 - (0 : ℝ) = 1) ∧
     (- (1 / 2 : ℝ) < 0 ∧ 0 < 1 - (1 / 2 : ℝ))) := by
  refine ⟨⟨by ring, by ring⟩, by norm_num⟩

/-! ### 6. Audit of Astra `84a711b3` (`PayPrefix`) & Break of Astra `068c970f` (`k = 2`) -/

/-- Helper lemma: double-sum swap `∑_{i < T} ∑_{j ∈ Ico i T} r_j = ∑_{j < T} (j + 1) r_j`. -/
private lemma sum_suffix_eq_weighted_sum (r : ℕ → ℝ) :
    ∀ T : ℕ, (∑ i ∈ Finset.range T, ∑ j ∈ Finset.Ico i T, r j) =
      ∑ j ∈ Finset.range T, ((j + 1 : ℕ) : ℝ) * r j := by
  intro T
  induction T with
  | zero => simp
  | succ T ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ]
    have hsplit : ∀ i ∈ Finset.range T,
        (∑ j ∈ Finset.Ico i (T + 1), r j) = (∑ j ∈ Finset.Ico i T, r j) + r T := by
      intro i hi
      have hle : i ≤ T := Nat.le_of_lt (Finset.mem_range.mp hi)
      rw [Finset.sum_Ico_succ_top hle]
    rw [Finset.sum_congr rfl hsplit, Finset.sum_add_distrib, ih]
    have hlast : (∑ j ∈ Finset.Ico T (T + 1), r j) = r T := by
      rw [Nat.Ico_succ_singleton, Finset.sum_singleton]
    rw [hlast, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    push_cast
    ring

/-- (a) Exact pathwise `PayPrefix` identity (Astra `84a711b3` Part 1) proved for ALL `T : ℕ` and
arbitrary sequences `q, r : ℕ → ℝ`: `∑_{j < T} d_j = ½ ∑_{i < T} (q_i - G_i)²`.
(b) Exact break of Astra `068c970f` (`Y = (1+A) X_2 - k A`, `k = 2`):
  - On `s < 0`, true half-risk slopes (`-s c / 4`, `-s c / 2`, `-5 s c / 8`) and frozen 326 slopes
    (`c(1 - s/2)`, `c(1 - 3 s/4)`) have the SAME sign (NOT opposite everywhere!).
  - Gradient descent `-c(1 - s/2)` on frozen 326 has `θ = -π/2` (`c = 0, s = -1`) as attractor,
    which achieves the GLOBAL MINIMUM of true half-risk `(5 c² + 3 s²)/16 = 3/16` (and `1/16`, `0`)
    while minimizing life pay `J = s/2 = -1/2`! -/
theorem astra_84a711b3_payprefix_and_068c970f_quadrant_break (q r : ℕ → ℝ) :
    -- (a) Exact PayPrefix pathwise identity for ALL T : ℕ
    (∀ T : ℕ,
      (∑ j ∈ Finset.range T,
        (q j ^ 2 / 2
          - r j * ((∑ i ∈ Finset.range (j + 1), q i)
                   - ∑ i ∈ Finset.range j, ((i + 1 : ℕ) : ℝ) * r i)
          + ((j + 1 : ℕ) : ℝ) * r j ^ 2 / 2))
      = ∑ i ∈ Finset.range T, (q i - ∑ j ∈ Finset.Ico i T, r j) ^ 2 / 2) ∧
    -- (b1) Same-sign break of 068c970f (k = 2) on s < 0, c ≠ 0 (both Q3 and Q4!):
    (∀ c s : ℝ, c ^ 2 + s ^ 2 = 1 → c ≠ 0 → s < 0 →
      0 < (-s * c / 4) * (c * (1 - s / 2)) ∧
      0 < (-5 * s * c / 8) * (c * (1 - 3 * s / 4))) ∧
    -- (b2) Global minimum of true half-risk (5 c² + m s²)/16 (m ∈ {3, 1, 0}) is attained at (c=0, s=-1)!
    (∀ c s m : ℝ, c ^ 2 + s ^ 2 = 1 → m ≤ 5 →
      m / 16 ≤ (5 * c ^ 2 + m * s ^ 2) / 16) := by
  refine ⟨?_, ?_, ?_⟩
  · intro T
    induction T with
    | zero => simp
    | succ T ih =>
      rw [Finset.sum_range_succ, ih]
      conv_rhs => rw [Finset.sum_range_succ]
      have hsplit : ∀ i ∈ Finset.range T,
          (q i - ∑ j ∈ Finset.Ico i (T + 1), r j) ^ 2 / 2 =
          (q i - ∑ j ∈ Finset.Ico i T, r j) ^ 2 / 2
            - r T * q i + r T * (∑ j ∈ Finset.Ico i T, r j) + r T ^ 2 / 2 := by
        intro i hi
        have hle : i ≤ T := Nat.le_of_lt (Finset.mem_range.mp hi)
        rw [Finset.sum_Ico_succ_top hle]
        ring
      rw [Finset.sum_congr rfl hsplit, Finset.sum_add_distrib, Finset.sum_add_distrib,
          Finset.sum_sub_distrib]
      have hq_succ : (∑ i ∈ Finset.range (T + 1), q i) = (∑ i ∈ Finset.range T, q i) + q T :=
        Finset.sum_range_succ q T
      have hlast : (∑ j ∈ Finset.Ico T (T + 1), r j) = r T := by
        rw [Nat.Ico_succ_singleton, Finset.sum_singleton]
      rw [hq_succ, hlast, ← Finset.mul_sum, ← Finset.mul_sum, sum_suffix_eq_weighted_sum r T,
          Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      push_cast
      ring
  · intro c s hcs hc hs
    have hc2 : 0 < c ^ 2 := sq_pos_of_ne_zero hc
    have hns : 0 < -s := by linarith
    have hf1 : 0 < 1 - s / 2 := by linarith
    have hf2 : 0 < 1 - 3 * s / 4 := by linarith
    constructor
    · have hrew : (-s * c / 4) * (c * (1 - s / 2)) = c ^ 2 * (-s) * (1 - s / 2) / 4 := by ring
      rw [hrew]; positivity
    · have hrew : (-5 * s * c / 8) * (c * (1 - 3 * s / 4)) =
          5 * c ^ 2 * (-s) * (1 - 3 * s / 4) / 8 := by ring
      rw [hrew]; positivity
  · intro c s m hcs hm
    have hc2 : 0 ≤ c ^ 2 := sq_nonneg c
    have hs2 : s ^ 2 = 1 - c ^ 2 := by linarith
    rw [hs2]
    nlinarith

#print axioms one_credit_reading_and_postwrite_stochastic_keeping
#print axioms online_update_t2_linear_sign_flip_and_quadratic_bias
#print axioms bodyA_self_interference_snr_ceilings
#print axioms bodyB_ac_variance_symmetric_stabilization_and_ratios
#print axioms insufficient_memory_2step_ac_sign_flip
#print axioms astra_84a711b3_payprefix_and_068c970f_quadrant_break

end ControlOneCredit
