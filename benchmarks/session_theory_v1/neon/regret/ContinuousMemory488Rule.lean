import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Continuous-memory 488 per-row writer rule (linear-Gaussian stream, no replay, no rate, `9f1bbda2`):
1. `quadratic_488_exact_change_and_safe_step`: Exact continuous-memory 488 identity via
   completing the square for `Ω_zz = Nᵀ N`, `Ω_zx = Nᵀ M`, optimal `W*` (`Ω_zz W* = Ω_zx`):
   per-write change `(-‖N(W̃ b) - M b‖^2) - (-‖N(W b) - M b‖^2) = ‖N(W b - W* b)‖^2 - ‖N(W̃ b - W* b)‖^2`.
   Setting `W̃ = W*` (zero learning rate!) is guaranteed `≥ 0` at every write!
2. `forward_trace_equals_bptt_stationary`: Exact induction proving that the `O(K D)` forward
   trace `X_t = Aᵀ X_{t-1} + c b_tᵀ` (zero replay!) yields `∑_{t<T} e_{t+1} X_t` IDENTICAL to
   full-horizon BPTT `∑_{s<T} (∑_{t∈[s,T)} e_{t+1} (Aᵀ)^{t-s} c) b_sᵀ` for stationary `(A, c)`.
3. `noncommuting_time_varying_breaks_kd_trace`: Exact `2 × 2` non-commuting witness showing
   `A_1ᵀ A_2ᵀ c = (0, 1) ≠ (0, 0) = A_2ᵀ A_1ᵀ c` — so time-varying non-commuting `A_t` breaks
   the `O(K D)` trace and requires `O(K^2 D)` RTRL.
4. `zero_rate_newton_step_exact_recovery`: Exact matrix identity
   `W + Ω_inv * ((Ω_zx - Ω_zz * W) * Σ_b) * Σ_inv = Ω_inv * Ω_zx` (zero learning rate!).
5. `unobservable_direction_zero_gradient_rest`: When `c = 0`, `X_t = 0` identically (flat rest).
-/

namespace ContinuousMemory488Rule
open Finset
noncomputable section

/-- 1. Exact continuous-memory 488 identity (completing the square) & zero-rate non-loss:
For any future-sensitivity matrices `N : I → K → ℝ` (`Ω_zz = Nᵀ N`) and `M : I → D → ℝ`
(`Ω_zx = Nᵀ M`), writers `W, W_tilde, W_star : K → D → ℝ` with normal equation
`Nᵀ N W_star = Nᵀ M`, and any pre-drop belief `b : D → ℝ`:
- Exact change equals `‖N(W b - W* b)‖^2 - ‖N(W̃ b - W* b)‖^2`.
- Setting `W̃ = W*` gives exact change `= ‖N(W b - W* b)‖^2 ≥ 0` (guaranteed non-losing!). -/
theorem quadratic_488_exact_change_and_safe_step
    {I K D : Type*} [Fintype I] [Fintype K] [Fintype D]
    (N : I → K → ℝ) (M : I → D → ℝ)
    (W W_tilde W_star : K → D → ℝ) (b : D → ℝ)
    (hopt : ∀ k : K,
      ∑ i : I, N i k * (∑ k' : K, N i k' * (∑ j : D, W_star k' j * b j) - ∑ j : D, M i j * b j) = 0) :
    let u_old : I → ℝ := fun i => ∑ k : K, N i k * (∑ j : D, W k j * b j)
    let u_new : I → ℝ := fun i => ∑ k : K, N i k * (∑ j : D, W_tilde k j * b j)
    let u_star : I → ℝ := fun i => ∑ k : K, N i k * (∑ j : D, W_star k j * b j)
    let target : I → ℝ := fun i => ∑ j : D, M i j * b j
    ((- ∑ i : I, (u_new i - target i) ^ 2) - (- ∑ i : I, (u_old i - target i) ^ 2) =
      ∑ i : I, (u_old i - u_star i) ^ 2 - ∑ i : I, (u_new i - u_star i) ^ 2) ∧
    (W_tilde = W_star →
      0 ≤ (- ∑ i : I, (u_new i - target i) ^ 2) - (- ∑ i : I, (u_old i - target i) ^ 2)) := by
  dsimp
  -- Orthogonality: for any vector z : K → ℝ, ∑_i (N z)_i * ((N z*)_i - (M b)_i) = 0
  have horth : ∀ z : K → ℝ,
      ∑ i : I, (∑ k : K, N i k * z k) *
        (∑ k' : K, N i k' * (∑ j : D, W_star k' j * b j) - ∑ j : D, M i j * b j) = 0 := by
    intro z
    calc ∑ i : I, (∑ k : K, N i k * z k) *
            (∑ k' : K, N i k' * (∑ j : D, W_star k' j * b j) - ∑ j : D, M i j * b j)
        = ∑ i : I, ∑ k : K, z k * (N i k *
            (∑ k' : K, N i k' * (∑ j : D, W_star k' j * b j) - ∑ j : D, M i j * b j)) := by
            refine sum_congr rfl (fun i _ => ?_)
            rw [sum_mul]
            refine sum_congr rfl (fun k _ => by ring)
      _ = ∑ k : K, ∑ i : I, z k * (N i k *
            (∑ k' : K, N i k' * (∑ j : D, W_star k' j * b j) - ∑ j : D, M i j * b j)) := sum_comm
      _ = ∑ k : K, z k * ∑ i : I, N i k *
            (∑ k' : K, N i k' * (∑ j : D, W_star k' j * b j) - ∑ j : D, M i j * b j) :=
            sum_congr rfl (fun k _ => (mul_sum _ _ _).symm)
      _ = ∑ k : K, z k * 0 := sum_congr rfl (fun k _ => by rw [hopt k])
      _ = 0 := by simp
  have hpyth : ∀ W' : K → D → ℝ,
      ∑ i : I, (∑ k : K, N i k * (∑ j : D, W' k j * b j) - ∑ j : D, M i j * b j) ^ 2 =
      ∑ i : I, (∑ k : K, N i k * (∑ j : D, W' k j * b j) -
                ∑ k : K, N i k * (∑ j : D, W_star k j * b j)) ^ 2 +
      ∑ i : I, (∑ k : K, N i k * (∑ j : D, W_star k j * b j) - ∑ j : D, M i j * b j) ^ 2 := by
    intro W'
    set diff : K → ℝ := fun k => ∑ j : D, W' k j * b j - ∑ j : D, W_star k j * b j
    have hlin : ∀ i : I,
        ∑ k : K, N i k * (∑ j : D, W' k j * b j) -
        ∑ k : K, N i k * (∑ j : D, W_star k j * b j) =
        ∑ k : K, N i k * diff k := by
      intro i
      rw [← sum_sub_distrib]
      refine sum_congr rfl (fun k _ => by simp only [diff]; ring)
    have hcross := horth diff
    have hexp : ∀ i : I,
        (∑ k : K, N i k * (∑ j : D, W' k j * b j) - ∑ j : D, M i j * b j) ^ 2 =
        (∑ k : K, N i k * (∑ j : D, W' k j * b j) -
         ∑ k : K, N i k * (∑ j : D, W_star k j * b j)) ^ 2 +
        (∑ k : K, N i k * (∑ j : D, W_star k j * b j) - ∑ j : D, M i j * b j) ^ 2 +
        2 * ((∑ k : K, N i k * diff k) *
             (∑ k' : K, N i k' * (∑ j : D, W_star k' j * b j) - ∑ j : D, M i j * b j)) := by
      intro i
      rw [← hlin i]
      ring
    rw [sum_congr rfl (fun i _ => hexp i), sum_add_distrib, sum_add_distrib, ← mul_sum, hcross]
    ring
  have hmain :
      (- ∑ i : I, (∑ k : K, N i k * (∑ j : D, W_tilde k j * b j) - ∑ j : D, M i j * b j) ^ 2) -
      (- ∑ i : I, (∑ k : K, N i k * (∑ j : D, W k j * b j) - ∑ j : D, M i j * b j) ^ 2) =
      ∑ i : I, (∑ k : K, N i k * (∑ j : D, W k j * b j) -
                ∑ k : K, N i k * (∑ j : D, W_star k j * b j)) ^ 2 -
      ∑ i : I, (∑ k : K, N i k * (∑ j : D, W_tilde k j * b j) -
                ∑ k : K, N i k * (∑ j : D, W_star k j * b j)) ^ 2 := by
    rw [hpyth W_tilde, hpyth W]
    ring
  refine ⟨hmain, ?_⟩
  intro hEq
  rw [hmain, hEq]
  have hz : ∑ i : I, (∑ k : K, N i k * (∑ j : D, W_star k j * b j) -
                      ∑ k : K, N i k * (∑ j : D, W_star k j * b j)) ^ 2 = 0 := by
    simp
  rw [hz, sub_zero]
  exact sum_nonneg (fun _ _ => sq_nonneg _)

/-- Backward adjoint sensitivity `powA_c d = (Aᵀ)^d c`. -/
def powAc {K : Type*} [Fintype K] (A : K → K → ℝ) (c : K → ℝ) : ℕ → K → ℝ
  | 0 => c
  | d + 1 => fun k => ∑ k' : K, A k' k * powAc A c d k'

/-- Forward `O(K D)` eligibility trace `X_t = Aᵀ X_{t-1} + c b_tᵀ` (zero replay!). -/
def fwdTrace {K D : Type*} [Fintype K] (A : K → K → ℝ) (c : K → ℝ) (b : ℕ → D → ℝ) :
    ℕ → K → D → ℝ
  | 0 => fun k j => c k * b 0 j
  | t + 1 => fun k j => (∑ k' : K, A k' k * fwdTrace A c b t k' j) + c k * b (t + 1) j

/-- 2. Exact equivalence of `O(K D)` forward trace and full-horizon BPTT for stationary `(A, c)`:
(a) `fwdTrace A c b t k j = ∑_{s ≤ t} (Aᵀ)^{t - s} c_k * b_s j`.
(b) `∑_{t < T} e_{t+1} * fwdTrace t = ∑_{s < T} (∑_{t ∈ [s, T)} e_{t+1} * (Aᵀ)^{t - s} c) b_sᵀ`. -/
theorem forward_trace_equals_bptt_stationary
    {K D : Type*} [Fintype K]
    (A : K → K → ℝ) (c : K → ℝ) (b : ℕ → D → ℝ) (e : ℕ → ℝ) (k : K) (j : D) :
    (∀ t : ℕ, fwdTrace A c b t k j = ∑ s ∈ range (t + 1), powAc A c (t - s) k * b s j) ∧
    (∀ T : ℕ,
      ∑ t ∈ range T, e (t + 1) * fwdTrace A c b t k j =
      ∑ s ∈ range T, (∑ d ∈ range (T - s), e (s + d + 1) * powAc A c d k) * b s j) := by
  have hunroll : ∀ t : ℕ, ∀ k0 : K,
      fwdTrace A c b t k0 j = ∑ s ∈ range (t + 1), powAc A c (t - s) k0 * b s j := by
    intro t
    induction t with
    | zero =>
      intro k0
      simp [fwdTrace, powAc]
    | succ t ih =>
      intro k0
      simp only [fwdTrace]
      have hsub : ∑ k' : K, A k' k0 * fwdTrace A c b t k' j =
          ∑ s ∈ range (t + 1), powAc A c (t + 1 - s) k0 * b s j := by
        calc ∑ k' : K, A k' k0 * fwdTrace A c b t k' j
            = ∑ k' : K, A k' k0 * ∑ s ∈ range (t + 1), powAc A c (t - s) k' * b s j :=
                sum_congr rfl (fun k' _ => by rw [ih k'])
          _ = ∑ k' : K, ∑ s ∈ range (t + 1), (A k' k0 * powAc A c (t - s) k') * b s j := by
                refine sum_congr rfl (fun k' _ => ?_)
                rw [mul_sum]
                refine sum_congr rfl (fun s _ => by ring)
          _ = ∑ s ∈ range (t + 1), ∑ k' : K, (A k' k0 * powAc A c (t - s) k') * b s j :=
                sum_comm
          _ = ∑ s ∈ range (t + 1), (∑ k' : K, A k' k0 * powAc A c (t - s) k') * b s j :=
                sum_congr rfl (fun s _ => (sum_mul _ _ _).symm)
          _ = ∑ s ∈ range (t + 1), powAc A c (t + 1 - s) k0 * b s j := by
                refine sum_congr rfl (fun s hs => ?_)
                have hlt : s < t + 1 := mem_range.mp hs
                have hstep : t + 1 - s = (t - s) + 1 := by omega
                rw [hstep]
                rfl
      rw [hsub, sum_range_succ (fun s => powAc A c (t + 1 - s) k0 * b s j) (t + 1)]
      simp only [Nat.sub_self, powAc]
  refine ⟨fun t => hunroll t k, ?_⟩
  intro T
  induction T with
  | zero => simp
  | succ T ih =>
    rw [sum_range_succ, ih, hunroll T k, mul_sum, sum_range_succ]
    have hmerge : ∀ s ∈ range T,
        (∑ d ∈ range (T + 1 - s), e (s + d + 1) * powAc A c d k) * b s j =
        (∑ d ∈ range (T - s), e (s + d + 1) * powAc A c d k) * b s j +
        e (T + 1) * (powAc A c (T - s) k * b s j) := by
      intro s hs
      have hlt : s < T := mem_range.mp hs
      have hstep : T + 1 - s = (T - s) + 1 := by omega
      have hadd : s + (T - s) + 1 = T + 1 := by omega
      rw [hstep, sum_range_succ, hadd]
      ring
    rw [sum_range_succ (fun s => (∑ d ∈ range (T + 1 - s), e (s + d + 1) * powAc A c d k) * b s j) T,
        sum_congr rfl hmerge, sum_add_distrib]
    have hlast : T + 1 - T = 1 := by omega
    rw [hlast]
    simp only [Nat.sub_self, range_one, sum_singleton, add_zero]
    ring

/-- 3. Non-commuting time-varying `A_t` breaks the `O(K D)` forward trace:
`A_1 = [[0, 1], [0, 0]]`, `A_2 = [[1, 0], [0, 0]]`, `c = (1, 0)ᵀ`:
- True reverse adjoint `A_1ᵀ A_2ᵀ c = (0, 1)ᵀ`.
- Forward-order product `A_2ᵀ A_1ᵀ c = (0, 0)ᵀ ≠ (0, 1)ᵀ`. -/
theorem noncommuting_time_varying_breaks_kd_trace :
    -- A1 = [[0,1],[0,0]] so A1ᵀ v = (0, v_0)
    -- A2 = [[1,0],[0,0]] so A2ᵀ v = (v_0, 0)
    -- c = (1, 0)
    let A1T (v0 _v1 : ℝ) : ℝ × ℝ := (0, v0)
    let A2T (v0 _v1 : ℝ) : ℝ × ℝ := (v0, 0)
    let true_rev := A1T (A2T 1 0).1 (A2T 1 0).2
    let naive_fwd := A2T (A1T 1 0).1 (A1T 1 0).2
    true_rev = (0, 1) ∧ naive_fwd = (0, 0) ∧ true_rev ≠ naive_fwd := by
  dsimp
  refine ⟨rfl, rfl, ?_⟩
  intro h
  have h2 := congrArg Prod.snd h
  norm_num at h2

/-- 4. Exact zero-rate 488 Newton/policy-iteration recovery:
When `G = (Ω_zx - Ω_zz * W) * Σ_b`, left-multiplying by `Ω_inv` (`Ω_inv * Ω_zz = I_K`) and
right-multiplying by `Σ_inv` (`Σ_b * Σ_inv = I_D`) yields `W + Ω_inv * G * Σ_inv = Ω_inv * Ω_zx`
with ZERO learning rate! -/
theorem zero_rate_newton_step_exact_recovery
    {K D : Type*} [Fintype K] [Fintype D] [DecidableEq K] [DecidableEq D]
    (Ω_zz Ω_inv : K → K → ℝ) (Ω_zx Wmat : K → D → ℝ) (Sig_b Sig_inv : D → D → ℝ)
    (hΩ : ∀ a b : K, ∑ k : K, Ω_inv a k * Ω_zz k b = if a = b then 1 else 0)
    (hSig : ∀ i j : D, ∑ d : D, Sig_b i d * Sig_inv d j = if i = j then 1 else 0)
    (k0 : K) (j0 : D) :
    let G : K → D → ℝ := fun k d =>
      ∑ d' : D, (Ω_zx k d' - ∑ k' : K, Ω_zz k k' * Wmat k' d') * Sig_b d' d
    Wmat k0 j0 + ∑ k : K, ∑ d : D, Ω_inv k0 k * G k d * Sig_inv d j0 =
    ∑ k : K, Ω_inv k0 k * Ω_zx k j0 := by
  dsimp
  -- First eliminate Sig_b * Sig_inv = I_D
  have hinner : ∀ k : K,
      ∑ d : D, (∑ d' : D, (Ω_zx k d' - ∑ k' : K, Ω_zz k k' * Wmat k' d') * Sig_b d' d) * Sig_inv d j0 =
      Ω_zx k j0 - ∑ k' : K, Ω_zz k k' * Wmat k' j0 := by
    intro k
    calc ∑ d : D, (∑ d' : D, (Ω_zx k d' - ∑ k' : K, Ω_zz k k' * Wmat k' d') * Sig_b d' d) * Sig_inv d j0
        = ∑ d : D, ∑ d' : D, (Ω_zx k d' - ∑ k' : K, Ω_zz k k' * Wmat k' d') * (Sig_b d' d * Sig_inv d j0) := by
            refine sum_congr rfl (fun d _ => ?_)
            rw [sum_mul]
            refine sum_congr rfl (fun d' _ => by ring)
      _ = ∑ d' : D, ∑ d : D, (Ω_zx k d' - ∑ k' : K, Ω_zz k k' * Wmat k' d') * (Sig_b d' d * Sig_inv d j0) :=
            sum_comm
      _ = ∑ d' : D, (Ω_zx k d' - ∑ k' : K, Ω_zz k k' * Wmat k' d') * ∑ d : D, Sig_b d' d * Sig_inv d j0 :=
            sum_congr rfl (fun d' _ => (mul_sum _ _ _).symm)
      _ = ∑ d' : D, (Ω_zx k d' - ∑ k' : K, Ω_zz k k' * Wmat k' d') * (if d' = j0 then 1 else 0) :=
            sum_congr rfl (fun d' _ => by rw [hSig d' j0])
      _ = Ω_zx k j0 - ∑ k' : K, Ω_zz k k' * Wmat k' j0 := by simp
  have houter :
      ∑ k : K, ∑ d : D,
        Ω_inv k0 k * (∑ d' : D, (Ω_zx k d' - ∑ k' : K, Ω_zz k k' * Wmat k' d') * Sig_b d' d) * Sig_inv d j0 =
      ∑ k : K, Ω_inv k0 k * (Ω_zx k j0 - ∑ k' : K, Ω_zz k k' * Wmat k' j0) := by
    refine sum_congr rfl (fun k _ => ?_)
    have hfac : ∀ d : D,
        Ω_inv k0 k * (∑ d' : D, (Ω_zx k d' - ∑ k' : K, Ω_zz k k' * Wmat k' d') * Sig_b d' d) * Sig_inv d j0 =
        Ω_inv k0 k * ((∑ d' : D, (Ω_zx k d' - ∑ k' : K, Ω_zz k k' * Wmat k' d') * Sig_b d' d) * Sig_inv d j0) := by
      intro d; ring
    rw [sum_congr rfl (fun d _ => hfac d), ← mul_sum, hinner k]
  rw [houter]
  have hcancel :
      ∑ k : K, Ω_inv k0 k * (∑ k' : K, Ω_zz k k' * Wmat k' j0) = Wmat k0 j0 := by
    calc ∑ k : K, Ω_inv k0 k * ∑ k' : K, Ω_zz k k' * Wmat k' j0
        = ∑ k : K, ∑ k' : K, (Ω_inv k0 k * Ω_zz k k') * Wmat k' j0 := by
            refine sum_congr rfl (fun k _ => ?_)
            rw [mul_sum]
            refine sum_congr rfl (fun k' _ => by ring)
      _ = ∑ k' : K, ∑ k : K, (Ω_inv k0 k * Ω_zz k k') * Wmat k' j0 := sum_comm
      _ = ∑ k' : K, (∑ k : K, Ω_inv k0 k * Ω_zz k k') * Wmat k' j0 :=
            sum_congr rfl (fun k' _ => (sum_mul _ _ _).symm)
      _ = ∑ k' : K, (if k0 = k' then 1 else 0) * Wmat k' j0 :=
            sum_congr rfl (fun k' _ => by rw [hΩ k0 k'])
      _ = Wmat k0 j0 := by simp
  have hsplit :
      ∑ k : K, Ω_inv k0 k * (Ω_zx k j0 - ∑ k' : K, Ω_zz k k' * Wmat k' j0) =
      (∑ k : K, Ω_inv k0 k * Ω_zx k j0) -
      ∑ k : K, Ω_inv k0 k * (∑ k' : K, Ω_zz k k' * Wmat k' j0) := by
    rw [← sum_sub_distrib]
    refine sum_congr rfl (fun k _ => by ring)
  rw [hsplit, hcancel]
  ring

/-- 5. Unobservable direction (`c = 0`) is a flat zero-gradient rest:
`fwdTrace A 0 b t = 0` for all `t`, giving zero credit on every row regardless of `W`. -/
theorem unobservable_direction_zero_gradient_rest
    {K D : Type*} [Fintype K]
    (A : K → K → ℝ) (b : ℕ → D → ℝ) (t : ℕ) (k : K) (j : D) :
    fwdTrace A (fun _ => 0) b t k j = 0 := by
  induction t generalizing k with
  | zero => simp [fwdTrace]
  | succ t ih =>
    simp [fwdTrace, ih]

end
end ContinuousMemory488Rule

#print axioms ContinuousMemory488Rule.quadratic_488_exact_change_and_safe_step
#print axioms ContinuousMemory488Rule.forward_trace_equals_bptt_stationary
#print axioms ContinuousMemory488Rule.noncommuting_time_varying_breaks_kd_trace
#print axioms ContinuousMemory488Rule.zero_rate_newton_step_exact_recovery
#print axioms ContinuousMemory488Rule.unobservable_direction_zero_gradient_rest
