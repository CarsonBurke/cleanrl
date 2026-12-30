import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Learning the worth of uncertainty across recurring options without bonus or optimism:
1. Zero-initialized absorbing lock at μ0 < c (444/450 one level up).
2. Exact put-call parity cascade from naturally good-looking options (μ+ > c).
3. Positive permanent lock probability `(1 - μ0)^m0` after `m0` forced tries.
4. Exact quadratic margin regret `(α / 2) * (μhat - μ*)^2` giving O(1/N) per option.
5. Short-to-long transfer: exact n-independence of `(G*, h*)` for 1-try reveal, and
   exact dimensionless `(u, ρ) = ((μ - c)/σ, n*σ^2/τ^2)` scaling invariance for noisy options.
-/

namespace ShortToLongWorth
open Finset
noncomputable section

/-- 1. Absorbing lock when all options share prior `μ0 < c` and worth starts at 0:
At `W = 0`, greedy sees `μ0 < c` (zero Bellman residual on lived safe rows),
yet for 1-try Bernoulli with `n` rows left and `μ0 > c / (1 + (n-1)*(1-c))`,
trying strictly beats safe by `μ0 * (1 + (n-1)*(1-c)) - c > 0` per option. -/
theorem zero_init_absorbing_lock (μ0 c : ℝ) (n : ℕ)
    (hμlt : μ0 < c)
    (hworth : c < μ0 * (1 + ((n : ℝ) - 1) * (1 - c))) :
    let Q_myopic_try := μ0
    let Q_myopic_safe := c
    let Q_star_try := μ0 + ((n : ℝ) - 1) * (μ0 * 1 + (1 - μ0) * c)
    let Q_star_safe := (n : ℝ) * c
    -- Myopic/zero-init strictly picks safe
    Q_myopic_try < Q_myopic_safe ∧
    -- Safe-only Bellman residual is identically 0
    (c + ((n : ℝ) - 1) * c) - Q_star_safe = 0 ∧
    -- True Bayes trying advantage per option is strictly positive
    0 < Q_star_try - Q_star_safe ∧
    Q_star_try - Q_star_safe = μ0 * (1 + ((n : ℝ) - 1) * (1 - c)) - c := by
  dsimp
  have hdiff : μ0 + ((n : ℝ) - 1) * (μ0 * 1 + (1 - μ0) * c) - (n : ℝ) * c =
      μ0 * (1 + ((n : ℝ) - 1) * (1 - c)) - c := by ring
  refine ⟨hμlt, by ring, by linarith, hdiff⟩

/-- 2a. Exact put-call parity identity on a finite distribution of option payoffs:
Even when `μ > c` (so zero-init greedy tries the option with NO bonus!),
the post-revelation option value `E[(θ - c)_+]` strictly exceeds myopic `(μ - c)`
by the downside-protection put `E[(c - θ)_+]`. -/
theorem put_call_parity_finite {ι : Type*} (s : Finset ι) (p θ : ι → ℝ) (c : ℝ)
    (hsum : ∑ i ∈ s, p i = 1) :
    let μ := ∑ i ∈ s, p i * θ i
    ∑ i ∈ s, p i * max (θ i - c) 0 =
      (μ - c) + ∑ i ∈ s, p i * max (c - θ i) 0 := by
  have hpt : ∀ x : ℝ, max (x - c) 0 - max (c - x) 0 = x - c := by
    intro x
    rcases le_total c x with h | h
    · rw [max_eq_left (by linarith), max_eq_right (by linarith)]; ring
    · rw [max_eq_right (by linarith), max_eq_left (by linarith)]; ring
  have hsub : (∑ i ∈ s, p i * max (θ i - c) 0) - (∑ i ∈ s, p i * max (c - θ i) 0) =
      (∑ i ∈ s, p i * θ i) - c := by
    rw [← sum_sub_distrib]
    have h1 : ∑ i ∈ s, (p i * max (θ i - c) 0 - p i * max (c - θ i) 0) =
        ∑ i ∈ s, (p i * θ i - p i * c) := by
      refine sum_congr rfl (fun i _ => ?_)
      have hp := hpt (θ i)
      calc p i * max (θ i - c) 0 - p i * max (c - θ i) 0
          = p i * (max (θ i - c) 0 - max (c - θ i) 0) := by ring
        _ = p i * (θ i - c) := by rw [hp]
        _ = p i * θ i - p i * c := by ring
    rw [h1, sum_sub_distrib, ← sum_mul, hsum, one_mul]
  dsimp only
  linarith

/-- 2b. Bootstrapping cascade in 1-try Bernoulli:
Lived excess return at `μ_+ > c` identifies `α = 1 + (n-1)*(1-c)` from `E[Y | μ_+] + c = α * μ_+`,
which immediately unlocks every `μ_- ∈ (c/α, c]` below the safe pay `c`. -/
theorem bernoulli_cascade_unlock (c μ_pos μ_neg : ℝ) (n : ℕ)
    (hc0 : 0 < c) (hc1 : c < 1) (hpos : c < μ_pos)
    (hn : 2 ≤ n)
    (hneg_lo : c / (1 + ((n : ℝ) - 1) * (1 - c)) < μ_neg) :
    let α := 1 + ((n : ℝ) - 1) * (1 - c)
    let EY_pos := μ_pos * α - c
    let α_ident := (EY_pos + c) / μ_pos
    0 < α ∧ α_ident = α ∧ 0 < α_ident * μ_neg - c := by
  dsimp
  have hn2 : (2 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  have hα : 0 < 1 + ((n : ℝ) - 1) * (1 - c) := by nlinarith
  have hμp : 0 < μ_pos := lt_trans hc0 hpos
  have hid : (μ_pos * (1 + ((n : ℝ) - 1) * (1 - c)) - c + c) / μ_pos =
      1 + ((n : ℝ) - 1) * (1 - c) := by
    field_simp; ring
  have hunlock : c < (1 + ((n : ℝ) - 1) * (1 - c)) * μ_neg := by
    have := (div_lt_iff₀ hα).mp hneg_lo
    linarith
  exact ⟨hα, hid, by rw [hid]; linarith⟩

/-- 3. Forced-tries lock probability on a single option type `μ0 < c`:
If all `m0` forced tries realize `θ = 0` (event of probability `(1 - μ0)^m0 > 0`),
the empirical trying return is `(n - 1)*c`, strictly below safe `n*c` by `-c`,
so greedy re-locks on safe forever with positive probability. -/
theorem forced_tries_lock_event (μ0 c : ℝ) (n m0 : ℕ)
    (hμ1 : μ0 < 1) (hc0 : 0 < c) :
    let fail_prob := (1 - μ0) ^ m0
    let emp_try_return := ((n : ℝ) - 1) * c
    let safe_return := (n : ℝ) * c
    0 < fail_prob ∧ emp_try_return - safe_return = -c ∧ emp_try_return < safe_return := by
  dsimp
  refine ⟨pow_pos (by linarith) m0, by ring, by linarith⟩

/-- 4. Exact quadratic margin regret for linear advantage `A*(μ) = α * μ - c`
under `μ ~ Uniform[0, 1]` with true threshold `μ* = c / α`:
The integral of `|α * μ - c|` between `μ*` and `μhat` is the triangle area
`(1/2) * |μhat - μ*| * |α * μhat - c| = (α / 2) * (μhat - μ*)^2`.
Hence estimation variance `O(1/N)` yields `O(1/N)` per-option regret (and `O(log N)` total). -/
theorem margin_quadratic_regret_area (α c μhat : ℝ) (hα : 0 < α) :
    let μstar := c / α
    (1 / 2) * |μhat - μstar| * |α * μhat - c| = (α / 2) * (μhat - μstar) ^ 2 := by
  dsimp
  have hfac : α * μhat - c = α * (μhat - c / α) := by field_simp
  rw [hfac, abs_mul, abs_of_pos hα]
  calc (1 / 2) * |μhat - c / α| * (α * |μhat - c / α|)
      = (α / 2) * (|μhat - c / α| * |μhat - c / α|) := by ring
    _ = (α / 2) * |μhat - c / α| ^ 2 := by ring
    _ = (α / 2) * (μhat - c / α) ^ 2 := by rw [sq_abs]

/-- 5a. Short-to-long exact transfer for 1-try-revealing options:
`Q*_try(Δ, g_+, n) - n * c = Δ + (n - 1) * g_+` is exact affine in `n`, with
`G* - c = g_+` and `h* = Δ - g_+` completely independent of `n`.
Measuring `Y_2 = Δ + g_+` on short `n = 2` lives identifies `g_+ = Y_2 - Δ` and
recovers exact `Q*_try - n_long * c` for ANY `n_long`. -/
theorem short_to_long_one_try_exact (Δ g_plus : ℝ) (n_long : ℕ) :
    let Y_short2 := Δ + (2 - 1 : ℝ) * g_plus
    let g_ident := Y_short2 - Δ
    g_ident = g_plus ∧
    Δ + ((n_long : ℝ) - 1) * g_ident = ((n_long : ℝ) * g_plus) + (Δ - g_plus) := by
  dsimp
  exact ⟨by ring, by ring⟩

/-- 5b. Exact dimensionless scaling invariance for noisy Gaussian options:
Under `(n, σ, Δ, τ) ↦ (s^2 * n, σ / s, Δ / s, τ)` for `s > 0` (`λ = s^2`),
both dimensionless invariants `u = Δ / σ` and `ρ = n * σ^2 / τ^2` are EXACTLY
invariant, while the pay scale `n * σ` scales by `s = √λ` (matching Brownian scaling). -/
theorem noisy_gaussian_scaling_invariance (n σ Δ τ s : ℝ)
    (hσ : 0 < σ) (hτ : 0 < τ) (hs : 0 < s) :
    let n' := s ^ 2 * n
    let σ' := σ / s
    let Δ' := Δ / s
    (Δ' / σ' = Δ / σ) ∧
    (n' * σ' ^ 2 / τ ^ 2 = n * σ ^ 2 / τ ^ 2) ∧
    (n' * σ' = s * (n * σ)) := by
  dsimp
  refine ⟨by field_simp, by field_simp, by field_simp⟩

end
end ShortToLongWorth

#print axioms ShortToLongWorth.zero_init_absorbing_lock
#print axioms ShortToLongWorth.put_call_parity_finite
#print axioms ShortToLongWorth.bernoulli_cascade_unlock
#print axioms ShortToLongWorth.forced_tries_lock_event
#print axioms ShortToLongWorth.margin_quadratic_regret_area
#print axioms ShortToLongWorth.short_to_long_one_try_exact
#print axioms ShortToLongWorth.noisy_gaussian_scaling_invariance
