import Mathlib.Tactic

/-!
# Short-to-Long Self-Bootstrapping on `(place, own fit)` When Life Is Shorter Than Unknowns

Directly answers Lead's question (`88c31661`): in the regime where life length `L` is shorter
than the number of unknowns `M` (`L < M`), what must be shared between early small learning
gains and later large ones so that worth-to-go bootstrapped along one life on `(place, own fit)`
teaches the second from the first — without putting the answer in the features, without bonuses,
noise, drawn worlds, or probe search?

## Body (`M ≫ L` Unknowns)
A world with `M` independent sites (`M` arbitrarily larger than life length `L`). Each site `i`
has:
- an **unknown** fair bit `ω_i ∈ {false, true}` (`P(true) = 1/2`),
- an **observable** outside-option pay `u_i ∈ ℝ` (the place coordinate),
- two actions: `safe` (pays `u_i`, own fit unchanged) and `try` (pays `+1` if `ω_i = true`,
  `-1` if `ω_i = false`, revealing `ω_i` into the agent's own fit `κ ∈ {unprobed, good, bad}`).

Early in life, the agent experiences short (`m = 3`-turn) myopically easy encounters:
- `u ∈ {u₁, u₂}` with `u₁ = -9/10, u₂ = -1/10` (`< 0`, so myopic greedy naturally takes `try`,
  observing discovery `unprobed → good/bad` on turn 1 AND persistence `good → good`, `bad → bad`
  on turn 2, earning only a small gain per site), and
- `u ∈ {u₃, u₄}` with `u₃ = 5, u₄ = 6` (`> 1`, so myopic greedy naturally takes `safe`, observing
  `unprobed → unprobed`).

Later in life, the agent faces a long (`H`-turn) costly site `u* ∈ (0, 1)` where `try` has
myopic pay `0 < u*` (strictly negative immediate advantage `-u*`), yet Bayes-optimal probes iff
`u* < (H - 1)/(H + 1)`.

## Learner (1-Step Horizon-Invariant Bellman Bootstrapping — No `h`-Feature, No Info Feature)
At every remaining length `h = 1, 2, …, H` (anchored at `V̂(·, 0) = 0`), the critic fits ONLY
a plain **affine function of the place `u`** per `(κ, a, h)` (`w_{κ,a,h} · u + b_{κ,a,h}`) to
the lived 1-step within-site transitions from the early `m = 3`-turn encounters:
- `(good, try)` from `u₁, u₂` (`r = +1, κ' = good`),
- `(bad, safe)` from `u₁, u₂` (`r = u, κ' = bad`),
- `(unprobed, try)` from `u₁, u₂` (empirical `good` fractions `p₁, p₂`),
- `(unprobed, safe)` from `u₃, u₄` (`r = u, κ' = unprobed`).

## Main Results
1. **`exact_short_to_long_bootstrap` (`p₁ = p₂ = 1/2`):** From `m = 3`-turn lived rows alone,
   1-step bootstrapping recovers `Q̂(u, unprobed, try, h) = ((h - 1)/2)(1 + u)` and
   `Q̂(u, unprobed, safe, h) = h u` for EVERY `u` and EVERY `h ≥ 1`, matching the **exact
   Bayes-optimal value `W_exact u h = max(h u, ((h - 1)/2)(1 + u))`** and **exact Bayes-optimal
   decision `try ↔ u < (h - 1)/(h + 1)`** at every later `(u*, H)` (e.g., probing at
   `u* = 1/2, H = 100` for `+24.25` gain, refusing at `u* = 9/10, H = 10`).
2. **`finite_sample_short_to_long_bootstrap` (finite `n` early sites, `L < M`):** Gives the
   exact finite-sample error `Q̂ - Q*` in terms of `e₁ = p₁ - 1/2, e₂ = p₂ - 1/2`. Whenever
   `|e₁|, |e₂| ≤ 1/20` (a margin-only requirement independent of `M` and `H`!), `Q̂(safe) = h u`
   stays exact for ALL `h ≥ 1`, greedy probes at `(1/2, H)` for EVERY `H ≥ 11`, and stays `safe`
   at `(9/10, 2)` (with `(9/10, 10)` requiring smaller `|e|` due to `3.5×` affine extrapolation
   leverage at `u* = 9/10`).
3. **`no_hardcoded_optimism_null_world` (`p₁ = p₂ = 0`, no hidden upside):** On a world where
   `try` always pays `-1`, the **exact same learner and features** bootstrap
   `Q̂(u, unprobed, try, h) = -1 + (h - 1) u < h u = Q̂(u, unprobed, safe, h)` for every `u > -1`
   and `h ≥ 1`, never probing — proving nothing optimistic was smuggled into the features.
4. **`kink_crossing_failure_of_bad_safe_support`:** If early `safe` rows sit inside `(0, 1)`
   (`u₃ = 1/5, u₄ = 3/10`) rather than `> 1`, both cross onto the `try` branch at `H = 2`, so at
   `H = 5` affine extrapolation of `Q̂(safe, 5)` underestimates `W_exact (4/5) 5 = 4` as
   `7/2 < 18/5`, wrongly probing at `(4/5, 5)`.
-/

noncomputable section
namespace ShortToLongBootstrap

/-- Agent's own fit state at the current site: unprobed (`θ̂ = 0`), good (`+1`), or bad (`-1`). -/
inductive FitState | unprobed | good | bad
  deriving DecidableEq

/-- Two actions at each site. -/
inductive Act | safe | tryAct
  deriving DecidableEq

/-- Unique affine function of `u` passing through `(u₁, y₁)` and `(u₂, y₂)`. -/
def affineInterp (u₁ u₂ y₁ y₂ u : ℝ) : ℝ :=
  ((u₂ - u) / (u₂ - u₁)) * y₁ + ((u - u₁) / (u₂ - u₁)) * y₂

lemma affineInterp_left {u₁ u₂ y₁ y₂ : ℝ} (hne : u₂ - u₁ ≠ 0) :
    affineInterp u₁ u₂ y₁ y₂ u₁ = y₁ := by
  unfold affineInterp; field_simp [hne]; ring

lemma affineInterp_right {u₁ u₂ y₁ y₂ : ℝ} (hne : u₂ - u₁ ≠ 0) :
    affineInterp u₁ u₂ y₁ y₂ u₂ = y₂ := by
  unfold affineInterp; field_simp [hne]; ring

lemma affineInterp_exact {u₁ u₂ a b u : ℝ} (hne : u₂ - u₁ ≠ 0) :
    affineInterp u₁ u₂ (a * u₁ + b) (a * u₂ + b) u = a * u + b := by
  unfold affineInterp; field_simp [hne]; ring

/-! ## Section 1: Exact Bayes-Optimal Value of a Site `(u, h)` -/

/-- Exact Bayes-optimal `h`-turn value of an unprobed site with outside option `u ∈ (-1, ∞)`. -/
def W_exact (u : ℝ) : ℕ → ℝ
  | 0 => 0
  | h + 1 => max (((h + 1 : ℕ) : ℝ) * u) (((h : ℝ) / 2) * (1 + u))

/-- Exact Bayes-optimal Bellman recursion: `W_exact u h` equals the true BAMDP optimal value
    `V*(u, unprobed, h)` for all `u ∈ [-1, ∞)`, while its `try` branch `(h / 2) * (1 + u)`
    equals true `Q*(u, unprobed, try, h + 1)` on `u ∈ [-1, 1]`. -/
theorem W_exact_bellman (u : ℝ) :
    ∀ h : ℕ, W_exact u (h + 1) =
      max (u + W_exact u h) (0 + (1 / 2) * (h : ℝ) + (1 / 2) * ((h : ℝ) * u))
  | 0 => by simp [W_exact]
  | h + 1 => by
      simp only [W_exact]
      have htry_eq : (0 : ℝ) + 1 / 2 * ((h + 1 : ℕ) : ℝ) + 1 / 2 * (((h + 1 : ℕ) : ℝ) * u) =
          (((h + 1 : ℕ) : ℝ) / 2) * (1 + u) := by ring
      rw [htry_eq]
      rw [add_max]
      have hs : u + ((h + 1 : ℕ) : ℝ) * u = ((h + 2 : ℕ) : ℝ) * u := by push_cast; ring
      rw [hs]
      rcases le_total u 1 with hle | hge
      · rw [max_assoc]
        congr 1
        have hdom : u + (h : ℝ) / 2 * (1 + u) ≤ (((h + 1 : ℕ) : ℝ) / 2) * (1 + u) := by
          push_cast; nlinarith
        exact (max_eq_right hdom).symm
      · have hh : (0 : ℝ) ≤ h := Nat.cast_nonneg h
        have h1 : (((h + 1 : ℕ) : ℝ) / 2) * (1 + u) ≤ ((h + 2 : ℕ) : ℝ) * u := by
          push_cast; nlinarith
        have h2 : u + (h : ℝ) / 2 * (1 + u) ≤ ((h + 2 : ℕ) : ℝ) * u := by
          push_cast; nlinarith
        rw [max_eq_left h1, max_eq_left h2, max_eq_left h1]

/-! ## Section 2: 1-Step Horizon-Invariant Bootstrapped Affine Critic -/

/-- Early training supports: myopically `try`-favorable `u₁ = -9/10, u₂ = -1/10`,
    and pure-`safe` `u₃ = 5, u₄ = 6`. -/
def u₁ : ℝ := -9 / 10
def u₂ : ℝ := -1 / 10
def u₃ : ℝ := 5
def u₄ : ℝ := 6

/-- 1-step horizon-invariant Bellman bootstrap on the lived `m = 3`-turn rows, with empirical
    `good` fractions `p₁, p₂ ∈ [0, 1]` at `u₁, u₂` and pure-`safe` support `(s₁, s₂)`.
    At every `h + 1`, each `(κ, a)` fits ONLY an affine function of `u` to the lived targets. -/
def bootV (p₁ p₂ s₁ s₂ : ℝ) : ℕ → FitState → ℝ → ℝ
  | 0, _, _ => 0
  | h + 1, .good, u =>
      affineInterp u₁ u₂ (1 + bootV p₁ p₂ s₁ s₂ h .good u₁)
        (1 + bootV p₁ p₂ s₁ s₂ h .good u₂) u
  | h + 1, .bad, u =>
      affineInterp u₁ u₂ (u₁ + bootV p₁ p₂ s₁ s₂ h .bad u₁)
        (u₂ + bootV p₁ p₂ s₁ s₂ h .bad u₂) u
  | h + 1, .unprobed, u =>
      let yTry₁ := p₁ * (1 + bootV p₁ p₂ s₁ s₂ h .good u₁) +
                   (1 - p₁) * (-1 + bootV p₁ p₂ s₁ s₂ h .bad u₁)
      let yTry₂ := p₂ * (1 + bootV p₁ p₂ s₁ s₂ h .good u₂) +
                   (1 - p₂) * (-1 + bootV p₁ p₂ s₁ s₂ h .bad u₂)
      let qTry := affineInterp u₁ u₂ yTry₁ yTry₂ u
      let qSafe := affineInterp s₁ s₂ (s₁ + bootV p₁ p₂ s₁ s₂ h .unprobed s₁)
                     (s₂ + bootV p₁ p₂ s₁ s₂ h .unprobed s₂) u
      max qSafe qTry

/-- Bootstrapped `Q̂(u, unprobed, try, h + 1)` from the lived `m = 3` rows at `u₁, u₂`. -/
def bootQTry (p₁ p₂ s₁ s₂ : ℝ) (h : ℕ) (u : ℝ) : ℝ :=
  let yTry₁ := p₁ * (1 + bootV p₁ p₂ s₁ s₂ h .good u₁) +
               (1 - p₁) * (-1 + bootV p₁ p₂ s₁ s₂ h .bad u₁)
  let yTry₂ := p₂ * (1 + bootV p₁ p₂ s₁ s₂ h .good u₂) +
               (1 - p₂) * (-1 + bootV p₁ p₂ s₁ s₂ h .bad u₂)
  affineInterp u₁ u₂ yTry₁ yTry₂ u

/-- Bootstrapped `Q̂(u, unprobed, safe, h + 1)` from the lived `m = 3` rows at `s₁, s₂`. -/
def bootQSafe (p₁ p₂ s₁ s₂ : ℝ) (h : ℕ) (u : ℝ) : ℝ :=
  affineInterp s₁ s₂ (s₁ + bootV p₁ p₂ s₁ s₂ h .unprobed s₁)
    (s₂ + bootV p₁ p₂ s₁ s₂ h .unprobed s₂) u

lemma bootV_unprobed_eq (p₁ p₂ s₁ s₂ : ℝ) (h : ℕ) (u : ℝ) :
    bootV p₁ p₂ s₁ s₂ (h + 1) .unprobed u =
      max (bootQSafe p₁ p₂ s₁ s₂ h u) (bootQTry p₁ p₂ s₁ s₂ h u) := rfl

lemma bootV_good (p₁ p₂ s₁ s₂ : ℝ) : ∀ h u, bootV p₁ p₂ s₁ s₂ h .good u = (h : ℝ)
  | 0, _ => rfl
  | h + 1, u => by
      simp only [bootV, bootV_good p₁ p₂ s₁ s₂ h]
      have hne : u₂ - u₁ ≠ 0 := by norm_num [u₁, u₂]
      have := affineInterp_exact (u₁ := u₁) (u₂ := u₂) (a := 0) (b := 1 + (h : ℝ)) (u := u) hne
      simpa [zero_mul, zero_add, add_comm] using this

lemma bootV_bad (p₁ p₂ s₁ s₂ : ℝ) : ∀ h u, bootV p₁ p₂ s₁ s₂ h .bad u = (h : ℝ) * u
  | 0, _ => by simp [bootV]
  | h + 1, u => by
      simp only [bootV, bootV_bad p₁ p₂ s₁ s₂ h]
      have hne : u₂ - u₁ ≠ 0 := by norm_num [u₁, u₂]
      have h1 : u₁ + (h : ℝ) * u₁ = ((h + 1 : ℕ) : ℝ) * u₁ + 0 := by push_cast; ring
      have h2 : u₂ + (h : ℝ) * u₂ = ((h + 1 : ℕ) : ℝ) * u₂ + 0 := by push_cast; ring
      rw [h1, h2, affineInterp_exact hne, add_zero]

/-- Exact closed form of `bootQTry` for ANY empirical fractions `p₁, p₂` and ANY `(h, u)`. -/
theorem bootQTry_closed (p₁ p₂ s₁ s₂ : ℝ) (h : ℕ) (u : ℝ) :
    bootQTry p₁ p₂ s₁ s₂ h u =
      ((h : ℝ) / 2) * (1 + u) +
        ((u₂ - u) / (u₂ - u₁)) * ((p₁ - 1 / 2) * (2 + (h : ℝ) * (1 - u₁))) +
        ((u - u₁) / (u₂ - u₁)) * ((p₂ - 1 / 2) * (2 + (h : ℝ) * (1 - u₂))) := by
  unfold bootQTry affineInterp
  rw [bootV_good, bootV_good, bootV_bad, bootV_bad]
  norm_num [u₁, u₂]; ring

/-- When `bootQTry` stays below `(h + 1) * s_j` at both `safe` support points `s₁, s₂` for all `h`,
    `bootQSafe` bootstraps to `((h + 1) : ℝ) * u` identically for EVERY `h` and EVERY `u`. -/
lemma bootQSafe_of_pure_branch (p₁ p₂ s₁ s₂ : ℝ) (hne : s₂ - s₁ ≠ 0)
    (hdom₁ : ∀ h : ℕ, bootQTry p₁ p₂ s₁ s₂ h s₁ ≤ ((h + 1 : ℕ) : ℝ) * s₁)
    (hdom₂ : ∀ h : ℕ, bootQTry p₁ p₂ s₁ s₂ h s₂ ≤ ((h + 1 : ℕ) : ℝ) * s₂) :
    (∀ h : ℕ, bootV p₁ p₂ s₁ s₂ h .unprobed s₁ = (h : ℝ) * s₁ ∧
              bootV p₁ p₂ s₁ s₂ h .unprobed s₂ = (h : ℝ) * s₂) ∧
    (∀ h u, bootQSafe p₁ p₂ s₁ s₂ h u = ((h + 1 : ℕ) : ℝ) * u) := by
  have hV : ∀ h : ℕ, bootV p₁ p₂ s₁ s₂ h .unprobed s₁ = (h : ℝ) * s₁ ∧
      bootV p₁ p₂ s₁ s₂ h .unprobed s₂ = (h : ℝ) * s₂ := by
    intro h
    induction h with
    | zero => simp [bootV]
    | succ m ih =>
        have hqs : ∀ u, bootQSafe p₁ p₂ s₁ s₂ m u = ((m + 1 : ℕ) : ℝ) * u := fun u => by
          unfold bootQSafe
          rw [ih.1, ih.2]
          have h1 : s₁ + (m : ℝ) * s₁ = ((m + 1 : ℕ) : ℝ) * s₁ + 0 := by push_cast; ring
          have h2 : s₂ + (m : ℝ) * s₂ = ((m + 1 : ℕ) : ℝ) * s₂ + 0 := by push_cast; ring
          rw [h1, h2, affineInterp_exact hne, add_zero]
        rw [bootV_unprobed_eq, bootV_unprobed_eq, hqs s₁, hqs s₂]
        exact ⟨max_eq_left (hdom₁ m), max_eq_left (hdom₂ m)⟩
  refine ⟨hV, fun h u => ?_⟩
  unfold bootQSafe
  rw [(hV h).1, (hV h).2]
  have h1 : s₁ + (h : ℝ) * s₁ = ((h + 1 : ℕ) : ℝ) * s₁ + 0 := by push_cast; ring
  have h2 : s₂ + (h : ℝ) * s₂ = ((h + 1 : ℕ) : ℝ) * s₂ + 0 := by push_cast; ring
  rw [h1, h2, affineInterp_exact hne, add_zero]

/-! ## Section 3: Main Theorems -/

/-- **Theorem 1 (Exact Short-to-Long Self-Bootstrapping, `p₁ = p₂ = 1/2`):**
    From ONLY `m = 3`-turn lived rows (`u₁ = -9/10, u₂ = -1/10, u₃ = 5, u₄ = 6`), 1-step
    horizon-invariant Bellman bootstrapping recovers for EVERY `h : ℕ` and EVERY `u : ℝ`:
    1. `bootQTry = (h / 2) * (1 + u)` and `bootQSafe = (h + 1) * u`,
    2. `bootV (h + 1) .unprobed u = W_exact u (h + 1)` (exact Bayes-optimal value!),
    3. exact Bayes-optimal action (`try` iff `u < h / (h + 2)`),
    4. at later costly `(u* = 1/2, H = 100)`: probes (`74.25 > 50`, net gain `+24.25`),
       and at short costly `(u* = 9/10, H = 10)`: stays `safe` (`9 > 8.55`). -/
theorem exact_short_to_long_bootstrap :
    (-1 < u₁ ∧ u₁ < u₂ ∧ u₂ < 0 ∧ 1 < u₃ ∧ u₃ < u₄) ∧
    (∀ h u, bootQTry (1 / 2) (1 / 2) u₃ u₄ h u = ((h : ℝ) / 2) * (1 + u)) ∧
    (∀ h u, bootQSafe (1 / 2) (1 / 2) u₃ u₄ h u = ((h + 1 : ℕ) : ℝ) * u) ∧
    (∀ h u, bootV (1 / 2) (1 / 2) u₃ u₄ h .unprobed u = W_exact u h) ∧
    (∀ h u, bootQSafe (1 / 2) (1 / 2) u₃ u₄ h u < bootQTry (1 / 2) (1 / 2) u₃ u₄ h u ↔
      u < (h : ℝ) / ((h : ℝ) + 2)) ∧
    bootQSafe (1 / 2) (1 / 2) u₃ u₄ 99 (1 / 2) < bootQTry (1 / 2) (1 / 2) u₃ u₄ 99 (1 / 2) ∧
    bootQTry (1 / 2) (1 / 2) u₃ u₄ 9 (9 / 10) < bootQSafe (1 / 2) (1 / 2) u₃ u₄ 9 (9 / 10) := by
  have htry : ∀ h u, bootQTry (1 / 2) (1 / 2) u₃ u₄ h u = ((h : ℝ) / 2) * (1 + u) := fun h u => by
    rw [bootQTry_closed]; ring
  have hsafe := (bootQSafe_of_pure_branch (1 / 2) (1 / 2) u₃ u₄ (by norm_num [u₃, u₄])
    (fun h => by rw [htry]; norm_num [u₃]; linarith)
    (fun h => by rw [htry]; norm_num [u₄]; linarith)).2
  refine ⟨by norm_num [u₁, u₂, u₃, u₄], htry, hsafe, ?_, ?_, ?_, ?_⟩
  · intro h u
    cases h with
    | zero => rfl
    | succ m => rw [bootV_unprobed_eq, hsafe, htry]; rfl
  · intro h u
    rw [hsafe, htry]
    have hpos : (0 : ℝ) < (h : ℝ) + 2 := by positivity
    rw [lt_div_iff₀ hpos]
    push_cast; constructor <;> intro H <;> linarith
  · rw [hsafe, htry]; norm_num
  · rw [hsafe, htry]; norm_num

/-- **Theorem 2 (Finite-Sample Short-to-Long Robustness, Margin-Only, Independent of `M` & `H`):**
    Whenever the empirical good-site frequencies `p₁, p₂` from `n` early `m = 3`-turn sites
    satisfy `|p₁ - 1/2| ≤ 1/20` and `|p₂ - 1/2| ≤ 1/20` (independent of total unknowns `M` and
    horizon `H`!):
    1. `bootQSafe p₁ p₂ u₃ u₄ h u = (h + 1) * u` remains **exact** for ALL `h : ℕ` and ALL `u`,
    2. at later costly `u* = 1/2`, greedy probes for **EVERY** horizon `H = h + 1 ≥ 11`
       (`10 ≤ h`, literally `H`-independent!),
    3. at short costly `(u* = 9/10, H = 2)`: greedy still stays `safe` (`bootQTry < bootQSafe`). -/
theorem finite_sample_short_to_long_bootstrap (p₁ p₂ : ℝ)
    (he₁ : |p₁ - 1 / 2| ≤ 1 / 20) (he₂ : |p₂ - 1 / 2| ≤ 1 / 20) :
    (∀ h u, bootQSafe p₁ p₂ u₃ u₄ h u = ((h + 1 : ℕ) : ℝ) * u) ∧
    (∀ h : ℕ, 10 ≤ h → bootQSafe p₁ p₂ u₃ u₄ h (1 / 2) < bootQTry p₁ p₂ u₃ u₄ h (1 / 2)) ∧
    bootQTry p₁ p₂ u₃ u₄ 1 (9 / 10) < bootQSafe p₁ p₂ u₃ u₄ 1 (9 / 10) := by
  rw [abs_le] at he₁ he₂
  have hsafe := (bootQSafe_of_pure_branch p₁ p₂ u₃ u₄ (by norm_num [u₃, u₄])
    (fun h => by
      rw [bootQTry_closed]
      have hh : (0 : ℝ) ≤ h := Nat.cast_nonneg h
      norm_num [u₁, u₂, u₃]; nlinarith)
    (fun h => by
      rw [bootQTry_closed]
      have hh : (0 : ℝ) ≤ h := Nat.cast_nonneg h
      norm_num [u₁, u₂, u₄]; nlinarith)).2
  refine ⟨hsafe, ?_, ?_⟩
  · intro h hh
    have hh' : (10 : ℝ) ≤ (h : ℝ) := by exact_mod_cast hh
    rw [hsafe, bootQTry_closed]; norm_num [u₁, u₂]; nlinarith
  · rw [hsafe, bootQTry_closed]; norm_num [u₁, u₂]; linarith

/-- **Theorem 3 (No Hardcoded Optimism — Null World `p₁ = p₂ = 0`):**
    On a world with NO hidden upside (`try` always pays `-1`, so empirical `p₁ = p₂ = 0`), the
    **exact same learner and features** bootstrap
      `bootQTry 0 0 u₃ u₄ h u = -1 + h * u < (h + 1) * u = bootQSafe 0 0 u₃ u₄ h u`
    for EVERY `u > -1` and EVERY `h : ℕ` — never probing! -/
theorem no_hardcoded_optimism_null_world :
    (∀ h u, bootQTry 0 0 u₃ u₄ h u = -1 + (h : ℝ) * u) ∧
    (∀ h u, bootQSafe 0 0 u₃ u₄ h u = ((h + 1 : ℕ) : ℝ) * u) ∧
    (∀ h u, -1 < u → bootQTry 0 0 u₃ u₄ h u < bootQSafe 0 0 u₃ u₄ h u) := by
  have htry : ∀ h u, bootQTry 0 0 u₃ u₄ h u = -1 + (h : ℝ) * u := fun h u => by
    rw [bootQTry_closed]; norm_num [u₁, u₂]; ring
  have hsafe := (bootQSafe_of_pure_branch 0 0 u₃ u₄ (by norm_num [u₃, u₄])
    (fun h => by rw [htry]; norm_num [u₃]; linarith)
    (fun h => by rw [htry]; norm_num [u₄]; linarith)).2
  refine ⟨htry, hsafe, fun h u hu => ?_⟩
  rw [htry, hsafe]; push_cast; linarith

/-- **Theorem 4 (Sharp Failure Boundary — Kink-Crossing `safe` Support `(1/5, 3/10)`):**
    If early `safe` rows lie inside `(0, 1)` (`s₁ = 1/5, s₂ = 3/10`) rather than `> 1`, both
    cross onto the `try` branch at `H = 2`, so at `H = 5` affine extrapolation of `bootQSafe`
    underestimates `W_exact (4/5) 5 = 4` as `7/2 < 18/5 = bootQTry`, wrongly probing at
    `(u* = 4/5, H = 5)` where staying `safe` (`4 > 18/5`) is strictly optimal. -/
theorem kink_crossing_failure_of_bad_safe_support :
    let s₁ : ℝ := 1 / 5
    let s₂ : ℝ := 3 / 10
    bootQSafe (1 / 2) (1 / 2) s₁ s₂ 4 (4 / 5) = 7 / 2 ∧
    bootQTry (1 / 2) (1 / 2) s₁ s₂ 4 (4 / 5) = 18 / 5 ∧
    bootQSafe (1 / 2) (1 / 2) s₁ s₂ 4 (4 / 5) < bootQTry (1 / 2) (1 / 2) s₁ s₂ 4 (4 / 5) ∧
    (((4 : ℕ) : ℝ) / 2) * (1 + 4 / 5) < (((5 : ℕ) : ℝ) * (4 / 5)) := by
  dsimp only
  have htry : ∀ h u, bootQTry (1 / 2) (1 / 2) (1 / 5) (3 / 10) h u = ((h : ℝ) / 2) * (1 + u) :=
    fun h u => by rw [bootQTry_closed]; ring
  have hV1 : bootV (1 / 2) (1 / 2) (1 / 5) (3 / 10) 1 .unprobed (1 / 5) = 1 / 5 ∧
      bootV (1 / 2) (1 / 2) (1 / 5) (3 / 10) 1 .unprobed (3 / 10) = 3 / 10 := by
    constructor
    · rw [bootV_unprobed_eq, htry]; unfold bootQSafe bootV; norm_num [affineInterp]
    · rw [bootV_unprobed_eq, htry]; unfold bootQSafe bootV; norm_num [affineInterp]
  have hV2 : bootV (1 / 2) (1 / 2) (1 / 5) (3 / 10) 2 .unprobed (1 / 5) = 3 / 5 ∧
      bootV (1 / 2) (1 / 2) (1 / 5) (3 / 10) 2 .unprobed (3 / 10) = 13 / 20 := by
    constructor
    · rw [bootV_unprobed_eq, htry]; unfold bootQSafe; rw [hV1.1, hV1.2]; norm_num [affineInterp]
    · rw [bootV_unprobed_eq, htry]; unfold bootQSafe; rw [hV1.1, hV1.2]; norm_num [affineInterp]
  have hV3 : bootV (1 / 2) (1 / 2) (1 / 5) (3 / 10) 3 .unprobed (1 / 5) = 6 / 5 ∧
      bootV (1 / 2) (1 / 2) (1 / 5) (3 / 10) 3 .unprobed (3 / 10) = 13 / 10 := by
    constructor
    · rw [bootV_unprobed_eq, htry]; unfold bootQSafe; rw [hV2.1, hV2.2]; norm_num [affineInterp]
    · rw [bootV_unprobed_eq, htry]; unfold bootQSafe; rw [hV2.1, hV2.2]; norm_num [affineInterp]
  have hV4 : bootV (1 / 2) (1 / 2) (1 / 5) (3 / 10) 4 .unprobed (1 / 5) = 9 / 5 ∧
      bootV (1 / 2) (1 / 2) (1 / 5) (3 / 10) 4 .unprobed (3 / 10) = 39 / 20 := by
    constructor
    · rw [bootV_unprobed_eq, htry]; unfold bootQSafe; rw [hV3.1, hV3.2]; norm_num [affineInterp]
    · rw [bootV_unprobed_eq, htry]; unfold bootQSafe; rw [hV3.1, hV3.2]; norm_num [affineInterp]
  have hqs4 : bootQSafe (1 / 2) (1 / 2) (1 / 5) (3 / 10) 4 (4 / 5) = 7 / 2 := by
    unfold bootQSafe; rw [hV4.1, hV4.2]; norm_num [affineInterp]
  have hqt4 : bootQTry (1 / 2) (1 / 2) (1 / 5) (3 / 10) 4 (4 / 5) = 18 / 5 := by
    rw [htry]; norm_num
  refine ⟨hqs4, hqt4, by linarith, by norm_num⟩

end ShortToLongBootstrap
end

#print axioms ShortToLongBootstrap.W_exact_bellman
#print axioms ShortToLongBootstrap.exact_short_to_long_bootstrap
#print axioms ShortToLongBootstrap.finite_sample_short_to_long_bootstrap
#print axioms ShortToLongBootstrap.no_hardcoded_optimism_null_world
#print axioms ShortToLongBootstrap.kink_crossing_failure_of_bad_safe_support
