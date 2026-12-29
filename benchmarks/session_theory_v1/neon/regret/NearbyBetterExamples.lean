import NearbyBetter

/-!
# Many-Turn Witnesses for `NearbyBetter.loss_bounded` and the Moving-Kink Wall

Directly answers whether `NearbyBetter.loss_bounded` (item 39) is non-empty beyond one turn
when there are strictly fewer features than landings (`finrank ℝ E < |landings|`) and the
first episode is strictly suboptimal.

## Main Results

1. **Plainest 1-Feature Many-Turn Witness (`plainest_many_turn_witness`):**
   On `S = ℝ`, `X = Bool` (`sgn x = ±1`), `f₁ s x = s + sgn x`, `r₁ s x = s`,
   `φ₁ (h + 1) s x = s ∈ ℝ` (`finrank ℝ ℝ = 1`), for EVERY horizon `H ≥ 2`:
   - `f₁` is surjective onto `ℝ` (infinitely many landings; already 2 distinct landings `{-1, +1}`
     on turn 1 from `s = 0`),
   - ALL premises of `NearbyBetter.loss_bounded` hold (with `W 0 = ⊥`, `W (k + 1) = ⊤`,
     `best₁ H 0 = H(H-1)/2` proved to be the exact global optimum, and universal `near` holding
     for every subspace `W ≤ ℝ` and every policy `π`),
   - episode 0 is strictly suboptimal (`val (π 0) H 0 = -H(H-1)/2 < H(H-1)/2 = best₁ H 0`),
   - `NearbyBetter.loss_bounded` applies verbatim, bounding total loss across all `K` episodes
     by `1 · H(H - 1)`.

2. **2-Feature Counter-Myopic, Model-Free Affine-Critic Witness
   (`counter_myopic_two_feature_witness`):**
   On `S = ℝ`, `X = Bool`, `f₂ s x = s + sgn x`, `r₂ s x = 2 s - sgn x`,
   `φ₂ (h + 1) s x = (s, sgn x) ∈ ℝ × ℝ` (`finrank = 2 < ∞` landings):
   - BOTH `r₂` and `f₂` depend on `s` and `x`,
   - the optimal policy genuinely reverses with turns left (`false` at `h = 1`, `true` at `h ≥ 2`),
   - the learner's claims `C₂ θ₁ θ₂ (h + 1) s x = ⟨w_h, φ₂ (h + 1) s x⟩ + c_h` are a model-free
     affine critic in `φ₂` whose Bellman inconsistency is `(θ₁ - 2) s + (θ₂ + 1) sgn x`,
   - ALL premises of `NearbyBetter.loss_bounded` + universal `near` hold for every `H ≥ 2`, with
     episode 0 strictly suboptimal by `2 (H - 1)^2`.

3. **Why `linear_law_counts_landings` Did Not Rule These Out, and Where Model-Free Linear
   Consistency DOES Break (`moving_kinks_linearIndependent`,
   `moving_kink_breaks_finite_model_free`):**
   `linear_law_counts_landings` quantifies over *every* `V : S → ℝ`, whereas `Consistent` only
   sees the critic's own `top C π h`. Examples 1–2 escape because `f` and `r` are additive in
   `(s, x)`, so the optimal next-step act does not depend on `s` and `max` lands in a
   state-independent constant. The moment the optimal next-step act switches sign with the
   landing — `r(s, x) = (θ₁ s + θ₂) sgn x`, `f(s, x) = s + sgn x` — the 1-step greedy value
   `top_{θ̂}(1, s + 1) = |θ̂₁ (s + 1) + θ̂₂|` develops a moving kink at `-(θ̂₂/θ̂₁) - 1`. We prove
   that `{s ↦ |s - k|}_{k < N}` is linearly independent for every `N : ℕ`, so NO fixed
   finite-dimensional feature space can keep a model-free linear critic Bellman-consistent across
   moving switching kinks.
-/

open Submodule Module
open NearbyBetter

noncomputable section
namespace NearbyBetterExamples

/-- Action sign `±1`. -/
def sgn (x : Bool) : ℝ := if x then 1 else -1

lemma sgn_le_one (x : Bool) : sgn x ≤ 1 := by cases x <;> norm_num [sgn]
lemma neg_one_le_sgn (x : Bool) : -1 ≤ sgn x := by cases x <;> norm_num [sgn]

/-! ## Section 1: Plainest 1-Feature Many-Turn Witness (`finrank = 1`, `H ≥ 2`, `S = ℝ`) -/

def f₁ (s : ℝ) (x : Bool) : ℝ := s + sgn x
def r₁ (s : ℝ) (_ : Bool) : ℝ := s
def φ₁ (_ : ℕ) (s : ℝ) (_ : Bool) : ℝ := s

/-- Claim function of a learner guessing pay slope `θ` (affine in `(s, sgn x)` at each `h`). -/
def C₁ (θ : ℝ) : ℕ → ℝ → Bool → ℝ
  | 0, _, _ => 0
  | h + 1, s, x =>
      ((h + 1 : ℕ) : ℝ) * θ * s + (h : ℝ) * θ * sgn x +
        ((h : ℝ) * ((h : ℝ) - 1) / 2) * |θ|

/-- Greedy policy for `C₁ θ`: `+1` when `0 ≤ θ`, `-1` when `θ < 0`. -/
noncomputable def π₁ (θ : ℝ) (_ : ℕ) (_ : ℝ) : Bool :=
  if 0 ≤ θ then true else false

/-- Exact optimal `h`-turn value from `s` under `(f₁, r₁)`. -/
def best₁ (h : ℕ) (s : ℝ) : ℝ :=
  (h : ℝ) * s + (h : ℝ) * ((h : ℝ) - 1) / 2

lemma mul_sgn_le_abs (a : ℝ) (x : Bool) : a * sgn x ≤ |a| := by
  cases x <;> simp only [sgn, ↓reduceIte, Bool.false_eq_true, mul_one, mul_neg]
  · exact neg_le_abs a
  · exact le_abs_self a

lemma mul_sgn_greedy (θ : ℝ) : θ * sgn (if 0 ≤ θ then true else false) = |θ| := by
  split_ifs with h
  · simp [sgn, abs_of_nonneg h]
  · push Not at h; simp [sgn, abs_of_neg h]

lemma C₁_greedy (θ : ℝ) : ∀ h s x, C₁ θ h s x ≤ C₁ θ h s (π₁ θ h s)
  | 0, _, _ => le_rfl
  | h + 1, s, x => by
      simp only [C₁, π₁]
      have h1 : (h : ℝ) * θ * sgn x ≤ (h : ℝ) * |θ| := by
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_left (mul_sgn_le_abs θ x) (Nat.cast_nonneg h)
      have h2 : (h : ℝ) * θ * sgn (if 0 ≤ θ then true else false) = (h : ℝ) * |θ| := by
        rw [mul_assoc, mul_sgn_greedy]
      linarith

lemma C₁_top (θ : ℝ) : ∀ h s,
    top (C₁ θ) (π₁ θ) h s =
      (h : ℝ) * θ * s + ((h : ℝ) * ((h : ℝ) - 1) / 2) * |θ|
  | 0, _ => by simp [top]
  | h + 1, s => by
      simp only [top, C₁, π₁]
      have h2 : (h : ℝ) * θ * sgn (if 0 ≤ θ then true else false) = (h : ℝ) * |θ| := by
        rw [mul_assoc, mul_sgn_greedy]
      rw [h2]; push_cast; ring

lemma C₁_consistent (θ : ℝ) (W : Submodule ℝ ℝ) (hW : W = ⊥ ∨ θ = 1) :
    Consistent f₁ r₁ φ₁ W (C₁ θ) (π₁ θ) := by
  refine ⟨(θ - 1) • LinearMap.id, ?_, ?_⟩
  · intro e he
    rcases hW with rfl | rfl
    · simp only [mem_bot] at he; subst he; simp
    · simp
  · intro h s x
    rw [C₁, C₁_top, f₁, r₁, φ₁]
    simp only [LinearMap.smul_apply, LinearMap.id_apply, smul_eq_mul]
    push_cast; ring

lemma val₁_le_best₁ (π : ℕ → ℝ → Bool) : ∀ h s, val f₁ r₁ π h s ≤ best₁ h s
  | 0, _ => by simp [val, best₁]
  | h + 1, s => by
      rw [val, r₁, f₁]
      have ih := val₁_le_best₁ π h (s + sgn (π (h + 1) s))
      have hs : sgn (π (h + 1) s) ≤ 1 := sgn_le_one _
      have hh : (0 : ℝ) ≤ h := Nat.cast_nonneg h
      unfold best₁ at ih ⊢
      push_cast; nlinarith

lemma val₁_opt : ∀ h s, val f₁ r₁ (π₁ 1) h s = best₁ h s
  | 0, _ => by simp [val, best₁]
  | h + 1, s => by
      rw [val, r₁, f₁, val₁_opt h]
      have hπ : sgn (π₁ 1 (h + 1) s) = 1 := by simp [π₁, sgn]
      rw [hπ]; unfold best₁; push_cast; ring

lemma val₁_init : ∀ h s,
    val f₁ r₁ (π₁ (-1)) h s = (h : ℝ) * s - (h : ℝ) * ((h : ℝ) - 1) / 2
  | 0, _ => by simp [val]
  | h + 1, s => by
      rw [val, r₁, f₁, val₁_init h]
      have hπ : sgn (π₁ (-1) (h + 1) s) = -1 := by norm_num [π₁, sgn]
      rw [hπ]; push_cast; ring

/-- No `H ≥ 2` walk from `0` stays in `⊥`, so universal `near` holds for every `W ≤ ℝ` and `π`. -/
lemma near₁_universal (H : ℕ) (hH : 2 ≤ H) (W : Submodule ℝ ℝ) (π : ℕ → ℝ → Bool)
    (hw : Within f₁ φ₁ W π H 0) (hlt : val f₁ r₁ π H 0 < best₁ H 0) :
    ∃ π', Within f₁ φ₁ W π' H 0 ∧ val f₁ r₁ π H 0 < val f₁ r₁ π' H 0 := by
  obtain ⟨m, rfl⟩ : ∃ m, H = m + 2 := ⟨H - 2, by omega⟩
  have h1 : f₁ 0 (π (m + 2) 0) ∈ W := hw.2.1
  have hne : f₁ 0 (π (m + 2) 0) ≠ 0 := by
    simp only [f₁, zero_add]; cases π (m + 2) 0 <;> norm_num [sgn]
  have htop : W = ⊤ := by
    rw [eq_top_iff]
    intro y _
    have hsm : (y / f₁ 0 (π (m + 2) 0)) • f₁ 0 (π (m + 2) 0) ∈ W := W.smul_mem _ h1
    rwa [smul_eq_mul, div_mul_cancel₀ _ hne] at hsm
  refine ⟨π₁ 1, ?_, ?_⟩
  · subst htop
    have hall : ∀ h s, Within f₁ φ₁ ⊤ (π₁ 1) h s := by
      intro h; induction h with
      | zero => intro _; trivial
      | succ h ih => intro s; exact ⟨trivial, ih _⟩
    exact hall (m + 2) 0
  · rw [val₁_opt]; exact hlt

/-- **Theorem 1 (Plainest Many-Turn Witness for `NearbyBetter.loss_bounded`):**
    For EVERY horizon `H ≥ 2`, on `S = ℝ`, `E = ℝ` (`finrank = 1`), `f₁ s x = s + sgn x`,
    `r₁ s x = s`, `φ₁ _ s _ = s`:
    1. `finrank ℝ ℝ = 1`, while `f₁` is surjective onto `ℝ` (and already hits 2 distinct
       landings `{-1, +1}` on turn 1 from `0`),
    2. `best₁ H s` is the exact optimal `H`-turn value (attained by `π₁ 1`),
    3. episode 0 is strictly suboptimal (`val (π 0) H 0 < best₁ H 0`),
    4. ALL premises of `NearbyBetter.loss_bounded` (and universal `near`) hold, yielding the
       exact `1 · H(H - 1)` total loss bound across every `K : ℕ`. -/
theorem plainest_many_turn_witness (H : ℕ) (hH : 2 ≤ H) :
    let W : ℕ → Submodule ℝ ℝ := fun k => if k = 0 then ⊥ else ⊤
    let π : ℕ → ℕ → ℝ → Bool := fun k => if k = 0 then π₁ (-1) else π₁ 1
    let C : ℕ → ℕ → ℝ → Bool → ℝ := fun k => if k = 0 then C₁ (-1) else C₁ 1
    let s : ℕ → ℝ := fun _ => 0
    Module.finrank ℝ ℝ = 1 ∧
    Function.Surjective (fun p : ℝ × Bool => f₁ p.1 p.2) ∧
    f₁ 0 false ≠ f₁ 0 true ∧
    (∀ p t, val f₁ r₁ p H t ≤ best₁ H t) ∧
    val f₁ r₁ (π 0) H (s 0) < best₁ H (s 0) ∧
    Monotone W ∧
    (∀ k, Within f₁ φ₁ (W (k + 1)) (π k) H (s k)) ∧
    (∀ k, Consistent f₁ r₁ φ₁ (W k) (C k) (π k)) ∧
    (∀ k h t x, C k h t x ≤ C k h t (π k h t)) ∧
    (∀ K, ∑ k ∈ Finset.range K, (best₁ H (s k) - val f₁ r₁ (π k) H (s k)) ≤
      (Module.finrank ℝ ℝ : ℝ) * ((H : ℝ) * ((H : ℝ) - 1))) := by
  dsimp only
  let W : ℕ → Submodule ℝ ℝ := fun k => if k = 0 then ⊥ else ⊤
  let π : ℕ → ℕ → ℝ → Bool := fun k => if k = 0 then π₁ (-1) else π₁ 1
  let C : ℕ → ℕ → ℝ → Bool → ℝ := fun k => if k = 0 then C₁ (-1) else C₁ 1
  let s : ℕ → ℝ := fun _ => 0
  have hmono : Monotone W := by
    intro a b hab
    by_cases ha : a = 0
    · subst ha; simp [W]
    · have hb : b ≠ 0 := by omega
      simp [W, ha, hb]
  have htop_within : ∀ p h t, Within f₁ φ₁ ⊤ p h t := by
    intro p h; induction h with
    | zero => intro _; trivial
    | succ h ih => intro t; exact ⟨trivial, ih _⟩
  have hlived : ∀ k, Within f₁ φ₁ (W (k + 1)) (π k) H (s k) := by
    intro k; simp only [W, Nat.succ_ne_zero, ↓reduceIte]; exact htop_within _ H 0
  have hcons : ∀ k, Consistent f₁ r₁ φ₁ (W k) (C k) (π k) := by
    intro k
    by_cases hk : k = 0
    · subst hk; simp only [W, C, π, ↓reduceIte]; exact C₁_consistent (-1) ⊥ (Or.inl rfl)
    · simp only [W, C, π, hk, ↓reduceIte]; exact C₁_consistent 1 ⊤ (Or.inr rfl)
  have hgreedy : ∀ k h t x, C k h t x ≤ C k h t (π k h t) := by
    intro k h t x
    by_cases hk : k = 0
    · subst hk; simp only [C, π, ↓reduceIte]; exact C₁_greedy (-1) h t x
    · simp only [C, π, hk, ↓reduceIte]; exact C₁_greedy 1 h t x
  have hH_ge : (2 : ℝ) ≤ (H : ℝ) := by exact_mod_cast hH
  have hR0 : (0 : ℝ) ≤ (H : ℝ) * ((H : ℝ) - 1) := by nlinarith
  have hR : ∀ k, best₁ H (s k) - val f₁ r₁ (π k) H (s k) ≤ (H : ℝ) * ((H : ℝ) - 1) := by
    intro k
    by_cases hk : k = 0
    · subst hk
      simp only [π, s, ↓reduceIte, val₁_init, best₁]
      linarith
    · simp only [π, s, hk, ↓reduceIte, val₁_opt]
      linarith
  have hnear : ∀ k, Within f₁ φ₁ (W k) (π k) H (s k) →
      val f₁ r₁ (π k) H (s k) < best₁ H (s k) →
      ∃ π', Within f₁ φ₁ (W k) π' H (s k) ∧ val f₁ r₁ (π k) H (s k) < val f₁ r₁ π' H (s k) :=
    fun k hw hlt => near₁_universal H hH (W k) (π k) hw hlt
  refine ⟨Module.finrank_self ℝ, ?_, ?_, fun p t => val₁_le_best₁ p H t, ?_,
    hmono, hlived, hcons, hgreedy, ?_⟩
  · intro y; exact ⟨(y - 1, true), by simp [f₁, sgn]⟩
  · norm_num [f₁, sgn]
  · simp only [↓reduceIte, val₁_init, best₁]
    nlinarith
  · intro K
    exact NearbyBetter.loss_bounded f₁ r₁ φ₁ W π H s hmono hlived C hcons hgreedy
      (best₁ H) hR hR0 hnear K

/-! ## Section 2: 2-Feature Counter-Myopic, Model-Free Affine-Critic Witness -/

def f₂ (s : ℝ) (x : Bool) : ℝ := s + sgn x
def r₂ (s : ℝ) (x : Bool) : ℝ := 2 * s - sgn x
def φ₂ (_ : ℕ) (s : ℝ) (x : Bool) : ℝ × ℝ := (s, sgn x)

/-- State-independent intercept accumulated by exact Bellman backup of `C₂`. -/
def c₂ (θ₁ θ₂ : ℝ) : ℕ → ℝ
  | 0 => 0
  | h + 1 => c₂ θ₁ θ₂ h + |θ₂ + (h : ℝ) * θ₁|

/-- Model-free affine critic `C₂ θ₁ θ₂ (h + 1) s x = ⟨w_h, φ₂ (h + 1) s x⟩ + c_h`. -/
def C₂ (θ₁ θ₂ : ℝ) : ℕ → ℝ → Bool → ℝ
  | 0, _, _ => 0
  | h + 1, s, x =>
      ((h + 1 : ℕ) : ℝ) * θ₁ * s + (θ₂ + (h : ℝ) * θ₁) * sgn x + c₂ θ₁ θ₂ h

/-- Greedy policy for `C₂ θ₁ θ₂`: genuinely depends on turns left `h`! -/
noncomputable def π₂ (θ₁ θ₂ : ℝ) : ℕ → ℝ → Bool
  | 0, _ => false
  | h + 1, _ => if 0 ≤ θ₂ + (h : ℝ) * θ₁ then true else false

/-- Exact optimal `h`-turn value from `s` under `(f₂, r₂)`. -/
def best₂ (h : ℕ) (s : ℝ) : ℝ :=
  2 * (h : ℝ) * s + c₂ 2 (-1) h

lemma C₂_greedy (θ₁ θ₂ : ℝ) : ∀ h s x, C₂ θ₁ θ₂ h s x ≤ C₂ θ₁ θ₂ h s (π₂ θ₁ θ₂ h s)
  | 0, _, _ => le_rfl
  | h + 1, s, x => by
      simp only [C₂, π₂]
      have h1 := mul_sgn_le_abs (θ₂ + (h : ℝ) * θ₁) x
      have h2 := mul_sgn_greedy (θ₂ + (h : ℝ) * θ₁)
      linarith

lemma C₂_top (θ₁ θ₂ : ℝ) : ∀ h s,
    top (C₂ θ₁ θ₂) (π₂ θ₁ θ₂) h s = (h : ℝ) * θ₁ * s + c₂ θ₁ θ₂ h
  | 0, _ => by simp [top, c₂]
  | h + 1, s => by
      simp only [top, C₂, π₂, c₂]
      rw [mul_sgn_greedy]; push_cast; ring

lemma C₂_consistent (θ₁ θ₂ : ℝ) (W : Submodule ℝ (ℝ × ℝ))
    (hW : W = ⊥ ∨ (θ₁ = 2 ∧ θ₂ = -1)) :
    Consistent f₂ r₂ φ₂ W (C₂ θ₁ θ₂) (π₂ θ₁ θ₂) := by
  let l : (ℝ × ℝ) →ₗ[ℝ] ℝ :=
    (θ₁ - 2) • LinearMap.fst ℝ ℝ ℝ + (θ₂ + 1) • LinearMap.snd ℝ ℝ ℝ
  refine ⟨l, ?_, ?_⟩
  · intro e he
    rcases hW with rfl | ⟨rfl, rfl⟩
    · simp only [mem_bot] at he; subst he; simp
    · simp [l]
  · intro h s x
    rw [C₂, C₂_top, f₂, r₂, φ₂]
    simp only [l, LinearMap.add_apply, LinearMap.smul_apply, LinearMap.fst_apply,
      LinearMap.snd_apply, smul_eq_mul]
    push_cast; ring

lemma val₂_le_best₂ (π : ℕ → ℝ → Bool) : ∀ h s, val f₂ r₂ π h s ≤ best₂ h s
  | 0, _ => by simp [val, best₂, c₂]
  | h + 1, s => by
      rw [val, r₂, f₂]
      have ih := val₂_le_best₂ π h (s + sgn (π (h + 1) s))
      have ha : (-1 + (h : ℝ) * 2) * sgn (π (h + 1) s) ≤ |-1 + (h : ℝ) * 2| :=
        mul_sgn_le_abs _ _
      unfold best₂ at ih ⊢
      rw [c₂]; push_cast at ih ⊢; linarith

lemma val₂_opt : ∀ h s, val f₂ r₂ (π₂ 2 (-1)) h s = best₂ h s
  | 0, _ => by simp [val, best₂, c₂]
  | h + 1, s => by
      rw [val, r₂, f₂, val₂_opt h]
      unfold best₂; rw [c₂]
      have hg := mul_sgn_greedy (-1 + (h : ℝ) * 2)
      simp only [π₂]
      push_cast; linarith

/-- Any `H ≥ 2` walk from `0` visits `(0, ±1)` and `(±1, ±1)`, which span all of `ℝ × ℝ`. -/
lemma within₂_forces_top (H : ℕ) (hH : 2 ≤ H) (W : Submodule ℝ (ℝ × ℝ)) (π : ℕ → ℝ → Bool)
    (hw : Within f₂ φ₂ W π H 0) : W = ⊤ := by
  obtain ⟨m, rfl⟩ : ∃ m, H = m + 2 := ⟨H - 2, by omega⟩
  set x₁ : ℝ := sgn (π (m + 2) 0)
  set x₂ : ℝ := sgn (π (m + 1) (f₂ 0 (π (m + 2) 0)))
  have hv₁ : ((0 : ℝ), x₁) ∈ W := hw.1
  have hv₂ : (x₁, x₂) ∈ W := by
    have h := hw.2.1
    convert h using 1
    simp [φ₂, f₂, x₁, x₂]
  have hx₁ : x₁ ≠ 0 := by
    dsimp only [x₁]; cases π (m + 2) 0 <;> norm_num [sgn]
  have he₂ : ((0 : ℝ), (1 : ℝ)) ∈ W := by
    have h := W.smul_mem (x₁⁻¹) hv₁
    simpa [Prod.smul_mk, inv_mul_cancel₀ hx₁] using h
  have he₁ : ((1 : ℝ), (0 : ℝ)) ∈ W := by
    have hsub : (x₁, (0 : ℝ)) ∈ W := by
      have h := W.sub_mem hv₂ (W.smul_mem x₂ he₂)
      simpa [Prod.smul_mk] using h
    have h := W.smul_mem (x₁⁻¹) hsub
    simpa [Prod.smul_mk, inv_mul_cancel₀ hx₁] using h
  rw [eq_top_iff]
  rintro ⟨a, b⟩ _
  have h := W.add_mem (W.smul_mem a he₁) (W.smul_mem b he₂)
  simpa [Prod.smul_mk] using h

lemma val₂_init_diff : ∀ m s,
    best₂ (m + 1) s - val f₂ r₂ (π₂ (-2) (-1)) (m + 1) s = 2 * (m : ℝ) ^ 2
  | 0, s => by
      norm_num [val, best₂, c₂, r₂, π₂, sgn]
  | m + 1, s => by
      rw [val, r₂, f₂]
      have him := val₂_init_diff m (s + sgn (π₂ (-2) (-1) (m + 2) s))
      have hπ : sgn (π₂ (-2) (-1) (m + 2) s) = -1 := by
        simp only [π₂]
        have hneg : ¬ (0 : ℝ) ≤ -1 + ((m + 1 : ℕ) : ℝ) * (-2) := by
          have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m; push_cast; linarith
        simp only [hneg, ↓reduceIte]; rfl
      rw [hπ] at him ⊢
      unfold best₂ at him ⊢
      rw [c₂]
      have hpos : (0 : ℝ) ≤ -1 + ((m + 1 : ℕ) : ℝ) * 2 := by
        have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m; push_cast; linarith
      rw [abs_of_nonneg hpos]
      push_cast at him ⊢; nlinarith

lemma val₂_init_lt_best₂ (H : ℕ) (hH : 2 ≤ H) :
    val f₂ r₂ (π₂ (-2) (-1)) H 0 < best₂ H 0 := by
  obtain ⟨m, rfl⟩ : ∃ m, H = m + 1 := ⟨H - 1, by omega⟩
  have hm : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast (show 1 ≤ m by omega)
  have h := val₂_init_diff m 0
  nlinarith

/-- **Theorem 2 (2-Feature Counter-Myopic, Model-Free Affine-Critic Witness):**
    For EVERY `H ≥ 2`, on `S = ℝ`, `E = ℝ × ℝ` (`finrank = 2`), `f₂ s x = s + sgn x`,
    `r₂ s x = 2 s - sgn x`, `φ₂ _ s x = (s, sgn x)`:
    1. `finrank ℝ (ℝ × ℝ) = 2`, while `f₂` is surjective onto `ℝ`,
    2. the optimal policy genuinely reverses between `h = 1` (`false`) and `h = 2` (`true`),
    3. `C₂` is a model-free affine critic in `φ₂` (`C₂ (h+1) s x = w_h · φ₂ + c_h`),
    4. episode 0 (`θ̂_0 = (-2, -1)`) is strictly suboptimal by `2 (H - 1)^2`,
    5. ALL premises of `NearbyBetter.loss_bounded` + universal `near` hold! -/
theorem counter_myopic_two_feature_witness (H : ℕ) (hH : 2 ≤ H) :
    let W : ℕ → Submodule ℝ (ℝ × ℝ) := fun k => if k = 0 then ⊥ else ⊤
    let π : ℕ → ℕ → ℝ → Bool := fun k => if k = 0 then π₂ (-2) (-1) else π₂ 2 (-1)
    let C : ℕ → ℕ → ℝ → Bool → ℝ := fun k => if k = 0 then C₂ (-2) (-1) else C₂ 2 (-1)
    let s : ℕ → ℝ := fun _ => 0
    Module.finrank ℝ (ℝ × ℝ) = 2 ∧
    Function.Surjective (fun p : ℝ × Bool => f₂ p.1 p.2) ∧
    π₂ 2 (-1) 1 0 = false ∧ π₂ 2 (-1) 2 0 = true ∧
    (∀ p t, val f₂ r₂ p H t ≤ best₂ H t) ∧
    val f₂ r₂ (π 0) H (s 0) < best₂ H (s 0) ∧
    Monotone W ∧
    (∀ k, Within f₂ φ₂ (W (k + 1)) (π k) H (s k)) ∧
    (∀ k, Consistent f₂ r₂ φ₂ (W k) (C k) (π k)) ∧
    (∀ k h t x, C k h t x ≤ C k h t (π k h t)) ∧
    (∀ K, ∑ k ∈ Finset.range K, (best₂ H (s k) - val f₂ r₂ (π k) H (s k)) ≤
      (Module.finrank ℝ (ℝ × ℝ) : ℝ) * (2 * ((H : ℝ) - 1) ^ 2)) := by
  dsimp only
  let W : ℕ → Submodule ℝ (ℝ × ℝ) := fun k => if k = 0 then ⊥ else ⊤
  let π : ℕ → ℕ → ℝ → Bool := fun k => if k = 0 then π₂ (-2) (-1) else π₂ 2 (-1)
  let C : ℕ → ℕ → ℝ → Bool → ℝ := fun k => if k = 0 then C₂ (-2) (-1) else C₂ 2 (-1)
  let s : ℕ → ℝ := fun _ => 0
  have hfin : Module.finrank ℝ (ℝ × ℝ) = 2 := by
    rw [Module.finrank_prod, Module.finrank_self]
  have hmono : Monotone W := by
    intro a b hab
    by_cases ha : a = 0
    · subst ha; simp [W]
    · have hb : b ≠ 0 := by omega
      simp [W, ha, hb]
  have htop_within : ∀ p h t, Within f₂ φ₂ ⊤ p h t := by
    intro p h; induction h with
    | zero => intro _; trivial
    | succ h ih => intro t; exact ⟨trivial, ih _⟩
  have hlived : ∀ k, Within f₂ φ₂ (W (k + 1)) (π k) H (s k) := by
    intro k; simp only [W, Nat.succ_ne_zero, ↓reduceIte]; exact htop_within _ H 0
  have hcons : ∀ k, Consistent f₂ r₂ φ₂ (W k) (C k) (π k) := by
    intro k
    by_cases hk : k = 0
    · subst hk; simp only [W, C, π, ↓reduceIte]; exact C₂_consistent (-2) (-1) ⊥ (Or.inl rfl)
    · simp only [W, C, π, hk, ↓reduceIte]; exact C₂_consistent 2 (-1) ⊤ (Or.inr ⟨rfl, rfl⟩)
  have hgreedy : ∀ k h t x, C k h t x ≤ C k h t (π k h t) := by
    intro k h t x
    by_cases hk : k = 0
    · subst hk; simp only [C, π, ↓reduceIte]; exact C₂_greedy (-2) (-1) h t x
    · simp only [C, π, hk, ↓reduceIte]; exact C₂_greedy 2 (-1) h t x
  have hR0 : (0 : ℝ) ≤ 2 * ((H : ℝ) - 1) ^ 2 := by positivity
  have hR : ∀ k, best₂ H (s k) - val f₂ r₂ (π k) H (s k) ≤ 2 * ((H : ℝ) - 1) ^ 2 := by
    intro k
    by_cases hk : k = 0
    · subst hk
      obtain ⟨m, rfl⟩ : ∃ m, H = m + 1 := ⟨H - 1, by omega⟩
      simp only [π, s, ↓reduceIte, val₂_init_diff]
      push_cast; linarith
    · simp only [π, s, hk, ↓reduceIte, val₂_opt]; linarith
  have hnear : ∀ k, Within f₂ φ₂ (W k) (π k) H (s k) →
      val f₂ r₂ (π k) H (s k) < best₂ H (s k) →
      ∃ π', Within f₂ φ₂ (W k) π' H (s k) ∧ val f₂ r₂ (π k) H (s k) < val f₂ r₂ π' H (s k) := by
    intro k hw hlt
    have htop := within₂_forces_top H hH (W k) (π k) hw
    refine ⟨π₂ 2 (-1), ?_, ?_⟩
    · rw [htop]; exact htop_within _ H 0
    · rw [val₂_opt]; exact hlt
  refine ⟨hfin, ?_, ?_, ?_, fun p t => val₂_le_best₂ p H t, ?_,
    hmono, hlived, hcons, hgreedy, ?_⟩
  · intro y; exact ⟨(y - 1, true), by simp [f₂, sgn]⟩
  · norm_num [π₂]
  · norm_num [π₂]
  · simp only [↓reduceIte]; exact val₂_init_lt_best₂ H hH
  · intro K
    exact NearbyBetter.loss_bounded f₂ r₂ φ₂ W π H s hmono hlived C hcons hgreedy
      (best₂ H) hR hR0 hnear K

/-! ## Section 3: Moving-Kink Obstruction for Model-Free Linear Critics -/

/-- Kink function `s ↦ |s - k|` arising from `max_{x' ∈ ±1} (θ₁ s' + θ₂) sgn x'` at `s' = s + 1`. -/
def kink (k : ℕ) (s : ℝ) : ℝ := |s - (k : ℝ)|

private lemma kink_second_diff (k j : ℕ) :
    kink k ((j : ℝ) + 1) - 2 * kink k (j : ℝ) + kink k ((j : ℝ) - 1) =
      if k = j then 2 else 0 := by
  unfold kink
  split_ifs with h
  · subst h
    have h1 : (k : ℝ) + 1 - (k : ℝ) = 1 := by ring
    have h2 : (k : ℝ) - (k : ℝ) = 0 := by ring
    have h3 : (k : ℝ) - 1 - (k : ℝ) = -1 := by ring
    rw [h1, h2, h3]; norm_num
  · rcases lt_or_gt_of_ne h with hlt | hgt
    · have hle : (k : ℝ) + 1 ≤ (j : ℝ) := by exact_mod_cast hlt
      rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]
      ring
    · have hle : (j : ℝ) + 1 ≤ (k : ℝ) := by exact_mod_cast hgt
      rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]
      ring

/-- **Theorem 3A (Moving Kinks Are Linearly Independent):**
    For every `N : ℕ`, the `N` kink functions `s ↦ |s - k|` (`k < N`) are linearly independent
    over `ℝ`. Proof: the discrete second difference at `s = j` isolates `2 · a j`. -/
theorem moving_kinks_linearIndependent (N : ℕ) :
    LinearIndependent ℝ (fun k : Fin N => kink k.1) := by
  rw [Fintype.linearIndependent_iff]
  intro a ha j
  have heval : ∀ t : ℝ, ∑ k : Fin N, a k * kink k.1 t = 0 := fun t => by
    have h := congrFun ha t
    simpa only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] using h
  have h2 := heval ((j.1 : ℝ) + 1)
  have h1 := heval (j.1 : ℝ)
  have h0 := heval ((j.1 : ℝ) - 1)
  have hcomb : ∑ k : Fin N,
      a k * (kink k.1 ((j.1 : ℝ) + 1) - 2 * kink k.1 (j.1 : ℝ) + kink k.1 ((j.1 : ℝ) - 1)) = 0 := by
    have hexp : ∀ k : Fin N,
        a k * (kink k.1 ((j.1 : ℝ) + 1) - 2 * kink k.1 (j.1 : ℝ) + kink k.1 ((j.1 : ℝ) - 1)) =
        a k * kink k.1 ((j.1 : ℝ) + 1) - 2 * (a k * kink k.1 (j.1 : ℝ)) +
          a k * kink k.1 ((j.1 : ℝ) - 1) := fun k => by ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    linarith
  have hsimp : ∑ k : Fin N,
      a k * (kink k.1 ((j.1 : ℝ) + 1) - 2 * kink k.1 (j.1 : ℝ) + kink k.1 ((j.1 : ℝ) - 1)) =
      2 * a j := by
    have hterm : ∀ k : Fin N,
        a k * (kink k.1 ((j.1 : ℝ) + 1) - 2 * kink k.1 (j.1 : ℝ) + kink k.1 ((j.1 : ℝ) - 1)) =
        if k = j then 2 * a j else 0 := fun k => by
      rw [kink_second_diff]
      by_cases hkj : k = j
      · subst hkj; simp; ring
      · have hne : k.1 ≠ j.1 := fun h => hkj (Fin.ext h)
        simp [hkj, hne]
    simp_rw [hterm]; simp
  linarith

/-- **Theorem 3B (Dimension Lower Bound for Model-Free Affine Critics Under Moving Kinks):**
    On `r(s, x) = (θ₁ s + θ₂) sgn x`, `f(s, x) = s + sgn x` (2 reward parameters), the 1-step
    greedy value at landing `s + 1` for guess `(1, -(k + 1))` is `|s - k| = kink k s`. For ANY
    fixed baseline `b : ℝ → ℝ` (e.g., `b s = r(s, true)`) and ANY fixed finite-dimensional
    feature map `g : ℝ → E`, if an affine critic `s ↦ w_k (g s) + c_k` satisfies `Consistent`
    at `h = 2, x = true` across beliefs `k < N` — i.e., `l_k (g s) + c_k = b s + kink k s` —
    then `N ≤ finrank ℝ E + 2`. Hence no fixed finite-dimensional `E` works for all `N`. -/
theorem moving_kink_breaks_finite_model_free {E : Type*} [AddCommGroup E] [Module ℝ E]
    [FiniteDimensional ℝ E] (g : ℝ → E) (b : ℝ → ℝ) (N : ℕ)
    (hrep : ∀ k : Fin N, ∃ (l : E →ₗ[ℝ] ℝ) (c : ℝ), ∀ s : ℝ, l (g s) + c = b s + kink k.1 s) :
    N ≤ Module.finrank ℝ E + 2 := by
  cases N with
  | zero => omega
  | succ m =>
      choose L c hL using hrep
      have hli_diff : LinearIndependent ℝ (fun j : Fin m => kink (j.1 + 1) - kink 0) := by
        rw [Fintype.linearIndependent_iff]
        intro a ha
        let a' : Fin (m + 1) → ℝ := Fin.cons (-∑ j : Fin m, a j) a
        have hsum : ∑ k : Fin (m + 1), a' k • kink k.1 = 0 := by
          rw [Fin.sum_univ_succ]
          simp only [a', Fin.cons_zero, Fin.cons_succ, Fin.val_zero, Fin.val_succ, neg_smul,
            Finset.sum_smul]
          have hsub : -∑ j : Fin m, a j • kink 0 + ∑ j : Fin m, a j • kink (j.1 + 1) =
              ∑ j : Fin m, a j • (kink (j.1 + 1) - kink 0) := by
            rw [add_comm, ← sub_eq_add_neg, ← Finset.sum_sub_distrib]
            congr 1; funext j; exact (smul_sub (a j) (kink (j.1 + 1)) (kink 0)).symm
          rw [hsub, ha]
        have h0 := (Fintype.linearIndependent_iff.mp (moving_kinks_linearIndependent (m + 1))) a' hsum
        intro j
        simpa [a'] using h0 j.succ
      let D : Fin m → ((E × ℝ) →ₗ[ℝ] ℝ) := fun j =>
        (L j.succ - L 0).comp (LinearMap.fst ℝ E ℝ) +
          (c j.succ - c 0) • LinearMap.snd ℝ E ℝ
      let pull : ((E × ℝ) →ₗ[ℝ] ℝ) →ₗ[ℝ] (ℝ → ℝ) :=
        { toFun := fun u s => u (g s, 1)
          map_add' := fun _ _ => rfl
          map_smul' := fun _ _ => rfl }
      have hcomp : pull ∘ D = fun j : Fin m => kink (j.1 + 1) - kink 0 := by
        funext j s
        simp only [Function.comp_apply, pull, D, LinearMap.coe_mk, AddHom.coe_mk,
          LinearMap.add_apply, LinearMap.comp_apply, LinearMap.sub_apply, LinearMap.fst_apply,
          LinearMap.smul_apply, LinearMap.snd_apply, smul_eq_mul, mul_one, Pi.sub_apply]
        have h1 := hL j.succ s
        have h0 := hL 0 s
        simp only [Fin.val_succ, Fin.val_zero] at h1 h0
        linarith
      have hli : LinearIndependent ℝ D := by
        have hli' : LinearIndependent ℝ (pull ∘ D) := by rw [hcomp]; exact hli_diff
        exact LinearIndependent.of_comp pull hli'
      have hcard := hli.fintype_card_le_finrank
      rw [Fintype.card_fin, Subspace.dual_finrank_eq, Module.finrank_prod, Module.finrank_self]
        at hcard
      omega

end NearbyBetterExamples
end

#print axioms NearbyBetterExamples.plainest_many_turn_witness
#print axioms NearbyBetterExamples.counter_myopic_two_feature_witness
#print axioms NearbyBetterExamples.moving_kinks_linearIndependent
#print axioms NearbyBetterExamples.moving_kink_breaks_finite_model_free
