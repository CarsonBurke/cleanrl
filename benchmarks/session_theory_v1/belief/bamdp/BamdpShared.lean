import BamdpRollout
/-! Review of `BamdpRollout`: the lower bound with the right small terms and for a known prior; skills that act on each other; signs read through a test. -/
open Finset
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice

namespace Late
variable {I : Type*} [Fintype I] {m M N : ℕ} {R : List (I × Bool × Bool) → I}

/-- What rule `R` loses in world `(A, g)`. -/
noncomputable def total (m M N : ℕ) (R : List (I × Bool × Bool) → I) (w : Finset I × I) : ℕ := ∑ t ∈ range N, paid (tape m M) (fun i k ω => pay (tape m M i k ω)) R (w.1, some w.2) t
noncomputable def run (m M : ℕ) (R : List (I × Bool × Bool) → I) (w : Finset I × I) (t : ℕ) : List (I × Bool × Bool) := hist (tape m M) R (w.1, some w.2) t
/-- Practices after which skill `i` has told what it is. -/
noncomputable def tell (m M : ℕ) (w : Finset I × I) (i : I) : ℕ := if i ∈ w.1 then M + 1 else m + 1
/-- Whenever `g` has been practised long enough to be free, `i` has told what it is. -/
def First (m M N : ℕ) (R : List (I × Bool × Bool) → I) (w : Finset I × I) (i : I) : Prop := ∀ t ≤ N, M + 1 ≤ tries w.2 (run m M R w t) → tell m M w i ≤ tries i (run m M R w t)

lemma run_tries (w : Finset I × I) (i : I) (t : ℕ) : tries i (run m M R w (t + 1)) = tries i (run m M R w t) + if R (run m M R w t) = i then 1 else 0 := tries_step i t
lemma run_mono (w : Finset I × I) (i : I) : Monotone fun t => tries i (run m M R w t) := tries_mono i
lemma run_sum (w : Finset I × I) (t : ℕ) : ∑ i, tries i (run m M R w t) = t := by unfold run; rw [sum_tries, hist_length]

lemma total_ge (w : Finset I × I) : min N (M + ∑ i ∈ univ.erase w.2, if First m M N R w i then tell m M w i else 0) ≤ total m M N R w := by
  -- every practice before the free one loses
  have hone : ∀ T ≤ N, (∀ s < T, tries w.2 (run m M R w (s + 1)) ≤ M) → T ≤ total m M N R w := by
    intro T hT hs
    refine le_trans ?_ (sum_le_sum_of_subset (range_mono hT))
    refine le_trans (by simp) (sum_le_sum (f := fun _ => 1) fun t ht => ?_)
    have h1 := hs t (mem_range.1 ht)
    rw [run_tries] at h1
    have h2 : (tape m M (R (run m M R w t)) (tries (R (run m M R w t)) (run m M R w t)) (w.1, some w.2)).2 = true := by
      simp only [tape, Bool.not_eq_true', decide_eq_false_iff_not]
      rintro ⟨h4, h5⟩
      have h6 := Option.some.inj h4
      rw [ite_eq_left h6.symm] at h1
      rw [← h6] at h5
      omega
    exact (ite_eq_left h2).ge
  by_cases hex : ∃ t ≤ N, M + 1 ≤ tries w.2 (run m M R w t)
  swap
  · push Not at hex
    exact (min_le_left _ _).trans (hone N le_rfl fun s hs => by have := hex (s + 1) hs; omega)
  refine (min_le_right _ _).trans ?_
  have hf := Nat.find_spec hex
  set T := Nat.find hex
  have h1 := hone (T - 1) (by omega) fun s hs => by
    by_contra h3; exact Nat.find_min hex (show s + 1 < T by omega) ⟨by omega, by omega⟩
  have h2 : (M + 1) + ∑ i ∈ univ.erase w.2, (if First m M N R w i then tell m M w i else 0) ≤ T := by
    rw [← run_sum (m := m) (M := M) (R := R) w T, ← add_sum_erase _ _ (mem_univ w.2)]
    refine add_le_add hf.2 (sum_le_sum fun i _ => ?_)
    by_cases h : First m M N R w i
    · rw [ite_eq_left h]; exact h T hf.1 hf.2
    · rw [ite_eq_right h]; exact Nat.zero_le _
  omega

/-- The world with the parts of `g` and `i` exchanged. -/
noncomputable def flip (w : Finset I × I) (i : I) : Finset I × I := (w.1.image (Equiv.swap w.2 i), i)

lemma flip_mem (w : Finset I × I) (i j : I) : j ∈ (flip w i).1 ↔ Equiv.swap w.2 i j ∈ w.1 := by
  simp only [flip, mem_image]
  constructor
  · rintro ⟨a, ha, rfl⟩; rwa [Equiv.swap_apply_self]
  · exact fun h => ⟨_, h, Equiv.swap_apply_self _ _ _⟩

lemma flip_flip (w : Finset I × I) (i : I) : flip (flip w i) w.2 = w := by
  refine Prod.ext ?_ rfl
  ext j
  rw [flip_mem]; change Equiv.swap i w.2 j ∈ (flip w i).1 ↔ _
  rw [flip_mem, Equiv.swap_comm, Equiv.swap_apply_self]

lemma flip_tell (w : Finset I × I) (i : I) : tell m M (flip w i) w.2 = tell m M w i := by
  unfold tell; simp only [flip_mem, Equiv.swap_apply_left]

/-- In one of the two worlds the other skill is practised in vain first. -/
lemma first_or (hmM : m ≤ M) (w : Finset I × I) (hg : w.2 ∈ w.1) {i : I} : First m M N R w i ∨ First m M N R (flip w i) w.2 := by
  by_contra hc
  rw [not_or] at hc
  obtain ⟨h1, h2⟩ := hc
  simp only [First, not_forall, not_le] at h1 h2
  obtain ⟨t, -, ht1, ht2⟩ := h1
  obtain ⟨t', -, ht1', ht2'⟩ := h2
  rw [flip_tell] at ht2'
  change M + 1 ≤ tries i _ at ht1'
  set θ := tell m M w i with hθ
  have hθM : θ ≤ M + 1 := by rw [hθ]; unfold tell; split_ifs <;> omega
  -- the two runs look the same until one of the two has told
  have same : ∀ u, (∀ s < u, tries w.2 (run m M R w (s + 1)) < θ ∧ tries i (run m M R w (s + 1)) < θ) → run m M R w u = run m M R (flip w i) u := fun u hu =>
    same_run fun s hs => by
      obtain ⟨a, b⟩ := hu s hs
      rw [run_tries] at a b
      change tape m M (R (run m M R w s)) (tries (R (run m M R w s)) (run m M R w s)) _ = tape m M (R (run m M R w s)) (tries (R (run m M R w s)) (run m M R w s)) _
      set H := run m M R w s
      set j := R H with hj
      simp only [tape, Prod.mk.injEq, Bool.not_inj_iff, decide_eq_decide]
      by_cases h3 : j = w.2
      · rw [ite_eq_left h3, ← h3] at a
        constructor
        · rw [flip_mem, h3, Equiv.swap_apply_left, ← h3]
          by_cases h4 : i ∈ w.1
          · simp [h4, h3, hg]
          · have : θ = m + 1 := by rw [hθ]; exact ite_eq_right h4
            constructor <;> rintro ⟨-, h⟩ <;> omega
        · constructor <;> rintro ⟨-, h⟩ <;> omega
      · by_cases h4 : j = i
        · rw [ite_eq_left h4, ← h4] at b
          constructor
          · rw [flip_mem, h4, Equiv.swap_apply_right, ← h4]
            by_cases h5 : i ∈ w.1
            · simp [h5, h4, hg]
            · have : θ = m + 1 := by rw [hθ]; exact ite_eq_right h5
              constructor <;> rintro ⟨-, h⟩ <;> omega
          · constructor <;> rintro ⟨-, h⟩ <;> omega
        · constructor
          · rw [flip_mem, Equiv.swap_apply_of_ne_of_ne h3 h4]
          · constructor
            · rintro ⟨h, -⟩; exact absurd (Option.some.inj h).symm h3
            · rintro ⟨h, -⟩; exact absurd (Option.some.inj h).symm h4
  have hex : ∃ u, θ ≤ tries w.2 (run m M R w u) ∨ θ ≤ tries i (run m M R w u) := ⟨t, Or.inl (hθM.trans ht1)⟩
  set u := Nat.find hex with hu
  have hlt : ∀ s < u, tries w.2 (run m M R w s) < θ ∧ tries i (run m M R w s) < θ := fun s hs => by have := Nat.find_min hex hs; omega
  have hθ0 : 0 < θ := by rw [hθ]; unfold tell; split_ifs <;> omega
  have hu0 : u ≠ 0 := fun h => by
    have := Nat.find_spec hex
    rw [← hu, h] at this
    simp only [run, hist, tries] at this; omega
  obtain ⟨v, hv⟩ : ∃ v, u = v + 1 := ⟨u - 1, by omega⟩
  have e := same v fun s hs => hlt (s + 1) (by omega)
  have e2 : ∀ j, tries j (run m M R w u) = tries j (run m M R (flip w i) u) := fun j => by rw [hv, run_tries, run_tries, e]
  have hut : u ≤ t := Nat.find_min' hex (Or.inl (hθM.trans ht1))
  have hgu : θ ≤ tries w.2 (run m M R w u) := (Nat.find_spec hex).resolve_right fun h => absurd (h.trans (run_mono w i hut)) (not_le.2 ht2)
  have hiu : tries i (run m M R w u) < θ := (run_mono w i hut).trans_lt ht2
  rcases le_total u t' with h | h
  · exact absurd ((e2 w.2 ▸ hgu).trans (run_mono (flip w i) w.2 h)) (not_le.2 ht2')
  · have := run_mono (m := m) (M := M) (R := R) (flip w i) i h
    simp only at this
    rw [← e2] at this; omega

/-- The worlds with `F` skills that show the sign, one of which pays. -/
noncomputable def worlds (I : Type*) [Fintype I] (F : ℕ) : Finset (Finset I × I) := univ.filter fun w => w.1.card = F ∧ w.2 ∈ w.1

/-- **A known prior does not save the rule.** All worlds of `signals_needed` with the same `m`, `M`, `F` equally likely, and the rule may know this: its mean loss is still at least half of
`min N ((K - F) (m + 1) + F (M + 1) - 1)`. So this also bounds the Bayes agent, and rules with lots. -/
theorem signals_prior (hmM : m ≤ M) {F : ℕ} (N : ℕ) (R : List (I × Bool × Bool) → I) :
    (worlds I F).card * min (N : ℝ) (((Fintype.card I : ℝ) - F) * (m + 1) + F * (M + 1) - 1) ≤ 2 * ∑ w ∈ worlds I F, (total m M N R w : ℝ) := by
  set Q : ℝ := ((Fintype.card I : ℝ) - F) * (m + 1) + (F - 1) * (M + 1) with hQ
  let x : Finset I × I → ℝ := fun w => ∑ i ∈ univ.erase w.2, if First m M N R w i then (tell m M w i : ℝ) else 0
  have full : ∀ w ∈ worlds I F, ∑ i ∈ univ.erase w.2, (tell m M w i : ℝ) = Q := fun w hw => by
    obtain ⟨-, h1, h2⟩ := mem_filter.1 hw
    have h3 : ∑ i, (tell m M w i : ℝ) = Fintype.card I * (m + 1) + F * ((M : ℝ) - m) := by
      have : ∀ i, (tell m M w i : ℝ) = (m + 1) + if i ∈ w.1 then (M : ℝ) - m else 0 := fun i => by unfold tell; split_ifs <;> push_cast <;> ring
      rw [sum_congr rfl fun i _ => this i, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← sum_filter, sum_const, nsmul_eq_mul, filter_mem_eq_inter, univ_inter, h1]
    have h4 := add_sum_erase univ (fun i => (tell m M w i : ℝ)) (mem_univ w.2)
    have h5 : (tell m M w w.2 : ℝ) = M + 1 := by unfold tell; rw [ite_eq_left h2]; push_cast; ring
    rw [h3] at h4; simp only [h5] at h4; rw [hQ]; linarith
  have xle : ∀ w ∈ worlds I F, x w ≤ Q := fun w hw => by
    rw [← full w hw]; exact sum_le_sum fun i _ => by split_ifs; exacts [le_rfl, Nat.cast_nonneg _]
  have x0 : ∀ w, 0 ≤ x w := fun w => sum_nonneg fun i _ => by split_ifs; exacts [Nat.cast_nonneg _, le_rfl]
  -- pair each world and wasted skill with the exchanged ones
  have pair : (worlds I F).card * Q ≤ 2 * ∑ w ∈ worlds I F, x w := by
    let P := (worlds I F).sigma fun w => univ.erase w.2
    let f : (Σ _ : Finset I × I, I) → ℝ := fun p => if First m M N R p.1 p.2 then (tell m M p.1 p.2 : ℝ) else 0
    let φ : (Σ _ : Finset I × I, I) → Σ _ : Finset I × I, I := fun p => ⟨flip p.1 p.2, p.1.2⟩
    have hφ : ∀ p ∈ P, φ p ∈ P := fun p hp => by
      obtain ⟨h1, h2⟩ := mem_sigma.1 hp
      obtain ⟨-, h3, h4⟩ := mem_filter.1 h1
      refine mem_sigma.2 ⟨mem_filter.2 ⟨mem_univ _, ?_, ?_⟩, mem_erase.2 ⟨(ne_of_mem_erase h2).symm, mem_univ _⟩⟩
      · change (p.1.1.image _).card = F; rw [card_image_of_injective _ (Equiv.injective _), h3]
      · rw [flip_mem]; change Equiv.swap p.1.2 p.2 p.2 ∈ _; rwa [Equiv.swap_apply_right]
    have hφφ : ∀ p, φ (φ p) = p := fun p => by obtain ⟨w, i⟩ := p; simp only [φ, flip_flip]; rfl
    have h1 : ∑ p ∈ P, f (φ p) = ∑ p ∈ P, f p := sum_nbij' φ φ hφ hφ (fun p _ => hφφ p) (fun p _ => hφφ p) fun p _ => rfl
    have h2 : ∑ p ∈ P, f p = ∑ w ∈ worlds I F, x w := sum_sigma _ _ _
    have h3 : ∑ p ∈ P, (tell m M p.1 p.2 : ℝ) = (worlds I F).card * Q := by
      rw [show ∑ p ∈ P, (tell m M p.1 p.2 : ℝ) = ∑ w ∈ worlds I F, ∑ i ∈ univ.erase w.2, (tell m M w i : ℝ) from sum_sigma _ _ _, sum_congr rfl full, sum_const, nsmul_eq_mul]
    have h4 : ∑ p ∈ P, (tell m M p.1 p.2 : ℝ) ≤ ∑ p ∈ P, (f p + f (φ p)) := sum_le_sum fun p hp => by
      have hg : p.1.2 ∈ p.1.1 := (mem_filter.1 (mem_sigma.1 hp).1).2.2
      have e : f (φ p) = if First m M N R (flip p.1 p.2) p.1.2 then (tell m M p.1 p.2 : ℝ) else 0 := by simp only [f, φ, flip_tell]
      have h0 : (0 : ℝ) ≤ tell m M p.1 p.2 := Nat.cast_nonneg _
      rw [e]; simp only [f]
      rcases first_or (N := N) (R := R) hmM p.1 hg (i := p.2) with h | h
      · rw [ite_eq_left h]; split_ifs <;> linarith
      · rw [ite_eq_left h]; split_ifs <;> linarith
    rw [sum_add_distrib, h1, h2, h3] at h4; linarith
  have low : ∀ w, min (N : ℝ) (M + x w) ≤ total m M N R w := fun w => by
    have h := total_ge (m := m) (M := M) (N := N) (R := R) w
    have e : (M : ℝ) + x w = ((M + ∑ i ∈ univ.erase w.2, if First m M N R w i then tell m M w i else 0 : ℕ) : ℝ) := by
      push_cast; simp only [x]
    rw [e, ← Nat.cast_min]; exact_mod_cast h
  have hM0 : (0 : ℝ) ≤ M := Nat.cast_nonneg _
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  have hLB : ((Fintype.card I : ℝ) - F) * (m + 1) + F * (M + 1) - 1 = M + Q := by rw [hQ]; ring
  rw [hLB]
  rcases le_or_gt (M + Q) N with h | h
  · rw [min_eq_right h]
    have h1 : ∑ w ∈ worlds I F, (M + x w) ≤ ∑ w ∈ worlds I F, (total m M N R w : ℝ) := sum_le_sum fun w hw => by
      have := low w; rwa [min_eq_right (by linarith [xle w hw])] at this
    rw [sum_add_distrib, sum_const, nsmul_eq_mul] at h1
    have h2 : 0 ≤ ((worlds I F).card : ℝ) * M := by positivity
    linarith
  · rw [min_eq_left h.le]
    have hpos : 0 < M + Q := lt_of_le_of_lt hN0 h
    have h1 : ∀ w ∈ worlds I F, (N / (M + Q)) * (M + x w) ≤ total m M N R w := fun w hw => by
      refine le_trans (le_min ?_ ?_) (low w)
      · rw [div_mul_eq_mul_div, div_le_iff₀ hpos]; exact mul_le_mul_of_nonneg_left (by linarith [xle w hw]) hN0
      · exact mul_le_of_le_one_left (by linarith [x0 w]) ((div_le_one hpos).2 h.le)
    have h2 := sum_le_sum h1
    rw [← mul_sum, sum_add_distrib, sum_const, nsmul_eq_mul] at h2
    have h3 : (worlds I F).card * (M + Q) ≤ 2 * ((worlds I F).card * M + ∑ w ∈ worlds I F, x w) := by
      have : 0 ≤ ((worlds I F).card : ℝ) * M := by positivity
      linarith
    have h4 := mul_le_mul_of_nonneg_left h3 (div_nonneg hN0 hpos.le)
    have h5 : (N : ℝ) / (M + Q) * ((worlds I F).card * (M + Q)) = (worlds I F).card * N := by field_simp
    linarith
end Late

/-! ### Skills that act on each other -/
namespace Coupled
variable {I : Type*}

/-- A world in which the loss of a practice may depend on everything done before. -/
def run (w : List (I × ℝ≥0∞) → I → ℝ≥0∞) (σ : List (I × ℝ≥0∞) → I) : ℕ → List (I × ℝ≥0∞)
  | 0 => []
  | t + 1 => (σ (run w σ t), w (run w σ t) (σ (run w σ t))) :: run w σ t

noncomputable def spent (i : I) : List (I × ℝ≥0∞) → ℝ≥0∞
  | [] => 0
  | e :: H => spent i H + if e.1 = i then e.2 else 0

variable [Fintype I] {w : List (I × ℝ≥0∞) → I → ℝ≥0∞} {σ R : List (I × ℝ≥0∞) → I}

lemma run_length (t : ℕ) : (run w σ t).length = t := by induction t with | zero => rfl | succ t ih => simp [run, ih]

/-- **`least_lost` with skills that act on each other.** If after `n` practices of skill `i`, whatever else was practised, the loss with it lies between `l i n` and `ρ l i n + d`, the rule loses at most
`K (ρ (loss of any agent) + d + b)`. On a tape `ρ = 1` and `d = 0`. -/
theorem least_lost (hR : ∀ H j, spent (R H) H ≤ spent j H) {l : I → ℕ → ℝ≥0∞} (hl : ∀ i, Monotone (l i)) {ρ d b : ℝ≥0∞} (hb : ∀ H i, w H i ≤ b) (N : ℕ)
    (low : ∀ i, l i (tries i (run w σ N)) ≤ spent i (run w σ N)) (high : ∀ i, ∀ t < N, spent i (run w R t) ≤ ρ * l i (tries i (run w R t)) + d) :
    ∑ i, spent i (run w R N) ≤ Fintype.card I * (ρ * ∑ i, spent i (run w σ N) + d + b) := by
  have h : ∀ t ≤ N, ∀ j, spent j (run w R t) ≤ ρ * ∑ i, spent i (run w σ N) + d + b := fun t => by
    induction t with
    | zero => intro _ j; simp [run, spent]
    | succ t ih =>
      intro ht j
      by_cases hj : R (run w R t) = j
      · obtain ⟨i, -, hi⟩ : ∃ i ∈ univ, tries i (run w R t) < tries i (run w σ N) := exists_lt_of_sum_lt (by rw [sum_tries, sum_tries, run_length, run_length]; exact ht)
        simp only [run, spent]; rw [ite_eq_left hj]
        refine add_le_add ?_ (hb _ _)
        calc spent j (run w R t) ≤ spent i (run w R t) := by rw [← hj]; exact hR _ i
          _ ≤ ρ * l i (tries i (run w R t)) + d := high i t ht
          _ ≤ ρ * ∑ i, spent i (run w σ N) + d := by
            gcongr
            exact ((hl i hi.le).trans (low i)).trans (single_le_sum (f := fun i => spent i (run w σ N)) (fun _ _ => zero_le) (mem_univ i))
      · simp only [run, spent]; rw [ite_eq_right hj, add_zero]; exact ih (by omega) j
  refine (sum_le_sum fun j _ => h N le_rfl j).trans (le_of_eq ?_)
  rw [sum_const, card_univ, nsmul_eq_mul]

/-- World `g`: the first practice loses 1. After that `g` is free as long as nothing else was ever practised; everything else always loses 1. -/
noncomputable def spoil (g : Bool) (H : List (Bool × ℝ≥0∞)) (i : Bool) : ℝ≥0∞ := if i = g ∧ H ≠ [] ∧ ∀ e ∈ H, e.1 = g then 0 else 1

/-- **Without any limit on how skills act on each other no rule has a factor below `N`**: in one of two worlds it loses all `N` episodes, where staying with one skill loses 1. -/
theorem no_factor (R : List (Bool × ℝ≥0∞) → Bool) (N : ℕ) : ∃ g, ∑ i, spent i (run (spoil g) R N) = N ∧ ∑ i, spent i (run (spoil g) (fun _ => g) N) ≤ 1 := by
  have split : ∀ (w : List (Bool × ℝ≥0∞) → Bool → ℝ≥0∞) (τ : List (Bool × ℝ≥0∞) → Bool) t, ∑ i, spent i (run w τ (t + 1)) = ∑ i, spent i (run w τ t) + w (run w τ t) (τ (run w τ t)) := fun w τ t => by
    simp only [run, spent, sum_add_distrib, sum_ite_eq, mem_univ, ite_true]
  refine ⟨!R [], ?_, ?_⟩
  · have bad : ∀ t, ∃ H, run (spoil (!R [])) R (t + 1) = H ++ [(R [], 1)] := fun t => by
      induction t with
      | zero => exact ⟨[], by simp [run, spoil]⟩
      | succ t ih => obtain ⟨H, hH⟩ := ih; exact ⟨_ :: H, by rw [run, hH]; rfl⟩
    induction N with
    | zero => simp [run, spent]
    | succ t ih =>
      rw [split, ih, spoil, ite_eq_right]
      · push_cast; rfl
      · rintro ⟨-, h1, h2⟩
        cases t with
        | zero => exact h1 rfl
        | succ t => obtain ⟨H, hH⟩ := bad t; have := h2 (R [], 1) (by rw [hH]; simp); simp at this
  · have all : ∀ t, ∀ e ∈ run (spoil (!R [])) (fun _ => !R []) t, e.1 = !R [] := fun t => by
      induction t with
      | zero => simp [run]
      | succ t ih => intro e he; rcases List.mem_cons.1 he with rfl | he; exacts [rfl, ih e he]
    induction N with
    | zero => simp [run, spent]
    | succ t ih =>
      cases t with
      | zero => rw [split]; simp [run, spent, spoil]
      | succ t =>
        rw [split, spoil, ite_eq_left ⟨rfl, by simp [run], all _⟩, add_zero]; exact ih
end Coupled

/-! ### A sign read through a test -/
namespace Shares
variable {Ω I O : Type*} [Fintype I] {ℓ : O → ℝ≥0∞} {y : I → ℕ → Ω → O} {ω : Ω}

/-- What a practice shows, with the verdict of a test on all that the skill has shown so far. -/
noncomputable def tested (test : List O → Prop) (y : I → ℕ → Ω → O) (i : I) (k : ℕ) (ω : Ω) : O × Prop := (y i k ω, test ((List.range (k + 1)).map fun j => y i j ω))

lemma tested_hist (test : List O → Prop) (σ : List (I × O) → I) (t : ℕ) :
    (hist (tested test y) (fun H => σ (H.map fun e => (e.1, e.2.1))) ω t).map (fun e => (e.1, e.2.1)) = hist y σ ω t ∧
      ∀ i, tries i (hist (tested test y) (fun H => σ (H.map fun e => (e.1, e.2.1))) ω t) = tries i (hist y σ ω t) := by
  induction t with
  | zero => exact ⟨rfl, fun _ => rfl⟩
  | succ t ih =>
    refine ⟨?_, fun i => ?_⟩
    · simp only [hist, List.map_cons, tested]; rw [ih.1, ih.2]
    · rw [tries_step, tries_step, ih.2, ih.1]

/-- **Noisy signs.** `signals` for any test on a skill's own record in place of a single sign: `m` is then the loss up to the verdict, `F` the number of skills on which the test ever says yes. -/
theorem signals_test (test : List O → Prop) {R : List (I × (O × Prop)) → I} (hR : TwoPiles (fun o : O × Prop => ℓ o.1) (fun o => o.2) R) {b m : ℝ≥0∞} (hb : ∀ i k, ℓ (y i k ω) ≤ b)
    (σ : List (I × O) → I) (N : ℕ)
    (hm : ∀ i k, k ≤ tries i (hist y σ ω N) → (∀ k' < k, ¬ test ((List.range (k' + 1)).map fun j => y i j ω)) → ∑ k' ∈ range k, ℓ (y i k' ω) ≤ m) :
    ∑ t ∈ range N, paid (tested test y) (fun i k ω => ℓ (y i k ω)) R ω t ≤
      2 * Fintype.card I * (m + b) + 2 * (univ.filter fun i => ∃ k < N, test ((List.range (k + 1)).map fun j => y i j ω)).card * (∑ t ∈ range N, paid y (fun i k ω => ℓ (y i k ω)) σ ω t + b) + 3 * b := by
  have h := signals (y := tested test y) (ω := ω) hR (b := b) (m := m) hb (fun H => σ (H.map fun e => (e.1, e.2.1))) N fun i k hk => hm i k (by rwa [(tested_hist test σ N).2] at hk)
  have e : ∀ t, paid (tested test y) (fun i k ω => ℓ (tested test y i k ω).1) (fun H => σ (H.map fun e => (e.1, e.2.1))) ω t = paid y (fun i k ω => ℓ (y i k ω)) σ ω t := fun t => by
    simp only [paid, tested]; rw [(tested_hist test σ t).1, (tested_hist test σ t).2]
  rw [sum_congr rfl fun t _ => e t] at h
  exact h
end Shares
end Practice
end Bamdp
#print axioms Bamdp.Practice.Late.signals_prior
#print axioms Bamdp.Practice.Late.first_or
#print axioms Bamdp.Practice.Coupled.least_lost
#print axioms Bamdp.Practice.Coupled.no_factor
#print axioms Bamdp.Practice.Shares.signals_test
