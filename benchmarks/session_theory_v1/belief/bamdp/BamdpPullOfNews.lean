import BamdpOneCommand

/-!
# A look is worth how hard its news pulls on the course held

Any unknown body, moves that bend or not. `F ω u` is what the whole course of commands `u` brings in body `ω`, and `g ω u` its slope in
the commands. The agent holds a course, issues its next command, sees the landing, and moves the commands still to come (`s t`).
`G t i = E[g (U t) i | what is seen by then]` is the pull: **the slope of the return by the belief as it now is**.

* `one_look`: moving the course by `h` brings at least `Σ (G² / (2 L) - L/2 (h - G/L)²)`, where `L` is how sharply the return may bend.
* `over_life`: so over a life `E F (U n) ≥ E F (U 0) + Σ_t Σ_{i still to come} E G² / (2 L) - what is leaned from the pull`.
  Following the pull is enough: no best course need be found, no critic, no list, no drawn worlds, and `F` may have many hills.
* `pull_is_news`: `E G²` is what the pull was before the landing and the mean square of what the landing changed in it. On a hilltop by the old
  belief the first is nought, so all that is won is news. A look is worth what it changes in the belief's slope at the course held.

Lived: `x' = w1 sin x + w2 a`, both unknown, three turns, first command .3 / .8 / 1.2: held .656 / .392 / .019, floor .702 / .449 / .070,
lived .740 / .495 / .112 (± .003, `L = 8.8`).

With `F` a square of steepness one this is the account of `BamdpOneCommand`, to the letter. The general accounts that led here are Astra's.

Limits. A floor on what is won over the course begun with; it says nothing of how far the best is, and a course on a hilltop that nothing seen
pulls on stays there. The size of a lean that looks for news isn't given, only its cost, `L/2` its square, and what it wins, the pull it
makes later. `L` must hold for whole courses: in a body that is chaotic or hits the ground it is very large or there is none.
`G` is the belief's mean of a slope through the moves, not the slope at the mean weights; how to have it cheaply is open.
-/

namespace BamdpPullOfNews

open MeasureTheory Finset BamdpOneCommand

variable {Ω ι : Type*} [m0 : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
  {F : Ω → (ι → ℝ) → ℝ} {g : Ω → (ι → ℝ) → ι → ℝ} {L : ℝ}

variable [Fintype ι]

variable (F g L) in
/-- The return never falls below its slope by more than `L/2` times the square of the move. -/
def Bends : Prop := ∀ ω u h, F ω u + ∑ i, (g ω u i * h i - L / 2 * h i ^ 2) ≤ F ω (u + h)

/-- **What one landing wins.** `𝓕` is what is seen with it, `u` the course held, `u'` the course after, `s` the commands still to come. -/
theorem one_look (hB : Bends F g L) (hL : 0 < L) {𝓕 : MeasurableSpace Ω} (h𝓕 : 𝓕 ≤ m0) {u u' : Ω → ι → ℝ} (s : Finset ι)
    (keep : ∀ ω, ∀ i ∉ s, u' ω i = u ω i) (heed : ∀ i, StronglyMeasurable[𝓕] fun ω => u' ω i - u ω i)
    (h2 : ∀ i, MemLp (fun ω => u' ω i - u ω i) 2 μ) (g2 : ∀ i, MemLp (fun ω => g ω (u ω) i) 2 μ)
    (i0 : Integrable (fun ω => F ω (u ω)) μ) (i1 : Integrable (fun ω => F ω (u' ω)) μ) :
    ∫ ω, F ω (u ω) ∂μ + ∑ i ∈ s, ((∫ ω, (μ[fun ω => g ω (u ω) i | 𝓕]) ω ^ 2 ∂μ) / (2 * L)
        - L / 2 * ∫ ω, (u' ω i - u ω i - (μ[fun ω => g ω (u ω) i | 𝓕]) ω / L) ^ 2 ∂μ)
      ≤ ∫ ω, F ω (u' ω) ∂μ := by
  have ii : ∀ i, Integrable (fun ω => g ω (u ω) i * (u' ω i - u ω i) - L / 2 * (u' ω i - u ω i) ^ 2) μ := fun i =>
    ((g2 i).integrable_mul (h2 i)).sub ((h2 i).integrable_sq.const_mul _)
  have turn : ∀ i, ∫ ω, (g ω (u ω) i * (u' ω i - u ω i) - L / 2 * (u' ω i - u ω i) ^ 2) ∂μ
      = (∫ ω, (μ[fun ω => g ω (u ω) i | 𝓕]) ω ^ 2 ∂μ) / (2 * L)
        - L / 2 * ∫ ω, (u' ω i - u ω i - (μ[fun ω => g ω (u ω) i | 𝓕]) ω / L) ^ 2 ∂μ := fun i => by
    have a := account (m0 := m0) h𝓕 (g2 i) ((h2 i).const_mul L) ((heed i).const_mul L)
    have e1 : ∀ ω, g ω (u ω) i * (u' ω i - u ω i) - L / 2 * (u' ω i - u ω i) ^ 2
        = L⁻¹ * (g ω (u ω) i * (L * (u' ω i - u ω i)) - (L * (u' ω i - u ω i)) ^ 2 / 2) := fun ω => by field_simp
    have e2 : ∀ ω, (L * (u' ω i - u ω i) - (μ[fun ω => g ω (u ω) i | 𝓕]) ω) ^ 2
        = L ^ 2 * (u' ω i - u ω i - (μ[fun ω => g ω (u ω) i | 𝓕]) ω / L) ^ 2 := fun ω => by field_simp
    simp only [e2, integral_const_mul] at a
    simp only [e1, integral_const_mul]
    rw [a]; field_simp
  have out : ∀ i ∉ s, ∫ ω, (g ω (u ω) i * (u' ω i - u ω i) - L / 2 * (u' ω i - u ω i) ^ 2) ∂μ = 0 := fun i hi => by
    simp [fun ω => keep ω i hi]
  rw [← sum_congr rfl fun i _ => turn i, sum_subset (subset_univ s) fun i _ hi => out i hi,
    ← integral_finsetSum _ fun i _ => ii i, ← integral_add i0 (integrable_finsetSum _ fun i _ => ii i)]
  refine integral_mono (i0.add (integrable_finsetSum _ fun i _ => ii i)) i1 fun ω => ?_
  have := hB ω (u ω) (u' ω - u ω)
  rwa [add_sub_cancel] at this

/-- **What a life of looks wins.** `U t` is the course held once `t` landings are seen, `𝓕 t` what is seen by then. -/
theorem over_life (hB : Bends F g L) (hL : 0 < L) {𝓕 : ℕ → MeasurableSpace Ω} (h𝓕 : ∀ t, 𝓕 t ≤ m0) {U : ℕ → Ω → ι → ℝ}
    (s : ℕ → Finset ι) (keep : ∀ t ω, ∀ i ∉ s t, U (t + 1) ω i = U t ω i)
    (heed : ∀ t i, StronglyMeasurable[𝓕 (t + 1)] fun ω => U (t + 1) ω i - U t ω i)
    (h2 : ∀ t i, MemLp (fun ω => U (t + 1) ω i - U t ω i) 2 μ) (g2 : ∀ t i, MemLp (fun ω => g ω (U t ω) i) 2 μ)
    (i0 : ∀ t, Integrable (fun ω => F ω (U t ω)) μ) (n : ℕ) :
    ∫ ω, F ω (U 0 ω) ∂μ + ∑ t ∈ range n, ∑ i ∈ s t,
        ((∫ ω, (μ[fun ω => g ω (U t ω) i | 𝓕 (t + 1)]) ω ^ 2 ∂μ) / (2 * L)
          - L / 2 * ∫ ω, (U (t + 1) ω i - U t ω i - (μ[fun ω => g ω (U t ω) i | 𝓕 (t + 1)]) ω / L) ^ 2 ∂μ)
      ≤ ∫ ω, F ω (U n ω) ∂μ := by
  induction n with
  | zero => simp
  | succ n ih =>
    have := one_look hB hL (h𝓕 (n + 1)) (s n) (keep n) (heed n) (h2 n) (g2 n) (i0 n) (i0 (n + 1))
    rw [sum_range_succ]
    linarith

omit [Fintype ι] in
/-- **The pull after a landing is the pull before it and what the landing changed.** -/
theorem pull_is_news {𝓕 : ℕ → MeasurableSpace Ω} (h𝓕 : ∀ t, 𝓕 t ≤ m0) (mono : ∀ t, 𝓕 t ≤ 𝓕 (t + 1)) {U : ℕ → Ω → ι → ℝ} (t : ℕ)
    (i : ι) (g2 : MemLp (fun ω => g ω (U t ω) i) 2 μ) :
    ∫ ω, (μ[fun ω => g ω (U t ω) i | 𝓕 (t + 1)]) ω ^ 2 ∂μ
      = ∫ ω, (μ[fun ω => g ω (U t ω) i | 𝓕 t]) ω ^ 2 ∂μ
        + ∫ ω, ((μ[fun ω => g ω (U t ω) i | 𝓕 (t + 1)]) ω - (μ[fun ω => g ω (U t ω) i | 𝓕 t]) ω) ^ 2 ∂μ :=
  news (m0 := m0) (mono t) (h𝓕 _) g2

end BamdpPullOfNews

#print axioms BamdpPullOfNews.one_look
#print axioms BamdpPullOfNews.over_life
#print axioms BamdpPullOfNews.pull_is_news
