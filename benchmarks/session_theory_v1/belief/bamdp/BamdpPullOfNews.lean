import BamdpOneCommand

/-!
# News pulls on the agent's own weights, and sets how far they go

A body not known, whose moves may bend and may have chance in them (`ω` is the body and its chance). The agent acts by what it sees and its
own weights `u`. `F t ω u` is what the whole life brings if the turns before `t` went as they did and from turn `t` on it acts by `u`. At each turn
it acts, sees the landing, and moves its weights by `h`. In body `ω` the return has slope `q` there and bends down by at most `K`, weight by weight.
What is seen gives the belief's means of both: the pull `G = E[q | seen]` and the sharpness `Λ = E[K | seen]`.

* `one_look`: the move brings at least `Σ E[G h - Λ h² / 2]`. So the best sure move is `G / Λ`: **how far to go comes from the belief as the way does**.
* `whole_step`: that move brings `Σ E[G² / Λ] / 2`. `short_step`: a move cut short, as by bounds on the weights, brings at least half
  of `Σ E[G h]`, and never loses.
* `over_life`: a life of such moves brings all their gains over what the weights at birth would.
* `step_news`: `E[G'² / Λ']` after a landing is `E[G² / Λ]` before it and `E[Λ' (G' / Λ' - G / Λ)²]`: **a landing adds the square of the change
  in the wanted step**, weighed by sharpness. That is the shape found in linear bodies, where it was the change in the wanted act.

With `K = 1` for every body this is the account of `BamdpOneCommand`. That weights and not a list of commands are moved is the user's point; the
accounts that led here are Astra's; that the belief's MEAN sharpness is enough is the reviewer's, and mends Astra's body where the mean of the
wanted acts fails: `H (w a - a² / 2)`, `H = 1 + (w - 1)²`: `Λ = 3`, `G = -2`, the step -2/3 is best.

Lived (reviewer), for a list of commands, `x' = w1 sin x + w2 a`, Gaussian weights, three turns: the greatest `K` met was 205, its mean 2.4;
held .633 / .374 / .265, floor .836 / .608 / .509, lived .888 / .663 / .622 (± .003). Not lived with weights that act by what is seen.

Limits. It never loses, in the mean, against the weights at birth; it says nothing of how far the best is. Most of what is won may be climbing that needed no
news: `G² / Λ` before a landing is there whether or not it is seen, and what a short step leaves is counted again next turn. `F t` holds the
weights from `t` on though they will go on learning: if the acts don't read a memory that writes itself, the worth of looking on purpose is not in the
pull. `BamdpMemoryInside` puts it there.
`K` must hold along the move that `Λ` sets: fix a box round the weights before the landing, take `K` over it
and cut the move to it. `K` is a bound weight by weight, so it must hold what weights moved together do to each other, and with many weights that is dear.
Bodies must have a `K` with a mean: hitting the ground may leave none. `seen` may be any news at all here; that it is what the
agent's own landings tell, and the weights at birth the same in all bodies, is for who uses it. Having `G` and `Λ` cheaply is open.
-/

namespace BamdpPullOfNews

open MeasureTheory Finset

variable {Ω ι : Type*} [m0 : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] [Fintype ι]

/-- What goes by what is seen meets only the belief's mean. -/
lemma meets {𝓕 : MeasurableSpace Ω} (h𝓕 : 𝓕 ≤ m0) {q r : Ω → ℝ} (hr : StronglyMeasurable[𝓕] r) (iq : Integrable q μ)
    (iqr : Integrable (fun ω => q ω * r ω) μ) :
    Integrable (fun ω => (μ[q | 𝓕]) ω * r ω) μ ∧ ∫ ω, q ω * r ω ∂μ = ∫ ω, (μ[q | 𝓕]) ω * r ω ∂μ := by
  have e : μ[q * r | 𝓕] =ᵐ[μ] μ[q | 𝓕] * r := condExp_mul_of_stronglyMeasurable_right hr iqr iq
  refine ⟨(integrable_condExp (f := q * r) (m := 𝓕)).congr e, ?_⟩
  have := integral_condExp (μ := μ) h𝓕 (f := q * r)
  rw [show ∫ ω, q ω * r ω ∂μ = ∫ ω, (q * r) ω ∂μ from rfl, ← this]
  exact integral_congr_ae e

/-- **What a move of the weights brings**, `A` before it and `B` after. Only the belief's mean slope and mean sharpness count. -/
theorem one_look {𝓕 : MeasurableSpace Ω} (h𝓕 : 𝓕 ≤ m0) {A B : Ω → ℝ} {q K h : Ω → ι → ℝ}
    (bend : ∀ ω, A ω + ∑ i, (q ω i * h ω i - K ω i * h ω i ^ 2 / 2) ≤ B ω)
    (heed : ∀ i, StronglyMeasurable[𝓕] fun ω => h ω i) (iA : Integrable A μ) (iB : Integrable B μ)
    (iq : ∀ i, Integrable (fun ω => q ω i) μ) (iK : ∀ i, Integrable (fun ω => K ω i) μ)
    (iqh : ∀ i, Integrable (fun ω => q ω i * h ω i) μ) (iKh : ∀ i, Integrable (fun ω => K ω i * h ω i ^ 2) μ) :
    ∫ ω, A ω ∂μ + ∑ i, ∫ ω, ((μ[fun ω => q ω i | 𝓕]) ω * h ω i - (μ[fun ω => K ω i | 𝓕]) ω * h ω i ^ 2 / 2) ∂μ
      ≤ ∫ ω, B ω ∂μ := by
  have e : ∀ i, ∫ ω, ((μ[fun ω => q ω i | 𝓕]) ω * h ω i - (μ[fun ω => K ω i | 𝓕]) ω * h ω i ^ 2 / 2) ∂μ
      = ∫ ω, (q ω i * h ω i - K ω i * h ω i ^ 2 / 2) ∂μ := fun i => by
    obtain ⟨i1, e1⟩ := meets (m0 := m0) h𝓕 (heed i) (iq i) (iqh i)
    obtain ⟨i2, e2⟩ := meets (m0 := m0) h𝓕 ((heed i).pow 2) (iK i) (iKh i)
    simp only [Pi.pow_apply] at i2 e2
    rw [integral_sub i1 (i2.div_const 2), integral_sub (iqh i) ((iKh i).div_const 2), integral_div, integral_div, e1, e2]
  have ii : ∀ i, Integrable (fun ω => q ω i * h ω i - K ω i * h ω i ^ 2 / 2) μ := fun i => (iqh i).sub ((iKh i).div_const 2)
  rw [sum_congr rfl fun i _ => e i, ← integral_finsetSum _ fun i _ => ii i,
    ← integral_add iA (integrable_finsetSum _ fun i _ => ii i)]
  exact integral_mono (iA.add (integrable_finsetSum _ fun i _ => ii i)) iB bend

/-- **The bend of the belief's MEAN forecast is enough**, `Λ` being any bound on it that goes by what is seen. It is never more than the mean of each
body's bend, and can be several times less. -/
theorem one_look_mean {𝓕 : MeasurableSpace Ω} (h𝓕 : 𝓕 ≤ m0) {A B : Ω → ℝ} {G Λ h : Ω → ι → ℝ} (iA : Integrable A μ)
    (iS : Integrable (fun ω => ∑ i, (G ω i * h ω i - Λ ω i * h ω i ^ 2 / 2)) μ)
    (bend : ∀ᵐ ω ∂μ, (μ[A | 𝓕]) ω + ∑ i, (G ω i * h ω i - Λ ω i * h ω i ^ 2 / 2) ≤ (μ[B | 𝓕]) ω) :
    ∫ ω, A ω ∂μ + ∫ ω, ∑ i, (G ω i * h ω i - Λ ω i * h ω i ^ 2 / 2) ∂μ ≤ ∫ ω, B ω ∂μ := by
  rw [← integral_condExp h𝓕 (f := A), ← integral_condExp h𝓕 (f := B), ← integral_add integrable_condExp iS]
  exact integral_mono_ae (integrable_condExp.add iS) integrable_condExp bend

omit [IsProbabilityMeasure μ] [Fintype ι] m0 in
/-- **The best sure move is the pull over the sharpness.** -/
theorem whole_step {G Λ : ℝ} (hΛ : 0 < Λ) :
    G * (G / Λ) - Λ * (G / Λ) ^ 2 / 2 = G ^ 2 / Λ / 2 ∧ ∀ h, G * h - Λ * h ^ 2 / 2 ≤ G ^ 2 / Λ / 2 := by
  refine ⟨by field_simp; ring, fun h => ?_⟩
  have : G ^ 2 / Λ / 2 - (G * h - Λ * h ^ 2 / 2) = Λ * (h - G / Λ) ^ 2 / 2 := by field_simp; ring
  have : 0 ≤ Λ * (h - G / Λ) ^ 2 / 2 := by positivity
  linarith

omit [IsProbabilityMeasure μ] [Fintype ι] m0 in
/-- **A move cut short never loses**: `c` is the share of the whole step that is made. -/
theorem short_step {G Λ c : ℝ} (hΛ : 0 < Λ) (c0 : 0 ≤ c) (c1 : c ≤ 1) :
    0 ≤ G * (c * (G / Λ)) / 2 ∧ G * (c * (G / Λ)) / 2 ≤ G * (c * (G / Λ)) - Λ * (c * (G / Λ)) ^ 2 / 2 := by
  have p : 0 ≤ G ^ 2 / Λ := by positivity
  have e1 : G * (c * (G / Λ)) = c * (G ^ 2 / Λ) := by ring
  have e2 : Λ * (c * (G / Λ)) ^ 2 = c ^ 2 * (G ^ 2 / Λ) := by field_simp
  rw [e1, e2]
  have : c ^ 2 * (G ^ 2 / Λ) ≤ c * (G ^ 2 / Λ) := mul_le_mul_of_nonneg_right (by nlinarith) p
  exact ⟨by positivity, by linarith⟩

/-- **What a life of looks brings.** `U t` are the weights acted by at turn `t`, `𝓕 t` what is seen by then, `q t`, `K t` slope and sharpness at the
weights held when landing `t` is seen. `same`: a turn acted by the weights held changes nothing of the forecast that they would be held. -/
theorem over_life {F : ℕ → Ω → (ι → ℝ) → ℝ} {U : ℕ → Ω → ι → ℝ} {q K : ℕ → Ω → ι → ℝ} {𝓕 : ℕ → MeasurableSpace Ω} (h𝓕 : ∀ t, 𝓕 t ≤ m0)
    (same : ∀ t ω, F (t + 1) ω (U t ω) = F t ω (U t ω))
    (bend : ∀ t ω, F (t + 1) ω (U t ω)
      + ∑ i, (q (t + 1) ω i * (U (t + 1) ω i - U t ω i) - K (t + 1) ω i * (U (t + 1) ω i - U t ω i) ^ 2 / 2)
        ≤ F (t + 1) ω (U (t + 1) ω))
    (heed : ∀ t i, StronglyMeasurable[𝓕 (t + 1)] fun ω => U (t + 1) ω i - U t ω i)
    (iF : ∀ t, Integrable (fun ω => F t ω (U t ω)) μ)
    (iq : ∀ t i, Integrable (fun ω => q t ω i) μ) (iK : ∀ t i, Integrable (fun ω => K t ω i) μ)
    (iqh : ∀ t i, Integrable (fun ω => q (t + 1) ω i * (U (t + 1) ω i - U t ω i)) μ)
    (iKh : ∀ t i, Integrable (fun ω => K (t + 1) ω i * (U (t + 1) ω i - U t ω i) ^ 2) μ) (n : ℕ) :
    ∫ ω, F 0 ω (U 0 ω) ∂μ + ∑ t ∈ range n, ∑ i,
        ∫ ω, ((μ[fun ω => q (t + 1) ω i | 𝓕 (t + 1)]) ω * (U (t + 1) ω i - U t ω i)
          - (μ[fun ω => K (t + 1) ω i | 𝓕 (t + 1)]) ω * (U (t + 1) ω i - U t ω i) ^ 2 / 2) ∂μ
      ≤ ∫ ω, F n ω (U n ω) ∂μ := by
  induction n with
  | zero => simp
  | succ n ih =>
    have := one_look (h𝓕 (n + 1)) (h := fun ω i => U (n + 1) ω i - U n ω i) (bend n) (heed n)
      (by simpa only [same] using iF n) (iF (n + 1)) (iq _) (iK _) (iqh n) (iKh n)
    simp only [same] at this
    rw [sum_range_succ]
    linarith

omit [Fintype ι] in
/-- **What a landing adds is the square of the change in the wanted step**, weighed by how sharp the return then is thought to be. -/
theorem step_news {𝓕 𝓖 : MeasurableSpace Ω} (h : 𝓕 ≤ 𝓖) (h𝓖 : 𝓖 ≤ m0) {q K : Ω → ℝ} (iq : Integrable q μ) (iK : Integrable K μ)
    (pos : ∀ ω, 0 < (μ[K | 𝓖]) ω) (pos' : ∀ ω, 0 < (μ[K | 𝓕]) ω)
    (iqr : Integrable (fun ω => q ω * ((μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω)) μ)
    (iKr : Integrable (fun ω => K ω * ((μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω) ^ 2) μ)
    (iG : Integrable (fun ω => (μ[q | 𝓖]) ω ^ 2 / (μ[K | 𝓖]) ω) μ) :
    ∫ ω, (μ[q | 𝓖]) ω ^ 2 / (μ[K | 𝓖]) ω ∂μ
      = ∫ ω, (μ[q | 𝓕]) ω ^ 2 / (μ[K | 𝓕]) ω ∂μ
        + ∫ ω, (μ[K | 𝓖]) ω * ((μ[q | 𝓖]) ω / (μ[K | 𝓖]) ω - (μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω) ^ 2 ∂μ := by
  have mr : StronglyMeasurable[𝓕] (fun ω => (μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω) :=
    (stronglyMeasurable_condExp.measurable.div stronglyMeasurable_condExp.measurable).stronglyMeasurable
  have mr2 : StronglyMeasurable[𝓕] (fun ω => ((μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω) ^ 2) := mr.pow 2
  obtain ⟨a1, a2⟩ := meets (m0 := m0) h𝓖 (mr.mono h) iq iqr
  obtain ⟨b1, b2⟩ := meets (m0 := m0) h𝓖 (mr2.mono h) iK iKr
  obtain ⟨-, c2⟩ := meets (m0 := m0) (h.trans h𝓖) mr iq iqr
  obtain ⟨-, d2⟩ := meets (m0 := m0) (h.trans h𝓖) mr2 iK iKr
  have x : ∀ ω, (μ[K | 𝓖]) ω * ((μ[q | 𝓖]) ω / (μ[K | 𝓖]) ω - (μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω) ^ 2
      = (μ[q | 𝓖]) ω ^ 2 / (μ[K | 𝓖]) ω - 2 * ((μ[q | 𝓖]) ω * ((μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω))
        + (μ[K | 𝓖]) ω * ((μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω) ^ 2 := fun ω => by
    generalize (μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω = r
    have := (pos ω).ne'
    field_simp
    ring
  have y1 : ∀ ω, (μ[q | 𝓕]) ω * ((μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω) = (μ[q | 𝓕]) ω ^ 2 / (μ[K | 𝓕]) ω := fun ω => by ring
  have y2 : ∀ ω, (μ[K | 𝓕]) ω * ((μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω) ^ 2 = (μ[q | 𝓕]) ω ^ 2 / (μ[K | 𝓕]) ω := fun ω => by
    have := (pos' ω).ne'
    field_simp
  simp only [y1] at c2
  simp only [y2] at d2
  have i12 : Integrable (fun ω => (μ[q | 𝓖]) ω ^ 2 / (μ[K | 𝓖]) ω
      - 2 * ((μ[q | 𝓖]) ω * ((μ[q | 𝓕]) ω / (μ[K | 𝓕]) ω))) μ := iG.sub (a1.const_mul 2)
  simp only [x]
  rw [integral_add i12 b1, integral_sub iG (a1.const_mul 2), integral_const_mul, ← a2, ← b2, c2, d2]
  ring

end BamdpPullOfNews

#print axioms BamdpPullOfNews.one_look
#print axioms BamdpPullOfNews.one_look_mean
#print axioms BamdpPullOfNews.whole_step
#print axioms BamdpPullOfNews.short_step
#print axioms BamdpPullOfNews.over_life
#print axioms BamdpPullOfNews.step_news
