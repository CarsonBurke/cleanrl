import BamdpPullOfNews
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# With the memory's own write inside the forecast, the pull holds the worth of looking

`BamdpPullOfNews` speaks of any forecast. Here is the agent it is for, built from its parts. The state is the place `x`, the memory `s` (the readout and
its sureness) and the weights `u`. At each turn: act by all three, land, **write the memory**, move the weights by what is now known. The forecast
`F t ω u` holds `u` from turn `t` on but lets the memory go on writing itself, and the acts go on reading it.

* `same_life`, `lived`, `heeds`: this forecast is the return of a legal life: at the end it is what was lived, and all that the agent holds goes by
  what it has seen. So `learns`: the life brings at least what the weights at birth would, and the gains of every move.
* What it changes, in the least body: `x' = a B + noise v`, two turns, each landing paid less `a²/2`, `B` with mean `m` and variance 1, the second act
  the best by what is then known. If the forecast holds the second act still, its slope at `a = m` is nought (`without`). If the memory is
  inside, the slope there is `m v / (v + m²)²` (`inside`): **the agent is pulled to act more boldly than pays now, by what it will learn, and
  nothing was added for it**.
* `at_rest`: where nothing is known, `m = 0`, that slope too is nought, though a first act of the right size brings `(1 - √v)²/2`. A look's worth
  goes as its square there.
* `leaves_by_itself`: but rest is then the floor of a valley. From any act other than nought itself, however small, the slope points outward up to the
  best size `a² = √v - v` and stops there. So weights not born at just nought need no push, but steps, about as the log of how
  small they were born, and made before the first act or while life is left. Where looking
  isn't worth it (`v ≥ 1`) the same slope brings them back.

That the memory belongs inside is the reviewer's finding, and the user's state. By their check, climbing before the first act and following the
pull after the landing brings .437 of a best .4415 (`m = .1`, `v = .01`), against .260 with the memory left out.

The weights at birth `u₀` are any constant, so the agent should climb its forecast at birth, `E[rest u]`, BEFORE its first act: that needs no landing, and
without it the pull of `inside` comes too late to be followed.

Limits. `move` may be any rule: `learns` counts losses too, and for `G / Λ` the memory must hold all that the past tells of the body, which is so for an exact
write and not under misfit. The valley needs a weight that acts on the first turn alone: one weight shared by both turns closes it at `v = 1/2`,
though looking pays up to 1. With a way already in use, its doubt is noise to the other and can turn rest there into a hill. The slope of a look's worth is nought wherever the act now made teaches nothing of a way, at rest or not: a body that moves well may never try a way
its weights leave at just nought. The valley is shown for one unknown with a Gaussian belief. With two, doubts 2 and 1/2, `v = 1`, rest is a saddle:
it bends up by 3 along the first and down by 3/4 along the second, and a start wholly along the second goes back to rest (Astra). Nor is it a valley for every belief: with `B` = ±20 at chance
.005 each and else nought, `v = 20`, small tries lose and yet a first act of 1.1 brings 1.20 (reviewer). The forecast lets the memory learn but not `u`; what that leaves out was small in that body. The return bends more sharply with the memory inside,
about as `1 / v`, so with little noise the sure moves are short. `worth` is `BamdpSizeOfATry.looks` for one look and one turn of use, put in here by hand.
-/

namespace BamdpMemoryInside

open MeasureTheory Finset BamdpPullOfNews

/-! ### The agent -/

/-- A body and the agent in it. `land` may hang on the body and its chance `ω`; nothing else may. -/
structure Agent (Ω X S A ι : Type*) where
  land : ℕ → Ω → X → A → X
  pay : ℕ → X → A → X → ℝ
  act : ℕ → X → S → (ι → ℝ) → A
  write : ℕ → S → X → A → X → S
  move : ℕ → X → S → (ι → ℝ) → ι → ℝ

variable {Ω X S A ι : Type*} (G : Agent Ω X S A ι)

namespace Agent

/-- What `n` turns from turn `t` bring if the weights are held and the memory goes on writing itself. -/
def rest (ω : Ω) (u : ι → ℝ) : ℕ → ℕ → X → S → ℝ
  | 0, _, _, _ => 0
  | n + 1, t, x, s =>
    let a := G.act t x s u
    let x' := G.land t ω x a
    G.pay t x a x' + rest ω u n (t + 1) x' (G.write t s x a x')

/-- Place, memory, weights and what has been paid, turn by turn. -/
def state (x₀ : X) (s₀ : S) (u₀ : ι → ℝ) (ω : Ω) : ℕ → X × S × (ι → ℝ) × ℝ
  | 0 => (x₀, s₀, u₀, 0)
  | t + 1 =>
    let (x, s, u, r) := state x₀ s₀ u₀ ω t
    let a := G.act t x s u
    let x' := G.land t ω x a
    let s' := G.write t s x a x'
    (x', s', u + G.move t x' s' u, r + G.pay t x a x')

variable (x₀ : X) (s₀ : S) (u₀ : ι → ℝ)

def place (t : ℕ) (ω : Ω) : X := (G.state x₀ s₀ u₀ ω t).1
def memory (t : ℕ) (ω : Ω) : S := (G.state x₀ s₀ u₀ ω t).2.1
def weights (t : ℕ) (ω : Ω) : ι → ℝ := (G.state x₀ s₀ u₀ ω t).2.2.1
def paid (t : ℕ) (ω : Ω) : ℝ := (G.state x₀ s₀ u₀ ω t).2.2.2

/-- **The forecast**: paid so far, and what is to come by weights `u` with the memory writing itself. -/
def F (n t : ℕ) (ω : Ω) (u : ι → ℝ) : ℝ :=
  G.paid x₀ s₀ u₀ t ω + G.rest ω u (n - t) t (G.place x₀ s₀ u₀ t ω) (G.memory x₀ s₀ u₀ t ω)

/-- A turn acted by the weights held changes nothing of the forecast that they would be held. -/
theorem same_life {n t : ℕ} (ht : t < n) (ω : Ω) :
    G.F x₀ s₀ u₀ n (t + 1) ω (G.weights x₀ s₀ u₀ t ω) = G.F x₀ s₀ u₀ n t ω (G.weights x₀ s₀ u₀ t ω) := by
  have : n - t = n - (t + 1) + 1 := by omega
  simp only [F, this, rest, paid, place, memory, weights, state]
  ring

/-- At the end the forecast is what was lived. -/
theorem lived (n : ℕ) (ω : Ω) (u : ι → ℝ) : G.F x₀ s₀ u₀ n n ω u = G.paid x₀ s₀ u₀ n ω := by
  simp [F, rest]

/-- At birth it is what the weights at birth would bring, held for life. -/
theorem birth (n : ℕ) (ω : Ω) (u : ι → ℝ) : G.F x₀ s₀ u₀ n 0 ω u = G.rest ω u n 0 x₀ s₀ := by
  simp [F, paid, place, memory, state]

variable [MeasurableSpace X] [MeasurableSpace S] [MeasurableSpace A]

/-- What has been seen by turn `t`: the places come to. -/
@[instance_reducible] def seen (t : ℕ) : MeasurableSpace Ω :=
  ⨆ i ≤ t, MeasurableSpace.comap (G.place x₀ s₀ u₀ i) inferInstance

/-- The agent's parts are measurable. Nothing is asked of the body. -/
structure Fair : Prop where
  act : ∀ t, Measurable fun z : X × S × (ι → ℝ) => G.act t z.1 z.2.1 z.2.2
  write : ∀ t, Measurable fun z : S × X × A × X => G.write t z.1 z.2.1 z.2.2.1 z.2.2.2
  move : ∀ t, Measurable fun z : X × S × (ι → ℝ) => G.move t z.1 z.2.1 z.2.2

variable {G x₀ s₀ u₀}

omit [MeasurableSpace S] [MeasurableSpace A] in
lemma seen_mono {i t : ℕ} (h : i ≤ t) : G.seen x₀ s₀ u₀ i ≤ G.seen x₀ s₀ u₀ t :=
  iSup₂_le fun j hj => le_iSup₂_of_le j (hj.trans h) le_rfl

omit [MeasurableSpace S] [MeasurableSpace A] in
lemma place_seen (t : ℕ) : Measurable[G.seen x₀ s₀ u₀ t] (G.place x₀ s₀ u₀ t) :=
  Measurable.mono (comap_measurable _) (le_iSup₂_of_le t le_rfl le_rfl) le_rfl

/-- **Memory and weights go by what the agent has seen**, and by nothing else. -/
theorem heeds (hG : G.Fair) (t : ℕ) :
    Measurable[G.seen x₀ s₀ u₀ t] (G.memory x₀ s₀ u₀ t) ∧ Measurable[G.seen x₀ s₀ u₀ t] (G.weights x₀ s₀ u₀ t) := by
  induction t with
  | zero => exact ⟨measurable_const, measurable_const⟩
  | succ t ih =>
    have up := seen_mono (G := G) (x₀ := x₀) (s₀ := s₀) (u₀ := u₀) (Nat.le_succ t)
    have hx := (place_seen (G := G) (x₀ := x₀) (s₀ := s₀) (u₀ := u₀) t).mono up le_rfl
    have hs := ih.1.mono up le_rfl
    have hu := ih.2.mono up le_rfl
    have hx' := place_seen (G := G) (x₀ := x₀) (s₀ := s₀) (u₀ := u₀) (t + 1)
    have ha : Measurable[G.seen x₀ s₀ u₀ (t + 1)] fun ω =>
        G.act t (G.place x₀ s₀ u₀ t ω) (G.memory x₀ s₀ u₀ t ω) (G.weights x₀ s₀ u₀ t ω) :=
      (hG.act t).comp (hx.prodMk (hs.prodMk hu))
    have hm : Measurable[G.seen x₀ s₀ u₀ (t + 1)] (G.memory x₀ s₀ u₀ (t + 1)) :=
      (hG.write t).comp (hs.prodMk (hx.prodMk (ha.prodMk hx')))
    exact ⟨hm, hu.add ((hG.move t).comp (hx'.prodMk (hm.prodMk hu)))⟩

variable [m0 : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] [Fintype ι]

/-- **A life that learns.** It brings at least what the weights at birth would with the memory writing itself, and the gain of every move by the
belief of its time. `q`, `K`: slope and sharpness of the forecast at the weights held, in each body. -/
theorem learns (hG : G.Fair) (n : ℕ) (hseen : ∀ t, G.seen x₀ s₀ u₀ t ≤ m0) {q K : ℕ → Ω → ι → ℝ}
    (bend : ∀ t < n, ∀ ω, G.F x₀ s₀ u₀ n (t + 1) ω (G.weights x₀ s₀ u₀ t ω)
      + ∑ i, (q (t + 1) ω i * (G.weights x₀ s₀ u₀ (t + 1) ω i - G.weights x₀ s₀ u₀ t ω i)
        - K (t + 1) ω i * (G.weights x₀ s₀ u₀ (t + 1) ω i - G.weights x₀ s₀ u₀ t ω i) ^ 2 / 2)
      ≤ G.F x₀ s₀ u₀ n (t + 1) ω (G.weights x₀ s₀ u₀ (t + 1) ω))
    (iF : ∀ t ≤ n, Integrable (fun ω => G.F x₀ s₀ u₀ n t ω (G.weights x₀ s₀ u₀ t ω)) μ)
    (iq : ∀ t i, Integrable (fun ω => q t ω i) μ) (iK : ∀ t i, Integrable (fun ω => K t ω i) μ)
    (iqh : ∀ t i, Integrable (fun ω => q (t + 1) ω i
      * (G.weights x₀ s₀ u₀ (t + 1) ω i - G.weights x₀ s₀ u₀ t ω i)) μ)
    (iKh : ∀ t i, Integrable (fun ω => K (t + 1) ω i
      * (G.weights x₀ s₀ u₀ (t + 1) ω i - G.weights x₀ s₀ u₀ t ω i) ^ 2) μ) :
    ∫ ω, G.rest ω u₀ n 0 x₀ s₀ ∂μ + ∑ t ∈ range n, ∑ i, ∫ ω,
        ((μ[fun ω => q (t + 1) ω i | G.seen x₀ s₀ u₀ (t + 1)]) ω
            * (G.weights x₀ s₀ u₀ (t + 1) ω i - G.weights x₀ s₀ u₀ t ω i)
          - (μ[fun ω => K (t + 1) ω i | G.seen x₀ s₀ u₀ (t + 1)]) ω
            * (G.weights x₀ s₀ u₀ (t + 1) ω i - G.weights x₀ s₀ u₀ t ω i) ^ 2 / 2) ∂μ
      ≤ ∫ ω, G.paid x₀ s₀ u₀ n ω ∂μ := by
  have key : ∀ k ≤ n, ∫ ω, G.F x₀ s₀ u₀ n 0 ω u₀ ∂μ + ∑ t ∈ range k, ∑ i, ∫ ω,
        ((μ[fun ω => q (t + 1) ω i | G.seen x₀ s₀ u₀ (t + 1)]) ω
            * (G.weights x₀ s₀ u₀ (t + 1) ω i - G.weights x₀ s₀ u₀ t ω i)
          - (μ[fun ω => K (t + 1) ω i | G.seen x₀ s₀ u₀ (t + 1)]) ω
            * (G.weights x₀ s₀ u₀ (t + 1) ω i - G.weights x₀ s₀ u₀ t ω i) ^ 2 / 2) ∂μ
      ≤ ∫ ω, G.F x₀ s₀ u₀ n k ω (G.weights x₀ s₀ u₀ k ω) ∂μ := by
    intro k
    induction k with
    | zero => intro _; simp [weights, state]
    | succ k ih =>
      intro hk
      have hk' : k < n := hk
      have sl := fun ω => G.same_life x₀ s₀ u₀ hk' ω
      have hee : ∀ i, StronglyMeasurable[G.seen x₀ s₀ u₀ (k + 1)] fun ω =>
          G.weights x₀ s₀ u₀ (k + 1) ω i - G.weights x₀ s₀ u₀ k ω i := fun i =>
        (((measurable_pi_apply i).comp (heeds hG (k + 1)).2).sub
          ((measurable_pi_apply i).comp ((heeds hG k).2.mono (seen_mono (Nat.le_succ k)) le_rfl))).stronglyMeasurable
      have := one_look (hseen (k + 1)) (h := fun ω i => G.weights x₀ s₀ u₀ (k + 1) ω i - G.weights x₀ s₀ u₀ k ω i)
        (bend k hk') hee (by simpa only [sl] using iF k hk'.le) (iF (k + 1) hk) (iq _) (iK _) (iqh k) (iKh k)
      simp only [sl] at this
      rw [sum_range_succ]
      linarith [ih hk'.le]
  simpa only [birth, lived] using key n le_rfl

end Agent

/-! ### What the memory's write adds to the slope -/

/-- Two turns, each landing paid, `B` with mean `m` and variance 1, noise `v`: what a first act `a` brings, the second being the best by what the
landing then tells. -/
noncomputable def worth (m v a : ℝ) : ℝ := m * a - a ^ 2 / 2 + (m ^ 2 + a ^ 2 / (v + a ^ 2)) / 2

/-- The same with the second act held at `m`. -/
noncomputable def held (m a : ℝ) : ℝ := m * a - a ^ 2 / 2 + m ^ 2 / 2

lemma slope {m v a : ℝ} (hv : 0 < v) : HasDerivAt (worth m v) (m - a + a * v / (v + a ^ 2) ^ 2) a := by
  have p : v + a ^ 2 ≠ 0 := by positivity
  have h1 : HasDerivAt (fun a : ℝ => a ^ 2) (2 * a) a := by simpa using hasDerivAt_pow 2 a
  have h2 := h1.div (h1.const_add v) p
  have := (((hasDerivAt_id a).const_mul m).sub (h1.div_const 2)).add ((h2.const_add (m ^ 2)).div_const 2)
  refine (this.congr_deriv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun x => rfl)
  field_simp
  ring

/-- **With the memory held still, what pays now is a hilltop**: nothing pulls towards learning. -/
theorem without (m : ℝ) : HasDerivAt (held m) 0 m := by
  have h1 : HasDerivAt (fun a : ℝ => a ^ 2) (2 * m) m := by simpa using hasDerivAt_pow 2 m
  have := (((hasDerivAt_id m).const_mul m).sub (h1.div_const 2)).add_const (m ^ 2 / 2)
  exact (this.congr_deriv (by ring)).congr_of_eventuallyEq (Filter.Eventually.of_forall fun x => rfl)

/-- **With the memory's write inside, the same act is pulled further out**, by just what the landing will teach. -/
theorem inside {m v : ℝ} (hv : 0 < v) (hm : m ≠ 0) :
    HasDerivAt (worth m v) (m * v / (v + m ^ 2) ^ 2) m ∧ 0 < m * (m * v / (v + m ^ 2) ^ 2) := by
  refine ⟨by simpa using slope (m := m) (a := m) hv, ?_⟩
  have : 0 < m ^ 2 := by positivity
  have e : m * (m * v / (v + m ^ 2) ^ 2) = m ^ 2 * v / (v + m ^ 2) ^ 2 := by ring
  rw [e]; positivity

/-- **No slope leaves rest**, though leaving is worth it when the noise is under 1. -/
theorem at_rest {v : ℝ} (hv : 0 < v) (hv1 : v < 1) :
    HasDerivAt (worth 0 v) 0 0 ∧ worth 0 v 0 = 0 ∧ ∃ a, worth 0 v a = (1 - √v) ^ 2 / 2 ∧ 0 < worth 0 v a := by
  refine ⟨by simpa using slope (m := 0) (a := 0) hv, by simp [worth], √(√v - v), ?_⟩
  obtain ⟨n, n0, rfl⟩ : ∃ n, 0 < n ∧ v = n ^ 2 := ⟨√v, Real.sqrt_pos.2 hv, (Real.sq_sqrt hv.le).symm⟩
  have n1 : n < 1 := by nlinarith
  rw [Real.sqrt_sq n0.le]
  have e : √(n - n ^ 2) ^ 2 = n - n ^ 2 := Real.sq_sqrt (by nlinarith)
  have w : worth 0 (n ^ 2) √(n - n ^ 2) = (1 - n) ^ 2 / 2 := by
    rw [worth, e]; field_simp; ring
  refine ⟨w, ?_⟩
  rw [w]
  have : 0 < 1 - n := by linarith
  positivity

/-- **But rest is then a valley, not a hill.** From any act but nought itself the slope points further out, up to the best size
and no further. When the noise is over 1 it points back, and looking isn't worth it. -/
theorem leaves_by_itself {v a : ℝ} (hv : 0 < v) (ha : 0 < a) :
    HasDerivAt (worth 0 v) (a * (v / (v + a ^ 2) ^ 2 - 1)) a ∧
      (0 < a * (v / (v + a ^ 2) ^ 2 - 1) ↔ a ^ 2 < √v - v) ∧ (a * (v / (v + a ^ 2) ^ 2 - 1) = 0 ↔ a ^ 2 = √v - v) := by
  have p : 0 < v + a ^ 2 := by positivity
  have sq : √v ^ 2 = v := Real.sq_sqrt hv.le
  have s0 := Real.sqrt_pos.2 hv
  refine ⟨(slope (m := 0) hv).congr_deriv (by ring), ?_, ?_⟩
  · rw [mul_pos_iff_of_pos_left ha, sub_pos, one_lt_div (by positivity)]
    constructor
    · intro h; have := lt_of_pow_lt_pow_left₀ 2 s0.le (h.trans_eq sq.symm); linarith
    · intro h; calc (v + a ^ 2) ^ 2 < √v ^ 2 := by gcongr; linarith
        _ = v := sq
  · rw [mul_eq_zero, or_iff_right ha.ne', sub_eq_zero, div_eq_one_iff_eq (by positivity)]
    constructor
    · intro h; have := (pow_left_inj₀ s0.le p.le two_ne_zero).1 (sq.trans h); linarith
    · intro h; rw [show v + a ^ 2 = √v by linarith, sq]

end BamdpMemoryInside

#print axioms BamdpMemoryInside.Agent.same_life
#print axioms BamdpMemoryInside.Agent.lived
#print axioms BamdpMemoryInside.Agent.heeds
#print axioms BamdpMemoryInside.Agent.learns
#print axioms BamdpMemoryInside.without
#print axioms BamdpMemoryInside.inside
#print axioms BamdpMemoryInside.at_rest
#print axioms BamdpMemoryInside.leaves_by_itself
