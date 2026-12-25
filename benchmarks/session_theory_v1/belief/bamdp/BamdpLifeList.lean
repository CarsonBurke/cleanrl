import BamdpValue

/-!
# Any set of wants, one memory for the whole life

One learner, `N` episodes. In each it may practise any want `w` of a set `W`, finite or not; the state of the learner moves, also for wants that are not practised. `V t a` is the pay to come at time `t` if `a` is
practised from now on. `ψ t a` are features of that plan, made from the want, the state at time `t` and the episodes left. `φ t` are features of the one episode `t`, known when it is over. A linear-Gaussian (KDA) memory with mean `S` and covariance `cov`
learns one `θ` with pay of the episode `φ t ⬝ᵥ θ` and `V t a = ψ t a ⬝ᵥ θ`.

**The rule** (`Lived`). Follow the want with the largest `claim`: mean plus `β` widths of its pay to come. After each episode the memory writes its pay on `φ t`. No return is needed. The memory that ranks the wants is taken anew only when `log det` of the covariance has fallen by `ℓ`. Between two
such times, a phase, the ranking comes from one and the same model, and going to and fro between wants costs nothing. That claims are charged only on the own path is `BamdpOwnStream.stream`; here is what bounds the charge.

**What it loses.** `room` is about `d log N`, `d` features, for a fixed prior and fixed noise `v`. Neither the number of wants nor of parameters of a want is in any bound. `X` bounds the prior variance of an episode's pay.
* `life`, `life_rate`: against staying with any one want, the loss is at most `ζ + 2 β √(N exp ℓ (v + X) room)` + noise and bias of the pay on the rule's own path + `jumps` + at most `room / ℓ` broken promises. A promise is
  `broken` at the end of a phase: what the old memory still claimed for the followed want, less the true pay to come of the want compared with, plus `ζ`; and at most `c` per episode of the phase. `broken_le`: at most two widths of the followed want's pay to come and `2 ζ`, if the want compared with is then the best.
* `life_likely`: a fixed unknown world with normal noise. With chance `1 - δ` this holds for all wants at once, `β = √(|θ - S0|² + room + 2 log (1 / δ)) + η √(N / v)`, `|·|` in units of the prior, `η` the largest bias of a pay.
* `mean_follow`: if `θ` is drawn from the prior and the memory is Bayes' rule, changes of the mean cost nothing on average, since posterior means are martingales; no phases are needed, and jumps with mean 0 are free. The fall of a bonus is still charged. Without bonus the rule is
  compared only with the want that is best in the prior mean.
* `rule_exists`: for finitely many wants the rule exists, however the state depends on what was practised. `growing_lived` has all hypotheses of `life_rate` for wants that change while others are practised, without noise; `noisy_of_indep` has the one on noise. No theorem has the two together.

**The clean statement is false**: the own-path terms alone do not bound the loss. `wall`: a gamble shows nothing for `M` practices and then pays 1 for ever, or never; beside it is a safe want with pay 1/2. Every rule without lots loses at least `M / 2` in `4 M` episodes to one of the two wants, in one of the
two worlds. Pay to come is linear there in one unknown number, with features made from the state (`wall_linear`), without noise and without jumps. All claims about a single episode are right until the end of the gamble. So the broken promise has to be
in the bound, and can be linear in `N`.

**What must be linear.** Not the pay as a function of the want, but `V t a = ψ t a ⬝ᵥ θ`, with all that moves pay in the state that `ψ` is made from.
* Growth of wants that are not practised is then no error, and may be a surprise as far as `wait` allows: `ψ (t + 1)` is made from the state that came.
* A surprise in the state of the *followed* want is a `jump`: the change of its pay to come that `φ t` does not account for. Its worth has mean 0 if `ψ` is right in the mean, but its width is charged, and it counts for all episodes left. If the state moves as `ψ` says, `φ t` may be the change of `ψ`, and there are no jumps.
* What is unknown in the growth has to be a coordinate of `θ` together with what it earns. (By hand:) with skill `x`, unknown growth `γ` per episode and unknown pay `p` per skill, `V = n x p + n (n - 1) / 2 (γ p)` is linear in `(p, γ p)`. With an unknown growth *factor* it is a polynomial of it, and no small `θ` will do.
* An error `ζ` of `V` counts at the start and at each broken promise, not in each episode. A bias `η` of the pay of one episode counts in each, and once more in `β`: `η N + 2 η N √(exp ℓ (v + X) room / v)`. So the bound for a share that is left out is linear in `N`.
* `wait`: practising something else for one episode lowers the pay to come of the want compared with by at most `c` more than that of the followed want falls. Harm that is not made good is outside.

**Giving up** is no rule here. `gives_up`, `tries_le`: a want with steady pay `q` beside one with steady pay `q0` is practised at most `4 β² v exp ℓ / (q0 - q)² + 1` times. The length of the life enters only through `β²`, as `log N` if there is no bias, and not at all without noise. The memory of one want is that of all with the same features, so they
are given up together (by hand). `ten_gambles`: ten gambles that pay 1 or 0 beside a safe 0.7. A bad one is tried at most once, in every world.

**The prior.** `untouched`, `untouched_mean`: the claim along a direction `x` is the prior's as long as every episode had `φ ⬝ᵥ P0 x = 0`, however much was practised. The prior enters in four places: that claim, `|θ - S0|` in `β`, `log det` of its covariance in `room`, and `X`. In `wall` it alone decides, and either choice costs `M / 2`
in one of the worlds. By hand and in runs, that is paid once per direction of the features that shows nothing until late, and not once per want.

What it does not say.
* What features make `V` linear in a real learner. If they are taken from a network they must stay fixed, or a change of them is a bias.
* `V` is staying with one want, not the best plan over wants. Plans that change wants count only if they are members of `W`.
* The rule takes an exact maximum over `W`. `phases` has the price of an inexact one, `ε` per episode; `life` does not.
* That some rule avoids the factor `√room` in `β`, or that the sum of broken promises is of the size of its bound. In the runs it was far smaller.
* The claims do not know a largest pay, so in `ten_gambles` the rule may go on trying gambles after it has found a good one.
* No claim that anything here is new. Optimism in a linear model with rare changes and the bound on widths are standard for linear bandits, as is Ville's inequality for `Sure`; pay regressed on a change of features is Bellman-residual least squares and Gaussian-process temporal differences; following the best of several plans is rollout.
-/

open MeasureTheory ProbabilityTheory Matrix Finset
open scoped ENNReal
open Bamdp.Gaussian Bamdp.Frozen
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.LifeList

/-! ### The account, for any set of wants -/

section Account
variable {W : Type*}

variable {U : ℕ → ℕ → W → ℝ} {V : ℕ → W → ℝ} {w : ℕ → W} {τ : ℕ → ℕ} {g err ε : ℕ → ℝ} {c ζ : ℝ}

/-- What the end of a phase costs: the old claim for the want that was followed, less the true pay to come of `a`, and never more than `c` per episode of the phase. -/
noncomputable def broken (U : ℕ → ℕ → W → ℝ) (V : ℕ → W → ℝ) (w : ℕ → W) (τ : ℕ → ℕ) (c ζ : ℝ) (a : W) (t : ℕ) : ℝ :=
  if τ (t + 1) = t + 1 then min (((t + 1 : ℕ) - (τ t : ℕ) : ℝ) * c) (U (τ t) (t + 1) (w t) - V (t + 1) a + ζ) else 0

/-- The account with phases: `τ t` is the time at which the phase of `t` began, and `U s` are the claims of the memory of time `s`. -/
theorem phases (a : W) (h0 : τ 0 = 0) (hτ : ∀ t, τ (t + 1) = τ t ∨ τ (t + 1) = t + 1)
    {N : ℕ} (pick : ∀ t b, U (τ t) t b ≤ U (τ t) t (w t) + ε t) (step : ∀ t < N, U (τ t) t (w t) - U (τ t) (t + 1) (w t) ≤ g t + err t)
    (start : ∀ t ≤ N, τ t = t → V t a ≤ U t t a + ζ) (wait : ∀ t, V t a - V (t + 1) a ≤ g t + c) (he : ∀ t, 0 ≤ err t) (hε : ∀ t, 0 ≤ ε t) :
    V 0 a - ∑ t ∈ range N, g t ≤ U (τ N) N (w N) + ζ + ∑ t ∈ range N, err t + ∑ t ∈ range (N + 1), ε t + ∑ t ∈ range N, broken U V w τ c ζ a t := by
  have key : ∀ t ≤ N, ∃ B F, B + F ≤ ∑ u ∈ range t, err u + ∑ u ∈ range (t + 1), ε u + ∑ u ∈ range t, broken U V w τ c ζ a u ∧ 0 ≤ F ∧
      V 0 a - V t a - ∑ u ∈ range t, g u ≤ B + ((t : ℝ) - τ t) * c ∧ V 0 a - ∑ u ∈ range t, g u ≤ B + F + ζ + U (τ t) t (w t) := by
    intro t
    induction t with
    | zero =>
      intro ht
      have h1 := start 0 ht h0
      have h2 := pick 0 a
      rw [h0] at h2
      exact ⟨0, ε 0, by simp, hε 0, by simp [h0], by simp only [range_zero, sum_empty, h0]; linarith⟩
    | succ t ih =>
      intro ht
      obtain ⟨B, F, h1, hF, h2, h3⟩ := ih (by omega)
      have hs := step t (by omega)
      have hw := wait t
      rw [sum_range_succ, sum_range_succ _ (t + 1), sum_range_succ (broken U V w τ c ζ a), sum_range_succ g]
      by_cases hn : τ (t + 1) = t + 1
      · have hb : broken U V w τ c ζ a t = min (((t + 1 : ℕ) - (τ t : ℕ) : ℝ) * c) (U (τ t) (t + 1) (w t) - V (t + 1) a + ζ) := ite_eq_left hn
        have h4 := start (t + 1) ht hn
        have h5 := pick (t + 1) a
        rw [hn] at h5 ⊢
        have h6 : V 0 a - V (t + 1) a - (∑ u ∈ range t, g u + g t) ≤ B + F + err t + broken U V w τ c ζ a t := by
          rw [hb]
          rcases min_cases (((t + 1 : ℕ) - (τ t : ℕ) : ℝ) * c) (U (τ t) (t + 1) (w t) - V (t + 1) a + ζ) with ⟨e, -⟩ | ⟨e, -⟩ <;> rw [e]
          · have := he t; push_cast; linarith
          · linarith
        refine ⟨B + F + err t + broken U V w τ c ζ a t, ε (t + 1), by linarith, hε _, by simpa using h6, by linarith⟩
      · have e := (hτ t).resolve_right hn
        have hb : broken U V w τ c ζ a t = 0 := ite_eq_right hn
        have h5 := pick (t + 1) (w t)
        rw [e] at h5 ⊢
        rw [hb]
        refine ⟨B, F + err t + ε (t + 1), by linarith, by have := he t; have := hε (t + 1); linarith, by push_cast; linarith, by linarith⟩
  obtain ⟨B, F, h1, -, -, h3⟩ := key N le_rfl
  linarith
end Account

/-! ### Exact posterior means -/

section Mean
variable {k Ω : Type*} [Fintype k] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ}

lemma dot_condExp {m : MeasurableSpace Ω} (hm : m ≤ mΩ) {θ x : Ω → k → ℝ} {C : ℝ} (hθ : ∀ i, Integrable (fun ω => θ ω i) Pr)
    (hx : Measurable[m] x) (hC : ∀ ω i, |x ω i| ≤ C) :
    Integrable (fun ω => x ω ⬝ᵥ fun i => (Pr[fun ω => θ ω i | m]) ω) Pr ∧ ∫ ω, x ω ⬝ᵥ (fun i => (Pr[fun ω => θ ω i | m]) ω) ∂Pr = ∫ ω, x ω ⬝ᵥ θ ω ∂Pr := by
  have xm : ∀ i, StronglyMeasurable[m] fun ω => x ω i := fun i => ((measurable_pi_apply i).comp hx).stronglyMeasurable
  have h1 : ∀ i, Integrable (fun ω => x ω i * θ ω i) Pr := fun i => (hθ i).bdd_mul (c := C) ((xm i).mono hm).aestronglyMeasurable (ae_of_all _ fun ω => hC ω i)
  have h2 : ∀ i, Integrable (fun ω => x ω i * (Pr[fun ω => θ ω i | m]) ω) Pr := fun i =>
    integrable_condExp.bdd_mul (c := C) ((xm i).mono hm).aestronglyMeasurable (ae_of_all _ fun ω => hC ω i)
  refine ⟨integrable_finsetSum _ fun i _ => h2 i, ?_⟩
  simp only [dotProduct]
  rw [integral_finsetSum _ fun i _ => h2 i, integral_finsetSum _ fun i _ => h1 i]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← integral_condExp hm (f := fun ω => x ω i * θ ω i)]
  exact integral_congr_ae (condExp_mul_of_stronglyMeasurable_left (xm i) (h1 i) (hθ i)).symm

/-- **In the mean under the prior.** `x t` are the features of the followed want before episode `t`, `y t` those after it, `b` and `b'` any bonus. The claim at the start of any plan `a` is at most the pay, the fall of the bonus along the rule's own path, and the bias `e`.
What the memory changes its mind about is not in it. -/
theorem mean_follow {θ : Ω → k → ℝ} (hθ : ∀ i, Integrable (fun ω => θ ω i) Pr) {x y : ℕ → Ω → k → ℝ} {C : ℝ} (hx : ∀ t, Measurable[ℱ t] (x t)) (hy : ∀ t, Measurable[ℱ (t + 1)] (y t))
    (hxC : ∀ t ω i, |x t ω i| ≤ C) (hyC : ∀ t ω i, |y t ω i| ≤ C) {b b' : ℕ → Ω → ℝ} (ib : ∀ t, Integrable (b t) Pr) (ib' : ∀ t, Integrable (b' t) Pr)
    {r : ℕ → Ω → ℝ} {e : ℕ → ℝ} (hr : ∀ t, ∫ ω, (x t ω - y t ω) ⬝ᵥ θ ω ∂Pr ≤ ∫ ω, r t ω ∂Pr + e t)
    (hp : ∀ t, ∀ᵐ ω ∂Pr, (y t ω ⬝ᵥ fun i => (Pr[fun ω => θ ω i | ℱ (t + 1)]) ω) + b' t ω ≤ (x (t + 1) ω ⬝ᵥ fun i => (Pr[fun ω => θ ω i | ℱ (t + 1)]) ω) + b (t + 1) ω)
    {a : k → ℝ} {β : ℝ} (h0 : ∀ᵐ ω ∂Pr, (a ⬝ᵥ fun i => (Pr[fun ω => θ ω i | ℱ 0]) ω) + β ≤ (x 0 ω ⬝ᵥ fun i => (Pr[fun ω => θ ω i | ℱ 0]) ω) + b 0 ω)
    {N : ℕ} (hN : ∀ ω, x N ω = 0) (hbN : ∀ ω, b N ω = 0) :
    ∫ ω, a ⬝ᵥ θ ω ∂Pr + β ≤ ∑ t ∈ range N, ∫ ω, r t ω ∂Pr + ∑ t ∈ range N, (∫ ω, b t ω ∂Pr - ∫ ω, b' t ω ∂Pr) + ∑ t ∈ range N, e t := by
  have X := fun t => dot_condExp (Pr := Pr) (ℱ.le t) hθ (hx t) (hxC t)
  have Y := fun t => dot_condExp (Pr := Pr) (ℱ.le (t + 1)) hθ (hy t) (hyC t)
  have A := dot_condExp (Pr := Pr) (x := fun _ => a) (C := ∑ i, |a i|) (ℱ.le 0) hθ measurable_const fun _ i => single_le_sum (f := fun i => |a i|) (fun _ _ => abs_nonneg _) (mem_univ i)
  have it : ∀ {z : Ω → k → ℝ}, Measurable z → (∀ ω i, |z ω i| ≤ C) → Integrable (fun ω => z ω ⬝ᵥ θ ω) Pr := fun hz hC =>
    integrable_finsetSum _ fun i _ => (hθ i).bdd_mul (c := C) ((measurable_pi_apply i).comp hz).aestronglyMeasurable (ae_of_all _ fun ω => hC ω i)
  have key : ∀ n, ∫ ω, a ⬝ᵥ θ ω ∂Pr + β ≤ ∑ t ∈ range n, ∫ ω, r t ω ∂Pr + ∑ t ∈ range n, (∫ ω, b t ω ∂Pr - ∫ ω, b' t ω ∂Pr) + ∑ t ∈ range n, e t
      + (∫ ω, x n ω ⬝ᵥ θ ω ∂Pr + ∫ ω, b n ω ∂Pr) := by
    intro n
    induction n with
    | zero =>
      have h := integral_mono_ae (A.1.add (integrable_const β)) ((X 0).1.add (ib 0)) h0
      simp only [Pi.add_apply] at h
      rw [integral_add A.1 (integrable_const β), integral_add (X 0).1 (ib 0), A.2, (X 0).2, integral_const] at h
      simpa using h
    | succ n ih =>
      have h := integral_mono_ae ((Y n).1.add (ib' n)) ((X (n + 1)).1.add (ib (n + 1))) (hp n)
      simp only [Pi.add_apply] at h
      rw [integral_add (Y n).1 (ib' n), integral_add (X (n + 1)).1 (ib (n + 1)), (Y n).2, (X (n + 1)).2] at h
      have h1 := hr n
      simp only [sub_dotProduct] at h1
      rw [integral_sub (it ((hx n).mono (ℱ.le _) le_rfl) (hxC n)) (it ((hy n).mono (ℱ.le _) le_rfl) (hyC n))] at h1
      rw [sum_range_succ, sum_range_succ (fun t => ∫ ω, b t ω ∂Pr - ∫ ω, b' t ω ∂Pr), sum_range_succ e]
      linarith
  simpa [hN, hbN] using key N
end Mean

/-! ### One shared linear memory -/

section Linear
variable {k W : Type*} [Fintype k] [DecidableEq k]

/-- Covariance of the memory after `t` episodes. -/
noncomputable def cov (v : ℝ) (P0 : Matrix k k ℝ) (φ : ℕ → k → ℝ) : ℕ → Matrix k k ℝ
  | 0 => P0
  | t + 1 => Belief.stepP v (φ t) (cov v P0 φ t)

/-- When the memory that is used at time `t` was taken. -/
noncomputable def fresh (v ℓ : ℝ) (P0 : Matrix k k ℝ) (φ : ℕ → k → ℝ) : ℕ → ℕ
  | 0 => 0
  | t + 1 => if Real.log (cov v P0 φ (fresh v ℓ P0 φ t)).det - Real.log (cov v P0 φ (t + 1)).det < ℓ then fresh v ℓ P0 φ t else t + 1

/-- Standard deviation of `x ⬝ᵥ θ`. -/
noncomputable def width (P : Matrix k k ℝ) (x : k → ℝ) : ℝ := √(x ⬝ᵥ P *ᵥ x)

variable {v ℓ X : ℝ} {P0 : Matrix k k ℝ} {φ : ℕ → k → ℝ} (hv : 0 < v) (hP : P0.PosDef)

lemma width_tri {P : Matrix k k ℝ} (hP : P.PosDef) (x y : k → ℝ) : width P x ≤ width P y + width P (x - y) := by
  have a := form_nonneg hP y
  have b := form_nonneg hP (x - y)
  have h := form_sq_le hP y (x - y)
  have h1 : y ⬝ᵥ P *ᵥ (x - y) ≤ width P y * width P (x - y) := by
    unfold width; rw [← Real.sqrt_mul a]; exact Real.le_sqrt_of_sq_le h
  refine (Real.sqrt_le_left (by unfold width; positivity)).2 ?_
  have e : x ⬝ᵥ P *ᵥ x = y ⬝ᵥ P *ᵥ y + 2 * (y ⬝ᵥ P *ᵥ (x - y)) + (x - y) ⬝ᵥ P *ᵥ (x - y) := by
    have hs := symm_form hP y (x - y)
    have : x = y + (x - y) := by abel
    conv_lhs => rw [this]
    rw [mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, hs]; ring
  have s1 : width P y ^ 2 = y ⬝ᵥ P *ᵥ y := Real.sq_sqrt a
  have s2 : width P (x - y) ^ 2 = (x - y) ⬝ᵥ P *ᵥ (x - y) := Real.sq_sqrt b
  nlinarith

include hv hP

lemma cov_pos : ∀ t, (cov v P0 φ t).PosDef
  | 0 => hP
  | t + 1 => Belief.stepP_posDef hv (cov_pos t)

lemma logdet_down (t : ℕ) : Real.log (cov v P0 φ (t + 1)).det + Real.log (1 + φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t / v) = Real.log (cov v P0 φ t).det :=
  logdet_step hv (cov_pos hv hP t)

lemma bit_nonneg (t : ℕ) : 0 ≤ Real.log (1 + φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t / v) :=
  Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (form_nonneg (cov_pos hv hP t) _) hv.le))

lemma bits (N : ℕ) : ∑ t ∈ range N, Real.log (1 + φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t / v) = Real.log P0.det - Real.log (cov v P0 φ N).det := by
  induction N with
  | zero => simp [cov]
  | succ n ih => rw [sum_range_succ, ih]; have := logdet_down (φ := φ) hv hP n; linarith

lemma bits_le [Nonempty k] {L : ℝ} (hL0 : 0 ≤ L) (hL : ∀ t, φ t ⬝ᵥ φ t ≤ L) (N : ℕ) : Real.log P0.det - Real.log (cov v P0 φ N).det ≤ room v L N P0 := by
  have h : ∀ n j, Real.log P0.det - Real.log (cov v P0 φ n).det + room v L j (cov v P0 φ n) ≤ room v L (j + n) P0 := by
    intro n
    induction n with
    | zero => intro j; simp [cov]
    | succ n ih =>
      intro j
      have h1 := room_step (φ := φ n) hv (hL n) (cov_pos (φ := φ) hv hP n) j
      have h2 := ih (j + 1)
      have h3 := logdet_down (φ := φ) hv hP n
      change room v L j (cov v P0 φ (n + 1)) + _ ≤ _ at h1
      rw [show j + (n + 1) = j + 1 + n by ring]; linarith
  have h1 := h N 0
  have h2 := room_nonneg hv hL0 (cov_pos (φ := φ) hv hP N) 0
  rw [zero_add] at h1; linarith

lemma fresh_le (t : ℕ) : fresh v ℓ P0 φ t ≤ t := by
  induction t with
  | zero => exact le_rfl
  | succ t ih => rw [fresh]; split_ifs <;> omega

lemma fresh_or (t : ℕ) : fresh v ℓ P0 φ (t + 1) = fresh v ℓ P0 φ t ∨ fresh v ℓ P0 φ (t + 1) = t + 1 := by
  rw [fresh]; split_ifs <;> simp

lemma fresh_old (hℓ : 0 < ℓ) (t : ℕ) : Real.log (cov v P0 φ (fresh v ℓ P0 φ t)).det - Real.log (cov v P0 φ t).det < ℓ := by
  cases t with
  | zero => simpa [fresh] using hℓ
  | succ t => rw [fresh]; split_ifs with h; exacts [h, by simpa using hℓ]

lemma fresh_ratio (t : ℕ) (x : k → ℝ) : (x ⬝ᵥ cov v P0 φ (fresh v ℓ P0 φ t) *ᵥ x) * (cov v P0 φ t).det ≤ (cov v P0 φ (fresh v ℓ P0 φ t)).det * (x ⬝ᵥ cov v P0 φ t *ᵥ x) := by
  induction t with
  | zero => exact (mul_comm _ _).le
  | succ t ih =>
    rw [fresh]; split_ifs
    · set P := cov v P0 φ t
      have hP' : P.PosDef := cov_pos hv hP t
      have h := step_form_ge (φ := φ t) hv hP' x
      have d := hP'.det_pos
      have d' := (Belief.stepP_posDef (φ := φ t) hv hP').det_pos
      have d0 := (cov_pos (φ := φ) hv hP (fresh v ℓ P0 φ t)).det_pos
      change _ * (Belief.stepP v (φ t) P).det ≤ _ * (x ⬝ᵥ Belief.stepP v (φ t) P *ᵥ x)
      refine le_of_mul_le_mul_right ?_ d
      nlinarith [mul_le_mul_of_nonneg_right ih d'.le, mul_le_mul_of_nonneg_left h d0.le]
    · exact (mul_comm _ _).le

lemma form_down (t : ℕ) (x : k → ℝ) : x ⬝ᵥ cov v P0 φ t *ᵥ x ≤ x ⬝ᵥ P0 *ᵥ x := by
  induction t with
  | zero => exact le_rfl
  | succ t ih => exact (Value.form_step_le hv (cov_pos hv hP t) x).trans ih

/-- A variance of the last refresh is at most `exp ℓ` times the one of today. -/
lemma stale_le (hℓ : 0 < ℓ) (t : ℕ) (x : k → ℝ) : x ⬝ᵥ cov v P0 φ (fresh v ℓ P0 φ t) *ᵥ x ≤ Real.exp ℓ * (x ⬝ᵥ cov v P0 φ t *ᵥ x) := by
  have d := (cov_pos (φ := φ) hv hP t).det_pos
  have d0 := (cov_pos (φ := φ) hv hP (fresh v ℓ P0 φ t)).det_pos
  have r1 : (cov v P0 φ (fresh v ℓ P0 φ t)).det ≤ Real.exp ℓ * (cov v P0 φ t).det := by
    have := Real.exp_le_exp.2 (fresh_old (φ := φ) hv hP hℓ t).le
    rwa [Real.exp_sub, Real.exp_log d0, Real.exp_log d, div_le_iff₀ d] at this
  exact le_of_mul_le_mul_right (((fresh_ratio hv hP t x).trans (mul_le_mul_of_nonneg_right r1 (form_nonneg (cov_pos hv hP t) x))).trans_eq (by ring)) d

lemma stale_form (hℓ : 0 < ℓ) (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (t : ℕ) :
    φ t ⬝ᵥ cov v P0 φ (fresh v ℓ P0 φ t) *ᵥ φ t ≤ Real.exp ℓ * ((v + X) * Real.log (1 + φ t ⬝ᵥ cov v P0 φ t *ᵥ φ t / v)) :=
  (stale_le hv hP hℓ t _).trans (mul_le_mul_of_nonneg_left (var_le_log hv (form_nonneg (cov_pos hv hP t) _) ((form_down hv hP t _).trans (hX t))) (Real.exp_pos _).le)

/-- The sum of the widths of the episodes on the own path. -/
theorem widths (hℓ : 0 < ℓ) (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (N : ℕ) :
    ∑ t ∈ range N, width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t) ≤ √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) := by
  refine Real.le_sqrt_of_sq_le ?_
  have h := sum_mul_sq_le_sq_mul_sq (range N) (fun _ => (1 : ℝ)) (fun t => width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t))
  simp only [one_mul, one_pow, sum_const, card_range, nsmul_eq_mul, mul_one] at h
  refine h.trans (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  rw [← bits hv hP, mul_sum, mul_sum]
  refine sum_le_sum fun t _ => ?_
  rw [width, Real.sq_sqrt (form_nonneg (cov_pos hv hP _) _)]
  exact stale_form hv hP hℓ hX t

/-- The number of phases. -/
theorem refreshes (N : ℕ) : ((range N).filter fun t => fresh v ℓ P0 φ (t + 1) = t + 1).card * ℓ ≤ Real.log P0.det - Real.log (cov v P0 φ N).det := by
  have h : ((range N).filter fun t => fresh v ℓ P0 φ (t + 1) = t + 1).card * ℓ ≤ Real.log P0.det - Real.log (cov v P0 φ (fresh v ℓ P0 φ N)).det := by
    induction N with
    | zero => simp only [range_zero, filter_empty, card_empty, Nat.cast_zero, zero_mul]; simp [fresh, cov]
    | succ n ih =>
      rw [range_add_one, filter_insert]
      by_cases hn : fresh v ℓ P0 φ (n + 1) = n + 1
      · rw [ite_eq_left hn, card_insert_of_notMem (by simp), hn]
        have h1 : ¬ Real.log (cov v P0 φ (fresh v ℓ P0 φ n)).det - Real.log (cov v P0 φ (n + 1)).det < ℓ := fun h => by
          rw [fresh, ite_eq_left h] at hn; have := fresh_le (ℓ := ℓ) (φ := φ) hv hP n; omega
        push_cast; linarith
      · rw [ite_eq_right hn, (fresh_or hv hP n).resolve_right hn]; exact ih
  have h1 : Real.log (cov v P0 φ N).det ≤ Real.log (cov v P0 φ (fresh v ℓ P0 φ N)).det := by
    have : ∀ m n, Real.log (cov v P0 φ (m + n)).det ≤ Real.log (cov v P0 φ m).det := fun m n => by
      induction n with
      | zero => exact le_rfl
      | succ n ih => have := logdet_down (φ := φ) hv hP (m + n); have := bit_nonneg (φ := φ) hv hP (m + n); rw [← add_assoc]; linarith
    obtain ⟨n, hn⟩ := Nat.exists_eq_add_of_le (fresh_le (ℓ := ℓ) (φ := φ) hv hP N)
    conv_lhs => rw [hn]
    exact this _ _
  linarith

omit hv hP

/-- Largest value to come that the memory of time `s` finds credible. -/
noncomputable def claim (β : ℝ) (P : ℕ → Matrix k k ℝ) (S : ℕ → k → ℝ) (ψ : ℕ → W → k → ℝ) (s t : ℕ) (a : W) : ℝ := ψ t a ⬝ᵥ S s + β * width (P s) (ψ t a)

/-- The memory is off by at most `β` widths in every direction, up to time `N`. -/
def Sure (β : ℝ) (P : ℕ → Matrix k k ℝ) (S : ℕ → k → ℝ) (θ : k → ℝ) (N : ℕ) : Prop := ∀ s ≤ N, ∀ x, |x ⬝ᵥ (S s - θ)| ≤ β * width (P s) x

/-- One life lived by the rule. `pick`: the want with the largest claim is followed. `close`: the pay to come `V` is linear in the features up to `ζ`. `wait`: an episode spent on the followed want lowers the pay to come of any other
by at most its own mean pay and `c`. `last`: nothing is to come at the end. -/
structure Lived (v ℓ β c ζ : ℝ) (P0 : Matrix k k ℝ) (θ : k → ℝ) (N : ℕ) (ψ : ℕ → W → k → ℝ) (φ : ℕ → k → ℝ) (V : ℕ → W → ℝ) (w : ℕ → W) (S : ℕ → k → ℝ) : Prop where
  pick : ∀ t a, claim β (cov v P0 φ) S ψ (fresh v ℓ P0 φ t) t a ≤ claim β (cov v P0 φ) S ψ (fresh v ℓ P0 φ t) t (w t)
  close : ∀ t a, V t a ≤ ψ t a ⬝ᵥ θ + ζ
  wait : ∀ t a, V t a - V (t + 1) a ≤ (ψ t (w t) - ψ (t + 1) (w t)) ⬝ᵥ θ + c
  last : ∀ a, ψ N a = 0

/-- What the state of the followed want did in episode `t` that `ψ` had not foreseen, in features of the pay to come. -/
def jump (ψ : ℕ → W → k → ℝ) (φ : ℕ → k → ℝ) (w : ℕ → W) (t : ℕ) : k → ℝ := ψ t (w t) - ψ (t + 1) (w t) - φ t

/-- What jumps cost: their worth, of either sign, and two widths. -/
noncomputable def jumps (v ℓ β : ℝ) (P0 : Matrix k k ℝ) (θ : k → ℝ) (ψ : ℕ → W → k → ℝ) (φ : ℕ → k → ℝ) (w : ℕ → W) (N : ℕ) : ℝ :=
  ∑ t ∈ range N, (jump ψ φ w t ⬝ᵥ θ + 2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (jump ψ φ w t))

variable {β c ζ : ℝ} {θ : k → ℝ} {N : ℕ} {ψ : ℕ → W → k → ℝ} {V : ℕ → W → ℝ} {w : ℕ → W} {S : ℕ → k → ℝ}

/-- **What one life loses** to staying with want `a`, whatever pay `r` came. -/
theorem life (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (h : Lived v ℓ β c ζ P0 θ N ψ φ V w S) (sure : Sure β (cov v P0 φ) S θ N) (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (r : ℕ → ℝ) (a : W) :
    V 0 a - ∑ t ∈ range N, r t ≤ ∑ t ∈ range N, (φ t ⬝ᵥ θ - r t) + ζ + 2 * β * √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) + jumps v ℓ β P0 θ ψ φ w N
      + ∑ t ∈ range N, broken (claim β (cov v P0 φ) S ψ) V w (fresh v ℓ P0 φ) c ζ a t := by
  have hw := widths (φ := φ) hv hP hℓ hX N
  have hp := phases (U := claim β (cov v P0 φ) S ψ) (V := V) (w := w) (τ := fresh v ℓ P0 φ) (g := fun t => (ψ t (w t) - ψ (t + 1) (w t)) ⬝ᵥ θ) (ε := fun _ => 0)
    (N := N) (err := fun t => 2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t) + 2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (jump ψ φ w t)) (c := c) (ζ := ζ) a rfl (fresh_or hv hP)
    (fun t b => by rw [add_zero]; exact h.pick t b) (fun t ht => ?_) (fun t ht _ => ?_) (fun t => h.wait t a) (fun t => by unfold width; positivity) (fun _ => le_rfl)
  · have e : claim β (cov v P0 φ) S ψ (fresh v ℓ P0 φ N) N (w N) = 0 := by simp [claim, h.last, width]
    have e1 : ∀ t, (ψ t (w t) - ψ (t + 1) (w t)) ⬝ᵥ θ = φ t ⬝ᵥ θ + jump ψ φ w t ⬝ᵥ θ := fun t => by rw [← add_dotProduct, jump]; congr 1; abel
    simp only [e1, sum_add_distrib, sum_const_zero] at hp
    rw [e, ← mul_sum] at hp
    have := mul_le_mul_of_nonneg_left hw (by positivity : 0 ≤ 2 * β)
    rw [sum_sub_distrib, jumps, sum_add_distrib]
    linarith
  · set s := fresh v ℓ P0 φ t
    have hs := (fresh_le (ℓ := ℓ) (φ := φ) hv hP t).trans ht.le
    have h1 := (abs_le.1 (sure s hs (φ t))).2
    have h3 := (abs_le.1 (sure s hs (jump ψ φ w t))).2
    have hC := cov_pos (φ := φ) hv hP s
    have e : ψ t (w t) - ψ (t + 1) (w t) = φ t + jump ψ φ w t := by rw [jump]; abel
    have h2 := mul_le_mul_of_nonneg_left (width_tri hC (ψ t (w t)) (ψ (t + 1) (w t))) hβ
    have h4 := mul_le_mul_of_nonneg_left (width_tri hC (φ t + jump ψ φ w t) (φ t)) hβ
    rw [add_sub_cancel_left] at h4
    rw [e] at h2 ⊢
    rw [dotProduct_sub] at h1 h3
    have e2 : ψ t (w t) ⬝ᵥ S s = ψ (t + 1) (w t) ⬝ᵥ S s + φ t ⬝ᵥ S s + jump ψ φ w t ⬝ᵥ S s := by rw [← add_dotProduct, ← add_dotProduct, jump]; congr 1; abel
    simp only [claim, add_dotProduct]; linarith
  · have h1 := (abs_le.1 (sure t ht (ψ t a))).1
    have h2 := h.close t a
    rw [dotProduct_sub] at h1
    simp only [claim]; linarith

/-- Against a want `a` that is the best one at a refresh, the broken promise is at most two widths of the pay to come of the want that was followed, and `2 ζ`. -/
theorem broken_le (hv : 0 < v) (hP : P0.PosDef) (hβ : 0 ≤ β) {φ : ℕ → k → ℝ} (sure : Sure β (cov v P0 φ) S θ N) {a : W} {t : ℕ} (ht : t < N) (hc : 0 ≤ c) (hζ : 0 ≤ ζ)
    (best : ψ (t + 1) (w t) ⬝ᵥ θ ≤ V (t + 1) a + ζ) :
    broken (claim β (cov v P0 φ) S ψ) V w (fresh v ℓ P0 φ) c ζ a t ≤ min (((t + 1 : ℕ) - (fresh v ℓ P0 φ t : ℕ) : ℝ) * c) (2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (ψ (t + 1) (w t)) + 2 * ζ) := by
  have hf := fresh_le (ℓ := ℓ) (φ := φ) hv hP t
  have h1 := (abs_le.1 (sure _ (hf.trans ht.le) (ψ (t + 1) (w t)))).2
  rw [dotProduct_sub] at h1
  unfold broken
  split_ifs
  · refine min_le_min le_rfl ?_
    simp only [claim]; linarith
  · have : (fresh v ℓ P0 φ t : ℝ) ≤ (t + 1 : ℕ) := by exact_mod_cast hf.trans (Nat.le_succ t)
    exact le_min (mul_nonneg (sub_nonneg.2 this) hc) (by unfold width; positivity)

/-- The same with the largest broken promise `D` and with `room`, which does not depend on the course. -/
theorem life_rate [Nonempty k] {L D : ℝ} (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (h : Lived v ℓ β c ζ P0 θ N ψ φ V w S) (sure : Sure β (cov v P0 φ) S θ N)
    (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (hL0 : 0 ≤ L) (hL : ∀ t, φ t ⬝ᵥ φ t ≤ L) (hD0 : 0 ≤ D) (a : W) (hD : ∀ t < N, broken (claim β (cov v P0 φ) S ψ) V w (fresh v ℓ P0 φ) c ζ a t ≤ D) (r : ℕ → ℝ) :
    V 0 a - ∑ t ∈ range N, r t ≤ ∑ t ∈ range N, (φ t ⬝ᵥ θ - r t) + ζ + 2 * β * √(N * (Real.exp ℓ * ((v + X) * room v L N P0))) + jumps v ℓ β P0 θ ψ φ w N + room v L N P0 / ℓ * D := by
  have hl := life hv hP hℓ hβ h sure hX r a
  have hJ := bits_le (φ := φ) hv hP hL0 hL N
  have hX0 : 0 ≤ X := (form_nonneg hP _).trans (hX 0)
  have h1 : ∑ t ∈ range N, broken (claim β (cov v P0 φ) S ψ) V w (fresh v ℓ P0 φ) c ζ a t ≤ room v L N P0 / ℓ * D := by
    calc _ ≤ ∑ t ∈ range N, if fresh v ℓ P0 φ (t + 1) = t + 1 then D else 0 := sum_le_sum fun t ht => by
          split_ifs with hn
          · exact hD t (mem_range.1 ht)
          · exact (ite_eq_right hn).le
      _ = ((range N).filter fun t => fresh v ℓ P0 φ (t + 1) = t + 1).card * D := by rw [← sum_filter, sum_const, nsmul_eq_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_right ((le_div_iff₀ hℓ).2 ((refreshes hv hP N).trans hJ)) hD0
  have h2 : √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) ≤ √(N * (Real.exp ℓ * ((v + X) * room v L N P0))) :=
    Real.sqrt_le_sqrt (by gcongr)
  have := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 2 * β)
  linarith

/-! ### Giving up, and the prior -/

variable (hv : 0 < v) (hP : P0.PosDef)
include hv hP

lemma prec (t : ℕ) (u : k → ℝ) : u ⬝ᵥ (cov v P0 φ t)⁻¹ *ᵥ u = u ⬝ᵥ P0⁻¹ *ᵥ u + ∑ j ∈ range t, (φ j ⬝ᵥ u) ^ 2 / v := by
  induction t with
  | zero => simp [cov]
  | succ t ih =>
    change u ⬝ᵥ (Belief.stepP v (φ t) (cov v P0 φ t))⁻¹ *ᵥ u = _
    rw [Belief.stepP_inv hv (cov_pos hv hP t), add_mulVec, dotProduct_add, ih, sum_range_succ, smul_mulVec, dotProduct_smul, vecMulVec_mulVec]
    simp [dotProduct_smul, dotProduct_comm u (φ t), sq]; ring

/-- After `n` practices with one and the same feature its variance is at most `v / n`, whatever else was practised. -/
theorem own_width (t : ℕ) (x : k → ℝ) : (x ⬝ᵥ cov v P0 φ t *ᵥ x) * ((range t).filter fun j => φ j = x).card ≤ v := by
  have hC := cov_pos (φ := φ) hv hP t
  set P := cov v P0 φ t
  have q := form_nonneg hC x
  have h := prec (φ := φ) hv hP t (P *ᵥ x)
  have hu : IsUnit P.det := isUnit_iff_ne_zero.2 hC.det_pos.ne'
  have e : P *ᵥ x ⬝ᵥ P⁻¹ *ᵥ (P *ᵥ x) = x ⬝ᵥ P *ᵥ x := by rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec, dotProduct_comm]
  have h0 := form_nonneg hP.inv (P *ᵥ x)
  have h1 : ((range t).filter fun j => φ j = x).card * ((x ⬝ᵥ P *ᵥ x) ^ 2 / v) ≤ ∑ j ∈ range t, (φ j ⬝ᵥ P *ᵥ x) ^ 2 / v := by
    rw [← nsmul_eq_mul, ← sum_const, sum_filter]
    refine sum_le_sum fun j _ => ?_
    split_ifs with hj
    · rw [hj]
    · positivity
  rw [show (cov v P0 φ t)⁻¹ = P⁻¹ from rfl, e] at h
  have h2 : ((range t).filter fun j => φ j = x).card * ((x ⬝ᵥ P *ᵥ x) ^ 2 / v) ≤ x ⬝ᵥ P *ᵥ x := by linarith
  rcases q.eq_or_lt with h3 | h3
  · rw [← h3, zero_mul]; exact hv.le
  · refine le_of_mul_le_mul_right ?_ h3
    have := mul_le_mul_of_nonneg_right h2 hv.le
    rw [mul_assoc, div_mul_cancel₀ _ hv.ne'] at this
    nlinarith

/-- **Giving up.** Staying with `a` pays `x ⬝ᵥ θ` per episode for `n` more episodes, and a rival claims at least `n * q0`. If `a` is still followed at time `t`, on the memory of the last refresh, then it has been
practised at most `4 β² v exp ℓ / (q0 - x ⬝ᵥ θ)²` times before. `n` is not in the bound. -/
theorem gives_up {S : ℕ → k → ℝ} (hℓ : 0 < ℓ) (sure : Sure β (cov v P0 φ) S θ N) {t : ℕ} (ht : t ≤ N) {n q0 : ℝ} (hn : 0 < n) {x : k → ℝ} {a b : W}
    (ha : ψ t a = n • x) (hb : n * q0 ≤ claim β (cov v P0 φ) S ψ (fresh v ℓ P0 φ t) t b)
    (pick : claim β (cov v P0 φ) S ψ (fresh v ℓ P0 φ t) t b ≤ claim β (cov v P0 φ) S ψ (fresh v ℓ P0 φ t) t a) (hq : x ⬝ᵥ θ ≤ q0) :
    ((range t).filter fun j => φ j = x).card * (q0 - x ⬝ᵥ θ) ^ 2 ≤ 4 * β ^ 2 * v * Real.exp ℓ := by
  have hs := (fresh_le (ℓ := ℓ) (φ := φ) hv hP t).trans ht
  have r := stale_le hv hP hℓ (φ := φ) t x
  set s := fresh v ℓ P0 φ t
  set P := cov v P0 φ s
  have q := form_nonneg (cov_pos (φ := φ) hv hP s) x
  have e : claim β (cov v P0 φ) S ψ s t a = n * (x ⬝ᵥ S s + β * width P x) := by
    have : width P (n • x) = n * width P x := by
      unfold width
      rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, Real.sqrt_mul (by positivity), Real.sqrt_mul_self hn.le]
    rw [claim, ha, smul_dotProduct, smul_eq_mul, this]; ring
  have h1 := (abs_le.1 (sure s hs x)).2
  rw [dotProduct_sub] at h1
  have h2 : q0 ≤ x ⬝ᵥ S s + β * width P x := le_of_mul_le_mul_left (hb.trans (pick.trans_eq e)) hn
  have h3 : q0 - x ⬝ᵥ θ ≤ 2 * β * width P x := by change _ ≤ β * width P x at h1; linarith
  have h4 : (q0 - x ⬝ᵥ θ) ^ 2 ≤ (2 * β * width P x) ^ 2 := pow_le_pow_left₀ (sub_nonneg.2 hq) h3 2
  have h5 : width P x ^ 2 = x ⬝ᵥ P *ᵥ x := Real.sq_sqrt q
  have h6 := own_width (φ := φ) hv hP t x
  calc _ ≤ ((range t).filter fun j => φ j = x).card * (2 * β * width P x) ^ 2 := by gcongr
    _ = 4 * β ^ 2 * (((range t).filter fun j => φ j = x).card * (x ⬝ᵥ P *ᵥ x)) := by rw [mul_pow, h5]; ring
    _ ≤ 4 * β ^ 2 * (((range t).filter fun j => φ j = x).card * (Real.exp ℓ * (x ⬝ᵥ cov v P0 φ t *ᵥ x))) := by gcongr
    _ = 4 * β ^ 2 * Real.exp ℓ * ((x ⬝ᵥ cov v P0 φ t *ᵥ x) * ((range t).filter fun j => φ j = x).card) := by ring
    _ ≤ 4 * β ^ 2 * Real.exp ℓ * v := by gcongr
    _ = _ := by ring

/-- The same for the whole life, last practice included: want `a` with steady pay `x ⬝ᵥ θ` beside a want `b` with steady pay `y ⬝ᵥ θ`. -/
theorem tries_le (hℓ : 0 < ℓ) (h : Lived v ℓ β c ζ P0 θ N ψ φ V w S) (sure : Sure β (cov v P0 φ) S θ N) {a b : W} {x y : k → ℝ} (hx : ∀ t < N, w t = a → φ t = x)
    (ha : ∀ t ≤ N, ψ t a = ((N : ℝ) - t) • x) (hb : ∀ t ≤ N, ψ t b = ((N : ℝ) - t) • y) (hq : x ⬝ᵥ θ ≤ y ⬝ᵥ θ) :
    ((range N).filter fun t => w t = a).card * (y ⬝ᵥ θ - x ⬝ᵥ θ) ^ 2 ≤ 4 * β ^ 2 * v * Real.exp ℓ + (y ⬝ᵥ θ - x ⬝ᵥ θ) ^ 2 := by
  set T := (range N).filter fun t => w t = a with hT
  rcases T.eq_empty_or_nonempty with h0 | h0
  · rw [h0]; simp only [card_empty, Nat.cast_zero, zero_mul]; positivity
  have hm := T.max'_mem h0
  set t := T.max' h0
  obtain ⟨h1, h2⟩ := mem_filter.1 hm
  have h1 := mem_range.1 h1
  have hs := (fresh_le (ℓ := ℓ) (φ := φ) hv hP t).trans h1.le
  have hn : (0 : ℝ) < N - t := sub_pos.2 (by exact_mod_cast h1)
  have g := gives_up (φ := φ) hv hP hℓ sure h1.le hn (ha t h1.le) (q0 := y ⬝ᵥ θ) (b := b) (by
      have h3 := (abs_le.1 (sure _ hs (ψ t b))).1
      rw [dotProduct_sub, hb t h1.le, smul_dotProduct _ y θ, smul_eq_mul, ← hb t h1.le] at h3
      simp only [claim]; linarith) (by have := h.pick t b; rwa [h2] at this) hq
  have hc : T.card ≤ ((range t).filter fun j => φ j = x).card + 1 := by
    rw [← card_erase_add_one hm]
    refine Nat.succ_le_succ (card_le_card fun j hj => ?_)
    obtain ⟨h3, h4⟩ := mem_erase.1 hj
    obtain ⟨h5, h6⟩ := mem_filter.1 h4
    have h5 := mem_range.1 h5
    refine mem_filter.2 ⟨mem_range.2 (lt_of_le_of_ne (T.le_max' j h4) h3), ?_⟩
    exact hx j h5 h6
  have hc' : (T.card : ℝ) ≤ ((range t).filter fun j => φ j = x).card + 1 := by exact_mod_cast hc
  nlinarith [mul_le_mul_of_nonneg_right hc' (sq_nonneg (y ⬝ᵥ θ - x ⬝ᵥ θ))]

/-- The covariance along a direction that nothing was seen of stays the prior's. -/
theorem untouched {x : k → ℝ} {t : ℕ} (h : ∀ j < t, φ j ⬝ᵥ P0 *ᵥ x = 0) : cov v P0 φ t *ᵥ x = P0 *ᵥ x := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have h1 := ih fun j hj => h j (by omega)
    change Belief.stepP v (φ t) (cov v P0 φ t) *ᵥ x = _
    have e : Belief.stepP v (φ t) (cov v P0 φ t) = cov v P0 φ t - vecMulVec (Belief.gain v (cov v P0 φ t) (φ t)) (φ t ᵥ* cov v P0 φ t) := by
      rw [Belief.stepP, Belief.kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul]; ext; simp [vecMulVec_apply]
    rw [e, sub_mulVec, vecMulVec_mulVec, ← dotProduct_mulVec, h1, h t (by omega)]
    simp
end Linear

/-! ### The memory is sure along the whole life -/

section Chance
variable {k Ω : Type*} [Fintype k] [DecidableEq k] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ}

/-- The maximal inequality for a quantity that does not rise in the mean. (Ville.) -/
theorem ville {M : ℕ → Ω → ℝ≥0∞} (hM : ∀ t, Measurable[ℱ t] (M t)) (fall : ∀ t A, MeasurableSet[ℱ t] A → ∫⁻ ω in A, M (t + 1) ω ∂Pr ≤ ∫⁻ ω in A, M t ω ∂Pr)
    (c : ℝ≥0∞) (n : ℕ) : c * Pr {ω | ∃ t ≤ n, c ≤ M t ω} ≤ ∫⁻ ω, M 0 ω ∂Pr := by
  have hs : ∀ t, MeasurableSet[ℱ t] {ω | c ≤ M t ω} := fun t => by
    let _ : MeasurableSpace Ω := ℱ t
    exact measurableSet_le measurable_const (hM t)
  have hH : ∀ n, MeasurableSet[ℱ n] {ω | ∃ t ≤ n, c ≤ M t ω} := fun n => by
    have : {ω | ∃ t ≤ n, c ≤ M t ω} = ⋃ t ∈ (Set.Iic n : Set ℕ), {ω : Ω | c ≤ M t ω} := by ext; simp
    rw [this]
    exact MeasurableSet.biUnion (Set.to_countable _) fun t ht => ℱ.mono ht _ (hs t)
  have key : ∀ n, c * Pr {ω | ∃ t ≤ n, c ≤ M t ω} + ∫⁻ ω in {ω | ∃ t ≤ n, c ≤ M t ω}ᶜ, M n ω ∂Pr ≤ ∫⁻ ω, M 0 ω ∂Pr := by
    intro n
    induction n with
    | zero =>
      have h0 := ℱ.le 0 _ (hH 0)
      have h1 : c * Pr {ω | ∃ t ≤ 0, c ≤ M t ω} ≤ ∫⁻ ω in {ω | ∃ t ≤ 0, c ≤ M t ω}, M 0 ω ∂Pr := by
        rw [← setLIntegral_const]
        refine setLIntegral_mono' h0 fun ω hω => ?_
        obtain ⟨t, ht, h⟩ := hω
        obtain rfl : t = 0 := by omega
        exact h
      exact (add_le_add h1 le_rfl).trans (lintegral_add_compl (M 0) h0).le
    | succ n ih =>
      set A := {ω | ∃ t ≤ n, c ≤ M t ω} with hA
      set B := {ω | c ≤ M (n + 1) ω} with hB
      have mA := ℱ.le _ _ (hH n)
      have mB := ℱ.le _ _ (hs (n + 1))
      have e : {ω | ∃ t ≤ n + 1, c ≤ M t ω} = A ∪ (Aᶜ ∩ B) := by
        ext ω
        simp only [hA, hB, Set.mem_ofPred_eq, Set.mem_union, Set.mem_inter_iff, Set.mem_compl_iff]
        constructor
        · rintro ⟨t, ht, h⟩
          by_cases h1 : ∃ t ≤ n, c ≤ M t ω
          · exact Or.inl h1
          · refine Or.inr ⟨h1, ?_⟩
            rcases Nat.le_succ_iff.1 ht with h2 | rfl
            · exact absurd ⟨t, h2, h⟩ h1
            · exact h
        · rintro (⟨t, ht, h⟩ | ⟨-, h⟩)
          · exact ⟨t, by omega, h⟩
          · exact ⟨n + 1, le_rfl, h⟩
      have e2 : (A ∪ (Aᶜ ∩ B))ᶜ = Aᶜ \ B := by ext; simp; tauto
      rw [e, e2, measure_union (Set.disjoint_left.2 (by intro ω h h'; exact h'.1 h)) (mA.compl.inter mB), mul_add, add_assoc]
      refine le_trans (add_le_add le_rfl ?_) ih
      refine le_trans ?_ (fall n _ (hH n).compl)
      rw [← lintegral_inter_add_sdiff (M (n + 1)) Aᶜ mB]
      refine add_le_add ?_ le_rfl
      rw [← setLIntegral_const]
      exact setLIntegral_mono' (mA.compl.inter mB) fun ω hω => hω.2
  exact le_self_add.trans (key n)

noncomputable def score (P : Matrix k k ℝ) (S θ : k → ℝ) : ℝ := Real.exp (Belief.energy P S θ / 2) * √P.det

lemma score_step {v : ℝ} (hv : 0 < v) {P : Matrix k k ℝ} (hP : P.PosDef) (φ S θ : k → ℝ) :
    ∫⁻ y, ENNReal.ofReal (score (Belief.stepP v φ P) (S + (y - φ ⬝ᵥ S) • Belief.gain v P φ) θ) * ENNReal.ofReal (Belief.normal (φ ⬝ᵥ θ) v y) = ENNReal.ofReal (score P S θ) := by
  have hs := Belief.spread_pos (φ := φ) hv hP
  have hp : ∀ {P : Matrix k k ℝ} (_ : P.PosDef) (S), 0 < Belief.normalVec P S θ ∧ score P S θ = (√(2 * Real.pi) ^ Fintype.card k)⁻¹ / Belief.normalVec P S θ := fun {P} hP S => by
    have := Real.sqrt_pos.2 hP.det_pos
    have h2 : 0 < √(2 * Real.pi) := by positivity
    refine ⟨by unfold Belief.normalVec; positivity, ?_⟩
    unfold score Belief.normalVec
    rw [neg_div, Real.exp_neg]; field_simp
  have h : ∀ y, score (Belief.stepP v φ P) (S + (y - φ ⬝ᵥ S) • Belief.gain v P φ) θ * Belief.normal (φ ⬝ᵥ θ) v y = score P S θ * Belief.normal (φ ⬝ᵥ S) (Belief.spread v P φ) y := fun y => by
    obtain ⟨a, b⟩ := hp (Belief.stepP_posDef (φ := φ) hv hP) (S + (y - φ ⬝ᵥ S) • Belief.gain v P φ)
    obtain ⟨a', b'⟩ := hp hP S
    have := Belief.normal_step (φ := φ) hv hP S θ y
    rw [b, b']; field_simp; linarith
  have s0 : ∀ {P : Matrix k k ℝ} (S), 0 ≤ score P S θ := fun S => by unfold score; positivity
  simp_rw [← ENNReal.ofReal_mul (s0 _), h, ENNReal.ofReal_mul (s0 S)]
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, ← ofReal_integral_eq_lintegral_ofReal (Belief.normal_integral _ hs).1 (ae_of_all _ fun y => Value.normal_nonneg' _ _ _),
    (Belief.normal_integral _ hs).2]
  simp

/-- Mean of the memory after `t` episodes with features `φ` and pays `y`. -/
noncomputable def center (v : ℝ) (P0 : Matrix k k ℝ) (S0 : k → ℝ) (φ : ℕ → k → ℝ) (y : ℕ → ℝ) : ℕ → k → ℝ
  | 0 => S0
  | t + 1 => center v P0 S0 φ y t + (y t - φ t ⬝ᵥ center v P0 S0 φ y t) • Belief.gain v (cov v P0 φ t) (φ t)

variable {v : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} (hv : 0 < v) (hP : P0.PosDef)

/-- Errors that are no noise move the memory by little. -/
lemma leak {φ : ℕ → k → ℝ} {e : ℕ → ℝ} {η : ℝ} (hv : 0 < v) (hP : P0.PosDef) (he : ∀ t, |e t| ≤ η) (t : ℕ) : Belief.energy (cov v P0 φ t) (center v P0 0 φ e t) 0 ≤ t * (η ^ 2 / v) := by
  induction t with
  | zero => simp [Belief.energy, center]
  | succ t ih =>
    have hC := cov_pos (φ := φ) hv hP t
    have h := Belief.bayes_step (φ := φ t) hv hC (center v P0 0 φ e t) 0 (e t)
    have h1 : 0 ≤ (Belief.spread v (cov v P0 φ t) (φ t))⁻¹ * (e t - φ t ⬝ᵥ center v P0 0 φ e t) ^ 2 := mul_nonneg (inv_nonneg.2 (Belief.spread_pos hv hC).le) (sq_nonneg _)
    have h2 : e t ^ 2 ≤ η ^ 2 := sq_le_sq' (abs_le.1 (he t)).1 (abs_le.1 (he t)).2
    have h3 := div_le_div_of_nonneg_right h2 hv.le
    rw [dotProduct_zero, sub_zero, inv_mul_eq_div] at h
    change Belief.energy (Belief.stepP v (φ t) (cov v P0 φ t)) _ 0 ≤ _
    simp only [center]; push_cast; linarith

lemma center_add {φ : ℕ → k → ℝ} {y e : ℕ → ℝ} (t : ℕ) : center v P0 S0 φ (fun t => y t + e t) t = center v P0 S0 φ y t + center v P0 0 φ e t := by
  induction t with
  | zero => simp [center]
  | succ t ih =>
    simp only [center, ih, dotProduct_add]
    ext i; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring

lemma off_le {P : Matrix k k ℝ} (hP : P.PosDef) (S θ x : k → ℝ) : |x ⬝ᵥ (S - θ)| ≤ √(Belief.energy P S θ) * width P x := by
  have hu : IsUnit P.det := isUnit_iff_ne_zero.2 hP.det_pos.ne'
  have h := form_sq_le hP x (P⁻¹ *ᵥ (S - θ))
  rw [mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec] at h
  have e : P⁻¹ *ᵥ (S - θ) ⬝ᵥ (S - θ) = Belief.energy P S θ := by
    rw [Belief.energy, ← neg_sub S θ, mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg, dotProduct_comm]
  rw [e] at h
  unfold width
  rw [← Real.sqrt_mul (by rw [← e, ← dotProduct_comm]; exact form_nonneg hP.inv _)]
  exact Real.abs_le_sqrt (h.trans_eq (mul_comm _ _))

/-- `y` is pay with normal noise around `φ ⬝ᵥ θ`, given all that was known when the episode was over but for the noise. -/
def Noisy (Pr : Measure Ω) (𝒢 : ℕ → MeasurableSpace Ω) (v : ℝ) (θ : k → ℝ) (φ : Ω → ℕ → k → ℝ) (y : Ω → ℕ → ℝ) : Prop :=
  ∀ t (F : Ω → ℝ → ℝ≥0∞), Measurable[(𝒢 t).prod (borel ℝ)] (Function.uncurry F) →
    ∫⁻ ω, F ω (y ω t) ∂Pr = ∫⁻ ω, (∫⁻ x : ℝ, F ω x * ENNReal.ofReal (Belief.normal (φ ω t ⬝ᵥ θ) v x)) ∂Pr

lemma push_noise {X : Type*} [MeasurableSpace X] {g : Ω → X} (mg : Measurable g) {u : Ω → ℝ} (mu : Measurable u) (ind : IndepFun g u Pr)
    (law : Pr.map u = volume.withDensity fun x => ENNReal.ofReal (Belief.normal 0 v x)) {m : X → ℝ} (mm : Measurable m) {F : X → ℝ → ℝ≥0∞} (hF : Measurable (Function.uncurry F)) :
    ∫⁻ ω, F (g ω) (m (g ω) + u ω) ∂Pr = ∫⁻ ω, (∫⁻ x, F (g ω) x * ENNReal.ofReal (Belief.normal (m (g ω)) v x)) ∂Pr := by
  have hl := (indepFun_iff_map_prod_eq_prod_map_map mg.aemeasurable mu.aemeasurable).1 ind
  have mG : Measurable fun p : X × ℝ => F p.1 (m p.1 + p.2) := hF.comp (measurable_fst.prodMk ((mm.comp measurable_fst).add measurable_snd))
  have mn : Measurable fun x => ENNReal.ofReal (Belief.normal 0 v x) := by unfold Belief.normal; fun_prop
  have h2 : ∀ a, ∫⁻ x, F a (m a + x) ∂(Pr.map u) = ∫⁻ x, F a x * ENNReal.ofReal (Belief.normal (m a) v x) := fun a => by
    have mFa : Measurable (F a) := hF.comp measurable_prodMk_left
    rw [law, lintegral_withDensity_eq_lintegral_mul _ mn (g := fun x => F a (m a + x)) (mFa.comp (measurable_const.add measurable_id)),
      ← lintegral_add_left_eq_self (fun x => F a x * ENNReal.ofReal (Belief.normal (m a) v x)) (m a)]
    refine lintegral_congr fun x => ?_
    simp only [Pi.mul_apply, Belief.normal, sub_zero, add_sub_cancel_left]
    exact mul_comm _ _
  have : IsProbabilityMeasure (Pr.map u) := ⟨by rw [Measure.map_apply mu .univ, Set.preimage_univ, measure_univ]⟩
  rw [← lintegral_map (f := fun p : X × ℝ => F p.1 (m p.1 + p.2)) mG (mg.prodMk mu), hl, lintegral_prod _ mG.aemeasurable]
  simp_rw [h2]
  have m2 : Measurable fun a => ∫⁻ x, F a x * ENNReal.ofReal (Belief.normal (m a) v x) := by simp_rw [← h2]; exact mG.lintegral_prod_right'
  exact lintegral_map m2 mg

/-- `Noisy` holds when the pay is `φ ⬝ᵥ θ` plus a normal draw independent of what was known. -/
theorem noisy_of_indep {𝒢 : ℕ → MeasurableSpace Ω} (h𝒢 : ∀ t, 𝒢 t ≤ mΩ) {φ : Ω → ℕ → k → ℝ} (mφ : ∀ t, Measurable[𝒢 t] fun ω => φ ω t) {u : ℕ → Ω → ℝ} (mu : ∀ t, Measurable (u t))
    (ind : ∀ t, @IndepFun Ω Ω ℝ mΩ (𝒢 t) _ id (u t) Pr) (law : ∀ t, Pr.map (u t) = volume.withDensity fun x => ENNReal.ofReal (Belief.normal 0 v x)) :
    Noisy Pr 𝒢 v θ φ fun ω t => φ ω t ⬝ᵥ θ + u t ω := fun t F hF =>
  @push_noise Ω mΩ Pr _ v Ω (𝒢 t) id (measurable_id'' (h𝒢 t)) (u t) (mu t) (ind t) (law t) (fun ω => φ ω t ⬝ᵥ θ)
    (by let _ : MeasurableSpace Ω := 𝒢 t; exact meas_dot (mφ t) measurable_const) F hF

/-- The distance of the memory from a fixed world is small at all times at once, but for chance `δ`. -/
theorem sure_life [Nonempty k] {𝒢 : ℕ → MeasurableSpace Ω} (h𝒢 : ∀ t, ℱ t ≤ 𝒢 t) {φ : Ω → ℕ → k → ℝ} {y : Ω → ℕ → ℝ}
    (mφ : ∀ t, Measurable[𝒢 t] fun ω => φ ω t) (mφ' : ∀ t, Measurable[ℱ (t + 1)] fun ω => φ ω t) (my : ∀ t, Measurable[ℱ (t + 1)] fun ω => y ω t) (hv : 0 < v) (hP : P0.PosDef)
    (noise : Noisy Pr 𝒢 v θ φ y) {δ : ℝ} (hδ : 0 < δ) (n : ℕ) :
    Pr {ω | ∃ t ≤ n, Belief.energy P0 S0 θ + (Real.log P0.det - Real.log (cov v P0 (φ ω) t).det) + 2 * Real.log (1 / δ) ≤ Belief.energy (cov v P0 (φ ω) t) (center v P0 S0 (φ ω) (y ω) t) θ} ≤ ENNReal.ofReal δ := by
  have mC : ∀ t, Measurable[ℱ t] fun ω => cov v P0 (φ ω) t := by
    intro t
    induction t with
    | zero => exact measurable_const
    | succ t ih =>
      let _ : MeasurableSpace Ω := ℱ (t + 1)
      have h1 : Measurable fun ω => cov v P0 (φ ω) t := ih.mono (ℱ.mono (Nat.le_succ t)) le_rfl
      exact meas_kda (fun i => meas_gain v h1 (mφ' t) i) (mφ' t) measurable_const h1
  have mS : ∀ t, Measurable[ℱ t] fun ω => center v P0 S0 (φ ω) (y ω) t := by
    intro t
    induction t with
    | zero => exact measurable_const
    | succ t ih =>
      let _ : MeasurableSpace Ω := ℱ (t + 1)
      have h1 : Measurable fun ω => cov v P0 (φ ω) t := (mC t).mono (ℱ.mono (Nat.le_succ t)) le_rfl
      have h2 : Measurable fun ω => center v P0 S0 (φ ω) (y ω) t := ih.mono (ℱ.mono (Nat.le_succ t)) le_rfl
      refine measurable_pi_iff.2 fun i => ?_
      exact ((measurable_pi_apply i).comp h2).add (((my t).sub (meas_dot (mφ' t) h2)).mul (meas_gain v h1 (mφ' t) i))
  have ms : ∀ {X : Type _} [MeasurableSpace X] {P : X → Matrix k k ℝ} {S : X → k → ℝ}, Measurable P → Measurable S → Measurable fun x => ENNReal.ofReal (score (P x) (S x) θ) := fun h1 h2 =>
    (((Real.measurable_exp.comp ((meas_dot (measurable_const.sub h2) (meas_mulVec (meas_inv h1) (measurable_const.sub h2))).div_const 2)).mul (meas_det h1).sqrt)).ennreal_ofReal
  have hv' := ville (Pr := Pr) (ℱ := ℱ) (M := fun t ω => ENNReal.ofReal (score (cov v P0 (φ ω) t) (center v P0 S0 (φ ω) (y ω) t) θ))
    (fun t => by let _ : MeasurableSpace Ω := ℱ t; exact ms (mC t) (mS t)) (fun t A hA => ?_) (ENNReal.ofReal (score P0 S0 θ / δ)) n
  · have s0 : 0 < score P0 S0 θ := by have := hP.det_pos; unfold score; positivity
    have h1 : ∫⁻ ω, ENNReal.ofReal (score (cov v P0 (φ ω) 0) (center v P0 S0 (φ ω) (y ω) 0) θ) ∂Pr = ENNReal.ofReal (score P0 S0 θ) := by simp [cov, center]
    rw [h1] at hv'
    refine le_trans (measure_mono fun ω hω => ?_) ((ENNReal.le_div_iff_mul_le (Or.inl (ENNReal.ofReal_pos.2 (by positivity)).ne') (Or.inl ENNReal.ofReal_ne_top)).2 ((mul_comm _ _).trans_le hv') |>.trans_eq ?_)
    · obtain ⟨t, ht, h⟩ := hω
      refine ⟨t, ht, ENNReal.ofReal_le_ofReal ?_⟩
      have d := (cov_pos (φ := φ ω) hv hP t).det_pos
      have e : ∀ {P : Matrix k k ℝ} (_ : 0 < P.det) (S), score P S θ = Real.exp (Belief.energy P S θ / 2 + Real.log P.det / 2) := fun {P} hd S => by
        rw [score, Real.exp_add, ← Real.log_sqrt hd.le, Real.exp_log (Real.sqrt_pos.2 hd)]
      have e1 : (1 : ℝ) / δ = Real.exp (Real.log (1 / δ)) := (Real.exp_log (by positivity)).symm
      rw [e hP.det_pos, e d, div_eq_mul_one_div, e1, ← Real.exp_add]
      refine Real.exp_le_exp.2 ?_
      linarith
    · rw [← ENNReal.ofReal_div_of_pos (by positivity)]
      congr 1; field_simp
  · have mA := ℱ.le _ _ hA
    let F : Ω → ℝ → ℝ≥0∞ := fun ω x => A.indicator (fun _ => 1) ω *
      ENNReal.ofReal (score (Belief.stepP v (φ ω t) (cov v P0 (φ ω) t)) (center v P0 S0 (φ ω) (y ω) t + (x - φ ω t ⬝ᵥ center v P0 S0 (φ ω) (y ω) t) • Belief.gain v (cov v P0 (φ ω) t) (φ ω t)) θ)
    have hF := noise t F (by
      let _ : MeasurableSpace Ω := 𝒢 t
      have a1 : Measurable fun p : Ω × ℝ => cov v P0 (φ p.1) t := ((mC t).mono (h𝒢 t) le_rfl).comp measurable_fst
      have a2 : Measurable fun p : Ω × ℝ => center v P0 S0 (φ p.1) (y p.1) t := ((mS t).mono (h𝒢 t) le_rfl).comp measurable_fst
      have a3 : Measurable fun p : Ω × ℝ => φ p.1 t := (mφ t).comp measurable_fst
      have a4 : Measurable fun p : Ω × ℝ => A.indicator (fun _ => (1 : ℝ≥0∞)) p.1 := (measurable_const.indicator (h𝒢 t _ hA)).comp measurable_fst
      have a5 : Measurable fun p : Ω × ℝ => Belief.stepP v (φ p.1 t) (cov v P0 (φ p.1) t) := meas_kda (fun i => meas_gain v a1 a3 i) a3 measurable_const a1
      have a6 : Measurable fun p : Ω × ℝ => center v P0 S0 (φ p.1) (y p.1) t + (p.2 - φ p.1 t ⬝ᵥ center v P0 S0 (φ p.1) (y p.1) t) • Belief.gain v (cov v P0 (φ p.1) t) (φ p.1 t) :=
        measurable_pi_iff.2 fun i => ((measurable_pi_apply i).comp a2).add ((measurable_snd.sub (meas_dot a3 a2)).mul (meas_gain v a1 a3 i))
      exact a4.mul (ms a5 a6))
    have e1 : ∀ g : Ω → ℝ≥0∞, ∫⁻ ω in A, g ω ∂Pr = ∫⁻ ω, A.indicator (fun _ => 1) ω * g ω ∂Pr := fun g => by
      rw [← lintegral_indicator mA]
      refine lintegral_congr fun ω => ?_
      by_cases h : ω ∈ A <;> simp [h]
    rw [e1, e1]
    refine (hF.trans (lintegral_congr fun ω => ?_)).le
    simp only [F, mul_assoc]
    rw [lintegral_const_mul' _ _ (by by_cases h : ω ∈ A <;> simp [h]), score_step hv (cov_pos hv hP t)]

variable {W : Type*} {ℓ β c ζ η X L δ : ℝ} {N : ℕ}

/-- **One life, any set of wants, one memory.** The world `θ` is fixed. The pay is `z + e`, `z` with normal noise around `φ ⬝ᵥ θ`, `e` a bias of at most `η`. But for chance `δ`, `life_rate` holds for all wants at once. `ℱ t` is what is known before episode `t`,
`𝒢 t` that and how the state moved in episode `t`. -/
theorem life_likely [Nonempty k] {𝒢 : ℕ → MeasurableSpace Ω} (h𝒢 : ∀ t, ℱ t ≤ 𝒢 t) {ψ : Ω → ℕ → W → k → ℝ} {w : Ω → ℕ → W} {V : Ω → ℕ → W → ℝ} {z e : Ω → ℕ → ℝ} {φ : Ω → ℕ → k → ℝ}
    (mφ : ∀ t, Measurable[𝒢 t] fun ω => φ ω t) (mφ' : ∀ t, Measurable[ℱ (t + 1)] fun ω => φ ω t) (mz : ∀ t, Measurable[ℱ (t + 1)] fun ω => z ω t)
    (hv : 0 < v) (hP : P0.PosDef) (noise : Noisy Pr 𝒢 v θ φ z) (hδ : 0 < δ) (hℓ : 0 < ℓ) (hη : 0 ≤ η) (he : ∀ ω t, |e ω t| ≤ η) (hL0 : 0 ≤ L) (hL : ∀ ω t, φ ω t ⬝ᵥ φ ω t ≤ L) (hX : ∀ ω t, φ ω t ⬝ᵥ P0 *ᵥ φ ω t ≤ X)
    (hβ : √(Belief.energy P0 S0 θ + room v L N P0 + 2 * Real.log (1 / δ)) + η * √(N / v) ≤ β)
    (h : ∀ ω, Lived v ℓ β c ζ P0 θ N (ψ ω) (φ ω) (V ω) (w ω) (center v P0 S0 (φ ω) fun t => z ω t + e ω t)) :
    Pr {ω | ¬ ∀ a D, 0 ≤ D → (∀ t < N, broken (claim β (cov v P0 (φ ω)) (center v P0 S0 (φ ω) fun t => z ω t + e ω t) (ψ ω)) (V ω) (w ω) (fresh v ℓ P0 (φ ω)) c ζ a t ≤ D) →
      V ω 0 a - ∑ t ∈ range N, (z ω t + e ω t) ≤ ∑ t ∈ range N, (φ ω t ⬝ᵥ θ - (z ω t + e ω t)) + ζ + 2 * β * √(N * (Real.exp ℓ * ((v + X) * room v L N P0))) + jumps v ℓ β P0 θ (ψ ω) (φ ω) (w ω) N + room v L N P0 / ℓ * D} ≤ ENNReal.ofReal δ := by
  refine le_trans (measure_mono fun ω hω => ?_) (sure_life (S0 := S0) h𝒢 mφ mφ' mz hv hP noise hδ N)
  by_contra hn
  simp only [Set.mem_ofPred_eq, not_exists, not_and, not_le] at hn
  refine hω fun a D hD0 hD => ?_
  have hβ0 : 0 ≤ β := le_trans (by positivity) hβ
  have sure : Sure β (cov v P0 (φ ω)) (center v P0 S0 (φ ω) fun t => z ω t + e ω t) θ N := fun s hs x => by
    have hC := cov_pos (φ := φ ω) hv hP s
    have h1 := off_le hC (center v P0 S0 (φ ω) (z ω) s) θ x
    have h2 := off_le hC (center v P0 0 (φ ω) (e ω) s) 0 x
    have w0 : 0 ≤ width (cov v P0 (φ ω) s) x := Real.sqrt_nonneg _
    have mono : Real.log P0.det - Real.log (cov v P0 (φ ω) s).det ≤ room v L N P0 := by
      have r1 := bits hv hP (φ := φ ω) s
      have r2 := bits hv hP (φ := φ ω) N
      have r3 := sum_le_sum_of_subset_of_nonneg (range_mono hs) fun t _ _ => bit_nonneg (φ := φ ω) hv hP t
      have r4 := bits_le hv hP hL0 (hL ω) N
      linarith
    have h3 : √(Belief.energy (cov v P0 (φ ω) s) (center v P0 S0 (φ ω) (z ω) s) θ) ≤ √(Belief.energy P0 S0 θ + room v L N P0 + 2 * Real.log (1 / δ)) :=
      Real.sqrt_le_sqrt (by linarith [hn s hs])
    have h4 : √(Belief.energy (cov v P0 (φ ω) s) (center v P0 0 (φ ω) (e ω) s) 0) ≤ η * √(N / v) := by
      have : (s : ℝ) ≤ N := by exact_mod_cast hs
      calc _ ≤ √(η ^ 2 * (N / v)) := Real.sqrt_le_sqrt ((leak hv hP (he ω) s).trans (by rw [← mul_div_assoc, ← mul_div_assoc, mul_comm]; gcongr))
        _ = _ := by rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hη]
    rw [show center v P0 S0 (φ ω) (fun t => z ω t + e ω t) s = _ from center_add s, add_sub_right_comm, dotProduct_add]
    rw [sub_zero] at h2
    refine (abs_add_le _ _).trans ((add_le_add h1 h2).trans ?_)
    rw [← add_mul]
    exact mul_le_mul_of_nonneg_right ((add_le_add h3 h4).trans hβ) w0
  exact life_rate hv hP hℓ hβ0 (h ω) sure (hX ω) hL0 (hL ω) hD0 a hD _

/-- So does the mean. -/
theorem untouched_mean (hv : 0 < v) (hP : P0.PosDef) {φ : ℕ → k → ℝ} {y : ℕ → ℝ} {x : k → ℝ} {t : ℕ} (h : ∀ j < t, φ j ⬝ᵥ P0 *ᵥ x = 0) : x ⬝ᵥ center v P0 S0 φ y t = x ⬝ᵥ S0 := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have h1 := untouched hv hP (φ := φ) (t := t) fun j hj => h j (by omega)
    have h2 : x ⬝ᵥ cov v P0 φ t *ᵥ φ t = 0 := by rw [symm_form (cov_pos hv hP t), h1, h t (by omega)]
    rw [center, dotProduct_add, ih fun j hj => h j (by omega), dotProduct_smul, Belief.gain, dotProduct_smul, h2]; simp
end Chance

/-! ### The rule exists -/

section Exists
variable {k W : Type*} [Fintype k] [DecidableEq k] {v ℓ β : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ}

lemma cov_congr {φ φ' : ℕ → k → ℝ} : ∀ {t : ℕ}, (∀ u < t, φ u = φ' u) → cov v P0 φ t = cov v P0 φ' t
  | 0, _ => rfl
  | t + 1, h => by rw [cov, cov, cov_congr fun u hu => h u (by omega), h t (by omega)]

lemma center_congr {φ φ' : ℕ → k → ℝ} {y y' : ℕ → ℝ} : ∀ {t : ℕ}, (∀ u < t, φ u = φ' u) → (∀ u < t, y u = y' u) → center v P0 S0 φ y t = center v P0 S0 φ' y' t
  | 0, _, _ => rfl
  | t + 1, h, h' => by rw [center, center, center_congr (fun u hu => h u (by omega)) (fun u hu => h' u (by omega)), cov_congr fun u hu => h u (by omega), h t (by omega), h' t (by omega)]

lemma fresh_congr {φ φ' : ℕ → k → ℝ} (hv : 0 < v) (hP : P0.PosDef) : ∀ {t : ℕ}, (∀ u < t, φ u = φ' u) → fresh v ℓ P0 φ t = fresh v ℓ P0 φ' t
  | 0, _ => rfl
  | t + 1, h => by
    have h1 := fresh_congr hv hP (t := t) fun u hu => h u (by omega)
    have h2 := fresh_le (ℓ := ℓ) (φ := φ') hv hP t
    have h3 : cov v P0 φ (fresh v ℓ P0 φ' t) = cov v P0 φ' (fresh v ℓ P0 φ' t) := cov_congr fun u hu => h u (by omega)
    have h4 : cov v P0 φ (t + 1) = cov v P0 φ' (t + 1) := cov_congr h
    rw [fresh, fresh, h1, h3, h4]

/-- A sequence whose every term is a given function of the terms before it. -/
lemma exists_seq [Nonempty W] (G : (ℕ → W) → ℕ → W) (hG : ∀ f f' t, (∀ u < t, f u = f' u) → G f t = G f' t) : ∃ w : ℕ → W, ∀ t, w t = G w t := by
  let F : ∀ t : ℕ, (∀ u < t, W) → W := fun t f => G (fun u => if h : u < t then f u h else Classical.arbitrary W) t
  let w : ℕ → W := fun t => Nat.strongRec (motive := fun _ => W) F t
  refine ⟨w, fun t => ?_⟩
  have h : w t = F t fun u _ => w u := Nat.strongRec_eq (motive := fun _ => W) F t
  rw [h]
  exact hG _ _ t fun u hu => dite_eq_left hu

/-- **The rule exists.** Finitely many wants. The features `ψ` of the pay to come may depend in any way on the wants followed before, and the features `φ` and the pay `y` of an episode on those followed so far, this one with them:
growth by own practice, by the practice of others and with time. -/
theorem rule_exists [Finite W] [Nonempty W] (hv : 0 < v) (hP : P0.PosDef) (ψ : (ℕ → W) → ℕ → W → k → ℝ) (φ : (ℕ → W) → ℕ → k → ℝ) (y : (ℕ → W) → ℕ → ℝ)
    (hψ : ∀ f f' t, (∀ u < t, f u = f' u) → ψ f t = ψ f' t) (hφ : ∀ f f' t, (∀ u ≤ t, f u = f' u) → φ f t = φ f' t) (hy : ∀ f f' t, (∀ u ≤ t, f u = f' u) → y f t = y f' t) :
    ∃ w : ℕ → W, ∀ t a, claim β (cov v P0 (φ w)) (center v P0 S0 (φ w) (y w)) (ψ w) (fresh v ℓ P0 (φ w) t) t a ≤ claim β (cov v P0 (φ w)) (center v P0 S0 (φ w) (y w)) (ψ w) (fresh v ℓ P0 (φ w) t) t (w t) := by
  let C : (ℕ → W) → ℕ → W → ℝ := fun w t a => claim β (cov v P0 (φ w)) (center v P0 S0 (φ w) (y w)) (ψ w) (fresh v ℓ P0 (φ w) t) t a
  have ex : ∀ f : W → ℝ, ∃ a, ∀ b, f b ≤ f a := fun f => Finite.exists_max f
  obtain ⟨w, hw⟩ := exists_seq (fun w t => (ex (C w t)).choose) fun f f' t h => by
    have h0 : ∀ u < t, φ f u = φ f' u := fun u hu => hφ f f' u fun j hj => h j (by omega)
    have h1 : ∀ u < t, y f u = y f' u := fun u hu => hy f f' u fun j hj => h j (by omega)
    have hf := fresh_le (ℓ := ℓ) (φ := φ f') hv hP t
    have : C f t = C f' t := funext fun a => by
      simp only [C, claim]
      rw [fresh_congr hv hP h0, cov_congr fun u hu => h0 u (lt_of_lt_of_le hu hf), center_congr (fun u hu => h0 u (lt_of_lt_of_le hu hf)) fun u hu => h1 u (lt_of_lt_of_le hu hf), hψ f f' t h]
    simp only [this]
  refine ⟨w, fun t a => ?_⟩
  have := (ex (C w t)).choose_spec a
  rw [← hw t] at this; exact this

/-- Without noise the memory is off by no more than the prior was. -/
lemma sure_exact (hv : 0 < v) (hP : P0.PosDef) (φ : ℕ → k → ℝ) (N : ℕ) : Sure √(Belief.energy P0 S0 θ) (cov v P0 φ) (center v P0 S0 φ fun t => φ t ⬝ᵥ θ) θ N := fun s _ y => by
  have hE : ∀ t, Belief.energy (cov v P0 φ t) (center v P0 S0 φ (fun t => φ t ⬝ᵥ θ) t) θ ≤ Belief.energy P0 S0 θ := fun t => by
    induction t with
    | zero => exact le_rfl
    | succ t ih =>
      have hC := cov_pos (φ := φ) hv hP t
      have h := Belief.bayes_step (φ := φ t) hv hC (center v P0 S0 φ (fun t => φ t ⬝ᵥ θ) t) θ (φ t ⬝ᵥ θ)
      have h1 : 0 ≤ (Belief.spread v (cov v P0 φ t) (φ t))⁻¹ * (φ t ⬝ᵥ θ - φ t ⬝ᵥ center v P0 S0 φ (fun t => φ t ⬝ᵥ θ) t) ^ 2 :=
        mul_nonneg (inv_nonneg.2 (Belief.spread_pos hv hC).le) (sq_nonneg _)
      rw [sub_self] at h
      change Belief.energy (Belief.stepP v (φ t) (cov v P0 φ t)) _ θ ≤ _
      simp only [center]; linarith
  exact (off_le (cov_pos (φ := φ) hv hP s) _ θ y).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (hE s)) (Real.sqrt_nonneg _))

/-- **An instance.** Episode `u` of want `a` pays `g u a ⬝ᵥ θ`, so all wants change while others are practised. No noise. Every hypothesis of `life_rate` holds, with `ζ = 0`, no jumps, and `β` the distance of the prior from the world. -/
theorem growing_lived [Finite W] [Nonempty W] (hv : 0 < v) (hP : P0.PosDef) (g : ℕ → W → k → ℝ) (N : ℕ) {c : ℝ} (hc : ∀ u a b, g u a ⬝ᵥ θ - g u b ⬝ᵥ θ ≤ c) (hc0 : 0 ≤ c) : ∃ w : ℕ → W,
    let ψ : ℕ → W → k → ℝ := fun t a => ∑ u ∈ Ico t N, g u a
    let φ : ℕ → k → ℝ := fun t => if t < N then g t (w t) else 0
    let S := center v P0 S0 φ fun t => φ t ⬝ᵥ θ
    (∀ t, jump ψ φ w t = 0) ∧ Sure √(Belief.energy P0 S0 θ) (cov v P0 φ) S θ N ∧ Lived v ℓ √(Belief.energy P0 S0 θ) c 0 P0 θ N ψ φ (fun t a => ψ t a ⬝ᵥ θ) w S := by
  let ψ : ℕ → W → k → ℝ := fun t a => ∑ u ∈ Ico t N, g u a
  let Φ : (ℕ → W) → ℕ → k → ℝ := fun w t => if t < N then g t (w t) else 0
  obtain ⟨w, hw⟩ := rule_exists (β := √(Belief.energy P0 S0 θ)) (ℓ := ℓ) (S0 := S0) hv hP (fun _ => ψ) Φ (fun w t => Φ w t ⬝ᵥ θ) (fun _ _ _ _ => rfl) (fun f f' t h => by simp only [Φ, h t le_rfl]) (fun f f' t h => by simp only [Φ, h t le_rfl])
  have hψ : ∀ t < N, ∀ a, ψ t a - ψ (t + 1) a = g t a := fun t ht a => by simp only [ψ]; rw [sum_eq_sum_Ico_succ_bot ht]; abel
  have hψ0 : ∀ t, N ≤ t → ∀ a, ψ t a = 0 := fun t ht a => by simp only [ψ]; rw [Ico_eq_empty_of_le ht, sum_empty]
  have hj : ∀ t, ψ t (w t) - ψ (t + 1) (w t) = Φ w t := fun t => by
    by_cases ht : t < N
    · rw [hψ t ht]; exact (ite_eq_left ht).symm
    · rw [hψ0 t (by omega), hψ0 (t + 1) (by omega), sub_zero]; exact (ite_eq_right ht).symm
  refine ⟨w, fun t => sub_eq_zero.2 (hj t), sure_exact hv hP (Φ w) N, ⟨hw, fun t a => (add_zero _).ge, fun t a => ?_, fun a => hψ0 N le_rfl a⟩⟩
  change ψ t a ⬝ᵥ θ - ψ (t + 1) a ⬝ᵥ θ ≤ (ψ t (w t) - ψ (t + 1) (w t)) ⬝ᵥ θ + c
  by_cases ht : t < N
  · rw [hψ t ht, ← sub_dotProduct, hψ t ht]; linarith [hc t a (w t)]
  · rw [hj, hψ0 t (by omega), hψ0 (t + 1) (by omega)]; simp only [Φ, ite_eq_right ht]; simpa using hc0

/-- **Ten gambles and a safe want.** Gamble `i` always pays 1 or always 0, the safe want pays 0.7; the memory starts at 1/2 for each gamble. The rule has no word about giving up. In each of the 1024 worlds and
for every length of the life it practises a bad gamble at most once, and the safe want at most 4 times if some gamble is good. -/
theorem ten_gambles (good : Fin 10 → Bool) (N : ℕ) : ∃ w : ℕ → Option (Fin 10),
    let θ : Option (Fin 10) → ℝ := fun a => a.elim (7 / 10) fun i => if good i then 1 else 0
    let ψ : ℕ → Option (Fin 10) → Option (Fin 10) → ℝ := fun t a => ∑ _u ∈ Ico t N, Pi.single a 1
    let φ : ℕ → Option (Fin 10) → ℝ := fun t => if t < N then Pi.single (w t) 1 else 0
    Lived (1 / 100) 1 √(5 / 2) 1 0 1 θ N ψ φ (fun t a => ψ t a ⬝ᵥ θ) w (center (1 / 100) 1 (fun a => a.elim (7 / 10) fun _ => 1 / 2) φ fun t => φ t ⬝ᵥ θ) ∧
      (∀ i, good i = false → ((range N).filter fun t => w t = some i).card ≤ 1) ∧ ((∃ i, good i = true) → ((range N).filter fun t => w t = none).card ≤ 4) := by
  let θ : Option (Fin 10) → ℝ := fun a => a.elim (7 / 10) fun i => if good i then 1 else 0
  have hθ : ∀ a : Option (Fin 10), 0 ≤ θ a ∧ θ a ≤ 1 := fun a => by
    rcases a with _ | i
    · simp only [θ, Option.elim]; norm_num
    · simp only [θ, Option.elim]; split_ifs <;> norm_num
  have hE : Belief.energy (1 : Matrix (Option (Fin 10)) (Option (Fin 10)) ℝ) (fun a => a.elim (7 / 10) fun _ => 1 / 2) θ = 5 / 2 := by
    have : ∀ i, ((if good i then 1 else 0 : ℝ) - 1 / 2) * ((if good i then 1 else 0 : ℝ) - 1 / 2) = 1 / 4 := fun i => by split_ifs <;> norm_num
    simp only [Belief.energy, inv_one, one_mulVec, dotProduct, Fintype.sum_option, Pi.sub_apply, θ, Option.elim, this]
    norm_num
  obtain ⟨w, -, sure, h⟩ := growing_lived (v := 1 / 100) (ℓ := 1) (P0 := (1 : Matrix (Option (Fin 10)) (Option (Fin 10)) ℝ)) (S0 := fun a => a.elim (7 / 10) fun _ => 1 / 2) (θ := θ)
    (by norm_num) PosDef.one (fun _ a => Pi.single a 1) N (c := 1) (fun _ a b => by simp only [single_dotProduct, one_mul]; linarith [(hθ a).2, (hθ b).1]) zero_le_one
  rw [hE] at sure h
  have hs : ∀ a, ∀ t ≤ N, ∑ _u ∈ Ico t N, (Pi.single a 1 : Option (Fin 10) → ℝ) = ((N : ℝ) - t) • Pi.single a 1 := fun a t ht => by
    rw [sum_const, Nat.card_Ico, ← Nat.cast_smul_eq_nsmul ℝ, Nat.cast_sub ht]
  have key : ∀ a b, θ a ≤ θ b → (((range N).filter fun t => w t = a).card : ℝ) * (θ b - θ a) ^ 2 ≤ 1 / 10 * Real.exp 1 + (θ b - θ a) ^ 2 := fun a b hab => by
    have := tries_le (by norm_num) PosDef.one one_pos h sure (fun t ht hta => by simp only [ite_eq_left ht, hta]) (hs a) (hs b) (by simpa using hab)
    simp only [single_dotProduct, one_mul, Real.sq_sqrt (show (0 : ℝ) ≤ 5 / 2 by norm_num)] at this
    rw [show (4 : ℝ) * (5 / 2) * (1 / 100) * Real.exp 1 = 1 / 10 * Real.exp 1 by ring] at this
    convert this
  have he : Real.exp 1 < 3.2 := by
    have h1 : 3 / 4 ≤ Real.exp (-(1 / 4)) := by linarith [Real.add_one_le_exp (-(1 / 4) : ℝ)]
    have h2 : Real.exp 1 * Real.exp (-(1 / 4)) ^ 4 = 1 := by rw [← Real.exp_natCast_mul, ← Real.exp_add]; norm_num
    have h3 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num) h1 4) (Real.exp_pos 1).le
    rw [h2] at h3; norm_num at h3 ⊢; linarith
  refine ⟨w, h, fun i hi => ?_, fun ⟨i, hi⟩ => ?_⟩
  · have h1 : θ (some i) = 0 := by simp [θ, hi]
    have h2 : θ none = 7 / 10 := rfl
    have := key (some i) none (by rw [h1, h2]; norm_num)
    rw [h1, h2] at this
    have h3 : (((range N).filter fun t => w t = some i).card : ℝ) < 2 := by linarith
    exact Nat.lt_succ_iff.1 (by exact_mod_cast h3)
  · have h1 : θ (some i) = 1 := by simp [θ, hi]
    have h2 : θ none = 7 / 10 := rfl
    have := key none (some i) (by rw [h1, h2]; norm_num)
    rw [h1, h2] at this
    have h3 : (((range N).filter fun t => w t = none).card : ℝ) < 5 := by linarith
    exact Nat.lt_succ_iff.1 (by exact_mod_cast h3)
end Exists

/-! ### Nobody can keep the clean promise -/

section Wall

/-- The gamble (`b`) pays nothing in its first `M` practices, then 1 if it is good. The safe want pays 1/2. `k` counts practices of the gamble. -/
noncomputable def pays (M : ℕ) (good : Bool) (k : ℕ) (b : Bool) : ℝ := if b then (if good ∧ M ≤ k then 1 else 0) else 1 / 2

/-- Practices of the gamble so far. -/
def tries (h : List (Bool × ℝ)) : ℕ := (h.filter fun e => e.1).length

/-- What was done and seen, latest first. -/
noncomputable def lived (M : ℕ) (good : Bool) (rule : List (Bool × ℝ) → Bool) : ℕ → List (Bool × ℝ)
  | 0 => []
  | n + 1 => (rule (lived M good rule n), pays M good (tries (lived M good rule n)) (rule (lived M good rule n))) :: lived M good rule n

/-- Pay of the first `n` episodes. -/
noncomputable def earned (M : ℕ) (good : Bool) (rule : List (Bool × ℝ) → Bool) (n : ℕ) : ℝ := ((lived M good rule n).map Prod.snd).sum

variable {M : ℕ}

lemma tries_cons (b : Bool) (x : ℝ) (h : List (Bool × ℝ)) : tries ((b, x) :: h) = tries h + if b then 1 else 0 := by cases b <;> simp [tries]

lemma same (rule : List (Bool × ℝ) → Bool) (n : ℕ) (h : tries (lived M false rule n) ≤ M) : lived M true rule n = lived M false rule n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [lived, tries_cons] at h
    rw [lived, lived, ih (by omega)]
    cases hb : rule (lived M false rule n) with
    | false => simp [pays]
    | true => rw [hb] at h; simp at h; simp [pays]; omega

lemma earned_false (rule : List (Bool × ℝ) → Bool) (n : ℕ) : earned M false rule n = (n - tries (lived M false rule n)) / 2 := by
  induction n with
  | zero => simp [earned, lived, tries]
  | succ n ih =>
    have : earned M false rule (n + 1) = pays M false (tries (lived M false rule n)) (rule (lived M false rule n)) + earned M false rule n := by simp [earned, lived]
    rw [this, ih, lived, tries_cons]
    cases rule (lived M false rule n) <;> simp [pays]; ring

lemma earned_true (n : ℕ) : tries (lived M true (fun _ => true) n) = n ∧ earned M true (fun _ => true) n = ((n - M : ℕ) : ℝ) := by
  induction n with
  | zero => simp [earned, lived, tries]
  | succ n ih =>
    have : earned M true (fun _ => true) (n + 1) = pays M true (tries (lived M true (fun _ => true) n)) true + earned M true (fun _ => true) n := by simp [earned, lived]
    refine ⟨by rw [lived, tries_cons, ih.1]; simp, ?_⟩
    rw [this, ih.1, ih.2]
    by_cases h : M ≤ n
    · simp [pays, h, show n + 1 - M = n - M + 1 by omega]; ring
    · simp [pays, h, show n + 1 - M = 0 by omega, show n - M = 0 by omega]

/-- **The wall.** Every rule that decides from what it has done and seen loses at least `M / 2` to one of the two wants, in one of the two worlds. -/
theorem wall (M : ℕ) (rule : List (Bool × ℝ) → Bool) : ∃ good b, earned M good rule (4 * M) + M / 2 ≤ earned M good (fun _ => b) (4 * M) := by
  have h := earned_false (M := M) rule (4 * M)
  by_cases hk : tries (lived M false rule (4 * M)) ≤ M
  · refine ⟨true, true, ?_⟩
    rw [(earned_true _).2, show 4 * M - M = 3 * M by omega, earned, same rule _ hk, ← earned, h]
    have : (0 : ℝ) ≤ tries (lived M false rule (4 * M)) := Nat.cast_nonneg _
    push_cast; linarith [(Nat.cast_nonneg M : (0 : ℝ) ≤ M)]
  · refine ⟨false, false, ?_⟩
    have h2 := earned_false (M := M) (fun _ => false) (4 * M)
    have h3 : ∀ n, tries (lived M false (fun _ => false) n) = 0 := fun n => by
      induction n with
      | zero => rfl
      | succ n ih => rw [lived, tries_cons, ih]; rfl
    rw [h, h2, h3]
    have : (M : ℝ) ≤ tries (lived M false rule (4 * M)) := by exact_mod_cast (not_le.1 hk).le
    push_cast; linarith
/-- The world of `wall` is one of those above, with one unknown number. From `k` practices of the gamble on, staying with `b` for `n` episodes pays what is linear in (is it good, pay of the safe want), and its features are known. -/
theorem wall_linear (M : ℕ) (good : Bool) (k n : ℕ) (b : Bool) :
    ∑ j ∈ range n, pays M good (k + j) b = (Pi.single b (if b then ((n - (M - k) : ℕ) : ℝ) else n) : Bool → ℝ) ⬝ᵥ fun b => if b then (if good then 1 else 0) else 1 / 2 := by
  rw [single_dotProduct]
  induction n with
  | zero => cases b <;> simp
  | succ n ih =>
    rw [sum_range_succ, ih]
    cases b
    · simp [pays]; ring
    cases good
    · simp [pays]
    by_cases h : M ≤ k + n
    · rw [show n + 1 - (M - k) = n - (M - k) + 1 by omega]; simp [pays, h]
    · rw [show n + 1 - (M - k) = 0 by omega, show n - (M - k) = 0 by omega]; simp [pays, h]
end Wall
end Bamdp.LifeList

#print axioms Bamdp.LifeList.mean_follow
#print axioms Bamdp.LifeList.life
#print axioms Bamdp.LifeList.life_likely
#print axioms Bamdp.LifeList.gives_up
#print axioms Bamdp.LifeList.tries_le
#print axioms Bamdp.LifeList.ten_gambles
#print axioms Bamdp.LifeList.untouched
#print axioms Bamdp.LifeList.untouched_mean
#print axioms Bamdp.LifeList.wall
#print axioms Bamdp.LifeList.wall_linear
#print axioms Bamdp.LifeList.rule_exists
#print axioms Bamdp.LifeList.broken_le
#print axioms Bamdp.LifeList.growing_lived
#print axioms Bamdp.LifeList.noisy_of_indep
