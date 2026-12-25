import BamdpEpisodicPolylog

/-!
# The bonus `log (1 + steps left × width)`, inside episodes

`BamdpEpisodicPolylog` proves `log³ N` for a bonus with a fixed scale `β` of about `2 log N`. This file proves a rate for the smaller scale `log (1 + steps left × width)`,
in the mean over a fixed prior. Measured in a small world with one unknown weight, episodes of 3, 10 and 30 steps, lives of up to 900 to 3000 steps, refreezing at `r = 1/2`: the scale
`2 log (1 + N H)` loses 3.7 to 6.0 times the Bayes loss, the rule below 2.0 to 2.9 times with `κ = 1`, 1.15 to 1.5 with `κ = 16` and 1.03 to 1.24 with `κ = 64`, the best of
the values tried on that world.

**The rule** (`lai`, `wager`, `refreeze`). The memory is Gaussian, `(P, S)`, one row of weights per output, and the features are finitely many, `Φ`. An action with
feature `f` gets the squared error `x = 2 log (1 + n ρ / κ) · fᵀP f / v`, where `n` counts the steps left in the life when the memory was last frozen and `ρ` is the `reach` of `f`: how far learning
`f` can move any prediction, squared, in units of the noise. With one weight per feature that is the width `fᵀP f / v` itself (`reach_hot`, `diag_step`), so the
scale is Lai's `2 log (1 + n × width)`, with a number `κ` to tune. In general it is at most the largest width in `Φ` (`reach_le`). The critic solves the frozen
memory with the bonus `√(variance of the next value · (exp x - 1))` and is frozen for an episode, or until `log det P` has fallen by `r`.

**Results.**
* `lai_loss`: let every world have a gap `d W` between its best actions and the others, with `d W ≤ ε` of prior chance at most `K ε`. Then the mean loss over the
  prior, against whoever knows the world, less `4/3` the critic's errors, is at most `bound`:
  `7/3 C J / ℓ + K a₁ (1 + log (1 + N C / (K a₁))) + K a₂ (1 + log (1 + √(N/H) / (K C)))`, where `a₁ = 272/3 slack ℓ · 2 log (1 + X) · C² J`,
  `a₂ = 300 a |Φ| H C² (1 + log N)`, `C` is the most an episode pays, `J` what there is to learn, `X = N H U / κ`, `U` the largest width at the start.
  For fixed `H`, `C`, `K`, `Φ` the middle term is of order `log³ N` as before. The last is `a log² N`; `a` is of order `√(log N)` for one output (`rare_one`),
  `(log N)^(1 + m/2)` for `m` (`rare_any`, which is not sharp). So it is `log³ N` for one output and `(log N)^(3 + m/2)` for `m`.
  The bound is not smaller than the one for the fixed scale. The proof uses the largest bonus of the life in the middle term, so a bonus that shrinks earns nothing there.
  New is only that this rule has a rate at all.
* `lai_bayes`: so no policy, the Bayes optimum included, earns more than that above it in the mean, if the critic is exact.
* `prior_loss`: the same for any bonus whose chance of a miss, a miss weighed by its size, is at most `a / (1 + steps left × reach)` where the agent can be. It covers
  the smaller boundary of Chernoff and Ray, `2 log s - log log s - log 16π`, `s = n × width`, at the price of another `√(log N)` in `a`; that instance is not written out.
* `margin`, `core_gap`: two ways to a number `d` with the properties asked, `Gap` and `Steady`. `margin` is the least difference between two actions. `core` turns any gap into the largest
  steady one below it. `d = 0` has both properties too, so this says nothing by itself. What restricts the prior is the chance `K ε`, below.
* `Push.lai_gate`: a world where every hypothesis holds, with the bound in numbers.

**What broke, and the repair.** The proof in `BamdpEpisodicPolylog` calls an episode lost, at the full price `C`, if its first memory is further from the world than the
bonus allows for. With `β = 2 log N` that happens once in a life in the mean. With `2 log (1 + n × width)` it happens with chance about `1 / (1 + n × width)` at each
episode start. An action tried in most of the first `t` episodes has width about `1 / t`, and then `n × width` is about `(N - t) / t`: over a constant share of the life
the chance is of order one. A multiple of `N` episodes at the price `C` is no bound at all. The step that breaks is thus the write-off (`crowd`, `few`), not optimism as such. Three changes repair it.
1. *A miss costs what it can cost.* Where the memory is off by `ζ` in a direction the bonus does not cover, claims fall short by at most `C √ζ` a step (`claims_near`), so
   by `y = H C √ζ` in all, and with a bend of the claim chosen for this episode alone the charge is `50 y² / max d y` (`dues`, `seek_funds`), not `C`.
2. *The width cancels.* `ζ` is of the size of the width and the chance of a miss is one over `n × width`, so the mean charge is `(H C)² / (n d)` whatever the width
   (`trade_off`). The gap `d` depends on the same world as the miss. The error of the world in the direction missed is a standard normal independent of the rest given
   the memory, and can be drawn afresh (`flip`, `trade`); the gap moves by at most a multiple of `H C √ρ` times the old and the new error when it is (`Steady`). So the charge can be averaged as if the two were
   independent (`mean_dues`).
3. *`Σ 1 / n` over the episodes is a logarithm.* This needs the worlds to be drawn from the prior: by Bayes' rule the mean given the memory can be taken back to the prior
   at every episode start (`strew_bill`). In one fixed world the argument says nothing.

**Which scale.** The proof needs the factor `2`. `2 c² log (1 + n × width)` with `c < 1` misses with chance `(n × width)^(-c²)`, and then `a` is a power of `N`. For pay that
is linear in the weight this is no defect of the proof: for a single choice against a known one, computed on a grid, the loss over the Bayes loss is 1.19, 1.12, 1.04, 1.02, 1.07, 1.28, 1.76 for `c = 0.7` and
`N = 10, 10², …, 10⁷`, and still rising. With `c = 1`: 1.45, 1.53, 1.50, 1.45, 1.40, 1.36, 1.32. A `κ` costs at most a factor `max 1 κ` in `a` and nothing in the order: with
`κ = 16` the same computation gives 1.00, 1.01, 1.02, 1.02, 1.02, 1.02, 1.01. In `Push`, where the pay is a chance that saturates, `c = 0.7` does not rise up to `N = 10⁷` (1.48 falling to
1.15), `κ = 1` stays between 1.9 and 2.3, and `κ = 16` rises from 1.12 to 1.48. So the best constant depends on the world. These are computed on grids, not proved.

**What it does not say.** The constants are far too large to rank rules: `a₂` alone has a factor 300, and `H` where a careful count may do without. Whether `log³ N` is
needed is open; the Bayes loss in the single choice above is of order `log² N`. In `Push` with `H = 2` and `κ = 1` the bound is below `N / 2`, what the worst policy loses, only from about
`N = 2·10⁸`, with `κ = 16` from `3·10⁹`. There is no claim for one fixed world, none without a gap, and none when no `K` exists; `K` has to be checked for each prior (`Push.slope_rare`).
None exists if gaps vanish to second order across a surface of weights, or if the pay of two unknown actions saturates and the prior is wide: for two gates that open with chance
`Φ(w)`, the prior variance must be below twice the noise. `margin` also fails if two actions tie on a set of worlds of positive chance, as two routes to one place do. The features are finitely many and known, their number `|Φ|` enters as a factor, and the
steps left must be known. The prior is the Gaussian the memory starts from. `Push` has one decision an episode, with delayed pay: it shows that the hypotheses hold
together, not what planning is worth. Planning anew at each step, `r = 0`, is not covered.

**Borrowed.** The boundary `2 log (n × width)`: Chernoff and Ray 1965, Lai 1987, Brezzi and Lai 2002, for single choices. Bounds of order `log² N` for the mean over a prior
with a bounded density: Lai 1987. Paying for a failure of optimism by its size and not by its chance: analyses of the plain Thompson and Gittins rules (Agrawal and Goyal
2013, Lattimore 2016). Replacing a clip of surpluses by a gap: Simchowitz and Jamieson 2019. All else as listed in `BamdpEpisodicPolylog`.
No claim of novelty is made for any part.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Lai

open Bamdp.Gaussian Bamdp.Refreeze
open Bamdp.Frozen hiding best_int
open Bamdp.Value hiding strew strew_next strew_meas strew_mean strew_le tally
open Bamdp.Clip hiding fund fund_int fund_step fund_floor Funds due due_step due_le seek_le seek_funds slip slip_mem slip_meas slips slips_nonneg slip_covers
  fund_loss gap_loss bare raises_lift lapse slips_eq lapse_nonneg rate_prior rate_bayes

/-! ### 1. One episode that starts from a memory which may be too far off -/

section Life

open scoped Classical

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]
variable {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C κ κ' ℓ : ℝ} {E : Rounds τ H s0 C} {T : Kernel (S × A) Y}

section Best

variable [IsMarkovKernel T] [Finite A] [Nonempty A] {x : Z → S → A → ℝ} {c : Claims τ M E} {ζ : ℝ}

/-- At a chi-squared distance of `exp ζ - 1` no value between zero and `C` moves by more than `C √ζ`. -/
lemma near_move {P T : Measure Y} [IsProbabilityMeasure P] [IsProbabilityMeasure T] (hC : 0 ≤ C) (hζ : 0 ≤ ζ) (h : Near P T ζ) {f : Y → ℝ} (hf : Measurable f)
    (h0 : ∀ y, 0 ≤ f y) (h1 : ∀ y, f y ≤ C) : |∫ y, f y ∂T - ∫ y, f y ∂P| ≤ C * √ζ := by
  have ab : ∀ y, |f y| ≤ C := fun y => by rw [abs_of_nonneg (h0 y)]; exact h1 y
  rcases le_or_gt ζ 1 with h2 | h2
  · refine (h f hf C ab (C / 2)).trans ?_
    have q : ∫ y, (f y - C / 2) ^ 2 ∂P ≤ C ^ 2 / 4 := by
      have := integral_mono (sq_dev_int (μ := P) hf ab (C / 2)) (integrable_const (C ^ 2 / 4)) fun y => by
        have := h0 y; have := h1 y; dsimp only; nlinarith
      simpa using this
    have e0 : 0 ≤ Real.exp ζ - 1 := by linarith [Real.one_le_exp hζ]
    have e1 : Real.exp ζ - 1 ≤ 2 * ζ := by linarith [exp_two hζ h2]
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    rw [mul_pow, Real.sq_sqrt hζ]
    calc _ ≤ C ^ 2 / 4 * (2 * ζ) := mul_le_mul q e1 e0 (by positivity)
      _ ≤ _ := by have : 0 ≤ C ^ 2 * ζ := by positivity
                  linarith
  · obtain ⟨a0, a1⟩ := mean_mem' (μ := P) hf h0 h1
    obtain ⟨b0, b1⟩ := mean_mem' (μ := T) hf h0 h1
    have : C ≤ C * √ζ := le_mul_of_one_le_right hC (Real.one_le_sqrt.2 h2.le)
    exact abs_le.2 ⟨by linarith, by linarith⟩

/-- **Nearly optimism.** Where the bonus is too small for the distance `ζ` of the memory from the world, the claims fall short by at most `C √ζ` a step. -/
lemma claims_near (hC : 0 ≤ C) (hr : Raises x c) (hζ : 0 ≤ ζ) {z : Z}
    (hz : ∀ s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a) ∨ Near (M.guess (z, (s, a))) (T (s, a)) ζ) :
    ∀ h s, E.on h s → Frozen.best τ T h s ≤ c.V z h s + h * (c.under z + C * √ζ) := by
  intro h
  induction h with
  | zero => intro s _; simp [Frozen.best, c.V_zero]
  | succ h ih =>
    intro s hs
    have u0 := c.under_nonneg z
    have w0 : 0 ≤ C * √ζ := by positivity
    refine ciSup_le fun a => ?_
    set F : Y → ℝ := fun y => τ.pay s a y + c.V z h (τ.move s a y) with hF
    have mF : Measurable F := (pay_meas' _ _).add ((V_meas' c z h).comp (move_meas' _ _))
    have F0 : ∀ y, 0 ≤ F y := fun y => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)
    have F1 : ∀ y, F y ≤ C := fun y => by
      have h1 := c.V_cap z (E.step a y hs); have h2 := E.cap_step a y hs; have h3 := E.cap_le hs
      change τ.pay s a y + c.V z h (τ.move s a y) ≤ C; linarith
    have ab : ∀ y, |F y| ≤ C := fun y => by rw [abs_of_nonneg (F0 y)]; exact F1 y
    have iF : Integrable F (T (s, a)) := bdd_int mF ab
    have k1 : ∫ y, (τ.pay s a y + Frozen.best τ T h (τ.move s a y)) ∂(T (s, a)) ≤ ∫ y, F y ∂(T (s, a)) + h * (c.under z + C * √ζ) := by
      have := integral_mono (best_int h s a) (iF.add (integrable_const (h * (c.under z + C * √ζ)))) fun y => by
        have := ih _ (E.step a y hs)
        simp only [Pi.add_apply, hF]; linarith
      refine this.trans (le_of_eq ?_)
      rw [integral_add' iF (integrable_const _)]; simp
    have k3 : ∫ y, F y ∂(T (s, a)) ≤ aim τ M x c.V z h s a + C * √ζ := by
      rcases hz s a with hz | hz
      · have k2 := (abs_le.1 (hz F mF C ab (∫ y, F y ∂(M.guess (z, (s, a)))))).2
        unfold aim vari; linarith
      · have k2 := (abs_le.1 (near_move hC hζ hz mF F0 F1)).2
        have := Real.sqrt_nonneg (vari (M.guess (z, (s, a))) F * (Real.exp (x z s a) - 1))
        unfold aim; linarith
    have k4 : ∫ y, (τ.pay s a y + Frozen.best τ T h (τ.move s a y)) ∂(T (s, a)) ≤ E.cap (h + 1) s := by
      have m := (best_mem (τ := τ) (T := T) h)
      exact (mean_mem' ((pay_meas' s a).add (m.1.comp (move_meas' s a))) (fun y => add_nonneg (τ.pay_nonneg _ _ _) (m.2 _).1)
        fun y => (add_le_add_right (best_le_cap E h _ (E.step a y hs)) _).trans (E.cap_step a y hs)).2
    have k5 := hr z a hs
    have hu : 0 ≤ (h : ℝ) * (c.under z + C * √ζ) := by positivity
    push_cast
    rcases min_le_iff.1 k5 with g | g <;> linarith

end Best

/-- A running bound on the tolls of the episodes to come. An episode that starts from the memory `z` is charged `toll z`. -/
structure Purse (τ : Task S A Y) (M : Memo S A Y Z) (H : ℕ) (T : Kernel (S × A) Y) (toll : Z → ℝ) (f : Full S Z → A) where
  acc : ℕ → Full S Z → ℝ
  nonneg : ∀ n x, 0 ≤ acc n x
  int : ∀ n x, Integrable (fun y => acc n (next τ M H x (f x) y)) (T (x.1, f x))
  step : ∀ n x, (if x.2.2.2 = H then toll x.2.1 else 0) + ∫ y, acc n (next τ M H x (f x) y) ∂(T (x.1, f x)) ≤ acc (n + 1) x

variable {c : Claims τ M E} {x : Z → S → A → ℝ} {f : Full S Z → A} {L : Ledger M T κ κ' ℓ} {toll : Z → ℝ}

/-- What a life of `n` more steps can still draw on: its pay and fees, the tolls of the episodes to come, and `K` for each unit of information. -/
noncomputable def fund (u : Full S Z → ℝ) (L : Ledger M T κ κ' ℓ) (B : Purse τ M H T toll f) (K : ℝ) (n : ℕ) (p : Full S Z) : ℝ :=
  run τ M H u f T n p + B.acc n p + K * L.room n p.2.1

variable [IsMarkovKernel T] (B : Purse τ M H T toll f) (ht0 : ∀ z, 0 ≤ toll z) {u : Full S Z → ℝ} {lam b K : ℝ} (hu : Covers x c L lam b u) (mf : Measurable f)
  (hf : Loyal c f L) (hC : 0 < C) (hb0 : 0 ≤ b) (hK : 0 ≤ K) (hℓ : 0 < ℓ)

include hu mf hb0 in
lemma fund_int (n : ℕ) (p : Full S Z) : Integrable (fun y => fund u L B K n (next τ M H p (f p) y)) (T (p.1, f p)) := by
  obtain ⟨m, bd⟩ := run_mem (τ := τ) (M := M) (H := H) (C := b) hu.meas (fun p => ⟨hu.nonneg p, hu.le p⟩) mf T hb0 n
  have h : Measurable fun y => run τ M H u f T n (next τ M H p (f p) y) := m.comp (next_meas' p (f p))
  exact ((bdd_int h fun y => by rw [abs_of_nonneg (bd _).1]; exact (bd _).2).add (B.int n p)).add ((Refreeze.room_int n p).const_mul K)

include hu mf hC hb0 hK in
lemma fund_step (n : ℕ) (p : Full S Z) :
    ∫ y, (τ.pay p.1 (f p) y + fund u L B K n (next τ M H p (f p) y)) ∂(T (p.1, f p)) + u p
      + (if p.2.2.2 = H then toll p.2.1 else 0) + K * L.gain p.2.1 p.1 (f p) ≤ fund u L B K (n + 1) p := by
  obtain ⟨m, bd⟩ := run_mem (τ := τ) (M := M) (H := H) (C := b) hu.meas (fun p => ⟨hu.nonneg p, hu.le p⟩) mf T hb0 n
  have h : Measurable fun y => run τ M H u f T n (next τ M H p (f p) y) := m.comp (next_meas' p (f p))
  have ir : Integrable (fun y => run τ M H u f T n (next τ M H p (f p) y)) (T (p.1, f p)) :=
    bdd_int h fun y => by rw [abs_of_nonneg (bd _).1]; exact (bd _).2
  have ip := pay_int (τ := τ) (T := T) p.1 (f p)
  have i1 : Integrable (fun y => τ.pay p.1 (f p) y + u p + run τ M H u f T n (next τ M H p (f p) y)) (T (p.1, f p)) :=
    (ip.add (integrable_const _)).add ir
  have i2 := B.int n p
  have i3 := (Refreeze.room_int (τ := τ) (H := H) (L := L) (f := f) n p).const_mul K
  have e : ∀ y, τ.pay p.1 (f p) y + fund u L B K n (next τ M H p (f p) y) =
      (τ.pay p.1 (f p) y + u p + run τ M H u f T n (next τ M H p (f p) y)) + B.acc n (next τ M H p (f p) y)
        + K * L.room n (next τ M H p (f p) y).2.1 - u p := fun y => by unfold fund; ring
  simp only [e]
  have i4 : Integrable (fun y => τ.pay p.1 (f p) y + u p + run τ M H u f T n (next τ M H p (f p) y) + B.acc n (next τ M H p (f p) y)) (T (p.1, f p)) :=
    i1.add i2
  have i5 : Integrable (fun y => τ.pay p.1 (f p) y + u p + run τ M H u f T n (next τ M H p (f p) y) + B.acc n (next τ M H p (f p) y)
      + K * L.room n (next τ M H p (f p) y).2.1) (T (p.1, f p)) := i4.add i3
  rw [integral_sub i5 (integrable_const _), integral_add i4 i3, integral_add i1 i2, integral_const_mul]
  have r1 : ∫ y, L.room n (next τ M H p (f p) y).2.1 ∂(T (p.1, f p)) + L.gain p.2.1 p.1 (f p) ≤ L.room (n + 1) p.2.1 := by
    have h0 := integral_mono (Refreeze.room_int (τ := τ) (H := H) (L := L) (f := f) n p) (integrable_const (L.room (n + 1) p.2.1 - L.gain p.2.1 p.1 (f p))) fun y => by
      have := L.room_step n p.2.1 p.1 (f p) y; dsimp only; rw [next_live]; linarith
    simp only [integral_const, probReal_univ, one_smul] at h0; linarith
  have r2 := mul_le_mul_of_nonneg_left r1 hK
  have r3 := B.step n p
  simp only [integral_const, probReal_univ, one_smul]
  unfold fund; rw [run]; linarith

variable {v : ℝ}

/-- With `q` whole episodes to come, the fund holds at least `q` times `v`. -/
def Funds (H : ℕ) (s0 : S) (u : Full S Z → ℝ) (L : Ledger M T κ κ' ℓ) (B : Purse τ M H T toll f) (K v : ℝ) (q : ℕ) : Prop :=
  ∀ p, Fresh H s0 p → q * v ≤ fund u L B K (q * H) p

include ht0 hu mf hC hb0 hK in
/-- Whatever happens in the rest of an episode, the episodes after it are still paid for. -/
lemma fund_floor {q : ℕ} (hq : Funds H s0 u L B K v q) : ∀ j p, p.2.2.2 = j + 1 → E.on (j + 1) p.1 →
    q * v + (j + 1 : ℕ) * (lam * c.under p.2.2.1) + (if p.2.2.2 = H then toll p.2.1 else 0)
      + K * L.gain p.2.1 p.1 (f p) ≤ fund u L B K (q * H + (j + 1)) p := by
  intro j
  induction j with
  | zero =>
    intro p hp hs
    refine le_trans ?_ (fund_step B hu mf hC hb0 hK (q * H) p)
    have h1 : q * v ≤ ∫ y, (τ.pay p.1 (f p) y + fund u L B K (q * H) (next τ M H p (f p) y)) ∂(T (p.1, f p)) := by
      have := integral_mono (integrable_const (q * v)) ((pay_int p.1 (f p)).add (fund_int B hu mf hb0 (q * H) p)) fun y =>
        (hq _ (next_last E hp hs (f p) y)).trans (le_add_of_nonneg_left (τ.pay_nonneg _ _ _))
      simpa using this
    have h2 := hu.under p
    push_cast; linarith
  | succ j ih =>
    intro p hp hs
    refine le_trans ?_ (fund_step B hu mf hC hb0 hK (q * H + (j + 1)) p)
    have h1 : q * v + (j + 1 : ℕ) * (lam * c.under p.2.2.1) ≤
        ∫ y, (τ.pay p.1 (f p) y + fund u L B K (q * H + (j + 1)) (next τ M H p (f p) y)) ∂(T (p.1, f p)) := by
      have := integral_mono (integrable_const (q * v + (j + 1 : ℕ) * (lam * c.under p.2.2.1)))
        ((pay_int p.1 (f p)).add (fund_int B hu mf hb0 (q * H + (j + 1)) p)) fun y => by
          have h := ih (next τ M H p (f p) y) (by rw [next_more hp]) (by rw [next_more hp]; exact E.step _ y hs)
          have a0 : 0 ≤ (if (next τ M H p (f p) y).2.2.2 = H then toll (next τ M H p (f p) y).2.1 else 0) :=
            by split_ifs; exacts [ht0 _, le_rfl]
          have a1 := mul_nonneg hK (L.gain_nonneg (next τ M H p (f p) y).2.1 (next τ M H p (f p) y).1 (f (next τ M H p (f p) y)))
          have a2 := τ.pay_nonneg p.1 (f p) y
          have a3 : (next τ M H p (f p) y).2.2.1 = p.2.2.1 := by rw [next_more hp]
          rw [a3] at h
          simp only [Pi.add_apply]; linarith
      simpa using this
    have h2 := hu.under p
    push_cast at h1 ⊢; linarith

variable {η k μ ζ : ℝ} (hη : 0 < η) (hηC : η * C ≤ 1) (hx0 : ∀ z s a, 0 ≤ x z s a) (hk : 0 ≤ k)
  (price : ∀ {z z'} s a, L.Older z z' → L.spent z z' + L.gain z' s a < ℓ → x z s a ≤ k * L.gain z' s a)
  (hζ : 0 ≤ ζ) (hμ0 : 0 ≤ μ) (hμ : μ ≤ lam) (hKle : lam * (17 * k / η) + (lam + 1) * (C / ℓ) ≤ K)

/-- What is to be shown of a state with `j` steps of the episode left: the value `v` of each later episode, what the plan `act z` is worth in the world,
and `μ` times the claim above that worth, are in the fund, up to the price `η C² / 4` of the bend and `g` for each step. -/
noncomputable def due (T : Kernel (S × A) Y) (c : Claims τ M E) (η C μ g : ℝ) (z : Z) (j : ℕ) (R : ℝ) (s : S) : ℝ :=
  μ * (bent η C (R + c.V z j s) + j * (c.under z - g) - R - worth τ T (c.act z) j s - η * C ^ 2 / 4) + worth τ T (c.act z) j s

variable [Finite A] [Nonempty A]

include ht0 hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hζ hμ0 hμ hKle in
lemma due_step {q : ℕ} (hq : Funds H s0 u L B K v q) {z : Z} (hz : ∀ s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a) ∨ Near (M.guess (z, (s, a))) (T (s, a)) ζ)
    {j : ℕ} {p : Full S Z} {R : ℝ} (hp : p.2.2.2 = j + 1) (hs : E.on (j + 1) p.1) (hpz : p.2.2.1 = z) (ho : L.Older z p.2.1) (hR : 0 ≤ R)
    (hRC : R + E.cap (j + 1) p.1 ≤ C)
    (hn : L.spent z p.2.1 + L.gain p.2.1 p.1 (f p) < ℓ → ∀ y,
      due T c η C μ (17 * ζ / η) z j (R + τ.pay p.1 (f p) y) (τ.move p.1 (f p) y) + q * v
        ≤ fund u L B K (q * H + j) (next τ M H p (f p) y) + (lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p))) :
    due T c η C μ (17 * ζ / η) z (j + 1) R p.1 + q * v + (if p.2.2.2 = H then toll p.2.1 else 0)
      ≤ fund u L B K (q * H + (j + 1)) p + (lam + 1) * (C / ℓ) * L.spent z p.2.1 := by
  have V0 := c.V_nonneg z (j + 1) p.1
  have V1 := c.V_cap z hs
  have g0 := L.gain_nonneg p.2.1 p.1 (f p)
  have ma : ∀ h, Measurable (c.act z h) := fun h => (c.act_meas h).comp (f := fun s => (z, s)) (measurable_const.prodMk measurable_id)
  have w0 := ((worth_mem (τ := τ) (T := T) ma (j + 1)).2 p.1).1
  have w1 := worth_le_cap (T := T) ma E (j + 1) p.1 hs
  have wm := worth_mem (τ := τ) (T := T) ma j
  have u0 := c.under_nonneg z
  have cl : 0 ≤ C / ℓ := by positivity
  have lam0 : 0 ≤ lam := hμ0.trans hμ
  set e := 17 * ζ / η with he
  have e0 : 0 ≤ e := by positivity
  by_cases hg : L.spent z p.2.1 + L.gain p.2.1 p.1 (f p) < ℓ
  · have ha : f p = c.act z j p.1 := by rw [hf p (by rw [hpz]; linarith)]; unfold Claims.play; rw [hpz, hp]; rfl
    set a := f p with hadef
    have ip := pay_int (τ := τ) (T := T) p.1 a
    have hn' := hn hg
    have iS : Integrable (fun y => τ.pay p.1 a y + fund u L B K (q * H + j) (next τ M H p a y)) (T (p.1, a)) :=
      ip.add (fund_int B hu mf hb0 _ p)
    let g : Y → ℝ := fun y => τ.pay p.1 a y + c.V z j (τ.move p.1 a y)
    have mg : Measurable g := (pay_meas' _ _).add ((V_meas' c z j).comp (move_meas' _ _))
    have gn : ∀ y, 0 ≤ g y := fun y => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)
    have gR : ∀ y, R + g y ≤ C := fun y => by
      have h1 := c.V_cap z (E.step a y hs); have h2 := E.cap_step a y hs
      change R + (τ.pay p.1 a y + c.V z j (τ.move p.1 a y)) ≤ C; linarith
    have mb : Measurable fun y => bent η C (R + g y) := (mg.const_add R).add ((((mg.const_add R).sub_const _).pow_const 2).const_mul η)
    have ib : Integrable (fun y => bent η C (R + g y)) (T (p.1, a)) := bdd_int mb (B := C + η * C ^ 2 / 4) fun y => by
      rw [abs_of_nonneg ((add_nonneg hR (gn y)).trans (le_bent hη.le _))]
      exact (bent_le hη.le (add_nonneg hR (gn y)) (gR y)).trans (by linarith [gR y])
    have iw : Integrable (fun y => worth τ T (c.act z) j (τ.move p.1 a y)) (T (p.1, a)) :=
      bdd_int (wm.1.comp (move_meas' p.1 a)) fun y => by rw [abs_of_nonneg (wm.2 _).1]; exact (wm.2 _).2
    have ew : worth τ T (c.act z) (j + 1) p.1 = ∫ y, τ.pay p.1 a y ∂(T (p.1, a)) + ∫ y, worth τ T (c.act z) j (τ.move p.1 a y) ∂(T (p.1, a)) := by
      rw [worth, ← ha, integral_add ip iw]
    -- the claim, one step on
    have sc : μ * bent η C (R + c.V z (j + 1) p.1) ≤ μ * (∫ y, bent η C (R + g y) ∂(T (p.1, a)) + 17 * x z p.1 a / η + e + 2 * exceed x c z j p.1) := by
      refine mul_le_mul_of_nonneg_left ?_ hμ0
      have h0 : c.V z (j + 1) p.1 - aim τ M x c.V z j p.1 (c.act z j p.1) ≤ exceed x c z j p.1 := le_max_right _ _
      rw [← ha] at h0; unfold aim at h0
      have x1 := hx0 z p.1 a
      rcases hz p.1 a with h | h
      · have := step_cost h x1 hη hηC mg gn (fun y => by linarith [gR y]) hR V0 (by linarith) gR (exceed_mem (x := x) (c := c) hC.le z j p.1).1 (by linarith)
        linarith
      · have h' := h.mono (le_max_right (x z p.1 a) ζ)
        have r : √(vari (M.guess (z, (p.1, a))) g * (Real.exp (x z p.1 a) - 1)) ≤ √(vari (M.guess (z, (p.1, a))) g * (Real.exp (max (x z p.1 a) ζ) - 1)) :=
          Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (sub_le_sub_right (Real.exp_le_exp.2 (le_max_left _ _)) _) (vari_nonneg _ _))
        have := step_cost h' (x1.trans (le_max_left _ _)) hη hηC mg gn (fun y => by linarith [gR y]) hR V0 (by linarith) gR
          (exceed_mem (x := x) (c := c) hC.le z j p.1).1 (by linarith)
        have m1 : max (x z p.1 a) ζ ≤ x z p.1 a + ζ := max_le (by linarith) (by linarith)
        have m2 : 17 * max (x z p.1 a) ζ / η ≤ 17 * x z p.1 a / η + e := by
          rw [he, ← add_div, div_le_div_iff_of_pos_right hη]; linarith
        linarith
    have s3 : μ * (∫ y, bent η C (R + g y) ∂(T (p.1, a)) + j * (c.under z - e) - R - worth τ T (c.act z) (j + 1) p.1 - η * C ^ 2 / 4)
        + worth τ T (c.act z) (j + 1) p.1 + q * v
        ≤ ∫ y, (τ.pay p.1 a y + fund u L B K (q * H + j) (next τ M H p a y)) ∂(T (p.1, a))
          + (lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 a) := by
      have j4 : Integrable (fun y => bent η C (R + g y) - τ.pay p.1 a y) (T (p.1, a)) := ib.sub ip
      have j2 : Integrable (fun y => μ * (bent η C (R + g y) - τ.pay p.1 a y - worth τ T (c.act z) j (τ.move p.1 a y))) (T (p.1, a)) :=
        (j4.sub iw).const_mul μ
      have j3 : Integrable (fun y => τ.pay p.1 a y + worth τ T (c.act z) j (τ.move p.1 a y)) (T (p.1, a)) := ip.add iw
      have j1 : Integrable (fun y => μ * (bent η C (R + g y) - τ.pay p.1 a y - worth τ T (c.act z) j (τ.move p.1 a y))
          + (τ.pay p.1 a y + worth τ T (c.act z) j (τ.move p.1 a y))) (T (p.1, a)) := j2.add j3
      have := integral_mono (j1.add (integrable_const (μ * (j * (c.under z - e) - R - η * C ^ 2 / 4) + q * v)))
        (iS.add (integrable_const ((lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 a)))) fun y => by
          have h := hn' y
          unfold due at h
          rw [add_assoc R] at h
          simp only [Pi.add_apply, g]
          linarith
      rw [integral_add' j1 (integrable_const _), integral_add' iS (integrable_const _),
        integral_add j2 j3, integral_const_mul, integral_sub j4 iw, integral_sub ib ip,
        integral_add ip iw] at this
      simp only [integral_const, probReal_univ, one_smul] at this
      rw [ew]
      linarith
    have s4 := fund_step B hu mf hC hb0 hK (q * H + j) p
    have s5 := price p.1 a ho hg
    have s6 : 17 * x z p.1 a / η ≤ 17 * k / η * L.gain p.2.1 p.1 a := by
      rw [div_mul_eq_mul_div, div_le_div_iff_of_pos_right hη]; linarith
    have er : lam * (2 * exceed x c z j p.1 + c.under z) ≤ u p := by
      have h := hu.err p (by rw [hpz]; linarith)
      rw [hpz, hp] at h; exact h
    have o0 := (exceed_mem (x := x) (c := c) hC.le z j p.1).1
    have er' : μ * (2 * exceed x c z j p.1 + c.under z) ≤ u p := (mul_le_mul_of_nonneg_right hμ (by positivity)).trans er
    have x0 : 0 ≤ 17 * x z p.1 a / η := by have := hx0 z p.1 a; positivity
    have s7 : μ * (17 * x z p.1 a / η) ≤ lam * (17 * k / η) * L.gain p.2.1 p.1 a := by
      rw [mul_assoc]; exact (mul_le_mul_of_nonneg_right hμ x0).trans (mul_le_mul_of_nonneg_left s6 lam0)
    have s8 := mul_le_mul_of_nonneg_right hKle g0
    rw [← hadef] at s4
    have e1 : (q * H + (j + 1)) = q * H + j + 1 := by ring
    rw [e1]
    unfold due
    push_cast; linarith
  · have h1 := bent_le (C := C) hη.le (add_nonneg hR V0) (by linarith)
    have h2 := fund_floor B ht0 hu mf hC hb0 hK hq j p hp hs
    have h3 : C ≤ C / ℓ * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p)) := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hℓ]; exact mul_le_mul_of_nonneg_left (not_lt.1 hg) hC.le
    have h3' := mul_le_mul_of_nonneg_left h3 (show 0 ≤ lam + 1 by linarith)
    have h4 := c.V_le z (j + 1) p.1
    have h5 : 0 ≤ lam * (17 * k / η) * L.gain p.2.1 p.1 (f p) := by positivity
    have s8 := mul_le_mul_of_nonneg_right hKle g0
    rw [hpz] at h2
    have u1 : 0 ≤ ((j + 1 : ℕ) : ℝ) * c.under z := mul_nonneg (Nat.cast_nonneg _) u0
    have k1 : due T c η C μ e z (j + 1) R p.1 ≤ lam * (C + (j + 1 : ℕ) * c.under z) + C := by
      unfold due
      have a1 : bent η C (R + c.V z (j + 1) p.1) + (j + 1 : ℕ) * (c.under z - e) - R - worth τ T (c.act z) (j + 1) p.1 - η * C ^ 2 / 4
          ≤ C + (j + 1 : ℕ) * c.under z := by
        have := mul_nonneg (Nat.cast_nonneg (α := ℝ) (j + 1)) e0
        linarith
      have a2 := mul_le_mul_of_nonneg_left a1 hμ0
      have a3 := mul_le_mul_of_nonneg_right hμ (show 0 ≤ C + (j + 1 : ℕ) * c.under z by linarith)
      linarith
    linarith

include ht0 hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hζ hμ0 hμ hKle in
/-- **Inside an episode**, of an agent that follows the plan of the episode's first memory until that is spent, and any plan from then on. -/
lemma due_le {q : ℕ} (hq : Funds H s0 u L B K v q) {z : Z} (hz : ∀ s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a) ∨ Near (M.guess (z, (s, a))) (T (s, a)) ζ) : ∀ j p R,
    p.2.2.2 = j + 1 → E.on (j + 1) p.1 → p.2.2.1 = z → L.Older z p.2.1 → 0 ≤ L.spent z p.2.1 → 0 ≤ R → R + E.cap (j + 1) p.1 ≤ C →
    due T c η C μ (17 * ζ / η) z (j + 1) R p.1 + q * v + (if p.2.2.2 = H then toll p.2.1 else 0)
      ≤ fund u L B K (q * H + (j + 1)) p + (lam + 1) * (C / ℓ) * L.spent z p.2.1 := by
  have lam0 : 0 ≤ lam := hμ0.trans hμ
  intro j
  induction j with
  | zero =>
    intro p R hp hs hpz ho hs0 hR hRC
    refine due_step B ht0 hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hζ hμ0 hμ hKle hq hz hp hs hpz ho hR hRC fun _ y => ?_
    have h1 := hq _ (next_last (τ := τ) (M := M) E hp hs (f p) y)
    have h2 := E.cap_step (f p) y hs
    have h3 := E.cap_nonneg 0 (τ.move p.1 (f p) y)
    have h4 := τ.pay_nonneg p.1 (f p) y
    have h5 := bent_le (C := C) hη.le (add_nonneg hR h4) (by linarith)
    have h6 : 0 ≤ (lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p)) :=
      mul_nonneg (by positivity) (add_nonneg hs0 (L.gain_nonneg _ _ _))
    unfold due worth
    rw [c.V_zero, add_zero, Nat.cast_zero, zero_mul, add_zero, add_zero, add_zero]
    have h7 := mul_nonneg hμ0 (show 0 ≤ (R + τ.pay p.1 (f p) y + η * C ^ 2 / 4) - bent η C (R + τ.pay p.1 (f p) y) by linarith)
    linarith
  | succ j ih =>
    intro p R hp hs hpz ho hs0 hR hRC
    refine due_step B ht0 hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hζ hμ0 hμ hKle hq hz hp hs hpz ho hR hRC fun _ y => ?_
    have en := next_more (τ := τ) (M := M) (H := H) hp (f p) y
    have h1 := ih (next τ M H p (f p) y) (R + τ.pay p.1 (f p) y) (by rw [en]) (by rw [en]; exact E.step _ y hs) (by rw [en]; exact hpz)
      (by rw [en]; exact L.older_step _ _ y ho) (by rw [en]; dsimp only; rw [L.spent_step]; exact add_nonneg hs0 (L.gain_nonneg _ _ _))
      (add_nonneg hR (τ.pay_nonneg _ _ _)) (by rw [en]; have := E.cap_step (f p) y hs; dsimp only; linarith)
    have a0 : 0 ≤ (if (next τ M H p (f p) y).2.2.2 = H then toll (next τ M H p (f p) y).2.1 else 0) :=
      by split_ifs; exacts [ht0 _, le_rfl]
    have e1 : (next τ M H p (f p) y).1 = τ.move p.1 (f p) y := by rw [en]
    rw [next_live] at a0
    rw [next_live, L.spent_step, e1] at h1
    linarith

include ht0 hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hζ hKle in
/-- **Inside an episode in a world with a gap.** As long as the actions are best the claim is not needed. At the first that is not, the rest of the
episode loses at least `Δ` in the mean, and a third of that pays for the bend. -/
lemma seek_le {q : ℕ} {Δ t : ℝ} (hq : Funds H s0 u L B K v q) (hr : Raises x c) {z : Z} (hz : ∀ s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a) ∨ Near (M.guess (z, (s, a))) (T (s, a)) ζ)
    (hlam : 4 / 3 ≤ lam) (hgap : Gap E T Δ) (ht : 0 ≤ t)
    (hΔ : 4 / 3 * (H * (C * √ζ + 17 * ζ / η) + η * C ^ 2 / 4) ≤ Δ / 3 + t) : ∀ j p, j < H →
    p.2.2.2 = j + 1 → E.on (j + 1) p.1 → p.2.2.1 = z → L.Older z p.2.1 → 0 ≤ L.spent z p.2.1 →
    Frozen.best τ T (j + 1) p.1 + q * v + (if p.2.2.2 = H then toll p.2.1 else 0)
      ≤ fund u L B K (q * H + (j + 1)) p + (lam + 1) * (C / ℓ) * L.spent z p.2.1 + t := by
  have ma : ∀ h, Measurable (c.act z h) := fun h => (c.act_meas h).comp (f := fun s => (z, s)) (measurable_const.prodMk measurable_id)
  have cl : 0 ≤ C / ℓ := by positivity
  have lam0 : 0 ≤ lam := by linarith
  -- one step, if what is left after it is paid for
  have step : ∀ j p, j < H → p.2.2.2 = j + 1 → E.on (j + 1) p.1 → p.2.2.1 = z → L.Older z p.2.1 → 0 ≤ L.spent z p.2.1 →
      (∀ y, Frozen.best τ T j (τ.move p.1 (f p) y) + q * v ≤
        fund u L B K (q * H + j) (next τ M H p (f p) y) + (lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p)) + t) →
      Frozen.best τ T (j + 1) p.1 + q * v + (if p.2.2.2 = H then toll p.2.1 else 0)
        ≤ fund u L B K (q * H + (j + 1)) p + (lam + 1) * (C / ℓ) * L.spent z p.2.1 + t := by
    intro j p hj hp hs hpz ho hs0 hn
    have g0 := L.gain_nonneg p.2.1 p.1 (f p)
    have s8 := mul_le_mul_of_nonneg_right hKle g0
    have s9 : 0 ≤ lam * (17 * k / η) * L.gain p.2.1 p.1 (f p) := by positivity
    have bC := (best_le_cap (T := T) E (j + 1) p.1 hs).trans (E.cap_le hs)
    by_cases hg : L.spent z p.2.1 + L.gain p.2.1 p.1 (f p) < ℓ
    · have ha : f p = c.act z j p.1 := by rw [hf p (by rw [hpz]; linarith)]; unfold Claims.play; rw [hpz, hp]; rfl
      rcases hgap j p.1 (f p) hj hs with h | h
      · have iS : Integrable (fun y => τ.pay p.1 (f p) y + fund u L B K (q * H + j) (next τ M H p (f p) y)) (T (p.1, f p)) :=
          (pay_int _ _).add (fund_int B hu mf hb0 _ p)
        have := integral_mono ((best_int (τ := τ) (T := T) j p.1 (f p)).add (integrable_const (q * v)))
          (iS.add (integrable_const ((lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p)) + t))) fun y => by
            have := hn y; simp only [Pi.add_apply]; linarith
        rw [integral_add' (best_int j p.1 (f p)) (integrable_const _), integral_add' iS (integrable_const _)] at this
        simp only [integral_const, probReal_univ, one_smul] at this
        change look τ T j p.1 (f p) + _ ≤ _ at this
        have s4 := fund_step B hu mf hC hb0 hK (q * H + j) p
        have un := hu.nonneg p
        have e1 : q * H + (j + 1) = q * H + j + 1 := by ring
        rw [h] at this
        rw [e1]; linarith
      · have d := due_le (μ := 4 / 3) B ht0 hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hζ (by norm_num) hlam hKle hq hz j p 0 hp hs hpz ho hs0 le_rfl
          (by rw [zero_add]; exact E.cap_le hs)
        have o := claims_near (E := E) hC.le hr hζ hz (j + 1) p.1 hs
        have w := worth_le_look (τ := τ) (T := T) ma (worth_le_best ma j) p.1
        rw [← ha] at w
        have b := le_bent (C := C) hη.le (0 + c.V z (j + 1) p.1)
        unfold due at d
        have e0 : 0 ≤ C * √ζ + 17 * ζ / η := by positivity
        have jH : ((j + 1 : ℕ) : ℝ) * (C * √ζ + 17 * ζ / η) ≤ H * (C * √ζ + 17 * ζ / η) := mul_le_mul_of_nonneg_right (Nat.cast_le.2 (by omega)) e0
        rw [mul_sub] at d
        rw [mul_add] at o jH
        linarith
    · have h2 := fund_floor B ht0 hu mf hC hb0 hK hq j p hp hs
      have h3 : C ≤ C / ℓ * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p)) := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hℓ]; exact mul_le_mul_of_nonneg_left (not_lt.1 hg) hC.le
      have h4 := mul_nonneg lam0 (hC.le.trans h3)
      have u1 : 0 ≤ ((j + 1 : ℕ) : ℝ) * (lam * c.under p.2.2.1) := mul_nonneg (Nat.cast_nonneg _) (mul_nonneg lam0 (c.under_nonneg _))
      linarith
  intro j
  induction j with
  | zero =>
    intro p hj hp hs hpz ho hs0
    refine step 0 p hj hp hs hpz ho hs0 fun y => ?_
    have h1 := hq _ (next_last (τ := τ) (M := M) E hp hs (f p) y)
    have h6 : 0 ≤ (lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p)) :=
      mul_nonneg (by positivity) (add_nonneg hs0 (L.gain_nonneg _ _ _))
    change 0 + _ ≤ _
    rw [add_zero]; linarith
  | succ j ih =>
    intro p hj hp hs hpz ho hs0
    refine step (j + 1) p hj hp hs hpz ho hs0 fun y => ?_
    have en := next_more (τ := τ) (M := M) (H := H) hp (f p) y
    have h1 := ih (next τ M H p (f p) y) (by omega) (by rw [en]) (by rw [en]; exact E.step _ y hs) (by rw [en]; exact hpz)
      (by rw [en]; exact L.older_step _ _ y ho) (by rw [en]; dsimp only; rw [L.spent_step]; exact add_nonneg hs0 (L.gain_nonneg _ _ _))
    have a0 : 0 ≤ (if (next τ M H p (f p) y).2.2.2 = H then toll (next τ M H p (f p) y).2.1 else 0) :=
      by split_ifs; exacts [ht0 _, le_rfl]
    have e1 : (next τ M H p (f p) y).1 = τ.move p.1 (f p) y := by rw [en]
    rw [next_live] at a0
    rw [next_live, L.spent_step, e1] at h1
    linarith

/-- What an episode is charged when the memory is off by `ζ` in a direction the bonus does not cover: `y² / max Δ y`, with `y = H C √ζ`. -/
noncomputable def dues (H : ℕ) (C Δ ζ : ℝ) : ℝ := 50 * ((H * C * √ζ) ^ 2 / max Δ (H * C * √ζ))

lemma dues_nonneg (hC : 0 ≤ C) (Δ ζ : ℝ) : 0 ≤ dues H C Δ ζ := by
  unfold dues; have : 0 ≤ max Δ (H * C * √ζ) := le_max_of_le_right (by positivity)
  positivity

/-- **Episode by episode in a world with a gap.** Every episode earns the best there is, up to what the fund charges. -/
theorem seek_funds (B : Purse τ M H T toll f) (hu : Covers x c L lam b u) (mf : Measurable f) (hf : Loyal c f L) (hC : 0 < C) (hb0 : 0 ≤ b) (hK : 0 ≤ K)
    (hℓ : 0 < ℓ) (hx0 : ∀ z s a, 0 ≤ x z s a) (hk : 0 ≤ k)
    (price : ∀ {z z'} s a, L.Older z z' → L.spent z z' + L.gain z' s a < ℓ → x z s a ≤ k * L.gain z' s a) {Δ : ℝ} (hΔ : 0 < Δ) (hΔC : Δ ≤ C)
    (hKle : lam * (34 * k * C ^ 2 / Δ) + (lam + 1) * (C / ℓ) ≤ K) (hH : 0 < H) (hlam : 4 / 3 ≤ lam) (hr : Raises x c) (hgap : Gap E T Δ) {ζ : Z → ℝ}
    (hζ : ∀ z, 0 ≤ ζ z) (hz : ∀ z s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a) ∨ Near (M.guess (z, (s, a))) (T (s, a)) (ζ z))
    (ht : ∀ z, min C (dues H C Δ (ζ z)) ≤ toll z) (q : ℕ) : Funds H s0 u L B K (Frozen.best τ T H s0) q := by
  have ht0 : ∀ z, 0 ≤ toll z := fun z => (le_min hC.le (dues_nonneg hC.le _ _)).trans (ht z)
  have lam0 : 0 ≤ lam := by linarith
  induction q with
  | zero =>
    intro p _
    rw [Nat.cast_zero, zero_mul, Nat.zero_mul]
    unfold fund
    exact add_nonneg (add_nonneg le_rfl (B.nonneg _ _)) (mul_nonneg hK (L.room_nonneg _ _))
  | succ q ih =>
    intro p hp
    have H1 : (1 : ℝ) ≤ H := Nat.one_le_cast.2 hH
    obtain ⟨j, hj⟩ : ∃ j, H = j + 1 := ⟨H - 1, by omega⟩
    obtain ⟨h1, h2, h3⟩ := hp
    have on : E.on (j + 1) p.1 := by rw [h1, ← hj]; exact E.start
    have en : (q + 1) * H = q * H + (j + 1) := by rw [← hj]; ring
    rw [en]
    have T1 := ht p.2.1
    have T0 : dues H C Δ (ζ p.2.1) ≤ C → 50 * ((H * C * √(ζ p.2.1)) ^ 2 / max Δ (H * C * √(ζ p.2.1))) ≤ toll p.2.1 := fun h => by
      rwa [min_eq_right h] at T1
    have T2 : C < dues H C Δ (ζ p.2.1) → C ≤ toll p.2.1 := fun h => by rwa [min_eq_left h.le] at T1
    unfold dues at T0 T2
    set y := H * C * √(ζ p.2.1) with hy
    have ζ0 := hζ p.2.1
    have y0 : 0 ≤ y := by positivity
    have y2 : H * ζ p.2.1 * C ^ 2 ≤ y ^ 2 := by
      rw [hy, mul_pow, mul_pow, Real.sq_sqrt ζ0]
      have : 0 ≤ ζ p.2.1 * C ^ 2 := by positivity
      have h5 := mul_le_mul_of_nonneg_right (show (H : ℝ) ≤ H ^ 2 by nlinarith) this
      linarith
    have cut : 50 * (y ^ 2 / max Δ y) ≤ C → y ≤ C := fun h1 => by
      by_contra h2
      have h2 := not_le.1 h2
      have e : y ^ 2 / max Δ y = y := by rw [max_eq_right (by linarith), pow_two, mul_div_cancel_right₀ _ (by linarith)]
      rw [e] at h1; linarith
    rcases le_or_gt (50 * (y ^ 2 / max Δ y)) C with h' | h'
    · have h := cut h'
      have T0 := T0 h'
      -- a bend for this episode alone
      set w := max (Δ / 2) y with hw
      have w0 : 0 < w := lt_max_of_lt_left (by linarith)
      have w1 : w ≤ C := max_le (by linarith) h
      have hη : 0 < w / C ^ 2 := by positivity
      have e1 : w / C ^ 2 * C ^ 2 = w := by field_simp
      have e2 : 17 * k / (w / C ^ 2) ≤ 34 * k * C ^ 2 / Δ := by
        rw [div_div_eq_mul_div, div_le_div_iff₀ w0 hΔ]
        have : 0 ≤ 34 * k * C ^ 2 := by positivity
        nlinarith [le_max_left (Δ / 2) y]
      have ks := mul_le_mul_of_nonneg_left e2 lam0
      have e3 : (H : ℝ) * (17 * ζ p.2.1 / (w / C ^ 2)) ≤ 17 * y ^ 2 / w := by
        rw [div_div_eq_mul_div, mul_div_assoc', div_le_div_iff_of_pos_right w0]; linarith
      have e4 : 4 / 3 * (H * (C * √(ζ p.2.1) + 17 * ζ p.2.1 / (w / C ^ 2)) + w / C ^ 2 * C ^ 2 / 4) ≤ Δ / 3 + toll p.2.1 := by
        have e5 : (H : ℝ) * (C * √(ζ p.2.1) + 17 * ζ p.2.1 / (w / C ^ 2)) = y + H * (17 * ζ p.2.1 / (w / C ^ 2)) := by rw [hy]; ring
        rw [e1, e5]
        suffices 4 / 3 * (y + 17 * y ^ 2 / w + w / 4) ≤ Δ / 3 + 50 * (y ^ 2 / max Δ y) by linarith
        rcases le_total y (Δ / 2) with a | a
        · have r1 : w = Δ / 2 := max_eq_left a
          have r2 : max Δ y = Δ := max_eq_left (by linarith)
          rw [r1, r2]
          have r3 : 17 * y ^ 2 / (Δ / 2) = 34 * (y ^ 2 / Δ) := by field_simp; ring
          rw [r3]
          have r5 : 0 ≤ y ^ 2 / Δ := by positivity
          have r4 : 8 * y ≤ Δ + 16 * (y ^ 2 / Δ) := by
            have : Δ + 16 * (y ^ 2 / Δ) - 8 * y = (4 * y - Δ) ^ 2 / Δ := by field_simp; ring
            have : 0 ≤ (4 * y - Δ) ^ 2 / Δ := by positivity
            linarith
          linarith
        · have r1 : w = y := max_eq_right a
          have yp : 0 < y := by linarith
          have r3 : 17 * y ^ 2 / y = 17 * y := by field_simp
          have r2 : y / 2 ≤ y ^ 2 / max Δ y := by
            rw [le_div_iff₀ (lt_max_of_lt_left hΔ)]
            have : max Δ y ≤ 2 * y := max_le (by linarith) (by linarith)
            nlinarith
          rw [r1, r3]; linarith
      have hηC : w / C ^ 2 * C ≤ 1 := by
        rw [pow_two, div_mul_eq_mul_div, mul_div_mul_right _ _ hC.ne']; exact (div_le_one hC).2 w1
      have := seek_le (η := w / C ^ 2) (t := toll p.2.1) B ht0 hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price ζ0 (by linarith)
        ih hr (hz p.2.1) hlam hgap (ht0 _) e4 j p (by omega) (h3.trans hj) on h2 (L.older_refl _) (L.spent_self _).ge
      rw [L.spent_self, mul_zero, add_zero, ite_eq_left h3, h1, ← hj] at this
      rw [← hj]; push_cast at this ⊢; linarith
    · -- too far off for any claim
      have r := fund_floor B ht0 hu mf hC hb0 hK ih j p (h3.trans hj) on
      rw [ite_eq_left h3] at r
      have bC := (best_le_cap (T := T) E H s0 E.start).trans (E.cap_le E.start)
      have r2 := T2 h'
      have u1 : 0 ≤ ((j + 1 : ℕ) : ℝ) * (lam * c.under p.2.2.1) := mul_nonneg (Nat.cast_nonneg _) (mul_nonneg lam0 (c.under_nonneg _))
      have g1 := mul_nonneg hK (L.gain_nonneg p.2.1 p.1 (f p))
      push_cast at r u1 ⊢; linarith

end Life

/-! ### 2. Drawing a world's error in one direction afresh -/

section Trade

variable {k m : Type*} [Fintype k] [DecidableEq k] [Nonempty k] [Fintype m] [DecidableEq m]

/-- The part of a world's error `x` that a direction `e` sees is replaced by `ζ`, and given back. -/
noncomputable def flip (P : Matrix k k ℝ) (e : k → ℝ) : ((m → k → ℝ) × (m → ℝ)) →ₗ[ℝ] ((m → k → ℝ) × (m → ℝ)) where
  toFun p := (fun j => p.1 j + (p.2 j - e ⬝ᵥ p.1 j) • (P *ᵥ e), fun j => e ⬝ᵥ p.1 j)
  map_add' p q := by
    refine Prod.ext (funext fun j => ?_) (funext fun j => ?_)
    · simp only [Prod.fst_add, Prod.snd_add, Pi.add_apply, dotProduct_add]; module
    · simp [dotProduct_add]
  map_smul' c p := by
    refine Prod.ext (funext fun j => ?_) (funext fun j => ?_)
    · simp only [Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, dotProduct_smul, RingHom.id_apply]; module
    · simp [dotProduct_smul]

variable {P : Matrix k k ℝ} {e : k → ℝ}

lemma flip_flip (h1 : e ⬝ᵥ P *ᵥ e = 1) (p : (m → k → ℝ) × (m → ℝ)) : flip P e (flip P e p) = p := by
  have s : ∀ j, e ⬝ᵥ (p.1 j + (p.2 j - e ⬝ᵥ p.1 j) • (P *ᵥ e)) = p.2 j := fun j => by
    rw [dotProduct_add, dotProduct_smul, h1, smul_eq_mul]; ring
  refine Prod.ext (funext fun j => ?_) (funext fun j => ?_)
  · simp only [flip, LinearMap.coe_mk, AddHom.coe_mk, s]; module
  · simp only [flip, LinearMap.coe_mk, AddHom.coe_mk, s]

/-- Lebesgue measure on worlds and vectors. -/
noncomputable abbrev flat (k m : Type*) [Fintype k] [Fintype m] : Measure ((m → k → ℝ) × (m → ℝ)) := (volume : Measure (m → k → ℝ)).prod (volume : Measure (m → ℝ))

instance : (flat k m).IsAddHaarMeasure := by
  have h1 : (volume : Measure (k → ℝ)).IsAddHaarMeasure := inferInstance
  have h2 : (volume : Measure (m → k → ℝ)).IsAddHaarMeasure := Measure.pi.isAddHaarMeasure (fun _ : m => (volume : Measure (k → ℝ)))
  exact Measure.prod.instIsAddHaarMeasure _ _

lemma flip_volume (h1 : e ⬝ᵥ P *ᵥ e = 1) : MeasurePreserving (flip (m := m) P e) (flat k m) (flat k m) := by
  have c : flip (m := m) P e ∘ₗ flip P e = LinearMap.id := LinearMap.ext fun p => flip_flip h1 p
  have d : LinearMap.det (flip (m := m) P e) * LinearMap.det (flip (m := m) P e) = 1 := by rw [← LinearMap.det_comp, c, LinearMap.det_id]
  have d0 : LinearMap.det (flip (m := m) P e) ≠ 0 := fun h => by rw [h] at d; simp at d
  have d1 : |(LinearMap.det (flip (m := m) P e))⁻¹| = 1 := by
    have : |LinearMap.det (flip (m := m) P e)| = 1 := by
      rw [← sq_eq_sq₀ (abs_nonneg _) zero_le_one, sq_abs, pow_two, d, one_pow]
    rw [abs_inv, this, inv_one]
  refine ⟨(LinearMap.continuous_of_finiteDimensional _).measurable, ?_⟩
  rw [Measure.map_linearMap_addHaar_eq_smul_addHaar _ d0, d1]; simp

/-- The density of a standard normal vector. -/
noncomputable def bell (ζ : m → ℝ) : ℝ := Belief.normalVec (1 : Matrix m m ℝ) 0 ζ

lemma bell_nonneg (ζ : m → ℝ) : 0 ≤ bell ζ := normalVec_nonneg' _ _ _
lemma bell_meas : Measurable (bell (m := m)) := vec_meas _ _
lemma bell_eq (ζ : m → ℝ) : bell ζ = (√(2 * Real.pi) ^ Fintype.card m)⁻¹ * Real.exp (-(ζ ⬝ᵥ ζ) / 2) := by
  unfold bell Belief.normalVec Belief.energy; simp

lemma energy_flip (hP : P.PosDef) (h1 : e ⬝ᵥ P *ᵥ e = 1) (μ x : k → ℝ) (t : ℝ) :
    Belief.energy P μ (μ + (x + (t - e ⬝ᵥ x) • (P *ᵥ e))) = Belief.energy P μ (μ + x) + t ^ 2 - (e ⬝ᵥ x) ^ 2 := by
  have u : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det _).1 hP.isUnit
  have a : P⁻¹ *ᵥ (P *ᵥ e) = e := by rw [mulVec_mulVec, nonsing_inv_mul _ u, one_mulVec]
  have b : (P *ᵥ e) ⬝ᵥ (P⁻¹ *ᵥ x) = e ⬝ᵥ x := by
    have sy : (P⁻¹)ᵀ = P⁻¹ := by simpa [conjTranspose_eq_transpose_of_trivial] using hP.inv.isHermitian.eq
    rw [dotProduct_mulVec, ← mulVec_transpose, sy, a]
  unfold Belief.energy
  simp only [add_sub_cancel_left]
  rw [mulVec_add, mulVec_smul, a, dotProduct_add, add_dotProduct, add_dotProduct, smul_dotProduct, dotProduct_smul, smul_dotProduct, dotProduct_smul, b,
    dotProduct_comm x e, dotProduct_comm (P *ᵥ e) e, h1]
  simp only [smul_eq_mul]; ring

/-- The world `W`, with its error in the direction `e` replaced by `ζ`. -/
noncomputable def redraw (P : Matrix k k ℝ) (e : k → ℝ) (N W : m → k → ℝ) (ζ : m → ℝ) : m → k → ℝ :=
  fun j => W j + (ζ j - e ⬝ᵥ (W j - N j)) • (P *ᵥ e)

variable {S : Matrix k m ℝ}

lemma density_flip (hP : P.PosDef) (h1 : e ⬝ᵥ P *ᵥ e = 1) (W : m → k → ℝ) (ζ : m → ℝ) :
    Belief.belief P S (redraw P e (fun j i => S i j) W ζ) * bell (fun j => e ⬝ᵥ (W j - fun i => S i j)) = Belief.belief P S W * bell ζ := by
  unfold Belief.belief Belief.normalVec
  rw [Finset.prod_mul_distrib, Finset.prod_mul_distrib, bell_eq, bell_eq, ← Real.exp_sum, ← Real.exp_sum]
  set c := ∏ _j : m, (√(2 * Real.pi) ^ Fintype.card k * √P.det)⁻¹
  set c' := (√(2 * Real.pi) ^ Fintype.card m)⁻¹
  have e1 : ∀ a b : ℝ, c * Real.exp a * (c' * Real.exp b) = c * c' * Real.exp (a + b) := fun a b => by rw [Real.exp_add]; ring
  rw [e1, e1]
  congr 2
  have : ∀ j, Belief.energy P (fun i => S i j) (redraw P e (fun j i => S i j) W ζ j) =
      Belief.energy P (fun i => S i j) (W j) + ζ j ^ 2 - (e ⬝ᵥ (W j - fun i => S i j)) ^ 2 := fun j => by
    have h := energy_flip hP h1 (fun i => S i j) (W j - fun i => S i j) (ζ j)
    rw [add_sub_cancel] at h
    rw [← h]; unfold redraw; congr 1; rw [← add_assoc, add_sub_cancel]
  have dz : ∀ x : m → ℝ, x ⬝ᵥ x = ∑ j, x j ^ 2 := fun x => Finset.sum_congr rfl fun j _ => (pow_two _).symm
  simp only [this, dz]
  rw [← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib, Finset.sum_div, Finset.sum_div, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

lemma redraw_meas (N : m → k → ℝ) : Measurable fun p : (m → k → ℝ) × (m → ℝ) => redraw P e N p.1 p.2 := by
  refine measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun i => ?_
  unfold redraw dotProduct
  simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
  fun_prop

/-- **The trade.** The error a drawn world shows in one direction may be swapped for a standard normal drawn on its own. -/
lemma trade (hP : P.PosDef) (h1 : e ⬝ᵥ P *ᵥ e = 1) {F : (m → k → ℝ) × (m → ℝ) → ℝ≥0∞} (mF : Measurable F) :
    ∫⁻ W, ENNReal.ofReal (Belief.belief P S W) * ∫⁻ ζ, ENNReal.ofReal (bell ζ) * F (W, ζ) =
      ∫⁻ W, ENNReal.ofReal (Belief.belief P S W) * ∫⁻ ζ, ENNReal.ofReal (bell ζ) *
        F (redraw P e (fun j i => S i j) W ζ, fun j => e ⬝ᵥ (W j - fun i => S i j)) := by
  set N : m → k → ℝ := fun j i => S i j
  let T : (m → k → ℝ) × (m → ℝ) → (m → k → ℝ) × (m → ℝ) := fun p => (redraw P e N p.1 p.2, fun j => e ⬝ᵥ (p.1 j - N j))
  have bm : Measurable fun p : (m → k → ℝ) × (m → ℝ) => ENNReal.ofReal (Belief.belief P S p.1) := ((belief_meas' _ _).comp measurable_fst).ennreal_ofReal
  have cm : Measurable fun p : (m → k → ℝ) × (m → ℝ) => ENNReal.ofReal (bell p.2) := (bell_meas.comp measurable_snd).ennreal_ofReal
  have mT : Measurable T := (redraw_meas N).prodMk (by unfold dotProduct; fun_prop)
  have pT : MeasurePreserving T (flat k m) (flat k m) := by
    have h2 := ((measurePreserving_add_right (flat k m) (N, 0)).comp (flip_volume (m := m) h1)).comp
      (measurePreserving_sub_right (flat k m) (N, 0))
    convert h2 using 1
    funext p
    refine Prod.ext (funext fun j => ?_) (funext fun j => ?_)
    · simp only [T, redraw, flip, Function.comp, LinearMap.coe_mk, AddHom.coe_mk, Prod.fst_sub, Prod.snd_sub, Prod.fst_add, Pi.sub_apply, Pi.add_apply,
        Pi.zero_apply, sub_zero]
      abel
    · simp [T, flip]
  have pull : ∀ {F : (m → k → ℝ) × (m → ℝ) → ℝ≥0∞}, Measurable F → ∫⁻ W, ENNReal.ofReal (Belief.belief P S W) * ∫⁻ ζ, ENNReal.ofReal (bell ζ) * F (W, ζ) =
      ∫⁻ p : (m → k → ℝ) × (m → ℝ), ENNReal.ofReal (Belief.belief P S p.1) * (ENNReal.ofReal (bell p.2) * F p) ∂(flat k m) := fun {F} mF => by
    have mm : Measurable fun p : (m → k → ℝ) × (m → ℝ) => ENNReal.ofReal (Belief.belief P S p.1) * (ENNReal.ofReal (bell p.2) * F p) := bm.mul (cm.mul mF)
    rw [lintegral_prod _ mm.aemeasurable]
    refine lintegral_congr fun W => ?_
    exact (lintegral_const_mul' _ _ ENNReal.ofReal_ne_top).symm
  have b0 : ∀ W, 0 ≤ Belief.belief P S W := fun W => Finset.prod_nonneg fun _ _ => normalVec_nonneg' _ _ _
  have mm : Measurable fun p : (m → k → ℝ) × (m → ℝ) => ENNReal.ofReal (Belief.belief P S p.1) * (ENNReal.ofReal (bell p.2) * F p) := bm.mul (cm.mul mF)
  rw [pull mF, ← pT.lintegral_comp mm]
  refine Eq.trans ?_ (pull (F := fun p => F (T p)) (mF.comp mT)).symm
  refine lintegral_congr fun p => ?_
  rw [← mul_assoc, ← mul_assoc, ← ENNReal.ofReal_mul (b0 _), ← ENNReal.ofReal_mul (b0 _)]
  exact congrArg (ENNReal.ofReal · * _) (density_flip hP h1 p.1 p.2)

end Trade

/-! ### 3. What an episode is charged, in the mean over worlds drawn from the memory it starts from -/

section Tail

variable {m : Type*} [Fintype m] [DecidableEq m]

/-- The radius within which a standard normal vector stays with chance at least one half, squared. -/
noncomputable def ball (m : Type*) [Fintype m] : ℝ := 2 * Fintype.card m + 3

lemma ball_pos : 0 < ball m := by unfold ball; positivity

/-- The mean of `2 |ζ|² + 2 (2 m + 3)` over standard normal `ζ` with `|ζ|² > b`. For large `b` it is about `exp (-b / 2)`, times a power of `b`. -/
noncomputable def tail (m : Type*) [Fintype m] [DecidableEq m] (b : ℝ) : ℝ≥0∞ :=
  ∫⁻ ζ : m → ℝ, ENNReal.ofReal (bell ζ) * ENNReal.ofReal (if b < ζ ⬝ᵥ ζ then 2 * (ζ ⬝ᵥ ζ) + 2 * ball m else 0)

lemma bell_mgf {θ : ℝ} (h : θ < 1) : ∫⁻ ζ : m → ℝ, ENNReal.ofReal (bell ζ) * ENNReal.ofReal (Real.exp (θ * (ζ ⬝ᵥ ζ) / 2)) =
    ENNReal.ofReal ((√(1 - θ))⁻¹ ^ Fintype.card m) := chi h

lemma bell_one : ∫⁻ ζ : m → ℝ, ENNReal.ofReal (bell ζ) = 1 := by
  have := bell_mgf (m := m) zero_lt_one
  simpa using this

lemma dot_meas : Measurable fun ζ : m → ℝ => ζ ⬝ᵥ ζ := by unfold dotProduct; fun_prop

lemma half_ball : 1 ≤ 2 * ∫⁻ ζ : m → ℝ, ENNReal.ofReal (bell ζ) * (if ζ ⬝ᵥ ζ ≤ ball m then 1 else 0) := by
  have ms : MeasurableSet {ζ : m → ℝ | ζ ⬝ᵥ ζ ≤ ball m} := measurableSet_le dot_meas measurable_const
  have m1 : Measurable fun ζ : m → ℝ => ENNReal.ofReal (bell ζ) * (if ζ ⬝ᵥ ζ ≤ ball m then 1 else 0) :=
    bell_meas.ennreal_ofReal.mul (Measurable.ite ms measurable_const measurable_const)
  set I := ∫⁻ ζ : m → ℝ, ENNReal.ofReal (bell ζ) * (if ζ ⬝ᵥ ζ ≤ ball m then 1 else 0) with hI
  have out : ∫⁻ ζ : m → ℝ, ENNReal.ofReal (bell ζ) * (if ζ ⬝ᵥ ζ ≤ ball m then 0 else 1) ≤ ENNReal.ofReal (1 / 2) := by
    have p : ∀ ζ : m → ℝ, ENNReal.ofReal (bell ζ) * (if ζ ⬝ᵥ ζ ≤ ball m then 0 else 1) ≤
        ENNReal.ofReal (Real.exp (-(ball m) / 4)) * (ENNReal.ofReal (bell ζ) * ENNReal.ofReal (Real.exp (1 / 2 * (ζ ⬝ᵥ ζ) / 2))) := fun ζ => by
      rw [mul_left_comm, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
      refine mul_le_mul_right ?_ _
      split_ifs with h
      · exact zero_le
      · rw [ENNReal.one_le_ofReal]; exact Real.one_le_exp (by linarith [not_le.1 h])
    refine (lintegral_mono p).trans ?_
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, bell_mgf (by norm_num), ← ENNReal.ofReal_mul (Real.exp_pos _).le]
    refine ENNReal.ofReal_le_ofReal ?_
    have e : (√(1 - 1 / 2 : ℝ))⁻¹ = Real.exp (Real.log 2 / 2) := by
      rw [show (1 - 1 / 2 : ℝ) = 2⁻¹ by norm_num, Real.sqrt_inv, inv_inv, Real.sqrt_eq_rpow, Real.rpow_def_of_pos two_pos]; congr 1; ring
    rw [e, ← Real.exp_natCast_mul, ← Real.exp_add]
    have l2 : Real.log 2 ≤ 0.7 := by
      have h1 : (2 : ℝ) ^ 10 ≤ Real.exp 7 := by
        rw [show (7 : ℝ) = ((7 : ℕ) : ℝ) * 1 by norm_num, Real.exp_natCast_mul]
        exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) (show (2.7 : ℝ) ≤ Real.exp 1 by linarith [exp_one_bounds.1]) 7)
      have h2 := (Real.log_le_iff_le_exp (by norm_num)).2 h1
      rw [Real.log_pow] at h2; push_cast at h2; linarith
    have hh : (1 / 2 : ℝ) = Real.exp (-Real.log 2) := by rw [Real.exp_neg, Real.exp_log two_pos]; norm_num
    rw [hh]
    refine Real.exp_le_exp.2 ?_
    have c0 : (0 : ℝ) ≤ Fintype.card m := Nat.cast_nonneg _
    unfold ball; nlinarith
  have tot : (1 : ℝ≥0∞) ≤ I + ENNReal.ofReal (1 / 2) := by
    refine le_trans (le_of_eq ?_) (add_le_add_right out I)
    rw [hI, ← lintegral_add_left m1]
    refine (bell_one (m := m)).symm.trans ?_
    refine lintegral_congr fun ζ => ?_
    split_ifs <;> simp
  by_contra hc
  rw [not_le] at hc
  have h2 : ENNReal.ofReal (1 / 2) = 2⁻¹ := by rw [one_div, ENNReal.ofReal_inv_of_pos two_pos]; simp
  rw [h2] at tot
  have h3 : I < 2⁻¹ := by
    rw [mul_comm] at hc
    rw [← one_div]; exact (ENNReal.lt_div_iff_mul_lt (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top)).2 hc
  have := tot.trans_lt (ENNReal.add_lt_add_right (by simp) h3)
  rw [ENNReal.inv_two_add_inv_two] at this
  exact lt_irrefl _ this

end Tail

section Charge

/-- The charge of an episode with `n` steps left in a world of gap `Δ`, but for a factor: `1 / n` times `y² / max Δ (y / √n)`, `y = H C`. -/
noncomputable def charge (y : ℝ) (n : ℕ) (Δ : ℝ) : ℝ := y ^ 2 / (n * max Δ (y / √n))

lemma charge_nonneg {y : ℝ} (hy : 0 ≤ y) (n : ℕ) (Δ : ℝ) : 0 ≤ charge y n Δ := by
  unfold charge
  have : 0 ≤ max Δ (y / √n) := le_max_of_le_right (by positivity)
  positivity

lemma frac_mono {y y' Δ : ℝ} (h0 : 0 ≤ y) (h : y ≤ y') : y ^ 2 / max Δ y ≤ y' ^ 2 / max Δ y' := by
  rcases h0.eq_or_lt with rfl | y0
  · have : 0 ≤ max Δ y' := le_max_of_le_right h
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div]; positivity
  have y1 := y0.trans_le h
  rw [div_le_div_iff₀ (lt_max_of_lt_right y0) (lt_max_of_lt_right y1)]
  rcases le_total Δ y' with a | a
  · rw [max_eq_right a]
    have : y * y ≤ y' * max Δ y := mul_le_mul h (le_max_right _ _) y0.le y1.le
    nlinarith
  · rw [max_eq_left a, max_eq_left (h.trans a)]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ y0.le h 2) (y1.le.trans a)

/-- **The width cancels.** `y √ρ` is the size of the errors, `1 / (1 + n ρ)` how often the bonus misses them. -/
lemma trade_off {y ρ Δ : ℝ} (hy : 0 < y) (hρ : 0 < ρ) {n : ℕ} (hn : 0 < n) :
    (y * √ρ) ^ 2 / max Δ (y * √ρ) ≤ (1 + n * ρ) * charge y n Δ := by
  have n0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have r0 := Real.sqrt_pos.2 hρ
  have s0 := Real.sqrt_pos.2 n0
  have r2 := Real.sq_sqrt hρ.le
  have s2 := Real.sq_sqrt n0.le
  have m1 : 0 < max Δ (y * √ρ) := lt_max_of_lt_right (by positivity)
  have m2 : 0 < max Δ (y / √n) := lt_max_of_lt_right (by positivity)
  unfold charge
  rw [mul_div_assoc', div_le_div_iff₀ m1 (by positivity), mul_pow, r2]
  have k : n * ρ * max Δ (y / √n) ≤ (1 + n * ρ) * max Δ (y * √ρ) := by
    have q0 : 0 ≤ n * ρ := by positivity
    rw [mul_max_of_nonneg _ _ q0]
    refine max_le ?_ ?_
    · exact (mul_le_mul_of_nonneg_left (le_max_left _ _) q0).trans (mul_le_mul_of_nonneg_right (by linarith) m1.le)
    · refine le_trans ?_ (mul_le_mul_of_nonneg_left (le_max_right _ _) (by positivity))
      have e : n * ρ * (y / √n) = √n * √ρ * (y * √ρ) := by
        rw [mul_div_assoc', div_eq_iff s0.ne']
        calc n * ρ * y = √n ^ 2 * √ρ ^ 2 * y := by rw [r2, s2]
          _ = _ := by ring
      rw [e]
      refine mul_le_mul_of_nonneg_right ?_ (by positivity)
      have : n * ρ = (√n * √ρ) ^ 2 := by rw [mul_pow, r2, s2]
      rw [this]; nlinarith [sq_nonneg (√n * √ρ - 1)]
  have := mul_le_mul_of_nonneg_left k (sq_nonneg y)
  linarith

end Charge

section Drawn

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {H : ℕ} {C v : ℝ}

/-- The variance of the prediction at the feature `f` that comes from the weights, in units of the noise. -/
noncomputable def wide (v : ℝ) (z : Bel k m Λ) (f : k → ℝ) : ℝ := f ⬝ᵥ z.1.1.1 *ᵥ f / v

/-- The squared distance of a world from the memory at the feature `f`, in units of the noise. -/
noncomputable def miss (v : ℝ) (W : m → k → ℝ) (z : Bel k m Λ) (f : k → ℝ) : ℝ := v⁻¹ * ∑ j, (f ⬝ᵥ (W j - mean z j)) ^ 2

/-- That distance where it exceeds what the bonus allows for, and zero elsewhere. -/
noncomputable def lack (v : ℝ) (β : Bel k m Λ → (k → ℝ) → ℝ) (W : m → k → ℝ) (z : Bel k m Λ) (f : k → ℝ) : ℝ :=
  if β z f * wide v z f < miss v W z f then miss v W z f else 0

lemma wide_nonneg (hv : 0 < v) (z : Bel k m Λ) (f : k → ℝ) : 0 ≤ wide v z f := div_nonneg (form_nonneg z.1.1.2 _) hv.le

lemma miss_nonneg (hv : 0 < v) (W : m → k → ℝ) (z : Bel k m Λ) (f : k → ℝ) : 0 ≤ miss v W z f :=
  mul_nonneg (inv_nonneg.2 hv.le) (Finset.sum_nonneg fun _ _ => sq_nonneg _)

lemma lack_nonneg (hv : 0 < v) (β : Bel k m Λ → (k → ℝ) → ℝ) (W : m → k → ℝ) (z : Bel k m Λ) (f : k → ℝ) : 0 ≤ lack v β W z f := by
  unfold lack; split_ifs
  · exact miss_nonneg hv _ _ _
  · exact le_rfl

lemma miss_meas (f : k → ℝ) : Measurable fun p : (m → k → ℝ) × Bel k m Λ => miss v p.1 p.2 f := by
  have h : ∀ j i, Measurable fun p : (m → k → ℝ) × Bel k m Λ => mean p.2 j i := fun j i =>
    (measurable_pi_apply i).comp ((measurable_pi_apply j).comp (mean_meas.comp (f := fun p : (m → k → ℝ) × Bel k m Λ => p.2) measurable_snd))
  have g : ∀ j i, Measurable fun p : (m → k → ℝ) × Bel k m Λ => (p.1 j - mean p.2 j) i := fun j i =>
    Measurable.sub (f := fun p : (m → k → ℝ) × Bel k m Λ => p.1 j i) ((measurable_pi_apply i).comp ((measurable_pi_apply j).comp measurable_fst)) (h j i)
  exact measurable_const.mul (Finset.measurable_sum _ fun j _ => (Finset.measurable_sum _ fun i _ => (g j i).const_mul (f i)).pow_const 2)

lemma wide_meas (f : k → ℝ) : Measurable fun z : Bel k m Λ => wide v z f := by
  have hP : Measurable fun p : Bel k m Λ => p.1.1.1 := measurable_subtypeVal.comp measurable_fst.fst
  exact (meas_dot measurable_const (meas_mulVec hP measurable_const)).div_const _

lemma lack_meas {β : Bel k m Λ → (k → ℝ) → ℝ} {f : k → ℝ} (hβ : Measurable fun z => β z f) :
    Measurable fun p : (m → k → ℝ) × Bel k m Λ => lack v β p.1 p.2 f :=
  Measurable.ite (measurableSet_lt ((hβ.mul (wide_meas f)).comp measurable_snd) (miss_meas f)) (miss_meas f) measurable_const

lemma dues_meas {X : Type*} [MeasurableSpace X] {d e : X → ℝ} (hd : Measurable d) (he : Measurable e) : Measurable fun p => dues H C (d p) (e p) := by
  have : Measurable fun p => (H : ℝ) * C * √(e p) := he.sqrt.const_mul _
  exact ((this.pow_const 2).div (hd.max this)).const_mul _

/-- `Φ` holds every feature the agent can meet. `d` is a number for each world that moves by at most `2 H C b` when no feature's prediction moves by more
than `b` standard deviations of the noise, as the gap of a world does. -/
def Steady (Φ : Finset (k → ℝ)) (v : ℝ) (H : ℕ) (C : ℝ) (d : (m → k → ℝ) → ℝ) : Prop :=
  ∀ W W' b, 0 ≤ b → (∀ g ∈ Φ, v⁻¹ * ∑ j, (g ⬝ᵥ (W' j - W j)) ^ 2 ≤ b ^ 2) → d W' ≤ d W + 2 * (H * C * b)

/-- `ρ` bounds how far learning `f` moves the prediction at any feature `g`, in units of the noise. With one weight per feature it is the width of `f`. -/
def Reach (Φ : Finset (k → ℝ)) (v : ℝ) (z : Bel k m Λ) (f : k → ℝ) (ρ : ℝ) : Prop :=
  ∀ g ∈ Φ, (g ⬝ᵥ z.1.1.1 *ᵥ f) ^ 2 ≤ v * ρ * (f ⬝ᵥ z.1.1.1 *ᵥ f)

variable {Φ : Finset (k → ℝ)} {β : Bel k m Λ → (k → ℝ) → ℝ} {d : (m → k → ℝ) → ℝ}

/-- **The mean charge.** Averaged over worlds drawn from the memory, an episode that starts from it costs at most a multiple of `charge`, also averaged
over those worlds, if the chance that the bonus at `f` is too small is at most `1 / (1 + steps left × reach)`. -/
theorem mean_dues (hv : 0 < v) (hC : 0 < C) (hH : 0 < H) (hd : Measurable d) (hst : Steady Φ v H C d) (z : Bel k m Λ) (s : S) {f : k → ℝ}
    (hf : f ∈ Φ) {ρ a : ℝ} (hρ : 0 ≤ ρ) (hr : Reach Φ v z f ρ) {n : ℕ} (hn : 0 < n) (ht : tail m (β z f) * ENNReal.ofReal (1 + n * ρ) ≤ ENNReal.ofReal a) :
    ∫⁻ W, ENNReal.ofReal (dues H C (d W) (lack v β W z f)) ∂(drawn G z s) ≤
      ∫⁻ W, ENNReal.ofReal (300 * a * charge (H * C) n (d W)) ∂(drawn G z s) := by
  have H0 : (0 : ℝ) < H := Nat.cast_pos.2 hH
  have y0 : 0 < H * C := by positivity
  set P := z.1.1.1 with hP'
  have hP : P.PosDef := z.1.1.2
  set w := f ⬝ᵥ P *ᵥ f with hw
  rcases eq_or_ne f 0 with rfl | f0
  · have : ∀ W, lack v β W z 0 = 0 := fun W => by simp [lack, miss, wide]
    simp only [this]
    simp [dues]
  have w0 : 0 < w := by have := hP.dotProduct_mulVec_pos f0; simpa using this
  have sw := Real.sqrt_pos.2 w0
  have sw2 := Real.sq_sqrt w0.le
  set e : k → ℝ := (√w)⁻¹ • f with he
  have h1 : e ⬝ᵥ P *ᵥ e = 1 := by
    rw [he, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← hw]; field_simp; exact sw2.symm
  have wρ : w ≤ v * ρ := by have := hr f hf; rw [← hP', ← hw, pow_two] at this; exact le_of_mul_le_mul_right this w0
  have ρ0 : 0 < ρ := by by_contra h; have : ρ = 0 := le_antisymm (not_lt.1 h) hρ; rw [this, mul_zero] at wρ; linarith
  let N : m → k → ℝ := fun j i => z.1.2 i j
  let Z : (m → k → ℝ) → m → ℝ := fun W j => e ⬝ᵥ (W j - N j)
  have fe : ∀ x : k → ℝ, f ⬝ᵥ x = √w * (e ⬝ᵥ x) := fun x => by rw [he, smul_dotProduct, smul_eq_mul]; field_simp
  have ms : ∀ W, miss v W z f = w / v * (Z W ⬝ᵥ Z W) := fun W => by
    unfold miss
    have : ∀ j, (f ⬝ᵥ (W j - mean z j)) ^ 2 = w * (Z W j * Z W j) := fun j => by
      rw [fe, mul_pow, sw2]; change w * (e ⬝ᵥ (W j - N j)) ^ 2 = _; simp only [Z]; ring
    simp only [this]
    rw [← Finset.mul_sum, div_eq_mul_inv, dotProduct]; ring
  let F : (m → k → ℝ) × (m → ℝ) → ℝ≥0∞ := fun p =>
    ENNReal.ofReal (150 * charge (H * C) n (d p.1)) * (ENNReal.ofReal (1 + n * ρ) * ENNReal.ofReal (if β z f < p.2 ⬝ᵥ p.2 then 2 * (p.2 ⬝ᵥ p.2) + 2 * ball m else 0))
  have mch : Measurable fun W => charge (H * C) n (d W) := ((hd.max measurable_const).const_mul _).const_div _
  have m2 : Measurable fun ζ : m → ℝ => ENNReal.ofReal (if β z f < ζ ⬝ᵥ ζ then 2 * (ζ ⬝ᵥ ζ) + 2 * ball m else 0) :=
    (Measurable.ite (measurableSet_lt measurable_const dot_meas) ((dot_meas.const_mul _).add_const _) measurable_const).ennreal_ofReal
  have mF : Measurable F := ((mch.const_mul _).comp measurable_fst).ennreal_ofReal.mul ((m2.comp measurable_snd).const_mul _)
  -- one world, and the same world with its error at `f` drawn afresh
  have pt : ∀ W ζ, ζ ⬝ᵥ ζ ≤ ball m → ENNReal.ofReal (dues H C (d W) (lack v β W z f)) ≤ F (redraw P e N W ζ, Z W) := fun W ζ hζ => by
    set q := Z W ⬝ᵥ Z W with hq
    have q0 : 0 ≤ q := Finset.sum_nonneg fun j _ => mul_self_nonneg _
    have b0 := ball_pos (m := m)
    by_cases c : β z f < q
    swap
    · have : lack v β W z f = 0 := by
        unfold lack wide; rw [ms, ← hw, ← hq, ite_eq_right]
        rw [mul_comm (β z f)]; exact not_lt.2 (mul_le_mul_of_nonneg_left (not_lt.1 c) (by positivity))
      rw [this]; simp [dues]
    set u := 2 * q + 2 * ball m with hu
    have u0 : 0 ≤ u := by positivity
    have u1 : 1 ≤ u := by have : (0 : ℝ) ≤ Fintype.card m := Nat.cast_nonneg _
                          rw [hu]; unfold ball; linarith
    have su : 1 ≤ √u := Real.one_le_sqrt.2 u1
    set W' := redraw P e N W ζ with hW'
    set Y := H * C * √ρ * √u with hY
    have Y0 : 0 < Y := by have := Real.sqrt_pos.2 ρ0; positivity
    have mv : d W' ≤ d W + 2 * Y := by
      have := hst W W' (√ρ * √u) (by positivity) fun g hg => by
        have e1 : ∀ j, g ⬝ᵥ (W' j - W j) = (ζ j - Z W j) * (g ⬝ᵥ P *ᵥ e) := fun j => by
          rw [hW']; unfold redraw; rw [add_sub_cancel_left, dotProduct_smul, smul_eq_mul]
        have e2 : (g ⬝ᵥ P *ᵥ e) ^ 2 ≤ v * ρ := by
          rw [he, mulVec_smul, dotProduct_smul, smul_eq_mul, mul_pow, inv_pow, sw2, inv_mul_le_iff₀ w0, mul_comm w]; exact hr g hg
        have e3 : ∀ j, (ζ j - Z W j) ^ 2 ≤ 2 * (ζ j * ζ j) + 2 * (Z W j * Z W j) := fun j => by nlinarith [sq_nonneg (ζ j + Z W j)]
        simp only [e1, mul_pow]
        rw [← Finset.sum_mul, Real.sq_sqrt ρ0.le, Real.sq_sqrt u0, inv_mul_le_iff₀ hv]
        have s1 : ∑ j, (ζ j - Z W j) ^ 2 ≤ u := by
          refine (Finset.sum_le_sum fun j _ => e3 j).trans ?_
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
          change 2 * (ζ ⬝ᵥ ζ) + 2 * q ≤ u; linarith
        calc _ ≤ u * (v * ρ) := mul_le_mul s1 e2 (sq_nonneg _) u0
          _ = _ := by ring
      calc d W' ≤ _ := this
        _ = _ := by rw [hY]; ring
    have oY : H * C * √(lack v β W z f) ≤ Y := by
      rw [hY, mul_assoc (H * C : ℝ), ← Real.sqrt_mul ρ0.le]
      refine mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt ?_) y0.le
      have : lack v β W z f ≤ w / v * q := by
        rw [hq, ← ms]; unfold lack; split_ifs
        · exact le_rfl
        · exact miss_nonneg hv _ _ _
      refine this.trans (mul_le_mul ((div_le_iff₀ hv).2 (by linarith)) (by linarith) q0 ρ0.le)
    have m3 : max (d W') Y ≤ 3 * max (d W) Y := max_le (by linarith [le_max_left (d W) Y, le_max_right (d W) Y]) (by linarith [le_max_right (d W) Y])
    have r1 : dues H C (d W) (lack v β W z f) ≤ 150 * (Y ^ 2 / max (d W') Y) := by
      unfold dues
      have a1 := frac_mono (Δ := d W) (show 0 ≤ H * C * √(lack v β W z f) by positivity) oY
      have a2 : Y ^ 2 / max (d W) Y ≤ 3 * (Y ^ 2 / max (d W') Y) := by
        rw [mul_div_assoc', div_le_div_iff₀ (lt_max_of_lt_right Y0) (lt_max_of_lt_right Y0)]
        nlinarith [mul_le_mul_of_nonneg_left m3 (sq_nonneg Y)]
      linarith
    have r2 : Y ^ 2 / max (d W') Y ≤ u * ((1 + n * ρ) * charge (H * C) n (d W')) := by
      have k0 : 0 < H * C * √ρ := by have := Real.sqrt_pos.2 ρ0; positivity
      refine le_trans ?_ (mul_le_mul_of_nonneg_left (trade_off (Δ := d W') y0 ρ0 hn) u0)
      rw [hY, mul_pow, Real.sq_sqrt u0, mul_comm _ u, mul_div_assoc]
      refine mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left (sq_nonneg _) (lt_max_of_lt_right k0) (max_le_max le_rfl ?_)) u0
      exact le_mul_of_one_le_right k0.le su
    have ch0 := charge_nonneg y0.le n (d W')
    simp only [F]
    rw [← hq, ite_eq_left c, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal (r1.trans ?_)
    calc 150 * (Y ^ 2 / max (d W') Y) ≤ 150 * (u * ((1 + n * ρ) * charge (H * C) n (d W'))) := mul_le_mul_of_nonneg_left r2 (by norm_num)
      _ = _ := by rw [hu]; ring
  have mdu : Measurable fun W => ENNReal.ofReal (dues H C (d W) (lack v β W z f)) := by
    have mo : Measurable fun W : m → k → ℝ => lack v β W z f :=
      Measurable.ite (measurableSet_lt measurable_const ((miss_meas (v := v) f).comp (f := fun W => (W, z)) (measurable_id.prodMk measurable_const)))
        ((miss_meas (v := v) f).comp (f := fun W => (W, z)) (measurable_id.prodMk measurable_const)) measurable_const
    exact (dues_meas hd mo).ennreal_ofReal
  have post : ∀ {g : (m → k → ℝ) → ℝ≥0∞}, Measurable g → ∫⁻ W, g W ∂(drawn G z s) = ∫⁻ W, ENNReal.ofReal (Belief.belief P z.1.2 W) * g W := fun {g} mg => by
    rw [drawn, (model G).lintegral_postK _ mg]; rfl
  rw [post mdu, post (g := fun W => ENNReal.ofReal (300 * a * charge (H * C) n (d W))) (mch.const_mul _).ennreal_ofReal]
  set D := fun W => ENNReal.ofReal (dues H C (d W) (lack v β W z f)) with hD
  have hb := half_ball (m := m)
  calc ∫⁻ W, ENNReal.ofReal (Belief.belief P z.1.2 W) * D W
      ≤ ∫⁻ W, 2 * (ENNReal.ofReal (Belief.belief P z.1.2 W) * ∫⁻ ζ, ENNReal.ofReal (bell ζ) * F (redraw P e N W ζ, Z W)) := lintegral_mono fun W => by
        have h2 : D W ≤ 2 * ∫⁻ ζ, ENNReal.ofReal (bell ζ) * F (redraw P e N W ζ, Z W) := by
          calc D W ≤ (2 * ∫⁻ ζ : m → ℝ, ENNReal.ofReal (bell ζ) * (if ζ ⬝ᵥ ζ ≤ ball m then 1 else 0)) * D W := le_mul_of_one_le_left' hb
            _ = 2 * ∫⁻ ζ : m → ℝ, ENNReal.ofReal (bell ζ) * (if ζ ⬝ᵥ ζ ≤ ball m then 1 else 0) * D W := by
              rw [mul_assoc, lintegral_mul_const' _ _ ENNReal.ofReal_ne_top]
            _ ≤ _ := by
              refine mul_le_mul_right (lintegral_mono fun ζ => ?_) _
              rw [mul_assoc]
              refine mul_le_mul_right ?_ _
              split_ifs with h
              · rw [one_mul]; exact pt W ζ h
              · rw [zero_mul]; exact zero_le
        rw [mul_left_comm]; exact mul_le_mul_right h2 _
    _ = 2 * ∫⁻ W, ENNReal.ofReal (Belief.belief P z.1.2 W) * ∫⁻ ζ, ENNReal.ofReal (bell ζ) * F (redraw P e N W ζ, Z W) :=
        lintegral_const_mul' _ _ ENNReal.ofNat_ne_top
    _ = 2 * ∫⁻ W, ENNReal.ofReal (Belief.belief P z.1.2 W) * ∫⁻ ζ, ENNReal.ofReal (bell ζ) * F (W, ζ) := by
        rw [trade hP h1 mF]
    _ = ∫⁻ W, 2 * (ENNReal.ofReal (Belief.belief P z.1.2 W) * ∫⁻ ζ, ENNReal.ofReal (bell ζ) * F (W, ζ)) := (lintegral_const_mul' _ _ ENNReal.ofNat_ne_top).symm
    _ ≤ _ := lintegral_mono fun W => by
        rw [mul_left_comm]
        refine mul_le_mul_right ?_ _
        have ch0 := charge_nonneg y0.le n (d W)
        have e1 : ∫⁻ ζ, ENNReal.ofReal (bell ζ) * F (W, ζ) = ENNReal.ofReal (150 * charge (H * C) n (d W)) * (tail m (β z f) * ENNReal.ofReal (1 + n * ρ)) := by
          have : ∀ ζ : m → ℝ, ENNReal.ofReal (bell ζ) * F (W, ζ) = ENNReal.ofReal (150 * charge (H * C) n (d W)) * (ENNReal.ofReal (1 + n * ρ) *
              (ENNReal.ofReal (bell ζ) * ENNReal.ofReal (if β z f < ζ ⬝ᵥ ζ then 2 * (ζ ⬝ᵥ ζ) + 2 * ball m else 0))) := fun ζ => by simp only [F]; ring
          simp only [this]
          rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, mul_comm (tail m _)]; rfl
        rw [e1]
        refine (mul_le_mul_right (mul_le_mul_right ht _) _).trans (le_of_eq ?_)
        rw [← ENNReal.ofReal_mul (by positivity), show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by simp, ← ENNReal.ofReal_mul (by norm_num)]
        congr 1; ring

end Drawn

/-! ### 4. All episodes of a life -/

section Bill

/-- What is charged over `n` steps by a clock at `t`: `g i` at each episode start with `i` steps left. -/
noncomputable def bill {X : Type*} (g : ℕ → X → ℝ≥0∞) (H : ℕ) : ℕ → ℕ → X → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, t, W => (if t = H then g (n + 1) W else 0) + bill g H n (if t ≤ 1 then H else t - 1) W

lemma bill_meas {X : Type*} [MeasurableSpace X] {g : ℕ → X → ℝ≥0∞} (hg : ∀ n, Measurable (g n)) (H : ℕ) : ∀ n t, Measurable (bill g H n t)
  | 0, _ => measurable_const
  | n + 1, t => by
    have e : bill g H (n + 1) t = fun W => (if t = H then g (n + 1) W else 0) + bill g H n (if t ≤ 1 then H else t - 1) W := rfl
    rw [e]
    refine Measurable.add ?_ (bill_meas hg H n _)
    split_ifs
    · exact hg _
    · exact measurable_const

lemma bill_eq {X : Type*} (g : ℕ → X → ℝ≥0∞) {H : ℕ} (hH : 0 < H) (W : X) (q : ℕ) :
    bill g H (q * H) H W = ∑ i ∈ Finset.range q, g ((i + 1) * H) W := by
  induction q with
  | zero => simp [bill]
  | succ q ih =>
    have h : ∀ j, j + 1 ≤ H → bill g H (q * H + (j + 1)) (j + 1) W = (if j + 1 = H then g (q * H + (j + 1)) W else 0) + bill g H (q * H) H W := by
      intro j
      induction j with
      | zero => intro _; simp [bill]
      | succ j ih' =>
        intro hj
        have h2 := ih' (by omega)
        rw [ite_eq_right (by omega), zero_add] at h2
        have e : bill g H (q * H + (j + 1 + 1)) (j + 1 + 1) W = (if j + 1 + 1 = H then g (q * H + (j + 1) + 1) W else 0)
            + bill g H (q * H + (j + 1)) (if j + 1 + 1 ≤ 1 then H else j + 1 + 1 - 1) W := rfl
        rw [e, ite_eq_right (show ¬j + 1 + 1 ≤ 1 by omega), Nat.add_sub_cancel, h2]; rfl
    obtain ⟨j, hj⟩ : ∃ j, H = j + 1 := ⟨H - 1, by omega⟩
    have h1 := h j (by omega)
    rw [← hj, ite_eq_left rfl] at h1
    rw [Finset.sum_range_succ, ← ih, show (q + 1) * H = q * H + H by ring, h1, add_comm]

end Bill

section Life

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C L ℓ B : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

variable {e : (m → k → ℝ) × Bel k m Λ → ℝ} {f : Full S (Bel k m Λ) → A}

variable [Finite A] [Nonempty A]

/-- By Bayes' rule a score that is bounded at each episode start by a number that depends on the world and the steps left, in the mean over worlds drawn from
the memory, is bounded so over a life. `I` is kept by every write, and `left` counts the steps down. -/
lemma strew_bill (mf : Measurable f) (he : Measurable e) {g : ℕ → (m → k → ℝ) → ℝ≥0∞} (hg : ∀ n, Measurable (g n)) {I : Bel k m Λ → Prop} {left : Bel k m Λ → ℕ}
    (hI : ∀ z s a y, I z → I ((notebook G Q).upd z s a y)) (hl : ∀ z s a y, left ((notebook G Q).upd z s a y) = left z - 1)
    (hb : ∀ z s n, I z → 0 < n → n ≤ left z → ∫⁻ W, ENNReal.ofReal (e (W, z)) ∂(drawn G z s) ≤ ∫⁻ W, g n W ∂(drawn G z s)) (n : ℕ)
    (x : Full S (Bel k m Λ)) (hx : I x.2.1) (hn : n ≤ left x.2.1) :
    ∫⁻ W, strew G τ H Q e le_rfl f n (W, x) ∂(drawn G x.2.1 x.1) ≤ ∫⁻ W, bill g H n x.2.2.2 W ∂(drawn G x.2.1 x.1) := by
  induction n generalizing x with
  | zero => simp [strew, bill]
  | succ n ih =>
    have sm := (strew_next (G := G) (τ := τ) (H := H) (Q := Q) le_rfl mf n (strew_meas he le_rfl mf n)).comp (f := fun p : (m → k → ℝ) × (m → ℝ) => ((p.1, x), p.2))
      ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
    have by' := (model G).bayes_test (x.1, x.2.1.1) (f x) sm
    set t := if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1 with ht
    have bm := bill_meas hg H n t
    have by2 := (model G).bayes_test (x.1, x.2.1.1) (f x) (bm.comp (f := fun p : (m → k → ℝ) × (m → ℝ) => p.1) measurable_fst)
    have hm : Measurable fun W : m → k → ℝ => if x.2.2.2 = H then ENNReal.ofReal (e (W, x.2.1)) else 0 := by
      split_ifs
      · exact (he.comp (f := fun W => (W, x.2.1)) (measurable_id.prodMk measurable_const)).ennreal_ofReal
      · exact measurable_const
    have hm2 : Measurable fun W : m → k → ℝ => if x.2.2.2 = H then g (n + 1) W else 0 := by
      split_ifs
      · exact hg _
      · exact measurable_const
    simp only [strew, bill]
    rw [lintegral_add_left hm, lintegral_add_left hm2]
    refine add_le_add ?_ ?_
    · split_ifs
      · exact hb _ _ _ hx (by omega) hn
      · exact le_rfl
    · refine by'.le.trans ((lintegral_mono fun y => ?_).trans (by2.symm.le.trans (le_of_eq ?_)))
      · have h := ih (next τ (notebook G Q) H x (f x) y) (by rw [next_live]; exact hI _ _ _ _ hx) (by rw [next_live, hl]; omega)
        rw [next_clock, next_live, drawn_state _ _ (G.move x.1 (f x) y)] at h
        exact h
      · refine lintegral_congr fun W => ?_
        simp only [Function.comp]
        rw [lintegral_const, measure_univ, mul_one]

lemma strew_cap {W : m → k → ℝ} (h : ∀ z, e (W, z) ≤ C) (n : ℕ) (p : Full S (Bel k m Λ)) :
    strew G τ H Q e le_rfl f n (W, p) ≤ starts H n p.2.2.2 * ENNReal.ofReal C := by
  induction n generalizing p with
  | zero => simp [strew]
  | succ n ih =>
    rw [strew, starts]; push_cast; rw [add_mul]
    refine add_le_add ?_ ?_
    · split_ifs
      · rw [one_mul]; exact ENNReal.ofReal_le_ofReal (h _)
      · exact zero_le
    · refine (lintegral_mono fun y => ih _).trans ?_
      simp only [next_clock]
      rw [lintegral_const, measure_univ, mul_one]

/-- A capped score as a purse. -/
noncomputable def purse (mf : Measurable f) (he : Measurable e) (W : m → k → ℝ) (h0 : ∀ z, 0 ≤ e (W, z)) (h : ∀ z, e (W, z) ≤ C) :
    Purse τ (notebook G Q) H (world G W) (fun z => e (W, z)) f :=
  have fin : ∀ n x, strew G τ H Q e le_rfl f n (W, x) ≠ ∞ := fun n x =>
    ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) ENNReal.ofReal_ne_top) (strew_cap h n x)
  have ms : ∀ n x, Measurable fun y => strew G τ H Q e le_rfl f n (W, next τ (notebook G Q) H x (f x) y) := fun n x =>
    (strew_next (G := G) (τ := τ) (H := H) (Q := Q) le_rfl mf n (strew_meas he le_rfl mf n)).comp (f := fun y => ((W, x), y))
      (measurable_const.prodMk measurable_id)
  have lik : ∀ n x, ∫⁻ y, strew G τ H Q e le_rfl f n (W, next τ (notebook G Q) H x (f x) y) ∂(world G W (x.1, f x)) ≤
      strew G τ H Q e le_rfl f (n + 1) (W, x) := fun n x => le_add_self
  { acc := fun n p => (strew G τ H Q e le_rfl f n (W, p)).toReal
    nonneg := fun n x => ENNReal.toReal_nonneg
    int := fun n x => integrable_toReal_of_lintegral_ne_top (ms n x).aemeasurable (ne_top_of_le_ne_top (fin _ _) (lik n x))
    step := fun n x => by
      rw [integral_toReal (ms n x).aemeasurable (Filter.Eventually.of_forall fun y => (fin _ _).lt_top)]
      have s1 : strew G τ H Q e le_rfl f (n + 1) (W, x) = (if x.2.2.2 = H then ENNReal.ofReal (e (W, x.2.1)) else 0)
        + ∫⁻ y, strew G τ H Q e le_rfl f n (W, next τ (notebook G Q) H x (f x) y) ∂(world G W (x.1, f x)) := rfl
      rw [s1, ENNReal.toReal_add (by split_ifs <;> simp) (ne_top_of_le_ne_top (fin _ _) (lik n x))]
      refine le_of_eq (congrArg (· + _) ?_)
      by_cases h1 : x.2.2.2 = H <;> simp [h1, ENNReal.toReal_ofReal (h0 _)] }

/-- What an episode that starts from the memory `z` is charged in the world `W`: never more than it can pay. -/
noncomputable def toll (Φ : Finset (k → ℝ)) (v : ℝ) (β : Bel k m Λ → (k → ℝ) → ℝ) (H : ℕ) (C : ℝ) (d : (m → k → ℝ) → ℝ) (p : (m → k → ℝ) × Bel k m Λ) : ℝ :=
  min C (∑ f ∈ Φ, dues H C (d p.1) (lack v β p.1 p.2 f))

variable (G) in
/-- The squared error the bonus allows for: `β` at the feature, times the variance of the prediction there that comes from the weights, in units of the
noise. -/
noncomputable def wager (β : Bel k m Λ → (k → ℝ) → ℝ) (z : Bel k m Λ) (s : S) (a : A) : ℝ := β z (G.φ s a) * wide G.v z (G.φ s a)

variable {Φ : Finset (k → ℝ)} {β : Bel k m Λ → (k → ℝ) → ℝ} {d : (m → k → ℝ) → ℝ}

lemma toll_mem {v : ℝ} (hC : 0 ≤ C) (p : (m → k → ℝ) × Bel k m Λ) : 0 ≤ toll Φ v β H C d p ∧ toll Φ v β H C d p ≤ C :=
  ⟨le_min hC (Finset.sum_nonneg fun _ _ => dues_nonneg hC _ _), min_le_left _ _⟩

lemma toll_meas {v : ℝ} (hβ : ∀ f, Measurable fun z => β z f) (hd : Measurable d) : Measurable (toll Φ v β H C d) :=
  measurable_const.min (Finset.measurable_sum _ fun f _ => dues_meas (hd.comp measurable_fst) (lack_meas (hβ f)))

lemma dues_sum (hC : 0 ≤ C) {Δ : ℝ} {ζ : (k → ℝ) → ℝ} (h : ∀ f, 0 ≤ ζ f) : dues H C Δ (∑ f ∈ Φ, ζ f) ≤ ∑ f ∈ Φ, dues H C Δ (ζ f) := by
  unfold dues
  rw [← Finset.mul_sum]
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  have h0 : 0 ≤ ∑ f ∈ Φ, ζ f := Finset.sum_nonneg fun f _ => h f
  rw [mul_pow, Real.sq_sqrt h0, Finset.mul_sum, Finset.sum_div]
  refine Finset.sum_le_sum fun f hf => ?_
  rcases (h f).eq_or_lt with e | e
  · rw [← e]; simp
  rcases hC.eq_or_lt with e2 | C0
  · rw [← e2]; simp
  rcases Nat.eq_zero_or_pos H with e3 | H0
  · rw [e3]; simp
  have H1 : (0 : ℝ) < H := Nat.cast_pos.2 H0
  have s1 := Real.sqrt_pos.2 e
  have e4 : ((H : ℝ) * C * √(ζ f)) ^ 2 = (H : ℝ) ^ 2 * C ^ 2 * ζ f := by rw [mul_pow, mul_pow, Real.sq_sqrt e.le]
  rw [e4, mul_pow]
  have e5 : 0 < H * C * √(ζ f) := by positivity
  have e6 : 0 ≤ (H : ℝ) ^ 2 * C ^ 2 * ζ f := by positivity
  refine div_le_div_of_nonneg_left e6 (lt_max_of_lt_right e5) (max_le_max le_rfl ?_)
  exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (Finset.single_le_sum (fun g _ => h g) hf)) (by positivity)

/-- Each prediction is within what the bonus allows for, or within what the episode is charged for. -/
lemma near_split (hΦ : ∀ s a, G.φ s a ∈ Φ) (W : m → k → ℝ) (z : Bel k m Λ) (s : S) (a : A) :
    Near ((notebook G Q).guess (z, (s, a))) (world G W (s, a)) (wager G β z s a) ∨
      Near ((notebook G Q).guess (z, (s, a))) (world G W (s, a)) (∑ f ∈ Φ, lack G.v β W z f) := by
  have hv := G.v_pos
  have e : (notebook G Q).guess (z, (s, a)) = world G (mean z) (s, a) := rfl
  have h := near G (mean z) W s a
  have e2 : 2 * swapCost G.v (G.φ s a) (mean z) W = miss G.v W z (G.φ s a) := by unfold swapCost miss; field_simp
  rw [e2] at h
  rw [e]
  by_cases c : β z (G.φ s a) * wide G.v z (G.φ s a) < miss G.v W z (G.φ s a)
  · right
    refine h.mono ?_
    have : miss G.v W z (G.φ s a) = lack G.v β W z (G.φ s a) := by unfold lack; rw [ite_eq_left c]
    rw [this]
    exact Finset.single_le_sum (f := fun f => lack G.v β W z f) (fun f _ => lack_nonneg hv _ _ _ _) (hΦ s a)
  · left; exact h.mono (not_lt.1 c)

end Life

/-! ### 5. The loss in one world -/

section Loss

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C L ℓ B : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ} {x : Bel k m Λ → S → A → ℝ}

/-- What is charged for the critic's errors at a state: twice what it claims beyond its target there, plus what it may fall short by. Once the
episode's first memory is spent, only the second. -/
noncomputable def slip (ℓ : ℝ) (x : Bel k m Λ → S → A → ℝ) (c : Claims τ (notebook G Q) E) (p : Full S (Bel k m Λ)) : ℝ :=
  if drop p.2.2.1 p.2.1 < ℓ then 2 * exceed x c p.2.2.1 (p.2.2.2 - 1) p.1 + c.under p.2.2.1 else c.under p.2.2.1

lemma slip_mem (hC : 0 ≤ C) (c : Claims τ (notebook G Q) E) (p : Full S (Bel k m Λ)) :
    c.under p.2.2.1 ≤ slip ℓ x c p ∧ 0 ≤ slip ℓ x c p ∧ slip ℓ x c p ≤ 3 * C := by
  have h1 := exceed_mem (x := x) (c := c) hC p.2.2.1 (p.2.2.2 - 1) p.1
  have h2 := c.under_nonneg p.2.2.1
  have h3 := c.under_le p.2.2.1
  unfold slip; split_ifs <;> refine ⟨?_, ?_, ?_⟩ <;> linarith

lemma slip_meas (hx : Measurable fun p : Bel k m Λ × (S × A) => x p.1 p.2.1 p.2.2) (c : Claims τ (notebook G Q) E) : Measurable (slip ℓ x c) := by
  have h3 : MeasurableSet {p : Full S (Bel k m Λ) | drop p.2.2.1 p.2.1 < ℓ} :=
    measurableSet_lt (drop_meas.comp (f := fun p : Full S (Bel k m Λ) => (p.2.2.1, p.2.1)) (measurable_snd.snd.fst.prodMk measurable_snd.fst)) measurable_const
  exact charge_meas (c := c) (x := x) hx (D := {p : Full S (Bel k m Λ) | drop p.2.2.1 p.2.1 < ℓ}) h3

/-- The charges at the states the agent visits in the world `W`, in the mean, over `n` steps. -/
noncomputable def slips (W : m → k → ℝ) (ℓ : ℝ) (x : Bel k m Λ → S → A → ℝ) (c : Claims τ (notebook G Q) E) (f : Full S (Bel k m Λ) → A) (mf : Measurable f)
    (p : Full S (Bel k m Λ)) (n : ℕ) : ℝ :=
  ∑ j ∈ Finset.range n, ∫ h, slip ℓ x c (after τ (notebook G Q) H p j h) ∂((real τ (world G W)).law p.1 (agent f mf p τ (notebook G Q) H) j)

variable [Finite A] [Nonempty A]

lemma slip_covers (hx : Measurable fun p : Bel k m Λ × (S × A) => x p.1 p.2.1 p.2.2) (hℓ : 0 < ℓ) (hC : 0 ≤ C) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    (hL0 : 0 ≤ L) (W : m → k → ℝ) (c : Claims τ (notebook G Q) E) {lam : ℝ}
    (hlam : 0 ≤ lam) : Covers x c (book hℓ hL hL0 Q W) lam (lam * C) (fun p => lam * slip ℓ x c p) where
  meas := (slip_meas hx c).const_mul _
  nonneg p := mul_nonneg hlam (slip_mem hC c p).2.1
  le p := by have := mul_le_mul_of_nonneg_left (slip_mem (ℓ := ℓ) (x := x) hC c p).2.2 hlam; linarith
  under p := mul_le_mul_of_nonneg_left (slip_mem hC c p).1 hlam
  err p hp := by
    refine mul_le_mul_of_nonneg_left (le_of_eq ?_) hlam
    have : drop p.2.2.1 p.2.1 < ℓ := hp
    unfold slip; rw [ite_eq_left this]

variable {Φ : Finset (k → ℝ)} {β : Bel k m Λ → (k → ℝ) → ℝ} {d : (m → k → ℝ) → ℝ}

lemma wager_meas (hβ : Measurable fun p : Bel k m Λ × (k → ℝ) => β p.1 p.2) : Measurable fun p : Bel k m Λ × (S × A) => wager G β p.1 p.2.1 p.2.2 := by
  have h1 : Measurable fun p : Bel k m Λ × (S × A) => β p.1 (G.φ p.2.1 p.2.2) := hβ.comp (measurable_fst.prodMk (G.φ_meas.comp measurable_snd))
  have h2 : Measurable fun p : Bel k m Λ × (S × A) => 1 * width G p.1 p.2.1 p.2.2 / G.v := allow_meas (G := G) (β := 1)
  have e : (fun p : Bel k m Λ × (S × A) => wager G β p.1 p.2.1 p.2.2) = fun p => β p.1 (G.φ p.2.1 p.2.2) * (1 * width G p.1 p.2.1 p.2.2 / G.v) :=
    funext fun p => by rw [one_mul]; rfl
  rw [e]; exact h1.mul h2

/-- **The loss in a world with a gap.** Each episode costs what its toll says; the rest does not grow with the number of episodes, but for what `B` and
`room` take from it. -/
theorem world_loss (hΦ : ∀ s a, G.φ s a ∈ Φ) (mβ : Measurable fun p : Bel k m Λ × (k → ℝ) => β p.1 p.2) (hβ0 : ∀ z f, 0 ≤ β z f) (hβB : ∀ z f, β z f ≤ B)
    (md : Measurable d) (hC : 0 < C) (hℓ : 0 < ℓ) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (c : Claims τ (notebook G Q) E) (hr : Raises (wager G β) c) {f : Full S (Bel k m Λ) → A} (mf : Measurable f)
    (hf : Sticks ℓ c f) (z : Bel k m Λ) (N : ℕ) (W : m → k → ℝ) (hΔ : 0 < d W) (hΔC : d W ≤ C) (hgap : Gap E (world G W) (d W)) :
    N * Frozen.best τ (world G W) H s0 - (real τ (world G W)).ret s0 (agent f mf (s0, z, z, H) τ (notebook G Q) H) Prod.fst 1 (N * H) ≤
      (strew G τ H Q (toll Φ G.v β H C d) le_rfl f (N * H) (W, (s0, z, z, H))).toReal
        + (272 / 3 * slack ℓ * B * C ^ 2 / d W + 7 / 3 * (C / ℓ)) * room G.v L (N * H) z.1.1.1
        + 4 / 3 * slips W ℓ (wager G β) c f mf (s0, z, z, H) (N * H) := by
  have hv := G.v_pos
  have B0 : 0 ≤ B := (hβ0 z 0).trans (hβB z 0)
  have cl : 0 ≤ C / ℓ := by positivity
  have s0' := slack_nonneg hℓ
  have lam0 : (0 : ℝ) ≤ 4 / 3 := by norm_num
  have mβ' : ∀ f, Measurable fun z => β z f := fun f => mβ.comp (measurable_id.prodMk measurable_const)
  have cv := slip_covers (x := wager G β) (wager_meas mβ) hℓ hC.le hL hL0 W c lam0
  have al : ∀ z s a, wager G β z s a ≤ allow G B z s a := fun z s a => by
    have : allow G B z s a = B * wide G.v z (G.φ s a) := by unfold allow wide; rw [mul_div_assoc]; rfl
    rw [this]; exact mul_le_mul_of_nonneg_right (hβB _ _) (wide_nonneg hv _ _)
  have key := seek_funds (H := H) (Δ := d W) (purse (τ := τ) (Q := Q) (H := H) mf (toll_meas (Φ := Φ) (v := G.v) (H := H) (C := C) mβ' md) W (fun z => (toll_mem hC.le _).1) fun z => (toll_mem hC.le _).2)
    cv mf hf hC (mul_nonneg lam0 hC.le) (K := 272 / 3 * slack ℓ * B * C ^ 2 / d W + 7 / 3 * (C / ℓ)) (by positivity) hℓ
    (fun z s a => mul_nonneg (hβ0 _ _) (wide_nonneg hv _ _)) (k := 2 * B * slack ℓ) (by positivity)
    (fun s a h1 h2 => (al _ s a).trans (allow_price B0 hℓ hL hL0 W s a h1 h2)) hΔ hΔC (le_of_eq (by field_simp; ring)) hH le_rfl hr hgap
    (ζ := fun z => ∑ f ∈ Φ, lack G.v β W z f) (fun z => Finset.sum_nonneg fun _ _ => lack_nonneg hv _ _ _ _) (near_split hΦ W)
    (fun z => min_le_min_left _ (dues_sum hC.le fun f => lack_nonneg hv _ _ _ f)) N
  have h := key (s0, z, z, H) ⟨rfl, rfl, rfl⟩
  unfold fund at h
  rw [run_eq (C := 4 / 3 * C) cv.meas (fun p => ⟨cv.nonneg p, cv.le p⟩) mf (mul_nonneg lam0 hC.le) (s0, z, z, H)] at h
  have e : ∑ j ∈ Finset.range (N * H), ∫ h, 4 / 3 * slip ℓ (wager G β) c (after τ (notebook G Q) H (s0, z, z, H) j h)
      ∂((real τ (world G W)).law s0 (agent f mf (s0, z, z, H) τ (notebook G Q) H) j) = 4 / 3 * slips W ℓ (wager G β) c f mf (s0, z, z, H) (N * H) := by
    unfold slips; rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => integral_const_mul _ _
  dsimp only at h
  rw [e] at h
  change _ ≤ _ + (strew G τ H Q (toll Φ G.v β H C d) le_rfl f (N * H) (W, (s0, z, z, H))).toReal + _ * room G.v L (N * H) z.1.1.1 at h
  linarith

end Loss

/-! ### 6. The bonus -/

section Bonus

variable {m : Type*} [Fintype m] [DecidableEq m]

/-- Markov's inequality for `exp (θ |ζ|² / 2)`. -/
lemma tail_le {b θ : ℝ} (h0 : 0 ≤ θ) (h1 : θ < 1) :
    tail m b ≤ ENNReal.ofReal (Real.exp (-(θ * b / 2)) * (8 / (1 - θ) + 2 * ball m) * (√((1 - θ) / 2))⁻¹ ^ Fintype.card m) := by
  have t0 : 0 < 1 - θ := sub_pos.2 h1
  have b0 := ball_pos (m := m)
  have p : ∀ ζ : m → ℝ, ENNReal.ofReal (bell ζ) * ENNReal.ofReal (if b < ζ ⬝ᵥ ζ then 2 * (ζ ⬝ᵥ ζ) + 2 * ball m else 0) ≤
      ENNReal.ofReal (Real.exp (-(θ * b / 2)) * (8 / (1 - θ) + 2 * ball m)) *
        (ENNReal.ofReal (bell ζ) * ENNReal.ofReal (Real.exp ((1 + θ) / 2 * (ζ ⬝ᵥ ζ) / 2))) := fun ζ => by
    rw [mul_left_comm]
    refine mul_le_mul_right ?_ _
    rw [← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    set r := ζ ⬝ᵥ ζ with hr
    have r0 : 0 ≤ r := Finset.sum_nonneg fun j _ => mul_self_nonneg _
    split_ifs with h
    swap; · positivity
    have e1 : Real.exp (-(θ * b / 2)) * Real.exp ((1 + θ) / 2 * r / 2) = Real.exp (θ * (r - b) / 2) * Real.exp ((1 - θ) * r / 4) := by
      rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
    have e2 : 1 ≤ Real.exp (θ * (r - b) / 2) := Real.one_le_exp (by have := mul_nonneg h0 (sub_nonneg.2 h.le); linarith)
    have e3 := Real.add_one_le_exp ((1 - θ) * r / 4)
    have e4 : 0 ≤ (1 - θ) * r / 4 := by positivity
    have e5 : 2 * r = 8 / (1 - θ) * ((1 - θ) * r / 4) := by field_simp; ring
    have e6 : 2 * r + 2 * ball m ≤ (8 / (1 - θ) + 2 * ball m) * Real.exp ((1 - θ) * r / 4) := by
      rw [e5, add_mul]
      have : 0 ≤ 8 / (1 - θ) := by positivity
      exact add_le_add (mul_le_mul_of_nonneg_left (by linarith) this) (le_mul_of_one_le_right (by linarith) (by linarith))
    calc 2 * r + 2 * ball m ≤ (8 / (1 - θ) + 2 * ball m) * Real.exp ((1 - θ) * r / 4) := e6
      _ ≤ (8 / (1 - θ) + 2 * ball m) * (Real.exp (θ * (r - b) / 2) * Real.exp ((1 - θ) * r / 4)) :=
          mul_le_mul_of_nonneg_left (le_mul_of_one_le_left (Real.exp_pos _).le e2) (by positivity)
      _ = _ := by rw [← e1]; ring
  refine (lintegral_mono p).trans (le_of_eq ?_)
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, bell_mgf (by linarith), ← ENNReal.ofReal_mul (by positivity)]
  congr 3; congr 2; ring

/-- A number `a` for `Rare`: a power of `log X`. -/
noncomputable def spare (m : Type*) [Fintype m] (κ X : ℝ) : ℝ :=
  max 1 κ * Real.exp 1 * (8 * (1 + Real.log (1 + X)) + 2 * ball m) * √(2 * (1 + Real.log (1 + X))) ^ Fintype.card m

lemma spare_pos {κ X : ℝ} (hX : 0 ≤ X) : 0 < spare m κ X := by
  have l0 : 0 ≤ Real.log (1 + X) := Real.log_nonneg (by linarith)
  have b0 := ball_pos (m := m)
  have : 0 < max 1 κ := lt_max_of_lt_left one_pos
  unfold spare; positivity

/-- Where its argument `u` is at most `X`, the bonus `2 log (1 + u)` misses with chance at most `a / (1 + κ u)`, a miss weighed by its size. -/
def Rare (m : Type*) [Fintype m] [DecidableEq m] (κ X a : ℝ) : Prop :=
  ∀ u, 0 ≤ u → u ≤ X → tail m (2 * Real.log (1 + u)) * ENNReal.ofReal (1 + κ * u) ≤ ENNReal.ofReal a

/-- It does so for every number of outputs. -/
lemma rare_any (κ X : ℝ) : Rare m κ X (spare m κ X) := fun u h0 h => by
  set Λ := 1 + Real.log (1 + X) with hΛ
  have l0 : 0 ≤ Real.log (1 + u) := Real.log_nonneg (by linarith)
  have l1 : Real.log (1 + u) ≤ Real.log (1 + X) := Real.log_le_log (by linarith) (by linarith)
  have L1 : 1 ≤ Λ := by linarith
  have L0 : 0 < Λ := by linarith
  have b0 := ball_pos (m := m)
  have t1 : 0 ≤ 1 - 1 / Λ := sub_nonneg.2 ((div_le_one L0).2 L1)
  refine (mul_le_mul_left (tail_le (θ := 1 - 1 / Λ) t1 (by have : 0 < 1 / Λ := by positivity
                                                           linarith)) _).trans ?_
  have e1 : 1 - (1 - 1 / Λ) = 1 / Λ := by ring
  have e2 : 8 / (1 / Λ) = 8 * Λ := by field_simp
  have e3 : (√(1 / Λ / 2))⁻¹ = √(2 * Λ) := by rw [← Real.sqrt_inv]; congr 1; field_simp
  rw [e1, e2, e3, ← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have e4 : Real.exp (-((1 - 1 / Λ) * (2 * Real.log (1 + u)) / 2)) * (1 + κ * u) ≤ max 1 κ * Real.exp 1 := by
    have a1 : 1 + κ * u ≤ max 1 κ * (1 + u) := by nlinarith [le_max_left 1 κ, mul_le_mul_of_nonneg_right (le_max_right 1 κ) h0]
    have a2 : 1 + u = Real.exp (Real.log (1 + u)) := (Real.exp_log (by linarith)).symm
    have a3 : Real.exp (-((1 - 1 / Λ) * (2 * Real.log (1 + u)) / 2)) * (1 + u) ≤ Real.exp 1 := by
      nth_rewrite 2 [a2]
      rw [← Real.exp_add]
      refine Real.exp_le_exp.2 ?_
      have : -((1 - 1 / Λ) * (2 * Real.log (1 + u)) / 2) + Real.log (1 + u) = Real.log (1 + u) / Λ := by field_simp; ring
      rw [this, div_le_one L0]; linarith
    calc _ ≤ Real.exp (-((1 - 1 / Λ) * (2 * Real.log (1 + u)) / 2)) * (max 1 κ * (1 + u)) := mul_le_mul_of_nonneg_left a1 (Real.exp_pos _).le
      _ = max 1 κ * (Real.exp (-((1 - 1 / Λ) * (2 * Real.log (1 + u)) / 2)) * (1 + u)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left a3 (zero_le_one.trans (le_max_left _ _))
  have p0 : 0 ≤ (8 * Λ + 2 * ball m) * √(2 * Λ) ^ Fintype.card m := by positivity
  have := mul_le_mul_of_nonneg_right e4 p0
  unfold spare; rw [← hΛ]
  calc _ = Real.exp (-((1 - 1 / Λ) * (2 * Real.log (1 + u)) / 2)) * (1 + κ * u) * ((8 * Λ + 2 * ball m) * √(2 * Λ) ^ Fintype.card m) := by ring
    _ ≤ _ := this
    _ = _ := by ring

variable {k : Type*} [Fintype k] [DecidableEq k] [Nonempty k] {Λ : Type*} [MeasurableSpace Λ] {Φ : Finset (k → ℝ)} {v U : ℝ}

/-- How far learning `f` can move the prediction at any feature in `Φ`, squared, in units of the noise. With one weight per feature it is the width of
`f` (`reach_hot`), and it is never more than the largest width (`reach_le`). -/
noncomputable def reach (Φ : Finset (k → ℝ)) (v : ℝ) (z : Bel k m Λ) (f : k → ℝ) : ℝ :=
  ⨆ g : {g // g ∈ Φ}, (g.1 ⬝ᵥ z.1.1.1 *ᵥ f) ^ 2 / (v * (f ⬝ᵥ z.1.1.1 *ᵥ f))

lemma reach_nonneg (hv : 0 < v) (z : Bel k m Λ) (f : k → ℝ) : 0 ≤ reach Φ v z f :=
  Real.iSup_nonneg fun _ => div_nonneg (sq_nonneg _) (mul_nonneg hv.le (form_nonneg z.1.1.2 _))

lemma form_split (z : Bel k m Λ) (f : k → ℝ) : f = 0 ∨ 0 < f ⬝ᵥ z.1.1.1 *ᵥ f := by
  rcases eq_or_ne f 0 with h | h
  · exact Or.inl h
  · exact Or.inr (by have := z.1.1.2.dotProduct_mulVec_pos h; simpa using this)

lemma reach_spec (hv : 0 < v) (z : Bel k m Λ) (f : k → ℝ) : Reach Φ v z f (reach Φ v z f) := fun g hg => by
  rcases form_split z f with rfl | h
  · simp
  have := le_ciSup (f := fun g : {g // g ∈ Φ} => (g.1 ⬝ᵥ z.1.1.1 *ᵥ f) ^ 2 / (v * (f ⬝ᵥ z.1.1.1 *ᵥ f))) (Set.finite_range _).bddAbove ⟨g, hg⟩
  change _ ≤ reach Φ v z f at this
  rw [div_le_iff₀ (by positivity)] at this; linarith

lemma form_cs (z : Bel k m Λ) (g f : k → ℝ) : (g ⬝ᵥ z.1.1.1 *ᵥ f) ^ 2 ≤ (g ⬝ᵥ z.1.1.1 *ᵥ g) * (f ⬝ᵥ z.1.1.1 *ᵥ f) := by
  have h := dot_sq_le z.1.1.2 g (z.1.1.1 *ᵥ f)
  have e : z.1.1.1⁻¹ *ᵥ (z.1.1.1 *ᵥ f) = f := by rw [mulVec_mulVec, nonsing_inv_mul _ z.1.1.2.det_pos.ne'.isUnit, one_mulVec]
  rwa [e, dotProduct_comm (z.1.1.1 *ᵥ f)] at h

lemma reach_le (hv : 0 < v) (hU : 0 ≤ U) (z : Bel k m Λ) (h : ∀ g ∈ Φ, wide v z g ≤ U) (f : k → ℝ) : reach Φ v z f ≤ U := by
  refine Real.iSup_le (fun g => ?_) hU
  rcases form_split z f with rfl | hf
  · simpa using hU
  have h1 := form_cs z g.1 f
  have h2 := h g.1 g.2
  unfold wide at h2
  rw [div_le_iff₀ hv] at h2
  rw [div_le_iff₀ (by positivity)]
  nlinarith [mul_le_mul_of_nonneg_right h2 hf.le]

/-- If the width of `f` is reach enough, it is the reach. -/
lemma reach_eq (hv : 0 < v) (z : Bel k m Λ) {f : k → ℝ} (hf : f ∈ Φ) (h : Reach Φ v z f (wide v z f)) : reach Φ v z f = wide v z f := by
  rcases form_split z f with rfl | h0
  · unfold reach wide; simp
  refine le_antisymm (Real.iSup_le (fun g => ?_) (wide_nonneg hv z f)) ?_
  · rw [div_le_iff₀ (by positivity)]; linarith [h g.1 g.2]
  · refine le_trans (le_of_eq ?_) (le_ciSup (f := fun g : {g // g ∈ Φ} => (g.1 ⬝ᵥ z.1.1.1 *ᵥ f) ^ 2 / (v * (f ⬝ᵥ z.1.1.1 *ᵥ f))) (Set.finite_range _).bddAbove ⟨f, hf⟩)
    unfold wide; field_simp

/-- **One weight per feature.** Then the reach of a feature is its own width, and `lai` is `2 log (1 + steps left × width / κ)`. -/
lemma reach_hot (hv : 0 < v) (z : Bel k m Λ) (hP : ∀ i j, i ≠ j → z.1.1.1 i j = 0) (hΦ : ∀ g ∈ Φ, g = 0 ∨ ∃ i, g = Pi.single i 1) {f : k → ℝ} (hf : f ∈ Φ) :
    reach Φ v z f = wide v z f := by
  refine reach_eq hv z hf fun g hg => ?_
  have e : v * wide v z f = f ⬝ᵥ z.1.1.1 *ᵥ f := by unfold wide; field_simp
  rw [e]
  rcases hΦ f hf with rfl | ⟨i, rfl⟩
  · simp
  rcases hΦ g hg with rfl | ⟨j, rfl⟩
  · simp only [zero_dotProduct]; nlinarith [mul_self_nonneg ((Pi.single i 1 : k → ℝ) ⬝ᵥ z.1.1.1 *ᵥ Pi.single i 1)]
  rcases eq_or_ne j i with rfl | h
  · exact le_of_eq (pow_two _)
  · have : (Pi.single j 1 : k → ℝ) ⬝ᵥ z.1.1.1 *ᵥ Pi.single i 1 = 0 := by simp [hP _ _ h]
    rw [this]; nlinarith [mul_self_nonneg ((Pi.single i 1 : k → ℝ) ⬝ᵥ z.1.1.1 *ᵥ Pi.single i 1)]

/-- Writes at such features keep the memory diagonal. -/
lemma diag_step {P : Matrix k k ℝ} (hP : ∀ i j, i ≠ j → P i j = 0) (v : ℝ) {f : k → ℝ} (hf : f = 0 ∨ ∃ i, f = Pi.single i 1) :
    ∀ i j, i ≠ j → Belief.stepP v f P i j = 0 := by
  have h : Belief.stepP v f P = P - vecMulVec (Belief.gain v P f) (f ᵥ* P) := by
    rw [Belief.stepP, Belief.kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul]; ext; simp [vecMulVec_apply]
  rw [h]
  intro a b ab
  rcases hf with rfl | ⟨i, rfl⟩
  · simp [hP _ _ ab]
  · simp only [Matrix.sub_apply, hP _ _ ab, vecMulVec_apply, zero_sub, neg_eq_zero, Belief.gain, Pi.smul_apply, smul_eq_mul]
    by_cases hb : b = i
    · subst hb
      have : (P *ᵥ Pi.single b 1) a = 0 := by simp [hP _ _ ab]
      rw [this]; ring
    · have : (Pi.single i 1 ᵥ* P) b = 0 := by simp [hP _ _ (Ne.symm hb)]
      rw [this]; ring

/-- **The bonus.** `2 log (1 + steps left × reach / κ)`. The cut at `X` is never met in a life the theorems speak of. -/
noncomputable def lai (Φ : Finset (k → ℝ)) (v κ X : ℝ) (left : Bel k m Λ → ℕ) (z : Bel k m Λ) (f : k → ℝ) : ℝ :=
  2 * Real.log (1 + min X (left z * reach Φ v z f / κ))

lemma lai_mem {κ X : ℝ} (hv : 0 < v) (hκ : 0 < κ) (hX : 0 ≤ X) (left : Bel k m Λ → ℕ) (z : Bel k m Λ) (f : k → ℝ) :
    0 ≤ lai Φ v κ X left z f ∧ lai Φ v κ X left z f ≤ 2 * Real.log (1 + X) := by
  have h : 0 ≤ min X (left z * reach Φ v z f / κ) := le_min hX (by have := reach_nonneg (Φ := Φ) hv z f; positivity)
  unfold lai
  exact ⟨mul_nonneg zero_le_two (Real.log_nonneg (by linarith)),
    mul_le_mul_of_nonneg_left (Real.log_le_log (by linarith) (by linarith [min_le_left X (left z * reach Φ v z f / κ)])) zero_le_two⟩

lemma lai_meas {κ X : ℝ} {left : Bel k m Λ → ℕ} (hl : Measurable left) : Measurable fun p : Bel k m Λ × (k → ℝ) => lai Φ v κ X left p.1 p.2 := by
  have hP : Measurable fun p : Bel k m Λ × (k → ℝ) => p.1.1.1.1 := measurable_subtypeVal.comp measurable_fst.fst.fst
  have hr : Measurable fun p : Bel k m Λ × (k → ℝ) => reach Φ v p.1 p.2 := by
    unfold reach
    exact Measurable.iSup fun g => ((meas_dot measurable_const (meas_mulVec hP measurable_snd)).pow_const 2).div
      ((meas_dot measurable_snd (meas_mulVec hP measurable_snd)).const_mul v)
  have h1 : Measurable fun p : Bel k m Λ × (k → ℝ) => (left p.1 : ℝ) := (Measurable.of_discrete (f := fun n : ℕ => (n : ℝ))).comp (hl.comp measurable_fst)
  exact (((measurable_const.min ((h1.mul hr).div_const κ)).const_add 1).log).const_mul 2

/-- It misses as rarely as the argument needs. -/
lemma lai_tail {κ X a : ℝ} (hv : 0 < v) (hκ : 0 < κ) (hm : Rare m κ X a) {left : Bel k m Λ → ℕ} {z : Bel k m Λ} {f : k → ℝ}
    (h : left z * reach Φ v z f / κ ≤ X) {n : ℕ} (hn : n ≤ left z) :
    tail m (lai Φ v κ X left z f) * ENNReal.ofReal (1 + n * reach Φ v z f) ≤ ENNReal.ofReal a := by
  have r0 := reach_nonneg (Φ := Φ) hv z f
  unfold lai
  rw [min_eq_right h]
  refine le_trans (mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _) (hm _ (by positivity) h)
  have : κ * (left z * reach Φ v z f / κ) = left z * reach Φ v z f := by field_simp
  rw [this]
  have := mul_le_mul_of_nonneg_right (Nat.cast_le (α := ℝ).2 hn) r0
  linarith

end Bonus

/-! ### 7. The mean loss over the prior -/

section Rates

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C L ℓ B : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ} {x : Bel k m Λ → S → A → ℝ}

/-- A critic for the rule is a critic for the memory without a bonus. -/
def bare (c : Claims τ (notebook G Q) E) (hr : Raises x c) : Critic τ (notebook G Q) E :=
  { c with
    low := fun z {h s} a hs => by
      refine le_trans (min_le_min_left _ ?_) (hr z a hs)
      have : (notebook G Q).bonus z s a = 0 := by change 0 / (2 * G.v) * width G z s a = 0; rw [zero_div, zero_mul]
      unfold target aim
      rw [this]
      exact add_le_add_right (Real.sqrt_nonneg _) _ }

lemma raises_lift (r : ℝ) (c : Claims τ (notebook G Q) E) (hr : Raises x c) : Raises (fun z => x (strip z)) (lift r (bare c hr)).toClaims :=
  fun z _ _ a hs => hr (strip z) a hs

/-- The charges for the critic's errors at the states where the refreezing rule goes in the world `W`, in the mean, over `n` steps. -/
noncomputable def lapse (W : m → k → ℝ) (ℓ r : ℝ) (x : Bel k m Λ → S → A → ℝ) (c : Claims τ (notebook G Q) E) (p : Full S (Bel k m Λ)) (n : ℕ) : ℝ :=
  ∑ j ∈ Finset.range n, ∫ h, slip ℓ x c (after τ (notebook G Q) H p j h) ∂((real τ (world G W)).law p.1 (refreeze r c p) j)

lemma slips_eq (W : m → k → ℝ) (r : ℝ) (c : Claims τ (notebook G Q) E) (hr : Raises x c) (z0 : Bel k m Λ) (n : ℕ) :
    slips W ℓ (fun z => x (strip z)) (lift r (bare c hr)).toClaims (reader r (bare c hr)) (reader_meas r (bare c hr)) (s0, pad H z0, pad H z0, H) n =
      lapse W ℓ r x c (s0, z0, z0, H) n := by
  unfold slips lapse
  refine Finset.sum_congr rfl fun j _ => ?_
  have e := refreeze_eq (s0 := s0) r (bare c hr) z0
  change refreeze r c (s0, z0, z0, H) = _ at e
  rw [e]
  refine integral_congr_ae (Filter.Eventually.of_forall fun h => ?_)
  obtain ⟨-, -, -, -, h5⟩ := same_life (s0 := s0) (τ := τ) (H := H) (G := G) (Q := Q) (hκ := le_rfl) r z0 j h
  dsimp only at h5 ⊢
  rw [h5]; rfl

lemma lapse_nonneg (hC : 0 ≤ C) (W : m → k → ℝ) (r : ℝ) (c : Claims τ (notebook G Q) E) (p : Full S (Bel k m Λ)) (n : ℕ) : 0 ≤ lapse W ℓ r x c p n :=
  Finset.sum_nonneg fun _ _ => integral_nonneg fun _ => (slip_mem hC c _).2.1

/-- As in `BamdpBalance`. -/
lemma recip_sum_le (n : ℕ) : ∑ i ∈ Finset.range n, ((i : ℝ) + 1)⁻¹ ≤ 1 + Real.log n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    · have hn' : (0 : ℝ) < n := by exact_mod_cast hn
      have h := Real.one_sub_inv_le_log_of_pos (x := ((n : ℝ) + 1) / n) (by positivity)
      rw [Real.log_div (by positivity) hn'.ne', inv_div] at h
      have e : 1 - (n : ℝ) / (n + 1) = ((n : ℝ) + 1)⁻¹ := by field_simp; ring
      rw [Finset.sum_range_succ]; push_cast; linarith

/-- The charges of `N` episodes add up to a logarithm. -/
lemma charge_sum (hC : 0 < C) (hH : 0 < H) {N : ℕ} (hN : 0 < N) {b d : ℝ} (hb : 0 ≤ b) (hd : 0 < d) :
    ∑ i ∈ Finset.range N, b * charge (H * C) ((i + 1) * H) d ≤
      min (b * H * C ^ 2 * (1 + Real.log N) * (√(N / H) / C)) (b * H * C ^ 2 * (1 + Real.log N) / d) := by
  have H0 : (0 : ℝ) < H := Nat.cast_pos.2 hH
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have q0 : 0 < √((N : ℝ) / H) := Real.sqrt_pos.2 (by positivity)
  have harm : ∑ i ∈ Finset.range N, ((i : ℝ) + 1)⁻¹ ≤ 1 + Real.log N := recip_sum_le N
  have go : ∀ c : ℝ, 0 ≤ c → (∀ i < N, 1 / max d (H * C / √(((i + 1) * H : ℕ) : ℝ)) ≤ c) →
      ∑ i ∈ Finset.range N, b * charge (H * C) ((i + 1) * H) d ≤ b * H * C ^ 2 * (1 + Real.log N) * c := fun c c0 h => by
    have t : ∀ i ∈ Finset.range N, b * charge (H * C) ((i + 1) * H) d ≤ b * H * C ^ 2 * c * ((i : ℝ) + 1)⁻¹ := fun i hi => by
      have i0 : (0 : ℝ) < i + 1 := by positivity
      have m0 : 0 < max d (H * C / √(((i + 1) * H : ℕ) : ℝ)) := lt_max_of_lt_left hd
      have e : b * charge (H * C) ((i + 1) * H) d = b * H * C ^ 2 * ((i : ℝ) + 1)⁻¹ * (1 / max d (H * C / √(((i + 1) * H : ℕ) : ℝ))) := by
        unfold charge; generalize max d (H * C / √(((i + 1) * H : ℕ) : ℝ)) = w at m0; push_cast; field_simp
      rw [e]
      have := mul_le_mul_of_nonneg_left (h i (Finset.mem_range.1 hi)) (show 0 ≤ b * H * C ^ 2 * ((i : ℝ) + 1)⁻¹ by positivity)
      linarith
    refine (Finset.sum_le_sum t).trans ?_
    rw [← Finset.mul_sum]
    have := mul_le_mul_of_nonneg_left harm (show 0 ≤ b * H * C ^ 2 * c by positivity)
    linarith
  refine le_min (go _ (by positivity) fun i hi => ?_) ?_
  · have n1 : (0 : ℝ) < ((i + 1) * H : ℕ) := Nat.cast_pos.2 (by positivity)
    have s1 := Real.sqrt_pos.2 n1
    refine (one_div_le_one_div_of_le (by positivity) (le_max_right _ _)).trans ?_
    rw [one_div_div, div_le_div_iff₀ (by positivity) hC]
    have : √(((i + 1) * H : ℕ) : ℝ) ≤ √((N : ℝ) / H) * H := by
      rw [show √((N : ℝ) / H) * H = √((N : ℝ) / H) * √((H : ℝ) ^ 2) by rw [Real.sqrt_sq H0.le], ← Real.sqrt_mul (by positivity)]
      refine Real.sqrt_le_sqrt ?_
      have : (N : ℝ) / H * H ^ 2 = N * H := by field_simp
      rw [this]; push_cast
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast hi) H0.le
    nlinarith [mul_le_mul_of_nonneg_right this hC.le]
  · have := go (1 / d) (by positivity) fun i _ => one_div_le_one_div_of_le hd (le_max_left _ _)
    rwa [mul_one_div] at this

variable [Finite A] [Nonempty A] {Φ : Finset (k → ℝ)} {β : Bel k m Λ → (k → ℝ) → ℝ} {d : (m → k → ℝ) → ℝ}

/-- **The mean loss over the prior, for any bonus that misses with chance `a / (1 + steps left × reach)` where the agent can be.** Two terms: what there is
to learn, priced by the largest bonus `B`, and the charges for the episodes that start with a bonus too small. Both are logarithms times
`E min (·, 1 / gap)`. `D` is anything below the loss, less critic errors. -/
theorem prior_loss (hΦ : ∀ s a, G.φ s a ∈ Φ) (mβ : Measurable fun p : Bel k m Λ × (k → ℝ) => β p.1 p.2) (hβ0 : ∀ z f, 0 ≤ β z f) (hβB : ∀ z f, β z f ≤ B)
    (hB : 0 < B) {J r K a : ℝ} (hJ : 0 < J) (hC : 0 < C) (hℓ : 0 < ℓ) (hr : ℓ ≤ r) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    (c : Claims τ (notebook G Q) E) (hc' : Raises (wager G β) c) (z0 : Bel k m Λ) {N : ℕ} (hN : 0 < N) (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    -- the bonus
    {I : Bel k m Λ → Prop} {left : Bel k m Λ → ℕ} (hI : ∀ z s a y, I z → I ((notebook G Q).upd z s a y)) (hI0 : I z0)
    (hl : ∀ z s a y, left ((notebook G Q).upd z s a y) = left z - 1) (hl0 : N * H ≤ left z0) (ha : 0 < a)
    (hmiss : ∀ z f n, I z → f ∈ Φ → 0 < n → n ≤ left z → ∃ ρ, 0 ≤ ρ ∧ Reach Φ G.v z f ρ ∧
      tail m (β z f) * ENNReal.ofReal (1 + n * ρ) ≤ ENNReal.ofReal a)
    -- the worlds
    (md : Measurable d) (hst : Steady Φ G.v H C d) (hdC : ∀ W, d W ≤ C) (hgap : ∀ W, 0 < d W → Gap E (world G W) (d W)) (hK : 0 < K)
    (hrare : ∀ ε > 0, (drawn G z0 s0).real {W | d W ≤ ε} ≤ K * ε)
    {D : (m → k → ℝ) → ℝ} (hD : Integrable D (drawn G z0 s0))
    (hDle : ∀ W, D W ≤ N * Frozen.best τ (world G W) H s0 - (real τ (world G W)).ret s0 (refreeze r c (s0, z0, z0, H)) Prod.fst 1 (N * H)
      - 4 / 3 * lapse W ℓ r (wager G β) c (s0, z0, z0, H) (N * H)) :
    ∫ W, D W ∂(drawn G z0 s0) ≤ 7 / 3 * C * J / ℓ
      + K * (272 / 3 * slack ℓ * B * C ^ 2 * J) * (1 + Real.log (1 + N * C / (K * (272 / 3 * slack ℓ * B * C ^ 2 * J))))
      + K * (300 * a * Φ.card * H * C ^ 2 * (1 + Real.log N)) * (1 + Real.log (1 + √(N / H) / (K * C))) := by
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have H0 : (0 : ℝ) < H := Nat.cast_pos.2 hH
  have sp := slack_pos hℓ
  have hv := G.v_pos
  have ln0 : 0 ≤ Real.log N := Real.log_nonneg (Nat.one_le_cast.2 hN)
  have q0 : 0 < √((N : ℝ) / H) := Real.sqrt_pos.2 (by positivity)
  have card0 : (0 : ℝ) < Φ.card := Nat.cast_pos.2 (Finset.card_pos.2 ⟨_, hΦ s0 (Classical.arbitrary A)⟩)
  set μ := drawn G z0 s0 with hμ
  set a1 := 272 / 3 * slack ℓ * B * C ^ 2 * J with ha1
  set a2 := 300 * a * Φ.card * H * C ^ 2 * (1 + Real.log N) with ha2
  have a10 : 0 < a1 := by positivity
  have a20 : 0 < a2 := by positivity
  -- the padded memory
  let Q' := diary G Q 0 le_rfl H r
  let β' : Bel k m (Bel k m Λ × (Bel k m Λ × ℕ)) → (k → ℝ) → ℝ := fun z => β (strip z)
  let e := toll Φ G.v β' H C d
  have mβ' : Measurable fun p : Bel k m (Bel k m Λ × (Bel k m Λ × ℕ)) × (k → ℝ) => β' p.1 p.2 :=
    mβ.comp ((strip_meas.comp measurable_fst).prodMk measurable_snd)
  have me : Measurable e := toll_meas (fun f => mβ'.comp (measurable_id.prodMk measurable_const)) md
  let f := reader r (bare c hc')
  have mf : Measurable f := reader_meas r (bare c hc')
  let X := fun W => (strew G τ H Q' e le_rfl f (N * H) (W, (s0, pad H z0, pad H z0, H))).toReal
  let g : ℕ → (m → k → ℝ) → ℝ≥0∞ := fun n W => ENNReal.ofReal (300 * a * Φ.card * charge (H * C) n (d W))
  have mch : ∀ n, Measurable fun W => charge (H * C) n (d W) := fun n => ((md.max measurable_const).const_mul _).const_div _
  have mg : ∀ n, Measurable (g n) := fun n => ((mch n).const_mul _).ennreal_ofReal
  have y0 : 0 ≤ H * C := by positivity
  -- one episode
  have one : ∀ (z : Bel k m (Bel k m Λ × (Bel k m Λ × ℕ))) s n, I (strip z) → 0 < n → n ≤ left (strip z) →
      ∫⁻ W, ENNReal.ofReal (e (W, z)) ∂(drawn G z s) ≤ ∫⁻ W, g n W ∂(drawn G z s) := fun z s n hz hn hnl => by
    have ml : ∀ f, Measurable fun W : m → k → ℝ => dues H C (d W) (lack G.v β' W z f) := fun f =>
      dues_meas md ((lack_meas (v := G.v) (β := β') (f := f) (mβ'.comp (measurable_id.prodMk measurable_const))).comp (f := fun W => (W, z))
        (measurable_id.prodMk measurable_const))
    calc ∫⁻ W, ENNReal.ofReal (e (W, z)) ∂(drawn G z s)
        ≤ ∫⁻ W, ∑ f ∈ Φ, ENNReal.ofReal (dues H C (d W) (lack G.v β' W z f)) ∂(drawn G z s) := lintegral_mono fun W => by
          rw [← ENNReal.ofReal_sum_of_nonneg fun f _ => dues_nonneg hC.le _ _]
          exact ENNReal.ofReal_le_ofReal (min_le_right _ _)
      _ = ∑ f ∈ Φ, ∫⁻ W, ENNReal.ofReal (dues H C (d W) (lack G.v β' W z f)) ∂(drawn G z s) :=
          lintegral_finsetSum _ fun f _ => (ml f).ennreal_ofReal
      _ ≤ ∑ _f ∈ Φ, ∫⁻ W, ENNReal.ofReal (300 * a * charge (H * C) n (d W)) ∂(drawn G z s) := Finset.sum_le_sum fun f hf => by
          obtain ⟨ρ, h1, h2, h3⟩ := hmiss (strip z) f n hz hf hn hnl
          exact mean_dues hv hC hH md hst z s hf h1 h2 hn h3
      _ = _ := by
          rw [Finset.sum_const, nsmul_eq_mul, ← lintegral_const_mul' _ _ (ENNReal.natCast_ne_top _)]
          refine lintegral_congr fun W => ?_
          rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
          simp only [g]; congr 1; ring
  -- a life
  have life : ∫⁻ W, strew G τ H Q' e le_rfl f (N * H) (W, (s0, pad H z0, pad H z0, H)) ∂μ ≤ ∫⁻ W, bill g H (N * H) H W ∂μ :=
    strew_bill (G := G) (τ := τ) (Q := Q') (H := H) mf me mg (I := fun z => I (strip z)) (left := fun z => left (strip z))
      (fun z s a y h => hI (strip z) s a y h) (fun z s a y => hl (strip z) s a y) one (N * H) (s0, pad H z0, pad H z0, H) hI0 hl0
  -- small gaps
  have pos : ∀ᵐ W ∂μ, 0 < d W := by
    have : μ.real {W | d W ≤ 0} ≤ 0 := by
      refine le_of_forall_pos_le_add fun ε hε => ?_
      have h1 : μ.real {W | d W ≤ 0} ≤ μ.real {W | d W ≤ ε / K} := measureReal_mono fun W (h : d W ≤ 0) => show d W ≤ ε / K from h.trans (by positivity)
      have h2 := hrare (ε / K) (by positivity)
      rw [mul_div_cancel₀ _ hK.ne'] at h2; linarith
    have h0 : μ {W | d W ≤ 0} = 0 := by
      have := le_antisymm this measureReal_nonneg
      rwa [measureReal_def, ENNReal.toReal_eq_zero_iff, or_iff_left (measure_ne_top _ _)] at this
    rw [ae_iff]; simpa only [not_lt] using h0
  set d' : (m → k → ℝ) → ℝ := fun W => if 0 < d W then d W else 1 with hd'
  have md' : Measurable d' := Measurable.ite (measurableSet_lt measurable_const md) md measurable_const
  have d'0 : ∀ W, 0 < d' W := fun W => by rw [hd']; dsimp only; split_ifs with h; exacts [h, one_pos]
  have rare' : ∀ ε > 0, μ.real {W | d' W ≤ ε} ≤ K * ε := fun ε hε => by
    refine (measureReal_mono fun W hW => ?_).trans (hrare ε hε)
    change d' W ≤ ε at hW
    change d W ≤ ε
    rw [hd'] at hW; dsimp only at hW
    split_ifs at hW with h
    · exact hW
    · linarith [not_lt.1 h]
  obtain ⟨i1, h1⟩ := cake (ν := μ) md' d'0 hK a10 (M := N * C) (by positivity) rare'
  obtain ⟨i2, h2⟩ := cake (ν := μ) md' d'0 hK a20 (M := a2 * (√(N / H) / C)) (by positivity) rare'
  have e2 : a2 * (√((N : ℝ) / H) / C) / (K * a2) = √(N / H) / (K * C) := by field_simp
  rw [e2] at h2
  -- the charges
  have bl : ∫⁻ W, bill g H (N * H) H W ∂μ ≤ ENNReal.ofReal (∫ W, min (a2 * (√(N / H) / C)) (a2 / d' W) ∂μ) := by
    rw [ofReal_integral_eq_lintegral_ofReal i2 (Filter.Eventually.of_forall fun W => le_min (by positivity) (div_pos a20 (d'0 W)).le)]
    refine lintegral_mono_ae (pos.mono fun W hW => ?_)
    rw [bill_eq _ hH]
    have ed : d' W = d W := ite_eq_left hW
    rw [ed]
    simp only [g]
    rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (by positivity) (charge_nonneg y0 _ _)]
    exact ENNReal.ofReal_le_ofReal (charge_sum hC hH hN (by positivity) hW)
  have fin := life.trans bl
  have ms : Measurable fun W => strew G τ H Q' e le_rfl f (N * H) (W, (s0, pad H z0, pad H z0, H)) :=
    (strew_meas (G := G) (τ := τ) (H := H) (Q := Q') me le_rfl mf (N * H)).comp (measurable_id.prodMk measurable_const)
  have iX : Integrable X μ := integrable_toReal_of_lintegral_ne_top ms.aemeasurable (ne_top_of_le_ne_top ENNReal.ofReal_ne_top fin)
  have hX : ∫ W, X W ∂μ ≤ ∫ W, min (a2 * (√(N / H) / C)) (a2 / d' W) ∂μ := by
    have p0 : 0 ≤ ∫ W, min (a2 * (√((N : ℝ) / H) / C)) (a2 / d' W) ∂μ := integral_nonneg fun W => le_min (by positivity) (div_pos a20 (d'0 W)).le
    rw [integral_toReal ms.aemeasurable (ae_lt_top ms (ne_top_of_le_ne_top ENNReal.ofReal_ne_top fin))]
    exact ENNReal.toReal_le_of_le_ofReal p0 fin
  -- world by world
  have pt : ∀ᵐ W ∂μ, D W ≤ X W + 7 / 3 * (C / ℓ) * J + min (N * C) (a1 / d' W) := pos.mono fun W hW => by
    have ed : d' W = d W := ite_eq_left hW
    rw [ed]
    have hd := hDle W
    have h := world_loss (H := H) (Q := Q') (β := β') hΦ mβ' (fun z f => hβ0 _ f) (fun z f => hβB _ f) md hC hℓ hH hL0 hL (lift r (bare c hc')).toClaims
      (raises_lift r c hc') mf (reader_sticks hr (bare c hc')) (pad H z0) N W hW (hdC W) (hgap W hW)
    have es := slips_eq (ℓ := ℓ) (H := H) (s0 := s0) W r c hc' z0 (N * H)
    change slips W ℓ (wager G β') (lift r (bare c hc')).toClaims f mf (s0, pad H z0, pad H z0, H) (N * H) = _ at es
    rw [es] at h
    have e0 := refreeze_eq (s0 := s0) r (bare c hc') z0
    change refreeze r c (s0, z0, z0, H) = _ at e0
    have r0 := ret_nonneg (G := G) (τ := τ) (H := H) (Q := Q') W mf hC.le (s0, pad H z0, pad H z0, H) (N * H)
    dsimp only at r0
    rw [← e0] at h r0
    have x0 : 0 ≤ X W := ENNReal.toReal_nonneg
    change _ ≤ X W + _ + _ at h
    have l0 := lapse_nonneg (ℓ := ℓ) (x := wager G β) hC.le W r c (s0, z0, z0, H) (N * H)
    have bC := (best_le_cap (T := world G W) E H s0 E.start).trans (E.cap_le E.start)
    have cl : 0 ≤ 7 / 3 * (C / ℓ) * J := by positivity
    have k1 : D W ≤ N * C := by have := mul_le_mul_of_nonneg_left bC n0.le; linarith
    have e3 : (pad H z0).1.1.1 = z0.1.1.1 := rfl
    rw [e3] at h
    have p0 : 0 ≤ 272 / 3 * slack ℓ * B * C ^ 2 / d W + 7 / 3 * (C / ℓ) := by positivity
    have h2 := mul_le_mul_of_nonneg_left hroom p0
    have e4 : (272 / 3 * slack ℓ * B * C ^ 2 / d W + 7 / 3 * (C / ℓ)) * J = a1 / d W + 7 / 3 * (C / ℓ) * J := by rw [ha1]; ring
    have k2 : D W ≤ X W + 7 / 3 * (C / ℓ) * J + a1 / d W := by linarith
    rcases min_choice (N * C) (a1 / d W) with h | h <;> rw [h] <;> linarith
  have i3 : Integrable (fun W => X W + 7 / 3 * (C / ℓ) * J) μ := iX.add (integrable_const _)
  have := integral_mono_ae hD (i3.add i1) pt
  rw [integral_add' i3 i1, integral_add iX (integrable_const _), integral_const, probReal_univ, one_smul] at this
  have e5 : 7 / 3 * C * J / ℓ = 7 / 3 * (C / ℓ) * J := by ring
  rw [e5]
  have e6 := hX.trans h2
  linarith

end Rates

/-! ### 8. Gaps that fit -/

section Margin

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A : Type*} [MeasurableSpace S] [MeasurableSpace A] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C : ℝ} {E : Rounds τ H s0 C} [Finite A] [Nonempty A] {Φ : Finset (k → ℝ)} {Ψ : Finset (ℕ × S × A × A)}

variable (G τ C) in
/-- The least difference, over the listed steps, states and pairs of actions, between what two actions are worth in the world `W`, and no more than `C`.
It is `0` where two listed actions tie. If that happens on a set of worlds of positive chance, no `K` exists for it; `core` of the least difference that is not `0` may still do. -/
noncomputable def margin (Ψ : Finset (ℕ × S × A × A)) (W : m → k → ℝ) : ℝ :=
  Ψ.fold min C fun p => |look τ (world G W) p.1 p.2.1 p.2.2.1 - look τ (world G W) p.1 p.2.1 p.2.2.2|

lemma margin_le (W : m → k → ℝ) : margin G τ C Ψ W ≤ C := Finset.fold_min_le _ |>.2 (Or.inl le_rfl)

lemma best_world_meas (h : ℕ) : Measurable fun p : (m → k → ℝ) × S => Frozen.best τ (world G p.1) h p.2 := by
  induction h with
  | zero => exact measurable_const
  | succ h ih =>
    refine Measurable.iSup fun a => ?_
    have g : Measurable fun q : ((m → k → ℝ) × S) × (m → ℝ) => ((q.1.2, a), q.2) := (measurable_fst.snd.prodMk measurable_const).prodMk measurable_snd
    have mm : Measurable fun q : ((m → k → ℝ) × S) × (m → ℝ) => τ.pay q.1.2 a q.2 + Frozen.best τ (world G q.1.1) h (τ.move q.1.2 a q.2) :=
      (τ.pay_meas.comp g).add (ih.comp (measurable_fst.fst.prodMk (τ.move_meas.comp g)))
    have c : Measurable fun p : (m → k → ℝ) × S => (p.1, (p.2, a)) := measurable_fst.prodMk (measurable_snd.prodMk measurable_const)
    exact (mm.stronglyMeasurable.integral_kernel_prod_right' (κ := (model G).likK.comap _ c)).measurable

lemma look_world_meas (h : ℕ) (s : S) (a : A) : Measurable fun W : m → k → ℝ => look τ (world G W) h s a := by
  have mm : Measurable fun q : (m → k → ℝ) × (m → ℝ) => τ.pay s a q.2 + Frozen.best τ (world G q.1) h (τ.move s a q.2) :=
    ((pay_meas' s a).comp measurable_snd).add ((best_world_meas h).comp (measurable_fst.prodMk ((move_meas' s a).comp measurable_snd)))
  have c : Measurable fun W : m → k → ℝ => (W, (s, a)) := measurable_id.prodMk measurable_const
  exact (mm.stronglyMeasurable.integral_kernel_prod_right' (κ := (model G).likK.comap _ c)).measurable

lemma margin_meas : Measurable (margin G τ C Ψ) := by
  classical
  unfold margin
  induction Ψ using Finset.induction_on with
  | empty => simp only [Finset.fold_empty]; exact measurable_const
  | insert p s hp ih =>
    simp only [Finset.fold_insert hp]
    exact Measurable.min (continuous_abs.measurable.comp ((look_world_meas p.1 p.2.1 p.2.2.1).sub (look_world_meas p.1 p.2.1 p.2.2.2))) ih

/-- **It is a gap**, if every pair of actions that is left out is worth the same in every world. -/
lemma margin_gap (hΨ : ∀ h s a a', h < H → E.on (h + 1) s → (h, s, a, a') ∈ Ψ ∨ ∀ W, look τ (world G W) h s a = look τ (world G W) h s a') (W : m → k → ℝ) :
    Gap E (world G W) (margin G τ C Ψ W) := fun h s a hh hs => by
  obtain ⟨b, hb⟩ := exists_eq_ciSup_of_finite (f := fun a => look τ (world G W) h s a)
  have hb : look τ (world G W) h s b = Frozen.best τ (world G W) (h + 1) s := hb
  have le := look_le (τ := τ) (T := world G W) h s a
  rcases hΨ h s a b hh hs with h1 | h1
  · right
    have : margin G τ C Ψ W ≤ |look τ (world G W) h s a - look τ (world G W) h s b| := Finset.fold_min_le _ |>.2 (Or.inr ⟨_, h1, le_rfl⟩)
    rw [hb, abs_of_nonpos (by linarith)] at this; linarith
  · left; rw [h1 W, hb]

/-- What an action is worth moves by at most `H C b` when no prediction moves by more than `b` standard deviations of the noise. -/
lemma look_move (hC : 0 ≤ C) (hΦ : ∀ s a, G.φ s a ∈ Φ) {W W' : m → k → ℝ} {b : ℝ} (hb : 0 ≤ b)
    (h : ∀ g ∈ Φ, G.v⁻¹ * ∑ j, (g ⬝ᵥ (W' j - W j)) ^ 2 ≤ b ^ 2) :
    ∀ h s a, E.on (h + 1) s → |look τ (world G W') h s a - look τ (world G W) h s a| ≤ (h + 1 : ℕ) * (C * b) := by
  have nr : ∀ s a, Near (world G W (s, a)) (world G W' (s, a)) (b ^ 2) := fun s a => by
    have hv := G.v_pos
    refine (near G W W' s a).mono ?_
    have e2 : 2 * swapCost G.v (G.φ s a) W W' = G.v⁻¹ * ∑ j, (G.φ s a ⬝ᵥ (W' j - W j)) ^ 2 := by unfold swapCost; field_simp
    rw [e2]; exact h _ (hΦ s a)
  have cb : 0 ≤ C * b := mul_nonneg hC hb
  -- one step, given the values after it
  have go : ∀ h, (∀ s, E.on h s → |Frozen.best τ (world G W') h s - Frozen.best τ (world G W) h s| ≤ h * (C * b)) →
      ∀ s a, E.on (h + 1) s → |look τ (world G W') h s a - look τ (world G W) h s a| ≤ (h + 1 : ℕ) * (C * b) := fun h ih s a hs => by
    have bm := best_mem (τ := τ) (T := world G W) h
    set F : (m → ℝ) → ℝ := fun y => τ.pay s a y + Frozen.best τ (world G W) h (τ.move s a y) with hF
    have mF : Measurable F := (pay_meas' s a).add (bm.1.comp (move_meas' s a))
    have F0 : ∀ y, 0 ≤ F y := fun y => add_nonneg (τ.pay_nonneg _ _ _) (bm.2 _).1
    have F1 : ∀ y, F y ≤ C := fun y => (add_le_add_right (best_le_cap E h _ (E.step a y hs)) _).trans ((E.cap_step a y hs).trans (E.cap_le hs))
    have h1 := near_move hC (sq_nonneg b) (nr s a) mF F0 F1
    rw [Real.sqrt_sq hb] at h1
    have iF : Integrable F (world G W' (s, a)) := bdd_int mF fun y => by rw [abs_of_nonneg (F0 y)]; exact F1 y
    have h2 : |look τ (world G W') h s a - ∫ y, F y ∂(world G W' (s, a))| ≤ h * (C * b) := by
      unfold Clip.look
      rw [← integral_sub (Clip.best_int h s a) iF]
      have := norm_integral_le_of_norm_le_const (μ := world G W' (s, a)) (C := h * (C * b))
        (f := fun y => τ.pay s a y + Frozen.best τ (world G W') h (τ.move s a y) - F y) (Filter.Eventually.of_forall fun y => by
          rw [Real.norm_eq_abs]
          have := ih _ (E.step a y hs)
          rw [hF]; dsimp only; rwa [add_sub_add_left_eq_sub])
      simpa using this
    have e : look τ (world G W) h s a = ∫ y, F y ∂(world G W (s, a)) := rfl
    rw [e]
    have h3 := abs_add_le (look τ (world G W') h s a - ∫ y, F y ∂(world G W' (s, a))) (∫ y, F y ∂(world G W' (s, a)) - ∫ y, F y ∂(world G W (s, a)))
    rw [sub_add_sub_cancel] at h3
    push_cast; linarith
  have bs : ∀ h s, E.on h s → |Frozen.best τ (world G W') h s - Frozen.best τ (world G W) h s| ≤ h * (C * b) := by
    intro h
    induction h with
    | zero => intro s _; simp [Frozen.best]
    | succ h ih =>
      intro s hs
      have g := go h ih s
      have up : ∀ U U' : m → k → ℝ, (∀ a, look τ (world G U') h s a ≤ look τ (world G U) h s a + (h + 1 : ℕ) * (C * b)) →
          Frozen.best τ (world G U') (h + 1) s ≤ Frozen.best τ (world G U) (h + 1) s + (h + 1 : ℕ) * (C * b) := fun U U' q =>
        ciSup_le fun a => (q a).trans (add_le_add_left (look_le h s a) _)
      have u1 := up W W' fun a => by have := (abs_le.1 (g a hs)).2; linarith
      have u2 := up W' W fun a => by have := (abs_le.1 (g a hs)).1; linarith
      exact abs_le.2 ⟨by linarith, by linarith⟩
  exact fun h s a hs => go h (bs h) s a hs

/-- It is steady, whatever the task. -/
lemma margin_steady (hC : 0 ≤ C) (hΦ : ∀ s a, G.φ s a ∈ Φ) (hon : ∀ p ∈ Ψ, p.1 < H ∧ E.on (p.1 + 1) p.2.1) :
    Steady Φ G.v H C (margin (m := m) G τ C Ψ) := fun W W' b hb h => by
  have cb : 0 ≤ C * b := mul_nonneg hC hb
  have R0 : 0 ≤ 2 * (H * C * b) := by have : 0 ≤ (H : ℝ) * (C * b) := by positivity
                                      linarith
  rw [← sub_le_iff_le_add]
  refine (Finset.le_fold_min _).2 ⟨?_, fun p hp => ?_⟩
  · have := margin_le (G := G) (τ := τ) (C := C) (Ψ := Ψ) W'; linarith
  obtain ⟨p1, p2⟩ := hon p hp
  have m1 : margin G τ C Ψ W' ≤ |look τ (world G W') p.1 p.2.1 p.2.2.1 - look τ (world G W') p.1 p.2.1 p.2.2.2| :=
    Finset.fold_min_le _ |>.2 (Or.inr ⟨p, hp, le_rfl⟩)
  have a1 := look_move (E := E) hC hΦ hb h p.1 p.2.1 p.2.2.1 p2
  have a2 := look_move (E := E) hC hΦ hb h p.1 p.2.1 p.2.2.2 p2
  have hH : ((p.1 + 1 : ℕ) : ℝ) * (C * b) ≤ H * (C * b) := mul_le_mul_of_nonneg_right (Nat.cast_le.2 p1) cb
  have t := abs_sub_abs_le_abs_sub (look τ (world G W') p.1 p.2.1 p.2.2.1 - look τ (world G W') p.1 p.2.1 p.2.2.2)
    (look τ (world G W) p.1 p.2.1 p.2.2.1 - look τ (world G W) p.1 p.2.1 p.2.2.2)
  have t2 := abs_sub (look τ (world G W') p.1 p.2.1 p.2.2.1 - look τ (world G W) p.1 p.2.1 p.2.2.1)
    (look τ (world G W') p.1 p.2.1 p.2.2.2 - look τ (world G W) p.1 p.2.1 p.2.2.2)
  rw [sub_sub_sub_comm] at t
  linarith

/-- A steady number is continuous in the world, so it can be averaged over a prior. -/
lemma Steady.continuous {v : ℝ} {d : (m → k → ℝ) → ℝ} (h : Steady Φ v H C d) : Continuous d := by
  refine Metric.continuous_iff'.2 fun W ε hε => ?_
  obtain ⟨b, hb, hbε⟩ : ∃ b : ℝ, 0 < b ∧ 2 * (H * C * b) < ε := by
    refine ⟨ε / (4 * (|H * C| + 1)), by positivity, ?_⟩
    calc 2 * (H * C * (ε / (4 * (|H * C| + 1)))) ≤ 2 * ((|H * C| + 1) * (ε / (4 * (|H * C| + 1)))) := by
          have := le_abs_self (H * C); gcongr; linarith
      _ = ε / 2 := by field_simp; norm_num
      _ < ε := by linarith
  have near : ∀ᶠ U in nhds W, ∀ g ∈ Φ, v⁻¹ * ∑ j, (g ⬝ᵥ (U j - W j)) ^ 2 < b ^ 2 := by
    refine (Filter.eventually_all_finset Φ).2 fun g _ => ?_
    have c : Continuous fun U : m → k → ℝ => v⁻¹ * ∑ j, (g ⬝ᵥ (U j - W j)) ^ 2 := by
      simp only [dotProduct, Pi.sub_apply]; fun_prop
    refine (c.tendsto W).eventually (gt_mem_nhds ?_)
    simpa using pow_pos hb 2
  filter_upwards [near] with U hU
  have u1 := h W U b hb.le fun g hg => (hU g hg).le
  have u2 := h U W b hb.le fun g hg => by
    refine le_trans (le_of_eq ?_) (hU g hg).le
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← neg_sub (U j) (W j), dotProduct_neg, neg_sq]
  rw [Real.dist_eq, abs_lt]
  exact ⟨by linarith, by linarith⟩

variable (H C) in
/-- The largest steady number that is nowhere above `g`: the least of `g U + 2 H C b` over worlds `U` that are `b` away. -/
noncomputable def core (Φ : Finset (k → ℝ)) (v : ℝ) (g : (m → k → ℝ) → ℝ) (W : m → k → ℝ) : ℝ :=
  sInf {r | ∃ U b, 0 ≤ b ∧ (∀ f ∈ Φ, v⁻¹ * ∑ j, (f ⬝ᵥ (W j - U j)) ^ 2 ≤ b ^ 2) ∧ r = g U + 2 * (H * C * b)}

section Core
variable {v : ℝ} {g : (m → k → ℝ) → ℝ}

lemma core_bdd (hC : 0 ≤ C) (g0 : ∀ W, 0 ≤ g W) (W : m → k → ℝ) :
    BddBelow {r | ∃ U b, 0 ≤ b ∧ (∀ f ∈ Φ, v⁻¹ * ∑ j, (f ⬝ᵥ (W j - U j)) ^ 2 ≤ b ^ 2) ∧ r = g U + 2 * (H * C * b)} :=
  ⟨0, by rintro r ⟨U, b, hb, -, rfl⟩; have := g0 U; positivity⟩

lemma core_le (hC : 0 ≤ C) (g0 : ∀ W, 0 ≤ g W) (W : m → k → ℝ) : core H C Φ v g W ≤ g W :=
  csInf_le (core_bdd hC g0 W) ⟨W, 0, le_rfl, fun f _ => by simp, by ring⟩

lemma le_core {d : (m → k → ℝ) → ℝ} (hd : Steady Φ v H C d) (h : ∀ W, d W ≤ g W) (W : m → k → ℝ) : d W ≤ core H C Φ v g W := by
  refine le_csInf ⟨_, W, 0, le_rfl, fun f _ => by simp, rfl⟩ ?_
  rintro r ⟨U, b, hb, hU, rfl⟩
  exact (hd U W b hb hU).trans (by linarith [h U])

lemma core_steady (hv : 0 < v) (hC : 0 ≤ C) (g0 : ∀ W, 0 ≤ g W) : Steady Φ v H C (core (m := m) H C Φ v g) := fun W W' b hb h => by
  rw [← sub_le_iff_le_add]
  refine le_csInf ⟨_, W, 0, le_rfl, fun f _ => by simp, rfl⟩ ?_
  rintro r ⟨U, a, ha, hU, rfl⟩
  rw [sub_le_iff_le_add]
  refine (csInf_le (core_bdd hC g0 W') ⟨U, a + b, by positivity, fun f hf => ?_, rfl⟩).trans (le_of_eq (by ring))
  have h1 := hU f hf
  have h2 := h f hf
  rw [inv_mul_le_iff₀ hv] at h1 h2 ⊢
  have e : ∀ j, f ⬝ᵥ (W' j - U j) = f ⬝ᵥ (W j - U j) + f ⬝ᵥ (W' j - W j) := fun j => by rw [← dotProduct_add]; congr 1; abel
  have cs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => f ⬝ᵥ (W j - U j)) (fun j => f ⬝ᵥ (W' j - W j))
  set A := ∑ j, (f ⬝ᵥ (W j - U j)) ^ 2
  set B := ∑ j, (f ⬝ᵥ (W' j - W j)) ^ 2
  set X := ∑ j, (f ⬝ᵥ (W j - U j)) * (f ⬝ᵥ (W' j - W j))
  have B0 : 0 ≤ B := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have x : X ≤ v * a * b := by
    refine le_trans (le_abs_self _) (abs_le_of_sq_le_sq (cs.trans ?_) (by positivity))
    calc A * B ≤ (v * a ^ 2) * (v * b ^ 2) := mul_le_mul h1 h2 B0 (by positivity)
      _ = _ := by ring
  have : ∑ j, (f ⬝ᵥ (W' j - U j)) ^ 2 = A + 2 * X + B := by
    simp only [e, add_sq, Finset.sum_add_distrib, A, B, X, Finset.mul_sum, mul_assoc]
  rw [this]; nlinarith

/-- **Any gap will do.** Whatever gap `g` between best and other actions is known, measurable or not, `core g` is measurable, steady, at most `C` and a gap.
Only its chance of being small is left to check. -/
lemma core_gap (hv : 0 < v) (hC : 0 ≤ C) (g0 : ∀ W, 0 ≤ g W) (gC : ∀ W, g W ≤ C) (hg : ∀ W, 0 < g W → Gap E (world G W) (g W)) :
    Measurable (core (m := m) H C Φ v g) ∧ Steady Φ v H C (core (m := m) H C Φ v g) ∧ (∀ W, core H C Φ v g W ≤ C) ∧
      ∀ W, 0 < core H C Φ v g W → Gap E (world G W) (core H C Φ v g W) :=
  ⟨(core_steady hv hC g0).continuous.measurable, core_steady hv hC g0, fun W => (core_le hC g0 W).trans (gC W), fun W hW h s a hh hs =>
    (hg W (hW.trans_le (core_le hC g0 W)) h s a hh hs).imp_right fun q => q.trans (sub_le_sub_left (core_le hC g0 W) _)⟩

end Core

end Margin

/-! ### 9. One outcome: the sharp chance of a miss -/

section One

/-- With one number per outcome, `tail` is `exp (-b / 2)` times the root of `b`. -/
lemma tail_one {b : ℝ} (hb : 0 ≤ b) : tail Unit b ≤ ENNReal.ofReal (Real.exp (-b / 2) * (12 + 2 * √b)) := by
  set x := √b with hx
  have x0 : 0 ≤ x := Real.sqrt_nonneg b
  have x2 : x ^ 2 = b := Real.sq_sqrt hb
  set E : ℝ → ℝ := fun u => Real.exp (-(1 / 2) * u ^ 2) with hE
  set q : ℝ := (√(2 * Real.pi))⁻¹ with hq
  have pi0 := Real.pi_pos
  have q0 : 0 < q := by positivity
  have gi : Integrable E := integrable_exp_neg_mul_sq (by norm_num)
  have gt : ∫ u in Set.Ioi (0 : ℝ), E u = √(2 * Real.pi) / 2 := by
    rw [hE, integral_gaussian_Ioi]; congr 2; field_simp
  have g2 : Integrable fun u : ℝ => u ^ 2 * E u := by
    have := integrable_rpow_mul_exp_neg_mul_sq (b := 1 / 2) (by norm_num) (s := 2) (by norm_num)
    simpa only [Real.rpow_two] using this
  -- on the line
  have line : tail Unit b = ∫⁻ u : ℝ, ENNReal.ofReal (q * (E u * if b < u ^ 2 then 2 * u ^ 2 + 10 else 0)) := by
    unfold tail
    rw [← (MeasureTheory.volume_preserving_funUnique Unit ℝ).symm.lintegral_comp_emb (MeasurableEquiv.measurableEmbedding _)]
    refine lintegral_congr fun u => ?_
    rw [← ENNReal.ofReal_mul (bell_nonneg _)]
    congr 1
    rw [bell_eq]
    have e : ∀ i, (MeasurableEquiv.funUnique Unit ℝ).symm u i = u := fun i => rfl
    simp only [dotProduct, Fintype.sum_unique, e, Fintype.card_unit, pow_one, ball, Nat.cast_one]
    have e1 : u * u = u ^ 2 := (pow_two u).symm
    rw [e1, hE, hq]
    dsimp only
    rw [show -u ^ 2 / 2 = -(1 / 2) * u ^ 2 by ring, mul_assoc]
    norm_num
  -- the tail of the Gaussian, by a shift
  have t1 : ∫ u in Set.Ioi x, E u ≤ Real.exp (-b / 2) * (√(2 * Real.pi) / 2) := by
    have e : ∫ u in Set.Ioi x, E u = ∫ s in Set.Ioi (0 : ℝ), E (s + x) := by
      have h := (measurePreserving_add_right (volume : Measure ℝ) x).setIntegral_preimage_emb (measurableEmbedding_addRight x) E (Set.Ioi x)
      rw [← h]; congr 1; congr 1; ext u; simp
    rw [e, ← gt, ← integral_const_mul]
    refine setIntegral_mono_on (gi.comp_add_right x).integrableOn (gi.const_mul _).integrableOn measurableSet_Ioi fun s hs => ?_
    have s0 : 0 < s := hs
    rw [hE]; dsimp only; rw [← Real.exp_add]
    refine Real.exp_le_exp.2 ?_
    have := mul_nonneg s0.le x0
    nlinarith
  -- by parts
  have t2 : ∫ u in Set.Ioi x, (u ^ 2 - 1) * E u = x * Real.exp (-b / 2) := by
    have dv : ∀ u ∈ Set.Ici x, HasDerivAt (fun u : ℝ => -(u * E u)) ((u ^ 2 - 1) * E u) u := fun u _ => by
      have h1 : HasDerivAt E (E u * (-(1 / 2) * (2 * u))) u := by
        have := ((hasDerivAt_pow 2 u).const_mul (-(1 / 2) : ℝ)).exp
        refine this.congr_deriv ?_
        rw [hE]; simp
      have h2 := ((hasDerivAt_id u).mul h1).neg
      refine h2.congr_deriv ?_
      simp only [id]; ring
    have lim : Filter.Tendsto (fun u : ℝ => -(u * E u)) Filter.atTop (nhds 0) := by
      have h := (rpow_mul_exp_neg_mul_sq_isLittleO_exp_neg (b := 1 / 2) (by norm_num) 1).trans_tendsto
        (Real.tendsto_exp_atBot.comp (Filter.tendsto_id.const_mul_atTop_of_neg (r := -(1 / 2 : ℝ)) (by norm_num)))
      have := h.neg
      simpa only [Real.rpow_one, neg_zero] using this
    have i : IntegrableOn (fun u : ℝ => (u ^ 2 - 1) * E u) (Set.Ioi x) := by
      refine (g2.sub gi).integrableOn.congr_fun (fun u _ => ?_) measurableSet_Ioi
      simp only [Pi.sub_apply]; ring
    rw [integral_Ioi_of_hasDerivAt_of_tendsto' dv i lim]
    rw [hE]; dsimp only; rw [show -(1 / 2) * x ^ 2 = -b / 2 by rw [x2]; ring]; ring
  have half : ∫ u in Set.Ioi x, E u * (2 * u ^ 2 + 10) ≤ Real.exp (-b / 2) * (2 * x + 6 * √(2 * Real.pi)) := by
    have e : ∀ u : ℝ, E u * (2 * u ^ 2 + 10) = 2 * ((u ^ 2 - 1) * E u) + 12 * E u := fun u => by ring
    have i : IntegrableOn (fun u : ℝ => (u ^ 2 - 1) * E u) (Set.Ioi x) := by
      refine (g2.sub gi).integrableOn.congr_fun (fun u _ => ?_) measurableSet_Ioi
      simp only [Pi.sub_apply]; ring
    simp only [e]
    rw [integral_add (i.const_mul 2) (gi.integrableOn.const_mul 12), integral_const_mul, integral_const_mul, t2]
    linarith
  -- both sides
  have hi : Integrable fun u : ℝ => E u * (2 * u ^ 2 + 10) := by
    refine ((g2.const_mul 2).add (gi.const_mul 10)).congr (Filter.Eventually.of_forall fun u => ?_)
    simp only [Pi.add_apply]; ring
  have p0 : ∀ u, 0 ≤ E u * (2 * u ^ 2 + 10) := fun u => mul_nonneg (Real.exp_pos _).le (by positivity)
  have right : ∫⁻ u in Set.Ioi x, ENNReal.ofReal (q * (E u * (2 * u ^ 2 + 10))) ≤ ENNReal.ofReal (q * (Real.exp (-b / 2) * (2 * x + 6 * √(2 * Real.pi)))) := by
    rw [← ofReal_integral_eq_lintegral_ofReal (hi.integrableOn.const_mul q) (Filter.Eventually.of_forall fun u => mul_nonneg q0.le (p0 u)), integral_const_mul]
    exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left half q0.le)
  have left : ∫⁻ u in Set.Iio (-x), ENNReal.ofReal (q * (E u * (2 * u ^ 2 + 10))) = ∫⁻ u in Set.Ioi x, ENNReal.ofReal (q * (E u * (2 * u ^ 2 + 10))) := by
    have h := (Measure.measurePreserving_neg (volume : Measure ℝ)).setLIntegral_comp_preimage_emb (MeasurableEquiv.neg ℝ).measurableEmbedding
      (fun u => ENNReal.ofReal (q * (E u * (2 * u ^ 2 + 10)))) (Set.Iio (-x))
    have s : Neg.neg ⁻¹' Set.Iio (-x) = Set.Ioi x := by ext u; simp
    rw [s] at h
    rw [← h]
    refine lintegral_congr fun u => ?_
    rw [hE]; simp only [even_two.neg_pow]
  rw [line]
  have split : ∀ u : ℝ, ENNReal.ofReal (q * (E u * if b < u ^ 2 then 2 * u ^ 2 + 10 else 0)) ≤
      (Set.Iio (-x) ∪ Set.Ioi x).indicator (fun u => ENNReal.ofReal (q * (E u * (2 * u ^ 2 + 10)))) u := fun u => by
    split_ifs with h
    · have : u ∈ Set.Iio (-x) ∪ Set.Ioi x := by
        have : x < |u| := by rw [← Real.sqrt_sq_eq_abs]; exact Real.sqrt_lt_sqrt hb h
        rcases lt_abs.1 this with h | h
        · exact Or.inr h
        · exact Or.inl (show u < -x by linarith)
      rw [Set.indicator_of_mem this]
    · simp
  refine (lintegral_mono split).trans ?_
  rw [lintegral_indicator (measurableSet_Iio.union measurableSet_Ioi)]
  refine (lintegral_union_le _ _ _).trans ?_
  rw [left, ← two_mul]
  refine (mul_le_mul_right right 2).trans ?_
  rw [show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by simp, ← ENNReal.ofReal_mul (by norm_num)]
  refine ENNReal.ofReal_le_ofReal ?_
  have r1 : 2 ≤ √(2 * Real.pi) := Real.le_sqrt_of_sq_le (by nlinarith [Real.pi_gt_three])
  have r2 : q * √(2 * Real.pi) = 1 := inv_mul_cancel₀ (by positivity)
  have r3 : 2 * q ≤ 1 := by nlinarith
  have ep := Real.exp_pos (-b / 2)
  have : 2 * (q * (Real.exp (-b / 2) * (2 * x + 6 * √(2 * Real.pi)))) = Real.exp (-b / 2) * (12 * (q * √(2 * Real.pi)) + 2 * x * (2 * q)) := by ring
  rw [this, r2, mul_one]
  refine mul_le_mul_of_nonneg_left ?_ ep.le
  nlinarith

/-- For one number per outcome the root of a logarithm is enough. -/
lemma rare_one (κ X : ℝ) : Rare Unit κ X (max 1 κ * (12 + 2 * √(2 * Real.log (1 + X)))) := fun u h0 h => by
  have l0 : 0 ≤ Real.log (1 + u) := Real.log_nonneg (by linarith)
  refine (mul_le_mul_left (tail_one (by positivity)) _).trans ?_
  rw [← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have e : Real.exp (-(2 * Real.log (1 + u)) / 2) = (1 + u)⁻¹ := by
    rw [show -(2 * Real.log (1 + u)) / 2 = -Real.log (1 + u) by ring, Real.exp_neg, Real.exp_log (by linarith)]
  rw [e]
  have a1 : (1 + u)⁻¹ * (1 + κ * u) ≤ max 1 κ := by
    rw [inv_mul_le_iff₀ (by linarith)]; nlinarith [le_max_left 1 κ, mul_le_mul_of_nonneg_right (le_max_right 1 κ) h0]
  have a2 : √(2 * Real.log (1 + u)) ≤ √(2 * Real.log (1 + X)) :=
    Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (Real.log_le_log (by linarith) (by linarith)) zero_le_two)
  have m0 : 0 ≤ max 1 κ := zero_le_one.trans (le_max_left _ _)
  calc _ = (1 + u)⁻¹ * (1 + κ * u) * (12 + 2 * √(2 * Real.log (1 + u))) := by ring
    _ ≤ max 1 κ * (12 + 2 * √(2 * Real.log (1 + u))) := mul_le_mul_of_nonneg_right a1 (by positivity)
    _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) m0

end One

/-! ### 10. The rule -/

section Rule

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C L ℓ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}
variable [Finite A] [Nonempty A] {Φ : Finset (k → ℝ)} {d : (m → k → ℝ) → ℝ} {left : Bel k m Λ → ℕ}

/-- The bound for the rule with the bonus `lai`. `X` is the largest its argument gets, `a` comes from `Rare`, `J` is what there is to learn. -/
noncomputable def bound (C ℓ J X a K : ℝ) (Φ H N : ℕ) : ℝ :=
  7 / 3 * C * J / ℓ
    + K * (272 / 3 * slack ℓ * (2 * Real.log (1 + X)) * C ^ 2 * J) * (1 + Real.log (1 + N * C / (K * (272 / 3 * slack ℓ * (2 * Real.log (1 + X)) * C ^ 2 * J))))
    + K * (300 * a * Φ * H * C ^ 2 * (1 + Real.log N)) * (1 + Real.log (1 + √(N / H) / (K * C)))

/-- **The rate of the rule we build, in the mean over a fixed prior, inside episodes.** The bonus is `2 log (1 + steps left × reach / κ)`. -/
theorem lai_loss (hΦ : ∀ s a, G.φ s a ∈ Φ) {κ X U J r K a : ℝ} (hκ : 0 < κ) (hX : 0 < X) (hJ : 0 < J) (hC : 0 < C) (hℓ : 0 < ℓ) (hr : ℓ ≤ r) (hH : 0 < H)
    (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    (c : Claims τ (notebook G Q) E) (hc' : Raises (wager G (lai Φ G.v κ X left)) c) (z0 : Bel k m Λ) {N : ℕ} (hN : 0 < N)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J) (ml : Measurable left)
    (hl : ∀ z s a y, left ((notebook G Q).upd z s a y) = left z - 1) (hl0 : left z0 = N * H) (hU : ∀ g ∈ Φ, wide G.v z0 g ≤ U) (hUX : N * H * U / κ ≤ X)
    (ha : 0 < a) (hm : Rare m κ X a)
    (md : Measurable d) (hst : Steady Φ G.v H C d) (hdC : ∀ W, d W ≤ C) (hgap : ∀ W, 0 < d W → Gap E (world G W) (d W)) (hK : 0 < K)
    (hrare : ∀ ε > 0, (drawn G z0 s0).real {W | d W ≤ ε} ≤ K * ε)
    {D : (m → k → ℝ) → ℝ} (hD : Integrable D (drawn G z0 s0))
    (hDle : ∀ W, D W ≤ N * Frozen.best τ (world G W) H s0 - (real τ (world G W)).ret s0 (refreeze r c (s0, z0, z0, H)) Prod.fst 1 (N * H)
      - 4 / 3 * lapse W ℓ r (wager G (lai Φ G.v κ X left)) c (s0, z0, z0, H) (N * H)) :
    ∫ W, D W ∂(drawn G z0 s0) ≤ bound C ℓ J X a K Φ.card H N := by
  have hv := G.v_pos
  have U0 : 0 ≤ U := (wide_nonneg hv z0 _).trans (hU _ (hΦ s0 (Classical.arbitrary A)))
  refine prior_loss (B := 2 * Real.log (1 + X)) hΦ (lai_meas ml) (fun z f => (lai_mem hv hκ hX.le left z f).1) (fun z f => (lai_mem hv hκ hX.le left z f).2)
    (mul_pos two_pos (Real.log_pos (by linarith))) hJ hC hℓ hr hH hL0 hL c hc' z0 hN hroom (I := fun z => (∀ g ∈ Φ, wide G.v z g ≤ U) ∧ left z ≤ N * H)
    (left := left) (fun z s a y h => ⟨fun g hg => le_trans ?_ (h.1 g hg), by rw [hl]; exact (Nat.sub_le _ _).trans h.2⟩) ⟨hU, hl0.le⟩ hl hl0.ge ha
    (fun z f n hz hf _ hn => ⟨reach Φ G.v z f, reach_nonneg hv z f, reach_spec hv z f, lai_tail hv hκ hm (le_trans ?_ hUX) hn⟩)
    md hst hdC hgap hK hrare hD hDle
  · unfold wide
    exact div_le_div_of_nonneg_right (form_step_le (φ := G.φ s a) hv z.1.1.2 g) hv.le
  · have h1 := reach_le hv U0 z hz.1 f
    have h2 : (left z : ℝ) ≤ N * H := by exact_mod_cast hz.2
    exact div_le_div_of_nonneg_right (mul_le_mul h2 h1 (reach_nonneg hv z f) (by positivity)) hκ.le

variable [MeasurableSingletonClass A]

/-- **Hence the gap to the Bayes optimum.** No policy, whatever it computes from the prior and the past, earns more than that above the rule in the mean
over the prior, if the critic is exact. -/
theorem lai_bayes (hΦ : ∀ s a, G.φ s a ∈ Φ) {κ X U J r K a : ℝ} (hκ : 0 < κ) (hX : 0 < X) (hJ : 0 < J) (hC : 0 < C) (hℓ : 0 < ℓ) (hr : ℓ ≤ r) (hH : 0 < H)
    (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    (c : Claims τ (notebook G Q) E) (hc' : Raises (wager G (lai Φ G.v κ X left)) c)
    (hex : ∀ z h s, exceed (wager G (lai Φ G.v κ X left)) c z h s = 0) (hun : ∀ z, c.under z = 0) (z0 : Bel k m Λ) {N : ℕ} (hN : 0 < N)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J) (ml : Measurable left)
    (hl : ∀ z s a y, left ((notebook G Q).upd z s a y) = left z - 1) (hl0 : left z0 = N * H) (hU : ∀ g ∈ Φ, wide G.v z0 g ≤ U) (hUX : N * H * U / κ ≤ X)
    (ha : 0 < a) (hm : Rare m κ X a)
    (md : Measurable d) (hst : Steady Φ G.v H C d) (hdC : ∀ W, d W ≤ C) (hgap : ∀ W, 0 < d W → Gap E (world G W) (d W)) (hK : 0 < K)
    (hrare : ∀ ε > 0, (drawn G z0 s0).real {W | d W ≤ ε} ≤ K * ε) (hmove : ∀ s a y, τ.move s a y = G.move s a y) (π : Policy A (ℝ × (m → ℝ))) :
    ∫ W, (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) ∂(drawn G z0 s0)
      - ∫ W, (real τ (world G W)).ret s0 (refreeze r c (s0, z0, z0, H)) Prod.fst 1 (N * H) ∂(drawn G z0 s0) ≤ bound C ℓ J X a K Φ.card H N := by
  have i1 := (mixed_ret hmove z0 s0 π (N * H)).1
  have i2 := (mixed_ret hmove z0 s0 (refreeze r c (s0, z0, z0, H)) (N * H)).1
  rw [← integral_sub i1 i2]
  refine lai_loss hΦ hκ hX hJ hC hℓ hr hH hL0 hL c hc' z0 hN hroom ml hl hl0 hU hUX ha hm md hst hdC hgap hK hrare (i1.sub i2) fun W => ?_
  have l0 : lapse W ℓ r (wager G (lai Φ G.v κ X left)) c (s0, z0, z0, H) (N * H) = 0 := by
    have h0 : ∀ p, slip ℓ (wager G (lai Φ G.v κ X left)) c p = 0 := fun p => by unfold slip; simp [hex, hun]
    unfold lapse
    simp [h0]
  rw [l0]
  have := ret_le_episodes (T := world G W) E N π
  linarith

end Rule

/-! ### 11. A world where every hypothesis holds -/

namespace Push

open Bamdp.Value.Gate Bamdp.Clip.Push

variable {H : ℕ}

/-- The memory also counts the steps left. -/
def clock : Notes (ℕ × Bool) (Unit → Bool) (Unit → ℝ) ℕ where
  note n _ _ _ := n - 1
  note_meas := (Measurable.of_discrete (f := fun n : ℕ => n - 1)).comp measurable_fst.fst

/-- `P = 1`, `S = 0`: the hidden weight is standard normal. `n` steps are left. -/
noncomputable def begin (n : ℕ) : Bel Unit Unit ℕ := (start.1, n)

/-- The features: pushing at the gate, and all else. -/
noncomputable def both' : Finset (Unit → ℝ) := {fun _ => 0, fun _ => 1}

lemma mem_both (s : ℕ × Bool) (a : Unit → Bool) : (setup H).φ s a ∈ both' := by
  change (fun _ : Unit => if s.1 = H ∧ a () = true then (1 : ℝ) else 0) ∈ both'
  unfold both'
  split_ifs <;> simp

lemma card_both : both'.card ≤ 2 := Finset.card_le_two

/-- A gap of the world `w`, zero where all plans tie. -/
noncomputable def slope (H : ℕ) (W : Unit → Unit → ℝ) : ℝ := ((H - 1 : ℕ) : ℝ) * (b0 / 2 * min |W () ()| 1)

lemma slope_gap (W : Unit → Unit → ℝ) (h : W () () ≠ 0) : slope H W = Clip.Push.gap H (W () ()) := by
  unfold slope Clip.Push.gap; rw [ite_eq_right h]

/-- The bonus here: one weight, so its reach is its variance `P`. -/
lemma lai_push {κ X : ℝ} (z : Bel Unit Unit ℕ) :
    lai both' 1 κ X (fun z => z.2) z (fun _ => 1) = 2 * Real.log (1 + min X (z.2 * z.1.1.1 () () / κ)) := by
  have h : reach both' 1 z (fun _ => 1) = z.1.1.1 () () := by
    rw [reach_eq one_pos z (by simp [both']) fun g hg => ?_]
    · simp [wide, mulVec, dotProduct]
    · simp only [both', Finset.mem_insert, Finset.mem_singleton] at hg
      rcases hg with rfl | rfl
      · simp [wide, mulVec, dotProduct]; exact mul_self_nonneg _
      · simp [wide, mulVec, dotProduct, pow_two]
  unfold lai; rw [h]

lemma slope_meas : Measurable (slope H) := by
  have m : Measurable fun W : Unit → Unit → ℝ => W () () := (measurable_pi_apply ()).comp (measurable_pi_apply ())
  exact (((continuous_abs.measurable.comp m).min measurable_const).const_mul _).const_mul _

lemma slope_le (W : Unit → Unit → ℝ) : slope H W ≤ ((H - 1 : ℕ) : ℝ) := by
  have b1 := b0_pos
  have b2 := b0_le
  have h : b0 / 2 * min |W () ()| 1 ≤ 1 := by
    have h1 := min_le_right |W () ()| 1
    have h2 : 0 ≤ min |W () ()| 1 := le_min (abs_nonneg _) zero_le_one
    nlinarith
  exact mul_le_of_le_one_right (Nat.cast_nonneg _) h

/-- The gap moves no faster than the prediction does. -/
lemma slope_steady (hH : 2 ≤ H) : Steady both' (setup H).v H ((H - 1 : ℕ) : ℝ) (slope H) := fun W W' b hb h => by
  have D0 : (0 : ℝ) ≤ ((H - 1 : ℕ) : ℝ) := Nat.cast_nonneg _
  have H2 : (2 : ℝ) ≤ H := by exact_mod_cast hH
  have h1 := h (fun _ => 1) (by simp [both'])
  have e : ∀ x : Unit → ℝ, (fun _ : Unit => (1 : ℝ)) ⬝ᵥ x = x () := fun x => by simp [dotProduct]
  simp only [setup, inv_one, one_mul, Fintype.sum_unique, e] at h1
  have h2 : |W' () () - W () ()| ≤ b := abs_le_of_sq_le_sq h1 hb
  have h3 : |W' () ()| ≤ |W () ()| + b := by
    have := abs_add_le (W () ()) (W' () () - W () ()); rw [add_sub_cancel] at this; linarith
  have h4 : min |W' () ()| 1 ≤ min |W () ()| 1 + b := by
    rcases min_choice |W () ()| 1 with e | e <;> rw [e]
    · exact (min_le_left _ _).trans h3
    · exact (min_le_right _ _).trans (by linarith)
  have b1 := b0_pos
  have b2 := b0_le
  have h5 : b0 / 2 * min |W' () ()| 1 ≤ b0 / 2 * min |W () ()| 1 + 1 / 2 * b := by nlinarith
  have h6 := mul_le_mul_of_nonneg_left h5 D0
  have h7 : 0 ≤ ((H - 1 : ℕ) : ℝ) * b := mul_nonneg D0 hb
  unfold slope
  nlinarith

/-- Small gaps are rare. -/
lemma slope_rare (hH : 2 ≤ H) (n : ℕ) (ε : ℝ) (hε : 0 < ε) (s : ℕ × Bool) :
    (drawn (setup H) (begin n) s).real {W | slope H W ≤ ε} ≤ 6 / ((H - 1 : ℕ) : ℝ) * ε := by
  have ed : drawn (setup H) (begin n) s = drawn (setup H) start s := rfl
  rw [ed]
  have D0 : (0 : ℝ) < ((H - 1 : ℕ) : ℝ) := Nat.cast_pos.2 (by omega)
  set D := ((H - 1 : ℕ) : ℝ) with hD
  have b1 := b0_pos
  have b3 := le_b0
  set e := 2 * ε / (D * b0) with he
  have e0 : 0 < e := by positivity
  have eε : 6 / D * ε = 3 * b0 * e := by rw [he]; field_simp; ring
  rcases le_or_gt 1 e with h1 | h1
  · refine measureReal_le_one.trans ?_
    rw [eε]; nlinarith
  · rw [eε, drawn_eq]
    set S : Set ℝ := Set.Icc (-e) e with hS
    have mS : MeasurableSet S := measurableSet_Icc
    have iF : Integrable fun u => S.indicator (fun _ => (1 : ℝ)) u * Belief.normal 0 1 u := by
      have := (Belief.normal_integral 0 one_pos).1.indicator mS
      refine this.congr (Filter.Eventually.of_forall fun u => ?_)
      by_cases h : u ∈ S <;> simp [h]
    obtain ⟨p1, p2⟩ := prior_mean (k := Unit) (H := H) one_pos () iF
    have sub : {W : Unit → Unit → ℝ | slope H W ≤ ε} ⊆ (fun W : Unit → Unit → ℝ => W () ()) ⁻¹' S := fun W hW => by
      have h : slope H W ≤ ε := hW
      have h2 : min |W () ()| 1 ≤ e := by
        rw [he, le_div_iff₀ (by positivity)]; unfold slope at h; rw [← hD] at h; linarith
      have : |W () ()| ≤ e := by
        rcases min_choice |W () ()| 1 with h | h <;> rw [h] at h2 <;> linarith
      exact abs_le.1 this
    refine (measureReal_mono sub).trans ?_
    have mc : Measurable fun W : Unit → Unit → ℝ => W () () := (measurable_pi_apply ()).comp (measurable_pi_apply ())
    have e1 : (drawn (Gate.world Unit H) (prior Unit one_pos) (H, false)).real ((fun W : Unit → Unit → ℝ => W () ()) ⁻¹' S) =
        ∫ W, S.indicator (fun _ => (1 : ℝ)) (W () ()) ∂(drawn (Gate.world Unit H) (prior Unit one_pos) (H, false)) := by
      rw [← integral_indicator_one (mc mS)]; rfl
    rw [e1, p2]
    have dens : ∀ u, Belief.normal 0 1 u ≤ b0 := fun u => by
      unfold Belief.normal b0
      rw [mul_one]
      refine mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 ?_)
      have : (0 : ℝ) ≤ 1⁻¹ * (u - 0) ^ 2 := by positivity
      linarith
    have iS : Integrable (S.indicator fun _ => b0) := (integrable_indicator_iff mS).2 (integrableOn_const (by simp [hS]))
    refine (integral_mono iF iS fun u => ?_).trans ?_
    · by_cases h : u ∈ S <;> simp [h, dens u]
    · rw [integral_indicator mS, setIntegral_const, hS, Real.volume_real_Icc_of_le (by linarith), smul_eq_mul]; nlinarith

/-- **All hypotheses hold together.** `H ≥ 2` steps per episode, `N` episodes, `J = log (1 + N H)`, the bonus `2 log (1 + steps left × P / κ)` with
`1 ≤ κ ≤ N H`, a rule that refreezes at any threshold `r ≥ 1 / 2`, any critic that solves its own equation. In the mean over a standard normal hidden weight
the rule loses at most `(H - 1) (5 J + 1176 J² (1 + log (1 + N)) + 3600 κ H (12 + 2 √(2 J)) (1 + J)²)` against whoever knows the world, and so earns within
that of any policy, the Bayes optimum included. -/
theorem lai_gate {κ r : ℝ} (hκ : 1 ≤ κ) (hr : 1 / 2 ≤ r) (hH : 2 ≤ H) {N : ℕ} (hN : 0 < N) (hκN : κ ≤ N * H) :
    let J := info H N
    let β := lai both' (setup H).v κ (N * H / κ) fun z : Bel Unit Unit ℕ => z.2
    let earns := fun (W : Unit → Unit → ℝ) (π : Policy (Unit → Bool) (ℝ × (Unit → ℝ))) =>
      (real (task Unit H) (Frozen.world (setup H) W)).ret (H, false) π Prod.fst 1 (N * H)
    let knows := fun W : Unit → Unit → ℝ => N * (((H - 1 : ℕ) : ℝ) * max (1 / 2) (chance (W () ()) 1))
    let μ := drawn (setup H) (begin (N * H)) (H, false)
    let most := ((H - 1 : ℕ) : ℝ) * (5 * J + 1176 * J ^ 2 * (1 + Real.log (1 + N)) + 3600 * κ * H * (12 + 2 * √(2 * J)) * (1 + J) ^ 2)
    (∃ c : Claims (task Unit H) (notebook (setup H) clock) (rounds hH), Raises (wager (setup H) β) c ∧
        (∀ z h s, exceed (wager (setup H) β) c z h s = 0) ∧ ∀ z, c.under z = 0) ∧
      ∀ c : Claims (task Unit H) (notebook (setup H) clock) (rounds hH), Raises (wager (setup H) β) c →
        (∀ z h s, exceed (wager (setup H) β) c z h s = 0) → (∀ z, c.under z = 0) →
        let rule := refreeze r c ((H, false), begin (N * H), begin (N * H), H)
        (∀ W π, earns W π ≤ knows W) ∧ ∫ W, (knows W - earns W rule) ∂μ ≤ most ∧ ∀ π, ∫ W, earns W π ∂μ - ∫ W, earns W rule ∂μ ≤ most := by
  intro J β earns knows μ most
  have C0 : (0 : ℝ) < ((H - 1 : ℕ) : ℝ) := Nat.cast_pos.2 (by omega)
  obtain ⟨J1, J2⟩ := info_ge hH hN
  have n1 : (1 : ℝ) ≤ N := Nat.one_le_cast.2 hN
  have H2 : (2 : ℝ) ≤ H := by exact_mod_cast hH
  have ln0 := Real.log_nonneg n1
  change 1 ≤ J at J1
  change _ ≤ J at J2
  have J0 : 0 < J := by linarith
  have H0 : 0 < H := by omega
  have κ0 : 0 < κ := by linarith
  have X1 : 1 ≤ N * H / κ := (one_le_div κ0).2 hκN
  have ml : Measurable fun z : Bel Unit Unit ℕ => z.2 := measurable_snd
  have ek : ∀ W, knows W = N * Frozen.best (task Unit H) (world (setup H) W) H (H, false) := fun W => by rw [best_eq hH]; rfl
  refine ⟨exact_aim _ (rounds hH) C0.le (fun _ => measurable_const) (wager_meas (lai_meas ml)), fun c hc hex hun => ?_⟩
  intro rule
  have l0 : ∀ W, lapse W (1 / 2) r (wager (setup H) β) c ((H, false), begin (N * H), begin (N * H), H) (N * H) = 0 := fun W => by
    have h0 : ∀ p, slip (1 / 2) (wager (setup H) β) c p = 0 := fun p => by unfold slip; simp [hex, hun]
    unfold lapse
    simp only [h0, integral_zero, Finset.sum_const_zero]
  have le : ∀ W π, earns W π ≤ knows W := fun W π => by rw [ek]; exact ret_le_episodes (T := world (setup H) W) (rounds hH) N π
  have ir : ∀ π, Integrable (fun W => earns W π) μ := fun π =>
    (mixed_ret (G := setup H) (τ := task Unit H) (fun _ _ _ => rfl) (begin (N * H)) (H, false) π (N * H)).1
  have ik : Integrable knows μ := by
    refine Integrable.of_bound (C := N * ((H - 1 : ℕ) : ℝ)) ?_ (Filter.Eventually.of_forall fun W => ?_)
    · exact (((measurable_const.max (chance_meas.comp ((measurable_pi_apply ()).comp (measurable_pi_apply ())))).const_mul _).const_mul _).aestronglyMeasurable
    · have h := chance_mem (W () ())
      have h1 : max (1 / 2) (chance (W () ()) 1) ≤ 1 := max_le (by norm_num) h.2
      have h2 : 0 ≤ max (1 / 2) (chance (W () ()) 1) := le_max_of_le_left (by norm_num)
      rw [Real.norm_of_nonneg (by positivity)]
      exact mul_le_mul_of_nonneg_left (mul_le_of_le_one_right C0.le h1) (Nat.cast_nonneg _)
  have mean : ∫ W, (knows W - earns W rule) ∂μ ≤ most := by
    have h := lai_loss (G := setup H) (E := rounds hH) (Q := clock) (d := slope H) (left := fun z => z.2) (L := 1) (J := J) (U := 1)
      (K := 6 / ((H - 1 : ℕ) : ℝ)) (ℓ := 1 / 2) mem_both κ0
      (by linarith) J0 C0 (by norm_num) hr H0 zero_le_one short c hc (begin (N * H)) hN (room_start N).le ml (fun _ _ _ _ => rfl) rfl
      (fun g hg => by
        simp only [both', Finset.mem_insert, Finset.mem_singleton] at hg
        rcases hg with rfl | rfl <;> simp [wide, begin, start, blank, prior, setup, dotProduct]) (by rw [mul_one]) (by positivity) (rare_one κ _)
      slope_meas (slope_steady hH) slope_le (fun W hW => by
        have w0 : W () () ≠ 0 := fun h => by unfold slope at hW; rw [h] at hW; simp at hW
        rw [slope_gap W w0]; exact gap_holds hH W) (by positivity) (fun ε hε => slope_rare hH _ ε hε _) (ik.sub (ir rule)) fun W => by
          have := l0 W
          change lapse W (1 / 2) r (wager (setup H) (lai both' (setup H).v κ (N * H / κ) fun z => z.2)) c _ _ = 0 at this
          rw [this]; simp only [Pi.sub_apply, ek]; exact le_of_eq (by ring)
    refine h.trans ?_
    unfold bound
    set D := ((H - 1 : ℕ) : ℝ)
    set Y := Real.log (1 + N * H / κ) with hY
    have Y1 : 1 / 2 ≤ Y := by
      have : Real.log 2 ≤ Y := Real.log_le_log two_pos (by linarith)
      have := Real.one_sub_inv_le_log_of_pos (x := 2) two_pos
      norm_num at this; linarith
    have Y2 : Y ≤ J := by
      refine Real.log_le_log (by positivity) ?_
      push_cast
      have : (N : ℝ) * H / κ ≤ N * H := div_le_self (by positivity) hκ
      linarith
    have sl := slack_half
    have s1 : 1 / 2 ≤ slack (1 / 2) := by
      have h := Real.add_one_le_exp (1 / 2 : ℝ)
      unfold slack; rw [le_div_iff₀ (by norm_num)]; nlinarith
    set A := 1088 * slack (1 / 2) * Y * J with hA
    have e1 : 6 / D * (272 / 3 * slack (1 / 2) * (2 * Y) * D ^ 2 * J) = D * A := by rw [hA]; field_simp; ring
    have A1 : 1 ≤ A := by
      have a1 : 1 / 4 ≤ slack (1 / 2) * Y := by nlinarith
      have a2 : 1 / 4 ≤ slack (1 / 2) * Y * J := by nlinarith
      rw [hA]; linarith
    have A2 : A ≤ 1176 * J ^ 2 := by
      have a1 : slack (1 / 2) * Y ≤ 1176 / 1088 * J := by nlinarith
      have a2 := mul_le_mul_of_nonneg_right a1 J0.le
      rw [hA]; nlinarith
    rw [e1]
    have e2 : N * D / (D * A) ≤ N := by
      rw [mul_comm (N : ℝ) D, mul_div_mul_left _ _ C0.ne']
      exact div_le_self (Nat.cast_nonneg _) A1
    have p2 : 0 ≤ N * D / (D * A) := by positivity
    have e3 : Real.log (1 + N * D / (D * A)) ≤ Real.log (1 + N) := Real.log_le_log (by positivity) (by linarith)
    have e4 : D * A * (1 + Real.log (1 + N * D / (D * A))) ≤ D * (1176 * J ^ 2 * (1 + Real.log (1 + N))) := by
      rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ C0.le
      exact mul_le_mul A2 (by linarith) (by have := Real.log_nonneg (show 1 ≤ 1 + N * D / (D * A) by linarith)
                                            linarith) (by positivity)
    have e5 : 7 / 3 * D * J / (1 / 2) ≤ D * (5 * J) := by have : 0 < D * J := by positivity
                                                          linarith
    have e6 : √((N : ℝ) / H) / (6 / D * D) ≤ N * H := by
      have : √((N : ℝ) / H) ≤ N := Real.sqrt_le_iff.2 ⟨by linarith, by rw [div_le_iff₀ (by linarith)]; nlinarith [sq_nonneg (N : ℝ)]⟩
      rw [div_mul_cancel₀ _ C0.ne']; nlinarith [Real.sqrt_nonneg ((N : ℝ) / H)]
    have p6 : 0 ≤ √((N : ℝ) / H) / (6 / D * D) := by positivity
    have e7 : 1 + Real.log (1 + √((N : ℝ) / H) / (6 / D * D)) ≤ 1 + J := by
      have : Real.log (1 + √((N : ℝ) / H) / (6 / D * D)) ≤ J := Real.log_le_log (by linarith) (by push_cast; linarith)
      linarith
    have e8 : 1 + Real.log N ≤ 1 + J := by have := Real.log_nonneg (show (1 : ℝ) ≤ 2 by norm_num); linarith
    have cb : (both'.card : ℝ) ≤ 2 := by exact_mod_cast card_both
    have e9 : 6 / D * (300 * (max 1 κ * (12 + 2 * √(2 * Y))) * both'.card * H * D ^ 2 * (1 + Real.log N)) * (1 + Real.log (1 + √((N : ℝ) / H) / (6 / D * D)))
        ≤ D * (3600 * κ * H * (12 + 2 * √(2 * J)) * (1 + J) ^ 2) := by
      have r1 : √(2 * Y) ≤ √(2 * J) := Real.sqrt_le_sqrt (by linarith)
      have r0 := Real.sqrt_nonneg (2 * Y)
      have l1 : 0 ≤ 1 + Real.log (1 + √((N : ℝ) / H) / (6 / D * D)) := by
        have := Real.log_nonneg (show 1 ≤ 1 + √((N : ℝ) / H) / (6 / D * D) by linarith)
        linarith
      rw [max_eq_right hκ]
      have c1 : (both'.card : ℝ) * (12 + 2 * √(2 * Y)) ≤ 2 * (12 + 2 * √(2 * J)) := mul_le_mul cb (by linarith) (by positivity) (by norm_num)
      have c2 : (1 + Real.log N) * (1 + Real.log (1 + √((N : ℝ) / H) / (6 / D * D))) ≤ (1 + J) * (1 + J) := mul_le_mul e8 e7 l1 (by linarith)
      have c3 := mul_le_mul c1 c2 (mul_nonneg (by linarith) l1) (by positivity)
      have c4 := mul_le_mul_of_nonneg_left c3 (show 0 ≤ 1800 * κ * H * D by positivity)
      refine le_trans (le_of_eq ?_) (c4.trans (le_of_eq ?_))
      · generalize Real.log (1 + √((N : ℝ) / H) / (6 / D * D)) = q
        field_simp; ring
      · ring
    have : most = D * (5 * J) + D * (1176 * J ^ 2 * (1 + Real.log (1 + N))) + D * (3600 * κ * H * (12 + 2 * √(2 * J)) * (1 + J) ^ 2) := by
      simp only [most]; ring
    rw [this]
    linarith
  refine ⟨le, mean, fun π => ?_⟩
  rw [← integral_sub (ir π) (ir rule)]
  exact (integral_mono ((ir π).sub (ir rule)) (ik.sub (ir rule)) fun W => sub_le_sub_right (le W π) _).trans mean

end Push

section Axioms

#print axioms seek_funds
#print axioms mean_dues
#print axioms prior_loss
#print axioms rare_any
#print axioms rare_one
#print axioms reach_hot
#print axioms margin_steady
#print axioms core_gap
#print axioms lai_loss
#print axioms lai_bayes
#print axioms Push.lai_gate

end Axioms

end Bamdp.Lai
