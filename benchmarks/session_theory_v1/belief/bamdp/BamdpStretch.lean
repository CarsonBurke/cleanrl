import BamdpDelayedConstant

/-!
# One line, by stretches: the objective picks the strays

The rule of `BamdpOneLine` for one unbroken life, in the bodies of `BamdpDelayedConstant`: known moves, pay with normal chance `Y`, a normal prior, the exact filter. At the start of the `T`-th stretch the agent takes the mean for `v` and picks the list of the next `J T` strays from the settled rule that has the least (`score`)

      Σ what they lack by the mean  +  (acts done by the end of the stretch) / 2 · tr (E C after it),

kicks in the mean; acts it out, and picks anew. No coin, no hold, no wave, no price of straying set by hand. Stretches have `(log₂ (T + 2))²` acts, rounded down in the log (`lengths`), whatever the body.

**In short.** In every body that is settled and charges each place this one agent falls short of the settled rule told `v` by at most `(1 + ε) factor` times what any other agent does on any record, and a number (`near_every`, in real pay). `m` counts the paid directions no kick ever reaches, `g` is any price at which there is a store (`Stores`; at least 1 where a direction is missed, `one_le` in `review/untilwrong/UntilWrongDelayedConstant.lean`). It isn't told `N`, `m`, `g`, `ε`, or how long to hold.

      m = 0     factor 1                    both lose `log N`, with the same number before it
      m = 1     factor 32 g^(1/4)           both lose the order `N^(1/4)`
      m ≥ 2     factor 4 √g m / (m - 1)     both lose the order `√N`

**`g` stays, so what was asked for is shown for `m = 0` only.** For place and speed `g = 1`: any factor above 8 on two lines without kicks (`cart_line`; holds by hand had 12). But for `flip`, `√g = 2 S - 1`, and there this file shows no more than was shown for holds. Drawn, the line does there as well as the swings, so I take the fault to be the proof's: the list is only ever held against held strays.

**1. The upper side** (`line_loses`)
* `score` is linear in what isn't known, so the least of it is no more than its mean over any lists by lot: one list held against all patterns at once. Used here for held strays with random signs alone (`held_lists`).
* `line_ledger`: loss against acts done times what isn't known. The telescope of `BamdpOneLine`, with places that are far off as a second stock (`strays_fade`).
* `rough`, `fine`: starts of a stretch are rough (much unknown, or far off) or fine. Rough ones cost a number in all. On fine ones a held stray tells within any share what it would at rest, as `J T` grows and yet is a small share of the life (`Slowly`; `slowly_some`).
* `line_root`: `2 (1 + ε) m Y √N` and a number, `m ≥ 1`. `line_lone`, `line_none`: what it loses with one direction missed, and with none.

**2. The floor** (`floor_kicked`)
* For any agent and record, kicks and the best place telling too. What a place tells splits in what strays brought there, paid for by the store, and what would have come anyway.
* `floor_none`: `(1 - ε) (Y²/2) (mean of the dark) log N`. `floor_lone`: `Y²/2` times the mean of the gloom at the light `4 √g Y/√N`. Gloom is `1/(b + dusk)`: `dusk` is how much the settled rule by itself tells of the missed direction, nothing where the best place has none of it. Such worlds are rare, and they give the `N^(1/4)`.

**3. Both**
* `near_two`, `near_lone`, `near_none`, in loss; `to_pay` carries each to real pay. For `m = 1` the two lights differ by `4 √g`; worlds near the dark one look alike at each scale (`Lone.scale`), so that costs the root of it.
* `near_reached`: where kicks reach each paid direction, at once or later, no agent is better but for any share `ε` and a number. **That is no praise of the strays**: by hand, the settled rule on the mean alone does as well there. It says the line doesn't stray too much.

**Drawn** (`flip`, two lines, 192 worlds, `Y = 1`, spread 1; loss at `1e4 / 1e5 / 1e6` acts, one error at the end in brackets; `flip_draws.py`, jobs 47968 and 47969):

      agent                                     S = 2                  S = 5                 S = 10                S = 20
      line, the T-th stretch of T acts          73 / 206 / 588 (25)    31 / 91 / 250 (11)    15 / 49 / 142 (4)     6.5 / 24 / 78 (3)
      line, stretches of 8 acts                 71 / 193 / 558 (23)    35 / 107 / 299 (14)   19 / 67 / 203 (9)     7.2 / 36 / 125 (6)
      swings, not told N                        76 / 203 / 568 (17)    35 / 97 / 280 (6)     21 / 55 / 155 (4)     15 / 31 / 80 (2)
      coin, each act (47961)                    116 / 322 / 934 (35)   76 / 244 / 712 (19)   37 / 166 / 535 (13)   13 / 85 / 375 (10)
      coin, held 3 (47961)                      157 / 426 / 1170 (37)  111 / 379 / 1037 (28) 47 / 242 / 849 (20)   13 / 106 / 575 (17)

The line does as well as swings set by hand, or better. Lists by L-BFGS from noise, 60 steps, one start, so perhaps not the least. Those stretches aren't `lengths`. 47969 also gives again, digit for digit, rows of job 47961, whose program was gone.

## Limits
* **Not shown: a factor free of `g`, nor that what a list of `J` acts tells for its price goes to the least `g` with a store.** By hand only: one `g` for all lines is the wrong measure where lines differ, for a line that tells dearly need not be asked. The right one is the most of `Σ gᵢ · Xᵢ` over questions `X` that no strays tell more of than their price. With it on both sides I get about 4, without `g` or `m/(m - 1)`, for bodies no kick reaches. Don't build on that.
* The number beside the factor isn't worked out. It hangs on the body, prior, start and `ε`, not on `N` or the other agent. With slow bodies it is large as proved, as it holds all the early life till `lengths` is long beside the body's memory. So the theorems are about late life; early life is drawn, for `flip` alone.
* The agent knows the moves, the settled rule, `Y`, `E`, and the law of the kicks (`score` is a mean over them). It carries on by the settled rule and the exact filter.
* A list within `1 / (T + 1)²` of the least is picked, as a measurable choice (`Picks`, `picks_some`). How to find it, and what that costs, isn't treated: the score isn't convex in the list.
* In the mean over the prior the agents hold, normal chance in the pay. Finitely many kicks. Real pay needs a roof on the pay (`Roofed`); `Q > 0`, `R ≥ 0`, `Z ≥ 0` is enough (`roofed_all`).
* `m ≥ 2`: `near_two` takes the `g` of the missed directions alone, which may be smaller; `near_every` takes that of all.

New against the older files: the agent and its upper side; the results for `m = 0` and `m = 1` with delayed acts and other agents in full; the scaling of `Lone.scale`. From `BamdpDelayedConstant`: `Stores`, `Missed`, the way of `floor_slow`, `real_most`, `real_least`. Only telescoping: `line_ledger`, `to_pay`. From memory, not looked up: that the mean alone loses a log where acts are excited anyway (Lai and Robbins 1979, 1982; Lai and Wei), the knowledge gradient (Frazier, Powell), available storage and bounded real (Willems 1972). I don't know of the factors elsewhere, and didn't search.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory Filter
open scoped ENNReal Topology
namespace Bamdp
namespace Stretch
open NearBestMoves OnePrice LinearBody FullBelief FullBeliefAny Gaussian Body Delayed DelayedConstant

/-! ### Lots over a stretch, and its path -/

section Lots
variable {O : Type*} [Fintype O] [Nonempty O]

/-- One more kick before the others. -/
def before (o : O) (ω : ℕ → O) : ℕ → O
  | 0 => o
  | t + 1 => ω t

/-- The mean over the first `n` kicks. -/
noncomputable def lots : ℕ → ((ℕ → O) → ℝ) → ℝ
  | 0, f => f fun _ => Classical.arbitrary O
  | n + 1, f => lot fun o => lots n fun ω => f (before o ω)

lemma lots_const (n) (a : ℝ) : lots n (fun _ : ℕ → O => a) = a := by
  induction n with
  | zero => rfl
  | succ n ih => rw [lots]; simp only [ih]; exact lot_const a
lemma lots_add (n) : ∀ f g : (ℕ → O) → ℝ, lots n (fun ω => f ω + g ω) = lots n f + lots n g := by
  induction n with
  | zero => exact fun _ _ => rfl
  | succ n ih => intro f g; simp only [lots]; rw [← lot_add]; congr 1; funext o; exact ih _ _
lemma lots_mul (n) (a : ℝ) : ∀ f : (ℕ → O) → ℝ, lots n (fun ω => a * f ω) = a * lots n f := by
  induction n with
  | zero => exact fun _ => rfl
  | succ n ih => intro f; simp only [lots]; rw [← lot_mul]; congr 1; funext o; exact ih _
lemma lots_le (n) : ∀ {f g : (ℕ → O) → ℝ}, (∀ ω, f ω ≤ g ω) → lots n f ≤ lots n g := by
  induction n with
  | zero => exact fun h => h _
  | succ n ih => intro f g h; exact lot_le fun o => ih fun ω => h _
lemma lots_nn (n) {f : (ℕ → O) → ℝ} (h : ∀ ω, 0 ≤ f ω) : 0 ≤ lots n f := by
  have := lots_le n h; rwa [lots_const] at this
lemma lots_sum (n) {ι : Type*} (s : Finset ι) (f : ι → (ℕ → O) → ℝ) : lots n (fun ω => ∑ i ∈ s, f i ω) = ∑ i ∈ s, lots n (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp only [sum_empty]; exact lots_const n 0
  | insert a s ha ih => simp only [sum_insert ha]; rw [lots_add, ih]
end Lots

section Path
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable (D : Slow s u k O)

/-- The place after `t` acts of a stretch by the settled rule for `q`, with strays `e` and kicks `ω`. -/
noncomputable def walk (q : k → ℝ) (e : ℕ → u → ℝ) (x : s → ℝ) (ω : ℕ → O) : ℕ → s → ℝ
  | 0 => x
  | t + 1 => come D (walk q e x ω t) (D.act q (walk q e x ω t) + e t) (ω t)

/-- What isn't known then. -/
noncomputable def kn (q : k → ℝ) (e : ℕ → u → ℝ) (x : s → ℝ) (ω : ℕ → O) (C : Matrix k k ℝ) : ℕ → Matrix k k ℝ
  | 0 => C
  | t + 1 => Belief.stepP (D.Y ^ 2) (D.H *ᵥ walk D q e x ω (t + 1)) (kn q e x ω C t)

/-- Where strays alone lead from rest. -/
noncomputable def str (e : ℕ → u → ℝ) : ℕ → s → ℝ
  | 0 => 0
  | t + 1 => drive D (str e t) (e t)

variable {D}

lemma walk_before (q : k → ℝ) (e x) (o : O) (ω) (t) : walk D q e x (before o ω) (t + 1) = walk D q (fun j => e (j + 1)) (come D x (D.act q x + e 0) o) ω t := by
  induction t with
  | zero => rfl
  | succ t ih => rw [walk, ih]; rfl

lemma kn_before (q : k → ℝ) (e x) (o : O) (ω) (C t) : kn D q e x (before o ω) C (t + 1) = kn D q (fun j => e (j + 1)) (come D x (D.act q x + e 0) o) ω (Belief.stepP (D.Y ^ 2) (D.H *ᵥ come D x (D.act q x + e 0) o) C) t := by
  induction t with
  | zero => rfl
  | succ t ih => rw [kn, ih, walk_before]; rfl

lemma kn_pos (q : k → ℝ) (e x ω) {C : Matrix k k ℝ} (hC : C.PosDef) (t) : (kn D q e x ω C t).PosDef := by
  induction t with
  | zero => exact hC
  | succ t ih => exact Belief.stepP_posDef (by have := D.hY; positivity) ih

lemma come_off (q : k → ℝ) (x : s → ℝ) (e : u → ℝ) (o : O) : come D x (D.act q x + e) o - D.rest q = drive D (x - D.rest q) e + D.κ o := by
  have h := come_rest (D := D) x q (D.act q x + e) o (x - D.rest q)
  rw [add_sub_cancel_left, sub_self, mulVec_zero, zero_add] at h
  rw [← h]; abel

lemma drive_add (y z : s → ℝ) (e f : u → ℝ) : drive D (y + z) (e + f) = drive D y e + drive D z f := by simp only [drive, mulVec_add]; abel

/-- **A quadratic form of the place in the mean over the kicks**: the place unkicked, and each kick carried on. -/
lemma lots_form {N : Matrix s s ℝ} (hN : Nᵀ = N) (q : k → ℝ) (c : s → ℝ) (n) : ∀ (e : ℕ → u → ℝ) (x : s → ℝ) (t : ℕ), t ≤ n →
    lots n (fun ω : ℕ → O => (walk D q e x ω t - D.rest q + c) ⬝ᵥ N *ᵥ (walk D q e x ω t - D.rest q + c)) =
      (D.L ^ t *ᵥ (x - D.rest q) + str D e t + c) ⬝ᵥ N *ᵥ (D.L ^ t *ᵥ (x - D.rest q) + str D e t + c) + ∑ j ∈ range t, lot fun o => (D.L ^ j *ᵥ D.κ o) ⬝ᵥ N *ᵥ (D.L ^ j *ᵥ D.κ o) := by
  have shift : ∀ (e : ℕ → u → ℝ) t, str D e (t + 1) = D.L ^ t *ᵥ (D.B *ᵥ e 0) + str D (fun j => e (j + 1)) t := by
    intro e t
    induction t with
    | zero => simp [str, drive]
    | succ t ih =>
      rw [str, ih, str, drive, drive, mulVec_add, mulVec_mulVec _ D.L, ← pow_succ']; abel
  induction n with
  | zero =>
    intro e x t ht
    obtain rfl : t = 0 := by omega
    simp [lots, walk, str]
  | succ n ih =>
    intro e x t ht
    rcases t with _ | t
    · simp only [walk, lots_const, range_zero, sum_empty, add_zero, str, pow_zero, one_mulVec]
    have e1 : ∀ o, come D x (D.act q x + e 0) o - D.rest q = (D.L *ᵥ (x - D.rest q) + D.B *ᵥ e 0) + D.κ o := fun o => come_off q x (e 0) o
    simp only [lots, walk_before]
    have e2 : ∀ o, lots n (fun ω : ℕ → O => (walk D q (fun j => e (j + 1)) (come D x (D.act q x + e 0) o) ω t - D.rest q + c) ⬝ᵥ N *ᵥ (walk D q (fun j => e (j + 1)) (come D x (D.act q x + e 0) o) ω t - D.rest q + c)) =
        ((D.L ^ (t + 1) *ᵥ (x - D.rest q) + str D e (t + 1) + c) + D.L ^ t *ᵥ D.κ o) ⬝ᵥ N *ᵥ ((D.L ^ (t + 1) *ᵥ (x - D.rest q) + str D e (t + 1) + c) + D.L ^ t *ᵥ D.κ o) + ∑ j ∈ range t, lot fun o => (D.L ^ j *ᵥ D.κ o) ⬝ᵥ N *ᵥ (D.L ^ j *ᵥ D.κ o) := fun o => by
      rw [ih _ _ t (by omega), e1, shift]
      have : D.L ^ t *ᵥ (D.L *ᵥ (x - D.rest q) + D.B *ᵥ e 0 + D.κ o) + str D (fun j => e (j + 1)) t + c = D.L ^ (t + 1) *ᵥ (x - D.rest q) + (D.L ^ t *ᵥ (D.B *ᵥ e 0) + str D (fun j => e (j + 1)) t) + c + D.L ^ t *ᵥ D.κ o := by
        rw [mulVec_add, mulVec_add, mulVec_mulVec _ (D.L ^ t), ← pow_succ]; abel
      rw [this]
    simp only [e2]
    generalize D.L ^ (t + 1) *ᵥ (x - D.rest q) + str D e (t + 1) + c = a
    have e3 : ∀ o, (a + D.L ^ t *ᵥ D.κ o) ⬝ᵥ N *ᵥ (a + D.L ^ t *ᵥ D.κ o) = a ⬝ᵥ N *ᵥ a + 2 * ((N *ᵥ a) ⬝ᵥ (D.L ^ t *ᵥ D.κ o)) + (D.L ^ t *ᵥ D.κ o) ⬝ᵥ N *ᵥ (D.L ^ t *ᵥ D.κ o) := fun o => by
      rw [mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, Moves.swap hN a (D.L ^ t *ᵥ D.κ o), dotProduct_comm (N *ᵥ a)]; ring
    have z : (lot fun o => (N *ᵥ a) ⬝ᵥ (D.L ^ t *ᵥ D.κ o)) = 0 := by
      rw [lot, ← mul_sum, ← dotProduct_sum, ← mulVec_sum, D.even]; simp
    simp only [e3]
    rw [lot_add, lot_const, lot_add, lot_add, lot_const, lot_mul, z, sum_range_succ]; ring

/-- A stray held from the first act. -/
lemma str_held (f : k → ℝ) (t : ℕ) : str D (fun _ => D.G *ᵥ f) t = D.rest f - D.L ^ t *ᵥ D.rest f := by
  induction t with
  | zero => simp [str]
  | succ t ih =>
    rw [str, ih, drive, mulVec_sub, pow_succ', ← mulVec_mulVec]
    nth_rw 3 [← D.rest_stays f]; abel
lemma str_mul (a : ℝ) (e : ℕ → u → ℝ) (t : ℕ) : str D (fun j => a • e j) t = a • str D e t := by
  induction t with
  | zero => simp [str]
  | succ t ih => rw [str, ih, str, drive, drive, smul_add, mulVec_smul, mulVec_smul]

/-- What a place `y` tells, where `C` isn't known: by how much it can bring down the wait. -/
noncomputable def tl (D : Slow s u k O) (C : Matrix k k ℝ) (y : k → ℝ) : ℝ := (C *ᵥ y) ⬝ᵥ D.E *ᵥ (C *ᵥ y)

lemma tl_nn (C : Matrix k k ℝ) (y) : 0 ≤ tl D C y := form_nonneg D.E_pos _

lemma sum_form {n : Type*} [Fintype n] [DecidableEq n] {C : Matrix n n ℝ} (hC : C.PosDef) (T : ℕ) (c : ℕ → ℝ) (z : ℕ → n → ℝ) :
    (∑ t ∈ range T, c t • z t) ⬝ᵥ C *ᵥ (∑ t ∈ range T, c t • z t) ≤ (∑ t ∈ range T, c t ^ 2) * ∑ t ∈ range T, z t ⬝ᵥ C *ᵥ z t := by
  obtain ⟨G, _, hG⟩ := Belief.exists_factor hC
  have e : ∀ y, y ⬝ᵥ C *ᵥ y = ∑ i, (G i ⬝ᵥ y) ^ 2 := fun y => by rw [hG, root_form]
  simp only [e]
  rw [sum_comm, mul_sum]
  refine sum_le_sum fun i _ => ?_
  rw [dotProduct_sum]; simp only [dotProduct_smul, smul_eq_mul]
  exact sum_mul_sq_le_sq_mul_sq _ _ _

lemma kn_least (q : k → ℝ) (e x ω) {C : Matrix k k ℝ} (hC : C.PosDef) (r : ℕ → ℝ) (n) : ∀ y, y ⬝ᵥ kn D q e x ω C n *ᵥ y ≤
    (y - ∑ t ∈ range n, r t • D.H *ᵥ walk D q e x ω (t + 1)) ⬝ᵥ C *ᵥ (y - ∑ t ∈ range n, r t • D.H *ᵥ walk D q e x ω (t + 1)) + D.Y ^ 2 * ∑ t ∈ range n, r t ^ 2 := by
  induction n with
  | zero => intro y; simp [kn]
  | succ n ih =>
    intro y
    have h1 := step_least (v := D.Y ^ 2) (by have := D.hY; positivity) (kn_pos (D := D) q e x ω hC n) (D.H *ᵥ walk D q e x ω (n + 1)) y (r n)
    have h2 := ih (y - r n • D.H *ᵥ walk D q e x ω (n + 1))
    rw [sum_range_succ, sum_range_succ, ← sub_sub, sub_right_comm, kn]
    linarith

variable {g : k → k → ℝ}

lemma row_form (hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) (y : k → ℝ) : ∑ i, (y ⬝ᵥ g i) ^ 2 = y ⬝ᵥ D.E *ᵥ y := by
  have h := hg (vecMulVec y y)
  rw [mul_vecMulVec, trace_vecMulVec, dotProduct_comm] at h
  rw [h]
  refine sum_congr rfl fun i _ => ?_
  rw [vecMulVec_mulVec, dotProduct_smul]; simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  rw [dotProduct_comm (g i) y]; ring

lemma tl_rows (hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) {C : Matrix k k ℝ} (hC : C.PosDef) (y : k → ℝ) : tl D C y = ∑ i, (y ⬝ᵥ C *ᵥ g i) ^ 2 := by
  rw [tl, ← row_form hg]
  exact sum_congr rfl fun i _ => by rw [dotProduct_comm (C *ᵥ y), symm_form hC y]

/-- **What a stretch tells at the least**: what each of its places tells, seen through the chance in the pay and all else it hears of. -/
theorem told_least (q : k → ℝ) (e x ω) {C : Matrix k k ℝ} (hC : C.PosDef) (n) {S : ℝ} (hS : ∑ t ∈ range n, (D.H *ᵥ walk D q e x ω (t + 1)) ⬝ᵥ C *ᵥ (D.H *ᵥ walk D q e x ω (t + 1)) ≤ S) :
    (D.E * kn D q e x ω C n).trace ≤ (D.E * C).trace - (∑ t ∈ range n, tl D C (D.H *ᵥ walk D q e x ω (t + 1))) / (D.Y ^ 2 + S) := by
  obtain ⟨g, hg⟩ := D.eye.rows
  have hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := fun C => by rw [← hg, eye_E]
  set z : ℕ → k → ℝ := fun t => D.H *ᵥ walk D q e x ω (t + 1) with hz
  have hY := D.hY
  have S0 : 0 ≤ S := (sum_nonneg fun t _ => form_nonneg hC _).trans hS
  set a := (D.Y ^ 2 + S)⁻¹ with ha
  have a0 : 0 < a := by positivity
  simp only [tl_rows hg hC]
  rw [hg, hg, sum_comm, sum_div, ← sum_sub_distrib]
  refine sum_le_sum fun i _ => ?_
  set c : ℕ → ℝ := fun t => z t ⬝ᵥ C *ᵥ g i with hc
  have h1 := kn_least (D := D) q e x ω hC (fun t => a * c t) n (g i)
  have h2 : ∑ t ∈ range n, (a * c t) • D.H *ᵥ walk D q e x ω (t + 1) = a • ∑ t ∈ range n, c t • z t := by rw [smul_sum]; exact sum_congr rfl fun t _ => by rw [smul_smul]
  have h3 := sum_form hC n c z
  have h4 : (∑ t ∈ range n, c t • z t) ⬝ᵥ C *ᵥ g i = ∑ t ∈ range n, c t ^ 2 := by
    rw [sum_dotProduct]; exact sum_congr rfl fun t _ => by rw [smul_dotProduct, smul_eq_mul, sq]
  have h5 : ∑ t ∈ range n, (a * c t) ^ 2 = a ^ 2 * ∑ t ∈ range n, c t ^ 2 := by rw [mul_sum]; exact sum_congr rfl fun _ _ => mul_pow _ _ _
  rw [h2, h5] at h1
  generalize (∑ t ∈ range n, c t • z t) = w at h1 h3 h4
  have c0 : 0 ≤ ∑ t ∈ range n, c t ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  set c2 := ∑ t ∈ range n, c t ^ 2 with hc2
  rw [mulVec_sub, mulVec_smul, sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, symm_form hC w (g i), h4] at h1
  simp only [smul_eq_mul] at h1
  have h6 : w ⬝ᵥ C *ᵥ w ≤ c2 * S := h3.trans (mul_le_mul_of_nonneg_left hS c0)
  have h7 := mul_le_mul_of_nonneg_left h6 (sq_nonneg a)
  have h8 : a * (D.Y ^ 2 + S) = 1 := by rw [ha]; field_simp
  have h9 : a ^ 2 * (c2 * S) + D.Y ^ 2 * (a ^ 2 * c2) = a * c2 := by linear_combination a * c2 * h8
  rw [div_eq_inv_mul, ← ha]; change _ ≤ _ - a * c2
  nlinarith

/-- A place tells no more than what isn't known of it, times the wait. -/
lemma tl_le {C : Matrix k k ℝ} (hC : C.PosDef) (y : k → ℝ) : tl D C y ≤ (D.E * C).trace * (y ⬝ᵥ C *ᵥ y) := by
  obtain ⟨g, hg⟩ := D.eye.rows
  have hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := fun C => by rw [← hg, eye_E]
  rw [tl_rows hg hC, hg, sum_mul]
  exact sum_le_sum fun i _ => (form_sq_le hC _ _).trans (le_of_eq (mul_comm _ _))

/-- What isn't known of a place, by the wait. -/
lemma form_wait {C : Matrix k k ℝ} (hC : C.PosDef) (y : k → ℝ) : y ⬝ᵥ C *ᵥ y ≤ (D.E * C).trace * (y ⬝ᵥ D.E⁻¹ *ᵥ y) := by
  obtain ⟨g, hg⟩ := D.eye.rows
  have hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := fun C => by rw [← hg, eye_E]
  -- `y = Σ (y' · g i) g i` for `y' = E⁻¹ y`
  set y' := D.E⁻¹ *ᵥ y with hy'
  have e1 : D.E *ᵥ y' = y := by rw [hy', mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec]
  have e2 : y ⬝ᵥ y' = ∑ i, (y' ⬝ᵥ g i) ^ 2 := by rw [row_form hg, e1, dotProduct_comm]
  have e3 : ∀ x, y ⬝ᵥ x = ∑ i, (y' ⬝ᵥ g i) * (x ⬝ᵥ g i) := fun x => by
    have p : ∀ v, ∑ i, (v ⬝ᵥ g i) ^ 2 = v ⬝ᵥ D.E *ᵥ v := row_form hg
    have h1 := p (y' + x); have h2 := p y'; have h3 := p x
    have h4 : ∑ i, ((y' + x) ⬝ᵥ g i) ^ 2 = ∑ i, (y' ⬝ᵥ g i) ^ 2 + 2 * ∑ i, (y' ⬝ᵥ g i) * (x ⬝ᵥ g i) + ∑ i, (x ⬝ᵥ g i) ^ 2 := by
      rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by rw [add_dotProduct]; ring
    rw [h4, h2, h3, mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, symm_form D.E_pos x y', e1, dotProduct_comm x y] at h1
    linarith
  have p0 := form_nonneg hC y
  have h1 : (y ⬝ᵥ C *ᵥ y) ^ 2 ≤ (y ⬝ᵥ y') * tl D C y := by
    rw [e2, tl_rows hg hC, e3 (C *ᵥ y)]
    refine (sum_mul_sq_le_sq_mul_sq _ _ _).trans (le_of_eq ?_)
    congr 1; exact sum_congr rfl fun i _ => by rw [dotProduct_comm (C *ᵥ y), symm_form hC y]
  have y0 : 0 ≤ y ⬝ᵥ y' := form_nonneg D.E_pos.inv y
  have h2 := mul_le_mul_of_nonneg_left (tl_le (D := D) hC y) y0
  rcases p0.eq_or_lt with h | h
  · rw [← h, hg]; exact mul_nonneg (sum_nonneg fun i _ => form_nonneg hC _) y0
  · have : (y ⬝ᵥ C *ᵥ y) * (y ⬝ᵥ C *ᵥ y) ≤ ((D.E * C).trace * (y ⬝ᵥ y')) * (y ⬝ᵥ C *ᵥ y) := by linarith [sq (y ⬝ᵥ C *ᵥ y)]
    exact le_of_mul_le_mul_right this h

lemma wait_nn {C : Matrix k k ℝ} (hC : C.PosDef) : 0 ≤ (D.E * C).trace := by
  obtain ⟨g, hg⟩ := D.eye.rows
  rw [← eye_E, hg]; exact sum_nonneg fun i _ => form_nonneg hC _
end Path

/-! ### A life in stretches -/

section Life
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable (D : Slow s u k O)

/-- How likely the pay `y` is held to be at the place `z`. -/
noncomputable def pred (h : St k) (z : k → ℝ) (y : ℝ) : ℝ≥0∞ := ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y)

/-- What `V` is worth in the mean after `n` acts more of a stretch. -/
noncomputable def after (V : St k → (s → ℝ) → ℝ≥0∞) (q : k → ℝ) : ℕ → (ℕ → u → ℝ) → St k → (s → ℝ) → ℝ≥0∞
  | 0, _, h, x => V h x
  | n + 1, e, h, x => mid fun o => ∫⁻ y, pred D h (D.H *ᵥ come D x (D.act q x + e 0) o) y *
      after V q n (fun j => e (j + 1)) (D.eye.nx h (D.H *ᵥ come D x (D.act q x + e 0) o) y) (come D x (D.act q x + e 0) o)

/-- What an act lacks that takes `q` for `v` and strays by `ε`. -/
noncomputable def short (q : k → ℝ) (ε : u → ℝ) (w : k → ℝ) : ℝ := (D.G *ᵥ (q - w) + ε) ⬝ᵥ D.M *ᵥ (D.G *ᵥ (q - w) + ε) / 2

variable {D}

lemma short_eq (q : k → ℝ) (ε : u → ℝ) (w) (x : s → ℝ) : D.lacks w x (D.act q x + ε) = short D q ε w := by
  have : D.act q x + ε - D.act w x = D.G *ᵥ (q - w) + ε := by simp only [Slow.act, mulVec_sub]; abel
  rw [Slow.lacks, this, short]

lemma short_nn (q : k → ℝ) (ε : u → ℝ) (w) : 0 ≤ short D q ε w := div_nonneg (form_nonneg D.hM _) zero_le_two
lemma short_meas' (q : k → ℝ) (ε : u → ℝ) : Measurable fun w => ENNReal.ofReal (short D q ε w) := by
  have h1 : Measurable fun w : k → ℝ => D.G *ᵥ (q - w) + ε := (meas_mulVec measurable_const (measurable_id.const_sub q)).add_const _
  exact ((meas_dot h1 (meas_mulVec measurable_const h1)).div_const 2).ennreal_ofReal

lemma pred_meas (h : St k) (z) : Measurable (pred D h z) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
lemma pred_one (h : St k) (z) : ∫⁻ y, pred D h z y = 1 := by
  have := stays (D := D.eye) (R := fun _ => 1) measurable_const h z
  simp only [mul_one, bel_one] at this; exact this
lemma pred_stays {F : (k → ℝ) → ℝ≥0∞} (hF : Measurable F) (h z) : ∫⁻ y, pred D h z y * ∫⁻ w, bel (D.eye.nx h z y) w * F w = ∫⁻ w, bel h w * F w := stays (D := D.eye) hF h z

lemma bel_along {F : (k → ℝ) → ℝ≥0∞} (hF : Measurable F) (h : St k) (z) : Measurable fun y => ∫⁻ w, bel (D.eye.nx h z y) w * F w := by
  refine Measurable.lintegral_prod_right' (f := fun q : ℝ × (k → ℝ) => bel (D.eye.nx h z q.1) q.2 * F q.2) ?_
  have hs : ∀ y, spr (D.eye.nx h z y) = Belief.stepP (D.Y ^ 2) z (spr h) := fun y => D.eye.nx_spr h z y
  refine Measurable.mul ?_ (hF.comp measurable_snd)
  have hm : Measurable fun q : ℝ × (k → ℝ) => q.2 - (D.eye.nx h z q.1).1 := measurable_snd.sub ((Body.nx_along (D := D.eye) h z).fst.comp measurable_fst)
  simp only [bel, hs]
  unfold Belief.normalVec Belief.energy
  exact (((meas_dot hm (meas_mulVec measurable_const hm)).neg.div_const 2).exp.const_mul _).ennreal_ofReal

lemma tower_meas {F : (k → ℝ) → ℝ≥0∞} (hF : Measurable F) (h : St k) (z) : Measurable fun y => pred D h z y * ∫⁻ w, bel (D.eye.nx h z y) w * F w := (pred_meas h z).mul (bel_along hF h z)

lemma after_mono {V V' : St k → (s → ℝ) → ℝ≥0∞} (hV : ∀ h x, V h x ≤ V' h x) (q : k → ℝ) (n) : ∀ e h x, after D V q n e h x ≤ after D V' q n e h x := by
  induction n with
  | zero => exact fun _ h x => hV h x
  | succ n ih => exact fun e h x => mid_mono fun o => lintegral_mono fun y => mul_le_mul_right (ih _ _ _) _

/-- What is said of the world by what is believed stays, whatever is done. -/
lemma after_told {V : St k → (s → ℝ) → ℝ≥0∞} {F : (k → ℝ) → ℝ≥0∞} (hF : Measurable F) (q : k → ℝ) (n) : ∀ e h x, after D (fun h x => V h x + ∫⁻ w, bel h w * F w) q n e h x = after D V q n e h x + ∫⁻ w, bel h w * F w := by
  induction n with
  | zero => exact fun _ _ _ => rfl
  | succ n ih =>
    intro e h x
    simp only [after, ih, mul_add]
    rw [← mid_const (O := O) (∫⁻ w, bel h w * F w), ← mid_add]
    congr 1; funext o
    rw [lintegral_add_right _ (tower_meas hF h _), pred_stays hF]

/-- What hangs on the place and on what isn't known, not on the pay seen, is a mean over the kicks. -/
lemma after_lots {f : Matrix k k ℝ → (s → ℝ) → ℝ} (f0 : ∀ C x, 0 ≤ f C x) (q : k → ℝ) (n) : ∀ e h x, after D (fun h x => ENNReal.ofReal (f (spr h) x)) q n e h x = ENNReal.ofReal (lots n fun ω => f (kn D q e x ω (spr h) n) (walk D q e x ω n)) := by
  induction n with
  | zero => exact fun _ _ _ => rfl
  | succ n ih =>
    intro e h x
    simp only [after, ih, lots, walk_before, kn_before]
    rw [← mid_lot fun o => lots_nn n fun ω => f0 _ _]
    congr 1; funext o
    have hs : ∀ y, spr (D.eye.nx h (D.H *ᵥ come D x (D.act q x + e 0) o) y) = Belief.stepP (D.Y ^ 2) (D.H *ᵥ come D x (D.act q x + e 0) o) (spr h) := fun y => D.eye.nx_spr h _ y
    simp only [hs]
    rw [lintegral_mul_const _ (pred_meas h _), pred_one, one_mul]

variable (D) (J : ℕ → ℕ) (pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ)

/-- What the agent that picks a list of strays by the stretch writes down: the belief, the mean at the start of the stretch, the list, the acts done of it, the stretches done, the place. -/
abbrev Rec (s u k : Type*) [Fintype k] [DecidableEq k] := St k × (k → ℝ) × (ℕ → u → ℝ) × ℕ × ℕ × (s → ℝ)

/-- What it takes for `v`: the mean at the start of the stretch. -/
def takes (R : Rec s u k) : k → ℝ := if R.2.2.2.1 = 0 then R.1.1 else R.2.1
/-- Its list. -/
def lists (R : Rec s u k) : ℕ → u → ℝ := if R.2.2.2.1 = 0 then pick R.2.2.2.2.1 R.1 R.2.2.2.2.2 else R.2.2.1
/-- Its act: by the settled rule for that mean, and the stray that is next on the list. -/
noncomputable def lineAct (_ : ℕ) (R : Rec s u k) (_ : Unit) : u → ℝ := D.act (takes R) R.2.2.2.2.2 + lists pick R R.2.2.2.1
/-- Its record. -/
noncomputable def lineNext (R : Rec s u k) (_ : Unit) (x : s → ℝ) (y : ℝ) : Rec s u k :=
  (D.eye.nx R.1 (D.H *ᵥ x) y, takes R, lists pick R, if R.2.2.2.1 + 1 = J R.2.2.2.2.1 then 0 else R.2.2.2.1 + 1, if R.2.2.2.1 + 1 = J R.2.2.2.2.1 then R.2.2.2.2.1 + 1 else R.2.2.2.2.1, x)

variable {D J pick}

lemma line_keeps (hp : ∀ T, Measurable fun p : St k × (s → ℝ) => pick T p.1 p.2) : Keeps D (lineNext D J pick) Prod.fst (lineAct D pick) := by
  have mi : Measurable fun R : Rec s u k => R.2.2.2.1 := measurable_snd.snd.snd.fst
  have mT : Measurable fun R : Rec s u k => R.2.2.2.2.1 := measurable_snd.snd.snd.snd.fst
  have mx : Measurable fun R : Rec s u k => R.2.2.2.2.2 := measurable_snd.snd.snd.snd.snd
  have mt : Measurable fun R : Rec s u k => takes R := Measurable.ite (mi (measurableSet_singleton 0)) measurable_fst.fst measurable_snd.fst
  have ml : Measurable fun R : Rec s u k => lists pick R := by
    refine Measurable.ite (mi (measurableSet_singleton 0)) ?_ measurable_snd.snd.fst
    have : Measurable fun p : ℕ × (St k × (s → ℝ)) => pick p.1 p.2.1 p.2.2 := measurable_from_prod_countable_right fun T => hp T
    exact this.comp (mT.prodMk (measurable_fst.prodMk mx))
  have last : MeasurableSet {R : Rec s u k | R.2.2.2.1 + 1 = J R.2.2.2.2.1} := measurableSet_eq_fun (mi.add_const 1) ((measurable_of_countable J).comp mT)
  refine ⟨fun l => ?_, fun t l => ?_, fun _ _ _ _ => rfl⟩
  · have mR : Measurable fun p : Rec s u k × (s → ℝ) × ℝ => p.1 := measurable_fst
    have hx : Measurable fun p : Rec s u k × (s → ℝ) × ℝ => p.2.1 := measurable_snd.fst
    refine (write_meas mR.fst (meas_mulVec measurable_const hx) measurable_snd.snd).prodMk ((mt.comp mR).prodMk ((ml.comp mR).prodMk (Measurable.prodMk ?_ (Measurable.prodMk ?_ hx))))
    · exact Measurable.ite (mR last) measurable_const ((mi.comp mR).add_const 1)
    · exact Measurable.ite (mR last) ((mT.comp mR).add_const 1) (mT.comp mR)
  · refine (act_meas mt mx).add ?_
    have : Measurable fun p : ℕ × (ℕ → u → ℝ) => p.2 p.1 := measurable_from_prod_countable_right fun i => measurable_pi_apply i
    exact this.comp (mi.prodMk ml)

/-- One act of it, by what is believed. -/
lemma line_step (K : Keeps D (lineNext D J pick) Prod.fst (lineAct D pick)) (n t : ℕ) (h : St k) (q e i T x) {q' : k → ℝ} {e' : ℕ → u → ℝ} (hq : takes ((h, q, e, i, T, x) : Rec s u k) = q') (he : lists pick (h, q, e, i, T, x) = e') :
    ∫⁻ w, bel h w * lostR D (lineNext D J pick) (lineAct D pick) (n + 1) t x w (h, q, e, i, T, x) = (∫⁻ w, bel h w * ENNReal.ofReal (short D q' (e' i) w)) +
      mid fun o => ∫⁻ y, pred D h (D.H *ᵥ come D x (D.act q' x + e' i) o) y * ∫⁻ w, bel (D.eye.nx h (D.H *ᵥ come D x (D.act q' x + e' i) o) y) w *
        lostR D (lineNext D J pick) (lineAct D pick) n (t + 1) (come D x (D.act q' x + e' i) o) w (D.eye.nx h (D.H *ᵥ come D x (D.act q' x + e' i) o) y, q', e', if i + 1 = J T then 0 else i + 1, if i + 1 = J T then T + 1 else T, come D x (D.act q' x + e' i) o) := by
  have h1 := lostR_mean K n t x ((h, q, e, i, T, x) : Rec s u k)
  have a : lineAct D pick t (h, q, e, i, T, x) () = D.act q' x + e' i := by rw [lineAct, hq, he]
  rw [mid_unit, a] at h1
  simp only [short_eq] at h1
  refine h1.trans ?_
  congr 1
  congr 1; funext o; refine lintegral_congr fun y => ?_
  simp only [lineNext, hq, he]; rfl

/-- **A stretch**: what its acts lack, and what comes after in the mean. -/
theorem line_stretch (K : Keeps D (lineNext D J pick) Prod.fst (lineAct D pick)) {T : ℕ} (hJ : 1 ≤ J T) {n : ℕ} {V : St k → (s → ℝ) → ℝ≥0∞}
    (hV : ∀ h q e t x, ∫⁻ w, bel h w * lostR D (lineNext D J pick) (lineAct D pick) n t x w (h, q, e, 0, T + 1, x) ≤ V h x) (h q e t x) :
    ∫⁻ w, bel h w * lostR D (lineNext D J pick) (lineAct D pick) (J T + n) t x w (h, q, e, 0, T, x) ≤
      (∫⁻ w, bel h w * ∑ i ∈ range (J T), ENNReal.ofReal (short D h.1 (pick T h x i) w)) + after D V h.1 (J T) (pick T h x) h x := by
  have mS : ∀ (q : k → ℝ) (e : ℕ → u → ℝ) (n), Measurable fun w => ∑ i ∈ range n, ENNReal.ofReal (short D q (e i) w) := fun q e n => Finset.measurable_sum _ fun i _ => short_meas' _ _
  have go : ∀ (q : k → ℝ) (e : ℕ → u → ℝ) {i' i T' : ℕ} {F : St k → (s → ℝ) → ℝ≥0∞} (h x) (e0 : ℕ → u → ℝ) (_ : e i = e0 0) (n j : ℕ),
      (∀ t h x, ∫⁻ w, bel h w * lostR D (lineNext D J pick) (lineAct D pick) n t x w (h, q, e, i', T', x) ≤ (∫⁻ w, bel h w * ∑ l ∈ range j, ENNReal.ofReal (short D q (e0 (l + 1)) w)) + F h x) →
      ∀ t, (∫⁻ w, bel h w * ENNReal.ofReal (short D q (e i) w)) + (mid fun o => ∫⁻ y, pred D h (D.H *ᵥ come D x (D.act q x + e i) o) y * ∫⁻ w, bel (D.eye.nx h (D.H *ᵥ come D x (D.act q x + e i) o) y) w *
        lostR D (lineNext D J pick) (lineAct D pick) n (t + 1) (come D x (D.act q x + e i) o) w (D.eye.nx h (D.H *ᵥ come D x (D.act q x + e i) o) y, q, e, i', T', come D x (D.act q x + e i) o)) ≤
      (∫⁻ w, bel h w * ∑ l ∈ range (j + 1), ENNReal.ofReal (short D q (e0 l) w)) + mid fun o => ∫⁻ y, pred D h (D.H *ᵥ come D x (D.act q x + e0 0) o) y * F (D.eye.nx h (D.H *ᵥ come D x (D.act q x + e0 0) o) y) (come D x (D.act q x + e0 0) o) := by
    intro q e i' i T' F h x e0 h0 n j hF t
    rw [h0]
    have m1 := mS q (fun l => e0 (l + 1)) j
    have h1 : ∀ o, ∫⁻ y, pred D h (D.H *ᵥ come D x (D.act q x + e0 0) o) y * ∫⁻ w, bel (D.eye.nx h (D.H *ᵥ come D x (D.act q x + e0 0) o) y) w *
        lostR D (lineNext D J pick) (lineAct D pick) n (t + 1) (come D x (D.act q x + e0 0) o) w (D.eye.nx h (D.H *ᵥ come D x (D.act q x + e0 0) o) y, q, e, i', T', come D x (D.act q x + e0 0) o) ≤
        (∫⁻ w, bel h w * ∑ l ∈ range j, ENNReal.ofReal (short D q (e0 (l + 1)) w)) + ∫⁻ y, pred D h (D.H *ᵥ come D x (D.act q x + e0 0) o) y * F (D.eye.nx h (D.H *ᵥ come D x (D.act q x + e0 0) o) y) (come D x (D.act q x + e0 0) o) := fun o => by
      refine (lintegral_mono fun y => mul_le_mul_right (hF (t + 1) _ _) _).trans (le_of_eq ?_)
      simp only [mul_add]
      rw [lintegral_add_left (tower_meas m1 h _), pred_stays m1]
    refine (add_le_add le_rfl (mid_mono h1)).trans (le_of_eq ?_)
    rw [mid_add, mid_const, ← add_assoc, bel_add h (short_meas' _ _)]
    congr 1
    refine lintegral_congr fun w => ?_
    rw [sum_range_succ' _ j, add_comm (ENNReal.ofReal _)]
  have mid' : ∀ j, j < J T → ∀ (h : St k) (q : k → ℝ) (e : ℕ → u → ℝ) t x, ∫⁻ w, bel h w * lostR D (lineNext D J pick) (lineAct D pick) (j + n) t x w (h, q, e, if j = 0 then 0 else J T - j, if j = 0 then T + 1 else T, x) ≤
      (∫⁻ w, bel h w * ∑ l ∈ range j, ENNReal.ofReal (short D q (e (J T - j + l)) w)) + after D V q j (fun l => e (J T - j + l)) h x := by
    intro j
    induction j with
    | zero => intro _ h q e t x; simpa [after] using hV h q e t x
    | succ j ih =>
      intro hj h q e t x
      have i0 : J T - (j + 1) ≠ 0 := by omega
      rw [show j + 1 + n = (j + n) + 1 by ring]
      simp only [Nat.add_one_ne_zero, ite_false]
      rw [line_step K (j + n) t h q e (J T - (j + 1)) T x (q' := q) (e' := e) (by simp [takes, i0]) (by simp [lists, i0])]
      have c : (J T - (j + 1) + 1 = J T) ↔ j = 0 := by omega
      have e1 : ∀ l, J T - (j + 1) + (l + 1) = J T - j + l := fun l => by omega
      have e2 : j ≠ 0 → J T - (j + 1) + 1 = J T - j := fun _ => by omega
      have e3 : (if j = 0 then 0 else J T - (j + 1) + 1) = if j = 0 then 0 else J T - j := by split_ifs with h0; exacts [rfl, e2 h0]
      simp only [c, e3]
      refine (go q e (F := fun h x => after D V q j (fun l => e (J T - j + l)) h x) h x (fun l => e (J T - (j + 1) + l)) rfl (j + n) j (fun t h x => ?_) t).trans (le_of_eq ?_)
      · simp only [e1]; exact ih (by omega) h q e t x
      · simp only [after, e1]
  obtain ⟨j, hj⟩ : ∃ j, J T = j + 1 := ⟨J T - 1, by omega⟩
  have c : (0 + 1 = J T) ↔ j = 0 := by omega
  have e2 : ∀ l, J T - j + l = l + 1 := fun l => by omega
  have e3 : (if j = 0 then 0 else 0 + 1) = if j = 0 then 0 else J T - j := by split_ifs; exacts [rfl, by omega]
  have hm := mid' j (by omega)
  simp only [e2] at hm
  set p := pick T h x with hp
  have e4 : J T + n = (j + n) + 1 := by omega
  rw [e4, line_step K (j + n) t h q e 0 T x (q' := h.1) (e' := p) (by simp [takes]) (by simp [lists, hp])]
  simp only [c, e3]
  refine (go h.1 p (F := fun h' x => after D V h.1 j (fun l => p (l + 1)) h' x) h x p rfl (j + n) j (fun t h' x => hm h' h.1 p t x) t).trans (le_of_eq ?_)
  rw [hj]; rfl
end Life

/-! ### How far off a place is, and the ledger -/

section Ledger
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ}

/-- Under the settled rule a place falls back, in the measure `V`, but for what strays are charged. -/
structure Calms (D : Slow s u k O) (V : Matrix s s ℝ) (ρ : ℝ) : Prop where
  psd : V.PosDef
  r0 : 0 ≤ ρ
  r1 : ρ < 1
  falls : ∀ z e, drive D z e ⬝ᵥ V *ᵥ drive D z e ≤ ρ * (z ⬝ᵥ V *ᵥ z) + e ⬝ᵥ D.M *ᵥ e

/-- So it is in every settled body that charges its places. -/
theorem calms_charged {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ} (h : Settled P Z D) (H : Charged P Z W η b) : Calms D (Z + W) (1 - η / b) := by
  have sZ : Z.PosSemidef := PosSemidef.of_dotProduct_mulVec_nonneg (by rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, h.symm]) fun x => by simpa using H.hZ x
  refine ⟨by rw [add_comm]; exact H.hW.add_posSemidef sZ, H.st0, H.st1, fun z e => ?_⟩
  have e0 : drive D z e = D.A *ᵥ z + D.B *ᵥ (e - D.K *ᵥ z) := by rw [drive, Slow.L, sub_mulVec, mulVec_sub, mulVec_mulVec]; abel
  have e1 : 2 * D.lacks 0 z (e - D.K *ᵥ z) = e ⬝ᵥ D.M *ᵥ e := by rw [Slow.lacks, Slow.act, mulVec_zero, zero_sub, sub_neg_eq_add, sub_add_cancel]; ring
  have f := DelayedConstant.falls h H z (e - D.K *ᵥ z)
  rw [← e0, e1] at f
  simp only [add_mulVec, dotProduct_add]; linarith

lemma form_two {n : Type*} [Fintype n] [DecidableEq n] {V : Matrix n n ℝ} (hV : V.PosDef) (a b : n → ℝ) {c : ℝ} (hc : 0 < c) : (a + b) ⬝ᵥ V *ᵥ (a + b) ≤ (1 + c) * (a ⬝ᵥ V *ᵥ a) + (1 + 1 / c) * (b ⬝ᵥ V *ᵥ b) := by
  have h := form_nonneg hV (c • a - b)
  rw [mulVec_sub, mulVec_smul, sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, symm_form hV a b] at h
  simp only [smul_eq_mul] at h
  rw [mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, symm_form hV a b]
  have : 0 ≤ (c * (c * (a ⬝ᵥ V *ᵥ a)) - c * (a ⬝ᵥ V *ᵥ b) - (c * (a ⬝ᵥ V *ᵥ b) - b ⬝ᵥ V *ᵥ b)) / c := div_nonneg (by linarith) hc.le
  have e : (c * (c * (a ⬝ᵥ V *ᵥ a)) - c * (a ⬝ᵥ V *ᵥ b) - (c * (a ⬝ᵥ V *ᵥ b) - b ⬝ᵥ V *ᵥ b)) / c = c * (a ⬝ᵥ V *ᵥ a) - 2 * (a ⬝ᵥ V *ᵥ b) + 1 / c * (b ⬝ᵥ V *ᵥ b) := by field_simp; ring
  rw [e] at this; linarith

/-- What the first `n` strays of a list are charged, twice. -/
noncomputable def price (D : Slow s u k O) (e : ℕ → u → ℝ) (n : ℕ) : ℝ := ∑ j ∈ range n, e j ⬝ᵥ D.M *ᵥ e j
lemma price_nn (e : ℕ → u → ℝ) (n) : 0 ≤ price D e n := sum_nonneg fun _ _ => form_nonneg D.hM _

/-- How far off, over what kicks alone may do. -/
noncomputable def exc (D : Slow s u k O) (V : Matrix s s ℝ) (d : ℝ) (q : k → ℝ) (x : s → ℝ) : ℝ := max ((x - D.rest q) ⬝ᵥ V *ᵥ (x - D.rest q) - d) 0
lemma exc_nn (d q x) : 0 ≤ exc D V d q x := le_max_right _ _

/-- **Being far off fades**, but for strays and for what the mean has moved. -/
theorem strays_fade (H : Calms D V ρ) : ∃ d r c K : ℝ, 0 ≤ d ∧ 0 ≤ r ∧ r < 1 ∧ 0 ≤ c ∧ 0 ≤ K ∧
    (∀ (q : k → ℝ) (e : ℕ → u → ℝ) x (ω : ℕ → O) t, (walk D q e x ω t - D.rest q) ⬝ᵥ V *ᵥ (walk D q e x ω t - D.rest q) ≤ (x - D.rest q) ⬝ᵥ V *ᵥ (x - D.rest q) + 2 * price D e t + K) ∧
    ∃ f : (k → ℝ) → (s → ℝ) → ℝ, (∀ q x, 0 ≤ f q x) ∧ (∀ q q' x, exc D V d q' x ≤ f q x + c * ∑ i, (q' i - q i) ^ 2) ∧
      ∀ (q : k → ℝ) (e : ℕ → u → ℝ) x (ω : ℕ → O) n, 1 ≤ n → f q (walk D q e x ω n) ≤ r * exc D V d q x + 4 * price D e n := by
  obtain ⟨hV, r0, r1, hf⟩ := H
  have nn := form_nonneg hV
  set v : (s → ℝ) → ℝ := fun y => y ⬝ᵥ V *ᵥ y with hv
  set r₁ := (1 + ρ) / 2 with hr₁
  set a := (1 - ρ) / 2 with ha
  have a0 : 0 < a := by rw [ha]; linarith
  have r10 : 0 ≤ r₁ := by rw [hr₁]; linarith
  have r11 : r₁ < 1 := by rw [hr₁]; linarith
  set kb := ∑ o, v (D.κ o) with hkb
  have kb0 : 0 ≤ kb := sum_nonneg fun o _ => nn _
  set K0 := (1 + 1 / a) * kb with hK0
  have K00 : 0 ≤ K0 := by positivity
  set K := K0 / (1 - r₁) with hK
  have r12 : 0 < 1 - r₁ := by linarith
  have KK : 0 ≤ K := by positivity
  have Kr : r₁ * K + K0 = K := by rw [hK]; field_simp; ring
  have one : ∀ (q : k → ℝ) (e : ℕ → u → ℝ) x (ω : ℕ → O) t, v (walk D q e x ω (t + 1) - D.rest q) ≤ r₁ * v (walk D q e x ω t - D.rest q) + 2 * (e t ⬝ᵥ D.M *ᵥ e t) + K0 := fun q e x ω t => by
    rw [walk, come_off]
    have h1 := form_two hV (drive D (walk D q e x ω t - D.rest q) (e t)) (D.κ (ω t)) a0
    have h2 := hf (walk D q e x ω t - D.rest q) (e t)
    have h3 : v (D.κ (ω t)) ≤ kb := single_le_sum (f := fun o => v (D.κ o)) (fun o _ => nn _) (mem_univ _)
    have h4 := nn (walk D q e x ω t - D.rest q)
    have h5 := form_nonneg D.hM (e t)
    have h6 : (1 + 1 / a) * v (D.κ (ω t)) ≤ K0 := mul_le_mul_of_nonneg_left h3 (by positivity)
    have h7 := mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ 1 + a)
    have h8 : (1 + a) * ρ ≤ r₁ := by rw [ha, hr₁]; nlinarith
    have h9 := mul_le_mul_of_nonneg_right h8 h4
    have h10 : (1 + a) * (e t ⬝ᵥ D.M *ᵥ e t) ≤ 2 * (e t ⬝ᵥ D.M *ᵥ e t) := mul_le_mul_of_nonneg_right (by rw [ha]; linarith) h5
    change _ ≤ _ at h1
    simp only [hv] at h6 ⊢
    linarith
  have many : ∀ (q : k → ℝ) (e : ℕ → u → ℝ) x (ω : ℕ → O) t, v (walk D q e x ω t - D.rest q) ≤ r₁ ^ t * v (x - D.rest q) + 2 * price D e t + K := fun q e x ω t => by
    induction t with
    | zero => simp only [walk, pow_zero, price, sum_range_zero]; linarith
    | succ t ih =>
      have h1 := one q e x ω t
      have h2 := mul_le_mul_of_nonneg_left ih r10
      have h3 := mul_le_of_le_one_left (price_nn (D := D) e t) r11.le
      have h4 : price D e (t + 1) = price D e t + e t ⬝ᵥ D.M *ᵥ e t := sum_range_succ _ _
      have h5 : r₁ ^ (t + 1) * v (x - D.rest q) = r₁ * (r₁ ^ t * v (x - D.rest q)) := by rw [pow_succ]; ring
      rw [h4, h5]; linarith
  -- what a moved mean does
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor hV
  obtain ⟨c, c0, hc⟩ := held_by (V := (1 : Matrix k k ℝ)) PosDef.one fun i => (J * Slow.pull D) i
  have mv : ∀ y : k → ℝ, v (D.rest y) ≤ c * ∑ i, y i ^ 2 := fun y => by
    have h1 := hc y
    rw [one_mulVec] at h1
    have h2 : v (D.rest y) = ∑ i, ((J * Slow.pull D) i ⬝ᵥ y) ^ 2 := by
      simp only [hv]; rw [form_rows hJ, ← pull_eq]
      exact sum_congr rfl fun i _ => by rw [show J i ⬝ᵥ Slow.pull D *ᵥ y = (J *ᵥ (Slow.pull D *ᵥ y)) i from rfl, mulVec_mulVec]; rfl
    rw [h2]; refine h1.trans (le_of_eq ?_); simp only [dotProduct, sq]
  set b := (1 - r₁) / 2 with hb
  have b0 : 0 < b := by rw [hb]; linarith
  have b1 : b ≤ 1 := by rw [hb]; linarith
  set r₂ := (1 + r₁) / 2 with hr₂
  have br : (1 + b) * r₁ ≤ r₂ := by rw [hb, hr₂]; nlinarith
  have r22 : 0 < 1 - r₂ := by rw [hr₂]; linarith
  set d := 2 * K / (1 - r₂) with hd
  have dd : 2 * K = (1 - r₂) * d := by rw [hd]; field_simp
  refine ⟨d, r₂, (1 + 1 / b) * c, K, by positivity, by rw [hr₂]; linarith, by linarith, by positivity, KK, fun q e x ω t => ?_, fun q x => max ((1 + b) * v (x - D.rest q) - d) 0, fun q x => le_max_right _ _, fun q q' x => ?_, fun q e x ω n hn => ?_⟩
  · have h1 := many q e x ω t
    have h2 := mul_le_of_le_one_left (nn (x - D.rest q)) (pow_le_one₀ r10 r11.le (n := t))
    simp only [hv] at h1 ⊢; linarith
  · have e1 : x - D.rest q' = (x - D.rest q) + -D.rest (q' - q) := by
      have : D.rest (q' - q) = D.rest q' - D.rest q := by simp only [← pull_eq, mulVec_sub]
      rw [this]; abel
    have h1 := form_two hV (x - D.rest q) (-D.rest (q' - q)) b0
    rw [← e1, mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg] at h1
    have h2 := mul_le_mul_of_nonneg_left (mv (q' - q)) (by positivity : 0 ≤ 1 + 1 / b)
    simp only [Pi.sub_apply, hv] at h2
    have h3 : 0 ≤ (1 + 1 / b) * c * ∑ i, (q' i - q i) ^ 2 := by positivity
    rw [exc]
    refine max_le ?_ (add_nonneg (le_max_right _ _) h3)
    have h4 := le_max_left ((1 + b) * v (x - D.rest q) - d) 0
    simp only [hv] at h4 ⊢; linarith
  · have h1 := many q e x ω n
    have h2 : r₁ ^ n ≤ r₁ := pow_le_of_le_one r10 r11.le (by omega)
    have h3 := nn (x - D.rest q)
    have h4 := mul_le_mul_of_nonneg_right h2 h3
    have h5 := mul_le_mul_of_nonneg_left (h1.trans (by linarith : _ ≤ r₁ * v (x - D.rest q) + 2 * price D e n + K)) (by linarith : 0 ≤ 1 + b)
    have h6 := mul_le_mul_of_nonneg_right br h3
    have p0 := price_nn (D := D) e n
    have h7 := mul_le_mul_of_nonneg_right (by linarith : 1 + b ≤ 2) p0
    have h8 := mul_le_mul_of_nonneg_right (by linarith : 1 + b ≤ 2) KK
    have r20 : 0 ≤ r₂ := by rw [hr₂]; linarith
    have h9 : r₂ * (v (x - D.rest q) - d) ≤ r₂ * exc D V d q x := mul_le_mul_of_nonneg_left (le_max_left _ _) r20
    refine max_le ?_ (add_nonneg (mul_nonneg r20 (exc_nn _ _ _)) (by linarith))
    simp only [hv] at *; nlinarith

/-- What a stray act costs in the mean, the mean taken for `v`. -/
lemma short_mean' (h : St k) (ε : u → ℝ) : ∫⁻ w, bel h w * ENNReal.ofReal (short D h.1 ε w) = ENNReal.ofReal (ε ⬝ᵥ D.M *ᵥ ε / 2 + (D.E * spr h).trace / 2) := by
  obtain ⟨R, _, hR⟩ := Belief.exists_factor D.hM
  have e : ∀ w, short D h.1 ε w = 0 + 1 / 2 * ∑ i, ((R * D.G) i ⬝ᵥ w - (R *ᵥ (D.G *ᵥ h.1 + ε)) i) ^ 2 := fun w => by
    rw [short, form_rows hR, zero_add, mul_comm, mul_one_div]
    congr 1; refine sum_congr rfl fun i _ => ?_
    have e1 : (R * D.G) i ⬝ᵥ w = (R *ᵥ (D.G *ᵥ w)) i := by rw [mulVec_mulVec]; rfl
    have e2 : R i ⬝ᵥ (D.G *ᵥ (h.1 - w) + ε) = (R *ᵥ (D.G *ᵥ h.1 + ε)) i - (R *ᵥ (D.G *ᵥ w)) i := by
      rw [← Pi.sub_apply, ← mulVec_sub]
      exact congrArg (fun z => (R *ᵥ z) i) (by rw [mulVec_sub]; abel)
    rw [e1, e2]; ring
  simp only [e]
  rw [mean_sq h (fun i => (R * D.G) i) (R *ᵥ (D.G *ᵥ h.1 + ε)) (by norm_num) le_rfl, zero_add, sum_add_distrib]
  congr 1
  have e3 : ∑ i, ((R * D.G) i ⬝ᵥ h.1 - (R *ᵥ (D.G *ᵥ h.1 + ε)) i) ^ 2 = ε ⬝ᵥ D.M *ᵥ ε := by
    rw [form_rows hR]; refine sum_congr rfl fun i _ => ?_
    have e1 : (R * D.G) i ⬝ᵥ h.1 = (R *ᵥ (D.G *ᵥ h.1)) i := by rw [mulVec_mulVec]; rfl
    rw [e1, mulVec_add, Pi.add_apply]; change ( _ - (_ + R i ⬝ᵥ ε)) ^ 2 = _; ring
  have e4 : ∑ i, (R * D.G) i ⬝ᵥ spr h *ᵥ (R * D.G) i = (D.E * spr h).trace := by
    have : D.E = (R * D.G)ᵀ * (R * D.G) := by rw [Slow.E, hR, transpose_mul]; simp only [Matrix.mul_assoc]
    rw [this, Matrix.mul_assoc, trace_mul_comm, trace]
    exact (sum_congr rfl fun i _ => by rw [diag_apply, Matrix.mul_assoc, Matrix.mul_apply]; rfl)
  rw [e3, e4]; ring

lemma bel_sum (h : St k) {F : ℕ → (k → ℝ) → ℝ≥0∞} (n : ℕ) (hF : ∀ i, Measurable (F i)) : ∫⁻ w, bel h w * ∑ i ∈ range n, F i w = ∑ i ∈ range n, ∫⁻ w, bel h w * F i w := by
  induction n with
  | zero => simp
  | succ n ih => simp only [sum_range_succ]; rw [← ih, bel_add h (Finset.measurable_sum _ fun i _ => hF i)]

/-- How far `v` is from a number, by what is believed. -/
lemma miss_mean (h : St k) : ∫⁻ w, bel h w * ENNReal.ofReal (∑ i, (w i - h.1 i) ^ 2) = ENNReal.ofReal (spr h).trace := by
  have := mean_sq h (fun i : k => Pi.single i (1 : ℝ)) h.1 (r := 1) (c := 0) zero_le_one le_rfl
  simpa [trace] using this
lemma miss_from (h : St k) (q : k → ℝ) : ∫⁻ w, bel h w * ENNReal.ofReal (∑ i, (w i - q i) ^ 2) = ENNReal.ofReal (∑ i, (h.1 i - q i) ^ 2 + (spr h).trace) := by
  have := mean_sq h (fun i : k => Pi.single i (1 : ℝ)) q (r := 1) (c := 0) zero_le_one le_rfl
  simpa [trace, sum_add_distrib] using this

variable (D) (J : ℕ → ℕ)
/-- The acts before the stretch `T`. -/
def upTo (T : ℕ) : ℕ := ∑ i ∈ range T, J i

lemma upTo_succ (T : ℕ) : upTo J (T + 1) = upTo J T + J T := sum_range_succ _ _

/-- What isn't known after `n` acts of a list, in the mean over the kicks: the wait. -/
noncomputable def left (h : St k) (x : s → ℝ) (e : ℕ → u → ℝ) (n : ℕ) : ℝ := lots n fun ω : ℕ → O => (D.E * kn D h.1 e x ω (spr h) n).trace

/-- **What a list is picked by**: what its strays lack over the stretch, and the wait after it for as many acts as are then done; halves. -/
noncomputable def score (T : ℕ) (h : St k) (x : s → ℝ) (e : ℕ → u → ℝ) : ℝ := price D e (J T) / 2 + upTo J (T + 1) / 2 * left D h x e (J T)

/-- What the ledger owes for a stretch. -/
noncomputable def owes (T : ℕ) (h : St k) (x : s → ℝ) (e : ℕ → u → ℝ) : ℝ := J T * (D.E * spr h).trace + price D e (J T) / 2 - upTo J (T + 1) / 2 * ((D.E * spr h).trace - left D h x e (J T))

variable {D J} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ}

lemma left_nn (h : St k) (x e n) : 0 ≤ left D h x e n := lots_nn n fun _ => wait_nn (kn_pos _ _ _ _ (spr_pos h) _)

/-- **The ledger of a life in stretches.** What has been lost stands against the acts done times what isn't known; what a stretch owes is `owes`. -/
theorem line_ledger {d r c : ℝ} {f : (k → ℝ) → (s → ℝ) → ℝ} (c0 : 0 ≤ c) (f0 : ∀ q x, 0 ≤ f q x) (f1 : ∀ q q' x, exc D V d q' x ≤ f q x + c * ∑ i, (q' i - q i) ^ 2)
    (f2 : ∀ (q : k → ℝ) (e : ℕ → u → ℝ) x (ω : ℕ → O) n, 1 ≤ n → f q (walk D q e x ω n) ≤ r * exc D V d q x + 4 * price D e n)
    (K : Keeps D (lineNext D J pick) Prod.fst (lineAct D pick)) (hJ : ∀ T, 1 ≤ J T) {ε κ : ℝ} (e0 : 0 < ε) (e1 : ε ≤ 1) (k1 : κ ≤ ε / 4) (k2 : κ ≤ ε / 16 * (1 - r)) {F : ℕ → (k → ℝ) → ℝ≥0∞} (mF : ∀ T, Measurable (F T))
    (hF : ∀ T h x, ENNReal.ofReal (owes D J T h x (pick T h x) - κ * exc D V d h.1 x - κ * (J T * (D.E * spr h).trace)) ≤ ∫⁻ w, bel h w * F T w) (M) : ∀ T h q e t x,
    ∫⁻ w, bel h w * lostR D (lineNext D J pick) (lineAct D pick) (∑ i ∈ range M, J (T + i)) t x w (h, q, e, 0, T, x) ≤
      ENNReal.ofReal ((1 + ε) * (upTo J T / 2 * (D.E * spr h).trace + ε / 16 * exc D V d h.1 x + ε / 16 * c * (spr h).trace)) + ∫⁻ w, bel h w * ∑ i ∈ range M, ENNReal.ofReal (1 + ε) * F (T + i) w := by
  induction M with
  | zero => intros; simp [lostR]
  | succ M ih =>
    intro T h q e t x
    set A := 1 + ε with hA
    have A0 : 0 < A := by linarith
    set β := ε / 16 with hβ
    have b0 : 0 < β := by positivity
    set p := pick T h x with hp
    set n := J T with hn
    set τ := (D.E * spr h).trace with hτ
    have τ0 : 0 ≤ τ := wait_nn (spr_pos h)
    have tr0 : ∀ h : St k, 0 ≤ (spr h).trace := fun h => by rw [trace]; exact sum_nonneg fun i _ => (spr_pos h).diag_pos.le
    have mG : ∀ T M, Measurable fun w => ∑ i ∈ range M, ENNReal.ofReal A * F (T + i) w := fun T M => Finset.measurable_sum _ fun i _ => (mF _).const_mul _
    have mm : Measurable fun w : k → ℝ => ENNReal.ofReal (A * β * c * ∑ i, (w i - h.1 i) ^ 2) := ((Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).sub_const _).pow_const 2).const_mul _).ennreal_ofReal
    -- what comes after, told by the place, by what isn't known, and by the world
    set f' : Matrix k k ℝ → (s → ℝ) → ℝ := fun C x' => max (A * (upTo J (T + 1) / 2 * (D.E * C).trace)) 0 + A * β * f h.1 x' with hf'
    have f'0 : ∀ C x, 0 ≤ f' C x := fun C x => add_nonneg (le_max_right _ _) (mul_nonneg (by positivity) (f0 _ _))
    have later : ∀ h' x', ENNReal.ofReal (A * (upTo J (T + 1) / 2 * (D.E * spr h').trace + β * exc D V d h'.1 x' + β * c * (spr h').trace)) + ∫⁻ w, bel h' w * ∑ i ∈ range M, ENNReal.ofReal A * F (T + 1 + i) w ≤
        (ENNReal.ofReal (f' (spr h') x') + ∫⁻ w, bel h' w * ENNReal.ofReal (A * β * c * ∑ i, (w i - h.1 i) ^ 2)) + ∫⁻ w, bel h' w * ∑ i ∈ range M, ENNReal.ofReal A * F (T + 1 + i) w := fun h' x' => by
      refine add_le_add ?_ le_rfl
      have e2 : ∫⁻ w, bel h' w * ENNReal.ofReal (A * β * c * ∑ i, (w i - h.1 i) ^ 2) = ENNReal.ofReal (A * β * c * (∑ i, (h'.1 i - h.1 i) ^ 2 + (spr h').trace)) := by
        rw [ENNReal.ofReal_mul (by positivity), ← miss_from, bel_mul h' _ (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).sub_const _).pow_const 2).ennreal_ofReal]
        exact lintegral_congr fun w => by rw [ENNReal.ofReal_mul (by positivity)]
      rw [e2, ← ENNReal.ofReal_add (f'0 _ _) (mul_nonneg (by positivity) (add_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (tr0 _)))]
      refine ENNReal.ofReal_le_ofReal ?_
      have h1 := mul_le_mul_of_nonneg_left (f1 h.1 h'.1 x') (by positivity : 0 ≤ A * β)
      have h2 := le_max_left (A * (upTo J (T + 1) / 2 * (D.E * spr h').trace)) 0
      simp only [hf']; nlinarith
    have hst := line_stretch K (hJ T) (n := ∑ i ∈ range M, J (T + 1 + i)) (fun h' q' e' t' x' => (ih (T + 1) h' q' e' t' x').trans (later h' x')) h q e t x
    have en : ∑ i ∈ range (M + 1), J (T + i) = J T + ∑ i ∈ range M, J (T + 1 + i) := by
      rw [sum_range_succ', add_zero, add_comm]; congr 1; exact sum_congr rfl fun i _ => by rw [show T + (i + 1) = T + 1 + i by ring]
    rw [en]
    refine hst.trans ?_
    rw [after_told (mG _ _), after_told mm, after_lots f'0]
    have e2 : ∫⁻ w, bel h w * ENNReal.ofReal (A * β * c * ∑ i, (w i - h.1 i) ^ 2) = ENNReal.ofReal (A * β * c * (spr h).trace) := by
      rw [ENNReal.ofReal_mul (by positivity), ← miss_mean, bel_mul h _ (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).sub_const _).pow_const 2).ennreal_ofReal]
      exact lintegral_congr fun w => by rw [ENNReal.ofReal_mul (by positivity)]
    have e3 : ∫⁻ w, bel h w * ∑ i ∈ range (J T), ENNReal.ofReal (short D h.1 (pick T h x i) w) = ENNReal.ofReal (price D p n / 2 + n / 2 * τ) := by
      rw [bel_sum h _ fun i => short_meas' _ _]
      simp only [short_mean']
      rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => by have := form_nonneg D.hM (pick T h x i); positivity]
      congr 1
      rw [sum_add_distrib, ← sum_div, sum_const, card_range, nsmul_eq_mul, price]; ring
    have e4 : lots (J T) (fun ω => f' (kn D h.1 (pick T h x) x ω (spr h) (J T)) (walk D h.1 (pick T h x) x ω (J T))) ≤ A * (upTo J (T + 1) / 2 * left D h x p n) + A * β * (r * exc D V d h.1 x + 4 * price D p n) := by
      rw [left, ← lots_mul, ← lots_mul, ← lots_const (O := O) (J T) (A * β * _), ← lots_add]
      refine lots_le _ fun ω => ?_
      have h1 := wait_nn (D := D) (kn_pos (D := D) h.1 p x ω (spr_pos h) n)
      simp only [hf']
      refine add_le_add (max_le le_rfl (by positivity)) (mul_le_mul_of_nonneg_left (f2 _ _ _ _ _ (hJ T)) (by positivity))
    have e5 : (∫⁻ w, bel h w * ∑ i ∈ range (M + 1), ENNReal.ofReal A * F (T + i) w) = ENNReal.ofReal A * (∫⁻ w, bel h w * F T w) + ∫⁻ w, bel h w * ∑ i ∈ range M, ENNReal.ofReal A * F (T + 1 + i) w := by
      rw [bel_mul h _ (mF T), bel_add h ((mF T).const_mul _)]
      refine lintegral_congr fun w => ?_
      rw [sum_range_succ', add_zero, add_comm]; congr 2; exact sum_congr rfl fun i _ => by rw [show T + (i + 1) = T + 1 + i by ring]
    rw [e2, e3, e5, ← add_assoc, ← add_assoc, ← add_assoc]
    refine add_le_add ?_ le_rfl
    have p0 := price_nn (D := D) p n
    have x0 := exc_nn (D := D) (V := V) d h.1 x
    refine (add_le_add (add_le_add le_rfl (ENNReal.ofReal_le_ofReal e4)) le_rfl).trans ?_
    refine le_trans ?_ (add_le_add le_rfl (mul_le_mul_right (hF T h x) _))
    have l0 := left_nn (D := D) h x p n
    have ex : 0 ≤ r * exc D V d h.1 x + 4 * price D p n := (f0 _ _).trans (f2 h.1 p x (fun _ => Classical.arbitrary O) n (hJ T))
    rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by have := tr0 h; positivity), ← ENNReal.ofReal_mul A0.le]
    refine (ENNReal.ofReal_le_ofReal ?_).trans ENNReal.ofReal_add_le
    have up : (upTo J (T + 1) : ℝ) = upTo J T + n := by rw [upTo_succ]; push_cast; rfl
    have k3 := mul_le_mul_of_nonneg_right k2 x0
    have k4 := mul_le_mul_of_nonneg_right k1 (by positivity : 0 ≤ n * τ)
    have k5 := mul_le_mul_of_nonneg_left k3 A0.le
    have k6 := mul_le_mul_of_nonneg_left k4 A0.le
    have e6 : owes D J T h x (pick T h x) = n * τ + price D p n / 2 - upTo J (T + 1) / 2 * (τ - left D h x p n) := rfl
    rw [e6, up]
    have k7 : A * (4 * β * price D p n) ≤ ε / 2 * price D p n := by
      have : A * (4 * β) ≤ ε / 2 := by rw [hA, hβ]; nlinarith
      nlinarith
    have k8 : A * (ε / 4 * (n * τ)) ≤ ε / 2 * (n * τ) := by
      have : A * (ε / 4) ≤ ε / 2 := by rw [hA]; nlinarith
      have h0 : 0 ≤ n * τ := by positivity
      nlinarith
    linear_combination k5 + k6 + k7 + k8
end Ledger

/-! ### What a stretch tells, and the lists held against it -/

section Lists
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ}

/-- What the kicks of `t` acts tell by themselves, carried along the settled rule. -/
noncomputable def heard (D : Slow s u k O) (C : Matrix k k ℝ) (t : ℕ) : ℝ := ∑ i ∈ range t, lot fun o => tl D C (D.H *ᵥ (D.L ^ i *ᵥ D.κ o))

lemma heard_nn (C : Matrix k k ℝ) (t) : 0 ≤ heard D C t := sum_nonneg fun _ _ => lot_nonneg fun _ => tl_nn _ _
lemma heard_mono (C : Matrix k k ℝ) {t t'} (h : t ≤ t') : heard D C t ≤ heard D C t' := sum_le_sum_of_subset_of_nonneg (range_mono h) fun _ _ _ => lot_nonneg fun _ => tl_nn _ _

lemma tl_walk {C : Matrix k k ℝ} (hC : C.PosDef) (q : k → ℝ) (e : ℕ → u → ℝ) (x : s → ℝ) {n t : ℕ} (ht : t ≤ n) :
    lots n (fun ω : ℕ → O => tl D C (D.H *ᵥ walk D q e x ω t)) = tl D C (D.E *ᵥ q + D.H *ᵥ (D.L ^ t *ᵥ (x - D.rest q)) + D.H *ᵥ str D e t) + heard D C t := by
  have cC : Cᵀ = C := by simpa [conjTranspose_eq_transpose_of_trivial] using hC.isHermitian.eq
  set N := (C * D.H)ᵀ * D.E * (C * D.H) with hN
  have sN : Nᵀ = N := by simp only [hN, transpose_mul, transpose_transpose, D.E_symm, Matrix.mul_assoc]
  have e1 : ∀ y : s → ℝ, tl D C (D.H *ᵥ y) = y ⬝ᵥ N *ᵥ y := fun y => by
    have : ∀ R : Matrix k s ℝ, (R *ᵥ y) ⬝ᵥ D.E *ᵥ (R *ᵥ y) = y ⬝ᵥ (Rᵀ * D.E * R) *ᵥ y := fun R => by
      rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec y, vecMul_transpose]
    rw [tl, mulVec_mulVec, this]
  have h := lots_form (D := D) sN q (D.rest q) n e x t ht
  simp only [sub_add_cancel] at h
  simp only [heard, e1, h]
  congr 1
  rw [← e1, mulVec_add, mulVec_add, ← D.rest_paid]; congr 1; abel

/-- All of what isn't known that a stretch can hear, at the most. -/
theorem heard_most (H : Calms D V ρ) : ∃ c : ℝ, 0 < c ∧ ∀ (q : k → ℝ) (e : ℕ → u → ℝ) x (ω : ℕ → O) {C : Matrix k k ℝ} (_ : C.PosDef) n,
    ∑ t ∈ range n, (D.H *ᵥ walk D q e x ω (t + 1)) ⬝ᵥ C *ᵥ (D.H *ᵥ walk D q e x ω (t + 1)) ≤ c * (n * (D.E * C).trace * (1 + q ⬝ᵥ D.E *ᵥ q + (x - D.rest q) ⬝ᵥ V *ᵥ (x - D.rest q) + price D e n)) := by
  obtain ⟨-, -, -, K, -, -, -, -, K0, hv, -⟩ := strays_fade H
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor D.E_pos.inv
  obtain ⟨a, a0, ha⟩ := held_by H.psd fun i => (J * D.H) i
  have told : ∀ z, (D.H *ᵥ z) ⬝ᵥ D.E⁻¹ *ᵥ (D.H *ᵥ z) ≤ a * (z ⬝ᵥ V *ᵥ z) := fun z => by
    refine le_trans (le_of_eq ?_) (ha z)
    rw [hJ, root_form]; exact sum_congr rfl fun i _ => by rw [show J i ⬝ᵥ D.H *ᵥ z = (J *ᵥ (D.H *ᵥ z)) i from rfl, mulVec_mulVec]; rfl
  refine ⟨2 + 4 * a + 2 * a * K, by positivity, fun q e x ω C hC n => ?_⟩
  have τ0 := wait_nn (D := D) hC
  have q0 := form_nonneg D.E_pos q
  have v0 := form_nonneg H.psd (x - D.rest q)
  have p0 := price_nn (D := D) e n
  refine (sum_le_card_nsmul _ _ ((D.E * C).trace * ((2 + 4 * a + 2 * a * K) * (1 + q ⬝ᵥ D.E *ᵥ q + (x - D.rest q) ⬝ᵥ V *ᵥ (x - D.rest q) + price D e n))) fun t ht => ?_).trans (le_of_eq (by rw [card_range, nsmul_eq_mul]; ring))
  refine (form_wait hC _).trans (mul_le_mul_of_nonneg_left ?_ τ0)
  set z := walk D q e x ω (t + 1) - D.rest q with hz
  have e1 : D.H *ᵥ walk D q e x ω (t + 1) = D.E *ᵥ q + D.H *ᵥ z := by rw [hz, mulVec_sub, D.rest_paid]; abel
  have h1 := form_two D.E_pos.inv (D.E *ᵥ q) (D.H *ᵥ z) one_pos
  have h2 : (D.E *ᵥ q) ⬝ᵥ D.E⁻¹ *ᵥ (D.E *ᵥ q) = q ⬝ᵥ D.E *ᵥ q := by rw [mulVec_mulVec, nonsing_inv_mul _ D.E_unit, one_mulVec, dotProduct_comm]
  have h3 := hv q e x ω (t + 1)
  rw [← hz] at h3
  have h4 : price D e (t + 1) ≤ price D e n := sum_le_sum_of_subset_of_nonneg (range_mono (by have := mem_range.1 ht; omega)) fun _ _ _ => form_nonneg D.hM _
  have h5 := told z
  have h6 := mul_le_mul_of_nonneg_left (h3.trans (by linarith : _ ≤ (x - D.rest q) ⬝ᵥ V *ᵥ (x - D.rest q) + 2 * price D e n + K)) a0.le
  rw [e1]
  have k1 : 0 ≤ a * K := by positivity
  have k2 := mul_nonneg a0.le q0
  have k3 := mul_nonneg a0.le v0
  have k4 := mul_nonneg a0.le p0
  have k5 := mul_nonneg k1 q0
  have k6 := mul_nonneg k1 v0
  have k7 := mul_nonneg k1 p0
  nlinarith

variable {J : ℕ → ℕ}

/-- The mean of what the places of a list tell. -/
noncomputable def tells (D : Slow s u k O) (C : Matrix k k ℝ) (q : k → ℝ) (x : s → ℝ) (e : ℕ → u → ℝ) (n : ℕ) : ℝ :=
  ∑ t ∈ range n, (tl D C (D.E *ᵥ q + D.H *ᵥ (D.L ^ (t + 1) *ᵥ (x - D.rest q)) + D.H *ᵥ str D e (t + 1)) + heard D C (t + 1))

/-- **What a list leaves unknown**, in the mean, by what its places tell. -/
theorem left_most {c : ℝ} (hc : ∀ (q : k → ℝ) (e : ℕ → u → ℝ) x (ω : ℕ → O) {C : Matrix k k ℝ} (_ : C.PosDef) n,
    ∑ t ∈ range n, (D.H *ᵥ walk D q e x ω (t + 1)) ⬝ᵥ C *ᵥ (D.H *ᵥ walk D q e x ω (t + 1)) ≤ c * (n * (D.E * C).trace * (1 + q ⬝ᵥ D.E *ᵥ q + (x - D.rest q) ⬝ᵥ V *ᵥ (x - D.rest q) + price D e n)))
    (h : St k) (x e n) {S : ℝ} (hS : c * (n * (D.E * spr h).trace * (1 + h.1 ⬝ᵥ D.E *ᵥ h.1 + (x - D.rest h.1) ⬝ᵥ V *ᵥ (x - D.rest h.1) + price D e n)) ≤ S) :
    left D h x e n ≤ (D.E * spr h).trace - tells D (spr h) h.1 x e n / (D.Y ^ 2 + S) := by
  have h1 : ∀ ω : ℕ → O, (D.E * kn D h.1 e x ω (spr h) n).trace ≤ (D.E * spr h).trace + -(D.Y ^ 2 + S)⁻¹ * ∑ t ∈ range n, tl D (spr h) (D.H *ᵥ walk D h.1 e x ω (t + 1)) := fun ω => by
    have := told_least (D := D) h.1 e x ω (spr_pos h) n ((hc h.1 e x ω (spr_pos h) n).trans hS)
    rw [div_eq_inv_mul] at this; linarith
  refine (lots_le n h1).trans (le_of_eq ?_)
  rw [lots_add, lots_const, lots_mul, lots_sum, tells, div_eq_inv_mul]
  rw [sum_congr rfl fun t ht => tl_walk (spr_pos h) h.1 e x (by have := mem_range.1 ht; omega : t + 1 ≤ n)]
  ring

lemma tl_smul (C : Matrix k k ℝ) (a : ℝ) (y) : tl D C (a • y) = a ^ 2 * tl D C y := by
  simp only [tl, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]; ring
lemma tl_both (C : Matrix k k ℝ) (y z) : tl D C (y + z) + tl D C (y - z) = 2 * tl D C y + 2 * tl D C z := by
  simp only [tl, mulVec_add, mulVec_sub, add_dotProduct, sub_dotProduct, dotProduct_add, dotProduct_sub]; ring

/-- **The lists held, on the mean**: some list is no worse than the mean of lists that each hold one stray of a set, or its other sign, all through. `l` is how big. -/
theorem held_lists [Nonempty k] {c : ℝ} (c0 : 0 ≤ c) (hV : V.PosDef) (hc : ∀ (q : k → ℝ) (e : ℕ → u → ℝ) x (ω : ℕ → O) {C : Matrix k k ℝ} (_ : C.PosDef) n,
    ∑ t ∈ range n, (D.H *ᵥ walk D q e x ω (t + 1)) ⬝ᵥ C *ᵥ (D.H *ᵥ walk D q e x ω (t + 1)) ≤ c * (n * (D.E * C).trace * (1 + q ⬝ᵥ D.E *ᵥ q + (x - D.rest q) ⬝ᵥ V *ᵥ (x - D.rest q) + price D e n)))
    (f : k → k → ℝ) {l : ℝ} (l0 : 0 ≤ l) (T : ℕ) (h : St k) (x : s → ℝ) : ∃ e, owes D J T h x e ≤ J T * (D.E * spr h).trace + J T * (l * ∑ j, f j ⬝ᵥ D.E *ᵥ f j) / 2 -
      upTo J (T + 1) / 2 * ((∑ t ∈ range (J T), (tl D (spr h) (D.E *ᵥ h.1 + D.H *ᵥ (D.L ^ (t + 1) *ᵥ (x - D.rest h.1))) + l * (∑ j, tl D (spr h) (D.E *ᵥ f j - D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j)))) + heard D (spr h) (t + 1))) /
        (D.Y ^ 2 + c * (J T * (D.E * spr h).trace * (1 + h.1 ⬝ᵥ D.E *ᵥ h.1 + (x - D.rest h.1) ⬝ᵥ V *ᵥ (x - D.rest h.1) + J T * (l * (Fintype.card k * ∑ j, f j ⬝ᵥ D.E *ᵥ f j)))))) := by
  set n := J T with hn
  set τ := (D.E * spr h).trace with hτ
  set p := ∑ j, f j ⬝ᵥ D.E *ᵥ f j with hp
  set κ : ℝ := (Fintype.card k : ℝ) with hκ
  have κ0 : 0 < κ := by rw [hκ]; exact_mod_cast Fintype.card_pos
  set a := √(l * κ) with ha
  have a2 : a ^ 2 = l * κ := Real.sq_sqrt (by positivity)
  set S := c * (n * τ * (1 + h.1 ⬝ᵥ D.E *ᵥ h.1 + (x - D.rest h.1) ⬝ᵥ V *ᵥ (x - D.rest h.1) + n * (l * (κ * p)))) with hS
  set e : Bool × k → ℕ → u → ℝ := fun b _ => D.G *ᵥ ((if b.1 then a else -a) • f b.2) with he
  have τ0 : 0 ≤ τ := wait_nn (spr_pos h)
  have fe : ∀ j, 0 ≤ f j ⬝ᵥ D.E *ᵥ f j := fun j => form_nonneg D.E_pos _
  have sg : ∀ b : Bool, (if b then a else -a) ^ 2 = l * κ := fun b => by cases b <;> simp [a2]
  have pr : ∀ b, price D (e b) n = n * (l * κ * (f b.2 ⬝ᵥ D.E *ᵥ f b.2)) := fun b => by
    simp only [price, he]
    rw [sum_const, card_range, nsmul_eq_mul, ← D.E_form, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← sg b.1]; ring
  have S0 : 0 ≤ S := by
    have := form_nonneg D.E_pos h.1; have := form_nonneg hV (x - D.rest h.1); have : 0 ≤ p := sum_nonneg fun j _ => fe j
    positivity
  have one : ∀ b, owes D J T h x (e b) ≤ n * τ + n * (l * κ * (f b.2 ⬝ᵥ D.E *ᵥ f b.2)) / 2 - upTo J (T + 1) / 2 * (tells D (spr h) h.1 x (e b) n / (D.Y ^ 2 + S)) := fun b => by
    have h1 := left_most (D := D) (V := V) hc h x (e b) n (S := S) (by
      rw [pr, hS]
      have : l * κ * (f b.2 ⬝ᵥ D.E *ᵥ f b.2) ≤ l * (κ * p) := by
        rw [mul_assoc]; exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (single_le_sum (f := fun j => f j ⬝ᵥ D.E *ᵥ f j) (fun j _ => fe j) (mem_univ _)) κ0.le) l0
      gcongr)
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ upTo J (T + 1) / 2)
    rw [owes, pr]; linarith
  set Aₜ : ℕ → k → ℝ := fun t => D.E *ᵥ h.1 + D.H *ᵥ (D.L ^ (t + 1) *ᵥ (x - D.rest h.1)) with hA
  set B : k → ℕ → k → ℝ := fun j t => D.E *ᵥ f j - D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j)) with hB
  have te : ∀ b, tells D (spr h) h.1 x (e b) n = ∑ t ∈ range n, (tl D (spr h) (Aₜ t + (if b.1 then a else -a) • B b.2 t) + heard D (spr h) (t + 1)) := fun b => by
    refine sum_congr rfl fun t _ => ?_
    congr 2
    have : D.rest ((if b.1 then a else -a) • f b.2) = (if b.1 then a else -a) • D.rest (f b.2) := by simp only [← pull_eq, mulVec_smul]
    have h1 : D.H *ᵥ str D (e b) (t + 1) = (if b.1 then a else -a) • B b.2 t := by
      rw [he, str_held, mulVec_sub D.H, D.rest_paid, this]
      simp only [hB, mulVec_smul, smul_sub]
    rw [h1]
  have two : ∀ j t, tl D (spr h) (Aₜ t + a • B j t) + tl D (spr h) (Aₜ t + -a • B j t) = 2 * tl D (spr h) (Aₜ t) + 2 * (l * κ * tl D (spr h) (B j t)) := fun j t => by
    rw [neg_smul, ← sub_eq_add_neg, tl_both, tl_smul, a2]
  have tot : ∑ b, tells D (spr h) h.1 x (e b) n = 2 * κ * ∑ t ∈ range n, (tl D (spr h) (Aₜ t) + l * (∑ j, tl D (spr h) (B j t)) + heard D (spr h) (t + 1)) := by
    simp only [te]
    rw [sum_comm, mul_sum]
    refine sum_congr rfl fun t _ => ?_
    rw [Fintype.sum_prod_type, Fintype.sum_bool]
    simp only [ite_true, Bool.false_eq_true, ite_false]
    rw [← sum_add_distrib]
    have : ∀ j, tl D (spr h) (Aₜ t + a • B j t) + heard D (spr h) (t + 1) + (tl D (spr h) (Aₜ t + -a • B j t) + heard D (spr h) (t + 1)) = 2 * tl D (spr h) (Aₜ t) + 2 * heard D (spr h) (t + 1) + 2 * l * κ * tl D (spr h) (B j t) := fun j => by
      linarith [two j t]
    simp only [this]
    rw [sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← mul_sum]; change κ * _ + _ = _; ring
  set R := n * τ + n * (l * p) / 2 - upTo J (T + 1) / 2 * ((∑ t ∈ range n, (tl D (spr h) (Aₜ t) + l * (∑ j, tl D (spr h) (B j t)) + heard D (spr h) (t + 1))) / (D.Y ^ 2 + S)) with hR
  have sm : ∑ b, owes D J T h x (e b) ≤ ∑ _b : Bool × k, R := by
    refine (sum_le_sum fun b _ => one b).trans (le_of_eq ?_)
    have cd : ∀ r : ℝ, ∑ _b : Bool × k, r = 2 * κ * r := fun r => by
      rw [sum_const, card_univ, Fintype.card_prod, Fintype.card_bool, nsmul_eq_mul]; push_cast; rfl
    have e1 : ∑ b : Bool × k, n * (l * κ * (f b.2 ⬝ᵥ D.E *ᵥ f b.2)) / 2 = 2 * κ * (n * (l * p) / 2) := by
      rw [← sum_div, ← mul_sum, ← mul_sum, Fintype.sum_prod_type]
      simp only [sum_const, card_univ, Fintype.card_bool, nsmul_eq_mul]
      push_cast; rw [← hp]; ring
    have e2 : ∑ b, (upTo J (T + 1) : ℝ) / 2 * (tells D (spr h) h.1 x (e b) n / (D.Y ^ 2 + S)) = upTo J (T + 1) / 2 * ((∑ b, tells D (spr h) h.1 x (e b) n) / (D.Y ^ 2 + S)) := by
      rw [← mul_sum, ← sum_div]
    rw [sum_sub_distrib, sum_add_distrib, cd, cd, e1, e2, tot, hR]; ring
  obtain ⟨b, -, hb⟩ := exists_le_of_sum_le (univ_nonempty (α := Bool × k)) sm
  exact ⟨e b, hb⟩

end Lists

/-! ### Stretches that grow slowly, and what is forgotten in one -/

/-- Lengths of stretches that grow, but slower than any power of the acts done, and faster than its log. -/
structure Slowly (J : ℕ → ℕ) : Prop where
  one : ∀ T, 1 ≤ J T
  grows : Tendsto J atTop atTop
  few : ∀ a : ℕ, Tendsto (fun T => (J T : ℝ) ^ a / upTo J (T + 1)) atTop (𝓝 0)
  long : ∀ r : ℝ, 0 < r → r < 1 → Tendsto (fun T => (upTo J (T + 1) : ℝ) * r ^ J T) atTop (𝓝 0)

lemma Slowly.done {J : ℕ → ℕ} (h : Slowly J) (T : ℕ) : T ≤ upTo J T := by
  induction T with
  | zero => exact Nat.zero_le _
  | succ T ih => rw [upTo_succ]; have := h.one T; omega
lemma Slowly.pos {J : ℕ → ℕ} (h : Slowly J) (T : ℕ) : (0 : ℝ) < upTo J (T + 1) := by
  have := h.done (T + 1); exact_mod_cast (by omega : 0 < upTo J (T + 1))

section Tells
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ}

/-- A place dies away, and what it tells with it. -/
lemma dies (H : Calms D V ρ) : ∃ a : ℝ, 0 < a ∧ ∀ {C : Matrix k k ℝ} (_ : C.PosDef) (z : s → ℝ) (t : ℕ), tl D C (D.H *ᵥ (D.L ^ t *ᵥ z)) ≤ a * ρ ^ t * (D.E * C).trace ^ 2 * (z ⬝ᵥ V *ᵥ z) := by
  obtain ⟨R, _, hR⟩ := Belief.exists_factor D.E_pos.inv
  obtain ⟨a, a0, ha⟩ := held_by H.psd fun i => (R * D.H) i
  have told : ∀ z, (D.H *ᵥ z) ⬝ᵥ D.E⁻¹ *ᵥ (D.H *ᵥ z) ≤ a * (z ⬝ᵥ V *ᵥ z) := fun z => by
    refine le_trans (le_of_eq ?_) (ha z)
    rw [hR, root_form]; exact sum_congr rfl fun i _ => by rw [show R i ⬝ᵥ D.H *ᵥ z = (R *ᵥ (D.H *ᵥ z)) i from rfl, mulVec_mulVec]; rfl
  have fade : ∀ z t, (D.L ^ t *ᵥ z) ⬝ᵥ V *ᵥ (D.L ^ t *ᵥ z) ≤ ρ ^ t * (z ⬝ᵥ V *ᵥ z) := fun z t => by
    induction t with
    | zero => simp
    | succ t ih =>
      have := H.falls (D.L ^ t *ᵥ z) 0
      rw [drive, mulVec_zero, add_zero, mulVec_mulVec _ D.L, ← pow_succ', zero_dotProduct, add_zero] at this
      refine this.trans ((mul_le_mul_of_nonneg_left ih H.r0).trans (le_of_eq (by ring)))
  refine ⟨a, a0, fun {C} hC z t => ?_⟩
  have τ0 := wait_nn (D := D) hC
  refine (tl_le hC _).trans ((mul_le_mul_of_nonneg_left ((form_wait hC _).trans (mul_le_mul_of_nonneg_left ((told _).trans (mul_le_mul_of_nonneg_left (fade z t) a0.le)) τ0)) τ0).trans (le_of_eq (by ring)))

lemma tl_near {C : Matrix k k ℝ} (y z : k → ℝ) {δ : ℝ} (hδ : 0 < δ) : (1 - δ) * tl D C y - 1 / δ * tl D C z ≤ tl D C (y + z) := by
  have h := tl_nn (D := D) C (δ • y + z)
  have e1 : ∀ a b : k → ℝ, tl D C (a + b) = tl D C a + 2 * ((C *ᵥ a) ⬝ᵥ D.E *ᵥ (C *ᵥ b)) + tl D C b := fun a b => by
    simp only [tl, mulVec_add, add_dotProduct, dotProduct_add]; rw [symm_form D.E_pos (C *ᵥ b)]; ring
  rw [e1, tl_smul, mulVec_smul, smul_dotProduct, smul_eq_mul] at h
  rw [e1]
  have : 0 ≤ (δ ^ 2 * tl D C y + 2 * (δ * ((C *ᵥ y) ⬝ᵥ D.E *ᵥ (C *ᵥ z))) + tl D C z) / δ := div_nonneg h hδ.le
  have e : (δ ^ 2 * tl D C y + 2 * (δ * ((C *ᵥ y) ⬝ᵥ D.E *ᵥ (C *ᵥ z))) + tl D C z) / δ = δ * tl D C y + 2 * ((C *ᵥ y) ⬝ᵥ D.E *ᵥ (C *ᵥ z)) + 1 / δ * tl D C z := by field_simp
  rw [e] at this; linarith [tl_nn (D := D) C z]

/-- **In a long stretch nearly every place tells what it would at rest.** What is forgotten first, `ξ`, is small against any power of the acts done. -/
theorem tells_late (H : Calms D V ρ) (hJ : Slowly J) (f : k → k → ℝ) (t0 : ℕ) {δ : ℝ} (hδ : 0 < δ) (δ1 : δ ≤ 1 / 2) : ∃ (ξ : ℕ → ℝ), (∀ T, 0 ≤ ξ T) ∧ Tendsto (fun T => (upTo J (T + 1) : ℝ) * ξ T) atTop (𝓝 0) ∧ ∀ᶠ T in atTop, ∀ (h : St k) (x : s → ℝ) (l : ℝ), 0 ≤ l →
    J T * ((1 - 2 * δ) * (tl D (spr h) (D.E *ᵥ h.1) + l * (∑ j, tl D (spr h) (D.E *ᵥ f j)) + heard D (spr h) t0) - ξ T * (D.E * spr h).trace ^ 2 * ((x - D.rest h.1) ⬝ᵥ V *ᵥ (x - D.rest h.1) + l)) ≤
      ∑ t ∈ range (J T), (tl D (spr h) (D.E *ᵥ h.1 + D.H *ᵥ (D.L ^ (t + 1) *ᵥ (x - D.rest h.1))) + l * (∑ j, tl D (spr h) (D.E *ᵥ f j - D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j)))) + heard D (spr h) (t + 1)) := by
  obtain ⟨a, a0, ha⟩ := dies H
  obtain ⟨M, hM⟩ := exists_nat_gt (1 / δ)
  have M0 : (0 : ℝ) < M := (by positivity : (0 : ℝ) < 1 / δ).trans hM
  have M1 : 0 < M := by exact_mod_cast M0
  set r := max ρ (1 / 2) with hr
  have r0 : 0 < r := lt_max_of_lt_right (by norm_num)
  have r1 : r < 1 := max_lt H.r1 (by norm_num)
  set r' := r ^ (1 / (M : ℝ)) with hr'
  have r'0 : 0 < r' := Real.rpow_pos_of_pos r0 _
  have r'1 : r' < 1 := Real.rpow_lt_one r0.le r1 (by positivity)
  have r'M : r' ^ M = r := by rw [hr', ← Real.rpow_natCast, ← Real.rpow_mul r0.le, one_div_mul_cancel M0.ne', Real.rpow_one]
  set B := 1 + ∑ j, D.rest (f j) ⬝ᵥ V *ᵥ D.rest (f j) with hB
  have B1 : 1 ≤ B := by have : 0 ≤ ∑ j, D.rest (f j) ⬝ᵥ V *ᵥ D.rest (f j) := sum_nonneg fun j _ => form_nonneg H.psd _; linarith
  set A := a * B / δ / r' ^ M with hA
  have A0 : 0 ≤ A := by positivity
  refine ⟨fun T => A * r' ^ J T, fun T => by positivity, ?_, ?_⟩
  · have := (hJ.long r' r'0 r'1).const_mul A
    rw [mul_zero] at this
    exact this.congr fun T => by ring
  filter_upwards [hJ.grows.eventually_ge_atTop (M * t0)] with T hT h x l l0
  set n := J T with hn
  set t1 := n / M with ht1
  have h01 : t0 ≤ t1 := (Nat.le_div_iff_mul_le M1).2 (by rw [mul_comm]; exact hT)
  have h1n : t1 ≤ n := Nat.div_le_self _ _
  have late : ρ ^ t1 ≤ r' ^ n / r' ^ M := by
    calc ρ ^ t1 ≤ r ^ t1 := pow_le_pow_left₀ H.r0 (le_max_left _ _) _
      _ = r' ^ (M * t1) := by rw [pow_mul, r'M]
      _ ≤ _ := by
        rw [le_div_iff₀ (by positivity), ← pow_add]
        refine pow_le_pow_of_le_one r'0.le r'1.le ?_
        have := Nat.div_add_mod n M; have := Nat.mod_lt n M1; rw [ht1]; omega
  set C := spr h with hC
  have pC : C.PosDef := spr_pos h
  set τ := (D.E * C).trace with hτ
  set z := x - D.rest h.1 with hz
  have τ0 : 0 ≤ τ := wait_nn pC
  have v0 : 0 ≤ z ⬝ᵥ V *ᵥ z := form_nonneg H.psd _
  set X := tl D C (D.E *ᵥ h.1) + l * (∑ j, tl D C (D.E *ᵥ f j)) + heard D C t0 with hX
  have X0 : 0 ≤ X := add_nonneg (add_nonneg (tl_nn _ _) (mul_nonneg l0 (sum_nonneg fun _ _ => tl_nn _ _))) (heard_nn _ _)
  set Z := A * r' ^ n * τ ^ 2 * (z ⬝ᵥ V *ᵥ z + l) with hZ
  have Z0 : 0 ≤ Z := by positivity
  have die : ∀ (y : s → ℝ) (t : ℕ), t1 ≤ t → 1 / δ * tl D C (D.H *ᵥ (D.L ^ (t + 1) *ᵥ y)) ≤ A / B * r' ^ n * τ ^ 2 * (y ⬝ᵥ V *ᵥ y) := fun y t ht => by
    have y0 := form_nonneg H.psd y
    have h1 : ρ ^ (t + 1) ≤ r' ^ n / r' ^ M := (pow_le_pow_of_le_one H.r0 H.r1.le (by omega)).trans late
    calc _ ≤ 1 / δ * (a * (r' ^ n / r' ^ M) * τ ^ 2 * (y ⬝ᵥ V *ᵥ y)) := by have := ha pC y (t + 1); refine mul_le_mul_of_nonneg_left (this.trans ?_) (by positivity); gcongr
      _ = _ := by rw [hA]; field_simp
  have each : ∀ t ∈ Ico t1 n, (1 - δ) * X - Z ≤ tl D C (D.E *ᵥ h.1 + D.H *ᵥ (D.L ^ (t + 1) *ᵥ z)) + l * (∑ j, tl D C (D.E *ᵥ f j - D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j)))) + heard D C (t + 1) := fun t ht => by
    have ht := (mem_Ico.1 ht).1
    have h1 := tl_near (D := D) (C := C) (D.E *ᵥ h.1) (D.H *ᵥ (D.L ^ (t + 1) *ᵥ z)) hδ
    have h2 := die z t ht
    have h3 : ∀ j, (1 - δ) * tl D C (D.E *ᵥ f j) - A / B * r' ^ n * τ ^ 2 * (D.rest (f j) ⬝ᵥ V *ᵥ D.rest (f j)) ≤ tl D C (D.E *ᵥ f j - D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j))) := fun j => by
      have h4 := tl_near (D := D) (C := C) (D.E *ᵥ f j) (-(D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j)))) hδ
      have e : tl D C (-(D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j)))) = tl D C (D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j))) := by
        have := tl_smul (D := D) C (-1) (D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j)))
        rw [neg_one_smul] at this; rw [this]; ring
      rw [e, ← sub_eq_add_neg] at h4
      linarith [die (D.rest (f j)) t ht]
    have h4 := sum_le_sum fun j (_ : j ∈ univ) => h3 j
    rw [sum_sub_distrib, ← mul_sum, ← mul_sum] at h4
    have h5 := mul_le_mul_of_nonneg_left h4 l0
    have h6 := heard_mono (D := D) C (by omega : t0 ≤ t + 1)
    have h7 := heard_nn (D := D) C t0
    have AB : 0 ≤ A / B * r' ^ n * τ ^ 2 := by positivity
    have h8 : A / B * r' ^ n * τ ^ 2 * (z ⬝ᵥ V *ᵥ z) ≤ A * r' ^ n * τ ^ 2 * (z ⬝ᵥ V *ᵥ z) := by
      have : A / B ≤ A := div_le_self A0 B1
      gcongr
    have h9 : l * (A / B * r' ^ n * τ ^ 2 * ∑ j, D.rest (f j) ⬝ᵥ V *ᵥ D.rest (f j)) ≤ A * r' ^ n * τ ^ 2 * l := by
      have : A * r' ^ n * τ ^ 2 * l = l * (A / B * r' ^ n * τ ^ 2 * B) := by field_simp
      rw [this]; exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith) AB) l0
    have h10 : δ * heard D C t0 ≥ 0 := by positivity
    rw [hX, hZ]; nlinarith
  have s1 := sum_le_sum each
  rw [sum_const, Nat.card_Ico, nsmul_eq_mul, Nat.cast_sub h1n] at s1
  have s2 := sum_le_sum_of_subset_of_nonneg (f := fun t => tl D C (D.E *ᵥ h.1 + D.H *ᵥ (D.L ^ (t + 1) *ᵥ z)) + l * (∑ j, tl D C (D.E *ᵥ f j - D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j)))) + heard D C (t + 1)) (s := Ico t1 n) (t := range n) (fun t ht => mem_range.2 (mem_Ico.1 ht).2) fun t _ _ => add_nonneg (add_nonneg (tl_nn _ _) (mul_nonneg l0 (sum_nonneg fun _ _ => tl_nn _ _))) (heard_nn _ _)
  refine le_trans ?_ (s1.trans s2)
  have m1 : (t1 : ℝ) ≤ δ * n := by
    have h1 : (t1 : ℝ) ≤ n / M := Nat.cast_div_le
    have h2 : (n : ℝ) / M ≤ δ * n := by rw [div_le_iff₀ M0]; have := (div_lt_iff₀ hδ).1 hM; have : (0 : ℝ) ≤ n := Nat.cast_nonneg _; nlinarith
    exact h1.trans h2
  have n0 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  have t10 : (0 : ℝ) ≤ t1 := Nat.cast_nonneg _
  change n * ((1 - 2 * δ) * X - Z) ≤ _
  have k1 : (n - t1 : ℝ) * ((1 - δ) * X - Z) = (n - t1) * (1 - δ) * X - (n - t1) * Z := by ring
  rw [k1]
  have k2 : n * (1 - 2 * δ) ≤ (n - t1 : ℝ) * (1 - δ) := by nlinarith
  have k3 := mul_le_mul_of_nonneg_right k2 X0
  have k4 : (n - t1 : ℝ) * Z ≤ n * Z := mul_le_mul_of_nonneg_right (by linarith) Z0
  linarith

end Tells

/-! ### Two kinds of start: rough and fine -/

section Starts
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ}

lemma rows_sum (F X : Matrix k k ℝ) : ∑ j, F j ⬝ᵥ X *ᵥ F j = (X * (Fᵀ * F)).trace := by
  rw [← Matrix.mul_assoc, trace_mul_comm, trace]
  exact sum_congr rfl fun i _ => by rw [diag_apply, ← Matrix.mul_assoc, Matrix.mul_apply, ]; simp only [dotProduct, mulVec, Matrix.mul_apply, transpose_apply, mul_sum, sum_mul]; rw [sum_comm]; exact sum_congr rfl fun a _ => sum_congr rfl fun b _ => by ring

lemma sand (C : Matrix k k ℝ) (y : k → ℝ) : (D.E *ᵥ y) ⬝ᵥ C *ᵥ (D.E *ᵥ y) = y ⬝ᵥ (D.E * C * D.E) *ᵥ y := by
  rw [← mulVec_mulVec, ← mulVec_mulVec, symm_form D.E_pos (C *ᵥ (D.E *ᵥ y)) y]; exact dotProduct_comm _ _

/-- What strays tell, by how much isn't known of where they rest. -/
lemma tells_least (C : Matrix k k ℝ) (f : k → k → ℝ) : (∑ j, (D.E *ᵥ f j) ⬝ᵥ C *ᵥ (D.E *ᵥ f j)) ^ 2 ≤ (∑ j, f j ⬝ᵥ D.E *ᵥ f j) * ∑ j, tl D C (D.E *ᵥ f j) := by
  have one : ∀ j, ((D.E *ᵥ f j) ⬝ᵥ C *ᵥ (D.E *ᵥ f j)) ^ 2 ≤ (f j ⬝ᵥ D.E *ᵥ f j) * tl D C (D.E *ᵥ f j) := fun j => by
    have := form_sq_le D.E_pos (f j) (C *ᵥ (D.E *ᵥ f j))
    rwa [symm_form D.E_pos, dotProduct_comm] at this
  exact sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun j _ => form_nonneg D.E_pos _) (fun j _ => tl_nn _ _) fun j _ => one j

/-- A share of what is done goes with any power of a stretch. -/
lemma Slowly.done_small (hJ : Slowly J) (a : ℕ) (c : ℝ) {η : ℝ} (hη : 0 < η) : ∀ᶠ T in atTop, c * ((J T : ℝ) ^ a / upTo J (T + 1)) ≤ η := by
  have := (hJ.few a).const_mul c
  rw [mul_zero] at this
  exact (this.eventually (gt_mem_nhds hη)).mono fun _ h => h.le

/-- What is far off and what is held large. -/
noncomputable def big (D : Slow s u k O) (V : Matrix s s ℝ) (q : k → ℝ) (x : s → ℝ) : ℝ := 1 + q ⬝ᵥ D.E *ᵥ q + (x - D.rest q) ⬝ᵥ V *ᵥ (x - D.rest q)

lemma big_one (hV : V.PosDef) (q x) : 1 ≤ big D V q x := by
  have := form_nonneg D.E_pos q; have := form_nonneg hV (x - D.rest q); rw [big]; linarith

/-- To stray in nothing loses no more than what isn't known. -/
lemma owes_still [Nonempty k] (H : Calms D V ρ) (T : ℕ) (h : St k) (x : s → ℝ) : ∃ e, owes D J T h x e ≤ J T * (D.E * spr h).trace := by
  obtain ⟨c, c0, hc⟩ := heard_most H
  obtain ⟨e, he⟩ := held_lists (J := J) c0.le H.psd hc (fun _ => 0) (l := 0) le_rfl T h x
  refine ⟨e, he.trans ?_⟩
  have hY := D.hY
  have τ0 := wait_nn (D := D) (spr_pos h)
  have b := big_one (D := D) H.psd h.1 x
  rw [big] at b
  have : 0 ≤ (upTo J (T + 1) : ℝ) / 2 * ((∑ t ∈ range (J T), (tl D (spr h) (D.E *ᵥ h.1 + D.H *ᵥ (D.L ^ (t + 1) *ᵥ (x - D.rest h.1))) + 0 * (∑ j : k, tl D (spr h) (D.E *ᵥ (0 : k → ℝ) - D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (0 : k → ℝ)))) + heard D (spr h) (t + 1))) /
        (D.Y ^ 2 + c * (J T * (D.E * spr h).trace * (1 + h.1 ⬝ᵥ D.E *ᵥ h.1 + (x - D.rest h.1) ⬝ᵥ V *ᵥ (x - D.rest h.1) + J T * (0 * (Fintype.card k * ∑ j : k, (0 : k → ℝ) ⬝ᵥ D.E *ᵥ (0 : k → ℝ))))))) := by
    refine mul_nonneg (by positivity) (div_nonneg (sum_nonneg fun t _ => ?_) ?_)
    · rw [zero_mul, add_zero]; exact add_nonneg (tl_nn _ _) (heard_nn _ _)
    · rw [zero_mul, mul_zero, add_zero]; positivity
  linarith

set_option maxHeartbeats 1000000 in
/-- **A rough start**: much isn't known, or much is held, or the place is far off. Then some list owes next to nothing, but where `v` is held large by the acts done; that is rare. -/
theorem rough [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) {d δ κ : ℝ} (hδ : 0 < δ) (hκ : 0 < κ) : ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ T in atTop, ∀ (h : St k) (x : s → ℝ), δ ≤ J T * (D.E * spr h).trace * big D V h.1 x →
    ∃ e, owes D J T h x e ≤ κ * exc D V d h.1 x + C * ((J T : ℝ) ^ 3 / upTo J (T + 1) * √((J T : ℝ) ^ 3 / upTo J (T + 1))) * (h.1 ⬝ᵥ D.E *ᵥ h.1) ^ 2 := by
  have hY := D.hY
  obtain ⟨c, c0, hc⟩ := heard_most H
  obtain ⟨F, _, hF⟩ := Belief.exists_factor D.E_pos.inv
  set K : ℝ := (Fintype.card k : ℝ) with hK
  have K1 : 1 ≤ K := by rw [hK]; exact_mod_cast Fintype.card_pos
  have K0 : 0 < K := by linarith
  have hp : ∑ j, F j ⬝ᵥ D.E *ᵥ F j = K := by rw [rows_sum, ← hF, mul_nonsing_inv _ D.E_unit, trace_one]
  have hτ : ∀ C : Matrix k k ℝ, ∑ j, (D.E *ᵥ F j) ⬝ᵥ C *ᵥ (D.E *ᵥ F j) = (D.E * C).trace := fun C => by
    refine (sum_congr rfl fun j _ => sand C (F j)).trans ?_
    rw [rows_sum, ← hF, Matrix.mul_assoc, mul_nonsing_inv _ D.E_unit, Matrix.mul_one]
  obtain ⟨ξ, ξ0, ξs, late⟩ := tells_late H hJ (fun j => F j) 0 (δ := 1 / 4) (by norm_num) (by norm_num)
  set C₁ := D.Y ^ 2 / δ + c * (1 + K * K) with hC₁
  have C10 : 0 < C₁ := by positivity
  set c₃ := 1 / (4 * K * C₁) with hc₃
  have c30 : 0 < c₃ := by positivity
  set C₂ := 2 * K / c₃ with hC₂
  have C20 : 0 < C₂ := by positivity
  refine ⟨16 * C₂ * √(C₂ / δ), by positivity, ?_⟩
  filter_upwards [late, ξs.eventually (gt_mem_nhds (by positivity : 0 < 1 / (8 * K))), hJ.done_small 2 (4 / c₃) one_pos, hJ.done_small 3 (2 * C₂) hκ, hJ.done_small 3 (C₂ * (16 * (1 + d) ^ 2)) (half_pos hδ)] with T late hξ s1 s2 s3 h x hbig
  set n := (J T : ℝ) with hn
  set N := (upTo J (T + 1) : ℝ) with hN
  have n1 : 1 ≤ n := by rw [hn]; exact_mod_cast hJ.one T
  have N0 : 0 < N := hJ.pos T
  have N1 : 1 ≤ N := by have := hJ.done (T + 1); rw [hN]; exact_mod_cast (by omega : 1 ≤ upTo J (T + 1))
  set τ := (D.E * spr h).trace with hτd
  set R := big D V h.1 x with hR
  set Q := h.1 ⬝ᵥ D.E *ᵥ h.1 with hQ
  set v := (x - D.rest h.1) ⬝ᵥ V *ᵥ (x - D.rest h.1) with hv
  have eR : R = 1 + Q + v := rfl
  have Q0 : 0 ≤ Q := form_nonneg D.E_pos _
  have v0 : 0 ≤ v := form_nonneg H.psd _
  have R1 : 1 ≤ R := by linarith
  have R0 : 0 < R := by linarith
  have τ0 : 0 < τ := by
    by_contra hn'
    have : τ = 0 := le_antisymm (not_lt.1 hn') (wait_nn (spr_pos h))
    rw [this, mul_zero, zero_mul] at hbig; linarith
  set y := n ^ 3 / N with hy
  have y0 : 0 ≤ y := by positivity
  have ξ1 : ξ T ≤ 1 / (8 * K) := by have := mul_le_mul_of_nonneg_right N1 (ξ0 T); linarith
  have rare0 : 0 ≤ 16 * C₂ * √(C₂ / δ) * (y * √y) * Q ^ 2 := by positivity
  have ex0 := mul_nonneg hκ.le (exc_nn (D := D) (V := V) d h.1 x)
  rcases le_or_gt (2 * K * n ^ 2 / (c₃ * N) * R) τ with hτR | hτR
  · obtain ⟨e, he⟩ := held_lists (J := J) c0.le H.psd hc (fun j => F j) R0.le T h x
    refine ⟨e, he.trans (le_trans ?_ (add_nonneg ex0 rare0))⟩
    have hl := late h x R R0.le
    rw [← hn, ← hτd, ← hQ, ← hv] at *
    rw [hp]
    set tot := ∑ t ∈ range (J T), (tl D (spr h) (D.E *ᵥ h.1 + D.H *ᵥ (D.L ^ (t + 1) *ᵥ (x - D.rest h.1))) + R * (∑ j, tl D (spr h) (D.E *ᵥ F j - D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (F j)))) + heard D (spr h) (t + 1)) with htot
    have T2 : τ ^ 2 / K ≤ ∑ j, tl D (spr h) (D.E *ᵥ F j) := by
      have := tells_least (D := D) (spr h) (fun j => F j)
      rw [hτ, hp] at this; rw [div_le_iff₀ K0]; linarith
    have t1 : n * (R * τ ^ 2 / (4 * K)) ≤ tot := by
      refine le_trans (mul_le_mul_of_nonneg_left ?_ (by linarith)) hl
      have h1 := tl_nn (D := D) (spr h) (D.E *ᵥ h.1)
      have h2 := heard_nn (D := D) (spr h) 0
      have h3 := mul_le_mul_of_nonneg_left T2 R0.le
      have h4 : ξ T * τ ^ 2 * (v + R) ≤ 1 / (8 * K) * τ ^ 2 * (2 * R) := by gcongr; linarith
      have e1 : 1 / (8 * K) * τ ^ 2 * (2 * R) = R * (τ ^ 2 / K) / 4 := by field_simp; ring
      have e2 : R * τ ^ 2 / (4 * K) = R * (τ ^ 2 / K) / 4 := by field_simp
      rw [e2]; rw [e1] at h4; linarith
    set S := c * (n * τ * (1 + Q + v + n * (R * (K * K)))) with hS
    have S0 : 0 ≤ S := by positivity
    have sS : D.Y ^ 2 + S ≤ C₁ * (n ^ 2 * τ * R) := by
      have h1 : n * τ * R ≤ n ^ 2 * τ * R := by have := mul_le_mul_of_nonneg_right n1 (by positivity : 0 ≤ n * τ * R); linarith
      have h2 : D.Y ^ 2 ≤ D.Y ^ 2 / δ * (n ^ 2 * τ * R) := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hδ]; exact mul_le_mul_of_nonneg_left (hbig.trans h1) (sq_nonneg _)
      have h3 : S ≤ c * (1 + K * K) * (n ^ 2 * τ * R) := by
        rw [hS, ← eR, mul_assoc c]; refine mul_le_mul_of_nonneg_left ?_ c0.le; linarith
      rw [hC₁]; linarith
    have t2 : c₃ * τ / n ≤ tot / (D.Y ^ 2 + S) := by
      rw [le_div_iff₀ (by positivity)]
      refine (mul_le_mul_of_nonneg_left sS (by positivity)).trans (le_trans (le_of_eq ?_) t1)
      rw [hc₃]; field_simp
    have t3 := mul_le_mul_of_nonneg_left t2 (by positivity : 0 ≤ N / 2)
    have t4 : n * τ ≤ N / 4 * (c₃ * τ / n) := by
      have : 4 / c₃ * (n ^ 2 / N) = 4 * n ^ 2 / (c₃ * N) := by field_simp
      rw [this, div_le_one (by positivity)] at s1
      rw [show N / 4 * (c₃ * τ / n) = (c₃ * N) * τ / (4 * n) by ring, le_div_iff₀ (by positivity)]
      have := mul_le_mul_of_nonneg_right s1 τ0.le; linarith
    have t5 : n * (R * K) / 2 ≤ N / 4 * (c₃ * τ / n) := by
      have := mul_le_mul_of_nonneg_left hτR (by positivity : 0 ≤ N / 4 * (c₃ / n))
      refine le_trans (le_of_eq ?_) (this.trans (le_of_eq (by ring)))
      field_simp; ring
    linarith
  · obtain ⟨e, he⟩ := owes_still (J := J) H T h x
    refine ⟨e, he.trans ?_⟩
    rw [← hn, ← hτd]
    have h1 : n * τ ≤ C₂ * y * R := by
      refine (mul_le_mul_of_nonneg_left hτR.le (by linarith)).trans (le_of_eq ?_); rw [hC₂, hy]; field_simp
    have h2 : δ ≤ C₂ * y * R ^ 2 := by have := mul_le_mul_of_nonneg_right h1 R0.le; linarith
    rcases le_or_gt (R / 2) (exc D V d h.1 x) with hx | hx
    · refine h1.trans (le_trans ?_ (le_add_of_nonneg_right rare0))
      have h3 := mul_le_mul_of_nonneg_left hx (by positivity : 0 ≤ 2 * C₂ * y)
      have h4 := mul_le_mul_of_nonneg_right s2 (exc_nn (D := D) (V := V) d h.1 x)
      linarith
    · have hvd : v ≤ exc D V d h.1 x + d := by have := le_max_left (v - d) 0; rw [exc]; linarith
      have hQd : 1 + d < Q := by
        by_contra hq
        have : R ≤ 4 * (1 + d) := by linarith [not_lt.1 hq]
        have h3 : R ^ 2 ≤ 16 * (1 + d) ^ 2 := by have := pow_le_pow_left₀ R0.le this 2; linarith
        have := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ C₂ * y)
        linarith
      have hRQ : R ≤ 4 * Q := by linarith
      have h3 : 1 ≤ 4 * √(C₂ / δ) * √y * Q := by
        have h4 : (√(C₂ / δ) * √y) ^ 2 = C₂ / δ * y := by rw [mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt y0]
        have h5 : (1 : ℝ) ^ 2 ≤ (4 * √(C₂ / δ) * √y * Q) ^ 2 := by
          have : (4 * √(C₂ / δ) * √y * Q) ^ 2 = 16 * (C₂ / δ * y) * Q ^ 2 := by rw [← h4]; ring
          rw [this]
          have h6 : R ^ 2 ≤ 16 * Q ^ 2 := by have := pow_le_pow_left₀ R0.le hRQ 2; linarith
          have h7 := h2.trans (mul_le_mul_of_nonneg_left h6 (by positivity : 0 ≤ C₂ * y))
          rw [show 16 * (C₂ / δ * y) * Q ^ 2 = C₂ * y * (16 * Q ^ 2) / δ by ring, one_pow, le_div_iff₀ hδ]; linarith
        exact le_of_sq_le_sq h5 (by positivity)
      refine h1.trans (le_trans ?_ (le_add_of_nonneg_left ex0))
      have h4 := mul_le_mul_of_nonneg_left hRQ (by positivity : 0 ≤ C₂ * y)
      have h5 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ C₂ * y * (4 * Q))
      linarith

/-- **A fine start**: held strays of any size that isn't too large tell nearly what they would at rest, and the chance in the pay is nearly all there is to see through. -/
theorem fine [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) (f : k → k → ℝ) (t0 : ℕ) {κ : ℝ} (hκ : 0 < κ) (κ1 : κ ≤ 1) : ∃ δ : ℝ, 0 < δ ∧ ∀ᶠ T in atTop, ∀ (h : St k) (x : s → ℝ), J T * (D.E * spr h).trace * big D V h.1 x ≤ δ →
    ∀ l : ℝ, 0 ≤ l → (J T : ℝ) ^ 2 * (D.E * spr h).trace * l ≤ δ → ∃ e, owes D J T h x e ≤ J T * ((1 + κ) * (D.E * spr h).trace + l * (∑ j, f j ⬝ᵥ D.E *ᵥ f j) / 2 -
      (1 - κ) * (upTo J (T + 1) / (2 * D.Y ^ 2)) * (tl D (spr h) (D.E *ᵥ h.1) + l * (∑ j, tl D (spr h) (D.E *ᵥ f j)) + heard D (spr h) t0)) := by
  have hY := D.hY
  obtain ⟨c, c0, hc⟩ := heard_most H
  obtain ⟨ξ, ξ0, ξs, late⟩ := tells_late H hJ f t0 (δ := κ / 8) (by positivity) (by linarith)
  set p := ∑ j, f j ⬝ᵥ D.E *ᵥ f j with hp
  have p0 : 0 ≤ p := sum_nonneg fun j _ => form_nonneg D.E_pos _
  set K : ℝ := (Fintype.card k : ℝ) with hK
  have K0 : 0 ≤ K := Nat.cast_nonneg _
  set c' := c * (1 + K * p) with hc'
  have c'0 : 0 < c' := by positivity
  set δ := min 1 (κ / 2 * D.Y ^ 2 / c') with hδ
  have δ0 : 0 < δ := lt_min one_pos (by positivity)
  refine ⟨δ, δ0, ?_⟩
  filter_upwards [late, ξs.eventually (gt_mem_nhds (by positivity : 0 < κ * D.Y ^ 2))] with T late hξ h x hs l l0 hl
  obtain ⟨e, he⟩ := held_lists (J := J) c0.le H.psd hc f l0 T h x
  refine ⟨e, he.trans ?_⟩
  have hl' := late h x l l0
  set n := (J T : ℝ) with hn
  set N := (upTo J (T + 1) : ℝ) with hN
  have n1 : 1 ≤ n := by rw [hn]; exact_mod_cast hJ.one T
  have N0 : 0 < N := hJ.pos T
  set τ := (D.E * spr h).trace with hτd
  have τ0 : 0 ≤ τ := wait_nn (spr_pos h)
  set Q := h.1 ⬝ᵥ D.E *ᵥ h.1 with hQ
  set v := (x - D.rest h.1) ⬝ᵥ V *ᵥ (x - D.rest h.1) with hv
  have eR : big D V h.1 x = 1 + Q + v := rfl
  rw [eR] at hs
  have Q0 : 0 ≤ Q := form_nonneg D.E_pos _
  have v0 : 0 ≤ v := form_nonneg H.psd _
  set X := tl D (spr h) (D.E *ᵥ h.1) + l * (∑ j, tl D (spr h) (D.E *ᵥ f j)) + heard D (spr h) t0 with hX
  have X0 : 0 ≤ X := add_nonneg (add_nonneg (tl_nn _ _) (mul_nonneg l0 (sum_nonneg fun _ _ => tl_nn _ _))) (heard_nn _ _)
  rw [← hp, ← hK] at *
  set tot := ∑ t ∈ range (J T), (tl D (spr h) (D.E *ᵥ h.1 + D.H *ᵥ (D.L ^ (t + 1) *ᵥ (x - D.rest h.1))) + l * (∑ j, tl D (spr h) (D.E *ᵥ f j - D.H *ᵥ (D.L ^ (t + 1) *ᵥ D.rest (f j)))) + heard D (spr h) (t + 1)) with htot
  set S := c * (n * τ * (1 + Q + v + n * (l * (K * p)))) with hS
  have S0 : 0 ≤ S := by positivity
  have sS : S ≤ κ / 2 * D.Y ^ 2 := by
    have h1 : S ≤ c' * δ := by
      rw [hS, hc']
      have : n * τ * (1 + Q + v + n * (l * (K * p))) = n * τ * (1 + Q + v) + n ^ 2 * τ * l * (K * p) := by ring
      rw [this, mul_assoc c (1 + K * p)]; refine mul_le_mul_of_nonneg_left ?_ c0.le
      have := mul_le_mul_of_nonneg_right hl (mul_nonneg K0 p0); linarith
    have h2 := mul_le_mul_of_nonneg_left (min_le_right 1 (κ / 2 * D.Y ^ 2 / c')) c'0.le
    have h3 : c' * (κ / 2 * D.Y ^ 2 / c') = κ / 2 * D.Y ^ 2 := by field_simp
    linarith
  have small : τ * (v + l) ≤ 2 := by
    have d1 : δ ≤ 1 := min_le_left _ _
    have h1 : τ * v ≤ n * τ * (1 + Q + v) := by
      have a1 : τ * v ≤ n * (τ * v) := le_mul_of_one_le_left (by positivity) n1
      have a2 : 0 ≤ n * τ * (1 + Q) := by positivity
      nlinarith
    have h2 : τ * l ≤ n ^ 2 * τ * l := by
      have a1 : 1 ≤ n ^ 2 := one_le_pow₀ n1
      have := le_mul_of_one_le_left (by positivity : 0 ≤ τ * l) a1; linarith
    linarith
  have Y2 : 0 < D.Y ^ 2 := by positivity
  have t1 : n * ((1 - κ) * X / D.Y ^ 2 - ξ T * τ * 2 / D.Y ^ 2) ≤ tot / (D.Y ^ 2 + S) := by
    rw [le_div_iff₀ (by positivity)]
    refine le_trans ?_ hl'
    rw [mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (by linarith)
    have k1 : ξ T * τ ^ 2 * (v + l) ≤ ξ T * τ * 2 := by
      have := mul_le_mul_of_nonneg_left small (mul_nonneg (ξ0 T) τ0); linarith
    have k2 : ξ T * τ * 2 ≤ ξ T * τ * 2 / D.Y ^ 2 * (D.Y ^ 2 + S) := by
      rw [div_mul_eq_mul_div, le_div_iff₀ Y2]; exact mul_le_mul_of_nonneg_left (by linarith) (by have := ξ0 T; positivity)
    have k3 : (1 - κ) * X / D.Y ^ 2 * (D.Y ^ 2 + S) ≤ (1 - 2 * (κ / 8)) * X := by
      have a1 : (D.Y ^ 2 + S) / D.Y ^ 2 ≤ 1 + κ / 2 := by rw [div_le_iff₀ Y2]; linarith
      have a2 : (1 - κ) * ((D.Y ^ 2 + S) / D.Y ^ 2) ≤ 1 - 2 * (κ / 8) := by
        have := mul_le_mul_of_nonneg_left a1 (by linarith : 0 ≤ 1 - κ); nlinarith [sq_nonneg κ]
      have := mul_le_mul_of_nonneg_right a2 X0
      calc _ = (1 - κ) * ((D.Y ^ 2 + S) / D.Y ^ 2) * X := by ring
        _ ≤ _ := this
    rw [sub_mul]; linarith
  have t2 := mul_le_mul_of_nonneg_left t1 (by positivity : 0 ≤ N / 2)
  have t3 : N / 2 * (n * (ξ T * τ * 2 / D.Y ^ 2)) ≤ n * (κ * τ) := by
    have : N / 2 * (n * (ξ T * τ * 2 / D.Y ^ 2)) = n * (N * ξ T / D.Y ^ 2 * τ) := by ring
    rw [this]
    refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right ?_ τ0) (by linarith)
    rw [div_le_iff₀ Y2]; exact hξ.le
  have e1 : N / 2 * (n * ((1 - κ) * X / D.Y ^ 2 - ξ T * τ * 2 / D.Y ^ 2)) = n * ((1 - κ) * (N / (2 * D.Y ^ 2)) * X) - N / 2 * (n * (ξ T * τ * 2 / D.Y ^ 2)) := by field_simp
  rw [e1] at t2
  linarith
end Starts

/-! ### What the kicks tell by themselves -/

section Kicks
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ}

/-- **What `t` acts' kicks reach**, carried along the settled rule. -/
noncomputable def kicks (D : Slow s u k O) (t : ℕ) : Matrix k k ℝ := ∑ i ∈ range t, ∑ o, (1 / (Fintype.card O : ℝ)) • vecMulVec (D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) (D.H *ᵥ (D.L ^ i *ᵥ D.κ o))

lemma kicks_form (t : ℕ) (x : k → ℝ) : x ⬝ᵥ kicks D t *ᵥ x = ∑ i ∈ range t, lot fun o => (x ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) ^ 2 := by
  rw [kicks, sum_mulVec, dotProduct_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_mulVec, dotProduct_sum, lot]
  refine sum_congr rfl fun o _ => ?_
  rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, dotProduct_smul]; simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, smul_eq_mul]
  rw [dotProduct_comm (D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) x]; ring

lemma kicks_symm (t : ℕ) : (kicks D t)ᵀ = kicks D t := by
  rw [kicks, transpose_sum]; refine sum_congr rfl fun i _ => ?_
  rw [transpose_sum]; exact sum_congr rfl fun o _ => by rw [transpose_smul, transpose_vecMulVec]

lemma kicks_nn (t : ℕ) (x : k → ℝ) : 0 ≤ x ⬝ᵥ kicks D t *ᵥ x := by rw [kicks_form]; exact sum_nonneg fun _ _ => lot_nonneg fun _ => sq_nonneg _

lemma heard_rows {g : k → k → ℝ} (hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) {C : Matrix k k ℝ} (hC : C.PosDef) (t : ℕ) : heard D C t = ∑ a, (C *ᵥ g a) ⬝ᵥ kicks D t *ᵥ (C *ᵥ g a) := by
  simp only [kicks_form, heard]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [← lot_sum]; congr 1; funext o
  rw [tl_rows hg hC]; exact sum_congr rfl fun a _ => by rw [dotProduct_comm (C *ᵥ g a), ]

/-- **Every body has its missed directions, and some number of acts whose kicks tell of all the others.** -/
theorem missed_kicks (D : Slow s u k O) : ∃ (m : ℕ) (P : Matrix k k ℝ) (t0 : ℕ) (β : ℝ), m ≤ Fintype.card k ∧ Missed D P m ∧ 0 < β ∧ ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x := by
  obtain ⟨m, P, hm, hP, lit⟩ := missed_any D
  obtain ⟨r, c, hc, top, long, -⟩ := long_hold D one_pos
  obtain ⟨b, b0, hb⟩ := lit r c hc.one top long
  set ν := ∑ j ∈ range (r + 1), c j ^ 2 with hν
  have ν0 : 0 < ν := fades_pos hc.one
  refine ⟨m, P, r + 1, b / ((r + 1) * ν), hm, hP, by positivity, fun x => ?_⟩
  have h1 := hb x
  have W1 : x ⬝ᵥ (D.as hc.one).W *ᵥ x ≤ ((r + 1) * ν) * (x ⬝ᵥ kicks D (r + 1) *ᵥ x) := by
    rw [W_form]
    have e1 : ∀ ω, x ⬝ᵥ (D.as hc.one).κ ω = (D.Hᵀ *ᵥ x) ⬝ᵥ D.shook c (r + 1) ω := fun ω => by
      change x ⬝ᵥ D.H *ᵥ D.shook c (r + 1) ω = _; rw [dotProduct_mulVec, ← mulVec_transpose]
    simp only [e1]
    rw [shook_sq]
    have e2 : ∀ j : Fin (r + 1), (lot fun o => ((D.Hᵀ *ᵥ x) ⬝ᵥ D.carry (fun l => c (j + l)) (r + 1 - j) *ᵥ D.κ o) ^ 2) ≤ ν * (x ⬝ᵥ kicks D (r + 1) *ᵥ x) := fun j => by
      have hj := j.2
      have e3 : ∀ o, ((D.Hᵀ *ᵥ x) ⬝ᵥ D.carry (fun l => c (j + l)) (r + 1 - j) *ᵥ D.κ o) ^ 2 ≤ ν * ∑ i ∈ range (r + 1), (x ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) ^ 2 := fun o => by
        have e4 : (D.Hᵀ *ᵥ x) ⬝ᵥ D.carry (fun l => c (j + l)) (r + 1 - j) *ᵥ D.κ o = ∑ l ∈ range (r + 1 - j), c (j + l) * (x ⬝ᵥ D.H *ᵥ (D.L ^ l *ᵥ D.κ o)) := by
          rw [Slow.carry, sum_mulVec, dotProduct_sum]
          exact sum_congr rfl fun l _ => by rw [smul_mulVec, dotProduct_smul, smul_eq_mul, dotProduct_mulVec x, ← mulVec_transpose]
        rw [e4]
        refine (sum_mul_sq_le_sq_mul_sq _ _ _).trans (mul_le_mul ?_ (sum_le_sum_of_subset_of_nonneg (range_mono (by omega)) fun _ _ _ => sq_nonneg _) (sum_nonneg fun _ _ => sq_nonneg _) ν0.le)
        have : ∑ l ∈ range (r + 1 - j), c (j + l) ^ 2 = ∑ l ∈ Ico (j : ℕ) (r + 1), c l ^ 2 := by rw [sum_Ico_eq_sum_range]
        rw [this]; exact sum_le_sum_of_subset_of_nonneg (fun l hl => mem_range.2 (mem_Ico.1 hl).2) fun _ _ _ => sq_nonneg _
      refine (lot_le e3).trans (le_of_eq ?_)
      rw [lot_mul, kicks_form]; congr 1
      rw [← lot_sum]
    refine (sum_le_sum fun j _ => e2 j).trans (le_of_eq ?_)
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; push_cast; ring
  rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
  linarith

/-- The rows of what is missed. -/
lemma missed_rows {P : Matrix k k ℝ} {m : ℝ} (hP : Missed D P m) : ∃ F : Matrix k k ℝ, Fᵀ * F = P := by
  obtain ⟨R, _, hR⟩ := Belief.exists_factor D.E_pos
  refine ⟨R * P, ?_⟩
  rw [transpose_mul, hP.symm, Matrix.mul_assoc, ← Matrix.mul_assoc Rᵀ, ← hR, ← Matrix.mul_assoc]; exact hP.proj

/-- **What isn't known is of the missed or is heard of.** `X` is the share of the missed. -/
theorem shares {P : Matrix k k ℝ} {m : ℝ} (hP : Missed D P m) {t0 : ℕ} {β : ℝ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x) {C : Matrix k k ℝ} (hC : C.PosDef) :
    ((D.E * C).trace - (D.E * C * D.E * P).trace) ^ 2 ≤ Fintype.card k / β * heard D C t0 := by
  obtain ⟨g, hg⟩ := D.eye.rows
  have hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := fun C => by rw [← hg, eye_E]
  set w : k → k → ℝ := fun a => C *ᵥ g a - P *ᵥ (D.E *ᵥ (C *ᵥ g a)) with hw
  have e1 : (D.E * C).trace - (D.E * C * D.E * P).trace = ∑ a, g a ⬝ᵥ w a := by
    have : (D.E * C * D.E * P).trace = (D.E * (P * D.E * C)).trace := by
      rw [Matrix.mul_assoc (D.E * C), Matrix.trace_mul_comm]; simp only [Matrix.mul_assoc]
    rw [this, hg, hg, ← sum_sub_distrib]
    refine sum_congr rfl fun a _ => ?_
    simp only [hw]; rw [dotProduct_sub, ← mulVec_mulVec, ← mulVec_mulVec]
  have e2 : ∀ a, w a ⬝ᵥ D.E *ᵥ w a = (C *ᵥ g a) ⬝ᵥ D.E *ᵥ (C *ᵥ g a) - (D.E *ᵥ (C *ᵥ g a)) ⬝ᵥ P *ᵥ (D.E *ᵥ (C *ᵥ g a)) := fun a => by
    simp only [hw]
    generalize C *ᵥ g a = y
    have a1 : (P *ᵥ (D.E *ᵥ y)) ⬝ᵥ D.E *ᵥ y = (D.E *ᵥ y) ⬝ᵥ P *ᵥ (D.E *ᵥ y) := dotProduct_comm _ _
    have a2 : y ⬝ᵥ D.E *ᵥ (P *ᵥ (D.E *ᵥ y)) = (D.E *ᵥ y) ⬝ᵥ P *ᵥ (D.E *ᵥ y) := move D.E_symm _ _
    have a3 : (P *ᵥ (D.E *ᵥ y)) ⬝ᵥ D.E *ᵥ (P *ᵥ (D.E *ᵥ y)) = (D.E *ᵥ y) ⬝ᵥ P *ᵥ (D.E *ᵥ y) := by
      generalize D.E *ᵥ y = z
      rw [← move hP.symm, mulVec_mulVec, mulVec_mulVec, hP.proj]
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, a1, a2, a3]; ring
  have k1 : ∑ a, g a ⬝ᵥ D.E⁻¹ *ᵥ g a = Fintype.card k := by rw [← hg, mul_nonsing_inv _ D.E_unit, trace_one]
  have one : ∀ a, (g a ⬝ᵥ w a) ^ 2 ≤ (g a ⬝ᵥ D.E⁻¹ *ᵥ g a) * (w a ⬝ᵥ D.E *ᵥ w a) := fun a => by
    have := form_sq_le D.E_pos (D.E⁻¹ *ᵥ g a) (w a)
    have e : D.E *ᵥ (D.E⁻¹ *ᵥ g a) = g a := by rw [mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec]
    rw [symm_form D.E_pos (w a), e, dotProduct_comm (w a), dotProduct_comm (D.E⁻¹ *ᵥ g a)] at this; exact this
  rw [e1]
  refine (sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun a _ => form_nonneg D.E_pos.inv _) (fun a _ => form_nonneg D.E_pos _) fun a _ => one a).trans ?_
  rw [k1, div_mul_eq_mul_div, mul_div_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
  rw [le_div_iff₀ hβ, sum_mul, heard_rows hg hC]
  exact sum_le_sum fun a _ => by rw [e2, mul_comm]; exact lit _

set_option maxHeartbeats 1000000 in
/-- **A fine start, any body**, `X` what isn't known of the missed: where `X` is large, strays held pay, or the kicks tell; where it isn't, the settled rule by itself. -/
theorem fine_split [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) {P : Matrix k k ℝ} {m : ℝ} (m0 : 0 ≤ m) (hP : Missed D P m) {t0 : ℕ} {β : ℝ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x)
    {κ : ℝ} (hκ : 0 < κ) (κ1 : κ ≤ 1 / 8) : ∃ δ C : ℝ, 0 < δ ∧ 0 ≤ C ∧ (∀ y N : ℝ, 0 < N → ∀ b, 0 ≤ b → b ≤ 4 → b * y - (1 - κ) * (N / (2 * D.Y ^ 2)) * (β / Fintype.card k * y ^ 2) ≤ C / N) ∧ ∀ᶠ T in atTop, ∀ (h : St k) (x : s → ℝ), J T * (D.E * spr h).trace * big D V h.1 x ≤ δ →
      (∃ e, owes D J T h x e ≤ J T * ((1 + κ) * (D.E * spr h).trace - (1 - κ) * (upTo J (T + 1) / (2 * D.Y ^ 2)) * (tl D (spr h) (D.E *ᵥ h.1) + heard D (spr h) t0))) ∧
      ((1 + 4 * κ) * (m * D.Y / √(upTo J (T + 1))) < (D.E * spr h * D.E * P).trace → ∃ e, owes D J T h x e ≤ J T * (C / upTo J (T + 1))) := by
  have hY := D.hY
  obtain ⟨F, hF⟩ := missed_rows hP
  obtain ⟨δ, δ0, fin⟩ := fine H hJ (fun j => F j) t0 hκ (by linarith)
  have hp : ∑ j, F j ⬝ᵥ D.E *ᵥ F j = m := by rw [rows_sum, hF, hP.many]
  have hx : ∀ C : Matrix k k ℝ, ∑ j, (D.E *ᵥ F j) ⬝ᵥ C *ᵥ (D.E *ᵥ F j) = (D.E * C * D.E * P).trace := fun C => by
    refine (sum_congr rfl fun j _ => sand C (F j)).trans ?_; rw [rows_sum, hF]
  have K0 : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  set c₄ := β / Fintype.card k with hc₄
  have c40 : 0 < c₄ := by positivity
  set a := (1 - κ) * c₄ / (2 * D.Y ^ 2) with ha
  have a0 : 0 < a := by have : 0 < 1 - κ := by linarith
                        positivity
  have sq : ∀ y N : ℝ, 0 < N → ∀ b, 0 ≤ b → b ≤ 4 → b * y - (1 - κ) * (N / (2 * D.Y ^ 2)) * (c₄ * y ^ 2) ≤ 4 / a / N := fun y N N0 b b0 b4 => by
    have e1 : (1 - κ) * (N / (2 * D.Y ^ 2)) * (c₄ * y ^ 2) = a * N * y ^ 2 := by rw [ha]; field_simp
    rw [e1]
    have h1 : b * y - a * N * y ^ 2 ≤ b ^ 2 / (4 * a) / N := by
      rw [div_div, le_div_iff₀ (by positivity)]
      nlinarith [sq_nonneg (b - 2 * a * N * y)]
    refine h1.trans ?_
    gcongr ?_ / N
    rw [div_le_div_iff₀ (by positivity) a0]
    have h2 : b ^ 2 ≤ 16 := by nlinarith
    have := mul_le_mul_of_nonneg_right h2 a0.le; linarith
  refine ⟨δ, 4 / a, δ0, by positivity, sq, ?_⟩
  filter_upwards [fin, hJ.done_small 2 (16 * m * D.Y ^ 2 / κ) δ0] with T fin small h x hs
  set n := (J T : ℝ) with hn
  set N := (upTo J (T + 1) : ℝ) with hN
  have n1 : 1 ≤ n := by rw [hn]; exact_mod_cast hJ.one T
  have N0 : 0 < N := hJ.pos T
  set τ := (D.E * spr h).trace with hτd
  set X := (D.E * spr h * D.E * P).trace with hX
  set y := τ - X with hy
  have sq0 : 0 < √N := Real.sqrt_pos.2 N0
  have sq2 : √N * √N = N := Real.mul_self_sqrt N0.le
  have hh : c₄ * y ^ 2 ≤ heard D (spr h) t0 := by
    have := shares hP hβ lit (spr_pos h)
    rw [hc₄, div_mul_eq_mul_div, div_le_iff₀ K0]
    rw [div_mul_eq_mul_div, le_div_iff₀ hβ] at this; linarith
  have t0' := tl_nn (D := D) (spr h) (D.E *ᵥ h.1)
  have T2 := tells_least (D := D) (spr h) (fun j => F j)
  rw [hx, hp, ← hX] at T2
  set w2 := ∑ j, tl D (spr h) (D.E *ᵥ F j) with hw2
  have cN : 0 ≤ (1 - κ) * (N / (2 * D.Y ^ 2)) := mul_nonneg (by linarith) (by positivity)
  have still : ∃ e, owes D J T h x e ≤ n * ((1 + κ) * τ - (1 - κ) * (N / (2 * D.Y ^ 2)) * (tl D (spr h) (D.E *ᵥ h.1) + heard D (spr h) t0)) := by
    obtain ⟨e, he⟩ := fin h x hs 0 le_rfl (by rw [mul_zero]; exact δ0.le)
    refine ⟨e, he.trans (le_of_eq ?_)⟩
    rw [zero_mul, zero_mul, zero_div, add_zero, add_zero]
  refine ⟨still, fun h1 => ?_⟩
  have X0 : 0 < X := lt_of_le_of_lt (by positivity) h1
  rcases le_or_gt X y with h2 | h2
  · obtain ⟨e, he⟩ := still
    refine ⟨e, he.trans (mul_le_mul_of_nonneg_left ?_ (by linarith))⟩
    have h3 := sq y N N0 (2 * (1 + κ)) (by linarith) (by linarith)
    have h4 := mul_le_mul_of_nonneg_left (add_le_add t0' hh) cN
    have h5 : (1 + κ) * τ ≤ (1 + κ) * (2 * y) := mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    rw [zero_add] at h4; linarith
  have m1 : 0 < m := by
    rcases m0.eq_or_lt with h | h
    · rw [← h, zero_mul] at T2; have := pow_pos X0 2; linarith
    · exact h
  -- strays that pay
  have NX : (1 + 4 * κ) ^ 2 * (m ^ 2 * D.Y ^ 2) ≤ N * X ^ 2 := by
    have h3 : (1 + 4 * κ) * (m * D.Y) ≤ √N * X := by
      rw [← mul_div_assoc, div_lt_iff₀ sq0] at h1; linarith
    have := pow_le_pow_left₀ (by positivity) h3 2
    rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt N0.le] at this; exact this
  set l := 8 * D.Y ^ 2 * m / (κ * N * X) with hl
  have l0 : 0 ≤ l := by positivity
  have ll : n ^ 2 * τ * l ≤ δ := by
    have h3 : τ ≤ 2 * X := by linarith
    have h4 : n ^ 2 * τ * l ≤ n ^ 2 * (2 * X) * l := by gcongr
    refine h4.trans (le_trans (le_of_eq ?_) small)
    rw [hl]; field_simp; ring
  obtain ⟨e, he⟩ := fin h x hs l l0 ll
  refine ⟨e, he.trans (mul_le_mul_of_nonneg_left ?_ (by linarith))⟩
  rw [hp]
  have h3 : X ^ 2 / m ≤ w2 := by rw [div_le_iff₀ m1]; linarith
  have h4 : l * (X ^ 2 / m) ≤ tl D (spr h) (D.E *ᵥ h.1) + l * w2 + heard D (spr h) t0 := by
    have := mul_le_mul_of_nonneg_left h3 l0; have := heard_nn (D := D) (spr h) t0; linarith
  have h5 := mul_le_mul_of_nonneg_left h4 cN
  have h6 : l * m / 2 ≤ (1 - κ) * (N / (2 * D.Y ^ 2)) * (l * (X ^ 2 / m)) - 4 * X := by
    have e1 : (1 - κ) * (N / (2 * D.Y ^ 2)) * (l * (X ^ 2 / m)) = 4 * (1 - κ) * X / κ := by rw [hl]; field_simp; ring
    have e2 : l * m / 2 = 4 * D.Y ^ 2 * m ^ 2 / (κ * N * X) := by rw [hl]; field_simp; ring
    rw [e1, e2, div_le_iff₀ (by positivity)]
    have e3 : (4 * (1 - κ) * X / κ - 4 * X) * (κ * N * X) = 4 * (1 - 2 * κ) * (N * X ^ 2) := by field_simp; ring
    rw [e3]
    have h7 : 1 ≤ (1 - 2 * κ) * (1 + 4 * κ) ^ 2 := by nlinarith [mul_pos hκ hκ, mul_nonneg (mul_pos hκ hκ).le (by linarith : 0 ≤ 1 / 8 - κ)]
    have h8 := mul_le_mul_of_nonneg_left NX (by linarith : 0 ≤ 1 - 2 * κ)
    have h9 := mul_le_mul_of_nonneg_right h7 (by positivity : 0 ≤ m ^ 2 * D.Y ^ 2)
    linarith
  have h7 : (1 + κ) * τ ≤ 4 * X := by
    have : τ ≤ 2 * X := by linarith
    have := mul_le_mul_of_nonneg_left this (by linarith : 0 ≤ 1 + κ); nlinarith
  have : 0 ≤ 4 / a / N := by positivity
  linarith

/-- So some list owes no more for an act than `m Y/√n`, but for a share and `1/n`. -/
theorem fine_root [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) {P : Matrix k k ℝ} {m : ℝ} (m0 : 0 ≤ m) (hP : Missed D P m) {t0 : ℕ} {β : ℝ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x)
    {κ : ℝ} (hκ : 0 < κ) (κ1 : κ ≤ 1 / 8) : ∃ δ C : ℝ, 0 < δ ∧ 0 ≤ C ∧ ∀ᶠ T in atTop, ∀ (h : St k) (x : s → ℝ), J T * (D.E * spr h).trace * big D V h.1 x ≤ δ →
      ∃ e, owes D J T h x e ≤ J T * ((1 + 8 * κ) * (m * D.Y / √(upTo J (T + 1))) + C / upTo J (T + 1)) := by
  have hY := D.hY
  obtain ⟨δ, C, δ0, C0, sq, fin⟩ := fine_split H hJ m0 hP hβ lit hκ κ1
  refine ⟨δ, C, δ0, C0, ?_⟩
  filter_upwards [fin] with T fin h x hs
  obtain ⟨⟨e, he⟩, h2⟩ := fin h x hs
  have N0 := hJ.pos T
  have J0 : (0 : ℝ) ≤ J T := Nat.cast_nonneg _
  set N := (upTo J (T + 1) : ℝ)
  have r0 : 0 ≤ m * D.Y / √N := by positivity
  rcases le_or_gt (D.E * spr h * D.E * P).trace ((1 + 4 * κ) * (m * D.Y / √N)) with h1 | h1
  · refine ⟨e, he.trans (mul_le_mul_of_nonneg_left ?_ J0)⟩
    set τ := (D.E * spr h).trace
    set X := (D.E * spr h * D.E * P).trace
    have K0 : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
    have hh : β / Fintype.card k * (τ - X) ^ 2 ≤ heard D (spr h) t0 := by
      have := shares hP hβ lit (spr_pos h)
      rw [div_mul_eq_mul_div, div_le_iff₀ K0]
      rw [div_mul_eq_mul_div, le_div_iff₀ hβ] at this; linarith
    have h3 := sq (τ - X) N N0 (1 + κ) (by linarith) (by linarith)
    have cN : 0 ≤ (1 - κ) * (N / (2 * D.Y ^ 2)) := mul_nonneg (by linarith) (by positivity)
    have h4 := mul_le_mul_of_nonneg_left (add_le_add (tl_nn (D := D) (spr h) (D.E *ᵥ h.1)) hh) cN
    have h5 := mul_le_mul_of_nonneg_left h1 (by linarith : 0 ≤ 1 + κ)
    have h6 : (1 + κ) * (1 + 4 * κ) ≤ 1 + 8 * κ := by nlinarith
    have h7 := mul_le_mul_of_nonneg_right h6 r0
    rw [zero_add] at h4; linarith
  · obtain ⟨e, he⟩ := h2 h1
    exact ⟨e, he.trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left (mul_nonneg (by linarith) r0)) J0)⟩
end Kicks

/-! ### The agent: some list next to the best can be picked -/

/-- What goes evenly in the list can be picked to within any slack. -/
theorem next_best {X E : Type*} [MeasurableSpace X] [TopologicalSpace E] [TopologicalSpace.SeparableSpace E] [Nonempty E] [MeasurableSpace E] {φ : X → E → ℝ}
    (m : ∀ e, Measurable fun x => φ x e) (c : ∀ x, Continuous (φ x)) (nn : ∀ x e, 0 ≤ φ x e) {δ : ℝ} (hδ : 0 < δ) : ∃ p : X → E, Measurable p ∧ ∀ x e, φ x (p x) ≤ φ x e + δ := by
  classical
  set d := TopologicalSpace.denseSeq E with hd
  have ex : ∀ x, ∃ i, ∀ j, φ x (d i) ≤ φ x (d j) + δ := fun x => by
    have bd : BddBelow (Set.range fun j => φ x (d j)) := ⟨0, by rintro _ ⟨j, rfl⟩; exact nn x _⟩
    obtain ⟨_, ⟨i, rfl⟩, hi⟩ := exists_lt_of_csInf_lt (Set.range_nonempty fun j => φ x (d j)) (lt_add_of_pos_right (sInf (Set.range fun j => φ x (d j))) hδ)
    exact ⟨i, fun j => hi.le.trans (add_le_add (csInf_le bd ⟨j, rfl⟩) le_rfl)⟩
  refine ⟨fun x => d (Nat.find (ex x)), (measurable_from_nat (f := d)).comp (measurable_find ex fun i => ?_), fun x e => ?_⟩
  · rw [Set.ofPred_forall]
    exact MeasurableSet.iInter fun j => measurableSet_le (m _) ((m _).add_const _)
  · have cl : IsClosed {e | φ x (d (Nat.find (ex x))) ≤ φ x e + δ} := isClosed_le continuous_const ((c x).add continuous_const)
    have : Dense {e | φ x (d (Nat.find (ex x))) ≤ φ x e + δ} := (TopologicalSpace.denseRange_denseSeq E).mono (by rintro _ ⟨j, rfl⟩; exact Nat.find_spec (ex x) j)
    have h := this.closure_eq
    rw [cl.closure_eq] at h
    have h2 : e ∈ {e | φ x (d (Nat.find (ex x))) ≤ φ x e + δ} := by rw [h]; exact Set.mem_univ e
    exact h2

section Picks
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O}

lemma step_meas {X : Type*} [MeasurableSpace X] {v : ℝ} {z : X → k → ℝ} {C : X → Matrix k k ℝ} (hz : Measurable z) (hC : Measurable C) : Measurable fun x => Belief.stepP v (z x) (C x) :=
  meas_kda (fun i => meas_gain v hC hz i) hz measurable_const hC

lemma step_cont {X : Type*} [TopologicalSpace X] {v : ℝ} (hv : 0 < v) {z : X → k → ℝ} {C : X → Matrix k k ℝ} (hz : Continuous z) (hC : Continuous C) (pC : ∀ x, (C x).PosDef) : Continuous fun x => Belief.stepP v (z x) (C x) := by
  have h : Continuous fun x => (Belief.spread v (C x) (z x))⁻¹ := by
    refine Continuous.inv₀ ?_ fun x => (Belief.spread_pos hv (pC x)).ne'
    have e : Continuous fun x => v + z x ⬝ᵥ C x *ᵥ z x := by fun_prop
    exact e
  unfold Belief.stepP Belief.kda Belief.gain; fun_prop

lemma walk_meas (e : ℕ → u → ℝ) (ω : ℕ → O) (t) : Measurable fun p : (k → ℝ) × (s → ℝ) => walk D p.1 e p.2 ω t := by
  induction t with
  | zero => exact measurable_snd
  | succ t ih =>
    have h : Measurable fun p : (k → ℝ) × (s → ℝ) => D.act p.1 (walk D p.1 e p.2 ω t) + e t := (act_meas (D := D) measurable_fst ih).add_const _
    exact come_meas (D := D) ih h (ω t)

lemma kn_meas (e : ℕ → u → ℝ) (ω : ℕ → O) (t) : Measurable fun p : St k × (s → ℝ) => kn D p.1.1 e p.2 ω (spr p.1) t := by
  induction t with
  | zero => exact spr_meas.comp measurable_fst
  | succ t ih =>
    have h1 : Measurable fun p : St k × (s → ℝ) => ((p.1.1, p.2) : (k → ℝ) × (s → ℝ)) := measurable_fst.fst.prodMk measurable_snd
    have h2 : Measurable fun p : St k × (s → ℝ) => walk D p.1.1 e p.2 ω (t + 1) := by
      have h0 := walk_meas (D := D) e ω (t + 1)
      generalize t + 1 = n at h0 ⊢
      exact h0.comp h1
    have h3 : Measurable fun p : St k × (s → ℝ) => D.H *ᵥ walk D p.1.1 e p.2 ω (t + 1) := meas_mulVec measurable_const h2
    exact step_meas h3 ih

lemma walk_cont (q : k → ℝ) (x : s → ℝ) (ω : ℕ → O) (t) : Continuous fun e : ℕ → u → ℝ => walk D q e x ω t := by
  induction t with
  | zero => exact continuous_const
  | succ t ih =>
    simp only [walk, come, Slow.act]
    have : Continuous fun e : ℕ → u → ℝ => e t := continuous_apply t
    fun_prop

lemma kn_cont (q : k → ℝ) (x : s → ℝ) (ω : ℕ → O) {C : Matrix k k ℝ} (hC : C.PosDef) (t) : Continuous fun e : ℕ → u → ℝ => kn D q e x ω C t := by
  induction t with
  | zero => exact continuous_const
  | succ t ih => exact step_cont (by have := D.hY; positivity) (continuous_const.matrix_mulVec (walk_cont q x ω (t + 1))) ih fun e => kn_pos q e x ω hC t

lemma lots_meas {X : Type*} [MeasurableSpace X] (n) : ∀ {f : X → (ℕ → O) → ℝ} (_ : ∀ ω, Measurable fun x => f x ω), Measurable fun x => lots n (f x) := by
  induction n with
  | zero => exact fun h => h _
  | succ n ih => intro f h; simp only [lots, lot]; exact Finset.measurable_sum _ fun o _ => (ih fun ω => h _).const_mul _
lemma lots_cont {X : Type*} [TopologicalSpace X] (n) : ∀ {f : X → (ℕ → O) → ℝ} (_ : ∀ ω, Continuous fun x => f x ω), Continuous fun x => lots n (f x) := by
  induction n with
  | zero => exact fun h => h _
  | succ n ih => intro f h; simp only [lots, lot]; exact continuous_finsetSum _ fun o _ => continuous_const.mul (ih fun ω => h _)

variable {J : ℕ → ℕ}

/-- **The agent**: at the start of each stretch it picks a list whose score is next to the least of all lists, by what it believes and where it is. It is told the body, and nothing of how long the life is, of what is missed, nor of any price of telling. -/
structure Picks (D : Slow s u k O) (J : ℕ → ℕ) (pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ) : Prop where
  meas : ∀ T, Measurable fun p : St k × (s → ℝ) => pick T p.1 p.2
  least : ∀ T h x e, score D J T h x (pick T h x) ≤ score D J T h x e + 1 / ((T : ℝ) + 1) ^ 2

/-- There is such an agent. -/
theorem picks_some (D : Slow s u k O) (J : ℕ → ℕ) : ∃ pick, Picks D J pick := by
  have one : ∀ T, ∃ p : St k × (s → ℝ) → ℕ → u → ℝ, Measurable p ∧ ∀ y e, score D J T y.1 y.2 (p y) ≤ score D J T y.1 y.2 e + 1 / ((T : ℝ) + 1) ^ 2 := fun T => by
    refine next_best (φ := fun (y : St k × (s → ℝ)) e => score D J T y.1 y.2 e) (fun e => ?_) (fun y => ?_) (fun y e => ?_) (by positivity)
    · refine measurable_const.add (Measurable.const_mul (lots_meas _ fun ω => ?_) _)
      have := kn_meas (D := D) e ω (J T)
      simp only [trace, Matrix.diag, Matrix.mul_apply]
      exact Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => (meas_entry this j i).const_mul _
    · have h1 : Continuous fun e : ℕ → u → ℝ => price D e (J T) := by
        refine continuous_finsetSum _ fun j _ => ?_
        have : Continuous fun e : ℕ → u → ℝ => e j := continuous_apply j
        fun_prop
      have h2 : Continuous fun e : ℕ → u → ℝ => left D y.1 y.2 e (J T) := by
        refine lots_cont _ fun ω => ?_
        have := kn_cont (D := D) y.1.1 y.2 ω (spr_pos y.1) (J T)
        fun_prop
      exact (h1.div_const 2).add (continuous_const.mul h2)
    · exact add_nonneg (div_nonneg (price_nn _ _) zero_le_two) (mul_nonneg (by positivity) (left_nn _ _ _ _))
  choose p hp using one
  exact ⟨fun T h x => p T (h, x), fun T => (hp T).1, fun T h x e => (hp T).2 (h, x) e⟩

/-! ### Higher means of what is believed -/

lemma exp_mean (h : St k) (x : k → ℝ) : ∫⁻ w, bel h w * ENNReal.ofReal (Real.exp (x ⬝ᵥ w)) ≠ ⊤ := by
  have e : ∀ w, bel h w * ENNReal.ofReal (Real.exp (x ⬝ᵥ w)) = ENNReal.ofReal (Real.exp (1 * (x ⬝ᵥ h.1) + 1 ^ 2 / 2 * (x ⬝ᵥ spr h *ᵥ x))) * ENNReal.ofReal (Belief.normalVec (spr h) (h.1 + (1 : ℝ) • spr h *ᵥ x) w) := fun w => by
    have := normalVec_tilt (spr_pos h) h.1 x w 1
    rw [one_mul] at this
    rw [bel, ← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), this, ENNReal.ofReal_mul (Real.exp_pos _).le]
  simp only [e]
  obtain ⟨h1, h2⟩ := Belief.normalVec_integral (spr_pos h) (h.1 + (1 : ℝ) • spr h *ᵥ x)
  rw [lintegral_const_mul _ (normalVec_cont _ _).measurable.ennreal_ofReal, ← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normalVec_nonneg _ _ _), h2]
  exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top

/-- The square of a form has a finite mean. -/
theorem square_mean (h : St k) (M : Matrix k k ℝ) : ∫⁻ w, bel h w * ENNReal.ofReal ((w ⬝ᵥ M *ᵥ w) ^ 2) ≠ ⊤ := by
  have four : ∀ a : ℝ, a ^ 4 ≤ 24 * (Real.exp a + Real.exp (-a)) := fun a => by
    have h1 : |a| ^ 4 / (4 : ℕ).factorial ≤ Real.exp |a| := Real.pow_div_factorial_le_exp _ (abs_nonneg a) 4
    have h2 : Real.exp |a| ≤ Real.exp a + Real.exp (-a) := by
      rcases abs_cases a with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> linarith [Real.exp_pos a, Real.exp_pos (-a)]
    have h3 : ((4 : ℕ).factorial : ℝ) = 24 := by norm_num [Nat.factorial]
    rw [h3, div_le_iff₀ (by norm_num), Even.pow_abs (by decide)] at h1
    linarith
  set c := ∑ i, ∑ j, M i j ^ 2 with hc
  have c0 : 0 ≤ c := sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
  have key : ∀ w : k → ℝ, (w ⬝ᵥ M *ᵥ w) ^ 2 ≤ ∑ i, 24 * c * Fintype.card k * (Real.exp ((Pi.single i (1 : ℝ)) ⬝ᵥ w) + Real.exp ((Pi.single i (-1 : ℝ)) ⬝ᵥ w)) := fun w => by
    set q := ∑ i, w i ^ 2 with hq
    have q0 : 0 ≤ q := sum_nonneg fun _ _ => sq_nonneg _
    have h1 : (w ⬝ᵥ M *ᵥ w) ^ 2 ≤ q * ∑ i, (M *ᵥ w) i ^ 2 := sum_mul_sq_le_sq_mul_sq _ _ _
    have h2 : ∑ i, (M *ᵥ w) i ^ 2 ≤ c * q := by
      rw [hc, sum_mul]; exact sum_le_sum fun i _ => sum_mul_sq_le_sq_mul_sq _ _ _
    have h3 : q ^ 2 ≤ Fintype.card k * ∑ i, w i ^ 4 := by
      have := sum_mul_sq_le_sq_mul_sq univ (fun _ => (1 : ℝ)) fun i => w i ^ 2
      simp only [one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one, ← pow_mul] at this; exact this
    have h4 : ∑ i, w i ^ 4 ≤ ∑ i, 24 * (Real.exp (w i) + Real.exp (-w i)) := sum_le_sum fun i _ => four _
    have e : ∀ i, 24 * c * Fintype.card k * (Real.exp ((Pi.single i (1 : ℝ)) ⬝ᵥ w) + Real.exp ((Pi.single i (-1 : ℝ)) ⬝ᵥ w)) = c * Fintype.card k * (24 * (Real.exp (w i) + Real.exp (-w i))) := fun i => by
      rw [single_dotProduct, single_dotProduct, one_mul, neg_one_mul]; ring
    simp only [e]; rw [← mul_sum]
    calc _ ≤ q * (c * q) := h1.trans (mul_le_mul_of_nonneg_left h2 q0)
      _ = c * q ^ 2 := by ring
      _ ≤ c * (Fintype.card k * ∑ i, 24 * (Real.exp (w i) + Real.exp (-w i))) := mul_le_mul_of_nonneg_left (h3.trans (mul_le_mul_of_nonneg_left h4 (Nat.cast_nonneg _))) c0
      _ = _ := by ring
  refine ne_top_of_le_ne_top ?_ (lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (key w)) _)
  have me : ∀ x : k → ℝ, Measurable fun w : k → ℝ => ENNReal.ofReal (Real.exp (x ⬝ᵥ w)) := fun x => (meas_dot measurable_const measurable_id).exp.ennreal_ofReal
  have a0 : 0 ≤ 24 * c * Fintype.card k := by positivity
  set G : k → (k → ℝ) → ℝ≥0∞ := fun i w => ENNReal.ofReal (24 * c * Fintype.card k) * (bel h w * ENNReal.ofReal (Real.exp ((Pi.single i (1 : ℝ)) ⬝ᵥ w)) + bel h w * ENNReal.ofReal (Real.exp ((Pi.single i (-1 : ℝ)) ⬝ᵥ w))) with hG
  have mb : ∀ x : k → ℝ, Measurable fun w : k → ℝ => bel h w * ENNReal.ofReal (Real.exp (x ⬝ᵥ w)) := fun x => (bel_meas h).mul (me x)
  have e2 : ∀ w : k → ℝ, bel h w * ENNReal.ofReal (∑ i, 24 * c * Fintype.card k * (Real.exp ((Pi.single i (1 : ℝ)) ⬝ᵥ w) + Real.exp ((Pi.single i (-1 : ℝ)) ⬝ᵥ w))) = ∑ i, G i w := fun w => by
    rw [ENNReal.ofReal_sum_of_nonneg fun i _ => by positivity, mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [hG, ENNReal.ofReal_mul a0, ENNReal.ofReal_add (Real.exp_pos _).le (Real.exp_pos _).le]; ring
  have mG : ∀ i, Measurable (G i) := fun i => ((mb _).add (mb _)).const_mul _
  simp only [e2]
  rw [lintegral_finsetSum _ fun i _ => mG i]
  refine ENNReal.sum_ne_top.2 fun i _ => ?_
  simp only [hG]
  have mb2 : Measurable fun w : k → ℝ => bel h w * ENNReal.ofReal (Real.exp ((Pi.single i (1 : ℝ)) ⬝ᵥ w)) + bel h w * ENNReal.ofReal (Real.exp ((Pi.single i (-1 : ℝ)) ⬝ᵥ w)) := (mb _).add (mb _)
  rw [lintegral_const_mul _ mb2]
  refine ENNReal.mul_ne_top ENNReal.ofReal_ne_top ?_
  rw [lintegral_add_left (mb _)]
  exact ENNReal.add_ne_top.2 ⟨exp_mean h _, exp_mean h _⟩

/-- The square of the mean is no more than the mean of the square. -/
lemma mean_least (h : St k) {f : (k → ℝ) → ℝ} (mf : Measurable f) {a : ℝ} (a0 : 0 ≤ a) (ha : ENNReal.ofReal a ≤ ∫⁻ w, bel h w * ENNReal.ofReal (f w)) : ENNReal.ofReal (a ^ 2) ≤ ∫⁻ w, bel h w * ENNReal.ofReal (f w ^ 2) := by
  have h1 : ENNReal.ofReal (2 * a) * (∫⁻ w, bel h w * ENNReal.ofReal (f w)) ≤ (∫⁻ w, bel h w * ENNReal.ofReal (f w ^ 2)) + ENNReal.ofReal (a ^ 2) := by
    have e : ENNReal.ofReal (a ^ 2) = ∫⁻ w, bel h w * ENNReal.ofReal (a ^ 2) := by rw [lintegral_mul_const _ (bel_meas h), bel_one, one_mul]
    rw [e, bel_mul h _ mf.ennreal_ofReal, bel_add h (mf.pow_const 2).ennreal_ofReal]
    refine lintegral_mono fun w => mul_le_mul_right ?_ _
    rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (sq_nonneg _) (sq_nonneg _)]
    exact ENNReal.ofReal_le_ofReal (by nlinarith [sq_nonneg (f w - a)])
  have h2 := (mul_le_mul_right ha (ENNReal.ofReal (2 * a))).trans h1
  rw [← ENNReal.ofReal_mul (by positivity), show 2 * a * a = a ^ 2 + a ^ 2 by ring, ENNReal.ofReal_add (sq_nonneg _) (sq_nonneg _)] at h2
  exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h2

/-- The mean of the paid place's own weight. -/
lemma weight_mean (h : St k) : ∫⁻ w, bel h w * ENNReal.ofReal (w ⬝ᵥ D.E *ᵥ w) = ENNReal.ofReal (h.1 ⬝ᵥ D.E *ᵥ h.1 + (D.E * spr h).trace) := by
  obtain ⟨R, _, hR⟩ := Belief.exists_factor D.E_pos
  have e : ∀ w, w ⬝ᵥ D.E *ᵥ w = 0 + 1 * ∑ i, (R i ⬝ᵥ w - 0) ^ 2 := fun w => by rw [form_rows hR]; simp
  have e2 : ∑ i, R i ⬝ᵥ spr h *ᵥ R i = (D.E * spr h).trace := by rw [rows_sum, ← hR, trace_mul_comm]
  simp only [e]
  rw [mean_sq h (fun i => R i) (fun _ => 0) zero_le_one le_rfl, sum_add_distrib, e2]; congr 1; ring
end Picks

/-! ### A whole life -/

/-- A sum that telescopes. -/
lemma sum_squares : Summable fun T : ℕ => 1 / ((T : ℝ) + 1) ^ 2 := by
  refine summable_of_sum_range_le (c := 2) (fun T => by positivity) fun M => ?_
  have h : ∀ M : ℕ, ∑ T ∈ range M, 1 / ((T : ℝ) + 1) ^ 2 ≤ 2 - 1 / ((M : ℝ) + 1) := fun M => by
    have one : ∀ T : ℕ, 1 / ((T : ℝ) + 1) ^ 2 ≤ 2 / ((T : ℝ) + 1) - 2 / (((T + 1 : ℕ) : ℝ) + 1) := fun T => by
      have : (0 : ℝ) ≤ T := Nat.cast_nonneg T
      push_cast
      rw [div_sub_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
    refine (sum_le_sum fun T _ => one T).trans ?_
    rw [sum_range_sub' (fun T : ℕ => 2 / ((T : ℝ) + 1))]
    have : 1 / ((M : ℝ) + 1) ≤ 2 / ((M : ℝ) + 1) := by gcongr; norm_num
    norm_num; norm_num at this; linarith
  exact (h M).trans (by have : 0 ≤ 1 / ((M : ℝ) + 1) := by positivity
                        linarith)

/-- What is rare adds up to a number. -/
lemma Slowly.rare {J : ℕ → ℕ} (hJ : Slowly J) : Summable fun T => (J T : ℝ) ^ 3 / upTo J (T + 1) * √((J T : ℝ) ^ 3 / upTo J (T + 1)) := by
  set u : ℕ → ℝ := fun T => √√((T : ℝ) + 1) with hu
  have u0 : ∀ T, 0 < u T := fun T => by positivity
  have u4 : ∀ T, u T ^ 4 = (T : ℝ) + 1 := fun T => by
    calc u T ^ 4 = (√√((T : ℝ) + 1) ^ 2) ^ 2 := by ring
      _ = _ := by rw [Real.sq_sqrt (Real.sqrt_nonneg _), Real.sq_sqrt (by positivity)]
  have s : Summable fun T : ℕ => 1 / u T ^ 5 := by
    refine summable_of_sum_range_le (c := 8 / u 0) (fun T => by have := u0 T; positivity) fun M => ?_
    have step : ∀ T, 1 / u T ^ 5 ≤ 8 / u T - 8 / u (T + 1) := fun T => by
      have a0 := u0 T; have b0 := u0 (T + 1); have a4 := u4 T; have b4 := u4 (T + 1)
      push_cast at b4
      set a := u T; set b := u (T + 1)
      have ab : a ≤ b := le_of_pow_le_pow_left₀ (n := 4) (by norm_num) b0.le (by rw [a4, b4]; linarith)
      have h1 : 1 ≤ (b - a) * (4 * b ^ 3) := by
        have e : (b - a) * ((b + a) * (b ^ 2 + a ^ 2)) = 1 := by linear_combination b4 - a4
        have h2 : (b + a) * (b ^ 2 + a ^ 2) ≤ 4 * b ^ 3 := by
          have h3 : a ^ 2 ≤ b ^ 2 := pow_le_pow_left₀ a0.le ab 2
          have := mul_le_mul (by linarith : b + a ≤ 2 * b) (by linarith : b ^ 2 + a ^ 2 ≤ 2 * b ^ 2) (by positivity) (by positivity)
          linarith
        have := mul_le_mul_of_nonneg_left h2 (sub_nonneg.2 ab); linarith
      have h2 : b ^ 4 ≤ 2 * a ^ 4 := by rw [a4, b4]; have : (0 : ℝ) ≤ T := Nat.cast_nonneg T; linarith
      rw [div_sub_div _ _ a0.ne' b0.ne', div_le_div_iff₀ (by positivity) (by positivity), one_mul]
      -- a b ≤ 8 (b - a) a ^ 5
      have h3 := mul_le_mul_of_nonneg_left h2 (by have := sub_nonneg.2 ab; positivity : 0 ≤ 4 * (b - a) * a)
      have h4 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ a * b)
      nlinarith
    refine (sum_le_sum fun T _ => step T).trans ?_
    rw [sum_range_sub' (fun T => 8 / u T)]
    have := u0 M; have : 0 ≤ 8 / u M := by positivity
    linarith
  refine Summable.of_norm_bounded_eventually_nat s ?_
  filter_upwards [hJ.done_small 18 1 one_pos] with T h
  rw [one_mul] at h
  have N0 := hJ.pos T
  have T1 : (T : ℝ) + 1 ≤ upTo J (T + 1) := by exact_mod_cast hJ.done (T + 1)
  set N := (upTo J (T + 1) : ℝ) with hN
  have T0 : (0 : ℝ) < T + 1 := by positivity
  set y := (J T : ℝ) ^ 3 / N with hy
  have y0 : 0 ≤ y := by positivity
  have uT := u0 T
  rw [Real.norm_of_nonneg (by positivity)]
  refine le_of_pow_le_pow_left₀ (n := 4) (by norm_num) (by positivity) ?_
  have e1 : (y * √y) ^ 4 = y ^ 6 := by
    have := Real.sq_sqrt y0
    calc (y * √y) ^ 4 = y ^ 4 * (√y ^ 2) ^ 2 := by ring
      _ = _ := by rw [this]; ring
  have e2 : (1 / u T ^ 5) ^ 4 = 1 / ((T : ℝ) + 1) ^ 5 := by rw [← u4]; ring
  have e3 : y ^ 6 = (J T : ℝ) ^ 18 / N / N ^ 5 := by rw [hy]; field_simp
  rw [e1, e2, e3]
  calc _ ≤ 1 / N ^ 5 := by gcongr
    _ ≤ _ := by gcongr

section Whole
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ}

/-- From every fine start some list owes no more than `G`, by what is believed, but for a share. -/
def Fine (D : Slow s u k O) (V : Matrix s s ℝ) (J : ℕ → ℕ) (κ : ℝ) (G : ℕ → (k → ℝ) → ℝ≥0∞) : Prop := ∃ δ : ℝ, 0 < δ ∧ ∀ᶠ T in atTop, ∀ (h : St k) (x : s → ℝ), J T * (D.E * spr h).trace * big D V h.1 x ≤ δ →
  ∃ e, ENNReal.ofReal (owes D J T h x e - κ * (J T * (D.E * spr h).trace)) ≤ ∫⁻ w, bel h w * G T w

/-- **What the agent loses in a life**: what its stretches owe from fine starts, summed, but for a share and a number. -/
theorem line_loses [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) (hp : Picks D J pick) {ε : ℝ} (e0 : 0 < ε) (e1 : ε ≤ 1) : ∃ κ : ℝ, 0 < κ ∧ κ ≤ ε ∧ ∀ (G : ℕ → (k → ℝ) → ℝ≥0∞), (∀ T, Measurable (G T)) → Fine D V J κ G →
    ∀ (h₀ : St k) (q₀ : k → ℝ) (l₀ : ℕ → u → ℝ) (x₀ : s → ℝ), ∃ C : ℝ, 0 ≤ C ∧ ∀ M, ∫⁻ w, bel h₀ w * lostR D (lineNext D J pick) (lineAct D pick) (upTo J M) 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤
      ENNReal.ofReal (1 + ε) * (∑ T ∈ range M, ∫⁻ w, bel h₀ w * G T w) + ENNReal.ofReal C := by
  obtain ⟨d, r, c, -, -, r0, r1, c0, -, -, f, f0, f1, f2⟩ := strays_fade H
  set κ := min (ε / 4) (ε / 16 * (1 - r)) with hκ
  have k0 : 0 < κ := lt_min (by positivity) (mul_pos (by positivity) (by linarith))
  refine ⟨κ, k0, (min_le_left _ _).trans (by linarith), fun G mG ⟨δ, δ0, fin⟩ h₀ q₀ l₀ x₀ => ?_⟩
  obtain ⟨Cr, Cr0, rou⟩ := rough H hJ (d := d) δ0 k0
  obtain ⟨T₀, hT₀⟩ := eventually_atTop.1 (fin.and rou)
  set b : ℕ → ℝ := fun T => (J T : ℝ) ^ 3 / upTo J (T + 1) * √((J T : ℝ) ^ 3 / upTo J (T + 1)) with hb
  have b0 : ∀ T, 0 ≤ b T := fun T => by positivity
  set sl : ℕ → ℝ := fun T => 1 / ((T : ℝ) + 1) ^ 2 with hsl
  have sl0 : ∀ T, 0 ≤ sl T := fun T => by positivity
  have slS : Summable sl := sum_squares
  have bS : Summable b := hJ.rare
  have mE : Measurable fun w : k → ℝ => w ⬝ᵥ D.E *ᵥ w := meas_dot measurable_id (meas_mulVec measurable_const measurable_id)
  set Q2 : (k → ℝ) → ℝ≥0∞ := fun w => ENNReal.ofReal (w ⬝ᵥ D.E *ᵥ w) with hQ2
  set Q4 : (k → ℝ) → ℝ≥0∞ := fun w => ENNReal.ofReal ((w ⬝ᵥ D.E *ᵥ w) ^ 2) with hQ4
  have m2 : Measurable Q2 := mE.ennreal_ofReal
  have m4 : Measurable Q4 := (mE.pow_const 2).ennreal_ofReal
  set B : ℕ → (k → ℝ) → ℝ≥0∞ := fun T w => (ENNReal.ofReal (Cr * b T) * Q4 w + ENNReal.ofReal (if T < T₀ then (J T : ℝ) else 0) * Q2 w) + ENNReal.ofReal (sl T) with hB
  have mB : ∀ T, Measurable (B T) := fun T => ((m4.const_mul _).add (m2.const_mul _)).add_const _
  set F : ℕ → (k → ℝ) → ℝ≥0∞ := fun T w => G T w + B T w with hF
  have mF : ∀ T, Measurable (F T) := fun T => (mG T).add (mB T)
  have iF : ∀ T h, ∫⁻ w, bel h w * F T w = (∫⁻ w, bel h w * G T w) + (((ENNReal.ofReal (Cr * b T) * ∫⁻ w, bel h w * Q4 w) + ENNReal.ofReal (if T < T₀ then (J T : ℝ) else 0) * ∫⁻ w, bel h w * Q2 w) + ENNReal.ofReal (sl T)) := fun T h => by
    have e3 : ∫⁻ w, bel h w * ENNReal.ofReal (sl T) = ENNReal.ofReal (sl T) := by rw [lintegral_mul_const _ (bel_meas h), bel_one, one_mul]
    rw [bel_mul h _ m4, bel_mul h _ m2, bel_add h (m4.const_mul _)]
    nth_rw 1 [← e3]
    have mm : Measurable fun w => ENNReal.ofReal (Cr * b T) * Q4 w + ENNReal.ofReal (if T < T₀ then (J T : ℝ) else 0) * Q2 w := (m4.const_mul _).add (m2.const_mul _)
    rw [bel_add h mm, bel_add h (mG T)]
  have cover : ∀ T h x, ENNReal.ofReal (owes D J T h x (pick T h x) - κ * exc D V d h.1 x - κ * (J T * (D.E * spr h).trace)) ≤ ∫⁻ w, bel h w * F T w := fun T h x => by
    have τ0 := wait_nn (D := D) (spr_pos h)
    have J0 : (0 : ℝ) ≤ J T := Nat.cast_nonneg _
    have x0 := mul_nonneg k0.le (exc_nn (D := D) (V := V) d h.1 x)
    have t0 := mul_nonneg k0.le (mul_nonneg J0 τ0)
    have best : ∀ e, owes D J T h x (pick T h x) ≤ owes D J T h x e + sl T := fun e => by
      have := hp.least T h x e
      simp only [score] at this; simp only [owes, hsl]; linarith
    rw [iF]
    rcases lt_or_ge T T₀ with hT | hT
    · obtain ⟨e, he⟩ := owes_still (J := J) H T h x
      refine le_trans ?_ (le_add_left (add_le_add (le_add_left le_rfl) le_rfl))
      rw [ite_eq_left hT, weight_mean, ← ENNReal.ofReal_mul J0, ← ENNReal.ofReal_add (mul_nonneg J0 (add_nonneg (form_nonneg D.E_pos _) τ0)) (sl0 T)]
      refine ENNReal.ofReal_le_ofReal ?_
      have := best e; have := mul_nonneg J0 (form_nonneg D.E_pos h.1)
      linarith
    · obtain ⟨hf, hr⟩ := hT₀ T hT
      rcases le_total (J T * (D.E * spr h).trace * big D V h.1 x) δ with hh | hh
      · obtain ⟨e, he⟩ := hf h x hh
        refine le_trans ?_ (add_le_add he (le_add_left le_rfl))
        refine le_trans ?_ ENNReal.ofReal_add_le
        exact ENNReal.ofReal_le_ofReal (by have := best e; linarith)
      · obtain ⟨e, he⟩ := hr h x hh
        have w4 : ENNReal.ofReal ((h.1 ⬝ᵥ D.E *ᵥ h.1) ^ 2) ≤ ∫⁻ w, bel h w * Q4 w := mean_least h mE (form_nonneg D.E_pos _) (by rw [weight_mean]; exact ENNReal.ofReal_le_ofReal (by linarith))
        refine le_trans ?_ (le_add_left (add_le_add (le_add_right (mul_le_mul_right w4 _)) le_rfl))
        rw [← ENNReal.ofReal_mul (by have := b0 T; positivity), ← ENNReal.ofReal_add (by have := b0 T; positivity) (sl0 T)]
        exact ENNReal.ofReal_le_ofReal (by have := best e; linarith)
  have led := fun M => line_ledger (J := J) (pick := pick) c0 f0 f1 f2 (line_keeps hp.meas) hJ.one e0 e1 (min_le_left _ _) (min_le_right _ _) mF cover M 0 h₀ q₀ l₀ 0 x₀
  set q4 := ∫⁻ w, bel h₀ w * Q4 w with hq4
  set q2 := ∫⁻ w, bel h₀ w * Q2 w with hq2
  have f4 : q4 ≠ ⊤ := square_mean h₀ D.E
  have f2' : q2 ≠ ⊤ := by rw [hq2, hQ2, weight_mean]; exact ENNReal.ofReal_ne_top
  set S := (ENNReal.ofReal (∑' T, Cr * b T) * q4 + ENNReal.ofReal (∑ T ∈ range T₀, (J T : ℝ)) * q2) + ENNReal.ofReal (∑' T, sl T) with hS
  have fS : S ≠ ⊤ := ENNReal.add_ne_top.2 ⟨ENNReal.add_ne_top.2 ⟨ENNReal.mul_ne_top ENNReal.ofReal_ne_top f4, ENNReal.mul_ne_top ENNReal.ofReal_ne_top f2'⟩, ENNReal.ofReal_ne_top⟩
  set C0 := ENNReal.ofReal ((1 + ε) * (upTo J 0 / 2 * (D.E * spr h₀).trace + ε / 16 * exc D V d h₀.1 x₀ + ε / 16 * c * (spr h₀).trace)) + ENNReal.ofReal (1 + ε) * S with hC0
  have fC : C0 ≠ ⊤ := ENNReal.add_ne_top.2 ⟨ENNReal.ofReal_ne_top, ENNReal.mul_ne_top ENNReal.ofReal_ne_top fS⟩
  refine ⟨C0.toReal, ENNReal.toReal_nonneg, fun M => ?_⟩
  rw [ENNReal.ofReal_toReal fC, hC0]
  have h1 := led M
  simp only [zero_add] at h1
  refine h1.trans ?_
  rw [bel_sum h₀ _ fun T => (mF T).const_mul _]
  have e2 : ∑ T ∈ range M, ∫⁻ w, bel h₀ w * (ENNReal.ofReal (1 + ε) * F T w) = ENNReal.ofReal (1 + ε) * ((∑ T ∈ range M, ∫⁻ w, bel h₀ w * G T w) + ∑ T ∈ range M, (((ENNReal.ofReal (Cr * b T) * q4) + ENNReal.ofReal (if T < T₀ then (J T : ℝ) else 0) * q2) + ENNReal.ofReal (sl T))) := by
    rw [← sum_add_distrib, mul_sum]
    exact sum_congr rfl fun T _ => by rw [← bel_mul h₀ _ (mF T), iF]
  rw [e2]
  generalize ENNReal.ofReal ((1 + ε) * (upTo J 0 / 2 * (D.E * spr h₀).trace + ε / 16 * exc D V d h₀.1 x₀ + ε / 16 * c * (spr h₀).trace)) = y
  rw [mul_add, ← add_assoc, add_comm y, add_assoc]
  refine add_le_add le_rfl (add_le_add le_rfl (mul_le_mul_right ?_ _))
  rw [sum_add_distrib, sum_add_distrib, ← sum_mul, ← sum_mul, ← ENNReal.ofReal_sum_of_nonneg fun T _ => mul_nonneg Cr0 (b0 T), ← ENNReal.ofReal_sum_of_nonneg fun T _ => sl0 T, ← ENNReal.ofReal_sum_of_nonneg fun T _ => by split_ifs <;> positivity]
  refine add_le_add (add_le_add (mul_le_mul_left (ENNReal.ofReal_le_ofReal ((bS.mul_left Cr).sum_le_tsum _ fun T _ => mul_nonneg Cr0 (b0 T))) _) (mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _)) (ENNReal.ofReal_le_ofReal (slS.sum_le_tsum _ fun T _ => sl0 T))
  rw [← sum_filter]
  exact sum_le_sum_of_subset_of_nonneg (fun T hT => mem_range.2 (mem_filter.1 hT).2) fun T _ _ => Nat.cast_nonneg _

/-- The same for a life of any length: a stretch more is a small share. -/
theorem line_any (hJ : Slowly J) (N : ℕ) : ∃ M, N ≤ upTo J M ∧ (M = 0 ∨ upTo J (M - 1) < N) := by
  classical
  have ex : ∃ M, N ≤ upTo J M := ⟨N, hJ.done N⟩
  refine ⟨Nat.find ex, Nat.find_spec ex, ?_⟩
  rcases Nat.eq_zero_or_pos (Nat.find ex) with h | h
  · exact Or.inl h
  · exact Or.inr (not_le.1 (Nat.find_min ex (Nat.sub_lt h one_pos)))
end Whole

/-! ### Lengths that hang on nothing -/

/-- **How long the stretches are**: the square of the log of how many there have been, base 2, rounded down. -/
def lengths (T : ℕ) : ℕ := Nat.log 2 (T + 2) ^ 2

theorem slowly_some : Slowly lengths := by
  set L : ℕ → ℕ := fun T => Nat.log 2 (T + 2) with hL
  have L1 : ∀ T, 1 ≤ L T := fun T => Nat.log_pos (by norm_num) (by omega)
  have Lup : Monotone L := fun a b h => Nat.log_mono_right (by omega)
  have grow : Tendsto L atTop atTop := by
    refine tendsto_atTop.2 fun b => (eventually_ge_atTop (2 ^ b)).mono fun T hT => ?_
    exact Nat.le_log_of_pow_le (by norm_num) (by omega)
  have lo : ∀ T, 2 ^ L T ≤ T + 2 := fun T => Nat.pow_log_le_self 2 (by omega)
  have hi : ∀ T, T + 2 < 2 ^ (L T + 1) := fun T => Nat.lt_pow_succ_log_self (by norm_num) _
  have one : ∀ T, 1 ≤ lengths T := fun T => Nat.one_le_pow _ _ (L1 T)
  have least : ∀ T, T + 1 ≤ upTo lengths (T + 1) := fun T => by
    generalize T + 1 = n
    induction n with
    | zero => exact Nat.zero_le _
    | succ n ih => rw [upTo_succ]; have := one n; omega
  have most : ∀ T, upTo lengths (T + 1) ≤ (T + 1) * lengths T := fun T => by
    refine (sum_le_card_nsmul _ _ (lengths T) fun i hi => Nat.pow_le_pow_left (Lup (by have := mem_range.1 hi; omega)) 2).trans (by rw [card_range, smul_eq_mul])
  have small : ∀ a : ℕ, Tendsto (fun T => 2 * ((L T : ℝ) ^ a / 2 ^ L T)) atTop (𝓝 0) := fun a => by
    have := ((tendsto_pow_const_div_const_pow_of_one_lt a (one_lt_two : (1 : ℝ) < 2)).comp grow).const_mul 2
    rw [mul_zero] at this; exact this
  refine ⟨one, ?_, fun a => ?_, fun r r0 r1 => ?_⟩
  · exact tendsto_atTop_mono (fun T => Nat.le_self_pow (by norm_num) _) grow
  · refine squeeze_zero (fun T => by positivity) (fun T => ?_) (small (2 * a))
    have h1 : (2 : ℝ) ^ L T ≤ T + 2 := by exact_mod_cast lo T
    have h2 : (T : ℝ) + 1 ≤ upTo lengths (T + 1) := by exact_mod_cast least T
    have e : (lengths T : ℝ) ^ a = (L T : ℝ) ^ (2 * a) := by rw [lengths]; push_cast; rw [← pow_mul]
    have T0 : (0 : ℝ) ≤ T := Nat.cast_nonneg T
    rw [e, ← mul_div_assoc, div_le_div_iff₀ (by linarith) (by positivity)]
    have : (2 : ℝ) ^ L T ≤ 2 * upTo lengths (T + 1) := by linarith
    have := mul_le_mul_of_nonneg_left this (by positivity : 0 ≤ (L T : ℝ) ^ (2 * a)); linarith
  · refine squeeze_zero' (Eventually.of_forall fun T => by positivity) ?_ (small 2)
    have s1 : ∀ᶠ T in atTop, r ^ L T < 1 / 4 := ((tendsto_pow_atTop_nhds_zero_of_lt_one r0.le r1).comp grow).eventually (gt_mem_nhds (by norm_num))
    filter_upwards [s1] with T hT
    have h1 : (T : ℝ) + 2 < 2 ^ (L T + 1) := by exact_mod_cast hi T
    have h2 : (upTo lengths (T + 1) : ℝ) ≤ (T + 1) * (L T : ℝ) ^ 2 := by have := most T; rw [lengths] at this; exact_mod_cast this
    have e : r ^ lengths T = (r ^ L T) ^ L T := by rw [lengths, sq, pow_mul]
    have h3 : (r ^ L T) ^ L T ≤ (1 / 4) ^ L T := pow_le_pow_left₀ (by positivity) hT.le _
    rw [e]
    calc _ ≤ (2 ^ (L T + 1) * (L T : ℝ) ^ 2) * (1 / 4) ^ L T := by gcongr; exact h2.trans (by gcongr; linarith)
      _ = 2 * ((L T : ℝ) ^ 2 / 2 ^ L T) := by
        have : (4 : ℝ) ^ L T = 2 ^ L T * 2 ^ L T := by rw [← mul_pow]; norm_num
        rw [one_div, inv_pow, this, pow_succ]; field_simp

section Roots
lemma root_add {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : √(a + b) ≤ √a + √b := by
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  have := Real.sq_sqrt ha; have := Real.sq_sqrt hb; have : 0 ≤ √a * √b := by positivity
  nlinarith

variable {J : ℕ → ℕ}

/-- The last stretch is a small share of a life. -/
theorem Slowly.any (hJ : Slowly J) {ε : ℝ} (hε : 0 < ε) : ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℕ, ∃ M, N ≤ upTo J M ∧ (upTo J M : ℝ) ≤ (1 + ε) * N + C := by
  set θ := ε / (1 + ε) with hθ
  have θ0 : 0 < θ := by positivity
  obtain ⟨T₀, h₀⟩ := eventually_atTop.1 (hJ.done_small 1 1 θ0)
  refine ⟨upTo J (T₀ + 1), Nat.cast_nonneg _, fun N => ?_⟩
  obtain ⟨M, h1, h2⟩ := line_any hJ N
  refine ⟨M, h1, ?_⟩
  have mono : ∀ {a b}, a ≤ b → upTo J a ≤ upTo J b := fun h => sum_le_sum_of_subset (range_mono h)
  rcases le_or_gt M (T₀ + 1) with h | h
  · have : (upTo J M : ℝ) ≤ upTo J (T₀ + 1) := by exact_mod_cast mono h
    have : 0 ≤ (1 + ε) * (N : ℝ) := by positivity
    linarith
  · have h3 : upTo J (M - 1) < N := h2.resolve_left (by omega)
    have h4 := h₀ (M - 1) (by omega)
    have e : M - 1 + 1 = M := by omega
    have N0 := hJ.pos (M - 1)
    rw [pow_one, one_mul, e, div_le_iff₀ (by rwa [e] at N0)] at h4
    have h5 : (upTo J M : ℝ) = upTo J (M - 1) + J (M - 1) := by rw [← e, upTo_succ, e]; push_cast; rfl
    have h6 : (upTo J (M - 1) : ℝ) ≤ N := by exact_mod_cast h3.le
    have h7 : (upTo J M : ℝ) * (1 - θ) ≤ N := by linarith
    have h8 : 1 - θ = 1 / (1 + ε) := by rw [hθ]; field_simp; ring
    rw [h8, mul_one_div, div_le_iff₀ (by positivity)] at h7
    have : (0 : ℝ) ≤ upTo J (T₀ + 1) := Nat.cast_nonneg _
    linarith

/-- `Σ J/√n ≤ 2 √n` over the stretches. -/
lemma Slowly.root_sum (hJ : Slowly J) (M : ℕ) : ∑ T ∈ range M, (J T : ℝ) / √(upTo J (T + 1)) ≤ 2 * √(upTo J M) := by
  induction M with
  | zero => simp
  | succ M ih =>
    rw [sum_range_succ]
    have N0 := hJ.pos M
    have e : (upTo J (M + 1) : ℝ) = upTo J M + J M := by rw [upTo_succ]; push_cast; rfl
    set a := √(upTo J M : ℝ); set b := √(upTo J (M + 1) : ℝ)
    have b0 : 0 < b := Real.sqrt_pos.2 N0
    have a2 : a * a = upTo J M := Real.mul_self_sqrt (Nat.cast_nonneg _)
    have b2 : b * b = upTo J (M + 1) := Real.mul_self_sqrt N0.le
    have : (J M : ℝ) / b ≤ 2 * b - 2 * a := by
      rw [div_le_iff₀ b0]; nlinarith [sq_nonneg (b - a)]
    linarith
end Roots

section Near
universe v v'
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ}

/-- **What the line loses in any body that settles and charges**: no more than `2 m Y √N`, but for a share and a number. -/
theorem line_root [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) (hp : Picks D J pick) {P : Matrix k k ℝ} {m : ℝ} (m0 : 0 < m) (hP : Missed D P m) {t0 : ℕ} {β : ℝ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x)
    {ε : ℝ} (e0 : 0 < ε) (h₀ : St k) (q₀ : k → ℝ) (l₀ : ℕ → u → ℝ) (x₀ : s → ℝ) : ∃ C : ℝ, 0 ≤ C ∧ ∀ N, ∫⁻ w, bel h₀ w * lostR D (lineNext D J pick) (lineAct D pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤ ENNReal.ofReal ((1 + ε) * (2 * m * D.Y) * √N + C) := by
  have hY := D.hY
  set θ := min 1 (ε / 10) with hθ
  have θ0 : 0 < θ := lt_min one_pos (by positivity)
  have θ1 : θ ≤ 1 := min_le_left _ _
  have θ2 : θ ≤ ε / 10 := min_le_right _ _
  obtain ⟨κ, k0, k1, hG⟩ := line_loses H hJ hp θ0 θ1
  set κ' := min (θ / 9) (1 / 8) with hκ'
  have k'0 : 0 < κ' := lt_min (by positivity) (by norm_num)
  obtain ⟨δ, C1, δ0, C10, fin⟩ := fine_root H hJ m0.le hP hβ lit k'0 (min_le_right _ _)
  set A := (1 + θ) * (m * D.Y) with hA
  have A0 : 0 ≤ A := by positivity
  obtain ⟨C, C0, hC⟩ := hG (fun T _ => ENNReal.ofReal (A * (J T / √(upTo J (T + 1))))) (fun T => measurable_const) ⟨δ, δ0, by
    filter_upwards [fin, hJ.done_small 0 (C1 / (κ' * (m * D.Y))) one_pos, hJ.done_small 0 ((C1 / (κ' * (m * D.Y))) ^ 2) one_pos] with T h1 _ h3 h x hh
    obtain ⟨e, he⟩ := h1 h x hh
    refine ⟨e, ?_⟩
    have e1 : ∫⁻ w, bel h w * ENNReal.ofReal (A * (J T / √(upTo J (T + 1)))) = ENNReal.ofReal (A * (J T / √(upTo J (T + 1)))) := by rw [lintegral_mul_const _ (bel_meas h), bel_one, one_mul]
    rw [e1]
    refine ENNReal.ofReal_le_ofReal ?_
    have τ0 := wait_nn (D := D) (spr_pos h)
    have J0 : (0 : ℝ) ≤ J T := Nat.cast_nonneg _
    have N0 := hJ.pos T
    set N := (upTo J (T + 1) : ℝ)
    have sq0 : 0 < √N := Real.sqrt_pos.2 N0
    have sq2 : √N * √N = N := Real.mul_self_sqrt N0.le
    have c2 : C1 / N ≤ κ' * (m * D.Y / √N) := by
      have h4 : C1 / (κ' * (m * D.Y)) ≤ √N := by
        refine Real.le_sqrt_of_sq_le ?_
        rw [pow_zero, mul_one_div, div_le_one N0] at h3; exact h3
      rw [div_le_iff₀ (by positivity)] at h4
      rw [div_le_iff₀ N0]
      calc C1 ≤ √N * (κ' * (m * D.Y)) := h4
        _ = κ' * (m * D.Y / √N) * (√N * √N) := by field_simp
        _ = _ := by rw [sq2]
    have k9 : 1 + 9 * κ' ≤ 1 + θ := by have := min_le_left (θ / 9) (1 / 8); linarith
    have h5 := mul_le_mul_of_nonneg_right k9 (by positivity : 0 ≤ m * D.Y / √N)
    have h6 : (1 + 8 * κ') * (m * D.Y / √N) + C1 / N ≤ (1 + θ) * (m * D.Y / √N) := by linarith
    have h7 := mul_le_mul_of_nonneg_left h6 J0
    have h8 : 0 ≤ κ * (J T * (D.E * spr h).trace) := by positivity
    have e2 : A * (J T / √N) = J T * ((1 + θ) * (m * D.Y / √N)) := by rw [hA]; ring
    rw [e2]; linarith⟩ h₀ q₀ l₀ x₀
  obtain ⟨C', C'0, hN⟩ := hJ.any θ0
  set a := (1 + θ) * A * 2 with ha
  have a0 : 0 ≤ a := by positivity
  refine ⟨a * √C' + C, by positivity, fun N => ?_⟩
  obtain ⟨M, h1, h2⟩ := hN N
  refine (lintegral_mono fun w => mul_le_mul_right (lost_mono h1 0 x₀ w _) _).trans ((hC M).trans ?_)
  have e1 : ∀ T, ∫⁻ w, bel h₀ w * ENNReal.ofReal (A * (J T / √(upTo J (T + 1)))) = ENNReal.ofReal (A * (J T / √(upTo J (T + 1)))) := fun T => by rw [lintegral_mul_const _ (bel_meas h₀), bel_one, one_mul]
  simp only [e1]
  rw [← ENNReal.ofReal_sum_of_nonneg fun T _ => by positivity, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (mul_nonneg (by positivity) (sum_nonneg fun T _ => by positivity)) C0]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [← mul_sum]
  have h3 := mul_le_mul_of_nonneg_left (hJ.root_sum M) (mul_nonneg (by linarith : 0 ≤ 1 + θ) A0)
  have h4 : √(upTo J M : ℝ) ≤ (1 + θ) * √N + √C' := by
    refine (Real.sqrt_le_sqrt h2).trans ((root_add (by positivity) C'0).trans (add_le_add ?_ le_rfl))
    rw [Real.sqrt_mul (by positivity)]
    refine mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _)
    rw [Real.sqrt_le_left (by positivity)]; nlinarith
  have h5 := mul_le_mul_of_nonneg_left h4 a0
  have h6 : a * (1 + θ) ≤ (1 + ε) * (2 * m * D.Y) := by
    have : (1 + θ) * (1 + θ) * (1 + θ) ≤ 1 + ε := by nlinarith [mul_nonneg θ0.le θ0.le, mul_nonneg θ0.le (by linarith : 0 ≤ 1 - θ), mul_nonneg (mul_nonneg θ0.le θ0.le) (by linarith : 0 ≤ 1 - θ)]
    have := mul_le_mul_of_nonneg_right this (by positivity : 0 ≤ 2 * m * D.Y)
    rw [ha, hA]; linarith
  have h7 := mul_le_mul_of_nonneg_right h6 (Real.sqrt_nonneg (N : ℝ))
  have e3 : (1 + θ) * A * (2 * √(upTo J M : ℝ)) = a * √(upTo J M : ℝ) := by rw [ha]; ring
  rw [e3] at h3
  linarith

/-- **From what is lost to real pay.** An agent whose loss keeps within `u`, where `u` goes slowly and no other's loss is less than a share of it, earns within that share of any other. -/
theorem to_pay {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ} {top cap : (k → ℝ) → ℝ} (H : Roofed D P Z W η b top cap) (mt : Modest top) (mc : Modest cap)
    {L₁ R₁ : Type*} [Fintype L₁] [Nonempty L₁] [MeasurableSpace R₁] {nx₁ : R₁ → L₁ → (s → ℝ) → ℝ → R₁} {b₁ : R₁ → St k} {σ₁ : ℕ → R₁ → L₁ → u → ℝ} (r₁ : R₁)
    {h₀ : St k} (hb : b₁ r₁ = h₀) (x₀ : s → ℝ) {a : ℕ → ℝ} {c c₁ C : ℝ} (c0 : 0 ≤ c) (c10 : 0 ≤ c₁) (C0 : 0 ≤ C) (up : ∀ N, ∫⁻ w, bel h₀ w * lostR D nx₁ σ₁ N 0 x₀ w r₁ ≤ ENNReal.ofReal (a N)) (slow : ∀ N, a (N + 1) ≤ a N + c₁)
    (lo : ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ),
      ENNReal.ofReal (a N) ≤ ENNReal.ofReal c * (∫⁻ w, bel h₀ w * lostR D nx σ N 0 x₀ w r₀) + ENNReal.ofReal C) {ε : ℝ} (hε : 0 < ε) :
    ∃ C' : ℝ, 0 ≤ C' ∧ ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ) (X : ℝ≥0∞),
      ∫⁻ w, bel h₀ w * below D P top nx σ N 0 x₀ w r₀ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + X →
      ∫⁻ w, bel h₀ w * below D P top nx₁ σ₁ N 0 x₀ w r₁ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + ENNReal.ofReal ((1 + ε) * c) * X + ENNReal.ofReal C' := by
  have CH := H.charged
  obtain ⟨J, hJ⟩ := exists_pow_lt_of_lt_one (show 0 < ε / (1 + ε) by positivity) CH.st1
  set e := 1 - (1 - η / b) ^ J with he
  have e1 : 1 ≤ (1 + ε) * e := by
    have := (lt_div_iff₀ (by positivity : (0 : ℝ) < 1 + ε)).1 hJ
    rw [he]; linarith
  have e0 : 0 < e := pos_of_mul_pos_right (by linarith : 0 < (1 + ε) * e) (by positivity)
  set fl := ∫⁻ w, bel h₀ w * ENNReal.ofReal (off D Z W w x₀ + slack D Z W cap w + brings D Z W * (b / η)) with hfl
  set fi := ∫⁻ w, bel h₀ w * ENNReal.ofReal (cap w - D.worth Z w x₀) with hfi
  have fl_fin : fl ≠ ⊤ := modest_mean (((off_modest x₀).add (slack_modest mc)).add (modest_const _)) h₀
  have fi_fin : fi ≠ ⊤ := modest_mean (first_modest mc x₀) h₀
  have slow' : ∀ n j, a (n + j) ≤ a n + j * c₁ := fun n j => by
    induction j with
    | zero => simp
    | succ j ih => have := slow (n + j); push_cast; rw [← add_assoc]; linarith
  have f1 : c / e ≤ (1 + ε) * c := by rw [div_le_iff₀ e0]; have := mul_le_mul_of_nonneg_left e1 c0; linarith
  refine ⟨fi.toReal + c / e * fl.toReal + C + J * c₁, by have := ENNReal.toReal_nonneg (a := fi); have := ENNReal.toReal_nonneg (a := fl); positivity, fun {L R} _ _ _ {nx b' σ} K r₀ hr N X hX => ?_⟩
  set Eb := ∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w) with hEb
  have Eb_fin : Eb ≠ ⊤ := modest_mean (gap_modest mt) h₀
  have up1 := below_most (b' := b₁) (nx := nx₁) (σ := σ₁) H mt mc N x₀ r₁
  rw [hb] at up1
  have key : ENNReal.ofReal (a N) ≤ ENNReal.ofReal (c / e) * (X + fl) + ENNReal.ofReal C + ENNReal.ofReal (J * c₁) := by
    rcases le_or_gt N J with h | h
    · have h1 := lo K r₀ hr 0
      have h2 := slow' 0 N
      rw [zero_add] at h2
      have h3 : (N : ℝ) * c₁ ≤ J * c₁ := mul_le_mul_of_nonneg_right (by exact_mod_cast h) c10
      simp only [lostR, mul_zero, lintegral_zero, zero_add] at h1
      refine (ENNReal.ofReal_le_ofReal (h2.trans (add_le_add le_rfl h3))).trans (ENNReal.ofReal_add_le.trans (add_le_add (h1.trans (le_add_left le_rfl)) le_rfl))
    · obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_lt h
      set n' := n + 1 with hn'
      have e2 : J + n + 1 = J + n' := by omega
      rw [e2] at hX ⊢
      have b1 := below_least H mt mc K J n' x₀ r₀
      rw [hr] at b1
      have b2 := b1.trans (add_le_add hX le_rfl)
      rw [add_assoc] at b2
      have b3 := (ENNReal.add_le_add_iff_left (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) Eb_fin)).1 b2
      have h1 := lo K r₀ hr n'
      have h2 := slow' n' J
      rw [add_comm n' J] at h2
      refine (ENNReal.ofReal_le_ofReal h2).trans (ENNReal.ofReal_add_le.trans (add_le_add (h1.trans (add_le_add ?_ le_rfl)) le_rfl))
      have e3 : ENNReal.ofReal c = ENNReal.ofReal (c / e) * ENNReal.ofReal e := by rw [← ENNReal.ofReal_mul (by positivity)]; congr 1; field_simp
      rw [e3, mul_assoc]; exact mul_le_mul_right b3 _
  refine up1.trans ((add_le_add le_rfl ((up N).trans key)).trans ?_)
  change N * Eb + fi + _ ≤ _
  have fi' : fi = ENNReal.ofReal fi.toReal := (ENNReal.ofReal_toReal fi_fin).symm
  have fl' : ENNReal.ofReal (c / e) * fl = ENNReal.ofReal (c / e * fl.toReal) := by rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_toReal fl_fin]
  have t1 := ENNReal.toReal_nonneg (a := fi); have t2 := ENNReal.toReal_nonneg (a := fl)
  calc _ = N * Eb + ENNReal.ofReal (c / e) * X + (fi + ENNReal.ofReal (c / e) * fl + ENNReal.ofReal C + ENNReal.ofReal (J * c₁)) := by ring
    _ ≤ _ := by
      refine add_le_add (add_le_add le_rfl (mul_le_mul_left (ENNReal.ofReal_le_ofReal f1) _)) (le_of_eq ?_)
      rw [fl']; nth_rw 1 [fi']
      rw [← ENNReal.ofReal_add t1 (by positivity), ← ENNReal.ofReal_add (by positivity) C0, ← ENNReal.ofReal_add (by positivity) (by positivity)]

/-- **Two or more missed directions**: the line is within `4 √g m/(m - 1)`, but for a share and a number, of any agent on any record. The line is told neither `N`, nor `m`, nor `g`. -/
theorem near_two [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) (hp : Picks D J pick) {P : Matrix k k ℝ} {m g : ℝ} {S : Matrix s s ℝ} (two : 1 < m) (hP : Missed D P m) (hS : Stores D P S g) {t0 : ℕ} {β : ℝ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x)
    {ε : ℝ} (e0 : 0 < ε) (h₀ : St k) (q₀ : k → ℝ) (l₀ : ℕ → u → ℝ) (x₀ : s → ℝ) : ∃ (a : ℕ → ℝ) (c₁ C : ℝ), 0 ≤ c₁ ∧ 0 ≤ C ∧ (∀ N, ∫⁻ w, bel h₀ w * lostR D (lineNext D J pick) (lineAct D pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤ ENNReal.ofReal (a N)) ∧ (∀ N, a (N + 1) ≤ a N + c₁) ∧
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ),
        ENNReal.ofReal (a N) ≤ ENNReal.ofReal ((1 + ε) * (4 * √g * m / (m - 1))) * (∫⁻ w, bel h₀ w * lostR D nx σ N 0 x₀ w r₀) + ENNReal.ofReal C := by
  have hY := D.hY
  have g0 := hS.pos
  have m0 : 0 < m := by linarith
  have m1 : 0 < m - 1 := by linarith
  obtain ⟨C, C0, hC⟩ := line_root H hJ hp m0 hP hβ lit e0 h₀ q₀ l₀ x₀
  set A := (1 + ε) * (2 * m * D.Y) with hA
  have A0 : 0 ≤ A := by positivity
  set c0 := (D.Y ^ 2 * (D.E⁻¹ * (spr h₀)⁻¹).trace + far D S h₀ x₀) / (2 * g) with hc0
  set F := A * √g / ((m - 1) * D.Y) with hF
  have F0 : 0 ≤ F := by positivity
  refine ⟨fun N => A * √N + C, A, F * |c0| + C, A0, by positivity, hC, fun N => ?_, fun {L R} _ _ _ {nx b' σ} K r₀ hr N => ?_⟩
  · have : √((N + 1 : ℕ) : ℝ) ≤ √N + 1 := by push_cast; exact (root_add (Nat.cast_nonneg _) zero_le_one).trans (by rw [Real.sqrt_one])
    have := mul_le_mul_of_nonneg_left this A0
    simp only; linarith
  · have f := floor_slow K hP hS N r₀ x₀
    rw [hr] at f
    set Lo := ∫⁻ w, bel h₀ w * lostR D nx σ N 0 x₀ w r₀ with hLo
    have q1 : A * √(N : ℝ) = F * ((m - 1) * (D.Y * √(N / g))) := by
      rw [hF, Real.sqrt_div (Nat.cast_nonneg _)]; field_simp
    have q2 : F * 2 = (1 + ε) * (4 * √g * m / (m - 1)) := by rw [hF, hA]; field_simp; ring
    calc _ = ENNReal.ofReal F * ENNReal.ofReal ((m - 1) * (D.Y * √(N / g))) + ENNReal.ofReal C := by rw [← ENNReal.ofReal_mul F0, ← q1, ENNReal.ofReal_add (by positivity) C0]
      _ ≤ ENNReal.ofReal F * (2 * Lo + ENNReal.ofReal |c0|) + ENNReal.ofReal C := add_le_add (mul_le_mul_right (f.trans (add_le_add le_rfl (ENNReal.ofReal_le_ofReal (le_abs_self _)))) _) le_rfl
      _ = _ := by
        rw [mul_add, ← mul_assoc, show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by norm_num, ← ENNReal.ofReal_mul F0, q2, ← ENNReal.ofReal_mul F0, add_assoc, ← ENNReal.ofReal_add (by positivity) C0]
end Near

/-! ### Kicks that tell too -/

section Late
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ}

/-- **Late kicks tell nothing new to speak of**: what all a life's kicks reach is within any share of what the first few do. -/
theorem kicks_late (H : Calms D V ρ) {P : Matrix k k ℝ} {m : ℝ} (hP : Missed D P m) {t0 : ℕ} {β : ℝ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x) {ε : ℝ} (hε : 0 < ε) :
    ∃ t1, (∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t1 *ᵥ x) ∧ ∀ t x, x ⬝ᵥ kicks D t *ᵥ x ≤ (1 + ε) * (x ⬝ᵥ kicks D t1 *ᵥ x) := by
  obtain ⟨a, a0, ha⟩ := dies H
  have CE := D.E_pos.inv
  set v := lot fun o => D.κ o ⬝ᵥ V *ᵥ D.κ o with hv
  have v0 : 0 ≤ v := lot_nonneg fun o => form_nonneg H.psd _
  set c := a * (D.E * D.E⁻¹).trace ^ 2 * v with hc
  have c0 : 0 ≤ c := by positivity
  have one : ∀ (x : k → ℝ) i, (lot fun o => (x ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) ^ 2) ≤ c * ρ ^ i * (x ⬝ᵥ D.E *ᵥ x) := fun x i => by
    have x0 := form_nonneg D.E_pos x
    have h1 : ∀ o, (x ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) ^ 2 ≤ (x ⬝ᵥ D.E *ᵥ x) * (a * ρ ^ i * (D.E * D.E⁻¹).trace ^ 2) * (D.κ o ⬝ᵥ V *ᵥ D.κ o) := fun o => by
      have h2 := ha CE (D.κ o) i
      generalize D.H *ᵥ (D.L ^ i *ᵥ D.κ o) = y at h2 ⊢
      have h3 : tl D D.E⁻¹ y = y ⬝ᵥ D.E⁻¹ *ᵥ y := by rw [tl, mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec, dotProduct_comm]
      have h4 := form_sq_le D.E_pos x (D.E⁻¹ *ᵥ y)
      have h5 : D.E *ᵥ (D.E⁻¹ *ᵥ y) = y := by rw [mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec]
      rw [h5, dotProduct_comm (D.E⁻¹ *ᵥ y)] at h4
      rw [h3] at h2
      calc _ ≤ _ := h4
        _ ≤ (x ⬝ᵥ D.E *ᵥ x) * _ := mul_le_mul_of_nonneg_left h2 x0
        _ = _ := by ring
    refine (lot_le h1).trans (le_of_eq ?_)
    rw [lot_mul]; ring
  have same : ∀ (x : k → ℝ) i o, (x - P *ᵥ (D.E *ᵥ x)) ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o) = x ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o) := fun x i o => by
    rw [sub_dotProduct, ← move hP.symm, hP.calm, dotProduct_zero, sub_zero]
  have size : ∀ x : k → ℝ, (x - P *ᵥ (D.E *ᵥ x)) ⬝ᵥ D.E *ᵥ (x - P *ᵥ (D.E *ᵥ x)) = x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x) := fun y => by
    have a1 : (P *ᵥ (D.E *ᵥ y)) ⬝ᵥ D.E *ᵥ y = (D.E *ᵥ y) ⬝ᵥ P *ᵥ (D.E *ᵥ y) := dotProduct_comm _ _
    have a2 : y ⬝ᵥ D.E *ᵥ (P *ᵥ (D.E *ᵥ y)) = (D.E *ᵥ y) ⬝ᵥ P *ᵥ (D.E *ᵥ y) := move D.E_symm _ _
    have a3 : (P *ᵥ (D.E *ᵥ y)) ⬝ᵥ D.E *ᵥ (P *ᵥ (D.E *ᵥ y)) = (D.E *ᵥ y) ⬝ᵥ P *ᵥ (D.E *ᵥ y) := by
      generalize D.E *ᵥ y = z
      rw [← move hP.symm, mulVec_mulVec, mulVec_mulVec, hP.proj]
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, a1, a2, a3]; ring
  have two : ∀ (x : k → ℝ) i, (lot fun o => (x ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) ^ 2) ≤ c * ρ ^ i * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) := fun x i => by
    have := one (x - P *ᵥ (D.E *ᵥ x)) i
    simp only [same, size] at this; exact this
  have r1 : 0 < 1 - ρ := by linarith [H.r1]
  obtain ⟨n, hn⟩ : ∃ n : ℕ, c * ρ ^ n / (1 - ρ) ≤ ε * β := by
    have := ((tendsto_pow_atTop_nhds_zero_of_lt_one H.r0 H.r1).const_mul (c / (1 - ρ)))
    rw [mul_zero] at this
    obtain ⟨n, hn⟩ := (this.eventually (ge_mem_nhds (by positivity : 0 < ε * β))).exists
    exact ⟨n, by rw [mul_div_right_comm]; exact hn⟩
  have up : ∀ (x : k → ℝ) {i j}, i ≤ j → x ⬝ᵥ kicks D i *ᵥ x ≤ x ⬝ᵥ kicks D j *ᵥ x := fun x i j h => by
    rw [kicks_form, kicks_form]; exact sum_le_sum_of_subset_of_nonneg (range_mono h) fun _ _ _ => lot_nonneg fun _ => sq_nonneg _
  set t1 := max t0 n with ht1
  have lit1 : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t1 *ᵥ x := fun x => (lit x).trans (up x (le_max_left _ _))
  refine ⟨t1, lit1, fun t x => (up x (le_max_right t1 t)).trans ?_⟩
  obtain ⟨j, hj⟩ := Nat.exists_eq_add_of_le (le_max_left t1 t)
  rw [hj]
  set X := x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x) with hX
  have X0 : 0 ≤ X := by rw [hX, ← size]; exact form_nonneg D.E_pos _
  have geo : ∀ j, x ⬝ᵥ kicks D (t1 + j) *ᵥ x ≤ x ⬝ᵥ kicks D t1 *ᵥ x + c * X * ρ ^ t1 * ((1 - ρ ^ j) / (1 - ρ)) := fun j => by
    induction j with
    | zero => simp
    | succ j ih =>
      have h1 := two x (t1 + j)
      have e : x ⬝ᵥ kicks D (t1 + (j + 1)) *ᵥ x = x ⬝ᵥ kicks D (t1 + j) *ᵥ x + lot fun o => (x ⬝ᵥ D.H *ᵥ (D.L ^ (t1 + j) *ᵥ D.κ o)) ^ 2 := by
        rw [kicks_form, kicks_form, ← add_assoc, sum_range_succ]
      rw [e]
      refine (add_le_add ih h1).trans (le_of_eq ?_)
      rw [pow_add]; field_simp; ring
  refine (geo j).trans ?_
  have r0 := H.r0
  have h1 : (1 - ρ ^ j) / (1 - ρ) ≤ 1 / (1 - ρ) := by gcongr; linarith [pow_nonneg r0 j]
  have h2 : ρ ^ t1 ≤ ρ ^ n := pow_le_pow_of_le_one r0 H.r1.le (le_max_right _ _)
  have h3 : c * X * ρ ^ t1 * ((1 - ρ ^ j) / (1 - ρ)) ≤ ε * (β * X) := by
    calc _ ≤ c * X * ρ ^ n * (1 / (1 - ρ)) := mul_le_mul (mul_le_mul_of_nonneg_left h2 (by positivity)) h1 (div_nonneg (by linarith [pow_le_one₀ (n := j) r0 H.r1.le]) r1.le) (by positivity)
      _ = c * ρ ^ n / (1 - ρ) * X := by ring
      _ ≤ ε * β * X := mul_le_mul_of_nonneg_right hn X0
      _ = _ := by ring
  have h4 := mul_le_mul_of_nonneg_left (lit1 x) hε.le
  linarith

/-- What a place that only the kicks move tells, by `T`, weighed by `c`, in `n` acts. -/
noncomputable def strolls (D : Slow s u k O) (c : ℕ → ℕ → ℝ) (T : (s → ℝ) → ℝ) : ℕ → ℕ → (s → ℝ) → ℝ
  | 0, _, _ => 0
  | n + 1, t, f => lot fun o => c n (t + 1) * T (D.L *ᵥ f + D.κ o) + strolls D c T n (t + 1) (D.L *ᵥ f + D.κ o)

lemma strolls_nn {c : ℕ → ℕ → ℝ} (c0 : ∀ n t, 0 ≤ c n t) {T : (s → ℝ) → ℝ} (T0 : ∀ f, 0 ≤ T f) (n) : ∀ t f, 0 ≤ strolls D c T n t f := by
  induction n with
  | zero => exact fun _ _ => le_rfl
  | succ n ih => exact fun t f => lot_nonneg fun o => add_nonneg (mul_nonneg (c0 _ _) (T0 _)) (ih _ _)

lemma strolls_meas {X : Type*} [MeasurableSpace X] {c : ℕ → ℕ → ℝ} {T : X → (s → ℝ) → ℝ} (hT : ∀ f, Measurable fun w => T w f) (n) : ∀ t f, Measurable fun w => strolls D c (T w) n t f := by
  induction n with
  | zero => exact fun _ _ => measurable_const
  | succ n ih => exact fun t f => Finset.measurable_sum _ fun o _ => (((hT _).const_mul _).add (ih _ _)).const_mul _

/-- The mean of a square over a kick. -/
lemma lot_kick (y : k → ℝ) (a : ℝ) (i : ℕ) : (lot fun o => (a + y ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) ^ 2) = a ^ 2 + lot fun o => (y ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) ^ 2 := by
  have z : (lot fun o => y ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) = 0 := by
    rw [lot, ← mul_sum, ← dotProduct_sum, ← mulVec_sum, ← mulVec_sum, D.even]; simp
  have e : ∀ o, (a + y ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) ^ 2 = a ^ 2 + (2 * a) * (y ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) + (y ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) ^ 2 := fun o => by ring
  simp only [e]; rw [lot_add, lot_add, lot_const, lot_mul, z]; ring

/-- The same worked out: the place's own way, and what the kicks reach. -/
lemma strolls_form (c : ℕ → ℕ → ℝ) (v : k → k → ℝ) (a : k → ℝ) (n) : ∀ t f, strolls D c (fun f => ∑ i, (a i + v i ⬝ᵥ D.H *ᵥ f) ^ 2) n t f =
    ∑ i ∈ range n, c (n - 1 - i) (t + 1 + i) * ∑ j, ((a j + v j ⬝ᵥ D.H *ᵥ (D.L ^ (i + 1) *ᵥ f)) ^ 2 + v j ⬝ᵥ kicks D (i + 1) *ᵥ v j) := by
  induction n with
  | zero => intro t f; simp [strolls]
  | succ n ih =>
    intro t f
    simp only [strolls, ih]
    have e1 : ∀ (i : ℕ) (j : k) (o : O), a j + v j ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ (D.L *ᵥ f + D.κ o)) = (a j + v j ⬝ᵥ D.H *ᵥ (D.L ^ (i + 1) *ᵥ f)) + v j ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o) := fun i j o => by
      rw [mulVec_add (D.L ^ i), mulVec_add, dotProduct_add, mulVec_mulVec f, ← pow_succ]; ring
    have e0 : ∀ (j : k) (o : O), a j + v j ⬝ᵥ D.H *ᵥ (D.L *ᵥ f + D.κ o) = (a j + v j ⬝ᵥ D.H *ᵥ (D.L ^ (0 + 1) *ᵥ f)) + v j ⬝ᵥ D.H *ᵥ (D.L ^ 0 *ᵥ D.κ o) := fun j o => by
      have := e1 0 j o; rwa [pow_zero, one_mulVec] at this
    have k1 : ∀ i j, v j ⬝ᵥ kicks D (i + 1) *ᵥ v j = v j ⬝ᵥ kicks D i *ᵥ v j + lot fun o => (v j ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) ^ 2 := fun i j => by
      rw [kicks_form, kicks_form, sum_range_succ]
    rw [lot_add, lot_mul, lot_sum, lot_sum, sum_range_succ']
    simp only [lot_mul, lot_sum]
    rw [add_comm]
    congr 1
    · refine sum_congr rfl fun i _ => ?_
      rw [show n + 1 - 1 - (i + 1) = n - 1 - i by omega, show t + 1 + (i + 1) = t + 1 + 1 + i by ring]
      congr 1; refine sum_congr rfl fun j _ => ?_
      rw [lot_add, lot_const]; simp only [e1]; rw [lot_kick, k1 (i + 1) j]; ring
    · rw [show n + 1 - 1 - 0 = n by omega, add_zero]
      congr 1; refine sum_congr rfl fun j _ => ?_
      simp only [e0]; rw [lot_kick, k1 0 j, kicks_form]; simp
end Late

section Floor
variable {s u k O L R : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] [Fintype L] [Nonempty L] [MeasurableSpace R] {D : Slow s u k O}
variable {nx : R → L → (s → ℝ) → ℝ → R} {b : R → St k} {σ : ℕ → R → L → u → ℝ}

/-- What the best place and one only kicked tell of the questions `v`. -/
noncomputable def shown (D : Slow s u k O) (v : k → (k → ℝ) → k → ℝ) (w : k → ℝ) (f : s → ℝ) : ℝ := ∑ i, (v i w ⬝ᵥ D.E *ᵥ w + v i w ⬝ᵥ D.H *ᵥ f) ^ 2

/-- What is yet asked, in squares, `n` acts from the `t`-th. -/
noncomputable def asked (D : Slow s u k O) (q : ℕ → ℝ) (n t : ℕ) : ℝ := (∑ i ∈ range n, q (t + i) ^ 2) / 2 / D.Y ^ 2

lemma asked_nn (q : ℕ → ℝ) (n t) : 0 ≤ asked D q n t := div_nonneg (div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) zero_le_two) (sq_nonneg _)

set_option maxHeartbeats 1000000 in
/-- **A floor for any agent on any record, where the kicks and the best place tell too.** The questions `v i w` may be of anything. What a place tells splits in what strays brought it, bounded by their price, and what it would have told without them. -/
theorem floor_kicked (K : Keeps D nx b σ) {S : Matrix s s ℝ} {γ : ℝ} (hS : Stores D D.E⁻¹ S γ) {g : k → k → ℝ} (hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) {v : k → (k → ℝ) → k → ℝ} (mv : ∀ i, Measurable (v i))
    {B : ℝ} (B0 : 0 ≤ B) (hB : ∀ w y, ∑ i, (v i w ⬝ᵥ y) ^ 2 ≤ B * (y ⬝ᵥ D.E⁻¹ *ᵥ y)) {ρ : ℝ} (hρ : 0 < ρ) {q : ℕ → ℝ} {C : ℝ} (q0 : ∀ t, 0 ≤ q t) (C0 : 0 ≤ C) (hC : ∀ t n, asked D q n (t + 1) ≤ C) (n) :
    ∀ t r x f, ENNReal.ofReal (∑ i ∈ range n, q (t + i)) * (∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) ≤
      ENNReal.ofReal (1 + C * ((1 + 1 / ρ) * B * (2 * γ))) * (∫⁻ w, bel (b r) w * lostR D nx σ n t x w r) + ENNReal.ofReal ((∑ i ∈ range n, q (t + i) ^ 2) / 2) * (∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr (b r))⁻¹ *ᵥ v i w)) +
        (ENNReal.ofReal (C * ((1 + 1 / ρ) * B)) * (∫⁻ w, bel (b r) w * ENNReal.ofReal ((x - D.rest w - f) ⬝ᵥ S *ᵥ (x - D.rest w - f))) + ENNReal.ofReal (1 + ρ) * ∫⁻ w, bel (b r) w * ENNReal.ofReal (strolls D (asked D q) (shown D v w) n t f)) := by
  have hv : 0 < D.Y ^ 2 := by have := D.hY; positivity
  have γ0 := hS.pos
  set A := (1 + 1 / ρ) * B with hA
  have A0 : 0 ≤ A := by positivity
  have mk : ∀ P : Matrix k k ℝ, Measurable fun w => ∑ i, v i w ⬝ᵥ P *ᵥ v i w := fun P => Finset.measurable_sum _ fun i _ => meas_dot (mv i) (meas_mulVec measurable_const (mv i))
  have mg : Measurable fun w => ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w) := (Finset.measurable_sum _ fun i _ => meas_dot measurable_const (mv i)).ennreal_ofReal
  have msh : ∀ f, Measurable fun w => shown D v w f := fun f => Finset.measurable_sum _ fun i _ => ((meas_dot (mv i) (meas_mulVec measurable_const measurable_id)).add (meas_dot (mv i) measurable_const)).pow_const 2
  have sh0 : ∀ w f, 0 ≤ shown D v w f := fun w f => sum_nonneg fun i _ => sq_nonneg _
  have mst : ∀ n t f, Measurable fun w => strolls D (asked D q) (shown D v w) n t f := fun n t f => strolls_meas msh n t f
  have st0 : ∀ w n t f, 0 ≤ strolls D (asked D q) (shown D v w) n t f := fun w n t f => strolls_nn (asked_nn q) (sh0 w) n t f
  have mS : ∀ x f, Measurable fun w => (x - D.rest w - f) ⬝ᵥ S *ᵥ (x - D.rest w - f) := fun x f => by
    have : Measurable fun w => x - D.rest w - f := by simp only [← pull_eq]; exact ((meas_mulVec measurable_const measurable_id).const_sub _).sub_const _
    exact meas_dot this (meas_mulVec measurable_const this)
  induction n with
  | zero => intro t r x f; simp
  | succ n ih =>
    intro t r x f
    set h := b r with hh
    set S1 := ∫⁻ w, bel h w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w) with hS1
    set Kn := ∫⁻ w, bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w) with hKn
    have k0 : ∀ w, 0 ≤ ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w := fun w => sum_nonneg fun i _ => form_nonneg (spr_pos h).inv _
    have tr0 : 0 ≤ (D.E * spr h).trace := by rw [hg]; exact sum_nonneg fun i _ => form_nonneg (spr_pos h) _
    have one : ∀ l, ENNReal.ofReal (q t) * S1 ≤ (∫⁻ w, bel h w * ENNReal.ofReal (D.lacks w x (σ t r l))) + ENNReal.ofReal (q t ^ 2 / 2) * Kn := fun l => by
      have h1 : ∀ w, ENNReal.ofReal (q t) * (bel h w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) ≤ ENNReal.ofReal ((D.E * spr h).trace / 2) * bel h w + ENNReal.ofReal (q t ^ 2 / 2) * (bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w)) := fun w => by
        have h2 : q t * ∑ i, g i ⬝ᵥ v i w ≤ (D.E * spr h).trace / 2 + q t ^ 2 / 2 * ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w := by
          rw [hg, mul_sum, mul_sum, sum_div, ← sum_add_distrib]
          refine sum_le_sum fun i _ => ?_
          have h3 := upto (spr_pos h).inv (g i) (q t • v i w)
          rw [nonsing_inv_nonsing_inv _ (spr_pos h).det_pos.ne'.isUnit, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct] at h3
          simp only [smul_eq_mul] at h3; linarith
        have h4 := ENNReal.ofReal_le_ofReal h2
        rw [ENNReal.ofReal_mul (q0 t), ENNReal.ofReal_add (by positivity) (mul_nonneg (by positivity) (k0 w)), ENNReal.ofReal_mul (by positivity)] at h4
        calc _ = bel h w * (ENNReal.ofReal (q t) * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) := by ring
          _ ≤ bel h w * _ := mul_le_mul_right h4 _
          _ = _ := by ring
      have h5 := lintegral_mono (μ := volume) h1
      rw [int_mul _ (bel_meas h) mg, lintegral_add_left ((bel_meas h).const_mul _), lintegral_const_mul _ (bel_meas h), bel_one, mul_one, int_mul _ (bel_meas h) (mk _).ennreal_ofReal] at h5
      exact h5.trans (add_le_add (lacks_mean h x _) le_rfl)
    rw [lostR_mean K]
    set Lo : L → O → ℝ≥0∞ := fun l o => ∫⁻ y, ENNReal.ofReal (Belief.normal (D.H *ᵥ come D x (σ t r l) o ⬝ᵥ (b r).1) (Belief.spread (D.Y ^ 2) (spr (b r)) (D.H *ᵥ come D x (σ t r l) o)) y) * ∫⁻ w, bel (b (nx r l (come D x (σ t r l) o) y)) w * lostR D nx σ n (t + 1) (come D x (σ t r l) o) w (nx r l (come D x (σ t r l) o) y) with hLo
    set sh : L → ℝ≥0∞ := fun l => ∫⁻ w, bel h w * ENNReal.ofReal (D.lacks w x (σ t r l)) with hsh
    set X := (∑ i ∈ range n, q (t + 1 + i) ^ 2) / 2 with hX
    have X0 : 0 ≤ X := div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) zero_le_two
    set a := ENNReal.ofReal X with ha
    set F := ENNReal.ofReal (1 + C * (A * (2 * γ))) with hF
    set c := ENNReal.ofReal (C * A) with hc
    set e := ENNReal.ofReal (1 + ρ) with he
    set Sl := ENNReal.ofReal (∑ i ∈ range n, q (t + 1 + i)) with hSl
    set Vz := ∫⁻ w, bel h w * ENNReal.ofReal ((x - D.rest w - f) ⬝ᵥ S *ᵥ (x - D.rest w - f)) with hVz
    set st : O → (k → ℝ) → ℝ := fun o w => asked D q n (t + 1) * shown D v w (D.L *ᵥ f + D.κ o) + strolls D (asked D q) (shown D v w) n (t + 1) (D.L *ᵥ f + D.κ o) with hst
    have stp : ∀ o w, 0 ≤ st o w := fun o w => add_nonneg (mul_nonneg (asked_nn _ _ _) (sh0 _ _)) (st0 _ _ _ _)
    -- later acts, and this one
    have after : ∀ l o, Sl * S1 ≤ F * Lo l o + a * Kn + ENNReal.ofReal (C * (A * (2 * γ))) * sh l + c * Vz + e * ∫⁻ w, bel h w * ENNReal.ofReal (st o w) := fun l o => by
      set x' := come D x (σ t r l) o with hx'
      set z := D.H *ᵥ x' with hz
      set f' := D.L *ᵥ f + D.κ o with hf'
      set ζ' : (k → ℝ) → s → ℝ := fun w => drive D (x - D.rest w - f) (σ t r l - D.act w x) with hζ'
      have eζ : ∀ w, x' - D.rest w - f' = ζ' w := fun w => by
        have h1 := come_rest (D := D) x w (σ t r l) o (x - D.rest w - f)
        rw [sub_sub_cancel, ← hx', ← hf'] at h1
        rw [hζ']; simp only; rw [← h1]; abel
      have reads : ∀ i w, v i w ⬝ᵥ z = (v i w ⬝ᵥ D.E *ᵥ w + v i w ⬝ᵥ D.H *ᵥ f') + v i w ⬝ᵥ D.H *ᵥ ζ' w := fun i w => by
        have h1 : x' = D.rest w + f' + ζ' w := by rw [← eζ]; abel
        rw [hz, h1, mulVec_add, mulVec_add, D.rest_paid, dotProduct_add, dotProduct_add]
      set p : ℝ → ℝ≥0∞ := fun y => ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) with hp
      have mp : Measurable p := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
      have e1 : ∀ {G : (k → ℝ) → ℝ≥0∞}, Measurable G → ∫⁻ y, p y * ∫⁻ w, bel (D.eye.nx h z y) w * G w = ∫⁻ w, bel h w * G w := fun hG => stays (D := D.eye) hG h z
      set G1 : (k → ℝ) → ℝ≥0∞ := fun w => ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2) with hG1
      set G2 : (k → ℝ) → ℝ≥0∞ := fun w => ENNReal.ofReal ((x' - D.rest w - f') ⬝ᵥ S *ᵥ (x' - D.rest w - f')) with hG2
      set G3 : (k → ℝ) → ℝ≥0∞ := fun w => ENNReal.ofReal (strolls D (asked D q) (shown D v w) n (t + 1) f') with hG3
      have m1 : Measurable G1 := ((mk _).add ((Finset.measurable_sum _ fun i _ => (meas_dot (mv i) measurable_const).pow_const 2).div_const _)).ennreal_ofReal
      have m2 : Measurable G2 := (mS x' f').ennreal_ofReal
      have m3 : Measurable G3 := (mst n (t + 1) f').ennreal_ofReal
      set G : (k → ℝ) → ℝ≥0∞ := fun w => a * G1 w + (c * G2 w + e * G3 w) with hG
      have mG : Measurable G := (m1.const_mul _).add ((m2.const_mul _).add (m3.const_mul _))
      have iG : ∀ h', (a * ∫⁻ w, bel h' w * G1 w) + ((c * ∫⁻ w, bel h' w * G2 w) + e * ∫⁻ w, bel h' w * G3 w) = ∫⁻ w, bel h' w * G w := fun h' => by
        rw [bel_mul h' _ m1, bel_mul h' _ m2, bel_mul h' _ m3, bel_add h' (m2.const_mul _), bel_add h' (m1.const_mul _)]
      have h1 : ∀ y, p y * (Sl * ∫⁻ w, bel (D.eye.nx h z y) w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) ≤ F * (p y * ∫⁻ w, bel (b (nx r l x' y)) w * lostR D nx σ n (t + 1) x' w (nx r l x' y)) + p y * ∫⁻ w, bel (D.eye.nx h z y) w * G w := fun y => by
        have h2 := ih (t + 1) (nx r l x' y) x' f'
        have e2 : ∀ w, ∑ i, v i w ⬝ᵥ (spr (D.eye.nx h z y))⁻¹ *ᵥ v i w = ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2 := fun w => by
          rw [sum_div, ← sum_add_distrib]; exact sum_congr rfl fun i _ => known_step (D := D.eye) h _ z y
        rw [K.goes] at h2
        simp only [← hh, ← hz] at h2
        simp only [e2] at h2
        rw [add_assoc] at h2
        have h3 := mul_le_mul_right (h2.trans (add_le_add le_rfl (le_of_eq (iG _)))) (p y)
        rw [mul_add, mul_left_comm (p y) F] at h3
        rw [K.goes, ← hh, ← hz]; exact h3
      have h3 := lintegral_mono (μ := volume) h1
      have mb : ∀ {G : (k → ℝ) → ℝ≥0∞}, Measurable G → Measurable fun y => ∫⁻ w, bel (D.eye.nx h z y) w * G w := fun {G} hG => by
        refine Measurable.lintegral_prod_right' (f := fun q : ℝ × (k → ℝ) => bel (D.eye.nx h z q.1) q.2 * G q.2) ?_
        have hs : ∀ y, spr (D.eye.nx h z y) = Belief.stepP (D.Y ^ 2) z (spr h) := fun y => D.eye.nx_spr h z y
        refine Measurable.mul ?_ (hG.comp measurable_snd)
        have hm : Measurable fun q : ℝ × (k → ℝ) => q.2 - (D.eye.nx h z q.1).1 := measurable_snd.sub ((Body.nx_along (D := D.eye) h z).fst.comp measurable_fst)
        simp only [bel, hs]
        unfold Belief.normalVec Belief.energy
        exact (((meas_dot hm (meas_mulVec measurable_const hm)).neg.div_const 2).exp.const_mul _).ennreal_ofReal
      have mq : Measurable fun y => p y * ∫⁻ w, bel (D.eye.nx h z y) w * G w := mp.mul (mb mG)
      rw [lintegral_add_right _ mq, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, e1 mG] at h3
      simp only [mul_left_comm (p _)] at h3
      rw [int_mul _ mp (mb mg), e1 mg] at h3
      refine h3.trans ?_
      have mL : Measurable fun w => ENNReal.ofReal (D.lacks w x (σ t r l)) := lacks_meas measurable_id measurable_const measurable_const
      have mVz := (mS x f).ennreal_ofReal
      have mst' : Measurable fun w => ENNReal.ofReal (st o w) := (((msh _).const_mul _).add (mst _ _ _)).ennreal_ofReal
      have mKn := (mk (spr h)⁻¹).ennreal_ofReal
      have mr1 : Measurable fun w => c * ENNReal.ofReal ((x - D.rest w - f) ⬝ᵥ S *ᵥ (x - D.rest w - f)) := mVz.const_mul _
      have mr2 : Measurable fun w => ENNReal.ofReal (C * (A * (2 * γ))) * ENNReal.ofReal (D.lacks w x (σ t r l)) := mL.const_mul _
      have mr3 : Measurable fun w => a * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w) := mKn.const_mul _
      have key : ∫⁻ w, bel h w * G w ≤ a * Kn + (ENNReal.ofReal (C * (A * (2 * γ))) * sh l + (c * Vz + e * ∫⁻ w, bel h w * ENNReal.ofReal (st o w))) := by
        rw [hKn, hVz, hsh]; simp only
        rw [bel_mul h _ mKn, bel_mul h _ mL, bel_mul h _ mVz, bel_mul h _ mst', bel_add h mr1, bel_add h mr2, bel_add h mr3]
        refine lintegral_mono fun w => mul_le_mul_right ?_ _
        have l0 : 0 ≤ D.lacks w x (σ t r l) := lacks_nn _ _ _
        have T0 : 0 ≤ ∑ i, (v i w ⬝ᵥ z) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
        have z0 := form_nonneg hS.psd (x - D.rest w - f)
        have z0' := form_nonneg hS.psd (x' - D.rest w - f')
        have CA : 0 ≤ C * A := by positivity
        have P0 : 0 ≤ C * (A * (2 * γ)) := by positivity
        have R0 : 0 ≤ 1 + ρ := by positivity
        have s0 := st0 w n (t + 1) f'
        simp only [hG, hG1, hG2, hG3]
        rw [ha, hc, he, ← ENNReal.ofReal_mul X0, ← ENNReal.ofReal_mul X0, ← ENNReal.ofReal_mul CA, ← ENNReal.ofReal_mul CA, ← ENNReal.ofReal_mul R0, ← ENNReal.ofReal_mul R0, ← ENNReal.ofReal_mul P0,
          ← ENNReal.ofReal_add (mul_nonneg CA z0') (mul_nonneg R0 s0), ← ENNReal.ofReal_add (mul_nonneg X0 (add_nonneg (k0 w) (div_nonneg T0 hv.le))) (add_nonneg (mul_nonneg CA z0') (mul_nonneg R0 s0)),
          ← ENNReal.ofReal_add (mul_nonneg CA z0) (mul_nonneg R0 (stp o w)), ← ENNReal.ofReal_add (mul_nonneg P0 l0) (add_nonneg (mul_nonneg CA z0) (mul_nonneg R0 (stp o w))),
          ← ENNReal.ofReal_add (mul_nonneg X0 (k0 w)) (add_nonneg (mul_nonneg P0 l0) (add_nonneg (mul_nonneg CA z0) (mul_nonneg R0 (stp o w))))]
        refine ENNReal.ofReal_le_ofReal ?_
        rw [eζ]
        have t1 : ∑ i, (v i w ⬝ᵥ z) ^ 2 ≤ (1 + ρ) * shown D v w f' + (1 + 1 / ρ) * ∑ i, (v i w ⬝ᵥ D.H *ᵥ ζ' w) ^ 2 := by
          rw [shown, mul_sum, mul_sum, ← sum_add_distrib]
          refine sum_le_sum fun i _ => ?_
          rw [reads]
          generalize v i w ⬝ᵥ D.E *ᵥ w + v i w ⬝ᵥ D.H *ᵥ f' = α
          generalize v i w ⬝ᵥ D.H *ᵥ ζ' w = β
          have h5 : 0 ≤ (ρ * α - β) ^ 2 / ρ := by positivity
          have h6 : (ρ * α - β) ^ 2 / ρ = ρ * α ^ 2 - 2 * α * β + 1 / ρ * β ^ 2 := by field_simp; ring
          rw [h6] at h5; linarith
        have t2 := hB w (D.H *ᵥ ζ' w)
        have t3 := hS.hears (x - D.rest w - f) (σ t r l - D.act w x)
        have t4 : 2 * D.lacks w x (σ t r l) = (σ t r l - D.act w x) ⬝ᵥ D.M *ᵥ (σ t r l - D.act w x) := by simp only [Slow.lacks]; ring
        rw [← t4] at t3
        change (D.H *ᵥ ζ' w) ⬝ᵥ D.E⁻¹ *ᵥ (D.H *ᵥ ζ' w) + ζ' w ⬝ᵥ S *ᵥ ζ' w ≤ _ at t3
        have ρ' : 0 ≤ 1 + 1 / ρ := by positivity
        have W0 := asked_nn (D := D) q n (t + 1)
        have eW : X / D.Y ^ 2 = asked D q n (t + 1) := rfl
        have t5 := mul_le_mul_of_nonneg_left (t1.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left t2 ρ'))) W0
        have W1 := hC t n
        have t6 : asked D q n (t + 1) * ((1 + 1 / ρ) * (B * ((D.H *ᵥ ζ' w) ⬝ᵥ D.E⁻¹ *ᵥ (D.H *ᵥ ζ' w)))) ≤ C * A * ((D.H *ᵥ ζ' w) ⬝ᵥ D.E⁻¹ *ᵥ (D.H *ᵥ ζ' w)) := by
          have := mul_le_mul_of_nonneg_right W1 (mul_nonneg A0 (form_nonneg D.E_pos.inv (D.H *ᵥ ζ' w)))
          rw [hA] at this ⊢; linarith
        have t7 := mul_le_mul_of_nonneg_left t3 CA
        have t8 : X * ((∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2) = asked D q n (t + 1) * ∑ i, (v i w ⬝ᵥ z) ^ 2 := by rw [← eW]; ring
        simp only [hst]
        rw [mul_add X, t8]
        linarith
      calc _ ≤ F * Lo l o + _ := add_le_add le_rfl key
        _ = _ := by ring
    have each : ∀ l, ENNReal.ofReal (∑ i ∈ range (n + 1), q (t + i)) * S1 ≤ F * (sh l + mid (Lo l)) + ENNReal.ofReal ((∑ i ∈ range (n + 1), q (t + i) ^ 2) / 2) * Kn + (c * Vz + e * ∫⁻ w, bel h w * ENNReal.ofReal (strolls D (asked D q) (shown D v w) (n + 1) t f)) := fun l => by
      have h1 := mid_mono (after l)
      have ms' : ∀ o, Measurable fun w => bel h w * ENNReal.ofReal (st o w) := fun o => (bel_meas h).mul (((msh _).const_mul _).add (mst _ _ _)).ennreal_ofReal
      have e3 : (mid fun o => ∫⁻ w, bel h w * ENNReal.ofReal (st o w)) = ∫⁻ w, bel h w * ENNReal.ofReal (strolls D (asked D q) (shown D v w) (n + 1) t f) := by
        rw [← mid_int _ ms']
        refine lintegral_congr fun w => ?_
        rw [mid_mul, mid_lot fun o => stp o w]; rfl
      rw [mid_const, mid_add, mid_add, mid_add, mid_add, mid_const, mid_const, mid_const, mid_mul, mid_mul, e3] at h1
      have h2 := add_le_add h1 (one l)
      have sh' : ∀ f : ℕ → ℝ, ∑ i ∈ range (n + 1), f (t + i) = ∑ i ∈ range n, f (t + 1 + i) + f t := fun f => by
        rw [sum_range_succ', add_zero]; congr 1; exact sum_congr rfl fun i _ => by rw [show t + (i + 1) = t + 1 + i by ring]
      rw [sh' q, sh' (fun i => q i ^ 2), add_div, ENNReal.ofReal_add (sum_nonneg fun i _ => q0 _) (q0 t), ENNReal.ofReal_add X0 (by positivity), add_mul]
      refine h2.trans (le_of_eq ?_)
      have eF : F = 1 + ENNReal.ofReal (C * (A * (2 * γ))) := by rw [hF, ENNReal.ofReal_add zero_le_one (by positivity), ENNReal.ofReal_one]
      have eF' : F * sh l = sh l + ENNReal.ofReal (C * (A * (2 * γ))) * sh l := by rw [eF, add_mul, one_mul]
      rw [mul_add F, add_mul, eF']; ring
    have h1 := mid_mono each
    rw [mid_const, mid_add, mid_add, mid_const, mid_const, mid_mul] at h1
    exact h1
end Floor

section Means
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O}

/-- What the best place would tell, beside what the believed best place tells. -/
lemma tl_mean (h : St k) : ∫⁻ w, bel h w * ENNReal.ofReal (tl D (spr h) (D.E *ᵥ w)) ≤ ENNReal.ofReal (tl D (spr h) (D.E *ᵥ h.1) + (D.E * spr h).trace ^ 3) := by
  obtain ⟨g, hg⟩ := D.eye.rows
  have hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := fun C => by rw [← hg, eye_E]
  have hC := spr_pos h
  set C := spr h with hCd
  set τ := (D.E * C).trace with hτ
  have τ0 : 0 ≤ τ := wait_nn hC
  set U : k → k → ℝ := fun i => D.E *ᵥ (C *ᵥ g i) with hU
  have e : ∀ w, tl D C (D.E *ᵥ w) = ∑ i, (U i ⬝ᵥ w - 0) ^ 2 := fun w => by
    rw [tl_rows hg hC]; refine sum_congr rfl fun i _ => ?_
    simp only [hU]
    rw [sub_zero, ← move D.E_symm, dotProduct_comm]
  simp only [e]
  have ms : ∀ i ∈ univ, Measurable fun w => bel h w * ENNReal.ofReal ((U i ⬝ᵥ w - 0) ^ 2) := fun i _ => (bel_meas h).mul (((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).ennreal_ofReal
  have e2 : ∀ w, bel h w * ENNReal.ofReal (∑ i, (U i ⬝ᵥ w - 0) ^ 2) = ∑ i, bel h w * ENNReal.ofReal ((U i ⬝ᵥ w - 0) ^ 2) := fun w => by
    rw [ENNReal.ofReal_sum_of_nonneg fun i _ => sq_nonneg _, mul_sum]
  simp only [e2]
  rw [lintegral_finsetSum _ ms]
  simp only [square]
  rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => add_nonneg (sq_nonneg _) (form_nonneg hC _), sum_add_distrib]
  refine ENNReal.ofReal_le_ofReal (add_le_add le_rfl ?_)
  have h1 : ∀ i, U i ⬝ᵥ C *ᵥ U i ≤ τ * (τ * (g i ⬝ᵥ C *ᵥ g i)) := fun i => by
    refine (form_wait (D := D) hC (U i)).trans (mul_le_mul_of_nonneg_left ?_ τ0)
    have h2 : U i ⬝ᵥ D.E⁻¹ *ᵥ U i = tl D C (g i) := by rw [hU]; simp only; rw [mulVec_mulVec _ D.E⁻¹, nonsing_inv_mul _ D.E_unit, one_mulVec, tl, dotProduct_comm]
    rw [h2]; exact tl_le hC _
  refine (sum_le_sum fun i _ => h1 i).trans (le_of_eq ?_)
  rw [← mul_sum, ← mul_sum, ← hg]; ring

/-- A bound in every world, taken in the mean. -/
lemma mean_split (h : St k) {A B : ℝ} {φ ψ : (k → ℝ) → ℝ} (mφ : Measurable φ) (φ0 : ∀ w, 0 ≤ φ w) (ψ0 : ∀ w, 0 ≤ ψ w) (all : ∀ w, A ≤ φ w + ψ w) (B0 : 0 ≤ B) (hB : ∫⁻ w, bel h w * ENNReal.ofReal (ψ w) ≤ ENNReal.ofReal B) :
    ENNReal.ofReal (A - B) ≤ ∫⁻ w, bel h w * ENNReal.ofReal (φ w) := by
  have e : ENNReal.ofReal A = ∫⁻ w, bel h w * ENNReal.ofReal A := by rw [lintegral_mul_const _ (bel_meas h), bel_one, one_mul]
  rw [ENNReal.ofReal_sub _ B0, tsub_le_iff_right, e]
  refine le_trans ?_ (add_le_add le_rfl hB)
  rw [bel_add h mφ.ennreal_ofReal]
  refine lintegral_mono fun w => mul_le_mul_right ?_ _
  rw [← ENNReal.ofReal_add (φ0 w) (ψ0 w)]; exact ENNReal.ofReal_le_ofReal (all w)
end Means

/-! ### No direction missed -/

section None
universe v v'
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ}

/-- What the settled rule tells by itself an act, where the world is `w`: by its kicks and by its place. -/
noncomputable def shines (D : Slow s u k O) (t : ℕ) (w : k → ℝ) : Matrix k k ℝ := kicks D t + vecMulVec (D.E *ᵥ w) (D.E *ᵥ w)

lemma shines_form (t : ℕ) (w x : k → ℝ) : x ⬝ᵥ shines D t w *ᵥ x = x ⬝ᵥ kicks D t *ᵥ x + (x ⬝ᵥ D.E *ᵥ w) ^ 2 := by
  rw [shines, add_mulVec, dotProduct_add, vecMulVec_mulVec, dotProduct_smul]; simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  rw [dotProduct_comm (D.E *ᵥ w) x]; ring

lemma shines_symm (t : ℕ) (w : k → ℝ) : (shines D t w)ᵀ = shines D t w := by rw [shines, transpose_add, kicks_symm, transpose_vecMulVec]

lemma shines_meas (t : ℕ) : Measurable (shines D t) := by
  refine meas_matrix fun i j => ?_
  have m : Measurable fun w : k → ℝ => D.E *ᵥ w := meas_mulVec measurable_const measurable_id
  simp only [shines]
  exact (((measurable_pi_apply i).comp m).mul ((measurable_pi_apply j).comp m)).const_add _

/-- **What it is worth, in all, that the settled rule tells little**: the weights of the unknown over what is told. -/
noncomputable def shade (D : Slow s u k O) (t : ℕ) (w : k → ℝ) : ℝ := (D.E * (shines D t w)⁻¹).trace

lemma missed_none {P : Matrix k k ℝ} (hP : Missed D P 0) : P = 0 := by
  obtain ⟨F, hF⟩ := missed_rows hP
  have h1 : ∑ j, F j ⬝ᵥ D.E *ᵥ F j = 0 := by rw [rows_sum, hF, hP.many]
  have h2 : ∀ j, F j = 0 := fun j => by
    by_contra h
    have := D.E_pos.dotProduct_mulVec_pos h
    rw [star_trivial, (sum_eq_zero_iff_of_nonneg fun j _ => form_nonneg D.E_pos _).1 h1 j (mem_univ _)] at this
    exact this.false
  have h3 : F = 0 := funext h2
  rw [← hF, h3, Matrix.mul_zero]

variable {t : ℕ} {β : ℝ}

lemma shines_pos (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ kicks D t *ᵥ x) (w : k → ℝ) : (shines D t w).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos (by rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, shines_symm]) fun x hx => ?_
  have := D.E_pos.dotProduct_mulVec_pos hx
  rw [star_trivial] at this ⊢
  rw [shines_form]; have := lit x; have := sq_nonneg (x ⬝ᵥ D.E *ᵥ w); nlinarith

lemma shade_nn (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ kicks D t *ᵥ x) (w : k → ℝ) : 0 ≤ shade D t w := wait_nn (shines_pos hβ lit w).inv

lemma shade_meas (t : ℕ) : Measurable (shade D t) := by
  obtain ⟨g, hg⟩ := D.eye.rows
  have hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := fun C => by rw [← hg, eye_E]
  have : shade D t = fun w => ∑ i, g i ⬝ᵥ (shines D t w)⁻¹ *ᵥ g i := funext fun w => hg _
  rw [this]
  exact Finset.measurable_sum _ fun i _ => meas_dot measurable_const (meas_mulVec (meas_inv (shines_meas t)) measurable_const)

/-- An answer to a question put by weights `y` is no longer than the kicks let it. -/
lemma shines_short (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ kicks D t *ᵥ x) (w y : k → ℝ) :
    ((shines D t w)⁻¹ *ᵥ y) ⬝ᵥ D.E *ᵥ ((shines D t w)⁻¹ *ᵥ y) ≤ y ⬝ᵥ D.E⁻¹ *ᵥ y / β ^ 2 := by
  have hM := shines_pos hβ lit w
  set z := (shines D t w)⁻¹ *ᵥ y with hz
  have e1 : shines D t w *ᵥ z = y := by rw [hz, mulVec_mulVec, mul_nonsing_inv _ hM.det_pos.ne'.isUnit, one_mulVec]
  have h1 : β * (z ⬝ᵥ D.E *ᵥ z) ≤ z ⬝ᵥ y := by
    have h2 := shines_form (D := D) t w z
    rw [e1] at h2; have := lit z; have := sq_nonneg (z ⬝ᵥ D.E *ᵥ w); linarith
  have h2 : (z ⬝ᵥ y) ^ 2 ≤ (z ⬝ᵥ D.E *ᵥ z) * (y ⬝ᵥ D.E⁻¹ *ᵥ y) := by
    have := form_sq_le D.E_pos z (D.E⁻¹ *ᵥ y)
    have e : D.E *ᵥ (D.E⁻¹ *ᵥ y) = y := by rw [mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec]
    rwa [e, dotProduct_comm (D.E⁻¹ *ᵥ y)] at this
  have z0 := form_nonneg D.E_pos z
  have y0 := form_nonneg D.E_pos.inv y
  rw [le_div_iff₀ (by positivity)]
  rcases z0.eq_or_lt with h | h
  · rw [← h, zero_mul]; exact y0
  · have h3 : (β * (z ⬝ᵥ D.E *ᵥ z)) ^ 2 ≤ (z ⬝ᵥ y) ^ 2 := pow_le_pow_left₀ (by positivity) h1 2
    refine le_of_mul_le_mul_left ?_ h
    linarith

/-- With nothing missed, a fine start owes its share of what the settled rule leaves dark. -/
theorem fine_none [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) {P : Matrix k k ℝ} (hP : Missed D P 0) (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t *ᵥ x)
    {κ : ℝ} (hκ : 0 < κ) (κ1 : κ ≤ 1 / 8) : Fine D V J κ fun T w => ENNReal.ofReal (J T * ((1 + κ) ^ 2 / (1 - κ) ^ 2 * (D.Y ^ 2 / (2 * upTo J (T + 1))) * shade D t w)) := by
  have hY := D.hY
  have P0 := missed_none hP
  have lit' : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ kicks D t *ᵥ x := fun x => by have := lit x; rwa [P0, zero_mulVec, dotProduct_zero, sub_zero] at this
  obtain ⟨g, hg⟩ := D.eye.rows
  have hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := fun C => by rw [← hg, eye_E]
  obtain ⟨δ, C, δ0, -, -, fin⟩ := fine_split H hJ le_rfl hP hβ lit hκ κ1
  have K0 : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  set δ' := min δ (κ * (β / Fintype.card k)) with hδ'
  refine ⟨δ', lt_min δ0 (by positivity), ?_⟩
  filter_upwards [fin] with T fin h x hs
  obtain ⟨⟨e, he⟩, -⟩ := fin h x (hs.trans (min_le_left _ _))
  refine ⟨e, ?_⟩
  have hC := spr_pos h
  set n := (J T : ℝ) with hn
  set N := (upTo J (T + 1) : ℝ) with hN
  have n1 : 1 ≤ n := by rw [hn]; exact_mod_cast hJ.one T
  have N0 : 0 < N := hJ.pos T
  set τ := (D.E * spr h).trace with hτ
  have τ0 : 0 ≤ τ := wait_nn hC
  set hd := heard D (spr h) t with hhd
  have hd0 : 0 ≤ hd := heard_nn _ _
  have k1 : 0 < 1 - κ := by linarith
  set a := (1 - κ) * (N / (2 * D.Y ^ 2)) with ha
  have a0 : 0 < a := by positivity
  have τs : τ ≤ κ * (β / Fintype.card k) := by
    refine le_trans ?_ (hs.trans (min_le_right _ _))
    have := big_one (D := D) H.psd h.1 x
    calc τ = 1 * τ * 1 := by ring
      _ ≤ _ := by gcongr
  have sh : β / Fintype.card k * τ ^ 2 ≤ hd := by
    have := shares hP hβ lit hC
    rw [P0, Matrix.mul_zero, trace_zero, sub_zero, div_mul_eq_mul_div, le_div_iff₀ hβ] at this
    rw [div_mul_eq_mul_div, div_le_iff₀ K0]; linarith
  have t3 : τ ^ 3 ≤ κ * hd := by
    calc τ ^ 3 = τ * τ ^ 2 := by ring
      _ ≤ κ * (β / Fintype.card k) * τ ^ 2 := by gcongr
      _ = κ * (β / Fintype.card k * τ ^ 2) := by ring
      _ ≤ _ := by gcongr
  have tq := tl_nn (D := D) (spr h) (D.E *ᵥ h.1)
  set A := n * ((1 + κ) * τ) with hA
  set B := n * (a * (1 - κ) * (hd + (tl D (spr h) (D.E *ᵥ h.1) + τ ^ 3))) with hB
  have B0 : 0 ≤ B := by positivity
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (mean_split h (A := A) (B := B) (ψ := fun w => n * (a * (1 - κ) * (hd + tl D (spr h) (D.E *ᵥ w)))) ?_ ?_ ?_ ?_ B0 ?_)
  · have h1 := mul_nonneg hκ.le (mul_nonneg (by linarith : 0 ≤ n) τ0)
    refine (sub_le_self _ h1).trans (he.trans ?_)
    rw [hA, hB, ← mul_sub]
    refine mul_le_mul_of_nonneg_left ?_ (by linarith)
    have h2 : a * (1 - κ) * (hd + (tl D (spr h) (D.E *ᵥ h.1) + τ ^ 3)) ≤ a * (tl D (spr h) (D.E *ᵥ h.1) + hd) := by
      rw [mul_assoc]; refine mul_le_mul_of_nonneg_left ?_ a0.le
      have h3 := mul_le_mul_of_nonneg_left t3 k1.le
      have h4 := mul_nonneg hκ.le tq
      have h5 := mul_nonneg (mul_nonneg hκ.le hκ.le) hd0
      linarith
    linarith
  · exact ((shade_meas t).const_mul _).const_mul _
  · intro w; have := shade_nn hβ lit' w; positivity
  · intro w; have := tl_nn (D := D) (spr h) (D.E *ᵥ w); positivity
  · intro w
    rw [hA, ← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ (by linarith)
    have hM := shines_pos hβ lit' w
    have h1 : hd + tl D (spr h) (D.E *ᵥ w) = ∑ i, (spr h *ᵥ g i) ⬝ᵥ shines D t w *ᵥ (spr h *ᵥ g i) := by
      simp only [shines_form]
      rw [sum_add_distrib, hhd, heard_rows hg hC, tl_rows hg hC]
      congr 1; exact sum_congr rfl fun i _ => by rw [dotProduct_comm]
    set r := 2 * a * (1 - κ) / (1 + κ) with hr
    have r0 : 0 < r := by positivity
    have h2 : 2 * r * τ ≤ shade D t w + r ^ 2 * (hd + tl D (spr h) (D.E *ᵥ w)) := by
      rw [h1, hτ, hg, shade, hg, mul_sum, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun i _ => ?_
      have := upto hM (g i) (r • (spr h *ᵥ g i))
      rw [mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct] at this
      simp only [smul_eq_mul] at this; linarith
    have h3 : (1 + κ) * τ = (1 + κ) / (2 * r) * (2 * r * τ) := by field_simp
    rw [h3]
    refine (mul_le_mul_of_nonneg_left h2 (by positivity)).trans (le_of_eq ?_)
    rw [mul_add]
    have h4 : (1 + κ) / (2 * r) = (1 + κ) ^ 2 / (1 - κ) ^ 2 * (D.Y ^ 2 / (2 * N)) := by rw [hr, ha]; field_simp
    have h5 : (1 + κ) / (2 * r) * (r ^ 2 * (hd + tl D (spr h) (D.E *ᵥ w))) = a * (1 - κ) * (hd + tl D (spr h) (D.E *ᵥ w)) := by
      have : (1 + κ) / (2 * r) * r ^ 2 = a * (1 - κ) := by rw [hr]; field_simp
      rw [← mul_assoc, this]
    rw [h5, h4]
  · have c0 : 0 ≤ n * (a * (1 - κ)) := by positivity
    have e1 : ∀ w, ENNReal.ofReal (n * (a * (1 - κ) * (hd + tl D (spr h) (D.E *ᵥ w)))) = ENNReal.ofReal (n * (a * (1 - κ))) * (ENNReal.ofReal hd + ENNReal.ofReal (tl D (spr h) (D.E *ᵥ w))) := fun w => by
      rw [← ENNReal.ofReal_add hd0 (tl_nn _ _), ← ENNReal.ofReal_mul c0]; congr 1; ring
    have mt : Measurable fun w => ENNReal.ofReal (tl D (spr h) (D.E *ᵥ w)) := by
      have m : Measurable fun w : k → ℝ => spr h *ᵥ (D.E *ᵥ w) := meas_mulVec measurable_const (meas_mulVec measurable_const measurable_id)
      exact (meas_dot m (meas_mulVec measurable_const m)).ennreal_ofReal
    simp only [e1]
    rw [← bel_mul h _ (mt.const_add _), ← bel_add h measurable_const, lintegral_mul_const _ (bel_meas h), bel_one, one_mul]
    refine (mul_le_mul_right (add_le_add le_rfl (tl_mean h)) _).trans (le_of_eq ?_)
    rw [← ENNReal.ofReal_add hd0 (by positivity), ← ENNReal.ofReal_mul c0, hB]; congr 1; ring
end None

/-- `Σ J/n` over the stretches is a log. -/
lemma Slowly.log_sum {J : ℕ → ℕ} (hJ : Slowly J) (M : ℕ) : ∑ T ∈ range M, (J T : ℝ) / upTo J (T + 1) ≤ 1 + Real.log (upTo J M) := by
  induction M with
  | zero => simp [upTo]
  | succ M ih =>
    rw [sum_range_succ]
    have N0 := hJ.pos M
    have e : (upTo J (M + 1) : ℝ) = upTo J M + J M := by rw [upTo_succ]; push_cast; rfl
    rcases Nat.eq_zero_or_pos (upTo J M) with h | h
    · have M0 : M = 0 := by have := hJ.done M; omega
      subst M0
      have h1 : (J 0 : ℝ) / upTo J (0 + 1) = 1 := by rw [e, h, Nat.cast_zero, zero_add]; exact div_self (by have := hJ.one 0; positivity)
      rw [h1, sum_range_zero]
      have : (1 : ℝ) ≤ upTo J (0 + 1) := by exact_mod_cast hJ.done 1
      linarith [Real.log_nonneg this]
    · have n0 : (0 : ℝ) < upTo J M := by exact_mod_cast h
      have h1 : (J M : ℝ) / upTo J (M + 1) = 1 - upTo J M / upTo J (M + 1) := by rw [eq_sub_iff_add_eq, ← add_div, e, add_comm (J M : ℝ), div_self (by rw [← e]; exact N0.ne')]
      have h2 := Real.log_le_sub_one_of_pos (div_pos n0 N0)
      rw [Real.log_div n0.ne' N0.ne'] at h2
      linarith

lemma harmonic_low {τ : ℕ} (hτ : 0 < τ) (n : ℕ) : Real.log (n + 1) - Real.log τ ≤ ∑ i ∈ range n, 1 / ((i : ℝ) + τ) := by
  have t0 : (0 : ℝ) < τ := by exact_mod_cast hτ
  have h : Real.log (n + τ) - Real.log τ ≤ ∑ i ∈ range n, 1 / ((i : ℝ) + τ) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      have n0 : (0 : ℝ) < n + τ := by positivity
      have h2 := Real.log_le_sub_one_of_pos (div_pos (by positivity : (0 : ℝ) < n + 1 + τ) n0)
      rw [Real.log_div (by positivity) n0.ne'] at h2
      have e : ((n : ℝ) + 1 + τ) / (n + τ) - 1 = 1 / (n + τ) := by field_simp; ring
      push_cast; linarith
  have : (1 : ℝ) ≤ τ := by exact_mod_cast hτ
  have := Real.log_le_log (by positivity : (0 : ℝ) < n + 1) (by linarith : (n : ℝ) + 1 ≤ n + τ)
  linarith

lemma tail_low {τ : ℕ} (hτ : 0 < τ) (t n : ℕ) : ∑ i ∈ range n, ((1 : ℝ) / (((t + 1 + i : ℕ) : ℝ) + τ)) ^ 2 ≤ 1 / (t + τ) := by
  have t0 : (0 : ℝ) < τ := by exact_mod_cast hτ
  have h : ∑ i ∈ range n, ((1 : ℝ) / (((t + 1 + i : ℕ) : ℝ) + τ)) ^ 2 ≤ 1 / (t + τ) - 1 / (t + n + τ) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      have : ((1 : ℝ) / (((t + 1 + n : ℕ) : ℝ) + τ)) ^ 2 ≤ 1 / (t + n + τ) - 1 / (t + (n + 1 : ℕ) + τ) := by
        push_cast
        rw [div_sub_div _ _ (by positivity) (by positivity), div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
        have : (0 : ℝ) < t + n + τ := by positivity
        nlinarith
      linarith
  have : (0 : ℝ) ≤ 1 / (t + n + τ) := by positivity
  linarith

section None
universe v v'
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ} {t : ℕ} {β : ℝ}

lemma shade_le (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ kicks D t *ᵥ x) (w : k → ℝ) : shade D t w ≤ Fintype.card k / β := by
  obtain ⟨g, hg⟩ := D.eye.rows
  have hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := fun C => by rw [← hg, eye_E]
  have k1 : ∑ a, g a ⬝ᵥ D.E⁻¹ *ᵥ g a = Fintype.card k := by rw [← hg, mul_nonsing_inv _ D.E_unit, trace_one]
  rw [shade, hg, ← k1, sum_div]
  refine sum_le_sum fun i _ => ?_
  have hM := shines_pos hβ lit w
  have h1 := shines_short hβ lit w (g i)
  set z := (shines D t w)⁻¹ *ᵥ g i with hz
  have h2 := form_sq_le D.E_pos z (D.E⁻¹ *ᵥ g i)
  have e : D.E *ᵥ (D.E⁻¹ *ᵥ g i) = g i := by rw [mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec]
  rw [e, dotProduct_comm (D.E⁻¹ *ᵥ g i)] at h2
  have y0 := form_nonneg D.E_pos.inv (g i)
  rw [dotProduct_comm]
  refine le_of_sq_le_sq (h2.trans ((mul_le_mul_of_nonneg_right h1 y0).trans (le_of_eq ?_))) (by positivity)
  field_simp

/-- The mean of the dark. -/
noncomputable def shadow (D : Slow s u k O) (t : ℕ) (h : St k) : ℝ := (∫⁻ w, bel h w * ENNReal.ofReal (shade D t w)).toReal

lemma shadow_eq (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ kicks D t *ᵥ x) (h : St k) : ∫⁻ w, bel h w * ENNReal.ofReal (shade D t w) = ENNReal.ofReal (shadow D t h) := by
  refine (ENNReal.ofReal_toReal (ne_top_of_le_ne_top (b := ENNReal.ofReal (Fintype.card k / β)) ENNReal.ofReal_ne_top ?_)).symm
  calc _ ≤ ∫⁻ w, bel h w * ENNReal.ofReal (Fintype.card k / β) := lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (shade_le hβ lit w)) _
    _ = _ := by rw [lintegral_mul_const _ (bel_meas h), bel_one, one_mul]

/-- **With no direction missed the line loses a log**: `(Y²/2) × the mean of the dark × log N`, but for a share and a number. -/
theorem line_none [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) (hp : Picks D J pick) {P : Matrix k k ℝ} (hP : Missed D P 0) (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t *ᵥ x)
    {ε : ℝ} (e0 : 0 < ε) (h₀ : St k) (q₀ : k → ℝ) (l₀ : ℕ → u → ℝ) (x₀ : s → ℝ) : ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℕ, ∫⁻ w, bel h₀ w * lostR D (lineNext D J pick) (lineAct D pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤
      ENNReal.ofReal ((1 + ε) * (D.Y ^ 2 / 2 * shadow D t h₀) * Real.log (N + 1) + C) := by
  have hY := D.hY
  have lit' : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ kicks D t *ᵥ x := fun x => by have := lit x; rwa [missed_none hP, zero_mulVec, dotProduct_zero, sub_zero] at this
  set θ := min ε 1 / 16 with hθ
  have θ0 : 0 < θ := by positivity
  have θ1 : θ ≤ 1 / 16 := by rw [hθ]; have := min_le_right ε 1; linarith
  have θε : θ ≤ ε / 16 := by rw [hθ]; have := min_le_left ε 1; linarith
  obtain ⟨κ, k0, kθ, life⟩ := line_loses H hJ hp θ0 (by linarith)
  have κ1 : κ ≤ 1 / 8 := by linarith
  set G : ℕ → (k → ℝ) → ℝ≥0∞ := fun T w => ENNReal.ofReal (J T * ((1 + κ) ^ 2 / (1 - κ) ^ 2 * (D.Y ^ 2 / (2 * upTo J (T + 1))) * shade D t w)) with hG
  obtain ⟨C, C0, hC⟩ := life G (fun T => (((shade_meas t).const_mul _).const_mul _).ennreal_ofReal) (fine_none H hJ hP hβ lit k0 κ1) h₀ q₀ l₀ x₀
  obtain ⟨C', C'0, hN⟩ := hJ.any one_pos
  set W := shadow D t h₀ with hW
  have W0 : 0 ≤ W := ENNReal.toReal_nonneg
  set A := (1 + κ) ^ 2 / (1 - κ) ^ 2 * (D.Y ^ 2 / 2) * W with hA
  have A0 : 0 ≤ A := by positivity
  have iG : ∀ T, ∫⁻ w, bel h₀ w * G T w = ENNReal.ofReal (A * (J T / upTo J (T + 1))) := fun T => by
    have N0 := hJ.pos T
    have c0 : 0 ≤ (1 + κ) ^ 2 / (1 - κ) ^ 2 * (D.Y ^ 2 / 2) * (J T / upTo J (T + 1)) := by positivity
    have e : ∀ w, G T w = ENNReal.ofReal ((1 + κ) ^ 2 / (1 - κ) ^ 2 * (D.Y ^ 2 / 2) * (J T / upTo J (T + 1))) * ENNReal.ofReal (shade D t w) := fun w => by
      rw [hG, ← ENNReal.ofReal_mul c0]; field_simp
    simp only [e]
    rw [← bel_mul h₀ _ (shade_meas t).ennreal_ofReal, shadow_eq hβ lit', ← ENNReal.ofReal_mul c0, hA]; congr 1; ring
  set B := (1 + ε) * (D.Y ^ 2 / 2 * W) with hB
  have B0 : 0 ≤ B := by positivity
  have AB : (1 + θ) * A ≤ B := by
    have k1 : 0 < 1 - κ := by linarith
    have h1 : (1 + θ) * ((1 + κ) ^ 2 / (1 - κ) ^ 2) ≤ 1 + ε := by
      rw [mul_div_assoc', div_le_iff₀ (by positivity)]
      have h2 : (1 + θ) * (1 + κ) ^ 2 ≤ (1 + θ) * (1 + θ) ^ 2 := by gcongr
      have h3 : (1 - θ) ^ 2 ≤ (1 - κ) ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
      have h4 : (1 + θ) * (1 + θ) ^ 2 ≤ 1 + 4 * θ := by nlinarith [mul_nonneg θ0.le θ0.le, mul_nonneg (mul_nonneg θ0.le θ0.le) (by linarith : 0 ≤ 1 / 16 - θ), mul_nonneg θ0.le (by linarith : 0 ≤ 1 / 16 - θ)]
      have h5 : 1 + 4 * θ ≤ (1 + ε) * (1 - θ) ^ 2 := by
        have : 1 - 2 * θ ≤ (1 - θ) ^ 2 := by nlinarith
        have := mul_le_mul_of_nonneg_left this (by linarith : 0 ≤ 1 + ε)
        have := mul_le_mul_of_nonneg_left θ1 e0.le
        linarith
      have h6 := mul_le_mul_of_nonneg_left h3 (by linarith : 0 ≤ 1 + ε)
      linarith
    have := mul_le_mul_of_nonneg_right h1 (by positivity : 0 ≤ D.Y ^ 2 / 2 * W)
    rw [hA, hB]; linarith
  refine ⟨B * (1 + Real.log (2 + C')) + C, by have := Real.log_nonneg (by linarith : 1 ≤ 2 + C'); positivity, fun N => ?_⟩
  obtain ⟨M, h1, h2⟩ := hN N
  refine (lintegral_mono fun w => mul_le_mul_right (lost_mono h1 0 x₀ w _) _).trans ((hC M).trans ?_)
  simp only [iG]
  rw [← ENNReal.ofReal_sum_of_nonneg fun T _ => by positivity, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (mul_nonneg (by positivity) (sum_nonneg fun T _ => by positivity)) C0, ← mul_sum]
  refine ENNReal.ofReal_le_ofReal ?_
  have h3 := hJ.log_sum M
  have nn : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have h4 : Real.log (upTo J M) ≤ Real.log (N + 1) + Real.log (2 + C') := by
    rw [← Real.log_mul (by positivity) (by positivity)]
    rcases Nat.eq_zero_or_pos (upTo J M) with h | h
    · rw [h, Nat.cast_zero, Real.log_zero]; refine Real.log_nonneg ?_
      nlinarith
    · refine Real.log_le_log (by exact_mod_cast h) (h2.trans ?_)
      nlinarith
  have s0 : 0 ≤ ∑ T ∈ range M, (J T : ℝ) / upTo J (T + 1) := sum_nonneg fun T _ => by positivity
  have h5 := mul_le_mul_of_nonneg_right AB s0
  have h6 := mul_le_mul_of_nonneg_left (h3.trans (add_le_add le_rfl h4)) B0
  linarith
end None

section None
universe v v'
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ} {t : ℕ} {β : ℝ}

/-- What is known by the start, in the measure of `E`. -/
lemma known_by (h : St k) : ∃ c : ℝ, 0 < c ∧ ∀ x, x ⬝ᵥ (spr h)⁻¹ *ᵥ x ≤ c * (x ⬝ᵥ D.E *ᵥ x) := by
  obtain ⟨R, _, hR⟩ := Belief.exists_factor (spr_pos h).inv
  obtain ⟨c, c0, hc⟩ := held_by D.E_pos fun i => R i
  exact ⟨c, c0, fun x => by rw [hR, root_form]; exact hc x⟩

/-- The whole of the squares a place only kicked is asked. -/
lemma strolls_rest {q : ℕ → ℝ} {v : k → (k → ℝ) → k → ℝ} (w : k → ℝ) {η : ℝ} (late : ∀ t' x, x ⬝ᵥ kicks D t' *ᵥ x ≤ (1 + η) * (x ⬝ᵥ kicks D t *ᵥ x)) (η0 : 0 ≤ η) (n : ℕ) :
    strolls D (asked D q) (shown D v w) n 0 0 ≤ (∑ i ∈ range n, asked D q (n - 1 - i) (i + 1)) * ((1 + η) * ∑ j, v j w ⬝ᵥ shines D t w *ᵥ v j w) := by
  have h := strolls_form (D := D) (asked D q) (fun i => v i w) (fun i => v i w ⬝ᵥ D.E *ᵥ w) n 0 0
  change strolls D (asked D q) (shown D v w) n 0 0 = _ at h
  rw [h, sum_mul]
  refine sum_le_sum fun i _ => ?_
  rw [show 0 + 1 + i = i + 1 by ring]
  refine mul_le_mul_of_nonneg_left ?_ (asked_nn _ _ _)
  rw [mul_sum]
  refine sum_le_sum fun j _ => ?_
  rw [mulVec_zero, mulVec_zero, dotProduct_zero, add_zero, shines_form]
  have := late (i + 1) (v j w)
  have := mul_nonneg η0 (sq_nonneg (v j w ⬝ᵥ D.E *ᵥ w))
  linarith

set_option maxHeartbeats 1000000 in
/-- **With no direction missed any agent on any record loses that log.** -/
theorem floor_none {S : Matrix s s ℝ} {γ : ℝ} (hS : Stores D D.E⁻¹ S γ) (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ kicks D t *ᵥ x) {η : ℝ} (η0 : 0 < η) (η1 : η ≤ 1 / 8) (late : ∀ t' x, x ⬝ᵥ kicks D t' *ᵥ x ≤ (1 + η) * (x ⬝ᵥ kicks D t *ᵥ x)) (h₀ : St k) (x₀ : s → ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ),
      ENNReal.ofReal ((1 - 3 * η) * (D.Y ^ 2 / 2 * shadow D t h₀) * Real.log (N + 1)) ≤ ENNReal.ofReal (1 + η) * (∫⁻ w, bel h₀ w * lostR D nx σ N 0 x₀ w r₀) + ENNReal.ofReal C := by
  have hY := D.hY
  have γ0 := hS.pos
  obtain ⟨g, hg⟩ := D.eye.rows
  have hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := fun C => by rw [← hg, eye_E]
  have k1 : ∑ a, g a ⬝ᵥ D.E⁻¹ *ᵥ g a = Fintype.card k := by rw [← hg, mul_nonsing_inv _ D.E_unit, trace_one]
  obtain ⟨c, c0, hc⟩ := known_by (D := D) h₀
  set W := shadow D t h₀ with hW
  have W0 : 0 ≤ W := ENNReal.toReal_nonneg
  set A := (1 + 1 / η) * (1 / β ^ 2) with hA
  have A0 : 0 < A := by positivity
  obtain ⟨τ₀, hτ⟩ := exists_nat_ge (max 1 (D.Y ^ 2 / 2 * (A * (2 * γ)) / η))
  have t1 : (1 : ℝ) ≤ τ₀ := (le_max_left _ _).trans hτ
  have t0 : 0 < τ₀ := by have : (0 : ℝ) < τ₀ := by linarith
                         exact_mod_cast this
  have t0' : (0 : ℝ) < τ₀ := by linarith
  set q : ℕ → ℝ := fun i => D.Y ^ 2 / (i + τ₀) with hq
  have q0 : ∀ i, 0 ≤ q i := fun i => by positivity
  have tail : ∀ n i, asked D q n (i + 1) ≤ D.Y ^ 2 / 2 * (1 / (i + τ₀)) := fun n i => by
    have e : ∀ j, q (i + 1 + j) ^ 2 = D.Y ^ 2 * D.Y ^ 2 * ((1 : ℝ) / (((i + 1 + j : ℕ) : ℝ) + τ₀)) ^ 2 := fun j => by rw [hq]; simp only; ring
    rw [asked, sum_congr rfl fun j _ => e j, ← mul_sum]
    have := mul_le_mul_of_nonneg_left (tail_low t0 i n) (by positivity : 0 ≤ D.Y ^ 2 / 2)
    refine le_trans (le_of_eq ?_) this
    field_simp
  set C1 := D.Y ^ 2 / (2 * τ₀) with hC1
  have C10 : 0 ≤ C1 := by positivity
  have hC : ∀ i n, asked D q n (i + 1) ≤ C1 := fun i n => by
    refine (tail n i).trans ?_
    rw [hC1, ← div_div, div_eq_mul_one_div (D.Y ^ 2 / 2) (τ₀ : ℝ)]
    have : (0 : ℝ) ≤ i := Nat.cast_nonneg i
    gcongr; linarith
  set v : k → (k → ℝ) → k → ℝ := fun i w => (shines D t w)⁻¹ *ᵥ g i with hv
  have mv : ∀ i, Measurable (v i) := fun i => meas_mulVec (meas_inv (shines_meas t)) measurable_const
  have sI : ∀ w, ((shines D t w)⁻¹)ᵀ = (shines D t w)⁻¹ := fun w => by rw [transpose_nonsing_inv, shines_symm]
  have hB : ∀ w y, ∑ i, (v i w ⬝ᵥ y) ^ 2 ≤ 1 / β ^ 2 * (y ⬝ᵥ D.E⁻¹ *ᵥ y) := fun w y => by
    have e : ∑ i, (v i w ⬝ᵥ y) ^ 2 = ((shines D t w)⁻¹ *ᵥ y) ⬝ᵥ D.E *ᵥ ((shines D t w)⁻¹ *ᵥ y) := by
      rw [← row_form hg]; refine sum_congr rfl fun i _ => ?_
      rw [hv]; simp only; rw [← move (sI w), dotProduct_comm]
    rw [e, one_div_mul_eq_div]; exact shines_short hβ lit w y
  have gv : ∀ w, ∑ i, g i ⬝ᵥ v i w = shade D t w := fun w => (hg _).symm
  have vMv : ∀ w, ∑ i, v i w ⬝ᵥ shines D t w *ᵥ v i w = shade D t w := fun w => by
    rw [← gv]; refine sum_congr rfl fun i _ => ?_
    rw [hv]; simp only
    rw [mulVec_mulVec, mul_nonsing_inv _ (shines_pos hβ lit w).det_pos.ne'.isUnit, one_mulVec, dotProduct_comm]
  set c2 := c * (Fintype.card k / β ^ 2) with hc2
  have c20 : 0 ≤ c2 := by positivity
  have vLv : ∀ w, ∑ i, v i w ⬝ᵥ (spr h₀)⁻¹ *ᵥ v i w ≤ c2 := fun w => by
    rw [hc2, ← k1, sum_div, mul_sum]
    exact sum_le_sum fun i _ => (hc _).trans (mul_le_mul_of_nonneg_left (shines_short hβ lit w (g i)) c0.le)
  set fr := far D S h₀ x₀ with hfr
  set C2 := D.Y ^ 2 * D.Y ^ 2 * c2 + C1 * A * |fr| + D.Y ^ 2 / 2 * W * Real.log τ₀ with hC2
  have l0 : 0 ≤ Real.log τ₀ := Real.log_nonneg t1
  refine ⟨C2, by positivity, fun {L R} _ _ _ {nx b' σ} K r₀ hr N => ?_⟩
  have key := floor_kicked K hS hg mv (by positivity) hB η0 q0 C10 hC N 0 r₀ x₀ 0
  rw [hr] at key
  set Lo := ∫⁻ w, bel h₀ w * lostR D nx σ N 0 x₀ w r₀ with hLo
  simp only [gv, zero_add, sub_zero] at key
  rw [shadow_eq hβ lit, far_mean hS.psd] at key
  set Hs := ∑ i ∈ range N, 1 / ((i : ℝ) + τ₀) with hHs
  have H0 : 0 ≤ Hs := sum_nonneg fun i _ => by positivity
  have eq : ∑ i ∈ range N, q i = D.Y ^ 2 * Hs := by rw [hHs, mul_sum]; exact sum_congr rfl fun i _ => by rw [hq]; simp only; ring
  have eq2 : (∑ i ∈ range N, q i ^ 2) / 2 ≤ D.Y ^ 2 * D.Y ^ 2 := by
    rcases N with _ | N
    · simp; positivity
    · rw [sum_range_succ']
      have h1 := hC 0 N
      rw [asked, div_le_iff₀ (by positivity)] at h1
      have h2 : ∑ i ∈ range N, q (i + 1) ^ 2 = ∑ i ∈ range N, q (0 + 1 + i) ^ 2 := sum_congr rfl fun i _ => by rw [show i + 1 = 0 + 1 + i by ring]
      have h3 : C1 ≤ D.Y ^ 2 / 2 := by rw [hC1]; gcongr; linarith
      have h4 : q 0 ≤ D.Y ^ 2 := by rw [hq]; simp only; rw [Nat.cast_zero, zero_add]; exact div_le_self (by positivity) t1
      have h5 : q 0 ^ 2 ≤ (D.Y ^ 2) ^ 2 := pow_le_pow_left₀ (q0 0) h4 2
      have h6 := mul_le_mul_of_nonneg_right h3 (by positivity : 0 ≤ D.Y ^ 2)
      rw [h2]; nlinarith
  have knw : ENNReal.ofReal ((∑ i ∈ range N, q i ^ 2) / 2) * (∫⁻ w, bel h₀ w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h₀)⁻¹ *ᵥ v i w)) ≤ ENNReal.ofReal (D.Y ^ 2 * D.Y ^ 2 * c2) := by
    rw [ENNReal.ofReal_mul (by positivity)]
    refine mul_le_mul' (ENNReal.ofReal_le_ofReal eq2) ?_
    calc _ ≤ ∫⁻ w, bel h₀ w * ENNReal.ofReal c2 := lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (vLv w)) _
      _ = _ := by rw [lintegral_mul_const _ (bel_meas h₀), bel_one, one_mul]
  have str : ENNReal.ofReal (1 + η) * (∫⁻ w, bel h₀ w * ENNReal.ofReal (strolls D (asked D q) (shown D v w) N 0 0)) ≤ ENNReal.ofReal ((1 + η) * ((1 + η) * (D.Y ^ 2 / 2 * Hs) * W)) := by
    rw [ENNReal.ofReal_mul (by positivity : 0 ≤ 1 + η)]
    refine mul_le_mul_right ?_ _
    calc _ ≤ ∫⁻ w, bel h₀ w * (ENNReal.ofReal ((1 + η) * (D.Y ^ 2 / 2 * Hs)) * ENNReal.ofReal (shade D t w)) := lintegral_mono fun w => mul_le_mul_right (by
            rw [← ENNReal.ofReal_mul (by positivity)]; refine ENNReal.ofReal_le_ofReal ?_
            have h1 := strolls_rest (D := D) (t := t) (q := q) (v := v) w late η0.le N
            rw [vMv] at h1
            have h2 : ∑ i ∈ range N, asked D q (N - 1 - i) (i + 1) ≤ D.Y ^ 2 / 2 * Hs := by rw [hHs, mul_sum]; exact sum_le_sum fun i _ => tail _ i
            have h3 := mul_le_mul_of_nonneg_right h2 (mul_nonneg (by positivity : 0 ≤ 1 + η) (shade_nn hβ lit w))
            linarith) _
      _ = _ := by rw [← bel_mul h₀ _ (shade_meas t).ennreal_ofReal, shadow_eq hβ lit, ← ENNReal.ofReal_mul (by positivity)]
  have fa : ENNReal.ofReal (C1 * A) * ENNReal.ofReal fr ≤ ENNReal.ofReal (C1 * A * |fr|) := by
    rw [ENNReal.ofReal_mul (by positivity : 0 ≤ C1 * A)]; exact mul_le_mul_right (ENNReal.ofReal_le_ofReal (le_abs_self _)) _
  have co : 1 + C1 * (A * (2 * γ)) ≤ 1 + η := by
    have h1 : D.Y ^ 2 / 2 * (A * (2 * γ)) / η ≤ τ₀ := (le_max_right _ _).trans hτ
    rw [div_le_iff₀ η0] at h1
    have : C1 * (A * (2 * γ)) = D.Y ^ 2 / 2 * (A * (2 * γ)) / τ₀ := by rw [hC1]; field_simp
    rw [this]
    have : D.Y ^ 2 / 2 * (A * (2 * γ)) / τ₀ ≤ η := by rw [div_le_iff₀ t0']; linarith
    linarith
  have k2 := key.trans (add_le_add (add_le_add (mul_le_mul_left (ENNReal.ofReal_le_ofReal co) _) knw) (add_le_add fa str))
  rw [eq, ← ENNReal.ofReal_mul (by positivity)] at k2
  set X := (1 + η) * ((1 + η) * (D.Y ^ 2 / 2 * Hs) * W) with hX
  have X0 : 0 ≤ X := by positivity
  have k3 : ENNReal.ofReal (D.Y ^ 2 * Hs * W) ≤ (ENNReal.ofReal (1 + η) * Lo + ENNReal.ofReal (D.Y ^ 2 * D.Y ^ 2 * c2 + C1 * A * |fr|)) + ENNReal.ofReal X := by
    refine k2.trans (le_of_eq ?_)
    rw [ENNReal.ofReal_add (by positivity : 0 ≤ D.Y ^ 2 * D.Y ^ 2 * c2) (by positivity : 0 ≤ C1 * A * |fr|)]; ring
  have k4 : ENNReal.ofReal (D.Y ^ 2 * Hs * W - X) ≤ ENNReal.ofReal (1 + η) * Lo + ENNReal.ofReal (D.Y ^ 2 * D.Y ^ 2 * c2 + C1 * A * |fr|) := by
    rw [ENNReal.ofReal_sub _ X0]; exact tsub_le_iff_right.2 k3
  have low := harmonic_low t0 N
  have ll : (1 - 3 * η) * (D.Y ^ 2 / 2 * W) * Real.log (N + 1) ≤ (D.Y ^ 2 * Hs * W - X) + D.Y ^ 2 / 2 * W * Real.log τ₀ := by
    have Z0 : 0 ≤ D.Y ^ 2 / 2 * W := by positivity
    have lN : 0 ≤ Real.log ((N : ℝ) + 1) := Real.log_nonneg (by have : (0 : ℝ) ≤ N := Nat.cast_nonneg N
                                                                linarith)
    have e1 : D.Y ^ 2 * Hs * W - X = (D.Y ^ 2 / 2 * W) * (Hs * (2 - (1 + η) ^ 2)) := by rw [hX]; ring
    have e2 : (1 - 3 * η) * Hs ≤ Hs * (2 - (1 + η) ^ 2) := by
      have : 1 - 3 * η ≤ 2 - (1 + η) ^ 2 := by nlinarith
      have := mul_le_mul_of_nonneg_left this H0; linarith
    have e3 : (1 - 3 * η) * Real.log (N + 1) ≤ (1 - 3 * η) * Hs + Real.log τ₀ := by
      have h : 0 ≤ 1 - 3 * η := by linarith
      have h1 := mul_le_mul_of_nonneg_left (sub_le_iff_le_add.1 low) h
      have h2 : (1 - 3 * η) * Real.log τ₀ ≤ 1 * Real.log τ₀ := mul_le_mul_of_nonneg_right (by linarith) l0
      linarith
    rw [e1]
    have := mul_le_mul_of_nonneg_left (e3.trans (add_le_add e2 le_rfl)) Z0
    linarith
  refine (ENNReal.ofReal_le_ofReal ll).trans (ENNReal.ofReal_add_le.trans ((add_le_add k4 le_rfl).trans (le_of_eq ?_)))
  rw [add_assoc, ← ENNReal.ofReal_add (by positivity) (by positivity)]

/-- **No direction missed**: the line is within `1 + ε`, and a number, of any agent on any record. -/
theorem near_none [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) (hp : Picks D J pick) {P : Matrix k k ℝ} (hP : Missed D P 0) {S : Matrix s s ℝ} {γ : ℝ} (hS : Stores D D.E⁻¹ S γ) {t0 : ℕ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x)
    {ε : ℝ} (e0 : 0 < ε) (h₀ : St k) (q₀ : k → ℝ) (l₀ : ℕ → u → ℝ) (x₀ : s → ℝ) : ∃ (a : ℕ → ℝ) (c₁ C : ℝ), 0 ≤ c₁ ∧ 0 ≤ C ∧ (∀ N, ∫⁻ w, bel h₀ w * lostR D (lineNext D J pick) (lineAct D pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤ ENNReal.ofReal (a N)) ∧ (∀ N, a (N + 1) ≤ a N + c₁) ∧
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ),
        ENNReal.ofReal (a N) ≤ ENNReal.ofReal (1 + ε) * (∫⁻ w, bel h₀ w * lostR D nx σ N 0 x₀ w r₀) + ENNReal.ofReal C := by
  set θ := min ε 1 / 16 with hθ
  have θ0 : 0 < θ := by positivity
  have θ1 : θ ≤ 1 / 16 := by rw [hθ]; have := min_le_right ε 1; linarith
  have θε : θ ≤ ε / 16 := by rw [hθ]; have := min_le_left ε 1; linarith
  obtain ⟨t, lit1, late⟩ := kicks_late H hP hβ lit θ0
  have lit' : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ kicks D t *ᵥ x := fun x => by have := lit1 x; rwa [missed_none hP, zero_mulVec, dotProduct_zero, sub_zero] at this
  obtain ⟨C, C0, up⟩ := line_none H hJ hp hP hβ lit1 θ0 h₀ q₀ l₀ x₀
  obtain ⟨C', C'0, lo⟩ := floor_none.{v, v'} hS hβ lit' θ0 (by linarith) late h₀ x₀
  set Z := D.Y ^ 2 / 2 * shadow D t h₀ with hZ
  have Z0 : 0 ≤ Z := by have : 0 ≤ shadow D t h₀ := ENNReal.toReal_nonneg
                        positivity
  have k3 : 0 < 1 - 3 * θ := by linarith
  refine ⟨fun N => (1 + θ) * Z * Real.log (N + 1) + C, (1 + θ) * Z, (1 + θ) / (1 - 3 * θ) * C' + C, by positivity, by positivity, up, fun N => ?_, fun {L R} _ _ _ {nx b' σ} K r₀ hr N => ?_⟩
  · have n0 : (0 : ℝ) < N + 1 := by positivity
    have h1 : Real.log ((N + 1 : ℕ) + 1) ≤ Real.log (N + 1) + 1 := by
      have h2 := Real.log_le_sub_one_of_pos (div_pos (by positivity : (0 : ℝ) < ((N + 1 : ℕ) : ℝ) + 1) n0)
      rw [Real.log_div (by positivity) n0.ne'] at h2
      have e : (((N + 1 : ℕ) : ℝ) + 1) / (N + 1) - 1 = 1 / (N + 1) := by push_cast; field_simp; ring
      have : 1 / ((N : ℝ) + 1) ≤ 1 := by rw [div_le_one n0]; linarith [(Nat.cast_nonneg N : (0 : ℝ) ≤ N)]
      linarith
    have := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ (1 + θ) * Z)
    simp only; linarith
  · set F := (1 + θ) / (1 - 3 * θ) with hF
    have F0 : 0 ≤ F := by positivity
    have h1 := mul_le_mul_right (lo K r₀ hr N) (ENNReal.ofReal F)
    have lN : 0 ≤ Real.log ((N : ℝ) + 1) := Real.log_nonneg (by linarith [(Nat.cast_nonneg N : (0 : ℝ) ≤ N)])
    have e1 : F * ((1 - 3 * θ) * Z * Real.log (N + 1)) = (1 + θ) * Z * Real.log (N + 1) := by rw [hF, div_mul_eq_mul_div, div_eq_iff k3.ne']; ring
    rw [← ENNReal.ofReal_mul F0, e1, mul_add, ← mul_assoc (ENNReal.ofReal F), ← ENNReal.ofReal_mul F0, ← ENNReal.ofReal_mul F0] at h1
    have h2 : F * (1 + θ) ≤ 1 + ε := by
      rw [hF, div_mul_eq_mul_div, div_le_iff₀ k3]
      have := mul_le_mul_of_nonneg_left θ1 e0.le
      nlinarith
    rw [ENNReal.ofReal_add (by positivity) C0, ENNReal.ofReal_add (by positivity) C0, ← add_assoc]
    exact add_le_add (h1.trans (add_le_add (mul_le_mul_left (ENNReal.ofReal_le_ofReal h2) _) le_rfl)) le_rfl
end None

/-! ### One direction missed -/

section Lone
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ}

/-- **The one direction that no kick reaches**, with its first `t` kicks telling enough of all others. -/
structure Lone (D : Slow s u k O) (p : k → ℝ) (t : ℕ) (β : ℝ) : Prop where
  unit : p ⬝ᵥ D.E *ᵥ p = 1
  calm : ∀ i o, p ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o) = 0
  β0 : 0 < β
  lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (p ⬝ᵥ D.E *ᵥ x) ^ 2) ≤ x ⬝ᵥ kicks D t *ᵥ x

lemma lone_form (p y : k → ℝ) : y ⬝ᵥ vecMulVec p p *ᵥ y = (p ⬝ᵥ y) ^ 2 := by
  rw [vecMulVec_mulVec, dotProduct_smul]; simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  rw [dotProduct_comm y p]; ring

/-- One missed direction is a direction. -/
lemma lone_of {P : Matrix k k ℝ} (hP : Missed D P 1) : ∃ p : k → ℝ, P = vecMulVec p p ∧ p ⬝ᵥ D.E *ᵥ p = 1 := by
  obtain ⟨x, hx⟩ : ∃ x, P *ᵥ x ≠ 0 := by
    by_contra h
    push Not at h
    have : P = 0 := mulVec_injective (funext fun x => by rw [h x, zero_mulVec])
    have h1 := hP.many
    rw [this, Matrix.mul_zero, trace_zero] at h1; exact zero_ne_one h1
  set y := P *ᵥ x with hy
  have PE : ∀ z, P *ᵥ (D.E *ᵥ (P *ᵥ z)) = P *ᵥ z := fun z => by rw [mulVec_mulVec, mulVec_mulVec, hP.proj]
  set a := y ⬝ᵥ D.E *ᵥ y with ha
  have a0 : 0 < a := by have := D.E_pos.dotProduct_mulVec_pos hx; rwa [star_trivial] at this
  set c := (√a)⁻¹ with hc
  have c2 : c * c * a = 1 := by rw [hc, ← mul_inv, Real.mul_self_sqrt a0.le, inv_mul_cancel₀ a0.ne']
  set p := c • y with hp
  have p1 : p ⬝ᵥ D.E *ᵥ p = 1 := by rw [hp, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← mul_assoc]; exact c2
  have Pp : P *ᵥ (D.E *ᵥ p) = p := by rw [hp, mulVec_smul, mulVec_smul, hy, PE]
  refine ⟨p, ?_, p1⟩
  have h0 : Missed D (P - vecMulVec p p) 0 := by
    refine ⟨by rw [transpose_sub, hP.symm, transpose_vecMulVec], ?_, fun i o => ?_, ?_⟩
    · refine mulVec_injective (funext fun z => ?_)
      have e : ∀ z, (P - vecMulVec p p) *ᵥ z = P *ᵥ z - (p ⬝ᵥ z) • p := fun z => by rw [sub_mulVec, vecMulVec_mulVec, op_smul_eq_smul]
      have e1 : p ⬝ᵥ D.E *ᵥ (P *ᵥ z) = p ⬝ᵥ z := by rw [move D.E_symm, move hP.symm, Pp]
      rw [← mulVec_mulVec, ← mulVec_mulVec, e, e, mulVec_sub, mulVec_smul, mulVec_sub, mulVec_smul, PE, Pp, dotProduct_sub, dotProduct_smul, p1, e1, smul_eq_mul, mul_one, sub_self, zero_smul, sub_zero]
    · rw [sub_mulVec, hP.calm, vecMulVec_mulVec, op_smul_eq_smul, hp, smul_dotProduct, hy, dotProduct_comm, move hP.symm, hP.calm, zero_dotProduct, smul_zero, zero_smul, sub_zero]
    · rw [Matrix.mul_sub, trace_sub, hP.many, Matrix.mul_vecMulVec, trace_vecMulVec, dotProduct_comm, p1, sub_self]
  exact sub_eq_zero.1 (missed_none h0)

lemma Lone.of {P : Matrix k k ℝ} {p : k → ℝ} (hP : Missed D P 1) (e : P = vecMulVec p p) (p1 : p ⬝ᵥ D.E *ᵥ p = 1) {t : ℕ} {β : ℝ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t *ᵥ x) : Lone D p t β := by
  refine ⟨p1, fun i o => ?_, hβ, fun x => by have := lit x; rwa [e, lone_form] at this⟩
  have h := lone_form p (D.H *ᵥ (D.L ^ i *ᵥ D.κ o))
  rw [← e, hP.calm, dotProduct_zero] at h
  exact pow_eq_zero_iff two_ne_zero |>.1 h.symm

/-- How far the best place lies along the missed direction. -/
noncomputable def along (D : Slow s u k O) (p w : k → ℝ) : ℝ := p ⬝ᵥ D.E *ᵥ w
/-- The rest of the best place. -/
noncomputable def aside (D : Slow s u k O) (p w : k → ℝ) : k → ℝ := D.E *ᵥ w - along D p w • D.E *ᵥ p
/-- What the kicks tell, the missed direction filled in. -/
noncomputable def ground (D : Slow s u k O) (t : ℕ) (p : k → ℝ) : Matrix k k ℝ := kicks D t + vecMulVec (D.E *ᵥ p) (D.E *ᵥ p)
noncomputable def lamp (D : Slow s u k O) (t : ℕ) (p w : k → ℝ) : ℝ := aside D p w ⬝ᵥ (ground D t p)⁻¹ *ᵥ aside D p w
/-- **How much the settled rule tells of the missed direction**, by its place alone: nothing where the best place has none of it. -/
noncomputable def dusk (D : Slow s u k O) (t : ℕ) (p w : k → ℝ) : ℝ := along D p w ^ 2 / (1 + lamp D t p w)

variable {p : k → ℝ} {t : ℕ} {β : ℝ}

lemma ground_form (x : k → ℝ) : x ⬝ᵥ ground D t p *ᵥ x = x ⬝ᵥ kicks D t *ᵥ x + (x ⬝ᵥ D.E *ᵥ p) ^ 2 := shines_form t p x

lemma ground_symm : (ground D t p)ᵀ = ground D t p := shines_symm t p

lemma Lone.ground_pos (h : Lone D p t β) : (ground D t p).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos (by rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, ground_symm]) fun x hx => ?_
  have h1 := D.E_pos.dotProduct_mulVec_pos hx
  rw [star_trivial] at h1 ⊢
  rw [ground_form]
  have h2 := h.lit x
  have h3 : p ⬝ᵥ D.E *ᵥ x = x ⬝ᵥ D.E *ᵥ p := symm_form D.E_pos x p
  rw [h3] at h2
  have h4 := kicks_nn (D := D) t x
  have hβ := h.β0
  rcases (sq_nonneg (x ⬝ᵥ D.E *ᵥ p)).eq_or_lt with h5 | h5
  · rw [← h5, sub_zero] at h2; rw [← h5]; have := mul_pos hβ h1; linarith
  · linarith

lemma Lone.kick (h : Lone D p t β) (t' : ℕ) : kicks D t' *ᵥ p = 0 := by
  rw [kicks, sum_mulVec]; refine sum_eq_zero fun i _ => ?_
  rw [sum_mulVec]; refine sum_eq_zero fun o _ => ?_
  rw [smul_mulVec, vecMulVec_mulVec, op_smul_eq_smul, dotProduct_comm, h.calm, zero_smul, smul_zero]

lemma Lone.aside_dark (h : Lone D p t β) (w : k → ℝ) : aside D p w ⬝ᵥ p = 0 := by
  rw [aside, sub_dotProduct, smul_dotProduct, dotProduct_comm (D.E *ᵥ p), h.unit, along, dotProduct_comm (D.E *ᵥ w), smul_eq_mul, mul_one, sub_self]

lemma Lone.lamp_nn (h : Lone D p t β) (w : k → ℝ) : 0 ≤ lamp D t p w := form_nonneg h.ground_pos.inv _

lemma Lone.dusk_nn (h : Lone D p t β) (w : k → ℝ) : 0 ≤ dusk D t p w := by have := h.lamp_nn w; rw [dusk]; positivity

/-- However a list looks at the missed direction, it is told of no less than `dusk`. -/
lemma Lone.least (h : Lone D p t β) (w x : k → ℝ) : dusk D t p w * (x ⬝ᵥ D.E *ᵥ p) ^ 2 ≤ x ⬝ᵥ shines D t w *ᵥ x := by
  have hG := h.ground_pos
  have l0 := h.lamp_nn w
  set a := x ⬝ᵥ D.E *ᵥ p with ha
  set x' := x - a • p with hx'
  have e1 : x' ⬝ᵥ D.E *ᵥ p = 0 := by rw [hx', sub_dotProduct, smul_dotProduct, h.unit, smul_eq_mul, mul_one, sub_self]
  have ks : ∀ y, p ⬝ᵥ kicks D t *ᵥ y = 0 := fun y => by rw [move (kicks_symm t), h.kick, zero_dotProduct]
  have e2 : x' ⬝ᵥ ground D t p *ᵥ x' = x ⬝ᵥ kicks D t *ᵥ x := by
    rw [ground_form, e1, hx', mulVec_sub, mulVec_smul, h.kick, smul_zero, sub_zero, sub_dotProduct, smul_dotProduct, ks]; simp
  have e3 : aside D p w ⬝ᵥ x = aside D p w ⬝ᵥ x' := by rw [hx', dotProduct_sub, dotProduct_smul, h.aside_dark, smul_zero, sub_zero]
  have e4 : x ⬝ᵥ D.E *ᵥ w = aside D p w ⬝ᵥ x' + along D p w * a := by
    rw [← e3, aside, sub_dotProduct, smul_dotProduct, dotProduct_comm (D.E *ᵥ w), dotProduct_comm (D.E *ᵥ p), ← ha, smul_eq_mul]; ring
  have e5 : (aside D p w ⬝ᵥ x') ^ 2 ≤ lamp D t p w * (x ⬝ᵥ kicks D t *ᵥ x) := by
    have h1 := form_sq_le hG ((ground D t p)⁻¹ *ᵥ aside D p w) x'
    have h2 : ground D t p *ᵥ ((ground D t p)⁻¹ *ᵥ aside D p w) = aside D p w := by rw [mulVec_mulVec, mul_nonsing_inv _ hG.det_pos.ne'.isUnit, one_mulVec]
    rw [move ground_symm, h2, e2, dotProduct_comm ((ground D t p)⁻¹ *ᵥ aside D p w)] at h1
    exact h1
  rw [shines_form, dusk, e4]
  set z := x ⬝ᵥ kicks D t *ᵥ x with hz
  have z0 : 0 ≤ z := kicks_nn _ _
  set l := lamp D t p w
  set c := aside D p w ⬝ᵥ x'
  set b := along D p w * a with hb
  rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith), ← mul_pow, ← hb]
  -- (b)² ≤ (z + (c + b)²)(1 + l)
  have h3 : -(2 * ((c + b) * c)) ≤ l * (c + b) ^ 2 + z := by
    refine le_of_sq_le_sq ?_ (by positivity)
    have h4 := mul_le_mul_of_nonneg_left e5 (sq_nonneg (c + b))
    nlinarith [sq_nonneg (l * (c + b) ^ 2 - z)]
  nlinarith

/-- A list's look at the missed direction, by all it is told. -/
lemma tl_most (h1 : p ⬝ᵥ D.E *ᵥ p = 1) {C : Matrix k k ℝ} (hC : C.PosDef) (y : k → ℝ) : ((C *ᵥ (D.E *ᵥ p)) ⬝ᵥ y) ^ 2 ≤ tl D C y := by
  have e : (C *ᵥ (D.E *ᵥ p)) ⬝ᵥ y = p ⬝ᵥ D.E *ᵥ (C *ᵥ y) := by
    rw [move D.E_symm, move (by simpa [conjTranspose_eq_transpose_of_trivial] using hC.isHermitian.eq)]
  rw [e, tl]
  have := form_sq_le D.E_pos p (C *ᵥ y)
  rwa [h1, one_mul] at this

lemma Lone.told (h : Lone D p t β) {C : Matrix k k ℝ} (hC : C.PosDef) (w : k → ℝ) : dusk D t p w * ((D.E *ᵥ p) ⬝ᵥ C *ᵥ (D.E *ᵥ p)) ^ 2 ≤ heard D C t + tl D C (D.E *ᵥ w) := by
  have h1 := h.least w (C *ᵥ (D.E *ᵥ p))
  rw [dotProduct_comm (C *ᵥ (D.E *ᵥ p)), shines_form] at h1
  refine h1.trans (add_le_add ?_ (tl_most h.unit hC _))
  rw [kicks_form, heard]
  exact sum_le_sum fun i _ => lot_le fun o => tl_most h.unit hC _

lemma dusk_meas (D : Slow s u k O) (t : ℕ) (p : k → ℝ) : Measurable (dusk D t p) := by
  have m0 : Measurable (along D p) := meas_dot measurable_const (meas_mulVec measurable_const measurable_id)
  have m1 : Measurable (aside D p) := (meas_mulVec measurable_const measurable_id).sub (m0.smul_const _)
  exact (m0.pow_const 2).div ((meas_dot m1 (meas_mulVec measurable_const m1)).const_add _)
end Lone

lemma lone_sums {κ : ℝ} (k0 : 0 < κ) (k1 : κ ≤ 1 / 8) : (1 + κ) ^ 3 * (1 + 4 * κ) ^ 2 ≤ 1 + 20 * κ := by
  have h1 : (1 + κ) ^ 3 ≤ 1 + 4 * κ := by nlinarith [mul_pos k0 k0, mul_pos (mul_pos k0 k0) k0, mul_nonneg k0.le (by linarith : 0 ≤ 1 / 8 - κ), mul_nonneg (mul_pos k0 k0).le (by linarith : 0 ≤ 1 / 8 - κ)]
  have h2 := mul_le_mul_of_nonneg_right h1 (by positivity : 0 ≤ (1 + 4 * κ) ^ 2)
  refine h2.trans ?_
  nlinarith [mul_pos k0 k0, mul_pos (mul_pos k0 k0) k0, mul_nonneg k0.le (by linarith : 0 ≤ 1 / 8 - κ), mul_nonneg (mul_pos k0 k0).le (by linarith : 0 ≤ 1 / 8 - κ)]

section Lone
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ} {p : k → ℝ} {t : ℕ} {β : ℝ}

/-- `1/(dusk + b)`. -/
noncomputable def gloom (D : Slow s u k O) (t : ℕ) (p : k → ℝ) (b : ℝ) (w : k → ℝ) : ℝ := 1 / (dusk D t p w + b)

lemma gloom_meas (b : ℝ) : Measurable (gloom D t p b) := by unfold gloom; exact ((dusk_meas D t p).add_const _).const_div _

lemma Lone.gloom_nn (h : Lone D p t β) {b : ℝ} (hb : 0 ≤ b) (w) : 0 ≤ gloom D t p b w := by have := h.dusk_nn w; rw [gloom]; positivity

set_option maxHeartbeats 1000000 in
/-- With one direction missed, a fine start owes by how little the place tells of it, or by what strays would, whichever is less. -/
theorem fine_lone [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) (hP : Missed D (vecMulVec p p) 1) (h1 : Lone D p t β) {κ : ℝ} (hκ : 0 < κ) (κ1 : κ ≤ 1 / 8) : ∃ C₂ : ℝ, 0 ≤ C₂ ∧
    Fine D V J κ fun T w => ENNReal.ofReal (J T * ((1 + 11 / 2 * κ) ^ 2 / (1 - 4 * κ) * (2 * D.Y ^ 2 / upTo J (T + 1)) * gloom D t p (D.Y / √(upTo J (T + 1))) w + C₂ / upTo J (T + 1))) := by
  have hY := D.hY
  have hβ := h1.β0
  have lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ vecMulVec p p *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t *ᵥ x := fun x => by rw [lone_form]; exact h1.lit x
  obtain ⟨δ, C, δ0, C0, -, fin⟩ := fine_split H hJ zero_le_one hP hβ lit hκ κ1
  have K0 : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  set c₄ := β / Fintype.card k with hc₄
  have c40 : 0 < c₄ := by positivity
  set Q := (1 + 1 / κ) ^ 3 with hQ
  have Q0 : 0 < Q := by positivity
  set C₃ := (1 + κ) ^ 2 * D.Y ^ 2 / (2 * κ * (1 - κ) * c₄) with hC₃
  have k1 : 0 < 1 - κ := by linarith
  have k2 : 0 < 1 - 2 * κ := by linarith
  have k4 : 0 < 1 - 4 * κ := by linarith
  have C30 : 0 ≤ C₃ := by positivity
  refine ⟨C + C₃, by positivity, min δ (κ * c₄ / Q), lt_min δ0 (by positivity), ?_⟩
  filter_upwards [fin] with T fin h x hs
  obtain ⟨⟨e, he⟩, big1⟩ := fin h x (hs.trans (min_le_left _ _))
  have hC := spr_pos h
  set n := (J T : ℝ) with hn
  set N := (upTo J (T + 1) : ℝ) with hN
  have n1 : 1 ≤ n := by rw [hn]; exact_mod_cast hJ.one T
  have N0 : 0 < N := hJ.pos T
  have sq0 : 0 < √N := Real.sqrt_pos.2 N0
  have sq2 : √N * √N = N := Real.mul_self_sqrt N0.le
  set τ := (D.E * spr h).trace with hτ
  have τ0 : 0 ≤ τ := wait_nn hC
  have b0 : 0 ≤ D.Y / √N := by positivity
  set F := (1 + 11 / 2 * κ) ^ 2 / (1 - 4 * κ) with hF
  have F0 : 0 ≤ F := by positivity
  have gl0 : ∀ w, 0 ≤ F * (2 * D.Y ^ 2 / N) * gloom D t p (D.Y / √N) w := fun w => mul_nonneg (by positivity) (h1.gloom_nn b0 w)
  have slackκ : 0 ≤ κ * (n * τ) := by positivity
  set X := (D.E *ᵥ p) ⬝ᵥ spr h *ᵥ (D.E *ᵥ p) with hX
  have eX : (D.E * spr h * D.E * vecMulVec p p).trace = X := by
    rw [Matrix.mul_vecMulVec, trace_vecMulVec, dotProduct_comm, hX, sand]
  rw [eX, one_mul] at big1
  rcases lt_or_ge ((1 + 4 * κ) * (D.Y / √N)) X with hx | hx
  · -- strays pay
    obtain ⟨e, he⟩ := big1 hx
    refine ⟨e, ?_⟩
    have low : ENNReal.ofReal (n * (C / N)) ≤ ∫⁻ w, bel h w * ENNReal.ofReal (n * (F * (2 * D.Y ^ 2 / N) * gloom D t p (D.Y / √N) w + (C + C₃) / N)) := by
      calc _ = ∫⁻ w, bel h w * ENNReal.ofReal (n * (C / N)) := by rw [lintegral_mul_const _ (bel_meas h), bel_one, one_mul]
        _ ≤ _ := lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (by
          have : C / N ≤ (C + C₃) / N := by gcongr; linarith
          linarith [gl0 w]) (by linarith))) _
    exact (ENNReal.ofReal_le_ofReal (by linarith)).trans low
  refine ⟨e, ?_⟩
  have X0 : 0 ≤ X := form_nonneg hC _
  have Xτ : X ≤ τ := by
    have := form_wait (D := D) hC (D.E *ᵥ p)
    have e2 : (D.E *ᵥ p) ⬝ᵥ D.E⁻¹ *ᵥ (D.E *ᵥ p) = 1 := by rw [mulVec_mulVec, nonsing_inv_mul _ D.E_unit, one_mulVec, dotProduct_comm, h1.unit]
    rwa [e2, mul_one] at this
  set y := τ - X with hy
  have y0 : 0 ≤ y := sub_nonneg.2 Xτ
  set hd := heard D (spr h) t with hhd
  have hd0 : 0 ≤ hd := heard_nn _ _
  set a := (1 - κ) * (N / (2 * D.Y ^ 2)) with ha
  have a0 : 0 < a := by positivity
  have τs : τ ≤ κ * c₄ / Q := by
    refine le_trans ?_ (hs.trans (min_le_right _ _))
    have := big_one (D := D) H.psd h.1 x
    calc τ = 1 * τ * 1 := by ring
      _ ≤ _ := by gcongr
  have sh : c₄ * y ^ 2 ≤ hd := by
    have := shares hP hβ lit hC
    rw [eX, div_mul_eq_mul_div, le_div_iff₀ hβ] at this
    rw [hc₄, div_mul_eq_mul_div, div_le_iff₀ K0]; linarith
  have t3 : τ ^ 3 ≤ (1 + κ) ^ 3 * X ^ 3 + κ * (c₄ * y ^ 2) := by
    have y2 : 0 ≤ κ * (c₄ * y ^ 2) := by positivity
    rcases le_total y (κ * X) with h | h
    · have h2 : τ ≤ (1 + κ) * X := by linarith
      have := pow_le_pow_left₀ τ0 h2 3
      rw [mul_pow] at this; linarith
    · have h2 : τ ≤ (1 + 1 / κ) * y := by
        have : X ≤ 1 / κ * y := by rw [one_div_mul_eq_div, le_div_iff₀ hκ]; linarith
        linarith
      have h3 := pow_le_pow_left₀ τ0 h2 3
      have h4 : y ≤ κ * c₄ / Q := (sub_le_self _ X0).trans τs
      rw [le_div_iff₀ Q0] at h4
      have h5 := mul_le_mul_of_nonneg_right h4 (sq_nonneg y)
      have h6 : 0 ≤ (1 + κ) ^ 3 * X ^ 3 := by positivity
      rw [mul_pow, ← hQ] at h3; linarith
  have tq := tl_nn (D := D) (spr h) (D.E *ᵥ h.1)
  set tq' := tl D (spr h) (D.E *ᵥ h.1) with htq
  set r := √N / (2 * ((1 + 4 * κ) * D.Y)) with hr
  have r0 : 0 < r := by positivity
  set A := n * ((2 + 11 * κ) * X - r * X ^ 2) with hA
  set B := n * (a * (1 - 2 * κ) * (hd + (tq' + τ ^ 3))) with hB
  have B0 : 0 ≤ B := by positivity
  set φ : (k → ℝ) → ℝ := fun w => n * (F * (2 * D.Y ^ 2 / N) * gloom D t p (D.Y / √N) w) with hφ
  have mφ : Measurable φ := ((gloom_meas _).const_mul _).const_mul _
  have φ0 : ∀ w, 0 ≤ φ w := fun w => mul_nonneg (by linarith) (gl0 w)
  have near : ENNReal.ofReal (A - B) ≤ ∫⁻ w, bel h w * ENNReal.ofReal (φ w) := by
    refine mean_split h (A := A) (B := B) (ψ := fun w => n * (a * (1 - 2 * κ) * (hd + tl D (spr h) (D.E *ᵥ w)))) mφ φ0 ?_ ?_ B0 ?_
    · intro w; have := tl_nn (D := D) (spr h) (D.E *ᵥ w); positivity
    · intro w
      rw [hA, hφ]; simp only; rw [← mul_add]
      refine mul_le_mul_of_nonneg_left ?_ (by linarith)
      have h2 := h1.told hC w
      rw [← hX, ← hhd] at h2
      have d0 := h1.dusk_nn w
      set d := dusk D t p w with hd'
      have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ a * (1 - 2 * κ))
      set S := a * (1 - 2 * κ) * d + r with hS
      have S0 : 0 < S := by positivity
      have h4 : (2 + 11 * κ) * X - S * X ^ 2 ≤ (2 + 11 * κ) ^ 2 / (4 * S) := by
        rw [le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg (2 * S * X - (2 + 11 * κ))]
      have h5 : (1 - 4 * κ) * (N / (2 * D.Y ^ 2)) * (d + D.Y / √N) ≤ S := by
        have e1 : (1 - 4 * κ) * (N / (2 * D.Y ^ 2)) ≤ a * (1 - 2 * κ) := by
          have : 1 - 4 * κ ≤ (1 - κ) * (1 - 2 * κ) := by nlinarith [mul_pos hκ hκ]
          have := mul_le_mul_of_nonneg_right this (by positivity : 0 ≤ N / (2 * D.Y ^ 2))
          rw [ha]; linarith
        have e2 : (1 - 4 * κ) * (N / (2 * D.Y ^ 2)) * (D.Y / √N) ≤ r := by
          have e3 : (1 - 4 * κ) * (N / (2 * D.Y ^ 2)) * (D.Y / √N) = (1 - 4 * κ) * (√N / (2 * D.Y)) := by
            rw [show √N = N / √N from (Real.div_sqrt).symm]; field_simp; rw [Real.sq_sqrt N0.le]
          have e4 : r = √N / (2 * D.Y) / (1 + 4 * κ) := by rw [hr]; field_simp
          rw [e3, e4, le_div_iff₀ (by positivity)]
          have : (1 - 4 * κ) * (1 + 4 * κ) ≤ 1 := by nlinarith [mul_pos hκ hκ]
          have := mul_le_mul_of_nonneg_right this (by positivity : 0 ≤ √N / (2 * D.Y))
          linarith
        have := mul_le_mul_of_nonneg_right e1 d0
        rw [mul_add, hS]; linarith
      have h6 : (2 + 11 * κ) ^ 2 / (4 * S) ≤ F * (2 * D.Y ^ 2 / N) * gloom D t p (D.Y / √N) w := by
        have g0 : 0 < (1 - 4 * κ) * (N / (2 * D.Y ^ 2)) * (d + D.Y / √N) := by positivity
        refine (div_le_div_of_nonneg_left (by positivity) (by positivity) (mul_le_mul_of_nonneg_left h5 (by norm_num : (0 : ℝ) ≤ 4))).trans (le_of_eq ?_)
        rw [gloom, ← hd', hF]; field_simp; ring
      rw [hS] at h4; linarith
    · have c0 : 0 ≤ n * (a * (1 - 2 * κ)) := by positivity
      have e1 : ∀ w, ENNReal.ofReal (n * (a * (1 - 2 * κ) * (hd + tl D (spr h) (D.E *ᵥ w)))) = ENNReal.ofReal (n * (a * (1 - 2 * κ))) * (ENNReal.ofReal hd + ENNReal.ofReal (tl D (spr h) (D.E *ᵥ w))) := fun w => by
        rw [← ENNReal.ofReal_add hd0 (tl_nn _ _), ← ENNReal.ofReal_mul c0]; congr 1; ring
      have mt : Measurable fun w => ENNReal.ofReal (tl D (spr h) (D.E *ᵥ w)) := by
        have m : Measurable fun w : k → ℝ => spr h *ᵥ (D.E *ᵥ w) := meas_mulVec measurable_const (meas_mulVec measurable_const measurable_id)
        exact (meas_dot m (meas_mulVec measurable_const m)).ennreal_ofReal
      simp only [e1]
      rw [← bel_mul h _ (mt.const_add _), ← bel_add h measurable_const, lintegral_mul_const _ (bel_meas h), bel_one, one_mul]
      refine (mul_le_mul_right (add_le_add le_rfl (tl_mean h)) _).trans (le_of_eq ?_)
      rw [← ENNReal.ofReal_add hd0 (by positivity), ← ENNReal.ofReal_mul c0, hB]; congr 1; ring
  -- all but `C/N` of what is owed
  have owe : owes D J T h x e ≤ (A - B) + n * (C₃ / N) := by
    refine he.trans ?_
    rw [hA, hB, ← mul_sub, ← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ (by linarith)
    have q1 : a * (1 - 2 * κ) * ((1 + κ) ^ 3 * X ^ 3) ≤ (1 + 20 * κ) / 2 * X := by
      have h2 : X ^ 2 ≤ (1 + 4 * κ) ^ 2 * (D.Y ^ 2 / N) := by
        have := pow_le_pow_left₀ X0 hx 2
        rwa [mul_pow, div_pow, Real.sq_sqrt N0.le] at this
      have h3 : a * X ^ 2 ≤ (1 + 4 * κ) ^ 2 / 2 := by
        have := mul_le_mul_of_nonneg_left h2 a0.le
        refine this.trans ?_
        have e1 : a * ((1 + 4 * κ) ^ 2 * (D.Y ^ 2 / N)) = (1 - κ) * ((1 + 4 * κ) ^ 2 / 2) := by rw [ha]; field_simp
        rw [e1]; have : 0 ≤ κ * ((1 + 4 * κ) ^ 2 / 2) := by positivity
        linarith
      have h4 : (1 - 2 * κ) * (1 + κ) ^ 3 * (a * X ^ 2) ≤ 1 * (1 + κ) ^ 3 * ((1 + 4 * κ) ^ 2 / 2) := by gcongr; linarith
      have h5 := lone_sums hκ κ1
      have h6 := mul_le_mul_of_nonneg_right (h4.trans (by linarith : _ ≤ (1 + 20 * κ) / 2)) X0
      linarith
    have q2 : r * X ^ 2 ≤ X / 2 := by
      have h2 : r * X ≤ 1 / 2 := by
        have := mul_le_mul_of_nonneg_left hx r0.le
        refine this.trans (le_of_eq ?_); rw [hr]; field_simp
      have := mul_le_mul_of_nonneg_right h2 X0; linarith
    have q3 : (1 + κ) * y ≤ κ * a * (c₄ * y ^ 2) + C₃ / N := by
      have e1 : C₃ / N = (1 + κ) ^ 2 / (4 * (κ * a * c₄)) := by rw [hC₃, ha]; field_simp; ring
      set z := κ * a * c₄ with hz
      have z0 : 0 < z := by positivity
      have : 0 ≤ (2 * z * y - (1 + κ)) ^ 2 / (4 * z) := by positivity
      have e2 : (2 * z * y - (1 + κ)) ^ 2 / (4 * z) = z * y ^ 2 - (1 + κ) * y + (1 + κ) ^ 2 / (4 * z) := by field_simp; ring
      rw [e2] at this; rw [e1]
      have e3 : κ * a * (c₄ * y ^ 2) = z * y ^ 2 := by rw [hz]; ring
      rw [e3]; linarith
    have q4 := mul_le_mul_of_nonneg_left t3 (by positivity : 0 ≤ a * (1 - 2 * κ))
    have q5 : a * (1 - 2 * κ) * (κ * (c₄ * y ^ 2)) + κ * a * (c₄ * y ^ 2) ≤ 2 * κ * a * hd := by
      have h2 := mul_le_mul_of_nonneg_left sh (by positivity : 0 ≤ 2 * κ * a)
      have h3 : 0 ≤ a * (2 * κ) * (κ * (c₄ * y ^ 2)) := by positivity
      linarith
    have q6 : 0 ≤ 2 * κ * a * tq' := by positivity
    have eτ : τ = X + y := by rw [hy]; ring
    have q7 : (1 + κ) * τ = (1 + κ) * X + (1 + κ) * y := by rw [eτ]; ring
    rw [q7]
    linarith
  have split : ∫⁻ w, bel h w * ENNReal.ofReal (n * (F * (2 * D.Y ^ 2 / N) * gloom D t p (D.Y / √N) w + (C + C₃) / N)) = (∫⁻ w, bel h w * ENNReal.ofReal (φ w)) + ENNReal.ofReal (n * ((C + C₃) / N)) := by
    have e1 : ENNReal.ofReal (n * ((C + C₃) / N)) = ∫⁻ w, bel h w * ENNReal.ofReal (n * ((C + C₃) / N)) := by rw [lintegral_mul_const _ (bel_meas h), bel_one, one_mul]
    rw [e1, bel_add h mφ.ennreal_ofReal]
    refine lintegral_congr fun w => ?_
    rw [← ENNReal.ofReal_add (φ0 w) (by positivity), hφ]; simp only; rw [mul_add n]
  rw [split]
  have fl : n * (C₃ / N) ≤ n * ((C + C₃) / N) := by gcongr; linarith
  exact (ENNReal.ofReal_le_ofReal (by linarith : _ ≤ (A - B) + n * ((C + C₃) / N))).trans (ENNReal.ofReal_add_le.trans (add_le_add near le_rfl))
end Lone

section Haze
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {p : k → ℝ} {t : ℕ} {β : ℝ}

/-- Worlds stretched along one line. -/
lemma pull_line (a c : k → ℝ) (hr : 0 < 1 + c ⬝ᵥ a) {f : (k → ℝ) → ℝ≥0∞} (hf : Measurable f) : ∫⁻ w, f (w + (c ⬝ᵥ w) • a) = ENNReal.ofReal (1 / (1 + c ⬝ᵥ a)) * ∫⁻ w, f w := by
  set M : Matrix k k ℝ := 1 + replicateCol Unit a * replicateRow Unit c with hM
  have dM : M.det = 1 + c ⬝ᵥ a := det_one_add_replicateCol_mul_replicateRow a c
  have eM : ∀ w, M *ᵥ w = w + (c ⬝ᵥ w) • a := fun w => by
    rw [hM, add_mulVec, one_mulVec, ← mulVec_mulVec]
    congr 1; funext i
    simp [mulVec, dotProduct, replicateCol, replicateRow, mul_comm]
  have hd : M.det ≠ 0 := by rw [dM]; exact hr.ne'
  have h := Real.map_matrix_volume_pi_eq_smul_volume_pi hd
  have hm : Measurable M.mulVecLin := (LinearMap.continuous_of_finiteDimensional _).measurable
  have h2 := lintegral_map (μ := volume) hf hm
  rw [h, lintegral_smul_measure] at h2
  simp only [mulVecLin_apply, eM] at h2
  rw [← h2, dM, abs_of_pos (by positivity), one_div]; rfl

/-- **The mean of the gloom**, `b` the light that strays bring. -/
noncomputable def haze (D : Slow s u k O) (t : ℕ) (p : k → ℝ) (h : St k) (b : ℝ) : ℝ≥0∞ := ∫⁻ w, bel h w * ENNReal.ofReal (gloom D t p b w)

lemma Lone.haze_le (hl : Lone D p t β) (h : St k) {b : ℝ} (b0 : 0 < b) : haze D t p h b ≤ ENNReal.ofReal (1 / b) := by
  calc _ ≤ ∫⁻ w, bel h w * ENNReal.ofReal (1 / b) := lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (by
          have := hl.dusk_nn w; rw [gloom]; gcongr; linarith)) _
    _ = _ := by rw [lintegral_mul_const _ (bel_meas h), bel_one, one_mul]

/-- With less light the gloom grows, but by no more than the light went down. -/
lemma Lone.haze_mild (hl : Lone D p t β) (h : St k) {b b' : ℝ} (b0 : 0 < b) (hb : b ≤ b') : haze D t p h b ≤ ENNReal.ofReal (b' / b) * haze D t p h b' := by
  rw [haze, haze, bel_mul h _ (gloom_meas b').ennreal_ofReal]
  refine lintegral_mono fun w => mul_le_mul_right ?_ _
  have d0 := hl.dusk_nn w
  have b1 : 0 < b' := by linarith
  rw [← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [gloom, gloom, div_mul_div_comm, mul_one, div_le_div_iff₀ (by positivity) (mul_pos b0 (by linarith))]
  nlinarith

set_option maxHeartbeats 1000000 in
/-- **Near where the best place has none of the missed direction, worlds look the same at every scale.** -/
theorem Lone.scale (hl : Lone D p t β) (h : St k) {ε : ℝ} (e0 : 0 < ε) : ∃ δ : ℝ, 0 < δ ∧ ∀ r b : ℝ, 0 < r → 0 < b →
    ∫⁻ w, (if |along D p w| ≤ δ ∧ r * |along D p w| ≤ δ then bel h w * ENNReal.ofReal (gloom D t p b w) else 0) ≤ ENNReal.ofReal ((1 + ε) * r) * haze D t p h (b * r ^ 2) := by
  have hC := spr_pos h
  have hG := hl.ground_pos.inv
  have p0 : D.E *ᵥ p ≠ 0 := fun h0 => by have := hl.unit; rw [h0, dotProduct_zero] at this; exact zero_ne_one this
  set X := (D.E *ᵥ p) ⬝ᵥ spr h *ᵥ (D.E *ᵥ p) with hX
  have X0 : 0 < X := by have := hC.dotProduct_mulVec_pos p0; rwa [star_trivial] at this
  set v := (1 / X) • spr h *ᵥ (D.E *ᵥ p) with hv
  have Ev : (D.E *ᵥ p) ⬝ᵥ v = 1 := by rw [hv, dotProduct_smul, ← hX, smul_eq_mul]; field_simp
  have θv : along D p v = 1 := by rw [along, move D.E_symm, Ev]
  have Lv : (spr h)⁻¹ *ᵥ v = (1 / X) • D.E *ᵥ p := by rw [hv, mulVec_smul, mulVec_mulVec, nonsing_inv_mul _ hC.det_pos.ne'.isUnit, one_mulVec]
  set μ := along D p h.1 with hμ
  set f := D.E *ᵥ v - D.E *ᵥ p with hf
  set z := f ⬝ᵥ (ground D t p)⁻¹ *ᵥ f with hz
  have z0 : 0 ≤ z := form_nonneg hG _
  set c := min ε 1 / 3 with hc
  have c0 : 0 < c := by positivity
  have cc : (1 + c) * (1 + c) ≤ 1 + ε := by
    have h1 : c ≤ ε / 3 := by rw [hc]; have := min_le_left ε 1; linarith
    have h2 : c ≤ 1 / 3 := by rw [hc]; have := min_le_right ε 1; linarith
    nlinarith
  have lc : 0 < Real.log (1 + c) := Real.log_pos (by linarith)
  -- `δ` small
  obtain ⟨δ, δ0, δ1, δ2, δ3⟩ : ∃ δ : ℝ, 0 < δ ∧ δ ≤ 1 ∧ (1 + 1 / c) * (4 * δ * z) ≤ c ∧ δ * (1 + 4 * |μ|) / X / 2 ≤ Real.log (1 + c) := by
    refine ⟨min 1 (min (c / ((1 + 1 / c) * (4 * z) + 1)) (2 * X * Real.log (1 + c) / (1 + 4 * |μ|))), by positivity, min_le_left _ _, ?_, ?_⟩
    · have h1 := (min_le_right 1 (min (c / ((1 + 1 / c) * (4 * z) + 1)) (2 * X * Real.log (1 + c) / (1 + 4 * |μ|)))).trans (min_le_left _ _)
      set δ := min 1 (min (c / ((1 + 1 / c) * (4 * z) + 1)) (2 * X * Real.log (1 + c) / (1 + 4 * |μ|))) with hδ
      have d0 : 0 ≤ δ := by positivity
      rw [le_div_iff₀ (by positivity)] at h1; linarith
    · have h1 := (min_le_right 1 (min (c / ((1 + 1 / c) * (4 * z) + 1)) (2 * X * Real.log (1 + c) / (1 + 4 * |μ|)))).trans (min_le_right _ _)
      rw [le_div_iff₀ (by positivity)] at h1
      rw [div_div, div_le_iff₀ (by positivity)]; linarith
  refine ⟨δ, δ0, fun r b r0 b0 => ?_⟩
  set S : (k → ℝ) → k → ℝ := fun w => w + ((D.E *ᵥ p) ⬝ᵥ w) • ((r - 1) • v) with hS
  have θE : ∀ w, (D.E *ᵥ p) ⬝ᵥ w = along D p w := fun w => (move D.E_symm p w).symm
  have θS : ∀ w, along D p (S w) = r * along D p w := fun w => by
    rw [hS]; simp only; rw [along, mulVec_add, mulVec_smul, mulVec_smul, dotProduct_add, dotProduct_smul, dotProduct_smul, θE]
    change along D p w + along D p w • (r - 1) • along D p v = _
    rw [θv]; simp only [smul_eq_mul]; ring
  have br : 0 < b * r ^ 2 := by positivity
  have pt : ∀ w, (if |along D p w| ≤ δ ∧ r * |along D p w| ≤ δ then bel h w * ENNReal.ofReal (gloom D t p b w) else 0) ≤ ENNReal.ofReal ((1 + ε) * r ^ 2) * (bel h (S w) * ENNReal.ofReal (gloom D t p (b * r ^ 2) (S w))) := fun w => by
    split_ifs with hw
    swap; · exact zero_le
    obtain ⟨w1, w2⟩ := hw
    set θ := along D p w with hθ
    have w2' : |r * θ| ≤ δ := by rw [abs_mul, abs_of_pos r0]; exact w2
    set σ := (r - 1) * θ with hσ
    have eS : S w = w + σ • v := by rw [hS]; simp only; rw [θE, smul_smul, hσ, mul_comm (r - 1)]
    have σ1 : |σ| ≤ 2 * δ := by
      have : σ = r * θ - θ := by rw [hσ]; ring
      rw [this]; exact (abs_sub _ _).trans (by linarith)
    have σ2 : σ ^ 2 ≤ 4 * δ := by
      have : σ ^ 2 = |σ| ^ 2 := (sq_abs σ).symm
      rw [this]; have := pow_le_pow_left₀ (abs_nonneg σ) σ1 2; nlinarith
    -- the belief hardly changes
    have b1 : bel h w ≤ ENNReal.ofReal (1 + c) * bel h (S w) := by
      rw [bel, bel, ← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      have en : (S w - h.1) ⬝ᵥ (spr h)⁻¹ *ᵥ (S w - h.1) = (w - h.1) ⬝ᵥ (spr h)⁻¹ *ᵥ (w - h.1) + ((r * θ) ^ 2 - θ ^ 2 - 2 * (r * θ - θ) * μ) / X := by
        have h1 : S w - h.1 = (w - h.1) + σ • v := by rw [eS]; abel
        have h2 : (w - h.1) ⬝ᵥ (D.E *ᵥ p) = θ - μ := by rw [dotProduct_comm, dotProduct_sub, θE, θE]
        rw [h1, mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, mulVec_smul, Lv, smul_dotProduct, symm_form hC.inv (w - h.1) v, Lv]
        simp only [dotProduct_smul, smul_dotProduct, smul_eq_mul, h2]
        rw [dotProduct_comm v, Ev, hσ]; field_simp; ring
      have ee : ((r * θ) ^ 2 - θ ^ 2 - 2 * (r * θ - θ) * μ) / X / 2 ≤ Real.log (1 + c) := by
        refine le_trans ?_ δ3
        gcongr
        have h1 : (r * θ) ^ 2 ≤ δ := by
          rw [← sq_abs]; have := pow_le_pow_left₀ (abs_nonneg _) w2' 2; nlinarith
        have h2 : -(2 * (r * θ - θ) * μ) ≤ 4 * δ * |μ| := by
          refine (neg_le_abs _).trans ?_
          rw [abs_mul, abs_mul, abs_two]
          have : |r * θ - θ| ≤ 2 * δ := (abs_sub _ _).trans (by linarith)
          have := mul_le_mul_of_nonneg_right this (abs_nonneg μ); linarith
        have := sq_nonneg θ; linarith
      simp only [Belief.normalVec, Belief.energy, en]
      set K := (√(2 * Real.pi) ^ Fintype.card k * √(spr h).det)⁻¹
      have K0 : 0 ≤ K := by positivity
      set q := (w - h.1) ⬝ᵥ (spr h)⁻¹ *ᵥ (w - h.1)
      set d := ((r * θ) ^ 2 - θ ^ 2 - 2 * (r * θ - θ) * μ) / X
      have h3 : Real.exp (-q / 2) = Real.exp (d / 2) * Real.exp (-(q + d) / 2) := by rw [← Real.exp_add]; congr 1; ring
      have h4 : Real.exp (d / 2) ≤ 1 + c := by rw [← Real.exp_log (by linarith : 0 < 1 + c)]; exact Real.exp_le_exp.2 ee
      rw [h3]
      have := mul_le_mul_of_nonneg_right h4 (mul_nonneg K0 (Real.exp_pos (-(q + d) / 2)).le)
      linarith
    -- nor what the place tells, for its scale
    have g1 : gloom D t p b w ≤ (1 + c) * r ^ 2 * gloom D t p (b * r ^ 2) (S w) := by
      have l0 := hl.lamp_nn w
      have l0' := hl.lamp_nn (S w)
      have a1 : aside D p w = aside D p (S w) + (-σ) • f := by
        rw [aside, aside, θS, eS, mulVec_add, mulVec_smul, hf, ← hθ, smul_sub, neg_smul, neg_smul]
        have : r * θ = θ + σ := by rw [hσ]; ring
        rw [this, add_smul]; abel
      have l1 : 1 + lamp D t p w ≤ (1 + c) * (1 + lamp D t p (S w)) := by
        have h1 := form_two hG (aside D p (S w)) ((-σ) • f) c0
        rw [← a1, mulVec_smul, dotProduct_smul, smul_dotProduct, ← hz] at h1
        change lamp D t p w ≤ (1 + c) * lamp D t p (S w) + (1 + 1 / c) * (-σ * (-σ * z)) at h1
        have h2 : (1 + 1 / c) * (-σ * (-σ * z)) ≤ c := by
          refine le_trans ?_ δ2
          have : -σ * (-σ * z) = σ ^ 2 * z := by ring
          rw [this]; gcongr
        linarith
      have d1 : dusk D t p (S w) ≤ (1 + c) * r ^ 2 * dusk D t p w := by
        rw [dusk, dusk, θS, ← hθ, mul_div_assoc', div_le_div_iff₀ (by linarith) (by linarith)]
        have := mul_le_mul_of_nonneg_left l1 (sq_nonneg (r * θ)); linarith
      have d0 := hl.dusk_nn w
      have d0' := hl.dusk_nn (S w)
      rw [gloom, gloom, mul_one_div, div_le_div_iff₀ (by linarith) (by linarith), one_mul]
      have : 0 ≤ c * (r ^ 2 * b) := by positivity
      linarith
    refine (mul_le_mul' b1 (ENNReal.ofReal_le_ofReal g1)).trans ?_
    rw [ENNReal.ofReal_mul (by positivity)]
    have : ENNReal.ofReal (1 + c) * bel h (S w) * (ENNReal.ofReal ((1 + c) * r ^ 2) * ENNReal.ofReal (gloom D t p (b * r ^ 2) (S w))) = ENNReal.ofReal ((1 + c) * ((1 + c) * r ^ 2)) * (bel h (S w) * ENNReal.ofReal (gloom D t p (b * r ^ 2) (S w))) := by
      rw [ENNReal.ofReal_mul (p := 1 + c) (q := (1 + c) * r ^ 2) (by positivity)]; ring
    rw [this]
    refine mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _
    have := mul_le_mul_of_nonneg_right cc (sq_nonneg r); linarith
  refine (lintegral_mono pt).trans ?_
  have mF : Measurable fun w => bel h w * ENNReal.ofReal (gloom D t p (b * r ^ 2) w) := (bel_meas h).mul (gloom_meas _).ennreal_ofReal
  have e1 : 1 + (D.E *ᵥ p) ⬝ᵥ ((r - 1) • v) = r := by rw [dotProduct_smul, Ev, smul_eq_mul]; ring
  have cv := pull_line ((r - 1) • v) (D.E *ᵥ p) (by rw [e1]; exact r0) mF
  rw [e1] at cv
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, cv, ← mul_assoc, ← ENNReal.ofReal_mul (by positivity)]
  refine le_of_eq ?_
  rw [haze]; congr 2; field_simp

/-- What lies off, is bounded. -/
theorem Lone.scale_all (hl : Lone D p t β) (h : St k) {ε : ℝ} (e0 : 0 < ε) : ∃ C : ℝ, 0 ≤ C ∧ ∀ r b : ℝ, 0 < r → 0 < b →
    haze D t p h b ≤ ENNReal.ofReal ((1 + ε) * r) * haze D t p h (b * r ^ 2) + ENNReal.ofReal (C * (1 + r ^ 2)) := by
  obtain ⟨δ, δ0, near⟩ := hl.scale h e0
  set N : Matrix k k ℝ := D.E - vecMulVec (D.E *ᵥ p) (D.E *ᵥ p) with hN
  have eN : ∀ w, aside D p w = N *ᵥ w := fun w => by
    rw [hN, sub_mulVec, vecMulVec_mulVec, op_smul_eq_smul, aside, along, move D.E_symm p w]
  set M := Nᵀ * (ground D t p)⁻¹ * N with hM
  have eM : ∀ w, lamp D t p w = w ⬝ᵥ M *ᵥ w := fun w => by
    rw [lamp, eN, hM, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec w, vecMul_transpose]
  have mM : Measurable fun w : k → ℝ => ENNReal.ofReal ((w ⬝ᵥ M *ᵥ w) ^ 2) := ((meas_dot measurable_id (meas_mulVec measurable_const measurable_id)).pow_const 2).ennreal_ofReal
  set q := ∫⁻ w, bel h w * ENNReal.ofReal ((w ⬝ᵥ M *ᵥ w) ^ 2) with hq
  have fq : q ≠ ⊤ := square_mean h M
  refine ⟨(2 + q.toReal) / δ ^ 2, by have := ENNReal.toReal_nonneg (a := q); positivity, fun r b r0 b0 => ?_⟩
  set c := (1 + r ^ 2) / δ ^ 2 with hc
  have c0 : 0 ≤ c := by positivity
  have m1 : Measurable (along D p) := meas_dot measurable_const (meas_mulVec measurable_const measurable_id)
  have mA : MeasurableSet {w : k → ℝ | |along D p w| ≤ δ ∧ r * |along D p w| ≤ δ} := (measurableSet_le (continuous_abs.measurable.comp m1) measurable_const).inter (measurableSet_le ((continuous_abs.measurable.comp m1).const_mul r) measurable_const)
  have mg : Measurable fun w => bel h w * ENNReal.ofReal (gloom D t p b w) := (bel_meas h).mul (gloom_meas _).ennreal_ofReal
  have mi : Measurable fun w => (if |along D p w| ≤ δ ∧ r * |along D p w| ≤ δ then bel h w * ENNReal.ofReal (gloom D t p b w) else 0) := Measurable.ite mA mg measurable_const
  have pt : ∀ w, bel h w * ENNReal.ofReal (gloom D t p b w) ≤ (if |along D p w| ≤ δ ∧ r * |along D p w| ≤ δ then bel h w * ENNReal.ofReal (gloom D t p b w) else 0) + bel h w * (ENNReal.ofReal c * (ENNReal.ofReal 2 + ENNReal.ofReal ((w ⬝ᵥ M *ᵥ w) ^ 2))) := fun w => by
    split_ifs with hw
    · exact le_add_right le_rfl
    rw [zero_add]
    refine mul_le_mul_right ?_ _
    rw [← ENNReal.ofReal_add zero_le_two (sq_nonneg _), ← ENNReal.ofReal_mul c0]
    refine ENNReal.ofReal_le_ofReal ?_
    have l0 := hl.lamp_nn w
    have θ0 : δ ^ 2 ≤ (1 + r ^ 2) * along D p w ^ 2 := by
      rw [← sq_abs (along D p w)]
      have a0 := abs_nonneg (along D p w)
      rcases not_and_or.1 hw with h1 | h1
      · have := pow_le_pow_left₀ δ0.le (not_le.1 h1).le 2
        have : 0 ≤ r ^ 2 * |along D p w| ^ 2 := by positivity
        linarith
      · have := pow_le_pow_left₀ δ0.le (not_le.1 h1).le 2
        rw [mul_pow] at this
        have : 0 ≤ |along D p w| ^ 2 := by positivity
        linarith
    have θ1 : 0 < along D p w ^ 2 := by
      rcases (sq_nonneg (along D p w)).eq_or_lt with h1 | h1
      · rw [← h1, mul_zero] at θ0; exact absurd θ0 (not_le.2 (by positivity))
      · exact h1
    have d0 := hl.dusk_nn w
    have d1 : 0 < dusk D t p w := by rw [dusk]; positivity
    have g1 : gloom D t p b w ≤ (1 + lamp D t p w) / along D p w ^ 2 := by
      calc gloom D t p b w ≤ 1 / dusk D t p w := by rw [gloom]; gcongr; linarith
        _ = _ := by rw [dusk, one_div_div]
    refine g1.trans ?_
    rw [div_le_iff₀ θ1, hc]
    have h2 : 1 + lamp D t p w ≤ 2 + (w ⬝ᵥ M *ᵥ w) ^ 2 := by rw [eM]; nlinarith [sq_nonneg (w ⬝ᵥ M *ᵥ w - 1)]
    have h3 : 1 ≤ (1 + r ^ 2) / δ ^ 2 * along D p w ^ 2 := by rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]; linarith
    have h4 : 0 ≤ 2 + (w ⬝ᵥ M *ᵥ w) ^ 2 := by positivity
    have := mul_le_mul_of_nonneg_left h3 h4
    linarith
  refine (lintegral_mono pt).trans ?_
  rw [lintegral_add_left mi]
  refine add_le_add (near r b r0 b0) (le_of_eq ?_)
  rw [← bel_mul h _ (mM.const_add _), ← bel_add h measurable_const, lintegral_mul_const _ (bel_meas h), bel_one, one_mul, ← hq, ← ENNReal.ofReal_toReal fq, ← ENNReal.ofReal_add zero_le_two ENNReal.toReal_nonneg, ← ENNReal.ofReal_mul c0, hc, ENNReal.toReal_ofReal ENNReal.toReal_nonneg]
  congr 1; ring

/-- The gloom grows without end as the light goes. -/
theorem Lone.haze_grows (hl : Lone D p t β) (h : St k) {b : ℝ} (b0 : 0 < b) : ∃ c : ℝ, 0 < c ∧ ∀ r : ℝ, 0 < r → r ≤ 1 → ENNReal.ofReal (c / r) ≤ haze D t p h (b * r ^ 2) := by
  obtain ⟨δ, δ0, near⟩ := hl.scale h one_pos
  have ca : Continuous (along D p) := by unfold along; fun_prop
  set U := {w : k → ℝ | |along D p w| < δ} with hU
  have oU : IsOpen U := isOpen_lt ca.abs continuous_const
  have nU : U.Nonempty := ⟨0, by rw [hU]; simp only [Set.mem_ofPred_eq]; rw [along, mulVec_zero, dotProduct_zero, abs_zero]; exact δ0⟩
  set g : (k → ℝ) → ℝ≥0∞ := fun w => bel h w * ENNReal.ofReal (gloom D t p b w) with hg
  have mg : Measurable g := (bel_meas h).mul (gloom_meas _).ennreal_ofReal
  have g0 : ∀ w, 0 < g w := fun w => by
    refine ENNReal.mul_pos ?_ ?_
    · rw [bel]; refine (ENNReal.ofReal_pos.2 ?_).ne'
      have := (spr_pos h).det_pos
      rw [Belief.normalVec]; positivity
    · refine (ENNReal.ofReal_pos.2 ?_).ne'
      have := hl.dusk_nn w; rw [gloom]; positivity
  set I := ∫⁻ w in U, g w with hI
  have I0 : 0 < I := by
    rw [hI, setLIntegral_pos_iff mg]
    have : Function.support g = Set.univ := Set.eq_univ_of_forall fun w => (g0 w).ne'
    rw [this, Set.univ_inter]; exact oU.measure_pos _ nU
  have hle : ∀ r, 0 < r → r ≤ 1 → I ≤ ENNReal.ofReal ((1 + 1) * r) * haze D t p h (b * r ^ 2) := fun r r0 r1 => by
    refine le_trans ?_ (near r b r0 b0)
    rw [hI, ← lintegral_indicator oU.measurableSet]
    refine lintegral_mono fun w => ?_
    by_cases hw : w ∈ U
    · have h1 : |along D p w| < δ := hw
      have h2 : r * |along D p w| ≤ δ := (mul_le_of_le_one_left (abs_nonneg _) r1).trans h1.le
      rw [Set.indicator_of_mem hw, ite_eq_left ⟨h1.le, h2⟩]
    · rw [Set.indicator_of_notMem hw]; exact zero_le
  have If : I ≠ ⊤ := by
    refine ne_top_of_le_ne_top ?_ (hle 1 one_pos le_rfl)
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ne_top_of_le_ne_top ENNReal.ofReal_ne_top (hl.haze_le h (by positivity)))
  refine ⟨I.toReal / 2, half_pos (ENNReal.toReal_pos I0.ne' If), fun r r0 r1 => ?_⟩
  have h1 := mul_le_mul_right (hle r r0 r1) (ENNReal.ofReal (1 / (2 * r)))
  rw [← mul_assoc, ← ENNReal.ofReal_mul (by positivity), show 1 / (2 * r) * ((1 + 1) * r) = 1 by field_simp; norm_num, ENNReal.ofReal_one, one_mul] at h1
  refine le_trans (le_of_eq ?_) h1
  rw [← ENNReal.ofReal_toReal If, ← ENNReal.ofReal_mul (by positivity), ENNReal.toReal_ofReal ENNReal.toReal_nonneg]
  congr 1; field_simp
end Haze

lemma four_root {x : ℝ} (hx : 0 ≤ x) : √√x ^ 4 = x := by
  calc √√x ^ 4 = (√√x ^ 2) ^ 2 := by ring
    _ = _ := by rw [Real.sq_sqrt (Real.sqrt_nonneg _), Real.sq_sqrt hx]

/-- `Σ J n^{1/4}/n ≤ 4 n^{1/4}` over the stretches. -/
lemma Slowly.four_sum {J : ℕ → ℕ} (hJ : Slowly J) (M : ℕ) : ∑ T ∈ range M, (J T : ℝ) / upTo J (T + 1) * √√(upTo J (T + 1)) ≤ 4 * √√(upTo J M) := by
  induction M with
  | zero => simp
  | succ M ih =>
    rw [sum_range_succ]
    have N0 := hJ.pos M
    have e : (upTo J (M + 1) : ℝ) = upTo J M + J M := by rw [upTo_succ]; push_cast; rfl
    have a4 := four_root (Nat.cast_nonneg (upTo J M) : (0 : ℝ) ≤ _)
    have b4 := four_root N0.le
    have b0 : 0 < √√(upTo J (M + 1) : ℝ) := by positivity
    have a0 : 0 ≤ √√(upTo J M : ℝ) := by positivity
    set a := √√(upTo J M : ℝ); set b := √√(upTo J (M + 1) : ℝ)
    have ab : a ≤ b := Real.sqrt_le_sqrt (Real.sqrt_le_sqrt (by rw [e]; linarith [(Nat.cast_nonneg (J M) : (0 : ℝ) ≤ J M)]))
    have h1 : (J M : ℝ) = b ^ 4 - a ^ 4 := by rw [a4, b4, e]; ring
    have h2 : (J M : ℝ) / upTo J (M + 1) * b ≤ 4 * b - 4 * a := by
      rw [← b4, h1, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
      have h3 : (b ^ 4 - a ^ 4) ≤ 4 * (b - a) * b ^ 3 := by
        have e2 : b ^ 4 - a ^ 4 = (b - a) * ((b + a) * (b ^ 2 + a ^ 2)) := by ring
        have h4 : (b + a) * (b ^ 2 + a ^ 2) ≤ (b + b) * (b ^ 2 + b ^ 2) := by gcongr
        have := mul_le_mul_of_nonneg_left h4 (sub_nonneg.2 ab)
        rw [e2]; linarith
      have := mul_le_mul_of_nonneg_right h3 b0.le
      linarith
    linarith

section Lone
universe v v'
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ} {p : k → ℝ} {t : ℕ} {β : ℝ}

/-- `haze` as a number. -/
noncomputable def mist (D : Slow s u k O) (t : ℕ) (p : k → ℝ) (h : St k) (b : ℝ) : ℝ := (haze D t p h b).toReal

lemma mist_nn (h : St k) (b : ℝ) : 0 ≤ mist D t p h b := ENNReal.toReal_nonneg

lemma Lone.mist_eq (hl : Lone D p t β) (h : St k) {b : ℝ} (b0 : 0 < b) : haze D t p h b = ENNReal.ofReal (mist D t p h b) :=
  (ENNReal.ofReal_toReal (ne_top_of_le_ne_top ENNReal.ofReal_ne_top (hl.haze_le h b0))).symm

lemma Lone.mist_le (hl : Lone D p t β) (h : St k) {b : ℝ} (b0 : 0 < b) : mist D t p h b ≤ 1 / b := by
  have := hl.haze_le h b0
  rwa [hl.mist_eq h b0, ENNReal.ofReal_le_ofReal_iff (by positivity)] at this

lemma Lone.mist_mild (hl : Lone D p t β) (h : St k) {b b' : ℝ} (b0 : 0 < b) (hb : b ≤ b') : mist D t p h b ≤ b' / b * mist D t p h b' := by
  have b1 : 0 < b' := by linarith
  have := hl.haze_mild h b0 hb
  rwa [hl.mist_eq h b0, hl.mist_eq h b1, ← ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_le_ofReal_iff (mul_nonneg (by positivity) (mist_nn _ _))] at this

lemma Lone.mist_scale (hl : Lone D p t β) (h : St k) {ε : ℝ} (e0 : 0 < ε) : ∃ C : ℝ, 0 ≤ C ∧ ∀ r b : ℝ, 0 < r → 0 < b → mist D t p h b ≤ (1 + ε) * r * mist D t p h (b * r ^ 2) + C * (1 + r ^ 2) := by
  obtain ⟨C, C0, hC⟩ := hl.scale_all h e0
  refine ⟨C, C0, fun r b r0 b0 => ?_⟩
  have := hC r b r0 b0
  have m0 := mist_nn (D := D) (t := t) (p := p) h (b * r ^ 2)
  rwa [hl.mist_eq h b0, hl.mist_eq h (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_le_ofReal_iff (by positivity)] at this

lemma Lone.mist_grows (hl : Lone D p t β) (h : St k) {b : ℝ} (b0 : 0 < b) : ∃ c : ℝ, 0 < c ∧ ∀ r : ℝ, 0 < r → r ≤ 1 → c / r ≤ mist D t p h (b * r ^ 2) := by
  obtain ⟨c, c0, hc⟩ := hl.haze_grows h b0
  refine ⟨c, c0, fun r r0 r1 => ?_⟩
  have := hc r r0 r1
  rwa [hl.mist_eq h (by positivity), ENNReal.ofReal_le_ofReal_iff (mist_nn _ _)] at this

lemma lone_share {θ κ : ℝ} (θ0 : 0 < θ) (θ1 : θ ≤ 1 / 100) (k0 : 0 < κ) (kθ : κ ≤ θ) : (1 + θ) * ((1 + θ) * ((1 + θ) * ((1 + 11 / 2 * κ) ^ 2 / (1 - 4 * κ)) + θ)) ≤ 1 + 40 * θ := by
  have h1 : (1 + 11 / 2 * κ) ^ 2 / (1 - 4 * κ) ≤ 1 + 17 * θ := by
    rw [div_le_iff₀ (by linarith)]
    have h2 : (1 + 11 / 2 * κ) ^ 2 ≤ (1 + 17 * κ) * (1 - 4 * κ) := by nlinarith
    have h3 := mul_le_mul_of_nonneg_right (by linarith : 1 + 17 * κ ≤ 1 + 17 * θ) (by linarith : 0 ≤ 1 - 4 * κ)
    linarith
  have h2 : (1 + θ) * ((1 + 11 / 2 * κ) ^ 2 / (1 - 4 * κ)) + θ ≤ 1 + 20 * θ := by
    have := mul_le_mul_of_nonneg_left h1 (by linarith : 0 ≤ 1 + θ)
    nlinarith
  have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (1 + θ) * (1 + θ))
  have h4 : (1 + θ) * (1 + θ) ≤ 1 + 3 * θ := by nlinarith
  have h5 := mul_le_mul_of_nonneg_right h4 (by positivity : 0 ≤ 1 + 20 * θ)
  nlinarith

set_option maxHeartbeats 1000000 in
/-- **With one direction missed the line loses `8 Y² × the mean of the gloom at light Y/√N`**, but for a share and a number: of the order `N^{1/4}`. -/
theorem line_lone [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) (hp : Picks D J pick) (hP : Missed D (vecMulVec p p) 1) (hl : Lone D p t β)
    {ε : ℝ} (e0 : 0 < ε) (h₀ : St k) (q₀ : k → ℝ) (l₀ : ℕ → u → ℝ) (x₀ : s → ℝ) : ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℕ, ∫⁻ w, bel h₀ w * lostR D (lineNext D J pick) (lineAct D pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤
      ENNReal.ofReal ((1 + ε) * (8 * D.Y ^ 2) * mist D t p h₀ (D.Y / √(N + 1 : ℕ)) + C) := by
  have hY := D.hY
  set θ := min ε 1 / 100 with hθ
  have θ0 : 0 < θ := by positivity
  have θ1 : θ ≤ 1 / 100 := by rw [hθ]; have := min_le_right ε 1; linarith
  have θε : 40 * θ ≤ ε := by rw [hθ]; have := min_le_left ε 1; linarith
  obtain ⟨κ, k0, kθ, life⟩ := line_loses H hJ hp θ0 (by linarith)
  obtain ⟨C₂, C20, fi⟩ := fine_lone H hJ hP hl k0 (by linarith)
  set φ := mist D t p h₀ with hφ
  have φ0 : ∀ b, 0 ≤ φ b := fun b => mist_nn _ _
  set F := (1 + 11 / 2 * κ) ^ 2 / (1 - 4 * κ) with hF
  have k4 : 0 < 1 - 4 * κ := by linarith
  have F0 : 0 ≤ F := by positivity
  set y : ℕ → ℝ := fun T => D.Y / √(upTo J (T + 1)) with hy
  have y0 : ∀ T, 0 < y T := fun T => by have := hJ.pos T; positivity
  set G : ℕ → (k → ℝ) → ℝ≥0∞ := fun T w => ENNReal.ofReal (J T * (F * (2 * D.Y ^ 2 / upTo J (T + 1)) * gloom D t p (y T) w + C₂ / upTo J (T + 1))) with hG
  obtain ⟨C, C0, hC⟩ := life G (fun T => ((((gloom_meas _).const_mul _).add_const _).const_mul _).ennreal_ofReal) fi h₀ q₀ l₀ x₀
  have iG : ∀ T, ∫⁻ w, bel h₀ w * G T w = ENNReal.ofReal (J T / upTo J (T + 1) * (F * (2 * D.Y ^ 2) * φ (y T) + C₂)) := fun T => by
    have N0 := hJ.pos T
    have c0 : 0 ≤ F * (2 * D.Y ^ 2) * (J T / upTo J (T + 1)) := by positivity
    have c1 : 0 ≤ C₂ * (J T / upTo J (T + 1)) := by positivity
    have e : ∀ w, G T w = ENNReal.ofReal (F * (2 * D.Y ^ 2) * (J T / upTo J (T + 1))) * ENNReal.ofReal (gloom D t p (y T) w) + ENNReal.ofReal (C₂ * (J T / upTo J (T + 1))) := fun w => by
      have g0 := hl.gloom_nn (y0 T).le w
      rw [hG, ← ENNReal.ofReal_mul c0, ← ENNReal.ofReal_add (mul_nonneg c0 g0) c1]; ring_nf
    have mg := (gloom_meas (D := D) (t := t) (p := p) (y T)).ennreal_ofReal
    simp only [e]
    rw [← bel_add h₀ (mg.const_mul _), ← bel_mul h₀ _ mg, lintegral_mul_const _ (bel_meas h₀), bel_one, one_mul]
    change ENNReal.ofReal _ * haze D t p h₀ (y T) + _ = _
    rw [hl.mist_eq h₀ (y0 T), ← ENNReal.ofReal_mul c0, ← ENNReal.ofReal_add (mul_nonneg c0 (φ0 _)) c1]; congr 1; ring
  obtain ⟨C₅, C50, sc⟩ := hl.mist_scale h₀ θ0
  obtain ⟨c, c0, gr⟩ := hl.mist_grows h₀ hY
  obtain ⟨C', C'0, hN⟩ := hJ.any θ0
  set C₆ := F * (2 * D.Y ^ 2) * (2 * C₅) + C₂ with hC₆
  have C60 : 0 ≤ C₆ := by positivity
  -- a log is a small share
  set α := θ * (8 * D.Y ^ 2) * c / (4 * C₆ + 1) with hα
  have α0 : 0 < α := by positivity
  have hα' : 4 * C₆ * α ≤ θ * (8 * D.Y ^ 2) * c := by
    rw [hα, mul_div_assoc', div_le_iff₀ (by positivity)]
    have : 0 ≤ θ * (8 * D.Y ^ 2) * c := by positivity
    linarith
  set A := (1 + θ) * F * (8 * D.Y ^ 2) + θ * (8 * D.Y ^ 2) with hA
  have A0 : 0 ≤ A := by positivity
  set C₇ := C₆ * (1 + 4 * |Real.log α|) with hC₇
  have C70 : 0 ≤ C₇ := by positivity
  have sums : ∀ M, 0 < M → ∑ T ∈ range M, (J T / upTo J (T + 1) * (F * (2 * D.Y ^ 2) * φ (y T) + C₂) : ℝ) ≤ A * φ (D.Y / √(upTo J M)) + C₇ := fun M hM => by
    have R1 : (1 : ℝ) ≤ upTo J M := by exact_mod_cast hM.trans_le (hJ.done M)
    set R := (upTo J M : ℝ) with hR
    have R0 : 0 < R := by linarith
    set X := √√R with hX
    have X0 : 0 < X := by positivity
    have X1 : 1 ≤ X := by rw [hX, Real.one_le_sqrt, Real.one_le_sqrt]; exact R1
    have X2 : X ^ 2 = √R := Real.sq_sqrt (Real.sqrt_nonneg _)
    set Φ := φ (D.Y / √R) with hΦ
    have one : ∀ T ∈ range M, (J T / upTo J (T + 1) * (F * (2 * D.Y ^ 2) * φ (y T) + C₂) : ℝ) ≤ (1 + θ) * F * (2 * D.Y ^ 2) * Φ / X * (J T / upTo J (T + 1) * √√(upTo J (T + 1))) + C₆ * (J T / upTo J (T + 1)) := fun T hT => by
      have N0 := hJ.pos T
      have hTM : (upTo J (T + 1) : ℝ) ≤ R := Nat.cast_le.2 (sum_le_sum_of_subset (range_mono (mem_range.1 hT)) : upTo J (T + 1) ≤ upTo J M)
      set n := (upTo J (T + 1) : ℝ) with hn
      set x := √√n with hx
      have x0 : 0 < x := by positivity
      have x2 : x ^ 2 = √n := Real.sq_sqrt (Real.sqrt_nonneg _)
      have xX : x ≤ X := Real.sqrt_le_sqrt (Real.sqrt_le_sqrt hTM)
      have h1 := sc (x / X) (y T) (by positivity) (y0 T)
      have e1 : y T * (x / X) ^ 2 = D.Y / √R := by
        have : 0 < √n := Real.sqrt_pos.2 N0
        rw [div_pow, x2, X2, hy]; simp only; rw [← hn]; field_simp
      rw [e1] at h1
      have h2 : (x / X) ^ 2 ≤ 1 := pow_le_one₀ (by positivity) ((div_le_one X0).2 xX)
      have h3 : φ (y T) ≤ (1 + θ) * (x / X) * Φ + 2 * C₅ := by
        have := mul_le_mul_of_nonneg_left h2 C50
        refine h1.trans ?_; linarith
      have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ F * (2 * D.Y ^ 2))
      have h5 := mul_le_mul_of_nonneg_left (add_le_add h4 (le_refl C₂)) (by positivity : (0 : ℝ) ≤ J T / n)
      refine h5.trans (le_of_eq ?_)
      rw [hC₆]; field_simp; ring
    refine (sum_le_sum one).trans ?_
    rw [sum_add_distrib, ← mul_sum, ← mul_sum]
    have s1 := mul_le_mul_of_nonneg_left (hJ.four_sum M) (by have := φ0 (D.Y / √R); positivity : 0 ≤ (1 + θ) * F * (2 * D.Y ^ 2) * Φ / X)
    have s2 := mul_le_mul_of_nonneg_left (hJ.log_sum M) C60
    have e1 : (1 + θ) * F * (2 * D.Y ^ 2) * Φ / X * (4 * √√(upTo J M : ℝ)) = (1 + θ) * F * (8 * D.Y ^ 2) * Φ := by rw [← hR, ← hX]; field_simp; ring
    rw [e1] at s1
    have l1 : Real.log R ≤ 4 * (α * X) + 4 * |Real.log α| := by
      have h1 := Real.log_le_sub_one_of_pos (mul_pos α0 X0)
      rw [Real.log_mul α0.ne' X0.ne'] at h1
      have h2 : Real.log R = 4 * Real.log X := by rw [← four_root R0.le, Real.log_pow]; push_cast; rfl
      have h3 := neg_abs_le (Real.log α)
      rw [h2]; linarith
    have l2 : c * X ≤ Φ := by
      have h1 := gr (1 / X) (by positivity) ((div_le_one X0).2 X1)
      have e2 : D.Y * (1 / X) ^ 2 = D.Y / √R := by rw [div_pow, X2, one_pow, mul_one_div]
      rw [e2] at h1
      refine le_trans (le_of_eq ?_) h1; field_simp
    have l3 := mul_le_mul_of_nonneg_left l1 C60
    have l4 := mul_le_mul_of_nonneg_right hα' X0.le
    have l5 := mul_le_mul_of_nonneg_left l2 (by positivity : 0 ≤ θ * (8 * D.Y ^ 2))
    rw [← hR] at s2
    rw [hA, hC₇]
    linarith
  set B := (1 + ε) * (8 * D.Y ^ 2) with hB
  refine ⟨(1 + θ) * (A * (√C' / D.Y) + C₇) + C, by positivity, fun N => ?_⟩
  obtain ⟨M, h1, h2⟩ := hN (N + 1)
  have M0 : 0 < M := by
    rcases Nat.eq_zero_or_pos M with h | h
    · rw [h] at h1; simp [upTo] at h1
    · exact h
  refine (lintegral_mono fun w => mul_le_mul_right (lost_mono ((Nat.le_succ N).trans h1) 0 x₀ w _) _).trans ((hC M).trans ?_)
  simp only [iG]
  have tn : ∀ T, 0 ≤ (J T / upTo J (T + 1) * (F * (2 * D.Y ^ 2) * φ (y T) + C₂) : ℝ) := fun T => by have := φ0 (y T); positivity
  rw [← ENNReal.ofReal_sum_of_nonneg fun T _ => tn T, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (mul_nonneg (by positivity) (sum_nonneg fun T _ => tn T)) C0]
  refine ENNReal.ofReal_le_ofReal ?_
  have n0 : (0 : ℝ) < (N + 1 : ℕ) := by positivity
  set n := ((N + 1 : ℕ) : ℝ) with hn
  have nR : n ≤ upTo J M := Nat.cast_le.2 h1
  set R := (upTo J M : ℝ) with hR
  have R0 : 0 < R := by linarith
  have q0 : 0 < √n := Real.sqrt_pos.2 n0
  have Q0 : 0 < √R := Real.sqrt_pos.2 R0
  have m1 : φ (D.Y / √R) ≤ (1 + θ) * φ (D.Y / √n) + √C' / D.Y := by
    have h3 := hl.mist_mild h₀ (b := D.Y / √R) (b' := D.Y / √n) (by positivity) (by gcongr)
    have e1 : D.Y / √n / (D.Y / √R) = √R / √n := by field_simp
    rw [e1] at h3
    have h4 : √R / √n ≤ (1 + θ) + √C' / √n := by
      rw [div_le_iff₀ q0, add_mul, div_mul_cancel₀ _ q0.ne']
      refine (Real.sqrt_le_sqrt h2).trans ((root_add (by positivity) C'0).trans (add_le_add ?_ le_rfl))
      rw [Real.sqrt_mul (by positivity)]
      refine mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _)
      rw [Real.sqrt_le_left (by positivity)]; nlinarith
    have h5 := mul_le_mul_of_nonneg_right h4 (φ0 (D.Y / √n))
    have h6 := mul_le_mul_of_nonneg_left (hl.mist_le h₀ (by positivity : 0 < D.Y / √n)) (by positivity : 0 ≤ √C' / √n)
    have e2 : √C' / √n * (1 / (D.Y / √n)) = √C' / D.Y := by field_simp
    rw [e2] at h6
    refine h3.trans (h5.trans ?_); rw [add_mul]; linarith
  have h3 := (sums M M0).trans (add_le_add (mul_le_mul_of_nonneg_left m1 A0) le_rfl)
  have h4 := mul_le_mul_of_nonneg_left h3 (by linarith : 0 ≤ 1 + θ)
  have h5 : (1 + θ) * (A * (1 + θ)) ≤ B := by
    have := mul_le_mul_of_nonneg_right ((lone_share θ0 θ1 k0 kθ).trans (by linarith : _ ≤ 1 + ε)) (by positivity : 0 ≤ 8 * D.Y ^ 2)
    rw [hA, hB]; rw [← hF] at this; linarith
  have h6 := mul_le_mul_of_nonneg_right h5 (φ0 (D.Y / √n))
  linarith
end Lone

section Lone
universe v v'
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {V : Matrix s s ℝ} {ρ : ℝ} {J : ℕ → ℕ} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ} {p : k → ℝ} {t : ℕ} {β : ℝ}

/-- **The question the settled rule answers least**, among all that ask one of the missed direction. -/
noncomputable def dim (D : Slow s u k O) (t : ℕ) (p w : k → ℝ) : k → ℝ := p - (along D p w / (1 + lamp D t p w)) • (ground D t p)⁻¹ *ᵥ aside D p w

lemma dim_meas : Measurable (dim D t p) := by
  have m0 : Measurable (along D p) := meas_dot measurable_const (meas_mulVec measurable_const measurable_id)
  have m1 : Measurable (aside D p) := (meas_mulVec measurable_const measurable_id).sub (m0.smul_const _)
  have m2 : Measurable fun w => (ground D t p)⁻¹ *ᵥ aside D p w := meas_mulVec measurable_const m1
  exact ((m0.div ((meas_dot m1 m2).const_add _)).smul m2).const_sub _

lemma Lone.ground_dir (hl : Lone D p t β) : ground D t p *ᵥ p = D.E *ᵥ p := by
  rw [ground, add_mulVec, hl.kick, zero_add, vecMulVec_mulVec, op_smul_eq_smul, dotProduct_comm, hl.unit, one_smul]

/-- What `dim` asks: one of the missed direction, told by the settled rule for `dusk`; and it isn't long. -/
lemma Lone.dim_facts (hl : Lone D p t β) (w : k → ℝ) : dim D t p w ⬝ᵥ D.E *ᵥ p = 1 ∧ dim D t p w ⬝ᵥ shines D t w *ᵥ dim D t p w = dusk D t p w ∧ dim D t p w ⬝ᵥ D.E *ᵥ dim D t p w ≤ 1 + dusk D t p w / β := by
  have hG := hl.ground_pos
  have sGi : ((ground D t p)⁻¹)ᵀ = (ground D t p)⁻¹ := by rw [transpose_nonsing_inv, ground_symm]
  have l0 := hl.lamp_nn w
  have hβ := hl.β0
  set e := (ground D t p)⁻¹ *ᵥ aside D p w with he
  set l := lamp D t p w with hld
  set θ := along D p w with hθ
  set c := θ / (1 + l) with hc
  have hp : (ground D t p)⁻¹ *ᵥ (D.E *ᵥ p) = p := by rw [← hl.ground_dir, mulVec_mulVec, nonsing_inv_mul _ hG.det_pos.ne'.isUnit, one_mulVec]
  have e1 : e ⬝ᵥ D.E *ᵥ p = 0 := by rw [he, ← move sGi, hp, hl.aside_dark]
  have e2 : aside D p w ⬝ᵥ e = l := rfl
  have e3 : e ⬝ᵥ kicks D t *ᵥ e = l := by
    have h1 := ground_form (D := D) (t := t) (p := p) e
    rw [e1, he, mulVec_mulVec, mul_nonsing_inv _ hG.det_pos.ne'.isUnit, one_mulVec, ← he, dotProduct_comm, e2] at h1; linarith
  have ks : ∀ y, p ⬝ᵥ kicks D t *ᵥ y = 0 := fun y => by rw [move (kicks_symm t), hl.kick, zero_dotProduct]
  have d1 : dim D t p w = p - c • e := rfl
  have f1 : dim D t p w ⬝ᵥ D.E *ᵥ p = 1 := by rw [d1, sub_dotProduct, smul_dotProduct, e1, hl.unit, smul_zero, sub_zero]
  have hcl : c ^ 2 * (1 + l) = dusk D t p w := by rw [dusk, ← hθ, ← hld, hc]; field_simp
  refine ⟨f1, ?_, ?_⟩
  · have h1 : dim D t p w ⬝ᵥ kicks D t *ᵥ dim D t p w = c ^ 2 * l := by
      rw [d1, mulVec_sub, hl.kick, zero_sub, sub_dotProduct, dotProduct_neg, dotProduct_neg, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct, ks, e3]; simp only [smul_eq_mul]; ring
    have h2 : D.E *ᵥ w = aside D p w + θ • D.E *ᵥ p := by rw [aside]; abel
    have h3 : dim D t p w ⬝ᵥ aside D p w = -(c * l) := by
      rw [d1, sub_dotProduct, smul_dotProduct, dotProduct_comm p, hl.aside_dark, dotProduct_comm e, e2, smul_eq_mul]; ring
    have h4 : dim D t p w ⬝ᵥ D.E *ᵥ w = c := by
      rw [h2, dotProduct_add, h3, dotProduct_smul, f1, smul_eq_mul, hc]; field_simp; ring
    rw [shines_form, h1, h4, ← hcl]; ring
  · have h1 := hl.lit e
    have e4 : p ⬝ᵥ D.E *ᵥ e = 0 := by rw [symm_form D.E_pos, e1]
    rw [e4, e3] at h1
    have h2 : dim D t p w ⬝ᵥ D.E *ᵥ dim D t p w = 1 + c ^ 2 * (e ⬝ᵥ D.E *ᵥ e) := by
      nth_rw 2 [d1]
      rw [mulVec_sub, dotProduct_sub, f1, d1, mulVec_smul, dotProduct_smul, sub_dotProduct, e4, smul_dotProduct]; simp only [smul_eq_mul]; ring
    rw [h2, ← hcl]
    have h3 : e ⬝ᵥ D.E *ᵥ e ≤ (1 + l) / β := by rw [le_div_iff₀ hβ]; linarith
    have := mul_le_mul_of_nonneg_left h3 (sq_nonneg c)
    rw [mul_div_assoc]; linarith

lemma Lone.mist_down (hl : Lone D p t β) (h : St k) {b b' : ℝ} (b0 : 0 < b) (hb : b ≤ b') : mist D t p h b' ≤ mist D t p h b := by
  refine (ENNReal.toReal_le_toReal ?_ ?_).2 (lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _)
  · exact ne_top_of_le_ne_top ENNReal.ofReal_ne_top (hl.haze_le h (by linarith))
  · exact ne_top_of_le_ne_top ENNReal.ofReal_ne_top (hl.haze_le h b0)
  · have := hl.dusk_nn w; rw [gloom, gloom]; gcongr

lemma asked_sum {Y : ℝ} (hY : 0 < Y) (N : ℕ) : ∑ i ∈ range N, ((N - 1 - i : ℕ) : ℝ) / 2 / Y ^ 2 ≤ (N : ℝ) ^ 2 / (4 * Y ^ 2) := by
  rw [sum_range_reflect (fun i => (i : ℝ) / 2 / Y ^ 2)]
  have h : ∀ n : ℕ, ∑ i ∈ range n, (i : ℝ) / 2 / Y ^ 2 ≤ (n : ℝ) ^ 2 / (4 * Y ^ 2) := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      have : (n : ℝ) ^ 2 / (4 * Y ^ 2) + (n : ℝ) / 2 / Y ^ 2 = ((n : ℝ) ^ 2 + 2 * n) / (4 * Y ^ 2) := by field_simp; ring
      have h2 : ((n : ℝ) ^ 2 + 2 * n) / (4 * Y ^ 2) ≤ ((n + 1 : ℕ) : ℝ) ^ 2 / (4 * Y ^ 2) := by gcongr; push_cast; linarith
      linarith
  exact h N

set_option maxHeartbeats 1000000 in
/-- **With one direction missed any agent on any record loses of that order too**: `Y²/2 ×` the mean of the gloom, at the light that the best strays bring. -/
theorem floor_lone (hl : Lone D p t β) {S : Matrix s s ℝ} {γ : ℝ} (hS : Stores D D.E⁻¹ S γ) {η : ℝ} (η0 : 0 < η) (η1 : η ≤ 1) (late : ∀ t' x, x ⬝ᵥ kicks D t' *ᵥ x ≤ (1 + η) * (x ⬝ᵥ kicks D t *ᵥ x)) (h₀ : St k) (x₀ : s → ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ), 0 < N →
      ENNReal.ofReal (D.Y ^ 2 / 2 * mist D t p h₀ (4 * √γ * D.Y / √N)) ≤ ENNReal.ofReal ((1 + η) ^ 2) * (∫⁻ w, bel h₀ w * lostR D nx σ N 0 x₀ w r₀) + ENNReal.ofReal C := by
  have hY := D.hY
  have γ0 := hS.pos
  have hβ := hl.β0
  obtain ⟨g, hg⟩ := D.eye.rows
  have hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := fun C => by rw [← hg, eye_E]
  obtain ⟨c, c0, hc⟩ := known_by (D := D) h₀
  set b := 1 / (3 * √γ) with hb
  have b0 : 0 < b := by positivity
  have b2 : 9 * γ * b ^ 2 = 1 := by rw [hb, div_pow, mul_pow, Real.sq_sqrt γ0.le]; field_simp; norm_num
  set Z := b ^ 2 + 2 * b * D.Y / β with hZ
  have Z0 : 0 ≤ Z := by positivity
  set fr := far D S h₀ x₀ with hfr
  set K₁ := D.Y ^ 2 / 2 * Z * c + 3 / 2 * Z * |fr| with hK₁
  have K10 : 0 ≤ K₁ := by positivity
  obtain ⟨n₀, hn₀⟩ := exists_nat_ge ((6 * γ * b * D.Y / β / η) ^ 2)
  set K₂ := D.Y ^ 2 / 2 * (√n₀ / (4 * √γ * D.Y)) with hK₂
  have K20 : 0 ≤ K₂ := by positivity
  refine ⟨2 * K₁ + K₂, by positivity, fun {L R} _ _ _ {nx b' σ} K r₀ hr N hN => ?_⟩
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have N1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have q0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 N0
  have q1 : 1 ≤ √(N : ℝ) := by rw [Real.one_le_sqrt]; exact N1
  have q2 : √(N : ℝ) * √N = N := Real.mul_self_sqrt N0.le
  have bb : 0 < 4 * √γ * D.Y / √N := by positivity
  rcases lt_or_ge N n₀ with hs | hs
  · -- few acts
    refine le_trans (ENNReal.ofReal_le_ofReal ?_) le_add_self
    have h1 := hl.mist_le h₀ bb
    have h2 : 1 / (4 * √γ * D.Y / √(N : ℝ)) ≤ √n₀ / (4 * √γ * D.Y) := by
      rw [one_div_div]; gcongr
    have := mul_le_mul_of_nonneg_left (h1.trans h2) (by positivity : 0 ≤ D.Y ^ 2 / 2)
    linarith
  set d : (k → ℝ) → ℝ := fun w => 3 / 2 * (1 + η) * N * dusk D t p w with hd
  set Q : (k → ℝ) → ℝ := fun w => 2 * D.Y ^ 2 / (d w + 2 * D.Y * √N / b) with hQ
  have d0 : ∀ w, 0 ≤ d w := fun w => by have := hl.dusk_nn w; rw [hd]; positivity
  have Dn : ∀ w, 0 < d w + 2 * D.Y * √N / b := fun w => by have := d0 w; positivity
  have Q0 : ∀ w, 0 < Q w := fun w => div_pos (by positivity) (Dn w)
  have mQ : Measurable Q := (((dusk_meas D t p).const_mul _).add_const _).const_div _
  have Q1 : ∀ w, Q w ≤ b * D.Y / √N := fun w => by
    calc Q w ≤ 2 * D.Y ^ 2 / (2 * D.Y * √N / b) := by rw [hQ]; simp only; gcongr; linarith [d0 w]
      _ = _ := by field_simp
  have Q2 : ∀ w, Q w * dusk D t p w ≤ 2 * D.Y ^ 2 / N := fun w => by
    have h1 := hl.dusk_nn w
    rw [hQ]; simp only
    rw [div_mul_eq_mul_div, div_le_div_iff₀ (Dn w) N0]
    have h2 : dusk D t p w * N ≤ d w + 2 * D.Y * √N / b := by
      have h3 : 0 ≤ 2 * D.Y * √N / b := by positivity
      have h4 : 0 ≤ (1 / 2 + 3 / 2 * η) * (N * dusk D t p w) := by positivity
      rw [hd]; simp only; linarith
    have := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 2 * D.Y ^ 2); linarith
  set B := D.Y ^ 2 / N * (b ^ 2 + 2 * b * D.Y / β / √N) with hB
  have B0 : 0 ≤ B := by positivity
  have BZ : B ≤ D.Y ^ 2 / N * Z := by
    rw [hB, hZ]
    have : 2 * b * D.Y / β / √(N : ℝ) ≤ 2 * b * D.Y / β := div_le_self (by positivity) q1
    gcongr
  have Q3 : ∀ w, Q w ^ 2 * (1 + dusk D t p w / β) ≤ B := fun w => by
    have h1 := pow_le_pow_left₀ (Q0 w).le (Q1 w) 2
    have h2 := mul_le_mul (Q1 w) (Q2 w) (mul_nonneg (Q0 w).le (hl.dusk_nn w)) (by positivity)
    have h3 := div_le_div_of_nonneg_right h2 hβ.le
    have e1 : Q w ^ 2 * (1 + dusk D t p w / β) = Q w ^ 2 + Q w * (Q w * dusk D t p w) / β := by field_simp
    have e2 : B = (b * D.Y / √N) ^ 2 + b * D.Y / √N * (2 * D.Y ^ 2 / N) / β := by
      rw [hB, div_pow (b * D.Y), Real.sq_sqrt N0.le, mul_pow]; clear_value b; field_simp
    rw [e1, e2]; exact add_le_add h1 h3
  set v : k → (k → ℝ) → k → ℝ := fun i w => (Q w * (g i ⬝ᵥ p)) • dim D t p w with hv
  have mv : ∀ i, Measurable (v i) := fun i => (mQ.mul_const _).smul dim_meas
  have gp : ∑ i, (g i ⬝ᵥ p) ^ 2 = 1 := by rw [← hl.unit, ← row_form hg]; exact sum_congr rfl fun i _ => by rw [dotProduct_comm]
  have forms : ∀ (M : Matrix k k ℝ) w, ∑ i, v i w ⬝ᵥ M *ᵥ v i w = Q w ^ 2 * (dim D t p w ⬝ᵥ M *ᵥ dim D t p w) := fun M w => by
    have : ∀ i, v i w ⬝ᵥ M *ᵥ v i w = (g i ⬝ᵥ p) ^ 2 * (Q w ^ 2 * (dim D t p w ⬝ᵥ M *ᵥ dim D t p w)) := fun i => by
      rw [hv]; simp only; rw [mulVec_smul, dotProduct_smul, smul_dotProduct]; simp only [smul_eq_mul]; ring
    rw [sum_congr rfl fun i _ => this i, ← sum_mul, gp, one_mul]
  have gv : ∀ w, ∑ i, g i ⬝ᵥ v i w = Q w := fun w => by
    have h1 : ∑ i, (g i ⬝ᵥ p) * (g i ⬝ᵥ dim D t p w) = 1 := by
      obtain ⟨R, _, hR⟩ := Belief.exists_factor D.E_pos
      have q1 : ∀ y, ∑ i, (g i ⬝ᵥ y) ^ 2 = y ⬝ᵥ D.E *ᵥ y := fun y => by rw [← row_form hg]; exact sum_congr rfl fun i _ => by rw [dotProduct_comm]
      have h2 := q1 (p + dim D t p w)
      have h3 := q1 p
      have h4 := q1 (dim D t p w)
      have h5 : (p + dim D t p w) ⬝ᵥ D.E *ᵥ (p + dim D t p w) = p ⬝ᵥ D.E *ᵥ p + 2 * (dim D t p w ⬝ᵥ D.E *ᵥ p) + dim D t p w ⬝ᵥ D.E *ᵥ dim D t p w := by
        rw [mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, symm_form D.E_pos (dim D t p w) p]; ring
      rw [h5, (hl.dim_facts w).1, ← h3, ← h4] at h2
      simp only [dotProduct_add, add_sq, sum_add_distrib] at h2
      have h6 : ∑ i, 2 * (g i ⬝ᵥ p) * (g i ⬝ᵥ dim D t p w) = 2 * ∑ i, (g i ⬝ᵥ p) * (g i ⬝ᵥ dim D t p w) := by rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
      rw [h6] at h2; linarith
    have h2 : ∀ i, g i ⬝ᵥ v i w = Q w * ((g i ⬝ᵥ p) * (g i ⬝ᵥ dim D t p w)) := fun i => by rw [hv]; simp only; rw [dotProduct_smul, smul_eq_mul]; ring
    rw [sum_congr rfl fun i _ => h2 i, ← mul_sum, h1, mul_one]
  have hBB : ∀ w y, ∑ i, (v i w ⬝ᵥ y) ^ 2 ≤ B * (y ⬝ᵥ D.E⁻¹ *ᵥ y) := fun w y => by
    have h1 : ∀ i, (v i w ⬝ᵥ y) ^ 2 = (g i ⬝ᵥ p) ^ 2 * (Q w ^ 2 * (dim D t p w ⬝ᵥ y) ^ 2) := fun i => by rw [hv]; simp only; rw [smul_dotProduct, smul_eq_mul]; ring
    rw [sum_congr rfl fun i _ => h1 i, ← sum_mul, gp, one_mul]
    have h2 := form_sq_le D.E_pos (dim D t p w) (D.E⁻¹ *ᵥ y)
    have h3 : D.E *ᵥ (D.E⁻¹ *ᵥ y) = y := by rw [mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec]
    rw [h3, dotProduct_comm (D.E⁻¹ *ᵥ y)] at h2
    have y0 := form_nonneg D.E_pos.inv y
    have h4 := h2.trans (mul_le_mul_of_nonneg_right (hl.dim_facts w).2.2 y0)
    have h5 := mul_le_mul_of_nonneg_left h4 (sq_nonneg (Q w))
    have h6 := mul_le_mul_of_nonneg_right (Q3 w) y0
    linarith
  set q : ℕ → ℝ := fun i => if i < N then 1 else 0 with hq
  have qn : ∀ i, 0 ≤ q i := fun i => by rw [hq]; simp only; split_ifs <;> norm_num
  set C := (N : ℝ) / (2 * D.Y ^ 2) with hC
  have C0 : 0 ≤ C := by positivity
  have sq1 : ∀ i n, ∑ j ∈ range n, q (i + j) ^ 2 ≤ n := fun i n => by
    calc _ ≤ ∑ j ∈ range n, (1 : ℝ) := sum_le_sum fun j _ => by rw [hq]; simp only; split_ifs <;> norm_num
      _ = _ := by simp
  have sq2 : ∀ i n, ∑ j ∈ range n, q (i + j) ^ 2 ≤ N := fun i n => by
    calc ∑ j ∈ range n, q (i + j) ^ 2 = ∑ j ∈ (range n).filter (fun j => i + j < N), (1 : ℝ) := by rw [sum_filter]; exact sum_congr rfl fun j _ => by rw [hq]; simp only; split_ifs <;> norm_num
      _ ≤ ∑ j ∈ range N, (1 : ℝ) := sum_le_sum_of_subset_of_nonneg (fun j hj => by simp only [mem_filter, mem_range] at hj ⊢; omega) fun _ _ _ => zero_le_one
      _ = _ := by simp
  have hCq : ∀ i n, asked D q n (i + 1) ≤ C := fun i n => by
    rw [asked, hC, ← div_div]; have := sq2 (i + 1) n; gcongr
  have key := floor_kicked K hS hg mv B0 hBB (by norm_num : (0 : ℝ) < 1 / 2) qn C0 hCq N 0 r₀ x₀ 0
  rw [hr] at key
  set Lo := ∫⁻ w, bel h₀ w * lostR D nx σ N 0 x₀ w r₀ with hLo
  simp only [gv, zero_add, sub_zero, forms] at key
  rw [far_mean hS.psd] at key
  have sN : ∑ i ∈ range N, q i = N := by
    rw [sum_congr rfl fun i hi => (by rw [hq]; simp only; rw [ite_eq_left (mem_range.1 hi)] : q i = 1)]; simp
  rw [sN] at key
  set I := ∫⁻ w, bel h₀ w * ENNReal.ofReal (Q w) with hI
  have fI : I ≠ ⊤ := by
    refine ne_top_of_le_ne_top (b := ENNReal.ofReal (b * D.Y / √N)) ENNReal.ofReal_ne_top ?_
    calc _ ≤ ∫⁻ w, bel h₀ w * ENNReal.ofReal (b * D.Y / √N) := lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (Q1 w)) _
      _ = _ := by rw [lintegral_mul_const _ (bel_meas h₀), bel_one, one_mul]
  -- the belief at the start
  have knw : ENNReal.ofReal ((∑ i ∈ range N, q i ^ 2) / 2) * (∫⁻ w, bel h₀ w * ENNReal.ofReal (Q w ^ 2 * (dim D t p w ⬝ᵥ (spr h₀)⁻¹ *ᵥ dim D t p w))) ≤ ENNReal.ofReal (D.Y ^ 2 / 2 * Z * c) := by
    have h1 : ∀ w, Q w ^ 2 * (dim D t p w ⬝ᵥ (spr h₀)⁻¹ *ᵥ dim D t p w) ≤ D.Y ^ 2 / N * Z * c := fun w => by
      have h2 := (hc (dim D t p w)).trans (mul_le_mul_of_nonneg_left (hl.dim_facts w).2.2 c0.le)
      have h3 := mul_le_mul_of_nonneg_left h2 (sq_nonneg (Q w))
      have h4 := mul_le_mul_of_nonneg_right ((Q3 w).trans BZ) c0.le
      linarith
    have h2 : (∑ i ∈ range N, q i ^ 2) / 2 ≤ N / 2 := by have := sq2 0 N; simp only [zero_add] at this; linarith
    calc _ ≤ ENNReal.ofReal (N / 2) * ∫⁻ w, bel h₀ w * ENNReal.ofReal (D.Y ^ 2 / N * Z * c) := mul_le_mul' (ENNReal.ofReal_le_ofReal h2) (lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (h1 w)) _)
      _ = _ := by rw [lintegral_mul_const _ (bel_meas h₀), bel_one, one_mul, ← ENNReal.ofReal_mul (by positivity)]; congr 1; field_simp
  have fa : ENNReal.ofReal (C * ((1 + 1 / (1 / 2)) * B)) * ENNReal.ofReal fr ≤ ENNReal.ofReal (3 / 2 * Z * |fr|) := by
    rw [ENNReal.ofReal_mul (p := 3 / 2 * Z) (by positivity)]
    refine mul_le_mul' (ENNReal.ofReal_le_ofReal ?_) (ENNReal.ofReal_le_ofReal (le_abs_self _))
    calc C * ((1 + 1 / (1 / 2)) * B) ≤ C * ((1 + 1 / (1 / 2)) * (D.Y ^ 2 / N * Z)) := by gcongr
      _ = _ := by rw [hC]; clear_value Z; field_simp; norm_num; ring
  have co : 1 + C * ((1 + 1 / (1 / 2)) * B * (2 * γ)) ≤ 4 / 3 * (1 + η) := by
    have e1 : C * ((1 + 1 / (1 / 2)) * B * (2 * γ)) = 3 * γ * b ^ 2 + 6 * γ * b * D.Y / β / √N := by rw [hC, hB]; field_simp; ring
    have e2 : 6 * γ * b * D.Y / β / √N ≤ η := by
      rw [div_le_iff₀ q0]
      have h1 : 6 * γ * b * D.Y / β / η ≤ √N := Real.le_sqrt_of_sq_le (hn₀.trans (by exact_mod_cast hs))
      rw [div_le_iff₀ η0] at h1; linarith
    rw [e1]; linarith
  have str : ENNReal.ofReal (1 + 1 / 2) * (∫⁻ w, bel h₀ w * ENNReal.ofReal (strolls D (asked D q) (shown D v w) N 0 0)) ≤ ENNReal.ofReal (N / 2) * I := by
    have mS : ∀ w, strolls D (asked D q) (shown D v w) N 0 0 ≤ N / 3 * Q w := fun w => by
      have h1 := strolls_rest (D := D) (t := t) (q := q) (v := v) w late η0.le N
      rw [forms, (hl.dim_facts w).2.1] at h1
      have h2 : ∑ i ∈ range N, asked D q (N - 1 - i) (i + 1) ≤ (N : ℝ) ^ 2 / (4 * D.Y ^ 2) := by
        refine (sum_le_sum fun i _ => ?_).trans (asked_sum hY N)
        rw [asked]; have := sq1 (i + 1) (N - 1 - i); gcongr
      have d1 := hl.dusk_nn w
      have h3 := mul_le_mul_of_nonneg_right h2 (by positivity : 0 ≤ (1 + η) * (Q w ^ 2 * dusk D t p w))
      refine h1.trans (h3.trans ?_)
      -- `d Q ≤ 2 Y²`
      have h4 : d w * Q w ≤ 2 * D.Y ^ 2 := by
        rw [hQ]; simp only; rw [mul_div_assoc', div_le_iff₀ (Dn w)]
        have : 0 ≤ 2 * D.Y * √N / b := by positivity
        have := mul_nonneg (by positivity : 0 ≤ 2 * D.Y ^ 2) this
        linarith
      have h5 : (N : ℝ) ^ 2 / (4 * D.Y ^ 2) * ((1 + η) * (Q w ^ 2 * dusk D t p w)) = N / 3 * Q w * (d w * Q w / (2 * D.Y ^ 2)) := by rw [hd]; field_simp; ring
      rw [h5]
      exact mul_le_of_le_one_right (by have := Q0 w; positivity) ((div_le_one (by positivity)).2 h4)
    calc _ ≤ ENNReal.ofReal (1 + 1 / 2) * ∫⁻ w, bel h₀ w * (ENNReal.ofReal (N / 3) * ENNReal.ofReal (Q w)) := mul_le_mul_right (lintegral_mono fun w => mul_le_mul_right (by rw [← ENNReal.ofReal_mul (by positivity)]; exact ENNReal.ofReal_le_ofReal (mS w)) _) _
      _ = _ := by rw [← bel_mul h₀ _ mQ.ennreal_ofReal, ← mul_assoc, ← ENNReal.ofReal_mul (by norm_num)]; congr 2; ring
  have k2 := key.trans (add_le_add (add_le_add (mul_le_mul_left (ENNReal.ofReal_le_ofReal co) _) knw) (add_le_add fa str))
  have fI2 : ENNReal.ofReal (N / 2) * I ≠ ⊤ := ENNReal.mul_ne_top ENNReal.ofReal_ne_top fI
  have k3 : ENNReal.ofReal (N / 2) * I ≤ ENNReal.ofReal (4 / 3 * (1 + η)) * Lo + ENNReal.ofReal K₁ := by
    refine (ENNReal.add_le_add_iff_right fI2).1 ?_
    have e1 : ENNReal.ofReal (N / 2) * I + ENNReal.ofReal (N / 2) * I = ENNReal.ofReal N * I := by rw [← add_mul, ← ENNReal.ofReal_add (by positivity) (by positivity), add_halves]
    rw [e1, hK₁, ENNReal.ofReal_add (p := D.Y ^ 2 / 2 * Z * c) (q := 3 / 2 * Z * |fr|) (by positivity) (by positivity)]
    refine k2.trans (le_of_eq ?_); ring
  -- read off
  set b₁ := 4 * √γ * D.Y / √N / (1 + η) with hb₁
  have b10 : 0 < b₁ := by positivity
  have e1 : ∀ w, N / 2 * Q w = D.Y ^ 2 / (3 / 2 * (1 + η)) * gloom D t p b₁ w := fun w => by
    have h1 := hl.dusk_nn w
    have h2 : d w + 2 * D.Y * √N / b = 3 / 2 * (1 + η) * N * (dusk D t p w + b₁) := by
      have h3 : 2 * D.Y * √N / b = 3 / 2 * (1 + η) * N * b₁ := by rw [hb₁, hb]; field_simp; norm_num; linarith [q2]
      rw [hd]; simp only; rw [h3]; ring
    have h4 : 0 < dusk D t p w + b₁ := by linarith
    rw [hQ, gloom]; simp only; rw [h2]; field_simp
  have e2 : ENNReal.ofReal (N / 2) * I = ENNReal.ofReal (D.Y ^ 2 / (3 / 2 * (1 + η)) * mist D t p h₀ b₁) := by
    rw [ENNReal.ofReal_mul (by positivity), ← hl.mist_eq h₀ b10, haze, hI, bel_mul h₀ _ mQ.ennreal_ofReal, bel_mul h₀ _ (gloom_meas _).ennreal_ofReal]
    refine lintegral_congr fun w => ?_
    rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), e1]
  rw [e2] at k3
  have k4 := mul_le_mul_right k3 (ENNReal.ofReal (3 / 4 * (1 + η)))
  rw [← ENNReal.ofReal_mul (by positivity), mul_add (ENNReal.ofReal _), ← mul_assoc (ENNReal.ofReal _), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)] at k4
  have e3 : 3 / 4 * (1 + η) * (D.Y ^ 2 / (3 / 2 * (1 + η)) * mist D t p h₀ b₁) = D.Y ^ 2 / 2 * mist D t p h₀ b₁ := by field_simp; ring
  have e4 : 3 / 4 * (1 + η) * (4 / 3 * (1 + η)) = (1 + η) ^ 2 := by ring
  rw [e3, e4] at k4
  have md := hl.mist_down h₀ b10 (div_le_self bb.le (by linarith) : b₁ ≤ 4 * √γ * D.Y / √N)
  have m0 := mist_nn (D := D) (t := t) (p := p) h₀ (4 * √γ * D.Y / √N)
  refine (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left md (by positivity))).trans (k4.trans (add_le_add le_rfl (ENNReal.ofReal_le_ofReal ?_)))
  have := mul_le_mul_of_nonneg_right (by linarith : 3 / 4 * (1 + η) ≤ 2) K10
  linarith

/-- One more act adds no more than a fixed amount to the mean of the gloom. -/
lemma Lone.mist_step (hl : Lone D p t β) (h : St k) {c : ℝ} (c0 : 0 < c) {n : ℕ} (hn : 0 < n) : mist D t p h (c / √(n + 1 : ℕ)) ≤ mist D t p h (c / √n) + 1 / c := by
  have n0 : (0 : ℝ) < n := by exact_mod_cast hn
  have q0 : 0 < √(n : ℝ) := Real.sqrt_pos.2 n0
  have n1 : ((n : ℝ)) ≤ ((n + 1 : ℕ) : ℝ) := by push_cast; linarith
  have q1 : √(n : ℝ) ≤ √((n + 1 : ℕ) : ℝ) := Real.sqrt_le_sqrt n1
  have q2 : √((n + 1 : ℕ) : ℝ) ≤ √n + 1 := by
    rw [Real.sqrt_le_left (by positivity)]; push_cast; have := Real.sq_sqrt n0.le; nlinarith
  have q3 : 0 < √((n + 1 : ℕ) : ℝ) := by linarith
  have h1 := hl.mist_mild h (div_pos c0 q3) (div_le_div_of_nonneg_left c0.le q0 q1)
  have h2 := hl.mist_le h (div_pos c0 q0)
  have e : c / √(n : ℝ) / (c / √((n + 1 : ℕ) : ℝ)) = 1 + (√((n + 1 : ℕ) : ℝ) - √n) / √n := by field_simp; ring
  have h3 : (√((n + 1 : ℕ) : ℝ) - √n) / √n * mist D t p h (c / √n) ≤ 1 / √n * (1 / (c / √n)) := by
    have := mist_nn (D := D) (t := t) (p := p) h (c / √n)
    gcongr; linarith
  have e2 : 1 / √(n : ℝ) * (1 / (c / √n)) = 1 / c := by field_simp
  rw [e, add_mul, one_mul] at h1; linarith

/-- **One direction missed: the line by stretches loses at most `(1 + ε) 32 g^(1/4)` times any agent's loss on any record**, and a number `N` isn't in. -/
theorem near_lone [Nonempty k] (H : Calms D V ρ) (hJ : Slowly J) (hp : Picks D J pick) {P : Matrix k k ℝ} (hP : Missed D P 1) {S : Matrix s s ℝ} {γ : ℝ} (hS : Stores D D.E⁻¹ S γ) {t0 : ℕ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x)
    {ε : ℝ} (e0 : 0 < ε) (h₀ : St k) (q₀ : k → ℝ) (l₀ : ℕ → u → ℝ) (x₀ : s → ℝ) : ∃ (a : ℕ → ℝ) (c₁ C : ℝ), 0 ≤ c₁ ∧ 0 ≤ C ∧ (∀ N, ∫⁻ w, bel h₀ w * lostR D (lineNext D J pick) (lineAct D pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤ ENNReal.ofReal (a N)) ∧ (∀ N, a (N + 1) ≤ a N + c₁) ∧
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ),
        ENNReal.ofReal (a N) ≤ ENNReal.ofReal ((1 + ε) * (32 * √√γ)) * (∫⁻ w, bel h₀ w * lostR D nx σ N 0 x₀ w r₀) + ENNReal.ofReal C := by
  have hY := D.hY
  have γ0 := hS.pos
  set θ := min ε 1 / 16 with hθ
  have θ0 : 0 < θ := by positivity
  have θ1 : θ ≤ 1 / 16 := by rw [hθ]; have := min_le_right ε 1; linarith
  have θε : θ ≤ ε / 16 := by rw [hθ]; have := min_le_left ε 1; linarith
  obtain ⟨p, rfl, p1⟩ := lone_of hP
  obtain ⟨t, lit1, late⟩ := kicks_late H hP hβ lit θ0
  have hl := Lone.of hP rfl p1 hβ lit1
  obtain ⟨C₁, C10, up⟩ := line_lone H hJ hp hP hl θ0 h₀ q₀ l₀ x₀
  obtain ⟨C₂, C20, sc⟩ := hl.mist_scale h₀ θ0
  obtain ⟨C₃, C30, lo⟩ := floor_lone.{v, v'} hl hS θ0 (by linarith) late h₀ x₀
  set A := (1 + θ) * (8 * D.Y ^ 2) with hA
  have A0 : 0 < A := by positivity
  set r := 2 * √√γ with hr
  have r0 : 0 < r := by positivity
  have r2 : r ^ 2 = 4 * √γ := by rw [hr, mul_pow, Real.sq_sqrt (Real.sqrt_nonneg _)]; norm_num
  have c0 : 0 < 4 * √γ * D.Y := by positivity
  set F := 16 * (1 + θ) ^ 2 * r with hF
  have F0 : 0 < F := by positivity
  set a : ℕ → ℝ := fun N => A * mist D t p h₀ (D.Y / √(N + 1 : ℕ)) + C₁ with ha
  have a0 : ∀ N, 0 ≤ a N := fun N => by have := mist_nn (D := D) (t := t) (p := p) h₀ (D.Y / √(N + 1 : ℕ)); positivity
  set C := a 0 + (A * ((1 + θ) * r * (1 / (4 * √γ * D.Y)) + C₂ * (1 + r ^ 2)) + C₁ + F * C₃) with hC
  have C0 : 0 ≤ C := by have := a0 0; positivity
  refine ⟨a, A * (1 / D.Y), C, by positivity, C0, up, fun N => ?_, fun {L R} _ _ _ {nx b' σ} K r₀ hr' N => ?_⟩
  · have := mul_le_mul_of_nonneg_left (hl.mist_step h₀ hY (Nat.succ_pos N)) A0.le
    rw [ha]; simp only; linarith
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · refine le_trans (ENNReal.ofReal_le_ofReal ?_) le_add_self
    have : 0 ≤ A * ((1 + θ) * r * (1 / (4 * √γ * D.Y)) + C₂ * (1 + r ^ 2)) + C₁ + F * C₃ := by positivity
    linarith
  set M := mist D t p h₀ (4 * √γ * D.Y / √N) with hM
  have M0 : 0 ≤ M := mist_nn _ _
  have N0 : (0 : ℝ) < ((N + 1 : ℕ) : ℝ) := by positivity
  have h1 : a N ≤ F * (D.Y ^ 2 / 2 * M) + (A * ((1 + θ) * r * (1 / (4 * √γ * D.Y)) + C₂ * (1 + r ^ 2)) + C₁) := by
    have h2 := sc r (D.Y / √(N + 1 : ℕ)) r0 (by positivity)
    have e1 : D.Y / √(N + 1 : ℕ) * r ^ 2 = 4 * √γ * D.Y / √(N + 1 : ℕ) := by rw [r2]; ring
    rw [e1] at h2
    have h3 := mul_le_mul_of_nonneg_left (hl.mist_step h₀ c0 hN) (by positivity : 0 ≤ (1 + θ) * r)
    have h4 := mul_le_mul_of_nonneg_left (h2.trans (add_le_add h3 le_rfl)) A0.le
    have e2 : F * (D.Y ^ 2 / 2 * M) = A * ((1 + θ) * r * M) := by rw [hF, hA]; ring
    rw [e2]; simp only [ha]; linarith
  have h5 := mul_le_mul_right (lo K r₀ hr' N hN) (ENNReal.ofReal F)
  rw [← ENNReal.ofReal_mul F0.le, mul_add, ← mul_assoc (ENNReal.ofReal F), ← ENNReal.ofReal_mul F0.le, ← ENNReal.ofReal_mul F0.le] at h5
  have h6 : F * (1 + θ) ^ 2 ≤ (1 + ε) * (32 * √√γ) := by
    have e1 : F * (1 + θ) ^ 2 = (1 + θ) ^ 4 * (32 * √√γ) := by rw [hF, hr]; ring
    have h7 : (1 + θ) ^ 4 ≤ 1 + 15 * θ := by
      have h8 : θ ^ 2 ≤ θ := by nlinarith
      have h9 : θ ^ 3 ≤ θ := by nlinarith [mul_le_mul_of_nonneg_left h8 θ0.le]
      have h10 : θ ^ 4 ≤ θ := by nlinarith [mul_le_mul_of_nonneg_left h9 θ0.le]
      nlinarith
    rw [e1]; gcongr; linarith
  refine (ENNReal.ofReal_le_ofReal h1).trans ?_
  rw [ENNReal.ofReal_add (by positivity) (by positivity)]
  refine (add_le_add h5 le_rfl).trans ?_
  rw [add_assoc, ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine add_le_add (mul_le_mul_left (ENNReal.ofReal_le_ofReal h6) _) (ENNReal.ofReal_le_ofReal ?_)
  have := a0 0; linarith
end Lone

/-! ### All bodies, in real pay -/

/-- The factor shown, by how many paid directions no kick ever reaches and the price of telling. -/
noncomputable def factor (m : ℕ) (g : ℝ) : ℝ := if m = 0 then 1 else if m = 1 then 32 * √√g else 4 * √g * m / (m - 1)

section Every
open scoped Kronecker
universe v v'

/-- `near_every` where one knows which directions the kicks miss. -/
theorem near_body {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Nonempty k] [Fintype O] [Nonempty O] {D : Slow s u k O} {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ} {top cap : (k → ℝ) → ℝ}
    (H : Roofed D P Z W η b top cap) (mt : Modest top) (mc : Modest cap) {m : ℕ} {M : Matrix k k ℝ} (hM : Missed D M m) {t0 : ℕ} {β : ℝ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ M *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x) :
    ∀ {J : ℕ → ℕ} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ} (_ : Slowly J) (_ : Picks D J pick) {S : Matrix s s ℝ} {g : ℝ} (_ : Stores D D.E⁻¹ S g) {ε : ℝ} (_ : 0 < ε) (h₀ : St k) (q₀ : k → ℝ) (l₀ : ℕ → u → ℝ) (x₀ : s → ℝ), ∃ C : ℝ, 0 ≤ C ∧
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ) (X : ℝ≥0∞),
      ∫⁻ w, bel h₀ w * below D P top nx σ N 0 x₀ w r₀ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + X →
      ∫⁻ w, bel h₀ w * below D P top (lineNext D J pick) (lineAct D pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + ENNReal.ofReal ((1 + ε) * factor m g) * X + ENNReal.ofReal C := by
  have CA := calms_charged H.settled H.charged
  intro J pick hJ hp S g hS ε hε h₀ q₀ l₀ x₀
  have g0 := hS.pos
  set θ := min ε 1 / 3 with hθ
  have θ0 : 0 < θ := by positivity
  have θ1 : θ ≤ 1 / 3 := by rw [hθ]; have := min_le_right ε 1; linarith
  have θε : θ ≤ ε / 3 := by rw [hθ]; have := min_le_left ε 1; linarith
  have θ2 : (1 + θ) * (1 + θ) ≤ 1 + ε := by nlinarith
  have f0 : 0 ≤ factor m g := by
    unfold factor; split_ifs with a b
    · norm_num
    · positivity
    · have : (2 : ℝ) ≤ m := by exact_mod_cast (by omega : 2 ≤ m)
      have : (0 : ℝ) < m - 1 := by linarith
      positivity
  have loss : ∃ (a : ℕ → ℝ) (c₁ C : ℝ), 0 ≤ c₁ ∧ 0 ≤ C ∧ (∀ N, ∫⁻ w, bel h₀ w * lostR D (lineNext D J pick) (lineAct D pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤ ENNReal.ofReal (a N)) ∧ (∀ N, a (N + 1) ≤ a N + c₁) ∧
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ),
        ENNReal.ofReal (a N) ≤ ENNReal.ofReal ((1 + θ) * factor m g) * (∫⁻ w, bel h₀ w * lostR D nx σ N 0 x₀ w r₀) + ENNReal.ofReal C := by
    unfold factor; split_ifs with m0 m1
    · subst m0; rw [mul_one]
      exact near_none CA hJ hp (by simpa using hM) hS hβ lit θ0 h₀ q₀ l₀ x₀
    · subst m1
      exact near_lone CA hJ hp (by simpa using hM) hS hβ lit θ0 h₀ q₀ l₀ x₀
    · exact near_two CA hJ hp (by exact_mod_cast (by omega : 1 < m)) hM (hS.some hM) hβ lit θ0 h₀ q₀ l₀ x₀
  obtain ⟨a, c₁, C, c10, C0, up, slow, lo⟩ := loss
  have c0 : 0 ≤ (1 + θ) * factor m g := mul_nonneg (by linarith) f0
  obtain ⟨C', C'0, h⟩ := to_pay.{v, v'} H mt mc (b₁ := Prod.fst) (nx₁ := lineNext D J pick) (σ₁ := lineAct D pick) (h₀, q₀, l₀, 0, 0, x₀) (h₀ := h₀) rfl x₀ (a := a) (c := (1 + θ) * factor m g) (c₁ := c₁) (C := C) c0 c10 C0 up slow lo θ0
  refine ⟨C', C'0, fun {L R} _ _ _ {nx b' σ} K r₀ hr N X hX => (h K r₀ hr N X hX).trans ?_⟩
  refine add_le_add (add_le_add le_rfl (mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _)) le_rfl
  rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right θ2 f0

/-- **One agent for every body that is settled and charges each place, in real pay.** It is told the moves, `Y` and the law of the kicks, and picks its acts by stretches, each as good as the least of its own score but for `1 / (T + 1)²`. `m` is how many paid directions no kick ever reaches, `g` any price at which there is a store. It falls short of the settled rule told `v` by at most `(1 + ε) factor m g` times what any agent does on any record, and a number `N` isn't in. -/
theorem near_every {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Nonempty k] [Fintype O] [Nonempty O] {D : Slow s u k O} {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ} {top cap : (k → ℝ) → ℝ}
    (H : Roofed D P Z W η b top cap) (mt : Modest top) (mc : Modest cap) : ∃ m : ℕ, m ≤ Fintype.card k ∧ (∃ M t0 β, Missed D M m ∧ 0 < β ∧ ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ M *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ kicks D t0 *ᵥ x) ∧
    ∀ {J : ℕ → ℕ} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ} (_ : Slowly J) (_ : Picks D J pick) {S : Matrix s s ℝ} {g : ℝ} (_ : Stores D D.E⁻¹ S g) {ε : ℝ} (_ : 0 < ε) (h₀ : St k) (q₀ : k → ℝ) (l₀ : ℕ → u → ℝ) (x₀ : s → ℝ), ∃ C : ℝ, 0 ≤ C ∧
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ) (X : ℝ≥0∞),
      ∫⁻ w, bel h₀ w * below D P top nx σ N 0 x₀ w r₀ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + X →
      ∫⁻ w, bel h₀ w * below D P top (lineNext D J pick) (lineAct D pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + ENNReal.ofReal ((1 + ε) * factor m g) * X + ENNReal.ofReal C := by
  obtain ⟨m, M, t0, β, hm, hM, hβ, lit⟩ := missed_kicks D
  exact ⟨m, hm, ⟨M, t0, β, hM, hβ, lit⟩, near_body.{v, v'} H mt mc hM hβ lit⟩

/-- **Where kicks reach each paid direction, at once or later, the line by stretches is the best there is but for any share**, `ε`, and a number `N` isn't in. -/
theorem near_reached {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Nonempty k] [Fintype O] [Nonempty O] {D : Slow s u k O} {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ} {top cap : (k → ℝ) → ℝ}
    (H : Roofed D P Z W η b top cap) (mt : Modest top) (mc : Modest cap) {t0 : ℕ} {β : ℝ} (hβ : 0 < β) (lit : ∀ x, β * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ kicks D t0 *ᵥ x) :
    ∀ {J : ℕ → ℕ} {pick : ℕ → St k → (s → ℝ) → ℕ → u → ℝ} (_ : Slowly J) (_ : Picks D J pick) {ε : ℝ} (_ : 0 < ε) (h₀ : St k) (q₀ : k → ℝ) (l₀ : ℕ → u → ℝ) (x₀ : s → ℝ), ∃ C : ℝ, 0 ≤ C ∧
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ) (X : ℝ≥0∞),
      ∫⁻ w, bel h₀ w * below D P top nx σ N 0 x₀ w r₀ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + X →
      ∫⁻ w, bel h₀ w * below D P top (lineNext D J pick) (lineAct D pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + ENNReal.ofReal (1 + ε) * X + ENNReal.ofReal C := by
  have hM : Missed D 0 ((0 : ℕ) : ℝ) := ⟨by simp, by simp, fun i o => by simp, by simp⟩
  obtain ⟨g, S, hS⟩ := stores_charged H.settled H.charged
  intro J pick hJ hp ε hε h₀ q₀ l₀ x₀
  have h := near_body.{v, v'} H mt mc hM hβ (fun x => by simpa using lit x) hJ hp hS hε h₀ q₀ l₀ x₀
  simpa only [factor, ite_true, mul_one] using h

/-- **Place and speed on two lines, no kicks**: the line by stretches is within any factor above 8 of any agent, and a number, in real pay, for any chance in the pay, any prior and start. -/
theorem cart_line {O : Type*} [Fintype O] [Nonempty O] {κ : O → Fin 2 × Fin 2 → ℝ} {even : ∑ o, κ o = 0} {Y : ℝ} {hY : 0 < Y} (still : ∀ o, κ o = 0) {J : ℕ → ℕ} {pick : ℕ → St (Fin 2 × Fin 1) → (Fin 2 × Fin 2 → ℝ) → ℕ → Fin 2 × Fin 1 → ℝ} (hJ : Slowly J) (hp : Picks (cart (Fin 2) κ even Y hY) J pick)
    {ε : ℝ} (hε : 0 < ε) (h₀ : St (Fin 2 × Fin 1)) (q₀ : Fin 2 × Fin 1 → ℝ) (l₀ : ℕ → Fin 2 × Fin 1 → ℝ) (x₀ : Fin 2 × Fin 2 → ℝ) : ∃ C : ℝ, 0 ≤ C ∧
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (Fin 2 × Fin 2 → ℝ) → ℝ → R} {b' : R → St (Fin 2 × Fin 1)} {σ : ℕ → R → L → Fin 2 × Fin 1 → ℝ} (_ : Keeps (cart (Fin 2) κ even Y hY) nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ) (X : ℝ≥0∞),
      ∫⁻ w, bel h₀ w * below (cart (Fin 2) κ even Y hY) (cartP (Fin 2)) (fun w => 1 / 2 * (w ⬝ᵥ w)) nx σ N 0 x₀ w r₀ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (1 / 2 * (w ⬝ᵥ w) - gains (cart (Fin 2) κ even Y hY) (cartP (Fin 2)) (1 ⊗ₖ !![2, 3; 3, 6]) w)) + X →
      ∫⁻ w, bel h₀ w * below (cart (Fin 2) κ even Y hY) (cartP (Fin 2)) (fun w => 1 / 2 * (w ⬝ᵥ w)) (lineNext (cart (Fin 2) κ even Y hY) J pick) (lineAct (cart (Fin 2) κ even Y hY) pick) N 0 x₀ w (h₀, q₀, l₀, 0, 0, x₀) ≤
        N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (1 / 2 * (w ⬝ᵥ w) - gains (cart (Fin 2) κ even Y hY) (cartP (Fin 2)) (1 ⊗ₖ !![2, 3; 3, 6]) w)) + ENNReal.ofReal ((1 + ε) * 8) * X + ENNReal.ofReal C := by
  obtain ⟨cap, H, mc⟩ := cart_roofed (κ := κ) (even := even) (hY := hY)
  have mt : Modest fun w : Fin 2 × Fin 1 → ℝ => 1 / 2 * (w ⬝ᵥ w) := (modest_dot flat_id flat_id).mul (by norm_num)
  have h := near_body.{v, v'} H mt mc (missed_still (D := cart (Fin 2) κ even Y hY) still) one_pos (fun x => by
    rw [one_mul, mulVec_mulVec _ (cart (Fin 2) κ even Y hY).E⁻¹, nonsing_inv_mul _ (cart (Fin 2) κ even Y hY).E_unit, one_mulVec, dotProduct_comm ((cart (Fin 2) κ even Y hY).E *ᵥ x) x, sub_self]; exact kicks_nn 0 x) hJ hp cart_stores hε h₀ q₀ l₀ x₀
  have e : factor (Fintype.card (Fin 2 × Fin 1)) 1 = 8 := by simp [factor]; norm_num
  rw [e] at h; exact h
end Every

/-- There is such an agent, with stretches that no body is asked for, and in every such body a store. -/
theorem line_there {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] (D : Slow s u k O) {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ} (h : Settled P Z D) (H : Charged P Z W η b) :
    Slowly lengths ∧ (∃ pick, Picks D lengths pick) ∧ ∃ g S, Stores D D.E⁻¹ S g := ⟨slowly_some, picks_some D lengths, stores_charged h H⟩

end Stretch
end Bamdp

#print axioms Bamdp.Stretch.line_loses
#print axioms Bamdp.Stretch.line_root
#print axioms Bamdp.Stretch.floor_kicked
#print axioms Bamdp.Stretch.near_two
#print axioms Bamdp.Stretch.near_lone
#print axioms Bamdp.Stretch.near_none
#print axioms Bamdp.Stretch.to_pay
#print axioms Bamdp.Stretch.near_every
#print axioms Bamdp.Stretch.near_reached
#print axioms Bamdp.Stretch.cart_line
#print axioms Bamdp.Stretch.line_there
#print axioms Bamdp.Stretch.missed_kicks
