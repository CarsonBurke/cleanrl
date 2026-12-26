import BamdpFullBeliefAny

/-!
# Acts that cost, and acts that reach the paid place later

The agent of `BamdpFullBeliefAny` in any body with known moves: `x' = A x + B a + κ`, paid `H x' · v` less what the place and the act cost, `v` hidden. Acts may cost (`R > 0`), may reach the paid place only acts later, may be fewer than the numbers of the body. Place and speed with a push is one (`cart`). One unbroken life, pay with chance `Y`, a normal prior, the exact filter.

**In short.** Let the agent act by its own settled rule as if `v` were its mean and a stray, `a = G (m + F ε) - K x`. Beside the settled rule told `v` it loses `√N` at most in every such body, a log where kicks reach every paid place at once or later, `N^(1/4)` where they miss one direction. It isn't told `N` nor the kicks, and holds a stray for `card s + 1` acts, as many as the body has numbers and one. And where kicks never reach two directions or more, no agent does better than `√N`. So the orders of the free body are the orders here, where each place is charged for (`Charged` in `review/untilwrong/UntilWrongDelayed.lean`); delay and cost go into the constants.

**1. Why it goes through**
* `lacks_eq`: to take `q` for `v` costs `(q - v) · E (q - v) / 2` an act, wherever one is. `E v` is where the settled rule for `v` comes to rest (`rests`, `rest_paid`). So what is lost has no place in it. `one_act`: this is what the act lacks in pay and in what the next place is worth.
* `fades`, `tot_fades`: **there are weights `c`, `Σ c = 1`, with `Σ cᵢ H xᵢ = E q +` kicks to the letter over a stretch of `card s + 1` acts by one `q`**. The place it began at is gone from it, not only small. They are the coefficients of the rule's own polynomial (Cayley and Hamilton). No mean over a long stretch, no steadiness, no stretch in which the belief must keep still.
* `ends_le`: the filter knows at least as much as one who saw only that weighted sum, once, with chance `Y √(Σ c²)`. That is one act of a free body (`Slow.as`). Kicks carried over can cancel some of what the place tells act by act, but not in this sum, where they are kicks with mean nought beside `E q`.
* `can_hold`: all that is asked is that each paid place can be held by some act (`all`), and that the rule leaves no place as it is (`hold`).

**2. The upper side** (`J = r + 1` acts to a stretch)
* `loses`: at most `J` times the free body's dues over `N / J` acts, from any start, for any agent no worse than the coins by the one price (`coin`, or `best`, which is told more).
* `root`: `3 Y d √(J Σc² (N + J))`, times `2 much²`. In every body here, kicked or not.
* `log`, and `reached`: it holds just where for each `x ≠ 0` some `x · H Lⁱ κ ≠ 0`, `L = A - B K`.
* `quarter`: `N^(1/4)` where one direction is missed.

**3. The floor**
* `level_floor`, `level_root`: those of `BamdpLinearFloor` for any rule to be measured by; the proofs are the old ones.
* `late_root`: beside the best told with `n` acts to go, asked only at acts with `n ≥ n₀`. This is the mend: the last acts of a delayed body reach nothing, and need not.
* `dead_root`: **in any body here that its rule steadies, `m` planes of paid places that no kick reaches, now or later, cost any agent on any record `C m Y √N` from some `N₀` on**, measured by the same `lacks` as the upper side. `steadies`: a settled rule does steady it, where `Q + Kᵀ R K > 0`.

  One missed direction: the floor `N^(1/4)` with `n ≥ n₀` is `felt_along` in `review/untilwrong/UntilWrongLinearFloor.lean`. It isn't carried to `Slow` here.

**4. Place and speed**
`place' = place + speed`, `speed' = speed + push`, pay `place' v - place'² / 2 - 3 push² / 2`. A push is in the place two acts later. The settled rule is `push = v / 3 - place / 3 - speed` (`cart_act`, `cart_settled`), and `E = 1` (`cart_E`). The weights are `1, -3, 3` (`cart_fades`), `Σ c² = 19`.
* `cart_quarter`: one line, however kicked. `cart_log`: any kick at all, were it only to the speed. `cart_floor`: two lines and no kicks, `√N` at least.

**Drawn** (job 47954; 192 worlds from the prior, spread 1; `Y = 1`; kicks `± 1` to a speed; start at rest at 0; loss at `1e4 / 1e5 / 1e6` acts, one error at the end in brackets):

      agent             one line, still        speed kicked        two lines, still           two, one kicked
      nothing done      5126 / .. / 5.1e5      5126 / .. / 5.1e5   10336 / .. / 1.03e6        10336 / .. / 1.03e6
      certainty         5126 / .. / 5.1e5      3.2 / 3.5 / 3.9     10336 / .. / 1.03e6        5213 / .. / 5.2e5
      coin, each act    56 / 92 / 155 (27)     6.2 / 6.9 / 7.6     230 / 656 / 2022 (68)      61 / 107 / 208 (33)
      coin, held 3      46 / 75 / 122 (18)     7.1 / 7.8 / 8.5     185 / 530 / 1491 (47)      54 / 91 / 164 (21)
      coin, held 10     40 / 66 / 121 (21)     13 / 14 / 15        167 / 458 / 1362 (45)      62 / 98 / 161 (18)
      coin, held 30     56 / 87 / 136 (17)     34 / 35 / 36        218 / 498 / 1368 (42)      96 / 131 / 201 (21)
      `loses`           1373 / 2979 / 5836     1032 / 1377 / 1726  7977 / 23093 / 68946       11957 / 24387 / 43244

Certainty starts where it believes the best place to be, is told nothing there, and never goes. The mean pay itself, against who is told `v` under the same kicks, falls short by the same sums, but for the worth of the last place and the luck of the kicks. `loses` is 30 to 260 times too much, and at `1e4` acts in the last column above doing nothing. `J Σ c² = 57` counts there by its root in `√N`, 7.5; `rough²` is 1.1 to 9.

## Limits
* Moves known. Nothing on moves that aren't, on planning in drawn worlds, or on how hard it is to work out.
* The settled rule is given: that `Settled` has a solution isn't shown but for `cart`. It can have more than one; the right one has `Z ≥ 0` where each place is charged for. `G`, `K`, `M` could be any that keep to `Slow`; only `one_act` needs `Settled`.
* The loss is beside the settled rule told `v`. The best told with `n` acts to go does better by a bounded sum where each place is charged for (`told_most`, same review), and not in general: `x' = 2 x + a` with free places (`runs_away`). `late_root` is beside that one.
* The agent of the proofs holds its `q` for `r + 1` acts and must know the body's size for it. The coin drawn anew at each act is only drawn, not shown: some 1.2 to 1.5 times the held one where `N` tells.
* In the mean over a prior with mean 0. The prior's mean elsewhere is shown only in `loses`.
* `log` and `quarter` have some constant, not worked out. `much` in `root` puts it above doing nothing in small `N`: one still line above, `2.3e5` against `5.1e5` at `1e6` acts, but `7.3e4` against `5.1e4` at `1e5`.
* `J Σ c²` can be brought near 1 by longer stretches: with `(1 + X + .. + X^(m-1)) / m` times the polynomial it is `(m + 2)(m + 12) / m²` on the cart, 3.1 at `m = 8` (by hand). That is for a `q` held that long, which costs in its turn.
* The upper side sees the pay with normal chance, the floor as `± G`, `G ≥ Y`. `dead_root` needs steadiness, `root` doesn't. Its `C` and `N₀` aren't worked out.
* For more than one missed direction `√N` meets `√N`, but what factor of `d` belongs there isn't settled.
* The worlds of the floor lie on circles about a middle, those above come from a normal prior. The orders meet, not the statements word for word.

New against the older files: the weights and what they make of a stretch, the floor for a rule asked at some acts only, and dead planes counted along the closed loop. `loses`, `root`, `log`, `quarter` are the free body's dues (`BamdpFullBeliefAny`) once that is had. `one_act` over a life only telescopes. From memory, not looked up: Cayley and Hamilton; that a polynomial of the loop takes out the start (an old thing in system identification); Potter's root of the filter (1963); `√N` for unknown moves with known order (Simchowitz and Foster 2020). I don't know of the three orders for delayed acts elsewhere, and didn't search.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace Delayed
open NearBestMoves OnePrice LinearBody FullBelief FullBeliefAny Gaussian

/-! ### The body, its settled rule, and weights -/

variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]

/-- **A body whose acts cost, or tell on the paid place only later.** It goes `x' = A x + B a + κ`; only `H x'` is paid by the hidden `v`. `K` and `M` are the settled rule's (`one_act`): how it leans on where one is, and what a stray act costs. `hold`: under the rule the body comes to rest somewhere. `all`: each paid place can be held (`can_hold`). -/
structure Slow (s u k O : Type*) [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] where
  A : Matrix s s ℝ
  B : Matrix s u ℝ
  H : Matrix k s ℝ
  K : Matrix u s ℝ
  M : Matrix u u ℝ
  hM : M.PosDef
  κ : O → s → ℝ
  even : ∑ o, κ o = 0
  Y : ℝ
  hY : 0 < Y
  hold : IsUnit (1 - (A - B * K)).det
  all : ∀ w : k → ℝ, Bᵀ *ᵥ ((1 - (A - B * K))ᵀ⁻¹ *ᵥ (Hᵀ *ᵥ w)) = 0 → w = 0

namespace Slow
variable (D : Slow s u k O)

/-- Where the rule leads from a place, by itself. -/
def L : Matrix s s ℝ := D.A - D.B * D.K
/-- How the rule leans on `v`. -/
noncomputable def G : Matrix u k ℝ := D.M⁻¹ * (D.Bᵀ * ((1 - D.L)ᵀ⁻¹ * D.Hᵀ))
/-- **What a wrong mean costs an act**, for halves of its square. `rests`: `E v` is the paid place the rule comes to rest at. -/
noncomputable def E : Matrix k k ℝ := D.Gᵀ * D.M * D.G

lemma M_symm : D.Mᵀ = D.M := by simpa [conjTranspose_eq_transpose_of_trivial] using D.hM.isHermitian.eq
lemma M_unit : IsUnit D.M.det := (isUnit_iff_isUnit_det _).1 D.hM.isUnit

lemma MG : D.M * D.G = D.Bᵀ * ((1 - D.L)ᵀ⁻¹ * D.Hᵀ) := by rw [G, mul_nonsing_inv_cancel_left _ _ D.M_unit]

lemma GM : D.Gᵀ * D.M = D.H * (1 - D.L)⁻¹ * D.B := by
  have h := congrArg transpose D.MG
  rw [transpose_mul, D.M_symm] at h
  rw [h]; simp only [transpose_mul, transpose_nonsing_inv, transpose_transpose, Matrix.mul_assoc]

/-- The settled paid place is the settled weight. -/
theorem rests : D.E = D.H * (1 - D.L)⁻¹ * D.B * D.G := by rw [E, GM]

lemma E_form (w : k → ℝ) : w ⬝ᵥ D.E *ᵥ w = D.G *ᵥ w ⬝ᵥ D.M *ᵥ (D.G *ᵥ w) := by
  rw [E, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec w, vecMul_transpose]

lemma E_pos : D.E.PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos ?_ fun w hw => ?_
  · rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, E, transpose_mul, transpose_mul, transpose_transpose, M_symm, Matrix.mul_assoc]
  · rw [star_trivial, E_form]
    have h2 : D.G *ᵥ w ≠ 0 := fun h => hw (D.all w (by
      have h1 : (D.M * D.G) *ᵥ w = 0 := by rw [← mulVec_mulVec, h, mulVec_zero]
      rw [MG, ← mulVec_mulVec, ← mulVec_mulVec] at h1; exact h1))
    simpa only [star_trivial] using D.hM.dotProduct_mulVec_pos h2

lemma E_unit : IsUnit D.E.det := (isUnit_iff_isUnit_det _).1 D.E_pos.isUnit
lemma E_symm : D.Eᵀ = D.E := by simpa [conjTranspose_eq_transpose_of_trivial] using D.E_pos.isHermitian.eq

/-- The act of who takes `q` for `v`: the settled best. -/
noncomputable def act (q : k → ℝ) (x : s → ℝ) : u → ℝ := D.G *ᵥ q - D.K *ᵥ x
/-- The place it comes to, kicked. -/
noncomputable def go (q : k → ℝ) (x : s → ℝ) (o : O) : s → ℝ := D.A *ᵥ x + D.B *ᵥ D.act q x + D.κ o
/-- What the act `a` lacks at `x` beside who is told `w` (`one_act`). -/
noncomputable def lacks (w : k → ℝ) (x : s → ℝ) (a : u → ℝ) : ℝ := (a - D.act w x) ⬝ᵥ D.M *ᵥ (a - D.act w x) / 2

lemma go_eq (q x o) : D.go q x o = D.L *ᵥ x + D.B *ᵥ (D.G *ᵥ q) + D.κ o := by
  rw [go, act, L, mulVec_sub, sub_mulVec, mulVec_mulVec x]; abel

/-- **The place is gone from it**: living by `q` costs an act a square in what `q` has wrong. -/
theorem lacks_eq (w q x) : D.lacks w x (D.act q x) = (q - w) ⬝ᵥ D.E *ᵥ (q - w) / 2 := by
  rw [lacks, E_form]; simp only [act, sub_sub_sub_cancel_right, mulVec_sub]

/-- Where it rests, meaning `q`. -/
noncomputable def rest (q : k → ℝ) : s → ℝ := (1 - D.L)⁻¹ *ᵥ (D.B *ᵥ (D.G *ᵥ q))

lemma rest_paid (q) : D.H *ᵥ D.rest q = D.E *ᵥ q := by rw [rests, rest]; simp only [mulVec_mulVec, Matrix.mul_assoc]

lemma rest_stays (q) : D.L *ᵥ D.rest q + D.B *ᵥ (D.G *ᵥ q) = D.rest q := by
  have h : (1 - D.L) *ᵥ D.rest q = D.B *ᵥ (D.G *ᵥ q) := by rw [rest, mulVec_mulVec, mul_nonsing_inv (1 - D.L) D.hold, one_mulVec]
  rw [← h, sub_mulVec, one_mulVec]; abel

end Slow

/-- `all` says of the body, whatever the rule: **each paid place can be held by some act**. -/
theorem can_hold {A : Matrix s s ℝ} {B : Matrix s u ℝ} {H : Matrix k s ℝ} {K : Matrix u s ℝ} (hold : IsUnit (1 - (A - B * K)).det) (hE : ∀ z : k → ℝ, ∃ x a, x = A *ᵥ x + B *ᵥ a ∧ H *ᵥ x = z) :
    ∀ w : k → ℝ, Bᵀ *ᵥ ((1 - (A - B * K))ᵀ⁻¹ *ᵥ (Hᵀ *ᵥ w)) = 0 → w = 0 := fun w hw => by
  obtain ⟨x, a, h1, h2⟩ := hE w
  have h3 : x = (1 - (A - B * K))⁻¹ *ᵥ (B *ᵥ (a + K *ᵥ x)) := by
    have : B *ᵥ (a + K *ᵥ x) = (1 - (A - B * K)) *ᵥ x := by
      rw [sub_mulVec, sub_mulVec, one_mulVec, mulVec_add, mulVec_mulVec]; nth_rw 2 [h1]; abel
    rw [this, mulVec_mulVec, nonsing_inv_mul _ hold, one_mulVec]
  have h4 : w ⬝ᵥ w = 0 := by
    nth_rw 2 [← h2]
    rw [h3, dotProduct_mulVec, ← mulVec_transpose, dotProduct_mulVec, ← mulVec_transpose, dotProduct_mulVec, ← mulVec_transpose, transpose_nonsing_inv, hw, zero_dotProduct]
  exact dotProduct_self_eq_zero.1 h4

/-- And it's needed. -/
theorem Slow.held (D : Slow s u k O) (z : k → ℝ) : ∃ x a, x = D.A *ᵥ x + D.B *ᵥ a ∧ D.H *ᵥ x = z := by
  refine ⟨D.rest (D.E⁻¹ *ᵥ z), D.act (D.E⁻¹ *ᵥ z) (D.rest (D.E⁻¹ *ᵥ z)), ?_, ?_⟩
  · have h := D.rest_stays (D.E⁻¹ *ᵥ z)
    nth_rw 1 [← h]
    rw [act, L, mulVec_sub, sub_mulVec, mulVec_mulVec (D.rest _)]; abel
  · rw [D.rest_paid, mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec]

/-! ### Weights that forget the start -/

/-- **Weights over a stretch of `n` acts that leave only where it settles.** -/
structure Fades (H : Matrix k s ℝ) (L : Matrix s s ℝ) (n : ℕ) (c : ℕ → ℝ) : Prop where
  one : ∑ j ∈ range n, c j = 1
  gone : H * ∑ j ∈ range n, c j • L ^ (j + 1) = 0

/-- **There are such weights for every body, as soon as the stretch is longer than the body has numbers** (Cayley and Hamilton). -/
theorem fades (H : Matrix k s ℝ) (L : Matrix s s ℝ) (h : IsUnit (1 - L).det) : Fades H L (Fintype.card s + 1) fun j => L.charpoly.coeff j / (1 - L).det := by
  have hd := Matrix.charpoly_natDegree_eq_dim L
  have e1 : ∑ j ∈ range (Fintype.card s + 1), L.charpoly.coeff j = (1 - L).det := by
    have h1 := Matrix.eval_charpoly L 1
    rw [Polynomial.eval_eq_sum_range, hd] at h1
    simpa using h1
  have e2 : ∑ j ∈ range (Fintype.card s + 1), L.charpoly.coeff j • L ^ j = 0 := by
    have h1 := Matrix.aeval_self_charpoly L
    rwa [Polynomial.aeval_eq_sum_range, hd] at h1
  constructor
  · rw [← sum_div, e1, div_self h.ne_zero]
  · have : ∑ j ∈ range (Fintype.card s + 1), (L.charpoly.coeff j / (1 - L).det) • L ^ (j + 1) = ((1 - L).det)⁻¹ • ((∑ j ∈ range (Fintype.card s + 1), L.charpoly.coeff j • L ^ j) * L) := by
      rw [Matrix.sum_mul, smul_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [Matrix.smul_mul, smul_smul, pow_succ, div_eq_inv_mul]
    rw [this, e2, Matrix.zero_mul, smul_zero, Matrix.mul_zero]

/-! ### What a stretch tells -/

section Stretch
variable (D : Slow s u k O)

/-- How a kick is carried on over `n` acts, weighed. -/
noncomputable def Slow.carry (c : ℕ → ℝ) (n : ℕ) : Matrix s s ℝ := ∑ l ∈ range n, c l • D.L ^ l
/-- All the kicks of a stretch, so weighed. -/
noncomputable def Slow.shook (c : ℕ → ℝ) (n : ℕ) (ω : Fin n → O) : s → ℝ := ∑ j : Fin n, D.carry (fun l => c (j + l)) (n - j) *ᵥ D.κ (ω j)

/-- The places of a stretch, weighed and summed. -/
noncomputable def Slow.tot (q : k → ℝ) : (n : ℕ) → (ℕ → ℝ) → (s → ℝ) → (Fin n → O) → s → ℝ
  | 0, _, _, _ => 0
  | n + 1, c, x, ω => c 0 • D.go q x (ω 0) + Slow.tot q n (fun j => c (j + 1)) (D.go q x (ω 0)) (Fin.tail ω)

/-- What isn't known after a stretch, by the filter, act by act. -/
noncomputable def Slow.ends (q : k → ℝ) : (n : ℕ) → (s → ℝ) → (Fin n → O) → Matrix k k ℝ → Matrix k k ℝ
  | 0, _, _, C => C
  | n + 1, x, ω, C => Slow.ends q n (D.go q x (ω 0)) (Fin.tail ω) (Belief.stepP (D.Y ^ 2) (D.H *ᵥ D.go q x (ω 0)) C)

variable {D}

lemma shook_succ (c : ℕ → ℝ) (n : ℕ) (ω : Fin (n + 1) → O) : D.shook c (n + 1) ω = D.carry c (n + 1) *ᵥ D.κ (ω 0) + D.shook (fun j => c (j + 1)) n (Fin.tail ω) := by
  rw [Slow.shook, Fin.sum_univ_succ, Slow.shook]
  congr 1
  · simp
  · refine sum_congr rfl fun j _ => ?_
    have h1 : n + 1 - (j.succ : ℕ) = n - j := by simp
    have h2 : (fun l => c ((j.succ : ℕ) + l)) = fun l => c (j + l + 1) := by funext l; congr 1; simp; ring
    rw [h1, h2]; rfl

/-- **The places of a stretch, weighed**: where it settles, what is left of the start, and the kicks carried on. -/
lemma tot_eq (q : k → ℝ) (n) : ∀ (c : ℕ → ℝ) x ω, D.tot q n c x ω = (∑ j ∈ range n, c j) • D.rest q + (∑ j ∈ range n, c j • D.L ^ (j + 1)) *ᵥ (x - D.rest q) + D.shook c n ω := by
  induction n with
  | zero => intro c x ω; simp [Slow.tot, Slow.shook]
  | succ n ih =>
    intro c x ω
    have h1 : D.go q x (ω 0) - D.rest q = D.L *ᵥ (x - D.rest q) + D.κ (ω 0) := by
      have h := D.rest_stays q
      rw [D.go_eq]; nth_rw 1 [← h]; rw [mulVec_sub]; abel
    have h2 : D.go q x (ω 0) = D.rest q + (D.L *ᵥ (x - D.rest q) + D.κ (ω 0)) := by rw [← h1]; abel
    rw [Slow.tot, ih, h1, shook_succ, sum_range_succ', sum_range_succ', h2]
    have h3 : D.carry c (n + 1) = (∑ j ∈ range n, c (j + 1) • D.L ^ (j + 1)) + c 0 • 1 := by rw [Slow.carry, sum_range_succ', pow_zero]
    have h4 : (∑ j ∈ range n, c (j + 1) • D.L ^ (j + 1 + 1)) = (∑ j ∈ range n, c (j + 1) • D.L ^ (j + 1)) * D.L := by
      rw [Matrix.sum_mul]; exact sum_congr rfl fun j _ => by rw [Matrix.smul_mul, ← pow_succ]
    rw [h3, h4]
    simp only [zero_add, pow_one, add_mulVec, mulVec_add, smul_mulVec, one_mulVec, smul_add, add_smul, ← mulVec_mulVec]
    abel

/-- With weights that forget the start: **the paid place of who is told `q`, and kicks**. -/
theorem tot_fades {n : ℕ} {c : ℕ → ℝ} (hc : Fades D.H D.L n c) (q x ω) : D.H *ᵥ D.tot q n c x ω = D.E *ᵥ q + D.H *ᵥ D.shook c n ω := by
  rw [tot_eq, hc.one, one_smul, mulVec_add, mulVec_add, D.rest_paid, mulVec_mulVec, hc.gone, zero_mulVec, add_zero]

/-- The filter's step is the least of such. -/
lemma step_least {v : ℝ} (hv : 0 < v) {C : Matrix k k ℝ} (hC : C.PosDef) (z y : k → ℝ) (r : ℝ) : y ⬝ᵥ Belief.stepP v z C *ᵥ y ≤ (y - r • z) ⬝ᵥ C *ᵥ (y - r • z) + v * r ^ 2 := by
  have h0 := form_nonneg hC z
  have hs : 0 < v + z ⬝ᵥ C *ᵥ z := by linarith
  rw [step_eq hC, mulVec_sub, mulVec_smul, sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, symm_form hC z y]
  simp only [smul_eq_mul]
  have h1 : 0 ≤ (r * (v + z ⬝ᵥ C *ᵥ z) - z ⬝ᵥ C *ᵥ y) ^ 2 / (v + z ⬝ᵥ C *ᵥ z) := by positivity
  have h2 : (r * (v + z ⬝ᵥ C *ᵥ z) - z ⬝ᵥ C *ᵥ y) ^ 2 / (v + z ⬝ᵥ C *ᵥ z) = r ^ 2 * (v + z ⬝ᵥ C *ᵥ z) - 2 * r * (z ⬝ᵥ C *ᵥ y) + (z ⬝ᵥ C *ᵥ y) ^ 2 / (v + z ⬝ᵥ C *ᵥ z) := by field_simp; ring
  linarith

lemma ends_pos (q) (n) : ∀ x ω {C : Matrix k k ℝ}, C.PosDef → (D.ends q n x ω C).PosDef := by
  induction n with
  | zero => exact fun _ _ _ h => h
  | succ n ih => exact fun x ω C h => ih _ _ (Belief.stepP_posDef (by have := D.hY; positivity) h)

/-- What is left unknown along `y`, by any weights. -/
lemma ends_least (q) (n) : ∀ (c : ℕ → ℝ) x ω {C : Matrix k k ℝ}, C.PosDef → ∀ y, y ⬝ᵥ D.ends q n x ω C *ᵥ y ≤ (y - D.H *ᵥ D.tot q n c x ω) ⬝ᵥ C *ᵥ (y - D.H *ᵥ D.tot q n c x ω) + D.Y ^ 2 * ∑ j ∈ range n, c j ^ 2 := by
  have hv : 0 < D.Y ^ 2 := by have := D.hY; positivity
  induction n with
  | zero => intro c x ω C _ y; simp [Slow.ends, Slow.tot]
  | succ n ih =>
    intro c x ω C hC y
    rw [Slow.ends]
    refine (ih (fun j => c (j + 1)) _ _ (Belief.stepP_posDef hv hC) y).trans ?_
    have h1 := step_least hv hC (D.H *ᵥ D.go q x (ω 0)) (y - D.H *ᵥ D.tot q n (fun j => c (j + 1)) (D.go q x (ω 0)) (Fin.tail ω)) (c 0)
    have h2 : y - D.H *ᵥ D.tot q (n + 1) c x ω = y - D.H *ᵥ D.tot q n (fun j => c (j + 1)) (D.go q x (ω 0)) (Fin.tail ω) - c 0 • D.H *ᵥ D.go q x (ω 0) := by
      rw [Slow.tot, mulVec_add, mulVec_smul]; abel
    rw [h2, sum_range_succ']
    linarith

lemma tot_mul (q) (r : ℝ) (n) : ∀ (c : ℕ → ℝ) x ω, D.tot q n (fun j => r * c j) x ω = r • D.tot q n c x ω := by
  induction n with
  | zero => intro c x ω; simp [Slow.tot]
  | succ n ih => intro c x ω; rw [Slow.tot, Slow.tot, ih, smul_add, smul_smul]

/-- **A stretch tells no less than one act at the weighed place, seen through a chance `√(Σ c²) Y`.** No kick or start can take from it. -/
theorem ends_le (q) {n : ℕ} {c : ℕ → ℝ} (hc : 0 < ∑ j ∈ range n, c j ^ 2) (x ω) {C : Matrix k k ℝ} (hC : C.PosDef) (y : k → ℝ) :
    y ⬝ᵥ D.ends q n x ω C *ᵥ y ≤ y ⬝ᵥ Belief.stepP (D.Y ^ 2 * ∑ j ∈ range n, c j ^ 2) (D.H *ᵥ D.tot q n c x ω) C *ᵥ y := by
  have hv : 0 < D.Y ^ 2 := by have := D.hY; positivity
  set ν := ∑ j ∈ range n, c j ^ 2 with hν
  set z := D.H *ᵥ D.tot q n c x ω with hz
  have h0 := form_nonneg hC z
  have hs : 0 < D.Y ^ 2 * ν + z ⬝ᵥ C *ᵥ z := by positivity
  set r := (z ⬝ᵥ C *ᵥ y) / (D.Y ^ 2 * ν + z ⬝ᵥ C *ᵥ z) with hr
  have h1 := ends_least (D := D) q n (fun j => r * c j) x ω hC y
  have h2 : ∑ j ∈ range n, (r * c j) ^ 2 = r ^ 2 * ν := by rw [hν, mul_sum]; exact sum_congr rfl fun _ _ => mul_pow _ _ _
  rw [tot_mul, mulVec_smul, ← hz, h2, mulVec_sub, mulVec_smul, sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, symm_form hC z y] at h1
  simp only [smul_eq_mul] at h1
  rw [step_eq hC]
  refine h1.trans (le_of_eq ?_)
  rw [hr]; field_simp; ring
end Stretch

/-! ### The same as one act of a body whose acts are free -/

lemma sum_cons {n : ℕ} {β : Type*} [AddCommMonoid β] (f : (Fin (n + 1) → O) → β) : ∑ ω, f ω = ∑ o, ∑ ω : Fin n → O, f (Fin.cons o ω) := by
  rw [← (Fin.consEquiv fun _ : Fin (n + 1) => O).sum_comp, Fintype.sum_prod_type]; rfl

lemma lot_cons {n : ℕ} (f : (Fin (n + 1) → O) → ℝ) : lot f = lot fun o => lot fun ω : Fin n → O => f (Fin.cons o ω) := by
  simp only [lot, Fintype.card_fun, Fintype.card_fin, mul_sum]
  rw [sum_cons]
  refine sum_congr rfl fun o _ => sum_congr rfl fun ω _ => ?_
  push_cast; rw [pow_succ]; have : (0 : ℝ) < Fintype.card O := by exact_mod_cast Fintype.card_pos
  field_simp

section Life
variable (D : Slow s u k O)

lemma shook_even (n) : ∀ c : ℕ → ℝ, ∑ ω, D.shook c n ω = 0 := by
  induction n with
  | zero => intro c; simp [Slow.shook]
  | succ n ih =>
    intro c
    rw [sum_cons]
    simp only [shook_succ, Fin.cons_zero, Fin.tail_cons, sum_add_distrib, ih, add_zero, sum_const, ← mulVec_sum, ← smul_sum, D.even, mulVec_zero, smul_zero]

lemma fades_pos {n : ℕ} {c : ℕ → ℝ} (hc : ∑ j ∈ range n, c j = 1) : 0 < ∑ j ∈ range n, c j ^ 2 := by
  refine lt_of_le_of_ne (sum_nonneg fun _ _ => sq_nonneg _) fun h => ?_
  have h1 := (sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (c j)).1 h.symm
  rw [sum_eq_zero fun j hj => pow_eq_zero_iff two_ne_zero |>.1 (h1 j hj)] at hc
  exact zero_ne_one hc

/-- **The body that a stretch amounts to**: acts are free and reach everywhere, the same cost, the stretch's kicks as one, and the chance in the pay `√(Σ c²) Y`. -/
noncomputable def Slow.as {n : ℕ} {c : ℕ → ℝ} (hc : ∑ j ∈ range n, c j = 1) : Body k (Fin n → O) where
  Q := D.E⁻¹
  hQ := D.E_pos.inv
  κ ω := D.H *ᵥ D.shook c n ω
  even := by rw [← mulVec_sum, shook_even, mulVec_zero]
  Y := √(∑ j ∈ range n, c j ^ 2) * D.Y
  hY := mul_pos (Real.sqrt_pos.2 (fades_pos hc)) D.hY

/-- What sees one pay: only its write is used. -/
noncomputable def Slow.eye : Body k Unit where
  Q := D.E⁻¹
  hQ := D.E_pos.inv
  κ _ := 0
  even := by simp
  Y := D.Y
  hY := D.hY

lemma as_E {n : ℕ} {c : ℕ → ℝ} (hc : ∑ j ∈ range n, c j = 1) : (D.as hc).E = D.E := by
  change D.E⁻¹⁻¹ = D.E; exact nonsing_inv_nonsing_inv _ D.E_unit

lemma as_short {n : ℕ} {c : ℕ → ℝ} (hc : ∑ j ∈ range n, c j = 1) (w q : k → ℝ) : (D.as hc).short w (D.E *ᵥ q) = (q - w) ⬝ᵥ D.E *ᵥ (q - w) / 2 := by
  rw [Body.short, as_E, ← mulVec_sub]
  change D.E *ᵥ (q - w) ⬝ᵥ D.E⁻¹ *ᵥ D.E *ᵥ (q - w) / 2 = _
  rw [mulVec_mulVec _ D.E⁻¹, nonsing_inv_mul _ D.E_unit, one_mulVec, dotProduct_comm]

/-- One act by `q`, for the paid place's pay; `f` is what comes after. -/
noncomputable def Slow.step (f : (s → ℝ) → (k → ℝ) → St k → ℝ≥0∞) (q : k → ℝ) (x : s → ℝ) (w : k → ℝ) (h : St k) : ℝ≥0∞ :=
  ENNReal.ofReal (D.lacks w x (D.act q x)) + mid fun o => ∫⁻ y, nrm D.Y (D.H *ᵥ D.go q x o ⬝ᵥ w) y * f (D.go q x o) w (D.eye.nx h (D.H *ᵥ D.go q x o) y)

/-- **What an agent loses in the world `w` over `n` acts more**, act by act, beside who lives by the settled rule and is told `w`. It lives in stretches of `r + 1` acts. At the start of one it takes some `q` for `v`, by what it believes and by lot (`σ`), and acts by the settled rule for it: `a = G q - K x`. It writes at each act. `t`: the stretches begun; `i`: the acts left in this one. -/
noncomputable def Slow.lost {Λ : Type*} [Fintype Λ] (r : ℕ) (σ : ℕ → St k → Λ → k → ℝ) : ℕ → ℕ → ℕ → (k → ℝ) → (s → ℝ) → (k → ℝ) → St k → ℝ≥0∞
  | 0, _, _, _ => fun _ _ _ => 0
  | n + 1, t, 0, _ => fun x w h => mid fun l => D.step (Slow.lost r σ n (t + 1) r (σ t h l)) (σ t h l) x w h
  | n + 1, t, i + 1, q => D.step (Slow.lost r σ n t i q) q

variable {D} {Λ : Type*} [Fintype Λ] [Nonempty Λ] {σ : ℕ → St k → Λ → k → ℝ} {r : ℕ}

/-- What a map that hangs on `q`, the place, the world and the record must be for its mean to be taken. -/
def Told (F : (k → ℝ) → (s → ℝ) → (k → ℝ) → St k → ℝ≥0∞) : Prop := Measurable fun p : (k → ℝ) × (s → ℝ) × (k → ℝ) × St k => F p.1 p.2.1 p.2.2.1 p.2.2.2

section Meas
variable {X : Type*} [MeasurableSpace X] {q : X → k → ℝ} {x : X → s → ℝ} {w : X → k → ℝ} {h : X → St k} {F : (k → ℝ) → (s → ℝ) → (k → ℝ) → St k → ℝ≥0∞}

lemma Told.at (hF : Told F) (hq : Measurable q) (hx : Measurable x) (hw : Measurable w) (hh : Measurable h) : Measurable fun a => F (q a) (x a) (w a) (h a) :=
  Measurable.comp (g := fun p : (k → ℝ) × (s → ℝ) × (k → ℝ) × St k => F p.1 p.2.1 p.2.2.1 p.2.2.2) hF (hq.prodMk (hx.prodMk (hw.prodMk hh)))

lemma go_meas (o : O) (hq : Measurable q) (hx : Measurable x) : Measurable fun a => D.go (q a) (x a) o := by
  simp only [Slow.go_eq]
  exact ((meas_mulVec measurable_const hx).add (meas_mulVec measurable_const (meas_mulVec measurable_const hq))).add_const _

lemma write_meas {z : X → k → ℝ} {y : X → ℝ} (hh : Measurable h) (hz : Measurable z) (hy : Measurable y) : Measurable fun a => D.eye.nx (h a) (z a) (y a) := by
  have hF : Measurable fun a => (h a).2.1 := measurable_subtypeVal.comp (measurable_snd.comp hh)
  have hS : Measurable fun a => spr (h a) := Body.spr_meas.comp hh
  refine Measurable.prodMk (Measurable.of_eval fun i => ?_) (Measurable.subtype_mk (Body.pot_meas hz hF _))
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  exact ((measurable_pi_apply i).comp (measurable_fst.comp hh)).add ((hy.sub (meas_dot hz (measurable_fst.comp hh))).mul (meas_gain (D.eye.Y ^ 2) hS hz i))

lemma after_meas (hF : Told F) (o : O) (hq : Measurable q) (hx : Measurable x) (hw : Measurable w) (hh : Measurable h) :
    Measurable fun a => ∫⁻ y, nrm D.Y (D.H *ᵥ D.go (q a) (x a) o ⬝ᵥ w a) y * F (q a) (D.go (q a) (x a) o) (w a) (D.eye.nx (h a) (D.H *ᵥ D.go (q a) (x a) o) y) := by
  have hg := go_meas (D := D) o hq hx
  have hz : Measurable fun a => D.H *ᵥ D.go (q a) (x a) o := meas_mulVec measurable_const hg
  refine Measurable.lintegral_prod_right' (f := fun p : X × ℝ => nrm D.Y (D.H *ᵥ D.go (q p.1) (x p.1) o ⬝ᵥ w p.1) p.2 * F (q p.1) (D.go (q p.1) (x p.1) o) (w p.1) (D.eye.nx (h p.1) (D.H *ᵥ D.go (q p.1) (x p.1) o) p.2)) ?_
  have hz' : Measurable fun p : X × ℝ => D.H *ᵥ D.go (q p.1) (x p.1) o := hz.comp measurable_fst
  refine Measurable.mul (meas_normal (meas_dot hz' (hw.comp measurable_fst)) measurable_const measurable_snd).ennreal_ofReal ?_
  exact hF.at (hq.comp measurable_fst) (hg.comp measurable_fst) (hw.comp measurable_fst) (write_meas (hh.comp measurable_fst) hz' measurable_snd)

lemma wrong_meas (hq : Measurable q) (hw : Measurable w) : Measurable fun a => ENNReal.ofReal ((q a - w a) ⬝ᵥ D.E *ᵥ (q a - w a) / 2) :=
  ((meas_dot (hq.sub hw) (meas_mulVec measurable_const (hq.sub hw))).div_const 2).ennreal_ofReal

lemma step_meas (hF : Told F) (hq : Measurable q) (hx : Measurable x) (hw : Measurable w) (hh : Measurable h) : Measurable fun a => D.step (F (q a)) (q a) (x a) (w a) (h a) := by
  simp only [Slow.step, Slow.lacks_eq]
  exact (wrong_meas hq hw).add (mid_meas fun o => after_meas hF o hq hx hw hh)
end Meas

lemma lost_meas (hσ : ∀ t l, Measurable fun h => σ t h l) (n) : ∀ t i, Told (D.lost r σ n t i) := by
  induction n with
  | zero => exact fun _ _ => measurable_const
  | succ n ih =>
    intro t i
    cases i with
    | zero => exact mid_meas fun l => step_meas (F := D.lost r σ n (t + 1) r) (ih (t + 1) r) ((hσ t l).comp measurable_snd.snd.snd) measurable_snd.fst measurable_snd.snd.fst measurable_snd.snd.snd
    | succ i => exact step_meas (F := D.lost r σ n t i) (ih t i) measurable_fst measurable_snd.fst measurable_snd.snd.fst measurable_snd.snd.snd

/-- `i` acts by the same `q`, and then `F`. -/
noncomputable def Slow.walk (D : Slow s u k O) (q : k → ℝ) (F : (s → ℝ) → (k → ℝ) → St k → ℝ≥0∞) : ℕ → (s → ℝ) → (k → ℝ) → St k → ℝ≥0∞
  | 0 => F
  | i + 1 => D.step (Slow.walk D q F i) q

lemma lost_walk (n t : ℕ) (q) : ∀ i, D.lost r σ (n + i) t i q = D.walk q (D.lost r σ n t 0 q) i
  | 0 => rfl
  | i + 1 => by rw [Slow.walk, ← lost_walk n t q i]; rfl

/-- A whole stretch. -/
lemma lost_stretch (n t : ℕ) (q x w h) : D.lost r σ (n + (r + 1)) t 0 q x w h = mid fun l => D.walk (σ t h l) (D.lost r σ n (t + 1) 0 (σ t h l)) (r + 1) x w h := by
  change (mid fun l => D.step (D.lost r σ (n + r) (t + 1) r (σ t h l)) (σ t h l) x w h) = _
  simp only [lost_walk]; rfl

/-- What `q` was doesn't matter once a stretch is over. -/
lemma lost_any (n t : ℕ) (q q') : D.lost r σ n t 0 q = D.lost r σ n t 0 q' := by cases n <;> rfl

lemma walk_meas {q : k → ℝ} {F : (s → ℝ) → (k → ℝ) → St k → ℝ≥0∞} (hF : Told fun _ : k → ℝ => F) : ∀ i, Told fun _ : k → ℝ => D.walk q F i
  | 0 => hF
  | i + 1 => step_meas (F := fun _ => D.walk q F i) (walk_meas hF i) measurable_const measurable_snd.fst measurable_snd.snd.fst measurable_snd.snd.snd

/-- **`i` acts by one `q`**, by what is believed: what they cost, what they leave unknown, and any dues of the worlds, which stay. -/
lemma walk_mean {S : Matrix k k ℝ} {R : (k → ℝ) → ℝ≥0∞} (hR : Measurable R) {q : k → ℝ} {F : (s → ℝ) → (k → ℝ) → St k → ℝ≥0∞} (hF : Told fun _ : k → ℝ => F) {b : ℝ} (hb : 0 ≤ b)
    (hB : ∀ x h, (∀ y, y ⬝ᵥ spr h *ᵥ y ≤ y ⬝ᵥ S *ᵥ y) → ∫⁻ w, bel h w * F x w h ≤ ENNReal.ofReal (b * (D.E * spr h).trace) + ∫⁻ w, bel h w * R w) (i) : ∀ x h, (∀ y, y ⬝ᵥ spr h *ᵥ y ≤ y ⬝ᵥ S *ᵥ y) →
    ∫⁻ w, bel h w * D.walk q F i x w h ≤ ENNReal.ofReal (b * lot fun ω => (D.E * D.ends q i x ω (spr h)).trace) + ∫⁻ w, bel h w * (i * ENNReal.ofReal ((q - w) ⬝ᵥ D.E *ᵥ (q - w) / 2) + R w) := by
  have mU : Measurable fun w : k → ℝ => ENNReal.ofReal ((q - w) ⬝ᵥ D.E *ᵥ (q - w) / 2) := wrong_meas measurable_const measurable_id
  induction i with
  | zero => intro x h hle; simpa [Slow.walk, Slow.ends, lot_const] using hB x h hle
  | succ i ih =>
    intro x h hle
    have hv : 0 < D.Y ^ 2 := by have := D.hY; positivity
    set U : (k → ℝ) → ℝ≥0∞ := fun w => ENNReal.ofReal ((q - w) ⬝ᵥ D.E *ᵥ (q - w) / 2) with hU
    set V : (k → ℝ) → ℝ≥0∞ := fun w => i * U w + R w with hV
    have mV : Measurable V := (mU.const_mul _).add hR
    have mW := walk_meas (D := D) (q := q) hF i
    have tn : ∀ o ω, 0 ≤ (D.E * D.ends q i (D.go q x o) ω (Belief.stepP (D.Y ^ 2) (D.H *ᵥ D.go q x o) (spr h))).trace := fun o ω => by
      have h1 := (ends_pos (D := D) q i (D.go q x o) ω (Belief.stepP_posDef (φ := D.H *ᵥ D.go q x o) hv (spr_pos h))).posSemidef
      obtain ⟨g, hg⟩ := D.eye.rows
      have e : D.eye.E = D.E := by change D.E⁻¹⁻¹ = D.E; exact nonsing_inv_nonsing_inv _ D.E_unit
      rw [← e, hg]; exact sum_nonneg fun j _ => by simpa using h1.dotProduct_mulVec_nonneg (g j)
    have each : ∀ o, ∫⁻ w, bel h w * ∫⁻ y, nrm D.Y (D.H *ᵥ D.go q x o ⬝ᵥ w) y * D.walk q F i (D.go q x o) w (D.eye.nx h (D.H *ᵥ D.go q x o) y) ≤
        ENNReal.ofReal (b * lot fun ω => (D.E * D.ends q i (D.go q x o) ω (Belief.stepP (D.Y ^ 2) (D.H *ᵥ D.go q x o) (spr h))).trace) + ∫⁻ w, bel h w * V w := fun o => by
      set z := D.H *ᵥ D.go q x o with hz
      have hs := Belief.spread_pos (φ := z) hv (spr_pos h)
      have mn : Measurable fun y => ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
      have one : ∫⁻ y, ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) = 1 := by
        obtain ⟨h1, h2⟩ := Belief.normal_integral (z ⬝ᵥ h.1) hs
        rw [← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normal_nonneg _ _ _), h2, ENNReal.ofReal_one]
      have m1 : Measurable fun p : (k → ℝ) × St k => D.walk q F i (D.go q x o) p.1 p.2 := Told.at (F := fun _ => D.walk q F i) mW (measurable_const (a := q)) measurable_const measurable_fst measurable_snd
      have b1 := Body.bayes (D := D.eye) (f := fun w h => D.walk q F i (D.go q x o) w h) m1 h z
      have b2 := Body.stays (D := D.eye) mV h z
      calc _ = _ := b1
        _ ≤ ∫⁻ y, (ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ENNReal.ofReal (b * lot fun ω => (D.E * D.ends q i (D.go q x o) ω (Belief.stepP (D.Y ^ 2) z (spr h))).trace) + ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ∫⁻ w, bel (D.eye.nx h z y) w * V w) := by
            refine lintegral_mono fun y => ?_
            rw [← mul_add]
            refine mul_le_mul_right ?_ _
            have h1 := ih (D.go q x o) (D.eye.nx h z y) fun x => by rw [Body.nx_spr]; exact (Gaussian.step_form_le hv (spr_pos h) x).trans (hle x)
            rw [Body.nx_spr] at h1
            exact h1
        _ = _ := by rw [lintegral_add_left (mn.mul_const _), lintegral_mul_const _ mn, one, one_mul]; exact congrArg _ b2
    have m2 : ∀ o, Measurable fun w => bel h w * ∫⁻ y, nrm D.Y (D.H *ᵥ D.go q x o ⬝ᵥ w) y * D.walk q F i (D.go q x o) w (D.eye.nx h (D.H *ᵥ D.go q x o) y) := fun o =>
      (bel_meas h).mul (after_meas (F := fun _ => D.walk q F i) mW o (measurable_const (a := q)) measurable_const measurable_id measurable_const)
    calc ∫⁻ w, bel h w * D.walk q F (i + 1) x w h = ∫⁻ w, (bel h w * U w + mid fun o => bel h w * ∫⁻ y, nrm D.Y (D.H *ᵥ D.go q x o ⬝ᵥ w) y * D.walk q F i (D.go q x o) w (D.eye.nx h (D.H *ᵥ D.go q x o) y)) := by
          refine lintegral_congr fun w => ?_
          rw [Slow.walk, Slow.step, D.lacks_eq, mul_add, mid_mul]
      _ = (∫⁻ w, bel h w * U w) + mid fun o => ∫⁻ w, bel h w * ∫⁻ y, nrm D.Y (D.H *ᵥ D.go q x o ⬝ᵥ w) y * D.walk q F i (D.go q x o) w (D.eye.nx h (D.H *ᵥ D.go q x o) y) := by
          rw [lintegral_add_left (f := fun w => bel h w * U w) ((bel_meas h).mul mU), mid_int _ m2]
      _ ≤ (∫⁻ w, bel h w * U w) + mid fun o => (ENNReal.ofReal (b * lot fun ω => (D.E * D.ends q i (D.go q x o) ω (Belief.stepP (D.Y ^ 2) (D.H *ᵥ D.go q x o) (spr h))).trace) + ∫⁻ w, bel h w * V w) := add_le_add le_rfl (mid_mono each)
      _ = ENNReal.ofReal (b * lot fun ω => (D.E * D.ends q (i + 1) x ω (spr h)).trace) + ((∫⁻ w, bel h w * U w) + ∫⁻ w, bel h w * V w) := by
          rw [mid_add, mid_const, Body.mid_lot fun o => mul_nonneg hb (lot_nonneg fun ω => tn o ω), lot_mul, lot_cons]
          simp only [Slow.ends, Fin.cons_zero, Fin.tail_cons]; ring
      _ = _ := by
          rw [← lintegral_add_left (f := fun w => bel h w * U w) ((bel_meas h).mul mU)]
          congr 1; refine lintegral_congr fun w => ?_
          rw [hV]; push_cast; ring

/-! ### The upper side -/

lemma step_mono {f g : (s → ℝ) → (k → ℝ) → St k → ℝ≥0∞} (hfg : ∀ x w h, f x w h ≤ g x w h) (q x w h) : D.step f q x w h ≤ D.step g q x w h :=
  add_le_add le_rfl (mid_mono fun _ => lintegral_mono fun _ => mul_le_mul_right (hfg _ _ _) _)

lemma lost_succ (n) : ∀ t i q x w h, D.lost r σ n t i q x w h ≤ D.lost r σ (n + 1) t i q x w h := by
  induction n with
  | zero => intro t i q x w h; exact zero_le
  | succ n ih =>
    intro t i q x w h
    cases i with
    | zero => exact mid_mono fun l => step_mono (ih _ _ _) _ _ _ _
    | succ i => exact step_mono (ih _ _ _) _ _ _ _

/-- More acts lose no less. -/
lemma lost_mono {n m : ℕ} (h : n ≤ m) (t i q x w g) : D.lost r σ n t i q x w g ≤ D.lost r σ m t i q x w g := by
  induction m, h using Nat.le_induction with
  | base => exact le_rfl
  | succ m _ ih => exact ih.trans (lost_succ m _ _ _ _ _ _)

/-- **The potential, stretch by stretch.** -/
theorem loses_from [Nonempty k] {S : Matrix k k ℝ} (hS : S.PosDef) {c : ℕ → ℝ} (hc : Fades D.H D.L (r + 1) c) {β : ℝ} (hβ : ∀ ω, (D.as hc.one).κ ω ⬝ᵥ S *ᵥ (D.as hc.one).κ ω ≤ β) (hσ : ∀ t l, Measurable fun h => σ t h l)
    (hf : (D.as hc.one).Fair fun t h l => D.E *ᵥ σ t h l) (m) : ∀ t q x h, (∀ y, y ⬝ᵥ spr h *ᵥ y ≤ y ⬝ᵥ S *ᵥ y) →
    ∫⁻ w, bel h w * D.lost r σ (m * (r + 1)) t 0 q x w h ≤ (r + 1 : ℕ) * (ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * ∑ j ∈ range m, ENNReal.ofReal ((D.as hc.one).due S β ((t + j : ℕ) + 1) w)) := by
  set T := D.as hc.one with hT
  have eE : T.E = D.E := as_E D hc.one
  have eY : T.Y ^ 2 = D.Y ^ 2 * ∑ j ∈ range (r + 1), c j ^ 2 := by
    change (√(∑ j ∈ range (r + 1), c j ^ 2) * D.Y) ^ 2 = _
    rw [mul_pow, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _), mul_comm]
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor hS
  have hβ0 : 0 ≤ β := (form_nonneg hS _).trans (hβ (Classical.arbitrary _))
  obtain ⟨g, hg⟩ := T.rows
  rw [eE] at hg
  induction m with
  | zero => intro t q x h _; rw [Nat.zero_mul]; simp [Slow.lost]
  | succ m ih =>
    intro t q x h hle
    set R : (k → ℝ) → ℝ≥0∞ := fun w => (r + 1 : ℕ) * ∑ j ∈ range m, ENNReal.ofReal (T.due S β ((t + 1 + j : ℕ) + 1) w) with hR
    have mR : Measurable R := (Finset.measurable_sum _ fun j _ => Body.due_meas _).const_mul _
    have tr0 : 0 ≤ (D.E * spr h).trace := by rw [hg]; exact sum_nonneg fun _ _ => form_nonneg (spr_pos h) _
    have t0 : ∀ z, 0 ≤ (T.E * Belief.stepP (T.Y ^ 2) z (spr h)).trace := fun z => by rw [← T.nx_spr h z 0]; exact Body.tr_nn _
    have sc : ∀ l, 0 ≤ T.score (t + 1) h (D.E *ᵥ σ t h l) := fun l => add_nonneg (Body.short_nn _ _) (mul_nonneg (by positivity) (lot_nonneg fun o => t0 _))
    have mL := lost_meas (D := D) (r := r) hσ
    have each : ∀ l, ∫⁻ w, bel h w * D.walk (σ t h l) (D.lost r σ (m * (r + 1)) (t + 1) 0 (σ t h l)) (r + 1) x w h ≤ (r + 1 : ℕ) * ENNReal.ofReal (T.score (t + 1) h (D.E *ᵥ σ t h l) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * R w := fun l => by
      set p := σ t h l with hp
      have h1 := walk_mean (D := D) (S := S) (R := R) mR (q := p) (F := D.lost r σ (m * (r + 1)) (t + 1) 0 p) (b := (r + 1 : ℕ) * ((t + 1) / 2)) (mL _ (t + 1) 0 |>.at (measurable_const (a := p)) measurable_snd.fst measurable_snd.snd.fst measurable_snd.snd.snd) (by positivity) (fun x h hle => by
        refine (ih (t + 1) p x h hle).trans (le_of_eq ?_)
        have m1 : Measurable fun w => bel h w * ∑ j ∈ range m, ENNReal.ofReal (T.due S β ((t + 1 + j : ℕ) + 1) w) := (bel_meas h).mul (Finset.measurable_sum _ fun j _ => Body.due_meas _)
        rw [mul_add, mul_assoc ((r + 1 : ℕ) : ℝ), ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
        congr 1
        · push_cast; rfl
        · rw [← lintegral_const_mul _ m1]; exact lintegral_congr fun w => by rw [hR]; ring) (r + 1) x h hle
      refine h1.trans ?_
      have h2 : (lot fun ω => (D.E * D.ends p (r + 1) x ω (spr h)).trace) ≤ lot fun ω => (T.E * Belief.stepP (T.Y ^ 2) (D.E *ᵥ p + T.κ ω) (spr h)).trace := lot_le fun ω => by
        rw [eE, hg, hg]
        refine sum_le_sum fun i _ => ?_
        have h3 := ends_le (D := D) p (fades_pos hc.one) x ω (spr_pos h) (g i)
        rwa [tot_fades hc, ← eY] at h3
      have mU : Measurable fun w => bel h w * ENNReal.ofReal ((p - w) ⬝ᵥ D.E *ᵥ (p - w) / 2) := (bel_meas h).mul (wrong_meas measurable_const measurable_id)
      have h4 : ∫⁻ w, bel h w * (((r + 1 : ℕ) : ℝ≥0∞) * ENNReal.ofReal ((p - w) ⬝ᵥ D.E *ᵥ (p - w) / 2) + R w) = (r + 1 : ℕ) * ENNReal.ofReal (T.short h.1 (D.E *ᵥ p) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * R w := by
        have h5 := T.short_mean h (D.E *ᵥ p)
        simp only [hT, as_short, as_E] at h5
        rw [hT, as_short, ← h5, ← lintegral_const_mul _ mU, ← lintegral_add_left (mU.const_mul _)]
        exact lintegral_congr fun w => by ring
      rw [h4, ← add_assoc]
      refine add_le_add ?_ le_rfl
      have l0 : 0 ≤ lot fun ω => (T.E * Belief.stepP (T.Y ^ 2) (D.E *ᵥ p + T.κ ω) (spr h)).trace := lot_nonneg fun ω => t0 _
      calc _ ≤ ENNReal.ofReal ((r + 1 : ℕ) * ((t + 1) / 2 * lot fun ω => (T.E * Belief.stepP (T.Y ^ 2) (D.E *ᵥ p + T.κ ω) (spr h)).trace)) + (r + 1 : ℕ) * ENNReal.ofReal (T.short h.1 (D.E *ᵥ p) + (D.E * spr h).trace / 2) := by
            refine add_le_add (ENNReal.ofReal_le_ofReal ?_) le_rfl
            rw [← mul_assoc]; exact mul_le_mul_of_nonneg_left h2 (by positivity)
        _ = _ := by
          rw [ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast, ← mul_add, ← ENNReal.ofReal_add (mul_nonneg (by positivity) l0) (add_nonneg (Body.short_nn _ _) (by positivity))]
          congr 2; rw [Body.score]; ring
    have e0 : (m + 1) * (r + 1) = m * (r + 1) + (r + 1) := by ring
    have m3 : ∀ l, Measurable fun w => bel h w * D.walk (σ t h l) (D.lost r σ (m * (r + 1)) (t + 1) 0 (σ t h l)) (r + 1) x w h := fun l =>
      (bel_meas h).mul ((walk_meas (D := D) (q := σ t h l) (F := D.lost r σ (m * (r + 1)) (t + 1) 0 (σ t h l)) (mL _ (t + 1) 0 |>.at (measurable_const (a := σ t h l)) measurable_snd.fst measurable_snd.snd.fst measurable_snd.snd.snd) (r + 1)).at (F := fun _ => D.walk (σ t h l) (D.lost r σ (m * (r + 1)) (t + 1) 0 (σ t h l)) (r + 1)) (measurable_const (a := σ t h l)) measurable_const measurable_id measurable_const)
    have md : Measurable fun w => bel h w * ENNReal.ofReal (T.due S β (t + 1) w) := (bel_meas h).mul (Body.due_meas _)
    have mA : Measurable fun w => bel h w * ∑ j ∈ range m, ENNReal.ofReal (T.due S β ((t + 1 + j : ℕ) + 1) w) := (bel_meas h).mul (Finset.measurable_sum _ fun j _ => Body.due_meas _)
    have e3 : ∫⁻ w, bel h w * ∑ j ∈ range (m + 1), ENNReal.ofReal (T.due S β ((t + j : ℕ) + 1) w) = (∫⁻ w, bel h w * ENNReal.ofReal (T.due S β (t + 1) w)) + ∫⁻ w, bel h w * ∑ j ∈ range m, ENNReal.ofReal (T.due S β ((t + 1 + j : ℕ) + 1) w) := by
      rw [← lintegral_add_left md]
      refine lintegral_congr fun w => ?_
      have e4 : ∑ j ∈ range m, ENNReal.ofReal (T.due S β ((t + (j + 1) : ℕ) + 1) w) = ∑ j ∈ range m, ENNReal.ofReal (T.due S β ((t + 1 + j : ℕ) + 1) w) := sum_congr rfl fun j _ => by rw [show t + (j + 1) = t + 1 + j by ring]
      rw [sum_range_succ', e4, add_zero, add_comm, mul_add]
    have e5 : ∫⁻ w, bel h w * R w = (r + 1 : ℕ) * ∫⁻ w, bel h w * ∑ j ∈ range m, ENNReal.ofReal (T.due S β ((t + 1 + j : ℕ) + 1) w) := by
      rw [← lintegral_const_mul _ mA]; exact lintegral_congr fun w => by rw [hR]; ring
    rw [e0]
    simp only [lost_stretch, ← mid_mul]
    rw [mid_int _ m3]
    calc _ ≤ mid fun l => ((r + 1 : ℕ) * ENNReal.ofReal (T.score (t + 1) h (D.E *ᵥ σ t h l) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * R w) := mid_mono each
      _ = (r + 1 : ℕ) * ENNReal.ofReal ((lot fun l => T.score (t + 1) h (D.E *ᵥ σ t h l)) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * R w := by
          rw [mid_add, mid_const, mid_mul, Body.mid_lot fun l => add_nonneg (sc l) (by positivity), lot_add, lot_const]
      _ ≤ (r + 1 : ℕ) * (ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * ENNReal.ofReal (T.due S β (t + 1) w)) + ∫⁻ w, bel h w * R w := by
          refine add_le_add (mul_le_mul_right ((ENNReal.ofReal_le_ofReal (add_le_add (hf t h) le_rfl)).trans ?_) _) le_rfl
          have h6 := Body.act (D := T) hJ hβ0 hβ h hle t
          rwa [eE] at h6
      _ = _ := by rw [e3, e5]; ring

/-- **THE UPPER SIDE.** The body's acts may cost, and may tell on the paid place only later. An agent that lives in stretches loses over `N` acts, wherever it starts, no more than `r + 1` times what a body with free acts may lose in as many acts as there are stretches (`Body.due`, `FullBeliefAny.fair_loses`). -/
theorem loses [Nonempty k] {h₀ : St k} {c : ℕ → ℝ} (hc : Fades D.H D.L (r + 1) c) {β : ℝ} (hβ : ∀ ω, (D.as hc.one).κ ω ⬝ᵥ spr h₀ *ᵥ (D.as hc.one).κ ω ≤ β) (hσ : ∀ t l, Measurable fun h => σ t h l)
    (hf : (D.as hc.one).Fair fun t h l => D.E *ᵥ σ t h l) {N m : ℕ} (hN : N ≤ m * (r + 1)) (q x₀) :
    ∫⁻ w, bel h₀ w * D.lost r σ N 0 0 q x₀ w h₀ ≤ (r + 1 : ℕ) * ∫⁻ w, bel h₀ w * ∑ j ∈ range m, ENNReal.ofReal ((D.as hc.one).due (spr h₀) β (j + 1) w) := by
  refine (lintegral_mono fun w => mul_le_mul_right (lost_mono hN 0 0 q x₀ w h₀) _).trans ?_
  simpa using loses_from (spr_pos h₀) hc hβ hσ hf m 0 q x₀ h₀ fun _ => le_rfl

/-! ### Agents -/

/-- **Take for `v` the mean and a stray by lot, by a root of what isn't known.** It is told the moves, the pay's chance and the prior; not `N`, nor what is kicked, nor any weights. -/
noncomputable def coin (_ : ℕ) (h : St k) (ε : k → Bool) : k → ℝ := h.1 + h.2.1 *ᵥ fun j => sgn (ε j)

lemma coin_meas (t : ℕ) (ε : k → Bool) : Measurable fun h : St k => coin t h ε :=
  measurable_fst.add (meas_mulVec (measurable_subtypeVal.comp measurable_snd) measurable_const)

variable {n : ℕ} {c : ℕ → ℝ} (hc : ∑ j ∈ range n, c j = 1)

lemma coin_fair : (D.as hc).Fair fun t h ε => D.E *ᵥ coin t h ε := by
  have h := (D.as hc).coin_fair
  have e : (D.as hc).coin = fun t h ε => D.E *ᵥ coin t h ε := by funext t h ε; rw [Body.coin, as_E]; rfl
  rwa [e] at h

/-- The best by the one price, out of the coins and any others, with no lots. It is told how the kicks fall, and the weights. -/
noncomputable def best {X : Type*} [Fintype X] (more : X → ℕ → St k → k → ℝ) (t : ℕ) (h : St k) (l : Unit) : k → ℝ := D.E⁻¹ *ᵥ (D.as hc).best (fun x t h => D.E *ᵥ more x t h) t h l

lemma best_meas {X : Type*} [Fintype X] {more : X → ℕ → St k → k → ℝ} (hm : ∀ x t, Measurable (more x t)) (t l) : Measurable fun h => best (D := D) hc more t h l :=
  meas_mulVec measurable_const (Body.best_meas (fun x t => meas_mulVec measurable_const (hm x t)) t l)

lemma best_fair {X : Type*} [Fintype X] {more : X → ℕ → St k → k → ℝ} (hm : ∀ x t, Measurable (more x t)) : (D.as hc).Fair fun t h l => D.E *ᵥ best (D := D) hc more t h l := by
  have h := Body.best_fair (D := D.as hc) (more := fun x t h => D.E *ᵥ more x t h) fun x t => meas_mulVec measurable_const (hm x t)
  have e : ((D.as hc).best fun x t h => D.E *ᵥ more x t h) = fun t h l => D.E *ᵥ best (D := D) hc more t h l := by
    funext t h l; rw [best, mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec]
  rwa [e] at h

/-! ### What the kicks of a stretch tell -/

/-- Each act's kick by itself, carried on. -/
lemma shook_sq (n) : ∀ (c : ℕ → ℝ) (y : s → ℝ), (lot fun ω => (y ⬝ᵥ D.shook c n ω) ^ 2) = ∑ j : Fin n, lot fun o => (y ⬝ᵥ D.carry (fun l => c (j + l)) (n - j) *ᵥ D.κ o) ^ 2 := by
  induction n with
  | zero => intro c y; simp [Slow.shook, lot]
  | succ n ih =>
    intro c y
    have h1 : ∀ o, (lot fun ω => (y ⬝ᵥ D.shook c (n + 1) (Fin.cons o ω)) ^ 2) = (y ⬝ᵥ D.carry c (n + 1) *ᵥ D.κ o) ^ 2 + lot fun ω => (y ⬝ᵥ D.shook (fun j => c (j + 1)) n ω) ^ 2 := fun o => by
      set a := y ⬝ᵥ D.carry c (n + 1) *ᵥ D.κ o with ha
      have h2 : ∀ ω, (y ⬝ᵥ D.shook c (n + 1) (Fin.cons o ω)) ^ 2 = (a ^ 2 + (2 * a) * (y ⬝ᵥ D.shook (fun j => c (j + 1)) n ω)) + (y ⬝ᵥ D.shook (fun j => c (j + 1)) n ω) ^ 2 := fun ω => by
        rw [shook_succ, Fin.cons_zero, Fin.tail_cons, dotProduct_add, ← ha]; ring
      have h3 : (lot fun ω => y ⬝ᵥ D.shook (fun j => c (j + 1)) n ω) = 0 := by rw [lot, ← mul_sum, ← dotProduct_sum, shook_even]; simp
      simp only [h2]
      rw [lot_add, lot_add, lot_const, lot_mul, h3]; ring
    rw [lot_cons]
    simp only [h1]
    rw [lot_add, lot_const, ih, Fin.sum_univ_succ]
    congr 1
    · simp
    · refine sum_congr rfl fun j _ => ?_
      have h1 : n + 1 - (j.succ : ℕ) = n - j := by simp
      have h2 : (fun l => c ((j.succ : ℕ) + l)) = fun l => c (j + l + 1) := by funext l; congr 1; simp; ring
      rw [h1, h2]

/-- What a stretch's kicks tell of `x`. -/
theorem kicks_tell (x : k → ℝ) : x ⬝ᵥ (D.as hc).W *ᵥ x = ∑ j : Fin n, lot fun o => (D.Hᵀ *ᵥ x ⬝ᵥ D.carry (fun l => c (j + l)) (n - j) *ᵥ D.κ o) ^ 2 := by
  rw [Body.W_form, ← shook_sq]
  congr 1; funext ω
  change (x ⬝ᵥ D.H *ᵥ D.shook c n ω) ^ 2 = _
  rw [dotProduct_mulVec, ← mulVec_transpose]

/-- **The kicks tell of every direction just where the body, under its rule, carries some kick into every paid place**, at once or later. -/
theorem reached : (D.as (fades D.H D.L D.hold).one).W.PosDef ↔ ∀ x : k → ℝ, x ≠ 0 → ∃ i o, x ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o) ≠ 0 := by
  set r := Fintype.card s with hr
  set c : ℕ → ℝ := fun j => D.L.charpoly.coeff j / (1 - D.L).det with hcd
  have hc := (fades D.H D.L D.hold).one
  have cr : c r ≠ 0 := by
    have h1 : D.L.charpoly.coeff r = 1 := by
      have := (Matrix.charpoly_monic D.L).coeff_natDegree
      rwa [Matrix.charpoly_natDegree_eq_dim] at this
    rw [hcd]; simp only [h1]; exact div_ne_zero one_ne_zero D.hold.ne_zero
  have flip : ∀ (x : k → ℝ) i o, x ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o) = (D.Hᵀ *ᵥ x) ⬝ᵥ D.L ^ i *ᵥ D.κ o := fun x i o => by rw [dotProduct_mulVec, ← mulVec_transpose]
  have ex : ∀ (y : s → ℝ) (d : ℕ → ℝ) m o, y ⬝ᵥ D.carry d m *ᵥ D.κ o = ∑ l ∈ range m, d l * (y ⬝ᵥ D.L ^ l *ᵥ D.κ o) := fun y d m o => by
    rw [Slow.carry, sum_mulVec, dotProduct_sum]; exact sum_congr rfl fun l _ => by rw [smul_mulVec, dotProduct_smul, smul_eq_mul]
  have W0 : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ (D.as hc).W *ᵥ x := fun x => by rw [Body.W_form]; exact lot_nonneg fun _ => sq_nonneg _
  constructor
  · intro hW x hx
    by_contra hno
    simp only [not_exists, not_not] at hno
    have h1 : 0 < x ⬝ᵥ (D.as hc).W *ᵥ x := by simpa only [star_trivial] using hW.dotProduct_mulVec_pos hx
    rw [kicks_tell] at h1
    refine h1.ne' (sum_eq_zero fun j _ => ?_)
    have h2 : ∀ o, D.Hᵀ *ᵥ x ⬝ᵥ D.carry (fun l => c (j + l)) (r + 1 - j) *ᵥ D.κ o = 0 := fun o => by
      rw [ex]; exact sum_eq_zero fun l _ => by rw [← flip, hno, mul_zero]
    exact (congrArg lot (funext fun o => (congrArg (· ^ 2) (h2 o)).trans (zero_pow two_ne_zero))).trans (lot_const 0)
  · intro h
    refine PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
    · rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, Body.W_symm]
    rw [star_trivial]
    refine lt_of_le_of_ne (W0 x) fun h0 => ?_
    obtain ⟨i, o, h1⟩ := h x hx
    rw [flip] at h1
    refine h1 ?_
    rw [kicks_tell] at h0
    have h2 := (sum_eq_zero_iff_of_nonneg fun j _ => lot_nonneg fun _ => sq_nonneg _).1 h0.symm
    have h3 : ∀ j : ℕ, j < r + 1 → ∑ l ∈ range (r + 1 - j), c (j + l) * (D.Hᵀ *ᵥ x ⬝ᵥ D.L ^ l *ᵥ D.κ o) = 0 := fun j hj => by
      have h4 := h2 ⟨j, hj⟩ (mem_univ _)
      have h5 := (sum_eq_zero_iff_of_nonneg fun o _ => mul_nonneg (by positivity) (sq_nonneg _)).1 h4 o (mem_univ _)
      have h6 : (1 / (Fintype.card O : ℝ)) ≠ 0 := by positivity
      have h7 := pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 h5).resolve_left h6)
      rwa [ex] at h7
    have h4 : ∀ i, i < r + 1 → D.Hᵀ *ᵥ x ⬝ᵥ D.L ^ i *ᵥ D.κ o = 0 := fun i => by
      induction i using Nat.strong_induction_on with
      | _ i ih =>
        intro hi
        have h5 := h3 (r - i) (by omega)
        rw [show r + 1 - (r - i) = i + 1 by omega, sum_range_succ, show r - i + i = r by omega, sum_eq_zero fun l hl => by rw [ih l (mem_range.1 hl) (by have := mem_range.1 hl; omega), mul_zero], zero_add] at h5
        exact (mul_eq_zero.1 h5).resolve_left cr
    have back : ∀ i, D.Hᵀ *ᵥ x ⬝ᵥ D.L ^ i *ᵥ D.κ o = D.κ o ⬝ᵥ D.Lᵀ ^ i *ᵥ (D.Hᵀ *ᵥ x) := fun i => by
      rw [dotProduct_mulVec, ← mulVec_transpose, transpose_pow, dotProduct_comm]
    have one : ∀ v : s → ℝ, vecMulVec (D.κ o) (D.κ o) *ᵥ v = (D.κ o ⬝ᵥ v) • D.κ o := fun v => by rw [vecMulVec_mulVec]; simp
    have h6 := LinearFloor.reach D.L (vecMulVec (D.κ o) (D.κ o)) (D.Hᵀ *ᵥ x) (fun i hi => by rw [one, ← back, h4 i (by omega), zero_smul]) i
    rw [one] at h6
    rw [back]
    rcases smul_eq_zero.1 h6 with h7 | h7
    · exact h7
    · rw [h7, zero_dotProduct]

/-! ### In order -/

section Order
variable [Nonempty k] {h₀ : St k} {c : ℕ → ℝ} (hc : Fades D.H D.L (r + 1) c) (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : (D.as hc.one).Fair fun t h l => D.E *ᵥ σ t h l) (hμ : h₀.1 = 0)
include hσ hf hμ

/-- **`√N` a direction in every body here**, with the constant: `3 Y √(r + 1) √(Σ c²)` for `3 Y`. No kick is needed, nor that the body be steady by itself. -/
theorem root {β : ℝ} (hβ : ∀ ω, (D.as hc.one).κ ω ⬝ᵥ spr h₀ *ᵥ (D.as hc.one).κ ω ≤ β) (N : ℕ) (q x₀) :
    ∫⁻ w, bel h₀ w * D.lost r σ N 0 0 q x₀ w h₀ ≤ ENNReal.ofReal (2 * (D.as hc.one).much β (4 * (Fintype.card k + 1)) h₀ ^ 2 * (3 * D.Y * Fintype.card k * √((r + 1) * (∑ j ∈ range (r + 1), c j ^ 2) * (N + r + 1)))) := by
  have hN : N ≤ (N / (r + 1) + 1) * (r + 1) := by have := Nat.lt_div_mul_add (a := N) (Nat.succ_pos r); rw [Nat.add_mul, one_mul]; exact this.le
  have β0 : 0 ≤ β := (form_nonneg (spr_pos h₀) _).trans (hβ (Classical.arbitrary _))
  have hY := D.hY
  set ν := ∑ j ∈ range (r + 1), c j ^ 2 with hν
  have ν0 : 0 ≤ ν := sum_nonneg fun _ _ => sq_nonneg _
  refine (loses hc hβ hσ hf hN q x₀).trans ((mul_le_mul_right (Body.dues_root hμ β0 _) _).trans ?_)
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  refine ENNReal.ofReal_le_ofReal ?_
  set m : ℕ := N / (r + 1) + 1 with hm
  have h1 : (r + 1 : ℝ) * m ≤ N + r + 1 := by
    have : (r + 1) * m ≤ N + r + 1 := by rw [hm, mul_add, mul_one]; have := Nat.mul_div_le N (r + 1); omega
    exact_mod_cast this
  have h2 : (r + 1 : ℝ) * (√ν * √m) ≤ √((r + 1) * ν * (N + r + 1)) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [mul_pow, mul_pow, Real.sq_sqrt ν0, Real.sq_sqrt (Nat.cast_nonneg _)]
    calc _ = (r + 1) * ν * ((r + 1) * m) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h1 (by positivity)
  have eY : (D.as hc.one).Y = √ν * D.Y := rfl
  rw [eY]; push_cast
  calc _ = 2 * (D.as hc.one).much β (4 * (Fintype.card k + 1)) h₀ ^ 2 * (3 * D.Y * Fintype.card k * ((r + 1) * (√ν * √m))) := by ring
    _ ≤ _ := by gcongr

/-- **A log where the kicks tell of every direction** (`reached`). -/
theorem log (kicked : (D.as hc.one).W.PosDef) : ∃ C : ℝ, ∀ (N : ℕ) q x₀, 0 < N → ∫⁻ w, bel h₀ w * D.lost r σ N 0 0 q x₀ w h₀ ≤ ENNReal.ofReal (C * (1 + Real.log N)) := by
  set T := D.as hc.one with hT
  obtain ⟨β, hβ⟩ := T.some_reach h₀
  have β0 : 0 ≤ β := (form_nonneg (spr_pos h₀) _).trans (hβ (Classical.arbitrary _))
  obtain ⟨l0, hl⟩ := low T.E_pos
  obtain ⟨c0, hW⟩ := low kicked
  set a := 2 * T.much β (4 * (Fintype.card k + 1)) h₀ ^ 2 * (4 * T.Y ^ 2 * ∑ j, T.E j j / (T.W⁻¹).trace⁻¹) with ha
  have a0 : 0 ≤ a := by have := sum_nonneg fun j (_ : j ∈ univ) => div_nonneg (T.E_nn j) c0.le; positivity
  refine ⟨(r + 1) * a, fun N q x₀ hN => ?_⟩
  have hm : N ≤ N * (r + 1) := Nat.le_mul_of_pos_right _ (Nat.succ_pos r)
  refine (loses hc hβ hσ hf hm q x₀).trans ((mul_le_mul_right (Body.dues_apart hμ β0 (A := univ) (c := fun _ => (T.W⁻¹).trace⁻¹) (l := fun _ => (T.E⁻¹).trace⁻¹) (fun _ _ => c0) hW (fun _ => l0) hl _) _).trans ?_)
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [compl_univ, sum_empty, mul_zero, add_zero, ha]; push_cast
  exact le_of_eq (by ring)

/-- **`N^(1/4)` where the kicks tell of all directions but one**, or there are no others. -/
theorem quarter (j₀ : k) {b : ℝ} (hb : 0 < b) (hW : ∀ x : k → ℝ, b * ∑ j ∈ univ.erase j₀, x j ^ 2 ≤ x ⬝ᵥ (D.as hc.one).W *ᵥ x) : ∃ C : ℝ, ∀ (N : ℕ) q x₀, 0 < N → ∫⁻ w, bel h₀ w * D.lost r σ N 0 0 q x₀ w h₀ ≤ ENNReal.ofReal (C * (N : ℝ) ^ (1 / 4 : ℝ)) := by
  set T := D.as hc.one with hT
  obtain ⟨β, hβ⟩ := T.some_reach h₀
  have β0 : 0 ≤ β := (form_nonneg (spr_pos h₀) _).trans (hβ (Classical.arbitrary _))
  obtain ⟨l0, hl⟩ := low T.E_pos
  set l := (T.E⁻¹).trace⁻¹ with hl'
  have hE : ∀ x : k → ℝ, l * x j₀ ^ 2 ≤ x ⬝ᵥ T.E *ᵥ x := fun x => (single_le_sum (f := fun j => l * x j ^ 2) (fun j _ => mul_nonneg l0.le (sq_nonneg _)) (mem_univ j₀)).trans (hl x)
  set G := 2 * T.much β (6 * (Fintype.card k + 1)) h₀ ^ 2 * T.blur b h₀ with hG
  set a := 8 * T.Y ^ 2 / b * ∑ j ∈ univ.erase j₀, T.E j j with ha
  set d := 115 * T.Y * √T.Y * T.E j₀ j₀ / (√l * √((T.E * spr h₀ * T.E) j₀ j₀)) with hd
  have hY := T.hY
  have G0 : 0 ≤ G := by
    have := Body.out_nn (D := T) h₀ (S := 1) PosDef.one
    rw [hG, Body.blur]; positivity
  have a0 : 0 ≤ a := mul_nonneg (by positivity) (sum_nonneg fun j _ => T.E_nn j)
  refine ⟨(r + 1) * (G * (5 * a + d)), fun N q x₀ hN => ?_⟩
  have hm : N ≤ N * (r + 1) := Nat.le_mul_of_pos_right _ (Nat.succ_pos r)
  refine (loses hc hβ hσ hf hm q x₀).trans ((mul_le_mul_right (Body.dues_lone hμ β0 j₀ hb hW l0 hE _) _).trans ?_)
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  refine ENNReal.ofReal_le_ofReal ?_
  have N0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have N1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  set y := (N : ℝ) ^ (1 / 4 : ℝ) with hy
  have y1 : 1 ≤ y := Real.one_le_rpow N1 (by norm_num)
  have e1 : √√(N : ℝ) = y := by rw [hy, Real.sqrt_eq_rpow, Real.sqrt_eq_rpow, ← Real.rpow_mul N0.le]; norm_num
  have e2 : Real.log N ≤ 4 * y := by
    have h1 := Real.log_le_sub_one_of_pos (by linarith : 0 < y)
    rw [hy, Real.log_rpow N0, ← hy] at h1; linarith
  rw [e1]; push_cast
  calc (r + 1 : ℝ) * (G * (a * (1 + Real.log N) + d * y)) ≤ (r + 1) * (G * (a * (5 * y) + d * y)) := by gcongr; linarith
    _ = _ := by ring
end Order
end Life


/-! ### Where the rule comes from, and what an act lacks -/

section Settled
variable (P : Moves s u) (Z : Matrix s s ℝ)

/-- **What the settled rule is**, for `x' = A x + B a + κ` paid `x' · Hᵀ v - x' · Q x' / 2 - a · R a / 2`: `Z` solves the settled Riccati equation, `K` and `M` come from it. -/
structure Settled (P : Moves s u) (Z : Matrix s s ℝ) (D : Slow s u k O) : Prop where
  symm : Zᵀ = Z
  A : D.A = P.A
  B : D.B = P.B
  M : D.M = P.R + P.Bᵀ * (P.Q + Z) * P.B
  K : D.K = D.M⁻¹ * (P.Bᵀ * (P.Q + Z) * P.A)
  keeps : Z = P.Aᵀ * (P.Q + Z) * P.A - P.Aᵀ * (P.Q + Z) * P.B * D.K

variable {P Z} {D : Slow s u k O}

/-- What a place is worth yet, by the settled rule, to who is told `w`. -/
noncomputable def Slow.worth (D : Slow s u k O) (Z : Matrix s s ℝ) (w : k → ℝ) (x : s → ℝ) : ℝ := x ⬝ᵥ D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w)) - x ⬝ᵥ Z *ᵥ x / 2

/-- **What an act lacks, exactly**: for any act, at any place, what it pays and what the place it comes to is worth yet is what the place was worth, and `v · E v / 2` less what the kicks cost, less a square of act less best act. So over a life, only by telescoping, `lacks` summed is what any agent earns less than the settled rule told `w`, but for where they end. -/
theorem one_act (h : Settled P Z D) (w : k → ℝ) (x : s → ℝ) (a : u → ℝ) :
    (lot fun o => P.pays (D.Hᵀ *ᵥ w) a (D.A *ᵥ x + D.B *ᵥ a + D.κ o) + D.worth Z w (D.A *ᵥ x + D.B *ᵥ a + D.κ o)) =
      D.worth Z w x + (w ⬝ᵥ D.E *ᵥ w - lot fun o => D.κ o ⬝ᵥ (P.Q + Z) *ᵥ D.κ o) / 2 - D.lacks w x a := by
  set S := P.Q + Z with hS
  have sS : Sᵀ = S := by rw [hS, transpose_add, P.hQ, h.symm]
  let P' : Moves s u := ⟨P.A, P.B, S, P.R, sS, P.hR⟩
  set v := (1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w) with hv
  have S0 : P'.S 0 = S := by rw [Moves.S, Moves.ric, add_zero]
  have M0 : P'.M 0 = D.M := by rw [Moves.M, S0, h.M]
  have ric1 : P'.ric 1 = Z := by
    have e : P'.ric 1 = P.Aᵀ * (S + 0) * P.A - P.Aᵀ * (S + 0) * P.B * (P.R + P.Bᵀ * (S + 0) * P.B)⁻¹ * (P.Bᵀ * (S + 0) * P.A) := rfl
    rw [e, add_zero, ← h.M, Matrix.mul_assoc _ D.M⁻¹, ← h.K]; exact h.keeps.symm
  have sM : D.M⁻¹ᵀ = D.M⁻¹ := by rw [transpose_nonsing_inv, D.M_symm]
  have lead1 : P'.lead 1 = D.Lᵀ := by
    have e : P'.lead 1 = P.Aᵀ * (1 + (0 : Matrix s s ℝ)) - P.Aᵀ * P'.S 0 * P.B * (P'.M 0)⁻¹ * (P.Bᵀ * (1 + (0 : Matrix s s ℝ))) := rfl
    rw [e, S0, M0, Slow.L, h.K, ← hS, h.A, h.B]
    simp only [add_zero, Matrix.mul_one, transpose_sub, transpose_mul, sM, sS, transpose_transpose, Matrix.mul_assoc]
  have best0 : P'.best 0 x v = D.act w x := by
    have e : P'.best 0 x v = (P'.M 0)⁻¹ *ᵥ (P.Bᵀ *ᵥ ((1 + 0 : Matrix s s ℝ) *ᵥ v - P'.S 0 *ᵥ (P.A *ᵥ x))) := rfl
    rw [e, S0, M0, Slow.act, Slow.G, h.K, ← hS, h.B, hv, add_zero, one_mulVec]
    simp only [ mulVec_sub, mulVec_mulVec, Matrix.mul_assoc]
  have C0 : v ⬝ᵥ P'.C 0 *ᵥ v = w ⬝ᵥ D.E *ᵥ w := by
    have e : P'.C 0 = (P.Bᵀ * (1 + (0 : Matrix s s ℝ)))ᵀ * (P'.M 0)⁻¹ * (P.Bᵀ * (1 + (0 : Matrix s s ℝ))) := rfl
    have e1 : D.G *ᵥ w = D.M⁻¹ *ᵥ (P.Bᵀ *ᵥ v) := by rw [Slow.G, hv, h.B]; simp only [mulVec_mulVec]
    rw [e, M0, add_zero, Matrix.mul_one, D.E_form, e1, mulVec_mulVec _ D.M, mul_nonsing_inv _ D.M_unit, one_mulVec, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec v, vecMul_transpose, dotProduct_comm]
  have sq := P'.square 0 (by rw [M0]; exact D.M_unit) x v a
  have l0 : P'.lead 0 = 0 := rfl
  rw [S0, l0, add_zero, one_mulVec, M0, best0, C0, lead1, ric1] at sq
  change (P.A *ᵥ x + P.B *ᵥ a) ⬝ᵥ v - (P.A *ᵥ x + P.B *ᵥ a) ⬝ᵥ S *ᵥ (P.A *ᵥ x + P.B *ᵥ a) / 2 - a ⬝ᵥ P.R *ᵥ a / 2 = _ at sq
  rw [← h.A, ← h.B] at sq
  set y := D.A *ᵥ x + D.B *ᵥ a with hy
  have vv : D.Hᵀ *ᵥ w + D.Lᵀ *ᵥ v = v := by
    have h1 : (1 - D.L)ᵀ *ᵥ v = D.Hᵀ *ᵥ w := by rw [hv, mulVec_mulVec, mul_nonsing_inv _ (by rw [det_transpose]; exact D.hold), one_mulVec]
    rw [← h1, transpose_sub, transpose_one, sub_mulVec, one_mulVec]; abel
  have each : ∀ o, P.pays (D.Hᵀ *ᵥ w) a (y + D.κ o) + D.worth Z w (y + D.κ o) = (y ⬝ᵥ v - y ⬝ᵥ S *ᵥ y / 2 - a ⬝ᵥ P.R *ᵥ a / 2) + D.κ o ⬝ᵥ (v - S *ᵥ y) + (-1 / 2) * (D.κ o ⬝ᵥ S *ᵥ D.κ o) := fun o => by
    have e1 : P.pays (D.Hᵀ *ᵥ w) a (y + D.κ o) + D.worth Z w (y + D.κ o) = (y + D.κ o) ⬝ᵥ v - (y + D.κ o) ⬝ᵥ S *ᵥ (y + D.κ o) / 2 - a ⬝ᵥ P.R *ᵥ a / 2 := by
      have e0 : (y + D.κ o) ⬝ᵥ v = (y + D.κ o) ⬝ᵥ (D.Hᵀ *ᵥ w) + (y + D.κ o) ⬝ᵥ (D.Lᵀ *ᵥ v) := by rw [← dotProduct_add, vv]
      rw [e0, Moves.pays, Slow.worth, ← hv, hS, add_mulVec, dotProduct_add (y + D.κ o)]; ring
    rw [e1, mulVec_add, add_dotProduct y _ v, dotProduct_add (y + D.κ o), add_dotProduct y _ (S *ᵥ y), add_dotProduct y _ (S *ᵥ D.κ o), Moves.swap sS y (D.κ o), dotProduct_sub]; ring
  have k0 : (lot fun o => D.κ o ⬝ᵥ (v - S *ᵥ y)) = 0 := by rw [lot, ← mul_sum, ← sum_dotProduct, D.even]; simp
  simp only [each]
  rw [lot_add, lot_add, lot_const, k0, lot_mul, sq, Slow.worth, ← hv, Slow.lacks]; ring
end Settled

end Delayed

/-! ### The floor, for a rule asked at some acts only -/

namespace Delayed
open Ladder LossyMemory NearBest LinearBody
open Gait hiding life
open LinearFloor hiding Asks loss lost Felt drift best_sub loss_cont level_act strays_step strays level_floor level_root

/-- **A rule to be measured by**: with `n` acts to go it does `T n v - K n x`, and a stray costs by `M n`. -/
structure Rule (k u : Type*) where
  K : ℕ → Matrix u k ℝ
  T : ℕ → Matrix u k ℝ
  M : ℕ → Matrix u u ℝ

section Floor
open MeasureTheory
variable {k u X H : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] [Fintype X]

namespace Rule
variable (U : Rule k u)
noncomputable def best (n : ℕ) (x v : k → ℝ) : u → ℝ := U.T n *ᵥ v - U.K n *ᵥ x
/-- What it leaves of a place. -/
def left (D : Moves k u) (n : ℕ) : Matrix k k ℝ := D.A - D.B * U.K n
lemma goes (D : Moves k u) (n) (x v : k → ℝ) : D.A *ᵥ x + D.B *ᵥ U.best n x v = U.left D n *ᵥ x + (D.B * U.T n) *ᵥ v := by
  simp only [best, left, sub_mulVec, mulVec_sub, mulVec_mulVec]; abel
end Rule

variable {D : Moves k u} {U : Rule k u} {χ : Kicks k X} {G : (k → ℝ) → (u → ℝ) → ℝ} {b : H → k → ℝ} {nx : H → (u → ℝ) → X × Bool → H} {Y : ℝ}
variable {m : ℕ} {f : Fin m × Bool → k → ℝ} {E : Matrix k k ℝ} {c : k → ℝ} {ρ : ℝ}

lemma best_sub (n) (x v v' : k → ℝ) : U.best n x v - U.best n x v' = U.T n *ᵥ (v - v') := by simp only [Rule.best, mulVec_sub]; abel

/-- What an act lacks by it. -/
noncomputable def loss (U : Rule k u) (b : H → k → ℝ) (v : k → ℝ) (n : ℕ) (h : H) (a : u → ℝ) : ℝ := (a - U.best n (b h) v) ⬝ᵥ U.M n *ᵥ (a - U.best n (b h) v) / 2

lemma loss_cont (n) (h : H) (a) : Continuous fun t => loss U b (world f c ρ t) n h a := by
  have := world_cont (f := f) (c := c) (ρ := ρ); unfold loss Rule.best; fun_prop

/-- In the mean over the worlds of `Planes`. -/
noncomputable def lost (D : Moves k u) (U : Rule k u) (χ : Kicks k X) (G : (k → ℝ) → (u → ℝ) → ℝ) (b : H → k → ℝ) (nx : H → (u → ℝ) → X × Bool → H) (f : Fin m × Bool → k → ℝ) (c : k → ℝ) (ρ : ℝ) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) : ℝ :=
  ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (fun n h => loss U b (world f c ρ t) n h (σ n h)) N h₀ ∂even m

/-- `q n j` reads the act's guess of `v` along `f j`, and strays there cost at least `γ`. -/
structure Asks (U : Rule k u) (f : Fin m × Bool → k → ℝ) (q : ℕ → Fin m × Bool → u → ℝ) (γ : ℝ) : Prop where
  reads : ∀ n i j, q n i ⬝ᵥ U.T n *ᵥ f j = if i = j then 1 else 0
  costs : ∀ n (e : u → ℝ), γ * ∑ j, (q n j ⬝ᵥ e) ^ 2 ≤ e ⬝ᵥ U.M n *ᵥ e

/-- **One act, on worlds that are worth the same.** Of all it has been told only `shown` counts: how far it landed from the best place. That going there tells is not in it. Any body, any agent. -/
theorem level_act (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (P : Planes E f c) {q : ℕ → Fin m × Bool → u → ℝ} {γ : ℝ} (hγ : 0 < γ) (A : Asks U f q γ) (σ : ℕ → H → u → ℝ) (r n : ℕ) (h₀ : H) :
    3 / 32 * γ * (m * Y) ^ 2 / (3 / 8 * (m * Y / ρ) ^ 2 + shown D χ G b nx E f c ρ σ (r + 1 + n) r h₀) ≤
      ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss U b (world f c ρ t) n h (σ n h)) (r + 1 + n) h₀ ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  set T := shown D χ G b nx E f c ρ σ (r + 1 + n) r h₀ with hT
  have T0 : 0 ≤ T := integral_nonneg fun t => toll_nn (ere_nn fun _ _ => strange_nn _ _ _) _ _
  set K := 3 / 8 * (m * Y / ρ) ^ 2 with hK
  have K0 : 0 < K := by positivity
  set d := 3 * m * Y ^ 2 / (2 * ρ ^ 2 * (K + T)) with hd
  have d0 : 0 < d := by positivity
  have dm : d * m ≤ 4 := by
    rw [hd, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    have : ρ ^ 2 * K = 3 / 8 * (m * Y) ^ 2 := by rw [hK]; field_simp
    nlinarith [mul_nonneg (sq_nonneg ρ) T0]
  obtain ⟨w, hw⟩ := point (mul_nonneg d0.le hm'.le) dm
  have hw' : (‖(w : ℂ) - 1‖ / √m) ^ 2 = d := by rw [div_pow, hw, Real.sq_sqrt hm'.le]; field_simp
  set α : H → (u → ℝ) → Fin m × Bool → ℝ := fun h a j => q r j ⬝ᵥ (a - U.best r (b h) c) / ρ with hα
  have αe : ∀ h a t j, α h a j - dir t j = q r j ⬝ᵥ (a - U.best r (b h) (world f c ρ t)) / ρ := fun h a t j => by
    have h1 := best_sub (U := U) r (b h) (world f c ρ t) c
    have h2 : q r j ⬝ᵥ U.T r *ᵥ (world f c ρ t - c) = ρ * dir t j := by
      rw [LinearFloor.world, add_sub_cancel_left, mulVec_smul, dotProduct_smul, mulVec_sum, dotProduct_sum]; simp [mulVec_smul, dotProduct_smul, A.reads]
    have h3 : a - U.best r (b h) (world f c ρ t) = (a - U.best r (b h) c) - U.T r *ᵥ (world f c ρ t - c) := by rw [← h1]; abel
    rw [h3, dotProduct_sub, h2, hα]; field_simp
  set I : (Fin m → Circle) → Fin m → H → (u → ℝ) → ℝ := fun t i h a => ρ ^ 4 * d / (12 * Y ^ 2) * ∑ x, χ.c x * off (spot f ρ (lands D χ (b h) a x)) t i with hI
  have I0 : ∀ t i h a, 0 ≤ I t i h a := fun t i h a => mul_nonneg (by positivity) (sum_nonneg fun x _ => mul_nonneg (χ.nn x) (off_nonneg _ _ _))
  have cI : ∀ i h a, Continuous fun t => I t i h a := fun i h a => continuous_const.mul (continuous_finsetSum _ fun x _ => continuous_const.mul (off_cont (spot f ρ (lands D χ (b h) a x)) i))
  have hV := world_cont (f := f) (c := c) (ρ := ρ)
  have cir : ∀ i, d / 2 ≤ 2 * ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => off (α h (σ n h)) t i) (r + 1 + n) h₀ ∂even m +
      d * (2 * ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => I t i h (σ n h)) (r + 1 + n) h₀ ∂even m) := fun i => by
    set A := fun t => toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => off (α h (σ n h)) t i) (r + 1 + n) h₀ with hA
    set B := fun t => toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => I t i h (σ n h)) (r + 1 + n) h₀ with hB
    have key : ∀ t, d / 2 ≤ (A t + A (turnBy i w * t)) + d * (B t + B (turnBy i w * t)) := fun t => by
      have h1 := pair_one (L := life D χ G b nx (world f c ρ t)) (L' := life D χ G b nx (world f c ρ (turnBy i w * t))) (σ := σ) rfl (e := fun h a => off (α h a) t i) (e' := fun h a => off (α h a) (turnBy i w * t) i)
        (i := fun h a => I t i h a) (i' := fun h a => I (turnBy i w * t) i h a) (D := d) d0.le (fun _ _ => off_nonneg _ _ _) (fun _ _ => off_nonneg _ _ _) (I0 t i) (I0 _ i)
        (fun h a p p' hp hp' => by
          have := har_sq hp hp' (x := √(off (α h a) t i)) (y := √(off (α h a) (turnBy i w * t) i))
          rw [Real.sq_sqrt (off_nonneg _ _ _), Real.sq_sqrt (off_nonneg _ _ _)] at this
          refine le_trans ?_ this
          rw [mul_comm]
          exact mul_le_mul_of_nonneg_left (by rw [← hw']; exact pow_le_pow_left₀ (by positivity) (turn_far _ _ _ _) 2) (har_nonneg hp hp'))
        (fun h a p p' hp hp' => by
          have := tells_level (D := D) (χ := χ) (G := G) (b := b) (nx := nx) (f := f) (c := c) hm hY hG hρ t i w h a hp hp'
          rwa [hw'] at this) r n h₀ 1 1 zero_le_one zero_le_one
      simp only [har] at h1
      change _ ≤ 1 * A t + 1 * A (turnBy i w * t) + d * (1 * B t + 1 * B (turnBy i w * t)) at h1
      linarith
    have cA : Continuous A := toll_cont hV σ (e := fun t => only r fun n h => off (α h (σ n h)) t i) (just_cont r fun _ _ => off_cont _ _) _ h₀
    have cB : Continuous B := toll_cont hV σ (e := fun t => ere r fun n h => I t i h (σ n h)) (ere_cont r fun _ _ => cI _ _ _) _ h₀
    have tc : Continuous fun t => turnBy i w * t := continuous_const.mul continuous_id
    have iA := fine cA
    have iB := fine cB
    have iA' : Integrable (fun t => A (turnBy i w * t)) (even m) := fine (cA.comp tc)
    have iB' : Integrable (fun t => B (turnBy i w * t)) (even m) := fine (cB.comp tc)
    have h1 : ∫ _, d / 2 ∂even m ≤ ∫ t, ((A t + A (turnBy i w * t)) + d * (B t + B (turnBy i w * t))) ∂even m :=
      integral_mono (integrable_const _) ((iA.add iA').add ((iB.add iB').const_mul d)) key
    rw [integral_add (f := fun t => A t + A (turnBy i w * t)) (g := fun t => d * (B t + B (turnBy i w * t))) (iA.add iA') ((iB.add iB').const_mul d), integral_const_mul, integral_add iA iA', integral_add iB iB',
      integral_mul_left_eq_self A (turnBy i w), integral_mul_left_eq_self B (turnBy i w)] at h1
    simp only [integral_const, probReal_univ, one_smul] at h1
    linarith
  have cA : ∀ i, Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => off (α h (σ n h)) t i) (r + 1 + n) h₀ := fun i => toll_cont hV σ (e := fun t => only r fun n h => off (α h (σ n h)) t i) (just_cont r fun _ _ => off_cont _ _) _ h₀
  have cB : ∀ i, Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => I t i h (σ n h)) (r + 1 + n) h₀ := fun i => toll_cont hV σ (e := fun t => ere r fun n h => I t i h (σ n h)) (ere_cont r fun _ _ => cI _ _ _) _ h₀
  have cL : Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss U b (world f c ρ t) n h (σ n h)) (r + 1 + n) h₀ := toll_cont hV σ (e := fun t => only r fun n h => loss U b (world f c ρ t) n h (σ n h)) (just_cont r fun _ _ => loss_cont _ _ _) _ h₀
  have h1 := sum_le_sum fun i (_ : i ∈ univ) => cir i
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, ← integral_finsetSum _ fun i _ => fine (cA i), ← integral_finsetSum _ fun i _ => fine (cB i), sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h1
  set Λ := ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss U b (world f c ρ t) n h (σ n h)) (r + 1 + n) h₀ ∂even m with hΛ
  have h2 : ∫ t, ∑ i, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => off (α h (σ n h)) t i) (r + 1 + n) h₀ ∂even m ≤ 2 / (γ * ρ ^ 2) * Λ := by
    rw [hΛ, ← integral_const_mul]
    refine integral_mono (fine (continuous_finsetSum _ fun i _ => cA i)) (fine (continuous_const.mul cL)) fun t => ?_
    simp only
    rw [← toll_sum, ← toll_mul]
    refine toll_mono (fun n h => ?_) _ _
    unfold only
    split_ifs with hn
    · subst hn
      have h3 := A.costs n (σ n h - U.best n (b h) (world f c ρ t))
      have h4 : ∑ i, off (α h (σ n h)) t i = (∑ j, (q n j ⬝ᵥ (σ n h - U.best n (b h) (world f c ρ t))) ^ 2) / ρ ^ 2 := by
        simp only [off, αe, div_pow, Fintype.sum_prod_type, Fintype.sum_bool, sum_div, add_div]
      rw [h4]; change _ ≤ 2 / (γ * ρ ^ 2) * (_ / 2); rw [div_le_iff₀ (by positivity)]
      calc _ = 1 / γ * (γ * ∑ j, (q n j ⬝ᵥ (σ n h - U.best n (b h) (world f c ρ t))) ^ 2) := by field_simp
        _ ≤ 1 / γ * _ := mul_le_mul_of_nonneg_left h3 (by positivity)
        _ = _ := by field_simp
    · simp
  have h3 : ∫ t, ∑ i, toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => I t i h (σ n h)) (r + 1 + n) h₀ ∂even m = ρ ^ 2 * d / (12 * Y ^ 2) * T := by
    rw [hT, shown, ← integral_const_mul]
    congr 1; funext t
    rw [← toll_sum, ← toll_mul]
    congr 1; funext n h
    unfold ere
    split_ifs
    · simp only [hI, ← mul_sum, strange]
      rw [sum_comm]; simp only [← mul_sum, off_spot hρ P]
      simp only [mul_sum]; refine sum_congr rfl fun x _ => ?_
      simp only [← mul_sum]; field_simp
    · simp
  rw [h3] at h1
  have h4 : d * (2 * (ρ ^ 2 * d / (12 * Y ^ 2) * T)) ≤ m * d / 4 := by
    have : 2 * (ρ ^ 2 * d / (12 * Y ^ 2) * T) = m / 4 * (T / (K + T)) := by rw [hd]; field_simp; ring
    rw [this]
    have h5 : T / (K + T) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
    have := mul_le_mul_of_nonneg_left h5 (by positivity : 0 ≤ d * (m / 4)); linarith
  have h6 : m * d / 4 ≤ 4 / (γ * ρ ^ 2) * Λ := by
    have : 2 * (2 / (γ * ρ ^ 2) * Λ) = 4 / (γ * ρ ^ 2) * Λ := by ring
    linarith
  have h7 := mul_le_mul_of_nonneg_left h6 (by positivity : 0 ≤ γ * ρ ^ 2 / 4)
  refine le_trans (le_of_eq ?_) (h7.trans (le_of_eq ?_))
  · rw [hd]; field_simp; ring
  · field_simp
/-- **How a push is felt in the planes from then on.** `Z n` weighs the place with `n` acts to go. `calm`: under the best acts it fades by `θ`. `push`: strays are felt no more than `κ` times what they cost. `free`: `ω` is what the kicks bring to the planes, an act. -/
structure Felt (D : Moves k u) (U : Rule k u) (χ : Kicks k X) (f : Fin m × Bool → k → ℝ) (Z : ℕ → Matrix k k ℝ) (θ κ ω : ℝ) : Prop where
  psd : ∀ n, (Z n).PosSemidef
  sees : ∀ n x, ∑ j, (f j ⬝ᵥ x) ^ 2 ≤ x ⬝ᵥ Z n *ᵥ x
  calm : ∀ n x, (U.left D n *ᵥ x) ⬝ᵥ Z n *ᵥ (U.left D n *ᵥ x) ≤ θ * (x ⬝ᵥ Z (n + 1) *ᵥ x)
  push : ∀ n e, (D.B *ᵥ e) ⬝ᵥ Z n *ᵥ (D.B *ᵥ e) ≤ κ * (e ⬝ᵥ U.M n *ᵥ e / 2)
  free : ∀ n, (Z n * χ.W).trace ≤ ω

/-- How far the best acts with `n` to come leave from `E v`, being there. 0 where `E v` is where they settle. -/
noncomputable def drift (D : Moves k u) (U : Rule k u) (E : Matrix k k ℝ) (n : ℕ) (v : k → ℝ) : k → ℝ := U.left D n *ᵥ (E *ᵥ v) + (D.B * U.T n) *ᵥ v - E *ᵥ v

variable {Z : ℕ → Matrix k k ℝ} {θ κ ω : ℝ}

/-- One act. -/
lemma strays_step (F : Felt D U χ f Z θ κ ω) (h0 : 0 ≤ θ) (h1 : θ < 1) (n) (h : H) (a : u → ℝ) (v : k → ℝ) :
    ∑ x, χ.c x * ((lands D χ (b h) a x - E *ᵥ v) ⬝ᵥ Z n *ᵥ (lands D χ (b h) a x - E *ᵥ v)) ≤
      (1 + θ) / 2 * ((b h - E *ᵥ v) ⬝ᵥ Z (n + 1) *ᵥ (b h - E *ᵥ v)) + (6 / (1 - θ) * (κ * loss U b v n h a + drift D U E n v ⬝ᵥ Z n *ᵥ drift D U E n v) + ω) := by
  have ht : 0 < 1 - θ := by linarith
  set e := a - U.best n (b h) v with he
  set y := D.B *ᵥ e + drift D U E n v with hy
  have h2 : ∀ x, lands D χ (b h) a x - E *ᵥ v = (U.left D n *ᵥ (b h - E *ᵥ v) + y) + χ.ε x := fun x => by
    have g := U.goes D n (b h) v
    have e1 : D.B *ᵥ a = D.B *ᵥ e + D.B *ᵥ U.best n (b h) v := by rw [← mulVec_add, he, sub_add_cancel]
    have e2 : D.A *ᵥ b h + D.B *ᵥ a = D.B *ᵥ e + (U.left D n *ᵥ b h + (D.B * U.T n) *ᵥ v) := by
      rw [e1, ← g]; abel
    rw [lands, e2, hy, drift, mulVec_sub (U.left D n)]; abel
  simp only [h2]
  have sZ : (Z n)ᵀ = Z n := by simpa [IsHermitian, conjTranspose_eq_transpose_of_trivial] using (F.psd n).1
  rw [kicked χ sZ]
  have a1 := young (F.psd n) (U.left D n *ᵥ (b h - E *ᵥ v)) y (s := (1 - θ) / 2) (by linarith)
  have a2 := young (F.psd n) (D.B *ᵥ e) (drift D U E n v) one_pos
  have a3 := F.calm n (b h - E *ᵥ v)
  have a4 := F.push n e
  have a5 := F.free n
  have nn : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ Z n *ᵥ x := fun x => by simpa using (F.psd n).dotProduct_mulVec_nonneg x
  have nn' : 0 ≤ (b h - E *ᵥ v) ⬝ᵥ Z (n + 1) *ᵥ (b h - E *ᵥ v) := by simpa using (F.psd (n + 1)).dotProduct_mulVec_nonneg (b h - E *ᵥ v)
  have b1 : (1 + (1 - θ) / 2) * ((U.left D n *ᵥ (b h - E *ᵥ v)) ⬝ᵥ Z n *ᵥ (U.left D n *ᵥ (b h - E *ᵥ v))) ≤ (1 + θ) / 2 * ((b h - E *ᵥ v) ⬝ᵥ Z (n + 1) *ᵥ (b h - E *ᵥ v)) := by
    refine (mul_le_mul_of_nonneg_left a3 (by linarith)).trans ?_
    rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (by nlinarith [sq_nonneg (1 - θ)]) nn'
  have b2 : (1 + 1 / ((1 - θ) / 2)) * (y ⬝ᵥ Z n *ᵥ y) ≤ 6 / (1 - θ) * (κ * loss U b v n h a + drift D U E n v ⬝ᵥ Z n *ᵥ drift D U E n v) := by
    have c1 : 1 + 1 / ((1 - θ) / 2) ≤ 3 / (1 - θ) := by rw [show 1 + 1 / ((1 - θ) / 2) = (3 - θ) / (1 - θ) by field_simp; ring]; gcongr; linarith
    refine (mul_le_mul_of_nonneg_right c1 (nn y)).trans ?_
    have c2 : y ⬝ᵥ Z n *ᵥ y ≤ 2 * (κ * loss U b v n h a + drift D U E n v ⬝ᵥ Z n *ᵥ drift D U E n v) := by
      change _ ≤ 2 * (κ * (e ⬝ᵥ U.M n *ᵥ e / 2) + _); rw [hy]; linarith
    refine (mul_le_mul_of_nonneg_left c2 (by positivity)).trans (le_of_eq ?_); ring
  linarith

/-- **Strays, all told.** How far from the best place an agent lands in the planes, over a life, is no more than its strays cost, what the kicks bring, where it began, and how the best acts themselves leave from there. -/
lemma strays (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (F : Felt D U χ f Z θ κ ω) (h0 : 0 ≤ θ) (h1 : θ < 1) (hκ : 0 ≤ κ) (hω : 0 ≤ ω) (hM : ∀ n, (U.M n).PosDef) (σ : ℕ → H → u → ℝ) (v : k → ℝ) (r : ℕ) : ∀ n h,
    toll (life D χ G b nx v) σ (ere r fun n h => strange D χ b E f v h (σ n h)) n h ≤
      2 / (1 - θ) * ((1 + θ) / 2 * ((b h - E *ᵥ v) ⬝ᵥ Z n *ᵥ (b h - E *ᵥ v)) + toll (life D χ G b nx v) σ (ere r fun n h => 6 / (1 - θ) * (κ * loss U b v n h (σ n h) + drift D U E n v ⬝ᵥ Z n *ᵥ drift D U E n v) + ω) n h) := by
  have ht : 0 < 1 - θ := by linarith
  have nn : ∀ n (x : k → ℝ), 0 ≤ x ⬝ᵥ Z n *ᵥ x := fun n x => by simpa using (F.psd n).dotProduct_mulVec_nonneg x
  have ln : ∀ n h, 0 ≤ loss U b v n h (σ n h) := fun n h => div_nonneg (by simpa [loss] using (hM n).posSemidef.dotProduct_mulVec_nonneg (σ n h - U.best n (b h) v)) zero_le_two
  have bn : ∀ n h, 0 ≤ 6 / (1 - θ) * (κ * loss U b v n h (σ n h) + drift D U E n v ⬝ᵥ Z n *ᵥ drift D U E n v) + ω := fun n h => by have := ln n h; have := nn n (drift D U E n v); positivity
  intro n
  induction n with
  | zero => intro h; simp only [toll, add_zero]; have := nn 0 (b h - E *ᵥ v); positivity
  | succ n ih =>
    intro h
    by_cases hr : r < n
    swap
    · -- nothing of it counts yet
      have z : ∀ e : ℕ → H → ℝ, ∀ n' ≤ n + 1, ∀ h, toll (life D χ G b nx v) σ (ere r e) n' h = 0 := fun e n' => by
        induction n' with
        | zero => exact fun _ _ => rfl
        | succ n' ih' => intro hn h; rw [toll]; simp only [ih' (by omega)]; rw [ere, ite_eq_right (by omega)]; simp
      rw [z _ _ le_rfl, z _ _ le_rfl]; have := nn (n + 1) (b h - E *ᵥ v); positivity
    · set a := σ n h with ha
      set S := ∑ x, χ.c x * ((lands D χ (b h) a x - E *ᵥ v) ⬝ᵥ Z n *ᵥ (lands D χ (b h) a x - E *ᵥ v)) with hS
      have e1 : ∀ e : ℕ → H → ℝ, ere r e n h = e n h := fun e => ite_eq_left hr
      have s1 : strange D χ b E f v h a ≤ S := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (F.sees n _) (χ.nn x)
      have s2 := strays_step (E := E) (b := b) F h0 h1 n h a v
      rw [← hS] at s2
      set R := ∑ o, (life D χ G b nx v).p h a o * toll (life D χ G b nx v) σ (ere r fun n h => 6 / (1 - θ) * (κ * loss U b v n h (σ n h) + drift D U E n v ⬝ᵥ Z n *ᵥ drift D U E n v) + ω) n (nx h a o) with hR
      have s3 : ∑ o, (life D χ G b nx v).p h a o * toll (life D χ G b nx v) σ (ere r fun n h => strange D χ b E f v h (σ n h)) n (nx h a o) ≤ 2 / (1 - θ) * ((1 + θ) / 2 * S + R) := by
        refine (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih (nx h a o)) ((life D χ G b nx v).nn h a o)).trans (le_of_eq ?_)
        have e2 := mean_kick (D := D) (χ := χ) (G := G) (b := b) (nx := nx) (v := v) h a (fun x => (lands D χ (b h) a x - E *ᵥ v) ⬝ᵥ Z n *ᵥ (lands D χ (b h) a x - E *ᵥ v))
        rw [← hS] at e2
        rw [← e2, hR]; simp only [hb, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
      rw [toll, toll, e1, e1]
      change strange D χ b E f v h a + ∑ o, (life D χ G b nx v).p h a o * toll (life D χ G b nx v) σ _ n (nx h a o) ≤ 2 / (1 - θ) * (_ + (_ + R))
      have e3 : S + 2 / (1 - θ) * ((1 + θ) / 2 * S + R) = 2 / (1 - θ) * (S + R) := by field_simp; ring
      have s4 := mul_le_mul_of_nonneg_left s2 (by positivity : 0 ≤ 2 / (1 - θ))
      linarith

/-- **The floor for any body, any agent**, on worlds that are worth the same. `Λ` is the agent's own loss. Three things have told: strays, which are paid for (`Λ`); the kicks (`ω j`), free; the way there (`d₀`, `T`), once. That going to the best place itself tells isn't among them. -/
theorem level_floor (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (hM : ∀ n, (U.M n).PosDef) (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (P : Planes E f c)
    {q : ℕ → Fin m × Bool → u → ℝ} {γ : ℝ} (hγ : 0 < γ) (A : Asks U f q γ) (F : Felt D U χ f Z θ κ ω) (h0 : 0 ≤ θ) (h1 : θ < 1) (hκ : 0 ≤ κ) (hω : 0 ≤ ω) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) {d₀ T : ℝ}
    (hd : ∀ t, (b h₀ - E *ᵥ world f c ρ t) ⬝ᵥ Z N *ᵥ (b h₀ - E *ᵥ world f c ρ t) ≤ d₀) (hT : ∀ t, ∑ n ∈ range N, drift D U E n (world f c ρ t) ⬝ᵥ Z n *ᵥ drift D U E n (world f c ρ t) ≤ T) :
    ∑ j ∈ range N, 3 / 32 * γ * (m * Y) ^ 2 / (3 / 8 * (m * Y / ρ) ^ 2 + 2 / (1 - θ) * (d₀ + 6 * T / (1 - θ)) + 12 * κ / (1 - θ) ^ 2 * lost D U χ G b nx f c ρ σ N h₀ + 2 / (1 - θ) * ω * j) ≤ lost D U χ G b nx f c ρ σ N h₀ := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have ht : 0 < 1 - θ := by linarith
  have hV := world_cont (f := f) (c := c) (ρ := ρ)
  have nn : ∀ n (x : k → ℝ), 0 ≤ x ⬝ᵥ Z n *ᵥ x := fun n x => by simpa using (F.psd n).dotProduct_mulVec_nonneg x
  have ln : ∀ t n (h : H), 0 ≤ loss U b (world f c ρ t) n h (σ n h) := fun t n h => div_nonneg (by simpa [loss] using (hM n).posSemidef.dotProduct_mulVec_nonneg (σ n h - U.best n (b h) (world f c ρ t))) zero_le_two
  have cL : Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (fun n h => loss U b (world f c ρ t) n h (σ n h)) N h₀ := toll_cont hV σ (e := fun t n h => loss U b (world f c ρ t) n h (σ n h)) (fun _ _ => loss_cont _ _ _) _ h₀
  set Λ := lost D U χ G b nx f c ρ σ N h₀ with hΛ
  have Λ0 : 0 ≤ Λ := integral_nonneg fun t => toll_nn (ln t) _ _
  have d0 : 0 ≤ d₀ := (nn _ _).trans (hd 1)
  have T0 : 0 ≤ T := (sum_nonneg fun n _ => nn n _).trans (hT 1)
  have seen : ∀ r, shown D χ G b nx E f c ρ σ N r h₀ ≤ 2 / (1 - θ) * (d₀ + 6 / (1 - θ) * (κ * Λ + T) + (N - (r + 1) : ℕ) * ω) := fun r => by
    have cS : Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => strange D χ b E f (world f c ρ t) h (σ n h)) N h₀ := toll_cont hV σ (e := fun t => ere r fun n h => strange D χ b E f (world f c ρ t) h (σ n h)) (ere_cont r fun _ _ => strange_cont _ _) _ h₀
    have e : 2 / (1 - θ) * (d₀ + 6 / (1 - θ) * (κ * Λ + T) + (N - (r + 1) : ℕ) * ω) = ∫ t, (2 / (1 - θ) * (6 / (1 - θ) * κ) * toll (life D χ G b nx (world f c ρ t)) σ (fun n h => loss U b (world f c ρ t) n h (σ n h)) N h₀ + 2 / (1 - θ) * (d₀ + 6 / (1 - θ) * T + (N - (r + 1) : ℕ) * ω)) ∂even m := by
      rw [integral_add (f := fun t => 2 / (1 - θ) * (6 / (1 - θ) * κ) * toll (life D χ G b nx (world f c ρ t)) σ (fun n h => loss U b (world f c ρ t) n h (σ n h)) N h₀) (fine (continuous_const.mul cL)) (integrable_const _), integral_const_mul]
      simp only [integral_const, probReal_univ, one_smul]; rw [hΛ, lost]; ring
    rw [e]
    refine integral_mono (fine cS) (fine ((continuous_const.mul cL).add continuous_const)) fun t => ?_
    refine (strays hb F h0 h1 hκ hω hM σ (world f c ρ t) r N h₀).trans ?_
    have a1 : (1 + θ) / 2 * ((b h₀ - E *ᵥ world f c ρ t) ⬝ᵥ Z N *ᵥ (b h₀ - E *ᵥ world f c ρ t)) ≤ d₀ :=
      (mul_le_mul_of_nonneg_right (by linarith : (1 + θ) / 2 ≤ 1) (nn _ _)).trans (by rw [one_mul]; exact hd t)
    have a2 : toll (life D χ G b nx (world f c ρ t)) σ (ere r fun n h => 6 / (1 - θ) * (κ * loss U b (world f c ρ t) n h (σ n h) + drift D U E n (world f c ρ t) ⬝ᵥ Z n *ᵥ drift D U E n (world f c ρ t)) + ω) N h₀ ≤
        6 / (1 - θ) * (κ * toll (life D χ G b nx (world f c ρ t)) σ (fun n h => loss U b (world f c ρ t) n h (σ n h)) N h₀ + T) + (N - (r + 1) : ℕ) * ω := by
      have e1 := toll_ere (life D χ G b nx (world f c ρ t)) σ r ω N h₀
      have e2 : ∀ (g : ℕ → ℝ) n h, toll (life D χ G b nx (world f c ρ t)) σ (fun n _ => g n) n h = ∑ i ∈ range n, g i := fun g n => by
        induction n with
        | zero => intro h; simp [toll]
        | succ n ih => intro h; rw [toll, sum_range_succ]; simp only [ih]; rw [← sum_mul, (life D χ G b nx (world f c ρ t)).one]; ring
      have e3 := e2 (fun n => drift D U E n (world f c ρ t) ⬝ᵥ Z n *ᵥ drift D U E n (world f c ρ t)) N h₀
      refine le_trans ?_ (add_le_add_left (mul_le_mul_of_nonneg_left (add_le_add_right (hT t) _) (by positivity : 0 ≤ 6 / (1 - θ))) _)
      rw [← e1, ← e3, ← toll_mul, ← toll_add, ← toll_mul, ← toll_add]
      refine toll_mono (fun n h => ?_) _ _
      have := ln t n h; have := nn n (drift D U E n (world f c ρ t))
      unfold ere; split_ifs
      · exact le_rfl
      · positivity
    have a3 := mul_le_mul_of_nonneg_left (add_le_add a1 a2) (by positivity : 0 ≤ 2 / (1 - θ))
    refine a3.trans (le_of_eq ?_); ring
  have c1 : ∀ r, Continuous fun t => toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss U b (world f c ρ t) n h (σ n h)) N h₀ := fun r => toll_cont hV σ (e := fun t => only r fun n h => loss U b (world f c ρ t) n h (σ n h)) (just_cont r fun _ _ => loss_cont _ _ _) _ h₀
  have all : ∑ r ∈ range N, ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss U b (world f c ρ t) n h (σ n h)) N h₀ ∂even m = Λ := by
    rw [← integral_finsetSum _ fun r _ => fine (c1 r)]; simp only [toll_acts]; rfl
  refine le_trans ?_ all.le
  rw [← sum_range_reflect fun r => ∫ t, toll (life D χ G b nx (world f c ρ t)) σ (only r fun n h => loss U b (world f c ρ t) n h (σ n h)) N h₀ ∂even m]
  refine sum_le_sum fun j hj => ?_
  have hjN := mem_range.1 hj
  have h2 := level_act (D := D) (U := U) (χ := χ) (G := G) (b := b) (nx := nx) hm hY hG hρ P hγ A σ (N - 1 - j) j h₀
  rw [show N - 1 - j + 1 + j = N by omega] at h2
  refine le_trans ?_ h2
  have h3 := seen (N - 1 - j)
  rw [show N - (N - 1 - j + 1) = j by omega] at h3
  have s0 : 0 ≤ shown D χ G b nx E f c ρ σ N (N - 1 - j) h₀ := integral_nonneg fun t => toll_nn (ere_nn fun _ _ => strange_nn _ _ _) _ _
  refine div_le_div_of_nonneg_left (by positivity) (by positivity) ?_
  refine (add_le_add_right h3 _).trans (le_of_eq ?_)
  field_simp; ring

/-- **Where no kick reaches the planes the root stays**, however well going to the best place seems to tell of `v`. -/
theorem level_root (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (hM : ∀ n, (U.M n).PosDef) (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (P : Planes E f c)
    {q : ℕ → Fin m × Bool → u → ℝ} {γ : ℝ} (hγ : 0 < γ) (A : Asks U f q γ) (F : Felt D U χ f Z θ κ 0) (h0 : 0 ≤ θ) (h1 : θ < 1) (hκ : 0 < κ) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) {d₀ T : ℝ}
    (hd : ∀ t, (b h₀ - E *ᵥ world f c ρ t) ⬝ᵥ Z N *ᵥ (b h₀ - E *ᵥ world f c ρ t) ≤ d₀) (hT : ∀ t, ∑ n ∈ range N, drift D U E n (world f c ρ t) ⬝ᵥ Z n *ᵥ drift D U E n (world f c ρ t) ≤ T)
    (long : 2 * (1 - θ) ^ 2 * (3 / 8 * (m * Y / ρ) ^ 2 + 2 / (1 - θ) * (d₀ + 6 * T / (1 - θ))) ^ 2 ≤ 9 / 8 * κ * γ * (m * Y) ^ 2 * N) :
    (1 - θ) * (m * Y) * √(γ * N / (256 * κ)) ≤ lost D U χ G b nx f c ρ σ N h₀ := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have ht : 0 < 1 - θ := by linarith
  have h2 := level_floor hm hY hG hρ hM hb P hγ A F h0 h1 hκ.le le_rfl σ N h₀ hd hT
  have nn : ∀ n (x : k → ℝ), 0 ≤ x ⬝ᵥ Z n *ᵥ x := fun n x => by simpa using (F.psd n).dotProduct_mulVec_nonneg x
  have ln : ∀ t n (h : H), 0 ≤ loss U b (world f c ρ t) n h (σ n h) := fun t n h => div_nonneg (by simpa [loss] using (hM n).posSemidef.dotProduct_mulVec_nonneg (σ n h - U.best n (b h) (world f c ρ t))) zero_le_two
  set Λ := lost D U χ G b nx f c ρ σ N h₀ with hΛ
  have Λ0 : 0 ≤ Λ := integral_nonneg fun t => toll_nn (ln t) _ _
  have d0 : 0 ≤ d₀ := (nn _ _).trans (hd 1)
  have T0 : 0 ≤ T := (sum_nonneg fun n _ => nn n _).trans (hT 1)
  set K := 3 / 8 * (m * Y / ρ) ^ 2 + 2 / (1 - θ) * (d₀ + 6 * T / (1 - θ)) with hK
  have K0 : 0 < K := by positivity
  simp only [mul_zero, zero_mul, add_zero, sum_const, card_range, nsmul_eq_mul] at h2
  rw [mul_div_assoc', div_le_iff₀ (by positivity)] at h2
  by_contra h3
  have h3 := not_le.1 h3
  set R := (1 - θ) * (m * Y) * √(γ * N / (256 * κ)) with hR
  have R2 : R ^ 2 = (1 - θ) ^ 2 * (m * Y) ^ 2 * (γ * N / (256 * κ)) := by rw [hR, mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
  have R0 : 0 < R := lt_of_le_of_lt Λ0 h3
  have e1 : 12 * κ / (1 - θ) ^ 2 * R ^ 2 = 3 / 64 * γ * (m * Y) ^ 2 * N := by rw [R2]; field_simp; ring
  -- `K R` is no more either
  have e2 : (K * R) ^ 2 ≤ (3 / 64 * γ * (m * Y) ^ 2 * N) ^ 2 := by
    rw [mul_pow, R2]
    have h4 := mul_le_mul_of_nonneg_right long (by positivity : 0 ≤ (m * Y) ^ 2 * (γ * N / (512 * κ)))
    refine le_trans (le_of_eq ?_) (h4.trans (le_of_eq ?_))
    · field_simp; ring
    · field_simp; ring
  have e3 := abs_le_of_sq_le_sq e2 (by positivity)
  have e4 := (abs_le.1 e3).2
  have e5 : Λ * K < R * K := mul_lt_mul_of_pos_right h3 K0
  have e6 : 12 * κ / (1 - θ) ^ 2 * Λ ^ 2 ≤ 12 * κ / (1 - θ) ^ 2 * R ^ 2 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ Λ0 h3.le 2) (by positivity)
  linarith

/-! ### Asked only with `n₀` acts or more to go, of the best acts themselves -/

/-- The best acts of `Moves`, with `n₀` more to go. -/
noncomputable def Rule.late (D : Moves k u) (n₀ : ℕ) : Rule k u where
  K n := (D.M (n + n₀))⁻¹ * (D.Bᵀ * (D.S (n + n₀) * D.A))
  T n := LinearFloor.aims D (n + n₀)
  M n := D.M (n + n₀)

lemma late_best (n₀ n : ℕ) (x v : k → ℝ) : (Rule.late D n₀).best n x v = D.best (n + n₀) x v := by
  simp only [Rule.best, Rule.late, LinearFloor.aims, Moves.best, mulVec_sub, mulVec_mulVec]

/-- The last `n₀` acts left out. -/
lemma toll_late {A O : Type*} [Fintype O] {L : Life H A O} {σ : ℕ → H → A} {e : ℕ → H → ℝ} (he : ∀ n h, 0 ≤ e n h) (n₀ : ℕ) : ∀ n h, toll L (fun n => σ (n + n₀)) (fun n => e (n + n₀)) n h ≤ toll L σ e (n + n₀) h
  | 0, h => toll_nn he _ _
  | n + 1, h => by
    rw [show n + 1 + n₀ = (n + n₀) + 1 by ring, toll, toll]
    exact add_le_add le_rfl (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (toll_late he n₀ n _) (L.nn _ _ _))

/-- **The root for acts that tell only later**: `level_root` of `BamdpLinearFloor`, with its questions (`Asks`) and what it asks of pushes (`Felt`) put only to acts with `n₀` or more to go. The loss is beside the best that who is told can do in `N + n₀` acts. -/
theorem late_root (n₀ : ℕ) (hm : 0 < m) (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (hM : ∀ n, (D.M n).PosDef) (hb : ∀ h a o, b (nx h a o) = lands D χ (b h) a o.1) (P : Planes E f c)
    {q : ℕ → Fin m × Bool → u → ℝ} {γ : ℝ} (hγ : 0 < γ) (A : Asks (Rule.late D n₀) f q γ) (F : Felt D (Rule.late D n₀) χ f Z θ κ 0) (h0 : 0 ≤ θ) (h1 : θ < 1) (hκ : 0 < κ) (σ : ℕ → H → u → ℝ) (N : ℕ) (h₀ : H) {d₀ T : ℝ}
    (hd : ∀ t, (b h₀ - E *ᵥ world f c ρ t) ⬝ᵥ Z N *ᵥ (b h₀ - E *ᵥ world f c ρ t) ≤ d₀) (hT : ∀ t, ∑ n ∈ range N, drift D (Rule.late D n₀) E n (world f c ρ t) ⬝ᵥ Z n *ᵥ drift D (Rule.late D n₀) E n (world f c ρ t) ≤ T)
    (long : 2 * (1 - θ) ^ 2 * (3 / 8 * (m * Y / ρ) ^ 2 + 2 / (1 - θ) * (d₀ + 6 * T / (1 - θ))) ^ 2 ≤ 9 / 8 * κ * γ * (m * Y) ^ 2 * N) :
    (1 - θ) * (m * Y) * √(γ * N / (256 * κ)) ≤ LinearFloor.lost D χ G b nx f c ρ σ (N + n₀) h₀ := by
  refine (level_root hm hY hG hρ (fun n => hM (n + n₀)) hb P hγ A F h0 h1 hκ (fun n => σ (n + n₀)) N h₀ hd hT long).trans ?_
  have hV := world_cont (f := f) (c := c) (ρ := ρ)
  refine integral_mono (fine (toll_cont hV _ (e := fun t n h => loss (Rule.late D n₀) b (world f c ρ t) n h (σ (n + n₀) h)) (fun _ _ => loss_cont _ _ _) _ h₀)) (fine (toll_cont hV σ (e := fun t n h => LinearFloor.loss D b (world f c ρ t) n h (σ n h)) (fun _ _ => LinearFloor.loss_cont _ _ _) _ h₀)) fun t => ?_
  have h2 := toll_late (L := life D χ G b nx (world f c ρ t)) (σ := σ) (e := fun n h => LinearFloor.loss D b (world f c ρ t) n h (σ n h)) (fun n h => div_nonneg (by simpa using (hM n).posSemidef.dotProduct_mulVec_nonneg (σ n h - D.best n (b h) (world f c ρ t))) zero_le_two) n₀ N h₀
  refine le_trans (le_of_eq ?_) h2
  congr 1; funext n h
  rw [loss, LinearFloor.loss, late_best]; rfl

/-! ### The settled rule, in every body here -/

section Still
variable {s p O : Type*} [Fintype s] [DecidableEq s] [Fintype p] [DecidableEq p] [Fintype O] [Nonempty O] (S : Slow s u p O)

/-- The settled rule, always the same. -/
noncomputable def _root_.Bamdp.Delayed.Slow.rule : Rule s u where
  K _ := S.K
  T _ := S.M⁻¹ * (S.Bᵀ * (1 - S.L)ᵀ⁻¹)
  M _ := S.M

lemma rule_G : S.M⁻¹ * (S.Bᵀ * (1 - S.L)ᵀ⁻¹) * S.Hᵀ = S.G := by rw [Slow.G]; simp only [Matrix.mul_assoc]

/-- It is measured by what the upper side is measured by. -/
lemma rule_loss {H : Type*} (b : H → s → ℝ) (w : p → ℝ) (n h a) : loss S.rule b (S.Hᵀ *ᵥ w) n h a = S.lacks w (b h) a := by
  have e : S.rule.best n (b h) (S.Hᵀ *ᵥ w) = S.act w (b h) := by
    change (S.M⁻¹ * (S.Bᵀ * (1 - S.L)ᵀ⁻¹)) *ᵥ (S.Hᵀ *ᵥ w) - S.K *ᵥ b h = _
    rw [mulVec_mulVec, rule_G, Slow.act]
  rw [loss, e, Slow.lacks]; rfl

lemma rule_world (g : Fin m × Bool → p → ℝ) (c : p → ℝ) (ρ : ℝ) (t) : world (fun j => S.Hᵀ *ᵥ g j) (S.Hᵀ *ᵥ c) ρ t = S.Hᵀ *ᵥ world g c ρ t := by
  rw [LinearFloor.world, LinearFloor.world, mulVec_add, mulVec_smul, mulVec_sum]; simp only [mulVec_smul]

/-- Squares are held by any form that sees all. -/
lemma held_by {n ι : Type*} [Fintype n] [DecidableEq n] [Fintype ι] {V : Matrix n n ℝ} (hV : V.PosDef) (w : ι → n → ℝ) : ∃ a : ℝ, 0 < a ∧ ∀ x : n → ℝ, ∑ i, (w i ⬝ᵥ x) ^ 2 ≤ a * (x ⬝ᵥ V *ᵥ x) := by
  rcases isEmpty_or_nonempty n with he | he
  · exact ⟨1, one_pos, fun x => by simp [Subsingleton.elim x 0]⟩
  obtain ⟨l0, hl⟩ := FullBeliefAny.low hV
  set l := (V⁻¹).trace⁻¹ with hld
  have W0 : 0 ≤ ∑ i, ∑ j, w i j ^ 2 := sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
  refine ⟨(∑ i, ∑ j, w i j ^ 2 + 1) / l, by positivity, fun x => ?_⟩
  have h1 : ∑ i, (w i ⬝ᵥ x) ^ 2 ≤ (∑ i, ∑ j, w i j ^ 2) * ∑ j, x j ^ 2 := by
    rw [sum_mul]; exact sum_le_sum fun i _ => sum_mul_sq_le_sq_mul_sq univ _ _
  have h2 := hl x
  rw [← mul_sum] at h2
  have x0 : 0 ≤ ∑ j, x j ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  rw [div_mul_eq_mul_div, le_div_iff₀ l0]
  nlinarith [mul_le_mul_of_nonneg_left h2 W0, mul_nonneg l0.le x0]

/-- How a push is felt, now and as the rule carries it on. -/
noncomputable def feel (L F : Matrix k k ℝ) (θ : ℝ) : ℕ → Matrix k k ℝ
  | 0 => F
  | n + 1 => F + θ⁻¹ • (Lᵀ * feel L F θ n * L)

lemma feel_form (L F : Matrix k k ℝ) (n) (x : k → ℝ) : x ⬝ᵥ feel L F θ (n + 1) *ᵥ x = x ⬝ᵥ F *ᵥ x + θ⁻¹ * ((L *ᵥ x) ⬝ᵥ feel L F θ n *ᵥ (L *ᵥ x)) := by
  rw [feel, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec x Lᵀ, vecMul_transpose]

lemma feel_psd {L F : Matrix k k ℝ} (hF : F.PosSemidef) (h : 0 < θ) : ∀ n, (feel L F θ n).PosSemidef
  | 0 => hF
  | n + 1 => hF.add (PosSemidef.smul (by simpa [conjTranspose_eq_transpose_of_trivial] using (feel_psd hF h n).conjTranspose_mul_mul_same L) (by positivity))

/-- Where the rule steadies the body by `ϑ < θ`, pushes die out. -/
lemma feel_le {L F V : Matrix k k ℝ} {ϑ a : ℝ} (h0 : 0 ≤ ϑ) (h : ϑ < θ) (ha : 0 ≤ a) (steady : ∀ x, (L *ᵥ x) ⬝ᵥ V *ᵥ (L *ᵥ x) ≤ ϑ * (x ⬝ᵥ V *ᵥ x)) (hV : ∀ x, 0 ≤ x ⬝ᵥ V *ᵥ x) (hF : ∀ x, x ⬝ᵥ F *ᵥ x ≤ a * (x ⬝ᵥ V *ᵥ x)) :
    ∀ n x, x ⬝ᵥ feel L F θ n *ᵥ x ≤ a * (θ / (θ - ϑ)) * (x ⬝ᵥ V *ᵥ x) := by
  have t0 : 0 < θ := lt_of_le_of_lt h0 h
  have d0 : 0 < θ - ϑ := by linarith
  intro n
  induction n with
  | zero =>
    intro x
    refine (hF x).trans (mul_le_mul_of_nonneg_right (le_mul_of_one_le_right ha ?_) (hV x))
    rw [le_div_iff₀ d0]; linarith
  | succ n ih =>
    intro x
    rw [feel_form]
    have h1 := (ih (L *ᵥ x)).trans (mul_le_mul_of_nonneg_left (steady x) (by positivity))
    have h2 := mul_le_mul_of_nonneg_left h1 (inv_nonneg.2 t0.le)
    refine (add_le_add (hF x) h2).trans (le_of_eq ?_)
    field_simp; ring

lemma feel_quiet {L W : Matrix k k ℝ} {f : Fin m × Bool → k → ℝ} (dead : ∀ j i, W *ᵥ (Lᵀ ^ i *ᵥ f j) = 0) (n) (x : k → ℝ) : feel L (LinearFloor.plane f) θ n *ᵥ x ∈ LinearFloor.quietPart L W := by
  have hp : ∀ x, LinearFloor.plane f *ᵥ x ∈ LinearFloor.quietPart L W := fun x => by
    rw [LinearFloor.plane_mul]; exact Submodule.sum_mem _ fun j _ => Submodule.smul_mem _ _ (dead j)
  induction n generalizing x with
  | zero => exact hp x
  | succ n ih =>
    rw [feel, add_mulVec, smul_mulVec, ← mulVec_mulVec, ← mulVec_mulVec]
    refine Submodule.add_mem _ (hp x) (Submodule.smul_mem _ _ fun i => ?_)
    have h1 := ih (L *ᵥ x) (i + 1)
    rwa [pow_succ, ← mulVec_mulVec] at h1

/-- **THE FLOOR.** Any body here that its rule steadies, any agent on any record: where some planes of paid places are never reached by a kick, at once or later, it loses `√N` a plane at least, beside the settled rule told `v`, over worlds worth the same. The pay is seen as `± G`, `G ≥ Y`. -/
theorem dead_root {P : Moves s u} (hA : P.A = S.A) (hB : P.B = S.B) {χ : Kicks s X} {G : (s → ℝ) → (u → ℝ) → ℝ} {b : H → s → ℝ} {nx : H → (u → ℝ) → X × Bool → H}
    {V : Matrix s s ℝ} (hV : V.PosDef) {ϑ : ℝ} (t0 : 0 ≤ ϑ) (t1 : ϑ < 1) (steady : ∀ x, (S.L *ᵥ x) ⬝ᵥ V *ᵥ (S.L *ᵥ x) ≤ ϑ * (x ⬝ᵥ V *ᵥ x))
    (hm : 0 < m) {g : Fin m × Bool → p → ℝ} {c : p → ℝ} (P' : Planes S.E g c) (dead : ∀ j i, χ.W *ᵥ (S.Lᵀ ^ i *ᵥ (S.Hᵀ *ᵥ g j)) = 0)
    (hY : 0 < Y) (hG : ∀ z a, Y ≤ G z a) (hρ : 0 < ρ) (hb : ∀ h a o, b (nx h a o) = lands P χ (b h) a o.1) (h₀ : H) :
    ∃ C : ℝ, 0 < C ∧ ∃ N₀ : ℕ, ∀ (σ : ℕ → H → u → ℝ) (N : ℕ), N₀ ≤ N → C * (m * Y) * √N ≤ ∫ t, toll (life P χ G b nx (S.Hᵀ *ᵥ world g c ρ t)) σ (fun n h => S.lacks (world g c ρ t) (b h) (σ n h)) N h₀ ∂even m := by
  set f : Fin m × Bool → s → ℝ := fun j => S.Hᵀ *ᵥ g j with hf
  set T := S.M⁻¹ * (S.Bᵀ * (1 - S.L)ᵀ⁻¹) with hT
  set Es := (1 - S.L)⁻¹ * (S.B * T) with hEs
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have TH : ∀ w, T *ᵥ (S.Hᵀ *ᵥ w) = S.G *ᵥ w := fun w => by rw [mulVec_mulVec, hT, rule_G]
  have paid : ∀ w w', (S.Hᵀ *ᵥ w) ⬝ᵥ Es *ᵥ (S.Hᵀ *ᵥ w') = w ⬝ᵥ S.E *ᵥ w' := fun w w' => by
    rw [hEs, ← mulVec_mulVec, ← mulVec_mulVec, TH, mulVec_transpose, ← dotProduct_mulVec, S.rests]; simp only [mulVec_mulVec, Matrix.mul_assoc]
  have pl : Planes Es f (S.Hᵀ *ᵥ c) := ⟨fun i j => by rw [paid, P'.unit], fun i => by rw [paid, P'.mid]⟩
  -- the question
  set q : ℕ → Fin m × Bool → u → ℝ := fun _ j => S.M *ᵥ (S.G *ᵥ g j) with hq
  have ME : ∀ w w', (S.M *ᵥ (S.G *ᵥ w)) ⬝ᵥ (S.G *ᵥ w') = w ⬝ᵥ S.E *ᵥ w' := fun w w' => by
    rw [dotProduct_comm, Moves.swap S.M_symm, Slow.E, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec w, vecMul_transpose]
  have asks : Asks S.rule f q 1 := by
    refine ⟨fun n i j => ?_, fun n e => ?_⟩
    · change S.M *ᵥ (S.G *ᵥ g i) ⬝ᵥ T *ᵥ (S.Hᵀ *ᵥ g j) = _
      rw [TH, ME, P'.unit]
    · change 1 * ∑ j, (S.M *ᵥ (S.G *ᵥ g j) ⬝ᵥ e) ^ 2 ≤ e ⬝ᵥ S.M *ᵥ e
      set r := fun j => S.M *ᵥ (S.G *ᵥ g j) ⬝ᵥ e with hr
      set w := ∑ j, r j • S.G *ᵥ g j with hw
      have e1 : w ⬝ᵥ S.M *ᵥ e = ∑ j, r j ^ 2 := by
        rw [hw, sum_dotProduct]; refine sum_congr rfl fun j _ => ?_
        rw [smul_dotProduct, Moves.swap S.M_symm, dotProduct_comm, smul_eq_mul, sq]
      have e2 : w ⬝ᵥ S.M *ᵥ w = ∑ j, r j ^ 2 := by
        have h1 : ∀ j, (S.G *ᵥ g j) ⬝ᵥ S.M *ᵥ w = r j := fun j => by
          rw [Moves.swap S.M_symm, dotProduct_comm, hw, dotProduct_sum]
          simp only [dotProduct_smul, ME, P'.unit, smul_eq_mul, mul_ite, mul_one, mul_zero]; simp
        nth_rw 1 [hw]; rw [sum_dotProduct]; refine sum_congr rfl fun j _ => ?_
        rw [smul_dotProduct, h1, smul_eq_mul, sq]
      have h1 : 0 ≤ (e - w) ⬝ᵥ S.M *ᵥ (e - w) := by simpa using S.hM.posSemidef.dotProduct_mulVec_nonneg (e - w)
      rw [mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, Moves.swap S.M_symm e w, e1, e2] at h1
      linarith
  -- pushes
  have V0 : ∀ x, 0 ≤ x ⬝ᵥ V *ᵥ x := fun x => by simpa using hV.posSemidef.dotProduct_mulVec_nonneg x
  obtain ⟨a, a0, ha⟩ := held_by hV f
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor hV
  obtain ⟨d, d0, hd⟩ := held_by S.hM (fun i => S.Bᵀ *ᵥ J i)
  set θ := (1 + ϑ) / 2 with hθ
  have th0 : 0 < θ := by rw [hθ]; linarith
  have th1 : θ < 1 := by rw [hθ]; linarith
  have thv : ϑ < θ := by rw [hθ]; linarith
  set K := a * (θ / (θ - ϑ)) with hK
  have K0 : 0 < K := mul_pos a0 (div_pos th0 (by linarith))
  have le := feel_le (L := S.L) (F := LinearFloor.plane f) t0 thv a0.le steady V0 fun x => by rw [LinearFloor.plane_quad]; exact ha x
  set Z := feel S.L (LinearFloor.plane f) θ with hZ
  have left : ∀ n, S.rule.left P n = S.L := fun n => by change P.A - P.B * S.K = _; rw [hA, hB]; rfl
  have psd := feel_psd (L := S.L) (LinearFloor.plane_psd f) th0
  have nn : ∀ n (x : s → ℝ), 0 ≤ x ⬝ᵥ Z n *ᵥ x := fun n x => by simpa using (psd n).dotProduct_mulVec_nonneg x
  have felt : Felt P S.rule χ f Z θ (2 * (K * d)) 0 := by
    refine ⟨psd, fun n x => ?_, fun n x => ?_, fun n e => ?_, fun n => ?_⟩
    · cases n with
      | zero => rw [hZ, feel, LinearFloor.plane_quad]
      | succ n => rw [hZ, feel_form, LinearFloor.plane_quad]; have := nn n (S.L *ᵥ x); exact le_add_of_nonneg_right (by positivity)
    · rw [left, hZ, feel_form, mul_add, ← mul_assoc, mul_inv_cancel₀ th0.ne', one_mul, LinearFloor.plane_quad]
      exact le_add_of_nonneg_left (mul_nonneg th0.le (sum_nonneg fun _ _ => sq_nonneg _))
    · refine (le n _).trans ?_
      have h1 : (P.B *ᵥ e) ⬝ᵥ V *ᵥ (P.B *ᵥ e) = ∑ i, ((S.Bᵀ *ᵥ J i) ⬝ᵥ e) ^ 2 := by
        rw [hJ, FullBeliefAny.root_form, hB]; refine sum_congr rfl fun i _ => ?_
        rw [dotProduct_mulVec, ← mulVec_transpose]
      have h2 := mul_le_mul_of_nonneg_left (hd e) K0.le
      rw [h1]; refine h2.trans (le_of_eq ?_)
      change _ = 2 * (K * d) * (e ⬝ᵥ S.M *ᵥ e / 2); ring
    · have h1 : χ.W * Z n = 0 := Matrix.ext_of_mulVec_single fun j => by
        have h2 := feel_quiet (θ := θ) dead n (Pi.single j 1) 0
        rw [pow_zero, one_mulVec] at h2
        rw [← mulVec_mulVec, zero_mulVec]; exact h2
      rw [trace_mul_comm, h1, trace_zero]
  have drift0 : ∀ n v, drift P S.rule Es n v = 0 := fun n v => by
    have h1 : (1 - S.L) *ᵥ (Es *ᵥ v) = (S.B * T) *ᵥ v := by rw [mulVec_mulVec, hEs, mul_nonsing_inv_cancel_left (1 - S.L) _ S.hold]
    rw [drift, left, hB]; change S.L *ᵥ (Es *ᵥ v) + (S.B * T) *ᵥ v - Es *ᵥ v = 0
    rw [← h1, sub_mulVec, one_mulVec]; abel
  -- the way there
  have hw := world_cont (f := f) (c := S.Hᵀ *ᵥ c) (ρ := ρ)
  have cd : Continuous fun t => (b h₀ - Es *ᵥ world f (S.Hᵀ *ᵥ c) ρ t) ⬝ᵥ V *ᵥ (b h₀ - Es *ᵥ world f (S.Hᵀ *ᵥ c) ρ t) := by fun_prop
  obtain ⟨B, hBd⟩ := isCompact_univ.exists_bound_of_continuousOn cd.continuousOn
  have far : ∀ N t, (b h₀ - Es *ᵥ world f (S.Hᵀ *ᵥ c) ρ t) ⬝ᵥ Z N *ᵥ (b h₀ - Es *ᵥ world f (S.Hᵀ *ᵥ c) ρ t) ≤ K * B := fun N t =>
    (le N _).trans (mul_le_mul_of_nonneg_left ((le_abs_self _).trans (hBd t (Set.mem_univ _))) K0.le)
  set κ := 2 * (K * d) with hκ
  have k0 : 0 < κ := by positivity
  set R := 2 * (1 - θ) ^ 2 * (3 / 8 * (m * Y / ρ) ^ 2 + 2 / (1 - θ) * (K * B + 6 * 0 / (1 - θ))) ^ 2 with hR
  have q0 : 0 < 9 / 8 * κ * 1 * (m * Y) ^ 2 := by positivity
  refine ⟨(1 - θ) * √(1 / (256 * κ)), mul_pos (by linarith) (Real.sqrt_pos.2 (by positivity)), ⌈R / (9 / 8 * κ * 1 * (m * Y) ^ 2)⌉₊, fun σ N hN => ?_⟩
  have long : R ≤ 9 / 8 * κ * 1 * (m * Y) ^ 2 * N := by rw [← div_le_iff₀' q0]; exact (Nat.le_ceil _).trans (by exact_mod_cast hN)
  have h := level_root (D := P) (U := S.rule) (T := 0) hm hY hG hρ (fun _ => S.hM) hb pl one_pos asks felt th0.le th1 k0 σ N h₀ (far N) (fun t => by simp [drift0]) long
  refine le_trans (le_of_eq ?_) (h.trans (le_of_eq ?_))
  · rw [show (1 : ℝ) * N / (256 * κ) = 1 / (256 * κ) * N by ring, Real.sqrt_mul (by positivity)]; ring
  · rw [lost]; congr 1; funext t
    simp only [hf, rule_world, rule_loss]

/-- What the settled rule leaves of a place costs less than the place, by the place's own price now and the act's. -/
lemma keeps_form {P : Moves s u} {Z : Matrix s s ℝ} (h : Settled P Z S) (x : s → ℝ) : (S.L *ᵥ x) ⬝ᵥ (P.Q + Z) *ᵥ (S.L *ᵥ x) = x ⬝ᵥ (P.Q + Z) *ᵥ x - x ⬝ᵥ (P.Q + S.Kᵀ * P.R * S.K) *ᵥ x := by
  set V := P.Q + Z with hV
  have sV : Vᵀ = V := by rw [hV, transpose_add, P.hQ, h.symm]
  have MK : S.M * S.K = P.Bᵀ * V * P.A := by rw [h.K, mul_nonsing_inv_cancel_left _ _ S.M_unit]
  have KM : S.Kᵀ * S.M = P.Aᵀ * V * P.B := by
    have h1 := congrArg transpose MK
    rwa [transpose_mul, S.M_symm, transpose_mul, transpose_mul, transpose_transpose, sV, ← Matrix.mul_assoc] at h1
  have e : S.Lᵀ * V * S.L = Z - S.Kᵀ * P.R * S.K := by
    have hR : P.R = S.M - P.Bᵀ * V * P.B := by rw [h.M]; abel
    have h1 : S.Lᵀ * V * S.L = P.Aᵀ * V * P.A - P.Aᵀ * V * P.B * S.K - S.Kᵀ * (P.Bᵀ * V * P.A) + S.Kᵀ * (P.Bᵀ * V * P.B) * S.K := by
      rw [Slow.L, h.A, h.B, transpose_sub, transpose_mul]; simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_assoc]; abel
    rw [h1, ← h.keeps, ← MK, hR, Matrix.mul_sub, Matrix.sub_mul]; simp only [Matrix.mul_assoc]; abel
  have h2 : (S.L *ᵥ x) ⬝ᵥ V *ᵥ (S.L *ᵥ x) = x ⬝ᵥ (S.Lᵀ * V * S.L) *ᵥ x := by
    rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec x S.Lᵀ, vecMul_transpose]
  rw [h2, e, ← dotProduct_sub, ← sub_mulVec]; congr 2; rw [hV]; abel

/-- **So it steadies the body**, as `dead_root` asks, where the place now and the act together price every place. -/
theorem steadies {P : Moves s u} {Z : Matrix s s ℝ} (h : Settled P Z S) (hV : (P.Q + Z).PosDef) (hQ : (P.Q + S.Kᵀ * P.R * S.K).PosDef) : ∃ ϑ : ℝ, 0 ≤ ϑ ∧ ϑ < 1 ∧ ∀ x, (S.L *ᵥ x) ⬝ᵥ (P.Q + Z) *ᵥ (S.L *ᵥ x) ≤ ϑ * (x ⬝ᵥ (P.Q + Z) *ᵥ x) := by
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor hV
  obtain ⟨a, a0, ha⟩ := held_by hQ fun i => J i
  refine ⟨1 - 1 / (a + 1), ?_, ?_, fun x => ?_⟩
  · rw [sub_nonneg, div_le_one (by linarith)]; linarith
  · have : 0 < 1 / (a + 1) := by positivity
    linarith
  have h1 := ha x
  rw [← FullBeliefAny.root_form, ← hJ] at h1
  have q0 : 0 ≤ x ⬝ᵥ (P.Q + S.Kᵀ * P.R * S.K) *ᵥ x := by simpa using hQ.posSemidef.dotProduct_mulVec_nonneg x
  rw [keeps_form S h]
  have h2 : 1 / (a + 1) * (x ⬝ᵥ (P.Q + Z) *ᵥ x) ≤ x ⬝ᵥ (P.Q + S.Kᵀ * P.R * S.K) *ᵥ x := by rw [one_div, inv_mul_le_iff₀ (by linarith)]; linarith
  linarith
end Still
end Floor
end Delayed

/-! ### Place and speed -/

namespace Delayed
open NearBestMoves OnePrice LinearBody FullBelief FullBeliefAny Gaussian
open scoped Kronecker

section Cart
variable {ι O : Type*} [Fintype ι] [DecidableEq ι] [Fintype O] [Nonempty O]

omit [Fintype ι] in
lemma lines_sub {a b : Type*} (X Y : Matrix a b ℝ) : (1 : Matrix ι ι ℝ) ⊗ₖ X - 1 ⊗ₖ Y = 1 ⊗ₖ (X - Y) := by
  ext i j; simp [kroneckerMap_apply, mul_sub]

omit [Fintype ι] in
lemma lines_t {a b : Type*} (X : Matrix a b ℝ) : ((1 : Matrix ι ι ℝ) ⊗ₖ X)ᵀ = 1 ⊗ₖ Xᵀ := by
  rw [← kroneckerMap_transpose, transpose_one]

/-- One line for each `i`: a place and a speed, a push goes to the speed, the place takes the speed on an act later. -/
def cartA (ι : Type*) [DecidableEq ι] : Matrix (ι × Fin 2) (ι × Fin 2) ℝ := 1 ⊗ₖ !![1, 1; 0, 1]
def cartB (ι : Type*) [DecidableEq ι] : Matrix (ι × Fin 2) (ι × Fin 1) ℝ := 1 ⊗ₖ !![0; 1]
/-- Only the place is paid. -/
def cartH (ι : Type*) [DecidableEq ι] : Matrix (ι × Fin 1) (ι × Fin 2) ℝ := 1 ⊗ₖ !![1, 0]
noncomputable def cartK (ι : Type*) [DecidableEq ι] : Matrix (ι × Fin 1) (ι × Fin 2) ℝ := 1 ⊗ₖ !![1 / 3, 1]
def cartM (ι : Type*) [DecidableEq ι] : Matrix (ι × Fin 1) (ι × Fin 1) ℝ := 1 ⊗ₖ !![9]

/-- The pay is `place · v - place² / 2 - 3 push² / 2`. -/
def cartP (ι : Type*) [Fintype ι] [DecidableEq ι] : Moves (ι × Fin 2) (ι × Fin 1) where
  A := cartA ι
  B := cartB ι
  Q := 1 ⊗ₖ !![1, 0; 0, 0]
  R := 1 ⊗ₖ !![3]
  hQ := by rw [lines_t]; congr 1; ext i j; fin_cases i <;> fin_cases j <;> rfl
  hR := by rw [lines_t]; congr 1; ext i j; fin_cases i; fin_cases j; rfl

lemma cart_L (ι : Type*) [Fintype ι] [DecidableEq ι] : cartA ι - cartB ι * cartK ι = 1 ⊗ₖ !![1, 1; -1 / 3, 0] := by
  rw [cartA, cartB, cartK, ← mul_kronecker_mul, Matrix.one_mul, lines_sub]
  congr 1; ext i j; fin_cases i <;> fin_cases j <;> simp; norm_num

lemma cart_one : (1 : Matrix (ι × Fin 2) (ι × Fin 2) ℝ) = 1 ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℝ) := (one_kronecker_one).symm

lemma cart_inv (ι : Type*) [Fintype ι] [DecidableEq ι] : (1 - (cartA ι - cartB ι * cartK ι)) * (1 ⊗ₖ !![3, 3; -1, 0]) = 1 := by
  rw [cart_L, cart_one, lines_sub, ← mul_kronecker_mul, Matrix.one_mul]
  congr 1; ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]

lemma cartM_eq (ι : Type*) [DecidableEq ι] : cartM ι = (9 : ℝ) • 1 := by
  ext ⟨i, a⟩ ⟨j, b⟩; fin_cases a; fin_cases b
  by_cases h : i = j <;> simp [cartM, kroneckerMap_apply, h]

/-- **Place and speed, a push costs**: `place' = place + speed`, `speed' = speed + push`, each kicked as one likes. The settled rule is `push = v / 3 - place / 3 - speed` (`cart_act`). -/
noncomputable def cart (ι : Type*) [Fintype ι] [DecidableEq ι] (κ : O → ι × Fin 2 → ℝ) (even : ∑ o, κ o = 0) (Y : ℝ) (hY : 0 < Y) : Slow (ι × Fin 2) (ι × Fin 1) (ι × Fin 1) O where
  A := cartA ι
  B := cartB ι
  H := cartH ι
  K := cartK ι
  M := cartM ι
  hM := by rw [cartM_eq]; exact PosDef.one.smul (by norm_num)
  κ := κ
  even := even
  Y := Y
  hY := hY
  hold := (isUnit_iff_isUnit_det _).1 (IsUnit.of_mul_eq_one _ (cart_inv ι))
  all := can_hold ((isUnit_iff_isUnit_det _).1 (IsUnit.of_mul_eq_one _ (cart_inv ι))) fun z => ⟨fun i => if i.2 = 0 then z (i.1, 0) else 0, 0, by
    ext ⟨i, a⟩; fin_cases a <;> simp [cartA, mulVec, dotProduct, Fintype.sum_prod_type, Matrix.one_apply], by
    ext ⟨i, a⟩; fin_cases a; simp [cartH, mulVec, dotProduct, Fintype.sum_prod_type, Matrix.one_apply]⟩

variable {κ : O → ι × Fin 2 → ℝ} {even : ∑ o, κ o = 0} {Y : ℝ} {hY : 0 < Y}

lemma cart_Linv : (1 - (cart ι κ even Y hY).L)⁻¹ = 1 ⊗ₖ !![3, 3; -1, 0] := inv_eq_right_inv (cart_inv ι)

lemma cart_G : (cart ι κ even Y hY).G = 1 ⊗ₖ !![1 / 3] := by
  have hM : (cart ι κ even Y hY).M⁻¹ = 1 ⊗ₖ !![1 / 9] := by
    refine inv_eq_right_inv ?_
    change cartM ι * _ = 1
    rw [cartM, ← mul_kronecker_mul, Matrix.one_mul, ← one_kronecker_one]; congr 1; ext i j; fin_cases i; fin_cases j; simp
  rw [Slow.G, hM, ← transpose_nonsing_inv, cart_Linv]
  change _ * ((cartB ι)ᵀ * (_ * (cartH ι)ᵀ)) = _
  rw [cartB, cartH, lines_t, lines_t, lines_t, ← mul_kronecker_mul, ← mul_kronecker_mul, ← mul_kronecker_mul]
  simp only [Matrix.one_mul]; congr 1; ext i j; fin_cases i; fin_cases j; simp [Matrix.mul_apply, Fin.sum_univ_two]; norm_num

/-- `E = 1`: a place `1` off costs `1 / 2` an act, and the place settles at `v`. -/
theorem cart_E : (cart ι κ even Y hY).E = 1 := by
  rw [Slow.E, cart_G]; change _ * cartM ι * _ = _
  rw [cartM, lines_t, ← mul_kronecker_mul, ← mul_kronecker_mul, ← one_kronecker_one]
  simp only [Matrix.one_mul]; congr 1; ext i j; fin_cases i; fin_cases j; simp [Matrix.mul_apply]; norm_num

theorem cart_act (q : ι × Fin 1 → ℝ) (x : ι × Fin 2 → ℝ) (i : ι) : (cart ι κ even Y hY).act q x (i, 0) = q (i, 0) / 3 - x (i, 0) / 3 - x (i, 1) := by
  rw [Slow.act, cart_G]; change (_ - cartK ι *ᵥ x) _ = _
  simp [cartK, mulVec, dotProduct, Fintype.sum_prod_type, Matrix.one_apply]; ring

/-- The settled Riccati equation, in whole numbers and thirds. -/
theorem cart_settled : Settled (cartP ι) (1 ⊗ₖ !![2, 3; 3, 6]) (cart ι κ even Y hY) := by
  have q : (cartP ι).Q + 1 ⊗ₖ !![2, 3; 3, 6] = 1 ⊗ₖ !![3, 3; 3, 6] := by
    change 1 ⊗ₖ !![1, 0; 0, 0] + _ = _
    rw [← kronecker_add]; congr 1; ext i j; fin_cases i <;> fin_cases j <;> simp; norm_num
  have hB : (cartP ι).Bᵀ = 1 ⊗ₖ !![0, 1] := by
    change (cartB ι)ᵀ = _; rw [cartB, lines_t]; congr 1; ext i j; fin_cases i; fin_cases j <;> rfl
  have hA : (cartP ι).Aᵀ = 1 ⊗ₖ !![1, 0; 1, 1] := by
    change (cartA ι)ᵀ = _; rw [cartA, lines_t]; congr 1; ext i j; fin_cases i <;> fin_cases j <;> rfl
  have eA : (cartP ι).A = 1 ⊗ₖ !![1, 1; 0, 1] := rfl
  have eB : (cartP ι).B = 1 ⊗ₖ !![0; 1] := rfl
  have eR : (cartP ι).R = 1 ⊗ₖ !![3] := rfl
  have eK : (cart ι κ even Y hY).K = 1 ⊗ₖ !![1 / 3, 1] := rfl
  have eM : (cart ι κ even Y hY).M = 1 ⊗ₖ !![9] := rfl
  have bs : (cartP ι).Bᵀ * ((cartP ι).Q + 1 ⊗ₖ !![2, 3; 3, 6]) = 1 ⊗ₖ !![3, 6] := by
    rw [q, hB, ← mul_kronecker_mul, Matrix.one_mul]; congr 1; ext i j; fin_cases i; fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
  refine ⟨?_, rfl, rfl, ?_, ?_, ?_⟩
  · rw [lines_t]; congr 1; ext i j; fin_cases i <;> fin_cases j <;> rfl
  · rw [bs, eB, eR, eM, ← mul_kronecker_mul, Matrix.one_mul, ← kronecker_add]; congr 1; ext i j; fin_cases i; fin_cases j; simp; norm_num
  · have h : (cart ι κ even Y hY).M * (cart ι κ even Y hY).K = (cartP ι).Bᵀ * ((cartP ι).Q + 1 ⊗ₖ !![2, 3; 3, 6]) * (cartP ι).A := by
      rw [bs, eM, eK, eA, ← mul_kronecker_mul, ← mul_kronecker_mul]; congr 1; ext i j; fin_cases i; fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
    rw [← h, nonsing_inv_mul_cancel_left _ _ (Slow.M_unit _)]
  · rw [q, hA, eA, eB, eK, ← mul_kronecker_mul, ← mul_kronecker_mul, ← mul_kronecker_mul, ← mul_kronecker_mul]
    simp only [Matrix.one_mul]; rw [lines_sub]; congr 1; ext i j; fin_cases i <;> fin_cases j <;> simp <;> norm_num

/-- `(1, -3, 3)`: they come from `λ² - λ + 1/3`, whose roots are the rule's own. -/
def weights (j : ℕ) : ℝ := if j = 0 then 1 else if j = 1 then -3 else 3

lemma weights_sq : ∑ j ∈ range (2 + 1), weights j ^ 2 = 19 := by simp [weights, sum_range_succ]; norm_num

/-- **The place now, less three times the next, and three times the one after, is `v`'s estimate and the kicks**, wherever the stretch began. -/
theorem cart_fades : Fades (cart ι κ even Y hY).H (cart ι κ even Y hY).L (2 + 1) weights := by
  have eL : (cart ι κ even Y hY).L = 1 ⊗ₖ !![1, 1; -1 / 3, 0] := cart_L ι
  have e2 : (cart ι κ even Y hY).L ^ 2 = 1 ⊗ₖ !![2 / 3, 1; -1 / 3, -1 / 3] := by
    rw [eL, sq, ← mul_kronecker_mul, Matrix.one_mul]; congr 1; ext i j; fin_cases i <;> fin_cases j <;> simp; norm_num
  have h0 : (1 : Matrix (ι × Fin 2) (ι × Fin 2) ℝ) - (3 : ℝ) • (cart ι κ even Y hY).L + (3 : ℝ) • (cart ι κ even Y hY).L ^ 2 = 0 := by
    rw [e2, eL, cart_one, ← kronecker_smul, ← kronecker_smul, lines_sub, ← kronecker_add]
    convert kronecker_zero (1 : Matrix ι ι ℝ) using 2
    ext i j; fin_cases i <;> fin_cases j <;> simp <;> norm_num
  constructor
  · simp [weights, sum_range_succ]
  · have h1 : ∑ j ∈ range (2 + 1), weights j • (cart ι κ even Y hY).L ^ (j + 1) = ((1 : Matrix (ι × Fin 2) (ι × Fin 2) ℝ) - (3 : ℝ) • (cart ι κ even Y hY).L + (3 : ℝ) • (cart ι κ even Y hY).L ^ 2) * (cart ι κ even Y hY).L := by
      simp only [weights, sum_range_succ, sum_range_zero, zero_add, ite_true, one_ne_zero, ite_false, pow_one, one_smul, Matrix.add_mul, Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul, ← pow_succ, ← sq]
      norm_num [sub_eq_add_neg]
    rw [h1, h0, Matrix.zero_mul, Matrix.mul_zero]
end Cart

section One
variable {O : Type*} [Fintype O] [Nonempty O] {κ : O → Unit × Fin 2 → ℝ} {even : ∑ o, κ o = 0} {Y : ℝ} {hY : 0 < Y} {h₀ : St (Unit × Fin 1)}

/-- **One line, however it is kicked, not at all among it: `N^(1/4)`**, by the agent that goes for its mean and a stray and holds both for three acts. -/
theorem cart_quarter (hμ : h₀.1 = 0) : ∃ C : ℝ, ∀ (N : ℕ) q x₀, 0 < N → ∫⁻ w, bel h₀ w * (cart Unit κ even Y hY).lost 2 coin N 0 0 q x₀ w h₀ ≤ ENNReal.ofReal (C * (N : ℝ) ^ (1 / 4 : ℝ)) := by
  refine quarter cart_fades (fun t l => coin_meas t l) (coin_fair _) hμ ((), 0) one_pos fun x => ?_
  have : (univ : Finset (Unit × Fin 1)).erase ((), 0) = ∅ := by decide
  rw [this, sum_empty, mul_zero, Body.W_form]; exact lot_nonneg fun _ => sq_nonneg _

/-- **One line with any kick at all, to the place or only to the speed: a log.** -/
theorem cart_log (hμ : h₀.1 = 0) (kick : ∃ o, κ o ≠ 0) : ∃ C : ℝ, ∀ (N : ℕ) q x₀, 0 < N → ∫⁻ w, bel h₀ w * (cart Unit κ even Y hY).lost 2 coin N 0 0 q x₀ w h₀ ≤ ENNReal.ofReal (C * (1 + Real.log N)) := by
  set D := cart Unit κ even Y hY with hD
  have hc := fades D.H D.L D.hold
  have key : (D.as hc.one).W.PosDef := by
    refine reached.2 fun x hx => ?_
    have x0 : x ((), 0) ≠ 0 := fun h => hx (by ext ⟨⟨⟩, a⟩; fin_cases a; exact h)
    obtain ⟨o, ho⟩ := kick
    have e0 : x ⬝ᵥ D.H *ᵥ (D.L ^ 0 *ᵥ D.κ o) = x ((), 0) * κ o ((), 0) := by
      rw [pow_zero, one_mulVec]; change x ⬝ᵥ cartH Unit *ᵥ κ o = _
      simp [cartH, mulVec, dotProduct, Fintype.sum_prod_type]
    have e1 : x ⬝ᵥ D.H *ᵥ (D.L ^ 1 *ᵥ D.κ o) = x ((), 0) * (κ o ((), 0) + κ o ((), 1)) := by
      rw [pow_one]; change x ⬝ᵥ cartH Unit *ᵥ ((cartA Unit - cartB Unit * cartK Unit) *ᵥ κ o) = _
      rw [cart_L]; simp [cartH, mulVec, dotProduct, Fintype.sum_prod_type]
    by_cases h : κ o ((), 0) = 0
    · refine ⟨1, o, ?_⟩
      rw [e1, h, zero_add]
      exact mul_ne_zero x0 fun h1 => ho (by ext ⟨⟨⟩, a⟩; fin_cases a; exacts [h, h1])
    · exact ⟨0, o, by rw [e0]; exact mul_ne_zero x0 h⟩
  have r2 : Fintype.card (Unit × Fin 2) = 2 := by simp
  revert hc; rw [r2]; intro hc key
  exact log hc (fun t l => coin_meas t l) (coin_fair _) hμ key
end One

section Two
open Ladder LossyMemory NearBest
open Gait hiding life
open LinearFloor hiding Asks loss lost Felt drift best_sub loss_cont level_act strays_step strays level_floor level_root

lemma two_form (a b c : ℝ) (x : Fin 2 × Fin 2 → ℝ) : x ⬝ᵥ ((1 : Matrix (Fin 2) (Fin 2) ℝ) ⊗ₖ !![a, b; b, c]) *ᵥ x = ∑ i, (a * x (i, 0) ^ 2 + 2 * b * x (i, 0) * x (i, 1) + c * x (i, 1) ^ 2) := by
  simp [mulVec, dotProduct, Fintype.sum_prod_type, Fin.sum_univ_two, kroneckerMap_apply]; ring

lemma two_pos {a b c : ℝ} (ha : 0 < a) (h : b ^ 2 < a * c) : ((1 : Matrix (Fin 2) (Fin 2) ℝ) ⊗ₖ !![a, b; b, c]).PosDef := by
  have e : ∀ y z : ℝ, a * y ^ 2 + 2 * b * y * z + c * z ^ 2 = ((a * y + b * z) ^ 2 + (a * c - b ^ 2) * z ^ 2) / a := fun y z => by field_simp; ring
  have nn : ∀ y z : ℝ, 0 ≤ a * y ^ 2 + 2 * b * y * z + c * z ^ 2 := fun y z => by
    rw [e]; have : 0 < a * c - b ^ 2 := by linarith
    positivity
  refine PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
  · rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, lines_t]; congr 1; ext i j; fin_cases i <;> fin_cases j <;> rfl
  · rw [star_trivial, two_form]
    refine lt_of_le_of_ne (sum_nonneg fun i _ => nn _ _) fun h0 => hx ?_
    have h1 := (sum_eq_zero_iff_of_nonneg fun i _ => nn (x (i, 0)) (x (i, 1))).1 h0.symm
    ext ⟨i, l⟩
    have h2 := h1 i (mem_univ _)
    rw [e, div_eq_zero_iff, or_iff_left ha.ne'] at h2
    have p : 0 < a * c - b ^ 2 := by linarith
    have z0 : x (i, 1) = 0 := by
      have : (a * c - b ^ 2) * x (i, 1) ^ 2 = 0 := by have := sq_nonneg (a * x (i, 0) + b * x (i, 1)); have := mul_nonneg p.le (sq_nonneg (x (i, 1))); linarith
      simpa [p.ne'] using this
    have y0 : x (i, 0) = 0 := by rw [z0] at h2; simpa [ha.ne'] using h2
    fin_cases l; exacts [y0, z0]

/-- **Two lines and no kicks: `√N` at least**, for any agent on any record of places. With `root`, `√N` is the order there. -/
theorem cart_floor {X H : Type*} [Fintype X] {O : Type*} [Fintype O] [Nonempty O] {κ : O → Fin 2 × Fin 2 → ℝ} {ev : ∑ o, κ o = 0} {Y : ℝ} {hY : 0 < Y} {χ : Kicks (Fin 2 × Fin 2) X} (still : χ.W = 0)
    {G : (Fin 2 × Fin 2 → ℝ) → (Fin 2 × Fin 1 → ℝ) → ℝ} {b : H → Fin 2 × Fin 2 → ℝ} {nx : H → (Fin 2 × Fin 1 → ℝ) → X × Bool → H} (hG : ∀ z a, Y ≤ G z a) {ρ : ℝ} (hρ : 0 < ρ)
    (hb : ∀ h a o, b (nx h a o) = lands (cartP (Fin 2)) χ (b h) a o.1) (h₀ : H) :
    ∃ g : Fin 1 × Bool → Fin 2 × Fin 1 → ℝ, ∃ C : ℝ, 0 < C ∧ ∃ N₀ : ℕ, ∀ (σ : ℕ → H → Fin 2 × Fin 1 → ℝ) (N : ℕ), N₀ ≤ N →
      C * Y * √N ≤ ∫ t, toll (life (cartP (Fin 2)) χ G b nx ((cart (Fin 2) κ ev Y hY).Hᵀ *ᵥ world g 0 ρ t)) σ (fun n h => (cart (Fin 2) κ ev Y hY).lacks (world g 0 ρ t) (b h) (σ n h)) N h₀ ∂even 1 := by
  have q : (cartP (Fin 2)).Q + 1 ⊗ₖ !![2, 3; 3, 6] = 1 ⊗ₖ !![3, 3; 3, 6] := by
    change 1 ⊗ₖ !![1, 0; 0, 0] + _ = _
    rw [← kronecker_add]; congr 1; ext i j; fin_cases i <;> fin_cases j <;> simp; norm_num
  have q' : (cartP (Fin 2)).Q + (cart (Fin 2) κ ev Y hY).Kᵀ * (cartP (Fin 2)).R * (cart (Fin 2) κ ev Y hY).K = 1 ⊗ₖ !![4 / 3, 1; 1, 3] := by
    change 1 ⊗ₖ !![1, 0; 0, 0] + (cartK (Fin 2))ᵀ * (1 ⊗ₖ !![3]) * cartK (Fin 2) = _
    rw [cartK, lines_t, ← mul_kronecker_mul, ← mul_kronecker_mul, Matrix.one_mul, Matrix.one_mul, ← kronecker_add]; congr 1; ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply]; norm_num
  have pV : ((cartP (Fin 2)).Q + 1 ⊗ₖ !![2, 3; 3, 6]).PosDef := by rw [q]; exact two_pos (by norm_num) (by norm_num)
  obtain ⟨ϑ, t0, t1, st⟩ := steadies _ (cart_settled (κ := κ) (even := ev) (hY := hY)) pV (by rw [q']; exact two_pos (by norm_num) (by norm_num))
  let g : Fin 1 × Bool → Fin 2 × Fin 1 → ℝ := fun j => Pi.single (if j.2 then 1 else 0, 0) 1
  have pl : Planes (cart (Fin 2) κ ev Y hY).E g 0 := by
    rw [cart_E]
    refine ⟨fun i j => ?_, fun i => by simp⟩
    obtain ⟨i, a⟩ := i; obtain ⟨j, b⟩ := j
    fin_cases i; fin_cases j; cases a <;> cases b <;> simp [g]
  obtain ⟨C, hC, N₀, h⟩ := dead_root (cart (Fin 2) κ ev Y hY) (P := cartP (Fin 2)) rfl rfl pV t0 t1 st one_pos pl (fun j i => by rw [still, zero_mulVec]) hY hG hρ hb h₀
  exact ⟨g, C, hC, N₀, fun σ N hN => by simpa using h σ N hN⟩
end Two


end Delayed
end Bamdp

#print axioms Bamdp.Delayed.can_hold
#print axioms Bamdp.Delayed.Slow.lacks_eq
#print axioms Bamdp.Delayed.fades
#print axioms Bamdp.Delayed.tot_fades
#print axioms Bamdp.Delayed.ends_le
#print axioms Bamdp.Delayed.loses
#print axioms Bamdp.Delayed.coin_fair
#print axioms Bamdp.Delayed.best_fair
#print axioms Bamdp.Delayed.kicks_tell
#print axioms Bamdp.Delayed.reached
#print axioms Bamdp.Delayed.root
#print axioms Bamdp.Delayed.log
#print axioms Bamdp.Delayed.quarter
#print axioms Bamdp.Delayed.one_act
#print axioms Bamdp.Delayed.level_floor
#print axioms Bamdp.Delayed.level_root
#print axioms Bamdp.Delayed.late_root
#print axioms Bamdp.Delayed.dead_root
#print axioms Bamdp.Delayed.steadies
#print axioms Bamdp.Delayed.cart_E
#print axioms Bamdp.Delayed.cart_settled
#print axioms Bamdp.Delayed.cart_fades
#print axioms Bamdp.Delayed.cart_quarter
#print axioms Bamdp.Delayed.cart_log
#print axioms Bamdp.Delayed.cart_floor
