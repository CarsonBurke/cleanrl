import BamdpOneLineMemory
import BamdpHeldPrice

/-!
# An erase that stays honest: keys in any directions

**In short.** An erase that leaves the held mean where it is and gives up certainty only is honest, with no factor that
multiplies up. So `k` keys in ANY directions and one mean, `(k + 1) d` numbers, live a whole life within `6 V* + 2 N tail` of any agent
that holds its whole record and asks by its answers, for a square top and any correlated first belief. The honesty is in the
MEAN over lives, and it needs the small memory's own asks and erases to hang on what it holds as doubt, not on its answers. By record nobody
can have it. If they do hang on the answers: on fixed axes the price is a logarithm; with free directions there is none:
a rule with one key that asks across its held mean goes wrong without end while it says a doubt of at most `2`.

`L₀`: certainty at first, `G`: what is held beside it, `T`: a telling, `D`: what errors cost, `lies D L₀ G = tr D (L₀ + G)⁻¹`: the held doubt.
A write is the filter's with what is HELD for its gain: that is the erase along the key and the write along the doubt. (Published KDA writes along the key: `plain_write`.)

*The erase*
* `erase`: from any `G` to some `G' ≤ G` of rank `k`. It gives away at most what the best reading in `k` directions of the told spread `L₀⁻¹ - (L₀ + G)⁻¹` misses, by the weights `D`; `erase_tail`: so at most the tail of the first spread.
  `keys`: rank `k` is `k` keys, `G = U Uᵀ`.
* `Careful.less`, `joseph`, `write_careful`: erase and write keep what is held careful. `moved`: only a move of the mean needs a factor `1 + s`.
* `plain_write`: a write along the key is not careful with the filter's spread. It is with its own (`joseph`), which is wider.

*A life*
* `careful_life`: careful for a whole life, any erases, asks not by answers.
* `line_exists`, `paid`, `reached`, `held`: the line that prices an ask and an erase by the same held doubt. `any_floor`, `beside`: against any agent on its whole record.
* `tail_floor`: a memory read along `k` FIXED directions must pay the tail each day (not a floor for this store, which holds a whole mean).

*When asks or erases look at the answers*
* `no_record_care`: any rule that is careful on each record says, after one telling however exact, at least a quarter of the spread it held before.
* `nats`: for any error there was, one telling adds at most `tr (C' T)` to the error by the held certainty; an erase adds nothing.
* `fooled`: and that much it can add, day by day, without end. The held doubt times what was told again is a bound (`true_loss` in the review). Two weights, one key, asks across the held mean.
* `axis_step`, `axis_life`, `factor`, `axes_life`: with keys on axes that stay put, asks and erases may hang on anything; the true loss is within `4 log (|κ| N (Y + 2 N))` of what is held. The factor isn't in the agent.

*Corners*
* `corner_loss`: at most `q / s + s` for each `s > 0`, so twice the root of the held doubt `q = tr D C`.

| | |
|---|---|
| one erase to `k` keys, keys in any directions | gives up at most the tail |
| the line for `N` days | `2 c₀ + 4 best N + 2 N tail`, and the slack |
| beside any agent on its whole record | `6 V* + 2 N tail`, and the slack |
| asks and erases by answers, fixed axes | times `4 log (|κ| N (Y + 2 N))` |
| asks by the held mean, free directions | not bounded by the held doubt alone |

**The keys aren't needed for `beside`**: no ask hangs on an answer there, so a list made before the life and the mean alone do it with no tail (`by_clock` in `review/untilwrong/UntilWrongHonestErase.lean`). `fooled` is a built rule: the line never is it (`pays_only`), and living by the mean mends it (`living_mends`).

**What it does not say.** The moves are known, the top is square (corners: `corner_loss` alone). `L₀`, `D` and `A` belong to the program and aren't counted in the store.
What is asked is any telling in a cone, at the price `tr (A T)`; a price for each ask by itself, or for the act, isn't here. The noise of the small memory's
own tellings may be of any law for the line's side, but must be new; the rival's side is its loss only for a normal belief and normal noise; it is normal in `axes_life`. That the rival's doubt is `(L₀ + all told)⁻¹` whatever its asks
hung on is from the other files, not proved again. `tail` as the sum of the least eigenvalues is by hand.
`tail_floor` is for a reading in fixed directions; the line's own keys move, so it's no floor for every memory of `(k + 1) d` numbers. How to FIND the
least of the line is not said. `fooled` has asks AND erases by the held mean. In a small run (two weights, one key, 400 to 3000 days, computed) the asks were to blame:
asks by the clock with erases by the held mean stayed under the held doubt, asks across the held mean with erases by the clock did not, and with
erases by the held doubt they were up to a fifth or so above it at the end, still rising slowly (8.3 times at first spreads 1 and ¼, in the review). Nothing is proved on those.

**Not new in kind**, from memory, not looked up: consistent or conservative filters and covariance intersection (hold a spread that is
surely wide enough), Joseph's form, frequent directions and sketched least squares or bandits (`k` directions and the tail), self-normalised bounds (the logarithm).
`BamdpFewKept` and `BamdpOwnStep` have the older small memory with a doubt for hope. No hope here.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace HonestErase
open PricedEpisodes (Under undo form_swap inv_under inv_form_ge)

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-! ### Matrices -/

lemma under_of {A B : Matrix ι ι ℝ} (h : (B - A).PosSemidef) : Under A B := fun y => by
  have := h.dotProduct_mulVec_nonneg y
  rw [star_trivial, sub_mulVec, dotProduct_sub] at this; linarith

lemma semi_of {A B : Matrix ι ι ℝ} (hA : A.IsHermitian) (hB : B.IsHermitian) (h : Under A B) : (B - A).PosSemidef :=
  .of_dotProduct_mulVec_nonneg (hB.sub hA) fun y => by rw [star_trivial, sub_mulVec, dotProduct_sub]; linarith [h y]

lemma form_nn {A : Matrix ι ι ℝ} (hA : A.PosSemidef) (y : ι → ℝ) : 0 ≤ y ⬝ᵥ A *ᵥ y := by simpa using hA.dotProduct_mulVec_nonneg y

lemma form_mul {κ : Type*} [Fintype κ] (M : Matrix κ ι ℝ) (A : Matrix ι ι ℝ) (y : κ → ℝ) : y ⬝ᵥ (M * A * Mᵀ) *ᵥ y = (Mᵀ *ᵥ y) ⬝ᵥ A *ᵥ (Mᵀ *ᵥ y) := by
  rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]

lemma semi_mul {κ : Type*} [Fintype κ] {A : Matrix ι ι ℝ} (hA : A.PosSemidef) (M : Matrix κ ι ℝ) : (M * A * Mᵀ).PosSemidef := by simpa using hA.mul_mul_conjTranspose_same M

lemma semi_sq {κ : Type*} [Fintype κ] (M : Matrix ι κ ℝ) : (M * Mᵀ).PosSemidef := by simpa using posSemidef_self_mul_conjTranspose M

lemma tr_rows (R A : Matrix ι ι ℝ) : (Rᵀ * R * A).trace = ∑ i, R i ⬝ᵥ A *ᵥ R i := by
  rw [Matrix.mul_assoc, trace_mul_comm, trace]
  refine sum_congr rfl fun i _ => ?_
  simp only [diag_apply, Matrix.mul_assoc, Matrix.mul_apply, dotProduct, mulVec, transpose_apply]

lemma tr_mono {D A B : Matrix ι ι ℝ} (hD : D.PosSemidef) (h : Under A B) : (D * A).trace ≤ (D * B).trace := by
  obtain ⟨R, rfl⟩ := HeldPrice.root hD
  rw [tr_rows, tr_rows]; exact sum_le_sum fun i _ => h _

lemma tr_nn {D A : Matrix ι ι ℝ} (hD : D.PosSemidef) (h : A.PosSemidef) : 0 ≤ (D * A).trace := by
  obtain ⟨R, rfl⟩ := HeldPrice.root hD
  rw [tr_rows]; exact sum_nonneg fun i _ => form_nn h _

/-- The right-angled projection on what `Y` reaches, as `Y F`. -/
lemma reach {κ : Type*} [Fintype κ] [DecidableEq κ] (Y : Matrix ι κ ℝ) : ∃ F : Matrix κ ι ℝ, (Y * F)ᵀ = Y * F ∧ Y * F * (Y * F) = Y * F ∧ Y * F * Y = Y := by
  have hS : (Y * Yᵀ).PosSemidef := by simpa using posSemidef_self_mul_conjTranspose Y
  set l := hS.1.eigenvalues with hl
  set U : Matrix ι ι ℝ := (hS.1.eigenvectorUnitary).1 with hU
  have uu : Uᵀ * U = 1 := by simpa [star_eq_conjTranspose] using Unitary.coe_star_mul_self hS.1.eigenvectorUnitary
  have sp : Y * Yᵀ = U * diagonal l * Uᵀ := by
    have := hS.1.spectral_theorem
    rw [Unitary.conjStarAlgAut_apply] at this
    simpa [star_eq_conjTranspose, hU, hl, Function.comp_def] using this
  let J := U * diagonal (fun i => (l i)⁻¹) * Uᵀ
  have mul : ∀ a b : ι → ℝ, U * diagonal a * Uᵀ * (U * diagonal b * Uᵀ) = U * diagonal (fun i => a i * b i) * Uᵀ := fun a b => by
    calc _ = U * diagonal a * (Uᵀ * U) * diagonal b * Uᵀ := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [uu, Matrix.mul_one, Matrix.mul_assoc U, diagonal_mul_diagonal]
  have P : Y * (Yᵀ * J) = U * diagonal (fun i => l i * (l i)⁻¹) * Uᵀ := by rw [← Matrix.mul_assoc, sp, mul]
  have sq : ∀ i, l i * (l i)⁻¹ * (l i * (l i)⁻¹) = l i * (l i)⁻¹ := fun i => by
    rcases eq_or_ne (l i) 0 with h | h
    · simp [h]
    · rw [mul_inv_cancel₀ h, one_mul]
  have sy : (Y * (Yᵀ * J))ᵀ = Y * (Yᵀ * J) := by rw [P]; simp [transpose_mul, Matrix.mul_assoc]
  refine ⟨Yᵀ * J, sy, by rw [P, mul]; simp only [sq], ?_⟩
  set Q := Y * (Yᵀ * J) with hQ
  have z : (Y - Q * Y) * (Y - Q * Y)ᵀ = 0 := by
    have a1 : Q * (Y * Yᵀ) = Y * Yᵀ := by
      have : (fun i => l i * (l i)⁻¹ * l i) = l := funext fun i => by
        rcases eq_or_ne (l i) 0 with h | h
        · simp [h]
        · rw [mul_inv_cancel₀ h, one_mul]
      rw [P, sp, mul, this]
    calc _ = Y * Yᵀ - Q * (Y * Yᵀ) - (Y * Yᵀ - Q * (Y * Yᵀ)) * Qᵀ := by rw [transpose_sub, transpose_mul]; simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_assoc]
      _ = 0 := by rw [a1]; simp
  have : Y - Q * Y = 0 := by
    have h : ((Y - Q * Y)ᵀ)ᴴ * (Y - Q * Y)ᵀ = 0 := by simpa using z
    rw [← transpose_transpose (Y - Q * Y), conjTranspose_mul_self_eq_zero.1 h, transpose_zero]
  exact (sub_eq_zero.1 this).symm

/-! ### What a store of `k` keys must leave open -/

section Store
variable {D L₀ G T : Matrix ι ι ℝ} {k : ℕ}

/-- What isn't known: the spread `(L₀ + G)⁻¹` by the weights `D`. `L₀` is known at first, `G` is told and held. -/
noncomputable def lies (D L₀ G : Matrix ι ι ℝ) : ℝ := (D * (L₀ + G)⁻¹).trace

/-- What a reading `L` of the spread `C` leaves open. -/
noncomputable def misses (D C L : Matrix ι ι ℝ) : ℝ := (D * ((1 - L) * C * (1 - L)ᵀ)).trace

/-- **The tail**: what the best reading of rank `k` leaves open. (By hand: the sum of all but the `k` greatest eigenvalues of `D ^ ½ C D ^ ½`.) -/
noncomputable def tail (k : ℕ) (D C : Matrix ι ι ℝ) : ℝ := ⨅ L : {L : Matrix ι ι ℝ // L.rank ≤ k}, misses D C L

lemma misses_nn (hD : D.PosSemidef) {C : Matrix ι ι ℝ} (hC : C.PosSemidef) (L : Matrix ι ι ℝ) : 0 ≤ misses D C L := tr_nn hD (semi_mul hC _)
instance : Nonempty {L : Matrix ι ι ℝ // L.rank ≤ k} := ⟨⟨0, by simp⟩⟩
lemma tail_nn (hD : D.PosSemidef) {C : Matrix ι ι ℝ} (hC : C.PosSemidef) : 0 ≤ tail k D C := le_ciInf fun _ => misses_nn hD hC _
lemma tail_le (hD : D.PosSemidef) {C : Matrix ι ι ℝ} (hC : C.PosSemidef) {L : Matrix ι ι ℝ} (hL : L.rank ≤ k) : tail k D C ≤ misses D C L :=
  ciInf_le (f := fun L : {L : Matrix ι ι ℝ // L.rank ≤ k} => misses D C L) ⟨0, by rintro _ ⟨_, rfl⟩; exact misses_nn hD hC _⟩ ⟨L, hL⟩

lemma psd_inv_sub (h₀ : L₀.PosDef) (hG : G.PosSemidef) : (L₀⁻¹ - (L₀ + G)⁻¹).PosSemidef :=
  semi_of (h₀.add_posSemidef hG).inv.1 h₀.inv.1 (inv_under h₀ (h₀.add_posSemidef hG) (under_of (by simpa using hG)))

/-- **An erase down to `k` keys**, for keys in any directions. The mean stays; only certainty is given up: what is held after, `G'`, is no more than what was held. It leaves open at most what the best reading in `k` directions of the TOLD spread `L₀⁻¹ - (L₀ + G)⁻¹` misses. -/
theorem erase (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hG : G.PosSemidef) {L : Matrix ι ι ℝ} (hL : L.rank ≤ k) :
    ∃ G' : Matrix ι ι ℝ, G'.PosSemidef ∧ Under G' G ∧ G'.rank ≤ k ∧ lies D L₀ G' ≤ lies D L₀ G + misses D (L₀⁻¹ - (L₀ + G)⁻¹) L := by
  have hP := h₀.add_posSemidef hG
  set C := (L₀ + G)⁻¹ with hC
  have hQ := psd_inv_sub h₀ hG
  rw [← hC] at hQ
  set Q := L₀⁻¹ - C with hQd
  obtain ⟨B', hB⟩ := HeldPrice.root hQ
  set B := B'ᵀ with hBd
  have hB : Q = B * Bᵀ := by rw [hB, hBd, transpose_transpose]
  obtain ⟨F, s, i, r⟩ := reach (L * B)ᵀ
  set Pj := (L * B)ᵀ * F with hPj
  have r' : L * B * Pj = L * B := by have := congrArg transpose r; rwa [transpose_mul, s, transpose_transpose] at this
  have i' : (1 - Pj) * (1 - Pj)ᵀ = 1 - Pj := by 
    have : (1 - Pj) * (1 - Pj) = 1 - Pj - Pj + Pj * Pj := by noncomm_ring
    rw [transpose_sub, transpose_one, s, this, i]; abel
  have pp : Pj.PosSemidef := by
    have h : Pj * Pjᵀ = Pj := by rw [s, i]
    have := semi_sq Pj; rwa [h] at this
  have p1 : (1 - Pj).PosSemidef := by have := semi_sq (1 - Pj); rwa [i'] at this
  set Γ := B * Pj * Bᵀ with hΓ
  have g0 : Γ.PosSemidef := semi_mul pp B
  have g1 : (Q - Γ).PosSemidef := by
    have h : Q - Γ = B * (1 - Pj) * Bᵀ := by rw [hB, hΓ, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one]
    rw [h]; exact semi_mul p1 B
  set C' := L₀⁻¹ - Γ with hC'
  have c' : C' = C + (Q - Γ) := by rw [hC', hQd]; abel
  have pd : C'.PosDef := by rw [c']; exact hP.inv.add_posSemidef g1
  have inv0 : ∀ {A : Matrix ι ι ℝ}, A.PosDef → A⁻¹⁻¹ = A := fun {A} h => nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 h.isUnit)
  refine ⟨C'⁻¹ - L₀, ?_, ?_, ?_, ?_⟩
  · refine semi_of h₀.1 pd.inv.1 ?_
    have := inv_under pd h₀.inv (under_of (by rw [hC']; simpa using g0)); rwa [inv0 h₀] at this
  · intro y
    have := inv_under hP.inv pd (under_of (by rw [c', add_sub_cancel_left]; exact g1)) y
    rw [inv0 hP, add_mulVec, dotProduct_add] at this
    rw [sub_mulVec, dotProduct_sub]; linarith
  · have e : C'⁻¹ - L₀ = C'⁻¹ * Γ * L₀ := by
      have u1 : C'⁻¹ * C' = 1 := nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 pd.isUnit)
      have u2 : L₀⁻¹ * L₀ = 1 := nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 h₀.isUnit)
      have : Γ = L₀⁻¹ - C' := by rw [hC']; abel
      rw [this, Matrix.mul_sub, Matrix.sub_mul, u1, Matrix.mul_assoc, u2]; simp
    rw [e]
    calc _ ≤ Γ.rank := (rank_mul_le_left _ _).trans (rank_mul_le_right _ _)
      _ ≤ Pj.rank := (rank_mul_le_left _ _).trans (rank_mul_le_right _ _)
      _ ≤ (L * B)ᵀ.rank := rank_mul_le_left _ _
      _ ≤ L.rank := by rw [rank_transpose]; exact rank_mul_le_left _ _
      _ ≤ k := hL
  · rw [lies, lies, add_sub_cancel, inv0 pd, c', Matrix.mul_add, trace_add]
    refine add_le_add le_rfl ?_
    obtain ⟨R, hR⟩ := HeldPrice.root hD
    have hb : ∀ X : Matrix ι ι ℝ, (Rᵀ * R * X).trace = (R * X * Rᵀ).trace := fun X => by rw [Matrix.mul_assoc, trace_mul_comm, Matrix.mul_assoc]
    set X := R * (1 - L) * B with hX
    have x1 : X * (1 - Pj) = R * B * (1 - Pj) := by
      have : X * (1 - Pj) = R * B * (1 - Pj) - R * (L * B - L * B * Pj) := by rw [hX]; noncomm_ring
      rw [this, r']; simp
    have e1 : R * (Q - Γ) * Rᵀ = X * (1 - Pj) * Xᵀ := by
      calc _ = R * B * ((1 - Pj) * (1 - Pj)ᵀ) * (R * B)ᵀ := by rw [i', hB, hΓ, transpose_mul]; noncomm_ring
        _ = (R * B * (1 - Pj)) * (R * B * (1 - Pj))ᵀ := by rw [transpose_mul (R * B)]; simp only [Matrix.mul_assoc]
        _ = X * ((1 - Pj) * (1 - Pj)ᵀ) * Xᵀ := by rw [← x1, transpose_mul]; simp only [Matrix.mul_assoc]
        _ = _ := by rw [i']
    have e2 : R * ((1 - L) * Q * (1 - L)ᵀ) * Rᵀ = X * (1 - Pj) * Xᵀ + X * Pj * Xᵀ := by
      rw [hX, hB]; simp only [transpose_mul, transpose_sub, transpose_one]; noncomm_ring
    rw [misses, hR, hb, hb, e1, e2, trace_add]
    exact le_add_of_nonneg_right (semi_mul pp X).trace_nonneg

/-- So it leaves open at most the tail of the PRIOR's spread, whatever was told. -/
lemma erase_tail (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hG : G.PosSemidef) {L : Matrix ι ι ℝ} (hL : L.rank ≤ k) :
    ∃ G' : Matrix ι ι ℝ, G'.PosSemidef ∧ Under G' G ∧ G'.rank ≤ k ∧ lies D L₀ G' ≤ lies D L₀ G + misses D L₀⁻¹ L := by
  obtain ⟨G', a, b, c, e⟩ := erase hD h₀ hG hL
  refine ⟨G', a, b, c, e.trans (add_le_add le_rfl (tr_mono hD fun y => ?_))⟩
  rw [form_mul, form_mul, sub_mulVec, dotProduct_sub]
  linarith [form_nn (h₀.add_posSemidef hG).inv.posSemidef ((1 - L)ᵀ *ᵥ y)]

/-! ### What is held is careful, in the mean over lives -/

section Careful
variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {e ν : Ω → ι → ℝ} {C C' Λ : Matrix ι ι ℝ}

/-- **Careful**: what the held mean has wrong, `e`, has in no direction a greater mean square than the held spread `C` says. In the mean over lives (over all that may have been told), not on each record. -/
def Careful (P : Measure Ω) (e : Ω → ι → ℝ) (C : Matrix ι ι ℝ) : Prop := (∀ i, MemLp (fun ω => e ω i) 2 P) ∧ ∀ x : ι → ℝ, ∫ ω, (x ⬝ᵥ e ω) ^ 2 ∂P ≤ x ⬝ᵥ C *ᵥ x

/-- The noise of a telling `T`: new, of the size `T`, and it hangs together with no error there was. -/
def Fresh (P : Measure Ω) (e ν : Ω → ι → ℝ) (T : Matrix ι ι ℝ) : Prop := Careful P ν T ∧ ∀ x y : ι → ℝ, ∫ ω, (x ⬝ᵥ e ω) * (y ⬝ᵥ ν ω) ∂P = 0

lemma lp (h : ∀ i, MemLp (fun ω => e ω i) 2 P) (x : ι → ℝ) : MemLp (fun ω => x ⬝ᵥ e ω) 2 P := by
  simpa [dotProduct] using memLp_finsetSum univ fun i _ => (h i).const_mul (x i)

/-- **To give up certainty and leave the mean is careful always.** No factor, nothing to multiply up. -/
lemma Careful.less (h : Careful P e C) (hu : Under C C') : Careful P e C' := ⟨h.1, fun x => (h.2 x).trans (hu x)⟩

/-- Joseph's form: any gain, and what it leaves. -/
lemma joseph (h : Careful P e C) (hν : Fresh P e ν T) (A K : Matrix ι ι ℝ) : Careful P (fun ω => A *ᵥ e ω - K *ᵥ ν ω) (A * C * Aᵀ + K * T * Kᵀ) := by
  have d : ∀ (A : Matrix ι ι ℝ) (x y : ι → ℝ), x ⬝ᵥ A *ᵥ y = (Aᵀ *ᵥ x) ⬝ᵥ y := fun A x y => by rw [dotProduct_mulVec, ← mulVec_transpose]
  refine ⟨fun i => ?_, fun x => ?_⟩
  · have := (lp h.1 (A i)).sub (lp hν.1.1 (K i)); exact this
  have m1 := lp h.1 (Aᵀ *ᵥ x)
  have m2 := lp hν.1.1 (Kᵀ *ᵥ x)
  have i12 : Integrable (fun ω => (Aᵀ *ᵥ x) ⬝ᵥ e ω * (Kᵀ *ᵥ x) ⬝ᵥ ν ω) P := m1.integrable_mul m2
  have e1 : ∀ ω, (x ⬝ᵥ (A *ᵥ e ω - K *ᵥ ν ω)) ^ 2 = ((Aᵀ *ᵥ x) ⬝ᵥ e ω) ^ 2 - 2 * ((Aᵀ *ᵥ x) ⬝ᵥ e ω * (Kᵀ *ᵥ x) ⬝ᵥ ν ω) + ((Kᵀ *ᵥ x) ⬝ᵥ ν ω) ^ 2 := fun ω => by rw [dotProduct_sub, d, d]; ring
  simp only [e1]
  rw [integral_add (show Integrable (fun ω => ((Aᵀ *ᵥ x) ⬝ᵥ e ω) ^ 2 - 2 * ((Aᵀ *ᵥ x) ⬝ᵥ e ω * (Kᵀ *ᵥ x) ⬝ᵥ ν ω)) P from m1.integrable_sq.sub (i12.const_mul 2)) m2.integrable_sq, integral_sub m1.integrable_sq (i12.const_mul 2), integral_const_mul, hν.2, add_mulVec, dotProduct_add, form_mul, form_mul]
  linarith [h.2 (Aᵀ *ᵥ x), hν.1.2 (Kᵀ *ᵥ x)]

/-- What the mean has wrong after a telling `T v + ν`, taken in with the HELD spread for its gain: the filter's write, read along the key and written along the doubt. -/
lemma write_error (hΛ : Λ.PosDef) (hT : T.PosSemidef) (v m ν : ι → ℝ) : v - (m + (Λ + T)⁻¹ *ᵥ (T *ᵥ v + ν - T *ᵥ m)) = ((Λ + T)⁻¹ * Λ) *ᵥ (v - m) - (Λ + T)⁻¹ *ᵥ ν := by
  have h := (undo (hΛ.add_posSemidef hT) (v - m)).2
  rw [add_mulVec, mulVec_add] at h
  have : T *ᵥ v + ν - T *ᵥ m = T *ᵥ (v - m) + ν := by rw [mulVec_sub]; abel
  rw [this, mulVec_add, ← mulVec_mulVec]
  calc _ = (v - m) - (Λ + T)⁻¹ *ᵥ T *ᵥ (v - m) - (Λ + T)⁻¹ *ᵥ ν := by abel
    _ = _ := by nth_rw 1 [← h]; abel

/-- **That write is careful with the spread it says**, though the mean and the spread it began with weren't exact. -/
theorem write_careful (hΛ : Λ.PosDef) (hT : T.PosSemidef) (h : Careful P e Λ⁻¹) (hν : Fresh P e ν T) : Careful P (fun ω => ((Λ + T)⁻¹ * Λ) *ᵥ e ω - (Λ + T)⁻¹ *ᵥ ν ω) (Λ + T)⁻¹ := by
  have hP := hΛ.add_posSemidef hT
  have s1 : ((Λ + T)⁻¹)ᵀ = (Λ + T)⁻¹ := by simpa using hP.inv.1.eq
  have s2 : Λᵀ = Λ := by simpa using hΛ.1.eq
  have u1 : Λ⁻¹ * Λ = 1 := nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 hΛ.isUnit)
  have u2 : (Λ + T) * (Λ + T)⁻¹ = 1 := mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 hP.isUnit)
  have := joseph h hν ((Λ + T)⁻¹ * Λ) (Λ + T)⁻¹
  have e : (Λ + T)⁻¹ * Λ * Λ⁻¹ * ((Λ + T)⁻¹ * Λ)ᵀ + (Λ + T)⁻¹ * T * ((Λ + T)⁻¹)ᵀ = (Λ + T)⁻¹ := by
    calc _ = (Λ + T)⁻¹ * (Λ * (Λ⁻¹ * Λ) + T) * (Λ + T)⁻¹ := by rw [transpose_mul, s1, s2]; noncomm_ring
      _ = (Λ + T)⁻¹ * ((Λ + T) * (Λ + T)⁻¹) := by rw [u1, Matrix.mul_one, Matrix.mul_assoc]
      _ = _ := by rw [u2, Matrix.mul_one]
  rwa [e] at this

/-- If the MEAN is moved by `δ` the spread must grow by a factor too, `1 + s` for some `s > 0`. There is no need to: `less`. -/
lemma moved (h : Careful P e C) (δ : ι → ℝ) {s : ℝ} (hs : 0 < s) : Careful P (fun ω => e ω - δ) ((1 + s) • C + (1 + s⁻¹) • vecMulVec δ δ) := by
  refine ⟨fun i => (h.1 i).sub (memLp_const _), fun x => ?_⟩
  have f : x ⬝ᵥ ((1 + s) • C + (1 + s⁻¹) • vecMulVec δ δ) *ᵥ x = (1 + s) * (x ⬝ᵥ C *ᵥ x) + (1 + s⁻¹) * (x ⬝ᵥ δ) ^ 2 := by
    rw [add_mulVec, dotProduct_add, smul_mulVec, smul_mulVec, dotProduct_smul, dotProduct_smul, vecMulVec_mulVec]
    simp only [smul_eq_mul, op_smul_eq_mul, dotProduct_smul]; rw [dotProduct_comm δ x]; ring
  have i1 := (lp h.1 x).integrable_sq
  calc ∫ ω, (x ⬝ᵥ (e ω - δ)) ^ 2 ∂P ≤ ∫ ω, ((1 + s) * (x ⬝ᵥ e ω) ^ 2 + (1 + s⁻¹) * (x ⬝ᵥ δ) ^ 2) ∂P := by
        refine integral_mono (((lp h.1 x).sub (memLp_const (x ⬝ᵥ δ))).integrable_sq.congr (.of_forall fun ω => by simp [dotProduct_sub])) ((i1.const_mul _).add (integrable_const _)) fun ω => ?_
        simp only [dotProduct_sub]
        have : (1 + s) * (x ⬝ᵥ e ω) ^ 2 + (1 + s⁻¹) * (x ⬝ᵥ δ) ^ 2 - (x ⬝ᵥ e ω - x ⬝ᵥ δ) ^ 2 = s⁻¹ * (s * (x ⬝ᵥ e ω) + x ⬝ᵥ δ) ^ 2 := by field_simp; ring
        have := mul_nonneg (inv_pos.2 hs).le (sq_nonneg (s * (x ⬝ᵥ e ω) + x ⬝ᵥ δ)); linarith
    _ = (1 + s) * ∫ ω, (x ⬝ᵥ e ω) ^ 2 ∂P + (1 + s⁻¹) * (x ⬝ᵥ δ) ^ 2 := by rw [integral_add (i1.const_mul _) (integrable_const _), integral_const_mul]; simp
    _ ≤ _ := by rw [f]; gcongr; exact h.2 x

/-- What living by the held mean loses is at most what the held spread says, for a square top. -/
lemma loss_said (hD : D.PosSemidef) (h : Careful P e C) : Integrable (fun ω => e ω ⬝ᵥ D *ᵥ e ω) P ∧ ∫ ω, e ω ⬝ᵥ D *ᵥ e ω ∂P ≤ (D * C).trace := by
  obtain ⟨R, rfl⟩ := HeldPrice.root hD
  have f : ∀ ω, e ω ⬝ᵥ (Rᵀ * R) *ᵥ e ω = ∑ i, (R i ⬝ᵥ e ω) ^ 2 := fun ω => by
    rw [← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, dotProduct]; exact sum_congr rfl fun i _ => by rw [mulVec, sq]
  have i := fun i => (lp h.1 (R i)).integrable_sq
  simp only [f]
  exact ⟨integrable_finsetSum _ fun j _ => i j, by rw [integral_finsetSum _ fun j _ => i j, tr_rows]; exact sum_le_sum fun j _ => h.2 _⟩
end Careful

/-- A held certainty of rank `k` IS `k` keys, in any directions: `k * d` numbers. -/
lemma keys (hG : G.PosSemidef) (hk : G.rank ≤ k) : ∃ U : Matrix ι (Fin k) ℝ, G = U * Uᵀ := by
  set l := hG.1.eigenvalues with hl
  set W : Matrix ι ι ℝ := (hG.1.eigenvectorUnitary).1 with hW
  have sp : G = W * diagonal l * Wᵀ := by
    have := hG.1.spectral_theorem
    rw [Unitary.conjStarAlgAut_apply] at this
    simpa [star_eq_conjTranspose, hW, hl, Function.comp_def] using this
  have hc : Fintype.card {i // l i ≠ 0} ≤ Fintype.card (Fin k) := by
    rw [Fintype.card_fin, ← hG.1.rank_eq_card_non_zero_eigs]; exact hk
  obtain ⟨f⟩ := Function.Embedding.nonempty_of_card_le hc
  let X : Matrix ι {i // l i ≠ 0} ℝ := of fun a i => W a i * √(l i)
  let E : Matrix {i // l i ≠ 0} (Fin k) ℝ := of fun i b => if f i = b then 1 else 0
  have hE : E * Eᵀ = 1 := by
    ext i j
    rw [Matrix.mul_apply, sum_eq_single (f i) (fun b _ hb => by simp [E, hb.symm]) (by simp)]
    simp [E, Matrix.one_apply, f.injective.eq_iff, eq_comm (a := j)]
  refine ⟨X * E, ?_⟩
  have : X * E * (X * E)ᵀ = X * Xᵀ := by
    rw [transpose_mul]
    calc _ = X * (E * Eᵀ) * Xᵀ := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [hE, Matrix.mul_one]
  rw [this]; nth_rw 1 [sp]
  ext a b
  have e1 : (W * diagonal l * Wᵀ) a b = ∑ i, l i * (W a i * W b i) := by
    rw [Matrix.mul_apply]; exact sum_congr rfl fun i _ => by rw [mul_diagonal, transpose_apply]; ring
  have e2 : (X * Xᵀ) a b = ∑ i : {i // l i ≠ 0}, l i * (W a i * W b i) := by
    rw [Matrix.mul_apply]
    refine sum_congr rfl fun i _ => ?_
    have := Real.mul_self_sqrt (hG.eigenvalues_nonneg i)
    simp only [X, transpose_apply, of_apply]
    calc _ = (√(l i) * √(l i)) * (W a i * W b i) := by ring
      _ = _ := by rw [this]
  rw [e1, e2, ← sum_subtype (univ.filter fun i => l i ≠ 0) (by simp) fun i => l i * (W a i * W b i)]
  exact (sum_filter_of_ne fun i _ h => left_ne_zero_of_mul h).symm

/-! ### A whole life by the held doubt -/

section Life
variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- **What is held stays careful for a whole life**, with an erase of any size after each telling, if the asks don't hang on the answers. `v`: the truth, `m`: the held mean, `ν`: noise that hangs together with nothing before it. No factor multiplies up. -/
theorem careful_life {v : Ω → ι → ℝ} {m ν : ℕ → Ω → ι → ℝ} {G T : ℕ → Matrix ι ι ℝ} (h₀ : L₀.PosDef) (hG : ∀ n, (G n).PosSemidef) (hT : ∀ n, (T n).PosSemidef)
    (less : ∀ n, Under (G (n + 1)) (G n + T n)) (hv : Careful P (fun ω => v ω - m 0 ω) (L₀ + G 0)⁻¹) (hν : ∀ n, Careful P (ν n) (T n))
    (new₀ : ∀ n (x y : ι → ℝ), ∫ ω, (x ⬝ᵥ (v ω - m 0 ω)) * (y ⬝ᵥ ν n ω) ∂P = 0) (new : ∀ n j, n < j → ∀ x y : ι → ℝ, ∫ ω, (x ⬝ᵥ ν n ω) * (y ⬝ᵥ ν j ω) ∂P = 0)
    (told : ∀ n ω, m (n + 1) ω = m n ω + (L₀ + G n + T n)⁻¹ *ᵥ (T n *ᵥ v ω + ν n ω - T n *ᵥ m n ω)) (n : ℕ) : Careful P (fun ω => v ω - m n ω) (L₀ + G n)⁻¹ := by
  have d : ∀ (A : Matrix ι ι ℝ) (x y : ι → ℝ), x ⬝ᵥ A *ᵥ y = (Aᵀ *ᵥ x) ⬝ᵥ y := fun A x y => by rw [dotProduct_mulVec, ← mulVec_transpose]
  suffices H : Careful P (fun ω => v ω - m n ω) (L₀ + G n)⁻¹ ∧ ∀ j, n ≤ j → ∀ x y : ι → ℝ, ∫ ω, (x ⬝ᵥ (v ω - m n ω)) * (y ⬝ᵥ ν j ω) ∂P = 0 from H.1
  induction n with
  | zero => exact ⟨hv, fun j _ => new₀ j⟩
  | succ n ih =>
    have hΛ := h₀.add_posSemidef (hG n)
    have e : (fun ω => v ω - m (n + 1) ω) = fun ω => ((L₀ + G n + T n)⁻¹ * (L₀ + G n)) *ᵥ (v ω - m n ω) - (L₀ + G n + T n)⁻¹ *ᵥ ν n ω := by
      funext ω; rw [told, write_error hΛ (hT n)]
    refine ⟨?_, fun j hj x y => ?_⟩
    · rw [e]
      refine (write_careful hΛ (hT n) ih.1 ⟨hν n, ih.2 n le_rfl⟩).less (inv_under (h₀.add_posSemidef (hG _)) (hΛ.add_posSemidef (hT n)) fun y => ?_)
      have := less n y
      simp only [add_mulVec, dotProduct_add] at this ⊢; linarith
    · have e' : ∀ ω, (x ⬝ᵥ (v ω - m (n + 1) ω)) * (y ⬝ᵥ ν j ω) = ((((L₀ + G n + T n)⁻¹ * (L₀ + G n))ᵀ *ᵥ x) ⬝ᵥ (v ω - m n ω)) * (y ⬝ᵥ ν j ω) - ((((L₀ + G n + T n)⁻¹)ᵀ *ᵥ x) ⬝ᵥ ν n ω) * (y ⬝ᵥ ν j ω) := fun ω => by
        rw [congrFun e ω, dotProduct_sub, d, d, sub_mul]
      simp only [e']
      have i1 := (lp ih.1.1 (((L₀ + G n + T n)⁻¹ * (L₀ + G n))ᵀ *ᵥ x)).integrable_mul (lp (hν j).1 y)
      have i2 := (lp (hν n).1 (((L₀ + G n + T n)⁻¹)ᵀ *ᵥ x)).integrable_mul (lp (hν j).1 y)
      refine (integral_sub i1 i2).trans ?_
      simp only [Pi.mul_apply]
      rw [ih.2 j (by omega), new n j (by omega), sub_zero]

/-- If asks DO hang on the answers, this much is left. The error by the held certainty, `e ⬝ Λ e`, may grow in the mean over one telling by no more than `tr (C' T)`, for EACH error there was, so whatever the ask hung on; an erase only takes from it. -/
lemma nats {e : ι → ℝ} {ν : Ω → ι → ℝ} {Λ : Matrix ι ι ℝ} (hΛ : Λ.PosDef) (hT : T.PosSemidef) (hν : Careful P ν T) (z : ∀ y : ι → ℝ, ∫ ω, y ⬝ᵥ ν ω ∂P = 0) :
    ∫ ω, (Λ *ᵥ e - ν ω) ⬝ᵥ (Λ + T)⁻¹ *ᵥ (Λ *ᵥ e - ν ω) ∂P ≤ e ⬝ᵥ Λ *ᵥ e + ((Λ + T)⁻¹ * T).trace := by
  have hP := hΛ.add_posSemidef hT
  obtain ⟨R, hR⟩ := HeldPrice.root hP.inv.posSemidef
  have f : ∀ w : ι → ℝ, w ⬝ᵥ (Rᵀ * R) *ᵥ w = ∑ i, (R i ⬝ᵥ w) ^ 2 := fun w => by
    rw [← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, dotProduct]; exact sum_congr rfl fun i _ => by rw [mulVec, sq]
  have h1 : (Λ *ᵥ e) ⬝ᵥ (Λ + T)⁻¹ *ᵥ (Λ *ᵥ e) ≤ e ⬝ᵥ Λ *ᵥ e := by
    have := inv_under hΛ hP (under_of (by simpa using hT)) (Λ *ᵥ e)
    rwa [(undo hΛ e).2, dotProduct_comm (Λ *ᵥ e) e] at this
  rw [hR] at h1 ⊢
  rw [f] at h1
  simp only [f, dotProduct_sub]
  have i1 := fun i => lp hν.1 (R i)
  have j : ∀ i, Integrable (fun ω => (R i ⬝ᵥ Λ *ᵥ e - R i ⬝ᵥ ν ω) ^ 2) P := fun i => ((memLp_const _).sub (i1 i)).integrable_sq
  rw [integral_finsetSum _ fun i _ => j i, tr_rows]
  refine le_trans ?_ (add_le_add h1 le_rfl)
  rw [← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  have e2 : ∀ ω, (R i ⬝ᵥ Λ *ᵥ e - R i ⬝ᵥ ν ω) ^ 2 = ((R i ⬝ᵥ Λ *ᵥ e) ^ 2 - 2 * (R i ⬝ᵥ Λ *ᵥ e) * (R i ⬝ᵥ ν ω)) + (R i ⬝ᵥ ν ω) ^ 2 := fun ω => by ring
  have i3 := ((i1 i).integrable one_le_two).const_mul (2 * (R i ⬝ᵥ Λ *ᵥ e))
  simp only [e2]
  rw [integral_add (show Integrable (fun ω => (R i ⬝ᵥ Λ *ᵥ e) ^ 2 - 2 * (R i ⬝ᵥ Λ *ᵥ e) * (R i ⬝ᵥ ν ω)) P from (integrable_const _).sub i3) (i1 i).integrable_sq, integral_sub (integrable_const _) i3, integral_const_mul, z]
  simpa using hν.2 (R i)
end Life

/-! ### The line with a small store -/

/-- What may be asked: tellings that can be scaled and added. `A` prices them, `tr (A T)`. -/
structure Asks (𝒦 : Set (Matrix ι ι ℝ)) : Prop where
  semi : ∀ T ∈ 𝒦, T.PosSemidef
  zero : 0 ∈ 𝒦
  add : ∀ T ∈ 𝒦, ∀ T' ∈ 𝒦, T + T' ∈ 𝒦
  smul : ∀ T ∈ 𝒦, ∀ c : ℝ, 0 ≤ c → c • T ∈ 𝒦

variable {A : Matrix ι ι ℝ} {𝒦 : Set (Matrix ι ι ℝ)}

/-- The best single ask for `M` days. -/
noncomputable def best (D L₀ A : Matrix ι ι ℝ) (𝒦 : Set (Matrix ι ι ℝ)) (M : ℝ) : ℝ := ⨅ T : 𝒦, ((A * T.1).trace + M * lies D L₀ T.1)

lemma lies_nn (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hG : G.PosSemidef) : 0 ≤ lies D L₀ G := tr_nn hD (h₀.add_posSemidef hG).inv.posSemidef

lemma lies_anti (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hG : G.PosSemidef) (hT : T.PosSemidef) (h : Under G T) : lies D L₀ T ≤ lies D L₀ G :=
  tr_mono hD (inv_under (h₀.add_posSemidef hG) (h₀.add_posSemidef hT) fun y => by simp only [add_mulVec, dotProduct_add]; linarith [h y])

lemma best_le (hK : Asks 𝒦) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hA : A.PosSemidef) {M : ℝ} (hM : 0 ≤ M) (hT : T ∈ 𝒦) : best D L₀ A 𝒦 M ≤ (A * T).trace + M * lies D L₀ T :=
  ciInf_le (f := fun T : 𝒦 => (A * T.1).trace + M * lies D L₀ T.1) ⟨0, by
    rintro _ ⟨T, rfl⟩; exact add_nonneg (tr_nn hA (hK.semi _ T.2)) (mul_nonneg hM (lies_nn hD h₀ (hK.semi _ T.2)))⟩ ⟨T, hT⟩

/-- For fewer days one asks less, and by the root: `best M ≤ √(M / N) * best N`. -/
lemma best_root (hK : Asks 𝒦) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hA : A.PosSemidef) {M N : ℝ} (hM : 0 < M) (hMN : M ≤ N) : best D L₀ A 𝒦 M ≤ √(M / N) * best D L₀ A 𝒦 N := by
  have hN := hM.trans_le hMN
  set l := √(M / N) with hl
  have l0 : 0 < l := Real.sqrt_pos.2 (div_pos hM hN)
  have l1 : l ≤ 1 := Real.sqrt_le_one.2 ((div_le_one hN).2 hMN)
  have l2 : l * l * N = M := by rw [Real.mul_self_sqrt (div_pos hM hN).le]; field_simp
  have : Nonempty 𝒦 := ⟨⟨0, hK.zero⟩⟩
  rw [best, best, Real.mul_iInf_of_nonneg l0.le]
  refine le_ciInf fun T => ?_
  have hT := hK.semi _ T.2
  refine (best_le hK hD h₀ hA hM.le (hK.smul _ T.2 l l0.le)).trans ?_
  have h1 : lies D L₀ (l • T.1) ≤ l⁻¹ * lies D L₀ T.1 := by
    have pd := (h₀.add_posSemidef hT).smul l0
    have u := inv_under pd (h₀.add_posSemidef (hT.smul l0.le)) fun y => by
      simp only [smul_mulVec, add_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
      nlinarith [form_nn h₀.posSemidef y]
    have u := tr_mono hD u
    have e : (l • (L₀ + T.1))⁻¹ = l⁻¹ • (L₀ + T.1)⁻¹ := by
      refine inv_eq_right_inv ?_
      rw [smul_mul_smul_comm, mul_inv_cancel₀ l0.ne', one_smul, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 (h₀.add_posSemidef hT).isUnit)]
    rw [e, Matrix.mul_smul, trace_smul, smul_eq_mul] at u
    exact u
  rw [Matrix.mul_smul, trace_smul, smul_eq_mul]
  have : M * lies D L₀ (l • T.1) ≤ l * (N * lies D L₀ T.1) := by
    calc _ ≤ M * (l⁻¹ * lies D L₀ T.1) := by gcongr
      _ = _ := by rw [← l2]; field_simp
  linarith

/-- **The line with room for `k` keys.** On day `n` (counted from the start, no horizon needed) it picks what to ask, `T`, and what to hold after, `G' ≤ G + T` of rank `k`, by the least `price + (n + 1) * tr D (L₀ + G')⁻¹`, up to a slack `η n`. Forgetting has the same price as not asking: what the line holds as doubt after it, for as many days as went by. It looks at the held doubt alone. -/
structure Line (k : ℕ) (D L₀ A : Matrix ι ι ℝ) (𝒦 : Set (Matrix ι ι ℝ)) (η : ℕ → ℝ) (T G : ℕ → Matrix ι ι ℝ) : Prop where
  start : G 0 = 0
  ask : ∀ n, T n ∈ 𝒦
  semi : ∀ n, (G n).PosSemidef
  small : ∀ n, (G n).rank ≤ k
  less : ∀ n, Under (G (n + 1)) (G n + T n)
  least : ∀ n, ∀ T' ∈ 𝒦, ∀ G' : Matrix ι ι ℝ, G'.PosSemidef → G'.rank ≤ k → Under G' (G n + T') →
    (A * T n).trace + (n + 1) * lies D L₀ (G (n + 1)) ≤ (A * T').trace + (n + 1) * lies D L₀ G' + η n

/-- There are such lines, for every slack. -/
theorem line_exists (hK : Asks 𝒦) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hA : A.PosSemidef) (k : ℕ) {η : ℕ → ℝ} (hη : ∀ n, 0 < η n) : ∃ T G, Line k D L₀ A 𝒦 η T G := by
  have step : ∀ (n : ℕ) (G : {G : Matrix ι ι ℝ // G.PosSemidef ∧ G.rank ≤ k}), ∃ p : Matrix ι ι ℝ × {G : Matrix ι ι ℝ // G.PosSemidef ∧ G.rank ≤ k}, p.1 ∈ 𝒦 ∧ Under p.2.1 (G.1 + p.1) ∧
      ∀ T' ∈ 𝒦, ∀ G' : Matrix ι ι ℝ, G'.PosSemidef → G'.rank ≤ k → Under G' (G.1 + T') → (A * p.1).trace + (n + 1) * lies D L₀ p.2.1 ≤ (A * T').trace + (n + 1) * lies D L₀ G' + η n := by
    intro n G
    let S := {p : Matrix ι ι ℝ × {G : Matrix ι ι ℝ // G.PosSemidef ∧ G.rank ≤ k} // p.1 ∈ 𝒦 ∧ Under p.2.1 (G.1 + p.1)}
    let f : S → ℝ := fun p => (A * p.1.1).trace + (n + 1) * lies D L₀ p.1.2.1
    have : Nonempty S := ⟨⟨(0, G), hK.zero, fun y => by simp⟩⟩
    have bd : BddBelow (Set.range f) := ⟨0, by
      rintro _ ⟨p, rfl⟩; exact add_nonneg (tr_nn hA (hK.semi _ p.2.1)) (mul_nonneg (by positivity) (lies_nn hD h₀ p.1.2.2.1))⟩
    obtain ⟨p, hp⟩ := exists_lt_of_ciInf_lt (show ⨅ p, f p < (⨅ p, f p) + η n by linarith [hη n])
    refine ⟨p.1, p.2.1, p.2.2, fun T' hT' G' h1 h2 h3 => ?_⟩
    have := ciInf_le bd ⟨(T', ⟨G', h1, h2⟩), hT', h3⟩
    exact hp.le.trans (by simpa [f] using this)
  choose p h1 h2 h3 using step
  let H : ℕ → {G : Matrix ι ι ℝ // G.PosSemidef ∧ G.rank ≤ k} := fun n => Nat.rec ⟨0, .zero, by simp⟩ (fun n G => (p n G).2) n
  exact ⟨fun n => (p n (H n)).1, fun n => (H n).1, rfl, fun n => h1 n _, fun n => (H n).2.1, fun n => (H n).2.2, fun n => h2 n _, fun n => h3 n _⟩

section Bound
variable {η : ℕ → ℝ} {Ts Gs : ℕ → Matrix ι ι ℝ}

/-- What it pays for asks is never more than what its doubt has cost it, and the slack. -/
lemma paid (hK : Asks 𝒦) (h : Line k D L₀ A 𝒦 η Ts Gs) (N : ℕ) :
    ∑ n ∈ range N, ((A * Ts n).trace + lies D L₀ (Gs n)) + N * lies D L₀ (Gs N) ≤ 2 * ∑ n ∈ range N, lies D L₀ (Gs n) + ∑ n ∈ range N, η n := by
  induction N with
  | zero => simp
  | succ N ih =>
    have := h.least N 0 hK.zero (Gs N) (h.semi N) (h.small N) (fun y => by simp)
    simp only [sum_range_succ]; push_cast at *; rw [Matrix.mul_zero, trace_zero] at this
    linarith

/-- After day `n` its doubt is down to the best single ask's for `n + 1` days, but for the tail. -/
lemma reached (hK : Asks 𝒦) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hA : A.PosSemidef) (h : Line k D L₀ A 𝒦 η Ts Gs) (n : ℕ) :
    (n + 1) * lies D L₀ (Gs (n + 1)) ≤ best D L₀ A 𝒦 (n + 1) + (n + 1) * tail k D L₀⁻¹ + η n := by
  have : Nonempty 𝒦 := ⟨⟨0, hK.zero⟩⟩
  have n0 : (0 : ℝ) < n + 1 := by positivity
  have H : ∀ T : 𝒦, ∀ L : {L : Matrix ι ι ℝ // L.rank ≤ k}, (n + 1) * lies D L₀ (Gs (n + 1)) - η n - (n + 1) * misses D L₀⁻¹ L ≤ (A * T.1).trace + (n + 1) * lies D L₀ T.1 := fun T L => by
    have hT := hK.semi _ T.2
    obtain ⟨G', a, b, c, e⟩ := erase_tail hD h₀ hT L.2
    have := h.least n T.1 T.2 G' a c fun y => by rw [add_mulVec, dotProduct_add]; linarith [b y, form_nn (h.semi n) y]
    have := tr_nn hA (hK.semi _ (h.ask n))
    have := mul_le_mul_of_nonneg_left e n0.le
    linarith
  have H2 : ((n + 1) * lies D L₀ (Gs (n + 1)) - η n - best D L₀ A 𝒦 (n + 1)) / (n + 1) ≤ tail k D L₀⁻¹ := le_ciInf fun L => by
    rw [div_le_iff₀ n0]
    have := le_ciInf fun T => H T L
    rw [← best] at this; linarith
  rw [div_le_iff₀ n0] at H2; linarith

/-- **The whole life of the line with `k` keys**, by what it holds: `2 c₀ + 4 best N + 2 N tail`, `c₀` the doubt of the first morning, and thrice the slack. Keys in any directions, any correlated first belief. -/
theorem held (hK : Asks 𝒦) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hA : A.PosSemidef) (hη : ∀ n, 0 ≤ η n) (h : Line k D L₀ A 𝒦 η Ts Gs) (N : ℕ) :
    ∑ n ∈ range N, ((A * Ts n).trace + lies D L₀ (Gs n)) ≤ 2 * lies D L₀ 0 + 4 * best D L₀ A 𝒦 N + 2 * N * tail k D L₀⁻¹ + 3 * ∑ n ∈ range N, η n := by
  have : Nonempty 𝒦 := ⟨⟨0, hK.zero⟩⟩
  rcases N with _ | N
  · have b0 : 0 ≤ best D L₀ A 𝒦 0 := le_ciInf fun T => by simpa using tr_nn hA (hK.semi _ T.2)
    have := lies_nn hD h₀ (G := 0) .zero
    simp only [range_zero, sum_empty, Nat.cast_zero]; linarith
  have hp := paid hK h (N + 1)
  have hl := mul_nonneg (Nat.cast_nonneg (α := ℝ) (N + 1)) (lies_nn hD h₀ (h.semi (N + 1)))
  set B := best D L₀ A 𝒦 ((N + 1 : ℕ) : ℝ) with hB
  have B0 : 0 ≤ B := le_ciInf fun T => add_nonneg (tr_nn hA (hK.semi _ T.2)) (mul_nonneg (by positivity) (lies_nn hD h₀ (hK.semi _ T.2)))
  have t0 := tail_nn (k := k) hD h₀.inv.posSemidef
  have day : ∀ n ∈ range N, lies D L₀ (Gs (n + 1)) ≤ B / √(N + 1 : ℕ) * (1 / √(n + 1)) + tail k D L₀⁻¹ + η n := fun n hn => by
    have n0 : (0 : ℝ) < n + 1 := by positivity
    have hnN : (n : ℝ) + 1 ≤ ((N + 1 : ℕ) : ℝ) := by push_cast; have : (n : ℝ) ≤ N := by exact_mod_cast (mem_range.1 hn).le
                                                     linarith
    have r1 := reached hK hD h₀ hA h n
    have r2 := best_root hK hD h₀ hA n0 hnN
    have e : √((n + 1 : ℝ) / (N + 1 : ℕ)) * B = (n + 1) * (B / √(N + 1 : ℕ) * (1 / √(n + 1))) := by
      rw [Real.sqrt_div n0.le]
      have := Real.mul_self_sqrt n0.le
      have s1 := Real.sqrt_pos.2 n0
      have s2 : 0 < √((N + 1 : ℕ) : ℝ) := Real.sqrt_pos.2 (by positivity)
      field_simp; nlinarith
    have hη' : η n ≤ (n + 1) * η n := by nlinarith [hη n, (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    refine le_of_mul_le_mul_left ?_ n0
    rw [mul_add, mul_add, ← e]; linarith
  have s := sum_le_sum day
  rw [sum_add_distrib, sum_add_distrib, ← mul_sum, sum_const, card_range, nsmul_eq_mul] at s
  have rt := OneLineMemory.roots (N + 1)
  simp only [← one_div, Nat.cast_add, Nat.cast_one] at rt
  have rt' : ∑ n ∈ range N, (1 / √((n : ℝ) + 1)) ≤ 2 * √((N + 1 : ℕ) : ℝ) := by
    push_cast
    refine le_trans ?_ rt
    rw [sum_range_succ]; have : 0 ≤ 1 / √((N : ℝ) + 1) := by positivity
    linarith
  have s2 : 0 < √((N + 1 : ℕ) : ℝ) := Real.sqrt_pos.2 (by positivity)
  have q : B / √((N + 1 : ℕ) : ℝ) * ∑ n ∈ range N, (1 / √((n : ℝ) + 1)) ≤ 2 * B := by
    calc _ ≤ B / √((N + 1 : ℕ) : ℝ) * (2 * √((N + 1 : ℕ) : ℝ)) := by gcongr
      _ = _ := by field_simp
  have z : ∑ n ∈ range (N + 1), lies D L₀ (Gs n) = ∑ n ∈ range N, lies D L₀ (Gs (n + 1)) + lies D L₀ 0 := by rw [sum_range_succ', h.start]
  have sη : ∑ n ∈ range N, η n ≤ ∑ n ∈ range (N + 1), η n := by rw [sum_range_succ]; linarith [hη N]
  rw [z] at hp
  push_cast at *
  nlinarith

/-- **What any agent pays that holds its whole record**, on each record: `Tr n` is what it asks on day `n`, by any answers; its doubt then is `(L₀ + all told)⁻¹`. -/
theorem any_floor (hK : Asks 𝒦) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hA : A.PosSemidef) {Tr : ℕ → Matrix ι ι ℝ} (hTr : ∀ n, Tr n ∈ 𝒦) (N : ℕ) :
    best D L₀ A 𝒦 N ≤ ∑ n ∈ range N, ((A * Tr n).trace + lies D L₀ (∑ i ∈ range n, Tr i)) ∧ (0 < N → lies D L₀ 0 ≤ ∑ n ∈ range N, ((A * Tr n).trace + lies D L₀ (∑ i ∈ range n, Tr i))) := by
  have mem : ∀ n, ∑ i ∈ range n, Tr i ∈ 𝒦 := fun n => by
    induction n with
    | zero => simpa using hK.zero
    | succ n ih => rw [sum_range_succ]; exact hK.add _ ih _ (hTr n)
  have p0 := fun n => tr_nn hA (hK.semi _ (hTr n))
  have l0 := fun n => lies_nn hD h₀ (hK.semi _ (mem n))
  constructor
  · refine (best_le hK hD h₀ hA (Nat.cast_nonneg N) (mem N)).trans ?_
    rw [sum_add_distrib, Matrix.mul_sum, trace_sum]
    refine add_le_add le_rfl ?_
    calc (N : ℝ) * lies D L₀ (∑ i ∈ range N, Tr i) = ∑ n ∈ range N, lies D L₀ (∑ i ∈ range N, Tr i) := by simp
      _ ≤ _ := sum_le_sum fun n hn => lies_anti hD h₀ (hK.semi _ (mem n)) (hK.semi _ (mem N)) (under_of ?_)
    rw [← sum_range_add_sum_Ico _ (mem_range.1 hn).le, add_sub_cancel_left]
    exact posSemidef_sum _ fun i _ => hK.semi _ (hTr i)
  · intro hN
    refine le_trans ?_ (single_le_sum (fun n _ => add_nonneg (p0 n) (l0 n)) (mem_range.2 hN))
    simpa using p0 0

/-- **The small memory beside the whole record, a life long.** The left is what the line PAYS, with its true losses (not what it says), in the mean over lives. The right is any agent `Tr` whose asks may hang on all answers it had, in its mean: six times that, `2 N tail`, and the slack. -/
theorem beside {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {P : Measure Ω} [IsProbabilityMeasure P] {Q : Measure Ω'} [IsProbabilityMeasure Q]
    (hK : Asks 𝒦) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hA : A.PosSemidef) (hη : ∀ n, 0 ≤ η n) (h : Line k D L₀ A 𝒦 η Ts Gs) {N : ℕ} (hN : 0 < N)
    {v : Ω → ι → ℝ} {m ν : ℕ → Ω → ι → ℝ} (hv : Careful P (fun ω => v ω - m 0 ω) L₀⁻¹) (hν : ∀ n, Careful P (ν n) (Ts n))
    (new₀ : ∀ n (x y : ι → ℝ), ∫ ω, (x ⬝ᵥ (v ω - m 0 ω)) * (y ⬝ᵥ ν n ω) ∂P = 0) (new : ∀ n j, n < j → ∀ x y : ι → ℝ, ∫ ω, (x ⬝ᵥ ν n ω) * (y ⬝ᵥ ν j ω) ∂P = 0)
    (told : ∀ n ω, m (n + 1) ω = m n ω + (L₀ + Gs n + Ts n)⁻¹ *ᵥ (Ts n *ᵥ v ω + ν n ω - Ts n *ᵥ m n ω))
    {Tr : Ω' → ℕ → Matrix ι ι ℝ} (hTr : ∀ ω n, Tr ω n ∈ 𝒦) (i : Integrable (fun ω => ∑ n ∈ range N, ((A * Tr ω n).trace + lies D L₀ (∑ i ∈ range n, Tr ω i))) Q) :
    ∑ n ∈ range N, ((A * Ts n).trace + ∫ ω, (v ω - m n ω) ⬝ᵥ D *ᵥ (v ω - m n ω) ∂P) ≤
      6 * ∫ ω, ∑ n ∈ range N, ((A * Tr ω n).trace + lies D L₀ (∑ i ∈ range n, Tr ω i)) ∂Q + 2 * N * tail k D L₀⁻¹ + 3 * ∑ n ∈ range N, η n := by
  have c := careful_life h₀ h.semi (fun n => hK.semi _ (h.ask n)) h.less (by rw [h.start, add_zero]; exact hv) hν new₀ new told
  have H := held hK hD h₀ hA hη h N
  have low : ∀ b : ℝ, (∀ ω, b ≤ ∑ n ∈ range N, ((A * Tr ω n).trace + lies D L₀ (∑ i ∈ range n, Tr ω i))) → b ≤ ∫ ω, ∑ n ∈ range N, ((A * Tr ω n).trace + lies D L₀ (∑ i ∈ range n, Tr ω i)) ∂Q := fun b hb => by
    simpa using integral_mono (integrable_const b) i hb
  have f1 := low _ fun ω => (any_floor hK hD h₀ hA (hTr ω) N).1
  have f2 := low _ fun ω => (any_floor hK hD h₀ hA (hTr ω) N).2 hN
  have : ∑ n ∈ range N, ((A * Ts n).trace + ∫ ω, (v ω - m n ω) ⬝ᵥ D *ᵥ (v ω - m n ω) ∂P) ≤ ∑ n ∈ range N, ((A * Ts n).trace + lies D L₀ (Gs n)) :=
    sum_le_sum fun n _ => add_le_add le_rfl (loss_said hD (c n)).2
  linarith
end Bound

/-- **The tail must be paid** by a memory read along `k` fixed directions `B`, each day, though all be known to who fills it: `c` is any function of anything. -/
theorem tail_floor {Ω κ : Type*} [MeasurableSpace Ω] [Fintype κ] [DecidableEq κ] {P : Measure Ω} [IsProbabilityMeasure P] (hD : D.PosSemidef) {C : Matrix ι ι ℝ} (hC : C.PosSemidef) {z : Ω → ι → ℝ} (hz : ∀ i, MemLp (fun ω => z ω i) 2 P)
    (law : ∀ x : ι → ℝ, ∫ ω, (x ⬝ᵥ z ω) ^ 2 ∂P = x ⬝ᵥ C *ᵥ x) (B : Matrix ι κ ℝ) (c : Ω → κ → ℝ) (i : Integrable (fun ω => (z ω - B *ᵥ c ω) ⬝ᵥ D *ᵥ (z ω - B *ᵥ c ω)) P) :
    tail (Fintype.card κ) D C ≤ ∫ ω, (z ω - B *ᵥ c ω) ⬝ᵥ D *ᵥ (z ω - B *ᵥ c ω) ∂P := by
  obtain ⟨R, rfl⟩ := HeldPrice.root hD
  obtain ⟨F, s, q, r⟩ := reach (R * B)
  set Pj := R * B * F with hPj
  have hL : (B * F * R).rank ≤ Fintype.card κ := (rank_mul_le_left _ _).trans ((rank_mul_le_left _ _).trans (rank_le_card_width _))
  refine (tail_le hD hC hL).trans ?_
  have f : ∀ w : ι → ℝ, w ⬝ᵥ (Rᵀ * R) *ᵥ w = (R *ᵥ w) ⬝ᵥ (R *ᵥ w) := fun w => HeldPrice.form_root R w
  have e : ∀ ω, R *ᵥ ((1 - B * F * R) *ᵥ z ω) = (1 - Pj) *ᵥ (R *ᵥ (z ω - B *ᵥ c ω)) := fun ω => by
    have h1 : R * (1 - B * F * R) = (1 - Pj) * R := by rw [hPj]; simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc, Matrix.mul_one, Matrix.one_mul]
    have h2 : (1 - Pj) * (R * B) = 0 := by rw [Matrix.sub_mul, r, Matrix.one_mul, sub_self]
    rw [mulVec_sub, mulVec_sub, mulVec_mulVec, mulVec_mulVec, h1, mulVec_mulVec (c ω) R B, mulVec_mulVec (c ω) _ (R * B), h2, zero_mulVec, sub_zero]
  have p : ∀ ω, ((1 - B * F * R) *ᵥ z ω) ⬝ᵥ (Rᵀ * R) *ᵥ ((1 - B * F * R) *ᵥ z ω) ≤ (z ω - B *ᵥ c ω) ⬝ᵥ (Rᵀ * R) *ᵥ (z ω - B *ᵥ c ω) := fun ω => by
    rw [f, f, e]
    set w := R *ᵥ (z ω - B *ᵥ c ω)
    have h1 : (Pj *ᵥ w) ⬝ᵥ (Pj *ᵥ w) = w ⬝ᵥ Pj *ᵥ w := by rw [← HeldPrice.form_root, s, q]
    have h2 : 0 ≤ (Pj *ᵥ w) ⬝ᵥ (Pj *ᵥ w) := sum_nonneg fun i _ => mul_self_nonneg _
    rw [sub_mulVec, one_mulVec, sub_dotProduct, dotProduct_sub, dotProduct_sub, h1, dotProduct_comm (Pj *ᵥ w) w]; linarith
  have g : ∀ ω, ((1 - B * F * R) *ᵥ z ω) ⬝ᵥ (Rᵀ * R) *ᵥ ((1 - B * F * R) *ᵥ z ω) = ∑ i, (((1 - B * F * R)ᵀ *ᵥ R i) ⬝ᵥ z ω) ^ 2 := fun ω => by
    rw [f, dotProduct]; refine sum_congr rfl fun i _ => ?_
    rw [← sq]; congr 1; change R i ⬝ᵥ _ = _; rw [dotProduct_mulVec, ← mulVec_transpose]
  have j := fun i => (lp hz ((1 - B * F * R)ᵀ *ᵥ R i)).integrable_sq
  have t : misses (Rᵀ * R) C (B * F * R) = ∫ ω, ((1 - B * F * R) *ᵥ z ω) ⬝ᵥ (Rᵀ * R) *ᵥ ((1 - B * F * R) *ᵥ z ω) ∂P := by
    simp only [g]; rw [integral_finsetSum _ fun i _ => j i, misses, tr_rows]
    exact sum_congr rfl fun i _ => by rw [law, form_mul]
  rw [t]
  exact integral_mono (by simp only [g]; exact integrable_finsetSum _ fun i _ => j i) i p
end Store

/-! ### By record it can't be had -/

/-- **No small memory can be careful on every record and still learn.** Held is mean `0`, spread `c`, and the last answer `y` is `v` with noise `V`. The whole record may say just that (first line), or that `v = 0` for sure (second line): what is held is careful for both and can't tell them apart. ANY rule for a new mean `m'` and spread `C'` by `y` that is careful on each record for both says a spread of `c / 4` or more in the mean, however small `V` is. -/
theorem no_record_care {c V : ℝ} (hc : 0 < c) (hV : 0 < V) {m' C' : ℝ → ℝ}
    (one : ∀ y, ∫ v, (v - m' y) ^ 2 ∂gaussianReal (c / (c + V) * y) (c * V / (c + V)).toNNReal ≤ C' y) (two : ∀ y, (0 - m' y) ^ 2 ≤ C' y)
    (i : Integrable C' (gaussianReal 0 (c + V).toNNReal)) : c / 4 ≤ ∫ y, C' y ∂gaussianReal 0 (c + V).toNNReal := by
  have hs : 0 < c + V := by positivity
  have sec : ∀ (μ : ℝ) (s : NNReal) (a : ℝ), ∫ v, (v - a) ^ 2 ∂gaussianReal μ s = s + (μ - a) ^ 2 := fun μ s a => by
    have m2 : MemLp (fun v : ℝ => v - a) 2 (gaussianReal μ s) := (memLp_id_gaussianReal 2).sub (memLp_const a)
    have h0 := variance_eq_sub m2
    have h1 : Var[fun v : ℝ => v - a; gaussianReal μ s] = s := (variance_sub_const (X := fun v : ℝ => v) aestronglyMeasurable_id a).trans variance_fun_id_gaussianReal
    have h2 : ∫ v, (v - a) ∂gaussianReal μ s = μ - a := by
      rw [integral_sub (show Integrable (fun v : ℝ => v) (gaussianReal μ s) from (memLp_id_gaussianReal 2).integrable one_le_two) (integrable_const _), integral_id_gaussianReal]; simp
    rw [h1, h2] at h0
    simp only [Pi.pow_apply] at h0; linarith
  have low : ∀ y, c * V / (c + V) / 2 + (c / (c + V)) ^ 2 / 4 * (y - 0) ^ 2 ≤ C' y := fun y => by
    have h1 := one y
    rw [sec, Real.coe_toNNReal _ (by positivity)] at h1
    nlinarith [two y, sq_nonneg (c / (c + V) * y - 2 * m' y)]
  have j : Integrable (fun y : ℝ => (y - 0) ^ 2) (gaussianReal 0 (c + V).toNNReal) := ((memLp_id_gaussianReal 2).sub (memLp_const 0)).integrable_sq
  have E : ∫ y, (c * V / (c + V) / 2 + (c / (c + V)) ^ 2 / 4 * (y - 0) ^ 2) ∂gaussianReal 0 (c + V).toNNReal = c * V / (c + V) / 2 + (c / (c + V)) ^ 2 / 4 * (c + V) := by
    rw [integral_add (integrable_const _) (j.const_mul _), integral_const_mul, sec, Real.coe_toNNReal _ hs.le]; simp
  refine le_trans ?_ (E.symm.le.trans (integral_mono ((integrable_const _).add (j.const_mul _)) i low))
  have : c * V / (c + V) / 2 + (c / (c + V)) ^ 2 / 4 * (c + V) - c / 4 = c * V / (4 * (c + V)) := by field_simp; ring
  have : 0 ≤ c * V / (4 * (c + V)) := by positivity
  linarith

/-! ### The plain write -/

/-- **The write along the key isn't careful with the filter's spread.** Two weights, held spread `[1 ρ; ρ 1]`, a telling of size `τ` on the first. A write along the key leaves the second weight's error as it was, spread `1`; the filter's new spread says less. (`joseph` has the spread that is true of it.) -/
theorem plain_write {ρ τ : ℝ} (h0 : ρ ≠ 0) (h1 : ρ ^ 2 < 1) (hτ : 0 < τ) (e : Fin 2 → ℝ) (x : ℝ) :
    (e - x • ![1, 0] : Fin 2 → ℝ) 1 = e 1 ∧ ((!![1, ρ; ρ, 1] : Matrix (Fin 2) (Fin 2) ℝ)⁻¹ + !![τ, 0; 0, 0])⁻¹ 1 1 < 1 := by
  refine ⟨by simp, ?_⟩
  have s0 : 0 < 1 - ρ ^ 2 := by linarith
  have r0 : 0 < ρ ^ 2 := by positivity
  have e1 : (!![1, ρ; ρ, 1] : Matrix (Fin 2) (Fin 2) ℝ)⁻¹ = !![1 / (1 - ρ ^ 2), -ρ / (1 - ρ ^ 2); -ρ / (1 - ρ ^ 2), 1 / (1 - ρ ^ 2)] := by
    refine inv_eq_right_inv ?_
    ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two] <;> field_simp <;> ring
  have e2 : (!![1 / (1 - ρ ^ 2), -ρ / (1 - ρ ^ 2); -ρ / (1 - ρ ^ 2), 1 / (1 - ρ ^ 2)] + !![τ, 0; 0, 0] : Matrix (Fin 2) (Fin 2) ℝ)⁻¹ = !![1 / (1 + τ), ρ / (1 + τ); ρ / (1 + τ), (1 + τ * (1 - ρ ^ 2)) / (1 + τ)] := by
    refine inv_eq_right_inv ?_
    ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two] <;> field_simp <;> ring
  rw [e1, e2]
  simp only [of_apply, cons_val', cons_val_one, cons_val_fin_one]
  rw [div_lt_one (by positivity)]; nlinarith

/-! ### Asks and erases that look at the held mean -/

section Looks
variable {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsProbabilityMeasure P]

/-- The unit vector along `x`, and the one across. -/
noncomputable def along (x : Fin 2 → ℝ) : Fin 2 → ℝ := if x = 0 then ![0, 1] else (√(x 0 ^ 2 + x 1 ^ 2))⁻¹ • x
noncomputable def across (x : Fin 2 → ℝ) : Fin 2 → ℝ := ![-along x 1, along x 0]

lemma along_unit (x : Fin 2 → ℝ) : along x 0 ^ 2 + along x 1 ^ 2 = 1 := by
  rw [along]; split_ifs with h
  · simp
  · have : 0 < x 0 ^ 2 + x 1 ^ 2 := by
      by_contra hn
      have a : x 0 = 0 := by nlinarith [sq_nonneg (x 0), sq_nonneg (x 1)]
      have b : x 1 = 0 := by nlinarith [sq_nonneg (x 0), sq_nonneg (x 1)]
      exact h (by ext i; fin_cases i <;> simp [a, b])
    simp only [Pi.smul_apply, smul_eq_mul, mul_pow, ← mul_add, inv_pow, Real.sq_sqrt this.le]; exact inv_mul_cancel₀ this.ne'

lemma across_perp (x : Fin 2 → ℝ) : across x 0 * x 0 + across x 1 * x 1 = 0 := by
  rw [across, along]; split_ifs with h
  · simp [h]
  · simp; ring

lemma across_le (x : Fin 2 → ℝ) (i : Fin 2) : |across x i| ≤ 1 := by
  have := along_unit x
  refine abs_le_one_iff_mul_self_le_one.2 ?_
  fin_cases i <;> simp [across] <;> nlinarith [sq_nonneg (along x 0), sq_nonneg (along x 1)]

lemma across_meas (i : Fin 2) : Measurable fun x => across x i := by
  have h : ∀ i, Measurable fun x => along x i := fun i => by
    have : (fun x => along x i) = fun x : Fin 2 → ℝ => if x = 0 then (![0, 1] : Fin 2 → ℝ) i else (√(x 0 ^ 2 + x 1 ^ 2))⁻¹ * x i := by
      funext x; rw [along]; split_ifs <;> rfl
    rw [this]; exact Measurable.ite (measurableSet_singleton 0) measurable_const (by fun_prop)
  fin_cases i
  · exact (h 1).neg
  · exact h 0

/-- What is held: one key, along the held mean, of size `g`; and what is asked: across it. -/
noncomputable def keeps (g : ℝ) (x : Fin 2 → ℝ) : Matrix (Fin 2) (Fin 2) ℝ := g • vecMulVec (along x) (along x)
noncomputable def asks (g : ℝ) (x : Fin 2 → ℝ) : Matrix (Fin 2) (Fin 2) ℝ := g • vecMulVec (across x) (across x)

lemma all_told (g : ℝ) (x : Fin 2 → ℝ) : keeps g x + asks g x = g • 1 := by
  have := along_unit x
  ext i j; fin_cases i <;> fin_cases j <;> simp [keeps, asks, across, vecMulVec_apply] <;> first | ring1 | linear_combination g * this

/-- By its own account the rule does nothing wrong: one key, each erase gives up certainty only, and the held doubt is never above the first, `2`. -/
theorem fooled_held {g : ℝ} (hg : 0 ≤ g) (x x' : Fin 2 → ℝ) : (keeps g x).PosSemidef ∧ (keeps g x).rank ≤ 1 ∧ Under (keeps g x') (keeps g x + asks g x) ∧ lies 1 1 (keeps g x) ≤ 2 := by
  have p : ∀ x, (keeps g x).PosSemidef := fun x => by
    have := (posSemidef_vecMulVec_self_star (along x)).smul hg; simpa [keeps] using this
  have q : ∀ x, (asks g x).PosSemidef := fun x => by
    have := (posSemidef_vecMulVec_self_star (across x)).smul hg; simpa [asks] using this
  refine ⟨p x, ?_, under_of ?_, ?_⟩
  · rw [keeps, ← smul_vecMulVec]; exact rank_vecMulVec_le _ _
  · rw [all_told, ← all_told g x', add_sub_cancel_left]; exact q x'
  · refine (lies_anti .one .one .zero (p x) (under_of (by simpa using p x))).trans ?_
    simp [lies]

/-- **Fooled by its own mean.** Two weights, room for one key. The rule keeps the key along its held MEAN, asks across it, and lets the rest go; every write is the filter's with what is held, every erase leaves the mean and gives up certainty only (`fooled_held`: it never says a doubt above `2`). In truth the error grows for ever: by `g / (1 + g)²` a day in the held mean's square, on every life's mean, so that `E |v - m|²` passes any bound. Noise pushes the mean outward across its key, and the new key is laid along what noise did. (Summed over `N` days the loss goes with `N²`: worse than never to ask.) -/
theorem fooled {g : ℝ} (hg : 0 ≤ g) (ℱ : Filtration ℕ mΩ) {v : Ω → Fin 2 → ℝ} {m : ℕ → Ω → Fin 2 → ℝ} {ξ : ℕ → Ω → ℝ}
    (hv : Measurable[ℱ 0] v) (hv2 : ∀ i, MemLp (fun ω => v ω i) 2 P) (hξ : ∀ n, Measurable[ℱ (n + 1)] (ξ n)) (hξ2 : ∀ n, MemLp (ξ n) 2 P)
    (ind : ∀ n, Indep (ℱ n) (MeasurableSpace.comap (ξ n) inferInstance) P) (z : ∀ n, ∫ ω, ξ n ω ∂P = 0) (one : ∀ n, ∫ ω, ξ n ω ^ 2 ∂P = 1)
    (start : ∀ ω, m 0 ω = 0)
    (told : ∀ n ω, m (n + 1) ω = m n ω + (1 + keeps g (m n ω) + asks g (m n ω))⁻¹ *ᵥ (asks g (m n ω) *ᵥ v ω + (√g * ξ n ω) • across (m n ω) - asks g (m n ω) *ᵥ m n ω)) (n : ℕ) :
    n * (g / (2 * (1 + g) ^ 2)) - ∫ ω, v ω ⬝ᵥ v ω ∂P ≤ ∫ ω, (v ω - m n ω) ⬝ᵥ (v ω - m n ω) ∂P := by
  have g1 : 0 < 1 + g := by linarith
  let a : ℕ → Ω → ℝ := fun n ω => across (m n ω) 0 * v ω 0 + across (m n ω) 1 * v ω 1
  let b : ℕ → Ω → ℝ := fun n ω => (g * a n ω + √g * ξ n ω) / (1 + g)
  have st : ∀ n ω i, m (n + 1) ω i = m n ω i + b n ω * across (m n ω) i := fun n ω i => by
    have e : (1 + keeps g (m n ω) + asks g (m n ω))⁻¹ = (1 + g)⁻¹ • 1 := by
      refine inv_eq_right_inv ?_
      rw [add_assoc, all_told, show (1 : Matrix (Fin 2) (Fin 2) ℝ) + g • 1 = (1 + g) • 1 by rw [add_smul, one_smul], smul_mul_smul_comm, mul_inv_cancel₀ g1.ne', one_smul, Matrix.one_mul]
    have k : ∀ y : Fin 2 → ℝ, asks g (m n ω) *ᵥ y = (g * (across (m n ω) 0 * y 0 + across (m n ω) 1 * y 1)) • across (m n ω) := fun y => by
      ext i; simp [asks, smul_mulVec, vecMulVec_mulVec, dotProduct, Fin.sum_univ_two]; ring
    rw [told, e, k, k, across_perp, smul_mulVec, one_mulVec]
    simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul, b, a]; field_simp; ring
  have mm : ∀ n, Measurable[ℱ n] (m n) := fun n => by
    induction n with
    | zero => rw [show m 0 = fun _ => 0 from funext start]; exact measurable_const
    | succ n ih =>
      have ih' := ih.mono (ℱ.mono n.le_succ) le_rfl
      have hv' := hv.mono (ℱ.mono (Nat.zero_le (n + 1))) le_rfl
      refine @Measurable.of_eval _ _ _ (ℱ (n + 1)) _ _ fun i => ?_
      simp only [st, b, a]
      have c0 := (across_meas 0).comp ih'
      have c1 := (across_meas 1).comp ih'
      have ci := (across_meas i).comp ih'
      have v0 := (measurable_pi_apply (0 : Fin 2)).comp hv'
      have v1 := (measurable_pi_apply (1 : Fin 2)).comp hv'
      have mi := (measurable_pi_apply i).comp ih'
      exact mi.add (((((c0.mul v0).add (c1.mul v1)).const_mul g).add ((hξ n).const_mul _)).div_const _ |>.mul ci)
  have mm' := fun n => (mm n).mono (ℱ.le n) le_rfl
  have bd : ∀ n i, ∀ f : Ω → ℝ, MemLp f 2 P → MemLp (fun ω => across (m n ω) i * f ω) 2 P := fun n i f hf =>
    hf.mono (((across_meas i).comp (mm' n)).aestronglyMeasurable.mul hf.aestronglyMeasurable) (.of_forall fun ω => by
      rw [norm_mul]; exact mul_le_of_le_one_left (norm_nonneg _) (across_le _ _))
  have la : ∀ n, MemLp (a n) 2 P := fun n => (bd n 0 _ (hv2 0)).add (bd n 1 _ (hv2 1))
  have lb : ∀ n, MemLp (b n) 2 P := fun n => by
    have := (((la n).const_mul g).add ((hξ2 n).const_mul √g)).mul_const (1 + g)⁻¹
    simpa [b, div_eq_mul_inv] using this
  have lm : ∀ n i, MemLp (fun ω => m n ω i) 2 P := fun n i => by
    induction n with
    | zero => simp [start]
    | succ n ih =>
      have := ih.add (bd n i _ (lb n))
      exact this.congr_norm (((measurable_pi_apply i).comp (mm' _)).aestronglyMeasurable) (.of_forall fun ω => by simp only [Pi.add_apply, st]; rw [mul_comm])
  have grow : ∀ n : ℕ, n * (g / (1 + g) ^ 2) ≤ ∫ ω, (m n ω 0 ^ 2 + m n ω 1 ^ 2) ∂P := fun n => by
    induction n with
    | zero => simp [start]
    | succ n ih =>
      have e : ∀ ω, m (n + 1) ω 0 ^ 2 + m (n + 1) ω 1 ^ 2 = (m n ω 0 ^ 2 + m n ω 1 ^ 2) + b n ω ^ 2 := fun ω => by
        have h1 := across_perp (m n ω)
        have h2 : across (m n ω) 0 ^ 2 + across (m n ω) 1 ^ 2 = 1 := by have := along_unit (m n ω); simp [across]; linarith
        rw [st, st]; linear_combination 2 * b n ω * h1 + b n ω ^ 2 * h2
      have hb : g / (1 + g) ^ 2 ≤ ∫ ω, b n ω ^ 2 ∂P := by
        have ia := (la n).integrable_sq
        have ix := (hξ2 n).integrable_sq
        have iax : Integrable (fun ω => a n ω * ξ n ω) P := (la n).integrable_mul (hξ2 n)
        have am : Measurable[ℱ n] (a n) := by
          have v' := hv.mono (ℱ.mono (Nat.zero_le n)) le_rfl
          exact (((across_meas 0).comp (mm n)).mul ((measurable_pi_apply (0 : Fin 2)).comp v')).add (((across_meas 1).comp (mm n)).mul ((measurable_pi_apply (1 : Fin 2)).comp v'))
        have hI : IndepFun (a n) (ξ n) P := by
          rw [IndepFun_iff_Indep]; exact indep_of_indep_of_le_left (ind n) am.comap_le
        have c0 : ∫ ω, a n ω * ξ n ω ∂P = 0 := by
          have := hI.integral_mul_eq_mul_integral (la n).aestronglyMeasurable (hξ2 n).aestronglyMeasurable
          simp only [Pi.mul_apply] at this; rw [this, z, mul_zero]
        have e2 : ∀ ω, b n ω ^ 2 = ((g ^ 2 * a n ω ^ 2 + 2 * g * √g * (a n ω * ξ n ω)) + g * ξ n ω ^ 2) * ((1 + g) ^ 2)⁻¹ := fun ω => by
          have := Real.sq_sqrt hg
          simp only [b]; rw [div_pow, div_eq_mul_inv]; congr 1; linear_combination ξ n ω ^ 2 * this
        simp only [e2]
        rw [integral_mul_const, integral_add (show Integrable (fun ω => g ^ 2 * a n ω ^ 2 + 2 * g * √g * (a n ω * ξ n ω)) P from (ia.const_mul _).add (iax.const_mul _)) (ix.const_mul _), integral_add (ia.const_mul _) (iax.const_mul _), integral_const_mul, integral_const_mul, integral_const_mul, c0, one, div_eq_mul_inv]
        have : 0 ≤ ∫ ω, a n ω ^ 2 ∂P := integral_nonneg fun _ => sq_nonneg _
        gcongr; nlinarith [mul_nonneg (sq_nonneg g) this]
      simp only [e]
      rw [integral_add (show Integrable (fun ω => m n ω 0 ^ 2 + m n ω 1 ^ 2) P from (lm n 0).integrable_sq.add (lm n 1).integrable_sq) (lb n).integrable_sq]
      push_cast; linarith
  have iv : Integrable (fun ω => v ω 0 ^ 2 + v ω 1 ^ 2) P := (hv2 0).integrable_sq.add (hv2 1).integrable_sq
  have im : Integrable (fun ω => m n ω 0 ^ 2 + m n ω 1 ^ 2) P := (lm n 0).integrable_sq.add (lm n 1).integrable_sq
  have ie : Integrable (fun ω => (v ω 0 - m n ω 0) ^ 2 + (v ω 1 - m n ω 1) ^ 2) P := ((hv2 0).sub (lm n 0)).integrable_sq.add ((hv2 1).sub (lm n 1)).integrable_sq
  have key : (1 / 2) * ∫ ω, (m n ω 0 ^ 2 + m n ω 1 ^ 2) ∂P - ∫ ω, (v ω 0 ^ 2 + v ω 1 ^ 2) ∂P ≤ ∫ ω, ((v ω 0 - m n ω 0) ^ 2 + (v ω 1 - m n ω 1) ^ 2) ∂P := by
    rw [← integral_const_mul, ← integral_sub (im.const_mul _) iv]
    refine integral_mono ((im.const_mul _).sub iv) ie fun ω => ?_
    simp only
    nlinarith [sq_nonneg (2 * v ω 0 - m n ω 0), sq_nonneg (2 * v ω 1 - m n ω 1)]
  have G := grow n
  have e3 : (n : ℝ) * (g / (2 * (1 + g) ^ 2)) = 1 / 2 * (n * (g / (1 + g) ^ 2)) := by field_simp
  simp only [dotProduct, Fin.sum_univ_two, Pi.sub_apply, ← sq]
  rw [e3]; linarith

/-! ### Keys that stay on their axes -/

/-- One telling, seen from any error: `(a + s x)²` with new noise `x`, `a² = (1 - K) q`, `s² = K`. -/
lemma axis_step {K q a s : ℝ} (h0 : 0 ≤ K) (h1 : K ≤ 1) (ha : a ^ 2 = (1 - K) * q) (hs : s ^ 2 = K) :
    ∫⁻ x, ENNReal.ofReal (Real.exp ((a + s * x) ^ 2 / 4)) ∂gaussianReal 0 1 ≤ ENNReal.ofReal (Real.exp (q / 4)) + 2 := by
  have k0 : 0 < 1 - K / 2 := by linarith
  set w : ℝ := (1 - K / 2)⁻¹ with hw
  have w0 : 0 < w := inv_pos.2 k0
  have wk : w * (1 - K / 2) = 1 := inv_mul_cancel₀ k0.ne'
  have w2 : w ≤ 2 := by nlinarith
  clear_value w
  have e : ∀ x, gaussianPDFReal 0 1 x * Real.exp ((a + s * x) ^ 2 / 4) = √w * Real.exp (a ^ 2 * w / 4) * gaussianPDFReal (w * a * s / 2) w.toNNReal x := fun x => by
    rw [gaussianPDFReal, gaussianPDFReal, Real.coe_toNNReal _ w0.le]
    have r1 : √(2 * Real.pi * w) = √(2 * Real.pi) * √w := Real.sqrt_mul (by positivity) _
    have sw : √w ≠ 0 := (Real.sqrt_pos.2 w0).ne'
    have ex : -(x - 0) ^ 2 / (2 * ((1 : NNReal) : ℝ)) + (a + s * x) ^ 2 / 4 = a ^ 2 * w / 4 + -(x - w * a * s / 2) ^ 2 / (2 * w) := by
      have wk' : w * (1 - s ^ 2 / 2) = 1 := by rw [hs, wk]
      have iw : w⁻¹ = 1 - s ^ 2 / 2 := inv_eq_of_mul_eq_one_right wk'
      rw [NNReal.coe_one, show ∀ y : ℝ, y / (2 * w) = y * w⁻¹ / 2 from fun y => by field_simp, iw]
      linear_combination (-(a * x * s) / 2 - a ^ 2 / 4 + a ^ 2 * w * s ^ 2 / 8) * wk'
    rw [r1, NNReal.coe_one, mul_one, mul_assoc, ← Real.exp_add, ← NNReal.coe_one, ex, Real.exp_add]
    field_simp
  rw [gaussianReal_of_var_ne_zero _ one_ne_zero, lintegral_withDensity_eq_lintegral_mul _ (measurable_gaussianPDF _ _) (by fun_prop)]
  have : ∀ x, (gaussianPDF 0 1 * fun x => ENNReal.ofReal (Real.exp ((a + s * x) ^ 2 / 4))) x = ENNReal.ofReal (√w * Real.exp (a ^ 2 * w / 4)) * gaussianPDF (w * a * s / 2) w.toNNReal x := fun x => by
    rw [Pi.mul_apply, gaussianPDF, gaussianPDF, ← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _), e, ENNReal.ofReal_mul (by positivity)]
  simp only [this]
  rw [lintegral_const_mul _ (measurable_gaussianPDF _ _), lintegral_gaussianPDF_eq_one _ (by simpa using w0), mul_one, show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by simp, ← ENNReal.ofReal_add (Real.exp_pos _).le (by norm_num)]
  refine ENNReal.ofReal_le_ofReal ?_
  set t := (1 - K) * w with ht
  have t0 : 0 ≤ t := mul_nonneg (by linarith) w0.le
  have t1 : t ≤ 1 := by nlinarith
  have cv : Real.exp (a ^ 2 * w / 4) ≤ t * Real.exp (q / 4) + (1 - t) := by
    have := convexOn_exp.2 (Set.mem_univ (q / 4)) (Set.mem_univ 0) t0 (sub_nonneg.2 t1) (by ring)
    simp only [smul_eq_mul, mul_zero, add_zero, Real.exp_zero, mul_one] at this
    rwa [show a ^ 2 * w / 4 = t * (q / 4) by rw [ha, ht]; ring]
  have r0 := Real.sqrt_nonneg w
  have rr := Real.sq_sqrt w0.le
  have r2 : √w ≤ 2 := by nlinarith
  have rt : √w * t ≤ 1 := by
    refine abs_le_one_iff_mul_self_le_one.2 ?_ |> (le_abs_self _).trans
    have : √w * t * (√w * t) = w ^ 3 * (1 - K) ^ 2 := by rw [ht]; linear_combination ((1 - K) * w) ^ 2 * rr
    rw [this]
    have c1 : (1 - K) ^ 2 ≤ (1 - K / 2) ^ 3 := by nlinarith [mul_nonneg h0 (sub_nonneg.2 h1), mul_nonneg h0 h0, mul_nonneg (mul_nonneg h0 h0) (sub_nonneg.2 h1)]
    calc _ ≤ w ^ 3 * (1 - K / 2) ^ 3 := by gcongr
      _ = 1 := by rw [← mul_pow, wk, one_pow]
  have := mul_le_mul_of_nonneg_left cv r0
  have := mul_le_mul_of_nonneg_right rt (Real.exp_pos (q / 4)).le
  have := mul_nonneg r0 t0
  nlinarith

/-- One axis for a life: `c` the held spread, `e` the error, `τ` the size of the telling. What is asked and what is erased (`c` may go up at will) may hang on ANYTHING up to then. The error by the held doubt, `e² / c`, keeps a small tail. -/
lemma axis_life (ℱ : Filtration ℕ mΩ) {c e τ ξ : ℕ → Ω → ℝ} (hc : ∀ n, Measurable[ℱ n] (c n)) (he : ∀ n, Measurable[ℱ n] (e n)) (hτ : ∀ n, Measurable[ℱ n] (τ n))
    (c0 : ∀ n ω, 0 < c n ω) (τ0 : ∀ n ω, 0 ≤ τ n ω) (hξ : ∀ n, Measurable (ξ n)) (law : ∀ n, P.map (ξ n) = gaussianReal 0 1)
    (ind : ∀ n, Indep (ℱ n) (MeasurableSpace.comap (ξ n) inferInstance) P)
    (told : ∀ n ω, e (n + 1) ω = ((c n ω)⁻¹ + τ n ω)⁻¹ * ((c n ω)⁻¹ * e n ω - √(τ n ω) * ξ n ω)) (less : ∀ n ω, ((c n ω)⁻¹ + τ n ω)⁻¹ ≤ c (n + 1) ω) (n : ℕ) :
    ∫⁻ ω, ENNReal.ofReal (Real.exp (e n ω ^ 2 / c n ω / 4)) ∂P ≤ ∫⁻ ω, ENNReal.ofReal (Real.exp (e 0 ω ^ 2 / c 0 ω / 4)) ∂P + 2 * n := by
  induction n with
  | zero => simp
  | succ n ih =>
    let A : Ω → ℝ × ℝ := fun ω => ((c n ω)⁻¹ * e n ω / √((c n ω)⁻¹ + τ n ω), -√(τ n ω) / √((c n ω)⁻¹ + τ n ω))
    have hA : Measurable[ℱ n] A := by
      have h1 := (hc n).inv
      have h2 := (h1.add (hτ n)).sqrt
      exact ((h1.mul (he n)).div h2).prodMk ((hτ n).sqrt.neg.div h2)
    have hA' : Measurable A := hA.mono (ℱ.le n) le_rfl
    have hI : IndepFun A (ξ n) P := by rw [IndepFun_iff_Indep]; exact indep_of_indep_of_le_left (ind n) hA.comap_le
    let F : (ℝ × ℝ) × ℝ → ℝ≥0∞ := fun p => ENNReal.ofReal (Real.exp ((p.1.1 + p.1.2 * p.2) ^ 2 / 4))
    have hF : Measurable F := by fun_prop
    have p1 : ∀ ω, ENNReal.ofReal (Real.exp (e (n + 1) ω ^ 2 / c (n + 1) ω / 4)) ≤ F (A ω, ξ n ω) := fun ω => by
      have p0 : 0 < (c n ω)⁻¹ + τ n ω := add_pos_of_pos_of_nonneg (inv_pos.2 (c0 n ω)) (τ0 n ω)
      have sp := Real.sq_sqrt p0.le
      have sn := (Real.sqrt_pos.2 p0).ne'
      refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (div_le_div_of_nonneg_right ?_ (by norm_num)))
      calc e (n + 1) ω ^ 2 / c (n + 1) ω ≤ e (n + 1) ω ^ 2 / ((c n ω)⁻¹ + τ n ω)⁻¹ := div_le_div_of_nonneg_left (sq_nonneg _) (inv_pos.2 p0) (less n ω)
        _ = ((c n ω)⁻¹ * e n ω - √(τ n ω) * ξ n ω) ^ 2 / ((c n ω)⁻¹ + τ n ω) := by rw [told]; field_simp
        _ = ((c n ω)⁻¹ * e n ω - √(τ n ω) * ξ n ω) ^ 2 / √((c n ω)⁻¹ + τ n ω) ^ 2 := by rw [sp]
        _ = _ := by rw [← div_pow]; congr 1; simp only [A]; ring
    calc _ ≤ ∫⁻ ω, F (A ω, ξ n ω) ∂P := lintegral_mono p1
      _ = ∫⁻ p, F p ∂((P.map A).prod (gaussianReal 0 1)) := by
          rw [← law n, ← (indepFun_iff_map_prod_eq_prod_map_map hA'.aemeasurable (hξ n).aemeasurable).1 hI, lintegral_map hF (hA'.prodMk (hξ n))]
      _ = ∫⁻ ω, ∫⁻ x, F (A ω, x) ∂gaussianReal 0 1 ∂P := by rw [lintegral_prod _ hF.aemeasurable, lintegral_map hF.lintegral_prod_right' hA']
      _ ≤ ∫⁻ ω, (ENNReal.ofReal (Real.exp (e n ω ^ 2 / c n ω / 4)) + 2) ∂P := lintegral_mono fun ω => by
          have cp := inv_pos.2 (c0 n ω)
          have p0 : 0 < (c n ω)⁻¹ + τ n ω := add_pos_of_pos_of_nonneg cp (τ0 n ω)
          have sp := Real.sq_sqrt p0.le
          refine axis_step (K := τ n ω / ((c n ω)⁻¹ + τ n ω)) (a := (c n ω)⁻¹ * e n ω / √((c n ω)⁻¹ + τ n ω)) (s := -√(τ n ω) / √((c n ω)⁻¹ + τ n ω)) (div_nonneg (τ0 n ω) p0.le) ((div_le_one p0).2 (by linarith)) ?_ ?_
          · rw [div_pow, sp]; have h1 := c0 n ω; have h2 : 1 + c n ω * τ n ω ≠ 0 := by have := mul_nonneg h1.le (τ0 n ω); positivity
            field_simp; ring
          · rw [div_pow, neg_sq, sp, Real.sq_sqrt (τ0 n ω)]
      _ ≤ _ := by
          rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]
          push_cast; rw [mul_add, mul_one, ← add_assoc]; gcongr

/-- From small tails to one factor for all: weights `w j` (what is held) that sum to at most `B` on every record. -/
lemma factor {J : Type*} {s : Finset J} (hs : s.Nonempty) {w q : J → Ω → ℝ} {B S : ℝ} (hS : 0 < S) (w0 : ∀ j ω, 0 ≤ w j ω) (q0 : ∀ j ω, 0 ≤ q j ω) (hw : ∀ ω, ∑ j ∈ s, w j ω ≤ B)
    (i : ∀ j ∈ s, Integrable (fun ω => Real.exp (q j ω / 4)) P) (h : ∑ j ∈ s, ∫ ω, Real.exp (q j ω / 4) ∂P ≤ S) :
    ∫ ω, ∑ j ∈ s, w j ω * q j ω ∂P ≤ B * (4 * Real.log S) := by
  have B0 : 0 ≤ B := by obtain ⟨ω⟩ := nonempty_of_isProbabilityMeasure P; exact (sum_nonneg fun j _ => w0 j ω).trans (hw ω)
  have I : Integrable (fun ω => B * (4 * (Real.log S - 1 + (∑ j ∈ s, Real.exp (q j ω / 4)) / S))) P := (((integrable_const _).add ((integrable_finsetSum _ i).div_const _)).const_mul _).const_mul _
  calc _ ≤ ∫ ω, B * (4 * (Real.log S - 1 + (∑ j ∈ s, Real.exp (q j ω / 4)) / S)) ∂P := by
        refine integral_mono_of_nonneg (.of_forall fun ω => sum_nonneg fun j _ => mul_nonneg (w0 j ω) (q0 j ω)) I (.of_forall fun ω => ?_)
        have R : ∀ j ∈ s, q j ω ≤ 4 * (Real.log S - 1 + (∑ j ∈ s, Real.exp (q j ω / 4)) / S) := fun j hj => by
          have h1 := Real.add_one_le_exp (q j ω / 4 - Real.log S)
          rw [Real.exp_sub, Real.exp_log hS] at h1
          have h2 : Real.exp (q j ω / 4) / S ≤ (∑ j ∈ s, Real.exp (q j ω / 4)) / S := by
            gcongr; exact single_le_sum (f := fun j => Real.exp (q j ω / 4)) (fun j _ => (Real.exp_pos _).le) hj
          linarith
        simp only
        obtain ⟨j₀, h₀⟩ := hs
        calc _ ≤ ∑ j ∈ s, w j ω * (4 * (Real.log S - 1 + (∑ j ∈ s, Real.exp (q j ω / 4)) / S)) := sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (R j hj) (w0 j ω)
            _ = (∑ j ∈ s, w j ω) * (4 * (Real.log S - 1 + (∑ j ∈ s, Real.exp (q j ω / 4)) / S)) := by rw [sum_mul]
            _ ≤ _ := mul_le_mul_of_nonneg_right (hw ω) ((q0 j₀ ω).trans (R j₀ h₀))
    _ ≤ _ := by
        rw [integral_const_mul, integral_const_mul, integral_add (integrable_const _) ((integrable_finsetSum _ i).div_const _), integral_div, integral_finsetSum _ i]
        have : (∑ j ∈ s, ∫ ω, Real.exp (q j ω / 4) ∂P) / S ≤ 1 := (div_le_one hS).2 h
        simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
        gcongr; linarith

/-- **On fixed axes the price of looking is a logarithm.** Keys on axes `κ` that stay put, `c n i` the held spread on axis `i`. Asks and erases may hang on answers, on the held mean, on anything up to then. If what is held says at most `B` for the whole life on each record, the true loss is at most `4 log S` times that in the mean, `S = |κ| N (Y + 2 N)`. The logarithm stands in the proof alone, not in the agent. -/
theorem axes_life {κ : Type*} [Fintype κ] [Nonempty κ] (ℱ : Filtration ℕ mΩ) {c e τ ξ : κ → ℕ → Ω → ℝ} {D : κ → ℝ} {B Y : ℝ} {N : ℕ} (hN : 0 < N) (hD : ∀ i, 0 ≤ D i)
    (hc : ∀ i n, Measurable[ℱ n] (c i n)) (he : ∀ i n, Measurable[ℱ n] (e i n)) (hτ : ∀ i n, Measurable[ℱ n] (τ i n))
    (c0 : ∀ i n ω, 0 < c i n ω) (τ0 : ∀ i n ω, 0 ≤ τ i n ω) (hξ : ∀ i n, Measurable (ξ i n)) (law : ∀ i n, P.map (ξ i n) = gaussianReal 0 1)
    (ind : ∀ i n, Indep (ℱ n) (MeasurableSpace.comap (ξ i n) inferInstance) P)
    (told : ∀ i n ω, e i (n + 1) ω = ((c i n ω)⁻¹ + τ i n ω)⁻¹ * ((c i n ω)⁻¹ * e i n ω - √(τ i n ω) * ξ i n ω)) (less : ∀ i n ω, ((c i n ω)⁻¹ + τ i n ω)⁻¹ ≤ c i (n + 1) ω)
    (hY : 0 < Y) (first : ∀ i, ∫⁻ ω, ENNReal.ofReal (Real.exp (e i 0 ω ^ 2 / c i 0 ω / 4)) ∂P ≤ ENNReal.ofReal Y)
    (hB : ∀ ω, ∑ n ∈ range N, ∑ i, D i * c i n ω ≤ B) :
    ∫ ω, ∑ n ∈ range N, ∑ i, D i * e i n ω ^ 2 ∂P ≤ B * (4 * Real.log (Fintype.card κ * (N * (Y + 2 * N)))) := by
  have H : ∀ i, ∀ n ∈ range N, ∫⁻ ω, ENNReal.ofReal (Real.exp (e i n ω ^ 2 / c i n ω / 4)) ∂P ≤ ENNReal.ofReal (Y + 2 * N) := fun i n hn => by
    refine (axis_life ℱ (hc i) (he i) (hτ i) (c0 i) (τ0 i) (hξ i) (law i) (ind i) (told i) (less i) n).trans ?_
    rw [ENNReal.ofReal_add hY.le (by positivity), ENNReal.ofReal_mul (by norm_num)]
    refine add_le_add (first i) ?_
    simp only [ENNReal.ofReal_ofNat, ENNReal.ofReal_natCast]
    gcongr; exact (mem_range.1 hn).le
  have ms : ∀ i n, Measurable fun ω => Real.exp (e i n ω ^ 2 / c i n ω / 4) := fun i n =>
    (((((he i n).mono (ℱ.le n) le_rfl).pow_const 2).div ((hc i n).mono (ℱ.le n) le_rfl)).div_const 4).exp
  have I : ∀ j ∈ range N ×ˢ (univ : Finset κ), Integrable (fun ω => Real.exp (e j.2 j.1 ω ^ 2 / c j.2 j.1 ω / 4)) P := fun j hj => by
    refine ⟨(ms _ _).aestronglyMeasurable, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal (.of_forall fun ω => (Real.exp_pos _).le)]
    exact (H j.2 j.1 (mem_product.1 hj).1).trans_lt ENNReal.ofReal_lt_top
  have K : (0 : ℝ) < Fintype.card κ := by exact_mod_cast Fintype.card_pos
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have := factor (P := P) ((nonempty_range_iff.2 hN.ne').product univ_nonempty) (w := fun j ω => D j.2 * c j.2 j.1 ω) (q := fun j ω => e j.2 j.1 ω ^ 2 / c j.2 j.1 ω) (B := B) (S := Fintype.card κ * (N * (Y + 2 * N))) (by positivity)
    (fun j ω => mul_nonneg (hD _) (c0 _ _ _).le) (fun j ω => div_nonneg (sq_nonneg _) (c0 _ _ _).le) (fun ω => by rw [sum_product]; exact hB ω) I (by
      calc _ ≤ ∑ j ∈ range N ×ˢ (univ : Finset κ), (Y + 2 * N) := sum_le_sum fun j hj => by
            rw [integral_eq_lintegral_of_nonneg_ae (.of_forall fun ω => (Real.exp_pos _).le) (ms _ _).aestronglyMeasurable]
            exact ENNReal.toReal_le_of_le_ofReal (by positivity) (H j.2 j.1 (mem_product.1 hj).1)
        _ = _ := by rw [sum_const, card_product, card_range, card_univ, nsmul_eq_mul]; push_cast; ring)
  refine le_of_eq_of_le (integral_congr_ae (.of_forall fun ω => ?_)) this
  simp only
  rw [sum_product]
  refine sum_congr rfl fun n _ => sum_congr rfl fun i _ => ?_
  have := (c0 i n ω).ne'; field_simp

/-! ### Corners -/

/-- **At a best pay with corners**: act `u` pays `v ⬝ x u + a u`. Living by the held mean loses at most twice the root of the held doubt, if `D` covers each slope. A true bound, but it doesn't fall with the distance to the corner, as the claim for certain does. -/
theorem corner_loss {U : Type*} {D C : Matrix ι ι ℝ} (hD : D.PosSemidef) {v m : Ω → ι → ℝ} (h : Careful P (fun ω => v ω - m ω) C) (x : U → ι → ℝ) (a : U → ℝ)
    (cov : ∀ u, ∀ y : ι → ℝ, (x u ⬝ᵥ y) ^ 2 ≤ y ⬝ᵥ D *ᵥ y) {lives rival : Ω → U} (top : ∀ ω u, m ω ⬝ᵥ x u + a u ≤ m ω ⬝ᵥ x (lives ω) + a (lives ω)) {s : ℝ} (hs : 0 < s)
    (i : Integrable (fun ω => (v ω ⬝ᵥ x (rival ω) + a (rival ω)) - (v ω ⬝ᵥ x (lives ω) + a (lives ω))) P) :
    ∫ ω, ((v ω ⬝ᵥ x (rival ω) + a (rival ω)) - (v ω ⬝ᵥ x (lives ω) + a (lives ω))) ∂P ≤ (D * C).trace / s + s := by
  obtain ⟨j, l⟩ := loss_said hD h
  refine (integral_mono i ((j.div_const s).add (integrable_const s)) fun ω => ?_).trans ?_
  · have t := top ω (rival ω)
    have c1 := cov (rival ω) (v ω - m ω)
    have c2 := cov (lives ω) (v ω - m ω)
    simp only [Pi.add_apply]
    set q := (v ω - m ω) ⬝ᵥ D *ᵥ (v ω - m ω)
    have e1 : ∀ u, x u ⬝ᵥ (v ω - m ω) = v ω ⬝ᵥ x u - m ω ⬝ᵥ x u := fun u => by rw [dotProduct_sub, dotProduct_comm, dotProduct_comm (x u)]
    rw [e1] at c1 c2
    have d1 : ∀ z : ℝ, z ^ 2 ≤ q → |z| ≤ (q / s + s) / 2 := fun z hz => by
      have : 2 * |z| * s ≤ q + s * s := by nlinarith [sq_nonneg (|z| - s), sq_abs z]
      rw [show (q / s + s) / 2 = (q + s * s) / (2 * s) by field_simp, le_div_iff₀ (by positivity)]; linarith
    have := le_abs_self (v ω ⬝ᵥ x (rival ω) - m ω ⬝ᵥ x (rival ω))
    have := neg_abs_le (v ω ⬝ᵥ x (lives ω) - m ω ⬝ᵥ x (lives ω))
    linarith [d1 _ c1, d1 _ c2]
  · simp only [Pi.add_apply]
    rw [integral_add (j.div_const s) (integrable_const s), integral_div]
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]; gcongr
end Looks
end HonestErase
end Bamdp

#print axioms Bamdp.HonestErase.erase
#print axioms Bamdp.HonestErase.erase_tail
#print axioms Bamdp.HonestErase.keys
#print axioms Bamdp.HonestErase.write_careful
#print axioms Bamdp.HonestErase.moved
#print axioms Bamdp.HonestErase.careful_life
#print axioms Bamdp.HonestErase.nats
#print axioms Bamdp.HonestErase.line_exists
#print axioms Bamdp.HonestErase.held
#print axioms Bamdp.HonestErase.any_floor
#print axioms Bamdp.HonestErase.beside
#print axioms Bamdp.HonestErase.tail_floor
#print axioms Bamdp.HonestErase.no_record_care
#print axioms Bamdp.HonestErase.plain_write
#print axioms Bamdp.HonestErase.fooled_held
#print axioms Bamdp.HonestErase.fooled
#print axioms Bamdp.HonestErase.axis_life
#print axioms Bamdp.HonestErase.axes_life
#print axioms Bamdp.HonestErase.corner_loss
