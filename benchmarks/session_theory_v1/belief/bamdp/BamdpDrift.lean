import BamdpLeak
import BamdpRate

/-!
# One linear memory on features that move

A network goes on learning and a linear memory sits on one of its layers. After a move the stored steps have new features `ψ`, and the memory holds its evidence with others, `χ`: the old ones, or the old ones taken through a map `A`. `BamdpLearned` treats two trainers: one keeps the memory and adds to every variance, one replays the whole life. It leaves out the memory taken through a map. Here is what that does to the widths, exactly, and what moves cost the list rule of `BamdpLeak`. `ev χ s` is `∑ χᵢ χᵢᵀ` over the stored steps, `told χ y s` is `∑ yᵢ χᵢ`, `Best A φ ψ s` says that `A` is the least squares map on those steps.

**One move.**
* `rebuilt`: the evidence of a rebuild is that of the carry plus that of the rest which the map leaves. `carried`: the rest does not enter what the memory was told. `rebuilt_width`: so with the same prior a carry with the least squares map claims at least the width of a rebuild from the same steps. It loses evidence and nothing else.
* `honest`: the memory with the evidence held as `χ`, read with `ψ`, claims nothing that is off from the readout `θ · ψ` by more than `√B` widths, `√B = √b + √a + √q`: noise and misfit, size of the readout, and the move. `s` can be any part of the life, so it holds after a rebuild from some of the steps.
* `miss_best`, `miss_rebuilt`: `q = 0` if the map was fitted on all stored steps from the features the memory holds, and after a rebuild.
* The amount for any other map: `miss_least` is the least `q`, for a known readout. `miss_table` needs a bound on the length of the readout and the tables `∑ ψ χᵀ` and `∑ χ χᵀ`; these also give the least squares map, and with it `q = 0`. `miss_any` is the whole rest over the stored steps, along the readout, `computable` a bound on it from the length alone, `miss_map` the difference to the best map.
* `chain`: after a carry the memory holds the features of no network. A map fitted from the last network's features leaves what was off before, measured along a readout taken back through the map, and its own rest comes on top. Nothing bounds the first part by the rests alone.
* `noise_carried`: noise that is small in units of the evidence stays so through a map that does not raise the prior (`A D₀ Aᵀ ≤ D`). `noise_misfit`: a misfit `ξ` of the features in use costs up to `b = ∑ ξ²`.

**A life with `J` moves.**
* `bits_moves`: what the life teaches is the fall of `log det P` plus what every move gives back, exactly.
* `life_moves`: at most `J + 1` times `d log (1 + N c / (d lam))`, for features of squared length up to `c`. What a move leaves in the memory is not restricted.
* `moves_rate`: the list rule loses at most `2 e N + 2 √(B N (1 + c / lam) (J + 1) d log (1 + N c / (d lam)))`. The part `q` of `B` is zero for any `J` with a rebuild or the map of `miss_best`; `a` and `b` must hold for every network used, and that is assumed.

**What it does not say.** All this holds for one given life; no probability is in it. That `b` is about `d log N` for fresh noise is the known bound for features chosen before the noise. A network that was fitted to the pays has seen their noise, and steps chosen by their pay have too; then `b` may be larger. `BamdpLearned.replay_errs` prices that for rebuilds, on average, with a countable set of networks. `b` also holds the misfit and errors that go together. On the long recorded life the widths were far too small with features that never move (`benchmarks/memory_features`), so there `b` matters more than `q`. `moves_rate` needs the allowance `B` in the rule. Its factor `J + 1` is an upper bound, far above what was measured; that rises of `log det P` cannot be left out is `BamdpLearned.fads_loss`, for a rule with a bonus, and `BamdpLearned.swell_replay` is finer for small moves. For a map from a sample of the steps nothing is proved but the amount if all are looked at. `e` is the misfit at every version and step, for the readout `θ t` of the network then in use.

The width for a fixed set of features is that of Abbasi-Yadkori, Pál, Szepesvári 2011. Rebuilding a linear memory on the last layer from a buffer is what neural linear bandits do (Riquelme, Tucker, Snoek 2018).
-/

open Matrix Finset
set_option linter.unusedSectionVars false
namespace Bamdp.Drift
open Bamdp.Leak Bamdp.Gaussian
variable {k l n ι : Type*} [Fintype k] [DecidableEq k] [Fintype l] [DecidableEq l] [Fintype n] [DecidableEq n]

/-- The evidence on a stored life: `∑ φᵢ φᵢᵀ`. -/
def ev (φ : ι → k → ℝ) (s : Finset ι) : Matrix k k ℝ := ∑ i ∈ s, vecMulVec (φ i) (φ i)

/-- What the stored pays say: `∑ yᵢ φᵢ`. -/
def told (φ : ι → k → ℝ) (y : ι → ℝ) (s : Finset ι) : k → ℝ := ∑ i ∈ s, y i • φ i

variable {φ : ι → k → ℝ} {ψ : ι → l → ℝ} {s : Finset ι}

lemma ev_form (u w : k → ℝ) : u ⬝ᵥ ev φ s *ᵥ w = ∑ i ∈ s, (u ⬝ᵥ φ i) * (φ i ⬝ᵥ w) := by
  simp only [ev, sum_mulVec, dotProduct_sum]
  exact sum_congr rfl fun i _ => by rw [vecMulVec_mulVec, op_smul_eq_smul, dotProduct_smul, smul_eq_mul, mul_comm]

lemma told_dot (y : ι → ℝ) (u : k → ℝ) : u ⬝ᵥ told φ y s = ∑ i ∈ s, y i * (u ⬝ᵥ φ i) := by
  simp only [told, dotProduct_sum, dotProduct_smul, smul_eq_mul]

/-- `A` is the best linear map from the old to the new features on the stored life: what it leaves is orthogonal to the old features. -/
def Best (A : Matrix l k ℝ) (φ : ι → k → ℝ) (ψ : ι → l → ℝ) (s : Finset ι) : Prop :=
  ∀ (u : l → ℝ) (w : k → ℝ), ∑ i ∈ s, (u ⬝ᵥ (ψ i - A *ᵥ φ i)) * (w ⬝ᵥ φ i) = 0

lemma adj (A : Matrix l k ℝ) (u : l → ℝ) (x : k → ℝ) : (Aᵀ *ᵥ u) ⬝ᵥ x = u ⬝ᵥ A *ᵥ x := by
  rw [mulVec_transpose, dotProduct_mulVec]

lemma carried_form (A : Matrix l k ℝ) (u w : l → ℝ) : u ⬝ᵥ (A * ev φ s * Aᵀ) *ᵥ w = ∑ i ∈ s, (u ⬝ᵥ A *ᵥ φ i) * (w ⬝ᵥ A *ᵥ φ i) := by
  rw [← mulVec_mulVec, ← mulVec_mulVec, ← adj, ev_form]
  exact sum_congr rfl fun i _ => by rw [adj, dotProduct_comm (φ i), adj]

/-- **What a carry loses.** The evidence rebuilt with the new features is the carried evidence plus that of the rest. With one prior the carried width is then never the smaller one (`rebuilt_width`). -/
theorem rebuilt {A : Matrix l k ℝ} (h : Best A φ ψ s) (u : l → ℝ) :
    u ⬝ᵥ ev ψ s *ᵥ u = u ⬝ᵥ (A * ev φ s * Aᵀ) *ᵥ u + ∑ i ∈ s, (u ⬝ᵥ (ψ i - A *ᵥ φ i)) ^ 2 := by
  rw [carried_form, ev_form]
  have h1 := h u (Aᵀ *ᵥ u)
  simp only [adj] at h1
  have : ∀ i ∈ s, (u ⬝ᵥ ψ i) * (ψ i ⬝ᵥ u) = (u ⬝ᵥ A *ᵥ φ i) * (u ⬝ᵥ A *ᵥ φ i) + (u ⬝ᵥ (ψ i - A *ᵥ φ i)) ^ 2 + 2 * ((u ⬝ᵥ (ψ i - A *ᵥ φ i)) * (u ⬝ᵥ A *ᵥ φ i)) := fun i _ => by
    rw [dotProduct_comm (ψ i) u, dotProduct_sub]; ring
  rw [sum_congr rfl this, sum_add_distrib, sum_add_distrib, ← mul_sum, h1]; ring

/-- **What a carry says.** Pays linear in the new features, up to `ξ`. The carried statement is right about the readout `θ`: the rest of the features does not enter, though it was in each pay. -/
theorem carried {A : Matrix l k ℝ} (h : Best A φ ψ s) (θ : l → ℝ) (ξ : ι → ℝ) (u : l → ℝ) :
    u ⬝ᵥ A *ᵥ told φ (fun i => θ ⬝ᵥ ψ i + ξ i) s = u ⬝ᵥ (A * ev φ s * Aᵀ) *ᵥ θ + ∑ i ∈ s, ξ i * (u ⬝ᵥ A *ᵥ φ i) := by
  rw [← adj, told_dot, carried_form, ← sum_add_distrib]
  have h1 := h θ (Aᵀ *ᵥ u)
  rw [← sub_eq_zero, ← sum_sub_distrib, ← h1]
  exact sum_congr rfl fun i _ => by rw [adj, dotProduct_sub]; ring

/-! ### An honest width after the move -/

section Honest
variable {χ : ι → l → ℝ} {D : Matrix l l ℝ} {θ : l → ℝ} {ξ y : ι → ℝ} {a b q : ℝ}

lemma ev_psd (χ : ι → l → ℝ) (s : Finset ι) : (ev χ s).PosSemidef := by
  refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
  · simp only [IsHermitian, conjTranspose_eq_transpose_of_trivial, ev, transpose_sum, transpose_vecMulVec]
  · rw [star_trivial, ev_form]; exact sum_nonneg fun i _ => by rw [dotProduct_comm x]; exact mul_self_nonneg _

lemma ev_sq (χ : ι → l → ℝ) (u : l → ℝ) : form (ev χ s) u = ∑ i ∈ s, (u ⬝ᵥ χ i) ^ 2 := by
  rw [form, ev_form]; exact sum_congr rfl fun i _ => by rw [dotProduct_comm (χ i), sq]

/-- More evidence, no wider claim. -/
lemma inv_anti {L L' : Matrix l l ℝ} (hL : L.PosDef) (hL' : L'.PosDef) (h : ∀ u, form L' u ≤ form L u) (x : l → ℝ) : form L⁻¹ x ≤ form L'⁻¹ x := by
  have hd : IsUnit L.det := hL.isUnit.map Matrix.detMonoidHom
  have hd' : IsUnit L'.det := hL'.isUnit.map Matrix.detMonoidHom
  set u := L⁻¹ *ᵥ x with hu
  have e1 : L *ᵥ u = x := by rw [hu, mulVec_mulVec, mul_nonsing_inv _ hd, one_mulVec]
  have e2 : L' *ᵥ (L'⁻¹ *ᵥ x) = x := by rw [mulVec_mulVec, mul_nonsing_inv _ hd', one_mulVec]
  have e3 : form L u = form L⁻¹ x := by rw [form, e1, dotProduct_comm, form]
  have e4 : form L' (L'⁻¹ *ᵥ x) = form L'⁻¹ x := by rw [form, e2, dotProduct_comm, form]
  have c := cauchy hL'.posSemidef u (L'⁻¹ *ᵥ x)
  have e5 : u ⬝ᵥ x = form L⁻¹ x := by rw [dotProduct_comm, form]
  rw [e2, e4, e5] at c
  have p := form_nonneg hL.inv.posSemidef x
  have p' := form_nonneg hL'.inv.posSemidef x
  have := mul_le_mul_of_nonneg_right (h u) p'
  rw [e3] at this
  rcases p.eq_or_lt with h0 | h0
  · rw [← h0]; exact p'
  · nlinarith

/-- **With one and the same prior a carry claims at least the width of a rebuild.** -/
theorem rebuilt_width {k : Type*} [Fintype k] [DecidableEq k] {φ : ι → k → ℝ} {ψ : ι → l → ℝ} {s : Finset ι} {D : Matrix l l ℝ} (hD : D.PosDef) {A : Matrix l k ℝ} (h : Best A φ ψ s) (x : l → ℝ) :
    form (D + ev ψ s)⁻¹ x ≤ form (D + ev (fun i => A *ᵥ φ i) s)⁻¹ x := by
  refine inv_anti (hD.add_posSemidef (ev_psd _ _)) (hD.add_posSemidef (ev_psd _ _)) (fun u => ?_) x
  have r := rebuilt h u
  have e : u ⬝ᵥ (A * ev φ s * Aᵀ) *ᵥ u = form (ev (fun i => A *ᵥ φ i) s) u := by rw [carried_form, ev_sq]; exact sum_congr rfl fun i _ => (sq _).symm
  have p := sum_nonneg fun i (_ : i ∈ s) => sq_nonneg (u ⬝ᵥ (ψ i - A *ᵥ φ i))
  rw [e] at r
  simp only [form, add_mulVec, dotProduct_add] at r ⊢; linarith

/-- If what a memory was told is off by `z`, and `z` is small in units of the evidence, then its claims are honest. -/
lemma settle {L : Matrix l l ℝ} (hL : L.PosDef) {z : l → ℝ} (hz : ∀ u, (u ⬝ᵥ z) ^ 2 ≤ b * form L u) : Within (form L⁻¹) b (L⁻¹ *ᵥ z) := fun x => by
  have hd : IsUnit L.det := hL.isUnit.map Matrix.detMonoidHom
  have hs : L⁻¹ᵀ = L⁻¹ := by have h := hL.inv.1; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at h
  have e1 : (L⁻¹ *ᵥ z) ⬝ᵥ x = (L⁻¹ *ᵥ x) ⬝ᵥ z := by
    rw [dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, hs]
  have e2 : form L (L⁻¹ *ᵥ x) = form L⁻¹ x := by
    rw [form, mulVec_mulVec, mul_nonsing_inv _ hd, one_mulVec, dotProduct_comm, form]
  rw [e1, ← e2]; exact hz _

/-- **Honest claims on features that the evidence was not taken with.** The memory holds its evidence as if the stored steps had had the features `χ`. The pays are linear in other features `ψ`, those of the network now in use, up to `ξ`. The claims are read with `ψ`.
Three things widen the allowance: `b` for noise and misfit in the pays, `a` for the size of the readout, `q` for the difference between `χ` and `ψ`. How often the features moved before does not enter. -/
theorem honest (hD : D.PosDef) (hy : ∀ i ∈ s, y i = θ ⬝ᵥ ψ i + ξ i) (hb : 0 ≤ b) (hq : 0 ≤ q) (noise : ∀ u, (u ⬝ᵥ told χ ξ s) ^ 2 ≤ b * form (D + ev χ s) u) (size : form D θ ≤ a)
    (miss : ∀ u, (∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i))) ^ 2 ≤ q * form (D + ev χ s) u) : Within (form (D + ev χ s)⁻¹) ((√b + √a + √q) ^ 2) ((D + ev χ s)⁻¹ *ᵥ told χ y s - θ) := by
  have hL : (D + ev χ s).PosDef := hD.add_posSemidef (ev_psd χ s)
  have hd : IsUnit (D + ev χ s).det := hL.isUnit.map Matrix.detMonoidHom
  have e : (D + ev χ s)⁻¹ *ᵥ told χ y s - θ = (D + ev χ s)⁻¹ *ᵥ (told χ y s - (D + ev χ s) *ᵥ θ) := by
    rw [mulVec_sub, mulVec_mulVec, nonsing_inv_mul _ hd, one_mulVec]
  rw [e]
  refine settle hL fun u => ?_
  have ha : 0 ≤ a := (form_nonneg hD.posSemidef θ).trans size
  set F := form (D + ev χ s) u with hF
  have f1 : F = form D u + form (ev χ s) u := by simp only [hF, form, add_mulVec, dotProduct_add]
  have d0 := form_nonneg hD.posSemidef u
  have e0 := form_nonneg (ev_psd χ s) u
  have hF0 : 0 ≤ F := by rw [f1]; positivity
  have split : u ⬝ᵥ (told χ y s - (D + ev χ s) *ᵥ θ) = u ⬝ᵥ told χ ξ s + ∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i)) - u ⬝ᵥ D *ᵥ θ := by
    rw [dotProduct_sub, add_mulVec, dotProduct_add, ev_form, told_dot, told_dot, sum_congr rfl fun i hi => by rw [hy i hi]]
    rw [← sub_eq_zero]
    have : ∑ i ∈ s, (θ ⬝ᵥ ψ i + ξ i) * (u ⬝ᵥ χ i) = ∑ i ∈ s, ξ i * (u ⬝ᵥ χ i) + ∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i)) + ∑ i ∈ s, (u ⬝ᵥ χ i) * (χ i ⬝ᵥ θ) := by
      rw [← sum_add_distrib, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by rw [dotProduct_sub, dotProduct_comm (χ i) θ]; ring
    rw [this]; ring
  have r1 : |u ⬝ᵥ told χ ξ s| ≤ √b * √F := by rw [← Real.sqrt_mul hb]; exact Real.abs_le_sqrt (noise u)
  have r2 : |∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i))| ≤ √q * √F := by
    rw [← Real.sqrt_mul hq]; exact Real.abs_le_sqrt (miss u)
  have r3 : |u ⬝ᵥ D *ᵥ θ| ≤ √a * √F := by
    rw [← Real.sqrt_mul ha]; refine Real.abs_le_sqrt ((cauchy hD.posSemidef u θ).trans ?_)
    rw [mul_comm]; exact mul_le_mul size (by linarith) d0 ha
  have r : |u ⬝ᵥ (told χ y s - (D + ev χ s) *ᵥ θ)| ≤ (√b + √a + √q) * √F := by
    rw [split]
    have := abs_sub (u ⬝ᵥ told χ ξ s + ∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i))) (u ⬝ᵥ D *ᵥ θ)
    have := abs_add_le (u ⬝ᵥ told χ ξ s) (∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i)))
    linarith
  calc _ = |u ⬝ᵥ (told χ y s - (D + ev χ s) *ᵥ θ)| ^ 2 := (sq_abs _).symm
    _ ≤ ((√b + √a + √q) * √F) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) r 2
    _ = _ := by rw [mul_pow, Real.sq_sqrt hF0]

/-- **Nothing to add for a map fitted on the whole stored life.** -/
lemma miss_best {A : Matrix l k ℝ} (h : Best A φ ψ s) (θ u : l → ℝ) : ∑ i ∈ s, (u ⬝ᵥ A *ᵥ φ i) * (θ ⬝ᵥ (ψ i - A *ᵥ φ i)) = 0 := by
  rw [← h θ (Aᵀ *ᵥ u)]; exact sum_congr rfl fun i _ => by rw [adj, mul_comm]

/-- Nothing to add after a rebuild either: the memory holds the features in use. -/
lemma miss_rebuilt (θ u : l → ℝ) : ∑ i ∈ s, (u ⬝ᵥ ψ i) * (θ ⬝ᵥ (ψ i - ψ i)) = 0 := by simp

lemma cs (hD : D.PosDef) (χ : ι → l → ℝ) (u : l → ℝ) (r : ι → ℝ) : (∑ i ∈ s, (u ⬝ᵥ χ i) * r i) ^ 2 ≤ (∑ i ∈ s, r i ^ 2) * form (D + ev χ s) u := by
  have h := sum_mul_sq_le_sq_mul_sq s (fun i => u ⬝ᵥ χ i) r
  rw [← ev_sq, mul_comm] at h
  refine h.trans (mul_le_mul_of_nonneg_left ?_ (sum_nonneg fun i _ => sq_nonneg _))
  have h1 := form_nonneg hD.posSemidef u
  simp only [form, add_mulVec, dotProduct_add] at h1 ⊢; linarith

/-- **The least amount to add**, whatever the features held are: `z · L⁻¹ z` for `z = ∑ (θ · (ψᵢ - χᵢ)) χᵢ`. -/
theorem miss_least (hD : D.PosDef) (χ ψ : ι → l → ℝ) (θ : l → ℝ) :
    (∀ u, (∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i))) ^ 2 ≤ form (D + ev χ s)⁻¹ (told χ (fun i => θ ⬝ᵥ (ψ i - χ i)) s) * form (D + ev χ s) u) ∧
    ∀ q, 0 ≤ q → (∀ u, (∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i))) ^ 2 ≤ q * form (D + ev χ s) u) → form (D + ev χ s)⁻¹ (told χ (fun i => θ ⬝ᵥ (ψ i - χ i)) s) ≤ q := by
  have hL : (D + ev χ s).PosDef := hD.add_posSemidef (ev_psd χ s)
  set L := D + ev χ s
  set z := told χ (fun i => θ ⬝ᵥ (ψ i - χ i)) s with hz
  have hd : IsUnit L.det := hL.isUnit.map Matrix.detMonoidHom
  have e : ∀ u, ∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i)) = u ⬝ᵥ z := fun u => by rw [hz, told_dot]; exact sum_congr rfl fun i _ => mul_comm _ _
  have back : L *ᵥ (L⁻¹ *ᵥ z) = z := by rw [mulVec_mulVec, mul_nonsing_inv _ hd, one_mulVec]
  have e2 : form L (L⁻¹ *ᵥ z) = form L⁻¹ z := by rw [form, back, dotProduct_comm, form]
  simp only [e]
  constructor
  · intro u
    have h := cauchy hL.posSemidef u (L⁻¹ *ᵥ z)
    rwa [back, e2, mul_comm] at h
  · intro q q0 hq
    have h := hq (L⁻¹ *ᵥ z)
    have e3 : (L⁻¹ *ᵥ z) ⬝ᵥ z = form L⁻¹ z := by rw [dotProduct_comm, form]
    rw [e2, e3, sq] at h
    rcases (form_nonneg hL.inv.posSemidef z).eq_or_lt with h0 | h0
    · rwa [← h0]
    · exact le_of_mul_le_mul_right h h0

/-- **The amount from tables alone**, without the readout: for `lam |θ|² ≤ a`, `a / lam` times the sum over the new features `j` of `z · L⁻¹ z` with `z = ∑ (ψᵢⱼ - χᵢⱼ) χᵢ`. It takes `∑ ψ χᵀ` and `∑ χ χᵀ` over the stored steps. Zero if `ψ - χ` is orthogonal to `χ`. -/
theorem miss_table (hD : D.PosDef) {lam : ℝ} (hl : 0 < lam) (ha : lam * (θ ⬝ᵥ θ) ≤ a) (χ ψ : ι → l → ℝ) (u : l → ℝ) :
    (∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i))) ^ 2 ≤ (a / lam * ∑ j, form (D + ev χ s)⁻¹ (told χ (fun i => ψ i j - χ i j) s)) * form (D + ev χ s) u := by
  have hL : (D + ev χ s).PosDef := hD.add_posSemidef (ev_psd χ s)
  have hF := form_nonneg hL.posSemidef u
  have h1 : ∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i)) = ∑ j, θ j * (u ⬝ᵥ told χ (fun i => ψ i j - χ i j) s) := by
    simp only [told_dot, mul_sum]; rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [show θ ⬝ᵥ (ψ i - χ i) = ∑ j, θ j * (ψ i j - χ i j) from rfl, mul_sum]; exact sum_congr rfl fun j _ => by ring
  have h2 : ∀ j, (u ⬝ᵥ told χ (fun i => ψ i j - χ i j) s) ^ 2 ≤ form (D + ev χ s)⁻¹ (told χ (fun i => ψ i j - χ i j) s) * form (D + ev χ s) u := fun j => by
    have h := (miss_least (s := s) hD χ (fun i => χ i + (ψ i j - χ i j) • Pi.single j 1) (Pi.single j 1)).1 u
    simpa [told_dot, mul_comm] using h
  have h3 : θ ⬝ᵥ θ ≤ a / lam := by rw [le_div_iff₀ hl]; linarith
  have h4 : 0 ≤ ∑ j, (u ⬝ᵥ told χ (fun i => ψ i j - χ i j) s) ^ 2 := sum_nonneg fun j _ => sq_nonneg _
  have h5 : 0 ≤ a / lam := (sum_nonneg fun j _ => mul_self_nonneg _ : 0 ≤ θ ⬝ᵥ θ).trans h3
  rw [h1]
  calc _ ≤ (∑ j, θ j ^ 2) * ∑ j, (u ⬝ᵥ told χ (fun i => ψ i j - χ i j) s) ^ 2 := sum_mul_sq_le_sq_mul_sq _ _ _
    _ = (θ ⬝ᵥ θ) * ∑ j, (u ⬝ᵥ told χ (fun i => ψ i j - χ i j) s) ^ 2 := by simp [dotProduct, sq]
    _ ≤ a / lam * ∑ j, (u ⬝ᵥ told χ (fun i => ψ i j - χ i j) s) ^ 2 := mul_le_mul_of_nonneg_right h3 h4
    _ ≤ a / lam * ∑ j, form (D + ev χ s)⁻¹ (told χ (fun i => ψ i j - χ i j) s) * form (D + ev χ s) u := mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => h2 j) h5
    _ = _ := by rw [← sum_mul]; ring

/-- **The amount to add for any other map**, one from a sample or an old one. With `B` the best map: how far the two maps differ on the stored steps, along the readout. -/
theorem miss_map (hD : D.PosDef) {A B : Matrix l k ℝ} (h : Best B φ ψ s) (θ u : l → ℝ) :
    (∑ i ∈ s, (u ⬝ᵥ A *ᵥ φ i) * (θ ⬝ᵥ (ψ i - A *ᵥ φ i))) ^ 2 ≤ (∑ i ∈ s, (θ ⬝ᵥ (B - A) *ᵥ φ i) ^ 2) * form (D + ev (fun i => A *ᵥ φ i) s) u := by
  have e : ∑ i ∈ s, (u ⬝ᵥ A *ᵥ φ i) * (θ ⬝ᵥ (ψ i - A *ᵥ φ i)) = ∑ i ∈ s, (u ⬝ᵥ A *ᵥ φ i) * (θ ⬝ᵥ (B - A) *ᵥ φ i) := by
    rw [← sub_eq_zero, ← sum_sub_distrib, ← h θ (Aᵀ *ᵥ u)]
    exact sum_congr rfl fun i _ => by rw [adj, sub_mulVec, dotProduct_sub, dotProduct_sub, dotProduct_sub]; ring
  rw [e]; exact cs hD (fun i => A *ᵥ φ i) u _

/-- The same without the best map, for any held features: the whole rest on the stored steps. -/
lemma miss_any (hD : D.PosDef) (χ ψ : ι → l → ℝ) (θ u : l → ℝ) : (∑ i ∈ s, (u ⬝ᵥ χ i) * (θ ⬝ᵥ (ψ i - χ i))) ^ 2 ≤ (∑ i ∈ s, (θ ⬝ᵥ (ψ i - χ i)) ^ 2) * form (D + ev χ s) u := cs hD χ u _

/-- **The amount can be computed** without the readout: for the prior `lam` and `lam |θ|² ≤ a` it is at most `a / lam` times the squared length of the differences. -/
lemma computable {lam : ℝ} (hl : 0 < lam) (ha : lam * (θ ⬝ᵥ θ) ≤ a) (r : ι → l → ℝ) : ∑ i ∈ s, (θ ⬝ᵥ r i) ^ 2 ≤ a / lam * ∑ i ∈ s, r i ⬝ᵥ r i := by
  rw [mul_sum]; refine sum_le_sum fun i _ => ?_
  have h1 := sum_mul_sq_le_sq_mul_sq univ θ (r i)
  have h2 : θ ⬝ᵥ θ ≤ a / lam := by rw [le_div_iff₀ hl]; linarith
  have h3 : 0 ≤ r i ⬝ᵥ r i := sum_nonneg fun j _ => mul_self_nonneg _
  calc (θ ⬝ᵥ r i) ^ 2 ≤ (θ ⬝ᵥ θ) * (r i ⬝ᵥ r i) := by simpa [dotProduct, sq] using h1
    _ ≤ _ := mul_le_mul_of_nonneg_right h2 h3

lemma root_add (p r : ι → ℝ) : √(∑ i ∈ s, (p i + r i) ^ 2) ≤ √(∑ i ∈ s, p i ^ 2) + √(∑ i ∈ s, r i ^ 2) := by
  have h1 := sum_nonneg fun i (_ : i ∈ s) => sq_nonneg (p i)
  have h2 := sum_nonneg fun i (_ : i ∈ s) => sq_nonneg (r i)
  rw [Real.sqrt_le_left (by positivity), add_sq, Real.sq_sqrt h1, Real.sq_sqrt h2]
  have h := Real.sum_mul_le_sqrt_mul_sqrt s p r
  have e : ∑ i ∈ s, (p i + r i) ^ 2 = ∑ i ∈ s, p i ^ 2 + 2 * ∑ i ∈ s, p i * r i + ∑ i ∈ s, r i ^ 2 := by
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring
  rw [e]; linarith

/-- **A map fitted from other features than those held does not take away what was off.** `χ` is what the memory holds, `φ` the features of the old network, which differ from `χ` after an earlier carry. Take `χ` through a map that was fitted on `φ`: to the root of the amount comes the rest of this move, and what was off before stays, now measured along `Aᵀ θ`. That can be longer than the readout of any network in use. -/
theorem chain (A : Matrix l k ℝ) (φ χ : ι → k → ℝ) (ψ : ι → l → ℝ) (θ : l → ℝ) :
    √(∑ i ∈ s, (θ ⬝ᵥ (ψ i - A *ᵥ χ i)) ^ 2) ≤ √(∑ i ∈ s, (θ ⬝ᵥ (ψ i - A *ᵥ φ i)) ^ 2) + √(∑ i ∈ s, ((Aᵀ *ᵥ θ) ⬝ᵥ (φ i - χ i)) ^ 2) := by
  refine le_trans (le_of_eq ?_) (root_add _ _)
  congr 1; exact sum_congr rfl fun i _ => by rw [adj, mulVec_sub, dotProduct_sub, dotProduct_sub, dotProduct_sub]; ring

/-- Noise that was small in units of the old evidence is small in units of the carried one, if the new prior is at least the old one carried. -/
lemma noise_carried {A : Matrix l k ℝ} {D₀ : Matrix k k ℝ} (hb : 0 ≤ b) (h : ∀ w, (w ⬝ᵥ told φ ξ s) ^ 2 ≤ b * form (D₀ + ev φ s) w) (hD : ∀ u, form D₀ (Aᵀ *ᵥ u) ≤ form D u) (u : l → ℝ) :
    (u ⬝ᵥ told (fun i => A *ᵥ φ i) ξ s) ^ 2 ≤ b * form (D + ev (fun i => A *ᵥ φ i) s) u := by
  have e : u ⬝ᵥ told (fun i => A *ᵥ φ i) ξ s = (Aᵀ *ᵥ u) ⬝ᵥ told φ ξ s := by rw [told_dot, told_dot]; exact sum_congr rfl fun i _ => by rw [adj]
  rw [e]; refine (h _).trans (mul_le_mul_of_nonneg_left ?_ hb)
  simp only [form, add_mulVec, dotProduct_add]; change form D₀ _ + form (ev φ s) _ ≤ form D u + form (ev _ s) u
  rw [ev_sq, ev_sq]; have := hD u; simp only [adj]; linarith

/-- Pays that the features in use miss by `ξ` ask for `b = ∑ ξ²`, which for a steady miss grows with the life, while the width shrinks. -/
lemma noise_misfit (hD : D.PosDef) (χ : ι → l → ℝ) (ξ : ι → ℝ) (u : l → ℝ) : (u ⬝ᵥ told χ ξ s) ^ 2 ≤ (∑ i ∈ s, ξ i ^ 2) * form (D + ev χ s) u := by
  rw [told_dot, sum_congr rfl fun i _ => mul_comm (ξ i) _]
  exact cs hD χ u ξ
end Honest

/-! ### A life with moves -/

section Life
variable {P : ℕ → Matrix l l ℝ} {x : ℕ → l → ℝ} {M : Finset ℕ} {N : ℕ}

/-- What the life teaches in all, if after the write of step `t ∈ M` the features move and the memory is made anew in any way: the fall of `log det P`, and in addition what each move gives back. -/
theorem bits_moves (hP : ∀ t, (P t).PosDef) (hw : ∀ t, t ∉ M → P (t + 1) = Belief.stepP 1 (x t) (P t)) :
    ∑ t ∈ range N, Real.log (1 + form (P t) (x t)) = Real.log (P 0).det - Real.log (P N).det + ∑ t ∈ (range N).filter (· ∈ M), (Real.log (P (t + 1)).det - Real.log (Belief.stepP 1 (x t) (P t)).det) := by
  have e : ∀ t, Real.log (1 + form (P t) (x t)) = (Real.log (P t).det - Real.log (P (t + 1)).det) + if t ∈ M then Real.log (P (t + 1)).det - Real.log (Belief.stepP 1 (x t) (P t)).det else 0 := fun t => by
    have := logdet_step (φ := x t) one_pos (hP t)
    rw [div_one] at this; change _ + Real.log (1 + form (P t) (x t)) = _ at this
    split_ifs with h
    · linarith
    · rw [hw t h]; linarith
  rw [sum_congr rfl fun t _ => e t, sum_add_distrib, sum_range_sub', sum_ite, sum_const_zero, add_zero]

/-- **The list rule on features that move.** At each step the version with the largest claim is followed, read with the network in use at that step, whose readout `θ t` is that network's own. The claims are honest with allowance `B`. `R` bounds what the life teaches.
A move costs through `R` (`bits_moves`) and through `B` (`honest`), and in no other way. -/
theorem moves_loss {V : Type*} {ψ : ℕ → V → l → ℝ} {p : ℕ → V} {m θ : ℕ → l → ℝ} {μ : V → ℝ} {e B X R : ℝ} (hP : ∀ t, (P t).PosSemidef) (hB : 0 ≤ B) (hμ : ∀ t i, |μ i - θ t ⬝ᵥ ψ t i| ≤ e) (hW : ∀ t, Within (form (P t)) B (m t - θ t))
    (hp : ∀ t i, m t ⬝ᵥ ψ t i + √(B * form (P t) (ψ t i)) ≤ m t ⬝ᵥ ψ t (p t) + √(B * form (P t) (ψ t (p t)))) (hX : ∀ t, form (P t) (ψ t (p t)) ≤ X) (hR : ∑ t ∈ range N, Real.log (1 + form (P t) (ψ t (p t))) ≤ R) (i : V) :
    ∑ t ∈ range N, (μ i - μ (p t)) ≤ 2 * e * N + 2 * √(B * (N * ((1 + X) * R))) := by
  have h1 : ∑ t ∈ range N, (μ i - μ (p t)) ≤ ∑ t ∈ range N, (2 * e + 2 * √(B * form (P t) (ψ t (p t)))) := sum_le_sum fun t _ =>
    two_widths (Q := fun t => form (P t)) (ψ := ψ t) (hμ t) (hW t) (hp t) i
  refine h1.trans ?_
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← mul_sum]
  have h2 : ∀ t, form (P t) (ψ t (p t)) ≤ (1 + X) * Real.log (1 + form (P t) (ψ t (p t))) := fun t => by
    set q := form (P t) (ψ t (p t)); have hq : 0 ≤ q := form_nonneg (hP t) _
    have h4 := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + q by positivity)
    have h5 : 1 - (1 + q)⁻¹ = q / (1 + q) := by field_simp; ring
    rw [h5] at h4
    calc q = (1 + q) * (q / (1 + q)) := by field_simp
      _ ≤ (1 + X) * (q / (1 + q)) := mul_le_mul_of_nonneg_right (by linarith [hX t]) (by positivity)
      _ ≤ _ := mul_le_mul_of_nonneg_left h4 (by linarith [hX t])
  have h3 : (∑ t ∈ range N, √(B * form (P t) (ψ t (p t)))) ^ 2 ≤ B * (N * ((1 + X) * R)) := by
    have h4 := sum_mul_sq_le_sq_mul_sq (range N) (fun _ => (1 : ℝ)) (fun t => √(B * form (P t) (ψ t (p t))))
    simp only [one_mul, one_pow, sum_const, card_range, nsmul_eq_mul, mul_one] at h4
    refine h4.trans ?_
    calc (N : ℝ) * ∑ t ∈ range N, √(B * form (P t) (ψ t (p t))) ^ 2 = N * (B * ∑ t ∈ range N, form (P t) (ψ t (p t))) := by
          congr 1; rw [mul_sum]; exact sum_congr rfl fun t _ => Real.sq_sqrt (mul_nonneg hB (form_nonneg (hP t) _))
      _ ≤ N * (B * ((1 + X) * R)) := by
          refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ hB) N.cast_nonneg
          refine (sum_le_sum fun t _ => h2 t).trans ?_
          rw [← mul_sum]; exact mul_le_mul_of_nonneg_left hR (by linarith [hX 0, form_nonneg (hP 0) (ψ 0 (p 0))])
      _ = _ := by ring
  linarith [Real.le_sqrt_of_sq_le h3]
end Life

section Room
variable {lam c : ℝ} {n : ℕ}

lemma prior_posDef (hl : 0 < lam) (χ : ι → l → ℝ) (s : Finset ι) : (lam • (1 : Matrix l l ℝ) + ev χ s).PosDef := (PosDef.one.smul hl).add_posSemidef (ev_psd χ s)

lemma claim_le (hl : 0 < lam) (χ : ι → l → ℝ) (s : Finset ι) (x : l → ℝ) : form (lam • (1 : Matrix l l ℝ) + ev χ s)⁻¹ x ≤ (x ⬝ᵥ x) / lam := by
  have hL := prior_posDef hl χ s
  set L := lam • (1 : Matrix l l ℝ) + ev χ s with hLd
  have hd : IsUnit L.det := hL.isUnit.map Matrix.detMonoidHom
  set u := L⁻¹ *ᵥ x with hu
  have e1 : form L u = x ⬝ᵥ u := by rw [form, hu, mulVec_mulVec, mul_nonsing_inv _ hd, one_mulVec, dotProduct_comm]
  have e2 : form L u = lam * (u ⬝ᵥ u) + form (ev χ s) u := by simp only [hLd, form, add_mulVec, dotProduct_add, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  have e3 := form_nonneg (ev_psd χ s) u
  have h1 : (x ⬝ᵥ u) ^ 2 ≤ (x ⬝ᵥ x) * (u ⬝ᵥ u) := by simpa [dotProduct, sq] using sum_mul_sq_le_sq_mul_sq univ x u
  have h2 : 0 ≤ x ⬝ᵥ x := sum_nonneg fun j _ => mul_self_nonneg _
  have h3 : 0 ≤ u ⬝ᵥ u := sum_nonneg fun j _ => mul_self_nonneg _
  change x ⬝ᵥ u ≤ _
  rw [le_div_iff₀ hl]
  by_contra h
  push Not at h
  have h4 : 0 < x ⬝ᵥ u := by by_contra h5; nlinarith
  have h5 : lam * (x ⬝ᵥ u) ^ 2 ≤ (x ⬝ᵥ x) * (x ⬝ᵥ u) := by
    calc _ ≤ lam * ((x ⬝ᵥ x) * (u ⬝ᵥ u)) := mul_le_mul_of_nonneg_left h1 hl.le
      _ = (x ⬝ᵥ x) * (lam * (u ⬝ᵥ u)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) h2
  nlinarith [mul_lt_mul_of_pos_right h h4]

lemma det_inv_log {L : Matrix l l ℝ} : Real.log (L⁻¹).det = -Real.log L.det := by rw [det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv]

/-- `log det P` of a memory with prior `lam` and at most `n` steps of squared length at most `c`. -/
lemma room [Nonempty l] (hl : 0 < lam) (hc : 0 ≤ c) (χ : ι → l → ℝ) (s : Finset ι) (hn : s.card ≤ n) (h : ∀ i ∈ s, χ i ⬝ᵥ χ i ≤ c) :
    Real.log ((lam • (1 : Matrix l l ℝ) + ev χ s)⁻¹).det ≤ -(Fintype.card l * Real.log lam) ∧
    -(Fintype.card l * Real.log lam) - Fintype.card l * Real.log (1 + n * c / (Fintype.card l * lam)) ≤ Real.log ((lam • (1 : Matrix l l ℝ) + ev χ s)⁻¹).det := by
  have hL := prior_posDef hl χ s
  have hd : (0 : ℝ) < Fintype.card l := Nat.cast_pos.2 Fintype.card_pos
  constructor
  · refine (logdet_le_trace hL.inv).trans ?_
    rw [← mul_neg, ← Real.log_inv]
    refine mul_le_mul_of_nonneg_left (Real.log_le_log (div_pos hL.inv.trace_pos hd) ?_) hd.le
    rw [div_le_iff₀ hd, trace]
    refine (sum_le_sum (g := fun _ => lam⁻¹) fun i _ => ?_).trans (le_of_eq (by rw [sum_const, card_univ, nsmul_eq_mul, mul_comm]))
    have := claim_le hl χ s (Pi.single i 1)
    simpa [form] using this
  · rw [det_inv_log]
    have h1 := logdet_le_trace hL
    have h2 : (lam • (1 : Matrix l l ℝ) + ev χ s).trace ≤ Fintype.card l * lam + n * c := by
      have e : (ev χ s).trace = ∑ i ∈ s, χ i ⬝ᵥ χ i := by rw [ev, trace_sum]; exact sum_congr rfl fun i _ => trace_vecMulVec _ _
      rw [trace_add, trace_smul, trace_one, smul_eq_mul, e, mul_comm]
      have h3 := sum_le_card_nsmul s _ c h
      rw [nsmul_eq_mul] at h3
      have h4 : (s.card : ℝ) * c ≤ n * c := mul_le_mul_of_nonneg_right (by exact_mod_cast hn) hc
      linarith
    have h3 : Real.log ((lam • (1 : Matrix l l ℝ) + ev χ s).trace / Fintype.card l) ≤ Real.log lam + Real.log (1 + n * c / (Fintype.card l * lam)) := by
      rw [← Real.log_mul hl.ne' (by positivity)]
      refine Real.log_le_log (div_pos hL.trace_pos hd) ?_
      rw [div_le_iff₀ hd]; refine h2.trans (le_of_eq ?_); field_simp
    have := mul_le_mul_of_nonneg_left h3 hd.le
    linarith

/-- The memory at step `t` of a life: prior `lam`, and the steps before `t` with the features `χ t` that it holds them with. -/
noncomputable def mem (lam : ℝ) (χ : ℕ → ℕ → l → ℝ) (t : ℕ) : Matrix l l ℝ := (lam • (1 : Matrix l l ℝ) + ev (χ t) (range t))⁻¹

/-- `life_moves` when the features held stay short. -/
lemma life_moves_short [Nonempty l] {χ : ℕ → ℕ → l → ℝ} {x : ℕ → l → ℝ} {M : Finset ℕ} {N : ℕ} (hl : 0 < lam) (hc : 0 ≤ c) (hχ : ∀ t i, χ t i ⬝ᵥ χ t i ≤ c) (hx : ∀ t, x t ⬝ᵥ x t ≤ c)
    (keep : ∀ t, t ∉ M → (∀ i < t, χ (t + 1) i = χ t i) ∧ χ (t + 1) t = x t) :
    ∑ t ∈ range N, Real.log (1 + form (mem lam χ t) (x t)) ≤ (M.card + 1) * (Fintype.card l * Real.log (1 + N * c / (Fintype.card l * lam))) := by
  have hP : ∀ t, (mem lam χ t).PosDef := fun t => (prior_posDef hl _ _).inv
  -- a write of `x t`, seen as features
  have wr : ∀ t, Belief.stepP 1 (x t) (mem lam χ t) = (lam • (1 : Matrix l l ℝ) + ev (Function.update (χ t) t (x t)) (range (t + 1)))⁻¹ := fun t => by
    have h1 := Belief.stepP_inv (φ := x t) one_pos (hP t)
    have h2 : (mem lam χ t)⁻¹ = lam • (1 : Matrix l l ℝ) + ev (χ t) (range t) := by
      rw [mem, nonsing_inv_nonsing_inv _ ((prior_posDef hl _ _).isUnit.map Matrix.detMonoidHom)]
    have h3 : ev (Function.update (χ t) t (x t)) (range (t + 1)) = ev (χ t) (range t) + vecMulVec (x t) (x t) := by
      rw [ev, sum_range_succ, Function.update_self]; congr 1
      exact sum_congr rfl fun i hi => by rw [Function.update_of_ne (mem_range.1 hi).ne]
    have hu : IsUnit (Belief.stepP 1 (x t) (mem lam χ t)).det := (Belief.stepP_posDef (φ := x t) one_pos (hP t)).isUnit.map Matrix.detMonoidHom
    rw [← nonsing_inv_nonsing_inv _ hu, h1, h2, h3]; congr 1; simp [add_assoc]
  have hw : ∀ t, t ∉ M → mem lam χ (t + 1) = Belief.stepP 1 (x t) (mem lam χ t) := fun t ht => by
    rw [wr, mem]; congr 2
    refine sum_congr rfl fun i hi => ?_
    rcases (Nat.lt_succ_iff_lt_or_eq.1 (mem_range.1 hi)) with h | rfl
    · rw [Function.update_of_ne h.ne, (keep t ht).1 i h]
    · rw [Function.update_self, (keep i ht).2]
  have hup : ∀ t i, Function.update (χ t) t (x t) i ⬝ᵥ Function.update (χ t) t (x t) i ≤ c := fun t i => by
    by_cases h : i = t
    · subst h; rw [Function.update_self]; exact hx _
    · rw [Function.update_of_ne h]; exact hχ _ _
  rw [bits_moves hP hw]
  set d : ℝ := (Fintype.card l : ℝ)
  set G := d * Real.log (1 + N * c / (d * lam))
  have g0 : 0 ≤ N * c / (d * lam) := by positivity
  have hG : 0 ≤ G := mul_nonneg (Nat.cast_nonneg _) (Real.log_nonneg (by linarith))
  have h4 : ∑ t ∈ (range N).filter (· ∈ M), (Real.log (mem lam χ (t + 1)).det - Real.log (Belief.stepP 1 (x t) (mem lam χ t)).det) ≤ ((range N).filter (· ∈ M)).card • G := sum_le_card_nsmul _ _ _ fun t ht => by
    have hN : t + 1 ≤ N := mem_range.1 (mem_filter.1 ht).1
    have a := (room hl hc (χ (t + 1)) (range (t + 1)) (n := N) (by simpa using hN) fun i _ => hχ _ i).1
    have b := (room hl hc (Function.update (χ t) t (x t)) (range (t + 1)) (n := N) (by simpa using hN) fun i _ => hup t i).2
    rw [wr]; change Real.log ((lam • (1 : Matrix l l ℝ) + ev (χ (t + 1)) (range (t + 1)))⁻¹).det - _ ≤ G
    linarith
  have h5 : (((range N).filter (· ∈ M)).card : ℝ) ≤ M.card := by exact_mod_cast card_le_card fun t ht => (mem_filter.1 ht).2
  have h6 := mul_le_mul_of_nonneg_right h5 hG
  have a := (room hl hc (χ 0) (range 0) (n := N) (by simp) fun i _ => hχ _ i).1
  have b := (room hl hc (χ N) (range N) (n := N) (by simp) fun i _ => hχ _ i).2
  rw [nsmul_eq_mul] at h4
  change _ ≤ (_ + 1) * G
  change Real.log (mem lam χ 0).det ≤ _ at a
  change _ ≤ Real.log (mem lam χ N).det at b
  linarith

/-- **What a life with `J` moves teaches at most.** The features written have squared length up to `c`. At a step in `M` what the memory holds may become anything: a rebuild, a rebuild from some of the steps (the others get `0`), a carry through any map, or one with its evidence divided. Only the prior `lam` must be there after the move. -/
theorem life_moves [Nonempty l] {lam c : ℝ} {χ : ℕ → ℕ → l → ℝ} {x : ℕ → l → ℝ} {M : Finset ℕ} {N : ℕ} (hl : 0 < lam) (hx : ∀ t, x t ⬝ᵥ x t ≤ c)
    (keep : ∀ t, t ∉ M → (∀ i < t, χ (t + 1) i = χ t i) ∧ χ (t + 1) t = x t) :
    ∑ t ∈ range N, Real.log (1 + form (mem lam χ t) (x t)) ≤ (M.card + 1) * (Fintype.card l * Real.log (1 + N * c / (Fintype.card l * lam))) := by
  classical
  have hc : 0 ≤ c := (sum_nonneg fun j _ => mul_self_nonneg _ : 0 ≤ x 0 ⬝ᵥ x 0).trans (hx 0)
  -- only the steps since the last move
  let χ' : ℕ → ℕ → l → ℝ := fun t i => if ∃ r ∈ M, i ≤ r ∧ r < t then 0 else x i
  have same : ∀ t, ∀ i < t, (¬ ∃ r ∈ M, i ≤ r ∧ r < t) → χ t i = x i := fun t => by
    induction t with
    | zero => intro i hi; omega
    | succ t ih =>
      intro i hi hn
      have ht : t ∉ M := fun h => hn ⟨t, h, by omega, by omega⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h | rfl
      · rw [(keep t ht).1 i h]; exact ih i h fun ⟨r, a, b, d⟩ => hn ⟨r, a, b, by omega⟩
      · exact (keep i ht).2
  have h := life_moves_short (χ := χ') (x := x) (M := M) (N := N) hl hc
    (fun t i => by dsimp only [χ']; split_ifs; · simpa using hc
                   · exact hx i) hx
    (fun t ht => ⟨fun i _ => by
        have : (∃ r ∈ M, i ≤ r ∧ r < t + 1) ↔ ∃ r ∈ M, i ≤ r ∧ r < t :=
          ⟨fun ⟨r, a, b, d⟩ => ⟨r, a, b, lt_of_le_of_ne (by omega) fun e => ht (e ▸ a)⟩, fun ⟨r, a, b, d⟩ => ⟨r, a, b, by omega⟩⟩
        simp only [χ', this], by
        have : ¬ ∃ r ∈ M, t ≤ r ∧ r < t + 1 := fun ⟨r, a, b, d⟩ => ht ((show r = t by omega) ▸ a)
        simp only [χ', this, ite_false]⟩)
  refine (sum_le_sum fun t _ => ?_).trans h
  have q := form_nonneg (prior_posDef hl (χ t) (range t)).inv.posSemidef (x t)
  refine Real.log_le_log (by change 0 < 1 + form (lam • (1 : Matrix l l ℝ) + ev (χ t) (range t))⁻¹ (x t); linarith) (add_le_add_right (inv_anti (prior_posDef hl _ _) (prior_posDef hl _ _) (fun u => ?_) _) _)
  have f : ∀ χ : ℕ → l → ℝ, form (lam • (1 : Matrix l l ℝ) + ev χ (range t)) u = form (lam • (1 : Matrix l l ℝ)) u + ∑ i ∈ range t, (u ⬝ᵥ χ i) ^ 2 := fun χ => by
    rw [← ev_sq]; simp only [form, add_mulVec, dotProduct_add]
  rw [f, f]
  refine add_le_add_right (sum_le_sum fun i hi => ?_) _
  dsimp only [χ']; split_ifs with hh
  · simpa using sq_nonneg _
  · rw [same t i (mem_range.1 hi) hh]

/-- **The price of `J` moves.** `honest` gives `B`; the features read have squared length up to `c`. -/
theorem moves_rate [Nonempty l] {V : Type*} {χ : ℕ → ℕ → l → ℝ} {ψ : ℕ → V → l → ℝ} {p : ℕ → V} {m θ : ℕ → l → ℝ} {μ : V → ℝ} {e B : ℝ} {M : Finset ℕ} {N : ℕ} (hl : 0 < lam) (hB : 0 ≤ B)
    (hψ : ∀ t i, ψ t i ⬝ᵥ ψ t i ≤ c) (keep : ∀ t, t ∉ M → (∀ i < t, χ (t + 1) i = χ t i) ∧ χ (t + 1) t = ψ t (p t))
    (hμ : ∀ t i, |μ i - θ t ⬝ᵥ ψ t i| ≤ e) (hW : ∀ t, Within (form (mem lam χ t)) B (m t - θ t))
    (hp : ∀ t i, m t ⬝ᵥ ψ t i + √(B * form (mem lam χ t) (ψ t i)) ≤ m t ⬝ᵥ ψ t (p t) + √(B * form (mem lam χ t) (ψ t (p t)))) (i : V) :
    ∑ t ∈ range N, (μ i - μ (p t)) ≤ 2 * e * N + 2 * √(B * (N * ((1 + c / lam) * ((M.card + 1) * (Fintype.card l * Real.log (1 + N * c / (Fintype.card l * lam))))))) :=
  moves_loss (fun _ => (prior_posDef hl _ _).inv.posSemidef) hB hμ hW hp (fun t => (claim_le hl _ _ _).trans (div_le_div_of_nonneg_right (hψ t _) hl.le)) (life_moves hl (fun t => hψ t _) keep) i
end Room

end Bamdp.Drift

#print axioms Bamdp.Drift.rebuilt
#print axioms Bamdp.Drift.carried
#print axioms Bamdp.Drift.rebuilt_width
#print axioms Bamdp.Drift.honest
#print axioms Bamdp.Drift.miss_best
#print axioms Bamdp.Drift.miss_rebuilt
#print axioms Bamdp.Drift.miss_least
#print axioms Bamdp.Drift.miss_table
#print axioms Bamdp.Drift.miss_map
#print axioms Bamdp.Drift.miss_any
#print axioms Bamdp.Drift.computable
#print axioms Bamdp.Drift.chain
#print axioms Bamdp.Drift.noise_carried
#print axioms Bamdp.Drift.noise_misfit
#print axioms Bamdp.Drift.bits_moves
#print axioms Bamdp.Drift.life_moves
#print axioms Bamdp.Drift.moves_loss
#print axioms Bamdp.Drift.moves_rate
