import Mathlib.Tactic

/-!
# Products of delayed effects for a recurring question

A label is mature when it has been fully observed before the next start.
The next start may depend on the record. The number of starts m must be
specified and attained. No independence, common level or fourth moment is
used for the upper bound. In particular the noise can change with the past.

In a finite law, pre k f means that f is determined by the record just
before start k. The two test identities in Noise express a centred label
with conditional variance at most v. A linear expectation also works for
any larger class of functions on which those identities hold.

See SharedSignal.md for the sharp example, the units of delay and the
distinction between an unbiased read and a score of a pre-act prediction.
-/

namespace MaturePairs
noncomputable section
open Finset

variable {Ω H : Type*}

def pre (h : ℕ → Ω → H) (k : ℕ) (f : Ω → ℝ) : Prop :=
  ∀ u w, h k u = h k w → f u = f w

def total (x : ℕ → Ω → ℝ) (k : ℕ) (w : Ω) : ℝ :=
  ∑ i ∈ range k, x i w

def pairs (x : ℕ → Ω → ℝ) (k : ℕ) (w : Ω) : ℝ :=
  total x k w ^ 2 - ∑ i ∈ range k, x i w ^ 2

def read (x : ℕ → Ω → ℝ) (k : ℕ) (w : Ω) : ℝ :=
  pairs x k w / ((k:ℝ) * (k-1:ℝ))

theorem total_succ (x : ℕ → Ω → ℝ) (k : ℕ) (w : Ω) :
    total x (k+1) w = total x k w + x k w := by
  simp only [total, sum_range_succ]

theorem pairs_succ (x : ℕ → Ω → ℝ) (k : ℕ) (w : Ω) :
    pairs x (k+1) w = pairs x k w + 2 * total x k w * x k w := by
  rw [pairs, pairs, total_succ, sum_range_succ]
  ring

structure Noise (E : (Ω → ℝ) →ₗ[ℝ] ℝ) (h : ℕ → Ω → H)
    (z : ℕ → Ω → ℝ) (v : ℝ) (m : ℕ) : Prop where
  norm : E 1 = 1
  nonneg : 0 ≤ v
  mature : ∀ i k, i < k → k < m → pre h k (z i)
  mean : ∀ k, k < m → ∀ f, pre h k f → E (fun w => f w * z k w) = 0
  second : ∀ k, k < m → ∀ f, pre h k f →
    E (fun w => (f w * z k w)^2) ≤ v * E (fun w => f w^2)

variable {E : (Ω → ℝ) →ₗ[ℝ] ℝ} {h : ℕ → Ω → H}
    {z : ℕ → Ω → ℝ} {v : ℝ} {m : ℕ}
variable (law : Noise E h z v m)
include law

private theorem past_total {k : ℕ} (hk : k < m) :
    pre h k (total z k) := by
  intro u w he
  exact sum_congr rfl fun i hi => law.mature i k (mem_range.mp hi) hk u w he

private theorem past_pairs {k : ℕ} (hk : k < m) :
    pre h k (pairs z k) := by
  intro u w he
  unfold pairs
  rw [past_total law hk u w he]
  exact congrArg (_ - ·) (sum_congr rfl fun i hi =>
    congrArg (· ^ 2) (law.mature i k (mem_range.mp hi) hk u w he))

private theorem step {k : ℕ} (hk : k < m) {f g : Ω → ℝ}
    (hf : pre h k f) (hg : pre h k g) :
    E (fun w => f w + g w * z k w) = E f ∧
    E (fun w => (f w + g w * z k w)^2) ≤
      E (fun w => f w^2) + v * E (fun w => g w^2) := by
  have he := law.mean k hk (fun w => 2 * f w * g w) (by
    intro u w hw
    dsimp only
    rw [hf u w hw, hg u w hw])
  constructor
  · change E (f + fun w => g w * z k w) = _
    rw [map_add, law.mean k hk g hg, add_zero]
  · rw [show (fun w => (f w + g w * z k w)^2) =
        (fun w => f w^2) + (fun w => 2 * f w * g w * z k w) +
        (fun w => (g w * z k w)^2) by
      ext w
      simp only [Pi.add_apply]
      ring, map_add, map_add, he, add_zero]
    exact add_le_add le_rfl (law.second k hk g hg)

theorem moments (n : ℕ) (hn : n ≤ m) :
    E (total z n) = 0 ∧ E (fun w => total z n w ^ 2) ≤ n * v := by
  induction n with
  | zero =>
    have hz : total z 0 = 0 := by ext i; simp [total]
    simp [hz, show (fun _ : Ω => (0:ℝ)) = (0 : Ω → ℝ) from rfl]
  | succ k ih =>
    have lt : k < m := hn
    obtain ⟨a,b⟩ := ih lt.le
    obtain ⟨u,w⟩ := step law lt (past_total law lt)
      (g := fun _ => 1) (fun _ _ _ => rfl)
    simp only [one_mul, one_pow] at u w
    change E _ ≤ _ + v * E 1 at w
    rw [law.norm] at w
    rw [show total z (k+1) = fun i => total z k i + z k i by
      funext i; exact total_succ _ _ _]
    refine ⟨u.trans a, ?_⟩
    push_cast
    linarith only [w,b]

/-- A common mean translates the centred pair sum by a linear term.
Keeping its coefficient arbitrary also covers the zero-effect reading. -/
theorem centred_moments (n : ℕ) (hn : n ≤ m) (c : ℝ) :
    E (fun w => pairs z n w + c * total z n w) = 0 ∧
    E (fun w => (pairs z n w + c * total z n w)^2) ≤
      n * v * c^2 + 2 * n * (n-1:ℝ) * v^2 := by
  induction n with
  | zero =>
    simp [pairs, total, show (fun _ : Ω => (0:ℝ)) = (0 : Ω → ℝ) from rfl]
  | succ k ih =>
    have lt : k < m := hn
    obtain ⟨a,b⟩ := ih lt.le
    obtain ⟨a',b'⟩ := moments law k lt.le
    let f := fun w => pairs z k w + c * total z k w
    let g := fun w => 2 * total z k w + c
    have hf : pre h k f := by
      intro u w he
      dsimp only [f]
      rw [past_total law lt u w he, past_pairs law lt u w he]
    have hg : pre h k g := by
      intro u w he
      dsimp only [g]
      rw [past_total law lt u w he]
    have eq (w : Ω) : pairs z (k+1) w + c * total z (k+1) w =
        f w + g w * z k w := by
      dsimp only [f,g]
      rw [pairs_succ, total_succ]
      ring
    have e : (fun w => g w^2) =
        (4:ℝ) • (fun w => total z k w ^ 2) +
        (4*c) • total z k + c^2 • (1 : Ω → ℝ) := by
      ext w
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.one_apply, g]
      ring
    obtain ⟨u,w⟩ := step law lt hf hg
    rw [e, map_add, map_add, map_smul, map_smul, map_smul, a', law.norm] at w
    simp only [smul_eq_mul] at w
    simp_rw [eq]
    refine ⟨u.trans a, ?_⟩
    change E (fun i => f i ^ 2) ≤ _ at b
    push_cast
    linarith only [w,b, mul_le_mul_of_nonneg_left b' law.nonneg]

omit law in
theorem translated (a : ℝ) (n : ℕ) (w : Ω) :
    pairs (fun k i => a + z k i) n w - n * (n-1:ℝ) * a^2 =
      pairs z n w + 2 * (n-1:ℝ) * a * total z n w := by
  have eq (k : ℕ) : total (fun j i => a + z j i) k w = k * a + total z k w := by
    simp [total, sum_add_distrib]
  induction n with
  | zero => simp [pairs,total]
  | succ k ih =>
    rw [pairs_succ, pairs_succ, total_succ, eq]
    push_cast
    linarith only [ih]

/-- The estimator uses only the sum of the marks and the sum of their squares.
The right side is attained for constant conditional noise variance. -/
theorem common_effect (hm : 2 ≤ m) (a : ℝ) :
    let U := read (fun k i => a + z k i) m
    E U = a^2 ∧ E (fun i => (U i - a^2)^2) ≤
      4 * a^2 * v / m + 2 * v^2 / (m * (m-1:ℝ)) := by
  intro U
  let D := (m:ℝ) * (m-1:ℝ)
  have hm' : (2:ℝ) ≤ m := by exact_mod_cast hm
  have hm0 : 0 < (m:ℝ) := by linarith
  have hm1 : 0 < (m:ℝ) - 1 := by linarith
  have d : 0 < D := mul_pos hm0 hm1
  let c := 2 * (m-1:ℝ) * a
  let L := fun w => pairs z m w + c * total z m w
  obtain ⟨u,b⟩ := centred_moments law m le_rfl c
  have eq (i : Ω) : U i - a^2 = D⁻¹ * L i := by
    change pairs (fun k i => a + z k i) m i / D - a^2 = _
    have t : pairs (fun k i => a + z k i) m i - D * a^2 = L i :=
      translated (z := z) a m i
    rw [← t]
    field_simp
  constructor
  · have e : U = D⁻¹ • L + a^2 • (1 : Ω → ℝ) := by
      ext i
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.one_apply, mul_one]
      exact sub_eq_iff_eq_add.mp (eq i)
    change E L = 0 at u
    rw [e, map_add, map_smul, map_smul, law.norm, u]
    simp
  · rw [show (fun i => (U i - a^2)^2) = (D⁻¹)^2 • (fun i => L i ^ 2) by
      ext i
      simp only [eq, Pi.smul_apply, smul_eq_mul, mul_pow],
      map_smul, smul_eq_mul]
    refine le_trans (mul_le_mul_of_nonneg_left b (sq_nonneg D⁻¹)) ?_
    unfold D c
    apply le_of_eq
    field_simp
    ring

/-- Unnormalised discrepancy of the true effects over all unordered pairs. -/
def spread (a : ℕ → Ω → ℝ) (n : ℕ) (w : Ω) : ℝ :=
  ∑ j ∈ range n, ∑ i ∈ range j, (a i w - a j w)^2

omit law in
theorem spread_pairs (a : ℕ → Ω → ℝ) (n : ℕ) (w : Ω) :
    pairs a n w + spread a n w = (n-1:ℝ) * ∑ j ∈ range n, (a j w)^2 := by
  induction n with
  | zero => simp [pairs, total, spread]
  | succ n ih =>
    have h : ∑ i ∈ range n, (a i w - a n w)^2 =
        (∑ i ∈ range n, (a i w)^2) - 2 * a n w * total a n w + n * (a n w)^2 := by
      simp only [sub_sq, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum,
        sum_const, card_range, nsmul_eq_mul, total]
      ring
    unfold spread at *
    rw [pairs_succ, sum_range_succ, h, sum_range_succ]
    push_cast
    linarith only [ih]

/-- Likeness can fail through changes in the effect and also through the
response of the next effect to the preceding noises. Both terms are needed.
We give the identity before dividing by m(m-1). -/
theorem adaptive_bias (a : ℕ → Ω → ℝ)
    (ha : ∀ i k, i < k → k < m → pre h k (a i)) (c : ℝ) :
    E (fun w => pairs (a+z) m w - (m-1:ℝ) * (∑ j ∈ range m, (a j w)^2)
      + spread a m w - 2 * ∑ j ∈ range m, total z j w * (a j w - c)) = 0 := by
  let gap := fun n w => pairs (a+z) n w - pairs a n w -
    2 * ∑ j ∈ range n, total z j w * (a j w - c)
  have hzero (n : ℕ) (hn : n ≤ m) : E (gap n) = 0 := by
    induction n with
    | zero =>
      rw [show gap 0 = 0 by ext w; simp [gap,pairs,total], map_zero]
    | succ k ih =>
      have lt : k < m := hn
      have hp : pre h k (fun w => 2 * total (a+z) k w) := by
        intro u w he
        dsimp only [total]
        congr 1
        refine sum_congr rfl fun i hi => ?_
        simp only [Pi.add_apply]
        rw [ha i k (mem_range.mp hi) lt u w he, law.mature i k (mem_range.mp hi) lt u w he]
      have e : gap (k+1) = gap k + (fun w => 2 * total (a+z) k w * z k w) +
          (2*c) • total z k := by
        ext w
        have hs : total (a+z) k w = total a k w + total z k w := by
          simp [total,sum_add_distrib]
        simp only [gap, pairs_succ, sum_range_succ, Pi.add_apply, Pi.smul_apply,
          smul_eq_mul, hs]
        ring
      rw [e, map_add, map_add, map_smul, ih lt.le, law.mean k lt _ hp,
        (moments law k lt.le).1]
      simp
  convert hzero m le_rfl using 2
  ext w
  dsimp only [gap]
  rw [← spread_pairs]
  ring

section Lower
open Polynomial

private def tilt (z : ℕ → Ω → ℝ) (n : ℕ) (w : Ω) : ℝ[X] :=
  ∏ k ∈ range n, (1 + C (z k w) * X)

omit law in
private theorem tilt_coeff (n : ℕ) (w : Ω) :
    (tilt z n w).coeff 0 = 1 ∧
    (tilt z n w).coeff 1 = total z n w ∧
    2 * (tilt z n w).coeff 2 = pairs z n w := by
  induction n with
  | zero =>
    rw [show tilt z 0 w = 1 by simp [tilt]]
    simp only [Polynomial.coeff_one]
    norm_num [pairs,total]
  | succ k ih =>
    obtain ⟨e₀,e₁,e₂⟩ := ih
    rw [show tilt z (k+1) w = tilt z k w + tilt z k w * C (z k w) * X by
      rw [tilt, tilt, prod_range_succ]
      ring]
    simp only [coeff_add, coeff_mul_X_zero, show 2 = (1+1:ℕ) from rfl, coeff_mul_X,
      coeff_mul_C, total_succ, pairs_succ, e₀, e₁]
    constructor
    · ring
    constructor
    · ring
    · linarith only [e₂]

variable [Fintype Ω]

/-- A centred statistic unbiased for the square of the shifted mean along
infinitely many likelihood tilts. In the two-point law z = ±√v the product
is the density ratio for a shift t*v. The observations can include act luck
and unrelated randomness as well as the m independent two-point readings. -/
def Unbiased (E : (Ω → ℝ) →ₗ[ℝ] ℝ) (z : ℕ → Ω → ℝ) (m : ℕ)
    (a v : ℝ) (T : Ω → ℝ) : Prop :=
  Set.Infinite {t : ℝ | E (fun w => (T w - a^2) *
      ∏ i ∈ range m, (1 + z i w * t)) = 2*a*v*t + v^2*t^2}

omit law in
private theorem coefficients {a : ℝ} {T : Ω → ℝ}
    (μ : Ω → ℝ) (hE : ∀ f, E f = ∑ i, μ i * f i)
    (hu : Unbiased E z m a v T) :
    E (fun w => (T w - a^2) * total z m w) = 2*a*v ∧
    E (fun w => (T w - a^2) * pairs z m w) = 2*v^2 := by
  let L : ℝ[X] := ∑ w, C (μ w * (T w - a^2)) * tilt z m w
  have eq : L = C (2*a*v) * X + C (v^2) * X^2 := by
    apply eq_of_infinite_eval_eq
    apply Set.Infinite.mono _ hu
    intro t ht
    simp only [Set.mem_ofPred_eq, hE] at ht
    simp only [Set.mem_ofPred_eq, L, tilt, eval_finsetSum, eval_prod, eval_add,
      eval_mul, eval_C, eval_X, eval_pow, eval_one, mul_assoc]
    simpa only [mul_assoc] using ht
  have a₁ := congrArg (fun p : ℝ[X] => p.coeff 1) eq
  have a₂ := congrArg (fun p : ℝ[X] => 2 * p.coeff 2) eq
  simp only [L, finsetSum_coeff, coeff_add, coeff_C_mul, coeff_X, coeff_X_pow,
    (tilt_coeff (z := z) m _).2.1] at a₁ a₂
  constructor
  · rw [hE]
    simpa only [one_ne_zero, OfNat.one_ne_ofNat, ↓reduceIte, mul_zero, mul_one,
      add_zero, mul_assoc] using a₁
  · rw [hE]
    rw [mul_sum] at a₂
    simp only [OfNat.ofNat_ne_one, ↓reduceIte, mul_zero, mul_one,
      zero_add] at a₂
    rw [← a₂]
    refine sum_congr rfl fun w _ => ?_
    rw [← (tilt_coeff (z := z) m w).2.2]
    ring

/-- The lower bound includes the squared distance from the attaining
read-out. It applies even when extra act luck is available to T. -/
theorem lower {a : ℝ} {T : Ω → ℝ}
    (μ : Ω → ℝ) (hμ : ∀ w, 0 ≤ μ w) (hE : ∀ f, E f = ∑ i, μ i * f i)
    (hm : 2 ≤ m) (hu : Unbiased E z m a v T) :
    let U := read (fun k i => a + z k i) m
    4 * a^2 * v / m + 2 * v^2 / (m * (m-1:ℝ)) +
      E (fun w => (T w - U w)^2) ≤ E (fun w => (T w - a^2)^2) ∧
    4 * a^2 * v / m + 2 * v^2 / (m * (m-1:ℝ)) ≤ E (fun w => (T w - a^2)^2) := by
  intro U
  let B := 4 * a^2 * v / m + 2 * v^2 / (m * (m-1:ℝ))
  obtain ⟨c₁,c₂⟩ := coefficients μ hE hu
  have hm' : (2:ℝ) ≤ m := by exact_mod_cast hm
  have hm0 : 0 < (m:ℝ) := by linarith
  have hm1 : 0 < (m:ℝ) - 1 := by linarith
  have cross : E (fun w => (T w - a^2) * (U w - a^2)) = B := by
    have eq : (fun w => (T w - a^2) * (U w - a^2)) =
        ((m:ℝ)*(m-1:ℝ))⁻¹ • (fun w => (T w - a^2) * pairs z m w) +
        (2*a/(m:ℝ)) • (fun w => (T w - a^2) * total z m w) := by
      ext w
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, U, read]
      rw [sub_eq_iff_eq_add.mp (translated (z := z) a m w)]
      field_simp
      ring
    rw [eq, map_add, map_smul, map_smul, c₁, c₂]
    simp only [smul_eq_mul, B]
    field_simp
    ring
  have up : E (fun w => (U w - a^2)^2) ≤ B := (common_effect law hm a).2
  have ident : (fun w => (T w - U w)^2) =
      (fun w => (T w - a^2)^2) + (fun w => (U w - a^2)^2) -
      (2:ℝ) • (fun w => (T w - a^2) * (U w - a^2)) := by
    ext w
    simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have e := congrArg E ident
  rw [map_sub, map_add, map_smul, cross, smul_eq_mul] at e
  have main : B + E (fun w => (T w - U w)^2) ≤ E (fun w => (T w - a^2)^2) := by
    linarith only [up,e]
  refine ⟨main, le_trans (le_add_of_nonneg_right ?_) main⟩
  rw [hE]
  exact sum_nonneg fun i _ => mul_nonneg (hμ i) (sq_nonneg _)

end Lower
end
end MaturePairs

#print axioms MaturePairs.common_effect
#print axioms MaturePairs.centred_moments
#print axioms MaturePairs.adaptive_bias
#print axioms MaturePairs.lower
